//! Background jobs (dsh `ctx.jobs` seam): long-running `sh -c` commands
//! spawned detached from the turn loop, with merged stdout/stderr captured
//! into a capped per-job ring buffer. Jobs survive the spawning turn
//! (`kill_on_drop(false)`); they end via natural exit or `job_kill`.
//!
//! Tool bridge contract (wired by main into `tools.rs`):
//! `tool_definitions()` / `execute(runner, call)` / `REASON_TOOLS`;
//! `job_kill` is the only reason-required tool here. Wiring `shell`'s
//! `run_in_background` flag to `spawn_job` is deferred to integration.

use crate::provider::{ToolCall, ToolDef};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::AsyncReadExt;

pub const REASON_TOOLS: &[&str] = &["job_kill"];

const MAX_OUTPUT_CHARS: usize = 200_000;
const OMISSION_NOTE: &str = "[... earlier output omitted ...]\n";
const DEFAULT_TAIL_CHARS: usize = 12_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobRecord {
    pub id: String,
    pub agent_id: String,
    pub command: String,
    /// running | completed | failed | killed
    pub status: String,
    pub exit_code: Option<i32>,
    pub started_ms: u64,
    pub finished_ms: Option<u64>,
}

fn jobs_map() -> &'static Mutex<HashMap<String, JobRecord>> {
    static JOBS: OnceLock<Mutex<HashMap<String, JobRecord>>> = OnceLock::new();
    JOBS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn outputs_map() -> &'static Mutex<HashMap<String, String>> {
    static OUTPUTS: OnceLock<Mutex<HashMap<String, String>>> = OnceLock::new();
    OUTPUTS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn children_map() -> &'static Mutex<HashMap<String, Arc<Mutex<tokio::process::Child>>>> {
    static CHILDREN: OnceLock<Mutex<HashMap<String, Arc<Mutex<tokio::process::Child>>>>> =
        OnceLock::new();
    CHILDREN.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Global job registry (id -> record), initialized on first use.
pub fn registry() -> &'static Mutex<HashMap<String, JobRecord>> {
    jobs_map()
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Append `text` to a ring buffer, retaining only the tail (at most
/// [`MAX_OUTPUT_CHARS`] chars) prefixed with an omission note once elided.
pub(crate) fn append_ring(buf: &mut String, text: &str) {
    buf.push_str(text);
    let count = buf.chars().count();
    if count <= MAX_OUTPUT_CHARS {
        return;
    }
    let keep = MAX_OUTPUT_CHARS.saturating_sub(OMISSION_NOTE.chars().count());
    let drop_count = count - keep;
    let byte_idx = buf
        .char_indices()
        .nth(drop_count)
        .map(|(i, _)| i)
        .unwrap_or_else(|| buf.len());
    buf.drain(..byte_idx);
    buf.insert_str(0, OMISSION_NOTE);
}

fn tail_str(s: &str, tail_chars: usize) -> String {
    if tail_chars == 0 {
        return s.to_string();
    }
    let count = s.chars().count();
    if count <= tail_chars {
        return s.to_string();
    }
    let skip = count - tail_chars;
    s.char_indices()
        .nth(skip)
        .map(|(i, _)| s[i..].to_string())
        .unwrap_or_else(|| s.to_string())
}

/// Spawn `command` (`sh -c`) in `cwd` as a detached background job owned by
/// `agent_id`. Stdout and stderr are merged into the job's output ring.
pub async fn spawn_job(agent_id: &str, command: &str, cwd: &Path) -> Result<JobRecord, String> {
    spawn_job_confined(agent_id, command, cwd, None).await
}

pub async fn spawn_job_confined(
    agent_id: &str,
    command: &str,
    cwd: &Path,
    confine: Option<crate::sandbox::SandboxMode>,
) -> Result<JobRecord, String> {
    if command.trim().is_empty() {
        return Err("spawn_job: empty command".to_string());
    }
    let uuid = uuid::Uuid::new_v4().simple().to_string();
    let id = format!("job-{}", &uuid[..8]);
    let record = JobRecord {
        id: id.clone(),
        agent_id: agent_id.to_string(),
        command: command.to_string(),
        status: "running".to_string(),
        exit_code: None,
        started_ms: now_ms(),
        finished_ms: None,
    };
    jobs_map()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(id.clone(), record.clone());
    outputs_map()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(id.clone(), String::new());

    // Spawn in its own session/process group (Linux setsid) so job_kill can
    // SIGKILL the whole tree, not just the `sh -c` wrapper (grandchildren
    // like `sleep`/`node server` otherwise survive as orphans).
    let (prog, prog_args): (String, Vec<String>) = {
        #[cfg(target_os = "linux")]
        {
            if crate::config::which("setsid").is_some() {
                (
                    "setsid".to_string(),
                    vec!["sh".to_string(), "-c".to_string(), command.to_string()],
                )
            } else {
                (
                    "sh".to_string(),
                    vec!["-c".to_string(), command.to_string()],
                )
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            (
                "sh".to_string(),
                vec!["-c".to_string(), command.to_string()],
            )
        }
    };
    let (prog, prog_args) = if let Some(mode) = confine {
        if mode == crate::sandbox::SandboxMode::DangerFullAccess {
            (prog, prog_args)
        } else {
            let inner: Vec<String> = if prog == "setsid" {
                prog_args.clone()
            } else {
                let mut v = vec![prog.clone()];
                v.extend(prog_args.iter().cloned());
                v
            };
            let confined = crate::sandbox::confine(mode, inner, cwd);
            if prog == "setsid" && !confined.is_empty() {
                (prog.clone(), confined)
            } else if !confined.is_empty() {
                (confined[0].clone(), confined[1..].to_vec())
            } else {
                (prog, prog_args)
            }
        }
    } else {
        (prog, prog_args)
    };
    let mut child = match tokio::process::Command::new(&prog)
        .args(&prog_args)
        .current_dir(cwd)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(false)
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            jobs_map()
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&id);
            outputs_map()
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&id);
            return Err(format!("spawn_job: failed to spawn `sh -c {command}`: {e}"));
        }
    };

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let child_handle = Arc::new(Mutex::new(child));
    children_map()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(id.clone(), child_handle.clone());

    let stdout_task = spawn_reader(stdout, id.clone());
    let stderr_task = spawn_reader(stderr, id.clone());

    // Monitor task: poll try_wait (std lock held only briefly, so kill paths
    // never block behind an await), drain readers, then finalize the record.
    let monitor_child = child_handle.clone();
    let monitor_id = id.clone();
    tokio::spawn(async move {
        let exit_status = loop {
            let res = {
                let mut child = monitor_child.lock().unwrap_or_else(|p| p.into_inner());
                child.try_wait()
            };
            match res {
                Ok(Some(status)) => break Some(status),
                Ok(None) => tokio::time::sleep(Duration::from_millis(25)).await,
                Err(_) => break None,
            }
        };
        let _ = tokio::time::timeout(Duration::from_secs(2), async move {
            let _ = stdout_task.await;
            let _ = stderr_task.await;
        })
        .await;
        children_map()
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&monitor_id);
        let mut map = jobs_map().lock().unwrap_or_else(|p| p.into_inner());
        if let Some(rec) = map.get_mut(&monitor_id) {
            rec.exit_code = exit_status.and_then(|s| s.code());
            rec.finished_ms = Some(now_ms());
            if rec.status != "killed" {
                rec.status = if exit_status.map(|s| s.success()).unwrap_or(false) {
                    "completed".to_string()
                } else {
                    "failed".to_string()
                };
            }
        }
    });

    Ok(record)
}

fn spawn_reader(
    reader: Option<impl tokio::io::AsyncRead + Send + 'static>,
    id: String,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let Some(reader) = reader else {
            return;
        };
        let mut reader = Box::pin(reader);
        let outputs = outputs_map();
        let mut chunk = [0u8; 8192];
        loop {
            match reader.read(&mut chunk).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let text = String::from_utf8_lossy(&chunk[..n]);
                    let mut map = outputs.lock().unwrap_or_else(|p| p.into_inner());
                    let entry = map.entry(id.clone()).or_default();
                    append_ring(entry, &text);
                }
            }
        }
    })
}

/// All jobs belonging to `agent_id`, oldest first.
pub fn job_list(agent_id: &str) -> Vec<JobRecord> {
    let map = jobs_map().lock().unwrap_or_else(|p| p.into_inner());
    let mut out: Vec<JobRecord> = map
        .values()
        .filter(|r| r.agent_id == agent_id)
        .cloned()
        .collect();
    out.sort_by(|a, b| {
        a.started_ms
            .cmp(&b.started_ms)
            .then_with(|| a.id.cmp(&b.id))
    });
    out
}

/// Tail of a job's captured (merged stdout+stderr) output.
/// `tail_chars == 0` returns everything retained.
pub fn job_output(id: &str, tail_chars: usize) -> Option<String> {
    let buf = {
        let map = outputs_map().lock().unwrap_or_else(|p| p.into_inner());
        map.get(id)?.clone()
    };
    Some(tail_str(&buf, tail_chars))
}

fn kill_inner(id: &str) -> bool {
    {
        let map = jobs_map().lock().unwrap_or_else(|p| p.into_inner());
        match map.get(id) {
            None => return false,
            Some(rec) if matches!(rec.status.as_str(), "completed" | "failed" | "killed") => {
                return false
            }
            Some(_) => {}
        }
    }
    let handle = {
        let map = children_map().lock().unwrap_or_else(|p| p.into_inner());
        match map.get(id) {
            Some(h) => h.clone(),
            None => return false,
        }
    };
    let pid = {
        let child = handle.lock().unwrap_or_else(|p| p.into_inner());
        child.id()
    };
    let ok = {
        let mut child = handle.lock().unwrap_or_else(|p| p.into_inner());
        child.start_kill().is_ok()
    };
    // SIGKILL the process group (negative pid) so grandchildren die too.
    if let Some(pid) = pid {
        let _ = std::process::Command::new("kill")
            .args(["-KILL", &format!("-{pid}")])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }
    if ok {
        let mut map = jobs_map().lock().unwrap_or_else(|p| p.into_inner());
        if let Some(rec) = map.get_mut(id) {
            if rec.status == "running" {
                rec.status = "killed".to_string();
            }
        }
    }
    ok
}

/// Kill a running job (SIGKILL via `Child::start_kill`). Returns false if the
/// job is unknown or already finished.
pub async fn kill_job(id: &str) -> bool {
    kill_inner(id)
}

/// Synchronous counterpart of [`kill_job`].
pub fn job_kill(id: &str) -> bool {
    kill_inner(id)
}

pub fn tool_definitions() -> Vec<ToolDef> {
    let reason_prop = || json!({"type":"string","description":"REQUIRED non-empty: brief decision rationale for this call, or \"nan\"/\"none\" to explicitly acknowledge a trivial/routine action. Empty/missing reason is rejected."});
    let exec = |name: &str,
                desc: &str,
                mut props: serde_json::Map<String, Value>,
                required: &[&str]|
     -> ToolDef {
        props.insert("reason".to_string(), reason_prop());
        let mut req: Vec<Value> = required.iter().map(|r| json!(r)).collect();
        req.push(json!("reason"));
        ToolDef {
            name: name.into(),
            description: desc.into(),
            parameters: json!({"type":"object","properties":props,"required":req,"additionalProperties":false}),
        }
    };
    let meta = |name: &str,
                desc: &str,
                props: serde_json::Map<String, Value>,
                required: &[&str]|
     -> ToolDef {
        ToolDef {
            name: name.into(),
            description: desc.into(),
            parameters: json!({"type":"object","properties":props,"required":required,"additionalProperties":false}),
        }
    };
    let p = |pairs: &[(&str, Value)]| -> serde_json::Map<String, Value> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect()
    };
    let s = |d: &str| json!({"type":"string","description":d});
    let i = |d: &str| json!({"type":"integer","description":d});

    vec![
        meta(
            "job_list",
            "List background jobs spawned by this agent (id, status, exit code, command).",
            p(&[]),
            &[],
        ),
        meta(
            "job_output",
            "Read captured output (merged stdout/stderr, tail-capped) of a background job.",
            p(&[
                ("job_id", s("Background job id")),
                (
                    "tail",
                    i("Optional tail chars to return (default 12000; 0 = all retained)"),
                ),
            ]),
            &["job_id"],
        ),
        exec(
            "job_kill",
            "Kill a running background job.",
            p(&[("job_id", s("Background job id to kill"))]),
            &["job_id"],
        ),
    ]
}

fn arg_str(args: &Value, k: &str) -> String {
    args.get(k)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

/// Tool bridge execution. Returns `None` for tools not owned by this module.
pub async fn execute(runner: &crate::agent::Runner, call: &ToolCall) -> Option<String> {
    match call.name.as_str() {
        "job_list" => {
            let jobs = job_list(&runner.agent_id);
            if jobs.is_empty() {
                return Some("no background jobs".to_string());
            }
            let mut out = String::new();
            for j in &jobs {
                out.push_str(&format!(
                    "{} [{}] exit={} started_ms={} finished_ms={} :: {}\n",
                    j.id,
                    j.status,
                    j.exit_code
                        .map(|c| c.to_string())
                        .unwrap_or_else(|| "-".to_string()),
                    j.started_ms,
                    j.finished_ms
                        .map(|f| f.to_string())
                        .unwrap_or_else(|| "-".to_string()),
                    j.command
                ));
            }
            Some(out.trim_end().to_string())
        }
        "job_output" => {
            let job_id = arg_str(&call.arguments, "job_id");
            if job_id.is_empty() {
                return Some("ERROR: job_output: missing job_id".to_string());
            }
            let tail = call
                .arguments
                .get("tail")
                .and_then(|v| v.as_u64())
                .unwrap_or(DEFAULT_TAIL_CHARS as u64) as usize;
            match job_output(&job_id, tail) {
                Some(out) if out.is_empty() => Some("(no output yet)".to_string()),
                Some(out) => Some(out),
                None => Some(format!("ERROR: job_output: unknown job_id '{job_id}'")),
            }
        }
        "job_kill" => {
            let job_id = arg_str(&call.arguments, "job_id");
            if job_id.is_empty() {
                return Some("ERROR: job_kill: missing job_id".to_string());
            }
            if kill_job(&job_id).await {
                Some(format!("killed job {job_id}"))
            } else {
                Some(format!(
                    "ERROR: job_kill: job '{job_id}' not found or not running"
                ))
            }
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn append_ring_caps_and_keeps_tail() {
        let mut buf = String::new();
        append_ring(&mut buf, "hello");
        assert_eq!(buf, "hello");
        append_ring(&mut buf, &"x".repeat(MAX_OUTPUT_CHARS + 100));
        assert_eq!(buf.chars().count(), MAX_OUTPUT_CHARS);
        assert!(buf.starts_with(OMISSION_NOTE));
        assert!(buf.ends_with("xxxx"));
        // Further appends stay capped with a single omission note.
        append_ring(&mut buf, "tail-end");
        assert_eq!(buf.chars().count(), MAX_OUTPUT_CHARS);
        assert!(buf.ends_with("tail-end"));
        assert_eq!(buf.matches("earlier output omitted").count(), 1);
    }

    #[test]
    fn tool_definitions_match_reason_tools() {
        let defs = tool_definitions();
        let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(names, ["job_list", "job_output", "job_kill"]);
        for def in &defs {
            let req = def
                .parameters
                .get("required")
                .and_then(|v| v.as_array())
                .expect("required array");
            let has_reason = req.iter().any(|v| v.as_str() == Some("reason"));
            assert_eq!(
                has_reason,
                REASON_TOOLS.contains(&def.name.as_str()),
                "tool {} reason requirement mismatch",
                def.name
            );
        }
    }

    #[tokio::test]
    async fn spawn_echo_completes_and_captures_output() {
        let cwd = std::env::current_dir().expect("cwd");
        let rec = spawn_job("test-agent-jobs", "echo hi-jobs", &cwd)
            .await
            .expect("spawn_job echo");
        assert_eq!(rec.agent_id, "test-agent-jobs");
        assert_eq!(rec.status, "running");
        let deadline = Instant::now() + Duration::from_secs(5);
        let final_rec = loop {
            let found = job_list("test-agent-jobs")
                .into_iter()
                .find(|j| j.id == rec.id)
                .expect("job listed");
            if found.status != "running" {
                break found;
            }
            assert!(Instant::now() < deadline, "job did not finish within 5s");
            tokio::time::sleep(Duration::from_millis(25)).await;
        };
        assert_eq!(final_rec.status, "completed");
        assert_eq!(final_rec.exit_code, Some(0));
        assert!(final_rec.finished_ms.is_some());
        let out = job_output(&rec.id, 12_000).expect("job output");
        assert!(out.contains("hi-jobs"), "output missing echo text: {out:?}");
        assert!(job_output("job-doesnotexist", 100).is_none());
        assert!(!job_kill(&rec.id), "completed job must not be killable");
    }
}
