//! Subagent providers: session-fork sub-agents plus external CLI /
//! ACP / SDK sub-agents, exposed as model tools.
//!
//! Integration (main thread): add `mod subagent_ext;`, register
//! [`tool_definitions`] with the dispatcher, enforce `reason` for the
//! names in [`REASON_TOOLS`], and bridge [`execute`] from the tool
//! dispatcher for names it does not handle itself.
//!
//! Forking uses the parent's session log (`crate::session`): the child
//! inherits the parent history up to the last completed turn
//! (`TurnEnd`) and then runs a fresh task as a normal agent0 sub-agent.
//! External providers run as child agents registered in the same
//! registry, but execute outside the harness (Codex / Claude Code CLIs,
//! an ACP agent over NDJSON stdio, or a sibling `agent0 sdk` server).

use crate::agent::{
    interrupt_sender_for, notebook_root, AgentState, AgentStatus, Registry, Runner,
};
use crate::config::{now_unix, which};
use crate::notebook::Notebook;
use crate::provider::{ChatMessage, ToolCall, ToolDef};
use crate::session::{Envelope, SessionEvent, SessionLog};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

const EXTERNAL_TIMEOUT_SECS: u64 = 600;
const OUTPUT_CAP_CHARS: usize = 12_000;
const NOTE_CAP_CHARS: usize = 4_000;
const TITLE_CAP_CHARS: usize = 80;

// ---------------- Pure helpers ----------------

fn uuid8() -> String {
    uuid::Uuid::new_v4()
        .simple()
        .to_string()
        .chars()
        .take(8)
        .collect()
}

fn cap_chars(s: &str, max: usize) -> String {
    s.chars().take(max).collect()
}

fn tail_chars(s: &str, max: usize) -> String {
    let count = s.chars().count();
    if count <= max {
        s.to_string()
    } else {
        s.chars().skip(count - max).collect()
    }
}

/// Seq of the last `TurnEnd` envelope (last completed turn), if any.
pub fn completed_turn_end_seq(events: &[Envelope]) -> Option<u64> {
    events
        .iter()
        .rev()
        .find(|e| matches!(e.event, SessionEvent::TurnEnd { .. }))
        .map(|e| e.seq)
}

/// Index of the last `TurnEnd` envelope. `SessionLog::fork` takes a
/// `usize` index into `events`, while envelopes carry their own `seq`;
/// under the current format seq == index, but the index is the robust
/// currency for the fork call.
fn fork_at_index(events: &[Envelope]) -> Option<usize> {
    events
        .iter()
        .rposition(|e| matches!(e.event, SessionEvent::TurnEnd { .. }))
}

/// Pure argv builder for `codex exec <prompt>`.
pub fn build_codex_args(prompt: &str) -> Vec<String> {
    vec!["exec".to_string(), prompt.to_string()]
}

/// Pure argv builder for `claude -p <prompt>`.
pub fn build_claude_args(prompt: &str) -> Vec<String> {
    vec!["-p".to_string(), prompt.to_string()]
}

fn id_matches(v: &Value, want: u64) -> bool {
    match v.get("id") {
        Some(Value::Number(n)) => n.as_u64() == Some(want),
        Some(Value::String(s)) => s.trim().parse::<u64>().ok() == Some(want),
        _ => false,
    }
}

fn error_text(v: &Value) -> Option<String> {
    match v.get("error")? {
        Value::String(s) => Some(s.clone()),
        Value::Null => None,
        other => Some(other.to_string()),
    }
}

/// Text payload of a JSON-RPC style `result`: a bare string, or an
/// object carrying `text` / string `content` / `content` parts /
/// `message`.
fn result_text(v: &Value) -> Option<String> {
    let r = v.get("result")?;
    if let Some(s) = r.as_str() {
        return Some(s.to_string());
    }
    if let Some(s) = r.get("text").and_then(|x| x.as_str()) {
        return Some(s.to_string());
    }
    if let Some(c) = r.get("content") {
        if let Some(s) = c.as_str() {
            return Some(s.to_string());
        }
        if let Some(parts) = c.as_array() {
            let joined: String = parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|x| x.as_str()))
                .collect();
            if !joined.is_empty() {
                return Some(joined);
            }
        }
    }
    r.get("message")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string())
}

/// `sessionId` from an ACP `session/new` result (accepts `sessionId`,
/// `session_id`, or a bare `id`).
fn acp_session_id(v: &Value) -> Option<String> {
    let r = v.get("result").unwrap_or(v);
    r.get("sessionId")
        .or_else(|| r.get("session_id"))
        .or_else(|| r.get("id"))
        .and_then(|x| x.as_str())
        .map(|s| s.to_string())
}

/// Text of an ACP `session/update` `agent_message_chunk` notification,
/// if this frame is one.
fn acp_chunk_text(v: &Value) -> Option<String> {
    let params = v.get("params")?;
    let update = params.get("update");
    let update_kind = update
        .and_then(|u| u.get("sessionUpdate"))
        .and_then(|x| x.as_str());
    // A typed non-chunk update (tool_call, thought, ...) is not text,
    // even when it arrives on the session/update method.
    if matches!(update_kind, Some(k) if k != "agent_message_chunk") {
        return None;
    }
    let is_chunk = update_kind == Some("agent_message_chunk");
    let is_update_method = v.get("method").and_then(|x| x.as_str()) == Some("session/update");
    if !is_chunk && !is_update_method {
        return None;
    }
    if let Some(u) = update {
        if let Some(c) = u.get("content") {
            if let Some(s) = c.as_str() {
                return Some(s.to_string());
            }
            if let Some(s) = c.get("text").and_then(|x| x.as_str()) {
                return Some(s.to_string());
            }
        }
        if let Some(s) = u.get("text").and_then(|x| x.as_str()) {
            return Some(s.to_string());
        }
    }
    params
        .get("text")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string())
}

// ---------------- Registry helpers ----------------

async fn register_child(runner: &Runner, child_id: &str, task: &str) -> Result<(), String> {
    let now = now_unix();
    let root = notebook_root();
    let mut reg = runner.registry.lock().await;
    let parent_level = reg
        .agents
        .get(&runner.agent_id)
        .map(|a| a.level)
        .unwrap_or(0);
    reg.agents.insert(
        child_id.to_string(),
        AgentState {
            id: child_id.to_string(),
            level: parent_level + 1,
            parent: Some(runner.agent_id.clone()),
            job_group: None,
            title: cap_chars(task, TITLE_CAP_CHARS),
            task: task.to_string(),
            status: AgentStatus::Running,
            cwd: runner.cwd.display().to_string(),
            worktree: None,
            notebook_dir: root.join(child_id).display().to_string(),
            is_monitor: false,
            paused_mid_run: false,
            created_unix: now,
            last_activity_unix: now,
            wake_note: None,
            compact_requested: false,
        },
    );
    reg.save().map_err(|e| e.to_string())
}

/// Terminal transition that only fires while the child is still
/// `Running` (mirrors the `spawn_subagent` completion guard; preserves
/// user Pause/Stop/Archive control states).
async fn set_status_if_running(
    registry: &Arc<Mutex<Registry>>,
    child_id: &str,
    status: AgentStatus,
) {
    let mut reg = registry.lock().await;
    let mut changed = false;
    if let Some(a) = reg.agents.get_mut(child_id) {
        if a.status == AgentStatus::Running {
            a.status = status;
            a.last_activity_unix = now_unix();
            changed = true;
        }
    }
    if changed {
        let _ = reg.save();
    }
}

/// Interrupt settle for external children: `Killed` unless the child
/// already `Completed` (a finished external run is never rewritten).
async fn set_killed_unless_completed(registry: &Arc<Mutex<Registry>>, child_id: &str) {
    let mut reg = registry.lock().await;
    let mut changed = false;
    if let Some(a) = reg.agents.get_mut(child_id) {
        if a.status != AgentStatus::Completed {
            a.status = AgentStatus::Killed;
            a.paused_mid_run = false;
            a.last_activity_unix = now_unix();
            changed = true;
        }
    }
    if changed {
        let _ = reg.save();
    }
}

fn append_external_note(child_id: &str, tool: &str, kind: ExternalKind, text: &str) {
    if let Ok(mut nb) = Notebook::open(child_id, &notebook_root()) {
        nb.append_note(tool, None, kind.as_str(), text);
    }
}

// ---------------- Fork ----------------

/// Fork the parent's session log at its last completed turn into a new
/// child agent that runs `task` with the inherited history. Returns the
/// child agent id. The child runs in the background; completion is
/// recorded in the registry like a normal sub-agent.
pub async fn fork_subagent(runner: &Runner, task: &str) -> Result<String, String> {
    let parent_id = runner.agent_id.clone();
    let child_id = format!("agent-fork-{}", uuid8());
    let root = notebook_root();

    let parent_log = SessionLog::open(&parent_id, &root)
        .map_err(|_| "no session log for parent to fork from".to_string())?;
    if parent_log.events.is_empty() {
        return Err("no session log for parent to fork from".to_string());
    }
    // Completed turns only: last TurnEnd; fall back to the last event.
    let at_idx = fork_at_index(&parent_log.events).unwrap_or_else(|| parent_log.events.len() - 1);

    let mut child_log = parent_log
        .fork(at_idx, &child_id, &root)
        .map_err(|e| e.to_string())?;
    child_log.append(SessionEvent::UserMessage {
        text: task.to_string(),
    });

    register_child(runner, &child_id, task).await?;

    // Seed history from the forked log; drop the trailing user message
    // equal to the task because `run_turn` pushes its own copy.
    let mut history = child_log.derive_messages();
    let trailing_is_task = history
        .last()
        .map(|m| m.role == "user" && m.content == task)
        .unwrap_or(false);
    if trailing_is_task {
        history.pop();
    }
    if !history.iter().any(|m| m.role == "system") {
        history.insert(0, ChatMessage::system(&runner.system_prompt));
    }

    let nb = match Notebook::open(&child_id, &root) {
        Ok(nb) => nb,
        Err(e) => {
            set_status_if_running(&runner.registry, &child_id, AgentStatus::Stopped).await;
            return Err(e.to_string());
        }
    };
    let child_runner = Runner {
        agent_id: child_id.clone(),
        provider: runner.provider.clone(),
        cwd: runner.cwd.clone(),
        notebook: Arc::new(Mutex::new(nb)),
        board: runner.board.clone(),
        registry: runner.registry.clone(),
        config: runner.config.clone(),
        // Own channel (like spawn_subagent_streaming): the fork must NOT
        // inherit the parent's receiver, or a parent interrupt would
        // cascade into the child.
        interrupt: interrupt_sender_for(&child_id).subscribe(),
        system_prompt: runner.system_prompt.clone(),
        max_steps: runner.max_steps,
    };

    let registry = runner.registry.clone();
    let spawned_id = child_id.clone();
    let task_owned = task.to_string();
    tokio::spawn(async move {
        match child_runner.run_turn(&mut history, &task_owned, None).await {
            Ok(_) => set_status_if_running(&registry, &spawned_id, AgentStatus::Completed).await,
            Err(e) => {
                crate::elog!("[subagent {spawned_id}] stopped: {e:#}");
                set_status_if_running(&registry, &spawned_id, AgentStatus::Stopped).await;
            }
        }
    });
    Ok(child_id)
}

// ---------------- External providers ----------------

/// External sub-agent provider kinds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExternalKind {
    Codex,
    ClaudeCode,
    Acp,
    Sdk,
}

impl ExternalKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            ExternalKind::Codex => "codex",
            ExternalKind::ClaudeCode => "claude-code",
            ExternalKind::Acp => "acp",
            ExternalKind::Sdk => "sdk",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "codex" => Some(ExternalKind::Codex),
            "claude" | "claude-code" => Some(ExternalKind::ClaudeCode),
            "acp" => Some(ExternalKind::Acp),
            "sdk" => Some(ExternalKind::Sdk),
            _ => None,
        }
    }
}

/// Where a provider would run from, if available. `Acp` falls back to
/// `sh` (the env command is executed via `sh -c`); `Sdk` is this very
/// binary.
pub fn availability(kind: ExternalKind) -> Option<PathBuf> {
    match kind {
        ExternalKind::Codex => which("codex"),
        ExternalKind::ClaudeCode => which("claude"),
        ExternalKind::Acp => match std::env::var("AGENT0_ACP_AGENT_CMD") {
            Ok(cmd) if !cmd.trim().is_empty() => Some(PathBuf::from(cmd)),
            _ => Some(which("sh").unwrap_or_else(|| PathBuf::from("sh"))),
        },
        ExternalKind::Sdk => std::env::current_exe().ok(),
    }
}

async fn run_cli_capture(
    runner: &Runner,
    kind: ExternalKind,
    prompt: &str,
) -> Result<String, String> {
    let program = availability(kind)
        .ok_or_else(|| format!("{} not installed (not found on PATH)", kind.as_str()))?;
    let args = match kind {
        ExternalKind::Codex => build_codex_args(prompt),
        ExternalKind::ClaudeCode => build_claude_args(prompt),
        other => return Err(format!("{} is not a CLI provider", other.as_str())),
    };
    let output = Command::new(&program)
        .args(&args)
        .current_dir(&runner.cwd)
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await
        .map_err(|e| format!("failed to run {}: {e}", kind.as_str()))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stdout_trimmed = stdout.trim();
    if !stdout_trimmed.is_empty() {
        return Ok(stdout_trimmed.to_string());
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stderr_tail = tail_chars(stderr.trim(), NOTE_CAP_CHARS);
    if !output.status.success() {
        return Err(if stderr_tail.is_empty() {
            format!(
                "{} exited with {} (no output)",
                kind.as_str(),
                output.status
            )
        } else {
            format!(
                "{} exited with {}: {}",
                kind.as_str(),
                output.status,
                stderr_tail
            )
        });
    }
    Ok(stderr_tail)
}

async fn send_line(stdin: &mut ChildStdin, frame: &Value) -> Result<(), String> {
    let mut line = serde_json::to_string(frame).map_err(|e| e.to_string())?;
    line.push('\n');
    stdin
        .write_all(line.as_bytes())
        .await
        .map_err(|e| format!("write failed: {e}"))?;
    stdin
        .flush()
        .await
        .map_err(|e| format!("flush failed: {e}"))?;
    Ok(())
}

/// Read NDJSON lines until the response carrying `want` as its `id`
/// (skipping notifications and non-JSON lines). Errors on EOF or on an
/// `error` payload.
async fn read_until_id(
    reader: &mut BufReader<ChildStdout>,
    want: u64,
    context: &str,
) -> Result<Value, String> {
    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .await
            .map_err(|e| format!("{context}: read failed: {e}"))?;
        if n == 0 {
            return Err(format!("{context}: server closed connection"));
        }
        let Ok(v) = serde_json::from_str::<Value>(line.trim()) else {
            continue;
        };
        if id_matches(&v, want) {
            if let Some(err) = error_text(&v) {
                return Err(format!("{context}: {err}"));
            }
            return Ok(v);
        }
    }
}

async fn shutdown_child(child: &mut Child, stdin: Option<ChildStdin>) {
    drop(stdin);
    let _ = child.kill().await;
    let _ = child.wait().await;
}

async fn run_sdk(runner: &Runner, prompt: &str) -> Result<String, String> {
    let exe = std::env::current_exe()
        .map_err(|e| format!("sdk provider unavailable (current_exe: {e})"))?;
    let mut child = Command::new(exe)
        .arg("sdk")
        .current_dir(&runner.cwd)
        .kill_on_drop(true)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("failed to spawn agent0 sdk server: {e}"))?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "sdk server missing stdin".to_string())?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "sdk server missing stdout".to_string())?;
    let mut reader = BufReader::new(stdout);

    send_line(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": 1,
                "clientInfo": {"name": "agent0", "version": env!("CARGO_PKG_VERSION")},
            },
        }),
    )
    .await?;
    let _init = read_until_id(&mut reader, 1, "sdk initialize").await?;

    send_line(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/prompt",
            "params": {"prompt": prompt},
        }),
    )
    .await?;

    // Read until the id=2 result, skipping notifications.
    #[allow(unused_mut)]
    let mut result_value: Option<Value>;
    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .await
            .map_err(|e| format!("sdk session/prompt: read failed: {e}"))?;
        if n == 0 {
            shutdown_child(&mut child, Some(stdin)).await;
            return Err("sdk session/prompt: server closed connection".to_string());
        }
        let Ok(v) = serde_json::from_str::<Value>(line.trim()) else {
            continue;
        };
        if id_matches(&v, 2) {
            if let Some(err) = error_text(&v) {
                shutdown_child(&mut child, Some(stdin)).await;
                return Err(format!("sdk session/prompt: {err}"));
            }
            result_value = Some(v);
            break;
        }
    }
    shutdown_child(&mut child, Some(stdin)).await;

    let result_value = result_value.ok_or_else(|| "sdk session/prompt: no result".to_string())?;
    match result_text(&result_value) {
        Some(text) => Ok(text),
        None => Err(format!(
            "sdk session/prompt result had no text: {}",
            cap_chars(&result_value.to_string(), NOTE_CAP_CHARS)
        )),
    }
}

async fn run_acp(runner: &Runner, prompt: &str) -> Result<String, String> {
    let cmd_env = std::env::var("AGENT0_ACP_AGENT_CMD")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "acp not configured: set AGENT0_ACP_AGENT_CMD".to_string())?;
    let program = which("sh").unwrap_or_else(|| PathBuf::from("sh"));
    let mut child = Command::new(program)
        .args(["-c", &cmd_env])
        .current_dir(&runner.cwd)
        .kill_on_drop(true)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("failed to spawn acp agent: {e}"))?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "acp agent missing stdin".to_string())?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "acp agent missing stdout".to_string())?;
    let mut reader = BufReader::new(stdout);

    send_line(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": 1,
                "clientInfo": {"name": "agent0", "version": env!("CARGO_PKG_VERSION")},
            },
        }),
    )
    .await?;
    let _init = read_until_id(&mut reader, 1, "acp initialize").await?;

    send_line(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/new",
            "params": {"cwd": runner.cwd.display().to_string()},
        }),
    )
    .await?;
    let new_resp = read_until_id(&mut reader, 2, "acp session/new").await?;
    let session_id = match acp_session_id(&new_resp) {
        Some(sid) => sid,
        None => {
            shutdown_child(&mut child, Some(stdin)).await;
            return Err(format!(
                "acp session/new returned no sessionId: {}",
                cap_chars(&new_resp.to_string(), NOTE_CAP_CHARS)
            ));
        }
    };

    send_line(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": prompt}],
            },
        }),
    )
    .await?;

    // Collect agent_message_chunk texts until the id=3 result.
    let mut collected = String::new();
    #[allow(unused_mut)]
    let mut result_value: Option<Value>;
    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .await
            .map_err(|e| format!("acp session/prompt: read failed: {e}"))?;
        if n == 0 {
            shutdown_child(&mut child, Some(stdin)).await;
            return Err("acp session/prompt: server closed connection".to_string());
        }
        let Ok(v) = serde_json::from_str::<Value>(line.trim()) else {
            continue;
        };
        if id_matches(&v, 3) {
            if let Some(err) = error_text(&v) {
                shutdown_child(&mut child, Some(stdin)).await;
                return Err(format!("acp session/prompt: {err}"));
            }
            result_value = Some(v);
            break;
        }
        if let Some(text) = acp_chunk_text(&v) {
            collected.push_str(&text);
        }
    }
    shutdown_child(&mut child, Some(stdin)).await;

    if !collected.is_empty() {
        return Ok(collected);
    }
    match result_value.as_ref().and_then(result_text) {
        Some(text) => Ok(text),
        None => Err("acp session/prompt produced no text".to_string()),
    }
}

/// Run `prompt` on an external provider as a registered child agent.
/// On completion the child is marked `Completed` (if still `Running`)
/// and the final output is noted in its notebook. Output is capped at
/// 12 000 chars; the whole run times out after 600s. Signalling the
/// child's own interrupt channel (`interrupt_sender_for(child_id)`,
/// via kill/pause/stop) aborts the wait — the child process is killed
/// (kill_on_drop), the agent is marked `Killed`, and `Err("interrupted")`
/// is returned.
pub async fn run_external(
    runner: &Runner,
    kind: ExternalKind,
    prompt: &str,
) -> Result<String, String> {
    let child_id = format!("agent-{}-{}", kind.as_str(), uuid8());
    register_child(runner, &child_id, prompt).await?;
    append_external_note(&child_id, "external_prompt", kind, prompt);

    // Own interrupt channel: signalling `child_id` (kill/pause/stop via
    // the registry) aborts the wait below. All provider futures own
    // their child process with `kill_on_drop(true)`, so dropping the
    // losing future on interrupt kills the external process too.
    let own_rx = interrupt_sender_for(&child_id).subscribe();
    let provider_fut = async {
        match kind {
            ExternalKind::Codex | ExternalKind::ClaudeCode => {
                run_cli_capture(runner, kind, prompt).await
            }
            ExternalKind::Acp => run_acp(runner, prompt).await,
            ExternalKind::Sdk => run_sdk(runner, prompt).await,
        }
    };
    let result = tokio::select! {
        biased;
        _ = crate::agent::wait_interrupt(own_rx) => Err("interrupted".to_string()),
        r = tokio::time::timeout(Duration::from_secs(EXTERNAL_TIMEOUT_SECS), provider_fut) => {
            match r {
                Ok(r) => r,
                Err(_) => Err("external provider timed out".to_string()),
            }
        }
    };

    match result {
        Ok(output) => {
            set_status_if_running(&runner.registry, &child_id, AgentStatus::Completed).await;
            append_external_note(
                &child_id,
                "external_result",
                kind,
                &cap_chars(&output, NOTE_CAP_CHARS),
            );
            Ok(cap_chars(&output, OUTPUT_CAP_CHARS))
        }
        Err(e) if e == "interrupted" => {
            // Interrupted (kill/pause/stop signalled the child's own
            // channel): Killed, never Stopped.
            set_killed_unless_completed(&runner.registry, &child_id).await;
            append_external_note(
                &child_id,
                "external_result",
                kind,
                &cap_chars(&e, NOTE_CAP_CHARS),
            );
            Err(e)
        }
        Err(e) => {
            set_status_if_running(&runner.registry, &child_id, AgentStatus::Stopped).await;
            append_external_note(
                &child_id,
                "external_result",
                kind,
                &cap_chars(&e, NOTE_CAP_CHARS),
            );
            Err(e)
        }
    }
}

// ---------------- Tools ----------------

/// Tools in this module that require a non-empty `reason` argument
/// (enforced by the main dispatcher's reason-required bridge).
pub const REASON_TOOLS: &[&str] = &["subagent_fork", "subagent_external"];

/// Tool definitions for the subagent-extension tools. `subagent_fork`
/// and `subagent_external` are execution tools (reason-required);
/// `list_subagent_models` is a read-only meta tool.
pub fn tool_definitions() -> Vec<ToolDef> {
    vec![
        ToolDef {
            name: "subagent_fork".to_string(),
            description:
                "Fork the current agent's session log at its last completed turn into a new \
                 child agent that inherits that history and runs `task` in the background. \
                 Returns the child agent id."
                    .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "task": {"type": "string"},
                    "reason": {"type": "string"}
                },
                "required": ["task", "reason"]
            }),
        },
        ToolDef {
            name: "subagent_external".to_string(),
            description: "Run `prompt` on an external provider as a registered child agent and \
                 return its output: provider is one of codex (codex exec), claude-code \
                 (claude -p), acp (AGENT0_ACP_AGENT_CMD agent over NDJSON), or sdk \
                 (this binary's `sdk` server). Times out after 600s."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "provider": {"type": "string", "enum": ["codex", "claude-code", "acp", "sdk"]},
                    "prompt": {"type": "string"},
                    "reason": {"type": "string"}
                },
                "required": ["provider", "prompt", "reason"]
            }),
        },
        ToolDef {
            name: "list_subagent_models".to_string(),
            description: "List external subagent providers (codex, claude-code, acp, sdk) and \
                 whether each is installed/configured on this machine."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {}
            }),
        },
    ]
}

fn availability_line(kind: ExternalKind) -> String {
    if kind == ExternalKind::Acp {
        return match std::env::var("AGENT0_ACP_AGENT_CMD") {
            Ok(cmd) if !cmd.trim().is_empty() => {
                format!("acp: {cmd} (AGENT0_ACP_AGENT_CMD)")
            }
            _ => "acp: not configured (set AGENT0_ACP_AGENT_CMD)".to_string(),
        };
    }
    match availability(kind) {
        Some(p) => format!("{}: {}", kind.as_str(), p.display()),
        None => format!("{}: not installed", kind.as_str()),
    }
}

fn list_subagent_models_text() -> String {
    [
        ExternalKind::Codex,
        ExternalKind::ClaudeCode,
        ExternalKind::Acp,
        ExternalKind::Sdk,
    ]
    .iter()
    .map(|k| availability_line(*k))
    .collect::<Vec<_>>()
    .join("\n")
}

/// Bridge for the subagent-extension tools. Returns `None` for any
/// tool this module does not own, so the main dispatcher can fall
/// through to its other handlers.
pub async fn execute(runner: &Runner, call: &ToolCall) -> Option<String> {
    match call.name.as_str() {
        "subagent_fork" => {
            let task = call
                .arguments
                .get("task")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if task.trim().is_empty() {
                return Some("error: subagent_fork requires a non-empty task".to_string());
            }
            Some(match fork_subagent(runner, task).await {
                Ok(child_id) => {
                    let named = {
                        let reg = runner.registry.lock().await;
                        crate::agent::display_named(&reg, &child_id)
                    };
                    format!(
                        "subagent forked: {named} (parent {}, task: {})",
                        runner.agent_id,
                        cap_chars(task, 200)
                    )
                }
                Err(e) => format!("error: {e}"),
            })
        }
        "subagent_external" => {
            let provider = call
                .arguments
                .get("provider")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let prompt = call
                .arguments
                .get("prompt")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let Some(kind) = ExternalKind::parse(provider) else {
                return Some(format!(
                    "error: unknown external provider {provider:?} \
                     (expected codex|claude-code|acp|sdk)"
                ));
            };
            if prompt.trim().is_empty() {
                return Some("error: subagent_external requires a non-empty prompt".to_string());
            }
            Some(match run_external(runner, kind, prompt).await {
                Ok(output) => output,
                Err(e) => format!("error: {e}"),
            })
        }
        "list_subagent_models" => Some(list_subagent_models_text()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(seq: u64, event: SessionEvent) -> Envelope {
        Envelope {
            seq,
            time_ms: 0,
            ignorable: false,
            event,
        }
    }

    #[test]
    fn external_kind_roundtrip_and_aliases() {
        for (kind, s) in [
            (ExternalKind::Codex, "codex"),
            (ExternalKind::ClaudeCode, "claude-code"),
            (ExternalKind::Acp, "acp"),
            (ExternalKind::Sdk, "sdk"),
        ] {
            assert_eq!(kind.as_str(), s);
            assert_eq!(ExternalKind::parse(s), Some(kind));
        }
        assert_eq!(
            ExternalKind::parse("claude"),
            Some(ExternalKind::ClaudeCode)
        );
        assert_eq!(
            ExternalKind::parse(" CLAUDE "),
            Some(ExternalKind::ClaudeCode)
        );
        assert_eq!(
            ExternalKind::parse("Claude-Code"),
            Some(ExternalKind::ClaudeCode)
        );
        assert_eq!(ExternalKind::parse("nope"), None);
        assert_eq!(ExternalKind::parse(""), None);
    }

    #[test]
    fn availability_shape_no_panic() {
        for kind in [
            ExternalKind::Codex,
            ExternalKind::ClaudeCode,
            ExternalKind::Acp,
            ExternalKind::Sdk,
        ] {
            let _ = availability(kind);
            let line = availability_line(kind);
            assert!(
                line.starts_with(&format!("{}:", kind.as_str())),
                "line for {kind:?}: {line}"
            );
        }
        // This binary always exists as the sdk provider.
        assert!(availability(ExternalKind::Sdk).is_some());
        // Acp falls back to sh / the env command, so it is always Some.
        assert!(availability(ExternalKind::Acp).is_some());
    }

    #[test]
    fn cli_args_pure() {
        assert_eq!(build_codex_args("do it"), vec!["exec", "do it"]);
        assert_eq!(build_claude_args("do it"), vec!["-p", "do it"]);
    }

    #[test]
    fn completed_turn_end_seq_cases() {
        let events = vec![
            env(10, SessionEvent::UserMessage { text: "a".into() }),
            env(
                11,
                SessionEvent::TurnEnd {
                    reason: "done".into(),
                },
            ),
            env(12, SessionEvent::UserMessage { text: "b".into() }),
            env(
                13,
                SessionEvent::TurnEnd {
                    reason: "done".into(),
                },
            ),
            env(14, SessionEvent::UserMessage { text: "c".into() }),
        ];
        assert_eq!(completed_turn_end_seq(&events), Some(13));
        assert_eq!(fork_at_index(&events), Some(3));

        let open = vec![env(0, SessionEvent::UserMessage { text: "x".into() })];
        assert_eq!(completed_turn_end_seq(&open), None);
        assert_eq!(fork_at_index(&open), None);
        assert_eq!(completed_turn_end_seq(&[]), None);
    }

    #[test]
    fn cap_and_tail_helpers() {
        assert_eq!(cap_chars("abcdef", 3), "abc");
        assert_eq!(cap_chars("ab", 5), "ab");
        assert_eq!(tail_chars("abcdef", 3), "def");
        assert_eq!(tail_chars("ab", 5), "ab");
        // Unicode-safe: never splits a char.
        assert_eq!(cap_chars("héllo", 2), "hé");
    }

    #[test]
    fn id_matching_and_result_text() {
        assert!(id_matches(&json!({"id": 2}), 2));
        assert!(id_matches(&json!({"id": "2"}), 2));
        assert!(!id_matches(&json!({"id": 1}), 2));
        assert!(!id_matches(&json!({"method": "session/update"}), 2));

        assert_eq!(
            result_text(&json!({"result": {"text": "hi"}})).as_deref(),
            Some("hi")
        );
        assert_eq!(
            result_text(&json!({"result": "bare"})).as_deref(),
            Some("bare")
        );
        assert_eq!(
            result_text(&json!({"result": {"content": [{"text": "a"}, {"text": "b"}]}})).as_deref(),
            Some("ab")
        );
        assert_eq!(result_text(&json!({"result": {"other": 1}})), None);
        assert_eq!(
            error_text(&json!({"error": {"code": -1}})).as_deref(),
            Some("{\"code\":-1}")
        );
    }

    #[test]
    fn acp_frame_extraction() {
        let new_resp = json!({"jsonrpc": "2.0", "id": 2, "result": {"sessionId": "s-1"}});
        assert_eq!(acp_session_id(&new_resp).as_deref(), Some("s-1"));

        let chunk = json!({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": "hello "},
            }},
        });
        assert_eq!(acp_chunk_text(&chunk).as_deref(), Some("hello "));

        let other_update = json!({
            "method": "session/update",
            "params": {"update": {
                "sessionUpdate": "tool_call",
                "content": {"type": "text", "text": "ignored"},
            }},
        });
        // A typed non-chunk update must not leak in as text.
        assert_eq!(acp_chunk_text(&other_update), None);

        let unrelated = json!({"method": "session/prompt", "params": {}});
        assert_eq!(acp_chunk_text(&unrelated), None);
    }

    #[test]
    fn tool_definitions_shape_and_reason_tools() {
        let defs = tool_definitions();
        let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(
            names,
            vec!["subagent_fork", "subagent_external", "list_subagent_models"]
        );
        for def in &defs {
            assert_eq!(def.parameters["type"], "object");
        }
        let fork = &defs[0];
        assert_eq!(fork.parameters["required"], json!(["task", "reason"]));
        let ext = &defs[1];
        assert_eq!(
            ext.parameters["required"],
            json!(["provider", "prompt", "reason"])
        );
        assert!(REASON_TOOLS.contains(&"subagent_fork"));
        assert!(REASON_TOOLS.contains(&"subagent_external"));
        assert!(!REASON_TOOLS.contains(&"list_subagent_models"));
    }

    #[test]
    fn list_models_text_has_all_providers() {
        let text = list_subagent_models_text();
        for want in ["codex:", "claude-code:", "acp:", "sdk:"] {
            assert!(text.contains(want), "missing {want} in {text}");
        }
        assert_eq!(text.lines().count(), 4);
    }
}
