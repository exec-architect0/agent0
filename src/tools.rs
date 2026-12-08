//! Typed tool schemas + unified sequential dispatcher.
//! Every execution tool REQUIRES a non-empty `reason` ("nan"/"none" allowed
//! as explicit trivial-action acknowledgment). The dispatcher reserves a
//! monotonic exec_id, executes, then logs command+reason+raw output into
//! the canonical notebook and the immutable raw log — in order.

use crate::agent::{spawn_subagent, Registry, Runner};
use crate::config::{now_unix, truncate};
use crate::notebook::Notebook;
use crate::provider::{ToolCall, ToolDef};
use anyhow::Result;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::Mutex;

pub struct ToolOutcome {
    pub text: String,
    pub exec_id: u64,
    pub compaction_requested: bool,
}

fn reason_prop() -> Value {
    json!({"type":"string","description":"REQUIRED non-empty: brief decision rationale for this call, or \"nan\"/\"none\" to explicitly acknowledge a trivial/routine action (e.g. cd, ls). Empty/missing reason is rejected."})
}

pub fn tool_definitions() -> Vec<ToolDef> {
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
        exec("shell", "Run a shell command (sh -c) in the working directory. Output is logged unstripped; truncated preview goes to the notebook.",
            p(&[("command", s("Shell command line")), ("timeout_ms", i("Optional timeout ms (default 120000)"))]), &["command"]),
        exec("read_file", "Read a file (optionally line-sliced).",
            p(&[("path", s("File path")), ("start_line", i("1-indexed start line")), ("end_line", i("1-indexed end line, inclusive"))]), &["path"]),
        exec("write_file", "Write (create/overwrite) a file with content.",
            p(&[("path", s("File path")), ("content", s("Full file content"))]), &["path", "content"]),
        exec("edit_file", "Replace exactly one occurrence of old_text with new_text in a file.",
            p(&[("path", s("File path")), ("old_text", s("Exact text to replace")), ("new_text", s("Replacement text"))]), &["path", "old_text", "new_text"]),
        exec("grep", "Search file contents with a regex. Skips .git/target/node_modules.",
            p(&[("pattern", s("Regex pattern")), ("path", s("Optional directory/file (default .)"))]), &["pattern"]),
        exec("glob", "Find files matching a glob pattern (** supported).",
            p(&[("pattern", s("Glob pattern, e.g. src/**/*.rs"))]), &["pattern"]),
        exec("lsp_diagnostics", "Run the auto-detected language server's diagnostics for a file.",
            p(&[("path", s("File path"))]), &["path"]),
        exec("lsp_definition", "Go-to-definition via LSP (1-indexed line).",
            p(&[("path", s("File path")), ("line", i("1-indexed line")), ("character", i("0-indexed character"))]), &["path", "line", "character"]),
        exec("lsp_references", "Find references via LSP (1-indexed line).",
            p(&[("path", s("File path")), ("line", i("1-indexed line")), ("character", i("0-indexed character"))]), &["path", "line", "character"]),
        exec("mcp_call", "Call a tool on a connected MCP server (stdio/http/sse).",
            p(&[("server", s("MCP server name")), ("tool", s("Tool name")), ("arguments", json!({"type":"object","description":"Tool arguments"}))]), &["server", "tool"]),
        exec("mcp_list_tools", "List tools exposed by a connected MCP server (server name). Use before mcp_call to discover tool names/schemas.",
            p(&[("server", s("MCP server name"))]), &["server"]),
        exec("group_set_state", "Set a job group's lifecycle state: RUNNING | STOPPED | COMPLETED | ARCHIVED.",
            p(&[("group_id", s("Job group id")), ("state", s("RUNNING|STOPPED|COMPLETED|ARCHIVED"))]), &["group_id", "state"]),
        exec("board_send", "Send a message on the scoped board (parent<->child or same-group peers only; otherwise routed via your group monitor/parent). Delivered with the recipient's next tool result (run-then-deliver).",
            p(&[("to", s("Recipient agent id (or \"lead\"/\"parent\")")), ("message", s("Message body"))]), &["to", "message"]),
        exec("delegate", "Delegate work: creates a Job Group (Monitor/Lead + peers for multi-agent tasks), spawns sub-agent(s) with isolated notebooks, optionally git-worktree isolated. Returns group/agent ids immediately.",
            p(&[("task", s("Overall delegated task")), ("peer_tasks", json!({"type":"array","items":{"type":"string"},"description":"Per-peer tasks (1 = single agent; >=2 adds a sleeping Monitor)"})), ("worktree_isolated", json!({"type":"boolean","description":"Use git worktrees for concurrent writers (default true for >1 peer)"})), ("disjoint_paths", json!({"type":"array","items":{"type":"string"},"description":"Disjoint path sets per peer when not worktree-isolating"}))]), &["task"]),
        exec("escalate_to_lead", "Wake your job group's Monitor/Lead with a message (stall, conflict, boundary question).",
            p(&[("message", s("What needs the lead"))]), &["message"]),
        exec("wake_agent", "Wake a preserved sub-agent (injects paused-mid-run vs after-parent-completed lifecycle note; it re-verifies files).",
            p(&[("agent_id", s("Agent id to wake"))]), &["agent_id"]),
        exec("load_skill", "Load a SKILL.md body on demand (progressive loading).",
            p(&[("name", s("Skill name"))]), &["name"]),
        exec("request_compaction", "Request immediate context compaction (same as /compact). Boots a fresh agent with handoff + compacted notebook + git snapshot.",
            p(&[]), &[]),
        // --- Notebook / raw-log meta tools (no reason required; they ARE the audit trail) ---
        meta("notebook_read_slice", "Read canonical notebook cells [start,end) (0-indexed positional). Notebook is hidden at startup — fetch on demand.",
            p(&[("start", i("Start index")), ("end", i("End index exclusive"))]), &["start", "end"]),
        meta("notebook_search", "Substring search over notebook cells (commands, reasons, outputs, footnotes).",
            p(&[("query", s("Search text"))]), &["query"]),
        meta("notebook_grep", "Regex search over notebook cells.",
            p(&[("pattern", s("Regex pattern"))]), &["pattern"]),
        meta("raw_log_read", "Read the EXACT unstripped output for an exec_id (optionally char-sliced [start,end)).",
            p(&[("exec_id", i("Exec id")), ("start", i("Optional char start")), ("end", i("Optional char end"))]), &["exec_id"]),
        meta("raw_log_search", "Search the immutable unstripped raw log; returns exec_id + snippet hits.",
            p(&[("query", s("Search text"))]), &["query"]),
        meta("notebook_delete_reason", "Erase ONLY the reason string of a noisy/trivial cell. The command is never deleted.",
            p(&[("exec_id", i("Exec id"))]), &["exec_id"]),
        meta("notebook_edit_note", "Append a footnote/correction to an earlier cell. Diff-preserving: commands and failure history are never overwritten. (No insert tool — indices never shift.)",
            p(&[("exec_id", i("Exec id")), ("footnote", s("Footnote text"))]), &["exec_id", "footnote"]),
    ]
}

/// Tools that require `reason`.
const REASON_REQUIRED: &[&str] = &[
    "shell",
    "read_file",
    "write_file",
    "edit_file",
    "grep",
    "glob",
    "lsp_diagnostics",
    "lsp_definition",
    "lsp_references",
    "mcp_call",
    "mcp_list_tools",
    "group_set_state",
    "board_send",
    "delegate",
    "escalate_to_lead",
    "wake_agent",
    "load_skill",
    "request_compaction",
];

pub fn validate_reason(tool: &str, args: &Value) -> Result<String> {
    if !REASON_REQUIRED.contains(&tool) {
        return Ok(args
            .get("reason")
            .and_then(|r| r.as_str())
            .unwrap_or("")
            .to_string());
    }
    let reason = args.get("reason").and_then(|r| r.as_str()).unwrap_or("");
    if reason.trim().is_empty() {
        anyhow::bail!("tool '{tool}' requires a non-empty `reason` field (brief rationale, or \"nan\"/\"none\" for trivial actions)");
    }
    Ok(reason.to_string())
}

pub async fn dispatch(runner: &Runner, call: &ToolCall) -> ToolOutcome {
    let tool = call.name.clone();
    let args = call.arguments.clone();
    let reason_check = validate_reason(&tool, &args);

    // Reserve exec_id BEFORE execution (monotonic, sequential dispatcher).
    let exec_id = {
        let mut nb = runner.notebook.lock().await;
        nb.reserve()
    };

    let (output, compaction_requested) = match reason_check {
        Err(e) => (
            format!("ERROR: {e:#}\nYour call was: {} {}", tool, args),
            false,
        ),
        Ok(_reason) => match execute(runner, &tool, &args).await {
            Ok((text, comp)) => (text, comp),
            Err(e) => (format!("ERROR: {e:#}"), false),
        },
    };

    let summary = command_summary(&tool, &args);
    let reason = validate_reason(&tool, &args).ok();
    {
        let mut nb = runner.notebook.lock().await;
        nb.record(exec_id, "tool", &tool, reason, &summary, &output);
    }
    ToolOutcome {
        text: truncate(&output, 12000),
        exec_id,
        compaction_requested,
    }
}

fn command_summary(tool: &str, args: &Value) -> String {
    let get = |k: &str| {
        args.get(k)
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string()
    };
    match tool {
        "shell" => get("command"),
        "read_file" | "write_file" | "edit_file" | "lsp_diagnostics" | "lsp_definition"
        | "lsp_references" => get("path"),
        "grep" => format!("grep {}", get("pattern")),
        "glob" => format!("glob {}", get("pattern")),
        "board_send" => format!("board->{}: {}", get("to"), truncate(&get("message"), 120)),
        "delegate" => format!("delegate: {}", truncate(&get("task"), 160)),
        "notebook_edit_note" => format!(
            "footnote exec {}: {}",
            args.get("exec_id").and_then(|v| v.as_u64()).unwrap_or(0),
            truncate(&get("footnote"), 120)
        ),
        _ => truncate(&args.to_string(), 200),
    }
}

fn arg_str(args: &Value, k: &str) -> String {
    args.get(k)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}
fn arg_u64(args: &Value, k: &str, default: u64) -> u64 {
    args.get(k).and_then(|v| v.as_u64()).unwrap_or(default)
}
fn resolve(cwd: &Path, p: &str) -> PathBuf {
    let path = Path::new(p);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    }
}

/// Lexical normalization: collapse `.`/`..` without touching the filesystem,
/// so `slice/../escape` cannot pass the disjoint-path prefix check.
fn normalize_path(p: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Disjoint-path confinement (non-worktree mode): if the calling agent is a
/// peer in a group with disjoint_paths and no worktree isolation, writes are
/// confined to that peer's slice (peers[i] <-> disjoint_paths[i]).
async fn check_disjoint_write(runner: &Runner, path: &Path) -> Result<()> {
    let reg = runner.registry.lock().await;
    let Some(a) = reg.agents.get(&runner.agent_id) else {
        return Ok(());
    };
    let Some(gid) = a.job_group.clone() else {
        return Ok(());
    };
    let Some(g) = reg.groups.get(&gid) else {
        return Ok(());
    };
    if g.worktree_isolated || g.disjoint_paths.is_empty() {
        return Ok(());
    }
    let Some(idx) = g.peers.iter().position(|p| p == &runner.agent_id) else {
        return Ok(());
    };
    let Some(prefix) = g.disjoint_paths.get(idx) else {
        anyhow::bail!(
            "disjoint-path mode: no path slice assigned to agent {} in group {gid}; writes denied",
            runner.agent_id
        );
    };
    let allowed = normalize_path(&resolve(&runner.cwd, prefix));
    let target = normalize_path(&resolve(&runner.cwd, path.to_str().unwrap_or("")));
    if target.starts_with(&allowed) {
        Ok(())
    } else {
        anyhow::bail!(
            "disjoint-path confinement: agent {} may only write under {} (group {gid} slice); denied: {}",
            runner.agent_id, allowed.display(), target.display()
        );
    }
}

async fn execute(runner: &Runner, tool: &str, args: &Value) -> Result<(String, bool)> {
    let cwd = runner.cwd.clone();
    match tool {
        "shell" => {
            let command = arg_str(args, "command");
            if command.trim().is_empty() {
                anyhow::bail!("shell: empty command");
            }
            let timeout_ms = arg_u64(args, "timeout_ms", 120_000);
            let child = tokio::process::Command::new("sh")
                .arg("-c")
                .arg(&command)
                .current_dir(&cwd)
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .kill_on_drop(true)
                .spawn()?;
            let out = tokio::time::timeout(
                std::time::Duration::from_millis(timeout_ms),
                child.wait_with_output(),
            )
            .await
            .map_err(|_| anyhow::anyhow!("shell timed out after {timeout_ms}ms"))??;
            let mut text = String::from_utf8_lossy(&out.stdout).to_string();
            let err = String::from_utf8_lossy(&out.stderr).to_string();
            if !err.is_empty() {
                text.push_str(&format!("\n[stderr]\n{err}"));
            }
            text.push_str(&format!(
                "\n[exit {} in {}]",
                out.status.code().unwrap_or(-1),
                cwd.display()
            ));
            Ok((text, false))
        }
        "read_file" => {
            let path = resolve(&cwd, &arg_str(args, "path"));
            let content = tokio::fs::read_to_string(&path).await?;
            let start = arg_u64(args, "start_line", 1).max(1) as usize;
            let end = arg_u64(args, "end_line", usize::MAX as u64) as usize;
            let mut out = Vec::new();
            for (i, line) in content.lines().enumerate() {
                let ln = i + 1;
                if ln >= start && ln <= end {
                    out.push(format!("{ln}: {line}"));
                }
            }
            Ok((out.join("\n"), false))
        }
        "write_file" => {
            let path = resolve(&cwd, &arg_str(args, "path"));
            check_disjoint_write(runner, &path).await?;
            if let Some(parent) = path.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }
            let content = arg_str(args, "content");
            tokio::fs::write(&path, &content).await?;
            Ok((
                format!("wrote {} ({} bytes)", path.display(), content.len()),
                false,
            ))
        }
        "edit_file" => {
            let path = resolve(&cwd, &arg_str(args, "path"));
            check_disjoint_write(runner, &path).await?;
            let content = tokio::fs::read_to_string(&path).await?;
            let old = arg_str(args, "old_text");
            let new = arg_str(args, "new_text");
            if old.is_empty() {
                anyhow::bail!("edit_file: empty old_text");
            }
            let count = content.matches(&old).count();
            if count == 0 {
                anyhow::bail!("edit_file: old_text not found in {}", path.display());
            }
            if count > 1 {
                anyhow::bail!("edit_file: old_text occurs {count} times; refusing ambiguous edit");
            }
            let updated = content.replacen(&old, &new, 1);
            tokio::fs::write(&path, &updated).await?;
            Ok((format!("edited {}", path.display()), false))
        }
        "grep" => {
            let pattern = arg_str(args, "pattern");
            let base = resolve(&cwd, &arg_str(args, "path")).if_empty(cwd.clone());
            let re = regex::Regex::new(&pattern)?;
            let mut hits = Vec::new();
            collect_grep(&base, &re, &mut hits, 0);
            if hits.is_empty() {
                Ok(("(no matches)".into(), false))
            } else {
                Ok((hits.join("\n"), false))
            }
        }
        "glob" => {
            let pattern = arg_str(args, "pattern");
            let mut hits = Vec::new();
            collect_glob(&cwd, &pattern, &mut hits, 0);
            hits.sort();
            hits.dedup();
            Ok((
                if hits.is_empty() {
                    "(no matches)".into()
                } else {
                    hits.join("\n")
                },
                false,
            ))
        }
        "lsp_diagnostics" => {
            let path = resolve(&cwd, &arg_str(args, "path"));
            Ok((crate::lsp::run_diagnostics(&path, &cwd).await?, false))
        }
        "lsp_definition" => {
            let path = resolve(&cwd, &arg_str(args, "path"));
            Ok((
                crate::lsp::run_definition(
                    &path,
                    &cwd,
                    arg_u64(args, "line", 1) as u32,
                    arg_u64(args, "character", 0) as u32,
                )
                .await?,
                false,
            ))
        }
        "lsp_references" => {
            let path = resolve(&cwd, &arg_str(args, "path"));
            Ok((
                crate::lsp::run_references(
                    &path,
                    &cwd,
                    arg_u64(args, "line", 1) as u32,
                    arg_u64(args, "character", 0) as u32,
                )
                .await?,
                false,
            ))
        }
        "mcp_list_tools" => {
            let server = arg_str(args, "server");
            match mcp_list_tools_via_pool(&server).await {
                Ok(text) => Ok((text, false)),
                Err(e) => Ok((format!("ERROR: {e:#}"), false)),
            }
        }
        "group_set_state" => {
            let gid = arg_str(args, "group_id");
            let state_s = arg_str(args, "state").to_uppercase();
            let state = match state_s.as_str() {
                "RUNNING" => crate::agent::JobGroupState::Running,
                "STOPPED" => crate::agent::JobGroupState::Stopped,
                "COMPLETED" => crate::agent::JobGroupState::Completed,
                "ARCHIVED" => crate::agent::JobGroupState::Archived,
                other => anyhow::bail!(
                    "invalid group state '{other}' (RUNNING|STOPPED|COMPLETED|ARCHIVED)"
                ),
            };
            let mut reg = runner.registry.lock().await;
            Ok((reg.set_group_state(&gid, state)?, false))
        }
        "mcp_call" => {
            // MCP clients live in the MCP pool attached to the runner via
            // a global-ish registry in main/tui: stored in Runner-adjacent
            // static would tangle lifetimes; instead dispatch consults
            // the process MCP pool.
            let server = arg_str(args, "server");
            let mtool = arg_str(args, "tool");
            let margs = args.get("arguments").cloned().unwrap_or(json!({}));
            match mcp_call_via_pool(&server, &mtool, margs).await {
                Ok(text) => Ok((text, false)),
                Err(e) => Ok((format!("ERROR: {e:#}"), false)),
            }
        }
        "board_send" => {
            let to_raw = arg_str(args, "to");
            let message = arg_str(args, "message");
            let mut reg = runner.registry.lock().await;
            let to = resolve_recipient_locked(&to_raw, runner, &reg);
            let mut board = runner.board.lock().await;
            let result = match board.send(&runner.agent_id, &to, &message, &reg) {
                Ok(text) => Ok((text, false)),
                Err(e) => Ok((format!("ERROR: {e:#}"), false)),
            };
            reg.touch(&runner.agent_id);
            result
        }
        "delegate" => {
            let task = arg_str(args, "task");
            let peer_tasks: Vec<String> = args
                .get("peer_tasks")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_else(|| vec![task.clone()]);
            let disjoint: Vec<String> = args
                .get("disjoint_paths")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let worktree_iso = args
                .get("worktree_isolated")
                .and_then(|v| v.as_bool())
                .unwrap_or(peer_tasks.len() > 1);
            let (gid, monitor, peers) = {
                let mut reg = runner.registry.lock().await;
                reg.create_job_group(
                    &runner.agent_id,
                    &task,
                    &peer_tasks,
                    &disjoint,
                    worktree_iso,
                    &cwd,
                )?
            };
            // Monitor alignment run: the lead gets a real (short) runner to
            // align boundaries with peers via the board, then sleeps again
            // (spawn_subagent parks monitors back to SleepingMonitor).
            if let Some(mid) = &monitor {
                let _ = crate::agent::wake_monitor_runner(
                    runner.registry.clone(),
                    runner.board.clone(),
                    runner.provider.clone(),
                    runner.config.clone(),
                    runner.interrupt.clone(),
                    runner.system_prompt.clone(),
                    mid,
                    "initial alignment: contact peers, confirm boundaries/disjoint paths, then sleep",
                )
                .await;
            }
            // spawn peers
            let mut spawned = Vec::new();
            let mut spawn_failures: Vec<String> = Vec::new();
            for (pid, ptask) in peers.iter().zip(peer_tasks.iter()) {
                let agent_cwd = {
                    let reg = runner.registry.lock().await;
                    reg.agents
                        .get(pid)
                        .map(|a| PathBuf::from(&a.cwd))
                        .unwrap_or_else(|| cwd.clone())
                };
                match spawn_subagent(
                    &runner.agent_id,
                    ptask,
                    agent_cwd,
                    runner.provider.clone(),
                    runner.config.clone(),
                    runner.registry.clone(),
                    runner.board.clone(),
                    runner.interrupt.clone(),
                    runner.system_prompt.clone(),
                    pid.clone(),
                ) {
                    Ok(_) => spawned.push(pid.clone()),
                    Err(e) => spawn_failures.push(format!("{pid}: {e:#}")),
                }
            }
            Ok((format!("job group {gid} RUNNING\nmonitor: {}\npeers: {}\nworktree_isolated: {} disjoint_paths: {:?}{}", monitor.as_deref().unwrap_or("(none — single agent)"), spawned.join(", "), worktree_iso, disjoint, if spawn_failures.is_empty() { String::new() } else { format!("\nspawn failures: {}", spawn_failures.join("; ")) }), false))
        }
        "escalate_to_lead" => {
            let message = arg_str(args, "message");
            let lead;
            let text;
            {
                let reg = runner.registry.lock().await;
                lead = reg
                    .monitor_of(&runner.agent_id)
                    .or_else(|| {
                        reg.agents
                            .get(&runner.agent_id)
                            .and_then(|a| a.parent.clone())
                    })
                    .ok_or_else(|| anyhow::anyhow!("no lead/parent to escalate to"))?;
                let mut board = runner.board.lock().await;
                text = board.send(
                    &runner.agent_id,
                    &lead,
                    &format!("ESCALATION: {message}"),
                    &reg,
                )?;
            }
            // Spawn the lead's runner (no-op if already running). Only monitors
            // get a runner here; a plain parent lead just receives the board msg.
            let is_monitor = {
                let reg = runner.registry.lock().await;
                reg.agents.get(&lead).map(|a| a.is_monitor).unwrap_or(false)
            };
            let spawned_note = if is_monitor {
                let ok = crate::agent::wake_monitor_runner(
                    runner.registry.clone(),
                    runner.board.clone(),
                    runner.provider.clone(),
                    runner.config.clone(),
                    runner.interrupt.clone(),
                    runner.system_prompt.clone(),
                    &lead,
                    &format!("escalate_to_lead from {}: {message}", runner.agent_id),
                )
                .await;
                if ok {
                    format!("\nlead {lead} runner woken")
                } else {
                    format!("\nlead {lead} already running")
                }
            } else {
                format!("\nlead {lead} notified via board")
            };
            Ok((format!("{text}{spawned_note}"), false))
        }
        "wake_agent" => {
            let agent_id = arg_str(args, "agent_id");
            // Registry wake injects the lifecycle note; it errors if already
            // RUNNING (double-spawn guard). Capture resume params, drop guard.
            let (msg, resume) = {
                let mut reg = runner.registry.lock().await;
                let msg = reg.wake_agent(&agent_id)?;
                let resume = reg.agents.get(&agent_id).map(|a| {
                    (
                        a.task.clone(),
                        std::path::PathBuf::from(&a.cwd),
                        a.is_monitor,
                        a.wake_note.clone().unwrap_or_default(),
                        a.paused_mid_run,
                    )
                });
                (msg, resume)
            };
            let mut note = msg;
            if let Some((task, agent_cwd, is_monitor, wake_note, was_paused)) = resume {
                let prompt = if is_monitor {
                    format!("{task}\n\n{wake_note}")
                } else {
                    format!("{task}\n\n{wake_note}\n\n(Resumed after wake: re-verify modified files, then continue the task from your notebook — use notebook_search/read_slice for prior state.)")
                };
                match crate::agent::spawn_subagent(
                    &runner.agent_id,
                    &prompt,
                    agent_cwd,
                    runner.provider.clone(),
                    runner.config.clone(),
                    runner.registry.clone(),
                    runner.board.clone(),
                    runner.interrupt.clone(),
                    runner.system_prompt.clone(),
                    agent_id.clone(),
                ) {
                    Ok(_) => note.push_str(&format!("\nspawned runner for {agent_id}")),
                    Err(e) => {
                        // Revert optimistic RUNNING flip (zombie-Running guard).
                        let mut reg = runner.registry.lock().await;
                        if let Some(a) = reg.agents.get_mut(&agent_id) {
                            a.status = if was_paused {
                                crate::agent::AgentStatus::Paused
                            } else {
                                crate::agent::AgentStatus::Stopped
                            };
                        }
                        let _ = reg.save();
                        note.push_str(&format!(
                            "\nspawn FAILED ({e:#}); agent {agent_id} left {:?}",
                            if was_paused {
                                crate::agent::AgentStatus::Paused
                            } else {
                                crate::agent::AgentStatus::Stopped
                            }
                        ));
                    }
                }
            }
            Ok((note, false))
        }
        "load_skill" => {
            let name = arg_str(args, "name");
            let skills = crate::skills::discover_skills(&cwd);
            match crate::skills::find_skill(&skills, &name) {
                Some(sk) => Ok((crate::skills::load_skill_body(sk)?, false)),
                None => Ok((
                    format!(
                        "ERROR: skill '{name}' not found. Available: {}",
                        skills
                            .iter()
                            .map(|s| s.name.clone())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                    false,
                )),
            }
        }
        "request_compaction" => Ok((
            "[compaction requested — running out-of-band compaction now]".into(),
            true,
        )),
        // notebook meta tools
        "notebook_read_slice" => {
            let nb = runner.notebook.lock().await;
            let start = arg_u64(args, "start", 0) as usize;
            let end = arg_u64(args, "end", usize::MAX as u64) as usize;
            Ok((Notebook::render_slice(&nb.read_slice(start, end)), false))
        }
        "notebook_search" => {
            let nb = runner.notebook.lock().await;
            Ok((
                Notebook::render_slice(&nb.search_notebook(&arg_str(args, "query"))),
                false,
            ))
        }
        "notebook_grep" => {
            let nb = runner.notebook.lock().await;
            match nb.grep_notebook(&arg_str(args, "pattern")) {
                Ok(cells) => Ok((Notebook::render_slice(&cells), false)),
                Err(e) => Ok((format!("ERROR: {e:#}"), false)),
            }
        }
        "raw_log_read" => {
            let nb = runner.notebook.lock().await;
            let exec_id = arg_u64(args, "exec_id", 0);
            let slice = if args.get("start").is_some() || args.get("end").is_some() {
                Some((
                    arg_u64(args, "start", 0) as usize,
                    arg_u64(args, "end", usize::MAX as u64) as usize,
                ))
            } else {
                None
            };
            match nb.read_raw_log(exec_id, slice) {
                Ok(t) => Ok((t, false)),
                Err(e) => Ok((format!("ERROR: {e:#}"), false)),
            }
        }
        "raw_log_search" => {
            let nb = runner.notebook.lock().await;
            match nb.search_raw_log(&arg_str(args, "query")) {
                Ok(hits) => Ok((
                    hits.iter()
                        .map(|(id, snip)| format!("[exec {id}] {snip}"))
                        .collect::<Vec<_>>()
                        .join("\n---\n"),
                    false,
                )),
                Err(e) => Ok((format!("ERROR: {e:#}"), false)),
            }
        }
        "notebook_delete_reason" => {
            let mut nb = runner.notebook.lock().await;
            match nb.delete_reason(arg_u64(args, "exec_id", 0)) {
                Ok(t) => Ok((t, false)),
                Err(e) => Ok((format!("ERROR: {e:#}"), false)),
            }
        }
        "notebook_edit_note" => {
            let mut nb = runner.notebook.lock().await;
            match nb.edit_note(arg_u64(args, "exec_id", 0), &arg_str(args, "footnote")) {
                Ok(t) => Ok((t, false)),
                Err(e) => Ok((format!("ERROR: {e:#}"), false)),
            }
        }
        other => Ok((format!("ERROR: unknown tool '{other}'"), false)),
    }
}

fn resolve_recipient_locked(to_raw: &str, runner: &Runner, reg: &Registry) -> String {
    match to_raw {
        "lead" | "monitor" => reg
            .monitor_of(&runner.agent_id)
            .unwrap_or_else(|| to_raw.to_string()),
        "parent" => reg
            .agents
            .get(&runner.agent_id)
            .and_then(|a| a.parent.clone())
            .unwrap_or_else(|| to_raw.to_string()),
        _ => to_raw.to_string(),
    }
}

trait IfEmpty {
    fn if_empty(self, other: PathBuf) -> PathBuf;
}
impl IfEmpty for PathBuf {
    fn if_empty(self, other: PathBuf) -> PathBuf {
        if self.as_os_str().is_empty() {
            other
        } else {
            self
        }
    }
}

fn skip_dir(name: &str) -> bool {
    matches!(
        name,
        ".git" | "target" | "node_modules" | ".venv" | "dist" | "build"
    )
}

fn collect_grep(base: &Path, re: &regex::Regex, hits: &mut Vec<String>, depth: usize) {
    if hits.len() > 300 || depth > 12 {
        return;
    }
    if base.is_file() {
        if let Ok(content) = std::fs::read_to_string(base) {
            for (i, line) in content.lines().enumerate() {
                if re.is_match(line) {
                    hits.push(format!("{}:{}: {}", base.display(), i + 1, line.trim()));
                    if hits.len() > 300 {
                        return;
                    }
                }
            }
        }
        return;
    }
    if let Ok(entries) = std::fs::read_dir(base) {
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            if p.is_dir() {
                if !skip_dir(&name) {
                    collect_grep(&p, re, hits, depth + 1);
                }
            } else if p
                .extension()
                .map(|e| e.to_str().map(|x| x.len() <= 12).unwrap_or(false))
                .unwrap_or(false)
            {
                collect_grep(&p, re, hits, depth + 1);
            }
        }
    }
}

fn collect_glob(base: &Path, pattern: &str, hits: &mut Vec<String>, depth: usize) {
    if depth > 14 {
        return;
    }
    if let Ok(entries) = std::fs::read_dir(base) {
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            if p.is_dir() {
                if !skip_dir(&name) {
                    collect_glob(&p, pattern, hits, depth + 1);
                }
            } else {
                let rel = p
                    .strip_prefix(base)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .to_string();
                // match against both relative-to-search-root and filename; base passed is cwd so rel is full-ish when base==cwd at top.
                let full = rel.clone();
                if glob_match(pattern, &full) || glob_match(pattern, &name) {
                    hits.push(p.display().to_string());
                }
            }
        }
    }
}

/// Minimal glob matcher supporting **, *, ?. Pattern matched against the path;
/// `**` crosses separators, `*` does not.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let pat: Vec<char> = pattern.chars().collect();
    let txt: Vec<char> = text.chars().collect();
    glob_rec(&pat, 0, &txt, 0)
}

fn glob_rec(p: &[char], mut pi: usize, t: &[char], mut ti: usize) -> bool {
    while pi < p.len() {
        match p[pi] {
            '*' => {
                let double = pi + 1 < p.len() && p[pi + 1] == '*';
                let next_pi = if double {
                    (pi + 2..p.len()).find(|&i| p[i] == '*').unwrap_or(p.len())
                } else {
                    pi + 1
                };
                // collapse consecutive stars handled by recursion attempts
                let rest_pat_start = if double { pi + 2 } else { pi + 1 };
                // `**/` may match zero directories (e.g. src/**/*.rs vs src/main.rs)
                if double
                    && rest_pat_start < p.len()
                    && p[rest_pat_start] == '/'
                    && glob_rec(p, rest_pat_start + 1, t, ti)
                {
                    return true;
                }
                if rest_pat_start >= p.len() {
                    // trailing star: ** matches all; * matches if no separator remains
                    if double {
                        return true;
                    }
                    return !t[ti..].contains(&'/');
                }
                let mut k = ti;
                loop {
                    if glob_rec(p, rest_pat_start, t, k) {
                        return true;
                    }
                    if k >= t.len() {
                        return false;
                    }
                    if !double && t[k] == '/' {
                        return false;
                    }
                    k += 1;
                    let _ = next_pi;
                }
            }
            '?' => {
                if ti >= t.len() || t[ti] == '/' {
                    return false;
                }
                pi += 1;
                ti += 1;
            }
            c => {
                if ti >= t.len() || t[ti] != c {
                    return false;
                }
                pi += 1;
                ti += 1;
            }
        }
    }
    ti == t.len()
}

// ---------------- MCP pool (process-wide, set at startup) ----------------

pub static MCP_POOL: std::sync::OnceLock<Arc<Mutex<HashMap<String, crate::mcp::McpClient>>>> =
    std::sync::OnceLock::new();

pub fn init_mcp_pool(map: HashMap<String, crate::mcp::McpClient>) {
    let _ = MCP_POOL.set(Arc::new(Mutex::new(map)));
}

pub async fn mcp_list_tools_via_pool(server: &str) -> Result<String> {
    let Some(pool) = MCP_POOL.get() else {
        anyhow::bail!("no MCP servers connected (none discovered/configured)")
    };
    let mut guard = pool.lock().await;
    if !guard.contains_key(server) {
        let names = guard.keys().cloned().collect::<Vec<_>>().join(", ");
        anyhow::bail!("MCP server '{server}' not connected; connected: {names}");
    }
    let client = guard.get_mut(server).expect("checked above");
    let tools = client.list_tools().await?;
    if tools.is_empty() {
        return Ok(format!("MCP server '{server}' exposes no tools"));
    }
    let lines: Vec<String> = tools
        .iter()
        .map(|t| {
            let name = t.get("name").and_then(|n| n.as_str()).unwrap_or("?");
            let desc = t.get("description").and_then(|d| d.as_str()).unwrap_or("");
            format!("- {name}: {desc}")
        })
        .collect();
    Ok(format!("tools on '{server}':\n{}", lines.join("\n")))
}

pub async fn mcp_call_via_pool(server: &str, tool: &str, args: Value) -> Result<String> {
    let Some(pool) = MCP_POOL.get() else {
        anyhow::bail!("no MCP servers connected (none discovered/configured)")
    };
    let mut guard = pool.lock().await;
    if !guard.contains_key(server) {
        let names = guard.keys().cloned().collect::<Vec<_>>().join(", ");
        anyhow::bail!("MCP server '{server}' not connected; connected: {names}");
    }
    let client = guard.get_mut(server).expect("checked above");
    client.call_tool(tool, args).await
}

pub fn now_str() -> String {
    let t = now_unix();
    format!("unix:{t}")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reason_enforcement() {
        assert!(validate_reason("shell", &json!({"command":"ls"})).is_err());
        assert!(validate_reason("shell", &json!({"command":"ls","reason":""})).is_err());
        assert!(validate_reason("shell", &json!({"command":"ls","reason":"  "})).is_err());
        assert!(validate_reason("shell", &json!({"command":"ls","reason":"nan"})).is_ok());
        assert!(validate_reason("shell", &json!({"command":"cd x","reason":"none"})).is_ok());
        assert!(validate_reason(
            "shell",
            &json!({"command":"rm x","reason":"cleanup build output"})
        )
        .is_ok());
        // meta tools exempt
        assert!(validate_reason("notebook_search", &json!({"query":"x"})).is_ok());
    }
    #[test]
    fn all_exec_tools_require_reason_in_schema() {
        for def in tool_definitions() {
            if REASON_REQUIRED.contains(&def.name.as_str()) {
                let req = def
                    .parameters
                    .get("required")
                    .and_then(|r| r.as_array())
                    .cloned()
                    .unwrap_or_default();
                assert!(
                    req.iter().any(|r| r.as_str() == Some("reason")),
                    "{} schema missing required reason",
                    def.name
                );
            }
        }
    }
    #[test]
    fn glob_matching() {
        assert!(glob_match("src/**/*.rs", "src/main.rs"));
        assert!(glob_match("src/**/*.rs", "src/a/b.rs"));
        assert!(!glob_match("src/**/*.rs", "src/main.py"));
        assert!(glob_match("*.toml", "Cargo.toml"));
        assert!(!glob_match("*.toml", "sub/Cargo.toml"));
        assert!(glob_match("**/*.rs", "a/b/c.rs"));
    }
    #[test]
    fn no_insert_tool_exists() {
        let names: Vec<String> = tool_definitions().iter().map(|t| t.name.clone()).collect();
        assert!(!names.iter().any(|n| n.contains("insert")));
    }
    // silence unused warnings for helpers used at runtime
    #[test]
    fn helpers_ok() {
        assert!(now_str().starts_with("unix:"));
        let _ = crate::config::ProviderConfig {
            id: "x".into(),
            display_name: "X".into(),
            base_url: String::new(),
            api_key: String::new(),
            model: String::new(),
            protocol: Default::default(),
            headers: HashMap::new(),
        };
    }
}
