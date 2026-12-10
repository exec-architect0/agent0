//! Typed tool schemas + unified sequential dispatcher.
//! Every execution tool REQUIRES a non-empty `reason` ("nan"/"none" allowed
//! as explicit trivial-action acknowledgment). The dispatcher reserves a
//! monotonic exec_id, executes, then logs command+reason+raw output into
//! the canonical notebook and the immutable raw log — in order.

use crate::agent::{Registry, Runner};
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

    let mut defs = vec![
        exec("shell", "Run a shell command (sh -c) in the working directory. Output is logged unstripped; truncated preview goes to the notebook.",
            p(&[("command", s("Shell command line")), ("timeout_ms", i("Optional timeout ms (default 120000)")), ("run_in_background", json!({"type":"boolean","description":"Run as a background job instead of waiting (use job_list/job_output/job_kill); returns job id immediately"}))]), &["command"]),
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
            p(&[("to", s("Recipient agent id, display label (L1G1A1 / A1), or \"lead\"/\"parent\"")), ("message", s("Message body"))]), &["to", "message"]),
        exec("delegate", "Delegate work: creates a Job Group. Give a goal + agent count and the group's Monitor/Lead splits it into per-peer assignments via the board before peers start; or pass explicit peer_tasks. >=2 agents adds a Monitor. Returns group/agent ids immediately.",
            p(&[("task", s("Overall delegated task / group goal")), ("agents", json!({"type":"integer","description":"Number of peers when peer_tasks omitted: Monitor splits goal into one subtask per peer (min 1; >=2 adds Monitor)"})), ("peer_tasks", json!({"type":"array","items":{"type":"string"},"description":"Explicit per-peer tasks (optional; overrides agents). 1 = single agent; >=2 adds a sleeping Monitor"})), ("worktree_isolated", json!({"type":"boolean","description":"Use git worktrees for concurrent writers (default true for >1 peer when cwd is a git work tree; otherwise degrades to shared cwd)"})), ("disjoint_paths", json!({"type":"array","items":{"type":"string"},"description":"Disjoint path sets per peer when not worktree-isolating"}))]), &["task"]),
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
        meta("list_group_agents", "List your job-group roster (monitor + peers with status/task), or your direct children if you are not in a group.",
            p(&[]), &[]),
    ];
    // Job-2 modules (dsh parity): aggregate every subsystem's tool surface.
    defs.extend(crate::session::tool_definitions());
    defs.extend(crate::jobs::tool_definitions());
    defs.extend(crate::terminal::tool_definitions());
    defs.extend(crate::web::tool_definitions());
    defs.extend(crate::document::tool_definitions());
    defs.extend(crate::ptc::tool_definitions());
    defs.extend(crate::workflow::tool_definitions());
    defs.extend(crate::goal::tool_definitions());
    defs.extend(crate::team::tool_definitions());
    defs.extend(crate::schedule::tool_definitions());
    defs.extend(crate::feedback::tool_definitions());
    defs.extend(crate::attachment::tool_definitions());
    defs.extend(crate::deliverables::tool_definitions());
    defs.extend(crate::workspace::tool_definitions());
    defs.extend(crate::interaction::tool_definitions());
    defs.extend(crate::subagent_ext::tool_definitions());
    defs.extend(crate::browser_use::tool_definitions());
    defs.extend(crate::computer_use::tool_definitions());
    defs.extend(crate::forge::tool_definitions());
    defs.extend(crate::im::tool_definitions());
    defs.extend(crate::connector::tool_definitions());
    defs.extend(crate::plugin::tool_definitions());
    defs.extend(crate::market::tool_definitions());
    defs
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
    // Job-2 module execution tools (reason-required tiers).
    "todo_write",
    "job_kill",
    "terminal_open",
    "terminal_send",
    "terminal_close",
    "web_search",
    "web_fetch",
    "document_convert",
    "document_render",
    "document_recalculate",
    "run_code",
    "workflow",
    "create_goal",
    "update_goal",
    "team_task_create",
    "team_task_update",
    "schedule_create",
    "schedule_edit",
    "feedback",
    "read_image",
    "present",
    "workspace_create",
    "ask_user_question",
    "exit_plan_mode",
    "subagent_fork",
    "subagent_external",
    "browser_call",
    "computer_call",
    "forge_list",
    "forge_view",
    "im_send",
    "connector_register",
    "plugin_manager",
    "plugin_market",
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

/// G3 schema validation (pure): look the tool up in `tool_definitions()`
/// and check required fields (present & non-null), property types
/// (integer accepts integral floats), and `additionalProperties: false`.
/// Unknown tools yield no violations (execute reports them). Meta tools too.
pub fn schema_violations(tool: &str, args: &Value) -> Vec<String> {
    let defs = tool_definitions();
    let Some(def) = defs.iter().find(|d| d.name == tool) else {
        return Vec::new();
    };
    let params = &def.parameters;
    let mut violations: Vec<String> = Vec::new();
    let Some(obj) = args.as_object() else {
        return vec![format!("arguments for '{tool}' must be a JSON object")];
    };
    if let Some(required) = params.get("required").and_then(|r| r.as_array()) {
        for req in required {
            let Some(name) = req.as_str() else { continue };
            match obj.get(name) {
                None => violations.push(format!("missing required field '{name}'")),
                Some(Value::Null) => {
                    violations.push(format!("required field '{name}' must be non-null"))
                }
                _ => {}
            }
        }
    }
    let props = params
        .get("properties")
        .and_then(|p| p.as_object())
        .cloned()
        .unwrap_or_default();
    let additional_false =
        params.get("additionalProperties").and_then(|v| v.as_bool()) == Some(false);
    for (key, val) in obj {
        let Some(schema) = props.get(key) else {
            if additional_false {
                violations.push(format!(
                    "unknown field '{key}' (additionalProperties=false)"
                ));
            }
            continue;
        };
        if let Some(ty) = schema.get("type").and_then(|t| t.as_str()) {
            let ok = match ty {
                "string" => val.is_string(),
                "number" => val.is_number(),
                "integer" => {
                    val.is_i64()
                        || val.is_u64()
                        || val
                            .as_f64()
                            .map(|f| f.is_finite() && f.fract() == 0.0)
                            .unwrap_or(false)
                }
                "boolean" => val.is_boolean(),
                "object" => val.is_object(),
                "array" => val.is_array(),
                _ => true,
            };
            if !ok {
                violations.push(format!("field '{key}' must be of type {ty}"));
            }
        }
    }
    violations
}

/// Permissions gate (item 4): returns Some(ERROR text) when the call is
/// denied, after schema validation and before execute/hooks.
async fn permission_denied(runner: &Runner, tool: &str, args: &Value) -> Option<String> {
    let perms = &runner.config.permissions;
    if perms.deny_tools.iter().any(|t| t == tool) {
        return Some(format!(
            "ERROR: tool '{tool}' is denied by config permissions (deny_tools)"
        ));
    }
    if tool == "shell" {
        let cmd = arg_str(args, "command").to_lowercase();
        for pat in &perms.shell_deny {
            if !pat.is_empty() && cmd.contains(&pat.to_lowercase()) {
                return Some(format!(
                    "ERROR: shell command matches shell_deny pattern '{pat}'"
                ));
            }
        }
    }
    if matches!(tool, "write_file" | "edit_file") && !perms.allow_write_outside_workspace {
        let target = normalize_path(&resolve(&runner.cwd, &arg_str(args, "path")));
        let base = normalize_path(&runner.cwd);
        if !target.starts_with(&base) {
            return Some(format!(
                "ERROR: {tool} path {} is outside workspace {} (allow_write_outside_workspace=false)",
                target.display(),
                base.display()
            ));
        }
    }
    if perms.confirm_tools.iter().any(|t| t == tool) {
        let summary = command_summary(tool, args);
        if let Err(e) = crate::approval::gate(runner, tool, args, &summary).await {
            return Some(format!("ERROR: approval denied for '{tool}': {e}"));
        }
    }
    None
}

/// Bridge to Job-2 subsystem modules: each owns disjoint tool names and
/// returns Some(text) when handled. Order is irrelevant (names disjoint).
/// Reason/schema/permission/hook gates in dispatch() already ran, and the
/// outcome is recorded by the dispatcher like every core tool.
async fn try_module_execute(runner: &Runner, call: &ToolCall) -> Option<String> {
    if let Some(s) = crate::session::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::jobs::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::terminal::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::web::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::document::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::ptc::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::workflow::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::goal::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::team::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::schedule::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::feedback::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::attachment::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::deliverables::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::workspace::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::interaction::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::subagent_ext::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::browser_use::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::computer_use::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::forge::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::im::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::connector::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::plugin::execute(runner, call).await {
        return Some(s);
    }
    if let Some(s) = crate::market::execute(runner, call).await {
        return Some(s);
    }
    None
}

pub fn dispatch<'a>(
    runner: &'a Runner,
    call: &'a ToolCall,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = ToolOutcome> + Send + 'a>> {
    Box::pin(dispatch_inner(runner, call))
}

async fn dispatch_inner(runner: &Runner, call: &ToolCall) -> ToolOutcome {
    let tool = call.name.clone();
    let args = call.arguments.clone();
    let reason_check = validate_reason(&tool, &args);

    // Reserve exec_id BEFORE execution (monotonic, sequential dispatcher).
    let exec_id = {
        let mut nb = runner.notebook.lock().await;
        nb.reserve()
    };

    let summary = command_summary(&tool, &args);
    let (output, compaction_requested) = match reason_check {
        Err(e) => (
            format!("ERROR: {e:#}\nYour call was: {} {}", tool, args),
            false,
        ),
        Ok(_reason_ok) => {
            // G3 schema validation (after reason, before execute).
            let violations = schema_violations(&tool, &args);
            if !violations.is_empty() {
                (
                    format!(
                        "ERROR: schema validation failed for tool '{tool}': {}\nYour call was: {} {}",
                        violations.join("; "),
                        tool,
                        args
                    ),
                    false,
                )
            } else if let Some(denied) = permission_denied(runner, &tool, &args).await {
                // Item 4 permissions (deny/confirm/shell_deny/workspace).
                (denied, false)
            } else {
                // Hooks: PreToolUse may block before execute.
                let pre_payload = json!({
                    "tool": tool,
                    "args": args,
                    "agent_id": runner.agent_id,
                    "cwd": runner.cwd.display().to_string(),
                    "exec_id": exec_id,
                });
                let pre = crate::hooks::run_event("PreToolUse", &pre_payload).await;
                if pre.blocked {
                    (
                        format!("ERROR: PreToolUse hook blocked '{tool}': {}", pre.output),
                        false,
                    )
                } else {
                    let (mut text, comp) = match try_module_execute(runner, call).await {
                        Some(module_text) => (module_text, false),
                        None => match execute(runner, &tool, &args).await {
                            Ok((text, comp)) => (text, comp),
                            Err(e) => (format!("ERROR: {e:#}"), false),
                        },
                    };
                    // Hooks: PostToolUse note appended; block ignored.
                    let post_payload = json!({
                        "tool": tool,
                        "args": args,
                        "agent_id": runner.agent_id,
                        "cwd": runner.cwd.display().to_string(),
                        "exec_id": exec_id,
                        "output": truncate(&text, 2000),
                    });
                    let post = crate::hooks::run_event("PostToolUse", &post_payload).await;
                    if !post.output.trim().is_empty() {
                        text.push_str(&format!(
                            "\n[PostToolUse hook] {}",
                            truncate(&post.output, 2000)
                        ));
                    }
                    (text, comp)
                }
            }
        }
    };

    let reason = validate_reason(&tool, &args).ok();
    {
        let mut nb = runner.notebook.lock().await;
        nb.record(exec_id, "tool", &tool, reason, &summary, &output);
    }
    // Spill policy (dsh ctx.spillStore): oversized outputs are preserved in
    // the raw log (above) and spilled to a locator file for the model view.
    let model_text = if output.chars().count() > 12000 {
        crate::spill::apply_policy(
            &output,
            12000,
            &crate::spill::SpillStore::for_agent(&runner.agent_id),
            "tool-output.txt",
        )
    } else {
        truncate(&output, 12000)
    };
    ToolOutcome {
        text: model_text,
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
        "read_file" => {
            // G6: sliced reads carry their line range so stale detection
            // and compaction can tell full vs partial reads apart.
            let path = get("path");
            if args.get("start_line").is_some() || args.get("end_line").is_some() {
                let start = arg_u64(args, "start_line", 1);
                let end = args
                    .get("end_line")
                    .and_then(|v| v.as_u64())
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| "EOF".to_string());
                format!("{path}#L{start}-L{end}")
            } else {
                path
            }
        }
        "write_file" | "edit_file" | "lsp_diagnostics" | "lsp_definition" | "lsp_references" => {
            get("path")
        }
        "grep" => {
            let path = get("path");
            let shown = if path.trim().is_empty() {
                "."
            } else {
                path.trim()
            };
            format!("grep {} @ {}", get("pattern"), shown)
        }
        "glob" => format!("glob {}", get("pattern")),
        "board_send" => format!("board->{}: {}", get("to"), truncate(&get("message"), 120)),
        "delegate" => truncate(&get("task"), 160),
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

/// True when `cwd` is inside a git work tree (`git rev-parse
/// --is-inside-work-tree` == "true"). Used by the delegate arm: worktree
/// isolation only defaults on in a git cwd, so a non-git cwd degrades to
/// shared-cwd running instead of failing the whole delegate preflight.
fn is_git_work_tree(cwd: &Path) -> bool {
    std::process::Command::new("git")
        .args(["rev-parse", "--is-inside-work-tree"])
        .current_dir(cwd)
        .output()
        .map(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).trim() == "true")
        .unwrap_or(false)
}

/// Resolve a model-supplied recipient reference to a registry agent id:
/// raw id, `display_full` (`L1G1A1`, matched globally), or short
/// `display_label` (`A1`, matched within the caller's scope: same job
/// group, direct children, parent, group monitor — short labels restart
/// per group so they are only unambiguous in scope). Case-insensitive
/// for the label forms. Returns None when nothing matches.
fn resolve_agent_ref(to_raw: &str, caller_id: &str, reg: &Registry) -> Option<String> {
    if reg.agents.contains_key(to_raw) {
        return Some(to_raw.to_string());
    }
    let caller = reg.agents.get(caller_id);
    let caller_gid = caller.and_then(|a| a.job_group.clone());
    let caller_monitor = reg.monitor_of(caller_id);
    let in_scope = |a: &crate::agent::AgentState| {
        a.id == caller_id
            || a.parent.as_deref() == Some(caller_id)
            || caller
                .and_then(|c| c.parent.as_deref())
                .map(|p| p == a.id.as_str())
                .unwrap_or(false)
            || caller_monitor.as_deref() == Some(a.id.as_str())
            || matches!((&a.job_group, &caller_gid), (Some(g1), Some(g2)) if g1 == g2)
    };
    let mut ids: Vec<String> = reg.agents.keys().cloned().collect();
    ids.sort();
    // Model-facing labels are scoped to the caller's chat root (prompts
    // and board texts issue `display_full_scoped` forms), so resolution
    // must match scoped labels first: matching only global forms made a
    // second chat's `L1G1A1` (scoped) fail against its monitor's global
    // `L1G2A0` — and, worse, silently match the FIRST chat's peer in the
    // global pass. Root = top of the caller's parent chain.
    let root_id = {
        let mut cur = caller_id.to_string();
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        seen.insert(cur.clone());
        loop {
            match reg.agents.get(&cur).and_then(|a| a.parent.clone()) {
                Some(parent) if seen.insert(parent.clone()) => cur = parent,
                _ => break,
            }
        }
        cur
    };
    let caller_parent = caller.and_then(|c| c.parent.clone());
    // Scoped display_full, then scoped display_label, then global full.
    // Within the scoped label pass, same-group members win over the
    // delegating parent: bare "A0" means the caller's group lead, not the
    // root (whose label is also A0 but outranks nothing in-group).
    for scoped_only in [true, false] {
        for id in &ids {
            let a = &reg.agents[id];
            if scoped_only && !in_scope(a) {
                continue;
            }
            let label = if scoped_only {
                crate::ui_graph::display_full_scoped(reg, &root_id, id)
            } else {
                crate::ui_graph::display_full(reg, id)
            };
            if label.eq_ignore_ascii_case(to_raw) {
                return Some(id.clone());
            }
        }
        if scoped_only {
            let mut scoped: Vec<&String> =
                ids.iter().filter(|id| in_scope(&reg.agents[*id])).collect();
            scoped.sort_by_key(|id| {
                let a = &reg.agents[*id];
                let same_group =
                    matches!((&a.job_group, &caller_gid), (Some(g1), Some(g2)) if g1 == g2);
                if same_group {
                    0
                } else if a.id == caller_id {
                    1
                } else {
                    2
                }
            });
            for id in scoped {
                if crate::ui_graph::display_label_scoped(reg, &root_id, id)
                    .eq_ignore_ascii_case(to_raw)
                {
                    return Some(id.clone());
                }
            }
            // Delegator-scope pass: a peer's spawn prompt was scoped to
            // its delegating parent, whose subtree numbering can differ
            // from chat-root numbering for nested subgroups. Match the
            // parent-scoped full label for in-scope agents next.
            if let Some(parent_id) = &caller_parent {
                if parent_id != &root_id {
                    for id in &ids {
                        if !in_scope(&reg.agents[id]) {
                            continue;
                        }
                        if crate::ui_graph::display_full_scoped(reg, parent_id, id)
                            .eq_ignore_ascii_case(to_raw)
                        {
                            return Some(id.clone());
                        }
                    }
                }
            }
        }
    }
    None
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

/// 11f: notify the group monitor about a disjoint-write denial via a
/// `CONFLICT:` board message (watchdog_scan wakes sleeping monitors with
/// pending CONFLICT mail). Lock order registry -> board.
async fn notify_conflict(runner: &Runner, err: &str) {
    let reg = runner.registry.lock().await;
    let Some(mid) = reg.monitor_of(&runner.agent_id) else {
        return;
    };
    let mut board = runner.board.lock().await;
    let _ = board.send(&runner.agent_id, &mid, &format!("CONFLICT: {err}"), &reg);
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
            let mode = runner.config.sandbox_mode_parsed();
            if args.get("run_in_background").and_then(|v| v.as_bool()) == Some(true) {
                let rec =
                    crate::jobs::spawn_job_confined(&runner.agent_id, &command, &cwd, Some(mode))
                        .await
                        .map_err(|e| anyhow::anyhow!(e))?;
                return Ok((
                    format!(
                        "background job {} started (status {}): {}",
                        rec.id, rec.status, rec.command
                    ),
                    false,
                ));
            }
            // Confined shell seam (dsh ctx.shell + ctx.sandbox): argv is
            // wrapped by the sandbox backend (bwrap/seatbelt) unless the
            // mode is danger-full-access. Interrupt drops the future and
            // subprocess kill_on_drop kills the child/group.
            let req = crate::shell::ShellRequest {
                command: command.clone(),
                cwd: cwd.clone(),
                timeout_ms,
                env: crate::shell::managed_env(&runner.agent_id, &cwd),
            };
            let outcome = tokio::select! {
                _ = crate::agent::wait_interrupt(runner.interrupt.clone()) => {
                    anyhow::bail!("interrupted");
                }
                r = crate::shell::exec_shell(&req, Some(mode)) => {
                    match r {
                        Ok(o) => o,
                        Err(e) if e == "timed out" => {
                            anyhow::bail!("shell timed out after {timeout_ms}ms")
                        }
                        Err(e) => anyhow::bail!(e),
                    }
                }
            };
            Ok((outcome.text, false))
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
            if let Err(e) = check_disjoint_write(runner, &path).await {
                notify_conflict(runner, &format!("{e:#}")).await;
                anyhow::bail!("{e:#}");
            }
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
            if let Err(e) = check_disjoint_write(runner, &path).await {
                notify_conflict(runner, &format!("{e:#}")).await;
                anyhow::bail!("{e:#}");
            }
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
            // 11j scope: only the group parent, its monitor, or a peer.
            {
                let allowed = reg.groups.get(&gid).map(|g| {
                    g.parent_agent == runner.agent_id
                        || g.monitor.as_deref() == Some(runner.agent_id.as_str())
                        || g.peers.iter().any(|p| p == &runner.agent_id)
                });
                match allowed {
                    None => anyhow::bail!("no group {gid}"),
                    Some(false) => anyhow::bail!(
                        "agent {} may not set state of group {gid} (only its parent, monitor, or peers)",
                        runner.agent_id
                    ),
                    Some(true) => {}
                }
            }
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
            // 11g: a sleeping monitor recipient gets a real runner after the
            // send (guards dropped first — wake locks registry/board itself).
            // Same for a sleeping monitor the message was ROUTED VIA
            // (cross-group / peer<->delegator scoping): the queued mail
            // would otherwise sit undelivered while the monitor sleeps.
            let (result, wake_mids, sender_full) = {
                let mut reg = runner.registry.lock().await;
                let sender_full =
                    crate::ui_graph::display_full_scoped(&reg, &runner.agent_id, &runner.agent_id);
                let to = resolve_recipient_locked(&to_raw, runner, &reg);
                let is_sleeping_monitor = |reg: &Registry, id: &str| {
                    matches!(
                        reg.agents.get(id),
                        Some(a)
                            if a.is_monitor
                                && a.status == crate::agent::AgentStatus::SleepingMonitor
                    )
                };
                let direct_wake = if is_sleeping_monitor(&reg, &to) {
                    Some(to.clone())
                } else {
                    None
                };
                let mut board = runner.board.lock().await;
                let mut routed_via: Option<String> = None;
                let result: Result<(String, bool), anyhow::Error> =
                    match board.send(&runner.agent_id, &to, &message, &reg) {
                        Ok(text) => {
                            routed_via = board.messages.last().and_then(|m| m.routed_via.clone());
                            Ok((text, false))
                        }
                        Err(e) => Ok((format!("ERROR: {e:#}"), false)),
                    };
                reg.touch(&runner.agent_id);
                // Only wake on a successful send.
                let send_ok = result
                    .as_ref()
                    .map(|(t, _)| t.starts_with("board:"))
                    .unwrap_or(false);
                let mut wake_mids: Vec<(String, String)> = Vec::new();
                if send_ok {
                    for cand in [direct_wake, routed_via].into_iter().flatten() {
                        if is_sleeping_monitor(&reg, &cand)
                            && !wake_mids.iter().any(|(id, _)| id == &cand)
                        {
                            let full =
                                crate::ui_graph::display_full_scoped(&reg, &runner.agent_id, &cand);
                            wake_mids.push((cand, full));
                        }
                    }
                }
                (result, wake_mids, sender_full)
            };
            let mut result = result?;
            for (mid, mid_full) in &wake_mids {
                let ok = crate::agent::wake_monitor_runner(
                    runner.registry.clone(),
                    runner.board.clone(),
                    runner.provider.clone(),
                    runner.config.clone(),
                    runner.interrupt.clone(),
                    runner.system_prompt.clone(),
                    mid,
                    &format!("board message from {}", sender_full),
                )
                .await;
                if ok {
                    result.0.push_str(&format!("\nmonitor {mid_full} woken"));
                }
            }
            Ok(result)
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
                .unwrap_or_default();
            let disjoint: Vec<String> = args
                .get("disjoint_paths")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let agents = args
                .get("agents")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize)
                .unwrap_or_else(|| peer_tasks.len());
            if peer_tasks.is_empty() && agents == 0 {
                anyhow::bail!("delegate: peer_tasks must be non-empty or agents >= 1");
            }
            // Worktree default: true for >1 peer ONLY in a git work tree.
            // Non-git cwd degrades to shared-cwd (with a note) instead of
            // failing the whole delegate at the worktree preflight; an
            // explicit `worktree_isolated: true` still fails there (correct).
            let eff_agents = agents.max(peer_tasks.len());
            let (worktree_iso, degraded) =
                match args.get("worktree_isolated").and_then(|v| v.as_bool()) {
                    Some(b) => (b, false),
                    None if eff_agents > 1 && is_git_work_tree(&cwd) => (true, false),
                    None if eff_agents > 1 => (false, true),
                    None => (false, false),
                };
            let mut summary = crate::agent::delegate_flow(
                runner,
                crate::agent::DelegateRequest {
                    goal: task,
                    agents,
                    peer_tasks,
                    disjoint_paths: disjoint,
                    worktree_isolated: worktree_iso,
                },
            )
            .await
            .map_err(|e| anyhow::anyhow!(e))?;
            if degraded {
                summary.push_str(
                    "\nworktree isolation unavailable (non-git cwd); running in shared cwd",
                );
            }
            Ok((summary, false))
        }
        "escalate_to_lead" => {
            let message = arg_str(args, "message");
            let lead;
            let text;
            let lead_full;
            let self_full;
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
                lead_full = crate::ui_graph::display_full_scoped(&reg, &runner.agent_id, &lead);
                self_full =
                    crate::ui_graph::display_full_scoped(&reg, &runner.agent_id, &runner.agent_id);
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
                    &format!(
                        "escalate_to_lead from {} ({}): {message}",
                        self_full, runner.agent_id
                    ),
                )
                .await;
                if ok {
                    format!("\nlead {lead_full} runner woken")
                } else {
                    format!("\nlead {lead_full} already running")
                }
            } else {
                format!("\nlead {lead_full} notified via board")
            };
            Ok((format!("{text}{spawned_note}"), false))
        }
        "wake_agent" => {
            let agent_id = arg_str(args, "agent_id");
            // Registry wake injects the lifecycle note; it errors if already
            // RUNNING (double-spawn guard). Capture resume params, drop guard.
            let (msg, resume) = {
                let mut reg = runner.registry.lock().await;
                // 11j wake scope: child of caller, parent of caller, same
                // group, or caller is the monitor of the target's group.
                {
                    let caller_is_monitor_of_target = {
                        let caller = reg.agents.get(&runner.agent_id);
                        let target = reg.agents.get(&agent_id);
                        match (caller, target) {
                            (Some(c), Some(t)) if c.is_monitor => match &t.job_group {
                                Some(gid) => reg
                                    .groups
                                    .get(gid)
                                    .map(|g| g.monitor.as_deref() == Some(c.id.as_str()))
                                    .unwrap_or(false),
                                None => false,
                            },
                            _ => false,
                        }
                    };
                    let allowed = {
                        let caller = reg.agents.get(&runner.agent_id);
                        let target = reg.agents.get(&agent_id);
                        match (caller, target) {
                            (Some(c), Some(t)) => {
                                t.parent.as_deref() == Some(c.id.as_str()) // child of caller
                                    || c.parent.as_deref() == Some(t.id.as_str()) // parent of caller
                                    || (c.job_group.is_some()
                                        && c.job_group == t.job_group) // same group
                                    || caller_is_monitor_of_target
                            }
                            _ => false,
                        }
                    };
                    if !allowed {
                        anyhow::bail!(
                            "agent {} may not wake {agent_id} (only child, parent, same-group peer, or its group's monitor)",
                            runner.agent_id
                        );
                    }
                }
                let msg = reg.wake_agent(&agent_id)?;
                let resume = reg.agents.get(&agent_id).map(|a| {
                    (
                        a.task.clone(),
                        std::path::PathBuf::from(&a.cwd),
                        a.is_monitor,
                        a.wake_note.clone().unwrap_or_default(),
                        a.paused_mid_run,
                        crate::ui_graph::display_full_scoped(&reg, &runner.agent_id, &agent_id),
                    )
                });
                (msg, resume)
            };
            let mut note = msg;
            if let Some((task, agent_cwd, is_monitor, wake_note, was_paused, target_full)) = resume
            {
                // 11k: tail of the target's notebook (read-only open).
                let tail = Notebook::load_existing(&agent_id, &crate::agent::notebook_root())
                    .map(|nb| {
                        let text = nb.last_cells_text(6);
                        text.chars().take(3000).collect::<String>()
                    })
                    .unwrap_or_default();
                let tail_section = if tail.trim().is_empty() {
                    String::new()
                } else {
                    format!("\n\nRecent notebook tail for {target_full}:\n{tail}")
                };
                let prompt = if is_monitor {
                    format!("{task}\n\n{wake_note}{tail_section}")
                } else {
                    format!("{task}\n\n{wake_note}{tail_section}\n\n(Resumed after wake: re-verify modified files, then continue the task from your notebook — use notebook_search/read_slice for prior state.)")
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
                    Ok(_) => note.push_str(&format!("\nspawned runner for {target_full}")),
                    Err(e) => {
                        // Revert optimistic RUNNING flip (zombie-Running
                        // guard) — Running-only: an agent killed meanwhile
                        // must stay Killed, never revert to Paused/Stopped.
                        let mut reg = runner.registry.lock().await;
                        let left = match reg.agents.get_mut(&agent_id) {
                            Some(a) => {
                                if a.status == crate::agent::AgentStatus::Running {
                                    a.status = if was_paused {
                                        crate::agent::AgentStatus::Paused
                                    } else {
                                        crate::agent::AgentStatus::Stopped
                                    };
                                }
                                a.status
                            }
                            None => crate::agent::AgentStatus::Stopped,
                        };
                        let _ = reg.save();
                        note.push_str(&format!(
                            "\nspawn FAILED ({e:#}); agent {target_full} left {left:?}"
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
        "list_group_agents" => {
            // 11d: caller's group roster, else direct children.
            let reg = runner.registry.lock().await;
            let caller_gid = reg
                .agents
                .get(&runner.agent_id)
                .and_then(|a| a.job_group.clone());
            let mut lines: Vec<String> = Vec::new();
            if let Some(gid) = caller_gid {
                let g = reg
                    .groups
                    .get(&gid)
                    .ok_or_else(|| anyhow::anyhow!("no group {gid}"))?;
                lines.push(format!("group {gid} roster (state {:?}):", g.state));
                let mut members: Vec<String> = Vec::new();
                if let Some(m) = &g.monitor {
                    members.push(m.clone());
                }
                members.extend(g.peers.iter().cloned());
                for id in &members {
                    if let Some(a) = reg.agents.get(id) {
                        lines.push(format!(
                            "- {} ({}) [{}]{} task: {}",
                            crate::ui_graph::display_full_scoped(&reg, &runner.agent_id, &a.id),
                            a.id,
                            a.status.label(),
                            if a.is_monitor { " (monitor)" } else { "" },
                            truncate(&a.task, 200)
                        ));
                    }
                }
            } else {
                lines.push(format!(
                    "children of {} ({}):",
                    crate::ui_graph::display_full_scoped(&reg, &runner.agent_id, &runner.agent_id),
                    runner.agent_id
                ));
                let mut kids: Vec<&crate::agent::AgentState> = reg
                    .agents
                    .values()
                    .filter(|a| a.parent.as_deref() == Some(runner.agent_id.as_str()))
                    .collect();
                kids.sort_by(|x, y| x.id.cmp(&y.id));
                for a in kids {
                    lines.push(format!(
                        "- {} ({}) [{}]{} task: {}",
                        crate::ui_graph::display_full_scoped(&reg, &runner.agent_id, &a.id),
                        a.id,
                        a.status.label(),
                        if a.is_monitor { " (monitor)" } else { "" },
                        truncate(&a.task, 200)
                    ));
                }
                if lines.len() == 1 {
                    lines.push("(no children)".to_string());
                }
            }
            Ok((lines.join("\n"), false))
        }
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
        _ => resolve_agent_ref(to_raw, &runner.agent_id, reg).unwrap_or_else(|| to_raw.to_string()),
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
    fn schema_validation_cases() {
        // missing required
        let v = schema_violations("shell", &json!({"reason":"x"}));
        assert!(
            v.iter()
                .any(|s| s.contains("missing required field 'command'")),
            "{v:?}"
        );
        // wrong type
        let v = schema_violations(
            "shell",
            &json!({"command":"ls","timeout_ms":"soon","reason":"x"}),
        );
        assert!(v.iter().any(|s| s.contains("'timeout_ms'")), "{v:?}");
        // extra prop (additionalProperties=false)
        let v = schema_violations("shell", &json!({"command":"ls","reason":"x","bogus":1}));
        assert!(
            v.iter().any(|s| s.contains("unknown field 'bogus'")),
            "{v:?}"
        );
        // null required
        let v = schema_violations("read_file", &json!({"path":null,"reason":"x"}));
        assert!(v.iter().any(|s| s.contains("non-null")), "{v:?}");
        // ok, incl. integral float for integer
        assert!(schema_violations(
            "shell",
            &json!({"command":"ls","timeout_ms":1000.0,"reason":"x"})
        )
        .is_empty());
        assert!(schema_violations("notebook_search", &json!({"query":"x"})).is_empty());
        assert!(schema_violations("notebook_search", &json!({"query":42}))
            .iter()
            .any(|s| s.contains("'query'")));
        // unknown tool: no violations (execute reports it)
        assert!(schema_violations("nope_tool", &json!({})).is_empty());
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
    fn t_state(
        id: &str,
        parent: Option<&str>,
        group: Option<&str>,
        is_monitor: bool,
        created_unix: u64,
    ) -> crate::agent::AgentState {
        crate::agent::AgentState {
            id: id.to_string(),
            level: if parent.is_none() { 0 } else { 1 },
            parent: parent.map(|s| s.to_string()),
            job_group: group.map(|s| s.to_string()),
            title: id.to_string(),
            task: id.to_string(),
            status: crate::agent::AgentStatus::Running,
            cwd: "/tmp".to_string(),
            worktree: None,
            notebook_dir: String::new(),
            is_monitor,
            paused_mid_run: false,
            created_unix,
            last_activity_unix: created_unix,
            wake_note: None,
            compact_requested: false,
        }
    }
    #[test]
    fn resolve_agent_ref_display_forms() {
        let mut reg = Registry::default();
        reg.agents
            .insert("agent-1".into(), t_state("agent-1", None, None, false, 1));
        reg.agents.insert(
            "agent-2".into(),
            t_state("agent-2", Some("agent-1"), Some("group-9"), true, 10),
        );
        reg.agents.insert(
            "agent-3".into(),
            t_state("agent-3", Some("agent-1"), Some("group-9"), false, 11),
        );
        reg.agents.insert(
            "agent-4".into(),
            t_state("agent-4", Some("agent-1"), Some("group-9"), false, 12),
        );
        // Naming sanity: lead A0, peers A1/A2 within group-9 at level 1.
        assert_eq!(crate::ui_graph::display_full(&reg, "agent-3"), "L1G1A1");
        assert_eq!(crate::ui_graph::display_full(&reg, "agent-4"), "L1G1A2");
        // Raw id passthrough.
        assert_eq!(
            resolve_agent_ref("agent-4", "agent-3", &reg).as_deref(),
            Some("agent-4")
        );
        // display_full (any case) resolves globally.
        assert_eq!(
            resolve_agent_ref("L1G1A2", "agent-3", &reg).as_deref(),
            Some("agent-4")
        );
        assert_eq!(
            resolve_agent_ref("l1g1a1", "agent-3", &reg).as_deref(),
            Some("agent-3")
        );
        // Short A-label resolves within the caller's group scope.
        assert_eq!(
            resolve_agent_ref("A2", "agent-3", &reg).as_deref(),
            Some("agent-4")
        );
        assert_eq!(
            resolve_agent_ref("A0", "agent-4", &reg).as_deref(),
            Some("agent-2")
        );
        // Second chat: global ordinal for group-10 is G2 (group-9 sorts
        // first globally), but scoped to agent-10's chat it is G1 — the
        // form its prompts issue. Resolution must prefer the scoped
        // form and never land on the first chat's peer.
        reg.agents.insert(
            "agent-10".into(),
            t_state("agent-10", None, None, false, 20),
        );
        reg.agents.insert(
            "agent-11".into(),
            t_state("agent-11", Some("agent-10"), Some("group-10"), true, 21),
        );
        reg.agents.insert(
            "agent-12".into(),
            t_state("agent-12", Some("agent-10"), Some("group-10"), false, 22),
        );
        reg.agents.insert(
            "agent-13".into(),
            t_state("agent-13", Some("agent-10"), Some("group-10"), false, 23),
        );
        for (gid, parent, monitor, peers) in [
            ("group-9", "agent-1", "agent-2", vec!["agent-3", "agent-4"]),
            (
                "group-10",
                "agent-10",
                "agent-11",
                vec!["agent-12", "agent-13"],
            ),
        ] {
            reg.groups.insert(
                gid.to_string(),
                crate::agent::JobGroup {
                    id: gid.to_string(),
                    parent_agent: parent.to_string(),
                    state: crate::agent::JobGroupState::Running,
                    monitor: Some(monitor.to_string()),
                    peers: peers.into_iter().map(str::to_string).collect(),
                    task: gid.to_string(),
                    disjoint_paths: vec![],
                    worktree_isolated: false,
                    created_unix: 1,
                },
            );
        }
        assert_eq!(crate::ui_graph::display_full(&reg, "agent-12"), "L1G2A1");
        assert_eq!(
            crate::ui_graph::display_full_scoped(&reg, "agent-10", "agent-12"),
            "L1G1A1"
        );
        assert_eq!(
            resolve_agent_ref("L1G1A1", "agent-13", &reg).as_deref(),
            Some("agent-12"),
            "scoped label resolves inside the caller's chat"
        );
        assert_eq!(
            resolve_agent_ref("L1G1A0", "agent-10", &reg).as_deref(),
            Some("agent-11"),
            "root resolves its own monitor by scoped label"
        );
        // Unknown refs stay unresolved (caller falls back to raw text,
        // which board_send then rejects with its usual error).
        assert_eq!(resolve_agent_ref("A9", "agent-3", &reg), None);
        assert_eq!(resolve_agent_ref("nope", "agent-3", &reg), None);
    }
    #[test]
    fn non_git_cwd_is_not_work_tree() {
        assert!(!is_git_work_tree(Path::new("/nonexistent-agent0-dir-xyz")));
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
