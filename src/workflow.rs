//! Workflow engine: fan a batch of independent tasks out as sub-agents in one
//! job group, wait for them, and collect a numbered summary. Two entry modes:
//!
//! - `tasks` mode (`run_tasks`): the model supplies an explicit task list.
//!   One job group is created for the whole workflow (Monitor auto-created
//!   for >= 2 peers), each task is spawned with `spawn_subagent`, and the
//!   workflow polls registry statuses until every spawned peer is terminal
//!   (COMPLETED/STOPPED/ARCHIVED), the caller interrupts, or 600s elapse.
//!   Completion of the last peer also marks the group COMPLETED and wakes the
//!   Monitor for wrap-up (existing `agent` behavior, fine).
//! - `script` mode (`run_script`): a JavaScript program (see `crate::ptc`)
//!   drives everything. Convention inside scripts:
//!   `await subagent("prompt")` spawns one delegated sub-agent and resolves
//!   with the delegate result text (ids immediately — it does not wait), and
//!   `await call("delegate", {task, peer_tasks, reason})` does the same
//!   explicitly. Use `tasks` mode when the workflow must wait and summarize.
//!
//! Spawn-cap note: `spawn_subagent` backgrounds each peer immediately, so
//! peers themselves run concurrently regardless; the cap of 4 bounds the
//! spawn burst (chunked spawning with a yield between batches), which
//! avoids a thundering herd of notebook opens + registry saves.
//!
//! Integration (main/tools wiring): add `"workflow"` to
//! `tools::REASON_REQUIRED`, spread `tool_definitions()` into the tool list,
//! and route `workflow` calls to `execute` (which returns `None` for any
//! other tool name so the router can fall through).

use crate::agent::{spawn_subagent, AgentStatus, Runner};
use crate::config::truncate;
use crate::notebook::Notebook;
use crate::provider::{ToolCall, ToolDef};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::time::{Duration, Instant};

/// Tools defined by this module that require a non-empty `reason`.
pub const REASON_TOOLS: &[&str] = &["workflow"];

const MAX_SPAWN_BATCH: usize = 4;
const POLL_INTERVAL_MS: u64 = 500;
const WAIT_BUDGET_MS: u64 = 600_000;
const NOTEBOOK_TAIL_CELLS: usize = 3;
const NOTEBOOK_TAIL_CHARS: usize = 2000;

/// One workflow task: a sub-agent prompt plus an optional display label.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkflowTask {
    pub prompt: String,
    pub label: Option<String>,
}

/// Tool schemas for this module (`workflow` only).
pub fn tool_definitions() -> Vec<ToolDef> {
    vec![ToolDef {
        name: "workflow".to_string(),
        description: "Fan work out to sub-agents. Either tasks:[{prompt,label?}] (spawns one sub-agent per task in a single job group, waits for completion, returns a numbered summary with notebook tails) or script (JS program run via run_code; inside it await subagent(prompt) / call(\"delegate\",{...}) spawns sub-agents). Tasks mode waits; script mode returns when the program returns.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "tasks": {"type": "array", "description": "Tasks to run in parallel as sub-agents", "items": {"type": "object", "properties": {"prompt": {"type": "string", "description": "Sub-agent task prompt"}, "label": {"type": "string", "description": "Optional short label for the summary"}}, "required": ["prompt"], "additionalProperties": false}},
                "script": {"type": "string", "description": "Alternative: JS program using call()/print()/subagent() (see run_code)"},
                "timeout_ms": {"type": "integer", "description": "Script mode only: overall timeout ms (default 120000, max 600000)"},
                "reason": {"type": "string", "description": "REQUIRED non-empty: brief decision rationale for this call, or \"nan\"/\"none\" for a trivial action."}
            },
            "required": ["reason"],
            "additionalProperties": false
        }),
    }]
}

/// Bridge entry point: handles `workflow`, returns `None` for any other tool
/// so the caller's router can fall through to other modules/tools.
/// Non-empty `tasks` wins; an empty/absent `tasks` falls through to `script`.
pub async fn execute(runner: &Runner, call: &ToolCall) -> Option<String> {
    if call.name != "workflow" {
        return None;
    }
    if call.arguments.get("tasks").is_some_and(|v| !v.is_null()) {
        match parse_tasks(&call.arguments) {
            Ok(tasks) if !tasks.is_empty() => {
                return Some(match run_tasks(runner, &tasks).await {
                    Ok(text) => text,
                    Err(e) => format!("ERROR: {e}"),
                });
            }
            Ok(_) => {} // empty tasks: fall through to script
            Err(e) => return Some(format!("ERROR: {e}")),
        }
    }
    let script = call
        .arguments
        .get("script")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if !script.trim().is_empty() {
        let timeout_ms = call
            .arguments
            .get("timeout_ms")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        return Some(match run_script(runner, script, timeout_ms).await {
            Ok(text) => text,
            Err(e) => format!("ERROR: {e}"),
        });
    }
    Some(
        "ERROR: workflow requires either a non-empty `tasks` array or a `script` string"
            .to_string(),
    )
}

/// Parse `tasks` out of tool arguments. Pure: no spawning, no registry access.
/// An empty array parses to an empty vec (callers decide); a missing/non-array
/// `tasks`, or an item without a non-empty string `prompt`, is an error.
pub fn parse_tasks(args: &Value) -> Result<Vec<WorkflowTask>, String> {
    let arr = args
        .get("tasks")
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            "workflow: `tasks` must be an array of {prompt,label?} objects".to_string()
        })?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let prompt = item
            .get("prompt")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("workflow: tasks[{i}] requires a non-empty string `prompt`"))?;
        let label = item
            .get("label")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        out.push(WorkflowTask {
            prompt: prompt.to_string(),
            label,
        });
    }
    Ok(out)
}

fn is_terminal(status: AgentStatus) -> bool {
    matches!(
        status,
        AgentStatus::Completed | AgentStatus::Stopped | AgentStatus::Archived
    )
}

/// Run all tasks concurrently as peers of one job group, wait for completion,
/// and return a numbered summary (status + notebook tail per peer).
pub async fn run_tasks(runner: &Runner, tasks: &[WorkflowTask]) -> Result<String, String> {
    if tasks.is_empty() {
        return Err("workflow: no tasks provided".to_string());
    }
    let prompts: Vec<String> = tasks.iter().map(|t| t.prompt.clone()).collect();

    let (gid, monitor, peers) = {
        let mut reg = runner.registry.lock().await;
        reg.create_job_group(
            &runner.agent_id,
            "workflow",
            &prompts,
            &[],
            false,
            &runner.cwd,
        )
        .map_err(|e| format!("workflow: create_job_group failed: {e}"))?
    };

    // Spawn peers in batches of MAX_SPAWN_BATCH (see module spawn-cap note).
    let mut spawned: HashSet<String> = HashSet::new();
    let mut failures: Vec<String> = Vec::new();
    let mut batch_start = 0;
    while batch_start < peers.len() {
        let batch_end = (batch_start + MAX_SPAWN_BATCH).min(peers.len());
        for i in batch_start..batch_end {
            let pid = &peers[i];
            let agent_cwd = {
                let reg = runner.registry.lock().await;
                reg.agents
                    .get(pid)
                    .map(|a| std::path::PathBuf::from(&a.cwd))
                    .unwrap_or_else(|| runner.cwd.clone())
            };
            match spawn_subagent(
                &runner.agent_id,
                &prompts[i],
                agent_cwd,
                runner.provider.clone(),
                runner.config.clone(),
                runner.registry.clone(),
                runner.board.clone(),
                runner.interrupt.clone(),
                runner.system_prompt.clone(),
                pid.clone(),
            ) {
                Ok(_) => {
                    spawned.insert(pid.clone());
                }
                Err(e) => failures.push(format!("{pid}: {e}")),
            }
        }
        batch_start = batch_end;
        tokio::task::yield_now().await;
    }
    if spawned.is_empty() {
        return Err(format!(
            "workflow: all sub-agents failed to spawn (group {gid}): {}",
            failures.join("; ")
        ));
    }

    // Wait until every spawned peer is terminal (unspawned peers, whose
    // failure is recorded above, count as done), interrupted, or timed out.
    let deadline = Instant::now() + Duration::from_millis(WAIT_BUDGET_MS);
    let mut wait_note: Option<String> = None;
    loop {
        let all_done = {
            let reg = runner.registry.lock().await;
            peers.iter().all(|pid| {
                !spawned.contains(pid)
                    || match reg.agents.get(pid) {
                        Some(a) => is_terminal(a.status),
                        None => true,
                    }
            })
        };
        if all_done {
            break;
        }
        if *runner.interrupt.borrow() {
            wait_note = Some(" (wait interrupted)".to_string());
            break;
        }
        if Instant::now() >= deadline {
            wait_note = Some(format!(" (TIMEOUT after {WAIT_BUDGET_MS}ms)"));
            break;
        }
        tokio::time::sleep(Duration::from_millis(POLL_INTERVAL_MS)).await;
    }

    let statuses: Vec<(String, AgentStatus)> = {
        let reg = runner.registry.lock().await;
        peers
            .iter()
            .map(|pid| {
                let status = reg
                    .agents
                    .get(pid)
                    .map(|a| a.status)
                    .unwrap_or(AgentStatus::Archived);
                (pid.clone(), status)
            })
            .collect()
    };
    let finished = peers.iter().filter(|pid| !spawned.contains(*pid)).count()
        + statuses
            .iter()
            .filter(|(pid, status)| spawned.contains(pid) && is_terminal(*status))
            .count();

    let mut out = format!(
        "workflow group {gid}: {finished}/{} peers finished{}\nmonitor: {}",
        peers.len(),
        wait_note.unwrap_or_default(),
        monitor.as_deref().unwrap_or("(none)"),
    );
    if !failures.is_empty() {
        out.push_str(&format!("\nspawn failures: {}", failures.join("; ")));
    }
    for (i, (pid, status)) in statuses.iter().enumerate() {
        let label = tasks
            .get(i)
            .and_then(|t| t.label.clone())
            .unwrap_or_else(|| format!("peer {}", i + 1));
        out.push_str(&format!(
            "\n\n--- {}. {} [{}] ({})\n",
            i + 1,
            label,
            pid,
            status.label()
        ));
        if !spawned.contains(pid) {
            out.push_str("[spawn failed - see spawn failures above]");
            continue;
        }
        let tail = Notebook::load_existing(pid, &crate::agent::notebook_root())
            .map(|nb| nb.last_cells_text(NOTEBOOK_TAIL_CELLS))
            .unwrap_or_else(|| "(no notebook cells recorded)".to_string());
        out.push_str(&truncate(&tail, NOTEBOOK_TAIL_CHARS));
    }
    Ok(out)
}

/// Run a JS workflow script via the PTC runtime. Inside the script,
/// `await subagent(prompt)` spawns one sub-agent (delegate) and resolves with
/// its result text; `await call(name, args)` invokes any harness tool.
/// Note the asymmetry with `run_tasks`: scripts return when the program
/// returns (spawned sub-agents keep running in the background).
pub async fn run_script(runner: &Runner, script: &str, timeout_ms: u64) -> Result<String, String> {
    if script.trim().is_empty() {
        return Err("workflow: empty script".to_string());
    }
    let outcome = crate::ptc::run_program(runner, script, timeout_ms).await?;
    Ok(crate::ptc::format_outcome(&outcome))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::{MessageBoard, Registry};
    use crate::config::{Config, ProviderConfig};
    use std::path::PathBuf;
    use std::sync::Arc;
    use tokio::sync::Mutex;

    fn test_runner(tag: &str) -> (Runner, PathBuf) {
        let root = std::env::temp_dir().join(format!(
            "agent0-workflow-test-{tag}-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let notebook = Notebook::open("test-agent", &root.join("notebooks")).unwrap();
        let (_tx, rx) = tokio::sync::watch::channel(false);
        let runner = Runner {
            agent_id: "test-agent".to_string(),
            provider: ProviderConfig {
                id: "test".to_string(),
                display_name: "Test".to_string(),
                base_url: String::new(),
                api_key: String::new(),
                model: String::new(),
                protocol: crate::config::Protocol::OpenAi,
                headers: std::collections::HashMap::new(),
            },
            cwd: root.clone(),
            notebook: Arc::new(Mutex::new(notebook)),
            board: Arc::new(Mutex::new(MessageBoard::default())),
            registry: Arc::new(Mutex::new(Registry::default())),
            config: Config::default(),
            interrupt: rx,
            system_prompt: "test".to_string(),
            max_steps: 5,
        };
        (runner, root)
    }

    #[test]
    fn parse_tasks_missing_prompt_field_errors() {
        let err = parse_tasks(&json!({"tasks": [{"label": "x"}]}))
            .expect_err("missing prompt must error");
        assert!(err.contains("tasks[0]"), "err: {err}");
        let err = parse_tasks(&json!({"tasks": [{"prompt": "  "}]}))
            .expect_err("blank prompt must error");
        assert!(err.contains("tasks[0]"), "err: {err}");
    }

    #[test]
    fn parse_tasks_label_defaults_to_none_and_parses() {
        let tasks = parse_tasks(&json!({"tasks": [
            {"prompt": "do a"},
            {"prompt": "do b", "label": "Bee"}
        ]}))
        .expect("valid tasks");
        assert_eq!(
            tasks,
            vec![
                WorkflowTask {
                    prompt: "do a".to_string(),
                    label: None
                },
                WorkflowTask {
                    prompt: "do b".to_string(),
                    label: Some("Bee".to_string())
                },
            ]
        );
    }

    #[test]
    fn parse_tasks_missing_or_non_array_errors_and_empty_is_empty() {
        assert!(parse_tasks(&json!({})).is_err());
        assert!(parse_tasks(&json!({"tasks": "nope"})).is_err());
        assert_eq!(parse_tasks(&json!({"tasks": []})), Ok(vec![]));
    }

    #[test]
    fn tool_definitions_has_workflow_tool() {
        let defs = tool_definitions();
        assert_eq!(defs.len(), 1);
        assert_eq!(defs[0].name, "workflow");
        assert!(REASON_TOOLS.len() == 1 && REASON_TOOLS.contains(&"workflow"));
    }

    #[tokio::test]
    async fn run_tasks_with_empty_tasks_errs_without_spawning() {
        let (runner, _root) = test_runner("empty");
        let err = run_tasks(&runner, &[])
            .await
            .expect_err("empty tasks must error");
        assert!(err.contains("no tasks"), "err: {err}");
        let reg = runner.registry.lock().await;
        assert!(reg.agents.is_empty(), "nothing should have been spawned");
        assert!(reg.groups.is_empty(), "no job group should exist");
    }

    #[tokio::test]
    async fn execute_returns_none_for_other_tools() {
        let (runner, _root) = test_runner("none");
        let call = ToolCall {
            id: "x".to_string(),
            name: "delegate".to_string(),
            arguments: json!({}),
        };
        assert!(execute(&runner, &call).await.is_none());
    }

    #[tokio::test]
    async fn execute_without_tasks_or_script_is_error_text() {
        let (runner, _root) = test_runner("bare");
        let call = ToolCall {
            id: "x".to_string(),
            name: "workflow".to_string(),
            arguments: json!({"reason": "nan"}),
        };
        let text = execute(&runner, &call).await.expect("workflow handled");
        assert!(text.starts_with("ERROR:"), "text: {text}");
    }
}
