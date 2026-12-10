//! Workflow engine: fan a batch of independent tasks out as sub-agents in one
//! job group, wait for them, and collect a numbered summary. Two entry modes:
//!
//! - `tasks` mode (`run_tasks`): the model supplies an explicit task list.
//!   Routing goes through `agent::delegate_flow` (Monitor alignment +
//!   assignment collection + per-peer spawn on each peer's own interrupt
//!   channel — no private spawn loop here). Peer ids are recovered by
//!   diffing the registry around the `delegate_flow` call (structure,
//!   not summary-text parsing), and the workflow polls registry statuses
//!   until every spawned peer is terminal (`AgentStatus::is_terminal`,
//!   which includes Killed), the caller interrupts, or 600s elapse.
//! - `script` mode (`run_script`): a JavaScript program (see `crate::ptc`)
//!   drives everything. Convention inside scripts:
//!   `await subagent("prompt")` spawns one delegated sub-agent and resolves
//!   with the delegate result text (ids immediately — it does not wait), and
//!   `await call("delegate", {task, peer_tasks, reason})` does the same
//!   explicitly. Use `tasks` mode when the workflow must wait and summarize.
//!
//! Worktree note: `run_tasks` asks `delegate_flow` for worktree isolation.
//! In a non-git cwd the worktree preflight fails; that single failure mode
//! is retried once without isolation (noted in the summary) instead of
//! failing the whole workflow.
//!
//! Integration (main/tools wiring): add `"workflow"` to
//! `tools::REASON_REQUIRED`, spread `tool_definitions()` into the tool list,
//! and route `workflow` calls to `execute` (which returns `None` for any
//! other tool name so the router can fall through).

use crate::agent::{delegate_flow, AgentStatus, DelegateRequest, Runner};
use crate::config::truncate;
use crate::notebook::Notebook;
use crate::provider::{ToolCall, ToolDef};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::time::{Duration, Instant};

/// Tools defined by this module that require a non-empty `reason`.
pub const REASON_TOOLS: &[&str] = &["workflow"];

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

/// Numeric suffix of an `agent-<n>` / `group-<n>` id (creation order),
/// 0 when the id has no trailing digits.
fn numeric_suffix(id: &str) -> u64 {
    let digits: String = id
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_digit())
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    digits.parse().unwrap_or(0)
}

/// True when a `delegate_flow` error is the non-git worktree-preflight
/// failure (the one failure `run_tasks` retries without isolation).
fn is_non_git_worktree_preflight(err: &str) -> bool {
    if !err.contains("worktree preflight") {
        return false;
    }
    let lower = err.to_ascii_lowercase();
    lower.contains("not a git")
        || lower.contains("not a git repository")
        || lower.contains("not a work tree")
}

/// Every `agent-<digits>` id mentioned in `text`, first-appearance order.
fn extract_agent_ids(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut rest = text;
    while let Some(pos) = rest.find("agent-") {
        let after = &rest[pos + "agent-".len()..];
        let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
        if digits.is_empty() {
            rest = after;
            continue;
        }
        let id = format!("agent-{digits}");
        if !out.contains(&id) {
            out.push(id);
        }
        rest = &after[digits.len()..];
    }
    out
}

/// Peer ids `delegate_flow` reported as spawn failures (its summary's
/// `spawn failures:` section). Those peers were created but never
/// spawned, so the wait loop must treat them as done, not Running.
fn spawn_failure_ids(summary: &str) -> HashSet<String> {
    match summary.find("spawn failures:") {
        Some(pos) => extract_agent_ids(&summary[pos..]).into_iter().collect(),
        None => HashSet::new(),
    }
}

/// Run all tasks concurrently as peers of one job group, wait for completion,
/// and return a numbered summary (status + notebook tail per peer).
pub async fn run_tasks(runner: &Runner, tasks: &[WorkflowTask]) -> Result<String, String> {
    if tasks.is_empty() {
        return Err("workflow: no tasks provided".to_string());
    }
    let prompts: Vec<String> = tasks.iter().map(|t| t.prompt.clone()).collect();

    // Snapshot registry ids before the call: peer/group recovery after
    // `delegate_flow` is a structural diff, not summary-text parsing.
    let (before_agents, before_groups): (HashSet<String>, HashSet<String>) = {
        let reg = runner.registry.lock().await;
        (
            reg.agents.keys().cloned().collect(),
            reg.groups.keys().cloned().collect(),
        )
    };
    let goal = prompts.join("\n\n");
    let mut worktree_note = String::new();
    let summary = match delegate_flow(
        runner,
        DelegateRequest {
            goal: goal.clone(),
            agents: tasks.len(),
            peer_tasks: prompts.clone(),
            disjoint_paths: vec![],
            worktree_isolated: true,
        },
    )
    .await
    {
        Ok(s) => s,
        Err(e) if is_non_git_worktree_preflight(&e) => {
            // Non-git cwd: retry once without worktree isolation rather
            // than failing the whole workflow at the preflight.
            worktree_note =
                "\nworktree preflight failed in non-git cwd; retried without worktree isolation"
                    .to_string();
            match delegate_flow(
                runner,
                DelegateRequest {
                    goal,
                    agents: tasks.len(),
                    peer_tasks: prompts.clone(),
                    disjoint_paths: vec![],
                    worktree_isolated: false,
                },
            )
            .await
            {
                Ok(s) => s,
                Err(e2) => return Err(format!("workflow: {e2}")),
            }
        }
        Err(e) => return Err(format!("workflow: {e}")),
    };

    // Diff after the call: new non-monitor agents whose parent is the
    // caller at the peer level, plus the new job group (its `peers`
    // order is the prompt order).
    let (gid, monitor, peers): (String, Option<String>, Vec<String>) = {
        let reg = runner.registry.lock().await;
        let parent_level = reg
            .agents
            .get(&runner.agent_id)
            .map(|a| a.level)
            .unwrap_or(0);
        let mut new_groups: Vec<&crate::agent::JobGroup> = reg
            .groups
            .values()
            .filter(|g| !before_groups.contains(&g.id) && g.parent_agent == runner.agent_id)
            .collect();
        new_groups.sort_by(|a, b| {
            numeric_suffix(&a.id)
                .cmp(&numeric_suffix(&b.id))
                .then_with(|| a.id.cmp(&b.id))
        });
        let group = new_groups.into_iter().next();
        let mut diff: Vec<String> = reg
            .agents
            .values()
            .filter(|a| {
                !before_agents.contains(&a.id)
                    && a.parent.as_deref() == Some(runner.agent_id.as_str())
                    && !a.is_monitor
                    && a.level == parent_level + 1
            })
            .map(|a| a.id.clone())
            .collect();
        diff.sort_by(|a, b| {
            numeric_suffix(a)
                .cmp(&numeric_suffix(b))
                .then_with(|| a.cmp(b))
        });
        let peers = match &group {
            Some(g) if !g.peers.is_empty() && g.peers.iter().all(|p| diff.contains(p)) => {
                g.peers.clone()
            }
            _ => diff,
        };
        let gid = group
            .map(|g| g.id.clone())
            .unwrap_or_else(|| "unknown".to_string());
        let monitor = group.and_then(|g| g.monitor.clone());
        (gid, monitor, peers)
    };
    if peers.is_empty() {
        return Err(format!(
            "workflow: delegate_flow created no peers: {summary}"
        ));
    }
    let failed_ids = spawn_failure_ids(&summary);
    let spawned: HashSet<String> = peers
        .iter()
        .filter(|p| !failed_ids.contains(*p))
        .cloned()
        .collect();
    let mut failures: Vec<String> = failed_ids.into_iter().collect();
    failures.sort_by(|a, b| {
        numeric_suffix(a)
            .cmp(&numeric_suffix(b))
            .then_with(|| a.cmp(b))
    });
    if spawned.is_empty() {
        let (group_label, failures_text) = {
            let reg = runner.registry.lock().await;
            let labeled: Vec<String> = failures
                .iter()
                .map(|f| crate::agent::display_named(&reg, f))
                .collect();
            (
                crate::ui_graph::group_ordinal_label(&reg, &gid),
                labeled.join("; "),
            )
        };
        return Err(format!(
            "workflow: all sub-agents failed to spawn ({group_label} ({gid})): {failures_text}"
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
                        Some(a) => a.status.is_terminal(),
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

    #[allow(clippy::type_complexity)]
    let (statuses, group_label, monitor_label, failures_label): (
        Vec<(String, String, AgentStatus)>,
        String,
        String,
        Vec<String>,
    ) = {
        let reg = runner.registry.lock().await;
        let statuses = peers
            .iter()
            .map(|pid| {
                let status = reg
                    .agents
                    .get(pid)
                    .map(|a| a.status)
                    .unwrap_or(AgentStatus::Archived);
                (pid.clone(), crate::agent::display_named(&reg, pid), status)
            })
            .collect();
        let group_label = format!(
            "{} ({gid})",
            crate::ui_graph::group_ordinal_label(&reg, &gid)
        );
        let monitor_label = monitor
            .as_deref()
            .map(|m| crate::agent::display_named(&reg, m))
            .unwrap_or_else(|| "(none)".to_string());
        let failures_label: Vec<String> = failures
            .iter()
            .map(|f| crate::agent::display_named(&reg, f))
            .collect();
        (statuses, group_label, monitor_label, failures_label)
    };
    let finished = peers.iter().filter(|pid| !spawned.contains(*pid)).count()
        + statuses
            .iter()
            .filter(|(pid, _, status)| spawned.contains(pid) && status.is_terminal())
            .count();

    let mut out = format!(
        "workflow group {group_label}: {finished}/{} peers finished{}\nmonitor: {monitor_label}",
        peers.len(),
        wait_note.unwrap_or_default(),
    );
    if !failures.is_empty() {
        out.push_str(&format!("\nspawn failures: {}", failures_label.join("; ")));
    }
    out.push_str(&format!("\ndelegate: {summary}"));
    if !worktree_note.is_empty() {
        out.push_str(&worktree_note);
    }
    for (i, (pid, peer_label, status)) in statuses.iter().enumerate() {
        let label = tasks
            .get(i)
            .and_then(|t| t.label.clone())
            .unwrap_or_else(|| format!("peer {}", i + 1));
        out.push_str(&format!(
            "\n\n--- {}. {} [{}] ({})\n",
            i + 1,
            label,
            peer_label,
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

    #[test]
    fn terminal_status_includes_killed() {
        assert!(AgentStatus::Killed.is_terminal());
        assert!(AgentStatus::Completed.is_terminal());
        assert!(AgentStatus::Stopped.is_terminal());
        assert!(AgentStatus::Archived.is_terminal());
        assert!(!AgentStatus::Running.is_terminal());
        assert!(!AgentStatus::Paused.is_terminal());
        assert!(!AgentStatus::SleepingMonitor.is_terminal());
    }

    #[test]
    fn non_git_worktree_preflight_detection() {
        let err = "delegate: worktree preflight failed for peer agent-9: \
            git worktree add failed: fatal: not a git repository (or any of the parent directories): .git";
        assert!(is_non_git_worktree_preflight(err));
        assert!(!is_non_git_worktree_preflight(
            "delegate: worktree preflight failed for peer agent-9: permission denied"
        ));
        assert!(!is_non_git_worktree_preflight("delegate: interrupted"));
    }

    #[test]
    fn spawn_failure_ids_extracts_from_summary_section() {
        let summary = "job group group-7 RUNNING\npeers: L1G1A1 (agent-51), L1G1A2 (agent-52)\nspawn failures: L1G1A2 (agent-52): boom";
        let ids = spawn_failure_ids(summary);
        assert!(ids.contains("agent-52"), "{ids:?}");
        assert!(!ids.contains("agent-51"), "{ids:?}");
        assert!(spawn_failure_ids("no failures here").is_empty());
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
