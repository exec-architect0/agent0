//! Agent Teams shared task board (dsh Agent Teams seam).
//!
//! One board per root (level-0) agent, stored at
//! `notebook_root()/<root_agent_id>/team.json` with atomic
//! unique-tmp+rename writes. Tasks carry a per-task CAS `revision`;
//! the board itself has a monotonically increasing `revision`.
//! `blocked_by` edges are validated (exist, not deleted) and kept
//! acyclic. Deleting a task is a tombstone (`status = "deleted"`):
//! retained on disk, hidden from the default list.
//!
//! Tool calls resolve the board root by walking the registry parent
//! chain to level 0 (`find_root` / `root_of`), falling back to the
//! caller's own id when the chain is broken or absent. Internal
//! `*_in` helpers take an explicit notebook root for tests.

use crate::agent::{notebook_root, AgentState, Registry, Runner};
use crate::provider::{ToolCall, ToolDef};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::Mutex;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TeamTask {
    pub id: String,
    pub title: String,
    /// pending | in_progress | completed | deleted
    pub status: String,
    pub blocked_by: Vec<String>,
    pub write_scopes: Vec<String>,
    pub assignee: Option<String>,
    pub revision: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TeamBoard {
    pub root_agent: String,
    pub revision: u64,
    pub tasks: Vec<TeamTask>,
}

const STATUSES: &[&str] = &["pending", "in_progress", "completed", "deleted"];

fn normalize_status(raw: &str) -> String {
    raw.trim().to_ascii_lowercase().replace('-', "_")
}

pub(crate) fn team_path_in(nb_root: &Path, root_agent: &str) -> PathBuf {
    nb_root.join(root_agent).join("team.json")
}

pub(crate) fn load_board_in(nb_root: &Path, root_agent: &str) -> TeamBoard {
    let p = team_path_in(nb_root, root_agent);
    if let Ok(s) = std::fs::read_to_string(&p) {
        if let Ok(b) = serde_json::from_str::<TeamBoard>(&s) {
            return b;
        }
    }
    TeamBoard {
        root_agent: root_agent.to_string(),
        revision: 0,
        tasks: Vec::new(),
    }
}

pub(crate) fn save_board_in(nb_root: &Path, board: &TeamBoard) -> Result<(), String> {
    let p = team_path_in(nb_root, &board.root_agent);
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp = p.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4().simple()));
    let body = serde_json::to_string_pretty(board).map_err(|e| e.to_string())?;
    std::fs::write(&tmp, body).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &p).map_err(|e| e.to_string())?;
    Ok(())
}

/// Load the board for `root` (empty board when nothing is stored yet).
pub fn load_board(root: &str) -> TeamBoard {
    load_board_in(&notebook_root(), root)
}

/// Atomically persist `board` under its own `root_agent`.
pub fn save_board(board: &TeamBoard) -> Result<(), String> {
    save_board_in(&notebook_root(), board)
}

fn dedup(ids: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for id in ids {
        let id = id.trim().to_string();
        if !id.is_empty() && seen.insert(id.clone()) {
            out.push(id);
        }
    }
    out
}

fn validate_blocked_by(board: &TeamBoard, blocked_by: &[String]) -> Result<(), String> {
    for dep in blocked_by {
        match board.tasks.iter().find(|t| &t.id == dep) {
            None => return Err(format!("unknown blocked_by task '{dep}'")),
            Some(t) if t.status == "deleted" => {
                return Err(format!("blocked_by task '{dep}' is deleted"))
            }
            Some(_) => {}
        }
    }
    Ok(())
}

fn dfs_cycle(
    id: &str,
    edges: &HashMap<&str, &TeamTask>,
    visited: &mut HashSet<String>,
    stack: &mut HashSet<String>,
) -> bool {
    if stack.contains(id) {
        return true;
    }
    if visited.contains(id) {
        return false;
    }
    let Some(task) = edges.get(id) else {
        return false;
    };
    stack.insert(id.to_string());
    for dep in &task.blocked_by {
        if dfs_cycle(dep, edges, visited, stack) {
            return true;
        }
    }
    stack.remove(id);
    visited.insert(id.to_string());
    false
}

/// True when a `blocked_by` cycle is reachable from `start`.
fn has_cycle_from(tasks: &[TeamTask], start: &str) -> bool {
    let edges: HashMap<&str, &TeamTask> = tasks
        .iter()
        .filter(|t| t.status != "deleted")
        .map(|t| (t.id.as_str(), t))
        .collect();
    let mut visited = HashSet::new();
    let mut stack = HashSet::new();
    dfs_cycle(start, &edges, &mut visited, &mut stack)
}

pub(crate) fn create_task_in(
    nb_root: &Path,
    root: &str,
    title: &str,
    blocked_by: Vec<String>,
    write_scopes: Vec<String>,
) -> Result<TeamTask, String> {
    if title.trim().is_empty() {
        return Err("title empty".to_string());
    }
    let blocked_by = dedup(blocked_by);
    let mut board = load_board_in(nb_root, root);
    validate_blocked_by(&board, &blocked_by)?;
    let task = TeamTask {
        id: format!("task-{}", uuid::Uuid::new_v4().simple()),
        title: title.to_string(),
        status: "pending".to_string(),
        blocked_by,
        write_scopes: dedup(write_scopes),
        assignee: None,
        revision: 1,
    };
    // Provisional cycle check (edges back to a freshly minted id are
    // impossible for callers, but keep the invariant airtight).
    let mut probe = board.tasks.clone();
    probe.push(task.clone());
    if has_cycle_from(&probe, &task.id) {
        return Err("cycle detected in blocked_by graph".to_string());
    }
    board.revision = board.revision.saturating_add(1);
    board.tasks.push(task.clone());
    save_board_in(nb_root, &board)?;
    Ok(task)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn update_task_in(
    nb_root: &Path,
    root: &str,
    task_id: &str,
    expected_revision: u64,
    status: Option<&str>,
    assignee: Option<&str>,
    blocked_by: Option<Vec<String>>,
) -> Result<TeamTask, String> {
    let mut board = load_board_in(nb_root, root);
    let idx = board
        .tasks
        .iter()
        .position(|t| t.id == task_id)
        .ok_or_else(|| format!("no task '{task_id}'"))?;
    if board.tasks[idx].revision != expected_revision {
        return Err("revision mismatch".to_string());
    }
    if let Some(s) = status {
        let norm = normalize_status(s);
        if !STATUSES.contains(&norm.as_str()) {
            return Err(format!(
                "invalid status '{s}' (pending|in_progress|completed|deleted)"
            ));
        }
    }
    let new_blocked = match &blocked_by {
        Some(list) => {
            let list = dedup(list.clone());
            if list.iter().any(|d| d == task_id) {
                return Err("cycle detected: task cannot be blocked by itself".to_string());
            }
            validate_blocked_by(&board, &list)?;
            Some(list)
        }
        None => None,
    };

    let mut updated = board.tasks[idx].clone();
    if let Some(s) = status {
        updated.status = normalize_status(s);
    }
    if let Some(a) = assignee {
        updated.assignee = if a.trim().is_empty() {
            None
        } else {
            Some(a.to_string())
        };
    }
    if let Some(list) = new_blocked {
        updated.blocked_by = list;
    }
    // Cycle check against the board with this task replaced.
    let mut probe = board.tasks.clone();
    probe[idx] = updated.clone();
    if has_cycle_from(&probe, task_id) {
        return Err("cycle detected in blocked_by graph".to_string());
    }

    updated.revision = updated.revision.saturating_add(1);
    board.tasks[idx] = updated.clone();
    board.revision = board.revision.saturating_add(1);
    save_board_in(nb_root, &board)?;
    Ok(updated)
}

pub(crate) fn list_tasks_in(nb_root: &Path, root: &str, include_deleted: bool) -> Vec<TeamTask> {
    load_board_in(nb_root, root)
        .tasks
        .into_iter()
        .filter(|t| include_deleted || t.status != "deleted")
        .collect()
}

pub(crate) fn get_task_in(nb_root: &Path, root: &str, id: &str) -> Option<TeamTask> {
    load_board_in(nb_root, root)
        .tasks
        .into_iter()
        .find(|t| t.id == id)
}

/// Create a task on `root`'s board. `blocked_by` ids must exist and
/// not be deleted; the resulting graph must stay acyclic.
pub fn create_task(
    root: &str,
    title: &str,
    blocked_by: Vec<String>,
    write_scopes: Vec<String>,
) -> Result<TeamTask, String> {
    create_task_in(&notebook_root(), root, title, blocked_by, write_scopes)
}

/// CAS-update a task by its per-task `revision`. Setting status to
/// `deleted` tombstones the task (retained, hidden from default list).
/// An empty `assignee` string clears the assignee.
pub fn update_task(
    root: &str,
    task_id: &str,
    expected_revision: u64,
    status: Option<&str>,
    assignee: Option<&str>,
    blocked_by: Option<Vec<String>>,
) -> Result<TeamTask, String> {
    update_task_in(
        &notebook_root(),
        root,
        task_id,
        expected_revision,
        status,
        assignee,
        blocked_by,
    )
}

/// List tasks; tombstoned (`deleted`) tasks are hidden unless asked for.
pub fn list_tasks(root: &str, include_deleted: bool) -> Vec<TeamTask> {
    list_tasks_in(&notebook_root(), root, include_deleted)
}

/// Fetch one task by id (tombstones included).
pub fn get_task(root: &str, id: &str) -> Option<TeamTask> {
    get_task_in(&notebook_root(), root, id)
}

/// Pure parent-chain walk to the level-0 root. Falls back to the
/// highest known ancestor (or `id` itself) on broken/cyclic chains.
pub fn find_root(agents: &HashMap<String, AgentState>, id: &str) -> String {
    let mut cur = id.to_string();
    let mut seen: HashSet<String> = HashSet::new();
    loop {
        if !seen.insert(cur.clone()) {
            break;
        }
        let Some(a) = agents.get(&cur) else {
            break;
        };
        if a.level == 0 {
            break;
        }
        match &a.parent {
            Some(p) if p != &cur && agents.contains_key(p) => cur = p.clone(),
            _ => break,
        }
    }
    cur
}

/// Resolve the root agent for `agent_id` via the registry parent chain.
pub async fn root_of(registry: &Arc<Mutex<Registry>>, agent_id: &str) -> String {
    let reg = registry.lock().await;
    find_root(&reg.agents, agent_id)
}

// ---------------- Tool bridge ----------------

pub const REASON_TOOLS: &[&str] = &["team_task_create", "team_task_update"];

fn reason_prop() -> Value {
    json!({"type":"string","description":"REQUIRED non-empty: brief decision rationale for this call, or \"nan\"/\"none\" to explicitly acknowledge a trivial/routine action. Empty/missing reason is rejected."})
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
    let arr = |d: &str| json!({"type":"array","items":{"type":"string"},"description":d});
    let b = |d: &str| json!({"type":"boolean","description":d});

    vec![
        exec(
            "team_task_create",
            "Create a task on your team's shared board (root agent's board). blocked_by tasks must exist and must not create a cycle.",
            p(&[
                ("title", s("Task title")),
                ("blocked_by", arr("Task ids that must complete first")),
                ("write_scopes", arr("Paths/areas this task may write")),
            ]),
            &["title"],
        ),
        meta(
            "team_task_get",
            "Fetch one team task by id from your root agent's board.",
            p(&[("task_id", s("Task id"))]),
            &["task_id"],
        ),
        meta(
            "team_task_list",
            "List team tasks on your root agent's board (deleted tombstones hidden unless include_deleted).",
            p(&[("include_deleted", b("Include deleted tombstones"))]),
            &[],
        ),
        exec(
            "team_task_update",
            "CAS-update a team task by its revision. Status: pending|in_progress|completed|deleted. Empty assignee clears it.",
            p(&[
                ("task_id", s("Task id")),
                ("expected_revision", i("Task revision observed via team_task_get/list (CAS guard)")),
                ("status", s("Optional new status: pending|in_progress|completed|deleted")),
                ("assignee", s("Optional assignee agent id (empty string clears)")),
                ("blocked_by", arr("Optional replacement blocked_by task id list")),
            ]),
            &["task_id", "expected_revision"],
        ),
    ]
}

fn arg_str(args: &Value, k: &str) -> String {
    args.get(k)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

fn arg_str_vec(args: &Value, k: &str) -> Vec<String> {
    args.get(k)
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default()
}

fn render_task(task: &TeamTask) -> String {
    serde_json::to_string_pretty(task).unwrap_or_else(|_| format!("{task:?}"))
}

/// Returns `Some(text)` for team tools, `None` for anything else.
/// The board root is resolved from the registry parent chain.
pub async fn execute(runner: &Runner, call: &ToolCall) -> Option<String> {
    if !matches!(
        call.name.as_str(),
        "team_task_create" | "team_task_get" | "team_task_list" | "team_task_update"
    ) {
        return None;
    }
    let root = root_of(&runner.registry, &runner.agent_id).await;
    let args = &call.arguments;
    match call.name.as_str() {
        "team_task_create" => {
            let title = arg_str(args, "title");
            let blocked_by = arg_str_vec(args, "blocked_by");
            let write_scopes = arg_str_vec(args, "write_scopes");
            Some(match create_task(&root, &title, blocked_by, write_scopes) {
                Ok(t) => render_task(&t),
                Err(e) => format!("ERROR: {e}"),
            })
        }
        "team_task_get" => {
            let task_id = arg_str(args, "task_id");
            Some(match get_task(&root, &task_id) {
                Some(t) => render_task(&t),
                None => format!("(no task '{task_id}' on board for root '{root}')"),
            })
        }
        "team_task_list" => {
            let include_deleted = args
                .get("include_deleted")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let tasks = list_tasks(&root, include_deleted);
            Some(serde_json::to_string_pretty(&tasks).unwrap_or_else(|_| format!("{tasks:?}")))
        }
        "team_task_update" => {
            let task_id = arg_str(args, "task_id");
            let Some(expected) = args.get("expected_revision").and_then(|v| v.as_u64()) else {
                return Some(
                    "ERROR: team_task_update requires integer expected_revision".to_string(),
                );
            };
            let status = args.get("status").and_then(|v| v.as_str());
            let assignee = args.get("assignee").and_then(|v| v.as_str());
            let blocked_by = match args.get("blocked_by") {
                None | Some(Value::Null) => None,
                Some(Value::Array(_)) => Some(arg_str_vec(args, "blocked_by")),
                Some(_) => {
                    return Some("ERROR: blocked_by must be an array of task ids".to_string())
                }
            };
            Some(
                match update_task(&root, &task_id, expected, status, assignee, blocked_by) {
                    Ok(t) => render_task(&t),
                    Err(e) => format!("ERROR: {e}"),
                },
            )
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root() -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "agent0-team-test-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_agent(id: &str, level: u32, parent: Option<&str>) -> AgentState {
        AgentState {
            id: id.to_string(),
            level,
            parent: parent.map(|p| p.to_string()),
            job_group: None,
            title: id.to_string(),
            task: String::new(),
            status: crate::agent::AgentStatus::Running,
            cwd: "/tmp".to_string(),
            worktree: None,
            notebook_dir: String::new(),
            is_monitor: false,
            paused_mid_run: false,
            created_unix: 0,
            last_activity_unix: 0,
            wake_note: None,
            compact_requested: false,
        }
    }

    #[test]
    fn find_root_walks_parent_chain() {
        let mut agents: HashMap<String, AgentState> = HashMap::new();
        agents.insert("root".into(), make_agent("root", 0, None));
        agents.insert("child".into(), make_agent("child", 1, Some("root")));
        agents.insert("grand".into(), make_agent("grand", 2, Some("child")));
        agents.insert("orphan".into(), make_agent("orphan", 3, Some("missing")));
        assert_eq!(find_root(&agents, "grand"), "root");
        assert_eq!(find_root(&agents, "child"), "root");
        assert_eq!(find_root(&agents, "root"), "root");
        assert_eq!(find_root(&agents, "orphan"), "orphan");
        assert_eq!(find_root(&agents, "missing"), "missing");
    }

    #[test]
    fn create_task_validates_blocked_by() {
        let nb = temp_root();
        let err = create_task_in(&nb, "root", "x", vec!["nope".to_string()], vec![]).unwrap_err();
        assert!(err.contains("unknown blocked_by"), "err: {err}");
        let _ = std::fs::remove_dir_all(&nb);
    }

    #[test]
    fn cycle_rejected_on_update() {
        let nb = temp_root();
        let a = create_task_in(&nb, "root", "a", vec![], vec![]).unwrap();
        let b = create_task_in(&nb, "root", "b", vec![a.id.clone()], vec![]).unwrap();
        // b blocked_by a; making a blocked_by b closes a cycle.
        let err = update_task_in(
            &nb,
            "root",
            &a.id,
            a.revision,
            None,
            None,
            Some(vec![b.id.clone()]),
        )
        .unwrap_err();
        assert!(err.contains("cycle"), "err: {err}");
        // Board unchanged after rejection.
        let a_after = get_task_in(&nb, "root", &a.id).unwrap();
        assert!(a_after.blocked_by.is_empty());
        assert_eq!(a_after.revision, a.revision);
        let _ = std::fs::remove_dir_all(&nb);
    }

    #[test]
    fn task_cas_and_deleted_hidden_from_list() {
        let nb = temp_root();
        let a = create_task_in(&nb, "root", "a", vec![], vec!["src/**".to_string()]).unwrap();
        assert_eq!(a.revision, 1);
        assert_eq!(a.status, "pending");

        let err =
            update_task_in(&nb, "root", &a.id, 99, Some("in_progress"), None, None).unwrap_err();
        assert_eq!(err, "revision mismatch");

        let started = update_task_in(
            &nb,
            "root",
            &a.id,
            1,
            Some("in_progress"),
            Some("peer-1"),
            None,
        )
        .unwrap();
        assert_eq!(started.revision, 2);
        assert_eq!(started.status, "in_progress");
        assert_eq!(started.assignee.as_deref(), Some("peer-1"));

        let deleted = update_task_in(&nb, "root", &a.id, 2, Some("deleted"), None, None).unwrap();
        assert_eq!(deleted.status, "deleted");

        assert!(list_tasks_in(&nb, "root", false).is_empty());
        let all = list_tasks_in(&nb, "root", true);
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].status, "deleted");
        // Tombstone retained and fetchable by id.
        assert_eq!(get_task_in(&nb, "root", &a.id).unwrap().status, "deleted");
        // Cannot block on a deleted task.
        let err = create_task_in(&nb, "root", "c", vec![a.id.clone()], vec![]).unwrap_err();
        assert!(err.contains("deleted"), "err: {err}");
        let _ = std::fs::remove_dir_all(&nb);
    }
}
