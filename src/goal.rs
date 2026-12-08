//! Durable per-agent goal objective (dsh `ctx.goals` seam).
//!
//! One goal per agent, stored at
//! `notebook_root()/<agent_id>/goal.json` with atomic
//! unique-tmp+rename writes. Updates are CAS-guarded by `revision`;
//! `note_blocked_round` counts blocked rounds and auto-blocks the goal
//! at 3. Internal `*_in` helpers take an explicit notebook root so
//! tests never touch the real state dir.

use crate::agent::notebook_root;
use crate::agent::Runner;
use crate::config::now_unix;
use crate::provider::{ToolCall, ToolDef};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum GoalPhase {
    Active,
    Paused,
    Completed,
    Blocked,
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
pub struct Goal {
    pub id: String,
    pub revision: u64,
    pub objective: String,
    pub phase: GoalPhase,
    pub rounds_blocked: u64,
    pub created_ms: u64,
    pub updated_ms: u64,
}

fn now_ms() -> u64 {
    now_unix().saturating_mul(1000)
}

pub(crate) fn goal_path_in(root: &Path, agent_id: &str) -> PathBuf {
    root.join(agent_id).join("goal.json")
}

fn save_goal_to(path: &Path, goal: &Goal) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp = path.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4().simple()));
    let body = serde_json::to_string_pretty(goal).map_err(|e| e.to_string())?;
    std::fs::write(&tmp, body).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())?;
    Ok(())
}

fn load_goal_at(path: &Path) -> Option<Goal> {
    let s = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&s).ok()
}

pub(crate) fn get_goal_in(root: &Path, agent_id: &str) -> Option<Goal> {
    load_goal_at(&goal_path_in(root, agent_id))
}

pub(crate) fn set_goal_in(root: &Path, agent_id: &str, objective: &str) -> Result<Goal, String> {
    if objective.trim().is_empty() {
        return Err("objective empty".to_string());
    }
    let now = now_ms();
    let goal = Goal {
        id: uuid::Uuid::new_v4().to_string(),
        revision: 1,
        objective: objective.to_string(),
        phase: GoalPhase::Active,
        rounds_blocked: 0,
        created_ms: now,
        updated_ms: now,
    };
    save_goal_to(&goal_path_in(root, agent_id), &goal)?;
    Ok(goal)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn update_goal_in(
    root: &Path,
    agent_id: &str,
    expected_revision: u64,
    phase: Option<GoalPhase>,
    objective: Option<&str>,
) -> Result<Goal, String> {
    if let Some(o) = objective {
        if o.trim().is_empty() {
            return Err("objective empty".to_string());
        }
    }
    let path = goal_path_in(root, agent_id);
    let mut goal = load_goal_at(&path).ok_or_else(|| format!("no goal for agent '{agent_id}'"))?;
    if goal.revision != expected_revision {
        return Err("revision mismatch".to_string());
    }
    if let Some(ph) = phase {
        goal.phase = ph;
    }
    if let Some(o) = objective {
        goal.objective = o.to_string();
    }
    goal.revision = goal.revision.saturating_add(1);
    goal.updated_ms = now_ms();
    save_goal_to(&path, &goal)?;
    Ok(goal)
}

pub(crate) fn note_blocked_round_in(root: &Path, agent_id: &str) -> Result<Goal, String> {
    let path = goal_path_in(root, agent_id);
    let mut goal = load_goal_at(&path).ok_or_else(|| format!("no goal for agent '{agent_id}'"))?;
    goal.rounds_blocked = goal.rounds_blocked.saturating_add(1);
    if goal.rounds_blocked >= 3 {
        goal.phase = GoalPhase::Blocked;
    }
    goal.revision = goal.revision.saturating_add(1);
    goal.updated_ms = now_ms();
    save_goal_to(&path, &goal)?;
    Ok(goal)
}

/// Load the existing goal for `agent_id` (no file is created).
pub fn get_goal(agent_id: &str) -> Option<Goal> {
    get_goal_in(&notebook_root(), agent_id)
}

/// Create (or replace) the goal for `agent_id`: new uuid, revision 1, Active.
pub fn set_goal(agent_id: &str, objective: &str) -> Result<Goal, String> {
    set_goal_in(&notebook_root(), agent_id, objective)
}

/// CAS update: fails with `Err("revision mismatch")` when stale.
pub fn update_goal(
    agent_id: &str,
    expected_revision: u64,
    phase: Option<GoalPhase>,
    objective: Option<&str>,
) -> Result<Goal, String> {
    update_goal_in(
        &notebook_root(),
        agent_id,
        expected_revision,
        phase,
        objective,
    )
}

/// Increment `rounds_blocked`; auto-sets phase to Blocked at >= 3.
pub fn note_blocked_round(agent_id: &str) -> Result<Goal, String> {
    note_blocked_round_in(&notebook_root(), agent_id)
}

// ---------------- Tool bridge ----------------

pub const REASON_TOOLS: &[&str] = &["create_goal", "update_goal"];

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

    vec![
        exec(
            "create_goal",
            "Set this agent's durable goal objective (creates a new goal, revision 1, phase active).",
            p(&[("objective", s("Durable objective for this agent"))]),
            &["objective"],
        ),
        meta(
            "get_goal",
            "Get this agent's durable goal, if any.",
            p(&[]),
            &[],
        ),
        exec(
            "update_goal",
            "CAS-update this agent's goal: expected_revision must match the current revision.",
            p(&[
                (
                    "phase",
                    s("Optional new phase: active|paused|completed|blocked"),
                ),
                ("objective", s("Optional new objective text")),
                (
                    "expected_revision",
                    i("Revision observed via get_goal (CAS guard)"),
                ),
            ]),
            &["expected_revision"],
        ),
    ]
}

fn arg_str(args: &Value, k: &str) -> String {
    args.get(k)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

fn render_goal(goal: &Goal) -> String {
    serde_json::to_string_pretty(goal).unwrap_or_else(|_| format!("{goal:?}"))
}

fn parse_phase(raw: &str) -> Option<GoalPhase> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "active" => Some(GoalPhase::Active),
        "paused" => Some(GoalPhase::Paused),
        "completed" => Some(GoalPhase::Completed),
        "blocked" => Some(GoalPhase::Blocked),
        _ => None,
    }
}

/// Returns `Some(text)` for goal tools, `None` for anything else.
pub async fn execute(runner: &Runner, call: &ToolCall) -> Option<String> {
    let args = &call.arguments;
    match call.name.as_str() {
        "create_goal" => {
            let objective = arg_str(args, "objective");
            Some(match set_goal(&runner.agent_id, &objective) {
                Ok(g) => render_goal(&g),
                Err(e) => format!("ERROR: {e}"),
            })
        }
        "get_goal" => Some(match get_goal(&runner.agent_id) {
            Some(g) => render_goal(&g),
            None => "(no goal set for this agent)".to_string(),
        }),
        "update_goal" => {
            let Some(expected) = args.get("expected_revision").and_then(|v| v.as_u64()) else {
                return Some("ERROR: update_goal requires integer expected_revision".to_string());
            };
            let phase_raw = args.get("phase").and_then(|v| v.as_str());
            let phase = match phase_raw {
                Some(r) => match parse_phase(r) {
                    Some(p) => Some(p),
                    None => {
                        return Some(format!(
                            "ERROR: invalid phase '{r}' (active|paused|completed|blocked)"
                        ))
                    }
                },
                None => None,
            };
            let objective = args.get("objective").and_then(|v| v.as_str());
            Some(
                match update_goal(&runner.agent_id, expected, phase, objective) {
                    Ok(g) => render_goal(&g),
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
            "agent0-goal-test-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn set_and_get_goal() {
        let root = temp_root();
        assert!(get_goal_in(&root, "agent-1").is_none());
        let g = set_goal_in(&root, "agent-1", "ship the thing").unwrap();
        assert_eq!(g.revision, 1);
        assert_eq!(g.phase, GoalPhase::Active);
        assert_eq!(g.rounds_blocked, 0);
        assert!(!g.id.is_empty());
        assert!(goal_path_in(&root, "agent-1").exists());
        let fetched = get_goal_in(&root, "agent-1").unwrap();
        assert_eq!(fetched, g);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn update_goal_cas() {
        let root = temp_root();
        let g = set_goal_in(&root, "agent-1", "first").unwrap();
        let err = update_goal_in(&root, "agent-1", 99, Some(GoalPhase::Paused), None).unwrap_err();
        assert_eq!(err, "revision mismatch");
        let updated = update_goal_in(
            &root,
            "agent-1",
            g.revision,
            Some(GoalPhase::Paused),
            Some("second"),
        )
        .unwrap();
        assert_eq!(updated.revision, 2);
        assert_eq!(updated.phase, GoalPhase::Paused);
        assert_eq!(updated.objective, "second");
        assert_eq!(updated.id, g.id);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn note_blocked_rounds_auto_block_at_three() {
        let root = temp_root();
        set_goal_in(&root, "agent-1", "obj").unwrap();
        let g1 = note_blocked_round_in(&root, "agent-1").unwrap();
        assert_eq!(g1.rounds_blocked, 1);
        assert_eq!(g1.phase, GoalPhase::Active);
        let g2 = note_blocked_round_in(&root, "agent-1").unwrap();
        assert_eq!(g2.rounds_blocked, 2);
        assert_eq!(g2.phase, GoalPhase::Active);
        let g3 = note_blocked_round_in(&root, "agent-1").unwrap();
        assert_eq!(g3.rounds_blocked, 3);
        assert_eq!(g3.phase, GoalPhase::Blocked);
        let _ = std::fs::remove_dir_all(&root);
    }
}
