//! Interaction seams: slash-command registry, plan mode, user questions.
//!
//! - Plan mode: per-agent persisted [`PlanState`] at
//!   `notebook_root()/<agent_id>/plan.json` (atomic write). The agent works
//!   read-only while a plan is active and submits it via the
//!   `exit_plan_mode` tool (approval-gated through `crate::approval::gate`).
//! - Commands registry: builtins (mirroring the TUI) merged with on-disk
//!   slash templates discovered by `crate::skills::discover_slash_commands`.
//! - Questions broker: `ask_user_question` registers a oneshot sender keyed
//!   by a uuid; the front-end lists [`pending_questions`] and answers with
//!   [`answer_question`].
//!
//! Integration: the dispatcher must merge [`tool_definitions`] into
//! `tools::tool_definitions`, add [`REASON_TOOLS`] to `tools::REASON_REQUIRED`,
//! and route those tool names to [`execute`] before its other arms.

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use tokio::sync::oneshot;

// ---------------- Plan mode ----------------

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanState {
    #[serde(default)]
    pub active: bool,
    #[serde(default)]
    pub plan: String,
}

fn plan_file(dir: &Path) -> PathBuf {
    dir.join("plan.json")
}

/// Load plan state from `<dir>/plan.json` (`dir` = the agent's notebook dir);
/// missing/corrupt file yields the inactive default.
pub(crate) fn plan_state_at(dir: &Path) -> PlanState {
    match std::fs::read_to_string(plan_file(dir)) {
        Ok(s) => serde_json::from_str(&s).unwrap_or_default(),
        Err(_) => PlanState::default(),
    }
}

/// Atomically write plan state to `<dir>/plan.json` (tmp file + rename).
pub(crate) fn set_plan_at(dir: &Path, active: bool, plan: &str) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    let state = PlanState {
        active,
        plan: plan.to_string(),
    };
    let body = serde_json::to_string_pretty(&state).map_err(|e| e.to_string())?;
    let tmp = dir.join(format!("plan.json.{}.tmp", uuid::Uuid::new_v4().simple()));
    std::fs::write(&tmp, &body).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    if let Err(e) = std::fs::rename(&tmp, plan_file(dir)) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("install {}: {e}", plan_file(dir).display()));
    }
    Ok(())
}

pub fn plan_state(agent_id: &str) -> PlanState {
    plan_state_at(&crate::agent::notebook_root().join(agent_id))
}

pub fn set_plan(agent_id: &str, active: bool, plan: &str) -> Result<(), String> {
    set_plan_at(&crate::agent::notebook_root().join(agent_id), active, plan)
}

pub fn enter_plan_prompt_hint() -> &'static str {
    "Plan mode is active for this agent: investigate read-only (read/grep/glob/notebook \
tools; do not write, edit, or run mutating shell commands), draft the plan, and record \
it with set_plan semantics (the /plan command persists it per-agent), then call \
exit_plan_mode with a non-empty `reason` to submit the plan for user approval. \
After approval the user continues the task in normal mode."
}

// ---------------- Commands registry ----------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandSpec {
    pub name: String,
    pub description: String,
    pub builtin: bool,
}

/// Builtin slash commands (names/descriptions mirrored from the TUI).
pub fn builtin_commands() -> Vec<CommandSpec> {
    let c = |name: &str, description: &str| CommandSpec {
        name: name.to_string(),
        description: description.to_string(),
        builtin: true,
    };
    vec![
        c(
            "compact",
            "Compact context now (out-of-band handoff + compacted notebook)",
        ),
        c("compress", "Alias for /compact"),
        c("new", "Start a new chat"),
        c(
            "provider",
            "Open provider configuration / select model provider",
        ),
        c("graph", "Show the agent graph"),
        c("help", "Show help and available commands"),
        c("pin", "Pin/unpin the current chat"),
        c(
            "clear",
            "Clear the current chat (notebook and raw log are preserved on disk)",
        ),
        c("model", "Show or set the active model (/model <name>)"),
        c(
            "profile",
            "Show or set the sandbox/approval permission profile",
        ),
        c(
            "plan",
            "Toggle plan mode: enter read-only planning, or review/exit the active plan",
        ),
        c("goal", "Show or set the current goal for this chat/agent"),
        c("feedback", "Send feedback / report an issue"),
        c("quit", "Quit agent0"),
    ]
}

/// On-disk slash-template commands (`builtin=false`) from
/// `crate::skills::discover_slash_commands`.
pub fn template_commands(cwd: &Path) -> Vec<CommandSpec> {
    crate::skills::discover_slash_commands(cwd)
        .into_iter()
        .map(|(name, path)| CommandSpec {
            name,
            description: format!("Slash-command template ({})", path.display()),
            builtin: false,
        })
        .collect()
}

/// Full registry: builtins plus template commands (templates never shadow a
/// builtin of the same name).
pub fn register_template_commands(cwd: &Path) -> Vec<CommandSpec> {
    let mut out = builtin_commands();
    for t in template_commands(cwd) {
        if !out.iter().any(|c| c.name == t.name) {
            out.push(t);
        }
    }
    out
}

// ---------------- Questions broker ----------------

static QUESTIONS: OnceLock<Mutex<HashMap<String, oneshot::Sender<String>>>> = OnceLock::new();

fn questions() -> &'static Mutex<HashMap<String, oneshot::Sender<String>>> {
    QUESTIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn register_question(id: &str) -> oneshot::Receiver<String> {
    let (tx, rx) = oneshot::channel();
    if let Ok(mut map) = questions().lock() {
        map.insert(id.to_string(), tx);
    }
    rx
}

fn forget_question(id: &str) {
    if let Ok(mut map) = questions().lock() {
        map.remove(id);
    }
}

/// Deliver `text` as the answer to the pending question `id`.
/// Returns false if no such pending question (or the waiter hung up).
pub fn answer_question(id: &str, text: &str) -> bool {
    let sender = {
        let mut map = match questions().lock() {
            Ok(m) => m,
            Err(_) => return false,
        };
        map.remove(id)
    };
    match sender {
        Some(tx) => tx.send(text.to_string()).is_ok(),
        None => false,
    }
}

/// Ids of currently pending user questions (sorted for determinism).
pub fn pending_questions() -> Vec<String> {
    let mut ids: Vec<String> = match questions().lock() {
        Ok(m) => m.keys().cloned().collect(),
        Err(_) => Vec::new(),
    };
    ids.sort();
    ids
}

/// Effective wait for `ask_user_question`: explicit positive `timeout_secs`
/// capped at 3600; -1 / missing / non-positive means wait indefinitely,
/// still capped at 3600s.
pub(crate) fn question_timeout_secs(args: &Value) -> u64 {
    match args.get("timeout_secs").and_then(|v| v.as_i64()) {
        Some(v) if v > 0 => v.min(3600) as u64,
        _ => 3600,
    }
}

// ---------------- Tools ----------------

pub const REASON_TOOLS: &[&str] = &["ask_user_question", "exit_plan_mode"];

fn reason_prop() -> Value {
    json!({"type":"string","description":"REQUIRED non-empty: brief decision rationale for this call, or \"nan\"/\"none\" to explicitly acknowledge a trivial/routine action. Empty/missing reason is rejected."})
}

pub fn tool_definitions() -> Vec<crate::provider::ToolDef> {
    let exec = |name: &str,
                desc: &str,
                mut props: Map<String, Value>,
                required: &[&str]|
     -> crate::provider::ToolDef {
        props.insert("reason".to_string(), reason_prop());
        let mut req: Vec<Value> = required.iter().map(|r| json!(r)).collect();
        req.push(json!("reason"));
        crate::provider::ToolDef {
            name: name.into(),
            description: desc.into(),
            parameters: json!({"type":"object","properties":props,"required":req,"additionalProperties":false}),
        }
    };
    let p = |pairs: &[(&str, Value)]| -> Map<String, Value> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect()
    };
    let s = |d: &str| json!({"type":"string","description":d});
    let i = |d: &str| json!({"type":"integer","description":d});

    vec![
        exec(
            "ask_user_question",
            "Ask the user a question and wait for their answer. Returns the \
             answer text, or a TIMEOUT note if nobody answered in time. \
             Use sparingly: ask only when a decision blocks safe progress.",
            p(&[
                ("question", s("The question to ask the user")),
                (
                    "timeout_secs",
                    i("Optional wait seconds: -1 (or omitted) waits indefinitely, capped at 3600s"),
                ),
            ]),
            &["question"],
        ),
        exec(
            "exit_plan_mode",
            "Exit plan mode and submit the recorded plan for user approval. \
             Only valid while plan mode is active; approval-gated when \
             listed in permissions.confirm_tools.",
            p(&[]),
            &[],
        ),
    ]
}

/// Execute `ask_user_question` / `exit_plan_mode`. Returns `None` for any
/// other tool name (dispatcher should fall through to its other arms).
pub async fn execute(
    runner: &crate::agent::Runner,
    call: &crate::provider::ToolCall,
) -> Option<String> {
    match call.name.as_str() {
        "ask_user_question" => {
            let question = call
                .arguments
                .get("question")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if question.trim().is_empty() {
                return Some("ERROR: ask_user_question requires a non-empty `question`".into());
            }
            let id = uuid::Uuid::new_v4().simple().to_string();
            let rx = register_question(&id);
            let secs = question_timeout_secs(&call.arguments);
            let waited = tokio::time::timeout(std::time::Duration::from_secs(secs), rx).await;
            forget_question(&id);
            Some(match waited {
                Ok(Ok(text)) => text,
                Ok(Err(_)) => format!(
                    "ERROR: question channel closed before the user answered (id {id}; question: {question})"
                ),
                Err(_) => format!(
                    "TIMEOUT: user did not answer within {secs}s (id {id}; question: {question})"
                ),
            })
        }
        "exit_plan_mode" => {
            if let Err(e) =
                crate::approval::gate(runner, "exit_plan_mode", &call.arguments, "exit plan mode")
                    .await
            {
                return Some(format!("ERROR: {e}"));
            }
            let state = plan_state(&runner.agent_id);
            if !state.active {
                return Some(
                    "ERROR: not in plan mode (no active plan to submit; enter plan mode \
                     with /plan and record a plan first)"
                        .to_string(),
                );
            }
            if let Err(e) = set_plan(&runner.agent_id, false, &state.plan) {
                return Some(format!("ERROR: failed to record plan-mode exit: {e}"));
            }
            Some(format!(
                "Plan mode exited; plan submitted for approval:\n{}\n(Ask the user to approve via /plan or continue.)",
                state.plan
            ))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let d =
            std::env::temp_dir().join(format!("agent0-{tag}-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn plan_set_load_roundtrip() {
        let dir = temp_dir("plan");
        assert_eq!(plan_state_at(&dir), PlanState::default());
        set_plan_at(&dir, true, "step 1: investigate").unwrap();
        let st = plan_state_at(&dir);
        assert!(st.active);
        assert_eq!(st.plan, "step 1: investigate");
        // Exiting keeps the plan text, clears the flag.
        set_plan_at(&dir, false, &st.plan).unwrap();
        let st2 = plan_state_at(&dir);
        assert!(!st2.active);
        assert_eq!(st2.plan, "step 1: investigate");
        assert!(plan_file(&dir).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn question_timeout_capped() {
        assert_eq!(question_timeout_secs(&json!({})), 3600);
        assert_eq!(question_timeout_secs(&json!({"timeout_secs": -1})), 3600);
        assert_eq!(question_timeout_secs(&json!({"timeout_secs": 0})), 3600);
        assert_eq!(question_timeout_secs(&json!({"timeout_secs": 5})), 5);
        assert_eq!(question_timeout_secs(&json!({"timeout_secs": 99999})), 3600);
    }

    #[test]
    fn tool_defs_are_reason_required() {
        let defs = tool_definitions();
        let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(names, REASON_TOOLS);
        for d in &defs {
            assert_eq!(d.parameters["type"], json!("object"));
            let req = d.parameters["required"].as_array().unwrap();
            assert!(
                req.iter().any(|r| r == "reason"),
                "{} missing reason",
                d.name
            );
            assert_eq!(d.parameters["additionalProperties"], json!(false));
        }
        let ask = &defs[0];
        assert_eq!(
            ask.parameters["properties"]["question"]["type"],
            json!("string")
        );
        assert_eq!(
            ask.parameters["properties"]["timeout_secs"]["type"],
            json!("integer")
        );
        assert!(ask.parameters["required"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r == "question"));
    }

    #[test]
    fn builtin_registry_names() {
        let cmds = builtin_commands();
        let names: Vec<&str> = cmds.iter().map(|c| c.name.as_str()).collect();
        for want in [
            "compact", "compress", "new", "provider", "graph", "help", "pin", "clear", "model",
            "profile", "plan", "goal", "feedback", "quit",
        ] {
            assert!(names.contains(&want), "missing builtin {want}");
        }
        assert!(cmds.iter().all(|c| c.builtin));
        assert!(cmds.iter().all(|c| !c.description.is_empty()));

        let merged = register_template_commands(&temp_dir("cmds-empty"));
        for b in &cmds {
            assert!(merged.iter().any(|c| &c.name == &b.name && c.builtin));
        }
        // Template specs (if any on this host) never claim builtin.
        assert!(template_commands(&temp_dir("cmds-tmpl"))
            .iter()
            .all(|c| !c.builtin));
    }

    #[tokio::test]
    async fn broker_answer_roundtrip() {
        let id = format!("test-q-{}", uuid::Uuid::new_v4().simple());
        let rx = register_question(&id);
        assert!(pending_questions().contains(&id));
        assert!(answer_question(&id, "yes, proceed"));
        assert!(
            !answer_question(&id, "again"),
            "second answer: no pending sender"
        );
        assert!(!pending_questions().contains(&id));
        assert_eq!(rx.await.unwrap(), "yes, proceed");
    }

    #[test]
    fn plan_hint_mentions_exit_tool() {
        let hint = enter_plan_prompt_hint();
        assert!(hint.contains("exit_plan_mode"));
        assert!(hint.contains("read-only"));
    }
}
