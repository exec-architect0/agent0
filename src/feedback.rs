//! Durable user feedback (dsh `ctx.feedback` seam).
//!
//! Records are appended to a JSON array at `state_dir()/feedback.json`
//! with atomic unique-tmp+rename writes. Each record carries the owning
//! agent id, a target (`session` or `message:<seq>`), an optional
//! integer rating, free text, and a creation timestamp (ms).

use crate::agent::Runner;
use crate::config::{now_unix, state_dir};
use crate::provider::{ToolCall, ToolDef};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FeedbackRecord {
    pub id: String,
    pub agent_id: String,
    pub target: String,
    pub rating: Option<i64>,
    pub text: String,
    pub created_ms: u64,
}

fn now_ms() -> u64 {
    now_unix().saturating_mul(1000)
}

pub fn feedback_path() -> PathBuf {
    state_dir().join("feedback.json")
}

fn load_at(path: &Path) -> Vec<FeedbackRecord> {
    match std::fs::read_to_string(path) {
        Ok(s) => serde_json::from_str(&s).unwrap_or_default(),
        Err(_) => Vec::new(),
    }
}

fn save_at(path: &Path, records: &[FeedbackRecord]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let tmp = path.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4().simple()));
    let body = serde_json::to_string_pretty(records).map_err(|e| e.to_string())?;
    std::fs::write(&tmp, body).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())?;
    Ok(())
}

pub(crate) fn record_at(
    path: &Path,
    agent_id: &str,
    target: &str,
    rating: Option<i64>,
    text: &str,
) -> Result<FeedbackRecord, String> {
    let mut records = load_at(path);
    let rec = FeedbackRecord {
        id: uuid::Uuid::new_v4().to_string(),
        agent_id: agent_id.to_string(),
        target: if target.trim().is_empty() {
            "session".to_string()
        } else {
            target.to_string()
        },
        rating,
        text: text.to_string(),
        created_ms: now_ms(),
    };
    records.push(rec.clone());
    save_at(path, &records)?;
    Ok(rec)
}

pub fn record(
    agent_id: &str,
    target: &str,
    rating: Option<i64>,
    text: &str,
) -> Result<FeedbackRecord, String> {
    record_at(&feedback_path(), agent_id, target, rating, text)
}

pub(crate) fn list_at(path: &Path, agent_id: &str) -> Vec<FeedbackRecord> {
    load_at(path)
        .into_iter()
        .filter(|r| r.agent_id == agent_id)
        .collect()
}

pub fn list(agent_id: &str) -> Vec<FeedbackRecord> {
    list_at(&feedback_path(), agent_id)
}

// ---------------- Tool bridge ----------------

pub const REASON_TOOLS: &[&str] = &["feedback"];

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
    let p = |pairs: &[(&str, Value)]| -> serde_json::Map<String, Value> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect()
    };
    let s = |d: &str| json!({"type":"string","description":d});
    let i = |d: &str| json!({"type":"integer","description":d});

    vec![exec(
        "feedback",
        "Record user feedback for this agent/session (optional rating, target session or message:<seq>).",
        p(&[
            ("target", s("Feedback target: \"session\" (default) or \"message:<seq>\"")),
            ("rating", i("Optional integer rating")),
            ("text", s("Feedback text")),
        ]),
        &["text"],
    )]
}

/// Returns `Some(text)` for the feedback tool, `None` for anything else.
pub async fn execute(runner: &Runner, call: &ToolCall) -> Option<String> {
    let args = &call.arguments;
    match call.name.as_str() {
        "feedback" => {
            let text = args.get("text").and_then(|v| v.as_str()).unwrap_or("");
            if text.trim().is_empty() {
                return Some("ERROR: feedback requires non-empty text".to_string());
            }
            let target = args
                .get("target")
                .and_then(|v| v.as_str())
                .unwrap_or("session");
            let rating = args.get("rating").and_then(|v| v.as_i64()).or_else(|| {
                args.get("rating")
                    .and_then(|v| v.as_u64())
                    .and_then(|n| i64::try_from(n).ok())
            });
            Some(match record(&runner.agent_id, target, rating, text) {
                Ok(rec) => format!("feedback recorded {}", rec.id),
                Err(e) => format!("ERROR: {e}"),
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path() -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "agent0-feedback-test-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        dir.join("feedback.json")
    }

    fn cleanup(path: &Path) {
        if let Some(parent) = path.parent() {
            let _ = std::fs::remove_dir_all(parent);
        }
    }

    #[test]
    fn record_list_roundtrip_rating_preserved() {
        let path = temp_path();
        let r1 = record_at(&path, "agent-1", "session", Some(5), "great").unwrap();
        assert_eq!(r1.agent_id, "agent-1");
        assert_eq!(r1.target, "session");
        assert_eq!(r1.rating, Some(5));
        assert_eq!(r1.text, "great");
        assert!(!r1.id.is_empty());
        assert!(r1.created_ms > 0);
        assert!(path.exists());

        let r2 = record_at(&path, "agent-1", "message:42", None, "meh").unwrap();
        assert_ne!(r1.id, r2.id);
        let _ = record_at(&path, "agent-2", "session", Some(1), "other").unwrap();

        let mine = list_at(&path, "agent-1");
        assert_eq!(mine, vec![r1, r2]);
        assert_eq!(mine[0].rating, Some(5));
        assert_eq!(mine[1].rating, None);
        assert_eq!(mine[1].target, "message:42");

        let theirs = list_at(&path, "agent-2");
        assert_eq!(theirs.len(), 1);
        assert_eq!(theirs[0].rating, Some(1));

        assert!(list_at(&path, "nobody").is_empty());
        cleanup(&path);
    }

    #[test]
    fn empty_target_defaults_to_session() {
        let path = temp_path();
        let r = record_at(&path, "agent-1", "", None, "hi").unwrap();
        assert_eq!(r.target, "session");
        cleanup(&path);
    }
}
