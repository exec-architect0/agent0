//! Per-agent deliverables registry + workspace-change summary.
//!
//! Deliverables are recorded per agent at
//! `notebook_root()/<agent_id>/deliverables.json` (JSON array, atomic
//! unique-tmp+rename writes, deduped by path). [`workspace_changes`]
//! renders a diff-stat-focused git snapshot of a working directory,
//! mirroring `agent::git_snapshot`'s format at a smaller scale.

use crate::agent::{notebook_root, Runner};
use crate::config::now_unix;
use crate::provider::{ToolCall, ToolDef};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Deliverable {
    pub path: String,
    pub agent_id: String,
    pub created_ms: u64,
    pub note: Option<String>,
}

fn now_ms() -> u64 {
    now_unix().saturating_mul(1000)
}

pub(crate) fn deliverables_path_in(root: &Path, agent_id: &str) -> PathBuf {
    root.join(agent_id).join("deliverables.json")
}

fn load_at(path: &Path) -> Vec<Deliverable> {
    match std::fs::read_to_string(path) {
        Ok(s) => serde_json::from_str(&s).unwrap_or_default(),
        Err(_) => Vec::new(),
    }
}

fn save_at(path: &Path, items: &[Deliverable]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let tmp = path.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4().simple()));
    let body = serde_json::to_string_pretty(items).map_err(|e| e.to_string())?;
    std::fs::write(&tmp, body).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())?;
    Ok(())
}

pub(crate) fn record_at(
    root: &Path,
    agent_id: &str,
    path: &str,
    note: Option<&str>,
) -> Result<Deliverable, String> {
    if path.trim().is_empty() {
        return Err("path empty".to_string());
    }
    let file = deliverables_path_in(root, agent_id);
    let mut items = load_at(&file);
    if let Some(idx) = items.iter().position(|d| d.path == path) {
        let mut updated = items[idx].clone();
        if let Some(n) = note {
            updated.note = Some(n.to_string());
        }
        items[idx] = updated.clone();
        save_at(&file, &items)?;
        return Ok(updated);
    }
    let rec = Deliverable {
        path: path.to_string(),
        agent_id: agent_id.to_string(),
        created_ms: now_ms(),
        note: note.map(|n| n.to_string()),
    };
    items.push(rec.clone());
    save_at(&file, &items)?;
    Ok(rec)
}

pub fn record(agent_id: &str, path: &str, note: Option<&str>) -> Result<Deliverable, String> {
    record_at(&notebook_root(), agent_id, path, note)
}

pub(crate) fn list_at(root: &Path, agent_id: &str) -> Vec<Deliverable> {
    load_at(&deliverables_path_in(root, agent_id))
}

pub fn list(agent_id: &str) -> Vec<Deliverable> {
    list_at(&notebook_root(), agent_id)
}

/// Diff-stat-focused git snapshot of `cwd`: porcelain status plus
/// `git diff --stat`. Falls back to `(not a git work tree)` outside a
/// git work tree (or when git cannot be run).
pub fn workspace_changes(cwd: &Path) -> String {
    let run = |args: &[&str]| -> Option<String> {
        let out = std::process::Command::new("git")
            .args(args)
            .current_dir(cwd)
            .output()
            .ok()?;
        Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
    };
    let inside = match run(&["rev-parse", "--is-inside-work-tree"]) {
        Some(s) => s,
        None => {
            return format!("cwd: {}\n(not a git work tree)", cwd.display());
        }
    };
    if inside != "true" {
        return format!("cwd: {}\n(not a git work tree)", cwd.display());
    }
    let status = run(&["status", "--porcelain"]).unwrap_or_default();
    let diff = run(&["diff", "--stat"]).unwrap_or_default();
    format!(
        "cwd: {}\nstatus:\n{}\ndiff --stat:\n{}",
        cwd.display(),
        if status.is_empty() {
            "(clean)"
        } else {
            &status
        },
        if diff.is_empty() { "(no diff)" } else { &diff }
    )
}

// ---------------- Tool bridge ----------------

pub const REASON_TOOLS: &[&str] = &["present"];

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

    vec![exec(
        "present",
        "Present files as this agent's deliverables (deduped by path), then report the workspace git status + diff stat.",
        p(&[
            (
                "files",
                json!({"type":"array","items":{"type":"string"},"description":"Files to present as deliverables"}),
            ),
            ("note", s("Optional note attached to each presented file")),
        ]),
        &["files"],
    )]
}

/// Returns `Some(text)` for the present tool, `None` for anything else.
pub async fn execute(runner: &Runner, call: &ToolCall) -> Option<String> {
    let args = &call.arguments;
    match call.name.as_str() {
        "present" => {
            let files: Vec<String> = args
                .get("files")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            if files.is_empty() {
                return Some("ERROR: present requires at least one file in `files`".to_string());
            }
            let note = args.get("note").and_then(|v| v.as_str());
            let mut errors: Vec<String> = Vec::new();
            for f in &files {
                if let Err(e) = record(&runner.agent_id, f, note) {
                    errors.push(format!("- ERROR {f}: {e}"));
                }
            }
            let items = list(&runner.agent_id);
            let mut out = String::new();
            out.push_str("deliverables:\n");
            out.push_str(
                &serde_json::to_string_pretty(&items).unwrap_or_else(|_| "[]".to_string()),
            );
            if !errors.is_empty() {
                out.push('\n');
                out.push_str(&errors.join("\n"));
            }
            out.push_str("\nworkspace changes:\n");
            out.push_str(&workspace_changes(&runner.cwd));
            Some(out)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root() -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "agent0-deliverables-test-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn cleanup(dir: &Path) {
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn record_list_dedup() {
        let root = temp_root();
        let first = record_at(&root, "agent-1", "src/main.rs", Some("entry")).unwrap();
        assert_eq!(first.path, "src/main.rs");
        assert_eq!(first.agent_id, "agent-1");
        assert_eq!(first.note.as_deref(), Some("entry"));
        assert!(first.created_ms > 0);
        assert!(deliverables_path_in(&root, "agent-1").exists());

        // Same path again: deduped (still one entry), note updated.
        let again = record_at(&root, "agent-1", "src/main.rs", Some("updated")).unwrap();
        assert_eq!(again.note.as_deref(), Some("updated"));
        assert_eq!(again.created_ms, first.created_ms);
        let items = list_at(&root, "agent-1");
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].note.as_deref(), Some("updated"));

        // Distinct path appends; other agents are independent.
        record_at(&root, "agent-1", "README.md", None).unwrap();
        record_at(&root, "agent-2", "src/main.rs", None).unwrap();
        assert_eq!(list_at(&root, "agent-1").len(), 2);
        assert_eq!(list_at(&root, "agent-2").len(), 1);
        assert!(list_at(&root, "nobody").is_empty());

        assert!(record_at(&root, "agent-1", "  ", None).is_err());
        cleanup(&root);
    }

    #[test]
    fn workspace_changes_non_git_dir() {
        let root = temp_root();
        let out = workspace_changes(&root);
        assert!(out.contains("not a git"), "out: {out}");
        assert!(out.contains("(not a git work tree)"), "out: {out}");
        cleanup(&root);
    }
}
