//! Durable workspace registry (dsh workspace seam).
//!
//! Workspaces are stored as a JSON array at `state_dir()/workspaces.json`
//! with atomic unique-tmp+rename writes. Ids are uuid v4 prefixes (8 hex
//! chars); names are unique. Paths must exist as directories at create
//! time. Resolution accepts id, name, or path.

use crate::agent::Runner;
use crate::config::{now_unix, state_dir};
use crate::provider::{ToolCall, ToolDef};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Workspace {
    pub id: String,
    pub name: String,
    pub path: String,
    pub archived: bool,
    pub created_ms: u64,
}

fn now_ms() -> u64 {
    now_unix().saturating_mul(1000)
}

pub fn workspaces_path() -> PathBuf {
    state_dir().join("workspaces.json")
}

fn load_at(path: &Path) -> Vec<Workspace> {
    match std::fs::read_to_string(path) {
        Ok(s) => serde_json::from_str(&s).unwrap_or_default(),
        Err(_) => Vec::new(),
    }
}

fn save_at(path: &Path, items: &[Workspace]) -> Result<(), String> {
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

fn unique_id(items: &[Workspace]) -> String {
    for _ in 0..16 {
        let u = uuid::Uuid::new_v4().simple().to_string();
        let short = u.get(..8).unwrap_or(&u).to_string();
        if !items.iter().any(|w| w.id == short) {
            return short;
        }
    }
    uuid::Uuid::new_v4().simple().to_string()
}

pub(crate) fn list_at(path: &Path) -> Vec<Workspace> {
    load_at(path)
}

pub fn list() -> Vec<Workspace> {
    list_at(&workspaces_path())
}

pub(crate) fn create_at(
    file: &Path,
    name: &str,
    workspace_path: &str,
) -> Result<Workspace, String> {
    let name = name.trim();
    if name.is_empty() {
        return Err("workspace name empty".to_string());
    }
    let workspace_path = workspace_path.trim();
    if workspace_path.is_empty() {
        return Err("workspace path empty".to_string());
    }
    if !Path::new(workspace_path).is_dir() {
        return Err(format!(
            "workspace path is not an existing directory: {workspace_path}"
        ));
    }
    let mut items = load_at(file);
    if items.iter().any(|w| w.name == name) {
        return Err(format!("workspace name '{name}' already exists"));
    }
    let ws = Workspace {
        id: unique_id(&items),
        name: name.to_string(),
        path: workspace_path.to_string(),
        archived: false,
        created_ms: now_ms(),
    };
    items.push(ws.clone());
    save_at(file, &items)?;
    Ok(ws)
}

pub fn create(name: &str, path: &str) -> Result<Workspace, String> {
    create_at(&workspaces_path(), name, path)
}

fn set_archived_at(file: &Path, id: &str, archived: bool) -> Result<Workspace, String> {
    let mut items = load_at(file);
    let out = {
        let Some(ws) = items.iter_mut().find(|w| w.id == id) else {
            return Err(format!("workspace not found: {id}"));
        };
        ws.archived = archived;
        ws.clone()
    };
    save_at(file, &items)?;
    Ok(out)
}

pub(crate) fn archive_at(path: &Path, id: &str) -> Result<Workspace, String> {
    set_archived_at(path, id, true)
}

pub fn archive(id: &str) -> Result<Workspace, String> {
    archive_at(&workspaces_path(), id)
}

pub(crate) fn unarchive_at(path: &Path, id: &str) -> Result<Workspace, String> {
    set_archived_at(path, id, false)
}

pub fn unarchive(id: &str) -> Result<Workspace, String> {
    unarchive_at(&workspaces_path(), id)
}

pub(crate) fn resolve_at(path: &Path, id_or_path: &str) -> Option<Workspace> {
    let q = id_or_path.trim();
    if q.is_empty() {
        return None;
    }
    load_at(path)
        .into_iter()
        .find(|w| w.id == q || w.name == q || w.path == q)
}

pub fn resolve(id_or_path: &str) -> Option<Workspace> {
    resolve_at(&workspaces_path(), id_or_path)
}

// ---------------- Tool bridge ----------------

pub const REASON_TOOLS: &[&str] = &["workspace_create"];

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

    vec![
        meta(
            "workspace_list",
            "List registered workspaces (id, name, path, archived flag).",
            p(&[]),
            &[],
        ),
        exec(
            "workspace_create",
            "Register a workspace: name must be unique, path must be an existing directory.",
            p(&[
                ("name", s("Unique workspace name")),
                ("path", s("Workspace directory path (must exist)")),
            ]),
            &["name", "path"],
        ),
    ]
}

fn render_workspace(ws: &Workspace) -> String {
    serde_json::to_string_pretty(ws).unwrap_or_else(|_| format!("{ws:?}"))
}

/// Returns `Some(text)` for workspace tools, `None` for anything else.
pub async fn execute(_runner: &Runner, call: &ToolCall) -> Option<String> {
    let args = &call.arguments;
    match call.name.as_str() {
        "workspace_list" => {
            let items = list();
            if items.is_empty() {
                Some("(no workspaces)".to_string())
            } else {
                Some(serde_json::to_string_pretty(&items).unwrap_or_else(|_| format!("{items:?}")))
            }
        }
        "workspace_create" => {
            let name = args.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
            Some(match create(name, path) {
                Ok(ws) => render_workspace(&ws),
                Err(e) => format!("ERROR: {e}"),
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_setup() -> (PathBuf, PathBuf, PathBuf) {
        let root = std::env::temp_dir().join(format!(
            "agent0-workspace-test-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        let ws_dir = root.join("proj");
        std::fs::create_dir_all(&ws_dir).unwrap();
        let store = root.join("workspaces.json");
        (root, store, ws_dir)
    }

    fn cleanup(root: &Path) {
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn create_list_archive_resolve_roundtrip() {
        let (root, store, ws_dir) = temp_setup();
        let ws_path = ws_dir.display().to_string();
        let ws = create_at(&store, "main", &ws_path).unwrap();
        assert_eq!(ws.id.len(), 8);
        assert_eq!(ws.name, "main");
        assert_eq!(ws.path, ws_path);
        assert!(!ws.archived);
        assert!(ws.created_ms > 0);
        assert!(store.exists());

        let items = list_at(&store);
        assert_eq!(items, vec![ws.clone()]);

        // Resolve by id, by name, and by path.
        assert_eq!(resolve_at(&store, &ws.id), Some(ws.clone()));
        assert_eq!(resolve_at(&store, "main"), Some(ws.clone()));
        assert_eq!(resolve_at(&store, &ws_path), Some(ws.clone()));
        assert_eq!(resolve_at(&store, "nope"), None);

        // Archive then unarchive by id.
        let archived = archive_at(&store, &ws.id).unwrap();
        assert!(archived.archived);
        assert!(list_at(&store)[0].archived);
        let restored = unarchive_at(&store, &ws.id).unwrap();
        assert!(!restored.archived);
        assert!(!list_at(&store)[0].archived);
        assert!(archive_at(&store, "missing-id").is_err());
        cleanup(&root);
    }

    #[test]
    fn duplicate_name_and_missing_path_err() {
        let (root, store, ws_dir) = temp_setup();
        let ws_path = ws_dir.display().to_string();
        create_at(&store, "main", &ws_path).unwrap();

        let dup = create_at(&store, "main", &ws_path).unwrap_err();
        assert!(dup.contains("already exists"), "err: {dup}");

        let missing = root.join("does-not-exist");
        let err = create_at(&store, "other", &missing.display().to_string()).unwrap_err();
        assert!(err.contains("not an existing directory"), "err: {err}");

        // A file (not a directory) is rejected too.
        let file_path = root.join("a-file.txt");
        std::fs::write(&file_path, "x").unwrap();
        assert!(create_at(&store, "filews", &file_path.display().to_string()).is_err());

        assert!(create_at(&store, "  ", &ws_path).is_err());
        assert_eq!(list_at(&store).len(), 1);
        cleanup(&root);
    }
}
