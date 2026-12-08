//! Computer-use provider registry + bridge: named desktop-control backends
//! persisted in `state_dir()/computer_providers.json`, each either an MCP
//! server (`kind: "mcp"`, dispatched through
//! `crate::tools::mcp_call_via_pool`) or a CLI command (`kind: "cli"`, run
//! via `sh -c` with a JSON `{action, args}` payload on stdin, stdout
//! returned).
//!
//! Tool bridge contract (wired by main into `tools.rs`):
//! `tool_definitions()` / `execute(runner, call)` / `REASON_TOOLS`;
//! `computer_call` requires `reason`, `computer_list_providers` is meta.
//!
//! Defaults: builtins are empty except an env default — when
//! `COMPUTER_MCP_SERVER` is set (non-empty), a synthetic `default-computer`
//! MCP entry targeting that server name is listed (unless a persisted entry
//! already uses that name).

use crate::agent::Runner;
use crate::config::truncate;
use crate::provider::{ToolCall, ToolDef};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::AsyncWriteExt;

/// Tools defined by this module that require a non-empty `reason`.
pub const REASON_TOOLS: &[&str] = &["computer_call"];

const CLI_TIMEOUT: Duration = Duration::from_secs(120);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderEntry {
    pub name: String,
    /// `"mcp"` | `"cli"`
    pub kind: String,
    /// MCP server name (for `mcp`) or shell command (for `cli`).
    pub target: String,
}

pub fn registry_path() -> PathBuf {
    crate::config::state_dir().join("computer_providers.json")
}

fn builtins() -> Vec<ProviderEntry> {
    match std::env::var("COMPUTER_MCP_SERVER") {
        Ok(v) if !v.trim().is_empty() => vec![ProviderEntry {
            name: "default-computer".to_string(),
            kind: "mcp".to_string(),
            target: v.trim().to_string(),
        }],
        _ => Vec::new(),
    }
}

pub(crate) fn load_at(path: &Path) -> Vec<ProviderEntry> {
    match std::fs::read_to_string(path) {
        Ok(s) => serde_json::from_str(&s).unwrap_or_default(),
        Err(_) => Vec::new(),
    }
}

fn save_at(path: &Path, entries: &[ProviderEntry]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4().simple()));
    let body =
        serde_json::to_string_pretty(entries).map_err(|e| format!("serialize providers: {e}"))?;
    std::fs::write(&tmp, &body).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })
}

/// Persisted entries from `path` plus env builtins (persisted wins on name).
pub(crate) fn list_at(path: &Path) -> Vec<ProviderEntry> {
    let mut out = load_at(path);
    for b in builtins() {
        if !out.iter().any(|e| e.name == b.name) {
            out.push(b);
        }
    }
    out
}

pub fn list_providers() -> Vec<ProviderEntry> {
    list_at(&registry_path())
}

pub(crate) fn register_at(
    path: &Path,
    name: &str,
    kind: &str,
    target: &str,
) -> Result<ProviderEntry, String> {
    let name = name.trim();
    if name.is_empty() {
        return Err("provider name must not be empty".to_string());
    }
    let kind = kind.trim().to_ascii_lowercase();
    if kind != "mcp" && kind != "cli" {
        return Err(format!(
            "invalid provider kind '{kind}' (expected \"mcp\" or \"cli\")"
        ));
    }
    let target = target.trim();
    if target.is_empty() {
        return Err("provider target must not be empty".to_string());
    }
    let entry = ProviderEntry {
        name: name.to_string(),
        kind,
        target: target.to_string(),
    };
    let mut entries = load_at(path);
    if let Some(slot) = entries.iter_mut().find(|e| e.name == entry.name) {
        *slot = entry.clone();
    } else {
        entries.push(entry.clone());
    }
    save_at(path, &entries)?;
    Ok(entry)
}

pub fn register(name: &str, kind: &str, target: &str) -> Result<ProviderEntry, String> {
    register_at(&registry_path(), name, kind, target)
}

async fn run_cli(target: &str, action: &str, args: Value) -> Result<String, String> {
    let payload = json!({"action": action, "args": args}).to_string();
    let mut child = tokio::process::Command::new("sh")
        .arg("-c")
        .arg(target)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| format!("spawn cli provider '{target}': {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(payload.as_bytes())
            .await
            .map_err(|e| format!("write to cli provider '{target}': {e}"))?;
        stdin
            .shutdown()
            .await
            .map_err(|e| format!("close stdin of cli provider '{target}': {e}"))?;
    }
    let out = tokio::time::timeout(CLI_TIMEOUT, child.wait_with_output())
        .await
        .map_err(|_| format!("cli provider '{target}' timed out after 120s"))?
        .map_err(|e| format!("cli provider '{target}': {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        let mut combined = stdout;
        if !stderr.is_empty() {
            combined.push_str(&stderr);
        }
        return Err(format!(
            "cli provider '{target}' failed (exit {}): {}",
            out.status.code().unwrap_or(-1),
            truncate(&combined, 2000)
        ));
    }
    Ok(stdout)
}

pub(crate) async fn call_provider_in(
    entries: &[ProviderEntry],
    name: &str,
    action: &str,
    args: Value,
) -> Result<String, String> {
    if action.trim().is_empty() {
        return Err("computer action must not be empty".to_string());
    }
    let Some(entry) = entries.iter().find(|e| e.name == name) else {
        let available: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
        return Err(format!(
            "unknown computer provider '{name}' (available: {})",
            if available.is_empty() {
                "(none registered)".to_string()
            } else {
                available.join(", ")
            }
        ));
    };
    match entry.kind.as_str() {
        "mcp" => crate::tools::mcp_call_via_pool(&entry.target, action, args)
            .await
            .map_err(|e| e.to_string()),
        "cli" => run_cli(&entry.target, action, args).await,
        other => Err(format!(
            "computer provider '{}' has invalid kind '{other}' (expected \"mcp\" or \"cli\")",
            entry.name
        )),
    }
}

pub async fn call_provider(name: &str, action: &str, args: Value) -> Result<String, String> {
    let entries = list_providers();
    call_provider_in(&entries, name, action, args).await
}

pub fn tool_definitions() -> Vec<ToolDef> {
    let reason_prop = || json!({"type":"string","description":"REQUIRED non-empty: brief decision rationale for this call, or \"nan\"/\"none\" to explicitly acknowledge a trivial/routine action. Empty/missing reason is rejected."});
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
            "computer_list_providers",
            "List registered computer-use providers (name, kind mcp|cli, target), including the env default-computer entry when COMPUTER_MCP_SERVER is set.",
            p(&[]),
            &[],
        ),
        exec(
            "computer_call",
            "Invoke an action on a registered computer-use provider. `mcp` providers dispatch via the MCP pool (action = MCP tool name); `cli` providers run their command via sh -c with JSON {action,args} on stdin and stdout returned.",
            p(&[
                ("provider", s("Registered computer provider name")),
                ("action", s("Action / MCP tool name to invoke")),
                (
                    "args",
                    json!({"type":"object","description":"Optional action arguments (default {})"}),
                ),
            ]),
            &["provider", "action"],
        ),
    ]
}

fn arg_str(args: &Value, k: &str) -> String {
    args.get(k)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

/// Tool bridge execution. Returns `None` for tools not owned by this module.
pub async fn execute(_runner: &Runner, call: &ToolCall) -> Option<String> {
    match call.name.as_str() {
        "computer_list_providers" => {
            let entries = list_providers();
            if entries.is_empty() {
                Some("(no computer providers registered)".to_string())
            } else {
                let lines: Vec<String> = entries
                    .iter()
                    .map(|e| format!("- {} ({}) {}", e.name, e.kind, e.target))
                    .collect();
                Some(lines.join("\n"))
            }
        }
        "computer_call" => {
            let provider = arg_str(&call.arguments, "provider");
            let action = arg_str(&call.arguments, "action");
            if provider.trim().is_empty() {
                return Some("ERROR: computer_call requires a non-empty `provider`".to_string());
            }
            if action.trim().is_empty() {
                return Some("ERROR: computer_call requires a non-empty `action`".to_string());
            }
            let args = call
                .arguments
                .get("args")
                .cloned()
                .unwrap_or_else(|| json!({}));
            Some(match call_provider(&provider, &action, args).await {
                Ok(text) => text,
                Err(e) => format!("ERROR: computer_call: {e}"),
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "agent0-computer-{tag}-{}-{}.json",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ))
    }

    #[test]
    fn registry_roundtrip_and_upsert() {
        let path = temp_path("roundtrip");
        let e = register_at(&path, "desktop", "mcp", "computer-use").unwrap();
        assert_eq!(e.name, "desktop");
        assert_eq!(e.kind, "mcp");
        assert_eq!(e.target, "computer-use");
        let listed = list_at(&path);
        assert!(listed
            .iter()
            .any(|x| x.name == "desktop" && x.target == "computer-use"));
        // Upsert replaces target, does not duplicate.
        register_at(&path, "desktop", "cli", "computer-cli").unwrap();
        let listed = list_at(&path);
        let hits: Vec<&ProviderEntry> = listed.iter().filter(|x| x.name == "desktop").collect();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].kind, "cli");
        assert_eq!(hits[0].target, "computer-cli");
        // Persisted file is valid JSON array.
        let raw = std::fs::read_to_string(&path).unwrap();
        let v: Value = serde_json::from_str(&raw).unwrap();
        assert!(v.is_array());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn register_validation() {
        let path = temp_path("validation");
        assert!(register_at(&path, "", "mcp", "srv").is_err());
        assert!(register_at(&path, "  ", "mcp", "srv").is_err());
        assert!(register_at(&path, "x", "bogus", "srv").is_err());
        assert!(register_at(&path, "x", "mcp", "").is_err());
        assert!(register_at(&path, "x", "CLI", "desktop-cli").is_ok());
        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn call_unknown_provider_err() {
        let r = call_provider_in(&[], "nope", "screenshot", json!({"window": "main"})).await;
        let err = r.unwrap_err();
        assert!(err.contains("unknown computer provider"), "{err}");
        assert!(err.contains("nope"), "{err}");
    }

    #[test]
    fn tool_definitions_and_reason_tools() {
        let defs = tool_definitions();
        let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(names, vec!["computer_list_providers", "computer_call"]);
        assert_eq!(REASON_TOOLS, &["computer_call"]);
        let call_def = defs.iter().find(|d| d.name == "computer_call").unwrap();
        let req: Vec<&str> = call_def
            .parameters
            .get("required")
            .and_then(|r| r.as_array())
            .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
            .unwrap_or_default();
        assert!(req.contains(&"reason"), "{req:?}");
        assert!(req.contains(&"provider") && req.contains(&"action"));
    }
}
