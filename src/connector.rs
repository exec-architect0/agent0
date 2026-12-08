//! Third-party account connector registry: accounts for external platforms
//! (feishu/lark, dingtalk, wecom, tencent-meeting, notion, linear, …)
//! persisted atomically in `state_dir()/connectors.json`.
//!
//! Each account is `{platform, account, kind: cli|mcp|webhook, target,
//! enabled}`; `target` is a CLI command, MCP server name, or webhook URL
//! depending on `kind`. [`detect_clis`] probes PATH for known platform
//! CLIs.
//!
//! Tool bridge contract (wired by main into `tools.rs`):
//! `tool_definitions()` / `execute(runner, call)` / `REASON_TOOLS`;
//! `connector_register` requires `reason`, `connector_list` is meta.

use crate::agent::Runner;
use crate::config::which;
use crate::provider::{ToolCall, ToolDef};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// Tools defined by this module that require a non-empty `reason`.
pub const REASON_TOOLS: &[&str] = &["connector_register"];

const VALID_KINDS: &[&str] = &["cli", "mcp", "webhook"];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConnectorAccount {
    pub platform: String,
    pub account: String,
    /// `"cli"` | `"mcp"` | `"webhook"`
    pub kind: String,
    /// CLI command, MCP server name, or webhook URL (by `kind`).
    pub target: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_true() -> bool {
    true
}

pub fn store_path() -> PathBuf {
    crate::config::state_dir().join("connectors.json")
}

pub(crate) fn load_at(path: &Path) -> Vec<ConnectorAccount> {
    match std::fs::read_to_string(path) {
        Ok(s) => serde_json::from_str(&s).unwrap_or_default(),
        Err(_) => Vec::new(),
    }
}

fn save_at(path: &Path, accounts: &[ConnectorAccount]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4().simple()));
    let body =
        serde_json::to_string_pretty(accounts).map_err(|e| format!("serialize connectors: {e}"))?;
    std::fs::write(&tmp, &body).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })
}

pub fn list_accounts() -> Vec<ConnectorAccount> {
    load_at(&store_path())
}

pub(crate) fn validate_kind(kind: &str) -> Result<String, String> {
    let kind = kind.trim().to_ascii_lowercase();
    if VALID_KINDS.contains(&kind.as_str()) {
        Ok(kind)
    } else {
        Err(format!(
            "invalid connector kind '{kind}' (expected one of: {})",
            VALID_KINDS.join(", ")
        ))
    }
}

pub(crate) fn register_at(
    path: &Path,
    platform: &str,
    account: &str,
    kind: &str,
    target: &str,
) -> Result<ConnectorAccount, String> {
    let platform = platform.trim();
    if platform.is_empty() {
        return Err("platform must not be empty".to_string());
    }
    let account = account.trim();
    if account.is_empty() {
        return Err("account must not be empty".to_string());
    }
    let kind = validate_kind(kind)?;
    let target = target.trim();
    if target.is_empty() {
        return Err("target must not be empty".to_string());
    }
    let mut accounts = load_at(path);
    if let Some(slot) = accounts
        .iter_mut()
        .find(|a| a.platform == platform && a.account == account)
    {
        // Upsert: update kind/target, preserve the enabled flag.
        slot.kind = kind;
        slot.target = target.to_string();
        let updated = slot.clone();
        save_at(path, &accounts)?;
        return Ok(updated);
    }
    let entry = ConnectorAccount {
        platform: platform.to_string(),
        account: account.to_string(),
        kind,
        target: target.to_string(),
        enabled: true,
    };
    accounts.push(entry.clone());
    save_at(path, &accounts)?;
    Ok(entry)
}

pub fn register_account(
    platform: &str,
    account: &str,
    kind: &str,
    target: &str,
) -> Result<ConnectorAccount, String> {
    register_at(&store_path(), platform, account, kind, target)
}

pub(crate) fn set_enabled_at(
    path: &Path,
    platform: &str,
    account: &str,
    enabled: bool,
) -> Result<ConnectorAccount, String> {
    let mut accounts = load_at(path);
    let Some(slot) = accounts
        .iter_mut()
        .find(|a| a.platform == platform && a.account == account)
    else {
        return Err(format!(
            "unknown connector account platform='{platform}' account='{account}'"
        ));
    };
    slot.enabled = enabled;
    let updated = slot.clone();
    save_at(path, &accounts)?;
    Ok(updated)
}

pub fn set_enabled(
    platform: &str,
    account: &str,
    enabled: bool,
) -> Result<ConnectorAccount, String> {
    set_enabled_at(&store_path(), platform, account, enabled)
}

pub(crate) fn remove_at(
    path: &Path,
    platform: &str,
    account: &str,
) -> Result<ConnectorAccount, String> {
    let mut accounts = load_at(path);
    let Some(pos) = accounts
        .iter()
        .position(|a| a.platform == platform && a.account == account)
    else {
        return Err(format!(
            "unknown connector account platform='{platform}' account='{account}'"
        ));
    };
    let removed = accounts.remove(pos);
    save_at(path, &accounts)?;
    Ok(removed)
}

pub fn remove_account(platform: &str, account: &str) -> Result<ConnectorAccount, String> {
    remove_at(&store_path(), platform, account)
}

/// Probe PATH for known platform CLIs. Returns `"platform: binary"` lines
/// for each candidate found. Platforms without a CLI (notion, linear —
/// MCP-only) contribute no lines.
pub fn detect_clis() -> Vec<String> {
    let candidates: &[(&str, &[&str])] = &[
        ("feishu/lark", &["lark-cli", "feishu"]),
        ("dingtalk", &["dingtalk"]),
        ("wecom", &["wecom"]),
        ("tencent-meeting", &["tencent-meeting"]),
        ("notion", &[]),
        ("linear", &[]),
    ];
    let mut out: Vec<String> = Vec::new();
    for (platform, binaries) in candidates {
        for bin in *binaries {
            if which(bin).is_some() {
                out.push(format!("{platform}: {bin}"));
            }
        }
    }
    out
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
            "connector_list",
            "List registered third-party connector accounts (platform, account, kind cli|mcp|webhook, target, enabled) plus platform CLIs detected on PATH.",
            p(&[]),
            &[],
        ),
        exec(
            "connector_register",
            "Register (or update) a third-party connector account: platform (e.g. feishu, dingtalk, wecom, tencent-meeting, notion, linear), account name, kind (cli|mcp|webhook), and target (command, MCP server name, or webhook URL).",
            p(&[
                ("platform", s("Platform name, e.g. feishu, dingtalk, wecom, tencent-meeting, notion, linear")),
                ("account", s("Account identifier within the platform")),
                ("kind", s("Connector kind: \"cli\" | \"mcp\" | \"webhook\"")),
                ("target", s("CLI command, MCP server name, or webhook URL (by kind)")),
            ]),
            &["platform", "account", "kind", "target"],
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
        "connector_list" => {
            let accounts = list_accounts();
            let mut lines: Vec<String> = Vec::new();
            if accounts.is_empty() {
                lines.push("(no connector accounts registered)".to_string());
            } else {
                for a in &accounts {
                    lines.push(format!(
                        "- {} {} ({}) {} [{}]",
                        a.platform,
                        a.account,
                        a.kind,
                        a.target,
                        if a.enabled { "enabled" } else { "disabled" }
                    ));
                }
            }
            let detected = detect_clis();
            if !detected.is_empty() {
                lines.push("detected CLIs:".to_string());
                for d in &detected {
                    lines.push(format!("- {d}"));
                }
            }
            Some(lines.join("\n"))
        }
        "connector_register" => {
            let platform = arg_str(&call.arguments, "platform");
            let account = arg_str(&call.arguments, "account");
            let kind = arg_str(&call.arguments, "kind");
            let target = arg_str(&call.arguments, "target");
            Some(
                match register_account(&platform, &account, &kind, &target) {
                    Ok(a) => format!(
                        "registered connector {} {} kind={} target={} enabled={}",
                        a.platform, a.account, a.kind, a.target, a.enabled
                    ),
                    Err(e) => format!("ERROR: connector_register: {e}"),
                },
            )
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "agent0-connector-{tag}-{}-{}.json",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ))
    }

    #[test]
    fn register_list_set_enabled_remove_roundtrip() {
        let path = temp_path("roundtrip");
        let a = register_at(&path, "notion", "main", "mcp", "notion-mcp").unwrap();
        assert!(a.enabled);
        assert_eq!(a.kind, "mcp");
        register_at(&path, "feishu", "ops", "cli", "lark-cli").unwrap();
        let listed = load_at(&path);
        assert_eq!(listed.len(), 2);
        assert!(listed
            .iter()
            .any(|x| x.platform == "feishu" && x.target == "lark-cli"));

        let disabled = set_enabled_at(&path, "notion", "main", false).unwrap();
        assert!(!disabled.enabled);
        assert!(
            !load_at(&path)
                .iter()
                .find(|x| x.platform == "notion")
                .unwrap()
                .enabled
        );

        // Re-register preserves enabled flag but updates target.
        let updated = register_at(&path, "notion", "main", "mcp", "notion-mcp-2").unwrap();
        assert!(!updated.enabled);
        assert_eq!(updated.target, "notion-mcp-2");

        let removed = remove_at(&path, "notion", "main").unwrap();
        assert_eq!(removed.account, "main");
        let listed = load_at(&path);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].platform, "feishu");
        assert!(set_enabled_at(&path, "notion", "main", true).is_err());
        assert!(remove_at(&path, "notion", "main").is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn register_validation() {
        let path = temp_path("validation");
        assert!(register_at(&path, "", "main", "mcp", "x").is_err());
        assert!(register_at(&path, "notion", "", "mcp", "x").is_err());
        assert!(register_at(&path, "notion", "main", "bogus", "x").is_err());
        assert!(register_at(&path, "notion", "main", "mcp", "").is_err());
        // Kind is case-insensitive and stored normalized.
        let a = register_at(&path, "linear", "main", "MCP", "linear-mcp").unwrap();
        assert_eq!(a.kind, "mcp");
        let b = register_at(
            &path,
            "dingtalk",
            "ops",
            "webhook",
            "https://example.com/hook",
        )
        .unwrap();
        assert_eq!(b.kind, "webhook");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn enabled_defaults_true_on_deserialize() {
        let v: Vec<ConnectorAccount> = serde_json::from_str(
            r#"[{"platform":"wecom","account":"a","kind":"cli","target":"wecom"}]"#,
        )
        .unwrap();
        assert!(v[0].enabled);
    }

    #[test]
    fn detect_clis_returns_lines_vec() {
        // Machine-dependent: assert only the shape, never specific binaries.
        let lines = detect_clis();
        assert!(lines.iter().all(|l| l.contains(": ")), "{lines:?}");
    }

    #[test]
    fn tool_definitions_and_reason_tools() {
        let defs = tool_definitions();
        let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(names, vec!["connector_list", "connector_register"]);
        assert_eq!(REASON_TOOLS, &["connector_register"]);
        let reg_def = defs
            .iter()
            .find(|d| d.name == "connector_register")
            .unwrap();
        let req: Vec<&str> = reg_def
            .parameters
            .get("required")
            .and_then(|r| r.as_array())
            .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
            .unwrap_or_default();
        assert!(req.contains(&"reason"), "{req:?}");
    }
}
