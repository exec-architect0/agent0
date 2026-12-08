//! Forge integration (GitHub via `gh`, GitLab probe via `glab`): shells out
//! to the `gh` CLI for pull-request list/view, formatting the JSON emitted
//! by `gh pr list/view --json ...` into compact text lines. Pure formatters
//! ([`format_pr_list`], [`format_pr_view`]) are unit-tested with fixtures;
//! process paths degrade to a structured `Err` when `gh` is absent.
//!
//! Tool bridge contract (wired by main into `tools.rs`):
//! `tool_definitions()` / `execute(runner, call)` / `REASON_TOOLS`;
//! `forge_list` and `forge_view` require `reason`.

use crate::agent::Runner;
use crate::config::{truncate, which};
use crate::provider::{ToolCall, ToolDef};
use serde_json::{json, Value};
use std::time::Duration;

/// Tools defined by this module that require a non-empty `reason`.
pub const REASON_TOOLS: &[&str] = &["forge_list", "forge_view"];

const GH_TIMEOUT: Duration = Duration::from_secs(120);
const DEFAULT_LIMIT: usize = 20;

/// True when the GitHub CLI (`gh`) is on PATH.
pub fn gh_available() -> bool {
    which("gh").is_some()
}

/// True when the GitLab CLI (`glab`) is on PATH.
pub fn glab_available() -> bool {
    which("glab").is_some()
}

async fn run_gh(args: &[String]) -> Result<String, String> {
    let out = tokio::time::timeout(
        GH_TIMEOUT,
        tokio::process::Command::new("gh")
            .args(args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .output(),
    )
    .await
    .map_err(|_| "gh command timed out after 120s".to_string())?
    .map_err(|e| format!("gh CLI not found or failed to spawn: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        let mut combined = stderr;
        if !stdout.trim().is_empty() {
            if !combined.is_empty() {
                combined.push('\n');
            }
            combined.push_str(&stdout);
        }
        return Err(format!(
            "gh failed (exit {}): {}",
            out.status.code().unwrap_or(-1),
            truncate(combined.trim(), 2000)
        ));
    }
    Ok(stdout)
}

fn field_str(v: &Value, key: &str) -> String {
    match v.get(key) {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Number(n)) => n.to_string(),
        _ => String::new(),
    }
}

/// Format a `gh pr list --json number,title,state,url` array as
/// `- #n title [state] url` lines.
pub fn format_pr_list(v: &Value) -> String {
    let Some(arr) = v.as_array() else {
        return "(no pull requests)".to_string();
    };
    if arr.is_empty() {
        return "(no pull requests)".to_string();
    }
    let mut lines = Vec::with_capacity(arr.len());
    for pr in arr {
        let number = field_str(pr, "number");
        let title = field_str(pr, "title");
        let state = field_str(pr, "state");
        let url = field_str(pr, "url");
        let mut line = format!("- #{number} {title}");
        if !state.is_empty() {
            line.push_str(&format!(" [{state}]"));
        }
        if !url.is_empty() {
            line.push_str(&format!(" {url}"));
        }
        lines.push(line.trim_end().to_string());
    }
    lines.join("\n")
}

/// Format a `gh pr view --json number,title,body,state,url,headRefName,
/// baseRefName` object as header lines followed by the body.
pub fn format_pr_view(v: &Value) -> String {
    let number = field_str(v, "number");
    let title = field_str(v, "title");
    let state = field_str(v, "state");
    let url = field_str(v, "url");
    let head = field_str(v, "headRefName");
    let base = field_str(v, "baseRefName");
    let body = field_str(v, "body");

    let mut lines: Vec<String> = Vec::new();
    let mut header = String::new();
    if !number.is_empty() {
        header.push('#');
        header.push_str(&number);
        if !title.is_empty() {
            header.push(' ');
            header.push_str(&title);
        }
    } else if !title.is_empty() {
        header.push_str(&title);
    }
    if !state.is_empty() {
        header.push_str(&format!(" [{state}]"));
    }
    if !header.trim().is_empty() {
        lines.push(header.trim_end().to_string());
    }
    if !url.is_empty() {
        lines.push(format!("url: {url}"));
    }
    let mut refs: Vec<String> = Vec::new();
    if !head.is_empty() {
        refs.push(format!("head: {head}"));
    }
    if !base.is_empty() {
        refs.push(format!("base: {base}"));
    }
    if !refs.is_empty() {
        lines.push(refs.join(" "));
    }
    if !body.trim().is_empty() {
        lines.push(String::new());
        lines.push(body);
    }
    if lines.is_empty() {
        "(no pull request data)".to_string()
    } else {
        lines.join("\n")
    }
}

/// List pull requests via `gh pr list --json number,title,state,url`.
/// `repo` is an optional `owner/repo` (or URL host/path understood by gh).
pub async fn pr_list(repo: Option<&str>, limit: usize) -> Result<String, String> {
    if !gh_available() {
        return Err(
            "gh CLI not found on PATH (install GitHub CLI `gh` to use forge_list)".to_string(),
        );
    }
    let limit = if limit == 0 { DEFAULT_LIMIT } else { limit };
    let mut args: Vec<String> = vec![
        "pr".to_string(),
        "list".to_string(),
        "--json".to_string(),
        "number,title,state,url".to_string(),
        "-L".to_string(),
        limit.to_string(),
    ];
    if let Some(repo) = repo.map(str::trim).filter(|r| !r.is_empty()) {
        args.push("--repo".to_string());
        args.push(repo.to_string());
    }
    let stdout = run_gh(&args)
        .await
        .map_err(|e| format!("gh pr list: {e}"))?;
    let v: Value = serde_json::from_str(stdout.trim())
        .map_err(|e| format!("gh pr list: parse JSON output: {e}"))?;
    Ok(format_pr_list(&v))
}

/// View one pull request via `gh pr view <number> --json ...`.
pub async fn pr_view(number: &str, repo: Option<&str>) -> Result<String, String> {
    if !gh_available() {
        return Err(
            "gh CLI not found on PATH (install GitHub CLI `gh` to use forge_view)".to_string(),
        );
    }
    let number = number.trim();
    if number.is_empty() {
        return Err("pull request number must not be empty".to_string());
    }
    let mut args: Vec<String> = vec![
        "pr".to_string(),
        "view".to_string(),
        number.to_string(),
        "--json".to_string(),
        "number,title,body,state,url,headRefName,baseRefName".to_string(),
    ];
    if let Some(repo) = repo.map(str::trim).filter(|r| !r.is_empty()) {
        args.push("--repo".to_string());
        args.push(repo.to_string());
    }
    let stdout = run_gh(&args)
        .await
        .map_err(|e| format!("gh pr view {number}: {e}"))?;
    let v: Value = serde_json::from_str(stdout.trim())
        .map_err(|e| format!("gh pr view {number}: parse JSON output: {e}"))?;
    Ok(format_pr_view(&v))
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
            "forge_list",
            "List pull requests via the GitHub CLI (`gh pr list --json number,title,state,url`). Optional repo (owner/repo) and limit (default 20).",
            p(&[
                ("repo", s("Optional repository (owner/repo)")),
                ("limit", i("Optional max results (default 20)")),
            ]),
            &[],
        ),
        exec(
            "forge_view",
            "View one pull request via the GitHub CLI (`gh pr view`), formatted as `#n title [state]` + url/refs + body. Optional repo (owner/repo).",
            p(&[
                ("number", s("Pull request number")),
                ("repo", s("Optional repository (owner/repo)")),
            ]),
            &["number"],
        ),
    ]
}

fn arg_str(args: &Value, k: &str) -> String {
    args.get(k)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

fn arg_usize(args: &Value, k: &str, default: usize) -> usize {
    if let Some(n) = args.get(k).and_then(|v| v.as_u64()) {
        return n as usize;
    }
    if let Some(f) = args.get(k).and_then(|v| v.as_f64()) {
        if f.is_finite() && f >= 0.0 {
            return f as usize;
        }
    }
    default
}

fn arg_number_str(args: &Value, k: &str) -> String {
    match args.get(k) {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Number(n)) => n.to_string(),
        _ => String::new(),
    }
}

fn opt_repo(args: &Value) -> Option<String> {
    let repo = arg_str(args, "repo");
    let repo = repo.trim();
    if repo.is_empty() {
        None
    } else {
        Some(repo.to_string())
    }
}

/// Tool bridge execution. Returns `None` for tools not owned by this module.
pub async fn execute(_runner: &Runner, call: &ToolCall) -> Option<String> {
    match call.name.as_str() {
        "forge_list" => {
            let repo = opt_repo(&call.arguments);
            let limit = arg_usize(&call.arguments, "limit", DEFAULT_LIMIT);
            Some(match pr_list(repo.as_deref(), limit).await {
                Ok(text) => text,
                Err(e) => format!("ERROR: forge_list: {e}"),
            })
        }
        "forge_view" => {
            let number = arg_number_str(&call.arguments, "number");
            if number.trim().is_empty() {
                return Some("ERROR: forge_view requires a non-empty `number`".to_string());
            }
            let repo = opt_repo(&call.arguments);
            Some(match pr_view(&number, repo.as_deref()).await {
                Ok(text) => text,
                Err(e) => format!("ERROR: forge_view: {e}"),
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_pr_list_fixture() {
        let v = json!([
            {"number": 12, "title": "Fix crash on empty config", "state": "OPEN", "url": "https://github.com/o/r/pull/12"},
            {"number": 9, "title": "Bump deps", "state": "MERGED", "url": "https://github.com/o/r/pull/9"}
        ]);
        let out = format_pr_list(&v);
        assert_eq!(
            out,
            "- #12 Fix crash on empty config [OPEN] https://github.com/o/r/pull/12\n- #9 Bump deps [MERGED] https://github.com/o/r/pull/9"
        );
        assert_eq!(format_pr_list(&json!([])), "(no pull requests)");
        assert_eq!(format_pr_list(&json!(null)), "(no pull requests)");
    }

    #[test]
    fn format_pr_view_fixture() {
        let v = json!({
            "number": 12,
            "title": "Fix crash on empty config",
            "body": "Handle the empty-file case.\n\nRegression test included.",
            "state": "OPEN",
            "url": "https://github.com/o/r/pull/12",
            "headRefName": "fix/empty-config",
            "baseRefName": "main"
        });
        let out = format_pr_view(&v);
        assert!(
            out.starts_with("#12 Fix crash on empty config [OPEN]"),
            "{out}"
        );
        assert!(out.contains("url: https://github.com/o/r/pull/12"), "{out}");
        assert!(out.contains("head: fix/empty-config"), "{out}");
        assert!(out.contains("base: main"), "{out}");
        assert!(out.contains("Handle the empty-file case."), "{out}");
    }

    #[tokio::test]
    async fn pr_list_missing_gh_err() {
        if gh_available() {
            return; // gh present: no network-free assertion available.
        }
        let err = pr_list(None, 5).await.unwrap_err();
        assert!(err.contains("gh"), "{err}");
    }

    #[tokio::test]
    async fn pr_view_missing_gh_err() {
        if gh_available() {
            return;
        }
        let err = pr_view("12", None).await.unwrap_err();
        assert!(err.contains("gh"), "{err}");
    }

    #[test]
    fn tool_definitions_and_reason_tools() {
        let defs = tool_definitions();
        let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(names, vec!["forge_list", "forge_view"]);
        assert_eq!(REASON_TOOLS, &["forge_list", "forge_view"]);
        for def in &defs {
            let req: Vec<&str> = def
                .parameters
                .get("required")
                .and_then(|r| r.as_array())
                .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
                .unwrap_or_default();
            assert!(
                req.contains(&"reason"),
                "{} missing reason: {req:?}",
                def.name
            );
        }
    }

    #[test]
    fn availability_probe_does_not_panic() {
        // Pure PATH probe; result depends on the test machine.
        let _ = gh_available();
        let _ = glab_available();
    }
}
