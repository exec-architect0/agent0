//! IM connectors: Telegram bot + generic incoming-webhook delivery, with a
//! local append-only history store at `state_dir()/im_history.jsonl`
//! (one JSON record per line: `{ts_ms, platform, chat_id, text, dir}`).
//!
//! Sending:
//! - Telegram: `POST https://api.telegram.org/bot<TELEGRAM_BOT_TOKEN>/sendMessage`
//!   with `{chat_id, text}`; the response `ok` field must be `true`.
//! - Generic webhook: `POST` JSON `{chat_id, text}` to any URL (any 2xx is
//!   success); Lark/Feishu hosts get `{msg_type: "text", content: {text}}`.
//!
//! Every successful tool send is recorded (`dir: "out"`) in the history
//! store before the result is reported. Tool bridge contract (wired by main
//! into `tools.rs`): `tool_definitions()` / `execute(runner, call)` /
//! `REASON_TOOLS`; `im_send` requires `reason`, `im_history` is meta.

use crate::agent::Runner;
use crate::config::truncate;
use crate::provider::{ToolCall, ToolDef};
use serde::Serialize;
use serde_json::{json, Value};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Tools defined by this module that require a non-empty `reason`.
pub const REASON_TOOLS: &[&str] = &["im_send"];

const HTTP_TIMEOUT: Duration = Duration::from_secs(30);
const DEFAULT_HISTORY_LIMIT: usize = 20;

pub fn history_path() -> PathBuf {
    crate::config::state_dir().join("im_history.jsonl")
}

#[derive(Debug, Serialize)]
struct HistoryRecord {
    ts_ms: i64,
    platform: String,
    chat_id: String,
    text: String,
    dir: String,
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

pub(crate) fn record_at(
    path: &Path,
    platform: &str,
    chat_id: &str,
    text: &str,
) -> Result<(), String> {
    let platform = platform.trim();
    if platform.is_empty() {
        return Err("platform must not be empty".to_string());
    }
    let chat_id = chat_id.trim();
    if chat_id.is_empty() {
        return Err("chat_id must not be empty".to_string());
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let rec = HistoryRecord {
        ts_ms: now_ms(),
        platform: platform.to_string(),
        chat_id: chat_id.to_string(),
        text: text.to_string(),
        dir: "out".to_string(),
    };
    let mut line = serde_json::to_string(&rec).map_err(|e| format!("serialize history: {e}"))?;
    line.push('\n');
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("open {}: {e}", path.display()))?;
    f.write_all(line.as_bytes())
        .map_err(|e| format!("append {}: {e}", path.display()))
}

pub fn record(platform: &str, chat_id: &str, text: &str) -> Result<(), String> {
    record_at(&history_path(), platform, chat_id, text)
}

/// Read matching history texts (oldest first, last `limit` entries).
/// `limit == 0` means no limit. Missing/corrupt lines are skipped.
pub(crate) fn history_at(path: &Path, platform: &str, chat_id: &str, limit: usize) -> Vec<String> {
    let content = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(_) => return Vec::new(),
    };
    let mut out: Vec<String> = Vec::new();
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        if v.get("platform").and_then(|x| x.as_str()) != Some(platform)
            || v.get("chat_id").and_then(|x| x.as_str()) != Some(chat_id)
        {
            continue;
        }
        if let Some(text) = v.get("text").and_then(|x| x.as_str()) {
            out.push(text.to_string());
        }
    }
    if limit > 0 && out.len() > limit {
        out.drain(..out.len() - limit);
    }
    out
}

pub fn history(platform: &str, chat_id: &str, limit: usize) -> Vec<String> {
    history_at(&history_path(), platform, chat_id, limit)
}

pub(crate) fn telegram_url(token: &str) -> String {
    format!("https://api.telegram.org/bot{token}/sendMessage")
}

pub(crate) async fn send_telegram_with(
    token: Option<&str>,
    chat_id: &str,
    text: &str,
) -> Result<String, String> {
    let token = match token.map(str::trim).filter(|t| !t.is_empty()) {
        Some(t) => t,
        None => return Err("TELEGRAM_BOT_TOKEN not set".to_string()),
    };
    if chat_id.trim().is_empty() {
        return Err("chat_id must not be empty".to_string());
    }
    let client = reqwest::Client::builder()
        .timeout(HTTP_TIMEOUT)
        .build()
        .map_err(|e| format!("telegram client: {e}"))?;
    let url = telegram_url(token);
    let resp = client
        .post(&url)
        .json(&json!({"chat_id": chat_id, "text": text}))
        .send()
        .await
        .map_err(|e| format!("telegram sendMessage request failed: {e}"))?;
    let status = resp.status();
    let body_text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(format!(
            "telegram sendMessage failed HTTP {status}: {}",
            truncate(body_text.trim(), 500)
        ));
    }
    let v: Value = serde_json::from_str(&body_text).map_err(|e| {
        format!(
            "telegram sendMessage: parse JSON response: {e}: {}",
            truncate(body_text.trim(), 500)
        )
    })?;
    if v.get("ok").and_then(|x| x.as_bool()) != Some(true) {
        let desc = v
            .get("description")
            .and_then(|x| x.as_str())
            .unwrap_or("ok=false");
        return Err(format!("telegram sendMessage rejected: {desc}"));
    }
    Ok(truncate(body_text.trim(), 500))
}

pub async fn send_telegram(chat_id: &str, text: &str) -> Result<String, String> {
    let token = std::env::var("TELEGRAM_BOT_TOKEN").ok();
    send_telegram_with(token.as_deref(), chat_id, text).await
}

/// Pure payload builder: Lark/Feishu hosts get the Lark incoming-webhook
/// shape, everything else the generic `{chat_id, text}` shape.
pub(crate) fn webhook_body(url: &str, chat_id: &str, text: &str) -> Value {
    let lower = url.to_ascii_lowercase();
    if lower.contains("lark") || lower.contains("feishu") {
        json!({"msg_type": "text", "content": {"text": text}})
    } else {
        json!({"chat_id": chat_id, "text": text})
    }
}

pub async fn send_webhook(url: &str, chat_id: &str, text: &str) -> Result<String, String> {
    let url = url.trim();
    if url.is_empty() {
        return Err("webhook url must not be empty".to_string());
    }
    if chat_id.trim().is_empty() {
        return Err("chat_id must not be empty".to_string());
    }
    let client = reqwest::Client::builder()
        .timeout(HTTP_TIMEOUT)
        .build()
        .map_err(|e| format!("webhook client: {e}"))?;
    let resp = client
        .post(url)
        .json(&webhook_body(url, chat_id, text))
        .send()
        .await
        .map_err(|e| format!("webhook POST failed: {e}"))?;
    let status = resp.status();
    let body_text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        // Never echo the URL itself: incoming-webhook URLs carry a secret key.
        return Err(format!(
            "webhook POST failed HTTP {status}: {}",
            truncate(body_text.trim(), 500)
        ));
    }
    Ok(truncate(body_text.trim(), 500))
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
    let i = |d: &str| json!({"type":"integer","description":d});

    vec![
        exec(
            "im_send",
            "Send an IM message. platform=\"telegram\" uses TELEGRAM_BOT_TOKEN env; platform=\"webhook\" POSTs JSON to webhook_url (required; Lark/Feishu URLs get the Lark text shape). Successful sends are recorded in the local IM history.",
            p(&[
                ("platform", s("Platform: \"telegram\" or \"webhook\"")),
                ("chat_id", s("Target chat/channel id")),
                ("text", s("Message text")),
                ("webhook_url", s("Webhook URL (required when platform=\"webhook\")")),
            ]),
            &["platform", "chat_id", "text"],
        ),
        meta(
            "im_history",
            "Read recorded outgoing IM history for a (platform, chat_id) pair from the local store (last `limit` messages, default 20; 0 = all).",
            p(&[
                ("platform", s("Platform recorded at send time")),
                ("chat_id", s("Chat id recorded at send time")),
                ("limit", i("Optional max entries from the tail (default 20; 0 = all)")),
            ]),
            &["platform", "chat_id"],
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

/// Tool bridge execution. Returns `None` for tools not owned by this module.
pub async fn execute(_runner: &Runner, call: &ToolCall) -> Option<String> {
    match call.name.as_str() {
        "im_send" => {
            let platform = arg_str(&call.arguments, "platform")
                .trim()
                .to_ascii_lowercase();
            let chat_id = arg_str(&call.arguments, "chat_id");
            let text = arg_str(&call.arguments, "text");
            if platform.is_empty() {
                return Some("ERROR: im_send requires a non-empty `platform`".to_string());
            }
            if chat_id.trim().is_empty() {
                return Some("ERROR: im_send requires a non-empty `chat_id`".to_string());
            }
            let sent: Result<String, String> = match platform.as_str() {
                "telegram" => send_telegram(&chat_id, &text).await,
                "webhook" => {
                    let webhook_url = arg_str(&call.arguments, "webhook_url");
                    if webhook_url.trim().is_empty() {
                        return Some(
                            "ERROR: im_send with platform=\"webhook\" requires `webhook_url`"
                                .to_string(),
                        );
                    }
                    send_webhook(&webhook_url, &chat_id, &text).await
                }
                other => {
                    return Some(format!(
                        "ERROR: im_send: unknown platform '{other}' (expected \"telegram\" or \"webhook\")"
                    ));
                }
            };
            Some(match sent {
                Ok(resp) => match record(&platform, &chat_id, &text) {
                    Ok(()) => {
                        if resp.is_empty() {
                            format!("sent via {platform} to {chat_id}")
                        } else {
                            format!("sent via {platform} to {chat_id}: {resp}")
                        }
                    }
                    Err(e) => {
                        format!("sent via {platform} to {chat_id} but history record failed: {e}")
                    }
                },
                Err(e) => format!("ERROR: im_send: {e}"),
            })
        }
        "im_history" => {
            let platform = arg_str(&call.arguments, "platform");
            let chat_id = arg_str(&call.arguments, "chat_id");
            if platform.trim().is_empty() || chat_id.trim().is_empty() {
                return Some(
                    "ERROR: im_history requires non-empty `platform` and `chat_id`".to_string(),
                );
            }
            let limit = arg_usize(&call.arguments, "limit", DEFAULT_HISTORY_LIMIT);
            let entries = history(&platform, &chat_id, limit);
            if entries.is_empty() {
                Some("(no history)".to_string())
            } else {
                let lines: Vec<String> = entries.iter().map(|t| format!("- {t}")).collect();
                Some(lines.join("\n"))
            }
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "agent0-im-{tag}-{}-{}.jsonl",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ))
    }

    #[test]
    fn record_and_history_roundtrip() {
        let path = temp_path("roundtrip");
        record_at(&path, "telegram", "42", "hello").unwrap();
        record_at(&path, "telegram", "42", "world").unwrap();
        record_at(&path, "telegram", "99", "other chat").unwrap();
        record_at(&path, "webhook", "42", "other platform").unwrap();
        let all = history_at(&path, "telegram", "42", 0);
        assert_eq!(all, vec!["hello".to_string(), "world".to_string()]);
        let last = history_at(&path, "telegram", "42", 1);
        assert_eq!(last, vec!["world".to_string()]);
        assert!(history_at(&path, "telegram", "nope", 10).is_empty());
        // Record shape on disk.
        let raw = std::fs::read_to_string(&path).unwrap();
        let first: Value = serde_json::from_str(raw.lines().next().unwrap()).unwrap();
        assert_eq!(first["dir"], "out");
        assert_eq!(first["platform"], "telegram");
        assert!(first["ts_ms"].as_i64().is_some());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn record_validation() {
        let path = temp_path("validation");
        assert!(record_at(&path, "", "42", "hi").is_err());
        assert!(record_at(&path, "telegram", "", "hi").is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn telegram_url_builder() {
        assert_eq!(
            telegram_url("123:ABC"),
            "https://api.telegram.org/bot123:ABC/sendMessage"
        );
    }

    #[tokio::test]
    async fn send_telegram_missing_token_err() {
        let err = send_telegram_with(None, "42", "hi").await.unwrap_err();
        assert!(err.contains("TELEGRAM_BOT_TOKEN"), "{err}");
        let err = send_telegram_with(Some(""), "42", "hi").await.unwrap_err();
        assert!(err.contains("TELEGRAM_BOT_TOKEN"), "{err}");
    }

    #[test]
    fn webhook_body_shapes() {
        let lark = webhook_body(
            "https://open.feishu.cn/open-apis/bot/v2/hook/xxx",
            "42",
            "hello",
        );
        assert_eq!(lark["msg_type"], "text");
        assert_eq!(lark["content"]["text"], "hello");
        let generic = webhook_body("https://example.com/hook", "42", "hello");
        assert_eq!(generic["chat_id"], "42");
        assert_eq!(generic["text"], "hello");
    }

    #[test]
    fn tool_definitions_and_reason_tools() {
        let defs = tool_definitions();
        let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(names, vec!["im_send", "im_history"]);
        assert_eq!(REASON_TOOLS, &["im_send"]);
    }
}
