//! Product / OpenTelemetry-style telemetry, OFF by default.
//!
//! Enabled only when `AGENT0_TELEMETRY=1`. When enabled, [`Telemetry::record`]
//! appends one JSON line per event to `$AGENT0_HOME/state/telemetry.jsonl`
//! and, if `AGENT0_OTLP_ENDPOINT` is set, best-effort POSTs the same record
//! there from a detached thread (failures are ignored — telemetry must never
//! break the caller). The anonymous id is read (never created here) from
//! `state/identity.txt`; the identity module owns its lifecycle.
//!
//! Callers handling untrusted or secret-adjacent text should pass it through
//! [`record_blocked_redacted`] before recording blocked/redacted events.

use serde_json::{json, Value};
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Telemetry sink configuration. `path` is the local JSONL file events are
/// appended to when enabled.
#[derive(Debug, Clone)]
pub struct Telemetry {
    pub enabled: bool,
    pub otlp_endpoint: Option<String>,
    pub anon_id: String,
    pub path: PathBuf,
}

impl Telemetry {
    /// Build from the environment: enabled iff `AGENT0_TELEMETRY=1`;
    /// endpoint from `AGENT0_OTLP_ENDPOINT`; anon id from
    /// `state_dir()/identity.txt` when present, else `"anon-unknown"`.
    /// The JSONL path is `state_dir()/telemetry.jsonl`.
    pub fn from_env() -> Self {
        let enabled = std::env::var("AGENT0_TELEMETRY").ok().as_deref() == Some("1");
        let otlp_endpoint = std::env::var("AGENT0_OTLP_ENDPOINT")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let state = crate::config::state_dir();
        let anon_id = std::fs::read_to_string(state.join("identity.txt"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "anon-unknown".to_string());
        let mut telemetry = Self::with_path(enabled, state.join("telemetry.jsonl"), anon_id);
        telemetry.otlp_endpoint = otlp_endpoint;
        telemetry
    }

    /// Explicit constructor (used by [`Telemetry::from_env`] and tests):
    /// no OTLP endpoint, events appended to `path` when `enabled`.
    pub fn with_path(enabled: bool, path: PathBuf, anon: String) -> Self {
        Self {
            enabled,
            otlp_endpoint: None,
            anon_id: anon,
            path,
        }
    }

    /// Record one event. No-op when disabled. Best-effort otherwise: appends
    /// `{ts_ms, event, anon_id, payload}` as a JSON line to `self.path`
    /// (creating parent dirs) and, when an OTLP endpoint is configured,
    /// spawns a thread that POSTs the record there. All errors are swallowed.
    pub fn record(&self, event: &str, payload: Value) {
        if !self.enabled {
            return;
        }
        let record = json!({
            "ts_ms": now_ms(),
            "event": event,
            "anon_id": self.anon_id,
            "payload": payload,
        });
        let Ok(line) = serde_json::to_string(&record) else {
            return;
        };
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
        {
            let _ = writeln!(file, "{line}");
        }
        if let Some(endpoint) = self.otlp_endpoint.as_ref().filter(|s| !s.trim().is_empty()) {
            let endpoint = endpoint.clone();
            std::thread::spawn(move || {
                let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                else {
                    return;
                };
                let _ = runtime.block_on(async move {
                    let client = reqwest::Client::builder()
                        .timeout(Duration::from_secs(10))
                        .build();
                    if let Ok(client) = client {
                        let _ = client.post(&endpoint).json(&record).send().await;
                    }
                });
            });
        }
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

struct Redaction {
    regex: regex::Regex,
    replacement: &'static str,
}

fn redactions() -> &'static Vec<Redaction> {
    static REDACTIONS: OnceLock<Vec<Redaction>> = OnceLock::new();
    REDACTIONS.get_or_init(|| {
        let build = |pattern: &str, replacement: &'static str| Redaction {
            regex: regex::Regex::new(pattern).expect("static redaction pattern"),
            replacement,
        };
        vec![
            // Authorization: Bearer <token> / Authorization: <token>
            build(
                r#"(?i)\b(authorization["']?\s*[:=]\s*)(?:Bearer\s+)?[^\s"',}\]]+"#,
                "${1}***",
            ),
            build(r"(?i)\bBearer\s+\S+", "Bearer ***"),
            build(r"\bsk-[A-Za-z0-9_-]{4,}", "***"),
            build(r"\bgh[pousr]_[A-Za-z0-9_]{4,}", "***"),
            build(r"\bgithub_pat_\S+", "***"),
            // api_key=..., "api_key": "...", password: ..., secret=...
            build(
                r#"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|secret|password|passwd)(\s*["']?\s*[:=]\s*["']?)([^\s"',}\]]+)"#,
                "${1}${2}***",
            ),
        ]
    })
}

/// Redact likely secrets from `text`, replacing each secret value with
/// `***`: `sk-…` keys, GitHub tokens (`ghp_…` family, `github_pat_…`),
/// `Bearer <token>` / `Authorization:` values, and `api_key`-style
/// `key=value` / `"key": "value"` assignments. Pure — unit-tested.
pub fn record_blocked_redacted(text: &str) -> String {
    let mut out = text.to_string();
    for redaction in redactions() {
        out = redaction
            .regex
            .replace_all(&out, redaction.replacement)
            .into_owned();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn test_path(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "agent0-telemetry-test-{tag}-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        root.join("nested/telemetry.jsonl")
    }

    #[test]
    fn disabled_record_creates_no_file() {
        let path = test_path("disabled");
        let telemetry = Telemetry {
            enabled: false,
            otlp_endpoint: None,
            anon_id: "anon-test".to_string(),
            path: path.clone(),
        };
        telemetry.record("some.event", json!({"k": "v"}));
        assert!(!path.exists());
    }

    #[test]
    fn with_path_disabled_record_is_noop_and_enabled_writes_jsonl() {
        let path = test_path("enabled");
        let telemetry = Telemetry::with_path(true, path.clone(), "anon-xyz".to_string());
        assert!(telemetry.enabled);
        assert_eq!(telemetry.otlp_endpoint, None);
        telemetry.record("blocked.tool", json!({"tool": "shell", "count": 2}));
        let body = fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = body.lines().collect();
        assert_eq!(lines.len(), 1);
        let v: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(v["event"], "blocked.tool");
        assert_eq!(v["anon_id"], "anon-xyz");
        assert_eq!(v["payload"]["tool"], "shell");
        assert_eq!(v["payload"]["count"], 2);
        assert!(v["ts_ms"].as_u64().is_some_and(|n| n > 0));
        let _ = fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn redacts_sk_and_github_tokens() {
        let out = record_blocked_redacted("key is sk-abcdefghij1234 ok");
        assert!(!out.contains("abcdefghij1234"), "out: {out}");
        assert!(out.contains("***"), "out: {out}");

        let out = record_blocked_redacted("token ghp_1234567890abcdef end");
        assert!(!out.contains("1234567890abcdef"), "out: {out}");
        assert!(out.contains("***"), "out: {out}");

        let out = record_blocked_redacted("pat github_pat_11ABCDEFG0abc tail");
        assert!(!out.contains("11ABCDEFG0abc"), "out: {out}");
    }

    #[test]
    fn redacts_bearer_and_authorization() {
        assert_eq!(record_blocked_redacted("Bearer abc.def-123"), "Bearer ***");
        let out = record_blocked_redacted("Authorization: Bearer abc.def-123 next");
        assert!(!out.contains("abc.def-123"), "out: {out}");
        assert!(out.contains("***"), "out: {out}");
        let out = record_blocked_redacted("authorization=rawtokenvalue");
        assert!(!out.contains("rawtokenvalue"), "out: {out}");
    }

    #[test]
    fn redacts_api_key_style_assignments() {
        let out = record_blocked_redacted("api_key=supersecretvalue");
        assert!(!out.contains("supersecretvalue"), "out: {out}");
        assert!(out.contains("api_key=***"), "out: {out}");

        let out = record_blocked_redacted(r#"{"api_key": "quotedsecret"}"#);
        assert!(!out.contains("quotedsecret"), "out: {out}");
        assert!(out.contains("***"), "out: {out}");

        let out = record_blocked_redacted("password: hunter2value");
        assert!(!out.contains("hunter2value"), "out: {out}");

        let out = record_blocked_redacted("API_KEY: abc123secret");
        assert!(!out.contains("abc123secret"), "out: {out}");
    }

    #[test]
    fn plain_text_unchanged() {
        assert_eq!(record_blocked_redacted("hello world"), "hello world");
        assert_eq!(
            record_blocked_redacted("the quick brown fox"),
            "the quick brown fox"
        );
    }
}
