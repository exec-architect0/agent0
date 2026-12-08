//! Managed subprocess execution (dsh `ctx.subprocess` seam): spawn an argv
//! directly (no shell), optionally feed stdin, capture lossy
//! stdout/stderr, and enforce a timeout that kills the child on drop.
//!
//! Library only — no tools are registered here. `tool_definitions()` is
//! empty and `execute()` always returns `None` so the tool router can
//! fall through uniformly. Callers that need a shell go through
//! `crate::shell`. Environment values that look like credentials are
//! scrubbed before spawning (see [`scrubbed_env`]).

use crate::provider::{ToolCall, ToolDef};
use std::path::PathBuf;
use std::time::Duration;
use tokio::io::AsyncWriteExt;

/// Tools defined by this module that require a non-empty `reason`
/// (none: this is a library seam, not a tool provider).
pub const REASON_TOOLS: &[&str] = &[];

#[derive(Debug, Clone, Default)]
pub struct ProcSpec {
    pub program: String,
    pub args: Vec<String>,
    pub cwd: Option<PathBuf>,
    pub env: Vec<(String, String)>,
    pub stdin_data: Option<Vec<u8>>,
}

impl ProcSpec {
    pub fn new(program: &str) -> Self {
        Self {
            program: program.to_string(),
            args: Vec::new(),
            cwd: None,
            env: Vec::new(),
            stdin_data: None,
        }
    }

    pub fn with_args(mut self, args: Vec<String>) -> Self {
        self.args = args;
        self
    }

    pub fn with_cwd(mut self, cwd: impl Into<PathBuf>) -> Self {
        self.cwd = Some(cwd.into());
        self
    }

    pub fn with_stdin_data(mut self, data: Vec<u8>) -> Self {
        self.stdin_data = Some(data);
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcOutcome {
    pub success: bool,
    pub code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
}

/// True for env keys that carry credentials: ending `_API_KEY`, or
/// containing `SECRET`/`TOKEN` (all case-insensitive).
fn is_sensitive_key(key: &str) -> bool {
    let upper = key.to_ascii_uppercase();
    upper.ends_with("_API_KEY") || upper.contains("SECRET") || upper.contains("TOKEN")
}

/// Pure core of [`scrubbed_env`]: filter `parent`, then apply `extra`
/// overrides (an extra key replaces an earlier value in place, new keys
/// append). Extra entries are applied as-is — the caller asked for them.
fn scrub_env_list(
    parent: Vec<(String, String)>,
    extra: &[(String, String)],
) -> Vec<(String, String)> {
    fn put(out: &mut Vec<(String, String)>, key: &str, value: &str) {
        if let Some(slot) = out.iter_mut().find(|(k, _)| k == key) {
            slot.1 = value.to_string();
        } else {
            out.push((key.to_string(), value.to_string()));
        }
    }
    let mut out: Vec<(String, String)> = Vec::new();
    for (k, v) in parent {
        if !is_sensitive_key(&k) {
            put(&mut out, &k, &v);
        }
    }
    for (k, v) in extra {
        put(&mut out, k, v);
    }
    out
}

/// Parent environment minus credential-looking keys (`*_API_KEY`,
/// `*SECRET*`, `*TOKEN*`, case-insensitive), plus `extra` overrides.
/// Intended to be passed with `env_clear` so children never inherit the
/// harness's provider keys.
pub fn scrubbed_env(extra: &[(String, String)]) -> Vec<(String, String)> {
    let parent: Vec<(String, String)> = std::env::vars_os()
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.to_string_lossy().into_owned(),
            )
        })
        .collect();
    scrub_env_list(parent, extra)
}

/// Run `spec` to completion (or `timeout_ms`), capturing output lossily.
/// The child is spawned with `kill_on_drop(true)` and a scrubbed
/// environment; on timeout the child is killed via drop and this
/// returns `Err("timed out")`. Stdin is piped only when
/// `spec.stdin_data` is `Some`, otherwise null.
pub async fn run(spec: &ProcSpec, timeout_ms: u64) -> Result<ProcOutcome, String> {
    let mut cmd = tokio::process::Command::new(&spec.program);
    cmd.args(&spec.args)
        .env_clear()
        .envs(scrubbed_env(&spec.env))
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    if let Some(cwd) = &spec.cwd {
        cmd.current_dir(cwd);
    }
    if spec.stdin_data.is_some() {
        cmd.stdin(std::process::Stdio::piped());
    } else {
        cmd.stdin(std::process::Stdio::null());
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn '{}': {e}", spec.program))?;

    // Feed stdin from a detached writer so a child producing lots of
    // output while consuming input cannot deadlock against a full pipe.
    // The writer ends (broken pipe) once the child exits or is killed.
    if spec.stdin_data.is_some() {
        if let Some(mut stdin) = child.stdin.take() {
            let data = spec.stdin_data.clone().unwrap_or_default();
            tokio::spawn(async move {
                let _ = stdin.write_all(&data).await;
            });
        }
    }

    let out =
        match tokio::time::timeout(Duration::from_millis(timeout_ms), child.wait_with_output())
            .await
        {
            Ok(Ok(out)) => out,
            Ok(Err(e)) => return Err(format!("waiting for '{}': {e}", spec.program)),
            Err(_) => return Err("timed out".to_string()),
        };
    Ok(ProcOutcome {
        success: out.status.success(),
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    })
}

/// Resolve a program name/path via the shared `config::which` lookup.
pub fn resolve_executable(program: &str) -> Option<PathBuf> {
    crate::config::which(program)
}

/// Tool bridge: this seam registers no tools.
pub fn tool_definitions() -> Vec<ToolDef> {
    Vec::new()
}

/// Tool bridge fallthrough: always `None` (not handled here).
pub async fn execute(_runner: &crate::agent::Runner, _call: &ToolCall) -> Option<String> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrub_env_list_filters_credentials_and_applies_overrides() {
        let parent = vec![
            ("PATH".to_string(), "/usr/bin".to_string()),
            ("OPENAI_API_KEY".to_string(), "sk-live".to_string()),
            ("lower_api_key".to_string(), "sk-live".to_string()),
            ("MY_SECRET_VALUE".to_string(), "s3cr3t".to_string()),
            ("auth_token".to_string(), "tok".to_string()),
            ("KEEP_ME".to_string(), "original".to_string()),
        ];
        let extra = vec![
            ("KEEP_ME".to_string(), "overridden".to_string()),
            ("BRAND_NEW".to_string(), "new".to_string()),
        ];
        let out = scrub_env_list(parent, &extra);
        let get = |k: &str| out.iter().find(|(ek, _)| ek == k).map(|(_, v)| v.as_str());
        assert_eq!(get("PATH"), Some("/usr/bin"));
        assert_eq!(get("KEEP_ME"), Some("overridden"));
        assert_eq!(get("BRAND_NEW"), Some("new"));
        for filtered in [
            "OPENAI_API_KEY",
            "lower_api_key",
            "MY_SECRET_VALUE",
            "auth_token",
        ] {
            assert_eq!(get(filtered), None, "{filtered} must be scrubbed");
        }
        // Override replaced in place, not duplicated.
        assert_eq!(out.iter().filter(|(k, _)| k == "KEEP_ME").count(), 1);
    }

    #[test]
    fn scrubbed_env_drops_secret_like_parent_vars() {
        // Keys unique to this test so parallel tests cannot interfere
        // beyond harmlessly filtering the same names out.
        std::env::set_var("AGENT0_TEST_SECRET_TOKEN", "leak");
        std::env::set_var("AGENT0_TEST_EXAMPLE_API_KEY", "leak");
        std::env::set_var("AGENT0_TEST_KEEP_ME", "keep");
        let out = scrubbed_env(&[]);
        std::env::remove_var("AGENT0_TEST_SECRET_TOKEN");
        std::env::remove_var("AGENT0_TEST_EXAMPLE_API_KEY");
        std::env::remove_var("AGENT0_TEST_KEEP_ME");
        assert!(
            !out.iter().any(|(k, _)| k == "AGENT0_TEST_SECRET_TOKEN"),
            "SECRET/TOKEN parent var must be scrubbed"
        );
        assert!(
            !out.iter().any(|(k, _)| k == "AGENT0_TEST_EXAMPLE_API_KEY"),
            "*_API_KEY parent var must be scrubbed"
        );
        assert!(
            out.iter()
                .any(|(k, v)| k == "AGENT0_TEST_KEEP_ME" && v == "keep"),
            "ordinary parent var must survive: {out:?}"
        );
    }

    #[test]
    fn resolve_executable_finds_echo_and_rejects_missing() {
        if let Some(p) = resolve_executable("echo") {
            assert!(p.to_string_lossy().ends_with("echo"), "got {p:?}");
        }
        assert!(resolve_executable("agent0-no-such-binary-xyz").is_none());
    }

    #[tokio::test]
    async fn run_echo_captures_stdout() {
        if resolve_executable("echo").is_none() {
            return; // no echo on this host; nothing meaningful to assert
        }
        let spec = ProcSpec::new("echo").with_args(vec!["hello".to_string()]);
        let out = run(&spec, 10_000).await.expect("echo runs");
        assert!(out.success);
        assert_eq!(out.code, Some(0));
        assert_eq!(out.stdout.trim(), "hello");
        assert!(out.stderr.is_empty());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_false_reports_exit_code_1() {
        if resolve_executable("false").is_none() {
            return;
        }
        let spec = ProcSpec::new("false");
        let out = run(&spec, 10_000).await.expect("false runs");
        assert!(!out.success);
        assert_eq!(out.code, Some(1));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_feeds_stdin_data() {
        if resolve_executable("cat").is_none() {
            return;
        }
        let spec = ProcSpec::new("cat").with_stdin_data(b"piped-input".to_vec());
        let out = run(&spec, 10_000).await.expect("cat runs");
        assert!(out.success, "stderr: {}", out.stderr);
        assert_eq!(out.stdout.trim(), "piped-input");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_times_out_and_kills_child() {
        if resolve_executable("sleep").is_none() {
            return;
        }
        let spec = ProcSpec::new("sleep").with_args(vec!["2".to_string()]);
        let err = run(&spec, 200)
            .await
            .expect_err("sleep 2 with a 200ms timeout must time out");
        assert_eq!(err, "timed out");
    }
}
