//! Remote execution over the system OpenSSH client (dsh `ctx.ssh`
//! seam): build `ssh` argv (BatchMode, short connect timeout), run a
//! command in the target's remote cwd, and read/write remote files via
//! `cat`. All remote paths/commands that embed user input are passed
//! through [`sh_quote`].
//!
//! Library only — no tools are registered here. `tool_definitions()` is
//! empty and `execute()` always returns `None` for router uniformity.
//! Authentication is entirely OpenSSH's (agent/keys/config); this seam
//! never handles credentials itself.

use crate::provider::{ToolCall, ToolDef};
use crate::subprocess::ProcOutcome;
use serde::{Deserialize, Serialize};

/// Tools defined by this module that require a non-empty `reason`
/// (none: this is a library seam, not a tool provider).
pub const REASON_TOOLS: &[&str] = &[];

/// Timeout for `ssh_read_file`/`ssh_write_file` (their signatures carry
/// no explicit timeout), mirroring the shell default.
pub const DEFAULT_TIMEOUT_MS: u64 = 120_000;

fn default_remote_cwd() -> String {
    "~".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SshTarget {
    pub host: String,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default)]
    pub port: Option<u16>,
    #[serde(default = "default_remote_cwd")]
    pub remote_cwd: String,
}

impl Default for SshTarget {
    fn default() -> Self {
        Self {
            host: String::new(),
            user: None,
            port: None,
            remote_cwd: default_remote_cwd(),
        }
    }
}

impl SshTarget {
    pub fn new(host: &str) -> Self {
        Self {
            host: host.to_string(),
            ..Self::default()
        }
    }

    pub fn with_user(mut self, user: &str) -> Self {
        self.user = Some(user.to_string());
        self
    }

    pub fn with_port(mut self, port: u16) -> Self {
        self.port = Some(port);
        self
    }

    pub fn with_remote_cwd(mut self, dir: &str) -> Self {
        self.remote_cwd = dir.to_string();
        self
    }
}

/// True when an `ssh` binary is resolvable on `PATH`.
pub fn ssh_available() -> bool {
    crate::config::which("ssh").is_some()
}

/// `user@host` when a non-empty user is set, else bare `host`. Pure.
pub fn target_spec(t: &SshTarget) -> String {
    match &t.user {
        Some(u) if !u.is_empty() => format!("{u}@{}", t.host),
        _ => t.host.clone(),
    }
}

/// POSIX single-quote escaping: wrap in `'...'`, turning each embedded
/// `'` into `'\''` (close, escaped quote, reopen). Pure.
pub fn sh_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

/// Lexical parent directory of a remote path: `/a/b.txt` -> `/a`,
/// `b.txt` -> `.`, `/b.txt` -> `/`, `~/x` -> `~`. Pure.
pub fn parent_of_remote(path: &str) -> String {
    let trimmed = path.trim_end_matches('/');
    if trimmed.is_empty() {
        return if path.starts_with('/') {
            "/".to_string()
        } else {
            ".".to_string()
        };
    }
    match trimmed.rfind('/') {
        None => ".".to_string(),
        Some(0) => "/".to_string(),
        Some(i) => trimmed[..i].to_string(),
    }
}

/// Shell fragment for `cd <remote_cwd>`: the cwd is single-quoted,
/// except a leading `~` is left unquoted so tilde expansion still
/// happens (`'~'` would name a literal directory called `~`).
fn cd_prefix(t: &SshTarget) -> String {
    let cwd = t.remote_cwd.trim();
    if cwd.is_empty() || cwd == "~" {
        return "~".to_string();
    }
    if let Some(rest) = cwd.strip_prefix("~/") {
        return format!("~/{}", sh_quote(rest));
    }
    sh_quote(cwd)
}

/// Run an already-composed remote command line over ssh. Non-zero exit
/// statuses are returned in the outcome (not `Err`); `Err` covers a
/// missing ssh binary, spawn failure, and timeout.
async fn ssh_run(
    t: &SshTarget,
    remote_command: &str,
    stdin_data: Option<Vec<u8>>,
    timeout_ms: u64,
) -> Result<ProcOutcome, String> {
    if !ssh_available() {
        return Err("ssh binary not found".to_string());
    }
    let mut args: Vec<String> = Vec::new();
    if let Some(port) = t.port {
        args.push("-p".to_string());
        args.push(port.to_string());
    }
    args.push("-o".to_string());
    args.push("BatchMode=yes".to_string());
    args.push("-o".to_string());
    args.push("ConnectTimeout=10".to_string());
    args.push(target_spec(t));
    args.push(remote_command.to_string());
    let spec = crate::subprocess::ProcSpec {
        program: "ssh".to_string(),
        args,
        cwd: None,
        env: Vec::new(),
        stdin_data,
    };
    crate::subprocess::run(&spec, timeout_ms).await
}

fn failure_text(action: &str, path: &str, outcome: &ProcOutcome) -> String {
    let code = outcome.code.unwrap_or(-1);
    let stderr = crate::config::truncate(outcome.stderr.trim(), 500);
    if stderr.trim().is_empty() {
        format!("{action} {path} failed (exit {code})")
    } else {
        format!("{action} {path} failed (exit {code}): {stderr}")
    }
}

/// Run `command` on the target (after `cd <remote_cwd>`) over ssh.
pub async fn ssh_exec(
    t: &SshTarget,
    command: &str,
    timeout_ms: u64,
) -> Result<ProcOutcome, String> {
    let remote = format!("cd {} && {}", cd_prefix(t), command);
    ssh_run(t, &remote, None, timeout_ms).await
}

/// Read a remote file (`cat -- '<path>'`, resolved relative to the
/// target's remote cwd). Errors if ssh is missing or exits non-zero.
pub async fn ssh_read_file(t: &SshTarget, remote_path: &str) -> Result<String, String> {
    let remote = format!("cd {} && cat -- {}", cd_prefix(t), sh_quote(remote_path));
    let outcome = ssh_run(t, &remote, None, DEFAULT_TIMEOUT_MS).await?;
    if !outcome.success {
        return Err(failure_text("ssh_read_file", remote_path, &outcome));
    }
    Ok(outcome.stdout)
}

/// Write a remote file, creating its parent directory first
/// (`mkdir -p -- '<dir>' && cat > '<path>'`), feeding `content` on
/// stdin. Paths resolve relative to the target's remote cwd.
pub async fn ssh_write_file(t: &SshTarget, remote_path: &str, content: &str) -> Result<(), String> {
    let dir = parent_of_remote(remote_path);
    let remote = format!(
        "cd {} && mkdir -p -- {} && cat > {}",
        cd_prefix(t),
        sh_quote(&dir),
        sh_quote(remote_path)
    );
    let outcome = ssh_run(
        t,
        &remote,
        Some(content.as_bytes().to_vec()),
        DEFAULT_TIMEOUT_MS,
    )
    .await?;
    if !outcome.success {
        return Err(failure_text("ssh_write_file", remote_path, &outcome));
    }
    Ok(())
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
    fn target_spec_with_and_without_user() {
        assert_eq!(target_spec(&SshTarget::new("example.com")), "example.com");
        let with_user = SshTarget::new("example.com").with_user("alice");
        assert_eq!(target_spec(&with_user), "alice@example.com");
        let empty_user = SshTarget {
            user: Some(String::new()),
            ..SshTarget::new("example.com")
        };
        assert_eq!(target_spec(&empty_user), "example.com");
    }

    #[test]
    fn sh_quote_cases() {
        assert_eq!(sh_quote("abc"), "'abc'");
        assert_eq!(sh_quote(""), "''");
        assert_eq!(sh_quote("a b"), "'a b'");
        // Embedded single quote: close, escaped quote, reopen.
        assert_eq!(sh_quote("a'b"), "'a'\\''b'");
        assert_eq!(sh_quote("$HOME`x`"), "'$HOME`x`'");
    }

    #[test]
    fn parent_of_remote_cases() {
        assert_eq!(parent_of_remote("/a/b/c.txt"), "/a/b");
        assert_eq!(parent_of_remote("a/b.txt"), "a");
        assert_eq!(parent_of_remote("file.txt"), ".");
        assert_eq!(parent_of_remote("/file.txt"), "/");
        assert_eq!(parent_of_remote(""), ".");
        assert_eq!(parent_of_remote("/"), "/");
        assert_eq!(parent_of_remote("/a/b/"), "/a");
        assert_eq!(parent_of_remote("~/x.txt"), "~");
        assert_eq!(parent_of_remote("~"), ".");
    }

    #[test]
    fn default_remote_cwd_is_tilde_and_serde_fills_it() {
        assert_eq!(SshTarget::default().remote_cwd, "~");
        assert_eq!(SshTarget::new("h").remote_cwd, "~");
        let de: SshTarget = serde_json::from_str(r#"{"host":"h"}"#).unwrap();
        assert_eq!(de.remote_cwd, "~");
        assert_eq!(de.user, None);
        assert_eq!(de.port, None);
    }

    #[tokio::test]
    async fn ssh_exec_without_ssh_binary_errors_cleanly() {
        // Only assert the missing-binary shape when ssh really is
        // absent; with ssh present we must not dial a test host.
        if ssh_available() {
            return;
        }
        let t = SshTarget::new("example.invalid");
        let err = ssh_exec(&t, "true", 1_000)
            .await
            .expect_err("missing ssh binary must error before spawning");
        assert_eq!(err, "ssh binary not found");
    }
}
