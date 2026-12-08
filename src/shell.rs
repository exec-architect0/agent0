//! Shell executor seam (dsh `ctx.shell`): build the platform shell argv
//! for a command string, optionally confine it via `crate::sandbox`, and
//! run it through `crate::subprocess` (scrubbed env, timeout kill).
//!
//! This backs the `shell` tool: `tools.rs` currently implements the same
//! `sh -c` arm inline; migrating that arm to [`exec_shell`] preserves the
//! output format (`stdout`, then a `[stderr]` section, then an
//! `[exit N in <cwd>]` line) while routing execution through the
//! scrubbed subprocess seam.
//!
//! Library only — no tools are registered here. `tool_definitions()` is
//! empty and `execute()` always returns `None` for router uniformity.

use crate::provider::{ToolCall, ToolDef};
use std::path::{Path, PathBuf};

/// Tools defined by this module that require a non-empty `reason`
/// (none: this is a library seam, not a tool provider).
pub const REASON_TOOLS: &[&str] = &[];

/// Default `shell` timeout, mirroring the current `tools.rs` arm.
pub const DEFAULT_TIMEOUT_MS: u64 = 120_000;

#[derive(Debug, Clone)]
pub struct ShellRequest {
    pub command: String,
    pub cwd: PathBuf,
    pub timeout_ms: u64,
    pub env: Vec<(String, String)>,
}

impl ShellRequest {
    pub fn new(command: &str, cwd: PathBuf) -> Self {
        Self {
            command: command.to_string(),
            cwd,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            env: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellOutcome {
    pub text: String,
    pub exit_code: Option<i32>,
    /// True when a non-`DangerFullAccess` confinement mode was requested
    /// (the argv was passed through `sandbox::confine`; on hosts without
    /// a confinement backend that call is a passthrough).
    pub confined: bool,
}

/// Platform shell argv for `command`: `sh -c` on unix, `pwsh -NoProfile
/// -Command` on windows. Pure.
pub fn shell_argv(command: &str) -> Vec<String> {
    if cfg!(windows) {
        vec![
            "pwsh".to_string(),
            "-NoProfile".to_string(),
            "-Command".to_string(),
            command.to_string(),
        ]
    } else {
        // unix (and any other platform): POSIX sh.
        vec!["sh".to_string(), "-c".to_string(), command.to_string()]
    }
}

/// Extra env entries identifying the calling agent to shell commands.
pub fn managed_env(agent_id: &str, cwd: &Path) -> Vec<(String, String)> {
    vec![
        ("AGENT0_AGENT_ID".to_string(), agent_id.to_string()),
        ("AGENT0_CWD".to_string(), cwd.display().to_string()),
    ]
}

/// Execute `req.command` via the platform shell in `req.cwd`.
///
/// When `confine` is `Some(mode)` with `mode != DangerFullAccess`, the
/// argv is first passed through `crate::sandbox::confine` rooted at
/// `req.cwd` and the outcome is marked `confined` (on hosts without a
/// backend — no `bwrap`/`sandbox-exec` — confinement is a passthrough
/// and the command runs unconfined, as today).
///
/// Output text mirrors the current `tools.rs` shell arm: stdout, then
/// `\n[stderr]\n<stderr>` when stderr is non-empty, then
/// `\n[exit <code> in <cwd>]`. Spawn/timeout failures propagate as
/// `Err` from `crate::subprocess::run` (timeout is `"timed out"`).
pub async fn exec_shell(
    req: &ShellRequest,
    confine: Option<crate::sandbox::SandboxMode>,
) -> Result<ShellOutcome, String> {
    let mut argv = shell_argv(&req.command);
    let mut confined = false;
    if let Some(mode) = confine {
        if mode != crate::sandbox::SandboxMode::DangerFullAccess {
            argv = crate::sandbox::confine(mode, argv, &req.cwd);
            confined = true;
        }
    }
    if argv.is_empty() {
        return Err("shell: empty argv".to_string());
    }
    let spec = crate::subprocess::ProcSpec {
        program: argv[0].clone(),
        args: argv[1..].to_vec(),
        cwd: Some(req.cwd.clone()),
        env: req.env.clone(),
        stdin_data: None,
    };
    let out = crate::subprocess::run(&spec, req.timeout_ms).await?;
    let mut text = out.stdout.clone();
    if !out.stderr.is_empty() {
        text.push_str(&format!("\n[stderr]\n{}", out.stderr));
    }
    text.push_str(&format!(
        "\n[exit {} in {}]",
        out.code.unwrap_or(-1),
        req.cwd.display()
    ));
    Ok(ShellOutcome {
        text,
        exit_code: out.code,
        confined,
    })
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
    use crate::sandbox::SandboxMode;

    #[cfg(unix)]
    #[test]
    fn shell_argv_unix_shape() {
        assert_eq!(shell_argv("echo hi"), vec!["sh", "-c", "echo hi"]);
    }

    #[cfg(windows)]
    #[test]
    fn shell_argv_windows_shape() {
        assert_eq!(
            shell_argv("echo hi"),
            vec!["pwsh", "-NoProfile", "-Command", "echo hi"]
        );
    }

    #[test]
    fn managed_env_carries_agent_and_cwd() {
        let env = managed_env("agent-7", Path::new("/tmp/ws"));
        assert_eq!(
            env,
            vec![
                ("AGENT0_AGENT_ID".to_string(), "agent-7".to_string()),
                ("AGENT0_CWD".to_string(), "/tmp/ws".to_string()),
            ]
        );
    }

    fn echo_req() -> ShellRequest {
        ShellRequest {
            command: "echo hello-shell".to_string(),
            cwd: std::env::current_dir().expect("cwd"),
            timeout_ms: 10_000,
            env: Vec::new(),
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn exec_shell_echo_unconfined() {
        let out = exec_shell(&echo_req(), None).await.expect("echo runs");
        assert!(!out.confined);
        assert_eq!(out.exit_code, Some(0));
        assert!(
            out.text.contains("hello-shell"),
            "text missing echo output: {:?}",
            out.text
        );
        assert!(
            out.text.contains("[exit 0 in "),
            "text missing exit line: {:?}",
            out.text
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn exec_shell_echo_read_only_still_runs() {
        // With no confinement backend on the host, `sandbox::confine`
        // passes argv through unchanged and echo still runs; with a
        // backend the wrapped argv runs under it. Either way the echo
        // text must appear — assert the text, not the confined flag.
        let out = exec_shell(&echo_req(), Some(SandboxMode::ReadOnly))
            .await
            .expect("confined echo runs (passthrough without a backend)");
        assert!(
            out.text.contains("hello-shell"),
            "text missing echo output: {:?}",
            out.text
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn exec_shell_stderr_section_and_exit_code() {
        let req = ShellRequest {
            command: "echo out; echo err >&2; exit 3".to_string(),
            ..echo_req()
        };
        let out = exec_shell(&req, None).await.expect("shell runs");
        assert_eq!(out.exit_code, Some(3));
        assert!(out.text.contains("out"), "stdout missing: {:?}", out.text);
        assert!(
            out.text.contains("[stderr]\nerr"),
            "stderr section missing: {:?}",
            out.text
        );
        assert!(
            out.text.contains("[exit 3 in "),
            "exit line missing: {:?}",
            out.text
        );
    }
}
