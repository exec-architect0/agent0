//! Command sandboxing: pure argv confinement builders + policy resolution.
//!
//! Ports the intent of dsh's `ctx.sandbox` seam to native tools available on
//! the host: Linux `bwrap` (bubblewrap) when installed, macOS `sandbox-exec`
//! (Seatbelt) otherwise. No confinement backend is applied when the mode is
//! `DangerFullAccess` or no backend is detected — argv passes through
//! unchanged (the caller then owns the risk, as before).
//!
//! Native parity note: a stronger Linux backend would use Landlock
//! (`landlock_create_ruleset` / `prctl(PR_SET_NO_NEW_PRIVS)`) to confine
//! in-process / without an external supervisor binary; the bwrap builder
//! here is the pragmatic portable equivalent. Exclusive file locking below
//! uses the real `flock(2)` (LOCK_EX|LOCK_NB) on Unix when available.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SandboxMode {
    ReadOnly,
    #[default]
    WorkspaceWrite,
    DangerFullAccess,
}

impl SandboxMode {
    pub fn label(&self) -> &'static str {
        match self {
            SandboxMode::ReadOnly => "read-only",
            SandboxMode::WorkspaceWrite => "workspace-write",
            SandboxMode::DangerFullAccess => "danger-full-access",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Bwrap,
    Seatbelt,
    None,
}

pub fn detect_backend() -> Backend {
    if cfg!(target_os = "macos") {
        return Backend::Seatbelt;
    }
    if cfg!(target_os = "linux") && crate::config::which("bwrap").is_some() {
        return Backend::Bwrap;
    }
    Backend::None
}

/// Seatbelt profile string for `sandbox-exec -p` (pragmatic, not exhaustive:
/// default-allow, then carve out writes everywhere except the allowed roots).
pub fn seatbelt_profile(mode: SandboxMode, workspace: &Path) -> String {
    let ws = workspace
        .display()
        .to_string()
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    match mode {
        SandboxMode::DangerFullAccess => "(version 1)(allow default)".to_string(),
        SandboxMode::ReadOnly => "(version 1)(allow default)(deny file-write*)(\
             allow file-write* (subpath \"/tmp\"))\
             (allow file-write* (subpath \"/private/tmp\"))"
            .to_string(),
        SandboxMode::WorkspaceWrite => format!(
            "(version 1)(allow default)(deny file-write*)\
             (allow file-write* (subpath \"{ws}\"))\
             (allow file-write* (subpath \"/tmp\"))\
             (allow file-write* (subpath \"/private/tmp\"))"
        ),
    }
}

/// Pure argv builder (unit-testable without any backend installed).
/// `DangerFullAccess` or backend `None` returns `argv` unchanged.
pub fn confine_with(
    mode: SandboxMode,
    backend: Backend,
    argv: Vec<String>,
    workspace: &Path,
) -> Vec<String> {
    if mode == SandboxMode::DangerFullAccess || backend == Backend::None {
        return argv;
    }
    match backend {
        Backend::Bwrap => {
            let ws = workspace.display().to_string();
            let mut out: Vec<String> = vec![
                "bwrap".into(),
                "--ro-bind".into(),
                "/".into(),
                "/".into(),
                "--dev".into(),
                "/dev".into(),
                "--proc".into(),
                "/proc".into(),
                "--tmpfs".into(),
                "/tmp".into(),
            ];
            if mode == SandboxMode::WorkspaceWrite {
                out.push("--bind".into());
                out.push(ws.clone());
                out.push(ws.clone());
            }
            out.push("--chdir".into());
            out.push(ws);
            out.push("--".into());
            out.extend(argv);
            out
        }
        Backend::Seatbelt => {
            let mut out: Vec<String> = vec![
                "sandbox-exec".into(),
                "-p".into(),
                seatbelt_profile(mode, workspace),
                "--".into(),
            ];
            out.extend(argv);
            out
        }
        Backend::None => argv,
    }
}

/// Confine `argv` using the host-detected backend.
pub fn confine(mode: SandboxMode, argv: Vec<String>, workspace: &Path) -> Vec<String> {
    confine_with(mode, detect_backend(), argv, workspace)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct SandboxPolicy {
    #[serde(default)]
    pub default_mode: SandboxMode,
    /// Empty means "the caller's cwd" (resolved by the caller).
    #[serde(default)]
    pub workspace_roots: Vec<PathBuf>,
}

impl SandboxPolicy {
    /// Simple precedence: explicit override wins over the policy default.
    pub fn resolve(&self, override_mode: Option<SandboxMode>) -> SandboxMode {
        override_mode.unwrap_or(self.default_mode)
    }

    /// Full precedence: session mode > explicit override > policy default.
    pub fn resolve_with_session(
        &self,
        override_mode: Option<SandboxMode>,
        session_mode: Option<SandboxMode>,
    ) -> SandboxMode {
        session_mode.or(override_mode).unwrap_or(self.default_mode)
    }

    /// Workspace roots, falling back to `cwd` when none are configured.
    pub fn roots_or(&self, cwd: &Path) -> Vec<PathBuf> {
        if self.workspace_roots.is_empty() {
            vec![cwd.to_path_buf()]
        } else {
            self.workspace_roots.clone()
        }
    }
}

/// Acquire an exclusive non-blocking `flock(2)` on `path` (created if absent).
/// The returned `File` holds the lock until dropped. On Unix this calls the
/// real `flock` syscall via a direct extern declaration (no libc crate);
/// elsewhere it falls back to the shell `flock -n <path> true` probe in
/// [`try_flock`] (which does not hold the lock for the handle's lifetime).
pub fn flock_exclusive(path: &Path) -> Result<std::fs::File> {
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        const LOCK_EX: i32 = 2;
        const LOCK_NB: i32 = 4;
        extern "C" {
            fn flock(fd: i32, operation: i32) -> i32;
        }
        // SAFETY: fd is owned by `file` and valid for the call.
        let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) };
        if rc != 0 {
            bail!(
                "flock failed on {}: {}",
                path.display(),
                std::io::Error::last_os_error()
            );
        }
    }
    #[cfg(not(unix))]
    {
        try_flock(path)?;
    }
    Ok(file)
}

/// Pragmatic lock probe: shells out to `flock -n <path> true` and checks the
/// exit status. Prefer [`flock_exclusive`] when a held lock is needed; the
/// native parity path is `flock(2)` LOCK_EX|LOCK_NB as used there.
pub fn try_flock(path: &Path) -> Result<()> {
    let status = std::process::Command::new("flock")
        .arg("-n")
        .arg(path)
        .arg("true")
        .status()?;
    if status.success() {
        Ok(())
    } else {
        bail!(
            "flock -n {} failed (locked or flock unavailable)",
            path.display()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv() -> Vec<String> {
        vec!["echo".into(), "hi".into()]
    }

    #[test]
    fn mode_labels_and_serde_kebab() {
        assert_eq!(SandboxMode::ReadOnly.label(), "read-only");
        assert_eq!(SandboxMode::WorkspaceWrite.label(), "workspace-write");
        assert_eq!(SandboxMode::DangerFullAccess.label(), "danger-full-access");
        assert_eq!(SandboxMode::default(), SandboxMode::WorkspaceWrite);
        assert_eq!(
            serde_json::to_value(SandboxMode::ReadOnly).unwrap(),
            serde_json::json!("read-only")
        );
        assert_eq!(
            serde_json::to_value(SandboxMode::DangerFullAccess).unwrap(),
            serde_json::json!("danger-full-access")
        );
        let de: SandboxMode = serde_json::from_str("\"workspace-write\"").unwrap();
        assert_eq!(de, SandboxMode::WorkspaceWrite);
    }

    #[test]
    fn danger_and_no_backend_pass_through() {
        let ws = Path::new("/ws");
        assert_eq!(
            confine_with(SandboxMode::DangerFullAccess, Backend::Bwrap, argv(), ws),
            argv()
        );
        assert_eq!(
            confine_with(SandboxMode::DangerFullAccess, Backend::Seatbelt, argv(), ws),
            argv()
        );
        assert_eq!(
            confine_with(SandboxMode::WorkspaceWrite, Backend::None, argv(), ws),
            argv()
        );
        assert_eq!(
            confine_with(SandboxMode::ReadOnly, Backend::None, argv(), ws),
            argv()
        );
    }

    #[test]
    fn bwrap_bind_only_in_workspace_write() {
        let ws = Path::new("/ws");
        let ro = confine_with(SandboxMode::ReadOnly, Backend::Bwrap, argv(), ws);
        assert_eq!(ro[0], "bwrap");
        assert!(ro.contains(&"/".to_string()));
        assert!(
            !ro.iter().any(|a| a == "--bind"),
            "read-only must not bind: {ro:?}"
        );
        assert!(ro.ends_with(&["--".into(), "echo".into(), "hi".into()]));

        let ww = confine_with(SandboxMode::WorkspaceWrite, Backend::Bwrap, argv(), ws);
        assert!(
            ww.iter().any(|a| a == "--bind"),
            "workspace-write must bind: {ww:?}"
        );
        let bind_at = ww.iter().position(|a| a == "--bind").unwrap();
        assert_eq!(&ww[bind_at + 1..bind_at + 3], ["/ws", "/ws"]);
        let chdir_at = ww.iter().position(|a| a == "--chdir").unwrap();
        assert_eq!(ww[chdir_at + 1], "/ws");
        assert!(ww.ends_with(&["--".into(), "echo".into(), "hi".into()]));
    }

    #[test]
    fn seatbelt_prefix_and_profile() {
        let ws = Path::new("/ws");
        let out = confine_with(SandboxMode::WorkspaceWrite, Backend::Seatbelt, argv(), ws);
        assert_eq!(out[0], "sandbox-exec");
        assert_eq!(out[1], "-p");
        assert!(out[2].contains("(version 1)"), "profile: {}", out[2]);
        assert!(out[2].contains("(deny file-write*)"), "profile: {}", out[2]);
        assert!(out[2].contains("/ws"), "profile: {}", out[2]);
        assert_eq!(out[3], "--");
        assert_eq!(&out[4..], ["echo", "hi"]);

        let ro = seatbelt_profile(SandboxMode::ReadOnly, ws);
        assert!(ro.contains("(deny file-write*)"));
        assert!(ro.contains("/tmp"));
        assert!(
            !ro.contains("/ws"),
            "read-only profile must not allow workspace: {ro}"
        );
    }

    #[test]
    fn policy_resolve_precedence() {
        let pol = SandboxPolicy::default();
        assert_eq!(pol.default_mode, SandboxMode::WorkspaceWrite);
        assert!(pol.workspace_roots.is_empty());
        assert_eq!(pol.resolve(None), SandboxMode::WorkspaceWrite);
        assert_eq!(
            pol.resolve(Some(SandboxMode::ReadOnly)),
            SandboxMode::ReadOnly
        );

        let custom = SandboxPolicy {
            default_mode: SandboxMode::ReadOnly,
            workspace_roots: vec![PathBuf::from("/a")],
        };
        assert_eq!(custom.resolve(None), SandboxMode::ReadOnly);
        // session > override > default
        assert_eq!(
            custom.resolve_with_session(
                Some(SandboxMode::WorkspaceWrite),
                Some(SandboxMode::DangerFullAccess)
            ),
            SandboxMode::DangerFullAccess
        );
        assert_eq!(
            custom.resolve_with_session(Some(SandboxMode::WorkspaceWrite), None),
            SandboxMode::WorkspaceWrite
        );
        assert_eq!(
            custom.resolve_with_session(None, None),
            SandboxMode::ReadOnly
        );
        assert_eq!(
            custom.roots_or(Path::new("/cwd")),
            vec![PathBuf::from("/a")]
        );
        assert_eq!(pol.roots_or(Path::new("/cwd")), vec![PathBuf::from("/cwd")]);
    }

    #[cfg(unix)]
    #[test]
    fn flock_exclusive_locks() {
        let p =
            std::env::temp_dir().join(format!("agent0-flock-{}", uuid::Uuid::new_v4().simple()));
        {
            let _held = flock_exclusive(&p).expect("first flock");
            assert!(
                flock_exclusive(&p).is_err(),
                "second exclusive flock must fail while first is held"
            );
        }
        // Lock release on close can lag briefly on some filesystems/runners;
        // poll briefly instead of asserting instant re-acquisition.
        let mut again = None;
        for _ in 0..20 {
            match flock_exclusive(&p) {
                Ok(f) => {
                    again = Some(f);
                    break;
                }
                Err(_) => std::thread::sleep(std::time::Duration::from_millis(100)),
            }
        }
        let _again = again.expect("flock after release");
        let _ = std::fs::remove_file(&p);
    }
}
