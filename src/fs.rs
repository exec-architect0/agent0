//! Filesystem seam (dsh `ctx.fs`): a dyn-compatible async backend
//! trait, a local (`tokio::fs`) implementation, a sandbox wrapper that
//! enforces `crate::sandbox::SandboxMode` on writes, and the
//! read-before-edit observation policy.
//!
//! Tool bridge contract: `tools.rs` already owns the `read_file` /
//! `write_file` / `edit_file` tools, so this module registers no tools
//! (`tool_definitions()` is empty, `execute()` returns `None`). The
//! adoption plan for main's integration: route those three `tools.rs`
//! arms through a `SandboxFs { mode, workspace: runner.cwd }` backend
//! (plus `ObservationPolicy::check_edit` before `edit_file`), keeping
//! the reason-required rule, disjoint-path checks, and notebook
//! recording exactly as they are.

use crate::provider::{ToolCall, ToolDef};
use std::collections::HashSet;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex};

/// Tools defined by this module that require a non-empty `reason`
/// (none: `tools.rs` owns the file tools; this is their backend seam).
pub const REASON_TOOLS: &[&str] = &[];

/// A file target: the path as the caller displayed it, plus the
/// resolved absolute path operations act on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FsTarget {
    pub display_path: String,
    pub abs_path: PathBuf,
}

impl FsTarget {
    /// Resolve `rel` against `cwd` (absolute `rel` wins).
    pub fn new(cwd: &Path, rel: &str) -> Self {
        Self::from_cwd(cwd, rel)
    }

    /// Resolve `rel` against `cwd` (absolute `rel` wins).
    pub fn from_cwd(cwd: &Path, rel: &str) -> Self {
        let p = Path::new(rel);
        let abs_path = if p.is_absolute() {
            p.to_path_buf()
        } else {
            cwd.join(p)
        };
        Self {
            display_path: rel.to_string(),
            abs_path,
        }
    }

    /// Target from an already-absolute path.
    pub fn from_abs(abs_path: &Path) -> Self {
        Self {
            display_path: abs_path.display().to_string(),
            abs_path: abs_path.to_path_buf(),
        }
    }
}

/// Filesystem backend. Async methods return boxed futures (rather than
/// `async fn` in trait) so backends are usable as `dyn FsBackend`.
pub trait FsBackend: Send + Sync {
    fn read<'a>(
        &'a self,
        t: &'a FsTarget,
    ) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'a>>;
    fn write<'a>(
        &'a self,
        t: &'a FsTarget,
        content: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'a>>;
    /// List entry paths under `dir`, sorted; `max == 0` means no cap.
    fn list<'a>(
        &'a self,
        dir: &'a FsTarget,
        max: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, String>> + Send + 'a>>;
    fn stat_exists(&self, t: &FsTarget) -> bool;
}

/// Local filesystem backend (`tokio::fs`). Writes create parent
/// directories, mirroring the current `tools.rs` `write_file` arm.
#[derive(Debug, Clone, Copy, Default)]
pub struct LocalFs;

impl FsBackend for LocalFs {
    fn read<'a>(
        &'a self,
        t: &'a FsTarget,
    ) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'a>> {
        Box::pin(async move {
            tokio::fs::read_to_string(&t.abs_path)
                .await
                .map_err(|e| format!("read {}: {e}", t.abs_path.display()))
        })
    }

    fn write<'a>(
        &'a self,
        t: &'a FsTarget,
        content: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'a>> {
        Box::pin(async move {
            if let Some(parent) = t.abs_path.parent() {
                if !parent.as_os_str().is_empty() {
                    tokio::fs::create_dir_all(parent)
                        .await
                        .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
                }
            }
            tokio::fs::write(&t.abs_path, content)
                .await
                .map_err(|e| format!("write {}: {e}", t.abs_path.display()))
        })
    }

    fn list<'a>(
        &'a self,
        dir: &'a FsTarget,
        max: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, String>> + Send + 'a>> {
        Box::pin(async move {
            let mut rd = tokio::fs::read_dir(&dir.abs_path)
                .await
                .map_err(|e| format!("list {}: {e}", dir.abs_path.display()))?;
            let mut out: Vec<String> = Vec::new();
            while let Some(entry) = rd
                .next_entry()
                .await
                .map_err(|e| format!("list {}: {e}", dir.abs_path.display()))?
            {
                out.push(entry.path().display().to_string());
            }
            out.sort();
            if max > 0 {
                out.truncate(max);
            }
            Ok(out)
        })
    }

    fn stat_exists(&self, t: &FsTarget) -> bool {
        t.abs_path.exists()
    }
}

/// Lexical normalization: collapse `.`/`..` without touching the
/// filesystem, so `ws/../evil` cannot pass a prefix check.
fn normalize_path(p: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Sandbox-enforcing wrapper over [`LocalFs`]: reads/lists always pass
/// through; writes are denied outright in `ReadOnly`, confined to the
/// (lexically normalized) workspace in `WorkspaceWrite`, and
/// unrestricted in `DangerFullAccess`.
#[derive(Debug, Clone)]
pub struct SandboxFs {
    pub inner: LocalFs,
    pub mode: crate::sandbox::SandboxMode,
    pub workspace: PathBuf,
}

impl SandboxFs {
    pub fn new(mode: crate::sandbox::SandboxMode, workspace: PathBuf) -> Self {
        Self {
            inner: LocalFs,
            mode,
            workspace,
        }
    }
}

impl FsBackend for SandboxFs {
    fn read<'a>(
        &'a self,
        t: &'a FsTarget,
    ) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'a>> {
        Box::pin(async move { self.inner.read(t).await })
    }

    fn write<'a>(
        &'a self,
        t: &'a FsTarget,
        content: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'a>> {
        Box::pin(async move {
            match self.mode {
                crate::sandbox::SandboxMode::ReadOnly => {
                    Err("read-only sandbox: write denied".to_string())
                }
                crate::sandbox::SandboxMode::WorkspaceWrite => {
                    let target = normalize_path(&t.abs_path);
                    let ws = normalize_path(&self.workspace);
                    if target.starts_with(&ws) {
                        self.inner.write(t, content).await
                    } else {
                        Err(format!(
                            "workspace-write sandbox: write outside workspace {} denied: {}",
                            ws.display(),
                            target.display()
                        ))
                    }
                }
                crate::sandbox::SandboxMode::DangerFullAccess => self.inner.write(t, content).await,
            }
        })
    }

    fn list<'a>(
        &'a self,
        dir: &'a FsTarget,
        max: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, String>> + Send + 'a>> {
        Box::pin(async move { self.inner.list(dir, max).await })
    }

    fn stat_exists(&self, t: &FsTarget) -> bool {
        self.inner.stat_exists(t)
    }
}

/// Read-before-edit observation policy: optionally require that a file
/// was read (via [`ObservationPolicy::mark_read`]) before it may be
/// edited. Ships disabled (dsh parity); [`ObservationPolicy::strict`]
/// enables the requirement. Paths are compared lexically normalized.
#[derive(Debug, Clone, Default)]
pub struct ObservationPolicy {
    pub require_read_before_edit: bool,
    read_seen: Arc<Mutex<HashSet<PathBuf>>>,
}

impl ObservationPolicy {
    /// Default policy: `require_read_before_edit == false`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Policy requiring a prior read before any edit.
    pub fn strict() -> Self {
        Self {
            require_read_before_edit: true,
            read_seen: Arc::new(Mutex::new(HashSet::new())),
        }
    }

    /// Record that `p` has been read.
    pub fn mark_read(&self, p: PathBuf) {
        let key = normalize_path(&p);
        self.read_seen
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key);
    }

    /// True when `p` was previously marked read.
    pub fn has_read(&self, p: &Path) -> bool {
        let key = normalize_path(p);
        self.read_seen
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&key)
    }

    /// Gate an edit of `p`: `Err` when reads are required and `p` has
    /// not been marked read.
    pub fn check_edit(&self, p: &Path) -> Result<(), String> {
        if !self.require_read_before_edit || self.has_read(p) {
            Ok(())
        } else {
            Err("read file before editing it".to_string())
        }
    }
}

/// Tool bridge: empty on purpose. `tools.rs` owns `read_file` /
/// `write_file` / `edit_file`; this module is the backend seam those
/// arms adopt during integration (see module docs).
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

    fn temp_root(tag: &str) -> PathBuf {
        let root =
            std::env::temp_dir().join(format!("agent0-fs-{tag}-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&root).expect("create temp root");
        root
    }

    #[test]
    fn normalize_path_collapses_dot_segments_lexically() {
        assert_eq!(
            normalize_path(Path::new("/a/b/../c/./d")),
            PathBuf::from("/a/c/d")
        );
        assert_eq!(
            normalize_path(Path::new("/../evil")),
            PathBuf::from("/evil")
        );
    }

    #[test]
    fn fs_target_resolves_against_cwd() {
        let t = FsTarget::from_cwd(Path::new("/ws"), "src/main.rs");
        assert_eq!(t.display_path, "src/main.rs");
        assert_eq!(t.abs_path, PathBuf::from("/ws/src/main.rs"));
        let abs = FsTarget::new(Path::new("/ws"), "/etc/hosts");
        assert_eq!(abs.abs_path, PathBuf::from("/etc/hosts"));
        let from_abs = FsTarget::from_abs(Path::new("/ws/x"));
        assert_eq!(from_abs.display_path, "/ws/x");
    }

    #[tokio::test]
    async fn local_fs_write_read_list_stat() {
        let root = temp_root("local");
        let fs = LocalFs;
        let t = FsTarget::from_cwd(&root, "sub/hello.txt");
        assert!(!fs.stat_exists(&t));
        fs.write(&t, "hello fs")
            .await
            .expect("write creates parents");
        assert!(fs.stat_exists(&t));
        assert_eq!(fs.read(&t).await.expect("read back"), "hello fs");

        let dir = FsTarget::from_cwd(&root, "sub");
        let entries = fs.list(&dir, 10).await.expect("list sub");
        assert_eq!(entries.len(), 1, "entries: {entries:?}");
        assert!(entries[0].contains("hello.txt"), "entries: {entries:?}");
        let capped = fs.list(&dir, 0).await.expect("list uncapped");
        assert_eq!(capped.len(), 1, "max=0 must mean no cap: {capped:?}");

        let _ = tokio::fs::remove_dir_all(&root).await;
    }

    #[tokio::test]
    async fn sandbox_fs_read_only_denies_write_but_reads() {
        let root = temp_root("readonly");
        let ws = root.join("ws");
        tokio::fs::create_dir_all(&ws).await.expect("ws dir");
        let seed = FsTarget::from_cwd(&ws, "seed.txt");
        LocalFs.write(&seed, "seed").await.expect("seed write");

        let fs = SandboxFs::new(SandboxMode::ReadOnly, ws.clone());
        assert_eq!(
            fs.read(&seed).await.expect("read allowed in read-only"),
            "seed"
        );
        let target = FsTarget::from_cwd(&ws, "new.txt");
        let err = fs
            .write(&target, "nope")
            .await
            .expect_err("read-only write must be denied");
        assert_eq!(err, "read-only sandbox: write denied");
        assert!(
            !fs.stat_exists(&target),
            "denied write must not create the file"
        );

        let _ = tokio::fs::remove_dir_all(&root).await;
    }

    #[tokio::test]
    async fn sandbox_fs_workspace_write_denies_escape_allows_inside() {
        let root = temp_root("workspace");
        let ws = root.join("ws");
        tokio::fs::create_dir_all(&ws).await.expect("ws dir");
        let fs = SandboxFs::new(SandboxMode::WorkspaceWrite, ws.clone());

        let escape = FsTarget::from_cwd(&ws, "../evil.txt");
        let err = fs
            .write(&escape, "evil")
            .await
            .expect_err("write escaping the workspace must be denied");
        assert!(
            err.contains("outside workspace"),
            "unexpected denial message: {err}"
        );
        assert!(
            !root.join("evil.txt").exists(),
            "escaped write must not create the file"
        );

        let inside = FsTarget::from_cwd(&ws, "nested/ok.txt");
        fs.write(&inside, "ok").await.expect("inside write allowed");
        assert_eq!(fs.read(&inside).await.expect("read back"), "ok");
        assert!(fs.stat_exists(&inside));

        let _ = tokio::fs::remove_dir_all(&root).await;
    }

    #[test]
    fn observation_policy_default_allows_strict_requires_read() {
        let p = PathBuf::from("/ws/src/main.rs");
        // dsh shipped the policy disabled: default never blocks.
        let lax = ObservationPolicy::new();
        assert!(!lax.require_read_before_edit);
        lax.check_edit(&p).expect("default policy allows edit");

        let strict = ObservationPolicy::strict();
        assert!(strict.require_read_before_edit);
        let err = strict
            .check_edit(&p)
            .expect_err("strict policy must deny edit before read");
        assert_eq!(err, "read file before editing it");

        strict.mark_read(p.clone());
        strict.check_edit(&p).expect("allowed after mark_read");

        // Lexical variants of the same path count as the same read.
        let dotted = PathBuf::from("/ws/./src/main.rs");
        assert!(strict.has_read(&dotted));
        strict.check_edit(&dotted).expect("normalized path matches");
    }
}
