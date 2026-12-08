//! Persistent anonymous install identity (dsh anonymous-id seam).
//!
//! Get-or-create a random uuid stored at `state_dir()/identity.txt`.
//! Reads are trimmed; on first use the generated id is written back
//! (best-effort 0600 on unix) so later calls return the same stable id.
//! No tools: this module only participates in the uniform tool bridge
//! with an empty definition set.

use crate::agent::Runner;
use crate::config::state_dir;
use crate::provider::{ToolCall, ToolDef};
use std::path::{Path, PathBuf};

pub fn identity_path() -> PathBuf {
    state_dir().join("identity.txt")
}

pub fn anonymous_id() -> String {
    anonymous_id_at(&identity_path())
}

pub(crate) fn anonymous_id_at(path: &Path) -> String {
    if let Ok(existing) = std::fs::read_to_string(path) {
        let trimmed = existing.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    let id = uuid::Uuid::new_v4().to_string();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    if std::fs::write(path, &id).is_ok() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        }
    }
    id
}

// ---------------- Tool bridge (no tools; uniform contract) ----------------

pub const REASON_TOOLS: &[&str] = &[];

pub fn tool_definitions() -> Vec<ToolDef> {
    Vec::new()
}

pub async fn execute(_runner: &Runner, _call: &ToolCall) -> Option<String> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_identity_path() -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "agent0-identity-test-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        dir.join("identity.txt")
    }

    #[test]
    fn create_then_read_stable() {
        let path = temp_identity_path();
        let first = anonymous_id_at(&path);
        assert!(!first.is_empty());
        assert!(uuid::Uuid::parse_str(&first).is_ok(), "id: {first}");
        assert!(path.exists());
        let second = anonymous_id_at(&path);
        assert_eq!(first, second);
        let on_disk = std::fs::read_to_string(&path).unwrap();
        assert_eq!(on_disk.trim(), first);
        if let Some(parent) = path.parent() {
            let _ = std::fs::remove_dir_all(parent);
        }
    }

    #[test]
    fn trimmed_existing_returned_verbatim() {
        let path = temp_identity_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&path, "  abc-123\n").unwrap();
        assert_eq!(anonymous_id_at(&path), "abc-123");
        if let Some(parent) = path.parent() {
            let _ = std::fs::remove_dir_all(parent);
        }
    }
}
