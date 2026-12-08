//! Spill store + size policy (dsh `ctx.spillStore` seam).
//!
//! Oversized text is written verbatim to a per-agent file under
//! `state_dir()/spill/<agent_id>/` and replaced, in the model-visible view,
//! by a head/marker/tail excerpt carrying a `spill:...` locator. The full
//! text remains recoverable via [`SpillStore::load`]; nothing here touches
//! the immutable raw log.

use crate::agent::Runner;
use crate::config::state_dir;
use crate::provider::{ToolCall, ToolDef};
use serde::Serialize;
use std::io::Write;
use std::path::PathBuf;

/// Reference to a spilled file.
#[derive(Debug, Clone, Serialize)]
pub struct SpillRef {
    pub path: String,
    pub locator: String,
    pub bytes: usize,
}

/// Directory-backed store for spilled (overflow) text.
#[derive(Debug, Clone)]
pub struct SpillStore {
    pub root: PathBuf,
}

impl Default for SpillStore {
    fn default() -> Self {
        Self::new()
    }
}

impl SpillStore {
    /// Store rooted at `state_dir()/spill`.
    pub fn new() -> Self {
        Self {
            root: state_dir().join("spill"),
        }
    }

    /// Store rooted at an explicit directory (tests / alternate homes).
    pub fn with_root(root: PathBuf) -> Self {
        Self { root }
    }

    /// Per-agent store: `state_dir()/spill/<agent_id>`.
    pub fn for_agent(agent_id: &str) -> Self {
        Self {
            root: state_dir()
                .join("spill")
                .join(sanitize_component(agent_id, "agent")),
        }
    }

    /// Write `text` to a fresh `<uuid8>-<sanitized name>` file in the store
    /// root and return its [`SpillRef`] (locator `spill:<path> (<n> bytes)`).
    pub fn save_text(&self, suggested_name: &str, text: &str) -> Result<SpillRef, String> {
        let name = sanitize_name(suggested_name);
        std::fs::create_dir_all(&self.root)
            .map_err(|e| format!("create spill dir {}: {e}", self.root.display()))?;
        for _ in 0..16 {
            let path = self.root.join(format!("{}-{name}", uuid8()));
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(mut file) => {
                    file.write_all(text.as_bytes())
                        .map_err(|e| format!("write spill {}: {e}", path.display()))?;
                    let path_string = path.to_string_lossy().into_owned();
                    let bytes = text.len();
                    let locator = format!("spill:{path_string} ({bytes} bytes)");
                    return Ok(SpillRef {
                        path: path_string,
                        locator,
                        bytes,
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("create spill file {}: {e}", path.display())),
            }
        }
        Err(format!(
            "could not allocate a unique spill filename in {}",
            self.root.display()
        ))
    }

    /// Load spilled text by full path, by locator (`spill:<path> (N bytes)`),
    /// by the path suffix after `spill:`, or by bare file name in this store.
    pub fn load(&self, locator: &str) -> Result<String, String> {
        let raw = locator.trim();
        let mut p = raw.strip_prefix("spill:").unwrap_or(raw).trim().to_string();
        if p.is_empty() {
            return Err("spill load: empty locator".to_string());
        }
        if p.ends_with(')') {
            if let Some(idx) = p.rfind(" (") {
                if p[idx + 1..].ends_with("bytes)") {
                    p.truncate(idx);
                    p = p.trim_end().to_string();
                }
            }
        }
        let direct = PathBuf::from(&p);
        let path = if direct.is_absolute() {
            direct
        } else {
            let in_root = self.root.join(&p);
            if in_root.exists() {
                in_root
            } else {
                direct
            }
        };
        std::fs::read_to_string(&path)
            .map_err(|e| format!("spill load failed for {}: {e}", path.display()))
    }
}

/// Keep only `[A-Za-z0-9._-]` (drop everything else), strip leading/
/// trailing dots, and fall back to `output.txt` when nothing usable remains.
pub fn sanitize_name(suggested_name: &str) -> String {
    sanitize_component(suggested_name, "output.txt")
}

fn sanitize_component(raw: &str, fallback: &str) -> String {
    let mapped: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
        .collect();
    let trimmed = mapped.trim_matches('.');
    let mut sanitized = if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    };
    if sanitized.chars().count() > 80 {
        sanitized = sanitized.chars().take(80).collect();
    }
    if sanitized.is_empty() || sanitized == "." || sanitized == ".." {
        fallback.to_string()
    } else {
        sanitized
    }
}

fn uuid8() -> String {
    let u = uuid::Uuid::new_v4().simple().to_string();
    u.get(..8).unwrap_or(&u).to_string()
}

/// Size policy: return `text` unchanged when it fits `cap_chars` (chars);
/// otherwise spill the full text and return head (`cap/2`) + marker +
/// tail (`cap/4`). On spill failure, still return head/tail with a marker
/// noting the failure instead of the full text.
pub fn apply_policy(
    text: &str,
    cap_chars: usize,
    store: &SpillStore,
    suggested_name: &str,
) -> String {
    let total = text.chars().count();
    if total <= cap_chars {
        return text.to_string();
    }
    let head: String = text.chars().take(cap_chars / 2).collect();
    let tail_len = cap_chars / 4;
    let tail: String = text.chars().skip(total.saturating_sub(tail_len)).collect();
    match store.save_text(suggested_name, text) {
        Ok(spilled) => {
            format!(
                "{head}\n…[spilled {} bytes to {}; use raw_log_read/spill load for full text]\n{tail}",
                spilled.bytes, spilled.locator
            )
        }
        Err(e) => format!("{head}\n…[spill failed: {e}]\n{tail}"),
    }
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
    use std::path::Path;

    fn temp_store() -> (SpillStore, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "agent0-spill-test-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        (SpillStore::with_root(dir.clone()), dir)
    }

    fn cleanup(dir: &Path) {
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn save_load_roundtrip_and_locator_format() {
        let (store, dir) = temp_store();
        let text = "hello spill\nsecond line";
        let saved = store.save_text("out put?.txt", text).expect("save");
        assert_eq!(saved.bytes, text.len());
        assert_eq!(
            saved.locator,
            format!("spill:{} ({} bytes)", saved.path, saved.bytes)
        );
        assert!(saved.locator.starts_with("spill:"));
        assert!(saved.locator.ends_with("bytes)"));
        assert!(Path::new(&saved.path).exists());
        // Sanitized: no spaces / '?' survive into the file name.
        let file_name = Path::new(&saved.path)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        assert!(!file_name.contains(' '));
        assert!(!file_name.contains('?'));
        assert!(file_name.ends_with("-output.txt"), "name: {file_name}");

        assert_eq!(store.load(&saved.locator).expect("load locator"), text);
        assert_eq!(store.load(&saved.path).expect("load path"), text);
        assert_eq!(store.load(&file_name).expect("load bare name"), text);
        cleanup(&dir);
    }

    #[test]
    fn sanitize_fallback_name() {
        assert_eq!(sanitize_name("///"), "output.txt");
        assert_eq!(sanitize_name(""), "output.txt");
        assert_eq!(sanitize_name(".."), "output.txt");
        assert_eq!(sanitize_name("a/b:c d.txt"), "abcd.txt");
        let (store, dir) = temp_store();
        let saved = store.save_text("///", "x").expect("save fallback");
        assert!(saved.path.ends_with("-output.txt"), "path: {}", saved.path);
        cleanup(&dir);
    }

    #[test]
    fn for_agent_root_shape() {
        let store = SpillStore::for_agent("agent-1");
        assert!(
            store.root.ends_with("agent-1"),
            "root: {}",
            store.root.display()
        );
        assert_eq!(
            store
                .root
                .parent()
                .and_then(|p| p.file_name())
                .map(|n| n.to_string_lossy().into_owned()),
            Some("spill".to_string())
        );
    }

    #[test]
    fn apply_policy_under_cap_unchanged() {
        let (store, dir) = temp_store();
        let text = "short text";
        assert_eq!(apply_policy(text, 100, &store, "x.txt"), text);
        assert_eq!(
            apply_policy(text, text.chars().count(), &store, "x.txt"),
            text
        );
        cleanup(&dir);
    }

    #[test]
    fn apply_policy_over_cap_spills_with_head_and_tail() {
        let (store, dir) = temp_store();
        let text = format!("{}MIDDLE{}", "h".repeat(60), "t".repeat(60));
        let out = apply_policy(&text, 100, &store, "big.txt");
        // Head: first cap/2 chars; tail: last cap/4 chars.
        assert!(out.starts_with(&"h".repeat(50)), "head missing: {out}");
        assert!(out.ends_with(&"t".repeat(25)), "tail missing: {out}");
        assert!(out.contains("spilled"), "marker missing: {out}");
        assert!(out.contains("spill:"), "locator missing: {out}");
        assert!(out.contains("use raw_log_read/spill load for full text"));
        assert!(
            out.contains(&format!("\n…[spilled {} bytes to spill:", text.len())),
            "exact marker shape missing: {out}"
        );
        // The full original text is recoverable from the spilled file.
        let mut found: Option<String> = None;
        if let Ok(entries) = std::fs::read_dir(&store.root) {
            for entry in entries.flatten() {
                if let Ok(content) = std::fs::read_to_string(entry.path()) {
                    found = Some(content);
                }
            }
        }
        assert_eq!(found.as_deref(), Some(text.as_str()));
        cleanup(&dir);
    }
}
