//! Content-addressed durable attachment store (dsh attachments seam).
//!
//! Blobs live at `state_dir()/attachments/<xx>/<sha256>.<ext>` where
//! `<xx>` is the first two hex chars of the content sha256. An index at
//! `state_dir()/attachments/index.json` maps `{sha: {path, mime, bytes}}`
//! and is updated atomically on every store; loads resolve via the index
//! (with a prefix-scan fallback). Storing identical bytes is a dedup
//! no-op for the blob itself.

use crate::agent::Runner;
use crate::config::state_dir;
use crate::provider::{ToolCall, ToolDef};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AttachmentRef {
    pub sha256: String,
    pub path: String,
    pub mime: String,
    pub bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct IndexEntry {
    path: String,
    mime: String,
    bytes: usize,
}

fn attachments_root() -> PathBuf {
    state_dir().join("attachments")
}

fn index_path(root: &Path) -> PathBuf {
    root.join("index.json")
}

fn load_index_at(root: &Path) -> BTreeMap<String, IndexEntry> {
    match std::fs::read_to_string(index_path(root)) {
        Ok(s) => serde_json::from_str(&s).unwrap_or_default(),
        Err(_) => BTreeMap::new(),
    }
}

fn save_index_at(root: &Path, index: &BTreeMap<String, IndexEntry>) -> Result<(), String> {
    std::fs::create_dir_all(root)
        .map_err(|e| format!("create attachments dir {}: {e}", root.display()))?;
    let path = index_path(root);
    let tmp = path.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4().simple()));
    let body = serde_json::to_string_pretty(index).map_err(|e| e.to_string())?;
    std::fs::write(&tmp, body).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &path).map_err(|e| e.to_string())?;
    Ok(())
}

fn ext_for_mime(mime: &str) -> &'static str {
    match mime.trim().to_ascii_lowercase().as_str() {
        "image/png" => "png",
        "image/jpeg" => "jpg",
        "image/gif" => "gif",
        "image/webp" => "webp",
        _ => "bin",
    }
}

/// Guess a mime type from a file extension (`"png"`, `".JPG"`, ...).
pub fn mime_for_ext(ext: &str) -> &'static str {
    let norm = ext.trim().trim_start_matches('.').to_ascii_lowercase();
    match norm.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "svg" => "image/svg+xml",
        "bmp" => "image/bmp",
        "ico" => "image/x-icon",
        "tif" | "tiff" => "image/tiff",
        "avif" => "image/avif",
        _ => "application/octet-stream",
    }
}

pub(crate) fn store_bytes_at(
    root: &Path,
    bytes: &[u8],
    mime: &str,
) -> Result<AttachmentRef, String> {
    let digest = Sha256::digest(bytes);
    let sha256: String = digest.iter().map(|b| format!("{:02x}", *b)).collect();
    let prefix = sha256.get(..2).unwrap_or("").to_string();
    let mime_norm = {
        let m = mime.trim().to_ascii_lowercase();
        if m.is_empty() {
            "application/octet-stream".to_string()
        } else {
            m
        }
    };
    let ext = ext_for_mime(&mime_norm);
    let dir = root.join(&prefix);
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("create attachment dir {}: {e}", dir.display()))?;
    let dest = dir.join(format!("{sha256}.{ext}"));
    if !dest.exists() {
        let tmp = dir.join(format!(".{sha256}.{}.tmp", uuid::Uuid::new_v4().simple()));
        std::fs::write(&tmp, bytes)
            .map_err(|e| format!("write attachment {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, &dest).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!(
                "rename attachment {} -> {}: {e}",
                tmp.display(),
                dest.display()
            )
        })?;
    }
    let attachment = AttachmentRef {
        sha256: sha256.clone(),
        path: dest.to_string_lossy().into_owned(),
        mime: mime_norm.clone(),
        bytes: bytes.len(),
    };
    let mut index = load_index_at(root);
    index.insert(
        sha256,
        IndexEntry {
            path: attachment.path.clone(),
            mime: mime_norm,
            bytes: bytes.len(),
        },
    );
    save_index_at(root, &index)?;
    Ok(attachment)
}

pub fn store_bytes(bytes: &[u8], mime: &str) -> Result<AttachmentRef, String> {
    store_bytes_at(&attachments_root(), bytes, mime)
}

pub(crate) fn store_file_at(root: &Path, path: &Path) -> Result<AttachmentRef, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    store_bytes_at(root, &bytes, mime_for_ext(ext))
}

pub fn store_file(path: &Path) -> Result<AttachmentRef, String> {
    store_file_at(&attachments_root(), path)
}

pub(crate) fn load_bytes_at(root: &Path, sha256: &str) -> Result<Vec<u8>, String> {
    let sha = sha256.trim();
    if sha.is_empty() {
        return Err("sha256 empty".to_string());
    }
    let index = load_index_at(root);
    if let Some(entry) = index.get(sha) {
        let direct = PathBuf::from(&entry.path);
        let resolved = if direct.is_absolute() || direct.exists() {
            direct
        } else {
            root.join(&entry.path)
        };
        return std::fs::read(&resolved)
            .map_err(|e| format!("read attachment {}: {e}", resolved.display()));
    }
    // Fallback: scan the two-char prefix bucket for `<sha>.<ext>`.
    if let Some(prefix) = sha.get(..2) {
        let dir = root.join(prefix);
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if name == sha || name.starts_with(&format!("{sha}.")) {
                    return std::fs::read(entry.path())
                        .map_err(|e| format!("read attachment {}: {e}", entry.path().display()));
                }
            }
        }
    }
    Err(format!("attachment not found: {sha}"))
}

pub fn load_bytes(sha256: &str) -> Result<Vec<u8>, String> {
    load_bytes_at(&attachments_root(), sha256)
}

// ---------------- Tool bridge ----------------

pub const REASON_TOOLS: &[&str] = &["read_image"];

fn reason_prop() -> Value {
    json!({"type":"string","description":"REQUIRED non-empty: brief decision rationale for this call, or \"nan\"/\"none\" to explicitly acknowledge a trivial/routine action. Empty/missing reason is rejected."})
}

pub fn tool_definitions() -> Vec<ToolDef> {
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

    vec![exec(
        "read_image",
        "Register an image file in the durable content-addressed attachment store (sha256-indexed). Vision input to the provider is not wired in this build; the returned text carries the stored file path.",
        p(&[("path", s("Image file path (relative to the agent working directory)"))]),
        &["path"],
    )]
}

/// Returns `Some(text)` for the read_image tool, `None` for anything else.
pub async fn execute(runner: &Runner, call: &ToolCall) -> Option<String> {
    let args = &call.arguments;
    match call.name.as_str() {
        "read_image" => {
            let raw = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
            if raw.trim().is_empty() {
                return Some("ERROR: read_image requires non-empty path".to_string());
            }
            let p = PathBuf::from(raw);
            let full = if p.is_absolute() {
                p
            } else {
                runner.cwd.join(p)
            };
            Some(match store_file(&full) {
                Ok(r) => format!(
                    "image registered sha256={} mime={} bytes={} path={} (binary image attachment recorded; vision input to provider is not wired in this build — refer to the file path)",
                    r.sha256, r.mime, r.bytes, r.path
                ),
                Err(e) => format!("ERROR: {e}"),
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root() -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "agent0-attachment-test-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn cleanup(dir: &Path) {
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn mime_for_ext_mapping() {
        assert_eq!(mime_for_ext("png"), "image/png");
        assert_eq!(mime_for_ext(".png"), "image/png");
        assert_eq!(mime_for_ext("JPG"), "image/jpeg");
        assert_eq!(mime_for_ext("jpeg"), "image/jpeg");
        assert_eq!(mime_for_ext(".WebP"), "image/webp");
        assert_eq!(mime_for_ext("gif"), "image/gif");
        assert_eq!(mime_for_ext("txt"), "application/octet-stream");
        assert_eq!(mime_for_ext(""), "application/octet-stream");
    }

    #[test]
    fn store_bytes_dedup_same_content() {
        let root = temp_root();
        let data: &[u8] = b"fake png bytes";
        let a = store_bytes_at(&root, data, "image/png").unwrap();
        assert_eq!(a.sha256.len(), 64);
        assert_eq!(a.bytes, data.len());
        assert_eq!(a.mime, "image/png");
        assert!(a.path.ends_with(".png"), "path: {}", a.path);
        let prefix_dir = root.join(&a.sha256[..2]);
        assert_eq!(Path::new(&a.path).parent(), Some(prefix_dir.as_path()));
        assert!(Path::new(&a.path).exists());

        let b = store_bytes_at(&root, data, "image/png").unwrap();
        assert_eq!(a, b);

        let c = store_bytes_at(&root, b"different bytes", "image/png").unwrap();
        assert_ne!(a.sha256, c.sha256);
        assert_ne!(a.path, c.path);

        assert_eq!(load_bytes_at(&root, &a.sha256).unwrap(), data);
        cleanup(&root);
    }

    #[test]
    fn index_roundtrip_and_store_file() {
        let root = temp_root();
        let stored = store_bytes_at(&root, b"webp bytes here", "image/webp").unwrap();
        assert!(stored.path.ends_with(".webp"), "path: {}", stored.path);
        let index_text = std::fs::read_to_string(root.join("index.json")).unwrap();
        let v: Value = serde_json::from_str(&index_text).unwrap();
        let entry = &v[stored.sha256.as_str()];
        assert_eq!(entry["mime"], "image/webp");
        assert_eq!(entry["bytes"].as_u64(), Some(15));
        assert_eq!(entry["path"].as_str(), Some(stored.path.as_str()));
        assert_eq!(
            load_bytes_at(&root, &stored.sha256).unwrap(),
            b"webp bytes here"
        );

        // store_file: mime guessed from extension, blob deduped by content.
        let src = root.join("photo.jpeg");
        std::fs::write(&src, b"jpeg-ish bytes").unwrap();
        let from_file = store_file_at(&root, &src).unwrap();
        assert_eq!(from_file.mime, "image/jpeg");
        assert!(from_file.path.ends_with(".jpg"), "path: {}", from_file.path);
        assert_eq!(
            load_bytes_at(&root, &from_file.sha256).unwrap(),
            b"jpeg-ish bytes"
        );

        assert!(load_bytes_at(&root, "deadbeef").is_err());
        cleanup(&root);
    }
}
