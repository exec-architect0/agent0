//! Settings document store — the dsh settings-service seam.
//!
//! A single JSON document at `state_dir()/settings.json` (0600, atomic
//! tmp+rename, same pattern as `config.rs`), accessed by dotted paths
//! (`"tui.theme"`, `"providers.deepseek.model"`). Writes are guarded by a
//! monotonically increasing in-memory `revision`: `replace`/`mutate`
//! require the caller's expected revision and refuse stale ones, so two
//! writers cannot silently clobber each other. `mutate` sets one dotted
//! path (creating intermediate objects) and preserves every other key —
//! including secrets stored in sibling keys.
//!
//! The on-disk file is the plain settings document; `revision` is runtime
//! state and restarts at 0 on load.

use serde_json::{Map, Value};
use std::path::{Path, PathBuf};

pub struct SettingsStore {
    path: PathBuf,
    doc: Value,
    revision: u64,
}

impl SettingsStore {
    /// Load from `state_dir()/settings.json`.
    pub fn load() -> Self {
        Self::load_at(crate::config::state_dir().join("settings.json"))
    }

    /// Load from an explicit path (tests). Missing or corrupt files start
    /// as an empty document at revision 0 (corruption warns on stderr).
    pub fn load_at(path: PathBuf) -> Self {
        let mut doc = Value::Object(Map::new());
        match std::fs::read_to_string(&path) {
            Ok(body) => match serde_json::from_str::<Value>(&body) {
                Ok(v) if v.is_object() => doc = v,
                Ok(_) => {
                    eprintln!(
                        "settings: {} is not a JSON object; starting empty",
                        path.display()
                    );
                }
                Err(e) => {
                    eprintln!("settings: corrupt {} ({e}); starting empty", path.display());
                }
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                eprintln!(
                    "settings: cannot read {} ({e}); starting empty",
                    path.display()
                );
            }
        }
        Self {
            path,
            doc,
            revision: 0,
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn doc(&self) -> &Value {
        &self.doc
    }

    /// Value at a dotted path (`"a.b.c"`), cloned. `None` if any segment
    /// is missing or not an object.
    pub fn get(&self, path: &str) -> Option<Value> {
        let mut cur = &self.doc;
        for part in path.split('.') {
            cur = cur.get(part)?;
        }
        Some(cur.clone())
    }

    /// Shallow-merge a JSON object patch into the top level, bump the
    /// revision, and persist.
    pub fn update(&mut self, patch: Value) -> Result<(), String> {
        let patch_obj = patch
            .as_object()
            .ok_or_else(|| "settings patch must be a JSON object".to_string())?
            .clone();
        let mut doc = self.doc.clone();
        let obj = doc
            .as_object_mut()
            .expect("doc is an object (normalized at load)");
        for (k, v) in patch_obj {
            obj.insert(k, v);
        }
        self.commit(doc)
    }

    /// Replace the whole document, refusing a stale `expected_revision`.
    pub fn replace(&mut self, doc: Value, expected_revision: u64) -> Result<(), String> {
        self.check_revision(expected_revision)?;
        if !doc.is_object() {
            return Err("settings document must be a JSON object".to_string());
        }
        self.commit(doc)
    }

    /// Set one dotted path (creating intermediate objects), preserving all
    /// other keys. Refuses a stale `expected_revision`.
    pub fn mutate(
        &mut self,
        path: &str,
        value: Value,
        expected_revision: u64,
    ) -> Result<(), String> {
        self.check_revision(expected_revision)?;
        let mut doc = self.doc.clone();
        set_dotted(&mut doc, path, value)?;
        self.commit(doc)
    }

    fn check_revision(&self, expected: u64) -> Result<(), String> {
        if expected != self.revision {
            return Err(format!(
                "stale settings revision: expected {expected}, current {}",
                self.revision
            ));
        }
        Ok(())
    }

    /// Swap in `doc`, bump revision, persist; roll both back on save error.
    fn commit(&mut self, doc: Value) -> Result<(), String> {
        let old_doc = std::mem::replace(&mut self.doc, doc);
        let old_revision = self.revision;
        self.revision += 1;
        match self.save() {
            Ok(()) => Ok(()),
            Err(e) => {
                self.doc = old_doc;
                self.revision = old_revision;
                Err(e)
            }
        }
    }

    fn save(&self) -> Result<(), String> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create {}: {e}", parent.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
            }
        }
        let tmp = self
            .path
            .with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4().simple()));
        let body = serde_json::to_string_pretty(&self.doc)
            .map_err(|e| format!("serialize settings: {e}"))?;
        std::fs::write(&tmp, &body).map_err(|e| format!("write {}: {e}", tmp.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
        }
        std::fs::rename(&tmp, &self.path)
            .map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), self.path.display()))?;
        Ok(())
    }
}

fn set_dotted(doc: &mut Value, path: &str, value: Value) -> Result<(), String> {
    let parts: Vec<&str> = path.split('.').collect();
    if parts.iter().any(|p| p.is_empty()) {
        return Err(format!("invalid settings path '{path}'"));
    }
    let mut cur = doc;
    for part in &parts[..parts.len() - 1] {
        let obj = cur
            .as_object_mut()
            .ok_or_else(|| format!("settings path '{path}': not an object"))?;
        let next = obj
            .entry(part.to_string())
            .or_insert_with(|| Value::Object(Map::new()));
        if !next.is_object() {
            return Err(format!(
                "settings path '{path}': segment '{part}' is not an object"
            ));
        }
        cur = next;
    }
    let last = parts[parts.len() - 1];
    cur.as_object_mut()
        .ok_or_else(|| format!("settings path '{path}': not an object"))?
        .insert(last.to_string(), value);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn test_path() -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "agent0-settings-test-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("settings.json")
    }

    #[test]
    fn update_shallow_merges_top_level() {
        let mut s = SettingsStore::load_at(test_path());
        s.update(json!({"a": 1, "nested": {"x": 1}})).unwrap();
        assert_eq!(s.revision(), 1);
        s.update(json!({"b": 2, "nested": {"y": 2}})).unwrap();
        assert_eq!(s.revision(), 2);
        assert_eq!(s.get("a"), Some(json!(1)));
        assert_eq!(s.get("b"), Some(json!(2)));
        // Shallow: top-level key replaced wholesale, not deep-merged.
        assert_eq!(s.get("nested"), Some(json!({"y": 2})));
        assert!(s.update(json!([1, 2])).is_err());
    }

    #[test]
    fn mutate_dotted_creates_objects_and_preserves_siblings() {
        let mut s = SettingsStore::load_at(test_path());
        s.update(json!({"provider": {"api_key": "sk-secret", "model": "m1"}}))
            .unwrap();
        let rev = s.revision();
        s.mutate("provider.model", json!("m2"), rev).unwrap();
        assert_eq!(s.get("provider.model"), Some(json!("m2")));
        assert_eq!(s.get("provider.api_key"), Some(json!("sk-secret")));
        // Deep path creation.
        let rev = s.revision();
        s.mutate("tui.theme.name", json!("dark"), rev).unwrap();
        assert_eq!(s.get("tui.theme.name"), Some(json!("dark")));
        assert_eq!(s.get("provider.api_key"), Some(json!("sk-secret")));
        // Non-object intermediate segment errors.
        let rev = s.revision();
        assert!(s.mutate("provider.model.sub", json!(1), rev).is_err());
    }

    #[test]
    fn stale_revision_is_refused() {
        let mut s = SettingsStore::load_at(test_path());
        s.update(json!({"a": 1})).unwrap();
        let rev = s.revision();
        s.mutate("a", json!(2), rev).unwrap();
        // rev is now stale.
        assert!(s.replace(json!({"a": 3}), rev).is_err());
        assert!(s.mutate("a", json!(3), rev).is_err());
        assert_eq!(s.get("a"), Some(json!(2)));
        // Current revision works.
        s.replace(json!({"a": 4}), s.revision()).unwrap();
        assert_eq!(s.get("a"), Some(json!(4)));
    }

    #[test]
    fn save_load_roundtrip() {
        let path = test_path();
        let mut s = SettingsStore::load_at(path.clone());
        s.update(json!({"ui": {"theme": "dark"}, "n": 42})).unwrap();
        let rev = s.revision();
        s.mutate("ui.font_size", json!(14), rev).unwrap();

        let reloaded = SettingsStore::load_at(path);
        assert_eq!(reloaded.doc(), s.doc());
        assert_eq!(reloaded.get("ui.theme"), Some(json!("dark")));
        assert_eq!(reloaded.get("ui.font_size"), Some(json!(14)));
        assert_eq!(reloaded.get("n"), Some(json!(42)));
    }

    #[test]
    fn missing_and_corrupt_start_empty() {
        let missing = test_path();
        let s = SettingsStore::load_at(missing);
        assert_eq!(s.doc(), &json!({}));
        assert_eq!(s.revision(), 0);

        let corrupt = test_path();
        std::fs::write(&corrupt, "{not json").unwrap();
        let s = SettingsStore::load_at(corrupt);
        assert_eq!(s.doc(), &json!({}));
        assert_eq!(s.revision(), 0);
    }
}
