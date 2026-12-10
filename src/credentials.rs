//! Credential reference store — the dsh credentials seam.
//!
//! Config never embeds secrets. Instead it holds a `CredentialRef` — a
//! brand carrying an environment-variable name (e.g. `DEEPSEEK_API_KEY`).
//! Resolution layers, highest priority first:
//!
//! 1. the managed file (`state_dir()/credentials.json`, 0600, atomic
//!    tmp+rename; a JSON object mapping ref name → value), then
//! 2. the environment variable of that name (only if non-empty).
//!
//! `describe` reports whether a credential is configured and from which
//! layer — it never returns (or logs) the value itself.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// A credential reference: the name of an environment variable, branded so
/// it cannot be confused with a raw secret value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CredentialRef(pub String);

impl CredentialRef {
    pub fn new(s: &str) -> Self {
        Self(s.to_string())
    }

    pub fn name(&self) -> &str {
        &self.0
    }
}

/// Non-secret metadata about a credential. Deliberately has no value field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CredentialDescription {
    pub configured: bool,
    pub source: Option<String>,
    pub writable: bool,
}

pub struct CredentialStore {
    path: PathBuf,
}

impl CredentialStore {
    /// Store at `state_dir()/credentials.json`.
    pub fn load() -> Self {
        Self::load_at(crate::config::state_dir().join("credentials.json"))
    }

    /// Store at an explicit path (tests).
    pub fn load_at(path: PathBuf) -> Self {
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// File value wins; else the env var named by the ref (non-empty only).
    pub fn resolve(&self, r: &CredentialRef) -> Option<String> {
        if let Some(v) = self.read_map().get(r.name()).filter(|v| !v.is_empty()) {
            return Some(v.clone());
        }
        std::env::var(r.name()).ok().filter(|v| !v.is_empty())
    }

    /// Whether the credential is configured, and where from
    /// (`"file"` / `"env"` / `None`). Never exposes the value.
    pub fn describe(&self, r: &CredentialRef) -> CredentialDescription {
        let (configured, source) = if self.read_map().get(r.name()).is_some_and(|v| !v.is_empty()) {
            (true, Some("file".to_string()))
        } else if std::env::var(r.name()).is_ok_and(|v| !v.is_empty()) {
            (true, Some("env".to_string()))
        } else {
            (false, None)
        };
        CredentialDescription {
            configured,
            source,
            writable: true,
        }
    }

    /// Write `value` into the managed file (0600, atomic). An empty value
    /// is stored but treated as absent by `resolve`/`describe`.
    pub fn set(&mut self, r: &CredentialRef, value: &str) -> Result<(), String> {
        let mut map = self.read_map();
        map.insert(r.name().to_string(), value.to_string());
        write_map(&self.path, &map)
    }

    /// Remove the ref from the managed file (env layer then applies).
    /// Idempotent: deleting an absent ref succeeds.
    pub fn delete(&mut self, r: &CredentialRef) -> Result<(), String> {
        let mut map = self.read_map();
        map.remove(r.name());
        write_map(&self.path, &map)
    }

    fn read_map(&self) -> HashMap<String, String> {
        read_map(&self.path)
    }
}

fn read_map(path: &Path) -> HashMap<String, String> {
    let body = match std::fs::read_to_string(path) {
        Ok(b) => b,
        Err(_) => return HashMap::new(),
    };
    match serde_json::from_str::<serde_json::Value>(&body) {
        Ok(serde_json::Value::Object(obj)) => obj
            .into_iter()
            .filter_map(|(k, v)| v.as_str().map(|s| (k, s.to_string())))
            .collect(),
        Ok(_) => {
            crate::elog!(
                "credentials: {} is not a JSON object; ignoring",
                path.display()
            );
            HashMap::new()
        }
        Err(e) => {
            crate::elog!("credentials: corrupt {} ({e}); ignoring", path.display());
            HashMap::new()
        }
    }
}

fn write_map(path: &Path, map: &HashMap<String, String>) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }
    let tmp = path.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4().simple()));
    let body =
        serde_json::to_string_pretty(map).map_err(|e| format!("serialize credentials: {e}"))?;
    std::fs::write(&tmp, &body).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
    }
    std::fs::rename(&tmp, path)
        .map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_path() -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "agent0-credentials-test-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("credentials.json")
    }

    fn unique_env_name() -> String {
        format!(
            "AGENT0_S4_CRED_{}",
            uuid::Uuid::new_v4().simple().to_string().to_uppercase()
        )
    }

    #[test]
    fn file_beats_env_and_delete_falls_back() {
        let name = unique_env_name();
        std::env::set_var(&name, "env-value");
        let r = CredentialRef::new(&name);
        let mut store = CredentialStore::load_at(test_path());

        // Env only.
        assert_eq!(store.resolve(&r).as_deref(), Some("env-value"));
        let d = store.describe(&r);
        assert!(d.configured && d.source.as_deref() == Some("env") && d.writable);

        // File overrides env.
        store.set(&r, "file-value").unwrap();
        assert_eq!(store.resolve(&r).as_deref(), Some("file-value"));
        let d = store.describe(&r);
        assert!(d.configured && d.source.as_deref() == Some("file"));

        // Delete → env applies again.
        store.delete(&r).unwrap();
        assert_eq!(store.resolve(&r).as_deref(), Some("env-value"));

        std::env::remove_var(&name);
        assert_eq!(store.resolve(&r), None);
        let d = store.describe(&r);
        assert!(!d.configured && d.source.is_none());
    }

    #[test]
    fn describe_never_leaks_value() {
        let name = unique_env_name();
        let secret = "sk-super-secret-value";
        let r = CredentialRef::new(&name);
        let mut store = CredentialStore::load_at(test_path());
        store.set(&r, secret).unwrap();
        let d = store.describe(&r);
        let rendered = format!("{d:?}");
        assert!(!rendered.contains(secret), "describe leaked: {rendered}");
        assert_eq!(store.resolve(&r).as_deref(), Some(secret)); // sanity: it is stored
        std::env::remove_var(&name);
    }

    #[test]
    fn roundtrip_through_fresh_store() {
        let path = test_path();
        let name = unique_env_name();
        let r = CredentialRef::new(&name);
        let mut store = CredentialStore::load_at(path.clone());
        store.set(&r, "roundtrip-value").unwrap();

        let fresh = CredentialStore::load_at(path);
        assert_eq!(fresh.resolve(&r).as_deref(), Some("roundtrip-value"));
        assert_eq!(fresh.describe(&r).source.as_deref(), Some("file"));
        std::env::remove_var(&name);
    }

    #[test]
    fn empty_env_var_counts_as_unconfigured() {
        let name = unique_env_name();
        std::env::set_var(&name, "");
        let r = CredentialRef::new(&name);
        let store = CredentialStore::load_at(test_path());
        assert_eq!(store.resolve(&r), None);
        assert!(!store.describe(&r).configured);
        std::env::remove_var(&name);
    }
}
