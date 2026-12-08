//! Plugin manager (dsh plugin-manager seam).
//!
//! Plugins live per profile: `$AGENT0_HOME/profiles/<profile>/plugins/<name>/`.
//! A directory is a plugin when it contains `plugin.json`, or a `package.json`
//! with a `dsh` key, or a `package.json` carrying `name`/`version`/`description`.
//! Enabled/disabled overrides are kept in `profiles/<profile>/plugins.json`
//! (`{"<name>": {"enabled": bool}}`, written atomically); a manifest's
//! `agent0Enabled: false` is the default-disabled marker the overrides replace.
//!
//! Integration (main/tools wiring): add [`REASON_TOOLS`] to
//! `tools::REASON_REQUIRED`, spread [`tool_definitions`], route `plugin_manager`
//! calls to [`execute`] (returns `None` for other tool names). CLI candidates:
//! `agent0 plugin list|inspect|enable|disable|install-git|install-local|remove`.
//! The tool's `profile` parameter names a directory under `profiles/`
//! (default `"default"` when omitted).

use crate::agent::Runner;
use crate::provider::{ToolCall, ToolDef};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Tools defined by this module that require a non-empty `reason`.
pub const REASON_TOOLS: &[&str] = &["plugin_manager"];

/// One installed plugin, as discovered from its manifest directory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PluginEntry {
    pub name: String,
    pub version: String,
    pub description: String,
    pub enabled: bool,
    /// `dir` (discovered in place) | `git` (cloned) | `local` (copied in).
    pub source: String,
    pub path: String,
}

/// `$AGENT0_HOME/profiles/<profile>/plugins` for the real home dir.
pub fn plugins_dir(profile: &str) -> PathBuf {
    plugins_dir_at(&crate::config::home_dir(), profile)
}

/// Root-parameterised [`plugins_dir`] (test seam): `home` is the `AGENT0_HOME`
/// root, so the result is `home/profiles/<profile>/plugins`.
pub(crate) fn plugins_dir_at(home: &Path, profile: &str) -> PathBuf {
    home.join("profiles").join(profile).join("plugins")
}

fn profile_dir_at(home: &Path, profile: &str) -> PathBuf {
    home.join("profiles").join(profile)
}

fn state_path(home: &Path, profile: &str) -> PathBuf {
    profile_dir_at(home, profile).join("plugins.json")
}

/// A single path segment usable as a profile or plugin directory name.
fn valid_segment(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.starts_with('.')
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains('\0')
}

/// Plugin install names are slugs of `[a-z0-9-]` with at least one alnum.
fn valid_slug(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        && name.bytes().any(|b| b.is_ascii_alphanumeric())
}

fn str_field<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn enabled_from(v: &Value, nested: Option<&Value>) -> bool {
    if let Some(b) = v.get("agent0Enabled").and_then(Value::as_bool) {
        return b;
    }
    if let Some(n) = nested {
        if let Some(b) = n.get("agent0Enabled").and_then(Value::as_bool) {
            return b;
        }
    }
    if let Some(b) = v.get("enabled").and_then(Value::as_bool) {
        return b;
    }
    if let Some(n) = nested {
        if let Some(b) = n.get("enabled").and_then(Value::as_bool) {
            return b;
        }
    }
    true
}

fn entry_from_value(
    v: &Value,
    dir: &Path,
    source: &str,
    nested_key: Option<&str>,
) -> Option<PluginEntry> {
    let nested = nested_key.and_then(|k| v.get(k)).filter(|n| n.is_object());
    let dirname = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    let name = str_field(v, "name")
        .or_else(|| nested.and_then(|n| str_field(n, "name")))
        .map(str::to_string)
        .filter(|s| !s.is_empty())
        .unwrap_or(dirname);
    if name.is_empty() {
        return None;
    }
    let version = str_field(v, "version")
        .or_else(|| nested.and_then(|n| str_field(n, "version")))
        .unwrap_or("0.0.0")
        .to_string();
    let description = str_field(v, "description")
        .or_else(|| nested.and_then(|n| str_field(n, "description")))
        .unwrap_or("")
        .to_string();
    Some(PluginEntry {
        name,
        version,
        description,
        enabled: enabled_from(v, nested),
        source: source.to_string(),
        path: dir.display().to_string(),
    })
}

fn read_json_object(path: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(path).ok()?;
    let v: Value = serde_json::from_str(&text).ok()?;
    if v.is_object() {
        Some(v)
    } else {
        None
    }
}

/// Detect a plugin manifest in `dir`:
///
/// - `plugin.json` (object), or
/// - `package.json` containing a `dsh` key (fields may live under `dsh`), or
/// - `package.json` with a `name` (the `{name, version, description}` shape;
///   missing version/description default to `0.0.0`/`""`).
///
/// `enabled` defaults to true unless the manifest sets `agent0Enabled: false`
/// (a plain `enabled: false` is honoured too). Source is reported as `"dir"`.
pub fn read_manifest(dir: &Path) -> Option<PluginEntry> {
    if let Some(v) = read_json_object(&dir.join("plugin.json")) {
        return entry_from_value(&v, dir, "dir", None);
    }
    if let Some(v) = read_json_object(&dir.join("package.json")) {
        let qualifies = v.get("dsh").is_some()
            || str_field(&v, "name").is_some()
            || v.get("dsh").and_then(|d| str_field(d, "name")).is_some();
        if qualifies {
            return entry_from_value(&v, dir, "dir", Some("dsh"));
        }
    }
    None
}

#[derive(Serialize, Deserialize)]
struct EnabledState {
    enabled: bool,
}

/// Load the `{name: {"enabled": bool}}` overrides from `plugins.json`.
/// Also tolerates `{name: bool}`. Missing/unreadable file = no overrides.
fn load_enabled_map(home: &Path, profile: &str) -> BTreeMap<String, bool> {
    let mut out = BTreeMap::new();
    let Some(v) = read_json_object(&state_path(home, profile)) else {
        return out;
    };
    if let Some(obj) = v.as_object() {
        for (name, val) in obj {
            let enabled = match val {
                Value::Bool(b) => Some(*b),
                other => other.get("enabled").and_then(Value::as_bool),
            };
            if let Some(enabled) = enabled {
                out.insert(name.clone(), enabled);
            }
        }
    }
    out
}

fn write_atomic(path: &Path, body: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
    }
    let tmp = path.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4().simple()));
    std::fs::write(&tmp, body).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })
}

/// Scan `<profile>`'s plugins dir; entries sorted by directory name, with
/// `plugins.json` enabled-overrides applied. Hidden dirs (incl. `.removed-*`)
/// and dirs without a manifest are skipped.
pub fn list_plugins(profile: &str) -> Vec<PluginEntry> {
    list_at(&crate::config::home_dir(), profile)
}

/// Root-parameterised [`list_plugins`] (test seam).
pub(crate) fn list_at(home: &Path, profile: &str) -> Vec<PluginEntry> {
    if !valid_segment(profile) {
        return Vec::new();
    }
    let overrides = load_enabled_map(home, profile);
    let root = plugins_dir_at(home, profile);
    let Ok(read) = std::fs::read_dir(&root) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = Vec::new();
    for entry in read.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        if name.is_empty() || name.starts_with('.') {
            continue;
        }
        dirs.push(path);
    }
    dirs.sort_by(|a, b| {
        let an = a.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let bn = b.file_name().and_then(|s| s.to_str()).unwrap_or("");
        an.cmp(bn)
    });
    let mut out = Vec::new();
    for dir in dirs {
        if let Some(mut entry) = read_manifest(&dir) {
            let dir_name = dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            if let Some(enabled) = overrides
                .get(&entry.name)
                .or_else(|| overrides.get(&dir_name))
            {
                entry.enabled = *enabled;
            }
            out.push(entry);
        }
    }
    out
}

fn find_entry<'a>(entries: &'a [PluginEntry], name: &str) -> Option<&'a PluginEntry> {
    entries.iter().find(|e| {
        e.name == name
            || Path::new(&e.path)
                .file_name()
                .and_then(|s| s.to_str())
                .map(|d| d == name)
                .unwrap_or(false)
    })
}

/// Look one plugin up by manifest name or directory name.
pub fn inspect(profile: &str, name: &str) -> Result<PluginEntry, String> {
    inspect_at(&crate::config::home_dir(), profile, name)
}

/// Root-parameterised [`inspect`] (test seam).
pub(crate) fn inspect_at(home: &Path, profile: &str, name: &str) -> Result<PluginEntry, String> {
    if !valid_segment(profile) {
        return Err(format!("invalid profile '{profile}'"));
    }
    if !valid_segment(name) {
        return Err(format!("invalid plugin name '{name}'"));
    }
    find_entry(&list_at(home, profile), name)
        .cloned()
        .ok_or_else(|| format!("unknown plugin '{name}' for profile '{profile}'"))
}

/// Set a plugin's enabled flag in `plugins.json` (atomic rewrite) and return
/// the updated entry. Errors when the plugin is not installed for the profile.
pub fn set_enabled(profile: &str, name: &str, enabled: bool) -> Result<PluginEntry, String> {
    set_enabled_at(&crate::config::home_dir(), profile, name, enabled)
}

/// Root-parameterised [`set_enabled`] (test seam).
pub(crate) fn set_enabled_at(
    home: &Path,
    profile: &str,
    name: &str,
    enabled: bool,
) -> Result<PluginEntry, String> {
    if !valid_segment(profile) {
        return Err(format!("invalid profile '{profile}'"));
    }
    if !valid_segment(name) {
        return Err(format!("invalid plugin name '{name}'"));
    }
    let mut updated = find_entry(&list_at(home, profile), name)
        .cloned()
        .ok_or_else(|| format!("unknown plugin '{name}' for profile '{profile}'"))?;
    let mut map: BTreeMap<String, EnabledState> = load_enabled_map(home, profile)
        .into_iter()
        .map(|(k, v)| (k, EnabledState { enabled: v }))
        .collect();
    map.insert(updated.name.clone(), EnabledState { enabled });
    let body =
        serde_json::to_string_pretty(&map).map_err(|e| format!("serialize plugins.json: {e}"))?;
    write_atomic(&state_path(home, profile), &body)?;
    updated.enabled = enabled;
    Ok(updated)
}

/// `git clone --depth 1 <url> <plugins_dir>/<name>`, then inspect the result.
/// `name` must be a slug of `[a-z0-9-]`. Fails if the destination exists.
pub async fn install_git(profile: &str, url: &str, name: &str) -> Result<PluginEntry, String> {
    install_git_at(&crate::config::home_dir(), profile, url, name).await
}

/// Root-parameterised [`install_git`] (test seam).
pub(crate) async fn install_git_at(
    home: &Path,
    profile: &str,
    url: &str,
    name: &str,
) -> Result<PluginEntry, String> {
    if !valid_segment(profile) {
        return Err(format!("invalid profile '{profile}'"));
    }
    if !valid_slug(name) {
        return Err(format!(
            "invalid plugin name '{name}': must be a slug of [a-z0-9-]"
        ));
    }
    let url = url.trim();
    if url.is_empty() {
        return Err("install_git requires a non-empty url".to_string());
    }
    let root = plugins_dir_at(home, profile);
    std::fs::create_dir_all(&root).map_err(|e| format!("create {}: {e}", root.display()))?;
    let dest = root.join(name);
    if dest.exists() {
        return Err(format!(
            "plugin '{name}' already exists at {}",
            dest.display()
        ));
    }
    let output = tokio::process::Command::new("git")
        .args(["clone", "--depth", "1", url])
        .arg(&dest)
        .kill_on_drop(true)
        .wait_with_output()
        .await
        .map_err(|e| format!("git clone failed to spawn: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let detail = stderr.trim();
        let detail = if detail.is_empty() {
            stdout.trim()
        } else {
            detail
        };
        return Err(format!("git clone failed ({}): {detail}", output.status));
    }
    inspect_at(home, profile, name)
}

fn copy_recursive(src: &Path, dest: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dest).map_err(|e| format!("create {}: {e}", dest.display()))?;
    let mut entries: Vec<PathBuf> = Vec::new();
    let read = std::fs::read_dir(src).map_err(|e| format!("read {}: {e}", src.display()))?;
    for entry in read {
        let entry = entry.map_err(|e| format!("read {}: {e}", src.display()))?;
        entries.push(entry.path());
    }
    entries.sort();
    for path in entries {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        if matches!(name.as_str(), ".git" | "target" | "node_modules") {
            continue;
        }
        let target = dest.join(&name);
        if path.is_dir() {
            copy_recursive(&path, &target)?;
        } else {
            std::fs::copy(&path, &target)
                .map_err(|e| format!("copy {} -> {}: {e}", path.display(), target.display()))?;
        }
    }
    Ok(())
}

/// Copy a local plugin directory into `plugins_dir/<dirname>`, skipping
/// `.git`/`target`/`node_modules` at any depth. Refuses when the destination
/// already exists. Returns the installed entry (source `"local"`); a source
/// without a manifest yields a fallback entry named after the directory.
pub fn install_local(profile: &str, src: &Path) -> Result<PluginEntry, String> {
    install_local_at(&crate::config::home_dir(), profile, src)
}

/// Root-parameterised [`install_local`] (test seam).
pub(crate) fn install_local_at(
    home: &Path,
    profile: &str,
    src: &Path,
) -> Result<PluginEntry, String> {
    if !valid_segment(profile) {
        return Err(format!("invalid profile '{profile}'"));
    }
    if !src.is_dir() {
        return Err(format!(
            "local plugin source '{}' is not a directory",
            src.display()
        ));
    }
    let dirname = src
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| valid_segment(s))
        .ok_or_else(|| format!("cannot use '{}' as a plugin directory name", src.display()))?
        .to_string();
    let root = plugins_dir_at(home, profile);
    let dest = root.join(&dirname);
    if dest.exists() {
        return Err(format!(
            "plugin '{dirname}' already exists at {}",
            dest.display()
        ));
    }
    copy_recursive(src, &dest)?;
    match read_manifest(&dest) {
        Some(mut entry) => {
            entry.source = "local".to_string();
            let overrides = load_enabled_map(home, profile);
            if let Some(enabled) = overrides.get(&entry.name) {
                entry.enabled = *enabled;
            }
            Ok(entry)
        }
        None => Ok(PluginEntry {
            name: dirname,
            version: "0.0.0".to_string(),
            description: String::new(),
            enabled: true,
            source: "local".to_string(),
            path: dest.display().to_string(),
        }),
    }
}

/// Remove a plugin recoverably: rename its directory to
/// `plugins/<.removed-<8 hex>>` inside the plugins dir. Never hard-deletes.
pub fn remove_plugin(profile: &str, name: &str) -> Result<String, String> {
    remove_at(&crate::config::home_dir(), profile, name)
}

/// Root-parameterised [`remove_plugin`] (test seam).
pub(crate) fn remove_at(home: &Path, profile: &str, name: &str) -> Result<String, String> {
    if !valid_segment(profile) {
        return Err(format!("invalid profile '{profile}'"));
    }
    if !valid_segment(name) {
        return Err(format!("invalid plugin name '{name}'"));
    }
    let root = plugins_dir_at(home, profile);
    let src = {
        let direct = root.join(name);
        if direct.is_dir() {
            direct
        } else if let Some(entry) = find_entry(&list_at(home, profile), name) {
            PathBuf::from(&entry.path)
        } else {
            return Err(format!("unknown plugin '{name}' for profile '{profile}'"));
        }
    };
    let short = uuid::Uuid::new_v4().simple().to_string();
    let dest = root.join(format!(".removed-{short:.8}"));
    std::fs::rename(&src, &dest)
        .map_err(|e| format!("rename {} -> {}: {e}", src.display(), dest.display()))?;
    Ok(format!(
        "removed plugin '{name}' for profile '{profile}': directory renamed to {} (recoverable)",
        dest.display()
    ))
}

// ---------------------------------------------------------------------------
// Tool bridge
// ---------------------------------------------------------------------------

/// Tool schemas for this module (`plugin_manager` only).
pub fn tool_definitions() -> Vec<ToolDef> {
    vec![ToolDef {
        name: "plugin_manager".to_string(),
        description: "Manage plugins installed for a profile (directories under profiles/<profile>/plugins). action: list | inspect | enable | disable | install_git (source=git URL, name=slug [a-z0-9-]) | install_local (source=local directory path) | remove (recoverable rename, never deletes). profile names the directory under profiles/ and defaults to \"default\".".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "inspect", "enable", "disable", "install_git", "install_local", "remove"], "description": "Operation to perform"},
                "profile": {"type": "string", "description": "Profile directory name under profiles/ (default: \"default\")"},
                "name": {"type": "string", "description": "Plugin name (manifest or directory name); for install_git, the destination slug [a-z0-9-]"},
                "source": {"type": "string", "description": "install_git: git URL to clone. install_local: local directory path to copy"},
                "reason": {"type": "string", "description": "REQUIRED non-empty: brief decision rationale for this call, or \"nan\"/\"none\" for a trivial action."}
            },
            "required": ["action", "reason"],
            "additionalProperties": false
        }),
    }]
}

fn arg_str(args: &Value, key: &str) -> Option<String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn entry_json(entry: &PluginEntry) -> String {
    serde_json::to_string_pretty(entry).unwrap_or_else(|_| format!("{entry:?}"))
}

/// Bridge entry point: handles `plugin_manager`, returns `None` for any other
/// tool name so the caller's router can fall through.
pub async fn execute(_runner: &Runner, call: &ToolCall) -> Option<String> {
    if call.name != "plugin_manager" {
        return None;
    }
    let args = &call.arguments;
    let profile = arg_str(args, "profile").unwrap_or_else(|| "default".to_string());
    let name = arg_str(args, "name");
    let source = arg_str(args, "source");
    let action = arg_str(args, "action").unwrap_or_default();
    let need_name =
        |action: &str| -> String { format!("ERROR: plugin_manager {action} requires `name`") };
    Some(match action.as_str() {
        "list" => {
            let entries = list_plugins(&profile);
            if entries.is_empty() {
                format!("no plugins installed for profile '{profile}'")
            } else {
                entries
                    .iter()
                    .map(|e| {
                        let state = if e.enabled { "enabled" } else { "disabled" };
                        let desc = if e.description.is_empty() {
                            String::new()
                        } else {
                            format!(" - {}", e.description)
                        };
                        format!("{} {} ({}) [{}]{} @ {}", e.name, e.version, e.source, state, desc, e.path)
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            }
        }
        "inspect" => match name {
            None => need_name("inspect"),
            Some(name) => match inspect(&profile, &name) {
                Ok(entry) => entry_json(&entry),
                Err(e) => format!("ERROR: {e}"),
            },
        },
        "enable" | "disable" => match name {
            None => need_name(&action),
            Some(name) => match set_enabled(&profile, &name, action == "enable") {
                Ok(entry) => format!(
                    "plugin '{}' {} for profile '{profile}'",
                    entry.name,
                    if entry.enabled { "enabled" } else { "disabled" }
                ),
                Err(e) => format!("ERROR: {e}"),
            },
        },
        "install_git" => match (name, source) {
            (Some(name), Some(url)) => match install_git(&profile, &url, &name).await {
                Ok(entry) => entry_json(&entry),
                Err(e) => format!("ERROR: {e}"),
            },
            _ => "ERROR: plugin_manager install_git requires `name` (slug [a-z0-9-]) and `source` (git URL)".to_string(),
        },
        "install_local" => match source {
            None => "ERROR: plugin_manager install_local requires `source` (local directory path)".to_string(),
            Some(src) => match install_local(&profile, Path::new(&src)) {
                Ok(entry) => entry_json(&entry),
                Err(e) => format!("ERROR: {e}"),
            },
        },
        "remove" => match name {
            None => need_name("remove"),
            Some(name) => match remove_plugin(&profile, &name) {
                Ok(text) => text,
                Err(e) => format!("ERROR: {e}"),
            },
        },
        other => format!(
            "ERROR: unknown plugin_manager action '{other}' (valid: list, inspect, enable, disable, install_git, install_local, remove)"
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn test_home(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "agent0-plugin-test-{tag}-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn write_plugin(
        home: &Path,
        profile: &str,
        dir_name: &str,
        manifest_file: &str,
        body: &str,
    ) -> PathBuf {
        let dir = plugins_dir_at(home, profile).join(dir_name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join(manifest_file), body).unwrap();
        dir
    }

    #[test]
    fn manifest_plugin_json_reads_fields_and_agent0_enabled_false() {
        let root = test_home("manifest");
        let dir = write_plugin(
            &root,
            "default",
            "alpha",
            "plugin.json",
            r#"{"name":"alpha","version":"1.2.3","description":"Alpha plugin","agent0Enabled":false}"#,
        );
        let entry = read_manifest(&dir).unwrap();
        assert_eq!(entry.name, "alpha");
        assert_eq!(entry.version, "1.2.3");
        assert_eq!(entry.description, "Alpha plugin");
        assert!(!entry.enabled);
        assert_eq!(entry.source, "dir");
        assert_eq!(entry.path, dir.display().to_string());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn manifest_package_json_plain_and_dsh_fallbacks() {
        let root = test_home("pkg");
        let plain = write_plugin(
            &root,
            "default",
            "plain",
            "package.json",
            r#"{"name":"plain","version":"2.0.0","description":"Plain pkg"}"#,
        );
        let e = read_manifest(&plain).unwrap();
        assert_eq!(e.name, "plain");
        assert_eq!(e.version, "2.0.0");
        assert_eq!(e.description, "Plain pkg");
        assert!(e.enabled);

        let dsh = write_plugin(
            &root,
            "default",
            "dshplug",
            "package.json",
            r#"{"name":"dshplug","version":"0.1.0","dsh":{"description":"via dsh key","agent0Enabled":false}}"#,
        );
        let e = read_manifest(&dsh).unwrap();
        assert_eq!(e.name, "dshplug");
        assert_eq!(e.description, "via dsh key");
        assert!(!e.enabled);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn manifest_none_for_bare_dir_and_slug_rules() {
        let root = test_home("none");
        let dir = plugins_dir_at(&root, "default").join("bare");
        fs::create_dir_all(&dir).unwrap();
        assert!(read_manifest(&dir).is_none());
        assert!(valid_slug("my-plugin-2"));
        assert!(!valid_slug("My_Plugin"));
        assert!(!valid_slug(""));
        assert!(!valid_slug("--"));
        assert!(!valid_segment("../escape"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn list_sorted_and_set_enabled_persists_override() {
        let home = test_home("list");
        write_plugin(
            &home,
            "default",
            "beta",
            "package.json",
            r#"{"name":"beta","version":"1.0.0","description":"Beta"}"#,
        );
        write_plugin(
            &home,
            "default",
            "alpha",
            "plugin.json",
            r#"{"name":"alpha","version":"1.0.0","description":"Alpha"}"#,
        );
        let listed = list_at(&home, "default");
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].name, "alpha");
        assert_eq!(listed[1].name, "beta");
        assert!(listed[0].enabled);

        let updated = set_enabled_at(&home, "default", "alpha", false).unwrap();
        assert!(!updated.enabled);
        assert!(state_path(&home, "default").exists());

        let relisted = list_at(&home, "default");
        assert!(!relisted[0].enabled, "override must persist: {relisted:?}");
        assert!(relisted[1].enabled);

        let back = set_enabled_at(&home, "default", "alpha", true).unwrap();
        assert!(back.enabled);
        assert!(list_at(&home, "default")[0].enabled);

        assert!(set_enabled_at(&home, "default", "nope", true).is_err());
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn inspect_by_manifest_and_dir_name() {
        let home = test_home("inspect");
        write_plugin(
            &home,
            "default",
            "dir-name",
            "plugin.json",
            r#"{"name":"manifest-name","version":"3.1.4","description":"D"}"#,
        );
        assert_eq!(
            inspect_at(&home, "default", "manifest-name")
                .unwrap()
                .version,
            "3.1.4"
        );
        assert_eq!(
            inspect_at(&home, "default", "dir-name").unwrap().name,
            "manifest-name"
        );
        assert!(inspect_at(&home, "default", "missing").is_err());
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn install_local_copies_skipping_noise_and_refuses_duplicate() {
        let home = test_home("local-home");
        let src_root = test_home("local-src");
        let src = src_root.join("myplug");
        fs::create_dir_all(src.join(".git")).unwrap();
        fs::create_dir_all(src.join("node_modules/pkg")).unwrap();
        fs::create_dir_all(src.join("target")).unwrap();
        fs::create_dir_all(src.join("lib")).unwrap();
        fs::write(
            src.join("plugin.json"),
            r#"{"name":"myplug","version":"0.9.0","description":"Local plug"}"#,
        )
        .unwrap();
        fs::write(src.join("main.js"), "console.log(1)").unwrap();
        fs::write(src.join("lib/util.js"), "module.exports = {}").unwrap();
        fs::write(src.join(".git/config"), "secret").unwrap();
        fs::write(src.join("node_modules/pkg/index.js"), "x").unwrap();
        fs::write(src.join("target/out.bin"), "x").unwrap();

        let entry = install_local_at(&home, "default", &src).unwrap();
        assert_eq!(entry.name, "myplug");
        assert_eq!(entry.source, "local");
        let dest = plugins_dir_at(&home, "default").join("myplug");
        assert!(dest.join("main.js").exists());
        assert!(dest.join("lib/util.js").exists());
        assert!(!dest.join(".git").exists());
        assert!(!dest.join("node_modules").exists());
        assert!(!dest.join("target").exists());

        assert!(install_local_at(&home, "default", &src).is_err());
        let _ = fs::remove_dir_all(&home);
        let _ = fs::remove_dir_all(&src_root);
    }

    #[test]
    fn remove_renames_to_recoverable_removed_dir() {
        let home = test_home("remove");
        let dir = write_plugin(
            &home,
            "default",
            "gone",
            "plugin.json",
            r#"{"name":"gone","version":"1.0.0","description":"Bye"}"#,
        );
        let text = remove_at(&home, "default", "gone").unwrap();
        assert!(text.contains(".removed-"), "text: {text}");
        assert!(!dir.exists());
        assert!(list_at(&home, "default").is_empty());
        let renamed: Vec<PathBuf> = fs::read_dir(plugins_dir_at(&home, "default"))
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .map(|n| n.starts_with(".removed-"))
                    .unwrap_or(false)
            })
            .collect();
        assert_eq!(renamed.len(), 1);
        assert!(renamed[0].join("plugin.json").exists(), "payload preserved");
        assert!(remove_at(&home, "default", "gone").is_err());
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn plugin_dir_and_tool_bridge_shape() {
        assert_eq!(
            plugins_dir_at(Path::new("/tmp/h"), "web"),
            PathBuf::from("/tmp/h/profiles/web/plugins")
        );
        let defs = tool_definitions();
        assert_eq!(defs[0].name, "plugin_manager");
        assert_eq!(REASON_TOOLS, &["plugin_manager"]);
        assert!(defs[0].parameters["required"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_str() == Some("reason")));
    }
}
