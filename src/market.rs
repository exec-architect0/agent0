//! Plugin market index (dsh plugin-market format v1):
//! `{"version":1,"title":...,"generated_at":...,"plugins":[...]}`.
//!
//! An index is plain JSON fetched from a user-configured URL ([`fetch_index`])
//! or generated from a tree of plugin manifests ([`generate_index`] +
//! [`write_index`]). Parsing is tolerant of missing optional fields; the
//! format version must be exactly 1 and every entry needs a name and a
//! default version.
//!
//! Integration (main/tools wiring): add [`REASON_TOOLS`] to
//! `tools::REASON_REQUIRED`, spread [`tool_definitions`], route `plugin_market`
//! calls to [`execute`] (returns `None` for other tool names). CLI candidates:
//! `agent0 market search <query> --index <url>` and
//! `agent0 market generate <title> <dirs...> --out index.json`.

use crate::agent::Runner;
use crate::provider::{ToolCall, ToolDef};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Tools defined by this module that require a non-empty `reason`.
pub const REASON_TOOLS: &[&str] = &["plugin_market"];

/// Market index document (format version 1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarketIndex {
    #[serde(default)]
    pub version: u32,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub generated_at: Option<String>,
    #[serde(default)]
    pub plugins: Vec<MarketEntry>,
}

/// One plugin listed in a market index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarketEntry {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub categories: Vec<String>,
    #[serde(default)]
    pub default_version: String,
    #[serde(default)]
    pub versions: Vec<MarketVersion>,
    #[serde(default)]
    pub repo: Option<String>,
}

/// One installable revision of a market entry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MarketVersion {
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub git_url: String,
    #[serde(default)]
    pub git_ref: String,
}

/// Parse and validate a market index document. The version must be `1`
/// (`"unsupported market index version"` otherwise) and every entry must
/// carry a non-empty name and default version.
pub fn parse_index(text: &str) -> Result<MarketIndex, String> {
    let index: MarketIndex =
        serde_json::from_str(text).map_err(|e| format!("parse market index: {e}"))?;
    if index.version != 1 {
        return Err("unsupported market index version".to_string());
    }
    for entry in &index.plugins {
        if entry.name.trim().is_empty() {
            return Err("market entry missing name".to_string());
        }
        if entry.default_version.trim().is_empty() {
            return Err(format!(
                "market entry '{}' missing default_version",
                entry.name
            ));
        }
    }
    Ok(index)
}

/// Case-insensitive substring search over entry name + description +
/// categories. `category` (when given) filters by exact (case-insensitive)
/// category membership. Results are sorted by name, then default version.
/// `limit == 0` means no limit.
pub fn search(
    index: &MarketIndex,
    query: &str,
    category: Option<&str>,
    limit: usize,
) -> Vec<MarketEntry> {
    let q = query.trim().to_lowercase();
    let cat = category
        .map(|c| c.trim().to_lowercase())
        .filter(|c| !c.is_empty());
    let mut out: Vec<MarketEntry> = index
        .plugins
        .iter()
        .filter(|e| {
            if let Some(cat) = &cat {
                if !e.categories.iter().any(|c| c.trim().to_lowercase() == *cat) {
                    return false;
                }
            }
            if q.is_empty() {
                return true;
            }
            e.name.to_lowercase().contains(&q)
                || e.description.to_lowercase().contains(&q)
                || e.categories.iter().any(|c| c.to_lowercase().contains(&q))
        })
        .cloned()
        .collect();
    out.sort_by(|a, b| {
        a.name
            .cmp(&b.name)
            .then_with(|| a.default_version.cmp(&b.default_version))
    });
    if limit > 0 {
        out.truncate(limit);
    }
    out
}

/// Fetch an index over HTTP(S) (15s timeout; non-2xx is an error) and parse it.
pub async fn fetch_index(url: &str) -> Result<MarketIndex, String> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .map_err(|e| format!("build http client: {e}"))?;
    let resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| format!("fetch market index {url}: {e}"))?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .map_err(|e| format!("read market index {url}: {e}"))?;
    if !status.is_success() {
        return Err(format!("fetch market index {url}: HTTP {status}"));
    }
    parse_index(&text)
}

struct LocalManifest {
    name: String,
    version: String,
    description: String,
    repo: Option<String>,
    categories: Vec<String>,
}

fn str_field<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn repo_value(v: &Value) -> Option<String> {
    for key in ["repository", "repo"] {
        match v.get(key) {
            Some(Value::String(s)) => {
                let s = s.trim();
                if !s.is_empty() {
                    return Some(s.to_string());
                }
            }
            Some(other) => {
                if let Some(url) = str_field(other, "url") {
                    return Some(url.to_string());
                }
            }
            None => {}
        }
    }
    None
}

fn categories_of(v: &Value) -> Vec<String> {
    match v.get("categories").and_then(Value::as_array) {
        Some(arr) => arr
            .iter()
            .filter_map(Value::as_str)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect(),
        None => Vec::new(),
    }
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

fn local_manifest(dir: &Path) -> Option<LocalManifest> {
    let v = read_json_object(&dir.join("plugin.json"))
        .or_else(|| read_json_object(&dir.join("package.json")))?;
    let name = str_field(&v, "name")
        .map(str::to_string)
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            dir.file_name()
                .and_then(|s| s.to_str())
                .map(str::to_string)
                .filter(|s| !s.trim().is_empty())
        })?;
    Some(LocalManifest {
        name,
        version: str_field(&v, "version").unwrap_or("0.0.0").to_string(),
        description: str_field(&v, "description").unwrap_or("").to_string(),
        repo: repo_value(&v),
        categories: categories_of(&v),
    })
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Build a format-v1 index from plugin directories. Each dir containing a
/// parseable `plugin.json`/`package.json` becomes one entry: name, version
/// and description from the manifest, `repo` from the manifest's
/// `repository` (string or `{url}`) when present, a single version pointing
/// at that repo, and `categories` when the manifest declares them. Entries
/// are sorted by name.
pub fn generate_index(title: &str, dirs: &[PathBuf]) -> Result<MarketIndex, String> {
    let mut plugins = Vec::new();
    let mut push_manifest = |plugins: &mut Vec<MarketEntry>, dir: &Path| {
        if let Some(m) = local_manifest(dir) {
            plugins.push(MarketEntry {
                name: m.name,
                description: m.description,
                categories: m.categories,
                default_version: m.version.clone(),
                versions: vec![MarketVersion {
                    version: m.version,
                    git_url: m.repo.clone().unwrap_or_default(),
                    git_ref: String::new(),
                }],
                repo: m.repo,
            });
        }
    };
    for dir in dirs {
        if local_manifest(dir).is_some() {
            push_manifest(&mut plugins, dir);
            continue;
        }
        // Parent-of-plugins layout: scan immediate subdirectories.
        if let Ok(entries) = std::fs::read_dir(dir) {
            let mut subdirs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            subdirs.sort();
            for sub in subdirs {
                push_manifest(&mut plugins, &sub);
            }
        }
    }
    plugins.sort_by(|a, b| a.name.cmp(&b.name));
    plugins.dedup_by(|a, b| a.name == b.name);
    Ok(MarketIndex {
        version: 1,
        title: title.to_string(),
        generated_at: Some(now_secs().to_string()),
        plugins,
    })
}

pub fn write_index(index: &MarketIndex, out: &Path) -> Result<(), String> {
    let body =
        serde_json::to_string_pretty(index).map_err(|e| format!("serialize market index: {e}"))?;
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
    }
    let tmp = out.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4().simple()));
    std::fs::write(&tmp, &body).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, out).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), out.display())
    })
}

// ---------------------------------------------------------------------------
// Tool bridge
// ---------------------------------------------------------------------------

/// Tool schemas for this module (`plugin_market` only).
pub fn tool_definitions() -> Vec<ToolDef> {
    vec![ToolDef {
        name: "plugin_market".to_string(),
        description: "Search a plugin market index. action: search (requires index_url — a user-configured index URL — plus optional query/category/limit; fetches the index and returns matching entries) | list_indexes (with index_url, lists its entries; without one, reports that no indexes are configured).".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["search", "list_indexes"], "description": "Operation to perform"},
                "query": {"type": "string", "description": "Case-insensitive substring over name, description and categories (search only)"},
                "category": {"type": "string", "description": "Exact category filter (search only)"},
                "index_url": {"type": "string", "description": "URL of a user-configured market index JSON (format v1)"},
                "limit": {"type": "integer", "description": "Max entries to return (default 20; 0 = no limit)"},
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

fn format_entry(e: &MarketEntry) -> String {
    let desc = if e.description.is_empty() {
        String::new()
    } else {
        format!(" - {}", e.description)
    };
    let cats = if e.categories.is_empty() {
        String::new()
    } else {
        format!(" [{}]", e.categories.join(", "))
    };
    format!("{} {}{desc}{cats}", e.name, e.default_version)
}

/// Bridge entry point: handles `plugin_market`, returns `None` for any other
/// tool name so the caller's router can fall through.
pub async fn execute(_runner: &Runner, call: &ToolCall) -> Option<String> {
    if call.name != "plugin_market" {
        return None;
    }
    let args = &call.arguments;
    let action = arg_str(args, "action").unwrap_or_default();
    let index_url = arg_str(args, "index_url");
    Some(match action.as_str() {
        "search" => match index_url {
            None => "index_url required (user-configured indexes only)".to_string(),
            Some(url) => match fetch_index(&url).await {
                Ok(index) => {
                    let query = arg_str(args, "query").unwrap_or_default();
                    let category = arg_str(args, "category");
                    let limit = args
                        .get("limit")
                        .and_then(Value::as_u64)
                        .map(|n| n as usize)
                        .unwrap_or(20);
                    let hits = search(&index, &query, category.as_deref(), limit);
                    if hits.is_empty() {
                        "no market entries matched the search".to_string()
                    } else {
                        hits.iter().map(format_entry).collect::<Vec<_>>().join("\n")
                    }
                }
                Err(e) => format!("ERROR: {e}"),
            },
        },
        "list_indexes" => match index_url {
            None => {
                "no user-configured market indexes; provide `index_url` to fetch a user-configured index".to_string()
            }
            Some(url) => match fetch_index(&url).await {
                Ok(index) => {
                    if index.plugins.is_empty() {
                        format!("index '{}' ({}) lists no plugins", index.title, url)
                    } else {
                        let mut sorted = index.plugins.clone();
                        sorted.sort_by(|a, b| a.name.cmp(&b.name));
                        format!(
                            "index '{}' ({} plugins):\n{}",
                            index.title,
                            sorted.len(),
                            sorted.iter().map(format_entry).collect::<Vec<_>>().join("\n")
                        )
                    }
                }
                Err(e) => format!("ERROR: {e}"),
            },
        },
        other => format!(
            "ERROR: unknown plugin_market action '{other}' (valid: search, list_indexes)"
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn test_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "agent0-market-test-{tag}-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn sample_index() -> MarketIndex {
        parse_index(
            r#"{
              "version": 1,
              "title": "Demo Market",
              "generated_at": "2026-01-01T00:00:00Z",
              "plugins": [
                {"name":"beta","description":"Rust tooling helpers","categories":["dev"],"default_version":"2.0.0",
                 "versions":[{"version":"2.0.0","git_url":"https://example.com/beta.git","git_ref":"v2.0.0"}],
                 "repo":"https://example.com/beta.git"},
                {"name":"alpha","description":"Python data wrangling","categories":["data"],"default_version":"1.0.0","versions":[]},
                {"name":"gamma","description":"Rust lint rules","categories":["dev","lint"],"default_version":"0.5.0","versions":[]}
              ]
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn parse_valid_index() {
        let idx = sample_index();
        assert_eq!(idx.version, 1);
        assert_eq!(idx.title, "Demo Market");
        assert_eq!(idx.generated_at.as_deref(), Some("2026-01-01T00:00:00Z"));
        assert_eq!(idx.plugins.len(), 3);
        assert_eq!(
            idx.plugins[0].repo.as_deref(),
            Some("https://example.com/beta.git")
        );
        assert_eq!(idx.plugins[0].versions[0].git_ref, "v2.0.0");
    }

    #[test]
    fn parse_rejects_unsupported_version() {
        let err = parse_index(r#"{"version":2,"title":"x","plugins":[]}"#).unwrap_err();
        assert_eq!(err, "unsupported market index version");
        let err = parse_index(r#"{"title":"x","plugins":[]}"#).unwrap_err();
        assert_eq!(err, "unsupported market index version");
    }

    #[test]
    fn parse_rejects_entries_missing_name_or_default_version() {
        let err =
            parse_index(r#"{"version":1,"plugins":[{"default_version":"1.0.0"}]}"#).unwrap_err();
        assert!(err.contains("missing name"), "err: {err}");
        let err = parse_index(r#"{"version":1,"plugins":[{"name":"x"}]}"#).unwrap_err();
        assert!(err.contains("missing default_version"), "err: {err}");
        assert!(parse_index("not json").is_err());
    }

    #[test]
    fn search_substring_category_sort_and_limit() {
        let idx = sample_index();
        let rust = search(&idx, "rust", None, 0);
        let names: Vec<&str> = rust.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, vec!["beta", "gamma"]);

        let upper = search(&idx, "RUST", None, 0);
        assert_eq!(upper.len(), 2);

        let dev = search(&idx, "", Some("dev"), 0);
        let names: Vec<&str> = dev.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, vec!["beta", "gamma"]);

        let dev_substring_miss = search(&idx, "", Some("de"), 0);
        assert!(dev_substring_miss.is_empty(), "category filter is exact");

        let limited = search(&idx, "", None, 2);
        let names: Vec<&str> = limited.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, vec!["alpha", "beta"]);

        let by_category_text = search(&idx, "data", None, 0);
        assert_eq!(by_category_text.len(), 1);
        assert_eq!(by_category_text[0].name, "alpha");
    }

    #[test]
    fn generate_from_temp_manifests_and_write_roundtrip() {
        let root = test_dir("gen");
        let d1 = root.join("one-dir");
        fs::create_dir_all(&d1).unwrap();
        fs::write(
            d1.join("plugin.json"),
            r#"{"name":"one","version":"1.0.0","description":"First"}"#,
        )
        .unwrap();
        let d2 = root.join("two-dir");
        fs::create_dir_all(&d2).unwrap();
        fs::write(
            d2.join("package.json"),
            r#"{"name":"two","version":"2.0.0","description":"Second","categories":["dev"],"repository":{"url":"https://example.com/two.git"}}"#,
        )
        .unwrap();
        let d3 = root.join("empty");
        fs::create_dir_all(&d3).unwrap();
        let d4 = root.join("three-dir");
        fs::create_dir_all(&d4).unwrap();
        fs::write(
            d4.join("package.json"),
            r#"{"name":"three","version":"3.0.0","description":"Third","repository":"https://example.com/three.git"}"#,
        )
        .unwrap();

        let idx = generate_index("Local", &[d3, d2, d1, d4]).unwrap();
        assert_eq!(idx.version, 1);
        assert_eq!(idx.title, "Local");
        assert!(idx.generated_at.is_some());
        let names: Vec<&str> = idx.plugins.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, vec!["one", "three", "two"]);

        let three = idx.plugins.iter().find(|p| p.name == "three").unwrap();
        assert_eq!(three.repo.as_deref(), Some("https://example.com/three.git"));
        assert_eq!(three.versions[0].git_url, "https://example.com/three.git");

        let two = idx.plugins.iter().find(|p| p.name == "two").unwrap();
        assert_eq!(two.repo.as_deref(), Some("https://example.com/two.git"));
        assert_eq!(two.default_version, "2.0.0");
        assert_eq!(two.versions[0].version, "2.0.0");
        assert_eq!(two.categories, vec!["dev".to_string()]);

        let one = idx.plugins.iter().find(|p| p.name == "one").unwrap();
        assert_eq!(one.repo, None);
        assert_eq!(one.versions[0].git_url, "");

        let out = root.join("nested/index.json");
        write_index(&idx, &out).unwrap();
        let text = fs::read_to_string(&out).unwrap();
        let back = parse_index(&text).unwrap();
        assert_eq!(back.plugins.len(), 3);
        assert_eq!(back.title, "Local");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn tool_bridge_shape() {
        let defs = tool_definitions();
        assert_eq!(defs[0].name, "plugin_market");
        assert_eq!(REASON_TOOLS, &["plugin_market"]);
        assert!(defs[0].parameters["required"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_str() == Some("reason")));
    }
}
