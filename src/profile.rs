//! dsh profiles / bundles / patch composition.
//!
//! dsh assembles a running system from a named *profile*: an ordered list
//! of *bundles* (service groups), each contributing config *rows*
//! (`{id, kind, config}`). Users then overlay `cordis.patch.json` files
//! (replace/insert operations on rows) to specialize a profile without
//! forking it. This module ports that seam:
//!
//! - `templates()` — the known profiles and their bundle composition.
//! - `profile_rows()` — a profile expanded to concrete rows.
//! - `load_profile_patches()` + `apply_patches()` — user overlays.
//! - `dump_config()` / `dump_default_config()` / `dump_schema()` —
//!   introspection output for CLI wiring.
//! - `agent_presets()` — per-agent tool-surface presets (dsh agent types).
//!
//! The `desktop` profile is reserved for a future Desktop shell: it is
//! listed as a template but `profile_rows("desktop")` errors.

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

// ---------------------------------------------------------------------------
// Rows, templates, bundles
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Row {
    pub id: String,
    pub kind: String,
    pub config: serde_json::Value,
}

/// A named profile: which bundles it composes.
#[derive(Debug, Clone, Copy)]
pub struct ProfileTemplate {
    pub name: &'static str,
    pub description: &'static str,
    pub bundles: &'static [&'static str],
    pub desktop_reserved: bool,
}

pub fn templates() -> Vec<ProfileTemplate> {
    vec![
        ProfileTemplate {
            name: "web",
            description: "Base services + web server surface",
            bundles: &["base", "web-app"],
            desktop_reserved: false,
        },
        ProfileTemplate {
            name: "headless",
            description: "Base services + headless one-shot runner",
            bundles: &["base", "headless"],
            desktop_reserved: false,
        },
        ProfileTemplate {
            name: "sdk",
            description: "Base services + SDK JSON-RPC surface",
            bundles: &["base", "sdk-app"],
            desktop_reserved: false,
        },
        ProfileTemplate {
            name: "acp",
            description: "Base services + ACP (Agent Client Protocol) server",
            bundles: &["base", "acp-app"],
            desktop_reserved: false,
        },
        ProfileTemplate {
            name: "sdk-minimal",
            description: "Minimal embeddable SDK: no base bundle",
            bundles: &["sdk-minimal"],
            desktop_reserved: false,
        },
        ProfileTemplate {
            name: "desktop",
            description: "Reserved for the Desktop shell",
            bundles: &["desktop"],
            desktop_reserved: true,
        },
    ]
}

fn row(id: &str, kind: &str) -> Row {
    Row {
        id: id.to_string(),
        kind: kind.to_string(),
        config: serde_json::json!({}),
    }
}

/// Rows of the `base` bundle: the services every full profile shares.
pub fn base_rows() -> Vec<Row> {
    vec![
        row("provider.openai-compat", "provider"),
        row("tools.registry", "tool"),
        row("session.jsonl", "service"),
        row("sandbox.local", "service"),
        row("approval.local", "service"),
        row("settings.store", "service"),
        row("credentials.local", "service"),
        row("telemetry.off", "service"),
    ]
}

fn sdk_minimal_rows() -> Vec<Row> {
    vec![
        row("shell.persistent", "tool"),
        row("fs.read-image", "tool"),
        row("session.jsonl-uncompressed", "service"),
        row("provider.direct", "provider"),
    ]
}

fn bundle_rows(bundle: &str) -> Result<Vec<Row>> {
    Ok(match bundle {
        "base" => base_rows(),
        "web-app" => vec![row("web.server", "service")],
        "headless" => vec![row("headless.runner", "service")],
        "sdk-app" => vec![row("sdk.jsonrpc", "service")],
        "acp-app" => vec![row("acp.server", "service")],
        "sdk-minimal" => sdk_minimal_rows(),
        "desktop" => return Err(anyhow!("desktop profile is reserved for the Desktop shell")),
        other => return Err(anyhow!("unknown bundle '{other}'")),
    })
}

/// Expand a profile name to its concrete config rows (bundles in order).
pub fn profile_rows(name: &str) -> Result<Vec<Row>> {
    let template = templates()
        .into_iter()
        .find(|t| t.name == name)
        .ok_or_else(|| {
            let known: Vec<&str> = templates().iter().map(|t| t.name).collect();
            anyhow!("unknown profile '{name}'; known: {}", known.join(", "))
        })?;
    if template.desktop_reserved {
        return Err(anyhow!("desktop profile is reserved for the Desktop shell"));
    }
    let mut rows: Vec<Row> = Vec::new();
    for bundle in template.bundles {
        rows.extend(bundle_rows(bundle)?);
    }
    Ok(rows)
}

// ---------------------------------------------------------------------------
// Patches
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PatchOp {
    Replace,
    Insert,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Patch {
    pub id: String,
    pub op: PatchOp,
    #[serde(default)]
    pub config: serde_json::Value,
}

/// Apply patches in order. `Replace` swaps the whole config of an existing
/// row (error if the id is missing); `Insert` appends a new row (error if
/// the id already exists). An inserted row's kind comes from
/// `config["kind"]` when present as a string, else `"service"`.
pub fn apply_patches(rows: Vec<Row>, patches: &[Patch]) -> Result<Vec<Row>> {
    let mut rows = rows;
    for patch in patches {
        match patch.op {
            PatchOp::Replace => {
                let slot = rows
                    .iter_mut()
                    .find(|r| r.id == patch.id)
                    .ok_or_else(|| anyhow!("patch replace: no row with id '{}'", patch.id))?;
                slot.config = patch.config.clone();
            }
            PatchOp::Insert => {
                if rows.iter().any(|r| r.id == patch.id) {
                    return Err(anyhow!("patch insert: row '{}' already exists", patch.id));
                }
                let kind = patch
                    .config
                    .get("kind")
                    .and_then(|v| v.as_str())
                    .unwrap_or("service")
                    .to_string();
                rows.push(Row {
                    id: patch.id.clone(),
                    kind,
                    config: patch.config.clone(),
                });
            }
        }
    }
    Ok(rows)
}

fn load_patch_file(path: &Path) -> Result<Vec<Patch>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let body = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_str(&body).with_context(|| format!("parse patch file {}", path.display()))
}

/// User patches for a profile: `$AGENT0_HOME/profiles/<name>/cordis.patch.json`
/// followed by the home overlay `$AGENT0_HOME/cordis.patch.json` (appended
/// last, so it wins on conflict). Missing files contribute nothing.
pub fn load_profile_patches(profile_name: &str) -> Result<Vec<Patch>> {
    let home = crate::config::home_dir();
    let mut patches = load_patch_file(
        &home
            .join("profiles")
            .join(profile_name)
            .join("cordis.patch.json"),
    )?;
    patches.extend(load_patch_file(&home.join("cordis.patch.json"))?);
    Ok(patches)
}

/// Effective config rows for a profile: rows + user patches, pretty JSON.
pub fn dump_config(profile_name: &str) -> Result<String> {
    let rows = apply_patches(
        profile_rows(profile_name)?,
        &load_profile_patches(profile_name)?,
    )?;
    Ok(serde_json::to_string_pretty(&rows)?)
}

/// Profile rows without user patches, pretty JSON.
pub fn dump_default_config(profile_name: &str) -> Result<String> {
    let rows = profile_rows(profile_name)?;
    Ok(serde_json::to_string_pretty(&rows)?)
}

/// Minimal JSON schema describing `Row` and `Patch`.
pub fn dump_schema() -> serde_json::Value {
    serde_json::json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "agent0 profile config",
        "type": "array",
        "items": { "$ref": "#/$defs/Row" },
        "$defs": {
            "Row": {
                "type": "object",
                "required": ["id", "kind", "config"],
                "properties": {
                    "id": { "type": "string" },
                    "kind": { "type": "string" },
                    "config": { "type": "object" }
                },
                "additionalProperties": false
            },
            "Patch": {
                "type": "object",
                "required": ["id", "op"],
                "properties": {
                    "id": { "type": "string" },
                    "op": { "enum": ["replace", "insert"] },
                    "config": { "type": "object" }
                },
                "additionalProperties": false
            }
        }
    })
}

// ---------------------------------------------------------------------------
// Agent presets
// ---------------------------------------------------------------------------

/// Per-agent tool-surface preset. Convention: an empty `include_tools`
/// means "unrestricted" (all tools); a non-empty list is an allowlist.
/// `exclude_tools` is always applied on top.
pub struct AgentPreset {
    pub name: &'static str,
    pub description: &'static str,
    pub include_tools: &'static [&'static str],
    pub exclude_tools: &'static [&'static str],
    pub system_append: &'static str,
}

pub fn agent_presets() -> Vec<AgentPreset> {
    vec![
        AgentPreset {
            name: "standard",
            description: "Full tool surface",
            include_tools: &[],
            exclude_tools: &[],
            system_append: "",
        },
        AgentPreset {
            name: "ptc",
            description: "Programmatic tool calling: run_code + minimal tools",
            include_tools: &["run_code", "read_file"],
            exclude_tools: &[],
            system_append: "Prefer composing tool calls inside run_code over one call per round-trip.",
        },
        AgentPreset {
            name: "cordis",
            description: "Standard tools + Cordis service introspection",
            include_tools: &[
                "shell",
                "read_file",
                "write_file",
                "edit_file",
                "grep",
                "glob",
                "lsp_diagnostics",
                "lsp_definition",
                "lsp_references",
                "notebook_read_slice",
                "notebook_search",
                "notebook_grep",
                "notebook_delete_reason",
                "notebook_edit_note",
                "cordis_inspect",
            ],
            exclude_tools: &[],
            system_append: "Cordis introspection enabled: use cordis_inspect to view registered services and event handlers.",
        },
        AgentPreset {
            name: "minimal",
            description: "Shell + image reading only; no file mutation",
            include_tools: &["shell", "read_image", "read_file"],
            exclude_tools: &["write_file", "edit_file"],
            system_append: "Context is compacted automatically at the soft watermark; keep outputs terse.",
        },
        AgentPreset {
            name: "explorer",
            description: "Read-only exploration: file reads, search, LSP lookup",
            include_tools: &[
                "read_file",
                "grep",
                "glob",
                "lsp_diagnostics",
                "lsp_definition",
                "lsp_references",
                "notebook_read_slice",
                "notebook_search",
                "notebook_grep",
            ],
            exclude_tools: &["write_file", "edit_file", "shell"],
            system_append: "You are in read-only exploration mode: observe and report, never mutate.",
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(rows: &[Row]) -> Vec<&str> {
        rows.iter().map(|r| r.id.as_str()).collect()
    }

    #[test]
    fn templates_cover_all_profiles() {
        let names: Vec<&str> = templates().iter().map(|t| t.name).collect();
        assert_eq!(
            names,
            vec!["web", "headless", "sdk", "acp", "sdk-minimal", "desktop"]
        );
        let desktop = templates()
            .into_iter()
            .find(|t| t.name == "desktop")
            .unwrap();
        assert!(desktop.desktop_reserved);
        assert!(templates()
            .iter()
            .filter(|t| t.name != "desktop")
            .all(|t| !t.desktop_reserved));
    }

    #[test]
    fn web_profile_is_base_plus_web_server() {
        let rows = profile_rows("web").unwrap();
        assert_eq!(rows.len(), base_rows().len() + 1);
        assert!(ids(&rows).contains(&"web.server"));
        for base in base_rows() {
            assert!(
                ids(&rows).contains(&base.id.as_str()),
                "missing {}",
                base.id
            );
        }
        let headless = profile_rows("headless").unwrap();
        assert!(ids(&headless).contains(&"headless.runner"));
    }

    #[test]
    fn sdk_minimal_has_no_base_rows() {
        let rows = profile_rows("sdk-minimal").unwrap();
        let base_ids: Vec<String> = base_rows().iter().map(|r| r.id.clone()).collect();
        for id in base_ids {
            assert!(
                !ids(&rows).contains(&id.as_str()),
                "sdk-minimal leaked base row {id}"
            );
        }
        assert!(ids(&rows).contains(&"shell.persistent"));
        assert!(ids(&rows).contains(&"session.jsonl-uncompressed"));
    }

    #[test]
    fn desktop_profile_is_reserved() {
        let err = profile_rows("desktop").unwrap_err().to_string();
        assert!(err.contains("reserved for the Desktop shell"), "err: {err}");
        assert!(profile_rows("nope").is_err());
    }

    fn patch(id: &str, op: PatchOp, config: serde_json::Value) -> Patch {
        Patch {
            id: id.to_string(),
            op,
            config,
        }
    }

    #[test]
    fn patch_replace_swaps_config_and_errors_when_missing() {
        let rows = base_rows();
        let out = apply_patches(
            rows,
            &[patch(
                "tools.registry",
                PatchOp::Replace,
                serde_json::json!({"x": 1}),
            )],
        )
        .unwrap();
        let replaced = out.iter().find(|r| r.id == "tools.registry").unwrap();
        assert_eq!(replaced.config, serde_json::json!({"x": 1}));

        let err = apply_patches(
            base_rows(),
            &[patch("no.such.id", PatchOp::Replace, serde_json::json!({}))],
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("no.such.id"), "err: {err}");
    }

    #[test]
    fn patch_insert_appends_and_errors_on_duplicate() {
        let out = apply_patches(
            base_rows(),
            &[patch("extra.svc", PatchOp::Insert, serde_json::json!({}))],
        )
        .unwrap();
        assert_eq!(out.len(), base_rows().len() + 1);
        assert_eq!(out.last().unwrap().id, "extra.svc");

        let err = apply_patches(
            base_rows(),
            &[patch(
                "tools.registry",
                PatchOp::Insert,
                serde_json::json!({}),
            )],
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("already exists"), "err: {err}");
    }

    #[test]
    fn patched_rows_differ_from_default_dump() {
        // Pure apply test: dump_default_config is profile_rows as pretty JSON.
        let default_rows = profile_rows("web").unwrap();
        let patched = apply_patches(
            default_rows.clone(),
            &[
                patch(
                    "telemetry.off",
                    PatchOp::Replace,
                    serde_json::json!({"enabled": true}),
                ),
                patch("web.metrics", PatchOp::Insert, serde_json::json!({})),
            ],
        )
        .unwrap();
        let default_dump = dump_default_config("web").unwrap();
        assert_eq!(
            default_dump,
            serde_json::to_string_pretty(&default_rows).unwrap()
        );
        assert_ne!(
            serde_json::to_string_pretty(&patched).unwrap(),
            default_dump
        );
    }

    #[test]
    fn patch_serde_is_lowercase() {
        let p: Patch = serde_json::from_str(r#"{"id":"a.b","op":"insert"}"#).unwrap();
        assert_eq!(p.op, PatchOp::Insert);
        let v = serde_json::to_value(PatchOp::Replace).unwrap();
        assert_eq!(v, serde_json::json!("replace"));
    }

    #[test]
    fn agent_presets_cover_expected_agents() {
        let presets = agent_presets();
        let names: Vec<&str> = presets.iter().map(|p| p.name).collect();
        for want in ["standard", "ptc", "cordis", "minimal", "explorer"] {
            assert!(names.contains(&want), "missing preset {want}");
        }
        let get = |n: &str| presets.iter().find(|p| p.name == n).unwrap();
        assert!(get("standard").include_tools.is_empty());
        assert!(get("ptc").include_tools.contains(&"run_code"));
        assert!(get("cordis").include_tools.contains(&"cordis_inspect"));
        let minimal = get("minimal");
        assert!(minimal.include_tools.contains(&"shell"));
        assert!(minimal.include_tools.contains(&"read_image"));
        assert!(minimal.exclude_tools.contains(&"write_file"));
        assert!(minimal.exclude_tools.contains(&"edit_file"));
        let explorer = get("explorer");
        assert!(explorer.include_tools.contains(&"read_file"));
        assert!(explorer.include_tools.contains(&"grep"));
        assert!(explorer.include_tools.contains(&"glob"));
        assert!(explorer.include_tools.contains(&"lsp_diagnostics"));
        assert!(explorer.exclude_tools.contains(&"write_file"));
    }

    #[test]
    fn schema_describes_row_and_patch() {
        let s = dump_schema();
        assert!(s["$defs"]["Row"]["required"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_str() == Some("id")));
        assert_eq!(
            s["$defs"]["Patch"]["properties"]["op"]["enum"][0].as_str(),
            Some("replace")
        );
    }
}
