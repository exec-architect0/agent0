//! Human approval gate (fail-closed) + permission presets.
//!
//! Mirrors dsh's `ctx.approval` seam: tools listed in
//! `config.permissions.confirm_tools` need an answerer (registered by the
//! TUI/headless front-end via [`set_answerer`]) to allow them exactly once.
//! With no answerer registered — or any answer other than
//! [`ApprovalOutcome::AllowedOnce`] — the gate fails closed (deny).
//!
//! Integration: the tool dispatcher must call [`gate`] before executing any
//! tool named in `confirm_tools`, and sandbox/permission presets from
//! [`presets`] are surfaced by the `/profile` command / provider modal.

use crate::sandbox::SandboxMode;
use std::sync::{Arc, OnceLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ApprovalOutcome {
    AllowedOnce,
    Rejected,
    Cancelled,
    Unavailable,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ApprovalMode {
    #[default]
    Ask,
    Never,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApprovalRequest {
    pub tool: String,
    pub summary: String,
    pub agent_id: String,
}

type Answerer = Arc<dyn Fn(ApprovalRequest) -> ApprovalOutcome + Send + Sync>;

static ANSWERER: OnceLock<Answerer> = OnceLock::new();

/// Register the (single, process-wide) approval answerer. First registration
/// wins; later calls are ignored (a `OnceLock` has no replacement slot).
pub fn set_answerer(f: impl Fn(ApprovalRequest) -> ApprovalOutcome + Send + Sync + 'static) {
    let _ = ANSWERER.set(Arc::new(f));
}

pub fn has_answerer() -> bool {
    ANSWERER.get().is_some()
}

/// Pure gate core (unit-tested without a `Runner`): non-confirm tools always
/// pass; confirm tools pass only on an explicit [`ApprovalOutcome::AllowedOnce`].
pub fn gate_decision(
    confirm_list: &[String],
    tool: &str,
    answer: Option<ApprovalOutcome>,
) -> Result<(), String> {
    if !confirm_list.iter().any(|t| t == tool) {
        return Ok(());
    }
    match answer {
        Some(ApprovalOutcome::AllowedOnce) => Ok(()),
        Some(ApprovalOutcome::Rejected) => {
            Err(format!("approval denied for '{tool}' (fail-closed)"))
        }
        Some(ApprovalOutcome::Cancelled) => {
            Err(format!("approval cancelled for '{tool}' (fail-closed)"))
        }
        Some(ApprovalOutcome::Unavailable) | None => Err(format!(
            "approval required for '{tool}' but unavailable (fail-closed; configure permissions/answerer)"
        )),
    }
}

/// Fail-closed approval check for `tool` against `runner.config.permissions`.
/// Tools not in `confirm_tools` pass immediately (answerer not consulted).
/// `_args` is accepted for call-site symmetry / future summarisation; the
/// human-readable `summary` is what the answerer sees.
pub async fn gate(
    runner: &crate::agent::Runner,
    tool: &str,
    args: &serde_json::Value,
    summary: &str,
) -> Result<(), String> {
    let _ = args;
    // Yield once so a synchronous answerer callback never runs in the same
    // poll as the caller's dispatch step (and keeps this honestly async).
    tokio::task::yield_now().await;
    let confirm_list = &runner.config.permissions.confirm_tools;
    if !confirm_list.iter().any(|t| t == tool) {
        return Ok(());
    }
    let answer = ANSWERER.get().map(|f| {
        f(ApprovalRequest {
            tool: tool.to_string(),
            summary: summary.to_string(),
            agent_id: runner.agent_id.clone(),
        })
    });
    gate_decision(confirm_list, tool, answer)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ApprovalPreset {
    pub name: &'static str,
    pub description: &'static str,
    pub sandbox: SandboxMode,
    pub approval: ApprovalMode,
}

/// Named sandbox+approval presets (default first). `custom` is a derived
/// marker: at integration time it means "whatever the current
/// permissions/sandbox config already says", not a fixed mode pair.
pub fn presets() -> Vec<ApprovalPreset> {
    vec![
        ApprovalPreset {
            name: "workspace-write",
            description: "Default: writes confined to the workspace roots; \
                          confirmation required for tools in permissions.confirm_tools",
            sandbox: SandboxMode::WorkspaceWrite,
            approval: ApprovalMode::Ask,
        },
        ApprovalPreset {
            name: "danger-full-access",
            description: "No sandbox confinement and approvals never asked \
                          (explicit opt-in to full access)",
            sandbox: SandboxMode::DangerFullAccess,
            approval: ApprovalMode::Never,
        },
        ApprovalPreset {
            name: "read-only",
            description: "Read-only sandbox (writes denied except /tmp); \
                          confirmation required for listed tools",
            sandbox: SandboxMode::ReadOnly,
            approval: ApprovalMode::Ask,
        },
        ApprovalPreset {
            name: "custom",
            description: "Custom/derived: use the current permissions + sandbox \
                          configuration as-is (not a fixed preset)",
            sandbox: SandboxMode::WorkspaceWrite,
            approval: ApprovalMode::Ask,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn confirm() -> Vec<String> {
        vec!["shell".to_string(), "exit_plan_mode".to_string()]
    }

    #[test]
    fn gate_decision_allows_non_confirm_tool() {
        assert!(gate_decision(&confirm(), "read_file", None).is_ok());
        assert!(gate_decision(&confirm(), "read_file", Some(ApprovalOutcome::Rejected)).is_ok());
        assert!(gate_decision(&[], "shell", None).is_ok());
    }

    #[test]
    fn gate_decision_fails_closed_without_answer() {
        let e = gate_decision(&confirm(), "shell", None).unwrap_err();
        assert!(e.contains("approval required"), "{e}");
        assert!(e.contains("fail-closed"), "{e}");
        let e = gate_decision(&confirm(), "shell", Some(ApprovalOutcome::Unavailable)).unwrap_err();
        assert!(e.contains("fail-closed"), "{e}");
    }

    #[test]
    fn gate_decision_only_allowed_once_passes() {
        assert!(gate_decision(&confirm(), "shell", Some(ApprovalOutcome::AllowedOnce)).is_ok());
        let e = gate_decision(&confirm(), "shell", Some(ApprovalOutcome::Rejected)).unwrap_err();
        assert!(e.contains("denied"), "{e}");
        let e = gate_decision(&confirm(), "shell", Some(ApprovalOutcome::Cancelled)).unwrap_err();
        assert!(e.contains("cancelled"), "{e}");
    }

    #[test]
    fn approval_mode_defaults_to_ask() {
        assert_eq!(ApprovalMode::default(), ApprovalMode::Ask);
        assert_eq!(
            serde_json::to_value(ApprovalMode::Ask).unwrap(),
            serde_json::json!("ask")
        );
        assert_eq!(
            serde_json::from_str::<ApprovalOutcome>("\"allowed-once\"").unwrap(),
            ApprovalOutcome::AllowedOnce
        );
    }

    #[test]
    fn presets_cover_expected_profiles() {
        let ps = presets();
        let names: Vec<&str> = ps.iter().map(|p| p.name).collect();
        assert_eq!(
            names,
            [
                "workspace-write",
                "danger-full-access",
                "read-only",
                "custom"
            ]
        );
        let by = |n: &str| ps.iter().find(|p| p.name == n).expect(n);
        assert_eq!(by("workspace-write").sandbox, SandboxMode::WorkspaceWrite);
        assert_eq!(by("workspace-write").approval, ApprovalMode::Ask);
        assert_eq!(
            by("danger-full-access").sandbox,
            SandboxMode::DangerFullAccess
        );
        assert_eq!(by("danger-full-access").approval, ApprovalMode::Never);
        assert_eq!(by("read-only").sandbox, SandboxMode::ReadOnly);
        assert_eq!(by("read-only").approval, ApprovalMode::Ask);
        assert!(by("custom").description.contains("derived"));
    }
}
