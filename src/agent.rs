//! Recursive hierarchy, job groups, Monitor agent, scoped message board,
//! worktree isolation, agent runner loop, and compaction orchestration.
//!
//! The runner is the Rust port of dsh's agent-loop seam: step = one model
//! request + its tools; turn = zero or more steps until nothing is owed.
//! Board delivery is run-then-deliver (arrives with next tool result);
//! user hard-interrupt is immediate via a watch flag.

use crate::compaction::{
    boot_messages, build_compaction_prompt, deterministic_handoff, HandoffSummary,
};
use crate::config::{now_unix, Config, Protocol, ProviderConfig};
use crate::notebook::Notebook;
use crate::provider::{complete, ChatMessage, ToolCall};
use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::{mpsc, watch, Mutex};

// ---------------- Per-agent interrupt registry ----------------
//
// Each agent id owns an independent watch channel so interrupting/killing
// one agent never stops its parent or siblings (the old shared parent
// receiver made a parent interrupt cascade into every child). Spawn paths
// subscribe to the child's own channel; kill paths signal it.

static INTERRUPTS: std::sync::OnceLock<std::sync::Mutex<HashMap<String, watch::Sender<bool>>>> =
    std::sync::OnceLock::new();

fn interrupts_map() -> &'static std::sync::Mutex<HashMap<String, watch::Sender<bool>>> {
    INTERRUPTS.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

fn lock_interrupts() -> std::sync::MutexGuard<'static, HashMap<String, watch::Sender<bool>>> {
    interrupts_map()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Get (creating on first use) the interrupt sender for `agent_id`.
/// The entry lives for the process lifetime; `send_modify` semantics in
/// the signal/clear helpers update the value even with no live receiver.
pub fn interrupt_sender_for(agent_id: &str) -> watch::Sender<bool> {
    let mut map = lock_interrupts();
    map.entry(agent_id.to_string())
        .or_insert_with(|| watch::channel(false).0)
        .clone()
}

/// Signal `agent_id`'s own interrupt channel. Returns true when the agent
/// was registered (value set to `true` even if no receiver is live yet).
pub fn signal_agent_interrupt(agent_id: &str) -> bool {
    let map = lock_interrupts();
    match map.get(agent_id) {
        Some(tx) => {
            tx.send_modify(|v| *v = true);
            true
        }
        None => false,
    }
}

/// Signal interrupt channels for every registered id in `ids`;
/// returns how many were registered (and set).
pub fn signal_agents_interrupt(ids: &[String]) -> usize {
    ids.iter().filter(|id| signal_agent_interrupt(id)).count()
}

/// Clear `agent_id`'s interrupt flag (no-op when unregistered). Does not
/// remove the entry, so receivers subscribed earlier keep working.
pub fn clear_agent_interrupt(agent_id: &str) {
    let map = lock_interrupts();
    if let Some(tx) = map.get(agent_id) {
        tx.send_modify(|v| *v = false);
    }
}

/// Interrupt receiver for `agent_id`'s OWN registry channel
/// (`interrupt_sender_for(agent_id).subscribe()`).
///
/// Every long-lived `Runner` must use this — in particular the main-chat
/// Runner (constructed in `tui.rs`) and the SDK `LiveSession` runner
/// (`sdk.rs`) — instead of a private `watch::channel(false)`. Kill /
/// pause / stop paths signal the registry channel for the agent id
/// (see `Registry::kill_agent_in_place`, `pause_agent`, `stop_agent`);
/// a runner subscribed to a private channel never sees those signals,
/// so its provider-call `tokio::select!` cannot abort mid-call.
///
/// This helper only subscribes; it does NOT clear a latched flag.
/// Callers starting a fresh turn must call `clear_agent_interrupt`
/// first (a paused/killed agent's
/// latch would otherwise abort the new turn at its first step check).
/// `spawn_subagent_streaming` already clears on spawn for sub-agents.
pub fn runner_interrupt(agent_id: &str) -> watch::Receiver<bool> {
    interrupt_sender_for(agent_id).subscribe()
}

// ---------------- Registry: agents + job groups ----------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum AgentStatus {
    Running,
    Paused,
    Stopped,
    Completed,
    Archived,
    SleepingMonitor,
    Killed,
}
impl AgentStatus {
    pub fn label(&self) -> &'static str {
        match self {
            AgentStatus::Running => "RUNNING",
            AgentStatus::Paused => "PAUSED",
            AgentStatus::Stopped => "STOPPED",
            AgentStatus::Completed => "COMPLETED",
            AgentStatus::Archived => "ARCHIVED",
            AgentStatus::SleepingMonitor => "SLEEPING (monitor)",
            AgentStatus::Killed => "KILLED",
        }
    }

    /// User-facing stage for this status (see [`stage_of`]).
    pub fn stage(&self) -> &'static str {
        stage_of(self)
    }

    /// Terminal status: `Completed`/`Stopped`/`Archived`/`Killed` agents
    /// are finished (kill paths additionally preserve `Completed`).
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            AgentStatus::Completed
                | AgentStatus::Stopped
                | AgentStatus::Archived
                | AgentStatus::Killed
        )
    }
}

/// Map an agent status to its user-facing stage label:
/// Running/SleepingMonitor -> `"in progress"`, Completed -> `"successful"`,
/// Stopped -> `"failed"`, Killed -> `"killed"`,
/// Paused/Archived -> `"inactive"`.
pub fn stage_of(st: &AgentStatus) -> &'static str {
    match st {
        AgentStatus::Running | AgentStatus::SleepingMonitor => "in progress",
        AgentStatus::Completed => "successful",
        AgentStatus::Stopped => "failed",
        AgentStatus::Killed => "killed",
        AgentStatus::Paused | AgentStatus::Archived => "inactive",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum JobGroupState {
    Running,
    Stopped,
    Completed,
    Archived,
    Killed,
}
impl JobGroupState {
    pub fn label(&self) -> &'static str {
        match self {
            JobGroupState::Running => "RUNNING",
            JobGroupState::Stopped => "STOPPED",
            JobGroupState::Completed => "COMPLETED",
            JobGroupState::Archived => "ARCHIVED",
            JobGroupState::Killed => "KILLED",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentState {
    pub id: String,
    pub level: u32,
    pub parent: Option<String>,
    pub job_group: Option<String>,
    pub title: String,
    pub task: String,
    pub status: AgentStatus,
    pub cwd: String,
    pub worktree: Option<String>,
    pub notebook_dir: String,
    pub is_monitor: bool,
    pub paused_mid_run: bool,
    pub created_unix: u64,
    pub last_activity_unix: u64,
    /// Set when woken after parent completed (agent must re-verify files).
    pub wake_note: Option<String>,
    /// G7: set via Alt+C / request_compaction tool; the runner consumes it
    /// at the next step boundary (stabilize + compact, overriding G1 gate).
    #[serde(default)]
    pub compact_requested: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobGroup {
    pub id: String,
    pub parent_agent: String,
    pub state: JobGroupState,
    pub monitor: Option<String>,
    pub peers: Vec<String>,
    pub task: String,
    pub disjoint_paths: Vec<String>,
    pub worktree_isolated: bool,
    pub created_unix: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Registry {
    #[serde(default)]
    pub agents: HashMap<String, AgentState>,
    #[serde(default)]
    pub groups: HashMap<String, JobGroup>,
    #[serde(default)]
    pub counter: u64,
}

impl Registry {
    pub fn load() -> Result<Self> {
        let p = registry_path();
        if p.exists() {
            let s = std::fs::read_to_string(&p).unwrap_or_default();
            if let Ok(r) = serde_json::from_str::<Registry>(&s) {
                return Ok(r);
            }
        }
        Ok(Self {
            agents: HashMap::new(),
            groups: HashMap::new(),
            counter: 0,
        })
    }
    pub fn save(&self) -> Result<()> {
        let p = registry_path();
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent)?;
            crate::config::make_private_dir(parent);
        }
        let tmp = p.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4().simple()));
        std::fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        std::fs::rename(&tmp, &p)?;
        Ok(())
    }
    fn next_id(&mut self, prefix: &str) -> String {
        self.counter += 1;
        format!("{prefix}-{}", self.counter)
    }

    pub fn create_main_agent(&mut self, cwd: &Path, title: &str) -> String {
        let id = self.next_id("agent");
        let nb_dir = notebook_root().join(&id);
        self.agents.insert(
            id.clone(),
            AgentState {
                id: id.clone(),
                level: 0,
                parent: None,
                job_group: None,
                title: title.to_string(),
                task: title.to_string(),
                // Idle at birth: a fresh chat root has no runner, so it
                // must never read Running (sidebar/graph spinner) until
                // `mark_root_running` flips it at turn start.
                status: AgentStatus::Completed,
                cwd: cwd.display().to_string(),
                worktree: None,
                notebook_dir: nb_dir.display().to_string(),
                is_monitor: false,
                paused_mid_run: false,
                created_unix: now_unix(),
                last_activity_unix: now_unix(),
                wake_note: None,
                compact_requested: false,
            },
        );
        let _ = self.save();
        id
    }

    /// Create a job group: optional Monitor/Lead + N peers.
    /// Multi-agent groups (>=2 peers) always get a monitor. Peers get git
    /// worktrees when `worktree_isolated`, else disjoint-path mode.
    pub fn create_job_group(
        &mut self,
        parent_id: &str,
        task: &str,
        peer_tasks: &[String],
        disjoint_paths: &[String],
        worktree_isolated: bool,
        cwd: &Path,
    ) -> Result<(String, Option<String>, Vec<String>)> {
        let parent_level = self.agents.get(parent_id).map(|a| a.level).unwrap_or(0);
        let group_id = self.next_id("group");
        let level = parent_level + 1;

        // Preflight (11a): allocate ids, then create ALL worktrees BEFORE
        // inserting any agent. On failure remove the worktrees created so
        // far and return Err — delegate surfaces it; NO silent fallback to
        // shared-cwd writers.
        let monitor_id = if peer_tasks.len() >= 2 {
            Some(self.next_id("agent"))
        } else {
            None
        };
        let peer_ids: Vec<String> = peer_tasks.iter().map(|_| self.next_id("agent")).collect();
        // Honour explicit worktree isolation even for a single peer: the
        // caller defaults this to len>1, but explicit=true must mean true.
        let want_worktrees = worktree_isolated;
        let mut worktree_by_peer: HashMap<String, String> = HashMap::new();
        if want_worktrees {
            let mut created: Vec<String> = Vec::new();
            for pid in &peer_ids {
                match ensure_worktree(cwd, pid) {
                    Ok(dest) => {
                        created.push(dest.clone());
                        worktree_by_peer.insert(pid.clone(), dest);
                    }
                    Err(e) => {
                        for d in &created {
                            let _ = std::process::Command::new("git")
                                .args(["worktree", "remove", "--force", d])
                                .current_dir(cwd)
                                .output();
                        }
                        return Err(e.context(format!(
                            "worktree preflight failed for peer {pid}; group {group_id} not created"
                        )));
                    }
                }
            }
        }
        // Actual isolation reflects what was really provisioned.
        let actual_worktree_isolated = want_worktrees && !worktree_by_peer.is_empty();

        if let Some(mid) = &monitor_id {
            self.agents.insert(mid.clone(), AgentState {
                id: mid.clone(),
                level,
                parent: Some(parent_id.to_string()),
                job_group: Some(group_id.clone()),
                title: format!("Monitor for {}", group_id),
                task: format!("Align tasks/boundaries, then sleep. Wakes on escalate_to_lead, watchdog, or group completion. Original task: {task}"),
                status: AgentStatus::SleepingMonitor,
                cwd: cwd.display().to_string(),
                worktree: None,
                notebook_dir: notebook_root().join(mid).display().to_string(),
                is_monitor: true,
                paused_mid_run: false,
                created_unix: now_unix(),
                last_activity_unix: now_unix(),
                wake_note: None,
                compact_requested: false,
            });
        }

        let mut peers = Vec::new();
        for (i, pt) in peer_tasks.iter().enumerate() {
            let pid = &peer_ids[i];
            let worktree = worktree_by_peer.get(pid).cloned();
            let agent_cwd = worktree
                .clone()
                .map(PathBuf::from)
                .unwrap_or_else(|| cwd.to_path_buf());
            self.agents.insert(
                pid.clone(),
                AgentState {
                    id: pid.clone(),
                    level,
                    parent: Some(parent_id.to_string()),
                    job_group: Some(group_id.clone()),
                    title: format!("peer {}", i + 1),
                    task: pt.clone(),
                    status: AgentStatus::Running,
                    cwd: agent_cwd.display().to_string(),
                    worktree,
                    notebook_dir: notebook_root().join(pid).display().to_string(),
                    is_monitor: false,
                    paused_mid_run: false,
                    created_unix: now_unix(),
                    last_activity_unix: now_unix(),
                    wake_note: None,
                    compact_requested: false,
                },
            );
            peers.push(pid.clone());
        }

        self.groups.insert(
            group_id.clone(),
            JobGroup {
                id: group_id.clone(),
                parent_agent: parent_id.to_string(),
                state: JobGroupState::Running,
                monitor: monitor_id.clone(),
                peers: peers.clone(),
                task: task.to_string(),
                disjoint_paths: disjoint_paths.to_vec(),
                worktree_isolated: actual_worktree_isolated,
                created_unix: now_unix(),
            },
        );
        self.save()?;
        Ok((group_id, monitor_id, peers))
    }

    pub fn pause_agent(&mut self, id: &str) -> Result<String> {
        let a = self
            .agents
            .get_mut(id)
            .ok_or_else(|| anyhow!("no agent {id}"))?;
        // Terminal guard (like kill/complete): pause must never overwrite
        // a finished Completed/Killed agent.
        if matches!(a.status, AgentStatus::Completed | AgentStatus::Killed) {
            let label = a.status.label();
            return Ok(format!(
                "agent {id} already terminal ({label}) (pause no-op)"
            ));
        }
        a.status = AgentStatus::Paused;
        a.paused_mid_run = true;
        a.last_activity_unix = now_unix();
        self.save()?;
        // Signal the agent's own interrupt channel so a live runner aborts
        // its in-flight provider call at the next select point, not only at
        // the next step boundary. Latch via `interrupt_sender_for` (like
        // kill) so receivers subscribed later also see it; spawn paths
        // clear it on (re)spawn.
        interrupt_sender_for(id).send_modify(|v| *v = true);
        Ok(format!(
            "agent {id} PAUSED (mid-run state preserved; Wake resumes in place)"
        ))
    }
    pub fn stop_agent(&mut self, id: &str) -> Result<String> {
        let a = self
            .agents
            .get_mut(id)
            .ok_or_else(|| anyhow!("no agent {id}"))?;
        if matches!(a.status, AgentStatus::Completed | AgentStatus::Killed) {
            let label = a.status.label();
            return Ok(format!(
                "agent {id} already terminal ({label}) (stop no-op)"
            ));
        }
        a.status = AgentStatus::Stopped;
        a.paused_mid_run = false;
        self.save()?;
        // See pause_agent: latch the agent's own interrupt channel.
        interrupt_sender_for(id).send_modify(|v| *v = true);
        Ok(format!("agent {id} STOPPED"))
    }
    pub fn archive_agent(&mut self, id: &str) -> Result<String> {
        let a = self
            .agents
            .get_mut(id)
            .ok_or_else(|| anyhow!("no agent {id}"))?;
        if matches!(a.status, AgentStatus::Completed | AgentStatus::Killed) {
            let label = a.status.label();
            return Ok(format!(
                "agent {id} already terminal ({label}) (archive no-op)"
            ));
        }
        a.status = AgentStatus::Archived;
        self.save()?;
        // Same mid-provider-call abort as pause/stop.
        interrupt_sender_for(id).send_modify(|v| *v = true);
        Ok(format!("agent {id} ARCHIVED (notebook preserved on disk)"))
    }
    pub fn complete_agent(&mut self, id: &str) -> Result<String> {
        let a = self
            .agents
            .get_mut(id)
            .ok_or_else(|| anyhow!("no agent {id}"))?;
        // Funnel guard: a Killed agent is dead — completion paths (spawn
        // Ok branch, main/TUI root settle) must never resurrect it to
        // Completed, even if a caller forgot its own Running-only check.
        if a.status == AgentStatus::Killed {
            return Ok(format!("agent {id} already KILLED (complete no-op)"));
        }
        if a.status == AgentStatus::Completed {
            return Ok(format!("agent {id} already COMPLETED"));
        }
        a.status = AgentStatus::Completed;
        a.paused_mid_run = false;
        self.save()?;
        Ok(format!("agent {id} COMPLETED"))
    }

    /// Method form of the free [`mark_running`] (start-of-turn Running set).
    pub fn mark_running(&mut self, id: &str) -> bool {
        mark_running(self, id)
    }

    /// Kill transition without persisting (group/revert callers save once).
    /// `Completed`/`Killed` are terminal here and stay unchanged.
    /// Returns true when the agent actually transitioned to `Killed`.
    fn kill_agent_in_place(&mut self, id: &str) -> bool {
        let Some(a) = self.agents.get_mut(id) else {
            return false;
        };
        if matches!(a.status, AgentStatus::Completed | AgentStatus::Killed) {
            return false;
        }
        a.status = AgentStatus::Killed;
        a.paused_mid_run = false;
        a.last_activity_unix = now_unix();
        // Stop the live runner (if any) on its own channel. Central here so
        // kill_agent, kill_group and revert descendants all signal. Use
        // `interrupt_sender_for` (not plain `signal_agent_interrupt`) so the
        // latch is set even when the runner has not registered yet (e.g. a
        // peer killed during delegate monitor-alignment, before spawn):
        // the entry then exists for any later subscriber.
        interrupt_sender_for(id).send_modify(|v| *v = true);
        true
    }

    /// User kill: status -> `Killed` unless already terminal
    /// `Completed`/`Killed` (those stay, reported as unchanged). Persists
    /// and recomputes the agent's job-group state.
    pub fn kill_agent(&mut self, id: &str) -> Result<String> {
        let gid = self
            .agents
            .get(id)
            .ok_or_else(|| anyhow!("no agent {id}"))?
            .job_group
            .clone();
        if !self.kill_agent_in_place(id) {
            let st = self.agents.get(id).map(|a| a.status);
            return Ok(match st {
                Some(AgentStatus::Completed) => {
                    format!("agent {id} already COMPLETED (kill no-op)")
                }
                Some(AgentStatus::Killed) => format!("agent {id} already KILLED (kill no-op)"),
                _ => format!("agent {id} unchanged by kill"),
            });
        }
        if let Some(gid) = gid {
            recompute_group_state(self, &gid);
        }
        self.save()?;
        Ok(format!("agent {id} KILLED"))
    }

    /// Kill a whole job group: monitor + every peer go through kill_agent
    /// semantics (terminal Completed/Killed agents stay), then the group
    /// state becomes `Killed` — except a `Completed` group stays `Completed`.
    pub fn kill_group(&mut self, gid: &str) -> Result<String> {
        let (monitor, peers) = {
            let g = self
                .groups
                .get(gid)
                .ok_or_else(|| anyhow!("no group {gid}"))?;
            (g.monitor.clone(), g.peers.clone())
        };
        let mut targets: Vec<String> = Vec::new();
        if let Some(m) = &monitor {
            targets.push(m.clone());
        }
        for p in &peers {
            if !targets.contains(p) {
                targets.push(p.clone());
            }
        }
        let mut killed: Vec<String> = Vec::new();
        for id in &targets {
            if self.kill_agent_in_place(id) {
                killed.push(id.clone());
            }
        }
        let group_note = {
            let g = self.groups.get_mut(gid).unwrap();
            if g.state == JobGroupState::Completed {
                "group stays COMPLETED".to_string()
            } else {
                g.state = JobGroupState::Killed;
                "group -> KILLED".to_string()
            }
        };
        self.save()?;
        Ok(format!(
            "group {gid} KILLED ({group_note}); killed agents: [{}]",
            killed.join(", ")
        ))
    }

    /// Wake a preserved sub-agent. Injects lifecycle note into its notebook:
    /// paused-mid-run vs woken-after-parent-completed (re-verify files).
    pub fn wake_agent(&mut self, id: &str) -> Result<String> {
        let (note, parent_completed) = {
            let a = self
                .agents
                .get(id)
                .ok_or_else(|| anyhow!("no agent {id}"))?;
            if a.status == AgentStatus::Running {
                anyhow::bail!("agent {id} is already RUNNING (wake would double-spawn its runner)");
            }
            if a.status == AgentStatus::Killed {
                // Dead is dead: a killed agent can never be woken/resumed.
                // (Previously this flipped Killed -> Running and the spawn
                // cleared its interrupt, resurrecting the sub-agent.)
                anyhow::bail!("agent {id} is KILLED (dead agents cannot be woken)");
            }
            let parent_completed = match &a.parent {
                Some(pid) => self
                    .agents
                    .get(pid)
                    .map(|p| {
                        matches!(
                            p.status,
                            AgentStatus::Completed
                                | AgentStatus::Stopped
                                | AgentStatus::Archived
                                | AgentStatus::Killed
                        )
                    })
                    .unwrap_or(false),
                None => false,
            };
            let note = if a.paused_mid_run {
                "LIFECYCLE: you were PAUSED MID-RUN. Resume exactly where you stopped; re-check files you were editing before assuming state.".to_string()
            } else if parent_completed {
                "LIFECYCLE: you are being woken AFTER YOUR PARENT RUN COMPLETED. Re-verify every file you modified (they may have changed since); do not trust stale notebook previews — use notebook_search / read_slice / git diff.".to_string()
            } else {
                "LIFECYCLE: woken from preserved state. Re-verify modified files before continuing."
                    .to_string()
            };
            (note, parent_completed)
        };
        let _ = parent_completed;
        {
            let a = self.agents.get_mut(id).unwrap();
            a.status = AgentStatus::Running;
            a.wake_note = Some(note.clone());
            a.last_activity_unix = now_unix();
        }
        self.save()?;
        // Inject into the agent's notebook (append-only note cell).
        if let Ok(mut nb) = Notebook::open(id, &notebook_root()) {
            nb.append_note("wake", None, "lifecycle wake note", &note);
        }
        Ok(format!("agent {id} woken.\n{note}"))
    }

    pub fn touch(&mut self, id: &str) {
        if let Some(a) = self.agents.get_mut(id) {
            a.last_activity_unix = now_unix();
        }
    }

    pub fn set_group_state(&mut self, gid: &str, state: JobGroupState) -> Result<String> {
        // 11b transitions: ARCHIVED from any; COMPLETED/STOPPED only from
        // RUNNING; RUNNING only from STOPPED. Anything else is an error.
        let label = {
            let g = self
                .groups
                .get_mut(gid)
                .ok_or_else(|| anyhow!("no group {gid}"))?;
            let valid = match state {
                JobGroupState::Archived => true,
                JobGroupState::Killed => {
                    matches!(g.state, JobGroupState::Running | JobGroupState::Stopped)
                }
                JobGroupState::Completed | JobGroupState::Stopped => {
                    g.state == JobGroupState::Running
                }
                JobGroupState::Running => g.state == JobGroupState::Stopped,
            };
            if !valid {
                anyhow::bail!(
                    "invalid group transition {:?} -> {:?} for {gid}",
                    g.state,
                    state
                );
            }
            g.state = state;
            format!("{:?}", g.state)
        };
        self.save()?;
        Ok(format!("group {gid} -> {label}"))
    }

    /// G7: flag an agent for compaction at its next step boundary
    /// (Alt+C / request_compaction). Pub for TUI's caged task / tools.
    pub fn request_compaction(&mut self, id: &str) -> Result<String> {
        let a = self
            .agents
            .get_mut(id)
            .ok_or_else(|| anyhow!("no agent {id}"))?;
        a.compact_requested = true;
        a.last_activity_unix = now_unix();
        self.save()?;
        Ok(format!("agent {id} flagged for compaction at next step"))
    }

    /// Alias/read helper: set the compaction flag, returning success.
    pub fn set_compact_requested(&mut self, id: &str) -> bool {
        match self.agents.get_mut(id) {
            Some(a) => {
                a.compact_requested = true;
                true
            }
            None => false,
        }
    }

    /// Read-and-clear the compaction flag (runner step-top check, G7).
    pub fn consume_compact_requested(&mut self, id: &str) -> bool {
        match self.agents.get_mut(id) {
            Some(a) if a.compact_requested => {
                a.compact_requested = false;
                let _ = self.save();
                true
            }
            _ => false,
        }
    }

    /// Method form of the free `recompute_group_state` below.
    pub fn recompute_group_state(&mut self, gid: &str) {
        recompute_group_state(self, gid)
    }

    /// Stall watchdog: running agents idle beyond threshold wake their monitor.
    pub fn stalled_agents(&self, threshold_secs: u64) -> Vec<String> {
        let now = now_unix();
        self.agents
            .values()
            .filter(|a| {
                a.status == AgentStatus::Running
                    && now.saturating_sub(a.last_activity_unix) > threshold_secs
            })
            .map(|a| a.id.clone())
            .collect()
    }

    pub fn monitor_of(&self, agent_id: &str) -> Option<String> {
        let gid = self.agents.get(agent_id)?.job_group.clone()?;
        self.groups.get(&gid)?.monitor.clone()
    }
}

/// Start-of-turn transition to `Running` for `id`: sets `Running`
/// (clearing `paused_mid_run`, touching activity, persisting) unless the
/// agent is terminal `Killed` (or a non-root `Completed` subagent), in
/// which case it is left unchanged. Returns true when the agent is now
/// `Running`.
///
/// Roots (level 0, no parent, no job group) are the exception: they rest
/// at `Completed` between turns and are reused by every later turn, so
/// a root `Completed` flips back to `Running` here. Subagent `Completed`
/// stays terminal — wake/complete paths must never resurrect it.
///
/// Main/TUI turn starters should call this instead of flipping status
/// inline: it is the single funnel that keeps terminal agents from
/// being resurrected to Running at turn start.
pub fn mark_running(reg: &mut Registry, id: &str) -> bool {
    let Some(a) = reg.agents.get_mut(id) else {
        return false;
    };
    let is_root = a.level == 0 && a.parent.is_none() && a.job_group.is_none();
    if a.status == AgentStatus::Killed || (a.status == AgentStatus::Completed && !is_root) {
        return false;
    }
    a.status = AgentStatus::Running;
    a.paused_mid_run = false;
    a.last_activity_unix = now_unix();
    let _ = reg.save();
    true
}

/// Model-visible agent reference: `display_full` primary (`L1G1A1`), raw
/// id in parens once for tooling (`L1G1A1 (agent-96)`). Falls back to the
/// raw id alone when the agent is unknown (`L?G?A?`).
pub fn display_named(reg: &Registry, agent_id: &str) -> String {
    let full = crate::ui_graph::display_full(reg, agent_id);
    if full == "L?G?A?" {
        agent_id.to_string()
    } else {
        full.to_string()
    }
}

/// Snapshot of `id -> display_full` for every registered agent. Callers
/// take this BEFORE locking the board (lock order registry -> board).
pub fn display_name_map(reg: &Registry) -> HashMap<String, String> {
    reg.agents
        .keys()
        .map(|id| (id.clone(), crate::ui_graph::display_full(reg, id)))
        .collect()
}

/// `display_full (raw-id)` from a [`display_name_map`] snapshot (raw id
/// alone when the id is absent from the snapshot).
pub fn named_from_map(names: &HashMap<String, String>, agent_id: &str) -> String {
    match names.get(agent_id) {
        Some(full) if full != "L?G?A?" => full.to_string(),
        _ => agent_id.to_string(),
    }
}

pub fn display_named_scoped(reg: &Registry, root_agent_id: &str, agent_id: &str) -> String {
    crate::ui_graph::display_full_scoped(reg, root_agent_id, agent_id)
}

pub fn display_name_map_scoped(reg: &Registry, root_agent_id: &str) -> HashMap<String, String> {
    crate::ui_graph::chat_subtree(reg, root_agent_id)
        .into_iter()
        .filter(|entry| entry.role != crate::ui_graph::GraphRole::Boundary)
        .map(|entry| {
            (
                entry.id.clone(),
                crate::ui_graph::display_full_scoped(reg, root_agent_id, &entry.id),
            )
        })
        .collect()
}

pub fn named_from_map_scoped(
    names: &HashMap<String, String>,
    _root_agent_id: &str,
    agent_id: &str,
) -> String {
    match names.get(agent_id) {
        Some(full) if full != "L?G?A?" => full.clone(),
        _ => "A?".to_string(),
    }
}

/// 11b: central group-state derivation from peer statuses. ARCHIVED and
/// KILLED are sticky. 0 peers -> Completed (delegate validates non-empty,
/// so rare); KILLED wins whenever no peer is `Running` and at least one
/// peer is `Killed`; all peers Completed -> Completed; all terminal with
/// any Stopped -> Stopped; all terminal otherwise -> Completed; else
/// Running. Caller persists (save) — spawn paths already save after recompute.
pub fn recompute_group_state(reg: &mut Registry, gid: &str) {
    let Some(g) = reg.groups.get(gid) else {
        return;
    };
    if matches!(g.state, JobGroupState::Archived | JobGroupState::Killed) {
        return;
    }
    let peers = g.peers.clone();
    let next = if peers.is_empty() {
        JobGroupState::Completed
    } else {
        let mut all_completed = true;
        let mut all_terminal = true;
        let mut any_stopped = false;
        let mut any_killed = false;
        let mut any_running = false;
        for p in &peers {
            match reg.agents.get(p).map(|a| a.status) {
                Some(AgentStatus::Completed) => {}
                Some(AgentStatus::Stopped) => {
                    all_completed = false;
                    any_stopped = true;
                }
                Some(AgentStatus::Killed) => {
                    all_completed = false;
                    any_killed = true;
                }
                Some(AgentStatus::Archived) => {
                    all_completed = false;
                }
                Some(AgentStatus::Running) => {
                    all_completed = false;
                    all_terminal = false;
                    any_running = true;
                }
                _ => {
                    all_completed = false;
                    all_terminal = false;
                }
            }
        }
        if any_killed && !any_running {
            JobGroupState::Killed
        } else if all_completed {
            JobGroupState::Completed
        } else if all_terminal && any_stopped {
            JobGroupState::Stopped
        } else if all_terminal {
            JobGroupState::Completed
        } else {
            JobGroupState::Running
        }
    };
    if let Some(g) = reg.groups.get_mut(gid) {
        g.state = next;
    }
}

/// 11i: startup zombie sweep — sub-agents left RUNNING by a dead process
/// are Paused (mid-run, possibly). Returns the count reconciled.
pub fn reconcile_zombies(reg: &mut Registry) -> usize {
    let mut n = 0;
    for a in reg.agents.values_mut() {
        if a.level >= 1 && a.status == AgentStatus::Running {
            a.status = AgentStatus::Paused;
            a.paused_mid_run = true;
            n += 1;
        }
    }
    if n > 0 {
        let _ = reg.save();
    }
    n
}

pub fn registry_path() -> PathBuf {
    crate::config::state_dir().join("registry.json")
}
pub fn notebook_root() -> PathBuf {
    crate::config::state_dir().join("notebooks")
}
pub fn board_path() -> PathBuf {
    crate::config::state_dir().join("board.json")
}

// ---------------- Git worktree isolation ----------------

/// Pure argv builder for `git worktree add` (11a): branch `wt/<agent_id>`
/// is created with `-b` at HEAD, or reused (no `-b`) when it already exists.
pub fn worktree_add_args(agent_id: &str, dest: &Path, create_branch: bool) -> Vec<String> {
    let branch = format!("wt/{agent_id}");
    if create_branch {
        vec![
            "worktree".to_string(),
            "add".to_string(),
            "-b".to_string(),
            branch,
            dest.display().to_string(),
            "HEAD".to_string(),
        ]
    } else {
        vec![
            "worktree".to_string(),
            "add".to_string(),
            dest.display().to_string(),
            branch,
        ]
    }
}

fn git_branch_exists(repo: &Path, branch: &str) -> bool {
    std::process::Command::new("git")
        .args(["rev-parse", "--verify", &format!("refs/heads/{branch}")])
        .current_dir(repo)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

pub fn ensure_worktree(repo: &Path, agent_id: &str) -> Result<String> {
    let wt_root = crate::config::state_dir().join("worktrees");
    std::fs::create_dir_all(&wt_root)?;
    let dest = wt_root.join(agent_id);
    if dest.exists() {
        return Ok(dest.display().to_string());
    }
    // 11a: `git worktree add -b wt/<agent_id> <dest> HEAD`; if the branch
    // already exists (retry), add without -b to reuse it.
    let branch = format!("wt/{agent_id}");
    let create_branch = !git_branch_exists(repo, &branch);
    let args = worktree_add_args(agent_id, &dest, create_branch);
    let out = std::process::Command::new("git")
        .args(&args)
        .current_dir(repo)
        .output()?;
    if !out.status.success() {
        return Err(anyhow!(
            "git worktree add failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(dest.display().to_string())
}

/// 11a: commit a peer's worktree onto its `wt/<agent_id>` branch and merge
/// it into the parent work tree (`--no-ff`). Clean tree -> Ok("no changes").
/// Merge conflict -> Err(combined git output) for the caller to report.
pub fn merge_agent_worktree(parent_cwd: &Path, agent_id: &str, worktree: &Path) -> Result<String> {
    let git = |dir: &Path, args: &[&str]| -> std::io::Result<std::process::Output> {
        std::process::Command::new("git")
            .args(args)
            .current_dir(dir)
            .output()
    };
    let _ = git(worktree, &["add", "-A"])?;
    let status = git(worktree, &["status", "--porcelain"])?;
    if String::from_utf8_lossy(&status.stdout).trim().is_empty() {
        return Ok("no changes".to_string());
    }
    let commit_msg = format!("agent0: {agent_id} work");
    let commit = git(worktree, &["commit", "-m", &commit_msg])?;
    if !commit.status.success() {
        return Err(anyhow!(
            "worktree commit failed for {agent_id}: {}{}",
            String::from_utf8_lossy(&commit.stdout),
            String::from_utf8_lossy(&commit.stderr)
        ));
    }
    let branch = format!("wt/{agent_id}");
    let merge_msg = format!("agent0: merge {agent_id}");
    let merged = git(parent_cwd, &["merge", "--no-ff", "-m", &merge_msg, &branch])?;
    let mut combined = String::from_utf8_lossy(&merged.stdout).to_string();
    combined.push_str(&String::from_utf8_lossy(&merged.stderr));
    if !merged.status.success() {
        return Err(anyhow!(combined.trim().to_string()));
    }
    let trimmed = combined.trim();
    Ok(if trimmed.is_empty() {
        format!("merged {branch} into {}", parent_cwd.display())
    } else {
        trimmed.to_string()
    })
}

pub fn git_snapshot(cwd: &Path) -> String {
    let run = |args: &[&str]| -> String {
        match std::process::Command::new("git")
            .args(args)
            .current_dir(cwd)
            .output()
        {
            Ok(o) => {
                let mut s = String::from_utf8_lossy(&o.stdout).to_string();
                s.push_str(&String::from_utf8_lossy(&o.stderr));
                s.trim().to_string()
            }
            Err(e) => format!("(git unavailable: {e})"),
        }
    };
    let inside = run(&["rev-parse", "--is-inside-work-tree"]);
    if inside != "true" {
        return format!(
            "cwd: {}\n(not a git work tree — disjoint-path coordination only)\nHEAD: (none)\nenv: os={} arch={}",
            cwd.display(),
            std::env::consts::OS,
            std::env::consts::ARCH
        );
    }
    let tool_ver = |prog: &str, args: &[&str]| -> String {
        match std::process::Command::new(prog).args(args).output() {
            Ok(o) => String::from_utf8_lossy(&o.stdout).trim().to_string(),
            Err(_) => format!("{prog}: (not found)"),
        }
    };
    format!(
        "cwd: {}\nbranch: {}\nHEAD: {}\nstatus:\n{}\ndiff --stat:\n{}\nenv: os={} arch={} rustc={} cargo={}",
        cwd.display(),
        run(&["branch", "--show-current"]),
        run(&["rev-parse", "--short", "HEAD"]),
        run(&["status", "--porcelain"]),
        run(&["diff", "--stat"]),
        std::env::consts::OS,
        std::env::consts::ARCH,
        tool_ver("rustc", &["--version"]),
        tool_ver("cargo", &["--version"]),
    )
}

// ---------------- Scoped message board ----------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoardMessage {
    pub id: String,
    pub from: String,
    pub to: String,
    pub group: Option<String>,
    pub body: String,
    pub delivered: bool,
    pub created_unix: u64,
    /// Set when routing had to go via monitor/parent (cross-group attempt).
    pub routed_via: Option<String>,
    /// 11h: the originally-intended recipient when rerouted cross-group.
    #[serde(default)]
    pub original_to: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MessageBoard {
    #[serde(default)]
    pub messages: Vec<BoardMessage>,
}

/// Monitor an agent-to-agent send must route through, if any: a non-lead
/// group member (peer, not the monitor) may not message its group delegator
/// (`parent_agent`) directly, and the delegator may not message a non-lead
/// peer directly — both go via the group monitor. Returns None for every
/// other pair (including monitor<->anyone, peer<->peer, and groups without
/// a monitor, which have nothing to route via).
fn monitor_route_target(reg: &Registry, from: &str, to: &str) -> Option<String> {
    let from_agent = reg.agents.get(from)?;
    let to_agent = reg.agents.get(to)?;
    // Peer -> delegator parent.
    if !from_agent.is_monitor {
        if let Some(gid) = &from_agent.job_group {
            if let Some(g) = reg.groups.get(gid) {
                if g.parent_agent == to {
                    if let Some(m) = &g.monitor {
                        if m != from {
                            return Some(m.clone());
                        }
                    }
                }
            }
        }
    }
    // Delegator parent -> peer.
    if !to_agent.is_monitor {
        if let Some(gid) = &to_agent.job_group {
            if let Some(g) = reg.groups.get(gid) {
                if g.parent_agent == from && g.peers.contains(&to_agent.id) {
                    if let Some(m) = &g.monitor {
                        if m != to {
                            return Some(m.clone());
                        }
                    }
                }
            }
        }
    }
    None
}

impl MessageBoard {
    pub fn load() -> Self {
        let p = board_path();
        if p.exists() {
            if let Ok(s) = std::fs::read_to_string(&p) {
                if let Ok(b) = serde_json::from_str::<MessageBoard>(&s) {
                    return b;
                }
            }
        }
        Self::default()
    }
    pub fn save(&self) -> Result<()> {
        let p = board_path();
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent)?;
            crate::config::make_private_dir(parent);
        }
        let tmp = p.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4().simple()));
        std::fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        std::fs::rename(&tmp, &p)?;
        Ok(())
    }

    /// Allowed: parent<->child, peers in same job group, anyone->own group
    /// monitor — except a non-lead peer and its group delegator (the group's
    /// `parent_agent`) may NOT message each other directly; both directions
    /// route via the group monitor (see [`monitor_route_target`]). A group
    /// without a monitor has no route target, so direct parent<->peer stays
    /// allowed there.
    pub fn can_message(&self, from: &str, to: &str, reg: &Registry) -> bool {
        if monitor_route_target(reg, from, to).is_some() {
            return false;
        }
        Self::can_message_legacy(from, to, reg)
    }

    /// Pre-scoping relation (parent<->child or same job group) underlying
    /// [`Self::can_message`] once monitor routing is excluded.
    fn can_message_legacy(from: &str, to: &str, reg: &Registry) -> bool {
        let (Some(a), Some(b)) = (reg.agents.get(from), reg.agents.get(to)) else {
            return false;
        };
        if a.parent.as_deref() == Some(to) || b.parent.as_deref() == Some(from) {
            return true;
        }
        matches!((&a.job_group, &b.job_group), (Some(g1), Some(g2)) if g1 == g2)
    }

    /// Queue a message. Cross-group sends are NOT delivered directly — they are
    /// queued to the sender's group monitor (or parent) with `routed_via` set.
    /// Returns the effective recipient id.
    pub fn send(&mut self, from: &str, to: &str, body: &str, reg: &Registry) -> Result<String> {
        self.send_inner(from, to, body, reg, false)
    }

    /// `send` implementation. With `bypass_monitor_route` (system
    /// `[user] ...` notifications only), the peer<->delegator scoping is
    /// skipped so the intended parent/monitor recipients are reached
    /// directly; agent-to-agent mail always goes through [`Self::send`].
    fn send_inner(
        &mut self,
        from: &str,
        to: &str,
        body: &str,
        reg: &Registry,
        bypass_monitor_route: bool,
    ) -> Result<String> {
        // 11h: unknown target is a hard error BEFORE any reroute (callers
        // resolve lead/parent aliases first; direct callers pass real ids).
        if !reg.agents.contains_key(to) {
            return Err(anyhow!("unknown agent {to}"));
        }
        let effective_to;
        let mut routed_via: Option<String> = None;
        // Peer<->delegator scoping first: both directions go via the group
        // monitor (parent-as-sender has no monitor_of(parent), so the
        // generic fallback below would wrongly climb to the grandparent).
        let monitor_route = if bypass_monitor_route {
            None
        } else {
            monitor_route_target(reg, from, to)
        };
        if bypass_monitor_route {
            effective_to = to.to_string();
        } else if let Some(monitor) = monitor_route {
            routed_via = Some(monitor.clone());
            effective_to = monitor;
        } else if self.can_message(from, to, reg) {
            effective_to = to.to_string();
        } else {
            // 11h monitor self-trap: a monitor routing cross-group goes via
            // its parent, never via itself.
            let from_is_monitor = reg.agents.get(from).map(|a| a.is_monitor).unwrap_or(false);
            let via = if from_is_monitor {
                reg.agents.get(from).and_then(|a| a.parent.clone())
            } else {
                reg.monitor_of(from)
                    .or_else(|| reg.agents.get(from).and_then(|a| a.parent.clone()))
            }
            .ok_or_else(|| anyhow!("no route from {from} to {to}: not parent/child or same-group peer, and no monitor/parent to route via"))?;
            routed_via = Some(via.clone());
            effective_to = via;
        }
        let original_to = if routed_via.is_some() {
            Some(to.to_string())
        } else {
            None
        };
        let gid = reg
            .agents
            .get(from)
            .and_then(|a| a.job_group.clone())
            .or_else(|| {
                reg.agents
                    .get(&effective_to)
                    .and_then(|a| a.job_group.clone())
            });
        let msg = BoardMessage {
            id: format!("msg-{}", uuid::Uuid::new_v4().simple()),
            from: from.to_string(),
            to: effective_to.clone(),
            group: gid,
            body: body.to_string(),
            delivered: false,
            created_unix: now_unix(),
            routed_via,
            original_to,
        };
        let label = match &msg.routed_via {
            Some(via) => format!(
                "queued for {} (routed via monitor/parent; original target {})",
                display_named(reg, via),
                display_named(reg, to)
            ),
            None => format!("queued for {}", display_named(reg, &effective_to)),
        };
        self.messages.push(msg);
        self.save()?;
        Ok(format!(
            "board: {label} — will be delivered with your next tool result (run-then-deliver)"
        ))
    }

    pub fn pending_for(&self, agent_id: &str) -> Vec<&BoardMessage> {
        self.messages
            .iter()
            .filter(|m| m.to == agent_id && !m.delivered)
            .collect()
    }

    /// Drain pending messages for `agent_id` (run-then-deliver point).
    /// Headers carry raw ids; model-visible callers should prefer
    /// [`Self::deliver_pending_named`].
    pub fn deliver_pending(&mut self, agent_id: &str) -> String {
        self.deliver_pending_named(agent_id, &HashMap::new())
    }

    /// Like [`Self::deliver_pending`] but headers use display labels from
    /// `names` (`L1G1A1 (agent-96)`) when present. Snapshot `names` from
    /// the registry BEFORE taking the board lock (registry -> board).
    pub fn deliver_pending_named(
        &mut self,
        agent_id: &str,
        names: &HashMap<String, String>,
    ) -> String {
        let mut lines = Vec::new();
        for m in self
            .messages
            .iter_mut()
            .filter(|m| m.to == agent_id && !m.delivered)
        {
            m.delivered = true;
            let via = match &m.routed_via {
                Some(v) => format!(" (via {})", named_from_map(names, v)),
                None => String::new(),
            };
            let intended = match &m.original_to {
                Some(t) => format!(" (intended for {})", named_from_map(names, t)),
                None => String::new(),
            };
            lines.push(format!(
                "[board from {} to {}] {}{}{}",
                named_from_map(names, &m.from),
                named_from_map(names, &m.to),
                via,
                intended,
                m.body
            ));
        }
        if !lines.is_empty() {
            let _ = self.save();
        }
        lines.join("\n")
    }
}

/// Queue a `[user] {action} {display}` board notification for a
/// user action on `target_id`.
///
/// Recipients are the target's parent (if any) plus the target's group
/// monitor (if the target is in a group and is not the monitor itself). The
/// parent recipient is addressed from the target (parent<->child is
/// board-legal); the monitor recipient is addressed from the parent/
/// delegator, or from the target when there is no parent. Self-messages are
/// skipped. Board errors are ignored; returns the number queued.
///
/// Caller MUST hold the registry lock first, then the board lock.
pub fn notify_user_action(
    reg: &Registry,
    board: &mut MessageBoard,
    target_id: &str,
    action: &str,
    display: &str,
) -> usize {
    let Some(target) = reg.agents.get(target_id) else {
        return 0;
    };
    let parent = target.parent.clone();
    let delegator_sender = parent.clone().unwrap_or_else(|| target_id.to_string());
    let monitor = reg.monitor_of(target_id).filter(|m| m != target_id);
    let body = format!("[user] {action} {display}");

    let mut recipients: Vec<String> = Vec::new();
    if let Some(p) = &parent {
        recipients.push(p.clone());
    }
    if let Some(m) = monitor {
        if !recipients.contains(&m) {
            recipients.push(m);
        }
    }

    let mut queued = 0usize;
    for recipient in &recipients {
        let sender = if parent.as_deref() == Some(recipient.as_str()) {
            target_id.to_string()
        } else {
            delegator_sender.clone()
        };
        if sender == *recipient {
            continue;
        }
        // System notification: bypass peer<->delegator monitor routing so
        // the parent is reached directly (the monitor is a separate
        // recipient in this same notification).
        if board
            .send_inner(&sender, recipient, &body, reg, true)
            .is_ok()
        {
            queued += 1;
        }
    }
    queued
}

/// Extract every `group-<digits>` token from `text`, in first-appearance
/// order, deduplicated. Used to recover spawned group ids from delegate
/// cell summaries/outputs (e.g. `"job group group-7 RUNNING\n..."`).
fn extract_group_ids(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut rest = text;
    while let Some(pos) = rest.find("group-") {
        let after = &rest[pos + "group-".len()..];
        let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
        if digits.is_empty() {
            rest = after;
            continue;
        }
        let gid = format!("group-{digits}");
        if !out.contains(&gid) {
            out.push(gid);
        }
        rest = &after[digits.len()..];
    }
    out
}

fn ancestor_chain_contains(
    reg: &Registry,
    agent_id: &str,
    targets: &std::collections::HashSet<String>,
) -> bool {
    let mut visited: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut cur = reg.agents.get(agent_id).and_then(|a| a.parent.clone());
    while let Some(id) = cur {
        if targets.contains(&id) {
            return true;
        }
        if !visited.insert(id.clone()) {
            break;
        }
        cur = reg.agents.get(&id).and_then(|a| a.parent.clone());
    }
    false
}

/// Revert an agent's lineage to `from_exec` and regenerate from there.
///
/// Semantics (append-only; nothing is ever deleted or truncated):
/// - Cells with `exec_id >= from_exec` are superseded by appending a NEW
///   `revert_marker` note cell listing them. The notebook and raw log keep
///   every original entry; derived views (`compacted_view[_budgeted]`)
///   render superseded cells as `[superseded by revert exec N]` instead.
/// - Job groups spawned by superseded `delegate` cells (group ids recovered
///   from their command summary / output preview) are killed via
///   [`Registry::kill_group`]; any agent whose ancestor chain contains an
///   agent killed *in this revert* (scoped: not every agent ever killed
///   in the registry) is killed too. Independently of group-id parsing,
///   any descendant of the revert target created at-or-after the earliest
///   superseded cell is killed as well — it was spawned by the superseded
///   lineage. The cell instant is millisecond-precise
///   (`Cell.created_ms`, falling back to `created_unix * 1000`); agents
///   only carry `created_unix` seconds, compared as `created_unix * 1000`
///   against that instant. All kills go through `kill_agent_in_place`,
///   which signals each agent's own interrupt channel so live runners
///   actually stop. The revert target itself is never killed.
/// - The target's parent and group monitor (snapshot before the kills) are
///   notified on the board from `agent_id`.
///
/// Lock order: the caller must hold the registry lock first and the board
/// lock second — this function takes `&mut Registry` then `&mut MessageBoard`
/// in that order and must be called with both guards already held in that
/// order (the same order as everywhere else in this module).
pub fn revert_from(
    reg: &mut Registry,
    board: &mut MessageBoard,
    agent_id: &str,
    from_exec: u64,
) -> Result<String> {
    // Snapshot routing/display facts before any kill transitions.
    // Display is the canonical `display_full` label (model-visible board
    // bodies must not lead with the raw `agent-NNN` id).
    let (display, parent, monitor) = {
        let a = reg
            .agents
            .get(agent_id)
            .ok_or_else(|| anyhow!("no agent {agent_id}"))?;
        let display = display_named(reg, agent_id);
        (display, a.parent.clone(), reg.monitor_of(agent_id))
    };
    let mut recipients: Vec<String> = Vec::new();
    if let Some(p) = &parent {
        recipients.push(p.clone());
    }
    if let Some(m) = &monitor {
        if m != agent_id && !recipients.contains(m) {
            recipients.push(m.clone());
        }
    }

    let mut nb = Notebook::open(agent_id, &notebook_root())
        .with_context(|| format!("open notebook for {agent_id}"))?;
    let superseded: Vec<u64> = nb
        .cells
        .iter()
        .filter(|c| c.exec_id >= from_exec)
        .map(|c| c.exec_id)
        .collect();
    // Earliest superseded cell instant in milliseconds (`created_ms`,
    // falling back to legacy `created_unix * 1000`): descendants of the
    // revert target created at-or-after this point were spawned by the
    // superseded lineage and die with it, even when no `group-<n>` token
    // survives in cell text.
    let earliest_superseded_ms: Option<u64> = nb
        .cells
        .iter()
        .filter(|c| c.exec_id >= from_exec)
        .map(|c| {
            if c.created_ms > 0 {
                c.created_ms
            } else {
                c.created_unix.saturating_mul(1000)
            }
        })
        .min();
    let mut killed_groups: Vec<String> = Vec::new();
    for c in nb
        .cells
        .iter()
        .filter(|c| c.exec_id >= from_exec && c.tool == "delegate")
    {
        for gid in extract_group_ids(&c.command_summary)
            .into_iter()
            .chain(extract_group_ids(&c.output_preview))
        {
            if !killed_groups.contains(&gid) {
                killed_groups.push(gid);
            }
        }
    }
    let marker_output = format!(
        "from_exec={} superseded=[{}] killed_groups=[{}]",
        from_exec,
        superseded
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(","),
        killed_groups.join(",")
    );
    let marker_exec = nb.append_note(
        "revert_marker",
        None,
        &format!("revert from exec {from_exec}"),
        &marker_output,
    );
    drop(nb);

    // Kill exactly the listed groups that still exist (missing groups are
    // skipped, never fatal to the revert). Track ONLY the agents this
    // revert actually transitions to Killed (`killed_this`): scoping the
    // descendant ground to this revert's kills keeps previously-killed
    // unrelated agents (and their descendants) out of the revert.
    let mut killed_this: std::collections::HashSet<String> = std::collections::HashSet::new();
    for gid in &killed_groups {
        let members: Vec<String> = match reg.groups.get(gid) {
            Some(g) => {
                let mut m: Vec<String> = Vec::new();
                if let Some(mid) = &g.monitor {
                    m.push(mid.clone());
                }
                for p in &g.peers {
                    if !m.contains(p) {
                        m.push(p.clone());
                    }
                }
                m
            }
            None => continue,
        };
        let killed_before: std::collections::HashSet<String> = members
            .iter()
            .filter(|id| {
                reg.agents
                    .get(*id)
                    .map(|a| a.status == AgentStatus::Killed)
                    .unwrap_or(false)
            })
            .cloned()
            .collect();
        let _ = reg.kill_group(gid);
        for id in members {
            if !killed_before.contains(&id)
                && reg
                    .agents
                    .get(&id)
                    .map(|a| a.status == AgentStatus::Killed)
                    .unwrap_or(false)
            {
                killed_this.insert(id);
            }
        }
    }
    let mut killed_descendants: Vec<String> = Vec::new();
    {
        let target_set: std::collections::HashSet<String> =
            [agent_id.to_string()].into_iter().collect();
        // Fixed-point passes: descendants killed in pass N join the scoped
        // root set, so their own descendants die in pass N+1 even when
        // they predate the revert point.
        loop {
            let mut progress = false;
            let candidates: Vec<String> = reg.agents.keys().cloned().collect();
            for cand in candidates {
                if cand == agent_id || killed_this.contains(&cand) {
                    continue;
                }
                // Two kill grounds, both through the kill funnel (which
                // signals the agent's own interrupt channel):
                // 1. descendant of an agent killed in THIS revert (scoped
                //    `killed_this`, expanded as descendants die);
                // 2. descendant of the revert target whose creation is
                //    at-or-after the earliest superseded cell instant:
                //    agents carry `created_unix` seconds, compared as
                //    `created_unix * 1000` >= the cell's `created_ms`
                //    (fallback `created_unix * 1000`).
                let spawned_after_point = earliest_superseded_ms.is_some_and(|earliest| {
                    reg.agents
                        .get(&cand)
                        .map(|a| a.created_unix.saturating_mul(1000) >= earliest)
                        .unwrap_or(false)
                }) && ancestor_chain_contains(reg, &cand, &target_set);
                if (ancestor_chain_contains(reg, &cand, &killed_this) || spawned_after_point)
                    && reg.kill_agent_in_place(&cand)
                {
                    killed_this.insert(cand.clone());
                    killed_descendants.push(cand);
                    progress = true;
                }
            }
            if !progress {
                break;
            }
        }
        // Keep group states consistent for groups that lost members here.
        let affected_groups: std::collections::HashSet<String> = killed_descendants
            .iter()
            .filter_map(|id| reg.agents.get(id).and_then(|a| a.job_group.clone()))
            .collect();
        for gid in affected_groups {
            recompute_group_state(reg, &gid);
        }
    }
    reg.save()?;

    let body = format!(
        "[user] reverted {display} from exec {from_exec}; superseded execs [{}]; killed groups [{}]",
        superseded
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(", "),
        killed_groups.join(", ")
    );
    for recipient in &recipients {
        if recipient != agent_id {
            // System notification (see notify_user_action): direct to the
            // snapshot parent/monitor recipients, bypassing agent-to-agent
            // monitor routing.
            let _ = board.send_inner(agent_id, recipient, &body, reg, true);
        }
    }

    Ok(format!(
        "reverted {display} from exec {from_exec} (marker exec {marker_exec}); superseded execs [{}]; killed groups [{}]; killed descendants [{}]",
        superseded
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(", "),
        killed_groups.join(", "),
        killed_descendants.join(", ")
    ))
}

// ---------------- Agent runner ----------------

pub struct Runner {
    pub agent_id: String,
    pub provider: ProviderConfig,
    pub cwd: PathBuf,
    pub notebook: Arc<Mutex<Notebook>>,
    pub board: Arc<Mutex<MessageBoard>>,
    pub registry: Arc<Mutex<Registry>>,
    pub config: Config,
    pub interrupt: watch::Receiver<bool>,
    pub system_prompt: String,
    pub max_steps: usize,
}

pub struct RunOutcome {
    pub text: String,
    pub history: Vec<ChatMessage>,
    pub compacted: bool,
    pub usage_tokens: usize,
}

/// One-line summary for a `\u{1}TOOL:` channel marker: the call's
/// command/path-like argument (command, path, pattern, task, to — first
/// non-empty wins), flattened to one line and truncated to 80 chars.
/// Markers go only to the streaming channel, never into history/notebook.
fn tool_marker_summary(call: &ToolCall) -> String {
    let raw = ["command", "path", "pattern", "task", "to"]
        .iter()
        .find_map(|k| {
            call.arguments
                .get(*k)
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
        })
        .map(|s| s.to_string())
        .unwrap_or_else(|| call.arguments.to_string());
    let one_line: String = raw
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect();
    one_line.chars().take(80).collect()
}

impl Runner {
    /// Mirror one event into the durable session log (dsh session seam).
    /// Open-append per event: correct seq continuity across instances
    /// without changing Runner's shape; failures warn, never fail the turn.
    fn mirror(&self, event: crate::session::SessionEvent) {
        match crate::session::SessionLog::open(&self.agent_id, &notebook_root()) {
            Ok(mut log) => {
                log.append(event);
            }
            Err(e) => {
                crate::elog!(
                    "[session] WARNING: mirror open failed for {}: {e:#}",
                    self.agent_id
                )
            }
        }
    }

    pub fn estimate_usage(&self, history: &[ChatMessage]) -> usize {
        history.iter().map(|m| m.estimate_tokens() + 4).sum()
    }

    /// Display-name snapshot for board delivery headers. Registry lock is
    /// taken and dropped BEFORE any board lock (registry -> board order).
    async fn board_name_map(&self) -> HashMap<String, String> {
        let reg = self.registry.lock().await;
        display_name_map(&reg)
    }

    /// G5: at the watermark, give the model one tool-less call to state
    /// exactly where things stand, so the compaction handoff is grounded.
    pub async fn stabilize(&self, history: &mut Vec<ChatMessage>) {
        self.mirror(crate::session::SessionEvent::UserMessage {
            text: "[stabilize] Context watermark reached: finish the current sub-step, summarize exact state (files changed, last command result, next action) in one short message, then stop.".to_string(),
        });
        history.push(ChatMessage::user(
            "[stabilize] Context watermark reached: finish the current sub-step, summarize exact state (files changed, last command result, next action) in one short message, then stop.",
        ));
        let reply = tokio::select! {
            _ = wait_interrupt(self.interrupt.clone()) => None,
            r = complete(&self.provider, history, &[], None) => r.ok(),
        };
        if let Some(reply) = reply {
            self.mirror(crate::session::SessionEvent::AssistantMessage {
                text: reply.text.clone(),
                tool_calls: vec![],
                stream: None,
            });
            history.push(ChatMessage::assistant(&reply.text));
        }
    }

    pub async fn run_turn(
        &self,
        history: &mut Vec<ChatMessage>,
        user_input: &str,
        tx: Option<mpsc::Sender<String>>,
    ) -> Result<RunOutcome> {
        // Hooks: UserPromptSubmit may block the turn outright.
        {
            let payload = serde_json::json!({
                "prompt": user_input,
                "user_input": user_input,
                "agent_id": self.agent_id,
                "cwd": self.cwd.display().to_string(),
            });
            let outcome = crate::hooks::run_event("UserPromptSubmit", &payload).await;
            if outcome.blocked {
                return Err(anyhow!(
                    "UserPromptSubmit hook blocked turn: {}",
                    outcome.output
                ));
            }
        }
        // Tool/reasoning markers ride this clone only (never history).
        let marker_tx = tx.clone();
        history.push(ChatMessage::user(user_input));
        self.mirror(crate::session::SessionEvent::TurnStart);
        self.mirror(crate::session::SessionEvent::UserMessage {
            text: user_input.to_string(),
        });
        // notebook note for the turn itself (causal trace)
        {
            let mut nb = self.notebook.lock().await;
            nb.append_note("user_input", None, "turn input", user_input);
        }
        let cfg = self.config.clone();
        let mut compacted_any = false;
        let mut last_provider_usage: usize = 0;
        // G1: set on compact; cleared after any provider reply. Watermark
        // auto-compact only fires while clear (kills the re-compaction loop
        // where the boot notebook alone instantly re-triggers).
        let mut compacted_since_provider_call = false;

        let mut delivered_this_step = false;
        for _step in 0..self.max_steps {
            if *self.interrupt.borrow() {
                self.mirror(crate::session::SessionEvent::TurnEnd {
                    reason: "interrupted".to_string(),
                });
                return Err(anyhow!("interrupted by user"));
            }
            // Lifecycle control: Pause/Stop/Archive from the graph (or a tool)
            // actually stops this runner at the next step boundary. 11b: own
            // group STOPPED/ARCHIVED also stops the runner here.
            let compact_flagged: bool;
            {
                let mut reg = self.registry.lock().await;
                if let Some(a) = reg.agents.get(&self.agent_id) {
                    match a.status {
                        AgentStatus::Paused
                        | AgentStatus::Stopped
                        | AgentStatus::Archived
                        | AgentStatus::Killed => {
                            let st = format!("{:?}", a.status).to_lowercase();
                            drop(reg);
                            self.mirror(crate::session::SessionEvent::TurnEnd {
                                reason: st.clone(),
                            });
                            return Err(anyhow!(
                                "agent {} is {}",
                                self.agent_id,
                                st.to_uppercase()
                            ));
                        }
                        _ => {}
                    }
                    if let Some(gid) = a.job_group.clone() {
                        if let Some(g) = reg.groups.get(&gid) {
                            match g.state {
                                JobGroupState::Stopped => {
                                    self.mirror(crate::session::SessionEvent::TurnEnd {
                                        reason: "group:stopped".to_string(),
                                    });
                                    return Err(anyhow!(
                                        "agent {} group {gid} is STOPPED",
                                        self.agent_id
                                    ));
                                }
                                JobGroupState::Archived => {
                                    self.mirror(crate::session::SessionEvent::TurnEnd {
                                        reason: "group:archived".to_string(),
                                    });
                                    return Err(anyhow!(
                                        "agent {} group {gid} is ARCHIVED",
                                        self.agent_id
                                    ));
                                }
                                JobGroupState::Killed => {
                                    self.mirror(crate::session::SessionEvent::TurnEnd {
                                        reason: "group:killed".to_string(),
                                    });
                                    return Err(anyhow!(
                                        "agent {} group {gid} is KILLED",
                                        self.agent_id
                                    ));
                                }
                                _ => {}
                            }
                        }
                    }
                }
                // G7: Alt+C / request_compaction flag — read+clear here.
                compact_flagged = reg.consume_compact_requested(&self.agent_id);
            }
            if compact_flagged {
                // Manual request overrides the G1 gate: stabilize + compact
                // regardless, then mark so watermark does not re-fire.
                self.stabilize(history).await;
                let (_handoff, mut new_hist) = self.compact(history).await?;
                compacted_any = true;
                compacted_since_provider_call = true;
                let action = new_hist.pop().unwrap_or_else(|| ChatMessage::assistant(""));
                *history = new_hist;
                history.push(action);
                last_provider_usage = 0;
            }
            // Soft-watermark compaction check (provider-reported usage wins).
            // G1 gate + G5 stabilize first (once per provider-call gap).
            let usage = self.estimate_usage(history).max(last_provider_usage);
            let limit = cfg
                .model_context_limits
                .get(&self.provider.model)
                .copied()
                .unwrap_or(cfg.context_limit_tokens)
                .max(1000);
            if !compacted_since_provider_call && usage as f64 > limit as f64 * cfg.watermark {
                self.stabilize(history).await;
                let (handoff, mut new_hist) = self.compact(history).await?;
                compacted_any = true;
                compacted_since_provider_call = true;
                let action = new_hist.pop().unwrap_or_else(|| ChatMessage::assistant(""));
                *history = new_hist;
                history.push(action);
                last_provider_usage = 0; // fresh boot context: re-estimate from boot msgs
                let _ = handoff;
            }

            let tools = crate::tools::tool_definitions();
            let reply = tokio::select! {
                _ = wait_interrupt(self.interrupt.clone()) => {
                    self.mirror(crate::session::SessionEvent::TurnEnd {
                        reason: "interrupted".to_string(),
                    });
                    return Err(anyhow!("interrupted by user"));
                }
                r = complete(&self.provider, history, &tools, tx.clone()) => {
                    match r {
                        Ok(reply) => reply,
                        Err(e) => {
                            self.mirror(crate::session::SessionEvent::AssistantAttempt {
                                text: String::new(),
                                error: format!("{e:#}"),
                            });
                            self.mirror(crate::session::SessionEvent::TurnEnd {
                                reason: "error".to_string(),
                            });
                            return Err(e).context("provider call");
                        }
                    }
                }
            };

            // G1 note: flag stays set for the rest of the turn once a
            // compaction ran (boot re-estimate decides next turn); manual
            // request flag above still forces compaction on demand.
            if let Some(u) = reply.usage_tokens {
                last_provider_usage = u;
            }
            // Reasoning marker, once, before tool dispatch. OpenAI/Anthropic
            // streaming already forwarded per-delta `REASON:` markers on
            // this channel, so re-sending the accumulated text would
            // duplicate it; the post-complete marker covers providers whose
            // streaming does not emit markers (Gemini thought parts). With
            // no channel (non-streaming call) there is nowhere to send.
            if self.provider.protocol == Protocol::Gemini && !reply.reasoning.trim().is_empty() {
                if let Some(mtx) = &marker_tx {
                    let _ = mtx
                        .send(crate::provider::reasoning_marker(&reply.reasoning))
                        .await;
                }
            }
            self.mirror(crate::session::SessionEvent::AssistantMessage {
                text: reply.text.clone(),
                tool_calls: reply.tool_calls.clone(),
                stream: None,
            });
            let mut assistant_msg = ChatMessage::assistant(&reply.text);
            assistant_msg.tool_calls = reply.tool_calls.clone();
            history.push(assistant_msg);

            if reply.tool_calls.is_empty() {
                // 11g delivery miss: board mail queued during a text-only
                // turn would never ride a tool result. Deliver it as a user
                // msg and take one more provider call (guarded so the same
                // step cannot loop; drain marks it delivered).
                let delivered = {
                    let names = self.board_name_map().await;
                    let mut board = self.board.lock().await;
                    board.deliver_pending_named(&self.agent_id, &names)
                };
                if !delivered.is_empty() && !delivered_this_step {
                    delivered_this_step = true;
                    self.mirror(crate::session::SessionEvent::UserMessage {
                        text: format!("[board] {delivered}"),
                    });
                    history.push(ChatMessage::user(&format!("[board] {delivered}")));
                    continue;
                }
                self.mirror(crate::session::SessionEvent::TurnEnd {
                    reason: "completed".to_string(),
                });
                let usage_now = self.estimate_usage(history).max(last_provider_usage);
                return Ok(RunOutcome {
                    text: reply.text,
                    history: history.clone(),
                    compacted: compacted_any,
                    usage_tokens: usage_now,
                });
            }

            // Execute tools sequentially (dispatcher assigns exec_ids in order).
            let mut batch_compacted = false;
            for call in &reply.tool_calls {
                if *self.interrupt.borrow() {
                    self.mirror(crate::session::SessionEvent::TurnEnd {
                        reason: "interrupted".to_string(),
                    });
                    return Err(anyhow!("interrupted by user"));
                }
                // Pause/Stop take effect between tools in the same batch too.
                {
                    let reg = self.registry.lock().await;
                    if let Some(a) = reg.agents.get(&self.agent_id) {
                        if matches!(
                            a.status,
                            AgentStatus::Paused
                                | AgentStatus::Stopped
                                | AgentStatus::Archived
                                | AgentStatus::Killed
                        ) {
                            let st = format!("{:?}", a.status).to_lowercase();
                            drop(reg);
                            self.mirror(crate::session::SessionEvent::TurnEnd {
                                reason: st.clone(),
                            });
                            return Err(anyhow!(
                                "agent {} is {}",
                                self.agent_id,
                                st.to_uppercase()
                            ));
                        }
                    }
                }
                self.mirror(crate::session::SessionEvent::ToolCall {
                    id: call.id.clone(),
                    name: call.name.clone(),
                    arguments: call.arguments.clone(),
                });
                if let Some(mtx) = &marker_tx {
                    let _ = mtx
                        .send(format!(
                            "\u{1}TOOL:{}:{}",
                            call.name,
                            tool_marker_summary(call)
                        ))
                        .await;
                }
                let outcome = crate::tools::dispatch(self, call).await;
                if let Some(mtx) = &marker_tx {
                    let status_word = if outcome.text.starts_with("ERROR") {
                        "error"
                    } else {
                        "done"
                    };
                    let _ = mtx
                        .send(format!("\u{2}TOOL:{}:{}", call.name, status_word))
                        .await;
                }
                let mut tool_text = outcome.text.clone();
                // Run-then-deliver: queued board messages ride the next tool result.
                let delivered = {
                    let names = self.board_name_map().await;
                    let mut board = self.board.lock().await;
                    board.deliver_pending_named(&self.agent_id, &names)
                };
                if !delivered.is_empty() {
                    // Preserve delivered mail in the canonical notebook +
                    // raw log too (not only board.json / model view).
                    {
                        let mut nb = self.notebook.lock().await;
                        nb.append_note(
                            "board_delivery",
                            None,
                            "run-then-deliver delivery",
                            &delivered,
                        );
                    }
                    tool_text.push_str(&format!("\n\n{delivered}"));
                }
                // G2 defer: never compact mid-batch (would orphan the tool
                // results still to come and break strict providers). Record
                // the flag; compact once ALL results below are pushed.
                if outcome.compaction_requested {
                    batch_compacted = true;
                }
                self.mirror(crate::session::SessionEvent::ToolResult {
                    id: call.id.clone(),
                    output: tool_text.clone(),
                });
                history.push(ChatMessage::tool_result(&call.id, &tool_text));
                // Touch activity for watchdog, then run the stall watchdog.
                // Lock order is ALWAYS registry -> board (audit deadlock fix).
                // Only SleepingMonitor transitions fire (natural dedup), and the
                // woken monitor gets a real runner via wake_monitor_runner.
                let mut wakes: Vec<(String, String, String)> = Vec::new();
                {
                    let mut reg = self.registry.lock().await;
                    reg.touch(&self.agent_id);
                    let stalled = reg.stalled_agents(cfg.stall_watchdog_secs);
                    for sid in &stalled {
                        if sid == &self.agent_id {
                            continue;
                        }
                        if let Some(mid) = reg.monitor_of(sid) {
                            let asleep = reg
                                .agents
                                .get(&mid)
                                .map(|m| m.status == AgentStatus::SleepingMonitor)
                                .unwrap_or(false);
                            if asleep {
                                wakes.push((
                                    sid.clone(),
                                    mid,
                                    crate::ui_graph::display_full(&reg, sid),
                                ));
                            }
                        }
                    }
                    if !wakes.is_empty() {
                        let mut board = self.board.lock().await;
                        for (sid, mid, sid_full) in &wakes {
                            let note = format!(
                                "WATCHDOG: agent {sid_full} has stalled; lead woken to check boundaries/conflicts."
                            );
                            let _ = board.send(sid, mid, &note, &reg);
                        }
                    }
                }
                for (_sid, mid, sid_full) in &wakes {
                    let _ = wake_monitor_runner(
                        self.registry.clone(),
                        self.board.clone(),
                        self.provider.clone(),
                        self.config.clone(),
                        self.interrupt.clone(),
                        self.system_prompt.clone(),
                        mid,
                        &format!(
                            "stall watchdog: peer {sid_full}  idle beyond {}s",
                            cfg.stall_watchdog_secs
                        ),
                    )
                    .await;
                }
            }
            // G2: batch finished and every tool_result is in history —
            // now it is safe to compact and swap in the boot sequence
            // (pop-ack trick as before).
            if batch_compacted {
                let (_handoff, mut new_hist) = self.compact(history).await?;
                compacted_any = true;
                compacted_since_provider_call = true;
                let action = new_hist.pop().unwrap_or_else(|| ChatMessage::assistant(""));
                *history = new_hist;
                history.push(action);
                last_provider_usage = 0;
            }
            let _ = usage;
        }
        self.mirror(crate::session::SessionEvent::TurnEnd {
            reason: "max_steps".to_string(),
        });
        Ok(RunOutcome {
            text: "(stopped: max steps reached)".to_string(),
            history: history.clone(),
            compacted: compacted_any,
            usage_tokens: self.estimate_usage(history),
        })
    }

    /// Out-of-band compaction: LLM compaction agent over notebook+reasons,
    /// falling back to the deterministic handoff. Boots a fresh context:
    /// System + Compacted Notebook + Handoff + Git/Env snapshot.
    /// The immutable raw log is never read for writing and never mutated.
    pub async fn compact(
        &self,
        history: &[ChatMessage],
    ) -> Result<(HandoffSummary, Vec<ChatMessage>)> {
        // Hooks: PreCompact is advisory here — failure/block ignored.
        {
            let payload = serde_json::json!({
                "agent_id": self.agent_id,
                "cwd": self.cwd.display().to_string(),
                "history_len": history.len(),
            });
            let _ = crate::hooks::run_event("PreCompact", &payload).await;
        }
        let snapshot = git_snapshot(&self.cwd);
        let (prompt, fallback) = {
            let nb = self.notebook.lock().await;
            (
                build_compaction_prompt(history, &nb, &snapshot),
                deterministic_handoff(history, &nb),
            )
        };
        let compaction_msgs = vec![
            ChatMessage::system(
                "You are the out-of-band Compaction Agent. Output only the handoff summary.",
            ),
            ChatMessage::user(&prompt),
        ];
        let llm_reply = tokio::select! {
            _ = wait_interrupt(self.interrupt.clone()) => None,
            r = complete(&self.provider, &compaction_msgs, &[], None) => match r {
                Ok(reply) if !reply.text.trim().is_empty() => Some(reply.text),
                _ => None,
            },
        };
        let handoff = match llm_reply {
            Some(text) => crate::compaction::apply_llm_sections(fallback, &text),
            None => fallback,
        };
        self.mirror(crate::session::SessionEvent::LogOnly {
            kind: "compaction/summary".to_string(),
            payload: serde_json::json!({
                "text": crate::config::truncate(&handoff.render(), 8000),
                "produced_by": handoff.produced_by,
            }),
            ignorable: false,
        });
        let messages = {
            let nb = self.notebook.lock().await;
            boot_messages(&self.system_prompt, &nb, &handoff, &snapshot)
        };
        {
            let mut nb = self.notebook.lock().await;
            nb.append_note(
                "compaction",
                None,
                "soft-watermark/manual compaction",
                &handoff.render(),
            );
        }
        Ok((handoff, messages))
    }
}

pub(crate) async fn wait_interrupt(mut rx: watch::Receiver<bool>) {
    loop {
        if *rx.borrow() {
            return;
        }
        if rx.changed().await.is_err() {
            return;
        }
    }
}

/// One watchdog scan (11f): stalled peers wake their sleeping monitor,
/// and monitors with pending `CONFLICT:` board mail are woken too.
/// Wakes are deduped by monitor id; only SleepingMonitor transitions fire.
#[allow(clippy::too_many_arguments)]
pub async fn watchdog_scan(
    registry: Arc<Mutex<Registry>>,
    board: Arc<Mutex<MessageBoard>>,
    provider: ProviderConfig,
    config: Config,
    interrupt: watch::Receiver<bool>,
    system_prompt: String,
) {
    // (peer, monitor, is_stall, peer display_full)
    let mut wakes: Vec<(String, String, bool, String)> = Vec::new();
    let mut seen_monitors: std::collections::HashSet<String> = std::collections::HashSet::new();
    {
        let reg = registry.lock().await;
        for sid in reg.stalled_agents(config.stall_watchdog_secs) {
            if let Some(mid) = reg.monitor_of(&sid) {
                let asleep = reg
                    .agents
                    .get(&mid)
                    .map(|m| m.status == AgentStatus::SleepingMonitor)
                    .unwrap_or(false);
                if asleep && seen_monitors.insert(mid.clone()) {
                    let sid_full = crate::ui_graph::display_full(&reg, &sid);
                    wakes.push((sid, mid, true, sid_full));
                }
            }
        }
        // Conflict dedup: pending CONFLICT: mail for a sleeping monitor.
        {
            let b = board.lock().await;
            for m in &b.messages {
                if m.delivered || !m.body.starts_with("CONFLICT:") {
                    continue;
                }
                let asleep = reg
                    .agents
                    .get(&m.to)
                    .map(|a| a.is_monitor && a.status == AgentStatus::SleepingMonitor)
                    .unwrap_or(false);
                if asleep && seen_monitors.insert(m.to.clone()) {
                    let from_full = crate::ui_graph::display_full(&reg, &m.from);
                    wakes.push((m.from.clone(), m.to.clone(), false, from_full));
                }
            }
        }
        if !wakes.is_empty() {
            // Stall notes ride the board (reg -> board lock order held).
            let stalled_notes: Vec<(String, String, String)> = wakes
                .iter()
                .filter(|(_, _, is_stall, _)| *is_stall)
                .map(|(sid, mid, _, sid_full)| (sid.clone(), mid.clone(), sid_full.clone()))
                .collect();
            let mut b = board.lock().await;
            for (sid, mid, sid_full) in &stalled_notes {
                // Only queue stall notes for genuine stall wakes (conflict
                // wakes already carry their CONFLICT: mail in the prompt).
                let note = format!(
                    "WATCHDOG: agent {sid_full}  has stalled; lead woken to check boundaries/conflicts."
                );
                if !b
                    .messages
                    .iter()
                    .any(|m| !m.delivered && m.to == *mid && m.body == note)
                {
                    let _ = b.send(sid, mid, &note, &reg);
                }
            }
        }
    }
    for (_sid, mid, _is_stall, sid_full) in &wakes {
        let _ = wake_monitor_runner(
            registry.clone(),
            board.clone(),
            provider.clone(),
            config.clone(),
            interrupt.clone(),
            system_prompt.clone(),
            mid,
            &format!("watchdog: peer {sid_full} stalled or CONFLICT pending (check board)"),
        )
        .await;
    }
}

/// 11f: periodic watchdog. Interval = clamp(stall_watchdog_secs/4, 5, 60)s.
/// TUI/main spawn this once at startup.
#[allow(clippy::too_many_arguments)]
pub async fn watchdog_loop(
    registry: Arc<Mutex<Registry>>,
    board: Arc<Mutex<MessageBoard>>,
    provider: ProviderConfig,
    config: Config,
    interrupt: watch::Receiver<bool>,
    system_prompt: String,
) {
    let secs = (config.stall_watchdog_secs / 4).clamp(5, 60);
    let interval = std::time::Duration::from_secs(secs);
    loop {
        if *interrupt.borrow() {
            return;
        }
        tokio::time::sleep(interval).await;
        if *interrupt.borrow() {
            return;
        }
        watchdog_scan(
            registry.clone(),
            board.clone(),
            provider.clone(),
            config.clone(),
            interrupt.clone(),
            system_prompt.clone(),
        )
        .await;
    }
}

/// Seed history for a woken/resumed agent from its durable session log:
/// open the log under [`notebook_root`], fold it via
/// `SessionLog::derive_messages`, and ensure a leading system message
/// (prepend `system_prompt` when the fold has none — runner-mirrored
/// logs carry no system event). An empty/missing log yields a fresh
/// `[system]` history, so fresh spawns are unaffected.
///
/// Used by `spawn_subagent_streaming` (which is also how
/// [`wake_monitor_runner`] spawns): woken monitors and resumed agents
/// restart from their prior conversation instead of a blank slate.
/// The caller drops a trailing user message equal to the new task
/// (the runner pushes its own copy in `run_turn`).
pub fn wake_seed_history(agent_id: &str, system_prompt: &str) -> Vec<ChatMessage> {
    let mut msgs = match crate::session::SessionLog::open(agent_id, &notebook_root()) {
        Ok(log) => log.derive_messages(),
        Err(_) => Vec::new(),
    };
    if msgs.is_empty() {
        return vec![ChatMessage::system(system_prompt)];
    }
    if !matches!(msgs.first(), Some(m) if m.role == "system") {
        msgs.insert(0, ChatMessage::system(system_prompt));
    }
    msgs
}

/// Wake a sleeping/paused Monitor/Lead with a REAL runner (audit fix:
/// previously escalate/watchdog only flipped status + queued a message
/// nobody consumed). Returns true if a runner was spawned. No-op if the
/// monitor is already running (double-spawn guard). The `interrupt`
/// parameter is retained for API compatibility (callers pass their own
/// receiver); the monitor runner always uses its OWN registry channel
/// (see [`interrupt_sender_for`]), so signalling the monitor never stops
/// the delegator and vice versa.
#[allow(clippy::too_many_arguments)]
pub async fn wake_monitor_runner(
    registry: Arc<Mutex<Registry>>,
    board: Arc<Mutex<MessageBoard>>,
    provider: ProviderConfig,
    config: Config,
    interrupt: watch::Receiver<bool>,
    system_prompt: String,
    monitor_id: &str,
    reason: &str,
) -> bool {
    let (cwd, task) = {
        let mut reg = registry.lock().await;
        let a = match reg.agents.get_mut(monitor_id) {
            Some(a) if a.is_monitor => a,
            _ => return false,
        };
        // Only sleeping/paused monitors may wake: Stopped/Archived/Completed
        // monitors stay down (no resurrection), Running = double-spawn guard.
        if !matches!(a.status, AgentStatus::SleepingMonitor | AgentStatus::Paused) {
            return false;
        }
        a.status = AgentStatus::Running;
        a.last_activity_unix = now_unix();
        let out = (PathBuf::from(&a.cwd), a.task.clone());
        let _ = reg.save();
        out
    };
    // Carry pending board bodies in the wake prompt itself: a text-only
    // monitor turn never triggers run-then-deliver (which rides tool results).
    // Name snapshot first (registry lock dropped before board lock).
    let pending_text = {
        let names = {
            let reg = registry.lock().await;
            display_name_map(&reg)
        };
        let board = board.lock().await;
        board
            .pending_for(monitor_id)
            .iter()
            .map(|m| {
                format!(
                    "[board from {}] {}",
                    named_from_map(&names, &m.from),
                    m.body
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let prompt = format!(
        "{task}\n\nYou are the Monitor/Lead. Wake reason: {reason}\n{pending_section}Board messages addressed to you are delivered with your tool results — actively check the board, inspect peer notebooks (read_slice/search_notebook via raw_log tools won't reach peers; use board_send to peers/parent instead), resolve conflicts or boundary questions, then finish your turn. You will sleep again afterwards.",
        pending_section = if pending_text.is_empty() {
            String::new()
        } else {
            format!("Pending board messages:\n{pending_text}\n")
        }
    );
    let _ = &interrupt; // retained for API compat; monitor uses its own channel
    let monitor_rx = interrupt_sender_for(monitor_id).subscribe();
    // History seeding happens in `spawn_subagent_streaming`: a monitor with
    // a prior session log wakes with `wake_seed_history`, else `[system]`.
    let spawned = spawn_subagent(
        monitor_id,
        &prompt,
        cwd,
        provider,
        config,
        registry.clone(),
        board.clone(),
        monitor_rx,
        system_prompt,
        monitor_id.to_string(),
    );
    match spawned {
        Ok(_) => {
            // Prompt carried the pending bodies: mark them delivered now.
            let mut board = board.lock().await;
            let _ = board.deliver_pending(monitor_id);
            true
        }
        Err(e) => {
            // Revert the optimistic Running flip: a zombie Running monitor
            // would never be re-woken by the watchdog (audit fix).
            crate::elog!("[monitor {monitor_id}] spawn failed, back to sleep: {e:#}");
            let mut reg = registry.lock().await;
            if let Some(a) = reg.agents.get_mut(monitor_id) {
                if a.status == AgentStatus::Running {
                    a.status = AgentStatus::SleepingMonitor;
                }
            }
            let _ = reg.save();
            false
        }
    }
}

/// Request for [`delegate_flow`]: one goal, either split by the Monitor at
/// runtime (`peer_tasks` empty, `agents` peers) or pre-split by the caller
/// (`peer_tasks` non-empty, used verbatim as the assignments).
pub struct DelegateRequest {
    pub goal: String,
    pub agents: usize,
    pub peer_tasks: Vec<String>,
    pub disjoint_paths: Vec<String>,
    pub worktree_isolated: bool,
}

/// Pure formatter for the delegate result summary (model-visible; the
/// delegating agent reads it and references peers by these labels).
/// Primary labels are `display_full` forms with the raw `agent-NNN` id in
/// parens once, e.g. `peers: L1G1A1 (agent-96), ...`. The leading
/// `job group {gid}` token is load-bearing: `revert_from` recovers spawned
/// group ids from superseded delegate cells by parsing `group-<digits>`.
#[allow(clippy::too_many_arguments)]
pub fn format_delegate_summary(
    gid: &str,
    monitor: Option<(&str, &str)>,
    spawned: &[String],
    peers: &[String],
    peer_fulls: &[String],
    worktree_isolated: bool,
    disjoint_paths: &[String],
    assignments_sent: usize,
    alignment_note: &str,
    wake_note: &str,
    failures_note: &str,
    extra_note: &str,
) -> String {
    let monitor_line = match monitor {
        Some((_mid, full)) => full.to_string(),
        None => "(none — single agent)".to_string(),
    };
    let peer_parts: Vec<String> = spawned
        .iter()
        .filter_map(|pid| {
            peers.iter().position(|p| p == pid).map(|i| {
                peer_fulls
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| "L?G?A?".to_string())
            })
        })
        .collect();
    let peers_line = if peer_parts.is_empty() {
        "(none spawned)".to_string()
    } else {
        peer_parts.join(", ")
    };
    format!(
        "job group {gid} RUNNING\nmonitor: {monitor_line}\npeers: {peers_line}\nworktree_isolated: {worktree_isolated} disjoint_paths: {disjoint_paths:?}\nassignments_sent: {assignments_sent}{alignment_note}{wake_note}{failures_note}{extra_note}"
    )
}

/// Full delegate flow (tools.rs `delegate` arm delegates here; see wiring
/// note in the return report):
///
/// 1. Create the job group (monitor only when >= 2 peers, per
///    `create_job_group`). New path (`peer_tasks` empty): placeholder peer
///    task = goal for `max(1, agents)` peers. Legacy path: `peer_tasks`
///    are the assignments (`agents` ignored).
/// 2. Update the monitor's task with a roster (goal, agent count, peer
///    display labels + ids + slices), then wake ONLY the monitor and await
///    its alignment run (poll until `SleepingMonitor`/non-Running, 120s).
/// 3. Collect board mail queued for each peer (the monitor's assignments,
///    sent via board_send to each peer's display label/id), then spawn
///    the peers with the legacy prefix plus any collected assignment.
/// 4. Return a summary containing the raw group id, monitor/peers
///    `display_full` labels, and the assignments-sent count.
///
/// Peer<->parent mail routes via the monitor (see `monitor_route_target`),
/// including in the legacy path.
pub async fn delegate_flow(
    runner: &Runner,
    req: DelegateRequest,
) -> std::result::Result<String, String> {
    let DelegateRequest {
        goal,
        agents,
        peer_tasks,
        disjoint_paths,
        worktree_isolated,
    } = req;
    let explicit_tasks = !peer_tasks.is_empty();
    let effective_tasks: Vec<String> = if !explicit_tasks {
        vec![goal.clone(); agents.max(1)]
    } else {
        peer_tasks
    };
    let peer_count = effective_tasks.len();
    let (gid, monitor_id, peers) = {
        let mut reg = runner.registry.lock().await;
        match reg.create_job_group(
            &runner.agent_id,
            &goal,
            &effective_tasks,
            &disjoint_paths,
            worktree_isolated,
            &runner.cwd,
        ) {
            Ok(created) => created,
            Err(e) => return Err(format!("delegate: {e:#}")),
        }
    };

    // Display labels snapshot once (stable now that the group exists);
    // used by the monitor roster, peer prompts, and the summary.
    let (monitor_full, peer_fulls) = {
        let reg = runner.registry.lock().await;
        (
            monitor_id
                .as_ref()
                .map(|id| crate::ui_graph::display_full_scoped(&reg, &runner.agent_id, id)),
            peers
                .iter()
                .map(|pid| crate::ui_graph::display_full_scoped(&reg, &runner.agent_id, pid))
                .collect::<Vec<String>>(),
        )
    };
    let peer_named_list: Vec<String> = peers
        .iter()
        .enumerate()
        .map(|(i, _pid)| {
            let full = peer_fulls.get(i).map(|s| s.as_str()).unwrap_or("L?G?A?");
            full.to_string()
        })
        .collect();

    // Monitor alignment FIRST (before any peer spawns): roster in its task,
    // assignment prompt as the wake reason, then await the run.
    let mut alignment_note = String::new();
    let mut wake_note = String::new();
    if let Some(mid) = &monitor_id {
        {
            let mut reg = runner.registry.lock().await;
            let mut roster = format!(
                "You are the Monitor/Lead (message board coordinator) for this group. Goal: {goal}\nAgents: {peer_count}\nPeers:\n"
            );
            for (i, pid) in peers.iter().enumerate() {
                let full = peer_fulls.get(i).map(|s| s.as_str()).unwrap_or("L?G?A?");
                let slice = disjoint_paths
                    .get(i)
                    .cloned()
                    .filter(|s| !s.trim().is_empty())
                    .or_else(|| reg.agents.get(pid).and_then(|a| a.worktree.clone()))
                    .or_else(|| reg.agents.get(pid).map(|a| a.cwd.clone()))
                    .unwrap_or_else(|| runner.cwd.display().to_string());
                let _ = pid;
                roster.push_str(&format!(
                    "- {full}: {} (slice: {slice})\n",
                    effective_tasks.get(i).map(|s| s.as_str()).unwrap_or("")
                ));
            }
            if !explicit_tasks {
                roster.push_str(
                    "Split the goal into one concrete subtask per peer and send each peer its assignment via board_send to their display label. Confirm boundaries/disjoint paths, then finish and sleep.",
                );
            } else {
                roster.push_str(
                    "The per-peer tasks above are explicit assignments from the delegator. Do NOT re-split or re-delegate them; confirm boundaries/disjoint paths with each peer via the board, then finish and sleep.",
                );
            }
            if let Some(m) = reg.agents.get_mut(mid) {
                m.task = roster;
                m.last_activity_unix = now_unix();
            }
            let _ = reg.save();
        }
        let assignment_prompt = if !explicit_tasks {
            format!(
                "You are the Monitor/Lead (message board coordinator) for this group. Goal: {goal}. Agents: {peer_count}. Peers: {}. Split the goal into one concrete subtask per peer and send each peer its assignment via board_send to their display label. Then finish and sleep.",
                peer_named_list.join(", ")
            )
        } else {
            format!(
                "You are the Monitor/Lead (message board coordinator) for this group. Goal: {goal}. Agents: {peer_count}. Peers: {}. The per-peer tasks in your roster are explicit assignments: do NOT re-split or re-delegate them. Confirm boundaries/disjoint paths with each peer via the board, then finish and sleep.",
                peer_named_list.join(", ")
            )
        };
        let woken = wake_monitor_runner(
            runner.registry.clone(),
            runner.board.clone(),
            runner.provider.clone(),
            runner.config.clone(),
            runner.interrupt.clone(),
            runner.system_prompt.clone(),
            mid,
            &assignment_prompt,
        )
        .await;
        if !woken {
            wake_note = "\nmonitor alignment wake did not spawn a runner; peers starting anyway"
                .to_string();
        }
        // Await alignment: poll every 250ms up to 120s until the monitor is
        // back to SleepingMonitor (or otherwise no longer Running).
        // Delegator interrupt wins over everything: abort BEFORE spawning
        // peers, killing the just-created group. A timeout alone (no
        // interrupt) still proceeds with the peers.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
        loop {
            if *runner.interrupt.borrow() {
                {
                    let mut reg = runner.registry.lock().await;
                    let _ = reg.kill_group(&gid);
                }
                return Err(format!(
                    "delegate interrupted during monitor alignment; group {gid} killed"
                ));
            }
            let done = {
                let reg = runner.registry.lock().await;
                match reg.agents.get(mid) {
                    Some(a) => a.status != AgentStatus::Running,
                    None => true,
                }
            };
            if done {
                break;
            }
            if std::time::Instant::now() >= deadline {
                alignment_note =
                    "\nalignment timed out after 120s, peers starting anyway".to_string();
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        }
        // Final guard: an interrupt landing between the last poll and the
        // peer spawns below must also abort (no peers spawned).
        if *runner.interrupt.borrow() {
            {
                let mut reg = runner.registry.lock().await;
                let _ = reg.kill_group(&gid);
            }
            return Err(format!(
                "delegate interrupted during monitor alignment; group {gid} killed"
            ));
        }
    }

    // Collect assignments the monitor queued for each peer (still pending;
    // marked delivered once the peer that carries them has spawned).
    // Name snapshot (registry) taken before the board lock.
    let mut bodies_by_peer: Vec<Vec<String>> = Vec::new();
    {
        let raw_by_peer: Vec<Vec<(String, String)>> = {
            let board = runner.board.lock().await;
            peers
                .iter()
                .map(|pid| {
                    board
                        .pending_for(pid)
                        .iter()
                        .map(|m| (m.from.clone(), m.body.clone()))
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        let names = {
            let reg = runner.registry.lock().await;
            display_name_map(&reg)
        };
        for raw in raw_by_peer {
            bodies_by_peer.push(
                raw.iter()
                    .map(|(from, body)| {
                        format!("[board from {}] {}", named_from_map(&names, from), body)
                    })
                    .collect(),
            );
        }
    }

    // Spawn peers with the legacy monitor/sibling/slice prefix + assignment.
    let mut spawned: Vec<String> = Vec::new();
    let mut spawn_failures: Vec<String> = Vec::new();
    let mut assignments_sent: usize = 0;
    for (i, pid) in peers.iter().enumerate() {
        let agent_cwd = {
            let reg = runner.registry.lock().await;
            reg.agents
                .get(pid)
                .map(|a| PathBuf::from(&a.cwd))
                .unwrap_or_else(|| runner.cwd.clone())
        };
        let slice = disjoint_paths
            .get(i)
            .cloned()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| agent_cwd.display().to_string());
        let bodies = &bodies_by_peer[i];
        let monitor_named = match &monitor_full {
            Some(full) => full.clone(),
            None => "(none)".to_string(),
        };
        let siblings_named: Vec<String> = peer_named_list
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, s)| s.clone())
            .collect();
        let mut prompt = format!(
            "Monitor: {}. Siblings: {}.\nYour slice: {}.\n\n{}",
            monitor_named,
            siblings_named.join(", "),
            slice,
            effective_tasks.get(i).map(|s| s.as_str()).unwrap_or("")
        );
        if !bodies.is_empty() {
            prompt.push_str(&format!(
                "\n\nAssignment from Monitor:\n{}\n\nProceed with this assignment (it refines the task above).",
                bodies.join("\n")
            ));
        } else if monitor_id.is_some() {
            prompt.push_str(
                "\n\nNo separate Monitor assignment was queued before spawn; proceed with the task above and check the board or message your Monitor if blocked.",
            );
        }
        match spawn_subagent(
            &runner.agent_id,
            &prompt,
            agent_cwd,
            runner.provider.clone(),
            runner.config.clone(),
            runner.registry.clone(),
            runner.board.clone(),
            runner.interrupt.clone(),
            runner.system_prompt.clone(),
            pid.clone(),
        ) {
            Ok(_) => {
                spawned.push(pid.clone());
                assignments_sent += bodies.len();
                if !bodies.is_empty() {
                    // Assignment is carried in the spawn prompt now; consume
                    // the board copies so run-then-deliver does not repeat it.
                    let mut board = runner.board.lock().await;
                    let _ = board.deliver_pending(pid);
                }
            }
            Err(e) => {
                let full = peer_fulls.get(i).map(|s| s.as_str()).unwrap_or("L?G?A?");
                spawn_failures.push(format!("{full}: {e:#}"));
            }
        }
    }

    let actual_worktree_iso = {
        let reg = runner.registry.lock().await;
        reg.groups
            .get(&gid)
            .map(|g| g.worktree_isolated)
            .unwrap_or(worktree_isolated)
    };
    let failures_note = if spawn_failures.is_empty() {
        String::new()
    } else {
        format!("\nspawn failures: {}", spawn_failures.join("; "))
    };
    Ok(format_delegate_summary(
        &gid,
        monitor_id
            .as_ref()
            .zip(monitor_full.as_ref())
            .map(|(id, full)| (id.as_str(), full.as_str())),
        &spawned,
        &peers,
        &peer_fulls,
        actual_worktree_iso,
        &disjoint_paths,
        assignments_sent,
        &alignment_note,
        &wake_note,
        &failures_note,
        "",
    ))
}

/// Spawn a sub-agent task in the background with its own notebook.
#[allow(clippy::too_many_arguments)]
pub fn spawn_subagent(
    parent_id: &str,
    task: &str,
    cwd: PathBuf,
    provider: ProviderConfig,
    config: Config,
    registry: Arc<Mutex<Registry>>,
    board: Arc<Mutex<MessageBoard>>,
    interrupt: watch::Receiver<bool>,
    system_prompt: String,
    agent_id: String,
) -> Result<String> {
    spawn_subagent_streaming(
        parent_id,
        task,
        cwd,
        provider,
        config,
        registry,
        board,
        interrupt,
        system_prompt,
        agent_id,
        None,
    )
}

/// Streaming spawn (TUI): when `delta_tx` is Some, provider text deltas are
/// forwarded as `(agent_id, text)` on that unbounded channel.
#[allow(clippy::too_many_arguments)]
pub fn spawn_subagent_streaming(
    parent_id: &str,
    task: &str,
    cwd: PathBuf,
    provider: ProviderConfig,
    config: Config,
    registry: Arc<Mutex<Registry>>,
    board: Arc<Mutex<MessageBoard>>,
    interrupt: watch::Receiver<bool>,
    system_prompt: String,
    agent_id: String,
    delta_tx: Option<tokio::sync::mpsc::UnboundedSender<(String, String)>>,
) -> Result<String> {
    // Per-agent interrupt (TUI v7): the `interrupt` parameter is the
    // PARENT's receiver, retained only for API compatibility with existing
    // callers (tools/workflow/schedule). The child runner must NOT inherit
    // it — a parent interrupt would cascade into every child. Subscribe to
    // this agent's own registry channel instead, cleared so a re-woken
    // agent (monitor re-wake, wake_agent resume) starts un-signalled.
    let _ = &interrupt;
    let own_sender = interrupt_sender_for(&agent_id);
    own_sender.send_modify(|v| *v = false);
    let own_rx = own_sender.subscribe();
    let nb = Notebook::open(&agent_id, &notebook_root())?;
    let runner = Arc::new(Runner {
        agent_id: agent_id.clone(),
        provider,
        cwd,
        notebook: Arc::new(Mutex::new(nb)),
        board: board.clone(),
        registry: registry.clone(),
        config,
        interrupt: own_rx,
        system_prompt,
        max_steps: 30,
    });
    let pid = agent_id.clone();
    let task_owned = task.to_string();
    tokio::spawn(async move {
        let task = task_owned.as_str();
        // Wake/resume seeding: an agent with a prior session log (woken
        // monitor via `wake_monitor_runner`, `wake_agent` resume) restarts
        // from its derived history; a fresh agent (empty log) starts from
        // `[system]` only. Drop a trailing user message equal to `task`
        // (`run_turn` pushes its own copy).
        let has_prior_log = crate::session::SessionLog::open(&pid, &notebook_root())
            .map(|log| !log.events.is_empty())
            .unwrap_or(false);
        let mut history = if has_prior_log {
            let mut h = wake_seed_history(&pid, &runner.system_prompt);
            if h.last()
                .map(|m| m.role == "user" && m.content == task)
                .unwrap_or(false)
            {
                h.pop();
            }
            h
        } else {
            vec![ChatMessage::system(&runner.system_prompt)]
        };
        // Streaming: bounded per-turn channel -> forwarder -> (agent_id,text).
        let (turn_tx, forwarder) = match &delta_tx {
            Some(dt) => {
                let (tx, mut rx) = mpsc::channel::<String>(64);
                let dt = dt.clone();
                let aid = pid.clone();
                let handle = tokio::spawn(async move {
                    while let Some(text) = rx.recv().await {
                        let _ = dt.send((aid.clone(), text));
                    }
                });
                (Some(tx), Some(handle))
            }
            None => (None, None),
        };
        // Spawn-after-kill suppression: an agent killed before its runner
        // started (e.g. peer spawned by delegate_flow after a revert killed
        // its group during monitor alignment) must not run a turn. The
        // status check at step top would also stop it, but only after the
        // turn input was written to its notebook; refuse up front instead.
        // The Err completion branch below preserves Killed (Running-only).
        let pre_killed = {
            let reg = registry.lock().await;
            reg.agents
                .get(&pid)
                .map(|a| a.status == AgentStatus::Killed)
                .unwrap_or(false)
        };
        let run_result = if pre_killed {
            Err(anyhow!("agent {pid} is KILLED (spawn suppressed)"))
        } else {
            runner.run_turn(&mut history, task, turn_tx).await
        };
        if let Some(h) = forwarder {
            let _ = h.await;
        }
        match run_result {
            Ok(out) => {
                let is_monitor = {
                    let reg = registry.lock().await;
                    reg.agents.get(&pid).map(|a| a.is_monitor).unwrap_or(false)
                };
                if is_monitor {
                    // Monitor alignment/wrap-up done: sleep again (not COMPLETED).
                    // If board mail queued while we ran (e.g. group-completion
                    // wake that no-ops'd against our RUNNING guard), re-wake now.
                    let mut reg = registry.lock().await;
                    if let Some(a) = reg.agents.get_mut(&pid) {
                        if a.status == AgentStatus::Running {
                            a.status = AgentStatus::SleepingMonitor;
                        }
                    }
                    let _ = reg.save();
                    drop(reg);
                    let has_pending = {
                        let board = board.lock().await;
                        !board.pending_for(&pid).is_empty()
                    };
                    if has_pending {
                        let _ = wake_monitor_runner(
                            registry.clone(),
                            board.clone(),
                            runner.provider.clone(),
                            runner.config.clone(),
                            runner.interrupt.clone(),
                            runner.system_prompt.clone(),
                            &pid,
                            "pending board messages arrived while previous monitor run was active",
                        )
                        .await;
                    }
                } else {
                    // 11a: merge worktree branch back BEFORE group completion
                    // accounting, so conflicts surface while peers still run.
                    let (wt_path, parent_cwd_of_peer, pid_full) = {
                        let reg = registry.lock().await;
                        let wt = reg
                            .agents
                            .get(&pid)
                            .and_then(|a| a.worktree.clone())
                            .map(PathBuf::from);
                        let pcwd = reg
                            .agents
                            .get(&pid)
                            .and_then(|a| a.parent.clone())
                            .and_then(|par| reg.agents.get(&par).map(|a| a.cwd.clone()))
                            .map(PathBuf::from)
                            .unwrap_or_else(|| runner.cwd.clone());
                        let pid_full = crate::ui_graph::display_full(&reg, &pid);
                        (wt, pcwd, pid_full)
                    };
                    if let Some(wt) = wt_path {
                        let pid2 = pid.clone();
                        let merge_res = tokio::task::spawn_blocking(move || {
                            merge_agent_worktree(&parent_cwd_of_peer, &pid2, &wt)
                        })
                        .await;
                        match merge_res {
                            Ok(Ok(msg)) => {
                                let mut nb = runner.notebook.lock().await;
                                nb.append_note(
                                    "worktree_merge",
                                    None,
                                    &format!("merge {pid_full} worktree"),
                                    &msg,
                                );
                            }
                            Ok(Err(e)) => {
                                let mut nb = runner.notebook.lock().await;
                                nb.append_note(
                                    "worktree_merge",
                                    None,
                                    &format!("merge {pid_full} worktree CONFLICT"),
                                    &format!("{e:#}"),
                                );
                                drop(nb);
                                let reg = registry.lock().await;
                                let recipient = reg.monitor_of(&pid).or_else(|| {
                                    reg.agents.get(&pid).and_then(|a| a.parent.clone())
                                });
                                if let Some(rec) = recipient {
                                    let mut b = board.lock().await;
                                    let _ = b.send(
                                        &pid,
                                        &rec,
                                        &format!("merge conflict for {pid_full}: {e:#}"),
                                        &reg,
                                    );
                                }
                            }
                            Err(e) => {
                                crate::elog!("[subagent {pid_full}] merge task failed: {e}");
                            }
                        }
                    }
                    let mut reg = registry.lock().await;
                    let still_running = reg
                        .agents
                        .get(&pid)
                        .map(|a| a.status == AgentStatus::Running)
                        .unwrap_or(false);
                    if still_running {
                        let _ = reg.complete_agent(&pid);
                    }
                    // Group state via central recompute (11b).
                    let gid = reg.agents.get(&pid).and_then(|a| a.job_group.clone());
                    let mut monitor_to_wake: Option<String> = None;
                    if let Some(gid) = gid {
                        let before = reg.groups.get(&gid).map(|g| g.state);
                        recompute_group_state(&mut reg, &gid);
                        let after = reg.groups.get(&gid).map(|g| g.state);
                        if after == Some(JobGroupState::Completed)
                            && before != Some(JobGroupState::Completed)
                        {
                            monitor_to_wake = reg.groups.get(&gid).and_then(|g| g.monitor.clone());
                            let _ = reg.save();
                            if let Some(mid) = &monitor_to_wake {
                                let pid_full = crate::ui_graph::display_full(&reg, &pid);
                                let mut board = board.lock().await;
                                let _ = board.send(&pid, mid, &format!("peer {pid_full} finished; group completed — all peers finished; monitor may wrap up."), &reg);
                            }
                        }
                    }
                    drop(reg);
                    if let Some(mid) = monitor_to_wake {
                        let _ = wake_monitor_runner(
                            registry.clone(),
                            board.clone(),
                            runner.provider.clone(),
                            runner.config.clone(),
                            runner.interrupt.clone(),
                            runner.system_prompt.clone(),
                            &mid,
                            "group completed — wrap up and report",
                        )
                        .await;
                    }
                }
                let _ = out;
            }
            Err(e) => {
                let mut reg = registry.lock().await;
                let is_monitor = reg.agents.get(&pid).map(|a| a.is_monitor).unwrap_or(false);
                if let Some(a) = reg.agents.get_mut(&pid) {
                    if is_monitor {
                        // 11e: a failed Monitor run sleeps again (preserve
                        // Paused/Stopped/Archived user states).
                        if a.status == AgentStatus::Running {
                            a.status = AgentStatus::SleepingMonitor;
                        }
                    } else if a.status == AgentStatus::Running {
                        // Only a still-Running agent becomes Stopped on
                        // failure. Preserve PAUSED/ARCHIVED/KILLED/COMPLETED
                        // control states — in particular a killed agent
                        // (whose interrupt we signalled) must stay Killed,
                        // never be overwritten to Stopped.
                        a.status = AgentStatus::Stopped;
                    }
                }
                // Peer group state via central recompute (11b/11e).
                let gid = reg.agents.get(&pid).and_then(|a| a.job_group.clone());
                if let Some(gid) = gid {
                    recompute_group_state(&mut reg, &gid);
                }
                let pid_full = crate::ui_graph::display_full(&reg, &pid);
                let _ = reg.save();
                crate::elog!("[subagent {pid_full}] stopped: {e:#}");
            }
        }
        // Runner finished: leave this agent's channel un-signalled for a
        // possible later re-wake (spawn also clears on subscribe).
        clear_agent_interrupt(&pid);
    });
    let _ = parent_id;
    Ok(agent_id)
}

pub fn build_system_prompt(cwd: &Path) -> String {
    let mut s = String::from(
        "You are agent0, a coding agent harness (Rust port of the DeepSeek Harness architecture).\n\
You have typed tools. Rules:\n\
- EVERY execution tool call requires a non-empty `reason`: a brief rationale, or \"nan\"/\"none\" for trivial/routine actions (cd, ls).\n\
- Your canonical notebook is hidden by default. Use notebook_read_slice / notebook_search / notebook_grep and raw_log_read / raw_log_search to retrieve exact earlier outputs on demand.\n\
- Context compaction may occur at a soft watermark (75-80%): a fresh copy of you boots from System + Compacted Notebook + Handoff Summary + Git/Env snapshot. Keep commands and reasons meaningful — they survive compaction.\n\
- Multi-agent: use `delegate` for job groups (Monitor/Lead + peers). Message board is scoped (parent<->child, same-group peers); cross-group goes via monitor/parent. escalate_to_lead wakes your lead.\n\
- Skills are progressively loaded: catalogue below; call load_skill when a description matches.\n\
- Prefer LSP diagnostics after edits. Verify with builds/tests.\n",
    );
    s.push_str(&crate::skills::instructions_block(cwd));
    s.push_str(&crate::skills::skills_catalogue(cwd));
    s.push_str(&format!(
        "\nWorking directory: {}\n{} ",
        cwd.display(),
        crate::skills::home().display()
    ));
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    fn test_home() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let dir = std::env::temp_dir().join(format!("agent0-test-home-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).ok();
            std::env::set_var("AGENT0_HOME", &dir);
        });
    }
    fn t_reg() -> Registry {
        Registry {
            agents: HashMap::new(),
            groups: HashMap::new(),
            counter: 0,
        }
    }
    fn mk_agent(
        t: &AgentState,
        id: &str,
        parent: Option<&str>,
        group: Option<&str>,
        is_monitor: bool,
        status: AgentStatus,
    ) -> AgentState {
        let mut a = t.clone();
        a.id = id.to_string();
        a.level = 1;
        a.parent = parent.map(|s| s.to_string());
        a.job_group = group.map(|s| s.to_string());
        a.title = id.to_string();
        a.task = id.to_string();
        a.status = status;
        a.is_monitor = is_monitor;
        a.paused_mid_run = false;
        a.worktree = None;
        a.notebook_dir = notebook_root().join(id).display().to_string();
        a
    }
    #[test]
    fn board_scoping_rules() {
        test_home();
        let mut reg = t_reg();
        // manual graph: L0 main -> group with monitor+2 peers
        let cwd = PathBuf::from("/tmp");
        let main = reg.create_main_agent(&cwd, "main");
        let (_g, monitor, peers) = reg
            .create_job_group(&main, "task", &["a".into(), "b".into()], &[], false, &cwd)
            .unwrap();
        let monitor = monitor.unwrap();
        let board = MessageBoard::default();
        // peer <-> peer allowed
        assert!(board.can_message(&peers[0], &peers[1], &reg));
        // delegator parent <-> non-lead peer NOT direct (routes via monitor)
        assert!(!board.can_message(&main, &peers[0], &reg));
        assert!(!board.can_message(&peers[0], &main, &reg));
        // peer -> monitor allowed (same group)
        assert!(board.can_message(&peers[0], &monitor, &reg));
        // second main (other root) -> peer NOT allowed directly
        let other = reg.create_main_agent(&cwd, "other");
        assert!(!board.can_message(&other, &peers[0], &reg));
    }
    #[test]
    fn cross_group_routes_via_monitor() {
        test_home();
        let mut reg = t_reg();
        let cwd = PathBuf::from("/tmp");
        let main = reg.create_main_agent(&cwd, "main");
        let (_g, monitor, peers) = reg
            .create_job_group(&main, "t", &["a".into(), "b".into()], &[], false, &cwd)
            .unwrap();
        let monitor = monitor.unwrap();
        let mut board = MessageBoard::default();
        // parent of a peer from another tree: use peer[0] -> main2 (unrelated root)
        let main2 = reg.create_main_agent(&cwd, "main2");
        let msg = board
            .send(&peers[0], &main2, "cross group hello", &reg)
            .unwrap();
        assert!(msg.contains("L1G1A0"), "{msg}");
        let last = board.messages.last().unwrap();
        assert_eq!(last.to, monitor);
        assert_eq!(last.routed_via.as_deref(), Some(monitor.as_str()));
        // run-then-deliver drains once
        let delivered = board.deliver_pending(&monitor);
        assert!(delivered.contains("cross group hello"));
        assert!(board.deliver_pending(&monitor).is_empty());
    }
    #[test]
    fn board_peer_parent_routes_via_monitor() {
        test_home();
        let mut reg = t_reg();
        let cwd = PathBuf::from("/tmp");
        let main = reg.create_main_agent(&cwd, "main");
        let (_g, monitor, peers) = reg
            .create_job_group(&main, "t", &["a".into(), "b".into()], &[], false, &cwd)
            .unwrap();
        let monitor = monitor.unwrap();
        let mut board = MessageBoard::default();
        assert!(!board.can_message(&peers[0], &main, &reg));
        assert!(!board.can_message(&main, &peers[0], &reg));
        assert!(board.can_message(&peers[0], &monitor, &reg));
        assert!(board.can_message(&main, &monitor, &reg));
        assert!(board.can_message(&monitor, &main, &reg));

        // Peer -> delegator parent routes to the monitor.
        let text = board
            .send(&peers[0], &main, "need parent input", &reg)
            .unwrap();
        assert!(text.contains("L1G1A0"), "{text}");
        let last = board.messages.last().unwrap();
        assert_eq!(last.to, monitor);
        assert_eq!(last.routed_via.as_deref(), Some(monitor.as_str()));
        assert_eq!(last.original_to.as_deref(), Some(main.as_str()));

        // Delegator parent -> peer routes to the monitor (not grandparent).
        let text = board
            .send(&main, &peers[1], "peer instructions", &reg)
            .unwrap();
        assert!(text.contains("L1G1A0"), "{text}");
        let last = board.messages.last().unwrap();
        assert_eq!(last.to, monitor);
        assert_eq!(last.routed_via.as_deref(), Some(monitor.as_str()));
        assert_eq!(last.original_to.as_deref(), Some(peers[1].as_str()));

        // Peer -> monitor stays direct.
        let text = board.send(&peers[0], &monitor, "status", &reg).unwrap();
        assert!(text.contains("L1G1A0"), "{text}");
        let last = board.messages.last().unwrap();
        assert_eq!(last.to, monitor);
        assert!(last.routed_via.is_none());
        assert!(last.original_to.is_none());
    }
    #[test]
    fn interrupt_registry_create_signal_clear() {
        let suffix = format!("{}-{}", std::process::id(), now_unix());
        let a = format!("int-a-{suffix}");
        let b = format!("int-b-{suffix}");
        let unknown = format!("int-unknown-{suffix}");
        assert!(!signal_agent_interrupt(&unknown));
        let tx_a = interrupt_sender_for(&a);
        let rx_a = tx_a.subscribe();
        assert!(!*rx_a.borrow());
        // Independent channels per agent.
        let tx_b = interrupt_sender_for(&b);
        let rx_b = tx_b.subscribe();
        assert!(signal_agent_interrupt(&a));
        assert!(*rx_a.borrow());
        assert!(!*rx_b.borrow());
        assert_eq!(
            signal_agents_interrupt(&[a.clone(), b.clone(), unknown.clone()]),
            2
        );
        assert!(*rx_b.borrow());
        clear_agent_interrupt(&a);
        assert!(!*rx_a.borrow());
        // Sender identity is stable per agent id.
        let rx_a2 = interrupt_sender_for(&a).subscribe();
        assert!(!*rx_a2.borrow());
        assert!(signal_agent_interrupt(&b));
        clear_agent_interrupt(&b);
    }
    #[test]
    fn kill_agent_signals_own_interrupt() {
        test_home();
        let suffix = format!("kill{}-{}", std::process::id(), now_unix());
        let mut reg = t_reg();
        let cwd = PathBuf::from("/tmp");
        let main = reg.create_main_agent(&cwd, "main");
        let template = reg.agents.get(&main).unwrap().clone();
        let victim = format!("kill-victim-{suffix}");
        let mut v = template.clone();
        v.id = victim.clone();
        v.parent = Some(main.clone());
        v.status = AgentStatus::Running;
        reg.agents.insert(victim.clone(), v);
        let rx = interrupt_sender_for(&victim).subscribe();
        assert!(!*rx.borrow());
        reg.kill_agent(&victim).unwrap();
        assert_eq!(reg.agents.get(&victim).unwrap().status, AgentStatus::Killed);
        assert!(*rx.borrow(), "kill must signal the agent's own channel");
        clear_agent_interrupt(&victim);
    }
    #[test]
    fn tool_marker_summary_flattens_and_truncates() {
        let call = ToolCall {
            id: "c1".into(),
            name: "shell".into(),
            arguments: serde_json::json!({"command": "echo a\necho b", "reason": "x"}),
        };
        assert_eq!(tool_marker_summary(&call), "echo a echo b");
        let call = ToolCall {
            id: "c2".into(),
            name: "read_file".into(),
            arguments: serde_json::json!({"path": "src/main.rs", "reason": "x"}),
        };
        assert_eq!(tool_marker_summary(&call), "src/main.rs");
        let long = "x".repeat(200);
        let call = ToolCall {
            id: "c3".into(),
            name: "shell".into(),
            arguments: serde_json::json!({"command": long}),
        };
        assert_eq!(tool_marker_summary(&call).chars().count(), 80);
    }
    #[test]
    fn job_group_requires_monitor_for_multi_peer() {
        test_home();
        let mut reg = t_reg();
        let cwd = PathBuf::from("/tmp");
        let main = reg.create_main_agent(&cwd, "main");
        let (_g1, m1, _) = reg
            .create_job_group(&main, "single", &["only".into()], &[], false, &cwd)
            .unwrap();
        assert!(m1.is_none());
        let (gid, m2, peers) = reg
            .create_job_group(
                &main,
                "multi",
                &["a".into(), "b".into(), "c".into()],
                &[],
                false,
                &cwd,
            )
            .unwrap();
        assert!(m2.is_some());
        assert_eq!(peers.len(), 3);
        let g = reg.groups.get(&gid).unwrap();
        assert_eq!(g.state, JobGroupState::Running);
        // levels: peers one below main
        assert_eq!(reg.agents.get(&peers[0]).unwrap().level, 1);
    }
    #[test]
    fn group_transition_validation() {
        test_home();
        let mut reg = t_reg();
        let cwd = PathBuf::from("/tmp");
        let main = reg.create_main_agent(&cwd, "main");
        let (gid, _m, _p) = reg
            .create_job_group(&main, "t", &["a".into()], &[], false, &cwd)
            .unwrap();
        // RUNNING -> RUNNING invalid; RUNNING -> COMPLETED ok; then stuck.
        assert!(reg.set_group_state(&gid, JobGroupState::Running).is_err());
        assert!(reg.set_group_state(&gid, JobGroupState::Completed).is_ok());
        assert!(reg.set_group_state(&gid, JobGroupState::Running).is_err());
        assert!(reg.set_group_state(&gid, JobGroupState::Stopped).is_err());
        // ARCHIVED from any.
        assert!(reg.set_group_state(&gid, JobGroupState::Archived).is_ok());
        // recompute keeps ARCHIVED sticky.
        recompute_group_state(&mut reg, &gid);
        assert_eq!(reg.groups.get(&gid).unwrap().state, JobGroupState::Archived);
        // RUNNING only from STOPPED.
        let (gid2, _m2, _p2) = reg
            .create_job_group(&main, "t2", &["a".into()], &[], false, &cwd)
            .unwrap();
        assert!(reg.set_group_state(&gid2, JobGroupState::Stopped).is_ok());
        assert!(reg.set_group_state(&gid2, JobGroupState::Running).is_ok());
    }
    #[test]
    fn worktree_branch_arg_builder() {
        let dest = PathBuf::from("/tmp/wt/agent-7");
        let create = worktree_add_args("agent-7", &dest, true);
        assert_eq!(
            create,
            vec![
                "worktree",
                "add",
                "-b",
                "wt/agent-7",
                "/tmp/wt/agent-7",
                "HEAD"
            ]
        );
        let reuse = worktree_add_args("agent-7", &dest, false);
        assert_eq!(
            reuse,
            vec!["worktree", "add", "/tmp/wt/agent-7", "wt/agent-7"]
        );
    }
    #[test]
    fn reconcile_zombies_pauses_running_peers() {
        test_home();
        let mut reg = t_reg();
        let cwd = PathBuf::from("/tmp");
        let main = reg.create_main_agent(&cwd, "main");
        let (_g, _m, peers) = reg
            .create_job_group(&main, "t", &["a".into(), "b".into()], &[], false, &cwd)
            .unwrap();
        let n = reconcile_zombies(&mut reg);
        assert_eq!(n, 2);
        assert_eq!(
            reg.agents.get(&peers[0]).unwrap().status,
            AgentStatus::Paused
        );
        assert!(reg.agents.get(&peers[0]).unwrap().paused_mid_run);
        // L0 main untouched (created Completed/idle, never Running)
        assert_eq!(
            reg.agents.get(&main).unwrap().status,
            AgentStatus::Completed
        );
    }
    #[test]
    fn wake_note_paused_vs_after_parent() {
        test_home();
        let mut reg = t_reg();
        let cwd = PathBuf::from("/tmp");
        let main = reg.create_main_agent(&cwd, "main");
        let (_g, _m, peers) = reg
            .create_job_group(&main, "t", &["a".into()], &[], false, &cwd)
            .unwrap();
        reg.pause_agent(&peers[0]).unwrap();
        let note = reg.wake_agent(&peers[0]).unwrap();
        assert!(note.contains("PAUSED MID-RUN"));
        // now complete parent, stop child, wake -> after parent completed
        reg.pause_agent(&peers[0]).unwrap();
        reg.complete_agent(&main).unwrap();
        // paused_mid_run still true from pause; clear via stop then wake
        reg.stop_agent(&peers[0]).unwrap();
        let note2 = reg.wake_agent(&peers[0]).unwrap();
        assert!(note2.contains("AFTER YOUR PARENT RUN COMPLETED"));
    }
    #[test]
    fn notify_user_action_recipients_parent_and_monitor() {
        test_home();
        let mut reg = t_reg();
        let cwd = PathBuf::from("/tmp");
        let main = reg.create_main_agent(&cwd, "main");
        let (_g, monitor, peers) = reg
            .create_job_group(&main, "t", &["a".into(), "b".into()], &[], false, &cwd)
            .unwrap();
        let monitor = monitor.unwrap();
        let mut board = MessageBoard::default();

        // Peer target: parent + group monitor are notified.
        let n = notify_user_action(&reg, &mut board, &peers[0], "pause", "A1");
        assert_eq!(n, 2);
        let mut tos: Vec<&str> = board.messages.iter().map(|m| m.to.as_str()).collect();
        tos.sort();
        let mut expected = vec![main.as_str(), monitor.as_str()];
        expected.sort();
        assert_eq!(tos, expected);
        let expected_body = "[user] pause A1".to_string();
        assert!(board.messages.iter().all(|m| m.body == expected_body));

        // Monitor as target: parent only (monitor does not notify itself).
        board.messages.clear();
        let n2 = notify_user_action(&reg, &mut board, &monitor, "stop", "A0");
        assert_eq!(n2, 1);
        assert_eq!(board.messages.len(), 1);
        assert_eq!(board.messages[0].to, main);
        assert_eq!(board.messages[0].from, monitor);
        assert_eq!(board.messages[0].body, "[user] stop A0");

        // Unknown target and groupless root queue nothing.
        assert_eq!(
            notify_user_action(&reg, &mut board, "nope", "pause", "A?"),
            0
        );
        assert_eq!(
            notify_user_action(&reg, &mut board, &main, "pause", "A0"),
            0
        );
    }
    #[test]
    fn notify_user_action_plain_child_notifies_parent() {
        test_home();
        let mut reg = t_reg();
        let cwd = PathBuf::from("/tmp");
        let main = reg.create_main_agent(&cwd, "main");
        let mut plain = reg.agents.get(&main).unwrap().clone();
        plain.id = "plain-1".to_string();
        plain.level = 1;
        plain.parent = Some(main.clone());
        plain.job_group = None;
        plain.is_monitor = false;
        reg.agents.insert(plain.id.clone(), plain);

        let mut board = MessageBoard::default();
        let n = notify_user_action(&reg, &mut board, "plain-1", "pause", "A1");
        assert_eq!(n, 1);
        assert_eq!(board.messages[0].to, main);
        assert_eq!(board.messages[0].from, "plain-1");
        assert_eq!(board.messages[0].body, "[user] pause A1");
    }
    #[test]
    fn stage_of_maps_every_status() {
        assert_eq!(stage_of(&AgentStatus::Running), "in progress");
        assert_eq!(stage_of(&AgentStatus::SleepingMonitor), "in progress");
        assert_eq!(stage_of(&AgentStatus::Completed), "successful");
        assert_eq!(stage_of(&AgentStatus::Stopped), "failed");
        assert_eq!(stage_of(&AgentStatus::Killed), "killed");
        assert_eq!(stage_of(&AgentStatus::Paused), "inactive");
        assert_eq!(stage_of(&AgentStatus::Archived), "inactive");
        assert_eq!(AgentStatus::Killed.label(), "KILLED");
        assert_eq!(AgentStatus::Killed.stage(), "killed");
        assert_eq!(JobGroupState::Killed.label(), "KILLED");
        // Serde SCREAMING_SNAKE_CASE round-trips the new variants.
        let s = serde_json::to_string(&AgentStatus::Killed).unwrap();
        assert_eq!(s, "\"KILLED\"");
        assert_eq!(
            serde_json::from_str::<AgentStatus>(&s).unwrap(),
            AgentStatus::Killed
        );
        let g = serde_json::to_string(&JobGroupState::Killed).unwrap();
        assert_eq!(g, "\"KILLED\"");
    }
    #[test]
    fn kill_transitions_respect_terminal_completed() {
        test_home();
        let mut reg = t_reg();
        let cwd = PathBuf::from("/tmp");
        let main = reg.create_main_agent(&cwd, "main");
        let (gid, monitor, peers) = reg
            .create_job_group(&main, "t", &["a".into(), "b".into()], &[], false, &cwd)
            .unwrap();
        let monitor = monitor.unwrap();
        // Paused -> Killed; group still Running while the other peer runs.
        reg.pause_agent(&peers[0]).unwrap();
        let msg = reg.kill_agent(&peers[0]).unwrap();
        assert!(msg.contains("KILLED"), "{msg}");
        assert_eq!(
            reg.agents.get(&peers[0]).unwrap().status,
            AgentStatus::Killed
        );
        assert!(!reg.agents.get(&peers[0]).unwrap().paused_mid_run);
        assert_eq!(reg.groups.get(&gid).unwrap().state, JobGroupState::Running);
        // Running -> Killed; no peer Running + >=1 Killed -> group Killed.
        reg.kill_agent(&peers[1]).unwrap();
        assert_eq!(
            reg.agents.get(&peers[1]).unwrap().status,
            AgentStatus::Killed
        );
        assert_eq!(reg.groups.get(&gid).unwrap().state, JobGroupState::Killed);
        // Idempotent: already Killed stays Killed.
        let again = reg.kill_agent(&peers[1]).unwrap();
        assert!(again.contains("already KILLED"), "{again}");
        assert_eq!(
            reg.agents.get(&peers[1]).unwrap().status,
            AgentStatus::Killed
        );
        // Completed is terminal for kill: stays Completed.
        reg.complete_agent(&main).unwrap();
        let done = reg.kill_agent(&main).unwrap();
        assert!(done.contains("already COMPLETED"), "{done}");
        assert_eq!(
            reg.agents.get(&main).unwrap().status,
            AgentStatus::Completed
        );
        // Sleeping monitor -> Killed via kill_agent, and via kill_group.
        assert_eq!(
            reg.agents.get(&monitor).unwrap().status,
            AgentStatus::SleepingMonitor
        );
        reg.kill_agent(&monitor).unwrap();
        assert_eq!(
            reg.agents.get(&monitor).unwrap().status,
            AgentStatus::Killed
        );
    }
    #[test]
    fn kill_group_kills_monitor_and_peers() {
        test_home();
        let mut reg = t_reg();
        let cwd = PathBuf::from("/tmp");
        let main = reg.create_main_agent(&cwd, "main");
        let (gid, monitor, peers) = reg
            .create_job_group(&main, "t", &["a".into(), "b".into()], &[], false, &cwd)
            .unwrap();
        let monitor = monitor.unwrap();
        // A completed peer stays completed; the rest are killed.
        reg.complete_agent(&peers[1]).unwrap();
        let msg = reg.kill_group(&gid).unwrap();
        assert!(msg.contains(&gid), "{msg}");
        assert_eq!(
            reg.agents.get(&monitor).unwrap().status,
            AgentStatus::Killed
        );
        assert_eq!(
            reg.agents.get(&peers[0]).unwrap().status,
            AgentStatus::Killed
        );
        assert_eq!(
            reg.agents.get(&peers[1]).unwrap().status,
            AgentStatus::Completed
        );
        assert_eq!(reg.groups.get(&gid).unwrap().state, JobGroupState::Killed);
        assert!(reg.kill_group("group-nope").is_err());
        assert!(reg.kill_agent("agent-nope").is_err());
    }
    #[test]
    fn kill_group_signals_monitor_and_peer_interrupts() {
        test_home();
        let mut reg = t_reg();
        let cwd = PathBuf::from("/tmp");
        let main = reg.create_main_agent(&cwd, "main");
        let (gid, monitor, peers) = reg
            .create_job_group(&main, "t", &["a".into(), "b".into()], &[], false, &cwd)
            .unwrap();
        let monitor = monitor.unwrap();
        // Interrupt channels are process-global keyed by agent id, and
        // agent ids repeat across parallel tests — clear stale latches
        // from sibling tests before asserting initial state.
        clear_agent_interrupt(&monitor);
        clear_agent_interrupt(&peers[0]);
        clear_agent_interrupt(&peers[1]);
        let rx_monitor = interrupt_sender_for(&monitor).subscribe();
        let rx_p0 = interrupt_sender_for(&peers[0]).subscribe();
        let rx_p1 = interrupt_sender_for(&peers[1]).subscribe();
        assert!(!*rx_monitor.borrow() && !*rx_p0.borrow() && !*rx_p1.borrow());
        reg.kill_group(&gid).unwrap();
        assert!(
            *rx_monitor.borrow(),
            "kill_group must signal the monitor's own channel"
        );
        assert!(
            *rx_p0.borrow() && *rx_p1.borrow(),
            "kill_group must signal every peer's own channel"
        );
        for id in [&monitor, &peers[0], &peers[1]] {
            assert_eq!(
                reg.agents.get(id).unwrap().status,
                AgentStatus::Killed,
                "{id}"
            );
            clear_agent_interrupt(id);
        }
    }
    #[test]
    fn complete_and_wake_never_resurrect_killed() {
        test_home();
        let mut reg = t_reg();
        let cwd = PathBuf::from("/tmp");
        let main = reg.create_main_agent(&cwd, "main");
        let (_g, _m, peers) = reg
            .create_job_group(&main, "t", &["a".into()], &[], false, &cwd)
            .unwrap();
        reg.kill_agent(&peers[0]).unwrap();
        // complete_agent funnel: Killed stays Killed (no resurrection).
        let msg = reg.complete_agent(&peers[0]).unwrap();
        assert!(msg.contains("already KILLED"), "{msg}");
        assert_eq!(
            reg.agents.get(&peers[0]).unwrap().status,
            AgentStatus::Killed
        );
        // wake_agent: dead agents cannot be woken.
        assert!(reg.wake_agent(&peers[0]).is_err());
        assert_eq!(
            reg.agents.get(&peers[0]).unwrap().status,
            AgentStatus::Killed
        );
    }
    #[test]
    fn format_delegate_summary_uses_display_primary() {
        let s = format_delegate_summary(
            "group-7",
            Some(("agent-50", "L1G1A0")),
            &["agent-51".to_string(), "agent-52".to_string()],
            &["agent-51".to_string(), "agent-52".to_string()],
            &["L1G1A1".to_string(), "L1G1A2".to_string()],
            true,
            &[],
            2,
            "",
            "",
            "",
            "",
        );
        // Revert-compatibility: group token recoverable from cell text.
        assert!(extract_group_ids(&s) == vec!["group-7".to_string()], "{s}");
        assert!(s.contains("monitor: L1G1A0"), "{s}");
        assert!(s.contains("peers: L1G1A1, L1G1A2"), "{s}");
        // No raw agent ids in model-visible summaries at all.
        assert!(!s.contains("agent-51") && !s.contains("agent-52"), "{s}");
        let single = format_delegate_summary(
            "group-3",
            None,
            &["agent-9".to_string()],
            &["agent-9".to_string()],
            &["L1G1A0".to_string()],
            false,
            &["src/a".to_string()],
            0,
            "",
            "",
            "",
            "\nworktree isolation unavailable (non-git cwd); running in shared cwd",
        );
        assert!(single.contains("(none — single agent)"), "{single}");
        assert!(single.contains("peers: L1G1A0"), "{single}");
        assert!(
            single.contains("worktree isolation unavailable"),
            "{single}"
        );
    }
    #[test]
    fn revert_kills_post_point_descendant_without_group_parse() {
        test_home();
        let suffix = std::process::id();
        let mut reg = t_reg();
        let cwd = PathBuf::from("/tmp");
        let main = reg.create_main_agent(&cwd, "main");
        let template = reg.agents.get(&main).unwrap().clone();
        let early = format!("rev-early-{suffix}");
        let late = format!("rev-late-{suffix}");
        let late_gc = format!("rev-late-gc-{suffix}");

        // Notebook: a plain shell cell (NO delegate cell / group text) is
        // the revert point.
        let cell_unix;
        let cell_exec;
        {
            let mut nb = Notebook::open(&main, &notebook_root()).unwrap();
            cell_exec = nb.append_tool("shell", Some("r".into()), "ls", "before-point work");
            cell_unix = nb.cell_by_exec(cell_exec).unwrap().created_unix;
        }
        assert!(cell_unix > 1);

        let mut early_agent = mk_agent(
            &template,
            &early,
            Some(main.as_str()),
            None,
            false,
            AgentStatus::Running,
        );
        early_agent.created_unix = cell_unix - 1;
        reg.agents.insert(early.clone(), early_agent);
        let mut late_agent = mk_agent(
            &template,
            &late,
            Some(main.as_str()),
            None,
            false,
            AgentStatus::Running,
        );
        // Ground 2 compares `created_unix * 1000` against the cell's
        // `created_ms`: the next whole second clears it regardless of the
        // cell's sub-second remainder.
        late_agent.created_unix = cell_unix + 1;
        reg.agents.insert(late.clone(), late_agent);
        let mut gc_agent = mk_agent(
            &template,
            &late_gc,
            Some(late.as_str()),
            None,
            false,
            AgentStatus::Running,
        );
        gc_agent.created_unix = cell_unix + 2;
        reg.agents.insert(late_gc.clone(), gc_agent);

        let rx_late = interrupt_sender_for(&late).subscribe();
        let rx_gc = interrupt_sender_for(&late_gc).subscribe();
        let mut board = MessageBoard::default();
        let summary = revert_from(&mut reg, &mut board, &main, cell_exec).unwrap();
        assert!(summary.contains(&late), "{summary}");
        assert_eq!(
            reg.agents.get(&main).unwrap().status,
            AgentStatus::Completed,
            "revert target itself is never killed (roots rest Completed)"
        );
        assert_eq!(
            reg.agents.get(&early).unwrap().status,
            AgentStatus::Running,
            "descendant created before the revert point survives"
        );
        assert_eq!(
            reg.agents.get(&late).unwrap().status,
            AgentStatus::Killed,
            "descendant created at the revert point dies even without group-parse text"
        );
        assert_eq!(
            reg.agents.get(&late_gc).unwrap().status,
            AgentStatus::Killed
        );
        assert!(
            *rx_late.borrow() && *rx_gc.borrow(),
            "revert kills must signal each descendant's own interrupt channel"
        );
        clear_agent_interrupt(&late);
        clear_agent_interrupt(&late_gc);
    }
    #[test]
    fn recompute_group_state_killed_wins_without_running_peer() {
        test_home();
        let mut reg = t_reg();
        let cwd = PathBuf::from("/tmp");
        let main = reg.create_main_agent(&cwd, "main");
        let (gid, _m, peers) = reg
            .create_job_group(&main, "t", &["a".into(), "b".into()], &[], false, &cwd)
            .unwrap();
        let set = |reg: &mut Registry, id: &str, st: AgentStatus| {
            reg.agents.get_mut(id).unwrap().status = st;
        };
        // Killed + Completed (no Running) -> Killed.
        set(&mut reg, &peers[0], AgentStatus::Killed);
        set(&mut reg, &peers[1], AgentStatus::Completed);
        recompute_group_state(&mut reg, &gid);
        assert_eq!(reg.groups.get(&gid).unwrap().state, JobGroupState::Killed);
        // Killed state is sticky like Archived.
        set(&mut reg, &peers[1], AgentStatus::Running);
        recompute_group_state(&mut reg, &gid);
        assert_eq!(reg.groups.get(&gid).unwrap().state, JobGroupState::Killed);
        // Fresh group: Killed + Running -> Running.
        let (gid2, _m2, peers2) = reg
            .create_job_group(&main, "t2", &["a".into(), "b".into()], &[], false, &cwd)
            .unwrap();
        set(&mut reg, &peers2[0], AgentStatus::Killed);
        recompute_group_state(&mut reg, &gid2);
        assert_eq!(reg.groups.get(&gid2).unwrap().state, JobGroupState::Running);
        // All Killed -> Killed.
        set(&mut reg, &peers2[1], AgentStatus::Killed);
        recompute_group_state(&mut reg, &gid2);
        assert_eq!(reg.groups.get(&gid2).unwrap().state, JobGroupState::Killed);
    }
    #[test]
    fn revert_from_kills_only_listed_groups_and_appends_marker() {
        test_home();
        let suffix = std::process::id();
        let mut reg = t_reg();
        let cwd = PathBuf::from("/tmp");
        let root_id = reg.create_main_agent(&cwd, "root");
        let template = reg.agents.get(&root_id).unwrap().clone();

        let target = format!("revert-target-{suffix}");
        let g9m = format!("g9-monitor-{suffix}");
        let g9p = format!("g9-peer-{suffix}");
        let g7m = format!("g7-monitor-{suffix}");
        let g7p1 = format!("g7-peer1-{suffix}");
        let g7p2 = format!("g7-peer2-{suffix}");
        let g7gc = format!("g7-grandchild-{suffix}");
        let plain = format!("plain-sib-{suffix}");

        let mut tgt = mk_agent(
            &template,
            &target,
            Some(root_id.as_str()),
            Some("group-9"),
            false,
            AgentStatus::Running,
        );
        tgt.title = "revertme".to_string();
        reg.agents.insert(target.clone(), tgt);
        // group-9 was spawned BEFORE the revert point: pin its members'
        // creation stamps to before any notebook cell so the
        // spawned-after-point descendant rule leaves them alive.
        let mut g9m_agent = mk_agent(
            &template,
            &g9m,
            Some(target.as_str()),
            Some("group-9"),
            true,
            AgentStatus::SleepingMonitor,
        );
        g9m_agent.created_unix = 1;
        reg.agents.insert(g9m.clone(), g9m_agent);
        let mut g9p_agent = mk_agent(
            &template,
            &g9p,
            Some(target.as_str()),
            Some("group-9"),
            false,
            AgentStatus::Running,
        );
        g9p_agent.created_unix = 1;
        reg.agents.insert(g9p.clone(), g9p_agent);
        reg.agents.insert(
            g7m.clone(),
            mk_agent(
                &template,
                &g7m,
                Some(target.as_str()),
                Some("group-7"),
                true,
                AgentStatus::SleepingMonitor,
            ),
        );
        reg.agents.insert(
            g7p1.clone(),
            mk_agent(
                &template,
                &g7p1,
                Some(target.as_str()),
                Some("group-7"),
                false,
                AgentStatus::Running,
            ),
        );
        reg.agents.insert(
            g7p2.clone(),
            mk_agent(
                &template,
                &g7p2,
                Some(target.as_str()),
                Some("group-7"),
                false,
                AgentStatus::Completed,
            ),
        );
        reg.agents.insert(
            g7gc.clone(),
            mk_agent(
                &template,
                &g7gc,
                Some(g7p1.as_str()),
                None,
                false,
                AgentStatus::Running,
            ),
        );
        reg.agents.insert(
            plain.clone(),
            mk_agent(
                &template,
                &plain,
                Some(root_id.as_str()),
                None,
                false,
                AgentStatus::Running,
            ),
        );
        let mk_group = |reg: &mut Registry, id: &str, monitor: &str, peers: Vec<String>| {
            reg.groups.insert(
                id.to_string(),
                JobGroup {
                    id: id.to_string(),
                    parent_agent: target.clone(),
                    state: JobGroupState::Running,
                    monitor: Some(monitor.to_string()),
                    peers,
                    task: "t".to_string(),
                    disjoint_paths: Vec::new(),
                    worktree_isolated: false,
                    created_unix: 1,
                },
            );
        };
        mk_group(&mut reg, "group-9", &g9m, vec![g9p.clone()]);
        mk_group(&mut reg, "group-7", &g7m, vec![g7p1.clone(), g7p2.clone()]);

        // Notebook: delegate(group-9) is BEFORE the revert point and lives;
        // delegate(group-7) at exec 3 is superseded.
        let nb_root = notebook_root();
        let raw_before;
        {
            let mut nb = Notebook::open(&target, &nb_root).unwrap();
            nb.append_tool(
                "delegate",
                Some("r".into()),
                "delegate: keep",
                "job group group-9 RUNNING",
            );
            nb.append_tool("shell", Some("r".into()), "ls", "before");
            let d = nb.append_tool(
                "delegate",
                Some("r".into()),
                "delegate: drop",
                "job group group-7 RUNNING\nmonitor: x\npeers: y",
            );
            assert_eq!(d, 3);
            raw_before = nb.read_all_raw().unwrap();
            assert_eq!(raw_before.len(), 3);
        }

        let mut board = MessageBoard::default();
        let summary = revert_from(&mut reg, &mut board, &target, 3).unwrap();
        assert!(summary.contains("from exec 3"), "{summary}");
        assert!(summary.contains("group-7"), "{summary}");
        assert!(!summary.contains("group-9"), "{summary}");

        let status = |id: &str| reg.agents.get(id).unwrap().status;
        assert_eq!(status(&target), AgentStatus::Running);
        assert_eq!(status(&g7m), AgentStatus::Killed);
        assert_eq!(status(&g7p1), AgentStatus::Killed);
        assert_eq!(status(&g7p2), AgentStatus::Completed);
        assert_eq!(status(&g7gc), AgentStatus::Killed);
        assert_eq!(status(&g9m), AgentStatus::SleepingMonitor);
        assert_eq!(status(&g9p), AgentStatus::Running);
        assert_eq!(status(&plain), AgentStatus::Running);
        assert_eq!(
            reg.groups.get("group-7").unwrap().state,
            JobGroupState::Killed
        );
        assert_eq!(
            reg.groups.get("group-9").unwrap().state,
            JobGroupState::Running
        );

        // Marker cell appended; superseded delegate cell content preserved.
        let nb2 = Notebook::open(&target, &nb_root).unwrap();
        assert_eq!(nb2.cells.len(), 4);
        let marker = nb2.cells.last().unwrap();
        assert_eq!(marker.tool, "revert_marker");
        assert_eq!(marker.exec_id, 4);
        assert!(
            marker.output_preview.contains("from_exec=3"),
            "{}",
            marker.output_preview
        );
        assert_eq!(
            nb2.cell_by_exec(3).unwrap().output_preview,
            "job group group-7 RUNNING\nmonitor: x\npeers: y"
        );
        // Raw log is append-only: original entries are an unchanged prefix,
        // plus exactly the marker's own append_note entry.
        let raw_after = nb2.read_all_raw().unwrap();
        assert_eq!(raw_after.len(), raw_before.len() + 1);
        let raw_tuples = |entries: &[crate::notebook::RawEntry]| {
            entries
                .iter()
                .map(|e| (e.exec_id, e.raw_unstripped_output.clone()))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            raw_tuples(&raw_after[..raw_before.len()]),
            raw_tuples(&raw_before)
        );
        // Derived view treats the superseded cell as dead, the kept one alive.
        let view = nb2.compacted_view();
        assert!(
            view.contains("[superseded by revert exec 4]"),
            "view: {view}"
        );
        assert!(view.contains("job group group-9 RUNNING"), "view: {view}");
        assert!(!view.contains("job group group-7 RUNNING"), "view: {view}");

        // Parent + group monitor notified from the target.
        assert_eq!(board.messages.len(), 2, "{:?}", board.messages);
        let mut tos: Vec<&str> = board.messages.iter().map(|m| m.to.as_str()).collect();
        tos.sort();
        let mut expected = vec![root_id.as_str(), g9m.as_str()];
        expected.sort();
        assert_eq!(tos, expected);
        for m in &board.messages {
            assert_eq!(m.from, target);
            assert!(
                m.body.starts_with("[user] reverted L") && m.body.contains("from exec 3"),
                "{}",
                m.body
            );
            assert!(m.body.contains("group-7"), "{}", m.body);
            assert!(m.body.contains("superseded execs [3]"), "{}", m.body);
        }
        // Unknown target errors without touching the board.
        assert!(revert_from(&mut reg, &mut board, "nope-x", 1).is_err());
        assert_eq!(board.messages.len(), 2);
    }
    #[test]
    fn runner_interrupt_and_pause_signal_main_path() {
        test_home();
        let suffix = format!("{}-{}", std::process::id(), now_unix());
        let id = format!("pause-main-{suffix}");
        let mut reg = t_reg();
        let cwd = PathBuf::from("/tmp");
        let main = reg.create_main_agent(&cwd, "main");
        let template = reg.agents.get(&main).unwrap().clone();
        let mut a = template;
        a.id = id.clone();
        a.parent = None;
        a.job_group = None;
        a.is_monitor = false;
        a.status = AgentStatus::Running;
        reg.agents.insert(id.clone(), a);
        // Main-path helper subscribes to the agent's own registry channel.
        let rx = runner_interrupt(&id);
        assert!(!*rx.borrow());
        assert!(
            signal_agent_interrupt(&id),
            "registered by runner_interrupt"
        );
        assert!(*rx.borrow());
        clear_agent_interrupt(&id);
        assert!(!*rx.borrow());
        // pause_agent also latches the channel (mid-provider-call abort).
        reg.pause_agent(&id).unwrap();
        assert_eq!(reg.agents.get(&id).unwrap().status, AgentStatus::Paused);
        assert!(*rx.borrow(), "pause_agent must signal own interrupt");
        clear_agent_interrupt(&id);
        // Terminal guards: pause/stop/archive never overwrite Completed.
        // Make it a non-root subagent first: root Completed is the idle
        // resting state and may re-enter Running via mark_running.
        reg.agents.get_mut(&id).unwrap().parent = Some(main.clone());
        reg.agents.get_mut(&id).unwrap().status = AgentStatus::Completed;
        for msg in [
            reg.pause_agent(&id).unwrap(),
            reg.stop_agent(&id).unwrap(),
            reg.archive_agent(&id).unwrap(),
        ] {
            assert!(msg.contains("already terminal"), "{msg}");
            assert!(msg.contains("COMPLETED"), "{msg}");
        }
        assert_eq!(reg.agents.get(&id).unwrap().status, AgentStatus::Completed);
        // mark_running: Completed/Killed stay; Paused -> Running.
        assert!(!mark_running(&mut reg, &id));
        assert_eq!(reg.agents.get(&id).unwrap().status, AgentStatus::Completed);
        reg.agents.get_mut(&id).unwrap().status = AgentStatus::Killed;
        assert!(!reg.mark_running(&id));
        assert_eq!(reg.agents.get(&id).unwrap().status, AgentStatus::Killed);
        let stop_msg = reg.stop_agent(&id).unwrap();
        assert!(stop_msg.contains("already terminal"), "{stop_msg}");
        reg.agents.get_mut(&id).unwrap().status = AgentStatus::Paused;
        assert!(mark_running(&mut reg, &id));
        assert_eq!(reg.agents.get(&id).unwrap().status, AgentStatus::Running);
        clear_agent_interrupt(&id);
    }
    #[test]
    fn wake_seed_history_empty_log_is_fresh_system() {
        test_home();
        let suffix = format!("{}-{}", std::process::id(), now_unix());
        let fresh = format!("wake-seed-fresh-{suffix}");
        let msgs = wake_seed_history(&fresh, "SYS-PROMPT");
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[0].content, "SYS-PROMPT");
        // Non-empty log without a system event: system is prepended.
        let seeded = format!("wake-seed-log-{suffix}");
        {
            let mut log = crate::session::SessionLog::open(&seeded, &notebook_root()).unwrap();
            log.append(crate::session::SessionEvent::UserMessage {
                text: "earlier ask".to_string(),
            });
            log.append(crate::session::SessionEvent::AssistantMessage {
                text: "earlier answer".to_string(),
                tool_calls: vec![],
                stream: None,
            });
        }
        let msgs = wake_seed_history(&seeded, "SYS-PROMPT");
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[0].content, "SYS-PROMPT");
        assert!(msgs.iter().any(|m| m.content == "earlier ask"));
        assert!(msgs.iter().any(|m| m.content == "earlier answer"));
    }
    #[test]
    fn revert_scoped_to_this_reverts_kills_not_global_killed() {
        test_home();
        let suffix = format!("{}-{}", std::process::id(), now_unix());
        let mut reg = t_reg();
        let cwd = PathBuf::from("/tmp");
        let root_id = reg.create_main_agent(&cwd, "root");
        let template = reg.agents.get(&root_id).unwrap().clone();
        let target = format!("rev-scope-target-{suffix}");
        let unrelated_dead = format!("rev-scope-dead-{suffix}");
        let unrelated_child = format!("rev-scope-child-{suffix}");
        reg.agents.insert(
            target.clone(),
            mk_agent(
                &template,
                &target,
                Some(root_id.as_str()),
                None,
                false,
                AgentStatus::Running,
            ),
        );
        // Previously killed, unrelated to this revert; its child predates
        // any cell (created_unix = 1) so neither kill ground applies
        // under scoped semantics. The OLD global-killed-set code killed
        // the child via ground 1.
        reg.agents.insert(
            unrelated_dead.clone(),
            mk_agent(
                &template,
                &unrelated_dead,
                Some(root_id.as_str()),
                None,
                false,
                AgentStatus::Killed,
            ),
        );
        let mut child = mk_agent(
            &template,
            &unrelated_child,
            Some(unrelated_dead.as_str()),
            None,
            false,
            AgentStatus::Running,
        );
        child.created_unix = 1;
        reg.agents.insert(unrelated_child.clone(), child);
        let cell_exec;
        {
            let mut nb = Notebook::open(&target, &notebook_root()).unwrap();
            cell_exec = nb.append_tool("shell", Some("r".into()), "ls", "before");
        }
        let mut board = MessageBoard::default();
        let summary = revert_from(&mut reg, &mut board, &target, cell_exec).unwrap();
        assert_eq!(
            reg.agents.get(&unrelated_child).unwrap().status,
            AgentStatus::Running,
            "descendant of a previously-killed unrelated agent survives"
        );
        assert_eq!(
            reg.agents.get(&unrelated_dead).unwrap().status,
            AgentStatus::Killed
        );
        assert!(
            !summary.contains(&unrelated_child),
            "summary must not count the unrelated child: {summary}"
        );
        assert_eq!(
            reg.agents.get(&target).unwrap().status,
            AgentStatus::Running
        );
    }
}
