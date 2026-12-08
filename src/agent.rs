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
use crate::config::{now_unix, Config, ProviderConfig};
use crate::notebook::Notebook;
use crate::provider::{complete, ChatMessage};
use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::{mpsc, watch, Mutex};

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
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum JobGroupState {
    Running,
    Stopped,
    Completed,
    Archived,
}
impl JobGroupState {
    pub fn label(&self) -> &'static str {
        match self {
            JobGroupState::Running => "RUNNING",
            JobGroupState::Stopped => "STOPPED",
            JobGroupState::Completed => "COMPLETED",
            JobGroupState::Archived => "ARCHIVED",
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
                status: AgentStatus::Running,
                cwd: cwd.display().to_string(),
                worktree: None,
                notebook_dir: nb_dir.display().to_string(),
                is_monitor: false,
                paused_mid_run: false,
                created_unix: now_unix(),
                last_activity_unix: now_unix(),
                wake_note: None,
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

        let monitor_id = if peer_tasks.len() >= 2 {
            let mid = self.next_id("agent");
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
                notebook_dir: notebook_root().join(&mid).display().to_string(),
                is_monitor: true,
                paused_mid_run: false,
                created_unix: now_unix(),
                last_activity_unix: now_unix(),
                wake_note: None,
            });
            Some(mid)
        } else {
            None
        };

        let mut peers = Vec::new();
        for (i, pt) in peer_tasks.iter().enumerate() {
            let pid = self.next_id("agent");
            let worktree = if worktree_isolated && peer_tasks.len() > 1 {
                ensure_worktree(cwd, &pid).ok()
            } else {
                None
            };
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
                    notebook_dir: notebook_root().join(&pid).display().to_string(),
                    is_monitor: false,
                    paused_mid_run: false,
                    created_unix: now_unix(),
                    last_activity_unix: now_unix(),
                    wake_note: None,
                },
            );
            peers.push(pid);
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
                worktree_isolated,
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
        a.status = AgentStatus::Paused;
        a.paused_mid_run = true;
        a.last_activity_unix = now_unix();
        self.save()?;
        Ok(format!(
            "agent {id} PAUSED (mid-run state preserved; Wake resumes in place)"
        ))
    }
    pub fn stop_agent(&mut self, id: &str) -> Result<String> {
        let a = self
            .agents
            .get_mut(id)
            .ok_or_else(|| anyhow!("no agent {id}"))?;
        a.status = AgentStatus::Stopped;
        a.paused_mid_run = false;
        self.save()?;
        Ok(format!("agent {id} STOPPED"))
    }
    pub fn archive_agent(&mut self, id: &str) -> Result<String> {
        let a = self
            .agents
            .get_mut(id)
            .ok_or_else(|| anyhow!("no agent {id}"))?;
        a.status = AgentStatus::Archived;
        self.save()?;
        Ok(format!("agent {id} ARCHIVED (notebook preserved on disk)"))
    }
    pub fn complete_agent(&mut self, id: &str) -> Result<String> {
        let a = self
            .agents
            .get_mut(id)
            .ok_or_else(|| anyhow!("no agent {id}"))?;
        a.status = AgentStatus::Completed;
        a.paused_mid_run = false;
        self.save()?;
        Ok(format!("agent {id} COMPLETED"))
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
            let parent_completed = match &a.parent {
                Some(pid) => self
                    .agents
                    .get(pid)
                    .map(|p| {
                        matches!(
                            p.status,
                            AgentStatus::Completed | AgentStatus::Stopped | AgentStatus::Archived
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
        let label = {
            let g = self
                .groups
                .get_mut(gid)
                .ok_or_else(|| anyhow!("no group {gid}"))?;
            g.state = state;
            format!("{:?}", g.state)
        };
        self.save()?;
        Ok(format!("group {gid} -> {label}"))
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

pub fn ensure_worktree(repo: &Path, agent_id: &str) -> Result<String> {
    let wt_root = crate::config::state_dir().join("worktrees");
    std::fs::create_dir_all(&wt_root)?;
    let dest = wt_root.join(agent_id);
    if dest.exists() {
        return Ok(dest.display().to_string());
    }
    let out = std::process::Command::new("git")
        .args(["worktree", "add", &dest.display().to_string(), "HEAD"])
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
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MessageBoard {
    #[serde(default)]
    pub messages: Vec<BoardMessage>,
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
        }
        let tmp = p.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4().simple()));
        std::fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        std::fs::rename(&tmp, &p)?;
        Ok(())
    }

    /// Allowed: parent<->child, peers in same job group, anyone->own group monitor.
    pub fn can_message(&self, from: &str, to: &str, reg: &Registry) -> bool {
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
        let effective_to;
        let mut routed_via: Option<String> = None;
        if self.can_message(from, to, reg) {
            effective_to = to.to_string();
        } else {
            let via = reg.monitor_of(from)
                .or_else(|| reg.agents.get(from).and_then(|a| a.parent.clone()))
                .ok_or_else(|| anyhow!("no route from {from} to {to}: not parent/child or same-group peer, and no monitor/parent to route via"))?;
            routed_via = Some(via.clone());
            effective_to = via;
        }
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
        };
        let label = match &msg.routed_via {
            Some(via) => format!(
                "queued for {via} (routed via monitor/parent; original target {})",
                to
            ),
            None => format!("queued for {}", effective_to),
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
    pub fn deliver_pending(&mut self, agent_id: &str) -> String {
        let mut lines = Vec::new();
        for m in self
            .messages
            .iter_mut()
            .filter(|m| m.to == agent_id && !m.delivered)
        {
            m.delivered = true;
            let via = match &m.routed_via {
                Some(v) => format!(" (via {v})"),
                None => String::new(),
            };
            lines.push(format!(
                "[board from {} to {}] {}{}",
                m.from, m.to, via, m.body
            ));
        }
        if !lines.is_empty() {
            let _ = self.save();
        }
        lines.join("\n")
    }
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

impl Runner {
    pub fn estimate_usage(&self, history: &[ChatMessage]) -> usize {
        history.iter().map(|m| m.estimate_tokens() + 4).sum()
    }

    pub async fn run_turn(
        &self,
        history: &mut Vec<ChatMessage>,
        user_input: &str,
        tx: Option<mpsc::Sender<String>>,
    ) -> Result<RunOutcome> {
        history.push(ChatMessage::user(user_input));
        // notebook note for the turn itself (causal trace)
        {
            let mut nb = self.notebook.lock().await;
            nb.append_note("user_input", None, "turn input", user_input);
        }
        let cfg = self.config.clone();
        let mut compacted_any = false;
        let mut last_provider_usage: usize = 0;

        for _step in 0..self.max_steps {
            if *self.interrupt.borrow() {
                return Err(anyhow!("interrupted by user"));
            }
            // Lifecycle control: Pause/Stop/Archive from the graph (or a tool)
            // actually stops this runner at the next step boundary.
            {
                let reg = self.registry.lock().await;
                if let Some(a) = reg.agents.get(&self.agent_id) {
                    match a.status {
                        AgentStatus::Paused => {
                            return Err(anyhow!("agent {} is PAUSED", self.agent_id))
                        }
                        AgentStatus::Stopped => {
                            return Err(anyhow!("agent {} is STOPPED", self.agent_id))
                        }
                        AgentStatus::Archived => {
                            return Err(anyhow!("agent {} is ARCHIVED", self.agent_id))
                        }
                        _ => {}
                    }
                }
            }
            // Soft-watermark compaction check (provider-reported usage wins).
            let usage = self.estimate_usage(history).max(last_provider_usage);
            let limit = cfg.context_limit_tokens.max(1000);
            if usage as f64 > limit as f64 * cfg.watermark {
                let (handoff, mut new_hist) = self.compact(history).await?;
                compacted_any = true;
                let action = new_hist.pop().unwrap_or_else(|| ChatMessage::assistant(""));
                *history = new_hist;
                history.push(action);
                last_provider_usage = 0; // fresh boot context: re-estimate from boot msgs
                let _ = handoff;
            }

            let tools = crate::tools::tool_definitions();
            let reply = tokio::select! {
                _ = wait_interrupt(self.interrupt.clone()) => {
                    return Err(anyhow!("interrupted by user"));
                }
                r = complete(&self.provider, history, &tools, tx.clone()) => {
                    r.context("provider call")?
                }
            };

            if let Some(u) = reply.usage_tokens {
                last_provider_usage = u;
            }
            let mut assistant_msg = ChatMessage::assistant(&reply.text);
            assistant_msg.tool_calls = reply.tool_calls.clone();
            history.push(assistant_msg);

            if reply.tool_calls.is_empty() {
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
                    return Err(anyhow!("interrupted by user"));
                }
                // Pause/Stop take effect between tools in the same batch too.
                {
                    let reg = self.registry.lock().await;
                    if let Some(a) = reg.agents.get(&self.agent_id) {
                        if matches!(
                            a.status,
                            AgentStatus::Paused | AgentStatus::Stopped | AgentStatus::Archived
                        ) {
                            return Err(anyhow!("agent {} is {:?}", self.agent_id, a.status));
                        }
                    }
                }
                let outcome = crate::tools::dispatch(self, call).await;
                let mut tool_text = outcome.text.clone();
                // Run-then-deliver: queued board messages ride the next tool result.
                let delivered = {
                    let mut board = self.board.lock().await;
                    board.deliver_pending(&self.agent_id)
                };
                if !delivered.is_empty() {
                    tool_text.push_str(&format!("\n\n{delivered}"));
                }
                if outcome.compaction_requested {
                    batch_compacted = true;
                    let (handoff, mut new_hist) = self.compact(history).await?;
                    compacted_any = true;
                    let action = new_hist.pop().unwrap_or_else(|| ChatMessage::assistant(""));
                    *history = new_hist;
                    history.push(action);
                    last_provider_usage = 0;
                    tool_text.push_str(&format!("\n\n[compaction complete]\n{}", handoff.render()));
                }
                // After compaction, history is the boot sequence: pushing this
                // tool_result would orphan it (no matching tool_use for strict
                // providers). Output is preserved in notebook/raw log.
                if !batch_compacted {
                    history.push(ChatMessage::tool_result(&call.id, &tool_text));
                }
                if batch_compacted {
                    break;
                }
                // Touch activity for watchdog, then run the stall watchdog.
                // Lock order is ALWAYS registry -> board (audit deadlock fix).
                // Only SleepingMonitor transitions fire (natural dedup), and the
                // woken monitor gets a real runner via wake_monitor_runner.
                let mut wakes: Vec<(String, String)> = Vec::new();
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
                                wakes.push((sid.clone(), mid));
                            }
                        }
                    }
                    if !wakes.is_empty() {
                        let mut board = self.board.lock().await;
                        for (sid, mid) in &wakes {
                            let note = format!("WATCHDOG: agent {sid} has stalled; lead woken to check boundaries/conflicts.");
                            let _ = board.send(sid, mid, &note, &reg);
                        }
                    }
                }
                for (sid, mid) in &wakes {
                    let _ = wake_monitor_runner(
                        self.registry.clone(),
                        self.board.clone(),
                        self.provider.clone(),
                        self.config.clone(),
                        self.interrupt.clone(),
                        self.system_prompt.clone(),
                        mid,
                        &format!(
                            "stall watchdog: peer {sid} idle beyond {}s",
                            cfg.stall_watchdog_secs
                        ),
                    )
                    .await;
                }
            }
            let _ = usage;
        }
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

async fn wait_interrupt(mut rx: watch::Receiver<bool>) {
    loop {
        if *rx.borrow() {
            return;
        }
        if rx.changed().await.is_err() {
            return;
        }
    }
}

/// Wake a sleeping/paused Monitor/Lead with a REAL runner (audit fix:
/// previously escalate/watchdog only flipped status + queued a message
/// nobody consumed). Returns true if a runner was spawned. No-op if the
/// monitor is already running (double-spawn guard).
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
    let pending_text = {
        let board = board.lock().await;
        board
            .pending_for(monitor_id)
            .iter()
            .map(|m| format!("[board from {}] {}", m.from, m.body))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let prompt = format!(
        "{task}\n\nYou are the Monitor/Lead. Wake reason: {reason}\n{pending_section}Board messages addressed to you are delivered with your tool results — actively check the board, inspect peer notebooks (read_slice/search_notebook via raw_log tools won't reach peers; use board_send to peers/parent instead), resolve conflicts or boundary questions, then finish your turn. You will sleep again afterwards.",
        pending_section = if pending_text.is_empty() { String::new() } else { format!("Pending board messages:\n{pending_text}\n") }
    );
    let spawned = spawn_subagent(
        monitor_id,
        &prompt,
        cwd,
        provider,
        config,
        registry.clone(),
        board.clone(),
        interrupt,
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
            eprintln!("[monitor {monitor_id}] spawn failed, back to sleep: {e:#}");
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
    let nb = Notebook::open(&agent_id, &notebook_root())?;
    let runner = Arc::new(Runner {
        agent_id: agent_id.clone(),
        provider,
        cwd,
        notebook: Arc::new(Mutex::new(nb)),
        board: board.clone(),
        registry: registry.clone(),
        config,
        interrupt,
        system_prompt,
        max_steps: 30,
    });
    let pid = agent_id.clone();
    let task_owned = task.to_string();
    tokio::spawn(async move {
        let task = task_owned.as_str();
        let mut history = vec![
            ChatMessage::system(&runner.system_prompt),
            ChatMessage::user(task),
        ];
        // remove the boot user (run_turn adds its own) — keep system only then run task
        history.pop();
        match runner.run_turn(&mut history, task, None).await {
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
                    let mut reg = registry.lock().await;
                    let still_running = reg
                        .agents
                        .get(&pid)
                        .map(|a| a.status == AgentStatus::Running)
                        .unwrap_or(false);
                    if still_running {
                        let _ = reg.complete_agent(&pid);
                    }
                    // Group completion: all peers done -> group COMPLETED + wake monitor runner.
                    let gid = reg.agents.get(&pid).and_then(|a| a.job_group.clone());
                    let mut monitor_to_wake: Option<String> = None;
                    if let Some(gid) = gid {
                        let all_done = reg
                            .groups
                            .get(&gid)
                            .map(|g| {
                                g.peers.iter().all(|p| {
                                    reg.agents
                                        .get(p)
                                        .map(|a| a.status == AgentStatus::Completed)
                                        .unwrap_or(true)
                                })
                            })
                            .unwrap_or(false);
                        if all_done {
                            monitor_to_wake = reg.groups.get(&gid).and_then(|g| g.monitor.clone());
                            if let Some(g) = reg.groups.get_mut(&gid) {
                                g.state = JobGroupState::Completed;
                            }
                            let _ = reg.save();
                            if let Some(mid) = &monitor_to_wake {
                                let mut board = board.lock().await;
                                let _ = board.send(&pid, mid, &format!("group {gid} COMPLETED — all peers finished; monitor may wrap up."), &reg);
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
                if let Some(a) = reg.agents.get_mut(&pid) {
                    // Preserve PAUSED/ARCHIVED control states, not failures.
                    if !matches!(a.status, AgentStatus::Paused | AgentStatus::Archived) {
                        a.status = AgentStatus::Stopped;
                    }
                }
                // If every peer is terminal and at least one failed -> group STOPPED.
                let gid = reg.agents.get(&pid).and_then(|a| a.job_group.clone());
                if let Some(gid) = gid {
                    let (all_terminal, any_stopped) = reg
                        .groups
                        .get(&gid)
                        .map(|g| {
                            let mut term = true;
                            let mut stopped = false;
                            for p in &g.peers {
                                match reg.agents.get(p).map(|a| a.status) {
                                    Some(AgentStatus::Completed) => {}
                                    Some(AgentStatus::Archived) => {}
                                    Some(AgentStatus::Stopped) => stopped = true,
                                    _ => term = false,
                                }
                            }
                            (term, stopped)
                        })
                        .unwrap_or((false, false));
                    if all_terminal && any_stopped {
                        if let Some(g) = reg.groups.get_mut(&gid) {
                            g.state = JobGroupState::Stopped;
                        }
                    }
                }
                let _ = reg.save();
                eprintln!("[subagent {pid}] stopped: {e:#}");
            }
        }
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
        // parent <-> child allowed
        assert!(board.can_message(&main, &peers[0], &reg));
        assert!(board.can_message(&peers[0], &main, &reg));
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
        assert!(msg.contains(&monitor));
        let last = board.messages.last().unwrap();
        assert_eq!(last.to, monitor);
        assert_eq!(last.routed_via.as_deref(), Some(monitor.as_str()));
        // run-then-deliver drains once
        let delivered = board.deliver_pending(&monitor);
        assert!(delivered.contains("cross group hello"));
        assert!(board.deliver_pending(&monitor).is_empty());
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
}
