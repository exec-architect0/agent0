//! Interactive TUI (ratatui + crossterm, mouse capture):
//! - Multi-chat sidebar (collapsible) + tab bar: +New Chat, pinning,
//!   running spinner, unread dot.
//! - /compact (+ Alt+C) manual compaction; soft-watermark auto-compaction in runner.
//! - Dead-simple Provider Setup Modal: pick preset, paste key, (optional
//!   base URL/model override), auto-discover models, pick, done. No file editing.
//! - Agent Graph (`G`): full-screen topology, mouse drag pan + HJKL/arrows,
//!   click node -> live inspector (status/task/streaming notebook tail)
//!   with Pause/Stop/Wake/Archive buttons + keybinds.

use crate::agent::{notebook_root, JobGroupState, Registry, Runner};
use crate::config::{discover_models, presets, Config, Preset};
use crate::notebook::Notebook;
use crate::provider::ChatMessage;
use anyhow::Result;
use crossterm::event::{
    self, Event, KeyCode, KeyEventKind, KeyModifiers, MouseButton, MouseEventKind,
};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Paragraph};
use ratatui::{Frame, Terminal};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Stdout;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, watch, Mutex};

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DisplayMsg {
    pub role: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatSession {
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub unread: bool,
    #[serde(default)]
    pub running: bool,
    #[serde(default)]
    pub messages: Vec<DisplayMsg>,
    #[serde(default)]
    pub history: Vec<ChatMessage>,
    pub agent_id: String,
    #[serde(default)]
    pub provider_id: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub streaming: String,
    #[serde(default)]
    pub last_usage: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct PersistedChats {
    #[serde(default)]
    chats: Vec<ChatSession>,
    #[serde(default)]
    active_id: String,
    #[serde(default)]
    sidebar_collapsed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum View {
    Chat,
    Graph,
    Help,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum ModalStage {
    Presets,
    Fields,
    Models,
    Working,
}

#[derive(Clone)]
struct ProviderModal {
    preset_idx: usize,
    field: usize, // 0 api_key, 1 base_url, 2 model
    api_key: String,
    base_url: String,
    model: String,
    stage: ModalStage,
    discovered: Vec<String>,
    discovered_idx: usize,
    msg: String,
    discover_failed: bool,
    seq: u64,
}

impl ProviderModal {
    fn new() -> Self {
        Self {
            preset_idx: 0,
            field: 0,
            api_key: String::new(),
            base_url: String::new(),
            model: String::new(),
            stage: ModalStage::Presets,
            discovered: vec![],
            discovered_idx: 0,
            msg: String::new(),
            discover_failed: false,
            seq: 0,
        }
    }
    fn preset(&self) -> Preset {
        let ps = presets();
        ps[self.preset_idx.min(ps.len() - 1)].clone()
    }
}

enum AppEvent {
    Delta {
        chat_id: String,
        text: String,
    },
    TurnDone {
        chat_id: String,
        text: String,
        history: Vec<ChatMessage>,
        usage: usize,
        compacted: bool,
    },
    TurnError {
        chat_id: String,
        error: String,
    },
    CompactDone {
        chat_id: String,
        text: String,
        history: Vec<ChatMessage>,
    },
    Discovered {
        models: Result<Vec<String>>,
        modal_snapshot: ProviderModal,
    },
    Msg(String),
    AgentDelta {
        agent_id: String,
        text: String,
    },
    OAuthKey(String),
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum GraphAction {
    Pause,
    Stop,
    Wake,
    Archive,
    GroupStop,
    GroupArchive,
    GroupRun,
}

pub struct App {
    config: Config,
    chats: Vec<ChatSession>,
    active_id: String,
    input: String,
    cursor: usize, // char index
    input_history: Vec<String>,
    view: View,
    sidebar_collapsed: bool,
    scroll: u16,
    tick: u64,
    status: String,
    provider_open: bool,
    modal: ProviderModal,
    // graph
    graph_offset: (i32, i32),
    graph_selected: Option<String>,
    graph_last_mouse: Option<(u16, u16)>,
    // shared runtime state
    registry: Arc<Mutex<Registry>>,
    board: Arc<Mutex<crate::agent::MessageBoard>>,
    chat_interrupts: HashMap<String, watch::Sender<bool>>,
    watchdog_tx: watch::Sender<bool>,
    tx: mpsc::UnboundedSender<AppEvent>,
    rx: mpsc::UnboundedReceiver<AppEvent>,
    runtime_handle: tokio::runtime::Handle,
    // click targets recorded during draw
    tab_rects: Vec<(Rect, String)>,
    sidebar_rects: Vec<(Rect, String)>,
    new_chat_rect: Option<Rect>,
    collapse_rect: Option<Rect>,
    node_rects: Vec<(Rect, String)>,
    button_rects: Vec<(Rect, GraphAction)>,
    modal_preset_rects: Vec<(usize, Rect)>,
    modal_button_rects: Vec<(Rect, String)>,
    should_quit: bool,
    cwd: std::path::PathBuf,
    reg_cache: Option<(Registry, u64)>,
    tab_offset: usize,
    sidebar_offset: usize,
    pin_rects: Vec<(Rect, String)>,
    tab_scroll_rects: Vec<(Rect, i32)>,
    inspector_cache: Option<(String, u64, String)>,
    live_buffers: HashMap<String, String>,
    inspector_scroll: u16,
    inspector_rect: Option<Rect>,
    status_set_tick: u64,
    history_idx: Option<usize>,
    history_draft: String,
    modal_configured_rects: Vec<(String, Rect)>,
    modal_field_rects: Vec<(usize, Rect)>,
    modal_model_rects: Vec<(usize, Rect)>,
    last_model_click: Option<(usize, std::time::Instant)>,
}

fn chats_path() -> std::path::PathBuf {
    crate::config::state_dir().join("chats.json")
}

impl App {
    pub fn new(handle: tokio::runtime::Handle, cwd: std::path::PathBuf) -> Result<Self> {
        let mut config = Config::load();
        config.env_seeded();
        let _ = config.save();
        let (tx, rx) = mpsc::unbounded_channel();
        let (watchdog_tx, _watchdog_rx) = watch::channel(false);
        let registry = Arc::new(Mutex::new(Registry::load()?));
        let board = Arc::new(Mutex::new(crate::agent::MessageBoard::load()));

        let persisted: PersistedChats = {
            let p = chats_path();
            if p.exists() {
                serde_json::from_str(&std::fs::read_to_string(&p).unwrap_or_default())
                    .unwrap_or_default()
            } else {
                PersistedChats::default()
            }
        };
        let mut app = Self {
            config,
            chats: persisted.chats,
            active_id: persisted.active_id,
            input: String::new(),
            cursor: 0,
            input_history: Vec::new(),
            view: View::Chat,
            sidebar_collapsed: persisted.sidebar_collapsed,
            scroll: 0,
            tick: 0,
            status: String::new(),
            provider_open: false,
            modal: ProviderModal::new(),
            graph_offset: (0, 0),
            graph_selected: None,
            graph_last_mouse: None,
            registry,
            board,
            chat_interrupts: HashMap::new(),
            watchdog_tx,
            tx,
            rx,
            runtime_handle: handle,
            tab_rects: vec![],
            sidebar_rects: vec![],
            new_chat_rect: None,
            collapse_rect: None,
            node_rects: vec![],
            button_rects: vec![],
            modal_preset_rects: vec![],
            modal_button_rects: vec![],
            should_quit: false,
            cwd,
            reg_cache: None,
            tab_offset: 0,
            sidebar_offset: 0,
            pin_rects: vec![],
            tab_scroll_rects: vec![],
            inspector_cache: None,
            live_buffers: HashMap::new(),
            inspector_scroll: 0,
            inspector_rect: None,
            status_set_tick: 0,
            history_idx: None,
            history_draft: String::new(),
            modal_configured_rects: vec![],
            modal_field_rects: vec![],
            modal_model_rects: vec![],
            last_model_click: None,
        };
        // Restart recovery: restored chats are never "running" from a prior session.
        for c in &mut app.chats {
            c.running = false;
            c.streaming.clear();
        }
        if app.chats.is_empty() {
            app.new_chat_inner("Main chat");
        }
        if app.chats.iter().all(|c| c.id != app.active_id) {
            app.active_id = app.chats[0].id.clone();
        }
        if !app.config.has_usable_provider() {
            app.provider_open = true;
            app.modal.msg = "No provider configured yet — paste an API key to get started. Nothing to edit by hand.".into();
        }
        if let Some(prov) = app.config.active() {
            let registry = app.registry.clone();
            let board = app.board.clone();
            let config = app.config.clone();
            let interrupt = app.watchdog_tx.subscribe();
            let sched_interrupt = app.watchdog_tx.subscribe();
            let prompt = app.system_prompt();
            app.runtime_handle.spawn(async move {
                let _ =
                    crate::agent::watchdog_loop(registry, board, prov, config, interrupt, prompt)
                        .await;
            });
            if let Some(prov2) = app.config.active() {
                let registry2 = app.registry.clone();
                let board2 = app.board.clone();
                let config2 = app.config.clone();
                let prompt2 = app.system_prompt();
                app.runtime_handle.spawn(async move {
                    let _ = crate::schedule::schedule_loop(
                        registry2,
                        board2,
                        prov2,
                        config2,
                        sched_interrupt,
                        prompt2,
                    )
                    .await;
                });
            }
        }
        Ok(app)
    }

    fn active_idx(&self) -> usize {
        self.chats
            .iter()
            .position(|c| c.id == self.active_id)
            .unwrap_or(0)
    }
    fn active(&self) -> &ChatSession {
        &self.chats[self.active_idx()]
    }
    fn active_mut(&mut self) -> &mut ChatSession {
        let i = self.active_idx();
        &mut self.chats[i]
    }

    fn set_status(&mut self, msg: impl Into<String>) {
        self.status = msg.into();
        self.status_set_tick = self.tick;
    }

    fn interrupt_for(&mut self, chat_id: &str) -> watch::Receiver<bool> {
        self.chat_interrupts
            .entry(chat_id.to_string())
            .or_insert_with(|| watch::channel(false).0)
            .subscribe()
    }

    fn signal_interrupt(&mut self, chat_id: &str, value: bool) {
        let tx = self
            .chat_interrupts
            .entry(chat_id.to_string())
            .or_insert_with(|| watch::channel(false).0);
        let _ = tx.send(value);
    }

    fn activate_chat(&mut self, chat_id: &str) {
        self.active_id = chat_id.to_string();
        if let Some(c) = self.chats.iter_mut().find(|c| c.id == chat_id) {
            c.unread = false;
        }
        self.save_chats();
    }

    fn toggle_pin(&mut self, chat_id: &str) {
        if let Some(c) = self.chats.iter_mut().find(|c| c.id == chat_id) {
            c.pinned = !c.pinned;
            let v = c.pinned;
            self.set_status(format!("chat {}pinned", if v { "" } else { "un" }));
        }
        self.save_chats();
    }

    fn is_viewed(&self, chat_id: &str) -> bool {
        self.view == View::Chat && chat_id == self.active_id
    }

    fn consume_input(&mut self) {
        self.input.clear();
        self.cursor = 0;
        self.scroll = 0;
        self.history_idx = None;
        self.history_draft.clear();
    }

    fn save_chats(&self) {
        let p = chats_path();
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let body = PersistedChats {
            chats: self.chats.clone(),
            active_id: self.active_id.clone(),
            sidebar_collapsed: self.sidebar_collapsed,
        };
        if let Ok(s) = serde_json::to_string_pretty(&body) {
            // Atomic tmp+rename: a crash mid-write must not corrupt all chats.
            let tmp = p.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4().simple()));
            if std::fs::write(&tmp, s).is_ok() {
                let _ = std::fs::rename(&tmp, &p);
            }
        }
    }

    fn new_chat_inner(&mut self, title: &str) -> String {
        let id = format!("chat-{}", uuid::Uuid::new_v4().simple());
        let agent_id = format!("agent-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
        let prov = self.config.active();
        let chat = ChatSession {
            id: id.clone(),
            title: title.to_string(),
            pinned: false,
            unread: false,
            running: false,
            messages: vec![DisplayMsg { role: "system".into(), text: format!("New chat. Agent {agent_id} (Level 0). Type a message, /help for commands, G for the agent graph.") }],
            history: vec![],
            agent_id: agent_id.clone(),
            provider_id: prov.as_ref().map(|p| p.id.clone()).unwrap_or_default(),
            model: prov.as_ref().map(|p| p.model.clone()).unwrap_or_default(),
            streaming: String::new(),
            last_usage: 0,
        };
        self.chats.push(chat);
        self.active_id = id.clone();
        // Register agent in shared registry (async task) with predetermined id.
        let registry = self.registry.clone();
        let cwd = self.cwd.clone();
        let title2 = title.to_string();
        self.runtime_handle.spawn(async move {
            let mut reg = registry.lock().await;
            if !reg.agents.contains_key(&agent_id) {
                reg.agents.insert(
                    agent_id.clone(),
                    crate::agent::AgentState {
                        id: agent_id.clone(),
                        level: 0,
                        parent: None,
                        job_group: None,
                        title: title2.clone(),
                        task: title2,
                        status: crate::agent::AgentStatus::Running,
                        cwd: cwd.display().to_string(),
                        worktree: None,
                        notebook_dir: notebook_root().join(&agent_id).display().to_string(),
                        is_monitor: false,
                        paused_mid_run: false,
                        created_unix: crate::config::now_unix(),
                        last_activity_unix: crate::config::now_unix(),
                        wake_note: None,
                        compact_requested: false,
                    },
                );
                reg.counter += 1;
                let _ = reg.save();
            }
        });
        self.save_chats();
        id
    }

    fn provider_for_chat(&self, chat: &ChatSession) -> Option<crate::config::ProviderConfig> {
        let mut cfg = self.config.clone();
        if !chat.provider_id.is_empty() && chat.provider_id != cfg.active_provider {
            cfg.active_provider = chat.provider_id.clone();
        }
        if !chat.model.is_empty() {
            cfg.active_model = chat.model.clone();
        }
        cfg.active()
    }

    fn system_prompt(&self) -> String {
        crate::agent::build_system_prompt(&self.cwd)
    }

    fn submit_input(&mut self) {
        let raw = self.input.trim().to_string();
        if raw.is_empty() {
            return;
        }
        self.input_history.push(raw.clone());
        self.history_idx = None;
        self.history_draft.clear();

        if let Some(cmd) = raw.strip_prefix('/') {
            let cmd_name = cmd.split_whitespace().next().unwrap_or("");
            match cmd_name {
                "compact" | "compress" => {
                    self.start_compaction();
                    self.consume_input();
                    return;
                }
                "new" => {
                    self.new_chat_inner("New chat");
                    self.consume_input();
                    return;
                }
                "provider" | "providers" => {
                    self.provider_open = true;
                    self.modal.stage = ModalStage::Presets;
                    self.consume_input();
                    return;
                }
                "graph" => {
                    self.view = View::Graph;
                    self.consume_input();
                    return;
                }
                "help" => {
                    self.view = View::Help;
                    self.consume_input();
                    return;
                }
                "pin" => {
                    let id = self.active_id.clone();
                    self.toggle_pin(&id);
                    self.consume_input();
                    return;
                }
                "profile" => {
                    let name = cmd.split_whitespace().nth(1).unwrap_or("").to_string();
                    if name.is_empty() {
                        self.set_status("usage: /profile <name>");
                    } else {
                        let append = self
                            .config
                            .profiles
                            .get(&name)
                            .map(|p| p.system_append.clone())
                            .unwrap_or_default();
                        match self.config.apply_profile(&name) {
                            Ok(()) => {
                                let _ = self.config.save();
                                self.set_status(format!("profile {name} applied"));
                                let txt = if append.is_empty() {
                                    format!("Profile '{name}' applied.")
                                } else {
                                    format!("Profile '{name}' applied. System append: {append}")
                                };
                                self.active_mut().messages.push(DisplayMsg {
                                    role: "system".into(),
                                    text: txt,
                                });
                                self.save_chats();
                            }
                            Err(e) => {
                                self.set_status(format!("profile {name}: {e:#}"));
                            }
                        }
                    }
                    self.consume_input();
                    return;
                }
                "clear" => {
                    let c = self.active_mut();
                    c.messages.clear();
                    c.history.clear();
                    c.messages.push(DisplayMsg { role: "system".into(), text: "Context cleared (notebook + raw log preserved on disk; use notebook tools to revisit).".into() });
                    self.save_chats();
                    self.consume_input();
                    return;
                }
                "model" => {
                    let m = cmd.split_whitespace().nth(1).unwrap_or("").to_string();
                    if !m.is_empty() {
                        self.active_mut().model = m.clone();
                        self.config.active_model = m.clone();
                        let _ = self.config.save();
                        self.set_status(format!("model -> {m}"));
                    }
                    self.consume_input();
                    return;
                }
                "quit" | "exit" => {
                    self.should_quit = true;
                    self.consume_input();
                    return;
                }
                _ => {
                    if let Some(tmpl) = crate::skills::slash_command_template(&self.cwd, cmd_name) {
                        let rest = cmd[cmd_name.len()..].trim();
                        let prompt = crate::skills::expand_slash_template(&tmpl, rest);
                        if self.start_turn(prompt, true) {
                            self.consume_input();
                        }
                        return;
                    }
                    // unknown slash: fall through as a normal message
                }
            }
        }
        if self.start_turn(raw, true) {
            self.consume_input();
        }
    }

    fn start_turn(&mut self, prompt: String, echo: bool) -> bool {
        let chat = self.active().clone();
        if chat.running {
            self.set_status("chat is running — Ctrl-C to hard-interrupt");
            return false;
        }
        let Some(provider) = self.provider_for_chat(&chat) else {
            self.provider_open = true;
            self.modal.msg = "Add a provider first (paste an API key).".into();
            return false;
        };
        if echo {
            let c = self.active_mut();
            if c.messages.len() == 1 && c.title == "New chat" {
                c.title = truncate_title(&prompt);
            }
            c.messages.push(DisplayMsg {
                role: "user".into(),
                text: prompt.clone(),
            });
            c.running = true;
            c.streaming.clear();
            c.unread = false;
        }
        let interrupt = self.interrupt_for(&chat.id);
        self.signal_interrupt(&chat.id, false);
        let tx = self.tx.clone();
        let registry = self.registry.clone();
        let board = self.board.clone();
        let cwd = self.cwd.clone();
        let agent_id = chat.agent_id.clone();
        let chat_id = chat.id.clone();
        let history = chat.history.clone();
        let system_prompt = self.system_prompt();
        let config = self.config.clone();
        self.runtime_handle.spawn(async move {
            let nb = match Notebook::open(&agent_id, &notebook_root()) {
                Ok(n) => n,
                Err(e) => {
                    let _ = tx.send(AppEvent::TurnError {
                        chat_id,
                        error: format!("{e:#}"),
                    });
                    return;
                }
            };
            let runner = Runner {
                agent_id: agent_id.clone(),
                provider,
                cwd,
                notebook: Arc::new(Mutex::new(nb)),
                board,
                registry,
                config,
                interrupt,
                system_prompt,
                max_steps: 60,
            };
            let (dtx, mut drx) = mpsc::channel::<String>(128);
            let tx2 = tx.clone();
            let cid2 = chat_id.clone();
            tokio::spawn(async move {
                while let Some(t) = drx.recv().await {
                    let _ = tx2.send(AppEvent::Delta {
                        chat_id: cid2.clone(),
                        text: t,
                    });
                }
            });
            let mut hist = history;
            if hist.is_empty() {
                hist.push(ChatMessage::system(&runner.system_prompt));
            }
            match runner.run_turn(&mut hist, &prompt, Some(dtx)).await {
                Ok(out) => {
                    let _ = tx.send(AppEvent::TurnDone {
                        chat_id,
                        text: out.text,
                        history: out.history,
                        usage: out.usage_tokens,
                        compacted: out.compacted,
                    });
                }
                Err(e) => {
                    let _ = tx.send(AppEvent::TurnError {
                        chat_id,
                        error: format!("{e:#}"),
                    });
                }
            }
        });
        self.save_chats();
        true
    }

    fn start_compaction(&mut self) {
        let chat = self.active().clone();
        if chat.running {
            self.set_status("running — wait or Ctrl-C first");
            return;
        }
        let Some(provider) = self.provider_for_chat(&chat) else {
            self.provider_open = true;
            return;
        };
        let c = self.active_mut();
        c.running = true;
        c.messages.push(DisplayMsg {
            role: "system".into(),
            text: "Compacting (out-of-band compaction agent over notebook + reasons)…".into(),
        });
        let tx = self.tx.clone();
        let registry = self.registry.clone();
        let board = self.board.clone();
        let interrupt = self.interrupt_for(&chat.id);
        let cwd = self.cwd.clone();
        let agent_id = chat.agent_id.clone();
        let chat_id = chat.id.clone();
        let history = chat.history.clone();
        let system_prompt = self.system_prompt();
        let config = self.config.clone();
        self.runtime_handle.spawn(async move {
            let nb = match Notebook::open(&agent_id, &notebook_root()) {
                Ok(n) => n,
                Err(e) => {
                    let _ = tx.send(AppEvent::TurnError {
                        chat_id,
                        error: format!("{e:#}"),
                    });
                    return;
                }
            };
            let runner = Runner {
                agent_id,
                provider,
                cwd,
                notebook: Arc::new(Mutex::new(nb)),
                board,
                registry,
                config,
                interrupt,
                system_prompt,
                max_steps: 1,
            };
            match runner.compact(&history).await {
                Ok((handoff, boot)) => {
                    let _ = tx.send(AppEvent::CompactDone {
                        chat_id,
                        text: handoff.render(),
                        history: boot,
                    });
                }
                Err(e) => {
                    let _ = tx.send(AppEvent::TurnError {
                        chat_id,
                        error: format!("compaction: {e:#}"),
                    });
                }
            }
        });
    }

    /// Cached registry snapshot for the graph (refresh ~2s), avoiding
    /// per-frame disk IO in draw (audit fix).
    fn graph_registry(&mut self) -> Registry {
        let fresh = self
            .reg_cache
            .as_ref()
            .map(|(_, tick)| self.tick.saturating_sub(*tick) < 20)
            .unwrap_or(false);
        if !fresh {
            let reg = Registry::load().unwrap_or_default();
            self.reg_cache = Some((reg, self.tick));
        }
        self.reg_cache.as_ref().unwrap().0.clone()
    }

    fn graph_action(&mut self, action: GraphAction) {
        let Some(agent_id) = self.graph_selected.clone() else {
            return;
        };
        let tx = self.tx.clone();
        let registry = self.registry.clone();
        let board = self.board.clone();
        let provider = self.config.active();
        let config = self.config.clone();
        let system_prompt = self.system_prompt();
        let active_id = self.active_id.clone();
        let interrupt = self.interrupt_for(&active_id);
        self.runtime_handle.spawn(async move {
            if matches!(
                action,
                GraphAction::GroupStop | GraphAction::GroupArchive | GraphAction::GroupRun
            ) {
                let gid = agent_id
                    .strip_prefix("group:")
                    .unwrap_or(&agent_id)
                    .to_string();
                let state = match action {
                    GraphAction::GroupStop => JobGroupState::Stopped,
                    GraphAction::GroupArchive => JobGroupState::Archived,
                    _ => JobGroupState::Running,
                };
                let mut reg = registry.lock().await;
                match reg.set_group_state(&gid, state) {
                    Ok(m) => {
                        let _ = tx.send(AppEvent::Msg(m));
                    }
                    Err(e) => {
                        let _ = tx.send(AppEvent::Msg(format!("error: {e:#}")));
                    }
                }
                return;
            }
            let mut reg = registry.lock().await;
            let msg = match action {
                GraphAction::Pause => reg.pause_agent(&agent_id),
                GraphAction::Stop => reg.stop_agent(&agent_id),
                GraphAction::Wake => {
                    if provider.is_none() {
                        // Do NOT flip registry to RUNNING with nothing to spawn (zombie guard).
                        Ok(format!(
                            "cannot wake {agent_id}: no provider configured (open /provider)"
                        ))
                    } else {
                        let wake = reg.wake_agent(&agent_id);
                        // respawn the preserved agent's task so Wake actually continues it
                        if wake.is_ok() {
                            if let (Some(prov), Some(a)) =
                                (provider.clone(), reg.agents.get(&agent_id).cloned())
                            {
                                let prompt = match &a.wake_note {
                                    Some(n) => format!("{}\n\n{n}", a.task),
                                    None => a.task.clone(),
                                };
                                let cwd = std::path::PathBuf::from(&a.cwd);
                                drop(reg);
                                let (dtx, mut drx) = mpsc::unbounded_channel::<(String, String)>();
                                let tx_fwd = tx.clone();
                                tokio::spawn(async move {
                                    while let Some((aid, text)) = drx.recv().await {
                                        let _ = tx_fwd.send(AppEvent::AgentDelta {
                                            agent_id: aid,
                                            text,
                                        });
                                    }
                                });
                                match crate::agent::spawn_subagent_streaming(
                                    &agent_id,
                                    &prompt,
                                    cwd,
                                    prov,
                                    config,
                                    registry.clone(),
                                    board.clone(),
                                    interrupt.clone(),
                                    system_prompt,
                                    agent_id.clone(),
                                    Some(dtx),
                                ) {
                                    Ok(_) => {
                                        let _ = tx.send(AppEvent::Msg(format!(
                                            "agent {agent_id} woken and resumed"
                                        )));
                                    }
                                    Err(e) => {
                                        let mut reg2 = registry.lock().await;
                                        if let Some(a2) = reg2.agents.get_mut(&agent_id) {
                                            a2.status = crate::agent::AgentStatus::Stopped;
                                        }
                                        let _ = reg2.save();
                                        let _ = tx.send(AppEvent::Msg(format!(
                                            "wake spawn failed for {agent_id} ({e:#}); left STOPPED"
                                        )));
                                    }
                                }
                                return;
                            }
                        }
                        wake
                    }
                }
                GraphAction::Archive => reg.archive_agent(&agent_id),
                _ => Ok(format!("group {agent_id}")),
            };
            match msg {
                Ok(m) => {
                    let _ = tx.send(AppEvent::Msg(m));
                }
                Err(e) => {
                    let _ = tx.send(AppEvent::Msg(format!("error: {e:#}")));
                }
            }
        });
    }

    fn modal_clear_for_preset(&mut self) {
        self.modal.api_key.clear();
        self.modal.base_url.clear();
        self.modal.model.clear();
        self.modal.discovered.clear();
        self.modal.discovered_idx = 0;
        self.modal.discover_failed = false;
        self.last_model_click = None;
    }

    fn activate_configured_provider(&mut self, provider_id: &str) {
        let Some(prov) = self
            .config
            .providers
            .iter()
            .find(|p| p.id == provider_id)
            .cloned()
        else {
            return;
        };
        self.config.active_provider = prov.id.clone();
        self.config.active_model = prov.model.clone();
        let _ = self.config.save();
        self.provider_open = false;
        let (ap, am) = (prov.id.clone(), prov.model.clone());
        let c = self.active_mut();
        c.provider_id = ap.clone();
        c.model = am.clone();
        c.messages.push(DisplayMsg {
            role: "system".into(),
            text: format!("Provider {ap} active (model {am})."),
        });
        self.set_status(format!("provider {ap} ready"));
        self.save_chats();
    }

    fn start_oauth_signin(&mut self) {
        let preset = self.modal.preset();
        let prov = preset.to_provider(
            self.modal.api_key.trim().to_string(),
            self.modal.base_url.clone(),
            self.modal.model.clone(),
        );
        self.modal.msg = "Opening browser sign-in…".into();
        let tx = self.tx.clone();
        self.runtime_handle.spawn(async move {
            match crate::mcp::oauth_signin(&prov, &preset).await {
                Ok(key) => {
                    let _ = tx.send(AppEvent::OAuthKey(key));
                }
                Err(e) => {
                    let _ = tx.send(AppEvent::Msg(format!("browser sign-in failed: {e:#}")));
                }
            }
        });
    }

    fn start_discovery(&mut self) {
        let preset = self.modal.preset();
        let prov = if self.modal.api_key.trim().is_empty() {
            if let Ok(k) = std::env::var(preset.key_env) {
                preset.to_provider(k, self.modal.base_url.clone(), self.modal.model.clone())
            } else {
                preset.to_provider(
                    String::new(),
                    self.modal.base_url.clone(),
                    self.modal.model.clone(),
                )
            }
        } else {
            preset.to_provider(
                self.modal.api_key.trim().to_string(),
                self.modal.base_url.clone(),
                self.modal.model.clone(),
            )
        };
        self.modal.seq += 1; // invalidate any late result from a prior discovery
        self.modal.stage = ModalStage::Working;
        self.modal.msg = format!("Discovering models from {}…", prov.base_url);
        let tx = self.tx.clone();
        let snapshot = self.modal.clone();
        self.runtime_handle.spawn(async move {
            let models = discover_models(&prov).await;
            let _ = tx.send(AppEvent::Discovered {
                models,
                modal_snapshot: snapshot,
            });
        });
    }

    fn finish_provider_setup(&mut self, model: String) {
        let preset = self.modal.preset();
        let mut key = self.modal.api_key.trim().to_string();
        if key.is_empty() {
            if let Ok(k) = std::env::var(preset.key_env) {
                key = k;
            }
        }
        if key.is_empty() {
            if let Some(stored) = self.config.providers.iter().find(|p| p.id == preset.id) {
                if !stored.api_key.is_empty() {
                    key = stored.api_key.clone();
                }
            }
        }
        let prov = preset.to_provider(key, self.modal.base_url.clone(), model);
        self.config.upsert_provider(prov);
        let _ = self.config.save();
        self.provider_open = false;
        let (ap, am) = (
            self.config.active_provider.clone(),
            self.config.active_model.clone(),
        );
        let c = self.active_mut();
        c.provider_id = ap.clone();
        c.model = am.clone();
        c.messages.push(DisplayMsg {
            role: "system".into(),
            text: format!("Provider {ap} active (model {am})."),
        });
        self.set_status(format!("provider {} ready", self.config.active_provider));
        self.save_chats();
    }

    fn poll_events(&mut self) {
        if self.tick.saturating_sub(self.status_set_tick) > 80 {
            self.status.clear();
        }
        while let Ok(ev) = self.rx.try_recv() {
            match ev {
                AppEvent::Delta { chat_id, text } => {
                    if let Some(c) = self.chats.iter_mut().find(|c| c.id == chat_id) {
                        c.streaming.push_str(&text);
                    }
                }
                AppEvent::AgentDelta { agent_id, text } => {
                    let buf = self.live_buffers.entry(agent_id).or_default();
                    buf.push_str(&text);
                    cap_tail(buf, 4000);
                }
                AppEvent::OAuthKey(key) => {
                    self.modal.api_key = key;
                    self.set_status(
                        "browser sign-in complete — API key filled (Enter discovers & saves)",
                    );
                }
                AppEvent::TurnDone {
                    chat_id,
                    text,
                    history,
                    usage,
                    compacted,
                } => {
                    let viewed = self.is_viewed(&chat_id);
                    if let Some(c) = self.chats.iter_mut().find(|c| c.id == chat_id) {
                        c.running = false;
                        c.streaming.clear();
                        c.history = history;
                        c.last_usage = usage;
                        let mut body = text.clone();
                        if compacted {
                            body.push_str("\n\n[context compacted at soft watermark — fresh agent booted from handoff + compacted notebook + git snapshot]");
                        }
                        c.messages.push(DisplayMsg {
                            role: "assistant".into(),
                            text: body,
                        });
                        if !viewed {
                            c.unread = true;
                        }
                    }
                    self.scroll = 0;
                    self.save_chats();
                }
                AppEvent::TurnError { chat_id, error } => {
                    let viewed = self.is_viewed(&chat_id);
                    if let Some(c) = self.chats.iter_mut().find(|c| c.id == chat_id) {
                        c.running = false;
                        c.streaming.clear();
                        if !viewed {
                            c.unread = true;
                        }
                        c.messages.push(DisplayMsg {
                            role: "system".into(),
                            text: format!("error: {error}"),
                        });
                    }
                    self.set_status(format!("error: {error}"));
                    self.save_chats();
                }
                AppEvent::CompactDone {
                    chat_id,
                    text,
                    history,
                } => {
                    let viewed = self.is_viewed(&chat_id);
                    if let Some(c) = self.chats.iter_mut().find(|c| c.id == chat_id) {
                        c.running = false;
                        if !viewed {
                            c.unread = true;
                        }
                        c.history = history;
                        c.messages.push(DisplayMsg {
                            role: "system".into(),
                            text: format!("Compaction complete.\n{text}"),
                        });
                    }
                    self.save_chats();
                }
                AppEvent::Discovered {
                    models,
                    modal_snapshot,
                } => {
                    if modal_snapshot.seq != self.modal.seq {
                        // Stale result (user edited/cancelled since): ignore.
                        self.set_status("ignored stale model-discovery result");
                        return;
                    }
                    self.modal = modal_snapshot;
                    match models {
                        Ok(list) => {
                            self.modal.discovered = list;
                            self.modal.discovered_idx = 0;
                            self.modal.stage = ModalStage::Models;
                            self.modal.msg =
                                "Pick a model (↑↓ + Enter), or Esc to edit fields.".into();
                            self.modal.discover_failed = false;
                        }
                        Err(e) => {
                            self.modal.stage = ModalStage::Fields;
                            self.modal.discover_failed = true;
                            self.modal.msg = format!("Discovery failed ({e:#}). Press Enter again to save with the model typed / preset default.");
                        }
                    }
                }
                AppEvent::Msg(m) => {
                    self.set_status(m);
                }
            }
        }
    }

    pub async fn run(&mut self) -> Result<()> {
        enable_raw_mode()?;
        let mut stdout = std::io::stdout();
        execute!(
            stdout,
            EnterAlternateScreen,
            crossterm::event::EnableMouseCapture,
            crossterm::event::EnableBracketedPaste
        )?;
        let backend = CrosstermBackend::new(stdout);
        let mut terminal = Terminal::new(backend)?;
        let result = self.event_loop(&mut terminal).await;
        disable_raw_mode()?;
        execute!(
            terminal.backend_mut(),
            LeaveAlternateScreen,
            crossterm::event::DisableMouseCapture,
            crossterm::event::DisableBracketedPaste
        )?;
        terminal.show_cursor()?;
        result
    }

    async fn event_loop(
        &mut self,
        terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    ) -> Result<()> {
        loop {
            self.poll_events();
            let tick = self.tick;
            terminal.draw(|f| self.draw(f, tick))?;
            if self.should_quit {
                break;
            }
            if event::poll(Duration::from_millis(100))? {
                let ev = event::read()?;
                self.handle_event(ev);
                if self.should_quit {
                    break;
                }
            }
            self.tick = self.tick.wrapping_add(1);
        }
        for c in &mut self.chats {
            c.running = false;
        }
        self.save_chats();
        Ok(())
    }

    fn handle_event(&mut self, ev: Event) {
        match ev {
            Event::Paste(text) => {
                if self.provider_open {
                    self.modal_paste(&text);
                } else if self.view == View::Chat {
                    self.insert_input(&text.replace('\n', " "));
                }
            }
            Event::Mouse(me) => self.handle_mouse(me),
            Event::Key(key) => {
                if key.kind == KeyEventKind::Release {
                    return;
                }
                if self.provider_open {
                    self.handle_modal_key(key.code, key.modifiers);
                    return;
                }
                match self.view {
                    View::Help => {
                        self.view = View::Chat;
                    }
                    View::Graph => self.handle_graph_key(key.code, key.modifiers),
                    View::Chat => self.handle_chat_key(key.code, key.modifiers),
                }
            }
            _ => {}
        }
    }

    fn insert_input(&mut self, text: &str) {
        let mut chars: Vec<char> = self.input.chars().collect();
        for ch in text.chars() {
            if self.cursor <= chars.len() {
                chars.insert(self.cursor.min(chars.len()), ch);
                self.cursor += 1;
            }
        }
        self.input = chars.into_iter().collect();
    }

    fn handle_chat_key(&mut self, code: KeyCode, mods: KeyModifiers) {
        let ctrl = mods.contains(KeyModifiers::CONTROL);
        let alt = mods.contains(KeyModifiers::ALT);
        match code {
            KeyCode::Char('c') if ctrl => {
                if self.active().running {
                    let id = self.active_id.clone();
                    self.signal_interrupt(&id, true);
                    self.set_status("hard interrupt sent");
                } else {
                    self.should_quit = true;
                }
            }
            KeyCode::Char('n') if ctrl => {
                self.new_chat_inner("New chat");
            }
            KeyCode::Char('b') if ctrl => {
                self.sidebar_collapsed = !self.sidebar_collapsed;
                self.save_chats();
            }
            KeyCode::Char('p') if ctrl => {
                let id = self.active_id.clone();
                self.toggle_pin(&id);
            }
            KeyCode::Char('w') if ctrl => {
                if self.chats.len() > 1 {
                    let idx = self.active_idx();
                    let closing_id = self.chats[idx].id.clone();
                    self.signal_interrupt(&closing_id, true);
                    self.chat_interrupts.remove(&closing_id);
                    self.chats.remove(idx);
                    let next_id = self.chats[idx.min(self.chats.len() - 1)].id.clone();
                    self.activate_chat(&next_id);
                }
            }
            KeyCode::Char('c') if alt => self.start_compaction(),
            KeyCode::Char('g') if ctrl => {
                self.view = View::Graph;
            }
            KeyCode::Char('G') if self.input.is_empty() => {
                self.view = View::Graph;
            }
            KeyCode::Char('?') if self.input.is_empty() => {
                self.view = View::Help;
            }
            KeyCode::F(1) => {
                self.view = View::Help;
            }
            KeyCode::Char(d) if alt && d.is_ascii_digit() => {
                if let Some(n) = d.to_digit(10) {
                    if let Some(id) = sorted_chat_id(&self.chats, n as usize) {
                        self.activate_chat(&id);
                    }
                }
            }
            KeyCode::Enter => self.submit_input(),
            KeyCode::Backspace => {
                if self.cursor > 0 {
                    let mut chars: Vec<char> = self.input.chars().collect();
                    chars.remove(self.cursor - 1);
                    self.cursor -= 1;
                    self.input = chars.into_iter().collect();
                }
            }
            KeyCode::Delete => {
                let mut chars: Vec<char> = self.input.chars().collect();
                if self.cursor < chars.len() {
                    chars.remove(self.cursor);
                    self.input = chars.into_iter().collect();
                }
            }
            KeyCode::Left => self.cursor = self.cursor.saturating_sub(1),
            KeyCode::Right => {
                let len = self.input.chars().count();
                if self.cursor < len {
                    self.cursor += 1;
                }
            }
            KeyCode::Home => self.cursor = 0,
            KeyCode::End => self.cursor = self.input.chars().count(),
            KeyCode::Up => {
                if !self.input_history.is_empty() {
                    match self.history_idx {
                        None => {
                            self.history_draft = self.input.clone();
                            let idx = self.input_history.len() - 1;
                            self.history_idx = Some(idx);
                            self.input = self.input_history[idx].clone();
                        }
                        Some(idx) => {
                            let idx = idx.saturating_sub(1);
                            self.history_idx = Some(idx);
                            self.input = self.input_history[idx].clone();
                        }
                    }
                    self.cursor = self.input.chars().count();
                }
            }
            KeyCode::Down => {
                if let Some(idx) = self.history_idx {
                    if idx + 1 < self.input_history.len() {
                        let idx = idx + 1;
                        self.history_idx = Some(idx);
                        self.input = self.input_history[idx].clone();
                    } else {
                        self.history_idx = None;
                        self.input = self.history_draft.clone();
                    }
                    self.cursor = self.input.chars().count();
                }
            }
            KeyCode::Char(ch) if !ctrl && !alt => {
                self.insert_input(&ch.to_string());
            }
            _ => {}
        }
    }

    fn clamp_graph_offset(&mut self) {
        self.graph_offset.0 = self.graph_offset.0.clamp(-400, 4000);
        self.graph_offset.1 = self.graph_offset.1.clamp(-100, 1000);
    }

    fn handle_graph_key(&mut self, code: KeyCode, mods: KeyModifiers) {
        let ctrl = mods.contains(KeyModifiers::CONTROL);
        let is_group = self
            .graph_selected
            .as_deref()
            .map(|s| s.starts_with("group:"))
            .unwrap_or(false);
        match code {
            KeyCode::Esc | KeyCode::Char('q') => self.view = View::Chat,
            KeyCode::Char('c') if ctrl => self.should_quit = true,
            KeyCode::Char('G') => self.view = View::Chat,
            KeyCode::Left | KeyCode::Char('h') => self.graph_offset.0 += 4,
            KeyCode::Right | KeyCode::Char('l') => self.graph_offset.0 -= 4,
            KeyCode::Up | KeyCode::Char('k') => self.graph_offset.1 += 2,
            KeyCode::Down | KeyCode::Char('j') => self.graph_offset.1 -= 2,
            KeyCode::Char('0') => self.graph_offset = (0, 0),
            KeyCode::Char('n') => {
                let cid = self.new_chat_inner("New chat");
                if let Some(c) = self.chats.iter().find(|c| c.id == cid) {
                    self.graph_selected = Some(c.agent_id.clone());
                    self.inspector_scroll = 0;
                }
                self.reg_cache = None;
            }
            KeyCode::Char('p' | 'P') if !is_group => self.graph_action(GraphAction::Pause),
            KeyCode::Char('s' | 'S') => {
                if is_group {
                    self.graph_action(GraphAction::GroupStop)
                } else {
                    self.graph_action(GraphAction::Stop)
                }
            }
            KeyCode::Char('w' | 'W') if !is_group => self.graph_action(GraphAction::Wake),
            KeyCode::Char('a' | 'A') => {
                if is_group {
                    self.graph_action(GraphAction::GroupArchive)
                } else {
                    self.graph_action(GraphAction::Archive)
                }
            }
            KeyCode::Char('r' | 'R') if is_group => self.graph_action(GraphAction::GroupRun),
            KeyCode::Tab => self.cycle_graph_selection(1),
            KeyCode::BackTab => self.cycle_graph_selection(-1),
            _ => {}
        }
        self.clamp_graph_offset();
    }

    fn cycle_graph_selection(&mut self, dir: i32) {
        let reg = self.graph_registry();
        let nodes = graph_layout(&reg);
        let ids: Vec<String> = nodes.iter().map(|n| n.id.clone()).collect();
        if ids.is_empty() {
            return;
        }
        let next = match self
            .graph_selected
            .as_ref()
            .and_then(|s| ids.iter().position(|i| i == s))
        {
            None => {
                if dir >= 0 {
                    0
                } else {
                    ids.len() - 1
                }
            }
            Some(cur) => (cur as i32 + dir).rem_euclid(ids.len() as i32) as usize,
        };
        self.graph_selected = Some(ids[next].clone());
        self.inspector_scroll = 0;
    }

    fn handle_mouse(&mut self, me: crossterm::event::MouseEvent) {
        let (x, y) = (me.column, me.row);
        // Provider modal intercepts all mouse.
        if self.provider_open {
            if matches!(me.kind, MouseEventKind::Down(MouseButton::Left)) {
                for (provider_id, r) in self.modal_configured_rects.clone() {
                    if rect_contains(r, x, y) {
                        self.activate_configured_provider(&provider_id);
                        return;
                    }
                }
                for (idx, r) in self.modal_field_rects.clone() {
                    if rect_contains(r, x, y) {
                        self.modal.field = idx;
                        return;
                    }
                }
                for (idx, r) in self.modal_model_rects.clone() {
                    if rect_contains(r, x, y) {
                        let now = std::time::Instant::now();
                        let double = matches!(
                            self.last_model_click,
                            Some((prev, t)) if prev == idx && now.duration_since(t) <= Duration::from_millis(800)
                        );
                        self.modal.discovered_idx = idx;
                        self.last_model_click = Some((idx, now));
                        if double {
                            let m = self.modal.discovered.get(idx).cloned().unwrap_or_default();
                            self.finish_provider_setup(m);
                        }
                        return;
                    }
                }
                for (idx, r) in self.modal_preset_rects.clone() {
                    if rect_contains(r, x, y) {
                        self.modal.seq += 1;
                        if idx != self.modal.preset_idx {
                            self.modal_clear_for_preset();
                        }
                        self.modal.preset_idx = idx;
                        self.modal.stage = ModalStage::Fields;
                        self.modal.msg = format!(
                            "#{} — paste your API key (Enter = discover & save).",
                            self.modal.preset().name
                        );
                        return;
                    }
                }
                for (r, label) in self.modal_button_rects.clone() {
                    if rect_contains(r, x, y) {
                        match label.as_str() {
                            "discover" => self.start_discovery(),
                            "signin" => self.start_oauth_signin(),
                            "save" => {
                                let m = if self.modal.discovered.is_empty() {
                                    let p = self.modal.preset();
                                    if self.modal.model.trim().is_empty() {
                                        p.default_model.to_string()
                                    } else {
                                        self.modal.model.trim().to_string()
                                    }
                                } else {
                                    self.modal
                                        .discovered
                                        .get(self.modal.discovered_idx)
                                        .cloned()
                                        .unwrap_or_default()
                                };
                                self.finish_provider_setup(m);
                            }
                            "cancel" if self.config.has_usable_provider() => {
                                self.provider_open = false;
                            }
                            _ => {}
                        }
                        return;
                    }
                }
            }
            return;
        }
        match self.view {
            View::Graph => self.handle_graph_mouse(me),
            View::Chat => self.handle_chat_mouse(me),
            View::Help => {
                if matches!(me.kind, MouseEventKind::Down(MouseButton::Left)) {
                    self.view = View::Chat;
                }
            }
        }
    }

    fn handle_chat_mouse(&mut self, me: crossterm::event::MouseEvent) {
        let (x, y) = (me.column, me.row);
        match me.kind {
            MouseEventKind::ScrollDown => {
                self.scroll = self.scroll.saturating_add(2);
            }
            MouseEventKind::ScrollUp => {
                self.scroll = self.scroll.saturating_sub(2);
            }
            MouseEventKind::Down(MouseButton::Left) => {
                if let Some(r) = self.new_chat_rect {
                    if rect_contains(r, x, y) {
                        self.new_chat_inner("New chat");
                        return;
                    }
                }
                if let Some(r) = self.collapse_rect {
                    if rect_contains(r, x, y) {
                        self.sidebar_collapsed = !self.sidebar_collapsed;
                        self.save_chats();
                        return;
                    }
                }
                for (r, id) in self.pin_rects.clone() {
                    if rect_contains(r, x, y) {
                        self.toggle_pin(&id);
                        return;
                    }
                }
                for (r, dir) in self.tab_scroll_rects.clone() {
                    if rect_contains(r, x, y) {
                        if dir < 0 {
                            self.tab_offset = self.tab_offset.saturating_sub(1);
                        } else {
                            self.tab_offset += 1;
                        }
                        return;
                    }
                }
                for (r, id) in self.tab_rects.clone() {
                    if rect_contains(r, x, y) {
                        self.activate_chat(&id);
                        return;
                    }
                }
                if !self.sidebar_collapsed {
                    for (r, id) in self.sidebar_rects.clone() {
                        if rect_contains(r, x, y) {
                            self.activate_chat(&id);
                            return;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn handle_graph_mouse(&mut self, me: crossterm::event::MouseEvent) {
        let (x, y) = (me.column, me.row);
        match me.kind {
            MouseEventKind::Down(MouseButton::Left) => {
                self.graph_last_mouse = Some((x, y));
                for (r, action) in self.button_rects.clone() {
                    if rect_contains(r, x, y) {
                        self.graph_action(action);
                        return;
                    }
                }
                for (r, id) in self.node_rects.clone() {
                    if rect_contains(r, x, y) {
                        self.graph_selected = Some(id);
                        self.inspector_scroll = 0;
                        return;
                    }
                }
            }
            MouseEventKind::Drag(MouseButton::Left) => {
                if let Some((lx, ly)) = self.graph_last_mouse {
                    self.graph_offset.0 += x as i32 - lx as i32;
                    self.graph_offset.1 += y as i32 - ly as i32;
                }
                self.graph_last_mouse = Some((x, y));
                self.clamp_graph_offset();
            }
            MouseEventKind::Up(_) => {
                self.graph_last_mouse = None;
            }
            MouseEventKind::ScrollDown => {
                if let Some(r) = self.inspector_rect {
                    if rect_contains(r, x, y) {
                        self.inspector_scroll = self.inspector_scroll.saturating_add(2);
                    } else {
                        self.graph_offset.1 -= 2;
                    }
                } else {
                    self.graph_offset.1 -= 2;
                }
                self.clamp_graph_offset();
            }
            MouseEventKind::ScrollUp => {
                if let Some(r) = self.inspector_rect {
                    if rect_contains(r, x, y) {
                        self.inspector_scroll = self.inspector_scroll.saturating_sub(2);
                    } else {
                        self.graph_offset.1 += 2;
                    }
                } else {
                    self.graph_offset.1 += 2;
                }
                self.clamp_graph_offset();
            }
            _ => {}
        }
    }

    fn modal_paste(&mut self, text: &str) {
        self.modal.discover_failed = false;
        self.modal.seq += 1; // invalidate any in-flight discovery
        let clean: String = text.chars().filter(|c| !c.is_control()).collect();
        if self.modal.stage == ModalStage::Fields {
            match self.modal.field {
                0 => self.modal.api_key.push_str(&clean),
                1 => self.modal.base_url.push_str(&clean),
                _ => self.modal.model.push_str(&clean),
            }
        }
    }

    fn handle_modal_key(&mut self, code: KeyCode, mods: KeyModifiers) {
        let ctrl = mods.contains(KeyModifiers::CONTROL);
        if ctrl && code == KeyCode::Char('c') {
            if self.config.has_usable_provider() {
                self.provider_open = false;
            }
            return;
        }
        match self.modal.stage {
            ModalStage::Presets => match code {
                KeyCode::Up | KeyCode::Char('k') => {
                    if self.modal.preset_idx > 0 {
                        self.modal.preset_idx -= 1;
                        self.modal_clear_for_preset();
                    }
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    let max = presets().len().saturating_sub(1);
                    if self.modal.preset_idx < max {
                        self.modal.preset_idx += 1;
                        self.modal_clear_for_preset();
                    }
                }
                KeyCode::Enter => {
                    self.modal.stage = ModalStage::Fields;
                    self.modal.field = 0;
                    self.modal.msg = format!(
                        "{}: paste API key, then Enter to discover models & save.",
                        self.modal.preset().name
                    );
                }
                KeyCode::Esc if self.config.has_usable_provider() => {
                    self.provider_open = false;
                }
                _ => {}
            },
            ModalStage::Fields => match code {
                KeyCode::Tab | KeyCode::Down => {
                    self.modal.field = (self.modal.field + 1) % 3;
                }
                KeyCode::BackTab | KeyCode::Up => {
                    self.modal.field = (self.modal.field + 2) % 3;
                }
                KeyCode::Enter => {
                    if self.modal.discover_failed {
                        let p = self.modal.preset();
                        let m = if self.modal.model.trim().is_empty() {
                            p.default_model.to_string()
                        } else {
                            self.modal.model.trim().to_string()
                        };
                        self.finish_provider_setup(m);
                    } else {
                        self.start_discovery();
                    }
                }
                KeyCode::Esc => {
                    self.modal.stage = ModalStage::Presets;
                }
                KeyCode::Backspace => {
                    self.modal.discover_failed = false;
                    self.modal.seq += 1;
                    match self.modal.field {
                        0 => {
                            self.modal.api_key.pop();
                        }
                        1 => {
                            self.modal.base_url.pop();
                        }
                        _ => {
                            self.modal.model.pop();
                        }
                    }
                }
                KeyCode::Char(ch) if !ctrl => {
                    self.modal.discover_failed = false;
                    self.modal.seq += 1;
                    match self.modal.field {
                        0 => self.modal.api_key.push(ch),
                        1 => self.modal.base_url.push(ch),
                        _ => self.modal.model.push(ch),
                    }
                }
                _ => {}
            },
            ModalStage::Models => match code {
                KeyCode::Up | KeyCode::Char('k') => {
                    self.modal.discovered_idx = self.modal.discovered_idx.saturating_sub(1);
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    if self.modal.discovered_idx + 1 < self.modal.discovered.len() {
                        self.modal.discovered_idx += 1;
                    }
                }
                KeyCode::Enter => {
                    let m = self
                        .modal
                        .discovered
                        .get(self.modal.discovered_idx)
                        .cloned()
                        .unwrap_or_default();
                    self.finish_provider_setup(m);
                }
                KeyCode::Esc => {
                    self.modal.stage = ModalStage::Fields;
                }
                _ => {}
            },
            ModalStage::Working => {
                if code == KeyCode::Esc {
                    self.modal.seq += 1;
                    self.modal.stage = ModalStage::Fields;
                    self.modal.msg =
                        "Discovery cancelled (result may still arrive; Esc again goes back)".into();
                }
            }
        }
    }

    // ---------------- Drawing ----------------

    fn draw(&mut self, f: &mut Frame, tick: u64) {
        match self.view {
            View::Graph => self.draw_graph(f, tick),
            View::Help => {
                self.draw_chat(f, tick);
                self.draw_help(f);
            }
            View::Chat => self.draw_chat(f, tick),
        }
        if self.provider_open {
            self.draw_provider_modal(f, tick);
        }
    }

    fn draw_chat(&mut self, f: &mut Frame, tick: u64) {
        let area = f.area();
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(3),
                Constraint::Min(0),
                Constraint::Length(3),
                Constraint::Length(1),
            ])
            .split(area);
        self.draw_tabs(f, rows[0], tick);
        // main: sidebar + chat
        let main_chunks = if self.sidebar_collapsed {
            Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Length(0), Constraint::Min(0)])
                .split(rows[1])
        } else {
            Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Length(30), Constraint::Min(0)])
                .split(rows[1])
        };
        if self.sidebar_collapsed {
            self.sidebar_rects.clear();
            self.new_chat_rect = None;
        } else {
            self.draw_sidebar(f, main_chunks[0], tick);
        }
        self.draw_messages(f, main_chunks[1]);
        // input
        let input_block = Block::default()
            .borders(Borders::ALL)
            .title(" Message  (Enter=send · /compact · G=graph · F1=help) ");
        let inner = input_block.inner(rows[2]);
        f.render_widget(input_block, rows[2]);
        let avail = inner.width.saturating_sub(2) as usize;
        let (visible, cur_off) = input_viewport(&self.input, self.cursor, avail);
        let text = format!("› {visible}");
        f.render_widget(Paragraph::new(text), inner);
        let cx = inner.x + 2 + (cur_off as u16).min(inner.width.saturating_sub(3));
        if inner.width > 2 && inner.height > 0 {
            f.set_cursor_position((cx, inner.y));
        }
        self.draw_status(f, rows[3], tick);
    }

    fn draw_tabs(&mut self, f: &mut Frame, area: Rect, tick: u64) {
        self.tab_rects.clear();
        self.pin_rects.clear();
        self.tab_scroll_rects.clear();
        let spin = SPINNER[(tick / 2 % 10) as usize];
        let collapse_label = if self.sidebar_collapsed {
            " » "
        } else {
            " « "
        };
        let collapse_rect = Rect {
            x: area.x,
            y: area.y,
            width: 3,
            height: area.height,
        };
        self.collapse_rect = Some(collapse_rect);
        let mut spans: Vec<Span> = vec![Span::styled(
            collapse_label.to_string(),
            Style::default().fg(Color::Yellow),
        )];
        let order = sorted_chat_indices(&self.chats);
        let mut entries: Vec<(String, u16, String, usize)> = Vec::new();
        for &idx in &order {
            let c = &self.chats[idx];
            let mut label = String::new();
            if c.pinned {
                label.push('📌');
            }
            if c.running {
                label.push_str(spin);
                label.push(' ');
            }
            if c.unread && c.id != self.active_id {
                label.push_str("● ");
            }
            label.push_str(&crate::config::truncate(&c.title, 18));
            label.push_str("  ");
            let w = (label.chars().count() as u16) + 2;
            entries.push((label, w, c.id.clone(), idx));
        }
        let widths: Vec<u16> = entries.iter().map(|e| e.1).collect();
        let active_pos = entries
            .iter()
            .position(|e| e.2 == self.active_id)
            .unwrap_or(0);
        let avail = area.width.saturating_sub(5);
        let total_w: u32 = widths.iter().map(|w| *w as u32).sum();
        let mut avail_eff = avail;
        if self.tab_offset > 0 {
            avail_eff = avail_eff.saturating_sub(3);
        }
        if total_w > avail as u32 {
            avail_eff = avail_eff.saturating_sub(3);
        }
        let offset = if entries.is_empty() {
            0
        } else {
            tab_offset_for(active_pos, self.tab_offset, &widths, avail_eff)
        };
        self.tab_offset = offset;
        let mut x = area.x + 3;
        let limit = area.x + area.width.saturating_sub(4);
        if offset > 0 {
            let rect = Rect {
                x,
                y: area.y,
                width: 3,
                height: area.height,
            };
            self.tab_scroll_rects.push((rect, -1));
            spans.push(Span::styled(
                " ‹ ".to_string(),
                Style::default().fg(Color::Yellow),
            ));
            x += 3;
        }
        let mut last_visible: Option<usize> = None;
        for (pos, e) in entries.iter().enumerate().skip(offset) {
            let (label, w, id, idx) = e;
            let c = &self.chats[*idx];
            let active = c.id == self.active_id;
            if x + *w > limit {
                break;
            }
            let rect = Rect {
                x,
                y: area.y,
                width: *w,
                height: area.height,
            };
            self.tab_rects.push((rect, id.clone()));
            self.pin_rects.push((
                Rect {
                    x: x + 1,
                    y: area.y,
                    width: 2,
                    height: area.height,
                },
                id.clone(),
            ));
            let style = if active {
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Cyan)
                    .add_modifier(Modifier::BOLD)
            } else if c.unread {
                Style::default().fg(Color::Yellow)
            } else {
                Style::default().fg(Color::Gray)
            };
            spans.push(Span::styled(format!(" {label}"), style));
            x += *w;
            last_visible = Some(pos);
        }
        let has_right = last_visible.map(|p| p + 1 < entries.len()).unwrap_or(false);
        if has_right && x + 3 <= area.x + area.width {
            let rect = Rect {
                x,
                y: area.y,
                width: 3,
                height: area.height,
            };
            self.tab_scroll_rects.push((rect, 1));
            spans.push(Span::styled(
                " › ".to_string(),
                Style::default().fg(Color::Yellow),
            ));
        }
        let block = Block::default()
            .borders(Borders::ALL)
            .title(" agent0 chats  (click tab · Ctrl-N new · Ctrl-B sidebar · Ctrl-P pin) ");
        let inner = block.inner(area);
        f.render_widget(block, area);
        f.render_widget(Paragraph::new(Line::from(spans)), inner);
    }

    fn draw_sidebar(&mut self, f: &mut Frame, area: Rect, tick: u64) {
        self.sidebar_rects.clear();
        let spin = SPINNER[(tick / 2 % 10) as usize];
        let block = Block::default().borders(Borders::ALL).title(" Chats ");
        let inner = block.inner(area);
        f.render_widget(block, area);
        if inner.height == 0 || inner.width == 0 {
            return;
        }
        // + New Chat button
        let btn = Rect {
            x: inner.x,
            y: inner.y,
            width: inner.width.min(16),
            height: 1,
        };
        self.new_chat_rect = Some(btn);
        f.render_widget(
            Paragraph::new(Span::styled(
                "[+ New Chat]",
                Style::default()
                    .fg(Color::Green)
                    .add_modifier(Modifier::BOLD),
            )),
            btn,
        );
        let mut lines: Vec<Line> = vec![Line::from("")];
        let order = sorted_chat_indices(&self.chats);
        let capacity = inner.height.saturating_sub(2) as usize;
        let active_pos = order
            .iter()
            .position(|&i| self.chats[i].id == self.active_id)
            .unwrap_or(0);
        self.sidebar_offset =
            scroll_offset_for(active_pos, self.sidebar_offset, capacity, order.len());
        for &idx in order.iter().skip(self.sidebar_offset) {
            let c = &self.chats[idx];
            let active = c.id == self.active_id;
            let mut s = String::new();
            if c.pinned {
                s.push('📌');
            }
            if c.running {
                s.push_str(spin);
                s.push(' ');
            } else if c.unread && !active {
                s.push_str("● ");
            } else {
                s.push_str("  ");
            }
            s.push_str(&crate::config::truncate(&c.title, 20));
            let y = inner.y + 2 + self.sidebar_rects.len() as u16;
            if y >= inner.y + inner.height {
                break;
            }
            let rect = Rect {
                x: inner.x,
                y,
                width: inner.width,
                height: 1,
            };
            self.sidebar_rects.push((rect, c.id.clone()));
            self.pin_rects.push((
                Rect {
                    x: inner.x,
                    y,
                    width: 2,
                    height: 1,
                },
                c.id.clone(),
            ));
            let style = if active {
                Style::default().fg(Color::Black).bg(Color::Cyan)
            } else if c.unread {
                Style::default().fg(Color::Yellow)
            } else {
                Style::default().fg(Color::Gray)
            };
            lines.push(Line::from(Span::styled(s, style)));
        }
        let hint = vec![
            Line::from(""),
            Line::from(Span::styled(
                "Ctrl-B collapse",
                Style::default().fg(Color::DarkGray),
            )),
            Line::from(Span::styled(
                "Ctrl-P pin active",
                Style::default().fg(Color::DarkGray),
            )),
            Line::from(Span::styled(
                "Alt+1-9 switch",
                Style::default().fg(Color::DarkGray),
            )),
        ];
        lines.extend(hint);
        f.render_widget(Paragraph::new(lines), inner);
    }

    fn draw_messages(&mut self, f: &mut Frame, area: Rect) {
        let chat = self.active().clone();
        let block = Block::default()
            .borders(Borders::ALL)
            .title(format!(" {}  ·  {}  ", chat.title, chat.agent_id));
        let inner = block.inner(area);
        f.render_widget(block, area);
        let mut lines: Vec<Line> = Vec::new();
        for m in &chat.messages {
            let (label, color) = match m.role.as_str() {
                "user" => ("you", Color::Green),
                "assistant" => ("agent", Color::Cyan),
                _ => ("system", Color::Yellow),
            };
            lines.push(Line::from(Span::styled(
                format!("{label}: "),
                Style::default().fg(color).add_modifier(Modifier::BOLD),
            )));
            for l in m.text.lines() {
                lines.push(Line::from(format!("  {l}")));
            }
            if m.text.is_empty() {
                lines.push(Line::from(""));
            }
            lines.push(Line::from(""));
        }
        if !chat.streaming.is_empty() {
            lines.push(Line::from(Span::styled(
                "agent (streaming):",
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )));
            for l in chat.streaming.lines() {
                lines.push(Line::from(format!("  {l}")));
            }
        }
        if chat.running && chat.streaming.is_empty() {
            lines.push(Line::from(Span::styled(
                "agent is running… (Ctrl-C hard-interrupts)",
                Style::default().fg(Color::DarkGray),
            )));
        }
        let total = lines.len() as u16;
        let visible = inner.height;
        let max_scroll = total.saturating_sub(visible);
        // scroll=0 means pinned to bottom (unless user scrolled up via wheel which sets >0 counting from top-ish). Wheel adjusts `scroll` as offset from bottom.
        let y = if self.scroll == 0 {
            max_scroll
        } else {
            max_scroll.saturating_sub(self.scroll)
        };
        f.render_widget(Paragraph::new(lines).scroll((y, 0)), inner);
    }

    fn draw_status(&mut self, f: &mut Frame, area: Rect, tick: u64) {
        if tick.saturating_sub(self.status_set_tick) > 80 {
            self.status.clear();
        }
        let chat = self.active();
        let spin = SPINNER[(tick / 2 % 10) as usize];
        let limit = self.config.context_limit_tokens.max(1);
        let pct = if limit > 0 {
            (chat.last_usage as f64 / limit as f64 * 100.0) as usize
        } else {
            0
        };
        let wm = (self.config.watermark * 100.0) as usize;
        let bar_len = 12usize;
        let filled = ((pct as f64 / 100.0) * bar_len as f64) as usize;
        let bar: String =
            "█".repeat(filled.min(bar_len)) + &"░".repeat(bar_len.saturating_sub(filled));
        let prov = if chat.provider_id.is_empty() {
            self.config.active_provider.clone()
        } else {
            chat.provider_id.clone()
        };
        let model = if chat.model.is_empty() {
            self.config.active_model.clone()
        } else {
            chat.model.clone()
        };
        let running = if chat.running {
            format!("{spin} running ")
        } else {
            String::new()
        };
        let text = if !self.status.is_empty() {
            format!("{running}{} · {prov}/{model}", self.status)
        } else {
            format!("{running}{prov}/{model} · ctx {bar} {pct}% (compact at {wm}%) · G graph · /provider · /compact · Ctrl-C interrupt/quit")
        };
        f.render_widget(
            Paragraph::new(Span::styled(text, Style::default().fg(Color::DarkGray))),
            area,
        );
    }

    fn draw_help(&mut self, f: &mut Frame) {
        let area = centered(f.area(), 70, 60);
        f.render_widget(Clear, area);
        let text = "\
agent0 keybinds
──────────────
Enter            send message
Ctrl-N           new chat
Ctrl-B           toggle sidebar
Ctrl-P (in chat) pin active chat
Ctrl-W           close active chat
Alt+1..9         switch chat
Tab click        switch chat · wheel scrolls
Ctrl-C           hard-interrupt running chat (idle: quit)
Alt+C / /compact compact context now (out-of-band agent)
G (empty input)  agent graph · Ctrl-G anywhere in chat
/provider        provider setup modal (paste key, auto-discover models)
/profile <name>  apply a named config profile (provider/model/watermark)
/model <name>    switch model · /pin · /clear · /new · /quit
F1 or ?          this help

Graph: drag mouse / HJKL / arrows pan · wheel scrolls
       click node · Tab cycles · 0 resets pan
       P pause · S stop · W wake · A archive (group nodes: S stop group ·
       A archive group · R resume group) · wheel over inspector scrolls it

Reason rule: every execution tool call needs a non-empty
`reason` (or \"nan\"/\"none\" for trivial actions). Notebook
tools (read_slice/search/raw_log) are on-demand — the
notebook stays hidden from context until fetched.

Press any key / click to close.";
        let block = Block::default().borders(Borders::ALL).title(" Help ");
        f.render_widget(block.clone(), area);
        let inner = block.inner(area);
        f.render_widget(Paragraph::new(text), inner);
    }

    fn draw_provider_modal(&mut self, f: &mut Frame, tick: u64) {
        let area = centered(f.area(), 76, 80);
        f.render_widget(Clear, area);
        let spin = SPINNER[(tick / 2 % 10) as usize];
        let title = format!(
            " Provider Setup — {} ",
            match self.modal.stage {
                ModalStage::Presets => "1 choose provider",
                ModalStage::Fields => "2 paste API key",
                ModalStage::Models => "3 pick model",
                ModalStage::Working => "discovering…",
            }
        );
        let block = Block::default().borders(Borders::ALL).title(title);
        let inner = block.inner(area);
        f.render_widget(block, area);
        self.modal_preset_rects.clear();
        self.modal_button_rects.clear();
        self.modal_configured_rects.clear();
        self.modal_field_rects.clear();
        self.modal_model_rects.clear();
        let mut lines: Vec<Line> = Vec::new();
        match self.modal.stage {
            ModalStage::Presets => {
                lines.push(Line::from(
                    "↑↓ select · Enter choose · click a row. No config-file editing — ever.",
                ));
                lines.push(Line::from(""));
                lines.push(Line::from(Span::styled(
                    "Configured providers (click to activate):",
                    Style::default().add_modifier(Modifier::BOLD),
                )));
                if self.config.providers.is_empty() {
                    lines.push(Line::from("  (none configured)"));
                } else {
                    for p in self.config.providers.clone() {
                        let y = inner.y + lines.len() as u16;
                        if y >= inner.y + inner.height {
                            break;
                        }
                        self.modal_configured_rects.push((
                            p.id.clone(),
                            Rect {
                                x: inner.x,
                                y,
                                width: inner.width,
                                height: 1,
                            },
                        ));
                        let is_active = p.id == self.config.active_provider;
                        let marker = if is_active { "*" } else { " " };
                        let style = if is_active {
                            Style::default()
                                .fg(Color::Black)
                                .bg(Color::Cyan)
                                .add_modifier(Modifier::BOLD)
                        } else {
                            Style::default().fg(Color::Gray)
                        };
                        lines.push(Line::from(Span::styled(
                            format!(
                                "{marker} {} — {}{}",
                                p.id,
                                p.model,
                                if is_active { "  * active" } else { "" }
                            ),
                            style,
                        )));
                    }
                }
                lines.push(Line::from(""));
                lines.push(Line::from(Span::styled(
                    "Presets:",
                    Style::default().add_modifier(Modifier::BOLD),
                )));
                for (i, p) in presets().iter().enumerate() {
                    let y = inner.y + lines.len() as u16;
                    if y >= inner.y + inner.height {
                        break;
                    }
                    self.modal_preset_rects.push((
                        i,
                        Rect {
                            x: inner.x,
                            y,
                            width: inner.width,
                            height: 1,
                        },
                    ));
                    let sel = i == self.modal.preset_idx;
                    let marker = if sel { "▶" } else { " " };
                    let style = if sel {
                        Style::default()
                            .fg(Color::Black)
                            .bg(Color::Cyan)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(Color::Gray)
                    };
                    lines.push(Line::from(Span::styled(
                        format!(
                            "{marker} {:<18} {:<34} key: {} ({})",
                            p.name, p.base_url, p.key_hint, p.key_env
                        ),
                        style,
                    )));
                }
            }
            ModalStage::Fields => {
                let p = self.modal.preset();
                lines.push(Line::from(format!(
                    "Provider: {}  ({})",
                    p.name, p.base_url
                )));
                lines.push(Line::from(
                    "Paste your API key below. Base URL / model are optional overrides.",
                ));
                lines.push(Line::from(""));
                let fields: [(&str, String, &str); 3] = [
                    ("API key *", mask(&self.modal.api_key), "Tab cycles fields"),
                    (
                        "Base URL (optional)",
                        if self.modal.base_url.is_empty() {
                            p.base_url.to_string()
                        } else {
                            self.modal.base_url.clone()
                        },
                        "",
                    ),
                    (
                        "Model (optional)",
                        if self.modal.model.is_empty() {
                            p.default_model.to_string()
                        } else {
                            self.modal.model.clone()
                        },
                        "",
                    ),
                ];
                for (i, (label, val, hint)) in fields.iter().enumerate() {
                    let y = inner.y + lines.len() as u16;
                    if y < inner.y + inner.height {
                        self.modal_field_rects.push((
                            i,
                            Rect {
                                x: inner.x,
                                y,
                                width: inner.width,
                                height: 1,
                            },
                        ));
                    }
                    let active = i == self.modal.field;
                    let marker = if active { "▶" } else { " " };
                    let style = if active {
                        Style::default()
                            .fg(Color::Yellow)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(Color::Gray)
                    };
                    lines.push(Line::from(vec![
                        Span::styled(format!("{marker} {label:<22} "), style),
                        Span::styled(
                            val.clone(),
                            if active {
                                Style::default().add_modifier(Modifier::BOLD)
                            } else {
                                Style::default()
                            },
                        ),
                        Span::styled(format!("  {hint}"), Style::default().fg(Color::DarkGray)),
                    ]));
                }
                lines.push(Line::from(""));
                lines.push(Line::from(
                    "Enter: auto-discover models & save · Esc: back · Tab: next field",
                ));
                // buttons: primary (discover / save-with-default) + optional browser sign-in
                let btn_y = inner.y + (lines.len() as u16) + 1;
                if btn_y < inner.y + inner.height {
                    let (primary_label, primary_id) = if self.modal.discover_failed {
                        ("[Save with default model]", "save")
                    } else {
                        ("[Discover models & save]", "discover")
                    };
                    let primary_w = primary_label.chars().count() as u16 + 1;
                    let primary_rect = Rect {
                        x: inner.x,
                        y: btn_y,
                        width: primary_w,
                        height: 1,
                    };
                    self.modal_button_rects
                        .push((primary_rect, primary_id.into()));
                    let mut btn_spans: Vec<Span> = vec![Span::styled(
                        primary_label.to_string(),
                        Style::default()
                            .fg(Color::Green)
                            .add_modifier(Modifier::BOLD),
                    )];
                    if p.oauth.is_some() {
                        let signin_label = "[Sign in with browser]";
                        let signin_w = signin_label.chars().count() as u16 + 1;
                        let signin_rect = Rect {
                            x: inner.x + primary_w + 1,
                            y: btn_y,
                            width: signin_w,
                            height: 1,
                        };
                        self.modal_button_rects.push((signin_rect, "signin".into()));
                        btn_spans.push(Span::styled(
                            format!(" {signin_label}"),
                            Style::default()
                                .fg(Color::Cyan)
                                .add_modifier(Modifier::BOLD),
                        ));
                    }
                    lines.push(Line::from(""));
                    lines.push(Line::from(btn_spans));
                }
            }
            ModalStage::Models => {
                let effective_base = if self.modal.base_url.trim().is_empty() {
                    self.modal.preset().base_url.to_string()
                } else {
                    self.modal.base_url.trim().trim_end_matches('/').to_string()
                };
                lines.push(Line::from(format!(
                    "Models from {} — ↑↓ + Enter to activate:",
                    effective_base
                )));
                lines.push(Line::from(""));
                let start = self.modal.discovered_idx.saturating_sub(6);
                let end = (start + 14).min(self.modal.discovered.len());
                for i in start..end {
                    let m = self.modal.discovered[i].clone();
                    let y = inner.y + lines.len() as u16;
                    if y < inner.y + inner.height {
                        self.modal_model_rects.push((
                            i,
                            Rect {
                                x: inner.x,
                                y,
                                width: inner.width,
                                height: 1,
                            },
                        ));
                    }
                    let sel = i == self.modal.discovered_idx;
                    let marker = if sel { "▶" } else { " " };
                    let style = if sel {
                        Style::default()
                            .fg(Color::Black)
                            .bg(Color::Cyan)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(Color::Gray)
                    };
                    lines.push(Line::from(Span::styled(format!("{marker} {m}"), style)));
                }
                lines.push(Line::from(""));
                lines.push(Line::from(
                    "Esc: edit fields instead · Enter: save & activate",
                ));
                let btn_y = inner.y + (lines.len() as u16) + 1;
                if btn_y < inner.y + inner.height {
                    let label = "[Save selected model]";
                    self.modal_button_rects.push((
                        Rect {
                            x: inner.x,
                            y: btn_y,
                            width: label.chars().count() as u16 + 1,
                            height: 1,
                        },
                        "save".into(),
                    ));
                    lines.push(Line::from(""));
                    lines.push(Line::from(Span::styled(
                        label.to_string(),
                        Style::default()
                            .fg(Color::Green)
                            .add_modifier(Modifier::BOLD),
                    )));
                }
            }
            ModalStage::Working => {
                lines.push(Line::from(format!("{spin} {}", self.modal.msg)));
                lines.push(Line::from("Esc cancels back to fields."));
            }
        }
        // Cancel is always rendered (both/all stages).
        lines.push(Line::from(""));
        let cancel_y = inner.y + lines.len() as u16;
        if cancel_y < inner.y + inner.height {
            let label = "[Cancel]";
            self.modal_button_rects.push((
                Rect {
                    x: inner.x,
                    y: cancel_y,
                    width: label.chars().count() as u16 + 1,
                    height: 1,
                },
                "cancel".into(),
            ));
            lines.push(Line::from(Span::styled(
                label.to_string(),
                Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
            )));
        }
        if !self.modal.msg.is_empty() && self.modal.stage != ModalStage::Working {
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                self.modal.msg.clone(),
                Style::default().fg(Color::Yellow),
            )));
        }
        f.render_widget(Paragraph::new(lines), inner);
    }

    fn draw_graph(&mut self, f: &mut Frame, tick: u64) {
        self.clamp_graph_offset();
        let area = f.area();
        let chunks = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(66), Constraint::Percentage(34)])
            .split(area);
        self.node_rects.clear();
        self.button_rects.clear();
        let reg = self.graph_registry();
        let layout = graph_layout(&reg);
        if self.graph_selected.is_none() {
            if let Some(first) = layout.first() {
                self.graph_selected = Some(first.id.clone());
            }
        }
        let positions: HashMap<String, (i32, i32)> =
            layout.iter().map(|n| (n.id.clone(), (n.x, n.y))).collect();
        // header inside graph pane
        let gblock = Block::default()
            .borders(Borders::ALL)
            .title(" Agent Graph — drag / HJKL pan · click node · N new agent · G/Esc back ");
        let ginner = gblock.inner(chunks[0]);
        f.render_widget(gblock, chunks[0]);
        let spin = SPINNER[(tick / 2 % 10) as usize];
        // edges first (parent -> node verticals; group virtual nodes included)
        let buf = f.buffer_mut();
        for node in &layout {
            // Members edge from their GROUP node (parent -> group -> peers),
            // not directly from the delegating parent agent.
            let effective_parent: Option<String> = if node.kind == GraphNodeKind::Agent {
                reg.agents
                    .get(&node.id)
                    .and_then(|a| a.job_group.as_deref())
                    .map(|gid| format!("group:{gid}"))
                    .filter(|gid| positions.contains_key(gid))
                    .or_else(|| node.parent.clone())
            } else {
                node.parent.clone()
            };
            let Some(pid) = &effective_parent else {
                continue;
            };
            let Some(&(px, py)) = positions.get(pid) else {
                continue;
            };
            let (gx, gy) = (node.x, node.y);
            let (x1, y1) = (px + 10, py + 3);
            let (x2, y2) = (gx + 10, gy);
            let sx = cl_chunks_x(ginner, x1, self.graph_offset.0);
            let sy = cl_chunks_y(ginner, y1, self.graph_offset.1);
            let tx = cl_chunks_x(ginner, x2, self.graph_offset.0);
            let ty = cl_chunks_y(ginner, y2, self.graph_offset.1);
            if sx.is_none() || sy.is_none() || tx.is_none() || ty.is_none() {
                continue;
            }
            let (sx, sy, tx, ty) = (sx.unwrap(), sy.unwrap(), tx.unwrap(), ty.unwrap());
            let mut y = sy.min(ty);
            while y <= sy.max(ty) {
                if y >= ginner.y && y < ginner.y + ginner.height {
                    buf[(sx, y)].set_char('│');
                }
                y += 1;
            }
            let (xa, xb) = (sx.min(tx), sx.max(tx));
            let mut x = xa;
            while x <= xb {
                if x >= ginner.x && x < ginner.x + ginner.width {
                    buf[(x, ty)].set_char('─');
                }
                x += 1;
            }
            if ty > ginner.y && ty < ginner.y + ginner.height && tx < ginner.x + ginner.width {
                buf[(tx, ty)].set_char('▼');
            }
        }
        // nodes
        for node in &layout {
            let Some(sx) =
                cl_chunks_x(ginner, node.x + 10, self.graph_offset.0).map(|v| v.saturating_sub(10))
            else {
                continue;
            };
            let Some(sy) = cl_chunks_y(ginner, node.y, self.graph_offset.1) else {
                continue;
            };
            if sx + 20 > ginner.x + ginner.width || sy + 3 > ginner.y + ginner.height {
                continue;
            }
            let rect = Rect {
                x: sx,
                y: sy,
                width: 20,
                height: 3,
            };
            self.node_rects.push((rect, node.id.clone()));
            let selected = self.graph_selected.as_deref() == Some(node.id.as_str());
            if node.kind == GraphNodeKind::Group {
                let gid = node.id.strip_prefix("group:").unwrap_or(&node.id);
                let g = reg.groups.get(gid);
                let state_label = g.map(|g| g.state.label()).unwrap_or("?");
                let border_style = if selected {
                    Style::default()
                        .fg(Color::Yellow)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(Color::Magenta)
                };
                let title = format!("GROUP {}", truncate(state_label, 12));
                let body = match g {
                    Some(g) => format!(
                        "{}\n{} peers{}",
                        g.id,
                        g.peers.len(),
                        match &g.monitor {
                            Some(_) => " + mon".to_string(),
                            None => String::new(),
                        }
                    ),
                    None => format!("{gid}\n?"),
                };
                let block = Block::default()
                    .borders(Borders::ALL)
                    .border_type(BorderType::Double)
                    .border_style(border_style)
                    .title(title);
                let inner = block.inner(rect);
                f.render_widget(block, rect);
                f.render_widget(Paragraph::new(body), inner);
                continue;
            }
            let Some(a) = reg.agents.get(&node.id) else {
                continue;
            };
            let color = match a.status {
                crate::agent::AgentStatus::Running => Color::Green,
                crate::agent::AgentStatus::SleepingMonitor => Color::Blue,
                crate::agent::AgentStatus::Paused => Color::Yellow,
                crate::agent::AgentStatus::Stopped => Color::Red,
                crate::agent::AgentStatus::Completed => Color::DarkGray,
                crate::agent::AgentStatus::Archived => Color::DarkGray,
            };
            let border_style = if selected {
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(color)
            };
            let title = if a.status == crate::agent::AgentStatus::Running {
                format!("{spin} {} L{}", truncate(&a.title, 9), a.level)
            } else {
                format!("{} L{}", truncate(&a.title, 12), a.level)
            };
            let body = format!(
                "{}\n{}",
                a.status.label(),
                if a.is_monitor {
                    "monitor"
                } else {
                    &a.id[..a.id.len().min(10)]
                }
            );
            let block = Block::default()
                .borders(Borders::ALL)
                .border_style(border_style)
                .title(title);
            let inner = block.inner(rect);
            f.render_widget(block, rect);
            f.render_widget(Paragraph::new(body), inner);
        }
        if layout.is_empty() {
            f.render_widget(
                Paragraph::new("No agents yet — send a message in a chat first."),
                ginner,
            );
        }
        self.draw_inspector(f, chunks[1], &reg);
    }

    fn draw_inspector(&mut self, f: &mut Frame, area: Rect, reg: &Registry) {
        let block = Block::default().borders(Borders::ALL).title(" Inspector ");
        let inner = block.inner(area);
        f.render_widget(block, area);
        self.inspector_rect = Some(inner);
        let Some(sel_id) = self.graph_selected.clone() else {
            f.render_widget(Paragraph::new("Click (or Tab to) an agent node.\n\nP pause · S stop · W wake · A archive\nButtons below act on the selected agent."), inner);
            return;
        };
        let mut lines: Vec<Line> = Vec::new();
        let labels: Vec<(GraphAction, &'static str)>;
        if let Some(gid) = sel_id.strip_prefix("group:") {
            let Some(g) = reg.groups.get(gid).cloned() else {
                f.render_widget(Paragraph::new("Selected group no longer exists."), inner);
                return;
            };
            lines.push(Line::from(format!("group {} ({})", g.id, g.state.label())));
            lines.push(Line::from(format!("parent agent: {}", g.parent_agent)));
            lines.push(Line::from(format!("state: {}", g.state.label())));
            lines.push(Line::from(format!(
                "monitor: {}",
                g.monitor.as_deref().unwrap_or("-")
            )));
            lines.push(Line::from(format!(
                "peers: {}",
                if g.peers.is_empty() {
                    "-".to_string()
                } else {
                    g.peers.join(", ")
                }
            )));
            lines.push(Line::from(format!(
                "disjoint: {}",
                if g.disjoint_paths.is_empty() {
                    "-".to_string()
                } else {
                    g.disjoint_paths.join(", ")
                }
            )));
            lines.push(Line::from(format!(
                "worktree isolated: {}",
                g.worktree_isolated
            )));
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                "task:",
                Style::default().add_modifier(Modifier::BOLD),
            )));
            for l in g.task.lines() {
                lines.push(Line::from(format!("  {l}")));
            }
            labels = vec![
                (GraphAction::GroupStop, "[Stop group]"),
                (GraphAction::GroupArchive, "[Archive group]"),
                (GraphAction::GroupRun, "[Resume]"),
            ];
        } else {
            let Some(a) = reg.agents.get(&sel_id).cloned() else {
                f.render_widget(Paragraph::new("Click (or Tab to) an agent node.\n\nP pause · S stop · W wake · A archive\nButtons below act on the selected agent."), inner);
                return;
            };
            lines.push(Line::from(format!("{} ({})", a.id, a.title)));
            lines.push(Line::from(format!(
                "level {} · parent {} · group {}",
                a.level,
                a.parent.as_deref().unwrap_or("-"),
                a.job_group.as_deref().unwrap_or("-")
            )));
            lines.push(Line::from(format!("status: {}", a.status.label())));
            lines.push(Line::from(format!("monitor: {}", a.is_monitor)));
            lines.push(Line::from(format!("cwd: {}", a.cwd)));
            if let Some(w) = &a.worktree {
                lines.push(Line::from(format!("worktree: {w}")));
            }
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                "task:",
                Style::default().add_modifier(Modifier::BOLD),
            )));
            for l in a.task.lines() {
                lines.push(Line::from(format!("  {l}")));
            }
            if let Some(note) = &a.wake_note {
                lines.push(Line::from(""));
                lines.push(Line::from(Span::styled(
                    note.clone(),
                    Style::default().fg(Color::Yellow),
                )));
            }
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                "live notebook tail:",
                Style::default().add_modifier(Modifier::BOLD),
            )));
            let agent_changed = self
                .inspector_cache
                .as_ref()
                .map(|c| c.0 != a.id)
                .unwrap_or(false);
            if agent_changed {
                self.inspector_scroll = 0;
            }
            if inspector_cache_stale(&self.inspector_cache, &a.id, self.tick) {
                let mut text = String::new();
                if let Some(nb) = Notebook::load_existing(&a.id, &notebook_root()) {
                    text = nb.last_cells_text(12);
                }
                self.inspector_cache = Some((a.id.clone(), self.tick, text));
            }
            let cached = self
                .inspector_cache
                .as_ref()
                .map(|c| c.2.clone())
                .unwrap_or_default();
            for l in cached.lines().take(28) {
                lines.push(Line::from(format!("  {}", crate::config::truncate(l, 90))));
            }
            if let Some(buf) = self.live_buffers.get(&a.id).cloned() {
                if !buf.is_empty() {
                    lines.push(Line::from(""));
                    lines.push(Line::from(Span::styled(
                        "live stream (Wake):",
                        Style::default().add_modifier(Modifier::BOLD),
                    )));
                    for l in buf.lines().take(28) {
                        lines.push(Line::from(format!("  {}", crate::config::truncate(l, 90))));
                    }
                }
            }
            labels = vec![
                (GraphAction::Pause, "[Pause P]"),
                (GraphAction::Stop, "[Stop S]"),
                (GraphAction::Wake, "[Wake W]"),
                (GraphAction::Archive, "[Archive A]"),
            ];
        }
        // buttons (mouse clickable) at bottom rows of inner area
        let two_row = inner.width < 42;
        let rows: u16 = if two_row { 2 } else { 1 };
        let btn_top = inner.y + inner.height.saturating_sub(rows);
        let mut button_lines: Vec<(u16, Line)> = Vec::new();
        if two_row {
            for (row_idx, chunk) in labels.chunks(2).enumerate() {
                let ry = btn_top + row_idx as u16;
                let mut bx = inner.x;
                let mut spans: Vec<Span> = Vec::new();
                for (action, label) in chunk {
                    let w = label.chars().count() as u16 + 1;
                    if bx + w <= inner.x + inner.width {
                        self.button_rects.push((
                            Rect {
                                x: bx,
                                y: ry,
                                width: w,
                                height: 1,
                            },
                            *action,
                        ));
                    }
                    spans.push(Span::styled(
                        format!("{label} "),
                        Style::default()
                            .fg(Color::Green)
                            .add_modifier(Modifier::BOLD),
                    ));
                    bx += w;
                }
                button_lines.push((ry, Line::from(spans)));
            }
        } else {
            let mut bx = inner.x;
            let mut spans: Vec<Span> = Vec::new();
            for (action, label) in &labels {
                let w = label.chars().count() as u16 + 1;
                if bx + w <= inner.x + inner.width {
                    self.button_rects.push((
                        Rect {
                            x: bx,
                            y: btn_top,
                            width: w,
                            height: 1,
                        },
                        *action,
                    ));
                }
                spans.push(Span::styled(
                    format!("{label} "),
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::BOLD),
                ));
                bx += w;
            }
            button_lines.push((btn_top, Line::from(spans)));
        }
        let text_area = Rect {
            height: inner.height.saturating_sub(rows),
            ..inner
        };
        f.render_widget(
            Paragraph::new(lines).scroll((self.inspector_scroll, 0)),
            text_area,
        );
        for (ry, line) in button_lines {
            if ry >= inner.y && ry < inner.y + inner.height {
                f.render_widget(
                    Paragraph::new(line),
                    Rect {
                        y: ry,
                        height: 1,
                        ..inner
                    },
                );
            }
        }
    }
}

/// Pure graph layout: level rows, x spread by index within level. Unit-tested.
pub fn graph_positions(reg: &Registry) -> HashMap<String, (i32, i32)> {
    let mut by_level: HashMap<u32, Vec<String>> = HashMap::new();
    for a in reg.agents.values() {
        by_level.entry(a.level).or_default().push(a.id.clone());
    }
    let mut out = HashMap::new();
    for (level, mut ids) in by_level {
        ids.sort();
        let n = ids.len() as i32;
        for (i, id) in ids.iter().enumerate() {
            let x = (i as i32 - n / 2) * 24;
            let y = level as i32 * 7;
            out.insert(id.clone(), (x, y));
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphNodeKind {
    Agent,
    Group,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphNode {
    pub id: String,
    pub kind: GraphNodeKind,
    pub level: u32,
    pub x: i32,
    pub y: i32,
    pub parent: Option<String>,
}

/// Layout including virtual job-group nodes (`group:<gid>` at
/// parent_level+1, x centered over monitor+peers). Pure — unit-tested.
pub fn graph_layout(reg: &Registry) -> Vec<GraphNode> {
    let mut agents: Vec<&crate::agent::AgentState> = reg.agents.values().collect();
    agents.sort_by(|a, b| {
        a.level
            .cmp(&b.level)
            .then_with(|| a.parent.cmp(&b.parent))
            .then_with(|| a.id.cmp(&b.id))
    });
    let mut level_counts: HashMap<u32, i32> = HashMap::new();
    for a in &agents {
        *level_counts.entry(a.level).or_insert(0) += 1;
    }
    let mut level_seen: HashMap<u32, i32> = HashMap::new();
    let mut nodes: Vec<GraphNode> = Vec::new();
    let mut agent_x: HashMap<String, i32> = HashMap::new();
    let mut agent_level: HashMap<String, u32> = HashMap::new();
    for a in agents {
        let n = level_counts[&a.level];
        let idx = level_seen.entry(a.level).or_insert(0);
        let x = (*idx - n / 2) * 24;
        *idx += 1;
        let y = a.level as i32 * 7;
        agent_x.insert(a.id.clone(), x);
        agent_level.insert(a.id.clone(), a.level);
        nodes.push(GraphNode {
            id: a.id.clone(),
            kind: GraphNodeKind::Agent,
            level: a.level,
            x,
            y,
            parent: a.parent.clone(),
        });
    }
    let mut groups: Vec<&crate::agent::JobGroup> = reg.groups.values().collect();
    groups.sort_by(|a, b| a.id.cmp(&b.id));
    for g in groups {
        let parent_level = agent_level.get(&g.parent_agent).copied().unwrap_or(0);
        let level = parent_level + 1;
        let mut members: Vec<String> = Vec::new();
        if let Some(m) = &g.monitor {
            members.push(m.clone());
        }
        members.extend(g.peers.iter().cloned());
        let xs: Vec<i32> = members
            .iter()
            .filter_map(|id| agent_x.get(id).copied())
            .collect();
        // Centered over members (mean x) but drawn half a row ABOVE them
        // (y = level*7 - 4, in the gap between parent row and member row):
        // same-row placement overlapped the middle peer's box, and
        // left-of-members placement pushed single-peer groups offscreen.
        let x = if xs.is_empty() {
            0
        } else {
            xs.iter().sum::<i32>() / xs.len() as i32
        };
        nodes.push(GraphNode {
            id: format!("group:{}", g.id),
            kind: GraphNodeKind::Group,
            level,
            x,
            y: level as i32 * 7 - 4,
            parent: Some(g.parent_agent.clone()),
        });
    }
    nodes.sort_by(|a, b| {
        a.level
            .cmp(&b.level)
            .then_with(|| a.x.cmp(&b.x))
            .then_with(|| a.id.cmp(&b.id))
    });
    nodes
}

fn cap_tail(s: &mut String, max_chars: usize) {
    let count = s.chars().count();
    if count > max_chars {
        let skip = count - max_chars;
        let byte_idx = s
            .char_indices()
            .nth(skip)
            .map(|(i, _)| i)
            .unwrap_or(s.len());
        s.drain(..byte_idx);
    }
}

fn input_viewport(input: &str, cursor: usize, width: usize) -> (String, usize) {
    let chars: Vec<char> = input.chars().collect();
    let cursor = cursor.min(chars.len());
    if width == 0 {
        return (String::new(), 0);
    }
    if chars.len() <= width {
        return (input.to_string(), cursor);
    }
    let mut start = cursor.saturating_sub(width.saturating_sub(1));
    if start + width > chars.len() {
        start = chars.len() - width;
    }
    if cursor < start {
        start = cursor;
    }
    let slice: String = chars[start..start + width].iter().collect();
    (slice, cursor - start)
}

fn scroll_offset_for(active_pos: usize, offset: usize, capacity: usize, count: usize) -> usize {
    if count == 0 {
        return 0;
    }
    if capacity == 0 {
        return active_pos.min(count - 1);
    }
    let mut off = offset.min(count - 1);
    let active = active_pos.min(count - 1);
    if active < off {
        off = active;
    }
    if active >= off + capacity {
        off = active + 1 - capacity;
    }
    off.min(count.saturating_sub(capacity))
}

fn tab_offset_for(active_pos: usize, offset: usize, widths: &[u16], avail: u16) -> usize {
    if widths.is_empty() {
        return 0;
    }
    let mut off = offset.min(widths.len() - 1);
    let active = active_pos.min(widths.len() - 1);
    if active < off {
        off = active;
    }
    while off < active {
        let sum: u32 = widths[off..=active].iter().map(|w| *w as u32).sum();
        if sum <= avail as u32 {
            break;
        }
        off += 1;
    }
    off
}

fn inspector_cache_stale(cache: &Option<(String, u64, String)>, agent_id: &str, tick: u64) -> bool {
    match cache {
        None => true,
        Some((id, t, _)) => id != agent_id || tick.saturating_sub(*t) >= 10,
    }
}

fn sorted_chat_id(chats: &[ChatSession], n: usize) -> Option<String> {
    if n == 0 {
        return None;
    }
    let order = sorted_chat_indices(chats);
    order.get(n - 1).map(|&i| chats[i].id.clone())
}

fn truncate(s: &str, max: usize) -> String {
    crate::config::truncate(s, max)
        .lines()
        .next()
        .unwrap_or("")
        .to_string()
}
fn truncate_title(s: &str) -> String {
    let one = s.lines().next().unwrap_or(s);
    crate::config::truncate(one, 32)
}
fn mask(s: &str) -> String {
    if s.is_empty() {
        "(paste here — typed/pasted key is masked)".to_string()
    } else {
        format!(
            "{} ({} chars)",
            "•".repeat(s.chars().count().min(24)),
            s.chars().count()
        )
    }
}
fn sorted_chat_indices(chats: &[ChatSession]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..chats.len()).collect();
    idx.sort_by_key(|&i| (std::cmp::Reverse(chats[i].pinned), i));
    idx
}
fn rect_contains(r: Rect, x: u16, y: u16) -> bool {
    x >= r.x && x < r.x + r.width && y >= r.y && y < r.y + r.height
}
fn centered(area: Rect, pct_x: u16, pct_y: u16) -> Rect {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - pct_y) / 2),
            Constraint::Percentage(pct_y),
            Constraint::Percentage((100 - pct_y) / 2),
        ])
        .split(area);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - pct_x) / 2),
            Constraint::Percentage(pct_x),
            Constraint::Percentage((100 - pct_x) / 2),
        ])
        .split(rows[1])[1]
}
fn cl_chunks_x(area: Rect, v: i32, offset: i32) -> Option<u16> {
    let p = area.x as i32 + 2 + v + offset;
    if p >= area.x as i32 && p < (area.x + area.width) as i32 {
        Some(p as u16)
    } else {
        None
    }
}
fn cl_chunks_y(area: Rect, v: i32, offset: i32) -> Option<u16> {
    let p = area.y as i32 + 1 + v + offset;
    if p >= area.y as i32 && p < (area.y + area.height) as i32 {
        Some(p as u16)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn graph_layout_levels_and_spread() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let dir = std::env::temp_dir().join(format!("agent0-test-home-{}", std::process::id()));
            std::env::set_var("AGENT0_HOME", &dir);
        });
        let mut reg = Registry::default();
        let cwd = std::path::PathBuf::from("/tmp");
        let main = reg.create_main_agent(&cwd, "main");
        let (_g, _m, peers) = reg
            .create_job_group(&main, "t", &["a".into(), "b".into()], &[], false, &cwd)
            .unwrap();
        let pos = graph_positions(&reg);
        assert_eq!(pos[&main].1, 0);
        assert_eq!(pos[&peers[0]].1, 7);
        // peers spread apart on x
        assert_ne!(pos[&peers[0]].0, pos[&peers[1]].0);
    }
    #[test]
    fn mask_hides_key() {
        let m = mask("sk-secret123");
        assert!(!m.contains("secret"));
        assert!(m.contains("12 chars"));
    }
    #[test]
    fn sorted_chats_pinned_first() {
        let mk = |id: &str, pinned: bool| ChatSession {
            id: id.into(),
            title: id.into(),
            pinned,
            unread: false,
            running: false,
            messages: vec![],
            history: vec![],
            agent_id: "a".into(),
            provider_id: String::new(),
            model: String::new(),
            streaming: String::new(),
            last_usage: 0,
        };
        let chats = vec![mk("a", false), mk("b", true), mk("c", false)];
        let order = sorted_chat_indices(&chats);
        assert_eq!(order[0], 1);
    }
    #[test]
    fn alt_mapping_uses_sorted_order() {
        let mk = |id: &str, pinned: bool| ChatSession {
            id: id.into(),
            title: id.into(),
            pinned,
            unread: false,
            running: false,
            messages: vec![],
            history: vec![],
            agent_id: "a".into(),
            provider_id: String::new(),
            model: String::new(),
            streaming: String::new(),
            last_usage: 0,
        };
        let chats = vec![mk("a", false), mk("b", true), mk("c", false)];
        assert_eq!(sorted_chat_id(&chats, 1).as_deref(), Some("b"));
        assert_eq!(sorted_chat_id(&chats, 2).as_deref(), Some("a"));
        assert_eq!(sorted_chat_id(&chats, 3).as_deref(), Some("c"));
        assert_eq!(sorted_chat_id(&chats, 4), None);
        assert_eq!(sorted_chat_id(&chats, 0), None);
    }
    #[test]
    fn tab_offset_math() {
        let widths = vec![10u16, 10, 10, 10];
        assert_eq!(tab_offset_for(3, 0, &widths, 25), 2);
        assert_eq!(tab_offset_for(0, 3, &widths, 25), 0);
        assert_eq!(tab_offset_for(1, 0, &widths, 25), 0);
        assert_eq!(tab_offset_for(0, 0, &[], 25), 0);
    }
    #[test]
    fn scroll_offset_math() {
        assert_eq!(scroll_offset_for(5, 0, 3, 10), 3);
        assert_eq!(scroll_offset_for(0, 5, 3, 10), 0);
        assert_eq!(scroll_offset_for(9, 0, 3, 10), 7);
        assert_eq!(scroll_offset_for(1, 0, 3, 2), 0);
        assert_eq!(scroll_offset_for(0, 0, 3, 0), 0);
    }
    #[test]
    fn input_viewport_scrolled() {
        let (s, cur) = input_viewport("0123456789ABCDEF", 15, 5);
        assert_eq!(s, "BCDEF");
        assert_eq!(cur, 4);
        let (s, cur) = input_viewport("0123456789ABCDEF", 0, 5);
        assert_eq!(s, "01234");
        assert_eq!(cur, 0);
        let (s, cur) = input_viewport("abc", 2, 10);
        assert_eq!(s, "abc");
        assert_eq!(cur, 2);
    }
    #[test]
    fn inspector_cache_key_logic() {
        assert!(inspector_cache_stale(&None, "a", 0));
        let cache = Some(("a".to_string(), 10u64, "x".to_string()));
        assert!(!inspector_cache_stale(&cache, "a", 19));
        assert!(inspector_cache_stale(&cache, "a", 20));
        assert!(inspector_cache_stale(&cache, "b", 11));
    }
    #[test]
    fn cap_tail_keeps_tail() {
        let mut s = "abcdefghij".to_string();
        cap_tail(&mut s, 4);
        assert_eq!(s, "ghij");
        cap_tail(&mut s, 10);
        assert_eq!(s, "ghij");
    }
    #[test]
    fn graph_layout_has_group_node() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let dir = std::env::temp_dir().join(format!("agent0-test-home-{}", std::process::id()));
            std::env::set_var("AGENT0_HOME", &dir);
        });
        let mut reg = Registry::default();
        let cwd = std::path::PathBuf::from("/tmp");
        let main = reg.create_main_agent(&cwd, "main");
        let (gid, monitor, peers) = reg
            .create_job_group(&main, "t", &["a".into(), "b".into()], &[], false, &cwd)
            .unwrap();
        let layout = graph_layout(&reg);
        let gnode = layout
            .iter()
            .find(|n| n.id == format!("group:{gid}"))
            .expect("group node");
        assert_eq!(gnode.kind, GraphNodeKind::Group);
        assert_eq!(gnode.level, 1);
        assert_eq!(gnode.parent.as_deref(), Some(main.as_str()));
        let mut member_ids = peers.clone();
        if let Some(m) = &monitor {
            member_ids.push(m.clone());
        }
        let xs: Vec<i32> = member_ids
            .iter()
            .map(|id| layout.iter().find(|n| n.id == *id).unwrap().x)
            .collect();
        let (min_x, _max_x) = (*xs.iter().min().unwrap(), *xs.iter().max().unwrap());
        // Group node centered over members, drawn half a row above them.
        assert!(gnode.x >= min_x && gnode.x <= *xs.iter().max().unwrap());
        assert_eq!(gnode.y, gnode.level as i32 * 7 - 4);
        assert_eq!(layout.first().unwrap().id, main);
    }
}
