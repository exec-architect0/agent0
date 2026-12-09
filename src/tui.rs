//! Interactive TUI (ratatui + crossterm, mouse capture).
//!
//! "Quiet Ember" design language: whitespace before borders, one ember accent
//! for active/interactive things, status colors only for status, content that
//! wraps, and status/keys in one place. Chat line layout:
//! tabs (1) / main (min 0) / input (2) / status (1).
//!
//! Features: multi-chat sidebar (collapsible, pinned/recents, inline rename,
//! context menu), `/` autocomplete, Ctrl+P command palette, searchable model
//! picker with pricing, per-chat interrupt channels, `/compact` (+ Alt+C),
//! dead-simple provider setup modal (paste key, discover, pick), and a
//! per-chat agent graph with a node popup (log / notebook / actions).

use crate::agent::{notebook_root, AgentStatus, JobGroupState, Registry, Runner};
use crate::commands::{self, CommandEntry, CommandKind, PickerKind};
use crate::config::{discover_models_info, presets, Config, ModelInfo, Preset, PriceKind};
use crate::notebook::Notebook;
use crate::provider::ChatMessage;
use crate::theme::{self, Palette};
use crate::ui_graph::{self, EdgeKind, GraphRole, LaidOutNode, SubtreeEntry};
use anyhow::Result;
use crossterm::event::{
    self, Event, KeyCode, KeyEventKind, KeyModifiers, MouseButton, MouseEventKind,
};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Paragraph};
use ratatui::{Frame, Terminal};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Stdout;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, watch, Mutex};

/// Slow, non-braille spinner. The event loop ticks at ~10 Hz; `/3` keeps it
/// under 8 fps and it is only drawn while something is actually running.
const SPINNER: [&str; 4] = ["|", "/", "-", "\\"];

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
    /// Hidden from the sidebar but preserved in chats.json.
    #[serde(default)]
    pub archived: bool,
    /// Hidden from agent actions (informational lock only).
    #[serde(default)]
    pub locked: bool,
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

#[derive(Debug, Clone, Copy, PartialEq)]
enum PopupTab {
    Log,
    Notebook,
    Actions,
}

#[derive(Debug, Clone, Copy)]
enum PopupAction {
    Pin,
    Rename,
    Share,
    Lock,
    MoveToProject,
    Archive,
    Delete,
}

struct ChatMenu {
    chat_id: String,
    selected: usize,
}

struct CmdOverlay {
    query: String,
    selected: usize,
    matches: Vec<usize>,
}

struct PaletteState {
    query: String,
    selected: usize,
    matches: Vec<usize>,
}

struct PickerState {
    title: String,
    options: Vec<String>,
    selected: usize,
    kind: PickerAction,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum PickerAction {
    Effort,
    Agents,
}

#[derive(Clone)]
struct ProviderModal {
    preset_idx: usize,
    field: usize, // 0 api_key, 1 base_url, 2 model
    api_key: String,
    base_url: String,
    model: String,
    stage: ModalStage,
    discovered: Vec<ModelInfo>,
    discovered_idx: usize, // selected position inside `visible`
    filter: String,
    visible: Vec<usize>, // indices into `discovered`
    list_offset: usize,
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
            filter: String::new(),
            visible: vec![],
            list_offset: 0,
            msg: String::new(),
            discover_failed: false,
            seq: 0,
        }
    }

    fn preset(&self) -> Preset {
        let ps = presets();
        ps[self.preset_idx.min(ps.len() - 1)].clone()
    }

    /// Recompute the filtered/visible model list and keep the selection valid.
    fn rebuild_visible(&mut self) {
        let q = self.filter.trim().to_lowercase();
        self.visible = self
            .discovered
            .iter()
            .enumerate()
            .filter(|(_, m)| {
                if q.is_empty() {
                    return true;
                }
                m.name.to_lowercase().contains(&q)
                    || m.id.to_lowercase().contains(&q)
                    || m.provider.to_lowercase().contains(&q)
                    || m.description.to_lowercase().contains(&q)
            })
            .map(|(i, _)| i)
            .collect();
        if self.discovered_idx >= self.visible.len() {
            self.discovered_idx = self.visible.len().saturating_sub(1);
        }
        let max_off = self.visible.len().saturating_sub(1);
        self.list_offset = self.list_offset.min(max_off);
    }

    fn selected_model(&self) -> Option<&ModelInfo> {
        self.visible
            .get(self.discovered_idx)
            .and_then(|i| self.discovered.get(*i))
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
        models: Result<Vec<ModelInfo>>,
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

/// Clickable action attached to an assistant message's action strip.
#[derive(Clone, Copy, PartialEq, Debug)]
enum MsgAction {
    Retry,
    Copy,
}

/// Clickable action in a mouse-first footer. Footers always lead with these
/// chips; key hints are a muted second-class citizen on the same line.
#[derive(Clone, Copy, PartialEq, Debug)]
enum FooterAction {
    ChoosePreset,
    Discover,
    SaveDefault,
    SignIn,
    Cancel,
    SelectModel,
    Back,
    Run,
    Close,
    Insert,
    Dismiss,
    ApplyPicker,
    ZoomIn,
    ZoomOut,
    Fit,
    GraphBack,
    GraphPause,
    GraphStop,
    GraphWake,
    GraphArchive,
}

/// Rendered message transcript cache. Rebuild only when the chat changes.
struct MsgCache {
    key: (String, usize, usize, usize, usize),
    lines: Vec<Line<'static>>,
    /// (line index of action strip, index into `ChatSession::messages`).
    assistant_actions: Vec<(usize, usize)>,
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
    graph_zoom: u8,
    /// Recompute the viewport-centered default offset on the next graph draw.
    graph_center_pending: bool,
    graph_selected: Option<String>,
    graph_last_mouse: Option<(u16, u16)>,
    popup_open: bool,
    popup_tab: PopupTab,
    popup_scroll: u16,
    popup_rect: Option<Rect>,
    node_cache: Option<(String, u64, String)>,
    // command UI
    cmds: Vec<CommandEntry>,
    cmd_overlay: Option<CmdOverlay>,
    palette: Option<PaletteState>,
    picker: Option<PickerState>,
    // sidebar interaction
    rename_chat_id: Option<String>,
    rename_buffer: String,
    chat_menu: Option<ChatMenu>,
    menu_anchor: Option<Rect>,
    // misc state
    debug: bool,
    pending_scratch: bool,
    msg_cache: Option<MsgCache>,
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
    tab_scroll_rects: Vec<(Rect, i32)>,
    sidebar_rects: Vec<(Rect, String)>,
    sidebar_nav_rects: Vec<(Rect, &'static str)>,
    new_chat_rect: Option<Rect>,
    collapse_rect: Option<Rect>,
    input_rect: Option<Rect>,
    node_rects: Vec<(Rect, String)>,
    button_rects: Vec<(Rect, GraphAction)>,
    popup_tab_rects: Vec<(Rect, PopupTab)>,
    cmd_rects: Vec<(Rect, usize)>,
    palette_rects: Vec<(Rect, usize)>,
    picker_rects: Vec<(Rect, usize)>,
    menu_rects: Vec<(Rect, usize)>,
    modal_preset_rects: Vec<(usize, Rect)>,
    modal_button_rects: Vec<(Rect, String)>,
    modal_configured_rects: Vec<(String, Rect)>,
    modal_field_rects: Vec<(usize, Rect)>,
    modal_model_rects: Vec<(usize, Rect)>, // visible positions
    last_model_click: Option<(usize, std::time::Instant)>,
    // click targets for the message view / empty state / status strip
    msg_action_rects: Vec<(Rect, MsgAction)>,
    empty_ask_rect: Option<Rect>,
    empty_new_rect: Option<Rect>,
    status_action_rects: Vec<(Rect, &'static str)>,
    sidebar_more_rect: Option<(Rect, String)>,
    /// Footer chips recorded by the most recent draw, in screen coordinates.
    footer_rects: Vec<(Rect, FooterAction)>,
    should_quit: bool,
    cwd: std::path::PathBuf,
    reg_cache: Option<(Registry, u64)>,
    tab_offset: usize,
    sidebar_offset: usize,
    status_set_tick: u64,
    history_idx: Option<usize>,
    history_draft: String,
    live_buffers: HashMap<String, String>,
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
        let cmds = commands::all_commands(&cwd);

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
            graph_zoom: 1,
            graph_center_pending: true,
            graph_selected: None,
            graph_last_mouse: None,
            popup_open: false,
            popup_tab: PopupTab::Log,
            popup_scroll: 0,
            popup_rect: None,
            node_cache: None,
            cmds,
            cmd_overlay: None,
            palette: None,
            picker: None,
            rename_chat_id: None,
            rename_buffer: String::new(),
            chat_menu: None,
            menu_anchor: None,
            debug: false,
            pending_scratch: false,
            msg_cache: None,
            registry,
            board,
            chat_interrupts: HashMap::new(),
            watchdog_tx,
            tx,
            rx,
            runtime_handle: handle,
            tab_rects: vec![],
            tab_scroll_rects: vec![],
            sidebar_rects: vec![],
            sidebar_nav_rects: vec![],
            new_chat_rect: None,
            collapse_rect: None,
            input_rect: None,
            node_rects: vec![],
            button_rects: vec![],
            popup_tab_rects: vec![],
            cmd_rects: vec![],
            palette_rects: vec![],
            picker_rects: vec![],
            menu_rects: vec![],
            modal_preset_rects: vec![],
            modal_button_rects: vec![],
            modal_configured_rects: vec![],
            modal_field_rects: vec![],
            modal_model_rects: vec![],
            last_model_click: None,
            msg_action_rects: vec![],
            empty_ask_rect: None,
            empty_new_rect: None,
            status_action_rects: vec![],
            sidebar_more_rect: None,
            footer_rects: vec![],
            should_quit: false,
            cwd,
            reg_cache: None,
            tab_offset: 0,
            sidebar_offset: 0,
            status_set_tick: 0,
            history_idx: None,
            history_draft: String::new(),
            live_buffers: HashMap::new(),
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
            app.modal.msg = "No provider configured yet - choose a provider to continue.".into();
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
    fn visible_chats(&self) -> Vec<usize> {
        (0..self.chats.len())
            .filter(|&i| !self.chats[i].archived)
            .collect()
    }

    fn set_status(&mut self, msg: impl Into<String>) {
        self.status = msg.into();
        self.status_set_tick = self.tick;
    }

    fn add_system(&mut self, text: impl Into<String>) {
        self.active_mut().messages.push(DisplayMsg {
            role: "system".into(),
            text: text.into(),
        });
        self.save_chats();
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
        self.scroll = 0;
        self.msg_cache = None;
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

    fn close_chat(&mut self, chat_id: &str) {
        self.signal_interrupt(chat_id, true);
        self.chat_interrupts.remove(chat_id);
        if let Some(i) = self.chats.iter().position(|c| c.id == chat_id) {
            self.chats.remove(i);
        }
        if self.chats.is_empty() {
            self.new_chat_inner("Main chat");
        } else if self.active_id == chat_id {
            let next = self.chats[0].id.clone();
            self.activate_chat(&next);
        }
        self.save_chats();
    }

    /// Destructive menu action: interrupt, drop the chat, persist. The menu
    /// rect for this row is recorded in `menu_rects` by `draw_chat_menu`.
    fn delete_chat(&mut self, chat_id: &str) {
        self.close_chat(chat_id);
        self.set_status("chat deleted");
    }

    fn archive_chat(&mut self, chat_id: &str) {
        if let Some(c) = self.chats.iter_mut().find(|c| c.id == chat_id) {
            c.archived = true;
            c.pinned = false;
            c.unread = false;
        }
        if self.active_id == chat_id {
            let next = self
                .chats
                .iter()
                .find(|c| !c.archived)
                .map(|c| c.id.clone());
            if let Some(id) = next {
                self.activate_chat(&id);
            }
        }
        self.save_chats();
        self.set_status("chat archived — /resume restores it");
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
        self.cmd_overlay = None;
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
            messages: vec![DisplayMsg {
                role: "system".into(),
                text: "New chat. Ask anything, or type / for commands.".into(),
            }],
            history: vec![],
            agent_id: agent_id.clone(),
            provider_id: prov.as_ref().map(|p| p.id.clone()).unwrap_or_default(),
            model: prov.as_ref().map(|p| p.model.clone()).unwrap_or_default(),
            streaming: String::new(),
            last_usage: 0,
            archived: false,
            locked: false,
        };
        self.chats.push(chat);
        self.active_id = id.clone();
        self.msg_cache = None;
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

    /// Base system prompt plus the configured reasoning/thinking controls.
    fn system_prompt(&self) -> String {
        let base = crate::agent::build_system_prompt(&self.cwd);
        format!(
            "{}\n\n[Reasoning effort: {}; extended thinking: {}]",
            base, self.config.effort, self.config.reasoning
        )
    }

    fn start_turn(&mut self, prompt: String, echo: bool) -> bool {
        let chat = self.active().clone();
        if chat.running {
            self.set_status("chat is running — Ctrl-C to hard-interrupt");
            return false;
        }
        let Some(provider) = self.provider_for_chat(&chat) else {
            self.provider_open = true;
            self.modal.stage = ModalStage::Presets;
            self.modal.msg = "No provider configured yet - choose a provider to continue.".into();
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
        let scratch = !echo;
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
        // Scratch turns must not pollute the main transcript's history.
        self.pending_scratch = scratch;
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

    // ---------------- Commands ----------------

    /// Recompute slash autocomplete from the current input line.
    fn refresh_cmd_overlay(&mut self) {
        if self.input.starts_with('/') && !self.input.contains(char::is_whitespace) {
            let query: String = self.input.chars().skip(1).collect();
            let matches = commands::filter(&self.cmds, &query);
            self.cmd_overlay = Some(CmdOverlay {
                query,
                selected: 0,
                matches,
            });
        } else {
            self.cmd_overlay = None;
        }
    }

    fn open_palette(&mut self, query: impl Into<String>) {
        let query = query.into();
        let matches = commands::filter(&self.cmds, &query);
        self.palette = Some(PaletteState {
            query,
            selected: 0,
            matches,
        });
        self.cmd_overlay = None;
    }

    fn open_models(&mut self) {
        self.provider_open = true;
        if !self.modal.discovered.is_empty() {
            self.modal.stage = ModalStage::Models;
            self.modal.rebuild_visible();
            return;
        }
        let Some(prov) = self.config.active() else {
            self.modal.stage = ModalStage::Presets;
            self.modal.msg = "No provider configured yet - choose a provider to continue.".into();
            return;
        };
        self.modal.preset_idx = presets().iter().position(|p| p.id == prov.id).unwrap_or(0);
        self.modal.model = self.config.active_model.clone();
        self.modal.base_url.clear();
        self.modal.seq += 1;
        self.modal.stage = ModalStage::Working;
        self.modal.msg = format!("Discovering models from {}...", prov.base_url);
        let snapshot = self.modal.clone();
        let tx = self.tx.clone();
        self.runtime_handle.spawn(async move {
            let models = discover_models_info(&prov).await;
            let _ = tx.send(AppEvent::Discovered {
                models,
                modal_snapshot: snapshot,
            });
        });
    }

    fn open_provider(&mut self) {
        self.provider_open = true;
        self.modal.stage = ModalStage::Presets;
        self.modal.msg = if self.config.has_usable_provider() {
            String::new()
        } else {
            "No provider configured yet - choose a provider to continue.".into()
        };
    }

    /// True when accepting a command should leave an argument prompt in the input.
    fn command_needs_arg(cmd: &CommandEntry) -> bool {
        cmd.hint.contains('<') || matches!(cmd.kind, CommandKind::Template | CommandKind::ModelTurn)
    }

    /// Accept a command from autocomplete or the palette.
    fn accept_command(&mut self, idx: usize, from_input: bool) {
        let Some(cmd) = self.cmds.get(idx).cloned() else {
            return;
        };
        let args = if from_input {
            self.input
                .split_whitespace()
                .skip(1)
                .collect::<Vec<_>>()
                .join(" ")
        } else {
            String::new()
        };
        let needs_arg = Self::command_needs_arg(&cmd);
        self.cmd_overlay = None;
        self.palette = None;
        self.picker = None;
        if needs_arg {
            self.input = format!("/{} ", cmd.name);
            self.cursor = theme::char_len(&self.input);
            self.history_idx = None;
            self.refresh_cmd_overlay();
            return;
        }
        self.consume_input();
        self.dispatch_command(cmd, &args);
    }

    fn submit_input(&mut self) {
        let raw = self.input.trim().to_string();
        if raw.is_empty() {
            return;
        }
        self.input_history.push(raw.clone());
        self.history_idx = None;
        self.history_draft.clear();

        if let Some(token) = raw.strip_prefix('/') {
            let name = token.split_whitespace().next().unwrap_or("");
            let Some(idx) = commands::resolve(&self.cmds, name) else {
                self.set_status(format!("Unknown command /{name} — press / for the list"));
                self.consume_input();
                return;
            };
            let cmd = self.cmds[idx].clone();
            let args = token
                .split_whitespace()
                .skip(1)
                .collect::<Vec<_>>()
                .join(" ");
            self.consume_input();
            self.dispatch_command(cmd, &args);
            return;
        }
        if self.start_turn(raw, true) {
            self.consume_input();
        }
    }

    #[allow(clippy::too_many_lines)]
    fn dispatch_command(&mut self, cmd: CommandEntry, args: &str) {
        let id = cmd.id;
        match id {
            // Session
            "new" => {
                self.new_chat_inner("New chat");
                self.set_status("new chat");
            }
            "clear" => {
                let c = self.active_mut();
                c.messages.clear();
                c.history.clear();
                c.streaming.clear();
                c.running = false;
                c.messages.push(DisplayMsg { role: "system".into(), text: "Context cleared (notebook + raw log preserved on disk; use notebook tools to revisit).".into() });
                self.msg_cache = None;
                self.save_chats();
            }
            "compact" | "compress" => self.start_compaction(),
            "rename" => {
                if args.trim().is_empty() {
                    self.rename_chat_id = Some(self.active_id.clone());
                    self.rename_buffer = self.active().title.clone();
                    self.set_status("rename: type title · Enter saves · Esc cancels");
                } else {
                    let title = truncate_title(args);
                    self.active_mut().title = title.clone();
                    self.save_chats();
                    self.set_status(format!("renamed to {title}"));
                }
            }
            "pin" => {
                let active = self.active_id.clone();
                self.toggle_pin(&active);
            }
            "archive" => {
                let active = self.active_id.clone();
                self.archive_chat(&active);
            }
            "status" => {
                let c = self.active();
                let prov = if c.provider_id.is_empty() {
                    self.config.active_provider.clone()
                } else {
                    c.provider_id.clone()
                };
                let model = if c.model.is_empty() {
                    self.config.active_model.clone()
                } else {
                    c.model.clone()
                };
                let segment = provider_model_segment(&self.config, &prov, &model);
                self.add_system(format!(
                    "chat {} · agent {} · {} · {} · ctx {} tokens · pinned={} · archived={}",
                    c.title,
                    c.agent_id,
                    segment,
                    if c.running { "running" } else { "idle" },
                    c.last_usage,
                    c.pinned,
                    c.archived
                ));
            }
            "resume" => {
                let target = if args.trim().is_empty() {
                    self.chats.iter().find(|c| c.archived).map(|c| c.id.clone())
                } else {
                    self.chats
                        .iter()
                        .find(|c| {
                            c.id == args
                                || c.id.starts_with(args)
                                || c.title.eq_ignore_ascii_case(args.trim())
                        })
                        .map(|c| c.id.clone())
                };
                match target {
                    Some(id) => {
                        if let Some(c) = self.chats.iter_mut().find(|c| c.id == id) {
                            c.archived = false;
                        }
                        self.activate_chat(&id);
                        self.set_status("chat resumed");
                    }
                    None => self.set_status("no archived chat to resume"),
                }
            }
            "export" => {
                let c = self.active();
                let mut out = format!("# {}\n\n", c.title);
                for m in &c.messages {
                    out.push_str(&format!("## {}\n\n{}\n\n", m.role, m.text));
                }
                let path = crate::config::state_dir().join(format!("export-{}.md", c.id));
                match std::fs::write(&path, out) {
                    Ok(()) => self.set_status(format!("exported to {}", path.display())),
                    Err(e) => self.set_status(format!("export failed: {e}")),
                }
            }
            "rewind" => {
                let c = self.active_mut();
                let mut removed = 0usize;
                while let Some(last) = c.messages.pop() {
                    if last.role == "user" || last.role == "assistant" {
                        removed += 1;
                        if removed >= 2 {
                            break;
                        }
                    }
                }
                let target = c.history.iter().rposition(|m| m.role == "user");
                if let Some(i) = target {
                    c.history.truncate(i);
                }
                c.messages.push(DisplayMsg {
                    role: "system".into(),
                    text: "Rewound one turn (notebook + raw log preserved).".into(),
                });
                self.msg_cache = None;
                self.save_chats();
            }
            "history" => {
                let c = self.active();
                let recent: Vec<String> = c
                    .messages
                    .iter()
                    .filter(|m| m.role == "user")
                    .rev()
                    .take(10)
                    .map(|m| theme::truncate_silent(&m.text, 60))
                    .collect();
                self.add_system(if recent.is_empty() {
                    "No user turns yet.".to_string()
                } else {
                    format!("Recent turns:\n{}", recent.join("\n"))
                });
            }
            "quit" | "exit" => self.should_quit = true,

            // Model & provider
            "models" | "model" if args.trim().is_empty() => self.open_models(),
            "model" => {
                let name = args.trim().to_string();
                self.active_mut().model = name.clone();
                self.config.active_model = name.clone();
                let _ = self.config.save();
                self.set_status(format!("model -> {name}"));
            }
            "provider" | "providers" | "connect" => self.open_provider(),
            "disconnect" => {
                self.config.active_provider.clear();
                self.config.active_model.clear();
                let _ = self.config.save();
                self.add_system("Provider disconnected. Use /provider to reconnect.");
                self.set_status("provider disconnected");
            }
            "effort" => {
                let v = args.trim().to_ascii_lowercase();
                if ["low", "medium", "high", "xhigh", "max", "auto"].contains(&v.as_str()) {
                    self.config.effort = v.clone();
                    let _ = self.config.save();
                    self.set_status(format!("reasoning effort -> {v}"));
                } else {
                    self.picker = Some(PickerState {
                        title: "Reasoning effort".into(),
                        options: ["low", "medium", "high", "xhigh", "max", "auto"]
                            .iter()
                            .map(|s| (*s).to_string())
                            .collect(),
                        selected: 0,
                        kind: PickerAction::Effort,
                    });
                }
            }
            "reasoning" => {
                self.config.reasoning = !self.config.reasoning;
                let _ = self.config.save();
                self.set_status(format!(
                    "extended reasoning {}",
                    if self.config.reasoning { "on" } else { "off" }
                ));
            }
            "context" => {
                let c = self.active();
                let limit = self.config.context_limit_tokens.max(1);
                let pct = c.last_usage * 100 / limit;
                self.add_system(format!(
                    "Context: ~{} tokens ({pct}% of {}). Compacts at {}%.",
                    c.last_usage,
                    theme::shorten_context(limit as u64),
                    (self.config.watermark * 100.0) as usize
                ));
            }
            "profile" => {
                if args.trim().is_empty() {
                    let names: Vec<String> = self.config.profiles.keys().cloned().collect();
                    self.add_system(if names.is_empty() {
                        "No profiles configured.".into()
                    } else {
                        format!("Profiles: {}", names.join(", "))
                    });
                } else {
                    let name = args.trim();
                    let append = self
                        .config
                        .profiles
                        .get(name)
                        .map(|p| p.system_append.clone())
                        .unwrap_or_default();
                    match self.config.apply_profile(name) {
                        Ok(()) => {
                            let _ = self.config.save();
                            self.set_status(format!("profile {name} applied"));
                            let txt = if append.is_empty() {
                                format!("Profile '{name}' applied.")
                            } else {
                                format!("Profile '{name}' applied. System append: {append}")
                            };
                            self.add_system(txt);
                        }
                        Err(e) => self.set_status(format!("profile {name}: {e:#}")),
                    }
                }
            }

            // Context
            "btw" => {
                if args.trim().is_empty() {
                    self.set_status("usage: /btw <question>");
                } else {
                    self.add_system(format!("btw: {}", args.trim()));
                    self.start_turn(args.trim().to_string(), false);
                }
            }
            "cd" => {
                let raw = args.trim();
                let home = std::env::var("HOME").unwrap_or_else(|_| "/".into());
                let path = if raw.is_empty() || raw == "~" {
                    std::path::PathBuf::from(&home)
                } else if let Some(rest) = raw.strip_prefix("~/") {
                    std::path::PathBuf::from(&home).join(rest)
                } else {
                    std::path::PathBuf::from(raw)
                };
                if path.is_dir() {
                    self.cwd = path;
                    self.cmds = commands::all_commands(&self.cwd);
                    self.add_system(format!("Working directory: {}", self.cwd.display()));
                    self.set_status(format!("cwd -> {}", self.cwd.display()));
                } else {
                    self.set_status(format!("cd: no such directory: {raw}"));
                }
            }
            "debug" => {
                self.debug = !self.debug;
                self.set_status(format!("debug {}", if self.debug { "on" } else { "off" }));
            }
            "doctor" => self.add_system(
                "Environment diagnostics: run `agent0 doctor` in a terminal for the full report; `/status` and `/context` cover the in-app slice.",
            ),
            "plan" | "goals" | "goal" => self.add_system(if args.trim().is_empty() {
                "Plan mode / goal tracking is driven by the main agent; use a normal message to set a goal or ask for a plan."
            } else {
                args
            }),
            "notebook" => {
                let aid = self.active().agent_id.clone();
                let text = Notebook::load_existing(&aid, &notebook_root())
                    .map(|n| n.last_cells_text(10))
                    .unwrap_or_else(|| "No notebook yet for this chat.".into());
                self.add_system(format!("Notebook ({aid}):\n{text}"));
            }
            "raw" => {
                let aid = self.active().agent_id.clone();
                let path = Notebook::load_existing(&aid, &notebook_root())
                    .map(|n| n.raw_log_path())
                    .unwrap_or_else(|| notebook_root().join(&aid).join("raw_log.jsonl"));
                let mut text = std::fs::read_to_string(&path).unwrap_or_default();
                cap_tail(&mut text, 3000);
                self.add_system(if text.trim().is_empty() {
                    "Raw log is empty (appended by execution tools only).".into()
                } else {
                    format!("Raw log tail ({aid}):\n{text}")
                });
            }
            "diff" => {
                let out = std::process::Command::new("git")
                    .args(["diff", "--stat"])
                    .current_dir(&self.cwd)
                    .output();
                match out {
                    Ok(o) => {
                        let mut text = String::from_utf8_lossy(&o.stdout).into_owned();
                        if text.trim().is_empty() {
                            text = String::from_utf8_lossy(&o.stderr).into_owned();
                        }
                        self.add_system(if text.trim().is_empty() {
                            "No git diff in this directory.".into()
                        } else {
                            format!("git diff --stat:\n{text}")
                        });
                    }
                    Err(e) => self.add_system(format!("git diff unavailable: {e}")),
                }
            }
            "memory" => self.add_system(
                "Memory is file-backed (AGENTS.md / SYSTEM.md / CLAUDE.md + skills). Edit those files directly or ask the agent to do it.",
            ),
            "skills" => {
                let names: Vec<String> = crate::skills::discover_slash_commands(&self.cwd)
                    .into_iter()
                    .map(|(n, _)| n)
                    .collect();
                self.add_system(if names.is_empty() {
                    "No slash templates found. Add .md files under .agent0/commands/.".into()
                } else {
                    format!("Slash templates: {}", names.join(", "))
                });
            }

            // Agents
            "graph" => self.enter_graph(),
            "agents" => {
                let reg = self.graph_registry();
                let mut options: Vec<String> = reg.agents.keys().cloned().collect();
                options.sort();
                if options.is_empty() {
                    self.set_status("no agents yet — send a message first");
                } else {
                    self.picker = Some(PickerState {
                        title: "Agents".into(),
                        options,
                        selected: 0,
                        kind: PickerAction::Agents,
                    });
                }
            }
            "delegate" => {
                self.start_turn(args.to_string(), true);
            }
            "wake" | "pause" | "stop" => {
                let needle = args.trim();
                if needle.is_empty() {
                    self.set_status(format!("usage: /{id} <agent-id>"));
                } else {
                    let reg = self.graph_registry();
                    let found = reg
                        .agents
                        .keys()
                        .find(|k| k.as_str() == needle || k.starts_with(needle))
                        .cloned();
                    if let Some(agent_id) = found {
                        self.graph_selected = Some(agent_id);
                        self.graph_action(match id {
                            "wake" => GraphAction::Wake,
                            "pause" => GraphAction::Pause,
                            _ => GraphAction::Stop,
                        });
                        self.reg_cache = None;
                    } else {
                        self.set_status(format!("{id}: unknown agent {needle}"));
                    }
                }
            }
            "tasks" => {
                let reg = self.graph_registry();
                let mut rows: Vec<String> = reg
                    .agents
                    .iter()
                    .map(|(id, a)| {
                        format!(
                            "{} · {} · L{} · {}",
                            id,
                            theme::truncate_silent(&a.title, 32),
                            a.level,
                            a.status.label()
                        )
                    })
                    .collect();
                rows.sort();
                self.add_system(if rows.is_empty() {
                    "No delegated tasks yet.".into()
                } else {
                    format!("Agents:\n{}", rows.join("\n"))
                });
            }
            "commands" => self.open_palette(""),

            // Tools & skills
            "feedback" => self.add_system(format!(
                "Feedback noted locally: {}. Use `agent0 report` to file an issue upstream.",
                if args.trim().is_empty() {
                    "(empty)"
                } else {
                    args.trim()
                }
            )),
            "mcp" => self.add_system("MCP servers are configured in opencode.json / .mcp.json; run `agent0 mcp` to list discovered tools."),
            "lsp" => self.add_system("LSP diagnostics are requested per-file by execution tools; no pending diagnostics in the TUI."),
            "plugin" => self.add_system("Plugins are discovered from AGENTS.md / .agent0; use the sidebar Plugins action for the list."),
            "todo" => self.add_system("Todo state lives in the agent's canonical notebook; open /notebook or the node popup."),
            "schedule" => self.add_system("Scheduled tasks run via the built-in scheduler; inspect them with `agent0 run` tools."),
            "hooks" => self.add_system("Hooks are configured in .agent0/hooks; UserPromptSubmit and friends are evaluated on each turn."),
            "reload-skills" => {
                self.cmds = commands::all_commands(&self.cwd);
                self.set_status(format!("skills reloaded ({} commands)", self.cmds.len()));
            }

            // Help
            "help" | "keys" | "?" => self.view = View::Help,
            "version" => self.add_system(format!("agent0 {}", env!("CARGO_PKG_VERSION"))),
            _ => match cmd.kind {
                CommandKind::Template => {
                    if let Some(tmpl) = crate::skills::slash_command_template(&self.cwd, &cmd.name) {
                        let prompt = crate::skills::expand_slash_template(&tmpl, args);
                        self.start_turn(prompt, true);
                    } else {
                        self.set_status(format!("/{} template no longer exists", cmd.name));
                    }
                }
                CommandKind::ModelTurn => {
                    if args.trim().is_empty() {
                        self.set_status(format!("usage: /{} <text>", cmd.name));
                    } else {
                        self.start_turn(args.trim().to_string(), true);
                    }
                }
                CommandKind::Picker(PickerKind::Providers) => self.open_provider(),
                CommandKind::Picker(PickerKind::Models) => self.open_models(),
                CommandKind::Picker(PickerKind::Effort) => {
                    self.picker = Some(PickerState {
                        title: "Reasoning effort".into(),
                        options: ["low", "medium", "high", "xhigh", "max", "auto"]
                            .iter()
                            .map(|s| (*s).to_string())
                            .collect(),
                        selected: 0,
                        kind: PickerAction::Effort,
                    });
                }
                CommandKind::Picker(PickerKind::Cwd) => {
                    if let Some(cd) = self.cmds.iter().find(|c| c.id == "cd").cloned() {
                        self.dispatch_command(cd, args);
                    }
                }
                CommandKind::Picker(PickerKind::Agents) => {
                    if let Some(a) = self.cmds.iter().find(|c| c.id == "agents").cloned() {
                        self.dispatch_command(a, args);
                    }
                }
                CommandKind::Picker(PickerKind::Commands) => self.open_palette(args),
                CommandKind::Inline => self.set_status(format!("/{} is not available here", cmd.name)),
            },
        }
    }

    // ---------------- Registry / provider helpers ----------------

    /// Cached registry snapshot for the graph (refresh ~2s), avoiding
    /// per-frame disk IO in draw (audit fix).
    /// Single entry point into the graph: every path re-centers on next draw.
    fn enter_graph(&mut self) {
        self.view = View::Graph;
        self.popup_open = false;
        self.graph_zoom = 1;
        self.graph_offset = (0, 0);
        self.graph_center_pending = true;
    }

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

    /// Footer chips for graph controls reuse the keyboard semantics, including
    /// group variants when a job group is selected.
    fn footer_graph_action(&mut self, action: FooterAction) {
        let is_group = self
            .graph_selected
            .as_deref()
            .map(|s| s.starts_with("group:"))
            .unwrap_or(false);
        let action = match (is_group, action) {
            (true, FooterAction::GraphPause) => GraphAction::GroupRun,
            (true, FooterAction::GraphStop) => GraphAction::GroupStop,
            (true, FooterAction::GraphArchive) => GraphAction::GroupArchive,
            (false, FooterAction::GraphPause) => GraphAction::Pause,
            (false, FooterAction::GraphStop) => GraphAction::Stop,
            (false, FooterAction::GraphWake) => GraphAction::Wake,
            (false, FooterAction::GraphArchive) => GraphAction::Archive,
            _ => return,
        };
        self.graph_action(action);
        self.reg_cache = None;
    }

    /// Dispatch a click on a recorded footer chip. Single router for every
    /// popup/modal/palette so mouse and keyboard share the same semantics.
    fn apply_footer_action(&mut self, action: FooterAction) {
        match action {
            FooterAction::ChoosePreset => {
                self.modal.stage = ModalStage::Fields;
                self.modal.field = 0;
                self.modal.msg.clear();
            }
            FooterAction::Discover => self.start_discovery(),
            FooterAction::SaveDefault => self.save_with_default_model(),
            FooterAction::SignIn => self.start_oauth_signin(),
            FooterAction::Cancel => {
                if self.config.has_usable_provider() {
                    self.provider_open = false;
                }
            }
            FooterAction::SelectModel => self.activate_selected_model(),
            FooterAction::Back => {
                self.modal.stage = ModalStage::Fields;
                self.modal.msg.clear();
            }
            FooterAction::Run => {
                let idx = self
                    .palette
                    .as_ref()
                    .and_then(|p| p.matches.get(p.selected).copied());
                if let Some(idx) = idx {
                    self.accept_command(idx, false);
                } else {
                    self.palette = None;
                }
            }
            FooterAction::Close => {
                if self.view == View::Help {
                    self.view = View::Chat;
                } else if self.popup_open {
                    self.popup_open = false;
                } else {
                    self.palette = None;
                }
            }
            FooterAction::Insert => {
                let idx = self
                    .cmd_overlay
                    .as_ref()
                    .and_then(|o| o.matches.get(o.selected).copied());
                if let Some(idx) = idx {
                    self.accept_command(idx, true);
                }
            }
            FooterAction::Dismiss => {
                self.cmd_overlay = None;
                self.picker = None;
                self.palette = None;
                self.chat_menu = None;
                self.menu_anchor = None;
                self.popup_open = false;
            }
            FooterAction::ApplyPicker => self.apply_picker(),
            FooterAction::ZoomIn => {
                self.graph_zoom = self.graph_zoom.saturating_add(1).min(3);
            }
            FooterAction::ZoomOut => {
                self.graph_zoom = self.graph_zoom.saturating_sub(1).max(1);
            }
            FooterAction::Fit => self.graph_fit(),
            FooterAction::GraphBack => self.graph_back(),
            a @ (FooterAction::GraphPause
            | FooterAction::GraphStop
            | FooterAction::GraphWake
            | FooterAction::GraphArchive) => self.footer_graph_action(a),
        }
    }

    /// Build one footer line: clickable chips first (recorded in
    /// `footer_rects` for mouse dispatch), then a muted key hint. Callers
    /// clear `footer_rects` at the start of the owning overlay's draw so
    /// only the topmost overlay's chips survive the frame.
    fn footer_line(
        &mut self,
        x: u16,
        y: u16,
        max_x: u16,
        chips: &[(&str, FooterAction)],
        hint: &str,
    ) -> Line<'static> {
        let mut spans: Vec<Span<'static>> = Vec::new();
        let mut cx = x;
        for (label, action) in chips {
            let w = (theme::char_len(label) as u16).saturating_add(1);
            if cx.saturating_add(w) > max_x {
                break;
            }
            self.footer_rects.push((
                Rect {
                    x: cx,
                    y,
                    width: w,
                    height: 1,
                },
                *action,
            ));
            spans.push(Span::styled(format!("{label} "), chip_style()));
            cx = cx.saturating_add(w);
        }
        if !hint.is_empty() && cx < max_x {
            let avail = (max_x - cx) as usize;
            let h = truncate_words(hint, avail);
            if !h.is_empty() {
                spans.push(Span::styled(h, theme::subtle()));
            }
        }
        Line::from(spans)
    }

    /// Render a footer line directly into `area` (single-row footers that
    /// sit at a fixed rect rather than inside a `Vec<Line>`).
    fn draw_footer_line(
        &mut self,
        f: &mut Frame,
        area: Rect,
        chips: &[(&str, FooterAction)],
        hint: &str,
    ) {
        if area.width == 0 || area.height == 0 {
            return;
        }
        let line = self.footer_line(
            area.x,
            area.y,
            area.x.saturating_add(area.width),
            chips,
            hint,
        );
        f.render_widget(Paragraph::new(line), area);
    }

    fn modal_clear_for_preset(&mut self) {
        self.modal.api_key.clear();
        self.modal.base_url.clear();
        self.modal.model.clear();
        self.modal.discovered.clear();
        self.modal.discovered_idx = 0;
        self.modal.filter.clear();
        self.modal.visible.clear();
        self.modal.list_offset = 0;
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
        self.modal.msg = "Opening browser sign-in...".into();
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
        self.modal.msg = format!("Discovering models from {}...", prov.base_url);
        let tx = self.tx.clone();
        let snapshot = self.modal.clone();
        self.runtime_handle.spawn(async move {
            let models = discover_models_info(&prov).await;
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

    /// Save using the typed model or the preset default. Never logs the key.
    fn save_with_default_model(&mut self) {
        let p = self.modal.preset();
        let model = if self.modal.model.trim().is_empty() {
            p.default_model.to_string()
        } else {
            self.modal.model.trim().to_string()
        };
        self.finish_provider_setup(model);
    }

    /// Activate the highlighted discovered model, falling back to the typed
    /// model / preset default (same rule as Enter in the model picker).
    fn activate_selected_model(&mut self) {
        let model = self
            .modal
            .selected_model()
            .map(|m| m.id.clone())
            .unwrap_or_default();
        if model.is_empty() {
            self.save_with_default_model();
        } else {
            self.finish_provider_setup(model);
        }
    }

    // ---------------- Events ----------------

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
                    let scratch = self.pending_scratch;
                    self.pending_scratch = false;
                    let viewed = self.is_viewed(&chat_id);
                    if let Some(c) = self.chats.iter_mut().find(|c| c.id == chat_id) {
                        c.running = false;
                        c.streaming.clear();
                        // Scratch (/btw) answers are shown but never enter history.
                        if !scratch {
                            c.history = history;
                            c.last_usage = usage;
                        }
                        let mut body = text.clone();
                        if compacted {
                            body.push_str("\n\n[context compacted at soft watermark — fresh agent booted from handoff + compacted notebook + git snapshot]");
                        }
                        c.messages.push(DisplayMsg {
                            role: "assistant".into(),
                            text: body,
                        });
                        if !viewed && !scratch {
                            c.unread = true;
                        }
                    }
                    self.scroll = 0;
                    self.save_chats();
                }
                AppEvent::TurnError { chat_id, error } => {
                    self.pending_scratch = false;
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
                        continue;
                    }
                    self.modal = modal_snapshot;
                    match models {
                        Ok(list) => {
                            self.modal.discovered = list;
                            self.modal.filter.clear();
                            self.modal.rebuild_visible();
                            self.modal.discovered_idx = 0;
                            self.modal.stage = ModalStage::Models;
                            self.modal.msg =
                                "Type to filter - Up/Down select - Enter activate - Ctrl-A sign in"
                                    .into();
                            self.modal.discover_failed = false;
                        }
                        Err(e) => {
                            self.modal.stage = ModalStage::Fields;
                            self.modal.discover_failed = true;
                            self.modal.msg = format!("Discovery failed ({e:#}). Press Enter again to save with the model typed / preset default.");
                        }
                    }
                }
                AppEvent::Msg(m) => self.set_status(m),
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
                let clean = text.replace('\n', " ");
                if self.rename_chat_id.is_some() {
                    self.rename_buffer
                        .extend(clean.chars().filter(|c| !c.is_control()));
                } else if self.provider_open {
                    self.modal_paste(&text);
                } else if self.palette.is_some() {
                    if let Some(p) = self.palette.as_mut() {
                        p.query.extend(clean.chars().filter(|c| !c.is_control()));
                    }
                    self.refresh_palette();
                } else if self.view == View::Chat {
                    self.insert_input(&clean);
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
                    View::Help => self.view = View::Chat,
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
        self.history_idx = None;
        self.refresh_cmd_overlay();
    }

    fn refresh_palette(&mut self) {
        if let Some(p) = self.palette.as_mut() {
            let q = p.query.clone();
            p.matches = commands::filter(&self.cmds, &q);
            p.selected = 0;
        }
    }

    fn handle_palette_key(&mut self, code: KeyCode, mods: KeyModifiers) {
        let ctrl = mods.contains(KeyModifiers::CONTROL);
        let alt = mods.contains(KeyModifiers::ALT);
        if ctrl && matches!(code, KeyCode::Char('p' | 'P')) {
            self.palette = None;
            return;
        }
        match code {
            KeyCode::Up => {
                if let Some(p) = self.palette.as_mut() {
                    p.selected = p.selected.saturating_sub(1);
                }
            }
            KeyCode::Down => {
                if let Some(p) = self.palette.as_mut() {
                    if p.selected + 1 < p.matches.len() {
                        p.selected += 1;
                    }
                }
            }
            KeyCode::Enter => {
                let idx = self
                    .palette
                    .as_ref()
                    .and_then(|p| p.matches.get(p.selected).copied());
                if let Some(i) = idx {
                    self.accept_command(i, false);
                } else {
                    self.palette = None;
                }
            }
            KeyCode::Esc => self.palette = None,
            KeyCode::Backspace => {
                if let Some(p) = self.palette.as_mut() {
                    p.query.pop();
                }
                self.refresh_palette();
            }
            KeyCode::Char(ch) if !ctrl && !alt && !ch.is_control() => {
                if let Some(p) = self.palette.as_mut() {
                    p.query.push(ch);
                }
                self.refresh_palette();
            }
            _ => {}
        }
    }

    fn apply_picker(&mut self) {
        let Some(p) = self.picker.take() else {
            return;
        };
        let value = p.options.get(p.selected).cloned().unwrap_or_default();
        match p.kind {
            PickerAction::Effort => {
                self.config.effort = if value == "auto" {
                    "medium".to_string()
                } else {
                    value
                };
                let _ = self.config.save();
                self.set_status(format!("reasoning effort -> {}", self.config.effort));
            }
            PickerAction::Agents => {
                self.graph_selected = Some(value);
                self.enter_graph();
                self.reg_cache = None;
            }
        }
    }

    fn handle_picker_key(&mut self, code: KeyCode, mods: KeyModifiers) {
        let ctrl = mods.contains(KeyModifiers::CONTROL);
        match code {
            KeyCode::Up => {
                if let Some(p) = self.picker.as_mut() {
                    p.selected = p.selected.saturating_sub(1);
                }
            }
            KeyCode::Down => {
                if let Some(p) = self.picker.as_mut() {
                    if p.selected + 1 < p.options.len() {
                        p.selected += 1;
                    }
                }
            }
            KeyCode::Enter => self.apply_picker(),
            KeyCode::Esc => self.picker = None,
            KeyCode::Char('p') if ctrl => self.picker = None,
            _ => {}
        }
    }

    fn handle_menu_key(&mut self, code: KeyCode, _mods: KeyModifiers) {
        let mut close = false;
        let mut activate: Option<usize> = None;
        if let Some(m) = self.chat_menu.as_mut() {
            match code {
                KeyCode::Up => m.selected = m.selected.saturating_sub(1),
                KeyCode::Down => {
                    if m.selected + 1 < 7 {
                        m.selected += 1;
                    }
                }
                KeyCode::Enter => activate = Some(m.selected),
                KeyCode::Esc => close = true,
                _ => {}
            }
        }
        if close {
            self.chat_menu = None;
            self.menu_anchor = None;
            return;
        }
        if let Some(i) = activate {
            let id = self.chat_menu.as_ref().map(|m| m.chat_id.clone());
            self.chat_menu = None;
            self.menu_anchor = None;
            if let Some(id) = id {
                self.apply_menu_action(&id, i);
            }
        }
    }

    /// Retry re-sends the last user prompt; Copy writes the last reply to the
    /// system clipboard on a best-effort basis.
    fn apply_msg_action(&mut self, action: MsgAction) {
        let chat = self.active().clone();
        match action {
            MsgAction::Retry => {
                let prompt = chat
                    .messages
                    .iter()
                    .rev()
                    .find(|m| m.role == "user")
                    .map(|m| m.text.clone());
                match prompt {
                    Some(p) => {
                        self.start_turn(p, true);
                    }
                    None => self.set_status("nothing to retry yet"),
                }
            }
            MsgAction::Copy => {
                let text = chat
                    .messages
                    .iter()
                    .rev()
                    .find(|m| m.role == "assistant")
                    .map(|m| m.text.clone());
                match text {
                    Some(t) if copy_to_clipboard(&t) => {
                        self.set_status("reply copied to clipboard");
                    }
                    Some(_) => self.set_status("copy failed - xclip/pbcopy unavailable"),
                    None => self.set_status("no assistant reply to copy yet"),
                }
            }
        }
    }

    fn apply_menu_action(&mut self, chat_id: &str, i: usize) {
        match i {
            0 => self.toggle_pin(chat_id),
            1 => {
                let title = self
                    .chats
                    .iter()
                    .find(|c| c.id == chat_id)
                    .map(|c| c.title.clone())
                    .unwrap_or_default();
                self.rename_chat_id = Some(chat_id.to_string());
                self.rename_buffer = title;
            }
            2 => self.set_status("Share is not available in this build"),
            3 => {
                if let Some(c) = self.chats.iter_mut().find(|c| c.id == chat_id) {
                    c.locked = !c.locked;
                }
                self.save_chats();
                self.set_status("chat lock toggled");
            }
            4 => self.set_status("Move to project is not available in this build"),
            5 => self.archive_chat(chat_id),
            6 => self.delete_chat(chat_id),
            _ => {}
        }
    }

    /// Pure key mapping for the graph toggle. G only works on an empty input;
    /// Ctrl-G works anywhere; Alt-G works even while typing.
    fn graph_toggle_key(code: KeyCode, mods: KeyModifiers, input_empty: bool) -> bool {
        let ctrl = mods.contains(KeyModifiers::CONTROL);
        let alt = mods.contains(KeyModifiers::ALT);
        if ctrl || alt {
            return matches!(code, KeyCode::Char('g' | 'G'));
        }
        matches!(code, KeyCode::Char('G')) && input_empty
    }

    fn handle_chat_key(&mut self, code: KeyCode, mods: KeyModifiers) {
        let ctrl = mods.contains(KeyModifiers::CONTROL);
        let alt = mods.contains(KeyModifiers::ALT);

        // Inline rename owns the keyboard until Enter/Esc.
        if self.rename_chat_id.is_some() {
            match code {
                KeyCode::Enter => {
                    if let Some(id) = self.rename_chat_id.take() {
                        let title = truncate_title(&self.rename_buffer);
                        if let Some(c) = self.chats.iter_mut().find(|c| c.id == id) {
                            c.title = title.clone();
                        }
                        self.rename_buffer.clear();
                        self.save_chats();
                        self.set_status(format!("renamed to {title}"));
                    }
                }
                KeyCode::Esc => {
                    self.rename_chat_id = None;
                    self.rename_buffer.clear();
                    self.set_status("rename cancelled");
                }
                KeyCode::Backspace => {
                    self.rename_buffer.pop();
                }
                KeyCode::Char(ch) if !ctrl && !alt && !ch.is_control() => {
                    self.rename_buffer.push(ch);
                }
                _ => {}
            }
            return;
        }
        if self.palette.is_some() {
            self.handle_palette_key(code, mods);
            return;
        }
        if self.picker.is_some() {
            self.handle_picker_key(code, mods);
            return;
        }
        if self.chat_menu.is_some() {
            self.handle_menu_key(code, mods);
            return;
        }

        if ctrl && code == KeyCode::Char('c') {
            if self.active().running {
                let id = self.active_id.clone();
                self.signal_interrupt(&id, true);
                self.set_status("hard interrupt sent");
            } else {
                self.should_quit = true;
            }
            return;
        }
        if ctrl && code == KeyCode::Char('n') {
            self.new_chat_inner("New chat");
            return;
        }
        if ctrl && code == KeyCode::Char('b') {
            self.sidebar_collapsed = !self.sidebar_collapsed;
            self.save_chats();
            return;
        }
        if alt && matches!(code, KeyCode::Char('p' | 'P')) {
            let id = self.active_id.clone();
            self.toggle_pin(&id);
            return;
        }
        if ctrl && code == KeyCode::Char('p') {
            self.open_palette("");
            return;
        }
        if ctrl && code == KeyCode::Char('w') {
            if self.chats.len() > 1 {
                let idx = self.active_idx();
                let closing_id = self.chats[idx].id.clone();
                self.close_chat(&closing_id);
            }
            return;
        }
        if alt && code == KeyCode::Char('c') {
            self.start_compaction();
            return;
        }
        if Self::graph_toggle_key(code, mods, self.input.is_empty()) {
            self.enter_graph();
            return;
        }
        if self.input.is_empty() && (code == KeyCode::Char('?') || code == KeyCode::F(1)) {
            self.view = View::Help;
            return;
        }
        if let KeyCode::Char(d) = code {
            if alt && d.is_ascii_digit() {
                if let Some(n) = d.to_digit(10) {
                    if let Some(id) = sorted_chat_id(&self.chats, n as usize) {
                        self.activate_chat(&id);
                        return;
                    }
                }
            }
        }
        if code == KeyCode::Char('m') && !ctrl && !alt && self.input.is_empty() {
            let row = self
                .sidebar_rects
                .iter()
                .find(|(_, id)| id == &self.active_id)
                .map(|(r, _)| *r);
            self.menu_anchor = row;
            self.chat_menu = Some(ChatMenu {
                chat_id: self.active_id.clone(),
                selected: 0,
            });
            return;
        }

        // Slash autocomplete owns navigation/acceptance while it is open.
        enum OverlayAction {
            None,
            Move(i32),
            Accept(bool), // bool = from input line
            Close,
            Submit,
        }
        let mut action = OverlayAction::None;
        if self.cmd_overlay.is_some() {
            action = match code {
                KeyCode::Up => OverlayAction::Move(-1),
                KeyCode::Down => OverlayAction::Move(1),
                KeyCode::Tab => OverlayAction::Accept(true),
                KeyCode::Enter => OverlayAction::Accept(true),
                KeyCode::Esc => OverlayAction::Close,
                _ => OverlayAction::None,
            };
        }
        match action {
            OverlayAction::Move(d) => {
                if let Some(o) = self.cmd_overlay.as_mut() {
                    if o.matches.is_empty() {
                        o.selected = 0;
                    } else {
                        o.selected =
                            (o.selected as i32 + d).rem_euclid(o.matches.len() as i32) as usize;
                    }
                }
                return;
            }
            OverlayAction::Accept(from_input) => {
                let idx = self
                    .cmd_overlay
                    .as_ref()
                    .and_then(|o| o.matches.get(o.selected).copied());
                match idx {
                    Some(i) => self.accept_command(i, from_input),
                    None => {
                        self.cmd_overlay = None;
                        if code == KeyCode::Enter {
                            self.submit_input();
                        }
                    }
                }
                return;
            }
            OverlayAction::Close => {
                self.cmd_overlay = None;
                return;
            }
            OverlayAction::Submit => {
                self.submit_input();
                return;
            }
            OverlayAction::None => {}
        }

        match code {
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
            KeyCode::Char(ch) if !ctrl && !alt => self.insert_input(&ch.to_string()),
            _ => {}
        }
        self.refresh_cmd_overlay();
    }

    fn clamp_graph_offset(&mut self) {
        self.graph_offset.0 = self.graph_offset.0.clamp(-400, 4000);
        self.graph_offset.1 = self.graph_offset.1.clamp(-100, 1000);
    }

    fn graph_back(&mut self) {
        self.view = View::Chat;
        self.popup_open = false;
        self.chat_menu = None;
        self.menu_anchor = None;
    }

    fn graph_fit(&mut self) {
        let reg = self.graph_registry();
        let root = self.active().agent_id.clone();
        let entries = ui_graph::chat_subtree(&reg, &root);
        let layout = ui_graph::layout_graph(&entries);
        let (w, h) = crossterm::terminal::size().unwrap_or((100, 30));
        self.graph_offset = (0, 0);
        self.graph_zoom =
            ui_graph::fit_zoom(layout.extent, (w.saturating_sub(4), h.saturating_sub(4)));
        // Re-center on the next draw using the fitted zoom.
        self.graph_center_pending = true;
    }

    fn handle_popup_key(&mut self, code: KeyCode, mods: KeyModifiers) {
        let ctrl = mods.contains(KeyModifiers::CONTROL);
        if code == KeyCode::Esc {
            self.popup_open = false;
            return;
        }
        if let Some(tab) = popup_tab_from_key(code) {
            self.popup_tab = tab;
            self.popup_scroll = 0;
            return;
        }
        match code {
            KeyCode::Left => {
                self.popup_tab = match self.popup_tab {
                    PopupTab::Log => PopupTab::Actions,
                    PopupTab::Notebook => PopupTab::Log,
                    PopupTab::Actions => PopupTab::Notebook,
                };
                self.popup_scroll = 0;
            }
            KeyCode::Right => {
                self.popup_tab = match self.popup_tab {
                    PopupTab::Log => PopupTab::Notebook,
                    PopupTab::Notebook => PopupTab::Actions,
                    PopupTab::Actions => PopupTab::Log,
                };
                self.popup_scroll = 0;
            }
            KeyCode::Char('p' | 'P') if !ctrl => self.popup_graph_action(false),
            KeyCode::Char('w' | 'W') if !ctrl => self.popup_graph_action(false),
            KeyCode::Char('a' | 'A') if !ctrl => self.popup_graph_action(false),
            KeyCode::Char('s' | 'S') if !ctrl => self.popup_graph_action(true),
            KeyCode::Char('r' | 'R') if !ctrl => self.popup_graph_action(true),
            _ => {}
        }
    }

    fn popup_graph_action(&mut self, group_variant: bool) {
        let Some(id) = self.graph_selected.clone() else {
            return;
        };
        let is_group = id.starts_with("group:");
        let action = if group_variant && is_group {
            GraphAction::GroupStop
        } else if is_group {
            GraphAction::GroupArchive
        } else {
            GraphAction::Archive
        };
        self.graph_action(action);
        self.reg_cache = None;
    }

    fn handle_graph_key(&mut self, code: KeyCode, mods: KeyModifiers) {
        let ctrl = mods.contains(KeyModifiers::CONTROL);
        let alt = mods.contains(KeyModifiers::ALT);
        if self.popup_open {
            self.handle_popup_key(code, mods);
            return;
        }
        match code {
            KeyCode::Esc | KeyCode::Char('q' | 'G') => {
                self.graph_back();
                return;
            }
            KeyCode::Char('g') if alt || ctrl => {
                self.graph_back();
                return;
            }
            KeyCode::Char('c') if ctrl => {
                self.should_quit = true;
                return;
            }
            KeyCode::Left | KeyCode::Char('h') => self.graph_offset.0 += 4,
            KeyCode::Right | KeyCode::Char('l') => self.graph_offset.0 -= 4,
            KeyCode::Up | KeyCode::Char('k') => self.graph_offset.1 += 2,
            KeyCode::Down | KeyCode::Char('j') => self.graph_offset.1 -= 2,
            KeyCode::Char('+' | '=') => self.graph_zoom = self.graph_zoom.saturating_add(1).min(3),
            KeyCode::Char('-' | '_') => self.graph_zoom = self.graph_zoom.saturating_sub(1).max(1),
            KeyCode::Char('0') => {
                self.graph_offset = (0, 0);
                self.graph_zoom = 1;
            }
            KeyCode::Char('f') => self.graph_fit(),
            KeyCode::Tab => self.cycle_graph_selection(1),
            KeyCode::BackTab => self.cycle_graph_selection(-1),
            KeyCode::Enter => {
                if self.graph_selected.is_some() {
                    self.popup_open = true;
                    self.popup_tab = PopupTab::Log;
                    self.popup_scroll = 0;
                }
            }
            KeyCode::Char('p' | 'P') => {
                let is_group = self
                    .graph_selected
                    .as_deref()
                    .map(|s| s.starts_with("group:"))
                    .unwrap_or(false);
                self.graph_action(if is_group {
                    GraphAction::GroupRun
                } else {
                    GraphAction::Pause
                });
                self.reg_cache = None;
            }
            KeyCode::Char('s' | 'S') => {
                let is_group = self
                    .graph_selected
                    .as_deref()
                    .map(|s| s.starts_with("group:"))
                    .unwrap_or(false);
                self.graph_action(if is_group {
                    GraphAction::GroupStop
                } else {
                    GraphAction::Stop
                });
                self.reg_cache = None;
            }
            KeyCode::Char('w' | 'W') => {
                self.graph_action(GraphAction::Wake);
                self.reg_cache = None;
            }
            KeyCode::Char('a' | 'A') => {
                let is_group = self
                    .graph_selected
                    .as_deref()
                    .map(|s| s.starts_with("group:"))
                    .unwrap_or(false);
                self.graph_action(if is_group {
                    GraphAction::GroupArchive
                } else {
                    GraphAction::Archive
                });
                self.reg_cache = None;
            }
            _ => {}
        }
        self.clamp_graph_offset();
    }

    fn cycle_graph_selection(&mut self, dir: i32) {
        let reg = self.graph_registry();
        let root = self.active().agent_id.clone();
        let entries = ui_graph::chat_subtree(&reg, &root);
        let layout = ui_graph::layout_graph(&entries);
        let ids: Vec<String> = layout.nodes.iter().map(|n| n.entry.id.clone()).collect();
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
        self.popup_scroll = 0;
    }

    // ---------------- Mouse ----------------

    fn handle_mouse(&mut self, me: crossterm::event::MouseEvent) {
        let (x, y) = (me.column, me.row);
        // Mouse-first footers: when an overlay (or the graph view, whose
        // footer carries zoom/fit/back chips) is open, footer chips win
        // over every other hit test. `footer_rects` holds only the topmost
        // overlay's chips from the most recent draw.
        let overlay_open = self.provider_open
            || self.palette.is_some()
            || self.picker.is_some()
            || self.cmd_overlay.is_some()
            || self.chat_menu.is_some()
            || self.popup_open
            || self.view == View::Graph
            || self.view == View::Help;
        if overlay_open && matches!(me.kind, MouseEventKind::Down(MouseButton::Left)) {
            for (r, action) in self.footer_rects.clone().into_iter().rev() {
                if rect_contains(r, x, y) {
                    self.apply_footer_action(action);
                    return;
                }
            }
        }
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
                            Some((prev, t))
                                if prev == idx
                                    && now.duration_since(t) <= Duration::from_millis(800)
                        );
                        self.modal.discovered_idx = idx;
                        self.last_model_click = Some((idx, now));
                        if double {
                            let m = self
                                .modal
                                .selected_model()
                                .map(|m| m.id.clone())
                                .unwrap_or_default();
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
                            "#{} - paste your API key (Enter = discover & save).",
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
                                let m = self
                                    .modal
                                    .selected_model()
                                    .map(|m| m.id.clone())
                                    .unwrap_or_else(|| {
                                        let p = self.modal.preset();
                                        if self.modal.model.trim().is_empty() {
                                            p.default_model.to_string()
                                        } else {
                                            self.modal.model.trim().to_string()
                                        }
                                    });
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
            MouseEventKind::ScrollDown => self.scroll = self.scroll.saturating_add(2),
            MouseEventKind::ScrollUp => self.scroll = self.scroll.saturating_sub(2),
            MouseEventKind::Down(MouseButton::Right) => {
                for (r, id) in self.sidebar_rects.clone() {
                    if rect_contains(r, x, y) {
                        self.menu_anchor = Some(r);
                        self.chat_menu = Some(ChatMenu {
                            chat_id: id,
                            selected: 0,
                        });
                        return;
                    }
                }
            }
            MouseEventKind::Down(MouseButton::Left) => {
                let overlay_open = self.palette.is_some()
                    || self.picker.is_some()
                    || self.chat_menu.is_some()
                    || self.cmd_overlay.is_some();
                if !overlay_open {
                    for (r, action) in self.msg_action_rects.clone() {
                        if rect_contains(r, x, y) {
                            self.apply_msg_action(action);
                            return;
                        }
                    }
                    if let Some(r) = self.empty_ask_rect {
                        if rect_contains(r, x, y) {
                            self.set_status("Type your request in the input below");
                            return;
                        }
                    }
                    if let Some(r) = self.empty_new_rect {
                        if rect_contains(r, x, y) {
                            self.new_chat_inner("New chat");
                            self.set_status("new chat");
                            return;
                        }
                    }
                    for (r, id) in self.status_action_rects.clone() {
                        if rect_contains(r, x, y) {
                            match id {
                                "graph" => self.enter_graph(),
                                "commands" => self.open_palette(""),
                                "help" => self.view = View::Help,
                                _ => {}
                            }
                            return;
                        }
                    }
                    if let Some((r, id)) = self.sidebar_more_rect.clone() {
                        if rect_contains(r, x, y) {
                            self.menu_anchor = Some(r);
                            self.chat_menu = Some(ChatMenu {
                                chat_id: id,
                                selected: 0,
                            });
                            return;
                        }
                    }
                }
                if self.palette.is_some() {
                    for (r, idx) in self.palette_rects.clone() {
                        if rect_contains(r, x, y) {
                            self.accept_command(idx, false);
                            return;
                        }
                    }
                    self.palette = None;
                    return;
                }
                if self.picker.is_some() {
                    for (r, idx) in self.picker_rects.clone() {
                        if rect_contains(r, x, y) {
                            if let Some(p) = self.picker.as_mut() {
                                p.selected = idx;
                            }
                            self.apply_picker();
                            return;
                        }
                    }
                    self.picker = None;
                    return;
                }
                if self.chat_menu.is_some() {
                    for (r, idx) in self.menu_rects.clone() {
                        if rect_contains(r, x, y) {
                            let id = self.chat_menu.as_ref().map(|m| m.chat_id.clone());
                            self.chat_menu = None;
                            self.menu_anchor = None;
                            if let Some(id) = id {
                                self.apply_menu_action(&id, idx);
                            }
                            return;
                        }
                    }
                    self.chat_menu = None;
                    self.menu_anchor = None;
                    return;
                }
                if self.cmd_overlay.is_some() {
                    for (r, idx) in self.cmd_rects.clone() {
                        if rect_contains(r, x, y) {
                            self.accept_command(idx, true);
                            return;
                        }
                    }
                    self.cmd_overlay = None;
                    return;
                }
                for (r, label) in self.sidebar_nav_rects.clone() {
                    if rect_contains(r, x, y) {
                        match label {
                            "new" => {
                                self.new_chat_inner("New chat");
                            }
                            "images" => {
                                self.set_status("Images are generated by the agent on request")
                            }
                            "library" => self.set_status("Library: see /notebook and /export"),
                            "plugins" => self.set_status("Plugins: see /mcp and /skills"),
                            "more" => self.open_palette(""),
                            _ => {}
                        }
                        return;
                    }
                }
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
                if self.popup_open {
                    if let Some(r) = self.popup_rect {
                        if !rect_contains(r, x, y) {
                            self.popup_open = false;
                            return;
                        }
                    }
                    for (r, tab) in self.popup_tab_rects.clone() {
                        if rect_contains(r, x, y) {
                            self.popup_tab = tab;
                            self.popup_scroll = 0;
                            return;
                        }
                    }
                    for (r, action) in self.button_rects.clone() {
                        if rect_contains(r, x, y) {
                            self.graph_action(action);
                            self.reg_cache = None;
                            return;
                        }
                    }
                    return;
                }
                self.graph_last_mouse = Some((x, y));
                for (r, id) in self.node_rects.clone() {
                    if rect_contains(r, x, y) {
                        self.graph_selected = Some(id);
                        self.popup_open = true;
                        self.popup_tab = PopupTab::Log;
                        self.popup_scroll = 0;
                        return;
                    }
                }
            }
            MouseEventKind::Drag(MouseButton::Left) => {
                if self.popup_open {
                    return;
                }
                if let Some((lx, ly)) = self.graph_last_mouse {
                    self.graph_offset.0 += x as i32 - lx as i32;
                    self.graph_offset.1 += y as i32 - ly as i32;
                }
                self.graph_last_mouse = Some((x, y));
                self.clamp_graph_offset();
            }
            MouseEventKind::Up(_) => self.graph_last_mouse = None,
            MouseEventKind::ScrollDown | MouseEventKind::ScrollUp => {
                let up = matches!(me.kind, MouseEventKind::ScrollUp);
                if self.popup_open
                    && self
                        .popup_rect
                        .map(|r| rect_contains(r, x, y))
                        .unwrap_or(false)
                {
                    if up {
                        self.popup_scroll = self.popup_scroll.saturating_sub(2);
                    } else {
                        self.popup_scroll = self.popup_scroll.saturating_add(2);
                    }
                    return;
                }
                if up {
                    self.graph_offset.1 += 2;
                } else {
                    self.graph_offset.1 -= 2;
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
                KeyCode::Tab | KeyCode::Down => self.modal.field = (self.modal.field + 1) % 3,
                KeyCode::BackTab | KeyCode::Up => self.modal.field = (self.modal.field + 2) % 3,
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
                KeyCode::Esc => self.modal.stage = ModalStage::Presets,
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
                    if self.modal.discovered_idx + 1 < self.modal.visible.len() {
                        self.modal.discovered_idx += 1;
                    }
                }
                KeyCode::Enter => {
                    let m = self
                        .modal
                        .selected_model()
                        .map(|m| m.id.clone())
                        .unwrap_or_else(|| {
                            let p = self.modal.preset();
                            if self.modal.model.trim().is_empty() {
                                p.default_model.to_string()
                            } else {
                                self.modal.model.trim().to_string()
                            }
                        });
                    self.finish_provider_setup(m);
                }
                KeyCode::Esc => {
                    self.modal.stage = ModalStage::Fields;
                }
                KeyCode::Char('a') if ctrl => {
                    if self.modal.preset().oauth.is_some() {
                        self.start_oauth_signin();
                    } else {
                        self.set_status("this provider has no browser sign-in");
                    }
                }
                KeyCode::Backspace => {
                    self.modal.filter.pop();
                    self.modal.rebuild_visible();
                }
                KeyCode::Char(ch) if !ctrl && !ch.is_control() => {
                    self.modal.filter.push(ch);
                    self.modal.rebuild_visible();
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
        theme::apply_base(f);
        // Footer chips are re-recorded every frame by the visible overlays;
        // clear first so a closed overlay can never leave stale click targets.
        self.footer_rects.clear();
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
                Constraint::Length(1),
                Constraint::Min(0),
                Constraint::Length(2),
                Constraint::Length(1),
            ])
            .split(area);
        self.draw_tabs(f, rows[0], tick);
        let sidebar_w = if self.sidebar_collapsed {
            1u16
        } else {
            ((area.width / 5).clamp(24, 32) as u16).min(rows[1].width)
        };
        let main = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Length(sidebar_w), Constraint::Min(0)])
            .split(rows[1]);
        if self.sidebar_collapsed {
            self.sidebar_rects.clear();
            self.sidebar_nav_rects.clear();
            self.sidebar_more_rect = None;
            self.new_chat_rect = None;
            self.draw_sidebar_rail(f, main[0]);
        } else {
            self.draw_sidebar(f, main[0], tick);
        }
        self.draw_messages(f, main[1]);
        self.draw_input(f, rows[2]);
        self.draw_rename(f);
        self.draw_status(f, rows[3], tick);

        // Floating layers, last one on top.
        self.draw_cmd_overlay(f);
        self.draw_chat_menu(f);
        self.draw_palette(f);
        self.draw_picker(f);
    }

    fn draw_tabs(&mut self, f: &mut Frame, area: Rect, _tick: u64) {
        self.tab_rects.clear();
        self.tab_scroll_rects.clear();
        if area.width == 0 || area.height == 0 {
            return;
        }
        let rail = Rect {
            x: area.x,
            y: area.y,
            width: 1,
            height: 1,
        };
        self.collapse_rect = Some(rail);
        f.render_widget(
            Paragraph::new(Span::styled(
                if self.sidebar_collapsed { "▸" } else { "▾" },
                theme::accent_text(),
            )),
            rail,
        );

        let order: Vec<usize> = sorted_chat_indices(&self.chats)
            .into_iter()
            .filter(|&i| !self.chats[i].archived)
            .collect();
        let mut entries: Vec<(String, u16, String)> = Vec::new();
        for &i in &order {
            let c = &self.chats[i];
            let mut label = String::new();
            if c.unread && c.id != self.active_id {
                label.push_str("• ");
            }
            label.push_str(&theme::truncate_silent(&c.title, 16));
            label.push_str("  ");
            let w = (theme::char_len(&label) + 1) as u16;
            entries.push((label, w, c.id.clone()));
        }
        let active_pos = entries
            .iter()
            .position(|e| e.2 == self.active_id)
            .unwrap_or(0);
        let mut avail = area.width.saturating_sub(2);
        if self.tab_offset > 0 {
            avail = avail.saturating_sub(2);
        }
        let total: u32 = entries.iter().map(|e| e.1 as u32).sum();
        if total > avail as u32 {
            avail = avail.saturating_sub(2);
        }
        self.tab_offset = tab_offset_for(
            active_pos,
            self.tab_offset,
            &entries.iter().map(|e| e.1).collect::<Vec<_>>(),
            avail,
        );

        let mut x = area.x + 1;
        let limit = area.x + area.width.saturating_sub(1);
        let mut spans: Vec<Span> = Vec::new();
        if self.tab_offset > 0 {
            let rect = Rect {
                x,
                y: area.y,
                width: 2,
                height: 1,
            };
            self.tab_scroll_rects.push((rect, -1));
            spans.push(Span::styled("‹ ", theme::accent_text()));
            x += 2;
        }
        let mut last = 0usize;
        for (pos, e) in entries.iter().enumerate().skip(self.tab_offset) {
            if x + e.1 > limit {
                break;
            }
            last = pos;
            let rect = Rect {
                x,
                y: area.y,
                width: e.1,
                height: 1,
            };
            self.tab_rects.push((rect, e.2.clone()));
            let style = if e.2 == self.active_id {
                Style::default()
                    .fg(Palette::accent())
                    .add_modifier(Modifier::UNDERLINED)
            } else {
                theme::muted()
            };
            spans.push(Span::styled(format!(" {}", e.0), style));
            x += e.1;
        }
        if last + 1 < entries.len() && x + 2 <= area.x + area.width {
            let rect = Rect {
                x,
                y: area.y,
                width: 2,
                height: 1,
            };
            self.tab_scroll_rects.push((rect, 1));
            spans.push(Span::styled(" ›", theme::accent_text()));
        }
        f.render_widget(Paragraph::new(Line::from(spans)), area);
    }

    fn draw_sidebar_rail(&mut self, f: &mut Frame, area: Rect) {
        if area.width == 0 || area.height == 0 {
            return;
        }
        f.render_widget(
            Paragraph::new(Span::styled("▸", theme::subtle())),
            Rect {
                x: area.x,
                y: area.y,
                width: 1,
                height: 1,
            },
        );
        let mut y = area.y + 2;
        for (idx, c) in self.chats.iter().enumerate() {
            if c.archived || y >= area.y + area.height {
                continue;
            }
            let mark = if c.unread {
                "•"
            } else if c.pinned {
                "·"
            } else {
                " "
            };
            let style = if idx == self.active_idx() {
                theme::accent_text()
            } else {
                theme::subtle()
            };
            f.render_widget(
                Paragraph::new(Span::styled(mark, style)),
                Rect {
                    x: area.x,
                    y,
                    width: 1,
                    height: 1,
                },
            );
            y += 1;
        }
    }

    fn draw_sidebar(&mut self, f: &mut Frame, area: Rect, _tick: u64) {
        self.sidebar_rects.clear();
        self.sidebar_nav_rects.clear();
        self.sidebar_more_rect = None;
        if area.width < 4 || area.height < 8 {
            return;
        }
        let nav = [
            ("new", "+ New chat"),
            ("images", "I Images"),
            ("library", "L Library"),
            ("plugins", "P Plugins"),
            ("more", "M More"),
        ];
        for (i, (id, label)) in nav.iter().enumerate() {
            let r = Rect {
                x: area.x,
                y: area.y + i as u16,
                width: area.width,
                height: 1,
            };
            self.sidebar_nav_rects.push((r, *id));
            if *id == "new" {
                self.new_chat_rect = Some(r);
            }
            f.render_widget(
                Paragraph::new(Span::styled(
                    theme::truncate_silent(label, area.width.saturating_sub(1) as usize),
                    if *id == "new" {
                        theme::accent_text()
                    } else {
                        theme::muted()
                    },
                )),
                r,
            );
        }

        let mut y = area.y + 6;
        let mut drawn = 0usize;
        let order: Vec<usize> = sorted_chat_indices(&self.chats)
            .into_iter()
            .filter(|&i| !self.chats[i].archived)
            .collect();
        let pinned: Vec<usize> = order
            .iter()
            .copied()
            .filter(|&i| self.chats[i].pinned)
            .collect();
        let recent: Vec<usize> = order
            .iter()
            .copied()
            .filter(|&i| !self.chats[i].pinned)
            .collect();
        for (title, group) in [("PINNED", &pinned), ("RECENTS", &recent)] {
            if group.is_empty() || y >= area.y + area.height.saturating_sub(1) {
                continue;
            }
            f.render_widget(
                Paragraph::new(Span::styled(title, theme::subtle())),
                Rect {
                    x: area.x,
                    y,
                    width: area.width,
                    height: 1,
                },
            );
            y += 1;
            for &i in group.iter().skip(self.sidebar_offset) {
                if y >= area.y + area.height.saturating_sub(1) {
                    break;
                }
                let c = &self.chats[i];
                let active = c.id == self.active_id;
                let gutter = if c.unread && !active {
                    "•"
                } else if c.running {
                    "·"
                } else {
                    " "
                };
                let rail = if active { "›" } else { " " };
                let avail = area.width.saturating_sub(4) as usize;
                let title = theme::truncate_silent(&c.title, avail);
                let row = format!("{gutter}{rail} {title}");
                let style = if active {
                    Style::default()
                        .fg(Palette::fg())
                        .bg(Palette::accent_soft())
                } else {
                    theme::body()
                };
                let r = Rect {
                    x: area.x,
                    y,
                    width: area.width,
                    height: 1,
                };
                self.sidebar_rects.push((r, c.id.clone()));
                f.render_widget(Paragraph::new(Span::styled(row, style)), r);
                if active && area.width >= 4 {
                    let chip = Rect {
                        x: area.x + area.width - 2,
                        y,
                        width: 2,
                        height: 1,
                    };
                    f.render_widget(
                        Paragraph::new(Span::styled("⋯", theme::accent_text())),
                        chip,
                    );
                    self.sidebar_more_rect = Some((chip, c.id.clone()));
                }
                y += 1;
                drawn += 1;
            }
        }
        if drawn == 0 {
            f.render_widget(
                Paragraph::new(Span::styled("No chats", theme::subtle())),
                Rect {
                    x: area.x,
                    y,
                    width: area.width,
                    height: 1,
                },
            );
        }
    }

    fn draw_messages(&mut self, f: &mut Frame, area: Rect) {
        self.msg_action_rects.clear();
        self.empty_ask_rect = None;
        self.empty_new_rect = None;
        if area.width == 0 || area.height == 0 {
            return;
        }
        let chat = self.active();
        let has_turn = chat
            .messages
            .iter()
            .any(|m| matches!(m.role.as_str(), "user" | "assistant"))
            || !chat.streaming.is_empty();
        if !has_turn {
            // No conversation yet: a centered prompt beats a blank canvas.
            self.draw_empty_state(f, area);
            return;
        }
        let width = area.width as usize;
        let key = (
            chat.id.clone(),
            chat.messages.len(),
            chat.messages
                .last()
                .map(|m| theme::char_len(&m.text))
                .unwrap_or(0),
            theme::char_len(&chat.streaming),
            width,
        );
        let stale = self
            .msg_cache
            .as_ref()
            .map(|c| c.key != key)
            .unwrap_or(true);
        if stale {
            let mut lines: Vec<Line<'static>> = Vec::new();
            let mut assistant_actions: Vec<(usize, usize)> = Vec::new();
            for (mi, m) in chat.messages.iter().enumerate() {
                let rail = match m.role.as_str() {
                    "user" => "YOU",
                    "assistant" => "AGENT",
                    _ => "SYSTEM",
                };
                lines.push(Line::from(Span::styled(rail, theme::muted())));
                // wrap_text indents every emitted line: a hanging indent for
                // the body, so wrapped continuations stay aligned.
                let empty_assistant = m.role == "assistant" && m.text.trim().is_empty();
                if empty_assistant {
                    // Tool internals only: one muted line instead of a blank
                    // body, and no Retry/Copy chips for a contentless turn.
                    for w in theme::wrap_text("agent ran tools — see notebook", 2, width) {
                        lines.push(Line::from(Span::styled(w, theme::muted())));
                    }
                } else {
                    for w in theme::wrap_text(&m.text, 2, width) {
                        lines.push(Line::from(Span::styled(w, theme::body())));
                    }
                }
                if m.role == "assistant" && !empty_assistant {
                    let action_idx = lines.len();
                    lines.push(Line::from(vec![
                        Span::raw("  "),
                        Span::styled("[Retry]", theme::accent_text()),
                        Span::raw("  "),
                        Span::styled("[Copy]", theme::muted()),
                    ]));
                    assistant_actions.push((action_idx, mi));
                }
                lines.push(Line::from(""));
            }
            if !chat.streaming.is_empty() {
                let wrapped = theme::wrap_text(&chat.streaming, 2, width);
                let mut iter = wrapped.into_iter().peekable();
                while let Some(w) = iter.next() {
                    if iter.peek().is_none() {
                        lines.push(Line::from(vec![
                            Span::styled(w, theme::body()),
                            Span::styled("▍", theme::accent_text()),
                        ]));
                    } else {
                        lines.push(Line::from(Span::styled(w, theme::body())));
                    }
                }
            }
            self.msg_cache = Some(MsgCache {
                key,
                lines,
                assistant_actions,
            });
        }
        let total = self
            .msg_cache
            .as_ref()
            .map(|c| c.lines.len() as u16)
            .unwrap_or(0);
        let visible = area.height;
        let max_scroll = total.saturating_sub(visible);
        let y = if self.scroll == 0 {
            max_scroll
        } else {
            max_scroll.saturating_sub(self.scroll)
        };
        let lines = self
            .msg_cache
            .as_ref()
            .map(|c| c.lines.clone())
            .unwrap_or_default();
        f.render_widget(Paragraph::new(lines).scroll((y, 0)), area);

        // Action chips live on virtualized rows: map them back to screen rows.
        if let Some(cache) = self.msg_cache.as_ref() {
            for &(line_idx, _mi) in &cache.assistant_actions {
                let row = line_idx as i32 - y as i32;
                if row < 0 || row >= area.height as i32 {
                    continue;
                }
                let sy = area.y + row as u16;
                self.msg_action_rects.push((
                    Rect {
                        x: area.x + 2,
                        y: sy,
                        width: 7,
                        height: 1,
                    },
                    MsgAction::Retry,
                ));
                self.msg_action_rects.push((
                    Rect {
                        x: area.x + 11,
                        y: sy,
                        width: 6,
                        height: 1,
                    },
                    MsgAction::Copy,
                ));
            }
        }
    }

    /// Centered two-line empty state with a clickable call to action.
    fn draw_empty_state(&mut self, f: &mut Frame, area: Rect) {
        let question = "What do you want to build?";
        let hint = "Type a message below, or press / for commands";
        let chips: [(&str, &str); 2] = [("[Ask anything]", "ask"), ("[New chat]", "new")];
        let chip_row: String = chips.iter().map(|(l, _)| *l).collect::<Vec<_>>().join("  ");
        let w = question
            .chars()
            .count()
            .max(chip_row.chars().count())
            .max(hint.chars().count())
            .min(area.width as usize);
        let h = 3u16.min(area.height);
        let box_area = Rect {
            x: area.x + (area.width - w as u16) / 2,
            y: area.y + (area.height - h) / 2,
            width: w as u16,
            height: h,
        };
        let centered_x =
            |len: usize| -> u16 { box_area.x + (box_area.width.saturating_sub(len as u16)) / 2 };
        f.render_widget(
            Paragraph::new(Span::styled(question, theme::body())),
            Rect {
                x: centered_x(question.chars().count()),
                y: box_area.y,
                width: question.chars().count() as u16,
                height: 1,
            },
        );
        let mut x = centered_x(chip_row.chars().count());
        self.empty_ask_rect = None;
        self.empty_new_rect = None;
        for (label, id) in chips {
            let r = Rect {
                x,
                y: box_area.y + 1,
                width: label.chars().count() as u16,
                height: 1,
            };
            f.render_widget(Paragraph::new(Span::styled(label, theme::accent_text())), r);
            match id {
                "ask" => self.empty_ask_rect = Some(r),
                "new" => self.empty_new_rect = Some(r),
                _ => {}
            }
            x += label.chars().count() as u16 + 2;
        }
        f.render_widget(
            Paragraph::new(Span::styled(hint, theme::subtle())),
            Rect {
                x: centered_x(hint.chars().count()),
                y: box_area.y + 2,
                width: hint.chars().count() as u16,
                height: 1,
            },
        );
    }

    fn draw_input(&mut self, f: &mut Frame, area: Rect) {
        let block = Block::default()
            .borders(Borders::TOP)
            .border_style(theme::border_dim_style())
            .style(Style::default().bg(Palette::bg()));
        let inner = block.inner(area);
        f.render_widget(block, area);
        self.input_rect = Some(inner);
        if inner.width == 0 || inner.height == 0 {
            return;
        }
        let avail = inner.width.saturating_sub(2) as usize;
        let (visible, cur_off) = input_viewport(&self.input, self.cursor, avail);
        f.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled("› ", theme::accent_text()),
                Span::styled(visible, theme::body()),
            ])),
            inner,
        );
        let cx = inner.x + 1 + (cur_off as u16).min(inner.width.saturating_sub(2));
        f.buffer_mut().set_style(
            Rect {
                x: cx,
                y: inner.y,
                width: 1,
                height: 1,
            },
            Style::default()
                .fg(Palette::fg())
                .bg(Palette::surface_alt())
                .add_modifier(Modifier::REVERSED),
        );
    }

    fn draw_rename(&mut self, f: &mut Frame) {
        if self.rename_chat_id.is_none() {
            return;
        }
        let area = f.area();
        let w = area.width.saturating_sub(4).min(50);
        let r = Rect {
            x: area.x + 2,
            y: area.y + 1,
            width: w,
            height: 1,
        };
        f.render_widget(Clear, r);
        f.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled("› ", theme::accent_text()),
                Span::styled(self.rename_buffer.clone(), theme::body()),
                Span::styled("▍", theme::accent_text()),
            ])),
            r,
        );
    }

    fn draw_status(&mut self, f: &mut Frame, area: Rect, tick: u64) {
        if tick.saturating_sub(self.status_set_tick) > 80 {
            self.status.clear();
        }
        let chat = self.active();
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
        let spin = if chat.running {
            format!("{} ", spinner(tick))
        } else {
            String::new()
        };
        let state = if !self.status.is_empty() {
            self.status.clone()
        } else if chat.running {
            "running".to_string()
        } else {
            "ready".to_string()
        };
        let segment = provider_model_segment(&self.config, &prov, &model);
        let left = format!("{spin}{state} · {segment}");
        let limit = self.config.context_limit_tokens.max(1);
        let pct = (chat.last_usage * 100 / limit).min(999);
        let cells = 8usize;
        let filled = (pct * cells / 100).min(cells);
        let ctx_label = format!("ctx {pct}% ");
        let ctx_len = theme::char_len(&ctx_label);
        let gap = "  ";
        // Mouse-first affordances: shortcuts remain, but the chips are discoverable.
        let chips: [(&str, &str); 3] = [
            ("[graph]", "graph"),
            ("[commands]", "commands"),
            ("[help]", "help"),
        ];
        let chip_total: usize = chips
            .iter()
            .map(|(label, _)| label.chars().count() + 1)
            .sum();
        let right_len = ctx_len + cells + theme::char_len(gap) + chip_total;
        let pad = (area.width as usize).saturating_sub(theme::char_len(&left) + right_len);
        let pad = pad.min(area.width as usize);
        let mut spans = vec![
            Span::styled(&left, theme::muted()),
            Span::raw(" ".repeat(pad)),
            Span::styled(ctx_label, theme::subtle()),
            Span::styled("━".repeat(filled), theme::accent_text()),
            Span::styled("─".repeat(cells.saturating_sub(filled)), theme::subtle()),
            Span::raw(gap.to_string()),
        ];
        self.status_action_rects.clear();
        let mut x = area.x
            + (theme::char_len(&left) + pad) as u16
            + (ctx_len + cells + theme::char_len(gap)) as u16;
        for (label, id) in chips {
            spans.push(Span::styled(label, theme::accent_text()));
            self.status_action_rects.push((
                Rect {
                    x,
                    y: area.y,
                    width: label.chars().count() as u16,
                    height: 1,
                },
                id,
            ));
            x += label.chars().count() as u16 + 1;
            spans.push(Span::raw(" "));
        }
        f.render_widget(Paragraph::new(Line::from(spans)), area);
    }

    fn draw_help(&mut self, f: &mut Frame) {
        let area = centered(f.area(), 74, 72);
        // Help is topmost: its [Close] chip replaces any footer chips
        // recorded by the chat layer drawn underneath.
        self.footer_rects.clear();
        f.render_widget(Clear, area);
        let block = theme::popup_block(" Help ");
        let inner = block.inner(area);
        f.render_widget(block, area);
        let text = "\
Enter              send message / run command
/                  slash autocomplete (↑↓ · Tab/Enter · Esc)
Ctrl-P              command palette (search grouped commands)
Ctrl-N / Ctrl-B     new chat / toggle sidebar
Alt-P               pin active chat
Ctrl-W              close active chat
Alt+1..9            switch chat
m / right-click     chat actions (Pin, Rename, Archive, Delete)
Ctrl-C              hard-interrupt running chat (idle: quit)
Alt+C / /compact    compact context now
Ctrl-G / Alt+G      agent graph (G also works on empty input)
F1 or ?             this help

Graph: drag / HJKL / arrows pan · +/- zoom · f fit · 0 reset
       Tab cycles nodes · Enter/click opens node popup
       popup: 1/2/3 tabs · P pause · S stop · W wake · A archive

Only one ember accent marks active things. Status lives on the
bottom line. Notebook tools are on-demand; raw log is immutable.";
        let body = Rect {
            height: inner.height.saturating_sub(1),
            ..inner
        };
        f.render_widget(
            Paragraph::new(
                theme::wrap_text(text, 1, body.width as usize)
                    .into_iter()
                    .map(|l| Line::from(Span::styled(l, theme::body())))
                    .collect::<Vec<_>>(),
            ),
            body,
        );
        if inner.height > 1 {
            let footer = Rect {
                x: inner.x,
                y: inner.y + inner.height - 1,
                width: inner.width,
                height: 1,
            };
            self.draw_footer_line(
                f,
                footer,
                &[("[Close]", FooterAction::Close)],
                "Press any key / click to close",
            );
        }
    }

    // ---------------- Provider modal ----------------

    /// Content-sized modal height: no 26 blank rows under the useful lines.
    /// The model picker is capped at 22 rows total.
    fn modal_content_height(&self) -> u16 {
        let base = match self.modal.stage {
            ModalStage::Presets => {
                9 + presets().len() as u16 + self.config.providers.len().max(1) as u16
            }
            ModalStage::Fields => 11,
            ModalStage::Models => {
                let rows = self.modal.visible.len().min(12) as u16;
                let sections = self.model_sections().len() as u16;
                // 2 borders + filter/blank/header/blank (4) + rows + section
                // headers + gap/footer (2); never exceed 22 rows, never
                // shrink below a usable picker.
                (8 + rows + sections).clamp(12, 22)
            }
            ModalStage::Working => 6,
        };
        let extra = if self.modal.msg.is_empty()
            || matches!(self.modal.stage, ModalStage::Working | ModalStage::Models)
        {
            0
        } else {
            2
        };
        base + extra
    }

    fn draw_provider_modal(&mut self, f: &mut Frame, tick: u64) {
        let full = f.area();
        let w = ((full.width as u32 * 78 / 100) as u16)
            .clamp(48, 100)
            .min(full.width);
        let h = self
            .modal_content_height()
            .min(30)
            .min(full.height.saturating_sub(2))
            .max(4);
        let area = centered_box(full, w, h);
        f.render_widget(Clear, area);
        let title = format!(
            " Provider Setup - {} ",
            match self.modal.stage {
                ModalStage::Presets => "1 choose provider",
                ModalStage::Fields => "2 paste API key",
                ModalStage::Models => "3 pick model",
                ModalStage::Working => "discovering...",
            }
        );
        let block = theme::popup_block(&title);
        let inner = block.inner(area);
        f.render_widget(block, area);
        self.modal_preset_rects.clear();
        self.modal_button_rects.clear();
        self.modal_configured_rects.clear();
        self.modal_field_rects.clear();
        self.modal_model_rects.clear();
        // Topmost overlay this frame: its footer chips replace any recorded
        // by the chat/graph layers drawn underneath.
        self.footer_rects.clear();
        if inner.height == 0 || inner.width == 0 {
            return;
        }

        match self.modal.stage {
            ModalStage::Presets => {
                let mut lines: Vec<Line<'static>> = Vec::new();
                lines.push(Line::from(Span::styled(
                    "Click a provider row, or choose a preset below. No config-file editing.",
                    theme::subtle(),
                )));
                lines.push(Line::from(""));
                lines.push(Line::from(Span::styled(
                    "Configured providers (click to activate):",
                    theme::accent_text(),
                )));
                if self.config.providers.is_empty() {
                    lines.push(Line::from(Span::styled(
                        "  (none configured)",
                        theme::subtle(),
                    )));
                } else {
                    for p in self.config.providers.clone() {
                        let y = inner.y + lines.len() as u16;
                        if y < inner.y + inner.height {
                            self.modal_configured_rects.push((
                                p.id.clone(),
                                Rect {
                                    x: inner.x,
                                    y,
                                    width: inner.width,
                                    height: 1,
                                },
                            ));
                        }
                        let active = p.id == self.config.active_provider;
                        // Fixed columns (id 12 / model 20) so the bracketed
                        // model and trailing label can never collide with
                        // the id; truncation is at word boundaries.
                        let txt = format!(
                            " {} {:<12} [{:<20}] {}",
                            if active { "*" } else { " " },
                            truncate_words(&p.id, 12),
                            truncate_words(&p.model, 20),
                            if active { "active" } else { "" }
                        );
                        lines.push(Line::from(Span::styled(
                            truncate_words(&txt, inner.width as usize),
                            if active {
                                theme::accent_text()
                            } else {
                                theme::muted()
                            },
                        )));
                    }
                }
                lines.push(Line::from(""));
                lines.push(Line::from(Span::styled("Presets:", theme::accent_text())));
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
                    // Fixed-width name (18) / URL (34) columns: the key-env
                    // label starts at a fixed column and can never collide
                    // with a long URL. Word-boundary truncation with `…`.
                    let name = truncate_words(p.name, 18);
                    let url = truncate_words(p.base_url, 34);
                    let txt = format!(
                        "{} {:<18} {:<34} key: {}",
                        if sel { ">" } else { " " },
                        name,
                        url,
                        p.key_env
                    );
                    lines.push(Line::from(Span::styled(
                        // Last-resort clip only: the fixed name/URL fields
                        // above already truncated at word boundaries, and a
                        // word cut here would drop the key-env column.
                        ascii_truncate(&txt, inner.width as usize),
                        if sel { chip_style() } else { theme::muted() },
                    )));
                }
                self.render_modal_lines(f, inner, lines, tick);
            }
            ModalStage::Fields => {
                let p = self.modal.preset();
                let mut lines: Vec<Line<'static>> = Vec::new();
                lines.push(Line::from(Span::styled(
                    format!("{} - {}", p.name, p.base_url),
                    theme::accent_text(),
                )));
                lines.push(Line::from(Span::styled(
                    "Paste an API key. Base URL and model are optional overrides.",
                    theme::muted(),
                )));
                lines.push(Line::from(""));
                // `true` = the value shown is a preset default standing in for
                // an empty override: it renders muted so typed values (body
                // when focused) never read as defaults. The API key value is
                // only ever `mask()` output - bullets plus a char count.
                let fields: [(&str, String, bool); 3] = [
                    (
                        "API key *",
                        mask(&self.modal.api_key),
                        self.modal.api_key.is_empty(),
                    ),
                    (
                        "Base URL",
                        if self.modal.base_url.is_empty() {
                            p.base_url.to_string()
                        } else {
                            self.modal.base_url.clone()
                        },
                        self.modal.base_url.is_empty(),
                    ),
                    (
                        "Model",
                        if self.modal.model.is_empty() {
                            p.default_model.to_string()
                        } else {
                            self.modal.model.clone()
                        },
                        self.modal.model.is_empty(),
                    ),
                ];
                for (i, (label, val, is_default)) in fields.iter().enumerate() {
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
                    let mut spans = vec![
                        Span::styled(
                            if active { ">" } else { " " },
                            if active {
                                theme::accent_text()
                            } else {
                                theme::muted()
                            },
                        ),
                        Span::styled(
                            format!("{label:<20}"),
                            if active {
                                theme::body()
                            } else {
                                theme::muted()
                            },
                        ),
                        Span::styled(
                            truncate_words(val, inner.width.saturating_sub(24) as usize),
                            if *is_default {
                                theme::muted()
                            } else if active {
                                theme::body()
                            } else {
                                theme::muted()
                            },
                        ),
                    ];
                    // Visible ember caret on the masked key field.
                    if active {
                        spans.push(Span::styled("▍", theme::accent_text()));
                    }
                    lines.push(Line::from(spans));
                }
                // The action row is the mouse-first footer appended by
                // `render_modal_lines`: [Discover] [Save with default]
                // [Sign in] [Cancel] chips lead, key hints trail muted.
                lines.push(Line::from(""));
                self.render_modal_lines(f, inner, lines, tick);
            }
            ModalStage::Models => self.draw_model_picker(f, inner),
            ModalStage::Working => {
                let lines = vec![
                    Line::from(Span::styled(
                        format!("{} {}", spinner(tick), self.modal.msg),
                        theme::accent_text(),
                    )),
                    Line::from(""),
                ];
                self.render_modal_lines(f, inner, lines, tick);
            }
        }
    }

    fn render_modal_lines(
        &mut self,
        f: &mut Frame,
        inner: Rect,
        mut lines: Vec<Line<'static>>,
        _tick: u64,
    ) {
        // Mouse-first footer: clickable chips lead the line (recorded in
        // `footer_rects`, dispatched via `apply_footer_action`); key hints
        // trail muted on the same line. No stage footer is hint-only.
        let (chips, hint): (Vec<(&str, FooterAction)>, &str) = match self.modal.stage {
            ModalStage::Presets => (
                vec![
                    ("[Choose preset]", FooterAction::ChoosePreset),
                    ("[Cancel]", FooterAction::Cancel),
                ],
                "Choose a provider to continue — you'll paste your key next",
            ),
            ModalStage::Fields => (
                vec![
                    ("[Discover]", FooterAction::Discover),
                    ("[Save with default]", FooterAction::SaveDefault),
                    ("[Sign in]", FooterAction::SignIn),
                    ("[Cancel]", FooterAction::Cancel),
                ],
                "Enter discover · Tab next field",
            ),
            ModalStage::Models => (
                vec![
                    ("[Select model]", FooterAction::SelectModel),
                    ("[Back]", FooterAction::Back),
                    ("[Sign in]", FooterAction::SignIn),
                ],
                "Enter activate · Esc back",
            ),
            ModalStage::Working => (vec![("[Back]", FooterAction::Back)], "Esc back to fields"),
        };
        // The stage message sits above the footer chips, never below them:
        // the chip line is the last line of the modal.
        if !self.modal.msg.is_empty() && self.modal.stage != ModalStage::Working {
            let needs_gap = lines.last().map(|l| l.width()).unwrap_or(0) > 0;
            if needs_gap {
                lines.push(Line::from(""));
            }
            for l in theme::wrap_text(&self.modal.msg, 0, inner.width as usize) {
                lines.push(Line::from(Span::styled(l, theme::warn_text())));
            }
        }
        let y = inner.y + lines.len() as u16;
        if y < inner.y + inner.height {
            let line = self.footer_line(
                inner.x,
                y,
                inner.x.saturating_add(inner.width),
                &chips,
                hint,
            );
            lines.push(line);
        }
        f.render_widget(Paragraph::new(lines), inner);
    }

    fn draw_model_picker(&mut self, f: &mut Frame, inner: Rect) {
        let panes = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(62), Constraint::Percentage(38)])
            .split(inner);
        let left = panes[0];
        let right = panes[1];
        if left.height < 4 || left.width == 0 {
            return;
        }

        // Fixed columns: MODEL / CTX / PRICE, right-aligned to fixed widths.
        let price_w = (left.width as usize / 6).clamp(7, 10);
        let ctx_w = (left.width as usize / 6).clamp(5, 9);
        let name_w = (left.width as usize)
            .saturating_sub(price_w + ctx_w + 2)
            .max(8);
        let header = format!(
            "{:<name_w$} {:>ctx_w$} {:>price_w$}",
            "MODEL",
            "CTX",
            "PRICE",
            name_w = name_w,
            ctx_w = ctx_w,
            price_w = price_w
        );

        let sections = self.model_sections();
        let mut lines: Vec<Line<'static>> = Vec::new();
        let (filter_text, filter_style) = if self.modal.filter.is_empty() {
            ("Type to filter...".to_string(), theme::subtle())
        } else {
            (self.modal.filter.clone(), theme::body())
        };
        lines.push(Line::from(vec![
            Span::styled("> ", theme::accent_text()),
            Span::styled(filter_text, filter_style),
        ]));
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(header, theme::muted())));
        lines.push(Line::from(""));

        let reserved = lines.len() as u16 + 2; // footer + one gap row
        let max_rows = left.height.saturating_sub(reserved) as usize;
        let mut drawn = 0usize;
        for (label, members) in &sections {
            if drawn >= max_rows {
                break;
            }
            lines.push(Line::from(Span::styled(
                format!("-- {label}"),
                theme::subtle(),
            )));
            drawn += 1;
            for vi in members {
                if drawn >= max_rows {
                    break;
                }
                let pos = self.modal.visible.iter().position(|v| v == vi).unwrap_or(0);
                if pos < self.modal.list_offset {
                    continue;
                }
                let m = &self.modal.discovered[*vi];
                let y = left.y + lines.len() as u16;
                if y < left.y + left.height {
                    self.modal_model_rects.push((
                        pos,
                        Rect {
                            x: left.x,
                            y,
                            width: left.width,
                            height: 1,
                        },
                    ));
                }
                let selected = pos == self.modal.discovered_idx;
                let nm = format!(
                    "{}{}",
                    if selected { ">" } else { " " },
                    truncate_words(&m.name, name_w.saturating_sub(1))
                );
                let ctx = theme::shorten_context(m.context_length.unwrap_or(0));
                let price = price_label(m);
                let row = format!(
                    "{:<name_w$} {:>ctx_w$} {:>price_w$}",
                    nm,
                    ctx,
                    price,
                    name_w = name_w,
                    ctx_w = ctx_w,
                    price_w = price_w
                );
                let style = if selected {
                    chip_style()
                } else if m.deprecated {
                    theme::subtle()
                } else {
                    theme::body()
                };
                lines.push(Line::from(Span::styled(row, style)));
                drawn += 1;
            }
        }
        if drawn == 0 {
            lines.push(Line::from(Span::styled(
                "No models match this filter.",
                theme::subtle(),
            )));
        }
        f.render_widget(Paragraph::new(lines), left);

        // A dim left divider is the only inner border; the outer popup owns the
        // rounded accent language. Surface fill keeps the inspector readable.
        let detail_block = Block::default()
            .borders(Borders::LEFT)
            .border_type(BorderType::Plain)
            .border_style(theme::border_dim_style())
            .style(Style::default().bg(Palette::surface()));
        let detail = detail_block.inner(right);
        f.render_widget(detail_block, right);
        if detail.width == 0 {
            return;
        }
        let doc_w = detail.width.saturating_sub(2) as usize;
        let mut dlines: Vec<Line<'static>> = Vec::new();
        if let Some(m) = self.modal.selected_model().cloned() {
            dlines.push(Line::from(Span::styled(
                m.name.clone(),
                theme::accent_text(),
            )));
            for l in theme::wrap_text(&m.id, 2, doc_w) {
                dlines.push(Line::from(Span::styled(l, theme::muted())));
            }
            dlines.push(Line::from(""));
            let ctx = if m.context_length.unwrap_or(0) == 0 {
                "(no limit)".to_string()
            } else {
                theme::shorten_context(m.context_length.unwrap_or(0))
            };
            let max_out = if m.max_output.unwrap_or(0) == 0 {
                "(no limit)".to_string()
            } else {
                theme::shorten_context(m.max_output.unwrap_or(0))
            };
            let kind = match m.price_kind {
                PriceKind::Free => "free",
                PriceKind::Fixed => "fixed",
                PriceKind::Dynamic => "dynamic",
                PriceKind::Unknown => "unknown",
            };
            for (label, value) in [
                (
                    "Provider",
                    truncate_words(&m.provider, doc_w.saturating_sub(10)),
                ),
                ("Context", ctx),
                ("Max out", max_out),
                ("Price in", price_label(&m)),
                (
                    "Price out",
                    if m.price_kind == PriceKind::Free {
                        "Free".to_string()
                    } else {
                        theme::format_price(m.completion_price)
                    },
                ),
                ("Kind", kind.to_string()),
            ] {
                dlines.push(Line::from(Span::styled(
                    format!("  {label:<9} {value}"),
                    theme::muted(),
                )));
            }
            if m.deprecated {
                dlines.push(Line::from(Span::styled("  DEPRECATED", theme::warn_text())));
            }
            dlines.push(Line::from(""));
            let desc = if m.description.trim().is_empty() {
                "No description available for this model."
            } else {
                &m.description
            };
            for l in theme::wrap_text(desc, 2, doc_w) {
                dlines.push(Line::from(Span::styled(l, theme::body())));
            }
            dlines.push(Line::from(""));
            dlines.push(Line::from(Span::styled(
                format!("  {:<9} {}", "Key", self.modal.preset().key_env),
                theme::subtle(),
            )));
            dlines.push(Line::from(""));
            if self.modal.preset().oauth.is_some() {
                let label = "[Sign in]";
                let sy = detail.y + dlines.len() as u16;
                if sy < detail.y + detail.height {
                    self.modal_button_rects.push((
                        Rect {
                            x: detail.x + 2,
                            y: sy,
                            width: label.chars().count() as u16,
                            height: 1,
                        },
                        "signin".into(),
                    ));
                    dlines.push(Line::from(vec![
                        Span::raw("  "),
                        Span::styled(label, chip_style()),
                        Span::raw("  Ctrl-A"),
                    ]));
                }
            } else {
                dlines.push(Line::from(Span::styled(
                    "  Browser sign-in not available",
                    theme::subtle(),
                )));
            }
        } else {
            dlines.push(Line::from(Span::styled(
                "Type to filter, then select a model.",
                theme::subtle(),
            )));
        }
        f.render_widget(Paragraph::new(dlines), detail);

        if inner.height > 1 {
            let footer = Rect {
                x: inner.x,
                y: inner.y + inner.height - 1,
                width: inner.width,
                height: 1,
            };
            // Mouse-first footer chips lead; key hints trail muted.
            self.draw_footer_line(
                f,
                footer,
                &[
                    ("[Select model]", FooterAction::SelectModel),
                    ("[Back]", FooterAction::Back),
                    ("[Sign in]", FooterAction::SignIn),
                ],
                "Enter activate · Ctrl-A sign in · Esc back",
            );
        }
    }

    /// Partition the filtered model list into readable sections.
    fn model_sections(&self) -> Vec<(String, Vec<usize>)> {
        let mut recent = Vec::new();
        let mut free = Vec::new();
        let mut providers: std::collections::BTreeMap<String, Vec<usize>> =
            std::collections::BTreeMap::new();
        let mut other = Vec::new();
        let active = self.config.active_model.clone();
        let default = self.modal.preset().default_model.to_string();
        for &vi in &self.modal.visible {
            let Some(m) = self.modal.discovered.get(vi) else {
                continue;
            };
            if m.id == active || m.id == default {
                recent.push(vi);
            } else if m.price_kind == PriceKind::Free {
                free.push(vi);
            } else if !m.provider.is_empty() {
                providers.entry(m.provider.clone()).or_default().push(vi);
            } else {
                other.push(vi);
            }
        }
        let mut out = vec![("Recent".to_string(), recent), ("Free".to_string(), free)];
        for (name, v) in providers {
            out.push((name, v));
        }
        if !other.is_empty() {
            out.push(("Other".to_string(), other));
        }
        out
    }

    // ---------------- Graph ----------------

    fn draw_graph(&mut self, f: &mut Frame, tick: u64) {
        self.clamp_graph_offset();
        let area = f.area();
        self.node_rects.clear();
        self.button_rects.clear();
        self.popup_tab_rects.clear();
        self.footer_rects.clear();
        if area.width == 0 || area.height == 0 {
            return;
        }
        let reg = self.graph_registry();
        let root = self.active().agent_id.clone();
        let entries = ui_graph::chat_subtree(&reg, &root);
        let layout = ui_graph::layout_graph(&entries);
        let selection_valid = self
            .graph_selected
            .as_deref()
            .map(|s| layout.nodes.iter().any(|n| n.entry.id == s))
            .unwrap_or(false);
        if !selection_valid {
            self.graph_selected = layout
                .nodes
                .iter()
                .find(|n| n.entry.id == root)
                .or_else(|| layout.nodes.first())
                .map(|n| n.entry.id.clone());
            self.popup_scroll = 0;
        }
        // First draw after entering/fitting the graph: center the layout
        // extent in the canvas. `screen_pos` maps `(p - offset) * zoom +
        // origin`, so centering the scaled extent needs
        // `offset = (scaled - canvas) / (2 * zoom)` per axis (canvas =
        // frame minus the two-cell margins, footer row excluded on Y).
        if self.graph_center_pending {
            let zoom_i = (self.graph_zoom.clamp(1, 3)) as i32;
            let canvas_w = area.width.saturating_sub(4) as i32;
            let canvas_h = area.height.saturating_sub(5) as i32;
            let scaled_w = layout.extent.0.saturating_mul(zoom_i);
            let scaled_h = layout.extent.1.saturating_mul(zoom_i);
            self.graph_offset = (
                (scaled_w - canvas_w) / (2 * zoom_i),
                (scaled_h - canvas_h) / (2 * zoom_i),
            );
            self.graph_center_pending = false;
            self.clamp_graph_offset();
        }
        let origin = (
            area.x.saturating_add(2) as i16,
            area.y.saturating_add(2) as i16,
        );
        let offset = self.graph_offset;
        let zoom = self.graph_zoom;
        let body_bottom = area.y + area.height.saturating_sub(1);

        // Plain parent->child edges first, clipped cell-by-cell to the
        // canvas, in border_dim. Group edges (parent->boundary->lead and
        // peer->lead) are drawn after the boundary fill below, otherwise
        // the boundary surface would erase the segments inside it.
        let by_id: HashMap<&str, &LaidOutNode> = layout
            .nodes
            .iter()
            .map(|n| (n.entry.id.as_str(), n))
            .collect();
        {
            let buf = f.buffer_mut();
            for edge in &layout.edges {
                if edge.kind != EdgeKind::Child {
                    continue;
                }
                let (Some(a), Some(b)) =
                    (by_id.get(edge.from.as_str()), by_id.get(edge.to.as_str()))
                else {
                    continue;
                };
                let (ax, ay) = ui_graph::node_center(a);
                let (bx, by) = ui_graph::node_center(b);
                let (sx, sy) = ui_graph::screen_pos(ax, ay, offset, zoom, origin);
                let (tx, ty) = ui_graph::screen_pos(bx, by, offset, zoom, origin);
                for y in sy.min(ty)..=sy.max(ty) {
                    edge_cell(buf, sx, y, '│', area, body_bottom);
                }
                for x in sx.min(tx)..=sx.max(tx) {
                    edge_cell(buf, x, ty, '─', area, body_bottom);
                }
            }
        }

        // Group boundaries: fill first, then outline, so nodes stay legible.
        for b in &layout.boundaries {
            let (x, y) = ui_graph::screen_pos(b.rect.x, b.rect.y, offset, zoom, origin);
            let w = b.rect.w.saturating_mul(zoom as i32);
            let h = b.rect.h.saturating_mul(zoom as i32);
            if !fits(x, y, w, h, area, body_bottom) {
                continue;
            }
            let block = Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(theme::border_dim_style())
                .style(Style::default().bg(Palette::surface()));
            let r = Rect {
                x: x as u16,
                y: y as u16,
                width: w as u16,
                height: h as u16,
            };
            f.render_widget(block, r);
            // Title drawn over the top border in bright fg with the state in
            // accent - a default-styled Block title on the dark surface was
            // near-illegible. Overlaying a Paragraph keeps the spans exact.
            if w > 4 && h >= 1 {
                let avail = (w - 2) as usize;
                let state_label = b.state.label();
                let rest = format!(
                    " · {} peers{} ",
                    b.peer_count,
                    if b.has_monitor { " [+mon]" } else { "" }
                );
                let plain_len = theme::char_len(" GROUP ")
                    + theme::char_len(state_label)
                    + theme::char_len(&rest);
                let spans: Vec<Span<'static>> = if plain_len <= avail {
                    vec![
                        Span::styled(" GROUP ", Style::default().fg(Palette::fg())),
                        Span::styled(
                            state_label.to_string(),
                            Style::default()
                                .fg(Palette::accent())
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(rest, Style::default().fg(Palette::fg())),
                    ]
                } else {
                    let plain = format!(" GROUP {state_label}{rest}");
                    vec![Span::styled(
                        truncate_words(&plain, avail),
                        Style::default().fg(Palette::fg()),
                    )]
                };
                f.render_widget(
                    Paragraph::new(Line::from(spans)),
                    Rect {
                        x: r.x + 1,
                        y: r.y,
                        width: r.width.saturating_sub(2),
                        height: 1,
                    },
                );
            }
        }

        // Group-internal connectors, drawn over the boundary surface (and
        // under the node boxes, which overwrite only their own borders).
        // Peer->lead: up from the peer's top-center to the gap-row trunk,
        // across to the lead column, then up into the lead's bottom-center.
        // Parent->lead: down from the parent's bottom-center to a channel
        // above the boundary, across to the lead column, then down through
        // a junction glyph on the boundary top into the lead's top-center.
        // The lead sits TITLE_ROWS below the boundary top, so the parent
        // connector's vertical segment fills that title-area row instead of
        // leaving it blank, and the peer trunk fills the gap row between
        // the lead and its peers.
        {
            let buf = f.buffer_mut();
            for edge in &layout.edges {
                match edge.kind {
                    EdgeKind::ReportsTo => {
                        let (Some(peer), Some(lead)) =
                            (by_id.get(edge.from.as_str()), by_id.get(edge.to.as_str()))
                        else {
                            continue;
                        };
                        let trunk_gy = (peer.y_off - 1).max(lead.y_off + crate::ui_graph::NODE_H);
                        let peer_top =
                            ui_graph::screen_pos(peer.cx, peer.y_off, offset, zoom, origin);
                        let trunk_peer =
                            ui_graph::screen_pos(peer.cx, trunk_gy, offset, zoom, origin);
                        let trunk_lead =
                            ui_graph::screen_pos(lead.cx, trunk_gy, offset, zoom, origin);
                        let lead_bottom = ui_graph::screen_pos(
                            lead.cx,
                            lead.y_off + crate::ui_graph::NODE_H - 1,
                            offset,
                            zoom,
                            origin,
                        );
                        for y in trunk_peer.1.min(peer_top.1)..=trunk_peer.1.max(peer_top.1) {
                            edge_cell(buf, peer_top.0, y, '│', area, body_bottom);
                        }
                        for x in trunk_peer.0.min(trunk_lead.0)..=trunk_peer.0.max(trunk_lead.0) {
                            edge_cell(buf, x, trunk_peer.1, '─', area, body_bottom);
                        }
                        for y in trunk_lead.1.min(lead_bottom.1)..=trunk_lead.1.max(lead_bottom.1) {
                            edge_cell(buf, lead_bottom.0, y, '│', area, body_bottom);
                        }
                        let peer_corner = if peer.cx < lead.cx {
                            '└'
                        } else if peer.cx > lead.cx {
                            '┘'
                        } else {
                            '│'
                        };
                        edge_cell(
                            buf,
                            trunk_peer.0,
                            trunk_peer.1,
                            peer_corner,
                            area,
                            body_bottom,
                        );
                        let lead_corner = if peer.cx < lead.cx {
                            '└'
                        } else if peer.cx > lead.cx {
                            '┘'
                        } else {
                            '│'
                        };
                        edge_cell(
                            buf,
                            trunk_lead.0,
                            trunk_lead.1,
                            lead_corner,
                            area,
                            body_bottom,
                        );
                    }
                    EdgeKind::Delegates => {
                        let (Some(parent), Some(lead)) =
                            (by_id.get(edge.from.as_str()), by_id.get(edge.to.as_str()))
                        else {
                            continue;
                        };
                        let Some(boundary) =
                            layout.boundaries.iter().find(|b| b.lead_id == edge.to)
                        else {
                            continue;
                        };
                        let parent_bottom_gy = parent.y_off + crate::ui_graph::NODE_H - 1;
                        let boundary_top_gy = boundary.rect.y;
                        if boundary_top_gy <= parent_bottom_gy {
                            continue;
                        }
                        let mut mid_gy = (parent_bottom_gy + boundary_top_gy) / 2;
                        if mid_gy <= parent_bottom_gy {
                            mid_gy = parent_bottom_gy + 1;
                        }
                        if mid_gy >= boundary_top_gy {
                            mid_gy = boundary_top_gy - 1;
                        }
                        if mid_gy <= parent_bottom_gy || mid_gy >= boundary_top_gy {
                            continue;
                        }
                        let parent_bottom =
                            ui_graph::screen_pos(parent.cx, parent_bottom_gy, offset, zoom, origin);
                        let mid_parent =
                            ui_graph::screen_pos(parent.cx, mid_gy, offset, zoom, origin);
                        let mid_lead = ui_graph::screen_pos(lead.cx, mid_gy, offset, zoom, origin);
                        let lead_top =
                            ui_graph::screen_pos(lead.cx, lead.y_off, offset, zoom, origin);
                        for y in
                            parent_bottom.1.min(mid_parent.1)..=parent_bottom.1.max(mid_parent.1)
                        {
                            edge_cell(buf, parent_bottom.0, y, '│', area, body_bottom);
                        }
                        for x in mid_parent.0.min(mid_lead.0)..=mid_parent.0.max(mid_lead.0) {
                            edge_cell(buf, x, mid_parent.1, '─', area, body_bottom);
                        }
                        for y in mid_lead.1.min(lead_top.1)..=mid_lead.1.max(lead_top.1) {
                            edge_cell(buf, lead_top.0, y, '│', area, body_bottom);
                        }
                        let parent_corner = if lead.cx > parent.cx {
                            '┌'
                        } else if lead.cx < parent.cx {
                            '┐'
                        } else {
                            '│'
                        };
                        edge_cell(
                            buf,
                            mid_parent.0,
                            mid_parent.1,
                            parent_corner,
                            area,
                            body_bottom,
                        );
                        let lead_corner = if parent.cx < lead.cx {
                            '┘'
                        } else if parent.cx > lead.cx {
                            '└'
                        } else {
                            '│'
                        };
                        edge_cell(buf, mid_lead.0, mid_lead.1, lead_corner, area, body_bottom);
                        // Junction where the connector crosses the boundary
                        // top border, aligned with the lead's column.
                        let junction =
                            ui_graph::screen_pos(lead.cx, boundary_top_gy, offset, zoom, origin);
                        edge_cell(buf, junction.0, junction.1, '┼', area, body_bottom);
                    }
                    EdgeKind::Child => {}
                }
            }
        }

        // Nodes: 22x3 single border, status color, role + level title.
        for node in &layout.nodes {
            let x0 = node.cx - crate::ui_graph::NODE_W / 2;
            let (sx, sy) = ui_graph::screen_pos(x0, node.y_off, offset, zoom, origin);
            let w = crate::ui_graph::NODE_W.saturating_mul(zoom as i32);
            let h = crate::ui_graph::NODE_H.saturating_mul(zoom as i32);
            if !fits(sx, sy, w, h, area, body_bottom) {
                continue;
            }
            let r = Rect {
                x: sx as u16,
                y: sy as u16,
                width: w as u16,
                height: h as u16,
            };
            self.node_rects.push((r, node.entry.id.clone()));
            let selected = self.graph_selected.as_deref() == Some(node.entry.id.as_str());
            let status_style = node
                .entry
                .status
                .map(status_style)
                .unwrap_or_else(theme::muted);
            let border = if selected {
                theme::focused_border()
            } else {
                Style::default().fg(status_color(
                    node.entry.status.unwrap_or(AgentStatus::Archived),
                ))
            };
            let block = Block::default()
                .borders(Borders::ALL)
                .border_style(border)
                .style(Style::default().bg(if selected {
                    Palette::accent_soft()
                } else {
                    Palette::bg()
                }))
                .title(node_title(&node.entry));
            let inner = block.inner(r);
            f.render_widget(block, r);
            // The Lead's `SLEEPING (monitor)` label alone nearly fills the
            // single body row, so the wrapped id used to fall off the box
            // and the popup's agent id matched no visible node. Lead bodies
            // drop the `(monitor)` suffix and carry the id short-form
            // (8 chars) on that same row.
            let body = if node.entry.role == GraphRole::Lead {
                format!(
                    "{} {}",
                    node.entry
                        .status
                        .map(|s| s.label().trim_end_matches(" (monitor)"))
                        .unwrap_or("—"),
                    node.entry.id.chars().take(8).collect::<String>()
                )
            } else {
                format!(
                    "{} {}",
                    node.entry.status.map(|s| s.label()).unwrap_or("—"),
                    node.entry.id.chars().take(10).collect::<String>()
                )
            };
            let wrapped = theme::wrap_text(&body, 1, inner.width as usize);
            let lines: Vec<Line<'static>> = wrapped
                .into_iter()
                .take(inner.height as usize)
                .map(|l| Line::from(Span::styled(l, status_style)))
                .collect();
            f.render_widget(Paragraph::new(lines), inner);
        }
        if layout.nodes.is_empty() {
            f.render_widget(
                Paragraph::new(Span::styled(
                    "No agents in this chat yet — send a message first.",
                    theme::subtle(),
                )),
                Rect {
                    x: area.x + 2,
                    y: area.y + 2,
                    width: area.width.saturating_sub(4),
                    height: 1,
                },
            );
        }

        let footer = Rect {
            x: area.x,
            y: body_bottom,
            width: area.width,
            height: 1,
        };
        // Mouse-first footer: zoom/fit/back chips lead, hints trail muted.
        // Suppressed while the node popup is open: the popup owns the
        // bottom line then, so two chip footers never stack on screen.
        if !self.popup_open {
            self.draw_footer_line(
                f,
                footer,
                &[
                    ("[Back]", FooterAction::GraphBack),
                    ("[Zoom -]", FooterAction::ZoomOut),
                    ("[Zoom +]", FooterAction::ZoomIn),
                    ("[Fit]", FooterAction::Fit),
                    ("[Pause]", FooterAction::GraphPause),
                    ("[Stop]", FooterAction::GraphStop),
                    ("[Wake]", FooterAction::GraphWake),
                    ("[Archive]", FooterAction::GraphArchive),
                ],
                "drag pan · click a node · ● group boundary · current chat only",
            );
        }
        if self.popup_open {
            self.draw_node_popup(f, &reg, tick);
        }
    }

    fn draw_node_popup(&mut self, f: &mut Frame, reg: &Registry, tick: u64) {
        let area = centered(f.area(), 72, 70);
        self.popup_rect = Some(area);
        // Popup is topmost this frame: its footer chips replace the graph's.
        self.footer_rects.clear();
        f.render_widget(Clear, area);
        let title = format!(
            " Agent — {} ",
            self.graph_selected
                .as_deref()
                .unwrap_or("none")
                .chars()
                .take(20)
                .collect::<String>()
        );
        let block = theme::popup_block(&title);
        let inner = block.inner(area);
        f.render_widget(block, area);
        if inner.height < 4 {
            return;
        }
        let tabs = [
            (PopupTab::Log, "[1 Log]"),
            (PopupTab::Notebook, "[2 Notebook]"),
            (PopupTab::Actions, "[3 Actions]"),
        ];
        let mut x = inner.x;
        let mut tab_spans = Vec::new();
        self.popup_tab_rects.clear();
        for (tab, label) in tabs {
            let w = theme::char_len(label) as u16 + 1;
            let r = Rect {
                x,
                y: inner.y,
                width: w,
                height: 1,
            };
            self.popup_tab_rects.push((r, tab));
            tab_spans.push(Span::styled(
                format!("{label} "),
                if tab == self.popup_tab {
                    theme::accent_text()
                } else {
                    theme::subtle()
                },
            ));
            x += w;
        }
        f.render_widget(
            Paragraph::new(Line::from(tab_spans)),
            Rect {
                x: inner.x,
                y: inner.y,
                width: inner.width,
                height: 1,
            },
        );
        let content = Rect {
            x: inner.x,
            y: inner.y + 2,
            width: inner.width,
            height: inner.height.saturating_sub(3),
        };
        let Some(id) = self.graph_selected.clone() else {
            return;
        };
        match self.popup_tab {
            PopupTab::Log => {
                let mut text = String::new();
                if let Some(buf) = self.live_buffers.get(&id) {
                    text.push_str(buf);
                }
                if !id.starts_with("group:") {
                    let path = Notebook::load_existing(&id, &notebook_root())
                        .map(|n| n.raw_log_path())
                        .unwrap_or_else(|| notebook_root().join(&id).join("raw_log.jsonl"));
                    let mut raw = std::fs::read_to_string(path).unwrap_or_default();
                    cap_tail(&mut raw, 8000);
                    // Human-readable log: `[exec N]` sections with the raw
                    // output unescaped, never a JSON dump with literal `\n`.
                    let human = humanize_raw_log(&raw);
                    if !text.is_empty() && !human.is_empty() {
                        text.push_str("\n\n");
                    }
                    text.push_str(&human);
                }
                if text.trim().is_empty() {
                    text = "No live stream or raw log yet for this agent.".to_string();
                }
                let lines: Vec<Line<'static>> = popup_display_lines(&text, content.width as usize);
                f.render_widget(
                    Paragraph::new(lines).scroll((self.popup_scroll, 0)),
                    content,
                );
            }
            PopupTab::Notebook => {
                let agent_changed = self.node_cache.as_ref().map(|c| c.0 != id).unwrap_or(false);
                if agent_changed {
                    self.popup_scroll = 0;
                }
                if node_cache_stale(&self.node_cache, &id, tick) {
                    let text = Notebook::load_existing(&id, &notebook_root())
                        .map(|n| n.last_cells_text(20))
                        .unwrap_or_else(|| "No notebook yet for this agent.".to_string());
                    self.node_cache = Some((id.clone(), tick, text));
                }
                let cached = self
                    .node_cache
                    .as_ref()
                    .map(|c| c.2.clone())
                    .unwrap_or_default();
                let lines: Vec<Line<'static>> =
                    popup_display_lines(&cached, content.width as usize);
                f.render_widget(
                    Paragraph::new(lines).scroll((self.popup_scroll, 0)),
                    content,
                );
            }
            PopupTab::Actions => {
                let is_group = id.starts_with("group:");
                let gid = id.strip_prefix("group:").unwrap_or(&id);
                let mut lines: Vec<Line<'static>> = Vec::new();
                if is_group {
                    if let Some(g) = reg.groups.get(gid) {
                        lines.push(Line::from(Span::styled(
                            format!("GROUP {} · {}", g.id, g.state.label()),
                            theme::accent_text(),
                        )));
                        lines.push(Line::from(Span::styled(
                            format!("parent {}", g.parent_agent),
                            theme::muted(),
                        )));
                        lines.push(Line::from(Span::styled(
                            format!("monitor {}", g.monitor.as_deref().unwrap_or("-")),
                            theme::muted(),
                        )));
                        for l in theme::wrap_text(
                            &unescape_display_text(&g.task),
                            1,
                            content.width.saturating_sub(1) as usize,
                        ) {
                            lines.push(Line::from(Span::styled(l, theme::body())));
                        }
                    }
                } else if let Some(a) = reg.agents.get(&id) {
                    lines.push(Line::from(Span::styled(
                        format!("{} · {}", a.id, a.title),
                        theme::accent_text(),
                    )));
                    lines.push(Line::from(Span::styled(
                        format!(
                            "{} · L{} · parent {}",
                            a.status.label(),
                            a.level,
                            a.parent.as_deref().unwrap_or("-")
                        ),
                        status_style(a.status),
                    )));
                    lines.push(Line::from(Span::styled(
                        format!("cwd {}", a.cwd),
                        theme::muted(),
                    )));
                    for l in theme::wrap_text(
                        &unescape_display_text(&a.task),
                        1,
                        content.width.saturating_sub(1) as usize,
                    ) {
                        lines.push(Line::from(Span::styled(l, theme::body())));
                    }
                }
                let actions: Vec<(GraphAction, &'static str)> = if is_group {
                    vec![
                        (GraphAction::GroupRun, "[Resume R]"),
                        (GraphAction::GroupStop, "[Stop S]"),
                        (GraphAction::GroupArchive, "[Archive A]"),
                    ]
                } else {
                    vec![
                        (GraphAction::Pause, "[Pause P]"),
                        (GraphAction::Stop, "[Stop S]"),
                        (GraphAction::Wake, "[Wake W]"),
                        (GraphAction::Archive, "[Archive A]"),
                    ]
                };
                let btn_y = content.y + content.height.saturating_sub(1);
                let mut x = content.x;
                let mut spans = Vec::new();
                for (action, label) in actions {
                    let w = theme::char_len(label) as u16 + 1;
                    if x + w <= content.x + content.width {
                        self.button_rects.push((
                            Rect {
                                x,
                                y: btn_y,
                                width: w,
                                height: 1,
                            },
                            action,
                        ));
                    }
                    spans.push(Span::styled(format!("{label} "), theme::accent_text()));
                    x += w;
                }
                lines.push(Line::from(""));
                let text_area = Rect {
                    height: content.height.saturating_sub(1),
                    ..content
                };
                f.render_widget(
                    Paragraph::new(lines).scroll((self.popup_scroll, 0)),
                    text_area,
                );
                f.render_widget(
                    Paragraph::new(Line::from(spans)),
                    Rect {
                        y: btn_y,
                        height: 1,
                        ..content
                    },
                );
            }
        }
        let footer = Rect {
            x: inner.x,
            y: inner.y + inner.height - 1,
            width: inner.width,
            height: 1,
        };
        // Mouse-first footer: [Close] chip leads (the Actions tab keeps its
        // own Pause/Stop/Wake/Archive buttons above), hints trail muted.
        self.draw_footer_line(
            f,
            footer,
            &[("[Close]", FooterAction::Close)],
            "1/2/3 tabs · P/S/W/A actions · Esc close",
        );
    }

    // ---------------- Floating layers ----------------

    fn draw_cmd_overlay(&mut self, f: &mut Frame) {
        self.cmd_rects.clear();
        let Some(overlay) = self.cmd_overlay.as_ref() else {
            return;
        };
        let Some(input) = self.input_rect else {
            return;
        };
        self.footer_rects.clear();
        let shown = overlay.matches.len().min(7);
        let h = (shown as u16 + 5).clamp(5, 12);
        let w = input.width.clamp(24, 64);
        // One row of breathing room above the input's single top hairline.
        let y = input.y.saturating_sub(h + 1);
        let area = Rect {
            x: input.x,
            y,
            width: w,
            height: h,
        };
        f.render_widget(Clear, area);
        let block = theme::popup_block(" Commands ");
        let inner = block.inner(area);
        f.render_widget(block, area);
        if inner.height == 0 {
            return;
        }
        // Fixed columns: selector (1) + name/args column + 1-space gutter +
        // description column. The name column is sized from the popup width
        // (never from the individual command), so a long name truncates
        // inside its column instead of colliding with the description.
        let total_w = inner.width as usize;
        let name_col = (total_w / 3)
            .clamp(12, 22)
            .min(total_w.saturating_sub(4).max(6));
        let desc_w = total_w.saturating_sub(1 + name_col + 1);
        let limit = inner.height.saturating_sub(2) as usize; // gap + footer
        let mut lines: Vec<Line<'static>> = Vec::new();
        if overlay.matches.is_empty() {
            lines.push(Line::from(Span::styled(
                "no matching commands",
                theme::subtle(),
            )));
        }
        for (pos, &idx) in overlay.matches.iter().take(limit).enumerate() {
            let cmd = &self.cmds[idx];
            let y = inner.y + lines.len() as u16;
            self.cmd_rects.push((
                Rect {
                    x: inner.x,
                    y,
                    width: inner.width,
                    height: 1,
                },
                idx,
            ));
            let selected = pos == overlay.selected;
            let args = command_args(cmd);
            let left_src = if args.is_empty() {
                format!("/{}", cmd.name)
            } else {
                format!("/{} {}", cmd.name, args)
            };
            let left = truncate_words(&left_src, name_col);
            let mut spans = vec![
                Span::styled(if selected { ">" } else { " " }, theme::accent_text()),
                Span::styled(format!("{left:<name_col$}"), theme::accent_text()),
                Span::raw(" "),
            ];
            let desc = if cmd.description.trim().is_empty() {
                format!("Run /{}", cmd.name)
            } else {
                cmd.description.clone()
            };
            spans.push(Span::styled(
                format!("{:<desc_w$}", truncate_words(&desc, desc_w)),
                theme::muted(),
            ));
            lines.push(Line::from(spans).style(if selected {
                chip_style()
            } else {
                Style::default()
            }));
        }
        lines.push(Line::from(""));
        let fy = inner.y + lines.len() as u16;
        if fy < inner.y + inner.height {
            let line = self.footer_line(
                inner.x,
                fy,
                inner.x.saturating_add(inner.width),
                &[
                    ("[Insert]", FooterAction::Insert),
                    ("[Dismiss]", FooterAction::Dismiss),
                ],
                "Tab/Enter insert · Esc dismiss",
            );
            lines.push(line);
        }
        f.render_widget(Paragraph::new(lines), inner);
    }

    fn draw_chat_menu(&mut self, f: &mut Frame) {
        self.menu_rects.clear();
        let Some(menu) = self.chat_menu.as_ref() else {
            return;
        };
        let anchor = self.menu_anchor.unwrap_or_else(|| Rect {
            x: f.area().x + 2,
            y: f.area().y + 2,
            width: 1,
            height: 1,
        });
        // Wide enough for the one-line hint below to render uncut; the
        // labels themselves are short.
        let hint = "↑↓ select · Enter · Esc close · click an item";
        let want_w = (theme::char_len(hint) as u16).saturating_add(4);
        let w = want_w
            .clamp(24, 64)
            .min(f.area().width.saturating_sub(2).max(12));
        // Content-sized: 7 labels (incl. Delete) + gap + hint row + 2 border
        // rows. The old fixed 8-row box clipped Delete out entirely.
        let h = 11u16.min(f.area().height.saturating_sub(2).max(5));
        let x = anchor
            .x
            .min(f.area().x + f.area().width.saturating_sub(w + 1));
        let y = anchor
            .y
            .saturating_add(1)
            .min(f.area().y + f.area().height.saturating_sub(h + 1));
        let area = Rect {
            x,
            y,
            width: w,
            height: h,
        };
        f.render_widget(Clear, area);
        let block = theme::popup_block(" Chat ");
        let inner = block.inner(area);
        f.render_widget(block, area);
        let labels = [
            "Pin / Unpin",
            "Rename",
            "Share",
            "Lock",
            "Move to project",
            "Archive",
            "Delete",
        ];
        let mut lines = Vec::new();
        for (i, label) in labels.iter().enumerate() {
            if i as u16 >= inner.height {
                break;
            }
            let r = Rect {
                x: inner.x,
                y: inner.y + i as u16,
                width: inner.width,
                height: 1,
            };
            self.menu_rects.push((r, i));
            let style = if i == menu.selected {
                theme::selected_row()
            } else if i == 6 {
                theme::error_text()
            } else if i == 2 || i == 4 {
                theme::subtle()
            } else {
                theme::body()
            };
            lines.push(Line::from(Span::styled(
                format!("{}{}", if i == menu.selected { "› " } else { "  " }, label),
                style,
            )));
        }
        // One muted hint line at the bottom of the menu (below a gap row):
        // how to select, confirm, and dismiss without a mouse.
        if inner.height >= 9 {
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(hint, theme::muted())));
        }
        f.render_widget(Paragraph::new(lines), inner);
    }

    fn draw_palette(&mut self, f: &mut Frame) {
        self.palette_rects.clear();
        let Some(state) = self.palette.as_ref() else {
            return;
        };
        let full = f.area();
        if full.width < 24 || full.height < 10 {
            return;
        }
        self.footer_rects.clear();

        // Flatten matches into display rows (category header or item), in
        // category order. The visible window is then recomputed from the
        // selected row every frame, so the selected item is always on
        // screen - never a fixed start-of-list slice that can hide it while
        // Preview describes it.
        enum PaletteRow {
            Header(String),
            Item(usize),
        }
        let mut rows: Vec<PaletteRow> = Vec::new();
        for cat in commands::categories() {
            let members: Vec<usize> = state
                .matches
                .iter()
                .copied()
                .filter(|&idx| {
                    self.cmds
                        .get(idx)
                        .map(|c| c.category == *cat)
                        .unwrap_or(false)
                })
                .collect();
            if !members.is_empty() {
                rows.push(PaletteRow::Header(
                    commands::category_label(*cat).to_string(),
                ));
                rows.extend(members.into_iter().map(PaletteRow::Item));
            }
        }
        // Panel height is content-capped at 14 rows: query/blank (2) plus
        // blank/preview/blank/footer (4) plus the 2 border rows leave room
        // for at most `max_display` header/item rows inside that cap.
        let max_h = 14u16.min(full.height.saturating_sub(2).max(5));
        let max_display = (max_h as usize).saturating_sub(8).max(1);
        let selected_idx = state.matches.get(state.selected).copied();
        let selected_row = selected_idx
            .and_then(|want| {
                rows.iter()
                    .position(|r| matches!(r, PaletteRow::Item(idx) if *idx == want))
            })
            .unwrap_or(0);
        let (win_start, win_end) = palette_visible_range(selected_row, max_display, rows.len());
        let visible = &rows[win_start..win_end.min(rows.len())];
        // query + blank + visible rows + blank + preview + blank + footer
        // + 2 borders (+1 for the "no matching commands" row when empty)
        let need = 8 + visible.len() + if rows.is_empty() { 1 } else { 0 };
        let w = ((full.width as u32 * 88 / 100) as u16)
            .clamp(36, 76)
            .min(full.width);
        let h = (need as u16).clamp(5, max_h.max(5));
        let area = centered_box(full, w, h);
        f.render_widget(Clear, area);
        let block = theme::popup_block(" Commands ");
        let inner = block.inner(area);
        f.render_widget(block, area);
        if inner.height < 3 {
            return;
        }

        let mut lines: Vec<Line<'static>> = Vec::new();
        let count = format!("{} matches", state.matches.len());
        let (query, query_style) = if state.query.is_empty() {
            ("Type a command...".to_string(), theme::subtle())
        } else {
            (state.query.clone(), theme::body())
        };
        let q_w = (inner.width as usize).saturating_sub(count.chars().count() + 2);
        let q = ascii_truncate(&query, q_w);
        let pad =
            (inner.width as usize).saturating_sub(2 + q.chars().count() + count.chars().count());
        lines.push(Line::from(vec![
            Span::styled("> ", theme::accent_text()),
            Span::styled(q, query_style),
            Span::raw(" ".repeat(pad)),
            Span::styled(count, theme::subtle()),
        ]));
        lines.push(Line::from(""));

        for row in visible {
            match row {
                PaletteRow::Header(label) => {
                    lines.push(Line::from(Span::styled(
                        format!("-- {}", label),
                        theme::subtle(),
                    )));
                }
                PaletteRow::Item(idx) => {
                    let idx = *idx;
                    let cmd = &self.cmds[idx];
                    let y = inner.y + lines.len() as u16;
                    self.palette_rects.push((
                        Rect {
                            x: inner.x,
                            y,
                            width: inner.width,
                            height: 1,
                        },
                        idx,
                    ));
                    let pos = state.matches.iter().position(|m| *m == idx).unwrap_or(0);
                    let selected = pos == state.selected;
                    // Only the selected row wears the ember wash/rail/name;
                    // every other row is plain body text so selection reads
                    // at a glance. The wash spans name and description.
                    let rail_style = if selected {
                        chip_style()
                    } else {
                        theme::subtle()
                    };
                    let name_style = if selected {
                        chip_style()
                    } else {
                        theme::body()
                    };
                    let desc_style = if selected {
                        Style::default()
                            .fg(Palette::fg_muted())
                            .bg(Palette::accent_soft())
                    } else {
                        theme::muted()
                    };
                    let name = truncate_words(&format!("/{}", cmd.name), 23);
                    let desc = if cmd.description.trim().is_empty() {
                        format!("Run /{}", cmd.name)
                    } else {
                        cmd.description.clone()
                    };
                    let right_w = inner.width.saturating_sub(26) as usize;
                    lines.push(
                        Line::from(vec![
                            Span::styled(if selected { ">" } else { " " }, rail_style),
                            Span::styled(format!("{name:<23}"), name_style),
                            Span::styled(" ", desc_style),
                            Span::styled(
                                format!("{:<right_w$}", truncate_words(&desc, right_w)),
                                desc_style,
                            ),
                        ])
                        .style(if selected {
                            Style::default().bg(Palette::accent_soft())
                        } else {
                            Style::default()
                        }),
                    );
                }
            }
        }
        if rows.is_empty() {
            lines.push(Line::from(Span::styled(
                "no matching commands",
                theme::subtle(),
            )));
        }

        lines.push(Line::from(""));
        if let Some(&idx) = state.matches.get(state.selected) {
            let cmd = &self.cmds[idx];
            let desc = if cmd.description.trim().is_empty() {
                format!("Run /{}", cmd.name)
            } else {
                cmd.description.clone()
            };
            // Preview names the selected command itself; that row is in the
            // visible window above by construction.
            let prefix = format!("  Preview: /{} - ", cmd.name);
            let avail = (inner.width as usize).saturating_sub(prefix.chars().count());
            lines.push(Line::from(Span::styled(
                format!("{}{}", prefix, truncate_words(&desc, avail)),
                theme::subtle(),
            )));
        } else {
            lines.push(Line::from(Span::styled(
                "  Preview: no command selected",
                theme::subtle(),
            )));
        }
        lines.push(Line::from(""));
        let fy = inner.y + lines.len() as u16;
        if fy < inner.y + inner.height {
            let line = self.footer_line(
                inner.x,
                fy,
                inner.x.saturating_add(inner.width),
                &[
                    ("[Run]", FooterAction::Run),
                    ("[Close]", FooterAction::Close),
                ],
                "Enter run · Esc close · click a row",
            );
            lines.push(line);
        }
        f.render_widget(Paragraph::new(lines), inner);
    }

    fn draw_picker(&mut self, f: &mut Frame) {
        self.picker_rects.clear();
        let Some(state) = self.picker.as_ref() else {
            return;
        };
        self.footer_rects.clear();
        let full = f.area();
        let h = (state.options.len() as u16 + 3).clamp(5, 12);
        let w = 40u16.min(full.width.saturating_sub(4).max(20));
        let c = centered(full, 100, 100);
        let area = Rect {
            x: c.x
                .saturating_add(full.width.saturating_sub(w) / 2)
                .min(full.x + full.width.saturating_sub(w)),
            y: c.y
                .saturating_add(full.height.saturating_sub(h) / 2)
                .min(full.y + full.height.saturating_sub(h)),
            width: w,
            height: h,
        };
        f.render_widget(Clear, area);
        let block = theme::popup_block(&format!(" {} ", state.title));
        let inner = block.inner(area);
        f.render_widget(block, area);
        let mut lines = Vec::new();
        for (i, opt) in state.options.iter().enumerate() {
            if i as u16 >= inner.height.saturating_sub(1) {
                break;
            }
            let r = Rect {
                x: inner.x,
                y: inner.y + i as u16,
                width: inner.width,
                height: 1,
            };
            self.picker_rects.push((r, i));
            lines.push(Line::from(Span::styled(
                format!(
                    "{}{}",
                    if i == state.selected { "› " } else { "  " },
                    truncate_words(opt, inner.width.saturating_sub(2) as usize)
                ),
                if i == state.selected {
                    theme::selected_row()
                } else {
                    theme::body()
                },
            )));
        }
        if inner.height > 1 {
            let fy = inner.y + lines.len() as u16;
            if fy < inner.y + inner.height {
                let line = self.footer_line(
                    inner.x,
                    fy,
                    inner.x.saturating_add(inner.width),
                    &[
                        ("[Apply]", FooterAction::ApplyPicker),
                        ("[Dismiss]", FooterAction::Dismiss),
                    ],
                    "Enter apply · Esc close",
                );
                lines.push(line);
            }
        }
        f.render_widget(Paragraph::new(lines), inner);
    }
}

// ---------------- Free helpers ----------------

fn spinner(tick: u64) -> &'static str {
    SPINNER[(tick / 3 % SPINNER.len() as u64) as usize]
}

fn popup_tab_from_key(code: KeyCode) -> Option<PopupTab> {
    match code {
        KeyCode::Char('1') => Some(PopupTab::Log),
        KeyCode::Char('2') => Some(PopupTab::Notebook),
        KeyCode::Char('3') => Some(PopupTab::Actions),
        _ => None,
    }
}

fn status_color(s: AgentStatus) -> ratatui::style::Color {
    match s {
        AgentStatus::Running => Palette::success(),
        AgentStatus::SleepingMonitor => Palette::info(),
        AgentStatus::Paused => Palette::warn(),
        AgentStatus::Stopped | AgentStatus::Archived => Palette::error(),
        AgentStatus::Completed => Palette::fg_muted(),
    }
}

fn status_style(s: AgentStatus) -> Style {
    Style::default().fg(status_color(s))
}

fn node_title(e: &SubtreeEntry) -> String {
    let l = e.depth;
    match e.role {
        GraphRole::Root => format!(" main · L{l} "),
        GraphRole::Lead => format!(
            " Lead{} · L{l} ",
            if e.is_monitor { " (Monitor)" } else { "" }
        ),
        GraphRole::Peer(n) => format!(" peer {n} · L{l} "),
        GraphRole::Subagent => format!(" subagent · L{l} "),
        GraphRole::Boundary => String::new(),
    }
}

/// Draw one graph edge cell in `border_dim`, clipped to the canvas. The
/// style patch changes only the foreground, preserving the cell background
/// (canvas bg outside a boundary, surface inside it).
fn edge_cell(buf: &mut Buffer, x: i16, y: i16, ch: char, area: Rect, bottom: u16) {
    if !in_canvas(x, y, area, bottom) {
        return;
    }
    let cell = &mut buf[(x as u16, y as u16)];
    cell.set_char(ch);
    cell.set_style(Style::default().fg(Palette::border_dim()));
}

fn in_canvas(x: i16, y: i16, area: Rect, bottom: u16) -> bool {
    let (ax, ay) = (i32::from(area.x), i32::from(area.y));
    let (ar, ab) = (ax + i32::from(area.width), i32::from(bottom));
    i32::from(x) >= ax && i32::from(x) < ar && i32::from(y) >= ay && i32::from(y) < ab
}

fn fits(x: i16, y: i16, w: i32, h: i32, area: Rect, bottom: u16) -> bool {
    if w <= 0 || h <= 0 {
        return false;
    }
    let x1 = x as i32 + w;
    let y1 = y as i32 + h;
    x >= area.x as i16
        && y >= area.y as i16
        && x1 <= (area.x + area.width) as i32
        && y1 <= bottom as i32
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

/// Visible `[start, end)` window of `capacity` rows over `total` palette
/// rows, recomputed from the selected row every frame so the selected item
/// is always inside the window (and therefore on screen). Stateless - the
/// previous offset is not carried, so moving the selection can never leave
/// it scrolled out of view.
fn palette_visible_range(selected_row: usize, capacity: usize, total: usize) -> (usize, usize) {
    if total == 0 || capacity == 0 {
        return (0, 0);
    }
    let start = scroll_offset_for(selected_row, 0, capacity, total);
    (start, (start + capacity).min(total))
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

fn node_cache_stale(cache: &Option<(String, u64, String)>, agent_id: &str, tick: u64) -> bool {
    match cache {
        None => true,
        Some((id, t, _)) => id != agent_id || tick.saturating_sub(*t) >= 10,
    }
}

fn sorted_chat_id(chats: &[ChatSession], n: usize) -> Option<String> {
    if n == 0 {
        return None;
    }
    sorted_chat_indices(chats)
        .get(n - 1)
        .map(|&i| chats[i].id.clone())
}

fn truncate_title(s: &str) -> String {
    let one = s.lines().next().unwrap_or(s);
    theme::truncate_silent(one, 32)
}

fn mask(s: &str) -> String {
    if s.is_empty() {
        "(paste key here)".to_string()
    } else {
        format!(
            "{} ({} chars)",
            "•".repeat(s.chars().count().min(24)),
            s.chars().count()
        )
    }
}

/// Status/`/status` provider segment: `model@provider`, falling back to the
/// configured provider model, then the preset default, then `—`. With no
/// provider at all it is the literal `no provider` - never placeholders
/// like `-@-`.
fn provider_model_segment(config: &Config, prov: &str, model: &str) -> String {
    if prov.is_empty() {
        return "no provider".to_string();
    }
    if !model.is_empty() {
        return format!("{model}@{prov}");
    }
    if let Some(p) = config
        .providers
        .iter()
        .find(|p| p.id == prov && !p.model.is_empty())
    {
        return format!("{}@{prov}", p.model);
    }
    let preset_list = presets();
    if let Some(p) = preset_list.iter().find(|p| p.id == prov) {
        return format!("{}@{prov}", p.default_model);
    }
    format!("—@{prov}")
}

/// Ember-on-accent-soft chip: selected rows and clickable controls.
fn chip_style() -> Style {
    Style::default()
        .fg(Palette::accent())
        .bg(Palette::accent_soft())
}

/// ASCII-safe truncation ("..." rather than an ellipsis glyph) for surfaces
/// where a capture harness may garble non-ASCII punctuation.
fn ascii_truncate(s: &str, max: usize) -> String {
    if theme::char_len(s) <= max {
        return s.to_string();
    }
    if max == 0 {
        return String::new();
    }
    if max <= 3 {
        return ".".repeat(max);
    }
    let mut out: String = s.chars().take(max - 3).collect();
    out.push_str("...");
    out
}

/// Word-boundary truncation: if `s` fits within `max` chars return it as-is;
/// otherwise take `max - 1` chars, cut back to the last space inside that
/// head (when there is one), trim, and append a single `…`. The result is
/// never longer than `max` chars.
fn truncate_words(s: &str, max: usize) -> String {
    if theme::char_len(s) <= max {
        return s.to_string();
    }
    if max == 0 {
        return String::new();
    }
    if max == 1 {
        return "…".to_string();
    }
    let head: String = s.chars().take(max - 1).collect();
    let mut out = match head.rfind(' ') {
        Some(i) if i > 0 => head[..i].trim_end().to_string(),
        _ => head.clone(),
    };
    if out.is_empty() {
        out = head.trim_start().to_string();
    }
    out.push('…');
    out
}

/// Turn literal escape sequences (`\n`, `\r\n`, `\t`, `\\`, `\"`) left over
/// from JSON-encoded log text into real characters, so popup text renders
/// as lines instead of showing backslash escapes.
fn unescape_display_text(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c != '\\' {
            out.push(c);
            i += 1;
            continue;
        }
        if i + 1 >= chars.len() {
            out.push('\\');
            break;
        }
        match chars[i + 1] {
            'n' => {
                out.push('\n');
                i += 2;
            }
            't' => {
                out.push('\t');
                i += 2;
            }
            'r' if i + 3 < chars.len() && chars[i + 2] == '\\' && chars[i + 3] == 'n' => {
                out.push('\n');
                i += 4;
            }
            'r' => {
                out.push('\n');
                i += 2;
            }
            '\\' => {
                out.push('\\');
                i += 2;
            }
            '"' => {
                out.push('"');
                i += 2;
            }
            '\'' => {
                out.push('\'');
                i += 2;
            }
            other => {
                out.push('\\');
                out.push(other);
                i += 2;
            }
        }
    }
    out
}

/// Flush one paragraph chunk (consecutive non-empty lines) into `out`.
/// A chunk whose normalized text already appeared above in this render -
/// the posted prompt repeated verbatim at the head of successive exec
/// sections, say - collapses to one muted `— same as above —` line instead
/// of repeating the whole section. First occurrences always render in full.
fn flush_popup_chunk(
    chunk: &[String],
    width: usize,
    out: &mut Vec<Line<'static>>,
    seen: &mut Vec<String>,
) {
    if chunk.is_empty() {
        return;
    }
    let key = chunk
        .iter()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect::<Vec<_>>()
        .join("\n");
    if key != "---" && seen.contains(&key) {
        out.push(Line::from(Span::styled(
            " — same as above —",
            theme::muted(),
        )));
        return;
    }
    seen.push(key);
    for logical in chunk {
        let trimmed = logical.trim();
        let header = trimmed == "---"
            || (trimmed.ends_with(':')
                && theme::char_len(trimmed) <= 48
                && trimmed.split_whitespace().count() <= 6);
        let style = if header {
            theme::muted()
        } else {
            theme::body()
        };
        for l in theme::wrap_text(logical, 1, width) {
            out.push(Line::from(Span::styled(l, style)));
        }
    }
}

/// Render popup body text: unescape literal `\n`/`\t` sequences, wrap at
/// word boundaries to `width`, mute section-header lines (short lines
/// ending in `:`, `[exec N]` markers, `---` separators), collapse runs of
/// blank lines to one separator, and dedupe repeated sections (see
/// `flush_popup_chunk`). Applied by both the Log and Notebook tabs, whose
/// contents otherwise repeat the same posted prompts verbatim.
fn popup_display_lines(text: &str, width: usize) -> Vec<Line<'static>> {
    let clean = unescape_display_text(text);
    let mut out: Vec<Line<'static>> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    let mut chunk: Vec<String> = Vec::new();
    let mut blank_pending = false;
    for logical in clean.split('\n') {
        let trimmed = logical.trim();
        if trimmed.starts_with("[exec ") {
            flush_popup_chunk(&chunk, width, &mut out, &mut seen);
            chunk.clear();
            if blank_pending && !out.is_empty() {
                out.push(Line::from(Span::styled(" ", theme::body())));
            }
            blank_pending = false;
            for l in theme::wrap_text(logical, 1, width) {
                out.push(Line::from(Span::styled(l, theme::muted())));
            }
            continue;
        }
        if trimmed.is_empty() {
            flush_popup_chunk(&chunk, width, &mut out, &mut seen);
            chunk.clear();
            blank_pending = true;
            continue;
        }
        if blank_pending {
            if !out.is_empty() {
                out.push(Line::from(Span::styled(" ", theme::body())));
            }
            blank_pending = false;
        }
        chunk.push(logical.to_string());
    }
    flush_popup_chunk(&chunk, width, &mut out, &mut seen);
    out
}

/// Human-readable form of `raw_log.jsonl`: each entry contributes its
/// `raw_unstripped_output` (already unescaped by JSON parsing) under an
/// `[exec N]` header instead of a raw JSON dump. Unparseable lines fall
/// back to plain unescaping.
fn humanize_raw_log(raw: &str) -> String {
    let mut out = String::new();
    for line in raw.lines() {
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<serde_json::Value>(line) {
            Ok(v) => {
                if let Some(text) = v.get("raw_unstripped_output").and_then(|x| x.as_str()) {
                    if let Some(id) = v.get("exec_id") {
                        out.push_str(&format!("[exec {id}]\n"));
                    }
                    out.push_str(text);
                    if !text.ends_with('\n') {
                        out.push('\n');
                    }
                } else {
                    out.push_str(&unescape_display_text(line));
                    out.push('\n');
                }
            }
            Err(_) => {
                out.push_str(&unescape_display_text(line));
                out.push('\n');
            }
        }
    }
    out
}

/// Arguments shown after the command name in the slash popup. The catalog's
/// `hint` is `/name [args]`; only the trailing arguments belong in this column.
fn command_args(cmd: &CommandEntry) -> String {
    let hint = cmd.hint.trim().trim_start_matches('/');
    match hint.find(char::is_whitespace) {
        Some(i) => hint[i..].trim().to_string(),
        None => String::new(),
    }
}

fn price_label(m: &ModelInfo) -> String {
    if m.price_kind == PriceKind::Free {
        "Free".to_string()
    } else {
        theme::format_price(m.prompt_price)
    }
}

fn centered_box(area: Rect, w: u16, h: u16) -> Rect {
    let w = w.min(area.width);
    let h = h.min(area.height);
    Rect {
        x: area.x + (area.width - w) / 2,
        y: area.y + (area.height - h) / 2,
        width: w,
        height: h,
    }
}

/// Best-effort clipboard write. Tries the common X11 and macOS helpers and
/// reports whether any of them accepted the text.
fn copy_to_clipboard(text: &str) -> bool {
    use std::io::Write as _;
    for (program, args) in [
        ("xclip", &["-selection", "clipboard"][..]),
        ("pbcopy", &[][..]),
    ] {
        let Ok(mut child) = std::process::Command::new(program)
            .args(args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
        else {
            continue;
        };
        if let Some(mut stdin) = child.stdin.take() {
            if stdin.write_all(text.as_bytes()).is_ok() {
                drop(stdin); // close the pipe so the helper can flush
                let _ = child.wait();
                return true;
            }
        }
        let _ = child.kill();
    }
    false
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::AgentState;
    use std::sync::Once;

    fn test_home() -> std::path::PathBuf {
        static ONCE: Once = Once::new();
        let dir = std::env::temp_dir().join(format!("agent0-tui-test-{}", std::process::id()));
        ONCE.call_once(|| std::env::set_var("AGENT0_HOME", &dir));
        let _ = std::fs::create_dir_all(&dir);
        dir
    }

    fn make_agent(id: &str, level: u32, parent: Option<&str>) -> AgentState {
        AgentState {
            id: id.to_string(),
            level,
            parent: parent.map(str::to_string),
            job_group: None,
            title: format!("title-{id}"),
            task: String::new(),
            status: AgentStatus::Running,
            cwd: "/tmp".to_string(),
            worktree: None,
            notebook_dir: String::new(),
            is_monitor: false,
            paused_mid_run: false,
            created_unix: 0,
            last_activity_unix: 0,
            wake_note: None,
            compact_requested: false,
        }
    }

    #[test]
    fn graph_subtree_layout_levels_and_spread() {
        let _home = test_home();
        let mut reg = Registry::default();
        reg.agents
            .insert("main".into(), make_agent("main", 0, None));
        reg.agents
            .insert("a".into(), make_agent("a", 1, Some("main")));
        reg.agents
            .insert("b".into(), make_agent("b", 1, Some("main")));
        reg.agents
            .insert("other".into(), make_agent("other", 0, None));
        let entries = ui_graph::chat_subtree(&reg, "main");
        let ids: Vec<&str> = entries.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, vec!["main", "a", "b"]);
        let layout = ui_graph::layout_graph(&entries);
        let root = layout.nodes.iter().find(|n| n.entry.id == "main").unwrap();
        let a = layout.nodes.iter().find(|n| n.entry.id == "a").unwrap();
        let b = layout.nodes.iter().find(|n| n.entry.id == "b").unwrap();
        assert_eq!(root.y_off, 0);
        assert!(a.y_off > root.y_off && b.y_off > root.y_off);
        assert_ne!(a.cx, b.cx);
        assert!(layout.extent.0 > 0 && layout.extent.1 > 0);
    }

    #[test]
    fn graph_layout_has_group_boundary() {
        let _home = test_home();
        let mut reg = Registry::default();
        reg.agents
            .insert("main".into(), make_agent("main", 0, None));
        let mut lead = make_agent("lead", 1, Some("main"));
        lead.is_monitor = true;
        lead.job_group = Some("g".into());
        reg.agents.insert("lead".into(), lead);
        let mut peer = make_agent("p1", 1, Some("main"));
        peer.job_group = Some("g".into());
        reg.agents.insert("p1".into(), peer);
        reg.groups.insert(
            "g".into(),
            crate::agent::JobGroup {
                id: "g".into(),
                parent_agent: "main".into(),
                state: JobGroupState::Running,
                monitor: Some("lead".into()),
                peers: vec!["p1".into()],
                task: "group task".into(),
                disjoint_paths: vec![],
                worktree_isolated: false,
                created_unix: 0,
            },
        );
        let entries = ui_graph::chat_subtree(&reg, "main");
        assert!(entries
            .iter()
            .any(|e| e.id == "group:g" && e.role == GraphRole::Boundary));
        let layout = ui_graph::layout_graph(&entries);
        assert_eq!(layout.boundaries.len(), 1);
        let b = &layout.boundaries[0];
        assert_eq!(b.member_ids.len(), 2);
        assert_eq!(b.lead_id, "lead");
        let lead_node = layout.nodes.iter().find(|n| n.entry.id == "lead").unwrap();
        let (x, y) = ui_graph::node_center(lead_node);
        assert!(x >= b.rect.x && x < b.rect.x + b.rect.w);
        assert!(y >= b.rect.y && y < b.rect.y + b.rect.h);
    }

    #[test]
    fn graph_toggle_key_mapping() {
        assert!(App::graph_toggle_key(
            KeyCode::Char('G'),
            KeyModifiers::ALT,
            false
        ));
        assert!(App::graph_toggle_key(
            KeyCode::Char('g'),
            KeyModifiers::ALT,
            false
        ));
        assert!(App::graph_toggle_key(
            KeyCode::Char('G'),
            KeyModifiers::CONTROL,
            false
        ));
        assert!(App::graph_toggle_key(
            KeyCode::Char('G'),
            KeyModifiers::NONE,
            true
        ));
        assert!(!App::graph_toggle_key(
            KeyCode::Char('G'),
            KeyModifiers::NONE,
            false
        ));
        assert!(!App::graph_toggle_key(
            KeyCode::Char('g'),
            KeyModifiers::NONE,
            true
        ));
        assert!(!App::graph_toggle_key(
            KeyCode::Char('g'),
            KeyModifiers::NONE,
            false
        ));
    }

    #[test]
    fn popup_tab_keys() {
        assert_eq!(popup_tab_from_key(KeyCode::Char('1')), Some(PopupTab::Log));
        assert_eq!(
            popup_tab_from_key(KeyCode::Char('2')),
            Some(PopupTab::Notebook)
        );
        assert_eq!(
            popup_tab_from_key(KeyCode::Char('3')),
            Some(PopupTab::Actions)
        );
        assert_eq!(popup_tab_from_key(KeyCode::Char('9')), None);
    }

    #[test]
    fn truncate_words_behavior() {
        assert_eq!(truncate_words("short", 10), "short");
        assert_eq!(truncate_words("hello world foo", 11), "hello…");
        assert_eq!(truncate_words("abcdefghij", 5), "abcd…");
        assert_eq!(truncate_words("anything", 0), "");
        assert_eq!(truncate_words("anything", 1), "…");
        assert!(theme::char_len(&truncate_words("hello world foo bar", 8)) <= 8);
    }

    #[test]
    fn unescape_display_sequences() {
        assert_eq!(unescape_display_text(r"a\nb"), "a\nb");
        assert_eq!(unescape_display_text(r"a\r\nb\tc"), "a\nb\tc");
        assert_eq!(unescape_display_text(r#"a\\b\"c"#), "a\\b\"c");
        assert_eq!(unescape_display_text("plain"), "plain");
    }

    #[test]
    fn popup_display_dedupes_repeated_sections() {
        let text = "[exec 1]\nYou are the Monitor. Align tasks with peers.\nPeers:\n- agent-4: slice a\n\n\nYou are the Monitor. Wake reason: initial.\n\n[exec 2]\nYou are the Monitor. Align tasks with peers.\nPeers:\n- agent-4: slice a\n\nYou are the Monitor. Wake reason: wrap up.\n";
        let lines = popup_display_lines(text, 80);
        let joined: Vec<String> = lines
            .iter()
            .map(|l| {
                l.spans
                    .iter()
                    .map(|s| s.content.clone().into_owned())
                    .collect::<String>()
            })
            .collect();
        let prompt_hits = joined
            .iter()
            .filter(|l| l.contains("Align tasks with peers"))
            .count();
        assert_eq!(prompt_hits, 1, "lines: {joined:?}");
        assert!(joined.iter().any(|l| l.contains("— same as above —")));
        assert!(joined.iter().any(|l| l.contains("Wake reason: wrap up")));
        assert!(joined.iter().any(|l| l.contains("Wake reason: initial")));
        // Double blank runs collapse: no two blank separator lines adjacent.
        assert!(
            joined
                .windows(2)
                .all(|w| !(w[0].trim().is_empty() && w[1].trim().is_empty())),
            "adjacent blank lines in {joined:?}"
        );
    }

    #[test]
    fn mask_hides_key() {
        let m = mask("sk-secret123");
        assert!(!m.contains("secret"));
        assert!(m.contains("12 chars"));
    }

    fn mk(id: &str, pinned: bool) -> ChatSession {
        ChatSession {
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
            archived: false,
            locked: false,
        }
    }

    #[test]
    fn sorted_chats_pinned_first() {
        let chats = vec![mk("a", false), mk("b", true), mk("c", false)];
        let order = sorted_chat_indices(&chats);
        assert_eq!(order[0], 1);
    }

    #[test]
    fn alt_mapping_uses_sorted_order() {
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
    fn palette_window_always_contains_selected() {
        for total in [0usize, 1, 3, 6, 7, 57] {
            for capacity in [1usize, 3, 6] {
                for selected in 0..total.max(1) {
                    let (start, end) = palette_visible_range(selected, capacity, total);
                    if total == 0 {
                        assert_eq!((start, end), (0, 0));
                    } else {
                        assert!(
                            start <= selected && selected < end,
                            "selected {selected} outside window {start}..{end} (total {total}, cap {capacity})"
                        );
                        assert!(end - start <= capacity);
                    }
                }
            }
        }
        assert_eq!(palette_visible_range(0, 6, 57), (0, 6));
        assert_eq!(palette_visible_range(56, 6, 57), (51, 57));
    }

    #[test]
    fn status_segment_never_placeholder_pair() {
        let cfg = Config::default();
        assert_eq!(provider_model_segment(&cfg, "", ""), "no provider");
        assert_eq!(
            provider_model_segment(&cfg, "", "gpt-4o-mini"),
            "no provider"
        );
        assert_eq!(
            provider_model_segment(&cfg, "openai", ""),
            "gpt-4o-mini@openai"
        );
        assert_eq!(
            provider_model_segment(&cfg, "openai", "gpt-4o"),
            "gpt-4o@openai"
        );
        assert_eq!(provider_model_segment(&cfg, "custom-x", ""), "—@custom-x");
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
    fn node_cache_key_logic() {
        assert!(node_cache_stale(&None, "a", 0));
        let cache = Some(("a".to_string(), 10u64, "x".to_string()));
        assert!(!node_cache_stale(&cache, "a", 19));
        assert!(node_cache_stale(&cache, "a", 20));
        assert!(node_cache_stale(&cache, "b", 11));
    }

    #[test]
    fn cap_tail_keeps_tail() {
        let mut s = "abcdefghij".to_string();
        cap_tail(&mut s, 4);
        assert_eq!(s, "ghij");
        cap_tail(&mut s, 10);
        assert_eq!(s, "ghij");
    }
}
