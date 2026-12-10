//! Interactive TUI (ratatui + crossterm, mouse capture).
//!
//! "Quiet Ember" design language: whitespace before borders, one ember accent
//! for active/interactive things, status colors only for status, content that
//! wraps, and status/keys in one place. Chat line layout:
//! main (min 0) / input box (auto-height) / info line (1).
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
use crate::ui_graph::{self, Rect2};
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
use std::collections::{HashMap, HashSet};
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
    /// Tool name for synthesised tool rows (`role == "tool"`).
    #[serde(default)]
    pub tool_name: String,
    /// One-line argument/command summary for a tool row.
    #[serde(default)]
    pub tool_cmd: String,
    /// Full tool output (or raw error text), shown when expanded.
    #[serde(default)]
    pub tool_out: String,
    /// Collapsible-row state (thought / tool / error rows).
    #[serde(default)]
    pub expanded: bool,
    /// Assistant text emitted alongside tool calls: renders as a
    /// collapsible Thought row.
    #[serde(default)]
    pub thought: bool,
    /// Creation time (unix ms, 0 = unknown/legacy). Stamped by
    /// `DisplayMsg::new`; synthesised thought rows are stamped at
    /// synthesis time (history carries no timestamps).
    #[serde(default)]
    pub ts_ms: u64,
}

/// Current unix time in milliseconds (0 if the clock is before the epoch).
fn now_ms_local() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// `HH:MM:SS` local clock for a unix-ms timestamp; `None` for 0/overflow.
fn format_clock_hms(ts_ms: u64) -> Option<String> {
    if ts_ms == 0 {
        return None;
    }
    let dt = chrono::DateTime::from_timestamp_millis(i64::try_from(ts_ms).ok()?)?;
    Some(
        dt.with_timezone(&chrono::Local)
            .format("%H:%M:%S")
            .to_string(),
    )
}

/// Compact elapsed-time label: `450ms`, `4s`, `1m05s`, `1h02m`.
fn format_duration_ms(ms: u64) -> String {
    if ms < 1_000 {
        format!("{ms}ms")
    } else if ms < 60_000 {
        format!("{}s", ms / 1_000)
    } else if ms < 3_600_000 {
        format!("{}m{:02}s", ms / 60_000, (ms % 60_000) / 1_000)
    } else {
        format!("{}h{:02}m", ms / 3_600_000, (ms % 3_600_000) / 60_000)
    }
}

impl DisplayMsg {
    pub fn new(role: &str, text: impl Into<String>) -> Self {
        Self {
            role: role.to_string(),
            text: text.into(),
            tool_name: String::new(),
            tool_cmd: String::new(),
            tool_out: String::new(),
            expanded: false,
            thought: false,
            ts_ms: now_ms_local(),
        }
    }
}

/// One rendered message's line range inside `MsgCache::lines`.
#[derive(Debug, Clone, Copy)]
struct MsgRange {
    start: usize,
    msg_idx: usize,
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
    /// Directory this chat belongs to (absolute, no trailing slash; empty
    /// means the current app cwd when read back).
    #[serde(default)]
    pub cwd: String,
    /// Last activation/submit time (unix ms) driving recents MRU order.
    #[serde(default)]
    pub last_used_ms: u64,
    /// Wall-clock start (unix ms) of the in-flight turn; 0 when idle.
    /// Drives the live "Thinking… Ns" row while a provider call runs.
    #[serde(default)]
    pub turn_started_ms: u64,
    /// Live tool call from a `\u{1}TOOL:` delta marker: `(name, summary)`.
    /// Spins in the transcript while present; cleared by `\u{2}TOOL:`.
    #[serde(default)]
    pub live_tool: Option<(String, String)>,
    /// Tools finished this turn, in order `(name, summary)`. Rendered as
    /// static rows while the following provider call streams, so a tool
    /// row never vanishes between its execution and TurnDone synthesis.
    #[serde(default)]
    pub live_done_tools: Vec<(String, String)>,
    /// Accumulated reasoning text from `\u{1}REASON:` delta markers.
    /// Captured into the per-turn Thought row at TurnDone.
    #[serde(default)]
    pub live_reasoning: String,
    /// Wall-clock (unix ms) of the last plain-text delta.
    #[serde(default)]
    pub last_delta_ms: u64,
    /// Live Thinking row expanded (double-click) to show reasoning.
    #[serde(default)]
    pub live_expanded: bool,
    /// Provider title generation was already attempted for this chat
    /// (guards against re-calling on every later turn).
    #[serde(default)]
    pub title_attempted: bool,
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

struct MsgMenu {
    msg_idx: usize,
    selected: usize,
}

struct SidebarDrag {
    chat_id: String,
    start_y: u16,
    cur_y: u16,
    dragging: bool,
}

struct ChatMenu {
    chat_id: String,
    selected: usize,
    /// First visible item index; adjusted in `draw_chat_menu` so the
    /// selection stays inside the window on short terminals.
    scroll: usize,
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
    /// Row under the mouse cursor (visible-list position), set on
    /// mouse-move/click over the model list. The detail pane shows
    /// `hover_idx` when set, else `discovered_idx` (single source:
    /// [`ProviderModal::effective_idx`]).
    hover_idx: Option<usize>,
    /// True when opened via /model: Esc/Back close the picker instead of
    /// dropping into the provider Fields stage.
    standalone_models: bool,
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
            hover_idx: None,
            standalone_models: false,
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
        // Visible-list positions shifted: any hover position is stale.
        self.hover_idx = None;
        let max_off = self.visible.len().saturating_sub(1);
        self.list_offset = self.list_offset.min(max_off);
    }

    fn selected_model(&self) -> Option<&ModelInfo> {
        self.visible
            .get(self.discovered_idx)
            .and_then(|i| self.discovered.get(*i))
    }

    /// Effective detail-pane index: hovered row when the mouse is over
    /// the list, otherwise the keyboard/wheel selection.
    fn effective_idx(&self) -> usize {
        self.hover_idx.unwrap_or(self.discovered_idx)
    }

    fn effective_model(&self) -> Option<&ModelInfo> {
        self.visible
            .get(self.effective_idx())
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
    /// Model-generated chat title (first reply only).
    ChatTitle {
        chat_id: String,
        title: String,
    },
    /// `agent::revert_from` finished under registry -> board locks.
    /// When `prompt` is set this is a regenerate: start the turn once
    /// the revert has landed.
    RevertDone {
        chat_id: String,
        prompt: Option<String>,
        ok: bool,
        note: String,
    },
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
    Kill,
}

/// Clickable action attached to one assistant message's action strip.
/// The `usize` is the index of that row in `ChatSession::messages`, so
/// Retry/Copy act on their own row, not the last turn globally.
#[derive(Clone, Copy, PartialEq, Debug)]
enum MsgAction {
    Retry(usize),
    Copy(usize),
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
}

/// Content-only transcript cache key. Deliberately excludes animation
/// state (spinner phase, live elapsed seconds), which is patched into the
/// cloned lines per frame by [`MsgCache::patch_live`] instead of
/// rebuilding the whole transcript. A named struct (not a 13-tuple:
/// tuples only impl PartialEq up to 12 elements).
#[derive(PartialEq)]
struct MsgCacheKey {
    chat_id: String,
    msg_count: usize,
    last_lens: usize,
    streaming_len: usize,
    width: usize,
    msg_version: u64,
    delegate_running: bool,
    board_running: bool,
    pending_key: String,
    live_tool_key: String,
    live_done_key: String,
    live_reasoning_len: usize,
    live_expanded: bool,
    expanded_hash: u64,
}

/// Rendered message transcript cache. Rebuild only when content changes.
struct MsgCache {
    /// Content-only key (see [`MsgCacheKey`]). Pending/live-tool
    /// identities change rarely (tool start/end), so they belong here;
    /// per-tick animation does not.
    key: MsgCacheKey,
    lines: Vec<Line<'static>>,
    /// (line index of action strip, index into `ChatSession::messages`).
    assistant_actions: Vec<(usize, usize)>,
    /// Line-start -> message index, for double-click hit testing.
    ranges: Vec<MsgRange>,
    /// Line indices whose first span is a spinner glyph to refresh
    /// per frame (running delegate/board tool rows from the build).
    spin_lines: Vec<usize>,
    total_lines: usize,
    viewport_h: u16,
    /// First visible virtual line and message-area origin (last draw).
    top_line: usize,
    area_x: u16,
    area_y: u16,
    /// Virtual line of the live "Thinking…" row, for double-click hit testing.
    live_thinking_line: Option<usize>,
    /// Virtual line of the live tool spin row (pending/live tool).
    live_spin_line: Option<usize>,
    /// `(name, summary)` behind `live_spin_line`, for per-frame re-render.
    live_spin: Option<(String, String)>,
}

impl MsgCache {
    /// Refresh only the animated lines of a cloned `lines` vec in place:
    /// spinner glyphs, the live tool row, and the Thinking elapsed-seconds
    /// row. Stable lines are untouched, so the transcript is never
    /// rebuilt just because the 100 ms animation tick advanced.
    fn patch_live(
        &self,
        lines: &mut [Line<'static>],
        tick: u64,
        live_secs: Option<u64>,
        width: usize,
    ) {
        let glyph = spin_glyph(tick);
        for &idx in &self.spin_lines {
            if let Some(line) = lines.get_mut(idx) {
                if let Some(span) = line.spans.first_mut() {
                    span.content = glyph.into();
                }
            }
        }
        if let (Some(idx), Some((name, summary))) = (self.live_spin_line, &self.live_spin) {
            if idx < lines.len() {
                lines[idx] = live_tool_spin_line(name, summary, tick, width);
            }
        }
        if let (Some(idx), Some(secs)) = (self.live_thinking_line, live_secs) {
            if idx < lines.len() {
                lines[idx] = thinking_row(secs, width);
            }
        }
    }
}

/// Live tool spin row (`<glyph> name: summary`), accent glyph + muted rest.
fn live_tool_spin_line(name: &str, summary: &str, tick: u64, width: usize) -> Line<'static> {
    let text = truncate_words(
        &format!("{} {name}: {summary}", spin_glyph(tick)),
        width.saturating_sub(1).max(8),
    );
    Line::from(vec![
        Span::styled(
            text.chars().take(1).collect::<String>(),
            theme::accent_text(),
        ),
        Span::styled(text.chars().skip(1).collect::<String>(), theme::muted()),
    ])
}

/// Live "Thinking… Ns" row, padded to `width` on the thought surface.
fn thinking_row(secs: u64, width: usize) -> Line<'static> {
    let style = Style::default()
        .fg(Palette::fg_muted())
        .bg(Palette::surface());
    let mut t = format!("\u{203a} Thinking\u{2026} {secs}s");
    let n = theme::char_len(&t);
    if n < width {
        t.push_str(&" ".repeat(width - n));
    }
    Line::from(Span::styled(t, style))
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
    graph_last_click: Option<(String, (u16, u16), std::time::Instant)>,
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
    msg_menu: Option<MsgMenu>,
    msg_menu_rects: Vec<(Rect, usize)>,
    msg_version: u64,
    sidebar_drag: Option<SidebarDrag>,
    /// First visible sidebar row (chat/header rows) for wheel scrolling.
    sidebar_scroll: usize,
    /// Sidebar area from the last draw; wheel events inside it route to
    /// `sidebar_scroll` instead of the message transcript.
    sidebar_area: Option<Rect>,
    /// Active chat id the sidebar window was last scrolled to reveal.
    /// Ensure-active runs only when this differs from `active_id`, so
    /// wheel scrolling is never snapped back by a per-frame re-ensure
    /// (and re-activating the same chat does not fight the wheel either).
    sidebar_ensured_active: Option<String>,
    hover_pos: Option<(u16, u16)>,
    last_msg_click: Option<(usize, std::time::Instant)>,
    last_live_click: Option<std::time::Instant>,
    /// `↓ latest` chip rect recorded by the last message draw.
    latest_rect: Option<Rect>,
    /// Double-Esc main-agent interrupt: unix ms of the previous Esc.
    last_esc_ms: u64,
    /// Double-Ctrl-C quit: unix ms of the previous Ctrl-C interrupt-all.
    last_ctrl_c_ms: u64,
    // Node-popup Log state (popup renders like the main chat).
    popup_expanded: HashSet<usize>,
    popup_ranges: Vec<MsgRange>,
    popup_content: Option<Rect>,
    /// Virtual line of the first popup message row (after the board section).
    popup_first_msg_line: usize,
    popup_agent: Option<String>,
    popup_msgs: Vec<DisplayMsg>,
    last_popup_click: Option<(usize, std::time::Instant)>,
    // misc state
    debug: bool,
    pending_scratch: bool,
    msg_cache: Option<MsgCache>,
    // shared runtime state
    registry: Arc<Mutex<Registry>>,
    board: Arc<Mutex<crate::agent::MessageBoard>>,
    watchdog_tx: watch::Sender<bool>,
    tx: mpsc::UnboundedSender<AppEvent>,
    rx: mpsc::UnboundedReceiver<AppEvent>,
    runtime_handle: tokio::runtime::Handle,
    // click targets recorded during draw
    sidebar_rects: Vec<(Rect, String)>,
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
    sidebar_more_rect: Option<(Rect, String)>,
    /// Footer chips recorded by the most recent draw, in screen coordinates.
    footer_rects: Vec<(Rect, FooterAction)>,
    should_quit: bool,
    cwd: std::path::PathBuf,
    reg_cache: Option<(Registry, u64)>,
    /// TTL-cached `(chat id, delegate_running, board_running, tick)` for
    /// the message cache key, computed from the `reg_cache` snapshot by
    /// reference (no per-frame Registry clone or subtree walk).
    delegate_cache: Option<(String, bool, bool, u64)>,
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
            status: String::new(),
            provider_open: false,
            modal: ProviderModal::new(),
            graph_offset: (0, 0),
            graph_zoom: 1,
            graph_center_pending: true,
            graph_selected: None,
            graph_last_mouse: None,
            graph_last_click: None,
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
            msg_menu: None,
            msg_menu_rects: vec![],
            msg_version: 0,
            sidebar_drag: None,
            sidebar_scroll: 0,
            sidebar_area: None,
            sidebar_ensured_active: None,
            hover_pos: None,
            last_msg_click: None,
            last_live_click: None,
            latest_rect: None,
            last_esc_ms: 0,
            last_ctrl_c_ms: 0,
            popup_expanded: HashSet::new(),
            popup_ranges: vec![],
            popup_content: None,
            popup_first_msg_line: 0,
            popup_agent: None,
            popup_msgs: vec![],
            last_popup_click: None,
            debug: false,
            pending_scratch: false,
            msg_cache: None,
            registry,
            board,
            watchdog_tx,
            tx,
            rx,
            runtime_handle: handle,
            sidebar_rects: vec![],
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
            sidebar_more_rect: None,
            footer_rects: vec![],
            should_quit: false,
            cwd,
            reg_cache: None,
            delegate_cache: None,
            status_set_tick: 0,
            history_idx: None,
            history_draft: String::new(),
            live_buffers: HashMap::new(),
        };
        // Restart recovery: restored chats are never "running" from a prior session.
        for c in &mut app.chats {
            c.running = false;
            c.streaming.clear();
            c.live_tool = None;
            c.live_done_tools.clear();
            c.live_reasoning.clear();
            c.last_delta_ms = 0;
            c.turn_started_ms = 0;
            c.live_expanded = false;
        }
        // Any agent left `Running` by a previous process is stale (no
        // runner owns it in this process): settle ALL of them — roots
        // and descendants — BEFORE the first draw, so no sidebar/graph
        // dot spins on boot. `App::new` runs inside the async runtime,
        // so `blocking_lock` would panic: use `try_lock` (uncontended at
        // startup — nothing else holds the registry yet) and fall back
        // to the async settle task if the lock is somehow held.
        // Paused and already-Sleeping agents untouched; a stale Running
        // monitor settles to SleepingMonitor (still wakeable).
        match app.registry.try_lock() {
            Ok(mut reg) => {
                let mut changed = false;
                for a in reg.agents.values_mut() {
                    if a.status == AgentStatus::Running {
                        a.status = if a.is_monitor {
                            AgentStatus::SleepingMonitor
                        } else {
                            AgentStatus::Completed
                        };
                        changed = true;
                    }
                }
                if changed {
                    let _ = reg.save();
                }
                app.reg_cache = Some((reg.clone(), anim_tick()));
            }
            Err(_) => {
                let registry = app.registry.clone();
                app.runtime_handle.spawn(async move {
                    let mut reg = registry.lock().await;
                    let mut changed = false;
                    for a in reg.agents.values_mut() {
                        if a.status == AgentStatus::Running {
                            a.status = if a.is_monitor {
                                AgentStatus::SleepingMonitor
                            } else {
                                AgentStatus::Completed
                            };
                            changed = true;
                        }
                    }
                    if changed {
                        let _ = reg.save();
                    }
                });
            }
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
    /// Sidebar/Alt-number order: this directory's chats only, pinned block
    /// then recents, each ordered by `last_used_ms` desc.
    fn visible_chats(&self) -> Vec<usize> {
        visible_chat_indices(&self.chats, &self.cwd)
    }

    fn chat_cwd_norm(&self) -> String {
        normalize_cwd_str(&self.cwd.display().to_string(), &self.cwd)
    }

    fn set_status(&mut self, msg: impl Into<String>) {
        self.status = msg.into();
        // Wall-clock (anim_tick units): mouse/event churn must not expire it.
        self.status_set_tick = anim_tick();
    }

    fn add_system(&mut self, text: impl Into<String>) {
        self.active_mut()
            .messages
            .push(DisplayMsg::new("system", text));
        self.msg_version = self.msg_version.wrapping_add(1);
        self.save_chats();
    }

    /// MRU: stamp `last_used_ms` and move the chat to the front of its
    /// recency segment (pinned chats lead the vec; others follow them).
    /// Called only when a new user message is actually sent
    /// (`start_turn` with echo) and on chat creation — never on mere
    /// activation/switching.
    fn touch_chat(&mut self, chat_id: &str) {
        move_chat_to_front(&mut self.chats, chat_id, now_unix_ms());
    }

    /// Main-agent interrupt receiver: the shared per-agent registry
    /// channel, so Esc/Ctrl-C/Kill all reach the runner mid-call.
    fn interrupt_for_agent(&self, agent_id: &str) -> watch::Receiver<bool> {
        crate::agent::runner_interrupt(agent_id)
    }

    fn signal_agent(&self, agent_id: &str, value: bool) {
        if value {
            crate::agent::signal_agent_interrupt(agent_id);
        } else {
            crate::agent::clear_agent_interrupt(agent_id);
        }
    }

    /// Ctrl-C semantics (chat and graph): a second Ctrl-C within 1500 ms
    /// quits. Otherwise, when anything in this chat's subtree is Running
    /// (or the chat turn is live), interrupt every agent in the subtree
    /// plus the main chat runner; when nothing is running, quit at once.
    fn ctrl_c_all(&mut self) {
        let now = now_ms_local();
        if self.last_ctrl_c_ms > 0 && now.saturating_sub(self.last_ctrl_c_ms) <= 1500 {
            self.should_quit = true;
            return;
        }
        let root = self.active().agent_id.clone();
        let reg = self.graph_registry();
        let entries = ui_graph::chat_subtree(&reg, &root);
        let any_agent_running = entries
            .iter()
            .any(|e| e.status.map(is_spinning_status).unwrap_or(false));
        let ids: Vec<String> = entries
            .into_iter()
            .filter(|e| e.role != ui_graph::GraphRole::Boundary && !e.id.starts_with("group:"))
            .map(|e| e.id)
            .collect();
        if any_agent_running || self.active().running {
            let _ = crate::agent::signal_agents_interrupt(&ids);
            self.last_ctrl_c_ms = now;
            self.set_status("interrupted all agents in this chat (Ctrl-C again to exit)");
        } else {
            self.should_quit = true;
        }
    }

    /// Settle a chat root to Completed in the shared registry after its
    /// turn finished (only if still Running — never clobber a pause/stop).
    fn complete_root_async(&self, agent_id: String) {
        let registry = self.registry.clone();
        self.runtime_handle.spawn(async move {
            let mut reg = registry.lock().await;
            let running = reg
                .agents
                .get(&agent_id)
                .map(|a| a.status == AgentStatus::Running)
                .unwrap_or(false);
            if running {
                let _ = reg.complete_agent(&agent_id);
            }
        });
    }

    fn activate_chat(&mut self, chat_id: &str) {
        self.active_id = chat_id.to_string();
        if let Some(c) = self.chats.iter_mut().find(|c| c.id == chat_id) {
            c.unread = false;
        }
        // Opening/switching a chat must NOT bump it to the top of
        // recents; only sending a message (`start_turn` echo) touches.
        self.scroll = 0;
        // Sidebar ensure is driven by the active-id change itself
        // (`sidebar_ensured_active` in draw_sidebar), not a flag here.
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
        if let Some(c) = self.chats.iter().find(|c| c.id == chat_id) {
            let agent_id = c.agent_id.clone();
            crate::agent::signal_agent_interrupt(&agent_id);
        }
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
            messages: vec![],
            history: vec![],
            agent_id: agent_id.clone(),
            provider_id: prov.as_ref().map(|p| p.id.clone()).unwrap_or_default(),
            model: prov.as_ref().map(|p| p.model.clone()).unwrap_or_default(),
            streaming: String::new(),
            last_usage: 0,
            archived: false,
            locked: false,
            cwd: self.chat_cwd_norm(),
            last_used_ms: now_unix_ms(),
            turn_started_ms: 0,
            live_tool: None,
            live_done_tools: Vec::new(),
            live_reasoning: String::new(),
            last_delta_ms: 0,
            live_expanded: false,
            title_attempted: false,
        };
        self.chats.push(chat);
        self.touch_chat(&id);
        self.active_id = id.clone();
        self.msg_version = self.msg_version.wrapping_add(1);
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
                        // Idle root: NOT Running (that made every fresh
                        // chat spin in the sidebar). `start_turn` flips
                        // it to Running for the turn; TurnDone/Error
                        // settle it back via `complete_root_async`.
                        status: crate::agent::AgentStatus::Completed,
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
            if c.messages.len() <= 1 && c.title == "New chat" {
                c.title = truncate_title(&prompt);
            }
            c.messages.push(DisplayMsg::new("user", prompt.clone()));
            c.running = true;
            c.turn_started_ms = now_ms_local();
            c.streaming.clear();
            c.live_tool = None;
            c.live_done_tools.clear();
            c.live_reasoning.clear();
            c.last_delta_ms = 0;
            c.live_expanded = false;
            c.unread = false;
        }
        if echo {
            self.msg_version = self.msg_version.wrapping_add(1);
        }
        let scratch = !echo;
        let interrupt = self.interrupt_for_agent(&chat.agent_id);
        self.signal_agent(&chat.agent_id, false);
        let tx = self.tx.clone();
        let registry = self.registry.clone();
        let board = self.board.clone();
        let cwd = self.cwd.clone();
        let agent_id = chat.agent_id.clone();
        let chat_id = chat.id.clone();
        let history = chat.history.clone();
        let system_prompt = self.system_prompt();
        let config = self.config.clone();
        let touch_id = chat_id.clone();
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
                registry: registry.clone(),
                config,
                interrupt,
                system_prompt,
                max_steps: 60,
            };
            // Mark the root Running for the turn (sidebar/graph spinner
            // gate on this + `chat.running`); TurnDone/TurnError settle
            // it back to Completed. Killed/Archived roots stay terminal.
            {
                let mut reg = registry.lock().await;
                if crate::agent::mark_running(&mut reg, &agent_id) {
                    let _ = reg.save();
                }
            }
            let (dtx, mut drx) = mpsc::channel::<String>(128);
            let tx2 = tx.clone();
            let cid2 = chat_id.clone();
            let fwd = tokio::spawn(async move {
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
            let run_result = runner.run_turn(&mut hist, &prompt, Some(dtx)).await;
            // Drain the delta forwarder BEFORE sending TurnDone: the
            // forwarder task races this task on the shared `tx`, so
            // without this the final streamed chunks can land AFTER
            // TurnDone has already cleared `streaming` and appended the
            // assistant text (garbled/duplicated order). The sender is
            // dropped when `run_turn` returns, so this normally completes
            // immediately; the timeout only guards a leaked clone.
            let _ = tokio::time::timeout(Duration::from_millis(250), fwd).await;
            match run_result {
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
        if echo {
            // The one place a chat earns its trip to the top of recents:
            // a new user message was actually sent.
            self.touch_chat(&touch_id);
        }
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
        c.messages.push(DisplayMsg::new(
            "system",
            "Compacting (out-of-band compaction agent over notebook + reasons)…",
        ));
        self.msg_version = self.msg_version.wrapping_add(1);
        let tx = self.tx.clone();
        let registry = self.registry.clone();
        let board = self.board.clone();
        let interrupt = self.interrupt_for_agent(&chat.agent_id);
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
        self.modal.standalone_models = true;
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
        self.modal.standalone_models = false;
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
        // No touch here: `start_turn` (echo) touches when a new user
        // message is actually sent, so commands/opening never bump.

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
                c.messages.push(DisplayMsg::new("system", "Context cleared (notebook + raw log preserved on disk; use notebook tools to revisit)."));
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
                let (title, agent_id, running, last_usage, pinned, archived) = (
                    c.title.clone(),
                    c.agent_id.clone(),
                    c.running,
                    c.last_usage,
                    c.pinned,
                    c.archived,
                );
                let reg = self.graph_registry();
                self.add_system(format!(
                    "chat {} · agent {} · {} · {} · ctx {} tokens · pinned={} · archived={}",
                    title,
                    ui_graph::display_full_scoped(&reg, &agent_id, &agent_id),
                    segment,
                    if running { "running" } else { "idle" },
                    last_usage,
                    pinned,
                    archived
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
                c.messages.push(DisplayMsg::new(
                    "system",
                    "Rewound one turn (notebook + raw log preserved).",
                ));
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

            // Model & provider: /model and /models are picker-only
            // (any typed argument is ignored — selection happens in the
            // picker, never by parsing a model name out of the input).
            "models" | "model" => self.open_models(),
            "provider" | "providers" | "connect" => self.open_provider(),
            "disconnect" => {
                self.config.active_provider.clear();
                self.config.active_model.clear();
                let _ = self.config.save();
                // Per-chat bindings resurrect the provider in
                // `provider_for_chat` (chat.provider_id overrides the
                // cleared active pointer), so disconnect must clear
                // them too — otherwise the next send silently runs
                // against the supposedly disconnected provider.
                for c in &mut self.chats {
                    c.provider_id.clear();
                    c.model.clear();
                }
                self.save_chats();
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
                let model = if c.model.is_empty() {
                    self.config.active_model.clone()
                } else {
                    c.model.clone()
                };
                let limit = ctx_limit_for(&self.config, &model);
                self.add_system(format!(
                    "Context: {} ({} of {} tokens). Compacts at {}%.",
                    ctx_label(c.last_usage, limit),
                    theme::format_tokens(c.last_usage as u64),
                    theme::format_tokens(limit as u64),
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
                let reg = self.graph_registry();
                let label = ui_graph::display_full_scoped(&reg, &aid, &aid);
                let text = Notebook::load_existing(&aid, &notebook_root())
                    .map(|n| n.last_cells_text(10))
                    .unwrap_or_else(|| "No notebook yet for this chat.".into());
                self.add_system(format!("Notebook ({label}):\n{text}"));
            }
            "raw" => {
                let aid = self.active().agent_id.clone();
                let reg = self.graph_registry();
                let label = ui_graph::display_full_scoped(&reg, &aid, &aid);
                let path = Notebook::load_existing(&aid, &notebook_root())
                    .map(|n| n.raw_log_path())
                    .unwrap_or_else(|| notebook_root().join(&aid).join("raw_log.jsonl"));
                let mut text = std::fs::read_to_string(&path).unwrap_or_default();
                cap_tail(&mut text, 3000);
                self.add_system(if text.trim().is_empty() {
                    "Raw log is empty (appended by execution tools only).".into()
                } else {
                    format!("Raw log tail ({label}):\n{text}")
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
                let root_id = self.active().agent_id.clone();
                let mut options: Vec<String> = ui_graph::chat_subtree(&reg, &root_id)
                    .into_iter()
                    .filter(|e| e.role != ui_graph::GraphRole::Boundary)
                    .map(|e| ui_graph::display_full_scoped(&reg, &root_id, &e.id))
                    .collect();
                options.sort();
                options.dedup();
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
                    self.set_status(format!("usage: /{id} <agent-label>"));
                } else {
                    let reg = self.graph_registry();
                    let root = self.active().agent_id.clone();
                    let found = resolve_typed_agent_ref(&reg, &root, needle);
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
                let root_id = self.active().agent_id.clone();
                let subtree_ids: std::collections::HashSet<String> = ui_graph::chat_subtree(&reg, &root_id)
                    .into_iter()
                    .map(|e| e.id)
                    .collect();
                let mut rows: Vec<String> = reg
                    .agents
                    .iter()
                    .filter(|(id, _)| subtree_ids.contains(*id))
                    .map(|(id, a)| {
                        format!(
                            "{} · {} · L{} · {}",
                            ui_graph::display_full_scoped(&reg, &root_id, id),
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
            "plugin" => self.add_system("Plugins are discovered from AGENTS.md / .agent0; manage plugins with `agent0 plugin` in a terminal."),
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

    /// Refresh the registry snapshot only when the 20-tick TTL expired.
    /// The snapshot clones the LIVE `Arc<Mutex<Registry>>` via `try_lock`
    /// (draw is synchronous and must never block on the registry lock):
    /// if the lock is held elsewhere the stale cache is reused and the
    /// TTL bumped, so snapshots refresh at most once per 20 ticks; only
    /// an empty cache with an unavailable lock falls back to a disk load.
    /// A successful refresh also drops the derived delegate/board cache.
    fn refresh_reg_cache(&mut self) {
        // Wall-clock cache age (anim_tick units): event churn must not
        // make the snapshot look older than it is.
        let now = anim_tick();
        let fresh = self
            .reg_cache
            .as_ref()
            .map(|(_, tick)| now.saturating_sub(*tick) < 20)
            .unwrap_or(false);
        if !fresh {
            // Clone inside a tight scope so the guard drops immediately.
            let snapshot = { self.registry.try_lock().ok().map(|reg| reg.clone()) };
            match snapshot {
                Some(reg) => {
                    self.reg_cache = Some((reg, now));
                    self.delegate_cache = None;
                }
                None => match &mut self.reg_cache {
                    // Lock held elsewhere: reuse the stale snapshot and
                    // retry after another TTL window.
                    Some((_, tick)) => *tick = now,
                    None => {
                        self.reg_cache = Some((Registry::load().unwrap_or_default(), now));
                        self.delegate_cache = None;
                    }
                },
            }
        }
    }

    fn graph_registry(&mut self) -> Registry {
        self.refresh_reg_cache();
        self.reg_cache.as_ref().unwrap().0.clone()
    }

    /// `(delegate_running, board_running)` for `chats[chat_idx]`, computed
    /// from the TTL-cached registry snapshot by reference and cached for
    /// the same 20-tick window: no Registry clone, no disk load, and no
    /// subtree walk on the per-frame draw path. Explicit `reg_cache`
    /// invalidations (set to `None` by graph actions) force a recompute.
    fn delegate_board_running_cached(&mut self, chat_idx: usize) -> (bool, bool) {
        let now = anim_tick();
        if self.reg_cache.is_some() {
            if let Some((id, delegate, board, tick)) = &self.delegate_cache {
                if id == &self.chats[chat_idx].id && now.saturating_sub(*tick) < 20 {
                    return (*delegate, *board);
                }
            }
        }
        self.refresh_reg_cache();
        let (delegate, board) = match self.reg_cache.as_ref() {
            Some((reg, _)) => {
                let root = &self.chats[chat_idx].agent_id;
                let delegate = ui_graph::chat_subtree(reg, root)
                    .iter()
                    .any(|e| e.id != *root && e.status.map(is_spinning_status).unwrap_or(false));
                let board = self.chats[chat_idx]
                    .messages
                    .iter()
                    .filter(|m| is_tool_row(m))
                    .any(|m| {
                        board_target(&m.tool_cmd)
                            .and_then(|t| reg.agents.get(&t))
                            .map(|a| is_spinning_status(a.status))
                            .unwrap_or(false)
                    });
                (delegate, board)
            }
            None => (false, false),
        };
        let id = self.chats[chat_idx].id.clone();
        self.delegate_cache = Some((id, delegate, board, now));
        (delegate, board)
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
        let wake_agent_id = self
            .chats
            .iter()
            .find(|c| c.id == active_id)
            .map(|c| c.agent_id.clone())
            .unwrap_or_default();
        let interrupt = self.interrupt_for_agent(&wake_agent_id);
        // Board notification label, resolved from the cached snapshot while
        // the caller still holds no locks; sent below registry -> board.
        let (notify_target, display) = {
            let reg = self.graph_registry();
            match agent_id.strip_prefix("group:") {
                // `notify_user_action` addresses a real agent: for a group,
                // notify via its monitor (lead), else its delegating parent.
                Some(gid) => match reg.groups.get(gid) {
                    Some(g) => {
                        let target = g.monitor.clone().unwrap_or_else(|| g.parent_agent.clone());
                        let root_id = self.active().agent_id.clone();
                        let label = ui_graph::display_full_scoped(&reg, &root_id, &target);
                        (target, label)
                    }
                    None => {
                        let root_id = self.active().agent_id.clone();
                        (
                            agent_id.clone(),
                            ui_graph::display_full_scoped(&reg, &root_id, &agent_id),
                        )
                    }
                },
                None => {
                    let root_id = self.active().agent_id.clone();
                    (
                        agent_id.clone(),
                        ui_graph::display_full_scoped(&reg, &root_id, &agent_id),
                    )
                }
            }
        };
        let action_str: &'static str = match action {
            GraphAction::Pause => "pause",
            GraphAction::Stop => "stop",
            GraphAction::Wake => "wake",
            GraphAction::Archive => "archive",
            GraphAction::GroupStop => "group stop",
            GraphAction::GroupArchive => "group archive",
            GraphAction::GroupRun => "group run",
            GraphAction::Kill => "kill",
        };
        self.runtime_handle.spawn(async move {
            if agent_id.starts_with("group:")
                && matches!(
                    action,
                    GraphAction::GroupStop
                        | GraphAction::GroupArchive
                        | GraphAction::GroupRun
                        | GraphAction::Kill
                )
            {
                let gid = agent_id
                    .strip_prefix("group:")
                    .unwrap_or(&agent_id)
                    .to_string();
                let mut reg = registry.lock().await;
                let res = if matches!(action, GraphAction::Kill) {
                    reg.kill_group(&gid)
                } else {
                    let state = match action {
                        GraphAction::GroupStop => JobGroupState::Stopped,
                        GraphAction::GroupArchive => JobGroupState::Archived,
                        _ => JobGroupState::Running,
                    };
                    reg.set_group_state(&gid, state)
                };
                if res.is_ok() {
                    // Lock order registry -> board, held together.
                    let mut board_guard = board.lock().await;
                    let _ = crate::agent::notify_user_action(
                        &reg,
                        &mut board_guard,
                        &notify_target,
                        action_str,
                        &display,
                    );
                    drop(board_guard);
                }
                match res {
                    Ok(m) => {
                        // No raw ids in the UI: `group-12` -> its per-level
                        // ordinal label (`G1`, `G2`, ...), and every agent
                        // id in the message (e.g. kill lists) -> its
                        // display label.
                        let root_for_gid = reg
                            .groups
                            .get(&gid)
                            .map(|g| g.parent_agent.clone())
                            .unwrap_or_default();
                        let mut shown = m.replace(
                            &gid,
                            &ui_graph::group_ordinal_label_scoped(&reg, &root_for_gid, &gid),
                        );
                        let aids: Vec<String> = reg.agents.keys().cloned().collect();
                        for aid in &aids {
                            shown = shown.replace(
                                aid,
                                &ui_graph::display_full_scoped(&reg, &root_for_gid, aid),
                            );
                        }
                        let _ = tx.send(AppEvent::Msg(shown));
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
                            "cannot wake {display}: no provider configured (open /provider)"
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
                                {
                                    // Wake notified while holding registry
                                    // (registry -> board); layout state in
                                    // the UI is untouched by a wake.
                                    let mut board_guard = board.lock().await;
                                    let _ = crate::agent::notify_user_action(
                                        &reg,
                                        &mut board_guard,
                                        &notify_target,
                                        action_str,
                                        &display,
                                    );
                                    drop(board_guard);
                                }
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
                                            "agent {display} woken and resumed"
                                        )));
                                    }
                                    Err(e) => {
                                        let mut reg2 = registry.lock().await;
                                        if let Some(a2) = reg2.agents.get_mut(&agent_id) {
                                            if a2.status == crate::agent::AgentStatus::Running {
                                                a2.status = crate::agent::AgentStatus::Stopped;
                                            }
                                        }
                                        let _ = reg2.save();
                                        let _ = tx.send(AppEvent::Msg(format!(
                                            "wake spawn failed for {display} ({e:#}); left STOPPED"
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
                GraphAction::Kill => reg.kill_agent(&agent_id),
                _ => Ok(format!("group {display}")),
            };
            if msg.is_ok() && !matches!(action, GraphAction::Wake) {
                // Lock order registry -> board, held together.
                let mut board_guard = board.lock().await;
                let _ = crate::agent::notify_user_action(
                    &reg,
                    &mut board_guard,
                    &notify_target,
                    action_str,
                    &display,
                );
                drop(board_guard);
            }
            match msg {
                Ok(m) => {
                    // Registry action strings embed the raw agent id;
                    // the UI only ever shows the display label.
                    let shown = m.replace(&agent_id, &display);
                    let _ = tx.send(AppEvent::Msg(shown));
                }
                Err(e) => {
                    let _ = tx.send(AppEvent::Msg(format!("error: {e:#}")));
                }
            }
        });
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
                if self.modal.standalone_models {
                    self.provider_open = false;
                    self.modal.standalone_models = false;
                } else {
                    self.modal.stage = ModalStage::Fields;
                }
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
        }
    }

    /// Button style for `rect`: accent text, brightening to primary fg on
    /// the accent wash while the mouse hovers it.
    fn chip_style_at(&self, rect: Rect) -> Style {
        let hovered = self
            .hover_pos
            .map(|(x, y)| rect_contains(rect, x, y))
            .unwrap_or(false);
        if hovered {
            chip_hover_style()
        } else {
            chip_style()
        }
    }

    fn is_hovered(&self, rect: Rect) -> bool {
        self.hover_pos
            .map(|(x, y)| rect_contains(rect, x, y))
            .unwrap_or(false)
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
            // Button: space-padded text label, no brackets. Hover brightens
            // to primary fg on the accent wash.
            let label = label.trim();
            let w = (theme::char_len(label) as u16).saturating_add(2);
            if cx.saturating_add(w) > max_x {
                break;
            }
            let rect = Rect {
                x: cx,
                y,
                width: w,
                height: 1,
            };
            self.footer_rects.push((rect, *action));
            spans.push(Span::styled(format!(" {label} "), self.chip_style_at(rect)));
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
        self.modal.hover_idx = None;
        self.modal.standalone_models = false;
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
        c.messages.push(DisplayMsg::new(
            "system",
            format!("Provider {ap} active (model {am})."),
        ));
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
        self.modal.standalone_models = false;
        let (ap, am) = (
            self.config.active_provider.clone(),
            self.config.active_model.clone(),
        );
        let c = self.active_mut();
        c.provider_id = ap.clone();
        c.model = am.clone();
        c.messages.push(DisplayMsg::new(
            "system",
            format!("Provider {ap} active (model {am})."),
        ));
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
            .effective_model()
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
        if anim_tick().saturating_sub(self.status_set_tick) > 80 {
            self.status.clear();
        }
        while let Ok(ev) = self.rx.try_recv() {
            match ev {
                AppEvent::Delta { chat_id, text } => {
                    if let Some(c) = self.chats.iter_mut().find(|c| c.id == chat_id) {
                        for seg in delta_segments(&text) {
                            match seg {
                                DeltaSeg::Reasoning(chunk) => {
                                    c.live_reasoning.push_str(&chunk);
                                    cap_tail(&mut c.live_reasoning, 16_000);
                                }
                                DeltaSeg::ToolStart { name, summary } => {
                                    c.live_tool = Some((name, summary));
                                }
                                DeltaSeg::ToolDone { .. } => {
                                    if let Some(done) = c.live_tool.take() {
                                        c.live_done_tools.push(done);
                                    }
                                }
                                DeltaSeg::Text(t) => {
                                    c.streaming.push_str(&t);
                                    c.last_delta_ms = now_ms_local();
                                }
                            }
                        }
                    }
                }
                AppEvent::AgentDelta { agent_id, text } => {
                    let buf = self.live_buffers.entry(agent_id).or_default();
                    for seg in delta_segments(&text) {
                        match seg {
                            DeltaSeg::Text(t) | DeltaSeg::Reasoning(t) => buf.push_str(&t),
                            DeltaSeg::ToolStart { .. } | DeltaSeg::ToolDone { .. } => {}
                        }
                    }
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
                    // Tool/thought rows synthesised from this turn's history
                    // segment (after its user prompt), shown before the
                    // final assistant text.
                    let seg_start = history
                        .iter()
                        .rposition(|m| m.role == "user")
                        .map(|i| i + 1)
                        .unwrap_or(0);
                    let tool_rows = tool_rows_from_history(&history[seg_start..]);
                    let has_rows = !tool_rows.is_empty();
                    // Model-generated title trigger (first reply only):
                    // snapshot eligibility before the mutable borrow.
                    let title_job = {
                        let c = self.chats.iter().find(|c| c.id == chat_id);
                        let first_user = c.and_then(|c| {
                            c.messages
                                .iter()
                                .find(|m| m.role == "user")
                                .map(|m| m.text.clone())
                        });
                        let users = c
                            .map(|c| c.messages.iter().filter(|m| m.role == "user").count())
                            .unwrap_or(0);
                        match (c, first_user) {
                            (Some(c), Some(first_user))
                                if !scratch
                                    && !c.title_attempted
                                    && users == 1
                                    && (c.title == "New chat"
                                        || c.title.is_empty()
                                        || c.title == truncate_title(&first_user)) =>
                            {
                                self.provider_for_chat(c)
                                    .map(|prov| (prov, first_user, chat_id.clone()))
                            }
                            _ => None,
                        }
                    };
                    let root_agent_id = self
                        .chats
                        .iter()
                        .find(|c| c.id == chat_id)
                        .map(|c| c.agent_id.clone());
                    if let Some(c) = self.chats.iter_mut().find(|c| c.id == chat_id) {
                        c.running = false;
                        c.turn_started_ms = 0;
                        c.streaming.clear();
                        // Capture live reasoning for the per-turn Thought
                        // row's expanded body, then clear all live state.
                        let captured_reasoning = std::mem::take(&mut c.live_reasoning);
                        c.live_tool = None;
                        c.live_done_tools.clear();
                        c.last_delta_ms = 0;
                        c.live_expanded = false;
                        // Scratch (/btw) answers are shown but never enter history.
                        if !scratch {
                            c.history = history;
                            c.last_usage = usage;
                        }
                        let mut body = text.clone();
                        if compacted {
                            body.push_str("\n\n[context compacted at soft watermark — fresh agent booted from handoff + compacted notebook + git snapshot]");
                        }
                        let assistant = if !body.trim().is_empty() || !has_rows {
                            Some(DisplayMsg::new("assistant", body))
                        } else {
                            None
                        };
                        // ONE Thought row per turn, then tool rows, then
                        // the assistant text (chronological: user ->
                        // thought -> tools -> assistant), matching the
                        // live Thinking/tool/streaming order.
                        c.messages.extend(synthesise_turn_messages(
                            tool_rows,
                            assistant,
                            captured_reasoning,
                        ));
                        if title_job.is_some() {
                            c.title_attempted = true;
                        }
                        if !viewed && !scratch {
                            c.unread = true;
                        }
                    }
                    if let Some(agent_id) = root_agent_id {
                        self.complete_root_async(agent_id);
                    }
                    if let Some((prov, first_user, cid)) = title_job {
                        let tx = self.tx.clone();
                        self.runtime_handle.spawn(async move {
                            let title_prompt = format!(
                                "Reply with a 3-6 word title for this conversation:\n{first_user}"
                            );
                            let msgs = vec![ChatMessage::user(&title_prompt)];
                            if let Ok(reply) =
                                crate::provider::complete(&prov, &msgs, &[], None).await
                            {
                                let _ = tx.send(AppEvent::ChatTitle {
                                    chat_id: cid,
                                    title: reply.text,
                                });
                            }
                        });
                    }
                    self.msg_version = self.msg_version.wrapping_add(1);
                    self.scroll = 0;
                    self.save_chats();
                }
                AppEvent::TurnError { chat_id, error } => {
                    self.pending_scratch = false;
                    let viewed = self.is_viewed(&chat_id);
                    let human = humanize_error(&error);
                    let root_agent_id = self
                        .chats
                        .iter()
                        .find(|c| c.id == chat_id)
                        .map(|c| c.agent_id.clone());
                    if let Some(c) = self.chats.iter_mut().find(|c| c.id == chat_id) {
                        c.running = false;
                        c.turn_started_ms = 0;
                        c.streaming.clear();
                        c.live_tool = None;
                        c.live_done_tools.clear();
                        c.live_reasoning.clear();
                        c.last_delta_ms = 0;
                        c.live_expanded = false;
                        if !viewed {
                            c.unread = true;
                        }
                        let mut msg = DisplayMsg::new("error", human.clone());
                        // Fuller raw text (incl. provider JSON) behind expand.
                        if error != human {
                            msg.tool_out = error.clone();
                        }
                        c.messages.push(msg);
                    }
                    if let Some(agent_id) = root_agent_id {
                        self.complete_root_async(agent_id);
                    }
                    self.set_status(truncate_words(&human, 90));
                    self.msg_version = self.msg_version.wrapping_add(1);
                    self.save_chats();
                }
                AppEvent::CompactDone {
                    chat_id,
                    text,
                    history,
                } => {
                    let viewed = self.is_viewed(&chat_id);
                    let root_agent_id = self
                        .chats
                        .iter()
                        .find(|c| c.id == chat_id)
                        .map(|c| c.agent_id.clone());
                    if let Some(c) = self.chats.iter_mut().find(|c| c.id == chat_id) {
                        c.running = false;
                        c.turn_started_ms = 0;
                        c.live_tool = None;
                        c.live_done_tools.clear();
                        c.live_reasoning.clear();
                        c.last_delta_ms = 0;
                        c.live_expanded = false;
                        if !viewed {
                            c.unread = true;
                        }
                        c.history = history;
                        c.messages.push(DisplayMsg::new(
                            "system",
                            format!("Compaction complete.\n{text}"),
                        ));
                    }
                    if let Some(agent_id) = root_agent_id {
                        self.complete_root_async(agent_id);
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
                                "Type to filter - Up/Down select - Enter activate".into();
                            self.modal.discover_failed = false;
                        }
                        Err(e) => {
                            self.modal.stage = ModalStage::Fields;
                            self.modal.discover_failed = true;
                            self.modal.msg = format!("Discovery failed ({e:#}). Press Enter again to save with the model typed / preset default.");
                        }
                    }
                }
                AppEvent::ChatTitle { chat_id, title } => {
                    let clean = clean_generated_title(&title);
                    if let Some(c) = self.chats.iter_mut().find(|c| c.id == chat_id) {
                        let first_user = c
                            .messages
                            .iter()
                            .find(|m| m.role == "user")
                            .map(|m| m.text.clone())
                            .unwrap_or_default();
                        let still_default = c.title == "New chat"
                            || c.title.is_empty()
                            || c.title == truncate_title(&first_user);
                        if !clean.is_empty() && still_default {
                            c.title = clean;
                        }
                        c.title_attempted = true;
                    }
                    self.save_chats();
                }
                AppEvent::RevertDone {
                    chat_id,
                    prompt,
                    ok,
                    note,
                } => {
                    // Success is silent (the transcript/input already
                    // reflect it); only failures surface a status line.
                    if !ok {
                        self.set_status(truncate_words(&note, 120));
                    }
                    if ok {
                        if let Some(p) = prompt {
                            if self.active_id == chat_id {
                                self.start_turn(p, true);
                            }
                        }
                    }
                    self.reg_cache = None;
                }
                AppEvent::Msg(m) => self.set_status(m),
            }
        }
    }

    pub async fn run(&mut self) -> Result<()> {
        // The TUI owns fd 2 while the alternate screen is up: library
        // warnings go to agent0.log, never the terminal (see config::elog).
        crate::config::set_stderr_quiet(true);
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
        crate::config::set_stderr_quiet(false);
        result
    }

    async fn event_loop(
        &mut self,
        terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    ) -> Result<()> {
        loop {
            self.poll_events();
            // Animations run on the wall clock (100 ms units), never on
            // the event-loop counter: mouse churn cannot stall/skip them.
            let tick = anim_tick();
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
                // Single-line surfaces (rename/palette) strip controls;
                // the chat input keeps newlines intact.
                let clean: String = text.chars().filter(|c| !c.is_control()).collect();
                if self.rename_chat_id.is_some() {
                    self.rename_buffer.push_str(&clean);
                } else if self.provider_open {
                    self.modal_paste(&text);
                } else if self.palette.is_some() {
                    if let Some(p) = self.palette.as_mut() {
                        p.query.push_str(&clean);
                    }
                    self.refresh_palette();
                } else if self.view == View::Chat {
                    let pasted = normalize_paste(&text);
                    self.insert_input(&pasted);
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
                // Options carry display names (no raw ids in the UI);
                // resolve back to the agent id here.
                let reg = self.graph_registry();
                let resolved = reg
                    .agents
                    .keys()
                    .find(|id| ui_graph::display_full(&reg, id) == value)
                    .cloned()
                    .unwrap_or(value);
                self.graph_selected = Some(resolved);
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
                    if m.selected + 1 < 4 {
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

    /// Truncate to just before the user turn at-or-before `msg_idx`,
    /// reverting notebook-side effects (spawned groups/agents killed)
    /// via `agent::revert_from` under registry -> board locks. With
    /// `regenerate`, the same prompt is re-sent once the revert lands;
    /// otherwise the turn is simply rolled back. Truncation happens
    /// immediately so the transcript never shows the superseded turn
    /// again; the revert task only settles the notebook/registry side.
    fn revert_turn(&mut self, msg_idx: usize, regenerate: bool) {
        let chat = self.active().clone();
        if chat.running {
            self.set_status("running — interrupt before revert");
            return;
        }
        if chat.messages.is_empty() {
            self.set_status("nothing to retry yet");
            return;
        }
        let end = msg_idx.min(chat.messages.len() - 1);
        let Some(u_idx) = chat.messages[..=end].iter().rposition(|m| m.role == "user") else {
            self.set_status("nothing to retry yet");
            return;
        };
        let user = chat.messages[u_idx].clone();
        let ordinal = chat.messages[..u_idx]
            .iter()
            .filter(|m| m.role == "user")
            .count();
        let hist_at = chat
            .history
            .iter()
            .enumerate()
            .filter(|(_, m)| m.role == "user")
            .nth(ordinal)
            .map(|(i, _)| i);
        let from_exec = first_exec_at_or_after(&chat.agent_id, user.ts_ms);
        {
            let c = self.active_mut();
            if let Some(hi) = hist_at {
                c.history.truncate(hi);
            }
            c.messages.truncate(u_idx);
        }
        if !regenerate {
            // Revert puts the user text back in the input box for editing
            // (no "reverted" system message in the transcript; the status
            // line reports it). Retry/regenerate never touches the input.
            self.input = user.text.clone();
            self.cursor = theme::char_len(&self.input);
            self.history_idx = None;
            self.history_draft.clear();
        }
        self.msg_version = self.msg_version.wrapping_add(1);
        self.msg_cache = None;
        self.save_chats();
        match from_exec {
            Some(exec_id) => {
                let tx = self.tx.clone();
                let registry = self.registry.clone();
                let board = self.board.clone();
                let agent_id = chat.agent_id.clone();
                let chat_id = chat.id.clone();
                let prompt = if regenerate {
                    retry_prompt_for(&chat.messages, msg_idx)
                } else {
                    None
                };
                self.runtime_handle.spawn(async move {
                    let mut reg = registry.lock().await;
                    let mut board_guard = board.lock().await;
                    let (ok, note) = match crate::agent::revert_from(
                        &mut reg,
                        &mut board_guard,
                        &agent_id,
                        exec_id,
                    ) {
                        Ok(m) => (true, m),
                        Err(e) => (false, format!("revert failed: {e:#}")),
                    };
                    drop(board_guard);
                    drop(reg);
                    let _ = tx.send(AppEvent::RevertDone {
                        chat_id,
                        prompt,
                        ok,
                        note,
                    });
                });
                self.set_status(
                    if regenerate {
                        "regenerating…"
                    } else {
                        "reverting…"
                    }
                    .to_string(),
                );
            }
            None => {
                if regenerate {
                    self.start_turn(user.text.clone(), true);
                } else {
                    self.set_status("");
                }
            }
        }
    }

    /// Retry = regenerate the turn at-or-before the clicked row (never
    /// appends a duplicate). Copy writes that row's text to the system
    /// clipboard on a best-effort basis.
    fn apply_msg_action(&mut self, action: MsgAction) {
        let chat = self.active().clone();
        match action {
            MsgAction::Retry(idx) => {
                self.revert_turn(idx, true);
            }
            MsgAction::Copy(idx) => match copy_text_for(&chat.messages, idx) {
                Some(t) if copy_to_clipboard(&t) => {
                    self.set_status("reply copied to clipboard");
                }
                Some(_) => self.set_status("copy failed - xclip/pbcopy unavailable"),
                None => self.set_status("no assistant reply to copy yet"),
            },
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
            2 => self.archive_chat(chat_id),
            3 => self.delete_chat(chat_id),
            _ => {}
        }
    }

    fn handle_msg_menu_key(&mut self, code: KeyCode, _mods: KeyModifiers) {
        let mut close = false;
        let mut activate: Option<usize> = None;
        if let Some(m) = self.msg_menu.as_mut() {
            match code {
                KeyCode::Up => m.selected = m.selected.saturating_sub(1),
                KeyCode::Down => {
                    if m.selected + 1 < 4 {
                        m.selected += 1;
                    }
                }
                KeyCode::Enter => activate = Some(m.selected),
                KeyCode::Esc => close = true,
                _ => {}
            }
        }
        if close {
            self.msg_menu = None;
            return;
        }
        if let Some(i) = activate {
            let idx = self.msg_menu.as_ref().map(|m| m.msg_idx);
            self.msg_menu = None;
            if let Some(idx) = idx {
                self.apply_msg_menu_action(idx, i);
            }
        }
    }

    /// Message Actions popup (double-click a user message):
    /// 0 Jump to view, 1 Revert, 2 Copy, 3 Fork.
    fn apply_msg_menu_action(&mut self, msg_idx: usize, action: usize) {
        let chat = self.active().clone();
        let Some(msg) = chat.messages.get(msg_idx).cloned() else {
            return;
        };
        match action {
            0 => {
                // Scroll so the message sits mid-viewport.
                if let Some(cache) = self.msg_cache.as_ref() {
                    if let Some(range) = cache.ranges.iter().rev().find(|r| r.msg_idx == msg_idx) {
                        let total = cache.total_lines as i32;
                        let visible = i32::from(cache.viewport_h.max(1));
                        let max_scroll = (total - visible).max(0);
                        let y_target = (range.start as i32 - visible / 2).clamp(0, max_scroll);
                        self.scroll = (max_scroll - y_target).max(0) as u16;
                    }
                }
            }
            1 => {
                self.revert_turn(msg_idx, false);
            }
            2 => {
                if copy_to_clipboard(&msg.text) {
                    self.set_status("message copied to clipboard");
                } else {
                    self.set_status("copy failed - xclip/pbcopy unavailable");
                }
            }
            3 => {
                if chat.running {
                    self.set_status("running — interrupt before forking");
                    return;
                }
                let ordinal = chat.messages[..msg_idx]
                    .iter()
                    .filter(|m| m.role == "user")
                    .count();
                let hist_end = chat
                    .history
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| m.role == "user")
                    .nth(ordinal)
                    .map(|(i, _)| i + 1);
                let title = format!("{} (fork)", chat.title);
                let new_id = self.new_chat_inner(&title);
                if let Some(c) = self.chats.iter_mut().find(|c| c.id == new_id) {
                    c.messages = chat.messages[..=msg_idx].to_vec();
                    if let Some(he) = hist_end {
                        c.history = chat.history[..he].to_vec();
                    }
                }
                self.msg_version = self.msg_version.wrapping_add(1);
                self.msg_cache = None;
                self.save_chats();
                self.set_status("forked chat");
            }
            _ => {}
        }
    }

    /// Pure key mapping for the graph toggle. G only works on an empty input;
    /// Ctrl-G works anywhere; Alt-G works even while typing.
    /// Graph toggle is Ctrl/Alt+G ONLY. A bare `G` shortcut on empty
    /// input hijacked any sentence starting with a capital G into the
    /// graph view, where following letters fired popup actions
    /// (p=pause, a=archive, k=kill) — typing must never do that.
    fn graph_toggle_key(code: KeyCode, mods: KeyModifiers) -> bool {
        let ctrl = mods.contains(KeyModifiers::CONTROL);
        let alt = mods.contains(KeyModifiers::ALT);
        (ctrl || alt) && matches!(code, KeyCode::Char('g' | 'G'))
    }

    /// Text width used by the last input draw (falls back to terminal size).
    fn input_text_width(&self) -> usize {
        if let Some(r) = self.input_rect {
            return (r.width.saturating_sub(2)).max(1) as usize;
        }
        crossterm::terminal::size()
            .map(|(w, _)| (w.saturating_sub(6)).max(1) as usize)
            .unwrap_or(40)
    }

    /// Move the insertion cursor one visual row within the wrapped input.
    /// Returns false at the first/last line so callers fall back to history.
    fn move_cursor_vertical(&mut self, delta: i32) -> bool {
        let width = self.input_text_width();
        let (lines, (row, col)) = wrap_with_cursor(&self.input, self.cursor, width);
        let target = row as i32 + delta;
        if target < 0 || target as usize >= lines.len() {
            return false;
        }
        self.cursor = char_index_for_cell(&self.input, width, target as usize, col);
        true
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
                KeyCode::Char('u') if ctrl => {
                    self.rename_buffer.clear();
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
        if self.msg_menu.is_some() {
            self.handle_msg_menu_key(code, mods);
            return;
        }

        if ctrl && code == KeyCode::Char('c') {
            self.ctrl_c_all();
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
        if Self::graph_toggle_key(code, mods) {
            self.enter_graph();
            return;
        }
        // F1 opens Help anywhere in the chat view (even mid-draft).
        // No bare-printable shortcuts (`?`, `G`): a sentence starting
        // with that character must type normally, not switch views.
        // Modal/palette/picker/menus/rename above keep priority, and
        // the autocomplete overlay does too.
        if code == KeyCode::F(1) && self.cmd_overlay.is_none() && !self.popup_open {
            self.view = View::Help;
            return;
        }
        if let KeyCode::Char(d) = code {
            if alt && d.is_ascii_digit() {
                if let Some(n) = d.to_digit(10) {
                    if let Some(id) = sorted_chat_id(&self.chats, n as usize, &self.cwd) {
                        self.activate_chat(&id);
                        return;
                    }
                }
            }
        }
        // Shift+Enter (and Ctrl+J, which some terminals report as
        // Char('\n')) insert a newline instead of submitting. Plain
        // Enter still submits / accepts the autocomplete below.
        let shift = mods.contains(KeyModifiers::SHIFT);
        if (code == KeyCode::Enter && shift) || code == KeyCode::Char('\n') {
            self.insert_input("\n");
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
            KeyCode::End => {
                // Empty input: End jumps the transcript to the latest.
                // With a draft, End keeps its cursor-to-end meaning.
                if self.input.is_empty() {
                    self.scroll = 0;
                } else {
                    self.cursor = self.input.chars().count()
                }
            }
            KeyCode::Esc => {
                // No overlay consumed this Esc (those return earlier):
                // a second Esc within 600 ms interrupts the main agent
                // only. Subagents run on their own channels and are
                // unaffected (board wakes re-wake main naturally).
                let now = now_ms_local();
                if self.last_esc_ms > 0 && now.saturating_sub(self.last_esc_ms) <= 600 {
                    let agent_id = self.active().agent_id.clone();
                    crate::agent::signal_agent_interrupt(&agent_id);
                    self.last_esc_ms = 0;
                    self.set_status("interrupt sent (main agent)");
                } else {
                    self.last_esc_ms = now;
                }
            }
            KeyCode::Up => {
                // Multi-line input: Up moves within the wrapped text unless
                // the cursor is already on the first visual line.
                if self.move_cursor_vertical(-1) {
                    self.refresh_cmd_overlay();
                    return;
                }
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
                if self.move_cursor_vertical(1) {
                    self.refresh_cmd_overlay();
                    return;
                }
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
            // Readline-style line editing: U kills to start, K kills to
            // end, A/E jump to start/end of input. (Ctrl+W stays bound
            // to close-chat above, so no word-kill arm here.)
            KeyCode::Char('u') if ctrl => {
                let mut chars: Vec<char> = self.input.chars().collect();
                chars.drain(..self.cursor.min(chars.len()));
                self.cursor = 0;
                self.input = chars.into_iter().collect();
            }
            KeyCode::Char('k') if ctrl => {
                let cur = self.cursor;
                let mut chars: Vec<char> = self.input.chars().collect();
                chars.truncate(cur.min(chars.len()));
                self.input = chars.into_iter().collect();
            }
            KeyCode::Char('a') if ctrl => self.cursor = 0,
            KeyCode::Char('e') if ctrl => {
                self.cursor = self.input.chars().count();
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

    /// Zoom while keeping the graph point under the canvas centre
    /// fixed. Without this, zooming from a zoom-1-centred offset
    /// flings a small graph offscreen (blank canvas) — centre math in
    /// `draw_graph` only runs on enter/fit.
    fn zoom_graph(&mut self, delta: i32) {
        let old = i64::from(self.graph_zoom.clamp(1, 3));
        let new = (old + i64::from(delta)).clamp(1, 3);
        if new == old {
            return;
        }
        let (w, h) = crossterm::terminal::size().unwrap_or((100, 30));
        let cw = i64::from(w.saturating_sub(4));
        let ch = i64::from(h.saturating_sub(5));
        let gx = i64::from(self.graph_offset.0) + cw / 2 / old;
        let gy = i64::from(self.graph_offset.1) + ch / 2 / old;
        self.graph_offset.0 = i32::try_from(gx - cw / 2 / new).unwrap_or(i32::MAX);
        self.graph_offset.1 = i32::try_from(gy - ch / 2 / new).unwrap_or(i32::MAX);
        self.graph_zoom = u8::try_from(new).unwrap_or(3);
        self.clamp_graph_offset();
    }

    fn graph_fit(&mut self) {
        let reg = self.graph_registry();
        let root = self.active().agent_id.clone();
        let entries = ui_graph::chat_subtree(&reg, &root);
        let layout = ui_graph::layout_graph3_aligned(&entries);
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
        if ctrl && code == KeyCode::Char('c') {
            // Graph Ctrl-C closes the popup first; a second one (now in
            // the graph proper) runs the interrupt-all/quit logic.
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
            KeyCode::Char('p' | 'P') if !ctrl => self.popup_graph_action(GraphAction::Pause),
            KeyCode::Char('w' | 'W') if !ctrl => self.popup_graph_action(GraphAction::Wake),
            KeyCode::Char('a' | 'A') if !ctrl => self.popup_graph_action(GraphAction::Archive),
            KeyCode::Char('s' | 'S') if !ctrl => self.popup_graph_action(GraphAction::Stop),
            KeyCode::Char('r' | 'R') if !ctrl => self.popup_graph_action(GraphAction::Wake),
            KeyCode::Char('k' | 'K') if !ctrl => self.popup_graph_action(GraphAction::Kill),
            _ => {}
        }
    }

    /// Map a base action to its group variant when a group is selected
    /// (Pause<->GroupRun resume, Wake<->GroupRun, Stop<->GroupStop,
    /// Archive<->GroupArchive; Kill applies to both).
    fn popup_graph_action(&mut self, base: GraphAction) {
        let Some(id) = self.graph_selected.clone() else {
            return;
        };
        let is_group = id.starts_with("group:");
        let action = match (base, is_group) {
            (GraphAction::Pause, true) | (GraphAction::Wake, true) => GraphAction::GroupRun,
            (GraphAction::Stop, true) => GraphAction::GroupStop,
            (GraphAction::Archive, true) => GraphAction::GroupArchive,
            _ => base,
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
            KeyCode::F(1) => {
                self.view = View::Help;
                return;
            }
            KeyCode::Esc | KeyCode::Char('q' | 'G') => {
                self.graph_back();
                return;
            }
            KeyCode::Char('g') if alt || ctrl => {
                self.graph_back();
                return;
            }
            KeyCode::Char('c') if ctrl => {
                self.ctrl_c_all();
                return;
            }
            KeyCode::Left | KeyCode::Char('h') => self.graph_offset.0 += 4,
            KeyCode::Right | KeyCode::Char('l') => self.graph_offset.0 -= 4,
            KeyCode::Up | KeyCode::Char('k') => self.graph_offset.1 += 2,
            KeyCode::Down | KeyCode::Char('j') => self.graph_offset.1 -= 2,
            KeyCode::Char('+' | '=') => self.zoom_graph(1),
            KeyCode::Char('-' | '_') => self.zoom_graph(-1),
            KeyCode::Char('0') => {
                self.graph_offset = (0, 0);
                self.graph_zoom = 1;
                self.graph_center_pending = true;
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
            KeyCode::Char('K') => {
                self.graph_action(GraphAction::Kill);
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
        let layout = ui_graph::layout_graph3_aligned(&entries);
        let mut ids: Vec<String> = layout.agents.iter().map(|a| a.id.clone()).collect();
        ids.extend(layout.groups.iter().map(|g| format!("group:{}", g.gid)));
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
        self.hover_pos = Some((x, y));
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
            if matches!(me.kind, MouseEventKind::Moved) {
                // Hover over the model list drives both the selection and
                // the detail pane; leaving the list falls back to the
                // keyboard/wheel selection.
                if self.modal.stage == ModalStage::Models {
                    let hit = self
                        .modal_model_rects
                        .iter()
                        .find(|(_, r)| rect_contains(*r, x, y))
                        .map(|(pos, _)| *pos);
                    match hit {
                        Some(pos) => {
                            self.modal.discovered_idx = pos;
                            self.modal.hover_idx = Some(pos);
                        }
                        None => self.modal.hover_idx = None,
                    }
                }
                return;
            }
            if matches!(
                me.kind,
                MouseEventKind::ScrollDown | MouseEventKind::ScrollUp
            ) {
                // Wheel moves the Models selection; the draw-time
                // `list_offset` adjustment keeps it in the window.
                if self.modal.stage == ModalStage::Models {
                    match me.kind {
                        MouseEventKind::ScrollDown => {
                            if self.modal.discovered_idx + 1 < self.modal.visible.len() {
                                self.modal.discovered_idx += 1;
                            }
                        }
                        MouseEventKind::ScrollUp => {
                            self.modal.discovered_idx = self.modal.discovered_idx.saturating_sub(1);
                        }
                        _ => {}
                    }
                    self.modal.hover_idx = None;
                }
                return;
            }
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
                        self.modal.hover_idx = Some(idx);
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

    /// Message index under a screen point, from the last draw's cache.
    fn msg_at_screen(&self, x: u16, y: u16) -> Option<usize> {
        let cache = self.msg_cache.as_ref()?;
        if y < cache.area_y || x < cache.area_x {
            return None;
        }
        let line = cache.top_line + (y - cache.area_y) as usize;
        if line >= cache.total_lines {
            return None;
        }
        cache
            .ranges
            .iter()
            .rev()
            .find(|r| r.start <= line)
            .map(|r| r.msg_idx)
    }

    fn handle_chat_mouse(&mut self, me: crossterm::event::MouseEvent) {
        let (x, y) = (me.column, me.row);
        match me.kind {
            MouseEventKind::Moved => {
                // hover_pos was recorded by handle_mouse; draw reads it.
            }
            MouseEventKind::ScrollDown | MouseEventKind::ScrollUp => {
                let down = matches!(me.kind, MouseEventKind::ScrollDown);
                // Wheel anywhere in the sidebar column (any y) scrolls
                // the sidebar — checked before the messages branch.
                let over_sidebar = self
                    .sidebar_area
                    .map(|r| x >= r.x && x < r.x + r.width)
                    .unwrap_or_else(|| x < 32);
                if over_sidebar && self.chat_menu.is_none() {
                    // Wheel anywhere over the sidebar (not just on a chat
                    // row) scrolls the chat list. Record the active chat
                    // as ensured so the next draw cannot snap the window
                    // back before the id-change ensure has even run.
                    self.sidebar_scroll = sidebar_scroll_after_wheel(self.sidebar_scroll, down);
                    self.sidebar_ensured_active = Some(self.active_id.clone());
                } else if let Some(m) = self.chat_menu.as_mut() {
                    // Wheel scrolls the chat context menu when it is open
                    // (selection moves; the draw window follows it).
                    if down {
                        if m.selected + 1 < 4 {
                            m.selected += 1;
                        }
                    } else {
                        m.selected = m.selected.saturating_sub(1);
                    }
                } else {
                    // Messages: wheel down moves toward the latest
                    // (scroll = offset-from-bottom decreases), wheel up
                    // toward older messages (it increases).
                    self.scroll = scroll_after_wheel(self.scroll, down);
                }
            }
            MouseEventKind::Drag(MouseButton::Left) => {
                if let Some(d) = self.sidebar_drag.as_mut() {
                    d.cur_y = y;
                    if y.abs_diff(d.start_y) > 2 {
                        d.dragging = true;
                    }
                }
            }
            MouseEventKind::Up(MouseButton::Left) => {
                if let Some(d) = self.sidebar_drag.take() {
                    if d.dragging {
                        let target = self
                            .sidebar_rects
                            .iter()
                            .find(|(r, _)| rect_contains(*r, x, y))
                            .map(|(_, id)| id.clone());
                        reorder_chat(&mut self.chats, &d.chat_id, target.as_deref());
                        self.save_chats();
                        self.set_status("chat reordered");
                    } else {
                        self.activate_chat(&d.chat_id);
                    }
                }
            }
            MouseEventKind::Down(MouseButton::Right) => {
                for (r, id) in self.sidebar_rects.clone() {
                    if rect_contains(r, x, y) {
                        self.menu_anchor = Some(r);
                        self.chat_menu = Some(ChatMenu {
                            chat_id: id,
                            selected: 0,
                            scroll: 0,
                        });
                        return;
                    }
                }
            }
            MouseEventKind::Down(MouseButton::Left) => {
                let overlay_open = self.palette.is_some()
                    || self.picker.is_some()
                    || self.chat_menu.is_some()
                    || self.msg_menu.is_some()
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
                    if let Some((r, id)) = self.sidebar_more_rect.clone() {
                        if rect_contains(r, x, y) {
                            self.menu_anchor = Some(r);
                            self.chat_menu = Some(ChatMenu {
                                chat_id: id,
                                selected: 0,
                                scroll: 0,
                            });
                            return;
                        }
                    }
                    if let Some(r) = self.latest_rect {
                        if rect_contains(r, x, y) {
                            self.scroll = 0;
                            return;
                        }
                    }
                    // Live Thinking row: double-click expands the captured
                    // reasoning (single click just records the gesture so
                    // the row never toggles the message underneath).
                    let live_row_hit = self.msg_cache.as_ref().is_some_and(|cache| {
                        cache.live_thinking_line.is_some_and(|line| {
                            let row = line.wrapping_sub(cache.top_line);
                            line >= cache.top_line
                                && row < cache.viewport_h as usize
                                && y == cache.area_y + row as u16
                                && x >= cache.area_x
                        })
                    });
                    if live_row_hit {
                        let now = std::time::Instant::now();
                        let double = matches!(
                            self.last_live_click,
                            Some(t) if now.duration_since(t) <= Duration::from_millis(400)
                        );
                        self.last_live_click = Some(now);
                        if double {
                            let cur = self.active().live_expanded;
                            self.active_mut().live_expanded = !cur;
                            self.msg_version = self.msg_version.wrapping_add(1);
                            self.msg_cache = None;
                        }
                        return;
                    }
                    // Message rows: double-click a user message opens
                    // Message Actions; thought/tool/error rows toggle
                    // on double-click only (a single-click toggle made
                    // a double-click open+close instantly).
                    if let Some(mi) = self.msg_at_screen(x, y) {
                        let now = std::time::Instant::now();
                        let double = matches!(
                            self.last_msg_click,
                            Some((prev, t)) if prev == mi
                                && now.duration_since(t) <= Duration::from_millis(400)
                        );
                        self.last_msg_click = Some((mi, now));
                        let (role, thought, is_tool) = {
                            let m = &self.active().messages[mi];
                            (m.role.clone(), m.thought, is_tool_row(m))
                        };
                        if double && role == "user" {
                            self.msg_menu = Some(MsgMenu {
                                msg_idx: mi,
                                selected: 0,
                            });
                            return;
                        }
                        if (thought || is_tool || role == "error") && double {
                            let c = self.active_mut();
                            if let Some(m) = c.messages.get_mut(mi) {
                                m.expanded = !m.expanded;
                            }
                            self.msg_version = self.msg_version.wrapping_add(1);
                            self.msg_cache = None;
                            self.save_chats();
                            return;
                        }
                        return;
                    }
                }
                if self.msg_menu.is_some() {
                    for (r, idx) in self.msg_menu_rects.clone() {
                        if rect_contains(r, x, y) {
                            let mi = self.msg_menu.as_ref().map(|m| m.msg_idx);
                            self.msg_menu = None;
                            if let Some(mi) = mi {
                                self.apply_msg_menu_action(mi, idx);
                            }
                            return;
                        }
                    }
                    self.msg_menu = None;
                    return;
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
                if !self.sidebar_collapsed {
                    for (r, id) in self.sidebar_rects.clone() {
                        if rect_contains(r, x, y) {
                            // Activation lands on mouse-up unless this
                            // becomes a vertical drag-reorder.
                            self.sidebar_drag = Some(SidebarDrag {
                                chat_id: id,
                                start_y: y,
                                cur_y: y,
                                dragging: false,
                            });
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
                    // Log tab renders like the chat: double-click toggles
                    // a thought/tool/error row's expanded state.
                    if self.popup_tab == PopupTab::Log {
                        if let Some(content) = self.popup_content {
                            if rect_contains(content, x, y) {
                                let virtual_line =
                                    self.popup_scroll as usize + (y - content.y) as usize;
                                let msg_line =
                                    virtual_line.saturating_sub(self.popup_first_msg_line);
                                let mi = self
                                    .popup_ranges
                                    .iter()
                                    .rev()
                                    .find(|r| {
                                        r.start <= msg_line
                                            && virtual_line >= self.popup_first_msg_line
                                    })
                                    .map(|r| r.msg_idx);
                                if let Some(mi) = mi {
                                    let toggleable = self
                                        .popup_msgs
                                        .get(mi)
                                        .map(|m| m.thought || is_tool_row(m) || m.role == "error")
                                        .unwrap_or(false);
                                    if toggleable {
                                        let now = std::time::Instant::now();
                                        let double = matches!(
                                            self.last_popup_click,
                                            Some((prev, t)) if prev == mi
                                                && now.duration_since(t) <= Duration::from_millis(400)
                                        );
                                        self.last_popup_click = Some((mi, now));
                                        if double && !self.popup_expanded.remove(&mi) {
                                            self.popup_expanded.insert(mi);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    return;
                }
                self.graph_last_mouse = Some((x, y));
                // Reverse: agent boxes are recorded after their enclosing
                // group, so the innermost box wins the hit test.
                for (r, id) in self.node_rects.clone().into_iter().rev() {
                    if rect_contains(r, x, y) {
                        // Single click selects; double-click (same node,
                        // within two cells, within 400ms) opens the popup.
                        let now = std::time::Instant::now();
                        let double = matches!(
                            &self.graph_last_click,
                            Some((ref prev, prev_pos, t)) if prev == &id
                                && within_two_cells(*prev_pos, (x, y))
                                && now.duration_since(*t) <= Duration::from_millis(400)
                        );
                        self.graph_last_click = Some((id.clone(), (x, y), now));
                        self.graph_selected = Some(id);
                        if double {
                            self.popup_open = true;
                            self.popup_tab = PopupTab::Log;
                            self.popup_scroll = 0;
                        }
                        return;
                    }
                }
            }
            MouseEventKind::Drag(MouseButton::Left) => {
                if self.popup_open {
                    return;
                }
                if let Some((lx, ly)) = self.graph_last_mouse {
                    // Content follows the mouse: screen = (graph - offset) *
                    // zoom + origin, so dragging right must decrease offset.
                    self.graph_offset.0 -= x as i32 - lx as i32;
                    self.graph_offset.1 -= y as i32 - ly as i32;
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
                self.graph_offset = graph_offset_after_wheel(self.graph_offset, !up);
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
                KeyCode::Char('a') if ctrl => {
                    if self.modal.preset().oauth.is_some() {
                        self.start_oauth_signin();
                    } else {
                        self.set_status("this provider has no browser sign-in");
                    }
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
                    self.modal.hover_idx = None;
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    if self.modal.discovered_idx + 1 < self.modal.visible.len() {
                        self.modal.discovered_idx += 1;
                    }
                    self.modal.hover_idx = None;
                }
                KeyCode::Enter => {
                    let m = self
                        .modal
                        .effective_model()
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
                    if self.modal.standalone_models {
                        self.provider_open = false;
                        self.modal.standalone_models = false;
                    } else {
                        self.modal.stage = ModalStage::Fields;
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
                    if self.modal.standalone_models {
                        self.provider_open = false;
                        self.modal.standalone_models = false;
                    } else {
                        self.modal.stage = ModalStage::Fields;
                    }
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
        // Rows: main / input box (auto-height) / info line. No tab bar.
        let text_w = (area.width.saturating_sub(4)).max(1) as usize;
        let (wrapped, _) = wrap_with_cursor(&self.input, self.cursor, text_w);
        let input_h = input_box_height(wrapped.len());
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Min(0),
                Constraint::Length(input_h),
                Constraint::Length(1),
            ])
            .split(area);
        let sidebar_w = if self.sidebar_collapsed {
            3u16
        } else {
            ((area.width / 5).clamp(24, 32) as u16).min(rows[0].width)
        };
        let main = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Length(sidebar_w), Constraint::Min(0)])
            .split(rows[0]);
        if self.sidebar_collapsed {
            self.sidebar_rects.clear();
            self.sidebar_more_rect = None;
            self.new_chat_rect = None;
            self.draw_sidebar_rail(f, main[0], tick);
        } else {
            self.draw_sidebar(f, main[0], tick);
        }
        self.draw_messages(f, main[1]);
        self.draw_input(f, rows[1]);
        self.draw_status(f, rows[2], tick);

        // Floating layers, last one on top.
        self.draw_cmd_overlay(f);
        self.draw_chat_menu(f);
        self.draw_msg_menu(f);
        self.draw_palette(f);
        self.draw_picker(f);
    }

    /// Sidebar dot for a chat: spinner ONLY while this process is
    /// running this chat's turn (`chat.running`); a green `●` ONLY for
    /// unread chats; otherwise a blank gutter. The registry snapshot is
    /// deliberately NOT consulted: it lags the live `Arc` by up to the
    /// cache TTL and fresh roots were historically created `Running`,
    /// both of which made idle chats spin. `chat.running` is owned by
    /// this process's turn lifecycle (set at send, cleared at
    /// TurnDone/TurnError, false after restart recovery).
    fn chat_dot(_reg: &Registry, chat: &ChatSession, at: u64) -> (&'static str, Style) {
        chat_gutter(chat.running, chat.unread, at)
    }

    fn draw_sidebar_rail(&mut self, f: &mut Frame, area: Rect, _tick: u64) {
        if area.width == 0 || area.height == 0 {
            return;
        }
        self.sidebar_area = Some(area);
        // Collapsed rail is 3 cells wide; the toggle glyph is centred
        // and lights up with the accent colour on hover.
        // Full rail height x rail width (3) hit rect: any click on the
        // collapsed rail expands the sidebar.
        let toggle = Rect {
            x: area.x,
            y: area.y,
            width: area.width.min(3),
            height: area.height,
        };
        self.collapse_rect = Some(toggle);
        let toggle_style = if self.is_hovered(toggle) {
            theme::accent_text()
        } else {
            theme::subtle()
        };
        let glyph_x = area.x + area.width / 2;
        f.render_widget(
            Paragraph::new(Span::styled("››", toggle_style)),
            Rect {
                x: area.x + (area.width.saturating_sub(2) / 2),
                y: area.y,
                width: 2.min(area.width),
                height: 1,
            },
        );
        let reg = self.graph_registry();
        let at = anim_tick();
        let visible = self.visible_chats();
        self.sidebar_scroll = sidebar_scroll_clamp(
            self.sidebar_scroll,
            visible.len(),
            area.height.saturating_sub(2) as usize,
        );
        for (row, &i) in visible
            .iter()
            .skip(self.sidebar_scroll)
            .take(area.height.saturating_sub(2) as usize)
            .enumerate()
        {
            let y = area.y + 2 + row as u16;
            let c = &self.chats[i];
            let (mark, style) = Self::chat_dot(&reg, c, at);
            f.render_widget(
                Paragraph::new(Span::styled(mark, style)),
                Rect {
                    x: glyph_x,
                    y,
                    width: 1,
                    height: 1,
                },
            );
        }
    }

    fn draw_sidebar(&mut self, f: &mut Frame, area: Rect, _tick: u64) {
        self.sidebar_rects.clear();
        self.sidebar_more_rect = None;
        self.sidebar_area = Some(area);
        if area.width < 4 || area.height < 3 {
            return;
        }
        // Top row: new chat (left) + collapse toggle (3-cell hit rect at
        // the right edge, glyph centred inside it).
        let new_rect = Rect {
            x: area.x,
            y: area.y,
            width: area.width.saturating_sub(3),
            height: 1,
        };
        self.new_chat_rect = Some(new_rect);
        let new_hover = self.is_hovered(new_rect);
        f.render_widget(
            Paragraph::new(Span::styled(
                theme::truncate_silent("+ New chat", new_rect.width as usize),
                if new_hover {
                    Style::default()
                        .fg(Palette::fg())
                        .bg(Palette::accent_soft())
                } else {
                    theme::accent_text()
                },
            )),
            new_rect,
        );
        let collapse = Rect {
            x: area.x + area.width.saturating_sub(3),
            y: area.y,
            width: 3.min(area.width),
            height: 1,
        };
        self.collapse_rect = Some(collapse);
        let collapse_style = if self.is_hovered(collapse) {
            theme::accent_text()
        } else {
            theme::subtle()
        };
        f.render_widget(
            Paragraph::new(Span::styled("‹‹", collapse_style)),
            Rect {
                x: collapse.x,
                y: collapse.y,
                width: 2.min(collapse.width),
                height: 1,
            },
        );

        let reg = self.graph_registry();
        let at = anim_tick();
        // Scrollable chat list: rows are section headers + chats.
        // `sidebar_scroll` windows them; on selection change the active
        // chat is scrolled into view (ensure flag set by activate_chat).
        let capacity = area.height.saturating_sub(1) as usize;
        {
            let vis = self.visible_chats();
            let mut all_rows: Vec<Option<usize>> = Vec::new();
            for pinned_flag in [true, false] {
                let seg: Vec<usize> = vis
                    .iter()
                    .copied()
                    .filter(|&i| self.chats[i].pinned == pinned_flag)
                    .collect();
                if !seg.is_empty() {
                    all_rows.push(None);
                    all_rows.extend(seg.iter().copied().map(Some));
                }
            }
            if self.sidebar_ensured_active.as_deref() != Some(self.active_id.as_str()) {
                if let Some(pos) = all_rows.iter().position(|r| {
                    r.map(|i| self.chats[i].id == self.active_id)
                        .unwrap_or(false)
                }) {
                    self.sidebar_scroll = scroll_offset_for(
                        pos,
                        self.sidebar_scroll,
                        capacity.max(1),
                        all_rows.len(),
                    );
                }
                self.sidebar_ensured_active = Some(self.active_id.clone());
            }
            self.sidebar_scroll =
                sidebar_scroll_clamp(self.sidebar_scroll, all_rows.len(), capacity);
        }
        let scroll_from = self.sidebar_scroll;
        let scroll_to = scroll_from + capacity;
        let mut row_pos = 0usize;
        let mut y = area.y + 1;
        let mut drawn = 0usize;
        let order = self.visible_chats();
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
        'outer: for (title, group) in [("PINNED", &pinned), ("RECENTS", &recent)] {
            if group.is_empty() {
                continue;
            }
            let header_pos = row_pos;
            row_pos += 1;
            if header_pos >= scroll_to {
                break 'outer;
            }
            if header_pos >= scroll_from {
                if y >= area.y + area.height {
                    break 'outer;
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
            }
            for &i in group {
                let chat_pos = row_pos;
                row_pos += 1;
                if chat_pos < scroll_from {
                    continue;
                }
                if chat_pos >= scroll_to {
                    break 'outer;
                }
                if y >= area.y + area.height {
                    break;
                }
                let (cid, ctitle, gutter, gutter_style) = {
                    let c = &self.chats[i];
                    let (g, s) = Self::chat_dot(&reg, c, at);
                    (c.id.clone(), c.title.clone(), g, s)
                };
                let active = cid == self.active_id;
                let is_renaming = self.rename_chat_id.as_deref() == Some(cid.as_str());
                let rail = if active { "›" } else { " " };
                let r = Rect {
                    x: area.x,
                    y,
                    width: area.width,
                    height: 1,
                };
                self.sidebar_rects.push((r, cid.clone()));
                let hovered = self.is_hovered(r);
                let in_drag_target = self
                    .sidebar_drag
                    .as_ref()
                    .map(|d| d.dragging && self.hover_pos.map(|(_, hy)| hy == y).unwrap_or(false))
                    .unwrap_or(false);
                // Hovered rows marquee long titles; otherwise the title
                // truncates silently at the sidebar width.
                let avail = area.width.saturating_sub(4) as usize;
                let display_title = if hovered && !is_renaming {
                    marquee_slice(&ctitle, avail, at)
                } else {
                    theme::truncate_silent(&ctitle, avail)
                };
                if is_renaming {
                    let label = theme::truncate_silent(&self.rename_buffer, avail);
                    let row = format!("{gutter}{rail} {label}▍");
                    let style = if active {
                        Style::default()
                            .fg(Palette::fg())
                            .bg(Palette::accent_soft())
                    } else {
                        theme::body()
                    };
                    f.render_widget(Paragraph::new(Span::styled(row, style)), r);
                } else if active {
                    let row = format!("{gutter}{rail} {display_title}");
                    let line = gradient_line_with(&row, area.width as usize, |_| Palette::fg());
                    f.render_widget(Paragraph::new(line), r);
                } else {
                    let style = if in_drag_target {
                        Style::default()
                            .fg(Palette::fg())
                            .bg(Palette::accent_soft())
                    } else if hovered {
                        Style::default()
                            .fg(Palette::fg())
                            .bg(Palette::surface_alt())
                    } else {
                        theme::body()
                    };
                    let line = Line::from(vec![
                        Span::styled(gutter.to_string(), gutter_style),
                        Span::styled(format!("{rail} {display_title}"), style),
                    ]);
                    f.render_widget(Paragraph::new(line), r);
                }
                // The ⋯ chip exists only on the active or hovered row.
                if (active || hovered) && area.width >= 4 {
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
                    self.sidebar_more_rect = Some((chip, cid.clone()));
                }
                y += 1;
                drawn += 1;
            }
        }
        if drawn == 0 {
            f.render_widget(
                Paragraph::new(Span::styled("No chats here", theme::subtle())),
                Rect {
                    x: area.x,
                    y: area.y + 1,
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
        self.latest_rect = None;
        if area.width == 0 || area.height == 0 {
            return;
        }
        // Borrowed scalar snapshot: the per-frame draw path must never
        // deep-clone the whole ChatSession (messages + history included).
        let width = area.width as usize;
        let at = anim_tick();
        let idx = self.active_idx();
        let (has_turn, running, turn_started_ms, streaming_empty, live_tool_is_none) = {
            let chat = &self.chats[idx];
            (
                chat.messages
                    .iter()
                    .any(|m| matches!(m.role.as_str(), "user" | "assistant" | "tool" | "error"))
                    || !chat.streaming.is_empty(),
                chat.running,
                chat.turn_started_ms,
                chat.streaming.is_empty(),
                chat.live_tool.is_none(),
            )
        };
        if !has_turn {
            // No conversation yet: a centered prompt beats a blank canvas.
            self.draw_empty_state(f, area);
            return;
        }
        // Delegate/board spinner identity from the TTL-cached registry
        // snapshot (rarely flips); animation phase/elapsed are NOT in
        // the key — they are patched per frame below.
        let (delegate_running, board_running) = self.delegate_board_running_cached(idx);
        // Live rows this frame: a dangling tool call in history spins;
        // otherwise, while the provider call is in flight and no
        // assistant text has streamed yet, a Thinking row ticks up.
        let pending = pending_tool_call(&self.chats[idx].history);
        let key = {
            let chat = &self.chats[idx];
            let pending_key = pending
                .as_ref()
                .map(|(n, s)| format!("{n}:{s}"))
                .unwrap_or_default();
            let live_tool_key = chat
                .live_tool
                .as_ref()
                .map(|(n, s)| format!("{n}:{s}"))
                .unwrap_or_default();
            MsgCacheKey {
                chat_id: chat.id.clone(),
                msg_count: chat.messages.len(),
                last_lens: chat
                    .messages
                    .last()
                    .map(|m| theme::char_len(&m.text) + theme::char_len(&m.tool_out))
                    .unwrap_or(0),
                streaming_len: theme::char_len(&chat.streaming),
                width,
                msg_version: self.msg_version,
                delegate_running,
                board_running,
                pending_key,
                live_tool_key,
                live_done_key: chat
                    .live_done_tools
                    .iter()
                    .map(|(n, sm)| format!("{n}:{sm}"))
                    .collect::<Vec<_>>()
                    .join("\n"),
                live_reasoning_len: theme::char_len(&chat.live_reasoning),
                live_expanded: chat.live_expanded,
                expanded_hash: expanded_hash(&chat.messages),
            }
        };
        let stale = self
            .msg_cache
            .as_ref()
            .map(|c| c.key != key)
            .unwrap_or(true);
        if stale {
            // Registry snapshot only on a content rebuild, never per frame.
            let reg = self.graph_registry();
            let built = {
                let chat = &self.chats[idx];
                let thought_style = Style::default()
                    .fg(Palette::fg_muted())
                    .bg(Palette::surface());
                let pad = |text: &str, style: Style| -> Line<'static> {
                    let mut t = text.to_string();
                    let n = theme::char_len(&t);
                    if n < width {
                        t.push_str(&" ".repeat(width - n));
                    }
                    Line::from(Span::styled(t, style))
                };
                let expanded_set: HashSet<usize> = chat
                    .messages
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| m.expanded)
                    .map(|(i, _)| i)
                    .collect();
                let rendered = render_messages(
                    &chat.messages,
                    width,
                    at,
                    &expanded_set,
                    Some(&reg),
                    delegate_running,
                );
                let mut lines = rendered.lines;
                // Live rows: a live tool marker spins first; a dangling
                // history tool call spins next; otherwise, while the
                // provider call is in flight and no assistant text has
                // streamed, the Thinking row ticks up (double-click in
                // the mouse handler expands captured live reasoning).
                let mut live_thinking_line: Option<usize> = None;
                let mut live_spin_line: Option<usize> = None;
                let mut live_spin: Option<(String, String)> = None;
                // Finished-this-turn tool rows stay visible (static)
                // while the next provider call streams — otherwise the
                // row vanishes at ToolDone and only pops back above the
                // assistant text when TurnDone synthesises the turn.
                if chat.running {
                    for (name, summary) in &chat.live_done_tools {
                        lines.push(Line::from(Span::styled(
                            format!("\u{21b3} {name}: {summary}"),
                            theme::muted(),
                        )));
                    }
                    if !chat.live_done_tools.is_empty() {
                        lines.push(Line::from(""));
                    }
                }
                if chat.running {
                    if let Some((name, summary)) = &chat.live_tool {
                        live_spin_line = Some(lines.len());
                        live_spin = Some((name.clone(), summary.clone()));
                        lines.push(live_tool_spin_line(name, summary, at, width));
                        lines.push(Line::from(""));
                    } else if let Some((name, summary)) = &pending {
                        live_spin_line = Some(lines.len());
                        live_spin = Some((name.clone(), summary.clone()));
                        lines.push(live_tool_spin_line(name, summary, at, width));
                        lines.push(Line::from(""));
                    } else if chat.streaming.is_empty() && chat.turn_started_ms > 0 {
                        live_thinking_line = Some(lines.len());
                        let secs = now_ms_local().saturating_sub(chat.turn_started_ms) / 1000;
                        lines.push(thinking_row(secs, width));
                        if chat.live_expanded && !chat.live_reasoning.is_empty() {
                            for w in theme::wrap_text(&chat.live_reasoning, 2, width) {
                                lines.push(pad(&w, thought_style));
                            }
                        }
                        lines.push(Line::from(""));
                    }
                }
                if !chat.streaming.is_empty() {
                    let mut md = md_render_lines(&chat.streaming, width);
                    if let Some(last) = md.last_mut() {
                        last.spans
                            .push(Span::styled("\u{258d}", theme::accent_text()));
                    }
                    lines.extend(md);
                }
                (
                    lines,
                    rendered.assistant_actions,
                    rendered.ranges,
                    rendered.spin_lines,
                    live_thinking_line,
                    live_spin_line,
                    live_spin,
                )
            };
            let (
                lines,
                assistant_actions,
                ranges,
                spin_lines,
                live_thinking_line,
                live_spin_line,
                live_spin,
            ) = built;
            let total_lines = lines.len();
            self.msg_cache = Some(MsgCache {
                key,
                lines,
                assistant_actions,
                ranges,
                spin_lines,
                total_lines,
                viewport_h: area.height,
                top_line: 0,
                area_x: area.x,
                area_y: area.y,
                live_thinking_line,
                live_spin_line,
                live_spin,
            });
        }
        let total = self
            .msg_cache
            .as_ref()
            .map(|c| c.lines.len() as u16)
            .unwrap_or(0);
        let y = message_top_line(total, area.height, self.scroll);
        if let Some(cache) = self.msg_cache.as_mut() {
            cache.top_line = y as usize;
            cache.area_x = area.x;
            cache.area_y = area.y;
            cache.viewport_h = area.height;
        }
        // Cheap per-frame animation: patch spinner glyphs, the live tool
        // row, and the Thinking elapsed seconds into the cloned lines.
        // No transcript rebuild happens just because the tick advanced.
        let live_secs = if running && streaming_empty && live_tool_is_none && turn_started_ms > 0 {
            Some(now_ms_local().saturating_sub(turn_started_ms) / 1000)
        } else {
            None
        };
        let mut lines = self
            .msg_cache
            .as_ref()
            .map(|c| c.lines.clone())
            .unwrap_or_default();
        if let Some(cache) = self.msg_cache.as_ref() {
            cache.patch_live(&mut lines, at, live_secs, width);
        }
        f.render_widget(Paragraph::new(lines).scroll((y, 0)), area);

        // Jump-to-latest chip whenever the view is scrolled away from
        // the bottom (scroll = offset-from-bottom > 0).
        if show_latest_chip(self.scroll) && area.width > 10 && area.height > 0 {
            let label = "\u{2193} latest";
            let w = (theme::char_len(label) as u16).saturating_add(2);
            if w <= area.width {
                let r = Rect {
                    x: area.x + area.width - w,
                    y: area.y + area.height - 1,
                    width: w,
                    height: 1,
                };
                self.latest_rect = Some(r);
                let style = if self.is_hovered(r) {
                    chip_hover_style()
                } else {
                    chip_style()
                };
                f.render_widget(Paragraph::new(Span::styled(format!(" {label} "), style)), r);
            }
        }

        // Icon chips live on virtualized rows: map them back to screen rows
        // and redraw so hover can brighten them per frame.
        let actions = self
            .msg_cache
            .as_ref()
            .map(|c| c.assistant_actions.clone())
            .unwrap_or_default();
        for &(line_idx, mi) in &actions {
            let row = line_idx as i32 - y as i32;
            if row < 0 || row >= area.height as i32 {
                continue;
            }
            let sy = area.y + row as u16;
            let retry = Rect {
                x: area.x + 2,
                y: sy,
                width: 3,
                height: 1,
            };
            let copy = Rect {
                x: area.x + 5,
                y: sy,
                width: 3,
                height: 1,
            };
            self.msg_action_rects.push((retry, MsgAction::Retry(mi)));
            self.msg_action_rects.push((copy, MsgAction::Copy(mi)));
            let buf = f.buffer_mut();
            let retry_style = if self.is_hovered(retry) {
                chip_hover_style()
            } else {
                Style::default().fg(Palette::accent())
            };
            let copy_style = if self.is_hovered(copy) {
                chip_hover_style()
            } else {
                theme::muted()
            };
            for (r, glyph, style) in [(retry, "↻", retry_style), (copy, "⧉", copy_style)] {
                if r.x >= area.x + area.width {
                    continue;
                }
                let cell = &mut buf[(r.x, r.y)];
                cell.set_char(glyph.chars().next().unwrap_or(' '));
                cell.set_style(style);
            }
        }
    }

    fn draw_empty_state(&mut self, f: &mut Frame, area: Rect) {
        let question = "What do you want to build?";
        let hint = "Type a message below, or press / for commands";
        let chips: [(&str, &str); 2] = [("Ask anything", "ask"), ("New chat", "new")];
        let chip_row: String = chips
            .iter()
            .map(|(l, _)| format!(" {l} "))
            .collect::<Vec<_>>()
            .join(" ");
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
        // Clamp every rect to the messages area: at narrow widths the
        // full-length text rects extend past the buffer and ratatui
        // panics indexing (width, y). Paragraph truncates to the rect.
        let fit_w = |x: u16, len: usize| -> u16 {
            (len as u16).min((area.x + area.width).saturating_sub(x))
        };
        let qx = centered_x(question.chars().count());
        f.render_widget(
            Paragraph::new(Span::styled(question, theme::body())),
            Rect {
                x: qx,
                y: box_area.y,
                width: fit_w(qx, question.chars().count()),
                height: 1,
            },
        );
        let mut x = centered_x(chip_row.chars().count());
        self.empty_ask_rect = None;
        self.empty_new_rect = None;
        for (label, id) in chips {
            let text = format!(" {label} ");
            let r = Rect {
                x,
                y: box_area.y + 1,
                width: fit_w(x, text.chars().count()),
                height: 1,
            };
            if r.width > 0 {
                f.render_widget(
                    Paragraph::new(Span::styled(text.clone(), self.chip_style_at(r))),
                    r,
                );
                match id {
                    "ask" => self.empty_ask_rect = Some(r),
                    "new" => self.empty_new_rect = Some(r),
                    _ => {}
                }
            }
            x += text.chars().count() as u16 + 1;
        }
        let hx = centered_x(hint.chars().count());
        f.render_widget(
            Paragraph::new(Span::styled(hint, theme::subtle())),
            Rect {
                x: hx,
                y: box_area.y + 2,
                width: fit_w(hx, hint.chars().count()),
                height: 1,
            },
        );
    }

    fn draw_input(&mut self, f: &mut Frame, area: Rect) {
        let block = Block::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(theme::border_style())
            .style(Style::default().bg(Palette::surface()));
        let inner = block.inner(area);
        f.render_widget(block, area);
        self.input_rect = Some(inner);
        if inner.width == 0 || inner.height == 0 {
            return;
        }
        let text_w = (inner.width.saturating_sub(2)).max(1) as usize;
        let (wrapped, (cur_row, cur_col)) = wrap_with_cursor(&self.input, self.cursor, text_w);
        let model_rows = inner.height.saturating_sub(1) as usize;
        let vis_rows = model_rows.max(1);
        let start = if wrapped.len() > vis_rows {
            if cur_row >= vis_rows {
                (cur_row + 1 - vis_rows).min(wrapped.len() - vis_rows)
            } else {
                wrapped.len() - vis_rows
            }
        } else {
            0
        };
        let mut lines: Vec<Line<'static>> = Vec::new();
        for (vi, w) in wrapped.iter().skip(start).take(vis_rows).enumerate() {
            let prefix = if vi == 0 { "› " } else { "  " };
            lines.push(Line::from(vec![
                Span::styled(prefix, theme::accent_text()),
                Span::styled(w.clone(), theme::body()),
            ]));
        }
        let model_rows_u16 = u16::try_from(model_rows).unwrap_or(u16::MAX);
        f.render_widget(
            Paragraph::new(lines),
            Rect {
                height: model_rows_u16,
                ..inner
            },
        );
        // Inner bottom line: model · provider · effort, muted.
        if inner.height > 0 {
            let (prov, model) = {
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
                (prov, model)
            };
            let line = input_model_line(&self.config, &prov, &model, &self.config.effort);
            f.render_widget(
                Paragraph::new(Span::styled(
                    theme::truncate_silent(&line, (inner.width.saturating_sub(2)) as usize),
                    theme::muted(),
                )),
                Rect {
                    x: inner.x + 1,
                    y: inner.y + inner.height - 1,
                    width: inner.width.saturating_sub(2),
                    height: 1,
                },
            );
        }
        // Cursor cell (reversed surface) at the wrapped cursor position.
        if cur_row >= start && cur_row - start < vis_rows {
            let cx = inner
                .x
                .saturating_add(2)
                .saturating_add(cur_col.min(text_w.saturating_sub(1)) as u16);
            let cy = inner.y + (cur_row - start) as u16;
            if cx < inner.x + inner.width && cy < inner.y + model_rows_u16 {
                f.buffer_mut().set_style(
                    Rect {
                        x: cx,
                        y: cy,
                        width: 1,
                        height: 1,
                    },
                    Style::default()
                        .fg(Palette::fg())
                        .bg(Palette::surface_alt())
                        .add_modifier(Modifier::REVERSED),
                );
            }
        }
    }

    /// Bottom info line: left cwd (or brief status), right `ctx NN%` —
    /// replaced by the animated running bar while the main agent runs.
    fn draw_status(&mut self, f: &mut Frame, area: Rect, tick: u64) {
        if tick.saturating_sub(self.status_set_tick) > 80 {
            self.status.clear();
        }
        if area.width == 0 || area.height == 0 {
            return;
        }
        let (chat_running, last_usage) = {
            let c = self.active();
            (c.running, c.last_usage)
        };
        let left = if !self.status.is_empty() {
            self.status.clone()
        } else {
            self.cwd.display().to_string()
        };
        let model = {
            let c = self.active();
            if c.model.is_empty() {
                self.config.active_model.clone()
            } else {
                c.model.clone()
            }
        };
        let limit = ctx_limit_for(&self.config, &model);
        let right = if chat_running {
            // Animated shifting blocks + interrupt hint (wall-clock
            // phase, immune to mouse/event-loop cadence).
            let filled_at = theme::anim_frame(anim_tick()) % 5;
            let mut blocks = String::new();
            for i in 0..5 {
                blocks.push(if i == filled_at { '▱' } else { '▰' });
            }
            format!("{blocks}  esc interrupt")
        } else {
            String::new()
        };
        let ctx = ctx_label(last_usage, limit);
        let right_text = if chat_running { right } else { ctx };
        let right_len = theme::char_len(&right_text) as u16;
        let left_trunc = theme::truncate_silent(
            &left,
            (area.width.saturating_sub(right_len + 2)).max(1) as usize,
        );
        let pad = area
            .width
            .saturating_sub(theme::char_len(&left_trunc) as u16 + right_len);
        let right_style = if chat_running {
            theme::accent_text()
        } else {
            theme::subtle()
        };
        let line = Line::from(vec![
            Span::styled(left_trunc, theme::muted()),
            Span::raw(" ".repeat(pad as usize)),
            Span::styled(right_text, right_style),
        ]);
        f.render_widget(Paragraph::new(line), area);
    }

    fn draw_help(&mut self, f: &mut Frame) {
        let area = centered(f.area(), 74, 72);
        // Help is topmost: its Close chip replaces any footer chips
        // recorded by the chat layer drawn underneath.
        self.footer_rects.clear();
        f.render_widget(Clear, area);
        let block = theme::popup_block(" Help ");
        let inner = block.inner(area);
        f.render_widget(block, area);
        let text = "\
Enter              send message / run command
Shift+Enter/Ctrl+J  newline in the input (pasted newlines are kept)
/                  slash autocomplete (↑↓ · Tab/Enter · Esc)
Ctrl-P              command palette (search grouped commands)
Ctrl-N / Ctrl-B     new chat / toggle sidebar
Alt-P               pin active chat
Ctrl-W              close active chat
Alt+1..9            switch chat
right-click / ⋯     chat actions (Pin, Rename, Archive, Delete)
Ctrl-C              hard-interrupt running chat (idle: quit)
Alt+C / /compact    compact context now
Ctrl-G / Alt+G      agent graph
F1 (anywhere)      this help (also /help)

Graph: drag / HJKL / arrows pan · +/- zoom · f fit · 0 reset
       Tab cycles nodes · Enter/double-click opens node popup
       popup: 1/2/3 tabs · P pause · S stop · W wake · A archive · K kill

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
                &[("Close", FooterAction::Close)],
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

    fn draw_provider_modal(&mut self, f: &mut Frame, _tick: u64) {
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
                            " {} {:<12} {:<20} {}",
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
                self.render_modal_lines(f, inner, lines, _tick);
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
                // Sign in / Cancel chips lead, key hints trail muted.
                lines.push(Line::from(""));
                self.render_modal_lines(f, inner, lines, _tick);
            }
            ModalStage::Models => self.draw_model_picker(f, inner),
            ModalStage::Working => {
                let lines = vec![
                    Line::from(Span::styled(
                        format!("{} {}", spinner(anim_tick()), self.modal.msg),
                        theme::accent_text(),
                    )),
                    Line::from(""),
                ];
                self.render_modal_lines(f, inner, lines, _tick);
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
                    ("Choose preset", FooterAction::ChoosePreset),
                    ("Cancel", FooterAction::Cancel),
                ],
                "Choose a provider to continue — you'll paste your key next",
            ),
            ModalStage::Fields => (
                vec![
                    ("Discover", FooterAction::Discover),
                    ("Save with default", FooterAction::SaveDefault),
                    ("Sign in", FooterAction::SignIn),
                    ("Cancel", FooterAction::Cancel),
                ],
                "Enter discover · Tab next field",
            ),
            ModalStage::Models => (
                vec![
                    ("Select model", FooterAction::SelectModel),
                    ("Back", FooterAction::Back),
                ],
                "Enter activate · Esc back · wheel/↑↓ scroll",
            ),
            ModalStage::Working => (vec![("Back", FooterAction::Back)], "Esc back to fields"),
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

        // Fixed columns: MODEL / CTX / PRICE. PRICE carries both
        // directions (`in $X/M · out $Y/M`), so its width follows the
        // longest label actually on screen.
        let sections = self.model_sections();
        let price_w = self
            .modal
            .visible
            .iter()
            .filter_map(|&vi| self.modal.discovered.get(vi))
            .map(|m| theme::char_len(&price_label(m)))
            .max()
            .unwrap_or(5)
            .clamp(10, 30);
        let ctx_w = (left.width as usize / 8).clamp(5, 9);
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
        // Flat display rows (section headers + models) so the window
        // is computed in the same units it renders in: `list_offset`
        // (a flat-row offset) follows `effective_idx()` — hover or
        // keyboard/wheel selection — every frame, guaranteeing that
        // row is inside the window. Key/wheel/hover only move the
        // selection index; this draw-time follow does the rest.
        #[derive(Clone)]
        enum PickerRow {
            Header(String),
            Model(usize),
        }
        let mut flat: Vec<PickerRow> = Vec::new();
        for (label, members) in &sections {
            if members.is_empty() {
                continue;
            }
            flat.push(PickerRow::Header(label.clone()));
            flat.extend(members.iter().map(|vi| PickerRow::Model(*vi)));
        }
        let eff_vi = self.modal.visible.get(self.modal.effective_idx()).copied();
        let eff_flat = eff_vi
            .and_then(|vi| {
                flat.iter()
                    .position(|r| matches!(r, PickerRow::Model(v) if *v == vi))
            })
            .unwrap_or(0);
        self.modal.list_offset = scroll_offset_for(
            eff_flat,
            self.modal.list_offset,
            max_rows.max(1),
            flat.len(),
        );
        let offset = self.modal.list_offset;
        let mut drawn = 0usize;
        for row in flat.iter().skip(offset).take(max_rows.max(1)) {
            match row {
                PickerRow::Header(label) => {
                    lines.push(Line::from(Span::styled(
                        format!("-- {label}"),
                        theme::subtle(),
                    )));
                    drawn += 1;
                }
                PickerRow::Model(vi) => {
                    let pos = self.modal.visible.iter().position(|v| v == vi).unwrap_or(0);
                    let m = &self.modal.discovered[*vi];
                    let y = left.y + lines.len() as u16;
                    let row_rect = Rect {
                        x: left.x,
                        y,
                        width: left.width,
                        height: 1,
                    };
                    if y < left.y + left.height {
                        self.modal_model_rects.push((pos, row_rect));
                    }
                    let selected = pos == self.modal.discovered_idx;
                    let nm = format!(
                        "{}{}",
                        if selected { ">" } else { " " },
                        truncate_words(&m.name, name_w.saturating_sub(1))
                    );
                    let ctx = theme::shorten_context(m.context_length.unwrap_or(0));
                    let price = price_label(m);
                    let row_text = format!(
                        "{:<name_w$} {:>ctx_w$} {:>price_w$}",
                        nm,
                        ctx,
                        price,
                        name_w = name_w,
                        ctx_w = ctx_w,
                        price_w = price_w
                    );
                    // Hover wash only on the EFFECTIVE row (the one the
                    // detail pane shows): after wheel navigation the
                    // cursor still sits on some other row, and washing
                    // that row while the detail pane shows the wheel
                    // selection reads as a desync.
                    let style = if selected {
                        chip_style()
                    } else if pos == self.modal.effective_idx() && self.is_hovered(row_rect) {
                        chip_hover_style()
                    } else if m.deprecated {
                        theme::subtle()
                    } else {
                        theme::body()
                    };
                    lines.push(Line::from(Span::styled(row_text, style)));
                    drawn += 1;
                }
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
        if let Some(m) = self.modal.effective_model().cloned() {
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
                ("Price in", price_side_label(m.price_kind, m.prompt_price)),
                (
                    "Price out",
                    price_side_label(m.price_kind, m.completion_price),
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
            // Sign-in lives in the provider setup Fields stage only;
            // the model picker carries no sign-in chip or Ctrl-A hint.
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
                    ("Select model", FooterAction::SelectModel),
                    ("Back", FooterAction::Back),
                ],
                "Enter activate · Esc back · wheel/↑↓ scroll",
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
        let layout = ui_graph::layout_graph3_aligned(&entries);
        // Selection ids: agent ids verbatim, groups as `group:{gid}`.
        let selection_valid = self
            .graph_selected
            .as_deref()
            .map(|s| {
                layout.agents.iter().any(|a| a.id == s)
                    || layout
                        .groups
                        .iter()
                        .any(|g| format!("group:{}", g.gid) == s)
            })
            .unwrap_or(false);
        if !selection_valid {
            self.graph_selected = layout
                .agents
                .iter()
                .find(|a| a.id == root)
                .or_else(|| layout.agents.first())
                .map(|a| a.id.clone())
                .or_else(|| layout.groups.first().map(|g| format!("group:{}", g.gid)));
            self.popup_scroll = 0;
        }
        // First draw after entering/fitting: center the layout extent.
        // `screen_pos` maps `(p - offset) * zoom + origin`.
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
        let zoom_i = zoom as i32;

        // Screen rects per agent id and per group gid (graph coords ->
        // screen via screen_pos: screen = (graph - offset) * zoom +
        // origin, which is why dragging right decreases the offset).
        let mut screen_rects: std::collections::HashMap<String, (i32, i32, i32, i32)> =
            std::collections::HashMap::new();
        for a in &layout.agents {
            let (sx, sy) = ui_graph::screen_pos(a.x, a.y, offset, zoom, origin);
            let w = a.w.saturating_mul(zoom_i);
            let h = a.h.saturating_mul(zoom_i);
            screen_rects.insert(a.id.clone(), (sx as i32, sy as i32, w, h));
        }
        let mut group_screen: std::collections::HashMap<String, (i32, i32, i32, i32)> =
            std::collections::HashMap::new();
        for g in &layout.groups {
            let (sx, sy) = ui_graph::screen_pos(g.rect.x, g.rect.y, offset, zoom, origin);
            let w = g.rect.w.saturating_mul(zoom_i);
            let h = g.rect.h.saturating_mul(zoom_i);
            group_screen.insert(g.gid.clone(), (sx as i32, sy as i32, w, h));
        }

        // 1) Level bands under everything: dim line + `L{n}` at the left
        //    edge. Drawn first so edges (step 2) overwrite junction cells
        //    on the band row instead of being overwritten by the band.
        {
            let buf = f.buffer_mut();
            for band in &layout.bands {
                let (_, sy) = ui_graph::screen_pos(0, band.y, offset, zoom, origin);
                if sy < area.y as i16 || sy >= body_bottom as i16 {
                    continue;
                }
                for xx in area.x..area.x + area.width {
                    let cell = &mut buf[(xx, sy as u16)];
                    cell.set_char('─');
                    cell.set_style(Style::default().fg(Palette::border_dim()));
                }
                let label = format!("L{} ", band.level);
                write_text_clipped(
                    buf,
                    i32::from(area.x),
                    i32::from(sy),
                    &label,
                    theme::subtle(),
                    area,
                    body_bottom,
                );
            }
        }

        // 2) Edges (bands first, then edges, then groups, then agents):
        // orthogonal routes in the gutters between boxes. Group rects
        // are NEVER edge endpoints: the synthetic `(gid, lead)` edges
        // are skipped — the delegator -> lead route crosses the group
        // top border at the lead's centre column, where step 3
        // overdraws the `┬` junction on that border row.
        {
            let buf = f.buffer_mut();
            let group_gids: std::collections::HashSet<&str> =
                layout.groups.iter().map(|g| g.gid.as_str()).collect();
            let lead_group: std::collections::HashMap<&str, &ui_graph::GroupSlot> = layout
                .groups
                .iter()
                .filter(|g| !g.lead_id.is_empty())
                .map(|g| (g.lead_id.as_str(), g))
                .collect();
            for (from, to) in &layout.edges {
                if group_gids.contains(from.as_str()) {
                    continue;
                }
                let (Some(fa), Some(ta)) = (screen_rects.get(from), screen_rects.get(to)) else {
                    continue;
                };
                let (ax, a_top, a_bottom) = (fa.0 + fa.2 / 2, fa.1, fa.1 + fa.3 - 1);
                let (bx, b_top, b_bottom) = (ta.0 + ta.2 / 2, ta.1, ta.1 + ta.3 - 1);
                let (kind, group_top) = match lead_group.get(to.as_str()) {
                    Some(g) if g.member_ids.iter().any(|m| m == from) => {
                        (GraphEdgeKind::PeerToLead, b_top)
                    }
                    Some(g) => (
                        GraphEdgeKind::DelegatorToLead,
                        group_screen.get(&g.gid).map(|r| r.1).unwrap_or(b_top),
                    ),
                    None => {
                        if (ta.1 + ta.3) / 2 >= (fa.1 + fa.3) / 2 {
                            (GraphEdgeKind::PlainDown, b_top)
                        } else {
                            (GraphEdgeKind::PlainUp, b_top)
                        }
                    }
                };
                let (points, c1, c2) =
                    graph_edge_points(kind, ax, a_top, a_bottom, bx, b_top, b_bottom, group_top);
                for seg in points.windows(2) {
                    let (x1, y1) = seg[0];
                    let (x2, y2) = seg[1];
                    if x1 == x2 {
                        let lo = y1.min(y2).max(i32::from(area.y));
                        let hi = y1.max(y2).min(i32::from(body_bottom) - 1);
                        for yy in lo..=hi {
                            edge_cell(buf, x1 as i16, yy as i16, '│', area, body_bottom);
                        }
                    } else if y1 == y2 {
                        let lo = x1.min(x2).max(i32::from(area.x));
                        let hi = x1.max(x2).min(i32::from(area.x + area.width) - 1);
                        for xx in lo..=hi {
                            edge_cell(buf, xx as i16, y1 as i16, '─', area, body_bottom);
                        }
                    }
                }
                if points.len() == 4 && ax != bx {
                    edge_cell(
                        buf,
                        points[1].0 as i16,
                        points[1].1 as i16,
                        c1,
                        area,
                        body_bottom,
                    );
                    edge_cell(
                        buf,
                        points[2].0 as i16,
                        points[2].1 as i16,
                        c2,
                        area,
                        body_bottom,
                    );
                }
            }
        }

        // 3) Group rects: border colored by state (Running warn,
        //    Completed success, Stopped error, Killed/Archived subtle
        //    grey), `G{num} · {workers}` title on the top border.
        for g in &layout.groups {
            let Some(&(sx, sy, w, h)) = group_screen.get(&g.gid) else {
                continue;
            };
            let sel_id = format!("group:{}", g.gid);
            let selected = self.graph_selected.as_deref() == Some(sel_id.as_str());
            let border_color = match g.state {
                JobGroupState::Running => Palette::warn(),
                JobGroupState::Completed => Palette::success(),
                JobGroupState::Stopped => Palette::error(),
                JobGroupState::Killed | JobGroupState::Archived => Palette::fg_subtle(),
            };
            let border = if selected {
                theme::focused_border()
            } else {
                Style::default().fg(border_color)
            };
            {
                let buf = f.buffer_mut();
                draw_box_clipped(
                    buf,
                    Rect2 { x: sx, y: sy, w, h },
                    border,
                    None,
                    true,
                    area,
                    body_bottom,
                );
                if w > 4 && h >= 1 {
                    let title = format!(" G{} · {} ", g.num, g.member_ids.len());
                    let title = truncate_words(&title, (w - 2).max(1) as usize);
                    write_text_clipped(
                        buf,
                        sx + 1,
                        sy,
                        &title,
                        Style::default().fg(Palette::fg()),
                        area,
                        body_bottom,
                    );
                }
                // Delegator -> lead edges cross the top border at the
                // lead's center column: junction glyph on the border.
                if let Some(&(lsx, _lsy, lw, _lh)) = screen_rects.get(&g.lead_id) {
                    edge_cell(
                        buf,
                        (lsx + lw / 2) as i16,
                        sy as i16,
                        '┬',
                        area,
                        body_bottom,
                    );
                }
            }
            push_clipped_rect(
                &mut self.node_rects,
                sx,
                sy,
                w,
                h,
                &sel_id,
                area,
                body_bottom,
            );
        }
        // 4) Agent mini-boxes last, colored by agent status; spinner
        //    glyph only while the stage is "in progress", else the
        //    static stage dot.
        let at = anim_tick();
        for a in &layout.agents {
            let Some(&(sx, sy, w, h)) = screen_rects.get(&a.id) else {
                continue;
            };
            let selected = self.graph_selected.as_deref() == Some(a.id.as_str());
            let agent_status = a.status.unwrap_or(AgentStatus::Archived);
            let color = graph_status_color(agent_status);
            let border = if selected {
                theme::focused_border()
            } else {
                Style::default().fg(color)
            };
            let (glyph, _dot_style) = status_stage_dot(agent_status, at);
            let label = format!("{glyph} {}", a.label);
            {
                let buf = f.buffer_mut();
                draw_box_clipped(
                    buf,
                    Rect2 { x: sx, y: sy, w, h },
                    border,
                    Some(if selected {
                        Palette::accent_soft()
                    } else {
                        Palette::bg()
                    }),
                    false,
                    area,
                    body_bottom,
                );
                if w > 2 && h >= 2 {
                    let text = truncate_words(&label, (w - 2).max(1) as usize);
                    let mut style = Style::default().fg(color);
                    if selected {
                        style = style.add_modifier(Modifier::BOLD);
                    }
                    write_text_clipped(buf, sx + 1, sy + h / 2, &text, style, area, body_bottom);
                }
            }
            push_clipped_rect(&mut self.node_rects, sx, sy, w, h, &a.id, area, body_bottom);
        }
        if layout.agents.is_empty() {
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

        // Legend only — no footer chips in the graph gutter. A fresh
        // action status (e.g. "already terminal" from a graph action)
        // takes the footer row while it is live — graph actions report
        // through `set_status`, which the chat view alone used to show,
        // making Kill/Pause/etc. failures invisible here.
        if !self.popup_open {
            let footer = Rect {
                x: area.x,
                y: body_bottom,
                width: area.width,
                height: 1,
            };
            let (text, style) = if self.status.trim().is_empty() {
                (
                    "drag / HJKL pan · +/- zoom · f fit · 0 reset · Tab select · Enter/double-click node · G/Esc back".to_string(),
                    theme::subtle(),
                )
            } else {
                (
                    truncate_words(&self.status, area.width as usize),
                    theme::accent_text(),
                )
            };
            f.render_widget(Paragraph::new(Span::styled(text, style)), footer);
        }
        if self.popup_open {
            self.draw_node_popup(f, &reg, tick);
        }
    }

    /// Board thread section for the popup Log tab (top): messages
    /// involving this agent, or — for a group/orchestrator popup — the
    /// full thread of its group members. Labels are display names only.
    fn popup_board_lines(&self, reg: &Registry, id: &str, width: usize) -> Vec<Line<'static>> {
        let Ok(board) = self.board.try_lock() else {
            return Vec::new();
        };
        let group_members: Option<Vec<String>> =
            id.strip_prefix("group:")
                .map(|gid| match reg.groups.get(gid) {
                    Some(g) => {
                        let mut v = Vec::new();
                        if let Some(m) = &g.monitor {
                            v.push(m.clone());
                        }
                        v.extend(g.peers.iter().cloned());
                        v
                    }
                    None => Vec::new(),
                });
        let gid_of = id.strip_prefix("group:").map(str::to_string);
        let filtered: Vec<&crate::agent::BoardMessage> = board
            .messages
            .iter()
            .filter(|m| match &group_members {
                Some(members) => {
                    gid_of.as_deref() == m.group.as_deref()
                        || members.iter().any(|x| x == &m.from || x == &m.to)
                }
                None => m.from == id || m.to == id,
            })
            .collect();
        if filtered.is_empty() {
            return Vec::new();
        }
        let mut lines = vec![Line::from(Span::styled("Board", theme::accent_text()))];
        let tail_start = filtered.len().saturating_sub(20);
        for m in &filtered[tail_start..] {
            let from_here = m.from == id
                || group_members
                    .as_ref()
                    .map(|mem| mem.contains(&m.from))
                    .unwrap_or(false);
            let to_here = m.to == id
                || group_members
                    .as_ref()
                    .map(|mem| mem.contains(&m.to))
                    .unwrap_or(false);
            let arrow = if from_here && !to_here {
                "\u{2192}"
            } else if to_here && !from_here {
                "\u{2190}"
            } else {
                "\u{25b8}"
            };
            let incoming = to_here && !from_here;
            let first = m
                .body
                .lines()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("")
                .trim();
            let root_id = self.active().agent_id.clone();
            let text = format!(
                "{arrow} {} \u{25b8} {}: {first}",
                ui_graph::display_label_scoped(reg, &root_id, &m.from),
                ui_graph::display_label_scoped(reg, &root_id, &m.to),
            );
            let text = truncate_words(&text, width.max(8));
            if incoming {
                // Incoming to this agent/group: chat user-row treatment
                // (accent_soft wash, full width).
                let style = Style::default()
                    .fg(Palette::fg())
                    .bg(Palette::accent_soft());
                let mut padded = text;
                let n = theme::char_len(&padded);
                if n < width {
                    padded.push_str(&" ".repeat(width - n));
                }
                lines.push(Line::from(Span::styled(padded, style)));
            } else {
                lines.push(Line::from(Span::styled(text, theme::muted())));
            }
        }
        lines.push(Line::from(""));
        lines
    }

    fn draw_node_popup(&mut self, f: &mut Frame, reg: &Registry, tick: u64) {
        let area = centered(f.area(), 72, 70);
        self.popup_rect = Some(area);
        // Popup is topmost this frame: its footer chips replace the graph's.
        self.footer_rects.clear();
        f.render_widget(Clear, area);
        let title = {
            let sel = self.graph_selected.as_deref().unwrap_or("none");
            let root_id = self.active().agent_id.clone();
            let full = if sel.starts_with("group:") {
                popup_short_label(reg, &root_id, sel)
            } else {
                ui_graph::display_full_scoped(reg, &root_id, sel)
            };
            let label = popup_short_label(reg, &root_id, sel);
            let raw_title = if full.is_empty() {
                format!(" Agent — {label} ")
            } else if label.is_empty() || full == label {
                format!(" Agent — {} ", truncate_words(&full, 36))
            } else {
                format!(" Agent — {} ({label}) ", truncate_words(&full, 30))
            };
            raw_title
        };
        let block = theme::popup_block(&title);
        let inner = block.inner(area);
        f.render_widget(block, area);
        if inner.height < 4 {
            return;
        }
        let tabs = [
            (PopupTab::Log, "1 Log"),
            (PopupTab::Notebook, "2 Notebook"),
            (PopupTab::Actions, "3 Actions"),
        ];
        let mut x = inner.x;
        let mut tab_spans = Vec::new();
        self.popup_tab_rects.clear();
        for (tab, label) in tabs {
            let w = theme::char_len(label) as u16 + 2;
            let r = Rect {
                x,
                y: inner.y,
                width: w,
                height: 1,
            };
            self.popup_tab_rects.push((r, tab));
            tab_spans.push(Span::styled(
                format!(" {label} "),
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
                // Same renderer as the main chat (`render_messages`):
                // popup rows support the same double-click expansion,
                // driven by `popup_expanded` state keyed by row index.
                self.popup_content = Some(content);
                if self.popup_agent.as_deref() != Some(id.as_str()) {
                    self.popup_agent = Some(id.clone());
                    self.popup_expanded.clear();
                    self.last_popup_click = None;
                }
                let width = content.width as usize;
                let mut lines: Vec<Line<'static>> = self.popup_board_lines(reg, &id, width);
                self.popup_first_msg_line = lines.len();
                if id.starts_with("group:") {
                    self.popup_ranges.clear();
                    self.popup_msgs.clear();
                    let text = self.live_buffers.get(&id).cloned().unwrap_or_default();
                    if text.trim().is_empty() {
                        if lines.is_empty() {
                            lines.push(Line::from(Span::styled(
                                "No live stream for this group yet.",
                                theme::subtle(),
                            )));
                        }
                    } else {
                        lines.extend(popup_display_lines(&text, width));
                    }
                } else {
                    let cells = Notebook::load_existing(&id, &notebook_root())
                        .map(|n| n.cells)
                        .unwrap_or_default();
                    let mut rows = synth_rows_from_cells(&cells);
                    if let Some(buf) = self.live_buffers.get(&id) {
                        if !buf.trim().is_empty() {
                            rows.push(DisplayMsg::new("assistant", buf.clone()));
                        }
                    }
                    self.popup_msgs = rows.clone();
                    let rendered = render_messages(
                        &rows,
                        width,
                        anim_tick(),
                        &self.popup_expanded,
                        Some(reg),
                        false,
                    );
                    self.popup_ranges = rendered.ranges;
                    if rows.is_empty() && lines.is_empty() {
                        lines.push(Line::from(Span::styled(
                            "No notebook cells or live stream yet for this agent.",
                            theme::subtle(),
                        )));
                    } else {
                        lines.extend(rendered.lines);
                    }
                }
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
                    let text = scrub_raw_group_ids(
                        &Notebook::load_existing(&id, &notebook_root())
                            .map(|n| n.last_cells_text(20))
                            .unwrap_or_else(|| "No notebook yet for this agent.".to_string()),
                    );
                    self.node_cache = Some((id.clone(), tick, text));
                }
                let cached = self
                    .node_cache
                    .as_ref()
                    .map(|c| c.2.clone())
                    .unwrap_or_default();
                // Dedup against the Log tab: identical content collapses
                // to one muted pointer instead of repeating every cell.
                let log_text = Notebook::load_existing(&id, &notebook_root())
                    .map(|n| {
                        synth_rows_from_cells(&n.cells)
                            .iter()
                            .map(|r| r.text.clone())
                            .collect::<Vec<_>>()
                            .join("\n")
                    })
                    .unwrap_or_default();
                let lines: Vec<Line<'static>> =
                    if !cached.trim().is_empty() && cached.trim() == log_text.trim() {
                        vec![Line::from(Span::styled(
                            "— same as Log tab —",
                            theme::muted(),
                        ))]
                    } else {
                        popup_display_lines(&cached, content.width as usize)
                    };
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
                            format!(
                                "{} · {}",
                                ui_graph::group_ordinal_label_scoped(reg, &g.parent_agent, &g.id),
                                g.state.label()
                            ),
                            theme::accent_text(),
                        )));
                        lines.push(Line::from(Span::styled(
                            format!("parent {}", ui_graph::display_label(reg, &g.parent_agent)),
                            theme::muted(),
                        )));
                        lines.push(Line::from(Span::styled(
                            format!(
                                "monitor {}",
                                g.monitor
                                    .as_deref()
                                    .map(|m| ui_graph::display_label(reg, m))
                                    .unwrap_or_else(|| "-".to_string())
                            ),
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
                        format!("{} · {}", ui_graph::display_label(reg, &a.id), a.title),
                        theme::accent_text(),
                    )));
                    lines.push(Line::from(Span::styled(
                        format!(
                            "{} · L{} · parent {}",
                            a.status.label(),
                            a.level,
                            a.parent
                                .as_deref()
                                .map(|p| ui_graph::display_label(reg, p))
                                .unwrap_or_else(|| "-".to_string())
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
                        (GraphAction::GroupRun, "▶ Resume R"),
                        (GraphAction::GroupStop, "■ Stop S"),
                        (GraphAction::GroupArchive, "▤ Archive A"),
                        (GraphAction::Kill, "✕ Kill K"),
                    ]
                } else {
                    vec![
                        (GraphAction::Pause, "❚❚ Pause P"),
                        (GraphAction::Stop, "■ Stop S"),
                        (GraphAction::Wake, "▶ Wake W"),
                        (GraphAction::Archive, "▤ Archive A"),
                        (GraphAction::Kill, "✕ Kill K"),
                    ]
                };
                let btn_y = content.y + content.height.saturating_sub(1);
                let mut x = content.x;
                let mut spans = Vec::new();
                for (action, label) in actions {
                    let w = theme::char_len(label) as u16 + 2;
                    let r = Rect {
                        x,
                        y: btn_y,
                        width: w,
                        height: 1,
                    };
                    if x + w <= content.x + content.width {
                        self.button_rects.push((r, action));
                    }
                    spans.push(Span::styled(format!(" {label} "), self.chip_style_at(r)));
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
        // Mouse-first footer: Close chip leads (the Actions tab keeps its
        // own Pause/Stop/Wake/Archive buttons above), hints trail muted.
        // A live action status replaces the hint so popup actions
        // (Pause/Stop/Wake/Archive/Kill) report their result in-view.
        let popup_hint = if self.status.trim().is_empty() {
            "1/2/3 tabs · P/S/W/A/K actions · Esc close".to_string()
        } else {
            truncate_words(
                &self.status,
                (footer.width as usize).saturating_sub(8).max(8),
            )
        };
        self.draw_footer_line(f, footer, &[("Close", FooterAction::Close)], &popup_hint);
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
            let desc = if cmd.description.trim().is_empty() {
                format!("Run /{}", cmd.name)
            } else {
                cmd.description.clone()
            };
            if selected {
                let plain = format!(
                    ">{left:<name_col$} {:<desc_w$}",
                    truncate_words(&desc, desc_w)
                );
                let name_end = 1 + name_col;
                lines.push(gradient_line_with(&plain, total_w, move |col| {
                    if col < name_end {
                        Palette::accent()
                    } else {
                        Palette::fg_muted()
                    }
                }));
            } else {
                let mut spans = vec![
                    Span::styled(" ", theme::accent_text()),
                    Span::styled(format!("{left:<name_col$}"), theme::accent_text()),
                    Span::raw(" "),
                ];
                spans.push(Span::styled(
                    format!("{:<desc_w$}", truncate_words(&desc, desc_w)),
                    theme::muted(),
                ));
                lines.push(Line::from(spans));
            }
        }
        lines.push(Line::from(""));
        let fy = inner.y + lines.len() as u16;
        if fy < inner.y + inner.height {
            let line = self.footer_line(
                inner.x,
                fy,
                inner.x.saturating_add(inner.width),
                &[
                    ("Insert", FooterAction::Insert),
                    ("Dismiss", FooterAction::Dismiss),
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
        // Content-sized: 4 labels + gap + hint row + 2 border rows.
        let h = 8u16.min(f.area().height.saturating_sub(2).max(5));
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
        // Scrollable window: on short terminals only part of the item
        // list fits; `scroll` follows the selection every frame.
        let (selected, labels, scroll, window, cur_scroll) = {
            let pin_label = if self
                .chats
                .iter()
                .find(|c| c.id == menu.chat_id)
                .map(|c| c.pinned)
                .unwrap_or(false)
            {
                "Unpin"
            } else {
                "Pin"
            };
            let labels = [pin_label, "Rename", "Archive", "Delete"];
            let hint_rows = if inner.height >= 6 { 2usize } else { 0 };
            let window = ((inner.height as usize).saturating_sub(hint_rows)).clamp(1, labels.len());
            let scroll = scroll_offset_for(menu.selected, menu.scroll, window, labels.len());
            (menu.selected, labels, scroll, window, menu.scroll)
        };
        if scroll != cur_scroll {
            if let Some(m) = self.chat_menu.as_mut() {
                m.scroll = scroll;
            }
        }
        let mut lines = Vec::new();
        let end = (scroll + window).min(labels.len());
        for (vi, i) in (scroll..end).enumerate() {
            let label = labels[i];
            let r = Rect {
                x: inner.x,
                y: inner.y + vi as u16,
                width: inner.width,
                height: 1,
            };
            self.menu_rects.push((r, i));
            let text = format!("{}{}", if i == selected { "› " } else { "  " }, label);
            if i == selected {
                lines.push(gradient_line_with(&text, inner.width as usize, |_| {
                    if i == 3 {
                        Palette::error_fg()
                    } else {
                        Palette::fg()
                    }
                }));
            } else if i == 3 {
                lines.push(Line::from(Span::styled(text, theme::error_text())));
            } else {
                lines.push(Line::from(Span::styled(text, theme::body())));
            }
        }
        if inner.height >= 6 {
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(hint, theme::muted())));
        }
        f.render_widget(Paragraph::new(lines), inner);
    }

    /// "Message Actions" popup for a user message (double-click target):
    /// decorative search line, then Jump/Revert/Copy/Fork.
    fn draw_msg_menu(&mut self, f: &mut Frame) {
        self.msg_menu_rects.clear();
        let Some(menu) = self.msg_menu.as_ref() else {
            return;
        };
        self.footer_rects.clear();
        let full = f.area();
        let w = 34u16.min(full.width.saturating_sub(4).max(20));
        // search + blank + 4 items + blank + hint + 2 borders = 10
        let h = 10u16.min(full.height.saturating_sub(2).max(5));
        let area = centered_box(full, w, h);
        f.render_widget(Clear, area);
        let block = theme::popup_block(" Message Actions ");
        let inner = block.inner(area);
        f.render_widget(block, area);
        if inner.height < 5 || inner.width == 0 {
            return;
        }
        let mut lines: Vec<Line<'static>> = Vec::new();
        lines.push(Line::from(vec![
            Span::styled("> ", theme::accent_text()),
            Span::styled("Search actions…", theme::subtle()),
        ]));
        lines.push(Line::from(""));
        let labels = ["Jump to view", "Revert", "Copy", "Fork"];
        for (i, label) in labels.iter().enumerate() {
            if lines.len() as u16 >= inner.height {
                break;
            }
            let r = Rect {
                x: inner.x,
                y: inner.y + lines.len() as u16,
                width: inner.width,
                height: 1,
            };
            self.msg_menu_rects.push((r, i));
            let text = format!("{}{}", if i == menu.selected { "› " } else { "  " }, label);
            if i == menu.selected {
                lines.push(gradient_line_with(&text, inner.width as usize, |_| {
                    Palette::fg()
                }));
            } else {
                lines.push(Line::from(Span::styled(text, theme::body())));
            }
        }
        lines.push(Line::from(""));
        if lines.len() < inner.height as usize {
            lines.push(Line::from(Span::styled(
                "↑↓ select · Enter · Esc close",
                theme::muted(),
            )));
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
                    let name = truncate_words(&format!("/{}", cmd.name), 23);
                    let desc = if cmd.description.trim().is_empty() {
                        format!("Run /{}", cmd.name)
                    } else {
                        cmd.description.clone()
                    };
                    let right_w = inner.width.saturating_sub(26) as usize;
                    if selected {
                        // Full-width accent_soft -> bg gradient selection.
                        let plain =
                            format!(">{name:<23} {:<right_w$}", truncate_words(&desc, right_w));
                        lines.push(gradient_line_with(&plain, inner.width as usize, |col| {
                            if col < 24 {
                                Palette::fg()
                            } else {
                                Palette::fg_muted()
                            }
                        }));
                    } else {
                        lines.push(Line::from(vec![
                            Span::styled(" ", theme::subtle()),
                            Span::styled(format!("{name:<23}"), theme::body()),
                            Span::styled(" ", theme::muted()),
                            Span::styled(
                                format!("{:<right_w$}", truncate_words(&desc, right_w)),
                                theme::muted(),
                            ),
                        ]));
                    }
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
                &[("Run", FooterAction::Run), ("Close", FooterAction::Close)],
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
            let text = format!(
                "{}{}",
                if i == state.selected { "› " } else { "  " },
                truncate_words(opt, inner.width.saturating_sub(2) as usize)
            );
            if i == state.selected {
                lines.push(gradient_line_with(&text, inner.width as usize, |_| {
                    Palette::fg()
                }));
            } else {
                lines.push(Line::from(Span::styled(text, theme::body())));
            }
        }
        if inner.height > 1 {
            let fy = inner.y + lines.len() as u16;
            if fy < inner.y + inner.height {
                let line = self.footer_line(
                    inner.x,
                    fy,
                    inner.x.saturating_add(inner.width),
                    &[
                        ("Apply", FooterAction::ApplyPicker),
                        ("Dismiss", FooterAction::Dismiss),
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

/// Wall-clock animation tick (100 ms units). Spinner phase comes from
/// here — never from the event-loop counter or mouse events — so mouse
/// movement can neither reset nor stall an animation.
fn anim_tick() -> u64 {
    now_ms_local() / 100
}

/// Rotating glyph for actually-running agents/tools only. Callers gate
/// on [`is_spinning_status`] (or a live tool marker) and pass
/// [`anim_tick`].
fn spin_glyph(tick: u64) -> &'static str {
    theme::spin_glyph(tick)
}

/// The ONLY status that spins in the TUI. `stage_of` maps
/// SleepingMonitor to `"in progress"` for labels, but a sleeping
/// monitor is inactive here — it must never animate.
fn is_spinning_status(st: AgentStatus) -> bool {
    matches!(st, AgentStatus::Running)
}

/// Pure sidebar-gutter logic: running (this chat's root Running or the
/// chat turn live) spins; else unread shows a green dot; else blank.
/// `tick` is the wall-clock [`anim_tick`].
fn chat_gutter(running_root: bool, unread: bool, tick: u64) -> (&'static str, Style) {
    if running_root {
        (spin_glyph(tick), Style::default().fg(Palette::warn()))
    } else if unread {
        ("●", Style::default().fg(Palette::success()))
    } else {
        (" ", Style::default())
    }
}

/// Status dot: spinner ONLY for Running; Completed success dot,
/// Stopped error dot, Killed subtle dot, Paused/Sleeping/Archived a
/// static `◌` in subtle (never rotating).
fn status_stage_dot(status: AgentStatus, tick: u64) -> (&'static str, Style) {
    match status {
        AgentStatus::Running => (spin_glyph(tick), Style::default().fg(Palette::warn())),
        AgentStatus::Completed => ("●", Style::default().fg(Palette::success())),
        AgentStatus::Stopped => ("●", Style::default().fg(Palette::error())),
        AgentStatus::Killed => ("●", Style::default().fg(Palette::fg_subtle())),
        AgentStatus::Paused | AgentStatus::SleepingMonitor | AgentStatus::Archived => {
            ("◌", Style::default().fg(Palette::fg_subtle()))
        }
    }
}

/// Parsed delta-stream marker (runner -> TUI channel contract):
/// `\u{1}REASON:<chunk>`, `\u{1}TOOL:<name>:<summary>`,
/// `\u{2}TOOL:<name>:<done|error>`. Anything else is plain text.
#[derive(Debug, Clone, PartialEq)]
enum DeltaMarker {
    Reasoning(String),
    ToolStart { name: String, summary: String },
    ToolDone { name: String, status: String },
    Text,
}

#[allow(dead_code)]
fn parse_delta_marker(text: &str) -> DeltaMarker {
    if let Some(rest) = text.strip_prefix("\u{1}REASON:") {
        return DeltaMarker::Reasoning(rest.to_string());
    }
    if let Some(rest) = text.strip_prefix("\u{1}TOOL:") {
        let mut parts = rest.splitn(2, ':');
        let name = parts.next().unwrap_or("").to_string();
        let summary = parts.next().unwrap_or("").to_string();
        return DeltaMarker::ToolStart { name, summary };
    }
    if let Some(rest) = text.strip_prefix("\u{2}TOOL:") {
        let mut parts = rest.splitn(2, ':');
        let name = parts.next().unwrap_or("").to_string();
        let status = parts.next().unwrap_or("").to_string();
        return DeltaMarker::ToolDone { name, status };
    }
    DeltaMarker::Text
}

/// One ordered piece of a delta chunk after marker stripping.
#[derive(Debug, Clone, PartialEq)]
enum DeltaSeg {
    Text(String),
    Reasoning(String),
    ToolStart { name: String, summary: String },
    ToolDone { name: String, status: String },
}

/// Split a delta chunk into ordered segments, stripping every marker
/// (`\u{1}REASON:`, `\u{1}TOOL:name:summary`, `\u{2}TOOL:name:status`)
/// wherever it appears, so plain streaming text never leaks a marker
/// and reasoning/tool text never lands in the transcript. A segment
/// runs until the next marker start, preserving received order.
fn delta_segments(text: &str) -> Vec<DeltaSeg> {
    const MARKERS: [&str; 3] = ["\u{1}REASON:", "\u{1}TOOL:", "\u{2}TOOL:"];
    let mut out: Vec<DeltaSeg> = Vec::new();
    let mut rest = text;
    loop {
        let mut best: Option<(usize, &str)> = None;
        for marker in MARKERS {
            if let Some(i) = rest.find(marker) {
                if best.map(|(b, _)| i < b).unwrap_or(true) {
                    best = Some((i, marker));
                }
            }
        }
        let Some((idx, marker)) = best else {
            if !rest.is_empty() {
                out.push(DeltaSeg::Text(rest.to_string()));
            }
            break;
        };
        if idx > 0 {
            out.push(DeltaSeg::Text(rest[..idx].to_string()));
        }
        let after = &rest[idx + marker.len()..];
        let end = after.find(&['\u{1}', '\u{2}'][..]).unwrap_or(after.len());
        let seg = &after[..end];
        if marker == "\u{1}REASON:" {
            if !seg.is_empty() {
                out.push(DeltaSeg::Reasoning(seg.to_string()));
            }
        } else {
            let mut parts = seg.splitn(2, ':');
            let name = parts.next().unwrap_or("").to_string();
            let tail = parts.next().unwrap_or("").to_string();
            if marker == "\u{1}TOOL:" {
                out.push(DeltaSeg::ToolStart {
                    name,
                    summary: tail,
                });
            } else {
                out.push(DeltaSeg::ToolDone { name, status: tail });
            }
        }
        if end >= after.len() {
            break;
        }
        rest = &after[end..];
    }
    out
}

/// Message wheel: `scroll` is the offset-from-bottom. Wheel down moves
/// toward the latest (decreases it); wheel up toward older (increases).
/// Clamped at 0 (already at the latest) and saturating at the top.
fn scroll_after_wheel(current: u16, down: bool) -> u16 {
    if down {
        current.saturating_sub(2)
    } else {
        current.saturating_add(2)
    }
}

/// First visible transcript line for an offset-from-bottom `scroll`:
/// 0 pins to the latest (`max_scroll`); larger offsets show older lines.
fn message_top_line(total: u16, visible: u16, scroll: u16) -> u16 {
    let max_scroll = total.saturating_sub(visible);
    if scroll == 0 {
        max_scroll
    } else {
        max_scroll.saturating_sub(scroll)
    }
}

/// Sidebar wheel: down reveals later chats (offset increases), up earlier.
fn sidebar_scroll_after_wheel(current: usize, down: bool) -> usize {
    if down {
        current.saturating_add(2)
    } else {
        current.saturating_sub(2)
    }
}

/// Graph wheel: `screen_pos` maps `screen = (graph - offset) * zoom +
/// origin`, and dragging down (dy > 0) does `offset.y -= dy` so content
/// follows the mouse. Wheel down must equal drag down: offset.y -= 2.
fn graph_offset_after_wheel(offset: (i32, i32), down: bool) -> (i32, i32) {
    if down {
        (offset.0, offset.1.saturating_sub(2))
    } else {
        (offset.0, offset.1.saturating_add(2))
    }
}

/// Stable hash of the expanded-row set, for the message cache key.
fn expanded_hash(msgs: &[DisplayMsg]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for (i, m) in msgs.iter().enumerate() {
        if m.expanded {
            h ^= (i as u64)
                .wrapping_add(1)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15);
            h = h.rotate_left(7);
        }
    }
    h
}

/// The `↓ latest` chip shows exactly when scrolled away from the bottom.
fn show_latest_chip(scroll: u16) -> bool {
    scroll > 0
}

/// Clamp a sidebar row offset so the window never starts past the end.
fn sidebar_scroll_clamp(scroll: usize, total_rows: usize, capacity: usize) -> usize {
    let max = total_rows.saturating_sub(capacity.max(1));
    scroll.min(max)
}

/// Horizontal marquee window for an overlong hovered sidebar title:
/// `offset` cycles one cell every 3 ticks across the hidden tail.
fn marquee_slice(s: &str, width: usize, tick: u64) -> String {
    let total = theme::char_len(s);
    if width == 0 || total <= width {
        return theme::truncate_silent(s, width);
    }
    let span = total - width + 1;
    let offset = ((tick / 3) as usize) % span;
    s.chars().skip(offset).take(width).collect()
}

/// Hovered button chip: bright primary fg on the accent wash.
fn chip_hover_style() -> Style {
    Style::default()
        .fg(Palette::fg())
        .bg(Palette::accent_soft())
        .add_modifier(Modifier::BOLD)
}

/// One full-width line whose cells carry the `accent_soft -> bg` selection
/// gradient; `fg` picks the text color per column.
fn gradient_line_with(
    text: &str,
    width: usize,
    fg: impl Fn(usize) -> ratatui::style::Color,
) -> Line<'static> {
    let mut spans: Vec<Span<'static>> = Vec::with_capacity(width);
    let mut chars = text.chars();
    for col in 0..width {
        let ch = chars.next().unwrap_or(' ');
        let style = theme::gradient_span(col, width).fg(fg(col));
        spans.push(Span::styled(ch.to_string(), style));
    }
    Line::from(spans)
}

fn is_tool_row(m: &DisplayMsg) -> bool {
    m.role == "tool" || !m.tool_name.is_empty()
}

/// Target agent id from a synthesised `board-><id>: …` tool summary.
fn board_target(cmd: &str) -> Option<String> {
    let rest = cmd.strip_prefix("board->")?;
    let target = rest.split(':').next()?.trim();
    if target.is_empty() {
        None
    } else {
        Some(target.to_string())
    }
}

/// Shared chat-format rendering for the main transcript AND the graph
/// node popup Log tab — one renderer, identical rows.
struct MessageRender {
    lines: Vec<Line<'static>>,
    /// (line index of action strip, index into msgs) for assistant rows.
    assistant_actions: Vec<(usize, usize)>,
    /// Line-start -> message index, for double-click hit testing.
    ranges: Vec<MsgRange>,
    /// Tool-row line indices with a spinner prefix at build time; the
    /// chat draw patches their glyph per frame instead of rebuilding.
    spin_lines: Vec<usize>,
}

/// Render `msgs` at `width`. `tick` is the wall-clock anim tick
/// (spinner phase for running delegate/board tool rows). `expanded`
/// holds externally-toggled rows (popup state); rows also honor their
/// own `expanded` flag (chat state). `reg`/`delegate_running` enable
/// live spinning + board-target display names in the chat view.
fn render_messages(
    msgs: &[DisplayMsg],
    width: usize,
    tick: u64,
    expanded: &HashSet<usize>,
    reg: Option<&Registry>,
    delegate_running: bool,
) -> MessageRender {
    let pad = |text: &str, style: Style| -> Line<'static> {
        let mut t = text.to_string();
        let n = theme::char_len(&t);
        if n < width {
            t.push_str(&" ".repeat(width - n));
        }
        Line::from(Span::styled(t, style))
    };
    let user_style = Style::default()
        .fg(Palette::fg())
        .bg(Palette::accent_soft());
    let error_style = Style::default()
        .fg(Palette::error_fg())
        .bg(Palette::error_soft());
    let error_eye = error_style.add_modifier(Modifier::BOLD);
    let thought_style = Style::default()
        .fg(Palette::fg_muted())
        .bg(Palette::surface());
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut assistant_actions: Vec<(usize, usize)> = Vec::new();
    let mut ranges: Vec<MsgRange> = Vec::new();
    let mut spin_lines: Vec<usize> = Vec::new();
    let mut prev_ts_ms: u64 = 0;
    let mut last_user_ts_ms: u64 = 0;
    for (mi, m) in msgs.iter().enumerate() {
        ranges.push(MsgRange {
            start: lines.len(),
            msg_idx: mi,
        });
        let is_expanded = m.expanded || expanded.contains(&mi);
        let is_error =
            m.role == "error" || (m.role == "system" && m.text.trim_start().starts_with("error:"));
        if is_error {
            lines.push(pad(" ERROR", error_eye));
            let body_src = if m.role == "system" {
                m.text
                    .trim_start()
                    .trim_start_matches("error:")
                    .trim_start()
            } else {
                m.text.as_str()
            };
            for w in theme::wrap_text(body_src, 2, width) {
                lines.push(pad(&w, error_style));
            }
            if is_expanded && !m.tool_out.is_empty() {
                for w in theme::wrap_text(&m.tool_out, 2, width) {
                    lines.push(pad(&w, error_style));
                }
            }
        } else if m.role == "user" {
            for w in theme::wrap_text(&m.text, 2, width) {
                lines.push(pad(&w, user_style));
            }
        } else if m.thought {
            let first = m
                .text
                .lines()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("")
                .trim();
            // Per-turn duration: assistant_ts - user_ts of this turn
            // (thought rows are stamped with the assistant ts).
            let base_ts = if last_user_ts_ms > 0 {
                last_user_ts_ms
            } else {
                prev_ts_ms
            };
            let dur = if base_ts > 0 && m.ts_ms >= base_ts {
                Some(format_duration_ms(m.ts_ms - base_ts))
            } else {
                None
            };
            let header = if is_expanded {
                match &dur {
                    Some(d) => format!("\u{2304} Thought \u{b7} {d}"),
                    None => "\u{2304} Thought".to_string(),
                }
            } else {
                let extra = dur.as_ref().map(|d| theme::char_len(d) + 3).unwrap_or(0);
                let first_budget = width.saturating_sub(14 + extra).max(4);
                match &dur {
                    Some(d) => {
                        format!(
                            "\u{203a} Thought \u{b7} {d} \u{b7} {}",
                            truncate_words(first, first_budget)
                        )
                    }
                    None => format!(
                        "\u{203a} Thought \u{b7} {}",
                        truncate_words(first, first_budget)
                    ),
                }
            };
            lines.push(pad(&header, thought_style));
            if is_expanded {
                // m.ts_ms is the END (assistant stamp); base_ts is this
                // turn's start (the user row's stamp).
                let start_ts = if base_ts > 0 { base_ts } else { m.ts_ms };
                let span = match (format_clock_hms(start_ts), format_clock_hms(m.ts_ms), &dur) {
                    (Some(s0), Some(e0), Some(d)) => {
                        Some(format!("started {s0} · ended {e0} · {d}"))
                    }
                    (Some(s0), _, _) => Some(format!("started {s0}")),
                    _ => None,
                };
                if let Some(span) = span {
                    lines.push(pad(&span, thought_style));
                }
                // Expanded body: captured reasoning (in tool_out) when
                // present, else the row text — always markdown-rendered.
                let body_src = if m.tool_out.trim().is_empty() {
                    m.text.as_str()
                } else {
                    m.tool_out.as_str()
                };
                lines.extend(md_render_lines(body_src, width));
            }
        } else if is_tool_row(m) {
            let board_target_running = board_target(&m.tool_cmd)
                .and_then(|t| reg.and_then(|r| r.agents.get(&t)))
                .map(|a| is_spinning_status(a.status))
                .unwrap_or(false);
            let spinning = (m.tool_name == "delegate" && delegate_running) || board_target_running;
            let prefix = if spinning {
                spin_glyph(tick)
            } else {
                "\u{21b3}"
            };
            let first_out = m.tool_out.lines().next().unwrap_or("").trim();
            // No raw agent ids in rows: board targets render by their
            // display name when a registry snapshot is available.
            let cmd_display = match (reg, board_target(&m.tool_cmd)) {
                (Some(r), Some(t)) if r.agents.contains_key(&t) => m.tool_cmd.replacen(
                    &format!("board->{t}:"),
                    &format!("board->{}:", ui_graph::display_full(r, &t)),
                    1,
                ),
                _ => m.tool_cmd.clone(),
            };
            let label = if m.tool_name.is_empty() {
                m.text.clone()
            } else if cmd_display.is_empty() && first_out.is_empty() {
                format!("{} {}", m.tool_name, m.text)
            } else if first_out.is_empty() {
                format!("{}: {}", m.tool_name, cmd_display)
            } else {
                format!("{}: {} \u{b7} {}", m.tool_name, cmd_display, first_out)
            };
            let summary =
                truncate_words(&format!("{prefix} {label}"), width.saturating_sub(1).max(8));
            if spinning {
                spin_lines.push(lines.len());
            }
            lines.push(Line::from(vec![
                Span::styled(
                    summary.chars().take(1).collect::<String>(),
                    theme::accent_text(),
                ),
                Span::styled(summary.chars().skip(1).collect::<String>(), theme::muted()),
            ]));
            if is_expanded && !m.tool_out.is_empty() {
                for w in theme::wrap_text(&m.tool_out, 4, width) {
                    lines.push(Line::from(Span::styled(w, theme::muted())));
                }
            }
        } else if m.role == "assistant" {
            if m.text.trim().is_empty() {
                for w in theme::wrap_text("agent ran tools \u{2014} see notebook", 2, width) {
                    lines.push(Line::from(Span::styled(w, theme::muted())));
                }
            } else {
                lines.extend(md_render_lines(&m.text, width));
                let action_idx = lines.len();
                lines.push(Line::from(vec![
                    Span::raw("  "),
                    Span::styled("\u{21bb}", theme::accent_text()),
                    Span::raw("  "),
                    Span::styled("\u{29c9}", theme::muted()),
                ]));
                assistant_actions.push((action_idx, mi));
            }
        } else {
            lines.push(Line::from(Span::styled("SYSTEM", theme::subtle())));
            for w in theme::wrap_text(&m.text, 2, width) {
                lines.push(Line::from(Span::styled(w, theme::muted())));
            }
        }
        lines.push(Line::from(""));
        if m.role == "user" {
            last_user_ts_ms = m.ts_ms;
        }
        prev_ts_ms = m.ts_ms;
    }
    MessageRender {
        lines,
        assistant_actions,
        ranges,
        spin_lines,
    }
}

/// Lines-only view of [`render_messages`] (popup Log tab). The chat
/// and popup both render through the core helper; this wrapper is the
/// lines-only entry point for callers that need no hit-test metadata.
#[allow(dead_code)]
fn message_lines(
    msgs: &[DisplayMsg],
    width: usize,
    tick: u64,
    expanded: &HashSet<usize>,
) -> Vec<Line<'static>> {
    render_messages(msgs, width, tick, expanded, None, false).lines
}

/// Graph box colors by agent status: Running warn, Completed success,
/// Stopped error, everything else (incl. SleepingMonitor) subtle.
fn graph_status_color(s: AgentStatus) -> ratatui::style::Color {
    match s {
        AgentStatus::Running => Palette::warn(),
        AgentStatus::Completed => Palette::success(),
        AgentStatus::Stopped => Palette::error(),
        AgentStatus::Killed
        | AgentStatus::Paused
        | AgentStatus::SleepingMonitor
        | AgentStatus::Archived => Palette::fg_subtle(),
    }
}

/// Short popup label: `G{n}` (per-level group ordinal) for groups,
/// `display_label` for agents.
fn popup_short_label(reg: &Registry, root_agent_id: &str, id: &str) -> String {
    if let Some(gid) = id.strip_prefix("group:") {
        ui_graph::group_ordinal_label_scoped(reg, root_agent_id, gid)
    } else {
        ui_graph::display_label_scoped(reg, root_agent_id, id)
    }
}

/// The single id in `ids` whose label (per `label_of`) equals `needle`, or
/// `None` when there is no match or the label is ambiguous in `ids`.
fn unique_matching_label(
    ids: &[String],
    needle: &str,
    mut label_of: impl FnMut(&str) -> String,
) -> Option<String> {
    let mut found: Option<String> = None;
    for id in ids {
        if label_of(id) == needle {
            if found.is_some() {
                return None;
            }
            found = Some(id.clone());
        }
    }
    found
}

/// Resolve a typed `/wake|/pause|/stop` argument to an agent id: exact raw
/// id first, then a full label (`L1G1A1`) or short label (`A1`) that is
/// unique within the active chat's subtree, then a globally unique full
/// label, then a unique raw-id prefix. Ambiguous labels/prefixes resolve
/// to `None` rather than guessing.
fn resolve_typed_agent_ref(reg: &Registry, root_agent_id: &str, needle: &str) -> Option<String> {
    let needle = needle.trim();
    if needle.is_empty() {
        return None;
    }
    if reg.agents.contains_key(needle) {
        return Some(needle.to_string());
    }
    let subtree_ids: Vec<String> = ui_graph::chat_subtree(reg, root_agent_id)
        .iter()
        .filter(|e| e.role != ui_graph::GraphRole::Boundary)
        .map(|e| e.id.clone())
        .collect();
    if let Some(id) = unique_matching_label(&subtree_ids, needle, |id| {
        ui_graph::display_full_scoped(reg, root_agent_id, id)
    }) {
        return Some(id);
    }
    if let Some(id) = unique_matching_label(&subtree_ids, needle, |id| {
        ui_graph::display_label_scoped(reg, root_agent_id, id)
    }) {
        return Some(id);
    }
    let all_ids: Vec<String> = reg.agents.keys().cloned().collect();
    if let Some(id) = unique_matching_label(&all_ids, needle, |id| ui_graph::display_full(reg, id))
    {
        return Some(id);
    }
    let mut prefixed: Vec<&String> = reg
        .agents
        .keys()
        .filter(|k| k.starts_with(needle))
        .collect();
    prefixed.sort();
    match prefixed.as_slice() {
        [only] => Some((*only).clone()),
        _ => None,
    }
}

/// Humanize a provider/tool error for the ERROR eyebrow row. Provider HTTP
/// errors with a JSON body surface `Provider {code}: {error.message}`
/// (plus a retry hint for rate limits) instead of raw JSON; the caller
/// keeps the raw text in `tool_out` behind expand.
fn humanize_error(text: &str) -> String {
    let marker = "provider HTTP ";
    if let Some(pos) = text.find(marker) {
        let rest = &text[pos + marker.len()..];
        let code_tok: String = rest.chars().take(3).collect();
        let code_ok = code_tok.chars().count() == 3 && code_tok.chars().all(|c| c.is_ascii_digit());
        if code_ok {
            if let Some(brace) = rest.find('{') {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&rest[brace..]) {
                    let message = v
                        .get("error")
                        .and_then(|e| e.get("message"))
                        .and_then(|m| m.as_str())
                        .or_else(|| v.get("message").and_then(|m| m.as_str()))
                        .or_else(|| v.get("error").and_then(|e| e.as_str()));
                    if let Some(message) = message {
                        let mut out = format!("Provider {code_tok}: {message}");
                        let lower = message.to_lowercase();
                        if code_tok == "429"
                            || lower.contains("rate limit")
                            || lower.contains("too many requests")
                        {
                            out.push_str(" — retry shortly");
                        }
                        return out;
                    }
                }
            }
            if code_tok == "429" {
                return format!("Provider {code_tok} — retry shortly");
            }
            return format!("Provider {code_tok}");
        }
    }
    text.trim().to_string()
}

/// One-line argument summary for a synthesised tool row.
fn summarize_tool_args(tool: &str, args: &serde_json::Value) -> String {
    let get = |k: &str| args.get(k).and_then(|v| v.as_str()).unwrap_or("");
    let first_line = |s: &str| s.lines().next().unwrap_or("").trim().to_string();
    let raw = match tool {
        "shell" => get("command").to_string(),
        "read_file" => {
            if args.get("start_line").is_some() {
                format!(
                    "{}#L{}-L{}",
                    get("path"),
                    args.get("start_line").and_then(|v| v.as_u64()).unwrap_or(1),
                    args.get("end_line")
                        .and_then(|v| v.as_u64())
                        .map(|n| n.to_string())
                        .unwrap_or_else(|| "EOF".to_string())
                )
            } else {
                get("path").to_string()
            }
        }
        "write_file" | "edit_file" | "lsp_diagnostics" | "lsp_definition" | "lsp_references" => {
            get("path").to_string()
        }
        "grep" => format!(
            "grep {} @ {}",
            get("pattern"),
            if get("path").is_empty() {
                "."
            } else {
                get("path")
            }
        ),
        "glob" => format!("glob {}", get("pattern")),
        "todo_write" => {
            let n = args
                .get("todos")
                .and_then(|v| v.as_array())
                .map(|a| a.len())
                .unwrap_or(0);
            let first = args
                .get("todos")
                .and_then(|v| v.as_array())
                .and_then(|a| a.first())
                .and_then(|t| t.get("text"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if first.is_empty() {
                format!("{n} todo(s)")
            } else {
                format!("{n} todo(s): {first}")
            }
        }
        "board_send" => format!("board->{}: {}", get("to"), get("message")),
        "delegate" => get("task").to_string(),
        _ => get("command").to_string(),
    };
    let raw = if raw.is_empty() {
        args.to_string()
    } else {
        raw
    };
    truncate_words(&first_line(&raw), 120)
}

/// Chronological per-turn synthesis: exactly one Thought row (summary =
/// first captured-reasoning line, else `called {tools}`, else first
/// assistant line), then the tool rows, then the assistant text. The
/// assistant line is LAST resort: using it first made the Thought row
/// duplicate the answer text verbatim under a Thought header. Thought
/// duration renders from assistant_ts - user_ts; its expanded body is
/// the captured live reasoning, else the full assistant text.
fn synthesise_turn_messages(
    tool_rows: Vec<DisplayMsg>,
    assistant: Option<DisplayMsg>,
    captured_reasoning: String,
) -> Vec<DisplayMsg> {
    let thought_text = captured_reasoning
        .lines()
        .find(|l| !l.trim().is_empty())
        .map(|l| l.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            if tool_rows.is_empty() {
                None
            } else {
                let mut names: Vec<&str> = Vec::new();
                for r in &tool_rows {
                    if !r.tool_name.is_empty() && !names.contains(&r.tool_name.as_str()) {
                        names.push(r.tool_name.as_str());
                    }
                }
                Some(format!("called {}", names.join(", ")))
            }
        })
        .or_else(|| {
            assistant
                .as_ref()
                .and_then(|a| {
                    a.text
                        .lines()
                        .find(|l| !l.trim().is_empty())
                        .map(|l| l.trim().to_string())
                })
                .filter(|s| !s.is_empty())
        })
        .or_else(|| assistant.as_ref().map(|_| String::new()));
    let mut out: Vec<DisplayMsg> = Vec::new();
    if let Some(summary) = thought_text {
        let mut thought = DisplayMsg::new("assistant", summary);
        thought.thought = true;
        thought.ts_ms = assistant
            .as_ref()
            .map(|a| a.ts_ms)
            .unwrap_or_else(now_ms_local);
        thought.tool_out = if !captured_reasoning.trim().is_empty() {
            captured_reasoning
        } else {
            assistant
                .as_ref()
                .map(|a| a.text.clone())
                .unwrap_or_default()
        };
        out.push(thought);
    }
    out.extend(tool_rows);
    if let Some(m) = assistant {
        out.push(m);
    }
    out
}

/// Synthesise tool DisplayMsgs from a history slice: each tool call a
/// one-line tool row whose full output comes from the matching tool
/// message (filled by tool_call_id). No per-step Thought rows — the
/// TurnDone handler synthesises ONE Thought row per user turn.
/// Display-only scrub: raw `group-<n>` tokens (kept in notebook output
/// because `revert_from` parses them) read as plain `group` in rows.
fn scrub_raw_group_ids(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        if text[i..].starts_with("job group group-") {
            let rest = &text[i + "job group group-".len()..];
            let ndig = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
            if ndig > 0 {
                out.push_str("job group");
                i += "job group group-".len() + ndig;
                continue;
            }
        }
        if text[i..].starts_with("group-") {
            let rest = &text[i + 6..];
            let ndig = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
            if ndig > 0 {
                out.push_str("group");
                i += 6 + ndig;
                continue;
            }
        }
        let ch_len = text[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
        out.push_str(&text[i..i + ch_len]);
        i += ch_len;
    }
    out
}

fn tool_rows_from_history(history: &[ChatMessage]) -> Vec<DisplayMsg> {
    let mut out_by_id: HashMap<String, String> = HashMap::new();
    for m in history {
        if m.role == "tool" {
            if let Some(id) = &m.tool_call_id {
                out_by_id.insert(id.clone(), m.content.clone());
            }
        }
    }
    let mut rows: Vec<DisplayMsg> = Vec::new();
    for m in history {
        if m.role != "assistant" || m.tool_calls.is_empty() {
            continue;
        }
        for tc in &m.tool_calls {
            let tool_out = scrub_raw_group_ids(&out_by_id.get(&tc.id).cloned().unwrap_or_default());
            let tool_cmd = summarize_tool_args(&tc.name, &tc.arguments);
            let first_out = tool_out.lines().next().unwrap_or("").trim();
            let text = if first_out.is_empty() {
                format!("↳ {}: {}", tc.name, tool_cmd)
            } else {
                format!("↳ {}: {} · {}", tc.name, tool_cmd, first_out)
            };
            let mut row = DisplayMsg::new("tool", text);
            row.tool_name = tc.name.clone();
            row.tool_cmd = tool_cmd;
            row.tool_out = tool_out;
            rows.push(row);
        }
    }
    rows
}

/// Last history tool call with no matching tool result yet, as
/// `(name, one-line arg summary)`. During a live turn the runner's
/// history only lands at TurnDone, so this normally fires for dangling
/// calls left by an interrupted turn; the live Thinking row covers the
/// provider-in-flight window.
fn pending_tool_call(history: &[ChatMessage]) -> Option<(String, String)> {
    let done: std::collections::HashSet<&str> = history
        .iter()
        .filter(|m| m.role == "tool")
        .filter_map(|m| m.tool_call_id.as_deref())
        .collect();
    for m in history.iter().rev() {
        if m.role != "assistant" {
            continue;
        }
        for tc in m.tool_calls.iter().rev() {
            if !done.contains(tc.id.as_str()) {
                return Some((
                    tc.name.clone(),
                    summarize_tool_args(&tc.name, &tc.arguments),
                ));
            }
        }
        return None;
    }
    None
}

/// Inline markdown spans for one logical line: `**bold**` -> BOLD,
/// `` `code` `` -> surface_alt background. Unmatched markers stay literal.
fn md_inline_spans(text: &str, base: Style) -> Vec<(String, Style)> {
    let chars: Vec<char> = text.chars().collect();
    let mut out: Vec<(String, Style)> = Vec::new();
    let mut cur = String::new();
    let mut i = 0usize;
    let flush = |cur: &mut String, out: &mut Vec<(String, Style)>, style: Style| {
        if !cur.is_empty() {
            out.push((std::mem::take(cur), style));
        }
    };
    while i < chars.len() {
        if chars[i] == '*' && i + 1 < chars.len() && chars[i + 1] == '*' {
            if let Some(end) =
                (i + 2..chars.len() - 1).find(|&j| chars[j] == '*' && chars[j + 1] == '*')
            {
                flush(&mut cur, &mut out, base);
                let inner: String = chars[i + 2..end].iter().collect();
                out.push((inner, base.add_modifier(Modifier::BOLD)));
                i = end + 2;
                continue;
            }
        }
        if chars[i] == '`' {
            if let Some(end) = (i + 1..chars.len()).find(|&j| chars[j] == '`') {
                flush(&mut cur, &mut out, base);
                let inner: String = chars[i + 1..end].iter().collect();
                out.push((
                    inner,
                    Style::default()
                        .fg(Palette::fg())
                        .bg(Palette::surface_alt()),
                ));
                i = end + 1;
                continue;
            }
        }
        cur.push(chars[i]);
        i += 1;
    }
    flush(&mut cur, &mut out, base);
    out
}

/// Wrap styled segments into lines of at most `avail` cells (greedy word
/// wrap, long words hard-split), preserving each segment's style.
fn md_wrap_segments(segments: &[(String, Style)], avail: usize) -> Vec<Line<'static>> {
    let avail = avail.max(1);
    // (word, style) tokens; spaces between words are single cells.
    let mut tokens: Vec<(String, Style)> = Vec::new();
    for (text, style) in segments {
        for w in text.split_whitespace() {
            tokens.push((w.to_string(), *style));
        }
    }
    if tokens.is_empty() {
        return vec![Line::from("")];
    }
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut len = 0usize;
    for (word, style) in tokens {
        let wlen = theme::char_len(&word);
        if len > 0 && len + 1 + wlen > avail {
            lines.push(Line::from(std::mem::take(&mut spans)));
            len = 0;
        }
        if wlen > avail {
            // Hard-split across fresh lines.
            let mut rest: Vec<char> = word.chars().collect();
            while !rest.is_empty() {
                let room = avail - len;
                let take = room.min(rest.len());
                let chunk: String = rest.drain(..take).collect();
                if len > 0 {
                    spans.push(Span::raw(" "));
                    len += 1;
                }
                spans.push(Span::styled(chunk, style));
                len += take;
                if !rest.is_empty() {
                    lines.push(Line::from(std::mem::take(&mut spans)));
                    len = 0;
                }
            }
            continue;
        }
        if len > 0 {
            spans.push(Span::raw(" "));
            len += 1;
        }
        spans.push(Span::styled(word, style));
        len += wlen;
    }
    if !spans.is_empty() || lines.is_empty() {
        lines.push(Line::from(spans));
    }
    lines
}

/// Lightweight markdown rendering for assistant/streamed text:
/// `#`/`##`/… headings bold accent, `- `/`* ` bullets become `• `,
/// fenced blocks sit on the surface background, numbered lists keep
/// their numbers, and inline `**bold**` / `` `code` `` spans apply.
/// Every rendered line carries the usual 2-cell indent.
fn md_render_lines(text: &str, width: usize) -> Vec<Line<'static>> {
    let base = theme::body();
    let code_style = Style::default().fg(Palette::fg()).bg(Palette::surface());
    let mut out: Vec<Line<'static>> = Vec::new();
    let mut in_code = false;
    for raw in text.lines() {
        let line = raw.trim_end();
        if line.trim_start().starts_with("```") {
            in_code = !in_code;
            continue;
        }
        let indent = Span::raw("  ");
        if in_code {
            for w in theme::wrap_text(line, 2, width) {
                out.push(Line::from(Span::styled(w, code_style)));
            }
            continue;
        }
        let heading = line
            .strip_prefix("###### ")
            .or_else(|| line.strip_prefix("##### "))
            .or_else(|| line.strip_prefix("#### "))
            .or_else(|| line.strip_prefix("### "))
            .or_else(|| line.strip_prefix("## "))
            .or_else(|| line.strip_prefix("# "));
        if let Some(h) = heading {
            let style = Style::default()
                .fg(Palette::accent())
                .add_modifier(Modifier::BOLD);
            for mut l in md_wrap_segments(&md_inline_spans(h, style), width.saturating_sub(2)) {
                l.spans.insert(0, indent.clone());
                out.push(l);
            }
            continue;
        }
        let bullet = line.strip_prefix("- ").or_else(|| line.strip_prefix("* "));
        let (prefix, body): (&str, &str) = match bullet {
            Some(b) => ("• ", b),
            None => ("", line),
        };
        let mut segs: Vec<(String, Style)> = Vec::new();
        if !prefix.is_empty() {
            segs.push((prefix.to_string(), theme::accent_text()));
        }
        segs.extend(md_inline_spans(body, base));
        for mut l in md_wrap_segments(&segs, width.saturating_sub(2 + theme::char_len(prefix))) {
            l.spans.insert(0, indent.clone());
            out.push(l);
        }
    }
    if out.is_empty() {
        out.push(Line::from(""));
    }
    out
}

/// Synthesise chat-format rows from notebook cells (popup Log tab):
/// tool cells become one-liner tool rows with the preview as expandable
/// output, note cells become Thought rows, system/compaction cells
/// become plain system rows.
fn synth_rows_from_cells(cells: &[crate::notebook::Cell]) -> Vec<DisplayMsg> {
    cells
        .iter()
        .map(|c| {
            let mut m = match c.kind.as_str() {
                "tool" => {
                    let cmd = scrub_raw_group_ids(&c.command_summary);
                    let out = scrub_raw_group_ids(&c.output_preview);
                    let first_out = out.lines().next().unwrap_or("").trim();
                    let mut m =
                        DisplayMsg::new("tool", format!("↳ {}: {} · {}", c.tool, cmd, first_out));
                    m.tool_name = c.tool.clone();
                    m.tool_cmd = cmd;
                    m.tool_out = out;
                    m
                }
                "note" if c.tool == "user_input" => {
                    // Turn-input notes are USER rows carrying the prompt
                    // in output_preview — rendering command_summary
                    // ("turn input") as a Thought made every popup log
                    // show duplicate Thought · turn input rows.
                    DisplayMsg::new("user", c.output_preview.clone())
                }
                "note" => {
                    let mut text = c.command_summary.clone();
                    if !c.footnotes.is_empty() {
                        text.push_str(&format!("\n{}", c.footnotes.join("\n")));
                    }
                    let mut m = DisplayMsg::new("assistant", text);
                    m.thought = true;
                    m
                }
                _ => DisplayMsg::new("system", c.command_summary.clone()),
            };
            m.ts_ms = c.created_ms;
            m
        })
        .collect()
}

/// Write `text` cell-by-cell at (x, y), skipping cells outside the canvas
/// (partially offscreen boxes still draw their visible parts).
fn write_text_clipped(
    buf: &mut Buffer,
    x: i32,
    y: i32,
    text: &str,
    style: Style,
    area: Rect,
    bottom: u16,
) {
    if y < i32::from(area.y) || y >= i32::from(bottom) || area.width == 0 {
        return;
    }
    let right = i32::from(area.x) + i32::from(area.width);
    for (cx, ch) in (x..).zip(text.chars()) {
        if cx >= i32::from(area.x) && cx < right {
            let cell = &mut buf[(cx as u16, y as u16)];
            cell.set_char(ch);
            cell.set_style(style);
        }
    }
}

/// Draw a box border (and optional interior fill) clipped per-cell to the
/// canvas: offscreen parts are skipped cell by cell, never whole-box.
fn draw_box_clipped(
    buf: &mut Buffer,
    r: Rect2,
    border: Style,
    fill: Option<ratatui::style::Color>,
    rounded: bool,
    area: Rect,
    bottom: u16,
) {
    if r.w <= 0 || r.h <= 0 {
        return;
    }
    let (tl, tr, bl, br) = if rounded {
        ('╭', '╮', '╰', '╯')
    } else {
        ('┌', '┐', '└', '┘')
    };
    let x1 = r.x + r.w - 1;
    let y1 = r.y + r.h - 1;
    for cy in r.y..=y1 {
        if cy < i32::from(area.y) || cy >= i32::from(bottom) {
            continue;
        }
        for cx in r.x..=x1 {
            if cx < i32::from(area.x) || cx >= i32::from(area.x) + i32::from(area.width) {
                continue;
            }
            let on_left = cx == r.x;
            let on_right = cx == x1;
            let on_top = cy == r.y;
            let on_bottom = cy == y1;
            let (ch, style) = if on_top && on_left {
                (tl, border)
            } else if on_top && on_right {
                (tr, border)
            } else if on_bottom && on_left {
                (bl, border)
            } else if on_bottom && on_right {
                (br, border)
            } else if on_top || on_bottom {
                ('─', border)
            } else if on_left || on_right {
                ('│', border)
            } else {
                match fill {
                    Some(bg) => (' ', Style::default().bg(bg)),
                    None => continue,
                }
            };
            let cell = &mut buf[(cx as u16, cy as u16)];
            cell.set_char(ch);
            cell.set_style(style);
        }
    }
}

/// Record the canvas-clipped intersection of a screen box for hit testing.
#[allow(clippy::too_many_arguments)]
fn push_clipped_rect(
    rects: &mut Vec<(Rect, String)>,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    id: &str,
    area: Rect,
    bottom: u16,
) {
    if w <= 0 || h <= 0 {
        return;
    }
    let x0 = x.max(i32::from(area.x));
    let y0 = y.max(i32::from(area.y));
    let x1 = (x + w).min(i32::from(area.x) + i32::from(area.width));
    let y1 = (y + h).min(i32::from(bottom));
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    rects.push((
        Rect {
            x: x0 as u16,
            y: y0 as u16,
            width: (x1 - x0) as u16,
            height: (y1 - y0) as u16,
        },
        id.to_string(),
    ));
}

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
        AgentStatus::Stopped => Palette::error(),
        AgentStatus::Killed | AgentStatus::Archived => Palette::fg_subtle(),
        AgentStatus::Completed => Palette::fg_muted(),
    }
}

fn status_style(s: AgentStatus) -> Style {
    Style::default().fg(status_color(s))
}

/// Draw one graph edge cell in `border_dim`, clipped to the canvas. The
/// style patch changes only the foreground, preserving the cell background
/// (canvas bg outside a boundary, surface inside it).
/// Edge route classification for the graph draw (see step 2 there).
#[derive(Debug, Clone, Copy, PartialEq)]
enum GraphEdgeKind {
    /// Outside delegator -> group lead: down to the gutter row just
    /// above the group (`group_top - 1`), across to the lead centre,
    /// then down through the group top border (`┬` drawn in step 3)
    /// to the lead's top centre.
    DelegatorToLead,
    /// Peer (below the lead, same group) -> lead: up to the bus row
    /// between the rows (`lead_bottom + 1`), across, then up to the
    /// lead's bottom centre.
    PeerToLead,
    /// Plain parent -> child (or reverse): gutter midway rule.
    PlainDown,
    PlainUp,
}

/// Orthogonal route points + corner glyphs at points[1]/points[2].
/// Corners are only meaningful when `ax != bx` (a straight vertical
/// route draws no corners).
#[allow(clippy::too_many_arguments)]
fn graph_edge_points(
    kind: GraphEdgeKind,
    ax: i32,
    a_top: i32,
    a_bottom: i32,
    bx: i32,
    b_top: i32,
    b_bottom: i32,
    group_top: i32,
) -> (Vec<(i32, i32)>, char, char) {
    match kind {
        GraphEdgeKind::DelegatorToLead | GraphEdgeKind::PlainDown => {
            let mut chan = if kind == GraphEdgeKind::DelegatorToLead {
                group_top - 1
            } else {
                a_bottom + 1
            };
            if chan <= a_bottom || chan >= b_top {
                chan = (a_bottom + b_top) / 2;
            }
            let g1 = if bx > ax { '┌' } else { '┐' };
            let g2 = if bx > ax { '└' } else { '┘' };
            (
                vec![(ax, a_bottom), (ax, chan), (bx, chan), (bx, b_top)],
                g1,
                g2,
            )
        }
        GraphEdgeKind::PeerToLead | GraphEdgeKind::PlainUp => {
            let mut chan = if kind == GraphEdgeKind::PeerToLead {
                b_bottom + 1
            } else {
                a_top - 1
            };
            if chan >= a_top || chan <= b_bottom {
                chan = (a_top + b_bottom) / 2;
            }
            let g1 = if bx > ax { '┌' } else { '┐' };
            let g2 = if bx > ax { '┘' } else { '└' };
            (
                vec![(ax, a_top), (ax, chan), (bx, chan), (bx, b_bottom)],
                g1,
                g2,
            )
        }
    }
}

fn edge_cell(buf: &mut Buffer, x: i16, y: i16, ch: char, area: Rect, bottom: u16) {
    if !in_canvas(x, y, area, bottom) {
        return;
    }
    let cell = &mut buf[(x as u16, y as u16)];
    cell.set_char(ch);
    cell.set_style(Style::default().fg(Palette::fg_muted()));
}

fn in_canvas(x: i16, y: i16, area: Rect, bottom: u16) -> bool {
    let (ax, ay) = (i32::from(area.x), i32::from(area.y));
    let (ar, ab) = (ax + i32::from(area.width), i32::from(bottom));
    i32::from(x) >= ax && i32::from(x) < ar && i32::from(y) >= ay && i32::from(y) < ab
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

/// One placed chunk of wrapped input: a word piece, the single space a
/// whitespace run collapsed to, or a newline marker. `char_start` is the
/// char index in the source text the chunk starts at.
#[derive(Debug, Clone, Copy)]
struct WrapPiece {
    row: usize,
    col: usize,
    char_start: usize,
    len: usize,
    /// True when the next piece is a hard-split continuation of this word.
    split_next: bool,
}

/// Greedy word wrap of `text` at `width` cells, also recording every placed
/// piece so a char-index cursor can be resolved to a visual (row, col) and
/// back. Explicit newlines force a row break; whitespace runs collapse to
/// one space cell; overlong words hard-split.
fn wrap_pieces(text: &str, width: usize) -> (Vec<String>, Vec<WrapPiece>) {
    let width = width.max(1);
    let chars: Vec<char> = text.chars().collect();
    let mut lines: Vec<String> = vec![String::new()];
    let mut pieces: Vec<WrapPiece> = Vec::new();
    let mut col = 0usize;
    let mut i = 0usize;
    // Pending whitespace run: (first char idx, count) seen since last word.
    let mut pending_space: Option<usize> = None;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '\n' {
            pieces.push(WrapPiece {
                row: lines.len() - 1,
                col,
                char_start: i,
                len: 1,
                split_next: false,
            });
            lines.push(String::new());
            col = 0;
            pending_space = None;
            i += 1;
            continue;
        }
        if ch.is_whitespace() {
            if pending_space.is_none() {
                pending_space = Some(i);
            }
            i += 1;
            continue;
        }
        // Word [i, j).
        let start = i;
        while i < chars.len() && !chars[i].is_whitespace() {
            i += 1;
        }
        let wlen = i - start;
        let space_at = if col > 0 { pending_space } else { None };
        let space_w = if space_at.is_some() { 1 } else { 0 };
        if col > 0 && col + space_w + wlen > width {
            lines.push(String::new());
            col = 0;
        }
        let space_at = if col > 0 { space_at } else { None };
        if let Some(sp) = space_at {
            lines.last_mut().expect("line exists").push(' ');
            pieces.push(WrapPiece {
                row: lines.len() - 1,
                col,
                char_start: sp,
                len: 1,
                split_next: false,
            });
            col += 1;
        }
        pending_space = None;
        // Place the word, hard-splitting across rows when needed.
        let mut rest_start = start;
        let mut rest_len = wlen;
        loop {
            let avail = width - col;
            let take = rest_len.min(avail);
            let piece: String = chars[rest_start..rest_start + take].iter().collect();
            lines.last_mut().expect("line exists").push_str(&piece);
            let split_next = take < rest_len;
            pieces.push(WrapPiece {
                row: lines.len() - 1,
                col,
                char_start: rest_start,
                len: take,
                split_next,
            });
            col += take;
            rest_start += take;
            rest_len -= take;
            if rest_len == 0 {
                break;
            }
            lines.push(String::new());
            col = 0;
        }
    }
    (lines, pieces)
}

/// Wrap `text` for the multi-line input box and resolve the char-index
/// `cursor` to a visual `(row, col)` cell in the wrapped lines.
fn wrap_with_cursor(text: &str, cursor: usize, width: usize) -> (Vec<String>, (usize, usize)) {
    let (lines, pieces) = wrap_pieces(text, width);
    let total = text.chars().count();
    let cursor = cursor.min(total);
    if pieces.is_empty() {
        return (lines, (0, 0));
    }
    // Inside a piece (word chunk, collapsed space, or newline marker).
    for p in &pieces {
        if cursor >= p.char_start && cursor < p.char_start + p.len {
            return (lines, (p.row, p.col + (cursor - p.char_start)));
        }
    }
    // At a piece boundary: prefer the following piece, except at end of
    // text (and after a hard split, where the next piece is the cursor spot).
    for p in &pieces {
        if cursor == p.char_start {
            return (lines, (p.row, p.col));
        }
    }
    // End of text (or inside a collapsed whitespace run past its cell):
    // just past the last piece that starts before the cursor.
    if let Some(p) = pieces
        .iter()
        .rev()
        .find(|p| p.char_start < cursor || (p.char_start == cursor && cursor == total))
    {
        let off = (cursor - p.char_start).min(p.len);
        // Trailing whitespace after the last word maps to the line end.
        let line_len = lines.get(p.row).map(|s| theme::char_len(s)).unwrap_or(0);
        let col = (p.col + off).min(line_len);
        return (lines, (p.row, col));
    }
    (lines, (0, 0))
}

/// Inverse of `wrap_with_cursor`: char index for a visual (row, col) cell,
/// clamped to the target line's content (empty lines map to their newline
/// or the end of text).
fn char_index_for_cell(text: &str, width: usize, row: usize, col: usize) -> usize {
    let (lines, pieces) = wrap_pieces(text, width);
    let total = text.chars().count();
    if lines.is_empty() {
        return 0;
    }
    let row = row.min(lines.len() - 1);
    let row_pieces: Vec<&WrapPiece> = pieces.iter().filter(|p| p.row == row).collect();
    if row_pieces.is_empty() {
        // Empty line: position of its newline, else end of text.
        for p in &pieces {
            if p.row == row {
                return p.char_start;
            }
        }
        return total;
    }
    for p in &row_pieces {
        if col >= p.col && col < p.col + p.len {
            return p.char_start + (col - p.col);
        }
    }
    // Past the last piece on the row: end of that piece in the source.
    let last = row_pieces.last().expect("non-empty row pieces");
    let end = last.char_start + last.len;
    // If the row ends at a newline marker the cursor belongs before it.
    end.min(total)
}

/// Input box height: wrapped text rows + top/bottom border + inner model
/// line, clamped to 3..=9.
fn input_box_height(text_lines: usize) -> u16 {
    (text_lines + 3).clamp(3, 9) as u16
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

fn node_cache_stale(cache: &Option<(String, u64, String)>, agent_id: &str, tick: u64) -> bool {
    match cache {
        None => true,
        Some((id, t, _)) => id != agent_id || tick.saturating_sub(*t) >= 10,
    }
}

/// Normalize a chat cwd for comparison: absolute, no trailing slash.
/// Empty means `fallback` (the current app cwd); existing paths are
/// canonicalized so symlinked spellings compare equal.
fn normalize_cwd_str(raw: &str, fallback: &std::path::Path) -> String {
    let candidate = if raw.trim().is_empty() {
        fallback.to_path_buf()
    } else {
        std::path::PathBuf::from(raw.trim())
    };
    let abs = if candidate.is_absolute() {
        candidate
    } else {
        fallback.join(candidate)
    };
    let canon = std::fs::canonicalize(&abs).unwrap_or(abs);
    let mut s = canon.display().to_string();
    while s.len() > 1 && s.ends_with('/') {
        s.pop();
    }
    if s.is_empty() {
        "/".to_string()
    } else {
        s
    }
}

fn chat_matches_cwd(chat: &ChatSession, cwd: &std::path::Path) -> bool {
    normalize_cwd_str(&chat.cwd, cwd) == normalize_cwd_str(&cwd.display().to_string(), cwd)
}

/// Directory-scoped sidebar order: non-archived chats in `cwd`, pinned
/// (last-used desc) first, then recents (last-used desc).
fn visible_chat_indices(chats: &[ChatSession], cwd: &std::path::Path) -> Vec<usize> {
    sorted_chat_indices(chats)
        .into_iter()
        .filter(|&i| !chats[i].archived && chat_matches_cwd(&chats[i], cwd))
        .collect()
}

fn sorted_chat_id(chats: &[ChatSession], n: usize, cwd: &std::path::Path) -> Option<String> {
    if n == 0 {
        return None;
    }
    visible_chat_indices(chats, cwd)
        .get(n - 1)
        .map(|&i| chats[i].id.clone())
}

/// Move `dragged_id` to the vec position of `target_id` (or the end of its
/// pinned segment when `target_id` is None), clamped so pinned chats stay
/// in the pinned block and unpinned chats stay after it. Afterwards
/// `last_used_ms` is reassigned descending by vec index so the manual
/// order persists under the last-used sort.
fn reorder_chat(chats: &mut Vec<ChatSession>, dragged_id: &str, target_id: Option<&str>) {
    let Some(old_pos) = chats.iter().position(|c| c.id == dragged_id) else {
        return;
    };
    let pinned = chats[old_pos].pinned;
    let pinned_total = chats.iter().filter(|c| c.pinned).count();
    let chat = chats.remove(old_pos);
    let target_pos = target_id
        .and_then(|t| chats.iter().position(|c| c.id == t))
        .unwrap_or(chats.len());
    let (lo, hi) = if pinned {
        (0, pinned_total.saturating_sub(1))
    } else {
        (pinned_total, chats.len())
    };
    let insert_at = target_pos.clamp(lo, hi.max(lo));
    chats.insert(insert_at.min(chats.len()), chat);
    let base = chats
        .iter()
        .map(|c| c.last_used_ms)
        .max()
        .unwrap_or(0)
        .max(chats.len() as u64);
    let n = chats.len() as u64;
    for (i, c) in chats.iter_mut().enumerate() {
        c.last_used_ms = base + (n - i as u64);
    }
}

/// Per-model context limit (same fallback as the compaction gate):
/// `model_context_limits[model]`, else the configured default.
fn ctx_limit_for(config: &Config, model: &str) -> usize {
    config
        .model_context_limits
        .get(model)
        .copied()
        .unwrap_or(config.context_limit_tokens)
        .max(1)
}

/// Bottom-line ctx segment: `ctx 521.5K/1.0M (50%)`.
fn ctx_label(used: usize, limit: usize) -> String {
    let limit = limit.max(1);
    let pct = (used * 100 / limit).min(999);
    format!(
        "ctx {}/{} ({pct}%)",
        theme::format_tokens(used as u64),
        theme::format_tokens(limit as u64)
    )
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn truncate_title(s: &str) -> String {
    let one = s.lines().next().unwrap_or(s);
    theme::truncate_silent(one, 32)
}

/// Normalize a provider-generated chat title: first non-empty line,
/// surrounding quotes stripped, hard cap of 60 chars. Empty stays empty.
fn clean_generated_title(s: &str) -> String {
    let line = s
        .lines()
        .map(|l| l.trim())
        .find(|l| !l.is_empty())
        .unwrap_or("");
    let line = line
        .trim_matches(|c| c == '"' || c == '\'' || c == '`')
        .trim();
    line.chars().take(60).collect::<String>().trim().to_string()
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

/// Input-box bottom line: `{model} · {provider} · {effort}`, built from
/// `provider_model_segment` so the fallbacks match `/status` (no provider
/// collapses to the literal `no provider`; an unresolvable model is `—`).
fn input_model_line(config: &Config, prov: &str, model: &str, effort: &str) -> String {
    let segment = provider_model_segment(config, prov, model);
    if segment == "no provider" {
        return format!("no provider · {effort}");
    }
    match segment.rsplit_once('@') {
        Some((m, p)) => format!("{m} · {p} · {effort}"),
        None => format!("{segment} · {effort}"),
    }
}

/// Smallest notebook `exec_id` among cells created at-or-after `ts_ms`
/// (unix ms; cell stamps are unix seconds). `0` (unknown/legacy) -> None.
fn first_exec_in_cells(cells: &[crate::notebook::Cell], ts_ms: u64) -> Option<u64> {
    if ts_ms == 0 {
        return None;
    }
    cells
        .iter()
        .filter(|c| c.created_unix.saturating_mul(1000) >= ts_ms)
        .map(|c| c.exec_id)
        .min()
}

/// `first_exec_in_cells` over the agent's on-disk notebook.
fn first_exec_at_or_after(agent_id: &str, ts_ms: u64) -> Option<u64> {
    let nb = Notebook::load_existing(agent_id, &notebook_root())?;
    first_exec_in_cells(&nb.cells, ts_ms)
}

/// Text for a per-row Retry chip: the nearest user message at-or-before
/// message index `idx` (clamped to the last message).
fn retry_prompt_for(messages: &[DisplayMsg], idx: usize) -> Option<String> {
    if messages.is_empty() {
        return None;
    }
    let end = idx.min(messages.len() - 1);
    messages[..=end]
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.text.clone())
}

/// Text for a per-row Copy chip: exactly `messages[idx]`, if it exists.
fn copy_text_for(messages: &[DisplayMsg], idx: usize) -> Option<String> {
    messages.get(idx).map(|m| m.text.clone())
}

/// Normalize bracketed-paste text for the chat input: CRLF/CR become `\n`
/// and newlines are preserved (the input wrap hard-breaks on them); other
/// control characters are dropped, tabs kept.
fn normalize_paste(text: &str) -> String {
    let unified = text.replace("\r\n", "\n").replace('\r', "\n");
    unified
        .chars()
        .filter(|c| *c == '\n' || *c == '\t' || !c.is_control())
        .collect()
}

/// Double-click position check for graph nodes: Chebyshev distance of at
/// most two cells from the previous click.
fn within_two_cells(a: (u16, u16), b: (u16, u16)) -> bool {
    a.0.abs_diff(b.0) <= 2 && a.1.abs_diff(b.1) <= 2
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

/// One side of the price column: `Free` / `Dynamic` / `—` / `$X/M`.
fn price_side_label(kind: PriceKind, v: Option<f64>) -> String {
    match kind {
        PriceKind::Free => "Free".to_string(),
        PriceKind::Dynamic => "Dynamic".to_string(),
        PriceKind::Unknown => "—".to_string(),
        PriceKind::Fixed => theme::format_price(v),
    }
}

/// PRICE column: both directions, e.g. `in $0.15/M · out $0.60/M`.
fn price_label(m: &ModelInfo) -> String {
    format!(
        "in {} · out {}",
        price_side_label(m.price_kind, m.prompt_price),
        price_side_label(m.price_kind, m.completion_price)
    )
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
    // Pinned segment first; inside each segment, most-recently-used
    // first (vec index breaks ties deterministically).
    idx.sort_by_key(|&i| {
        (
            std::cmp::Reverse(chats[i].pinned),
            std::cmp::Reverse(chats[i].last_used_ms),
            i,
        )
    });
    idx
}

/// Move `chat_id` to the front of its recency segment (pinned block
/// first, then unpinned) and stamp `now_ms`. Sidebar order is derived
/// from vec position (`sorted_chat_indices` sorts by index inside each
/// segment), so this move is exactly what the sidebar renders.
fn move_chat_to_front(chats: &mut Vec<ChatSession>, chat_id: &str, now_ms: u64) {
    let Some(pos) = chats.iter().position(|c| c.id == chat_id) else {
        return;
    };
    let mut chat = chats.remove(pos);
    chat.last_used_ms = now_ms;
    let insert_at = if chat.pinned {
        0
    } else {
        chats.iter().filter(|c| c.pinned).count()
    };
    chats.insert(insert_at.min(chats.len()), chat);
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
    use crate::ui_graph::GraphRole;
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
        let layout = ui_graph::layout_graph3_aligned(&entries);
        let slot = |id: &str| layout.agents.iter().find(|a| a.id == id).unwrap();
        let root = slot("main");
        let a = slot("a");
        let b = slot("b");
        assert_eq!(root.y, 0);
        assert!(a.y > root.y && b.y > root.y);
        assert_ne!(a.x + a.w / 2, b.x + b.w / 2);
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
        let layout = ui_graph::layout_graph3_aligned(&entries);
        assert_eq!(layout.groups.len(), 1);
        let b = &layout.groups[0];
        assert_eq!(b.member_ids.len(), 2);
        assert_eq!(b.lead_id, "lead");
        let lead_slot = layout.agents.iter().find(|a| a.id == "lead").unwrap();
        let (x, y) = (lead_slot.x + lead_slot.w / 2, lead_slot.y + lead_slot.h / 2);
        assert!(x >= b.rect.x && x < b.rect.x + b.rect.w);
        assert!(y >= b.rect.y && y < b.rect.y + b.rect.h);
    }

    #[test]
    fn resolve_typed_agent_ref_labels_and_raw() {
        let _home = test_home();
        let mut reg = Registry::default();
        reg.agents
            .insert("main".into(), make_agent("main", 0, None));
        let mut lead = make_agent("lead", 1, Some("main"));
        lead.is_monitor = true;
        lead.job_group = Some("group-94".into());
        reg.agents.insert("lead".into(), lead);
        let mut peer = make_agent("peer1", 1, Some("main"));
        peer.job_group = Some("group-94".into());
        reg.agents.insert("peer1".into(), peer);
        reg.groups.insert(
            "group-94".into(),
            crate::agent::JobGroup {
                id: "group-94".into(),
                parent_agent: "main".into(),
                state: JobGroupState::Running,
                monitor: Some("lead".into()),
                peers: vec!["peer1".into()],
                task: "group task".into(),
                disjoint_paths: vec![],
                worktree_isolated: false,
                created_unix: 0,
            },
        );

        // Full label and unique short label resolve within the subtree.
        assert_eq!(
            resolve_typed_agent_ref(&reg, "main", "L1G1A1").as_deref(),
            Some("peer1")
        );
        assert_eq!(
            resolve_typed_agent_ref(&reg, "main", "A1").as_deref(),
            Some("peer1")
        );
        // Root label resolves too.
        assert_eq!(
            resolve_typed_agent_ref(&reg, "main", "L0G0A0").as_deref(),
            Some("main")
        );
        // Ambiguous short label (root A0 and lead A0) does not guess.
        assert!(resolve_typed_agent_ref(&reg, "main", "A0").is_none());
        // Exact raw id and unique raw prefix still work.
        assert_eq!(
            resolve_typed_agent_ref(&reg, "main", "peer1").as_deref(),
            Some("peer1")
        );
        assert_eq!(
            resolve_typed_agent_ref(&reg, "main", "pee").as_deref(),
            Some("peer1")
        );
        // Unknown / empty input resolves to nothing.
        assert!(resolve_typed_agent_ref(&reg, "main", "L9G9A9").is_none());
        assert!(resolve_typed_agent_ref(&reg, "main", "  ").is_none());
    }

    #[test]
    fn graph_toggle_key_mapping() {
        assert!(App::graph_toggle_key(KeyCode::Char('G'), KeyModifiers::ALT));
        assert!(App::graph_toggle_key(KeyCode::Char('g'), KeyModifiers::ALT));
        assert!(App::graph_toggle_key(
            KeyCode::Char('G'),
            KeyModifiers::CONTROL
        ));
        // Bare G/g never toggle: typing a sentence starting with "G"
        // must land in the input, not the graph view.
        assert!(!App::graph_toggle_key(
            KeyCode::Char('G'),
            KeyModifiers::NONE
        ));
        assert!(!App::graph_toggle_key(
            KeyCode::Char('g'),
            KeyModifiers::NONE
        ));
        assert!(!App::graph_toggle_key(
            KeyCode::Char('x'),
            KeyModifiers::ALT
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
            cwd: String::new(),
            last_used_ms: 0,
            turn_started_ms: 0,
            live_tool: None,
            live_done_tools: Vec::new(),
            live_reasoning: String::new(),
            last_delta_ms: 0,
            live_expanded: false,
            title_attempted: false,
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
        assert_eq!(
            sorted_chat_id(&chats, 1, std::path::Path::new("/proj")).as_deref(),
            Some("b")
        );
        assert_eq!(
            sorted_chat_id(&chats, 2, std::path::Path::new("/proj")).as_deref(),
            Some("a")
        );
        assert_eq!(
            sorted_chat_id(&chats, 3, std::path::Path::new("/proj")).as_deref(),
            Some("c")
        );
        assert_eq!(
            sorted_chat_id(&chats, 4, std::path::Path::new("/proj")),
            None
        );
        assert_eq!(
            sorted_chat_id(&chats, 0, std::path::Path::new("/proj")),
            None
        );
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
    fn input_model_line_includes_provider_and_effort() {
        let cfg = Config::default();
        assert_eq!(input_model_line(&cfg, "", "", "high"), "no provider · high");
        assert_eq!(
            input_model_line(&cfg, "", "gpt-4o-mini", "low"),
            "no provider · low"
        );
        assert_eq!(
            input_model_line(&cfg, "openai", "gpt-4o", "medium"),
            "gpt-4o · openai · medium"
        );
        assert_eq!(
            input_model_line(&cfg, "custom-x", "", "auto"),
            "— · custom-x · auto"
        );
    }

    #[test]
    fn per_row_retry_and_copy_index_mapping() {
        let msgs = vec![
            DisplayMsg::new("user", "first ask"),
            DisplayMsg::new("assistant", "first answer"),
            DisplayMsg::new("user", "second ask"),
            DisplayMsg::new("assistant", "second answer"),
        ];
        assert_eq!(retry_prompt_for(&msgs, 3).as_deref(), Some("second ask"));
        assert_eq!(retry_prompt_for(&msgs, 2).as_deref(), Some("second ask"));
        assert_eq!(retry_prompt_for(&msgs, 1).as_deref(), Some("first ask"));
        assert_eq!(retry_prompt_for(&msgs, 0).as_deref(), Some("first ask"));
        assert_eq!(retry_prompt_for(&[], 0), None);
        assert_eq!(copy_text_for(&msgs, 1).as_deref(), Some("first answer"));
        assert_eq!(copy_text_for(&msgs, 3).as_deref(), Some("second answer"));
        assert_eq!(copy_text_for(&msgs, 9), None);
    }

    #[test]
    fn paste_normalize_preserves_newlines() {
        assert_eq!(normalize_paste("a\r\nb\rc\n"), "a\nb\nc\n");
        assert_eq!(normalize_paste("a\u{7}b\tc"), "ab\tc");
        // Wrapped input hard-breaks on the preserved newline.
        let (lines, pos) = wrap_with_cursor(&normalize_paste("ab\ncd"), 3, 10);
        assert_eq!(lines, vec!["ab".to_string(), "cd".to_string()]);
        assert_eq!(pos, (1, 0));
    }

    #[test]
    fn thought_duration_and_clock_formatting() {
        assert_eq!(format_duration_ms(0), "0ms");
        assert_eq!(format_duration_ms(450), "450ms");
        assert_eq!(format_duration_ms(4_500), "4s");
        assert_eq!(format_duration_ms(65_000), "1m05s");
        assert_eq!(format_duration_ms(3_720_000), "1h02m");
        assert_eq!(format_clock_hms(0), None);
        let clock = format_clock_hms(1_700_000_000_000).expect("valid ts");
        assert_eq!(clock.len(), 8);
        assert_eq!(clock.as_bytes()[2], b':');
        assert_eq!(clock.as_bytes()[5], b':');
    }

    #[test]
    fn graph_double_click_requires_nearby_position() {
        assert!(within_two_cells((10, 10), (10, 10)));
        assert!(within_two_cells((10, 10), (12, 12)));
        assert!(within_two_cells((10, 10), (8, 9)));
        assert!(!within_two_cells((10, 10), (13, 10)));
        assert!(!within_two_cells((10, 10), (10, 7)));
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
    fn wrap_with_cursor_tracks_visual_cell() {
        let (lines, (row, col)) = wrap_with_cursor("hello world foo", 15, 11);
        assert_eq!(lines, vec!["hello world".to_string(), "foo".to_string()]);
        assert_eq!((row, col), (1, 3));
        let (_, at_start) = wrap_with_cursor("hello world foo", 0, 11);
        assert_eq!(at_start, (0, 0));
        let (_, at_foo) = wrap_with_cursor("hello world foo", 12, 11);
        assert_eq!(at_foo, (1, 0));
        // Hard-split long token.
        let (lines, pos) = wrap_with_cursor("abcdefghij", 7, 4);
        assert_eq!(lines.len(), 3);
        assert_eq!(pos, (1, 3));
        // Explicit newline.
        let (lines, pos) = wrap_with_cursor("ab\ncd", 3, 10);
        assert_eq!(lines, vec!["ab".to_string(), "cd".to_string()]);
        assert_eq!(pos, (1, 0));
        // Empty input is one empty line at the origin.
        let (lines, pos) = wrap_with_cursor("", 0, 10);
        assert_eq!(lines, vec![String::new()]);
        assert_eq!(pos, (0, 0));
    }

    #[test]
    fn char_index_for_cell_inverts_wrap_cursor() {
        assert_eq!(char_index_for_cell("hello world foo", 11, 0, 0), 0);
        assert_eq!(char_index_for_cell("hello world foo", 11, 1, 2), 14);
        assert_eq!(char_index_for_cell("hello world foo", 11, 1, 99), 15);
        assert_eq!(input_box_height(1), 4);
        assert_eq!(input_box_height(0), 3);
        assert_eq!(input_box_height(20), 9);
    }

    #[test]
    fn humanize_error_extracts_provider_message() {
        let raw = "provider HTTP 429: {\"error\":{\"message\":\"Rate limit exceeded\"}}";
        let h = humanize_error(raw);
        assert_eq!(h, "Provider 429: Rate limit exceeded — retry shortly");
        assert!(!h.contains('{'));
        let raw500 = "provider HTTP 500: {\"error\":{\"message\":\"Model overloaded\"}}";
        assert_eq!(humanize_error(raw500), "Provider 500: Model overloaded");
        assert_eq!(humanize_error("boom"), "boom");
        assert_eq!(
            humanize_error("provider HTTP 503: Service Unavailable"),
            "Provider 503"
        );
    }

    #[test]
    fn tool_rows_synthesised_from_history() {
        let hist = vec![
            ChatMessage {
                role: "assistant".into(),
                content: "let me look".into(),
                tool_calls: vec![crate::provider::ToolCall {
                    id: "c1".into(),
                    name: "shell".into(),
                    arguments: serde_json::json!({"command": "ls -la", "reason": "check"}),
                }],
                tool_call_id: None,
            },
            ChatMessage::tool_result("c1", "file1\nfile2"),
            ChatMessage::assistant("done"),
        ];
        let rows = tool_rows_from_history(&hist);
        // No per-step Thought row: the TurnDone handler synthesises ONE
        // Thought per user turn. Only the tool row comes from history.
        assert_eq!(rows.len(), 1);
        assert!(!rows[0].thought);
        assert_eq!(rows[0].tool_name, "shell");
        assert_eq!(rows[0].tool_cmd, "ls -la");
        assert!(rows[0].tool_out.contains("file2"));
        assert!(rows[0].text.starts_with("↳ shell: ls -la · file1"));
    }

    #[test]
    fn visible_chats_filter_by_cwd() {
        let mut a = mk("a", false);
        a.cwd = "/proj".into();
        let mut b = mk("b", false);
        b.cwd = "/elsewhere".into();
        let chats = vec![a, b];
        let vis = visible_chat_indices(&chats, std::path::Path::new("/proj"));
        assert_eq!(vis, vec![0]);
        assert_eq!(
            sorted_chat_id(&chats, 1, std::path::Path::new("/elsewhere")).as_deref(),
            Some("b")
        );
    }

    #[test]
    fn reorder_chat_respects_pinned_segments() {
        let mut chats = vec![
            mk("p", true),
            mk("a", false),
            mk("b", false),
            mk("c", false),
        ];
        reorder_chat(&mut chats, "c", Some("a"));
        let ids: Vec<&str> = chats.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids, vec!["p", "c", "a", "b"]);
        // Pinned chat dragged onto a recent clamps back to the pinned block.
        reorder_chat(&mut chats, "p", Some("b"));
        let ids: Vec<&str> = chats.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids[0], "p");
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
    fn stage_dot_spins_only_in_progress() {
        // TUI spin gating is Running-only: SleepingMonitor maps to
        // "in progress" in stage_of for labels but reads INACTIVE here.
        for status in [
            AgentStatus::Running,
            AgentStatus::SleepingMonitor,
            AgentStatus::Completed,
            AgentStatus::Stopped,
            AgentStatus::Killed,
            AgentStatus::Paused,
            AgentStatus::Archived,
        ] {
            let (glyph, _style) = status_stage_dot(status, 12);
            assert_eq!(is_spinning_status(status), status == AgentStatus::Running);
            if status == AgentStatus::Running {
                assert_eq!(glyph, spin_glyph(12), "{status:?} must spin");
                // And it must actually rotate across ticks.
                assert_ne!(
                    status_stage_dot(status, 12).0,
                    status_stage_dot(status, 14).0,
                    "{status:?} glyph must rotate"
                );
            } else {
                // Static glyphs are tick-invariant (note: spin_glyph(12)
                // legitimately equals "◌", so rotation is the real check).
                assert_eq!(
                    status_stage_dot(status, 12).0,
                    status_stage_dot(status, 14).0,
                    "{status:?} must not spin (glyph must be tick-invariant)"
                );
            }
        }
        assert_eq!(status_stage_dot(AgentStatus::Completed, 0).0, "●");
        assert_eq!(status_stage_dot(AgentStatus::Stopped, 0).0, "●");
        assert_eq!(status_stage_dot(AgentStatus::Killed, 0).0, "●");
        assert_eq!(status_stage_dot(AgentStatus::Paused, 0).0, "◌");
        assert_eq!(status_stage_dot(AgentStatus::SleepingMonitor, 0).0, "◌");
        assert_eq!(status_stage_dot(AgentStatus::Archived, 0).0, "◌");
    }

    #[test]
    fn delta_marker_parsing() {
        assert_eq!(
            parse_delta_marker("\u{1}REASON:thinking hard"),
            DeltaMarker::Reasoning("thinking hard".to_string())
        );
        assert_eq!(
            parse_delta_marker("\u{1}TOOL:shell:ls -la"),
            DeltaMarker::ToolStart {
                name: "shell".to_string(),
                summary: "ls -la".to_string()
            }
        );
        assert_eq!(
            parse_delta_marker("\u{1}TOOL:shell:"),
            DeltaMarker::ToolStart {
                name: "shell".to_string(),
                summary: String::new()
            }
        );
        assert_eq!(
            parse_delta_marker("\u{2}TOOL:grep:error"),
            DeltaMarker::ToolDone {
                name: "grep".to_string(),
                status: "error".to_string()
            }
        );
        assert_eq!(parse_delta_marker("plain streamed text"), DeltaMarker::Text);
        assert_eq!(parse_delta_marker(""), DeltaMarker::Text);
        // Summary may itself contain colons (split on the first only).
        assert_eq!(
            parse_delta_marker("\u{1}TOOL:board_send:board->x7: hi: there"),
            DeltaMarker::ToolStart {
                name: "board_send".to_string(),
                summary: "board->x7: hi: there".to_string()
            }
        );
    }

    #[test]
    fn wheel_scroll_moves_toward_latest_on_down() {
        // scroll = offset-from-bottom: down decreases, up increases.
        assert_eq!(scroll_after_wheel(10, true), 8);
        assert_eq!(scroll_after_wheel(10, false), 12);
        assert_eq!(scroll_after_wheel(0, true), 0);
        assert_eq!(scroll_after_wheel(1, true), 0);
        assert_eq!(scroll_after_wheel(u16::MAX, false), u16::MAX);
        assert!(!show_latest_chip(0));
        assert!(show_latest_chip(1));
        assert!(show_latest_chip(42));
    }

    #[test]
    fn sidebar_scroll_clamps_to_window() {
        assert_eq!(sidebar_scroll_clamp(0, 10, 5), 0);
        assert_eq!(sidebar_scroll_clamp(3, 10, 5), 3);
        assert_eq!(sidebar_scroll_clamp(9, 10, 5), 5);
        assert_eq!(sidebar_scroll_clamp(9, 3, 5), 0);
        assert_eq!(sidebar_scroll_clamp(9, 0, 5), 0);
    }

    #[test]
    fn wheel_down_moves_top_line_toward_latest() {
        // End-to-end direction: wheel down decreases the offset-from-
        // bottom, which increases the first visible line toward max.
        let top = |scroll: u16| message_top_line(100, 20, scroll);
        assert_eq!(top(0), 80);
        assert_eq!(top(scroll_after_wheel(0, true)), 80); // clamped at latest
        assert_eq!(top(scroll_after_wheel(10, true)), top(8));
        assert!(top(scroll_after_wheel(10, true)) > top(10));
        assert!(top(scroll_after_wheel(10, false)) < top(10));
        assert_eq!(sidebar_scroll_after_wheel(4, true), 6);
        assert_eq!(sidebar_scroll_after_wheel(4, false), 2);
        assert_eq!(sidebar_scroll_after_wheel(0, false), 0);
    }

    #[test]
    fn chat_gutter_rules() {
        // Running wins over unread and rotates with the tick.
        let (g0, s0) = chat_gutter(true, false, 0);
        assert_eq!(g0, spin_glyph(0));
        assert_eq!(s0.fg, Some(Palette::warn()));
        assert_ne!(chat_gutter(true, true, 0).0, chat_gutter(true, true, 2).0);
        assert_eq!(chat_gutter(true, true, 0).0, spin_glyph(0));
        // Idle + unread: green success dot, tick-invariant.
        let (g, s) = chat_gutter(false, true, 0);
        assert_eq!(g, "●");
        assert_eq!(s.fg, Some(Palette::success()));
        assert_eq!(chat_gutter(false, true, 0).0, chat_gutter(false, true, 9).0);
        // Idle + read: blank gutter (no dot at all).
        assert_eq!(chat_gutter(false, false, 0).0, " ");
        assert_eq!(chat_gutter(false, false, 7).0, " ");
    }

    #[test]
    fn graph_wheel_down_matches_drag_down() {
        // screen_pos subtracts offset; drag down does offset -= dy, so
        // wheel down must decrease offset.y (content follows down).
        assert_eq!(graph_offset_after_wheel((10, 20), true), (10, 18));
        assert_eq!(graph_offset_after_wheel((10, 20), false), (10, 22));
        assert_eq!(graph_offset_after_wheel((0, 0), true), (0, -2));
    }

    #[test]
    fn delta_segments_strip_markers_in_order() {
        assert_eq!(
            delta_segments("plain"),
            vec![DeltaSeg::Text("plain".into())]
        );
        assert_eq!(delta_segments(""), Vec::<DeltaSeg>::new());
        let segs =
            delta_segments("hi\u{1}REASON:think hard\u{1}TOOL:shell:ls -la\u{2}TOOL:shell:done");
        assert_eq!(
            segs,
            vec![
                DeltaSeg::Text("hi".into()),
                DeltaSeg::Reasoning("think hard".into()),
                DeltaSeg::ToolStart {
                    name: "shell".into(),
                    summary: "ls -la".into()
                },
                DeltaSeg::ToolDone {
                    name: "shell".into(),
                    status: "done".into()
                },
            ]
        );
    }

    #[test]
    fn synthesise_turn_order_thought_tools_assistant() {
        let mut tool = DisplayMsg::new("tool", "↳ shell: ls");
        tool.tool_name = "shell".into();
        tool.tool_cmd = "ls".into();
        let assistant = DisplayMsg::new("assistant", "done\nsecond line");
        let out = synthesise_turn_messages(vec![tool], Some(assistant), "because".into());
        assert_eq!(out.len(), 3);
        assert!(out[0].thought, "first row must be the Thought row");
        // Summary is the reasoning's first line; the assistant's first
        // line ("done") belongs to the answer row, never the Thought.
        assert_eq!(out[0].text, "because");
        assert_eq!(out[0].tool_out, "because");
        assert_eq!(out[1].role, "tool");
        assert_eq!(out[2].role, "assistant");
        assert!(!out[2].thought);

        // Tool-only turn: Thought summary falls back to called tools.
        let mut tool2 = DisplayMsg::new("tool", "↳ grep: x");
        tool2.tool_name = "grep".into();
        let out2 = synthesise_turn_messages(vec![tool2], None, String::new());
        assert_eq!(out2.len(), 2);
        assert!(out2[0].thought);
        assert_eq!(out2[0].text, "called grep");
        assert_eq!(out2[1].role, "tool");
    }

    #[test]
    fn patch_live_refreshes_animation_without_rebuild() {
        // Cache built at tick 0; patching at a later tick must advance
        // spin glyphs + Thinking seconds and leave stable lines alone.
        let mut cache = MsgCache {
            key: MsgCacheKey {
                chat_id: String::new(),
                msg_count: 0,
                last_lens: 0,
                streaming_len: 0,
                width: 0,
                msg_version: 0,
                delegate_running: false,
                board_running: false,
                pending_key: String::new(),
                live_tool_key: String::new(),
                live_done_key: String::new(),
                live_reasoning_len: 0,
                live_expanded: false,
                expanded_hash: 0,
            },
            lines: vec![],
            assistant_actions: vec![],
            ranges: vec![],
            spin_lines: vec![0],
            total_lines: 3,
            viewport_h: 10,
            top_line: 0,
            area_x: 0,
            area_y: 0,
            live_thinking_line: Some(1),
            live_spin_line: Some(2),
            live_spin: Some(("shell".into(), "ls".into())),
        };
        let mut lines = vec![
            Line::from(vec![Span::raw(spin_glyph(0)), Span::raw(" tool")]),
            thinking_row(3, 20),
            live_tool_spin_line("shell", "ls", 0, 20),
        ];
        cache.lines = lines.clone();
        cache.patch_live(&mut lines, 2, Some(9), 20);
        assert_eq!(lines[0].spans[0].content.as_ref(), spin_glyph(2));
        assert_eq!(lines[0].spans[1].content.as_ref(), " tool");
        assert!(
            lines[1].spans[0].content.contains("9s"),
            "thinking secs patched: {:?}",
            lines[1].spans[0].content
        );
        assert_eq!(lines[2].spans[0].content.as_ref(), spin_glyph(2));
        assert!(lines[2].spans[1].content.contains("shell: ls"));
        // No live rows -> patch is a no-op (idle frames stay free).
        cache.spin_lines.clear();
        cache.live_thinking_line = None;
        cache.live_spin_line = None;
        let before = lines.clone();
        cache.patch_live(&mut lines, 4, None, 20);
        assert_eq!(lines.len(), before.len());
        assert_eq!(lines[0].spans[0].content, before[0].spans[0].content);
    }

    #[test]
    fn expanded_hash_tracks_expanded_set() {
        let mut a = DisplayMsg::new("tool", "x");
        let b = DisplayMsg::new("user", "y");
        let base = expanded_hash(&[a.clone(), b.clone()]);
        assert_eq!(base, expanded_hash(&[a.clone(), b.clone()]));
        a.expanded = true;
        assert_ne!(base, expanded_hash(&[a, b]));
    }

    #[test]
    fn sidebar_order_uses_last_used_descending() {
        let mut a = mk("a", false);
        a.last_used_ms = 100;
        let mut b = mk("b", false);
        b.last_used_ms = 300;
        let mut c = mk("c", false);
        c.last_used_ms = 200;
        let mut p = mk("p", true);
        p.last_used_ms = 1;
        let chats = vec![a, b, c, p];
        let order = sorted_chat_indices(&chats);
        let ids: Vec<&str> = order.iter().map(|&i| chats[i].id.as_str()).collect();
        // Pinned first regardless of recency, then recents by last_used.
        assert_eq!(ids, vec!["p", "b", "c", "a"]);
    }

    #[test]
    fn reorder_stamps_last_used_descending() {
        let mut chats = vec![mk("a", false), mk("b", false), mk("c", false)];
        reorder_chat(&mut chats, "c", Some("a"));
        let ids: Vec<&str> = chats.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids, vec!["c", "a", "b"]);
        // Stamps descend along the vec so the manual order survives the
        // last-used sort.
        assert!(chats[0].last_used_ms > chats[1].last_used_ms);
        assert!(chats[1].last_used_ms > chats[2].last_used_ms);
        let order = sorted_chat_indices(&chats);
        let sorted_ids: Vec<&str> = order.iter().map(|&i| chats[i].id.as_str()).collect();
        assert_eq!(sorted_ids, vec!["c", "a", "b"]);
    }

    #[test]
    fn touch_moves_to_front_of_segment_only() {
        let mut chats = vec![
            mk("p", true),
            mk("a", false),
            mk("b", false),
            mk("c", false),
        ];
        move_chat_to_front(&mut chats, "c", 42);
        let ids: Vec<&str> = chats.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids, vec!["p", "c", "a", "b"]);
        assert_eq!(chats[1].last_used_ms, 42);
        // Sidebar order derives from vec position: c leads recents.
        let order = sorted_chat_indices(&chats);
        assert_eq!(order[1], 1);
        move_chat_to_front(&mut chats, "p", 43);
        assert_eq!(chats[0].id, "p");
        // Unknown id is a no-op.
        move_chat_to_front(&mut chats, "nope", 44);
        assert_eq!(chats.len(), 4);
    }

    #[test]
    fn first_exec_window_from_cells() {
        let cell = |exec_id: u64, created_unix: u64| crate::notebook::Cell {
            created_ms: 0,
            exec_id,
            kind: "tool".into(),
            tool: "shell".into(),
            reason: None,
            command_summary: "ls".into(),
            output_preview: String::new(),
            footnotes: vec![],
            created_unix,
        };
        let cells = vec![cell(3, 100), cell(7, 200), cell(9, 300)];
        assert_eq!(first_exec_in_cells(&cells, 150_000), Some(7));
        assert_eq!(first_exec_in_cells(&cells, 300_000), Some(9));
        assert_eq!(first_exec_in_cells(&cells, 400_000), None);
        assert_eq!(first_exec_in_cells(&cells, 0), None);
    }

    #[test]
    fn markdown_inline_bold_and_code_spans() {
        let base = theme::body();
        let spans = md_inline_spans("a **bold** b `code` c", base);
        let bold = spans.iter().find(|(t, _)| t == "bold").expect("bold span");
        assert!(
            bold.1.add_modifier.contains(Modifier::BOLD)
                || bold.1 == base.add_modifier(Modifier::BOLD)
        );
        // Modifier check via Debug-free comparison: bold span differs from base.
        assert_ne!(bold.1, base);
        let code = spans.iter().find(|(t, _)| t == "code").expect("code span");
        assert_eq!(code.1.bg, Some(Palette::surface_alt()));
        // Unmatched markers stay literal.
        let plain = md_inline_spans("a **unclosed", base);
        let joined: String = plain
            .iter()
            .map(|(t, _)| t.clone())
            .collect::<Vec<_>>()
            .join("");
        assert_eq!(joined, "a **unclosed");
    }

    #[test]
    fn markdown_headings_bullets_and_fences() {
        let lines = md_render_lines("# Title\n- item one\n```\nraw code\n```\nplain", 40);
        let text: Vec<String> = lines
            .iter()
            .map(|l| {
                l.spans
                    .iter()
                    .map(|s| s.content.clone().into_owned())
                    .collect::<String>()
            })
            .collect();
        assert!(text.iter().any(|l| l.contains("Title")));
        assert!(text.iter().any(|l| l.contains("• item one")));
        assert!(text.iter().any(|l| l.contains("raw code")));
        assert!(!text.iter().any(|l| l.contains("```")));
    }

    #[test]
    fn synth_rows_from_cells_shapes() {
        let cells = vec![
            crate::notebook::Cell {
                exec_id: 1,
                kind: "tool".into(),
                tool: "shell".into(),
                reason: None,
                command_summary: "ls -la".into(),
                output_preview: "total 0\nfile".into(),
                footnotes: vec![],
                created_unix: 10,
                created_ms: 0,
            },
            crate::notebook::Cell {
                exec_id: 2,
                kind: "note".into(),
                tool: "edit_note".into(),
                reason: None,
                command_summary: "remembered this".into(),
                output_preview: String::new(),
                footnotes: vec!["fn".into()],
                created_unix: 11,
                created_ms: 0,
            },
        ];
        let rows = synth_rows_from_cells(&cells);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].tool_name, "shell");
        assert_eq!(rows[0].tool_cmd, "ls -la");
        assert!(rows[0].tool_out.contains("file"));
        assert!(rows[1].thought);
        assert!(rows[1].text.contains("fn"));
    }

    #[test]
    fn pending_tool_call_finds_dangling_call() {
        let hist = vec![ChatMessage {
            role: "assistant".into(),
            content: String::new(),
            tool_calls: vec![crate::provider::ToolCall {
                id: "c9".into(),
                name: "grep".into(),
                arguments: serde_json::json!({"pattern": "TODO", "reason": "scan"}),
            }],
            tool_call_id: None,
        }];
        let p = pending_tool_call(&hist).expect("dangling");
        assert_eq!(p.0, "grep");
        let done = vec![hist[0].clone(), ChatMessage::tool_result("c9", "hits")];
        assert_eq!(pending_tool_call(&done), None);
    }

    #[test]
    fn price_label_two_sides_and_kinds() {
        let base = ModelInfo {
            id: "m".into(),
            name: "m".into(),
            provider: "p".into(),
            context_length: None,
            max_output: None,
            prompt_price: Some(1.5),
            completion_price: Some(4.0),
            price_kind: PriceKind::Fixed,
            description: String::new(),
            deprecated: false,
        };
        assert_eq!(price_label(&base), "in $1.50/M · out $4.00/M");
        let free = ModelInfo {
            price_kind: PriceKind::Free,
            ..base.clone()
        };
        assert_eq!(price_label(&free), "in Free · out Free");
        let dynm = ModelInfo {
            price_kind: PriceKind::Dynamic,
            ..base.clone()
        };
        assert_eq!(price_label(&dynm), "in Dynamic · out Dynamic");
        let unk = ModelInfo {
            price_kind: PriceKind::Unknown,
            ..base
        };
        assert_eq!(price_label(&unk), "in — · out —");
    }

    #[test]
    fn ctx_label_and_marquee() {
        let label = ctx_label(500_000, 1_000_000);
        assert!(label.starts_with("ctx "), "{label}");
        assert!(label.contains("/"), "{label}");
        assert!(label.ends_with("(50%)"), "{label}");
        let s = marquee_slice("abcdefghij", 4, 0);
        assert_eq!(s, "abcd");
        let later = marquee_slice("abcdefghij", 4, 30);
        assert_eq!(later.chars().count(), 4);
        assert_ne!(later, s);
        assert_eq!(marquee_slice("short", 10, 99), "short");
    }

    #[test]
    fn generated_title_cleaning() {
        assert_eq!(
            clean_generated_title("\"Fix the Login Bug\"\nextra"),
            "Fix the Login Bug"
        );
        assert_eq!(clean_generated_title("\n\n  Spaces  \n"), "Spaces");
        assert_eq!(clean_generated_title("   "), "");
        assert!(clean_generated_title(&"x".repeat(80)).chars().count() <= 60);
    }
}
