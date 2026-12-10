//! dsh-style session event log: append-only generations, model-visible
//! projections, fork, todos, and session-query tools.
//!
//! This complements (never replaces) the notebook in `crate::notebook`:
//! the notebook keeps the immutable raw tool-output log, while this module
//! owns the ordered session event stream from which model-visible messages
//! are derived.
//!
//! On-disk layout (per agent, under a caller-supplied base dir):
//! - `session.v<N>.jsonl` — generation N, one JSON [`Envelope`] per line.
//! - `session.jsonl` — legacy v0 bare events (no envelope), migrated on load.
//!
//! Migrations are a pure `Value -> Value` chain in [`migrate_lines`];
//! a generation newer than [`CURRENT_FORMAT_VERSION`] is refused, never
//! guessed. [`SessionLog::publish_successor`] writes the current format
//! via tmp+rename/link and never overwrites a committed generation.
//!
//! Integration (main thread): add `mod session;`, register
//! [`tool_definitions`] with the dispatcher (enforcing `reason` for the
//! names in [`REASON_TOOLS`]), and bridge [`execute`] from the tool
//! dispatcher for names it does not handle itself.

use crate::provider::{ChatMessage, ToolDef};
use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// Current on-disk session format version (`session.v4.jsonl`).
pub const CURRENT_FORMAT_VERSION: u32 = 4;

/// One session event. Serialized as `{"type": "snake_case", ...fields}`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SessionEvent {
    TurnStart,
    TurnEnd {
        reason: String,
    },
    StepStart,
    StepEnd,
    SystemMessage {
        text: String,
        #[serde(default)]
        replace: Option<(usize, usize)>,
    },
    DeveloperMessage {
        text: String,
    },
    UserMessage {
        text: String,
    },
    AssistantMessage {
        text: String,
        #[serde(default)]
        tool_calls: Vec<crate::provider::ToolCall>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stream: Option<String>,
    },
    AssistantAttempt {
        text: String,
        error: String,
    },
    ToolCall {
        id: String,
        name: String,
        arguments: Value,
    },
    ToolResult {
        id: String,
        output: String,
    },
    RequestHeader {
        model: String,
        provider: String,
        reason: String,
    },
    RequestContext {
        model: String,
        context_window: usize,
    },
    SessionEndSeed {
        inherited: bool,
    },
    LogOnly {
        kind: String,
        #[serde(default)]
        payload: Value,
        #[serde(default)]
        ignorable: bool,
    },
}

/// Sequenced, timestamped wrapper around a [`SessionEvent`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Envelope {
    #[serde(default)]
    pub seq: u64,
    #[serde(default)]
    pub time_ms: u64,
    #[serde(default)]
    pub ignorable: bool,
    pub event: SessionEvent,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn agent_dir(base_dir: &Path, agent_id: &str) -> PathBuf {
    base_dir.join(agent_id)
}

fn generation_path(dir: &Path, version: u32) -> PathBuf {
    dir.join(format!("session.v{version}.jsonl"))
}

fn parse_generation_name(name: &str) -> Option<u32> {
    name.strip_prefix("session.v")?
        .strip_suffix(".jsonl")?
        .parse()
        .ok()
}

/// List `(version, path)` for every session generation in `dir`, sorted by
/// version ascending. The legacy bare `session.jsonl` counts as version 0.
pub fn list_generations(dir: &Path) -> Vec<(u32, PathBuf)> {
    let mut out: Vec<(u32, PathBuf)> = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else {
        return out;
    };
    for entry in rd {
        let Ok(entry) = entry else { continue };
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name == "session.jsonl" {
            out.push((0, path));
        } else if let Some(v) = parse_generation_name(&name) {
            out.push((v, path));
        }
    }
    out.sort_by_key(|(v, _)| *v);
    out
}

/// Event sub-object of an envelope value, or the value itself when bare.
fn event_object_mut(v: &mut Value) -> Option<&mut Map<String, Value>> {
    let Value::Object(map) = v else {
        return None;
    };
    if map.contains_key("event") {
        map.get_mut("event")?.as_object_mut()
    } else {
        Some(map)
    }
}

/// v0 -> v1: wrap a bare event (`{"type": ...}`) in a canonical envelope.
fn m_v0_wrap(v: Value, idx: usize) -> Value {
    if !v.is_object() || v.get("seq").is_some() || v.get("event").is_some() {
        return v;
    }
    let ignorable = if v.get("type").and_then(|t| t.as_str()) == Some("log_only") {
        v.get("ignorable")
            .and_then(|x| x.as_bool())
            .unwrap_or(false)
    } else {
        false
    };
    json!({
        "seq": idx as u64,
        "time_ms": 0,
        "ignorable": ignorable,
        "event": v,
    })
}

/// v1 -> v2: `AssistantMessage` gains `stream` (renaming legacy
/// `stream_text` when present) and a `tool_calls` default.
fn m_v1_ensure_assistant_defaults(mut v: Value) -> Value {
    if let Some(ev) = event_object_mut(&mut v) {
        if ev.get("type").and_then(|t| t.as_str()) == Some("assistant_message") {
            if ev.contains_key("stream") {
                ev.remove("stream_text");
            } else if let Some(st) = ev.remove("stream_text") {
                ev.insert("stream".to_string(), st);
            } else {
                ev.insert("stream".to_string(), Value::Null);
            }
            if !ev.contains_key("tool_calls") {
                ev.insert("tool_calls".to_string(), json!([]));
            }
            if !ev.contains_key("text") {
                ev.insert("text".to_string(), json!(""));
            }
        }
    }
    v
}

/// v2 -> v3: ensure canonical envelope fields (`seq`, `time_ms`,
/// `ignorable`) exist, wrapping bare events if any slipped through.
fn m_v2_ensure_envelope(mut v: Value, idx: usize) -> Value {
    if !v.is_object() {
        return v;
    }
    if v.get("event").is_none() {
        return m_v0_wrap(v, idx);
    }
    let event_ignorable = v
        .get("event")
        .and_then(|e| e.get("ignorable"))
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    if let Some(map) = v.as_object_mut() {
        map.entry("seq".to_string()).or_insert(json!(idx as u64));
        map.entry("time_ms".to_string()).or_insert(json!(0));
        map.entry("ignorable".to_string())
            .or_insert(json!(event_ignorable));
    }
    v
}

/// v3 -> v4: identity, plus tool-result variant name normalization
/// (legacy aliases collapse onto the canonical `tool_result` tag).
fn m_v3_normalize(mut v: Value) -> Value {
    if let Some(ev) = event_object_mut(&mut v) {
        let normalized = match ev.get("type").and_then(|t| t.as_str()) {
            Some("tool_results") | Some("tool_call_result") | Some("tool-result") => {
                Some("tool_result")
            }
            _ => None,
        };
        if let Some(name) = normalized {
            ev.insert("type".to_string(), json!(name));
        }
    }
    v
}

/// Migrate JSONL `lines` from `version` to [`CURRENT_FORMAT_VERSION`],
/// applying each step of the chain in order. Pure `Value -> Value`
/// transforms; corrupt (unparseable) lines are skipped with a warning.
/// A version newer than supported is refused with an error.
pub fn migrate_lines(version: u32, lines: Vec<String>) -> Result<Vec<String>> {
    if version > CURRENT_FORMAT_VERSION {
        return Err(anyhow!(
            "session format v{version} is newer than supported v{CURRENT_FORMAT_VERSION}; refusing migration"
        ));
    }
    let mut values: Vec<Value> = Vec::new();
    for line in &lines {
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<Value>(line) {
            Ok(v) => values.push(v),
            Err(e) => {
                crate::elog!("[session] WARNING: skipping corrupt line during migration: {e}")
            }
        }
    }
    if version == 0 {
        values = values
            .into_iter()
            .enumerate()
            .map(|(i, v)| m_v0_wrap(v, i))
            .collect();
    }
    if version <= 1 {
        values = values
            .into_iter()
            .map(m_v1_ensure_assistant_defaults)
            .collect();
    }
    if version <= 2 {
        values = values
            .into_iter()
            .enumerate()
            .map(|(i, v)| m_v2_ensure_envelope(v, i))
            .collect();
    }
    if version <= 3 {
        values = values.into_iter().map(m_v3_normalize).collect();
    }
    Ok(values.into_iter().map(|v| v.to_string()).collect())
}

fn envelope_ignorable(event: &SessionEvent) -> bool {
    match event {
        SessionEvent::LogOnly { ignorable, .. } => *ignorable,
        _ => false,
    }
}

/// Append-only session event log for one agent.
pub struct SessionLog {
    pub agent_id: String,
    dir: PathBuf,
    pub events: Vec<Envelope>,
}

impl SessionLog {
    /// Open the highest generation present in `<base_dir>/<agent_id>/`
    /// (migrating it in memory to the current format; the file itself is
    /// never rewritten). Accepts legacy v0 bare `session.jsonl`. Corrupt
    /// lines are skipped with a warning. Missing dir/files yield an
    /// empty log.
    pub fn open(agent_id: &str, base_dir: &Path) -> Result<Self> {
        let dir = agent_dir(base_dir, agent_id);
        std::fs::create_dir_all(&dir)?;
        let gens = list_generations(&dir);
        let mut events: Vec<Envelope> = Vec::new();
        if let Some((version, path)) = gens.last() {
            let text = std::fs::read_to_string(path).unwrap_or_default();
            let lines: Vec<String> = text.lines().map(|s| s.to_string()).collect();
            let migrated = migrate_lines(*version, lines)?;
            for (idx, line) in migrated.into_iter().enumerate() {
                match serde_json::from_str::<Envelope>(&line) {
                    Ok(env) => events.push(env),
                    Err(e) => {
                        // Last resort: a bare event that migration left
                        // unwrapped (e.g. hand-edited v4 file).
                        match serde_json::from_str::<SessionEvent>(&line) {
                            Ok(event) => {
                                let ignorable = envelope_ignorable(&event);
                                events.push(Envelope {
                                    seq: idx as u64,
                                    time_ms: 0,
                                    ignorable,
                                    event,
                                });
                            }
                            Err(_) => crate::elog!(
                                "[session] WARNING: skipping corrupt line {} in {}: {e}",
                                idx,
                                path.display()
                            ),
                        }
                    }
                }
            }
        }
        Ok(Self {
            agent_id: agent_id.to_string(),
            dir,
            events,
        })
    }

    /// Create a fresh (empty) log handle for `agent_id`, making the agent
    /// directory if needed. Existing generation files are never truncated
    /// (use [`SessionLog::open`] to resume one).
    pub fn create(agent_id: &str, base_dir: &Path) -> Result<Self> {
        let dir = agent_dir(base_dir, agent_id);
        std::fs::create_dir_all(&dir)?;
        Ok(Self {
            agent_id: agent_id.to_string(),
            dir,
            events: Vec::new(),
        })
    }

    /// Directory holding this agent's session generations.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// File new events append to: the highest existing generation, or
    /// `session.v4.jsonl` when none exists yet. Appending to the highest
    /// existing generation keeps a single authoritative stream until
    /// [`SessionLog::publish_successor`] commits a v4 successor.
    fn append_path(&self) -> PathBuf {
        list_generations(&self.dir)
            .last()
            .map(|(_, p)| p.clone())
            .unwrap_or_else(|| generation_path(&self.dir, CURRENT_FORMAT_VERSION))
    }

    /// Append `event` with the next sequence number, persisting it as one
    /// JSON line. Returns the assigned `seq`.
    pub fn append(&mut self, event: SessionEvent) -> u64 {
        let ignorable = envelope_ignorable(&event);
        let env = Envelope {
            seq: self.events.len() as u64,
            time_ms: now_ms(),
            ignorable,
            event,
        };
        let seq = env.seq;
        match serde_json::to_string(&env) {
            Ok(line) => {
                let path = self.append_path();
                match OpenOptions::new().create(true).append(true).open(&path) {
                    Ok(mut f) => {
                        if let Err(e) = writeln!(f, "{line}") {
                            crate::elog!(
                                "[session] WARNING: append failed for {} (seq {seq}): {e}",
                                self.agent_id
                            );
                        }
                    }
                    Err(e) => crate::elog!(
                        "[session] WARNING: append open failed for {} (seq {seq}): {e}",
                        self.agent_id
                    ),
                }
            }
            Err(e) => crate::elog!("[session] WARNING: serialize failed (seq {seq}): {e}"),
        }
        self.events.push(env);
        seq
    }

    /// Fold events into model-visible messages. System segments
    /// accumulate (with splice-replace) and become a single system
    /// message at node 0; standalone `ToolCall` events accumulate into a
    /// pending assistant message flushed by the next `ToolResult` or
    /// other visible event. Attempts, headers, log-only events, and
    /// turn/step markers are not model-visible.
    pub fn derive_messages(&self) -> Vec<ChatMessage> {
        fold_messages(&self.events)
    }

    /// Fork this log at `at_seq` (inclusive) into `child_id` under
    /// `base_dir`: prefix events are renumbered `0..`, a synthetic
    /// `TurnEnd{reason:"fork-seed"}` closes any turn left open by the
    /// prefix, and `SessionEndSeed{inherited:true}` marks the seed.
    /// Written with `create_new` — an existing child v4 generation is an
    /// error, never an overwrite. Returns the child log loaded from disk.
    pub fn fork(&self, at_seq: usize, child_id: &str, base_dir: &Path) -> Result<SessionLog> {
        if self.events.is_empty() {
            return Err(anyhow!("cannot fork empty session {}", self.agent_id));
        }
        let end = at_seq.min(self.events.len() - 1);
        let mut depth: usize = 0;
        for env in &self.events[..=end] {
            match &env.event {
                SessionEvent::TurnStart => depth += 1,
                SessionEvent::TurnEnd { .. } => depth = depth.saturating_sub(1),
                _ => {}
            }
        }
        let mut child_events: Vec<Envelope> = self.events[..=end].to_vec();
        if depth > 0 {
            child_events.push(Envelope {
                seq: 0,
                time_ms: now_ms(),
                ignorable: false,
                event: SessionEvent::TurnEnd {
                    reason: "fork-seed".to_string(),
                },
            });
        }
        child_events.push(Envelope {
            seq: 0,
            time_ms: now_ms(),
            ignorable: false,
            event: SessionEvent::SessionEndSeed { inherited: true },
        });
        for (i, env) in child_events.iter_mut().enumerate() {
            env.seq = i as u64;
        }
        let dir = agent_dir(base_dir, child_id);
        std::fs::create_dir_all(&dir)?;
        let path = generation_path(&dir, CURRENT_FORMAT_VERSION);
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .with_context(|| {
                format!(
                    "create fork target {} (must not already exist)",
                    path.display()
                )
            })?;
        for env in &child_events {
            writeln!(file, "{}", serde_json::to_string(env)?)?;
        }
        drop(file);
        Self::open(child_id, base_dir)
    }

    /// Publish all in-memory events as `session.v4.jsonl` via a temp file
    /// and hard-link rename, but only if that file does not already exist;
    /// an existing committed generation is returned untouched (never overwritten).
    pub fn publish_successor(&self) -> Result<PathBuf> {
        std::fs::create_dir_all(&self.dir)?;
        let target = generation_path(&self.dir, CURRENT_FORMAT_VERSION);
        if target.exists() {
            return Ok(target);
        }
        let tmp = self.dir.join(format!(
            "session.v{CURRENT_FORMAT_VERSION}.{}.tmp",
            uuid::Uuid::new_v4().simple()
        ));
        {
            let mut f = File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
            for env in &self.events {
                writeln!(f, "{}", serde_json::to_string(env)?)?;
            }
        }
        // Hard-link is create-or-fail: if a generation was committed in
        // the meantime we keep it and drop our temp copy.
        match std::fs::hard_link(&tmp, &target) {
            Ok(()) => {
                let _ = std::fs::remove_file(&tmp);
                Ok(target)
            }
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                if target.exists() {
                    crate::elog!(
                        "[session] WARNING: v{CURRENT_FORMAT_VERSION} generation appeared during publish; keeping existing {}",
                        target.display()
                    );
                    Ok(target)
                } else {
                    Err(e).with_context(|| format!("publish {}", target.display()))
                }
            }
        }
    }
}

fn flush_pending(out: &mut Vec<ChatMessage>, pending: &mut Vec<crate::provider::ToolCall>) {
    if !pending.is_empty() {
        let mut m = ChatMessage::assistant("");
        m.tool_calls = std::mem::take(pending);
        out.push(m);
    }
}

fn fold_messages(events: &[Envelope]) -> Vec<ChatMessage> {
    let mut system_segments: Vec<String> = Vec::new();
    let mut out: Vec<ChatMessage> = Vec::new();
    let mut pending: Vec<crate::provider::ToolCall> = Vec::new();
    for env in events {
        match &env.event {
            SessionEvent::SystemMessage { text, replace } => match replace {
                Some((start, end)) => {
                    let start = (*start).min(system_segments.len());
                    let end = (*end).clamp(start, system_segments.len());
                    let _ = system_segments.splice(start..end, [text.clone()]);
                }
                None => system_segments.push(text.clone()),
            },
            SessionEvent::DeveloperMessage { text } => {
                flush_pending(&mut out, &mut pending);
                out.push(ChatMessage::user(&format!("[developer] {text}")));
            }
            SessionEvent::UserMessage { text } => {
                flush_pending(&mut out, &mut pending);
                out.push(ChatMessage::user(text));
            }
            SessionEvent::AssistantMessage {
                text, tool_calls, ..
            } => {
                flush_pending(&mut out, &mut pending);
                let mut m = ChatMessage::assistant(text);
                m.tool_calls = tool_calls.clone();
                out.push(m);
            }
            SessionEvent::ToolCall {
                id,
                name,
                arguments,
            } => pending.push(crate::provider::ToolCall {
                id: id.clone(),
                name: name.clone(),
                arguments: arguments.clone(),
            }),
            SessionEvent::ToolResult { id, output } => {
                flush_pending(&mut out, &mut pending);
                out.push(ChatMessage::tool_result(id, output));
            }
            _ => {}
        }
    }
    flush_pending(&mut out, &mut pending);
    let system = system_segments.join("\n");
    if !system.is_empty() {
        out.insert(0, ChatMessage::system(&system));
    }
    out
}

// ---------------- Projections (pure folds over &[Envelope]) ----------------

/// One todo item, as written by the `todo_write` tool.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TodoItem {
    pub id: String,
    pub text: String,
    pub done: bool,
}

fn parse_todo_items(payload: &Value) -> Option<Vec<TodoItem>> {
    let arr = payload.get("items")?.as_array()?;
    Some(
        arr.iter()
            .enumerate()
            .map(|(i, it)| {
                let id = it
                    .get("id")
                    .filter(|x| !x.is_null())
                    .map(|x| match x.as_str() {
                        Some(s) => s.to_string(),
                        None => x.to_string(),
                    })
                    .unwrap_or_else(|| format!("todo-{i}"));
                TodoItem {
                    id,
                    text: it
                        .get("text")
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .to_string(),
                    done: it.get("done").and_then(|x| x.as_bool()).unwrap_or(false),
                }
            })
            .collect(),
    )
}

/// Last `todo/write` log-only payload wins.
pub fn fold_todos(events: &[Envelope]) -> Vec<TodoItem> {
    let mut current: Vec<TodoItem> = Vec::new();
    for env in events {
        if let SessionEvent::LogOnly { kind, payload, .. } = &env.event {
            if kind == "todo/write" {
                if let Some(items) = parse_todo_items(payload) {
                    current = items;
                }
            }
        }
    }
    current
}

/// Last `session/title` payload wins, unless a user rename pinned the
/// title: `source == "user"` (or `pinned == true`) sticks and later
/// automatic titles are ignored.
pub fn fold_title(events: &[Envelope]) -> Option<String> {
    let mut title: Option<String> = None;
    let mut pinned = false;
    for env in events {
        if let SessionEvent::LogOnly { kind, payload, .. } = &env.event {
            if kind != "session/title" {
                continue;
            }
            let source_user = payload.get("source").and_then(|x| x.as_str()) == Some("user")
                || payload.get("user").and_then(|x| x.as_bool()) == Some(true);
            let pin_now =
                source_user || payload.get("pinned").and_then(|x| x.as_bool()) == Some(true);
            match payload.get("title").and_then(|x| x.as_str()) {
                Some(t) => {
                    if pin_now {
                        title = Some(t.to_string());
                        pinned = true;
                    } else if !pinned {
                        title = Some(t.to_string());
                    }
                }
                None => {
                    if pin_now {
                        pinned = true;
                    }
                }
            }
        }
    }
    title
}

/// Outline entry for one `TurnStart` .. matching `TurnEnd` span.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TurnOutline {
    pub start_seq: u64,
    pub end_seq: Option<u64>,
    pub preview: String,
}

/// Pair `TurnStart`/`TurnEnd` spans; `preview` is the first user text
/// inside the turn, truncated to 80 chars. Unclosed turns keep
/// `end_seq: None`.
pub fn fold_turn_outline(events: &[Envelope]) -> Vec<TurnOutline> {
    let mut out: Vec<TurnOutline> = Vec::new();
    let mut open: Option<usize> = None;
    let mut preview_set = false;
    for env in events {
        match &env.event {
            SessionEvent::TurnStart => {
                out.push(TurnOutline {
                    start_seq: env.seq,
                    end_seq: None,
                    preview: String::new(),
                });
                open = Some(out.len() - 1);
                preview_set = false;
            }
            SessionEvent::TurnEnd { .. } => {
                if let Some(i) = open {
                    out[i].end_seq = Some(env.seq);
                    open = None;
                }
            }
            SessionEvent::UserMessage { text } => {
                if let Some(i) = open {
                    if !preview_set {
                        out[i].preview = text.chars().take(80).collect();
                        preview_set = true;
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn event_type_name(event: &SessionEvent) -> &'static str {
    match event {
        SessionEvent::TurnStart => "turn_start",
        SessionEvent::TurnEnd { .. } => "turn_end",
        SessionEvent::StepStart => "step_start",
        SessionEvent::StepEnd => "step_end",
        SessionEvent::SystemMessage { .. } => "system_message",
        SessionEvent::DeveloperMessage { .. } => "developer_message",
        SessionEvent::UserMessage { .. } => "user_message",
        SessionEvent::AssistantMessage { .. } => "assistant_message",
        SessionEvent::AssistantAttempt { .. } => "assistant_attempt",
        SessionEvent::ToolCall { .. } => "tool_call",
        SessionEvent::ToolResult { .. } => "tool_result",
        SessionEvent::RequestHeader { .. } => "request_header",
        SessionEvent::RequestContext { .. } => "request_context",
        SessionEvent::SessionEndSeed { .. } => "session_end_seed",
        SessionEvent::LogOnly { .. } => "log_only",
    }
}

fn fold_stats(events: &[Envelope]) -> Value {
    let mut by_type: BTreeMap<String, usize> = BTreeMap::new();
    for env in events {
        *by_type
            .entry(event_type_name(&env.event).to_string())
            .or_insert(0) += 1;
    }
    let first = events.first().map(|e| e.time_ms).unwrap_or(0);
    let last = events.last().map(|e| e.time_ms).unwrap_or(0);
    json!({
        "total": events.len(),
        "by_type": by_type,
        "wall_time_ms": last.saturating_sub(first),
        "first_time_ms": first,
        "last_time_ms": last,
    })
}

/// Named registry of pure `&[Envelope] -> Value` projections.
pub type ProjectionFn = Arc<dyn Fn(&[Envelope]) -> Value + Send + Sync>;
#[derive(Clone, Default)]
pub struct ProjectionRegistry {
    projections: HashMap<String, ProjectionFn>,
}

impl ProjectionRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register<F>(&mut self, name: impl Into<String>, f: F)
    where
        F: Fn(&[Envelope]) -> Value + Send + Sync + 'static,
    {
        self.projections.insert(name.into(), Arc::new(f));
    }

    pub fn snapshot(&self, name: &str, events: &[Envelope]) -> Option<Value> {
        self.projections.get(name).map(|f| f(events))
    }

    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.projections.keys().cloned().collect();
        names.sort();
        names
    }
}

/// Registry with the built-in `todos` / `title` / `turn_outline` /
/// `stats` projections.
pub fn builtin_projections() -> ProjectionRegistry {
    let mut reg = ProjectionRegistry::new();
    reg.register("todos", |events| {
        serde_json::to_value(fold_todos(events)).unwrap_or_else(|_| json!([]))
    });
    reg.register("title", |events| json!(fold_title(events)));
    reg.register("turn_outline", |events| {
        serde_json::to_value(fold_turn_outline(events)).unwrap_or_else(|_| json!([]))
    });
    reg.register("stats", fold_stats);
    reg
}

// ---------------- Session query (over a root of agent dirs) ----------------

/// Cheap metadata for one session found under a root dir.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SessionMeta {
    pub agent_id: String,
    pub event_count: usize,
    pub updated_ms: u64,
}

/// One substring hit inside a raw session line.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SearchHit {
    pub agent_id: String,
    pub seq: u64,
    pub snippet: String,
}

fn mtime_ms(path: &Path) -> u64 {
    std::fs::metadata(path)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn count_lines(path: &Path) -> usize {
    let Ok(f) = File::open(path) else {
        return 0;
    };
    std::io::BufReader::new(f)
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        .count()
}

/// Subdirs of `root` that look like agent sessions (contain a
/// `session.v*.jsonl`/`session.jsonl` or a `notebook.json`), sorted by
/// most-recently-updated first. `event_count` is a cheap line count of
/// the highest session generation (0 for notebook-only dirs).
pub fn list_sessions(root: &Path) -> Vec<SessionMeta> {
    let mut out: Vec<SessionMeta> = Vec::new();
    let Ok(rd) = std::fs::read_dir(root) else {
        return out;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let gens = list_generations(&path);
        let notebook = path.join("notebook.json");
        if gens.is_empty() && !notebook.exists() {
            continue;
        }
        let agent_id = entry.file_name().to_string_lossy().into_owned();
        let mut updated_ms = 0u64;
        for (_, p) in &gens {
            updated_ms = updated_ms.max(mtime_ms(p));
        }
        if notebook.exists() {
            updated_ms = updated_ms.max(mtime_ms(&notebook));
        }
        let event_count = gens.last().map(|(_, p)| count_lines(p)).unwrap_or(0);
        out.push(SessionMeta {
            agent_id,
            event_count,
            updated_ms,
        });
    }
    out.sort_by(|a, b| {
        b.updated_ms
            .cmp(&a.updated_ms)
            .then_with(|| a.agent_id.cmp(&b.agent_id))
    });
    out
}

fn find_char_pos(hay: &[char], needle: &[char]) -> Option<usize> {
    if needle.is_empty() || needle.len() > hay.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Case-insensitive substring search over raw lines of each agent's
/// highest session generation under `root`. At most `limit` hits;
/// snippets are up to 240 chars around the match. Agents are scanned
/// in name order for determinism.
pub fn search_events(root: &Path, query: &str, limit: usize) -> Vec<SearchHit> {
    let mut hits: Vec<SearchHit> = Vec::new();
    if query.is_empty() || limit == 0 {
        return hits;
    }
    let needle_lower: Vec<char> = query.to_lowercase().chars().collect();
    let Ok(rd) = std::fs::read_dir(root) else {
        return hits;
    };
    let mut dirs: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    for dir in dirs {
        if hits.len() >= limit {
            break;
        }
        let Some((_, path)) = list_generations(&dir).last().cloned() else {
            continue;
        };
        let agent_id = dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        // Search per line so `seq` attribution stays exact while the
        // window logic operates on char boundaries.
        for (idx, line) in text.lines().enumerate() {
            if hits.len() >= limit {
                break;
            }
            let orig: Vec<char> = line.chars().collect();
            let lower: Vec<char> = line.to_lowercase().chars().collect();
            if lower.len() != orig.len() {
                // Unicode lowercasing changed length; fall back to a
                // whole-line snippet when the lowered line still hit.
                if find_char_pos(&lower, &needle_lower).is_none() {
                    continue;
                }
                let seq = serde_json::from_str::<Value>(line)
                    .ok()
                    .and_then(|v| v.get("seq").and_then(|x| x.as_u64()))
                    .unwrap_or(idx as u64);
                hits.push(SearchHit {
                    agent_id: agent_id.clone(),
                    seq,
                    snippet: orig.iter().take(240).collect(),
                });
                continue;
            }
            let Some(pos) = find_char_pos(&lower, &needle_lower) else {
                continue;
            };
            let start = pos.saturating_sub(80);
            let snippet: String = orig.iter().skip(start).take(240).collect();
            let seq = serde_json::from_str::<Value>(line)
                .ok()
                .and_then(|v| v.get("seq").and_then(|x| x.as_u64()))
                .unwrap_or(idx as u64);
            hits.push(SearchHit {
                agent_id: agent_id.clone(),
                seq,
                snippet,
            });
        }
    }
    hits
}

fn render_markdown(agent_id: &str, log: &SessionLog) -> String {
    let mut s = format!("# Session {agent_id}\n");
    for msg in log.derive_messages() {
        let heading = match msg.role.as_str() {
            "system" => "System".to_string(),
            "user" => "User".to_string(),
            "assistant" => "Assistant".to_string(),
            "tool" => match &msg.tool_call_id {
                Some(id) => format!("Tool result ({id})"),
                None => "Tool result".to_string(),
            },
            other => other.to_string(),
        };
        s.push_str(&format!("\n## {heading}\n\n"));
        if !msg.content.is_empty() {
            s.push_str(&msg.content);
            if !msg.content.ends_with('\n') {
                s.push('\n');
            }
        }
        for tc in &msg.tool_calls {
            s.push_str(&format!(
                "\n- `{}` (`{}`): `{}`\n",
                tc.name, tc.id, tc.arguments
            ));
        }
    }
    s
}

/// Render an agent's derived messages as a Markdown transcript.
pub fn export_markdown(agent_id: &str, base_dir: &Path) -> Result<String> {
    let log = SessionLog::open(agent_id, base_dir)?;
    Ok(render_markdown(agent_id, &log))
}

/// Export `<out>.zip` containing `transcript.md` and `session.v4.jsonl`
/// (all events serialized in current-format envelope lines).
pub fn export_zip(agent_id: &str, base_dir: &Path, out: &Path) -> Result<()> {
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let log = SessionLog::open(agent_id, base_dir)?;
    let transcript = render_markdown(agent_id, &log);
    let mut jsonl = String::new();
    for env in &log.events {
        jsonl.push_str(&serde_json::to_string(env)?);
        jsonl.push('\n');
    }
    let file = File::create(out).with_context(|| format!("create {}", out.display()))?;
    let mut zip = zip::ZipWriter::new(file);
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    zip.start_file("transcript.md", options)?;
    zip.write_all(transcript.as_bytes())?;
    zip.start_file("session.v4.jsonl", options)?;
    zip.write_all(jsonl.as_bytes())?;
    zip.finish()?;
    Ok(())
}

// ---------------- Model-facing tools ----------------

/// Tools in this module that require a non-empty `reason` argument
/// (enforced by the main dispatcher's reason-required bridge).
pub const REASON_TOOLS: &[&str] = &["todo_write"];

/// Tool definitions for the session tools. `todo_write` is an execution
/// tool (reason-required); the rest are read-only meta tools.
pub fn tool_definitions() -> Vec<ToolDef> {
    vec![
        ToolDef {
            name: "todo_write".to_string(),
            description: "Replace the session todo list (last write wins). \
                Items are {id, text, done}; the full new list is appended to the \
                session log and the rendered checklist is returned."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "text": {"type": "string"},
                                "done": {"type": "boolean"}
                            },
                            "required": ["id", "text"]
                        }
                    },
                    "reason": {"type": "string"}
                },
                "required": ["items", "reason"]
            }),
        },
        ToolDef {
            name: "session_search".to_string(),
            description: "Case-insensitive substring search over raw session event lines \
                 across all agents. Returns agent, seq, and a snippet per hit."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": {"type": "string"}
                },
                "required": ["query"]
            }),
        },
        ToolDef {
            name: "session_event_read".to_string(),
            description: "Read session envelopes [start, end) for an agent \
                 (defaults to the current agent and the whole log) as text lines."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "agent_id": {"type": "string"},
                    "start": {"type": "integer"},
                    "end": {"type": "integer"}
                }
            }),
        },
        ToolDef {
            name: "list_sessions".to_string(),
            description:
                "List known sessions (agent dirs) with event counts and last-update times."
                    .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {}
            }),
        },
    ]
}

fn render_todos(items: &[TodoItem]) -> String {
    if items.is_empty() {
        return "(no todos)".to_string();
    }
    items
        .iter()
        .map(|t| format!("- [{}] {}", if t.done { "x" } else { " " }, t.text))
        .collect::<Vec<_>>()
        .join("\n")
}

fn execute_todo_write(runner: &crate::agent::Runner, arguments: &Value, root: &Path) -> String {
    let items = arguments.get("items").cloned().unwrap_or_else(|| json!([]));
    match SessionLog::open(&runner.agent_id, root) {
        Ok(mut log) => {
            log.append(SessionEvent::LogOnly {
                kind: "todo/write".to_string(),
                payload: json!({ "items": items }),
                ignorable: false,
            });
            render_todos(&fold_todos(&log.events))
        }
        Err(e) => format!("error: todo_write failed: {e:#}"),
    }
}

fn execute_session_search(arguments: &Value, root: &Path, reg: &crate::agent::Registry) -> String {
    let query = arguments
        .get("query")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if query.is_empty() {
        return "(empty query)".to_string();
    }
    let hits = search_events(root, query, 50);
    if hits.is_empty() {
        return format!("no session events matching {query:?}");
    }
    hits.iter()
        .map(|h| {
            format!(
                "[{} seq={}] {}",
                crate::agent::display_named(reg, &h.agent_id),
                h.seq,
                h.snippet
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn render_envelope(env: &Envelope) -> String {
    let event = serde_json::to_string(&env.event).unwrap_or_default();
    format!("[{}] {} {}", env.seq, env.time_ms, event)
}

fn execute_session_event_read(
    runner: &crate::agent::Runner,
    arguments: &Value,
    root: &Path,
) -> String {
    let agent_id = arguments
        .get("agent_id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(&runner.agent_id);
    match SessionLog::open(agent_id, root) {
        Ok(log) => {
            let start = arguments.get("start").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let end = arguments
                .get("end")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize)
                .unwrap_or(log.events.len())
                .min(log.events.len());
            if start >= end {
                return "(no events in range)".to_string();
            }
            log.events[start..end]
                .iter()
                .map(render_envelope)
                .collect::<Vec<_>>()
                .join("\n")
        }
        Err(e) => format!("error: session_event_read failed: {e:#}"),
    }
}

fn execute_list_sessions(root: &Path, reg: &crate::agent::Registry) -> String {
    let sessions = list_sessions(root);
    if sessions.is_empty() {
        return "(no sessions)".to_string();
    }
    sessions
        .iter()
        .map(|s| {
            format!(
                "{}: {} events, updated {}ms",
                crate::agent::display_named(reg, &s.agent_id),
                s.event_count,
                s.updated_ms
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Bridge for the session tools. Returns `None` for any tool this
/// module does not own, so the main dispatcher can fall through to its
/// other handlers. `todo_write` appends to the runner's own session
/// log under `crate::agent::notebook_root()`.
pub async fn execute(
    runner: &crate::agent::Runner,
    call: &crate::provider::ToolCall,
) -> Option<String> {
    let root = crate::agent::notebook_root();
    match call.name.as_str() {
        "todo_write" => Some(execute_todo_write(runner, &call.arguments, &root)),
        "session_search" | "list_sessions" => {
            // Naming snapshot for display labels; raw ids stay in
            // `agent::display_named` parentheticals for follow-up reads.
            let reg = {
                let guard = runner.registry.lock().await;
                guard.clone()
            };
            if call.name == "session_search" {
                Some(execute_session_search(&call.arguments, &root, &reg))
            } else {
                Some(execute_list_sessions(&root, &reg))
            }
        }
        "session_event_read" => Some(execute_session_event_read(runner, &call.arguments, &root)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_base(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "agent0-session-{name}-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn env(seq: u64, time_ms: u64, event: SessionEvent) -> Envelope {
        Envelope {
            seq,
            time_ms,
            ignorable: false,
            event,
        }
    }

    fn make_log(agent_id: &str, base: &Path, events: Vec<Envelope>) -> SessionLog {
        SessionLog {
            agent_id: agent_id.to_string(),
            dir: agent_dir(base, agent_id),
            events,
        }
    }

    fn user(text: &str) -> SessionEvent {
        SessionEvent::UserMessage {
            text: text.to_string(),
        }
    }

    #[test]
    fn derive_messages_system_replace_and_tool_pairing() {
        let events = vec![
            env(
                0,
                0,
                SessionEvent::SystemMessage {
                    text: "SYS A".into(),
                    replace: None,
                },
            ),
            env(
                1,
                0,
                SessionEvent::SystemMessage {
                    text: "SYS B".into(),
                    replace: None,
                },
            ),
            env(
                2,
                0,
                SessionEvent::SystemMessage {
                    text: "SYS B2".into(),
                    replace: Some((1, 2)),
                },
            ),
            env(3, 0, user("hi")),
            env(
                4,
                0,
                SessionEvent::ToolCall {
                    id: "c1".into(),
                    name: "shell".into(),
                    arguments: json!({"command": "ls"}),
                },
            ),
            env(
                5,
                0,
                SessionEvent::ToolResult {
                    id: "c1".into(),
                    output: "file.txt".into(),
                },
            ),
            env(
                6,
                0,
                SessionEvent::AssistantMessage {
                    text: "done".into(),
                    tool_calls: vec![],
                    stream: None,
                },
            ),
            env(
                7,
                0,
                SessionEvent::AssistantAttempt {
                    text: "nope".into(),
                    error: "boom".into(),
                },
            ),
            env(
                8,
                0,
                SessionEvent::DeveloperMessage {
                    text: "be brief".into(),
                },
            ),
        ];
        let log = make_log("a1", Path::new("/nonexistent"), events);
        let msgs = log.derive_messages();
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[0].content, "SYS A\nSYS B2");
        assert_eq!(msgs[1].role, "user");
        assert_eq!(msgs[1].content, "hi");
        // Standalone ToolCall flushed as assistant before its result.
        assert_eq!(msgs[2].role, "assistant");
        assert_eq!(msgs[2].tool_calls.len(), 1);
        assert_eq!(msgs[2].tool_calls[0].name, "shell");
        assert_eq!(msgs[3].role, "tool");
        assert_eq!(msgs[3].tool_call_id.as_deref(), Some("c1"));
        assert_eq!(msgs[3].content, "file.txt");
        assert_eq!(msgs[4].role, "assistant");
        assert_eq!(msgs[4].content, "done");
        assert_eq!(msgs[5].role, "user");
        assert_eq!(msgs[5].content, "[developer] be brief");
        assert_eq!(msgs.len(), 6);
    }

    #[test]
    fn fork_seed_synthetic_closer_and_renumber() {
        let base = tmp_base("fork");
        let mut parent = SessionLog::create("parent", &base).unwrap();
        parent.append(SessionEvent::TurnStart);
        parent.append(user("hello fork"));
        let child = parent.fork(1, "child", &base).unwrap();
        assert_eq!(child.agent_id, "child");
        assert_eq!(child.events.len(), 4);
        for (i, e) in child.events.iter().enumerate() {
            assert_eq!(e.seq, i as u64);
        }
        assert!(matches!(
            child.events[2].event,
            SessionEvent::TurnEnd { ref reason } if reason == "fork-seed"
        ));
        assert!(matches!(
            child.events[3].event,
            SessionEvent::SessionEndSeed { inherited: true }
        ));
        // Second fork to the same child must refuse (create_new).
        assert!(parent.fork(1, "child", &base).is_err());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn migration_v0_wrap_and_refusal() {
        let lines = vec![
            "{\"type\":\"user_message\",\"text\":\"hi\"}".to_string(),
            "{\"type\":\"turn_start\"}".to_string(),
        ];
        let out = migrate_lines(0, lines).unwrap();
        assert_eq!(out.len(), 2);
        let e0: Envelope = serde_json::from_str(&out[0]).unwrap();
        assert_eq!(e0.seq, 0);
        assert_eq!(e0.time_ms, 0);
        assert!(matches!(e0.event, SessionEvent::UserMessage { .. }));
        let e1: Envelope = serde_json::from_str(&out[1]).unwrap();
        assert_eq!(e1.seq, 1);
        assert!(matches!(e1.event, SessionEvent::TurnStart));

        // v1 assistant_message stream_text -> stream rename + defaults.
        let v1 = vec![
            "{\"seq\":0,\"time_ms\":5,\"ignorable\":false,\"event\":{\"type\":\"assistant_message\",\"text\":\"hi\",\"stream_text\":\"s\"}}"
                .to_string(),
        ];
        let out1 = migrate_lines(1, v1).unwrap();
        assert!(out1[0].contains("\"stream\":\"s\""));
        assert!(out1[0].contains("\"tool_calls\":[]"));

        // Unknown newer version refuses.
        assert!(migrate_lines(CURRENT_FORMAT_VERSION + 1, vec![]).is_err());
    }

    #[test]
    fn fold_todos_last_wins() {
        let mk = |seq: u64, items: Value| {
            env(
                seq,
                0,
                SessionEvent::LogOnly {
                    kind: "todo/write".into(),
                    payload: json!({"items": items}),
                    ignorable: false,
                },
            )
        };
        let events = vec![
            mk(0, json!([{"id": "a", "text": "old", "done": true}])),
            mk(
                1,
                json!([
                    {"id": "b", "text": "new task", "done": false},
                    {"id": "c", "text": "second", "done": true},
                ]),
            ),
        ];
        let todos = fold_todos(&events);
        assert_eq!(todos.len(), 2);
        assert_eq!(todos[0].text, "new task");
        assert!(todos[1].done);
    }

    #[test]
    fn fold_title_user_pin() {
        let mk = |seq: u64, payload: Value| {
            env(
                seq,
                0,
                SessionEvent::LogOnly {
                    kind: "session/title".into(),
                    payload,
                    ignorable: false,
                },
            )
        };
        let events = vec![
            mk(0, json!({"title": "Auto one"})),
            mk(1, json!({"title": "Mine", "source": "user"})),
            mk(2, json!({"title": "Auto two"})),
        ];
        assert_eq!(fold_title(&events).as_deref(), Some("Mine"));

        let pinned = vec![
            mk(0, json!({"title": "First"})),
            mk(1, json!({"pinned": true})),
            mk(2, json!({"title": "Later auto"})),
        ];
        assert_eq!(fold_title(&pinned).as_deref(), Some("First"));
        assert_eq!(fold_title(&[]), None);
    }

    #[test]
    fn outline_pairing_and_preview() {
        let long = "x".repeat(100);
        let events = vec![
            env(0, 0, SessionEvent::TurnStart),
            env(1, 0, user(&long)),
            env(2, 0, user("later ignored")),
            env(
                3,
                0,
                SessionEvent::TurnEnd {
                    reason: "done".into(),
                },
            ),
            env(4, 0, SessionEvent::TurnStart),
            env(5, 0, user("open turn")),
        ];
        let outline = fold_turn_outline(&events);
        assert_eq!(outline.len(), 2);
        assert_eq!(outline[0].start_seq, 0);
        assert_eq!(outline[0].end_seq, Some(3));
        assert_eq!(outline[0].preview.chars().count(), 80);
        assert_eq!(outline[1].end_seq, None);
        assert_eq!(outline[1].preview, "open turn");
    }

    #[test]
    fn append_open_roundtrip() {
        let base = tmp_base("roundtrip");
        let mut log = SessionLog::create("a1", &base).unwrap();
        assert_eq!(log.append(user("first needle")), 0);
        assert_eq!(
            log.append(SessionEvent::AssistantMessage {
                text: "reply".into(),
                tool_calls: vec![],
                stream: None,
            }),
            1
        );
        let opened = SessionLog::open("a1", &base).unwrap();
        assert_eq!(opened.events.len(), 2);
        let msgs = opened.derive_messages();
        assert_eq!(msgs[0].content, "first needle");
        assert_eq!(msgs[1].content, "reply");

        // Reopened appends continue the same generation/sequence.
        let mut opened = opened;
        assert_eq!(opened.append(user("third")), 2);
        let again = SessionLog::open("a1", &base).unwrap();
        assert_eq!(again.events.len(), 3);
        assert_eq!(again.events[2].seq, 2);

        // publish_successor creates v4 once and never overwrites it.
        let path = again.publish_successor().unwrap();
        assert!(path.exists());
        let before = std::fs::read_to_string(&path).unwrap();
        let path2 = again.publish_successor().unwrap();
        assert_eq!(path, path2);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), before);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn open_v0_bare_file() {
        let base = tmp_base("v0open");
        let dir = base.join("legacy");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("session.jsonl"),
            "{\"type\":\"user_message\",\"text\":\"legacy hi\"}\nnot json\n",
        )
        .unwrap();
        let log = SessionLog::open("legacy", &base).unwrap();
        assert_eq!(log.events.len(), 1);
        assert_eq!(log.events[0].seq, 0);
        let msgs = log.derive_messages();
        assert_eq!(msgs[0].content, "legacy hi");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn export_markdown_and_query() {
        let base = tmp_base("export");
        let mut log = SessionLog::create("a1", &base).unwrap();
        log.append(user("needle user text"));
        log.append(SessionEvent::AssistantMessage {
            text: "needle answer".into(),
            tool_calls: vec![],
            stream: None,
        });
        let md = export_markdown("a1", &base).unwrap();
        assert!(md.contains("needle user text"));
        assert!(md.contains("## User"));
        assert!(md.contains("## Assistant"));

        let sessions = list_sessions(&base);
        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0].agent_id, "a1");
        assert_eq!(sessions[0].event_count, 2);

        let hits = search_events(&base, "NEEDLE", 10);
        assert_eq!(hits.len(), 2);
        assert!(hits.iter().all(|h| h.agent_id == "a1"));
        assert!(hits[0].snippet.contains("needle"));

        let zip_path = base.join("out.zip");
        export_zip("a1", &base, &zip_path).unwrap();
        assert!(zip_path.exists() && std::fs::metadata(&zip_path).unwrap().len() > 0);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn builtin_projections_registry() {
        let reg = builtin_projections();
        assert_eq!(reg.names(), vec!["stats", "title", "todos", "turn_outline"]);
        let events = vec![
            env(0, 100, SessionEvent::TurnStart),
            env(1, 250, user("hi")),
        ];
        let stats = reg.snapshot("stats", &events).unwrap();
        assert_eq!(stats["total"], 2);
        assert_eq!(stats["wall_time_ms"], 150);
        assert_eq!(stats["by_type"]["turn_start"], 1);
        assert!(reg.snapshot("missing", &events).is_none());
        let todos = reg.snapshot("todos", &events).unwrap();
        assert_eq!(todos, json!([]));
    }

    #[test]
    fn tool_definitions_shape() {
        let defs = tool_definitions();
        let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        assert!(names.contains(&"todo_write"));
        assert!(names.contains(&"session_search"));
        assert!(names.contains(&"session_event_read"));
        assert!(names.contains(&"list_sessions"));
        assert_eq!(REASON_TOOLS, &["todo_write"]);
        let todo = defs.iter().find(|d| d.name == "todo_write").unwrap();
        assert!(todo.parameters["required"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "items"));
    }
}
