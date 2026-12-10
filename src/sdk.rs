//! dsh-style SDK stdio server: newline-delimited JSON-RPC 2.0 over
//! stdin/stdout.
//!
//! Protocol (v1):
//! - client requests: `initialize`, `session/prompt`, `session/query`,
//!   `session/resume`, `session/wait`,
//!   `session/working-directory/get`, `session/working-directory/set`,
//!   `shutdown`
//! - server notifications: `session.event` (`kind:"text_delta"`),
//!   `session.status`, `session.query.completed`
//! - unknown request methods get error `-32601` ("method not found");
//!   frames without an `id` are notifications and are ignored (except
//!   `shutdown`, which still terminates the loop).
//!
//! Session state: `sessionId == agent_id` in the shared [`Registry`].
//! `session/prompt` for a missing id creates a main agent (title = first
//! 32 chars of the prompt) or, when the registry already has that id,
//! resumes it with a fresh system message over the preserved notebook.
//! The prompt runs to completion before the next line is read
//! (sequential server, `run_turn` with no streaming sender); the
//! assistant text is then emitted as one `session.event` text-delta
//! notification ahead of the result frame. `session/wait` is therefore
//! trivially idle.
//!
//! Approval / user-question policy (v1): this sequential server emits
//! NO server->client `approval/request` or `user-question/ask`
//! requests. A request round-trip cannot be answered while a prompt is
//! running (stdin is not being read), so approval stays fail-closed:
//! tools that would require interactive confirmation are denied rather
//! than prompted for, and no interactive broker is wired in here. The
//! `ask_user_question` tool's broker (`interaction`) is a separate,
//! TUI-side surface and is not connected by these stdio servers.
//! Client frames named `approval/response` / `user-question/response`
//! are ignored.

use crate::agent::{Registry, Runner};
use crate::config::{Config, ProviderConfig};
use crate::notebook::Notebook;
use crate::provider::ChatMessage;
use anyhow::Result;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{watch, Mutex};

/// Shared host state for the SDK (and ACP) stdio servers.
pub struct SdkHost {
    pub provider: ProviderConfig,
    pub config: Config,
    pub cwd: PathBuf,
    pub registry: Arc<Mutex<Registry>>,
    pub board: Arc<Mutex<crate::agent::MessageBoard>>,
    pub system_prompt: String,
}

impl SdkHost {
    pub fn new(provider: ProviderConfig, config: Config, cwd: PathBuf) -> Self {
        let system_prompt = crate::agent::build_system_prompt(&cwd);
        Self {
            provider,
            config,
            cwd,
            registry: Arc::new(Mutex::new(Registry::load().unwrap_or_default())),
            board: Arc::new(Mutex::new(crate::agent::MessageBoard::load())),
            system_prompt,
        }
    }
}

/// One live agent session: history + runner + per-session interrupt.
pub struct LiveSession {
    pub agent_id: String,
    pub cwd: PathBuf,
    pub history: Vec<ChatMessage>,
    pub runner: Arc<Runner>,
    pub interrupt_tx: watch::Sender<bool>,
    pub provider: ProviderConfig,
    pub last_usage_tokens: Option<usize>,
}

impl LiveSession {
    pub fn new(
        host: &SdkHost,
        agent_id: String,
        cwd: PathBuf,
        provider: ProviderConfig,
    ) -> Result<Self> {
        let interrupt_tx = crate::agent::interrupt_sender_for(&agent_id);
        let interrupt_rx = interrupt_tx.subscribe();
        let runner = make_runner_with_provider(
            host,
            &agent_id,
            cwd.clone(),
            provider.clone(),
            interrupt_rx,
        )?;
        let history = vec![ChatMessage::system(&runner.system_prompt)];
        Ok(Self {
            agent_id,
            cwd,
            history,
            runner,
            interrupt_tx,
            provider,
            last_usage_tokens: None,
        })
    }

    /// Rebuild the runner (new cwd and/or provider) while keeping the
    /// same notebook `Arc`, board/registry/config and interrupt channel.
    /// History is preserved; a leading system message is refreshed for
    /// the new cwd.
    pub fn rebuild(&mut self, cwd: PathBuf, provider: ProviderConfig) {
        let old = self.runner.clone();
        self.runner = Arc::new(Runner {
            agent_id: self.agent_id.clone(),
            provider: provider.clone(),
            cwd: cwd.clone(),
            notebook: old.notebook.clone(),
            board: old.board.clone(),
            registry: old.registry.clone(),
            config: old.config.clone(),
            interrupt: old.interrupt.clone(),
            system_prompt: crate::agent::build_system_prompt(&cwd),
            max_steps: old.max_steps,
        });
        self.cwd = cwd;
        self.provider = provider;
        let system_prompt = self.runner.system_prompt.clone();
        if let Some(first) = self.history.first_mut().filter(|m| m.role == "system") {
            first.content = system_prompt;
        }
    }

    pub fn request_interrupt(&self) {
        let _ = self.interrupt_tx.send(true);
    }

    pub fn clear_interrupt(&self) {
        let _ = self.interrupt_tx.send(false);
    }
}

/// `SdkSession` in the server loop is a [`LiveSession`].
pub type SdkSession = LiveSession;

/// Build a runner for `agent_id` at `cwd`, opening (or creating) the
/// preserved notebook for that agent.
pub fn make_runner(
    host: &SdkHost,
    agent_id: &str,
    cwd: PathBuf,
    interrupt: watch::Receiver<bool>,
) -> Result<Arc<Runner>> {
    make_runner_with_provider(host, agent_id, cwd, host.provider.clone(), interrupt)
}

pub fn make_runner_with_provider(
    host: &SdkHost,
    agent_id: &str,
    cwd: PathBuf,
    provider: ProviderConfig,
    interrupt: watch::Receiver<bool>,
) -> Result<Arc<Runner>> {
    let system_prompt = crate::agent::build_system_prompt(&cwd);
    let nb = Notebook::open(agent_id, &crate::agent::notebook_root())?;
    Ok(Arc::new(Runner {
        agent_id: agent_id.to_string(),
        provider,
        cwd,
        notebook: Arc::new(Mutex::new(nb)),
        board: host.board.clone(),
        registry: host.registry.clone(),
        config: host.config.clone(),
        interrupt,
        system_prompt,
        max_steps: 60,
    }))
}

/// Run one turn on a live session. Clears any stale interrupt flag
/// first (e.g. a cancel that arrived between sequential prompts), then
/// records provider usage for `session/query`.
pub async fn run_session_prompt(
    sess: &mut LiveSession,
    prompt: &str,
) -> Result<crate::agent::RunOutcome> {
    sess.clear_interrupt();
    let runner = sess.runner.clone();
    let outcome = runner.run_turn(&mut sess.history, prompt, None).await?;
    sess.last_usage_tokens = Some(outcome.usage_tokens);
    Ok(outcome)
}

/// Create a main agent in the shared registry.
pub async fn create_main_agent(host: &SdkHost, cwd: &Path, title: &str) -> String {
    let mut reg = host.registry.lock().await;
    reg.create_main_agent(cwd, title)
}

/// Registry cwd for `agent_id` (host cwd when the stored cwd is empty),
/// or `None` when the registry has no such agent.
pub async fn registry_agent_cwd(host: &SdkHost, agent_id: &str) -> Option<PathBuf> {
    let reg = host.registry.lock().await;
    let stored = reg.agents.get(agent_id)?.cwd.clone();
    if stored.trim().is_empty() {
        Some(host.cwd.clone())
    } else {
        Some(PathBuf::from(stored))
    }
}

// ---------------- pure JSON-RPC helpers ----------------

pub fn parse_frame(line: &str) -> Option<Value> {
    let line = line.trim();
    if line.is_empty() {
        return None;
    }
    serde_json::from_str(line).ok()
}

pub fn result_frame(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

pub fn error_frame(id: Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

pub fn notification_frame(method: &str, params: Value) -> Value {
    json!({"jsonrpc": "2.0", "method": method, "params": params})
}

pub fn initialize_result() -> Value {
    json!({
        "serverInfo": {"name": "agent0", "version": env!("CARGO_PKG_VERSION")},
        "protocolVersion": "2025-01-01",
    })
}

pub fn query_result(sess: &LiveSession) -> Value {
    json!({
        "sessionId": sess.agent_id,
        "agent_id": sess.agent_id,
        "cwd": sess.cwd.display().to_string(),
        "messages": sess.history.len(),
        "lastUsage": sess.last_usage_tokens,
    })
}

pub async fn write_frame<W>(out: &mut W, frame: &Value) -> Result<()>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    let mut line = serde_json::to_string(frame)?;
    line.push('\n');
    out.write_all(line.as_bytes()).await?;
    out.flush().await?;
    Ok(())
}

pub fn str_param(params: &Value, key: &str) -> Option<String> {
    params
        .get(key)
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
}

/// Effective provider for a prompt: params `provider` (provider id
/// string or partial provider object) looked up in the host config,
/// falling back to the host provider, with params `model` applied.
pub fn provider_override(host: &SdkHost, params: &Value) -> ProviderConfig {
    let mut provider = host.provider.clone();
    match params.get("provider") {
        Some(Value::String(id)) if !id.is_empty() => {
            match host.config.providers.iter().find(|p| p.id == *id) {
                Some(found) => provider = found.clone(),
                None => provider.id = id.clone(),
            }
        }
        Some(obj) if obj.is_object() => {
            if let Some(id) = obj
                .get("id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                // A configured provider wins over partial fields.
                if let Some(found) = host.config.providers.iter().find(|p| p.id == *id) {
                    provider = found.clone();
                } else {
                    provider.id = id.to_string();
                }
            }
            if let Some(model) = obj
                .get("model")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                provider.model = model.to_string();
            }
            if let Some(url) = obj
                .get("base_url")
                .or_else(|| obj.get("baseUrl"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                provider.base_url = url.trim_end_matches('/').to_string();
            }
        }
        _ => {}
    }
    if let Some(model) = params
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        provider.model = model.to_string();
    }
    provider
}

fn title_from_prompt(prompt: &str) -> String {
    let title: String = prompt.chars().take(32).collect();
    if title.trim().is_empty() {
        "sdk session".to_string()
    } else {
        title
    }
}

fn prompt_param_text(params: &Value) -> String {
    // Upstream dsh SDK: {sessionId, contentBlocks:[{type:"text",text},...]}.
    if let Some(blocks) = params.get("contentBlocks").and_then(|v| v.as_array()) {
        let mut out = String::new();
        for b in blocks {
            match b.get("type").and_then(|v| v.as_str()) {
                Some("text") => {
                    if let Some(s) = b.get("text").and_then(|v| v.as_str()) {
                        out.push_str(s);
                    }
                }
                Some("image") => out.push_str("[image]"),
                _ => {
                    if let Some(s) = b.get("text").and_then(|v| v.as_str()) {
                        out.push_str(s);
                    }
                }
            }
        }
        if !out.is_empty() {
            return out;
        }
    }
    match params.get("prompt") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|b| match b.as_str() {
                Some(s) => Some(s.to_string()),
                None => {
                    let ty = b.get("type").and_then(|v| v.as_str());
                    if ty == Some("text") || ty.is_none() {
                        b.get("text").and_then(|v| v.as_str()).map(str::to_string)
                    } else {
                        None
                    }
                }
            })
            .collect(),
        Some(Value::Object(_)) => params
            .get("prompt")
            .and_then(|p| p.get("text"))
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string(),
        _ => params
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string(),
    }
}

/// Find or create the session for a prompt. Existing sessions keep
/// their provider unless override params were given; an id known only
/// to the registry is resumed (fresh system message, preserved
/// notebook); otherwise a new main agent is created and its generated
/// id is returned.
async fn ensure_session(
    host: &SdkHost,
    sessions: &mut HashMap<String, LiveSession>,
    requested: Option<&str>,
    first_prompt: &str,
    provider: ProviderConfig,
    has_override: bool,
) -> Result<String> {
    if let Some(id) = requested {
        if let Some(sess) = sessions.get_mut(id) {
            if has_override {
                let cwd = sess.cwd.clone();
                sess.rebuild(cwd, provider);
            }
            return Ok(id.to_string());
        }
        if let Some(cwd) = registry_agent_cwd(host, id).await {
            let sess = LiveSession::new(host, id.to_string(), cwd, provider)?;
            sessions.insert(id.to_string(), sess);
            return Ok(id.to_string());
        }
        // Unknown id: lazily create the agent+session pair BOUND TO the
        // client-supplied sessionId (upstream SDK identity semantics).
    }
    let cwd = host.cwd.clone();
    let agent_id = create_main_agent(host, &cwd, &title_from_prompt(first_prompt)).await;
    let sess = LiveSession::new(host, agent_id.clone(), cwd, provider)?;
    let key = requested
        .map(|s| s.to_string())
        .unwrap_or_else(|| agent_id.clone());
    sessions.insert(key.clone(), sess);
    Ok(key)
}

pub async fn serve_stdio(host: SdkHost) -> Result<()> {
    let mut sessions: HashMap<String, LiveSession> = HashMap::new();
    let stdin = tokio::io::stdin();
    let mut reader = BufReader::new(stdin);
    let mut stdout = tokio::io::stdout();
    let mut line = String::new();

    loop {
        line.clear();
        if reader.read_line(&mut line).await? == 0 {
            break;
        }
        if line.trim().is_empty() {
            continue;
        }
        let Some(frame) = parse_frame(&line) else {
            write_frame(
                &mut stdout,
                &error_frame(Value::Null, -32700, "parse error"),
            )
            .await?;
            continue;
        };
        if !frame.is_object() {
            write_frame(
                &mut stdout,
                &error_frame(Value::Null, -32600, "invalid request"),
            )
            .await?;
            continue;
        }
        // Frames without `method` are client responses to
        // server->client requests; sequential v1 sends none, so ignore.
        let Some(method) = frame
            .get("method")
            .and_then(|m| m.as_str())
            .map(str::to_string)
        else {
            continue;
        };
        let has_id = frame.get("id").is_some();
        let id = frame.get("id").cloned().unwrap_or(Value::Null);
        let params = frame.get("params").cloned().unwrap_or_else(|| json!({}));
        // Client notifications: ignored, except shutdown.
        if !has_id && method != "shutdown" {
            continue;
        }

        match method.as_str() {
            "initialize" => {
                write_frame(&mut stdout, &result_frame(id, initialize_result())).await?;
            }
            "shutdown" => {
                if has_id {
                    write_frame(&mut stdout, &result_frame(id, json!({}))).await?;
                }
                break;
            }
            "session/prompt" => {
                let prompt_text = prompt_param_text(&params);
                if prompt_text.trim().is_empty() {
                    write_frame(
                        &mut stdout,
                        &error_frame(id, -32602, "invalid params: prompt required"),
                    )
                    .await?;
                    continue;
                }
                let requested =
                    str_param(&params, "sessionId").or_else(|| str_param(&params, "session_id"));
                let effective_provider = provider_override(&host, &params);
                let has_override =
                    params.get("provider").is_some() || params.get("model").is_some();
                let session_id = match ensure_session(
                    &host,
                    &mut sessions,
                    requested.as_deref(),
                    &prompt_text,
                    effective_provider,
                    has_override,
                )
                .await
                {
                    Ok(sid) => sid,
                    Err(e) => {
                        write_frame(&mut stdout, &error_frame(id, -32000, &format!("{e:#}")))
                            .await?;
                        continue;
                    }
                };
                // Take the session out while running so no map borrow
                // is held across the turn.
                let Some(mut sess) = sessions.remove(&session_id) else {
                    write_frame(&mut stdout, &error_frame(id, -32602, "session not found")).await?;
                    continue;
                };
                write_frame(
                    &mut stdout,
                    &notification_frame(
                        "session.status",
                        json!({"sessionId": session_id, "status": "running"}),
                    ),
                )
                .await?;
                match run_session_prompt(&mut sess, &prompt_text).await {
                    Ok(outcome) => {
                        let text = outcome.text.clone();
                        write_frame(
                            &mut stdout,
                            &notification_frame(
                                "session.event",
                                json!({"sessionId": session_id, "kind": "text_delta", "text": text}),
                            ),
                        )
                        .await?;
                        write_frame(
                            &mut stdout,
                            &notification_frame(
                                "session.query.completed",
                                json!({"sessionId": session_id, "usageTokens": outcome.usage_tokens, "compacted": outcome.compacted}),
                            ),
                        )
                        .await?;
                        write_frame(
                            &mut stdout,
                            &notification_frame(
                                "session.status",
                                json!({"sessionId": session_id, "status": "idle"}),
                            ),
                        )
                        .await?;
                        sessions.insert(session_id.clone(), sess);
                        write_frame(
                            &mut stdout,
                            &result_frame(
                                id,
                                json!({"text": text, "sessionId": session_id, "messageId": format!("msg-{}", uuid::Uuid::new_v4().simple())}),
                            ),
                        )
                        .await?;
                    }
                    Err(e) => {
                        sessions.insert(session_id.clone(), sess);
                        write_frame(
                            &mut stdout,
                            &notification_frame(
                                "session.status",
                                json!({"sessionId": session_id, "status": "idle"}),
                            ),
                        )
                        .await?;
                        write_frame(&mut stdout, &error_frame(id, -32000, &format!("{e:#}")))
                            .await?;
                    }
                }
            }
            "session/query" => {
                // Upstream: query submits contentBlocks like prompt and returns
                // {kind:"prompt", messageId}. Info-only query (no blocks) keeps
                // our compat shape below.
                let qtext = prompt_param_text(&params);
                if !qtext.trim().is_empty() {
                    let requested = str_param(&params, "sessionId")
                        .or_else(|| str_param(&params, "session_id"));
                    let effective_provider = provider_override(&host, &params);
                    let has_override =
                        params.get("provider").is_some() || params.get("model").is_some();
                    match ensure_session(
                        &host,
                        &mut sessions,
                        requested.as_deref(),
                        &qtext,
                        effective_provider,
                        has_override,
                    )
                    .await
                    {
                        Ok(session_id) => {
                            if let Some(mut sess) = sessions.remove(&session_id) {
                                match run_session_prompt(&mut sess, &qtext).await {
                                    Ok(outcome) => {
                                        let text = outcome.text.clone();
                                        let mid = format!("msg-{}", uuid::Uuid::new_v4().simple());
                                        sessions.insert(session_id.clone(), sess);
                                        write_frame(
                                            &mut stdout,
                                            &result_frame(
                                                id,
                                                json!({"kind": "prompt", "messageId": mid, "sessionId": session_id, "text": text}),
                                            ),
                                        )
                                        .await?;
                                    }
                                    Err(e) => {
                                        sessions.insert(session_id.clone(), sess);
                                        write_frame(
                                            &mut stdout,
                                            &error_frame(id, -32000, &format!("{e:#}")),
                                        )
                                        .await?;
                                    }
                                }
                            } else {
                                write_frame(
                                    &mut stdout,
                                    &error_frame(id, -32602, "session not found"),
                                )
                                .await?;
                            }
                        }
                        Err(e) => {
                            write_frame(&mut stdout, &error_frame(id, -32000, &format!("{e:#}")))
                                .await?;
                        }
                    }
                    continue;
                }
                match str_param(&params, "sessionId").or_else(|| str_param(&params, "session_id")) {
                    Some(sid) => match sessions.get(&sid) {
                        Some(sess) => {
                            let result = query_result(sess);
                            write_frame(&mut stdout, &result_frame(id, result)).await?;
                        }
                        None => {
                            write_frame(&mut stdout, &error_frame(id, -32602, "session not found"))
                                .await?;
                        }
                    },
                    None => {
                        write_frame(
                            &mut stdout,
                            &error_frame(id, -32602, "invalid params: sessionId required"),
                        )
                        .await?;
                    }
                }
            }
            "session/resume" => {
                match str_param(&params, "sessionId").or_else(|| str_param(&params, "session_id")) {
                    Some(sid) if sessions.contains_key(&sid) => {
                        write_frame(
                            &mut stdout,
                            &result_frame(id, json!({"sessionId": sid, "resumed": true})),
                        )
                        .await?;
                    }
                    Some(sid) => match registry_agent_cwd(&host, &sid).await {
                        Some(registry_cwd) => {
                            let cwd = str_param(&params, "cwd")
                                .map(PathBuf::from)
                                .unwrap_or(registry_cwd);
                            match LiveSession::new(&host, sid.clone(), cwd, host.provider.clone()) {
                                Ok(sess) => {
                                    sessions.insert(sid.clone(), sess);
                                    write_frame(
                                        &mut stdout,
                                        &result_frame(
                                            id,
                                            json!({"sessionId": sid, "resumed": true}),
                                        ),
                                    )
                                    .await?;
                                }
                                Err(e) => {
                                    write_frame(
                                        &mut stdout,
                                        &error_frame(id, -32000, &format!("{e:#}")),
                                    )
                                    .await?;
                                }
                            }
                        }
                        None => {
                            write_frame(&mut stdout, &error_frame(id, -32602, "session not found"))
                                .await?;
                        }
                    },
                    None => {
                        write_frame(
                            &mut stdout,
                            &error_frame(id, -32602, "invalid params: sessionId required"),
                        )
                        .await?;
                    }
                }
            }
            "session/wait" => {
                // Sequential server: prompts run to completion before
                // the next line is read, so nothing is ever in flight
                // here. Any `timeoutMs` is accepted and ignored.
                write_frame(&mut stdout, &result_frame(id, json!({"idle": true}))).await?;
            }
            "session/working-directory/get" => {
                match str_param(&params, "sessionId").or_else(|| str_param(&params, "session_id")) {
                    Some(sid) => match sessions.get(&sid) {
                        Some(sess) => {
                            let cwd = sess.cwd.display().to_string();
                            write_frame(&mut stdout, &result_frame(id, json!({"cwd": cwd})))
                                .await?;
                        }
                        None => {
                            write_frame(&mut stdout, &error_frame(id, -32602, "session not found"))
                                .await?;
                        }
                    },
                    None => {
                        write_frame(
                            &mut stdout,
                            &error_frame(id, -32602, "invalid params: sessionId required"),
                        )
                        .await?;
                    }
                }
            }
            "session/working-directory/set" => {
                let sid =
                    str_param(&params, "sessionId").or_else(|| str_param(&params, "session_id"));
                let new_cwd = str_param(&params, "path")
                    .or_else(|| str_param(&params, "cwd"))
                    .map(PathBuf::from);
                match (sid, new_cwd) {
                    (Some(sid), Some(new_cwd)) => {
                        // Relative paths resolve against the session's cwd (upstream).
                        let new_cwd = if new_cwd.is_absolute() {
                            new_cwd
                        } else {
                            let base = sessions
                                .get(&sid)
                                .map(|s| s.cwd.clone())
                                .unwrap_or_else(|| host.cwd.clone());
                            base.join(&new_cwd)
                        };
                        if !sessions.contains_key(&sid) {
                            // Resume from the registry directly at the new cwd.
                            match registry_agent_cwd(&host, &sid).await {
                                Some(_) => {
                                    match LiveSession::new(
                                        &host,
                                        sid.clone(),
                                        new_cwd.clone(),
                                        host.provider.clone(),
                                    ) {
                                        Ok(sess) => {
                                            sessions.insert(sid.clone(), sess);
                                        }
                                        Err(e) => {
                                            write_frame(
                                                &mut stdout,
                                                &error_frame(id, -32000, &format!("{e:#}")),
                                            )
                                            .await?;
                                            continue;
                                        }
                                    }
                                }
                                None => {
                                    write_frame(
                                        &mut stdout,
                                        &error_frame(id, -32602, "session not found"),
                                    )
                                    .await?;
                                    continue;
                                }
                            }
                        }
                        if let Some(sess) = sessions.get_mut(&sid) {
                            let provider = sess.provider.clone();
                            sess.rebuild(new_cwd.clone(), provider);
                        }
                        write_frame(
                            &mut stdout,
                            &result_frame(
                                id,
                                json!({"cwd": new_cwd.display().to_string(), "sessionId": sid}),
                            ),
                        )
                        .await?;
                    }
                    _ => {
                        write_frame(
                            &mut stdout,
                            &error_frame(id, -32602, "invalid params: sessionId and path required"),
                        )
                        .await?;
                    }
                }
            }
            // Custom client responses to (never sent in v1)
            // server->client approval / user-question requests.
            "approval/response" | "user-question/response" => {}
            _ => {
                write_frame(&mut stdout, &error_frame(id, -32601, "method not found")).await?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_frame_valid_and_invalid() {
        let v = parse_frame(r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#).unwrap();
        assert_eq!(v["method"], "initialize");
        assert_eq!(v["id"], 1);
        assert!(parse_frame("not json").is_none());
        assert!(parse_frame("  ").is_none());
        assert!(parse_frame("").is_none());
    }

    #[test]
    fn result_frame_shape() {
        let f = result_frame(json!(7), json!({"ok": true}));
        assert_eq!(f["jsonrpc"], "2.0");
        assert_eq!(f["id"], 7);
        assert_eq!(f["result"]["ok"], true);
        assert!(f.get("error").is_none());
    }

    #[test]
    fn error_frame_shape() {
        let f = error_frame(json!("abc"), -32601, "method not found");
        assert_eq!(f["jsonrpc"], "2.0");
        assert_eq!(f["id"], "abc");
        assert_eq!(f["error"]["code"], -32601);
        assert_eq!(f["error"]["message"], "method not found");
        assert!(f.get("result").is_none());
    }

    #[test]
    fn initialize_result_shape() {
        let r = initialize_result();
        assert_eq!(r["serverInfo"]["name"], "agent0");
        assert_eq!(r["serverInfo"]["version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(r["protocolVersion"], "2025-01-01");
    }

    #[test]
    fn notification_frame_shape() {
        let f = notification_frame("session.status", json!({"status": "idle"}));
        assert_eq!(f["method"], "session.status");
        assert_eq!(f["params"]["status"], "idle");
        assert!(f.get("id").is_none());
    }

    #[test]
    fn title_truncates_to_32_chars() {
        let long = "é".repeat(50);
        let t = title_from_prompt(&long);
        assert_eq!(t.chars().count(), 32);
        assert_eq!(title_from_prompt("   "), "sdk session");
        assert_eq!(title_from_prompt("hello world"), "hello world");
    }

    #[test]
    fn prompt_param_text_extracts_string_and_blocks() {
        assert_eq!(prompt_param_text(&json!({"prompt": "hello"})), "hello");
        assert_eq!(
            prompt_param_text(&json!({"prompt": [
                {"type": "text", "text": "a"},
                {"type": "image", "data": "x"},
                {"type": "text", "text": "b"},
            ]})),
            "ab"
        );
        assert_eq!(prompt_param_text(&json!({})), "");
    }
}
