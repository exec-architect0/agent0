//! LLM provider clients: OpenAI-compatible (streaming SSE), Anthropic
//! Messages, Google Gemini. One unified internal vocabulary
//! (ChatMessage / ToolCall / ToolDef) — the dsh `ctx.llm` adapter seam in Rust.

use crate::config::{truncate, Protocol, ProviderConfig};
use anyhow::{anyhow, Context, Result};
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::mpsc;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatMessage {
    pub role: String, // system|user|assistant|tool
    #[serde(default)]
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn system(s: &str) -> Self {
        Self {
            role: "system".into(),
            content: s.into(),
            tool_calls: vec![],
            tool_call_id: None,
        }
    }
    pub fn user(s: &str) -> Self {
        Self {
            role: "user".into(),
            content: s.into(),
            tool_calls: vec![],
            tool_call_id: None,
        }
    }
    pub fn assistant(s: &str) -> Self {
        Self {
            role: "assistant".into(),
            content: s.into(),
            tool_calls: vec![],
            tool_call_id: None,
        }
    }
    pub fn tool_result(id: &str, content: &str) -> Self {
        Self {
            role: "tool".into(),
            content: content.into(),
            tool_calls: vec![],
            tool_call_id: Some(id.into()),
        }
    }
    pub fn estimate_tokens(&self) -> usize {
        crate::config::estimate_tokens(&self.content)
            + self
                .tool_calls
                .iter()
                .map(|t| {
                    crate::config::estimate_tokens(&t.name)
                        + crate::config::estimate_tokens(&t.arguments.to_string())
                })
                .sum::<usize>()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Debug, Clone)]
pub struct AssistantReply {
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
    pub usage_tokens: Option<usize>,
    /// Model reasoning/thinking text (OpenAI `reasoning_content`/`reasoning`,
    /// Anthropic `thinking`, Gemini `thought` parts). Empty when the provider
    /// returned none. Streaming replies also populate it (accumulated), even
    /// though streamed deltas were already forwarded as `REASON:` markers.
    pub reasoning: String,
}

/// Channel marker for one streamed reasoning delta (TUI consumes markers
/// out-of-band; they never enter chat history).
pub(crate) fn reasoning_marker(text: &str) -> String {
    format!("\u{1}REASON:{text}")
}

/// Extract reasoning text from a provider value: plain string, or an
/// object/array carrying `text`/`content` strings (some OpenAI-compatible
/// gateways nest it). Empty string when absent.
fn reasoning_text_from_value(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(items) => items.iter().map(reasoning_text_from_value).collect(),
        Value::Object(_) => ["text", "content"]
            .iter()
            .filter_map(|k| v.get(*k))
            .map(reasoning_text_from_value)
            .collect(),
        _ => String::new(),
    }
}

fn client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .build()?)
}

fn http_err(status: reqwest::StatusCode, body: &str) -> anyhow::Error {
    anyhow!("provider HTTP {}: {}", status, truncate(body, 4000))
}

fn apply_extra_headers(
    mut req: reqwest::RequestBuilder,
    prov: &ProviderConfig,
) -> reqwest::RequestBuilder {
    for (k, v) in &prov.headers {
        req = req.header(k, v);
    }
    if prov.id == "openrouter" {
        req = req
            .header("HTTP-Referer", "https://github.com/exec-architect0/agent0")
            .header("X-Title", "agent0");
    }
    req
}

/// Apply reasoning/thinking controls to an outbound request body.
///
/// Protocol inferred from body shape: `contents` => Gemini (uses
/// `generationConfig`, intentionally untouched), `max_tokens` => Anthropic
/// extended thinking, otherwise OpenAI-compatible `reasoning_effort`.
/// `reasoning: Some(false)` explicitly disables.
pub fn apply_reasoning_controls(body: &mut Value, effort: Option<&str>, reasoning: Option<bool>) {
    if !body.is_object() {
        return;
    }
    let enabled = reasoning.unwrap_or(effort.is_some());
    let level = effort
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("medium")
        .to_ascii_lowercase();

    if body.get("contents").is_some() {
        return;
    }
    if body.get("max_tokens").is_some() {
        if !enabled {
            if let Some(obj) = body.as_object_mut() {
                obj.remove("thinking");
            }
            return;
        }
        let budget = match level.as_str() {
            "low" | "minimal" => 1024,
            "high" => 8192,
            "xhigh" | "max" | "ultra" => 16_384,
            _ => 4096,
        };
        if let Some(obj) = body.as_object_mut() {
            obj.insert(
                "thinking".to_string(),
                json!({"type":"enabled","budget_tokens":budget}),
            );
            let needed = budget + 1024;
            let current = obj.get("max_tokens").and_then(Value::as_u64).unwrap_or(0);
            if current < needed {
                obj.insert("max_tokens".to_string(), json!(needed));
            }
        }
    } else if body.get("messages").is_some() {
        if enabled {
            body["reasoning_effort"] = json!(level);
        } else if let Some(obj) = body.as_object_mut() {
            obj.remove("reasoning_effort");
        }
    }
}

/// Unified completion. If `tx` is Some, providers stream text deltas
/// (OpenAI-compatible SSE, Anthropic SSE, Gemini `alt=sse`).
pub async fn complete(
    prov: &ProviderConfig,
    messages: &[ChatMessage],
    tools: &[ToolDef],
    tx: Option<mpsc::Sender<String>>,
) -> Result<AssistantReply> {
    match prov.protocol {
        Protocol::OpenAi => complete_openai(prov, messages, tools, tx).await,
        Protocol::Anthropic => complete_anthropic(prov, messages, tools, tx).await,
        Protocol::Gemini => complete_gemini(prov, messages, tools, tx).await,
    }
}

// ---------------- OpenAI-compatible ----------------

fn openai_messages(messages: &[ChatMessage]) -> Value {
    let arr: Vec<Value> = messages.iter().map(|m| {
        if m.role == "tool" {
            json!({"role":"tool","tool_call_id": m.tool_call_id.clone().unwrap_or_default(), "content": m.content})
        } else if !m.tool_calls.is_empty() {
            json!({"role":"assistant","content": if m.content.is_empty() { Value::Null } else { json!(m.content) },
                   "tool_calls": m.tool_calls.iter().map(|t| json!({"id":t.id,"type":"function","function":{"name":t.name,"arguments": t.arguments.to_string()}})).collect::<Vec<_>>()})
        } else {
            json!({"role": m.role, "content": m.content})
        }
    }).collect();
    Value::Array(arr)
}

fn openai_tools(tools: &[ToolDef]) -> Value {
    json!(tools.iter().map(|t| json!({"type":"function","function":{"name":t.name,"description":t.description,"parameters":t.parameters}})).collect::<Vec<_>>())
}

fn parse_tool_args(raw: &str) -> Value {
    serde_json::from_str(raw).unwrap_or_else(|_| json!({"_raw": raw}))
}

async fn complete_openai(
    prov: &ProviderConfig,
    messages: &[ChatMessage],
    tools: &[ToolDef],
    tx: Option<mpsc::Sender<String>>,
) -> Result<AssistantReply> {
    let url = format!("{}/chat/completions", prov.base_url.trim_end_matches('/'));
    let streaming = tx.is_some();
    let mut body = json!({
        "model": prov.model,
        "messages": openai_messages(messages),
        "stream": streaming,
    });
    if !tools.is_empty() {
        body["tools"] = openai_tools(tools);
        body["tool_choice"] = json!("auto");
    }
    if streaming {
        body["stream_options"] = json!({"include_usage": true});
    }
    let mut req = client()?.post(&url).json(&body);
    if !prov.api_key.is_empty() {
        req = req.bearer_auth(&prov.api_key);
    }
    req = apply_extra_headers(req, prov);
    let resp = req
        .send()
        .await
        .with_context(|| format!("POST {url} (model {})", prov.model))?;
    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err(http_err(status, &text));
    }
    if streaming {
        complete_openai_stream(prov, resp, tx.unwrap()).await
    } else {
        let v: Value = resp.json().await.context("parse OpenAI response")?;
        Ok(parse_openai_reply(&v))
    }
}

pub fn parse_openai_reply(v: &Value) -> AssistantReply {
    let msg = v
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .cloned()
        .unwrap_or(Value::Null);
    let text = msg
        .get("content")
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();
    let mut tool_calls = Vec::new();
    if let Some(arr) = msg.get("tool_calls").and_then(|a| a.as_array()) {
        for tc in arr {
            let name = tc
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .unwrap_or("")
                .to_string();
            if name.is_empty() {
                continue;
            }
            let args_raw = tc.get("function").and_then(|f| f.get("arguments"));
            let arguments = match args_raw {
                Some(Value::String(s)) => parse_tool_args(s),
                Some(other) => other.clone(),
                None => json!({}),
            };
            tool_calls.push(ToolCall {
                id: tc
                    .get("id")
                    .and_then(|i| i.as_str())
                    .unwrap_or("")
                    .to_string(),
                name,
                arguments,
            });
        }
    }
    let usage = v
        .get("usage")
        .and_then(|u| u.get("total_tokens"))
        .and_then(|t| t.as_u64())
        .map(|n| n as usize);
    let reasoning = ["reasoning_content", "reasoning"]
        .iter()
        .filter_map(|k| msg.get(*k))
        .map(reasoning_text_from_value)
        .find(|s| !s.is_empty())
        .unwrap_or_default();
    AssistantReply {
        text,
        tool_calls,
        usage_tokens: usage,
        reasoning,
    }
}

/// Pure, line-based OpenAI-compatible SSE accumulator (unit-tested).
#[derive(Debug, Default)]
pub(crate) struct OpenAiStreamState {
    pub text: String,
    pub reasoning: String,
    pub usage_tokens: Option<usize>,
    // index -> (id, name, args_string)
    tool_map: std::collections::BTreeMap<usize, (String, String, String)>,
}

/// OpenAI-compatible reasoning delta (`reasoning_content`, else `reasoning`).
fn openai_reasoning_delta(delta: &Value) -> Option<String> {
    for key in ["reasoning_content", "reasoning"] {
        if let Some(v) = delta.get(key) {
            let text = reasoning_text_from_value(v);
            if !text.is_empty() {
                return Some(text);
            }
        }
    }
    None
}

impl OpenAiStreamState {
    /// Apply one SSE line; returns the content delta to forward, if any
    /// (legacy single-value form; reasoning markers are dropped here —
    /// use [`Self::apply_line_multi`] to forward them).
    pub(crate) fn apply_line(&mut self, raw_line: &str) -> Option<String> {
        self.apply_line_multi(raw_line)
            .into_iter()
            .find(|s| !s.starts_with('\u{1}'))
    }

    /// Apply one SSE line; returns every channel message to forward, in
    /// order: a `\u{1}REASON:<text>` marker for a reasoning delta and/or the
    /// plain content delta.
    pub(crate) fn apply_line_multi(&mut self, raw_line: &str) -> Vec<String> {
        let line = raw_line.trim();
        let Some(data) = line.strip_prefix("data:") else {
            return Vec::new();
        };
        let data = data.trim();
        if data == "[DONE]" {
            return Vec::new();
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            return Vec::new();
        };
        if let Some(u) = v
            .get("usage")
            .and_then(|u| u.get("total_tokens"))
            .and_then(|n| n.as_u64())
        {
            self.usage_tokens = Some(u as usize);
        }
        let Some(delta) = v
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("delta"))
        else {
            return Vec::new();
        };
        let mut forwarded: Vec<String> = Vec::new();
        if let Some(reasoning) = openai_reasoning_delta(delta) {
            self.reasoning.push_str(&reasoning);
            forwarded.push(reasoning_marker(&reasoning));
        }
        if let Some(content) = delta.get("content").and_then(|c| c.as_str()) {
            self.text.push_str(content);
            forwarded.push(content.to_string());
        }
        if let Some(arr) = delta.get("tool_calls").and_then(|a| a.as_array()) {
            for tc in arr {
                let idx = tc
                    .get("index")
                    .and_then(|i| i.as_u64())
                    .unwrap_or(self.tool_map.len() as u64) as usize;
                let e = self
                    .tool_map
                    .entry(idx)
                    .or_insert_with(|| (String::new(), String::new(), String::new()));
                if let Some(id) = tc.get("id").and_then(|i| i.as_str()) {
                    if !id.is_empty() {
                        e.0 = id.to_string();
                    }
                }
                if let Some(f) = tc.get("function") {
                    if let Some(n) = f.get("name").and_then(|n| n.as_str()) {
                        e.1.push_str(n);
                    }
                    if let Some(a) = f.get("arguments").and_then(|a| a.as_str()) {
                        e.2.push_str(a);
                    }
                }
            }
        }
        forwarded
    }

    pub(crate) fn finish(self) -> AssistantReply {
        let tool_calls = self
            .tool_map
            .into_values()
            .filter(|(_, n, _)| !n.is_empty())
            .map(|(id, name, args)| ToolCall {
                id: if id.is_empty() {
                    format!("call_{}", uuid::Uuid::new_v4().simple())
                } else {
                    id
                },
                name,
                arguments: parse_tool_args(&args),
            })
            .collect();
        AssistantReply {
            text: self.text,
            tool_calls,
            usage_tokens: self.usage_tokens,
            reasoning: self.reasoning,
        }
    }
}

pub(crate) fn parse_openai_sse_line(line: &str, state: &mut OpenAiStreamState) -> Option<String> {
    state.apply_line(line)
}

async fn complete_openai_stream(
    _prov: &ProviderConfig,
    resp: reqwest::Response,
    tx: mpsc::Sender<String>,
) -> Result<AssistantReply> {
    let mut stream = resp.bytes_stream();
    let mut buffer = String::new();
    let mut state = OpenAiStreamState::default();
    while let Some(chunk) = stream.next().await {
        let bytes = chunk.context("stream chunk")?;
        buffer.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(nl) = buffer.find('\n') {
            let line: String = buffer.drain(..=nl).collect();
            for text in state.apply_line_multi(&line) {
                let _ = tx.send(text).await;
            }
        }
    }
    // Flush a trailing line with no newline (parity with Anthropic/Gemini).
    if !buffer.is_empty() {
        for text in state.apply_line_multi(&buffer) {
            let _ = tx.send(text).await;
        }
    }
    Ok(state.finish())
}

// ---------------- Anthropic ----------------

fn anthropic_convert(messages: &[ChatMessage]) -> (String, Vec<Value>) {
    let mut system = String::new();
    let mut out: Vec<Value> = Vec::new();
    for m in messages {
        match m.role.as_str() {
            "system" => {
                if !system.is_empty() {
                    system.push('\n');
                }
                system.push_str(&m.content);
            }
            "tool" => {
                out.push(json!({"role":"user","content":[{"type":"tool_result","tool_use_id": m.tool_call_id.clone().unwrap_or_default(), "content": m.content}]}));
            }
            "assistant" => {
                if m.tool_calls.is_empty() {
                    out.push(json!({"role":"assistant","content": m.content}));
                } else {
                    let mut blocks: Vec<Value> = Vec::new();
                    if !m.content.is_empty() {
                        blocks.push(json!({"type":"text","text": m.content}));
                    }
                    for tc in &m.tool_calls {
                        blocks.push(json!({"type":"tool_use","id": tc.id, "name": tc.name, "input": tc.arguments}));
                    }
                    out.push(json!({"role":"assistant","content": blocks}));
                }
            }
            _ => {
                // merge consecutive tool_result/user handled by API tolerantly
                if let Some(last) = out.last_mut().filter(|l: &&mut Value| {
                    l.get("role").and_then(|r| r.as_str()) == Some("user")
                        && l.get("content")
                            .and_then(|c| c.as_array())
                            .map(|a| {
                                a.iter().any(|b| {
                                    b.get("type").and_then(|t| t.as_str()) == Some("tool_result")
                                })
                            })
                            .unwrap_or(false)
                }) {
                    if let Some(arr) = last.get_mut("content").and_then(|c| c.as_array_mut()) {
                        arr.push(json!({"type":"text","text": m.content}));
                        continue;
                    }
                }
                out.push(json!({"role":"user","content": m.content}));
            }
        }
    }
    (system, out)
}

#[derive(Debug, Default)]
struct AnthropicBlock {
    id: String,
    name: String,
    args: String,
}

/// Pure, line-based Anthropic SSE accumulator (unit-tested).
#[derive(Debug, Default)]
pub(crate) struct AnthropicStreamState {
    pub text: String,
    pub reasoning: String,
    pub input_tokens: Option<usize>,
    pub output_tokens: Option<usize>,
    pub finished: bool,
    blocks: std::collections::BTreeMap<usize, AnthropicBlock>,
}

impl AnthropicStreamState {
    /// Apply one SSE line; returns text_delta payload to forward, if any
    /// (legacy single-value form; reasoning markers are dropped here —
    /// use [`Self::apply_line_multi`] to forward them).
    pub(crate) fn apply_line(&mut self, raw_line: &str) -> Option<String> {
        self.apply_line_multi(raw_line)
            .into_iter()
            .find(|s| !s.starts_with('\u{1}'))
    }

    /// Apply one SSE line; returns every channel message to forward: a
    /// `\u{1}REASON:<text>` marker for `thinking_delta`, else the plain
    /// text delta.
    pub(crate) fn apply_line_multi(&mut self, raw_line: &str) -> Vec<String> {
        let line = raw_line.trim();
        let data = line.strip_prefix("data:").map(|d| d.trim()).unwrap_or(line);
        if data.is_empty() || data == "[DONE]" {
            return Vec::new();
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            return Vec::new();
        };
        match v.get("type").and_then(|t| t.as_str()) {
            Some("message_start") => {
                let usage = v
                    .get("usage")
                    .or_else(|| v.get("message").and_then(|m| m.get("usage")));
                if let Some(u) = usage {
                    if let Some(n) = u.get("input_tokens").and_then(|n| n.as_u64()) {
                        self.input_tokens = Some(n as usize);
                    }
                    if let Some(n) = u.get("output_tokens").and_then(|n| n.as_u64()) {
                        self.output_tokens = Some(n as usize);
                    }
                }
            }
            Some("content_block_start") => {
                if let Some(cb) = v.get("content_block") {
                    if cb.get("type").and_then(|t| t.as_str()) == Some("tool_use") {
                        let idx = v.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;
                        let args = match cb.get("input") {
                            Some(input) if input != &json!({}) => input.to_string(),
                            _ => String::new(),
                        };
                        self.blocks.insert(
                            idx,
                            AnthropicBlock {
                                id: cb
                                    .get("id")
                                    .and_then(|i| i.as_str())
                                    .unwrap_or("")
                                    .to_string(),
                                name: cb
                                    .get("name")
                                    .and_then(|n| n.as_str())
                                    .unwrap_or("")
                                    .to_string(),
                                args,
                            },
                        );
                    }
                }
            }
            Some("content_block_delta") => {
                let idx = v.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;
                if let Some(delta) = v.get("delta") {
                    match delta.get("type").and_then(|t| t.as_str()) {
                        Some("text_delta") => {
                            let t = delta.get("text").and_then(|t| t.as_str()).unwrap_or("");
                            self.text.push_str(t);
                            return vec![t.to_string()];
                        }
                        Some("thinking_delta") => {
                            let t = delta
                                .get("thinking")
                                .and_then(|t| t.as_str())
                                .filter(|s| !s.is_empty())
                                .or_else(|| delta.get("text").and_then(|t| t.as_str()))
                                .unwrap_or("");
                            if !t.is_empty() {
                                self.reasoning.push_str(t);
                                return vec![reasoning_marker(t)];
                            }
                        }
                        Some("input_json_delta") => {
                            let frag = delta
                                .get("partial_json")
                                .and_then(|p| p.as_str())
                                .unwrap_or("");
                            self.blocks.entry(idx).or_default().args.push_str(frag);
                        }
                        _ => {}
                    }
                }
            }
            Some("message_delta") => {
                if let Some(u) = v.get("usage") {
                    if let Some(n) = u.get("input_tokens").and_then(|n| n.as_u64()) {
                        self.input_tokens = Some(n as usize);
                    }
                    if let Some(n) = u.get("output_tokens").and_then(|n| n.as_u64()) {
                        self.output_tokens = Some(n as usize);
                    }
                }
            }
            Some("message_stop") => {
                self.finished = true;
            }
            _ => {}
        }
        Vec::new()
    }

    pub(crate) fn finish(self) -> AssistantReply {
        let tool_calls = self
            .blocks
            .into_values()
            .filter(|b| !b.name.is_empty())
            .map(|b| ToolCall {
                id: if b.id.is_empty() {
                    format!("call_{}", uuid::Uuid::new_v4().simple())
                } else {
                    b.id
                },
                name: b.name,
                arguments: if b.args.trim().is_empty() {
                    json!({})
                } else {
                    parse_tool_args(&b.args)
                },
            })
            .collect();
        let usage_tokens = match (self.input_tokens, self.output_tokens) {
            (Some(a), Some(b)) => Some(a + b),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        AssistantReply {
            text: self.text,
            tool_calls,
            usage_tokens,
            reasoning: self.reasoning,
        }
    }
}

pub(crate) fn parse_anthropic_sse_line(
    line: &str,
    state: &mut AnthropicStreamState,
) -> Option<String> {
    state.apply_line(line)
}

/// Alias matching the `parse_*_sse_data` naming used for the other parsers.
pub(crate) fn parse_anthropic_sse_data(
    line: &str,
    state: &mut AnthropicStreamState,
) -> Option<String> {
    state.apply_line(line)
}

async fn complete_anthropic_stream(
    resp: reqwest::Response,
    tx: mpsc::Sender<String>,
) -> Result<AssistantReply> {
    let mut stream = resp.bytes_stream();
    let mut buffer = String::new();
    let mut state = AnthropicStreamState::default();
    while let Some(chunk) = stream.next().await {
        let bytes = chunk.context("stream chunk")?;
        buffer.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(nl) = buffer.find('\n') {
            let line: String = buffer.drain(..=nl).collect();
            for text in state.apply_line_multi(&line) {
                let _ = tx.send(text).await;
            }
        }
    }
    if !buffer.is_empty() {
        for text in state.apply_line_multi(&buffer) {
            let _ = tx.send(text).await;
        }
    }
    Ok(state.finish())
}

async fn complete_anthropic(
    prov: &ProviderConfig,
    messages: &[ChatMessage],
    tools: &[ToolDef],
    tx: Option<mpsc::Sender<String>>,
) -> Result<AssistantReply> {
    let url = format!("{}/messages", prov.base_url.trim_end_matches('/'));
    let (system, msgs) = anthropic_convert(messages);
    let mut body = json!({"model": prov.model, "max_tokens": 16384, "messages": msgs});
    if tx.is_some() {
        body["stream"] = json!(true);
    }
    if !system.is_empty() {
        body["system"] = json!(system);
    }
    if !tools.is_empty() {
        body["tools"] = json!(tools
            .iter()
            .map(|t| json!({"name":t.name,"description":t.description,"input_schema":t.parameters}))
            .collect::<Vec<_>>());
    }
    let mut req = client()?
        .post(&url)
        .json(&body)
        .header("anthropic-version", "2023-06-01");
    if !prov.api_key.is_empty() {
        req = req.header("x-api-key", &prov.api_key);
    }
    req = apply_extra_headers(req, prov);
    let resp = req.send().await.with_context(|| format!("POST {url}"))?;
    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err(http_err(status, &text));
    }
    if let Some(tx) = tx {
        return complete_anthropic_stream(resp, tx).await;
    }
    let v: Value = resp.json().await.context("parse Anthropic response")?;
    Ok(parse_anthropic_reply(&v))
}

/// Pure Anthropic non-streaming reply parser (`thinking` blocks -> reasoning).
pub fn parse_anthropic_reply(v: &Value) -> AssistantReply {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    if let Some(blocks) = v.get("content").and_then(|c| c.as_array()) {
        for b in blocks {
            match b.get("type").and_then(|t| t.as_str()) {
                Some("text") => text.push_str(b.get("text").and_then(|t| t.as_str()).unwrap_or("")),
                Some("thinking") => reasoning.push_str(
                    b.get("thinking")
                        .and_then(|t| t.as_str())
                        .filter(|s| !s.is_empty())
                        .or_else(|| b.get("text").and_then(|t| t.as_str()))
                        .unwrap_or(""),
                ),
                Some("tool_use") => tool_calls.push(ToolCall {
                    id: b
                        .get("id")
                        .and_then(|i| i.as_str())
                        .unwrap_or("")
                        .to_string(),
                    name: b
                        .get("name")
                        .and_then(|n| n.as_str())
                        .unwrap_or("")
                        .to_string(),
                    arguments: b.get("input").cloned().unwrap_or(json!({})),
                }),
                _ => {}
            }
        }
    }
    let usage = v
        .get("usage")
        .and_then(|u| u.get("input_tokens"))
        .and_then(|t| t.as_u64())
        .zip(
            v.get("usage")
                .and_then(|u| u.get("output_tokens"))
                .and_then(|t| t.as_u64()),
        )
        .map(|(a, b)| (a + b) as usize);
    AssistantReply {
        text,
        tool_calls,
        usage_tokens: usage,
        reasoning,
    }
}

// ---------------- Gemini ----------------

fn gemini_convert(messages: &[ChatMessage]) -> (String, Vec<Value>) {
    let mut system = String::new();
    let mut contents: Vec<Value> = Vec::new();
    // Gemini functionResponse needs the function *name*, but tool messages
    // only carry the call id — map id -> name from earlier assistant calls.
    let mut id_to_name: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    for m in messages {
        match m.role.as_str() {
            "system" => {
                if !system.is_empty() {
                    system.push('\n');
                }
                system.push_str(&m.content);
            }
            "tool" => {
                let call_id = m.tool_call_id.clone().unwrap_or_default();
                let name = id_to_name.get(&call_id).cloned().unwrap_or(call_id);
                contents.push(json!({"role":"user","parts":[{"functionResponse":{"name": name, "response":{"result": m.content}}}]}));
            }
            "assistant" => {
                for tc in &m.tool_calls {
                    if !tc.id.is_empty() {
                        id_to_name.insert(tc.id.clone(), tc.name.clone());
                    }
                }
                let mut parts: Vec<Value> = Vec::new();
                if !m.content.is_empty() {
                    parts.push(json!({"text": m.content}));
                }
                for tc in &m.tool_calls {
                    parts.push(json!({"functionCall":{"name": tc.name, "args": tc.arguments}}));
                }
                contents.push(json!({"role":"model","parts": parts}));
            }
            _ => contents.push(json!({"role":"user","parts":[{"text": m.content}]})),
        }
    }
    (system, contents)
}

/// Pure, line-based Gemini SSE accumulator (unit-tested).
#[derive(Debug, Default)]
pub(crate) struct GeminiStreamState {
    pub text: String,
    pub reasoning: String,
    pub usage_tokens: Option<usize>,
    calls: Vec<(String, Value)>,
}

impl GeminiStreamState {
    /// Apply one SSE line; returns concatenated text delta to forward, if any.
    pub(crate) fn apply_line(&mut self, raw_line: &str) -> Option<String> {
        let line = raw_line.trim();
        let data = line.strip_prefix("data:").map(|d| d.trim()).unwrap_or(line);
        if data.is_empty() || data == "[DONE]" {
            return None;
        }
        let v: Value = serde_json::from_str(data).ok()?;
        if let Some(n) = v
            .get("usageMetadata")
            .and_then(|u| u.get("totalTokenCount"))
            .and_then(|n| n.as_u64())
        {
            self.usage_tokens = Some(n as usize);
        }
        let mut delta_text = String::new();
        if let Some(parts) = v
            .get("candidates")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("content"))
            .and_then(|c| c.get("parts"))
            .and_then(|p| p.as_array())
        {
            for part in parts {
                // `thought` parts are reasoning, not main text: accumulate
                // them separately (Runner forwards one post-complete marker).
                if part.get("thought").and_then(|t| t.as_bool()) == Some(true) {
                    if let Some(t) = part.get("text").and_then(|t| t.as_str()) {
                        self.reasoning.push_str(t);
                    }
                    continue;
                }
                if let Some(t) = part.get("text").and_then(|t| t.as_str()) {
                    self.text.push_str(t);
                    delta_text.push_str(t);
                }
                if let Some(fc) = part.get("functionCall") {
                    let name = fc.get("name").and_then(|n| n.as_str()).unwrap_or("");
                    if name.is_empty() {
                        continue;
                    }
                    let args = fc.get("args").cloned().unwrap_or(json!({}));
                    if let Some((_, existing)) = self.calls.iter_mut().find(|(n, _)| n == name) {
                        match (&mut *existing, &args) {
                            (Value::Object(dst), Value::Object(src)) => {
                                for (k, val) in src {
                                    dst.insert(k.clone(), val.clone());
                                }
                            }
                            (slot, _) => *slot = args,
                        }
                    } else {
                        self.calls.push((name.to_string(), args));
                    }
                }
            }
        }
        if delta_text.is_empty() {
            None
        } else {
            Some(delta_text)
        }
    }

    pub(crate) fn finish(self) -> AssistantReply {
        let tool_calls = self
            .calls
            .into_iter()
            .map(|(name, arguments)| ToolCall {
                id: format!("gemini_{name}_{}", uuid::Uuid::new_v4().simple()),
                name,
                arguments,
            })
            .collect();
        AssistantReply {
            text: self.text,
            tool_calls,
            usage_tokens: self.usage_tokens,
            reasoning: self.reasoning,
        }
    }
}

async fn complete_gemini_stream(
    resp: reqwest::Response,
    tx: mpsc::Sender<String>,
) -> Result<AssistantReply> {
    let mut stream = resp.bytes_stream();
    let mut buffer = String::new();
    let mut state = GeminiStreamState::default();
    while let Some(chunk) = stream.next().await {
        let bytes = chunk.context("stream chunk")?;
        buffer.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(nl) = buffer.find('\n') {
            let line: String = buffer.drain(..=nl).collect();
            if let Some(text) = state.apply_line(&line) {
                let _ = tx.send(text).await;
            }
        }
    }
    if !buffer.is_empty() {
        if let Some(text) = state.apply_line(&buffer) {
            let _ = tx.send(text).await;
        }
    }
    Ok(state.finish())
}

async fn complete_gemini(
    prov: &ProviderConfig,
    messages: &[ChatMessage],
    tools: &[ToolDef],
    tx: Option<mpsc::Sender<String>>,
) -> Result<AssistantReply> {
    let base = prov.base_url.trim_end_matches('/');
    let streaming = tx.is_some();
    let url = if streaming {
        format!(
            "{}/models/{}:streamGenerateContent?alt=sse",
            base, prov.model
        )
    } else {
        format!("{}/models/{}:generateContent", base, prov.model)
    };
    let (system, contents) = gemini_convert(messages);
    let mut body = json!({"contents": contents});
    if !system.is_empty() {
        body["systemInstruction"] = json!({"parts":[{"text": system}]});
    }
    if !tools.is_empty() {
        body["tools"] = json!([{"functionDeclarations": tools.iter().map(|t| json!({"name":t.name,"description":t.description,"parameters":t.parameters})).collect::<Vec<_>>() }]);
    }
    let mut req = client()?.post(&url).json(&body);
    if !prov.api_key.is_empty() {
        req = req.header("x-goog-api-key", &prov.api_key);
    }
    req = apply_extra_headers(req, prov);
    let resp = req.send().await.with_context(|| format!("POST {url}"))?;
    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err(http_err(status, &text));
    }
    if let Some(tx) = tx {
        return complete_gemini_stream(resp, tx).await;
    }
    let v: Value = resp.json().await.context("parse Gemini response")?;
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    if let Some(parts) = v
        .get("candidates")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(|p| p.as_array())
    {
        for part in parts {
            if part.get("thought").and_then(|t| t.as_bool()) == Some(true) {
                if let Some(t) = part.get("text").and_then(|t| t.as_str()) {
                    reasoning.push_str(t);
                }
                continue;
            }
            if let Some(t) = part.get("text").and_then(|t| t.as_str()) {
                text.push_str(t);
            }
            if let Some(fc) = part.get("functionCall") {
                let name = fc
                    .get("name")
                    .and_then(|n| n.as_str())
                    .unwrap_or("")
                    .to_string();
                tool_calls.push(ToolCall {
                    id: format!("gemini_{name}_{}", uuid::Uuid::new_v4().simple()),
                    name,
                    arguments: fc.get("args").cloned().unwrap_or(json!({})),
                });
            }
        }
    }
    Ok(AssistantReply {
        text,
        tool_calls,
        usage_tokens: None,
        reasoning,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn openai_reply_tool_parse() {
        let v = json!({"choices":[{"message":{"content":"hi","tool_calls":[{"id":"c1","type":"function","function":{"name":"shell","arguments":"{\"command\":\"ls\",\"reason\":\"check\"}"}}]}}],"usage":{"total_tokens":42}});
        let r = parse_openai_reply(&v);
        assert_eq!(r.text, "hi");
        assert_eq!(r.tool_calls[0].name, "shell");
        assert_eq!(r.tool_calls[0].arguments["command"], "ls");
        assert_eq!(r.usage_tokens, Some(42));
    }
    #[test]
    fn anthropic_convert_system_and_tool_result() {
        let msgs = vec![
            ChatMessage::system("SYS"),
            ChatMessage::user("hello"),
            ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "t1".into(),
                    name: "shell".into(),
                    arguments: json!({"command":"ls"}),
                }],
                tool_call_id: None,
            },
            ChatMessage::tool_result("t1", "file.txt"),
        ];
        let (sys, out) = anthropic_convert(&msgs);
        assert_eq!(sys, "SYS");
        assert_eq!(out.len(), 3);
        assert_eq!(out[2]["content"][0]["type"], "tool_result");
    }
    #[test]
    fn gemini_convert_maps_tool_result_name() {
        let msgs = vec![
            ChatMessage::user("hi"),
            ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "call-1".into(),
                    name: "shell".into(),
                    arguments: json!({"command":"ls"}),
                }],
                tool_call_id: None,
            },
            ChatMessage::tool_result("call-1", "out"),
            ChatMessage::tool_result("unknown-id", "fallback"),
        ];
        let (_, out) = gemini_convert(&msgs);
        assert_eq!(out[1]["parts"][0]["functionCall"]["name"], "shell");
        assert_eq!(out[2]["parts"][0]["functionResponse"]["name"], "shell");
        assert_eq!(out[3]["parts"][0]["functionResponse"]["name"], "unknown-id");
    }
    #[test]
    fn anthropic_sse_stream_parser() {
        let mut st = AnthropicStreamState::default();
        let mut forwarded = Vec::new();
        for line in [
            "event: message_start",
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":11,\"output_tokens\":1}}}",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hel\"}}",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"lo\"}}",
            "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"shell\",\"input\":{}}}",
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"command\\\":\"}}",
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"ls\\\"}\"}}",
            "data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":7}}",
            "data: {\"type\":\"message_stop\"}",
        ] {
            if let Some(t) = parse_anthropic_sse_line(line, &mut st) {
                forwarded.push(t);
            }
        }
        assert_eq!(forwarded.join(""), "Hello");
        let r = st.finish();
        assert_eq!(r.text, "Hello");
        assert_eq!(r.usage_tokens, Some(18));
        assert_eq!(r.tool_calls.len(), 1);
        assert_eq!(r.tool_calls[0].id, "toolu_1");
        assert_eq!(r.tool_calls[0].arguments["command"], "ls");
    }
    #[test]
    fn gemini_sse_stream_parser_merges_args() {
        let mut st = GeminiStreamState::default();
        assert_eq!(
            st.apply_line(
                "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hi \"}]}}]}"
            ),
            Some("Hi ".to_string())
        );
        st.apply_line("data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"shell\",\"args\":{\"command\":\"ls\"}}}]}}]}");
        st.apply_line("data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"shell\",\"args\":{\"reason\":\"check\"}}},{\"text\":\"there\"}]}}],\"usageMetadata\":{\"totalTokenCount\":9}}");
        let r = st.finish();
        assert_eq!(r.text, "Hi there");
        assert_eq!(r.usage_tokens, Some(9));
        assert_eq!(r.tool_calls.len(), 1);
        assert_eq!(r.tool_calls[0].arguments["command"], "ls");
        assert_eq!(r.tool_calls[0].arguments["reason"], "check");
    }
    #[test]
    fn openai_sse_stream_parser_accumulates_tools_and_usage() {
        let mut st = OpenAiStreamState::default();
        let mut forwarded = Vec::new();
        for line in [
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}",
            "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"she\",\"arguments\":\"{\\\"command\\\":\"}}]}}]}",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"ll\",\"arguments\":\"\\\"ls\\\"}\"}}]}}]}",
            "data: {\"choices\":[{\"delta\":{}}],\"usage\":{\"total_tokens\":42}}",
            "data: [DONE]",
            "",
        ] {
            if let Some(t) = parse_openai_sse_line(line, &mut st) {
                forwarded.push(t);
            }
        }
        assert_eq!(forwarded.join(""), "Hello");
        let r = st.finish();
        assert_eq!(r.text, "Hello");
        assert_eq!(r.usage_tokens, Some(42));
        assert_eq!(r.tool_calls.len(), 1);
        assert_eq!(r.tool_calls[0].id, "call_1");
        assert_eq!(r.tool_calls[0].name, "shell");
        assert_eq!(r.tool_calls[0].arguments["command"], "ls");
    }
    #[test]
    fn openai_reasoning_delta_emits_marker_and_accumulates() {
        let mut st = OpenAiStreamState::default();
        let out = st.apply_line_multi(
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think \"}}]}",
        );
        assert_eq!(out, vec![reasoning_marker("think ")]);
        assert_eq!(st.reasoning, "think ");
        assert!(st.text.is_empty());
        // Legacy `reasoning` field name works too, and content still flows.
        let out = st.apply_line_multi(
            "data: {\"choices\":[{\"delta\":{\"reasoning\":\"more\",\"content\":\"hi\"}}]}",
        );
        assert_eq!(out, vec![reasoning_marker("more"), "hi".to_string()]);
        // Single-value legacy form drops the marker, keeps the content.
        let mut st2 = OpenAiStreamState::default();
        assert_eq!(
            st2.apply_line("data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"x\"}}]}"),
            None
        );
        let r = st.finish();
        assert_eq!(r.reasoning, "think more");
        assert_eq!(r.text, "hi");
        // Non-streaming reply parser surfaces reasoning_content.
        let v = json!({"choices":[{"message":{"content":"hi","reasoning_content":"because"}}]});
        let r = parse_openai_reply(&v);
        assert_eq!(r.reasoning, "because");
        assert_eq!(r.text, "hi");
    }
    #[test]
    fn anthropic_thinking_delta_emits_marker_and_accumulates() {
        let mut st = AnthropicStreamState::default();
        let out = st.apply_line_multi(
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"ponder \"}}",
        );
        assert_eq!(out, vec![reasoning_marker("ponder ")]);
        assert_eq!(st.reasoning, "ponder ");
        assert!(st.text.is_empty());
        let out = st.apply_line_multi(
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ans\"}}",
        );
        assert_eq!(out, vec!["ans".to_string()]);
        let r = st.finish();
        assert_eq!(r.reasoning, "ponder ");
        assert_eq!(r.text, "ans");
        // Non-streaming reply parser surfaces thinking blocks.
        let v =
            json!({"content":[{"type":"thinking","thinking":"deep"},{"type":"text","text":"hi"}]});
        let r = parse_anthropic_reply(&v);
        assert_eq!(r.reasoning, "deep");
        assert_eq!(r.text, "hi");
    }
    #[test]
    fn reasoning_controls_openai_and_anthropic() {
        let mut openai = json!({"model":"gpt-4o","messages":[]});
        apply_reasoning_controls(&mut openai, Some("high"), None);
        assert_eq!(openai["reasoning_effort"], "high");
        apply_reasoning_controls(&mut openai, None, Some(false));
        assert!(openai.get("reasoning_effort").is_none());

        let mut anthropic = json!({"model":"claude-sonnet-4-5","max_tokens":16384,"messages":[]});
        apply_reasoning_controls(&mut anthropic, Some("low"), Some(true));
        assert_eq!(anthropic["thinking"]["type"], "enabled");
        assert_eq!(anthropic["thinking"]["budget_tokens"], 1024);
        assert_eq!(anthropic["max_tokens"], 16384);
        apply_reasoning_controls(&mut anthropic, None, Some(false));
        assert!(anthropic.get("thinking").is_none());

        let mut small = json!({"max_tokens":100,"messages":[]});
        apply_reasoning_controls(&mut small, Some("high"), None);
        assert_eq!(small["max_tokens"], 9216);
    }
}
