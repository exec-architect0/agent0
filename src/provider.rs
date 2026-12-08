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
}

fn client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .build()?)
}

fn http_err(status: reqwest::StatusCode, body: &str) -> anyhow::Error {
    anyhow!("provider HTTP {}: {}", status, truncate(body, 600))
}

/// Unified completion. If `tx` is Some, OpenAI-compatible providers stream
/// deltas; Anthropic/Gemini emit the completed text once.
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
    if prov.id == "openrouter" {
        req = req.header("X-Title", "agent0");
    }
    for (k, v) in &prov.headers {
        req = req.header(k, v);
    }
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
    AssistantReply {
        text,
        tool_calls,
        usage_tokens: usage,
    }
}

async fn complete_openai_stream(
    _prov: &ProviderConfig,
    resp: reqwest::Response,
    tx: mpsc::Sender<String>,
) -> Result<AssistantReply> {
    let mut stream = resp.bytes_stream();
    let mut buffer = String::new();
    let mut text = String::new();
    let mut usage_tokens: Option<usize> = None;
    // index -> (id, name, args_string)
    let mut tool_map: std::collections::BTreeMap<usize, (String, String, String)> =
        std::collections::BTreeMap::new();
    while let Some(chunk) = stream.next().await {
        let bytes = chunk.context("stream chunk")?;
        buffer.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(nl) = buffer.find('\n') {
            let line: String = buffer.drain(..=nl).collect();
            let line = line.trim();
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data == "[DONE]" {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            if let Some(u) = v
                .get("usage")
                .and_then(|u| u.get("total_tokens"))
                .and_then(|n| n.as_u64())
            {
                usage_tokens = Some(u as usize);
            }
            let Some(delta) = v
                .get("choices")
                .and_then(|c| c.get(0))
                .and_then(|c| c.get("delta"))
            else {
                continue;
            };
            if let Some(content) = delta.get("content").and_then(|c| c.as_str()) {
                text.push_str(content);
                let _ = tx.send(content.to_string()).await;
            }
            if let Some(arr) = delta.get("tool_calls").and_then(|a| a.as_array()) {
                for tc in arr {
                    let idx = tc
                        .get("index")
                        .and_then(|i| i.as_u64())
                        .unwrap_or(tool_map.len() as u64) as usize;
                    let e = tool_map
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
        }
    }
    let tool_calls = tool_map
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
    Ok(AssistantReply {
        text,
        tool_calls,
        usage_tokens,
    })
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

async fn complete_anthropic(
    prov: &ProviderConfig,
    messages: &[ChatMessage],
    tools: &[ToolDef],
    tx: Option<mpsc::Sender<String>>,
) -> Result<AssistantReply> {
    let url = format!("{}/messages", prov.base_url.trim_end_matches('/'));
    let (system, msgs) = anthropic_convert(messages);
    let mut body = json!({"model": prov.model, "max_tokens": 16384, "messages": msgs});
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
    let resp = req.send().await.with_context(|| format!("POST {url}"))?;
    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err(http_err(status, &text));
    }
    let v: Value = resp.json().await.context("parse Anthropic response")?;
    let mut text = String::new();
    let mut tool_calls = Vec::new();
    if let Some(blocks) = v.get("content").and_then(|c| c.as_array()) {
        for b in blocks {
            match b.get("type").and_then(|t| t.as_str()) {
                Some("text") => text.push_str(b.get("text").and_then(|t| t.as_str()).unwrap_or("")),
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
    if let Some(tx) = tx {
        if !text.is_empty() {
            let _ = tx.send(text.clone()).await;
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
    Ok(AssistantReply {
        text,
        tool_calls,
        usage_tokens: usage,
    })
}

// ---------------- Gemini ----------------

fn gemini_convert(messages: &[ChatMessage]) -> (String, Vec<Value>) {
    let mut system = String::new();
    let mut contents: Vec<Value> = Vec::new();
    for m in messages {
        match m.role.as_str() {
            "system" => {
                if !system.is_empty() {
                    system.push('\n');
                }
                system.push_str(&m.content);
            }
            "tool" => {
                contents.push(json!({"role":"user","parts":[{"functionResponse":{"name": m.tool_call_id.clone().unwrap_or_default(), "response":{"result": m.content}}}]}));
            }
            "assistant" => {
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

async fn complete_gemini(
    prov: &ProviderConfig,
    messages: &[ChatMessage],
    tools: &[ToolDef],
    tx: Option<mpsc::Sender<String>>,
) -> Result<AssistantReply> {
    let base = prov.base_url.trim_end_matches('/');
    let url = format!("{}/models/{}:generateContent", base, prov.model);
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
    let resp = req.send().await.with_context(|| format!("POST {url}"))?;
    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err(http_err(status, &text));
    }
    let v: Value = resp.json().await.context("parse Gemini response")?;
    let mut text = String::new();
    let mut tool_calls = Vec::new();
    if let Some(parts) = v
        .get("candidates")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(|p| p.as_array())
    {
        for part in parts {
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
    if let Some(tx) = tx {
        if !text.is_empty() {
            let _ = tx.send(text.clone()).await;
        }
    }
    Ok(AssistantReply {
        text,
        tool_calls,
        usage_tokens: None,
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
}
