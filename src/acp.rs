//! ACP (Agent Client Protocol) stdio server over the shared
//! [`SdkHost`](crate::sdk::SdkHost): newline-delimited JSON-RPC 2.0
//! over stdin/stdout.
//!
//! Methods (v1):
//! - `initialize` -> protocol version 1, `loadSession` capability, no
//!   image prompt capability (see [`initialize_result`])
//! - `session/new {cwd, mcpServers}` -> `{sessionId}` (`mcpServers` is
//!   accepted and ignored; MCP connections are the process-level pool
//!   owned by `main`, not per-session)
//! - `session/load {sessionId, cwd}` -> `{sessionId}`; no replay
//!   notifications are emitted (the notebook is preserved on disk and
//!   re-opened for the resumed runner)
//! - `session/prompt {sessionId, prompt:[blocks]}` -> text blocks are
//!   joined and run; the reply is streamed back as `session/update`
//!   notifications (`agent_message_chunk`, 500-char chunks), then the
//!   result `{stopReason:"end_turn"}`
//! - `session/cancel {sessionId}` -> sets the session interrupt flag
//! - `session/set_model {sessionId, modelId}` -> best-effort runner
//!   rebuild with the new model (same notebook/history)
//! - `authenticate` -> `-32601` (no authentication in v1)
//! - unknown methods -> `-32601`
//!
//! The server is sequential (one prompt runs to completion before the
//! next line is read), so `session/cancel` — normally a notification
//! arriving mid-prompt — can only land between prompts. It sets the
//! per-session interrupt flag, which is reset at the start of the next
//! prompt; mid-prompt cancellation is not possible in v1. Likewise no
//! server->client approval/user-question requests are emitted (see
//! `sdk.rs` module docs for the fail-closed approval policy).

use crate::sdk::{
    create_main_agent, error_frame, notification_frame, parse_frame, registry_agent_cwd,
    result_frame, run_session_prompt, str_param, write_frame, LiveSession, SdkHost,
};
use anyhow::Result;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use tokio::io::{AsyncBufReadExt, BufReader};

pub fn initialize_result() -> Value {
    json!({
        "protocolVersion": 1,
        "agentCapabilities": {
            "loadSession": true,
            "promptCapabilities": {"image": false},
        },
        "agentInfo": {"name": "agent0", "version": env!("CARGO_PKG_VERSION")},
    })
}

/// Join the text of ACP prompt content blocks. String blocks and a
/// bare string value are accepted; non-text blocks (image, resource,
/// ...) are skipped.
pub fn extract_prompt_text(blocks: &Value) -> String {
    match blocks {
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let mut out = String::new();
            for item in items {
                match item {
                    Value::String(s) => out.push_str(s),
                    Value::Object(_) => {
                        let ty = item.get("type").and_then(|v| v.as_str());
                        let text = item
                            .get("text")
                            .and_then(|v| v.as_str())
                            .filter(|_| ty == Some("text") || ty.is_none());
                        if let Some(t) = text {
                            out.push_str(t);
                        }
                    }
                    _ => {}
                }
            }
            out
        }
        Value::Object(_) => blocks
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string(),
        _ => String::new(),
    }
}

/// Split `text` into chunks of at most `size` chars (char-boundary
/// safe). Empty text yields one empty chunk.
pub fn chunk_text(text: &str, size: usize) -> Vec<String> {
    if size == 0 {
        return vec![text.to_string()];
    }
    if text.is_empty() {
        return vec![String::new()];
    }
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut count = 0usize;
    for ch in text.chars() {
        cur.push(ch);
        count += 1;
        if count >= size {
            out.push(std::mem::take(&mut cur));
            count = 0;
        }
    }
    if !cur.is_empty() || out.is_empty() {
        out.push(cur);
    }
    out
}

/// `session/update` notification frame carrying one agent message chunk.
pub fn agent_message_chunk_frame(session_id: &str, text: &str) -> Value {
    notification_frame(
        "session/update",
        json!({
            "sessionId": session_id,
            "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": text},
            },
        }),
    )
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
        // Notifications are ignored, except `session/cancel` which is
        // a notification in ACP and must take effect without an id.
        if !has_id && method != "session/cancel" {
            continue;
        }

        match method.as_str() {
            "initialize" => {
                write_frame(&mut stdout, &result_frame(id, initialize_result())).await?;
            }
            "session/new" => {
                let cwd = str_param(&params, "cwd")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| host.cwd.clone());
                // `mcpServers` params are accepted and ignored (see
                // module docs).
                let session_id = create_main_agent(&host, &cwd, "acp session").await;
                match LiveSession::new(&host, session_id.clone(), cwd, host.provider.clone()) {
                    Ok(sess) => {
                        sessions.insert(session_id.clone(), sess);
                        write_frame(
                            &mut stdout,
                            &result_frame(id, json!({"sessionId": session_id})),
                        )
                        .await?;
                    }
                    Err(e) => {
                        write_frame(&mut stdout, &error_frame(id, -32000, &format!("{e:#}")))
                            .await?;
                    }
                }
            }
            "session/load" => {
                match str_param(&params, "sessionId").or_else(|| str_param(&params, "session_id")) {
                    Some(sid) if sessions.contains_key(&sid) => {
                        write_frame(&mut stdout, &result_frame(id, json!({"sessionId": sid})))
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
                                    // No replay notifications in v1.
                                    write_frame(
                                        &mut stdout,
                                        &result_frame(id, json!({"sessionId": sid})),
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
            "session/prompt" => {
                let sid =
                    str_param(&params, "sessionId").or_else(|| str_param(&params, "session_id"));
                let blocks = params
                    .get("prompt")
                    .or_else(|| params.get("message"))
                    .cloned()
                    .unwrap_or(Value::Null);
                let prompt_text = extract_prompt_text(&blocks);
                match sid {
                    Some(_) if prompt_text.trim().is_empty() => {
                        write_frame(
                            &mut stdout,
                            &error_frame(id, -32602, "invalid params: prompt required"),
                        )
                        .await?;
                    }
                    Some(sid) => match sessions.remove(&sid) {
                        Some(mut sess) => {
                            // run_session_prompt clears a stale cancel
                            // flag (set between prompts) at turn start.
                            match run_session_prompt(&mut sess, &prompt_text).await {
                                Ok(outcome) => {
                                    for chunk in chunk_text(&outcome.text, 500) {
                                        write_frame(
                                            &mut stdout,
                                            &agent_message_chunk_frame(&sid, &chunk),
                                        )
                                        .await?;
                                    }
                                    sessions.insert(sid.clone(), sess);
                                    write_frame(
                                        &mut stdout,
                                        &result_frame(id, json!({"stopReason": "end_turn"})),
                                    )
                                    .await?;
                                }
                                Err(e) => {
                                    sessions.insert(sid.clone(), sess);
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
            "session/cancel" => {
                let sid =
                    str_param(&params, "sessionId").or_else(|| str_param(&params, "session_id"));
                if let Some(sess) = sid.as_deref().and_then(|id| sessions.get(id)) {
                    sess.request_interrupt();
                }
                if has_id {
                    write_frame(&mut stdout, &result_frame(id, json!({}))).await?;
                }
            }
            "session/set_model" => {
                let sid =
                    str_param(&params, "sessionId").or_else(|| str_param(&params, "session_id"));
                let model_id =
                    str_param(&params, "modelId").or_else(|| str_param(&params, "model"));
                match (sid, model_id) {
                    (Some(sid), Some(model_id)) => match sessions.get_mut(&sid) {
                        Some(sess) => {
                            let mut provider = sess.provider.clone();
                            provider.model = model_id;
                            let cwd = sess.cwd.clone();
                            sess.rebuild(cwd, provider);
                            write_frame(&mut stdout, &result_frame(id, json!({}))).await?;
                        }
                        None => {
                            write_frame(&mut stdout, &error_frame(id, -32602, "session not found"))
                                .await?;
                        }
                    },
                    _ => {
                        write_frame(
                            &mut stdout,
                            &error_frame(
                                id,
                                -32602,
                                "invalid params: sessionId and modelId required",
                            ),
                        )
                        .await?;
                    }
                }
            }
            // No authentication in v1.
            "authenticate" => {
                write_frame(&mut stdout, &error_frame(id, -32601, "method not found")).await?;
            }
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
    fn initialize_result_shape() {
        let r = initialize_result();
        assert_eq!(r["protocolVersion"], 1);
        assert_eq!(r["agentCapabilities"]["loadSession"], true);
        assert_eq!(r["agentCapabilities"]["promptCapabilities"]["image"], false);
        assert_eq!(r["agentInfo"]["name"], "agent0");
        assert_eq!(r["agentInfo"]["version"], env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn extract_prompt_text_joins_text_blocks_only() {
        let v = json!([
            {"type": "text", "text": "hello "},
            {"type": "image", "data": "AAAA"},
            {"type": "text", "text": "world"},
            {"type": "resource", "resource": {"text": "ignored"}},
        ]);
        assert_eq!(extract_prompt_text(&v), "hello world");
        assert_eq!(extract_prompt_text(&json!("bare")), "bare");
        assert_eq!(extract_prompt_text(&json!({"text": "obj"})), "obj");
        assert_eq!(extract_prompt_text(&json!([])), "");
        assert_eq!(extract_prompt_text(&Value::Null), "");
    }

    #[test]
    fn chunk_text_splits_at_500_chars() {
        let text = "a".repeat(1200);
        let chunks = chunk_text(&text, 500);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].chars().count(), 500);
        assert_eq!(chunks[1].chars().count(), 500);
        assert_eq!(chunks[2].chars().count(), 200);
        assert_eq!(chunks.concat(), text);
    }

    #[test]
    fn chunk_text_empty_and_unicode_safe() {
        assert_eq!(chunk_text("", 500), vec![String::new()]);
        assert_eq!(chunk_text("héllo", 2), vec!["hé", "ll", "o"]);
        assert_eq!(chunk_text("abc", 0), vec!["abc".to_string()]);
    }

    #[test]
    fn agent_message_chunk_frame_shape() {
        let f = agent_message_chunk_frame("agent-1", "hi");
        assert_eq!(f["method"], "session/update");
        assert_eq!(f["params"]["sessionId"], "agent-1");
        assert_eq!(
            f["params"]["update"]["sessionUpdate"],
            "agent_message_chunk"
        );
        assert_eq!(f["params"]["update"]["content"]["type"], "text");
        assert_eq!(f["params"]["update"]["content"]["text"], "hi");
        assert!(f.get("id").is_none());
    }
}
