//! MCP client: stdio (JSON-RPC 2.0 line-delimited), HTTP (JSON-RPC POST),
//! SSE (endpoint discovery + HTTP POST calls), remote OAuth loopback flow.
//! Config discovery: .mcp.json, opencode.json, ~/.config/opencode, agent0 config.

use crate::config::{home_dir, McpServerConfig};
use anyhow::{anyhow, Context, Result};
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex as StdMutex};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

#[allow(clippy::large_enum_variant)] // Stdio variant holds process handles; Http is small.
pub enum McpClient {
    Stdio {
        child: Child,
        stdin: ChildStdin,
        stdout: BufReader<ChildStdout>,
        next_id: u64,
    },
    Http {
        url: String,
        oauth_token: String,
        session_id: Option<String>,
        next_id: u64,
        headers: HashMap<String, String>,
    },
    Sse {
        post_url: Arc<StdMutex<String>>,
        msg_rx: tokio::sync::mpsc::UnboundedReceiver<Value>,
        next_id: u64,
        headers: HashMap<String, String>,
        oauth_token: String,
        _task: tokio::task::JoinHandle<()>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OAuthToken {
    pub access_token: String,
    #[serde(default)]
    pub refresh_token: String,
    #[serde(default)]
    pub expires_at: u64,
}

impl McpClient {
    pub async fn connect(cfg: &McpServerConfig) -> Result<Self> {
        let cfg_owned = expanded_config(cfg);
        let cfg = &cfg_owned;
        match cfg.transport.as_str() {
            "sse" => {
                let oauth_token = resolve_oauth_token(cfg).await;
                let mut c = connect_sse(cfg, oauth_token).await?;
                c.initialize().await?;
                Ok(c)
            }
            "http" => {
                let oauth_token = resolve_oauth_token(cfg).await;
                let mut c = McpClient::Http {
                    url: cfg.url.clone(),
                    oauth_token,
                    session_id: None,
                    next_id: 1,
                    headers: cfg.headers.clone(),
                };
                c.initialize().await?;
                Ok(c)
            }
            _ => {
                // stdio
                let mut cmd = Command::new(if cfg.command.is_empty() {
                    "echo"
                } else {
                    &cfg.command
                });
                cmd.args(&cfg.args)
                    .envs(&cfg.env)
                    .stdin(std::process::Stdio::piped())
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::piped());
                let mut child = cmd
                    .spawn()
                    .with_context(|| format!("spawn MCP {}", cfg.command))?;
                if let Some(mut err) = child.stderr.take() {
                    // Drain stderr so a chatty server can't deadlock on a full pipe.
                    tokio::spawn(async move {
                        use tokio::io::AsyncReadExt;
                        let mut buf = vec![0u8; 4096];
                        loop {
                            match err.read(&mut buf).await {
                                Ok(0) | Err(_) => break,
                                Ok(n) => {
                                    eprint!("[mcp stderr] {}", String::from_utf8_lossy(&buf[..n]));
                                }
                            }
                        }
                    });
                }
                let stdin = child.stdin.take().ok_or_else(|| anyhow!("no stdin"))?;
                let stdout = child.stdout.take().ok_or_else(|| anyhow!("no stdout"))?;
                let mut c = McpClient::Stdio {
                    child,
                    stdin,
                    stdout: BufReader::new(stdout),
                    next_id: 1,
                };
                c.initialize().await?;
                Ok(c)
            }
        }
    }

    async fn initialize(&mut self) -> Result<Value> {
        let params = json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "agent0", "version": env!("CARGO_PKG_VERSION")}
        });
        let r = self.request("initialize", params).await;
        let _ = self.notify("notifications/initialized", json!({})).await;
        r
    }

    pub async fn list_tools(&mut self) -> Result<Vec<Value>> {
        let r = self.request("tools/list", json!({})).await?;
        Ok(r.get("tools")
            .and_then(|t| t.as_array())
            .cloned()
            .unwrap_or_default())
    }

    pub async fn call_tool(&mut self, name: &str, arguments: Value) -> Result<String> {
        let r = self
            .request("tools/call", json!({"name": name, "arguments": arguments}))
            .await?;
        Ok(format_tool_result(&r))
    }

    async fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        match self {
            McpClient::Stdio {
                stdin,
                stdout,
                next_id,
                ..
            } => {
                let id = *next_id;
                *next_id += 1;
                let req = json!({"jsonrpc":"2.0","id":id,"method":method,"params":params});
                let line = format!("{}\n", req);
                stdin.write_all(line.as_bytes()).await?;
                stdin.flush().await?;
                // Read until response with our id (skip notifications).
                loop {
                    let mut buf = String::new();
                    let n = stdout.read_line(&mut buf).await?;
                    if n == 0 {
                        return Err(anyhow!("MCP stdio server closed pipe"));
                    }
                    let Ok(v) = serde_json::from_str::<Value>(buf.trim()) else {
                        continue;
                    };
                    if v.get("id").and_then(|i| i.as_u64()) == Some(id) {
                        if let Some(err) = v.get("error") {
                            return Err(anyhow!("MCP error: {}", err));
                        }
                        return Ok(v.get("result").cloned().unwrap_or(Value::Null));
                    }
                }
            }
            McpClient::Http {
                url,
                oauth_token,
                session_id,
                next_id,
                headers,
            } => {
                let req_id = *next_id;
                *next_id += 1;
                let body = json!({"jsonrpc":"2.0","id":req_id,"method":method,"params":params});
                let client = reqwest::Client::builder()
                    .timeout(std::time::Duration::from_secs(60))
                    .build()?;
                let mut req = client
                    .post(url.as_str())
                    .header("Accept", "application/json, text/event-stream")
                    .header("MCP-Protocol-Version", "2024-11-05")
                    .json(&body);
                for (k, v) in headers.iter() {
                    req = req.header(k.as_str(), v.as_str());
                }
                if !oauth_token.is_empty() {
                    req = req.bearer_auth(oauth_token.clone());
                }
                if let Some(sid) = session_id.clone() {
                    req = req.header("Mcp-Session-Id", sid);
                }
                let resp = req
                    .send()
                    .await
                    .with_context(|| format!("MCP http {method}"))?;
                if let Some(sid) = resp
                    .headers()
                    .get("mcp-session-id")
                    .and_then(|h| h.to_str().ok())
                {
                    *session_id = Some(sid.to_string());
                }
                let status = resp.status();
                let text = resp.text().await.unwrap_or_default();
                if !status.is_success() && !text.is_empty() && parse_sse_json(&text).is_none() {
                    return Err(anyhow!(
                        "MCP HTTP {}: {}",
                        status,
                        crate::config::truncate(&text, 300)
                    ));
                }
                let v: Value = parse_sse_json(&text)
                    .or_else(|| serde_json::from_str(&text).ok())
                    .ok_or_else(|| {
                        anyhow!(
                            "MCP HTTP non-JSON response: {}",
                            crate::config::truncate(&text, 300)
                        )
                    })?;
                if let Some(err) = v.get("error") {
                    return Err(anyhow!("MCP error: {}", err));
                }
                Ok(v.get("result").cloned().unwrap_or(Value::Null))
            }
            McpClient::Sse {
                post_url,
                msg_rx,
                next_id,
                headers,
                oauth_token,
                ..
            } => {
                let req_id = *next_id;
                *next_id += 1;
                let endpoint = wait_for_sse_endpoint(post_url)
                    .await
                    .ok_or_else(|| anyhow!("SSE endpoint not received"))?;
                let body = json!({"jsonrpc":"2.0","id":req_id,"method":method,"params":params});
                let resp = sse_post(&endpoint, headers, oauth_token, &body).await?;
                let status = resp.status();
                if !status.is_success() {
                    let text = resp.text().await.unwrap_or_default();
                    return Err(anyhow!(
                        "MCP SSE POST {}: {}",
                        status,
                        crate::config::truncate(&text, 300)
                    ));
                }
                // Responses/notifications arrive on the GET stream; discard
                // anything not addressed to us (other ids / notifications).
                let matched = tokio::time::timeout(std::time::Duration::from_secs(60), async {
                    for _ in 0..200 {
                        match msg_rx.recv().await {
                            Some(v) if v.get("id").and_then(|i| i.as_u64()) == Some(req_id) => {
                                return Some(v);
                            }
                            Some(_) => continue,
                            None => return None,
                        }
                    }
                    None
                })
                .await
                .map_err(|_| anyhow!("MCP SSE {method} timed out waiting for id {req_id}"))?;
                let v = matched
                    .ok_or_else(|| anyhow!("MCP SSE stream closed waiting for id {req_id}"))?;
                if let Some(err) = v.get("error") {
                    return Err(anyhow!("MCP error: {}", err));
                }
                Ok(v.get("result").cloned().unwrap_or(Value::Null))
            }
        }
    }

    async fn notify(&mut self, method: &str, params: Value) -> Result<()> {
        match self {
            McpClient::Stdio { stdin, .. } => {
                let req = json!({"jsonrpc":"2.0","method":method,"params":params});
                stdin.write_all(format!("{}\n", req).as_bytes()).await?;
                stdin.flush().await?;
                Ok(())
            }
            McpClient::Http {
                url,
                oauth_token,
                session_id,
                headers,
                ..
            } => {
                let client = reqwest::Client::new();
                let mut req = client
                    .post(url.as_str())
                    .header("Accept", "application/json, text/event-stream")
                    .header("MCP-Protocol-Version", "2024-11-05")
                    .json(&json!({"jsonrpc":"2.0","method":method,"params":params}));
                for (k, v) in headers.iter() {
                    req = req.header(k.as_str(), v.as_str());
                }
                if !oauth_token.is_empty() {
                    req = req.bearer_auth(oauth_token.clone());
                }
                if let Some(sid) = session_id.clone() {
                    req = req.header("Mcp-Session-Id", sid);
                }
                let _ = req.send().await;
                Ok(())
            }
            McpClient::Sse {
                post_url,
                headers,
                oauth_token,
                ..
            } => {
                let Ok(endpoint) = post_url.lock().map(|g| g.clone()) else {
                    return Ok(());
                };
                if endpoint.is_empty() {
                    return Ok(());
                }
                let body = json!({"jsonrpc":"2.0","method":method,"params":params});
                let _ = sse_post(&endpoint, headers, oauth_token, &body).await;
                Ok(())
            }
        }
    }
}

fn env_lookup(name: &str, envmap: &HashMap<String, String>) -> Option<String> {
    if let Some(v) = envmap.get(name) {
        return Some(v.clone());
    }
    std::env::var(name).ok()
}

/// Expand `${VAR}` and `{env:VAR}` placeholders: `envmap` (server env)
/// wins, then the process environment. Unknown vars are left as-is.
pub fn expand_env(s: &str, envmap: &HashMap<String, String>) -> String {
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < s.len() {
        let rest = &s[i..];
        let placeholder: Option<(&str, usize)> = if let Some(after) = rest.strip_prefix("${") {
            after.find('}').map(|close| (&after[..close], close + 3)) // "${" + name + "}"
        } else if let Some(after) = rest.strip_prefix("{env:") {
            after.find('}').map(|close| (&after[..close], close + 6)) // "{env:" + name + "}"
        } else {
            None
        };
        if let Some((name, consumed)) = placeholder {
            if !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                match env_lookup(name, envmap) {
                    Some(v) => out.push_str(&v),
                    None => out.push_str(&rest[..consumed]),
                }
                i += consumed;
                continue;
            }
        }
        let ch_len = rest.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
        out.push_str(&rest[..ch_len]);
        i += ch_len;
    }
    out
}

fn expanded_config(cfg: &McpServerConfig) -> McpServerConfig {
    let mut out = cfg.clone();
    out.command = expand_env(&cfg.command, &cfg.env);
    out.args = cfg.args.iter().map(|a| expand_env(a, &cfg.env)).collect();
    out.url = expand_env(&cfg.url, &cfg.env);
    out.headers = cfg
        .headers
        .iter()
        .map(|(k, v)| (k.clone(), expand_env(v, &cfg.env)))
        .collect();
    out
}

fn url_origin(url: &str) -> String {
    let Some(idx) = url.find("://") else {
        return url.trim_end_matches('/').to_string();
    };
    let after = &url[idx + 3..];
    let host_end = after.find('/').unwrap_or(after.len());
    format!("{}{}", &url[..idx + 3], &after[..host_end])
}

fn resolve_sse_endpoint(base: &str, endpoint: &str) -> String {
    let endpoint = endpoint.trim();
    if endpoint.starts_with("http://") || endpoint.starts_with("https://") {
        return endpoint.to_string();
    }
    if let Some(path) = endpoint.strip_prefix('/') {
        return format!("{}/{}", url_origin(base), path);
    }
    format!("{}/{}", base.trim_end_matches('/'), endpoint)
}

async fn wait_for_sse_endpoint(post_url: &Arc<StdMutex<String>>) -> Option<String> {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        if let Ok(guard) = post_url.lock() {
            if !guard.is_empty() {
                return Some(guard.clone());
            }
        }
        if tokio::time::Instant::now() >= deadline {
            return None;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
}

async fn sse_post(
    endpoint: &str,
    headers: &HashMap<String, String>,
    oauth_token: &str,
    body: &Value,
) -> Result<reqwest::Response> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(60))
        .build()?;
    let mut req = client
        .post(endpoint)
        .header("Accept", "application/json, text/event-stream")
        .header("MCP-Protocol-Version", "2024-11-05")
        .json(body);
    for (k, v) in headers.iter() {
        req = req.header(k.as_str(), v.as_str());
    }
    if !oauth_token.is_empty() {
        req = req.bearer_auth(oauth_token);
    }
    req.send()
        .await
        .with_context(|| format!("MCP SSE POST {endpoint}"))
}

async fn connect_sse(cfg: &McpServerConfig, oauth_token: String) -> Result<McpClient> {
    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(10))
        .build()?;
    let mut req = client.get(&cfg.url).header("Accept", "text/event-stream");
    for (k, v) in cfg.headers.iter() {
        req = req.header(k.as_str(), v.as_str());
    }
    if !oauth_token.is_empty() {
        req = req.bearer_auth(oauth_token.as_str());
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("MCP SSE GET {}", cfg.url))?;
    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err(anyhow!(
            "MCP SSE handshake {}: {}",
            status,
            crate::config::truncate(&text, 300)
        ));
    }
    let post_url = Arc::new(StdMutex::new(String::new()));
    let (msg_tx, msg_rx) = tokio::sync::mpsc::unbounded_channel::<Value>();
    let post_url_task = post_url.clone();
    let base_url = cfg.url.clone();
    let task = tokio::spawn(async move {
        let mut stream = resp.bytes_stream();
        let mut buffer = String::new();
        let mut event = String::new();
        let mut data_lines: Vec<String> = Vec::new();
        while let Some(chunk) = stream.next().await {
            let Ok(bytes) = chunk else { break };
            buffer.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(nl) = buffer.find('\n') {
                let raw: String = buffer.drain(..=nl).collect();
                let line = raw.trim_end_matches(['\r', '\n']);
                if line.is_empty() {
                    if event == "endpoint" {
                        let joined = data_lines.join("\n");
                        let endpoint = joined.trim();
                        if !endpoint.is_empty() {
                            let resolved = resolve_sse_endpoint(&base_url, endpoint);
                            if let Ok(mut guard) = post_url_task.lock() {
                                *guard = resolved;
                            }
                        }
                    } else if !data_lines.is_empty() {
                        let joined = data_lines.join("\n");
                        if let Ok(v) = serde_json::from_str::<Value>(&joined) {
                            let _ = msg_tx.send(v);
                        }
                    }
                    event.clear();
                    data_lines.clear();
                    continue;
                }
                if let Some(rest) = line.strip_prefix("event:") {
                    event = rest.trim().to_string();
                } else if let Some(rest) = line.strip_prefix("data:") {
                    data_lines.push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
                }
                // id:/retry:/comments are ignored.
            }
        }
    });
    Ok(McpClient::Sse {
        post_url,
        msg_rx,
        next_id: 1,
        headers: cfg.headers.clone(),
        oauth_token,
        _task: task,
    })
}

fn format_tool_result(r: &Value) -> String {
    let mut out = String::new();
    if let Some(content) = r.get("content").and_then(|c| c.as_array()) {
        for item in content {
            match item.get("type").and_then(|t| t.as_str()) {
                Some("text") => {
                    out.push_str(item.get("text").and_then(|t| t.as_str()).unwrap_or(""))
                }
                _ => out.push_str(&item.to_string()),
            }
            out.push('\n');
        }
    }
    if out.trim().is_empty() {
        out = r.to_string();
    }
    if r.get("isError").and_then(|e| e.as_bool()) == Some(true) {
        out = format!("MCP tool error: {out}");
    }
    out
}

/// Parse an SSE body (data: lines) into the last JSON-RPC object, or a plain JSON body.
pub fn parse_sse_json(text: &str) -> Option<Value> {
    let mut last: Option<Value> = None;
    let mut last_result: Option<Value> = None;
    for line in text.lines() {
        let t = line.trim();
        let data = t.strip_prefix("data:").map(|d| d.trim()).unwrap_or(t);
        if data.is_empty() || data == "[DONE]" {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(data) {
            if v.get("result").is_some() || v.get("error").is_some() {
                last_result = Some(v.clone());
            }
            last = Some(v);
        }
    }
    // A trailing notification must not shadow the actual result (audit fix).
    last_result.or(last)
}

pub(crate) fn base64url_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let b0 = c[0] as u32;
        let b1 = if c.len() > 1 { c[1] as u32 } else { 0 };
        let b2 = if c.len() > 2 { c[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[(n >> 18) as usize & 63] as char);
        out.push(ALPHABET[(n >> 12) as usize & 63] as char);
        if c.len() > 1 {
            out.push(ALPHABET[(n >> 6) as usize & 63] as char);
        }
        if c.len() > 2 {
            out.push(ALPHABET[n as usize & 63] as char);
        }
    }
    out
}

pub(crate) fn pkce_challenge(verifier: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(verifier.as_bytes());
    base64url_encode(&hasher.finalize())
}

fn url_encode_component(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
                match u8::from_str_radix(hex, 16) {
                    Ok(b) => {
                        out.push(b);
                        i += 3;
                    }
                    Err(_) => {
                        out.push(bytes[i]);
                        i += 1;
                    }
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Parse an OAuth callback query string (`code=..&state=..`) into key/values.
pub(crate) fn parse_callback_query(query: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = match pair.split_once('=') {
            Some((k, v)) => (k, v),
            None => (pair, ""),
        };
        out.insert(url_decode(k), url_decode(v));
    }
    out
}

fn oauth_tokens_path() -> PathBuf {
    crate::config::state_dir().join("mcp_oauth.json")
}

pub fn load_oauth_token(server_url: &str) -> Option<OAuthToken> {
    let text = std::fs::read_to_string(oauth_tokens_path()).ok()?;
    let map: HashMap<String, OAuthToken> = serde_json::from_str(&text).ok()?;
    map.get(server_url).cloned()
}

pub fn save_oauth_token(server_url: &str, token: &OAuthToken) -> Result<()> {
    let p = oauth_tokens_path();
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut map: HashMap<String, OAuthToken> = std::fs::read_to_string(&p)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    map.insert(server_url.to_string(), token.clone());
    let tmp = p.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4().simple()));
    std::fs::write(&tmp, serde_json::to_string_pretty(&map)?)
        .with_context(|| format!("write {}", tmp.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
    }
    std::fs::rename(&tmp, &p)?;
    Ok(())
}

fn default_oauth_endpoints(server_url: &str) -> (String, String) {
    let mut base = server_url.trim_end_matches('/').to_string();
    if let Some(stripped) = base.strip_suffix("/mcp") {
        base = stripped.trim_end_matches('/').to_string();
    }
    (
        format!("{base}/oauth/authorize"),
        format!("{base}/oauth/token"),
    )
}

async fn discover_oauth_endpoints(server_url: &str) -> (String, String) {
    let defaults = default_oauth_endpoints(server_url);
    if server_url.is_empty() {
        return defaults;
    }
    let discovery_url = format!(
        "{}/.well-known/oauth-authorization-server",
        url_origin(server_url)
    );
    let client = match reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .build()
    {
        Ok(c) => c,
        Err(_) => return defaults,
    };
    let Ok(resp) = client.get(&discovery_url).send().await else {
        return defaults;
    };
    if !resp.status().is_success() {
        return defaults;
    }
    let Ok(v) = resp.json::<Value>().await else {
        return defaults;
    };
    let pick = |key: &str, fallback: &String| {
        v.get(key)
            .and_then(|s| s.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| fallback.clone())
    };
    (
        pick("authorization_endpoint", &defaults.0),
        pick("token_endpoint", &defaults.1),
    )
}

fn parse_token_response(v: &Value) -> Result<OAuthToken> {
    let access_token = v
        .get("access_token")
        .and_then(|t| t.as_str())
        .filter(|t| !t.is_empty())
        .ok_or_else(|| {
            anyhow!(
                "OAuth token response contained no access_token: {}",
                crate::config::truncate(&v.to_string(), 300)
            )
        })?
        .to_string();
    let expires_in = v.get("expires_in").and_then(|n| n.as_u64()).unwrap_or(0);
    Ok(OAuthToken {
        access_token,
        refresh_token: v
            .get("refresh_token")
            .and_then(|t| t.as_str())
            .unwrap_or("")
            .to_string(),
        expires_at: if expires_in > 0 {
            crate::config::now_unix() + expires_in
        } else {
            0
        },
    })
}

async fn exchange_code(
    token_url: &str,
    code: &str,
    verifier: &str,
    redirect_uri: &str,
    client_id: &str,
) -> Result<OAuthToken> {
    let resp = reqwest::Client::new()
        .post(token_url)
        .form(&[
            ("grant_type", "authorization_code"),
            ("code", code),
            ("code_verifier", verifier),
            ("redirect_uri", redirect_uri),
            ("client_id", client_id),
        ])
        .send()
        .await
        .with_context(|| format!("POST {token_url}"))?;
    let v: Value = resp.json().await.unwrap_or(Value::Null);
    parse_token_response(&v)
}

async fn refresh_oauth_token(
    token_url: &str,
    refresh_token: &str,
    client_id: &str,
) -> Result<OAuthToken> {
    let resp = reqwest::Client::new()
        .post(token_url)
        .form(&[
            ("grant_type", "refresh_token"),
            ("refresh_token", refresh_token),
            ("client_id", client_id),
        ])
        .send()
        .await
        .with_context(|| format!("POST {token_url}"))?;
    let v: Value = resp.json().await.unwrap_or(Value::Null);
    let mut tok = parse_token_response(&v)?;
    if tok.refresh_token.is_empty() {
        tok.refresh_token = refresh_token.to_string();
    }
    Ok(tok)
}

/// PKCE loopback: bind 127.0.0.1:0, open the authorization URL (printed +
/// $BROWSER), verify `state`, return (code, verifier, redirect_uri).
/// `token_url` is unused here (exchange happens separately) but kept in the
/// signature so callers pass the resolved pair from discovery together.
pub(crate) async fn pkce_loopback(
    auth_template: &str,
    _token_url: &str,
    client_id: &str,
    scope: &str,
) -> Result<(String, String, String)> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let port = listener.local_addr()?.port();
    let redirect_uri = format!("http://127.0.0.1:{port}/callback");

    let mut entropy = Vec::with_capacity(32);
    entropy.extend_from_slice(uuid::Uuid::new_v4().as_bytes());
    entropy.extend_from_slice(uuid::Uuid::new_v4().as_bytes());
    let verifier = base64url_encode(&entropy);
    let challenge = pkce_challenge(&verifier);
    let state = uuid::Uuid::new_v4().simple().to_string();

    let mut auth_url = auth_template
        .replace("{redirect}", &url_encode_component(&redirect_uri))
        .replace("{redirect_uri}", &url_encode_component(&redirect_uri))
        .replace("{state}", &url_encode_component(&state))
        .replace("{challenge}", &url_encode_component(&challenge))
        .replace("{code_challenge}", &url_encode_component(&challenge))
        .replace("{client_id}", &url_encode_component(client_id))
        .replace("{scope}", &url_encode_component(scope));
    let mut extra: Vec<String> = Vec::new();
    if !auth_template.contains("{redirect}") && !auth_template.contains("{redirect_uri}") {
        extra.push(format!(
            "redirect_uri={}",
            url_encode_component(&redirect_uri)
        ));
    }
    if !auth_template.contains("{state}") {
        extra.push(format!("state={}", url_encode_component(&state)));
    }
    if !auth_template.contains("{challenge}") && !auth_template.contains("{code_challenge}") {
        extra.push(format!(
            "code_challenge={}",
            url_encode_component(&challenge)
        ));
        extra.push("code_challenge_method=S256".to_string());
    }
    if !auth_template.contains("{client_id}") {
        extra.push(format!("client_id={}", url_encode_component(client_id)));
    }
    if !scope.is_empty() && !auth_template.contains("{scope}") {
        extra.push(format!("scope={}", url_encode_component(scope)));
    }
    if !auth_template.contains("response_type") {
        extra.push("response_type=code".to_string());
    }
    if !extra.is_empty() {
        if auth_url.contains('?') {
            if !auth_url.ends_with('?') && !auth_url.ends_with('&') {
                auth_url.push('&');
            }
        } else {
            auth_url.push('?');
        }
        auth_url.push_str(&extra.join("&"));
    }

    crate::elog!("OAuth: open {auth_url}");
    if let Ok(b) = std::env::var("BROWSER") {
        let quoted = auth_url.replace('\'', "'\\''");
        let _ = std::process::Command::new("sh")
            .arg("-c")
            .arg(format!("{b} '{quoted}' >/dev/null 2>&1 &"))
            .spawn();
    }
    let (mut sock, _) =
        tokio::time::timeout(std::time::Duration::from_secs(300), listener.accept())
            .await
            .map_err(|_| anyhow!("OAuth loopback timed out"))??;
    let mut buf = vec![0u8; 8192];
    let n = sock.read(&mut buf).await.unwrap_or(0);
    let req = String::from_utf8_lossy(&buf[..n]).to_string();
    let _ = sock
        .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\r\nagent0: authorization received, you may close this tab.")
        .await;

    let request_target = req
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .unwrap_or("");
    let query = request_target.split('?').nth(1).unwrap_or("");
    let params = parse_callback_query(query);
    if let Some(err) = params.get("error") {
        return Err(anyhow!("OAuth callback error: {err}"));
    }
    if params.get("state").map(|s| s.as_str()) != Some(state.as_str()) {
        return Err(anyhow!("OAuth callback state mismatch"));
    }
    let code = params
        .get("code")
        .filter(|c| !c.is_empty())
        .ok_or_else(|| anyhow!("OAuth callback contained no code"))?
        .clone();
    Ok((code, verifier, redirect_uri))
}

/// Resolve an access token for an OAuth-enabled MCP server: stored token
/// (refreshed when expired), else discovery + PKCE loopback + persist.
async fn resolve_oauth_token(cfg: &McpServerConfig) -> String {
    if !cfg.oauth {
        return String::new();
    }
    let client_id = if cfg.client_id.is_empty() {
        "agent0".to_string()
    } else {
        cfg.client_id.clone()
    };
    if let Some(stored) = load_oauth_token(&cfg.url) {
        if stored.expires_at == 0 || stored.expires_at > crate::config::now_unix() {
            return stored.access_token;
        }
        if !stored.refresh_token.is_empty() {
            let (_, token_url) = discover_oauth_endpoints(&cfg.url).await;
            match refresh_oauth_token(&token_url, &stored.refresh_token, &client_id).await {
                Ok(fresh) => {
                    let _ = save_oauth_token(&cfg.url, &fresh);
                    return fresh.access_token;
                }
                Err(e) => {
                    crate::elog!(
                        "[mcp] OAuth refresh for {} failed: {:#} (reauthenticating)",
                        cfg.name,
                        e
                    );
                }
            }
        }
    }
    let (auth_url, token_url) = discover_oauth_endpoints(&cfg.url).await;
    match pkce_loopback(&auth_url, &token_url, &client_id, &cfg.scope).await {
        Ok((code, verifier, redirect_uri)) => {
            match exchange_code(&token_url, &code, &verifier, &redirect_uri, &client_id).await {
                Ok(tok) => {
                    let _ = save_oauth_token(&cfg.url, &tok);
                    tok.access_token
                }
                Err(e) => {
                    crate::elog!(
                        "[mcp] OAuth token exchange for {} failed: {:#} (continuing unauthenticated)",
                        cfg.name, e
                    );
                    String::new()
                }
            }
        }
        Err(e) => {
            crate::elog!(
                "[mcp] OAuth loopback for {} failed: {:#} (continuing unauthenticated)",
                cfg.name,
                e
            );
            String::new()
        }
    }
}

/// OAuth sign-in for provider presets (e.g. OpenRouter): PKCE loopback
/// against the preset's auth template, then exchange the code at the token
/// URL and return the API key (`access_token` | `api_key` | `key`).
pub async fn oauth_signin(
    prov: &crate::config::ProviderConfig,
    preset: &crate::config::Preset,
) -> Result<String> {
    let _ = &prov.id;
    // A custom base_url (modal/CLI override) retargets sign-in endpoints to
    // the same host (e.g. a local/self-hosted OpenRouter-compatible auth).
    let base = prov.base_url.trim().trim_end_matches('/');
    let (auth_template, token_url): (String, String) = match preset.oauth {
        Some((a, t)) => {
            if !base.is_empty() && base != preset.base_url {
                (
                    format!("{base}/auth?callback_url={{redirect}}"),
                    format!("{base}/auth/keys"),
                )
            } else {
                (a.to_string(), t.to_string())
            }
        }
        None => {
            anyhow::bail!("preset '{}' does not support OAuth sign-in", preset.id)
        }
    };
    let (code, verifier, redirect_uri) =
        pkce_loopback(&auth_template, &token_url, "agent0", "").await?;
    let resp = reqwest::Client::new()
        .post(token_url.as_str())
        .form(&[
            ("grant_type", "authorization_code"),
            ("code", &code),
            ("code_verifier", &verifier),
            ("redirect_uri", &redirect_uri),
            ("client_id", "agent0"),
        ])
        .send()
        .await
        .with_context(|| format!("POST {token_url}"))?;
    let status = resp.status();
    let v: Value = resp.json().await.unwrap_or(Value::Null);
    for field in ["access_token", "api_key", "key", "id"] {
        if let Some(s) = v.get(field).and_then(|k| k.as_str()) {
            if !s.is_empty() {
                return Ok(s.to_string());
            }
        }
    }
    Err(anyhow!(
        "OAuth sign-in failed ({status}): no API key in token response: {}",
        crate::config::truncate(&v.to_string(), 300)
    ))
}

/// Back-compat wrapper: discovery + PKCE loopback + code exchange for a
/// bare MCP server URL, returning the access token.
pub async fn oauth_loopback(server_url: &str) -> Result<String> {
    let (auth_url, token_url) = discover_oauth_endpoints(server_url).await;
    let (code, verifier, redirect_uri) = pkce_loopback(&auth_url, &token_url, "agent0", "").await?;
    let tok = exchange_code(&token_url, &code, &verifier, &redirect_uri, "agent0").await?;
    Ok(tok.access_token)
}

// ---------------- Config discovery ----------------

fn parse_headers_obj(cfg: &Value) -> HashMap<String, String> {
    let mut out = HashMap::new();
    if let Some(obj) = cfg.get("headers").and_then(|h| h.as_object()) {
        for (k, v) in obj {
            if let Some(s) = v.as_str() {
                out.insert(k.clone(), s.to_string());
            }
        }
    }
    out
}

fn oauth_flag(cfg: &Value) -> bool {
    match cfg.get("oauth") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Object(_)) => true,
        Some(_) => true,
    }
}

fn apply_oauth_fields(server: &mut McpServerConfig, cfg: &Value) {
    server.headers = parse_headers_obj(cfg);
    server.oauth = oauth_flag(cfg);
    if let Some(cid) = cfg.get("client_id").and_then(|v| v.as_str()).or_else(|| {
        cfg.get("oauth")
            .and_then(|o| o.get("client_id"))
            .and_then(|v| v.as_str())
    }) {
        server.client_id = cid.to_string();
    }
    if let Some(sc) = cfg.get("scope").and_then(|v| v.as_str()).or_else(|| {
        cfg.get("oauth")
            .and_then(|o| o.get("scope"))
            .and_then(|v| v.as_str())
    }) {
        server.scope = sc.to_string();
    }
}

fn normalize_opencode_mcp(obj: &Value) -> Vec<McpServerConfig> {
    let mut out = Vec::new();
    let Some(mcp) = obj.get("mcp").and_then(|m| m.as_object()) else {
        return out;
    };
    for (name, cfg) in mcp {
        if cfg.get("enabled").and_then(|e| e.as_bool()) == Some(false) {
            continue;
        }
        let typ = cfg
            .get("type")
            .and_then(|t| t.as_str())
            .unwrap_or("local")
            .to_string();
        let mut server = McpServerConfig {
            name: name.clone(),
            enabled: true,
            ..Default::default()
        };
        if typ == "remote" || cfg.get("url").is_some() {
            server.url = cfg
                .get("url")
                .and_then(|u| u.as_str())
                .unwrap_or("")
                .to_string();
            // OpenCode remote servers come in SSE and streamable-HTTP
            // flavours under type:"remote"; a /sse endpoint path selects
            // the persistent SSE transport, everything else HTTP.
            server.transport = if typ == "sse" || server.url.ends_with("/sse") {
                "sse".to_string()
            } else {
                "http".to_string()
            };
        } else {
            server.transport = "stdio".to_string();
            match cfg.get("command") {
                Some(Value::String(s)) => server.command = s.clone(),
                Some(Value::Array(a)) => {
                    if let Some(first) = a.first().and_then(|v| v.as_str()) {
                        server.command = first.to_string();
                        server.args = a
                            .iter()
                            .skip(1)
                            .filter_map(|v| v.as_str().map(|s| s.to_string()))
                            .collect();
                    }
                }
                _ => {}
            }
        }
        apply_oauth_fields(&mut server, cfg);
        if let Some(env_obj) = cfg
            .get("environment")
            .or_else(|| cfg.get("env"))
            .and_then(|e| e.as_object())
        {
            for (k, v) in env_obj {
                if let Some(sv) = v.as_str() {
                    server.env.insert(k.clone(), sv.to_string());
                }
            }
        }
        out.push(server);
    }
    out
}

fn normalize_claude_mcp(obj: &Value) -> Vec<McpServerConfig> {
    let mut out = Vec::new();
    let Some(servers) = obj.get("mcpServers").and_then(|m| m.as_object()) else {
        return out;
    };
    for (name, cfg) in servers {
        if cfg.get("enabled").and_then(|e| e.as_bool()) == Some(false) {
            continue;
        }
        let mut server = McpServerConfig {
            name: name.clone(),
            enabled: true,
            ..Default::default()
        };
        if let Some(url) = cfg.get("url").and_then(|u| u.as_str()) {
            server.transport = match cfg.get("type").and_then(|t| t.as_str()) {
                Some("sse") => "sse".into(),
                _ => "http".into(),
            };
            server.url = url.to_string();
        } else {
            server.transport = "stdio".into();
            server.command = cfg
                .get("command")
                .and_then(|c| c.as_str())
                .unwrap_or("")
                .to_string();
            server.args = cfg
                .get("args")
                .and_then(|a| a.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
        }
        if let Some(env_obj) = cfg.get("env").and_then(|e| e.as_object()) {
            for (k, v) in env_obj {
                if let Some(sv) = v.as_str() {
                    server.env.insert(k.clone(), sv.to_string());
                }
            }
        }
        apply_oauth_fields(&mut server, cfg);
        out.push(server);
    }
    out
}

pub fn discover_mcp_configs(cwd: &Path) -> Vec<McpServerConfig> {
    let mut out: Vec<McpServerConfig> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    let push_all =
        |out: &mut Vec<McpServerConfig>, seen: &mut Vec<String>, items: Vec<McpServerConfig>| {
            for s in items {
                if !seen.contains(&s.name) {
                    seen.push(s.name.clone());
                    out.push(s);
                }
            }
        };
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut cur: Option<&Path> = Some(cwd);
    while let Some(p) = cur {
        dirs.push(p.to_path_buf());
        cur = p.parent();
    }
    let home = crate::skills::home();
    dirs.push(home.join(".config/opencode"));
    dirs.push(home.join(".claude"));
    dirs.push(home_dir());

    for dir in &dirs {
        for (file, kind) in [
            (".mcp.json", "claude"),
            ("opencode.json", "opencode"),
            ("opencode.jsonc", "opencode"),
            (".claude/mcp.json", "claude"),
        ] {
            let p = dir.join(file);
            if !p.exists() {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&p) else {
                continue;
            };
            if let Ok(v) = serde_json::from_str::<Value>(&strip_jsonc_comments(&text)) {
                let items = if kind == "claude" {
                    normalize_claude_mcp(&v)
                } else {
                    normalize_opencode_mcp(&v)
                };
                push_all(&mut out, &mut seen, items);
            }
        }
    }
    out
}

pub fn strip_jsonc_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_str = false;
    let mut esc = false;
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if in_str {
            out.push(c);
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == '"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if c == '"' {
            in_str = true;
            out.push(c);
            i += 1;
            continue;
        }
        if c == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '/' && i + 1 < chars.len() && chars[i + 1] == '*' {
            i += 2;
            while i + 1 < chars.len() && !(chars[i] == '*' && chars[i + 1] == '/') {
                i += 1;
            }
            i += 2;
            continue;
        }
        // trailing commas (jsonc): drop comma immediately before } or ]
        if c == ',' {
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            if j < chars.len() && (chars[j] == '}' || chars[j] == ']') {
                i += 1;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

pub async fn connect_all(cfgs: &[McpServerConfig]) -> HashMap<String, McpClient> {
    let mut map = HashMap::new();
    for cfg in cfgs {
        if !cfg.enabled {
            continue;
        }
        match McpClient::connect(cfg).await {
            Ok(c) => {
                crate::elog!("[mcp] connected {}", cfg.name);
                map.insert(cfg.name.clone(), c);
            }
            Err(e) => crate::elog!("[mcp] {} failed: {:#}", cfg.name, e),
        }
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parse_sse_and_plain() {
        assert!(parse_sse_json("event: message\ndata: {\"id\":1,\"result\":{}}\n").is_some());
        assert!(parse_sse_json("{\"id\":1}").is_some());
    }
    #[test]
    fn normalize_claude_and_opencode() {
        let claude = json!({"mcpServers":{"fs":{"command":"npx","args":["-y","@modelcontextprotocol/server-filesystem","/tmp"]}}});
        let v = normalize_claude_mcp(&claude);
        assert_eq!(v[0].command, "npx");
        assert_eq!(v[0].args.len(), 3);
        let oc = json!({"mcp":{"remote1":{"type":"remote","url":"https://example.com/mcp","enabled":true,"oauth":{}},"local1":{"type":"local","command":["python","server.py"]}}});
        let v2 = normalize_opencode_mcp(&oc);
        assert_eq!(v2.len(), 2);
        assert!(v2.iter().any(|s| s.oauth));
    }
    #[test]
    fn jsonc_strip() {
        let s = strip_jsonc_comments("// hi\n{\"a\":1,}");
        assert!(serde_json::from_str::<Value>(&s).is_ok());
    }
    #[test]
    fn pkce_challenge_rfc7636_vector() {
        // RFC 7636 Appendix B test vector.
        let verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";
        let challenge = pkce_challenge(verifier);
        assert_eq!(challenge, "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM");
        assert_eq!(challenge.len(), 43);
        assert_eq!(base64url_encode(b"hello"), "aGVsbG8");
        assert_eq!(base64url_encode(&[]), "");
    }
    #[test]
    fn callback_query_parse_and_state() {
        let params = parse_callback_query("code=ab%20c%2Fd&state=xyz%3D&plus=a+b&flag");
        assert_eq!(params.get("code").map(|s| s.as_str()), Some("ab c/d"));
        assert_eq!(params.get("state").map(|s| s.as_str()), Some("xyz="));
        assert_eq!(params.get("plus").map(|s| s.as_str()), Some("a b"));
        assert_eq!(params.get("flag").map(|s| s.as_str()), Some(""));
        // State verification as performed by pkce_loopback:
        let expected_state = "xyz=";
        assert_eq!(
            params.get("state").map(|s| s.as_str()),
            Some(expected_state)
        );
        assert_ne!(
            parse_callback_query("code=x&state=other")
                .get("state")
                .map(|s| s.as_str()),
            Some(expected_state)
        );
    }
    #[test]
    fn expand_env_placeholders() {
        let mut env = HashMap::new();
        env.insert("TOKEN".to_string(), "s3cr3t".to_string());
        env.insert("HOST".to_string(), "example.com".to_string());
        assert_eq!(
            expand_env("https://${HOST}/mcp?k={env:TOKEN}", &env),
            "https://example.com/mcp?k=s3cr3t"
        );
        // Unknown var left untouched.
        assert_eq!(expand_env("${NOPE_XYZ_1}", &env), "${NOPE_XYZ_1}");
    }
    #[test]
    fn oauth_endpoint_defaults_strip_mcp() {
        let (auth, tok) = default_oauth_endpoints("https://example.com/mcp");
        assert_eq!(auth, "https://example.com/oauth/authorize");
        assert_eq!(tok, "https://example.com/oauth/token");
        let (auth2, _) = default_oauth_endpoints("https://example.com/custom/");
        assert_eq!(auth2, "https://example.com/custom/oauth/authorize");
        assert_eq!(
            resolve_sse_endpoint("https://h.example/base", "/messages?sessionId=1"),
            "https://h.example/messages?sessionId=1"
        );
        assert_eq!(
            resolve_sse_endpoint("https://h.example/base", "https://other.example/m"),
            "https://other.example/m"
        );
    }
    #[test]
    fn normalize_headers_oauth_and_claude_types() {
        let claude = json!({"mcpServers":{
            "sse1":{"type":"sse","url":"https://x.example/sse","headers":{"Authorization":"Bearer t"},"oauth":true},
            "off":{"type":"http","url":"https://x.example/mcp","enabled":false},
            "noauth":{"type":"http","url":"https://x.example/mcp","oauth":false},
        }});
        let v = normalize_claude_mcp(&claude);
        assert_eq!(v.len(), 2);
        let sse = v.iter().find(|s| s.name == "sse1").unwrap();
        assert_eq!(sse.transport, "sse");
        assert!(sse.oauth);
        assert_eq!(
            sse.headers.get("Authorization").map(|s| s.as_str()),
            Some("Bearer t")
        );
        assert!(!v.iter().find(|s| s.name == "noauth").unwrap().oauth);
        let oc = json!({"mcp":{"r":{"type":"remote","url":"https://x/mcp","headers":{"X-A":"1"},"oauth":false}}});
        let v2 = normalize_opencode_mcp(&oc);
        assert!(!v2[0].oauth);
        assert_eq!(v2[0].headers.get("X-A").map(|s| s.as_str()), Some("1"));
    }
}
