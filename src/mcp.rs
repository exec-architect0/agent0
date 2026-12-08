//! MCP client: stdio (JSON-RPC 2.0 line-delimited), HTTP (JSON-RPC POST),
//! SSE (endpoint discovery + HTTP POST calls), remote OAuth loopback flow.
//! Config discovery: .mcp.json, opencode.json, ~/.config/opencode, agent0 config.

use crate::config::{home_dir, McpServerConfig};
use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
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
    },
}

impl McpClient {
    pub async fn connect(cfg: &McpServerConfig) -> Result<Self> {
        match cfg.transport.as_str() {
            "http" | "sse" => {
                let oauth_token = if cfg.oauth {
                    match oauth_loopback(&cfg.url).await {
                        Ok(tok) => tok,
                        Err(e) => {
                            eprintln!("[mcp] OAuth loopback for {} failed: {:#} (continuing unauthenticated)", cfg.name, e);
                            String::new()
                        }
                    }
                } else {
                    String::new()
                };
                let mut c = McpClient::Http {
                    url: cfg.url.clone(),
                    oauth_token,
                    session_id: None,
                    next_id: 1,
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
            } => {
                let req_id = *next_id;
                *next_id += 1;
                let body = json!({"jsonrpc":"2.0","id":req_id,"method":method,"params":params});
                let client = reqwest::Client::builder()
                    .timeout(std::time::Duration::from_secs(60))
                    .build()?;
                let mut req = client.post(url.as_str()).json(&body);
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
                ..
            } => {
                let client = reqwest::Client::new();
                let mut req = client
                    .post(url.as_str())
                    .json(&json!({"jsonrpc":"2.0","method":method,"params":params}));
                if !oauth_token.is_empty() {
                    req = req.bearer_auth(oauth_token.clone());
                }
                if let Some(sid) = session_id.clone() {
                    req = req.header("Mcp-Session-Id", sid);
                }
                let _ = req.send().await;
                Ok(())
            }
        }
    }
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

/// OAuth loopback: bind ephemeral localhost port, open browser flow URL
/// (printed), wait for ?code=, exchange code for token at token endpoint
/// derived from the server URL's /oauth/token convention when present.
pub async fn oauth_loopback(server_url: &str) -> Result<String> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let port = listener.local_addr()?.port();
    let state = uuid::Uuid::new_v4().simple().to_string();
    let auth_url = format!(
        "{}/oauth/authorize?response_type=code&client_id=agent0&state={}&redirect_uri=http://127.0.0.1:{}/callback",
        server_url.trim_end_matches('/'), state, port
    );
    eprintln!("MCP OAuth: open {auth_url}");
    if let Ok(b) = std::env::var("BROWSER") {
        let _ = std::process::Command::new("sh")
            .arg("-c")
            .arg(format!("{} '{}' >/dev/null 2>&1 &", b, auth_url))
            .spawn();
    }
    let (mut sock, _) =
        tokio::time::timeout(std::time::Duration::from_secs(300), listener.accept())
            .await
            .map_err(|_| anyhow!("OAuth loopback timed out"))??;
    let mut buf = vec![0u8; 8192];
    let n = sock.read(&mut buf).await.unwrap_or(0);
    let req = String::from_utf8_lossy(&buf[..n]).to_string();
    let code = req
        .lines()
        .next()
        .and_then(|l| l.split("code=").nth(1))
        .and_then(|s| s.split(|c: char| c.is_whitespace() || c == '&').next())
        .unwrap_or("")
        .to_string();
    let _ = sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\r\nagent0: authorization received, you may close this tab.").await;
    if code.is_empty() {
        return Err(anyhow!("OAuth callback contained no code"));
    }
    let token_url = format!("{}/oauth/token", server_url.trim_end_matches('/'));
    let resp = reqwest::Client::new()
        .post(&token_url)
        .form(&[
            ("grant_type", "authorization_code"),
            ("code", &code),
            (
                "redirect_uri",
                &format!("http://127.0.0.1:{}/callback", port),
            ),
        ])
        .send()
        .await?;
    let v: Value = resp.json().await.unwrap_or(Value::Null);
    Ok(v.get("access_token")
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .to_string())
}

// ---------------- Config discovery ----------------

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
            server.transport = cfg
                .get("type")
                .and_then(|t| t.as_str())
                .filter(|t| *t == "sse")
                .map(|_| "sse".to_string())
                .unwrap_or_else(|| "http".to_string());
            server.url = cfg
                .get("url")
                .and_then(|u| u.as_str())
                .unwrap_or("")
                .to_string();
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
        server.oauth = cfg.get("oauth").is_some();
        if let Some(env_obj) = cfg.get("environment").and_then(|e| e.as_object()) {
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
        let mut server = McpServerConfig {
            name: name.clone(),
            enabled: true,
            ..Default::default()
        };
        if let Some(url) = cfg.get("url").and_then(|u| u.as_str()) {
            server.transport = "http".into();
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
                eprintln!("[mcp] connected {}", cfg.name);
                map.insert(cfg.name.clone(), c);
            }
            Err(e) => eprintln!("[mcp] {} failed: {:#}", cfg.name, e),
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
}
