//! Native LSP integration: auto-detect language server by file extension,
//! spawn it, JSON-RPC initialize/didOpen, diagnostics, definition, references.

use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use std::path::Path;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};

pub fn detect_server(path: &Path) -> Option<(String, Vec<String>)> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    let candidates: &[&str] = match ext.as_str() {
        "rs" => &["rust-analyzer"],
        "py" | "pyi" => &["pyright-langserver", "pyright", "pylsp"],
        "ts" | "tsx" | "js" | "jsx" | "mts" | "cts" | "mjs" | "cjs" => {
            &["typescript-language-server"]
        }
        "go" => &["gopls"],
        "c" | "h" | "cpp" | "cc" | "cxx" | "hpp" => &["clangd"],
        "java" => &["jdtls"],
        "rb" => &["solargraph"],
        "lua" => &["lua-language-server"],
        "sh" | "bash" | "zsh" => &["bash-language-server"],
        "json" => &["vscode-json-language-server"],
        "toml" => &["taplo"],
        _ => &[],
    };
    for cand in candidates {
        if crate::config::which(cand).is_some() {
            let args: Vec<String> = match *cand {
                "typescript-language-server"
                | "pyright-langserver"
                | "pyright"
                | "vscode-json-language-server" => vec!["--stdio".to_string()],
                "bash-language-server" => vec!["start".to_string()],
                "taplo" => vec!["lsp".to_string()],
                "solargraph" => vec!["stdio".to_string()],
                "jdtls" => {
                    let data_dir = std::env::temp_dir().join(format!("jdtls-data-{ext}"));
                    let _ = std::fs::create_dir_all(&data_dir);
                    vec!["-data".to_string(), data_dir.display().to_string()]
                }
                _ => vec![],
            };
            return Some((cand.to_string(), args));
        }
    }
    None
}

pub fn file_uri(path: &Path) -> String {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_default().join(path)
    };
    // Minimal percent-encoding (audit fix): encode non-path-safe bytes.
    let mut enc = String::with_capacity(abs.display().to_string().len());
    for b in abs.display().to_string().bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' | b':' => {
                enc.push(b as char)
            }
            _ => enc.push_str(&format!("%{b:02X}")),
        }
    }
    format!("file://{enc}")
}

pub fn language_id(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "rs" => "rust",
        "py" | "pyi" => "python",
        "ts" | "mts" | "cts" => "typescript",
        "tsx" => "typescriptreact",
        "js" | "mjs" | "cjs" => "javascript",
        "jsx" => "javascriptreact",
        "go" => "go",
        "c" | "h" => "c",
        "cpp" | "cc" | "cxx" | "hpp" => "cpp",
        "java" => "java",
        "rb" => "ruby",
        "lua" => "lua",
        "sh" | "bash" | "zsh" => "shellscript",
        "json" => "json",
        "toml" => "toml",
        _ => "plaintext",
    }
}

pub struct LspClient {
    child: Child,
    _stdin: tokio::process::ChildStdin,
    reader: BufReader<tokio::process::ChildStdout>,
    next_id: u64,
    pending: Vec<Value>,
    server_caps: Value,
}

fn pull_diagnostics_supported(server_caps: &Value) -> bool {
    server_caps
        .get("textDocument")
        .and_then(|t| t.get("diagnostic"))
        .map(|v| !v.is_null())
        .unwrap_or(false)
}

impl LspClient {
    pub async fn start(server: &str, args: &[String], root: &Path) -> Result<Self> {
        let mut child = Command::new(server)
            .args(args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .current_dir(root)
            .spawn()
            .with_context(|| format!("spawn LSP {server}"))?;
        if let Some(stderr) = child.stderr.take() {
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    crate::elog!("[lsp stderr] {line}");
                }
            });
        }
        let stdin = child.stdin.take().ok_or_else(|| anyhow!("no stdin"))?;
        let stdout = child.stdout.take().ok_or_else(|| anyhow!("no stdout"))?;
        let mut c = Self {
            child,
            _stdin: stdin,
            reader: BufReader::new(stdout),
            next_id: 1,
            pending: Vec::new(),
            server_caps: Value::Null,
        };
        let root_uri = file_uri(root);
        let init = c
            .request(
                "initialize",
                json!({
                    "processId": std::process::id(),
                    "rootUri": root_uri,
                    "rootPath": root.display().to_string(),
                    "capabilities": {
                        "textDocument": {
                            "publishDiagnostics": {"relatedInformation": true},
                            "diagnostic": {},
                            "definition": {"dynamicRegistration": false},
                            "references": {"dynamicRegistration": false}
                        }
                    },
                    "workspaceFolders": [{"uri": root_uri, "name": "workspace"}]
                }),
            )
            .await?;
        c.server_caps = init.get("capabilities").cloned().unwrap_or(Value::Null);
        c.notify("initialized", json!({})).await;
        Ok(c)
    }

    async fn send_raw(&mut self, value: &Value) -> Result<()> {
        let body = value.to_string();
        let header = format!("Content-Length: {}\r\n\r\n", body.len());
        self._stdin.write_all(header.as_bytes()).await?;
        self._stdin.write_all(body.as_bytes()).await?;
        self._stdin.flush().await?;
        Ok(())
    }

    async fn read_message(&mut self) -> Result<Value> {
        // headers until blank line
        let mut content_length: usize = 0;
        loop {
            let mut line = String::new();
            let n = tokio::time::timeout(Duration::from_secs(20), self.reader.read_line(&mut line))
                .await
                .map_err(|_| anyhow!("LSP read timeout"))??;
            if n == 0 {
                return Err(anyhow!("LSP server closed"));
            }
            let t = line.trim().to_string();
            if t.is_empty() {
                break;
            }
            if let Some(rest) = t.to_lowercase().strip_prefix("content-length:") {
                content_length = rest.trim().parse().unwrap_or(0);
            }
        }
        if content_length == 0 {
            return Err(anyhow!("LSP message without Content-Length"));
        }
        let mut buf = vec![0u8; content_length];
        tokio::time::timeout(
            Duration::from_secs(20),
            read_exact(&mut self.reader, &mut buf),
        )
        .await
        .map_err(|_| anyhow!("LSP body timeout"))??;
        serde_json::from_slice(&buf).context("parse LSP message")
    }

    async fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        let id = self.next_id;
        self.next_id += 1;
        self.send_raw(&json!({"jsonrpc":"2.0","id":id,"method":method,"params":params}))
            .await?;
        loop {
            let msg = self.read_message().await?;
            if msg.get("id").and_then(|i| i.as_u64()) == Some(id) {
                if let Some(err) = msg.get("error") {
                    return Err(anyhow!("LSP {method}: {err}"));
                }
                return Ok(msg.get("result").cloned().unwrap_or(Value::Null));
            }
            // Server notifications (method, no id) are buffered: diagnostics
            // published while a request is in flight must not be lost.
            if msg.get("method").is_some() && msg.get("id").is_none() {
                self.pending.push(msg);
                continue;
            }
            // Server->client requests: respond with null to keep it happy.
            if msg.get("method").is_some() && msg.get("id").is_some() {
                let rid = msg.get("id").cloned().unwrap_or(Value::Null);
                let _ = self
                    .send_raw(&json!({"jsonrpc":"2.0","id":rid,"result":Value::Null}))
                    .await;
            }
        }
    }

    async fn notify(&mut self, method: &str, params: Value) {
        let _ = self
            .send_raw(&json!({"jsonrpc":"2.0","method":method,"params":params}))
            .await;
    }

    fn take_pending_diagnostics(&mut self, uri: &str) -> Vec<String> {
        let drained = std::mem::take(&mut self.pending);
        let mut out = Vec::new();
        for msg in drained {
            let is_matching_diag = msg.get("method").and_then(|m| m.as_str())
                == Some("textDocument/publishDiagnostics")
                && msg
                    .get("params")
                    .and_then(|p| p.get("uri"))
                    .and_then(|u| u.as_str())
                    == Some(uri);
            if is_matching_diag {
                if let Some(arr) = msg
                    .get("params")
                    .and_then(|p| p.get("diagnostics"))
                    .and_then(|d| d.as_array())
                {
                    out.extend(arr.iter().map(format_diagnostic));
                }
            } else {
                self.pending.push(msg);
            }
        }
        out
    }

    /// didOpen + collect publishDiagnostics for a short window; also try pull diagnostics.
    pub async fn diagnostics(&mut self, path: &Path) -> Result<Vec<String>> {
        let uri = file_uri(path);
        let text = std::fs::read_to_string(path).unwrap_or_default();
        let lang = language_id(path).to_string();
        self.notify(
            "textDocument/didOpen",
            json!({"textDocument":{"uri":uri,"languageId":lang,"version":1,"text":text}}),
        )
        .await;
        // 1. Push diagnostics already buffered during earlier requests.
        let mut diags = self.take_pending_diagnostics(&uri);
        // 2. Pull diagnostics if the server advertised support. Notifications
        //    arriving during the pull are buffered in `pending` (request()),
        //    so nothing is lost by pulling first.
        if pull_diagnostics_supported(&self.server_caps) {
            if let Ok(Ok(r)) = tokio::time::timeout(
                Duration::from_secs(5),
                self.request(
                    "textDocument/diagnostic",
                    json!({"textDocument":{"uri":uri}}),
                ),
            )
            .await
            {
                let items = r
                    .get("items")
                    .and_then(|i| i.as_array())
                    .cloned()
                    .unwrap_or_default();
                if !items.is_empty() {
                    return Ok(items.iter().map(format_diagnostic).collect());
                }
            }
            diags.extend(self.take_pending_diagnostics(&uri));
        }
        // 3. Collect remaining push notifications for a short window.
        let deadline = tokio::time::Instant::now() + Duration::from_millis(2500);
        while tokio::time::Instant::now() < deadline {
            match tokio::time::timeout(Duration::from_millis(400), self.read_message()).await {
                Ok(Ok(msg)) => {
                    if msg.get("method").is_some() && msg.get("id").is_some() {
                        let rid = msg.get("id").cloned().unwrap_or(Value::Null);
                        let _ = self
                            .send_raw(&json!({"jsonrpc":"2.0","id":rid,"result":Value::Null}))
                            .await;
                        continue;
                    }
                    if msg.get("method").and_then(|m| m.as_str())
                        == Some("textDocument/publishDiagnostics")
                        && msg
                            .get("params")
                            .and_then(|p| p.get("uri"))
                            .and_then(|u| u.as_str())
                            == Some(uri.as_str())
                    {
                        if let Some(arr) = msg
                            .get("params")
                            .and_then(|p| p.get("diagnostics"))
                            .and_then(|d| d.as_array())
                        {
                            diags.extend(arr.iter().map(format_diagnostic));
                        }
                    } else if msg.get("method").is_some() {
                        self.pending.push(msg);
                    }
                }
                Ok(Err(_)) => break, // server closed/errored: stop waiting
                _ => {}              // timeout tick: keep collecting until deadline
            }
        }
        Ok(diags)
    }

    pub async fn definition(
        &mut self,
        path: &Path,
        line: u32,
        character: u32,
    ) -> Result<Vec<String>> {
        let uri = file_uri(path);
        let r = self
            .request(
                "textDocument/definition",
                json!({
                    "textDocument":{"uri":uri},
                    "position":{"line":line,"character":character}
                }),
            )
            .await?;
        Ok(format_locations(&r))
    }

    pub async fn references(
        &mut self,
        path: &Path,
        line: u32,
        character: u32,
        include_decl: bool,
    ) -> Result<Vec<String>> {
        let uri = file_uri(path);
        let r = self
            .request(
                "textDocument/references",
                json!({
                    "textDocument":{"uri":uri},
                    "position":{"line":line,"character":character},
                    "context":{"includeDeclaration":include_decl}
                }),
            )
            .await?;
        Ok(format_locations(&r))
    }

    pub async fn shutdown(&mut self) {
        let _ = tokio::time::timeout(
            Duration::from_secs(3),
            self.request("shutdown", Value::Null),
        )
        .await;
        let _ = self.child.kill().await;
    }
}

async fn read_exact(r: &mut BufReader<tokio::process::ChildStdout>, buf: &mut [u8]) -> Result<()> {
    use tokio::io::AsyncReadExt;
    r.read_exact(buf).await?;
    Ok(())
}

fn format_diagnostic(d: &Value) -> String {
    let range = d.get("range");
    let line = range
        .and_then(|r| r.get("start"))
        .and_then(|s| s.get("line"))
        .and_then(|l| l.as_u64())
        .unwrap_or(0)
        + 1;
    let ch = range
        .and_then(|r| r.get("start"))
        .and_then(|s| s.get("character"))
        .and_then(|l| l.as_u64())
        .unwrap_or(0)
        + 1;
    let sev = match d.get("severity").and_then(|s| s.as_u64()) {
        Some(1) => "error",
        Some(2) => "warning",
        Some(3) => "info",
        Some(4) => "hint",
        _ => "diagnostic",
    };
    let msg = d.get("message").and_then(|m| m.as_str()).unwrap_or("");
    let src = d.get("source").and_then(|s| s.as_str()).unwrap_or("");
    format!("{sev} L{line}:{ch} [{src}] {msg}")
}

fn format_locations(r: &Value) -> Vec<String> {
    let mut out = Vec::new();
    let items: Vec<Value> = match r {
        Value::Array(a) => a.clone(),
        Value::Object(_) => vec![r.clone()],
        _ => vec![],
    };
    for loc in &items {
        let uri = loc
            .get("uri")
            .and_then(|u| u.as_str())
            .or_else(|| loc.get("targetUri").and_then(|u| u.as_str()))
            .unwrap_or("");
        let range = loc
            .get("range")
            .or_else(|| loc.get("targetRange"))
            .or_else(|| loc.get("targetSelectionRange"));
        let line = range
            .and_then(|x| x.get("start"))
            .and_then(|s| s.get("line"))
            .and_then(|l| l.as_u64())
            .unwrap_or(0)
            + 1;
        let ch = range
            .and_then(|x| x.get("start"))
            .and_then(|s| s.get("character"))
            .and_then(|l| l.as_u64())
            .unwrap_or(0)
            + 1;
        out.push(format!("{}:{}:{}", uri, line, ch));
    }
    out
}

pub async fn run_diagnostics(path: &Path, root: &Path) -> Result<String> {
    let (server, args) = detect_server(path).ok_or_else(|| anyhow!("no language server found for {} (install rust-analyzer / pyright / typescript-language-server / gopls …)", path.display()))?;
    let mut client = LspClient::start(&server, &args, root).await?;
    let diags = client.diagnostics(path).await?;
    client.shutdown().await;
    if diags.is_empty() {
        Ok(format!("{server}: no diagnostics for {}", path.display()))
    } else {
        Ok(format!(
            "{server} diagnostics for {}:\n{}",
            path.display(),
            diags.join("\n")
        ))
    }
}

pub async fn run_definition(path: &Path, root: &Path, line1: u32, ch0: u32) -> Result<String> {
    let (server, args) =
        detect_server(path).ok_or_else(|| anyhow!("no language server for {}", path.display()))?;
    let mut client = LspClient::start(&server, &args, root).await?;
    let text = std::fs::read_to_string(path).unwrap_or_default();
    client.notify("textDocument/didOpen", json!({"textDocument":{"uri":file_uri(path),"languageId":language_id(path),"version":1,"text":text}})).await;
    let locs = client
        .definition(path, line1.saturating_sub(1), ch0)
        .await?;
    client.shutdown().await;
    Ok(if locs.is_empty() {
        format!("{server}: no definition found")
    } else {
        format!("definition:\n{}", locs.join("\n"))
    })
}

pub async fn run_references(path: &Path, root: &Path, line1: u32, ch0: u32) -> Result<String> {
    let (server, args) =
        detect_server(path).ok_or_else(|| anyhow!("no language server for {}", path.display()))?;
    let mut client = LspClient::start(&server, &args, root).await?;
    let text = std::fs::read_to_string(path).unwrap_or_default();
    client.notify("textDocument/didOpen", json!({"textDocument":{"uri":file_uri(path),"languageId":language_id(path),"version":1,"text":text}})).await;
    let locs = client
        .references(path, line1.saturating_sub(1), ch0, true)
        .await?;
    client.shutdown().await;
    Ok(if locs.is_empty() {
        format!("{server}: no references found")
    } else {
        format!("references:\n{}", locs.join("\n"))
    })
}

/// Doctor helper.
pub fn detected_servers(cwd: &Path) -> Vec<String> {
    let mut out = Vec::new();
    for (label, ext) in [
        ("rust", "rs"),
        ("python", "py"),
        ("typescript", "ts"),
        ("go", "go"),
    ] {
        let probe = cwd.join(format!("probe.{ext}"));
        if let Some((server, _)) = detect_server(&probe) {
            out.push(format!("{label}: {server}"));
        } else {
            out.push(format!("{label}: (not installed)"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn detect_by_extension_when_installed_or_none() {
        // rust-analyzer may or may not exist on CI; just ensure no panic + uri shape.
        let _ = detect_server(Path::new("src/main.rs"));
        assert_eq!(file_uri(Path::new("/tmp/a.rs")), "file:///tmp/a.rs");
        assert!(detect_server(Path::new("x.zzzunknown")).is_none());
    }
    #[test]
    fn format_diagnostic_shape() {
        let d = json!({"range":{"start":{"line":4,"character":2}},"severity":1,"message":"mismatch","source":"rustc"});
        assert!(format_diagnostic(&d).contains("error L5:3"));
    }
    #[test]
    fn pull_diagnostics_capability_detection() {
        assert!(pull_diagnostics_supported(
            &json!({"textDocument":{"diagnostic":{}}})
        ));
        assert!(!pull_diagnostics_supported(&json!({"textDocument":{}})));
        assert!(!pull_diagnostics_supported(&Value::Null));
    }
}
