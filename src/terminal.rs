//! Persistent PTY terminals (dsh `ctx.terminals` seam): interactive shells
//! held open across tool calls via `portable-pty`. A reader thread streams
//! shell output into a capped buffer; `terminal_send` writes to the shell's
//! stdin, `terminal_read` returns the buffered tail.
//!
//! Tool bridge contract (wired by main into `tools.rs`):
//! `tool_definitions()` / `execute(runner, call)` / `REASON_TOOLS`;
//! `terminal_open`, `terminal_send`, and `terminal_close` require `reason`.

use crate::provider::{ToolCall, ToolDef};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

pub const REASON_TOOLS: &[&str] = &["terminal_open", "terminal_send", "terminal_close"];

const MAX_BUFFER_CHARS: usize = 200_000;
const OMISSION_NOTE: &str = "[... earlier output omitted ...]\n";
const DEFAULT_TAIL_CHARS: usize = 12_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TerminalRecord {
    pub id: String,
    pub agent_id: String,
    pub shell: String,
    /// running | closed
    pub status: String,
}

struct TerminalHandle {
    writer: Arc<Mutex<Box<dyn Write + Send>>>,
    buffer: Arc<Mutex<String>>,
    child: Arc<Mutex<Box<dyn portable_pty::Child + Send + Sync>>>,
    // Kept alive for the terminal's lifetime; writer/reader are clones of it.
    _master: Box<dyn portable_pty::MasterPty + Send>,
    record: TerminalRecord,
}

fn terminals_map() -> &'static Mutex<HashMap<String, TerminalHandle>> {
    static TERMINALS: OnceLock<Mutex<HashMap<String, TerminalHandle>>> = OnceLock::new();
    TERMINALS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Append `text` to a ring buffer, retaining only the tail (at most
/// [`MAX_BUFFER_CHARS`] chars) prefixed with an omission note once elided.
fn append_ring(buf: &mut String, text: &str) {
    buf.push_str(text);
    let count = buf.chars().count();
    if count <= MAX_BUFFER_CHARS {
        return;
    }
    let keep = MAX_BUFFER_CHARS.saturating_sub(OMISSION_NOTE.chars().count());
    let drop_count = count - keep;
    let byte_idx = buf
        .char_indices()
        .nth(drop_count)
        .map(|(i, _)| i)
        .unwrap_or_else(|| buf.len());
    buf.drain(..byte_idx);
    buf.insert_str(0, OMISSION_NOTE);
}

fn tail_str(s: &str, tail_chars: usize) -> String {
    if tail_chars == 0 {
        return s.to_string();
    }
    let count = s.chars().count();
    if count <= tail_chars {
        return s.to_string();
    }
    let skip = count - tail_chars;
    s.char_indices()
        .nth(skip)
        .map(|(i, _)| s[i..].to_string())
        .unwrap_or_else(|| s.to_string())
}

fn default_shell() -> &'static str {
    #[cfg(windows)]
    {
        "pwsh"
    }
    #[cfg(not(windows))]
    {
        "bash"
    }
}

/// Open a persistent interactive shell in `cwd`, owned by `agent_id`.
/// `shell` defaults to `bash` (unix) / `pwsh` (windows).
pub fn open_terminal(
    agent_id: &str,
    shell: Option<&str>,
    cwd: &Path,
) -> Result<TerminalRecord, String> {
    let shell_name = match shell {
        Some(s) if !s.trim().is_empty() => s.to_string(),
        _ => default_shell().to_string(),
    };

    let pty_system = portable_pty::native_pty_system();
    let pair = pty_system
        .openpty(portable_pty::PtySize {
            rows: 24,
            cols: 80,
            pixel_width: 0,
            pixel_height: 0,
        })
        .map_err(|e| format!("open_terminal: openpty failed: {e}"))?;
    let portable_pty::PtyPair { master, slave } = pair;

    let mut builder = portable_pty::CommandBuilder::new(&shell_name);
    #[cfg(not(windows))]
    {
        let base = std::path::Path::new(&shell_name)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("");
        if matches!(base, "bash" | "sh" | "zsh") {
            builder.arg("-i");
        }
    }
    builder.cwd(cwd);
    builder.env("TERM", "xterm-256color");

    let child = slave
        .spawn_command(builder)
        .map_err(|e| format!("open_terminal: failed to spawn shell '{shell_name}': {e}"))?;
    // Slave side is dropped here; the child owns its ends. Master is kept in
    // the handle for the terminal's lifetime.
    drop(slave);

    let writer = master
        .take_writer()
        .map_err(|e| format!("open_terminal: take_writer failed: {e}"))?;
    let mut reader = master
        .try_clone_reader()
        .map_err(|e| format!("open_terminal: try_clone_reader failed: {e}"))?;

    let buffer = Arc::new(Mutex::new(String::new()));
    let reader_buffer = buffer.clone();
    std::thread::spawn(move || {
        let mut chunk = [0u8; 4096];
        loop {
            match reader.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let text = String::from_utf8_lossy(&chunk[..n]);
                    let mut buf = reader_buffer.lock().unwrap_or_else(|p| p.into_inner());
                    append_ring(&mut buf, &text);
                }
            }
        }
    });

    let uuid = uuid::Uuid::new_v4().simple().to_string();
    let id = format!("term-{}", &uuid[..8]);
    let record = TerminalRecord {
        id: id.clone(),
        agent_id: agent_id.to_string(),
        shell: shell_name,
        status: "running".to_string(),
    };
    let handle = TerminalHandle {
        writer: Arc::new(Mutex::new(writer)),
        buffer,
        child: Arc::new(Mutex::new(child)),
        _master: master,
        record: record.clone(),
    };
    terminals_map()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(id, handle);
    Ok(record)
}

fn handle_writer(id: &str) -> Result<Arc<Mutex<Box<dyn Write + Send>>>, String> {
    let map = terminals_map().lock().unwrap_or_else(|p| p.into_inner());
    map.get(id)
        .map(|h| h.writer.clone())
        .ok_or_else(|| format!("unknown terminal '{id}'"))
}

fn handle_buffer(id: &str) -> Result<Arc<Mutex<String>>, String> {
    let map = terminals_map().lock().unwrap_or_else(|p| p.into_inner());
    map.get(id)
        .map(|h| h.buffer.clone())
        .ok_or_else(|| format!("unknown terminal '{id}'"))
}

/// Write `text` (verbatim, including any newline) to a terminal's shell.
pub fn send_terminal(id: &str, text: &str) -> Result<(), String> {
    let writer = handle_writer(id)?;
    let mut w = writer.lock().unwrap_or_else(|p| p.into_inner());
    w.write_all(text.as_bytes())
        .map_err(|e| format!("send_terminal: write to '{id}' failed: {e}"))?;
    w.flush()
        .map_err(|e| format!("send_terminal: flush to '{id}' failed: {e}"))
}

/// Buffered output tail of a terminal. `tail_chars == 0` returns everything
/// retained.
pub fn read_terminal(id: &str, tail: usize) -> Option<String> {
    let buffer = handle_buffer(id).ok()?;
    let buf = buffer.lock().unwrap_or_else(|p| p.into_inner());
    Some(tail_str(&buf, tail))
}

/// Kill a terminal's shell and forget it. Returns false if unknown.
pub fn close_terminal(id: &str) -> bool {
    let handle = terminals_map()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .remove(id);
    let Some(handle) = handle else {
        return false;
    };
    {
        let mut child = handle.child.lock().unwrap_or_else(|p| p.into_inner());
        let _ = child.kill();
    }
    true
}

/// All terminals belonging to `agent_id`, sorted by id.
pub fn list_terminals(agent_id: &str) -> Vec<TerminalRecord> {
    let map = terminals_map().lock().unwrap_or_else(|p| p.into_inner());
    let mut out: Vec<TerminalRecord> = map
        .values()
        .map(|h| h.record.clone())
        .filter(|r| r.agent_id == agent_id)
        .collect();
    out.sort_by(|a, b| a.id.cmp(&b.id));
    out
}

pub fn tool_definitions() -> Vec<ToolDef> {
    let reason_prop = || json!({"type":"string","description":"REQUIRED non-empty: brief decision rationale for this call, or \"nan\"/\"none\" to explicitly acknowledge a trivial/routine action. Empty/missing reason is rejected."});
    let exec = |name: &str,
                desc: &str,
                mut props: serde_json::Map<String, Value>,
                required: &[&str]|
     -> ToolDef {
        props.insert("reason".to_string(), reason_prop());
        let mut req: Vec<Value> = required.iter().map(|r| json!(r)).collect();
        req.push(json!("reason"));
        ToolDef {
            name: name.into(),
            description: desc.into(),
            parameters: json!({"type":"object","properties":props,"required":req,"additionalProperties":false}),
        }
    };
    let meta = |name: &str,
                desc: &str,
                props: serde_json::Map<String, Value>,
                required: &[&str]|
     -> ToolDef {
        ToolDef {
            name: name.into(),
            description: desc.into(),
            parameters: json!({"type":"object","properties":props,"required":required,"additionalProperties":false}),
        }
    };
    let p = |pairs: &[(&str, Value)]| -> serde_json::Map<String, Value> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect()
    };
    let s = |d: &str| json!({"type":"string","description":d});
    let i = |d: &str| json!({"type":"integer","description":d});

    vec![
        exec(
            "terminal_open",
            "Open a persistent interactive shell (PTY) in the working directory. Stays open across calls; drive it with terminal_send/terminal_read.",
            p(&[("shell", s("Optional shell program (default bash on unix, pwsh on windows)"))]),
            &[],
        ),
        exec(
            "terminal_send",
            "Send text (verbatim) to a persistent terminal's stdin. Include a trailing newline to execute.",
            p(&[
                ("terminal_id", s("Terminal id from terminal_open")),
                ("text", s("Text to send to the shell")),
            ]),
            &["terminal_id", "text"],
        ),
        meta(
            "terminal_read",
            "Read buffered output (tail) of a persistent terminal.",
            p(&[
                ("terminal_id", s("Terminal id from terminal_open")),
                ("tail", i("Optional tail chars to return (default 12000; 0 = all retained)")),
                ("wait_ms", json!({"type":"integer","description":"Wait up to this many ms for new output before returning"})),
            ]),
            &["terminal_id"],
        ),
        meta(
            "terminal_list",
            "List persistent terminals owned by this agent.",
            p(&[]),
            &[],
        ),
        exec(
            "terminal_close",
            "Close a persistent terminal (kills its shell).",
            p(&[("terminal_id", s("Terminal id to close"))]),
            &["terminal_id"],
        ),
    ]
}

fn arg_str(args: &Value, k: &str) -> String {
    args.get(k)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

/// Tool bridge execution. Returns `None` for tools not owned by this module.
pub async fn execute(runner: &crate::agent::Runner, call: &ToolCall) -> Option<String> {
    match call.name.as_str() {
        "terminal_open" => {
            let shell = call
                .arguments
                .get("shell")
                .and_then(|v| v.as_str())
                .map(|s| s.trim())
                .filter(|s| !s.is_empty());
            match open_terminal(&runner.agent_id, shell, &runner.cwd) {
                Ok(rec) => Some(format!(
                    "opened terminal {} shell={} status={} cwd={}",
                    rec.id,
                    rec.shell,
                    rec.status,
                    runner.cwd.display()
                )),
                Err(e) => Some(format!("ERROR: terminal_open: {e}")),
            }
        }
        "terminal_send" => {
            let terminal_id = arg_str(&call.arguments, "terminal_id");
            let text = arg_str(&call.arguments, "text");
            if terminal_id.is_empty() {
                return Some("ERROR: terminal_send: missing terminal_id".to_string());
            }
            match send_terminal(&terminal_id, &text) {
                Ok(()) => Some(format!(
                    "sent {} chars to terminal {terminal_id}",
                    text.len()
                )),
                Err(e) => Some(format!("ERROR: terminal_send: {e}")),
            }
        }
        "terminal_read" => {
            let terminal_id = arg_str(&call.arguments, "terminal_id");
            if terminal_id.is_empty() {
                return Some("ERROR: terminal_read: missing terminal_id".to_string());
            }
            let tail = call
                .arguments
                .get("tail")
                .and_then(|v| v.as_u64())
                .unwrap_or(DEFAULT_TAIL_CHARS as u64) as usize;
            let wait_ms = call
                .arguments
                .get("wait_ms")
                .and_then(|v| v.as_u64())
                .unwrap_or(0)
                .min(10_000);
            if wait_ms > 0 {
                if let Some(initial) = read_terminal(&terminal_id, usize::MAX) {
                    let start_len = initial.len();
                    let deadline =
                        std::time::Instant::now() + std::time::Duration::from_millis(wait_ms);
                    while std::time::Instant::now() < deadline {
                        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                        let grown = read_terminal(&terminal_id, usize::MAX)
                            .map(|s| s.len() > start_len)
                            .unwrap_or(false);
                        if grown {
                            break;
                        }
                    }
                }
            }
            match read_terminal(&terminal_id, tail) {
                Some(out) if out.is_empty() => Some("(no output yet)".to_string()),
                Some(out) => Some(out),
                None => Some(format!(
                    "ERROR: terminal_read: unknown terminal_id '{terminal_id}'"
                )),
            }
        }
        "terminal_list" => {
            let terms = list_terminals(&runner.agent_id);
            if terms.is_empty() {
                return Some("no terminals".to_string());
            }
            let mut out = String::new();
            for t in &terms {
                out.push_str(&format!("{} [{}] shell={}\n", t.id, t.status, t.shell));
            }
            Some(out.trim_end().to_string())
        }
        "terminal_close" => {
            let terminal_id = arg_str(&call.arguments, "terminal_id");
            if terminal_id.is_empty() {
                return Some("ERROR: terminal_close: missing terminal_id".to_string());
            }
            if close_terminal(&terminal_id) {
                Some(format!("closed terminal {terminal_id}"))
            } else {
                Some(format!(
                    "ERROR: terminal_close: unknown terminal_id '{terminal_id}'"
                ))
            }
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn tool_definitions_match_reason_tools() {
        let defs = tool_definitions();
        let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "terminal_open",
                "terminal_send",
                "terminal_read",
                "terminal_list",
                "terminal_close"
            ]
        );
        for def in &defs {
            let req = def
                .parameters
                .get("required")
                .and_then(|v| v.as_array())
                .expect("required array");
            let has_reason = req.iter().any(|v| v.as_str() == Some("reason"));
            assert_eq!(
                has_reason,
                REASON_TOOLS.contains(&def.name.as_str()),
                "tool {} reason requirement mismatch",
                def.name
            );
        }
    }

    #[test]
    fn append_ring_caps_and_keeps_tail() {
        let mut buf = String::new();
        append_ring(&mut buf, &"y".repeat(MAX_BUFFER_CHARS + 50));
        assert_eq!(buf.chars().count(), MAX_BUFFER_CHARS);
        assert!(buf.starts_with(OMISSION_NOTE));
        assert!(buf.ends_with("yyyy"));
    }

    #[test]
    fn open_send_read_close_bash_terminal() {
        if crate::config::which("bash").is_none() {
            return;
        }
        let cwd = std::env::current_dir().expect("cwd");
        let rec = open_terminal("test-agent-term", None, &cwd).expect("open_terminal bash");
        assert_eq!(rec.agent_id, "test-agent-term");
        assert_eq!(rec.status, "running");
        assert!(
            list_terminals("test-agent-term")
                .iter()
                .any(|t| t.id == rec.id),
            "terminal listed"
        );
        send_terminal(&rec.id, "echo hi-from-pty\n").expect("send_terminal");
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut seen = String::new();
        while Instant::now() < deadline {
            seen = read_terminal(&rec.id, 12_000).unwrap_or_default();
            if seen.contains("hi-from-pty") {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(
            seen.contains("hi-from-pty"),
            "pty output missing echo text: {seen:?}"
        );
        assert!(close_terminal(&rec.id), "close_terminal");
        assert!(read_terminal(&rec.id, 12_000).is_none());
        assert!(!close_terminal(&rec.id), "second close must be false");
    }
}
