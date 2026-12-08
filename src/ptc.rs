//! Programmatic tool calling (PTC): a model writes one JavaScript program and
//! that program calls tools itself, instead of the model emitting one tool
//! call per step. `run_code` executes the program under `node` and brokers its
//! tool requests back through the sequential dispatcher
//! (`crate::tools::dispatch`, sequential notebook/raw-log recording applies).
//!
//! JS-side API available to programs:
//! - `await call(name, args)` — invoke a harness tool; resolves with its result
//!   text. Aliases: `globalThis.__call`, `agent0.call`.
//! - `print(x)` — append a line to the captured program output.
//! - `await subagent(prompt)` — shorthand for
//!   `call("delegate", { task: prompt, peer_tasks: [prompt], reason: "workflow" })`;
//!   spawns one sub-agent and resolves with the delegate tool's result text
//!   (group/peer ids immediately; the sub-agent runs in the background).
//! - The program is an async function body: `return <value>` becomes the
//!   outcome value (serialized as JSON).
//!
//! Wire protocol (JSON lines on the child's stdout/stdin):
//! - child -> parent: `{id,type:"call",name,args}`, `{type:"print",text}`,
//!   `{type:"done",value}`, `{type:"error",text}`.
//! - parent -> child: `{id,result}` (the dispatched tool's text).
//!
//! Reason rule: `run_code` itself requires `reason` (see `REASON_TOOLS`).
//! Sub-calls made by the program inherit it: args lacking a non-empty
//! `reason` get `"nan (via run_code)"` injected before dispatch.
//!
//! Integration (main/tools wiring): add `"run_code"` to
//! `tools::REASON_REQUIRED`, spread `tool_definitions()` into the tool list,
//! and route `run_code` calls to `execute` (which returns `None` for any
//! other tool name so the router can fall through).

use crate::agent::Runner;
use crate::provider::{ToolCall, ToolDef};
use serde_json::{json, Value};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

/// Tools defined by this module that require a non-empty `reason`.
pub const REASON_TOOLS: &[&str] = &["run_code"];

const MAX_TOOL_CALLS: usize = 100;
const DEFAULT_TIMEOUT_MS: u64 = 120_000;
const MAX_TIMEOUT_MS: u64 = 600_000;
const MAX_OUTPUT_BYTES: usize = 200_000;
const MAX_STDERR_BYTES: usize = 16_000;
const INJECTED_REASON: &str = "nan (via run_code)";

/// Result of one `run_program` execution.
#[derive(Debug, Clone, PartialEq)]
pub struct PtcOutcome {
    /// Everything the program sent via `print(x)` (plus any raw stdout lines).
    pub output: String,
    /// The program's returned value (JSON). `None` when it returned
    /// `undefined`/`null` or nothing.
    pub value: Option<Value>,
    /// Number of tool calls the program made through `call`/`subagent`.
    pub tool_calls_made: usize,
}

/// Tool schemas for this module (`run_code` only).
pub fn tool_definitions() -> Vec<ToolDef> {
    vec![ToolDef {
        name: "run_code".to_string(),
        description: "Run a JavaScript program (async function body) under node; the program calls harness tools itself via await call(name,args), prints via print(x), spawns sub-agents via await subagent(prompt) (= call delegate), and its return value is reported as JSON. Sub-calls inherit this call's reason when they omit one. Requires node on PATH.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "program": {"type": "string", "description": "JS async function body. Use call(name,args), print(x), subagent(prompt); return a final value."},
                "timeout_ms": {"type": "integer", "description": "Optional overall timeout ms (default 120000, max 600000)"},
                "reason": {"type": "string", "description": "REQUIRED non-empty: brief decision rationale for this call, or \"nan\"/\"none\" for a trivial action."}
            },
            "required": ["program", "reason"],
            "additionalProperties": false
        }),
    }]
}

/// Bridge entry point: handles `run_code`, returns `None` for any other tool
/// so the caller's router can fall through to other modules/tools.
pub async fn execute(runner: &Runner, call: &ToolCall) -> Option<String> {
    if call.name != "run_code" {
        return None;
    }
    let program = call
        .arguments
        .get("program")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if program.trim().is_empty() {
        return Some("ERROR: run_code requires a non-empty `program` string".to_string());
    }
    let timeout_ms = call
        .arguments
        .get("timeout_ms")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    Some(match run_program(runner, program, timeout_ms).await {
        Ok(outcome) => format_outcome(&outcome),
        Err(e) => format!("ERROR: {e}"),
    })
}

/// Format an outcome for tool-result text: captured prints, then the returned
/// value as JSON, then the tool-call count.
pub(crate) fn format_outcome(outcome: &PtcOutcome) -> String {
    let mut s = String::new();
    let printed = outcome.output.trim_end();
    if !printed.is_empty() {
        s.push_str(printed);
        s.push('\n');
    }
    if let Some(v) = &outcome.value {
        let text = serde_json::to_string(v).unwrap_or_else(|_| "null".to_string());
        s.push_str(&format!("value: {text}\n"));
    }
    s.push_str(&format!("[{} tool calls]", outcome.tool_calls_made));
    s.trim_end().to_string()
}

/// 0 means the default; anything above the cap is clamped to the cap.
fn clamp_timeout_ms(timeout_ms: u64) -> u64 {
    if timeout_ms == 0 {
        DEFAULT_TIMEOUT_MS
    } else {
        timeout_ms.min(MAX_TIMEOUT_MS)
    }
}

async fn node_available() -> bool {
    match tokio::process::Command::new("which")
        .arg("node")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .await
    {
        Ok(out) => out.status.success(),
        Err(_) => false,
    }
}

// The bootstrap is split head/tail so `wrap_program` can splice the user
// program in as the body of the async IIFE without brace-escaping a template.
const WRAP_HEAD: &str = r##"// agent0 ptc runtime (generated by src/ptc.rs - do not edit)
import readline from "node:readline";
const __rl = readline.createInterface({ input: process.stdin, terminal: false });
let __nextId = 0;
const __pending = new Map();
function __post(obj) { process.stdout.write(JSON.stringify(obj) + "\n"); }
__rl.on("line", (line) => {
  try {
    const msg = JSON.parse(line);
    const resolve = __pending.get(String(msg.id));
    if (resolve) { __pending.delete(String(msg.id)); resolve(msg.result); }
  } catch (_) {}
});
// __agent0_ptc_call__
async function call(name, args) {
  const id = String(++__nextId);
  return await new Promise((resolve) => {
    __pending.set(id, resolve);
    __post({ id, type: "call", name, args: args ?? {} });
  });
}
globalThis.__call = call;
globalThis.call = call;
globalThis.agent0 = { call };
// __agent0_ptc_print__
function print(x) {
  const text = typeof x === "string" ? x : (JSON.stringify(x) ?? String(x));
  __post({ type: "print", text });
}
globalThis.print = print;
// __agent0_ptc_subagent__
const subagent = async (prompt) => await call("delegate", { task: prompt, peer_tasks: [prompt], reason: "workflow" });
globalThis.subagent = subagent;
let __value;
try {
  __value = await (async () => {
"##;

const WRAP_TAIL: &str = r##"
  })();
} catch (__e) {
  __post({ type: "error", text: String((__e && __e.stack) || __e) });
  __rl.close();
  process.exitCode = 1;
}
if (process.exitCode !== 1) {
  __post({ type: "done", value: __value === undefined ? null : __value });
  __rl.close();
}
"##;

/// Wrap a user program (an async function body) in the node bootstrap:
/// stdin/stdout JSON-line plumbing, `call`/`print`/`subagent` definitions,
/// and the `done`/`error` terminators.
fn wrap_program(program: &str) -> String {
    let mut s = String::with_capacity(WRAP_HEAD.len() + program.len() + WRAP_TAIL.len());
    s.push_str(WRAP_HEAD);
    s.push_str(program);
    s.push_str(WRAP_TAIL);
    s
}

/// One line emitted by the child program process, as seen by the parent.
#[derive(Debug, Clone, PartialEq)]
enum PtcMsg {
    Call {
        id: String,
        name: String,
        args: Value,
    },
    Print {
        text: String,
    },
    Done {
        value: Value,
    },
    Error {
        text: String,
    },
    /// Non-JSON stdout line (e.g. a stray console.log): treated as output.
    Raw {
        line: String,
    },
}

/// Parse one stdout line from the child into a `PtcMsg`.
fn parse_parent_line(line: &str) -> PtcMsg {
    let v: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(_) => {
            return PtcMsg::Raw {
                line: line.to_string(),
            }
        }
    };
    let id_string = |k: &str| -> String {
        match v.get(k) {
            Some(Value::String(s)) => s.clone(),
            Some(other) => other.to_string(),
            None => String::new(),
        }
    };
    let text_of = |keys: &[&str]| -> String {
        for k in keys {
            if let Some(s) = v.get(k).and_then(|x| x.as_str()) {
                return s.to_string();
            }
        }
        line.to_string()
    };
    match v.get("type").and_then(|t| t.as_str()).unwrap_or("") {
        "call" => PtcMsg::Call {
            id: id_string("id"),
            // Accept both the concrete protocol (`name`) and the
            // `{id,type:"call",tool,args}` spelling.
            name: v
                .get("name")
                .or_else(|| v.get("tool"))
                .and_then(|n| n.as_str())
                .unwrap_or("")
                .to_string(),
            args: v.get("args").cloned().unwrap_or_else(|| json!({})),
        },
        "print" => PtcMsg::Print {
            text: text_of(&["text"]),
        },
        "done" => PtcMsg::Done {
            value: v.get("value").cloned().unwrap_or(Value::Null),
        },
        "error" => PtcMsg::Error {
            text: text_of(&["text", "message", "error"]),
        },
        _ => PtcMsg::Raw {
            line: line.to_string(),
        },
    }
}

/// Normalize sub-call args for dispatch: coerce to a JSON object and inject
/// the inherited reason when the program did not supply a non-empty one.
fn normalize_args(args: Value) -> Value {
    match args {
        Value::Object(mut map) => {
            let ok = map
                .get("reason")
                .and_then(|r| r.as_str())
                .map(|s| !s.trim().is_empty())
                .unwrap_or(false);
            if !ok {
                map.insert("reason".to_string(), json!(INJECTED_REASON));
            }
            Value::Object(map)
        }
        Value::Null => json!({"reason": INJECTED_REASON}),
        other => json!({"value": other, "reason": INJECTED_REASON}),
    }
}

/// Run a JS program under node, brokering its `call`/`print` protocol through
/// `crate::tools::dispatch`. `timeout_ms` 0 = default (120s); capped at 600s.
pub async fn run_program(
    runner: &Runner,
    program: &str,
    timeout_ms: u64,
) -> Result<PtcOutcome, String> {
    if program.trim().is_empty() {
        return Err("run_code: empty program".to_string());
    }
    if !node_available().await {
        return Err("run_code unavailable: node runtime not found".to_string());
    }
    let timeout_ms = clamp_timeout_ms(timeout_ms);
    let dir = runner.cwd.join(".agent0-ptc");
    tokio::fs::create_dir_all(&dir)
        .await
        .map_err(|e| format!("run_code: cannot create {}: {e}", dir.display()))?;
    let path = dir.join(format!("ptc-{}.mjs", uuid::Uuid::new_v4()));
    tokio::fs::write(&path, wrap_program(program))
        .await
        .map_err(|e| format!("run_code: cannot write {}: {e}", path.display()))?;
    let result = run_child(runner, &path, timeout_ms).await;
    let _ = tokio::fs::remove_file(&path).await;
    result
}

async fn run_child(
    runner: &Runner,
    path: &std::path::Path,
    timeout_ms: u64,
) -> Result<PtcOutcome, String> {
    let mut child = tokio::process::Command::new("node")
        .arg(path)
        .current_dir(&runner.cwd)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                "run_code unavailable: node runtime not found".to_string()
            } else {
                format!("run_code: failed to spawn node: {e}")
            }
        })?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "run_code: child stdin unavailable".to_string())?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "run_code: child stdout unavailable".to_string())?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| "run_code: child stderr unavailable".to_string())?;

    // Drain stderr concurrently (capped) so a noisy child cannot deadlock on
    // a full pipe while we block reading stdout.
    let stderr_task = tokio::spawn(async move {
        let mut reader = BufReader::new(stderr);
        let mut buf = String::new();
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line).await {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    if buf.len() < MAX_STDERR_BYTES {
                        buf.push_str(&line);
                    }
                }
            }
        }
        buf
    });

    let mut lines = BufReader::new(stdout).lines();
    let deadline = std::time::Instant::now() + Duration::from_millis(timeout_ms);
    let mut output = String::new();
    let mut tool_calls_made: usize = 0;
    let mut result: Option<Result<PtcOutcome, String>> = None;

    while result.is_none() {
        if *runner.interrupt.borrow() {
            result = Some(Err(format!(
                "run_code: interrupted\noutput so far:\n{output}"
            )));
            break;
        }
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            result = Some(Err(format!(
                "run_code: timed out after {timeout_ms}ms\noutput so far:\n{output}"
            )));
            break;
        }
        let line = match tokio::time::timeout(remaining, lines.next_line()).await {
            Err(_) => {
                result = Some(Err(format!(
                    "run_code: timed out after {timeout_ms}ms\noutput so far:\n{output}"
                )));
                break;
            }
            Ok(Err(e)) => {
                result = Some(Err(format!("run_code: reading node output failed: {e}")));
                break;
            }
            Ok(Ok(None)) => {
                result = Some(Err(format!(
                    "run_code: node exited before reporting done\noutput so far:\n{output}"
                )));
                break;
            }
            Ok(Ok(Some(line))) => line,
        };

        match parse_parent_line(&line) {
            PtcMsg::Print { text } => push_output(&mut output, &text),
            PtcMsg::Raw { line } => push_output(&mut output, &line),
            PtcMsg::Done { value } => {
                result = Some(Ok(PtcOutcome {
                    output: std::mem::take(&mut output),
                    value: if value.is_null() { None } else { Some(value) },
                    tool_calls_made,
                }));
            }
            PtcMsg::Error { text } => {
                result = Some(Err(format!(
                    "run_code: program error:\n{text}\noutput so far:\n{output}"
                )));
            }
            PtcMsg::Call { id, name, args } => {
                if tool_calls_made >= MAX_TOOL_CALLS {
                    result = Some(Err(format!(
                        "run_code: tool call cap ({MAX_TOOL_CALLS}) exceeded\noutput so far:\n{output}"
                    )));
                    break;
                }
                tool_calls_made += 1;
                let call = ToolCall {
                    id: uuid::Uuid::new_v4().to_string(),
                    name: name.clone(),
                    arguments: normalize_args(args),
                };
                let outcome = crate::tools::dispatch(runner, &call).await;
                let reply = format!("{}\n", json!({"id": id, "result": outcome.text}));
                if let Err(e) = stdin.write_all(reply.as_bytes()).await {
                    result = Some(Err(format!(
                        "run_code: writing tool result for '{name}' failed: {e}"
                    )));
                    break;
                }
                if let Err(e) = stdin.flush().await {
                    result = Some(Err(format!(
                        "run_code: flushing tool result for '{name}' failed: {e}"
                    )));
                    break;
                }
            }
        }
    }
    let result =
        result.unwrap_or_else(|| Err("run_code: node exited before reporting done".to_string()));

    // Cleanup: EOF on stdin lets node exit; give it a moment, then kill.
    drop(stdin);
    if tokio::time::timeout(Duration::from_secs(2), child.wait())
        .await
        .is_err()
    {
        let _ = child.kill().await;
        let _ = child.wait().await;
    }
    let stderr_text = tokio::time::timeout(Duration::from_millis(500), stderr_task)
        .await
        .ok()
        .and_then(|r| r.ok())
        .unwrap_or_default();

    match result {
        Ok(outcome) => Ok(outcome),
        Err(e) => {
            let trimmed = stderr_text.trim_end();
            if trimmed.is_empty() || e.contains(trimmed) {
                Err(e)
            } else {
                Err(format!("{e}\n[stderr]\n{trimmed}"))
            }
        }
    }
}

fn push_output(output: &mut String, text: &str) {
    if output.len() < MAX_OUTPUT_BYTES {
        output.push_str(text);
        output.push('\n');
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::{MessageBoard, Registry};
    use crate::config::{Config, ProviderConfig};
    use crate::notebook::Notebook;
    use std::path::PathBuf;
    use std::sync::Arc;
    use tokio::sync::Mutex;

    fn test_runner(tag: &str) -> (Runner, PathBuf) {
        let root = std::env::temp_dir().join(format!(
            "agent0-ptc-test-{tag}-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let notebook = Notebook::open("test-agent", &root.join("notebooks")).unwrap();
        let (_tx, rx) = tokio::sync::watch::channel(false);
        let runner = Runner {
            agent_id: "test-agent".to_string(),
            provider: ProviderConfig {
                id: "test".to_string(),
                display_name: "Test".to_string(),
                base_url: String::new(),
                api_key: String::new(),
                model: String::new(),
                protocol: crate::config::Protocol::OpenAi,
                headers: std::collections::HashMap::new(),
            },
            cwd: root.clone(),
            notebook: Arc::new(Mutex::new(notebook)),
            board: Arc::new(Mutex::new(MessageBoard::default())),
            registry: Arc::new(Mutex::new(Registry::default())),
            config: Config::default(),
            interrupt: rx,
            system_prompt: "test".to_string(),
            max_steps: 5,
        };
        (runner, root)
    }

    fn node_present() -> bool {
        std::process::Command::new("which")
            .arg("node")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }

    #[test]
    fn wrap_program_contains_markers_and_program() {
        let wrapped = wrap_program("print('hi'); return 1;");
        assert!(wrapped.contains("__agent0_ptc_call__"));
        assert!(wrapped.contains("__agent0_ptc_print__"));
        assert!(wrapped.contains("__agent0_ptc_subagent__"));
        assert!(wrapped.contains("globalThis.__call"));
        assert!(wrapped.contains("agent0"));
        assert!(wrapped.contains("(async () => {"));
        assert!(wrapped.contains(r#""done""#));
        assert!(wrapped.contains("print('hi'); return 1;"));
    }

    #[test]
    fn parse_parent_line_call_name_and_tool_alias() {
        let by_name =
            parse_parent_line(r#"{"id":"1","type":"call","name":"shell","args":{"command":"ls"}}"#);
        assert_eq!(
            by_name,
            PtcMsg::Call {
                id: "1".to_string(),
                name: "shell".to_string(),
                args: json!({"command": "ls"}),
            }
        );
        let by_tool = parse_parent_line(
            r#"{"id":2,"type":"call","tool":"glob","args":{"pattern":"**/*.rs"}}"#,
        );
        assert_eq!(
            by_tool,
            PtcMsg::Call {
                id: "2".to_string(),
                name: "glob".to_string(),
                args: json!({"pattern": "**/*.rs"}),
            }
        );
    }

    #[test]
    fn parse_parent_line_print_done_error_raw() {
        assert_eq!(
            parse_parent_line(r#"{"type":"print","text":"hello"}"#),
            PtcMsg::Print {
                text: "hello".to_string()
            }
        );
        assert_eq!(
            parse_parent_line(r#"{"type":"done","value":42}"#),
            PtcMsg::Done { value: json!(42) }
        );
        assert_eq!(
            parse_parent_line(r#"{"type":"error","text":"boom"}"#),
            PtcMsg::Error {
                text: "boom".to_string()
            }
        );
        assert_eq!(
            parse_parent_line("not json at all"),
            PtcMsg::Raw {
                line: "not json at all".to_string()
            }
        );
    }

    #[test]
    fn normalize_args_injects_reason_only_when_missing_or_blank() {
        assert_eq!(
            normalize_args(json!({"command": "ls"})),
            json!({"command": "ls", "reason": INJECTED_REASON})
        );
        assert_eq!(
            normalize_args(json!({"command": "ls", "reason": "  "})),
            json!({"command": "ls", "reason": INJECTED_REASON})
        );
        assert_eq!(
            normalize_args(json!({"command": "ls", "reason": "because testing"})),
            json!({"command": "ls", "reason": "because testing"})
        );
        assert_eq!(
            normalize_args(Value::Null),
            json!({"reason": INJECTED_REASON})
        );
    }

    #[test]
    fn clamp_timeout_defaults_and_caps() {
        assert_eq!(clamp_timeout_ms(0), 120_000);
        assert_eq!(clamp_timeout_ms(5_000), 5_000);
        assert_eq!(clamp_timeout_ms(9_999_999), 600_000);
    }

    #[test]
    fn tool_definitions_has_run_code_with_reason_required() {
        let defs = tool_definitions();
        assert_eq!(defs.len(), 1);
        assert_eq!(defs[0].name, "run_code");
        assert!(REASON_TOOLS.len() == 1 && REASON_TOOLS.contains(&"run_code"));
        let required = defs[0]
            .parameters
            .get("required")
            .and_then(|v| v.as_array())
            .expect("required array");
        assert!(required.contains(&json!("program")));
        assert!(required.contains(&json!("reason")));
    }

    #[tokio::test]
    async fn execute_returns_none_for_other_tools() {
        let (runner, _root) = test_runner("none");
        let call = ToolCall {
            id: "x".to_string(),
            name: "shell".to_string(),
            arguments: json!({}),
        };
        assert!(execute(&runner, &call).await.is_none());
    }

    #[tokio::test]
    async fn run_program_prints_calls_and_returns_value() {
        if !node_present() {
            return; // node-dependent test: skip gracefully when absent
        }
        let (runner, _root) = test_runner("run");
        let program = "print('hello from ptc');\n\
                       const r = await call('definitely_not_a_real_tool', {});\n\
                       return {echo: r};";
        let outcome = run_program(&runner, program, 30_000)
            .await
            .expect("program should run");
        assert!(
            outcome.output.contains("hello from ptc"),
            "output: {}",
            outcome.output
        );
        assert_eq!(outcome.tool_calls_made, 1);
        let value_text = outcome
            .value
            .as_ref()
            .map(|v| v.to_string())
            .unwrap_or_default();
        assert!(
            value_text.contains("ERROR"),
            "unknown tool result should round-trip back to JS, got: {value_text}"
        );
        let formatted = format_outcome(&outcome);
        assert!(
            formatted.contains("[1 tool calls]"),
            "formatted: {formatted}"
        );
    }
}
