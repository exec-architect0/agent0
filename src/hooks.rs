//! Command hooks (Claude Code / OpenCode style, dsh hook-protocol flavoured).
//!
//! Hooks are external shell commands fired at lifecycle events
//! (`PreToolUse`, `PostToolUse`, `UserPromptSubmit`, ...). Each matching hook
//! receives the event payload as JSON on stdin and `AGENT0_HOOK_EVENT=<event>`
//! in its environment. Exit code 2 blocks the operation (and stops further
//! hooks); other failures are reported in the outcome output and execution
//! continues. Each hook times out after 10s.
//!
//! Sources are merged (deduped on exact triples, first occurrence wins):
//! 1. `$AGENT0_HOME/hooks.json` — array of [`HookSpec`]
//! 2. `<ancestor>/.agent0/hooks.json` for every ancestor of `cwd`
//! 3. Claude settings (`~/.claude/settings.json`, `<cwd>/.claude/settings.json`)
//!    flattened by [`parse_claude_hooks`]
//! 4. `~/.config/opencode/opencode.json` `"hooks"` array (tolerant parse)
//!
//! Integration: the dispatcher/runner must call [`run_event_for`] before
//! (blocking) and after tool execution and abort on `HookOutcome.blocked`.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HookSpec {
    pub event: String,
    #[serde(default)]
    pub matcher: Option<String>,
    pub command: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HookOutcome {
    pub blocked: bool,
    pub output: String,
}

type HookKey = (String, Option<String>, String);

fn extend_dedup(out: &mut Vec<HookSpec>, seen: &mut HashSet<HookKey>, specs: Vec<HookSpec>) {
    for s in specs {
        if s.command.trim().is_empty() {
            continue;
        }
        let key = (s.event.clone(), s.matcher.clone(), s.command.clone());
        if seen.insert(key) {
            out.push(s);
        }
    }
}

fn read_json_file(path: &Path) -> Option<serde_json::Value> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

/// Parse an array of [`HookSpec`] values (or an object wrapping one under
/// `"hooks"`). Tolerant: malformed entries are skipped.
pub fn parse_hook_array(value: &serde_json::Value) -> Vec<HookSpec> {
    let arr = if let Some(a) = value.as_array() {
        Some(a.clone())
    } else {
        value.get("hooks").and_then(|h| h.as_array()).cloned()
    };
    match arr {
        Some(items) => items
            .iter()
            .filter_map(|v| serde_json::from_value::<HookSpec>(v.clone()).ok())
            .collect(),
        None => Vec::new(),
    }
}

/// Flatten Claude settings hooks:
/// `{"hooks": {"Event": [{"matcher": .., "hooks": [{"type":"command","command":..}]}]}}`.
/// Also accepts the bare inner `"hooks"` object. Non-`command` hook entries
/// are skipped; an empty/`*` matcher becomes `None` (match all).
pub fn parse_claude_hooks(value: &serde_json::Value) -> Vec<HookSpec> {
    let hooks_obj = value.get("hooks").unwrap_or(value);
    let Some(map) = hooks_obj.as_object() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (event, groups) in map {
        let Some(groups) = groups.as_array() else {
            continue;
        };
        for group in groups {
            let matcher = group.get("matcher").and_then(|m| m.as_str()).and_then(|m| {
                let t = m.trim();
                if t.is_empty() || t == "*" {
                    None
                } else {
                    Some(t.to_string())
                }
            });
            let mut entries: Vec<&serde_json::Value> = Vec::new();
            if let Some(hooks) = group.get("hooks").and_then(|h| h.as_array()) {
                entries.extend(hooks.iter());
            }
            if group.get("command").is_some() {
                entries.push(group);
            }
            for entry in entries {
                if let Some(kind) = entry.get("type").and_then(|t| t.as_str()) {
                    if kind != "command" {
                        continue;
                    }
                }
                let Some(command) = entry.get("command").and_then(|c| c.as_str()) else {
                    continue;
                };
                if command.trim().is_empty() {
                    continue;
                }
                out.push(HookSpec {
                    event: event.clone(),
                    matcher: matcher.clone(),
                    command: command.to_string(),
                });
            }
        }
    }
    out
}

fn real_home() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Discover all hooks for `cwd` from every source (see module docs), deduped.
pub fn discover(cwd: &Path) -> Vec<HookSpec> {
    let mut out: Vec<HookSpec> = Vec::new();
    let mut seen: HashSet<HookKey> = HashSet::new();

    // (1) agent0 home hooks.json
    let home_hooks = crate::config::home_dir().join("hooks.json");
    if let Some(v) = read_json_file(&home_hooks) {
        extend_dedup(&mut out, &mut seen, parse_hook_array(&v));
    }

    // (2) .agent0/hooks.json in cwd and every ancestor
    for anc in cwd.ancestors() {
        let p = anc.join(".agent0/hooks.json");
        if let Some(v) = read_json_file(&p) {
            extend_dedup(&mut out, &mut seen, parse_hook_array(&v));
        }
    }

    // (3) Claude settings: real home, then cwd
    if let Some(home) = real_home() {
        if let Some(v) = read_json_file(&home.join(".claude/settings.json")) {
            extend_dedup(&mut out, &mut seen, parse_claude_hooks(&v));
        }
    }
    if let Some(v) = read_json_file(&cwd.join(".claude/settings.json")) {
        extend_dedup(&mut out, &mut seen, parse_claude_hooks(&v));
    }

    // (4) OpenCode config hooks array (tolerant)
    if let Some(home) = real_home() {
        if let Some(v) = read_json_file(&home.join(".config/opencode/opencode.json")) {
            extend_dedup(&mut out, &mut seen, parse_hook_array(&v));
        }
    }

    out
}

/// Does `spec`'s matcher match this payload? No matcher always matches.
/// Otherwise the matcher is tested against `payload["tool"]` (empty string
/// when absent) as a regex; an invalid regex falls back to substring match.
pub fn hook_matches(spec: &HookSpec, payload: &serde_json::Value) -> bool {
    let Some(matcher) = spec.matcher.as_deref() else {
        return true;
    };
    let tool = payload.get("tool").and_then(|t| t.as_str()).unwrap_or("");
    match regex::Regex::new(matcher) {
        Ok(re) => re.is_match(tool),
        Err(_) => tool.contains(matcher),
    }
}

fn push_text(out: &mut String, text: &str) {
    let t = text.trim();
    if t.is_empty() {
        return;
    }
    if !out.is_empty() {
        out.push('\n');
    }
    out.push_str(t);
}

async fn run_hooks(specs: &[HookSpec], event: &str, payload: &serde_json::Value) -> HookOutcome {
    use tokio::io::AsyncWriteExt;

    let mut outcome = HookOutcome::default();
    let payload_json = serde_json::to_string(payload).unwrap_or_default();

    for spec in specs
        .iter()
        .filter(|s| s.event == event && hook_matches(s, payload))
    {
        let mut cmd = tokio::process::Command::new("sh");
        cmd.arg("-c")
            .arg(&spec.command)
            .env("AGENT0_HOOK_EVENT", event)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                push_text(
                    &mut outcome.output,
                    &format!(
                        "[hook failed to start: {e}; command: {}]",
                        crate::config::truncate(&spec.command, 120)
                    ),
                );
                continue;
            }
        };
        if let Some(mut stdin) = child.stdin.take() {
            // Bound the stdin write too: a hook that never reads stdin must
            // not hang us before the wait_with_output timeout below applies.
            let write_payload = async {
                let _ = stdin.write_all(payload_json.as_bytes()).await;
                let _ = stdin.write_all(b"\n").await;
                let _ = stdin.shutdown().await;
            };
            let _ = tokio::time::timeout(Duration::from_secs(10), write_payload).await;
        }

        let waited = tokio::time::timeout(Duration::from_secs(10), child.wait_with_output()).await;
        let out = match waited {
            Err(_) => {
                push_text(
                    &mut outcome.output,
                    &format!(
                        "[hook timed out after 10s: {}]",
                        crate::config::truncate(&spec.command, 120)
                    ),
                );
                continue;
            }
            Ok(Err(e)) => {
                push_text(&mut outcome.output, &format!("[hook wait failed: {e}]"));
                continue;
            }
            Ok(Ok(o)) => o,
        };

        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        push_text(&mut outcome.output, &stdout);
        let code = out.status.code();
        if code == Some(2) {
            outcome.blocked = true;
            if !stderr.trim().is_empty() {
                push_text(&mut outcome.output, &stderr);
            }
            break;
        }
        if code != Some(0) {
            push_text(
                &mut outcome.output,
                &format!(
                    "[hook exited {}: {}]",
                    code.unwrap_or(-1),
                    crate::config::truncate(&spec.command, 120)
                ),
            );
            if !stderr.trim().is_empty() {
                push_text(&mut outcome.output, &stderr);
            }
        }
    }
    outcome
}

/// Run hooks for `event` discovered from the current working directory.
pub async fn run_event(event: &str, payload: &serde_json::Value) -> HookOutcome {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let specs = discover(&cwd);
    run_hooks(&specs, event, payload).await
}

type DiscoverCacheEntry = Option<(PathBuf, Vec<HookSpec>)>;
static DISCOVER_CACHE: OnceLock<Mutex<DiscoverCacheEntry>> = OnceLock::new();

fn discover_cache() -> &'static Mutex<DiscoverCacheEntry> {
    DISCOVER_CACHE.get_or_init(|| Mutex::new(None))
}

/// Discover hooks for `cwd` (cached per cwd — a single-entry cache, refreshed
/// whenever the requested cwd differs) and run those matching `event`.
pub async fn run_event_for(cwd: &Path, event: &str, payload: &serde_json::Value) -> HookOutcome {
    let specs = {
        let cache = discover_cache();
        let mut guard = match cache.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let hit = guard
            .as_ref()
            .filter(|(p, _)| p == cwd)
            .map(|(_, v)| v.clone());
        match hit {
            Some(s) => s,
            None => {
                let s = discover(cwd);
                *guard = Some((cwd.to_path_buf(), s.clone()));
                s
            }
        }
    };
    run_hooks(&specs, event, payload).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn spec(event: &str, matcher: Option<&str>, command: &str) -> HookSpec {
        HookSpec {
            event: event.to_string(),
            matcher: matcher.map(|m| m.to_string()),
            command: command.to_string(),
        }
    }

    #[test]
    fn matcher_none_matches_all() {
        assert!(hook_matches(
            &spec("PreToolUse", None, "x"),
            &json!({"tool":"shell"})
        ));
        assert!(hook_matches(&spec("PreToolUse", None, "x"), &json!({})));
    }

    #[test]
    fn matcher_substring_and_regex() {
        let s = spec("PreToolUse", Some("shell"), "x");
        assert!(hook_matches(&s, &json!({"tool":"shell"})));
        assert!(hook_matches(&s, &json!({"tool":"xshellx"})));
        assert!(!hook_matches(&s, &json!({"tool":"read_file"})));

        let r = spec("PreToolUse", Some("^write_.*$"), "x");
        assert!(hook_matches(&r, &json!({"tool":"write_file"})));
        assert!(!hook_matches(&r, &json!({"tool":"write-file"})));
        assert!(!hook_matches(&r, &json!({"tool":"xwrite_file"})));
    }

    #[test]
    fn matcher_invalid_regex_falls_back_to_substring() {
        let s = spec("PreToolUse", Some("shell["), "x");
        assert!(hook_matches(&s, &json!({"tool":"xshell[y"})));
        assert!(!hook_matches(&s, &json!({"tool":"shell"})));
        // Missing tool key: target is "", substring "shell[" not present.
        assert!(!hook_matches(&s, &json!({})));
    }

    #[test]
    fn claude_settings_flatten() {
        let v = json!({
            "model": "claude-sonnet-4-5",
            "hooks": {
                "PreToolUse": [
                    {"matcher": "Bash", "hooks": [
                        {"type": "command", "command": "echo pre-bash"},
                        {"type": "prompt", "command": "ignored non-command entry"}
                    ]},
                    {"hooks": [{"type": "command", "command": "echo pre-all"}]}
                ],
                "PostToolUse": [
                    {"matcher": "", "hooks": [{"type": "command", "command": "echo post"}]}
                ]
            }
        });
        let got = parse_claude_hooks(&v);
        // NOTE: serde_json object key order is not guaranteed (BTreeMap
        // without preserve_order), so look up by command, not position.
        assert_eq!(got.len(), 3, "{got:?}");
        let by_cmd = |c: &str| got.iter().find(|h| h.command == c).expect(c);
        assert_eq!(by_cmd("echo pre-bash").event, "PreToolUse");
        assert_eq!(by_cmd("echo pre-bash").matcher.as_deref(), Some("Bash"));
        assert_eq!(by_cmd("echo pre-all").event, "PreToolUse");
        assert_eq!(by_cmd("echo pre-all").matcher, None);
        assert_eq!(by_cmd("echo post").event, "PostToolUse");
        assert_eq!(by_cmd("echo post").matcher, None);
    }

    #[test]
    fn claude_hooks_bare_object_and_garbage() {
        let bare = json!({"SessionStart": [{"matcher": "*", "hooks": [{"command": "echo hi"}]}]});
        let got = parse_claude_hooks(&bare);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].matcher, None);
        assert!(parse_claude_hooks(&json!({"nope": 1})).is_empty());
        assert!(parse_claude_hooks(&json!(null)).is_empty());
        assert!(parse_claude_hooks(&json!([1, 2])).is_empty());
    }

    #[test]
    fn hook_array_tolerant_parse() {
        let v = json!([
            {"event": "PreToolUse", "matcher": "Bash", "command": "echo a"},
            {"event": "PreToolUse", "command": "echo b"},
            {"bogus": true},
            "not an object"
        ]);
        let got = parse_hook_array(&v);
        assert_eq!(got.len(), 2);
        assert_eq!(got[1].matcher, None);
        assert!(parse_hook_array(&json!({"hooks": "nope"})).is_empty());
    }

    #[tokio::test]
    async fn no_hooks_not_blocked() {
        let dir = std::env::temp_dir().join(format!(
            "agent0-hooks-empty-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let out = run_event_for(
            &dir,
            "Agent0TestEventWithNoHooksXYZ",
            &json!({"tool": "shell"}),
        )
        .await;
        assert!(!out.blocked);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn run_hooks_exit2_blocks_and_stops() {
        let specs = vec![
            spec("PreToolUse", None, "echo first-note; exit 2"),
            spec("PreToolUse", None, "echo should-not-run"),
            spec("PostToolUse", None, "echo wrong-event"),
        ];
        let out = run_hooks(&specs, "PreToolUse", &json!({"tool": "shell"})).await;
        assert!(out.blocked);
        assert!(out.output.contains("first-note"), "{}", out.output);
        assert!(!out.output.contains("should-not-run"), "{}", out.output);
    }

    #[tokio::test]
    async fn run_hooks_nonzero_other_continues_and_filters_event() {
        let specs = vec![
            spec(
                "PreToolUse",
                Some("shell"),
                "cat >/dev/null; echo warn-note; exit 1",
            ),
            spec("PreToolUse", Some("read_file"), "echo wrong-tool"),
            spec("PreToolUse", None, "echo second-note"),
        ];
        let out = run_hooks(&specs, "PreToolUse", &json!({"tool": "shell"})).await;
        assert!(!out.blocked);
        assert!(out.output.contains("warn-note"), "{}", out.output);
        assert!(out.output.contains("second-note"), "{}", out.output);
        assert!(!out.output.contains("wrong-tool"), "{}", out.output);
    }
}
