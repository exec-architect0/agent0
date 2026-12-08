# AGENTS.md — working in this repo

`agent0` is a Rust AI coding-agent harness: a clean-room port of the `dsh`
(DeepSeek Harness, MIT) architecture. Original Rust code, GPL-3.0-only.
Do not copy upstream `dsh` source. Design and invariants:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Build & test

```sh
cargo check --all-targets
cargo fmt --all                            # check: cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings  # warnings are errors in CI
cargo test --all-targets                   # no network/keys needed
cargo build --release
```

CI (`.github/workflows/ci.yml`, Ubuntu + macOS) runs exactly the check/fmt/
clippy/test commands above, then builds release and smoke-tests
`--version`/`--help`/`doctor`.

## Module map (one seam each)

| File | Owns |
| --- | --- |
| `src/provider.rs` | LLM adapter: unified `ChatMessage`/`ToolCall` over OpenAI-compat (SSE streaming), Anthropic, Gemini |
| `src/tools.rs` | Tool schemas + guarded sequential dispatcher; reason-required rule; MCP pool |
| `src/notebook.rs` | Per-agent canonical notebook + append-only immutable raw log |
| `src/agent.rs` | `Registry` (hierarchy/job groups/Monitor), message board, worktrees, `Runner` turn/step loop |
| `src/compaction.rs` | Out-of-band compaction handoff + boot messages; deterministic fallback |
| `src/config.rs` | Provider presets, `config.json` (0600, atomic), model auto-discovery, `AGENT0_HOME`/`AGENT0_CONFIG` paths |
| `src/mcp.rs` | MCP client: stdio/http/sse + OAuth loopback; discovery from `opencode.json`/`.mcp.json` |
| `src/lsp.rs` | Native LSP auto-detect by extension; diagnostics/definition/references (spawn-per-call) |
| `src/skills.rs` | `AGENTS.md`/`SYSTEM.md`/`CLAUDE.md` collection, `SKILL.md` progressive loading, slash templates |
| `src/tui.rs` | ratatui TUI: multi-chat, provider modal, agent graph (`G`) |
| `src/main.rs` | CLI: `tui` / `run` / `doctor` / `providers` / `mcp` |

## Invariants — do not break

1. **Reason-required tools.** Every execution tool requires a non-empty
   `reason` (`"nan"`/`"none"` ok for trivial actions). Enforced in the JSON
   schema *and* `tools::validate_reason` / `REASON_REQUIRED`; notebook meta
   tools are exempt. New execution tool ⇒ add to `REASON_REQUIRED`.
2. **Immutable raw log.** `raw_log.jsonl` is append-only. Never rewrite,
   truncate, reorder, or delete entries — including in compaction. Elision
   happens only in derived views (`compacted_view`).
3. **No notebook insert.** No insert/move/renumber API or tool exists by
   design. Dispatcher reserves monotonic `exec_id` *before* execution, then
   records command + reason + raw output — failures included.
   `delete_reason` erases only the reason string; `edit_note` only appends
   footnotes. Commands/outputs/history are never overwritten.
4. **Sequential dispatch.** Tool calls execute in order (reserve → execute →
   record, output preview 2000 chars, 12 000 chars returned to model).
5. **Board scoping.** Direct messages only parent↔child or same-group;
   anything else routes via sender's Monitor/parent. Delivery is
   run-then-deliver (rides the recipient's next tool result).
6. **Compaction** is tool-less and out-of-band; it boots a fresh context
   (System + Handoff + Compacted Notebook + Git snapshot) at the 78% soft
   watermark or on `/compact`. Keep the deterministic fallback working.
7. **Config hygiene.** `config.json` holds API keys: atomic temp+rename,
   `0600`, parent dir `0700`. Never log full keys.
8. **Lock order: registry → board, always.** Holding the registry lock you
   may take the board lock; never reverse it (watchdog/`board_send`
   deadlock fix). Never hold board while taking registry.
9. **Monitor runners only via `wake_monitor_runner`.** Delegate alignment
   (before peers spawn), escalate/watchdog/completion all wake through it;
   it no-ops if the Monitor is already `RUNNING` (double-spawn guard), and
   a finished Monitor run sleeps again (`SleepingMonitor`, not
   `COMPLETED`). Pause/Stop/Archive take effect at runner step boundaries.
10. **Test isolation.** Tests touching state must use `test_home()` (temp
    dir + `AGENT0_HOME` override) — never the real `~/.agent0`.

## Adding things

- **Tool:** `ToolDef` in `tools::tool_definitions` (use the `exec`/`meta`
  helpers) → name into `REASON_REQUIRED` if it executes → arm in
  `tools::execute` → `command_summary` case if needed → tests in-module.
- **Provider preset:** entry in `config::presets()` (id, base URL, protocol,
  key env var, default model). Discovery is per-protocol in
  `config::discover_models`/`parse_models_body`.
- Tests live in `#[cfg(test)]` at the bottom of the module they cover.
  Update the module's `//!` doc comment when you change its contract.
