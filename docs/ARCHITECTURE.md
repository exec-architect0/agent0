# agent0 architecture

`agent0` is a clean-room Rust port of the DeepSeek Harness (`dsh`,
<https://github.com/deepseek-ai/deepseek-harness>, MIT) core architecture.
No `dsh` source was copied; the seams were re-implemented in Rust and
extended with a CLM canonical notebook, out-of-band compaction, a recursive
multi-agent hierarchy with a scoped message board, and a ratatui TUI.
This crate is GPL-3.0-only (see [LICENSE](../LICENSE)).

This document describes what the code in `src/` actually does, including
places where the implementation is deliberately narrower than the design
story (see [Known gaps](#known-gaps)).

## Design principles

1. **Everything is a seam.** The LLM adapter, tool registry, session log,
   agent loop, and profiles are separate modules with narrow contracts, so
   swapping one (e.g. a provider protocol) does not touch the loop.
2. **The notebook is the audit trail.** Commands, reasons, and outputs are
   recorded for every tool call, in execution order, failures included.
   Model context is a *view* over that trail, never the trail itself.
3. **Append-only history.** The raw log is never rewritten. Corrections are
   footnotes; compaction produces a new boot context instead of editing the
   past.
4. **Sequential, ordered dispatch.** Tool calls execute one at a time and
   receive their `exec_id` before running, so ordering is stable even when
   execution fails.
5. **Deterministic fallbacks.** Compaction, scoping, wake notes, routing,
   and model parsing all have non-LLM paths, so behaviour stays defined when
   a provider is unreachable.
6. **Run-then-deliver messaging.** Inter-agent messages never interrupt a
   step; they ride the recipient's next tool result.

## Module map

| File | Responsibility | Key types / functions |
| --- | --- | --- |
| `src/main.rs` | CLI dispatch (`tui`/`run`/`doctor`/`providers`/`mcp`), startup wiring (env-seeded config, MCP connect), headless runner construction | `main`, `run_tui`, `run_headless`, `doctor`, `providers_cmd`, `mcp_cmd` |
| `src/provider.rs` | LLM client seam: one internal vocabulary (`ChatMessage`, `ToolCall`, `ToolDef`) over three wire protocols | `complete`, `complete_openai` (+ SSE streaming), `complete_anthropic`, `complete_gemini`, `parse_openai_reply` |
| `src/config.rs` | Provider presets, persistent config, model auto-discovery, path/env resolution | `Preset`/`presets`, `Config`, `discover_models`, `parse_models_body`, `home_dir`/`config_path`/`state_dir` |
| `src/tools.rs` | Tool schemas + guarded sequential dispatcher; MCP pool | `tool_definitions`, `validate_reason`, `dispatch`, `execute`, `mcp_call_via_pool` |
| `src/notebook.rs` | Per-agent canonical notebook + immutable raw log | `Notebook`, `Cell`, `record`, `delete_reason`, `edit_note`, `read_raw_log`, `compacted_view` |
| `src/compaction.rs` | Handoff summary, compaction prompt, boot messages, deterministic fallback | `HandoffSummary`, `deterministic_handoff`, `build_compaction_prompt`, `boot_messages` |
| `src/agent.rs` | Registry (agents/job groups), Monitor, message board, worktrees, `Runner` loop, sub-agent spawning, system prompt | `Registry`, `JobGroup`, `MessageBoard`, `Runner::run_turn`, `Runner::compact`, `spawn_subagent`, `wake_monitor_runner`, `git_snapshot` |
| `src/mcp.rs` | MCP client (stdio/http/sse), OAuth loopback, config discovery/normalization | `McpClient`, `connect_all`, `oauth_loopback`, `discover_mcp_configs`, `strip_jsonc_comments` |
| `src/lsp.rs` | Native LSP: server auto-detection, spawn, diagnostics/definition/references | `detect_server`, `LspClient`, `run_diagnostics`, `run_definition`, `run_references` |
| `src/skills.rs` | Instruction discovery, `SKILL.md` progressive loading, slash templates | `collect_instructions`, `instructions_block`, `discover_skills`, `load_skill_body`, `skills_catalogue`, `slash_command_template` |
| `src/tui.rs` | ratatui/crossterm front end: multi-chat UI, provider modal, agent graph, help | `App`, `ChatSession`, `ProviderModal`, `graph_positions` |

### dsh seam mapping

| dsh seam concept | Rust module | Notes |
| --- | --- | --- |
| LLM adapter (`ctx.llm`) | `provider.rs` (+ presets in `config.rs`) | `complete()` dispatches on `Protocol` (OpenAI-compatible / Anthropic / Gemini) and normalizes to/from `ChatMessage` |
| Tools registry + guarded pipeline | `tools.rs` | Typed schemas; the guard is the reason-required rule plus reserve→execute→record ordering (there is no permission prompt or sandbox — see Known gaps) |
| Session log | `notebook.rs` | Split into a curated notebook view and an append-only raw log; this is where agent0 extends dsh with CLM semantics |
| Agent loop turn/step flow | `agent.rs` (`Runner`) | Step = one model request + its tools; turn = zero or more steps until no tool calls are owed |
| Profiles | `config.rs` (`Config`) | `active_provider` + `active_model` select the profile; provider entries carry base URL, key, protocol, headers |
| Plugins | `mcp.rs` + `skills.rs` | External extension seams (MCP servers, skills, slash templates, instruction files) rather than in-process plugins |

## Agent loop (`Runner::run_turn`)

`Runner` holds: `agent_id`, `provider` (`ProviderConfig`), `cwd`,
`notebook` (`Arc<Mutex<Notebook>>`), `board` and `registry` (shared,
mutex-guarded), `config`, an `interrupt` watch flag, `system_prompt`, and
`max_steps` (60 for main/headless/TUI turns, 30 for spawned sub-agents).

One turn:

1. Append the user input to history and record a `user_input` note cell.
2. For each step (up to `max_steps`):
   - Return `interrupted by user` if the interrupt flag is set (checked at
     each step and before each tool call, and raced against the provider
     call via `tokio::select!` — see Known gaps for the in-tool caveat).
   - **Lifecycle check:** if the registry says this agent is `PAUSED`,
     `STOPPED`, or `ARCHIVED`, abort the turn — graph/tool pause/stop
     therefore actually stop a live runner at the next step boundary.
   - **Watermark check:** usage is `max(estimate, last provider-reported
     usage)` — the estimate is chars/4 per message + tool-call payloads,
     +4/message overhead, and provider-reported `usage_tokens` from the
     previous reply wins when present. If usage exceeds
     `context_limit_tokens × watermark` (defaults: 200 000 × 0.78), compact
     (below) and replace history with the boot messages.
   - Call `provider::complete` with all tool definitions. OpenAI-compatible
     providers stream deltas to the TUI channel when one is supplied;
     Anthropic/Gemini emit their text once (see Known gaps).
   - If the reply has no tool calls, the turn ends.
   - Execute tool calls **sequentially** through `tools::dispatch`.
   - Append pending board messages for this agent to the tool-result text
     (run-then-deliver).
   - If a tool requested compaction (`request_compaction`), compact now,
     append the handoff to that tool's result, and **break the batch** —
     remaining calls in the same reply are not executed, so no orphan
     `tool_result` messages are left behind after history replacement.
   - Touch own activity, then run the stall watchdog (below).
3. On step exhaustion, return `"(stopped: max steps reached)"`.

## Tool pipeline (`tools.rs`)

`dispatch(runner, call)`:

1. Validate `reason` for execution tools (`validate_reason`): missing,
   empty, or whitespace-only is an error (`"nan"`/`"none"` pass as explicit
   trivial acknowledgements). Notebook/raw-log meta tools are exempt.
2. Reserve the next monotonic `exec_id` **before** executing.
3. Execute (or produce the validation error text).
4. Record `(exec_id, kind, tool, reason, command_summary, raw_output)` into
   the notebook: full unstripped output goes to `raw_log.jsonl`; a
   2000-char preview goes in the cell.
5. Return the output truncated to 12 000 chars to the model.

Execution tools (reason-required): `shell` (`sh -c`, 120 s default timeout,
`kill_on_drop` so a timed-out/dropped child is killed), `read_file`,
`write_file`, `edit_file` (exactly one occurrence, refuses ambiguous
matches), `grep`, `glob` (`**` crosses separators), `lsp_*`, `mcp_call`,
`mcp_list_tools`, `group_set_state`, `board_send`, `delegate`,
`escalate_to_lead`, `wake_agent`, `load_skill`, `request_compaction`.
Meta tools: `notebook_read_slice`, `notebook_search`, `notebook_grep`,
`raw_log_read`, `raw_log_search`, `notebook_delete_reason`,
`notebook_edit_note`. There is intentionally no insert tool.

## Notebook and raw log (`notebook.rs`)

Per agent, under `state/notebooks/<agent-id>/`:

- `notebook.json` — `{agent_id, cells, next_exec_id}`, written atomically
  (temp + rename). A `Cell` is `{exec_id, kind, tool, reason?,
  command_summary, output_preview, footnotes[], created_unix}` with
  `kind ∈ {tool, note, system, compaction}` (in practice `tool`/`note`).
- `raw_log.jsonl` — one `{"exec_id", "raw_unstripped_output"}` JSON object
  per line, opened in append mode only.

Invariants:

- **Monotonic, pre-reserved ids.** `reserve()` hands out ids before
  execution; `record()` keeps cells sorted by `exec_id`.
- **No mid-notebook insert.** No API or tool inserts, moves, or renumbers
  cells, so positional slices (`read_slice(start, end)`) are stable.
- **Raw log immutability.** Nothing rewrites, truncates, or reorders raw
  entries. (Note cells — turn inputs, wake notes, compaction notes — do
  append *new* raw entries via the same `record` path; existing entries are
  never touched.)
- **`delete_reason`** takes only `cell.reason` (`Option::take`); the command
  summary and output are untouched.
- **`edit_note`** pushes onto `cell.footnotes`; the original command, output
  preview, and failure text are preserved verbatim.
- **Hidden by default.** The system prompt tells the model the notebook is
  fetched on demand via the meta tools. The one automatic injection is
  compaction's boot context (below).
- **Derived compacted view.** `compacted_view()` renders cells for boot/
  compaction prompts, replacing duplicate scan outputs — same tool *and*
  command summary as an earlier cell, for `grep`/`glob`/`shell`/`read_file`
  — with a one-line elision note that keeps the command and points at
  `raw_log_read`. This is a view only; notebook and raw log are unchanged.

Retrieval: `read_slice`, `search_notebook` (substring over tool/command/
preview/reason/footnotes), `grep_notebook` (regex), `read_raw_log(exec_id,
char_slice?)`, `search_raw_log` (snippet hits).

## Compaction (`compaction.rs`, `Runner::compact`)

Triggers: soft watermark (checked each step), `request_compaction` tool,
`/compact`|`/compress` or `Alt+C` in the TUI, `/compact` headless (prints
the handoff and exits without running a turn).

Boot sequence:

1. **Snapshot** — `git_snapshot(cwd)` runs `git rev-parse`, `branch`,
   `rev-parse --short HEAD`, `status --porcelain`, `diff --stat`, plus an
   env line (os/arch/`rustc --version`/`cargo --version`) (or a
   "not a git work tree" note outside a repo).
2. **Prompt + fallback** — under the notebook lock, build the compaction
   prompt (history + git snapshot + compacted notebook view) and compute the
   deterministic handoff from the same state.
3. **Out-of-band agent** — call the provider with a compaction-agent system
   prompt and **no tools**, raced against the interrupt flag (interrupt →
   deterministic fallback). On a non-empty reply, `apply_llm_sections`
   parses the sectioned text (objective evolution, current state, exact
   last job, key files, next steps) into the handoff **per field**: each
   section present in the reply replaces the fallback field, missing/empty
   sections keep the deterministic value. On error/empty/interrupt, the
   deterministic handoff is used as-is.
4. **Boot messages** — `boot_messages()` returns `[system, user, assistant]`:
   the user message carries the rendered handoff, the compacted notebook,
   and the git snapshot, and instructs the agent to re-verify files and
   resume the exact last job; the assistant ack is the last message.
5. **Record** — append a `compaction` note cell (rendered handoff as output)
   to the notebook. Existing raw entries are never modified.
6. **Replace history** — the caller (`run_turn` watermark path, tool-result
   path, or TUI `/compact`) replaces the live history with the boot
   messages. In `run_turn` the trailing assistant ack is popped and
   re-pushed after the replacement so the exchange stays well-formed.

`deterministic_handoff` derives: objective evolution (numbered user turns),
current state (last cell's tool/command/output tail), exact last job
(`resume from exec <id>: <tool> — <command>`), key files (paths from
`read_file`/`write_file`/`edit_file` cells, deduplicated), and next steps
(re-verify via git, continue last job, notebook cell count).

## Hierarchy, job groups, Monitor (`agent.rs`)

`Registry` persists agents (`HashMap<String, AgentState>`) and groups
(`HashMap<String, JobGroup>`) to `state/registry.json` (atomic temp+rename).

- **Levels.** `create_main_agent` makes a Level-0 agent. `create_job_group`
  creates children at `parent.level + 1`; delegation can recurse to any
  depth (`delegate` from a sub-agent creates the next level).
- **Job-group states.** `RUNNING → COMPLETED` automatically when every peer
  completes; the `group_set_state` tool sets any of
  `RUNNING | STOPPED | COMPLETED | ARCHIVED` explicitly. Agent states are
  richer: `RUNNING`, `PAUSED`, `STOPPED`, `COMPLETED`, `ARCHIVED`, plus
  `SLEEPING (monitor)`.
- **Monitor.** Groups with ≥2 peers get one Monitor agent at the group's
  level, status `SLEEPING (monitor)`, tasked (as a recorded instruction) to
  align boundaries then sleep. The Monitor has a **real runner**:
  `delegate` spawns a short alignment run via `wake_monitor_runner`
  *before* the peers are spawned (it can contact peers over the board to
  confirm boundaries/disjoint paths), and `spawn_subagent` parks a finished
  Monitor back to `SLEEPING (monitor)` instead of `COMPLETED`. A
  deterministic alignment note is also written into its notebook. Later
  wakes go through the same `wake_monitor_runner` (no-op if already
  `RUNNING` — the double-spawn guard):
  - a peer calls `escalate_to_lead` (escalation queued on the board, then
    the Monitor runner is spawned; a plain non-Monitor parent lead only
    receives the board message), or
  - the stall watchdog fires (below), or
  - all peers complete (group → `COMPLETED`, completion note queued, then
    the Monitor runner is spawned to wrap up and sleep again).
- **Spawning.** `delegate` calls `create_job_group`, then `spawn_subagent`
  per peer: a background tokio task with its own notebook, provider, cwd
  (worktree or shared), and `max_steps = 30`. Success completes the agent
  (and possibly the group); failure marks it `STOPPED`.
- **Pause/stop/archive/wake.** `pause_agent` sets `PAUSED` +
  `paused_mid_run`; `stop_agent`/`archive_agent`/`complete_agent` set their
  states (notebooks stay on disk). Pause/stop/archive are not just labels:
  a live `Runner` re-reads its registry status at each step boundary and
  aborts (`agent … is PAUSED/STOPPED/ARCHIVED`). The `wake_agent` *tool*
  sets `RUNNING`, stores `wake_note`, appends it as a `wake` note cell
  (wording by case: paused mid-run → *resume exactly where you stopped*;
  parent `COMPLETED`/`STOPPED`/`ARCHIVED` → *you are being woken after your
  parent run completed, re-verify every file*; otherwise generic
  re-verify), and **respawns a runner** via `spawn_subagent` with the
  stored task + wake note (the registry wake errors if the agent is
  already `RUNNING`, which is the double-spawn guard). The TUI graph Wake
  does the same respawn.
- **Stall watchdog.** After each tool execution, `run_turn` touches the
  current agent and checks `stalled_agents(stall_watchdog_secs)` (default
  600 s, `config.json`): `RUNNING` agents idle past the threshold get a
  watchdog note queued to their group's sleeping Monitor on the board, and
  `wake_monitor_runner` spawns the Monitor's runner (only a
  `SleepingMonitor` transition fires, so it does not re-wake repeatedly).
  Lock order in this path is **registry → board**, always (see Invariants).

### Worktree isolation and disjoint paths

With `worktree_isolated` and more than one peer, each peer gets
`state/worktrees/<agent-id>` via `git worktree add <dest> HEAD` and runs
there; a worktree failure silently falls back to the shared cwd. Without
worktrees, peers share the cwd and `disjoint_paths` are **enforced** for
file writes: in a non-worktree group with disjoint paths,
`check_disjoint_write` confines `write_file`/`edit_file` by peer index
(`peers[i]` may only write under `disjoint_paths[i]`; a peer with no slice
assigned is denied writes). `shell` is still unsandboxed and is not
confined (see Known gaps). There is no worktree merge-back step (see Known
gaps). The git snapshot in compaction/doctor output is how a resumed agent
re-verifies shared-cwd state.

## Message board (`agent.rs`, `MessageBoard`)

Persisted to `state/board.json`. `BoardMessage` records `from`, effective
`to`, `group`, `body`, `delivered`, and `routed_via?`.

Scoping rules (`can_message`):

| Route | Allowed directly? |
| --- | --- |
| Parent ↔ child | Yes |
| Peers in the same job group (including → that group's Monitor) | Yes |
| Anyone else (cross-group, unrelated trees) | No — routed (below) |

Routing (`send`): if direct routing is not allowed, the message is queued
to the sender's group Monitor, or failing that the sender's parent, with
`routed_via` set to the intermediary; if neither exists, the send errors.
The return text names the effective recipient and the original target.

Delivery is **run-then-deliver**: `send` only queues. `deliver_pending`
marks messages delivered and renders them as
`[board from X to Y] (via Z)? body`; `Runner` calls it after each tool
execution and appends the result to that tool's result text. A message for
an idle/finished agent therefore waits until that agent's next tool result.
`board_send` accepts `lead`/`monitor`/`parent` aliases; `escalate_to_lead`
resolves the Monitor (or parent), queues an `ESCALATION:` message, and —
when the lead is a Monitor — spawns its runner via `wake_monitor_runner`
(a plain parent lead is only notified via the board).

## Providers and config (`config.rs`, `provider.rs`)

`Config` (`$AGENT0_CONFIG` or `$AGENT0_HOME/config.json`) holds `providers[]`,
`active_provider`, `active_model`, `watermark` (0.78), `context_limit_tokens`
(200 000), `stall_watchdog_secs` (600), and `mcp_servers[]`. Saves are atomic
(temp + rename) at mode `0600` inside a `0700` directory.

Precedence: an explicitly configured provider entry wins; `env_seeded()`
adds presets whose `<PRESET>_API_KEY` is set in the environment *only if the
provider id is not already configured*, and picks the first configured
provider as active if none is. `active()` overlays `active_model` and, if the
stored key is empty, falls back to the preset env var.

Presets (`presets()`): `openrouter`, `anthropic`, `openai`, `google`
(alias `gemini` — `providers add gemini` resolves to the google preset),
`deepseek`, `groq`, `xai`, `mistral`, `together`, `ollama`, `vllm`,
`lmstudio` — see the README provider table for URLs/default models.

Wire protocols (`Protocol`):

- **OpenAI-compatible** — `POST {base}/chat/completions`; SSE streaming when
  a channel is provided (text and streamed tool-call fragments reassembled
  by index); bearer key when non-empty; extra `headers` from config.
- **Anthropic** — `POST {base}/messages`, `max_tokens` 16384,
  `anthropic-version: 2023-06-01`, system text hoisted out of the message
  list, `tool_result`/`tool_use` blocks; text emitted once at completion.
- **Gemini** — `POST {base}/models/{model}:generateContent`, contents/parts
  conversion with `functionCall`/`functionResponse`, `x-goog-api-key`;
  text emitted once at completion.

Model auto-discovery (`discover_models` + `parse_models_body`): GET
`{base}/models` (OpenAI-compat), `{base}/models?limit=200` (Anthropic,
version header), `{base}/models?pageSize=200` (Gemini, `x-goog-api-key`);
bare ids are extracted from `data[].id` or `models[].id`/`name` (stripping a
`models/` prefix). Used by `providers models` and the TUI modal.

Token accounting: `estimate_tokens` = chars/4 (ceil, min 1) is the fallback,
but provider-reported usage wins when available — each reply's
`usage_tokens` is kept as `last_provider_usage` and the watermark compares
`max(estimate over history, last_provider_usage)`, so the check does not
fire purely on the heuristic for providers that report usage.

## MCP (`mcp.rs`)

Transports (`McpClient::{Stdio, Http}`):

- **stdio** — spawn command+args+env; JSON-RPC 2.0 line-delimited; request
  reads until the matching `id` (notifications skipped); stderr is drained
  in a background task so a chatty server cannot deadlock on a full pipe.
- **http** — JSON-RPC POST with incrementing request ids per client;
  `Mcp-Session-Id` captured and echoed; bearer token when OAuth produced
  one.
- **sse** — same HTTP client with transport flag `sse`; responses are parsed
  by scanning `data:` lines, preferring the object carrying a
  `result`/`error` (`parse_sse_json`), so SSE-framed replies work over a
  plain POST exchange. There is no separate long-lived GET event stream
  (see Known gaps).
- **OAuth** — for `http`/`sse` configs with `oauth` set: `oauth_loopback`
  binds an ephemeral localhost port, prints/opens (`$BROWSER`, else prints)
  `{server}/oauth/authorize?...&redirect_uri=http://127.0.0.1:<port>/callback`,
  waits up to 300 s for `?code=`, then exchanges at `{server}/oauth/token`.
  The token lives only in the in-memory client for the process lifetime.

Lifecycle: `main` connects all discovered+configured servers at startup for
both TUI and headless runs (`connect_mcp` → `mcp::connect_all`, failures
logged to stderr and skipped) and installs them in the process-wide pool
(`tools::MCP_POOL`, a `OnceLock` — set once per process). The model reaches
servers through two tools: `mcp_list_tools` (surfaces the client's
`tools/list` for one server — the discovery step) and then `mcp_call`
(`server`, `tool`, `arguments`) for the actual call.

Discovery (`discover_mcp_configs`): walks cwd ancestors, then
`~/.config/opencode`, `~/.claude`, and `$AGENT0_HOME`, reading `.mcp.json`
(Claude `mcpServers`), `opencode.json`/`opencode.jsonc` (OpenCode `mcp`,
types `local`/`remote`/`sse`, `enabled: false` skipped), and
`.claude/mcp.json`; first occurrence of a server name wins. OpenCode files
are stripped of JSONC comments/trailing commas (`strip_jsonc_comments`)
before parsing. Servers also listed in `config.json` `mcp_servers` are
merged in (discovered names win). Servers with `enabled: false` are skipped
in `connect_all`.

## LSP (`lsp.rs`)

`detect_server(path)` maps extension → first installed candidate on `PATH`
(rust-analyzer; pyright-langserver/pyright (both `--stdio`)/pylsp;
typescript-language-server with `--stdio`; gopls; clangd; jdtls;
solargraph; lua-language-server; bash-language-server;
vscode-json-language-server; taplo). Each `run_*` call spawns a fresh
server: `initialize` → `initialized` → `didOpen` (proper per-extension
`languageId`, percent-encoded `file://` URI, full file text) → request
(`textDocument/diagnostic` pull with 1.5 s `publishDiagnostics` push
collection as fallback, `definition`, or `references`) → `shutdown` →
kill. Line/character conventions: tool inputs are 1-indexed line /
0-indexed character; the client converts line to 0-indexed for the wire.
`doctor` probes rust/python/typescript/go.

## Skills, instructions, slash templates (`skills.rs`)

- **Instructions** (`collect_instructions`): for each ancestor of cwd
  (nearest first), then `~/.config/opencode`, `~/.claude`, `~`: `AGENTS.md`,
  `SYSTEM.md`, `CLAUDE.md`, plus `.agent0/INSTRUCTIONS.md` per directory.
  All found files are concatenated (path-labelled) into the system prompt —
  nearest is listed first, none shadow another. This is why this repo's own
  `AGENTS.md` affects an agent0 session run inside the repo.
- **Skills**: search dirs are, per ancestor, `.agents/skills`,
  `.claude/skills`, `.opencode/skills`, `.agent0/skills`, plus the matching
  home dirs (`~/.config/opencode/skills`, `~/.config/agent0/skills`, …).
  `discover_skills` reads `SKILL.md` frontmatter (`name:`/`description:`,
  falling back to the directory name and first body line); first skill with a
  name wins. Progressive loading: only `- name — description` lines enter the
  system prompt (`skills_catalogue`); `load_skill` calls `load_skill_body`
  to read the full file on demand.
- **Slash templates**: `.agents/commands`, `.claude/commands`,
  `.opencode/command`, `.agent0/commands` per ancestor and
  `~/.config/opencode/commands`. `/name rest` expands to the template plus
  `rest` as the turn prompt (TUI and headless), after built-in slash
  commands are matched.

`build_system_prompt` (in `agent.rs`) assembles: harness rules (reason rule,
hidden notebook, compaction, board scoping, progressive skills) +
instructions block + skills catalogue + cwd/home line.

## TUI (`tui.rs`)

ratatui + crossterm with mouse capture and bracketed paste. `App` runs a
single event loop (100 ms poll) over views `Chat | Graph | Help`, with an
optional overlay provider modal.

- **Chats** — each `ChatSession` (persisted in `state/chats.json`: messages,
  history, agent id, provider/model, pin/unread/running flags) maps to one
  Level-0 agent with its own notebook. Turns run in spawned tokio tasks;
  results stream back over an unbounded channel as `AppEvent::{Delta,
  TurnDone, TurnError, CompactDone, Discovered, Msg}`. Sidebar/tabs support
  mouse switching, `+New Chat`, collapse; pinning and unread dots are
  per-chat (the unread dot is also set when a background chat finishes
  with `TurnError`/`CompactDone` while not active).
- **Provider modal** — stages `Presets → Fields (key/base URL/model) →
  Working (discovery) → Models`. Mouse covers the preset rows and the
  buttons (Discover/Save/Cancel) only; the fields and the discovered-model
  list are keyboard-driven (`Tab` between fields, `↑↓`+`Enter` to pick a
  model) — see Known gaps. Paste
  (bracketed) goes into the focused field (chat input otherwise). On
  discovery failure, `Enter` in Fields saves with the typed/default model.
  The modal cannot be dismissed until a usable provider exists; it
  auto-opens at startup when none is configured and when a turn is started
  without one.
- **Agent graph** — pure layout (`graph_positions`, served from a registry
  cache invalidated on graph actions): agents by level row, spread by
  index within the level. Mouse drag pans, wheel scrolls, click selects;
  keyboard HJKL/arrows pan, `Tab` cycles, `N` creates a new agent (new
  chat, selected in the graph). The inspector shows a read-only notebook
  tail plus status/task and Pause/Stop/Wake/Archive buttons (`P/S/W/A`);
  Pause/Stop set the registry state the runner checks at its next step
  boundary, and graph **Wake** respawns the preserved agent's task via
  `spawn_subagent` (as does the `wake_agent` tool; both are guarded by the
  registry wake rejecting an already-`RUNNING` agent).
- **Slash commands** — `/provider(s)`, `/compact|/compress`, `/new`,
  `/graph`, `/help`, `/pin`, `/clear`, `/model <name>`, `/quit|/exit`, then
  discovered templates; unknown slash text falls through as a normal message.

Keybinds (chat view): `Enter` send, `Ctrl-N/B/P/W`, `Alt+1..9`, `Alt+C`
compact, `G` (empty input) / `Ctrl-G` graph, `F1`/`?` help, `Ctrl-C`
hard-interrupt running chat else quit.

## State layout

Root: `$AGENT0_HOME` (default `~/.agent0`); config path overridable with
`AGENT0_CONFIG`.

| Path | Owner | Contents / notes |
| --- | --- | --- |
| `config.json` | `config.rs` | Providers (incl. keys), active provider/model, tunables, `mcp_servers`; atomic write, `0600`, parent dir `0700` |
| `state/registry.json` | `agent.rs` | Agents + job groups (`Registry`) |
| `state/board.json` | `agent.rs` | `MessageBoard` queue incl. `routed_via` |
| `state/chats.json` | `tui.rs` | Persisted TUI chats (atomic temp+rename) |
| `state/notebooks/<agent-id>/notebook.json` | `notebook.rs` | Canonical cells + `next_exec_id` (atomic write) |
| `state/notebooks/<agent-id>/raw_log.jsonl` | `notebook.rs` | Append-only unstripped outputs, one JSON object per line |
| `state/worktrees/<agent-id>/` | `agent.rs` | Peer git worktrees (`git worktree add … HEAD`) |

Treat the whole tree as sensitive: it contains API keys and full tool
outputs. `shell` runs unsandboxed with the user's privileges — the reason
rule and notebook are audit/accountability mechanisms, not a sandbox.

## Invariants summary

1. Notebook cells are append-only in monotonic `exec_id` order; the id is
   reserved before execution; there is no insert operation.
2. The raw log is append-only and never rewritten by any module, including
   compaction (compaction only *appends* its own note cell).
3. `delete_reason` erases only the reason; `edit_note` only appends
   footnotes. Commands, outputs, and failures are never overwritten.
4. Every execution tool call carries a non-empty `reason` (or `nan`/`none`);
   meta tools are exempt. Failed calls are still recorded.
5. Tool execution is sequential and recorded in dispatch order.
6. Board sends are scoped (parent/child, same-group) or routed via
   Monitor/parent; delivery is run-then-deliver with the next tool result.
7. Compaction is tool-less, preserves commands+reasons in its view, falls
   back deterministically, and boots from System + Handoff + Compacted
   Notebook + Git snapshot.
8. `config.json` is written atomically at `0600` (directory `0700`).
9. Wake notes distinguish paused-mid-run from woken-after-parent-completed
   and are persisted both in the registry and as notebook note cells.
10. **Lock order is always registry → board.** Code holding the registry
    lock may take the board lock next; never the reverse (the watchdog and
    `board_send` paths follow this — reversing it deadlocks).
11. Monitors run only via `wake_monitor_runner` (delegate alignment,
    escalate/watchdog/completion), which no-ops when the Monitor is already
    `RUNNING`; a finished Monitor run parks back to `SLEEPING (monitor)`.
    Pause/stop/archive take effect at runner step boundaries, and
    non-worktree disjoint-path groups confine `write_file`/`edit_file` to
    each peer's slice.

## Known gaps

Softer spots relative to the design story above — documented here so the
README claims stay honest:

- **Profiles/plugins are seams, not namespaces.** There are no named
  profiles beyond active provider/model, and no in-process plugin loader;
  extension is via MCP servers, skills, slash templates, and instruction
  files.
- **No permission guard/sandbox beyond the `reason` rule.** `shell` is
  unsandboxed `sh -c` running with the user's privileges: no allowlist,
  confirmation prompt, or path confinement. The one confinement that does
  exist is narrow — in a non-worktree group with `disjoint_paths`,
  `write_file`/`edit_file` are confined to the peer's slice, but `shell`
  can still write anywhere. The "guarded pipeline" is validation +
  ordering + audit, not sandboxing.
- **Worktree merge-back is not implemented.** Peers run in per-agent
  `git worktree`s (with silent fallback to the shared cwd on failure), but
  nothing merges, cherry-picks, or cleans those worktrees back afterwards;
  integrating a peer's worktree changes is a manual/user step.
- **MCP SSE/OAuth limits.** SSE is the HTTP transport with SSE-body parsing
  over a POST exchange — there is no persistent GET event stream. OAuth has
  no PKCE and no token persistence/refresh: the token lives only in the
  in-memory client for the process lifetime, and the exchange assumes a
  `/oauth/token` endpoint derived from the server URL. `MCP_POOL` is a
  process-global set once at startup (servers are connected at startup).
- **Streaming is OpenAI-compatible only.** Anthropic/Gemini emit their text
  once at completion (a single send to the TUI channel); there is no token
  streaming for those protocols.
- **Provider-modal mouse covers presets + buttons only.** Clicking works
  on preset rows and the Discover/Save/Cancel buttons; the key/base-URL/
  model fields and the discovered-model list are keyboard-driven.
- **Interrupt acts at step/tool boundaries.** The interrupt flag is checked
  before each step and each tool call and raced against the provider and
  compaction calls, but a tool already executing is not cancelled
  mid-flight: it runs to completion or its own timeout. (`shell` sets
  `kill_on_drop(true)`, so its child is killed when the execution future is
  dropped on timeout — an interrupt by itself does not drop it.)
