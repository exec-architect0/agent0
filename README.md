# agent0

A Rust AI coding-agent harness. `agent0` ports the core architecture of the
DeepSeek Harness (`dsh`, <https://github.com/deepseek-ai/deepseek-harness>)
cleanly into Rust, and layers on a CLM canonical notebook with an immutable
raw log, out-of-band context compaction, a recursive multi-agent hierarchy
with a scoped message board, MCP/LSP/skills integration, and a ratatui TUI.

This is an original Rust implementation written against `dsh`'s architecture.
**No `dsh` source code was copied.** `agent0` itself is licensed GPL-3.0
(see [Licensing](#licensing)); the architectural reference, `dsh`, is MIT.

## Quick start

```sh
# Build
cargo build --release
./target/release/agent0 --help

# Option A: seed a provider from the environment, then run headless
export DEEPSEEK_API_KEY=sk-...          # any *_API_KEY below works
./target/release/agent0 run "explain this repo and list the risky parts"

# Option B: interactive TUI (provider modal opens on first run if unset)
./target/release/agent0 tui

# Option C: configure a provider from the CLI
./target/release/agent0 providers add deepseek --model deepseek-chat
./target/release/agent0 providers models deepseek   # auto-discover models
./target/release/agent0 providers use deepseek deepseek-chat
```

No config-file editing is ever required: the TUI provider modal (pick preset →
paste key → auto-discover models → pick one) and `providers add` both write
`~/.agent0/config.json` for you (mode `0600`).

## Features

- **Agent loop with turns and steps** — a *step* is one model request plus its
  tool calls; a *turn* runs steps until the model owes nothing more. Tool
  execution is sequential, so the audit trail is always in call order.
- **Reason-required guarded tool pipeline** — every execution tool requires a
  non-empty `reason` (or `"nan"`/`"none"` for trivial actions like `ls`).
  The dispatcher reserves a monotonic `exec_id` *before* execution, then logs
  command + reason + output, even when a call fails validation.
- **CLM canonical notebook + immutable raw log** — every tool call lands in a
  per-agent notebook (truncated preview) and an append-only, unstripped raw
  log on disk. The notebook is hidden from model context at startup and
  fetched on demand (`notebook_read_slice`, `notebook_search`,
  `notebook_grep`, `raw_log_read`, `raw_log_search`). There is deliberately
  **no insert operation** — indices never shift. `notebook_delete_reason`
  erases only a reason string (never the command); `notebook_edit_note`
  appends a footnote without overwriting commands, outputs, or failures.
- **Compaction** — manual via `/compact` (alias `/compress`), `Alt+C`, or the
  `request_compaction` tool; automatic at a soft watermark (default **78%** of
  the assumed context limit). An out-of-band compaction agent (no tools) reads
  the notebook + reasons and writes a Culminated-Objective Handoff Summary;
  a fresh agent then boots from System + Compacted Notebook + Handoff +
  deterministic Git/Env snapshot. The raw log is never rewritten.
- **Recursive multi-agent hierarchy** — Level 0 is the main agent; `delegate`
  creates job groups at Level *N+1* with peers, and a sleeping **Monitor**
  (lead) for groups of 2+ peers. Job-group states: `RUNNING`, `STOPPED`,
  `COMPLETED`, `ARCHIVED` (settable via the `group_set_state` tool).
  Concurrent writers can run in isolated `git worktree`s, or coordinate by
  disjoint paths — in non-worktree groups those path slices are enforced
  for `write_file`/`edit_file`.
- **Scoped message board** — agents may message their parent/child or
  same-group peers directly; anything else is routed via the sender's
  Monitor/parent. Delivery is *run-then-deliver*: queued messages ride along
  with the recipient's next tool result instead of interrupting a step.
- **Preserved sub-agents** — pause/stop/archive preserve notebooks on disk.
  Waking an agent injects a lifecycle note: *paused mid-run* (resume in
  place) vs *woken after parent completed* (re-verify every file first).
  A stall watchdog (default 600 s idle) wakes the group's Monitor.
- **Providers** — 12 presets (table below; `gemini` is an alias for the
  `google` preset, so `providers add gemini` works), three wire protocols
  (OpenAI-compatible with SSE streaming, Anthropic Messages, Google Gemini),
  environment seeding, and model auto-discovery per provider.
- **MCP client** — stdio, HTTP, and SSE transports with an OAuth loopback
  flow for remote servers. Discover a server's tools with `mcp_list_tools`,
  then call them with `mcp_call`. Configs are discovered from
  `opencode.json`, `.mcp.json`, `~/.config/opencode`, `~/.claude`, and
  agent0's own config.
- **Native LSP** — auto-detects a language server by file extension
  (rust-analyzer, pyright, typescript-language-server, gopls, clangd, …) and
  exposes diagnostics, go-to-definition, and references as tools.
- **Skills & instructions** — `SKILL.md` skills load progressively (catalogue
  in the system prompt, body on demand via `load_skill`); `AGENTS.md`,
  `SYSTEM.md`, and `CLAUDE.md` are collected from the working directory
  upward plus global locations. Slash-command templates are also discovered.
- **TUI** — multi-chat sidebar/tabs with pinning and unread dots (also set
  when a background chat errors or finishes compacting), a provider setup
  modal (mouse on presets/buttons, keyboard for fields/model list), and a
  full-screen agent graph (`G`, `N` for a new agent) with
  pause/stop/wake/archive actions.

Builtin tools (25): `shell`, `read_file`, `write_file`, `edit_file`, `grep`,
`glob`, `lsp_diagnostics`, `lsp_definition`, `lsp_references`, `mcp_call`,
`mcp_list_tools`, `group_set_state`, `board_send`, `delegate`,
`escalate_to_lead`, `wake_agent`, `load_skill`, `request_compaction`, plus
the notebook/raw-log meta tools
`notebook_read_slice`, `notebook_search`, `notebook_grep`, `raw_log_read`,
`raw_log_search`, `notebook_delete_reason`, `notebook_edit_note`.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full design,
invariants, and a list of known limitations.

## Architecture mapping

`agent0` is a Rust port of the `dsh` seam architecture (everything-is-a-plugin
seams, minus dynamic plugin loading): each `dsh` seam maps to one Rust module.

| dsh seam concept | Rust module | Role in agent0 |
| --- | --- | --- |
| LLM adapter (`ctx.llm`) | `src/provider.rs` + `src/config.rs` | Unified `ChatMessage`/`ToolCall` vocabulary over OpenAI-compatible, Anthropic, and Gemini wire formats; presets and model discovery live in `config.rs` |
| Tools registry + guarded pipeline | `src/tools.rs` | Typed tool schemas, `reason`-required guard, sequential dispatcher that reserves `exec_id`s and logs to the notebook/raw log; MCP call pool |
| Session log | `src/notebook.rs` | Per-agent canonical notebook (`notebook.json`) plus append-only immutable raw log (`raw_log.jsonl`); hidden by default, fetched on demand |
| Agent loop (turn/step) | `src/agent.rs` (`Runner`) | Step = one model request + its tools; turn = steps until nothing is owed. Also owns the registry, hierarchy, and message board |
| Profiles | `src/config.rs` (`Config`) | The active provider + model (`active_provider`/`active_model` over a `providers[]` list) is the profile seam: swapping it swaps product behaviour |
| Plugins | `src/mcp.rs`, `src/skills.rs` | External seams instead of in-process plugins: MCP servers (stdio/http/sse) and `SKILL.md` skills / slash templates |

Supporting modules with no direct `dsh` counterpart in this port:
`src/compaction.rs` (CLM compression + boot sequence), `src/lsp.rs` (native
LSP), `src/tui.rs` (ratatui front end), and `src/main.rs` (CLI dispatch).

```text
user ──► TUI / headless ──► Runner (turn/step loop) ──► provider.rs ──► LLM API
                              │  ▲
                              │  └─ board delivery rides next tool result
                              ▼
                         tools.rs dispatcher ──► shell/files/LSP/MCP/sub-agents
                              │  (reserve exec_id → execute → record)
                              ▼
                    notebook.rs  notebook.json + raw_log.jsonl (append-only)
                              ▲
              compaction.rs ──┘  out-of-band handoff at watermark / /compact
```

## CLM notebook and immutable raw log

Each agent owns one canonical notebook. Invariants:

- Cells are append-only, ordered by a monotonic `exec_id` reserved *before*
  each execution, so ordering survives failures.
- No insert: nothing ever renumbers or removes a cell, so slices stay stable.
- The raw log (`raw_log.jsonl`, one `{"exec_id", "raw_unstripped_output"}`
  JSON object per line) is append-only on disk and read-only to agents and to
  the compactor. Full, unstripped output is always recoverable by `exec_id`.
- `delete_reason` erases only the reason string of a noisy cell; the command
  is preserved. `edit_note` appends a footnote; history and failures are
  never overwritten.
- The notebook is hidden from context at startup. Agents fetch exact earlier
  output on demand with `notebook_read_slice` / `notebook_search` /
  `notebook_grep` / `raw_log_read` / `raw_log_search`.

## Compaction

Compaction replaces the live history with a fresh boot context when context
fills up, without losing the audit trail:

1. **Trigger** — soft watermark (default 78% of `context_limit_tokens`;
   provider-reported usage when the provider reports it, else a chars/4
   estimate; checked before each step), the `request_compaction` tool,
   `/compact` / `/compress`, or `Alt+C`.
2. **Snapshot** — a deterministic Git/Env snapshot is taken (cwd, branch,
   HEAD, `git status --porcelain`, `git diff --stat`).
3. **Out-of-band agent** — a tool-less model call over the history and the
   compacted notebook view (commands and reasons preserved; duplicate bulky
   scan outputs elided in the *view* only) writes a Culminated-Objective
   Handoff Summary: how the goal evolved, current state, the exact last job
   in progress, key files, next steps. If the provider is unreachable or
   returns nothing, a deterministic handoff is built from the notebook
   instead.
4. **Boot** — the fresh agent starts from System Instructions + Handoff
   Summary + Compacted Notebook + Git/Env snapshot, re-verifies modified
   files, and resumes the exact last job. The raw log is untouched.

## Multi-agent hierarchy and message board

- **Levels** — the main agent is Level 0. `delegate` creates a job group one
  level below its creator; sub-agents can delegate further (Level *N*).
- **Job groups** — a group is `RUNNING`, `STOPPED`, `COMPLETED`, or
  `ARCHIVED`. A group with 2+ peers always gets a Monitor; when all peers
  complete, the group becomes `COMPLETED` and the Monitor is notified.
- **Monitor agent** — the group's lead, with a real runner. On `delegate`
  it first runs a short alignment pass (confirming tasks/boundaries with
  peers over the board, recorded in its notebook) *before* the peers spawn,
  then sleeps again. It is woken the same way — a real runner, not just a
  status flip — by `escalate_to_lead`, the stall watchdog, or group
  completion, and sleeps again when its run finishes.
- **Isolation** — with `worktree_isolated` (default for multi-peer groups),
  each peer runs in its own `git worktree` under
  `~/.agent0/state/worktrees/<agent-id>/`. Otherwise peers share the cwd and
  coordinate by disjoint paths: the path sets are recorded on the group and
  enforced for `write_file`/`edit_file` (each peer confined to its slice;
  branch/HEAD state is re-verified from the git snapshot after compaction).
- **Message board scoping** — allowed direct routes: parent ↔ child, and
  peers (including the Monitor) within the same job group. A send to anyone
  else is queued to the sender's Monitor (or parent) with `routed_via` set,
  instead of being delivered directly. Delivery is run-then-deliver: messages
  arrive appended to the recipient's next tool result.
- **Preserved sub-agents** — `pause` keeps mid-run state, `stop`/`archive`
  keep the notebook on disk; pause/stop/archive take effect at the runner's
  next step boundary. `wake_agent` resumes the agent (respawning its runner)
  and injects a lifecycle note into its notebook distinguishing *paused
  mid-run* from *woken after parent completed* (in which case it must
  re-verify files). Group lifecycle can be set explicitly with
  `group_set_state`.

## Providers

Protocol (OpenAI-compatible / Anthropic / Gemini) is per-preset; any
OpenAI-compatible endpoint can also be added with `--base-url`.

| Preset id | Provider | Protocol | Key env var | Default model |
| --- | --- | --- | --- | --- |
| `openrouter` | OpenRouter | OpenAI-compat | `OPENROUTER_API_KEY` | `openai/gpt-4o-mini` |
| `anthropic` | Anthropic (Claude) | Anthropic | `ANTHROPIC_API_KEY` | `claude-sonnet-4-5` |
| `openai` | OpenAI | OpenAI-compat | `OPENAI_API_KEY` | `gpt-4o-mini` |
| `google` (alias `gemini`) | Google Gemini | Gemini | `GEMINI_API_KEY` | `gemini-2.0-flash` |
| `deepseek` | DeepSeek | OpenAI-compat | `DEEPSEEK_API_KEY` | `deepseek-chat` |
| `groq` | Groq | OpenAI-compat | `GROQ_API_KEY` | `llama-3.3-70b-versatile` |
| `xai` | xAI (Grok) | OpenAI-compat | `XAI_API_KEY` | `grok-4` |
| `mistral` | Mistral | OpenAI-compat | `MISTRAL_API_KEY` | `mistral-large-latest` |
| `together` | Together AI | OpenAI-compat | `TOGETHER_API_KEY` | `meta-llama/Llama-3.3-70B-Instruct-Turbo` |
| `ollama` | Ollama (local) | OpenAI-compat | `OLLAMA_API_KEY` | `llama3.1` |
| `vllm` | vLLM (local) | OpenAI-compat | `VLLM_API_KEY` | `meta-llama/Llama-3.1-8B-Instruct` |
| `lmstudio` | LM Studio (local) | OpenAI-compat | `LMSTUDIO_API_KEY` | `local-model` |

Notes:

- Streaming: OpenAI-compatible providers stream tokens (SSE); Anthropic and
  Gemini replies are emitted to the TUI once complete.
- Model auto-discovery (`providers models <id>`, or Enter in the TUI modal)
  queries each protocol's model-list endpoint; if discovery fails, the TUI
  falls back to the preset default model.
- Env seeding never overwrites an existing configured provider; a missing key
  in the config file falls back to the preset's env var at use time.

## MCP

Servers are connected at startup (TUI and headless). Discovery flow: call
`mcp_list_tools` with a `server` name to list that server's tools/schemas,
then call one through the generic `mcp_call` tool (`server`, `tool`,
`arguments`). Transports:

| Transport | Behaviour |
| --- | --- |
| `stdio` | Spawns the command; JSON-RPC 2.0, one message per line |
| `http` | JSON-RPC POST to the server URL, honoring `Mcp-Session-Id` |
| `sse` | HTTP transport that also parses SSE `data:` framed responses |
| OAuth | For `http`/`sse` servers flagged `oauth`: loopback flow on an ephemeral localhost port, code exchange at the server's `/oauth/token` endpoint |

Discovery searches, in order, `.mcp.json` (Claude `mcpServers` format),
`opencode.json` / `opencode.jsonc` (OpenCode `mcp` format, JSONC comments
tolerated), `.claude/mcp.json`, `~/.config/opencode`, `~/.claude`, and
agent0's own `mcp_servers` config. Run `agent0 mcp list` to see what was
found, and `agent0 doctor` for a full health report.

## LSP

`lsp_diagnostics`, `lsp_definition`, and `lsp_references` spawn the first
installed server for the file's extension (JSON-RPC `initialize` → `didOpen` →
request → shutdown, per call):

| Extensions | Server candidates |
| --- | --- |
| `.rs` | `rust-analyzer` |
| `.py`, `.pyi` | `pyright-langserver`, `pyright`, `pylsp` |
| `.ts/.tsx/.js/.jsx/.mts/.cts/.mjs/.cjs` | `typescript-language-server` |
| `.go` | `gopls` |
| `.c/.h/.cpp/.cc/.cxx/.hpp` | `clangd` |
| `.java` | `jdtls` |
| `.rb` | `solargraph` |
| `.lua` | `lua-language-server` |
| `.sh/.bash/.zsh` | `bash-language-server` |
| `.json` | `vscode-json-language-server` |
| `.toml` | `taplo` |

`agent0 doctor` reports which of the rust/python/typescript/go servers are
installed.

## Skills, instructions, and slash templates

- **Instructions** — `AGENTS.md`, `SYSTEM.md`, `CLAUDE.md` (and
  `.agent0/INSTRUCTIONS.md`) are collected from the cwd upward, plus
  `~/.config/opencode`, `~/.claude`, and `~/`, nearest first, and concatenated
  into the system prompt.
- **Skills (progressive loading)** — `SKILL.md` files under `.agents/skills`,
  `.claude/skills`, `.opencode/skills`, `.agent0/skills` (project ancestors
  and the matching home dirs). Only name + description (frontmatter) enter
  the system prompt; the body is loaded on demand with `load_skill`.
- **Slash templates** — Markdown prompts under `.agents/commands`,
  `.claude/commands`, `.opencode/command`, `.agent0/commands` (and
  `~/.config/opencode/commands`) expand to a turn when typed as `/name …`.

## TUI keybinds

| Key | Action |
| --- | --- |
| `Enter` | Send message |
| `Ctrl-N` | New chat |
| `Ctrl-B` | Toggle sidebar |
| `Ctrl-P` | Pin/unpin active chat |
| `Ctrl-W` | Close active chat |
| `Alt+1` … `Alt+9` | Switch chat |
| `G` (empty input) or `Ctrl-G` | Agent graph (also `/graph`) |
| `N` (in graph) | New agent (new chat, selected in graph) |
| `Alt+C` or `/compact` | Compact context now |
| `F1` or `?` (empty input) | Help (also `/help`) |
| `/provider` | Open provider setup modal |
| `Ctrl-C` | Hard-interrupt a running chat; quit when idle |
| Wheel / click | Scroll; click tabs, sidebar rows, `+New Chat`, collapse button |

Agent graph (`G`): drag with the mouse or use HJKL/arrows to pan, wheel to
scroll vertically, `0` resets pan, `Tab`/`Shift-Tab` cycles the selected
agent, click a node to select it, `N` creates a new agent. `P` pause · `S`
stop · `W` wake · `A` archive (also clickable buttons); `G`/`Esc`/`q`
returns to chat.

Provider modal: `↑↓`/`j`/`k` or **mouse click** a preset row → paste the API
key (`Tab` cycles key/base-URL/model fields, bracketed paste supported) →
`Enter` (or click *Discover models & save*) auto-discovers models → pick one
with `↑↓` + `Enter`. `Esc` goes back/closes once a usable provider exists.

Slash commands in chat: `/provider`, `/compact` (`/compress`), `/new`,
`/graph`, `/help`, `/pin`, `/clear` (display + history only; notebook and raw
log survive), `/model <name>`, `/quit`, plus any discovered skill/slash
template.

## CLI usage

```text
agent0                     interactive TUI (default on a terminal; piped stdin = prompt)
agent0 tui                 interactive TUI
agent0 run <prompt>        one-shot headless run
agent0 "<prompt>"           one-shot headless run (positional prompt)
agent0 doctor              provider / MCP / LSP / git health report
agent0 providers list      list configured providers
agent0 providers add <id> [--key-stdin] [--model M] [--base-url U]
agent0 providers models <id>   auto-discover models for a configured provider
agent0 providers use <id> [model]  set active provider/model
agent0 mcp list            list discovered MCP servers
agent0 --version           print version
agent0 --help              print help
```

In headless mode, `/compact` prints the handoff summary instead of running,
and a final `[context was compacted at the soft watermark]` note goes to
stderr when auto-compaction fired.

## Configuration and environment variables

| Variable | Meaning |
| --- | --- |
| `AGENT0_HOME` | State/config root (default `~/.agent0`) |
| `AGENT0_CONFIG` | Config file path override (default `$AGENT0_HOME/config.json`) |
| `<PROVIDER>_API_KEY` | Seeds/fills provider keys; see preset table (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`, …) |
| `BROWSER` | Browser command used to open the MCP OAuth authorization URL |

Tunables in `config.json`: `watermark` (default `0.78`),
`context_limit_tokens` (default `200000`), `stall_watchdog_secs`
(default `600`), plus `providers[]`, `active_provider`, `active_model`, and
`mcp_servers[]`.

## State layout

```text
~/.agent0/                                    ($AGENT0_HOME)
├── config.json                               providers, active model, tunables (0600)
└── state/
    ├── registry.json                         agents + job groups
    ├── board.json                            message-board queue
    ├── chats.json                            TUI chats (messages + histories)
    ├── notebooks/<agent-id>/
    │   ├── notebook.json                     canonical cells (exec_id order)
    │   └── raw_log.jsonl                     immutable, unstripped outputs
    └── worktrees/<agent-id>/                 git worktrees for isolated peers
```

Treat this directory as sensitive: it contains API keys (`config.json`) and
full unstripped tool outputs (`raw_log.jsonl`).

## Development

```sh
cargo check --all-targets
cargo fmt --all -- --check      # fix with: cargo fmt --all
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
cargo build --release
```

CI (`.github/workflows/ci.yml`) runs check/fmt/clippy/test on Ubuntu and
macOS, then builds the release binary, smoke-tests `--version`/`--help`/
`doctor`, and uploads the binary as an artifact. See
[CONTRIBUTING.md](CONTRIBUTING.md) for contribution rules and the invariants
tests enforce. No network or provider key is needed for the test suite.

## Licensing

`agent0` is free software under the **GNU General Public License v3.0**
(`GPL-3.0-only`); see [LICENSE](LICENSE). This is an original Rust
implementation of the DeepSeek Harness architecture: `dsh` itself is MIT
(<https://github.com/deepseek-ai/deepseek-harness>) and is used here purely as
an architectural reference — no `dsh` source code is included in this crate.
