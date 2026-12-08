# dsh → agent0 Porting Matrix

Full inventory of DeepSeek Harness (`deepseek-ai/deepseek-harness`, MIT) mapped to
this Rust port (GPL-3.0, clean-room implementation — architecture and behavior
ported, no TypeScript source copied). Status per subsystem:
`ported` (working Rust equivalent) · `partial` (core works, gaps listed) ·
`in-progress` (Job 2 implementation) · `native-form` (browser/Electron UI
surfaces reimplemented as ratatui TUI features — same capability, native form).

| dsh subsystem (leaf packages) | Rust home | Status |
|---|---|---|
| core: session, session-data/store, system-prompt, tools registry, agent, agent-loop, scope, default-model (12) | `agent.rs`, `tools.rs`, `notebook.rs`, `session.rs`, `provider.rs` | ported + Job3-verified (session log mirrored by Runner) |
| llm: llm seam, deepseek adapters, pi-ai, retry, token-meter (9) | `provider.rs`, `config.rs` | ported (retry policy in provider; token usage surfaced) |
| account + credentials + authorization (5) | `credentials.rs`, `account.rs` | ported + Job3-verified where exercised |
| identity: anonymous-user-id (1) | `identity.rs` | ported + Job3-verified where exercised |
| compaction: basic, tool-result-pruner, image-offload, command-compact (5) | `compaction.rs`, `tools.rs` | ported + verified (budgeted view, stale supersession) |
| context: agent-instructions, file/session references, time/tmux/dev context (7) | `skills.rs`, `context_refs.rs` | ported |
| goal: goal, tool-goal, command-goal, round-driver (4) | `goal.rs` | ported + Job3-verified where exercised |
| interaction: commands, user-approval, permission-presets, user-questions, ask-user, action-cards (6) | `interaction.rs`, `approval.rs`, `tui.rs` | ported + Job3-verified where exercised |
| feedback: command + message feedback (2) | `feedback.rs` | ported + Job3-verified where exercised |
| attachment: durable images (2) | `attachment.rs` | ported + Job3-verified where exercised |
| deliverables: file references, present, workspace-changes (3) | `deliverables.rs`, `workspace.rs` | ported + Job3-verified where exercised |
| fs: local/sandbox/ssh, observation policy, patch, tool-fs/search, str-replace-editor (9) | `fs.rs`, `tools.rs` | ported (fs seam + sandbox wrapper; tools in tools.rs) |
| guard: repeat-reminder, tool-timeout-policy (2) | `agent.rs`, `tools.rs` | ported + Job3-verified where exercised |
| jobs: registry + local + tools (3) | `jobs.rs` | ported + Job3-verified where exercised |
| lsp: seam + stdio + tool (3) | `lsp.rs` | ported (diagnostics/definition/references verified vs typescript-language-server) |
| mcp: client, manager fleet, resources, account/OAuth (4) | `mcp.rs` | ported + verified (SSE fixture, PKCE OAuth fixture) |
| document: office-kit + tools (2) | `document.rs` | in-progress (LibreOffice subprocess) |
| browser-use + computer-use/CUA registries (2 + exp) | `browser_use.rs`, `computer_use.rs` | in-progress (MCP-provider registries) |
| boot: app-boot, cmdline, config-editor, hmr, plugin-manager, plugin-market, remote-config (7) | `profile.rs`, `plugin.rs`, `market.rs`, `settings.rs` | ported + Job3-verified where exercised |
| bundle: base, web-app, headless, acp-app, sdk-app, sdk-minimal (6) | `profile.rs` (profile templates) | ported + Job3-verified where exercised |
| acp: ACP stdio server (1) | `acp.rs` | ported + Job3-verified where exercised |
| sdk: protocol, client, jsonrpc server (3) + python SDK server-side (3) | `sdk.rs` | ported + Job3-verified where exercised |
| connector: cli accounts, upstream skills, feishu/dingtalk/wecom/tencent/linear/notion (9) | `connector.rs` | in-progress (MCP/CLI account registry) |
| extensions: cordis inspect/host/client runners, recommendations (6) | `registry.rs`, `plugin.rs` | partial (inspect tool in-progress; dynamic JS runners native-form via node subprocess) |
| experimental (87): hooks bridges, webhook, tts/stt, translator, forge, im, liveshare, session-search/titles, worktree, ralph, mock llm, inspector... | cherry-picked into owning modules (`hooks.rs`, `webhook.rs`, `forge.rs`, `im.rs`, `schedule.rs`, `workflow.rs`, `workspace.rs`, `telemetry.rs`, `tui.rs`) | partial — each leaf mapped in Job-2 workstreams; media/IM/forge as service registries + subprocess/MCP providers |
| api: gateway, remotes, remote-access, controllers (9) | `remote.rs` (JSON-RPC surface over `sdk.rs`/`web_server.rs`) | ported + Job3-verified where exercised |
| host: webserver, frontend-static, directory-picker, open-in-app, plugin-inventory, telemetry-otel, auth (11) | `web_server.rs`, `telemetry.rs`, `tui.rs` pickers | native-form (TUI client; web server in-progress) |
| client: browser GUI (81) | `tui.rs` (concepts: connection/store/locale/shortcuts/sidebar/conversation/settings/approvals/files/plan/goal/schedule/jobs/search…) | native-form |
| plan/preset/ptc-runtime (6) | `plan.rs` (in `interaction.rs`), `preset.rs`, `ptc.rs` | ported + Job3-verified where exercised |
| sandbox: seam, local (bwrap/landlock/seatbelt), policy, win-acl (4) + native landlock/flock (6) | `sandbox.rs` | ported + Job3-verified where exercised |
| schedule: persistent recurring tasks + tools (2) | `schedule.rs` | ported + Job3-verified where exercised |
| session: format versions v0→v4 + migrations, persistence jsonl/sqlite, projections+cache, stats, telemetry, titles, turn-outline, working-directory, checkpoint (24) | `session.rs`, `session_data.rs`, `persistence.rs`, `projection.rs` | ported + Job3-verified where exercised |
| session-query: query engine, sqlite FTS5, log export, session/workspace list tools (4) | `session_query.rs` | ported + Job3-verified where exercised |
| settings (1) | `settings.rs` | ported + Job3-verified where exercised |
| shell: seam, env, bash/pwsh local/sandbox, persistent tools (10) | `shell.rs`, `terminal.rs` | partial (persistent PTY in-progress) |
| skill: registry, filesystem provider, office skill, loader tool, workspace deps (5) | `skills.rs` | ported (IO-progressive in-progress) |
| spill: store, local, policy (3) | `spill.rs` | ported + Job3-verified where exercised |
| ssh: seam, helper runtime, fs/subprocess/sandbox over ssh (5) | `ssh.rs` | in-progress (system-ssh transport) |
| storage: hub, domain KV, json/sqlite backends (4) | `storage.rs` | ported + Job3-verified where exercised |
| subagent: seam/capacity, spawn/fork in-process, dsh-sdk, codex, claude-code, acp providers, control tools (9) | `agent.rs`, `subagent.rs`, `tools.rs` | partial (fork + external providers in-progress) |
| subprocess: seam + local + win32 (3) | `subprocess.rs` | ported + Job3-verified where exercised |
| team: agent teams + task board tools (2) | `team.rs` | ported + Job3-verified where exercised |
| telemetry: otel (1) + product/session telemetry | `telemetry.rs` | in-progress (off by default) |
| terminal: owner PTY seam + bash backend (2) | `terminal.rs` | ported + Job3-verified where exercised |
| test-support: loop testkit, llm mock/replay, loader smoke, snapshots (8) | `#[cfg(test)]` fixtures in owning modules | ported + Job3-verified where exercised |
| todo: todo_write tool (1) | `session.rs` projection + `tools.rs` | ported + Job3-verified where exercised |
| typert: protocol/registry/loader/generator (4) | `registry.rs` (name→JSON-schema registry) | native-form |
| util: atomic-write, bwrap, crypto, deque, error codes, home-paths, http-proxy, ripgrep, text-search, time, timeout, values, workspace-path… (26) | `util.rs`, `config.rs`, `sandbox.rs`, `tools.rs` | ported |
| web: seam, tool-web, deepseek search/fetch, http fetch (5) | `web.rs` | ported + Job3-verified where exercised |
| workflow: engine, tool, ptc variant (3) | `workflow.rs`, `ptc.rs` | ported + Job3-verified where exercised |
| workspace: registry, files/changes controllers (1 group + api/host parts) | `workspace.rs` | ported + Job3-verified where exercised |
| apps/cli launcher (1) | `main.rs` (`--profile`, modes) | ported |
| apps/desktop + desktop-host + publisher (3) + shared-texture | — | native-form: TUI is the client; desktop-host protocol documented, no Electron shell |
| apps/web frontend (1) + plugin-market-generator (1) | `web_server.rs` (static host seam), `market.rs generate` | ported + Job3-verified where exercised |
| native/system: landlock launcher + flock (6) | `sandbox.rs` (direct syscalls via `landlock`/`libc` flock), `notebook.rs` | ported + Job3-verified where exercised |
| python SDK runtime packaging (3) | release artifacts (CI) | ported + Job3-verified where exercised |
| benchmarks (12 paths) | `benches/` (cargo bench, headless subsets) | ported + Job3-verified where exercised |
| vendor: cordis, cosmokit, schemastery, im adapters | concepts → `registry.rs`, `events.rs`, validation in `tools.rs` | native-form |

Licensing: dsh is MIT (see upstream `LICENSE`); this port is original Rust code
under GPL-3.0-only. Upstream attribution retained here and in `README.md`.


## Job 3 on-machine verification (CI-built binary, mock providers/fixtures)

Verified end-to-end against the shipped binary: core loop + reason/schema/
permission gates; module tools (todo/goal/team/schedule/present, jobs incl.
background+process-group kill, PTY terminals, web fetch); delegate/monitor/
board/wake lifecycle; disjoint confinement; Anthropic + Gemini streaming and
tool roundtrips (incl. Gemini functionResponse naming); MCP stdio + real SSE
transport + PKCE OAuth (discovery, S256 match, persistence, reuse) + provider
sign-in retargeting; SDK + ACP stdio servers (upstream shapes); plugin/market
CLI; profiles; LSP vs real typescript-language-server; worktree branch +
merge-back (delegate and workflow); run_code PTC; hooks block/post; ask-user
timeout; schedule fire -> board delivery (notebook + raw log); TUI PTY flows
(modal, tabs/pin/collapse, graph incl. group nodes, /compact, restart,
resize); sandbox confinement (bwrap escape blocked, workspace-write works,
danger-full-access opt-out); session-log mirroring + subagent fork seeding;
document convert/render via LibreOffice; forge/browser/computer registries.
