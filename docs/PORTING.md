# dsh → agent0 Porting Matrix

Full inventory of DeepSeek Harness (`deepseek-ai/deepseek-harness`, MIT) mapped to
this Rust port (GPL-3.0, clean-room implementation — architecture and behavior
ported, no TypeScript source copied). Status per subsystem:
`ported` (working Rust equivalent) · `partial` (core works, gaps listed) ·
`in-progress` (Job 2 implementation) · `native-form` (browser/Electron UI
surfaces reimplemented as ratatui TUI features — same capability, native form).

| dsh subsystem (leaf packages) | Rust home | Status |
|---|---|---|
| core: session, session-data/store, system-prompt, tools registry, agent, agent-loop, scope, default-model (12) | `agent.rs`, `tools.rs`, `notebook.rs`, `session.rs`, `provider.rs` | ported (session event log: in-progress) |
| llm: llm seam, deepseek adapters, pi-ai, retry, token-meter (9) | `provider.rs`, `config.rs` | partial (retry/token-meter in-progress) |
| account + credentials + authorization (5) | `credentials.rs`, `account.rs` | in-progress |
| identity: anonymous-user-id (1) | `identity.rs` | in-progress |
| compaction: basic, tool-result-pruner, image-offload, command-compact (5) | `compaction.rs`, `tools.rs` | ported (pruner in-progress) |
| context: agent-instructions, file/session references, time/tmux/dev context (7) | `skills.rs`, `context_refs.rs` | partial |
| goal: goal, tool-goal, command-goal, round-driver (4) | `goal.rs` | in-progress |
| interaction: commands, user-approval, permission-presets, user-questions, ask-user, action-cards (6) | `interaction.rs`, `approval.rs`, `tui.rs` | in-progress |
| feedback: command + message feedback (2) | `feedback.rs` | in-progress |
| attachment: durable images (2) | `attachment.rs` | in-progress |
| deliverables: file references, present, workspace-changes (3) | `deliverables.rs`, `workspace.rs` | in-progress |
| fs: local/sandbox/ssh, observation policy, patch, tool-fs/search, str-replace-editor (9) | `fs.rs`, `tools.rs` | partial (apply_patch/str_replace in-progress) |
| guard: repeat-reminder, tool-timeout-policy (2) | `agent.rs`, `tools.rs` | in-progress |
| jobs: registry + local + tools (3) | `jobs.rs` | in-progress |
| lsp: seam + stdio + tool (3) | `lsp.rs` | partial (hover/implementation in-progress) |
| mcp: client, manager fleet, resources, account/OAuth (4) | `mcp.rs` | partial (SSE transport, PKCE OAuth, resources in-progress) |
| document: office-kit + tools (2) | `document.rs` | in-progress (LibreOffice subprocess) |
| browser-use + computer-use/CUA registries (2 + exp) | `browser_use.rs`, `computer_use.rs` | in-progress (MCP-provider registries) |
| boot: app-boot, cmdline, config-editor, hmr, plugin-manager, plugin-market, remote-config (7) | `profile.rs`, `plugin.rs`, `market.rs`, `settings.rs` | in-progress |
| bundle: base, web-app, headless, acp-app, sdk-app, sdk-minimal (6) | `profile.rs` (profile templates) | in-progress |
| acp: ACP stdio server (1) | `acp.rs` | in-progress |
| sdk: protocol, client, jsonrpc server (3) + python SDK server-side (3) | `sdk.rs` | in-progress |
| connector: cli accounts, upstream skills, feishu/dingtalk/wecom/tencent/linear/notion (9) | `connector.rs` | in-progress (MCP/CLI account registry) |
| extensions: cordis inspect/host/client runners, recommendations (6) | `registry.rs`, `plugin.rs` | partial (inspect tool in-progress; dynamic JS runners native-form via node subprocess) |
| experimental (87): hooks bridges, webhook, tts/stt, translator, forge, im, liveshare, session-search/titles, worktree, ralph, mock llm, inspector... | cherry-picked into owning modules (`hooks.rs`, `webhook.rs`, `forge.rs`, `im.rs`, `schedule.rs`, `workflow.rs`, `workspace.rs`, `telemetry.rs`, `tui.rs`) | partial — each leaf mapped in Job-2 workstreams; media/IM/forge as service registries + subprocess/MCP providers |
| api: gateway, remotes, remote-access, controllers (9) | `remote.rs` (JSON-RPC surface over `sdk.rs`/`web_server.rs`) | in-progress |
| host: webserver, frontend-static, directory-picker, open-in-app, plugin-inventory, telemetry-otel, auth (11) | `web_server.rs`, `telemetry.rs`, `tui.rs` pickers | native-form (TUI client; web server in-progress) |
| client: browser GUI (81) | `tui.rs` (concepts: connection/store/locale/shortcuts/sidebar/conversation/settings/approvals/files/plan/goal/schedule/jobs/search…) | native-form |
| plan/preset/ptc-runtime (6) | `plan.rs` (in `interaction.rs`), `preset.rs`, `ptc.rs` | in-progress |
| sandbox: seam, local (bwrap/landlock/seatbelt), policy, win-acl (4) + native landlock/flock (6) | `sandbox.rs` | in-progress |
| schedule: persistent recurring tasks + tools (2) | `schedule.rs` | in-progress |
| session: format versions v0→v4 + migrations, persistence jsonl/sqlite, projections+cache, stats, telemetry, titles, turn-outline, working-directory, checkpoint (24) | `session.rs`, `session_data.rs`, `persistence.rs`, `projection.rs` | in-progress |
| session-query: query engine, sqlite FTS5, log export, session/workspace list tools (4) | `session_query.rs` | in-progress |
| settings (1) | `settings.rs` | in-progress |
| shell: seam, env, bash/pwsh local/sandbox, persistent tools (10) | `shell.rs`, `terminal.rs` | partial (persistent PTY in-progress) |
| skill: registry, filesystem provider, office skill, loader tool, workspace deps (5) | `skills.rs` | ported (IO-progressive in-progress) |
| spill: store, local, policy (3) | `spill.rs` | in-progress |
| ssh: seam, helper runtime, fs/subprocess/sandbox over ssh (5) | `ssh.rs` | in-progress (system-ssh transport) |
| storage: hub, domain KV, json/sqlite backends (4) | `storage.rs` | in-progress |
| subagent: seam/capacity, spawn/fork in-process, dsh-sdk, codex, claude-code, acp providers, control tools (9) | `agent.rs`, `subagent.rs`, `tools.rs` | partial (fork + external providers in-progress) |
| subprocess: seam + local + win32 (3) | `subprocess.rs` | in-progress |
| team: agent teams + task board tools (2) | `team.rs` | in-progress |
| telemetry: otel (1) + product/session telemetry | `telemetry.rs` | in-progress (off by default) |
| terminal: owner PTY seam + bash backend (2) | `terminal.rs` | in-progress |
| test-support: loop testkit, llm mock/replay, loader smoke, snapshots (8) | `#[cfg(test)]` fixtures in owning modules | in-progress |
| todo: todo_write tool (1) | `session.rs` projection + `tools.rs` | in-progress |
| typert: protocol/registry/loader/generator (4) | `registry.rs` (name→JSON-schema registry) | native-form |
| util: atomic-write, bwrap, crypto, deque, error codes, home-paths, http-proxy, ripgrep, text-search, time, timeout, values, workspace-path… (26) | `util.rs`, `config.rs`, `sandbox.rs`, `tools.rs` | partial |
| web: seam, tool-web, deepseek search/fetch, http fetch (5) | `web.rs` | in-progress |
| workflow: engine, tool, ptc variant (3) | `workflow.rs`, `ptc.rs` | in-progress |
| workspace: registry, files/changes controllers (1 group + api/host parts) | `workspace.rs` | in-progress |
| apps/cli launcher (1) | `main.rs` (`--profile`, modes) | partial |
| apps/desktop + desktop-host + publisher (3) + shared-texture | — | native-form: TUI is the client; desktop-host protocol documented, no Electron shell |
| apps/web frontend (1) + plugin-market-generator (1) | `web_server.rs` (static host seam), `market.rs generate` | in-progress |
| native/system: landlock launcher + flock (6) | `sandbox.rs` (direct syscalls via `landlock`/`libc` flock), `notebook.rs` | in-progress |
| python SDK runtime packaging (3) | release artifacts (CI) | in-progress |
| benchmarks (12 paths) | `benches/` (cargo bench, headless subsets) | in-progress |
| vendor: cordis, cosmokit, schemastery, im adapters | concepts → `registry.rs`, `events.rs`, validation in `tools.rs` | native-form |

Licensing: dsh is MIT (see upstream `LICENSE`); this port is original Rust code
under GPL-3.0-only. Upstream attribution retained here and in `README.md`.
