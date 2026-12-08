# Contributing to agent0

Thanks for helping. `agent0` is an original Rust implementation of the
DeepSeek Harness (`dsh`) architecture — MIT-licensed upstream — written from
scratch. Do not copy `dsh` source into this crate; re-implement behaviour in
the existing module seams (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)).

## Build, test, lint

Prerequisites: a stable Rust toolchain and `git`. Optional, for manual
testing only: a provider API key, language servers (e.g. `rust-analyzer`),
and any MCP servers you want to exercise. The unit-test suite needs neither
network nor keys.

```sh
cargo check --all-targets
cargo fmt --all -- --check        # fix formatting with: cargo fmt --all
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
cargo build --release
./target/release/agent0 --version
```

Run all of the above before opening a pull request; CI enforces the same
commands (plus a release-build smoke test).

## CI

`.github/workflows/ci.yml` runs on Ubuntu and macOS:

1. `check-test-clippy` job — `cargo check --all-targets`,
   `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`,
   `cargo test --all-targets`.
2. `release-build` job — `cargo build --release`, smoke-tests
   `./target/release/agent0 --version`, `--help`, and `doctor`, then uploads
   the binary as a workflow artifact.

Clippy warnings are errors in CI. If clippy suggests an `allow`, prefer
fixing the code; a narrowly-scoped `#[allow(...)]` with a comment is
acceptable where the code already uses one.

## Code style

- One module per seam: `provider`, `tools`, `notebook`, `agent`, `config`,
  `compaction`, `mcp`, `lsp`, `skills`, `tui`, `main`. Put new behaviour in
  the module that owns the seam instead of growing a neighbouring one.
- Every module starts with a `//!` doc comment stating its contract and
  invariants. Update it when you change the contract.
- Keep dependencies minimal and justified; the current set is `tokio`,
  `serde`/`serde_json`, `reqwest`, `ratatui`/`crossterm`, `anyhow`, `uuid`,
  `regex`, `futures`. Prefer pure helper functions (parsing, formatting,
  layout) so they can be unit-tested without I/O.
- Tests live in `#[cfg(test)] mod tests` at the bottom of the module they
  cover, next to the code. There is no separate integration-test directory.
- Use `anyhow::Result` at boundaries; error strings returned to the model
  should be self-explanatory (the model sees them verbatim).

## Invariants you must not break

These are load-bearing design rules, several enforced by tests:

1. **Reason-required tools.** Every execution tool requires a non-empty
   `reason` argument (`"nan"`/`"none"` allowed as an explicit trivial-action
   acknowledgement). Enforced in the tool JSON schema, in
   `tools::validate_reason`, and listed in `REASON_REQUIRED`. Notebook/raw-log
   meta tools are exempt — they are the audit trail. A test
   (`all_exec_tools_require_reason_in_schema`) checks schema and list agree.
2. **Immutable raw log.** `raw_log.jsonl` is append-only. Never rewrite,
   truncate, sort, or delete existing entries — not in the notebook, not in
   compaction, not in migrations. Compaction elides duplicate scan outputs
   only in the derived *view*; the log itself is untouched.
3. **No notebook insert.** There is no insert/move/renumber operation for
   cells, by design (and a test, `no_insert_tool_exists`, guards the tool
   list). Cells are appended in monotonic `exec_id` order; the dispatcher
   reserves the id **before** execution. Corrections go through
   `edit_note` (footnote append); `delete_reason` may erase only the reason
   string, never the command or output.
4. **Sequential dispatch, reserve → execute → record.** Every tool call —
   including failed validation and errors — is recorded with its output.
   Do not parallelise tool execution without redesigning the `exec_id`
   ordering guarantee.
5. **Board scoping.** Cross-group messages must route via the sender's
   Monitor/parent (`MessageBoard::can_message` / `send`); do not add a
   direct-delivery path that bypasses scoping. Delivery stays
   run-then-deliver (with the next tool result).
6. **Config file hygiene.** `config.json` holds API keys: write it atomically
   (temp file + rename) with mode `0600` inside a `0700` directory, following
   `Config::save`. Never log full keys.
7. **Compaction never executes tools and never invents work.** The
   out-of-band compaction agent runs tool-less over the notebook; keep a
   deterministic fallback (as in `compaction::deterministic_handoff`) for
   when the provider is unreachable.
8. **Lock order: registry → board, always.** If you hold the registry lock
   you may take the board lock next; never take board → registry (this
   ordering bug deadlocked the stall watchdog).
9. **Monitor runners come only from `wake_monitor_runner`.** Delegate
   alignment, escalate/watchdog wakes, and group-completion wakes all go
   through it; it must no-op when the Monitor is already running
   (double-spawn guard), and a finished Monitor run returns to
   `SleepingMonitor` rather than `COMPLETED`.
10. **Test state isolation.** Tests that touch persisted state must go
    through `test_home()` (temporary directory + `AGENT0_HOME` override);
    never let a test read or write the developer's real `~/.agent0`.

## How to add a tool

1. Add a `ToolDef` in `tools::tool_definitions` using the `exec` helper
   (execution tool) or `meta` helper (notebook/audit tool).
2. If it executes something, add its name to `REASON_REQUIRED` — the
   `exec` helper adds `reason` to the schema automatically.
3. Handle it in `tools::execute` and add a case to `command_summary` if the
   generic JSON summary is not informative enough.
4. Add tests: validation behaviour and any pure logic, in `tools.rs` tests.

## How to add a provider preset

Add a `Preset` entry in `config::presets` (id, base URL, `Protocol`,
key env var, default model, key hint). Model auto-discovery works generically
per protocol via `parse_models_body`; extend that parser (with a test) only
if a provider's models payload differs. Add the id to
`presets_cover_major_providers` expectations only when replacing that test's
intent.

## Licensing of contributions

By contributing, you agree that your contribution is licensed under the
**GNU General Public License v3.0** (`GPL-3.0-only`), the license of this
crate (see [LICENSE](LICENSE)). Do not submit code copied from `dsh` or
other projects unless its license is compatible with GPL-3.0 and the
provenance is noted in your pull request.

## Pull request checklist

- [ ] `cargo fmt --all`, `cargo clippy --all-targets -- -D warnings`, and
      `cargo test --all-targets` pass locally.
- [ ] New behaviour has tests next to the code it covers.
- [ ] Module `//!` docs still describe the contract accurately.
- [ ] No invariant above is weakened; if one must change, say so explicitly
      and update README/docs in the same PR.
- [ ] No secrets, local state (`~/.agent0`), or build outputs committed
      (`target/` and `.agent0/` are gitignored).
