//! agent0 — Rust AI coding agent harness.
//! Port of the DeepSeek Harness (`dsh`) core architecture (everything-is-a-plugin
//! seams: llm adapter, scoped tool registry + guarded pipeline, session log,
//! agent loop turn/step flow, profiles) into Rust, layered with:
//! CLM canonical notebook + immutable raw log + compaction (RLM-style),
//! recursive multi-agent hierarchy with Monitor + scoped message board,
//! and a ratatui TUI (multi-chat sidebar, provider modal, agent graph).
//!
//! Original Rust implementation under GPL-3.0. dsh itself is MIT; this port
//! implements its architecture cleanly in Rust (no source copied).

#![allow(dead_code)]

mod acp;
mod agent;
mod approval;
mod attachment;
mod browser_use;
mod commands;
mod compaction;
mod computer_use;
mod config;
mod connector;
mod credentials;
mod deliverables;
mod document;
mod feedback;
mod forge;
mod fs;
mod goal;
mod hooks;
mod identity;
mod im;
mod interaction;
mod jobs;
mod lsp;
mod market;
mod mcp;
mod notebook;
mod plugin;
mod profile;
mod provider;
mod ptc;
mod registry;
mod sandbox;
mod schedule;
mod sdk;
mod session;
mod settings;
mod shell;
mod skills;
mod spill;
mod ssh;
mod subagent_ext;
mod subprocess;
mod team;
mod telemetry;
mod terminal;
mod theme;
mod tools;
mod tui;
mod ui_graph;
mod web;
mod workflow;
mod workspace;

use anyhow::{Context, Result};
use std::io::{IsTerminal, Read};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::{watch, Mutex};

const VERSION: &str = env!("CARGO_PKG_VERSION");

const HELP: &str = "\
agent0 — Rust AI coding agent harness (DeepSeek Harness architecture port)

USAGE
  agent0                     interactive TUI (default when attached to a terminal)
  agent0 tui                 interactive TUI
  agent0 run <prompt>        one-shot headless run
  agent0 \"<prompt...>\"        one-shot headless run (non-tty stdin/stdout)
  agent0 doctor              provider / MCP / LSP / git health report
  agent0 providers list      list configured providers
  agent0 providers add <id> [--key K | --key-stdin] [--model M] [--base-url U]
                             add a provider preset (Anthropic, OpenAI, Google,
                             DeepSeek, Groq, OpenRouter, Ollama, vLLM, …)
  agent0 providers models <id>
                             auto-discover models for a configured provider
  agent0 providers use <id> [model]
                             set active provider/model
  agent0 profile list|use|add|delete ...  named provider/model profiles
  agent0 --profile <name> …  apply a profile in-memory for this run only
  agent0 mcp list            list discovered MCP servers (OpenCode/Claude configs)
  agent0 mcp add|remove|enable|disable|test ...  manage MCP servers in config
  agent0 sdk                 SDK NDJSON JSON-RPC server (stdio)
  agent0 acp                 ACP agent server (stdio)
  agent0 plugin list|inspect|enable|disable|install-git|install-local|remove [--profile P]
  agent0 market search <q> --index <url> | generate <title> <out.json> <dirs...>
  agent0 mcp add <name> <command...> [--url U] [--transport T] [--header K:V]...
  agent0 mcp remove <name>   remove a server from agent0 config
  agent0 mcp enable|disable <name>
  agent0 mcp test <name>     connect and list the server's tools
  (install/refresh the `agent0` command itself via scripts/install.sh;
   the launcher auto-updates to the latest CI build at most every 6h)
  (install/refresh the `agent0` command itself via scripts/install.sh;
   the launcher auto-updates to the latest CI build at most every 6h)
  agent0 --version           print version
  agent0 --help              this help

TUI KEYBINDS
  Enter send · Shift+Enter/Ctrl+J newline in input · F1 help (anywhere)
  Ctrl-N new chat · Ctrl-B sidebar · Ctrl-P pin · Ctrl-W close
  Alt+1..9 switch chat · G agent graph · /provider setup modal
  /compact (/compress, Alt+C) compact context · Ctrl-C hard-interrupt / quit

ENV
  AGENT0_HOME       state/config root (default ~/.agent0)
  AGENT0_CONFIG     config file path override
  <PROVIDER>_API_KEY e.g. ANTHROPIC_API_KEY, OPENAI_API_KEY, DEEPSEEK_API_KEY,
                    GROQ_API_KEY, OPENROUTER_API_KEY, GEMINI_API_KEY

State: ~/.agent0/config.json (0600), state/registry.json, state/board.json,
state/notebooks/<agent>/{notebook.json,raw_log.jsonl} (append-only raw log).
";

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<()> {
    // Restore default SIGPIPE disposition (Rust ignores it, making println!
    // panic with "Broken pipe" when stdout is a closed pipe, e.g. `doctor | head`).
    #[cfg(unix)]
    unsafe {
        extern "C" {
            fn signal(signum: i32, handler: usize) -> usize;
        }
        signal(13, 0); // SIGPIPE -> SIG_DFL
    }
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let profile = extract_profile(&mut args);
    let cwd = std::env::current_dir()?;

    match args.first().map(|s| s.as_str()) {
        Some("--version") | Some("-V") | Some("version") => {
            println!("agent0 {VERSION}");
            Ok(())
        }
        Some("--help") | Some("-h") | Some("help") => {
            print!("{HELP}");
            Ok(())
        }
        Some("doctor") => doctor(&cwd, profile.as_deref()).await,
        Some("providers") => providers_cmd(&args[1..]).await,
        Some("profile") => profile_cmd(&args[1..]).await,
        Some("mcp") => mcp_cmd(&args[1..], &cwd).await,
        Some("sdk") => run_sdk_server(&cwd, profile.as_deref()).await,
        Some("acp") => run_acp_server(&cwd, profile.as_deref()).await,
        Some("plugin") => plugin_cmd(&args[1..]).await,
        Some("market") => market_cmd(&args[1..]).await,
        Some("tui") => run_tui(cwd, profile.as_deref()).await,
        Some("run") => {
            let prompt = args[1..].join(" ");
            if prompt.trim().is_empty() {
                anyhow::bail!("usage: agent0 run <prompt>");
            }
            run_headless(&cwd, &prompt, profile.as_deref()).await
        }
        Some(other) if !other.starts_with('-') => {
            // positional prompt text
            let prompt = args.join(" ");
            run_headless(&cwd, &prompt, profile.as_deref()).await
        }
        None => {
            if std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
                run_tui(cwd, profile.as_deref()).await
            } else {
                // piped stdin: read prompt from stdin
                let mut buf = String::new();
                std::io::stdin().read_to_string(&mut buf)?;
                if buf.trim().is_empty() {
                    eprintln!("agent0: no prompt (stdin empty, stdout not a tty). Run `agent0 tui` interactively or `agent0 --help`.");
                    return Ok(());
                }
                run_headless(&cwd, buf.trim(), profile.as_deref()).await
            }
        }
        Some(other) => {
            eprintln!("agent0: unknown option '{other}'\n\n{HELP}");
            std::process::exit(2);
        }
    }
}

async fn load_config_seeded() -> config::Config {
    let mut cfg = config::Config::load();
    cfg.env_seeded();
    let _ = cfg.save();
    cfg
}

/// Strip a global `--profile <name>` (or `--profile=<name>`) occurring in
/// the first 3 args, returning the profile name if present.
fn extract_profile(args: &mut Vec<String>) -> Option<String> {
    let scan = args.len().min(3);
    for i in 0..scan {
        if args[i] == "--profile" && i + 1 < args.len() {
            let name = args[i + 1].clone();
            let _: Vec<String> = args.drain(i..=i + 1).collect();
            return Some(name);
        }
        if let Some(name) = args[i].strip_prefix("--profile=") {
            if !name.is_empty() {
                let name = name.to_string();
                args.remove(i);
                return Some(name);
            }
        }
    }
    None
}

/// Load seeded config and, when a profile is given, apply it in-memory for
/// this run only (the persisted config file is left with the profile-less
/// active provider/model seeded above).
async fn load_config_for(profile: Option<&str>) -> Result<config::Config> {
    let mut cfg = load_config_seeded().await;
    if let Some(name) = profile {
        cfg.apply_profile(name)?;
    }
    Ok(cfg)
}

async fn connect_mcp(cfg: &config::Config, cwd: &std::path::Path) {
    let mut servers = mcp::discover_mcp_configs(cwd);
    for s in &cfg.mcp_servers {
        if !servers.iter().any(|x| x.name == s.name) {
            servers.push(s.clone());
        }
    }
    if servers.is_empty() {
        tools::init_mcp_pool(std::collections::HashMap::new());
        return;
    }
    // Don't block first-run TUI/headless forever on dead servers: connect in
    // background-ish with per-server spawn timeouts handled inside connect()
    // for http; stdio spawn failures are immediate errors.
    let map = mcp::connect_all(&servers).await;
    tools::init_mcp_pool(map);
}

async fn run_tui(cwd: PathBuf, profile: Option<&str>) -> Result<()> {
    let cfg = load_config_for(profile).await?;
    connect_mcp(&cfg, &cwd).await;
    // NOTE: no watchdog_loop spawn here — the TUI App owns its own
    // Arc<Mutex<Registry>> and S1 spawns the watchdog inside App with that
    // same Arc. Spawning here with a different Arc would split-brain the
    // registry file. Headless (below) spawns it with main's Arc instead.
    let handle = tokio::runtime::Handle::current();
    let mut app = tui::App::new(handle, cwd)?;
    app.run().await
}

async fn run_headless(cwd: &std::path::Path, prompt: &str, profile: Option<&str>) -> Result<()> {
    let cfg = load_config_for(profile).await?;
    let Some(provider) = cfg.active() else {
        anyhow::bail!("no provider configured. Set e.g. DEEPSEEK_API_KEY, or run `agent0 providers add deepseek` / open the TUI provider modal.");
    };
    connect_mcp(&cfg, cwd).await;
    let mut registry = agent::Registry::load()?;
    let reconciled = agent::reconcile_zombies(&mut registry);
    if reconciled > 0 {
        eprintln!("[agent0] reconciled {reconciled} zombie agent(s) at startup");
    }
    let _ = registry.save();
    let agent_id = registry.create_main_agent(cwd, "headless run");
    let nb = notebook::Notebook::open(&agent_id, &agent::notebook_root())?;
    let interrupt_rx = agent::runner_interrupt(&agent_id);
    let system_prompt = agent::build_system_prompt(cwd);
    let registry_arc = Arc::new(Mutex::new(registry));
    let board_arc = Arc::new(Mutex::new(agent::MessageBoard::load()));
    // Dedicated watchdog interrupt channel (sender kept alive in this scope
    // for the whole run so the watchdog doesn't see a closed channel).
    let (_watchdog_tx, watchdog_rx) = watch::channel(false);
    let _watchdog_handle = tokio::spawn(agent::watchdog_loop(
        registry_arc.clone(),
        board_arc.clone(),
        provider.clone(),
        cfg.clone(),
        watchdog_rx,
        system_prompt.clone(),
    ));
    let (_schedule_tx, schedule_rx) = watch::channel(false);
    let _schedule_handle = tokio::spawn(schedule::schedule_loop(
        registry_arc.clone(),
        board_arc.clone(),
        provider.clone(),
        cfg.clone(),
        schedule_rx,
        system_prompt.clone(),
    ));
    let runner = agent::Runner {
        agent_id: agent_id.clone(),
        provider,
        cwd: cwd.to_path_buf(),
        notebook: Arc::new(Mutex::new(nb)),
        board: board_arc,
        registry: registry_arc,
        config: cfg,
        interrupt: interrupt_rx,
        system_prompt,
        max_steps: 60,
    };
    let mut history = vec![provider::ChatMessage::system(&runner.system_prompt)];
    // slash templates + /compact in headless
    let effective = if let Some(stripped) = prompt.strip_prefix('/') {
        if let Some(name) = stripped.split_whitespace().next() {
            if name == "compact" || name == "compress" {
                let (handoff, _boot) = runner.compact(&history).await?;
                println!("{}", handoff.render());
                return Ok(());
            }
            if let Some(tmpl) = skills::slash_command_template(cwd, name) {
                let rest = stripped[name.len()..].trim();
                skills::expand_slash_template(&tmpl, rest)
            } else {
                prompt.to_string()
            }
        } else {
            prompt.to_string()
        }
    } else {
        prompt.to_string()
    };
    let out = match runner.run_turn(&mut history, &effective, None).await {
        Ok(out) => {
            let mut reg = runner.registry.lock().await;
            let _ = reg.complete_agent(&agent_id);
            out
        }
        Err(e) => {
            let mut reg = runner.registry.lock().await;
            if let Some(a) = reg.agents.get_mut(&agent_id) {
                if a.status == crate::agent::AgentStatus::Running {
                    a.status = crate::agent::AgentStatus::Stopped;
                }
            }
            let _ = reg.save();
            return Err(e).context("agent run");
        }
    };
    println!("{}", out.text);
    if out.compacted {
        eprintln!("[context was compacted at the soft watermark]");
    }
    Ok(())
}

async fn doctor(cwd: &std::path::Path, profile: Option<&str>) -> Result<()> {
    let cfg = load_config_for(profile).await?;
    println!("agent0 {VERSION} — doctor");
    println!("cwd: {}", cwd.display());
    println!("config: {}", config::config_path().display());
    println!("state:  {}", config::state_dir().display());
    println!();
    println!("Providers ({} configured):", cfg.providers.len());
    if cfg.providers.is_empty() {
        println!("  (none — set an *_API_KEY env var, run `agent0 providers add <id>`, or use the TUI modal)");
    }
    for p in &cfg.providers {
        let active = if p.id == cfg.active_provider {
            " *active"
        } else {
            ""
        };
        let key = if p.api_key.is_empty() {
            "no-key"
        } else {
            "key set"
        };
        println!(
            "  {:<14} {:<28} model={:<32} {} {}{}",
            p.id,
            p.base_url,
            p.model,
            key,
            p.protocol_label(),
            active
        );
    }
    if let Some(p) = cfg.active() {
        println!("active: {} / {}", p.id, p.model);
    }
    println!();
    println!("MCP servers discovered (OpenCode/Claude/agent0 configs):");
    let mcp_servers = mcp::discover_mcp_configs(cwd);
    if mcp_servers.is_empty() && cfg.mcp_servers.is_empty() {
        println!("  (none discovered)");
    }
    for s in mcp_servers.iter().chain(cfg.mcp_servers.iter()) {
        println!(
            "  {:<20} {:<6} {}",
            s.name,
            s.transport,
            if s.transport == "stdio" {
                format!("{} {}", s.command, s.args.join(" "))
            } else {
                s.url.clone()
            }
        );
    }
    println!();
    println!("Skills:");
    let found = skills::discover_skills(cwd);
    if found.is_empty() {
        println!("  (none)");
    }
    for sk in &found {
        println!("  {:<24} {}", sk.name, sk.description);
    }
    println!();
    println!("Instruction files (AGENTS.md/SYSTEM.md/CLAUDE.md):");
    let inst = skills::collect_instructions(cwd);
    if inst.is_empty() {
        println!("  (none)");
    }
    for (p, _) in &inst {
        println!("  {}", p.display());
    }
    println!();
    println!("Language servers:");
    for line in lsp::detected_servers(cwd) {
        println!("  {line}");
    }
    println!();
    println!("Git snapshot:\n{}", agent::git_snapshot(cwd));
    println!();
    println!(
        "Sandbox: {} (shell/background jobs confined)",
        cfg.sandbox_mode
    );
    println!(
        "Compaction: soft watermark {:.0}% of ~{} tokens (/compact or Alt+C anytime).",
        cfg.watermark * 100.0,
        cfg.context_limit_tokens
    );
    Ok(())
}

trait ProtocolLabel {
    fn protocol_label(&self) -> &'static str;
}
impl ProtocolLabel for config::ProviderConfig {
    fn protocol_label(&self) -> &'static str {
        match self.protocol {
            config::Protocol::OpenAi => "openai-compat",
            config::Protocol::Anthropic => "anthropic",
            config::Protocol::Gemini => "gemini",
        }
    }
}

async fn providers_cmd(args: &[String]) -> Result<()> {
    let mut cfg = load_config_seeded().await;
    match args.first().map(|s| s.as_str()) {
        Some("list") | None => {
            if cfg.providers.is_empty() {
                println!(
                    "no providers configured. `agent0 providers add <id>` — presets: {}",
                    config::presets()
                        .iter()
                        .map(|p| p.id)
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                return Ok(());
            }
            for p in &cfg.providers {
                let active = if p.id == cfg.active_provider {
                    " *active"
                } else {
                    ""
                };
                println!(
                    "{:<14} {:<40} {:<36} {}{} {}",
                    p.id,
                    p.base_url,
                    p.model,
                    if p.api_key.is_empty() {
                        "no-key"
                    } else {
                        "key•••"
                    },
                    p.protocol_label(),
                    active
                );
            }
            Ok(())
        }
        Some("add") => {
            let id = args.get(1).ok_or_else(|| anyhow::anyhow!("usage: agent0 providers add <preset-id> [--key K | --key-stdin] [--model M] [--base-url U]"))?;
            let preset = config::preset_by_id(id).ok_or_else(|| {
                anyhow::anyhow!(
                    "unknown preset '{id}'; known: {}",
                    config::presets()
                        .iter()
                        .map(|p| p.id)
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })?;
            let mut key = String::new();
            let mut model = String::new();
            let mut base_url = String::new();
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--key-stdin" => {
                        std::io::stdin().read_to_string(&mut key)?;
                        key = key.trim().to_string();
                    }
                    "--key" => {
                        i += 1;
                        key = args.get(i).cloned().unwrap_or_default();
                    }
                    "--model" => {
                        i += 1;
                        model = args.get(i).cloned().unwrap_or_default();
                    }
                    "--base-url" => {
                        i += 1;
                        base_url = args.get(i).cloned().unwrap_or_default();
                    }
                    other => anyhow::bail!("unknown add option {other}"),
                }
                i += 1;
            }
            if key.is_empty() {
                if let Ok(k) = std::env::var(preset.key_env) {
                    key = k;
                }
            }
            let prov = preset.to_provider(key, base_url, model);
            cfg.upsert_provider(prov);
            cfg.save()?;
            println!("provider {} saved (active). Run `agent0 providers models {}` to auto-discover models.", cfg.active_provider, cfg.active_provider);
            Ok(())
        }
        Some("models") => {
            let id = args
                .get(1)
                .cloned()
                .unwrap_or_else(|| cfg.active_provider.clone());
            let canonical = config::canonical_preset_id(&id);
            let prov = cfg
                .providers
                .iter()
                .find(|p| p.id == canonical || p.id == id)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("provider '{id}' not configured"))?;
            let models = config::discover_models(&prov).await?;
            for m in &models {
                println!("{m}");
            }
            eprintln!(
                "({} models; `agent0 providers use {} <model>` to activate one)",
                models.len(),
                id
            );
            Ok(())
        }
        Some("use") => {
            let id = args
                .get(1)
                .ok_or_else(|| anyhow::anyhow!("usage: agent0 providers use <id> [model]"))?
                .clone();
            let canonical = config::canonical_preset_id(&id);
            let stored_id = cfg
                .providers
                .iter()
                .find(|p| p.id == canonical || p.id == id)
                .map(|p| p.id.clone())
                .ok_or_else(|| anyhow::anyhow!("provider '{id}' not configured"))?;
            cfg.active_provider = stored_id.clone();
            if let Some(m) = args.get(2) {
                cfg.active_model = m.clone();
            } else if let Some(p) = cfg.providers.iter().find(|p| p.id == stored_id) {
                cfg.active_model = p.model.clone();
            }
            cfg.save()?;
            println!(
                "active provider: {} model: {}",
                cfg.active_provider, cfg.active_model
            );
            Ok(())
        }
        Some(other) => {
            eprintln!("unknown providers subcommand '{other}' (list|add|models|use)");
            std::process::exit(2);
        }
    }
}

async fn profile_cmd(args: &[String]) -> Result<()> {
    let mut cfg = load_config_seeded().await;
    match args.first().map(|s| s.as_str()) {
        Some("list") | None => {
            if cfg.profiles.is_empty() {
                println!("no profiles defined (`agent0 profile add <name> <provider> [model]`)");
                return Ok(());
            }
            let mut names: Vec<&String> = cfg.profiles.keys().collect();
            names.sort();
            for name in names {
                let p = &cfg.profiles[name];
                let wm = p
                    .watermark
                    .map(|w| format!(" watermark={:.2}", config::clamp_watermark(w)))
                    .unwrap_or_default();
                println!(
                    "{:<20} provider={:<14} model={}{}",
                    p.name, p.provider, p.model, wm
                );
            }
            Ok(())
        }
        Some("add") => {
            let name = args
                .get(1)
                .ok_or_else(|| {
                    anyhow::anyhow!("usage: agent0 profile add <name> <provider> [model]")
                })?
                .clone();
            let provider = args
                .get(2)
                .ok_or_else(|| {
                    anyhow::anyhow!("usage: agent0 profile add <name> <provider> [model]")
                })?
                .clone();
            let mut model = String::new();
            let mut watermark: Option<f64> = None;
            let mut system_append = String::new();
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--watermark" => {
                        i += 1;
                        watermark = args.get(i).and_then(|s| s.parse::<f64>().ok());
                    }
                    "--system-append" => {
                        i += 1;
                        system_append = args.get(i).cloned().unwrap_or_default();
                    }
                    other if other.starts_with("--") => {
                        anyhow::bail!("unknown profile add option {other}")
                    }
                    other => {
                        if model.is_empty() {
                            model = other.to_string();
                        }
                    }
                }
                i += 1;
            }
            cfg.profiles.insert(
                name.clone(),
                config::Profile {
                    name: name.clone(),
                    provider,
                    model,
                    watermark,
                    system_append,
                },
            );
            cfg.save()?;
            println!("profile {name} saved");
            Ok(())
        }
        Some("use") => {
            let name = args
                .get(1)
                .ok_or_else(|| anyhow::anyhow!("usage: agent0 profile use <name>"))?
                .clone();
            cfg.apply_profile(&name)?;
            cfg.save()?;
            println!(
                "profile {name} active: {} / {}",
                cfg.active_provider, cfg.active_model
            );
            Ok(())
        }
        Some("delete") | Some("remove") => {
            let name = args
                .get(1)
                .ok_or_else(|| anyhow::anyhow!("usage: agent0 profile delete <name>"))?
                .clone();
            if cfg.profiles.remove(&name).is_none() {
                anyhow::bail!("unknown profile '{name}'");
            }
            cfg.save()?;
            println!("profile {name} deleted");
            Ok(())
        }
        Some(other) => {
            eprintln!("unknown profile subcommand '{other}' (list|add|use|delete)");
            std::process::exit(2);
        }
    }
}

async fn mcp_cmd(args: &[String], cwd: &std::path::Path) -> Result<()> {
    match args.first().map(|s| s.as_str()) {
        Some("list") | None => {
            let cfg = load_config_seeded().await;
            let mut servers = mcp::discover_mcp_configs(cwd);
            for s in &cfg.mcp_servers {
                if !servers.iter().any(|x| x.name == s.name) {
                    servers.push(s.clone());
                }
            }
            if servers.is_empty() {
                println!("no MCP servers discovered (looked in .mcp.json, opencode.json, ~/.config/opencode, ~/.claude, agent0 config)");
                return Ok(());
            }
            for s in &servers {
                println!(
                    "{:<24} {:<6} oauth={} {}",
                    s.name,
                    s.transport,
                    s.oauth,
                    if s.transport == "stdio" {
                        format!("{} {}", s.command, s.args.join(" "))
                    } else {
                        s.url.clone()
                    }
                );
            }
            Ok(())
        }
        Some("add") => {
            let name = args
                .get(1)
                .ok_or_else(|| anyhow::anyhow!("usage: agent0 mcp add <name> <command...> [--url U] [--transport T] [--header K:V]..."))?
                .clone();
            let mut cfg = load_config_seeded().await;
            let mut server = config::McpServerConfig {
                name: name.clone(),
                ..Default::default()
            };
            let mut command_tokens: Vec<String> = Vec::new();
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--url" => {
                        i += 1;
                        server.url = args.get(i).cloned().unwrap_or_default();
                    }
                    "--transport" => {
                        i += 1;
                        server.transport = args.get(i).cloned().unwrap_or_default();
                    }
                    "--header" => {
                        i += 1;
                        let kv = args.get(i).cloned().unwrap_or_default();
                        match kv.split_once(':') {
                            Some((k, v)) => {
                                server
                                    .headers
                                    .insert(k.trim().to_string(), v.trim().to_string());
                            }
                            None => anyhow::bail!("--header expects K:V, got '{kv}'"),
                        }
                    }
                    "--env" => {
                        i += 1;
                        let kv = args.get(i).cloned().unwrap_or_default();
                        match kv.split_once('=') {
                            Some((k, v)) => {
                                server.env.insert(k.to_string(), v.to_string());
                            }
                            None => anyhow::bail!("--env expects K=V, got '{kv}'"),
                        }
                    }
                    "--oauth" => {
                        server.oauth = true;
                    }
                    other if other.starts_with("--") => {
                        anyhow::bail!("unknown mcp add option {other}")
                    }
                    other => command_tokens.push(other.to_string()),
                }
                i += 1;
            }
            if !command_tokens.is_empty() {
                server.command = command_tokens.remove(0);
                server.args = command_tokens;
            }
            if server.transport == "stdio" && !server.url.is_empty() {
                server.transport = "http".to_string();
            }
            if let Some(slot) = cfg.mcp_servers.iter_mut().find(|s| s.name == name) {
                *slot = server;
            } else {
                cfg.mcp_servers.push(server);
            }
            cfg.save()?;
            println!("mcp server {name} saved");
            Ok(())
        }
        Some("remove") => {
            let name = args
                .get(1)
                .ok_or_else(|| anyhow::anyhow!("usage: agent0 mcp remove <name>"))?
                .clone();
            let mut cfg = load_config_seeded().await;
            let before = cfg.mcp_servers.len();
            cfg.mcp_servers.retain(|s| s.name != name);
            if cfg.mcp_servers.len() == before {
                anyhow::bail!("mcp server '{name}' not in agent0 config");
            }
            cfg.save()?;
            println!("mcp server {name} removed");
            Ok(())
        }
        Some("enable") | Some("disable") => {
            let enable = args.first().map(|s| s.as_str()) == Some("enable");
            let name = args
                .get(1)
                .ok_or_else(|| anyhow::anyhow!("usage: agent0 mcp enable|disable <name>"))?
                .clone();
            let mut cfg = load_config_seeded().await;
            let server = cfg
                .mcp_servers
                .iter_mut()
                .find(|s| s.name == name)
                .ok_or_else(|| anyhow::anyhow!("mcp server '{name}' not in agent0 config"))?;
            server.enabled = enable;
            cfg.save()?;
            println!(
                "mcp server {name} {}",
                if enable { "enabled" } else { "disabled" }
            );
            Ok(())
        }
        Some("test") => {
            let name = args
                .get(1)
                .ok_or_else(|| anyhow::anyhow!("usage: agent0 mcp test <name>"))?
                .clone();
            let cfg = load_config_seeded().await;
            let mut servers = mcp::discover_mcp_configs(cwd);
            for s in &cfg.mcp_servers {
                if !servers.iter().any(|x| x.name == s.name) {
                    servers.push(s.clone());
                }
            }
            let server = servers
                .iter()
                .find(|s| s.name == name)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("mcp server '{name}' not found"))?;
            let mut client = mcp::McpClient::connect(&server).await?;
            let tools = client.list_tools().await?;
            println!("{}: {} tool(s)", server.name, tools.len());
            for t in &tools {
                println!(
                    "{}",
                    t.get("name")
                        .and_then(|n| n.as_str())
                        .unwrap_or("(unnamed)")
                );
            }
            Ok(())
        }
        Some(other) => {
            eprintln!("unknown mcp subcommand '{other}' (list|add|remove|enable|disable|test)");
            std::process::exit(2);
        }
    }
}

async fn run_sdk_server(cwd: &std::path::Path, profile: Option<&str>) -> Result<()> {
    let cfg = load_config_for(profile).await?;
    let Some(provider) = cfg.active() else {
        anyhow::bail!(
            "no provider configured (set e.g. DEEPSEEK_API_KEY or run `agent0 providers add <id>`)"
        );
    };
    connect_mcp(&cfg, cwd).await;
    let host = sdk::SdkHost::new(provider, cfg, cwd.to_path_buf());
    sdk::serve_stdio(host).await
}

async fn run_acp_server(cwd: &std::path::Path, profile: Option<&str>) -> Result<()> {
    let cfg = load_config_for(profile).await?;
    let Some(provider) = cfg.active() else {
        anyhow::bail!(
            "no provider configured (set e.g. DEEPSEEK_API_KEY or run `agent0 providers add <id>`)"
        );
    };
    connect_mcp(&cfg, cwd).await;
    let host = sdk::SdkHost::new(provider, cfg, cwd.to_path_buf());
    acp::serve_stdio(host).await
}

fn opt_flag(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}

async fn plugin_cmd(args: &[String]) -> Result<()> {
    let profile = opt_flag(args, "--profile").unwrap_or_else(|| "default".to_string());
    let action = args.first().map(|s| s.as_str()).unwrap_or("list");
    match action {
        "list" => {
            let plugins = plugin::list_plugins(&profile);
            if plugins.is_empty() {
                println!(
                    "no plugins in profile {profile} ({})",
                    plugin::plugins_dir(&profile).display()
                );
            }
            for p in plugins {
                println!(
                    "{:<24} {:<10} {} {}",
                    p.name,
                    p.version,
                    if p.enabled { "enabled" } else { "disabled" },
                    p.description
                );
            }
            Ok(())
        }
        "inspect" => {
            let name = args.get(1).ok_or_else(|| {
                anyhow::anyhow!("usage: agent0 plugin inspect <name> [--profile P]")
            })?;
            let e = plugin::inspect(&profile, name).map_err(|e| anyhow::anyhow!("{e}"))?;
            println!("{e:#?}");
            Ok(())
        }
        "enable" | "disable" => {
            let name = args
                .get(1)
                .ok_or_else(|| anyhow::anyhow!("usage: agent0 plugin {action} <name>"))?;
            let e = plugin::set_enabled(&profile, name, action == "enable")
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            println!("{} -> enabled={}", e.name, e.enabled);
            Ok(())
        }
        "install-git" => {
            let url = args
                .get(1)
                .ok_or_else(|| anyhow::anyhow!("usage: agent0 plugin install-git <url> <name>"))?;
            let name = args
                .get(2)
                .ok_or_else(|| anyhow::anyhow!("usage: agent0 plugin install-git <url> <name>"))?;
            let e = plugin::install_git(&profile, url, name)
                .await
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            println!("installed {} {}", e.name, e.version);
            Ok(())
        }
        "install-local" => {
            let src = args
                .get(1)
                .ok_or_else(|| anyhow::anyhow!("usage: agent0 plugin install-local <path>"))?;
            let e = plugin::install_local(&profile, std::path::Path::new(src))
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            println!("installed {} {}", e.name, e.version);
            Ok(())
        }
        "remove" => {
            let name = args
                .get(1)
                .ok_or_else(|| anyhow::anyhow!("usage: agent0 plugin remove <name>"))?;
            println!(
                "{}",
                plugin::remove_plugin(&profile, name).map_err(|e| anyhow::anyhow!("{e}"))?
            );
            Ok(())
        }
        other => {
            eprintln!("unknown plugin action '{other}' (list|inspect|enable|disable|install-git|install-local|remove)");
            std::process::exit(2);
        }
    }
}

async fn market_cmd(args: &[String]) -> Result<()> {
    match args.first().map(|s| s.as_str()) {
        Some("generate") => {
            // usage: agent0 market generate <title> <out.json> <dirs...>
            let title = args
                .get(1)
                .cloned()
                .unwrap_or_else(|| "agent0 plugins".to_string());
            let out = args
                .get(2)
                .cloned()
                .unwrap_or_else(|| "market-index.json".to_string());
            let dirs: Vec<PathBuf> = args.iter().skip(3).map(PathBuf::from).collect();
            if dirs.is_empty() {
                anyhow::bail!("usage: agent0 market generate <title> <out.json> <dirs...>");
            }
            let index =
                market::generate_index(&title, &dirs).map_err(|e| anyhow::anyhow!("{e}"))?;
            market::write_index(&index, std::path::Path::new(&out))
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            println!("wrote {} plugins to {out}", index.plugins.len());
            Ok(())
        }
        Some("search") => {
            let query = args.get(1).cloned().unwrap_or_default();
            let url = opt_flag(args, "--index").ok_or_else(|| {
                anyhow::anyhow!("usage: agent0 market search <query> --index <url>")
            })?;
            let category = opt_flag(args, "--category");
            let index = market::fetch_index(&url)
                .await
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            for e in market::search(&index, &query, category.as_deref(), 50) {
                println!("{:<28} {:<10} {}", e.name, e.default_version, e.description);
            }
            Ok(())
        }
        _ => {
            eprintln!("usage: agent0 market generate <title> <out.json> <dirs...> | search <query> --index <url> [--category C]");
            std::process::exit(2);
        }
    }
}
