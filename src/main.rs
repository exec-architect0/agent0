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

mod agent;
mod compaction;
mod config;
mod lsp;
mod mcp;
mod notebook;
mod provider;
mod skills;
mod tools;
mod tui;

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
  agent0 mcp list            list discovered MCP servers (OpenCode/Claude configs)
  agent0 --version           print version
  agent0 --help              this help

TUI KEYBINDS
  Enter send · Ctrl-N new chat · Ctrl-B sidebar · Ctrl-P pin · Ctrl-W close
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
    let args: Vec<String> = std::env::args().skip(1).collect();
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
        Some("doctor") => doctor(&cwd).await,
        Some("providers") => providers_cmd(&args[1..]).await,
        Some("mcp") => mcp_cmd(&args[1..], &cwd).await,
        Some("tui") => run_tui(cwd).await,
        Some("run") => {
            let prompt = args[1..].join(" ");
            if prompt.trim().is_empty() {
                anyhow::bail!("usage: agent0 run <prompt>");
            }
            run_headless(&cwd, &prompt).await
        }
        Some(other) if !other.starts_with('-') => {
            // positional prompt text
            let prompt = args.join(" ");
            run_headless(&cwd, &prompt).await
        }
        None => {
            if std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
                run_tui(cwd).await
            } else {
                // piped stdin: read prompt from stdin
                let mut buf = String::new();
                std::io::stdin().read_to_string(&mut buf)?;
                if buf.trim().is_empty() {
                    eprintln!("agent0: no prompt (stdin empty, stdout not a tty). Run `agent0 tui` interactively or `agent0 --help`.");
                    return Ok(());
                }
                run_headless(&cwd, buf.trim()).await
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

async fn run_tui(cwd: PathBuf) -> Result<()> {
    let cfg = load_config_seeded().await;
    connect_mcp(&cfg, &cwd).await;
    let handle = tokio::runtime::Handle::current();
    let mut app = tui::App::new(handle, cwd)?;
    app.run().await
}

async fn run_headless(cwd: &std::path::Path, prompt: &str) -> Result<()> {
    let cfg = load_config_seeded().await;
    let Some(provider) = cfg.active() else {
        anyhow::bail!("no provider configured. Set e.g. DEEPSEEK_API_KEY, or run `agent0 providers add deepseek` / open the TUI provider modal.");
    };
    connect_mcp(&cfg, cwd).await;
    let mut registry = agent::Registry::load()?;
    let agent_id = registry.create_main_agent(cwd, "headless run");
    let nb = notebook::Notebook::open(&agent_id, &agent::notebook_root())?;
    let (_tx, interrupt_rx) = watch::channel(false);
    let runner = agent::Runner {
        agent_id: agent_id.clone(),
        provider,
        cwd: cwd.to_path_buf(),
        notebook: Arc::new(Mutex::new(nb)),
        board: Arc::new(Mutex::new(agent::MessageBoard::load())),
        registry: Arc::new(Mutex::new(registry)),
        config: cfg,
        interrupt: interrupt_rx,
        system_prompt: agent::build_system_prompt(cwd),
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
                tmpl
            } else {
                prompt.to_string()
            }
        } else {
            prompt.to_string()
        }
    } else {
        prompt.to_string()
    };
    let out = runner
        .run_turn(&mut history, &effective, None)
        .await
        .context("agent run")?;
    println!("{}", out.text);
    if out.compacted {
        eprintln!("[context was compacted at the soft watermark]");
    }
    Ok(())
}

async fn doctor(cwd: &std::path::Path) -> Result<()> {
    let cfg = load_config_seeded().await;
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
            let prov = cfg
                .providers
                .iter()
                .find(|p| p.id == id)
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
            if !cfg.providers.iter().any(|p| p.id == id) {
                anyhow::bail!("provider '{id}' not configured");
            }
            cfg.active_provider = id.clone();
            if let Some(m) = args.get(2) {
                cfg.active_model = m.clone();
            } else if let Some(p) = cfg.providers.iter().find(|p| p.id == id) {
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
        Some(other) => {
            eprintln!("unknown mcp subcommand '{other}' (list)");
            std::process::exit(2);
        }
    }
}
