//! Provider presets, persistent config (0600), model auto-discovery.
//! Mirrors dsh's llm-adapter seam: one ProviderConfig -> swap whole product behavior.

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Protocol {
    #[default]
    OpenAi,
    Anthropic,
    Gemini,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderConfig {
    pub id: String,
    pub display_name: String,
    pub base_url: String,
    pub api_key: String,
    #[serde(default = "default_model_openai")]
    pub model: String,
    #[serde(default)]
    pub protocol: Protocol,
    #[serde(default)]
    pub headers: HashMap<String, String>,
}
fn default_model_openai() -> String {
    String::new()
}

#[derive(Debug, Clone)]
pub struct Preset {
    pub id: &'static str,
    pub name: &'static str,
    pub base_url: &'static str,
    pub protocol: Protocol,
    pub key_env: &'static str,
    pub default_model: &'static str,
    pub key_hint: &'static str,
}

pub fn presets() -> Vec<Preset> {
    vec![
        Preset {
            id: "openrouter",
            name: "OpenRouter",
            base_url: "https://openrouter.ai/api/v1",
            protocol: Protocol::OpenAi,
            key_env: "OPENROUTER_API_KEY",
            default_model: "openai/gpt-4o-mini",
            key_hint: "sk-or-…",
        },
        Preset {
            id: "anthropic",
            name: "Anthropic (Claude)",
            base_url: "https://api.anthropic.com/v1",
            protocol: Protocol::Anthropic,
            key_env: "ANTHROPIC_API_KEY",
            default_model: "claude-sonnet-4-5",
            key_hint: "sk-ant-…",
        },
        Preset {
            id: "openai",
            name: "OpenAI",
            base_url: "https://api.openai.com/v1",
            protocol: Protocol::OpenAi,
            key_env: "OPENAI_API_KEY",
            default_model: "gpt-4o-mini",
            key_hint: "sk-…",
        },
        Preset {
            id: "google",
            name: "Google Gemini",
            base_url: "https://generativelanguage.googleapis.com/v1beta",
            protocol: Protocol::Gemini,
            key_env: "GEMINI_API_KEY",
            default_model: "gemini-2.0-flash",
            key_hint: "AIza…",
        },
        Preset {
            id: "deepseek",
            name: "DeepSeek",
            base_url: "https://api.deepseek.com/v1",
            protocol: Protocol::OpenAi,
            key_env: "DEEPSEEK_API_KEY",
            default_model: "deepseek-chat",
            key_hint: "sk-…",
        },
        Preset {
            id: "groq",
            name: "Groq",
            base_url: "https://api.groq.com/openai/v1",
            protocol: Protocol::OpenAi,
            key_env: "GROQ_API_KEY",
            default_model: "llama-3.3-70b-versatile",
            key_hint: "gsk_…",
        },
        Preset {
            id: "xai",
            name: "xAI (Grok)",
            base_url: "https://api.x.ai/v1",
            protocol: Protocol::OpenAi,
            key_env: "XAI_API_KEY",
            default_model: "grok-4",
            key_hint: "xai-…",
        },
        Preset {
            id: "mistral",
            name: "Mistral",
            base_url: "https://api.mistral.ai/v1",
            protocol: Protocol::OpenAi,
            key_env: "MISTRAL_API_KEY",
            default_model: "mistral-large-latest",
            key_hint: "…",
        },
        Preset {
            id: "together",
            name: "Together AI",
            base_url: "https://api.together.xyz/v1",
            protocol: Protocol::OpenAi,
            key_env: "TOGETHER_API_KEY",
            default_model: "meta-llama/Llama-3.3-70B-Instruct-Turbo",
            key_hint: "…",
        },
        Preset {
            id: "ollama",
            name: "Ollama (local)",
            base_url: "http://localhost:11434/v1",
            protocol: Protocol::OpenAi,
            key_env: "OLLAMA_API_KEY",
            default_model: "llama3.1",
            key_hint: "(none needed)",
        },
        Preset {
            id: "vllm",
            name: "vLLM (local)",
            base_url: "http://localhost:8000/v1",
            protocol: Protocol::OpenAi,
            key_env: "VLLM_API_KEY",
            default_model: "meta-llama/Llama-3.1-8B-Instruct",
            key_hint: "(none needed)",
        },
        Preset {
            id: "lmstudio",
            name: "LM Studio (local)",
            base_url: "http://localhost:1234/v1",
            protocol: Protocol::OpenAi,
            key_env: "LMSTUDIO_API_KEY",
            default_model: "local-model",
            key_hint: "(none needed)",
        },
    ]
}

pub fn preset_by_id(id: &str) -> Option<Preset> {
    // Accept the ubiquitous `gemini` alias for the google preset.
    let wanted = if id == "gemini" { "google" } else { id };
    presets().into_iter().find(|p| p.id == wanted)
}

impl Preset {
    pub fn to_provider(&self, api_key: String, base_url: String, model: String) -> ProviderConfig {
        ProviderConfig {
            id: self.id.to_string(),
            display_name: self.name.to_string(),
            base_url: if base_url.trim().is_empty() {
                self.base_url.to_string()
            } else {
                base_url.trim().trim_end_matches('/').to_string()
            },
            api_key,
            model: if model.trim().is_empty() {
                self.default_model.to_string()
            } else {
                model.trim().to_string()
            },
            protocol: self.protocol,
            headers: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub name: String,
    /// stdio | http | sse
    #[serde(default = "default_transport")]
    pub transport: String,
    #[serde(default)]
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub url: String,
    #[serde(default)]
    pub env: HashMap<String, String>,
    #[serde(default)]
    pub oauth: bool,
    #[serde(default)]
    pub enabled: bool,
}
fn default_transport() -> String {
    "stdio".to_string()
}
impl Default for McpServerConfig {
    fn default() -> Self {
        Self {
            name: String::new(),
            transport: default_transport(),
            command: String::new(),
            args: vec![],
            url: String::new(),
            env: HashMap::new(),
            oauth: false,
            enabled: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub providers: Vec<ProviderConfig>,
    #[serde(default)]
    pub active_provider: String,
    #[serde(default)]
    pub active_model: String,
    /// Soft-watermark for compaction trigger (0.75–0.80 default).
    #[serde(default = "default_watermark")]
    pub watermark: f64,
    /// Assumed context window (tokens) when provider doesn't report usage.
    #[serde(default = "default_context_limit")]
    pub context_limit_tokens: usize,
    #[serde(default)]
    pub mcp_servers: Vec<McpServerConfig>,
    /// Seconds without activity before Monitor watchdog wakes lead.
    #[serde(default = "default_stall_secs")]
    pub stall_watchdog_secs: u64,
}
fn default_watermark() -> f64 {
    0.78
}
fn default_context_limit() -> usize {
    200_000
}
fn default_stall_secs() -> u64 {
    600
}

impl Default for Config {
    fn default() -> Self {
        Self {
            providers: vec![],
            active_provider: String::new(),
            active_model: String::new(),
            watermark: default_watermark(),
            context_limit_tokens: default_context_limit(),
            mcp_servers: vec![],
            stall_watchdog_secs: default_stall_secs(),
        }
    }
}

pub fn home_dir() -> PathBuf {
    if let Ok(h) = std::env::var("AGENT0_HOME") {
        return PathBuf::from(h);
    }
    if let Ok(h) = std::env::var("HOME") {
        return PathBuf::from(h).join(".agent0");
    }
    PathBuf::from(".agent0")
}
pub fn config_path() -> PathBuf {
    if let Ok(p) = std::env::var("AGENT0_CONFIG") {
        return PathBuf::from(p);
    }
    home_dir().join("config.json")
}
pub fn state_dir() -> PathBuf {
    home_dir().join("state")
}

impl Config {
    pub fn load() -> Config {
        let p = config_path();
        match std::fs::read_to_string(&p) {
            Ok(s) => serde_json::from_str(&s).unwrap_or_default(),
            Err(_) => Config::default(),
        }
    }
    pub fn save(&self) -> Result<()> {
        let p = config_path();
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
            }
        }
        let tmp = p.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4().simple()));
        let body = serde_json::to_string_pretty(self)?;
        std::fs::write(&tmp, &body).with_context(|| format!("write {}", tmp.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
        }
        std::fs::rename(&tmp, &p)?;
        Ok(())
    }
    pub fn upsert_provider(&mut self, prov: ProviderConfig) {
        let id = prov.id.clone();
        let model = prov.model.clone();
        if let Some(slot) = self.providers.iter_mut().find(|p| p.id == id) {
            *slot = prov;
        } else {
            self.providers.push(prov);
        }
        self.active_provider = id;
        if !model.is_empty() {
            self.active_model = model;
        }
    }
    pub fn active(&self) -> Option<ProviderConfig> {
        let mut p = self
            .providers
            .iter()
            .find(|p| p.id == self.active_provider)
            .cloned()?;
        if !self.active_model.is_empty() {
            p.model = self.active_model.clone();
        }
        // Env fallback for key when file copy is empty.
        if p.api_key.is_empty() {
            if let Some(preset) = preset_by_id(&p.id) {
                if let Ok(k) = std::env::var(preset.key_env) {
                    p.api_key = k;
                }
            }
        }
        Some(p)
    }
    pub fn has_usable_provider(&self) -> bool {
        self.active().map(|p| !p.model.is_empty()).unwrap_or(false)
    }
    pub fn env_seeded(&mut self) {
        // Seed providers from env keys so CI/headless never needs file editing either.
        for preset in presets() {
            if let Ok(k) = std::env::var(preset.key_env) {
                if k.is_empty() {
                    continue;
                }
                if !self.providers.iter().any(|p| p.id == preset.id) {
                    let prov = preset.to_provider(k, String::new(), String::new());
                    self.providers.push(prov);
                }
            }
        }
        if self.active_provider.is_empty() {
            if let Some(first) = self.providers.first() {
                self.active_provider = first.id.clone();
                self.active_model = first.model.clone();
            }
        }
    }
}

/// Parse a models-list JSON body from any protocol into bare model ids. Pure — unit-tested.
pub fn parse_models_body(body: &serde_json::Value) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let push = |out: &mut Vec<String>, raw: &str| {
        let m = raw
            .trim()
            .strip_prefix("models/")
            .unwrap_or(raw.trim())
            .to_string();
        if !m.is_empty() && !out.contains(&m) {
            out.push(m);
        }
    };
    if let Some(arr) = body.get("data").and_then(|v| v.as_array()) {
        for m in arr {
            if let Some(id) = m.get("id").and_then(|v| v.as_str()) {
                push(&mut out, id);
            }
        }
    }
    if let Some(arr) = body.get("models").and_then(|v| v.as_array()) {
        for m in arr {
            if let Some(id) = m.get("id").and_then(|v| v.as_str()) {
                push(&mut out, id);
            } else if let Some(n) = m.get("name").and_then(|v| v.as_str()) {
                push(&mut out, n);
            }
        }
    }
    out
}

pub async fn discover_models(prov: &ProviderConfig) -> Result<Vec<String>> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(20))
        .build()?;
    let base = prov.base_url.trim_end_matches('/');
    let (url, req) = match prov.protocol {
        Protocol::Gemini => {
            let u = format!("{base}/models?pageSize=200");
            let r = client.get(&u).header("x-goog-api-key", &prov.api_key);
            (u, r)
        }
        Protocol::Anthropic => {
            let u = format!("{base}/models?limit=200");
            let r = client
                .get(&u)
                .header("x-api-key", &prov.api_key)
                .header("anthropic-version", "2023-06-01");
            (u, r)
        }
        Protocol::OpenAi => {
            let u = format!("{base}/models");
            let mut r = client.get(&u);
            if !prov.api_key.is_empty() {
                r = r.bearer_auth(&prov.api_key);
            }
            if prov.id == "openrouter" {
                r = r
                    .header("HTTP-Referer", "https://github.com/exec-architect0/agent0")
                    .header("X-Title", "agent0");
            }
            (u, r)
        }
    };
    let resp = req.send().await.with_context(|| format!("GET {url}"))?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(anyhow!(
            "model discovery {}: {}",
            status,
            truncate(&text, 300)
        ));
    }
    let v: serde_json::Value = serde_json::from_str(&text).context("parse models response")?;
    let models = parse_models_body(&v);
    if models.is_empty() {
        return Err(anyhow!("model discovery returned no models"));
    }
    Ok(models)
}

pub fn estimate_tokens(text: &str) -> usize {
    ((text.chars().count() as f64) / 4.0).ceil().max(1.0) as usize
}

pub fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let keep: String = s.chars().take(max).collect();
        format!("{keep}\n…[truncated, {} chars total]", s.chars().count())
    }
}

pub fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn which(cmd: &str) -> Option<PathBuf> {
    if cmd.contains('/') {
        let p = Path::new(cmd);
        return if p.exists() {
            Some(p.to_path_buf())
        } else {
            None
        };
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(cmd);
        if cand.exists() {
            return Some(cand);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parse_openai_models() {
        let v = serde_json::json!({"data":[{"id":"gpt-4o"},{"id":"gpt-4o-mini"}]});
        assert_eq!(parse_models_body(&v), vec!["gpt-4o", "gpt-4o-mini"]);
    }
    #[test]
    fn parse_gemini_models_strips_prefix() {
        let v = serde_json::json!({"models":[{"name":"models/gemini-2.0-flash"}]});
        assert_eq!(parse_models_body(&v), vec!["gemini-2.0-flash"]);
    }
    #[test]
    fn presets_cover_major_providers() {
        let ids: Vec<&str> = presets().iter().map(|p| p.id).collect();
        for want in [
            "anthropic",
            "openai",
            "google",
            "deepseek",
            "groq",
            "openrouter",
            "ollama",
            "vllm",
        ] {
            assert!(ids.contains(&want), "missing preset {want}");
        }
    }
    #[test]
    fn config_roundtrip_masks_nothing_but_file_mode_helpers_exist() {
        let mut c = Config::default();
        let p = preset_by_id("deepseek").unwrap().to_provider(
            "sk-test".into(),
            String::new(),
            String::new(),
        );
        c.upsert_provider(p);
        assert_eq!(c.active_provider, "deepseek");
        assert_eq!(c.active().unwrap().model, "deepseek-chat");
    }
}
