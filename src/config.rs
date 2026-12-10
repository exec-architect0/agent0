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
    /// OAuth loopback sign-in: (auth_url_template, token_url). The template
    /// may contain `{redirect}`, `{state}`, `{challenge}`, `{client_id}`
    /// placeholders; missing PKCE params are appended by the caller.
    pub oauth: Option<(&'static str, &'static str)>,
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
            oauth: Some((
                "https://openrouter.ai/auth?callback_url={redirect}",
                "https://openrouter.ai/api/v1/auth/keys",
            )),
        },
        Preset {
            id: "anthropic",
            name: "Anthropic (Claude)",
            base_url: "https://api.anthropic.com/v1",
            protocol: Protocol::Anthropic,
            key_env: "ANTHROPIC_API_KEY",
            default_model: "claude-sonnet-4-5",
            key_hint: "sk-ant-…",
            oauth: None,
        },
        Preset {
            id: "openai",
            name: "OpenAI",
            base_url: "https://api.openai.com/v1",
            protocol: Protocol::OpenAi,
            key_env: "OPENAI_API_KEY",
            default_model: "gpt-4o-mini",
            key_hint: "sk-…",
            oauth: None,
        },
        Preset {
            id: "google",
            name: "Google Gemini",
            base_url: "https://generativelanguage.googleapis.com/v1beta",
            protocol: Protocol::Gemini,
            key_env: "GEMINI_API_KEY",
            default_model: "gemini-2.0-flash",
            key_hint: "AIza…",
            oauth: None,
        },
        Preset {
            id: "deepseek",
            name: "DeepSeek",
            base_url: "https://api.deepseek.com/v1",
            protocol: Protocol::OpenAi,
            key_env: "DEEPSEEK_API_KEY",
            default_model: "deepseek-chat",
            key_hint: "sk-…",
            oauth: None,
        },
        Preset {
            id: "groq",
            name: "Groq",
            base_url: "https://api.groq.com/openai/v1",
            protocol: Protocol::OpenAi,
            key_env: "GROQ_API_KEY",
            default_model: "llama-3.3-70b-versatile",
            key_hint: "gsk_…",
            oauth: None,
        },
        Preset {
            id: "xai",
            name: "xAI (Grok)",
            base_url: "https://api.x.ai/v1",
            protocol: Protocol::OpenAi,
            key_env: "XAI_API_KEY",
            default_model: "grok-4",
            key_hint: "xai-…",
            oauth: None,
        },
        Preset {
            id: "mistral",
            name: "Mistral",
            base_url: "https://api.mistral.ai/v1",
            protocol: Protocol::OpenAi,
            key_env: "MISTRAL_API_KEY",
            default_model: "mistral-large-latest",
            key_hint: "…",
            oauth: None,
        },
        Preset {
            id: "together",
            name: "Together AI",
            base_url: "https://api.together.xyz/v1",
            protocol: Protocol::OpenAi,
            key_env: "TOGETHER_API_KEY",
            default_model: "meta-llama/Llama-3.3-70B-Instruct-Turbo",
            key_hint: "…",
            oauth: None,
        },
        Preset {
            id: "ollama",
            name: "Ollama (local)",
            base_url: "http://localhost:11434/v1",
            protocol: Protocol::OpenAi,
            key_env: "OLLAMA_API_KEY",
            default_model: "llama3.1",
            key_hint: "(none needed)",
            oauth: None,
        },
        Preset {
            id: "vllm",
            name: "vLLM (local)",
            base_url: "http://localhost:8000/v1",
            protocol: Protocol::OpenAi,
            key_env: "VLLM_API_KEY",
            default_model: "meta-llama/Llama-3.1-8B-Instruct",
            key_hint: "(none needed)",
            oauth: None,
        },
        Preset {
            id: "lmstudio",
            name: "LM Studio (local)",
            base_url: "http://localhost:1234/v1",
            protocol: Protocol::OpenAi,
            key_env: "LMSTUDIO_API_KEY",
            default_model: "local-model",
            key_hint: "(none needed)",
            oauth: None,
        },
    ]
}

pub fn canonical_preset_id(id: &str) -> String {
    // Accept the ubiquitous `gemini` alias for the google preset.
    if id == "gemini" {
        "google".to_string()
    } else {
        id.to_string()
    }
}

pub fn preset_by_id(id: &str) -> Option<Preset> {
    let wanted = canonical_preset_id(id);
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
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub headers: HashMap<String, String>,
    #[serde(default = "default_client_id")]
    pub client_id: String,
    #[serde(default)]
    pub scope: String,
}
fn default_transport() -> String {
    "stdio".to_string()
}
fn default_true() -> bool {
    true
}
fn default_client_id() -> String {
    "agent0".to_string()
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
            headers: HashMap::new(),
            client_id: default_client_id(),
            scope: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PermissionsConfig {
    #[serde(default)]
    pub deny_tools: Vec<String>,
    #[serde(default)]
    pub confirm_tools: Vec<String>,
    #[serde(default)]
    pub shell_deny: Vec<String>,
    #[serde(default)]
    pub allow_write_outside_workspace: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Profile {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub provider: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub watermark: Option<f64>,
    #[serde(default)]
    pub system_append: String,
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
    #[serde(default)]
    pub permissions: PermissionsConfig,
    #[serde(default)]
    pub profiles: HashMap<String, Profile>,
    #[serde(default)]
    pub model_context_limits: HashMap<String, usize>,
    /// Sandbox confinement for shell/background jobs:
    /// "read-only" | "workspace-write" (default) | "danger-full-access".
    #[serde(default = "default_sandbox_mode")]
    pub sandbox_mode: String,
    /// Reasoning effort hint ("low" | "medium" | "high" | "max").
    #[serde(default = "default_effort")]
    pub effort: String,
    /// Extended reasoning / thinking toggle (`/reasoning`).
    #[serde(default)]
    pub reasoning: bool,
}
fn default_sandbox_mode() -> String {
    "workspace-write".to_string()
}
fn default_effort() -> String {
    "high".to_string()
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
            permissions: PermissionsConfig::default(),
            profiles: HashMap::new(),
            model_context_limits: HashMap::new(),
            sandbox_mode: default_sandbox_mode(),
            effort: default_effort(),
            reasoning: false,
        }
    }
}

impl Config {
    /// Parsed sandbox mode (invalid values fall back to workspace-write).
    pub fn sandbox_mode_parsed(&self) -> crate::sandbox::SandboxMode {
        match self.sandbox_mode.trim() {
            "read-only" => crate::sandbox::SandboxMode::ReadOnly,
            "danger-full-access" => crate::sandbox::SandboxMode::DangerFullAccess,
            _ => crate::sandbox::SandboxMode::WorkspaceWrite,
        }
    }
}

pub fn clamp_watermark(v: f64) -> f64 {
    if v.is_nan() {
        default_watermark()
    } else {
        v.clamp(0.50, 0.95)
    }
}

/// Best-effort 0700 on a state/config directory (unix only).
pub fn make_private_dir(p: &std::path::Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o700));
    }
    #[cfg(not(unix))]
    {
        let _ = p;
    }
}

/// When true, [`elog!`] writes to `$AGENT0_HOME/state/agent0.log`
/// instead of stderr. The TUI sets this for its whole lifetime:
/// background/library code writing to fd 2 while the alternate screen
/// is up corrupts the frame permanently (ratatui diffing never
/// repaints cells it believes are unchanged), e.g. subagent
/// stopped/merge notices and LSP server stderr passthrough.
static STDERR_QUIET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_stderr_quiet(q: bool) {
    STDERR_QUIET.store(q, std::sync::atomic::Ordering::Relaxed);
}

pub fn elog(args: std::fmt::Arguments<'_>) {
    if STDERR_QUIET.load(std::sync::atomic::Ordering::Relaxed) {
        let path = state_dir().join("agent0.log");
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            use std::io::Write as _;
            let _ = writeln!(f, "{args}");
        }
    } else {
        eprintln!("{args}");
    }
}

#[macro_export]
macro_rules! elog {
    ($($t:tt)*) => {
        $crate::config::elog(::std::format_args!($($t)*))
    };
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
        let mut cfg = match std::fs::read_to_string(&p) {
            Ok(s) => serde_json::from_str(&s).unwrap_or_default(),
            Err(_) => Config::default(),
        };
        cfg.watermark = clamp_watermark(cfg.watermark);
        cfg
    }

    pub fn apply_profile(&mut self, name: &str) -> std::result::Result<(), anyhow::Error> {
        let profile = self
            .profiles
            .get(name)
            .cloned()
            .ok_or_else(|| anyhow!("unknown profile '{name}'"))?;
        let provider = self
            .providers
            .iter()
            .find(|p| p.id == profile.provider || p.id == canonical_preset_id(&profile.provider))
            .cloned()
            .ok_or_else(|| {
                anyhow!(
                    "profile '{name}' provider '{}' is not configured",
                    profile.provider
                )
            })?;
        self.active_provider = provider.id.clone();
        if !profile.model.is_empty() {
            self.active_model = profile.model.clone();
        } else {
            self.active_model = provider.model.clone();
        }
        if let Some(w) = profile.watermark {
            self.watermark = clamp_watermark(w);
        }
        Ok(())
    }
    pub fn save(&self) -> Result<()> {
        make_private_dir(&state_dir());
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
        let mut clamped = self.clone();
        clamped.watermark = clamp_watermark(clamped.watermark);
        let body = serde_json::to_string_pretty(&clamped)?;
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

/// Pricing classification reported by a model catalogue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PriceKind {
    #[default]
    Unknown,
    Fixed,
    Free,
    Dynamic,
}

/// Provider-agnostic model catalogue entry used by the model picker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
    pub provider: String,
    #[serde(default)]
    pub context_length: Option<u64>,
    #[serde(default)]
    pub max_output: Option<u64>,
    #[serde(default)]
    pub prompt_price: Option<f64>,
    #[serde(default)]
    pub completion_price: Option<f64>,
    #[serde(default)]
    pub price_kind: PriceKind,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub deprecated: bool,
}

fn normalize_model_id(raw: &str) -> String {
    let trimmed = raw.trim();
    trimmed
        .strip_prefix("models/")
        .unwrap_or(trimmed)
        .trim()
        .to_string()
}

fn positive_u64(v: &serde_json::Value) -> Option<u64> {
    if let Some(n) = v.as_u64() {
        return (n > 0).then_some(n);
    }
    v.as_f64()
        .filter(|f| f.is_finite() && *f > 0.0)
        .map(|f| f as u64)
}

fn parse_price_value(v: Option<&serde_json::Value>) -> Option<f64> {
    let v = v?;
    let price = match v {
        serde_json::Value::String(s) => s.trim().parse::<f64>().ok()?,
        other => other.as_f64()?,
    };
    price.is_finite().then_some(price)
}

/// (prompt, completion, kind). Per-million scaling is applied to fixed prices.
fn extract_prices(pricing: Option<&serde_json::Value>) -> (Option<f64>, Option<f64>, PriceKind) {
    let Some(pricing) = pricing else {
        return (None, None, PriceKind::Unknown);
    };
    let prompt = parse_price_value(pricing.get("prompt"));
    let completion = parse_price_value(pricing.get("completion"));
    let present: Vec<f64> = [prompt, completion].into_iter().flatten().collect();
    if present.is_empty() {
        (None, None, PriceKind::Unknown)
    } else if present.iter().any(|p| *p < 0.0) {
        (None, None, PriceKind::Dynamic)
    } else if present.iter().all(|p| *p == 0.0) {
        (None, None, PriceKind::Free)
    } else {
        let scale = |v: Option<f64>| v.map(|p| p * 1_000_000.0);
        (scale(prompt), scale(completion), PriceKind::Fixed)
    }
}

const VARIANT_SUFFIXES: [&str; 4] = [":free", ":batch", ":thinking", ":extended"];

/// Capitalize the first character of each whitespace-separated word; keep the rest.
fn title_words(s: &str) -> String {
    s.split_whitespace()
        .map(|w| {
            let mut chars = w.chars();
            match chars.next() {
                Some(c) => c.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn prettify_id(id: &str) -> String {
    let mut segment = id.rsplit('/').next().unwrap_or(id).trim();
    for suffix in VARIANT_SUFFIXES {
        if let Some(stripped) = segment.strip_suffix(suffix) {
            segment = stripped;
            break;
        }
    }
    let cleaned: String = segment
        .chars()
        .filter(|c| *c != '~')
        .map(|c| if c == '-' || c == '_' { ' ' } else { c })
        .collect();
    title_words(&cleaned)
}

fn provider_from_id(id: &str) -> String {
    let known = |prefix: &str| -> Option<&'static str> {
        match prefix {
            "openai" => Some("OpenAI"),
            "anthropic" => Some("Anthropic"),
            "google" | "google-ai" | "googleai" => Some("Google"),
            "x-ai" | "xai" => Some("xAI"),
            "meta-llama" | "meta" => Some("Meta"),
            "mistralai" | "mistral" => Some("Mistral"),
            "deepseek" => Some("DeepSeek"),
            "qwen" => Some("Qwen"),
            "alibaba" => Some("Alibaba"),
            "cohere" => Some("Cohere"),
            "nvidia" => Some("NVIDIA"),
            "perplexity" => Some("Perplexity"),
            "fireworks" => Some("Fireworks"),
            "together" => Some("Together"),
            "groq" => Some("Groq"),
            "ollama" => Some("Ollama"),
            "azure" => Some("Azure"),
            "amazon" | "bedrock" => Some("Amazon"),
            "moonshot" | "moonshotai" => Some("Moonshot"),
            _ => None,
        }
    };
    if let Some((prefix, _)) = id.split_once('/') {
        let prefix = prefix.trim();
        return known(prefix)
            .map(str::to_string)
            .unwrap_or_else(|| prettify_id(prefix));
    }
    let lower = id.to_ascii_lowercase();
    if lower.starts_with("claude-") {
        "Anthropic".to_string()
    } else if lower.starts_with("gemini-") {
        "Google".to_string()
    } else if lower.starts_with("gpt-") {
        "OpenAI".to_string()
    } else if lower.starts_with("deepseek-") {
        "DeepSeek".to_string()
    } else {
        "Local/Custom".to_string()
    }
}

fn model_info_from(id: String, m: &serde_json::Value) -> ModelInfo {
    // displayName/display_name win over the generic `name` (Gemini uses
    // `name` for the raw model id, OpenRouter uses it for the human label).
    let name = m
        .get("displayName")
        .and_then(|v| v.as_str())
        .or_else(|| m.get("display_name").and_then(|v| v.as_str()))
        .or_else(|| m.get("name").and_then(|v| v.as_str()))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| prettify_id(&id));

    let context_length = m
        .get("context_length")
        .and_then(positive_u64)
        .or_else(|| {
            m.get("top_provider")
                .and_then(|t| t.get("context_length"))
                .and_then(positive_u64)
        })
        .or_else(|| m.get("max_input_tokens").and_then(positive_u64))
        .or_else(|| m.get("inputTokenLimit").and_then(positive_u64));

    let max_output = m
        .get("top_provider")
        .and_then(|t| t.get("max_completion_tokens"))
        .and_then(positive_u64)
        .or_else(|| m.get("max_tokens").and_then(positive_u64))
        .or_else(|| m.get("outputTokenLimit").and_then(positive_u64));

    let (prompt_price, completion_price, price_kind) = extract_prices(m.get("pricing"));

    let description = m
        .get("description")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .chars()
        .take(200)
        .collect();

    let lifecycle_deprecated = m
        .get("lifecycle")
        .and_then(|v| v.as_str())
        .map(|l| l != "active")
        .unwrap_or(false);
    let dated_deprecated = ["expiration_date", "deprecated_at"]
        .iter()
        .any(|k| m.get(*k).map(|v| !v.is_null()).unwrap_or(false));
    let explicit_deprecated = m
        .get("deprecated")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let provider = provider_from_id(&id);
    ModelInfo {
        id,
        name,
        provider,
        context_length,
        max_output,
        prompt_price,
        completion_price,
        price_kind,
        description,
        deprecated: lifecycle_deprecated || dated_deprecated || explicit_deprecated,
    }
}

/// Parse a models-list JSON body into provider-agnostic model entries. Pure — unit-tested.
pub fn parse_models_info(body: &serde_json::Value) -> Vec<ModelInfo> {
    let mut entries: Vec<(String, &serde_json::Value)> = Vec::new();
    if let Some(arr) = body.get("data").and_then(|v| v.as_array()) {
        for m in arr {
            if let Some(id) = m.get("id").and_then(|v| v.as_str()) {
                entries.push((normalize_model_id(id), m));
            }
        }
    }
    if let Some(arr) = body.get("models").and_then(|v| v.as_array()) {
        for m in arr {
            let raw = m
                .get("id")
                .and_then(|v| v.as_str())
                .or_else(|| m.get("name").and_then(|v| v.as_str()));
            if let Some(id) = raw {
                entries.push((normalize_model_id(id), m));
            }
        }
    }
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for (id, m) in entries {
        if id.is_empty() || !seen.insert(id.clone()) {
            continue;
        }
        out.push(model_info_from(id, m));
    }
    out
}

/// Parse a models-list JSON body from any protocol into bare model ids. Pure — unit-tested.
pub fn parse_models_body(body: &serde_json::Value) -> Vec<String> {
    parse_models_info(body).into_iter().map(|m| m.id).collect()
}

fn apply_discovery_headers(
    mut req: reqwest::RequestBuilder,
    prov: &ProviderConfig,
) -> reqwest::RequestBuilder {
    for (k, v) in &prov.headers {
        req = req.header(k, v);
    }
    if prov.id == "openrouter" {
        req = req
            .header("HTTP-Referer", "https://github.com/exec-architect0/agent0")
            .header("X-Title", "agent0");
    }
    req
}

/// Shared HTTP fetch for both discovery variants. Same URLs, headers, timeout
/// and error strings as the original `discover_models`.
async fn fetch_models_body(prov: &ProviderConfig) -> Result<serde_json::Value> {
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
            (u, r)
        }
    };
    let req = apply_discovery_headers(req, prov);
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
    Ok(v)
}

pub async fn discover_models(prov: &ProviderConfig) -> Result<Vec<String>> {
    let v = fetch_models_body(prov).await?;
    let models = parse_models_body(&v);
    if models.is_empty() {
        return Err(anyhow!("model discovery returned no models"));
    }
    Ok(models)
}

/// Same discovery request as `discover_models`, retaining rich catalogue metadata.
pub async fn discover_models_info(prov: &ProviderConfig) -> Result<Vec<ModelInfo>> {
    let v = fetch_models_body(prov).await?;
    let models = parse_models_info(&v);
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
    #[test]
    fn mcp_enabled_defaults_true_and_client_id() {
        let v: McpServerConfig = serde_json::from_str(r#"{"name":"x"}"#).unwrap();
        assert!(v.enabled);
        assert_eq!(v.client_id, "agent0");
        assert!(v.headers.is_empty());
        let v2: McpServerConfig = serde_json::from_str(r#"{"name":"x","enabled":false}"#).unwrap();
        assert!(!v2.enabled);
    }
    #[test]
    fn canonical_and_profile_apply() {
        assert_eq!(canonical_preset_id("gemini"), "google");
        assert_eq!(canonical_preset_id("openai"), "openai");
        let mut c = Config::default();
        let p = preset_by_id("deepseek").unwrap().to_provider(
            "sk-t".into(),
            String::new(),
            String::new(),
        );
        c.upsert_provider(p);
        c.profiles.insert(
            "home".into(),
            Profile {
                name: "home".into(),
                provider: "deepseek".into(),
                model: "deepseek-reasoner".into(),
                watermark: Some(1.5),
                system_append: String::new(),
            },
        );
        c.apply_profile("home").unwrap();
        assert_eq!(c.active_provider, "deepseek");
        assert_eq!(c.active_model, "deepseek-reasoner");
        assert_eq!(c.watermark, 0.95);
        assert!(c.apply_profile("nope").is_err());
        c.profiles.insert(
            "bad".into(),
            Profile {
                provider: "missing".into(),
                ..Default::default()
            },
        );
        assert!(c.apply_profile("bad").is_err());
        assert_eq!(clamp_watermark(0.1), 0.50);
        assert_eq!(clamp_watermark(f64::NAN), default_watermark());
    }
    #[test]
    fn parse_models_info_openrouter_metadata() {
        let long = "x".repeat(250);
        let v = serde_json::json!({"data":[
            {
                "id": "openai/gpt-4o-mini:free",
                "name": "OpenAI: GPT-4o mini",
                "context_length": 128000,
                "top_provider": {"context_length": 100000, "max_completion_tokens": 16384},
                "pricing": {"prompt": "0", "completion": "0"},
                "description": long
            },
            {
                "id": "deepseek/deepseek-chat",
                "name": "DeepSeek V3",
                "pricing": {"prompt": 0.0000025, "completion": 0.00001}
            },
            {
                "id": "openrouter/quasar-alpha",
                "name": "Quasar Alpha",
                "pricing": {"prompt": "-1", "completion": "-1"}
            }
        ]});
        let info = parse_models_info(&v);
        assert_eq!(info.len(), 3);
        assert_eq!(info[0].id, "openai/gpt-4o-mini:free");
        assert_eq!(info[0].name, "OpenAI: GPT-4o mini");
        assert_eq!(info[0].provider, "OpenAI");
        assert_eq!(info[0].context_length, Some(128000));
        assert_eq!(info[0].max_output, Some(16384));
        assert_eq!(info[0].price_kind, PriceKind::Free);
        assert_eq!(info[0].prompt_price, None);
        assert!(!info[0].deprecated);
        assert_eq!(info[0].description.chars().count(), 200);
        assert_eq!(info[1].price_kind, PriceKind::Fixed);
        assert!((info[1].prompt_price.unwrap() - 2.5).abs() < 1e-9);
        assert!((info[1].completion_price.unwrap() - 10.0).abs() < 1e-9);
        assert_eq!(info[2].price_kind, PriceKind::Dynamic);
        assert_eq!(info[2].prompt_price, None);
        assert_eq!(info[2].completion_price, None);
    }
    #[test]
    fn parse_models_info_anthropic() {
        let v = serde_json::json!({"data":[
            {"id":"claude-sonnet-4-5","display_name":"Claude Sonnet 4.5","max_input_tokens":0,"max_tokens":16384,"lifecycle":"active"},
            {"id":"claude-2","display_name":"Claude 2","max_input_tokens":100000,"max_tokens":4096,"lifecycle":"deprecated"}
        ]});
        let info = parse_models_info(&v);
        assert_eq!(info[0].name, "Claude Sonnet 4.5");
        assert_eq!(info[0].provider, "Anthropic");
        assert_eq!(info[0].context_length, None);
        assert_eq!(info[0].max_output, Some(16384));
        assert!(!info[0].deprecated);
        assert!(info[1].deprecated);
        assert_eq!(info[1].context_length, Some(100000));
    }
    #[test]
    fn parse_models_info_gemini() {
        let v = serde_json::json!({"models":[
            {"name":"models/gemini-2.0-flash","displayName":"Gemini 2.0 Flash","inputTokenLimit":1048576,"outputTokenLimit":8192}
        ]});
        let info = parse_models_info(&v);
        assert_eq!(info[0].id, "gemini-2.0-flash");
        assert_eq!(info[0].name, "Gemini 2.0 Flash");
        assert_eq!(info[0].provider, "Google");
        assert_eq!(info[0].context_length, Some(1048576));
        assert_eq!(info[0].max_output, Some(8192));
    }
    #[test]
    fn parse_models_info_minimal_dedup_and_variants() {
        let v = serde_json::json!({"data":[
            {"id":"gpt-4o-mini"},
            {"id":"gpt-4o-mini"},
            {"id":"meta-llama/Llama-3.3-70B-Instruct-Turbo:free"},
            {"id":"my-local-model"}
        ]});
        let info = parse_models_info(&v);
        assert_eq!(info.len(), 3);
        assert_eq!(info[0].name, "Gpt 4o Mini");
        assert_eq!(info[0].provider, "OpenAI");
        assert_eq!(info[0].price_kind, PriceKind::Unknown);
        assert!(info[0].description.is_empty());
        assert_eq!(info[1].name, "Llama 3.3 70B Instruct Turbo");
        assert_eq!(info[1].provider, "Meta");
        assert_eq!(info[2].name, "My Local Model");
        assert_eq!(info[2].provider, "Local/Custom");
    }
    #[test]
    fn config_effort_and_reasoning_defaults() {
        let c: Config = serde_json::from_str("{}").unwrap();
        assert_eq!(c.effort, "high");
        assert!(!c.reasoning);
        assert_eq!(Config::default().effort, "high");
    }
}
