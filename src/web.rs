//! Web search/fetch seam (dsh `ctx.web` + tool-web).
//!
//! Search tries keyed providers in order (Brave, Tavily, DeepSeek) and
//! always falls back to keyless DuckDuckGo HTML. Fetch is capped, http(s)
//! only, and HTML is reduced to readable text by the pure [`html_to_text`].
//!
//! Note on [`SearchProvider`]: an `async fn` in a trait is not
//! dyn-compatible on stable Rust, so `search` returns a pinned boxed
//! future — call sites simply `.await` it exactly like an async fn.

use crate::agent::Runner;
use crate::config::truncate;
use crate::provider::{ToolCall, ToolDef};
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::future::Future;
use std::pin::Pin;
use std::sync::OnceLock;
use std::time::Duration;

pub const REASON_TOOLS: &[&str] = &["web_search", "web_fetch"];

/// Maximum response body bytes retained by [`web_fetch`].
pub const FETCH_CAP_BYTES: usize = 2_000_000;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SearchHit {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

pub trait SearchProvider: Send + Sync {
    fn name(&self) -> &str;
    fn search<'a>(
        &'a self,
        query: &'a str,
        max: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<SearchHit>, String>> + Send + 'a>>;
}

// ---------------- Providers ----------------

pub struct BraveProvider {
    api_key: String,
}

impl BraveProvider {
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: api_key.into(),
        }
    }
    pub fn from_env() -> Option<Self> {
        env_key("BRAVE_API_KEY").map(Self::new)
    }
}

pub struct TavilyProvider {
    api_key: String,
}

impl TavilyProvider {
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: api_key.into(),
        }
    }
    pub fn from_env() -> Option<Self> {
        env_key("TAVILY_API_KEY").map(Self::new)
    }
}

/// Best-effort DeepSeek search: only constructed when `DEEPSEEK_API_KEY` is
/// set. The endpoint/shape is tolerated flexibly (results/data arrays);
/// any HTTP or parse error is returned as `Err` for the next provider.
pub struct DeepSeekProvider {
    api_key: String,
}

impl DeepSeekProvider {
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: api_key.into(),
        }
    }
    pub fn from_env() -> Option<Self> {
        env_key("DEEPSEEK_API_KEY").map(Self::new)
    }
}

/// Keyless DuckDuckGo HTML fallback.
pub struct DdgrProvider;

fn env_key(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn search_client() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .user_agent("agent0/0.1")
        .build()
        .map_err(|e| format!("build http client: {e}"))
}

async fn response_json(resp: reqwest::Response) -> Result<Value, String> {
    let status = resp.status();
    let text = resp
        .text()
        .await
        .map_err(|e| format!("read response body: {e}"))?;
    if !status.is_success() {
        return Err(format!("HTTP {status}: {}", truncate(&text, 600)));
    }
    serde_json::from_str(&text).map_err(|e| format!("parse JSON response: {e}"))
}

async fn brave_search(api_key: &str, query: &str, max: usize) -> Result<Vec<SearchHit>, String> {
    let count = max.clamp(1, 20).to_string();
    let resp = search_client()?
        .get("https://api.search.brave.com/res/v1/web/search")
        .query(&[("q", query), ("count", count.as_str())])
        .header("X-Subscription-Token", api_key)
        .header("Accept", "application/json")
        .send()
        .await
        .map_err(|e| format!("Brave search request failed: {e}"))?;
    let v = response_json(resp)
        .await
        .map_err(|e| format!("Brave search: {e}"))?;
    Ok(parse_brave_body(&v))
}

async fn tavily_search(api_key: &str, query: &str, max: usize) -> Result<Vec<SearchHit>, String> {
    let resp = search_client()?
        .post("https://api.tavily.com/search")
        .bearer_auth(api_key)
        .json(&json!({"query": query, "max_results": max, "search_depth": "basic", "include_answer": false}))
        .send()
        .await
        .map_err(|e| format!("Tavily search request failed: {e}"))?;
    let v = response_json(resp)
        .await
        .map_err(|e| format!("Tavily search: {e}"))?;
    Ok(parse_tavily_body(&v))
}

async fn deepseek_search(api_key: &str, query: &str, max: usize) -> Result<Vec<SearchHit>, String> {
    let resp = search_client()?
        .post("https://api.deepseek.com/v1/search")
        .bearer_auth(api_key)
        .json(&json!({"query": query, "max_results": max}))
        .send()
        .await
        .map_err(|e| format!("DeepSeek search request failed: {e}"))?;
    let v = response_json(resp)
        .await
        .map_err(|e| format!("DeepSeek search (best-effort): {e}"))?;
    Ok(parse_deepseek_body(&v))
}

async fn ddg_search(query: &str, max: usize) -> Result<Vec<SearchHit>, String> {
    let resp = search_client()?
        .get("https://html.duckduckgo.com/html/")
        .query(&[("q", query)])
        .header("User-Agent", "Mozilla/5.0 (compatible; agent0/0.1)")
        .send()
        .await
        .map_err(|e| format!("DuckDuckGo search request failed: {e}"))?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .map_err(|e| format!("read DuckDuckGo response: {e}"))?;
    if !status.is_success() {
        return Err(format!(
            "DuckDuckGo search: HTTP {status}: {}",
            truncate(&text, 600)
        ));
    }
    let mut hits = parse_ddg_html(&text);
    if max > 0 {
        hits.truncate(max);
    }
    Ok(hits)
}

impl SearchProvider for BraveProvider {
    fn name(&self) -> &str {
        "brave"
    }
    fn search<'a>(
        &'a self,
        query: &'a str,
        max: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<SearchHit>, String>> + Send + 'a>> {
        Box::pin(async move { brave_search(&self.api_key, query, max).await })
    }
}

impl SearchProvider for TavilyProvider {
    fn name(&self) -> &str {
        "tavily"
    }
    fn search<'a>(
        &'a self,
        query: &'a str,
        max: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<SearchHit>, String>> + Send + 'a>> {
        Box::pin(async move { tavily_search(&self.api_key, query, max).await })
    }
}

impl SearchProvider for DeepSeekProvider {
    fn name(&self) -> &str {
        "deepseek"
    }
    fn search<'a>(
        &'a self,
        query: &'a str,
        max: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<SearchHit>, String>> + Send + 'a>> {
        Box::pin(async move { deepseek_search(&self.api_key, query, max).await })
    }
}

impl SearchProvider for DdgrProvider {
    fn name(&self) -> &str {
        "ddgr"
    }
    fn search<'a>(
        &'a self,
        query: &'a str,
        max: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<SearchHit>, String>> + Send + 'a>> {
        Box::pin(async move { ddg_search(query, max).await })
    }
}

/// Providers in fallback order: Brave, Tavily, DeepSeek (keyed ones only),
/// then the keyless DuckDuckGo provider (always present).
pub fn search_providers() -> Vec<Box<dyn SearchProvider>> {
    let mut out: Vec<Box<dyn SearchProvider>> = Vec::new();
    if let Some(p) = BraveProvider::from_env() {
        out.push(Box::new(p));
    }
    if let Some(p) = TavilyProvider::from_env() {
        out.push(Box::new(p));
    }
    if let Some(p) = DeepSeekProvider::from_env() {
        out.push(Box::new(p));
    }
    out.push(Box::new(DdgrProvider));
    out
}

// ---------------- JSON result parsing (pure) ----------------

fn pick_str<'v>(v: &'v Value, keys: &[&str]) -> Option<&'v str> {
    for k in keys {
        if let Some(s) = v.get(*k).and_then(|x| x.as_str()) {
            if !s.trim().is_empty() {
                return Some(s);
            }
        }
    }
    None
}

fn hit_from_value(v: &Value) -> Option<SearchHit> {
    let title = pick_str(v, &["title", "name"])
        .unwrap_or("")
        .trim()
        .to_string();
    let url = pick_str(v, &["url", "link", "href"])
        .unwrap_or("")
        .trim()
        .to_string();
    let snippet = pick_str(
        v,
        &["snippet", "description", "content", "abstract", "text"],
    )
    .unwrap_or("")
    .trim()
    .to_string();
    if title.is_empty() && url.is_empty() {
        None
    } else {
        Some(SearchHit {
            title,
            url,
            snippet,
        })
    }
}

fn hits_from_array(arr: &[Value]) -> Vec<SearchHit> {
    arr.iter().filter_map(hit_from_value).collect()
}

pub fn parse_brave_body(v: &Value) -> Vec<SearchHit> {
    match v
        .get("web")
        .and_then(|w| w.get("results"))
        .and_then(|r| r.as_array())
    {
        Some(arr) => hits_from_array(arr),
        None => Vec::new(),
    }
}

pub fn parse_tavily_body(v: &Value) -> Vec<SearchHit> {
    match v.get("results").and_then(|r| r.as_array()) {
        Some(arr) => hits_from_array(arr),
        None => Vec::new(),
    }
}

/// Flexible DeepSeek parsing: top-level array, `results`, `data` array,
/// `data.results`/`data.items`, or `items` — first non-empty wins.
pub fn parse_deepseek_body(v: &Value) -> Vec<SearchHit> {
    if let Some(arr) = v.as_array() {
        return hits_from_array(arr);
    }
    let data = v.get("data");
    let candidates: [Option<&Vec<Value>>; 4] = [
        v.get("results").and_then(|x| x.as_array()),
        data.and_then(|d| d.get("results"))
            .and_then(|x| x.as_array()),
        data.and_then(|x| x.as_array()),
        v.get("items").and_then(|x| x.as_array()),
    ];
    for candidate in candidates {
        if let Some(arr) = candidate {
            let hits = hits_from_array(arr);
            if !hits.is_empty() {
                return hits;
            }
        }
    }
    Vec::new()
}

/// Format hits as `- title\n  url\n  snippet` blocks (pure; tested).
pub fn format_hits(hits: &[SearchHit]) -> String {
    let mut blocks = Vec::with_capacity(hits.len());
    for hit in hits {
        let trimmed_title = hit.title.trim();
        let title = if trimmed_title.is_empty() {
            "(untitled)"
        } else {
            trimmed_title
        };
        let mut block = if hit.url.trim().is_empty() {
            format!("- {title}")
        } else {
            format!("- {title}\n  {}", hit.url.trim())
        };
        let snippet = hit.snippet.trim();
        if !snippet.is_empty() {
            block.push_str(&format!("\n  {snippet}"));
        }
        blocks.push(block);
    }
    blocks.join("\n")
}

/// Try each provider in order; the first non-empty `Ok` wins. All
/// providers failing yields one `Err` joining each provider's error.
pub async fn web_search(query: &str, max: usize) -> Result<String, String> {
    let query = query.trim();
    if query.is_empty() {
        return Err("web_search: empty query".to_string());
    }
    let max = max.clamp(1, 20);
    let providers = search_providers();
    let mut errors: Vec<String> = Vec::new();
    for provider in &providers {
        match provider.search(query, max).await {
            Ok(hits) if !hits.is_empty() => return Ok(format_hits(&hits)),
            Ok(_) => errors.push(format!("{}: no results", provider.name())),
            Err(e) => errors.push(format!("{}: {e}", provider.name())),
        }
    }
    Err(format!(
        "web search failed for {query:?}: {}",
        errors.join("; ")
    ))
}

// ---------------- Fetch ----------------

/// Fetch an http(s) URL (30s timeout, max 5 redirects, 2MB body cap).
/// HTML is converted with [`html_to_text`]; the final URL is prefixed when
/// a redirect changed it.
pub async fn web_fetch(url: &str) -> Result<String, String> {
    let url = url.trim();
    let lower = url.to_lowercase();
    if !(lower.starts_with("http://") || lower.starts_with("https://")) {
        return Err(format!(
            "web_fetch: only http(s) URLs allowed: {}",
            truncate(url, 200)
        ));
    }
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .redirect(reqwest::redirect::Policy::limited(5))
        .user_agent("agent0/0.1")
        .build()
        .map_err(|e| format!("build http client: {e}"))?;
    let resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| format!("GET {url}: {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err(format!(
            "HTTP {status} fetching {url}: {}",
            truncate(&text, 600)
        ));
    }
    let final_url = resp.url().to_string();
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .map(|v| v.to_str().unwrap_or_default().to_lowercase())
        .unwrap_or_default();

    let mut buf: Vec<u8> = Vec::new();
    let mut truncated = false;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| format!("read {url}: {e}"))?;
        if chunk.is_empty() {
            continue;
        }
        if buf.len() >= FETCH_CAP_BYTES {
            truncated = true;
            break;
        }
        let remaining = FETCH_CAP_BYTES - buf.len();
        if chunk.len() > remaining {
            buf.extend_from_slice(&chunk[..remaining]);
            truncated = true;
            break;
        }
        buf.extend_from_slice(&chunk);
    }
    let raw = String::from_utf8_lossy(&buf).into_owned();
    let is_html = content_type.contains("text/html")
        || content_type.contains("application/xhtml")
        || is_probably_html(&raw);
    let mut text = if is_html { html_to_text(&raw) } else { raw };
    if truncated {
        text.push_str(&format!("\n…[truncated at {FETCH_CAP_BYTES} bytes]"));
    }
    if final_url != url {
        Ok(format!("URL: {final_url}\n\n{text}"))
    } else {
        Ok(text)
    }
}

fn is_probably_html(raw: &str) -> bool {
    let head: String = raw.chars().take(4096).collect::<String>().to_lowercase();
    head.trim_start().starts_with('<') || head.contains("<html")
}

// ---------------- HTML -> text (pure) ----------------

fn script_re() -> &'static regex::Regex {
    static RE: OnceLock<regex::Regex> = OnceLock::new();
    RE.get_or_init(|| {
        regex::Regex::new(r"(?is)<script\b[^>]*>.*?</script\s*>").expect("valid script regex")
    })
}
fn style_re() -> &'static regex::Regex {
    static RE: OnceLock<regex::Regex> = OnceLock::new();
    RE.get_or_init(|| {
        regex::Regex::new(r"(?is)<style\b[^>]*>.*?</style\s*>").expect("valid style regex")
    })
}
fn comment_re() -> &'static regex::Regex {
    static RE: OnceLock<regex::Regex> = OnceLock::new();
    RE.get_or_init(|| regex::Regex::new(r"(?s)<!--.*?-->").expect("valid comment regex"))
}
fn block_re() -> &'static regex::Regex {
    static RE: OnceLock<regex::Regex> = OnceLock::new();
    RE.get_or_init(|| {
        regex::Regex::new(
            r"(?i)</?(?:br|p|div|li|tr|h[1-6]|section|article|header|footer|main|ul|ol|table|blockquote)\b[^>]*>",
        )
        .expect("valid block-tag regex")
    })
}
fn tag_re() -> &'static regex::Regex {
    static RE: OnceLock<regex::Regex> = OnceLock::new();
    RE.get_or_init(|| regex::Regex::new(r"<[^>]+>").expect("valid tag regex"))
}
fn anchor_re() -> &'static regex::Regex {
    static RE: OnceLock<regex::Regex> = OnceLock::new();
    RE.get_or_init(|| {
        regex::Regex::new(r"(?is)<a\b([^>]*)>(.*?)</a\s*>").expect("valid anchor regex")
    })
}
fn snippet_open_re() -> &'static regex::Regex {
    static RE: OnceLock<regex::Regex> = OnceLock::new();
    RE.get_or_init(|| {
        regex::Regex::new(
            r#"(?is)<([a-z][a-z0-9]*)\b[^>]*\bclass\s*=\s*(?:"[^"]*result__snippet[^"]*"|'[^']*result__snippet[^']*')[^>]*>"#,
        )
        .expect("valid snippet-open regex")
    })
}

fn regex_replace(re: &regex::Regex, text: &str, replacement: &str) -> String {
    re.replace_all(text, replacement).into_owned()
}

/// Decode the common HTML entities (`&amp; &lt; &gt; &quot; &#39; &nbsp;`
/// plus numeric `&#NN;`/`&#xNN;`) in one pass. Unknown entities pass through.
pub fn decode_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(idx) = rest.find('&') {
        out.push_str(&rest[..idx]);
        let after = &rest[idx + 1..];
        let Some(semi_rel) = after.find(';') else {
            out.push('&');
            rest = after;
            continue;
        };
        if semi_rel == 0 || semi_rel > 12 {
            out.push('&');
            rest = after;
            continue;
        }
        let ent = &after[..semi_rel];
        match ent {
            "amp" => out.push('&'),
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            "nbsp" => out.push(' '),
            _ if ent.starts_with('#') => {
                let digits = &ent[1..];
                let parsed = if let Some(hex) = digits
                    .strip_prefix('x')
                    .or_else(|| digits.strip_prefix('X'))
                {
                    u32::from_str_radix(hex, 16).ok()
                } else {
                    digits.parse::<u32>().ok()
                };
                match parsed.and_then(char::from_u32) {
                    Some(c) if c != '\0' => out.push(c),
                    _ => out.push(' '),
                }
            }
            _ => {
                out.push('&');
                out.push_str(ent);
                out.push(';');
            }
        }
        rest = &after[semi_rel + 1..];
    }
    out.push_str(rest);
    out
}

/// Strip tags to a single inline line (entities decoded, whitespace collapsed).
fn strip_tags_inline(s: &str) -> String {
    let no_tags = regex_replace(tag_re(), s, " ");
    decode_entities(&no_tags)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Pure HTML-to-text: drop script/style/comment blocks, turn block tags
/// into newlines and other tags into spaces, decode entities, then
/// collapse per-line whitespace and blank lines.
pub fn html_to_text(html: &str) -> String {
    let mut s = regex_replace(comment_re(), html, " ");
    s = regex_replace(script_re(), &s, " ");
    s = regex_replace(style_re(), &s, " ");
    s = regex_replace(block_re(), &s, "\n");
    s = regex_replace(tag_re(), &s, " ");
    let decoded = decode_entities(&s);
    decoded
        .lines()
        .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

// ---------------- DuckDuckGo HTML parsing (pure) ----------------

fn extract_attr(attrs: &str, name: &str) -> Option<String> {
    let pattern = format!(
        r#"(?i)\b{}\s*=\s*(?:"([^"]*)"|'([^']*)')"#,
        regex::escape(name)
    );
    let re = regex::Regex::new(&pattern).ok()?;
    let caps = re.captures(attrs)?;
    caps.get(1)
        .or_else(|| caps.get(2))
        .map(|m| m.as_str().to_string())
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn normalize_ddg_href(raw: &str) -> String {
    let href = decode_entities(raw.trim());
    if let Some(idx) = href.find("uddg=") {
        let after = &href[idx + "uddg=".len()..];
        let val = after.split('&').next().unwrap_or(after);
        return percent_decode(val);
    }
    if let Some(rest) = href.strip_prefix("//") {
        return format!("https://{rest}");
    }
    href
}

fn extract_ddg_snippets(html: &str) -> Vec<String> {
    let mut out = Vec::new();
    for cap in snippet_open_re().captures_iter(html) {
        let Some(open) = cap.get(0) else { continue };
        let Some(tag_m) = cap.get(1) else { continue };
        let tag = tag_m.as_str();
        let start = open.end();
        let close_pat = format!(r"(?i)</{}\s*>", regex::escape(tag));
        let Ok(close_re) = regex::Regex::new(&close_pat) else {
            continue;
        };
        if let Some(cm) = close_re.find(&html[start..]) {
            out.push(strip_tags_inline(&html[start..start + cm.start()]));
        }
    }
    out
}

/// Parse DuckDuckGo HTML results (`result__a` links + `result__snippet`
/// text) into hits. Pure; DDG `uddg=` redirect URLs are unwrapped.
pub fn parse_ddg_html(html: &str) -> Vec<SearchHit> {
    let mut results: Vec<(String, String)> = Vec::new();
    for cap in anchor_re().captures_iter(html) {
        let (Some(attrs_m), Some(inner_m)) = (cap.get(1), cap.get(2)) else {
            continue;
        };
        let attrs = attrs_m.as_str();
        let class = extract_attr(attrs, "class").unwrap_or_default();
        if !class.contains("result__a") {
            continue;
        }
        let Some(href_raw) = extract_attr(attrs, "href") else {
            continue;
        };
        let href = normalize_ddg_href(&href_raw);
        if href.is_empty() {
            continue;
        }
        results.push((href, strip_tags_inline(inner_m.as_str())));
    }
    let snippets = extract_ddg_snippets(html);
    results
        .into_iter()
        .enumerate()
        .map(|(i, (url, title))| SearchHit {
            title,
            url,
            snippet: snippets.get(i).cloned().unwrap_or_default(),
        })
        .collect()
}

// ---------------- Tools ----------------

fn reason_prop() -> Value {
    json!({"type":"string","description":"REQUIRED non-empty: brief decision rationale for this call, or \"nan\"/\"none\" to explicitly acknowledge a trivial/routine action. Empty/missing reason is rejected."})
}

fn exec_tool(
    name: &str,
    description: &str,
    mut props: serde_json::Map<String, Value>,
    required: &[&str],
) -> ToolDef {
    props.insert("reason".to_string(), reason_prop());
    let mut req: Vec<Value> = required.iter().map(|r| json!(r)).collect();
    req.push(json!("reason"));
    ToolDef {
        name: name.into(),
        description: description.into(),
        parameters: json!({"type":"object","properties":props,"required":req,"additionalProperties":false}),
    }
}

pub fn tool_definitions() -> Vec<ToolDef> {
    let mut search_props = serde_json::Map::new();
    search_props.insert(
        "query".to_string(),
        json!({"type":"string","description":"Single search query (alternative to queries)"}),
    );
    search_props.insert(
        "queries".to_string(),
        json!({"type":"array","items":{"type":"string"},"description":"Multiple search queries, run fan-out sequentially (alternative to query)"}),
    );
    search_props.insert(
        "max_results".to_string(),
        json!({"type":"integer","description":"Max results per query (default 5, clamped 1..20)"}),
    );

    let mut fetch_props = serde_json::Map::new();
    fetch_props.insert(
        "url".to_string(),
        json!({"type":"string","description":"http(s) URL to fetch"}),
    );

    vec![
        exec_tool(
            "web_search",
            "Search the web. Provide either query (string) or queries (array of strings, fanned out sequentially and joined into sections). Tries Brave/Tavily/DeepSeek when their API keys are set, then keyless DuckDuckGo HTML.",
            search_props,
            &[],
        ),
        exec_tool(
            "web_fetch",
            "Fetch a public http(s) URL and return readable text (HTML stripped to text, body capped at 2MB; final URL prefixed when redirected).",
            fetch_props,
            &["url"],
        ),
    ]
}

fn arg_str(args: &Value, k: &str) -> String {
    args.get(k)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

fn requested_queries(args: &Value) -> Vec<String> {
    if let Some(arr) = args.get("queries").and_then(|v| v.as_array()) {
        let queries: Vec<String> = arr
            .iter()
            .filter_map(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if !queries.is_empty() {
            return queries;
        }
    }
    let q = arg_str(args, "query");
    let q = q.trim().to_string();
    if q.is_empty() {
        Vec::new()
    } else {
        vec![q]
    }
}

fn arg_max_results(args: &Value) -> usize {
    let raw = args
        .get("max_results")
        .and_then(|v| {
            v.as_u64()
                .or_else(|| v.as_i64().filter(|n| *n >= 0).map(|n| n as u64))
        })
        .unwrap_or(5);
    (raw as usize).clamp(1, 20)
}

pub async fn execute(_runner: &Runner, call: &ToolCall) -> Option<String> {
    match call.name.as_str() {
        "web_search" => {
            let queries = requested_queries(&call.arguments);
            if queries.is_empty() {
                return Some(
                    "ERROR: web_search requires `query` (string) or `queries` (array of strings)"
                        .to_string(),
                );
            }
            let max = arg_max_results(&call.arguments);
            let single = queries.len() == 1;
            let mut sections: Vec<String> = Vec::new();
            for q in &queries {
                match web_search(q, max).await {
                    Ok(s) if single => return Some(s),
                    Ok(s) => sections.push(format!("## {q}\n{s}")),
                    Err(e) if single => return Some(format!("ERROR: {e}")),
                    Err(e) => sections.push(format!("## {q}\nERROR: {e}")),
                }
            }
            Some(sections.join("\n\n"))
        }
        "web_fetch" => {
            let url = arg_str(&call.arguments, "url");
            if url.trim().is_empty() {
                return Some("ERROR: web_fetch requires `url`".to_string());
            }
            match web_fetch(&url).await {
                Ok(s) => Some(s),
                Err(e) => Some(format!("ERROR: {e}")),
            }
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn html_to_text_strips_scripts_styles_and_decodes() {
        let html = "<html><head><style>.x{color:red}</style>\
                    <script>alert(1)</script></head><body>\
                    <h1>Hello&nbsp;World</h1>\
                    <p>First &amp; foremost</p>\
                    <p>Second<br>line &quot;q&quot; &#39;a&#39; &lt;tag&gt;</p>\
                    </body></html>";
        let text = html_to_text(html);
        assert!(text.contains("Hello World"), "text: {text}");
        assert!(text.contains("First & foremost"), "text: {text}");
        assert!(text.contains("Second"), "text: {text}");
        assert!(text.contains("line \"q\" 'a' <tag>"), "text: {text}");
        assert!(!text.contains("alert"), "script leaked: {text}");
        assert!(!text.contains("color:red"), "style leaked: {text}");
        assert!(!text.contains("<p>"), "tags leaked: {text}");
    }

    #[test]
    fn html_to_text_plain_collapses_whitespace() {
        assert_eq!(
            html_to_text("hello   world\n\n\nnext\tline"),
            "hello world\nnext line"
        );
        assert_eq!(html_to_text("<p>a</p><p>b</p>"), "a\nb");
    }

    #[test]
    fn decode_entities_cases() {
        assert_eq!(
            decode_entities("&amp; &lt; &gt; &quot; &#39; &nbsp;x"),
            "& < > \" '  x"
        );
        assert_eq!(decode_entities("&#65;&#x42;C"), "ABC");
        assert_eq!(decode_entities("&unknown; &amp"), "&unknown; &amp");
    }

    #[test]
    fn parse_ddg_html_fixture() {
        let html = r##"
        <div class="result">
          <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fdocs&amp;rut=abc123">Example &amp; Docs</a>
          <td class="result__snippet">First <b>snippet</b> &lt;here&gt;</td>
        </div>
        <div class="result">
          <h2><a class="result__a" href="//example.org/page">Second Result</a></h2>
          <a class="result__snippet" href="//example.org/page">Second snippet text</a>
        </div>
        "##;
        let hits = parse_ddg_html(html);
        assert_eq!(hits.len(), 2, "hits: {hits:?}");
        assert_eq!(hits[0].title, "Example & Docs");
        assert_eq!(hits[0].url, "https://example.com/docs");
        assert_eq!(hits[0].snippet, "First snippet <here>");
        assert_eq!(hits[1].title, "Second Result");
        assert_eq!(hits[1].url, "https://example.org/page");
        assert_eq!(hits[1].snippet, "Second snippet text");
    }

    #[test]
    fn format_hits_shape() {
        let hits = vec![
            SearchHit {
                title: "T1".into(),
                url: "https://a.example".into(),
                snippet: "S1".into(),
            },
            SearchHit {
                title: "T2".into(),
                url: "https://b.example".into(),
                snippet: String::new(),
            },
        ];
        assert_eq!(
            format_hits(&hits),
            "- T1\n  https://a.example\n  S1\n- T2\n  https://b.example"
        );
    }

    #[test]
    fn json_body_parsers() {
        let brave = json!({"web":{"results":[{"title":"B","url":"https://b","description":"bd"}]}});
        let hits = parse_brave_body(&brave);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].snippet, "bd");

        let tavily = json!({"results":[{"title":"T","url":"https://t","content":"tc"}]});
        assert_eq!(parse_tavily_body(&tavily)[0].url, "https://t");

        let deep = json!({"data":{"results":[{"title":"D","link":"https://d","abstract":"da"}]}});
        let hits = parse_deepseek_body(&deep);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].url, "https://d");
        assert_eq!(hits[0].snippet, "da");
    }

    #[test]
    fn ddgr_is_always_last_provider() {
        let providers = search_providers();
        assert!(!providers.is_empty());
        assert_eq!(providers.last().map(|p| p.name()), Some("ddgr"));
    }

    #[test]
    fn tool_definitions_cover_reason_tools() {
        let defs = tool_definitions();
        let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(names, REASON_TOOLS.to_vec());
        for def in &defs {
            let req = def
                .parameters
                .get("required")
                .and_then(|r| r.as_array())
                .cloned()
                .unwrap_or_default();
            assert!(
                req.iter().any(|r| r.as_str() == Some("reason")),
                "{} schema missing required reason",
                def.name
            );
        }
    }

    #[test]
    fn spill_locator_format_matches_contract() {
        // Web tool outputs over the size cap are spilled by the dispatcher
        // policy (see crate::spill); the locator shape is part of that contract.
        let dir = std::env::temp_dir().join(format!(
            "agent0-web-spill-test-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        let store = crate::spill::SpillStore::with_root(dir.clone());
        let saved = store.save_text("hits.txt", "x").expect("save");
        assert_eq!(
            saved.locator,
            format!("spill:{} ({} bytes)", saved.path, saved.bytes)
        );
        assert!(saved.locator.starts_with("spill:"));
        assert!(saved.locator.ends_with("bytes)"));
        assert_eq!(store.load(&saved.locator).expect("load"), "x");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
