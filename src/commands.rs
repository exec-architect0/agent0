//! Shared command registry for slash autocomplete and the Ctrl+P palette.
//!
//! Pure data layer: no TUI dependencies, no side effects beyond reading small
//! on-disk slash-template headers in [`all_commands`]. The TUI integrator owns
//! execution — it resolves a token via [`resolve`], ranks candidates via
//! [`filter`], and opens the picker named by [`CommandKind::Picker`].
//!
//! Builtins mirror in-app commands; commands with an existing inline handler
//! are `Inline`, delegating to the model is `ModelTurn`, list-selection
//! commands are `Picker`, and discovered `.md` templates are `Template`.

use std::io::Read;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

/// Coarse grouping used to section the command palette.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandCategory {
    Session,
    ModelProvider,
    Context,
    Agents,
    ToolsSkills,
    Help,
}

/// What the front end should do once a command is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandKind {
    /// Handled directly in the app (status changes, toggles, info views).
    Inline,
    /// Turn the remainder of the line into a model/user message.
    ModelTurn,
    /// Expand an on-disk slash-command template before sending it.
    Template,
    /// Open the corresponding interactive picker.
    Picker(PickerKind),
}

/// Selector opened by a [`CommandKind::Picker`] command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PickerKind {
    Providers,
    Models,
    Effort,
    Cwd,
    Agents,
    Commands,
}

/// One palette/autocomplete candidate.
#[derive(Debug, Clone)]
pub struct CommandEntry {
    /// Stable key; templates use their (interned) file stem.
    pub id: &'static str,
    /// Canonical slash name without the leading `/`.
    pub name: String,
    /// Case-insensitive alternate spellings.
    pub aliases: &'static [&'static str],
    /// Short human-readable explanation shown in the palette.
    pub description: String,
    /// Palette section.
    pub category: CommandCategory,
    /// Short usage hint, e.g. `/model <name>`.
    pub hint: String,
    /// Execution hint for the front end.
    pub kind: CommandKind,
}

impl CommandEntry {
    /// Fuzzy score against `q`; `-1` means no match.
    ///
    /// Tiers, best first: exact name, exact alias, name prefix, alias prefix,
    /// word-start, in-order subsequence of the name, description substring,
    /// in-order subsequence of the description. An empty query matches all
    /// entries with a neutral score of `0`. Leading `/` and surrounding
    /// whitespace on `q` are ignored; matching is case-insensitive.
    pub fn matches(&self, q: &str) -> i32 {
        let q = q.trim().trim_start_matches('/');
        if q.is_empty() {
            return 0;
        }
        let q = q.to_lowercase();
        let name = self.name.to_lowercase();
        let mut best = -1i32;

        if name == q {
            best = best.max(100);
        } else if self.aliases.iter().any(|a| a.eq_ignore_ascii_case(&q)) {
            best = best.max(95);
        }
        if name.starts_with(&q) {
            best = best.max(80);
        }
        if self
            .aliases
            .iter()
            .any(|a| a.to_lowercase().starts_with(&q))
        {
            best = best.max(70);
        }
        if let Some(s) = word_start(&q, &name) {
            best = best.max(s);
        }
        if let Some(s) = subsequence(&q, &name) {
            best = best.max(30 + s.min(20));
        }
        let desc = self.description.to_lowercase();
        if desc.contains(&q) {
            best = best.max(15);
        }
        if let Some(s) = subsequence(&q, &desc) {
            best = best.max(5 + s.min(10));
        }
        best
    }
}

/// Highest score for `needle` beginning at a word boundary of `hay`.
fn word_start(needle: &str, hay: &str) -> Option<i32> {
    if needle.is_empty() {
        return None;
    }
    let mut at_boundary = true;
    for (i, c) in hay.char_indices() {
        if at_boundary && hay[i..].starts_with(needle) {
            return Some(55 - (i as i32).min(20));
        }
        at_boundary = !c.is_alphanumeric();
    }
    None
}

/// In-order character match; contiguous runs score higher than scattered ones.
fn subsequence(needle: &str, hay: &str) -> Option<i32> {
    if needle.is_empty() {
        return Some(0);
    }
    let mut chars = hay.char_indices();
    let mut prev = None;
    let mut score = 0i32;
    for want in needle.chars() {
        let at = chars.by_ref().find(|(_, c)| *c == want).map(|(i, _)| i)?;
        score += 4;
        if let Some(p) = prev {
            let gap = at.saturating_sub(p);
            score += if gap == 1 { 3 } else { -(gap.min(8) as i32) };
        }
        prev = Some(at);
    }
    Some(score)
}

fn entry(
    id: &'static str,
    name: &str,
    aliases: &'static [&'static str],
    description: &str,
    category: CommandCategory,
    hint: &str,
    kind: CommandKind,
) -> CommandEntry {
    CommandEntry {
        id,
        name: name.to_string(),
        aliases,
        description: description.to_string(),
        category,
        hint: hint.to_string(),
        kind,
    }
}

/// Canonical builtin catalog (51 commands).
pub fn builtins() -> Vec<CommandEntry> {
    use self::CommandCategory as Cat;
    use self::CommandKind as Kind;
    use self::PickerKind as Pick;

    vec![
        // Session
        entry(
            "new",
            "new",
            &[],
            "Start a new chat",
            Cat::Session,
            "/new",
            Kind::Inline,
        ),
        entry(
            "clear",
            "clear",
            &["reset"],
            "Clear transcript; notebook is preserved",
            Cat::Session,
            "/clear",
            Kind::Inline,
        ),
        entry(
            "compact",
            "compact",
            &["compress"],
            "Compact context now",
            Cat::Session,
            "/compact",
            Kind::Inline,
        ),
        entry(
            "rename",
            "rename",
            &[],
            "Rename the current chat",
            Cat::Session,
            "/rename <title>",
            Kind::Inline,
        ),
        entry(
            "pin",
            "pin",
            &[],
            "Pin or unpin the current chat",
            Cat::Session,
            "/pin",
            Kind::Inline,
        ),
        entry(
            "archive",
            "archive",
            &[],
            "Archive the current chat",
            Cat::Session,
            "/archive",
            Kind::Inline,
        ),
        entry(
            "status",
            "status",
            &[],
            "Show session and agent status",
            Cat::Session,
            "/status",
            Kind::Inline,
        ),
        entry(
            "resume",
            "resume",
            &[],
            "Resume a previous chat",
            Cat::Session,
            "/resume [id]",
            Kind::Inline,
        ),
        entry(
            "export",
            "export",
            &[],
            "Export the current chat",
            Cat::Session,
            "/export",
            Kind::Inline,
        ),
        entry(
            "rewind",
            "rewind",
            &[],
            "Rewind to an earlier turn",
            Cat::Session,
            "/rewind",
            Kind::Inline,
        ),
        entry(
            "history",
            "history",
            &[],
            "Show chat history",
            Cat::Session,
            "/history",
            Kind::Inline,
        ),
        entry(
            "quit",
            "quit",
            &["exit"],
            "Quit agent0",
            Cat::Session,
            "/quit",
            Kind::Inline,
        ),
        // Model & provider
        entry(
            "models",
            "models",
            &[],
            "Searchable model picker",
            Cat::ModelProvider,
            "/models [query]",
            Kind::Picker(Pick::Models),
        ),
        entry(
            "model",
            "model",
            &[],
            "Open the model picker",
            Cat::ModelProvider,
            "/model",
            Kind::Picker(Pick::Models),
        ),
        entry(
            "provider",
            "provider",
            &["providers"],
            "Select the model provider",
            Cat::ModelProvider,
            "/provider",
            Kind::Picker(Pick::Providers),
        ),
        entry(
            "connect",
            "connect",
            &[],
            "Connect a provider",
            Cat::ModelProvider,
            "/connect",
            Kind::Picker(Pick::Providers),
        ),
        entry(
            "disconnect",
            "disconnect",
            &[],
            "Disconnect the active provider",
            Cat::ModelProvider,
            "/disconnect",
            Kind::Inline,
        ),
        entry(
            "effort",
            "effort",
            &[],
            "Set reasoning effort",
            Cat::ModelProvider,
            "/effort",
            Kind::Picker(Pick::Effort),
        ),
        entry(
            "reasoning",
            "reasoning",
            &[],
            "Toggle extended reasoning",
            Cat::ModelProvider,
            "/reasoning",
            Kind::Inline,
        ),
        entry(
            "context",
            "context",
            &[],
            "Show context window usage",
            Cat::ModelProvider,
            "/context",
            Kind::Inline,
        ),
        // No dedicated Profile picker kind exists; the generic list picker is
        // used so /profile keeps the same interaction shape as /commands.
        entry(
            "profile",
            "profile",
            &[],
            "Show or set permission profile",
            Cat::ModelProvider,
            "/profile",
            Kind::Picker(Pick::Commands),
        ),
        // Context
        entry(
            "btw",
            "btw",
            &[],
            "Side question (not added to history)",
            Cat::Context,
            "/btw <question>",
            Kind::Inline,
        ),
        entry(
            "cd",
            "cd",
            &[],
            "Change working directory",
            Cat::Context,
            "/cd [path]",
            Kind::Picker(Pick::Cwd),
        ),
        entry(
            "debug",
            "debug",
            &[],
            "Toggle debug output",
            Cat::Context,
            "/debug",
            Kind::Inline,
        ),
        entry(
            "doctor",
            "doctor",
            &[],
            "Run environment diagnostics",
            Cat::Context,
            "/doctor",
            Kind::Inline,
        ),
        entry(
            "plan",
            "plan",
            &[],
            "Toggle read-only plan mode",
            Cat::Context,
            "/plan",
            Kind::Inline,
        ),
        entry(
            "goal",
            "goal",
            &[],
            "Show or set the current goal",
            Cat::Context,
            "/goal [text]",
            Kind::Inline,
        ),
        entry(
            "notebook",
            "notebook",
            &[],
            "Show the canonical notebook",
            Cat::Context,
            "/notebook",
            Kind::Inline,
        ),
        entry(
            "raw",
            "raw",
            &[],
            "Show the raw append-only log",
            Cat::Context,
            "/raw",
            Kind::Inline,
        ),
        entry(
            "diff",
            "diff",
            &[],
            "Show the current diff",
            Cat::Context,
            "/diff",
            Kind::Inline,
        ),
        entry(
            "memory",
            "memory",
            &[],
            "Show or manage memory",
            Cat::Context,
            "/memory",
            Kind::Inline,
        ),
        entry(
            "skills",
            "skills",
            &[],
            "List available skills",
            Cat::Context,
            "/skills",
            Kind::Inline,
        ),
        // Agents
        entry(
            "graph",
            "graph",
            &[],
            "Show the agent graph",
            Cat::Agents,
            "/graph",
            Kind::Inline,
        ),
        entry(
            "agents",
            "agents",
            &[],
            "List and manage agents",
            Cat::Agents,
            "/agents",
            Kind::Picker(Pick::Agents),
        ),
        entry(
            "delegate",
            "delegate",
            &[],
            "Delegate a task to an agent",
            Cat::Agents,
            "/delegate <task>",
            Kind::ModelTurn,
        ),
        entry(
            "wake",
            "wake",
            &[],
            "Wake a sleeping agent",
            Cat::Agents,
            "/wake <agent>",
            Kind::Inline,
        ),
        entry(
            "pause",
            "pause",
            &[],
            "Pause an agent",
            Cat::Agents,
            "/pause <agent>",
            Kind::Inline,
        ),
        entry(
            "stop",
            "stop",
            &[],
            "Stop an agent",
            Cat::Agents,
            "/stop <agent>",
            Kind::Inline,
        ),
        entry(
            "tasks",
            "tasks",
            &[],
            "List delegated tasks",
            Cat::Agents,
            "/tasks",
            Kind::Inline,
        ),
        // Tools & skills
        entry(
            "commands",
            "commands",
            &[],
            "List every command",
            Cat::ToolsSkills,
            "/commands [query]",
            Kind::Picker(Pick::Commands),
        ),
        entry(
            "feedback",
            "feedback",
            &[],
            "Send feedback or report an issue",
            Cat::ToolsSkills,
            "/feedback <text>",
            Kind::Inline,
        ),
        entry(
            "mcp",
            "mcp",
            &[],
            "List MCP servers and tools",
            Cat::ToolsSkills,
            "/mcp",
            Kind::Inline,
        ),
        entry(
            "lsp",
            "lsp",
            &[],
            "Show LSP diagnostics",
            Cat::ToolsSkills,
            "/lsp",
            Kind::Inline,
        ),
        entry(
            "plugin",
            "plugin",
            &[],
            "Manage plugins",
            Cat::ToolsSkills,
            "/plugin",
            Kind::Inline,
        ),
        entry(
            "todo",
            "todo",
            &[],
            "Manage the todo list",
            Cat::ToolsSkills,
            "/todo",
            Kind::Inline,
        ),
        entry(
            "schedule",
            "schedule",
            &[],
            "Manage scheduled tasks",
            Cat::ToolsSkills,
            "/schedule",
            Kind::Inline,
        ),
        entry(
            "hooks",
            "hooks",
            &[],
            "Manage hooks",
            Cat::ToolsSkills,
            "/hooks",
            Kind::Inline,
        ),
        entry(
            "reload-skills",
            "reload-skills",
            &[],
            "Reload skills and slash templates",
            Cat::ToolsSkills,
            "/reload-skills",
            Kind::Inline,
        ),
        // Help
        entry(
            "help",
            "help",
            &["?"],
            "Show help and available commands",
            Cat::Help,
            "/help",
            Kind::Inline,
        ),
        entry(
            "keys",
            "keys",
            &[],
            "Show keyboard shortcuts",
            Cat::Help,
            "/keys",
            Kind::Inline,
        ),
        entry(
            "version",
            "version",
            &[],
            "Show the agent0 version",
            Cat::Help,
            "/version",
            Kind::Inline,
        ),
    ]
}

/// Intern template ids so their `&'static str` survives repeated palette
/// rebuilds without leaking a fresh string on every keystroke.
fn intern_id(name: &str) -> &'static str {
    static IDS: OnceLock<Mutex<Vec<&'static str>>> = OnceLock::new();
    let ids = IDS.get_or_init(|| Mutex::new(Vec::new()));
    let mut ids = ids.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(found) = ids.iter().copied().find(|id| *id == name) {
        return found;
    }
    let leaked: &'static str = Box::leak(name.to_string().into_boxed_str());
    ids.push(leaked);
    leaked
}

/// Short description from the file's leading YAML frontmatter only.
fn template_description(path: &Path) -> String {
    const FALLBACK: &str = "Custom slash command";
    let head = match std::fs::File::open(path) {
        Ok(mut f) => {
            let mut buf = Vec::new();
            match f.by_ref().take(8192).read_to_end(&mut buf) {
                Ok(_) => String::from_utf8_lossy(&buf).into_owned(),
                Err(_) => return FALLBACK.to_string(),
            }
        }
        Err(_) => return FALLBACK.to_string(),
    };
    let mut lines = head.lines();
    if lines.next().map(str::trim) != Some("---") {
        return FALLBACK.to_string();
    }
    for line in lines {
        let t = line.trim();
        if t == "---" {
            break;
        }
        if let Some(v) = t.strip_prefix("description:") {
            let d = v.trim().trim_matches('"').trim_matches('\'');
            if !d.is_empty() {
                return d.chars().take(160).collect();
            }
        }
    }
    FALLBACK.to_string()
}

/// Builtins plus discovered slash templates. Templates never shadow a
/// builtin (by id, name, or alias); only their first 8 KiB is read.
pub fn all_commands(cwd: &Path) -> Vec<CommandEntry> {
    let mut out = builtins();
    for (name, path) in crate::skills::discover_slash_commands(cwd) {
        let name = name.trim_start_matches('/').to_string();
        if name.is_empty()
            || out.iter().any(|c| {
                c.id == name.as_str()
                    || c.name.eq_ignore_ascii_case(name.as_str())
                    || c.aliases
                        .iter()
                        .any(|a| a.eq_ignore_ascii_case(name.as_str()))
            })
        {
            continue;
        }
        let id = intern_id(&name);
        out.push(CommandEntry {
            id,
            hint: format!("/{name}"),
            name,
            aliases: &[],
            description: template_description(&path),
            category: CommandCategory::ToolsSkills,
            kind: CommandKind::Template,
        });
    }
    out
}

/// Candidate indices ranked by descending score, stable by name then index.
pub fn filter(cmds: &[CommandEntry], q: &str) -> Vec<usize> {
    let mut scored: Vec<(usize, i32)> = cmds
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let score = c.matches(q);
            (score >= 0).then_some((i, score))
        })
        .collect();
    scored.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| cmds[a.0].name.cmp(&cmds[b.0].name))
            .then_with(|| a.0.cmp(&b.0))
    });
    scored.into_iter().map(|(i, _)| i).collect()
}

/// Resolve a single token (optional leading `/`) to its command index.
pub fn resolve(cmds: &[CommandEntry], token: &str) -> Option<usize> {
    let token = token.trim().trim_start_matches('/').to_lowercase();
    if token.is_empty() {
        return None;
    }
    cmds.iter().position(|c| {
        c.name.eq_ignore_ascii_case(&token)
            || c.aliases.iter().any(|a| a.eq_ignore_ascii_case(&token))
    })
}

/// Palette section order.
pub fn categories() -> &'static [CommandCategory] {
    &[
        CommandCategory::Session,
        CommandCategory::ModelProvider,
        CommandCategory::Context,
        CommandCategory::Agents,
        CommandCategory::ToolsSkills,
        CommandCategory::Help,
    ]
}

/// Short label for a palette section.
pub fn category_label(c: CommandCategory) -> &'static str {
    match c {
        CommandCategory::Session => "Session",
        CommandCategory::ModelProvider => "Model & Provider",
        CommandCategory::Context => "Context",
        CommandCategory::Agents => "Agents",
        CommandCategory::ToolsSkills => "Tools & Skills",
        CommandCategory::Help => "Help",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!(
            "agent0-commands-{tag}-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn catalog_covers_contract() {
        let cmds = builtins();
        assert_eq!(cmds.len(), 51);
        let names: Vec<&str> = cmds.iter().map(|c| c.name.as_str()).collect();
        for want in [
            "new",
            "clear",
            "compact",
            "rename",
            "pin",
            "archive",
            "status",
            "resume",
            "export",
            "rewind",
            "history",
            "quit",
            "models",
            "model",
            "provider",
            "connect",
            "disconnect",
            "effort",
            "reasoning",
            "context",
            "profile",
            "btw",
            "cd",
            "debug",
            "doctor",
            "plan",
            "goal",
            "notebook",
            "raw",
            "diff",
            "memory",
            "skills",
            "graph",
            "agents",
            "delegate",
            "wake",
            "pause",
            "stop",
            "tasks",
            "commands",
            "feedback",
            "mcp",
            "lsp",
            "plugin",
            "todo",
            "schedule",
            "hooks",
            "reload-skills",
            "help",
            "keys",
            "version",
        ] {
            assert!(names.contains(&want), "missing /{want}");
        }
        assert!(cmds
            .iter()
            .all(|c| !c.description.is_empty() && !c.hint.is_empty()));
        assert_eq!(categories().len(), 6);
        assert!(categories().iter().all(|c| !category_label(*c).is_empty()));
    }

    #[test]
    fn scoring_and_filter() {
        let cmds = builtins();
        let at = |name: &str| cmds.iter().position(|c| c.name == name).unwrap();
        let btw = at("btw");
        assert_eq!(filter(&cmds, "btw").first(), Some(&btw));
        let mod_scores = filter(&cmds, "mod");
        assert!(mod_scores.contains(&at("model")));
        assert!(mod_scores.contains(&at("models")));
        assert!(filter(&cmds, "mdl").contains(&at("model"))); // subsequence
        assert_eq!(filter(&cmds, "").len(), cmds.len());
        assert!(cmds[btw].matches("BT") > 0);
        assert!(cmds[btw].matches(" side question ") >= 0); // description tier
        assert_eq!(cmds[btw].matches("no-such-command-xyz"), -1);
    }

    #[test]
    fn resolve_names_aliases_and_pickers() {
        let cmds = builtins();
        for (token, want) in [
            ("compact", "compact"),
            ("compress", "compact"),
            ("reset", "clear"),
            ("exit", "quit"),
            ("?", "help"),
            ("/?", "help"),
            ("Models", "models"),
            ("/cd", "cd"),
        ] {
            let i = resolve(&cmds, token).unwrap_or_else(|| panic!("unresolved {token}"));
            assert_eq!(cmds[i].name, want);
        }
        assert!(resolve(&cmds, "nope").is_none());
        assert!(resolve(&cmds, "").is_none());
        assert_eq!(
            cmds.iter().find(|c| c.name == "models").unwrap().kind,
            CommandKind::Picker(PickerKind::Models)
        );
    }

    #[test]
    fn templates_merge_without_duplicate_ids() {
        let dir = temp_dir("templates");
        let cmd_dir = dir.join(".agent0/commands");
        std::fs::create_dir_all(&cmd_dir).unwrap();
        std::fs::write(
            cmd_dir.join("clear.md"),
            "---\ndescription: Custom clear\n---\nbody",
        )
        .unwrap();
        std::fs::write(
            cmd_dir.join("review-pr.md"),
            "---\ndescription: Review pull requests\n---\nbody",
        )
        .unwrap();
        // Bad bytes must not panic and simply get the fallback description.
        std::fs::write(cmd_dir.join("bad.md"), &b"\xff\xfe not utf8"[..]).unwrap();

        let cmds = all_commands(&dir);
        let clears: Vec<&CommandEntry> = cmds.iter().filter(|c| c.id == "clear").collect();
        assert_eq!(clears.len(), 1);
        assert!(clears[0].description.contains("Clear transcript"));
        let review = cmds.iter().find(|c| c.id == "review-pr").unwrap();
        assert_eq!(review.description, "Review pull requests");
        assert_eq!(review.kind, CommandKind::Template);
        assert_eq!(review.category, CommandCategory::ToolsSkills);

        let mut ids: Vec<&str> = cmds.iter().map(|c| c.id).collect();
        let total = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), total);
        assert_eq!(all_commands(&dir).len(), total); // interning is stable
        let _ = std::fs::remove_dir_all(&dir);
    }
}
