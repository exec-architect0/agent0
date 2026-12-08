//! AGENTS.md / SYSTEM.md / CLAUDE.md instruction discovery, SKILL.md
//! progressive loading, and custom slash-command templates.
//! Compatible with OpenCode (.opencode/, opencode.json) and Claude Code
//! (.claude/, CLAUDE.md) layout conventions.

use anyhow::Result;
use std::path::{Path, PathBuf};

pub struct Skill {
    pub name: String,
    pub description: String,
    pub path: PathBuf,
}

fn ancestors(cwd: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut cur: Option<&Path> = Some(cwd);
    while let Some(p) = cur {
        out.push(p.to_path_buf());
        cur = p.parent();
    }
    out
}

pub fn home() -> PathBuf {
    std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."))
}

/// Collect AGENTS.md / SYSTEM.md / CLAUDE.md from cwd upward + home-global.
/// Nearest wins listed first; all are included (concatenated) so project and
/// global instructions coexist, matching OpenCode/Claude Code behavior.
pub fn collect_instructions(cwd: &Path) -> Vec<(PathBuf, String)> {
    let mut out: Vec<(PathBuf, String)> = Vec::new();
    let mut seen: Vec<PathBuf> = Vec::new();
    let mut dirs: Vec<PathBuf> = ancestors(cwd);
    dirs.push(home().join(".config/opencode"));
    dirs.push(home().join(".claude"));
    dirs.push(home());
    for dir in dirs {
        for name in ["AGENTS.md", "SYSTEM.md", "CLAUDE.md"] {
            let p = dir.join(name);
            if p.exists() && !seen.contains(&p) {
                if let Ok(content) = std::fs::read_to_string(&p) {
                    let content = content.trim().to_string();
                    if !content.is_empty() {
                        seen.push(p.clone());
                        out.push((p, content));
                    }
                }
            }
        }
        // .agent0/INSTRUCTIONS.md as project-local alias
        let p = dir.join(".agent0/INSTRUCTIONS.md");
        if p.exists() && !seen.contains(&p) {
            if let Ok(content) = std::fs::read_to_string(&p) {
                seen.push(p.clone());
                out.push((p, content.trim().to_string()));
            }
        }
    }
    out
}

pub fn instructions_block(cwd: &Path) -> String {
    let items = collect_instructions(cwd);
    if items.is_empty() {
        return String::new();
    }
    let mut s = String::from("\n\n## Project instructions (AGENTS.md / SYSTEM.md / CLAUDE.md)\n");
    for (path, content) in items {
        s.push_str(&format!("\n### {}\n{}\n", path.display(), content));
    }
    s
}

fn skill_search_dirs(cwd: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    for anc in ancestors(cwd) {
        dirs.push(anc.join(".agents/skills"));
        dirs.push(anc.join(".claude/skills"));
        dirs.push(anc.join(".opencode/skills"));
        dirs.push(anc.join(".agent0/skills"));
    }
    dirs.push(home().join(".agents/skills"));
    dirs.push(home().join(".claude/skills"));
    dirs.push(home().join(".config/opencode/skills"));
    dirs.push(home().join(".config/agent0/skills"));
    dirs
}

pub fn parse_frontmatter(content: &str, fallback_name: &str) -> (String, String) {
    let mut name = fallback_name.to_string();
    let mut desc = String::new();
    let mut in_fm = false;
    for line in content.lines() {
        let t = line.trim();
        if t == "---" {
            if in_fm {
                break;
            }
            in_fm = true;
            continue;
        }
        if in_fm {
            if let Some(v) = t.strip_prefix("name:") {
                name = v.trim().trim_matches('"').trim_matches('\'').to_string();
            } else if let Some(v) = t.strip_prefix("description:") {
                desc = v.trim().trim_matches('"').trim_matches('\'').to_string();
            }
        }
    }
    if desc.is_empty() {
        // first non-frontmatter, non-heading line
        for line in content.lines() {
            let t = line.trim();
            if !t.is_empty()
                && !t.starts_with('#')
                && t != "---"
                && !t.starts_with("name:")
                && !t.starts_with("description:")
            {
                desc = t.chars().take(200).collect();
                break;
            }
        }
    }
    (name, desc)
}

pub fn discover_skills(cwd: &Path) -> Vec<Skill> {
    let mut out: Vec<Skill> = Vec::new();
    let mut seen_names: Vec<String> = Vec::new();
    for base in skill_search_dirs(cwd) {
        let entries = match std::fs::read_dir(&base) {
            Ok(e) => e,
            Err(_) => continue,
        };
        let mut paths: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        paths.sort();
        for dir in paths {
            let skill_md = dir.join("SKILL.md");
            if !skill_md.exists() {
                continue;
            }
            let fallback = dir
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            let content = std::fs::read_to_string(&skill_md).unwrap_or_default();
            let (name, description) = parse_frontmatter(&content, &fallback);
            if seen_names.contains(&name) {
                continue;
            }
            seen_names.push(name.clone());
            out.push(Skill {
                name,
                description,
                path: skill_md,
            });
        }
    }
    out
}

/// Progressive loading: catalogue at startup shows name+description only;
/// body read on demand via this fn (load_skill tool).
pub fn load_skill_body(skill: &Skill) -> Result<String> {
    Ok(std::fs::read_to_string(&skill.path)?)
}

pub fn find_skill<'a>(skills: &'a [Skill], name: &str) -> Option<&'a Skill> {
    skills.iter().find(|s| s.name == name).or_else(|| {
        skills
            .iter()
            .find(|s| s.path.to_string_lossy().contains(name))
    })
}

pub fn skills_catalogue(cwd: &Path) -> String {
    let skills = discover_skills(cwd);
    if skills.is_empty() {
        return String::new();
    }
    let mut s = String::from("\n\n## Available skills (progressive loading)\nLoad a skill body on demand with the `load_skill` tool when its description matches the task:\n");
    for sk in &skills {
        s.push_str(&format!("- `{}` — {}\n", sk.name, sk.description));
    }
    s
}

/// Slash command templates: .agents/commands/*.md, .claude/commands/*.md, .opencode/command/*.md
pub fn discover_slash_commands(cwd: &Path) -> Vec<(String, PathBuf)> {
    let mut out: Vec<(String, PathBuf)> = Vec::new();
    let mut dirs: Vec<PathBuf> = Vec::new();
    for anc in ancestors(cwd) {
        dirs.push(anc.join(".agents/commands"));
        dirs.push(anc.join(".claude/commands"));
        dirs.push(anc.join(".opencode/command"));
        dirs.push(anc.join(".agent0/commands"));
    }
    dirs.push(home().join(".config/opencode/commands"));
    for dir in dirs {
        if let Ok(entries) = std::fs::read_dir(&dir) {
            let mut paths: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().map(|e| e == "md").unwrap_or(false))
                .collect();
            paths.sort();
            for p in paths {
                let name = p
                    .file_stem()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default();
                if !out.iter().any(|(n, _)| n == &name) {
                    out.push((name, p));
                }
            }
        }
    }
    out
}

pub fn slash_command_template(cwd: &Path, name: &str) -> Option<String> {
    let clean = name.trim_start_matches('/');
    for (n, p) in discover_slash_commands(cwd) {
        if n == clean {
            return std::fs::read_to_string(p).ok();
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frontmatter_parsed() {
        let md = "---\nname: pdf-tools\ndescription: Work with PDFs\n---\n# Body\nHello";
        let (n, d) = parse_frontmatter(md, "fallback");
        assert_eq!(n, "pdf-tools");
        assert_eq!(d, "Work with PDFs");
    }
    #[test]
    fn frontmatter_fallback_description() {
        let md = "# Title\nFirst real line here.\n";
        let (_, d) = parse_frontmatter(md, "x");
        assert_eq!(d, "First real line here.");
    }
}
