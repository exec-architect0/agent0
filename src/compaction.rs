//! Compaction (CLM compression): out-of-band agent writes a
//! Culminated-Objective Handoff Summary; deterministic fallback when no
//! provider is reachable. Raw log is never touched by the compactor.

use crate::notebook::Notebook;
use crate::provider::ChatMessage;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandoffSummary {
    pub objective_evolution: String,
    pub current_state: String,
    pub last_job_in_progress: String,
    pub key_files: Vec<String>,
    pub next_steps: Vec<String>,
    pub produced_by: String, // "compaction-agent" | "deterministic"
}

impl HandoffSummary {
    pub fn render(&self) -> String {
        format!(
            "# Handoff Summary (compacted)\nProduced by: {}\n\n## Culminated objective — how the goal evolved\n{}\n\n## Current state\n{}\n\n## Exact last job in progress\n{}\n\n## Key files\n{}\n\n## Next steps\n{}",
            self.produced_by,
            self.objective_evolution,
            self.current_state,
            self.last_job_in_progress,
            if self.key_files.is_empty() { "(none recorded)".into() } else { self.key_files.iter().map(|f| format!("- {f}")).collect::<Vec<_>>().join("\n") },
            if self.next_steps.is_empty() { "(continue last job)".into() } else { self.next_steps.iter().map(|s| format!("- {s}")).collect::<Vec<_>>().join("\n") },
        )
    }
}

/// Deterministic handoff from history + notebook (no LLM). Used as fallback
/// and to ground the compaction agent's prompt.
pub fn deterministic_handoff(history: &[ChatMessage], notebook: &Notebook) -> HandoffSummary {
    let user_turns: Vec<String> = history
        .iter()
        .filter(|m| m.role == "user")
        .map(|m| m.content.clone())
        .collect();
    let objective_evolution = if user_turns.is_empty() {
        "(no user objective recorded)".to_string()
    } else if user_turns.len() == 1 {
        user_turns[0].chars().take(1000).collect()
    } else {
        user_turns
            .iter()
            .enumerate()
            .map(|(i, t)| format!("{}. {}", i + 1, t.chars().take(300).collect::<String>()))
            .collect::<Vec<_>>()
            .join("\n")
    };

    let mut key_files: Vec<String> = Vec::new();
    for c in &notebook.cells {
        if matches!(c.tool.as_str(), "write_file" | "edit_file" | "read_file") {
            let f = c.command_summary.clone();
            if !key_files.contains(&f) {
                key_files.push(f);
            }
        }
    }

    // G2: last *job* = last real tool cell. Skip meta/inspection tools and
    // note/compaction cells (they are not work in progress); fall back to
    // the literal last cell when nothing else exists.
    const SKIP_TOOLS: &[&str] = &[
        "notebook_read_slice",
        "notebook_search",
        "notebook_grep",
        "raw_log_read",
        "raw_log_search",
        "notebook_delete_reason",
        "notebook_edit_note",
        "user_input",
        "request_compaction",
    ];
    let last = notebook
        .cells
        .iter()
        .rev()
        .find(|c| c.kind == "tool" && !SKIP_TOOLS.contains(&c.tool.as_str()))
        .or_else(|| notebook.cells.last());
    let (current_state, last_job) = match last {
        Some(c) => {
            let state = format!(
                "Last {} tool: {} ({})\nOutput tail: {}",
                c.tool,
                c.command_summary,
                if c.kind == "tool" {
                    "completed"
                } else {
                    c.kind.as_str()
                },
                c.output_preview.chars().take(600).collect::<String>()
            );
            let job = format!(
                "resume from exec {}: {} — {}",
                c.exec_id, c.tool, c.command_summary
            );
            (state, job)
        }
        None => ("(no tool executions yet)".to_string(), "(none)".to_string()),
    };

    let next_steps = vec![
        "Re-verify modified files (git status / diff) before continuing.".to_string(),
        "Continue the exact last job above.".to_string(),
        format!("Full history is in the notebook ({} cells); use notebook_search / raw_log_search if a detail is critical.", notebook.cells.len()),
    ];

    HandoffSummary {
        objective_evolution,
        current_state,
        last_job_in_progress: last_job,
        key_files,
        next_steps,
        produced_by: "deterministic".to_string(),
    }
}

pub fn build_compaction_prompt(
    history: &[ChatMessage],
    notebook: &Notebook,
    git_snapshot: &str,
) -> String {
    let hist: Vec<String> = history
        .iter()
        .map(|m| {
            let tc = if m.tool_calls.is_empty() {
                String::new()
            } else {
                format!(
                    " tool_calls={:?}",
                    m.tool_calls
                        .iter()
                        .map(|t| t.name.clone())
                        .collect::<Vec<_>>()
                )
            };
            format!(
                "[{}] {}{}",
                m.role,
                m.content.chars().take(1500).collect::<String>(),
                tc
            )
        })
        .collect();
    format!(
        "You are an OUT-OF-BAND Compaction Agent. You never execute tools. Read the notebook + reasons below and write a Culminated-Objective Handoff Summary with exactly these sections:\n\
1. How the goal evolved (every user objective change, in order)\n\
2. Current state (what is done, what is verified, what failed)\n\
3. The EXACT last job in progress (exec id, command, where it stopped)\n\
4. Key files touched\n\
5. Next steps\n\
Be precise and terse. Do not invent work that is not in the notebook. Note any repeated/stale scan outputs that were elided.\n\n\
## Git / environment snapshot\n{}\n\n## Conversation history\n{}\n\n## Canonical notebook (compacted view; commands + reasons preserved)\n{}",
        git_snapshot,
        hist.join("\n"),
        notebook.compacted_view_budgeted(40_000),
    )
}

/// Parse the compaction agent's sectioned reply into handoff fields,
/// falling back per-field to the deterministic handoff.
pub fn apply_llm_sections(mut fallback: HandoffSummary, text: &str) -> HandoffSummary {
    #[derive(PartialEq, Clone, Copy)]
    enum Sec {
        Objective,
        State,
        LastJob,
        Files,
        Next,
        Other,
    }
    let mut cur = Sec::Other;
    let (mut obj, mut state, mut last, mut files, mut next) = (
        String::new(),
        String::new(),
        String::new(),
        Vec::<String>::new(),
        Vec::<String>::new(),
    );
    let push = |buf: &mut String, line: &str| {
        if !buf.is_empty() {
            buf.push('\n');
        }
        buf.push_str(line.trim());
    };
    for line in text.lines() {
        let low = line.to_lowercase();
        let trimmed = line.trim_start();
        let is_heading = trimmed.starts_with('#');
        // Numbered list items ("1. How the goal evolved", per our prompt) count as headings too.
        let numbered = trimmed
            .chars()
            .next()
            .map(|c| c.is_ascii_digit())
            .unwrap_or(false)
            && trimmed.contains('.');
        if is_heading
            || numbered
            || low.starts_with("objective")
            || low.starts_with("current state")
            || low.starts_with("key files")
            || low.starts_with("next step")
            || low.starts_with("exact last")
            || low.starts_with("last job")
        {
            if low.contains("current state") || low.contains("state") && is_heading {
                cur = Sec::State;
            } else if low.contains("last job") || low.contains("in progress") {
                cur = Sec::LastJob;
            } else if low.contains("key file") {
                cur = Sec::Files;
            } else if low.contains("next step") {
                cur = Sec::Next;
            } else if low.contains("objective")
                || low.contains("evolved")
                || low.contains("culminated")
                || low.contains("goal")
            {
                cur = Sec::Objective;
            } else if is_heading {
                cur = Sec::Other;
            }
            continue;
        }
        match cur {
            Sec::Objective => push(&mut obj, line),
            Sec::State => push(&mut state, line),
            Sec::LastJob => push(&mut last, line),
            Sec::Files => {
                let f = line.trim().trim_start_matches("- ").trim();
                if !f.is_empty() {
                    files.push(f.to_string());
                }
            }
            Sec::Next => {
                let f = line.trim().trim_start_matches("- ").trim();
                if !f.is_empty() {
                    next.push(f.to_string());
                }
            }
            Sec::Other => {}
        }
    }
    // G10: only claim compaction-agent provenance when a section actually
    // parsed; otherwise keep the fallback's ("deterministic") attribution.
    let mut any_parsed = false;
    if !obj.trim().is_empty() {
        fallback.objective_evolution = obj;
        any_parsed = true;
    }
    if !state.trim().is_empty() {
        fallback.current_state = state;
        any_parsed = true;
    }
    if !last.trim().is_empty() {
        fallback.last_job_in_progress = last;
        any_parsed = true;
    }
    if !files.is_empty() {
        fallback.key_files = files;
        any_parsed = true;
    }
    if !next.is_empty() {
        fallback.next_steps = next;
        any_parsed = true;
    }
    if any_parsed {
        fallback.produced_by = "compaction-agent".to_string();
    }
    fallback
}

/// Boot context for the fresh agent after compaction:
/// System Instructions + Compacted Notebook + Handoff Summary + Deterministic Git/Env Snapshot.
pub fn boot_messages(
    system_prompt: &str,
    notebook: &Notebook,
    handoff: &HandoffSummary,
    git_snapshot: &str,
) -> Vec<ChatMessage> {
    vec![
        ChatMessage::system(system_prompt),
        ChatMessage::user(&format!(
            "[Context was compacted at the soft watermark. The notebook below is hidden-by-default canonical state — use read_slice/search_notebook/raw_log_search on demand for exact details.]\n\n{}\n\n## Compacted notebook\n{}\n\n## Deterministic Git/Env snapshot\n{}",
            handoff.render(),
            notebook.compacted_view_budgeted(60_000),
            git_snapshot,
        )),
        ChatMessage::assistant("Understood — continuing from the handoff. I will re-verify modified files first, then resume the exact last job."),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::notebook::Notebook as Nb;
    fn tmp_nb(name: &str) -> Nb {
        let dir = std::env::temp_dir().join(format!("agent0-comp-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Nb::open("a1", &dir).unwrap()
    }
    #[test]
    fn deterministic_handoff_includes_last_job() {
        let mut nb = tmp_nb("handoff");
        nb.append_tool("shell", Some("edit".into()), "cargo build", "ok");
        let hist = vec![
            ChatMessage::user("build the thing"),
            ChatMessage::user("now also add tests"),
        ];
        let h = deterministic_handoff(&hist, &nb);
        assert!(h.objective_evolution.contains("build the thing"));
        assert!(h.objective_evolution.contains("add tests"));
        assert!(h.last_job_in_progress.contains("cargo build"));
        assert!(h.render().contains("Culminated objective"));
    }
    #[test]
    fn apply_llm_sections_numbered() {
        let fb = deterministic_handoff(&[], &tmp_nb("llmsec"));
        let text = "1. How the goal evolved\nmy objective here\n2. Current state\nstate text\n3. The exact last job in progress\njob text\n4. Key files touched\n- a.rs\n- b.rs\n5. Next steps\n- do thing\n";
        let h = apply_llm_sections(fb.clone(), text);
        assert_eq!(h.objective_evolution, "my objective here");
        assert_eq!(h.current_state, "state text");
        assert_eq!(h.last_job_in_progress, "job text");
        assert_eq!(h.key_files, vec!["a.rs", "b.rs"]);
        assert_eq!(h.next_steps, vec!["do thing"]);
        assert_eq!(h.produced_by, "compaction-agent");
        let _ = fb;
    }
    #[test]
    fn handoff_skips_meta_and_note_cells() {
        let mut nb = tmp_nb("handoffskip");
        nb.append_tool("shell", Some("build".into()), "cargo build", "ok");
        nb.append_tool("notebook_search", None, "meta only", "hit");
        nb.append_note(
            "compaction",
            None,
            "soft-watermark/manual compaction",
            "render",
        );
        let h = deterministic_handoff(&[], &nb);
        assert!(
            h.last_job_in_progress.contains("cargo build"),
            "{}",
            h.last_job_in_progress
        );
        // G10: no sections parsed -> provenance stays deterministic
        let h2 = apply_llm_sections(h.clone(), "freeform prose with no sections");
        assert_eq!(h2.produced_by, "deterministic");
    }
    #[test]
    fn boot_messages_structure() {
        let nb = tmp_nb("boot");
        let h = deterministic_handoff(&[], &nb);
        let msgs = boot_messages("SYS", &nb, &h, "branch: main");
        assert_eq!(msgs[0].role, "system");
        assert!(msgs[1].content.contains("Handoff Summary"));
        assert!(msgs[1].content.contains("Git/Env snapshot"));
    }
}
