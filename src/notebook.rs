//! Single Canonical Notebook (per agent) + Immutable Unstripped Output Log.
//!
//! Invariants:
//! - Hidden from model context at startup; on-demand via read_slice/search/grep.
//! - Every tool call gets a monotonic `exec_id` assigned by the dispatcher (reserve),
//!   appended in order (commit). No mid-notebook `insert` — indices never shift.
//! - Raw log is append-only on disk, read-only to agent and compactor.
//! - `delete_reason` erases only the reason string, never the command.
//! - `edit_note` appends a diff-preserving footnote; history/failures preserved.

use crate::config::{now_unix, truncate};
use anyhow::Result;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Cell {
    pub exec_id: u64,
    /// tool | note | system | compaction
    pub kind: String,
    pub tool: String,
    #[serde(default)]
    pub reason: Option<String>,
    pub command_summary: String,
    pub output_preview: String,
    #[serde(default)]
    pub footnotes: Vec<String>,
    pub created_unix: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawEntry {
    pub exec_id: u64,
    pub raw_unstripped_output: String,
}

pub struct Notebook {
    pub agent_id: String,
    pub cells: Vec<Cell>,
    pub next_exec_id: u64,
    dir: PathBuf,
}

const PREVIEW_MAX: usize = 2000;

impl Notebook {
    pub fn open(agent_id: &str, base_dir: &Path) -> Result<Self> {
        let dir = base_dir.join(agent_id);
        std::fs::create_dir_all(&dir)?;
        let nb_path = dir.join("notebook.json");
        let (cells, next_exec_id) = if nb_path.exists() {
            let s = std::fs::read_to_string(&nb_path).unwrap_or_default();
            let v: serde_json::Value = match serde_json::from_str(&s) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("[notebook] WARNING: {} corrupt ({e}); treating as empty — raw_log.jsonl preserved", nb_path.display());
                    serde_json::json!({})
                }
            };
            let cells: Vec<Cell> =
                serde_json::from_value(v.get("cells").cloned().unwrap_or(serde_json::json!([])))
                    .unwrap_or_default();
            let next = v
                .get("next_exec_id")
                .and_then(|x| x.as_u64())
                .unwrap_or(cells.len() as u64 + 1);
            (cells, next)
        } else {
            (Vec::new(), 1)
        };
        // Never reuse exec_ids that exist in the preserved raw log (e.g. after
        // notebook.json corruption recovery reset cells to empty).
        let next_exec_id = {
            let mut next = next_exec_id;
            let raw_path = dir.join("raw_log.jsonl");
            if let Ok(text) = std::fs::read_to_string(&raw_path) {
                for line in text.lines() {
                    if let Ok(e) = serde_json::from_str::<RawEntry>(line) {
                        next = next.max(e.exec_id + 1);
                    }
                }
            }
            next
        };
        // raw log file must exist (append-only)
        let raw_path = dir.join("raw_log.jsonl");
        if !raw_path.exists() {
            std::fs::write(&raw_path, "")?;
        }
        Ok(Self {
            agent_id: agent_id.to_string(),
            cells,
            next_exec_id,
            dir,
        })
    }

    /// Read-only open for UI/inspector paths: never creates dirs/files.
    pub fn load_existing(agent_id: &str, base_dir: &Path) -> Option<Notebook> {
        let dir = base_dir.join(agent_id);
        let nb_path = dir.join("notebook.json");
        if !nb_path.exists() {
            return None;
        }
        let s = std::fs::read_to_string(&nb_path).ok()?;
        let v: serde_json::Value = serde_json::from_str(&s).ok()?;
        let cells: Vec<Cell> =
            serde_json::from_value(v.get("cells").cloned().unwrap_or(serde_json::json!([])))
                .ok()?;
        let next = v
            .get("next_exec_id")
            .and_then(|x| x.as_u64())
            .unwrap_or(cells.len() as u64 + 1);
        Some(Self {
            agent_id: agent_id.to_string(),
            cells,
            next_exec_id: next,
            dir,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }
    pub fn raw_log_path(&self) -> PathBuf {
        self.dir.join("raw_log.jsonl")
    }
    pub fn notebook_path(&self) -> PathBuf {
        self.dir.join("notebook.json")
    }

    pub fn save(&self) -> Result<()> {
        let body = serde_json::json!({"agent_id": self.agent_id, "cells": self.cells, "next_exec_id": self.next_exec_id});
        let tmp = self
            .dir
            .join(format!("notebook.{}.tmp", uuid::Uuid::new_v4().simple()));
        std::fs::write(&tmp, serde_json::to_string_pretty(&body)?)?;
        std::fs::rename(&tmp, self.notebook_path())?;
        Ok(())
    }

    /// Dispatcher reserves the next monotonic exec_id BEFORE execution so
    /// ordering is stable even if execution later fails.
    pub fn reserve(&mut self) -> u64 {
        let id = self.next_exec_id;
        self.next_exec_id += 1;
        id
    }

    pub fn record(
        &mut self,
        exec_id: u64,
        kind: &str,
        tool: &str,
        reason: Option<String>,
        command_summary: &str,
        raw_output: &str,
    ) -> u64 {
        self.append_raw(exec_id, raw_output);
        let preview = truncate(raw_output, PREVIEW_MAX);
        self.cells.push(Cell {
            exec_id,
            kind: kind.to_string(),
            tool: tool.to_string(),
            reason,
            command_summary: command_summary.to_string(),
            output_preview: preview,
            footnotes: Vec::new(),
            created_unix: now_unix(),
        });
        // Keep cells in exec order.
        self.cells.sort_by_key(|c| c.exec_id);
        if let Err(e) = self.save() {
            eprintln!(
                "[notebook] WARNING: save failed for {}: {e:#}",
                self.agent_id
            );
        }
        exec_id
    }

    /// Convenience: reserve + record in one call (sequential dispatch).
    pub fn append_tool(
        &mut self,
        tool: &str,
        reason: Option<String>,
        command_summary: &str,
        raw_output: &str,
    ) -> u64 {
        let id = self.reserve();
        self.record(id, "tool", tool, reason, command_summary, raw_output)
    }

    pub fn append_note(
        &mut self,
        tool: &str,
        reason: Option<String>,
        summary: &str,
        output: &str,
    ) -> u64 {
        let id = self.reserve();
        self.record(id, "note", tool, reason, summary, output)
    }

    fn append_raw(&self, exec_id: u64, raw: &str) {
        let entry = RawEntry {
            exec_id,
            raw_unstripped_output: raw.to_string(),
        };
        match serde_json::to_string(&entry) {
            Ok(line) => match std::fs::OpenOptions::new()
                .append(true)
                .open(self.raw_log_path())
            {
                Ok(mut f) => {
                    if let Err(e) = writeln!(f, "{line}") {
                        eprintln!(
                            "[notebook] WARNING: raw log append failed (exec {}): {e}",
                            entry.exec_id
                        );
                    }
                }
                Err(e) => eprintln!(
                    "[notebook] WARNING: raw log open failed (exec {}): {e}",
                    entry.exec_id
                ),
            },
            Err(e) => eprintln!(
                "[notebook] WARNING: raw log serialize failed (exec {}): {e}",
                entry.exec_id
            ),
        }
    }

    /// Positional slice [start, end) over the cell stream (0-indexed).
    pub fn read_slice(&self, start: usize, end: usize) -> Vec<Cell> {
        let end = end.min(self.cells.len());
        if start >= end {
            return Vec::new();
        }
        self.cells[start..end].to_vec()
    }

    pub fn cell_by_exec(&self, exec_id: u64) -> Option<&Cell> {
        self.cells.iter().find(|c| c.exec_id == exec_id)
    }

    pub fn search_notebook(&self, query: &str) -> Vec<Cell> {
        let q = query.to_lowercase();
        self.cells
            .iter()
            .filter(|c| {
                c.tool.to_lowercase().contains(&q)
                    || c.command_summary.to_lowercase().contains(&q)
                    || c.output_preview.to_lowercase().contains(&q)
                    || c.reason
                        .as_deref()
                        .unwrap_or("")
                        .to_lowercase()
                        .contains(&q)
                    || c.footnotes.iter().any(|f| f.to_lowercase().contains(&q))
            })
            .cloned()
            .collect()
    }

    pub fn grep_notebook(&self, pattern: &str) -> Result<Vec<Cell>> {
        let re = Regex::new(pattern)?;
        Ok(self
            .cells
            .iter()
            .filter(|c| {
                re.is_match(&c.command_summary)
                    || re.is_match(&c.output_preview)
                    || re.is_match(c.reason.as_deref().unwrap_or(""))
            })
            .cloned()
            .collect())
    }

    /// Erases the reason string ONLY. Command/output untouched.
    pub fn delete_reason(&mut self, exec_id: u64) -> Result<String> {
        let found = self
            .cells
            .iter_mut()
            .find(|c| c.exec_id == exec_id)
            .map(|cell| (cell.reason.take(), cell.command_summary.clone()));
        match found {
            Some((old, summary)) => {
                self.save()?;
                Ok(format!(
                    "delete_reason exec {}: removed reason {:?} (command preserved: {})",
                    exec_id, old, summary
                ))
            }
            None => Err(anyhow::anyhow!("no cell with exec_id {exec_id}")),
        }
    }

    /// Appends a footnote/correction. Never overwrites command, output, or failures.
    pub fn edit_note(&mut self, exec_id: u64, footnote: &str) -> Result<String> {
        let found = self
            .cells
            .iter_mut()
            .find(|c| c.exec_id == exec_id)
            .map(|cell| {
                cell.footnotes.push(footnote.to_string());
                cell.footnotes.len()
            });
        match found {
            Some(n) => {
                self.save()?;
                Ok(format!(
                    "edit_note exec {}: appended footnote #{} (original preserved)",
                    exec_id, n
                ))
            }
            None => Err(anyhow::anyhow!("no cell with exec_id {exec_id}")),
        }
    }

    pub fn read_raw_log(&self, exec_id: u64, slice: Option<(usize, usize)>) -> Result<String> {
        let entries = self.read_all_raw()?;
        let entry = entries
            .iter()
            .find(|e| e.exec_id == exec_id)
            .ok_or_else(|| anyhow::anyhow!("no raw log entry for exec_id {exec_id}"))?;
        let raw = &entry.raw_unstripped_output;
        match slice {
            Some((start, end)) => {
                let chars: Vec<char> = raw.chars().collect();
                let end = end.min(chars.len());
                if start >= end {
                    return Ok(String::new());
                }
                Ok(chars[start..end].iter().collect())
            }
            None => Ok(raw.clone()),
        }
    }

    pub fn search_raw_log(&self, query: &str) -> Result<Vec<(u64, String)>> {
        let q: Vec<char> = query.to_lowercase().chars().collect();
        let mut out = Vec::new();
        if q.is_empty() {
            return Ok(out);
        }
        for e in self.read_all_raw()? {
            let hay: Vec<char> = e.raw_unstripped_output.chars().collect();
            let hay_low: Vec<char> = e.raw_unstripped_output.to_lowercase().chars().collect();
            if hay_low.len() != hay.len() || hay_low.len() < q.len() {
                continue;
            }
            if let Some(pos) = hay_low.windows(q.len()).position(|w| w == q.as_slice()) {
                let start = pos.saturating_sub(80);
                let snippet: String = hay.iter().skip(start).take(240).collect();
                out.push((e.exec_id, snippet));
            }
        }
        Ok(out)
    }

    pub fn read_all_raw(&self) -> Result<Vec<RawEntry>> {
        let text = std::fs::read_to_string(self.raw_log_path()).unwrap_or_default();
        let mut out = Vec::new();
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            if let Ok(e) = serde_json::from_str::<RawEntry>(line) {
                out.push(e);
            }
        }
        out.sort_by_key(|e| e.exec_id);
        Ok(out)
    }

    /// Render cells for model context. Duplicate bulky scan outputs are replaced
    /// with concise change notes (command retained). Raw log stays untouched.
    pub fn compacted_view(&self) -> String {
        let mut seen: HashSet<String> = HashSet::new();
        let mut lines = Vec::new();
        for c in &self.cells {
            let dup_key = format!("{}|{}", c.tool, c.command_summary);
            let is_dup_scan = matches!(c.tool.as_str(), "grep" | "glob" | "shell" | "read_file")
                && seen.contains(&dup_key);
            seen.insert(dup_key);
            let reason = c.reason.as_deref().unwrap_or("");
            if is_dup_scan {
                lines.push(format!("[exec {}] {} cmd={} reason={:?} — duplicate scan output elided (see read_raw_log exec {}); {} footnotes={}", c.exec_id, c.tool, c.command_summary, reason, c.exec_id, c.output_preview.chars().take(80).collect::<String>(), c.footnotes.len()));
            } else {
                let foot = if c.footnotes.is_empty() {
                    String::new()
                } else {
                    format!(" footnotes={:?}", c.footnotes)
                };
                lines.push(format!(
                    "[exec {}] {} cmd={} reason={:?}\n  {}\n{}",
                    c.exec_id,
                    c.tool,
                    c.command_summary,
                    reason,
                    truncate(&c.output_preview, 600),
                    foot
                ));
            }
        }
        lines.join("\n")
    }

    pub fn render_slice(cells: &[Cell]) -> String {
        if cells.is_empty() {
            return "(empty slice)".to_string();
        }
        cells
            .iter()
            .map(|c| {
                format!(
                    "[exec {}] {} ({})\n  cmd: {}\n  reason: {}\n  output: {}\n{}",
                    c.exec_id,
                    c.tool,
                    c.kind,
                    c.command_summary,
                    c.reason.as_deref().unwrap_or("(none)"),
                    c.output_preview,
                    if c.footnotes.is_empty() {
                        String::new()
                    } else {
                        format!("  footnotes: {:?}", c.footnotes)
                    }
                )
            })
            .collect::<Vec<_>>()
            .join("\n---\n")
    }

    pub fn last_cells_text(&self, n: usize) -> String {
        let start = self.cells.len().saturating_sub(n);
        Self::render_slice(&self.cells[start..])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tmp_nb(name: &str) -> (Notebook, PathBuf) {
        let dir = std::env::temp_dir().join(format!("agent0-nb-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        (Notebook::open("a1", &dir).unwrap(), dir)
    }
    #[test]
    fn exec_ids_monotonic_and_slice() {
        let (mut nb, _d) = tmp_nb("mono");
        let a = nb.append_tool("shell", Some("check".into()), "ls", "out1");
        let b = nb.append_tool("shell", Some("again".into()), "ls -la", "out2");
        assert_eq!((a, b), (1, 2));
        assert_eq!(nb.read_slice(0, 1).len(), 1);
        assert_eq!(nb.read_slice(1, 99).len(), 1);
    }
    #[test]
    fn delete_reason_keeps_command() {
        let (mut nb, _d) = tmp_nb("delreason");
        let id = nb.append_tool("shell", Some("noisy".into()), "ls", "x");
        nb.delete_reason(id).unwrap();
        let c = nb.cell_by_exec(id).unwrap();
        assert!(c.reason.is_none());
        assert_eq!(c.command_summary, "ls");
    }
    #[test]
    fn edit_note_appends_footnote_preserves_output() {
        let (mut nb, _d) = tmp_nb("footnote");
        let id = nb.append_tool("shell", Some("r".into()), "make test", "FAILED first");
        nb.edit_note(id, "correction: flaky, passed on rerun")
            .unwrap();
        let c = nb.cell_by_exec(id).unwrap();
        assert!(c.output_preview.contains("FAILED first"));
        assert_eq!(c.footnotes.len(), 1);
    }
    #[test]
    fn raw_log_unstripped_and_searchable() {
        let (mut nb, _d) = tmp_nb("rawlog");
        let big = "x".repeat(5000) + "NEEDLE";
        let id = nb.append_tool("shell", Some("r".into()), "cat big", &big);
        let raw = nb.read_raw_log(id, None).unwrap();
        assert!(raw.contains("NEEDLE") && raw.len() > 5000);
        let sliced = nb.read_raw_log(id, Some((0, 3))).unwrap();
        assert_eq!(sliced, "xxx");
        let hits = nb.search_raw_log("needle").unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, id);
    }
    #[test]
    fn compacted_view_elides_duplicate_scans_keeps_commands() {
        let (mut nb, _d) = tmp_nb("compactdup");
        nb.append_tool("grep", Some("r".into()), "grep foo", "hits1");
        nb.append_tool("grep", Some("r".into()), "grep foo", "hits1-again-long");
        let view = nb.compacted_view();
        assert!(view.contains("duplicate scan output elided"));
        assert!(view.matches("grep foo").count() >= 2);
    }
    #[test]
    fn search_and_grep_notebook() {
        let (mut nb, _d) = tmp_nb("search");
        nb.append_tool(
            "shell",
            Some("build it".into()),
            "cargo build",
            "error[E0308]",
        );
        assert_eq!(nb.search_notebook("cargo").len(), 1);
        assert_eq!(nb.grep_notebook("E0308").unwrap().len(), 1);
    }
}
