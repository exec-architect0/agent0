//! Single Canonical Notebook (per agent) + Immutable Unstripped Output Log.
//!
//! Invariants:
//! - Hidden from model context at startup; on-demand via read_slice/search/grep.
//! - Every tool call gets a monotonic `exec_id` assigned by the dispatcher (reserve),
//!   appended in order (commit). No mid-notebook `insert` — indices never shift.
//! - Raw log is append-only on disk, read-only to agent and compactor.
//! - `delete_reason` erases only the reason string, never the command.
//! - `edit_note` appends a diff-preserving footnote; history/failures preserved.

use crate::config::truncate;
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
    /// Creation instant in unix milliseconds (finer than `created_unix`
    /// seconds; `0` on legacy cells written before this field existed).
    #[serde(default)]
    pub created_ms: u64,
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

/// Current unix time in milliseconds (0 if the clock predates the epoch).
pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Effective creation instant (ms) of a cell: `created_ms` when present,
/// else the legacy seconds stamp scaled up.
fn cell_created_ms(c: &Cell) -> u64 {
    if c.created_ms > 0 {
        c.created_ms
    } else {
        c.created_unix.saturating_mul(1000)
    }
}

/// Max exec_id in raw_log.jsonl; corrupt lines salvage `"exec_id": <digits>`
/// by substring search (G4 — a truncated final line must not reset ids).
pub fn scan_raw_max(path: &Path) -> u64 {
    let Ok(text) = std::fs::read_to_string(path) else {
        return 0;
    };
    let mut max = 0u64;
    for line in text.lines() {
        if let Ok(e) = serde_json::from_str::<RawEntry>(line) {
            max = max.max(e.exec_id);
            continue;
        }
        if let Some(pos) = line.find("\"exec_id\"") {
            let rest = &line[pos + "\"exec_id\"".len()..];
            let digits: String = rest
                .trim_start()
                .trim_start_matches(':')
                .trim_start()
                .trim_start_matches('"')
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if let Ok(n) = digits.parse::<u64>() {
                max = max.max(n);
            }
        }
    }
    max
}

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
                    crate::elog!("[notebook] WARNING: {} corrupt ({e}); treating as empty — raw_log.jsonl preserved", nb_path.display());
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
        // G4: never reuse exec_ids — max(stored, max cell exec+1, raw_max+1)
        // where raw_max salvages `"exec_id":` digits from corrupt raw lines.
        let cell_max = cells.iter().map(|c| c.exec_id).max().unwrap_or(0);
        let next_exec_id = next_exec_id
            .max(cell_max.saturating_add(1).max(1))
            .max(scan_raw_max(&dir.join("raw_log.jsonl")).saturating_add(1));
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
        let stored_next = v
            .get("next_exec_id")
            .and_then(|x| x.as_u64())
            .unwrap_or(cells.len() as u64 + 1);
        // G4: same max logic as open(), including raw-log salvage scan.
        let cell_max = cells.iter().map(|c| c.exec_id).max().unwrap_or(0);
        let next = stored_next
            .max(cell_max.saturating_add(1).max(1))
            .max(scan_raw_max(&dir.join("raw_log.jsonl")).saturating_add(1));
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
        // G4: persist the bump immediately — a crash between reserve and
        // record must not let a reopened notebook reissue this exec_id.
        if let Err(e) = self.save() {
            crate::elog!(
                "[notebook] WARNING: reserve persist failed for {}: {e:#}",
                self.agent_id
            );
        }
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
        let created_ms = now_ms();
        self.cells.push(Cell {
            exec_id,
            kind: kind.to_string(),
            tool: tool.to_string(),
            reason,
            command_summary: command_summary.to_string(),
            output_preview: preview,
            footnotes: Vec::new(),
            created_unix: created_ms / 1000,
            created_ms,
        });
        // Keep cells in exec order.
        self.cells.sort_by_key(|c| c.exec_id);
        if let Err(e) = self.save() {
            crate::elog!(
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
                        crate::elog!(
                            "[notebook] WARNING: raw log append failed (exec {}): {e}",
                            entry.exec_id
                        );
                    } else if let Err(e) = f.sync_data() {
                        // G9: fsync so the immutable log survives a crash.
                        crate::elog!(
                            "[notebook] WARNING: raw log fsync failed (exec {}): {e}",
                            entry.exec_id
                        );
                    }
                }
                Err(e) => crate::elog!(
                    "[notebook] WARNING: raw log open failed (exec {}): {e}",
                    entry.exec_id
                ),
            },
            Err(e) => crate::elog!(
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

    /// Smallest `exec_id` among cells created at-or-after `ms` (unix ms;
    /// legacy cells with `created_ms == 0` fall back to
    /// `created_unix * 1000`). `0` (unknown/legacy) -> None, mirroring the
    /// TUI's retry-window lookup this helper replaces.
    pub fn first_exec_at_or_after(&self, ms: u64) -> Option<u64> {
        if ms == 0 {
            return None;
        }
        self.cells
            .iter()
            .filter(|c| cell_created_ms(c) >= ms)
            .map(|c| c.exec_id)
            .min()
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

    /// Path a cell refers to (for stale detection): read_file summary may be
    /// `path#L<start>-L<end>`; grep summary is `grep <pat> @ <path>`.
    fn cell_path(c: &Cell) -> Option<String> {
        match c.tool.as_str() {
            "read_file" | "write_file" | "edit_file" => {
                let p = c.command_summary.split("#L").next().unwrap_or("").trim();
                if p.is_empty() {
                    None
                } else {
                    Some(p.to_string())
                }
            }
            "grep" => {
                let rest = c.command_summary.strip_prefix("grep ")?;
                let p = rest.rsplit(" @ ").next().unwrap_or("").trim();
                if p.is_empty() {
                    None
                } else {
                    Some(p.to_string())
                }
            }
            _ => None,
        }
    }

    fn output_fingerprint(output: &str) -> String {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for b in output.bytes().take(512) {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        format!("{}:{hash:x}", output.len())
    }

    /// For each cell: exec_id of the first LATER write/edit of the same path
    /// (G6 stale detection — earlier read/grep output is superseded).
    fn superseded_by(&self) -> Vec<Option<u64>> {
        let mut out = Vec::with_capacity(self.cells.len());
        for (i, c) in self.cells.iter().enumerate() {
            let sup = if matches!(c.tool.as_str(), "read_file" | "grep") {
                let path = Self::cell_path(c);
                path.as_ref().and_then(|p| {
                    self.cells[i + 1..]
                        .iter()
                        .find(|later| {
                            matches!(later.tool.as_str(), "write_file" | "edit_file")
                                && Self::cell_path(later).as_ref() == Some(p)
                        })
                        .map(|later| later.exec_id)
                })
            } else {
                None
            };
            out.push(sup);
        }
        out
    }

    /// `from_exec` a revert-marker cell points at, parsed from its
    /// output/summary (`from_exec=N`, `"from_exec": N`, or `from exec N`).
    fn revert_marker_from(c: &Cell) -> Option<u64> {
        fn parse_after(text: &str, needle: &str) -> Option<u64> {
            let pos = text.find(needle)?;
            let rest = &text[pos + needle.len()..];
            let digits: String = rest
                .chars()
                .skip_while(|ch| !ch.is_ascii_digit())
                .take_while(|ch| ch.is_ascii_digit())
                .collect();
            if digits.is_empty() {
                None
            } else {
                digits.parse().ok()
            }
        }
        for text in [&c.output_preview, &c.command_summary] {
            for needle in ["from_exec", "from exec", "\"from\""] {
                if let Some(n) = parse_after(text, needle) {
                    return Some(n);
                }
            }
        }
        None
    }

    fn is_revert_marker(c: &Cell) -> bool {
        c.tool == "revert_marker" || c.kind == "revert_marker"
    }

    /// All revert markers as `(marker_exec_id, from_exec)` in cell order.
    pub fn revert_markers(&self) -> Vec<(u64, u64)> {
        self.cells
            .iter()
            .filter(|c| Self::is_revert_marker(c))
            .filter_map(|c| Self::revert_marker_from(c).map(|from| (c.exec_id, from)))
            .collect()
    }

    /// For each cell: exec_id of the revert marker superseding it, if any.
    /// A cell is revert-superseded when `from <= exec < marker_exec` for some
    /// marker (cells appended after the marker are the regenerated lineage
    /// and stay alive). The latest covering marker wins.
    fn revert_superseded_by(&self) -> Vec<Option<u64>> {
        let markers = self.revert_markers();
        self.cells
            .iter()
            .map(|c| {
                if Self::is_revert_marker(c) {
                    return None;
                }
                let mut covering: Option<u64> = None;
                for (marker_exec, from) in &markers {
                    if *from <= c.exec_id && c.exec_id < *marker_exec {
                        covering = Some(*marker_exec);
                    }
                }
                covering
            })
            .collect()
    }

    fn render_revert_superseded(c: &Cell, marker_exec: u64) -> String {
        format!(
            "[exec {}] [superseded by revert exec {}]",
            c.exec_id, marker_exec
        )
    }

    fn render_cell_full(c: &Cell, is_dup_scan: bool, superseded_by: Option<u64>) -> String {
        let reason = c.reason.as_deref().unwrap_or("");
        if let Some(n) = superseded_by {
            return format!(
                "[exec {}] {} cmd={} reason={:?}\n  [superseded by exec {n} write; see raw_log]",
                c.exec_id, c.tool, c.command_summary, reason
            );
        }
        if is_dup_scan {
            format!("[exec {}] {} cmd={} reason={:?} — duplicate scan output elided (see read_raw_log exec {}); {} footnotes={}", c.exec_id, c.tool, c.command_summary, reason, c.exec_id, c.output_preview.chars().take(80).collect::<String>(), c.footnotes.len())
        } else {
            let foot = if c.footnotes.is_empty() {
                String::new()
            } else {
                format!(" footnotes={:?}", c.footnotes)
            };
            format!(
                "[exec {}] {} cmd={} reason={:?}\n  {}\n{}",
                c.exec_id,
                c.tool,
                c.command_summary,
                reason,
                truncate(&c.output_preview, 600),
                foot
            )
        }
    }

    fn render_cell_summary(c: &Cell) -> String {
        let reason = c.reason.as_deref().unwrap_or("");
        let snippet: String = c
            .output_preview
            .chars()
            .take(120)
            .map(|ch| if ch == '\n' || ch == '\r' { ' ' } else { ch })
            .collect();
        let line = format!(
            "[exec {}] {} cmd={} reason={:?} — {}",
            c.exec_id, c.tool, c.command_summary, reason, snippet
        );
        line.chars().take(220).collect()
    }

    /// Render cells for model context. Duplicate bulky scan outputs are replaced
    /// with concise change notes (command retained). Raw log stays untouched.
    pub fn compacted_view(&self) -> String {
        let superseded = self.superseded_by();
        let revert_superseded = self.revert_superseded_by();
        let mut seen: HashSet<String> = HashSet::new();
        let mut lines = Vec::new();
        for (idx, c) in self.cells.iter().enumerate() {
            // Revert supersession wins over every other elision: the cell is
            // dead lineage, rendered as a single marker line (raw log and
            // notebook cells themselves are never touched).
            if let Some(marker_exec) = revert_superseded[idx] {
                lines.push(Self::render_revert_superseded(c, marker_exec));
                continue;
            }
            // G6: dup key includes an output fingerprint so a *changed*
            // output is never elided as a duplicate of the earlier one.
            let dup_key = format!(
                "{}|{}|{}",
                c.tool,
                c.command_summary,
                Self::output_fingerprint(&c.output_preview)
            );
            let is_dup_scan = matches!(c.tool.as_str(), "grep" | "glob" | "shell" | "read_file")
                && seen.contains(&dup_key);
            seen.insert(dup_key);
            lines.push(Self::render_cell_full(c, is_dup_scan, superseded[idx]));
        }
        lines.join("\n")
    }

    /// Budgeted view (G1): most-recent cells rendered full, older cells as
    /// one-line summaries (oldest omitted past the budget), total bounded by
    /// `max_chars` with an elision marker. Prevents the re-compaction loop
    /// where the boot notebook alone re-triggers the watermark.
    pub fn compacted_view_budgeted(&self, max_chars: usize) -> String {
        if max_chars == 0 || self.cells.is_empty() {
            return String::new();
        }
        let superseded = self.superseded_by();
        let revert_superseded = self.revert_superseded_by();
        let mut seen: HashSet<String> = HashSet::new();
        let mut full: Vec<String> = Vec::with_capacity(self.cells.len());
        let mut summaries: Vec<String> = Vec::with_capacity(self.cells.len());
        for (idx, c) in self.cells.iter().enumerate() {
            if let Some(marker_exec) = revert_superseded[idx] {
                let line = Self::render_revert_superseded(c, marker_exec);
                full.push(line.clone());
                summaries.push(line);
                continue;
            }
            let dup_key = format!(
                "{}|{}|{}",
                c.tool,
                c.command_summary,
                Self::output_fingerprint(&c.output_preview)
            );
            let is_dup_scan = matches!(c.tool.as_str(), "grep" | "glob" | "shell" | "read_file")
                && seen.contains(&dup_key);
            seen.insert(dup_key);
            full.push(Self::render_cell_full(c, is_dup_scan, superseded[idx]));
            summaries.push(Self::render_cell_summary(c));
        }
        let joined_full = full.join("\n");
        if joined_full.chars().count() <= max_chars {
            return joined_full;
        }
        // Reserve room for the elision marker line.
        let reserve = 220usize.min(max_chars.saturating_sub(1));
        let mut remaining = max_chars.saturating_sub(reserve);
        let n = full.len();
        let mut full_start = n;
        for i in (0..n).rev() {
            let cost = full[i].chars().count() + 1;
            if cost > remaining {
                break;
            }
            remaining -= cost;
            full_start = i;
        }
        if full_start == n {
            // Even the newest cell alone exceeds the budget: hard-truncate.
            return joined_full.chars().take(max_chars).collect();
        }
        let mut summary_start = full_start;
        for i in (0..full_start).rev() {
            let cost = summaries[i].chars().count() + 1;
            if cost > remaining {
                break;
            }
            remaining -= cost;
            summary_start = i;
        }
        let omitted = summary_start;
        let summarized = full_start - summary_start;
        let mut lines: Vec<String> = Vec::new();
        if omitted > 0 || summarized > 0 {
            lines.push(format!(
                "[… {} older cell(s) omitted; {} shown as one-line summaries above; full detail via read_slice/search/raw_log …]",
                omitted, summarized
            ));
        }
        lines.extend(summaries[summary_start..full_start].iter().cloned());
        lines.extend(full[full_start..].iter().cloned());
        let out = lines.join("\n");
        if out.chars().count() <= max_chars {
            out
        } else {
            out.chars().take(max_chars).collect()
        }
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
        nb.append_tool("grep", Some("r".into()), "grep foo", "hits1");
        let view = nb.compacted_view();
        assert!(view.contains("duplicate scan output elided"));
        assert!(view.matches("grep foo").count() >= 2);
    }
    #[test]
    fn budgeted_view_bounds_and_keeps_recent_full() {
        let (mut nb, _d) = tmp_nb("budgeted");
        for i in 0..40 {
            nb.append_tool(
                "shell",
                Some("r".into()),
                &format!("cmd {i}"),
                &"x".repeat(400),
            );
        }
        let view = nb.compacted_view_budgeted(3_000);
        assert!(
            view.chars().count() <= 3_000,
            "len {}",
            view.chars().count()
        );
        assert!(
            view.contains("omitted"),
            "elision marker missing: {view:.200}"
        );
        // most recent cell is full (400-char output present)
        assert!(view.contains(&"x".repeat(400)));
        assert!(view.contains("exec 40"));
    }
    #[test]
    fn stale_read_superseded_by_later_write() {
        let (mut nb, _d) = tmp_nb("stale");
        let read_id = nb.append_tool("read_file", Some("r".into()), "src/a.rs", "old content");
        let write_id = nb.append_tool("write_file", Some("r".into()), "src/a.rs", "wrote src/a.rs");
        let view = nb.compacted_view();
        assert!(view.contains(&format!(
            "[superseded by exec {write_id} write; see raw_log]"
        )));
        // the stale cell's own output is replaced, write cell stays visible
        assert!(!view.contains("old content"));
        assert_eq!(read_id + 1, write_id);
    }
    #[test]
    fn created_ms_set_and_first_exec_at_or_after() {
        let (mut nb, _d) = tmp_nb("createdms");
        let a = nb.append_tool("shell", Some("r".into()), "one", "o1");
        let b = nb.append_tool("shell", Some("r".into()), "two", "o2");
        let ca = nb.cell_by_exec(a).unwrap();
        assert!(ca.created_ms > 0, "created_ms must be set by record()");
        assert_eq!(ca.created_unix, ca.created_ms / 1000);
        assert!(ca.created_ms >= ca.created_unix.saturating_mul(1000));
        // Deterministic windows over the in-memory stamps.
        nb.cells[0].created_ms = 1_000;
        nb.cells[1].created_ms = 2_000;
        assert_eq!(nb.first_exec_at_or_after(0), None);
        assert_eq!(nb.first_exec_at_or_after(1_000), Some(a));
        assert_eq!(nb.first_exec_at_or_after(1_500), Some(b));
        assert_eq!(nb.first_exec_at_or_after(2_001), None);
        // Legacy fallback: created_ms == 0 uses created_unix * 1000.
        nb.cells[0].created_ms = 0;
        nb.cells[0].created_unix = 5;
        assert_eq!(nb.first_exec_at_or_after(4_000), Some(a));
        assert_eq!(nb.first_exec_at_or_after(5_001), None);
    }
    #[test]
    fn exec_id_raw_salvage_after_corruption() {
        let dir = std::env::temp_dir().join(format!("agent0-nb-salvage-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("a1")).unwrap();
        std::fs::write(dir.join("a1/notebook.json"), "{corrupt json!!").unwrap();
        std::fs::write(
            dir.join("a1/raw_log.jsonl"),
            "{\"exec_id\":41,\"raw_unstripped_output\":\"ok\"}\n{\"exec_id\": 99, \"raw_unstripped_output\": \"trunc",
        )
        .unwrap();
        let mut nb = Notebook::open("a1", &dir).unwrap();
        assert_eq!(nb.reserve(), 100);
        // load_existing: stored next=1 but raw max=41 -> 42
        std::fs::write(
            dir.join("a1/notebook.json"),
            "{\"agent_id\":\"a1\",\"cells\":[],\"next_exec_id\":1}",
        )
        .unwrap();
        std::fs::write(
            dir.join("a1/raw_log.jsonl"),
            "{\"exec_id\":41,\"raw_unstripped_output\":\"ok\"}\n",
        )
        .unwrap();
        let nb2 = Notebook::load_existing("a1", &dir).unwrap();
        assert_eq!(nb2.next_exec_id, 42);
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
    #[test]
    fn revert_marker_supersedes_cells_in_compacted_views() {
        let (mut nb, _d) = tmp_nb("revertview");
        nb.append_tool("shell", Some("r".into()), "ls", "keep me alive");
        let dead = nb.append_tool(
            "delegate",
            Some("r".into()),
            "delegate: x",
            "SECRET-DEAD-OUTPUT",
        );
        let marker = nb.append_note(
            "revert_marker",
            None,
            "revert from exec 2",
            "from_exec=2 superseded=[2] killed_groups=[group-7]",
        );
        nb.append_tool("shell", Some("r".into()), "ls again", "regenerated work");
        assert_eq!(dead, 2);
        assert_eq!(marker, 3);
        assert_eq!(nb.revert_markers(), vec![(3, 2)]);

        let view = nb.compacted_view();
        assert!(
            view.contains("[superseded by revert exec 3]"),
            "view: {view}"
        );
        assert!(!view.contains("SECRET-DEAD-OUTPUT"), "view: {view}");
        // Pre-revert and post-marker (regenerated) cells stay alive.
        assert!(view.contains("keep me alive"), "view: {view}");
        assert!(view.contains("regenerated work"), "view: {view}");
        // Immutability: the dead cell itself is untouched in the notebook.
        assert_eq!(
            nb.cell_by_exec(2).unwrap().output_preview,
            "SECRET-DEAD-OUTPUT"
        );

        let budgeted = nb.compacted_view_budgeted(100_000);
        assert!(budgeted.contains("[superseded by revert exec 3]"));
        assert!(!budgeted.contains("SECRET-DEAD-OUTPUT"));
        assert!(budgeted.contains("regenerated work"));
    }
    #[test]
    fn revert_marker_json_from_exec_parses() {
        let (mut nb, _d) = tmp_nb("revertjson");
        nb.append_tool("shell", Some("r".into()), "a", "first");
        nb.append_tool("shell", Some("r".into()), "b", "second-dead");
        nb.append_note(
            "revert_marker",
            None,
            "revert",
            "{\"from_exec\": 2, \"superseded\": [2]}",
        );
        let view = nb.compacted_view();
        assert!(
            view.contains("[superseded by revert exec 3]"),
            "view: {view}"
        );
        assert!(!view.contains("second-dead"), "view: {view}");
        assert!(view.contains("first"), "view: {view}");
    }
}
