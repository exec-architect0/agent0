//! Recurring scheduled tasks (dsh `ctx.schedule` seam).
//!
//! Tasks live in `state_dir()/schedule.json` (a JSON array, atomic
//! unique-tmp+rename writes). `compute_next` is pure: it maps a
//! kind/spec plus a `from_ms` epoch to the next firing epoch ms.
//!
//! Spec encodings:
//! - `after=<delay_secs>`   one-shot, `from + delay`
//! - `at=<epoch_ms>`        one-shot at an absolute time (past is Err)
//! - `every=<secs>`         recurring interval
//! - `daily="HH:MM"`        next UTC time-of-day, strictly after `from`
//! - `weekly="DOW HH:MM"`   DOW 0=Mon..6=Sun, strictly after `from`
//! - `cron="m h dom mon dow"` standard cron fields (dow 0=Sun..6=Sat),
//!   `*`, `*/n`, `a-b`, `a-b/n` and comma lists supported
//! - `rrule="FREQ=DAILY|WEEKLY|HOURLY;INTERVAL=n"`
//!
//! `schedule_loop` polls every 10s: due tasks with a live parent agent
//! get a manually pushed board message (from `"schedule"`); tasks
//! without one spawn a fresh main agent. One-shots (`after`/`at`) are
//! disabled after firing; recurring tasks advance via `compute_next`.
//! Internal `*_at`/`*_from` helpers take an explicit store path so
//! tests never touch the real state dir.

use crate::agent::{spawn_subagent, BoardMessage, MessageBoard, Registry, Runner};
use crate::config::{now_unix, state_dir, Config, ProviderConfig};
use crate::provider::{ToolCall, ToolDef};
use chrono::{DateTime, Datelike, Timelike, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::{watch, Mutex};

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
pub struct ScheduleTask {
    pub id: String,
    pub title: String,
    pub prompt: String,
    /// after | at | every | daily | weekly | cron | rrule
    pub kind: String,
    pub spec: String,
    pub next_ms: u64,
    pub enabled: bool,
    pub created_ms: u64,
    pub parent_agent: Option<String>,
}

fn now_ms() -> u64 {
    now_unix().saturating_mul(1000)
}

pub fn schedule_path() -> PathBuf {
    state_dir().join("schedule.json")
}

pub(crate) fn load_tasks_from(path: &Path) -> Vec<ScheduleTask> {
    match std::fs::read_to_string(path) {
        Ok(s) => serde_json::from_str(&s).unwrap_or_default(),
        Err(_) => Vec::new(),
    }
}

pub(crate) fn save_tasks_to(path: &Path, tasks: &[ScheduleTask]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp = path.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4().simple()));
    let body = serde_json::to_string(tasks).map_err(|e| e.to_string())?;
    std::fs::write(&tmp, body).map_err(|e| e.to_string())?;
    std::fs::rename(tmp, path).map_err(|e| e.to_string())?;
    Ok(())
}

// ---------------- compute_next (pure) ----------------

fn dt_from_ms(ms: u64) -> Result<DateTime<Utc>, String> {
    let signed = i64::try_from(ms).map_err(|_| format!("timestamp {ms} out of range"))?;
    DateTime::<Utc>::from_timestamp_millis(signed)
        .ok_or_else(|| format!("timestamp {ms} out of range"))
}

fn ms_from_dt(dt: DateTime<Utc>) -> Result<u64, String> {
    u64::try_from(dt.timestamp_millis()).map_err(|_| "computed timestamp before epoch".to_string())
}

fn parse_hhmm(spec: &str) -> Result<(u32, u32), String> {
    let mut parts = spec.trim().split(':');
    let hour_s = parts.next().unwrap_or("");
    let minute_s = parts.next().unwrap_or("");
    if parts.next().is_some() {
        return Err(format!("invalid time '{spec}' (expected HH:MM)"));
    }
    let hour: u32 = hour_s
        .parse()
        .map_err(|_| format!("invalid hour in '{spec}' (expected HH:MM)"))?;
    let minute: u32 = minute_s
        .parse()
        .map_err(|_| format!("invalid minute in '{spec}' (expected HH:MM)"))?;
    if hour > 23 || minute > 59 {
        return Err(format!("invalid time '{spec}' (hour 0-23, minute 0-59)"));
    }
    Ok((hour, minute))
}

fn datetime_at(dt: &DateTime<Utc>, hour: u32, minute: u32) -> Result<DateTime<Utc>, String> {
    let naive = dt
        .date_naive()
        .and_hms_opt(hour, minute, 0)
        .ok_or_else(|| format!("invalid time {hour:02}:{minute:02}"))?;
    Ok(DateTime::from_naive_utc_and_offset(naive, Utc))
}

fn parse_u64_spec(spec: &str, kind: &str) -> Result<u64, String> {
    spec.trim()
        .parse::<u64>()
        .map_err(|_| format!("invalid {kind} spec '{spec}' (expected unsigned integer)"))
}

fn add_ms(from_ms: u64, delta_ms: u64) -> Result<u64, String> {
    from_ms
        .checked_add(delta_ms)
        .ok_or_else(|| "timestamp overflow".to_string())
}

fn next_daily(spec: &str, from: DateTime<Utc>) -> Result<u64, String> {
    let (hour, minute) = parse_hhmm(spec)?;
    let today = datetime_at(&from, hour, minute)?;
    let cand = if today > from {
        today
    } else {
        today + chrono::Duration::days(1)
    };
    ms_from_dt(cand)
}

fn next_weekly(spec: &str, from: DateTime<Utc>) -> Result<u64, String> {
    let parts: Vec<&str> = spec.split_whitespace().collect();
    if parts.len() != 2 {
        return Err(format!(
            "invalid weekly spec '{spec}' (expected 'DOW HH:MM', DOW 0=Mon..6=Sun)"
        ));
    }
    let target_dow: u32 = parts[0]
        .parse()
        .map_err(|_| format!("invalid weekly DOW '{}' (0=Mon..6=Sun)", parts[0]))?;
    if target_dow > 6 {
        return Err(format!("invalid weekly DOW '{target_dow}' (0=Mon..6=Sun)"));
    }
    let (hour, minute) = parse_hhmm(parts[1])?;
    let current = from.weekday().num_days_from_monday();
    let delta = (target_dow + 7 - current) % 7;
    let mut cand = datetime_at(&from, hour, minute)? + chrono::Duration::days(i64::from(delta));
    if cand <= from {
        cand += chrono::Duration::days(7);
    }
    ms_from_dt(cand)
}

fn parse_cron_field(field: &str, min: u32, max: u32, name: &str) -> Result<BTreeSet<u32>, String> {
    let mut out: BTreeSet<u32> = BTreeSet::new();
    for raw_part in field.split(',') {
        let part = raw_part.trim();
        if part.is_empty() {
            return Err(format!("invalid cron {name} field '{field}'"));
        }
        let (base, step): (&str, u32) = match part.split_once('/') {
            Some((b, s)) => {
                let step: u32 = s
                    .parse()
                    .map_err(|_| format!("invalid step in cron {name} field '{part}'"))?;
                if step == 0 {
                    return Err(format!("invalid step 0 in cron {name} field '{part}'"));
                }
                (b, step)
            }
            None => (part, 1),
        };
        let (lo, hi): (u32, u32) = if base == "*" {
            (min, max)
        } else if let Some((a, b)) = base.split_once('-') {
            let lo: u32 = a
                .parse()
                .map_err(|_| format!("invalid range in cron {name} field '{part}'"))?;
            let hi: u32 = b
                .parse()
                .map_err(|_| format!("invalid range in cron {name} field '{part}'"))?;
            if lo > hi {
                return Err(format!(
                    "invalid range {lo}-{hi} in cron {name} field '{part}'"
                ));
            }
            (lo, hi)
        } else {
            let v: u32 = base
                .parse()
                .map_err(|_| format!("invalid value in cron {name} field '{part}'"))?;
            if step == 1 {
                (v, v)
            } else {
                (v, max)
            }
        };
        if lo < min || hi > max {
            return Err(format!(
                "cron {name} field '{part}' out of range ({min}-{max})"
            ));
        }
        let mut v = lo;
        loop {
            out.insert(v);
            match v.checked_add(step) {
                Some(next) if next <= hi => v = next,
                _ => break,
            }
        }
    }
    if out.is_empty() {
        return Err(format!("invalid cron {name} field '{field}'"));
    }
    Ok(out)
}

fn next_cron(spec: &str, from_ms: u64) -> Result<u64, String> {
    let fields: Vec<&str> = spec.split_whitespace().collect();
    if fields.len() != 5 {
        return Err(format!(
            "invalid cron spec '{spec}' (expected 'm h dom mon dow')"
        ));
    }
    let minutes = parse_cron_field(fields[0], 0, 59, "minute")?;
    let hours = parse_cron_field(fields[1], 0, 23, "hour")?;
    let doms = parse_cron_field(fields[2], 1, 31, "day-of-month")?;
    let months = parse_cron_field(fields[3], 1, 12, "month")?;
    let dows = parse_cron_field(fields[4], 0, 7, "day-of-week")?;
    let dom_star = fields[2] == "*";
    let dow_star = fields[4] == "*";

    const MINUTE_MS: u64 = 60_000;
    const MAX_ITERS: u64 = 366 * 24 * 60;
    let mut cand_ms = (from_ms / MINUTE_MS + 1) * MINUTE_MS;
    for _ in 0..MAX_ITERS {
        let dt = dt_from_ms(cand_ms)?;
        let minute_ok = minutes.contains(&dt.minute());
        let hour_ok = hours.contains(&dt.hour());
        let month_ok = months.contains(&dt.month());
        // Cron dow: 0=Sun..6=Sat; a parsed 7 also means Sunday.
        let cron_dow = dt.weekday().num_days_from_sunday();
        let dow_ok = dows.contains(&cron_dow) || (cron_dow == 0 && dows.contains(&7));
        let dom_ok = doms.contains(&dt.day());
        let day_ok = if dom_star && dow_star {
            true
        } else if dom_star {
            dow_ok
        } else if dow_star {
            dom_ok
        } else {
            dom_ok || dow_ok
        };
        if minute_ok && hour_ok && month_ok && day_ok {
            return Ok(cand_ms);
        }
        cand_ms = cand_ms
            .checked_add(MINUTE_MS)
            .ok_or_else(|| "timestamp overflow".to_string())?;
    }
    Err("cron spec has no match within 366 days".to_string())
}

fn next_rrule(spec: &str, from: DateTime<Utc>) -> Result<u64, String> {
    let mut freq: Option<String> = None;
    let mut interval: u64 = 1;
    for segment in spec.split(';') {
        let segment = segment.trim();
        if segment.is_empty() {
            continue;
        }
        let Some((key, value)) = segment.split_once('=') else {
            return Err(format!(
                "invalid rrule segment '{segment}' (expected KEY=VALUE)"
            ));
        };
        match key.trim().to_ascii_uppercase().as_str() {
            "FREQ" => freq = Some(value.trim().to_ascii_uppercase()),
            "INTERVAL" => {
                interval = value
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid rrule INTERVAL '{value}'"))?;
                if interval == 0 {
                    return Err("invalid rrule INTERVAL '0' (must be >= 1)".to_string());
                }
            }
            _ => {}
        }
    }
    let freq = freq.ok_or_else(|| format!("invalid rrule spec '{spec}' (missing FREQ)"))?;
    let unit_secs: u64 = match freq.as_str() {
        "HOURLY" => 3_600,
        "DAILY" => 86_400,
        "WEEKLY" => 604_800,
        other => {
            return Err(format!(
                "unsupported rrule FREQ '{other}' (DAILY|WEEKLY|HOURLY)"
            ))
        }
    };
    let delta = interval
        .checked_mul(unit_secs)
        .ok_or_else(|| "timestamp overflow".to_string())?;
    let delta_i64 = i64::try_from(delta).map_err(|_| "timestamp overflow".to_string())?;
    ms_from_dt(from + chrono::Duration::seconds(delta_i64))
}

/// Next firing epoch ms for `kind`/`spec`, strictly after `from_ms`
/// (except `at`, whose epoch may equal `from_ms` but never precede it).
pub fn compute_next(kind: &str, spec: &str, from_ms: u64) -> Result<u64, String> {
    let kind_norm = kind.trim().to_ascii_lowercase();
    match kind_norm.as_str() {
        "after" => {
            let secs = parse_u64_spec(spec, "after")?;
            let delta = secs
                .checked_mul(1000)
                .ok_or_else(|| "timestamp overflow".to_string())?;
            add_ms(from_ms, delta)
        }
        "at" => {
            let epoch = parse_u64_spec(spec, "at")?;
            if epoch < from_ms {
                return Err(format!("at time {epoch} is in the past (from {from_ms})"));
            }
            Ok(epoch)
        }
        "every" => {
            let secs = parse_u64_spec(spec, "every")?;
            if secs == 0 {
                return Err("invalid every spec '0' (must be >= 1 second)".to_string());
            }
            let delta = secs
                .checked_mul(1000)
                .ok_or_else(|| "timestamp overflow".to_string())?;
            add_ms(from_ms, delta)
        }
        "daily" => {
            let from = dt_from_ms(from_ms)?;
            next_daily(spec, from)
        }
        "weekly" => {
            let from = dt_from_ms(from_ms)?;
            next_weekly(spec, from)
        }
        "cron" => next_cron(spec, from_ms),
        "rrule" => {
            let from = dt_from_ms(from_ms)?;
            next_rrule(spec, from)
        }
        other => Err(format!(
            "unknown schedule kind '{other}' (after|at|every|daily|weekly|cron|rrule)"
        )),
    }
}

// ---------------- CRUD ----------------

pub(crate) fn create_task_at(
    path: &Path,
    title: &str,
    prompt: &str,
    kind: &str,
    spec: &str,
    parent_agent: Option<String>,
) -> Result<ScheduleTask, String> {
    if title.trim().is_empty() {
        return Err("title empty".to_string());
    }
    if prompt.trim().is_empty() {
        return Err("prompt empty".to_string());
    }
    let now = now_ms();
    let next_ms = compute_next(kind, spec, now)?;
    let task = ScheduleTask {
        id: format!("sched-{}", uuid::Uuid::new_v4().simple()),
        title: title.to_string(),
        prompt: prompt.to_string(),
        kind: kind.trim().to_ascii_lowercase(),
        spec: spec.trim().to_string(),
        next_ms,
        enabled: true,
        created_ms: now,
        parent_agent,
    };
    let mut tasks = load_tasks_from(path);
    tasks.push(task.clone());
    save_tasks_to(path, &tasks)?;
    Ok(task)
}

pub(crate) fn list_tasks_at(path: &Path) -> Vec<ScheduleTask> {
    load_tasks_from(path)
}

pub(crate) fn view_task_at(path: &Path, id: &str) -> Option<ScheduleTask> {
    load_tasks_from(path).into_iter().find(|t| t.id == id)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn edit_task_at(
    path: &Path,
    id: &str,
    title: Option<&str>,
    prompt: Option<&str>,
    kind: Option<&str>,
    spec: Option<&str>,
    enabled: Option<bool>,
) -> Result<ScheduleTask, String> {
    let mut tasks = load_tasks_from(path);
    let idx = tasks
        .iter()
        .position(|t| t.id == id)
        .ok_or_else(|| format!("no schedule task '{id}'"))?;
    let mut updated = tasks[idx].clone();
    if let Some(t) = title {
        if t.trim().is_empty() {
            return Err("title empty".to_string());
        }
        updated.title = t.to_string();
    }
    if let Some(p) = prompt {
        if p.trim().is_empty() {
            return Err("prompt empty".to_string());
        }
        updated.prompt = p.to_string();
    }
    if let Some(k) = kind {
        updated.kind = k.trim().to_ascii_lowercase();
    }
    if let Some(s) = spec {
        updated.spec = s.trim().to_string();
    }
    if let Some(e) = enabled {
        updated.enabled = e;
    }
    // Recompute the next firing only when the recurrence itself changed.
    if kind.is_some() || spec.is_some() {
        updated.next_ms = compute_next(&updated.kind, &updated.spec, now_ms())?;
    }
    tasks[idx] = updated.clone();
    save_tasks_to(path, &tasks)?;
    Ok(updated)
}

pub(crate) fn due_tasks_at(path: &Path, now: u64) -> Vec<ScheduleTask> {
    load_tasks_from(path)
        .into_iter()
        .filter(|t| t.enabled && t.next_ms <= now)
        .collect()
}

/// Create a schedule task; `next_ms` is computed from now. One-shots
/// (`after`/`at`) fire once; the rest recur via `compute_next`.
pub fn create_task(
    title: &str,
    prompt: &str,
    kind: &str,
    spec: &str,
    parent_agent: Option<String>,
) -> Result<ScheduleTask, String> {
    create_task_at(&schedule_path(), title, prompt, kind, spec, parent_agent)
}

pub fn list_tasks() -> Vec<ScheduleTask> {
    list_tasks_at(&schedule_path())
}

pub fn view_task(id: &str) -> Option<ScheduleTask> {
    view_task_at(&schedule_path(), id)
}

/// Patch a task. When `kind` or `spec` changes, `next_ms` is
/// recomputed from now.
pub fn edit_task(
    id: &str,
    title: Option<&str>,
    prompt: Option<&str>,
    kind: Option<&str>,
    spec: Option<&str>,
    enabled: Option<bool>,
) -> Result<ScheduleTask, String> {
    edit_task_at(&schedule_path(), id, title, prompt, kind, spec, enabled)
}

/// Enabled tasks whose `next_ms <= now_ms`.
pub fn due_tasks(now_ms: u64) -> Vec<ScheduleTask> {
    due_tasks_at(&schedule_path(), now_ms)
}

// ---------------- Firing loop ----------------

fn advance_after_fire(task: &ScheduleTask, fired_at_ms: u64) -> ScheduleTask {
    let mut next = task.clone();
    match task.kind.trim().to_ascii_lowercase().as_str() {
        "after" | "at" => {
            next.enabled = false;
        }
        _ => match compute_next(&task.kind, &task.spec, fired_at_ms) {
            Ok(ms) => next.next_ms = ms,
            Err(e) => {
                crate::elog!(
                    "[schedule {}] cannot advance ({}): {e}; disabled",
                    task.id,
                    task.kind
                );
                next.enabled = false;
            }
        },
    }
    next
}

/// Poll every 10s and fire due tasks. Tasks with a live parent agent
/// receive a manually pushed board message (`from = "schedule"`, so
/// board scoping via `can_message` is bypassed deliberately); tasks
/// without one (or whose parent no longer exists) spawn a fresh main
/// agent. Lock order is registry -> board throughout.
pub async fn schedule_loop(
    registry: Arc<Mutex<Registry>>,
    board: Arc<Mutex<MessageBoard>>,
    provider: ProviderConfig,
    config: Config,
    interrupt: watch::Receiver<bool>,
    system_prompt: String,
) {
    loop {
        tokio::time::sleep(std::time::Duration::from_secs(10)).await;
        if *interrupt.borrow() {
            break;
        }
        let fired_at = now_ms();
        let due = due_tasks(fired_at);
        for task in &due {
            let parent_exists = match &task.parent_agent {
                Some(parent) => {
                    let reg = registry.lock().await;
                    reg.agents.contains_key(parent.as_str())
                }
                None => false,
            };

            if parent_exists {
                if let Some(parent) = &task.parent_agent {
                    // Hold registry -> board (lock order invariant).
                    let reg = registry.lock().await;
                    let gid = reg
                        .agents
                        .get(parent.as_str())
                        .and_then(|a| a.job_group.clone());
                    let mut board_guard = board.lock().await;
                    board_guard.messages.push(BoardMessage {
                        original_to: None,
                        id: format!("msg-{}", uuid::Uuid::new_v4().simple()),
                        from: "schedule".to_string(),
                        to: parent.clone(),
                        group: gid,
                        body: format!("[schedule:{} {}] {}", task.id, task.title, task.prompt),
                        delivered: false,
                        created_unix: now_unix(),
                        routed_via: None,
                    });
                    if let Err(e) = board_guard.save() {
                        crate::elog!("[schedule {}] board save failed: {e:#}", task.id);
                    }
                }
            } else {
                let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
                let new_id = {
                    let mut reg = registry.lock().await;
                    reg.create_main_agent(&cwd, &task.title)
                };
                let prompt = format!("Scheduled task \"{}\":\n\n{}", task.title, task.prompt);
                if let Err(e) = spawn_subagent(
                    &new_id,
                    &prompt,
                    cwd,
                    provider.clone(),
                    config.clone(),
                    registry.clone(),
                    board.clone(),
                    interrupt.clone(),
                    system_prompt.clone(),
                    new_id.clone(),
                ) {
                    crate::elog!("[schedule {}] spawn failed: {e:#}", task.id);
                }
            }

            // Advance (or disable one-shots) so the task cannot refire
            // on the next tick regardless of delivery outcome.
            let path = schedule_path();
            let mut tasks = load_tasks_from(&path);
            if let Some(slot) = tasks.iter_mut().find(|t| t.id == task.id) {
                *slot = advance_after_fire(slot, fired_at);
            }
            if let Err(e) = save_tasks_to(&path, &tasks) {
                crate::elog!("[schedule {}] persist failed: {e}", task.id);
            }
        }
    }
}

// ---------------- Tool bridge ----------------

pub const REASON_TOOLS: &[&str] = &["schedule_create", "schedule_edit"];

fn reason_prop() -> Value {
    json!({"type":"string","description":"REQUIRED non-empty: brief decision rationale for this call, or \"nan\"/\"none\" to explicitly acknowledge a trivial/routine action. Empty/missing reason is rejected."})
}

pub fn tool_definitions() -> Vec<ToolDef> {
    let exec = |name: &str,
                desc: &str,
                mut props: serde_json::Map<String, Value>,
                required: &[&str]|
     -> ToolDef {
        props.insert("reason".to_string(), reason_prop());
        let mut req: Vec<Value> = required.iter().map(|r| json!(r)).collect();
        req.push(json!("reason"));
        ToolDef {
            name: name.into(),
            description: desc.into(),
            parameters: json!({"type":"object","properties":props,"required":req,"additionalProperties":false}),
        }
    };
    let meta = |name: &str,
                desc: &str,
                props: serde_json::Map<String, Value>,
                required: &[&str]|
     -> ToolDef {
        ToolDef {
            name: name.into(),
            description: desc.into(),
            parameters: json!({"type":"object","properties":props,"required":required,"additionalProperties":false}),
        }
    };
    let p = |pairs: &[(&str, Value)]| -> serde_json::Map<String, Value> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect()
    };
    let s = |d: &str| json!({"type":"string","description":d});
    let b = |d: &str| json!({"type":"boolean","description":d});

    vec![
        exec(
            "schedule_create",
            "Create a recurring/one-shot scheduled task. The creating agent is recorded as parent_agent and gets a board message when it fires (no parent -> fresh main agent). kind/spec: after=<delay_secs>, at=<epoch_ms>, every=<secs>, daily=HH:MM, weekly='DOW HH:MM' (0=Mon..6=Sun), cron='m h dom mon dow', rrule='FREQ=DAILY|WEEKLY|HOURLY;INTERVAL=n'. Times are UTC.",
            p(&[
                ("title", s("Short task title")),
                ("prompt", s("Prompt delivered when the task fires")),
                ("kind", s("after|at|every|daily|weekly|cron|rrule")),
                ("spec", s("Spec in the encoding for kind (see description)")),
            ]),
            &["title", "prompt", "kind", "spec"],
        ),
        meta(
            "schedule_list",
            "List all schedule tasks.",
            p(&[]),
            &[],
        ),
        meta(
            "schedule_view",
            "View one schedule task by id.",
            p(&[("task_id", s("Schedule task id"))]),
            &["task_id"],
        ),
        exec(
            "schedule_edit",
            "Patch a schedule task. Changing kind/spec recomputes next_ms from now.",
            p(&[
                ("task_id", s("Schedule task id")),
                ("title", s("Optional new title")),
                ("prompt", s("Optional new prompt")),
                ("kind", s("Optional new kind: after|at|every|daily|weekly|cron|rrule")),
                ("spec", s("Optional new spec")),
                ("enabled", b("Optional enabled flag")),
            ]),
            &["task_id"],
        ),
    ]
}

fn arg_str(args: &Value, k: &str) -> String {
    args.get(k)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

fn render_task(task: &ScheduleTask) -> String {
    serde_json::to_string_pretty(task).unwrap_or_else(|_| format!("{task:?}"))
}

/// Returns `Some(text)` for schedule tools, `None` for anything else.
/// Created tasks record the calling agent as `parent_agent`.
pub async fn execute(runner: &Runner, call: &ToolCall) -> Option<String> {
    let args = &call.arguments;
    match call.name.as_str() {
        "schedule_create" => {
            let title = arg_str(args, "title");
            let prompt = arg_str(args, "prompt");
            let kind = arg_str(args, "kind");
            let spec = arg_str(args, "spec");
            Some(
                match create_task(&title, &prompt, &kind, &spec, Some(runner.agent_id.clone())) {
                    Ok(t) => render_task(&t),
                    Err(e) => format!("ERROR: {e}"),
                },
            )
        }
        "schedule_list" => {
            let tasks = list_tasks();
            Some(serde_json::to_string_pretty(&tasks).unwrap_or_else(|_| format!("{tasks:?}")))
        }
        "schedule_view" => {
            let task_id = arg_str(args, "task_id");
            Some(match view_task(&task_id) {
                Some(t) => render_task(&t),
                None => format!("(no schedule task '{task_id}')"),
            })
        }
        "schedule_edit" => {
            let task_id = arg_str(args, "task_id");
            let title = args.get("title").and_then(|v| v.as_str());
            let prompt = args.get("prompt").and_then(|v| v.as_str());
            let kind = args.get("kind").and_then(|v| v.as_str());
            let spec = args.get("spec").and_then(|v| v.as_str());
            let enabled = args.get("enabled").and_then(|v| v.as_bool());
            Some(
                match edit_task(&task_id, title, prompt, kind, spec, enabled) {
                    Ok(t) => render_task(&t),
                    Err(e) => format!("ERROR: {e}"),
                },
            )
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 2024-01-01T00:00:00Z (a Monday); +9h = 1704099600000.
    const JAN1_0000: u64 = 1_704_067_200_000;
    const JAN1_0800: u64 = 1_704_096_000_000;
    const JAN1_0900: u64 = 1_704_099_600_000;
    const JAN1_1000: u64 = 1_704_103_200_000;

    #[test]
    fn daily_today_and_tomorrow() {
        // 08:00 -> today 09:00.
        assert_eq!(
            compute_next("daily", "09:00", JAN1_0800).unwrap(),
            JAN1_0900
        );
        // 10:00 (past today's 09:00) -> tomorrow 09:00.
        assert_eq!(
            compute_next("daily", "09:00", JAN1_1000).unwrap(),
            JAN1_0900 + 86_400_000
        );
        // Exactly at 09:00 -> strictly after, so tomorrow.
        assert_eq!(
            compute_next("daily", "09:00", JAN1_0900).unwrap(),
            JAN1_0900 + 86_400_000
        );
    }

    #[test]
    fn weekly_next_monday() {
        // From Mon 10:00, "0 09:00" (Monday) already passed -> next Monday.
        assert_eq!(
            compute_next("weekly", "0 09:00", JAN1_1000).unwrap(),
            JAN1_0900 + 7 * 86_400_000
        );
        // From Mon 08:00 -> today (Monday) 09:00.
        assert_eq!(
            compute_next("weekly", "0 09:00", JAN1_0800).unwrap(),
            JAN1_0900
        );
        // DOW 2 = Wednesday from Monday 08:00 -> Wed 09:00.
        assert_eq!(
            compute_next("weekly", "2 09:00", JAN1_0800).unwrap(),
            JAN1_0900 + 2 * 86_400_000
        );
    }

    #[test]
    fn cron_next_nine_am() {
        assert_eq!(
            compute_next("cron", "0 9 * * *", JAN1_0800).unwrap(),
            JAN1_0900
        );
        assert_eq!(
            compute_next("cron", "0 9 * * *", JAN1_1000).unwrap(),
            JAN1_0900 + 86_400_000
        );
        // Step + range/list handling: next even hour at minute 30.
        assert_eq!(
            compute_next("cron", "30 */2 * * *", JAN1_0900).unwrap(),
            JAN1_0900 + 5_400_000 // 10:30 same day
        );
        // Weekday-only (1-5): from Fri 2024-01-05 10:00 the next 09:00
        // weekday slot is Mon 2024-01-08 09:00 (Sat/Sun skipped).
        let fri_1000 = JAN1_1000 + 4 * 86_400_000;
        assert_eq!(
            compute_next("cron", "0 9 * * 1-5", fri_1000).unwrap(),
            JAN1_0900 + 7 * 86_400_000
        );
    }

    #[test]
    fn every_and_after() {
        assert_eq!(
            compute_next("every", "3600", JAN1_0000).unwrap(),
            JAN1_0000 + 3_600_000
        );
        assert_eq!(
            compute_next("after", "60", JAN1_0000).unwrap(),
            JAN1_0000 + 60_000
        );
    }

    #[test]
    fn rrule_interval_skips() {
        // DAILY INTERVAL=2 from Mon 09:00 -> Wed 09:00 (Tue skipped).
        assert_eq!(
            compute_next("rrule", "FREQ=DAILY;INTERVAL=2", JAN1_0900).unwrap(),
            JAN1_0900 + 2 * 86_400_000
        );
        assert_eq!(
            compute_next("rrule", "FREQ=WEEKLY;INTERVAL=1", JAN1_0900).unwrap(),
            JAN1_0900 + 7 * 86_400_000
        );
        assert_eq!(
            compute_next("rrule", "FREQ=HOURLY;INTERVAL=3", JAN1_0900).unwrap(),
            JAN1_0900 + 3 * 3_600_000
        );
        // Missing INTERVAL defaults to 1.
        assert_eq!(
            compute_next("rrule", "FREQ=DAILY", JAN1_0900).unwrap(),
            JAN1_0900 + 86_400_000
        );
    }

    #[test]
    fn at_future_ok_past_err() {
        assert_eq!(
            compute_next("at", "1704099600000", JAN1_0000).unwrap(),
            JAN1_0900
        );
        assert!(compute_next("at", "1704067199999", JAN1_0000).is_err());
    }

    #[test]
    fn invalid_specs_err() {
        assert!(compute_next("daily", "25:00", JAN1_0000).is_err());
        assert!(compute_next("daily", "bogus", JAN1_0000).is_err());
        assert!(compute_next("weekly", "9 09:00", JAN1_0000).is_err());
        assert!(compute_next("weekly", "09:00", JAN1_0000).is_err());
        assert!(compute_next("cron", "99 * * * *", JAN1_0000).is_err());
        assert!(compute_next("cron", "0 9 * *", JAN1_0000).is_err());
        assert!(compute_next("cron", "0 9 * * 9", JAN1_0000).is_err());
        assert!(compute_next("every", "0", JAN1_0000).is_err());
        assert!(compute_next("every", "soon", JAN1_0000).is_err());
        assert!(compute_next("rrule", "FREQ=YEARLY;INTERVAL=1", JAN1_0000).is_err());
        assert!(compute_next("rrule", "INTERVAL=2", JAN1_0000).is_err());
        assert!(compute_next("bogus-kind", "x", JAN1_0000).is_err());
    }

    #[test]
    fn crud_at_explicit_path() {
        let dir = std::env::temp_dir().join(format!(
            "agent0-schedule-test-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("schedule.json");

        let t = create_task_at(
            &path,
            "hourly ping",
            "ping",
            "every",
            "3600",
            Some("agent-1".to_string()),
        )
        .unwrap();
        assert_eq!(t.next_ms, t.created_ms + 3_600_000);
        assert_eq!(list_tasks_at(&path).len(), 1);
        assert_eq!(view_task_at(&path, &t.id).unwrap().title, "hourly ping");
        assert!(due_tasks_at(&path, t.next_ms - 1).is_empty());
        assert_eq!(due_tasks_at(&path, t.next_ms).len(), 1);

        let edited =
            edit_task_at(&path, &t.id, Some("renamed"), None, None, None, Some(false)).unwrap();
        assert_eq!(edited.title, "renamed");
        assert!(!edited.enabled);
        assert_eq!(edited.next_ms, t.next_ms); // no recurrence change -> no recompute
        assert!(due_tasks_at(&path, u64::MAX).is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
