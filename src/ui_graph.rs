//! Pure, per-chat graph model and deterministic layout for the agent graph.
//!
//! Nothing in this module touches disk, the network, or async state. The
//! graph is derived from a [`Registry`] snapshot via parent-chain reachability
//! from one chat root, plus job-group boundaries whose delegating parent and
//! at least one member are in that reachable set. Layout turns those entries
//! into fixed-width node rectangles, wrapped job-group boundaries, y bands,
//! and edges. All ordering is explicit so two calls with equal logical input
//! produce byte-identical output regardless of `HashMap` insertion order.
//!
//! Display naming (`group_num`/`display_label`/`display_full`, plus the
//! per-level `group_ordinal`/`group_ordinal_label`) is the single group
//! numbering used across the UI. `layout_graph3` is the flat layout: one
//! horizontal band per depth, simple group boxes with the lead centred
//! above its peers, and no nested containers — a group delegated by a
//! peer sits in the next band. `layout_graph3_aligned` repositions that
//! flat layout so each group box is centred under its delegator (also
//! re-exported under `v3`).

use crate::agent::{AgentStatus, JobGroupState, Registry};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

// ---------------- Model ----------------

/// Semantic role of one graph entry inside a chat subtree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphRole {
    Root,
    Subagent,
    Lead,
    Peer(usize),
    Boundary,
}

/// One vertex of a per-chat subtree. Agent entries carry `status`; boundary
/// entries carry `group_state` instead (`id` is `group:<gid>`).
#[derive(Debug, Clone)]
pub struct SubtreeEntry {
    pub id: String,
    pub role: GraphRole,
    pub depth: u32,
    pub parent: Option<String>,
    pub job_group: Option<String>,
    pub title: String,
    pub status: Option<AgentStatus>,
    pub is_monitor: bool,
    pub group_state: Option<JobGroupState>,
    /// Registry creation time (seconds). Keeps layout labels in lockstep
    /// with `display_label`/`naming_of`. Boundary entries use 0.
    pub created_unix: u64,
}

fn role_rank(role: GraphRole) -> u8 {
    match role {
        GraphRole::Boundary => 0,
        GraphRole::Root => 1,
        GraphRole::Lead => 2,
        GraphRole::Peer(_) => 3,
        GraphRole::Subagent => 4,
    }
}

/// Reachability is strictly **downward** along `AgentState.parent` from
/// `root_agent_id`: a second root in the registry is never pulled in. Parent
/// chains are walked with a visited set, so a corrupted cycle terminates.
///
/// Job groups become synthetic `Boundary` entries when their `parent_agent`
/// was reached and at least one of their members (monitor or peer) was also
/// reached. Monitor members become `Lead`, peers become `Peer(index + 1)`;
/// the chat root is `Root`; everything else reachable is `Subagent`.
pub fn chat_subtree(reg: &Registry, root_agent_id: &str) -> Vec<SubtreeEntry> {
    if !reg.agents.contains_key(root_agent_id) {
        return Vec::new();
    }

    // Reachability by parent chain only. HashMap iteration order is
    // irrelevant because every final ordering is explicit below.
    let mut visited: HashSet<String> = HashSet::new();
    visited.insert(root_agent_id.to_string());
    let mut queue: VecDeque<String> = VecDeque::new();
    queue.push_back(root_agent_id.to_string());
    while let Some(parent) = queue.pop_front() {
        for (id, agent) in &reg.agents {
            if agent.parent.as_deref() == Some(parent.as_str()) && visited.insert(id.clone()) {
                queue.push_back(id.clone());
            }
        }
    }

    // Minimum depth from the root along the same edge set (cycle-safe).
    let mut depth: HashMap<String, u32> = HashMap::new();
    depth.insert(root_agent_id.to_string(), 0);
    let mut queue: VecDeque<String> = VecDeque::new();
    queue.push_back(root_agent_id.to_string());
    while let Some(parent) = queue.pop_front() {
        let parent_depth = depth.get(&parent).copied().unwrap_or(0);
        for (id, agent) in &reg.agents {
            if agent.parent.as_deref() == Some(parent.as_str()) && !depth.contains_key(id) {
                depth.insert(id.clone(), parent_depth.saturating_add(1));
                queue.push_back(id.clone());
            }
        }
    }

    // Eligible groups: reached delegating parent AND at least one reached
    // member. Sorted by id so role assignment cannot depend on map order.
    let mut groups: Vec<&crate::agent::JobGroup> = reg
        .groups
        .values()
        .filter(|g| {
            if !visited.contains(&g.parent_agent) {
                return false;
            }
            g.monitor
                .as_deref()
                .map(|m| visited.contains(m))
                .unwrap_or(false)
                || g.peers.iter().any(|p| visited.contains(p))
        })
        .collect();
    groups.sort_by(|a, b| a.id.cmp(&b.id));

    // Role assignment. `entry` keeps the first claim so a peer listed in two
    // groups cannot flip roles based on map order.
    let mut roles: HashMap<String, GraphRole> = HashMap::new();
    roles.insert(root_agent_id.to_string(), GraphRole::Root);
    for group in &groups {
        if let Some(monitor) = &group.monitor {
            if visited.contains(monitor) {
                roles.insert(monitor.clone(), GraphRole::Lead);
            }
        }
        for (i, peer) in group.peers.iter().enumerate() {
            if visited.contains(peer) {
                roles.entry(peer.clone()).or_insert(GraphRole::Peer(i + 1));
            }
        }
    }

    let mut out: Vec<SubtreeEntry> = visited
        .iter()
        .map(|id| {
            let agent = &reg.agents[id];
            let role = roles.get(id).copied().unwrap_or(GraphRole::Subagent);
            SubtreeEntry {
                id: id.clone(),
                role,
                depth: depth.get(id).copied().unwrap_or(0),
                parent: agent.parent.clone(),
                job_group: agent.job_group.clone(),
                title: agent.title.clone(),
                status: Some(agent.status),
                is_monitor: agent.is_monitor || role == GraphRole::Lead,
                group_state: None,
                created_unix: agent.created_unix,
            }
        })
        .collect();

    for group in &groups {
        out.push(SubtreeEntry {
            id: format!("group:{}", group.id),
            role: GraphRole::Boundary,
            depth: depth.get(&group.parent_agent).copied().unwrap_or(0) + 1,
            parent: Some(group.parent_agent.clone()),
            job_group: Some(group.id.clone()),
            title: group.task.clone(),
            status: None,
            is_monitor: false,
            group_state: Some(group.state),
            created_unix: 0,
        });
    }

    out.sort_by(|a, b| {
        a.depth
            .cmp(&b.depth)
            .then(role_rank(a.role).cmp(&role_rank(b.role)))
            .then(a.id.cmp(&b.id))
    });
    out
}

// ---------------- Display naming ----------------

/// Trailing decimal number of a job-group id: `"group-12"` -> 12, an id with
/// no trailing digits -> 0. Saturates instead of overflowing on absurd ids.
pub fn group_num(gid: &str) -> u32 {
    let bytes = gid.as_bytes();
    let mut start = bytes.len();
    while start > 0 && bytes[start - 1].is_ascii_digit() {
        start -= 1;
    }
    bytes[start..].iter().fold(0u32, |num, b| {
        num.saturating_mul(10).saturating_add(u32::from(b - b'0'))
    })
}

/// 1-based per-level ordinal of `gid`: its position among the groups in
/// `reg.groups` whose parent agent is at the same level as `gid`'s parent,
/// sorted by `(group_num(gid), gid)`. This restarts at G1 on every level, so
/// a group whose global id ends in e.g. 94 is G1/G2/... within its level
/// instead of G94. A group's parent level is `reg.agents[parent].level`,
/// falling back to `fallback_parent_level` (the calling agent's
/// `level - 1`) when the parent record is missing. A `gid` with no group
/// record is ranked as a synthetic member of its fallback bucket so the
/// missing-record branch in `naming_of` still gets a stable ordinal.
fn per_level_group_ordinal(reg: &Registry, gid: &str, fallback_parent_level: u32) -> u32 {
    let parent_level = |group: &crate::agent::JobGroup| {
        reg.agents
            .get(&group.parent_agent)
            .map(|a| a.level)
            .unwrap_or(fallback_parent_level)
    };
    let target_parent_level = reg
        .groups
        .get(gid)
        .map(&parent_level)
        .unwrap_or(fallback_parent_level);
    let mut gids: Vec<&str> = reg
        .groups
        .iter()
        .filter(|(_, g)| parent_level(g) == target_parent_level)
        .map(|(key, _)| key.as_str())
        .collect();
    if !gids.contains(&gid) {
        gids.push(gid);
    }
    gids.sort_by(|a, b| group_num(a).cmp(&group_num(b)).then_with(|| a.cmp(b)));
    gids.iter()
        .position(|g| *g == gid)
        .map(|p| u32::try_from(p).unwrap_or(u32::MAX).saturating_add(1))
        .unwrap_or(1)
}

/// `(level, groupnum, idx)` for an agent, or `None` for an unknown id.
/// `groupnum` is the per-level ordinal from [`per_level_group_ordinal`]
/// (0 for the root and for plain, non-group agents).
fn naming_of(reg: &Registry, agent_id: &str) -> Option<(u32, u32, u32)> {
    let agent = reg.agents.get(agent_id)?;
    let level = agent.level;
    // Level-0 root (parentless, groupless): always A0/L0G0A0 for level 0.
    if agent.parent.is_none() && agent.job_group.is_none() {
        return Some((level, 0, 0));
    }
    if let Some(gid) = &agent.job_group {
        // Per-level ordinal (G1, G2, ... within this parent level), not the
        // global `group_num(gid)` counter embedded in the id.
        let groupnum = per_level_group_ordinal(reg, gid, level.saturating_sub(1));
        let mut siblings: Vec<&crate::agent::AgentState> = reg
            .agents
            .values()
            .filter(|a| a.job_group.as_deref() == Some(gid.as_str()))
            .collect();
        siblings.sort_by(|a, b| {
            a.created_unix
                .cmp(&b.created_unix)
                .then_with(|| a.id.cmp(&b.id))
        });
        if let Some(group) = reg.groups.get(gid) {
            let lead = group
                .monitor
                .clone()
                .or_else(|| group.peers.first().cloned());
            if lead.as_deref() == Some(agent_id) {
                return Some((level, groupnum, 0));
            }
            // Contiguous numbering: lead is A0, remaining peers are A1, A2, ...
            let mut idx: u32 = 1;
            for peer in &group.peers {
                if lead.as_deref() == Some(peer.as_str()) {
                    continue;
                }
                if peer == agent_id {
                    return Some((level, groupnum, idx));
                }
                idx = idx.saturating_add(1);
            }
            if agent.is_monitor && group.monitor.is_none() {
                return Some((level, groupnum, 0));
            }
            // Carries the gid but is not listed in the group: number after the
            // listed non-lead peers, ordered among unlisted siblings.
            let listed_nonlead = u32::try_from(
                group
                    .peers
                    .iter()
                    .filter(|p| lead.as_deref() != Some(p.as_str()))
                    .count(),
            )
            .unwrap_or(u32::MAX);
            let mut unlisted_all: Vec<&crate::agent::AgentState> = siblings
                .iter()
                .copied()
                .filter(|a| {
                    !group.peers.contains(&a.id) && group.monitor.as_deref() != Some(a.id.as_str())
                })
                .collect();
            unlisted_all.sort_by(|a, b| {
                a.created_unix
                    .cmp(&b.created_unix)
                    .then_with(|| a.id.cmp(&b.id))
            });
            let self_pos = unlisted_all
                .iter()
                .position(|a| a.id == agent_id)
                .map(|p| u32::try_from(p).unwrap_or(u32::MAX))
                .unwrap_or(0);
            return Some((
                level,
                groupnum,
                listed_nonlead.saturating_add(1).saturating_add(self_pos),
            ));
        }
        // Group record missing: lead is the (first) monitor-flagged sibling,
        // else the first sibling in creation order.
        let lead_id = siblings
            .iter()
            .find(|a| a.is_monitor)
            .or_else(|| siblings.first())
            .map(|a| a.id.clone());
        if lead_id.as_deref() == Some(agent_id) {
            return Some((level, groupnum, 0));
        }
        let pos = siblings
            .iter()
            .filter(|a| lead_id.as_deref() != Some(a.id.as_str()))
            .position(|a| a.id == agent_id)
            .map(|p| u32::try_from(p).unwrap_or(u32::MAX))
            .unwrap_or(0);
        return Some((level, groupnum, pos.saturating_add(1)));
    }
    if let Some(parent) = &agent.parent {
        let mut plain: Vec<&crate::agent::AgentState> = reg
            .agents
            .values()
            .filter(|a| a.parent.as_deref() == Some(parent.as_str()) && a.job_group.is_none())
            .collect();
        plain.sort_by(|a, b| {
            a.created_unix
                .cmp(&b.created_unix)
                .then_with(|| a.id.cmp(&b.id))
        });
        let pos = plain
            .iter()
            .position(|a| a.id == agent_id)
            .map(|p| u32::try_from(p).unwrap_or(u32::MAX))
            .unwrap_or(0);
        return Some((level, 0, pos.saturating_add(1)));
    }
    Some((level, 0, 0))
}

/// Short display label: `"A0"`, `"A1"`, ... (`"A?"` for an unknown id).
pub fn display_label(reg: &Registry, agent_id: &str) -> String {
    match naming_of(reg, agent_id) {
        Some((_, _, idx)) => format!("A{idx}"),
        None => "A?".to_string(),
    }
}

/// Full display label: `"L{lvl}G{groupnum}A{idx}"`, where `groupnum` is the
/// per-level group ordinal (so it restarts at G1 on every level; main root is
/// `"L0G0A0"` and plain agents use G0; an unknown id is `"L?G?A?"`).
pub fn display_full(reg: &Registry, agent_id: &str) -> String {
    match naming_of(reg, agent_id) {
        Some((lvl, gnum, idx)) => format!("L{lvl}G{gnum}A{idx}"),
        None => "L?G?A?".to_string(),
    }
}

/// 1-based per-level ordinal of job group `gid`: the same ordinal
/// `display_full` embeds as `G{n}` for members of `gid` (groups ranked by
/// `(group_num(gid), gid)` among those whose delegating parent sits at the
/// same level, restarting at G1 on every level). This is the ONLY group
/// numbering the UI shows; the raw counter embedded in the gid (e.g.
/// `group-94`) never reaches a label.
pub fn group_ordinal(reg: &Registry, gid: &str) -> u32 {
    let fallback_parent_level = reg
        .groups
        .get(gid)
        .and_then(|g| {
            reg.agents
                .get(&g.parent_agent)
                .map(|a| a.level)
                .or_else(|| {
                    let member = g
                        .monitor
                        .as_deref()
                        .or_else(|| g.peers.first().map(String::as_str));
                    member
                        .and_then(|mid| reg.agents.get(mid))
                        .map(|a| a.level.saturating_sub(1))
                })
        })
        .or_else(|| {
            reg.agents
                .values()
                .filter(|a| a.job_group.as_deref() == Some(gid))
                .map(|a| a.level.saturating_sub(1))
                .min()
        })
        .unwrap_or(0);
    per_level_group_ordinal(reg, gid, fallback_parent_level)
}

/// `"G{n}"` form of [`group_ordinal`], for popup titles and status strings.
pub fn group_ordinal_label(reg: &Registry, gid: &str) -> String {
    format!("G{}", group_ordinal(reg, gid))
}

fn scoped_agent_ids(reg: &Registry, root_agent_id: &str) -> std::collections::HashSet<String> {
    chat_subtree(reg, root_agent_id)
        .into_iter()
        .map(|e| e.id)
        .collect()
}

fn per_level_group_ordinal_scoped(
    reg: &Registry,
    gid: &str,
    fallback_parent_level: u32,
    scoped: &std::collections::HashSet<String>,
) -> u32 {
    let parent_level = |group: &crate::agent::JobGroup| {
        reg.agents
            .get(&group.parent_agent)
            .map(|a| a.level)
            .unwrap_or(fallback_parent_level)
    };
    let eligible = |candidate: &str| {
        candidate == gid
            || scoped.contains(candidate)
            || reg
                .groups
                .get(candidate)
                .map(|group| {
                    scoped.contains(&group.parent_agent)
                        || group
                            .monitor
                            .as_deref()
                            .map(|id| scoped.contains(id))
                            .unwrap_or(false)
                        || group.peers.iter().any(|id| scoped.contains(id))
                })
                .unwrap_or(false)
    };
    let target_parent_level = reg
        .groups
        .get(gid)
        .map(&parent_level)
        .unwrap_or(fallback_parent_level);
    let mut gids: Vec<&str> = reg
        .groups
        .iter()
        .filter(|(key, group)| parent_level(group) == target_parent_level && eligible(key.as_str()))
        .map(|(key, _)| key.as_str())
        .collect();
    if !gids.contains(&gid) {
        gids.push(gid);
    }
    gids.sort_by(|a, b| group_num(a).cmp(&group_num(b)).then_with(|| a.cmp(b)));
    gids.iter()
        .position(|g| *g == gid)
        .map(|p| u32::try_from(p).unwrap_or(u32::MAX).saturating_add(1))
        .unwrap_or(1)
}

fn naming_of_scoped(
    reg: &Registry,
    agent_id: &str,
    scoped: &std::collections::HashSet<String>,
) -> Option<(u32, u32, u32)> {
    let agent = reg.agents.get(agent_id)?;
    let level = agent.level;
    if agent.parent.is_none() && agent.job_group.is_none() {
        return Some((level, 0, 0));
    }
    if let Some(gid) = &agent.job_group {
        let groupnum = per_level_group_ordinal_scoped(reg, gid, level.saturating_sub(1), scoped);
        let mut siblings: Vec<&crate::agent::AgentState> = reg
            .agents
            .values()
            .filter(|a| a.job_group.as_deref() == Some(gid.as_str()) && scoped.contains(&a.id))
            .collect();
        siblings.sort_by(|a, b| {
            a.created_unix
                .cmp(&b.created_unix)
                .then_with(|| a.id.cmp(&b.id))
        });
        if let Some(group) = reg.groups.get(gid) {
            let lead = group
                .monitor
                .clone()
                .or_else(|| group.peers.first().cloned());
            if lead.as_deref() == Some(agent_id) {
                return Some((level, groupnum, 0));
            }
            let mut idx: u32 = 1;
            for peer in &group.peers {
                if lead.as_deref() == Some(peer.as_str()) {
                    continue;
                }
                if peer == agent_id {
                    return Some((level, groupnum, idx));
                }
                idx = idx.saturating_add(1);
            }
            if agent.is_monitor && group.monitor.is_none() {
                return Some((level, groupnum, 0));
            }
            let listed_nonlead = u32::try_from(
                group
                    .peers
                    .iter()
                    .filter(|p| lead.as_deref() != Some(p.as_str()))
                    .count(),
            )
            .unwrap_or(u32::MAX);
            let mut unlisted_all: Vec<&crate::agent::AgentState> = siblings
                .iter()
                .copied()
                .filter(|a| {
                    !group.peers.contains(&a.id) && group.monitor.as_deref() != Some(a.id.as_str())
                })
                .collect();
            unlisted_all.sort_by(|a, b| {
                a.created_unix
                    .cmp(&b.created_unix)
                    .then_with(|| a.id.cmp(&b.id))
            });
            let self_pos = unlisted_all
                .iter()
                .position(|a| a.id == agent_id)
                .map(|p| u32::try_from(p).unwrap_or(u32::MAX))
                .unwrap_or(0);
            return Some((
                level,
                groupnum,
                listed_nonlead.saturating_add(1).saturating_add(self_pos),
            ));
        }
        let lead_id = siblings
            .iter()
            .find(|a| a.is_monitor)
            .or_else(|| siblings.first())
            .map(|a| a.id.clone());
        if lead_id.as_deref() == Some(agent_id) {
            return Some((level, groupnum, 0));
        }
        let pos = siblings
            .iter()
            .filter(|a| lead_id.as_deref() != Some(a.id.as_str()))
            .position(|a| a.id == agent_id)
            .map(|p| u32::try_from(p).unwrap_or(u32::MAX))
            .unwrap_or(0);
        return Some((level, groupnum, pos.saturating_add(1)));
    }
    if let Some(parent) = &agent.parent {
        let mut plain: Vec<&crate::agent::AgentState> = reg
            .agents
            .values()
            .filter(|a| {
                a.parent.as_deref() == Some(parent.as_str())
                    && a.job_group.is_none()
                    && scoped.contains(&a.id)
            })
            .collect();
        plain.sort_by(|a, b| {
            a.created_unix
                .cmp(&b.created_unix)
                .then_with(|| a.id.cmp(&b.id))
        });
        let pos = plain
            .iter()
            .position(|a| a.id == agent_id)
            .map(|p| u32::try_from(p).unwrap_or(u32::MAX))
            .unwrap_or(0);
        return Some((level, 0, pos.saturating_add(1)));
    }
    Some((level, 0, 0))
}

pub fn display_label_scoped(reg: &Registry, root_agent_id: &str, agent_id: &str) -> String {
    let scoped = scoped_agent_ids(reg, root_agent_id);
    match naming_of_scoped(reg, agent_id, &scoped) {
        Some((_, _, idx)) => format!("A{idx}"),
        None => "A?".to_string(),
    }
}

pub fn display_full_scoped(reg: &Registry, root_agent_id: &str, agent_id: &str) -> String {
    let scoped = scoped_agent_ids(reg, root_agent_id);
    match naming_of_scoped(reg, agent_id, &scoped) {
        Some((lvl, gnum, idx)) => format!("L{lvl}G{gnum}A{idx}"),
        None => "L?G?A?".to_string(),
    }
}

pub fn group_ordinal_scoped(reg: &Registry, root_agent_id: &str, gid: &str) -> u32 {
    let scoped = scoped_agent_ids(reg, root_agent_id);
    let fallback_parent_level = reg
        .groups
        .get(gid)
        .and_then(|g| {
            reg.agents
                .get(&g.parent_agent)
                .map(|a| a.level)
                .or_else(|| {
                    let member = g
                        .monitor
                        .as_deref()
                        .or_else(|| g.peers.first().map(String::as_str));
                    member
                        .and_then(|mid| reg.agents.get(mid))
                        .map(|a| a.level.saturating_sub(1))
                })
        })
        .or_else(|| {
            reg.agents
                .values()
                .filter(|a| a.job_group.as_deref() == Some(gid) && scoped.contains(&a.id))
                .map(|a| a.level.saturating_sub(1))
                .min()
        })
        .unwrap_or(0);
    per_level_group_ordinal_scoped(reg, gid, fallback_parent_level, &scoped)
}

pub fn group_ordinal_label_scoped(reg: &Registry, root_agent_id: &str, gid: &str) -> String {
    format!("G{}", group_ordinal_scoped(reg, root_agent_id, gid))
}

// ---------------- Layout ----------------

pub const NODE_H: i32 = 3;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Rect2 {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LevelBand {
    pub level: u32,
    pub y: i32,
}

/// group id of a boundary entry (`job_group`, else the `group:` id suffix).
fn gid_ref(e: &SubtreeEntry) -> &str {
    e.job_group
        .as_deref()
        .or_else(|| e.id.strip_prefix("group:"))
        .unwrap_or(e.id.as_str())
}

/// Creation-order proxy from entries alone: trailing numeric id suffix.
/// Registry ids are allocated from a monotonic counter, so this tracks
/// `created_unix` order; ids without digits fall back to lexicographic order.
fn trailing_key(id: &str) -> u64 {
    let mut num: u64 = 0;
    let mut seen = false;
    for b in id.bytes().rev() {
        if !b.is_ascii_digit() {
            break;
        }
        seen = true;
        num = num.saturating_mul(10).saturating_add(u64::from(b - b'0'));
    }
    if seen {
        num
    } else {
        u64::MAX
    }
}

fn creation_key(e: &SubtreeEntry) -> (u64, &str) {
    // Registry naming (`naming_of`) sorts plain siblings by
    // `(created_unix, id)`; layout labels must match it exactly. Entries
    // built by hand in tests may carry created_unix=0, in which case fall
    // back to the numeric id suffix so ordering stays deterministic.
    let primary = if e.created_unix != 0 {
        e.created_unix
    } else {
        trailing_key(&e.id)
    };
    (primary, e.id.as_str())
}

fn peer_idx(e: &SubtreeEntry) -> usize {
    match e.role {
        GraphRole::Peer(n) => n,
        GraphRole::Lead => 0,
        _ => usize::MAX,
    }
}

fn lead_rank(e: &SubtreeEntry) -> u8 {
    if e.role == GraphRole::Lead {
        0
    } else if e.is_monitor {
        1
    } else if e.role == GraphRole::Peer(1) {
        2
    } else if matches!(e.role, GraphRole::Peer(_)) {
        3
    } else {
        4
    }
}

fn lead_id_of(members: &[&SubtreeEntry]) -> Option<String> {
    members
        .iter()
        .min_by(|a, b| {
            lead_rank(a)
                .cmp(&lead_rank(b))
                .then_with(|| creation_key(a).cmp(&creation_key(b)))
        })
        .map(|e| e.id.clone())
}

/// Labels derivable from entries alone (no registry), all keyed by agent id
/// except `group_ordinals`, which is keyed by raw gid.
struct ComputedLabels {
    /// Short labels: root/lead `A0`, group peers by role index (adjusted
    /// when the lead is `peers[0]`), plain children `A{1+pos}`.
    short: HashMap<String, String>,
    /// Full labels `L{depth}G{ordinal}A{idx}` (root is `L0G0A0`, plain
    /// agents use G0), mirroring `display_full`.
    full: HashMap<String, String>,
    /// Per-depth group ordinals: gid -> 1-based ordinal among the boundary
    /// gids at that boundary's depth, sorted by `(group_num(gid), gid)`.
    group_ordinals: HashMap<String, u32>,
}

/// Compute short/full labels and per-depth group ordinals from entries
/// alone. Boundary entries sit at `parent_depth + 1`, so grouping their
/// gids by `depth` and sorting by `(group_num(gid), gid)` gives the same
/// per-level ordinal as the registry-based `naming_of`: G1, G2, ... restart
/// on every depth instead of leaking the global counter out of the gid
/// (e.g. G94/G105). Agent gids with no boundary entry are ranked among
/// their own depth (merged with that depth's boundary gids) so they still
/// get a per-level ordinal rather than the global `group_num`.
fn compute_labels(entries: &[SubtreeEntry]) -> ComputedLabels {
    // Dedupe agents first-wins by id, as the layout callers do.
    let mut seen_agents: HashSet<&str> = HashSet::new();
    let mut agents: Vec<&SubtreeEntry> = Vec::new();
    for e in entries {
        if e.role != GraphRole::Boundary && seen_agents.insert(e.id.as_str()) {
            agents.push(e);
        }
    }

    let mut by_gid: HashMap<&str, Vec<&SubtreeEntry>> = HashMap::new();
    let mut plain_by_parent: HashMap<&str, Vec<&SubtreeEntry>> = HashMap::new();
    for e in agents.iter().copied() {
        if let Some(gid) = e.job_group.as_deref() {
            by_gid.entry(gid).or_default().push(e);
        }
        if e.job_group.is_none() {
            if let Some(parent) = e.parent.as_deref() {
                plain_by_parent.entry(parent).or_default().push(e);
            }
        }
    }
    for sibs in plain_by_parent.values_mut() {
        sibs.sort_by(|a, b| creation_key(a).cmp(&creation_key(b)));
    }

    let mut short: HashMap<String, String> = HashMap::new();
    for e in agents.iter().copied() {
        let label = if e.role == GraphRole::Root {
            "A0".to_string()
        } else if let Some(gid) = e.job_group.as_deref() {
            let members: &[&SubtreeEntry] = by_gid.get(gid).map(|v| v.as_slice()).unwrap_or(&[]);
            let lead = lead_id_of(members);
            if lead.as_deref() == Some(e.id.as_str()) {
                "A0".to_string()
            } else {
                match e.role {
                    GraphRole::Peer(n) => {
                        let lead_is_monitor = members
                            .iter()
                            .find(|m| lead.as_deref() == Some(m.id.as_str()))
                            .map(|m| m.role == GraphRole::Lead || m.is_monitor)
                            .unwrap_or(false);
                        if lead_is_monitor {
                            format!("A{n}")
                        } else {
                            format!("A{}", n.saturating_sub(1))
                        }
                    }
                    _ => {
                        let mut rest: Vec<&SubtreeEntry> = members
                            .iter()
                            .copied()
                            .filter(|m| lead.as_deref() != Some(m.id.as_str()))
                            .collect();
                        rest.sort_by(|a, b| {
                            peer_idx(a)
                                .cmp(&peer_idx(b))
                                .then_with(|| creation_key(a).cmp(&creation_key(b)))
                        });
                        let pos = rest.iter().position(|m| m.id == e.id).unwrap_or(0);
                        format!("A{}", pos.saturating_add(1))
                    }
                }
            }
        } else if e.role == GraphRole::Lead {
            "A0".to_string()
        } else if let GraphRole::Peer(n) = e.role {
            format!("A{n}")
        } else if let Some(parent) = e.parent.as_deref() {
            let pos = plain_by_parent
                .get(parent)
                .and_then(|sibs| sibs.iter().position(|s| s.id == e.id))
                .unwrap_or(0);
            format!("A{}", pos.saturating_add(1))
        } else {
            "A0".to_string()
        };
        short.insert(e.id.clone(), label);
    }

    // Per-depth group ordinals from boundary entries (depth = parent+1).
    let mut gids_by_depth: BTreeMap<u32, BTreeSet<String>> = BTreeMap::new();
    let mut boundary_gids: HashSet<String> = HashSet::new();
    for e in entries.iter().filter(|e| e.role == GraphRole::Boundary) {
        let gid = gid_ref(e).to_string();
        boundary_gids.insert(gid.clone());
        gids_by_depth.entry(e.depth).or_default().insert(gid);
    }
    for e in agents.iter().copied() {
        if let Some(gid) = e.job_group.as_deref() {
            if !boundary_gids.contains(gid) {
                gids_by_depth
                    .entry(e.depth)
                    .or_default()
                    .insert(gid.to_string());
            }
        }
    }
    let mut group_ordinals: HashMap<String, u32> = HashMap::new();
    for gids in gids_by_depth.values() {
        let mut sorted: Vec<&str> = gids.iter().map(String::as_str).collect();
        sorted.sort_by(|a, b| group_num(a).cmp(&group_num(b)).then_with(|| a.cmp(b)));
        for (i, gid) in sorted.iter().enumerate() {
            group_ordinals.insert(
                (*gid).to_string(),
                u32::try_from(i).unwrap_or(u32::MAX).saturating_add(1),
            );
        }
    }

    let mut full: HashMap<String, String> = HashMap::new();
    for e in agents.iter().copied() {
        let label = short
            .get(e.id.as_str())
            .cloned()
            .unwrap_or_else(|| "A0".to_string());
        let full_label = if e.role == GraphRole::Root {
            "L0G0A0".to_string()
        } else {
            let idx: u32 = label
                .strip_prefix('A')
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let gnum = e
                .job_group
                .as_deref()
                .and_then(|gid| group_ordinals.get(gid))
                .copied()
                .unwrap_or(0);
            format!("L{}G{gnum}A{idx}", e.depth)
        };
        full.insert(e.id.clone(), full_label);
    }

    ComputedLabels {
        short,
        full,
        group_ordinals,
    }
}

// ---------------- Flat layout v3 (layout_graph3) ----------------

/// One agent box in the flat v3 layout. `w` is fully determined by `label`:
/// 2 border cells + 1 spinner slot + label + 1 pad cell; `h` is always 3.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentSlot {
    pub id: String,
    pub label: String,
    pub full: String,
    pub role: GraphRole,
    pub depth: u32,
    pub status: Option<AgentStatus>,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

/// One simple group box in the flat v3 layout. The integrator draws the
/// `G{num}` title (plus worker count) on the top border row; there is no
/// title row inside the box. `gid` is the raw job-group id (also the id used
/// for the group in `GraphLayout3::edges`); `num` is the per-depth ordinal
/// of that gid (restarting at G1 on every depth), not `group_num(gid)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupSlot {
    pub gid: String,
    pub num: u32,
    pub state: JobGroupState,
    pub rect: Rect2,
    pub lead_id: String,
    pub member_ids: Vec<String>,
}

/// Flat band layout: agents and group boxes per depth band, no nesting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphLayout3 {
    pub agents: Vec<AgentSlot>,
    pub groups: Vec<GroupSlot>,
    pub bands: Vec<LevelBand>,
    pub edges: Vec<(String, String)>,
    pub extent: (i32, i32),
}

const V3_BAND_GAP_Y: i32 = 2;
const V3_SLOT_GAP_X: i32 = 3;
const V3_GROUP_PAD_X: i32 = 2;
const V3_PEER_GAP_X: i32 = 2;

fn agent_slot_w(label: &str) -> i32 {
    let n = i32::try_from(label.len()).unwrap_or(i32::MAX);
    // 2 borders + 1 spinner slot + label + 1 pad cell.
    n.saturating_add(4)
}

fn slot_label(labels: &HashMap<String, String>, id: &str) -> String {
    labels.get(id).cloned().unwrap_or_else(|| "A0".to_string())
}

fn full_label_for(
    entry: &SubtreeEntry,
    label: &str,
    full_labels: &HashMap<String, String>,
) -> String {
    // Primary source is `compute_labels`' per-depth ordinal map (root
    // `L0G0A0`, plain G0); the fallback only covers an entry that was not
    // in the slice passed to `compute_labels`, which layout callers avoid.
    match full_labels.get(entry.id.as_str()) {
        Some(full) => full.clone(),
        None if entry.role == GraphRole::Root => "L0G0A0".to_string(),
        None => {
            let idx: u32 = label
                .strip_prefix('A')
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            format!("L{}G0A{idx}", entry.depth)
        }
    }
}

fn make_slot(
    entry: &SubtreeEntry,
    labels: &HashMap<String, String>,
    full_labels: &HashMap<String, String>,
    x: i32,
    y: i32,
) -> AgentSlot {
    let label = slot_label(labels, &entry.id);
    AgentSlot {
        w: agent_slot_w(&label),
        full: full_label_for(entry, &label, full_labels),
        id: entry.id.clone(),
        label,
        role: entry.role,
        depth: entry.depth,
        status: entry.status,
        x,
        y,
        h: NODE_H,
    }
}

struct GroupPlan {
    gid: String,
    parent: String,
    depth: u32,
    state: JobGroupState,
    lead_id: String,
    peer_ids: Vec<String>,
    member_ids: Vec<String>,
    w: i32,
    h: i32,
}

/// Flat depth-band layout. Two passes: first every group's dimensions and
/// every band height are computed, then x slots are assigned per depth
/// (plain agents sorted by id first, then groups sorted by gid, groups
/// reserving the contiguous x-interval that holds their members).
///
/// Inside a group the lead gets its own row (`rect.y + 1`), centred over the
/// box, and the peers share one row below it (`rect.y + 5`):
/// `h = 1 border + 3 lead + 1 gap + 3 peers + 1 border = 9`, or `5` when
/// there are no peers beside the lead. Groups delegated by a peer are
/// placed in the next depth band — never inside the parent group's rect.
///
/// Edges are `(delegator, lead)`, `(peer, lead)` for non-lead peers,
/// `(parent, plain_child)` for non-group children, plus `(gid, lead)`
/// using the same raw gid stored in [`GroupSlot::gid`] so the integrator
/// can route the delegator line through the group box.
pub fn layout_graph3(entries: &[SubtreeEntry]) -> GraphLayout3 {
    let mut layout = GraphLayout3 {
        agents: Vec::new(),
        groups: Vec::new(),
        bands: Vec::new(),
        edges: Vec::new(),
        extent: (0, 0),
    };
    if entries.is_empty() {
        return layout;
    }

    let mut by_id: HashMap<&str, &SubtreeEntry> = HashMap::new();
    let mut boundary_by_id: HashMap<&str, &SubtreeEntry> = HashMap::new();
    for e in entries {
        if e.role == GraphRole::Boundary {
            boundary_by_id.entry(e.id.as_str()).or_insert(e);
        } else {
            by_id.entry(e.id.as_str()).or_insert(e);
        }
    }
    let ComputedLabels {
        short: labels,
        full: full_labels,
        group_ordinals,
    } = compute_labels(entries);
    let boundary_gids: HashSet<&str> = boundary_by_id.values().map(|b| gid_ref(b)).collect();

    let mut boundaries: Vec<&SubtreeEntry> = boundary_by_id.values().copied().collect();
    boundaries.sort_by(|a, b| gid_ref(a).cmp(gid_ref(b)).then_with(|| a.id.cmp(&b.id)));

    // Pass 1a: group membership and dimensions. An agent is claimed by at
    // most one group (first boundary in gid order wins).
    let mut claimed: HashSet<String> = HashSet::new();
    let mut plans: Vec<GroupPlan> = Vec::new();
    for bd in &boundaries {
        let gid = gid_ref(bd).to_string();
        let mut members: Vec<&SubtreeEntry> = by_id
            .values()
            .copied()
            .filter(|e| !claimed.contains(&e.id) && e.job_group.as_deref() == Some(gid.as_str()))
            .collect();
        if members.is_empty() {
            members = by_id
                .values()
                .copied()
                .filter(|e| {
                    !claimed.contains(&e.id)
                        && matches!(e.role, GraphRole::Lead | GraphRole::Peer(_))
                        && e.parent.as_deref() == bd.parent.as_deref()
                        && !e
                            .job_group
                            .as_deref()
                            .map(|g| boundary_gids.contains(g))
                            .unwrap_or(false)
                })
                .collect();
        }
        let lead_id_opt = lead_id_of(&members);
        let mut peer_entries: Vec<&SubtreeEntry> = members
            .iter()
            .copied()
            .filter(|e| lead_id_opt.as_deref() != Some(e.id.as_str()))
            .collect();
        peer_entries.sort_by(|a, b| {
            peer_idx(a)
                .cmp(&peer_idx(b))
                .then_with(|| creation_key(a).cmp(&creation_key(b)))
        });
        let peer_ids: Vec<String> = peer_entries.iter().map(|e| e.id.clone()).collect();
        let mut member_ids: Vec<String> = Vec::new();
        if let Some(lead) = &lead_id_opt {
            member_ids.push(lead.clone());
        }
        member_ids.extend(peer_ids.iter().cloned());
        for id in &member_ids {
            claimed.insert(id.clone());
        }

        let lead_w = lead_id_opt
            .as_deref()
            .map(|id| agent_slot_w(&slot_label(&labels, id)))
            .unwrap_or(0);
        let mut peers_row_w: i32 = 0;
        for (i, pe) in peer_entries.iter().enumerate() {
            if i > 0 {
                peers_row_w = peers_row_w.saturating_add(V3_PEER_GAP_X);
            }
            peers_row_w = peers_row_w.saturating_add(agent_slot_w(&slot_label(&labels, &pe.id)));
        }
        let w = peers_row_w.max(lead_w).saturating_add(4);
        let h = if lead_id_opt.is_none() {
            2
        } else if peer_ids.is_empty() {
            5
        } else {
            9
        };
        plans.push(GroupPlan {
            gid,
            parent: bd.parent.clone().unwrap_or_default(),
            depth: bd.depth,
            state: bd.group_state.unwrap_or(JobGroupState::Running),
            lead_id: lead_id_opt.unwrap_or_default(),
            peer_ids,
            member_ids,
            w,
            h,
        });
    }

    // Pass 1b: band heights and y positions (cumulative, +2 between bands).
    let mut band_h: BTreeMap<u32, i32> = BTreeMap::new();
    for e in by_id.values().copied() {
        if !claimed.contains(&e.id) {
            let slot = band_h.entry(e.depth).or_insert(0);
            *slot = (*slot).max(NODE_H);
        }
    }
    for p in &plans {
        let slot = band_h.entry(p.depth).or_insert(0);
        *slot = (*slot).max(p.h);
    }
    let mut band_y: HashMap<u32, i32> = HashMap::new();
    let mut prev_h: i32 = 0;
    let mut cur_y: i32 = 0;
    for (i, (depth, h)) in band_h.iter().enumerate() {
        if i > 0 {
            cur_y = cur_y.saturating_add(prev_h).saturating_add(V3_BAND_GAP_Y);
        }
        band_y.insert(*depth, cur_y);
        layout.bands.push(LevelBand {
            level: *depth,
            y: cur_y,
        });
        prev_h = *h;
    }

    // Pass 2: x slots per depth — plain agents (sorted by id) first, then
    // groups (sorted by gid; plans are already in that order).
    let mut slots: HashMap<String, AgentSlot> = HashMap::new();
    for depth in band_h.keys() {
        let y = band_y.get(depth).copied().unwrap_or(0);
        let mut cursor: i32 = 0;
        let mut plain: Vec<&SubtreeEntry> = by_id
            .values()
            .copied()
            .filter(|e| e.depth == *depth && !claimed.contains(&e.id))
            .collect();
        plain.sort_by(|a, b| a.id.cmp(&b.id));
        for e in plain {
            let slot = make_slot(e, &labels, &full_labels, cursor, y);
            cursor = cursor.saturating_add(slot.w).saturating_add(V3_SLOT_GAP_X);
            slots.insert(slot.id.clone(), slot);
        }
        for plan in plans.iter().filter(|p| p.depth == *depth) {
            let gx = cursor;
            if !plan.lead_id.is_empty() {
                let lead_w = agent_slot_w(&slot_label(&labels, &plan.lead_id));
                let lead_x = gx.saturating_add((plan.w - lead_w) / 2);
                if let Some(entry) = by_id.get(plan.lead_id.as_str()) {
                    let slot = make_slot(entry, &labels, &full_labels, lead_x, y.saturating_add(1));
                    slots.insert(slot.id.clone(), slot);
                }
            }
            let mut px = gx.saturating_add(V3_GROUP_PAD_X);
            for pid in &plan.peer_ids {
                if let Some(entry) = by_id.get(pid.as_str()) {
                    let slot = make_slot(entry, &labels, &full_labels, px, y.saturating_add(5));
                    px = px.saturating_add(slot.w).saturating_add(V3_PEER_GAP_X);
                    slots.insert(slot.id.clone(), slot);
                }
            }
            layout.groups.push(GroupSlot {
                gid: plan.gid.clone(),
                // Per-depth ordinal (G1, G2, ... at this boundary depth),
                // not the global counter embedded in the gid.
                num: group_ordinals.get(&plan.gid).copied().unwrap_or(0),
                state: plan.state,
                rect: Rect2 {
                    x: gx,
                    y,
                    w: plan.w,
                    h: plan.h,
                },
                lead_id: plan.lead_id.clone(),
                member_ids: plan.member_ids.clone(),
            });
            cursor = cursor.saturating_add(plan.w).saturating_add(V3_SLOT_GAP_X);
        }
    }

    // Edges (deduplicated, sorted).
    let mut edge_set: BTreeSet<(String, String)> = BTreeSet::new();
    for plan in &plans {
        if plan.lead_id.is_empty() || !by_id.contains_key(plan.lead_id.as_str()) {
            continue;
        }
        if !plan.parent.is_empty()
            && plan.parent != plan.lead_id
            && by_id.contains_key(plan.parent.as_str())
        {
            edge_set.insert((plan.parent.clone(), plan.lead_id.clone()));
        }
        if plan.gid != plan.lead_id {
            edge_set.insert((plan.gid.clone(), plan.lead_id.clone()));
        }
        for pid in &plan.peer_ids {
            if *pid != plan.lead_id && by_id.contains_key(pid.as_str()) {
                edge_set.insert((pid.clone(), plan.lead_id.clone()));
            }
        }
    }
    for e in by_id.values().copied() {
        if claimed.contains(&e.id) {
            continue;
        }
        if let Some(parent) = &e.parent {
            if parent.as_str() != e.id.as_str() && by_id.contains_key(parent.as_str()) {
                edge_set.insert((parent.clone(), e.id.clone()));
            }
        }
    }
    layout.edges = edge_set.into_iter().collect();

    layout.agents = slots.into_values().collect();
    layout.agents.sort_by(|a, b| {
        a.depth
            .cmp(&b.depth)
            .then(a.y.cmp(&b.y))
            .then(a.x.cmp(&b.x))
            .then(a.id.cmp(&b.id))
    });
    layout.groups.sort_by(|a, b| {
        a.rect
            .y
            .cmp(&b.rect.y)
            .then(a.rect.x.cmp(&b.rect.x))
            .then(a.gid.cmp(&b.gid))
    });

    let mut extent = (0i32, 0i32);
    for a in &layout.agents {
        extent.0 = extent.0.max(a.x.saturating_add(a.w));
        extent.1 = extent.1.max(a.y.saturating_add(a.h));
    }
    for g in &layout.groups {
        extent.0 = extent.0.max(g.rect.x.saturating_add(g.rect.w));
        extent.1 = extent.1.max(g.rect.y.saturating_add(g.rect.h));
    }
    layout.extent = extent;
    layout
}

/// Left `x` for a child of width `child_w` whose centre sits exactly on
/// `parent_cx`: `parent_cx - child_w / 2` (saturating). With this `x`,
/// `x + child_w / 2 == parent_cx` for every width parity.
pub fn aligned_child_x(parent_cx: i32, child_w: i32) -> i32 {
    parent_cx.saturating_sub(child_w / 2)
}

/// Aligned variant of [`layout_graph3`]: run the flat layout, then shift
/// each group box — rect and all member slots together, by one delta —
/// horizontally so the group rect centre lands on its delegator's centre
/// (`rect.x + rect.w / 2 == aligned_child_x(delegator_cx, rect.w) +
/// rect.w / 2`). Plain (non-group) agents keep their `layout_graph3` `x`;
/// bands, `y` coordinates and edges are unchanged.
///
/// Input is deduped by `id`, first occurrence wins, before delegating to
/// `layout_graph3`; emitted agent slots are deduped by id again (first
/// wins), as are groups by gid and member ids within a group, so a
/// duplicated-entry input cannot produce duplicate slots.
///
/// Groups are processed by ascending depth, then left-to-right within a
/// depth by desired (aligned) `x` — ties by original `rect.x`, then gid.
/// The delegator is the boundary entry's `parent` for the group's gid,
/// falling back to the lead entry's `parent`, then to a
/// `(delegator, lead)` edge; a group whose delegator has no slot keeps
/// its original `x` as the desired position. Desired positions are
/// snapshotted at the start of each depth from current delegator
/// centres, so — depths ascending — a member shifted at depth `d` is
/// seen at its new centre by a group it delegates at depth `d + 1`.
///
/// Overlap resolution only ever pushes a group right, by `V3_SLOT_GAP_X`
/// (3) past the blocking interval: a per-depth cursor (`previous group
/// right + 3`) keeps sibling group rects at one depth disjoint and in
/// processed order, and any overlap with a plain agent slot at the same
/// depth (plain slots never move) pushes past that slot's right edge
/// `+ 3`. A group therefore keeps centre == delegator centre exactly
/// unless such a push was needed. Desired positions are not clamped at
/// 0, so a group delegated by an agent near the left edge may get a
/// negative `x` (its members shift with it); `extent` is the usual
/// max-right/max-bottom edge.
pub fn layout_graph3_aligned(entries: &[SubtreeEntry]) -> GraphLayout3 {
    // Dedupe by id, first wins, so later duplicate entries cannot claim
    // slots, groups, or roles even if their other fields differ.
    let mut seen_entry_ids: HashSet<&str> = HashSet::new();
    let mut deduped: Vec<SubtreeEntry> = Vec::new();
    for entry in entries {
        if seen_entry_ids.insert(entry.id.as_str()) {
            deduped.push(entry.clone());
        }
    }
    let mut layout = layout_graph3(&deduped);

    // Defensive dedupe of the emitted layout (first wins in emitted
    // order): `layout_graph3` already keys slots by id, but the aligned
    // contract is that no duplicate agent slot ever leaves this fn.
    let mut seen_agents: HashSet<String> = HashSet::new();
    layout.agents.retain(|a| seen_agents.insert(a.id.clone()));
    let mut seen_groups: HashSet<String> = HashSet::new();
    layout.groups.retain(|g| seen_groups.insert(g.gid.clone()));
    for group in &mut layout.groups {
        let mut seen_members: HashSet<String> = HashSet::new();
        group.member_ids.retain(|m| seen_members.insert(m.clone()));
    }

    let agent_idx: HashMap<String, usize> = layout
        .agents
        .iter()
        .enumerate()
        .map(|(i, a)| (a.id.clone(), i))
        .collect();
    let group_member_ids: HashSet<String> = layout
        .groups
        .iter()
        .flat_map(|g| g.member_ids.iter().cloned())
        .collect();

    // Plain (non-group) x-intervals per depth. Plain slots never move,
    // so these are fixed obstacles for a group shifted into their band.
    let mut plain_by_depth: BTreeMap<u32, Vec<(i32, i32)>> = BTreeMap::new();
    for agent in &layout.agents {
        if !group_member_ids.contains(&agent.id) {
            plain_by_depth
                .entry(agent.depth)
                .or_default()
                .push((agent.x, agent.x.saturating_add(agent.w)));
        }
    }
    for intervals in plain_by_depth.values_mut() {
        intervals.sort_unstable();
    }

    // Delegator and depth per gid from the deduped boundary entries.
    let mut entry_by_id: HashMap<&str, &SubtreeEntry> = HashMap::new();
    let mut delegator_by_gid: HashMap<String, String> = HashMap::new();
    let mut depth_by_gid: HashMap<String, u32> = HashMap::new();
    for entry in &deduped {
        entry_by_id.entry(entry.id.as_str()).or_insert(entry);
        if entry.role == GraphRole::Boundary {
            let gid = gid_ref(entry).to_string();
            depth_by_gid.entry(gid.clone()).or_insert(entry.depth);
            if let Some(parent) = entry.parent.as_deref().filter(|p| !p.is_empty()) {
                delegator_by_gid
                    .entry(gid)
                    .or_insert_with(|| parent.to_string());
            }
        }
    }

    // Group indices bucketed by depth (ascending via BTreeMap), with
    // the pre-shift rect.x snapshot that defines left-to-right order.
    let orig_x: Vec<i32> = layout.groups.iter().map(|g| g.rect.x).collect();
    let mut groups_by_depth: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (idx, group) in layout.groups.iter().enumerate() {
        let depth = depth_by_gid
            .get(&group.gid)
            .copied()
            .or_else(|| {
                group
                    .member_ids
                    .iter()
                    .find_map(|m| entry_by_id.get(m.as_str()).map(|e| e.depth))
            })
            .or_else(|| {
                layout
                    .bands
                    .iter()
                    .find(|b| b.y == group.rect.y)
                    .map(|b| b.level)
            })
            .unwrap_or(0);
        groups_by_depth.entry(depth).or_default().push(idx);
    }

    for (depth, indices) in &groups_by_depth {
        // Desired x per group at this depth, from delegator centres as
        // of the start of the depth: delegators at shallower depths
        // already have their final x, so a member shifted at depth
        // `d - 1` is seen here at its new centre.
        let mut desired_by_idx: HashMap<usize, i32> = HashMap::new();
        for &idx in indices {
            let gid = layout.groups[idx].gid.clone();
            let lead_id = layout.groups[idx].lead_id.clone();
            let member_ids = layout.groups[idx].member_ids.clone();
            let width = layout.groups[idx].rect.w;
            let delegator = delegator_by_gid.get(&gid).cloned().or_else(|| {
                entry_by_id
                    .get(lead_id.as_str())
                    .and_then(|e| e.parent.clone())
                    .filter(|p| !p.is_empty() && p.as_str() != lead_id.as_str())
            });
            let delegator = delegator.or_else(|| {
                layout
                    .edges
                    .iter()
                    .find(|e| e.1 == lead_id && e.0 != gid && !member_ids.contains(&e.0))
                    .map(|e| e.0.clone())
            });
            let delegator_cx = delegator
                .as_deref()
                .and_then(|d| agent_idx.get(d))
                .map(|&ai| {
                    let slot = &layout.agents[ai];
                    slot.x.saturating_add(slot.w / 2)
                });
            let desired = match delegator_cx {
                Some(cx) => aligned_child_x(cx, width),
                None => layout.groups[idx].rect.x,
            };
            desired_by_idx.insert(idx, desired);
        }

        // Left-to-right by desired x (ties: original x, then gid), so
        // disjoint desired intervals keep their centres even when the
        // flat order disagrees with delegator order.
        let desired_x = |idx: usize| desired_by_idx.get(&idx).copied().unwrap_or(i32::MAX);
        let mut indices = indices.clone();
        indices.sort_by(|&a, &b| {
            desired_x(a)
                .cmp(&desired_x(b))
                .then_with(|| orig_x[a].cmp(&orig_x[b]))
                .then_with(|| layout.groups[a].gid.cmp(&layout.groups[b].gid))
        });
        let plain_intervals: &[(i32, i32)] = plain_by_depth
            .get(depth)
            .map(|v| v.as_slice())
            .unwrap_or(&[]);
        // Right edge (+ gap) of the last placed group at this depth.
        let mut next_free: Option<i32> = None;

        for idx in indices {
            let member_ids = layout.groups[idx].member_ids.clone();
            let width = layout.groups[idx].rect.w;
            let mut x = desired_by_idx
                .get(&idx)
                .copied()
                .unwrap_or_else(|| layout.groups[idx].rect.x);

            // Push right only, monotonically: past the sibling cursor,
            // then past any plain slot this interval now overlaps.
            loop {
                if let Some(cursor) = next_free.filter(|cursor| x < *cursor) {
                    x = cursor;
                    continue;
                }
                let target_right = x.saturating_add(width);
                let blocking_plain = plain_intervals
                    .iter()
                    .find(|&&(left, right_edge)| x < right_edge && left < target_right)
                    .map(|&(_, right_edge)| right_edge);
                match blocking_plain {
                    Some(plain_right) => {
                        x = plain_right.saturating_add(V3_SLOT_GAP_X);
                    }
                    None => break,
                }
            }

            let delta = x.saturating_sub(layout.groups[idx].rect.x);
            if delta != 0 {
                layout.groups[idx].rect.x = x;
                for member_id in &member_ids {
                    if let Some(&ai) = agent_idx.get(member_id) {
                        layout.agents[ai].x = layout.agents[ai].x.saturating_add(delta);
                    }
                }
            }
            let candidate = x.saturating_add(width).saturating_add(V3_SLOT_GAP_X);
            next_free = Some(match next_free {
                Some(cursor) => cursor.max(candidate),
                None => candidate,
            });
        }
    }

    layout.agents.sort_by(|a, b| {
        a.depth
            .cmp(&b.depth)
            .then(a.y.cmp(&b.y))
            .then(a.x.cmp(&b.x))
            .then(a.id.cmp(&b.id))
    });
    layout.groups.sort_by(|a, b| {
        a.rect
            .y
            .cmp(&b.rect.y)
            .then(a.rect.x.cmp(&b.rect.x))
            .then(a.gid.cmp(&b.gid))
    });

    let mut extent = (0i32, 0i32);
    for a in &layout.agents {
        extent.0 = extent.0.max(a.x.saturating_add(a.w));
        extent.1 = extent.1.max(a.y.saturating_add(a.h));
    }
    for g in &layout.groups {
        extent.0 = extent.0.max(g.rect.x.saturating_add(g.rect.w));
        extent.1 = extent.1.max(g.rect.y.saturating_add(g.rect.h));
    }
    layout.extent = extent;
    layout
}

/// Flat v3 helpers used by the TUI integrator via
/// `crate::ui_graph::{aligned_child_x, layout_graph3_aligned}`.
#[allow(unused_imports)]
pub mod v3 {
    pub use super::{aligned_child_x, layout_graph3_aligned};
}

// ---------------- View helpers ----------------

/// Graph point → screen point. Zoom is clamped to `1..=3`; arithmetic is done
/// in `i64` and only narrowed at the end, so extreme inputs saturate to
/// `i16::MAX` rather than wrapping or panicking.
pub fn screen_pos(x: i32, y: i32, offset: (i32, i32), zoom: u8, origin: (i16, i16)) -> (i16, i16) {
    let z = zoom.clamp(1, 3) as i64;
    let sx = (x as i64 - offset.0 as i64) * z + origin.0 as i64;
    let sy = (y as i64 - offset.1 as i64) * z + origin.1 as i64;
    (
        i16::try_from(sx).unwrap_or(i16::MAX),
        i16::try_from(sy).unwrap_or(i16::MAX),
    )
}

/// Largest zoom in `1..=3` whose scaled extent fits the viewport, or `1`.
pub fn fit_zoom(extent: (i32, i32), viewport: (u16, u16)) -> u8 {
    let (ew, eh) = extent;
    let (vw, vh) = (viewport.0 as i64, viewport.1 as i64);
    for z in (1..=3i64).rev() {
        if (ew as i64) * z <= vw && (eh as i64) * z <= vh {
            return z as u8;
        }
    }
    1
}

// ---------------- Tests ----------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::{AgentState, JobGroup, Registry};

    fn make_agent(
        id: &str,
        level: u32,
        parent: Option<&str>,
        job_group: Option<&str>,
        is_monitor: bool,
    ) -> AgentState {
        AgentState {
            id: id.to_string(),
            level,
            parent: parent.map(str::to_string),
            job_group: job_group.map(str::to_string),
            title: format!("title-{id}"),
            task: String::new(),
            status: AgentStatus::Running,
            cwd: "/tmp".to_string(),
            worktree: None,
            notebook_dir: String::new(),
            is_monitor,
            paused_mid_run: false,
            created_unix: 0,
            last_activity_unix: 0,
            wake_note: None,
            compact_requested: false,
        }
    }

    fn insert(reg: &mut Registry, agent: AgentState) {
        reg.agents.insert(agent.id.clone(), agent);
    }

    #[test]
    fn two_roots_only_one_subtree() {
        let mut reg = Registry::default();
        insert(&mut reg, make_agent("a", 0, None, None, false));
        insert(&mut reg, make_agent("a-child", 1, Some("a"), None, false));
        insert(&mut reg, make_agent("b", 0, None, None, false));
        insert(&mut reg, make_agent("b-child", 1, Some("b"), None, false));

        let tree_a = chat_subtree(&reg, "a");
        let ids: Vec<&str> = tree_a.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, vec!["a", "a-child"]);
        assert!(chat_subtree(&reg, "missing").is_empty());
    }

    #[test]
    fn nested_child_depth_and_roles() {
        let mut reg = Registry::default();
        insert(&mut reg, make_agent("root", 0, None, None, false));
        insert(&mut reg, make_agent("kid", 1, Some("root"), None, false));
        insert(&mut reg, make_agent("grand", 2, Some("kid"), None, false));

        let entries = chat_subtree(&reg, "root");
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].role, GraphRole::Root);
        assert_eq!(entries[0].depth, 0);
        assert_eq!(entries[1].id, "kid");
        assert_eq!(entries[1].role, GraphRole::Subagent);
        assert_eq!(entries[1].depth, 1);
        assert_eq!(entries[2].id, "grand");
        assert_eq!(entries[2].depth, 2);
        assert!(entries
            .iter()
            .all(|e| e.status == Some(AgentStatus::Running)));
    }

    #[test]
    fn cycle_terminates() {
        let mut reg = Registry::default();
        // a.parent = b and b.parent = a: a genuine parent-chain cycle.
        insert(&mut reg, make_agent("a", 0, Some("b"), None, false));
        insert(&mut reg, make_agent("b", 1, Some("a"), None, false));
        let entries = chat_subtree(&reg, "a");
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].depth, 0);
        assert_eq!(entries[1].depth, 1);
        assert_eq!(chat_subtree(&reg, "b").len(), 2);
    }

    #[test]
    fn determinism_with_shuffled_insertion() {
        let build = |reverse: bool| {
            let mut reg = Registry::default();
            let mut agents = vec![
                make_agent("root", 0, None, None, false),
                make_agent("z", 1, Some("root"), None, false),
                make_agent("a", 1, Some("root"), None, false),
                make_agent("zz", 2, Some("z"), None, false),
            ];
            if reverse {
                agents.reverse();
            }
            for agent in agents {
                insert(&mut reg, agent);
            }
            reg.groups.insert(
                "g".to_string(),
                JobGroup {
                    id: "g".to_string(),
                    parent_agent: "root".to_string(),
                    state: JobGroupState::Running,
                    monitor: Some("gm".to_string()),
                    peers: vec!["gp".to_string()],
                    task: "group task".to_string(),
                    disjoint_paths: vec![],
                    worktree_isolated: false,
                    created_unix: 0,
                },
            );
            insert(&mut reg, make_agent("gm", 1, Some("root"), Some("g"), true));
            insert(
                &mut reg,
                make_agent("gp", 1, Some("root"), Some("g"), false),
            );
            chat_subtree(&reg, "root")
        };

        let first = build(false);
        let second = build(true);
        let sig = |entries: &[SubtreeEntry]| {
            entries
                .iter()
                .map(|e| {
                    (
                        e.id.clone(),
                        e.role,
                        e.depth,
                        e.parent.clone(),
                        e.group_state,
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(sig(&first), sig(&second));
    }

    #[test]
    fn boundary_roles_from_group() {
        let mut reg = Registry::default();
        insert(&mut reg, make_agent("root", 0, None, None, false));
        insert(
            &mut reg,
            make_agent("lead", 1, Some("root"), Some("g"), true),
        );
        insert(
            &mut reg,
            make_agent("p1", 1, Some("root"), Some("g"), false),
        );
        insert(
            &mut reg,
            make_agent("p2", 1, Some("root"), Some("g"), false),
        );
        reg.groups.insert(
            "g".to_string(),
            JobGroup {
                id: "g".to_string(),
                parent_agent: "root".to_string(),
                state: JobGroupState::Running,
                monitor: Some("lead".to_string()),
                peers: vec!["p1".to_string(), "p2".to_string()],
                task: "g task".to_string(),
                disjoint_paths: vec![],
                worktree_isolated: false,
                created_unix: 0,
            },
        );
        let entries = chat_subtree(&reg, "root");
        let lead = entries.iter().find(|e| e.id == "lead").unwrap();
        assert_eq!(lead.role, GraphRole::Lead);
        assert!(lead.is_monitor);
        let p1 = entries.iter().find(|e| e.id == "p1").unwrap();
        assert_eq!(p1.role, GraphRole::Peer(1));
        let p2 = entries.iter().find(|e| e.id == "p2").unwrap();
        assert_eq!(p2.role, GraphRole::Peer(2));
        let boundary = entries.iter().find(|e| e.id == "group:g").unwrap();
        assert_eq!(boundary.role, GraphRole::Boundary);
        assert_eq!(boundary.parent.as_deref(), Some("root"));
        assert_eq!(boundary.group_state, Some(JobGroupState::Running));
    }

    #[test]
    fn fit_zoom_bounds() {
        assert_eq!(fit_zoom((10, 10), (100, 100)), 3);
        assert_eq!(fit_zoom((10, 10), (20, 20)), 2);
        assert_eq!(fit_zoom((10, 10), (10, 10)), 1);
        assert_eq!(fit_zoom((100, 100), (10, 10)), 1);
        assert!((1..=3).contains(&fit_zoom((0, 0), (0, 0))));
    }

    #[test]
    fn screen_pos_math_and_clamping() {
        assert_eq!(screen_pos(10, 20, (5, 5), 2, (100, 100)), (110, 130));
        assert_eq!(screen_pos(10, 20, (5, 5), 0, (0, 0)), (5, 15));
        assert_eq!(screen_pos(10, 20, (5, 5), 9, (0, 0)), (15, 45));
        assert_eq!(
            screen_pos(i32::MAX, i32::MAX, (0, 0), 3, (0, 0)),
            (i16::MAX, i16::MAX)
        );
    }

    // ---- naming ----

    fn reg_agent(
        reg: &mut Registry,
        id: &str,
        level: u32,
        parent: Option<&str>,
        gid: Option<&str>,
        monitor: bool,
        created: u64,
    ) {
        let mut a = make_agent(id, level, parent, gid, monitor);
        a.created_unix = created;
        insert(reg, a);
    }

    fn add_group(
        reg: &mut Registry,
        gid: &str,
        parent: &str,
        monitor: Option<&str>,
        peers: &[&str],
    ) {
        reg.groups.insert(
            gid.to_string(),
            JobGroup {
                id: gid.to_string(),
                parent_agent: parent.to_string(),
                state: JobGroupState::Running,
                monitor: monitor.map(str::to_string),
                peers: peers.iter().map(|s| s.to_string()).collect(),
                task: "t".to_string(),
                disjoint_paths: vec![],
                worktree_isolated: false,
                created_unix: 0,
            },
        );
    }

    fn rects_overlap(a: Rect2, b: Rect2) -> bool {
        a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h
    }

    #[test]
    fn group_num_parse() {
        assert_eq!(group_num("group-12"), 12);
        assert_eq!(group_num("group-1"), 1);
        assert_eq!(group_num("group-0012"), 12);
        assert_eq!(group_num("g0"), 0);
        assert_eq!(group_num("group"), 0);
        assert_eq!(group_num("group-"), 0);
        assert_eq!(group_num(""), 0);
        assert_eq!(group_num("agent-3x"), 0);
        assert_eq!(group_num("12"), 12);
    }

    #[test]
    fn naming_root_group_and_plain() {
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 10);
        reg_agent(&mut reg, "mon", 1, Some("main"), Some("group-3"), true, 20);
        reg_agent(&mut reg, "p1", 1, Some("main"), Some("group-3"), false, 21);
        reg_agent(&mut reg, "p2", 1, Some("main"), Some("group-3"), false, 22);
        add_group(&mut reg, "group-3", "main", Some("mon"), &["p1", "p2"]);
        // Plain children: created order decides numbering, not id order.
        reg_agent(&mut reg, "agent-9", 1, Some("main"), None, false, 200);
        reg_agent(&mut reg, "agent-3", 1, Some("main"), None, false, 100);

        assert_eq!(display_label(&reg, "main"), "A0");
        assert_eq!(display_full(&reg, "main"), "L0G0A0");
        assert_eq!(display_label(&reg, "mon"), "A0");
        // Per-level ordinal: group-3 is the only group whose parent is at
        // level 0, so it is G1 here (not the global G3 from its gid).
        assert_eq!(display_full(&reg, "mon"), "L1G1A0");
        assert_eq!(display_label(&reg, "p1"), "A1");
        assert_eq!(display_full(&reg, "p1"), "L1G1A1");
        assert_eq!(display_label(&reg, "p2"), "A2");
        assert_eq!(display_full(&reg, "p2"), "L1G1A2");
        // agent-3 created earlier -> A1; agent-9 later -> A2 (group members excluded).
        assert_eq!(display_label(&reg, "agent-3"), "A1");
        assert_eq!(display_full(&reg, "agent-3"), "L1G0A1");
        assert_eq!(display_label(&reg, "agent-9"), "A2");
        assert_eq!(display_full(&reg, "agent-9"), "L1G0A2");
        assert_eq!(display_label(&reg, "missing"), "A?");
        assert_eq!(display_full(&reg, "missing"), "L?G?A?");
    }

    #[test]
    fn naming_no_monitor_and_nested_full() {
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        // Single-peer group without monitor: the peer is the lead (A0).
        reg_agent(&mut reg, "solo", 1, Some("main"), Some("group-7"), false, 2);
        add_group(&mut reg, "group-7", "main", None, &["solo"]);
        assert_eq!(display_label(&reg, "solo"), "A0");
        // solo's full label is asserted below, after group-1 is added: the
        // per-level ordinal depends on which same-level groups exist.

        // Nested: p1 (in group-1) delegates group-2; members are level 2.
        reg_agent(&mut reg, "mon1", 1, Some("main"), Some("group-1"), true, 3);
        reg_agent(&mut reg, "p1", 1, Some("main"), Some("group-1"), false, 4);
        add_group(&mut reg, "group-1", "main", Some("mon1"), &["p1"]);
        reg_agent(&mut reg, "mon2", 2, Some("p1"), Some("group-2"), true, 5);
        reg_agent(&mut reg, "np1", 2, Some("p1"), Some("group-2"), false, 6);
        reg_agent(&mut reg, "np2", 2, Some("p1"), Some("group-2"), false, 7);
        add_group(&mut reg, "group-2", "p1", Some("mon2"), &["np1", "np2"]);
        // group-2 is the only group whose parent (p1) is at level 1, so the
        // ordinal restarts at G1 on this level (not the global G2).
        assert_eq!(display_full(&reg, "mon2"), "L2G1A0");
        assert_eq!(display_full(&reg, "np1"), "L2G1A1");
        assert_eq!(display_full(&reg, "np2"), "L2G1A2");
        assert_eq!(display_label(&reg, "p1"), "A1");
        assert_eq!(display_full(&reg, "p1"), "L1G1A1");
        // Per-level ordinal: at parent level 0 the groups sorted by
        // (group_num, gid) are group-1 (G1) then group-7 (G2) -- not G7.
        assert_eq!(display_full(&reg, "solo"), "L1G2A0");
    }

    #[test]
    fn naming_per_level_group_ordinals_restart() {
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        // Two groups at the same level (both delegated by main, level 0):
        // per-level ordinals are G1/G2 regardless of the global numbers
        // embedded in the gids (94 and 105).
        reg_agent(
            &mut reg,
            "mon94",
            1,
            Some("main"),
            Some("group-94"),
            true,
            2,
        );
        reg_agent(&mut reg, "p94", 1, Some("main"), Some("group-94"), false, 3);
        add_group(&mut reg, "group-94", "main", Some("mon94"), &["p94"]);
        reg_agent(
            &mut reg,
            "mon105",
            1,
            Some("main"),
            Some("group-105"),
            true,
            4,
        );
        reg_agent(
            &mut reg,
            "p105",
            1,
            Some("main"),
            Some("group-105"),
            false,
            5,
        );
        add_group(&mut reg, "group-105", "main", Some("mon105"), &["p105"]);
        // A group at the next level (delegated by p105, level 1) restarts
        // at G1 even though its gid number is 999.
        reg_agent(
            &mut reg,
            "mon999",
            2,
            Some("p105"),
            Some("group-999"),
            true,
            6,
        );
        reg_agent(
            &mut reg,
            "p999",
            2,
            Some("p105"),
            Some("group-999"),
            false,
            7,
        );
        add_group(&mut reg, "group-999", "p105", Some("mon999"), &["p999"]);
        // Plain (non-group) agents keep their A{1+pos} labels with G0.
        reg_agent(&mut reg, "plain1", 1, Some("main"), None, false, 8);

        assert_eq!(display_full(&reg, "mon94"), "L1G1A0");
        assert_eq!(display_full(&reg, "p94"), "L1G1A1");
        assert_eq!(display_label(&reg, "mon105"), "A0");
        assert_eq!(display_full(&reg, "mon105"), "L1G2A0");
        assert_eq!(display_full(&reg, "p105"), "L1G2A1");
        assert_eq!(display_full(&reg, "mon999"), "L2G1A0");
        assert_eq!(display_full(&reg, "p999"), "L2G1A1");
        assert_eq!(display_label(&reg, "plain1"), "A1");
        assert_eq!(display_full(&reg, "plain1"), "L1G0A1");
    }

    // ---- layout_graph3 ----

    fn slot_opt<'x>(layout: &'x GraphLayout3, id: &str) -> Option<&'x AgentSlot> {
        layout.agents.iter().find(|a| a.id == id)
    }

    fn slot_by_id<'x>(layout: &'x GraphLayout3, id: &str) -> &'x AgentSlot {
        slot_opt(layout, id).expect("slot present")
    }

    fn group_by_gid<'x>(layout: &'x GraphLayout3, gid: &str) -> &'x GroupSlot {
        layout
            .groups
            .iter()
            .find(|g| g.gid == gid)
            .expect("group present")
    }

    fn slot_cx(a: &AgentSlot) -> i32 {
        a.x + a.w / 2
    }

    fn group_cx(g: &GroupSlot) -> i32 {
        g.rect.x + g.rect.w / 2
    }

    fn assert_layout3_invariants(layout: &GraphLayout3) {
        let mut seen = HashSet::new();
        for a in &layout.agents {
            assert!(seen.insert(a.id.clone()), "duplicate slot {}", a.id);
            let expect_w = i32::try_from(a.label.len()).unwrap() + 4;
            assert_eq!(a.w, expect_w, "slot {} width from label", a.id);
            assert_eq!(a.h, 3, "slot {} height", a.id);
        }
        for (i, a) in layout.agents.iter().enumerate() {
            for b in &layout.agents[(i + 1)..] {
                let ra = Rect2 {
                    x: a.x,
                    y: a.y,
                    w: a.w,
                    h: a.h,
                };
                let rb = Rect2 {
                    x: b.x,
                    y: b.y,
                    w: b.w,
                    h: b.h,
                };
                assert!(
                    !rects_overlap(ra, rb),
                    "agent slots {} and {} overlap",
                    a.id,
                    b.id
                );
            }
        }
        // No duplicate agent slots, and every group member appears exactly
        // once across all groups (claimed by a single group, one slot).
        let mut seen_members: HashSet<String> = HashSet::new();
        for g in &layout.groups {
            assert!(!g.lead_id.is_empty() || g.member_ids.is_empty());
            if g.member_ids.len() > 1 {
                assert_eq!(g.rect.h, 9, "group {} height with peers", g.gid);
            } else if g.member_ids.len() == 1 {
                assert_eq!(g.rect.h, 5, "group {} height lead only", g.gid);
            }
            for mid in &g.member_ids {
                assert!(
                    seen_members.insert(mid.clone()),
                    "member {} claimed by more than one group",
                    mid
                );
                assert_eq!(
                    layout.agents.iter().filter(|a| a.id == *mid).count(),
                    1,
                    "member {} must have exactly one slot",
                    mid
                );
                let s = slot_by_id(layout, mid);
                assert!(
                    s.x >= g.rect.x && s.x + s.w <= g.rect.x + g.rect.w,
                    "member {} outside x-range of group {}",
                    mid,
                    g.gid
                );
                assert!(
                    s.x >= g.rect.x
                        && s.y >= g.rect.y
                        && s.x + s.w <= g.rect.x + g.rect.w
                        && s.y + s.h <= g.rect.y + g.rect.h,
                    "member {} escapes group {}",
                    mid,
                    g.gid
                );
            }
            if !g.lead_id.is_empty() {
                let lead = slot_by_id(layout, &g.lead_id);
                let lead_cx = lead.x + lead.w / 2;
                let group_cx = g.rect.x + g.rect.w / 2;
                assert!(
                    (lead_cx - group_cx).abs() <= 1,
                    "lead {} not centred in group {} ({} vs {})",
                    g.lead_id,
                    g.gid,
                    lead_cx,
                    group_cx
                );
                assert_eq!(lead.y, g.rect.y + 1, "lead row in group {}", g.gid);
            }
        }
        for w in layout.bands.windows(2) {
            assert!(w[0].level < w[1].level);
            assert!(w[0].y < w[1].y, "band y must increase");
        }
        for w in layout.edges.windows(2) {
            assert!(w[0] < w[1], "edges must be sorted and deduplicated");
        }
        let ex = layout
            .agents
            .iter()
            .map(|a| a.x + a.w)
            .chain(layout.groups.iter().map(|g| g.rect.x + g.rect.w))
            .max()
            .unwrap_or(0);
        let ey = layout
            .agents
            .iter()
            .map(|a| a.y + a.h)
            .chain(layout.groups.iter().map(|g| g.rect.y + g.rect.h))
            .max()
            .unwrap_or(0);
        assert_eq!(layout.extent, (ex, ey));
    }

    #[test]
    fn group_ordinal_matches_display_full_and_layout3() {
        // Two groups at the same level (global gid numbers 94/105) plus a
        // nested group (999): every surface must agree on the per-level
        // ordinal -- group_ordinal_label, the G{n} inside display_full,
        // the layout3 AgentSlot.full, and layout3 GroupSlot.num.
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        reg_agent(
            &mut reg,
            "mon94",
            1,
            Some("main"),
            Some("group-94"),
            true,
            2,
        );
        reg_agent(&mut reg, "p94", 1, Some("main"), Some("group-94"), false, 3);
        add_group(&mut reg, "group-94", "main", Some("mon94"), &["p94"]);
        reg_agent(
            &mut reg,
            "mon105",
            1,
            Some("main"),
            Some("group-105"),
            true,
            4,
        );
        reg_agent(
            &mut reg,
            "p105",
            1,
            Some("main"),
            Some("group-105"),
            false,
            5,
        );
        add_group(&mut reg, "group-105", "main", Some("mon105"), &["p105"]);
        reg_agent(
            &mut reg,
            "mon999",
            2,
            Some("p105"),
            Some("group-999"),
            true,
            6,
        );
        reg_agent(
            &mut reg,
            "p999",
            2,
            Some("p105"),
            Some("group-999"),
            false,
            7,
        );
        add_group(&mut reg, "group-999", "p105", Some("mon999"), &["p999"]);

        let entries = chat_subtree(&reg, "main");
        let layout = layout_graph3(&entries);

        for (gid, lead, expect_g, expect_full) in [
            ("group-94", "mon94", "G1", "L1G1A0"),
            ("group-105", "mon105", "G2", "L1G2A0"),
            ("group-999", "mon999", "G1", "L2G1A0"),
        ] {
            assert_eq!(group_ordinal_label(&reg, gid), expect_g, "label {gid}");
            assert_eq!(
                group_by_gid(&layout, gid).num,
                group_ordinal(&reg, gid),
                "layout3 num {gid}"
            );
            assert_eq!(display_full(&reg, lead), expect_full, "full {lead}");
            assert!(
                display_full(&reg, lead).contains(expect_g),
                "display_full {lead} carries {expect_g}"
            );
            assert_eq!(
                slot_by_id(&layout, lead).full,
                display_full(&reg, lead),
                "layout3 slot full {lead}"
            );
        }
    }

    #[test]
    fn layout3_empty_and_root_only() {
        let empty = layout_graph3(&[]);
        assert!(empty.agents.is_empty() && empty.groups.is_empty() && empty.bands.is_empty());
        assert!(empty.edges.is_empty());
        assert_eq!(empty.extent, (0, 0));

        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        let entries = chat_subtree(&reg, "main");
        let layout = layout_graph3(&entries);
        assert_layout3_invariants(&layout);
        assert_eq!(layout.agents.len(), 1);
        let root = slot_by_id(&layout, "main");
        assert_eq!(root.label, "A0");
        assert_eq!(root.full, "L0G0A0");
        assert_eq!(root.role, GraphRole::Root);
        assert_eq!(
            (root.x, root.y, root.w, root.h, root.depth),
            (0, 0, 6, 3, 0)
        );
        assert!(layout.groups.is_empty() && layout.edges.is_empty());
        assert_eq!(layout.bands, vec![LevelBand { level: 0, y: 0 }]);
        assert_eq!(layout.extent, (6, 3));
    }

    #[test]
    fn layout3_group_lead_centered_and_edges() {
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        reg_agent(&mut reg, "mon", 1, Some("main"), Some("group-3"), true, 2);
        reg_agent(&mut reg, "p1", 1, Some("main"), Some("group-3"), false, 3);
        reg_agent(&mut reg, "p2", 1, Some("main"), Some("group-3"), false, 4);
        add_group(&mut reg, "group-3", "main", Some("mon"), &["p1", "p2"]);
        let entries = chat_subtree(&reg, "main");
        let layout = layout_graph3(&entries);
        assert_layout3_invariants(&layout);

        let group = group_by_gid(&layout, "group-3");
        // Per-depth ordinal: sole group at depth 1, so G1 (not global G3).
        assert_eq!(group.num, 1);
        assert_eq!(group.state, JobGroupState::Running);
        assert_eq!(group.lead_id, "mon");
        assert_eq!(group.member_ids, vec!["mon", "p1", "p2"]);
        assert_eq!(
            group.rect,
            Rect2 {
                x: 0,
                y: 5,
                w: 18,
                h: 9
            }
        );

        let lead = slot_by_id(&layout, "mon");
        assert_eq!((lead.x, lead.y), (6, 6));
        assert_eq!(lead.label, "A0");
        assert_eq!(lead.full, "L1G1A0");
        let p1 = slot_by_id(&layout, "p1");
        let p2 = slot_by_id(&layout, "p2");
        assert_eq!(
            (p1.x, p1.y, p1.label.as_str(), p1.full.as_str()),
            (2, 10, "A1", "L1G1A1")
        );
        assert_eq!(
            (p2.x, p2.y, p2.label.as_str(), p2.full.as_str()),
            (10, 10, "A2", "L1G1A2")
        );

        assert_eq!(
            layout.edges,
            vec![
                ("group-3".to_string(), "mon".to_string()),
                ("main".to_string(), "mon".to_string()),
                ("p1".to_string(), "mon".to_string()),
                ("p2".to_string(), "mon".to_string()),
            ]
        );
        assert_eq!(layout.extent, (18, 14));
    }

    #[test]
    fn layout3_nested_group_flat_below_parent() {
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        reg_agent(&mut reg, "mon1", 1, Some("main"), Some("group-1"), true, 2);
        reg_agent(&mut reg, "p1", 1, Some("main"), Some("group-1"), false, 3);
        reg_agent(&mut reg, "p2", 1, Some("main"), Some("group-1"), false, 4);
        add_group(&mut reg, "group-1", "main", Some("mon1"), &["p1", "p2"]);
        reg_agent(&mut reg, "mon2", 2, Some("p1"), Some("group-2"), true, 5);
        reg_agent(&mut reg, "np1", 2, Some("p1"), Some("group-2"), false, 6);
        reg_agent(&mut reg, "np2", 2, Some("p1"), Some("group-2"), false, 7);
        add_group(&mut reg, "group-2", "p1", Some("mon2"), &["np1", "np2"]);
        reg_agent(&mut reg, "pplain", 2, Some("p1"), None, false, 8);

        let entries = chat_subtree(&reg, "main");
        let layout = layout_graph3(&entries);
        assert_layout3_invariants(&layout);

        let outer = group_by_gid(&layout, "group-1");
        let inner = group_by_gid(&layout, "group-2");
        // Flat bands: the inner group is NOT inside the outer rect; it sits
        // in the next band, below the outer box.
        assert!(
            !(inner.rect.x >= outer.rect.x
                && inner.rect.y >= outer.rect.y
                && inner.rect.x + inner.rect.w <= outer.rect.x + outer.rect.w
                && inner.rect.y + inner.rect.h <= outer.rect.y + outer.rect.h),
            "nested group must not be contained in parent group"
        );
        assert!(inner.rect.y >= outer.rect.y + outer.rect.h + V3_BAND_GAP_Y);
        assert_eq!(slot_by_id(&layout, "p1").depth, 1);
        assert_eq!(slot_by_id(&layout, "mon2").depth, 2);
        assert_eq!(slot_by_id(&layout, "np1").depth, 2);
        assert_eq!(slot_by_id(&layout, "mon2").label, "A0");
        assert_eq!(slot_by_id(&layout, "np1").label, "A1");
        // Per-depth ordinals restart: sole group at depth 1 and sole group
        // at depth 2 are both G1 in GroupSlot.num and in AgentSlot.full.
        assert_eq!(outer.num, 1);
        assert_eq!(inner.num, 1);
        assert_eq!(slot_by_id(&layout, "mon1").full, "L1G1A0");
        assert_eq!(slot_by_id(&layout, "mon2").full, "L2G1A0");
        assert_eq!(slot_by_id(&layout, "np1").full, "L2G1A1");
        // Plain agents at a depth come before groups at that depth.
        assert_eq!(slot_by_id(&layout, "pplain").x, 0);
        assert_eq!(inner.rect.x, 9);
        assert!(layout
            .edges
            .contains(&("p1".to_string(), "mon2".to_string())));
        assert!(layout
            .edges
            .contains(&("group-2".to_string(), "mon2".to_string())));
        assert!(layout
            .edges
            .contains(&("np1".to_string(), "mon2".to_string())));
        assert!(layout
            .edges
            .contains(&("p1".to_string(), "pplain".to_string())));
        let levels: Vec<u32> = layout.bands.iter().map(|b| b.level).collect();
        assert_eq!(levels, vec![0, 1, 2]);
    }

    #[test]
    fn layout3_plain_first_sorted_by_id_then_groups() {
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        // Created earlier but sorts later by id: placement is by id.
        reg_agent(&mut reg, "zplain", 1, Some("main"), None, false, 2);
        reg_agent(&mut reg, "aplain", 1, Some("main"), None, false, 3);
        reg_agent(&mut reg, "mon", 1, Some("main"), Some("group-4"), true, 4);
        reg_agent(&mut reg, "p1", 1, Some("main"), Some("group-4"), false, 5);
        add_group(&mut reg, "group-4", "main", Some("mon"), &["p1"]);

        let entries = chat_subtree(&reg, "main");
        let layout = layout_graph3(&entries);
        assert_layout3_invariants(&layout);

        let a = slot_by_id(&layout, "aplain");
        let z = slot_by_id(&layout, "zplain");
        let group = group_by_gid(&layout, "group-4");
        assert_eq!(a.x, 0);
        assert_eq!(z.x, a.w + 3);
        assert_eq!(group.rect.x, z.x + z.w + 3);
        assert_eq!(a.y, group.rect.y);
        assert_eq!(z.y, group.rect.y);
        // Labels keep creation order even though placement is by id.
        assert_eq!(z.label, "A1");
        assert_eq!(a.label, "A2");
        assert!(layout
            .edges
            .contains(&("main".to_string(), "aplain".to_string())));
        assert!(layout
            .edges
            .contains(&("main".to_string(), "mon".to_string())));
    }

    #[test]
    fn layout3_two_groups_same_depth_sorted_by_gid() {
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        reg_agent(&mut reg, "mon2", 1, Some("main"), Some("group-2"), true, 2);
        reg_agent(&mut reg, "p2", 1, Some("main"), Some("group-2"), false, 3);
        add_group(&mut reg, "group-2", "main", Some("mon2"), &["p2"]);
        reg_agent(
            &mut reg,
            "mon10",
            1,
            Some("main"),
            Some("group-10"),
            true,
            4,
        );
        reg_agent(&mut reg, "p10", 1, Some("main"), Some("group-10"), false, 5);
        add_group(&mut reg, "group-10", "main", Some("mon10"), &["p10"]);

        let entries = chat_subtree(&reg, "main");
        let layout = layout_graph3(&entries);
        assert_layout3_invariants(&layout);

        let gids: Vec<&str> = layout.groups.iter().map(|g| g.gid.as_str()).collect();
        assert_eq!(gids, vec!["group-10", "group-2"]);
        let first = group_by_gid(&layout, "group-10");
        let second = group_by_gid(&layout, "group-2");
        // Placement order above is lexicographic by gid, but GroupSlot.num
        // is the per-depth ordinal sorted by (group_num, gid): group-2 is
        // G1 and group-10 is G2 at this depth (not global 2/10).
        assert_eq!(first.num, 2);
        assert_eq!(second.num, 1);
        assert_eq!(slot_by_id(&layout, "mon10").full, "L1G2A0");
        assert_eq!(slot_by_id(&layout, "mon2").full, "L1G1A0");
        assert_eq!(first.rect.x, 0);
        assert_eq!(second.rect.x, first.rect.x + first.rect.w + 3);
        assert_eq!(first.rect.y, second.rect.y);
    }

    #[test]
    fn layout3_fourteen_peers_single_wide_row() {
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 0);
        reg_agent(&mut reg, "mon", 1, Some("main"), Some("group-9"), true, 0);
        let mut peer_ids: Vec<String> = Vec::new();
        for i in 0..14 {
            let pid = format!("peer{i}");
            reg_agent(
                &mut reg,
                &pid,
                1,
                Some("main"),
                Some("group-9"),
                false,
                i as u64 + 1,
            );
            peer_ids.push(pid);
        }
        let peer_refs: Vec<&str> = peer_ids.iter().map(|s| s.as_str()).collect();
        add_group(&mut reg, "group-9", "main", Some("mon"), &peer_refs);

        let entries = chat_subtree(&reg, "main");
        let layout = layout_graph3(&entries);
        assert_layout3_invariants(&layout);

        let group = group_by_gid(&layout, "group-9");
        assert_eq!(group.member_ids.len(), 15);
        assert!(group.rect.w > 64, "peers row must not wrap at 64");
        let lead_y = slot_by_id(&layout, "mon").y;
        let mut prev_x: Option<i32> = None;
        for pid in &peer_ids {
            let s = slot_by_id(&layout, pid);
            assert_eq!(s.y, lead_y + 4, "all peers share one row");
            if let Some(px) = prev_x {
                assert!(s.x > px, "peers advance left to right");
            }
            prev_x = Some(s.x);
        }
        assert_eq!(layout.extent.0, group.rect.x + group.rect.w);
    }

    #[test]
    fn layout3_no_monitor_single_peer() {
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        reg_agent(&mut reg, "solo", 1, Some("main"), Some("group-5"), false, 2);
        add_group(&mut reg, "group-5", "main", None, &["solo"]);
        let entries = chat_subtree(&reg, "main");
        let layout = layout_graph3(&entries);
        assert_layout3_invariants(&layout);

        let group = group_by_gid(&layout, "group-5");
        assert_eq!(group.lead_id, "solo");
        assert_eq!(group.member_ids, vec!["solo"]);
        assert_eq!(group.rect.h, 5);
        // Sole group at depth 1: per-depth ordinal G1 (not global G5).
        assert_eq!(group.num, 1);
        let solo = slot_by_id(&layout, "solo");
        assert_eq!(solo.label, "A0");
        assert_eq!(solo.full, "L1G1A0");
        assert_eq!(solo.y, group.rect.y + 1);
        assert!(layout
            .edges
            .contains(&("group-5".to_string(), "solo".to_string())));
        assert!(layout
            .edges
            .contains(&("main".to_string(), "solo".to_string())));
    }

    #[test]
    fn layout3_group_num_per_depth_ordinals_restart() {
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        reg_agent(
            &mut reg,
            "mon94",
            1,
            Some("main"),
            Some("group-94"),
            true,
            2,
        );
        reg_agent(&mut reg, "p94", 1, Some("main"), Some("group-94"), false, 3);
        add_group(&mut reg, "group-94", "main", Some("mon94"), &["p94"]);
        reg_agent(
            &mut reg,
            "mon105",
            1,
            Some("main"),
            Some("group-105"),
            true,
            4,
        );
        reg_agent(
            &mut reg,
            "p105",
            1,
            Some("main"),
            Some("group-105"),
            false,
            5,
        );
        add_group(&mut reg, "group-105", "main", Some("mon105"), &["p105"]);
        reg_agent(
            &mut reg,
            "mon999",
            2,
            Some("p105"),
            Some("group-999"),
            true,
            6,
        );
        reg_agent(
            &mut reg,
            "p999",
            2,
            Some("p105"),
            Some("group-999"),
            false,
            7,
        );
        add_group(&mut reg, "group-999", "p105", Some("mon999"), &["p999"]);
        reg_agent(&mut reg, "plain1", 1, Some("main"), None, false, 8);

        let entries = chat_subtree(&reg, "main");
        let layout = layout_graph3(&entries);
        assert_layout3_invariants(&layout);

        // GroupSlot.num is the per-depth ordinal: group-94/group-105 are
        // G1/G2 at depth 1 regardless of their global gid numbers, and the
        // depth-2 group restarts at G1.
        assert_eq!(group_by_gid(&layout, "group-94").num, 1);
        assert_eq!(group_by_gid(&layout, "group-105").num, 2);
        assert_eq!(group_by_gid(&layout, "group-999").num, 1);
        assert_eq!(slot_by_id(&layout, "mon94").full, "L1G1A0");
        assert_eq!(slot_by_id(&layout, "p94").full, "L1G1A1");
        assert_eq!(slot_by_id(&layout, "mon105").full, "L1G2A0");
        assert_eq!(slot_by_id(&layout, "p105").full, "L1G2A1");
        assert_eq!(slot_by_id(&layout, "mon999").full, "L2G1A0");
        assert_eq!(slot_by_id(&layout, "p999").full, "L2G1A1");
        assert_eq!(slot_by_id(&layout, "plain1").label, "A1");
        assert_eq!(slot_by_id(&layout, "plain1").full, "L1G0A1");

        // No duplicate agent slots: ids unique, each group member exactly
        // once, and inside its group rect's x-range.
        assert_eq!(layout.agents.len(), 8);
        let mut ids: Vec<&str> = layout.agents.iter().map(|a| a.id.as_str()).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), layout.agents.len(), "duplicate agent slot ids");
        for g in &layout.groups {
            for mid in &g.member_ids {
                assert_eq!(
                    layout.agents.iter().filter(|a| a.id == *mid).count(),
                    1,
                    "member {mid} of {} must appear exactly once",
                    g.gid
                );
                let s = slot_by_id(&layout, mid);
                assert!(
                    s.x >= g.rect.x && s.x + s.w <= g.rect.x + g.rect.w,
                    "member {mid} outside x-range of group {}",
                    g.gid
                );
            }
        }
    }

    #[test]
    fn layout3_deterministic_under_reversed_entries() {
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        reg_agent(&mut reg, "mon", 1, Some("main"), Some("group-3"), true, 2);
        reg_agent(&mut reg, "p1", 1, Some("main"), Some("group-3"), false, 3);
        reg_agent(&mut reg, "plain", 1, Some("main"), None, false, 4);
        add_group(&mut reg, "group-3", "main", Some("mon"), &["p1"]);
        let entries = chat_subtree(&reg, "main");
        let mut reversed = entries.clone();
        reversed.reverse();
        assert_eq!(layout_graph3(&entries), layout_graph3(&reversed));
    }

    // ---- layout_graph3_aligned ----

    #[test]
    fn aligned_child_x_centres_child_on_parent() {
        assert_eq!(aligned_child_x(10, 6), 7);
        assert_eq!(aligned_child_x(10, 7), 7);
        assert_eq!(aligned_child_x(3, 18), -6);
        assert_eq!(v3::aligned_child_x(3, 18), -6);
        for (parent_cx, child_w) in [(0, 1), (0, 2), (5, 5), (-3, 7), (100, 0), (-1, 18)] {
            assert_eq!(aligned_child_x(parent_cx, child_w) + child_w / 2, parent_cx);
        }
    }

    #[test]
    fn layout3_aligned_simple_group_centred_on_delegator() {
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        reg_agent(&mut reg, "mon", 1, Some("main"), Some("group-3"), true, 2);
        reg_agent(&mut reg, "p1", 1, Some("main"), Some("group-3"), false, 3);
        reg_agent(&mut reg, "p2", 1, Some("main"), Some("group-3"), false, 4);
        add_group(&mut reg, "group-3", "main", Some("mon"), &["p1", "p2"]);
        let entries = chat_subtree(&reg, "main");
        let plain = layout_graph3(&entries);
        let layout = v3::layout_graph3_aligned(&entries);
        assert_layout3_invariants(&layout);

        let root = slot_by_id(&layout, "main");
        let group = group_by_gid(&layout, "group-3");
        // No sibling/plain overlap at depth 1, so centre == delegator cx.
        assert_eq!(group_cx(group), slot_cx(root));
        assert_eq!(group_cx(group), 3);
        assert_eq!(group.rect.x, -6);
        assert_eq!(slot_by_id(&layout, "mon").x, 0);
        assert_eq!(slot_cx(slot_by_id(&layout, "mon")), 3);
        assert_eq!(slot_by_id(&layout, "p1").x, -4);
        assert_eq!(slot_by_id(&layout, "p2").x, 4);
        // Plain agents keep their layout_graph3 x; edges/bands unchanged.
        assert_eq!(root.x, slot_by_id(&plain, "main").x);
        assert_eq!(layout.edges, plain.edges);
        assert_eq!(layout.bands, plain.bands);
    }

    #[test]
    fn layout3_aligned_nested_uses_shifted_delegator_cx() {
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        reg_agent(&mut reg, "mon1", 1, Some("main"), Some("group-1"), true, 2);
        reg_agent(&mut reg, "p1", 1, Some("main"), Some("group-1"), false, 3);
        reg_agent(&mut reg, "p2", 1, Some("main"), Some("group-1"), false, 4);
        add_group(&mut reg, "group-1", "main", Some("mon1"), &["p1", "p2"]);
        reg_agent(&mut reg, "mon2", 2, Some("p1"), Some("group-2"), true, 5);
        reg_agent(&mut reg, "np1", 2, Some("p1"), Some("group-2"), false, 6);
        reg_agent(&mut reg, "np2", 2, Some("p1"), Some("group-2"), false, 7);
        add_group(&mut reg, "group-2", "p1", Some("mon2"), &["np1", "np2"]);
        let entries = chat_subtree(&reg, "main");
        let layout = layout_graph3_aligned(&entries);
        assert_layout3_invariants(&layout);

        let outer = group_by_gid(&layout, "group-1");
        let inner = group_by_gid(&layout, "group-2");
        assert_eq!(group_cx(outer), slot_cx(slot_by_id(&layout, "main")));
        // p1 moved with its group (centre 5 -> -1); the inner group must
        // align to that new centre, not the pre-shift one.
        assert_eq!(slot_cx(slot_by_id(&layout, "p1")), -1);
        assert_eq!(group_cx(inner), slot_cx(slot_by_id(&layout, "p1")));
        assert_eq!(inner.rect.x, -10);
        assert_ne!(inner.rect.x, aligned_child_x(5, inner.rect.w));
    }

    #[test]
    fn layout3_aligned_sibling_groups_do_not_overlap() {
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        reg_agent(&mut reg, "mon2", 1, Some("main"), Some("group-2"), true, 2);
        reg_agent(&mut reg, "p2", 1, Some("main"), Some("group-2"), false, 3);
        add_group(&mut reg, "group-2", "main", Some("mon2"), &["p2"]);
        reg_agent(
            &mut reg,
            "mon10",
            1,
            Some("main"),
            Some("group-10"),
            true,
            4,
        );
        reg_agent(&mut reg, "p10", 1, Some("main"), Some("group-10"), false, 5);
        add_group(&mut reg, "group-10", "main", Some("mon10"), &["p10"]);

        let entries = chat_subtree(&reg, "main");
        let layout = layout_graph3_aligned(&entries);
        assert_layout3_invariants(&layout);

        // Both groups want the root's centre; group-10 is leftmost in the
        // flat layout, so it wins and group-2 is pushed right with gap 3.
        let first = group_by_gid(&layout, "group-10");
        let second = group_by_gid(&layout, "group-2");
        assert_eq!(first.rect.y, second.rect.y);
        assert_eq!(group_cx(first), slot_cx(slot_by_id(&layout, "main")));
        assert_eq!(first.rect.x, -2);
        assert_eq!(second.rect.x, first.rect.x + first.rect.w + V3_SLOT_GAP_X);
        assert!(second.rect.x >= first.rect.x + first.rect.w);
    }

    #[test]
    fn layout3_aligned_crossed_siblings_keep_both_centres() {
        // Flat order at depth 2 is by gid (group-1 before group-9), but
        // group-1's delegator (zright) is the rightmost plain agent and
        // group-9's delegator (aleft) is the leftmost. Desired intervals
        // are disjoint, so left-to-right by desired x preserves both
        // centres instead of pushing the second group past the first.
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        reg_agent(&mut reg, "aleft", 1, Some("main"), None, false, 2);
        reg_agent(&mut reg, "m1", 1, Some("main"), None, false, 3);
        reg_agent(&mut reg, "m2", 1, Some("main"), None, false, 4);
        reg_agent(&mut reg, "m3", 1, Some("main"), None, false, 5);
        reg_agent(&mut reg, "zright", 1, Some("main"), None, false, 6);
        reg_agent(
            &mut reg,
            "monl9",
            2,
            Some("aleft"),
            Some("group-9"),
            true,
            7,
        );
        reg_agent(
            &mut reg,
            "peerl9",
            2,
            Some("aleft"),
            Some("group-9"),
            false,
            8,
        );
        add_group(&mut reg, "group-9", "aleft", Some("monl9"), &["peerl9"]);
        reg_agent(
            &mut reg,
            "monr1",
            2,
            Some("zright"),
            Some("group-1"),
            true,
            9,
        );
        reg_agent(
            &mut reg,
            "peerr1",
            2,
            Some("zright"),
            Some("group-1"),
            false,
            10,
        );
        add_group(&mut reg, "group-1", "zright", Some("monr1"), &["peerr1"]);

        let entries = chat_subtree(&reg, "main");
        let layout = layout_graph3_aligned(&entries);
        assert_layout3_invariants(&layout);

        let left_group = group_by_gid(&layout, "group-9");
        let right_group = group_by_gid(&layout, "group-1");
        assert_eq!(left_group.rect.x, -2);
        assert_eq!(group_cx(left_group), slot_cx(slot_by_id(&layout, "aleft")));
        assert_eq!(right_group.rect.x, 34);
        assert_eq!(
            group_cx(right_group),
            slot_cx(slot_by_id(&layout, "zright"))
        );
        assert!(left_group.rect.x + left_group.rect.w <= right_group.rect.x);
    }

    #[test]
    fn layout3_aligned_plain_slot_is_obstacle_and_stays() {
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        reg_agent(&mut reg, "aaplain", 1, Some("main"), None, false, 2);
        reg_agent(&mut reg, "mon", 1, Some("main"), Some("group-4"), true, 3);
        reg_agent(&mut reg, "p1", 1, Some("main"), Some("group-4"), false, 4);
        add_group(&mut reg, "group-4", "main", Some("mon"), &["p1"]);
        let entries = chat_subtree(&reg, "main");
        let layout = layout_graph3_aligned(&entries);
        assert_layout3_invariants(&layout);

        let plain = slot_by_id(&layout, "aaplain");
        let group = group_by_gid(&layout, "group-4");
        assert_eq!(plain.x, 0, "plain agents keep their flat-layout x");
        // Centreing on the root would overlap the plain slot, so the
        // group is pushed right past it with the standard gap.
        assert_ne!(
            group.rect.x,
            aligned_child_x(slot_cx(slot_by_id(&layout, "main")), group.rect.w)
        );
        assert_eq!(group.rect.x, plain.x + plain.w + V3_SLOT_GAP_X);
        assert!(group.rect.x >= plain.x + plain.w);
    }

    #[test]
    fn layout3_aligned_empty_and_root_only_match_plain() {
        assert_eq!(layout_graph3_aligned(&[]), layout_graph3(&[]));
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        let entries = chat_subtree(&reg, "main");
        assert_eq!(layout_graph3_aligned(&entries), layout_graph3(&entries));
    }

    #[test]
    fn layout3_aligned_missing_delegator_keeps_flat_position() {
        let entry = |id: &str,
                     role: GraphRole,
                     depth: u32,
                     parent: Option<&str>,
                     job_group: Option<&str>| {
            let boundary = role == GraphRole::Boundary;
            SubtreeEntry {
                id: id.to_string(),
                role,
                depth,
                parent: parent.map(str::to_string),
                job_group: job_group.map(str::to_string),
                title: id.to_string(),
                status: if boundary {
                    None
                } else {
                    Some(AgentStatus::Running)
                },
                is_monitor: role == GraphRole::Lead,
                group_state: if boundary {
                    Some(JobGroupState::Running)
                } else {
                    None
                },
                created_unix: 0,
            }
        };
        let entries = vec![
            entry("main", GraphRole::Root, 0, None, None),
            entry("mon", GraphRole::Lead, 1, Some("missing"), Some("g")),
            entry("p1", GraphRole::Peer(1), 1, Some("missing"), Some("g")),
            entry(
                "group:g",
                GraphRole::Boundary,
                1,
                Some("missing"),
                Some("g"),
            ),
        ];
        let plain = layout_graph3(&entries);
        let layout = layout_graph3_aligned(&entries);
        assert_layout3_invariants(&layout);
        assert_eq!(layout, plain);
    }

    #[test]
    fn layout3_aligned_dedupes_duplicated_entries_first_wins() {
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        reg_agent(&mut reg, "mon", 1, Some("main"), Some("group-3"), true, 2);
        reg_agent(&mut reg, "p1", 1, Some("main"), Some("group-3"), false, 3);
        reg_agent(&mut reg, "p2", 1, Some("main"), Some("group-3"), false, 4);
        reg_agent(&mut reg, "plain", 1, Some("main"), None, false, 5);
        add_group(&mut reg, "group-3", "main", Some("mon"), &["p1", "p2"]);
        let entries = chat_subtree(&reg, "main");
        let aligned = layout_graph3_aligned(&entries);
        assert_layout3_invariants(&aligned);

        // Determinism under reversal.
        let mut reversed = entries.clone();
        reversed.reverse();
        assert_eq!(aligned, layout_graph3_aligned(&reversed));

        // Every entry duplicated after the originals, with mutated
        // fields: first occurrence wins, so the result is identical and
        // still has exactly one slot per agent id.
        let mut dup = entries.clone();
        dup.extend(entries.iter().map(|e| {
            let mut copy = e.clone();
            copy.title = "duplicate".to_string();
            copy.depth += 7;
            if copy.status.is_some() {
                copy.status = Some(AgentStatus::Paused);
            }
            copy
        }));
        let deduped = layout_graph3_aligned(&dup);
        assert_eq!(deduped, aligned);
        let mut ids: Vec<&str> = deduped.agents.iter().map(|a| a.id.as_str()).collect();
        let count = ids.len();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), count, "duplicate agent slot ids");
        for g in &deduped.groups {
            let mut members = g.member_ids.clone();
            let member_count = members.len();
            members.sort();
            members.dedup();
            assert_eq!(members.len(), member_count, "duplicate member ids");
        }
    }
}
