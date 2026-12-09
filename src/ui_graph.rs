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
//! Display naming (`group_num`/`display_label`/`display_full`) and the
//! recursive container layout (`layout_graph2`) are additive alongside the
//! original `layout_graph`; the TUI integrator may migrate to either.
//! `layout_graph3` is the flat layout: one horizontal band per depth, simple
//! group boxes with the lead centred above its peers, and no nested
//! containers — a group delegated by a peer sits in the next band.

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
        .map(|g| parent_level(g))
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

// ---------------- Layout ----------------

pub const NODE_W: i32 = 22;
pub const NODE_H: i32 = 3;
pub const SIB_GAP: i32 = 4;
pub const GAP_Y: i32 = 4;
pub const PAD_X: i32 = 2;
pub const TITLE_ROWS: i32 = 2;
pub const PEERS_PER_ROW: usize = 6;

/// Vertical pitch inside a wrapped job group: one row of node plus a gap.
const ROW_PITCH: i32 = NODE_H + 1;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Rect2 {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

#[derive(Debug, Clone)]
pub struct LaidOutNode {
    pub entry: SubtreeEntry,
    pub cx: i32,
    /// Top y of the node in graph coordinates.
    pub y_off: i32,
    /// `Some(boundary_id)` when this node is a member of that job group.
    pub boundary: Option<String>,
}

#[derive(Debug, Clone)]
pub struct LaidOutBoundary {
    pub id: String,
    pub parent_agent: String,
    pub rect: Rect2,
    pub lead_id: String,
    pub member_ids: Vec<String>,
    pub state: JobGroupState,
    pub peer_count: usize,
    pub has_monitor: bool,
    pub title: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeKind {
    Child,
    Delegates,
    ReportsTo,
}

#[derive(Debug, Clone)]
pub struct LaidOutEdge {
    pub from: String,
    pub to: String,
    pub kind: EdgeKind,
}

#[derive(Debug, Clone)]
pub struct GraphLayout {
    pub nodes: Vec<LaidOutNode>,
    pub boundaries: Vec<LaidOutBoundary>,
    pub edges: Vec<LaidOutEdge>,
    /// Top y of each depth band; index == depth.
    pub row_y: Vec<i32>,
    /// `(max_x, max_y)` graph extent, `(0, 0)` for an empty layout.
    pub extent: (i32, i32),
}

#[derive(Debug, Clone)]
struct BoundaryInfo {
    id: String,
    parent_agent: String,
    depth: usize,
    members: Vec<String>,
    lead_id: String,
    peer_count: usize,
    has_monitor: bool,
    state: JobGroupState,
    title: String,
    x: i32,
    w: i32,
}

/// Lay out agent entries. `Boundary` entries are consumed into
/// [`LaidOutBoundary`] records rather than becoming nodes; their members are
/// wrapped (lead on row 0, peers on rows 1+) and the enclosing rect is sized
/// from the wrapped peer grid. Every column is produced by a per-depth cursor
/// and every parent is centred over its final children, so placement is
/// independent of input order.
pub fn layout_graph(entries: &[SubtreeEntry]) -> GraphLayout {
    let mut result = GraphLayout {
        nodes: Vec::new(),
        boundaries: Vec::new(),
        edges: Vec::new(),
        row_y: Vec::new(),
        extent: (0, 0),
    };
    if entries.is_empty() {
        return result;
    }

    let mut agents: Vec<&SubtreeEntry> = entries
        .iter()
        .filter(|e| e.role != GraphRole::Boundary)
        .collect();
    agents.sort_by(|a, b| {
        a.depth
            .cmp(&b.depth)
            .then(role_rank(a.role).cmp(&role_rank(b.role)))
            .then(a.id.cmp(&b.id))
    });
    let agent_ids: HashSet<&str> = agents.iter().map(|e| e.id.as_str()).collect();
    let max_depth = entries.iter().map(|e| e.depth as usize).max().unwrap_or(0);

    // Children among agent entries only (boundaries are not graph vertices).
    let mut children: HashMap<String, Vec<String>> = HashMap::new();
    for e in agents.iter().copied() {
        if let Some(parent) = &e.parent {
            if agent_ids.contains(parent.as_str()) {
                children
                    .entry(parent.clone())
                    .or_default()
                    .push(e.id.clone());
            }
        }
    }
    for kids in children.values_mut() {
        kids.sort_by(|a, b| {
            let ra = entries
                .iter()
                .find(|e| e.id == *a)
                .map(|e| role_rank(e.role))
                .unwrap_or(9);
            let rb = entries
                .iter()
                .find(|e| e.id == *b)
                .map(|e| role_rank(e.role))
                .unwrap_or(9);
            ra.cmp(&rb).then(a.cmp(b))
        });
    }

    let mut infos: Vec<BoundaryInfo> = entries
        .iter()
        .filter(|e| e.role == GraphRole::Boundary)
        .map(|e| {
            let gid = e
                .job_group
                .clone()
                .unwrap_or_else(|| e.id.trim_start_matches("group:").to_string());
            let mut members: Vec<&SubtreeEntry> = agents
                .iter()
                .copied()
                .filter(|a| a.job_group.as_deref() == Some(gid.as_str()))
                .collect();
            members.sort_by(|a, b| {
                role_rank(a.role)
                    .cmp(&role_rank(b.role))
                    .then(a.id.cmp(&b.id))
            });
            let member_ids: Vec<String> = members.iter().map(|a| a.id.clone()).collect();
            let lead_id = members
                .iter()
                .find(|a| a.role == GraphRole::Lead)
                .or_else(|| {
                    members
                        .iter()
                        .find(|a| matches!(a.role, GraphRole::Peer(_)))
                })
                .map(|a| a.id.clone())
                .unwrap_or_default();
            let peer_count = members
                .iter()
                .filter(|a| matches!(a.role, GraphRole::Peer(_)))
                .count();
            BoundaryInfo {
                id: e.id.clone(),
                parent_agent: e.parent.clone().unwrap_or_default(),
                depth: e.depth as usize,
                members: member_ids,
                lead_id,
                peer_count,
                has_monitor: members.iter().any(|a| a.is_monitor),
                state: e.group_state.unwrap_or(JobGroupState::Running),
                title: e.title.clone(),
                x: 0,
                w: 0,
            }
        })
        .collect();
    infos.sort_by(|a, b| a.id.cmp(&b.id));

    let mut member_boundary: HashMap<String, String> = HashMap::new();
    let mut member_row: HashMap<String, i32> = HashMap::new();
    let mut fixed: HashSet<String> = HashSet::new();
    let mut cx: HashMap<String, i32> = HashMap::new();

    // Pass 1: base columns. Leaves use a per-depth cursor; internals are
    // centred over their already-placed children.
    let mut cursor: Vec<i32> = vec![PAD_X; max_depth + 1];
    for d in (0..=max_depth).rev() {
        for e in agents.iter().copied().filter(|e| e.depth as usize == d) {
            let kids = children.get(&e.id).filter(|k| !k.is_empty());
            let center = match kids {
                Some(kids) => {
                    let mut xs = kids.iter().filter_map(|k| cx.get(k).copied());
                    let first = xs.next().unwrap_or(cursor[d]);
                    let (min, max) = xs.fold((first, first), |(lo, hi), x| (lo.min(x), hi.max(x)));
                    (min + max) / 2
                }
                None => {
                    let center = cursor[d] + NODE_W / 2;
                    cursor[d] += NODE_W + SIB_GAP;
                    center
                }
            };
            cx.insert(e.id.clone(), center);
        }
    }

    // Pass 2: wrap group members. Lead owns row 0 at the group centre; peers
    // are laid out in rows of at most PEERS_PER_ROW inside the boundary.
    for info in &mut infos {
        let member_x: Vec<i32> = info
            .members
            .iter()
            .filter_map(|m| cx.get(m).copied())
            .collect();
        let center = if member_x.is_empty() {
            cursor
                .get(info.depth.min(max_depth))
                .copied()
                .unwrap_or(PAD_X)
        } else {
            let first = member_x[0];
            let (min, max) = member_x
                .iter()
                .copied()
                .fold((first, first), |(lo, hi), x| (lo.min(x), hi.max(x)));
            (min + max) / 2
        };
        let cols = if info.peer_count == 0 {
            1
        } else {
            info.peer_count.min(PEERS_PER_ROW)
        };
        let cols_i = cols as i32;
        let content_w = cols_i * NODE_W + (cols_i - 1) * SIB_GAP;
        info.w = content_w + 2 * PAD_X;
        info.x = center - info.w / 2;

        if !info.lead_id.is_empty() {
            cx.insert(info.lead_id.clone(), center);
            member_row.insert(info.lead_id.clone(), 0);
        }
        let mut peer_i = 0usize;
        for id in &info.members {
            if *id == info.lead_id || id.is_empty() {
                continue;
            }
            let row = 1 + (peer_i / PEERS_PER_ROW) as i32;
            let col = peer_i % PEERS_PER_ROW;
            cx.insert(
                id.clone(),
                info.x + PAD_X + NODE_W / 2 + (col as i32) * (NODE_W + SIB_GAP),
            );
            member_row.insert(id.clone(), row);
            peer_i += 1;
        }
        for id in &info.members {
            fixed.insert(id.clone());
            member_boundary.insert(id.clone(), info.id.clone());
            member_row.entry(id.clone()).or_insert(0);
        }
        cursor[info.depth.min(max_depth)] =
            cursor[info.depth.min(max_depth)].max(info.x + info.w + SIB_GAP);
    }

    // Pass 3: re-centre non-member parents over their final children.
    for d in (0..=max_depth).rev() {
        for e in agents
            .iter()
            .copied()
            .filter(|e| e.depth as usize == d && !fixed.contains(&e.id))
        {
            if let Some(kids) = children.get(&e.id).filter(|k| !k.is_empty()) {
                let mut xs = kids.iter().filter_map(|k| cx.get(k).copied());
                let first = xs.next().unwrap_or(cursor[d]);
                let (min, max) = xs.fold((first, first), |(lo, hi), x| (lo.min(x), hi.max(x)));
                cx.insert(e.id.clone(), (min + max) / 2);
            }
        }
    }

    // Relative y inside each band: members sit below the boundary title,
    // non-members are vertically centred in whatever space is left.
    let mut rel_y: HashMap<String, i32> = HashMap::new();
    for e in agents.iter().copied() {
        let row = member_row.get(&e.id).copied().unwrap_or(0);
        rel_y.insert(
            e.id.clone(),
            if fixed.contains(&e.id) {
                TITLE_ROWS + row * ROW_PITCH
            } else {
                0
            },
        );
    }

    let mut band_h = vec![0i32; max_depth + 1];
    for (d, height) in band_h.iter_mut().enumerate() {
        let band_agents: Vec<&SubtreeEntry> = agents
            .iter()
            .copied()
            .filter(|e| e.depth as usize == d)
            .collect();
        let band_bounds: Vec<&BoundaryInfo> = infos.iter().filter(|b| b.depth == d).collect();
        let node_bottom = band_agents
            .iter()
            .map(|e| rel_y.get(&e.id).copied().unwrap_or(0) + NODE_H)
            .max()
            .unwrap_or(0);
        let bound_bottom = band_bounds
            .iter()
            .map(|b| {
                let max_row = b
                    .members
                    .iter()
                    .filter_map(|m| member_row.get(m).copied())
                    .max()
                    .unwrap_or(0);
                TITLE_ROWS + max_row * ROW_PITCH + NODE_H + PAD_X
            })
            .max()
            .unwrap_or(0);
        *height = node_bottom.max(bound_bottom);
    }
    let mut row_y = vec![0i32; max_depth + 1];
    for d in 1..=max_depth {
        row_y[d] = row_y[d - 1] + band_h[d - 1] + GAP_Y;
    }

    result.nodes = agents
        .iter()
        .copied()
        .map(|e| {
            let d = (e.depth as usize).min(max_depth);
            let y_rel = rel_y.get(&e.id).copied().unwrap_or(0);
            let y = row_y[d]
                + if fixed.contains(&e.id) {
                    y_rel
                } else {
                    band_h[d].saturating_sub(NODE_H) / 2
                };
            LaidOutNode {
                entry: e.clone(),
                cx: cx.get(&e.id).copied().unwrap_or(PAD_X + NODE_W / 2),
                y_off: y,
                boundary: member_boundary.get(&e.id).cloned(),
            }
        })
        .collect();
    result.nodes.sort_by(|a, b| {
        a.entry
            .depth
            .cmp(&b.entry.depth)
            .then(a.entry.id.cmp(&b.entry.id))
    });

    result.boundaries = infos
        .iter()
        .map(|b| LaidOutBoundary {
            id: b.id.clone(),
            parent_agent: b.parent_agent.clone(),
            rect: Rect2 {
                x: b.x,
                y: row_y[b.depth.min(max_depth)],
                w: b.w,
                h: band_h[b.depth.min(max_depth)],
            },
            lead_id: b.lead_id.clone(),
            member_ids: b.members.clone(),
            state: b.state,
            peer_count: b.peer_count,
            has_monitor: b.has_monitor,
            title: b.title.clone(),
        })
        .collect();

    for e in agents.iter().copied() {
        let Some(parent) = &e.parent else { continue };
        if !agent_ids.contains(parent.as_str()) {
            continue;
        }
        match member_boundary.get(&e.id) {
            Some(bid) => {
                let info = infos.iter().find(|b| b.id == *bid);
                if let Some(info) = info {
                    if e.id == info.lead_id {
                        result.edges.push(LaidOutEdge {
                            from: parent.clone(),
                            to: e.id.clone(),
                            kind: EdgeKind::Delegates,
                        });
                    } else {
                        result.edges.push(LaidOutEdge {
                            from: e.id.clone(),
                            to: info.lead_id.clone(),
                            kind: EdgeKind::ReportsTo,
                        });
                    }
                }
            }
            None => result.edges.push(LaidOutEdge {
                from: parent.clone(),
                to: e.id.clone(),
                kind: EdgeKind::Child,
            }),
        }
    }
    result.edges.sort_by(|a, b| {
        a.from
            .cmp(&b.from)
            .then(a.to.cmp(&b.to))
            .then((a.kind as u8).cmp(&(b.kind as u8)))
    });

    let mut ex = 0i32;
    let mut ey = 0i32;
    for n in &result.nodes {
        ex = ex.max(n.cx + NODE_W / 2);
        ey = ey.max(n.y_off + NODE_H);
    }
    for b in &result.boundaries {
        ex = ex.max(b.rect.x + b.rect.w);
        ey = ey.max(b.rect.y + b.rect.h);
    }
    result.extent = (ex, ey);
    result.row_y = row_y;
    result
}

// ---------------- Recursive container layout (layout_graph2) ----------------

#[derive(Debug, Clone, PartialEq)]
pub enum LaidKind {
    Agent {
        label: String,
        role: GraphRole,
        status: Option<AgentStatus>,
    },
    Group {
        num: u32,
        state: JobGroupState,
        workers: usize,
    },
}

#[derive(Debug, Clone)]
pub struct LaidBox {
    pub id: String,
    pub kind: LaidKind,
    pub rect: Rect2,
    pub depth: u32,
    pub parent: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LevelBand {
    pub level: u32,
    pub y: i32,
}

#[derive(Debug, Clone)]
pub struct GraphLayout2 {
    pub boxes: Vec<LaidBox>,
    pub edges: Vec<(String, String)>,
    pub bands: Vec<LevelBand>,
    pub extent: (i32, i32),
}

const SLOT_GAP_X: i32 = 2;
const ROW_GAP_Y: i32 = 1;
const CHILD_GAP_Y: i32 = 1;
const ROOT_BLOCK_GAP_Y: i32 = 2;
const GROUP_ROW_MAX_W: i32 = 64;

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

fn agent_box_w(label: &str) -> i32 {
    let n = i32::try_from(label.chars().count()).unwrap_or(i32::MAX);
    (2 + 1 + n + 1).max(7)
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
    // Dedupe agents first-wins by id, as both layout callers do.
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

struct Frag {
    /// Subtree allocation size (agent boxes are leaf-sized at its top-left;
    /// group boxes span the whole allocation).
    w: i32,
    h: i32,
    bw: i32,
    bh: i32,
    id: String,
    kind: LaidKind,
    children: Vec<(Box<Frag>, i32, i32)>,
}

struct LayoutBuilder<'a> {
    agents: HashMap<&'a str, &'a SubtreeEntry>,
    boundaries: Vec<&'a SubtreeEntry>,
    boundary_by_id: HashMap<&'a str, &'a SubtreeEntry>,
    boundary_gids: HashSet<&'a str>,
    labels: HashMap<String, String>,
    built_agents: HashSet<String>,
    built_groups: HashSet<String>,
    root_id: Option<String>,
}

impl<'a> LayoutBuilder<'a> {
    fn new(entries: &'a [SubtreeEntry]) -> Self {
        let mut agents: HashMap<&str, &SubtreeEntry> = HashMap::new();
        let mut boundaries: Vec<&SubtreeEntry> = Vec::new();
        let mut boundary_by_id: HashMap<&str, &SubtreeEntry> = HashMap::new();
        for e in entries {
            if e.role == GraphRole::Boundary {
                boundaries.push(e);
                boundary_by_id.entry(e.id.as_str()).or_insert(e);
            } else {
                agents.entry(e.id.as_str()).or_insert(e);
            }
        }
        boundaries.sort_by(|a, b| a.id.cmp(&b.id));
        let boundary_gids: HashSet<&str> = boundaries.iter().map(|b| gid_ref(b)).collect();
        let agent_refs: Vec<&SubtreeEntry> = agents.values().copied().collect();
        // layout_graph2 boxes carry short labels only; full/ordinals are
        // computed here too (same entry-based pass layout_graph3 uses).
        let labels = compute_labels(entries).short;
        // Root: explicit Root role, else a depth-0 parentless agent.
        let mut roots: Vec<&SubtreeEntry> = agent_refs
            .iter()
            .copied()
            .filter(|e| e.role == GraphRole::Root)
            .collect();
        if roots.is_empty() {
            roots = agent_refs
                .iter()
                .copied()
                .filter(|e| e.depth == 0 && e.parent.is_none())
                .collect();
        }
        roots.sort_by(|a, b| {
            a.depth
                .cmp(&b.depth)
                .then_with(|| creation_key(a).cmp(&creation_key(b)))
        });
        let root_id = roots.first().map(|e| e.id.clone());
        Self {
            agents,
            boundaries,
            boundary_by_id,
            boundary_gids,
            labels,
            built_agents: HashSet::new(),
            built_groups: HashSet::new(),
            root_id,
        }
    }

    /// Ordered member agent ids of a boundary: lead first, then peers by
    /// role index / creation proxy.
    fn members_of(&self, boundary: &SubtreeEntry) -> Vec<String> {
        let gid = gid_ref(boundary);
        let mut ms: Vec<&SubtreeEntry> = self
            .agents
            .values()
            .copied()
            .filter(|e| e.job_group.as_deref() == Some(gid))
            .collect();
        if ms.is_empty() {
            ms = self
                .agents
                .values()
                .copied()
                .filter(|e| {
                    matches!(e.role, GraphRole::Lead | GraphRole::Peer(_))
                        && e.parent.as_deref() == boundary.parent.as_deref()
                })
                .collect();
        }
        let lead = lead_id_of(&ms);
        ms.sort_by(|a, b| {
            let a_lead = lead.as_deref() == Some(a.id.as_str());
            let b_lead = lead.as_deref() == Some(b.id.as_str());
            match (a_lead, b_lead) {
                (true, false) => std::cmp::Ordering::Less,
                (false, true) => std::cmp::Ordering::Greater,
                _ => peer_idx(a)
                    .cmp(&peer_idx(b))
                    .then_with(|| creation_key(a).cmp(&creation_key(b))),
            }
        });
        ms.iter().map(|e| e.id.clone()).collect()
    }

    fn is_owned(&self, e: &SubtreeEntry) -> bool {
        e.job_group
            .as_deref()
            .map(|gid| self.boundary_gids.contains(gid))
            .unwrap_or(false)
    }

    /// Non-group-owned children of `parent`, in creation-proxy order.
    fn plain_children(&self, parent: &str) -> Vec<String> {
        let mut xs: Vec<&SubtreeEntry> = self
            .agents
            .values()
            .copied()
            .filter(|e| e.parent.as_deref() == Some(parent) && !self.is_owned(e))
            .collect();
        xs.sort_by(|a, b| creation_key(a).cmp(&creation_key(b)));
        xs.iter().map(|e| e.id.clone()).collect()
    }

    /// Boundary ids delegated by `parent`, ordered by group number then id.
    fn groups_of(&self, parent: &str) -> Vec<String> {
        let mut xs: Vec<&SubtreeEntry> = self
            .boundaries
            .iter()
            .copied()
            .filter(|b| b.parent.as_deref() == Some(parent))
            .collect();
        xs.sort_by(|a, b| {
            group_num(gid_ref(a))
                .cmp(&group_num(gid_ref(b)))
                .then_with(|| a.id.cmp(&b.id))
        });
        xs.iter().map(|e| e.id.clone()).collect()
    }

    fn build_agent(&mut self, id: &str) -> Option<Frag> {
        let entry = *self.agents.get(id)?;
        if !self.built_agents.insert(entry.id.clone()) {
            return None;
        }
        let label = self
            .labels
            .get(&entry.id)
            .cloned()
            .unwrap_or_else(|| "A0".to_string());
        let own_w = agent_box_w(&label);
        let is_root = self.root_id.as_deref() == Some(entry.id.as_str());

        let group_ids = self.groups_of(&entry.id);
        let mut group_frags: Vec<Frag> = Vec::new();
        for bid in &group_ids {
            if let Some(f) = self.build_group(bid) {
                group_frags.push(f);
            }
        }
        let plain_ids = self.plain_children(&entry.id);
        let mut plain_frags: Vec<Frag> = Vec::new();
        for cid in &plain_ids {
            if let Some(f) = self.build_agent(cid) {
                plain_frags.push(f);
            }
        }

        let kind = LaidKind::Agent {
            label,
            role: entry.role,
            status: entry.status,
        };
        let mut children: Vec<(Box<Frag>, i32, i32)> = Vec::new();
        let mut w = own_w;
        let mut y = NODE_H;
        if is_root {
            // Plain children in one row below the root box, then delegated
            // group containers stacked vertically (2-row gaps).
            if !plain_frags.is_empty() {
                y += ROOT_BLOCK_GAP_Y;
                let row_h = plain_frags.iter().map(|f| f.h).max().unwrap_or(0);
                let gaps = i32::try_from(plain_frags.len().saturating_sub(1)).unwrap_or(i32::MAX);
                let row_w: i32 = plain_frags.iter().map(|f| f.w).sum::<i32>() + SLOT_GAP_X * gaps;
                w = w.max(row_w);
                let mut x = 0;
                for f in plain_frags {
                    let fw = f.w;
                    children.push((Box::new(f), x, y));
                    x += fw + SLOT_GAP_X;
                }
                y += row_h;
            }
            for f in group_frags {
                y += ROOT_BLOCK_GAP_Y;
                w = w.max(f.w);
                let fh = f.h;
                children.push((Box::new(f), 0, y));
                y += fh;
            }
        } else {
            // Agent box on its own row; child containers/boxes stacked below.
            let mut blocks = group_frags;
            blocks.extend(plain_frags);
            for f in blocks {
                y += CHILD_GAP_Y;
                w = w.max(f.w);
                let fh = f.h;
                children.push((Box::new(f), 0, y));
                y += fh;
            }
        }
        Some(Frag {
            w,
            h: y,
            bw: own_w,
            bh: NODE_H,
            id: entry.id.clone(),
            kind,
            children,
        })
    }

    fn build_group(&mut self, boundary_id: &str) -> Option<Frag> {
        let entry = *self.boundary_by_id.get(boundary_id)?;
        if !self.built_groups.insert(entry.id.clone()) {
            return None;
        }
        let member_ids = self.members_of(entry);
        let peer_count = member_ids
            .iter()
            .filter(|mid| {
                self.agents
                    .get(mid.as_str())
                    .map(|e| matches!(e.role, GraphRole::Peer(_)))
                    .unwrap_or(false)
            })
            .count();
        let workers = if peer_count > 0 {
            peer_count
        } else {
            member_ids.len().saturating_sub(1)
        };

        let mut member_frags: Vec<Frag> = Vec::new();
        for mid in &member_ids {
            if let Some(f) = self.build_agent(mid) {
                member_frags.push(f);
            }
        }
        let (orch, peers) = if member_frags.is_empty() {
            (None, Vec::new())
        } else {
            let mut it = member_frags.into_iter();
            let first = it.next();
            (first, it.collect::<Vec<Frag>>())
        };

        // Peers in flow rows: wrap when the row would exceed 64 cells.
        let mut rows: Vec<Vec<Frag>> = Vec::new();
        let mut cur: Vec<Frag> = Vec::new();
        let mut cur_w: i32 = 0;
        for pf in peers {
            let need = if cur.is_empty() {
                pf.w
            } else {
                cur_w + SLOT_GAP_X + pf.w
            };
            if !cur.is_empty() && need > GROUP_ROW_MAX_W {
                rows.push(std::mem::take(&mut cur));
                cur_w = pf.w;
                cur.push(pf);
            } else {
                cur_w = need;
                cur.push(pf);
            }
        }
        if !cur.is_empty() {
            rows.push(cur);
        }
        let row_dims: Vec<(i32, i32)> = rows
            .iter()
            .map(|r| {
                let gaps = i32::try_from(r.len().saturating_sub(1)).unwrap_or(i32::MAX);
                let rw: i32 = r.iter().map(|f| f.w).sum::<i32>() + SLOT_GAP_X * gaps;
                let rh = r.iter().map(|f| f.h).max().unwrap_or(0);
                (rw, rh)
            })
            .collect();

        let orch_w = orch.as_ref().map(|f| f.w).unwrap_or(0);
        let orch_h = orch.as_ref().map(|f| f.h).unwrap_or(0);
        let content_w = std::iter::once(orch_w)
            .chain(row_dims.iter().map(|d| d.0))
            .max()
            .unwrap_or(0);
        let mut content_h = orch_h;
        if orch.is_some() && !rows.is_empty() {
            content_h += ROW_GAP_Y;
        }
        for (i, dim) in row_dims.iter().enumerate() {
            if i > 0 {
                content_h += ROW_GAP_Y;
            }
            content_h += dim.1;
        }

        let mut children: Vec<(Box<Frag>, i32, i32)> = Vec::new();
        let mut y: i32 = 2; // top border + title row
        if let Some(o) = orch {
            let oh = o.h;
            children.push((Box::new(o), 2, y));
            y += oh;
            if !rows.is_empty() {
                y += ROW_GAP_Y;
            }
        }
        for (row, dim) in rows.into_iter().zip(row_dims.iter()) {
            let mut x: i32 = 2;
            for f in row {
                let fw = f.w;
                children.push((Box::new(f), x, y));
                x += fw + SLOT_GAP_X;
            }
            y += dim.1 + ROW_GAP_Y;
        }

        Some(Frag {
            w: content_w + 4,
            h: content_h + 4,
            bw: content_w + 4,
            bh: content_h + 4,
            id: entry.id.clone(),
            kind: LaidKind::Group {
                num: group_num(gid_ref(entry)),
                state: entry.group_state.unwrap_or(JobGroupState::Running),
                workers,
            },
            children,
        })
    }
}

fn place_frag(
    frag: &Frag,
    x: i32,
    y: i32,
    depth: u32,
    parent: Option<String>,
    out: &mut Vec<LaidBox>,
) {
    out.push(LaidBox {
        id: frag.id.clone(),
        kind: frag.kind.clone(),
        rect: Rect2 {
            x,
            y,
            w: frag.bw,
            h: frag.bh,
        },
        depth,
        parent,
    });
    // Group members share the group's depth; agent children are one deeper.
    let child_depth = match frag.kind {
        LaidKind::Group { .. } => depth,
        LaidKind::Agent { .. } => depth.saturating_add(1),
    };
    for (child, dx, dy) in &frag.children {
        place_frag(
            child,
            x + *dx,
            y + *dy,
            child_depth,
            Some(frag.id.clone()),
            out,
        );
    }
}

/// Recursive container layout: root agent at `(0, 0)`, delegated groups and
/// plain children below their parent, group members inside border boxes
/// (orchestrator first, peers wrapped in flow rows up to 64 cells), nested
/// groups below the member that spawned them. Edges are `(delegator, group)`,
/// `(group, lead)`, `(peer, lead)` for non-lead peers, and
/// `(parent, plain_child)`.
pub fn layout_graph2(entries: &[SubtreeEntry]) -> GraphLayout2 {
    let mut layout = GraphLayout2 {
        boxes: Vec::new(),
        edges: Vec::new(),
        bands: Vec::new(),
        extent: (0, 0),
    };
    if entries.is_empty() {
        return layout;
    }
    let mut builder = LayoutBuilder::new(entries);

    let mut tops: Vec<(Frag, u32)> = Vec::new();
    if let Some(root) = builder.root_id.clone() {
        if let Some(f) = builder.build_agent(&root) {
            tops.push((f, 0));
        }
    }
    let mut agent_ids: Vec<String> = builder.agents.values().map(|e| e.id.clone()).collect();
    agent_ids.sort_by(|a, b| {
        let ea = builder.agents[a.as_str()];
        let eb = builder.agents[b.as_str()];
        ea.depth
            .cmp(&eb.depth)
            .then_with(|| creation_key(ea).cmp(&creation_key(eb)))
    });
    for id in &agent_ids {
        if !builder.built_agents.contains(id) {
            let d = builder.agents[id.as_str()].depth;
            if let Some(f) = builder.build_agent(id) {
                tops.push((f, d));
            }
        }
    }
    let mut group_ids: Vec<String> = builder.boundaries.iter().map(|e| e.id.clone()).collect();
    group_ids.sort();
    for bid in &group_ids {
        if !builder.built_groups.contains(bid) {
            let d = builder.boundary_by_id[bid.as_str()].depth.max(1);
            if let Some(f) = builder.build_group(bid) {
                tops.push((f, d));
            }
        }
    }

    let mut y: i32 = 0;
    for (i, (frag, depth)) in tops.iter().enumerate() {
        if i > 0 {
            y += ROOT_BLOCK_GAP_Y;
        }
        place_frag(frag, 0, y, *depth, None, &mut layout.boxes);
        y += frag.h;
    }

    let present: HashSet<&str> = layout.boxes.iter().map(|b| b.id.as_str()).collect();
    let agent_box_ids: HashSet<&str> = layout
        .boxes
        .iter()
        .filter(|b| matches!(b.kind, LaidKind::Agent { .. }))
        .map(|b| b.id.as_str())
        .collect();
    let mut edge_set: std::collections::BTreeSet<(String, String)> =
        std::collections::BTreeSet::new();
    for bd in &builder.boundaries {
        if !present.contains(bd.id.as_str()) {
            continue;
        }
        if let Some(parent) = &bd.parent {
            if present.contains(parent.as_str()) && parent.as_str() != bd.id.as_str() {
                edge_set.insert((parent.clone(), bd.id.clone()));
            }
        }
        let members = builder.members_of(bd);
        let lead = members
            .iter()
            .find(|m| present.contains(m.as_str()))
            .cloned();
        if let Some(lead) = lead {
            if lead != bd.id {
                edge_set.insert((bd.id.clone(), lead.clone()));
            }
            for m in &members {
                if *m != lead && present.contains(m.as_str()) {
                    edge_set.insert((m.clone(), lead.clone()));
                }
            }
        }
    }
    for bx in &layout.boxes {
        if matches!(bx.kind, LaidKind::Agent { .. }) {
            if let Some(p) = &bx.parent {
                if agent_box_ids.contains(p.as_str()) {
                    edge_set.insert((p.clone(), bx.id.clone()));
                }
            }
        }
    }
    layout.edges = edge_set.into_iter().collect();

    let mut band_y: std::collections::BTreeMap<u32, i32> = std::collections::BTreeMap::new();
    for bx in &layout.boxes {
        let slot = band_y.entry(bx.depth).or_insert(bx.rect.y);
        *slot = (*slot).min(bx.rect.y);
    }
    layout.bands = band_y
        .into_iter()
        .map(|(level, y)| LevelBand { level, y })
        .collect();

    layout.extent = layout.boxes.iter().fold((0, 0), |(mx, my), bx| {
        (mx.max(bx.rect.x + bx.rect.w), my.max(bx.rect.y + bx.rect.h))
    });
    layout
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

// ---------------- View helpers ----------------

/// Centre `(x, y)` of a laid-out node in graph coordinates.
pub fn node_center(n: &LaidOutNode) -> (i32, i32) {
    (n.cx, n.y_off + NODE_H / 2)
}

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
    fn layout_boundary_contains_all_members() {
        let mut entries = vec![SubtreeEntry {
            id: "root".to_string(),
            role: GraphRole::Root,
            depth: 0,
            parent: None,
            job_group: None,
            title: "root".to_string(),
            status: Some(AgentStatus::Running),
            is_monitor: false,
            group_state: None,
            created_unix: 0,
        }];
        let mut members = vec![("lead", GraphRole::Lead, true)];
        for i in 0..4 {
            members.push((["p1", "p2", "p3", "p4"][i], GraphRole::Peer(i + 1), false));
        }
        for (id, role, monitor) in members.iter() {
            entries.push(SubtreeEntry {
                id: (*id).to_string(),
                role: *role,
                depth: 1,
                parent: Some("root".to_string()),
                job_group: Some("g".to_string()),
                title: (*id).to_string(),
                status: Some(AgentStatus::Running),
                is_monitor: *monitor,
                group_state: None,
                created_unix: 0,
            });
        }
        entries.push(SubtreeEntry {
            id: "group:g".to_string(),
            role: GraphRole::Boundary,
            depth: 1,
            parent: Some("root".to_string()),
            job_group: Some("g".to_string()),
            title: "g".to_string(),
            status: None,
            is_monitor: false,
            group_state: Some(JobGroupState::Running),
            created_unix: 0,
        });

        let layout = layout_graph(&entries);
        assert_eq!(layout.boundaries.len(), 1);
        let boundary = &layout.boundaries[0];
        assert_eq!(boundary.member_ids.len(), 5);
        for member in &boundary.member_ids {
            let node = layout.nodes.iter().find(|n| n.entry.id == *member).unwrap();
            let (x, y) = node_center(node);
            assert!(x >= boundary.rect.x && x < boundary.rect.x + boundary.rect.w);
            assert!(y >= boundary.rect.y && y < boundary.rect.y + boundary.rect.h);
            assert_eq!(node.boundary.as_deref(), Some("group:g"));
        }
        assert!(layout
            .edges
            .iter()
            .any(|e| e.kind == EdgeKind::Delegates && e.from == "root" && e.to == "lead"));
        assert!(layout
            .edges
            .iter()
            .any(|e| e.kind == EdgeKind::ReportsTo && e.to == "lead"));
    }

    #[test]
    fn fourteen_peers_wrap_with_no_y_overlap() {
        let mut entries = vec![SubtreeEntry {
            id: "root".to_string(),
            role: GraphRole::Root,
            depth: 0,
            parent: None,
            job_group: None,
            title: "root".to_string(),
            status: Some(AgentStatus::Running),
            is_monitor: false,
            group_state: None,
            created_unix: 0,
        }];
        for i in 0..14 {
            entries.push(SubtreeEntry {
                id: format!("p{i}"),
                role: GraphRole::Peer(i + 1),
                depth: 1,
                parent: Some("root".to_string()),
                job_group: Some("g".to_string()),
                title: format!("p{i}"),
                status: Some(AgentStatus::Running),
                is_monitor: false,
                group_state: None,
                created_unix: 0,
            });
        }
        entries.push(SubtreeEntry {
            id: "group:g".to_string(),
            role: GraphRole::Boundary,
            depth: 1,
            parent: Some("root".to_string()),
            job_group: Some("g".to_string()),
            title: "g".to_string(),
            status: None,
            is_monitor: false,
            group_state: Some(JobGroupState::Running),
            created_unix: 0,
        });

        let layout = layout_graph(&entries);
        let boundary = &layout.boundaries[0];
        assert_eq!(boundary.peer_count, 14);
        assert_eq!(boundary.member_ids.len(), 14);
        let mut rows: Vec<i32> = layout
            .nodes
            .iter()
            .filter(|n| n.boundary.is_some())
            .map(|n| n.y_off)
            .collect();
        rows.sort();
        rows.dedup();
        assert!(
            rows.len() >= 3,
            "14 peers should wrap into multiple rows, got {rows:?}"
        );
        for pair in rows.windows(2) {
            assert!(
                pair[0] + NODE_H <= pair[1],
                "row y overlap: {} + {} > {}",
                pair[0],
                NODE_H,
                pair[1]
            );
        }
        assert!(layout.extent.1 >= boundary.rect.y + boundary.rect.h);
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

    // ---- naming + layout_graph2 ----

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

    fn box_opt<'x>(layout: &'x GraphLayout2, id: &str) -> Option<&'x LaidBox> {
        layout.boxes.iter().find(|b| b.id == id)
    }

    fn box_by_id<'x>(layout: &'x GraphLayout2, id: &str) -> &'x LaidBox {
        box_opt(layout, id).expect("box present")
    }

    fn rects_overlap(a: Rect2, b: Rect2) -> bool {
        a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h
    }

    fn is_ancestor(layout: &GraphLayout2, anc: &str, desc: &str) -> bool {
        let mut cur = box_opt(layout, desc).and_then(|b| b.parent.clone());
        while let Some(pid) = cur {
            if pid == anc {
                return true;
            }
            cur = box_opt(layout, &pid).and_then(|b| b.parent.clone());
        }
        false
    }

    fn assert_layout2_invariants(layout: &GraphLayout2) {
        // Unique box ids.
        let mut seen = HashSet::new();
        for bx in &layout.boxes {
            assert!(seen.insert(bx.id.clone()), "duplicate box {}", bx.id);
        }
        // Agent (leaf) boxes never overlap each other.
        let agents: Vec<&LaidBox> = layout
            .boxes
            .iter()
            .filter(|b| matches!(b.kind, LaidKind::Agent { .. }))
            .collect();
        for (i, a) in agents.iter().enumerate() {
            for b in &agents[(i + 1)..] {
                assert!(
                    !rects_overlap(a.rect, b.rect),
                    "agent boxes {} and {} overlap",
                    a.id,
                    b.id
                );
            }
        }
        // Any overlapping pair must be ancestor/descendant (group contains).
        for (i, a) in layout.boxes.iter().enumerate() {
            for b in &layout.boxes[(i + 1)..] {
                if rects_overlap(a.rect, b.rect) {
                    assert!(
                        is_ancestor(layout, &a.id, &b.id) || is_ancestor(layout, &b.id, &a.id),
                        "boxes {} and {} overlap without ancestry",
                        a.id,
                        b.id
                    );
                }
            }
        }
        // Every box fully inside each ancestor group rect.
        for bx in &layout.boxes {
            let mut cur = bx.parent.clone();
            while let Some(pid) = cur {
                let pb = box_by_id(layout, &pid);
                if matches!(pb.kind, LaidKind::Group { .. }) {
                    assert!(
                        bx.rect.x >= pb.rect.x
                            && bx.rect.y >= pb.rect.y
                            && bx.rect.x + bx.rect.w <= pb.rect.x + pb.rect.w
                            && bx.rect.y + bx.rect.h <= pb.rect.y + pb.rect.h,
                        "box {} escapes ancestor group {}",
                        bx.id,
                        pb.id
                    );
                }
                cur = pb.parent.clone();
            }
        }
        // Bands sorted by level; y is the min box top at that depth.
        for w in layout.bands.windows(2) {
            assert!(w[0].level < w[1].level);
        }
        let mut depths: Vec<u32> = layout.boxes.iter().map(|b| b.depth).collect();
        depths.sort();
        depths.dedup();
        assert_eq!(layout.bands.len(), depths.len());
        for band in &layout.bands {
            let min_y = layout
                .boxes
                .iter()
                .filter(|b| b.depth == band.level)
                .map(|b| b.rect.y)
                .min()
                .unwrap();
            assert_eq!(band.y, min_y);
        }
        // Extent covers all boxes exactly.
        let ex = layout
            .boxes
            .iter()
            .map(|b| b.rect.x + b.rect.w)
            .max()
            .unwrap_or(0);
        let ey = layout
            .boxes
            .iter()
            .map(|b| b.rect.y + b.rect.h)
            .max()
            .unwrap_or(0);
        assert_eq!(layout.extent, (ex, ey));
    }

    fn agent_label(layout: &GraphLayout2, id: &str) -> String {
        match &box_by_id(layout, id).kind {
            LaidKind::Agent { label, .. } => label.clone(),
            other => panic!("{id} is not an agent box: {other:?}"),
        }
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

    #[test]
    fn layout2_empty_and_root_only() {
        assert_eq!(layout_graph2(&[]).extent, (0, 0));
        assert!(layout_graph2(&[]).boxes.is_empty());

        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        let entries = chat_subtree(&reg, "main");
        let layout = layout_graph2(&entries);
        assert_layout2_invariants(&layout);
        assert_eq!(layout.boxes.len(), 1);
        let root = box_by_id(&layout, "main");
        assert_eq!(
            (root.rect.x, root.rect.y, root.rect.h, root.depth),
            (0, 0, 3, 0)
        );
        assert!(root.rect.w >= 7);
        assert_eq!(root.parent, None);
        assert_eq!(agent_label(&layout, "main"), "A0");
        assert_eq!(layout.bands.len(), 1);
        assert_eq!(layout.bands[0].level, 0);
        assert_eq!(layout.bands[0].y, 0);
        assert!(layout.edges.is_empty());
    }

    #[test]
    fn layout2_group_members_and_edges() {
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        reg_agent(&mut reg, "mon", 1, Some("main"), Some("group-3"), true, 2);
        reg_agent(&mut reg, "p1", 1, Some("main"), Some("group-3"), false, 3);
        reg_agent(&mut reg, "p2", 1, Some("main"), Some("group-3"), false, 4);
        add_group(&mut reg, "group-3", "main", Some("mon"), &["p1", "p2"]);
        let entries = chat_subtree(&reg, "main");
        let layout = layout_graph2(&entries);
        assert_layout2_invariants(&layout);
        assert_eq!(layout.boxes.len(), 5);

        let group = box_by_id(&layout, "group:group-3");
        assert_eq!(
            group.kind,
            LaidKind::Group {
                num: 3,
                state: JobGroupState::Running,
                workers: 2,
            }
        );
        assert_eq!(group.depth, 1);
        assert_eq!(group.parent.as_deref(), Some("main"));
        for member in ["mon", "p1", "p2"] {
            assert_eq!(box_by_id(&layout, member).depth, 1);
            assert_eq!(
                box_by_id(&layout, member).parent.as_deref(),
                Some("group:group-3")
            );
        }
        assert_eq!(agent_label(&layout, "mon"), "A0");
        assert_eq!(agent_label(&layout, "p1"), "A1");
        assert_eq!(agent_label(&layout, "p2"), "A2");
        // Orchestrator first: lead above peers.
        assert!(box_by_id(&layout, "mon").rect.y < box_by_id(&layout, "p1").rect.y);
        assert!(layout
            .edges
            .contains(&("main".to_string(), "group:group-3".to_string())));
        assert!(layout
            .edges
            .contains(&("group:group-3".to_string(), "mon".to_string())));
        assert!(layout
            .edges
            .contains(&("p1".to_string(), "mon".to_string())));
        assert!(layout
            .edges
            .contains(&("p2".to_string(), "mon".to_string())));
        assert!(!layout
            .edges
            .contains(&("mon".to_string(), "p1".to_string())));
        assert!(!layout
            .edges
            .contains(&("main".to_string(), "mon".to_string())));
    }

    #[test]
    fn layout2_nested_group_depth_compounds() {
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
        let layout = layout_graph2(&entries);
        assert_layout2_invariants(&layout);

        // Outer members depth 1 (delegator+1); nested members depth 2
        // (peer+1 per nesting, root+2 compound).
        assert_eq!(box_by_id(&layout, "p1").depth, 1);
        assert_eq!(box_by_id(&layout, "group:group-2").depth, 2);
        assert_eq!(box_by_id(&layout, "mon2").depth, 2);
        assert_eq!(box_by_id(&layout, "np1").depth, 2);
        assert_eq!(box_by_id(&layout, "pplain").depth, 2);
        assert_eq!(agent_label(&layout, "mon2"), "A0");
        assert_eq!(agent_label(&layout, "np1"), "A1");
        // Nested group sits below the peer box that spawned it, inside outer.
        assert!(box_by_id(&layout, "group:group-2").rect.y >= box_by_id(&layout, "p1").rect.y + 3);
        assert!(layout
            .edges
            .contains(&("p1".to_string(), "group:group-2".to_string())));
        assert!(layout
            .edges
            .contains(&("group:group-2".to_string(), "mon2".to_string())));
        assert!(layout
            .edges
            .contains(&("np1".to_string(), "mon2".to_string())));
        assert!(layout
            .edges
            .contains(&("p1".to_string(), "pplain".to_string())));
        // Bands cover depths 0, 1, 2 in order.
        let levels: Vec<u32> = layout.bands.iter().map(|b| b.level).collect();
        assert_eq!(levels, vec![0, 1, 2]);
    }

    #[test]
    fn layout2_root_plain_children_row_and_group_stack() {
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        reg_agent(&mut reg, "plain1", 1, Some("main"), None, false, 2);
        reg_agent(&mut reg, "plain2", 1, Some("main"), None, false, 3);
        reg_agent(&mut reg, "mon", 1, Some("main"), Some("group-4"), true, 4);
        reg_agent(&mut reg, "p1", 1, Some("main"), Some("group-4"), false, 5);
        add_group(&mut reg, "group-4", "main", Some("mon"), &["p1"]);

        let entries = chat_subtree(&reg, "main");
        let layout = layout_graph2(&entries);
        assert_layout2_invariants(&layout);
        let a = box_by_id(&layout, "plain1");
        let b = box_by_id(&layout, "plain2");
        assert_eq!(a.rect.y, b.rect.y, "plain children share a row below root");
        assert!(a.rect.y >= 3);
        assert!(a.rect.x < b.rect.x);
        assert_eq!(agent_label(&layout, "plain1"), "A1");
        assert_eq!(agent_label(&layout, "plain2"), "A2");
        assert!(layout
            .edges
            .contains(&("main".to_string(), "plain1".to_string())));
        assert!(layout
            .edges
            .contains(&("main".to_string(), "plain2".to_string())));
        assert!(layout
            .edges
            .contains(&("main".to_string(), "group:group-4".to_string())));
    }

    #[test]
    fn layout2_fourteen_peers_wrap_rows() {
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
        let layout = layout_graph2(&entries);
        assert_layout2_invariants(&layout);

        let group = box_by_id(&layout, "group:group-9");
        assert_eq!(
            group.kind,
            LaidKind::Group {
                num: 9,
                state: JobGroupState::Running,
                workers: 14,
            }
        );
        let lead_y = box_by_id(&layout, "mon").rect.y;
        let mut peer_ys: Vec<i32> = peer_ids
            .iter()
            .map(|p| box_by_id(&layout, p).rect.y)
            .collect();
        assert!(
            peer_ys.iter().all(|y| *y > lead_y),
            "lead occupies first row"
        );
        peer_ys.sort();
        peer_ys.dedup();
        assert!(
            peer_ys.len() >= 2,
            "14 peers wrap into multiple rows: {peer_ys:?}"
        );
        // Every peer row fits the 64-cell wrap width.
        for y in &peer_ys {
            let row: Vec<&LaidBox> = peer_ids
                .iter()
                .map(|p| box_by_id(&layout, p))
                .filter(|b| b.rect.y == *y)
                .collect();
            let min_x = row.iter().map(|b| b.rect.x).min().unwrap();
            let max_r = row.iter().map(|b| b.rect.x + b.rect.w).max().unwrap();
            assert!(
                max_r - min_x <= 64,
                "peer row width {} exceeds 64",
                max_r - min_x
            );
        }
    }

    #[test]
    fn layout2_no_monitor_single_peer() {
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        reg_agent(&mut reg, "solo", 1, Some("main"), Some("group-5"), false, 2);
        add_group(&mut reg, "group-5", "main", None, &["solo"]);
        let entries = chat_subtree(&reg, "main");
        let layout = layout_graph2(&entries);
        assert_layout2_invariants(&layout);
        assert_eq!(agent_label(&layout, "solo"), "A0");
        assert_eq!(box_by_id(&layout, "solo").depth, 1);
        assert!(layout
            .edges
            .contains(&("group:group-5".to_string(), "solo".to_string())));
        assert!(layout
            .edges
            .contains(&("main".to_string(), "group:group-5".to_string())));
    }

    #[test]
    fn layout2_deterministic_under_reversed_entries() {
        let mut reg = Registry::default();
        reg_agent(&mut reg, "main", 0, None, None, false, 1);
        reg_agent(&mut reg, "mon", 1, Some("main"), Some("group-3"), true, 2);
        reg_agent(&mut reg, "p1", 1, Some("main"), Some("group-3"), false, 3);
        reg_agent(&mut reg, "plain", 1, Some("main"), None, false, 4);
        add_group(&mut reg, "group-3", "main", Some("mon"), &["p1"]);
        let entries = chat_subtree(&reg, "main");
        let mut reversed = entries.clone();
        reversed.reverse();
        let a = layout_graph2(&entries);
        let b = layout_graph2(&reversed);
        let sig = |l: &GraphLayout2| {
            l.boxes
                .iter()
                .map(|bx| {
                    (
                        bx.id.clone(),
                        bx.kind.clone(),
                        bx.rect,
                        bx.depth,
                        bx.parent.clone(),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(sig(&a), sig(&b));
        assert_eq!(a.edges, b.edges);
        assert_eq!(a.extent, b.extent);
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
}
