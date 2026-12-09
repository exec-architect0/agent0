//! Pure, per-chat graph model and deterministic layout for the agent graph.
//!
//! Nothing in this module touches disk, the network, or async state. The
//! graph is derived from a [`Registry`] snapshot via parent-chain reachability
//! from one chat root, plus job-group boundaries whose delegating parent and
//! at least one member are in that reachable set. Layout turns those entries
//! into fixed-width node rectangles, wrapped job-group boundaries, y bands,
//! and edges. All ordering is explicit so two calls with equal logical input
//! produce byte-identical output regardless of `HashMap` insertion order.

use crate::agent::{AgentStatus, JobGroupState, Registry};
use std::collections::{HashMap, HashSet, VecDeque};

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
}
