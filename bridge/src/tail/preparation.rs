//! Reorder preparation on its current vehicles for one delivery transaction.

use std::collections::BTreeSet;

use vrp_core::{Problem, State, TicketKind};

use super::decision::{RouteEdits, TrialResult, Work};
use super::{Topology, leg};

const MAX_PREPARATION_ROUTES: usize = 2;
const NO_CEILING: i64 = i64::MAX / 4;

pub(super) struct Alternative {
    pub routes: RouteEdits,
    pub agents: Vec<u32>,
    /// Ticket, committed finish, required finish for the proposed order.
    pub critical: Vec<(u32, i64, i64)>,
}

fn is_preparation(state: &State<'_>, top: Topology<'_>, agent: u32) -> bool {
    state.route(agent).iter().all(|&t| {
        let job = &state.problem().tickets[t as usize];
        !job.pinned
            && job.kind == TicketKind::Service
            && top.pred[t as usize].is_empty()
            && top.groups[top.group_of[t as usize] as usize].len() == 1
    })
}

fn caps_for_route(p: &Problem, a: u32, stops: &[u32], caps: &mut [Option<i64>]) -> TrialResult<()> {
    let agent = &p.agents[a as usize];
    let mut next = agent.end_location;
    let mut ceiling = agent.end_time.unwrap_or(NO_CEILING);
    for &t in stops.iter().rev() {
        let job = &p.tickets[t as usize];
        let travel = leg(p, agent.matrix, job.location, next);
        if travel.unreachable {
            return Err("prep_unreachable");
        }
        ceiling = job
            .latest_start
            .min(job.latest_end - job.duration)
            .min(ceiling - travel.schedule - job.duration);
        caps[t as usize] = Some(ceiling);
        next = job.location;
    }
    Ok(())
}

pub(super) fn propose(
    state: &State<'_>,
    top: Topology<'_>,
    assignments: &RouteEdits,
    fixed_ready: &[i64],
    work: &mut Work<'_>,
) -> TrialResult<Alternative> {
    if work.exhausted() {
        return Err("budget");
    }
    let p = state.problem();
    let delivery_agents: BTreeSet<_> = assignments.iter().map(|(a, _)| *a).collect();
    let related: BTreeSet<_> = assignments
        .iter()
        .flat_map(|(_, jobs)| jobs)
        .flat_map(|&t| &top.pred[t as usize])
        .filter_map(|&t| state.agent_of(t))
        .filter(|a| !delivery_agents.contains(a))
        .collect();
    if p.execution.active {
        return Err("prep_structure");
    }
    let flexible: BTreeSet<_> = related
        .into_iter()
        .filter(|&a| is_preparation(state, top, a))
        .collect();
    if flexible.is_empty() {
        return Err("no_reorderable_preparation");
    }
    let mut ready = fixed_ready.to_vec();
    for &t in assignments.iter().flat_map(|(_, jobs)| jobs) {
        ready[t as usize] = top.pred[t as usize]
            .iter()
            .copied()
            .filter(|&b| top.group_of[b as usize] != top.group_of[t as usize])
            .filter_map(|b| {
                let a = state.agent_of(b)?;
                let job = &p.tickets[b as usize];
                if flexible.contains(&a) {
                    Some(job.earliest_start.max(p.agents[a as usize].start_time) + job.duration)
                } else {
                    state.scheduled(b).map(|(_, end)| end)
                }
            })
            .max()
            .unwrap_or(i64::MIN);
    }
    let mut routes = work
        .place(p, top, assignments, &ready)
        .map_err(|reason| match reason {
            "route_timing" => "delivery_timing_with_early_preparation",
            _ => reason,
        })?;
    let mut delivery_caps = vec![None; p.tickets.len()];
    for (agent, stops) in &routes {
        caps_for_route(p, *agent, stops, &mut delivery_caps)?;
    }
    // A preparation stop can feed several runs. Bound its finish by the
    // affected new orders and by the original order on every other successor
    // route, then propagate the entire patch in the real engine.
    let outside: BTreeSet<_> = flexible
        .iter()
        .flat_map(|&a| state.route(a))
        .flat_map(|&t| &top.succ[t as usize])
        .filter_map(|&t| state.agent_of(t))
        .filter(|a| !delivery_agents.contains(a))
        .collect();
    for agent in outside {
        caps_for_route(p, agent, state.route(agent), &mut delivery_caps)?;
    }
    let mut critical = Vec::new();
    let mut agents = Vec::new();
    let mut latest = vec![NO_CEILING; p.tickets.len()];
    for a in flexible {
        let mut change = false;
        for &t in state.route(a) {
            let required = top.succ[t as usize]
                .iter()
                .filter_map(|&n| delivery_caps[n as usize])
                .min();
            if let Some(deadline) = required {
                latest[t as usize] = deadline - p.tickets[t as usize].duration;
                let (_, end) = state.scheduled(t).ok_or("prep_not_scheduled")?;
                if end > deadline {
                    critical.push((t, end, deadline));
                    change = true;
                }
            }
        }
        if change {
            agents.push(a);
        }
    }
    if agents.is_empty() {
        return Err("prep_no_required_change");
    }
    if agents.len() > MAX_PREPARATION_ROUTES {
        return Err("prep_route_limit");
    }
    let free = vec![i64::MIN; p.tickets.len()];
    for &a in &agents {
        let mut jobs = state.route(a).to_vec();
        jobs.sort_unstable();
        let order =
            work.fit(p, top, a, &jobs, &free, Some(&latest))
                .map_err(|reason| match reason {
                    "route_timing" => "preparation_timing",
                    _ => reason,
                })?;
        routes.push((a, order));
    }
    Ok(Alternative {
        routes,
        agents,
        critical,
    })
}
