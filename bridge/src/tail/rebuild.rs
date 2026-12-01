//! Speculative rebuild for isolated preparation and delivery fleets.

use std::cmp::Reverse;

use serde::Deserialize;
use vrp_core::Solution;
use vrp_core::eval::{Scratch, evaluate_route};
use vrp_core::problem::Agent;

use super::*;

const MAX_REBUILDS: usize = 10;
const DEPOT_NODES: usize = 600;
const DEPOT_FITS: usize = 12_000;
const EXCHANGE_NODES: usize = 20_000;
const EXCHANGE_FITS: usize = 600_000;
const EXCHANGE_TARGETS: usize = 6;

struct Layout {
    by_depot: BTreeMap<u32, Vec<u32>>,
    cold_agents: Vec<bool>,
    preparation: Vec<u32>,
    latest: Vec<i64>,
}

#[derive(Deserialize)]
pub struct ShiftHints {
    pub preparation: Vec<u32>,
    pub vehicles: Vec<(u32, Vec<u32>)>,
}

struct ShiftOrder {
    preparation: Vec<usize>,
    ranks: HashMap<(u32, u32), usize>,
}

impl ShiftOrder {
    fn from_hints(
        p: &Problem,
        top: Topology<'_>,
        layout: &Layout,
        hints: ShiftHints,
    ) -> Result<Self, String> {
        let mut sorted = hints.preparation.clone();
        sorted.sort_unstable();
        if sorted != layout.preparation {
            return Err("preparation priorities must cover each preparation stop once".into());
        }
        let mut order = Self {
            preparation: vec![usize::MAX; p.tickets.len()],
            ranks: HashMap::new(),
        };
        for (i, t) in hints.preparation.into_iter().enumerate() {
            order.preparation[t as usize] = i;
        }
        let mut batches = BTreeMap::new();
        for (t, resources) in hints.vehicles {
            let group = *top.group_of.get(t as usize).ok_or("unknown hinted batch")?;
            if top.groups[group as usize].len() < 2 || batches.insert(group, ()).is_some() {
                return Err("hint does not identify a distinct batch".into());
            }
            for (i, a) in resources.into_iter().enumerate() {
                if a as usize >= p.agents.len() || order.ranks.insert((group, a), i).is_some() {
                    return Err("invalid hinted resource ranking".into());
                }
            }
        }
        if batches.len() != layout.by_depot.values().map(Vec::len).sum::<usize>() {
            return Err("vehicle priorities must cover every batch".into());
        }
        Ok(order)
    }

    fn rank(&self, group: u32, a: u32) -> usize {
        self.ranks.get(&(group, a)).copied().unwrap_or(usize::MAX)
    }
}

fn upper(p: &Problem, ticket: u32) -> i64 {
    let job = &p.tickets[ticket as usize];
    job.latest_start.min(job.latest_end - job.duration)
}

struct ReverseRoute<'a> {
    p: &'a Problem,
    agent: &'a Agent,
    release: u32,
    deliveries: &'a [u32],
}

impl ReverseRoute<'_> {
    fn latest_at(&self, ticket: u32, next: u32, latest: i64) -> Option<i64> {
        let job = &self.p.tickets[ticket as usize];
        let travel = leg(self.p, self.agent.matrix, job.location, next);
        let start = upper(self.p, ticket).min(latest - travel.schedule - job.duration);
        (!travel.unreachable && start >= job.earliest_start).then_some(start)
    }

    fn window(&self, left: u32, next: u32, latest: i64) -> Option<i64> {
        if left == 0 {
            let t = self.release;
            let start = self.latest_at(t, next, latest)?;
            let location = self.p.tickets[t as usize].location;
            let first = leg(
                self.p,
                self.agent.matrix,
                self.agent.start_location,
                location,
            );
            return (!first.unreachable && self.agent.start_time + first.schedule <= start)
                .then_some(start);
        }
        self.deliveries
            .iter()
            .enumerate()
            .filter_map(|(i, &t)| {
                let bit = 1 << i;
                if left & bit == 0 {
                    return None;
                }
                let start = self.latest_at(t, next, latest)?;
                self.window(left ^ bit, self.p.tickets[t as usize].location, start)
            })
            .max()
    }
}

impl Layout {
    fn new(search: &Completion<'_, '_>) -> Option<Self> {
        let p = search.p;
        let top = search.topology;
        let mut by_depot: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        let mut cold_agents = vec![false; p.agents.len()];
        let mut preparation = Vec::new();
        let mut latest: Vec<_> = (0..p.tickets.len() as u32).map(|t| upper(p, t)).collect();
        let mut covered = vec![false; p.tickets.len()];
        for (g, jobs) in top.groups.iter().enumerate() {
            if search.budget.exhausted(search.ticks) {
                return None;
            }
            if jobs.len() < 2 {
                continue;
            }
            if jobs.len() > 6 || jobs.iter().any(|&t| p.tickets[t as usize].pinned) {
                return None;
            }
            let mut roots = jobs
                .iter()
                .copied()
                .filter(|&t| p.tickets[t as usize].kind == TicketKind::Service);
            let release = roots.next()?;
            if roots.next().is_some() {
                return None;
            }
            let before = &top.pred[release as usize];
            let deliveries: Vec<_> = jobs.iter().copied().filter(|&t| t != release).collect();
            if before.is_empty()
                || before.iter().any(|&t| {
                    p.tickets[t as usize].kind != TicketKind::Service
                        || p.tickets[t as usize].pinned
                        || !top.pred[t as usize].is_empty()
                        || top.groups[top.group_of[t as usize] as usize].len() != 1
                })
                || deliveries.iter().any(|&t| {
                    p.tickets[t as usize].kind != TicketKind::Delivery
                        || top.pred[t as usize] != [release]
                        || !top.succ[t as usize].is_empty()
                })
                || top.succ[release as usize]
                    .iter()
                    .any(|t| !deliveries.contains(t))
            {
                return None;
            }
            let mut demand = vec![0; p.dims];
            for &t in &deliveries {
                for (total, quantity) in demand.iter_mut().zip(p.demand(t)) {
                    *total += quantity;
                }
            }
            let mut latest_release = None;
            for &a in &top.eligible[release as usize] {
                if !deliveries
                    .iter()
                    .all(|&t| top.eligible[t as usize].binary_search(&a).is_ok())
                {
                    continue;
                }
                cold_agents[a as usize] = true;
                if demand
                    .iter()
                    .zip(p.limit(a))
                    .any(|(load, limit)| load > limit)
                {
                    continue;
                }
                let agent = &p.agents[a as usize];
                let visit = ReverseRoute {
                    p,
                    agent,
                    release,
                    deliveries: &deliveries,
                };
                let possible = visit.window(
                    (1 << deliveries.len()) - 1,
                    agent.end_location,
                    agent.end_time.unwrap_or(i64::MAX / 4),
                );
                latest_release = latest_release.max(possible);
            }
            let latest_release = latest_release?;
            for &t in before {
                latest[t as usize] =
                    latest[t as usize].min(latest_release - p.tickets[t as usize].duration);
                preparation.push(t);
                covered[t as usize] = true;
            }
            for &t in jobs {
                covered[t as usize] = true;
            }
            by_depot
                .entry(p.tickets[release as usize].location)
                .or_default()
                .push(g as u32);
        }
        if by_depot.is_empty() || covered.iter().any(|&c| !c) {
            return None;
        }
        preparation.sort_unstable();
        preparation.dedup();
        Some(Self {
            by_depot,
            cold_agents,
            preparation,
            latest,
        })
    }
}

fn mix(v: u64) -> u64 {
    let v = (v ^ (v >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    let v = (v ^ (v >> 27)).wrapping_mul(0x94d049bb133111eb);
    v ^ (v >> 31)
}

fn prepare(
    search: &mut Completion<'_, '_>,
    layout: &Layout,
    seed: u64,
    attempt: usize,
) -> Option<Routes> {
    let p = search.p;
    let caps = (attempt % 3 != 2).then_some(layout.latest.as_slice());
    let mut preparation = layout.preparation.clone();
    preparation.sort_by_key(|&t| {
        let job = &p.tickets[t as usize];
        let latest = layout.latest[t as usize];
        let priority = if attempt.is_multiple_of(3) {
            latest
        } else {
            job.earliest_start
        };
        (priority, mix(seed ^ t as u64))
    });
    prepare_in_order(search, layout, seed, preparation, caps, false)
}

fn prepare_in_order(
    search: &mut Completion<'_, '_>,
    layout: &Layout,
    seed: u64,
    preparation: Vec<u32>,
    caps: Option<&[i64]>,
    keep_partial: bool,
) -> Option<Routes> {
    let p = search.p;
    let topo = search.topology;
    let mut routes = vec![Vec::new(); p.agents.len()];
    let ready = vec![i64::MIN; p.tickets.len()];
    let mut scratch = Scratch::new(p.dims);
    for t in preparation {
        let mut best = None;
        let bounds = RouteBounds {
            p,
            pred: topo.pred,
            ready: &ready,
            latest: caps,
            budget: search.budget,
            ticks: search.ticks,
        };
        for &a in &topo.eligible[t as usize] {
            if bounds.budget.exhausted(bounds.ticks) {
                return None;
            }
            if layout.cold_agents[a as usize] {
                continue;
            }
            let mut jobs = routes[a as usize].clone();
            jobs.push(t);
            jobs.sort_unstable();
            let (found, nodes) = fit_route(&bounds, a, &jobs);
            search.stats.route_trials += 1;
            search.stats.route_nodes += nodes;
            search.stats.route_limits += usize::from(matches!(found, Fit::Limited));
            if let Fit::Found(order) = found {
                let mut finish = 0;
                evaluate_route(p, a, &order, &mut scratch, |v, _, _, end| {
                    if v == t {
                        finish = end;
                    }
                });
                let key = (finish, mix(seed ^ a as u64));
                if best.as_ref().is_none_or(|(prior, _, _)| key < *prior) {
                    best = Some((key, a, order));
                }
            }
        }
        if let Some((_, agent, order)) = best {
            routes[agent as usize] = order;
        } else if !keep_partial {
            return None;
        }
    }
    Some(routes)
}

struct DepotSearch<'a> {
    home: u32,
    spread: bool,
    seed: u64,
    nodes: usize,
    limit: usize,
    hints: Option<&'a ShiftOrder>,
}

type Assignments = Vec<(u32, Vec<u32>)>;

impl DepotSearch<'_> {
    fn blocked_options(
        search: &mut Completion<'_, '_>,
        groups: &[u32],
        menus: &[Assignments],
        agent: u32,
        newer: &[u32],
    ) -> usize {
        let mut pressure = 0;
        for (&group, choices) in groups.iter().zip(menus) {
            if !choices.iter().any(|(a, _)| *a == agent) {
                continue;
            }
            let mut merged = newer.to_vec();
            merged.extend(&search.topology.groups[group as usize]);
            if search.fit(agent, merged).is_none() {
                pressure += 10_000 / (choices.len() * choices.len());
            }
        }
        pressure
    }

    fn complete(
        &mut self,
        search: &mut Completion<'_, '_>,
        routes: &mut Routes,
        groups: &mut [u32],
    ) -> bool {
        if groups.is_empty() {
            return true;
        }
        if search.remaining == 0
            || self.nodes >= self.limit
            || search.budget.exhausted(search.ticks)
        {
            return false;
        }
        self.nodes += 1;
        // Choose the group with the fewest feasible owners for the current
        // route sets, then backtrack over its feasible assignments.
        let mut menus = Vec::with_capacity(groups.len());
        let mut selected = 0;
        for (i, &g) in groups.iter().enumerate() {
            let jobs = &search.topology.groups[g as usize];
            let mut choices = Vec::new();
            for a in search.owners[g as usize].clone() {
                if search.p.agents[a as usize].start_location != self.home {
                    continue;
                }
                let mut merged = routes[a as usize].clone();
                merged.extend(jobs);
                if let Some(order) = search.fit(a, merged) {
                    choices.push((a, order));
                }
            }
            if choices.is_empty() {
                return false;
            }
            if menus
                .get(selected)
                .is_none_or(|old: &Assignments| choices.len() < old.len())
            {
                selected = i;
            }
            menus.push(choices);
        }
        let group = groups[selected];
        let mut choices: Vec<_> = std::mem::take(&mut menus[selected])
            .into_iter()
            .map(|(a, order)| {
                let pressure = if self.limit == EXCHANGE_NODES {
                    Self::blocked_options(search, groups, &menus, a, &order)
                } else {
                    0
                };
                let stops = routes[a as usize].len();
                let tie = if self.spread {
                    stops
                } else {
                    MAX_ROUTE_JOBS - stops
                };
                let hint = self.hints.map_or(0, |h| h.rank(group, a));
                ((pressure, hint, tie, mix(self.seed ^ a as u64)), a, order)
            })
            .collect();
        choices.sort_unstable_by_key(|(key, _, _)| *key);
        groups.swap(0, selected);
        for (_, a, order) in choices {
            let old = std::mem::replace(&mut routes[a as usize], order);
            if self.complete(search, routes, &mut groups[1..]) {
                return true;
            }
            routes[a as usize] = old;
        }
        groups.swap(0, selected);
        false
    }
}

fn dispatch(
    search: &mut Completion<'_, '_>,
    mut routes: Routes,
    layout: &Layout,
    seed: u64,
    attempt: usize,
    hints: Option<&ShiftOrder>,
) -> Routes {
    let mut overflow = Vec::new();
    for (&home, groups) in &layout.by_depot {
        let mut groups = groups.clone();
        groups.sort_by_key(|&g| {
            let candidates = &search.owners[g as usize];
            (
                candidates.len(),
                Reverse(search.topology.groups[g as usize].len()),
                mix(seed ^ g as u64),
            )
        });
        search.remaining = DEPOT_FITS;
        let mut depot = DepotSearch {
            home,
            spread: !attempt.is_multiple_of(2),
            seed,
            nodes: 0,
            limit: DEPOT_NODES,
            hints,
        };
        if !depot.complete(search, &mut routes, &mut groups) {
            overflow.extend(groups);
        }
        search.stats.depot_search_nodes += depot.nodes;
        search.stats.assignment_limits +=
            usize::from(depot.nodes == DEPOT_NODES || search.remaining == 0);
    }
    // Shared depots can cover groups not completed in their local region.
    for g in overflow {
        search.remaining = MAX_INSERTIONS;
        let mut patch = Patch::new();
        let preferred = hints.and_then(|h| {
            search.owners[g as usize]
                .iter()
                .copied()
                .min_by_key(|&a| h.rank(g, a))
        });
        if search.insert(
            &routes,
            &mut patch,
            GroupOrder {
                group: g,
                jobs: &search.topology.groups[g as usize],
                preferred,
                exclude: None,
            },
            &mut Vec::new(),
        ) {
            for (a, order) in patch {
                routes[a as usize] = order;
            }
        }
    }
    routes
}

fn commit(
    state: &mut State,
    search: &mut Completion<'_, '_>,
    current: &mut Routes,
    routes: Routes,
    ticks: &mut u64,
    operator: &'static str,
) -> bool {
    let assigned: usize = current.iter().map(Vec::len).sum();
    let count: usize = routes.iter().map(Vec::len).sum();
    if count <= assigned || search.budget.exhausted(*ticks) {
        return false;
    }
    let gain = search.p.weights.get(C::TicketUnassigned).hard * (count - assigned) as i64;
    let edits: Vec<_> = routes
        .iter()
        .zip(current.iter())
        .enumerate()
        .filter_map(|(a, (new, old))| (new != old).then_some((a as u32, new.as_slice())))
        .collect();
    let before = state.score();
    let after = state.apply_if(Change { routes: &edits }, |score, physical| {
        physical
            && score > before
            && score.hard >= before.hard + gain
            && !search.budget.exhausted(*ticks)
    });
    *ticks += 1;
    search.ticks = *ticks;
    search.stats.full_trials += 1;
    if let Some(after) = after {
        search.stats.commits.push(RepairMove {
            operator,
            group: None,
            added: count - assigned,
            ejected: Vec::new(),
            routes: edits.iter().map(|&(a, _)| a).collect(),
            after: packed(after),
        });
        *current = routes;
        true
    } else {
        search.stats.rejected += 1;
        false
    }
}

fn exchange(
    state: &mut State,
    search: &mut Completion<'_, '_>,
    routes: &mut Routes,
    seed: u64,
    ticks: &mut u64,
    capacity_first: bool,
) {
    // The upstream work is fixed within this phase. Rebuild the cache against
    // its committed times before packing occupied routes around a left-out group.
    let mut local = Completion::new(state, search.topology, search.budget, *ticks);
    local.stats = std::mem::take(&mut search.stats);
    if capacity_first {
        for _ in 0..EXCHANGE_TARGETS {
            if local.budget.exhausted(*ticks) {
                break;
            }
            let Some(next) = super::capacity::propose(&mut local, routes) else {
                break;
            };
            if !commit(state, &mut local, routes, next, ticks, "capacity_exchange") {
                break;
            }
        }
    }
    let mut missing: Vec<_> = (0..local.owners.len() as u32)
        .filter(|&g| {
            !local.owners[g as usize].is_empty()
                && local.topology.groups[g as usize]
                    .iter()
                    .all(|&t| state.agent_of(t).is_none())
        })
        .collect();
    missing.sort_by_key(|&g| (local.owners[g as usize].len(), mix(seed ^ g as u64)));
    if missing.len() > EXCHANGE_TARGETS {
        search.stats = local.stats;
        return;
    }
    for g in missing {
        let mut depots: Vec<_> = local.owners[g as usize]
            .iter()
            .map(|&a| local.p.agents[a as usize].start_location)
            .collect();
        depots.sort_unstable();
        depots.dedup();
        for home in depots {
            if local.budget.exhausted(*ticks) {
                break;
            }
            let mut packing = routes.clone();
            let mut groups = vec![g];
            for (agent, route) in packing.iter_mut().enumerate() {
                if local.p.agents[agent].start_location == home
                    && route
                        .iter()
                        .all(|&t| local.supported[local.topology.group_of[t as usize] as usize])
                {
                    groups.extend(route.drain(..).map(|t| local.topology.group_of[t as usize]));
                }
            }
            groups.sort_unstable();
            groups.dedup();
            if groups.iter().any(|&other| {
                other != g
                    && local.topology.groups[other as usize].iter().any(|&t| {
                        state
                            .agent_of(t)
                            .is_none_or(|a| !packing[a as usize].is_empty())
                    })
            }) {
                continue;
            }
            groups.sort_by_key(|&other| (other != g, mix(seed ^ other as u64)));
            local.remaining = EXCHANGE_FITS;
            let mut depot = DepotSearch {
                home,
                spread: false,
                seed,
                nodes: 0,
                limit: EXCHANGE_NODES,
                hints: None,
            };
            let complete = depot.complete(&mut local, &mut packing, &mut groups);
            local.stats.depot_search_nodes += depot.nodes;
            local.stats.assignment_limits +=
                usize::from(depot.nodes == EXCHANGE_NODES || local.remaining == 0);
            local.stats.depot_exchanges += 1;
            if complete && commit(state, &mut local, routes, packing, ticks, "depot_exchange") {
                break;
            }
        }
    }
    search.stats = local.stats;
}

pub(super) fn rebuild(
    state: &mut State,
    current: &Routes,
    search: &mut Completion<'_, '_>,
    seed: u64,
    ticks: &mut u64,
    capacity_first: bool,
) {
    let Some(layout) = Layout::new(search) else {
        return;
    };
    let mut current = current.clone();
    for attempt in 0..MAX_REBUILDS {
        if search.budget.exhausted(*ticks)
            || current.iter().map(Vec::len).sum::<usize>() == search.p.tickets.len()
        {
            return;
        }
        search.stats.preparation_rebuilds += 1;
        let attempt_seed = mix(seed.wrapping_add(attempt as u64));
        let Some(routes) = prepare(search, &layout, attempt_seed, attempt) else {
            continue;
        };
        let prepared = Solution { routes };
        let Ok(prep_state) = State::new(search.p, &prepared) else {
            continue;
        };
        let mut delivery = Completion::new(&prep_state, search.topology, search.budget, *ticks);
        let routes = dispatch(
            &mut delivery,
            prepared.routes,
            &layout,
            attempt_seed,
            attempt,
            None,
        );
        search.stats.route_trials += delivery.stats.route_trials;
        search.stats.route_nodes += delivery.stats.route_nodes;
        search.stats.route_limits += delivery.stats.route_limits;
        search.stats.cache_hits += delivery.stats.cache_hits;
        search.stats.depot_search_nodes += delivery.stats.depot_search_nodes;
        search.stats.assignment_limits += delivery.stats.assignment_limits;
        commit(state, search, &mut current, routes, ticks, "rebuild");
    }
    exchange(state, search, &mut current, seed, ticks, capacity_first);
}

pub fn seed_shift(
    state: &mut State<'_>,
    top: Topology<'_>,
    seed: u64,
    budget: &Budget,
    ticks: &mut u64,
    hints: Option<ShiftHints>,
    spread: bool,
) -> Result<RepairStats, String> {
    let p = state.problem();
    let mut current = state.solution().routes;
    if p.execution.active || current.iter().any(|r| !r.is_empty()) {
        return Err("whole-shift construction requires a new static request".into());
    }
    let mut search = Completion::new(state, top, budget, *ticks);
    let Some(layout) = Layout::new(&search) else {
        return Ok(search.stats);
    };
    let hints = hints
        .map(|h| ShiftOrder::from_hints(p, top, &layout, h))
        .transpose()?;
    let mut prep = layout.preparation.clone();
    prep.sort_by_key(|&t| {
        (
            hints.as_ref().map_or(0, |h| h.preparation[t as usize]),
            layout.latest[t as usize],
            mix(seed ^ t as u64),
        )
    });
    let Some(routes) =
        prepare_in_order(&mut search, &layout, seed, prep, Some(&layout.latest), true)
    else {
        return Ok(search.stats);
    };
    let prepared = Solution { routes };
    let prepare_state = State::new(p, &prepared).map_err(|err| err.to_string())?;
    let mut delivery = Completion::new(&prepare_state, top, budget, *ticks);
    let routes = dispatch(
        &mut delivery,
        prepared.routes,
        &layout,
        seed,
        usize::from(spread),
        hints.as_ref(),
    );
    search.stats.route_trials += delivery.stats.route_trials;
    search.stats.route_nodes += delivery.stats.route_nodes;
    search.stats.route_limits += delivery.stats.route_limits;
    search.stats.cache_hits += delivery.stats.cache_hits;
    search.stats.depot_search_nodes += delivery.stats.depot_search_nodes;
    search.stats.assignment_limits += delivery.stats.assignment_limits;
    commit(
        state,
        &mut search,
        &mut current,
        routes,
        ticks,
        "whole_shift",
    );
    Ok(search.stats)
}
