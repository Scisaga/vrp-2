//! Bounded route and assignment search for delivery groups.

mod capacity;
pub(crate) mod decision;
mod preparation;
mod rebuild;

pub use rebuild::{ShiftHints, seed_shift};

use std::collections::{BTreeMap, HashMap};

use serde::Serialize;
use vrp_core::eval::leg;
use vrp_core::{Change, ConstraintId as C, Problem, State, TicketKind};

use crate::session::{Budget, packed};

const MAX_GROUP_JOBS: usize = 8;
const MAX_ROUTE_JOBS: usize = 32;
const MAX_ROUTE_NODES: usize = 2_048;
const MAX_INSERTIONS: usize = 240;
const MAX_EJECTED: usize = 3;
const MAX_PASSES: usize = 4;

#[derive(Clone, Copy)]
pub struct Topology<'a> {
    pub groups: &'a [Vec<u32>],
    pub group_of: &'a [u32],
    pub eligible: &'a [Vec<u32>],
    pub pred: &'a [Vec<u32>],
    pub succ: &'a [Vec<u32>],
}

#[derive(Default, Serialize)]
pub struct RepairStats {
    groups: usize,
    visits: usize,
    route_trials: usize,
    route_nodes: usize,
    route_limits: usize,
    cache_hits: usize,
    assignment_limits: usize,
    full_trials: u64,
    rejected: u64,
    preparation_rebuilds: usize,
    depot_search_nodes: usize,
    depot_exchanges: usize,
    capacity_candidates: usize,
    pub commits: Vec<RepairMove>,
}

#[derive(Serialize)]
pub struct RepairMove {
    operator: &'static str,
    group: Option<u32>,
    added: usize,
    ejected: Vec<u32>,
    routes: Vec<u32>,
    after: [i64; 3],
}

pub struct RepairOptions {
    pub rebuild: bool,
    pub capacity_first: bool,
}

type Routes = Vec<Vec<u32>>;
type Patch = BTreeMap<u32, Vec<u32>>;
type RouteKey = (u32, Vec<u32>);

#[derive(Clone)]
enum Fit {
    Found(Vec<u32>),
    Infeasible,
    Limited,
}

fn route<'a>(base: &'a Routes, patch: &'a Patch, agent: u32) -> &'a [u32] {
    patch
        .get(&agent)
        .map_or(base[agent as usize].as_slice(), Vec::as_slice)
}

struct RouteSearch<'a> {
    earliest: Vec<i64>,
    latest: Vec<i64>,
    duration: Vec<i64>,
    travel: Vec<Vec<Option<i64>>>,
    min_inbound: Vec<i64>,
    predecessors: Vec<u64>,
    shift_end: i64,
    budget: &'a Budget,
    ticks: u64,
    seen: HashMap<(u64, usize), i64>,
    nodes: usize,
    limited: bool,
}

impl RouteSearch<'_> {
    fn walk(&mut self, left: u64, last: usize, clock: i64, order: &mut Vec<usize>) -> bool {
        self.nodes += 1;
        if self.nodes > MAX_ROUTE_NODES
            || (self.nodes & 31 == 0 && self.budget.exhausted(self.ticks))
        {
            self.limited = true;
            return false;
        }
        let end = self.earliest.len();
        if left == 0 {
            return self.travel[last][end].is_some_and(|leg| clock + leg <= self.shift_end);
        }
        if self
            .seen
            .get(&(left, last))
            .is_some_and(|&previous| previous <= clock)
        {
            return false;
        }
        self.seen.insert((left, last), clock);
        let remaining = (0..end).filter(|&i| left & (1 << i) != 0);
        if remaining
            .clone()
            .any(|i| clock + self.min_inbound[i] > self.latest[i])
        {
            return false;
        }
        let mut options = Vec::new();
        for i in remaining {
            if left & self.predecessors[i] != 0 {
                continue;
            }
            if let Some(leg) = self.travel[last][i] {
                let time = (clock + leg).max(self.earliest[i]);
                if time <= self.latest[i] {
                    options.push((self.latest[i] - time, time + self.duration[i], i));
                }
            }
        }
        options.sort_unstable();
        for (_, finish, next) in options {
            order.push(next);
            if self.walk(left ^ (1 << next), next, finish, order) {
                return true;
            }
            order.pop();
            if self.limited {
                break;
            }
        }
        false
    }
}

struct RouteBounds<'a> {
    p: &'a Problem,
    pred: &'a [Vec<u32>],
    ready: &'a [i64],
    latest: Option<&'a [i64]>,
    budget: &'a Budget,
    ticks: u64,
}

fn fit_route(bounds: &RouteBounds<'_>, agent: u32, jobs: &[u32]) -> (Fit, usize) {
    let p = bounds.p;
    if jobs.is_empty() {
        return (Fit::Found(Vec::new()), 0);
    }
    let n = jobs.len();
    let a = &p.agents[agent as usize];
    if n > MAX_ROUTE_JOBS {
        return (Fit::Limited, 0);
    }
    if a.max_tickets > 0 && n > a.max_tickets as usize {
        return (Fit::Infeasible, 0);
    }
    // All movable stops are services or deliveries. The initial load is the
    // route peak, so membership determines capacity before sequence search.
    let mut load = vec![0; p.dims];
    for &t in jobs {
        if p.tickets[t as usize].kind == TicketKind::Delivery {
            for (total, demand) in load.iter_mut().zip(p.demand(t)) {
                *total += demand;
            }
        }
    }
    if load
        .iter()
        .zip(p.limit(agent))
        .any(|(load, limit)| load > limit)
    {
        return (Fit::Infeasible, 0);
    }
    let locations: Vec<_> = jobs
        .iter()
        .map(|&t| p.tickets[t as usize].location)
        .collect();
    let sources = locations.iter().copied().chain([a.start_location]);
    let travel: Vec<Vec<_>> = sources
        .map(|from| {
            locations
                .iter()
                .copied()
                .chain([a.end_location])
                .map(|to| {
                    let cost = leg(p, a.matrix, from, to);
                    (!cost.unreachable).then_some(cost.schedule)
                })
                .collect()
        })
        .collect();
    let min_inbound = (0..n)
        .map(|to| {
            travel
                .iter()
                .enumerate()
                .filter(|(from, _)| *from != to)
                .filter_map(|(_, legs)| legs[to])
                .min()
                .unwrap_or(i64::MAX / 4)
        })
        .collect();
    let predecessors = jobs
        .iter()
        .map(|&t| {
            bounds.pred[t as usize]
                .iter()
                .filter_map(|b| jobs.binary_search(b).ok())
                .fold(0, |mask, b| mask | (1 << b))
        })
        .collect();
    let dur: Vec<_> = jobs
        .iter()
        .map(|&t| p.tickets[t as usize].duration)
        .collect();
    let mut search = RouteSearch {
        earliest: jobs
            .iter()
            .map(|&t| {
                p.tickets[t as usize]
                    .earliest_start
                    .max(bounds.ready[t as usize])
            })
            .collect(),
        latest: jobs
            .iter()
            .zip(&dur)
            .map(|(&t, &d)| {
                let ticket = p.tickets[t as usize];
                let latest = ticket.latest_start.min(ticket.latest_end - d);
                bounds
                    .latest
                    .map_or(latest, |caps| latest.min(caps[t as usize]))
            })
            .collect(),
        duration: dur,
        travel,
        min_inbound,
        predecessors,
        shift_end: a.end_time.unwrap_or(i64::MAX / 4),
        budget: bounds.budget,
        ticks: bounds.ticks,
        seen: HashMap::new(),
        nodes: 0,
        limited: false,
    };
    let mut order = Vec::with_capacity(n);
    let result = if search.walk((1 << n) - 1, n, a.start_time, &mut order) {
        Fit::Found(order.into_iter().map(|i| jobs[i]).collect())
    } else if search.limited {
        Fit::Limited
    } else {
        Fit::Infeasible
    };
    (result, search.nodes)
}

struct Completion<'a, 'p> {
    p: &'p Problem,
    topology: Topology<'a>,
    supported: Vec<bool>,
    ready: Vec<i64>,
    owners: Vec<Vec<u32>>,
    budget: &'a Budget,
    ticks: u64,
    remaining: usize,
    cache: HashMap<RouteKey, Fit>,
    stats: RepairStats,
}

impl<'a, 'p> Completion<'a, 'p> {
    fn new(state: &State<'p>, topology: Topology<'a>, budget: &'a Budget, ticks: u64) -> Self {
        Self::for_scope(state, topology, budget, ticks, true)
    }

    fn for_scope(
        state: &State<'p>,
        topology: Topology<'a>,
        budget: &'a Budget,
        ticks: u64,
        closed: bool,
    ) -> Self {
        let p = state.problem();
        let mut ready = vec![i64::MIN; p.tickets.len()];
        let supported: Vec<_> = topology
            .groups
            .iter()
            .enumerate()
            .map(|(group, jobs)| {
                // Moving these routes can affect only their own assigned groups.
                // All inbound edges from other groups refer to unchanged stops.
                (2..=MAX_GROUP_JOBS).contains(&jobs.len())
                    && jobs.iter().all(|&t| {
                        let ticket = &p.tickets[t as usize];
                        !ticket.pinned
                            && ticket.kind != TicketKind::Pickup
                            && (!closed
                                || topology.succ[t as usize].iter().all(|&next| {
                                    topology.group_of[next as usize] as usize == group
                                }))
                            && topology.pred[t as usize].iter().all(|&before| {
                                topology.group_of[before as usize] as usize == group
                                    || state.scheduled(before).is_some_and(|(_, end)| {
                                        ready[t as usize] = ready[t as usize].max(end);
                                        true
                                    })
                            })
                    })
            })
            .collect();
        let usable: Vec<_> = (0..p.agents.len() as u32)
            .map(|a| {
                state
                    .route(a)
                    .iter()
                    .all(|&t| supported[topology.group_of[t as usize] as usize])
            })
            .collect();
        let owners = topology
            .groups
            .iter()
            .enumerate()
            .map(|(g, jobs)| {
                if !supported[g] {
                    return Vec::new();
                }
                topology.eligible[jobs[0] as usize]
                    .iter()
                    .copied()
                    .filter(|&a| {
                        usable[a as usize]
                            && jobs[1..]
                                .iter()
                                .all(|&t| topology.eligible[t as usize].binary_search(&a).is_ok())
                    })
                    .collect()
            })
            .collect();
        let stats = RepairStats {
            groups: supported.iter().filter(|&&valid| valid).count(),
            ..RepairStats::default()
        };
        Self {
            p,
            topology,
            supported,
            ready,
            owners,
            budget,
            ticks,
            remaining: 0,
            cache: HashMap::new(),
            stats,
        }
    }

    fn fit(&mut self, agent: u32, mut jobs: Vec<u32>) -> Option<Vec<u32>> {
        if self.remaining == 0 || self.budget.exhausted(self.ticks) {
            return None;
        }
        self.remaining -= 1;
        jobs.sort_unstable();
        let key = (agent, jobs);
        let result = if let Some(remembered) = self.cache.get(&key) {
            self.stats.cache_hits += 1;
            remembered.clone()
        } else {
            let bounds = RouteBounds {
                p: self.p,
                pred: self.topology.pred,
                ready: &self.ready,
                latest: None,
                budget: self.budget,
                ticks: self.ticks,
            };
            let (found, nodes) = fit_route(&bounds, agent, &key.1);
            self.stats.route_trials += 1;
            self.stats.route_nodes += nodes;
            self.stats.route_limits += usize::from(matches!(found, Fit::Limited));
            if !self.budget.exhausted(self.ticks) {
                self.cache.insert(key, found.clone());
            }
            found
        };
        match result {
            Fit::Found(route) => Some(route),
            _ => None,
        }
    }

    fn insert(
        &mut self,
        base: &Routes,
        patch: &mut Patch,
        item: GroupOrder<'_>,
        chain: &mut Vec<u32>,
    ) -> bool {
        let mut agents = self.owners[item.group as usize].clone();
        agents.retain(|&a| Some(a) != item.exclude);
        agents.sort_by_key(|&a| (Some(a) != item.preferred, route(base, patch, a).len(), a));
        for &agent in &agents {
            let mut tasks = route(base, patch, agent).to_vec();
            tasks.extend_from_slice(item.jobs);
            if let Some(order) = self.fit(agent, tasks) {
                patch.insert(agent, order);
                if !chain.is_empty() {
                    chain.push(item.group);
                }
                return true;
            }
        }
        if chain.len() >= MAX_EJECTED {
            return false;
        }
        for agent in agents {
            let here = route(base, patch, agent);
            let mut neighbors: Vec<_> = here
                .iter()
                .map(|&t| self.topology.group_of[t as usize])
                .filter(|&g| {
                    g != item.group
                        && !chain.contains(&g)
                        && self.owners[g as usize].iter().any(|&other| other != agent)
                })
                .collect();
            neighbors.sort_unstable();
            neighbors.dedup();
            neighbors.sort_by_key(|&g| (self.owners[g as usize].len(), g));
            for victim in neighbors {
                if self.remaining == 0 || self.budget.exhausted(self.ticks) {
                    return false;
                }
                let (displaced, mut tasks): (Vec<_>, Vec<_>) = here
                    .iter()
                    .copied()
                    .partition(|&t| self.topology.group_of[t as usize] == victim);
                tasks.extend_from_slice(item.jobs);
                let Some(order) = self.fit(agent, tasks) else {
                    continue;
                };
                let mut child = patch.clone();
                child.insert(agent, order);
                let prior = chain.len();
                chain.push(item.group);
                let returned = self.insert(
                    base,
                    &mut child,
                    GroupOrder {
                        group: victim,
                        jobs: &displaced,
                        preferred: None,
                        exclude: Some(agent),
                    },
                    chain,
                );
                if returned {
                    *patch = child;
                    return true;
                }
                chain.truncate(prior);
            }
        }
        false
    }
}

struct GroupOrder<'a> {
    group: u32,
    jobs: &'a [u32],
    preferred: Option<u32>,
    exclude: Option<u32>,
}

pub fn repair(
    state: &mut State,
    topology: Topology,
    seed: u64,
    budget: &Budget,
    ticks: &mut u64,
    options: RepairOptions,
) -> RepairStats {
    let p = state.problem();
    if p.execution.active || budget.exhausted(*ticks) {
        return RepairStats::default();
    }
    let mut search = Completion::new(state, topology, budget, *ticks);
    let mut base = state.solution().routes;
    let mut targets: Vec<_> = (0..p.tickets.len() as u32)
        .filter(|&g| {
            search.supported[g as usize]
                && !search.owners[g as usize].is_empty()
                && search.topology.groups[g as usize]
                    .iter()
                    .any(|&t| state.agent_of(t).is_none())
        })
        .collect();
    targets.sort_by_key(|&g| {
        let tie = (seed ^ g as u64).wrapping_mul(0x9e3779b97f4a7c15);
        (search.owners[g as usize].len(), tie)
    });
    for _ in 0..MAX_PASSES {
        let prior = search.stats.commits.len();
        targets.retain(|&g| {
            search.topology.groups[g as usize]
                .iter()
                .any(|&t| state.agent_of(t).is_none())
        });
        for &g in &targets {
            if budget.exhausted(*ticks) {
                return search.stats;
            }
            let jobs = search.topology.groups[g as usize].clone();
            let previous: Vec<_> = jobs.iter().filter_map(|&t| state.agent_of(t)).collect();
            if previous.iter().any(|&a| {
                base[a as usize]
                    .iter()
                    .any(|&t| !search.supported[search.topology.group_of[t as usize] as usize])
            }) {
                continue;
            }
            let mut patch = Patch::new();
            for &agent in &previous {
                patch.entry(agent).or_insert_with(|| {
                    base[agent as usize]
                        .iter()
                        .copied()
                        .filter(|t| jobs.binary_search(t).is_err())
                        .collect()
                });
            }
            search.stats.visits += 1;
            search.remaining = MAX_INSERTIONS;
            let mut chain = Vec::new();
            if !search.insert(
                &base,
                &mut patch,
                GroupOrder {
                    group: g,
                    jobs: &jobs,
                    preferred: previous.first().copied(),
                    exclude: None,
                },
                &mut chain,
            ) {
                search.stats.assignment_limits += usize::from(search.remaining == 0);
                continue;
            }
            patch.retain(|&a, stops| *stops != base[a as usize]);
            let routes: Vec<_> = patch.iter().map(|(&a, r)| (a, r.as_slice())).collect();
            let added = jobs.len() - previous.len();
            let gain = p.weights.get(C::TicketUnassigned).hard * added as i64;
            let before = state.score();
            if budget.exhausted(*ticks) {
                return search.stats;
            }
            let result = state.apply_if(Change { routes: &routes }, |score, protects_execution| {
                protects_execution
                    && score > before
                    && score.hard >= before.hard + gain
                    && !budget.exhausted(*ticks)
            });
            *ticks += 1;
            search.ticks = *ticks;
            search.stats.full_trials += 1;
            if let Some(after) = result {
                search.stats.commits.push(RepairMove {
                    operator: "ejection",
                    group: Some(g),
                    added,
                    ejected: chain.into_iter().skip(1).collect(),
                    routes: patch.keys().copied().collect(),
                    after: packed(after),
                });
                for (agent, stops) in patch {
                    base[agent as usize] = stops;
                }
            } else {
                search.stats.rejected += 1;
            }
        }
        if search.stats.commits.len() == prior {
            break;
        }
    }
    if options.rebuild
        && base.iter().map(Vec::len).sum::<usize>() < p.tickets.len()
        && !budget.exhausted(*ticks)
    {
        rebuild::rebuild(
            state,
            &base,
            &mut search,
            seed,
            ticks,
            options.capacity_first,
        );
    }
    search.stats
}
