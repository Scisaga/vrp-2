//! A versioned menu of route memberships, generated before any timetable trials.

use std::collections::{BTreeSet, HashSet};
use std::time::Instant;

use serde::Serialize;
use serde_json::{Value, json};
use vrp_core::{Change, ConstraintId as C, Problem, State, TicketKind};

use super::{Completion, Fit, RouteBounds, Topology, fit_route, leg, preparation};
use crate::session::{Budget, packed};

const MAX_MENU: usize = 256;
const MAX_CHECKS: usize = 120_000;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq, Serialize)]
struct Move {
    group: u32,
    from: Option<u32>,
    to: u32,
}

#[derive(Serialize)]
struct Choice {
    id: usize,
    anchor: u32,
    mode: &'static str,
    missing: usize,
    scarcity: usize,
    slack: i64,
    approach: i64,
    spare: f64,
    moves: Vec<Move>,
}

#[derive(Default, Serialize)]
struct Coverage {
    partial: usize,
    whole: usize,
    partial_entered: usize,
    whole_entered: usize,
    execution: usize,
    unsupported: usize,
    no_qualified_route: usize,
    split_owner: usize,
    checks: usize,
    capacity: usize,
    duplicates: usize,
    neighborhood: usize,
    anchor_caps: usize,
    direct_caps: usize,
    distinct_anchors: usize,
    paid_trials: usize,
    cutoff: Option<&'static str>,
}

#[derive(Default)]
struct Group {
    assigned: Vec<u32>,
    owner: Option<u32>,
    split: bool,
    load: Vec<i64>,
    assigned_load: Vec<i64>,
    slack: i64,
}

fn demand(state: &State<'_>, jobs: &[u32]) -> Vec<i64> {
    let p = state.problem();
    let mut result = vec![0; p.dims];
    for &ticket in jobs {
        if p.tickets[ticket as usize].kind == TicketKind::Delivery {
            for (sum, q) in result.iter_mut().zip(p.demand(ticket)) {
                *sum += q;
            }
        }
    }
    result
}

pub struct Menu {
    pub revision: u64,
    pub serial: u64,
    choices: Vec<Choice>,
    coverage: Coverage,
    ready: Vec<i64>,
    score: [i64; 3],
    unassigned: usize,
}

struct Enumerator<'a, 'p> {
    search: Completion<'a, 'p>,
    groups: Vec<Group>,
    occupied: Vec<Vec<i64>>,
    blockers: Vec<Vec<u32>>,
    seen: HashSet<(u32, Vec<Move>)>,
    coverage: Coverage,
}

pub(super) type RouteEdits = Vec<(u32, Vec<u32>)>;
pub(super) type TrialResult<T> = Result<T, &'static str>;

pub(super) struct Work<'a> {
    pub budget: &'a Budget,
    pub spent: u64,
    fits: u64,
    full: u64,
    nodes: usize,
}

impl Work<'_> {
    pub fn exhausted(&self) -> bool {
        self.budget.exhausted(self.spent)
    }

    pub fn fit(
        &mut self,
        p: &Problem,
        top: Topology<'_>,
        agent: u32,
        jobs: &[u32],
        ready: &[i64],
        latest: Option<&[i64]>,
    ) -> TrialResult<Vec<u32>> {
        if self.exhausted() {
            return Err("budget");
        }
        let bounds = RouteBounds {
            p,
            pred: top.pred,
            ready,
            latest,
            budget: self.budget,
            ticks: self.spent,
        };
        let (outcome, visited) = fit_route(&bounds, agent, jobs);
        self.spent += 1;
        self.fits += 1;
        self.nodes += visited;
        match outcome {
            Fit::Found(route) => Ok(route),
            Fit::Infeasible => Err("route_timing"),
            Fit::Limited if self.budget.exhausted(self.spent - 1) => Err("budget"),
            Fit::Limited => Err("placement_limit"),
        }
    }

    pub fn place(
        &mut self,
        p: &Problem,
        top: Topology<'_>,
        sets: &RouteEdits,
        ready: &[i64],
    ) -> TrialResult<RouteEdits> {
        sets.iter()
            .map(|(a, jobs)| Ok((*a, self.fit(p, top, *a, jobs, ready, None)?)))
            .collect()
    }

    fn commit(
        &mut self,
        state: &mut State<'_>,
        edits: &RouteEdits,
        missing: usize,
    ) -> TrialResult<()> {
        if self.exhausted() {
            return Err("budget");
        }
        let before = state.score();
        let gain = state.problem().weights.get(C::TicketUnassigned).hard * missing as i64;
        let routes: Vec<_> = edits.iter().map(|(a, r)| (*a, r.as_slice())).collect();
        let result = state.apply_if(Change { routes: &routes }, |score, physical| {
            physical && score > before && score.hard >= before.hard + gain && !self.exhausted()
        });
        self.spent += 1;
        self.full += 1;
        match result {
            Some(_) => Ok(()),
            None if self.budget.exhausted(self.spent - 1) => Err("budget"),
            None => Err("full_constraints"),
        }
    }
}

impl Enumerator<'_, '_> {
    fn load(&self, agent: u32, changes: &[Move]) -> Vec<i64> {
        let mut load = self.occupied[agent as usize].clone();
        for m in changes {
            let group = &self.groups[m.group as usize];
            for (d, value) in load.iter_mut().enumerate() {
                if m.from == Some(agent) {
                    *value -= group.assigned_load[d];
                }
                if m.to == agent {
                    *value += group.load[d];
                }
            }
        }
        load
    }

    fn spare(&self, agent: u32, changes: &[Move]) -> f64 {
        self.load(agent, changes)
            .iter()
            .zip(self.search.p.limit(agent))
            .map(|(&load, &limit)| (limit - load) as f64 / limit.max(1) as f64)
            .fold(1.0, f64::min)
    }

    fn stop(&mut self) -> bool {
        if self.search.budget.exhausted(self.search.ticks) {
            self.coverage.cutoff = Some("deadline");
        } else if self.coverage.checks >= MAX_CHECKS {
            self.coverage.cutoff = Some("enumeration_work");
        }
        self.coverage.cutoff.is_some()
    }

    fn check(&mut self, agent: u32, changes: &[Move]) -> bool {
        self.coverage.checks += 1;
        let fits = self.spare(agent, changes) >= 0.0;
        self.coverage.capacity += usize::from(!fits);
        fits
    }

    fn emit(&mut self, changes: &[Move], choices: &mut Vec<Choice>) {
        let agents: BTreeSet<_> = changes
            .iter()
            .flat_map(|m| [m.from, Some(m.to)])
            .flatten()
            .collect();
        if agents.len() > 3 {
            self.coverage.neighborhood += 1;
            return;
        }
        let spare = agents
            .iter()
            .map(|&a| self.spare(a, changes))
            .fold(1.0, f64::min);
        if spare < 0.0 {
            self.coverage.capacity += 1;
            return;
        }
        let m = changes[0];
        let mut canonical = changes.to_vec();
        canonical.sort_unstable_by_key(|m| m.group);
        if !self.seen.insert((m.group, canonical)) {
            self.coverage.duplicates += 1;
            return;
        }
        let p = self.search.p;
        let jobs = &self.search.topology.groups[m.group as usize];
        let vehicle = &p.agents[m.to as usize];
        let approach = jobs
            .iter()
            .map(|&t| {
                leg(
                    p,
                    vehicle.matrix,
                    vehicle.start_location,
                    p.tickets[t as usize].location,
                )
                .schedule
            })
            .max()
            .unwrap_or(0);
        let group = &self.groups[m.group as usize];
        let mode = match (m.from, changes.len()) {
            (Some(a), 1) if a == m.to => "home",
            (Some(a), _) if a == m.to => "home_exchange",
            (Some(_), _) => "relocate",
            (None, _) => "unassigned",
        };
        choices.push(Choice {
            id: 0,
            anchor: m.group,
            mode,
            missing: jobs.len() - group.assigned.len(),
            scarcity: self.search.owners[m.group as usize].len(),
            slack: group.slack,
            approach,
            spare,
            moves: changes.to_vec(),
        });
    }

    fn explore(&mut self, g: u32, cap: usize) -> Vec<Choice> {
        let mut choices = Vec::new();
        let from = self.groups[g as usize].owner;
        let mut destinations = self.search.owners[g as usize].clone();
        destinations.sort_by_key(|&a| (Some(a) != from, a));
        // Give the direct adjustments and the three-car neighborhood their own
        // turns. The descriptor producer never calls the timetable search.
        let direct_cap = (cap / 3).max(1);
        for &a in &destinations {
            if self.stop() {
                return choices;
            }
            if choices.len() == direct_cap {
                self.coverage.direct_caps += 1;
                break;
            }
            let first = Move {
                group: g,
                from,
                to: a,
            };
            if self.check(a, &[first]) {
                self.emit(&[first], &mut choices);
            }
        }
        for a in destinations {
            let first = Move {
                group: g,
                from,
                to: a,
            };
            for x in self.blockers[a as usize].clone() {
                for b in self.search.owners[x as usize].clone() {
                    if self.stop() || choices.len() == cap {
                        return choices;
                    }
                    if b == a {
                        continue;
                    }
                    let second = Move {
                        group: x,
                        from: Some(a),
                        to: b,
                    };
                    if !self.check(a, &[first, second]) {
                        continue;
                    }
                    // A third move may help time windows even when B fits by load.
                    if self.check(b, &[first, second]) {
                        self.emit(&[first, second], &mut choices);
                    }
                    for y in self.blockers[b as usize].clone() {
                        for c in self.search.owners[y as usize].clone() {
                            if self.stop() || choices.len() == cap {
                                return choices;
                            }
                            if c == b {
                                continue;
                            }
                            let third = Move {
                                group: y,
                                from: Some(b),
                                to: c,
                            };
                            let edits = [first, second, third];
                            if self.check(b, &edits) && self.check(c, &edits) {
                                self.emit(&edits, &mut choices);
                            }
                        }
                    }
                }
            }
        }
        choices
    }
}

impl Menu {
    pub fn build(
        state: &State<'_>,
        topology: Topology<'_>,
        stamp: (u64, u64),
        max: usize,
        budget: &Budget,
    ) -> Self {
        let p = state.problem();
        let search = Completion::for_scope(state, topology, budget, 0, false);
        let groups: Vec<_> = topology
            .groups
            .iter()
            .map(|jobs| {
                let assigned: Vec<_> = jobs
                    .iter()
                    .copied()
                    .filter(|&t| state.agent_of(t).is_some())
                    .collect();
                let owner = assigned.first().and_then(|&t| state.agent_of(t));
                let slack = jobs
                    .iter()
                    .map(|&t| {
                        let j = &p.tickets[t as usize];
                        j.latest_start.min(j.latest_end - j.duration)
                            - j.earliest_start.max(search.ready[t as usize])
                    })
                    .min()
                    .unwrap_or(0);
                Group {
                    split: assigned.iter().any(|&t| state.agent_of(t) != owner),
                    load: demand(state, jobs),
                    assigned_load: demand(state, &assigned),
                    assigned,
                    owner,
                    slack,
                }
            })
            .collect();
        let mut coverage = Coverage::default();
        let mut anchors = Vec::new();
        let mut blockers = vec![Vec::new(); p.agents.len()];
        for (g, (facts, jobs)) in groups.iter().zip(topology.groups).enumerate() {
            if jobs.len() < 2 {
                continue;
            }
            if facts.assigned.len() == jobs.len() {
                if !facts.split && !search.owners[g].is_empty() {
                    blockers[facts.owner.unwrap() as usize].push(g as u32);
                }
                continue;
            }
            let partial = !facts.assigned.is_empty();
            coverage.partial += usize::from(partial);
            coverage.whole += usize::from(!partial);
            if p.execution.active {
                coverage.execution += 1;
            } else if facts.split {
                coverage.split_owner += 1;
            } else if !search.supported[g] {
                coverage.unsupported += 1;
            } else if search.owners[g].is_empty()
                || facts.owner.is_some_and(|a| {
                    state
                        .route(a)
                        .iter()
                        .any(|&t| !search.supported[topology.group_of[t as usize] as usize])
                })
            {
                coverage.no_qualified_route += 1;
            } else {
                anchors.push(g as u32);
            }
        }
        anchors.sort_by_key(|&g| {
            (
                search.owners[g as usize].len(),
                groups[g as usize].owner.is_none(),
                g,
            )
        });
        let occupied = (0..p.agents.len() as u32)
            .map(|a| demand(state, state.route(a)))
            .collect();
        let mut e = Enumerator {
            search,
            groups,
            occupied,
            blockers,
            seen: HashSet::new(),
            coverage,
        };
        let max = max.clamp(1, MAX_MENU);
        let per_anchor = (max / anchors.len().max(1)).max(12).min(max);
        let mut lists = Vec::new();
        for g in anchors {
            if e.stop() {
                break;
            }
            let partial = e.groups[g as usize].owner.is_some();
            e.coverage.partial_entered += usize::from(partial);
            e.coverage.whole_entered += usize::from(!partial);
            let list = e.explore(g, per_anchor);
            e.coverage.anchor_caps += usize::from(list.len() == per_anchor);
            if !list.is_empty() {
                lists.push(list.into_iter());
            }
        }
        e.coverage.distinct_anchors = lists.len();
        let mut choices = Vec::new();
        while choices.len() < max && lists.iter().any(|l| !l.as_slice().is_empty()) {
            for list in &mut lists {
                if let Some(mut choice) = list.next() {
                    choice.id = choices.len();
                    choices.push(choice);
                    if choices.len() == max {
                        break;
                    }
                }
            }
        }
        if e.coverage.cutoff.is_none() {
            e.coverage.cutoff = if lists.iter().any(|l| !l.as_slice().is_empty()) {
                Some("menu_limit")
            } else if e.coverage.anchor_caps > 0 || e.coverage.direct_caps > 0 {
                Some("anchor_limit")
            } else {
                None
            };
        }
        Self {
            revision: stamp.0,
            serial: stamp.1,
            choices,
            coverage: e.coverage,
            ready: e.search.ready,
            score: packed(state.score()),
            unassigned: p.tickets.len() - state.solution().assigned_count(),
        }
    }

    pub fn describe(&self) -> Value {
        json!({"revision": self.revision, "serial": self.serial, "score": self.score, "unassigned": self.unassigned,
            "candidates": self.choices, "coverage": self.coverage})
    }

    pub fn context(&self, state: &State<'_>, top: Topology<'_>) -> Value {
        let p = state.problem();
        let groups: BTreeSet<_> = self
            .choices
            .iter()
            .flat_map(|c| c.moves.iter().map(|m| m.group))
            .collect();
        let agents: BTreeSet<_> = self
            .choices
            .iter()
            .flat_map(|c| c.moves.iter().flat_map(|m| [m.from, Some(m.to)]).flatten())
            .collect();
        let mut tickets: BTreeSet<_> = groups
            .iter()
            .flat_map(|&g| top.groups[g as usize].iter().copied())
            .chain(agents.iter().flat_map(|&a| state.route(a).iter().copied()))
            .collect();
        let boundary: Vec<_> = tickets
            .iter()
            .flat_map(|&t| top.pred[t as usize].iter().chain(&top.succ[t as usize]))
            .copied()
            .collect();
        tickets.extend(boundary);
        let stops: Vec<_> = tickets.iter().map(|&t| {
            let j = &p.tickets[t as usize];
            let owner = state.agent_of(t);
            let route = owner.map(|a| state.route(a)).unwrap_or(&[]);
            let position = route.iter().position(|&item| item == t);
            let previous = position.and_then(|i| i.checked_sub(1)).map(|i| route[i]);
            let next = position.and_then(|i| route.get(i + 1));
            json!({"id": t, "owner": owner, "scheduled": state.scheduled(t), "earliest": j.earliest_start,
                "latest": j.latest_start.min(j.latest_end - j.duration), "ready": j.earliest_start.max(self.ready[t as usize]),
                "duration": j.duration, "delivery": j.kind == TicketKind::Delivery, "locked": j.pinned,
                "group": top.group_of[t as usize], "qualified": top.eligible[t as usize].len(),
                "pred": top.pred[t as usize], "succ": top.succ[t as usize], "previous": previous, "next": next,
                "demand": p.demand(t)})
        }).collect();
        let routes: Vec<_> = agents.iter().map(|&a| {
            let agent = &p.agents[a as usize];
            let stops = state.route(a);
            json!({"id": a, "stops": stops, "start": agent.start_time, "end": agent.end_time,
                "margin": agent.end_time.map(|end| end - state.summary(a).end_time), "depot": agent.start_location,
                "load": demand(state, stops), "limits": p.limit(a)})
        }).collect();
        let groups: Vec<_> = groups
            .iter()
            .map(|&g| (g, &top.groups[g as usize]))
            .collect();
        json!({"tickets": stops, "routes": routes, "groups": groups, "jobs": p.tickets.len(), "agents": p.agents.len()})
    }

    /// Count each bounded route search and full-state trial against the same
    /// limit. The caller charges all returns, including later menus.
    pub fn execute(
        &mut self,
        state: &mut State<'_>,
        top: Topology<'_>,
        order: &[usize],
        budget: &Budget,
        reorder_preparation: bool,
    ) -> Result<(Value, bool, u64), String> {
        if order.iter().any(|&i| i >= self.choices.len())
            || order.iter().collect::<HashSet<_>>().len() != order.len()
        {
            return Err("invalid tail candidate ordering".into());
        }
        let mut trials = Vec::new();
        let mut work = Work {
            budget,
            spent: 0,
            fits: 0,
            full: 0,
            nodes: 0,
        };
        let mut committed = false;
        let open_bounds = vec![i64::MIN; self.ready.len()];
        for &id in order {
            if work.exhausted() {
                break;
            }
            let clock = Instant::now();
            let first_work = work.spent;
            let first_nodes = work.nodes;
            let before = state.score();
            let choice = &self.choices[id];
            let agents: BTreeSet<_> = choice
                .moves
                .iter()
                .flat_map(|m| [m.from, Some(m.to)])
                .flatten()
                .collect();
            // If edits can delay a different group, no current time from an
            // external route is assumed fixed. The full transaction propagates
            // through those routes, even though they are not in the patch.
            let crosses = agents
                .iter()
                .flat_map(|&a| state.route(a).iter().copied())
                .chain(
                    choice
                        .moves
                        .iter()
                        .flat_map(|m| top.groups[m.group as usize].iter().copied()),
                )
                .any(|t| {
                    top.succ[t as usize]
                        .iter()
                        .any(|&n| top.group_of[n as usize] != top.group_of[t as usize])
                });
            let ready = if crosses { &open_bounds } else { &self.ready };
            // Destination routes first so a failed destination does not pay for
            // reordering an evacuated source. Relative order is deterministic.
            let ids = std::iter::once(choice.moves[0].to)
                .chain(agents.into_iter().filter(|&a| a != choice.moves[0].to));
            let sets: RouteEdits = ids
                .map(|agent| {
                    let mut jobs: Vec<_> = state
                        .route(agent)
                        .iter()
                        .copied()
                        .filter(|&t| {
                            !choice.moves.iter().any(|m| {
                                m.from == Some(agent) && m.group == top.group_of[t as usize]
                            })
                        })
                        .collect();
                    jobs.extend(
                        choice
                            .moves
                            .iter()
                            .filter(|m| m.to == agent)
                            .flat_map(|m| top.groups[m.group as usize].iter().copied()),
                    );
                    jobs.sort_unstable();
                    (agent, jobs)
                })
                .collect();
            let fixed = work
                .place(state.problem(), top, &sets, ready)
                .and_then(|edits| work.commit(state, &edits, choice.missing));
            let mut status = fixed.err().unwrap_or("committed");
            let mut retiming = None;
            if reorder_preparation
                && let Err(failure) = fixed
                && failure != "budget"
            {
                let started = Instant::now();
                let at = work.spent;
                let proposal = if crosses {
                    Err("prep_structure")
                } else {
                    preparation::propose(state, top, &sets, &self.ready, &mut work)
                };
                retiming = Some(match proposal {
                    Ok(alternative) => {
                        status = work
                            .commit(state, &alternative.routes, choice.missing)
                            .err()
                            .unwrap_or("committed");
                        json!({"fixed_status": failure, "status": status, "work": work.spent - at,
                            "ns": started.elapsed().as_nanos() as u64,
                            "agents": alternative.agents,
                            "advanced": alternative.critical.iter().map(|&(t, before, required)| json!({
                                "ticket": t, "before": before, "required": required,
                                "after": state.scheduled(t).map(|(_, end)| end)
                            })).collect::<Vec<_>>()})
                    }
                    Err(reason) => {
                        if reason == "budget" || work.exhausted() {
                            status = "budget";
                        }
                        json!({"fixed_status": failure, "status": reason, "work": work.spent - at,
                            "ns": started.elapsed().as_nanos() as u64})
                    }
                });
            }
            committed = status == "committed";
            let mut record = json!({"candidate": id, "status": status, "before": packed(before), "after": packed(state.score()),
                "work": work.spent - first_work, "nodes": work.nodes - first_nodes, "ns": clock.elapsed().as_nanos() as u64});
            if let Some(retiming) = retiming {
                record["preparation"] = retiming;
            }
            trials.push(record);
            if committed || status == "budget" {
                break;
            }
        }
        self.coverage.paid_trials += trials.len();
        Ok((
            json!({"trials":trials, "work": work.spent, "route_trials": work.fits, "full_trials": work.full,
            "stop": budget.stop_reason(work.spent)}),
            committed,
            work.full,
        ))
    }
}
