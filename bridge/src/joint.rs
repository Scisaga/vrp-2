//! Shared, bounded proposals for multi-route construction and repair.
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vrp_core::eval::{Scratch, evaluate_route_with_releases, leg};
use vrp_core::problem::flag;
use vrp_core::{Change, ConstraintId as C, Problem, Score, State};

use crate::session::{Budget, packed};

const MAX_TASKS: usize = 14;
const MAX_ATTEMPTS: usize = 16;
const MENU_WIDTH: usize = 6;
const RELOCATE_GROUP: usize = 5;

type RouteVersions = Vec<(u32, u64)>;
type FailureSnapshot = (u32, usize, u64, RouteVersions);
type PlacementFailure = (u64, RouteVersions);

#[derive(Clone, Debug, Serialize)]
struct Proposal {
    id: u64,
    revision: u64,
    kind: &'static str,
    anchor: u32,
    tasks: Vec<u32>,
    groups: Vec<u32>,
    resources: Vec<(u32, u32)>,
    variant: usize,
    displaced: Vec<u32>,
    options: usize,
    missing: usize,
    upper: i64,
    // A proposal describes a bounded placement search. A completed trial is
    // reported separately by execute().
    validated: bool,
}

#[derive(Clone, Default, Deserialize, Serialize)]
struct Stats {
    menus: u64,
    candidates: u64,
    trial_calls: u64,
    trial_ns: u64,
    placement_ns: u64,
    menu_ns: u64,
    committed: u64,
    repaired: u64,
    rejected: u64,
    retried: u64,
}

#[derive(Deserialize, Serialize)]
pub struct JointSnapshot {
    seed: u64,
    failed: Vec<FailureSnapshot>,
    stats: Stats,
}

pub struct Joint {
    seed: u64,
    pred: Vec<Vec<u32>>,
    succ: Vec<Vec<u32>>,
    groups: Vec<Vec<u32>>,
    group_of: Vec<u32>,
    eligible: Vec<Vec<u32>>,
    due: Vec<i64>,
    rank: Vec<usize>,
    anchors: Vec<u32>,
    // A failed variant yields to other anchors. Relevant route/ownership
    // changes can reopen it before the bounded cooldown expires.
    failed: BTreeMap<(u32, usize), PlacementFailure>,
    menu: Vec<Proposal>,
    serial: u64,
    stats: Stats,
}

fn root(parent: &[u32], mut a: u32) -> u32 {
    while parent[a as usize] != a {
        a = parent[a as usize];
    }
    a
}

fn upper(p: &Problem, t: u32) -> i64 {
    let job = &p.tickets[t as usize];
    job.latest_start
        .min(job.latest_end.saturating_sub(job.duration))
}

fn movable(p: &Problem, t: u32) -> bool {
    !p.tickets[t as usize].pinned && p.execution.tickets[t as usize].only_agent.is_none()
}

fn time_left(a: &vrp_core::problem::Agent, end: i64) -> i64 {
    a.end_time.unwrap_or(end + 86_400).saturating_sub(end)
}

impl Joint {
    pub fn tail_topology(&self) -> crate::tail::Topology<'_> {
        crate::tail::Topology {
            groups: &self.groups,
            group_of: &self.group_of,
            eligible: &self.eligible,
            pred: &self.pred,
            succ: &self.succ,
        }
    }

    pub fn new(p: &Problem, seed: u64) -> Self {
        let n = p.tickets.len();
        let mut pred = vec![Vec::new(); n];
        let mut succ = pred.clone();
        if !p.weights.get(C::RefTicketAfterDepTicket).is_zero() {
            for &(first, second) in &p.precedences {
                pred[second as usize].push(first);
                succ[first as usize].push(second);
            }
        }
        let mut parent: Vec<_> = (0..n as u32).collect();
        if p.weights.get(C::RelationTicketsSameAgent).hard > 0 {
            for &(first, second) in &p.related_pairs {
                let a = root(&parent, first);
                let b = root(&parent, second);
                parent[b as usize] = a;
            }
        }
        let group_of: Vec<_> = (0..n as u32).map(|t| root(&parent, t)).collect();
        let mut groups = vec![Vec::new(); n];
        for (t, &group) in group_of.iter().enumerate() {
            groups[group as usize].push(t as u32);
        }
        let mut pending: Vec<_> = pred.iter().map(Vec::len).collect();
        let mut topo: Vec<_> = (0..n as u32)
            .filter(|&t| pending[t as usize] == 0)
            .collect();
        let mut cursor = 0;
        while cursor < topo.len() {
            for &next in &succ[topo[cursor] as usize] {
                pending[next as usize] -= 1;
                if pending[next as usize] == 0 {
                    topo.push(next);
                }
            }
            cursor += 1;
        }
        let mut due: Vec<_> = (0..n as u32).map(|t| upper(p, t)).collect();
        for &t in topo.iter().rev() {
            for &next in &succ[t as usize] {
                due[t as usize] = due[t as usize]
                    .min(due[next as usize].saturating_sub(p.tickets[t as usize].duration));
            }
        }
        let mut rank = vec![0; n];
        for (i, &t) in topo.iter().enumerate() {
            rank[t as usize] = i;
        }
        let flags = [
            (C::AgentSkills, flag::SKILLS),
            (C::AgentQualification, flag::QUALIFICATION),
            (C::SameDepo, flag::DEPOT),
        ]
        .into_iter()
        .filter(|&(constraint, _)| p.weights.get(constraint).hard > 0)
        .fold(0, |mask, (_, flag)| mask | flag);
        let eligible: Vec<Vec<u32>> = p
            .candidates
            .iter()
            .enumerate()
            .map(|(t, candidates)| {
                candidates
                    .iter()
                    .copied()
                    .filter(|&a| p.static_flags[t * p.agents.len() + a as usize] & flags == 0)
                    .collect()
            })
            .collect();
        let tie = |t: u32| {
            let k = (t as u64 ^ seed).wrapping_mul(0x9e3779b97f4a7c15);
            k ^ (k >> 32)
        };
        let mut anchors: Vec<_> = (0..n as u32).collect();
        anchors.sort_by_key(|&t| {
            (
                due[t as usize],
                Reverse(groups[group_of[t as usize] as usize].len()),
                eligible[t as usize].len(),
                tie(t),
            )
        });
        Self {
            seed,
            pred,
            succ,
            groups,
            group_of,
            eligible,
            due,
            rank,
            anchors,
            failed: BTreeMap::new(),
            menu: Vec::new(),
            serial: 0,
            stats: Stats::default(),
        }
    }

    pub fn reset_menu(&mut self) {
        self.menu.clear();
        self.failed.clear();
    }

    pub fn snapshot(&self, revision: u64) -> JointSnapshot {
        JointSnapshot {
            seed: self.seed,
            failed: self
                .failed
                .iter()
                .map(|(&(t, choice), (at, watch))| (t, choice, revision - at, watch.clone()))
                .collect(),
            stats: self.stats.clone(),
        }
    }

    pub fn restore(p: &Problem, snapshot: JointSnapshot, revision: u64, serial: u64) -> Self {
        let mut result = Self::new(p, snapshot.seed);
        result.serial = serial;
        result.failed = snapshot
            .failed
            .into_iter()
            .map(|(t, choice, age, watch)| ((t, choice), (revision.saturating_sub(age), watch)))
            .collect();
        result.stats = snapshot.stats;
        result
    }

    pub fn serial(&self) -> u64 {
        self.serial
    }

    pub fn set_serial(&mut self, serial: u64) {
        self.serial = serial;
    }

    fn tasks(&self, state: &State, anchor: u32, complete: bool) -> Option<Vec<u32>> {
        let mut tasks = if complete {
            self.groups[self.group_of[anchor as usize] as usize]
                .iter()
                .copied()
                .filter(|&t| state.agent_of(t).is_none())
                .collect()
        } else {
            vec![anchor]
        };
        let mut cursor = 0;
        while cursor < tasks.len() {
            for &before in &self.pred[tasks[cursor] as usize] {
                if state.agent_of(before).is_none() && !tasks.contains(&before) {
                    if !complete || tasks.len() >= MAX_TASKS {
                        return None;
                    }
                    tasks.push(before);
                }
            }
            cursor += 1;
        }
        (tasks.len() <= MAX_TASKS).then_some(tasks)
    }

    fn owners(&self, state: &State, tasks: &[u32], displaced: &[u32], group: u32) -> Vec<u32> {
        let p = state.problem();
        let members = &self.groups[group as usize];
        let mut assigned = members
            .iter()
            .filter(|&&t| !displaced.contains(&t))
            .filter_map(|&t| state.agent_of(t));
        let owner = assigned.next();
        if assigned.any(|other| Some(other) != owner) {
            return Vec::new();
        }
        let jobs: Vec<_> = tasks
            .iter()
            .filter(|&&t| self.group_of[t as usize] == group)
            .copied()
            .collect();
        let Some(&first) = jobs
            .iter()
            .min_by_key(|&&t| (self.due[t as usize], self.rank[t as usize]))
        else {
            return Vec::new();
        };
        let mut agents: Vec<_> = self.eligible[first as usize]
            .iter()
            .copied()
            .filter(|&a| {
                owner.is_none_or(|wanted| wanted == a)
                    && jobs
                        .iter()
                        .all(|&t| self.eligible[t as usize].binary_search(&a).is_ok())
            })
            .collect();
        let job = &p.tickets[first as usize];
        agents.sort_by_key(|&a| {
            let agent = &p.agents[a as usize];
            let route = state.route(a);
            let direct = leg(p, agent.matrix, agent.start_location, job.location);
            let length = route.len() as i64;
            let estimated_end = state.summary(a).end_time;
            let release = job.earliest_start.max(agent.start_time + direct.schedule);
            let peak = p.agent_limit[a as usize * p.dims..][..p.dims]
                .iter()
                .copied()
                .max()
                .unwrap_or(0);
            let overdue = (release - upper(p, first)).max(0);
            let start = route
                .first()
                .and_then(|&next| state.scheduled(next))
                .map_or(release, |(s, _)| s);
            (
                direct.unreachable,
                overdue,
                (release - start).unsigned_abs() as i64 / 6
                    + direct.schedule / 3
                    + 240 * length
                    + (1800 - time_left(agent, estimated_end)).max(0),
                Reverse(peak),
                a,
            )
        });
        agents
    }

    fn build(&self, state: &State, anchor: u32, variant: usize, revision: u64) -> Option<Proposal> {
        let complete = variant != 2;
        let mut tasks = self.tasks(state, anchor, complete)?;
        let group = self.group_of[anchor as usize];
        let mut displaced = Vec::new();
        let kind = if variant == RELOCATE_GROUP {
            displaced = self.groups[group as usize]
                .iter()
                .copied()
                .filter(|&t| state.agent_of(t).is_some())
                .collect();
            if displaced.is_empty() || !displaced.iter().all(|&t| movable(state.problem(), t)) {
                return None;
            }
            tasks.extend(&displaced);
            "repair"
        } else if variant >= 3 {
            let p = state.problem();
            let agents = self.owners(state, &tasks, &[], group);
            // Move at most one existing same-agent group. The tentative
            // source is always included in the final multi-route change.
            let mut blockers: Vec<_> = agents
                .iter()
                .take(7)
                .flat_map(|&a| state.route(a))
                .map(|&t| self.group_of[t as usize])
                .collect();
            blockers.sort_unstable();
            blockers.dedup();
            blockers
                .retain(|&g| g != group && self.groups[g as usize].iter().all(|&t| movable(p, t)));
            blockers
                .sort_by_key(|&g| (self.due[g as usize].abs_diff(self.due[anchor as usize]), g));
            let &victim = blockers.get(variant - 3)?;
            displaced = self.groups[victim as usize]
                .iter()
                .copied()
                .filter(|&t| state.agent_of(t).is_some())
                .collect();
            tasks.extend(&displaced);
            "repair"
        } else if tasks.len() > 1 {
            "joint"
        } else {
            "ready"
        };
        if tasks.len() > MAX_TASKS {
            return None;
        }
        tasks.sort_unstable();
        tasks.dedup();
        let mut groups: Vec<_> = tasks.iter().map(|&t| self.group_of[t as usize]).collect();
        groups.sort_unstable();
        groups.dedup();
        let mut resources = Vec::with_capacity(groups.len());
        let mut options = 0;
        let mut alternative = false;
        for &g in &groups {
            let choices = self.owners(state, &tasks, &displaced, g);
            let can_choose = choices.len() > 1;
            options += choices.len();
            let old = self.groups[g as usize]
                .iter()
                .find_map(|&t| displaced.contains(&t).then(|| state.agent_of(t)).flatten());
            let chosen = if let Some(old) = old {
                choices
                    .iter()
                    .find(|&&a| a != old)
                    .copied()
                    .or_else(|| choices.first().copied())?
            } else if variant == 1 && can_choose && (g == group || !alternative) {
                alternative = true;
                choices[1]
            } else {
                *choices.first()?
            };
            resources.push((g, chosen));
        }
        let missing = tasks
            .iter()
            .flat_map(|&t| &self.pred[t as usize])
            .filter(|&&t| state.agent_of(t).is_none())
            .count();
        Some(Proposal {
            id: 0,
            revision,
            kind,
            anchor,
            tasks,
            groups,
            resources,
            variant,
            displaced,
            options,
            missing,
            upper: self.due[anchor as usize],
            validated: false,
        })
    }

    fn watch(&self, state: &State, candidate: &Proposal) -> Vec<(u32, u64)> {
        let mut agents = BTreeSet::new();
        for &t in &candidate.tasks {
            agents.extend(&self.eligible[t as usize]);
            for &other in self.pred[t as usize].iter().chain(&self.succ[t as usize]) {
                agents.extend(state.agent_of(other));
            }
        }
        agents
            .into_iter()
            .map(|a| {
                let mut route = 0xcbf29ce484222325_u64;
                for &t in state.route(a) {
                    let (start, end) = state.scheduled(t).unwrap();
                    for n in [t as u64, start as u64, end as u64] {
                        route = (route ^ n).wrapping_mul(0x100000001b3);
                    }
                }
                (a, route)
            })
            .collect()
    }

    pub fn menu(
        &mut self,
        state: &State,
        revision: u64,
        ticks: u64,
        budget: &Budget,
        repair: bool,
    ) -> Value {
        let started = Instant::now();
        self.menu.clear();
        let mut inspected = 0;
        let mut complete = true;
        let mut cutoff = None;
        let variants: &[usize] = if repair {
            &[RELOCATE_GROUP, 3, 4, 0, 1, 2]
        } else {
            &[0, 1, 2]
        };
        let mut limit = 0;
        'anchors: for &anchor in &self.anchors {
            if let Some(reason) = budget.stop_reason(ticks) {
                complete = false;
                cutoff = Some(reason);
                break;
            }
            if state.agent_of(anchor).is_some() {
                continue;
            }
            inspected += 1;
            if inspected > 96 {
                complete = false;
                cutoff = Some("bounded_anchors");
                break;
            }
            let before = self.menu.len();
            for &variant in variants {
                let Some(mut candidate) = self.build(state, anchor, variant, revision) else {
                    continue;
                };
                let key = (anchor, variant);
                if let Some((at, watch)) = self.failed.get(&key) {
                    if *at == revision
                        || (revision - at < 7 && *watch == self.watch(state, &candidate))
                    {
                        continue;
                    }
                    self.stats.retried += 1;
                }
                if self.menu.iter().any(|other| {
                    other.tasks == candidate.tasks
                        && other.resources == candidate.resources
                        && other.kind == candidate.kind
                        && (variant != 1 || other.variant == 1)
                }) {
                    continue;
                }
                self.serial += 1;
                candidate.id = self.serial;
                self.menu.push(candidate);
                if self.menu.len() == MENU_WIDTH {
                    complete = false;
                    cutoff = Some("bounded_width");
                    break 'anchors;
                }
            }
            if self.menu.len() > before {
                limit += 1;
                if limit == 3 {
                    complete = false;
                    cutoff = Some("bounded_anchors");
                    break;
                }
            }
        }
        let mut observed = BTreeSet::<u32>::new();
        let mut resource_ids = BTreeSet::new();
        for proposal in &self.menu {
            observed.extend(&proposal.tasks);
            for &(_, a) in &proposal.resources {
                resource_ids.insert(a);
            }
            for &t in &proposal.tasks {
                observed.extend(&self.pred[t as usize]);
                observed.extend(&self.succ[t as usize]);
                observed.extend(&self.groups[self.group_of[t as usize] as usize]);
            }
        }
        let route_neighbors: Vec<_> = observed
            .iter()
            .filter_map(|&t| {
                let route = state.route(state.agent_of(t)?);
                let at = route.iter().position(|&other| other == t)?;
                Some((
                    at.checked_sub(1).map(|i| route[i]),
                    route.get(at + 1).copied(),
                ))
            })
            .collect();
        for (before, after) in route_neighbors {
            observed.extend(before);
            observed.extend(after);
        }
        let p = state.problem();
        let agents: Vec<_> = resource_ids
            .into_iter()
            .map(|a| {
                let route = state.route(a);
                let summary = state.summary(a);
                let mut scratch = Scratch::new(p.dims);
                state.observe_route(a, &mut scratch, |_, _, _, _| {});
                json!([
                    a,
                    route,
                    summary.end_time,
                    time_left(&p.agents[a as usize], summary.end_time),
                    scratch.peak(),
                    p.execution.routes[a as usize].locked_prefix.len()
                ])
            })
            .collect();
        let tickets: Vec<_> = observed
            .into_iter()
            .map(|t| {
                let agent = state.agent_of(t);
                let (start, end) = state.scheduled(t).unwrap_or((0, 0));
                let route = agent.map(|a| state.route(a)).unwrap_or(&[]);
                let at = route.iter().position(|&other| other == t);
                let before = at.and_then(|i| i.checked_sub(1)).map(|i| route[i]);
                let after = at.and_then(|i| route.get(i + 1));
                let missing = self.pred[t as usize]
                    .iter()
                    .filter(|&&a| state.agent_of(a).is_none())
                    .count();
                let until = self.pred[t as usize]
                    .iter()
                    .filter_map(|&a| state.scheduled(a).map(|(_, e)| e))
                    .chain(
                        p.execution.past[t as usize]
                            .iter()
                            .filter(|fact| fact.after_finish)
                            .map(|fact| fact.finished_at),
                    )
                    .max()
                    .unwrap_or(0);
                let resolved_owner = self.groups[self.group_of[t as usize] as usize]
                    .iter()
                    .find_map(|&other| state.agent_of(other));
                let failures = (0..=RELOCATE_GROUP)
                    .filter(|&variant| self.failed.contains_key(&(t, variant)))
                    .count();
                json!([
                    t,
                    agent,
                    start,
                    end,
                    before,
                    after,
                    missing,
                    until,
                    self.due[t as usize],
                    resolved_owner,
                    self.group_of[t as usize],
                    failures
                ])
            })
            .collect();
        self.stats.menus += 1;
        self.stats.candidates += self.menu.len() as u64;
        self.stats.menu_ns += started.elapsed().as_nanos() as u64;
        json!({"revision": revision, "complete": complete, "cutoff": cutoff,
            "tickets": tickets, "resources": agents, "candidates": self.menu, "ticks": ticks,
            "failures": self.failed.len(),
            "score": packed(state.score()), "unassigned": p.tickets.len() - self.assigned(state)})
    }

    fn assigned(&self, state: &State) -> usize {
        (0..state.problem().agents.len() as u32)
            .map(|a| state.route(a).len())
            .sum()
    }

    pub fn execute(
        &mut self,
        state: &mut State,
        revision: u64,
        expected: u64,
        id: u64,
        ticks: &mut u64,
        budget: &Budget,
    ) -> Value {
        let Some(candidate) = self
            .menu
            .iter()
            .find(|c| c.id == id && c.revision == expected && expected == revision)
            .cloned()
        else {
            return json!({"status": "stale", "ticks": ticks, "revision": revision, "id": id});
        };
        let before = state.score();
        let p = state.problem();
        let gain = (candidate.tasks.len() - candidate.displaced.len()) as i64
            * p.weights.get(C::TicketUnassigned).hard;
        let mut status = "rejected";
        let mut reason = "bounded_placement";
        let mut proposed = None;
        let mut routes_changed = Vec::new();
        let initial_ticks = *ticks;
        let mut seen = BTreeSet::new();
        for attempt in 0..MAX_ATTEMPTS {
            if let Some(stop) = budget.stop_reason(*ticks) {
                status = "cutoff";
                reason = stop;
                break;
            }
            let placement = Instant::now();
            let edits = self.place(state, &candidate, attempt);
            self.stats.placement_ns += placement.elapsed().as_nanos() as u64;
            let Some(edits) = edits else { continue };
            if !seen.insert(edits.clone()) {
                continue;
            }
            let routes: Vec<_> = edits
                .iter()
                .map(|(&a, route)| (a, route.as_slice()))
                .collect();
            let trial = Instant::now();
            let accepted = state.apply_if(Change { routes: &routes }, |score, physical| {
                proposed = Some(proposed.map_or(score, |old: Score| old.max(score)));
                physical
                    && score > before
                    && score.hard >= before.hard + gain
                    && !budget.exhausted(*ticks)
            });
            *ticks += 1;
            self.stats.trial_calls += 1;
            self.stats.trial_ns += trial.elapsed().as_nanos() as u64;
            if accepted.is_some() {
                self.stats.committed += 1;
                self.stats.repaired += u64::from(candidate.kind == "repair");
                status = "committed";
                reason = "";
                routes_changed.extend(edits.into_keys());
                break;
            }
        }
        if status == "rejected" {
            if let Some(stop) = budget.stop_reason(*ticks) {
                status = "cutoff";
                reason = stop;
            } else {
                self.stats.rejected += 1;
                self.failed.insert(
                    (candidate.anchor, candidate.variant),
                    (revision, self.watch(state, &candidate)),
                );
            }
        }
        json!({"status": status, "reason": reason, "id": id, "kind": candidate.kind, "revision": revision,
            "tasks": candidate.tasks, "displaced": candidate.displaced, "resources": candidate.resources,
            "changed": routes_changed, "before": packed(before), "after": packed(state.score()),
            "proposed": proposed.map(packed), "evaluated": *ticks - initial_ticks, "ticks": ticks,
            "validated": status == "committed", "trial_complete": proposed.is_some(),
            "unassigned": p.tickets.len() - self.assigned(state)})
    }

    fn place(
        &self,
        state: &State,
        candidate: &Proposal,
        attempt: usize,
    ) -> Option<BTreeMap<u32, Vec<u32>>> {
        let p = state.problem();
        let mut allocations = BTreeMap::new();
        let mut edits = BTreeMap::new();
        let anchor_group = self.group_of[candidate.anchor as usize];
        for &(group, preferred) in &candidate.resources {
            let choices = self.owners(state, &candidate.tasks, &candidate.displaced, group);
            let shift = if attempt >= 4 && group == anchor_group {
                (attempt / 4).min(choices.len().saturating_sub(1))
            } else {
                0
            };
            let position = choices.iter().position(|&a| a == preferred)?;
            let a = choices[(position + shift) % choices.len()];
            allocations.insert(group, a);
            edits.entry(a).or_insert_with(|| state.route(a).to_vec());
        }
        for &t in &candidate.displaced {
            let source = state.agent_of(t)?;
            edits
                .entry(source)
                .or_insert_with(|| state.route(source).to_vec())
                .retain(|&old| old != t);
        }
        let mut ends = BTreeMap::new();
        let mut releases = vec![i64::MIN; p.tickets.len()];
        let mut scratch = Scratch::new(p.dims);
        let mut tasks = candidate.tasks.clone();
        // Select among ready tasks by due time, leaving unrelated existing
        // stops in place. Actual propagation is exclusively the engine's.
        while !tasks.is_empty() {
            let index = tasks
                .iter()
                .enumerate()
                .filter(|(_, t)| {
                    self.pred[**t as usize]
                        .iter()
                        .all(|other| !tasks.contains(other))
                })
                .min_by_key(|(_, t)| {
                    let t = **t;
                    let job = &p.tickets[t as usize];
                    let key = if attempt % 4 == 3 {
                        job.earliest_start
                    } else {
                        self.due[t as usize]
                    };
                    (key, self.rank[t as usize])
                })?
                .0;
            let t = tasks.remove(index);
            let a = allocations[&self.group_of[t as usize]];
            let route = edits.get_mut(&a)?;
            let agent = &p.agents[a as usize];
            let job = &p.tickets[t as usize];
            let end_of = |t: u32| {
                ends.get(&t)
                    .copied()
                    .or_else(|| state.scheduled(t).map(|(_, e)| e))
            };
            let lower = self.pred[t as usize]
                .iter()
                .filter_map(|&other| end_of(other))
                .max()
                .unwrap_or(i64::MIN)
                .max(job.earliest_start);
            let first = p.execution.routes[a as usize].locked_prefix.len().max(
                route
                    .iter()
                    .rposition(|other| self.pred[t as usize].contains(other))
                    .map_or(0, |i| i + 1),
            );
            let last = route
                .iter()
                .position(|other| self.succ[t as usize].contains(other))
                .unwrap_or(route.len());
            let mut positions = Vec::new();
            for at in first..=last {
                let before = at.checked_sub(1).map(|i| route[i]);
                let next = route.get(at).copied();
                let from = before.map_or(agent.start_location, |v| p.tickets[v as usize].location);
                let to = next.map_or(agent.end_location, |v| p.tickets[v as usize].location);
                let arrive = leg(p, agent.matrix, from, job.location);
                let leave = leg(p, agent.matrix, job.location, to);
                let old = leg(p, agent.matrix, from, to);
                if arrive.unreachable || leave.unreachable {
                    continue;
                }
                let start = lower
                    .max(before.and_then(end_of).unwrap_or(agent.start_time) + arrive.schedule);
                let next_limit =
                    next.map_or(agent.end_time.unwrap_or(i64::MAX / 4), |n| upper(p, n));
                let delay = (start + job.duration + leave.schedule - next_limit).max(0);
                let late = (start - upper(p, t)).max(0);
                let extra = arrive.duration + leave.duration - old.duration;
                let order = match (attempt + candidate.variant) % 4 {
                    0 => (late + delay, start + extra / 2, extra),
                    1 => (late + delay, extra, start),
                    2 => (late + delay, (start - job.earliest_start).abs(), extra),
                    _ => (
                        late + delay,
                        next.map_or(0, |n| {
                            self.due[t as usize]
                                .saturating_sub(self.due[n as usize])
                                .max(0)
                        }),
                        start + extra,
                    ),
                };
                positions.push((order, at));
            }
            positions.sort_unstable();
            let choice = usize::from(attempt % 4 == 2 && positions.len() > 1 && tasks.len() < 3);
            let at = positions.get(choice)?.1;
            route.insert(at, t);
            for &ticket in route.iter() {
                releases[ticket as usize] = self.pred[ticket as usize]
                    .iter()
                    .filter(|other| !route.contains(other))
                    .filter_map(|&other| end_of(other))
                    .max()
                    .unwrap_or(i64::MIN);
            }
            evaluate_route_with_releases(p, a, route, &mut scratch, &releases, |v, _, _, end| {
                ends.insert(v, end);
            });
        }
        Some(edits)
    }

    pub fn stats(&self, state: &State) -> Value {
        let p = state.propagation_profile();
        let s = &self.stats;
        json!({"menus": s.menus, "candidates": s.candidates, "trial_calls": s.trial_calls, "trial_ns": s.trial_ns,
            "placement_ns": s.placement_ns, "menu_ns": s.menu_ns, "committed": s.committed,
            "repaired": s.repaired, "rejected": s.rejected, "retried": s.retried,
            "propagation_ns": p.nanos, "propagation_calls": p.calls})
    }
}
