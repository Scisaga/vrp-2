use std::time::{Duration, Instant};

use crate::joint::{Joint, JointSnapshot};
use crate::tail::decision::Menu as TailMenu;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vrp_core::eval::{Scratch, route_score};
use vrp_core::{Change, ConstraintId as C, Problem, Score, Solution, State, oracle};

pub fn packed(s: Score) -> [i64; 3] {
    [s.hard, s.medium, s.soft]
}

pub fn unpacked([hard, medium, soft]: [i64; 3]) -> Score {
    Score { hard, medium, soft }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Action {
    Insert { task: u32, agent: u32, at: usize },
    Remove { tasks: Vec<u32> },
    Relocate { task: u32, agent: u32, at: usize },
    Transaction { routes: Vec<(u32, Vec<u32>)> },
}

#[derive(Deserialize, Serialize)]
pub struct Snapshot {
    version: String,
    current: Vec<Vec<u32>>,
    best: Vec<Vec<u32>>,
    deliverable: Option<Vec<Vec<u32>>>,
    ticks: u64,
    #[serde(default)]
    joint: Option<JointSnapshot>,
}

pub struct Budget {
    limit: u64,
    started: Instant,
    time: Option<Duration>,
}

impl Budget {
    pub fn new(limit: Option<u64>, us: Option<u64>, started: Instant) -> Self {
        Self {
            limit: limit.unwrap_or(u64::MAX),
            started,
            time: us.map(Duration::from_micros),
        }
    }

    pub fn absolute(
        limit: Option<u64>,
        us: Option<u64>,
        deadline_ns: Option<u64>,
        started: Instant,
    ) -> Self {
        let mut budget = Self::new(limit, us, started);
        if let Some(left) = absolute_left(deadline_ns) {
            let left = left + started.elapsed();
            budget.time = Some(budget.time.map_or(left, |relative| left.min(relative)));
        }
        budget
    }

    pub fn exhausted(&self, ticks: u64) -> bool {
        self.stop_reason(ticks).is_some()
    }

    pub fn stop_reason(&self, ticks: u64) -> Option<&'static str> {
        if self
            .time
            .is_some_and(|limit| self.started.elapsed() >= limit)
        {
            Some("deadline")
        } else if ticks >= self.limit {
            Some("evaluation_limit")
        } else {
            None
        }
    }
}

pub fn absolute_left(deadline_ns: Option<u64>) -> Option<Duration> {
    Some(Duration::from_nanos(
        deadline_ns?.saturating_sub(platform_monotonic_ns()?),
    ))
}

pub fn platform_monotonic_ns() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let mut clock = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // Python monotonic_ns and this clock share the same origin on Linux.
        if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut clock) } == 0 {
            return Some(clock.tv_sec as u64 * 1_000_000_000 + clock.tv_nsec as u64);
        }
    }
    None
}

pub struct Session<'a> {
    version: &'a str,
    pub request_id: u64,
    problem: &'a Problem,
    current: State<'a>,
    best: (Score, Solution),
    delivery: Option<(Score, Solution)>,
    pub ticks: u64,
    pub revision: u64,
    joint: Option<Joint>,
    joint_serial: u64,
    tail_menu: Option<TailMenu>,
    tail_serial: u64,
}

pub fn verified(
    problem: &Problem,
    solution: &Solution,
    expected: Score,
    version: &str,
) -> Result<Value, String> {
    solution.validate(problem).map_err(|e| e.to_string())?;
    let oracle_start = Instant::now();
    let evaluated = oracle::evaluate(problem, solution);
    let oracle_ns = oracle_start.elapsed().as_nanos();
    if evaluated.score != expected {
        return Err(format!(
            "incremental score {expected} != oracle {}",
            evaluated.score
        ));
    }
    let unassigned = problem.tickets.len() - solution.assigned_count();
    let totals = C::ALL
        .into_iter()
        .map(|c| (c.name(), evaluated.total(c).amount))
        .collect::<std::collections::BTreeMap<_, _>>();
    // 采用边界独立于权重，完整性是本轮实验额外指定的交付条件。
    let physical_ok = [
        C::ExecutionConsistency,
        C::AgentCapacity,
        C::UnreachableLeg,
        C::RefTicketAfterDepTicket,
    ]
    .iter()
    .all(|&c| evaluated.total(c).amount == 0);
    Ok(json!({
        "version": version, "oracle_ok": true, "physical_ok": physical_ok, "oracle_ns": oracle_ns,
        "deliverable": physical_ok && unassigned == 0 && expected.is_feasible(),
        "score": packed(expected), "unassigned": unassigned, "routes": solution.routes,
        "constraints": totals,
        "travel_s": evaluated.routes.iter().map(|r| r.travel_time).sum::<i64>(),
        "travel_m": evaluated.routes.iter().map(|r| r.travel_distance).sum::<i64>(),
    }))
}

impl<'a> Session<'a> {
    pub fn score(&self) -> [i64; 3] {
        packed(self.current.score())
    }

    pub fn working_solution(&self) -> Solution {
        self.current.solution()
    }

    pub fn joint_begin(&mut self, seed: u64) {
        self.joint_serial = self.joint.as_ref().map_or(self.joint_serial, Joint::serial);
        let mut joint = Joint::new(self.problem, seed);
        joint.set_serial(self.joint_serial);
        self.joint = Some(joint);
    }

    pub fn joint_menu(&mut self, budget: &Budget, repair: bool) -> Result<Value, String> {
        let engine = self.joint.as_mut().ok_or("start a joint session first")?;
        let mut menu = engine.menu(&self.current, self.revision, self.ticks, budget, repair);
        for candidate in menu["candidates"].as_array_mut().unwrap() {
            candidate["request_id"] = json!(self.request_id);
        }
        Ok(menu)
    }

    pub fn joint_execute(
        &mut self,
        expected: u64,
        id: u64,
        budget: &Budget,
    ) -> Result<Value, String> {
        let engine = self.joint.as_mut().ok_or("start a joint session first")?;
        let mut result = engine.execute(
            &mut self.current,
            self.revision,
            expected,
            id,
            &mut self.ticks,
            budget,
        );
        if result["status"] == "committed" {
            self.revision += 1;
            self.offer();
        }
        result["result_revision"] = json!(self.revision);
        result["deliverable"] = json!(self.delivery.is_some());
        Ok(result)
    }

    pub fn joint_stats(&self) -> Result<Value, String> {
        let engine = self.joint.as_ref().ok_or("start a joint session first")?;
        Ok(engine.stats(&self.current))
    }

    pub fn repair_tail(
        &mut self,
        seed: u64,
        budget: &Budget,
        options: crate::tail::RepairOptions,
    ) -> Result<Value, String> {
        let joint = self.joint.as_ref().ok_or("start a joint session first")?;
        let before = self.current.score();
        let previous_unassigned =
            self.problem.tickets.len() - self.current.solution().assigned_count();
        let repair = crate::tail::repair(
            &mut self.current,
            joint.tail_topology(),
            seed,
            budget,
            &mut self.ticks,
            options,
        );
        if !repair.commits.is_empty() {
            self.revision += repair.commits.len() as u64;
            self.offer();
        }
        Ok(json!({
            "status": if repair.commits.is_empty() { "unchanged" } else { "committed" },
            "before": packed(before), "after": self.score(), "unassigned_before": previous_unassigned,
            "unassigned": self.problem.tickets.len() - self.current.solution().assigned_count(),
            "revision": self.revision, "deliverable": self.delivery.is_some(),
            "stop": budget.stop_reason(self.ticks), "stats": repair,
        }))
    }

    pub fn seed_shift(
        &mut self,
        seed: u64,
        spread: bool,
        hints: Option<crate::tail::ShiftHints>,
        budget: &Budget,
    ) -> Result<Value, String> {
        let joint = self.joint.as_ref().ok_or("start a joint session first")?;
        let stats = crate::tail::seed_shift(
            &mut self.current,
            joint.tail_topology(),
            seed,
            budget,
            &mut self.ticks,
            hints,
            spread,
        )?;
        if !stats.commits.is_empty() {
            self.revision += 1;
            self.offer();
        }
        Ok(
            json!({"stats": stats, "score": self.score(), "deliverable": self.delivery.is_some(),
            "unassigned": self.problem.tickets.len() - self.current.solution().assigned_count()}),
        )
    }

    pub fn tail_menu(&mut self, max: usize, budget: &Budget) -> Result<Value, String> {
        let joint = self.joint.as_ref().ok_or("start a joint session first")?;
        self.tail_serial += 1;
        let menu = TailMenu::build(
            &self.current,
            joint.tail_topology(),
            (self.revision, self.tail_serial),
            max,
            budget,
        );
        let mut result = menu.describe();
        result["request_id"] = json!(self.request_id);
        self.tail_menu = Some(menu);
        Ok(result)
    }

    pub fn tail_context(
        &self,
        request_id: u64,
        revision: u64,
        serial: u64,
    ) -> Result<Value, String> {
        let joint = self.joint.as_ref().ok_or("start a joint session first")?;
        let menu = self
            .tail_menu
            .as_ref()
            .filter(|m| m.revision == revision && m.serial == serial);
        if self.request_id != request_id || self.revision != revision {
            return Err("stale tail context".into());
        }
        let menu = menu.ok_or("stale tail context")?;
        Ok(menu.context(&self.current, joint.tail_topology()))
    }

    pub fn tail_execute(
        &mut self,
        request_id: u64,
        revision: u64,
        serial: u64,
        order: &[usize],
        budget: &Budget,
        reorder_preparation: bool,
    ) -> Result<Value, String> {
        let joint = self.joint.as_ref().ok_or("start a joint session first")?;
        let menu = self
            .tail_menu
            .as_mut()
            .filter(|m| m.revision == revision && m.serial == serial);
        let Some(menu) =
            menu.filter(|_| self.request_id == request_id && self.revision == revision)
        else {
            return Ok(json!({"status": "stale", "work": 0, "trials": []}));
        };
        let (mut result, committed, full) = menu.execute(
            &mut self.current,
            joint.tail_topology(),
            order,
            budget,
            reorder_preparation,
        )?;
        self.ticks += full;
        if committed {
            self.revision += 1;
            self.offer();
        }
        result["status"] = json!(if committed { "committed" } else { "unchanged" });
        result["revision"] = json!(self.revision);
        result["deliverable"] = json!(self.delivery.is_some());
        result["score"] = json!(self.score());
        result["unassigned"] =
            json!(self.problem.tickets.len() - self.current.solution().assigned_count());
        Ok(result)
    }

    pub fn incumbent_solution(&self) -> &Solution {
        &self.delivery.as_ref().unwrap_or(&self.best).1
    }

    pub fn new(
        problem: &'a Problem,
        version: &'a str,
        initial: &Solution,
        request_id: u64,
    ) -> Result<Self, String> {
        let mut current = State::new(problem, initial).map_err(|e| e.to_string())?;
        current.enable_profiling();
        let score = current.score();
        let mut session = Self {
            version,
            request_id,
            problem,
            current,
            best: (score, initial.clone()),
            delivery: None,
            ticks: 0,
            revision: 0,
            joint: None,
            joint_serial: 0,
            tail_menu: None,
            tail_serial: 0,
        };
        session.offer();
        Ok(session)
    }

    fn has_time_dependencies(&self) -> bool {
        !self.problem.precedences.is_empty()
            || self.problem.execution.past.iter().any(|p| !p.is_empty())
    }

    fn offer(&mut self) {
        let score = self.current.score();
        if score > self.best.0 {
            self.best = (score, self.current.solution());
        }
        if score.is_feasible()
            && self.delivery.as_ref().is_none_or(|(best, _)| score > *best)
            && self.current.solution().assigned_count() == self.problem.tickets.len()
            && (0..self.problem.agents.len() as u32).all(|a| {
                let route = self.current.summary(a);
                route.execution_violations == 0
                    && route.capacity_excess == 0
                    && route.unreachable_legs == 0
            })
        {
            let solution = self.current.solution();
            let constraint = C::RefTicketAfterDepTicket;
            if !self.has_time_dependencies()
                || self.problem.weights.get(constraint).hard > 0
                || oracle::evaluate(self.problem, &solution)
                    .total(constraint)
                    .amount
                    == 0
            {
                self.delivery = Some((score, solution));
            }
        }
    }

    pub fn static_info(&self) -> Value {
        let p = self.problem;
        let prefix: Vec<_> = p
            .execution
            .routes
            .iter()
            .map(|r| r.locked_prefix.len())
            .collect();
        json!({"version": self.version, "candidates": p.candidates, "flags": p.static_flags,
            "prefix": prefix, "ticket_ids": p.ticket_ids, "agent_ids": p.agent_ids,
            "precedences": p.precedences, "related_pairs": p.related_pairs,
            "precedence_enabled": !p.weights.get(C::RefTicketAfterDepTicket).is_zero(),
            "related_enabled": !p.weights.get(C::RelationTicketsSameAgent).is_zero()})
    }

    pub fn view(&self) -> Value {
        let p = self.problem;
        let current = self.current.solution();
        let mut scratch = Scratch::new(p.dims);
        let details: Vec<_> = current
            .routes
            .iter()
            .enumerate()
            .map(|(a, r)| {
                let a = a as u32;
                let mut stops = Vec::with_capacity(r.len());
                self.current
                    .observe_route(a, &mut scratch, |_, arrival, start, end| {
                        stops.push([arrival, start, end]);
                    });
                let s = self.current.summary(a);
                let margin = p.agents[a as usize].end_time.map(|end| end - s.end_time);
                json!({"stops": stops, "peak": scratch.peak(), "margin": margin, "end": s.end_time,
                "travel_s": s.travel_time, "travel_m": s.travel_distance,
                "score": packed(route_score(p, a, s))})
            })
            .collect();
        let unassigned = p.tickets.len() - current.assigned_count();
        let best = self.delivery.as_ref().unwrap_or(&self.best);
        json!({"routes": current.routes, "details": details, "score": packed(self.current.score()),
            "best_score": packed(best.0), "best_unassigned": p.tickets.len() - best.1.assigned_count(),
            "deliverable": self.delivery.is_some(), "unassigned": unassigned, "ticks": self.ticks,
            "timing_blocked": self.current.timing_blocked()})
    }

    pub fn restart(&mut self) -> Result<(), String> {
        let (_, incumbent) = self.delivery.as_ref().unwrap_or(&self.best);
        self.current = State::new(self.problem, incumbent).map_err(|e| e.to_string())?;
        self.current.enable_profiling();
        self.revision += 1;
        self.tail_menu = None;
        if let Some(engine) = self.joint.as_mut() {
            engine.reset_menu();
        }
        Ok(())
    }

    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            version: self.version.into(),
            current: self.current.solution().routes,
            best: self.best.1.routes.clone(),
            deliverable: self.delivery.as_ref().map(|(_, s)| s.routes.clone()),
            ticks: self.ticks,
            joint: self
                .joint
                .as_ref()
                .map(|engine| engine.snapshot(self.revision)),
        }
    }

    pub fn restore(&mut self, value: Snapshot) -> Result<(), String> {
        if value.version != self.version {
            return Err("execution snapshot version mismatch".into());
        }
        let p = self.problem;
        let restore = |routes| -> Result<_, String> {
            let solution = Solution { routes };
            let score = State::new(p, &solution).map_err(|e| e.to_string())?.score();
            Ok((score, solution))
        };
        let mut current = State::new(
            p,
            &Solution {
                routes: value.current,
            },
        )
        .map_err(|e| e.to_string())?;
        current.enable_profiling();
        let best = restore(value.best)?;
        let delivery = value.deliverable.map(restore).transpose()?;
        if current.score() > best.0 || delivery.as_ref().is_some_and(|(score, _)| *score > best.0) {
            return Err("snapshot incumbents inconsistent".into());
        }
        self.current = current;
        self.best = best;
        self.delivery = delivery;
        self.ticks = value.ticks;
        self.revision += 1;
        self.tail_menu = None;
        self.joint_serial = self.joint.as_ref().map_or(self.joint_serial, Joint::serial);
        self.joint = value
            .joint
            .map(|snapshot| Joint::restore(p, snapshot, self.revision, self.joint_serial));
        Ok(())
    }

    fn fixed(&self, t: u32) -> bool {
        self.problem.tickets[t as usize].pinned
            || self.problem.execution.tickets[t as usize]
                .only_agent
                .is_some()
    }

    pub fn slots(&mut self, t: u32, budget: &Budget) -> Result<Value, String> {
        let p = self.problem;
        if t as usize >= p.tickets.len() || self.current.agent_of(t).is_some() {
            return Err("slots require a known unassigned ticket".into());
        }
        let start_ticks = self.ticks;
        let before = self.current.score();
        let mut slots = Vec::new();
        let mut reason = None;
        let mut cyclic_trial = false;
        'agents: for &agent in &p.candidates[t as usize] {
            let mut route = self.current.route(agent).to_vec();
            for at in p.execution.routes[agent as usize].locked_prefix.len()..=route.len() {
                if let Some(stop) = budget.stop_reason(self.ticks) {
                    reason = Some(stop);
                    break 'agents;
                }
                route.insert(at, t);
                if !p.execution.permits_route(agent, &route) {
                    route.remove(at);
                    continue;
                }
                let score = self.current.evaluate(Change {
                    routes: &[(agent, &route)],
                });
                self.ticks += 1;
                cyclic_trial |= self.current.trial_timing_blocked();
                route.remove(at);
                if score > before {
                    slots.push((agent, at, packed(score), packed(score - before)));
                }
            }
        }
        slots.sort_by_key(|slot| std::cmp::Reverse(unpacked(slot.2)));
        Ok(
            json!({"status": if reason.is_some() { "budget_exhausted" } else { "trial" },
                "complete": reason.is_none(), "reason": reason, "slots": slots, "cyclic_trial": cyclic_trial,
                "revision": self.revision, "request_id": self.request_id,
                "evaluated": self.ticks - start_ticks, "ticks": self.ticks}),
        )
    }

    fn edits(&self, action: &Action) -> Result<Vec<(u32, Vec<u32>)>, &'static str> {
        let p = self.problem;
        let assigned = |task| {
            if (task as usize) < p.tickets.len() {
                Ok(self.current.agent_of(task))
            } else {
                Err("unknown_ticket")
            }
        };
        let mut edits = std::collections::BTreeMap::new();
        match *action {
            Action::Transaction { ref routes } => {
                let edited: std::collections::BTreeSet<_> =
                    routes.iter().map(|(a, _)| *a).collect();
                if edited.len() != routes.len()
                    || edited.iter().any(|&a| a as usize >= p.agents.len())
                {
                    return Err("unknown_or_duplicate_agent");
                }
                let mut seen = std::collections::BTreeSet::new();
                for (a, route) in routes {
                    for &t in route {
                        let original = assigned(t)?;
                        if !seen.insert(t) {
                            return Err("duplicate_ticket");
                        }
                        if original.is_some_and(|source| !edited.contains(&source)) {
                            return Err("source_route_missing");
                        }
                        if original != Some(*a)
                            && (!p.candidates[t as usize].contains(a)
                                || original.is_some() && self.fixed(t))
                        {
                            return Err("ineligible_or_protected_ticket");
                        }
                    }
                }
                if edited
                    .iter()
                    .flat_map(|&a| self.current.route(a))
                    .any(|t| self.fixed(*t) && !seen.contains(t))
                {
                    return Err("protected_ticket");
                }
                edits.extend(routes.iter().cloned());
            }
            Action::Remove { ref tasks } => {
                let mut seen = std::collections::BTreeSet::new();
                for &task in tasks {
                    if !seen.insert(task) {
                        return Err("duplicate_ticket");
                    }
                    let source = assigned(task)?.ok_or("unassigned_ticket")?;
                    if self.fixed(task) {
                        return Err("protected_ticket");
                    }
                    edits
                        .entry(source)
                        .or_insert_with(|| self.current.route(source).to_vec())
                        .retain(|&t| t != task);
                }
            }
            Action::Insert { task, agent, at } | Action::Relocate { task, agent, at } => {
                let source = assigned(task)?;
                if (agent as usize) >= p.agents.len() {
                    return Err("unknown_agent");
                }
                if !p.candidates[task as usize].contains(&agent) {
                    return Err("ineligible_agent");
                }
                match (action, source) {
                    (Action::Insert { .. }, Some(_)) => return Err("already_assigned"),
                    (Action::Relocate { .. }, None) => return Err("unassigned_ticket"),
                    (_, Some(source)) => {
                        if source != agent && self.fixed(task) {
                            return Err("protected_ticket");
                        }
                        edits.insert(
                            source,
                            self.current
                                .route(source)
                                .iter()
                                .copied()
                                .filter(|&t| t != task)
                                .collect(),
                        );
                    }
                    _ => {}
                }
                let target = edits
                    .entry(agent)
                    .or_insert_with(|| self.current.route(agent).to_vec());
                if at > target.len() {
                    return Err("unknown_position");
                }
                target.insert(at, task);
            }
        }
        if edits.iter().any(|(&a, r)| !p.execution.permits_route(a, r)) {
            return Err("locked_prefix_or_execution");
        }
        Ok(edits.into_iter().collect())
    }

    pub fn action(
        &mut self,
        action: &Action,
        commit: bool,
        improve: bool,
        budget: &Budget,
        started: Instant,
    ) -> Value {
        let before = self.current.score();
        let feedback = |status, reason, proposed, after, affected: &[u32], ticks| {
            json!({
                "action": action, "status": status, "reason": reason, "before": packed(before),
                "proposed": packed(proposed), "after": packed(after), "affected": affected, "ticks": ticks,
                "engine_us": started.elapsed().as_micros() as u64,
            })
        };
        if budget.exhausted(self.ticks) {
            return feedback(
                "budget_exhausted",
                "deadline_or_eval_limit",
                before,
                before,
                &[],
                self.ticks,
            );
        }
        let edits = match self.edits(action) {
            Ok(edits) => edits,
            Err(reason) => return feedback("illegal", reason, before, before, &[], self.ticks),
        };
        let affected: Vec<u32> = edits.iter().map(|edit| edit.0).collect();
        let routes: Vec<_> = edits.iter().map(|(a, r)| (*a, r.as_slice())).collect();
        if routes.iter().all(|&(a, r)| self.current.route(a) == r) {
            return feedback(
                "no_change",
                "identical_routes",
                before,
                before,
                &affected,
                self.ticks,
            );
        }
        let change = Change { routes: &routes };
        let proposed = self.current.evaluate(change);
        self.ticks += 1;
        if !commit {
            return feedback("trial", "", proposed, before, &affected, self.ticks);
        }
        if improve && proposed <= before {
            return feedback(
                "rejected",
                "no_score_improvement",
                proposed,
                before,
                &affected,
                self.ticks,
            );
        }
        if budget.exhausted(self.ticks) {
            return feedback(
                "budget_exhausted",
                "deadline_or_eval_limit",
                proposed,
                before,
                &affected,
                self.ticks,
            );
        }
        let after = self.current.apply(change);
        self.ticks += 1;
        let changed = routes.iter().all(|&(a, r)| self.current.route(a) == r);
        if changed {
            self.revision += 1;
            self.offer();
            feedback("committed", "", proposed, after, &affected, self.ticks)
        } else {
            feedback(
                "no_change",
                "engine_did_not_apply",
                proposed,
                after,
                &affected,
                self.ticks,
            )
        }
    }

    pub fn finish(&self, version: &str) -> Result<Value, String> {
        if version != self.version {
            return Err("latest execution version differs from snapshot".into());
        }
        let (score, solution) = self.delivery.as_ref().unwrap_or(&self.best);
        let mut result = verified(self.problem, solution, *score, version)?;
        if self.joint.is_none() {
            result.as_object_mut().unwrap().remove("oracle_ns");
        }
        result["best_raw_score"] = json!(packed(self.best.0));
        result["ticks"] = json!(self.ticks);
        Ok(result)
    }
}
