use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vrp_core::eval::{Scratch, evaluate_route, route_score};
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
}

#[derive(Deserialize, Serialize)]
pub struct Snapshot {
    version: String,
    current: Vec<Vec<u32>>,
    best: Vec<Vec<u32>>,
    deliverable: Option<Vec<Vec<u32>>>,
    ticks: u64,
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

    fn exhausted(&self, ticks: u64) -> bool {
        ticks >= self.limit
            || self
                .time
                .is_some_and(|limit| self.started.elapsed() >= limit)
    }
}

pub struct Session<'a> {
    version: &'a str,
    problem: &'a Problem,
    current: State<'a>,
    best: (Score, Solution),
    delivery: Option<(Score, Solution)>,
    pub ticks: u64,
}

pub fn verified(
    problem: &Problem,
    solution: &Solution,
    expected: Score,
    version: &str,
) -> Result<Value, String> {
    solution.validate(problem).map_err(|e| e.to_string())?;
    let evaluated = oracle::evaluate(problem, solution);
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
        "version": version, "oracle_ok": true, "physical_ok": physical_ok,
        "deliverable": physical_ok && unassigned == 0 && expected.is_feasible(),
        "score": packed(expected), "unassigned": unassigned, "routes": solution.routes,
        "constraints": totals,
        "travel_s": evaluated.routes.iter().map(|r| r.travel_time).sum::<i64>(),
        "travel_m": evaluated.routes.iter().map(|r| r.travel_distance).sum::<i64>(),
    }))
}

impl<'a> Session<'a> {
    pub fn incumbent_solution(&self) -> &Solution {
        &self.delivery.as_ref().unwrap_or(&self.best).1
    }

    pub fn new(problem: &'a Problem, version: &'a str, initial: &Solution) -> Result<Self, String> {
        let current = State::new(problem, initial).map_err(|e| e.to_string())?;
        let score = current.score();
        let mut session = Self {
            version,
            problem,
            current,
            best: (score, initial.clone()),
            delivery: None,
            ticks: 0,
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
            "prefix": prefix, "ticket_ids": p.ticket_ids, "agent_ids": p.agent_ids})
    }

    pub fn view(&self) -> Value {
        let p = self.problem;
        let current = self.current.solution();
        // 路线级推时无法看到异车前置，直接读取完整推时的站点时刻。
        let scheduled = self
            .has_time_dependencies()
            .then(|| oracle::evaluate(p, &current));
        let mut scratch = Scratch::new(p.dims);
        let details: Vec<_> = current
            .routes
            .iter()
            .enumerate()
            .map(|(a, r)| {
                let a = a as u32;
                let exact = scheduled
                    .as_ref()
                    .and_then(|e| e.routes.iter().find(|route| route.agent == a));
                let (stops, peak) = if let Some(route) = exact {
                    (
                        route
                            .stops
                            .iter()
                            .map(|stop| [stop.arrival, stop.start, stop.end])
                            .collect(),
                        route.peak_load.as_slice(),
                    )
                } else {
                    let mut stops = Vec::with_capacity(r.len());
                    evaluate_route(p, a, r, &mut scratch, |_, arrival, start, end| {
                        stops.push([arrival, start, end])
                    });
                    (stops, scratch.peak())
                };
                let s = self.current.summary(a);
                let margin = p.agents[a as usize].end_time.map(|end| end - s.end_time);
                json!({"stops": stops, "peak": peak, "margin": margin, "end": s.end_time,
                "travel_s": s.travel_time, "travel_m": s.travel_distance,
                "score": packed(route_score(p, a, s))})
            })
            .collect();
        let unassigned = p.tickets.len() - current.assigned_count();
        let best = self.delivery.as_ref().unwrap_or(&self.best);
        json!({"routes": current.routes, "details": details, "score": packed(self.current.score()),
            "best_score": packed(best.0), "best_unassigned": p.tickets.len() - best.1.assigned_count(),
            "deliverable": self.delivery.is_some(), "unassigned": unassigned, "ticks": self.ticks})
    }

    pub fn restart(&mut self) -> Result<(), String> {
        let (_, incumbent) = self.delivery.as_ref().unwrap_or(&self.best);
        self.current = State::new(self.problem, incumbent).map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            version: self.version.into(),
            current: self.current.solution().routes,
            best: self.best.1.routes.clone(),
            deliverable: self.delivery.as_ref().map(|(_, s)| s.routes.clone()),
            ticks: self.ticks,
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
        let current = State::new(
            p,
            &Solution {
                routes: value.current,
            },
        )
        .map_err(|e| e.to_string())?;
        let best = restore(value.best)?;
        let delivery = value.deliverable.map(restore).transpose()?;
        if current.score() > best.0 || delivery.as_ref().is_some_and(|(score, _)| *score > best.0) {
            return Err("snapshot incumbents inconsistent".into());
        }
        self.current = current;
        self.best = best;
        self.delivery = delivery;
        self.ticks = value.ticks;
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
        for &agent in &p.candidates[t as usize] {
            let mut route = self.current.route(agent).to_vec();
            for at in p.execution.routes[agent as usize].locked_prefix.len()..=route.len() {
                if budget.exhausted(self.ticks) {
                    return Ok(
                        json!({"status": "budget_exhausted", "slots": [], "evaluated": self.ticks - start_ticks, "ticks": self.ticks}),
                    );
                }
                route.insert(at, t);
                let score = self.current.evaluate(Change {
                    routes: &[(agent, &route)],
                });
                self.ticks += 1;
                route.remove(at);
                if score > before {
                    slots.push((agent, at, packed(score), packed(score - before)));
                }
            }
        }
        slots.sort_by_key(|slot| std::cmp::Reverse(unpacked(slot.2)));
        Ok(
            json!({"status": "trial", "slots": slots, "evaluated": self.ticks - start_ticks, "ticks": self.ticks}),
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
        result["best_raw_score"] = json!(packed(self.best.0));
        result["ticks"] = json!(self.ticks);
        Ok(result)
    }
}
