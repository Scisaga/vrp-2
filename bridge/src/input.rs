use serde::Deserialize;
use vrp_core::execution::{ExecutedRoute, ExecutionSpec, ExecutionTicket};
use vrp_core::{
    AgentSpec, ConstraintId as C, Matrix, Problem, ProblemSpec, Solution, TicketKind, TicketSpec,
    Weight, Weights,
};

#[derive(Deserialize)]
pub struct Scene {
    version: String,
    agents: Vec<Agent>,
    tickets: Vec<Ticket>,
    matrices: Vec<Roads>,
    weights: std::collections::BTreeMap<String, [i64; 3]>,
    initial: Option<Vec<Vec<u32>>>,
    #[serde(default)]
    execution: Option<Execution>,
}

#[derive(Deserialize)]
struct Agent {
    id: String,
    start: u32,
    end: u32,
    shift: [i64; 2],
    capacity: i64,
    skills: Vec<u32>,
    matrix: u32,
}

#[derive(Deserialize)]
struct Ticket {
    id: String,
    location: u32,
    demand: i64,
    duration: i64,
    window: [i64; 2],
    skills: Vec<u32>,
    #[serde(default)]
    pinned: bool,
    original: Option<u32>,
}

#[derive(Deserialize)]
struct Roads {
    n: usize,
    duration: Vec<u32>,
    distance: Vec<u32>,
}

#[derive(Deserialize)]
struct Execution {
    routes: Vec<ExecutionRoute>,
    #[serde(default)]
    tickets: Vec<(u32, u32)>,
}

#[derive(Deserialize)]
struct ExecutionRoute {
    agent: u32,
    load: i64,
    prefix: Vec<u32>,
}

impl Scene {
    pub fn compile(self) -> Result<(String, Problem, Solution), String> {
        let mut weights = Weights::default();
        for (name, [hard, medium, soft]) in self.weights {
            let constraint =
                C::from_name(&name).ok_or_else(|| format!("unknown weight: {name}"))?;
            weights = weights.with(constraint, Weight { hard, medium, soft });
        }
        let execution = self.execution.map(|input| ExecutionSpec {
            routes: input
                .routes
                .into_iter()
                .map(|route| {
                    (
                        route.agent,
                        ExecutedRoute {
                            initial_load: Some(vec![route.load]),
                            locked_prefix: route.prefix,
                            ..ExecutedRoute::default()
                        },
                    )
                })
                .collect(),
            tickets: input
                .tickets
                .into_iter()
                .map(|(t, a)| {
                    (
                        t,
                        ExecutionTicket {
                            only_agent: Some(a),
                            ..ExecutionTicket::default()
                        },
                    )
                })
                .collect(),
            ..ExecutionSpec::default()
        });
        let problem = Problem::new(ProblemSpec {
            dims: 1,
            day_starts: vec![0],
            weights,
            execution,
            agents: self
                .agents
                .into_iter()
                .map(|a| AgentSpec {
                    id: a.id,
                    start_location: a.start,
                    end_location: a.end,
                    start_time: a.shift[0],
                    end_time: Some(a.shift[1]),
                    capacity: vec![a.capacity],
                    skills: a.skills,
                    matrix: a.matrix,
                    ..AgentSpec::default()
                })
                .collect(),
            tickets: self
                .tickets
                .into_iter()
                .map(|t| TicketSpec {
                    id: t.id,
                    location: t.location,
                    kind: TicketKind::Delivery,
                    duration: t.duration,
                    earliest_start: t.window[0],
                    latest_start: t.window[1],
                    latest_end: t.window[1].saturating_add(t.duration),
                    demand: vec![t.demand],
                    skills_required: t.skills,
                    pinned: t.pinned,
                    original_agent: t.original,
                    ..TicketSpec::default()
                })
                .collect(),
            matrices: self
                .matrices
                .into_iter()
                .map(|m| Matrix {
                    n: m.n,
                    duration: m.duration,
                    distance: m.distance,
                    buffer_permille: vec![],
                })
                .collect(),
            ..ProblemSpec::default()
        })
        .map_err(|e| e.to_string())?;
        let solution = self.initial.map_or_else(
            || Solution::with_pinned(&problem),
            |routes| Solution { routes },
        );
        solution.validate(&problem).map_err(|e| e.to_string())?;
        Ok((self.version, problem, solution))
    }
}
