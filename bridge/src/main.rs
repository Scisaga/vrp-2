mod input;
mod joint;
mod session;
mod tail;

use std::io::{self, BufRead, Write};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{Value, json};
use vrp_core::{Problem, SearchMonitor, SearchOptions, SearchStrategy, Solution, State, solve_observed};
use vrp_proto::engine::v1::SolveRequest;

use crate::session::{
    Action, Budget, Session, Snapshot, absolute_left, packed, platform_monotonic_ns, unpacked,
    verified,
};

#[derive(Deserialize)]
struct Request {
    id: u64,
    #[serde(flatten)]
    cmd: Command,
}

#[derive(Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
enum Command {
    Load {
        scene: input::Scene,
    },
    LoadFrozen {
        version: String,
        request: Box<SolveRequest>,
    },
    Close,
    View,
    Restart,
    Slots {
        task: u32,
        limit: Option<u64>,
        us: Option<u64>,
    },
    Act {
        action: Action,
        commit: bool,
        improve: bool,
        limit: Option<u64>,
        us: Option<u64>,
        revision: Option<u64>,
        request_id: Option<u64>,
    },
    Snapshot,
    Restore {
        state: Snapshot,
    },
    Finish {
        version: String,
    },
    Verify {
        version: String,
        routes: Vec<Vec<u32>>,
        score: Option<[i64; 3]>,
    },
    Native {
        version: String,
        seed: u64,
        us: u64,
        #[serde(default)]
        from_incumbent: bool,
        start: Option<NativeStart>,
        deadline_ns: Option<u64>,
        tuning: Option<NativeTuning>,
    },
    JointBegin {
        seed: u64,
    },
    JointMenu {
        repair: bool,
        limit: Option<u64>,
        us: Option<u64>,
        deadline_ns: Option<u64>,
    },
    JointExecute {
        revision: u64,
        request_id: u64,
        candidate: u64,
        limit: Option<u64>,
        us: Option<u64>,
        deadline_ns: Option<u64>,
    },
    JointStats,
    SeedShift {
        version: String,
        seed: u64,
        spread: bool,
        hints: Option<tail::ShiftHints>,
        us: Option<u64>,
        deadline_ns: Option<u64>,
    },
    RepairTail {
        version: String,
        seed: u64,
        #[serde(default)]
        rebuild: bool,
        #[serde(default)]
        capacity_first: bool,
        limit: Option<u64>,
        us: Option<u64>,
        deadline_ns: Option<u64>,
    },
    TailMenu {
        version: String,
        max: usize,
        us: Option<u64>,
        deadline_ns: Option<u64>,
    },
    TailContext {
        version: String,
        request_id: u64,
        revision: u64,
        serial: u64,
    },
    TailExecute {
        version: String,
        request_id: u64,
        revision: u64,
        serial: u64,
        order: Vec<usize>,
        #[serde(default)]
        reorder_preparation: bool,
        limit: Option<u64>,
        us: Option<u64>,
        deadline_ns: Option<u64>,
    },
    Rank {
        scores: Vec<[i64; 3]>,
    },
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum NativeStart {
    Original,
    Working,
    Incumbent,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum NativeStrategy {
    Candidate,
    AlphaKOpt,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeTuning {
    strategy: NativeStrategy,
    k_opt_depth: usize,
}

fn cpu_ns() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let mut clock = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // 读取本 worker 的进程 CPU 时钟，包含原生搜索线程。
        if unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut clock) } == 0 {
            return Some(clock.tv_sec as u64 * 1_000_000_000 + clock.tv_nsec as u64);
        }
    }
    None
}

fn send(
    output: &mut impl Write,
    id: u64,
    started: Instant,
    result: Result<Value, String>,
) -> io::Result<()> {
    let mut reply = match result {
        Ok(value) => json!({"id": id, "result": value}),
        Err(error) => json!({"id": id, "error": error}),
    };
    reply["worker_us"] = json!(started.elapsed().as_micros() as u64);
    reply["cpu_ns"] = json!(cpu_ns());
    serde_json::to_writer(&mut *output, &reply)?;
    writeln!(output)?;
    output.flush()
}

fn native(
    problem: &Problem,
    initial: &Solution,
    version: &str,
    seed: u64,
    us: u64,
    tuning: Option<NativeTuning>,
) -> Result<Value, String> {
    let monitor = SearchMonitor::with_history();
    let mut options = SearchOptions {
        time_limit: Some(Duration::from_micros(us)),
        seed,
        ..SearchOptions::default()
    };
    if let Some(tuning) = tuning {
        options.strategy = match tuning.strategy {
            NativeStrategy::Candidate => SearchStrategy::Candidate,
            NativeStrategy::AlphaKOpt => SearchStrategy::AlphaKOpt,
        };
        options.k_opt_depth = tuning.k_opt_depth;
    }
    let search_started_ns = platform_monotonic_ns();
    let result = solve_observed(
        problem,
        Some(initial),
        &options,
        &AtomicBool::new(false),
        Some(&monitor),
    )
    .map_err(|e| e.to_string())?;
    let mut out = verified(problem, &result.solution, result.score, version)?;
    out["native"] = json!({"strategy": format!("{:?}", options.strategy), "threads": result.threads,
        "k_opt_depth": options.k_opt_depth, "k_opt_improvements": result.k_opt_improvements,
        "started_ns": search_started_ns, "verified_ns": platform_monotonic_ns(),
        "engine_us": result.elapsed.as_micros() as u64, "preprocessing_us": result.preprocessing.as_micros() as u64,
        "evaluated": result.evaluated_moves, "stop_reason": format!("{:?}", result.stop_reason)});
    let history: Vec<_> = monitor
        .take_history()
        .into_iter()
        .map(|event| {
            json!({
                "search_us": event.elapsed.as_micros() as u64, "score": packed(event.score),
                "unassigned": problem.tickets.len() - event.assigned,
                "deliverable": event.score.is_feasible() && event.assigned == problem.tickets.len(),
            })
        })
        .collect();
    out["history"] = json!(history);
    Ok(out)
}

fn rank(scores: Vec<[i64; 3]>) -> Value {
    let scores: Vec<_> = scores.into_iter().map(unpacked).collect();
    let mut unique = scores.clone();
    unique.sort_unstable_by(|a, b| b.cmp(a));
    unique.dedup();
    json!(
        scores
            .into_iter()
            .map(|s| unique.binary_search_by(|p| s.cmp(p)).unwrap())
            .collect::<Vec<_>>()
    )
}

fn compile_frozen(
    version: String,
    request: &SolveRequest,
) -> Result<(String, Problem, Solution), String> {
    vrp_model::validate_ready_matrices(request).map_err(|e| e.to_string())?;
    let compiled = vrp_model::compile(request).map_err(|e| e.to_string())?;
    let initial = compiled
        .initial
        .unwrap_or_else(|| Solution::with_pinned(&compiled.problem));
    Ok((version, compiled.problem, initial))
}

fn serve_scene(
    lines: &mut impl Iterator<Item = io::Result<String>>,
    output: &mut impl Write,
    problem: &Problem,
    version: &str,
    initial: &Solution,
    request_id: u64,
    started: Instant,
) -> io::Result<()> {
    let mut session = match Session::new(problem, version, initial, request_id) {
        Ok(session) => session,
        Err(error) => return send(output, request_id, started, Err(error)),
    };
    send(output, request_id, started, Ok(session.static_info()))?;
    for line in lines {
        let started = Instant::now();
        let request: Request = match serde_json::from_str(&line?) {
            Ok(request) => request,
            Err(e) => {
                send(output, 0, started, Err(e.to_string()))?;
                continue;
            }
        };
        let result = match request.cmd {
            Command::Close => return send(output, request.id, started, Ok(Value::Null)),
            Command::Load { .. } | Command::LoadFrozen { .. } => {
                Err("close the current scene before loading another".into())
            }
            Command::View => Ok(session.view()),
            Command::Restart => session.restart().map(|()| session.view()),
            Command::Slots { task, limit, us } => {
                session.slots(task, &Budget::new(limit, us, started))
            }
            Command::Act {
                action,
                commit,
                improve,
                limit,
                us,
                revision,
                request_id,
            } if revision.is_none_or(|expected| expected == session.revision)
                && request_id.is_none_or(|expected| expected == session.request_id) =>
            {
                Ok(session.action(
                    &action,
                    commit,
                    improve,
                    &Budget::new(limit, us, started),
                    started,
                ))
            }
            Command::Act { .. } => Ok(
                json!({"status": "stale", "reason": "stale_revision", "ticks": session.ticks,
                "before": session.score(), "after": session.score()}),
            ),
            Command::Snapshot => Ok(json!(session.snapshot())),
            Command::Restore { state } => session.restore(state).map(|()| Value::Null),
            Command::JointBegin { seed } => {
                session.joint_begin(seed);
                Ok(Value::Null)
            }
            Command::JointMenu {
                repair,
                limit,
                us,
                deadline_ns,
            } => session.joint_menu(&Budget::absolute(limit, us, deadline_ns, started), repair),
            Command::JointExecute {
                revision,
                request_id,
                candidate,
                limit,
                us,
                deadline_ns,
            } if request_id == session.request_id => session.joint_execute(
                revision,
                candidate,
                &Budget::absolute(limit, us, deadline_ns, started),
            ),
            Command::JointExecute { .. } => {
                Ok(json!({"status": "stale", "reason": "stale_request", "ticks": session.ticks}))
            }
            Command::JointStats => session.joint_stats(),
            Command::SeedShift {
                version: expected,
                seed,
                spread,
                hints,
                us,
                deadline_ns,
            } if expected == version => session.seed_shift(
                seed,
                spread,
                hints,
                &Budget::absolute(None, us, deadline_ns, started),
            ),
            Command::SeedShift { .. } => {
                Err("latest execution version differs from shift seed".into())
            }
            Command::RepairTail {
                version: expected,
                seed,
                rebuild,
                capacity_first,
                limit,
                us,
                deadline_ns,
            } if expected == version => session.repair_tail(
                seed,
                &Budget::absolute(limit, us, deadline_ns, started),
                tail::RepairOptions {
                    rebuild,
                    capacity_first,
                },
            ),
            Command::RepairTail { .. } => {
                Err("latest execution version differs from snapshot".into())
            }
            Command::TailMenu {
                version: expected,
                max,
                us,
                deadline_ns,
            } if expected == version => {
                session.tail_menu(max, &Budget::absolute(None, us, deadline_ns, started))
            }
            Command::TailContext {
                version: expected,
                request_id,
                revision,
                serial,
            } if expected == version => session.tail_context(request_id, revision, serial),
            Command::TailExecute {
                version: expected,
                request_id,
                revision,
                serial,
                order,
                reorder_preparation,
                limit,
                us,
                deadline_ns,
            } if expected == version => session.tail_execute(
                request_id,
                revision,
                serial,
                &order,
                &Budget::absolute(limit, us, deadline_ns, started),
                reorder_preparation,
            ),
            Command::TailMenu { .. }
            | Command::TailContext { .. }
            | Command::TailExecute { .. } => {
                Err("latest execution version differs from tail snapshot".into())
            }
            Command::Finish { version } => session.finish(&version),
            Command::Verify {
                version: expected,
                routes,
                score,
            } if expected == version => {
                let solution = Solution { routes };
                let expected = match score {
                    Some(score) => Ok(unpacked(score)),
                    None => State::new(problem, &solution)
                        .map(|state| state.score())
                        .map_err(|err| err.to_string()),
                };
                expected.and_then(|score| verified(problem, &solution, score, version))
            }
            Command::Native {
                version: expected,
                seed,
                us,
                from_incumbent,
                start,
                deadline_ns,
                tuning,
            } if expected == version => {
                let working;
                let describe = start.is_some();
                let start_kind = start.unwrap_or(if from_incumbent {
                    NativeStart::Incumbent
                } else {
                    NativeStart::Original
                });
                let (label, start) = match start_kind {
                    NativeStart::Original => ("original", initial),
                    NativeStart::Incumbent => ("incumbent", session.incumbent_solution()),
                    NativeStart::Working => {
                        working = session.working_solution();
                        ("working", &working)
                    }
                };
                let proof = if describe {
                    State::new(problem, start)
                        .map(|state| packed(state.score()))
                        .map_err(|e| e.to_string())
                } else {
                    Ok([0; 3])
                };
                let remaining =
                    absolute_left(deadline_ns).map_or(us, |time| us.min(time.as_micros() as u64));
                proof.and_then(|score| native(problem, start, version, seed, remaining, tuning).map(|mut result| {
                    if describe {
                        result["handoff"] = json!({"source": label, "score": score, "routes": start.routes,
                            "unassigned": problem.tickets.len() - start.assigned_count()});
                    }
                    result
                }))
            }
            Command::Verify { .. } | Command::Native { .. } => {
                Err("latest execution version differs from snapshot".into())
            }
            Command::Rank { scores } => Ok(rank(scores)),
        };
        send(output, request.id, started, result)?;
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let mut lines = io::stdin().lock().lines();
    let mut output = io::stdout().lock();
    while let Some(line) = lines.next() {
        let started = Instant::now();
        match serde_json::from_str::<Request>(&line?) {
            Ok(Request {
                id,
                cmd: cmd @ (Command::Load { .. } | Command::LoadFrozen { .. }),
            }) => {
                let compiled = match cmd {
                    Command::Load { scene } => scene.compile(),
                    Command::LoadFrozen { version, request } => compile_frozen(version, &request),
                    _ => unreachable!("matched load command"),
                };
                match compiled {
                    Ok((version, problem, initial)) => serve_scene(
                        &mut lines,
                        &mut output,
                        &problem,
                        &version,
                        &initial,
                        id,
                        started,
                    )?,
                    Err(error) => send(&mut output, id, started, Err(error))?,
                }
            }
            Ok(Request {
                id,
                cmd: Command::Rank { scores },
            }) => send(&mut output, id, started, Ok(rank(scores)))?,
            Ok(request) => send(
                &mut output,
                request.id,
                started,
                Err("load a scene first".into()),
            )?,
            Err(e) => send(&mut output, 0, started, Err(e.to_string()))?,
        }
    }
    Ok(())
}
