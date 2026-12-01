//! Capacity-first enumeration of one- and two-group displacements.

use super::{Completion, Routes};
use vrp_core::TicketKind;

const PAIR_FITS: usize = 6_000;
const MAX_MISSING: usize = 6;

struct Loads {
    members: Vec<Vec<u32>>,
    group: Vec<Vec<i64>>,
    occupied: Vec<Vec<i64>>,
    present: Vec<usize>,
    usable: Vec<bool>,
}

impl Loads {
    fn new(search: &Completion<'_, '_>, routes: &Routes) -> Self {
        let p = search.p;
        let top = search.topology;
        let mut present = vec![0; top.groups.len()];
        let mut members = vec![Vec::new(); routes.len()];
        let mut usable = vec![true; routes.len()];
        let mut occupied = vec![vec![0; p.dims]; routes.len()];
        for (a, route) in routes.iter().enumerate() {
            for &t in route {
                let g = top.group_of[t as usize];
                present[g as usize] += 1;
                usable[a] &= search.supported[g as usize];
                members[a].push(g);
                if p.tickets[t as usize].kind == TicketKind::Delivery {
                    for (total, demand) in occupied[a].iter_mut().zip(p.demand(t)) {
                        *total += demand;
                    }
                }
            }
            members[a].sort_unstable();
            usable[a] &= members[a]
                .chunk_by(|a, b| a == b)
                .all(|jobs| jobs.len() == top.groups[jobs[0] as usize].len());
            members[a].dedup();
        }
        let group = top
            .groups
            .iter()
            .map(|jobs| {
                let mut load = vec![0; p.dims];
                for &t in jobs
                    .iter()
                    .filter(|&&t| p.tickets[t as usize].kind == TicketKind::Delivery)
                {
                    for (total, demand) in load.iter_mut().zip(p.demand(t)) {
                        *total += demand;
                    }
                }
                load
            })
            .collect();
        Self {
            members,
            group,
            occupied,
            present,
            usable,
        }
    }

    fn fits(&self, search: &Completion<'_, '_>, agent: u32, add: &[u32], remove: &[u32]) -> bool {
        self.usable[agent as usize]
            && search.p.limit(agent).iter().enumerate().all(|(d, &limit)| {
                let added: i64 = add.iter().map(|&g| self.group[g as usize][d]).sum();
                let removed: i64 = remove.iter().map(|&g| self.group[g as usize][d]).sum();
                self.occupied[agent as usize][d] + added - removed <= limit
            })
    }

    fn trial(
        &self,
        search: &mut Completion<'_, '_>,
        routes: &Routes,
        changes: &[Membership<'_>],
    ) -> Option<Routes> {
        search.stats.capacity_candidates += 1;
        let mut edits = Vec::with_capacity(changes.len());
        for change in changes {
            let jobs = self.members[change.agent as usize]
                .iter()
                .copied()
                .filter(|g| !change.remove.contains(g))
                .chain(change.add.iter().copied())
                .flat_map(|g| search.topology.groups[g as usize].iter().copied())
                .collect();
            edits.push((change.agent, search.fit(change.agent, jobs)?));
        }
        let mut result = routes.clone();
        for (agent, stops) in edits {
            result[agent as usize] = stops;
        }
        Some(result)
    }
}

#[derive(Clone, Copy)]
struct Membership<'a> {
    agent: u32,
    add: &'a [u32],
    remove: &'a [u32],
}

pub(super) fn propose(search: &mut Completion<'_, '_>, routes: &Routes) -> Option<Routes> {
    let loads = Loads::new(search, routes);
    let pending: Vec<_> = (0..loads.present.len() as u32)
        .filter(|&g| loads.present[g as usize] == 0 && !search.owners[g as usize].is_empty())
        .collect();
    if pending.len() > MAX_MISSING {
        return None;
    }
    search.remaining = PAIR_FITS;
    for g in pending {
        for a in search.owners[g as usize].clone() {
            if loads.fits(search, a, &[g], &[])
                && let Some(orders) = loads.trial(
                    search,
                    routes,
                    &[Membership {
                        agent: a,
                        add: &[g],
                        remove: &[],
                    }],
                )
            {
                return Some(orders);
            }
            for &x in &loads.members[a as usize] {
                if search.remaining == 0 || search.budget.exhausted(search.ticks) {
                    return None;
                }
                if !loads.fits(search, a, &[g], &[x]) {
                    continue;
                }
                let first = Membership {
                    agent: a,
                    add: &[g],
                    remove: &[x],
                };
                for b in search.owners[x as usize].clone() {
                    if b == a || !loads.usable[b as usize] {
                        continue;
                    }
                    if loads.fits(search, b, &[x], &[])
                        && let Some(orders) = loads.trial(
                            search,
                            routes,
                            &[
                                first,
                                Membership {
                                    agent: b,
                                    add: &[x],
                                    remove: &[],
                                },
                            ],
                        )
                    {
                        return Some(orders);
                    }
                    for &y in &loads.members[b as usize] {
                        if !loads.fits(search, b, &[x], &[y]) {
                            continue;
                        }
                        let second = Membership {
                            agent: b,
                            add: &[x],
                            remove: &[y],
                        };
                        for c in search.owners[y as usize].clone() {
                            if search.remaining == 0 || search.budget.exhausted(search.ticks) {
                                return None;
                            }
                            if c == b {
                                continue;
                            }
                            let first_both = Membership {
                                agent: a,
                                add: &[g, y],
                                remove: &[x],
                            };
                            let third = Membership {
                                agent: c,
                                add: &[y],
                                remove: &[],
                            };
                            let orders = if c == a {
                                if !loads.fits(search, a, first_both.add, first_both.remove) {
                                    continue;
                                }
                                loads.trial(search, routes, &[first_both, second])
                            } else {
                                if !loads.fits(search, c, third.add, third.remove) {
                                    continue;
                                }
                                loads.trial(search, routes, &[first, second, third])
                            };
                            if orders.is_some() {
                                return orders;
                            }
                        }
                    }
                }
            }
        }
    }
    None
}
