//! Bounded per-island convergence records shared by the primal and dual solvers.
use super::{Constraint, ConstraintKind, Data, Solver, elliptic, islands::Island};
use crate::{ConstraintState, SolverIteration, SolverStats};
use ConstraintState::*;

impl SolverStats {
    fn next(&mut self) -> bool {
        self.iterations += 1;
        self.iterations <= 200
    }
}

impl Data {
    pub(crate) fn solver_stats(&self) -> Vec<SolverStats> {
        self.solver_stats.iter().take(20).cloned().collect()
    }

    pub(super) fn record_primal_step(
        &mut self,
        island: &Island,
        solver: Solver,
        scale: f64,
        mut stat: SolverIteration,
    ) {
        if self.solver_stats.len() > 20 || !self.solver_stats.last_mut().unwrap().next() {
            return;
        }
        let mut gradient: Vec<_> = island
            .dofs
            .iter()
            .map(|&d| self.primal_momentum[d] - self.smooth_force[d])
            .collect();
        let mut i = 0;
        while i < island.rows.len() {
            let (row, old, _) = self.line_rows[i];
            let dim = row.block_len();
            let (before, after, derivatives) = if dim > 1 {
                let old = elliptic::evaluate(
                    self.line_rows[i..i + dim]
                        .iter()
                        .map(|&(row, x, _)| (row, x)),
                );
                let new = elliptic::evaluate(
                    island.rows[i..i + dim]
                        .iter()
                        .map(|&id| (self.constraints[id], self.primal_jaref[id])),
                );
                (old.state, new.state, new.gradient)
            } else {
                let new = self.primal_jaref[island.rows[i]];
                let mut derivatives = elliptic::ConeVector::zeros();
                derivatives[0] = row.derivatives(new).0;
                (row.scalar_state(old), row.scalar_state(new), derivatives)
            };
            if after != Satisfied {
                stat.active += dim;
            }
            if solver == Solver::Newton && after == Cone {
                stat.updates += dim;
            }
            if before != after {
                stat.changes += dim;
                if solver == Solver::Newton && (before == Quadratic || after == Quadratic) {
                    stat.updates += dim;
                }
            }
            for k in 0..dim {
                // The island Jacobian holds this row's in-island columns in
                // `constraint_columns` order.
                let jacobian = &self.island_jacobian;
                for (&j, &value) in jacobian
                    .row_columns(i + k)
                    .iter()
                    .zip(jacobian.row_values(i + k))
                {
                    gradient[j] += derivatives[k] * value;
                }
            }
            i += dim;
        }
        stat.gradient = scale * super::mujoco_dot(&gradient, &gradient).sqrt();
        self.solver_stats.last_mut().unwrap().history.push(stat);
    }
}

pub(super) struct DualStats<'a> {
    stats: Option<&'a mut SolverStats>,
    states: Vec<ConstraintState>,
}
impl<'a> DualStats<'a> {
    pub(super) fn new(
        stats: Option<&'a mut SolverStats>,
        constraints: &[Constraint],
        rows: &[usize],
        force: &[f64],
    ) -> Self {
        let len = if stats.is_some() { rows.len() } else { 0 };
        let mut result = Self {
            stats,
            states: vec![Satisfied; len],
        };
        if result.stats.is_some() {
            result.update(constraints, rows, force);
        }
        result
    }
    pub(super) fn record(
        &mut self,
        constraints: &[Constraint],
        rows: &[usize],
        force: &[f64],
        improvement: f64,
    ) {
        let Some(stats) = self.stats.as_deref_mut() else {
            return;
        };
        if !stats.next() {
            return;
        }
        let (active, changes) = self.update(constraints, rows, force);
        self.stats
            .as_deref_mut()
            .unwrap()
            .history
            .push(SolverIteration {
                improvement,
                active,
                changes,
                ..Default::default()
            });
    }
    fn update(
        &mut self,
        constraints: &[Constraint],
        rows: &[usize],
        force: &[f64],
    ) -> (usize, usize) {
        let (mut active, mut changes, mut i) = (0, 0, 0);
        while i < rows.len() {
            let id = rows[i];
            let dim = constraints[id].block_len();
            let state = match constraints[id].kind {
                ConstraintKind::Equality => Quadratic,
                ConstraintKind::FrictionLoss(limit) if force[id] <= -limit => LinearPositive,
                ConstraintKind::FrictionLoss(limit) if force[id] >= limit => LinearNegative,
                ConstraintKind::FrictionLoss(_) => Quadratic,
                ConstraintKind::EllipticContact { mu, .. } => {
                    let n = force[id] / mu;
                    let t = (id + 1..id + dim)
                        .map(|j| {
                            let ConstraintKind::EllipticFriction(friction) = constraints[j].kind
                            else {
                                unreachable!()
                            };
                            (force[j] / friction).powi(2)
                        })
                        .sum::<f64>()
                        .sqrt();
                    if mu * n >= t {
                        Satisfied
                    } else if n + mu * t <= 0. {
                        Quadratic
                    } else {
                        Cone
                    }
                }
                _ if force[id] > 0. => Quadratic,
                _ => Satisfied,
            };
            if state != Satisfied {
                active += dim;
            }
            if self.states[i] != state {
                changes += dim;
                self.states[i] = state;
            }
            i += dim;
        }
        (active, changes)
    }
}
