use nalgebra::{DMatrix, SMatrix, SVector};

use super::{Constraint, ConstraintKind, Data, Model, elliptic};

mod noslip;

impl Data {
    pub(super) fn solve_pgs(
        &mut self,
        model: &Model,
        bare_mass: Option<&DMatrix<f64>>,
    ) -> Result<(), String> {
        let count = self.constraints.len();
        let rhs = self.dual_rhs(&self.acceleration);
        let mut matrix = self.delassus();
        for i in 0..count {
            matrix[(i, i)] += self.constraints[i].inverse_regularizer.recip();
        }
        self.dual_force.resize(count, 0.);
        if model.warmstart_enabled {
            read_primal_forces(
                &self.constraints,
                &self.rows,
                &self.warmstart,
                &mut self.dual_force,
            );
            let cost: f64 = (0..count)
                .map(|i| {
                    self.dual_force[i] * (rhs[i] + 0.5 * product(&matrix, i, &self.dual_force))
                })
                .sum();
            if cost > 0. {
                self.dual_force.fill(0.);
            }
        }
        for (index, island) in self.constraint_islands(model).into_iter().enumerate() {
            let physical_mass = bare_mass.unwrap_or(&self.mass);
            let trace = island
                .dofs
                .iter()
                .map(|&i| physical_mass[(i, i)])
                .sum::<f64>();
            let stats = if index < 20 {
                let nonzeros = if super::uses_dense_jacobian(model) {
                    island.rows.len().pow(2)
                } else {
                    island
                        .rows
                        .iter()
                        .map(|&i| {
                            island
                                .rows
                                .iter()
                                .filter(|&&j| matrix[(i, j)] != 0.)
                                .count()
                        })
                        .sum()
                };
                self.solver_stats.push(crate::SolverStats {
                    nonzeros,
                    ..Default::default()
                });
                self.solver_stats.last_mut()
            } else {
                None
            };
            sweep(
                stats,
                trace.max(1e-15),
                &self.constraints,
                &matrix,
                &rhs,
                &mut self.dual_force,
                island.rows,
                model.iterations,
                model.tolerance * trace.max(1e-15),
            );
        }

        if model.noslip_iterations > 0 {
            self.noslip_sweeps(model, bare_mass, &matrix, &rhs);
        }
        self.map_dual_force();
        self.add_factored_dual_update();
        Ok(())
    }

    pub(super) fn solve_noslip(
        &mut self,
        model: &Model,
        bare_mass: Option<&DMatrix<f64>>,
        smooth: &[f64],
    ) -> Result<(), String> {
        // The dual pass starts from the force found by the primal solver.
        self.store_primal_forces();
        if let Some(bare_mass) = bare_mass {
            // With discrete integration, the dual pass uses the backbone
            // Delassus operator even when the primal metric includes couplings.
            let dofs: Vec<_> = (0..self.qvel.len()).collect();
            self.factor_cg_mass(&dofs, Some(bare_mass), true)?;
        } else {
            self.factor.copy_from(&self.mass);
            self.inertia_factor
                .factor_mass(&mut self.factor, &self.mass, false)?;
        }
        let mut noslip_metric = self.mass.clone();
        if let Some(bare_mass) = bare_mass {
            noslip_metric.copy_from(bare_mass);
            for dof in 0..self.qvel.len() {
                noslip_metric[(dof, dof)] = self.discrete_qh_diagonal(dof);
            }
        }
        let (matrix, _whitened, _factor) = self.noslip_delassus(model, &noslip_metric);
        #[cfg(test)]
        {
            let count = matrix.nrows();
            self.noslip_delassus_trace.clear();
            self.noslip_whitened_trace = _whitened;
            self.noslip_factor_trace = _factor;
            for row in 0..count {
                for column in 0..count {
                    self.noslip_delassus_trace.push(matrix[(row, column)]);
                }
            }
        }
        let rhs = self.dual_rhs(smooth);
        #[cfg(test)]
        self.noslip_rhs_trace.clone_from(&rhs);
        // `noslip_delassus` returns J M^-1 J^T. The upstream residual path
        // first forms AR = J M^-1 J^T + R, then subtracts R after its dot
        // product. Retain that operation order in `noslip_sweeps`.
        let mut regularized_matrix = matrix.clone();
        for (index, constraint) in self.constraints.iter().enumerate() {
            regularized_matrix[(index, index)] += constraint.regularizer;
        }
        self.noslip_sweeps(model, bare_mass, &regularized_matrix, &rhs);
        self.map_dual_force();
        #[cfg(test)]
        self.generalized_constraint_force_trace
            .copy_from_slice(&self.candidate);
        if let Some(bare_mass) = bare_mass
            && self.has_discrete_cg_couplings(model)
        {
            self.solve_effective_pcg(model, bare_mass, self.candidate.clone(), false)?;
            for (acceleration, &unconstrained) in self.acceleration.iter_mut().zip(smooth) {
                *acceleration += unconstrained;
            }
        } else {
            self.acceleration.copy_from_slice(smooth);
            self.add_factored_dual_update();
        }
        Ok(())
    }

    pub(super) fn store_primal_forces(&mut self) {
        self.dual_force.resize(self.constraints.len(), 0.);
        read_primal_forces_sparse(
            &self.constraints,
            &self.rows,
            &self.constraint_columns,
            &self.acceleration,
            &mut self.dual_force,
        );
    }

    fn dual_rhs(&self, smooth: &[f64]) -> Vec<f64> {
        self.rows
            .chunks_exact(smooth.len())
            .zip(&self.constraints)
            .enumerate()
            .map(|(index, (row, constraint))| {
                let product = self.constraint_columns.get(index).map_or_else(
                    || super::mujoco_dot(row, smooth),
                    |columns| super::mujoco_sparse_dot(columns.iter().copied(), row, smooth),
                );
                product - constraint.acceleration
            })
            .collect()
    }

    fn delassus(&self) -> DMatrix<f64> {
        let n = self.qvel.len();
        let count = self.constraints.len();
        // Whiten Jacobian rows against the factored mass. Their Gram matrix
        // is the Delassus operator J M^-1 Jᵀ.
        let mut whitened = self.rows.clone();
        for row in whitened.chunks_exact_mut(n) {
            self.inertia_factor.forward(&self.factor, row);
        }
        let mut matrix = DMatrix::zeros(count, count);
        for (i, row) in whitened.chunks_exact(n).enumerate() {
            for (j, column) in whitened[..i * n].chunks_exact(n).enumerate() {
                let entry = super::mujoco_dot(row, column);
                matrix[(i, j)] = entry;
                matrix[(j, i)] = entry;
            }
            matrix[(i, i)] = super::mujoco_dot(row, row);
        }
        matrix
    }

    fn noslip_delassus(
        &self,
        model: &Model,
        metric: &DMatrix<f64>,
    ) -> (DMatrix<f64>, Vec<f64>, Vec<f64>) {
        let nv = self.qvel.len();
        let count = self.constraints.len();
        if nv == 0 || count == 0 {
            return (DMatrix::zeros(count, count), Vec::new(), Vec::new());
        }

        // MuJoCo forms efc_Y with mj_solveM2: first apply L^-T, then D^-1/2
        // from its sparse LDL factor. Using the smooth solver's Cholesky
        // whitening is algebraically equivalent, but changes the last bits
        // that NoSlip's ill-conditioned contact QCQPs can amplify.
        let (row_adr, row_columns, qld, inverse_diagonal) = super::reference_ldlt(metric, model);
        let factor = qld.iter().copied().chain(inverse_diagonal).collect();
        let mut whitened = self.rows.clone();
        for row in whitened.chunks_exact_mut(nv) {
            for i in (0..nv).rev() {
                let value = row[i];
                if value == 0. {
                    continue;
                }
                let start = row_adr[i];
                let end = row_adr[i + 1] - 1;
                for address in start..end {
                    row[row_columns[address]] -= qld[address] * value;
                }
            }
            for i in 0..nv {
                let diagonal = qld[row_adr[i + 1] - 1];
                row[i] *= 1. / diagonal.sqrt();
            }
        }

        // Match mju_sqrMatTD's reduction order: accumulate one mass-coordinate
        // at a time into the lower triangle, then mirror it.
        let mut matrix = DMatrix::zeros(count, count);
        for k in 0..nv {
            for row in 0..count {
                let value = whitened[row * nv + k];
                if value == 0. {
                    continue;
                }
                for column in 0..=row {
                    matrix[(row, column)] += value * whitened[column * nv + k];
                }
            }
        }
        for row in 0..count {
            for column in 0..row {
                matrix[(column, row)] = matrix[(row, column)];
            }
        }
        (matrix, whitened, factor)
    }

    fn map_dual_force(&mut self) {
        let n = self.qvel.len();
        self.candidate.fill(0.);
        for (row, &force) in self.rows.chunks_exact(n).zip(&self.dual_force) {
            for (joint_force, &entry) in self.candidate.iter_mut().zip(row) {
                *joint_force += entry * force;
            }
        }
    }

    fn add_factored_dual_update(&mut self) {
        self.inertia_factor.solve(&self.factor, &mut self.candidate);
        for (acceleration, &update) in self.acceleration.iter_mut().zip(&self.candidate) {
            *acceleration += update;
        }
    }
}

pub(super) fn read_primal_forces(
    constraints: &[Constraint],
    jacobian: &[f64],
    acceleration: &[f64],
    force: &mut [f64],
) {
    let n = acceleration.len();
    for block in blocks(constraints) {
        let rows = &jacobian[block.start * n..block.end * n];
        if block.len() == 1 {
            let constraint = constraints[block.start];
            let residual = super::mujoco_dot(rows, acceleration) - constraint.acceleration;
            force[block.start] = -constraint.derivatives(residual).0;
        } else {
            let cone = elliptic::evaluate_block(&constraints[block.clone()], rows, acceleration);
            for (force, &gradient) in force[block].iter_mut().zip(cone.gradient.iter()) {
                *force = -gradient;
            }
        }
    }
}

fn read_primal_forces_sparse(
    constraints: &[Constraint],
    jacobian: &[f64],
    columns: &[Vec<usize>],
    acceleration: &[f64],
    force: &mut [f64],
) {
    let n = acceleration.len();
    for block in blocks(constraints) {
        if block.len() == 1 {
            let constraint = constraints[block.start];
            let row = &jacobian[block.start * n..(block.start + 1) * n];
            let product = columns.get(block.start).map_or_else(
                || super::mujoco_dot(row, acceleration),
                |columns| super::mujoco_sparse_dot(columns.iter().copied(), row, acceleration),
            );
            let residual = product - constraint.acceleration;
            force[block.start] = -constraint.derivatives(residual).0;
        } else {
            let residuals = constraints[block.clone()]
                .iter()
                .zip(jacobian[block.start * n..block.end * n].chunks_exact(n))
                .enumerate()
                .map(|(offset, (&constraint, row))| {
                    let index = block.start + offset;
                    let product = columns.get(index).map_or_else(
                        || super::mujoco_dot(row, acceleration),
                        |columns| {
                            super::mujoco_sparse_dot(columns.iter().copied(), row, acceleration)
                        },
                    );
                    product - constraint.acceleration
                })
                .collect::<Vec<_>>();
            read_elliptic_primal_force(&constraints[block.clone()], &residuals, &mut force[block]);
        }
    }
}

fn read_elliptic_primal_force(constraints: &[Constraint], residual: &[f64], force: &mut [f64]) {
    let ConstraintKind::EllipticContact { dimension, mu } = constraints[0].kind else {
        unreachable!("elliptic force block starts with its normal row");
    };
    let normal_scaled = residual[0] * mu;
    let mut tangent = [0.; 5];
    let mut friction = [0.; 5];
    for j in 1..dimension {
        let ConstraintKind::EllipticFriction(coefficient) = constraints[j].kind else {
            unreachable!("elliptic force block has a non-friction tangent row");
        };
        friction[j - 1] = coefficient;
        tangent[j - 1] = residual[j] * coefficient;
    }
    let tangent = &tangent[..dimension - 1];
    let tangent_norm = super::mujoco_dot(tangent, tangent).sqrt();
    if normal_scaled >= mu * tangent_norm || (tangent_norm <= 0. && normal_scaled >= 0.) {
        force[..dimension].fill(0.);
    } else if mu * normal_scaled + tangent_norm <= 0. || (tangent_norm <= 0. && normal_scaled < 0.)
    {
        for (force, (&constraint, &residual)) in force[..dimension]
            .iter_mut()
            .zip(constraints.iter().zip(residual))
        {
            *force = -constraint.inverse_regularizer * residual;
        }
    } else {
        let inverse_regularizer = constraints[0].inverse_regularizer;
        let dm = inverse_regularizer / (mu * mu * (1. + mu * mu));
        let normal_minus_tangent = normal_scaled - mu * tangent_norm;
        force[0] = -dm * normal_minus_tangent * mu;
        for j in 1..dimension {
            let tangent_unit = tangent[j - 1] / tangent_norm;
            force[j] = -force[0] * tangent_unit * friction[j - 1];
        }
    }
}

fn blocks(constraints: &[Constraint]) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
    let mut i = 0;
    std::iter::from_fn(move || {
        let row = constraints.get(i)?;
        let block = i..i + row.block_len();
        i = block.end;
        Some(block)
    })
}

fn product(matrix: &DMatrix<f64>, i: usize, force: &[f64]) -> f64 {
    let mut lanes = [0.; 4];
    let columns = matrix.ncols().min(force.len());
    let mut column = 0;
    while column + 4 <= columns {
        for lane in 0..4 {
            // Keep zero-valued entries in the reduction. MuJoCo's dense
            // mju_dot assigns lanes by column index; compacting zeros changes
            // the reduction order for sparse-looking rows in a dense matrix.
            lanes[lane] += matrix[(i, column + lane)] * force[column + lane];
        }
        column += 4;
    }
    let mut result = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
    for column in column..columns {
        result += matrix[(i, column)] * force[column];
    }
    result
}

fn sweep(
    stats: Option<&mut crate::SolverStats>,
    trace: f64,
    constraints: &[Constraint],
    matrix: &DMatrix<f64>,
    rhs: &[f64],
    force: &mut [f64],
    mut rows: Vec<usize>,
    iterations: u32,
    tolerance: f64,
) {
    // MuJoCo numbers equalities, friction loss, and limits before contacts.
    rows.sort_by_key(|&i| match constraints[i].kind {
        ConstraintKind::Equality => 0,
        ConstraintKind::FrictionLoss(_) => 1,
        ConstraintKind::Limit => 2,
        _ => 3,
    });
    let mut order = Vec::new();
    let mut i = 0;
    while i < rows.len() {
        let row = rows[i];
        order.push(row);
        i += constraints[row].block_len();
    }

    let mut stats = super::stats::DualStats::new(stats, constraints, &rows, force);
    let mut rng = 1_u64; // PCG32 state after the fixed seed is advanced once.
    let mut momentum_steps = 0_u32;
    let mut previous: Vec<_> = rows.iter().map(|&row| force[row]).collect();
    let mut extrapolated = previous.clone();
    for iteration in 0..iterations {
        if momentum_steps > 1 {
            let beta = f64::from(momentum_steps - 1) / (f64::from(momentum_steps) + 2.);
            for (&row, old) in rows.iter().zip(&mut previous) {
                let current = force[row];
                force[row] += beta * (current - *old);
                *old = current;
            }
            for &i in &order {
                let constraint = constraints[i];
                let dim = constraint.block_len();
                if dim == 1 {
                    force[i] = project_scalar(constraint.kind, force[i]);
                } else {
                    let block = &mut force[i..i + dim];
                    if block[0] < 0. {
                        block.fill(0.);
                    } else {
                        let normal = block[0];
                        project_friction(
                            &mut block[1..],
                            &constraints[i + 1..i + dim],
                            normal,
                            false,
                        );
                    }
                }
            }
        } else {
            for (&row, old) in rows.iter().zip(&mut previous) {
                *old = force[row];
            }
        }
        for (&row, saved) in rows.iter().zip(&mut extrapolated) {
            *saved = force[row];
        }

        for i in (1..order.len()).rev() {
            let old = rng;
            rng = old.wrapping_mul(6364136223846793005).wrapping_add(1);
            let random = (((old >> 18) ^ old) >> 27) as u32;
            order.swap(
                i,
                random.rotate_right((old >> 59) as u32) as usize % (i + 1),
            );
        }
        let mut improvement = 0.;
        for &i in &order {
            let constraint = constraints[i];
            let dim = constraint.block_len();
            if dim == 1 {
                let residual = rhs[i] + product(matrix, i, force);
                let next = project_scalar(constraint.kind, force[i] - residual / matrix[(i, i)]);
                let delta = next - force[i];
                let cost = delta * (residual + 0.5 * matrix[(i, i)] * delta);
                if cost <= 1e-10 {
                    force[i] = next;
                    improvement -= cost;
                }
            } else {
                let residual = elliptic::ConeVector::from_fn(|j, _| {
                    if j < dim {
                        rhs[i + j] + product(matrix, i + j, force)
                    } else {
                        0.
                    }
                });
                let local = elliptic::ConeMatrix::from_fn(|r, c| {
                    if r < dim && c < dim {
                        matrix[(i + r, i + c)]
                    } else {
                        0.
                    }
                });
                let block = &mut force[i..i + dim];
                let old = elliptic::ConeVector::from_fn(|j, _| block.get(j).copied().unwrap_or(0.));
                solve_contact_block(block, &constraints[i + 1..i + dim], &residual, &local, &old);
                let delta = elliptic::ConeVector::from_fn(|j, _| {
                    block.get(j).copied().unwrap_or(0.) - old[j]
                });
                let cost = delta.dot(&(residual + 0.5 * local * delta));
                if cost > 1e-10 {
                    block.copy_from_slice(&old.as_slice()[..dim]);
                } else {
                    improvement -= cost;
                }
            }
        }
        stats.record(constraints, &rows, force, improvement / trace);
        let correction: f64 = rows
            .iter()
            .zip(&extrapolated)
            .zip(&previous)
            .map(|((&row, &mid), &old)| (force[row] - mid) * (mid - old))
            .sum();
        if iteration > 0 && correction < 0. {
            momentum_steps = 0;
        } else {
            momentum_steps += 1;
        }
        if improvement < tolerance {
            break;
        }
    }
}

fn project_scalar(kind: ConstraintKind, force: f64) -> f64 {
    match kind {
        ConstraintKind::Equality => force,
        ConstraintKind::FrictionLoss(limit) if force < -limit => -limit,
        ConstraintKind::FrictionLoss(limit) if force > limit => limit,
        ConstraintKind::FrictionLoss(_) => force,
        _ => force.max(0.),
    }
}

fn friction_coefficient(constraint: &Constraint) -> f64 {
    let ConstraintKind::EllipticFriction(coefficient) = constraint.kind else {
        unreachable!("elliptic friction row");
    };
    coefficient
}

fn project_friction(force: &mut [f64], rows: &[Constraint], normal: f64, boundary: bool) {
    // Match MuJoCo's projectEllipsoid accumulation and scale order. Squaring
    // the force and friction separately can round differently from (f / mu)^2
    // near a friction boundary, where the NoSlip pass is sensitive to ulps.
    let mut length_squared = 0.;
    for (&friction, row) in force.iter().zip(rows) {
        let coefficient = friction_coefficient(row);
        length_squared += friction * friction / (coefficient * coefficient);
    }
    let normal_squared = normal * normal;
    if boundary || length_squared > normal_squared {
        let scale = (normal_squared / length_squared.max(1e-15)).sqrt();
        force.iter_mut().for_each(|f| *f *= scale);
    }
}

fn solve_contact_block(
    force: &mut [f64],
    friction_rows: &[Constraint],
    residual: &elliptic::ConeVector,
    matrix: &elliptic::ConeMatrix,
    old: &elliptic::ConeVector,
) {
    if old[0] < 1e-15 {
        force[0] = (old[0] - residual[0] / matrix[(0, 0)]).max(0.);
    } else {
        let curvature = old.dot(&(matrix * old));
        if curvature >= 1e-15 {
            let alpha = (-old.dot(residual) / curvature).max(-1.);
            force[0] += alpha * old[0];
        }
    }
    solve_friction(force, friction_rows, residual, matrix, old);
}

fn solve_friction(
    force: &mut [f64],
    friction_rows: &[Constraint],
    residual: &elliptic::ConeVector,
    matrix: &elliptic::ConeMatrix,
    old: &elliptic::ConeVector,
) {
    if force[0] < 1e-15 {
        force[1..].fill(0.);
        return;
    }
    // With the normal fixed, transform the friction ellipsoid to a ball
    // and solve its quadratic subproblem by iterating on the multiplier.
    let n = friction_rows.len();
    let mu =
        SVector::<f64, 5>::from_fn(|i, _| friction_rows.get(i).map_or(0., friction_coefficient));
    let bias = SVector::<f64, 5>::from_fn(|i, _| {
        if i >= n {
            return 0.;
        }
        let previous = (1..=n).map(|j| matrix[(i + 1, j)] * old[j]).sum::<f64>();
        mu[i] * (residual[i + 1] - previous + matrix[(i + 1, 0)] * (force[0] - old[0]))
    });
    let scaled = SMatrix::<f64, 5, 5>::from_fn(|i, j| {
        if i < n && j < n {
            mu[i] * mu[j] * matrix[(i + 1, j + 1)]
        } else {
            f64::from(i == j)
        }
    });
    let mut multiplier = 0.;
    let mut solution = SVector::<f64, 5>::zeros();
    for _ in 0..20 {
        let mut penalized = scaled;
        for i in 0..n {
            penalized[(i, i)] += multiplier;
        }
        let Some(factor) = penalized.cholesky() else {
            force[1..].fill(0.);
            return;
        };
        if (n <= 3 && factor.determinant() < 1e-10)
            || (n > 3
                && factor
                    .l_dirty()
                    .diagonal()
                    .iter()
                    .any(|&pivot| pivot * pivot < 1e-10))
        {
            force[1..].fill(0.);
            return;
        }
        solution = factor.solve(&-bias);
        let error = solution.norm_squared() - force[0] * force[0];
        if error < 1e-10 {
            break;
        }
        let delta = error / (2. * solution.dot(&factor.solve(&solution)));
        if delta < 1e-10 {
            break;
        }
        multiplier += delta;
    }
    let normal = force[0];
    force[1..].copy_from_slice(&solution.component_mul(&mu).as_slice()[..n]);
    if multiplier != 0. {
        project_friction(&mut force[1..], friction_rows, normal, true);
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::DMatrix;

    use super::product;

    #[test]
    fn dense_noslip_product_preserves_zero_positions_in_four_lane_reduction() {
        let row = [
            0., 2., 0., -3., 5., 0., 7., 11., 0., 13., 17., 0., -19., 23., 0., 29., 31.,
        ];
        let force = [
            3., -2., 7., 5., -11., 13., 17., -19., 23., 29., -31., 37., 41., -43., 47., 53., -59.,
        ];
        let matrix = DMatrix::from_row_slice(1, row.len(), &row);
        let expected = super::super::mujoco_dot(&row, &force);
        assert_eq!(product(&matrix, 0, &force), expected);
    }
}
