use nalgebra::{DMatrix, SMatrix, SVector};

use super::{Constraint, ConstraintKind, Data, Model, dot, elliptic, factor, solve_factored};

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
        for island in self.constraint_islands(model) {
            let physical_mass = bare_mass.unwrap_or(&self.mass);
            let trace = island
                .dofs
                .iter()
                .map(|&i| physical_mass[(i, i)])
                .sum::<f64>();
            sweep(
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
            for i in 0..count {
                matrix[(i, i)] -= self.constraints[i].inverse_regularizer.recip();
            }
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
            self.factor_cg_mass(&dofs, Some(bare_mass), false)?;
        } else {
            self.factor.copy_from(&self.mass);
            factor(&mut self.factor)?;
        }
        let matrix = self.delassus();
        let rhs = self.dual_rhs(smooth);
        self.noslip_sweeps(model, bare_mass, &matrix, &rhs);
        self.map_dual_force();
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
        read_primal_forces(
            &self.constraints,
            &self.rows,
            &self.acceleration,
            &mut self.dual_force,
        );
    }

    fn dual_rhs(&self, smooth: &[f64]) -> Vec<f64> {
        self.rows
            .chunks_exact(smooth.len())
            .zip(&self.constraints)
            .map(|(row, constraint)| dot(row, smooth) - constraint.acceleration)
            .collect()
    }

    fn delassus(&self) -> DMatrix<f64> {
        let n = self.qvel.len();
        let count = self.constraints.len();
        // Whiten Jacobian rows against the factored mass. Their Gram matrix
        // is the Delassus operator J M^-1 Jᵀ.
        let mut whitened = self.rows.clone();
        for row in whitened.chunks_exact_mut(n) {
            for i in 0..n {
                let correction = (0..i).map(|j| self.factor[(i, j)] * row[j]).sum::<f64>();
                row[i] = (row[i] - correction) / self.factor[(i, i)];
            }
        }
        let mut matrix = DMatrix::zeros(count, count);
        for (i, row) in whitened.chunks_exact(n).enumerate() {
            for (j, column) in whitened[..i * n].chunks_exact(n).enumerate() {
                let entry = dot(row, column);
                matrix[(i, j)] = entry;
                matrix[(j, i)] = entry;
            }
            matrix[(i, i)] = dot(row, row);
        }
        matrix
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
        solve_factored(&self.factor, &mut self.candidate);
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
            let residual = dot(rows, acceleration) - constraint.acceleration;
            force[block.start] = -constraint.derivatives(residual).0;
        } else {
            let cone = elliptic::evaluate_block(&constraints[block.clone()], rows, acceleration);
            for (force, &gradient) in force[block].iter_mut().zip(cone.gradient.iter()) {
                *force = -gradient;
            }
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
    force
        .iter()
        .enumerate()
        .map(|(j, &f)| matrix[(i, j)] * f)
        .sum()
}

fn sweep(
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
        ConstraintKind::FrictionLoss(limit) => force.clamp(-limit, limit),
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
    let length_squared: f64 = force
        .iter()
        .zip(rows)
        .map(|(&f, row)| (f / friction_coefficient(row)).powi(2))
        .sum();
    if boundary || length_squared > normal * normal {
        let scale = normal / length_squared.max(1e-15).sqrt();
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
