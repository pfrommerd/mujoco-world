use nalgebra::DMatrix;

use super::{Constraint, ConstraintKind, Data, Model, elliptic, product, solve_friction};

impl Data {
    pub(super) fn noslip_sweeps(
        &mut self,
        model: &Model,
        bare_mass: Option<&DMatrix<f64>>,
        delassus: &DMatrix<f64>,
        rhs: &[f64],
    ) {
        let physical_mass = bare_mass.unwrap_or(&self.mass);
        for island in self.constraint_islands(model) {
            let trace = island
                .dofs
                .iter()
                .map(|&i| physical_mass[(i, i)])
                .sum::<f64>();
            sweep(
                &self.constraints,
                delassus,
                rhs,
                &mut self.dual_force,
                &island.rows,
                model.noslip_iterations,
                trace.max(1e-15) * model.noslip_tolerance,
            );
        }
    }
}

fn sweep(
    constraints: &[Constraint],
    matrix: &DMatrix<f64>,
    rhs: &[f64],
    force: &mut [f64],
    rows: &[usize],
    iterations: u32,
    tolerance: f64,
) {
    // The first NoSlip sweep drops the regularization term from the previous
    // solver's objective. Account for that drop in its convergence test.
    let mut improvement: f64 = rows
        .iter()
        .map(|&i| 0.5 * force[i].powi(2) / constraints[i].inverse_regularizer)
        .sum();
    for _ in 0..iterations {
        for &i in rows {
            let ConstraintKind::FrictionLoss(limit) = constraints[i].kind else {
                continue;
            };
            let residual = rhs[i] + product(matrix, i, force);
            let diagonal = matrix[(i, i)].max(1e-15);
            let next = (force[i] - residual / diagonal).clamp(-limit, limit);
            let delta = next - force[i];
            force[i] = next;
            improvement -= delta * (residual + 0.5 * diagonal * delta);
        }

        let mut index = 0;
        while index < rows.len() {
            let i = rows[index];
            match constraints[i].kind {
                ConstraintKind::ContactPyramid(_) => {
                    improvement += pyramid_pair(matrix, rhs, force, i);
                    index += 2;
                }
                ConstraintKind::EllipticContact { dimension, .. } => {
                    improvement += elliptic_contact(matrix, rhs, force, constraints, i, dimension);
                    index += dimension;
                }
                _ => index += 1,
            }
        }
        if improvement < tolerance {
            break;
        }
        improvement = 0.;
    }
}

fn pyramid_pair(matrix: &DMatrix<f64>, rhs: &[f64], force: &mut [f64], i: usize) -> f64 {
    let j = i + 1;
    let a = matrix[(i, i)].max(1e-10);
    let b = matrix[(j, j)].max(1e-10);
    let cross = matrix[(i, j)];
    let residual = [
        rhs[i] + product(matrix, i, force),
        rhs[j] + product(matrix, j, force),
    ];
    let mean = 0.5 * (force[i] + force[j]);
    let old = 0.5 * (force[i] - force[j]);
    let curvature = a + b - 2. * cross;
    let next = if curvature < 1e-15 {
        0.
    } else {
        (old - (residual[0] - residual[1]) / curvature).clamp(-mean, mean)
    };
    let delta = next - old;
    let cost = delta * (residual[0] - residual[1] + 0.5 * curvature * delta);
    if cost > 1e-10 {
        return 0.;
    }
    force[i] = mean + next;
    force[j] = mean - next;
    -cost
}

fn elliptic_contact(
    matrix: &DMatrix<f64>,
    rhs: &[f64],
    force: &mut [f64],
    constraints: &[Constraint],
    first: usize,
    dimension: usize,
) -> f64 {
    let end = first + dimension;
    // The normal is fixed by the main solver. Only the tangential submatrix
    // and its unregularized residual enter this QCQP.
    let residual = elliptic::ConeVector::from_fn(|j, _| {
        if j > 0 && j < dimension {
            rhs[first + j] + product(matrix, first + j, force)
        } else {
            0.
        }
    });
    let local = elliptic::ConeMatrix::from_fn(|i, j| {
        if i == 0 || j == 0 || i >= dimension || j >= dimension {
            return 0.;
        }
        let value = matrix[(first + i, first + j)];
        if i == j { value.max(1e-10) } else { value }
    });
    let block = &mut force[first..end];
    let old = elliptic::ConeVector::from_fn(|j, _| block.get(j).copied().unwrap_or(0.));
    solve_friction(block, &constraints[first + 1..end], &residual, &local, &old);
    let delta = elliptic::ConeVector::from_fn(|j, _| block.get(j).copied().unwrap_or(0.) - old[j]);
    let cost = delta.dot(&(residual + 0.5 * local * delta));
    if cost > 1e-10 {
        block.copy_from_slice(&old.as_slice()[..dimension]);
        0.
    } else {
        -cost
    }
}
