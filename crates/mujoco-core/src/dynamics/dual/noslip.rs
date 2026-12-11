use nalgebra::DMatrix;

use super::super::mujoco_dot;
use super::{Constraint, ConstraintKind, Data, Model, elliptic, product, solve_friction};

impl Data {
    pub(super) fn noslip_sweeps(
        &mut self,
        model: &Model,
        bare_mass: Option<&DMatrix<f64>>,
        regularized_delassus: &DMatrix<f64>,
        rhs: &[f64],
    ) {
        let physical_mass = bare_mass.unwrap_or(&self.mass);
        let mut delassus = regularized_delassus.clone();
        for (index, constraint) in self.constraints.iter().enumerate() {
            delassus[(index, index)] -= constraint.regularizer;
        }
        for (_island_index, island) in self.constraint_islands(model).into_iter().enumerate() {
            #[cfg(test)]
            if let Ok(selected) = std::env::var("MUJOCO_PARITY_TRACE_AR_PATTERN") {
                let selected = selected
                    .split(',')
                    .filter_map(|row| row.trim().parse::<usize>().ok())
                    .collect::<Vec<_>>();
                for &row in &island.rows {
                    if selected.contains(&row) {
                        let columns = (0..delassus.ncols())
                            .filter(|&column| delassus[(row, column)] != 0.)
                            .collect::<Vec<_>>();
                        println!("PARITY_RUST_AR_PATTERN\t{row}\t{columns:?}");
                    }
                }
            }
            let trace = island
                .dofs
                .iter()
                .map(|&i| physical_mass[(i, i)])
                .sum::<f64>();
            let scale = 1. / trace.max(1e-15);
            let _improvements = sweep(
                self.solver_stats
                    .get_mut(_island_index)
                    .filter(|_| _island_index < 20),
                &self.constraints,
                &delassus,
                regularized_delassus,
                rhs,
                &mut self.dual_force,
                &island.rows,
                model.noslip_iterations,
                scale,
                model.noslip_tolerance,
            );
            #[cfg(test)]
            if let Some(trace) = self.solver_improvement_trace.get_mut(_island_index) {
                let count = _improvements.len() as u32;
                trace.extend(_improvements);
                if let Some(iterations) = self.solver_iterations_trace.get_mut(_island_index) {
                    *iterations += count;
                }
            }
        }
    }
}

fn sweep(
    stats: Option<&mut crate::SolverStats>,
    constraints: &[Constraint],
    matrix: &DMatrix<f64>,
    regularized_matrix: &DMatrix<f64>,
    rhs: &[f64],
    force: &mut [f64],
    rows: &[usize],
    iterations: u32,
    scale: f64,
    tolerance: f64,
) -> Vec<f64> {
    // The first NoSlip sweep drops the regularization term from the previous
    // solver's objective. Account for that drop in its convergence test.
    // NoSlip removes the regularization term from the objective for every
    // constraint row. MuJoCo therefore adds back 0.5 * force * force * R for
    // the whole island at the start of the first sweep (not only friction-loss
    // rows). Preserve the C operation order and use the stored R directly.
    let mut improvement: f64 = rows
        .iter()
        .map(|&i| 0.5 * force[i] * force[i] * constraints[i].regularizer)
        .sum();
    let mut stats = super::super::stats::DualStats::new(stats, constraints, rows, force);
    #[cfg(test)]
    let mut improvement_trace = Vec::new();
    for _ in 0..iterations {
        for &i in rows {
            let ConstraintKind::FrictionLoss(limit) = constraints[i].kind else {
                continue;
            };
            let residual = regularized_residual(constraints, regularized_matrix, rhs, force, i);
            let diagonal = matrix[(i, i)].max(1e-15);
            let inverse_diagonal = 1. / diagonal;
            let old_force = force[i];
            force[i] -= residual * inverse_diagonal;
            if force[i] < -limit {
                force[i] = -limit;
            } else if force[i] > limit {
                force[i] = limit;
            }
            let delta = force[i] - old_force;
            improvement -= 0.5 * delta * delta / inverse_diagonal + delta * residual;
        }

        let mut index = 0;
        while index < rows.len() {
            let i = rows[index];
            match constraints[i].kind {
                ConstraintKind::ContactPyramid(_) => {
                    improvement +=
                        pyramid_pair(constraints, matrix, regularized_matrix, rhs, force, i);
                    index += 2;
                }
                ConstraintKind::EllipticContact { dimension, .. } => {
                    improvement += elliptic_contact(
                        matrix,
                        regularized_matrix,
                        rhs,
                        force,
                        constraints,
                        i,
                        dimension,
                    );
                    index += dimension;
                }
                _ => index += 1,
            }
        }
        let scaled_improvement = scale * improvement;
        stats.record(constraints, rows, force, scaled_improvement);
        #[cfg(test)]
        improvement_trace.push(scaled_improvement);
        if scaled_improvement < tolerance {
            break;
        }
        improvement = 0.;
    }
    #[cfg(test)]
    return improvement_trace;
    #[cfg(not(test))]
    Vec::new()
}

fn regularized_residual(
    constraints: &[Constraint],
    regularized_matrix: &DMatrix<f64>,
    rhs: &[f64],
    force: &[f64],
    row: usize,
) -> f64 {
    let residual = rhs[row] + product(regularized_matrix, row, force);
    residual - constraints[row].regularizer * force[row]
}

fn pyramid_pair(
    constraints: &[Constraint],
    matrix: &DMatrix<f64>,
    regularized_matrix: &DMatrix<f64>,
    rhs: &[f64],
    force: &mut [f64],
    i: usize,
) -> f64 {
    let j = i + 1;
    let a = matrix[(i, i)].max(1e-10);
    let b = matrix[(j, j)].max(1e-10);
    let residual = [
        regularized_residual(constraints, regularized_matrix, rhs, force, i),
        regularized_residual(constraints, regularized_matrix, rhs, force, j),
    ];
    let mean = 0.5 * (force[i] + force[j]);
    let a01 = matrix[(i, j)];
    let a10 = matrix[(j, i)];
    let curvature = a + b - a01 - a10;
    let bc0 = residual[0] - mujoco_dot(&[a, a01], &[force[i], force[j]]);
    let bc1 = residual[1] - mujoco_dot(&[a10, b], &[force[i], force[j]]);
    let k0 = mean * (a - b) + bc0 - bc1;
    let (next0, next1) = if curvature < 1e-15 {
        (mean, mean)
    } else {
        let y = -k0 / curvature;
        if y < -mean {
            (0., 2. * mean)
        } else if y > mean {
            (2. * mean, 0.)
        } else {
            (mean + y, mean - y)
        }
    };
    let delta = [next0 - force[i], next1 - force[j]];
    let quadratic =
        delta[0] * mujoco_dot(&[a, a01], &delta) + delta[1] * mujoco_dot(&[a10, b], &delta);
    let cost = 0.5 * quadratic + mujoco_dot(&delta, &residual);
    if cost > 1e-10 {
        return 0.;
    }
    force[i] = next0;
    force[j] = next1;
    -cost
}

fn elliptic_contact(
    matrix: &DMatrix<f64>,
    regularized_matrix: &DMatrix<f64>,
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
            regularized_residual(constraints, regularized_matrix, rhs, force, first + j)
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
    let friction_rows = &constraints[first + 1..end];
    if block[0] < 1e-15 {
        // solNoSlip zeros tangential force before the QCQP when the normal
        // force is below mjMINVAL.
        block[1..].fill(0.);
    } else if dimension == 3 {
        // MuJoCo routes 3D elliptic contacts through its explicit QCQP2
        // implementation. Keep its scalar operation order here: the
        // multiplier sits near zero for many contacts and the generic
        // Cholesky path can produce materially different friction forces.
        let mu1 = friction_coefficient(&friction_rows[0]);
        let mu2 = friction_coefficient(&friction_rows[1]);
        let raw_b1 = residual[1] - mujoco_dot(&[local[(1, 1)], local[(1, 2)]], &[old[1], old[2]]);
        let raw_b2 = residual[2] - mujoco_dot(&[local[(2, 1)], local[(2, 2)]], &[old[1], old[2]]);
        let b1 = mu1 * raw_b1;
        let b2 = mu2 * raw_b2;
        let a11 = local[(1, 1)] * mu1 * mu1;
        let a22 = local[(2, 2)] * mu2 * mu2;
        let a12 = local[(1, 2)] * mu1 * mu2;
        let mut x = [0.; 2];
        let active = solve_qcqp2(&mut x, a11, a22, a12, b1, b2, block[0]);
        #[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
        if std::env::var("MUJOCO_PARITY_TRACE_QCQP2_ROW")
            .ok()
            .and_then(|row| row.parse::<usize>().ok())
            == Some(first)
        {
            use std::{env, path::Path};

            type NativeQcqp2 =
                unsafe extern "C" fn(*mut f64, *const f64, *const f64, *const f64, f64) -> i32;
            let path = env::var_os("MUJOCO_CORE_LIBRARY").expect("native library path");
            let library = unsafe { libloading::Library::new(Path::new(&path)) }.unwrap();
            let solve = unsafe { *library.get::<NativeQcqp2>(b"mju_QCQP2").unwrap() };
            let raw_a = [local[(1, 1)], local[(1, 2)], local[(2, 1)], local[(2, 2)]];
            let raw_b = [raw_b1, raw_b2];
            let mu = [mu1, mu2];
            let mut native = [0.; 2];
            let native_active = unsafe {
                solve(
                    native.as_mut_ptr(),
                    raw_a.as_ptr(),
                    raw_b.as_ptr(),
                    mu.as_ptr(),
                    block[0],
                )
            } != 0;
            println!(
                "PARITY_QCQP2\t{first}\tA={raw_a:?}\tb={raw_b:?}\tmu={mu:?}\tr={:.17e}\tactive={active}/{native_active}\tRust={:?}\tNative={native:?}\tforce={:?}",
                block[0],
                [x[0] * mu1, x[1] * mu2],
                [block[1], block[2]],
            );
        }
        block[1] = x[0] * mu1;
        block[2] = x[1] * mu2;
        if active {
            let normal = block[0];
            super::project_friction(&mut block[1..], friction_rows, normal, true);
        }
    } else if dimension == 4 {
        // MuJoCo uses its explicit cofactor based QCQP3 solver for three
        // tangential directions. Preserve that solve order instead of routing
        // this common 4D contact through a generic factorization.
        let mu = [
            friction_coefficient(&friction_rows[0]),
            friction_coefficient(&friction_rows[1]),
            friction_coefficient(&friction_rows[2]),
        ];
        let mut a = [[0.; 3]; 3];
        let mut b = [0.; 3];
        let old_tangent = [old[1], old[2], old[3]];
        for i in 0..3 {
            let row = [local[(i + 1, 1)], local[(i + 1, 2)], local[(i + 1, 3)]];
            b[i] = mu[i] * (residual[i + 1] - mujoco_dot(&row, &old_tangent));
            for j in 0..3 {
                a[i][j] = local[(i + 1, j + 1)] * mu[i] * mu[j];
            }
        }
        let mut x = [0.; 3];
        let active = solve_qcqp3(&mut x, a, b, block[0]);
        for i in 0..3 {
            block[i + 1] = x[i] * mu[i];
        }
        if active {
            let normal = block[0];
            super::project_friction(&mut block[1..], friction_rows, normal, true);
        }
    } else if dimension >= 5 {
        // MuJoCo's generic QCQP path covers four and five tangential
        // directions (contact dimensions five and six).
        let n = dimension - 1;
        let mu: [f64; 5] =
            std::array::from_fn(|i| friction_rows.get(i).map_or(0., friction_coefficient));
        let mut a = [[0.; 5]; 5];
        let mut b = [0.; 5];
        for i in 0..n {
            let row: [f64; 5] =
                std::array::from_fn(|j| if j < n { local[(i + 1, j + 1)] } else { 0. });
            let old_tangent: [f64; 5] =
                std::array::from_fn(|j| if j < n { old[j + 1] } else { 0. });
            b[i] = mu[i] * (residual[i + 1] - mujoco_dot(&row[..n], &old_tangent[..n]));
            for j in 0..n {
                a[i][j] = local[(i + 1, j + 1)] * mu[i] * mu[j];
            }
        }
        let mut x = [0.; 5];
        let active = solve_qcqp(&mut x, &a, b, n, block[0]);
        for i in 0..n {
            block[i + 1] = x[i] * mu[i];
        }
        if active {
            let normal = block[0];
            super::project_friction(&mut block[1..], friction_rows, normal, true);
        }
    } else {
        solve_friction(block, friction_rows, &residual, &local, &old);
    }
    let delta = elliptic::ConeVector::from_fn(|j, _| block.get(j).copied().unwrap_or(0.) - old[j]);
    let mut quadratic = 0.;
    for i in 1..dimension {
        let row: [f64; 5] = std::array::from_fn(|j| {
            if j + 1 < dimension {
                local[(i, j + 1)]
            } else {
                0.
            }
        });
        quadratic += delta[i] * mujoco_dot(&row[..dimension - 1], &delta.as_slice()[1..dimension]);
    }
    let linear = mujoco_dot(
        &delta.as_slice()[1..dimension],
        &residual.as_slice()[1..dimension],
    );
    let cost = 0.5 * quadratic + linear;
    if cost > 1e-10 {
        block.copy_from_slice(&old.as_slice()[..dimension]);
        0.
    } else {
        -cost
    }
}
fn solve_qcqp2(
    result: &mut [f64; 2],
    a11: f64,
    a22: f64,
    a12: f64,
    b1: f64,
    b2: f64,
    radius: f64,
) -> bool {
    let mut multiplier = 0.;
    let mut v1 = 0.;
    let mut v2 = 0.;
    for _ in 0..20 {
        let det = (a11 + multiplier) * (a22 + multiplier) - a12 * a12;
        if det < 1e-10 {
            *result = [0.; 2];
            return false;
        }
        let det_inv = 1. / det;
        let p11 = (a22 + multiplier) * det_inv;
        let p22 = (a11 + multiplier) * det_inv;
        let p12 = -a12 * det_inv;
        v1 = -p11 * b1 - p12 * b2;
        v2 = -p12 * b1 - p22 * b2;
        let value = v1 * v1 + v2 * v2 - radius * radius;
        if value < 1e-10 {
            break;
        }
        let derivative = -2. * (p11 * v1 * v1 + 2. * p12 * v1 * v2 + p22 * v2 * v2);
        let delta = -value / derivative;
        if delta < 1e-10 {
            break;
        }
        multiplier += delta;
    }
    *result = [v1, v2];
    multiplier != 0.
}

fn solve_qcqp3(result: &mut [f64; 3], a: [[f64; 3]; 3], b: [f64; 3], radius: f64) -> bool {
    let mut multiplier = 0.;
    let (mut v1, mut v2, mut v3) = (0., 0., 0.);
    for _ in 0..20 {
        let a11 = a[0][0] + multiplier;
        let a22 = a[1][1] + multiplier;
        let a33 = a[2][2] + multiplier;
        let a12 = a[0][1];
        let a13 = a[0][2];
        let a23 = a[1][2];

        // Cofactors of A + lambda I, in MuJoCo's scalar operation order.
        let mut p11 = a22 * a33 - a23 * a23;
        let mut p22 = a11 * a33 - a13 * a13;
        let mut p33 = a11 * a22 - a12 * a12;
        let mut p12 = a13 * a23 - a12 * a33;
        let mut p13 = a12 * a23 - a13 * a22;
        let mut p23 = a12 * a13 - a23 * a11;
        let determinant = a11 * p11 + a12 * p12 + a13 * p13;
        if determinant < 1e-10 {
            *result = [0.; 3];
            return false;
        }
        let determinant_inverse = 1. / determinant;
        p11 *= determinant_inverse;
        p22 *= determinant_inverse;
        p33 *= determinant_inverse;
        p12 *= determinant_inverse;
        p13 *= determinant_inverse;
        p23 *= determinant_inverse;

        v1 = -p11 * b[0] - p12 * b[1] - p13 * b[2];
        v2 = -p12 * b[0] - p22 * b[1] - p23 * b[2];
        v3 = -p13 * b[0] - p23 * b[1] - p33 * b[2];
        let value = v1 * v1 + v2 * v2 + v3 * v3 - radius * radius;
        if value < 1e-10 {
            break;
        }
        let derivative = -2. * (p11 * v1 * v1 + p22 * v2 * v2 + p33 * v3 * v3)
            - 4. * (p12 * v1 * v2 + p13 * v1 * v3 + p23 * v2 * v3);
        let delta = -value / derivative;
        if delta < 1e-10 {
            break;
        }
        multiplier += delta;
    }
    *result = [v1, v2, v3];
    multiplier != 0.
}

fn solve_qcqp(
    result: &mut [f64; 5],
    a: &[[f64; 5]; 5],
    b: [f64; 5],
    n: usize,
    radius: f64,
) -> bool {
    let mut multiplier = 0.;
    let mut solution = [0.; 5];
    for _ in 0..20 {
        let mut factor = *a;
        for i in 0..n {
            factor[i][i] += multiplier;
        }
        if cholesky_factor(&mut factor, n, 1e-10) < n {
            *result = [0.; 5];
            return false;
        }
        solution = cholesky_solve(&factor, b, n);
        solution[..n].iter_mut().for_each(|value| *value = -*value);
        let value = crate::dynamics::mujoco_dot(&solution[..n], &solution[..n]) - radius * radius;
        if value < 1e-10 {
            break;
        }
        let tmp = cholesky_solve(&factor, solution, n);
        let derivative = -2. * crate::dynamics::mujoco_dot(&solution[..n], &tmp[..n]);
        let delta = -value / derivative;
        if delta < 1e-10 {
            break;
        }
        multiplier += delta;
    }
    for i in 0..n {
        result[i] = solution[i];
    }
    multiplier != 0.
}

fn cholesky_factor(matrix: &mut [[f64; 5]; 5], n: usize, min_diagonal: f64) -> usize {
    let mut rank = n;
    for j in 0..n {
        let mut diagonal = matrix[j][j];
        if j > 0 {
            diagonal -= crate::dynamics::mujoco_dot(&matrix[j][..j], &matrix[j][..j]);
        }
        let deficient = !(diagonal >= min_diagonal);
        if deficient {
            diagonal = min_diagonal;
            rank -= 1;
        }
        matrix[j][j] = diagonal.sqrt();
        if deficient {
            for row in matrix.iter_mut().take(n).skip(j + 1) {
                row[j] = 0.;
            }
        } else {
            let inverse = 1. / matrix[j][j];
            for i in j + 1..n {
                matrix[i][j] = (matrix[i][j]
                    - crate::dynamics::mujoco_dot(&matrix[i][..j], &matrix[j][..j]))
                    * inverse;
            }
        }
    }
    rank
}

fn cholesky_solve(matrix: &[[f64; 5]; 5], vector: [f64; 5], n: usize) -> [f64; 5] {
    let mut result = vector;
    for i in 0..n {
        if i > 0 {
            result[i] -= crate::dynamics::mujoco_dot(&matrix[i][..i], &result[..i]);
        }
        result[i] /= matrix[i][i];
    }
    for i in (0..n).rev() {
        result[i] /= matrix[i][i];
        if i > 0 && result[i] != 0. {
            for j in 0..i {
                result[j] += matrix[i][j] * -result[i];
            }
        }
    }
    result
}

fn friction_coefficient(constraint: &Constraint) -> f64 {
    let ConstraintKind::EllipticFriction(coefficient) = constraint.kind else {
        unreachable!("elliptic friction row");
    };
    coefficient
}

#[cfg(test)]
mod tests {
    use super::{solve_qcqp, solve_qcqp2, solve_qcqp3};

    #[test]
    fn qcqp2_keeps_an_interior_unconstrained_minimum() {
        let mut result = [0.; 2];
        let constrained = solve_qcqp2(&mut result, 1., 1., 0., -0.5, 0.25, 1.);

        assert!(!constrained);
        assert_eq!(result, [0.5, -0.25]);
    }

    #[test]
    fn qcqp2_projects_an_exterior_minimum_to_the_friction_boundary() {
        let mut result = [0.; 2];
        let constrained = solve_qcqp2(&mut result, 1., 1., 0., -2., 0., 1.);

        assert!(constrained);
        assert!((result[0] - 1.).abs() < 1e-10);
        assert!(result[1].abs() < 1e-15);
        assert!((result[0] * result[0] + result[1] * result[1] - 1.).abs() < 1e-10);
    }

    #[test]
    fn qcqp2_handles_anisotropic_friction_and_coupled_curvature() {
        let mut result = [0.; 2];
        let constrained = solve_qcqp2(&mut result, 1., 4., 0.25, -3., 2., 0.75);

        assert!(constrained);
        assert!((result[0] * result[0] + result[1] * result[1] - 0.75_f64.powi(2)).abs() < 1e-9);
        let lambda = (3. - result[0] - 0.25 * result[1]) / result[0];
        assert!((4. * result[1] + 0.25 * result[0] + 2. + lambda * result[1]).abs() < 1e-8);
    }

    #[test]
    fn qcqp3_keeps_an_interior_unconstrained_minimum() {
        let mut result = [0.; 3];
        let constrained = solve_qcqp3(
            &mut result,
            [[2., 0., 0.], [0., 3., 0.], [0., 0., 4.]],
            [-1., 1., -2.],
            10.,
        );

        assert!(!constrained);
        assert_eq!(result, [0.5, -1. / 3., 0.5]);
    }

    #[test]
    fn qcqp3_projects_an_exterior_minimum_to_the_friction_boundary() {
        let mut result = [0.; 3];
        let constrained = solve_qcqp3(
            &mut result,
            [[2., 0.1, 0.2], [0.1, 3., 0.3], [0.2, 0.3, 4.]],
            [-8., 4., -6.],
            0.75,
        );

        assert!(constrained);
        assert!(
            (result.iter().map(|value| value * value).sum::<f64>() - 0.75_f64.powi(2)).abs() < 1e-8
        );
    }

    #[test]
    fn qcqp_handles_four_and_five_tangential_directions() {
        let mut a = [[0.; 5]; 5];
        let diagonal = [2., 3., 4., 5., 6.];
        for (i, value) in diagonal.into_iter().enumerate() {
            a[i][i] = value;
        }
        let b = [-1., 1., -2., 4., -3.];

        for n in [4, 5] {
            let mut result = [0.; 5];
            let constrained = solve_qcqp(&mut result, &a, b, n, 10.);

            assert!(!constrained);
            let expected = [0.5, -1. / 3., 0.5, -0.8, 0.5];
            assert!(
                result[..n]
                    .iter()
                    .zip(&expected[..n])
                    .all(|(actual, expected)| (actual - expected).abs() < 1e-15)
            );
        }
    }

    #[test]
    fn qcqp_projects_four_and_five_dimensional_solutions_to_the_boundary() {
        let mut a = [[0.; 5]; 5];
        for i in 0..5 {
            a[i][i] = 1. + i as f64;
            for j in 0..i {
                let value = 0.05 * (i + j + 1) as f64;
                a[i][j] = value;
                a[j][i] = value;
            }
        }
        let b = [-8., 4., -6., 3., -5.];

        for n in [4, 5] {
            let radius = 0.75;
            let mut result = [0.; 5];
            let constrained = solve_qcqp(&mut result, &a, b, n, radius);

            assert!(constrained);
            let squared_norm = crate::dynamics::mujoco_dot(&result[..n], &result[..n]);
            assert!((squared_norm - radius * radius).abs() < 1e-8);
        }
    }

    #[cfg(feature = "native-bindings")]
    #[test]
    fn qcqp3_matches_the_pinned_native_solver() {
        use std::{env, path::Path};

        let Some(path) = env::var_os("MUJOCO_CORE_LIBRARY") else {
            return;
        };
        let library = unsafe { libloading::Library::new(Path::new(&path)) }.unwrap();
        type NativeQcqp3 =
            unsafe extern "C" fn(*mut f64, *const f64, *const f64, *const f64, f64) -> i32;
        let solve = unsafe { *library.get::<NativeQcqp3>(b"mju_QCQP3").unwrap() };
        let mu = [0.3, 0.6, 0.2];
        let raw_a = [[2., 0.1, 0.2], [0.1, 3., 0.3], [0.2, 0.3, 4.]];
        let raw_b = [-8., 4., -6.];
        let a = std::array::from_fn(|i| std::array::from_fn(|j| raw_a[i][j] * mu[i] * mu[j]));
        let b = std::array::from_fn(|i| raw_b[i] * mu[i]);

        for radius in [10., 0.75] {
            let mut rust = [0.; 3];
            let active = solve_qcqp3(&mut rust, a, b, radius);
            let mut native = [0.; 3];
            let active_native = unsafe {
                solve(
                    native.as_mut_ptr(),
                    raw_a.as_ptr().cast(),
                    raw_b.as_ptr(),
                    mu.as_ptr(),
                    radius,
                )
            } != 0;

            assert_eq!(active, active_native);
            for i in 0..3 {
                assert!((rust[i] * mu[i] - native[i]).abs() < 2e-14);
            }
        }
    }

    #[cfg(feature = "native-bindings")]
    #[test]
    fn qcqp2_matches_the_pinned_native_solver() {
        use std::{env, path::Path};

        let Some(path) = env::var_os("MUJOCO_CORE_LIBRARY") else {
            return;
        };
        let library = unsafe { libloading::Library::new(Path::new(&path)) }.unwrap();
        type NativeQcqp2 =
            unsafe extern "C" fn(*mut f64, *const f64, *const f64, *const f64, f64) -> i32;
        let solve = unsafe { *library.get::<NativeQcqp2>(b"mju_QCQP2").unwrap() };

        // Include interior minima, active friction boundaries, anisotropic
        // friction, and nearly singular curvature encountered in contact
        // solves. MuJoCo receives the unscaled matrix and vector and applies
        // the friction coefficients internally.
        let cases = [
            ([[2., 0.1], [0.1, 3.]], [-0.2, 0.1], [0.3, 0.6], 10.),
            ([[2., 0.1], [0.1, 3.]], [-8., 4.], [0.3, 0.6], 0.75),
            ([[1e-8, 0.], [0., 2e-8]], [-1., 2.], [0.2, 0.9], 1.),
            ([[4., -0.7], [-0.7, 1.5]], [3., -5.], [0.1, 0.8], 0.2),
            (
                [
                    [0.3049888840588643, 0.13639612196175202],
                    [0.13639612196175202, 0.2417195513508292],
                ],
                [-0.29605273840553914, -0.1323510851082615],
                [1., 1.],
                81.05549045804364,
            ),
        ];
        for (raw_a, raw_b, mu, radius) in cases {
            let a: [[f64; 2]; 2] =
                std::array::from_fn(|i| std::array::from_fn(|j| raw_a[i][j] * mu[i] * mu[j]));
            let b: [f64; 2] = std::array::from_fn(|i| raw_b[i] * mu[i]);
            let mut rust = [0.; 2];
            let active = solve_qcqp2(&mut rust, a[0][0], a[1][1], a[0][1], b[0], b[1], radius);
            let mut native = [0.; 2];
            let active_native = unsafe {
                solve(
                    native.as_mut_ptr(),
                    raw_a.as_ptr().cast(),
                    raw_b.as_ptr(),
                    mu.as_ptr(),
                    radius,
                )
            } != 0;

            assert_eq!(
                active, active_native,
                "case {raw_a:?} {raw_b:?} {mu:?} {radius}"
            );
            for i in 0..2 {
                assert!(
                    (rust[i] * mu[i] - native[i]).abs() < 2e-14,
                    "case {raw_a:?} {raw_b:?} {mu:?} {radius}: rust {} native {}",
                    rust[i] * mu[i],
                    native[i]
                );
            }
        }
    }
}
