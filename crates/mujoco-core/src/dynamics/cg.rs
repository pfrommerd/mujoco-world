use nalgebra::DMatrix;

use super::{Data, Model, Transmission, islands::Island, reference_ldlt, reference_solve_ldlt};

struct FlexCholesky {
    dofs: Vec<usize>,
    pattern: Vec<Vec<usize>>,
    lower: DMatrix<f64>,
}

impl FlexCholesky {
    fn solve_overwrite(&self, rhs: &[f64], result: &mut [f64]) {
        let blocks = self.dofs.len() / 3;
        let mut values: Vec<_> = self.dofs.iter().map(|&dof| rhs[dof]).collect();
        // Solve Lᵀ y = b, updating earlier blocks in descending order.
        for p in (0..blocks).rev() {
            let i = 3 * p;
            let x2 = values[i + 2] / self.lower[(i + 2, i + 2)];
            let x1 = (values[i + 1] - self.lower[(i + 2, i + 1)] * x2) / self.lower[(i + 1, i + 1)];
            let x0 = (values[i] - self.lower[(i + 2, i)] * x2 - self.lower[(i + 1, i)] * x1)
                / self.lower[(i, i)];
            values[i] = x0;
            values[i + 1] = x1;
            values[i + 2] = x2;
            for &q in &self.pattern[p] {
                let j = 3 * q;
                values[j] -= self.lower[(i, j)] * x0
                    + self.lower[(i + 1, j)] * x1
                    + self.lower[(i + 2, j)] * x2;
                values[j + 1] -= self.lower[(i, j + 1)] * x0
                    + self.lower[(i + 1, j + 1)] * x1
                    + self.lower[(i + 2, j + 1)] * x2;
                values[j + 2] -= self.lower[(i, j + 2)] * x0
                    + self.lower[(i + 1, j + 2)] * x1
                    + self.lower[(i + 2, j + 2)] * x2;
            }
        }
        // Solve L x = y in ascending order.
        for p in 0..blocks {
            let i = 3 * p;
            let mut s0 = 0.;
            let mut s1 = 0.;
            let mut s2 = 0.;
            for &q in &self.pattern[p] {
                let j = 3 * q;
                let y0 = values[j];
                let y1 = values[j + 1];
                let y2 = values[j + 2];
                s0 += self.lower[(i, j)] * y0
                    + self.lower[(i, j + 1)] * y1
                    + self.lower[(i, j + 2)] * y2;
                s1 += self.lower[(i + 1, j)] * y0
                    + self.lower[(i + 1, j + 1)] * y1
                    + self.lower[(i + 1, j + 2)] * y2;
                s2 += self.lower[(i + 2, j)] * y0
                    + self.lower[(i + 2, j + 1)] * y1
                    + self.lower[(i + 2, j + 2)] * y2;
            }
            let x0 = (values[i] - s0) / self.lower[(i, i)];
            let x1 =
                (values[i + 1] - s1 - self.lower[(i + 1, i)] * x0) / self.lower[(i + 1, i + 1)];
            let x2 = (values[i + 2]
                - s2
                - self.lower[(i + 2, i)] * x0
                - self.lower[(i + 2, i + 1)] * x1)
                / self.lower[(i + 2, i + 2)];
            values[i] = x0;
            values[i + 1] = x1;
            values[i + 2] = x2;
        }
        for (index, &dof) in self.dofs.iter().enumerate() {
            result[dof] = values[index];
        }
    }
}

fn folded_flex_diagonal(base: f64, constraints: f64, stiffness: f64) -> f64 {
    // mj_effPrecFold adds row diagonals before effInvertTripleDiag adds efm_K.
    (base + constraints) + stiffness
}

/// Reproduce mju_cholFactorSymbolicBlocked's elimination-tree walk, including
/// the descendant row order consumed later by effCholNumericBlocked.
fn effective_flex_symbolic(
    graph: &[std::collections::BTreeSet<usize>],
) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let blocks = graph.len();
    let mut parent = vec![None; blocks];
    let mut flag = vec![usize::MAX; blocks];
    let mut counts = vec![0; blocks];
    let mut descendants = vec![Vec::new(); blocks];

    for q in (0..blocks).rev() {
        flag[q] = q;
        for &neighbor in graph[q].range(q..) {
            let mut p = neighbor;
            while flag[p] != q {
                flag[p] = q;
                counts[p] += 1;
                descendants[q].push(p);
                if let Some(ancestor) = parent[p] {
                    p = ancestor;
                } else {
                    parent[p] = Some(q);
                    break;
                }
            }
        }
    }

    let mut pattern = vec![vec![usize::MAX; 0]; blocks];
    for p in 0..blocks {
        pattern[p].resize(counts[p], usize::MAX);
    }
    parent.fill(None);
    flag.fill(usize::MAX);
    let mut cursor = counts.clone();
    for q in (0..blocks).rev() {
        flag[q] = q;
        for &neighbor in graph[q].range(q..) {
            let mut p = neighbor;
            while flag[p] != q {
                flag[p] = q;
                cursor[p] -= 1;
                pattern[p][cursor[p]] = q;
                if let Some(ancestor) = parent[p] {
                    p = ancestor;
                } else {
                    parent[p] = Some(q);
                    break;
                }
            }
        }
    }
    debug_assert!(pattern.iter().flatten().all(|&column| column != usize::MAX));
    (pattern, descendants)
}

/// MuJoCo's dense dot product sums four accumulators in the same order
/// on scalar and SIMD builds.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut lanes = [0.; 4];
    let mut index = 0;
    while index + 4 <= a.len() {
        for j in 0..4 {
            lanes[j] += a[index + j] * b[index + j];
        }
        index += 4;
    }
    let mut result = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
    match a.len() - index {
        3 => {
            result +=
                a[index] * b[index] + a[index + 1] * b[index + 1] + a[index + 2] * b[index + 2];
        }
        2 => result += a[index] * b[index] + a[index + 1] * b[index + 1],
        1 => result += a[index] * b[index],
        _ => {}
    }
    result
}

impl Data {
    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn qh_solve_trace(&self, model: &Model, rhs: &[f64]) -> Vec<f64> {
        let (row_adr, columns, factor, inverse_diagonal) =
            self.factor_discrete_cg_preconditioner(model, &self.mass);
        let mut result = rhs.to_vec();
        reference_solve_ldlt(&row_adr, &columns, &factor, &inverse_diagonal, &mut result);
        result
    }

    pub(super) fn effective_metric_product(
        &self,
        effective_mass: &DMatrix<f64>,
        physical_mass: &DMatrix<f64>,
        physical_mass_columns: &[Vec<usize>],
        effective_delta_columns: &[Vec<usize>],
        vector: &[f64],
    ) -> Vec<f64> {
        let n = vector.len();
        let mut product = vec![0.; n];
        // Match mju_mulSymVecSparse: seed each row with its diagonal, then
        // visit lower-triangle entries in descending column order and scatter
        // the symmetric contribution before adding implicit flex curvature.
        for row in 0..n {
            product[row] = physical_mass[(row, row)] * vector[row];
            for &column in physical_mass_columns[row].iter().rev() {
                let value = physical_mass[(row, column)];
                if value != 0. {
                    product[row] += value * vector[column];
                    product[column] += value * vector[row];
                }
            }
        }
        // Upstream applies efm_diag directly after the physical sparse mass.
        // Reconstructing it from the assembled dense metric can change the
        // coefficient by an ULP, enough to perturb long CG trajectories.
        if self.discrete_efm_diagonal.len() == n {
            for row in 0..n {
                product[row] += (self.discrete_efm_diagonal[row]
                    + self.discrete_rod_bend_diagonal[row])
                    * vector[row];
            }
        }
        #[cfg(test)]
        let trace_physical_dof = (n > 432
            && self.discrete_efm_diagonal.len() == n
            && std::env::var_os("MUJOCO_PARITY_TRACE_CG_VECTOR").is_some())
        .then(|| product[432]);
        // The effective flex and rank-one terms are assembled in Rust's
        // effective matrix. Add them after the physical sparse multiply, as
        // mj_effMulAdd does after mju_mulSymVecSparse.
        for row in 0..n {
            for &column in &effective_delta_columns[row] {
                let mut value = effective_mass[(row, column)] - physical_mass[(row, column)];
                if self.discrete_rod_twist_dofs[row] && self.discrete_rod_twist_dofs[column] {
                    if row == column {
                        // Rod bending diagonals and torsional rank-one terms
                        // are applied in their upstream classes below. Keep
                        // only any non-flex diagonal remainder from the
                        // pre-flex backbone.
                        let base = self.discrete_effective_base_diagonal[row];
                        let assembled_base =
                            physical_mass[(row, row)] + self.discrete_efm_diagonal[row];
                        value = if assembled_base == base {
                            0.
                        } else {
                            base - physical_mass[(row, row)] - self.discrete_efm_diagonal[row]
                        };
                    } else {
                        value = 0.;
                    }
                    product[row] += value * vector[column];
                    continue;
                }
                let flex_stiffness = if self.discrete_flex_block_contains(row)
                    && self.discrete_flex_block_contains(column)
                {
                    self.discrete_flex_stiffness[(row, column)]
                } else {
                    0.
                };
                if row == column
                    && self.discrete_efm_diagonal.len() == n
                    && self.discrete_flex_block_contains(row)
                {
                    // Simple flex vertex diagonals are applied from the
                    // assembled flex blocks below. Recover any non-flex
                    // diagonal remainder from the pre-flex backbone metric;
                    // subtracting it from the final M+K entry leaves a false
                    // residual when K was accumulated hinge by hinge.
                    let base = self.discrete_effective_base_diagonal[row];
                    let assembled_base =
                        physical_mass[(row, row)] + self.discrete_efm_diagonal[row];
                    value = if assembled_base == base {
                        0.
                    } else {
                        base - physical_mass[(row, row)] - self.discrete_efm_diagonal[row]
                    };
                } else if row == column && self.discrete_efm_diagonal.len() == n {
                    // Remove the separately applied diagonal and packed flex
                    // block exactly when those contributions reconstruct the
                    // assembled entry. Preserve any additional matrix terms.
                    if (physical_mass[(row, row)] + self.discrete_efm_diagonal[row])
                        + flex_stiffness
                        == effective_mass[(row, row)]
                    {
                        value = 0.;
                    } else {
                        value -= self.discrete_efm_diagonal[row];
                        value -= flex_stiffness;
                    }
                } else if physical_mass[(row, column)] + flex_stiffness
                    == effective_mass[(row, column)]
                {
                    value = 0.;
                } else {
                    value -= flex_stiffness;
                }
                product[row] += value * vector[column];
            }
        }
        // DER twist torsion is a two-entry rank-one class in upstream's
        // effective operator. Applying its stored outer-product matrix as
        // generic dense deltas changes the rounding of the dot-then-scatter.
        for (row, scale) in &self.discrete_rod_twist_rank1 {
            let mut dot = 0.;
            for &(dof, value) in row {
                dot += value * vector[dof];
            }
            dot *= scale;
            for &(dof, value) in row {
                product[dof] += dot * value;
            }
        }
        self.add_simple_flex_metric_product(vector, &mut product);
        #[cfg(test)]
        if let Some(physical) = trace_physical_dof {
            let diagonal_delta = effective_mass[(432, 432)] - physical_mass[(432, 432)];
            println!(
                "PARITY_RUST_MV_COMPONENTS\tphysical={physical:.17e}\tdiag_delta={diagonal_delta:.17e}\tdiag_exact={:.17e}\tdiag_residual={:.17e}\tdiag_product={:.17e}\ttotal={:.17e}",
                self.discrete_efm_diagonal[432],
                diagonal_delta - self.discrete_efm_diagonal[432],
                diagonal_delta * vector[432],
                product[432]
            );
        }
        product
    }

    fn discrete_flex_block_contains(&self, dof: usize) -> bool {
        self.discrete_flex_block_order
            .binary_search_by(|&start| {
                if start > dof {
                    std::cmp::Ordering::Greater
                } else if start + 3 <= dof {
                    std::cmp::Ordering::Less
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .is_ok()
    }

    // Match mj_effMulAdd's simple-flex CSR path: visit vertex triples and
    // accumulate each 3x3 block into one scalar row sum before adding it to
    // the already formed mass, diagonal and rank-one contributions.
    fn add_simple_flex_metric_product(&self, vector: &[f64], product: &mut [f64]) {
        for &row in &self.discrete_flex_block_order {
            let mut r0 = 0.;
            let mut r1 = 0.;
            let mut r2 = 0.;
            for &column in &self.discrete_flex_block_order {
                let x0 = vector[column];
                let x1 = vector[column + 1];
                let x2 = vector[column + 2];
                let k = &self.discrete_flex_stiffness;
                r0 +=
                    (k[(row, column)] * x0 + k[(row, column + 1)] * x1) + k[(row, column + 2)] * x2;
                r1 += (k[(row + 1, column)] * x0 + k[(row + 1, column + 1)] * x1)
                    + k[(row + 1, column + 2)] * x2;
                r2 += (k[(row + 2, column)] * x0 + k[(row + 2, column + 1)] * x1)
                    + k[(row + 2, column + 2)] * x2;
            }
            product[row] += r0;
            product[row + 1] += r1;
            product[row + 2] += r2;
        }
    }

    pub(super) fn solve_cg(
        &mut self,
        model: &Model,
        island: &Island,
        bare_mass: Option<&DMatrix<f64>>,
        physical_factor: Option<&(Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>)>,
        discrete_factor: Option<&(Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>)>,
    ) -> Result<(), String> {
        #[cfg(test)]
        let mut improvement_trace = Vec::new();
        if model.iterations == 0 {
            #[cfg(test)]
            self.solver_improvement_trace.push(improvement_trace);
            return Ok(());
        }
        self.primal_cache_valid = false;
        let dofs = &island.dofs;
        let n = dofs.len();
        let physical_factor =
            physical_factor.map(|factor| super::reference_block_ldlt(factor, dofs));
        let rod_twist_chains = discrete_factor
            .map(|_| self.discrete_rod_twist_chains(model))
            .unwrap_or_default();
        let trace = dofs
            .iter()
            .map(|&dof| bare_mass.map_or(self.mass[(dof, dof)], |mass| mass[(dof, dof)]))
            .sum::<f64>();
        let scale = 1. / trace.max(1e-15);
        #[cfg(test)]
        let trace_physical_mass = (self.cg_preconditioner_factor_trace.is_empty()
            || std::env::var_os("MUJOCO_PARITY_TRACE_CG_SOLVE").is_some())
        .then(|| bare_mass.map_or(&self.mass, |mass| mass).clone());
        debug_assert_eq!(bare_mass.is_some(), discrete_factor.is_some());
        debug_assert_eq!(physical_factor.is_some(), bare_mass.is_none());
        #[cfg(test)]
        if self.cg_preconditioner_factor_trace.is_empty() {
            let mut matrix = trace_physical_mass.as_ref().unwrap().clone();
            if bare_mass.is_some() {
                for dof in 0..model.dofs.len() {
                    matrix[(dof, dof)] = self.discrete_qh_diagonal(dof);
                }
            }
            let (row_adr, columns, qld, inverse_diagonal) = reference_ldlt(&matrix, model);
            let nv = model.dofs.len();
            self.cg_preconditioner_factor_trace.resize(nv * nv + nv, 0.);
            for row in 0..nv {
                for address in row_adr[row]..row_adr[row + 1] {
                    self.cg_preconditioner_factor_trace[row * nv + columns[address]] = qld[address];
                }
            }
            self.cg_preconditioner_factor_trace[nv * nv..].copy_from_slice(&inverse_diagonal);
        }
        let dense = super::uses_dense_jacobian(model);
        self.prepare_primal(island, false, bare_mass, None, dense);

        let gradient = &self.gradient[..n];
        let mut preconditioned = gradient.to_vec();
        if let Some(factor) = &discrete_factor {
            self.solve_discrete_cg_preconditioner(
                model,
                island,
                gradient,
                factor,
                &rod_twist_chains,
                &mut preconditioned,
            );
        } else if let Some(factor) = &physical_factor {
            reference_solve_ldlt(
                &factor.0,
                &factor.1,
                &factor.2,
                &factor.3,
                &mut preconditioned,
            );
        } else {
            unreachable!("CG preconditioner factor must match the selected mass metric");
        }
        #[cfg(test)]
        if std::env::var_os("MUJOCO_PARITY_TRACE_CG_SOLVE").is_some() {
            let mut matrix = trace_physical_mass.as_ref().unwrap().clone();
            if bare_mass.is_some() {
                for dof in 0..model.dofs.len() {
                    matrix[(dof, dof)] = self.discrete_qh_diagonal(dof);
                }
            }
            let (row_adr, columns, qld, inverse_diagonal) = reference_ldlt(&matrix, model);
            let mut sparse_rhs = vec![0.; model.dofs.len()];
            let covered = (0..model.dofs.len())
                .map(|dof| self.discrete_backbone_diagonal[dof] > self.discrete_diagonal[dof])
                .collect::<Vec<_>>();
            for (&dof, &value) in dofs.iter().zip(gradient) {
                if !covered[dof] {
                    sparse_rhs[dof] = value;
                }
            }
            super::reference_solve_ldlt(
                &row_adr,
                &columns,
                &qld,
                &inverse_diagonal,
                &mut sparse_rhs,
            );
            let max_difference = dofs
                .iter()
                .enumerate()
                .map(|(local, &global)| (preconditioned[local] - sparse_rhs[global]).abs())
                .fold(0.0_f64, f64::max);
            let mut upstream_preconditioner = vec![0.; n];
            for (local, &dof) in dofs.iter().enumerate() {
                if covered[dof] {
                    let constraint_diagonal = island
                        .rows
                        .iter()
                        .map(|&row| {
                            let jacobian = self.jacobian.dense()[row * self.qvel.len() + dof];
                            self.constraints[row].inverse_regularizer * jacobian * jacobian
                        })
                        .sum::<f64>();
                    let (base, stiffness) = if self.discrete_flex_qh_dof[dof] {
                        (
                            self.discrete_diagonal[dof],
                            self.discrete_flex_diagonal[dof],
                        )
                    } else {
                        (self.mass[(dof, dof)], 0.)
                    };
                    let diagonal = folded_flex_diagonal(base, constraint_diagonal, stiffness);
                    let inverse = 1. / diagonal.max(1e-15);
                    upstream_preconditioner[local] = gradient[local] * inverse;
                } else {
                    upstream_preconditioner[local] = sparse_rhs[dof];
                }
            }
            let native_like_first = preconditioned
                .iter()
                .zip(&upstream_preconditioner)
                .enumerate()
                .map(|(local, (&actual, &expected))| {
                    (local, (actual - expected).abs(), actual, expected)
                })
                .max_by(|left, right| left.1.total_cmp(&right.1));
            let native_like_difference = native_like_first.map_or(0., |entry| entry.1);
            println!(
                "PARITY_CG_FULL_METRIC_LDL_DIFF\tisland_first_dof={:?}\tmax_abs={max_difference:.17e}",
                dofs.first()
            );
            println!(
                "PARITY_CG_NATIVE_LIKE_PRECONDITIONER_DIFF\tisland_first_dof={:?}\tmax_abs={native_like_difference:.17e}\tentry={native_like_first:?}",
                dofs.first(),
            );
        }
        let gap = (0.5 * scale * dot(gradient, &preconditioned)).max(0.);
        if gap < model.tolerance
            && (bare_mass.is_none() || scale * dot(gradient, gradient).sqrt() < model.tolerance)
        {
            #[cfg(test)]
            self.solver_improvement_trace.push(improvement_trace);
            return Ok(());
        }
        for (direction, &value) in self.candidate[..n].iter_mut().zip(&preconditioned) {
            *direction = -value;
        }
        #[cfg(test)]
        if dofs.first() == Some(&0) && std::env::var_os("MUJOCO_PARITY_TRACE_CG_VECTOR").is_some() {
            println!(
                "PARITY_RUST_CG_SEARCH_VECTOR\titeration=0\t{:?}",
                &self.candidate[..n]
            );
        }

        let mut gradient_change = vec![0.; n];
        let mut preconditioned_change = vec![0.; n];
        #[cfg(test)]
        let mut completed_iterations = 0;
        for iteration in 0..model.iterations {
            #[cfg(test)]
            {
                completed_iterations = iteration + 1;
            }
            #[cfg(test)]
            if dofs.first() == Some(&0)
                && std::env::var_os("MUJOCO_PARITY_TRACE_CG_VECTOR").is_some()
            {
                println!(
                    "PARITY_RUST_CG_STATE\titeration={iteration}\tgradient={:?}\tsearch={:?}",
                    &self.gradient[..n],
                    &self.candidate[..n]
                );
            }
            #[cfg(test)]
            let gradient_norm = scale * dot(&self.gradient[..n], &self.gradient[..n]).sqrt();
            let (alpha, improvement) =
                self.step_primal(model, island, scale, bare_mass, iteration as usize);
            #[cfg(test)]
            if std::env::var_os("MUJOCO_PARITY_TRACE_NEWTON").is_some() {
                println!(
                    "PARITY_DETAIL_RUST_CG\tisland_dof={:?}\titeration={iteration}\tgradient={gradient_norm:.17e}\talpha={alpha:.17e}\timprovement={improvement:.17e}",
                    dofs.first()
                );
            }
            #[cfg(test)]
            improvement_trace.push(improvement);
            if alpha == 0.
                || (improvement > 0. && improvement < model.tolerance)
                || iteration + 1 == model.iterations
            {
                break;
            }
            gradient_change.copy_from_slice(&self.gradient[..n]);
            preconditioned_change.copy_from_slice(&preconditioned);
            self.prepare_primal(island, false, bare_mass, None, dense);
            let gradient = &self.gradient[..n];
            let gradient_norm = dot(gradient, gradient).sqrt();
            if scale * gradient_norm < model.tolerance {
                break;
            }
            preconditioned.copy_from_slice(gradient);
            if let Some(factor) = &discrete_factor {
                self.solve_discrete_cg_preconditioner(
                    model,
                    island,
                    gradient,
                    factor,
                    &rod_twist_chains,
                    &mut preconditioned,
                );
            } else if let Some(factor) = &physical_factor {
                reference_solve_ldlt(
                    &factor.0,
                    &factor.1,
                    &factor.2,
                    &factor.3,
                    &mut preconditioned,
                );
            } else {
                unreachable!("CG preconditioner factor must match the selected mass metric");
            }
            for i in 0..n {
                gradient_change[i] = gradient[i] - gradient_change[i];
                preconditioned_change[i] = preconditioned[i] - preconditioned_change[i];
            }
            // Preconditioned Hager–Zhang with a restart when the curvature
            // along the old search direction cannot support conjugacy.
            let direction = &mut self.candidate[..n];
            let curvature = dot(direction, &gradient_change);
            #[cfg(test)]
            let mut hz_terms = None;
            let beta = if curvature < 1e-15 {
                0.
            } else {
                let change_norm = dot(&gradient_change, &preconditioned_change);
                let slope = dot(direction, gradient);
                let y_dot_mgrad = dot(&gradient_change, &preconditioned);
                let beta = (y_dot_mgrad - 2. * (change_norm / curvature) * slope) / curvature;
                let direction_norm = dot(direction, direction).sqrt();
                let lower = -1. / (direction_norm * gradient_norm.min(0.01)).max(1e-15);
                #[cfg(test)]
                {
                    hz_terms = Some((change_norm, slope, y_dot_mgrad, beta, lower));
                }
                beta.max(lower)
            };
            #[cfg(test)]
            if std::env::var_os("MUJOCO_PARITY_TRACE_CG_DIRECTION").is_some() {
                println!(
                    "PARITY_CG_DIRECTION\tisland_dof={:?}\tcurvature={curvature:.17e}\tterms={hz_terms:?}\tbeta={beta:.17e}",
                    dofs.first()
                );
            }
            for (direction, &value) in direction.iter_mut().zip(&preconditioned) {
                *direction = -value + beta * *direction;
            }
            #[cfg(test)]
            if dofs.first() == Some(&0)
                && std::env::var_os("MUJOCO_PARITY_TRACE_CG_VECTOR").is_some()
            {
                println!(
                    "PARITY_RUST_CG_SEARCH_VECTOR\titeration={}\t{:?}",
                    iteration + 1,
                    &self.candidate[..n]
                );
            }
        }
        #[cfg(test)]
        {
            self.solver_iterations_trace.push(completed_iterations);
            self.solver_improvement_trace.push(improvement_trace);
        }
        Ok(())
    }

    pub(super) fn factor_discrete_cg_preconditioner(
        &self,
        model: &Model,
        physical_mass: &DMatrix<f64>,
    ) -> (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>) {
        // Every constraint island uses the same qH factor for this forward
        // dynamics solve. Build it once per solve_rows call, then share it
        // across islands instead of refactoring the global matrix per island.
        let mut qh = physical_mass.clone();
        for dof in 0..model.dofs.len() {
            qh[(dof, dof)] = self.discrete_qh_diagonal(dof);
        }
        reference_ldlt(&qh, model)
    }

    fn effective_flex_cholesky(
        &self,
        model: &Model,
        physical_mass: &DMatrix<f64>,
    ) -> Option<FlexCholesky> {
        if std::env::var_os("MUJOCO_PARITY_TRACE_EFF_CHOL").is_some() {
            for flex in &model.flexes {
                eprintln!(
                    "RUST_EFF_FLEX_META name={} dim={} interp={} grid={} vertices={} elasticity={}",
                    flex.info.name,
                    flex.info.dimension,
                    flex.interpolation,
                    flex.grid.is_some(),
                    flex.vertices.len(),
                    flex.elasticity.is_active()
                );
            }
        }
        let mut covered = Vec::new();
        let mut dof = 0;
        while dof + 3 <= model.dofs.len() {
            if self.discrete_flex_qh_dof[dof..dof + 3]
                .iter()
                .all(|&flag| flag)
            {
                covered.push(dof);
                dof += 3;
            } else {
                dof += 1;
            }
        }
        if covered.is_empty() {
            return None;
        }
        // `discrete_flex_qh_dof` also marks ordinary XYZ slider triples whose
        // diagonal is part of qH. The sparse flex Cholesky only covers triples
        // represented by the compiled flex vertex map; applying it to an
        // unrelated rigid body would overwrite its qH solve and discard
        // cross terms (for example, a tendon coupling to another body).
        let flex_vertex_order: Vec<_> = crate::mjb::flex_order::vertices(model)
            .into_iter()
            .filter_map(|dof| usize::try_from(dof).ok())
            .collect();
        let flex_vertex_dofs: std::collections::BTreeSet<_> =
            flex_vertex_order.iter().copied().collect();
        covered.retain(|dof| flex_vertex_dofs.contains(dof));
        if covered.is_empty() {
            return None;
        }
        let covered_set: std::collections::BTreeSet<_> = covered.iter().copied().collect();
        // Upstream effChol only applies to non-interpolated 1D rods and 2D
        // flexes. Volumetric and grid flexes use the matrix-free/folded path.
        if model
            .flexes
            .iter()
            .any(|flex| flex.interpolation || flex.grid.is_some())
        {
            return None;
        }
        if model.flexes.iter().any(|flex| {
            let covers_dof = flex.vertices.iter().any(|(body_id, _)| {
                model
                    .bodies
                    .get(*body_id)
                    .and_then(|body| model.joints.get(body.joints.start))
                    .is_some_and(|joint| covered_set.contains(&joint.dof))
            });
            covers_dof && flex.info.dimension > 2
        }) {
            return None;
        }
        let mut order: Vec<_> = flex_vertex_order
            .iter()
            .copied()
            .filter(|dof| covered_set.contains(dof))
            .collect();
        for dof in covered {
            if !order.contains(&dof) {
                order.push(dof);
            }
        }
        let block_index: std::collections::BTreeMap<_, _> = order
            .iter()
            .enumerate()
            .map(|(index, &dof)| (dof, index))
            .collect();
        let mut allowed = vec![std::collections::BTreeSet::new(); order.len()];
        let mut connect = |vertices: &[usize], flex_vertices: &[(usize, crate::mjcf::Vec3)]| {
            let blocks: Vec<_> = vertices
                .iter()
                .filter_map(|&vertex| {
                    let (body_id, _) = flex_vertices.get(vertex)?;
                    let body = model.bodies.get(*body_id)?;
                    if body.joints.len() != 3 {
                        return None;
                    }
                    let joints = &model.joints[body.joints.clone()];
                    let [x, y, z] = joints else { return None };
                    if [x.kind, y.kind, z.kind] != [crate::JointKind::Slide; 3]
                        || x.dof + 1 != y.dof
                        || y.dof + 1 != z.dof
                    {
                        return None;
                    }
                    block_index.get(&x.dof).copied()
                })
                .collect();
            for (index, &left) in blocks.iter().enumerate() {
                for &right in &blocks[..index] {
                    if left != right {
                        allowed[left].insert(right);
                        allowed[right].insert(left);
                    }
                }
            }
        };
        for flex in &model.flexes {
            if flex.grid.is_some() || flex.is_rigid() {
                continue;
            }
            for edge in &flex.info.edges {
                connect(edge, &flex.vertices);
            }
            for hinge in &flex.elasticity.rod {
                match hinge.kind {
                    crate::mjb::RodBendKind::Single { .. } => {
                        connect(&[hinge.vertices[0], hinge.vertices[2]], &flex.vertices);
                    }
                    crate::mjb::RodBendKind::Pair { last, .. } => {
                        for pair in [
                            [hinge.vertices[0], hinge.vertices[2]],
                            [hinge.vertices[1], last],
                            [hinge.vertices[0], last],
                        ] {
                            connect(&pair, &flex.vertices);
                        }
                    }
                }
            }
        }
        if allowed.iter().all(std::collections::BTreeSet::is_empty) {
            for p in 0..order.len() {
                for q in 0..p {
                    let coupled = (0..3).any(|a| {
                        (0..3).any(|b| {
                            self.discrete_flex_stiffness[(order[p] + a, order[q] + b)] != 0.
                        })
                    });
                    if coupled {
                        allowed[p].insert(q);
                        allowed[q].insert(p);
                    }
                }
            }
        }
        let (symbolic_pattern, descendants) = effective_flex_symbolic(&allowed);
        let factor_pattern: Vec<std::collections::BTreeSet<_>> = symbolic_pattern
            .iter()
            .map(|row| row.iter().copied().collect())
            .collect();
        if std::env::var_os("MUJOCO_PARITY_TRACE_EFF_CHOL").is_some() {
            eprintln!("RUST_EFF_CHOL blocks={} order={:?}", order.len(), order);
        }
        let dofs: Vec<_> = order
            .iter()
            .flat_map(|&start| [start, start + 1, start + 2])
            .collect();
        let blocks = order.len();
        let dimension = dofs.len();
        let mut lower = DMatrix::zeros(dimension, dimension);

        // effCholFill stores the lower triangle of each diagonal 3x3 K block
        // and adds the covered physical mass block.
        for p in 0..blocks {
            let start = order[p];
            for a in 0..3 {
                for b in 0..=a {
                    lower[(3 * p + a, 3 * p + b)] =
                        self.discrete_flex_stiffness[(start + a, start + b)];
                    lower[(3 * p + a, 3 * p + b)] += physical_mass[(start + a, start + b)];
                }
            }
        }
        // Off-diagonal K blocks are kept when they occur in the symbolic
        // factor. Missing blocks are replaced by absolute row and column sums.
        for p in 0..blocks {
            for q in 0..p {
                if factor_pattern[p].contains(&q) {
                    for a in 0..3 {
                        for b in 0..3 {
                            lower[(3 * p + a, 3 * q + b)] =
                                self.discrete_flex_stiffness[(order[p] + a, order[q] + b)];
                        }
                    }
                } else {
                    for a in 0..3 {
                        for b in 0..3 {
                            let value =
                                self.discrete_flex_stiffness[(order[p] + a, order[q] + b)].abs();
                            lower[(3 * p + a, 3 * p + a)] += value;
                            lower[(3 * q + b, 3 * q + b)] += value;
                        }
                    }
                }
            }
        }
        let factor_input = lower.clone();

        // Port of effCholNumericBlocked over a dense block workspace. The
        // symbolic pattern still controls which 3x3 blocks participate.
        for p in (0..blocks).rev() {
            let mut d00 = lower[(3 * p, 3 * p)];
            let mut d10 = lower[(3 * p + 1, 3 * p)];
            let mut d11 = lower[(3 * p + 1, 3 * p + 1)];
            let mut d20 = lower[(3 * p + 2, 3 * p)];
            let mut d21 = lower[(3 * p + 2, 3 * p + 1)];
            let mut d22 = lower[(3 * p + 2, 3 * p + 2)];
            for &r in &descendants[p] {
                let q00 = lower[(3 * r, 3 * p)];
                let q01 = lower[(3 * r, 3 * p + 1)];
                let q02 = lower[(3 * r, 3 * p + 2)];
                let q10 = lower[(3 * r + 1, 3 * p)];
                let q11 = lower[(3 * r + 1, 3 * p + 1)];
                let q12 = lower[(3 * r + 1, 3 * p + 2)];
                let q20 = lower[(3 * r + 2, 3 * p)];
                let q21 = lower[(3 * r + 2, 3 * p + 1)];
                let q22 = lower[(3 * r + 2, 3 * p + 2)];
                d00 -= q00 * q00 + q10 * q10 + q20 * q20;
                d10 -= q01 * q00 + q11 * q10 + q21 * q20;
                d20 -= q02 * q00 + q12 * q10 + q22 * q20;
                d11 -= q01 * q01 + q11 * q11 + q21 * q21;
                d21 -= q02 * q01 + q12 * q11 + q22 * q21;
                d22 -= q02 * q02 + q12 * q12 + q22 * q22;
                for &q in &factor_pattern[p] {
                    if !factor_pattern[r].contains(&q) {
                        continue;
                    }
                    for b in 0..3 {
                        let y0 = lower[(3 * r, 3 * q + b)];
                        let y1 = lower[(3 * r + 1, 3 * q + b)];
                        let y2 = lower[(3 * r + 2, 3 * q + b)];
                        lower[(3 * p, 3 * q + b)] -= q00 * y0 + q10 * y1 + q20 * y2;
                        lower[(3 * p + 1, 3 * q + b)] -= q01 * y0 + q11 * y1 + q21 * y2;
                        lower[(3 * p + 2, 3 * q + b)] -= q02 * y0 + q12 * y1 + q22 * y2;
                    }
                }
            }
            lower[(3 * p, 3 * p)] = d00;
            lower[(3 * p + 1, 3 * p)] = d10;
            lower[(3 * p + 1, 3 * p + 1)] = d11;
            lower[(3 * p + 2, 3 * p)] = d20;
            lower[(3 * p + 2, 3 * p + 1)] = d21;
            lower[(3 * p + 2, 3 * p + 2)] = d22;
            for a in (0..3).rev() {
                let diagonal = lower[(3 * p + a, 3 * p + a)];
                if diagonal <= 0. {
                    return None;
                }
                let root = diagonal.sqrt();
                let inv = 1. / root;
                for &q in &factor_pattern[p] {
                    for b in 0..3 {
                        lower[(3 * p + a, 3 * q + b)] *= inv;
                    }
                }
                for b in 0..a {
                    lower[(3 * p + a, 3 * p + b)] *= inv;
                }
                lower[(3 * p + a, 3 * p + a)] = root;
                for e in 0..a {
                    let le = lower[(3 * p + a, 3 * p + e)];
                    for &q in &factor_pattern[p] {
                        for b in 0..3 {
                            lower[(3 * p + e, 3 * q + b)] -= le * lower[(3 * p + a, 3 * q + b)];
                        }
                    }
                    for b in 0..=e {
                        lower[(3 * p + e, 3 * p + b)] -= le * lower[(3 * p + a, 3 * p + b)];
                    }
                }
            }
        }
        let pattern = symbolic_pattern;
        if std::env::var_os("MUJOCO_PARITY_TRACE_EFF_CHOL_MATRIX").is_some() {
            static LOG_FACTOR: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !LOG_FACTOR.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("RUST_FLEX_FACTOR order={order:?} dimension={dimension}");
                for row in 0..dimension {
                    let values: Vec<_> =
                        (0..dimension).map(|column| lower[(row, column)]).collect();
                    eprintln!("RUST_FLEX_FACTOR_ROW {row} {values:?}");
                    let input: Vec<_> = (0..dimension)
                        .map(|column| factor_input[(row, column)])
                        .collect();
                    eprintln!("RUST_FLEX_INPUT_ROW {row} {input:?}");
                }
                eprintln!("RUST_FLEX_FACTOR_PATTERN {pattern:?}");
                eprintln!("RUST_FLEX_FACTOR_DESC {descendants:?}");
                for (p, &start) in order.iter().enumerate() {
                    let components: Vec<_> = (0..3)
                        .map(|a| {
                            (
                                self.discrete_flex_stiffness[(start + a, start + a)],
                                physical_mass[(start + a, start + a)],
                                factor_input[(3 * p + a, 3 * p + a)],
                            )
                        })
                        .collect();
                    eprintln!("RUST_FLEX_INPUT_DIAG {p} {start} {components:?}");
                }
            }
        }
        Some(FlexCholesky {
            dofs,
            pattern,
            lower,
        })
    }

    fn solve_discrete_cg_preconditioner(
        &self,
        model: &Model,
        island: &Island,
        gradient: &[f64],
        factor: &(Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>),
        rod_twist_chains: &[(Vec<usize>, Vec<f64>)],
        result: &mut [f64],
    ) {
        let mut rhs = vec![0.; model.dofs.len()];
        for (local, &dof) in island.dofs.iter().enumerate() {
            if self.discrete_backbone_diagonal[dof] <= self.discrete_diagonal[dof] {
                rhs[dof] = gradient[local];
            }
        }
        let (row_adr, columns, qld, inverse_diagonal) = factor;
        reference_solve_ldlt(row_adr, columns, qld, inverse_diagonal, &mut rhs);

        let nv = self.qvel.len();
        for (local, &dof) in island.dofs.iter().enumerate() {
            if self.discrete_backbone_diagonal[dof] > self.discrete_diagonal[dof] {
                let mut folded = 0.;
                for &row_id in &island.rows {
                    let constraint = self.constraints[row_id];
                    if constraint.inverse_regularizer != 0. {
                        let jacobian = self.jacobian.dense()[row_id * nv + dof];
                        folded += constraint.inverse_regularizer * jacobian * jacobian;
                    }
                }
                // MuJoCo folds passive-contact and efc diagonals into the
                // physical/effective damping diagonal before adding efm_K.
                // Keep that order for covered flex triples: the preassembled
                // qH diagonal adds flex stiffness first and can differ by an
                // ULP on long CG solves.
                let (base, stiffness) = if self.discrete_flex_qh_dof[dof] {
                    (
                        self.discrete_diagonal[dof],
                        self.discrete_flex_diagonal[dof],
                    )
                } else {
                    (self.mass[(dof, dof)], 0.)
                };
                let diagonal = folded_flex_diagonal(base, folded, stiffness);
                let inverse = 1. / diagonal.max(1e-15);
                result[local] = gradient[local] * inverse;
            } else {
                result[local] = rhs[dof];
            }
        }
        self.apply_discrete_rod_twist_chains(rod_twist_chains, &island.dofs, gradient, result);
    }

    fn discrete_rod_twist_chains(&self, model: &Model) -> Vec<(Vec<usize>, Vec<f64>)> {
        if !model.springs_enabled && !model.dampers_enabled {
            return Vec::new();
        }
        let nv = model.dofs.len();
        let (mass_row_adr, _, _, _) = reference_ldlt(&self.mass, model);
        let mut parent = vec![None; nv];
        for body in model.bodies.iter().skip(1) {
            let body_dofs = model.joints[body.joints.clone()]
                .iter()
                .map(|joint| joint.dofs().len())
                .sum::<usize>();
            let previous = body.ancestors.len().saturating_sub(body_dofs);
            let mut previous_dof = (previous > 0).then(|| body.ancestors[previous - 1]);
            for joint in &model.joints[body.joints.clone()] {
                for dof in joint.dofs() {
                    parent[dof] = previous_dof;
                    previous_dof = Some(dof);
                }
            }
        }
        let mut root = vec![0; nv];
        let mut tree_size = vec![0; nv];
        for dof in 0..nv {
            let mut ancestor = dof;
            while let Some(previous) = parent[ancestor] {
                ancestor = previous;
            }
            root[dof] = ancestor;
            tree_size[ancestor] += 1;
        }

        let mut chains = Vec::new();
        for flex in &model.flexes {
            let Some(chain) = &flex.elasticity.rod_chain else {
                continue;
            };
            let Some(first) = chain.joints.iter().position(Option::is_some) else {
                continue;
            };
            let last = chain.joints.iter().rposition(Option::is_some).unwrap();
            if chain.joints[first..=last].iter().any(Option::is_none) {
                continue;
            }
            let dofs: Vec<_> = chain.joints[first..=last]
                .iter()
                .map(|joint| model.joints[joint.unwrap()].dof)
                .collect();
            if dofs.iter().any(|&dof| {
                mass_row_adr[dof + 1] - mass_row_adr[dof] != 1 || tree_size[root[dof]] != 1
            }) {
                continue;
            }
            let spring = if model.springs_enabled {
                model.timestep * model.timestep
            } else {
                0.
            };
            let damping = if model.dampers_enabled {
                model.timestep
            } else {
                0.
            };
            let off = (first..last)
                .map(|hinge| {
                    let torsion = match flex.elasticity.rod[hinge].kind {
                        crate::mjb::RodBendKind::Single { torsion, .. } => torsion,
                        _ => 0.,
                    };
                    -((spring + damping * flex.elasticity.damping) * 2. * torsion)
                })
                .collect();
            chains.push((dofs, off));
        }
        chains
    }

    fn apply_discrete_rod_twist_chains(
        &self,
        chains: &[(Vec<usize>, Vec<f64>)],
        dof_map: &[usize],
        rhs: &[f64],
        result: &mut [f64],
    ) {
        for (dofs, off) in chains {
            let positions: Vec<_> = dofs
                .iter()
                .map(|dof| dof_map.iter().position(|&mapped| mapped == *dof))
                .collect();
            if positions.iter().any(Option::is_none) {
                continue;
            }
            let positions: Vec<_> = positions.into_iter().map(Option::unwrap).collect();
            let mut diagonal: Vec<_> = dofs
                .iter()
                .map(|&dof| self.discrete_diagonal[dof].max(1e-15))
                .collect();
            let mut z: Vec<_> = positions.iter().map(|&local| rhs[local]).collect();
            let mut off = off.clone();
            for k in 0..off.len() {
                let lk = off[k] / diagonal[k];
                off[k] = lk;
                diagonal[k + 1] = (diagonal[k + 1] - lk * lk * diagonal[k]).max(1e-15);
                z[k + 1] -= lk * z[k];
            }
            let final_index = z.len() - 1;
            z[final_index] /= diagonal[final_index];
            for k in (0..final_index).rev() {
                z[k] = z[k] / diagonal[k] - off[k] * z[k + 1];
            }
            for (local, value) in positions.into_iter().zip(z) {
                result[local] = value;
            }
        }
    }

    fn solve_discrete_effective_preconditioner(
        &self,
        factor: &(Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>),
        rod_twist_chains: &[(Vec<usize>, Vec<f64>)],
        flex_cholesky: Option<&FlexCholesky>,
        dof_map: &[usize],
        rhs: &[f64],
        result: &mut [f64],
    ) {
        result.copy_from_slice(rhs);
        if let Some(cholesky) = flex_cholesky {
            for &dof in &cholesky.dofs {
                result[dof] = 0.;
            }
        }
        reference_solve_ldlt(&factor.0, &factor.1, &factor.2, &factor.3, result);
        self.apply_discrete_rod_twist_chains(rod_twist_chains, dof_map, rhs, result);
        if let Some(cholesky) = flex_cholesky {
            cholesky.solve_overwrite(rhs, result);
        }
    }

    pub(super) fn factor_cg_mass(
        &mut self,
        dofs: &[usize],
        bare_mass: Option<&DMatrix<f64>>,
        include_flex_diagonal: bool,
    ) -> Result<(), String> {
        self.fill_cg_mass(dofs, bare_mass, include_flex_diagonal);
        self.inertia_factor
            .factor_prefix(&mut self.factor, dofs.len())
    }

    fn fill_cg_mass(
        &mut self,
        dofs: &[usize],
        bare_mass: Option<&DMatrix<f64>>,
        include_flex_diagonal: bool,
    ) {
        let physical_mass = bare_mass.unwrap_or(&self.mass);
        // Continuous CG uses the physical mass factor. Under discrete dynamics,
        // the effective diagonal joins the physical mass's off-diagonal terms.
        for (i, &row) in dofs.iter().enumerate() {
            for (j, &column) in dofs[..=i].iter().enumerate() {
                self.factor[(i, j)] = physical_mass[(row, column)];
            }
            if bare_mass.is_some() {
                self.factor[(i, i)] = if include_flex_diagonal {
                    self.discrete_backbone_diagonal[row]
                } else {
                    self.discrete_diagonal[row]
                };
            }
        }
    }

    pub(super) fn has_discrete_cg_couplings(&self, model: &Model) -> bool {
        // The native solver reserves tendon terms for the whole step even
        // when a tendon is currently inside its spring deadband.
        self.discrete_coupled_dofs.contains(&true)
            || model.flexes.iter().any(|flex| flex.elasticity.is_active())
            || model.tendons.iter().any(|tendon| {
                (model.springs_enabled && tendon.stiffness != [0.; 3])
                    || (model.dampers_enabled && tendon.damping != [0.; 3])
            })
            || (model.dampers_enabled
                && model.actuators.iter().any(|actuator| {
                    actuator.damping != [0.; 3]
                        && matches!(
                            actuator.transmission.target(),
                            Some(Transmission::Tendon(_))
                        )
                }))
    }

    /// Solve in the effective metric, applying the authored iteration budget.
    /// When the solve is truncated, retain the current iterate.
    pub(super) fn solve_effective_pcg(
        &mut self,
        model: &Model,
        physical_mass: &DMatrix<f64>,
        mut residual: Vec<f64>,
        include_flex_diagonal: bool,
    ) -> Result<(), String> {
        #[cfg(test)]
        {
            self.effective_pcg_preconditioner_trace.clear();
            self.effective_pcg_preconditioner_inverse_trace.clear();
        }
        self.acceleration.fill(0.);
        let norm_squared = dot(&residual, &residual);
        if model.iterations == 0 || norm_squared <= 1e-15 {
            return Ok(());
        }
        let n = residual.len();
        let grid_rows = self.discrete_simple_grid_rows.clone();
        let mut factored = false;
        if let Some(pattern) = &self.sheet_metric
            && pattern.covers(&self.discrete_coupled_dofs)
        {
            pattern.fill(
                &mut self.factor,
                &self.mass,
                physical_mass,
                &self.discrete_diagonal,
            );
            factored = self.inertia_factor.factor(&mut self.factor).is_ok();
        }
        if !factored {
            self.factor_cg_mass(
                &(0..n).collect::<Vec<_>>(),
                Some(physical_mass),
                include_flex_diagonal,
            )?;
        }
        // Direct sheet metrics use their specialized effective factor. Other
        // active flex metrics use MuJoCo's qH sparse LDL preconditioner.
        let discrete_factor =
            (!factored).then(|| self.factor_discrete_cg_preconditioner(model, physical_mass));
        let rod_twist_chains = discrete_factor
            .as_ref()
            .map(|_| self.discrete_rod_twist_chains(model))
            .unwrap_or_default();
        let flex_cholesky = discrete_factor
            .as_ref()
            .and_then(|_| self.effective_flex_cholesky(model, physical_mass));
        #[cfg(test)]
        if self.cg_preconditioner_factor_trace.is_empty()
            && let Some((row_adr, columns, factor, inverse_diagonal)) = &discrete_factor
        {
            let nv = model.dofs.len();
            self.cg_preconditioner_factor_trace.resize(nv * nv + nv, 0.);
            for row in 0..nv {
                for address in row_adr[row]..row_adr[row + 1] {
                    self.cg_preconditioner_factor_trace[row * nv + columns[address]] =
                        factor[address];
                }
            }
            self.cg_preconditioner_factor_trace[nv * nv..].copy_from_slice(inverse_diagonal);
        }
        let effective_metric = if grid_rows.is_some() {
            self.discrete_metric_without_grid.as_ref().unwrap()
        } else {
            &self.mass
        };
        #[cfg(test)]
        if std::env::var_os("MUJOCO_PARITY_TRACE_PRECONDITIONER_INVERSE").is_some() {
            let global_dofs: Vec<_> = (0..n).collect();
            for column in 0..n {
                let mut basis = vec![0.; n];
                basis[column] = 1.;
                if let Some(factor) = &discrete_factor {
                    let basis_rhs = basis.clone();
                    self.solve_discrete_effective_preconditioner(
                        factor,
                        &rod_twist_chains,
                        flex_cholesky.as_ref(),
                        &global_dofs,
                        &basis_rhs,
                        &mut basis,
                    );
                } else {
                    self.inertia_factor.solve(&self.factor, &mut basis);
                }
                self.effective_pcg_preconditioner_inverse_trace
                    .extend(basis);
            }
        }
        let threshold = model.tolerance.powi(2) * norm_squared;
        let global_dofs: Vec<_> = (0..n).collect();
        self.gradient.copy_from_slice(&residual);
        if let Some(factor) = &discrete_factor {
            let mut preconditioned = self.gradient.clone();
            self.solve_discrete_effective_preconditioner(
                factor,
                &rod_twist_chains,
                flex_cholesky.as_ref(),
                &global_dofs,
                &residual,
                &mut preconditioned,
            );
            self.gradient = preconditioned;
        } else {
            self.inertia_factor.solve(&self.factor, &mut self.gradient);
        }
        #[cfg(test)]
        {
            self.effective_pcg_preconditioner_trace = self.gradient.clone();
        }
        self.candidate.copy_from_slice(&self.gradient);
        let mut residual_metric = dot(&residual, &self.gradient);
        let physical_mass_columns = (0..n)
            .map(|row| {
                (0..row)
                    .filter(|&column| physical_mass[(row, column)] != 0.)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let effective_delta_columns = (0..n)
            .map(|row| {
                (0..n)
                    .filter(|&column| {
                        effective_metric[(row, column)] != physical_mass[(row, column)]
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        for _ in 0..model.iterations {
            let mut product = self.effective_metric_product(
                effective_metric,
                physical_mass,
                &physical_mass_columns,
                &effective_delta_columns,
                &self.candidate[..n],
            );
            if let Some(rows) = &grid_rows {
                self.add_simple_grid_metric_product(rows, &self.candidate[..n], &mut product);
            }
            self.gradient.copy_from_slice(&product);
            let direction = &self.candidate;
            let curvature = dot(direction, &self.gradient);
            if curvature <= 0. {
                break;
            }
            let alpha = residual_metric / curvature;
            for i in 0..n {
                self.acceleration[i] += alpha * direction[i];
                residual[i] -= alpha * self.gradient[i];
            }
            if dot(&residual, &residual) < threshold {
                break;
            }
            self.gradient.copy_from_slice(&residual);
            if let Some(factor) = &discrete_factor {
                let mut preconditioned = self.gradient.clone();
                self.solve_discrete_effective_preconditioner(
                    factor,
                    &rod_twist_chains,
                    flex_cholesky.as_ref(),
                    &global_dofs,
                    &residual,
                    &mut preconditioned,
                );
                self.gradient = preconditioned;
            } else {
                self.inertia_factor.solve(&self.factor, &mut self.gradient);
            }
            let next = dot(&residual, &self.gradient);
            let beta = next / residual_metric;
            for (value, &metric_residual) in self.candidate.iter_mut().zip(&self.gradient) {
                *value = metric_residual + beta * *value;
            }
            residual_metric = next;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{dot, folded_flex_diagonal};

    #[test]
    fn dot_uses_mujoco_four_lane_reduction_and_scalar_tail() {
        let values = [1.0e16, 1., -1.0e16, 1., 1.];
        assert_eq!(dot(&values, &[1.; 5]), 3.);
    }

    #[test]
    fn covered_flex_preconditioner_folds_constraints_before_stiffness() {
        let base = 1.;
        let constraints = f64::EPSILON / 2.;
        let stiffness = f64::EPSILON;

        let native_order = folded_flex_diagonal(base, constraints, stiffness);
        let preassembled_qh_order = (base + stiffness) + constraints;

        assert_eq!(native_order.to_bits(), (base + stiffness).to_bits());
        assert_ne!(native_order.to_bits(), preassembled_qh_order.to_bits());
    }
}
