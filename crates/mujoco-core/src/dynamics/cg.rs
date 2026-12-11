use nalgebra::DMatrix;

use super::{Data, Model, Transmission, dot, factor_prefix, islands::Island, solve_factored};

impl Data {
    pub(super) fn solve_cg(
        &mut self,
        model: &Model,
        island: &Island,
        bare_mass: Option<&DMatrix<f64>>,
    ) -> Result<(), String> {
        if model.iterations == 0 {
            return Ok(());
        }
        let dofs = &island.dofs;
        let n = dofs.len();
        let physical_mass = bare_mass.unwrap_or(&self.mass);
        let trace = dofs
            .iter()
            .map(|&dof| physical_mass[(dof, dof)])
            .sum::<f64>();
        let scale = 1. / trace.max(1e-15);
        let folded_flex = bare_mass.is_some() && model.uses_interpolated_stretch();
        self.fill_cg_mass(dofs, bare_mass, folded_flex);
        if folded_flex {
            // The standalone flex DOFs use the passive-contact and constraint
            // diagonals in addition to the smooth effective metric.
            let nv = self.qvel.len();
            for (i, &dof) in dofs.iter().enumerate() {
                if self.discrete_backbone_diagonal[dof] > self.discrete_diagonal[dof] {
                    self.factor[(i, i)] = self.mass[(dof, dof)]
                        + island
                            .rows
                            .iter()
                            .map(|&row| {
                                self.constraints[row].inverse_regularizer
                                    * self.rows[row * nv + dof].powi(2)
                            })
                            .sum::<f64>();
                }
            }
        }
        factor_prefix(&mut self.factor, n)?;
        self.prepare_primal(island, false);

        let gradient = &self.gradient[..n];
        let mut preconditioned = gradient.to_vec();
        solve_factored(&self.factor, &mut preconditioned);
        let gap = (0.5 * scale * dot(gradient, &preconditioned)).max(0.);
        if gap < model.tolerance
            && (bare_mass.is_none() || scale * dot(gradient, gradient).sqrt() < model.tolerance)
        {
            return Ok(());
        }
        for (direction, &value) in self.candidate[..n].iter_mut().zip(&preconditioned) {
            *direction = -value;
        }

        let mut gradient_change = vec![0.; n];
        let mut preconditioned_change = vec![0.; n];
        for iteration in 0..model.iterations {
            let (alpha, improvement) = self.step_primal(model, island, scale);
            if alpha == 0.
                || (improvement > 0. && improvement < model.tolerance)
                || iteration + 1 == model.iterations
            {
                break;
            }
            gradient_change.copy_from_slice(&self.gradient[..n]);
            preconditioned_change.copy_from_slice(&preconditioned);
            self.prepare_primal(island, false);
            let gradient = &self.gradient[..n];
            let gradient_norm = dot(gradient, gradient).sqrt();
            if scale * gradient_norm < model.tolerance {
                break;
            }
            preconditioned.copy_from_slice(gradient);
            solve_factored(&self.factor, &mut preconditioned);
            for i in 0..n {
                gradient_change[i] = gradient[i] - gradient_change[i];
                preconditioned_change[i] = preconditioned[i] - preconditioned_change[i];
            }

            // Preconditioned Hager–Zhang with a restart when the curvature
            // along the old search direction cannot support conjugacy.
            let direction = &mut self.candidate[..n];
            let curvature = dot(direction, &gradient_change);
            let beta = if curvature < 1e-15 {
                0.
            } else {
                let change_norm = dot(&gradient_change, &preconditioned_change);
                let slope = dot(direction, gradient);
                let beta = (dot(&gradient_change, &preconditioned)
                    - 2. * change_norm / curvature * slope)
                    / curvature;
                let direction_norm = dot(direction, direction).sqrt();
                let lower = -1. / (direction_norm * gradient_norm.min(0.01)).max(1e-15);
                beta.max(lower)
            };
            for (direction, &value) in direction.iter_mut().zip(&preconditioned) {
                *direction = -value + beta * *direction;
            }
        }
        Ok(())
    }

    pub(super) fn factor_cg_mass(
        &mut self,
        dofs: &[usize],
        bare_mass: Option<&DMatrix<f64>>,
        include_flex_diagonal: bool,
    ) -> Result<(), String> {
        self.fill_cg_mass(dofs, bare_mass, include_flex_diagonal);
        factor_prefix(&mut self.factor, dofs.len())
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
        self.acceleration.fill(0.);
        let norm_squared = dot(&residual, &residual);
        if model.iterations == 0 || norm_squared <= 1e-15 {
            return Ok(());
        }
        let n = residual.len();
        self.factor_cg_mass(
            &(0..n).collect::<Vec<_>>(),
            Some(physical_mass),
            include_flex_diagonal,
        )?;
        let threshold = model.tolerance.powi(2) * norm_squared;
        self.gradient.copy_from_slice(&residual);
        solve_factored(&self.factor, &mut self.gradient);
        self.candidate.copy_from_slice(&self.gradient);
        let mut residual_metric = dot(&residual, &self.gradient);
        for _ in 0..model.iterations {
            let direction = &self.candidate;
            for (i, product) in self.gradient.iter_mut().enumerate() {
                *product = (0..n).map(|j| self.mass[(i, j)] * direction[j]).sum();
            }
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
            solve_factored(&self.factor, &mut self.gradient);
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
