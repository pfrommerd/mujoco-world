use crate::DynamicsSkip;
use nalgebra::{DMatrix, SVector};

use super::{Data, Integrator, Model, dual::read_primal_forces};

impl Data {
    pub(crate) fn inverse_skip(
        &mut self,
        model: &Model,
        acceleration: &[f64],
        skip: DynamicsSkip,
        skip_sensors: bool,
        callbacks: &mut super::EvaluationCallbacks<'_>,
    ) -> Result<(), String> {
        let result = self.inverse_pass(
            model,
            acceleration,
            skip,
            (!skip_sensors).then_some((callbacks, false)),
        );
        self.inverse_force = result?;
        Ok(())
    }

    pub(crate) fn inverse_fd(
        &mut self,
        model: &Model,
        acceleration: &[f64],
        eps: f64,
        subtract: bool,
        callbacks: &mut super::EvaluationCallbacks<'_>,
    ) -> Result<crate::InverseDerivatives, String> {
        use crate::SensorStage::{Acceleration, Position, Velocity};
        if model.integrator == Integrator::RungeKutta || model.sleep || model.noslip_iterations != 0
        {
            return Err(
                "Inverse derivatives do not support RK4, sleeping or the no-slip solver".into(),
            );
        }
        if model.ipc && model.discrete_inverse_enabled {
            return Err("Discrete inverse dynamics is not supported with IPC".into());
        }
        let n = model.nv;
        let mut entries = Vec::new();
        for body in &model.bodies {
            for joint in &model.joints[body.joints.clone()] {
                for row in joint.dofs() {
                    if body.simple == 0 {
                        entries.extend(
                            body.ancestors
                                .iter()
                                .copied()
                                .take_while(|&col| col < row)
                                .map(|col| [row, col]),
                        );
                    }
                    entries.push([row, row]);
                }
            }
        }
        let mut out = crate::InverseDerivatives::zeros(n, self.sensordata.len(), entries)?;
        if n == 0 {
            return Ok(out);
        }
        let q = self.qpos.clone();
        let v = self.qvel.clone();
        let mut a = acceleration.to_vec();
        let mut direction = vec![0.; n];
        let force =
            self.inverse_pass(model, &a, DynamicsSkip::None, Some((callbacks, subtract)))?;
        let sensors = self.sensordata.clone();
        let mass = out
            .mass_entries
            .iter()
            .map(|&[i, j]| self.mass[(i, j)])
            .collect::<Vec<_>>();
        let diff = |dst: &mut [f64], row: usize, base: &[f64], values: &[f64]| {
            let start = row * base.len();
            for ((slot, x), y) in dst[start..].iter_mut().zip(base).zip(values) {
                *slot = (y - x) / eps;
            }
        };
        for (stage, df, ds) in [
            (Acceleration, &mut out.df_da, &mut out.ds_da),
            (Velocity, &mut out.df_dv, &mut out.ds_dv),
            (Position, &mut out.df_dq, &mut out.ds_dq),
        ] {
            for i in 0..n {
                self.qpos.copy_from_slice(&q);
                self.qvel.copy_from_slice(&v);
                a.copy_from_slice(acceleration);
                match stage {
                    Acceleration => a[i] += eps,
                    Velocity => self.qvel[i] += eps,
                    Position => {
                        direction[i] = 1.;
                        super::integrate_pos(model, &mut self.qpos, &direction, eps);
                        direction[i] = 0.;
                    }
                }
                let perturbed = self.inverse_pass(
                    model,
                    &a,
                    match stage {
                        Position => DynamicsSkip::None,
                        Velocity => DynamicsSkip::Position,
                        Acceleration => DynamicsSkip::Velocity,
                    },
                    Some((callbacks, subtract)),
                )?;
                diff(df, i, &force, &perturbed);
                diff(ds, i, &sensors, &self.sensordata);
                if stage == Position {
                    for (k, &[r, c]) in out.mass_entries.iter().enumerate() {
                        out.dm_dq[i * mass.len() + k] = (self.mass[(r, c)] - mass[k]) / eps;
                    }
                }
            }
        }
        Ok(out)
    }

    pub(super) fn factor_inverse_metric(&mut self, model: &Model) -> Result<(), String> {
        self.factor.copy_from(&self.mass);
        if let Some(mut metric) = self.discrete_metric.take() {
            self.smooth_force.fill(0.);
            if model.actuation_enabled && model.solver != super::Solver::ProjectedGaussSeidel {
                self.refresh_inverse_actuator_derivatives(model);
            }
            self.build_discrete_metric(model, &mut metric);
            self.discrete_metric = Some(metric);
        }
        if self.discrete_metric.is_some() {
            self.inertia_factor.factor(&mut self.factor)?;
        } else if let Some(id) =
            self.inertia_factor
                .factor_mass(&mut self.factor, &self.mass, false)?
        {
            self.record_warning(crate::WarningKind::Inertia, id as i32);
        }
        Ok(())
    }

    pub(crate) fn inv_constraint(&mut self) {
        self.dual_force.resize(self.constraints.len(), 0.);
        read_primal_forces(
            &self.constraints,
            self.jacobian.dense(),
            &self.qacc,
            &mut self.dual_force,
        );
        self.refresh_constraint_force();
    }

    fn inverse_pass(
        &mut self,
        model: &Model,
        acceleration: &[f64],
        skip: DynamicsSkip,
        mut sample: Option<(&mut super::EvaluationCallbacks<'_>, bool)>,
    ) -> Result<Vec<f64>, String> {
        use crate::SensorStage::{Acceleration, Position, Velocity};
        let saved_acceleration = usize::from(model.discrete_inverse_enabled) * model.nv
            * size_of::<f64>();
        model.check_rne_workspace(24 + saved_acceleration)?;
        self.discrete_smooth_shift = None;
        match skip {
            DynamicsSkip::None => {
                self.potential_energy_valid = false;
                self.kinematics_with_wake(model, true);
                self.detect_inverse_contacts(model);
            }
            DynamicsSkip::Position => self.velocity_kinematics(model),
            DynamicsSkip::Velocity => {}
        }
        // Acceleration-only evaluations can reuse the assembled Jacobian and
        // reference terms. Discrete metrics also depend on control inputs.
        let mut passive_before_contacts = None;
        if skip != DynamicsSkip::Velocity || self.discrete_metric.is_some() {
            let sleeping_forces = self.cache_sleeping_passive_forces();
            self.refresh_smooth_dynamics(model, false, skip == DynamicsSkip::None);
            if skip == DynamicsSkip::None {
                self.mark_mass_factored();
                self.discrete_position_metric_ready = self.discrete_metric.is_some();
                self.discrete_backbone_reserved = self.reserves_discrete_backbone(model);
                self.discrete_velocity_prepared = self.discrete_position_metric_ready;
            }
            if skip != DynamicsSkip::None {
                self.apply_prepared_contact_forces();
                if skip == DynamicsSkip::Position {
                    self.refresh_constraint_velocities(model);
                }
            }
            self.restore_sleeping_passive_forces(sleeping_forces);
            if !acceleration.is_empty() {
                self.factor_inverse_metric(model)?;
                if self.discrete_metric.is_some() {
                    passive_before_contacts = Some(self.passive.clone());
                }
                // Inverse position assembles existing contacts without the
                // collision and equality wake-and-retry passes from forward.
                if skip == DynamicsSkip::None {
                    self.assemble_contact_rows(model, super::RowStage::InversePosition)?;
                } else if self.discrete_metric.is_some() {
                    self.apply_prepared_flex_contact_metric(model);
                    self.refresh_discrete_constraint_references(model);
                }
            }
        }
        if skip == DynamicsSkip::None {
            if let Some((callbacks, _)) = sample.as_mut() {
                self.evaluate_sensor_stage(model, Position, callbacks.sensor.as_deref_mut())?;
            }
            if model.energy_enabled {
                self.energy_pos(model);
            }
        }
        if skip != DynamicsSkip::Velocity {
            // Position sensors can read the prior kinetic cache. The velocity
            // stage invalidates it before computing automatic energy.
            self.kinetic_energy_valid = false;
            self.subtree_motion.take();
            if let Some((callbacks, _)) = sample.as_mut() {
                self.evaluate_sensor_stage(model, Velocity, callbacks.sensor.as_deref_mut())?;
            }
            if model.energy_enabled {
                self.energy_vel();
            }
        }
        if let Some((callbacks, subtract)) = sample.as_mut() {
            if *subtract {
                self.actuation(model, callbacks.actuator.as_deref_mut());
                self.joint_actuator_force.copy_from_slice(&self.candidate);
                if self.discrete_metric.is_some()
                    && model.actuation_enabled
                    && !model.actuators.is_empty()
                    && model.solver != super::Solver::ProjectedGaussSeidel
                {
                    // Actuation can change which force limits are active. Rebuild
                    // the inverse metric with those limits applied.
                    self.factor_inverse_metric(model)?;
                    self.apply_prepared_flex_contact_metric(model);
                    self.refresh_discrete_constraint_references(model);
                }
            }
        }
        self.check_deferred_projection(model, false)?;
        let saved = std::mem::replace(&mut self.qacc, acceleration.to_vec());
        let result = if acceleration.is_empty() {
            Ok((Vec::new(), Vec::new()))
        } else {
            self.inverse_inertia(model)
        };
        self.qacc = saved;
        let (mut force, acceleration) = result?;
        let passive = passive_before_contacts.as_ref().unwrap_or(&self.passive);
        for (i, force) in force.iter_mut().enumerate() {
            let shift = if passive_before_contacts.is_some() {
                self.smooth_force[i]
            } else {
                0.
            };
            *force += self.bias[i] - passive[i] - shift;
            if self.sleep.as_ref().is_some_and(|sleep| sleep.dof_asleep(i)) {
                // Inverse forces include the armature contribution on every
                // DOF of an awake tendon. The published bias cache skips sleepers.
                *force += self
                    .tendons
                    .iter()
                    .map(|tendon| tendon.moment[i] * (tendon.effective_armature * tendon.bias))
                    .sum::<f64>();
            }
        }
        let mut constraints = vec![0.; self.constraints.len()];
        read_primal_forces(
            &self.constraints,
            self.jacobian.dense(),
            &acceleration,
            &mut constraints,
        );
        for (row, scalar) in self
            .jacobian
            .dense()
            .chunks_exact(force.len().max(1))
            .zip(&constraints)
        {
            for (force, coefficient) in force.iter_mut().zip(row) {
                *force -= coefficient * scalar;
            }
        }
        self.dual_force = constraints;
        self.refresh_constraint_force();
        if let Some((callbacks, subtract)) = sample {
            self.post_constraint.take();
            if subtract {
                for (f, actuator) in force.iter_mut().zip(&self.joint_actuator_force) {
                    *f -= actuator;
                }
            }
            if model.sensors_enabled {
                let saved = std::mem::replace(&mut self.qacc, acceleration);
                let result = self.update_sensors(
                    model,
                    self.energy[1],
                    None,
                    Acceleration,
                    Acceleration,
                    callbacks.sensor.is_some(),
                );
                if result.is_ok()
                    && let Some(cb) = callbacks.sensor.as_deref_mut()
                {
                    self.update_user_sensors(model, cb, &[Acceleration]);
                }
                self.qacc = saved;
                result?;
            }
        }
        Ok(force)
    }

    pub(crate) fn compare_forward_inverse(&mut self, model: &Model) -> Result<(), String> {
        self.solver_fwdinv = [0.; 2];
        if self.constraints.is_empty() {
            return Ok(());
        }

        let (inertial_force, inverse_acceleration) = self.inverse_inertia(model)?;
        let mut inverse_rows = vec![0.; self.constraints.len()];
        read_primal_forces(
            &self.constraints,
            self.jacobian.dense(),
            &inverse_acceleration,
            &mut inverse_rows,
        );

        // The effective metric adds a force shift to the physical RHS.
        // Reconstruct inverse forces independently of caller edits to applied forces.
        for (i, ma) in inertial_force.into_iter().enumerate() {
            let shift = self.smooth_force[i] - self.physical_smooth_force[i];
            self.inverse_force[i] = ma + self.bias[i] - self.passive[i] - shift;
        }
        let n = self.qacc.len();
        debug_assert_eq!(self.dual_force.len(), inverse_rows.len());
        let mut constraint_error = vec![0.; n];
        for ((row, &forward), inverse) in self
            .jacobian
            .dense()
            .chunks_exact(n)
            .zip(&self.dual_force)
            .zip(inverse_rows)
        {
            for ((constraint, force), &jacobian) in constraint_error
                .iter_mut()
                .zip(&mut self.inverse_force)
                .zip(row)
            {
                *constraint += jacobian * (forward - inverse);
                *force -= jacobian * inverse;
            }
        }
        let mut applied_error: Vec<_> = self
            .applied_force
            .iter()
            .zip(&self.joint_actuator_force)
            .zip(&self.inverse_force)
            .map(|((&a, &b), &inverse)| a + b - inverse)
            .collect();
        self.project_applied_wrenches(model, |i, force| applied_error[i] += force);
        let length = |errors: &[f64]| errors.iter().map(|x| x * x).sum::<f64>().sqrt();
        self.solver_fwdinv = [length(&constraint_error), length(&applied_error)];
        Ok(())
    }

    fn inverse_inertia(&mut self, model: &Model) -> Result<(Vec<f64>, Vec<f64>), String> {
        if model.ipc && model.discrete_inverse_enabled {
            return Err("Discrete inverse dynamics is not supported with IPC".into());
        }
        if let Some(metric) = &self.discrete_metric {
            let mut force = multiply(metric, &self.qacc);
            for (dof, block) in self.free_body_metrics(model, metric) {
                let slots = dof..dof + 6;
                let local = block * SVector::from_column_slice(&self.qacc[slots.clone()]);
                force[slots].copy_from_slice(local.as_slice());
            }
            return Ok((force, self.qacc.clone()));
        }
        if !model.discrete_inverse_enabled {
            return Ok((multiply(&self.mass, &self.qacc), self.qacc.clone()));
        }
        if model.integrator == Integrator::RungeKutta {
            return Err("Discrete inverse dynamics is not supported by the RK4 integrator".into());
        }
        if model.actuation_enabled
            && matches!(model.integrator, Integrator::Implicit | Integrator::ImplicitFast)
        {
            self.refresh_inverse_actuator_derivatives(model);
        }
        if !self.build_continuous_velocity_metric(model, model.integrator) {
            return Ok((multiply(&self.mass, &self.qacc), self.qacc.clone()));
        }
        let mut force;
        match model.integrator {
            Integrator::Implicit => {
                self.add_bias_velocity_derivative(model);
                force = multiply(&self.factor, &self.qacc);
            }
            Integrator::ImplicitFast => {
                let free = self.free_body_metrics(model, &self.factor);
                self.project_simple_body_metric(model);
                force = multiply(&self.factor, &self.qacc);
                for (dof, block) in free {
                    let slots = dof..dof + 6;
                    let local = block * SVector::from_column_slice(&self.qacc[slots.clone()]);
                    force[slots].copy_from_slice(local.as_slice());
                }
            }
            _ => force = multiply(&self.factor, &self.qacc),
        }

        // Convert the discrete acceleration in the constraint residual to the
        // continuous acceleration that gives the same inertial force.
        let mut continuous_acceleration = force.clone();
        self.factor.copy_from(&self.mass);
        self.inertia_factor.factor(&mut self.factor)?;
        self.inertia_factor
            .solve(&self.factor, &mut continuous_acceleration);
        Ok((force, continuous_acceleration))
    }
}

fn multiply(matrix: &DMatrix<f64>, vector: &[f64]) -> Vec<f64> {
    matrix
        .row_iter()
        .map(|row| row.iter().zip(vector).map(|(a, b)| a * b).sum())
        .collect()
}

#[cfg(test)]
#[test]
fn discrete_inverse_derivatives_use_force_limits_after_actuation() {
    use crate::{Assets, Model, State, StateMask};

    let template = r#"<mujoco>
        <option integrator="discrete" timestep=".04" gravity="0 0 0"><flag diagexact="DIAGONAL"/></option>
        <worldbody><body><joint name="j" type="slide"/><geom size=".1" mass="1"/></body></worldbody>
        <actuator><position joint="j" kp="30" kv="2" LIMIT/></actuator>
        EQUALITY
    </mujoco>"#;
    let assets = Assets::new();
    let equality = r#"<equality><joint joint1="j"/></equality>"#;
    let limited = r#"forcerange="-.1 .1""#;
    for (constraint, diagonal, limit, subtract, expected) in [
        ("", "disable", limited, true, [0., 0., 1.]),
        ("", "disable", limited, false, [0., 1.2, 1.128]),
        ("", "disable", "", true, [30., 3.2, 1.128]),
        (equality, "disable", limited, true, [50000., 4000., 180.]),
        (equality, "enable", limited, true, [50000., 4000., 180.]),
        (equality, "enable", "", true, [56430., 4515.2, 203.04]),
    ] {
        let xml = template
            .replace("LIMIT", limit)
            .replace("EQUALITY", constraint)
            .replace("DIAGONAL", diagonal);
        macro_rules! check {
            ($model:expr) => {{
                let model = $model;
                let mut data = model.make_data().unwrap();
                data.set_state(State::Position, &[0.3]).unwrap();
                data.set_state(State::Velocity, &[0.2]).unwrap();
                data.set_state(State::Control, &[0.1]).unwrap();
                let initial = data.state(StateMask::INTEGRATION);
                let result = data.inverse_fd(&[0.7], 1e-6, subtract).unwrap();
                let actual = [result.df_dq[0], result.df_dv[0], result.df_da[0]];
                for (actual, expected) in actual.into_iter().zip(expected) {
                    let expected: f64 = expected;
                    assert!(
                        (actual - expected).abs() < 1e-7 * expected.abs().max(1.),
                        "{constraint} {diagonal} {limit} {subtract}: {actual} vs {expected}"
                    );
                }
                assert_eq!(data.state(StateMask::INTEGRATION), initial);
                assert_eq!(data.actuator_force(), &[0.]);
            }};
        }
        check!(Model::from_xml(&xml, &assets).unwrap());
        #[cfg(feature = "native-bindings")]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            check!(crate::backends::native::Model::from_xml(&xml, &assets).unwrap());
        }
    }
}

#[cfg(test)]
#[test]
fn inverse_uses_actuator_derivatives_before_any_forward_pass() {
    use crate::{Assets, Model, State};

    let template = r#"<mujoco>
        <option integrator="INTEGRATOR" timestep=".04" gravity="0 0 0">
            <flag invdiscrete="enable"/>
        </option>
        <worldbody><body><joint name="j" type="slide"/><geom size=".1" mass="1"/></body></worldbody>
        <actuator>ACTUATOR</actuator>
    </mujoco>"#;
    let assets = Assets::new();
    let muscle = r#"<muscle joint="j" lengthrange="0 1" range=".5 1.5" force="20"/>"#;
    for (actuator, position, activation, discrete, implicit) in [
        (r#"<position joint="j" kp="30" kv="2"/>"#, 0.3, &[][..], 1.0296, 0.756),
        (r#"<dcmotor joint="j" resistance="2" motorconst="1" input="pos" controller="30 0 2"/>"#, 0.3, &[], 1.0296, 0.756),
        (muscle, 0.8, &[0.], 1.4904, 0.7),
        (muscle, 0.3, &[0.6], 1.2140138666666664, 0.8015466666666666),
    ] {
        for (integrator, expected) in [
            ("discrete", discrete),
            ("implicit", implicit),
            ("implicitfast", implicit),
        ] {
            let xml = template.replace("ACTUATOR", actuator).replace("INTEGRATOR", integrator);
            macro_rules! check {
                ($model:expr) => {{
                    let model = $model;
                    let mut data = model.make_data().unwrap();
                    data.set_state(State::Position, &[position]).unwrap();
                    data.set_state(State::Velocity, &[0.2]).unwrap();
                    data.set_state(State::Control, &[0.1]).unwrap();
                    data.set_state(State::Activation, activation).unwrap();
                    let force = data.inverse_dynamics(&[0.7]).unwrap()[0];
                    assert!((force - expected).abs() < 1e-10, "{integrator} {actuator}: {force}");
                    assert_eq!(data.actuator_force(), &[0.]);
                }};
            }
            check!(Model::from_xml(&xml, &assets).unwrap());
            #[cfg(feature = "native-bindings")]
            if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
                check!(crate::backends::native::Model::from_xml(&xml, &assets).unwrap());
            }
        }
    }
}

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
mod tests {
    use crate::{Assets, Model, State, native::Library};

    #[test]
    fn urdf_forward_inverse_diagnostics_match_native_and_transfer_in_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        let template = r#"<robot name="limit">
            <mujoco><option gravity="3 0 0" timestep=".003" iterations="0" integrator="INTEGRATOR">
                <flag contact="disable" warmstart="disable" fwdinv="enable" invdiscrete="INVERSE"/>
            </option></mujoco>
            <link name="world"/>
            <link name="slider">
                <inertial><mass value="1.2"/><inertia ixx=".01" ixy="0" ixz="0" iyy=".02" iyz="0" izz=".03"/></inertial>
            </link>
            <joint name="slide" type="prismatic">
                <parent link="world"/><child link="slider"/><axis xyz="1 0 0"/>
                <limit lower="-.08" upper=".1"/>
                <dynamics damping=".7" friction=".15"/>
            </joint>
        </robot>"#;
        for (integrator, discrete_inverse) in [
            ("Euler", false),
            ("Euler", true),
            ("implicit", true),
            ("implicitfast", true),
            ("discrete", false),
            ("discrete", true),
            ("RK4", false),
        ] {
            let xml = template.replace("INTEGRATOR", integrator).replace(
                "INVERSE",
                if discrete_inverse {
                    "enable"
                } else {
                    "disable"
                },
            );
            let native = library
                .load_bundle("limits.urdf", xml.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_bytes("limits.urdf", xml.as_bytes(), &assets).unwrap();
            let native_image = native.to_hermetic_mjb().unwrap();
            let rust_image = rust.to_hermetic_mjb().unwrap();
            let imported = Model::from_bytes("limits.mjb", &native_image, &assets).unwrap();
            let exported = library.load_mjb(&rust_image).unwrap();
            for image in [&native_image, &rust_image] {
                let compiled = crate::mjb::read(image).unwrap();
                assert!(compiled.forward_inverse_enabled);
                assert_eq!(compiled.discrete_inverse_enabled, discrete_inverse);
            }
            for (native, rust) in [(&native, &rust), (&exported, &imported)] {
                let mut native = native.make_data().unwrap();
                let mut rust = rust.make_data().unwrap();
                native.qpos_mut()[0] = 0.103;
                rust.qpos_mut()[0] = 0.103;
                native.qvel_mut()[0] = 0.07;
                rust.qvel_mut()[0] = 0.07;
                let mut wrenches = [0.; 12];
                wrenches[6..].copy_from_slice(&[0.29, 0.018, -0.043, 0.016, 0.031, -0.05]);
                native
                    .set_state(State::AppliedBodyWrench, &wrenches)
                    .unwrap();
                rust.set_state(State::AppliedBodyWrench, &wrenches).unwrap();
                native.forward();
                rust.forward().unwrap();
                assert_eq!(native.solver_fwdinv(), [0.; 2]);
                assert_eq!(rust.solver_fwdinv(), [0.; 2]);
                for _ in 0..4 {
                    native.step();
                    rust.step().unwrap();
                    assert!((native.qpos()[0] - rust.qpos()[0]).abs() < 1e-10);
                    let expected = native.solver_fwdinv();
                    let actual = rust.solver_fwdinv();
                    assert!(expected[1] > 0.01, "{integrator}: {expected:?}");
                    for (a, b) in actual.into_iter().zip(expected) {
                        assert!(
                            (a - b).abs() < 1e-8,
                            "{integrator}, invdiscrete={discrete_inverse}: native {expected:?}, Rust {actual:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn finite_dual_solver_force_is_used_in_forward_inverse_comparison() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        let xml = r#"<mujoco>
            <option solver="PGS" gravity="0 0 -5" iterations="0">
                <flag warmstart="disable" fwdinv="enable"/>
            </option>
            <worldbody>
                <geom type="plane" size="0 0 .05" condim="1"/>
                <body pos="0 0 .09">
                    <joint type="slide" axis="0 0 1"/><geom size=".1" mass="1" condim="1"/>
                </body>
            </worldbody>
        </mujoco>"#;
        let native = library
            .load_bundle("contact.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        native.step();
        rust.step().unwrap();
        let expected = native.solver_fwdinv();
        let actual = rust.solver_fwdinv();
        assert!(expected[0] > 0.01);
        for (a, b) in actual.into_iter().zip(expected) {
            assert!((a - b).abs() < 1e-8, "native {expected:?}, Rust {actual:?}");
        }
        native.qpos_mut()[0] = 0.2;
        rust.qpos_mut()[0] = 0.2;
        native.step();
        rust.step().unwrap();
        assert_eq!(native.solver_fwdinv(), [0.; 2]);
        assert_eq!(rust.solver_fwdinv(), [0.; 2]);
    }

    #[test]
    fn diagnostic_inverse_uses_the_local_free_body_velocity_metric() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        let xml = r#"<mujoco>
            <option integrator="INTEGRATOR" gravity="0 0 -2" iterations="0">
                <flag fwdinv="enable" invdiscrete="enable" warmstart="disable"/>
            </option>
            <worldbody>
                <geom type="plane" size="0 0 .05" condim="1"/>
                <body pos="0 0 .048">
                    <freejoint/><geom type="ellipsoid" size=".12 .09 .05" mass="1.2" condim="1"/>
                </body>
                <body pos="0 0 2">
                    <freejoint/><geom type="ellipsoid" size=".08 .07 .06" pos=".02 .01 -.03" mass=".7"/>
                </body>
            </worldbody>
        </mujoco>"#;
        for integrator in ["implicitfast", "discrete"] {
            let xml = xml.replace("INTEGRATOR", integrator);
            let native = library
                .load_bundle("inertial.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_xml(&xml, &assets).unwrap();
            let mut native = native.make_data().unwrap();
            let mut rust = rust.make_data().unwrap();
            let velocity = [
                0.07, 0.12, -0.09, 0.4, 0.75, 0.63, 0.09, -0.075, 0.017, 0.76, 0.23, -0.5,
            ];
            native.qvel_mut().copy_from_slice(&velocity);
            rust.qvel_mut().copy_from_slice(&velocity);
            for step in 0..3 {
                native.step();
                rust.step().unwrap();
                let expected = native.solver_fwdinv();
                let actual = rust.solver_fwdinv();
                if step == 0 {
                    assert!(expected[1] > 0.01, "{integrator}: {expected:?}");
                }
                for (a, b) in actual.into_iter().zip(expected) {
                    assert!(
                        (a - b).abs() < 1e-7,
                        "{integrator}: native {expected:?}, Rust {actual:?}"
                    );
                }
            }
        }
    }
}
