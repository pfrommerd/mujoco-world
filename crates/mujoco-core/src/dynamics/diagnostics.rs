use nalgebra::{DMatrix, SVector};

use super::{Data, Integrator, Model, dual::read_primal_forces, factor, solve_factored};

impl Data {
    pub(super) fn compare_forward_inverse(&mut self, model: &Model) -> Result<(), String> {
        self.solver_fwdinv = [0.; 2];
        if self.constraints.is_empty() {
            return Ok(());
        }

        let (inertial_force, inverse_acceleration) = self.inverse_inertia(model)?;
        let mut inverse_rows = vec![0.; self.constraints.len()];
        read_primal_forces(
            &self.constraints,
            &self.rows,
            &inverse_acceleration,
            &mut inverse_rows,
        );

        // Inverse force is M*qacc + bias - passive - J^T*inverse_rows.
        // Subtract from the applied force using the smooth force already
        // assembled by the forward pass, including discrete metric terms.
        let mut applied_error = inertial_force;
        for (error, &smooth) in applied_error.iter_mut().zip(&self.smooth_force) {
            *error = smooth - *error;
        }
        let n = self.qacc.len();
        debug_assert_eq!(self.dual_force.len(), inverse_rows.len());
        let mut constraint_error = vec![0.; n];
        for ((row, &forward), inverse) in self
            .rows
            .chunks_exact(n)
            .zip(&self.dual_force)
            .zip(inverse_rows)
        {
            for ((constraint, applied), &jacobian) in
                constraint_error.iter_mut().zip(&mut applied_error).zip(row)
            {
                *constraint += jacobian * (forward - inverse);
                *applied += jacobian * inverse;
            }
        }
        let length = |errors: &[f64]| errors.iter().map(|x| x * x).sum::<f64>().sqrt();
        self.solver_fwdinv = [length(&constraint_error), length(&applied_error)];
        Ok(())
    }

    fn inverse_inertia(&mut self, model: &Model) -> Result<(Vec<f64>, Vec<f64>), String> {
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
        if !self.build_continuous_velocity_metric(model) {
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
        factor(&mut self.factor)?;
        solve_factored(&self.factor, &mut continuous_acceleration);
        Ok((force, continuous_acceleration))
    }
}

fn multiply(matrix: &DMatrix<f64>, vector: &[f64]) -> Vec<f64> {
    matrix
        .row_iter()
        .map(|row| row.iter().zip(vector).map(|(a, b)| a * b).sum())
        .collect()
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
