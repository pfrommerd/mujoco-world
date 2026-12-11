//! Finite differences in MuJoCo's tangent state coordinates.

/// Linearization of one simulation step, with row-major matrices.
/// State coordinates are local position increments, velocities and activations.
/// Sensor outputs are sampled during the step, before integration.
#[derive(Debug, Clone, PartialEq)]
pub struct Transition {
    /// Tangent state dimension, `2*nv + na`.
    pub nx: usize,
    /// Control dimension.
    pub nu: usize,
    /// Number of scalar sensor outputs.
    pub ns: usize,
    /// Next state by state, `nx × nx`.
    pub a: Vec<f64>,
    /// Next state by control, `nx × nu`.
    pub b: Vec<f64>,
    /// Sensor output by state, `ns × nx`.
    pub c: Vec<f64>,
    /// Sensor output by control, `ns × nu`.
    pub d: Vec<f64>,
}

impl Transition {
    pub(crate) fn zeros(nx: usize, nu: usize, ns: usize) -> Result<Self, String> {
        use super::derivative_matrix;
        Ok(Self {
            nx,
            nu,
            ns,
            a: derivative_matrix(nx, nx)?,
            b: derivative_matrix(nx, nu)?,
            c: derivative_matrix(ns, nx)?,
            d: derivative_matrix(ns, nu)?,
        })
    }
}

#[cfg(feature = "rust-engine")]
pub(super) mod rust {
    use super::Transition;
    use crate::{State, StateMask, dynamics, mjcf::Model, simulation::rust::Data};

    struct Sample {
        position: Vec<f64>,
        // velocity, activation and sensors have Euclidean outputs
        tail: Vec<f64>,
    }

    impl Transition {
        fn column(&mut self, model: &Model, col: usize, start: &Sample, end: &Sample, dt: f64) {
            let mut velocity = vec![0.; model.nv];
            dynamics::differentiate_pos(model, &start.position, &end.position, dt, &mut velocity);
            let difference = velocity
                .into_iter()
                .chain(start.tail.iter().zip(&end.tail).map(|(a, b)| (b - a) / dt));
            let (state, sensors, stride, index) = if col < self.nx {
                (&mut self.a, &mut self.c, self.nx, col)
            } else {
                (&mut self.b, &mut self.d, self.nu, col - self.nx)
            };
            for (row, value) in state
                .chunks_exact_mut(stride)
                .chain(sensors.chunks_exact_mut(stride))
                .zip(difference)
            {
                row[index] = value;
            }
        }
    }

    pub(in crate::simulation) fn evaluate(
        data: &mut Data,
        model: &Model,
        initial: &[f64],
        eps: f64,
        centered: bool,
    ) -> Result<Transition, String> {
        let nv = model.nv;
        let nx = 2 * nv + model.na;
        let nu = data.ctrl().len();
        let mut result = Transition::zeros(nx, nu, data.sensordata().len())?;
        let has_outputs = nx != 0 || (nu != 0 && result.ns != 0);
        data.set_state(StateMask::INTEGRATION, initial)?;
        let control = data.ctrl().to_vec();
        let limits: Vec<_> = model
            .actuators
            .iter()
            .flat_map(|a| a.control_limits[..a.control_count()].iter().copied())
            .collect();
        let mut direction = vec![0.; nv];
        let mut sample = |column: usize, h: f64| -> Result<Sample, String> {
            data.set_state(StateMask::INTEGRATION, initial)?;
            if h != 0. {
                if column < nv {
                    direction[column] = 1.;
                    dynamics::integrate_pos(model, data.qpos_mut(), &direction, h);
                    direction[column] = 0.;
                } else if column < 2 * nv {
                    data.qvel_mut()[column - nv] += h;
                } else if column < nx {
                    let mut activation = data.state(State::Activation);
                    activation[column - 2 * nv] += h;
                    data.set_state(State::Activation, &activation)?;
                } else {
                    data.ctrl_mut()[column - nx] += h;
                }
            }
            let first_sensor_stage = if h == 0. || column < nv {
                crate::SensorStage::Position
            } else if column < 2 * nv {
                crate::SensorStage::Velocity
            } else {
                crate::SensorStage::Acceleration
            };
            data.step_with_sensor_stage(has_outputs.then_some(first_sensor_stage))?;
            let mut tail = data.qvel().to_vec();
            tail.extend(data.state(State::Activation));
            tail.extend_from_slice(data.sensordata());
            Ok(Sample {
                position: data.qpos().to_vec(),
                tail,
            })
        };
        let baseline = sample(0, 0.)?;
        if !has_outputs {
            return Ok(result);
        }
        // Upstream perturbs controls first, then activations, velocities and positions.
        for column in (nx..nx + nu)
            .chain(2 * nv..nx)
            .chain(nv..2 * nv)
            .chain(0..nv)
        {
            let allowed = |delta: f64| {
                if column < nx {
                    return true;
                }
                let id = column - nx;
                limits[id].is_none_or(|[lo, hi]| {
                    let range = lo..=hi;
                    range.contains(&control[id]) && range.contains(&(control[id] + delta))
                })
            };
            let forward = allowed(eps);
            let backward = (centered || !forward) && allowed(-eps);
            if !forward && !backward {
                continue;
            }
            let plus = forward.then(|| sample(column, eps)).transpose()?;
            let minus = backward.then(|| sample(column, -eps)).transpose()?;
            result.column(
                model,
                column,
                minus.as_ref().unwrap_or(&baseline),
                plus.as_ref().unwrap_or(&baseline),
                if forward && backward { 2. * eps } else { eps },
            );
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use crate::{Assets, Model, State, StateMask};

    const MIXED: &str = r#"<mujoco>
    <option gravity="0 0 0" timestep=".01" integrator="Euler"/>
    <worldbody>
        <body><freejoint/><geom type="box" size=".1 .2 .3" mass="2"/></body>
        <body pos="1 0 0"><joint name="ball" type="ball"/><geom size=".2" mass="1"/></body>
        <body pos="2 0 0"><joint name="slide" type="slide"/><joint name="hinge" type="hinge"/>
        <geom size=".2" mass="2"/></body>
    </worldbody>
    <actuator>
       <motor name="drive" joint="slide" ctrlrange="-1 1"/>
       <general name="filter" joint="hinge" dyntype="filter" dynprm=".1"/>
    </actuator>
    <sensor>
       <jointpos joint="slide"/><jointvel joint="hinge"/><ballquat joint="ball"/>
       <actuatorfrc actuator="drive"/><actuatorfrc actuator="filter"/>
    </sensor>
    </mujoco>"#;

    fn available() -> bool {
        cfg!(feature = "rust-engine") || std::env::var_os("MUJOCO_CORE_LIBRARY").is_some()
    }

    #[test]
    fn empty_transition_runs_control_without_sensor_callbacks() {
        use std::{cell::Cell, rc::Rc};

        if !available() {
            return;
        }
        let xml = r#"<mujoco><sensor><user dim="1" needstage="pos"/></sensor></mujoco>"#;
        let assets = Assets::new();
        macro_rules! check {
            ($model:expr) => {{
                let mut data = $model.make_data().unwrap();
                let calls = Rc::new(Cell::new(0));
                let count = calls.clone();
                data.set_control_callback(move |_, _| count.set(count.get() + 1));
                data.set_user_sensor_callback(|_, _| panic!("empty matrices need no sensor samples"));
                let result = data.transition_fd(1e-6, true).unwrap();
                assert_eq!((result.nx, result.nu, result.ns), (0, 0, 1));
                assert_eq!(calls.get(), 1);
                assert_eq!(data.time(), 0.);
            }};
        }
        check!(Model::from_xml(xml, &assets).unwrap());
        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            check!(crate::backends::native::Model::from_xml(xml, &assets).unwrap());
        }
    }

    #[test]
    #[cfg(feature = "native-bindings")]
    fn native_derivative_workspace_is_checked_before_using_the_arena() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::backends::native::Model;
        let assets = Assets::new();
        for (dimension, inverse) in [(30, false), (256, true)] {
            let xml = format!(
                r#"<mujoco><size memory="1024"/><worldbody>
                <body><joint/><geom size=".1"/></body></worldbody>
                <sensor><user dim="{dimension}"/></sensor></mujoco>"#
            );
            let model = Model::from_xml(&xml, &assets).unwrap();
            let mut data = model.make_data().unwrap();
            let state = data.state(StateMask::INTEGRATION);
            let error = if inverse {
                data.inverse_fd(&[0.], 1e-6, false).unwrap_err()
            } else {
                data.transition_fd(1e-6, false).unwrap_err()
            };
            assert!(error.contains("workspace exceeds the native arena"));
            assert_eq!(data.state(StateMask::INTEGRATION), state);
        }
    }

    #[test]
    fn inverse_derivatives_hold_actuator_and_sensor_histories_fixed() {
        if !available() {
            return;
        }
        let xml = r#"<mujoco><option gravity="0 0 0"/>
          <worldbody><body><joint name="x" type="slide" damping="3"/>
            <geom size=".1" mass="2"/></body></worldbody>
          <actuator><motor name="motor" joint="x" nsample="3" delay=".01"/></actuator>
          <sensor><jointpos joint="x" nsample="3" delay=".01"/>
            <jointvel joint="x"/><actuatorfrc actuator="motor"/></sensor>
          </mujoco>"#;
        let assets = Assets::new();
        macro_rules! check {
            ($model:expr) => {{
                let mut data = $model.make_data().unwrap();
                let times = [-0.02, -0.01, 0.];
                data.init_ctrl_history(0, Some(&times), &[1., 2., 3.]).unwrap();
                data.init_sensor_history(0, Some(&times), &[4., 5., 6.], 0.).unwrap();
                data.ctrl_mut()[0] = 10.;
                data.qvel_mut()[0] = 0.5;
                data.forward().unwrap();
                let before = data.state(StateMask::INTEGRATION);
                let sensors = data.sensordata().to_vec();
                assert_eq!(sensors, [5., 0.5, 2.]);
                let derivatives = data.inverse_fd(&[0.25], 1e-6, true).unwrap();
                assert_eq!(data.state(StateMask::INTEGRATION), before);
                assert_eq!(data.sensordata(), sensors);
                assert!(derivatives.df_dq[0].abs() < 1e-9);
                assert!((derivatives.df_dv[0] - 3.).abs() < 1e-8);
                assert!((derivatives.df_da[0] - 2.).abs() < 1e-8);
                assert_eq!(derivatives.ds_dq, [0.; 3]);
                assert_eq!(derivatives.ds_da, [0.; 3]);
                assert!(derivatives.ds_dv[0].abs() < 1e-9);
                assert!((derivatives.ds_dv[1] - 1.).abs() < 1e-8);
                assert!(derivatives.ds_dv[2].abs() < 1e-9);
            }};
        }
        check!(Model::from_xml(xml, &assets).unwrap());
        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            check!(crate::backends::native::Model::from_xml(xml, &assets).unwrap());
        }
    }

    #[test]
    #[cfg(feature = "rust-engine")]
    fn transition_derivatives_hold_plastic_state_fixed_between_samples() {
        let xml = r#"<mujoco>
            <option timestep=".01" gravity="0 0 0"/>
            <worldbody><body>
                <joint name="j" type="slide" stiffness="4" springyield=".1"/>
                <geom size=".1" mass="1"/>
            </body></worldbody>
            <sensor><jointpos joint="j"/></sensor>
        </mujoco>"#;
        let assets = Assets::new();
        let model = Model::from_xml(xml, &assets).unwrap();
        let mut data = model.make_data().unwrap();
        data.set_state(State::Position, &[0.4]).unwrap();
        data.set_state(State::Plastic, &[0.05]).unwrap();
        data.forward().unwrap();
        let initial = data.state(StateMask::INTEGRATION);
        let eps = 1e-6;
        let result = data.transition_fd(eps, true).unwrap();
        assert_eq!(data.state(StateMask::INTEGRATION), initial);
        assert_eq!(data.sensordata(), &[0.4]);
        for (actual, expected) in result.a.iter().zip([0.9996, 0.01, -0.04, 1.]) {
            assert!((actual - expected).abs() < 1e-8);
        }
        for (actual, expected) in result.c.iter().zip([1., 0.]) {
            assert!((actual - expected).abs() < 1e-8);
        }

        #[cfg(feature = "native-bindings")]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
            // Sample the reference's integrator directly with a fresh copy of
            // the plastic state for each perturbation.
            let sample = |column, delta| {
                let mut data = native.make_data().unwrap();
                data.set_state(StateMask::INTEGRATION, &initial).unwrap();
                if column == 0 {
                    data.qpos_mut()[0] += delta;
                } else {
                    data.qvel_mut()[0] += delta;
                }
                data.step().unwrap();
                assert!(data.state(State::Plastic)[0] > 0.05);
                [data.qpos()[0], data.qvel()[0]]
            };
            for column in 0..2 {
                let plus = sample(column, eps);
                let minus = sample(column, -eps);
                for row in 0..2 {
                    let expected = (plus[row] - minus[row]) / (2. * eps);
                    assert!((result.a[row * 2 + column] - expected).abs() < 1e-8);
                }
            }
        }
    }

    #[test]
    fn finite_difference_history_and_discrete_ipc_restrictions_match_native() {
        if !available() {
            return;
        }
        let timed = MIXED.replace("jointpos joint=", r#"jointpos nsample="2" delay=".01" joint="#);
        let ipc = MIXED.replace(
            r#"integrator="Euler"/>"#,
            r#"integrator="discrete"><flag ipc="enable" invdiscrete="enable"/></option>"#,
        );
        let assets = Assets::new();
        macro_rules! check {
            ($timed:expr, $ipc:expr) => {{
                let timed = $timed;
                let mut data = timed.make_data().unwrap();
                let before = data.state(StateMask::INTEGRATION);
                assert!(data.transition_fd(1e-6, true).unwrap_err().contains("history"));
                assert_eq!(data.state(StateMask::INTEGRATION), before);

                let ipc = $ipc;
                let mut data = ipc.make_data().unwrap();
                let before = data.state(StateMask::INTEGRATION);
                let acceleration = vec![0.; data.qvel().len()];
                assert!(data.inverse_fd(&acceleration, 1e-6, false).unwrap_err().contains("IPC"));
                assert_eq!(data.state(StateMask::INTEGRATION), before);
            }};
        }
        check!(Model::from_xml(&timed, &assets).unwrap(), Model::from_xml(&ipc, &assets).unwrap());
        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            use crate::backends::native::Model;
            check!(Model::from_xml(&timed, &assets).unwrap(), Model::from_xml(&ipc, &assets).unwrap());
        }
    }

    #[test]
    fn derivative_callbacks_use_scratch_data_and_remain_installed() {
        if !available() {
            return;
        }
        let xml = r#"<mujoco>
        <worldbody><body><joint type="slide"/><geom size=".1"/></body></worldbody>
        <sensor><user dim="1" needstage="vel"/></sensor>
        </mujoco>"#;
        let mut data = Model::from_xml(xml, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        data.set_user_sensor_callback(|ctx, out| out[0] = 3. * ctx.qvel[0]);
        data.qvel_mut()[0] = 0.4;
        data.step1().unwrap();
        let before = data.sensordata().to_vec();
        let result = data.transition_fd(1e-6, true).unwrap();
        assert_eq!((result.nx, result.nu, result.ns), (2, 0, 1));
        assert!(result.b.is_empty() && result.d.is_empty());
        assert!((result.c[1] - 3.).abs() < 1e-8);
        assert_eq!(data.sensordata(), before);
        data.step2().unwrap();
        data.qvel_mut()[0] = 0.5;
        data.forward().unwrap();
        assert_eq!(data.sensordata(), &[1.5]);
    }

    #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
    #[test]
    fn transition_sensor_callback_stages_match_native() {
        use std::{cell::RefCell, rc::Rc};

        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <worldbody><body><joint name="j" type="slide"/><geom size=".1"/></body></worldbody>
            <actuator><motor joint="j"/></actuator>
            <sensor><user dim="1" needstage="pos"/><user dim="1" needstage="vel"/></sensor>
        </mujoco>"#;
        let assets = Assets::new();
        let mut rust = Model::from_xml(xml, &assets).unwrap().make_data().unwrap();
        let mut native = crate::backends::native::Model::from_xml(xml, &assets)
            .unwrap()
            .make_data()
            .unwrap();
        macro_rules! stages {
            ($data:ident) => {{
                let stages = Rc::new(RefCell::new(Vec::new()));
                let recorded = stages.clone();
                $data.set_user_sensor_callback(move |ctx, out| {
                    recorded.borrow_mut().push(ctx.stage);
                    out[0] = 1.;
                });
                $data.transition_fd(1e-6, true).unwrap();
                stages
            }};
        }
        assert_eq!(*stages!(rust).borrow(), *stages!(native).borrow());
    }

    #[test]
    fn position_vectors_use_local_rotations_and_short_arcs() {
        if !available() {
            return;
        }
        let model = Model::from_xml(MIXED, &Assets::new()).unwrap();
        let mut q = vec![1., 2., 3., 0., 2., 0., 0., 0., 0., 0., 0., 4., -1.];
        model.normalize_quat(&mut q).unwrap();
        assert_eq!(&q[3..11], &[0., 1., 0., 0., 1., 0., 0., 0.]);
        let v = [1., -2., 3., 0.2, 0.4, -0.7, 0.1, -0.8, 0.3, 2., -1.];
        for dt in [-0.3, 0.25] {
            let mut end = q.clone();
            model.integrate_pos(&mut end, &v, dt).unwrap();
            for value in &mut end[7..11] {
                *value = -*value;
            }
            let recovered = model.differentiate_pos(&q, &end, dt).unwrap();
            for (a, b) in recovered.iter().zip(v) {
                assert!((a - b).abs() < 1e-12)
            }
        }
        let mut end = q.clone();
        end[7..11].copy_from_slice(&[0., 0., 0., -1.]);
        assert_eq!(
            model.differentiate_pos(&q, &end, 1.).unwrap()[8],
            -std::f64::consts::PI
        );
        let mut unnormalized = q.clone();
        unnormalized[3..11].fill(0.);
        for (first, second) in [(&unnormalized, &end), (&end, &unnormalized)] {
            let velocity = model.differentiate_pos(first, second, 0.25).unwrap();
            assert_eq!(velocity, vec![0.; 11]);
            #[cfg(all(
                feature = "rust-engine",
                feature = "native-bindings",
                not(target_arch = "wasm32")
            ))]
            if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
                let native = crate::backends::native::Model::from_xml(MIXED, &Assets::new()).unwrap();
                assert_eq!(velocity, native.differentiate_pos(first, second, 0.25).unwrap());
            }
        }
        assert!(model.differentiate_pos(&q, &end, 0.).is_err());
        assert!(model.integrate_pos(&mut end, &v[..10], 1.).is_err());
        assert!(model.normalize_quat(&mut end[..12]).is_err());
    }

    #[test]
    fn transition_dimensions_bounds_and_state_preservation() {
        if !available() {
            return;
        }
        let model = Model::from_xml(MIXED, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.qvel_mut()[9] = 0.4;
        data.set_state(State::Activation, &[0.3]).unwrap();
        data.ctrl_mut().copy_from_slice(&[1., 0.8]);
        data.forward().unwrap();
        let before = data.state(StateMask::INTEGRATION);
        let readings = data.sensordata().to_vec();
        for centered in [false, true] {
            let j = data.transition_fd(1e-6, centered).unwrap();
            assert_eq!((j.nx, j.nu, j.ns), (23, 2, 8));
            assert_eq!(j.a.len(), 23 * 23);
            assert!((j.a[9 * 23 + 20] - 0.01).abs() < 1e-8);
            assert!((j.b[20 * 2] - 0.005).abs() < 1e-8);
            assert!((j.b[22 * 2 + 1] - 0.1).abs() < 1e-8);
            assert!((j.c[9] - 1.).abs() < 1e-8);
            assert!((j.d[6 * 2] - 1.).abs() < 1e-8);
            assert_eq!(data.state(StateMask::INTEGRATION), before);
            assert_eq!(data.sensordata(), readings);
        }
        data.ctrl_mut()[0] = 2.;
        let j = data.transition_fd(1e-6, true).unwrap();
        assert!(j.b.iter().chain(&j.d).step_by(2).all(|&v| v == 0.));
        assert!(data.transition_fd(0., true).is_err());
        let mut rk = Model::from_xml(&MIXED.replace("Euler", "RK4"), &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        assert!(rk.transition_fd(1e-6, false).is_err());
    }

    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    #[test]
    fn transition_matches_native_for_mixed_joints_and_filtered_controls() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for integrator in ["Euler", "implicit", "implicitfast", "discrete"] {
            let xml = MIXED.replace("Euler", integrator);
            let rust = Model::from_xml(&xml, &Assets::new()).unwrap();
            let native = crate::backends::native::Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut a = rust.make_data().unwrap();
            let mut b = native.make_data().unwrap();
            let velocity = [0.1, -0.2, 0.3, 0.6, -0.7, 0.8, 0.4, 0.5, 0.6, -0.3, 0.5];
            rust.integrate_pos(a.qpos_mut(), &velocity, 0.17).unwrap();
            native.integrate_pos(b.qpos_mut(), &velocity, 0.17).unwrap();
            for (x, y) in a.qpos().iter().zip(b.qpos()) {
                assert!((x - y).abs() < 1e-13)
            }
            a.qvel_mut().copy_from_slice(&velocity);
            a.ctrl_mut().copy_from_slice(&[-1., 0.35]);
            a.set_state(State::Activation, &[-0.12]).unwrap();
            b.set_state(StateMask::INTEGRATION, &a.state(StateMask::INTEGRATION))
                .unwrap();
            for centered in [true, false] {
                let actual = a.transition_fd(1e-6, centered).unwrap();
                let expected = b.transition_fd(1e-6, centered).unwrap();
                for (label, left, right) in [
                    ("A", actual.a, expected.a),
                    ("B", actual.b, expected.b),
                    ("C", actual.c, expected.c),
                    ("D", actual.d, expected.d),
                ] {
                    assert_eq!(left.len(), right.len());
                    for (i, (x, y)) in left.into_iter().zip(right).enumerate() {
                        assert!((x - y).abs() < 1e-6, "{integrator} {label}[{i}] {x} vs {y}");
                    }
                }
            }
        }
    }
}
