/// State available immediately before actuator forces are evaluated.
pub struct ControlContext<'a> {
    pub time: f64,
    pub qpos: &'a [f64],
    pub qvel: &'a [f64],
    pub act: &'a [f64],
    /// Position and velocity readings from the current sensor evaluation, when
    /// enabled. Acceleration readings belong to the previous evaluation.
    /// Runge–Kutta substeps reuse readings from the start of the step.
    pub sensordata: &'a [f64],
}

/// Mutable inputs for the current dynamics evaluation.
pub struct ControlOutput<'a> {
    pub ctrl: &'a mut [f64],
    /// Generalized force in velocity-coordinate order, as in `State::AppliedForce`.
    pub applied_force: &'a mut [f64],
    /// World-frame force and torque at each body's center of mass, in body ID order.
    pub applied_body_wrenches: &'a mut [[f64; 6]],
}

type Evaluate = dyn FnMut(ControlContext<'_>, ControlOutput<'_>);

pub(crate) struct ControlCallback {
    evaluate: Box<Evaluate>,
    ctrl: Vec<f64>,
    applied_force: Vec<f64>,
    applied_body_wrenches: Vec<[f64; 6]>,
    panic: Option<Box<dyn std::any::Any + Send>>,
}

impl ControlCallback {
    pub(crate) fn new(
        evaluate: impl FnMut(ControlContext<'_>, ControlOutput<'_>) + 'static,
    ) -> Self {
        Self {
            evaluate: Box::new(evaluate),
            ctrl: Vec::new(),
            applied_force: Vec::new(),
            applied_body_wrenches: Vec::new(),
            panic: None,
        }
    }

    pub(crate) fn evaluate(&mut self, context: ControlContext<'_>, output: ControlOutput<'_>) {
        if self.panic.is_some() {
            return;
        }
        self.ctrl.clear();
        self.ctrl.extend_from_slice(output.ctrl);
        self.applied_force.clear();
        self.applied_force.extend_from_slice(output.applied_force);
        self.applied_body_wrenches.clear();
        self.applied_body_wrenches
            .extend_from_slice(output.applied_body_wrenches);
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            (self.evaluate)(
                context,
                ControlOutput {
                    ctrl: &mut self.ctrl,
                    applied_force: &mut self.applied_force,
                    applied_body_wrenches: &mut self.applied_body_wrenches,
                },
            );
        })) {
            Ok(()) => {
                output.ctrl.copy_from_slice(&self.ctrl);
                output.applied_force.copy_from_slice(&self.applied_force);
                output
                    .applied_body_wrenches
                    .copy_from_slice(&self.applied_body_wrenches);
            }
            Err(payload) => self.panic = Some(payload),
        }
    }

    pub(crate) fn finish(&mut self) -> Result<(), String> {
        if self.panic.take().is_some() {
            Err("MuJoCo control callback panicked".into())
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Assets, Model, State};

    const XML: &str = r#"<mujoco>
      <option timestep=".004" gravity="0 0 0" integrator="METHOD"/>
      <worldbody><body name="slider">
        <joint name="axis" type="slide" axis="1 0 0" stiffness="0.42" damping=".12"/>
        <inertial pos="0 0 0" mass="1.2" diaginertia=".1 .1 .1"/>
      </body></worldbody>
      <actuator><motor name="motor" joint="axis"/></actuator>
      <sensor>
        <jointpos joint="axis"/><jointvel joint="axis"/>
        <user name="marker" dim="1" needstage="pos"/><actuatorfrc actuator="motor"/>
      </sensor>
    </mujoco>"#;

    fn controller(context: ControlContext<'_>, output: ControlOutput<'_>) {
        let readings = context.sensordata;
        output.ctrl[0] = 0.26 - 0.4 * readings[0] - 0.23 * readings[1] + readings[2] * 0.1;
        output.applied_force[0] = 0.15 - 0.03 * context.qvel[0];
    }

    #[test]
    fn split_step_exposes_contacts_before_force_sensing() {
        use crate::view::DataView;
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
          <option timestep=".002" integrator="implicitfast"><flag energy="enable"/></option>
          <worldbody>
            <geom type="plane" size="1 1 .1"/>
            <body pos="0 0 .095">
              <joint type="slide" name="slide" range="-.1 .1" axis="0 0 1"/>
              <geom type="sphere" size=".1" mass="1"/>
              <site name="pad" size=".12"/>
            </body>
          </worldbody>
          <sensor>
            <touch site="pad"/><jointvel joint="slide"/>
            <contact data="found dist"/><contact data="found linvel"/>
            <jointlimitpos joint="slide"/><jointlimitvel joint="slide"/>
          </sensor>
        </mujoco>"#;
        let model = Model::from_xml(xml, &Assets::new()).unwrap();
        let mut split = model.make_data().unwrap();
        let mut single = model.make_data().unwrap();
        for data in [&mut split, &mut single] {
            data.qvel_mut()[0] = -0.2;
        }
        split.step1().unwrap();
        assert_eq!(split.contacts().len(), 1);
        assert!(!split.constraint_rows().is_empty());
        assert!(!split.contacts()[0].exclude);
        assert!(split.contacts()[0].dist < 0.);
        let readings = split.sensordata();
        assert_eq!(&readings[..3], &[0., -0.2, 1.]);
        assert!((readings[3] + 0.005).abs() < 1e-12);
        assert_eq!(&readings[4..8], &[1., -0.2, 0., 0.]);
        let energy = split.energy();
        assert!(energy[1] > 0.);
        split.step2().unwrap();
        single.step().unwrap();
        assert!(split.sensordata()[0] > 0.);
        assert_eq!(split.sensordata(), single.sensordata());
        assert_eq!(split.qvel(), single.qvel());
        assert_eq!(energy, single.energy());

        let mut feedback = model.make_data().unwrap();
        feedback.qvel_mut()[0] = -0.2;
        feedback.set_control_callback(|ctx, output| {
            output.applied_force[0] = ctx.sensordata[2] + ctx.sensordata[4];
        });
        for (height, expected) in [(0., 2.), (0.2, 0.), (0., 2.)] {
            feedback.qpos_mut()[0] = height;
            feedback.forward().unwrap();
            let limit = if height > 0.1 { [-0.1, 0.2] } else { [0.; 2] };
            assert_eq!(&feedback.sensordata()[8..], &limit);
            assert_eq!(feedback.state(crate::State::AppliedForce), [expected]);
        }
    }

    #[test]
    fn split_step_observes_controls_only_after_first_phase() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(&XML.replace("METHOD", "Euler"), &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        assert!(data.step2().is_err());
        data.qpos_mut()[0] = 0.16;
        data.qvel_mut()[0] = -0.1;
        data.step1().unwrap();
        assert_eq!(data.time(), 0.);
        assert_eq!(&data.sensordata()[..2], &[0.16, -0.1]);
        data.ctrl_mut()[0] = 0.75;
        data.set_state(State::AppliedForce, &[0.5]).unwrap();
        data.step2().unwrap();
        assert_eq!(data.sensordata()[3], 0.75);
        assert!((data.qacc()[0] - (1.25 - 0.42 * 0.16 + 0.012) / 1.2).abs() < 1e-12);
        assert_eq!(data.time(), 0.004);
        assert!(data.step2().is_err());
        data.step1().unwrap();
        data.reset();
        assert!(data.step2().is_err());
    }

    #[test]
    fn public_control_callback_receives_current_sensors_and_survives_reset() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(&XML.replace("METHOD", "Euler"), &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        let mut nested = model.make_data().unwrap();
        data.set_user_sensor_callback(|_, output| output[0] = 0.1);
        data.set_control_callback(move |context, output| {
            assert_eq!(context.sensordata[..3], [0.16, -0.1, 0.1]);
            nested.forward().unwrap();
            assert_eq!(nested.state(State::Control), [0.]);
            controller(context, output);
        });
        for _ in 0..2 {
            data.qpos_mut()[0] = 0.16;
            data.qvel_mut()[0] = -0.1;
            data.forward().unwrap();
            assert!((data.state(State::Control)[0] - 0.229).abs() < 1e-13);
            assert!((data.state(State::AppliedForce)[0] - 0.153).abs() < 1e-13);
            data.reset();
        }
        data.clear_control_callback();
        data.forward().unwrap();
        assert_eq!(data.state(State::Control), [0.]);
    }

    #[cfg(panic = "unwind")]
    #[test]
    fn panicking_control_callback_discards_its_writes() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(&XML.replace("METHOD", "Euler"), &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.set_state(State::Control, &[0.18]).unwrap();
        data.set_state(State::AppliedForce, &[0.27]).unwrap();
        data.applied_body_wrenches_mut()[1][0] = 0.11;
        data.set_control_callback(|_, output| {
            output.ctrl[0] = 7.;
            output.applied_force[0] = 9.;
            output.applied_body_wrenches[1][0] = 8.;
            panic!("callback panic");
        });
        assert!(
            data.forward()
                .unwrap_err()
                .contains("control callback panicked")
        );
        assert_eq!(data.state(State::Control), [0.18]);
        assert_eq!(data.state(State::AppliedForce), [0.27]);
        assert_eq!(data.applied_body_wrenches()[1][0], 0.11);
        data.clear_control_callback();
        data.forward().unwrap();
    }

    #[test]
    fn applied_body_wrenches_round_trip_through_state_and_control_callback() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(&XML.replace("METHOD", "Euler"), &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        let applied = [11., 22., 33., 44., 55., 66., 0.24, 0., 0., 0., 0., 0.];
        data.set_state(State::AppliedBodyWrench, &applied).unwrap();
        assert_eq!(data.state(State::AppliedBodyWrench), applied);
        assert_eq!(data.applied_body_wrenches().len(), 2);
        assert!(data.set_state(State::AppliedBodyWrench, &[0.; 6]).is_err());
        data.set_control_callback(|_, output| {
            assert_eq!(output.applied_body_wrenches[1][0], 0.24);
            output.applied_body_wrenches[1][0] = 0.48;
        });
        data.forward().unwrap();
        assert_eq!(data.applied_body_wrenches()[1][0], 0.48);
        assert!((data.qacc()[0] - 0.4).abs() < 1e-12);
        data.reset();
        assert_eq!(data.state(State::AppliedBodyWrench), [0.; 12]);
    }

    #[test]
    fn callback_forces_are_preserved_when_dragging() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(&XML.replace("METHOD", "Euler"), &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.drag = Some(crate::Drag {
            body: model.body_id("slider").unwrap(),
            local_point: [0.; 3].into(),
            target: [0.02, 0., 0.].into(),
        });
        data.set_state(State::AppliedForce, &[0.17]).unwrap();
        let mut expected_force = 0.17;
        data.set_control_callback(move |_, output| {
            assert_eq!(output.applied_force, [expected_force]);
            expected_force = 0.31;
            output.applied_force[0] = expected_force;
        });
        for _ in 0..2 {
            data.forward().unwrap();
            assert_eq!(data.state(State::AppliedForce), [0.31]);
            assert!((data.qacc()[0] - 1.31 / 1.2).abs() < 1e-10);
        }
    }

    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    mod differential {
        use super::*;
        use crate::UserSensorContext;
        use crate::{
            native::Library, simulation::EvaluationCallbacks, user_sensor::UserSensorCallback,
        };
        use std::{cell::RefCell, rc::Rc};

        #[test]
        fn split_step_matches_native_across_integrators() {
            if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
                return;
            }
            for method in ["Euler", "RK4", "implicit", "implicitfast", "discrete"] {
                let xml = XML.replace("METHOD", method).replace(
                    "</sensor>",
                    r#"<user name="acc" dim="1" needstage="acc"/></sensor>"#,
                );
                let assets = Assets::new();
                let mut rust = Model::from_xml(&xml, &assets).unwrap().make_data().unwrap();
                let mut native = crate::backends::native::Model::from_xml(&xml, &assets)
                    .unwrap()
                    .make_data()
                    .unwrap();
                let calls = Rc::new(RefCell::new(Vec::new()));
                let sample = calls.clone();
                rust.set_user_sensor_callback(move |ctx, out| {
                    sample.borrow_mut().push(ctx.stage);
                    out[0] = ctx.qacc.map_or(0.1, |a| a[0]);
                });
                native.set_user_sensor_callback(|ctx, out| out[0] = ctx.qacc.map_or(0.1, |a| a[0]));
                let count = Rc::new(std::cell::Cell::new(0));
                let counter = count.clone();
                rust.set_control_callback(move |ctx, out| {
                    counter.set(counter.get() + 1);
                    controller(ctx, out)
                });
                native.set_control_callback(controller);
                rust.qpos_mut()[0] = 0.16;
                native.qpos_mut()[0] = 0.16;
                for i in 0..5 {
                    calls.borrow_mut().clear();
                    rust.step1().unwrap();
                    native.step1().unwrap();
                    assert_eq!(calls.borrow().as_slice(), &[crate::SensorStage::Position]);
                    assert_eq!(rust.time(), native.time());
                    assert_eq!(count.get(), i + 1);
                    let compare = |a: &[f64], b: &[f64]| {
                        assert_eq!(a.len(), b.len());
                        for (x, y) in a.iter().zip(b) {
                            assert!((x - y).abs() < 1e-10, "{method} step {i}: {a:?} vs {b:?}")
                        }
                    };
                    compare(rust.sensordata(), native.sensordata());
                    compare(rust.ctrl(), native.ctrl());
                    rust.ctrl_mut()[0] += 0.7;
                    native.ctrl_mut()[0] += 0.7;
                    rust.step2().unwrap();
                    native.step2().unwrap();
                    assert_eq!(count.get(), i + 1);
                    assert_eq!(
                        calls.borrow().as_slice(),
                        &[
                            crate::SensorStage::Position,
                            crate::SensorStage::Acceleration
                        ]
                    );
                    compare(rust.sensordata(), native.sensordata());
                    compare(rust.qacc(), native.qacc());
                    compare(rust.qpos(), native.qpos());
                    compare(rust.qvel(), native.qvel());
                }
            }
        }
        #[test]
        fn feedback_controller_matches_native_through_mjb() {
            if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
                return;
            }
            let library = Library::open_installed().unwrap();
            let assets = Assets::new();
            for integrator in ["Euler", "RK4", "implicit", "implicitfast", "discrete"] {
                let xml = XML.replace("METHOD", integrator);
                let native = library
                    .load_bundle("control.xml", xml.as_bytes(), &assets)
                    .unwrap();
                let rust = Model::from_xml(&xml, &assets).unwrap();
                let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
                let imported =
                    Model::from_bytes("control.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                        .unwrap();
                for (case, native, rust) in [
                    ("XML", &native, &rust),
                    ("native MJB", &native, &imported),
                    ("Rust MJB", &exported, &rust),
                ] {
                    let mut native = native.make_data().unwrap();
                    let mut rust = rust.make_data().unwrap();
                    let native_times = Rc::new(RefCell::new(Vec::new()));
                    let rust_times = Rc::new(RefCell::new(Vec::new()));
                    let record = |times: Rc<RefCell<Vec<f64>>>| {
                        move |context: ControlContext<'_>, output: ControlOutput<'_>| {
                            times.borrow_mut().push(context.time);
                            controller(context, output);
                        }
                    };
                    let marker = |context: UserSensorContext<'_>, output: &mut [f64]| {
                        output[0] = 0.1 + context.time;
                    };
                    let mut native_callback = ControlCallback::new(record(native_times.clone()));
                    let mut native_sensor = UserSensorCallback::new(marker);
                    rust.set_control_callback(record(rust_times.clone()));
                    rust.set_user_sensor_callback(marker);
                    native.qpos_mut()[0] = 0.16;
                    native.qvel_mut()[0] = -0.1;
                    rust.qpos_mut()[0] = 0.16;
                    rust.qvel_mut()[0] = -0.1;
                    let mut callbacks = EvaluationCallbacks {
                        control: Some(&mut native_callback),
                        sensor: Some(&mut native_sensor),
                        ..Default::default()
                    };
                    for step in 0..12 {
                        native.step_with_callbacks(&mut callbacks).unwrap();
                        rust.step().unwrap();
                        for (field, actual, expected) in [
                            ("position", rust.qpos(), native.qpos()),
                            ("velocity", rust.qvel(), native.qvel()),
                            (
                                "control",
                                &rust.state(State::Control),
                                &native.state(State::Control),
                            ),
                            ("readings", rust.sensordata(), native.sensordata()),
                        ] {
                            assert_eq!(actual.len(), expected.len());
                            for (&actual, &expected) in actual.iter().zip(expected) {
                                assert!(
                                    (actual - expected).abs() < 1e-9,
                                    "{integrator}, {case}, step {step}, {field}: native {expected}, Rust {actual}"
                                );
                            }
                        }
                        let calls = if integrator == "RK4" { 4 } else { 1 };
                        assert_eq!(native_times.borrow().len(), calls);
                        assert_eq!(*rust_times.borrow(), *native_times.borrow());
                        native_times.borrow_mut().clear();
                        rust_times.borrow_mut().clear();
                    }
                    native_callback.finish().unwrap();
                    native_sensor.finish().unwrap();
                }
            }
        }

        #[test]
        fn generalized_force_callback_drives_urdf_without_actuators() {
            if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
                return;
            }
            let xml = br#"<robot name="feedback">
                <mujoco><option gravity="0 0 0" timestep=".004"/></mujoco>
                <link name="world"/>
                <link name="slider"><collision><geometry><sphere radius=".05"/></geometry></collision></link>
                <joint name="axis" type="prismatic"><parent link="world"/><child link="slider"/>
                    <axis xyz="1 0 0"/><limit lower="-.1" upper=".2"/><dynamics damping=".13"/>
                </joint>
            </robot>"#;
            let assets = Assets::new();
            let library = Library::open_installed().unwrap();
            let native = library.load_bundle("feedback.urdf", xml, &assets).unwrap();
            let rust = Model::from_bytes("feedback.urdf", xml, &assets).unwrap();
            let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
            let imported =
                Model::from_bytes("feedback.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                    .unwrap();
            let feedback = |context: ControlContext<'_>, output: ControlOutput<'_>| {
                assert!(output.ctrl.is_empty());
                output.applied_force[0] = 0.37 - 1.2 * context.qpos[0] - 0.14 * context.qvel[0];
            };
            for (native, rust) in [(&native, &rust), (&native, &imported), (&exported, &rust)] {
                let mut native = native.make_data().unwrap();
                let mut rust = rust.make_data().unwrap();
                let mut native_callback = ControlCallback::new(feedback);
                let mut callbacks = EvaluationCallbacks {
                    control: Some(&mut native_callback),
                    ..Default::default()
                };
                rust.set_control_callback(feedback);
                for _ in 0..12 {
                    native.step_with_callbacks(&mut callbacks).unwrap();
                    rust.step().unwrap();
                    assert!((rust.qvel()[0] - native.qvel()[0]).abs() < 1e-10);
                    assert!((rust.qpos()[0] - native.qpos()[0]).abs() < 1e-10);
                }
                assert!(native.qpos()[0] > 0.);
                native_callback.finish().unwrap();
            }
        }
    }
}
