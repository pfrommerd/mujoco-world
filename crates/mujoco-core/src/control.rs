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
