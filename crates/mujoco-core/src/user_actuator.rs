/// The part of an actuator's evaluation selected by a `user` MJCF type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActuatorStage {
    Dynamics,
    Gain,
    Bias,
}

/// Simulation state available to a user actuator.
pub struct UserActuatorContext<'a> {
    pub actuator_id: usize,
    pub stage: ActuatorStage,
    /// The ten `dynprm`, `gainprm`, or `biasprm` values for this stage.
    pub parameters: &'a [f64; 10],
    pub time: f64,
    pub length: f64,
    pub velocity: f64,
    pub qpos: &'a [f64],
    pub qvel: &'a [f64],
    /// The actuator's own activation states.
    pub activation: &'a [f64],
    /// The simulation's controls before interpolation and clamping.
    pub ctrl: &'a [f64],
}

type Evaluate = dyn FnMut(UserActuatorContext<'_>, &mut [f64]);

pub(crate) struct UserActuatorCallback {
    evaluate: Box<Evaluate>,
    panic: Option<Box<dyn std::any::Any + Send>>,
}

impl UserActuatorCallback {
    pub(crate) fn new(evaluate: impl FnMut(UserActuatorContext<'_>, &mut [f64]) + 'static) -> Self {
        Self {
            evaluate: Box::new(evaluate),
            panic: None,
        }
    }

    pub(crate) fn evaluate(&mut self, context: UserActuatorContext<'_>, output: &mut [f64]) {
        let default = if context.stage == ActuatorStage::Gain {
            1.
        } else {
            0.
        };
        output.fill(default);
        if self.panic.is_none()
            && let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                (self.evaluate)(context, output);
            }))
        {
            output.fill(default);
            self.panic = Some(payload);
        }
    }

    pub(crate) fn finish(&mut self) -> Result<(), String> {
        if self.panic.take().is_some() {
            Err("MuJoCo user actuator callback panicked".into())
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Assets, Model, State};
    use std::{cell::Cell, rc::Rc};

    const XML: &str = r#"<mujoco>
        <option integrator="INTEGRATOR" timestep=".003" gravity="0 0 0"/>
        <worldbody>
            <body><joint name="slide" type="slide" axis="1 0 0"/>
                <inertial pos="0 0 0" mass="1.3" diaginertia=".1 .1 .1"/></body>
            <body><joint name="hinge" type="hinge"/>
                <inertial pos="0 0 0" mass="1" diaginertia=".2 .2 .2"/></body>
        </worldbody>
        <actuator>
            <general name="many" joint="slide" dyntype="user" actdim="2" actearly="true"
                     actrange="-.5 .5" dynprm=".9 .6" gaintype="user" gainprm="1.7"
                     biastype="user" biasprm="-.2"/>
            <general name="one" joint="hinge" dyntype="user" dynprm=".8"
                     gaintype="user" gainprm="2.1" biastype="user" biasprm=".1"/>
        </actuator>
        <sensor><user name="marker" dim="1" needstage="pos"/>
            <actuatorfrc actuator="many"/><actuatorfrc actuator="one"/></sensor>
    </mujoco>"#;

    fn controller(context: UserActuatorContext<'_>, output: &mut [f64]) {
        let UserActuatorContext {
            actuator_id,
            stage,
            parameters,
            activation,
            ctrl,
            ..
        } = context;
        match stage {
            ActuatorStage::Dynamics => {
                assert_eq!(output.len(), 2 - actuator_id);
                assert!(output.iter().all(|&value| value == 0.));
                for (index, value) in output.iter_mut().enumerate() {
                    *value = parameters[index] * (ctrl[actuator_id] - activation[index]);
                }
            }
            ActuatorStage::Gain => {
                assert_eq!(output, [1.]);
                output[0] = parameters[0] + 0.2 * context.length;
            }
            ActuatorStage::Bias => {
                assert_eq!(output, [0.]);
                output[0] = parameters[0] * context.velocity;
            }
        }
    }

    #[test]
    fn direct_actuation_only_invokes_actuator_callbacks() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(&XML.replace("INTEGRATOR", "Euler"), &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.forward().unwrap();
        data.ctrl_mut().copy_from_slice(&[0.24, -0.6]);
        data.set_state(State::Activation, &[0.4, 0.3, 0.2]).unwrap();
        let mut full = data.try_clone().unwrap();
        full.set_user_actuator_callback(controller);
        full.forward().unwrap();
        let initial = data.state(crate::StateMask::INTEGRATION);
        let smooth = data.qfrc_smooth().to_vec();
        data.set_control_callback(|_, _| panic!("unexpected control"));
        data.set_user_sensor_callback(|_, _| panic!("unexpected sensor"));
        data.set_user_actuator_callback(controller);
        data.fwd_actuation().unwrap();
        assert_eq!(data.act_dot(), full.act_dot());
        assert_eq!(data.actuator_force(), full.actuator_force());
        assert_eq!(data.qfrc_actuator(), full.qfrc_actuator());
        assert_eq!(data.qfrc_smooth(), smooth);
        data.set_user_actuator_callback(|_, _| panic!("unexpected reevaluation"));
        data.fwd_acceleration().unwrap();
        data.fwd_constraint().unwrap();
        assert_eq!(data.qacc(), full.qacc());
        assert_eq!(data.state(crate::StateMask::INTEGRATION), initial);
    }

    #[test]
    fn staged_contact_solve_matches_forward_and_preserves_split_step() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for integrator in ["Euler", "implicitfast", "discrete"] {
            let xml = format!(
                r#"<mujoco><option integrator="{integrator}" tolerance="1e-12"/>
              <worldbody><geom type="plane" size="1 1 .1"/>
                <body pos="0 0 .09"><joint type="slide" name="z" damping=".1"/>
                <geom size=".1" mass="1"/></body></worldbody>
              <actuator><motor joint="z"/></actuator></mujoco>"#
            );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut data = model.make_data().unwrap();
            // step1 leaves the discrete effective metric unfactored until step2.
            let split = integrator != "discrete";
            if split {
                data.step1().unwrap();
            } else {
                data.forward().unwrap();
            }
            for force in [1., -2.] {
                data.ctrl_mut()[0] = force;
                data.qfrc_applied_mut()[0] = force * 0.5;
                let mut full = model.make_data().unwrap();
                full.ctrl_mut()[0] = force;
                full.qfrc_applied_mut()[0] = force * 0.5;
                full.forward().unwrap();
                let old = data.qacc().to_vec();
                data.fwd_actuation().unwrap();
                data.fwd_acceleration().unwrap();
                assert_eq!(data.qacc(), old);
                assert_eq!(data.qfrc_smooth(), full.qfrc_smooth());
                assert_eq!(data.qacc_smooth(), full.qacc_smooth());
                data.fwd_constraint().unwrap();
                assert!(!data.efc_force().is_empty());
                assert_eq!(data.efc_force(), full.efc_force(), "{integrator}");
                assert_eq!(data.qacc(), full.qacc());
                assert_eq!(data.time(), 0.);
            }
            if split {
                data.step2().unwrap();
                assert_eq!(data.time(), model.timestep());
            }
        }
    }

    #[test]
    fn public_actuator_callback_is_local_and_survives_reset() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(&XML.replace("INTEGRATOR", "Euler"), &Assets::new()).unwrap();
        let mut with_callback = model.make_data().unwrap();
        let mut default = model.make_data().unwrap();
        let mut nested = model.make_data().unwrap();
        let sensor_seen = Rc::new(Cell::new(false));
        let actuator_sensor_seen = sensor_seen.clone();
        let callback_sensor_seen = sensor_seen.clone();
        with_callback.set_user_actuator_callback(move |context, output| {
            // A nested evaluation without a callback uses the defaults even when
            // the native library has installed the outer simulation's bridge.
            assert!(actuator_sensor_seen.get());
            if context.stage == ActuatorStage::Dynamics && context.actuator_id == 0 {
                nested.forward().unwrap();
                assert_eq!(nested.state(State::Activation), [0.; 3]);
            }
            controller(context, output);
        });
        with_callback.set_user_sensor_callback(move |_, output| {
            callback_sensor_seen.set(true);
            output[0] = 0.17;
        });
        for _ in 0..2 {
            sensor_seen.set(false);
            with_callback
                .set_state(State::Control, &[0.27, -0.2])
                .unwrap();
            default.set_state(State::Control, &[0.27, -0.2]).unwrap();
            with_callback.step().unwrap();
            default.step().unwrap();
            assert!(with_callback.state(State::Activation)[1] > 0.);
            assert_eq!(default.state(State::Activation), [0.; 3]);
            assert_eq!(with_callback.sensor(0).unwrap(), [0.17]);
            with_callback.reset();
            default.reset();
        }
        with_callback.clear_user_actuator_callback();
        with_callback
            .set_state(State::Control, &[0.27, -0.2])
            .unwrap();
        with_callback.step().unwrap();
        assert_eq!(with_callback.state(State::Activation), [0.; 3]);
    }

    #[cfg(panic = "unwind")]
    #[test]
    fn actuator_callback_panics_return_an_error() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(&XML.replace("INTEGRATOR", "Euler"), &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.set_user_actuator_callback(|_, _| panic!("callback panic"));
        assert!(
            data.forward()
                .unwrap_err()
                .contains("user actuator callback panicked")
        );
        data.clear_user_actuator_callback();
        data.step().unwrap();
    }

    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    #[test]
    fn callbacks_match_native_at_all_integrator_stages_after_mjb_transfer() {
        use crate::simulation::EvaluationCallbacks;
        use std::{cell::RefCell, rc::Rc};
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        for integrator in ["Euler", "RK4", "implicitfast", "discrete"] {
            let xml = XML.replace("INTEGRATOR", integrator);
            let native = library
                .load_bundle("callbacks.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_xml(&xml, &assets).unwrap();
            let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
            let imported =
                Model::from_bytes("callbacks.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                    .unwrap();
            for (test_case, native, rust) in [
                ("XML", &native, &rust),
                ("Rust MJB", &exported, &rust),
                ("native MJB", &native, &imported),
            ] {
                let mut native = native.make_data().unwrap();
                let mut rust = rust.make_data().unwrap();
                let native_calls = Rc::new(RefCell::new(Vec::new()));
                let rust_calls = Rc::new(RefCell::new(Vec::new()));
                let record = |calls: Rc<RefCell<Vec<_>>>| {
                    move |context: UserActuatorContext<'_>, output: &mut [f64]| {
                        calls
                            .borrow_mut()
                            .push((context.stage, context.actuator_id, context.time));
                        controller(context, output);
                    }
                };
                let mut native_callback = UserActuatorCallback::new(record(native_calls.clone()));
                rust.set_user_actuator_callback(record(rust_calls.clone()));
                for step in 0..10 {
                    let control = [0.25 + 0.013 * f64::from(step), -0.21];
                    rust.set_state(State::Control, &control).unwrap();
                    native.set_state(State::Control, &control).unwrap();
                    if step == 0 {
                        native
                            .forward_with_callbacks(&mut EvaluationCallbacks {
                                actuator: Some(&mut native_callback),
                                ..Default::default()
                            })
                            .unwrap();
                        rust.forward().unwrap();
                    }
                    native
                        .step_with_callbacks(&mut EvaluationCallbacks {
                            actuator: Some(&mut native_callback),
                            ..Default::default()
                        })
                        .unwrap();
                    rust.step().unwrap();
                    for (label, actual, expected) in [
                        ("position", rust.qpos(), native.qpos()),
                        ("velocity", rust.qvel(), native.qvel()),
                        (
                            "activation",
                            &rust.state(State::Activation),
                            &native.state(State::Activation),
                        ),
                        ("force", &rust.sensordata()[1..], &native.sensordata()[1..]),
                    ] {
                        assert_eq!(actual.len(), expected.len());
                        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                            assert!(
                                (a - b).abs() < 1e-9,
                                "{integrator}, {test_case}, step {step}, {label}[{i}]: native {b}, Rust {a}"
                            );
                        }
                    }
                    assert_eq!(
                        *rust_calls.borrow(),
                        *native_calls.borrow(),
                        "{integrator}, {test_case}, step {step}"
                    );
                    rust_calls.borrow_mut().clear();
                    native_calls.borrow_mut().clear();
                }
                native_callback.finish().unwrap();
            }
        }
    }
}
