use crate::ObjectType;

/// The dynamics stage that an MJCF user sensor declares in `needstage`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum SensorStage {
    Position = 1,
    Velocity = 2,
    Acceleration = 3,
}

impl SensorStage {
    #[cfg(feature = "native-bindings")]
    pub(crate) fn from_code(code: i32) -> Option<Self> {
        [Self::Position, Self::Velocity, Self::Acceleration]
            .into_iter()
            .find(|&stage| stage as i32 == code)
    }
}

/// Simulation state available when evaluating one user sensor.
pub struct UserSensorContext<'a> {
    /// Index in `Model::sensors()`.
    pub sensor_id: usize,
    pub stage: SensorStage,
    pub object: Option<(ObjectType, usize)>,
    pub reference: Option<(ObjectType, usize)>,
    pub time: f64,
    pub qpos: &'a [f64],
    pub qvel: &'a [f64],
    /// Computed accelerations, available during the acceleration stage.
    pub qacc: Option<&'a [f64]>,
    pub ctrl: &'a [f64],
}

pub(crate) struct UserSensorCallback {
    evaluate: Box<dyn FnMut(UserSensorContext<'_>, &mut [f64])>,
    panic: Option<Box<dyn std::any::Any + Send>>,
}

impl UserSensorCallback {
    pub(crate) fn new(evaluate: impl FnMut(UserSensorContext<'_>, &mut [f64]) + 'static) -> Self {
        Self {
            evaluate: Box::new(evaluate),
            panic: None,
        }
    }

    pub(crate) fn evaluate(&mut self, context: UserSensorContext<'_>, output: &mut [f64]) {
        if self.panic.is_none()
            && let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                (self.evaluate)(context, output);
            }))
        {
            output.fill(0.);
            self.panic = Some(payload);
        }
    }

    pub(crate) fn finish(&mut self) -> Result<(), String> {
        if self.panic.take().is_some() {
            Err("MuJoCo user sensor callback panicked".into())
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::RefCell, rc::Rc};

    use super::*;
    use crate::{Assets, Model};

    const MODEL: &str = r#"<mujoco>
        <option integrator="INTEGRATOR" gravity="-.2 0 0" timestep=".004">
            <flag sensor="SENSOR_FLAG"/>
        </option>
        <worldbody>
            <body name="body">
                <joint name="slide" type="slide" axis="1 0 0" stiffness="1.3" damping=".7"/>
                <geom size=".05" mass="1.4"/>
            </body>
        </worldbody>
        <actuator><motor joint="slide"/></actuator>
        <sensor>
            <user name="acc" objtype="joint" objname="slide" dim="2" cutoff=".12"/>
            <user name="none" dim="1" needstage="none"/>
            <jointpos name="joint" joint="slide"/>
            <user name="vel" dim="1" needstage="vel" datatype="positive" cutoff=".25"/>
            <user name="pos" objtype="body" objname="body" dim="2" needstage="pos"/>
            <user name="empty" dim="0" needstage="pos"/>
        </sensor>
        <keyframe><key name="sample" qpos=".21" qvel="-.15" ctrl=".17" time=".07"/></keyframe>
    </mujoco>"#;

    #[derive(Debug, PartialEq)]
    struct Call(
        SensorStage,
        usize,
        Option<(ObjectType, usize)>,
        Option<(ObjectType, usize)>,
    );

    fn record(log: Rc<RefCell<Vec<Call>>>) -> impl FnMut(UserSensorContext<'_>, &mut [f64]) {
        move |ctx, output| {
            assert!(output.iter().all(|&value| value == 0.));
            assert_eq!(ctx.qacc.is_some(), ctx.stage == SensorStage::Acceleration);
            log.borrow_mut()
                .push(Call(ctx.stage, ctx.sensor_id, ctx.object, ctx.reference));
            match ctx.stage {
                SensorStage::Position if !output.is_empty() => {
                    output.copy_from_slice(&[ctx.qpos[0], ctx.time]);
                }
                SensorStage::Velocity => output[0] = ctx.qvel[0] + ctx.ctrl[0],
                SensorStage::Acceleration => {
                    output.copy_from_slice(&[ctx.qacc.unwrap()[0], ctx.ctrl[0]]);
                }
                SensorStage::Position => {}
            }
        }
    }

    #[test]
    fn individual_stages_preserve_other_readings_and_state() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use SensorStage::*;
        for enabled in [true, false] {
            let xml = MODEL
                .replace("INTEGRATOR", "Euler")
                .replace("SENSOR_FLAG", if enabled { "enable" } else { "disable" })
                .replace(
                    "</sensor>",
                    r#"<jointvel joint="slide"/><jointactuatorfrc joint="slide"/>
                    <jointpos joint="slide" nsample="4" delay=".004"/>
                    <e_kinetic/></sensor>"#,
                );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut data = model.make_data().unwrap();
            data.reset_keyframe(0).unwrap();
            data.forward_skip(crate::ForwardSkip::None, true).unwrap();
            let mut full = data.try_clone().unwrap();
            full.set_user_sensor_callback(record(Rc::default()));
            full.forward().unwrap();
            let log = Rc::new(RefCell::new(Vec::new()));
            data.set_user_sensor_callback(record(log.clone()));
            data.set_control_callback(|_, _| panic!("unexpected control callback"));
            let initial = data.state(crate::StateMask::INTEGRATION);
            for (stage, ids) in [
                (Velocity, &[3usize, 6][..]),
                (Acceleration, &[0, 7]),
                (Position, &[2, 4, 5, 8, 9]),
            ] {
                let previous = data.try_clone().unwrap();
                log.borrow_mut().clear();
                data.evaluate_sensor_stage(stage).unwrap();
                assert_eq!(data.state(crate::StateMask::INTEGRATION), initial);
                for id in 0..10 {
                    let expected = if ids.contains(&id) { &full } else { &previous };
                    assert_eq!(
                        data.sensor(id),
                        expected.sensor(id),
                        "{stage:?} sensor {id}"
                    );
                }
                let calls = log.borrow();
                assert_eq!(
                    calls.len(),
                    if !enabled {
                        0
                    } else if stage == Position {
                        2
                    } else {
                        1
                    }
                );
                assert!(calls.iter().all(|call| call.0 == stage));
            }
            assert_eq!(data.sensordata(), full.sensordata());
            assert_eq!(data.energy()[1], data.sensor(9).unwrap()[0]);
            data.clear_control_callback();
            data.step1().unwrap();
            data.evaluate_sensor_stage(Position).unwrap();
            data.step2().unwrap();
        }
    }

    #[test]
    fn public_user_sensor_callback_survives_resets_and_is_local_to_data() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(
            &MODEL
                .replace("INTEGRATOR", "Euler")
                .replace("SENSOR_FLAG", "enable"),
            &Assets::new(),
        )
        .unwrap();
        let mut outer = model.make_data().unwrap();
        let mut nested = model.make_data().unwrap();
        let nested_values = Rc::new(RefCell::new(Vec::new()));
        let observed = nested_values.clone();
        nested.set_user_sensor_callback(|_, output| output.fill(0.08));
        let log = Rc::new(RefCell::new(Vec::new()));
        let mut evaluate = record(log.clone());
        outer.set_user_sensor_callback(move |context, output| {
            if context.sensor_id == 4 {
                nested.forward().unwrap();
                observed.borrow_mut().push(nested.sensor(4).unwrap()[0]);
            }
            evaluate(context, output);
        });
        outer.reset_keyframe(0).unwrap();
        outer.forward().unwrap();
        assert_eq!(outer.sensor(4).unwrap(), &[0.21, 0.07]);
        assert_eq!(outer.sensor(1).unwrap(), &[0.]);
        outer.reset();
        outer.step().unwrap();
        assert_eq!(outer.sensor(4).unwrap(), &[0., 0.]);
        assert_eq!(&*nested_values.borrow(), &[0.08, 0.08]);
        assert_eq!(log.borrow().len(), 8);

        outer.clear_user_sensor_callback();
        outer.forward().unwrap();
        assert_eq!(outer.sensor(0).unwrap(), &[0., 0.]);
        assert_eq!(log.borrow().len(), 8);
    }

    #[test]
    fn panicking_sensor_callback_does_not_leak_into_later_evaluations() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(
            &MODEL
                .replace("INTEGRATOR", "Euler")
                .replace("SENSOR_FLAG", "enable"),
            &Assets::new(),
        )
        .unwrap();
        let mut data = model.make_data().unwrap();
        let mut other = model.make_data().unwrap();
        let mut first = true;
        data.set_user_sensor_callback(move |_, output| {
            output.fill(0.04);
            assert!(!std::mem::take(&mut first), "test sensor panic");
        });
        assert!(
            data.step()
                .unwrap_err()
                .contains("user sensor callback panicked")
        );
        assert_eq!(data.sensor(4).unwrap(), &[0., 0.]);
        other.forward().unwrap();
        assert_eq!(other.sensor(4).unwrap(), &[0., 0.]);
        data.forward().unwrap();
        assert_eq!(data.sensor(4).unwrap(), &[0.04, 0.04]);
    }

    #[cfg(all(feature = "native-bindings", feature = "rust-engine"))]
    #[test]
    fn callback_stages_and_values_match_native_after_hermetic_transfer() {
        use crate::{State, native::Library};

        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        for (integrator, flag) in [("Euler", "enable"), ("RK4", "enable"), ("Euler", "disable")] {
            let xml = MODEL
                .replace("INTEGRATOR", integrator)
                .replace("SENSOR_FLAG", flag);
            let source = Model::from_xml(&xml, &assets).unwrap();
            let native = library
                .load_bundle("model.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_bytes("model.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                .unwrap();
            let exported = library
                .load_mjb(&source.to_hermetic_mjb().unwrap())
                .unwrap();
            let mut rust = rust.make_data().unwrap();
            let mut native = exported.make_data().unwrap();
            let rust_log = Rc::new(RefCell::new(Vec::new()));
            let native_log = Rc::new(RefCell::new(Vec::new()));
            rust.set_user_sensor_callback(record(rust_log.clone()));
            let mut callback = UserSensorCallback::new(record(native_log.clone()));
            for step in 0..12 {
                if step == 0 || step == 6 {
                    rust.reset_keyframe(0).unwrap();
                    native.reset_keyframe(0).unwrap();
                }
                let ctrl = if step % 2 == 0 { 1. } else { -0.7 };
                rust.set_state(State::Control, &[ctrl]).unwrap();
                native.set_state(State::Control, &[ctrl]).unwrap();
                if step % 3 == 0 {
                    rust.forward().unwrap();
                    native
                        .forward_with_user_sensors(Some(&mut callback))
                        .unwrap();
                } else {
                    rust.step().unwrap();
                    native.step_with_user_sensors(Some(&mut callback)).unwrap();
                }
                callback.finish().unwrap();
                assert_eq!(*rust_log.borrow(), *native_log.borrow());
                if flag == "enable" {
                    assert_eq!(
                        &rust_log.borrow()[step * 4..],
                        &[
                            Call(SensorStage::Position, 4, Some((ObjectType::Body, 1)), None),
                            Call(SensorStage::Position, 5, None, None),
                            Call(SensorStage::Velocity, 3, None, None),
                            Call(
                                SensorStage::Acceleration,
                                0,
                                Some((ObjectType::Joint, 0)),
                                None
                            ),
                        ]
                    );
                } else {
                    assert!(rust_log.borrow().is_empty());
                }
                for (channel, (actual, expected)) in rust
                    .sensordata()
                    .iter()
                    .zip(native.sensordata())
                    .enumerate()
                {
                    assert!(
                        (actual - expected).abs() < 1e-10,
                        "{integrator} {flag} step {step} channel {channel}: {actual} vs {expected}"
                    );
                }
            }
        }
    }
}
