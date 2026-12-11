//! Sampling metadata and checked history initialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Interpolation {
    Hold = 0,
    Linear = 1,
    Cubic = 2,
}

impl Interpolation {
    pub(crate) fn from_code(code: i32) -> Self {
        match code {
            1 => Self::Linear,
            2 => Self::Cubic,
            _ => Self::Hold,
        }
    }
}

/// History layout for one actuator or sensor, including objects without buffers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HistoryInfo {
    pub samples: usize,
    pub dimension: usize,
    pub interpolation: Interpolation,
    pub delay: f64,
    /// Sensor sampling period and phase. Both are zero for actuators.
    pub interval: [f64; 2],
}

#[derive(Clone, Copy)]
pub(crate) enum HistoryTarget {
    Control(usize),
    Sensor(usize),
}

impl HistoryInfo {
    pub(crate) fn validate(
        self,
        times: Option<&[f64]>,
        values: &[f64],
        phase: f64,
    ) -> Result<(), String> {
        if self.samples == 0 {
            return Err("Object has no history buffer".into());
        }
        if !phase.is_finite()
            || self.samples.checked_mul(self.dimension) != Some(values.len())
            || values.iter().any(|x| !x.is_finite())
        {
            return Err(
                "Expected a finite phase and one complete finite vector per history sample".into(),
            );
        }
        if let Some(times) = times {
            if times.len() != self.samples {
                return Err("Expected one timestamp per history sample".into());
            }
            self.check_times(times, 0)?;
        }
        Ok(())
    }

    pub(crate) fn check_times(self, times: &[f64], oldest: usize) -> Result<(), String> {
        let mut previous = None;
        for &time in times[oldest..].iter().chain(&times[..oldest]) {
            if !time.is_finite() || previous.is_some_and(|prev: f64| time - prev < 1e-15) {
                return Err("History times must be finite and strictly increasing".into());
            }
            previous = Some(time);
        }
        Ok(())
    }
}

pub(crate) fn validate_buffer_timestamps(buffer: &[f64], samples: usize) -> Result<(), String> {
    let cursor = *buffer.get(1).ok_or("Missing MuJoCo history cursor")?;
    super::validate_history_cursor(cursor, samples)?;
    let times = buffer
        .get(2..2 + samples)
        .ok_or("Missing MuJoCo history timestamps")?;
    let oldest = (cursor as usize + 1) % samples;
    let mut ordered = times[oldest..].iter().chain(&times[..oldest]);
    if let Some(&first) = ordered.next() {
        let mut previous = first;
        for &time in ordered {
            if time <= previous {
                return Err("History state timestamps must be strictly increasing".into());
            }
            previous = time;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::{Assets, Interpolation::*, Model, State};
    const XML: &str = r#"<mujoco>
    <option timestep=".01" gravity="0 0 0"/>
    <worldbody><body><joint name="x" type="slide"/><geom size=".1" mass="1"/><site name="s"/></body></worldbody>
    <actuator>
        <pid joint="x" input="pos vel ff" kp="1" kv=".1" nsample="4" delay=".01" interp="linear"/>
        <motor joint="x"/>
    </actuator>
    <sensor>
        <framepos objtype="site" objname="s" nsample="4" delay=".01" interp="cubic"/>
        <jointvel joint="x"/>
        <jointpos joint="x" nsample="3" interval=".03 -.005"/>
    </sensor></mujoco>"#;
    const TIMES: [f64; 4] = [-0.06, -0.03, -0.01, 0.];
    const VALUES: [f64; 12] = [1., 2., 3., 4., 5., 6., 8., 9., 10., 11., 12., 13.];

    #[test]
    fn delayed_quaternion_history_survives_restore_and_resets_at_keyframe() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option timestep=".01" gravity="0 0 0"/>
            <worldbody><body><joint name="ball" type="ball"/><geom size=".1" mass="1"/></body></worldbody>
            <actuator><orientation joint="ball" input="quat" kp=".2" kv=".1"
                nsample="3" delay=".01" interp="linear"/></actuator>
            <sensor><ballquat joint="ball" nsample="3" delay=".01" interval=".025 -.004"/></sensor>
            <keyframe><key time=".25" ctrl="0 1 0 0"/></keyframe>
        </mujoco>"#;
        let assets = Assets::new();
        macro_rules! check {
            ($model:expr) => {{
                let model = $model;
                let mut source = model.make_data().unwrap();
                let initial = source.state(State::History);
                assert_eq!(source.read_ctrl(0, source.time(), None).unwrap(), [1., 0., 0., 0.]);
                assert_eq!(source.read_sensor(0, source.time(), None).unwrap(), [0.; 4]);
                for i in 1..=8 {
                    let angle = i as f64 * 0.05;
                    source.ctrl_mut().copy_from_slice(&[angle.cos(), 0., 0., angle.sin()]);
                    source.step().unwrap();
                }
                let mask = crate::StateMask::INTEGRATION;
                let checkpoint = source.state(mask);
                let mut restored = model.make_data().unwrap();
                restored.set_state(mask, &checkpoint).unwrap();
                assert_eq!(restored.state(mask), checkpoint);
                let seeded = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.];
                for data in [&mut source, &mut restored] {
                    data.init_ctrl_history(0, None, &seeded).unwrap();
                    assert_eq!(data.read_ctrl(0, 0.06, Some(Hold)).unwrap(), seeded[..4]);
                    assert_eq!(data.read_ctrl(0, 0.09, None).unwrap(), seeded[8..]);
                    data.step().unwrap();
                }
                assert_eq!(source.state(State::History), restored.state(State::History));
                let evolved = restored.state(State::History);
                for data in [&mut source, &mut restored] {
                    data.reset_keyframe(0).unwrap();
                    assert_eq!(data.time(), 0.25);
                    assert_eq!(data.ctrl(), &[0., 1., 0., 0.]);
                    assert_eq!(data.state(State::History), initial);
                    assert_eq!(data.read_ctrl(0, data.time(), None).unwrap(), [1., 0., 0., 0.]);
                }
                (initial, evolved)
            }};
        }
        let model = Model::from_xml(xml, &assets).unwrap();
        let expected = check!(&model);
        let binary = model.to_hermetic_mjb().unwrap();
        assert_eq!(
            check!(Model::from_bytes("history.mjb", &binary, &assets).unwrap()),
            expected
        );
        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            let native = check!(crate::backends::native::Model::from_xml(xml, &assets).unwrap());
            assert_eq!(native.0, expected.0);
            for (actual, reference) in expected.1.into_iter().zip(native.1) {
                assert!((actual - reference).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn negative_delay_distinguishes_explicit_reads_from_sensor_evaluation() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco><option timestep=".01" gravity="0 0 0"/>
            <worldbody><body><joint name="j" type="slide"/><geom size=".1" mass="1"/></body></worldbody>
            <actuator><motor joint="j" nsample="3" delay="-.02" interp="linear"/>
                      <motor joint="j" delay="-.02"/></actuator>
            <sensor><jointpos joint="j" nsample="3" delay="-.02" interp="linear"/></sensor>
            </mujoco>"#;
        let assets = Assets::new();
        macro_rules! check {
            ($model:expr) => {{
                let mut data = $model.make_data().unwrap();
                let times = [-0.01, 0.01, 0.03];
                data.init_ctrl_history(0, Some(&times), &[1., 2., 4.]).unwrap();
                data.init_sensor_history(0, Some(&times), &[10., 20., 40.], 0.).unwrap();
                data.qpos_mut()[0] = 0.25;
                data.ctrl_mut().copy_from_slice(&[9., 5.]);
                data.forward().unwrap();
                assert_eq!(data.actuator_force(), &[3., 5.]);
                assert_eq!(data.read_ctrl(0, 0., None).unwrap(), [3.]);
                assert_eq!(data.read_ctrl(1, 0., None).unwrap(), [5.]);
                assert_eq!(data.sensor(0).unwrap(), &[0.25]);
                assert_eq!(data.read_sensor(0, 0., None).unwrap(), [30.]);
            }};
        }
        let source = Model::from_xml(xml, &assets).unwrap();
        check!(source);
        let bytes = source.to_hermetic_mjb().unwrap();
        check!(Model::from_bytes("negative-delay.mjb", &bytes, &assets).unwrap());
        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            check!(crate::backends::native::Model::from_xml(xml, &assets).unwrap());
            check!(crate::backends::native::Model::from_bytes("negative-delay.mjb", &bytes, &assets).unwrap());
        }
    }

    #[test]
    fn mjcf_rejects_timing_attributes_on_user_sensors() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let assets = Assets::new();
        for attribute in [r#"nsample="3""#, r#"interval=".03""#, r#"delay=".01""#, r#"interp="linear""#] {
            let xml = format!(r#"<mujoco><sensor><user dim="1" {attribute}/></sensor></mujoco>"#);
            assert!(Model::from_xml(&xml, &assets).is_err());
            #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
            if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
                assert!(crate::backends::native::Model::from_xml(&xml, &assets).is_err());
            }
        }
    }

    #[test]
    fn seeded_histories_and_checked_input() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(XML, &Assets::new()).unwrap();
        assert_eq!(model.ctrl_history_info(0).unwrap().dimension, 3);
        assert_eq!(
            model.sensor_history_info(2).unwrap().interval,
            [0.03, -0.005]
        );
        assert!(model.sensor_history_info(3).is_none());
        let mut d = model.make_data().unwrap();
        d.init_ctrl_history(0, Some(&TIMES), &VALUES).unwrap();
        d.init_sensor_history(0, Some(&TIMES), &VALUES, -0.01)
            .unwrap();
        assert_eq!(d.read_ctrl(0, -1., None).unwrap(), VALUES[..3]);
        assert_eq!(d.read_sensor(0, 1., None).unwrap(), VALUES[9..]);
        assert_eq!(d.read_ctrl(0, -0.01, Some(Hold)).unwrap(), VALUES[3..6]);
        assert_eq!(d.read_sensor(0, 0., None).unwrap(), VALUES[6..9]);
        for (x, y) in d
            .read_ctrl(0, -0.01, None)
            .unwrap()
            .into_iter()
            .zip([6., 7., 8.])
        {
            assert!((x - y).abs() < 1e-12);
        }
        d.ctrl_mut()[3] = 7.;
        assert_eq!(d.read_ctrl(1, -1., Some(Cubic)).unwrap(), [7.]);
        assert_eq!(d.read_sensor(1, -1., None).unwrap(), d.sensor(1).unwrap());
        assert!(d.read_sensor(0, f64::NAN, None).is_none());
        assert!(d.read_ctrl(99, 0., None).is_none());
        let saved = d.state(State::History);
        assert!(
            d.init_ctrl_history(0, Some(&[0., 1., 1., 2.]), &VALUES)
                .is_err()
        );
        assert!(d.init_ctrl_history(0, None, &VALUES[..11]).is_err());
        assert!(
            d.init_sensor_history(0, Some(&TIMES), &VALUES, f64::NAN)
                .is_err()
        );
        assert!(d.init_sensor_history(1, None, &[], 0.).is_err());
        assert!(d.init_ctrl_history(2, None, &[]).is_err());
        assert_eq!(d.state(State::History), saved);
    }

    #[test]
    fn restoring_history_rejects_unordered_times_atomically() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(XML, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        for _ in 0..5 {
            data.step().unwrap();
        }
        let mask = State::Time | State::History;
        let original = data.state(mask);
        data.set_state(mask, &original).unwrap();
        let mut invalid = original.clone();
        invalid[0] += 1.;
        invalid[3] = invalid[4];
        assert!(data.set_state(mask, &invalid).is_err());
        assert_eq!(data.state(mask), original);
    }

    #[test]
    fn negative_sample_counts_read_current_values_without_a_buffer() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco><worldbody><body><joint name="j"/><geom size=".1"/></body></worldbody>
            <actuator><motor joint="j" nsample="-1"/></actuator>
            <sensor><jointpos joint="j" nsample="-1"/></sensor></mujoco>"#;
        let model = Model::from_xml(xml, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.ctrl_mut()[0] = 2.;
        data.qpos_mut()[0] = 0.3;
        data.forward().unwrap();
        assert_eq!(data.state_size(State::History), 0);
        assert_eq!(data.read_ctrl(0, 1., None).unwrap(), [2.]);
        assert_eq!(data.read_sensor(0, -1., None).unwrap(), [0.3]);
    }

    #[test]
    fn absent_history_can_coexist_with_active_buffers_during_stepping() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco><option timestep=".01" gravity="0 0 0"/>
            <worldbody><body><joint name="j"/><geom size=".1"/></body></worldbody>
            <actuator><motor joint="j" nsample="-1"/><motor joint="j" nsample="2"/></actuator>
            <sensor><clock nsample="-1"/><clock nsample="2" delay=".01"/></sensor>
            </mujoco>"#;
        let assets = Assets::new();
        let source = Model::from_xml(xml, &assets).unwrap();
        let bytes = source.to_hermetic_mjb().unwrap();
        let mjb = Model::from_bytes("history.mjb", &bytes, &assets).unwrap();
        for model in [&source, &mjb] {
            let mut data = model.make_data().unwrap();
            for step in 0..4 {
                let command = step as f64;
                data.ctrl_mut().copy_from_slice(&[command, command + 1.]);
                let time = data.time();
                data.step().unwrap();
                assert_eq!(data.read_ctrl(0, time, None).unwrap(), [command]);
                assert_eq!(data.read_ctrl(1, time, None).unwrap(), [command + 1.]);
                assert_eq!(data.read_sensor(0, time, None).unwrap(), [time]);
                assert_eq!(data.read_sensor(1, time + 0.01, None).unwrap(), [time]);
            }
            assert_eq!(data.state_size(State::History), 12);
        }
    }

    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    #[test]
    fn packed_checkpoints_resume_delayed_actuation_on_either_backend() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
          <size nuserdata="2"/>
          <option timestep=".01" gravity="0 0 0"/>
          <worldbody>
            <body><joint name="j" type="slide" damping=".1"/><geom size=".1" mass="1"/></body>
            <body mocap="true" pos="1 0 0"/>
          </worldbody>
          <actuator>
            <general joint="j" dyntype="filterexact" dynprm=".03" actearly="true"
                     nsample="4" delay=".015" interp="linear"/>
          </actuator>
          <sensor>
            <jointpos joint="j" nsample="4" delay=".02"/>
            <jointvel joint="j" nsample="4" interval=".02"/>
          </sensor>
        </mujoco>"#;
        let assets = Assets::new();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
        let signature = crate::StateMask::INTEGRATION;
        let compare = |left: &[f64], right: &[f64]| {
            assert_eq!(left.len(), right.len());
            for (i, (&a, &b)) in left.iter().zip(right).enumerate() {
                assert!((a - b).abs() < 1e-10, "state entry {i}: {a} vs {b}");
            }
        };

        let mut source_rust = rust.make_data().unwrap();
        let mut source_native = native.make_data().unwrap();
        for step in 0..7 {
            source_rust.ctrl_mut()[0] = 0.11 * f64::from(step + 1);
            source_native.ctrl_mut()[0] = -0.13 * f64::from(step + 1);
            source_rust.step().unwrap();
            source_native.step().unwrap();
        }
        source_rust
            .set_state(State::UserData, &[0.5, -0.1])
            .unwrap();
        source_native
            .set_state(State::UserData, &[-0.5, 0.1])
            .unwrap();
        let from_rust = source_rust.state(signature);
        let from_native = source_native.state(signature);
        assert_ne!(from_rust, from_native);

        for checkpoint in [from_rust, from_native] {
            let mut resumed_rust = rust.make_data().unwrap();
            let mut resumed_native = native.make_data().unwrap();
            resumed_rust.set_state(signature, &checkpoint).unwrap();
            resumed_native.set_state(signature, &checkpoint).unwrap();
            assert_eq!(resumed_native.state(signature), checkpoint);
            assert_eq!(resumed_rust.state(signature), checkpoint);
            for input in [0.2, 0.1, -0.3, 0.4] {
                resumed_rust.ctrl_mut()[0] = input;
                resumed_native.ctrl_mut()[0] = input;
                resumed_rust.step().unwrap();
                resumed_native.step().unwrap();
                compare(
                    &resumed_rust.state(signature),
                    &resumed_native.state(signature),
                );
                compare(resumed_rust.sensordata(), resumed_native.sensordata());
            }
        }
    }

    #[cfg(feature = "native-bindings")]
    #[test]
    fn split_steps_match_native_with_delayed_controls_and_sensors() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco><option timestep=".01" gravity="0 0 0" integrator="INTEGRATOR"/>
            <worldbody><body><joint name="j" type="slide"/><geom size=".1" mass="1"/></body></worldbody>
            <actuator><motor name="motor" joint="j" nsample="3" delay=".01"/></actuator>
            <sensor>
                <jointpos joint="j" nsample="3" delay=".01"/>
                <jointvel joint="j" nsample="3" interval=".02"/>
                <actuatorfrc actuator="motor" nsample="3" delay=".01"/>
            </sensor></mujoco>"#;
        let assets = Assets::new();
        for integrator in ["Euler", "RK4", "implicit", "discrete"] {
            let xml = xml.replace("INTEGRATOR", integrator);
            let model = Model::from_xml(&xml, &assets).unwrap();
            let reference = crate::backends::native::Model::from_xml(&xml, &assets).unwrap();
            let mut rust = model.make_data().unwrap();
            let mut native = reference.make_data().unwrap();
            let compare = |label, left: &[f64], right: &[f64]| {
                assert_eq!(left.len(), right.len());
                for (&a, &b) in left.iter().zip(right) {
                    assert!((a - b).abs() < 1e-10, "{integrator} {label}: {a} vs {b}");
                }
            };
            for step in 0..7 {
                let time = rust.time();
                rust.step1().unwrap();
                native.step1().unwrap();
                assert_eq!(rust.time(), time);
                compare("step1 sensors", rust.sensordata(), native.sensordata());
                let input = (step as f64 + 1.) * (-1_f64).powi(step);
                rust.ctrl_mut()[0] = input;
                native.ctrl_mut()[0] = input;
                rust.step2().unwrap();
                native.step2().unwrap();
                compare("force", rust.actuator_force(), native.actuator_force());
                compare("step2 sensors", rust.sensordata(), native.sensordata());
                compare("position", rust.qpos(), native.qpos());
                compare("velocity", rust.qvel(), native.qvel());
                compare(
                    "history",
                    &rust.state(State::History),
                    &native.state(State::History),
                );
                assert_eq!(rust.time(), native.time());
            }
        }
    }

    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    #[test]
    fn wrapped_reads_and_initialization_match_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(XML, &Assets::new()).unwrap();
        let native = crate::backends::native::Model::from_xml(XML, &Assets::new()).unwrap();
        for i in 0..3 {
            assert_eq!(model.ctrl_history_info(i), native.ctrl_history_info(i));
            assert_eq!(model.sensor_history_info(i), native.sensor_history_info(i));
        }
        let mut a = model.make_data().unwrap();
        let mut b = native.make_data().unwrap();
        for i in 0..5 {
            a.step().unwrap();
            b.step().unwrap();
            assert_eq!(a.time(), b.time(), "step {i}");
        }
        let before = a.state(State::History);
        assert_ne!(before[1], 3.);
        for times in [None, Some(TIMES.as_slice())] {
            a.init_ctrl_history(0, times, &VALUES).unwrap();
            b.init_ctrl_history(0, times, &VALUES).unwrap();
            a.init_sensor_history(0, times, &VALUES, 0.02).unwrap();
            b.init_sensor_history(0, times, &VALUES, 0.02).unwrap();
            a.init_sensor_history(2, None, &[2., 3., 4.], 0.04).unwrap();
            b.init_sensor_history(2, None, &[2., 3., 4.], 0.04).unwrap();
            assert_eq!(a.state(State::History), b.state(State::History));
            for interp in [None, Some(Hold), Some(Linear), Some(Cubic)] {
                for i in -35..35 {
                    let time = i as f64 * 0.002;
                    for (x, y) in [
                        (a.read_ctrl(0, time, interp), b.read_ctrl(0, time, interp)),
                        (
                            a.read_sensor(0, time, interp),
                            b.read_sensor(0, time, interp),
                        ),
                    ] {
                        for (u, v) in x.unwrap().iter().zip(y.unwrap()) {
                            assert!((u - v).abs() < 1e-12, "{time} {interp:?} {u} {v}");
                        }
                    }
                }
            }
            a.forward().unwrap();
            b.forward().unwrap();
            assert_eq!(a.sensordata(), b.sensordata());
        }
    }
}
