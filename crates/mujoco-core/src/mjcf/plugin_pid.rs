//! MuJoCo's mujoco.pid actuator plugin. Its activation layout differs from
//! the built-in PID gain and dynamics types.
use super::{ActivationKind, Actuator, PluginDefinition};

pub(crate) const KEYS: &[&str] = &["kp", "ki", "kd", "imax", "slewmax"];

#[derive(Clone, Copy, Debug)]
pub(crate) struct Pid {
    kp: f64,
    ki: f64,
    kd: f64,
    integral_limit: Option<f64>,
    slew: Option<f64>,
}

impl Pid {
    pub fn parse(plugin: &PluginDefinition) -> Result<Option<Self>, String> {
        if plugin.kind != "mujoco.pid" {
            return Ok(None);
        }
        if let Some(key) = plugin
            .config
            .keys()
            .find(|key| !KEYS.contains(&key.as_str()))
        {
            return Err(format!("Unknown mujoco.pid attribute {key:?}"));
        }
        let number = |key: &str| {
            plugin
                .config
                .get(key)
                .filter(|v| !v.is_empty())
                .map(|v| {
                    let value = v.trim_ascii();
                    if value.is_empty() {
                        // strtod returns zero for a present, whitespace-only
                        // value. In particular, slewmax still has a state slot.
                        return Ok(0.);
                    }
                    value
                        .parse::<f64>()
                        .ok()
                        .filter(|v| v.is_finite())
                        .ok_or_else(|| format!("Invalid mujoco.pid {key}"))
                })
                .transpose()
        };
        let ki = number("ki")?.unwrap_or_default();
        let integral_limit = number("imax")?.filter(|_| ki != 0.).map(|imax| imax / ki);
        let slew = number("slewmax")?;
        if integral_limit.is_some_and(|v| v < 0.) || slew.is_some_and(|v| v < 0.) {
            return Err("Invalid mujoco.pid integral or slew limit".into());
        }
        Ok(Some(Self {
            kp: number("kp")?.unwrap_or_default(),
            ki,
            kd: number("kd")?.unwrap_or_default(),
            integral_limit,
            slew,
        }))
    }

    pub fn state_count(self) -> usize {
        usize::from(self.ki != 0.) + usize::from(self.slew.is_some())
    }

    pub fn activation_count(self, kind: Option<ActivationKind>) -> Result<usize, String> {
        let extra = match kind {
            Some(
                ActivationKind::Integrator | ActivationKind::Filter | ActivationKind::FilterExact,
            ) => 1,
            None | Some(ActivationKind::Plugin | ActivationKind::Muscle | ActivationKind::User) => {
                0
            }
            _ => return Err("Unsupported mujoco.pid dynamics".into()),
        };
        Ok(self.state_count() + extra)
    }

    pub fn shares_target_slot(kind: ActivationKind) -> bool {
        matches!(kind, ActivationKind::Muscle | ActivationKind::User)
    }

    pub fn force(
        self,
        actuator: &Actuator,
        time: f64,
        dt: f64,
        setpoint: f64,
        dynamics_input: f64,
        length: f64,
        velocity: f64,
        state: &[f64],
        rates: &mut [f64],
    ) -> f64 {
        let mut target = setpoint;
        let mut early_target = setpoint;
        let mut speed = 0.;
        let mut index = 0;
        let mut shared_target = None;
        if let Some(act) = &actuator.activation {
            if act.count == 0 {
                return 0.;
            }
            index = act.index;
            if act.kind != ActivationKind::Plugin {
                let last = act.index + act.count - 1;
                target = state[last];
                if Self::shares_target_slot(act.kind) {
                    shared_target = Some((last, act));
                    early_target = target;
                } else {
                    speed = act.rate(target, dynamics_input);
                    rates[last] = speed;
                    early_target = if act.early {
                        act.advance(target, speed, dt)
                    } else {
                        target
                    };
                }
            }
        }
        if let Some(slew) = self.slew {
            let slot = index + usize::from(self.ki != 0.);
            let previous = state[slot];
            if time > 0. {
                let limit = |x: f64| x.clamp(previous - slew * dt, previous + slew * dt);
                target = limit(target);
                early_target = limit(early_target);
            }
            rates[slot] = (target - previous) / dt;
        }
        let next_integral = |error: f64| {
            let value = state[index] + error * dt;
            self.integral_limit
                .map_or(value, |limit| value.clamp(-limit, limit))
        };
        if self.ki != 0. {
            rates[index] = (next_integral(target - length) - state[index]) / dt;
        }
        // These modes read the final plugin slot as the target and use its
        // plugin-computed activation rate.
        if let Some((slot, act)) = shared_target {
            speed = rates[slot];
            if act.early {
                early_target = act.advance(state[slot], speed, dt);
            }
        }
        let error = early_target - length;
        let integral = if self.ki != 0. {
            next_integral(error)
        } else {
            0.
        };
        self.kp * error + self.kd * (speed - velocity) + self.ki * integral
    }
}

#[cfg(test)]
mod tests {
    use crate::{Assets, Model, State};

    #[cfg(feature = "native-bindings")]
    #[test]
    fn pid_whitespace_configuration_preserves_native_slew_slot() {
        use crate::backends::native::Model as Native;

        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let assets = Assets::new();
        let xml = r#"<mujoco>
            <option timestep=".01" gravity="0 0 0"/>
            <extension><plugin plugin="mujoco.pid"/></extension>
            <worldbody><body><joint name="j" type="slide"/><geom size=".1" mass="1"/></body></worldbody>
            <actuator><plugin joint="j" plugin="mujoco.pid" actdim="1">
                <config key="kp" value="2"/><config key="ki" value=" "/>
                <config key="slewmax" value=" "/>
            </plugin></actuator>
        </mujoco>"#;
        let reference = Native::from_xml(xml, &assets).unwrap();
        let source = Model::from_xml(xml, &assets).unwrap();
        let imported =
            Model::from_bytes("pid.mjb", &reference.to_hermetic_mjb().unwrap(), &assets).unwrap();
        let mut native = reference.make_data().unwrap();
        let expected = [2., 1.9996];
        for (step, control) in [1., -1.].into_iter().enumerate() {
            native.set_state(State::Control, &[control]).unwrap();
            native.step().unwrap();
            assert!((native.actuator_force()[0] - expected[step]).abs() < 1e-10);
            assert_eq!(native.state(State::Activation), [1.]);
        }
        for model in [&source, &imported] {
            let mut data = model.make_data().unwrap();
            for (step, control) in [1., -1.].into_iter().enumerate() {
                data.set_state(State::Control, &[control]).unwrap();
                data.step().unwrap();
                assert!((data.actuator_force()[0] - expected[step]).abs() < 1e-10);
                assert_eq!(data.state(State::Activation), [1.]);
            }
        }
    }

    #[test]
    fn pid_plugin_uses_live_setpoint_and_delayed_filter_input() {
        let xml = r#"<mujoco>
            <option timestep=".01" actuatorgroupdisable="1"><flag clampctrl="disable"/></option>
            <extension><plugin plugin="mujoco.pid"/></extension>
            <worldbody>
                <body><joint name="live" type="slide"/><geom size=".1" contype="0" conaffinity="0"/></body>
                <body><joint name="filtered" type="slide"/><geom size=".1" contype="0" conaffinity="0"/></body>
            </worldbody>
            <actuator>
                <plugin joint="live" group="1" plugin="mujoco.pid" nsample="3" delay=".02" ctrlrange="-1 1">
                    <config key="kp" value="2"/>
                </plugin>
                <plugin joint="filtered" plugin="mujoco.pid" nsample="3" delay=".02" ctrlrange="-1 1"
                    dyntype="filter" dynprm=".1" actdim="1">
                    <config key="kd" value=".4"/>
                </plugin>
            </actuator>
        </mujoco>"#;
        let assets = Assets::new();
        let model = Model::from_xml(xml, &assets).unwrap();
        let mut data = model.make_data().unwrap();
        #[cfg(feature = "native-bindings")]
        let mut reference = std::env::var_os("MUJOCO_CORE_LIBRARY").map(|_| {
            crate::backends::native::Model::from_xml(xml, &assets)
                .unwrap()
                .make_data()
                .unwrap()
        });
        for (step, expected) in [[2., 0.], [-2., 0.], [2., 8.]].into_iter().enumerate() {
            let input = [if step == 1 { -2. } else { 2. }, 2.];
            data.set_state(State::Position, &[0., 0.]).unwrap();
            data.set_state(State::Velocity, &[0., 0.]).unwrap();
            data.set_state(State::Control, &input).unwrap();
            data.step().unwrap();
            #[cfg(feature = "native-bindings")]
            if let Some(reference) = &mut reference {
                reference.set_state(State::Position, &[0., 0.]).unwrap();
                reference.set_state(State::Velocity, &[0., 0.]).unwrap();
                reference.set_state(State::Control, &input).unwrap();
                reference.step().unwrap();
                assert_eq!(reference.actuator_force(), expected);
            }
            assert_eq!(data.actuator_force(), expected);
        }
    }

    #[test]
    fn pid_plugin_clamps_integral_and_limits_slew_across_mjb() {
        let xml = r#"<mujoco>
        <option timestep=".01" gravity="0 0 0"/>
        <extension><plugin plugin="mujoco.pid">
          <instance name="servo"><config key="kp" value="2"/><config key="ki" value="4"/>
            <config key="kd" value=".5"/><config key="imax" value=".02"/>
            <config key="slewmax" value="1"/></instance>
        </plugin></extension>
        <worldbody><body><joint name="x" type="slide"/><geom size=".1" mass="1"/></body></worldbody>
        <actuator><plugin joint="x" instance="servo" plugin="mujoco.pid" actdim="2" ctrlrange="-1 1"/></actuator>
        </mujoco>"#;
        let assets = Assets::new();
        let source = Model::from_xml(xml, &assets).unwrap();
        let bytes = source.to_hermetic_mjb().unwrap();
        let imported = Model::from_bytes("pid.mjb", &bytes, &assets).unwrap();
        for model in [&source, &imported] {
            let mut data = model.make_data().unwrap();
            data.set_state(State::Control, &[2.]).unwrap();
            data.forward().unwrap();
            assert_eq!(data.actuator_force(), &[2.02]);
            data.step().unwrap();
            assert_eq!(data.state(State::Activation), [0.005, 1.]);
            data.set_state(State::Control, &[-1.]).unwrap();
            data.step().unwrap();
            assert_eq!(data.state(State::Activation), [0.005, 0.99]);
        }
    }

    #[test]
    fn inline_pid_plugin_uses_native_filter_state_and_early_target() {
        let xml = r#"<mujoco><option timestep=".01"/>
            <extension><plugin plugin="mujoco.pid"/></extension>
            <worldbody><body><joint name="j"/><geom size=".1"/></body></worldbody>
            <actuator><plugin joint="j" plugin="mujoco.pid" dyntype="filter"
                dynprm=".1" actdim="2" actearly="true">
                <config key="kp" value="2"/><config key="ki" value="3"/>
                <config key="kd" value=".4"/>
            </plugin></actuator></mujoco>"#;
        let model = Model::from_xml(xml, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.set_state(State::Control, &[1.]).unwrap();
        data.step().unwrap();
        assert!((data.actuator_force()[0] - 4.203).abs() < 1e-12);
        assert_eq!(data.state(State::Activation), [0., 0.1]);
    }

    #[test]
    fn pid_plugin_shares_target_and_activation_state_for_muscle_and_user_modes() {
        for kind in ["muscle", "user"] {
            for (dimension, integral, expected_force) in [
                (0, "", 0.),
                (1, r#"<config key="ki" value="1"/>"#, 3.003002),
            ] {
                let xml = format!(
                    r#"<mujoco>
                    <extension><plugin plugin="mujoco.pid"/></extension>
                    <worldbody><body><joint name="j"/><geom size=".1"/></body></worldbody>
                    <actuator><plugin joint="j" plugin="mujoco.pid" dyntype="{kind}"
                        actdim="{dimension}" actearly="true">
                        <config key="kp" value="2"/><config key="kd" value="3"/>{integral}
                    </plugin></actuator></mujoco>"#
                );
                let assets = Assets::new();
                let source = Model::from_xml(&xml, &assets).unwrap();
                let imported =
                    Model::from_bytes("pid.mjb", &source.to_hermetic_mjb().unwrap(), &assets)
                        .unwrap();
                let state = &[0.5][..dimension];
                for model in [&source, &imported] {
                    let mut data = model.make_data().unwrap();
                    data.set_state(State::Control, &[0.9]).unwrap();
                    data.set_state(State::Activation, state).unwrap();
                    data.step().unwrap();
                    assert!((data.actuator_force()[0] - expected_force).abs() < 1e-10);
                    if dimension == 1 {
                        assert!((data.state(State::Activation)[0] - 0.501).abs() < 1e-12);
                    }
                }
                #[cfg(feature = "native-bindings")]
                if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
                    use crate::backends::native;
                    let native_xml = native::Model::from_xml(&xml, &assets).unwrap();
                    let native_mjb = native::Model::from_bytes(
                        "pid.mjb",
                        &source.to_hermetic_mjb().unwrap(),
                        &assets,
                    )
                    .unwrap();
                    let native_bytes = native_xml.to_hermetic_mjb().unwrap();
                    let rust_mjb = Model::from_bytes("native.mjb", &native_bytes, &assets).unwrap();
                    let mut data = rust_mjb.make_data().unwrap();
                    data.set_state(State::Control, &[0.9]).unwrap();
                    data.set_state(State::Activation, state).unwrap();
                    data.step().unwrap();
                    assert!((data.actuator_force()[0] - expected_force).abs() < 1e-10);
                    for model in [&native_xml, &native_mjb] {
                        let mut data = model.make_data().unwrap();
                        data.set_state(State::Control, &[0.9]).unwrap();
                        data.set_state(State::Activation, state).unwrap();
                        data.step().unwrap();
                        assert!((data.actuator_force()[0] - expected_force).abs() < 1e-10);
                    }
                }
            }
        }
    }
}
