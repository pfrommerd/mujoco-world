//! Scalar DC motor model from MuJoCo 4.0.1's actuator engine.

use super::{Actuator, Element};

const MIN_VALUE: f64 = 1e-15;

pub(super) struct Parameters {
    pub gain: [f64; 10],
    pub bias: [f64; 10],
    pub dynamics: [f64; 10],
    pub force_range: Option<[f64; 2]>,
}

impl Parameters {
    pub(super) fn read(node: &Element, passive: bool, damping: f64) -> Result<Self, String> {
        let mut resistance = node.number("resistance", 0.)?;
        let [torque, mut emf] = node.partial_array("motorconst", [0.; 2])?;
        let [voltage, stall, speed] = node.partial_array("nominal", [0.; 3])?;
        if torque < 0. || emf < 0. {
            return Err("DC motor constants must be nonnegative".into());
        }
        if voltage > 0. && emf <= 0. && speed > 0. {
            emf = voltage / speed;
            if damping > 0. && resistance > 0. {
                let discriminant = voltage.powi(2) - 4. * resistance * damping * speed.powi(2);
                if discriminant > 0. {
                    emf = (voltage + discriminant.sqrt()) / (2. * speed);
                }
            } else if damping > 0. && stall > 0. {
                let corrected = emf - voltage * damping / stall;
                if corrected > 0. {
                    emf = corrected;
                }
            }
        }
        let constant = if torque > 0. && emf > 0. {
            (torque * emf).sqrt()
        } else {
            torque.max(emf)
        };
        if resistance == 0. && voltage > 0. && stall > 0. && constant > 0. {
            resistance = constant * voltage / stall;
        }
        if resistance <= 0. || constant <= 0. && !passive {
            return Err("DC motor requires positive resistance and an active motor requires a positive motor constant".into());
        }
        let [max_torque, max_current, max_current_rate] =
            node.partial_array("saturation", [0.; 3])?;
        if max_torque == 0. && max_current > 0. && constant <= 0. {
            return Err("DC motor current limit requires a positive motor constant".into());
        }
        let force_limit = if max_torque > 0. {
            max_torque
        } else {
            max_current * constant
        };
        let [inductance, time_constant] = node.partial_array("inductance", [0.; 2])?;
        if inductance < 0. || time_constant < 0. {
            return Err("DC motor inductance and time constant must be nonnegative".into());
        }
        let [kp, ki, kd, slew, integral_limit, voltage_limit] =
            node.partial_array("controller", [0.; 6])?;
        let [
            mut thermal_resistance,
            mut capacitance,
            thermal_time,
            coefficient,
            reference,
            ambient,
        ] = node.partial_array("thermal", [0.; 6])?;
        if thermal_resistance > 0. || capacitance > 0. || thermal_time > 0. {
            if thermal_time > 0. && thermal_resistance > 0. {
                capacitance = thermal_time / thermal_resistance;
            } else if thermal_time > 0. && capacitance > 0. && thermal_resistance == 0. {
                thermal_resistance = thermal_time / capacitance;
            }
            if thermal_resistance <= 0. || capacitance <= 0. {
                return Err("DC motor thermal resistance and capacitance must be positive".into());
            }
        } else {
            thermal_resistance = 0.;
            capacitance = 0.;
        }
        let [stiffness, micro_damping, coulomb, static_force, stribeck] =
            node.partial_array("lugre", [0.; 5])?;
        let [amplitude, periodicity, phase] = node.partial_array("cogging", [0.; 3])?;
        let thermal = thermal_resistance > 0.;
        let bristle = stiffness > 0.;
        Ok(Self {
            gain: [
                resistance,
                constant,
                if thermal { coefficient } else { 0. },
                if thermal { reference } else { 0. },
                kp,
                ki,
                kd,
                voltage_limit.max(0.),
                0.,
                0.,
            ],
            bias: [
                amplitude,
                periodicity,
                phase,
                if bristle { coulomb } else { 0. },
                if bristle { static_force } else { 0. },
                if bristle { stribeck } else { 0. },
                0.,
                0.,
                0.,
                0.,
            ],
            dynamics: [
                if inductance > 0. {
                    inductance / resistance
                } else {
                    time_constant
                },
                max_current_rate.max(0.),
                thermal_resistance,
                capacitance,
                if thermal { ambient } else { 0. },
                stiffness.max(0.),
                if bristle { micro_damping } else { 0. },
                slew,
                integral_limit,
                0.,
            ],
            force_range: (force_limit > 0.).then_some([-force_limit, force_limit]),
        })
    }
}

pub(crate) struct Slots {
    slew: Option<usize>,
    integral: Option<usize>,
    temperature: Option<usize>,
    bristle: Option<usize>,
    current: Option<usize>,
    pub count: usize,
}

impl Slots {
    pub(crate) const MAX_COUNT: usize = 5;

    pub(crate) fn new(parameters: &[f64; 10], gain: &[f64; 10]) -> Self {
        let mut count = 0;
        let mut slot = |enabled: bool| {
            enabled.then(|| {
                let index = count;
                count += 1;
                index
            })
        };
        Self {
            slew: slot(parameters[7] > 0.),
            integral: slot(gain[5] > 0.),
            temperature: slot(parameters[2] > 0.),
            bristle: slot(parameters[5] > 0.),
            current: slot(parameters[0] > 0.),
            count,
        }
    }
}

pub(crate) fn valid_inputs(spec: i32, parameters: &[f64; 10], gain: &[f64; 10]) -> bool {
    let valid_controller = if spec & 7 != 0 {
        gain[1] > 0.
    } else {
        gain[4..7] == [0.; 3] && parameters[7] <= 0.
    };
    (1..=16).contains(&spec)
        && gain[0] > 0.
        && valid_controller
        && (gain[5] <= 0. || spec & 1 != 0)
        && (parameters[2] <= 0. || parameters[3] > 0.)
}

fn stribeck(actuator: &Actuator, velocity: f64) -> f64 {
    let [_, _, _, coulomb, static_force, speed, ..] = actuator.bias;
    let ratio = velocity / speed.max(MIN_VALUE);
    coulomb + (static_force - coulomb) * (-ratio * ratio).exp()
}

fn bristle_decay(actuator: &Actuator, velocity: f64) -> f64 {
    -actuator.activation.as_ref().unwrap().parameters[5] * velocity.abs()
        / stribeck(actuator, velocity).max(MIN_VALUE)
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Force {
    pub electrical: f64,
    pub mechanical: f64,
    pub electrical_slope: f64,
    pub mechanical_slope: f64,
    pub electrical_length_slope: f64,
    pub mechanical_length_slope: f64,
}

pub(crate) fn evaluate(
    actuator: &Actuator,
    length: f64,
    velocity: f64,
    controls: &[f64],
    state: &[f64],
    rate: &mut [f64],
    timestep: f64,
) -> Force {
    let p = &actuator.activation.as_ref().unwrap().parameters;
    let g = &actuator.gain;
    let slots = Slots::new(p, g);
    let mut inputs = [0.; 4];
    let mut entries = controls.iter();
    for (flag, value) in [1, 2, 4, 8].into_iter().zip(&mut inputs) {
        if actuator.control_spec & flag != 0 {
            *value = *entries.next().unwrap();
        }
    }
    // Slew uses the first controller input in the canonical input block.
    let first = if actuator.control_spec & 1 != 0 {
        &mut inputs[0]
    } else if actuator.control_spec & 2 != 0 {
        &mut inputs[1]
    } else {
        &mut inputs[2]
    };
    if let Some(slot) = slots.slew {
        let previous = state[slot];
        let limit = p[7] * timestep;
        *first = first.clamp(previous - limit, previous + limit);
        rate[slot] = (*first - previous) / timestep;
    }
    let [position, speed, feedforward, terminal_voltage] = inputs;
    let mut integral = 0.;
    if let Some(slot) = slots.integral {
        integral = state[slot];
        let mut error = position - length;
        if p[8] > 0. {
            if integral >= p[8] {
                error = error.min(0.);
            } else if integral <= -p[8] {
                error = error.max(0.);
            }
        }
        rate[slot] = error;
    }
    let constant = g[1];
    let mut voltage = terminal_voltage;
    let mut voltage_slope = 0.;
    let mut voltage_length_slope = 0.;
    if actuator.control_spec & 7 != 0 {
        let torque =
            g[4] * (position - length) + g[6] * (speed - velocity) + g[5] * integral + feedforward;
        let command = g[0] / constant * torque + constant * velocity;
        if g[7] > 0. && command.abs() >= g[7] {
            voltage += command.clamp(-g[7], g[7]);
        } else {
            voltage += command;
            voltage_slope = -g[6] * g[0] / constant + constant;
            voltage_length_slope = -g[4] * g[0] / constant;
        }
    }
    let mut resistance = g[0];
    if let Some(slot) = slots.temperature {
        let temperature = state[slot];
        resistance *= 1. + g[2] * (temperature + p[4] - g[3]);
        let current = slots
            .current
            .map_or((voltage - constant * velocity) / resistance, |i| state[i]);
        rate[slot] = (resistance * current * current - temperature / p[2]) / p[3];
    }
    let angle = actuator.bias[1] * length + actuator.bias[2];
    let mut mechanical = actuator.bias[0] * angle.sin();
    if let Some(slot) = slots.bristle {
        rate[slot] = bristle_decay(actuator, velocity) * state[slot] + velocity;
        mechanical -= p[5] * state[slot] + p[6] * rate[slot];
    }
    let mut sensitivity = constant / resistance.max(MIN_VALUE);
    let electrical = if let Some(slot) = slots.current {
        let raw_rate =
            (voltage / resistance - constant / resistance * velocity - state[slot]) / p[0];
        rate[slot] = if p[1] > 0. {
            raw_rate.clamp(-p[1], p[1])
        } else {
            raw_rate
        };
        let scale = 1. - (-timestep / p[0].max(MIN_VALUE)).exp();
        sensitivity *= if p[1] > 0. && raw_rate.abs() >= p[1] {
            0.
        } else {
            scale
        };
        constant * (state[slot] + rate[slot] * p[0].max(MIN_VALUE) * scale)
    } else {
        constant / resistance.max(MIN_VALUE) * (voltage - constant * velocity)
    };
    Force {
        electrical,
        mechanical,
        electrical_slope: sensitivity * (voltage_slope - constant),
        mechanical_slope: -p[6].max(0.),
        electrical_length_slope: sensitivity * voltage_length_slope,
        mechanical_length_slope: actuator.bias[0] * actuator.bias[1] * angle.cos(),
    }
}

pub(crate) fn advance(
    actuator: &Actuator,
    velocity: f64,
    state: &mut [f64],
    rate: &[f64],
    timestep: f64,
) {
    let p = &actuator.activation.as_ref().unwrap().parameters;
    let slots = Slots::new(p, &actuator.gain);
    for (index, value) in state.iter_mut().enumerate() {
        let slot = Some(index);
        if slots.current == slot {
            let tau = p[0].max(MIN_VALUE);
            *value += rate[index] * tau * (1. - (-timestep / tau).exp());
        } else if slots.bristle == slot {
            let decay = bristle_decay(actuator, velocity);
            let transition = (decay * timestep).exp();
            let interval = if decay.abs() > MIN_VALUE {
                (transition - 1.) / decay
            } else {
                timestep
            };
            *value = transition * *value + interval * velocity;
        } else {
            *value += rate[index] * timestep;
            if slots.integral == slot && p[8] > 0. {
                *value = value.clamp(-p[8], p[8]);
            }
        }
    }
}

#[cfg(test)]
#[test]
fn discrete_dc_motor_includes_position_and_cogging_stiffness() {
    use crate::{Assets, Model, State};

    let template = r#"<mujoco>
        <option integrator="discrete" timestep=".04" gravity="0 0 0"/>
        <worldbody><body><joint name="j" type="slide" axis="1 0 0" JOINT_LIMIT/>
            <geom size=".1" mass="1"/></body></worldbody>
        <actuator><dcmotor joint="j" resistance="2" motorconst="1" MOTOR/></actuator>
    </mujoco>"#;
    let assets = Assets::new();
    let cogging = r#"input="voltage" cogging="4 3 2" saturation=".5""#;
    for (motor, limit, control, acceleration) in [
        (
            r#"input="pos" controller="30 0 2""#,
            "",
            0.1,
            -5.886524822695035,
        ),
        (
            r#"input="pos" controller="30 0 2" inductance="0 .1""#,
            "",
            0.1,
            -2.100438421724432,
        ),
        (
            r#"input="pos" controller="30 0 2 0 0 .1""#,
            "",
            0.1,
            -0.1470588235294118,
        ),
        (cogging, "", 2., 1.3388264000446188),
        (cogging, r#"actuatorfrcrange="-.4 .4""#, 2., 0.4),
    ] {
        let xml = template
            .replace("MOTOR", motor)
            .replace("JOINT_LIMIT", limit);
        let source = Model::from_xml(&xml, &assets).unwrap();
        let imported =
            Model::from_bytes("motor.mjb", &source.to_hermetic_mjb().unwrap(), &assets).unwrap();
        macro_rules! check {
            ($model:expr) => {{
                let mut data = $model.make_data().unwrap();
                data.set_state(State::Position, &[0.3]).unwrap();
                data.set_state(State::Velocity, &[0.2]).unwrap();
                data.set_state(State::Control, &[control]).unwrap();
                data.step().unwrap();
                let actual = data.qacc()[0];
                assert!(
                    (actual - acceleration).abs() < 1e-9,
                    "{motor} {limit}: {actual}"
                );
            }};
        }
        check!(source);
        check!(imported);
        #[cfg(feature = "native-bindings")]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            check!(crate::backends::native::Model::from_xml(&xml, &assets).unwrap());
        }
    }
}
