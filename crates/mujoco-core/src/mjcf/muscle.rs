//! Muscle curves from MuJoCo 4.0.1 engine_util_misc.c.

use super::{Element, Integrator, Model, Transmission};
use crate::dynamics::Data;

const MIN_VALUE: f64 = 1e-15;

pub(crate) struct LengthRangeOptions {
    mode: LengthRangeMode,
    use_existing: bool,
    use_limit: bool,
    timestep: f64,
    pub acceleration: f64,
    pub maximum_force: f64,
    pub time_constant: f64,
    pub duration: f64,
    pub interval: f64,
    pub tolerance: f64,
}

enum LengthRangeMode {
    None,
    Muscle,
    All,
}

impl Default for LengthRangeOptions {
    fn default() -> Self {
        Self {
            mode: LengthRangeMode::Muscle,
            use_existing: true,
            use_limit: false,
            timestep: 0.01,
            acceleration: 20.,
            maximum_force: 0.,
            time_constant: 1.,
            duration: 10.,
            interval: 2.,
            tolerance: 0.05,
        }
    }
}

pub(super) const LENGTH_RANGE_ATTRIBUTES: &str =
    "mode useexisting uselimit timestep accel maxforce timeconst inttotal interval tolrange";

impl LengthRangeOptions {
    pub(super) fn read(node: &Element) -> Result<Self, String> {
        node.leaf(LENGTH_RANGE_ATTRIBUTES)?;
        let options = Self::default();
        Ok(Self {
            mode: match node.attr("mode").unwrap_or("muscle") {
                "none" => LengthRangeMode::None,
                "muscle" | "muscleuser" => LengthRangeMode::Muscle,
                "all" => LengthRangeMode::All,
                mode => return Err(format!("Unsupported actuator length range mode {mode:?}")),
            },
            use_existing: node.boolean("useexisting", options.use_existing)?,
            use_limit: node.boolean("uselimit", options.use_limit)?,
            timestep: node.number("timestep", options.timestep)?,
            acceleration: node.number("accel", options.acceleration)?,
            maximum_force: node.number("maxforce", options.maximum_force)?,
            time_constant: node.number("timeconst", options.time_constant)?,
            duration: node.number("inttotal", options.duration)?,
            interval: node.number("interval", options.interval)?,
            tolerance: node.number("tolrange", options.tolerance)?,
        })
    }

    pub(super) fn compile(&self, model: &mut Model) -> Result<(), String> {
        let mut needs_simulation = Vec::new();
        for id in 0..model.actuators.len() {
            let actuator = &model.actuators[id];
            let applies = match self.mode {
                LengthRangeMode::None => false,
                LengthRangeMode::Muscle => actuator.uses_muscle_curves(),
                LengthRangeMode::All => true,
            };
            let [low, high] = actuator.length_ranges[0];
            if !applies || self.use_existing && low < high {
                continue;
            }
            let limit = actuator.transmission.limit(model);
            if let Some(limit) = limit.filter(|_| self.use_limit) {
                model.actuators[id].length_ranges[0] = limit;
            } else {
                needs_simulation.push(id);
            }
        }
        if !needs_simulation.is_empty() {
            // The compiler drives each transmission with an external force and
            // keeps joint and tendon limits and equality constraints active.
            let mut probe = model.clone();
            if self.timestep > 0. {
                probe.timestep = self.timestep;
            }
            probe.gravity_enabled = false;
            probe.contacts.enabled = false;
            probe.sensors_enabled = false;
            for actuator in &probe.actuators {
                let armature = actuator.armature * actuator.gear[0].powi(2);
                match actuator.transmission.target() {
                    Some(Transmission::Joint(id)) => {
                        for dof in &mut probe.dofs[probe.joints[id].dofs()] {
                            dof.armature += armature;
                        }
                    }
                    Some(Transmission::Tendon(id)) => probe.tendons[id].armature += armature,
                    None => {}
                }
            }
            probe.actuators.clear();
            probe.controllers.clear();
            probe.na = 0;
            probe.nu = 0;
            probe.integrator = Integrator::Euler;
            for joint in &mut probe.joints {
                joint.stiffness = [0.; 3];
            }
            for dof in &mut probe.dofs {
                dof.damping = [0.; 3];
                dof.friction_loss = 0.;
            }
            for tendon in &mut probe.tendons {
                tendon.damping = [0.; 3];
                tendon.stiffness = [0.; 3];
                tendon.friction_loss = 0.;
            }
            for id in needs_simulation {
                let actuator = &mut model.actuators[id];
                actuator.length_ranges[0] = Data::actuator_length_range(&probe, actuator, self)?;
            }
        }
        if model
            .actuators
            .iter()
            .any(|actuator| actuator.uses_muscle_curves())
        {
            let reference = Data::reference_inertia(model)?;
            for actuator in &mut model.actuators {
                if actuator.uses_muscle_curves() {
                    actuator.reference_acceleration =
                        Some(reference.actuator_acceleration[actuator.output_start]);
                }
            }
        }
        Ok(())
    }
}

pub(super) fn activation_rate(control: f64, activation: f64, parameters: &[f64; 10]) -> f64 {
    let response = 0.5 + 1.5 * activation.clamp(0., 1.);
    let activate = parameters[0] * response;
    let deactivate = parameters[1] / response;
    let width = parameters[2];
    let excitation = control.clamp(0., 1.) - activation;
    let tau = if width < MIN_VALUE {
        if excitation > 0. {
            activate
        } else {
            deactivate
        }
    } else {
        let x = (excitation / width + 0.5).clamp(0., 1.);
        let blend = x * x * x * (3. * x * (2. * x - 5.) + 10.);
        deactivate + (activate - deactivate) * blend
    };
    excitation / tau.max(MIN_VALUE)
}

fn normalized_length(length: f64, [low, high]: [f64; 2], parameters: &[f64; 10]) -> (f64, f64) {
    let optimum = (high - low) / (parameters[1] - parameters[0]).max(MIN_VALUE);
    (
        parameters[0] + (length - low) / optimum.max(MIN_VALUE),
        optimum,
    )
}

fn force_scale(acceleration: f64, parameters: &[f64; 10]) -> f64 {
    if parameters[2] < 0. {
        parameters[3] / acceleration.max(MIN_VALUE)
    } else {
        parameters[2]
    }
}

fn length_gain(length: f64, low: f64, high: f64) -> f64 {
    if length < low || length > high {
        return 0.;
    }
    let left = 0.5 * (low + 1.);
    let right = 0.5 * (1. + high);
    if length <= left {
        0.5 * ((length - low) / (left - low).max(MIN_VALUE)).powi(2)
    } else if length <= 1. {
        1. - 0.5 * ((1. - length) / (1. - left).max(MIN_VALUE)).powi(2)
    } else if length <= right {
        1. - 0.5 * ((length - 1.) / (right - 1.).max(MIN_VALUE)).powi(2)
    } else {
        0.5 * ((high - length) / (high - right).max(MIN_VALUE)).powi(2)
    }
}

pub(crate) fn gain(
    length: f64,
    velocity: f64,
    limits: [f64; 2],
    acceleration: f64,
    parameters: &[f64; 10],
) -> (f64, f64) {
    let (length, optimum) = normalized_length(length, limits, parameters);
    let velocity_scale = (optimum * parameters[6]).max(MIN_VALUE);
    let velocity = velocity / velocity_scale;
    let maximum = parameters[8];
    let transition = maximum - 1.;
    let (velocity_gain, slope) = if velocity <= -1. {
        (0., 0.)
    } else if velocity <= 0. {
        ((velocity + 1.).powi(2), 2. * velocity + 2.)
    } else if velocity <= transition {
        let distance = transition - velocity;
        let scale = transition.max(MIN_VALUE);
        (maximum - distance.powi(2) / scale, 2. * distance / scale)
    } else {
        (maximum, 0.)
    };
    let factor =
        -force_scale(acceleration, parameters) * length_gain(length, parameters[4], parameters[5]);
    (factor * velocity_gain, factor * slope / velocity_scale)
}

pub(crate) fn bias(
    length: f64,
    limits: [f64; 2],
    acceleration: f64,
    parameters: &[f64; 10],
) -> f64 {
    let (length, _) = normalized_length(length, limits, parameters);
    let transition = 0.5 * (1. + parameters[5]);
    let width = (transition - 1.).max(MIN_VALUE);
    let passive = if length <= 1. {
        0.
    } else if length <= transition {
        0.5 * ((length - 1.) / width).powi(2)
    } else {
        0.5 + (length - transition) / width
    };
    -force_scale(acceleration, parameters) * parameters[7] * passive
}
