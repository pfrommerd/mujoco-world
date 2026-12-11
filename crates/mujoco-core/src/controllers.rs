//! Rust implementations of the controllers in plugins/controllers.cc.
use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{DMatrix, DVector, Quaternion, UnitQuaternion};

use crate::{dynamics::Data, mjcf::Model};

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
pub(crate) struct PluginDefinition {
    pub kind: String,
    pub config: BTreeMap<String, String>,
}

#[derive(Clone, Debug)]
enum Kind {
    Osc {
        site: usize,
        limits: Vec<f64>,
        kp: f64,
        damping: f64,
        null_kp: f64,
        coupled: bool,
    },
    Gripper {
        ranges: Vec<f64>,
        kp: f64,
        kv: f64,
        force: f64,
    },
    Kinematic {
        kp: f64,
        kv: f64,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct Controller {
    pub plugin_id: usize,
    pub joints: Vec<usize>,
    outputs: Vec<usize>,
    controls: Vec<usize>,
    kind: Kind,
}

impl Controller {
    pub fn compile(
        model: &Model,
        definitions: indexmap::IndexMap<String, PluginDefinition>,
    ) -> Result<Vec<Self>, String> {
        for actuator in &model.actuators {
            if let Some(name) = &actuator.instance
                && !definitions.contains_key(name)
            {
                return Err(format!("Unknown plugin instance {name:?}"));
            }
        }
        for (name, plugin) in &definitions {
            if plugin.kind == "mujoco.pid"
                && !model
                    .actuators
                    .iter()
                    .any(|a| a.instance.as_ref() == Some(name))
            {
                return Err(format!("No actuator for PID instance {name:?}"));
            }
        }
        definitions
            .into_iter()
            .filter(|(_, definition)| {
                crate::builtin_plugins::field_slot(&definition.kind).is_none()
                    && !matches!(
                        definition.kind.as_str(),
                        "mujoco.pid" | "mujoco.sensor.touch_grid"
                    )
            })
            .map(|(name, definition)| {
                Self::new(model, &name, definition)
                    .map_err(|error| format!("Plugin {name:?}: {error}"))
            })
            .collect()
    }

    fn new(model: &Model, name: &str, mut definition: PluginDefinition) -> Result<Self, String> {
        let mut take = |key| definition.config.remove(key).unwrap_or_default();
        let mut used = BTreeSet::new();
        let mut actuator = |actuator_name: &str, gear: f64| {
            let id = model
                .actuator_id(actuator_name)
                .ok_or_else(|| format!("Unknown actuator {actuator_name:?}"))?;
            let value = &model.actuators[id];
            if value.instance.as_deref() != Some(name) || value.gear[0] != gear || !used.insert(id)
            {
                return Err(format!(
                    "Actuator {actuator_name:?} must be unique and have gear {gear} in this instance"
                ));
            }
            Ok(id)
        };
        let joints = take("joints")
            .split_ascii_whitespace()
            .map(|joint| {
                model
                    .joint_id(joint)
                    .ok_or_else(|| format!("Unknown joint {joint:?}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let outputs = take("outputs")
            .split_ascii_whitespace()
            .map(|key| actuator(key, 1.))
            .collect::<Result<Vec<_>, _>>()?;
        if joints.is_empty()
            || joints.len() != outputs.len()
            || joints.iter().collect::<BTreeSet<_>>().len() != joints.len()
            || joints.iter().zip(&outputs).any(|(&joint, &output)| {
                model.actuators[output].transmission.target()
                    != Some(crate::mjcf::Transmission::Joint(joint))
            })
        {
            return Err("Outputs must correspond to distinct scalar joints".into());
        }
        let controls = if definition.kind == "mujoco_world.kinematic_position" {
            outputs.clone()
        } else {
            take("controls")
                .split_ascii_whitespace()
                .map(|key| actuator(key, 0.))
                .collect::<Result<Vec<_>, _>>()?
        };
        let mut gain = |key, default| -> Result<f64, String> {
            let value = take(key);
            if value.is_empty() {
                return Ok(default);
            }
            let value = number(&value)?;
            if value < 0. {
                return Err(format!("{key} must be nonnegative"));
            }
            Ok(value)
        };
        let n = joints.len();
        let kind = match definition.kind.as_str() {
            "mujoco_world.osc" if controls.len() == 7 => {
                let kp = gain("kp", 150.)?;
                let damping = gain("damping", 2.)?;
                let null_kp = gain("null_kp", 10.)?;
                let site_name = take("site");
                let site = model
                    .site_id(&site_name)
                    .ok_or_else(|| format!("Unknown OSC site {site_name:?}"))?;
                let ancestors = &model.bodies[model.sites[site].body].ancestors;
                if joints
                    .iter()
                    .any(|&joint| !ancestors.contains(&model.joints[joint].dof))
                {
                    return Err("OSC joints must be ancestors of its site".into());
                }
                let limits = numbers(&take("limits"), n)?;
                if limits.iter().any(|limit| *limit <= 0.) {
                    return Err("OSC force limits must be positive".into());
                }
                let coupled = match take("coupled").as_str() {
                    "" | "false" => false,
                    "true" => true,
                    _ => return Err("OSC coupled must be true or false".into()),
                };
                Kind::Osc {
                    site,
                    kp,
                    damping,
                    null_kp,
                    limits,
                    coupled,
                }
            }
            "mujoco_world.parallel_gripper" if controls.len() == 1 => {
                let kp = gain("kp", 1000.)?;
                let kv = gain("kv", 0.)?;
                let force = gain("force", 20.)?;
                Kind::Gripper {
                    kp,
                    kv,
                    force,
                    ranges: numbers(&take("ranges"), 2 * n)?,
                }
            }
            "mujoco_world.kinematic_position" => Kind::Kinematic {
                kp: gain("kp", 100.)?,
                kv: gain("kv", 20.)?,
            },
            _ => return Err("Incorrect number of controls".into()),
        };
        if let Some((key, _)) = definition.config.first_key_value() {
            return Err(format!("Unsupported controller config {key:?}"));
        }
        if model
            .actuators
            .iter()
            .enumerate()
            .any(|(id, a)| a.instance.as_deref() == Some(name) && !used.contains(&id))
        {
            return Err("Instance actuators must appear in outputs or controls".into());
        }
        Ok(Self {
            plugin_id: model
                .plugins
                .get_index_of(name)
                .ok_or("Unknown plugin instance")?,
            joints,
            outputs,
            controls,
            kind,
        })
    }

    pub fn reference(&self, model: &Model, qpos: &[f64]) -> Vec<f64> {
        if matches!(self.kind, Kind::Osc { .. }) {
            self.joints
                .iter()
                .map(|&joint| qpos[model.joints[joint].qpos])
                .collect()
        } else {
            Vec::new()
        }
    }

    pub fn compute(&self, model: &Model, data: &mut Data) {
        let qpos = |joint: usize| model.joints[joint].qpos;
        let dof = |joint: usize| model.joints[joint].dof;
        let input = |control: usize| {
            let actuator: &crate::mjcf::Actuator = &model.actuators[control];
            let value = data.ctrl[actuator.control_start];
            actuator.control_limits[0].map_or(value, |[lo, hi]| value.clamp(lo, hi))
        };
        match &self.kind {
            Kind::Gripper {
                ranges,
                kp,
                kv,
                force,
            } => {
                let fraction = (input(self.controls[0]).clamp(-1., 1.) + 1.) / 2.;
                for (i, (&joint, &out)) in self.joints.iter().zip(&self.outputs).enumerate() {
                    let target = ranges[2 * i] + fraction * (ranges[2 * i + 1] - ranges[2 * i]);
                    data.actuator_force[model.actuators[out].output_start] =
                        (kp * (target - data.qpos[qpos(joint)]) - kv * data.qvel[dof(joint)])
                            .clamp(-force, *force);
                }
            }
            Kind::Kinematic { kp, kv } => {
                for (&joint, &out) in self.joints.iter().zip(&self.outputs) {
                    let commanded = self
                        .joints
                        .iter()
                        .zip(&self.controls)
                        .map(|(&other, &ctrl)| {
                            let accel = kp * (input(ctrl) - data.qpos[qpos(other)])
                                - kv * data.qvel[dof(other)];
                            data.mass[(dof(joint), dof(other))] * accel
                        })
                        .sum::<f64>();
                    data.actuator_force[model.actuators[out].output_start] =
                        commanded + data.bias[dof(joint)] - data.passive[dof(joint)];
                }
            }
            Kind::Osc {
                site,
                limits,
                kp,
                damping,
                null_kp,
                coupled,
            } => {
                let site = &model.sites[*site];
                let pose = data.body_poses[site.body] * site.pose;
                let point = pose.translation.vector;
                let target_quat = Quaternion::new(
                    input(self.controls[3]),
                    input(self.controls[4]),
                    input(self.controls[5]),
                    input(self.controls[6]),
                );
                let from = pose.rotation.to_rotation_matrix();
                let to = UnitQuaternion::try_new(target_quat, 1e-15)
                    .unwrap_or(pose.rotation)
                    .to_rotation_matrix();
                let displacement =
                    nalgebra::Vector3::from_fn(|i, _| input(self.controls[i]) - point[i]);
                let rotation = (0..3)
                    .map(|i| from.matrix().column(i).cross(&to.matrix().column(i)))
                    .sum::<nalgebra::Vector3<f64>>()
                    * 0.5;
                let mut error = nalgebra::SVector::<f64, 6>::from_iterator(
                    displacement.iter().chain(rotation.iter()).map(|x| kp * x),
                );
                for &ancestor in &model.bodies[site.body].ancestors {
                    let (linear, angular) = data.jacobian_column(ancestor, point);
                    let scale = damping * kp.sqrt() * data.qvel[ancestor];
                    for axis in 0..3 {
                        error[axis] -= scale * linear[axis];
                        error[axis + 3] -= scale * angular[axis];
                    }
                }
                let n = self.joints.len();
                let j = DMatrix::from_fn(6, n, |row, col| {
                    let (linear, angular) = data.jacobian_column(dof(self.joints[col]), point);
                    if row < 3 {
                        linear[row]
                    } else {
                        angular[row - 3]
                    }
                });
                let mass = DMatrix::from_fn(n, n, |a, b| {
                    data.mass[(dof(self.joints[a]), dof(self.joints[b]))]
                });
                let Some(factor) = mass.clone().cholesky() else {
                    return;
                };
                let inverse_j = factor.solve(&j.transpose());
                let operational = DMatrix::from_fn(6, 6, |row, col| {
                    vector_dot(n, |joint| (j[(row, joint)], inverse_j[(joint, col)]))
                });
                let inverse = symmetric_pseudoinverse(operational.clone());
                let mut wrench =
                    DVector::from_vec(matrix_vector_product(&inverse, error.as_slice()));
                if !coupled {
                    for offset in [0, 3] {
                        let block = DMatrix::from_fn(3, 3, |row, col| {
                            operational[(offset + row, offset + col)]
                        });
                        let inverse = symmetric_pseudoinverse(block);
                        let force =
                            matrix_vector_product(&inverse, &error.as_slice()[offset..offset + 3]);
                        for (axis, value) in force.into_iter().enumerate() {
                            wrench[offset + axis] = value;
                        }
                    }
                }
                let reference = &data.plugin_state[self.plugin_id];
                let work = DVector::from_iterator(
                    n,
                    self.joints.iter().enumerate().map(|(i, &joint)| {
                        null_kp * (reference[i] - data.qpos[qpos(joint)])
                            - 2. * null_kp.sqrt() * data.qvel[dof(joint)]
                    }),
                );
                let posture = DVector::from_vec(matrix_vector_product(&mass, work.as_slice()));
                let inverse_j_transpose = inverse_j.transpose();
                let projected = matrix_vector_product(&inverse_j_transpose, posture.as_slice());
                let correction = matrix_vector_product(&inverse, &projected);
                for (i, (&joint, &out)) in self.joints.iter().zip(&self.outputs).enumerate() {
                    let mut force = data.bias[dof(joint)] + posture[i];
                    for row in 0..6 {
                        force += j[(row, i)] * (wrench[row] - correction[row]);
                    }
                    data.actuator_force[model.actuators[out].output_start] =
                        force.clamp(-limits[i], limits[i]);
                }
            }
        }
    }
}

fn number(value: &str) -> Result<f64, String> {
    let value: f64 = value
        .parse()
        .map_err(|_| format!("Invalid controller number {value:?}"))?;
    value
        .is_finite()
        .then_some(value)
        .ok_or_else(|| "Nonfinite controller number".into())
}

fn numbers(value: &str, count: usize) -> Result<Vec<f64>, String> {
    let result = value
        .split_ascii_whitespace()
        .map(number)
        .collect::<Result<Vec<_>, _>>()?;
    if result.len() != count {
        return Err(format!("Expected {count} values, got {}", result.len()));
    }
    Ok(result)
}

fn symmetric_pseudoinverse(matrix: DMatrix<f64>) -> DMatrix<f64> {
    let n = matrix.nrows();
    debug_assert_eq!(n, matrix.ncols());
    debug_assert!(n <= 6);
    let mut a = [0.; 36];
    let mut vectors = [0.; 36];
    for row in 0..n {
        for col in 0..n {
            a[row * n + col] = matrix[(row, col)];
        }
        vectors[row * n + row] = 1.;
    }
    for _ in 0..32 {
        for p in 0..n {
            for q in p + 1..n {
                let off = a[p * n + q];
                if off.abs() <= 1e-15 * (a[p * n + p].abs() + a[q * n + q].abs()) {
                    continue;
                }
                let angle = 0.5 * (2. * off).atan2(a[q * n + q] - a[p * n + p]);
                let (cs, sn) = (angle.cos(), angle.sin());
                for k in 0..n {
                    let (x, y) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = cs * x - sn * y;
                    a[k * n + q] = sn * x + cs * y;
                    let (x, y) = (vectors[k * n + p], vectors[k * n + q]);
                    vectors[k * n + p] = cs * x - sn * y;
                    vectors[k * n + q] = sn * x + cs * y;
                }
                for k in 0..n {
                    let (x, y) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = cs * x - sn * y;
                    a[q * n + k] = sn * x + cs * y;
                }
            }
        }
    }
    let peak = (0..n).map(|i| a[i * n + i]).fold(0.0_f64, f64::max);
    let mut result = DMatrix::zeros(n, n);
    for k in 0..n {
        let eigenvalue = a[k * n + k];
        if eigenvalue <= 1e-5 * peak {
            continue;
        }
        for i in 0..n {
            for j in 0..n {
                result[(i, j)] += vectors[i * n + k] * vectors[j * n + k] / eigenvalue;
            }
        }
    }
    result
}

fn vector_dot(length: usize, mut values: impl FnMut(usize) -> (f64, f64)) -> f64 {
    let mut lanes = [0.; 4];
    let mut index = 0;
    while index + 4 <= length {
        for lane in 0..4 {
            let (left, right) = values(index + lane);
            lanes[lane] += left * right;
        }
        index += 4;
    }
    let mut result = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
    while index < length {
        let (left, right) = values(index);
        result += left * right;
        index += 1;
    }
    result
}

fn matrix_vector_product(matrix: &DMatrix<f64>, vector: &[f64]) -> Vec<f64> {
    (0..matrix.nrows())
        .map(|row| {
            let mut lanes = [0.; 4];
            let mut column = 0;
            while column + 4 <= matrix.ncols() {
                for lane in 0..4 {
                    lanes[lane] += matrix[(row, column + lane)] * vector[column + lane];
                }
                column += 4;
            }
            let mut result = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
            while column < matrix.ncols() {
                result += matrix[(row, column)] * vector[column];
                column += 1;
            }
            result
        })
        .collect()
}
