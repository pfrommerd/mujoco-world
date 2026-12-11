//! Rust implementations of the controllers in plugins/controllers.cc.
use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{DMatrix, DVector, Matrix3, Quaternion, UnitQuaternion};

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
    pub name: String,
    pub joints: Vec<usize>,
    outputs: Vec<usize>,
    controls: Vec<usize>,
    kind: Kind,
}

impl Controller {
    pub fn compile(
        model: &Model,
        definitions: BTreeMap<String, PluginDefinition>,
    ) -> Result<Vec<Self>, String> {
        for actuator in &model.actuators {
            if let Some(name) = &actuator.instance
                && !definitions.contains_key(name)
            {
                return Err(format!("Unknown plugin instance {name:?}"));
            }
        }
        definitions
            .into_iter()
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
            name: name.into(),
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

    pub fn compute(&self, model: &Model, data: &mut Data, index: usize) {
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
                let operational = &j * &inverse_j;
                let inverse = symmetric_pseudoinverse(operational.clone());
                let mut wrench = &inverse * error;
                if !coupled {
                    for offset in [0, 3] {
                        let block = Matrix3::from_fn(|a, b| operational[(offset + a, offset + b)]);
                        let eig = block.symmetric_eigen();
                        let cutoff = 1e-5 * eig.eigenvalues.amax();
                        let reciprocal = eig
                            .eigenvalues
                            .map(|x| if x > cutoff { x.recip() } else { 0. });
                        let rhs = error.fixed_rows::<3>(offset);
                        let force = eig.eigenvectors
                            * reciprocal.component_mul(&(eig.eigenvectors.transpose() * rhs));
                        wrench.rows_mut(offset, 3).copy_from(&force);
                    }
                }
                let reference = &data.plugin_state[index];
                let posture = &mass
                    * DVector::from_iterator(
                        n,
                        self.joints.iter().enumerate().map(|(i, &joint)| {
                            null_kp * (reference[i] - data.qpos[qpos(joint)])
                                - 2. * null_kp.sqrt() * data.qvel[dof(joint)]
                        }),
                    );
                let correction = &inverse * (inverse_j.transpose() * &posture);
                let forces = j.transpose() * (wrench - correction) + posture;
                for (i, (&joint, &out)) in self.joints.iter().zip(&self.outputs).enumerate() {
                    data.actuator_force[model.actuators[out].output_start] =
                        (forces[i] + data.bias[dof(joint)]).clamp(-limits[i], limits[i]);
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
    let eig = matrix.symmetric_eigen();
    let cutoff = 1e-5 * eig.eigenvalues.amax();
    let reciprocal = eig
        .eigenvalues
        .map(|x| if x > cutoff { x.recip() } else { 0. });
    &eig.eigenvectors * DMatrix::from_diagonal(&reciprocal) * eig.eigenvectors.transpose()
}
