use nalgebra::{Quaternion, UnitQuaternion};

use super::{Data, JointKind, Model, RungeKutta, Vec3, dot, read_quaternion};
use crate::mjcf::{Tendon, TendonPath};

pub(super) struct SpatialTendon {
    pub index: usize,
    pub length: f64,
    pub moment: Vec<f64>,
}

impl Data {
    pub(super) fn initialize_plasticity(&mut self, model: &Model) {
        for joint in &model.joints {
            if let Some(start) = joint.plastic_address {
                let width = joint.kind.widths().0;
                self.plastic[start..start + width]
                    .copy_from_slice(&model.qpos_spring[joint.qpos..joint.qpos + width]);
            }
        }
        for (index, tendon) in model.tendons.iter().enumerate() {
            if let Some(start) = tendon.plastic_address {
                self.plastic[start..start + 2].copy_from_slice(&self.tendons[index].spring_range);
            }
        }
    }

    pub(super) fn tendon_spring_range(&self, index: usize, tendon: &Tendon) -> [f64; 2] {
        tendon
            .plastic_address
            .map_or(self.tendons[index].spring_range, |start| {
                [self.plastic[start], self.plastic[start + 1]]
            })
    }

    pub(super) fn advance_plasticity(&mut self, model: &Model, rk: Option<&RungeKutta>) {
        self.advance_rod_frames(model);
        if !model.springs_enabled || self.plastic.is_empty() {
            return;
        }
        for joint in &model.joints {
            let Some(start) = joint.plastic_address else {
                continue;
            };
            let position = joint.qpos;
            let yield_distance = joint.spring_yield;
            match joint.kind {
                JointKind::Slide | JointKind::Hinge => {
                    let coordinate = self.qpos[position];
                    self.plastic[start] = self.plastic[start]
                        .clamp(coordinate - yield_distance, coordinate + yield_distance);
                }
                JointKind::Ball => {
                    let spring = &mut self.plastic[start..start + 4];
                    let error =
                        spring_rotation_displacement(&self.qpos[position..position + 4], spring);
                    let angle = error.norm();
                    if angle > yield_distance {
                        let updated = read_quaternion(spring)
                            * UnitQuaternion::from_scaled_axis(
                                error * ((angle - yield_distance) / angle),
                            );
                        let q = updated.quaternion();
                        spring.copy_from_slice(&[q.w, q.i, q.j, q.k]);
                    }
                }
                JointKind::Free => unreachable!("free joints have no plastic spring"),
            }
        }
        let velocity = rk.map_or(self.qvel.as_slice(), |scratch| &scratch.position_rate);
        let mut rk_spatial = rk.into_iter().flat_map(|scratch| &scratch.plastic_tendons);
        for (index, tendon) in model.tendons.iter().enumerate() {
            let Some(start) = tendon.plastic_address else {
                continue;
            };
            let length = match &tendon.path {
                TendonPath::Fixed(terms) => terms
                    .iter()
                    .map(|&(joint, coefficient)| coefficient * self.qpos[model.joints[joint].qpos])
                    .sum(),
                TendonPath::Spatial(_) => {
                    let (length, moment) = if let Some(saved) = rk_spatial.next() {
                        debug_assert_eq!(saved.index, index);
                        (saved.length, saved.moment.as_slice())
                    } else {
                        (
                            self.tendons[index].length,
                            self.tendons[index].moment.as_slice(),
                        )
                    };
                    length + model.timestep * dot(moment, velocity)
                }
            };
            let [lower, upper] = self.tendon_spring_range(index, tendon);
            let displacement = tendon_spring_displacement(length, [lower, upper]);
            let delta =
                displacement - displacement.clamp(-tendon.spring_yield, tendon.spring_yield);
            if delta <= 0. || lower != 0. || upper <= 0. {
                self.plastic[start] += delta;
            }
            self.plastic[start + 1] += delta;
        }
        self.advance_flex_plasticity(model, rk.map(|scratch| scratch.position_rate.as_slice()));
    }
}

pub(super) fn spring_rotation_displacement(position: &[f64], reference: &[f64]) -> Vec3 {
    let reference = Quaternion::new(reference[0], reference[1], reference[2], reference[3]);
    let difference = reference.conjugate() * read_quaternion(position).into_inner();
    let axis = difference.vector();
    let sine = axis.norm();
    if sine < 1e-15 {
        return Vec3::zeros();
    }
    let angle = 2. * sine.atan2(difference.w);
    let signed_angle = if angle > std::f64::consts::PI {
        angle - std::f64::consts::TAU
    } else {
        angle
    };
    axis * (signed_angle / sine)
}

pub(super) fn tendon_spring_displacement(length: f64, [lower, upper]: [f64; 2]) -> f64 {
    if length > upper {
        length - upper
    } else if length < lower {
        length - lower
    } else {
        0.
    }
}
