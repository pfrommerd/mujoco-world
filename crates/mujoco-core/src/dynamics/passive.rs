use super::{JointKind, Model, Vec3};
use crate::mjcf::Joint;

pub(super) fn force_coefficient([linear, quadratic, cubic]: [f64; 3], coordinate: f64) -> f64 {
    linear + coordinate * (quadratic + coordinate * cubic)
}

pub(super) fn force_slope([linear, quadratic, cubic]: [f64; 3], coordinate: f64) -> f64 {
    linear + coordinate * (2. * quadratic + 3. * coordinate * cubic)
}

fn spring_potential([linear, quadratic, cubic]: [f64; 3], coordinate: f64) -> f64 {
    coordinate
        * coordinate
        * (0.5 * linear + coordinate * (quadratic / 3. + coordinate * (0.25 * cubic)))
}

impl super::Data {
    pub(crate) fn energy_pos(&mut self, model: &Model) -> f64 {
        self.energy[0] = self.potential_energy(model);
        self.potential_energy_valid = true;
        self.energy[0]
    }

    pub(super) fn potential_energy(&self, model: &Model) -> f64 {
        let gravity = model.effective_gravity();
        let mut energy = 0.;
        if model.gravity_enabled {
            for (body, pose) in model.bodies.iter().zip(&self.body_poses).skip(1) {
                let center = pose.transform_point(&body.inertia.center.into());
                energy -= body.inertia.mass * gravity.dot(&center.coords);
            }
        }
        if !model.springs_enabled {
            return energy;
        }
        for joint in &model.joints {
            if joint.stiffness != [0.; 3] {
                joint_spring_components(model, &self.qpos, &self.plastic, joint, |_, _, x| {
                    energy += spring_potential(joint.stiffness, x);
                });
            }
        }
        for (id, tendon) in model.tendons.iter().enumerate() {
            let range = self.tendon_spring_range(id, tendon);
            let x = super::plasticity::tendon_spring_displacement(self.tendons[id].length, range);
            energy += spring_potential(tendon.stiffness, x);
        }
        for flex in &model.flexes {
            if flex.stiffness == 0. {
                continue;
            }
            for edge in &flex.active_edges {
                let [a, b] = edge
                    .endpoints
                    .map(|vertex| self.flex_positions[flex.info.vertices.start + vertex]);
                let displacement = edge.rest_length - (a - b).norm();
                energy += 0.5 * flex.stiffness * displacement * displacement;
            }
        }
        energy
    }

    pub(crate) fn energy_vel(&mut self) -> f64 {
        self.energy[1] = self.kinetic_energy();
        self.kinetic_energy_valid = true;
        self.energy[1]
    }

    pub(super) fn kinetic_energy(&self) -> f64 {
        let mut energy = 0.;
        for (i, velocity) in self.qvel.iter().enumerate() {
            let momentum: f64 = self
                .qvel
                .iter()
                .enumerate()
                .map(|(j, speed)| self.mass[(i, j)] * speed)
                .sum();
            energy += velocity * momentum;
        }
        0.5 * energy
    }
}

// Scalar joints use signed displacement. Free translations and quaternion
// rotations have separate radial spring laws over their respective triples.
pub(super) fn joint_spring_components(
    model: &Model,
    qpos: &[f64],
    plastic: &[f64],
    joint: &Joint,
    mut visit: impl FnMut(usize, &[f64], f64),
) {
    let q = joint.qpos;
    let v = joint.dof;
    match joint.kind {
        JointKind::Slide | JointKind::Hinge => {
            let reference = joint
                .plastic_address
                .map_or(model.qpos_spring[q], |start| plastic[start]);
            let displacement = qpos[q] - reference;
            visit(v, &[displacement], displacement);
        }
        JointKind::Ball | JointKind::Free => {
            let offset = if joint.kind == JointKind::Free {
                let translation = Vec3::from_column_slice(&qpos[q..q + 3])
                    - Vec3::from_column_slice(&model.qpos_spring[q..q + 3]);
                visit(v, translation.as_slice(), translation.norm());
                3
            } else {
                0
            };
            let (positions, start) = joint
                .plastic_address
                .map_or((model.qpos_spring.as_slice(), q + offset), |start| {
                    (plastic, start)
                });
            let rotation = super::plasticity::spring_rotation_displacement(
                &qpos[q + offset..q + offset + 4],
                &positions[start..start + 4],
            );
            visit(v + offset, rotation.as_slice(), rotation.norm());
        }
    }
}
