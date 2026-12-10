//! Double-precision rigid body dynamics for the supported MuJoCo model subset.
//! Constraint regularization follows MuJoCo 4.0.1 engine_core_constraint.c.
use std::collections::BTreeSet;

use nalgebra::{DMatrix, Matrix3, Quaternion, Unit, UnitQuaternion};

use crate::{
    Drag, JointKind, Shape,
    collision::{Contact, collide},
    mjcf::{
        ContactParameters, Integrator, Model, Pose, Softness, Transmission, Vec3, body_signature,
    },
};

mod sensors;
mod tendon_wrap;
mod tendons;
use tendons::{TendonState, add_moment};

pub(crate) struct ReferenceInertia {
    pub diagonal: Vec<f64>,
    pub inverse_weight: Vec<f64>,
    pub body_weights: Vec<[f64; 2]>,
    pub tendons: Vec<ReferenceTendon>,
    pub actuator_acceleration: Vec<f64>,
    pub actuator_length: Vec<f64>,
}

pub(crate) struct ReferenceTendon {
    pub length: f64,
    pub spring_range: [f64; 2],
    pub weight: f64,
}

#[derive(Clone, Copy, Default)]
struct Motion {
    velocity: Vec3,
    angular: Vec3,
    acceleration: Vec3,
    alpha: Vec3,
}

impl Motion {
    fn translated(self, offset: Vec3) -> Self {
        Self {
            velocity: self.velocity + self.angular.cross(&offset),
            acceleration: self.acceleration
                + self.alpha.cross(&offset)
                + self.angular.cross(&self.angular.cross(&offset)),
            ..self
        }
    }
}

#[derive(Clone, Copy)]
struct Constraint {
    acceleration: f64,
    inverse_regularizer: f64,
    kind: ConstraintKind,
}

#[derive(Clone, Copy)]
enum ConstraintKind {
    ContactOrLimit,
    Equality,
    FrictionLoss(f64),
}

impl Constraint {
    fn derivatives(&self, residual: f64) -> (f64, f64) {
        let force = residual * self.inverse_regularizer;
        if let ConstraintKind::FrictionLoss(limit) = self.kind {
            let gradient = force.clamp(-limit, limit);
            let hessian = if force.abs() < limit {
                self.inverse_regularizer
            } else {
                0.
            };
            (gradient, hessian)
        } else if residual < 0. || matches!(self.kind, ConstraintKind::Equality) {
            (force, self.inverse_regularizer)
        } else {
            (0., 0.)
        }
    }

    fn cost(&self, residual: f64) -> f64 {
        if let ConstraintKind::FrictionLoss(limit) = self.kind {
            let quadratic = residual.abs().min(limit / self.inverse_regularizer);
            0.5 * self.inverse_regularizer * quadratic.powi(2)
                + limit * (residual.abs() - quadratic)
        } else if matches!(self.kind, ConstraintKind::Equality) {
            0.5 * self.inverse_regularizer * residual.powi(2)
        } else {
            0.5 * self.inverse_regularizer * residual.min(0.).powi(2)
        }
    }
}

#[derive(Clone, Copy)]
struct ContactPair {
    a: usize,
    b: usize,
    explicit: Option<usize>,
    contact: Contact,
}

struct RungeKutta {
    position: Vec<f64>,
    velocity: Vec<f64>,
    position_rate: Vec<f64>,
    velocity_rate: Vec<f64>,
    stage_rate: Vec<f64>,
}

pub struct Data {
    pub time: f64,
    pub qpos: Vec<f64>,
    pub qvel: Vec<f64>,
    pub qacc: Vec<f64>,
    pub ctrl: Vec<f64>,
    pub applied_force: Vec<f64>,
    pub actuator_force: Vec<f64>,
    pub sensordata: Vec<f64>,
    pub body_poses: Vec<Pose>,
    pub geom_poses: Vec<Pose>,
    pub site_poses: Vec<Pose>,
    pub(crate) plugin_state: Vec<Vec<f64>>,
    pub(crate) mass: DMatrix<f64>,
    pub(crate) bias: Vec<f64>,
    pub(crate) passive: Vec<f64>,
    motion: Vec<Motion>,
    anchors: Vec<Vec3>,
    axes: Vec<Vec3>,
    linear_dofs: Vec<bool>,
    smooth_force: Vec<f64>,
    joint_actuator_force: Vec<f64>,
    joint_limit_rows: Vec<Option<(usize, f64)>>,
    tendons: Vec<TendonState>,
    inverse_weight0: Vec<f64>,
    body_inverse_weight0: Vec<[f64; 2]>,
    acceleration: Vec<f64>,
    candidate: Vec<f64>,
    gradient: Vec<f64>,
    factor: DMatrix<f64>,
    contacts: Vec<ContactPair>,
    explicit_geoms: BTreeSet<(usize, usize)>,
    rows: Vec<f64>,
    constraints: Vec<Constraint>,
    joint_row: Vec<f64>,
    auxiliary_row: Vec<f64>,
    field: Vec<(Vec3, Vec3)>,
    runge_kutta: Option<RungeKutta>,
    pub drag: Option<Drag>,
}

impl Data {
    pub fn new(model: &Model) -> Self {
        let n = model.nv;
        let qpos = model.qpos0.clone();
        let mut linear_dofs = vec![false; n];
        for joint in &model.joints {
            match joint.kind {
                JointKind::Slide => linear_dofs[joint.dof] = true,
                JointKind::Free => linear_dofs[joint.dof..joint.dof + 3].fill(true),
                _ => {}
            }
        }
        let mut data = Self {
            time: 0.,
            qvel: vec![0.; n],
            qacc: vec![0.; n],
            ctrl: vec![0.; model.actuators.len()],
            applied_force: vec![0.; n],
            actuator_force: vec![0.; model.actuators.len()],
            sensordata: vec![0.; model.sensor_values],
            plugin_state: model
                .controllers
                .iter()
                .map(|controller| controller.reference(model, &qpos))
                .collect(),
            qpos,
            body_poses: vec![Pose::identity(); model.bodies.len()],
            geom_poses: vec![Pose::identity(); model.geoms.len()],
            site_poses: vec![Pose::identity(); model.sites.len()],
            mass: DMatrix::zeros(n, n),
            bias: vec![0.; n],
            passive: vec![0.; n],
            motion: vec![Motion::default(); model.bodies.len()],
            anchors: vec![Vec3::zeros(); n],
            axes: vec![Vec3::zeros(); n],
            linear_dofs,
            smooth_force: vec![0.; n],
            joint_actuator_force: vec![0.; n],
            joint_limit_rows: vec![None; model.joints.len()],
            tendons: TendonState::new(model),
            inverse_weight0: vec![0.; n],
            body_inverse_weight0: vec![[0.; 2]; model.bodies.len()],
            acceleration: vec![0.; n],
            candidate: vec![0.; n],
            gradient: vec![0.; n],
            factor: DMatrix::zeros(n, n),
            contacts: Vec::with_capacity(32),
            explicit_geoms: model
                .contacts
                .explicit
                .iter()
                .map(|pair| {
                    let [first, second] = pair.geoms;
                    (first.min(second), first.max(second))
                })
                .collect(),
            rows: Vec::with_capacity(64 * n),
            constraints: Vec::with_capacity(64),
            joint_row: vec![0.; n],
            auxiliary_row: vec![0.; n],
            field: vec![(Vec3::zeros(), Vec3::zeros()); n],
            runge_kutta: (model.integrator == Integrator::RungeKutta).then(|| RungeKutta {
                position: vec![0.; model.qpos0.len()],
                velocity: vec![0.; n],
                position_rate: vec![0.; n],
                velocity_rate: vec![0.; n],
                stage_rate: vec![0.; n],
            }),
            drag: None,
        };
        data.kinematics(model);
        data.initialize_tendon_lengths(model);
        let has_contacts = model.contacts.enabled
            && (!data.explicit_geoms.is_empty()
                || model
                    .geoms
                    .iter()
                    .any(|geom| geom.contype != 0 || geom.conaffinity != 0));
        if !model.scalar_equalities.is_empty() || has_contacts || !model.tendons.is_empty() {
            data.inertia_and_bias(model);
            data.tendon_passive(model);
            data.factor.copy_from(&data.mass);
            if factor(&mut data.factor).is_ok() {
                for joint in &model.joints {
                    if joint.dofs().len() == 1 {
                        data.inverse_weight0[joint.dof] = data.inverse_diagonal(joint.dof);
                    }
                }
                if has_contacts {
                    data.body_inverse_weight0 = data.reference_body_weights(model);
                }
                data.tendon_weights(model);
            }
        }
        data
    }

    pub fn set_controller_reference(&mut self, model: &Model, index: usize) {
        self.plugin_state[index] = model.controllers[index].reference(model, &self.qpos);
    }

    pub fn normalize_quaternions(&mut self, model: &Model) {
        normalize_positions(model, &mut self.qpos);
    }

    pub fn reset_keyframe(&mut self, model: &Model, id: usize) -> Result<(), String> {
        let key = model.keyframes.get(id).ok_or("Unknown keyframe")?;
        *self = Self::new(model);
        self.time = key.time;
        self.qpos.copy_from_slice(&key.qpos);
        self.qvel.copy_from_slice(&key.qvel);
        self.ctrl.copy_from_slice(&key.ctrl);
        self.kinematics(model);
        Ok(())
    }

    /// Recompute world poses after directly editing state.
    pub fn kinematics(&mut self, model: &Model) {
        for (id, body) in model.bodies.iter().enumerate().skip(1) {
            let parent = self.body_poses[body.parent];
            let mut pose = parent * body.pose;
            let mut motion = self.motion[body.parent]
                .translated(pose.translation.vector - parent.translation.vector);
            for joint_id in body.joints.clone() {
                let joint = &model.joints[joint_id];
                let q = joint.qpos;
                let v = joint.dof;
                if matches!(joint.kind, JointKind::Free) {
                    pose.translation.vector = Vec3::from_column_slice(&self.qpos[q..q + 3]);
                    pose.rotation = read_quaternion(&self.qpos[q + 3..q + 7]);
                    motion.velocity = Vec3::from_column_slice(&self.qvel[v..v + 3]);
                    motion.angular =
                        pose.rotation * Vec3::from_column_slice(&self.qvel[v + 3..v + 6]);
                    for i in 0..3 {
                        let mut axis = Vec3::zeros();
                        axis[i] = 1.;
                        self.axes[v + i] = axis;
                        self.axes[v + i + 3] = pose.rotation * axis;
                        self.anchors[v + i + 3] = pose.translation.vector;
                    }
                    continue;
                }
                let axis = pose.rotation * joint.axis.into_inner();
                let anchor_offset = pose.rotation * joint.pos;
                let anchor = pose.translation.vector + anchor_offset;
                self.axes[v] = axis;
                self.anchors[v] = anchor;
                let coordinate = self.qpos[q] - joint.reference;
                let velocity = axis * self.qvel[v];
                match joint.kind {
                    JointKind::Slide => {
                        let offset = axis * coordinate;
                        motion = motion.translated(offset);
                        motion.velocity += velocity;
                        motion.acceleration += 2. * motion.angular.cross(&velocity);
                        pose.translation.vector += offset;
                    }
                    JointKind::Hinge => {
                        let rotation =
                            UnitQuaternion::from_axis_angle(&Unit::new_unchecked(axis), coordinate);
                        motion = motion.translated(anchor_offset);
                        motion.alpha += motion.angular.cross(&velocity);
                        motion.angular += velocity;
                        let new_offset = rotation * anchor_offset;
                        motion = motion.translated(-new_offset);
                        pose.translation.vector += anchor_offset - new_offset;
                        pose.rotation = rotation * pose.rotation;
                    }
                    JointKind::Ball => {
                        let rotation = pose.rotation * read_quaternion(&self.qpos[q..q + 4]);
                        let velocity = rotation * Vec3::from_column_slice(&self.qvel[v..v + 3]);
                        let new_offset = rotation * joint.pos;
                        motion = motion.translated(anchor_offset);
                        motion.alpha += motion.angular.cross(&velocity);
                        motion.angular += velocity;
                        motion = motion.translated(-new_offset);
                        pose.translation.vector = anchor - new_offset;
                        pose.rotation = rotation;
                        for i in 0..3 {
                            let mut axis = Vec3::zeros();
                            axis[i] = 1.;
                            self.axes[v + i] = rotation * axis;
                            self.anchors[v + i] = anchor;
                        }
                    }
                    JointKind::Free => unreachable!(),
                }
            }
            self.body_poses[id] = pose;
            self.motion[id] = motion;
        }
        for (id, geom) in model.geoms.iter().enumerate() {
            self.geom_poses[id] = self.body_poses[geom.body] * geom.pose;
        }
        for (id, site) in model.sites.iter().enumerate() {
            self.site_poses[id] = self.body_poses[site.body] * site.pose;
        }
        self.tendon_kinematics(model);
    }

    pub(crate) fn jacobian_column(&self, dof: usize, point: Vec3) -> (Vec3, Vec3) {
        let axis = self.axes[dof];
        if self.linear_dofs[dof] {
            (axis, Vec3::zeros())
        } else {
            (axis.cross(&(point - self.anchors[dof])), axis)
        }
    }

    fn inertia_and_bias(&mut self, model: &Model) {
        self.mass.fill(0.);
        self.bias.fill(0.);
        for joint in &model.joints {
            for dof in joint.dofs() {
                self.mass[(dof, dof)] = joint.armature;
                self.passive[dof] = -joint.damping * self.qvel[dof];
            }
            if joint.stiffness == 0. {
                continue;
            }
            let q = joint.qpos;
            let v = joint.dof;
            match joint.kind {
                JointKind::Slide | JointKind::Hinge => {
                    self.passive[v] -= joint.stiffness * (self.qpos[q] - joint.spring_reference);
                }
                JointKind::Ball | JointKind::Free => {
                    let offset = if matches!(joint.kind, JointKind::Free) {
                        3
                    } else {
                        0
                    };
                    for i in 0..offset {
                        self.passive[v + i] -=
                            joint.stiffness * (self.qpos[q + i] - model.qpos0[q + i]);
                    }
                    let position = read_quaternion(&self.qpos[q + offset..q + offset + 4]);
                    let reference = read_quaternion(&model.qpos0[q + offset..q + offset + 4]);
                    let displacement = (reference.inverse() * position).scaled_axis();
                    for i in 0..3 {
                        self.passive[v + offset + i] -= joint.stiffness * displacement[i];
                    }
                }
            }
        }
        // Project each body's inertia and bias wrench through its ordered joint chain.
        for (id, body) in model.bodies.iter().enumerate().skip(1) {
            if body.ancestors.is_empty() || body.inertia.mass == 0. {
                continue;
            }
            let pose = &self.body_poses[id];
            let offset = pose.rotation * body.inertia.center;
            let point = pose.translation.vector + offset;
            let motion = self.motion[id].translated(offset);
            let rotate = pose.rotation.to_rotation_matrix();
            let inertia: Matrix3<f64> =
                rotate.matrix() * body.inertia.tensor * rotate.matrix().transpose();
            let force = body.inertia.mass * (motion.acceleration - model.gravity);
            let torque = inertia * motion.alpha + motion.angular.cross(&(inertia * motion.angular));
            for &joint in &body.ancestors {
                self.field[joint] = self.jacobian_column(joint, point);
            }
            for (i, &left) in body.ancestors.iter().enumerate() {
                let (va, wa) = self.field[left];
                self.bias[left] += va.dot(&force) + wa.dot(&torque);
                let weighted_angular = inertia * wa;
                for &right in &body.ancestors[..=i] {
                    let (vb, wb) = self.field[right];
                    let value = body.inertia.mass * va.dot(&vb) + weighted_angular.dot(&wb);
                    self.mass[(left, right)] += value;
                    if left != right {
                        self.mass[(right, left)] += value;
                    }
                }
            }
        }
    }

    fn inverse_diagonal(&mut self, dof: usize) -> f64 {
        self.candidate.fill(0.);
        self.candidate[dof] = 1.;
        solve_factored(&self.factor, &mut self.candidate);
        self.candidate[dof]
    }

    pub(crate) fn reference_inertia(model: &Model) -> Result<ReferenceInertia, String> {
        let mut data = Self::new(model);
        data.inertia_and_bias(model);
        let diagonal = data.mass.diagonal().as_slice().to_vec();
        data.tendon_passive(model);
        data.factor.copy_from(&data.mass);
        factor(&mut data.factor)?;
        let mut inverse = (0..model.nv)
            .map(|dof| data.inverse_diagonal(dof))
            .collect::<Vec<_>>();
        for joint in &model.joints {
            for group in inverse[joint.dofs()].chunks_mut(3) {
                let mean = group.iter().sum::<f64>() / group.len() as f64;
                group.fill(mean);
            }
        }
        data.tendon_weights(model);
        let actuator_acceleration = model
            .actuators
            .iter()
            .map(|actuator| {
                data.candidate.fill(0.);
                add_moment(
                    model,
                    &data.tendons,
                    actuator.transmission,
                    &mut data.candidate,
                    actuator.gear,
                );
                solve_factored(&data.factor, &mut data.candidate);
                dot(&data.candidate, &data.candidate).sqrt()
            })
            .collect();
        Ok(ReferenceInertia {
            diagonal,
            inverse_weight: inverse,
            body_weights: data.reference_body_weights(model),
            tendons: data
                .tendons
                .iter()
                .map(|tendon| ReferenceTendon {
                    length: tendon.reference_length,
                    spring_range: tendon.spring_range,
                    weight: tendon.inverse_weight,
                })
                .collect(),
            actuator_acceleration,
            actuator_length: model
                .actuators
                .iter()
                .map(|actuator| {
                    actuator.gear * data.transmission_position(model, actuator.transmission)
                })
                .collect(),
        })
    }

    fn reference_body_weights(&mut self, model: &Model) -> Vec<[f64; 2]> {
        // The contact regularizer uses the mean diagonal of each body's
        // inverse spatial inertia at qpos0, evaluated at its center of mass.
        let mut has_child = vec![false; model.bodies.len()];
        let tendon_armature: BTreeSet<_> = model
            .tendons
            .iter()
            .filter(|tendon| tendon.armature != 0.)
            .flat_map(|tendon| tendon.path.columns(model))
            .collect();
        for body in model.bodies.iter().skip(1) {
            has_child[body.parent] = true;
        }
        model
            .bodies
            .iter()
            .enumerate()
            .map(|(i, body)| {
                if body.weld == 0 {
                    return [0.; 2];
                }
                let parent = &model.bodies[body.parent];
                // Independent bodies with aligned sliders use a scalar inverse mass.
                if !has_child[i]
                    && (body.parent == 0 || parent.parent == 0 && parent.joints.is_empty())
                    && body.inertia.center.norm_squared() < 1e-30
                    && body.inertia.rotation.angle() < 1e-15
                    && !body.joints.is_empty()
                    && !body
                        .ancestors
                        .iter()
                        .any(|dof| tendon_armature.contains(dof))
                    && model.joints[body.joints.clone()].iter().all(|joint| {
                        joint.kind == JointKind::Slide
                            && joint.pos.norm_squared() < 1e-30
                            && joint
                                .axis
                                .iter()
                                .filter(|&&coordinate| coordinate.abs() > 1e-15)
                                .count()
                                == 1
                    })
                {
                    return [body.inertia.mass.recip(), 0.];
                }
                let point = self.body_poses[i]
                    .transform_point(&body.inertia.center.into())
                    .coords;
                let mut weight = [0.; 2];
                for axis in 0..3 {
                    for (component, sum) in weight.iter_mut().enumerate() {
                        self.joint_row.fill(0.);
                        for &dof in &body.ancestors {
                            let (linear, angular) = self.jacobian_column(dof, point);
                            self.joint_row[dof] = if component == 0 {
                                linear[axis]
                            } else {
                                angular[axis]
                            };
                        }
                        self.candidate.copy_from_slice(&self.joint_row);
                        solve_factored(&self.factor, &mut self.candidate);
                        *sum += dot(&self.joint_row, &self.candidate) / 3.;
                    }
                }
                weight
            })
            .collect()
    }

    fn smooth_dynamics(&mut self, model: &Model) {
        self.inertia_and_bias(model);
        self.tendon_passive(model);
        self.actuator_force.fill(0.);
        for (id, actuator) in model.actuators.iter().enumerate() {
            if actuator.instance.is_some() {
                continue;
            }
            let control = actuator
                .control_range
                .map_or(self.ctrl[id], |[a, b]| self.ctrl[id].clamp(a, b));
            self.actuator_force[id] = if actuator.motor {
                control
            } else {
                let position = self.transmission_position(model, actuator.transmission);
                let velocity = self.transmission_velocity(model, actuator.transmission);
                actuator.kp * (control - actuator.gear * position)
                    - actuator.kv * actuator.gear * velocity
            };
        }
        for (i, controller) in model.controllers.iter().enumerate() {
            controller.compute(model, self, i);
        }
        for i in 0..self.qvel.len() {
            self.smooth_force[i] = self.passive[i] - self.bias[i] + self.applied_force[i];
        }
        self.candidate.fill(0.);
        for tendon in &mut self.tendons {
            tendon.actuator_force = 0.;
        }
        for (actuator, &force) in model.actuators.iter().zip(&self.actuator_force) {
            if let Transmission::Tendon(id) = actuator.transmission {
                self.tendons[id].actuator_force += force;
            }
        }
        for (id, actuator) in model.actuators.iter().enumerate() {
            if let Transmission::Tendon(tendon) = actuator.transmission
                && let Some([low, high]) = model.tendons[tendon].force_range
            {
                let total = self.tendons[tendon].actuator_force;
                if total != 0. {
                    self.actuator_force[id] *= total.clamp(low, high) / total;
                }
            }
            if let Some([a, b]) = actuator.force_range {
                self.actuator_force[id] = self.actuator_force[id].clamp(a, b);
            }
            add_moment(
                model,
                &self.tendons,
                actuator.transmission,
                &mut self.candidate,
                self.actuator_force[id] * actuator.gear,
            );
        }
        for tendon in &mut self.tendons {
            tendon.actuator_force = 0.;
        }
        for (actuator, &force) in model.actuators.iter().zip(&self.actuator_force) {
            if let Transmission::Tendon(id) = actuator.transmission {
                self.tendons[id].actuator_force += force;
            }
        }
        for joint in &model.joints {
            if let Some([lo, hi]) = joint.force_range {
                self.candidate[joint.dof] = self.candidate[joint.dof].clamp(lo, hi);
            }
        }
        for (force, actuator) in self.smooth_force.iter_mut().zip(&self.candidate) {
            *force += actuator;
        }
        self.joint_actuator_force.copy_from_slice(&self.candidate);
        if let Some(drag) = self.drag {
            let pose = &self.body_poses[drag.body];
            let offset = pose.rotation * drag.local_point;
            let point = pose.translation.vector + offset;
            let velocity = self.motion[drag.body].translated(offset).velocity;
            let force = 50. * (drag.target - point) - 8. * velocity;
            let force = force.cap_magnitude(150.);
            for &joint in &model.bodies[drag.body].ancestors {
                let linear = self.jacobian_column(joint, point).0;
                self.smooth_force[joint] += linear.dot(&force);
            }
        }
    }

    fn contact_rows(&mut self, model: &Model) {
        self.rows.clear();
        self.constraints.clear();
        self.contacts.clear();
        self.joint_limit_rows.fill(None);
        for tendon in &mut self.tendons {
            tendon.limit_row = None;
        }
        for equality in &model.scalar_equalities {
            if !equality.active {
                continue;
            }
            let displacement = |target: Transmission| {
                let initial = match target {
                    Transmission::Joint(id) => model.qpos0[model.joints[id].qpos],
                    Transmission::Tendon(id) => self.tendons[id].reference_length,
                };
                self.transmission_position(model, target) - initial
            };
            let weight = |target| match target {
                Transmission::Joint(id) => self.inverse_weight0[model.joints[id].dof],
                Transmission::Tendon(id) => self.tendons[id].inverse_weight,
            };
            let mut error = displacement(equality.first) - equality.polynomial[0];
            let mut inverse_weight = weight(equality.first);
            let second = equality.second.map(|second| {
                let x = displacement(second);
                let [_, a, b, c, d] = equality.polynomial;
                error -= x * (a + x * (b + x * (c + x * d)));
                inverse_weight += weight(second);
                (second, -(a + x * (2. * b + x * (3. * c + x * 4. * d))))
            });
            self.joint_row.fill(0.);
            add_moment(
                model,
                &self.tendons,
                equality.first,
                &mut self.joint_row,
                1.,
            );
            if let Some((second, scale)) = second {
                add_moment(model, &self.tendons, second, &mut self.joint_row, scale);
            }
            self.add_position_row(
                equality.softness,
                error,
                model.timestep,
                ConstraintKind::Equality,
                Some(inverse_weight),
            );
        }
        if model.contacts.enabled {
            self.collect_contacts(model);
            self.add_contact_rows(model);
        }
        self.add_joint_rows(model);
        self.add_tendon_rows(model);
    }

    fn collect_contacts(&mut self, model: &Model) {
        for (index, pair) in model.contacts.explicit.iter().enumerate() {
            let [a, b] = pair.geoms;
            let margin = pair.parameters.softness.margin + pair.parameters.gap;
            self.collide_geoms(model, a, b, margin, Some(index));
        }
        for (i, a) in model.geoms.iter().enumerate() {
            if a.contype == 0 && a.conaffinity == 0 {
                continue;
            }
            let body_a = &model.bodies[a.body];
            for (j, b) in model.geoms.iter().enumerate().skip(i + 1) {
                let body_b = &model.bodies[b.body];
                if body_a.weld == body_b.weld
                    || (model.contacts.filter_parent
                        && body_a.weld != 0
                        && body_b.weld != 0
                        && (model.bodies[model.bodies[body_a.weld].parent].weld == body_b.weld
                            || model.bodies[model.bodies[body_b.weld].parent].weld == body_a.weld))
                    || (a.contype & b.conaffinity == 0 && b.contype & a.conaffinity == 0)
                    || self.explicit_geoms.contains(&(i, j))
                    || model
                        .contacts
                        .excludes
                        .binary_search_by_key(&body_signature(a.body, b.body), |exclude| {
                            exclude.signature
                        })
                        .is_ok()
                {
                    continue;
                }
                let margin = a.softness.margin + b.softness.margin + a.gap + b.gap;
                self.collide_geoms(model, i, j, margin, None);
            }
        }
    }

    fn collide_geoms(
        &mut self,
        model: &Model,
        a: usize,
        b: usize,
        margin: f64,
        explicit: Option<usize>,
    ) {
        collide(
            &model.geoms[a],
            &model.geoms[b],
            &self.geom_poses[a],
            &self.geom_poses[b],
            &model.heightfields,
            margin,
            |contact| {
                self.contacts.push(ContactPair {
                    a,
                    b,
                    explicit,
                    contact,
                })
            },
        );
    }

    fn add_contact_rows(&mut self, model: &Model) {
        for i in 0..self.contacts.len() {
            let ContactPair {
                a,
                b,
                explicit,
                contact,
            } = self.contacts[i];
            let ga = &model.geoms[a];
            let gb = &model.geoms[b];
            let parameters = explicit.map_or_else(
                || ContactParameters::from_geoms(ga, gb),
                |pair| model.contacts.explicit[pair].parameters,
            );
            let softness = parameters.softness;
            if contact.distance >= softness.margin {
                continue;
            }
            let friction = parameters.friction.map(|value| value.max(1e-5));
            self.field.fill((Vec3::zeros(), Vec3::zeros()));
            for (body, sign) in [(ga.body, -1.), (gb.body, 1.)] {
                for &joint in &model.bodies[body].ancestors {
                    let (linear, angular) = self.jacobian_column(joint, contact.point);
                    self.field[joint].0 += sign * linear;
                    self.field[joint].1 += sign * angular;
                }
            }
            for (output, (column, _)) in self.joint_row.iter_mut().zip(&self.field) {
                *output = column.dot(&contact.normal);
            }
            let weight =
                self.body_inverse_weight0[ga.body][0] + self.body_inverse_weight0[gb.body][0];
            if parameters.dimension == 1 {
                self.add_position_row(
                    softness,
                    contact.distance,
                    model.timestep,
                    ConstraintKind::ContactOrLimit,
                    Some(weight),
                );
            } else {
                let basis = if contact.normal.y.abs() < 0.5 {
                    Vec3::y()
                } else {
                    Vec3::z()
                };
                let hint = match (ga.shape, gb.shape) {
                    (Shape::Plane, Shape::Capsule) => self.geom_poses[b].rotation * Vec3::z(),
                    (Shape::Capsule, Shape::Plane) => self.geom_poses[a].rotation * Vec3::z(),
                    _ => basis,
                };
                let project =
                    |direction: Vec3| direction - contact.normal.dot(&direction) * contact.normal;
                let tangent = project(hint)
                    .try_normalize(1e-15)
                    .unwrap_or_else(|| project(basis).normalize());
                let bitangent = contact.normal.cross(&tangent);
                let mu2 = friction[0].powi(2);
                // MuJoCo assigns one regularizer to every edge of the friction pyramid.
                let pyramid_weight =
                    weight * (1. + mu2) * 2. * mu2 / model.contacts.impedance_ratio.max(1e-15);
                self.auxiliary_row.copy_from_slice(&self.joint_row);
                let directions = [tangent, bitangent, contact.normal, tangent, bitangent];
                for (axis, (direction, coefficient)) in directions
                    .into_iter()
                    .zip(friction)
                    .enumerate()
                    .take(parameters.dimension as usize - 1)
                {
                    for sign in [1., -1.] {
                        for ((output, normal), (linear, angular)) in self
                            .joint_row
                            .iter_mut()
                            .zip(&self.auxiliary_row)
                            .zip(&self.field)
                        {
                            let column = if axis < 2 { linear } else { angular };
                            *output = normal + sign * coefficient * column.dot(&direction);
                        }
                        self.add_position_row(
                            softness,
                            contact.distance,
                            model.timestep,
                            ConstraintKind::ContactOrLimit,
                            Some(pyramid_weight),
                        );
                    }
                }
            }
        }
    }

    fn add_joint_rows(&mut self, model: &Model) {
        for (id, joint) in model.joints.iter().enumerate() {
            if joint.friction_loss > 0. {
                for dof in joint.dofs() {
                    self.joint_row.fill(0.);
                    self.joint_row[dof] = 1.;
                    self.add_constraint(
                        -self.qvel[dof] / model.timestep,
                        0.9,
                        ConstraintKind::FrictionLoss(joint.friction_loss),
                        None,
                    );
                }
            }
            let Some([lo, hi]) = joint.range else {
                continue;
            };
            let q = joint.qpos;
            if matches!(joint.kind, JointKind::Ball) {
                let rotation = read_quaternion(&self.qpos[q..q + 4]);
                let distance = hi - rotation.angle();
                if distance < joint.softness.margin
                    && let Some(axis) = rotation.axis()
                {
                    self.joint_row.fill(0.);
                    for (dof, component) in joint.dofs().zip(axis.iter()) {
                        self.joint_row[dof] = -component;
                    }
                    self.add_joint_limit(id, joint.softness, distance, model.timestep);
                }
            } else {
                for (distance, sign) in [(self.qpos[q] - lo, 1.), (hi - self.qpos[q], -1.)] {
                    if distance >= joint.softness.margin {
                        continue;
                    }
                    self.joint_row.fill(0.);
                    self.joint_row[joint.dof] = sign;
                    self.add_joint_limit(id, joint.softness, distance, model.timestep);
                }
            }
        }
    }

    fn add_row(&mut self, softness: Softness, distance: f64, timestep: f64) {
        self.add_position_row(
            softness,
            distance,
            timestep,
            ConstraintKind::ContactOrLimit,
            None,
        );
    }

    fn add_joint_limit(&mut self, joint: usize, softness: Softness, distance: f64, timestep: f64) {
        let index = self.constraints.len();
        self.add_row(softness, distance, timestep);
        if self.constraints.len() > index {
            self.joint_limit_rows[joint].get_or_insert((index, distance - softness.margin));
        }
    }

    fn add_position_row(
        &mut self,
        softness: Softness,
        distance: f64,
        timestep: f64,
        kind: ConstraintKind,
        inverse_weight: Option<f64>,
    ) {
        if self.joint_row.iter().all(|x| x.abs() < 1e-14) {
            return;
        }
        let velocity = dot(&self.joint_row, &self.qvel);
        let penetration = distance - softness.margin;
        let [low, high, width, mid, power] = softness.impedance;
        let low = low.clamp(0.0001, 0.9999);
        let high = high.clamp(0.0001, 0.9999);
        let fraction = (penetration.abs() / width.max(1e-15)).min(1.);
        let mid = mid.clamp(0.0001, 0.9999);
        let curve = if fraction < mid {
            fraction.powf(power) / mid.powf(power - 1.)
        } else {
            1. - (1. - fraction).powf(power) / (1. - mid).powf(power - 1.)
        };
        let impedance = if width <= 1e-15 {
            (low + high) * 0.5
        } else {
            low + (high - low) * curve
        };
        let [tau, ratio] = softness.reference;
        let (stiffness, damping) = if tau > 0. {
            let tau = tau.max(2. * timestep);
            ((high * tau * ratio).powi(-2), 2. / (high * tau))
        } else {
            (-tau / high.powi(2), -ratio / high)
        };
        let aref = -damping * velocity - stiffness * impedance * penetration;
        self.add_constraint(aref, impedance, kind, inverse_weight);
    }

    fn add_constraint(
        &mut self,
        aref: f64,
        impedance: f64,
        kind: ConstraintKind,
        inverse_weight: Option<f64>,
    ) {
        let inverse_mass = inverse_weight.unwrap_or_else(|| {
            self.candidate.copy_from_slice(&self.joint_row);
            solve_factored(&self.factor, &mut self.candidate);
            dot(&self.joint_row, &self.candidate)
        });
        self.constraints.push(Constraint {
            acceleration: aref,
            inverse_regularizer: impedance / ((1. - impedance) * inverse_mass.max(1e-15)),
            kind,
        });
        self.rows.extend_from_slice(&self.joint_row);
    }

    fn solve_acceleration(&mut self, model: &Model) -> Result<(), String> {
        let n = self.qvel.len();
        if n == 0 {
            return Ok(());
        }
        self.factor.copy_from(&self.mass);
        factor(&mut self.factor)?;
        self.contact_rows(model);
        self.acceleration.copy_from_slice(&self.smooth_force);
        solve_factored(&self.factor, &mut self.acceleration);
        if self.constraints.is_empty() {
            return Ok(());
        }
        for _ in 0..model.iterations {
            self.factor.copy_from(&self.mass);
            for i in 0..n {
                self.gradient[i] = (0..n)
                    .map(|j| self.mass[(i, j)] * self.acceleration[j])
                    .sum::<f64>()
                    - self.smooth_force[i];
            }
            for (row, constraint) in self.rows.chunks_exact(n).zip(&self.constraints) {
                let residual = dot(row, &self.acceleration) - constraint.acceleration;
                let (gradient, hessian) = constraint.derivatives(residual);
                if gradient == 0. && hessian == 0. {
                    continue;
                }
                for i in 0..n {
                    self.gradient[i] += gradient * row[i];
                    for j in 0..=i {
                        self.factor[(i, j)] += hessian * row[i] * row[j];
                    }
                }
            }
            if dot(&self.gradient, &self.gradient).sqrt() <= model.tolerance {
                break;
            }
            factor(&mut self.factor)?;
            self.gradient.iter_mut().for_each(|g| *g = -*g);
            solve_factored(&self.factor, &mut self.gradient);
            let old = self.cost(&self.acceleration);
            let mut scale = 1.;
            loop {
                for i in 0..n {
                    self.candidate[i] = self.acceleration[i] + scale * self.gradient[i];
                }
                if self.cost(&self.candidate) <= old || scale < 1e-7 {
                    break;
                }
                scale *= 0.5;
            }
            std::mem::swap(&mut self.acceleration, &mut self.candidate);
        }
        Ok(())
    }

    fn cost(&self, acceleration: &[f64]) -> f64 {
        let n = acceleration.len();
        let smooth = acceleration
            .iter()
            .enumerate()
            .map(|(i, &a)| {
                let inertia = (0..n)
                    .map(|j| self.mass[(i, j)] * acceleration[j])
                    .sum::<f64>();
                a * (0.5 * inertia - self.smooth_force[i])
            })
            .sum::<f64>();
        smooth
            + self
                .rows
                .chunks_exact(n)
                .zip(&self.constraints)
                .map(|(row, c)| c.cost(dot(row, acceleration) - c.acceleration))
                .sum::<f64>()
    }

    /// Run forward dynamics without advancing time or changing position or velocity.
    pub fn forward(&mut self, model: &Model) -> Result<(), String> {
        self.forward_dynamics(model)?;
        if model.sensors_enabled && !model.sensors.is_empty() {
            self.update_sensors(model);
        }
        Ok(())
    }

    fn forward_dynamics(&mut self, model: &Model) -> Result<(), String> {
        self.kinematics(model);
        self.smooth_dynamics(model);
        self.solve_acceleration(model)?;
        self.qacc.copy_from_slice(&self.acceleration);
        Ok(())
    }

    /// Advance one model timestep with the selected MuJoCo integrator.
    pub fn step(&mut self, model: &Model) -> Result<(), String> {
        self.forward(model)?;
        let dt = model.timestep;
        if let Some(mut scratch) = self.runge_kutta.take() {
            let result = self.runge_kutta_step(model, &mut scratch);
            self.runge_kutta = Some(scratch);
            return result;
        }
        let n = self.qvel.len();
        if n > 0 {
            self.factor.copy_from(&self.mass);
            for joint in &model.joints {
                for dof in joint.dofs() {
                    self.factor[(dof, dof)] += dt * joint.damping;
                }
            }
            if model.integrator == Integrator::ImplicitFast {
                self.add_implicit_tendon_damping(model);
                for (index, actuator) in model.actuators.iter().enumerate() {
                    let within_range = |force: f64, range: Option<[f64; 2]>, tolerance: f64| {
                        range.is_none_or(|[low, high]| {
                            force > low + tolerance * low.abs()
                                && force < high - tolerance * high.abs()
                        })
                    };
                    let target_unsaturated = match actuator.transmission {
                        Transmission::Joint(id) => within_range(
                            self.joint_actuator_force[model.joints[id].dof],
                            model.joints[id].force_range,
                            0.,
                        ),
                        Transmission::Tendon(id) => within_range(
                            self.tendons[id].actuator_force,
                            model.tendons[id].force_range,
                            1e-10,
                        ),
                    };
                    if actuator.instance.is_none()
                        && !actuator.motor
                        && target_unsaturated
                        && within_range(self.actuator_force[index], actuator.force_range, 0.)
                    {
                        let damping = dt * actuator.kv * actuator.gear.powi(2);
                        match actuator.transmission {
                            Transmission::Joint(id) => {
                                let dof = model.joints[id].dof;
                                self.factor[(dof, dof)] += damping;
                            }
                            Transmission::Tendon(id) => {
                                self.tendons[id].add_matrix(&mut self.factor, damping)
                            }
                        }
                    }
                }
            }
            for i in 0..n {
                self.candidate[i] = (0..n).map(|j| self.mass[(i, j)] * self.qacc[j]).sum();
            }
            factor(&mut self.factor)?;
            solve_factored(&self.factor, &mut self.candidate);
            for i in 0..n {
                self.qvel[i] += dt * self.candidate[i];
            }
            integrate_positions(model, &mut self.qpos, &self.qvel, dt);
        }
        self.check_state()?;
        self.time += dt;
        self.kinematics(model);
        Ok(())
    }

    fn check_state(&self) -> Result<(), String> {
        if self
            .qvel
            .iter()
            .chain(&self.qpos)
            .any(|x| !x.is_finite() || x.abs() > 1e10)
        {
            return Err("MuJoCo state diverged. Reset the simulation before resuming.".into());
        }
        Ok(())
    }

    fn runge_kutta_step(&mut self, model: &Model, scratch: &mut RungeKutta) -> Result<(), String> {
        let start_time = self.time;
        let dt = model.timestep;
        scratch.position.copy_from_slice(&self.qpos);
        scratch.velocity.copy_from_slice(&self.qvel);
        scratch.stage_rate.copy_from_slice(&self.qvel);
        scratch.position_rate.fill(0.);
        scratch.velocity_rate.fill(0.);

        let mut integrate = || {
            for (stage, (fraction, weight)) in
                [(0.5, 1. / 6.), (0.5, 1. / 3.), (1., 1. / 3.), (0., 1. / 6.)]
                    .into_iter()
                    .enumerate()
            {
                for dof in 0..self.qvel.len() {
                    scratch.position_rate[dof] += weight * scratch.stage_rate[dof];
                    scratch.velocity_rate[dof] += weight * self.qacc[dof];
                }
                if stage == 3 {
                    break;
                }
                let h = fraction * dt;
                self.qpos.copy_from_slice(&scratch.position);
                integrate_positions(model, &mut self.qpos, &scratch.stage_rate, h);
                for dof in 0..self.qvel.len() {
                    self.qvel[dof] = scratch.velocity[dof] + h * self.qacc[dof];
                }
                self.time = start_time + h;
                // Integrate rotation-vector rates relative to the initial quaternion.
                for joint in &model.joints {
                    let dof = match joint.kind {
                        JointKind::Ball => joint.dof,
                        JointKind::Free => joint.dof + 3,
                        _ => {
                            scratch.stage_rate[joint.dof] = self.qvel[joint.dof];
                            continue;
                        }
                    };
                    if matches!(joint.kind, JointKind::Free) {
                        scratch.stage_rate[joint.dof..dof]
                            .copy_from_slice(&self.qvel[joint.dof..dof]);
                    }
                    let previous = Vec3::from_column_slice(&scratch.stage_rate[dof..dof + 3]);
                    let velocity = Vec3::from_column_slice(&self.qvel[dof..dof + 3]);
                    scratch.stage_rate[dof..dof + 3]
                        .copy_from_slice(expmap_rate(h * previous, velocity).as_slice());
                }
                self.check_state()?;
                self.forward_dynamics(model)?;
            }
            self.qpos.copy_from_slice(&scratch.position);
            integrate_positions(model, &mut self.qpos, &scratch.position_rate, dt);
            for dof in 0..self.qvel.len() {
                self.qvel[dof] = scratch.velocity[dof] + dt * scratch.velocity_rate[dof];
            }
            self.check_state()
        };
        let result = integrate();
        if result.is_ok() {
            self.time = start_time + dt;
        } else {
            self.qpos.copy_from_slice(&scratch.position);
            self.qvel.copy_from_slice(&scratch.velocity);
            self.time = start_time;
        }
        self.kinematics(model);
        result
    }
}

fn integrate_positions(model: &Model, position: &mut [f64], velocity: &[f64], dt: f64) {
    for joint in &model.joints {
        let q = joint.qpos;
        let v = joint.dof;
        match joint.kind {
            JointKind::Slide | JointKind::Hinge => position[q] += dt * velocity[v],
            JointKind::Ball => integrate_rotation(&mut position[q..q + 4], &velocity[v..v + 3], dt),
            JointKind::Free => {
                for i in 0..3 {
                    position[q + i] += dt * velocity[v + i];
                }
                integrate_rotation(&mut position[q + 3..q + 7], &velocity[v + 3..v + 6], dt);
            }
        }
    }
}

fn expmap_rate(mut rotation: Vec3, velocity: Vec3) -> Vec3 {
    use std::f64::consts::{PI, TAU};
    let angle = rotation.norm();
    if angle > PI {
        rotation *= ((angle + PI).rem_euclid(TAU) - PI) / angle;
    }
    let theta_squared = rotation.norm_squared();
    let coefficient = if theta_squared < 0.01 {
        1. / 12. + theta_squared * (1. / 720. + theta_squared / 30240.)
    } else {
        let half_angle = theta_squared.sqrt() * 0.5;
        (1. - half_angle / half_angle.tan()) / theta_squared
    };
    let cross = rotation.cross(&velocity);
    velocity + 0.5 * cross + coefficient * rotation.cross(&cross)
}

fn read_quaternion(position: &[f64]) -> UnitQuaternion<f64> {
    let q = Quaternion::new(position[0], position[1], position[2], position[3]);
    UnitQuaternion::try_new(q, 1e-15).unwrap_or_else(UnitQuaternion::identity)
}

pub(crate) fn normalize_positions(model: &Model, qpos: &mut [f64]) {
    for joint in &model.joints {
        let start = match joint.kind {
            JointKind::Ball => joint.qpos,
            JointKind::Free => joint.qpos + 3,
            _ => continue,
        };
        let position = &mut qpos[start..start + 4];
        let rotation = read_quaternion(position);
        let q = rotation.quaternion();
        position.copy_from_slice(&[q.w, q.i, q.j, q.k]);
    }
}

fn integrate_rotation(position: &mut [f64], velocity: &[f64], timestep: f64) {
    let mut rotation = read_quaternion(position)
        * UnitQuaternion::from_scaled_axis(Vec3::from_column_slice(velocity) * timestep);
    rotation.renormalize();
    let q = rotation.quaternion();
    position.copy_from_slice(&[q.w, q.i, q.j, q.k]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Assets;

    #[test]
    fn friction_loss_resists_starting_and_caps_the_force() {
        let model = Model::from_xml(
            r#"<mujoco><option gravity="0 0 0"/>
            <worldbody><body>
                <joint name="slide" type="slide" frictionloss="1"/>
                <geom size=".1" mass="1"/>
            </body></worldbody>
            <actuator><motor joint="slide"/></actuator></mujoco>"#,
            &Assets::new(),
        )
        .unwrap();
        let mut data = Data::new(&model);
        data.ctrl[0] = 0.5;
        data.forward(&model).unwrap();
        assert!(data.qacc[0].abs() < 0.06);
        data.ctrl[0] = 2.;
        data.forward(&model).unwrap();
        assert!((data.qacc[0] - 1.).abs() < 1e-8);
        data.ctrl[0] = 0.;
        data.qvel[0] = -1.;
        data.forward(&model).unwrap();
        assert!((data.qacc[0] - 1.).abs() < 1e-8);
    }

    #[test]
    fn condim_four_resists_twisting_about_the_contact_normal() {
        for (condim, twists) in [(3, true), (4, false)] {
            let xml = format!(
                r#"<mujoco>
                <worldbody>
                    <geom type="plane" size="1 1 .1" condim="{condim}" friction="1 .03 .001"/>
                    <body pos="0 0 .099">
                        <joint type="slide"/><joint type="hinge"/>
                        <geom size=".1" mass="1"/>
                    </body>
                </worldbody>
            </mujoco>"#
            );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut data = Data::new(&model);
            data.qvel[1] = 2.;
            data.forward(&model).unwrap();
            if twists {
                assert_eq!(data.qacc[1], 0.);
            } else {
                assert!(data.qacc[1] < -0.01);
            }
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn factor(matrix: &mut DMatrix<f64>) -> Result<(), String> {
    for i in 0..matrix.nrows() {
        for j in 0..=i {
            let mut value = matrix[(i, j)];
            for k in 0..j {
                value -= matrix[(i, k)] * matrix[(j, k)];
            }
            if i == j {
                if !value.is_finite() || value <= 1e-15 {
                    return Err("MuJoCo inertia matrix is singular".into());
                }
                matrix[(i, j)] = value.sqrt();
            } else {
                matrix[(i, j)] = value / matrix[(j, j)];
            }
        }
    }
    Ok(())
}

fn solve_factored(matrix: &DMatrix<f64>, vector: &mut [f64]) {
    for i in 0..vector.len() {
        let correction = (0..i).map(|k| matrix[(i, k)] * vector[k]).sum::<f64>();
        vector[i] = (vector[i] - correction) / matrix[(i, i)];
    }
    for i in (0..vector.len()).rev() {
        let correction = (i + 1..vector.len())
            .map(|k| matrix[(k, i)] * vector[k])
            .sum::<f64>();
        vector[i] = (vector[i] - correction) / matrix[(i, i)];
    }
}
