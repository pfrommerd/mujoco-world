//! Double-precision rigid body dynamics for the supported MuJoCo model subset.
//! Constraint regularization follows MuJoCo 4.0.1 engine_core_constraint.c.
use nalgebra::{DMatrix, Matrix3, Unit, UnitQuaternion};

use crate::{
    collision::{Contact, collide},
    mjcf::{JointKind, Model, Pose, Softness, Vec3},
};

#[derive(Clone, Copy, Debug)]
pub struct Drag {
    pub body: usize,
    pub local_point: Vec3,
    pub target: Vec3,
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
    friction_loss: Option<f64>,
}

impl Constraint {
    fn derivatives(&self, residual: f64) -> (f64, f64) {
        let force = residual * self.inverse_regularizer;
        if let Some(limit) = self.friction_loss {
            let gradient = force.clamp(-limit, limit);
            let hessian = if force.abs() < limit {
                self.inverse_regularizer
            } else {
                0.
            };
            (gradient, hessian)
        } else if residual < 0. {
            (force, self.inverse_regularizer)
        } else {
            (0., 0.)
        }
    }

    fn cost(&self, residual: f64) -> f64 {
        if let Some(limit) = self.friction_loss {
            let quadratic = residual.abs().min(limit / self.inverse_regularizer);
            0.5 * self.inverse_regularizer * quadratic.powi(2)
                + limit * (residual.abs() - quadratic)
        } else {
            0.5 * self.inverse_regularizer * residual.min(0.).powi(2)
        }
    }
}

#[derive(Clone, Copy)]
struct ContactPair {
    a: usize,
    b: usize,
    contact: Contact,
}

pub struct Data {
    pub time: f64,
    pub qpos: Vec<f64>,
    pub qvel: Vec<f64>,
    pub qacc: Vec<f64>,
    pub ctrl: Vec<f64>,
    pub actuator_force: Vec<f64>,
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
    smooth_force: Vec<f64>,
    acceleration: Vec<f64>,
    candidate: Vec<f64>,
    gradient: Vec<f64>,
    factor: DMatrix<f64>,
    contacts: Vec<ContactPair>,
    rows: Vec<f64>,
    constraints: Vec<Constraint>,
    joint_row: Vec<f64>,
    auxiliary_row: Vec<f64>,
    field: Vec<(Vec3, Vec3)>,
    pub drag: Option<Drag>,
}

impl Data {
    pub fn new(model: &Model) -> Self {
        let n = model.joints.len();
        let qpos: Vec<_> = model.joints.iter().map(|joint| joint.reference).collect();
        let mut data = Self {
            time: 0.,
            qvel: vec![0.; n],
            qacc: vec![0.; n],
            ctrl: vec![0.; model.actuators.len()],
            actuator_force: vec![0.; model.actuators.len()],
            plugin_state: model
                .controllers
                .iter()
                .map(|controller| controller.reference(&qpos))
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
            smooth_force: vec![0.; n],
            acceleration: vec![0.; n],
            candidate: vec![0.; n],
            gradient: vec![0.; n],
            factor: DMatrix::zeros(n, n),
            contacts: Vec::with_capacity(32),
            rows: Vec::with_capacity(64 * n),
            constraints: Vec::with_capacity(64),
            joint_row: vec![0.; n],
            auxiliary_row: vec![0.; n],
            field: vec![(Vec3::zeros(), Vec3::zeros()); n],
            drag: None,
        };
        data.kinematics(model);
        data
    }

    pub fn set_controller_reference(&mut self, model: &Model, index: usize) {
        self.plugin_state[index] = model.controllers[index].reference(&self.qpos);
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
                let axis = pose.rotation * joint.axis.into_inner();
                let anchor_offset = pose.rotation * joint.pos;
                self.axes[joint_id] = axis;
                self.anchors[joint_id] = pose.translation.vector + anchor_offset;
                let coordinate = self.qpos[joint_id] - joint.reference;
                let velocity = axis * self.qvel[joint_id];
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
    }

    pub(crate) fn jacobian_column(&self, model: &Model, joint: usize, point: Vec3) -> (Vec3, Vec3) {
        let axis = self.axes[joint];
        match model.joints[joint].kind {
            JointKind::Slide => (axis, Vec3::zeros()),
            JointKind::Hinge => (axis.cross(&(point - self.anchors[joint])), axis),
        }
    }

    fn smooth_dynamics(&mut self, model: &Model) {
        self.mass.fill(0.);
        self.bias.fill(0.);
        self.actuator_force.fill(0.);
        for (id, joint) in model.joints.iter().enumerate() {
            self.mass[(id, id)] = joint.armature;
            self.passive[id] = -joint.damping * self.qvel[id]
                - joint.stiffness * (self.qpos[id] - joint.spring_reference);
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
                self.field[joint] = self.jacobian_column(model, joint, point);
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
                let joint = actuator.joint;
                actuator.kp * (control - actuator.gear * self.qpos[joint])
                    - actuator.kv * actuator.gear * self.qvel[joint]
            };
        }
        for (i, controller) in model.controllers.iter().enumerate() {
            controller.compute(model, self, i);
        }
        for i in 0..self.qpos.len() {
            self.smooth_force[i] = self.passive[i] - self.bias[i];
        }
        for (id, actuator) in model.actuators.iter().enumerate() {
            if let Some([a, b]) = actuator.force_range {
                self.actuator_force[id] = self.actuator_force[id].clamp(a, b);
            }
            self.smooth_force[actuator.joint] += self.actuator_force[id] * actuator.gear;
        }
        if let Some(drag) = self.drag {
            let pose = &self.body_poses[drag.body];
            let offset = pose.rotation * drag.local_point;
            let point = pose.translation.vector + offset;
            let velocity = self.motion[drag.body].translated(offset).velocity;
            let force = 50. * (drag.target - point) - 8. * velocity;
            let force = force.cap_magnitude(150.);
            for &joint in &model.bodies[drag.body].ancestors {
                let linear = self.jacobian_column(model, joint, point).0;
                self.smooth_force[joint] += linear.dot(&force);
            }
        }
    }

    fn contact_rows(&mut self, model: &Model) {
        self.rows.clear();
        self.constraints.clear();
        self.contacts.clear();
        for (i, a) in model.geoms.iter().enumerate() {
            if a.contype == 0 && a.conaffinity == 0 {
                continue;
            }
            let body_a = &model.bodies[a.body];
            for (j, b) in model.geoms.iter().enumerate().skip(i + 1) {
                let body_b = &model.bodies[b.body];
                if body_a.weld == body_b.weld
                    || (body_a.weld != 0
                        && body_b.weld != 0
                        && (model.bodies[model.bodies[body_a.weld].parent].weld == body_b.weld
                            || model.bodies[model.bodies[body_b.weld].parent].weld == body_a.weld))
                    || (a.contype & b.conaffinity == 0 && b.contype & a.conaffinity == 0)
                {
                    continue;
                }
                collide(a, b, &self.geom_poses[i], &self.geom_poses[j], |contact| {
                    self.contacts.push(ContactPair {
                        a: i,
                        b: j,
                        contact,
                    });
                });
            }
        }
        for i in 0..self.contacts.len() {
            let ContactPair { a, b, contact } = self.contacts[i];
            let ga = &model.geoms[a];
            let gb = &model.geoms[b];
            let softness = ga.softness.blend(gb.softness);
            let friction =
                std::array::from_fn::<_, 3, _>(|i| ga.friction[i].max(gb.friction[i]).max(1e-5));
            self.field.fill((Vec3::zeros(), Vec3::zeros()));
            for (body, sign) in [(ga.body, -1.), (gb.body, 1.)] {
                for &joint in &model.bodies[body].ancestors {
                    let (linear, angular) = self.jacobian_column(model, joint, contact.point);
                    self.field[joint].0 += sign * linear;
                    self.field[joint].1 += sign * angular;
                }
            }
            for (output, (column, _)) in self.joint_row.iter_mut().zip(&self.field) {
                *output = column.dot(&contact.normal);
            }
            if ga.condim.max(gb.condim) == 1 {
                self.add_row(softness, contact.distance, model.timestep);
            } else {
                let basis = if contact.normal.z.abs() < 0.8 {
                    Vec3::z()
                } else {
                    Vec3::x()
                };
                let tangent = (basis - contact.normal.dot(&basis) * contact.normal).normalize();
                self.auxiliary_row.copy_from_slice(&self.joint_row);
                for direction in [
                    tangent,
                    -tangent,
                    contact.normal.cross(&tangent),
                    tangent.cross(&contact.normal),
                ] {
                    for ((output, normal), (column, _)) in self
                        .joint_row
                        .iter_mut()
                        .zip(&self.auxiliary_row)
                        .zip(&self.field)
                    {
                        *output = normal + friction[0] * column.dot(&direction);
                    }
                    self.add_row(softness, contact.distance, model.timestep);
                }
                if ga.condim.max(gb.condim) == 4 {
                    for sign in [-1., 1.] {
                        for ((output, normal), (_, angular)) in self
                            .joint_row
                            .iter_mut()
                            .zip(&self.auxiliary_row)
                            .zip(&self.field)
                        {
                            *output = normal + sign * friction[1] * angular.dot(&contact.normal);
                        }
                        self.add_row(softness, contact.distance, model.timestep);
                    }
                }
            }
        }
        for (i, joint) in model.joints.iter().enumerate() {
            if joint.friction_loss > 0. {
                self.joint_row.fill(0.);
                self.joint_row[i] = 1.;
                self.add_constraint(
                    -self.qvel[i] / model.timestep,
                    0.9,
                    Some(joint.friction_loss),
                );
            }
            if let Some([lo, hi]) = joint.range {
                for (distance, sign) in [(self.qpos[i] - lo, 1.), (hi - self.qpos[i], -1.)] {
                    if distance >= joint.softness.margin {
                        continue;
                    }
                    self.joint_row.fill(0.);
                    self.joint_row[i] = sign;
                    self.add_row(joint.softness, distance, model.timestep);
                }
            }
        }
    }

    fn add_row(&mut self, softness: Softness, distance: f64, timestep: f64) {
        if self.joint_row.iter().all(|x| x.abs() < 1e-14) {
            return;
        }
        let velocity = dot(&self.joint_row, &self.qvel);
        let penetration = distance - softness.margin;
        let [low, high, width, mid, power] = softness.impedance;
        let low = low.clamp(0.0001, 0.9999);
        let high = high.clamp(low, 0.9999);
        let fraction = if width == 0. {
            1.
        } else {
            (penetration.abs() / width).min(1.)
        };
        let mid = mid.clamp(0.0001, 0.9999);
        let curve = if fraction < mid {
            fraction.powf(power) / mid.powf(power - 1.)
        } else {
            1. - (1. - fraction).powf(power) / (1. - mid).powf(power - 1.)
        };
        let impedance = low + (high - low) * curve;
        let [tau, ratio] = softness.reference;
        let (stiffness, damping) = if tau > 0. {
            let tau = tau.max(2. * timestep);
            ((high * tau * ratio).powi(-2), 2. / (high * tau))
        } else {
            (-tau / high.powi(2), -ratio / high)
        };
        let aref = -damping * velocity - stiffness * impedance * penetration;
        self.add_constraint(aref, impedance, None);
    }

    fn add_constraint(&mut self, aref: f64, impedance: f64, friction_loss: Option<f64>) {
        self.candidate.copy_from_slice(&self.joint_row);
        solve_factored(&self.factor, &mut self.candidate);
        let inverse_mass = dot(&self.joint_row, &self.candidate);
        self.constraints.push(Constraint {
            acceleration: aref,
            inverse_regularizer: impedance / ((1. - impedance) * inverse_mass.max(1e-15)),
            friction_loss,
        });
        self.rows.extend_from_slice(&self.joint_row);
    }

    fn solve_acceleration(&mut self, model: &Model) -> Result<(), String> {
        let n = self.qpos.len();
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
        let n = self.qpos.len();
        if n > 0 {
            self.factor.copy_from(&self.mass);
            for (i, joint) in model.joints.iter().enumerate() {
                self.factor[(i, i)] += dt * joint.damping;
            }
            if model.implicit_fast {
                for actuator in &model.actuators {
                    if actuator.instance.is_none() && !actuator.motor {
                        self.factor[(actuator.joint, actuator.joint)] +=
                            dt * actuator.kv * actuator.gear.powi(2);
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
                self.qpos[i] += dt * self.qvel[i];
            }
            if self
                .qvel
                .iter()
                .chain(&self.qpos)
                .any(|x| !x.is_finite() || x.abs() > 1e10)
            {
                return Err("MuJoCo state diverged. Reset the simulation before resuming.".into());
            }
        }
        self.time += dt;
        self.kinematics(model);
        Ok(())
    }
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
