//! Equality Jacobians and residuals for scalar transmissions and rigid frames.

use nalgebra::Quaternion;

use super::{
    ConstraintKind, Data, Model, Softness, Transmission, Vec3, sensors::EqualityLoad,
    tendons::add_moment,
};
use crate::mjcf::{EqualityKind, EqualityTargets, Weld};

impl Data {
    pub(super) fn add_equality_rows(&mut self, model: &Model) {
        for (id, equality) in model.equalities.iter().enumerate() {
            if !self.equality_active[id] {
                continue;
            }
            let start = self.constraints.len();
            match equality.kind {
                EqualityKind::Scalar {
                    first,
                    second,
                    polynomial,
                } => {
                    self.add_scalar_equality(model, first, second, polynomial, equality.softness);
                }
                EqualityKind::Spatial { targets, weld } => {
                    self.add_spatial_equality(model, targets, weld, equality.softness);
                }
                EqualityKind::FlexEdges(id) => {
                    if !self.flex_asleep(id) {
                        self.add_flex_equality(model, id, equality.softness);
                    }
                }
                EqualityKind::FlexStrain { flex, element } => {
                    if self.flex_asleep(flex) {
                        continue;
                    }
                    let grid = model.flexes[flex].grid.as_ref().unwrap();
                    self.add_grid_strain_equality(
                        model,
                        grid,
                        &grid.elements[element],
                        equality.softness,
                    );
                }
            }
            self.mark_rows(start, crate::ConstraintSource::Equality(id));
        }
    }

    fn add_scalar_equality(
        &mut self,
        model: &Model,
        first: Transmission,
        second: Option<Transmission>,
        polynomial: [f64; 5],
        softness: Softness,
    ) {
        if let Some(sleep) = &self.sleep {
            let asleep = |target| match target {
                Transmission::Joint(id) => sleep.dof_asleep(model.joints[id].dof),
                Transmission::Tendon(id) => sleep.tendon_asleep(id) == Some(true),
            };
            if asleep(first) && second.is_none_or(asleep) {
                return;
            }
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
        let mut error = displacement(first) - polynomial[0];
        let mut inverse_weight = weight(first);
        let second = second.map(|second| {
            let x = displacement(second);
            let [_, a, b, c, d] = polynomial;
            error -= x * (a + x * (b + x * (c + x * d)));
            inverse_weight += weight(second);
            (second, -(a + x * (2. * b + x * (3. * c + x * 4. * d))))
        });
        self.joint_row.fill(0.);
        add_moment(model, &self.tendons, first, &mut self.joint_row, 1.);
        if let Some((second, scale)) = second {
            add_moment(model, &self.tendons, second, &mut self.joint_row, scale);
        }
        let row = self.constraints.len();
        let mut columns = Vec::new();
        if !super::uses_dense_jacobian(model) {
            for target in std::iter::once(first).chain(second.map(|(target, _)| target)) {
                match target {
                    Transmission::Joint(id) => columns.push(model.joints[id].dof),
                    Transmission::Tendon(id) => columns.extend(model.tendons[id].columns(model)),
                }
            }
            columns.sort_unstable();
            columns.dedup();
        }
        let position = error - softness.margin;
        self.add_position_row_with_columns(
            softness,
            position,
            model,
            ConstraintKind::Equality,
            Some(inverse_weight),
            Self::position_impedance(softness, position),
            0.,
            columns,
        );
        if self.constraints.len() > row
            && let Transmission::Tendon(from) = first
        {
            self.wrench_rows.tendons.push((from, row, 1.));
            if let Some((Transmission::Tendon(to), scale)) = second {
                self.wrench_rows.tendons.push((to, row, scale));
            }
        }
    }

    pub(super) fn spatial_constraint_bias(
        &self,
        model: &Model,
        source: crate::ConstraintSource,
        axis: usize,
    ) -> f64 {
        let crate::ConstraintSource::Equality(id) = source else {
            unreachable!("Spatial constraint must be an equality");
        };
        let EqualityKind::Spatial { targets, weld } = model.equalities[id].kind else {
            unreachable!("Spatial constraint must have frame targets");
        };
        let (bodies, points, poses) = self.spatial_equality_frames(model, targets);
        let (translation, rotation) = self.spatial_equality_bias(bodies, points, poses, weld);
        if axis < 3 {
            translation[axis]
        } else {
            rotation[axis - 3]
        }
    }

    fn spatial_equality_frames(
        &self,
        model: &Model,
        targets: EqualityTargets,
    ) -> ([usize; 2], [Vec3; 2], [super::Pose; 2]) {
        match targets {
            EqualityTargets::Bodies { ids, anchors } => {
                let poses = ids.map(|id| self.body_poses[id]);
                let points =
                    std::array::from_fn(|i| poses[i].transform_point(&anchors[i].into()).coords);
                (ids, points, poses)
            }
            EqualityTargets::Sites(ids) => {
                let poses = ids.map(|id| self.site_poses[id]);
                (
                    ids.map(|id| model.sites[id].body),
                    poses.map(|pose| pose.translation.vector),
                    poses,
                )
            }
        }
    }

    fn spatial_equality_bias(
        &self,
        bodies: [usize; 2],
        points: [Vec3; 2],
        poses: [super::Pose; 2],
        weld: Option<Weld>,
    ) -> (Vec3, Vec3) {
        let motion = bodies.map(|body| self.motion[body]);
        let point_acceleration = std::array::from_fn::<_, 2, _>(|i| {
            let offset = points[i] - self.body_poses[bodies[i]].translation.vector;
            motion[i].translated(offset).acceleration
        });
        let translational_bias = point_acceleration[0] - point_acceleration[1];
        let mut rotational_bias = Vec3::zeros();
        if let Some(weld) = weld {
            let left = poses[1].rotation.inverse().into_inner();
            let right = (poses[0].rotation * weld.rotation).into_inner();
            // Jdot*qvel is the velocity-only acceleration of the anchor
            // residual. Differentiate the quaternion product for the weld rows.
            let omega = motion.map(|motion| Quaternion::from_parts(0., motion.angular));
            let relative_omega = omega[0] - omega[1];
            let relative_alpha = Quaternion::from_parts(0., motion[0].alpha - motion[1].alpha);
            let left_dot = -0.5 * left * omega[1];
            let right_dot = 0.5 * omega[0] * right;
            rotational_bias = (left_dot * relative_omega * right
                + left * relative_alpha * right
                + left * relative_omega * right_dot)
                .imag()
                * (0.5 * weld.torque_scale);
        }
        (translational_bias, rotational_bias)
    }

    fn add_spatial_equality(
        &mut self,
        model: &Model,
        targets: EqualityTargets,
        weld: Option<Weld>,
        softness: Softness,
    ) {
        let (bodies, points, poses) = self.spatial_equality_frames(model, targets);
        if !self.can_collide_while_sleeping(model, bodies) {
            return;
        }
        let translation = points[0] - points[1];
        self.field.fill((Vec3::zeros(), Vec3::zeros()));
        for ((body, point), sign) in bodies.into_iter().zip(points).zip([1., -1.]) {
            for &dof in &model.bodies[body].ancestors {
                let (linear, angular) = self.jacobian_column(dof, point);
                self.field[dof].0 += sign * linear;
                self.field[dof].1 += sign * angular;
            }
        }

        let (translational_bias, rotational_bias) =
            self.spatial_equality_bias(bodies, points, poses, weld);
        let mut rotation = Vec3::zeros();
        if let Some(weld) = weld {
            let left = poses[1].rotation.inverse().into_inner();
            let right = (poses[0].rotation * weld.rotation).into_inner();
            rotation = (left * right).imag() * weld.torque_scale;
            for (_, angular) in &mut self.field {
                // Derivative of the imaginary part of q1^-1 * q0 * q_relative.
                let omega = Quaternion::from_parts(0., *angular);
                *angular = (left * omega * right).imag() * (0.5 * weld.torque_scale);
            }
        }

        let distance = (translation.norm_squared() + rotation.norm_squared()).sqrt();
        let impedance = Self::position_impedance(softness, distance);
        let [first, second] = bodies.map(|body| self.body_inverse_weight0[body]);
        let errors = translation.iter().chain(rotation.iter());
        let bias = translational_bias.iter().chain(rotational_bias.iter());
        let dimension = if weld.is_some() { 6 } else { 3 };
        let mut columns: Vec<_> = bodies.iter()
            .flat_map(|&body| model.bodies[body].ancestors.iter().copied()).collect();
        columns.sort_unstable();
        columns.dedup();
        if super::uses_dense_jacobian(model) && !self.field.iter().any(|(linear, angular)| {
            *linear != Vec3::zeros() || (weld.is_some() && *angular != Vec3::zeros())
        }) {
            columns.clear();
        }
        let first_row = self.constraints.len();
        let mut rows = [None; 6];
        let mut unprojected = [0.; 6];
        for (index, (&error, &bias)) in errors.zip(bias).take(dimension).enumerate() {
            for (row, (linear, angular)) in self.joint_row.iter_mut().zip(&self.field) {
                *row = if index < 3 {
                    linear[index]
                } else {
                    angular[index - 3]
                };
            }
            let axis_type = usize::from(index >= 3);
            let row = self.constraints.len();
            // MuJoCo adds the spatial block together, including zero axes.
            if let Some(constraint) = self.add_position_row_with_columns(
                softness,
                error,
                model,
                ConstraintKind::Equality,
                Some(first[axis_type] + second[axis_type]),
                impedance,
                0.,
                columns.clone(),
            ) {
                constraint.acceleration -= bias * constraint.reference_scale;
                constraint.spatial_bias = Some((index, bias));
                rows[index] = Some(row);
            } else {
                // A spatial equality can transmit force along a blocked axis
                // even when that axis contributes zero to generalized dynamics.
                let constraint = self.position_constraint(
                    softness,
                    error,
                    model,
                    ConstraintKind::Equality,
                    Some(first[axis_type] + second[axis_type]),
                    impedance,
                    0.,
                    &[],
                    None,
                );
                unprojected[index] = (constraint.acceleration - bias * constraint.reference_scale)
                    * constraint.inverse_regularizer;
            }
        }
        self.mark_constraint_bodies(model, bodies, first_row);
        if self.constraints.len() > first_row {
            self.wrench_rows.equalities.push(EqualityLoad {
                bodies,
                points,
                weld: weld.map(|weld| {
                    (
                        poses[0].rotation * weld.rotation,
                        poses[1].rotation,
                        weld.torque_scale,
                    )
                }),
                rows,
                unprojected,
            });
        }
    }
}
