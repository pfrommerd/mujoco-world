use super::{Data, JointKind, Model, Vec3};

#[derive(Clone, Copy, Default)]
pub(super) struct JointMotion {
    angular: Vec3,
    speed: Vec3,
    leading_offset: Vec3,
    trailing_offset: Vec3,
}

#[derive(Clone, Copy, Default)]
struct MotionDerivative {
    angular: Vec3,
    alpha: Vec3,
    acceleration: Vec3,
}

impl MotionDerivative {
    fn translate(&mut self, offset: Vec3, angular: Vec3) {
        self.acceleration += self.alpha.cross(&offset)
            + self.angular.cross(&angular.cross(&offset))
            + angular.cross(&self.angular.cross(&offset));
    }
}

impl Data {
    pub(super) fn record_joint_motion(
        &mut self,
        id: usize,
        angular: Vec3,
        speed: Vec3,
        leading_offset: Vec3,
        trailing_offset: Vec3,
    ) {
        if let Some(motion) = self.implicit_joints.get_mut(id) {
            *motion = JointMotion {
                angular,
                speed,
                leading_offset,
                trailing_offset,
            };
        }
    }

    // Differentiate the velocity-dependent inertial wrench of each body. The
    // pose, joint axes and force projection stay fixed throughout the update.
    pub(super) fn add_bias_velocity_derivative(&mut self, model: &Model) {
        let mut offset_by_body = Vec::with_capacity(model.bodies.len() + 1);
        offset_by_body.push(0);
        for body in &model.bodies {
            offset_by_body.push(offset_by_body.last().unwrap() + body.ancestors.len());
        }
        let mut derivative = vec![MotionDerivative::default(); *offset_by_body.last().unwrap()];

        for (id, body) in model.bodies.iter().enumerate().skip(1) {
            let parent = body.parent;
            let parent_pose = &self.body_poses[parent];
            let parent_angular = self.motion[parent].angular;
            let body_offset = parent_pose.rotation * body.pose.translation.vector;
            let parent_derivatives = offset_by_body[parent]..offset_by_body[parent + 1];

            let pose = &self.body_poses[id];
            let center_offset = pose.rotation * body.inertia.center;
            let center = pose.translation.vector + center_offset;
            let angular = self.motion[id].angular;
            let rotation = pose.rotation.to_rotation_matrix();
            let inertia = rotation.matrix() * body.inertia.tensor * rotation.matrix().transpose();
            let momentum = inertia * angular;
            for &row in &body.ancestors {
                self.field[row] = self.jacobian_column(row, center);
            }

            for (index, &column) in body.ancestors.iter().enumerate() {
                // A body's chain starts with its parent's chain in the same order.
                let mut motion = if index < parent_derivatives.len() {
                    derivative[parent_derivatives.start + index]
                } else {
                    MotionDerivative::default()
                };
                motion.translate(body_offset, parent_angular);
                for joint_id in body.joints.clone() {
                    let joint = &model.joints[joint_id];
                    if joint.kind == JointKind::Free {
                        motion = MotionDerivative::default();
                        if (joint.dof + 3..joint.dof + 6).contains(&column) {
                            motion.angular = self.axes[column];
                        }
                        continue;
                    }

                    let base = self.implicit_joints[joint_id];
                    let speed_derivative = if joint.dofs().contains(&column) {
                        self.axes[column]
                    } else {
                        Vec3::zeros()
                    };
                    motion.translate(base.leading_offset, base.angular);
                    let coupling =
                        motion.angular.cross(&base.speed) + base.angular.cross(&speed_derivative);
                    if joint.kind == JointKind::Slide {
                        motion.acceleration += 2. * coupling;
                    } else {
                        motion.alpha += coupling;
                        motion.angular += speed_derivative;
                        motion.translate(base.trailing_offset, base.angular + base.speed);
                    }
                }
                derivative[offset_by_body[id] + index] = motion;

                motion.translate(center_offset, angular);
                let force = body.inertia.mass * motion.acceleration;
                let torque = inertia * motion.alpha
                    + motion.angular.cross(&momentum)
                    + angular.cross(&(inertia * motion.angular));
                for &row in &body.ancestors {
                    let (linear, axis) = self.field[row];
                    self.factor[(row, column)] +=
                        model.timestep * (linear.dot(&force) + axis.dot(&torque));
                }
            }
        }
    }
}
