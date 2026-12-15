//! World-space differential kinematics.
use super::{Data, Model, Vec3};

impl Data {
    pub(crate) fn jac_dot(
        &self,
        model: &Model,
        mut body: usize,
        point: Vec3,
        linear: &mut [f64],
        angular: &mut [f64],
    ) {
        linear.fill(0.);
        angular.fill(0.);
        // Walk from the point toward the root. The axes rotate with the
        // current joint frame. Translation also changes as downstream
        // joints move the point relative to that frame.
        let mut downstream = Vec3::zeros();
        while body != 0 {
            let mut omega = self.motion[body].angular;
            for joint in model.bodies[body].joints.clone().rev() {
                let joint = &model.joints[joint];
                let mut dv = Vec3::zeros();
                let mut dw = Vec3::zeros();
                // Quaternion axes share one rotating frame. Free translations
                // instead use fixed world axes.
                for dof in joint.dofs() {
                    let (v, w) = self.jacobian_column(dof, point);
                    if joint.kind != super::JointKind::Free || dof >= joint.dof + 3 {
                        let vdot = omega.cross(&v) + w.cross(&downstream);
                        let wdot = omega.cross(&w);
                        for axis in 0..3 {
                            linear[axis * model.nv + dof] = vdot[axis];
                            angular[axis * model.nv + dof] = wdot[axis];
                        }
                    }
                    dv += v * self.motion_qvel[dof];
                    dw += w * self.motion_qvel[dof];
                }
                downstream += dv;
                omega -= dw;
            }
            body = model.bodies[body].parent;
        }
    }

    pub(crate) fn subtree_matrix(
        &self,
        model: &Model,
        root: usize,
        angular: bool,
        out: &mut [f64],
    ) {
        out.fill(0.);
        let center = self.body_subtree_centers[root];
        for (id, body) in model.bodies.iter().enumerate().skip(root) {
            // Compiled bodies are in depth-first order.
            if id > root && body.parent < root {
                break;
            }
            let pose = self.body_poses[id];
            let inertia = &body.inertia;
            let point = pose.transform_point(&inertia.center.into()).coords;
            for &dof in &body.ancestors {
                let (v, w) = self.jacobian_column(dof, point);
                let momentum = v * inertia.mass;
                let column = if angular {
                    let spin = pose.rotation * (inertia.tensor * (pose.rotation.inverse() * w));
                    spin + (point - center).cross(&momentum)
                } else {
                    momentum
                };
                for axis in 0..3 {
                    out[axis * model.nv + dof] += column[axis];
                }
            }
        }
        if !angular {
            for x in out {
                *x /= self.body_subtree_masses[root];
            }
        }
    }

    pub(crate) fn nefc(&self) -> usize {
        self.constraints.len()
    }

    pub(crate) fn mul_jac_vec(&self, vector: &[f64]) -> Vec<f64> {
        if vector.is_empty() {
            return vec![0.; self.nefc()];
        }
        self.jacobian
            .dense()
            .chunks_exact(vector.len())
            .map(|row| super::dot(row, vector))
            .collect()
    }

    pub(super) fn refresh_constraint_force(&mut self) {
        let result = &mut self.generalized_constraint_force;
        result.fill(0.);
        if result.is_empty() {
            return;
        }
        // Each entry starts at +0 and so never becomes -0; adding a finite
        // scale times an unstored zero cannot change it.
        for (row, &scale) in self
            .dual_force
            .iter()
            .enumerate()
            .take(self.jacobian.rows())
        {
            if scale == 0. {
                continue;
            }
            if scale.is_finite() {
                self.jacobian.for_each_stored(row, |column, coefficient| {
                    result[column] += scale * coefficient;
                });
            } else {
                for (force, coefficient) in result
                    .iter_mut()
                    .zip(self.jacobian.rows_slice(row, 1).iter())
                {
                    *force += scale * coefficient;
                }
            }
        }
    }

    pub(crate) fn mul_jac_t_vec(&self, vector: &[f64]) -> Vec<f64> {
        let mut result = vec![0.; self.qvel.len()];
        if !result.is_empty() {
            for (row, scale) in self.jacobian.dense().chunks_exact(result.len()).zip(vector) {
                for (slot, coefficient) in result.iter_mut().zip(row) {
                    *slot += scale * coefficient;
                }
            }
        }
        result
    }
}
