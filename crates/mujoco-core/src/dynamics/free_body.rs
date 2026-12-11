use nalgebra::{DMatrix, SMatrix, SVector};

use super::{Data, Integrator, JointKind, Model};

impl Data {
    pub(super) fn free_rigid_dof(&self, model: &Model, root: usize) -> Option<usize> {
        let joints = &model.bodies[root].joints;
        if joints.len() != 1 || model.joints[joints.start].kind != JointKind::Free {
            return None;
        }
        let dof = model.joints[joints.start].dof;
        (!model.bodies[root + 1..]
            .iter()
            .any(|child| child.ancestors.first() == Some(&dof) && !child.joints.is_empty()))
        .then_some(dof)
    }

    /// Restore the bias derivative omitted by the global symmetric solve.
    pub(super) fn free_body_accelerations(
        &self,
        model: &Model,
        metric: &DMatrix<f64>,
        force: &[f64],
    ) -> Vec<(usize, SVector<f64, 6>)> {
        self.free_body_metrics(model, metric)
            .into_iter()
            .filter_map(|(dof, matrix)| {
                let rhs = SVector::from_column_slice(&force[dof..dof + 6]);
                matrix
                    .lu()
                    .solve(&rhs)
                    .map(|acceleration| (dof, acceleration))
            })
            .collect()
    }

    pub(super) fn free_body_metrics(
        &self,
        model: &Model,
        metric: &DMatrix<f64>,
    ) -> Vec<(usize, SMatrix<f64, 6, 6>)> {
        let mut results = Vec::new();
        for root in 1..model.bodies.len() {
            let Some(dof) = self.free_rigid_dof(model, root) else {
                continue;
            };
            let contains_root = |child: &crate::mjcf::Body| child.ancestors.first() == Some(&dof);
            let slots = dof..dof + 6;
            if model.integrator == Integrator::Discrete
                && (self.discrete_coupled_dofs[slots.clone()].contains(&true)
                    || self
                        .rows
                        .chunks_exact(self.qvel.len())
                        .any(|row| row[slots.clone()].iter().any(|&entry| entry != 0.)))
            {
                continue;
            }
            let mut matrix =
                SMatrix::<f64, 6, 6>::from_fn(|row, column| metric[(dof + row, dof + column)]);
            let origin = self.body_poses[root].translation.vector;
            let omega = self.motion[root].angular;
            for (id, child) in model
                .bodies
                .iter()
                .enumerate()
                .skip(root)
                .filter(|(_, child)| contains_root(child))
            {
                let pose = &self.body_poses[id];
                let rotation = pose.rotation.to_rotation_matrix();
                let inertia =
                    rotation.matrix() * child.inertia.tensor * rotation.matrix().transpose();
                let offset =
                    pose.translation.vector + pose.rotation * child.inertia.center - origin;
                for column in 0..3 {
                    let axis = self.axes[dof + 3 + column];
                    let linear = child.inertia.mass
                        * (axis.cross(&omega.cross(&offset)) + omega.cross(&axis.cross(&offset)));
                    let angular = offset.cross(&linear)
                        + axis.cross(&(inertia * omega))
                        + omega.cross(&(inertia * axis));
                    for row in 0..3 {
                        matrix[(row, 3 + column)] += model.timestep * linear[row];
                        matrix[(3 + row, 3 + column)] +=
                            model.timestep * self.axes[dof + 3 + row].dot(&angular);
                    }
                }
            }
            results.push((dof, matrix));
        }
        results
    }
}
