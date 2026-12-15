use nalgebra::{DMatrix, SMatrix, SVector};
use std::collections::BTreeSet;

use super::{Data, Integrator, JointKind, Model};

#[cfg(all(test, feature = "native-bindings"))]
#[test]
fn passive_flex_attachment_controls_local_free_body_solve() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
        <option integrator="discrete" gravity="0 0 0" timestep=".02">
            <flag contact="disable"/>
        </option>
        <worldbody>
            <body name="free"><freejoint/><geom type="box" size=".1 .2 .3" mass="1"/></body>
        </worldbody>
        <deformable>
            <flex name="sheet" dim="2" body="free world world"
                  vertex="0 0 0  1 0 0  0 1 0" element="0 1 2">
                <contact passive="PASSIVE"/>
            </flex>
        </deformable>
    </mujoco>"#;
    let assets = crate::Assets::new();
    for passive in ["false", "true"] {
        let xml = xml.replace("PASSIVE", passive);
        let native = crate::backends::native::Model::from_xml(&xml, &assets).unwrap();
        let rust = crate::Model::from_xml(&xml, &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        let velocity = [0., 0., 0., 2., 3., 4.];
        native.qvel_mut().copy_from_slice(&velocity);
        rust.qvel_mut().copy_from_slice(&velocity);
        native.forward().unwrap();
        rust.forward().unwrap();
        assert_eq!(native.ncon(), 0);
        for (&actual, &expected) in rust.qacc().iter().zip(native.qacc()) {
            assert!(
                (actual - expected).abs() < 1e-9,
                "passive={passive}: {actual} vs {expected}"
            );
        }
    }
}

#[cfg(all(test, feature = "native-bindings"))]
#[test]
fn structural_tendon_support_controls_local_free_body_solve() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
        <option integrator="discrete" jacobian="MODE" gravity="0 0 0" timestep=".02"
                tolerance="1e-13"><flag contact="disable"/></option>
        <worldbody>
            <site name="origin"/>
            <site name="left" pos="-.2 0 0"/>
            <site name="right" pos=".2 0 0"/>
            <body pos="0 .1 0">
                <freejoint/><geom type="box" size=".1 .2 .3" mass="1"/>
                <site name="free"/>
            </body>
            <body pos="1 0 0">
                <joint type="slide" axis="1 0 0"/><geom size=".1" mass="1"/>
                <site name="slider"/>
            </body>
        </worldbody>
        <tendon><spatial name="cable" TENDON_TERM>
            <site site="left"/><site site="free"/><site site="right"/>
            <pulley divisor="2"/>
            <site site="origin"/><site site="slider"/>
        </spatial></tendon>
        ACTUATOR
    </mujoco>"#;
    let assets = crate::Assets::new();
    for (mode, term, actuator) in [
        ("dense", r#"frictionloss=".2""#, ""),
        ("sparse", r#"frictionloss=".2""#, ""),
        ("dense", r#"damping=".2""#, ""),
        (
            "dense",
            "",
            r#"<actuator><velocity tendon="cable" kv=".2"/></actuator>"#,
        ),
    ] {
        let xml = xml
            .replace("MODE", mode)
            .replace("TENDON_TERM", term)
            .replace("ACTUATOR", actuator);
        let native = crate::backends::native::Model::from_xml(&xml, &assets).unwrap();
        let rust = crate::Model::from_xml(&xml, &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        // Straighten the tendon at the free site so its two Jacobian
        // contributions cancel while the slider still supplies a friction row.
        native.qpos_mut()[1] = 0.;
        rust.qpos_mut()[1] = 0.;
        let velocity = [0., 0., 0., 2., 3., 4., 0.2];
        native.qvel_mut().copy_from_slice(&velocity);
        rust.qvel_mut().copy_from_slice(&velocity);
        native.forward().unwrap();
        rust.forward().unwrap();
        assert!(
            native.tendon_jacobian().row(0).unwrap().iter().all(|&(dof, _)| dof >= 6)
        );
        for (&actual, &expected) in rust.qacc().iter().zip(native.qacc()) {
            assert!(
                (actual - expected).abs() < 1e-9,
                "{mode} {term} {actuator}: {actual} vs {expected}"
            );
        }
    }
}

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
        // Flex attachment can disqualify a whole tree from the local solve
        // even when the current metric has no contribution from that flex.
        let flex_roots: BTreeSet<_> = model
            .flexes
            .iter()
            .filter(|flex| {
                model.integrator == Integrator::Discrete
                    && (flex.has_elasticity() || (!model.ipc && flex.uses_passive_contact()))
            })
            .flat_map(|flex| flex.attachment_bodies())
            .filter_map(|body| model.bodies[body].ancestors.first().copied())
            .collect();
        for root in 1..model.bodies.len() {
            let Some(dof) = self.free_rigid_dof(model, root) else {
                continue;
            };
            if self.sleep.as_ref().is_some_and(|sleep| sleep.dof_asleep(dof)) {
                continue;
            }
            let contains_root = |child: &crate::mjcf::Body| child.ancestors.first() == Some(&dof);
            let slots = dof..dof + 6;
            if model.integrator == Integrator::Discrete
                && (flex_roots.contains(&dof)
                    || self.discrete_coupled_dofs[slots.clone()].contains(&true)
                    || self.discrete_transmission_dofs[slots.clone()].contains(&true)
                    || (!super::uses_dense_jacobian(model)
                        && self.constraint_structural_columns.iter().any(|columns| {
                            columns.iter().any(|column| slots.contains(column))
                        }))
                    || self
                        .jacobian
                        .dense()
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
