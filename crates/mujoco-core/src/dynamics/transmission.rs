//! Actuator lengths and moments in generalized coordinates.

use nalgebra::DMatrix;

use super::{Data, Model, Vec3, read_quaternion};
use crate::{
    JointKind,
    mjcf::{Actuator, ActuatorTransmission, Joint},
};

fn joint_moment(actuator: &Actuator, joint: &Joint, parent: bool, qpos: &[f64]) -> [f64; 6] {
    let mut gear = actuator.gear;
    if parent {
        let offset = match joint.kind {
            JointKind::Ball => 0,
            JointKind::Free => 3,
            JointKind::Hinge | JointKind::Slide => return gear,
        };
        let rotation = read_quaternion(&qpos[joint.qpos + offset..]);
        let axis = Vec3::from_column_slice(&gear[offset..offset + 3]);
        gear[offset..offset + 3]
            .copy_from_slice(rotation.inverse_transform_vector(&axis).as_slice());
    }
    gear
}

#[derive(Default)]
pub(super) struct ActuatorKinematics {
    pub length: f64,
    moment: Vec<(usize, f64)>,
}

impl ActuatorKinematics {
    pub fn add_force(&self, row: &mut [f64], force: f64) {
        for &(dof, coefficient) in &self.moment {
            row[dof] += force * coefficient;
        }
    }

    pub fn velocity(&self, qvel: &[f64]) -> f64 {
        self.moment
            .iter()
            .map(|&(dof, coefficient)| qvel[dof] * coefficient)
            .sum()
    }

    pub fn add_metric(&self, metric: &mut DMatrix<f64>, coupled: &mut [bool], scale: f64) {
        for &(row, left) in &self.moment {
            coupled[row] |= left != 0.;
            for &(column, right) in &self.moment {
                metric[(row, column)] += scale * left * right;
            }
        }
    }

    pub fn add_damping(&self, factor: &mut DMatrix<f64>, parents: &[Option<usize>], damping: f64) {
        for &(row, left) in &self.moment {
            let mut parent = Some(row);
            while let Some(column) = parent {
                if let Ok(index) = self.moment.binary_search_by_key(&column, |&(id, _)| id) {
                    let value = damping * left * self.moment[index].1;
                    factor[(row, column)] += value;
                    if row != column {
                        factor[(column, row)] += value;
                    }
                }
                parent = parents[column];
            }
        }
    }
}

pub(super) fn wrap_setpoint(value: f64, reference: f64, period: f64) -> f64 {
    if period > 0. {
        value - period * ((value - reference) / period).round()
    } else {
        value
    }
}

impl Data {
    pub(super) fn update_actuator_transmissions(&mut self, model: &Model) {
        let mut states = std::mem::take(&mut self.actuator_kinematics);
        for actuator in &model.actuators {
            if matches!(actuator.transmission, ActuatorTransmission::Body(_)) {
                continue;
            }
            self.compute_actuator_transmission(model, actuator, &mut states[actuator.outputs()]);
        }
        self.actuator_kinematics = states;
    }

    pub(super) fn update_body_transmissions(&mut self, model: &Model) {
        for actuator in &model.actuators {
            let ActuatorTransmission::Body(body) = actuator.transmission else {
                continue;
            };
            let mut moment = Vec::new();
            let mut count = 0;
            for &pair in &self.contacts {
                let bodies = [model.geoms[pair.a].body, model.geoms[pair.b].body];
                if !bodies.contains(&body) {
                    continue;
                }
                let margin = model
                    .contacts
                    .overrides
                    .margin(pair.parameters(model).softness.margin);
                let in_gap = !pair.speculative && pair.contact.distance >= margin;
                if !in_gap
                    && (model.bodies[bodies[0]].weld == model.bodies[bodies[1]].weld
                        || bodies
                            .iter()
                            .all(|&body| model.bodies[body].ancestors.is_empty()))
                {
                    continue;
                }
                if count == 0 {
                    moment.resize(self.qvel.len(), 0.);
                }
                count += 1;
                for (id, sign) in bodies.into_iter().zip([1., -1.]) {
                    for &dof in &model.bodies[id].ancestors {
                        let velocity = self.jacobian_column(dof, pair.contact.point).0;
                        moment[dof] += sign * velocity.dot(&pair.contact.normal);
                    }
                }
            }
            let state = &mut self.actuator_kinematics[actuator.output_start];
            state.length = 0.;
            state.moment.clear();
            if count != 0 {
                // Both active contacts and contacts in the gap get an equal share of the force.
                state
                    .moment
                    .extend(moment.into_iter().enumerate().filter_map(|(dof, term)| {
                        (term != 0.).then_some((dof, term / f64::from(count)))
                    }));
            }
        }
    }

    pub(super) fn compute_actuator_transmission(
        &self,
        model: &Model,
        actuator: &Actuator,
        states: &mut [ActuatorKinematics],
    ) {
        for state in states.iter_mut() {
            state.moment.clear();
        }
        match actuator.transmission {
            ActuatorTransmission::BallOrientation(id) => {
                let joint = &model.joints[id];
                let axis = read_quaternion(&self.qpos[joint.qpos..]).scaled_axis();
                for (k, state) in states.iter_mut().enumerate() {
                    state.length = axis[k];
                    state.moment.push((joint.dof + k, 1.));
                }
                return;
            }
            ActuatorTransmission::SiteOrientation { site, reference } => {
                let tip = &self.site_poses[site];
                let frame = &self.site_poses[reference];
                let axis = (frame.rotation.inverse() * tip.rotation).scaled_axis();
                for (state, length) in states.iter_mut().zip(axis.iter()) {
                    state.length = *length;
                }
                let tip_chain = &model.bodies[model.sites[site].body].ancestors;
                let ref_chain = &model.bodies[model.sites[reference].body].ancestors;
                // Common ancestors rotate both sites together. Express the remaining
                // angular Jacobian in the end site's local frame.
                for (chain, other, sign) in
                    [(tip_chain, ref_chain, 1.), (ref_chain, tip_chain, -1.)]
                {
                    for &dof in chain {
                        if other.binary_search(&dof).is_ok() {
                            continue;
                        }
                        let (_, omega) = self.jacobian_column(dof, tip.translation.vector);
                        let moment = tip.rotation.inverse_transform_vector(&omega) * sign;
                        for (state, coefficient) in states.iter_mut().zip(moment.iter()) {
                            if *coefficient != 0. {
                                state.moment.push((dof, *coefficient));
                            }
                        }
                    }
                }
                for state in states {
                    state.moment.sort_unstable_by_key(|&(dof, _)| dof);
                }
                return;
            }
            _ => {}
        }
        let state = &mut states[0];
        state.length = match actuator.transmission {
            ActuatorTransmission::BallOrientation(_)
            | ActuatorTransmission::SiteOrientation { .. } => unreachable!(),
            ActuatorTransmission::Body(_) => 0.,
            ActuatorTransmission::Joint { id, parent } => {
                let joint = &model.joints[id];
                let gear = joint_moment(actuator, joint, parent, &self.qpos);
                state.moment.extend(joint.dofs().zip(gear));
                match joint.kind {
                    JointKind::Slide | JointKind::Hinge => actuator.gear[0] * self.qpos[joint.qpos],
                    JointKind::Ball => {
                        let axis = read_quaternion(&self.qpos[joint.qpos..]).scaled_axis();
                        axis.dot(&Vec3::from_column_slice(&gear[..3]))
                    }
                    JointKind::Free => 0.,
                }
            }
            ActuatorTransmission::Tendon(id) => {
                let tendon = &self.tendons[id];
                let ratio = actuator.gear[0];
                state.moment.extend(
                    tendon
                        .moment
                        .iter()
                        .enumerate()
                        .filter_map(|(dof, &moment)| {
                            (moment != 0.).then_some((dof, ratio * moment))
                        }),
                );
                ratio * tendon.length
            }
            ActuatorTransmission::Site { site, reference } => {
                let tip = &self.site_poses[site];
                let frame = reference.map_or(tip, |id| &self.site_poses[id]);
                let linear = Vec3::from_column_slice(&actuator.gear[..3]);
                let angular = Vec3::from_column_slice(&actuator.gear[3..]);
                let force = frame.rotation * linear;
                let torque = frame.rotation * angular;
                let project = |dof, site: usize| {
                    let (velocity, omega) =
                        self.jacobian_column(dof, self.site_poses[site].translation.vector);
                    velocity.dot(&force) + omega.dot(&torque)
                };
                let tip_chain = &model.bodies[model.sites[site].body].ancestors;
                let other_chain =
                    reference.map_or(&[][..], |id| &model.bodies[model.sites[id].body].ancestors);
                // MuJoCo clears the common chain for a relative site transmission.
                state.moment.extend(tip_chain.iter().filter_map(|&dof| {
                    other_chain
                        .binary_search(&dof)
                        .is_err()
                        .then(|| (dof, project(dof, site)))
                }));
                if let Some(id) = reference {
                    state.moment.extend(other_chain.iter().filter_map(|&dof| {
                        tip_chain
                            .binary_search(&dof)
                            .is_err()
                            .then(|| (dof, -project(dof, id)))
                    }));
                    let relative = frame.inverse() * tip;
                    relative.translation.vector.dot(&linear)
                        + relative.rotation.scaled_axis().dot(&angular)
                } else {
                    0.
                }
            }
            ActuatorTransmission::SliderCrank {
                crank,
                slider,
                length,
            } => {
                let crank_position = self.site_poses[crank].translation.vector;
                let slide_position = self.site_poses[slider].translation.vector;
                let axis = self.site_poses[slider].rotation * Vec3::z();
                let separation = crank_position - slide_position;
                let projection = axis.dot(&separation);
                let determinant =
                    projection * projection + length * length - separation.norm_squared();
                let (stroke, separation_gradient, axis_gradient) = if determinant > 0. {
                    let root = determinant.sqrt();
                    let scale = 1. - projection / root;
                    (
                        projection - root,
                        scale * axis + separation / root,
                        scale * separation,
                    )
                } else {
                    (projection, axis, separation)
                };
                let ratio = actuator.gear[0];
                let crank_chain = &model.bodies[model.sites[crank].body].ancestors;
                let slide_chain = &model.bodies[model.sites[slider].body].ancestors;
                let slider_projection = |dof| {
                    let (velocity, omega) = self.jacobian_column(dof, slide_position);
                    axis_gradient.dot(&omega.cross(&axis)) - separation_gradient.dot(&velocity)
                };
                state.moment.extend(crank_chain.iter().map(|&dof| {
                    let (velocity, _) = self.jacobian_column(dof, crank_position);
                    let slide = if slide_chain.binary_search(&dof).is_ok() {
                        slider_projection(dof)
                    } else {
                        0.
                    };
                    (dof, ratio * (separation_gradient.dot(&velocity) + slide))
                }));
                state.moment.extend(slide_chain.iter().filter_map(|&dof| {
                    crank_chain
                        .binary_search(&dof)
                        .is_err()
                        .then(|| (dof, ratio * slider_projection(dof)))
                }));
                ratio * stroke
            }
        };
        if matches!(
            actuator.transmission,
            ActuatorTransmission::Site { .. } | ActuatorTransmission::SliderCrank { .. }
        ) {
            state.moment.sort_unstable_by_key(|&(dof, _)| dof);
        }
    }
}

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
mod tests {
    use crate::{Assets, Model, native::Library};

    fn close(expected: &[f64], actual: &[f64]) {
        assert_eq!(expected.len(), actual.len());
        for (i, (&expected, &actual)) in expected.iter().zip(actual).enumerate() {
            assert!(
                (expected - actual).abs() < 1e-9,
                "entry {i}: native {expected} vs Rust {actual}"
            );
        }
    }

    #[test]
    fn adhesion_on_an_attached_urdf_body_matches_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let urdf = br#"<robot name="gripper">
            <link name="world"/>
            <link name="pad">
                <inertial><mass value="1"/><inertia ixx=".01" ixy="0" ixz="0" iyy=".01" iyz="0" izz=".01"/></inertial>
                <collision name="surface"><geometry><sphere radius=".05"/></geometry></collision>
            </link>
            <joint name="slide" type="prismatic">
                <parent link="world"/><child link="pad"/><axis xyz="0 0 1"/>
            </joint>
        </robot>"#;
        let xml = r#"<mujoco>
            <option gravity="0 0 0" timestep=".001"/>
            <asset><model file="gripper.urdf"/></asset>
            <worldbody>
                <geom type="plane" size="0 0 .1" gap=".02" condim="1"/>
                <frame pos="0 0 .05"><attach model="gripper" prefix="tool/"/></frame>
            </worldbody>
            <actuator><adhesion name="suction" body="tool/pad" ctrlrange="0 1" gain="10" forcerange="0 4"/></actuator>
            <sensor>
                <actuatorfrc actuator="suction"/>
                <actuatorvel actuator="suction"/>
                <actuatorpos actuator="suction"/>
            </sensor>
        </mujoco>"#;
        let assets = Assets::from([("gripper.urdf".into(), urdf.to_vec())]);
        let library = Library::open_installed().unwrap();
        let native = library
            .load_bundle("assembly.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_bytes("assembly.xml", xml.as_bytes(), &assets).unwrap();
        let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
        let imported = Model::from_bytes(
            "native.mjb",
            &native.to_hermetic_mjb().unwrap(),
            &Assets::new(),
        )
        .unwrap();
        for (native, rust) in [(&native, &rust), (&exported, &imported)] {
            for (position, velocity, ctrl) in [
                (0.08, 0.1, 0.7),
                (0.012, 0.1, 0.7),
                (-0.005, -0.06, 0.3),
                (0.009, 0.04, -0.2),
            ] {
                let mut native = native.make_data().unwrap();
                let mut rust = rust.make_data().unwrap();
                native.qpos_mut()[0] = position;
                rust.qpos_mut()[0] = position;
                native.qvel_mut()[0] = velocity;
                rust.qvel_mut()[0] = velocity;
                native.ctrl_mut()[0] = ctrl;
                rust.ctrl_mut()[0] = ctrl;
                native.forward();
                rust.forward().unwrap();
                close(native.qacc(), rust.qacc());
                close(native.actuator_force(), rust.actuator_force());
                close(native.sensordata(), rust.sensordata());
                if position == 0.012 {
                    close(&[-4.], native.qacc());
                    close(&[4., -0.1, 0.], native.sensordata());
                }
                for _ in 0..24 {
                    native.step();
                    rust.step().unwrap();
                    close(native.qpos(), rust.qpos());
                    close(native.qvel(), rust.qvel());
                    close(native.sensordata(), rust.sensordata());
                }
            }
        }
    }

    #[test]
    fn body_transmission_averages_contacts_and_ignores_child_geoms() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <compiler angle="degree" fusestatic="false"/>
            <option gravity="0 0 0"/>
            <default><geom gap=".02" condim="1"/></default>
            <worldbody>
                <geom name="floor" type="plane" size="0 0 .1"/>
                <geom name="wall" type="plane" size="0 0 .1" euler="0 90 0"/>
                <body name="pad" pos=".061 0 .061">
                    <joint type="slide" axis="1 0 0"/>
                    <joint type="slide" axis="0 0 1"/>
                    <inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>
                    <geom size=".05"/>
                    <body pos="0 0 .1"><geom size=".05" mass="0"/></body>
                </body>
            </worldbody>
            <actuator><general body="pad" gainprm="8" gear="3" ctrlrange="0 1"/></actuator>
        </mujoco>"#;
        let assets = Assets::new();
        let library = Library::open_installed().unwrap();
        let native = library
            .load_bundle("scene.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        native.ctrl_mut()[0] = 0.75;
        rust.ctrl_mut()[0] = 0.75;
        native.forward();
        rust.forward().unwrap();
        assert_eq!(native.contact_count(), 3);
        close(&[-3., -3.], native.qacc());
        close(native.qacc(), rust.qacc());
        close(native.actuator_force(), rust.actuator_force());
    }
}
