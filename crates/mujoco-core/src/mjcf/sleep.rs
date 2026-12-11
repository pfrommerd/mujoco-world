use super::{ActuatorTransmission, JointKind, Model, Pose};
use nalgebra::Point3;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub(crate) enum SleepPolicy {
    Auto = 0,
    AutoNever = 1,
    AutoAllowed = 2,
    Never = 3,
    Allowed = 4,
    Init = 5,
}

impl SleepPolicy {
    pub(super) fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.unwrap_or("auto") {
            "auto" => Ok(Self::Auto),
            "never" => Ok(Self::Never),
            "allowed" => Ok(Self::Allowed),
            "init" => Ok(Self::Init),
            value => Err(format!("Invalid MJCF sleep policy {value:?}")),
        }
    }

    pub(crate) fn from_code(value: i32) -> Result<Self, String> {
        match value {
            0 => Ok(Self::Auto),
            1 => Ok(Self::AutoNever),
            2 => Ok(Self::AutoAllowed),
            3 => Ok(Self::Never),
            4 => Ok(Self::Allowed),
            5 => Ok(Self::Init),
            _ => Err(format!("Invalid MJB sleep policy {value}")),
        }
    }
}

impl Model {
    pub(crate) fn actuator_sleep_targets(
        &self,
        transmission: ActuatorTransmission,
        tendon_dofs: &[Vec<usize>],
    ) -> (Vec<usize>, bool) {
        let sites = match transmission {
            ActuatorTransmission::Joint { id, .. } | ActuatorTransmission::BallOrientation(id) => {
                return (vec![self.joints[id].dof], false);
            }
            ActuatorTransmission::Tendon(id) => return (tendon_dofs[id].clone(), false),
            ActuatorTransmission::Body(id) => {
                let body = &self.bodies[id];
                return (
                    body.ancestors.first().copied().into_iter().collect(),
                    self.bodies[body.weld].mocap_id.is_some(),
                );
            }
            ActuatorTransmission::Site { site, reference } => [Some(site), reference],
            ActuatorTransmission::SiteOrientation { site, reference } => {
                [Some(site), Some(reference)]
            }
            ActuatorTransmission::SliderCrank { crank, slider, .. } => [Some(crank), Some(slider)],
        };
        let mut dofs = Vec::new();
        let mut mocap = false;
        for site in sites.into_iter().flatten() {
            let body = &self.bodies[self.sites[site].body];
            dofs.extend(body.ancestors.first().copied());
            mocap |= self.bodies[body.weld].mocap_id.is_some();
        }
        (dofs, mocap)
    }

    pub(super) fn compile_sleep(&mut self) -> Result<(), String> {
        let mut roots = vec![0; self.nv];
        let mut root_bodies = vec![0; self.nv];
        for (id, body) in self.bodies.iter().enumerate() {
            if let Some(&root) = body.ancestors.first() {
                let parent = &self.bodies[body.parent];
                if parent.ancestors.is_empty() {
                    root_bodies[root] = id;
                }
                for dof in body.ancestors[parent.ancestors.len()..].iter().copied() {
                    roots[dof] = root;
                }
            }
        }
        let body_root = |body: usize| self.bodies[body].ancestors.first().copied();
        let tendon_dofs: Vec<_> = self
            .tendons
            .iter()
            .map(|tendon| tendon.path.columns(self))
            .collect();
        let mut auto_never = vec![false; self.nv];
        let mut tendon_damping = vec![false; self.tendons.len()];
        for actuator in &self.actuators {
            let (dofs, _) = self.actuator_sleep_targets(actuator.transmission, &tendon_dofs);
            for dof in dofs {
                auto_never[roots[dof]] = true;
            }
            if let ActuatorTransmission::Tendon(id) = actuator.transmission {
                tendon_damping[id] |= actuator.has_passive_properties();
            }
        }
        for (id, dofs) in tendon_dofs.iter().enumerate() {
            let mut trees = dofs.iter().map(|&dof| roots[dof]).collect::<Vec<_>>();
            trees.dedup();
            let tendon = &self.tendons[id];
            if trees.len() < 2
                || (trees.len() == 2
                    && !tendon_damping[id]
                    && tendon.stiffness == [0.; 3]
                    && tendon.damping == [0.; 3])
            {
                continue;
            }
            for root in trees {
                auto_never[root] = true;
                if matches!(
                    self.bodies[root_bodies[root]].sleep,
                    SleepPolicy::Init | SleepPolicy::Allowed
                ) {
                    return Err(format!(
                        "MJCF tendon {id} does not allow its coupled trees to sleep"
                    ));
                }
            }
        }
        for (id, flex) in self.flexes.iter().enumerate() {
            if self.flex_has_sleep_constraint(id) || flex.has_metric_terms() {
                continue;
            }
            for root in flex.attachment_bodies().filter_map(body_root).chain(
                flex.twist_joints()
                    .map(|joint| roots[self.joints[joint].dof]),
            ) {
                auto_never[root] = true;
            }
        }
        for (root, &body) in root_bodies.iter().enumerate() {
            if body != 0 && self.bodies[body].sleep == SleepPolicy::Auto {
                self.bodies[body].sleep = if auto_never[root] {
                    SleepPolicy::AutoNever
                } else {
                    SleepPolicy::AutoAllowed
                };
            }
        }
        self.dof_lengths = self.reference_dof_lengths();
        Ok(())
    }

    pub(crate) fn flex_has_sleep_constraint(&self, id: usize) -> bool {
        self.has_flex_equality(id)
            || self.flexes[id]
                .grid
                .as_ref()
                .is_some_and(|grid| grid.strain)
    }

    fn reference_dof_lengths(&self) -> Vec<f64> {
        let mut world = vec![Pose::identity(); self.bodies.len()];
        let mut center = vec![nalgebra::Vector3::zeros(); self.bodies.len()];
        let mut extent = vec![1e-5_f64; self.bodies.len()];
        for (id, body) in self.bodies.iter().enumerate().skip(1) {
            world[id] = world[body.parent] * body.pose;
            center[id] = (world[id] * Point3::from(body.inertia.center)).coords;
            for joint in &self.joints[body.joints.clone()] {
                let anchor = (world[id] * Point3::from(joint.pos)).coords;
                extent[id] = extent[id].max((center[id] - anchor).norm());
                extent[body.parent] =
                    extent[body.parent].max((center[body.parent] - anchor).norm());
            }
        }
        for geom in &self.geoms {
            let radius = self.geom_radius(geom);
            if radius > 0. {
                let id = geom.body;
                extent[id] = extent[id].max(
                    radius + (geom.pose.translation.vector - self.bodies[id].inertia.center).norm(),
                );
            }
        }
        let rotational: Vec<bool> = self
            .bodies
            .iter()
            .map(|body| {
                self.joints[body.joints.clone()]
                    .iter()
                    .any(|joint| joint.kind != JointKind::Slide)
            })
            .collect();
        for flex in &self.flexes {
            if let Some(grid) = &flex.grid {
                for &(body, _) in grid.nodes.iter().filter(|node| rotational[node.0]) {
                    for &(other, _) in &grid.nodes {
                        let length = (world[body].translation.vector
                            - world[other].translation.vector)
                            .norm();
                        extent[body] = extent[body].max(length);
                    }
                }
                continue;
            }
            for element in flex.elements.chunks_exact(flex.info.dimension as usize + 1) {
                for (index, &a) in element.iter().enumerate() {
                    let (body, local) = flex.vertices[a];
                    let point = world[body] * Point3::from(local);
                    for &b in &element[..index] {
                        let (other, local) = flex.vertices[b];
                        if !rotational[body] && !rotational[other] {
                            continue;
                        }
                        let length = (point - world[other] * Point3::from(local)).norm();
                        extent[body] = extent[body].max(length);
                        extent[other] = extent[other].max(length);
                    }
                }
            }
        }
        let mut lengths = vec![1.; self.nv];
        for (id, body) in self.bodies.iter().enumerate() {
            for joint in &self.joints[body.joints.clone()] {
                let start = match joint.kind {
                    JointKind::Slide => continue,
                    JointKind::Free => joint.dof + 3,
                    JointKind::Ball | JointKind::Hinge => joint.dof,
                };
                lengths[start..joint.dofs().end].fill(extent[id]);
            }
        }
        lengths
    }
}
