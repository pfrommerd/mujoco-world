use nalgebra::DMatrix;

use super::passive::{force_slope, joint_spring_components};
use super::{Data, JointKind, Model, Solver, Vec3, dot};

impl Model {
    pub(super) fn uses_interpolated_stretch(&self) -> bool {
        self.flexes.iter().any(|flex| {
            flex.grid
                .as_ref()
                .is_some_and(|grid| !grid.rigid && grid.has_stretch())
                && (self.springs_enabled || (self.dampers_enabled && flex.elasticity.damping > 0.))
        })
    }
}

impl Data {
    pub(super) fn add_passive_flex_contact(
        &mut self,
        model: &Model,
        sides: [&[(usize, f64)]; 2],
        distance: f64,
    ) {
        let Some(metric) = &mut self.discrete_metric else {
            return;
        };
        let mass = sides
            .into_iter()
            .flatten()
            .filter_map(|&(body, _)| {
                let weld = &model.bodies[model.bodies[body].weld];
                let joints = &model.joints[weld.joints.clone()];
                let start = joints.first()?.dof;
                let end = joints.last()?.dofs().end;
                (end - start == 3).then_some(self.mass[(start, start)])
            })
            .filter(|&mass| mass > 0.)
            .reduce(f64::min);
        let Some(mass) = mass else {
            return;
        };
        // The contact force activates at zero separation. Every detected passive
        // contact also contributes a rank-one term to the discrete inertia.
        let stiffness = 5e7 * mass;
        let scale = model.timestep.powi(2) * stiffness;
        let force = -stiffness * distance.min(0.);
        let effective_force = force - model.timestep * stiffness * dot(&self.joint_row, &self.qvel);
        let entries = || {
            self.joint_row
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, value)| value != 0.)
        };
        for (i, value) in entries() {
            self.passive[i] += force * value;
            self.smooth_force[i] += effective_force * value;
            self.discrete_coupled_dofs[i] = true;
            for (j, column) in entries() {
                metric[(i, j)] += scale * value * column;
            }
        }
    }

    /// Assemble the Newton solve metric and its tree-structured backbone.
    pub(super) fn build_discrete_metric(&mut self, model: &Model, metric: &mut DMatrix<f64>) {
        let dt = model.timestep;
        self.discrete_coupled_dofs.fill(false);
        metric.copy_from(&self.mass);
        if model.dampers_enabled {
            for (dof, &damping) in self.dof_damping.iter().enumerate() {
                metric[(dof, dof)] += dt * force_slope(damping, self.qvel[dof].abs()).max(0.);
            }
        }
        for joint in &model.joints {
            if model.springs_enabled && joint.stiffness != [0.; 3] {
                joint_spring_components(
                    model,
                    &self.qpos,
                    &self.plastic,
                    joint,
                    |start, displacement, coordinate| {
                        let stiffness = dt * force_slope(joint.stiffness, coordinate).max(0.);
                        for dof in start..start + displacement.len() {
                            metric[(dof, dof)] += dt * stiffness;
                            self.smooth_force[dof] -= stiffness * self.qvel[dof];
                        }
                    },
                );
            }
        }
        if model.solver != Solver::ProjectedGaussSeidel {
            self.add_discrete_tendon_terms(model, metric);
        }
        self.add_discrete_actuator_terms(model, metric);
        self.add_fluid_metric(model, Some(metric));
        // The full Newton metric includes outer products of tendon and actuator
        // moments. Only their diagonals contribute to the Delassus approximation.
        for dof in 0..self.qvel.len() {
            let diagonal = metric[(dof, dof)];
            self.factor[(dof, dof)] = diagonal;
            self.discrete_diagonal[dof] = diagonal;
            self.discrete_backbone_diagonal[dof] = diagonal;
        }
        self.add_discrete_flex_terms(model, metric);
        // The backbone used by the smooth PCG solve and exact Delassus
        // diagonal includes flex stiffness on standalone translation triples.
        for body in &model.bodies {
            let [first, _, last] = body.ancestors.as_slice() else {
                continue;
            };
            if self.dof_roots[*first] != *first || self.dof_roots.get(*last + 1) == Some(first) {
                continue;
            }
            let joints = &model.joints[body.joints.clone()];
            let world_sliders = joints.len() == 3
                && joints
                    .iter()
                    .zip([Vec3::x(), Vec3::y(), Vec3::z()])
                    .all(|(joint, axis)| {
                        joint.kind == JointKind::Slide && (*joint.axis - axis).abs().max() <= 1e-15
                    });
            if body.simple == 2 || world_sliders {
                for dof in *first..=*last {
                    self.factor[(dof, dof)] = metric[(dof, dof)];
                    self.discrete_backbone_diagonal[dof] = metric[(dof, dof)];
                }
            }
        }
    }

    fn add_discrete_actuator_terms(&mut self, model: &Model, metric: &mut DMatrix<f64>) {
        let dt = model.timestep;
        for (id, actuator) in model.actuators.iter().enumerate() {
            if actuator.instance.is_some() {
                continue;
            }
            if model.solver == Solver::ProjectedGaussSeidel
                || !model.actuation_enabled
                || model.disables_actuator(actuator)
                || self.actuator_asleep(id)
            {
                continue;
            }
            let (velocity, position) = self.actuator_derivatives(model, id);
            let damping = (-velocity).max(0.);
            let stiffness = (-position).max(0.);
            let scale = dt * (damping + dt * stiffness);
            if scale == 0. {
                continue;
            }
            for output in actuator.outputs() {
                let moment = &self.actuator_kinematics[output];
                let speed = moment.velocity(&self.qvel);
                moment.add_force(&mut self.smooth_force, -dt * stiffness * speed);
                moment.add_metric(metric, &mut self.discrete_coupled_dofs, scale);
            }
        }
    }
}
