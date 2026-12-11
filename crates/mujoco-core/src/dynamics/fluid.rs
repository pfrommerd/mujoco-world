//! Body and geom fluid forces and the derivatives used by MuJoCo's implicit updates.

use nalgebra::{DMatrix, SMatrix, SVector};

use super::{Data, Integrator, Model, Pose, UnitQuaternion, Vec3};
use crate::mjcf::{FluidOptions, fluid_semiaxes};

mod ellipsoid;
use ellipsoid::Ellipsoid;

#[derive(Clone, Copy)]
struct FlowVelocity {
    linear: Vec3,
    angular: Vec3,
}

struct FluidFrame {
    point: Vec3,
    rotation: UnitQuaternion<f64>,
    velocity: FlowVelocity,
}

struct InertiaBox {
    viscous: [f64; 2],
    quadratic: [Vec3; 2],
}

impl InertiaBox {
    fn new(model: &Model, id: usize) -> Self {
        let body = &model.bodies[id];
        let basis = body.inertia.rotation.to_rotation_matrix();
        let moments =
            (basis.matrix().transpose() * body.inertia.tensor * basis.matrix()).diagonal();
        let widths = Vec3::from_fn(|i, _| {
            let transverse = moments[(i + 1) % 3] + moments[(i + 2) % 3];
            (6. * (transverse - moments[i]).max(1e-15) / body.inertia.mass).sqrt()
        });
        let diameter = (widths.x + widths.y + widths.z) / 3.;
        let viscosity = model.fluid.viscosity.max(0.);
        let density = model.fluid.density.max(0.);
        let linear_drag =
            Vec3::from_fn(|i, _| 0.5 * density * widths[(i + 1) % 3] * widths[(i + 2) % 3]);
        let angular_drag = Vec3::from_fn(|i, _| {
            density * widths[i] * (widths[(i + 1) % 3].powi(4) + widths[(i + 2) % 3].powi(4)) / 64.
        });
        Self {
            viscous: [
                3. * std::f64::consts::PI * diameter * viscosity,
                std::f64::consts::PI * diameter.powi(3) * viscosity,
            ],
            quadratic: [linear_drag, angular_drag],
        }
    }

    fn wrench(&self, velocity: FlowVelocity) -> FlowVelocity {
        let [linear, angular] = std::array::from_fn(|i| {
            let speed = [velocity.linear, velocity.angular][i];
            let coefficient = self.quadratic[i]
                .component_mul(&speed.abs())
                .add_scalar(self.viscous[i]);
            -coefficient.component_mul(&speed)
        });
        FlowVelocity { linear, angular }
    }

    fn derivative(&self, velocity: FlowVelocity) -> SMatrix<f64, 6, 6> {
        let [linear, angular] = std::array::from_fn(|i| {
            let speed = [velocity.linear, velocity.angular][i];
            (-2. * self.quadratic[i].component_mul(&speed.abs())).add_scalar(-self.viscous[i])
        });
        SMatrix::from_diagonal(&spatial_column(linear, angular))
    }
}

impl Data {
    pub(super) fn add_fluid_forces(&mut self, model: &Model) {
        if !fluid_enabled(model) {
            return;
        }
        for (id, body) in model.bodies.iter().enumerate().skip(1) {
            if body.ancestors.is_empty() || body.inertia.mass < 1e-15 {
                continue;
            }
            if self.fluid_geoms[id].is_empty() {
                let frame = self.inertia_frame(model, id);
                let wrench = InertiaBox::new(model, id).wrench(frame.velocity);
                self.project_fluid_wrench(&body.ancestors, &frame, wrench, 1.);
            } else {
                for index in 0..self.fluid_geoms[id].len() {
                    let geom = self.fluid_geoms[id][index];
                    let frame = self.fluid_frame(id, self.geom_poses[geom], model.fluid);
                    let (sample, interaction) = ellipsoid_sample(model, geom, frame.velocity);
                    self.project_fluid_wrench(
                        &body.ancestors,
                        &frame,
                        sample.wrench(),
                        interaction,
                    );
                }
            }
        }
    }

    pub(super) fn add_fluid_metric(
        &mut self,
        model: &Model,
        mut discrete: Option<&mut DMatrix<f64>>,
    ) {
        if !fluid_enabled(model) {
            return;
        }
        let drag_only = discrete.is_some();
        for (id, body) in model.bodies.iter().enumerate().skip(1) {
            if body.ancestors.is_empty() || body.inertia.mass < 1e-15 {
                continue;
            }
            if self.fluid_geoms[id].is_empty() {
                let frame = self.inertia_frame(model, id);
                let derivative = InertiaBox::new(model, id).derivative(frame.velocity);
                self.project_fluid_metric(
                    &body.ancestors,
                    &frame,
                    derivative,
                    -model.timestep,
                    discrete.as_deref_mut(),
                );
            } else {
                let symmetric = drag_only
                    || model.integrator == Integrator::ImplicitFast
                        && !self.belongs_to_free_rigid_subtree(model, id);
                for index in 0..self.fluid_geoms[id].len() {
                    let geom = self.fluid_geoms[id][index];
                    let frame = self.fluid_frame(id, self.geom_poses[geom], model.fluid);
                    let (sample, _) = ellipsoid_sample(model, geom, frame.velocity);
                    let mut derivative = sample.derivative(drag_only);
                    if symmetric {
                        derivative = 0.5 * (derivative + derivative.transpose());
                    }
                    self.project_fluid_metric(
                        &body.ancestors,
                        &frame,
                        derivative,
                        // MuJoCo treats the interaction coefficient as a gate for derivatives.
                        -model.timestep,
                        discrete.as_deref_mut(),
                    );
                }
            }
        }
    }

    fn project_fluid_wrench(
        &mut self,
        chain: &[usize],
        frame: &FluidFrame,
        wrench: FlowVelocity,
        scale: f64,
    ) {
        let force = frame.rotation * (scale * wrench.linear);
        let torque = frame.rotation * (scale * wrench.angular);
        for &row in chain {
            let (linear, angular) = self.jacobian_column(row, frame.point);
            let contribution = linear.dot(&force) + angular.dot(&torque);
            self.fluid_force[row] += contribution;
            self.passive[row] += contribution;
        }
    }

    fn project_fluid_metric(
        &mut self,
        chain: &[usize],
        frame: &FluidFrame,
        derivative: SMatrix<f64, 6, 6>,
        scale: f64,
        mut discrete: Option<&mut DMatrix<f64>>,
    ) {
        let inverse = frame.rotation.inverse();
        for &joint in chain {
            let (linear, angular) = self.jacobian_column(joint, frame.point);
            self.field[joint] = (inverse * linear, inverse * angular);
        }
        let derivative = scale * derivative;
        for &col in chain {
            let (v, w) = self.field[col];
            let projected = derivative * spatial_column(v, w);
            for &row in chain {
                let (v, w) = self.field[row];
                let update = spatial_column(v, w).dot(&projected);
                if let Some(metric) = discrete.as_deref_mut() {
                    metric[(row, col)] += update;
                }
                // The discrete tree factor also includes fluid drag for exact contact regularization.
                self.factor[(row, col)] += update;
            }
        }
    }

    fn inertia_frame(&self, model: &Model, id: usize) -> FluidFrame {
        let inertia = &model.bodies[id].inertia;
        let frame = self.body_poses[id] * Pose::from_parts(inertia.center.into(), inertia.rotation);
        self.fluid_frame(id, frame, model.fluid)
    }

    fn fluid_frame(&self, id: usize, pose: Pose, fluid: FluidOptions) -> FluidFrame {
        let point = pose.translation.vector;
        let motion = self.motion[id].translated(point - self.body_poses[id].translation.vector);
        FluidFrame {
            point,
            rotation: pose.rotation,
            velocity: FlowVelocity {
                linear: pose
                    .rotation
                    .inverse_transform_vector(&(motion.velocity - fluid.wind)),
                angular: pose.rotation.inverse_transform_vector(&motion.angular),
            },
        }
    }

    fn belongs_to_free_rigid_subtree(&self, model: &Model, mut id: usize) -> bool {
        while !model.bodies[model.bodies[id].parent].ancestors.is_empty() {
            id = model.bodies[id].parent;
        }
        self.free_rigid_dof(model, id).is_some()
    }
}

fn ellipsoid_sample(model: &Model, id: usize, velocity: FlowVelocity) -> (Ellipsoid, f64) {
    let geom = &model.geoms[id];
    let coefficients = geom.fluid.expect("fluid-enabled geom");
    (
        Ellipsoid::new(
            velocity,
            fluid_semiaxes(geom.shape, geom.size),
            coefficients,
            model.fluid,
        ),
        coefficients.interaction,
    )
}

fn spatial_column(linear: Vec3, angular: Vec3) -> SVector<f64, 6> {
    SVector::<f64, 6>::new(
        linear.x, linear.y, linear.z, angular.x, angular.y, angular.z,
    )
}

fn fluid_enabled(model: &Model) -> bool {
    (model.springs_enabled || model.dampers_enabled) && model.fluid.is_active()
}

pub(super) fn fluid_geoms(model: &Model) -> Vec<Vec<usize>> {
    if !model.fluid.is_active() {
        return Vec::new();
    }
    let mut by_body = vec![Vec::new(); model.bodies.len()];
    for (id, geom) in model.geoms.iter().enumerate() {
        if geom.fluid.is_some() {
            by_body[geom.body].push(id);
        }
    }
    for ids in &mut by_body {
        if !ids.iter().any(|&id| {
            model.geoms[id]
                .fluid
                .is_some_and(|fluid| fluid.interaction > 0.)
        }) {
            ids.clear();
        }
    }
    by_body
}
