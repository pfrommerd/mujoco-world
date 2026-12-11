use nalgebra::{SMatrix, SVector};

use super::{FlowVelocity, Vec3};
use crate::mjcf::{FluidOptions, GeomFluid};

const EPSILON: f64 = 1e-15;
const PI: f64 = std::f64::consts::PI;

pub(super) struct Ellipsoid {
    velocity: FlowVelocity,
    mass: Vec3,
    inertia: Vec3,
    angular_weight: Vec3,
    angular_viscosity: f64,
    linear_viscosity: f64,
    linear_quadratic: f64,
    drag_area_scale: f64,
    lift_area_scale: f64,
    magnus: f64,
    density: f64,
    speed: f64,
    direction: Vec3,
    axis_weights: Vec3,
    projection: f64,
    normal: Vec3,
    normal_squared: f64,
    area: f64,
    lift: f64,
}

impl Ellipsoid {
    pub(super) fn new(
        velocity: FlowVelocity,
        axes: Vec3,
        geom: GeomFluid,
        fluid: FluidOptions,
    ) -> Self {
        let [blunt, slender, rotational, kutta, magnus] = geom.coefficients;
        let maximum = axes.max();
        let minimum = axes.min();
        let sum = axes.x + axes.y + axes.z;
        let middle = sum - maximum - minimum;
        let area_scale = PI * maximum.powi(2);
        let volume = 4. / 3. * PI * axes.x * axes.y * axes.z;
        let max_area = PI * maximum * middle;
        let moment_scale = 8. / 15. * PI;
        let max_moment = moment_scale * middle * maximum.powi(4);
        let angular_weight = Vec3::from_fn(|i, _| {
            let transverse = axes[(i + 1) % 3].max(axes[(i + 2) % 3]);
            let moment = moment_scale * axes[i] * transverse.powi(4);
            rotational * moment + slender * (max_moment - moment)
        });

        let speed = velocity.linear.norm();
        let direction = if speed > EPSILON {
            velocity.linear / speed
        } else {
            Vec3::zeros()
        };
        let normalized = if maximum > EPSILON {
            axes / maximum
        } else {
            Vec3::zeros()
        };
        let raw = Vec3::from_fn(|i, _| (normalized[(i + 1) % 3] * normalized[(i + 2) % 3]).powi(2));
        let projection = raw.dot(&direction.component_mul(&direction));
        let axis_weights = if projection > EPSILON {
            raw / projection
        } else {
            Vec3::zeros()
        };
        let normal = axis_weights.component_mul(&direction);
        let normal_squared = normal.norm_squared();
        let area = area_scale * (projection * normal_squared).sqrt();
        let lift_area_scale = fluid.density * kutta;
        let lift = if normal_squared > EPSILON {
            lift_area_scale * area / normal_squared
        } else {
            0.
        };
        let diameter = 2. / 3. * sum;
        let linear_quadratic = fluid.density * (blunt * area + slender * (max_area - area));
        Self {
            velocity,
            mass: fluid.density * geom.added_mass,
            inertia: fluid.density * geom.added_inertia,
            angular_weight,
            angular_viscosity: PI * diameter.powi(3) * fluid.viscosity,
            linear_viscosity: 3. * PI * diameter * fluid.viscosity,
            linear_quadratic,
            drag_area_scale: fluid.density * (blunt - slender),
            lift_area_scale,
            magnus: magnus * fluid.density * volume,
            density: fluid.density,
            speed,
            direction,
            axis_weights,
            projection,
            normal,
            normal_squared,
            area,
            lift,
        }
    }

    pub(super) fn wrench(&self) -> FlowVelocity {
        let FlowVelocity {
            linear: v,
            angular: w,
        } = self.velocity;
        let linear_momentum = self.mass.component_mul(&v);
        let angular_momentum = self.inertia.component_mul(&w);
        let circulation = self.lift * self.normal.cross(&v);
        let linear_drag = self.linear_viscosity + self.linear_quadratic * self.speed;
        let angular_drag =
            self.angular_viscosity + self.density * self.angular_weight.component_mul(&w).norm();
        FlowVelocity {
            linear: linear_momentum.cross(&w) + self.magnus * w.cross(&v) + circulation.cross(&v)
                - linear_drag * v,
            angular: linear_momentum.cross(&v) + angular_momentum.cross(&w) - angular_drag * w,
        }
    }

    pub(super) fn derivative(&self, drag_only: bool) -> SMatrix<f64, 6, 6> {
        let FlowVelocity {
            linear: v,
            angular: w,
        } = self.velocity;
        let linear_momentum = self.mass.component_mul(&v);
        let angular_momentum = self.inertia.component_mul(&w);
        let viscous_momentum = self.angular_weight.component_mul(&w);
        let viscous_speed_squared = viscous_momentum.norm_squared();
        let angular_scale = self.density / viscous_speed_squared.sqrt().max(EPSILON);
        let angular_drag = self.angular_viscosity + angular_scale * viscous_speed_squared;
        let linear_drag = self.linear_viscosity
            + self.linear_quadratic * self.speed * self.direction.norm_squared();
        let circulation = self.lift * self.normal.cross(&v);
        SMatrix::from_columns(&std::array::from_fn::<_, 6, _>(|i| {
            let dv = if i < 3 {
                Vec3::ith(i, 1.)
            } else {
                Vec3::zeros()
            };
            let dw = if i >= 3 {
                Vec3::ith(i - 3, 1.)
            } else {
                Vec3::zeros()
            };
            let speed_derivative = self.direction.dot(&dv);
            let (normal_derivative, area_derivative, lift_derivative) =
                self.projection_derivative(dv, speed_derivative);
            let linear_drag_derivative = self.linear_quadratic * speed_derivative
                + self.speed * self.drag_area_scale * area_derivative;
            let angular_drag_derivative =
                angular_scale * viscous_momentum.dot(&self.angular_weight.component_mul(&dw));
            let mut force = -linear_drag * dv - linear_drag_derivative * v;
            let mut torque = -angular_drag * dw - angular_drag_derivative * w;
            if !drag_only {
                let d_linear_momentum = self.mass.component_mul(&dv);
                let d_angular_momentum = self.inertia.component_mul(&dw);
                let d_circulation = lift_derivative * self.normal.cross(&v)
                    + self.lift * (normal_derivative.cross(&v) + self.normal.cross(&dv));
                force += d_linear_momentum.cross(&w)
                    + linear_momentum.cross(&dw)
                    + self.magnus * (dw.cross(&v) + w.cross(&dv))
                    + d_circulation.cross(&v)
                    + circulation.cross(&dv);
                torque += d_linear_momentum.cross(&v)
                    + linear_momentum.cross(&dv)
                    + d_angular_momentum.cross(&w)
                    + angular_momentum.cross(&dw);
            }
            SVector::<f64, 6>::new(force.x, force.y, force.z, torque.x, torque.y, torque.z)
        }))
    }

    fn projection_derivative(&self, dv: Vec3, speed_derivative: f64) -> (Vec3, f64, f64) {
        if self.speed <= EPSILON || self.projection <= EPSILON || self.normal_squared <= EPSILON {
            return (Vec3::zeros(), 0., 0.);
        }
        let direction_derivative = (dv - speed_derivative * self.direction) / self.speed;
        let relative_projection_derivative = 2. * self.normal.dot(&direction_derivative);
        let normal_derivative = self.axis_weights.component_mul(&direction_derivative)
            - relative_projection_derivative * self.normal;
        let normal_squared_derivative = 2. * self.normal.dot(&normal_derivative);
        let area_derivative = 0.5
            * self.area
            * (relative_projection_derivative + normal_squared_derivative / self.normal_squared);
        let lift_derivative = (self.lift_area_scale * area_derivative
            - self.lift * normal_squared_derivative)
            / self.normal_squared;
        (normal_derivative, area_derivative, lift_derivative)
    }
}
