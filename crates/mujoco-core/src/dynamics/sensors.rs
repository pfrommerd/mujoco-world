use nalgebra::{Translation3, UnitQuaternion};

use super::{Data, Model, Motion, Pose, Vec3, read_quaternion};
use crate::sensor::{Object, ObjectType, Sensor, SensorKind};

#[derive(Clone, Copy, Default)]
struct Momentum {
    mass: f64,
    first_moment: Vec3,
    linear: Vec3,
    angular_at_origin: Vec3,
}

impl Data {
    pub(super) fn update_sensors(&mut self, model: &Model) {
        use SensorKind::*;
        let subtrees = if model.sensors.iter().any(|sensor| {
            matches!(
                sensor.kind,
                SubtreeCom | SubtreeLinearVelocity | SubtreeAngularMomentum
            )
        }) {
            self.subtree_momentum(model)
        } else {
            Vec::new()
        };
        for sensor in &model.sensors {
            let id = sensor.object.id;
            let range = sensor.address..sensor.address + sensor.dimension();
            let mut value = [0.; 4];
            let result = &mut value[..sensor.dimension()];
            match sensor.kind {
                Clock => result[0] = self.time,
                JointPosition => result[0] = self.qpos[model.joints[id].qpos],
                JointVelocity => result[0] = self.qvel[model.joints[id].dof],
                JointActuatorForce => result[0] = self.joint_actuator_force[model.joints[id].dof],
                TendonPosition => result[0] = self.tendons[id].length,
                TendonVelocity => result[0] = self.tendons[id].speed,
                TendonActuatorForce => result[0] = self.tendons[id].actuator_force,
                ActuatorPosition => {
                    let actuator = &model.actuators[id];
                    result[0] =
                        actuator.gear * self.transmission_position(model, actuator.transmission);
                }
                ActuatorVelocity => {
                    let actuator = &model.actuators[id];
                    result[0] =
                        actuator.gear * self.transmission_velocity(model, actuator.transmission);
                }
                ActuatorForce => result[0] = self.actuator_force[id],
                BallQuaternion => {
                    let address = model.joints[id].qpos;
                    let orientation = read_quaternion(&self.qpos[address..address + 4]);
                    result.copy_from_slice(&quaternion(orientation));
                }
                BallAngularVelocity => {
                    let address = model.joints[id].dof;
                    result.copy_from_slice(&self.qvel[address..address + 3]);
                }
                JointLimitPosition | JointLimitVelocity | JointLimitForce => {
                    result[0] = self.limit_sample(sensor.kind, self.joint_limit_rows[id]);
                }
                TendonLimitPosition | TendonLimitVelocity | TendonLimitForce => {
                    result[0] = self.limit_sample(sensor.kind, self.tendons[id].limit_row);
                }
                SubtreeCom | SubtreeLinearVelocity | SubtreeAngularMomentum => {
                    let tree = subtrees[id];
                    let center = if tree.mass > 1e-15 {
                        tree.first_moment / tree.mass
                    } else {
                        self.body_poses[id].translation.vector
                    };
                    let vector = match sensor.kind {
                        SubtreeCom => center,
                        SubtreeLinearVelocity => tree.linear / tree.mass.max(1e-15),
                        _ => tree.angular_at_origin - center.cross(&tree.linear),
                    };
                    result.copy_from_slice(vector.as_slice());
                }
                _ => self.sample_frame(model, sensor, result),
            }
            if sensor.cutoff > 0. && sensor.kind.metadata().datatype == 0 {
                for value in result.iter_mut() {
                    *value = value.clamp(-sensor.cutoff, sensor.cutoff);
                }
            }
            self.sensordata[range].copy_from_slice(result);
        }
    }

    fn sample_frame(&self, model: &Model, sensor: &Sensor, output: &mut [f64]) {
        use SensorKind::*;
        let (body, pose) = self.object_pose(model, sensor.object);
        let reference = sensor
            .reference
            .map(|object| self.object_pose(model, object));
        let offset = pose.translation.vector;
        let matrix = reference.map_or(pose, |(_, reference)| reference.inverse() * pose);
        let motion = || self.motion_at(body, offset);
        let vector = match sensor.kind {
            FramePosition => matrix.translation.vector,
            FrameQuaternion => {
                output.copy_from_slice(&quaternion(matrix.rotation));
                return;
            }
            FrameXAxis => matrix.rotation * Vec3::x(),
            FrameYAxis => matrix.rotation * Vec3::y(),
            FrameZAxis => matrix.rotation * Vec3::z(),
            Magnetometer => pose.rotation.inverse() * model.magnetic,
            Velocimeter => pose.rotation.inverse() * motion().velocity,
            Gyro => pose.rotation.inverse() * motion().angular,
            FrameLinearVelocity => {
                let velocity = motion().velocity;
                if let Some((body, reference)) = reference {
                    let origin = reference.translation.vector;
                    let reference_motion = self.motion_at(body, origin);
                    reference.rotation.inverse()
                        * (velocity
                            - reference_motion.velocity
                            - reference_motion.angular.cross(&(offset - origin)))
                } else {
                    velocity
                }
            }
            FrameAngularVelocity => {
                let angular = motion().angular;
                if let Some((body, reference)) = reference {
                    reference.rotation.inverse() * (angular - self.motion[body].angular)
                } else {
                    angular
                }
            }
            Accelerometer | FrameLinearAcceleration | FrameAngularAcceleration => {
                let mut motion = motion();
                for &dof in &model.bodies[body].ancestors {
                    let (linear, angular) = self.jacobian_column(dof, offset);
                    motion.acceleration += linear * self.qacc[dof];
                    motion.alpha += angular * self.qacc[dof];
                }
                match sensor.kind {
                    Accelerometer => {
                        pose.rotation.inverse() * (motion.acceleration - model.gravity)
                    }
                    FrameLinearAcceleration => motion.acceleration - model.gravity,
                    _ => motion.alpha,
                }
            }
            _ => unreachable!(),
        };
        output.copy_from_slice(vector.as_slice());
    }

    fn object_pose(&self, model: &Model, object: Object) -> (usize, Pose) {
        use ObjectType::*;
        let id = object.id;
        match object.kind {
            XBody => (id, self.body_poses[id]),
            Body => {
                let inertia = &model.bodies[id].inertia;
                (
                    id,
                    self.body_poses[id]
                        * Pose::from_parts(Translation3::from(inertia.center), inertia.rotation),
                )
            }
            Geom => (model.geoms[id].body, self.geom_poses[id]),
            Site => (model.sites[id].body, self.site_poses[id]),
            Camera => (
                model.cameras[id].body,
                model.camera_pose(&self.body_poses, id),
            ),
            _ => unreachable!(),
        }
    }

    fn motion_at(&self, body: usize, point: Vec3) -> Motion {
        self.motion[body].translated(point - self.body_poses[body].translation.vector)
    }

    fn subtree_momentum(&self, model: &Model) -> Vec<Momentum> {
        let mut sums = vec![Momentum::default(); model.bodies.len()];
        // Use moments about the world origin so each child subtree can be added
        // to its parent's totals without translating the accumulated sums.
        for (id, body) in model.bodies.iter().enumerate().skip(1).rev() {
            let pose = self.body_poses[id];
            let center = pose.transform_point(&body.inertia.center.into()).coords;
            let motion = self.motion_at(id, center);
            let local_angular = pose.rotation.inverse() * motion.angular;
            let angular = pose.rotation * (body.inertia.tensor * local_angular);
            let linear = body.inertia.mass * motion.velocity;
            sums[id].mass += body.inertia.mass;
            sums[id].first_moment += body.inertia.mass * center;
            sums[id].linear += linear;
            sums[id].angular_at_origin += angular + center.cross(&linear);
            let child = sums[id];
            let parent = &mut sums[body.parent];
            parent.mass += child.mass;
            parent.first_moment += child.first_moment;
            parent.linear += child.linear;
            parent.angular_at_origin += child.angular_at_origin;
        }
        sums
    }
}

fn quaternion(orientation: UnitQuaternion<f64>) -> [f64; 4] {
    let q = orientation.quaternion();
    [q.w, q.i, q.j, q.k]
}
