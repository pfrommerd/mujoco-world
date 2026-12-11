use nalgebra::{Translation3, UnitQuaternion};

use super::{Data, Model, Motion, Pose, Vec3, read_quaternion};
use crate::sensor::{Object, ObjectType, Sensor, SensorKind};
use crate::{SensorStage, UserSensorContext, user_sensor::UserSensorCallback};

mod contact;
mod geometry;
pub(super) use contact::mesh_filter_planes;
mod rangefinder;
pub(super) use rangefinder::segment_hits_geom;
mod sleep;
mod tactile;
mod touch;
mod wrench;
pub(super) use touch::{ContactFriction, ContactLoad, ContactObject, contact_tangent};
pub(super) use wrench::{EqualityLoad, WrenchRows};

#[derive(Clone, Copy, Default)]
struct Momentum {
    mass: f64,
    first_moment: Vec3,
    linear: Vec3,
    angular_at_origin: Vec3,
}

struct SensorContext {
    subtrees: Vec<Momentum>,
    wrenches: Vec<wrench::Wrench>,
    potential_energy: Option<f64>,
    kinetic_energy: Option<f64>,
}

use super::history::History;

pub(super) struct SensorHistory {
    pub(super) buffer: History,
    pending: Vec<f64>,
}

impl SensorHistory {
    pub(super) fn new(sensor: &Sensor, timestep: f64) -> Option<Self> {
        if sensor.sampling.samples <= 0 {
            return None;
        }
        let pending = vec![0.; sensor.dimension()];
        Some(Self {
            buffer: History::new(sensor.sampling, timestep, &pending, -timestep)?,
            pending,
        })
    }
}

impl Data {
    pub(super) fn update_sensors(
        &mut self,
        model: &Model,
        previous_kinetic: f64,
        cached_kinetic: Option<f64>,
        first_stage: SensorStage,
        last_stage: SensorStage,
        has_user_callback: bool,
    ) -> Result<(), String> {
        let in_stage = |sensor: &Sensor| {
            (first_stage == SensorStage::Position || sensor.stage() >= first_stage as i32)
                && sensor.stage() <= last_stage as i32
        };
        let context = self.sensor_context(
            model,
            model
                .sensors
                .iter()
                .enumerate()
                .filter(|(id, sensor)| {
                    in_stage(sensor)
                        && !self.sensor_asleep(model, sensor)
                        && self.sensor_history_read(*id, sensor).is_none()
                })
                .map(|(_, sensor)| sensor),
            // The position-stage sensor runs before MuJoCo clears the velocity cache.
            [
                model.energy_enabled.then_some(self.energy[0]),
                cached_kinetic,
            ],
        );
        let mut readings = std::mem::take(&mut self.sensordata);
        for (id, sensor) in model.sensors.iter().enumerate() {
            if !in_stage(sensor) || self.sensor_asleep(model, sensor) {
                continue;
            }
            let output = &mut readings[sensor.address..sensor.address + sensor.dimension()];
            if sensor.kind == SensorKind::User {
                if sensor.stage() != 0 && !has_user_callback {
                    output.fill(0.);
                }
            } else if let Some(history) = self.sensor_history_read(id, sensor) {
                history.buffer.read(sensor.sampling, self.time, output);
            } else if let Err(error) = self.compute_sensor(model, sensor, &context, output) {
                self.sensordata = readings;
                return Err(error);
            }
        }
        self.sensordata = readings;
        // With energy disabled, MuJoCo retains the sensor measurements in mjData.energy
        // only if it computed potential energy during the position stage.
        if !model.energy_enabled
            && let Some(potential) = context.potential_energy
        {
            self.energy = [
                potential,
                context.kinetic_energy.unwrap_or(previous_kinetic),
            ];
        }
        Ok(())
    }

    pub(super) fn update_user_sensors(
        &mut self,
        model: &Model,
        callback: &mut UserSensorCallback,
        stages: &[SensorStage],
    ) {
        let attachment = |object: Object| {
            (object.kind != ObjectType::Unknown).then_some((object.kind, object.id))
        };
        for &stage in stages {
            for (sensor_id, sensor) in model.sensors.iter().enumerate().filter(|(_, sensor)| {
                sensor.kind == SensorKind::User && sensor.stage() == stage as i32
            }) {
                let output =
                    &mut self.sensordata[sensor.address..sensor.address + sensor.dimension()];
                output.fill(0.);
                callback.evaluate(
                    UserSensorContext {
                        sensor_id,
                        stage,
                        object: attachment(sensor.object),
                        reference: sensor.reference.and_then(attachment),
                        time: self.time,
                        qpos: &self.qpos,
                        qvel: &self.qvel,
                        qacc: (stage == SensorStage::Acceleration).then_some(self.qacc.as_slice()),
                        ctrl: &self.ctrl,
                    },
                    output,
                );
                apply_cutoff(sensor, output);
            }
        }
    }

    fn sensor_history_read(&self, id: usize, sensor: &Sensor) -> Option<&SensorHistory> {
        self.sensor_history.get(id)?.as_ref().filter(|history| {
            sensor.sampling.delay > 0. || !history.buffer.due(sensor.sampling, self.time)
        })
    }

    pub(super) fn prepare_sensor_history(&mut self, model: &Model) -> Result<(), String> {
        if self.sensor_history.is_empty() {
            return Ok(());
        }
        let context = self.sensor_context(
            model,
            model
                .sensors
                .iter()
                .zip(&self.sensor_history)
                .filter(|(sensor, history)| {
                    sensor.sampling.delay > 0.
                        && history
                            .as_ref()
                            .is_some_and(|history| history.buffer.due(sensor.sampling, self.time))
                })
                .map(|(sensor, _)| sensor),
            self.energy
                .map(|value| model.energy_enabled.then_some(value)),
        );
        for (id, sensor) in model.sensors.iter().enumerate() {
            let Some(history) = &mut self.sensor_history[id] else {
                continue;
            };
            if !history.buffer.due(sensor.sampling, self.time) {
                continue;
            }
            if sensor.sampling.delay > 0. {
                let mut pending = std::mem::take(&mut history.pending);
                let result = self.compute_sensor(model, sensor, &context, &mut pending);
                self.sensor_history[id].as_mut().unwrap().pending = pending;
                result?;
            } else {
                history.pending.copy_from_slice(
                    &self.sensordata[sensor.address..sensor.address + sensor.dimension()],
                );
            }
        }
        if let Some(value) = context.potential_energy {
            self.energy[0] = value;
        }
        if let Some(value) = context.kinetic_energy {
            self.energy[1] = value;
            self.kinetic_energy_valid = true;
        }
        Ok(())
    }

    pub(super) fn commit_sensor_history(&mut self, model: &Model, time: f64) {
        for (history, sensor) in self.sensor_history.iter_mut().zip(&model.sensors) {
            if let Some(history) = history
                && history.buffer.due(sensor.sampling, time)
            {
                history.buffer.last_tick += sensor.sampling.interval[0];
                history.buffer.record(time, &history.pending);
            }
        }
    }

    fn sensor_context<'a>(
        &self,
        model: &Model,
        sensors: impl Iterator<Item = &'a Sensor>,
        energy: [Option<f64>; 2],
    ) -> SensorContext {
        use SensorKind::*;
        let mut subtrees = false;
        let mut wrenches = false;
        let mut potential_energy = false;
        let mut kinetic_energy = false;
        for sensor in sensors {
            match sensor.kind {
                SubtreeCom | SubtreeLinearVelocity | SubtreeAngularMomentum => subtrees = true,
                Force | Torque => wrenches = true,
                PotentialEnergy => potential_energy = true,
                KineticEnergy => kinetic_energy = true,
                _ => {}
            }
        }
        SensorContext {
            subtrees: subtrees
                .then(|| self.subtree_momentum(model))
                .unwrap_or_default(),
            wrenches: wrenches
                .then(|| self.body_wrenches(model))
                .unwrap_or_default(),
            potential_energy: potential_energy
                .then(|| energy[0].unwrap_or_else(|| self.potential_energy(model))),
            kinetic_energy: kinetic_energy
                .then(|| energy[1].unwrap_or_else(|| self.kinetic_energy())),
        }
    }

    fn compute_sensor(
        &self,
        model: &Model,
        sensor: &Sensor,
        context: &SensorContext,
        result: &mut [f64],
    ) -> Result<(), String> {
        use SensorKind::*;
        let id = sensor.object.id;
        match sensor.kind {
            Clock => result[0] = self.time,
            User => result.fill(0.),
            PotentialEnergy => result[0] = context.potential_energy.unwrap(),
            KineticEnergy => result[0] = context.kinetic_energy.unwrap(),
            Touch => result[0] = self.sample_touch(model, id)?,
            Tactile => self.sample_tactile(model, sensor, result)?,
            Contact => self.sample_contact(model, sensor, result),
            InsideSite => result[0] = self.sample_inside_site(model, sensor),
            GeometryDistance | GeometryNormal | GeometrySegment => {
                self.sample_geometry_pair(model, sensor, result)
            }
            Force | Torque => {
                let wrench = context.wrenches[model.sites[id].body];
                result.copy_from_slice(
                    wrench
                        .at_site(&self.site_poses[id], sensor.kind == Torque)
                        .as_slice(),
                );
            }
            Rangefinder => self.sample_rangefinder(model, sensor, result),
            CameraProjection => {
                let camera_id = sensor.reference.unwrap().id;
                let camera = &model.cameras[camera_id];
                let pose = model.camera_pose(&self.body_poses, &self.view_centers, camera_id);
                let relative =
                    pose.inverse_transform_point(&self.site_poses[id].translation.vector.into());
                let [width, height] = camera.resolution.map(f64::from);
                let [sx, sy] = camera.intrinsics.sensor_size;
                let [fx, fy] = if sx != 0. && sy != 0. {
                    let [fx, fy] = camera.intrinsics.focal_length;
                    [
                        f64::from(fx / sx * width as f32),
                        f64::from(fy / sy * height as f32),
                    ]
                } else {
                    let focal = 0.5 / (camera.fovy * std::f64::consts::PI / 360.).tan() * height;
                    [focal; 2]
                };
                let depth = if relative.z == 0. {
                    1e-15
                } else {
                    relative.z.abs().max(1e-15).copysign(relative.z)
                };
                result[0] = -fx * (relative.x / depth) + 0.5 * width;
                result[1] = fy * (relative.y / depth) + 0.5 * height;
            }
            JointPosition => result[0] = self.qpos[model.joints[id].qpos],
            JointVelocity => result[0] = self.qvel[model.joints[id].dof],
            JointActuatorForce => result[0] = self.joint_actuator_force[model.joints[id].dof],
            TendonPosition => result[0] = self.tendons[id].length,
            TendonVelocity => result[0] = self.tendons[id].speed,
            TendonActuatorForce => result[0] = self.tendons[id].actuator_force,
            ActuatorPosition | ActuatorVelocity => {
                let states = &self.actuator_kinematics[model.actuators[id].outputs()];
                for (value, state) in result.iter_mut().zip(states) {
                    *value = if sensor.kind == ActuatorPosition {
                        state.length
                    } else {
                        state.velocity(&self.qvel)
                    };
                }
            }
            ActuatorForce => {
                result.copy_from_slice(&self.actuator_force[model.actuators[id].outputs()])
            }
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
                let tree = context.subtrees[id];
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
        apply_cutoff(sensor, result);
        Ok(())
    }

    fn sample_frame(&self, model: &Model, sensor: &Sensor, output: &mut [f64]) {
        use SensorKind::*;
        if sensor.kind == FrameQuaternion {
            let orientation = |object: Object| {
                // MuJoCo samples camera quaternions from the authored attachment.
                // Position and axis sensors use the camera's tracking frame.
                if object.kind == ObjectType::Camera {
                    let camera = &model.cameras[object.id];
                    self.body_poses[camera.body].rotation * camera.pose.rotation
                } else {
                    self.object_pose(model, object).1.rotation
                }
            };
            let rotation = orientation(sensor.object);
            let relative = sensor.reference.map_or(rotation, |reference| {
                orientation(reference).inverse() * rotation
            });
            output.copy_from_slice(&quaternion(relative));
            return;
        }
        let (body, pose) = self.object_pose(model, sensor.object);
        let reference = sensor
            .reference
            .map(|object| self.object_pose(model, object));
        let offset = pose.translation.vector;
        let matrix = reference.map_or(pose, |(_, reference)| reference.inverse() * pose);
        let motion = || self.motion_at(body, offset);
        let vector = match sensor.kind {
            FramePosition => matrix.translation.vector,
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
                model.camera_pose(&self.body_poses, &self.view_centers, id),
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

fn apply_cutoff(sensor: &Sensor, output: &mut [f64]) {
    if sensor.cutoff <= 0.
        || matches!(
            sensor.kind,
            SensorKind::Contact | SensorKind::GeometrySegment
        )
    {
        return;
    }
    match sensor.datatype() {
        0 => output
            .iter_mut()
            .for_each(|value| *value = value.clamp(-sensor.cutoff, sensor.cutoff)),
        1 => output
            .iter_mut()
            .for_each(|value| *value = value.min(sensor.cutoff)),
        _ => {}
    }
}

fn quaternion(orientation: UnitQuaternion<f64>) -> [f64; 4] {
    let q = orientation.quaternion();
    [q.w, q.i, q.j, q.k]
}
