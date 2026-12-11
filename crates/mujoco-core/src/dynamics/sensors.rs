use nalgebra::{Translation3, UnitQuaternion};

use super::{Data, Model, Motion, Pose, Vec3, read_quaternion};
use crate::sensor::{Object, ObjectType, Sensor, SensorKind};
use crate::{SensorStage, UserSensorContext, user_sensor::UserSensorCallback};

mod contact;
mod geometry;
mod rangefinder;
pub(super) use rangefinder::segment_hits_geom;
mod sleep;
mod tactile;
mod touch;
pub(super) mod wrench;
pub(super) use touch::{ContactFriction, ContactLoad, ContactObject, contact_tangents};
pub(super) use wrench::{EqualityLoad, WrenchRows};

struct SensorContext {
    wrenches: Vec<wrench::Wrench>,
    spatial_acceleration: Vec<f64>,
    potential_energy: Option<f64>,
    kinetic_energy: Option<f64>,
}

use super::history::History;

#[derive(Clone)]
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
    pub(crate) fn evaluate_sensor_stage(
        &mut self,
        model: &Model,
        stage: SensorStage,
        callback: Option<&mut UserSensorCallback>,
    ) -> Result<(), String> {
        if !model.sensors_enabled || model.sensors.is_empty() {
            return Ok(());
        }
        self.update_sensors(
            model,
            self.energy[1],
            self.kinetic_energy_valid.then_some(self.energy[1]),
            stage,
            stage,
            callback.is_some(),
        )?;
        if let Some(callback) = callback {
            self.update_user_sensors(model, callback, &[stage]);
        }
        Ok(())
    }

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
                self.potential_energy_valid.then_some(self.energy[0]),
                cached_kinetic,
            ],
        );
        let mut readings = std::mem::take(&mut self.sensordata);
        let mut evaluated_touch_grids = std::collections::BTreeSet::new();
        for (id, sensor) in model.sensors.iter().enumerate() {
            if !in_stage(sensor) || self.sensor_asleep(model, sensor) {
                continue;
            }
            let output = &mut readings[sensor.address..sensor.address + sensor.dimension()];
            if let Some(grid) = &sensor.touch_grid
                && !evaluated_touch_grids.insert(&grid.instance)
            {
                // TouchGrid::Compute writes to the first sensor attached to
                // an instance. MuJoCo still applies cutoff to every sensor.
                apply_cutoff(sensor, output);
                continue;
            }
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
        // A standalone position pass has no subsequent forward stage to
        // clear the energy flags. Keep each measured component independently.
        if last_stage == SensorStage::Position {
            if let Some(potential) = context.potential_energy {
                self.energy[0] = potential;
                self.potential_energy_valid = true;
            }
            if let Some(kinetic) = context.kinetic_energy {
                self.energy[1] = kinetic;
                self.kinetic_energy_valid = true;
            }
            return Ok(());
        }
        // With energy disabled, MuJoCo retains the sensor measurements in mjData.energy
        // only if it computed potential energy during the position stage.
        if !model.energy_enabled
            && let Some(potential) = context.potential_energy
        {
            self.potential_energy_valid = true;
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
            [
                self.potential_energy_valid.then_some(self.energy[0]),
                self.kinetic_energy_valid.then_some(self.energy[1]),
            ],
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
            self.potential_energy_valid = true;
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
        let mut wrenches = false;
        let mut spatial_acceleration = false;
        let mut potential_energy = false;
        let mut kinetic_energy = false;
        for sensor in sensors {
            match sensor.kind {
                Force | Torque => wrenches = true,
                Accelerometer | FrameLinearAcceleration | FrameAngularAcceleration => {
                    spatial_acceleration = true;
                }
                PotentialEnergy => potential_energy = true,
                KineticEnergy => kinetic_energy = true,
                _ => {}
            }
        }
        SensorContext {
            spatial_acceleration: spatial_acceleration
                .then(|| self.post_constraint(model).acceleration.clone())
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
            TouchGrid => {
                self.sample_touch_grid(model, id, sensor.touch_grid.as_ref().unwrap(), result)
            }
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
                let outputs = model.actuators[id].outputs();
                for (value, output) in result.iter_mut().zip(outputs) {
                    *value = if sensor.kind == ActuatorPosition {
                        self.actuator_kinematics[output].length
                    } else {
                        self.actuator_velocity[output]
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
            SubtreeCom => result.copy_from_slice(self.body_subtree_centers[id].as_slice()),
            SubtreeLinearVelocity | SubtreeAngularMomentum => {
                let tree = self
                    .subtree_motion
                    .get_or_init(|| self.compute_subtree_motion(model))[id];
                let vector = if sensor.kind == SubtreeLinearVelocity {
                    tree.linear_velocity
                } else {
                    tree.angular_momentum
                };
                result.copy_from_slice(&vector);
            }
            _ => self.sample_frame(model, sensor, context, result),
        }
        apply_cutoff(sensor, result);
        Ok(())
    }

    fn sample_frame(
        &self,
        model: &Model,
        sensor: &Sensor,
        context: &SensorContext,
        output: &mut [f64],
    ) {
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
        let velocity = || self.cached_velocity_at(model, body, offset);
        let vector = match sensor.kind {
            FramePosition => matrix.translation.vector,
            FrameXAxis => matrix.rotation * Vec3::x(),
            FrameYAxis => matrix.rotation * Vec3::y(),
            FrameZAxis => matrix.rotation * Vec3::z(),
            Magnetometer => pose.rotation.inverse() * model.magnetic,
            Velocimeter => pose.rotation.inverse() * velocity().1,
            Gyro => pose.rotation.inverse() * velocity().0,
            FrameLinearVelocity => {
                let velocity = velocity().1;
                if let Some((body, reference)) = reference {
                    let origin = reference.translation.vector;
                    let (reference_angular, reference_linear) =
                        self.cached_velocity_at(model, body, origin);
                    reference.rotation.inverse()
                        * (velocity
                            - reference_linear
                            - reference_angular.cross(&(offset - origin)))
                } else {
                    velocity
                }
            }
            FrameAngularVelocity => {
                let angular = velocity().0;
                if let Some((body, reference)) = reference {
                    let (reference_angular, _) =
                        self.cached_velocity_at(model, body, reference.translation.vector);
                    reference.rotation.inverse() * (angular - reference_angular)
                } else {
                    angular
                }
            }
            Accelerometer | FrameLinearAcceleration | FrameAngularAcceleration => {
                let (angular, linear) =
                    self.acceleration_at(model, body, offset, &context.spatial_acceleration);
                match sensor.kind {
                    Accelerometer => pose.rotation.inverse() * linear,
                    FrameLinearAcceleration => linear,
                    _ => angular,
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

    fn acceleration_at(
        &self,
        model: &Model,
        body: usize,
        point: Vec3,
        spatial: &[f64],
    ) -> (Vec3, Vec3) {
        let acceleration = &spatial[6 * body..6 * body + 6];
        let angular = Vec3::from_column_slice(&acceleration[..3]);
        let mut linear = Vec3::from_column_slice(&acceleration[3..]);
        if let Some(&dof) = model.bodies[body].ancestors.first() {
            let offset = point - self.body_subtree_centers[self.dof_body_roots[dof]];
            let (omega, velocity) = self.cached_velocity_at(model, body, point);
            linear += angular.cross(&offset) + omega.cross(&velocity);
        }
        (angular, linear)
    }

    fn checked_object_pose(
        &self,
        model: &Model,
        kind: ObjectType,
        id: usize,
    ) -> Option<(usize, Pose)> {
        let count = match kind {
            ObjectType::Body | ObjectType::XBody => model.bodies.len(),
            ObjectType::Geom => model.geoms.len(),
            ObjectType::Site => model.sites.len(),
            ObjectType::Camera => model.cameras.len(),
            _ => return None,
        };
        if id >= count {
            return None;
        }
        Some(self.object_pose(model, Object { kind, id }))
    }

    fn spatial_in_frame(
        (mut angular, mut linear): (Vec3, Vec3),
        pose: Pose,
        local: bool,
    ) -> [f64; 6] {
        if local {
            let inverse = pose.rotation.inverse();
            angular = inverse * angular;
            linear = inverse * linear;
        }
        [
            angular.x, angular.y, angular.z, linear.x, linear.y, linear.z,
        ]
    }

    pub(crate) fn object_velocity(
        &self,
        model: &Model,
        kind: ObjectType,
        id: usize,
        local: bool,
    ) -> Option<[f64; 6]> {
        let (body, pose) = self.checked_object_pose(model, kind, id)?;
        let velocity = self.cached_velocity_at(model, body, pose.translation.vector);
        Some(Self::spatial_in_frame(velocity, pose, local))
    }

    fn cached_velocity_at(&self, model: &Model, body: usize, point: Vec3) -> (Vec3, Vec3) {
        let Some(&dof) = model.bodies[body].ancestors.first() else {
            return (Vec3::zeros(), Vec3::zeros());
        };
        let root = self.dof_body_roots[dof];
        let cached = &self.rne_body_velocity[6 * body..6 * body + 6];
        let angular = Vec3::from_column_slice(&cached[..3]);
        let linear = Vec3::from_column_slice(&cached[3..]);
        let offset = point - self.body_subtree_centers[root];
        (angular, linear + angular.cross(&offset))
    }

    pub(crate) fn object_acceleration(
        &mut self,
        model: &Model,
        kind: ObjectType,
        id: usize,
        local: bool,
    ) -> Option<[f64; 6]> {
        let (body, pose) = self.checked_object_pose(model, kind, id)?;
        self.post_constraint.take();
        let acceleration = self.acceleration_at(
            model,
            body,
            pose.translation.vector,
            &self.post_constraint(model).acceleration,
        );
        Some(Self::spatial_in_frame(acceleration, pose, local))
    }

    fn motion_at(&self, body: usize, point: Vec3) -> Motion {
        self.motion[body].translated(point - self.body_poses[body].translation.vector)
    }

    pub(crate) fn subtree_vel(&mut self, model: &Model) -> Vec<crate::SubtreeMotion> {
        let motion = self.compute_subtree_motion(model);
        self.subtree_motion = std::cell::OnceCell::from(motion.clone());
        motion
    }

    fn compute_subtree_motion(&self, model: &Model) -> Vec<crate::SubtreeMotion> {
        let asleep = |body| {
            self.sleep
                .as_ref()
                .is_some_and(|state| state.body_asleep(model, body))
        };
        let mut positions = Vec::with_capacity(model.bodies.len());
        let mut velocities = Vec::with_capacity(model.bodies.len());
        let mut linear = vec![Vec3::zeros(); model.bodies.len()];
        let mut angular = vec![Vec3::zeros(); model.bodies.len()];
        for (id, body) in model.bodies.iter().enumerate() {
            let pose = self.body_poses[id];
            let position = pose.transform_point(&body.inertia.center.into()).coords;
            positions.push(position);
            let velocity = if asleep(id) {
                Motion::default()
            } else {
                self.motion_at(id, position)
            };
            velocities.push(velocity.velocity);
            linear[id] = body.inertia.mass * velocity.velocity;
            let local = pose.rotation.inverse() * velocity.angular;
            angular[id] = pose.rotation * (body.inertia.tensor * local);
        }
        // Accumulate linear momentum before normalizing each subtree by the
        // compiled mass. The reverse traversal leaves each parent unnormalized.
        for (id, body) in model.bodies.iter().enumerate().rev() {
            if asleep(id) {
                continue;
            }
            if id != 0 {
                let momentum = linear[id];
                linear[body.parent] += momentum;
            }
            linear[id] *= 1. / self.body_subtree_masses[id].max(1e-15);
        }
        for (id, body) in model.bodies.iter().enumerate().skip(1).rev() {
            let parent = body.parent;
            if asleep(parent) {
                continue;
            }
            let center = self.body_subtree_centers[id];
            if !asleep(id) {
                angular[id] += (positions[id] - center)
                    .cross(&(body.inertia.mass * (velocities[id] - linear[id])));
                let momentum = angular[id];
                angular[parent] += momentum;
            }
            angular[parent] += (center - self.body_subtree_centers[parent])
                .cross(&(self.body_subtree_masses[id] * (linear[id] - linear[parent])));
        }
        self.body_subtree_centers
            .iter()
            .zip(linear)
            .zip(angular)
            .map(|((&center, linear), angular)| crate::SubtreeMotion {
                center_of_mass: center.into(),
                linear_velocity: linear.into(),
                angular_momentum: angular.into(),
            })
            .collect()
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
