//! Double-precision rigid body dynamics for the supported MuJoCo model subset.
//! Constraint regularization follows MuJoCo 4.0.1 engine_core_constraint.c.
use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{DMatrix, Matrix3, Quaternion, Translation3, Unit, UnitQuaternion};

use crate::{
    ActuatorStage, ControlContext, ControlOutput, Drag, JointKind, SensorStage, Shape,
    UserActuatorContext,
    collision::{Contact, collide, convex_manifold, legacy_ccd, plane_mesh},
    mjcf::{
        Actuator, ActuatorTransmission, BiasKind, ContactParameters, GainKind, Integrator, Model,
        Pose, Softness, Solver, Transmission, Vec3, body_signature, dcmotor, muscle,
    },
    simulation::EvaluationCallbacks,
    user_actuator::UserActuatorCallback,
};

mod cg;
mod diagnostics;
mod discrete;
mod dual;
mod elliptic;
mod equality;
mod flex;
mod fluid;
mod free_body;
mod history;
mod implicit;
mod ipc;
mod islands;
mod line_search;
mod passive;
mod plasticity;
mod sensors;
mod sleep;
mod speculative;
mod tendon_wrap;
mod tendons;
mod transmission;
use tendons::TendonState;
use transmission::{ActuatorKinematics, wrap_setpoint};

pub(crate) struct ReferenceInertia {
    pub diagonal: Vec<f64>,
    pub inverse_weight: Vec<f64>,
    pub body_weights: Vec<[f64; 2]>,
    pub tendons: Vec<ReferenceTendon>,
    pub actuator_acceleration: Vec<f64>,
    pub actuator_inverse_mass: Vec<f64>,
    pub actuator_length: Vec<f64>,
}

pub(crate) struct ReferenceTendon {
    pub length: f64,
    pub spring_range: [f64; 2],
    pub weight: f64,
}

#[derive(Clone, Copy, Default)]
struct Motion {
    velocity: Vec3,
    angular: Vec3,
    acceleration: Vec3,
    alpha: Vec3,
}

impl Motion {
    fn translated(self, offset: Vec3) -> Self {
        Self {
            velocity: self.velocity + self.angular.cross(&offset),
            acceleration: self.acceleration
                + self.alpha.cross(&offset)
                + self.angular.cross(&self.angular.cross(&offset)),
            ..self
        }
    }
}

#[derive(Clone, Copy)]
struct Constraint {
    acceleration: f64,
    inverse_regularizer: f64,
    reference_scale: f64,
    kind: ConstraintKind,
    structural_trees: [usize; 2],
}

#[derive(Clone, Copy)]
enum ConstraintKind {
    Limit,
    FrictionlessContact,
    ContactPyramid(f64),
    EllipticContact { dimension: usize, mu: f64 },
    EllipticFriction(f64),
    Equality,
    FrictionLoss(f64),
}

impl ConstraintKind {
    fn is_contact(self) -> bool {
        matches!(
            self,
            Self::FrictionlessContact
                | Self::ContactPyramid(_)
                | Self::EllipticContact { .. }
                | Self::EllipticFriction(_)
        )
    }
}

impl Constraint {
    fn block_len(self) -> usize {
        match self.kind {
            ConstraintKind::EllipticContact { dimension, .. } => dimension,
            _ => 1,
        }
    }

    fn derivatives(&self, residual: f64) -> (f64, f64) {
        let force = residual * self.inverse_regularizer;
        if let ConstraintKind::FrictionLoss(limit) = self.kind {
            let gradient = force.clamp(-limit, limit);
            let hessian = if force.abs() < limit {
                self.inverse_regularizer
            } else {
                0.
            };
            (gradient, hessian)
        } else if residual < 0. || matches!(self.kind, ConstraintKind::Equality) {
            (force, self.inverse_regularizer)
        } else {
            (0., 0.)
        }
    }

    fn cost(&self, residual: f64) -> f64 {
        if let ConstraintKind::FrictionLoss(limit) = self.kind {
            let quadratic = residual.abs().min(limit / self.inverse_regularizer);
            0.5 * self.inverse_regularizer * quadratic.powi(2)
                + limit * (residual.abs() - quadratic)
        } else if matches!(self.kind, ConstraintKind::Equality) {
            0.5 * self.inverse_regularizer * residual.powi(2)
        } else {
            0.5 * self.inverse_regularizer * residual.min(0.).powi(2)
        }
    }
}

#[derive(Clone, Copy)]
struct ContactPair {
    a: usize,
    b: usize,
    explicit: Option<usize>,
    contact: Contact,
    speculative: bool,
}

impl ContactPair {
    fn parameters(self, model: &Model) -> ContactParameters {
        self.explicit.map_or_else(
            || ContactParameters::from_geoms(&model.geoms[self.a], &model.geoms[self.b]),
            |pair| model.contacts.explicit[pair].parameters,
        )
    }
}

struct ContactInput<'a> {
    contact: Contact,
    speculative: bool,
    sides: [&'a [(usize, f64)]; 2],
    objects: [sensors::ContactObject<'a>; 2],
    parameters: ContactParameters,
    tangent_hint: Option<Vec3>,
    surface_velocity: (Vec3, Vec3),
    friction_reference: [f64; 2],
    self_collision: bool,
    passive_flex: bool,
    rods: [Option<RodContact<'a>>; 2],
}

#[derive(Clone, Copy)]
struct RodContact<'a> {
    flex: &'a crate::mjb::EdgeFlex,
    element: usize,
    vertex: Option<usize>,
}

struct RungeKutta {
    position: Vec<f64>,
    velocity: Vec<f64>,
    activation: Vec<f64>,
    activation_rate: Vec<f64>,
    position_rate: Vec<f64>,
    velocity_rate: Vec<f64>,
    stage_rate: Vec<f64>,
    plastic_tendons: Vec<plasticity::SpatialTendon>,
}

pub struct Data {
    pub time: f64,
    pub qpos: Vec<f64>,
    pub qvel: Vec<f64>,
    pub qacc: Vec<f64>,
    pub(crate) warmstart: Vec<f64>,
    pub act: Vec<f64>,
    pub(crate) plastic: Vec<f64>,
    pub(crate) equality_active: Vec<bool>,
    act_rate: Vec<f64>,
    actuator_velocity_derivative: Vec<f64>,
    actuator_position_derivative: Vec<f64>,
    implicit_joints: Vec<implicit::JointMotion>,
    fluid_geoms: Vec<Vec<usize>>,
    discrete_metric: Option<DMatrix<f64>>,
    ipc: Option<ipc::IpcState>,
    discrete_diagonal: Vec<f64>,
    discrete_backbone_diagonal: Vec<f64>,
    discrete_coupled_dofs: Vec<bool>,
    actuator_kinematics: Vec<ActuatorKinematics>,
    dof_parents: Vec<Option<usize>>,
    dof_roots: Vec<usize>,
    sleep: Option<sleep::Sleep>,
    motor_force: Vec<dcmotor::Force>,
    pub ctrl: Vec<f64>,
    control_history: Vec<Option<history::History>>,
    pub mocap_pos: Vec<f64>,
    pub mocap_quat: Vec<f64>,
    pub applied_force: Vec<f64>,
    pub applied_body_wrenches: Vec<[f64; 6]>,
    pub actuator_force: Vec<f64>,
    pub sensordata: Vec<f64>,
    pub(crate) energy: [f64; 2],
    pub(crate) solver_fwdinv: [f64; 2],
    kinetic_energy_valid: bool,
    sensor_history: Vec<Option<sensors::SensorHistory>>,
    pub body_poses: Vec<Pose>,
    view_masses: Vec<f64>,
    pub(crate) view_centers: Vec<Vec3>,
    pub geom_poses: Vec<Pose>,
    pub site_poses: Vec<Pose>,
    pub(crate) flex_positions: Vec<Vec3>,
    pub(crate) plugin_state: Vec<Vec<f64>>,
    pub(crate) mass: DMatrix<f64>,
    pub(crate) bias: Vec<f64>,
    pub(crate) passive: Vec<f64>,
    gravity_compensation: Vec<f64>,
    motion: Vec<Motion>,
    anchors: Vec<Vec3>,
    axes: Vec<Vec3>,
    linear_dofs: Vec<bool>,
    smooth_force: Vec<f64>,
    joint_actuator_force: Vec<f64>,
    dof_damping: Vec<[f64; 3]>,
    joint_limit_rows: Vec<Option<(usize, f64)>>,
    tendons: Vec<TendonState>,
    inverse_weight0: Vec<f64>,
    body_inverse_weight0: Vec<[f64; 2]>,
    acceleration: Vec<f64>,
    candidate: Vec<f64>,
    gradient: Vec<f64>,
    factor: DMatrix<f64>,
    contacts: Vec<ContactPair>,
    contact_loads: Option<Vec<sensors::ContactLoad>>,
    contact_fields: i32,
    contact_mesh_planes: BTreeMap<usize, Vec<(Vec3, f64)>>,
    wrench_rows: Option<sensors::WrenchRows>,
    explicit_geoms: BTreeSet<(usize, usize)>,
    rows: Vec<f64>,
    constraints: Vec<Constraint>,
    constraint_trees: Vec<usize>,
    line_rows: Vec<(Constraint, f64, f64)>,
    dual_force: Vec<f64>,
    joint_row: Vec<f64>,
    auxiliary_row: Vec<f64>,
    field: Vec<(Vec3, Vec3)>,
    runge_kutta: Option<RungeKutta>,
    pub drag: Option<Drag>,
}

impl Data {
    /// Geom contacts from the last collision pass, in detection order.
    pub(crate) fn contact_records(&self) -> Vec<crate::view::ContactRecord> {
        self.contacts
            .iter()
            .map(|pair| crate::view::ContactRecord {
                geoms: [pair.a, pair.b],
                dist: pair.contact.distance,
                exclude: false,
            })
            .collect()
    }

    pub fn new(model: &Model) -> Self {
        let n = model.nv;
        let qpos = model.qpos0.clone();
        let mut linear_dofs = vec![false; n];
        for joint in &model.joints {
            match joint.kind {
                JointKind::Slide => linear_dofs[joint.dof] = true,
                JointKind::Free => linear_dofs[joint.dof..joint.dof + 3].fill(true),
                _ => {}
            }
        }
        let mut dof_parents = vec![None; n];
        for body in &model.bodies {
            for pair in body.ancestors.windows(2) {
                dof_parents[pair[1]] = Some(pair[0]);
            }
        }
        let mut dof_roots = Vec::with_capacity(n);
        for (dof, parent) in dof_parents.iter().copied().enumerate() {
            dof_roots.push(parent.map_or(dof, |parent| dof_roots[parent]));
        }
        let (mocap_pos, mocap_quat) = model.initial_mocap_state();
        let mut dof_damping: Vec<_> = model.dofs.iter().map(|dof| dof.damping).collect();
        let mut tendons = TendonState::new(model);
        for actuator in &model.actuators {
            let damping = match actuator.transmission.target() {
                Some(Transmission::Joint(id)) => &mut dof_damping[model.joints[id].dofs()],
                Some(Transmission::Tendon(id)) => std::slice::from_mut(&mut tendons[id].damping),
                None => continue,
            };
            let gear_squared = actuator.gear[0].powi(2);
            for damping in damping {
                for (coefficient, reflected) in damping.iter_mut().zip(actuator.damping) {
                    *coefficient += reflected * gear_squared;
                }
            }
        }
        let mut ctrl = vec![0.; model.nu];
        for actuator in &model.actuators {
            if actuator.quaternion_input() {
                ctrl[actuator.control_start] = 1.;
            }
        }
        let control_history = if model
            .actuators
            .iter()
            .any(|actuator| actuator.sampling.samples > 0)
        {
            model
                .actuators
                .iter()
                .map(|actuator| {
                    let start = actuator.control_start;
                    history::History::new(
                        actuator.sampling,
                        model.timestep,
                        &ctrl[start..start + actuator.control_count()],
                        0.,
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        let contact_fields = model
            .sensors
            .iter()
            .filter(|sensor| {
                sensor.kind == crate::sensor::SensorKind::Contact
                    && (model.sensors_enabled || sensor.sampling.delay > 0.)
            })
            .fold(0, |mask, sensor| mask | sensor.int_parameters[0]);
        let needs_wrench = model.sensors.iter().any(|sensor| {
            (model.sensors_enabled || sensor.sampling.delay > 0.)
                && matches!(
                    sensor.kind,
                    crate::sensor::SensorKind::Force | crate::sensor::SensorKind::Torque
                )
        });
        let needs_site_centers = model.sensors.iter().any(|sensor| {
            sensor.kind == crate::sensor::SensorKind::InsideSite
                && sensor.object.kind == crate::sensor::ObjectType::Body
                && sensor.int_parameters[0] == 0
        });
        let view_masses = if model.needs_view_centers() || needs_wrench || needs_site_centers {
            model.subtree_masses()
        } else {
            vec![]
        };
        let mut data = Self {
            view_centers: vec![Vec3::zeros(); view_masses.len()],
            view_masses,
            time: 0.,
            mocap_pos,
            mocap_quat,
            qvel: vec![0.; n],
            qacc: vec![0.; n],
            warmstart: vec![0.; n],
            ctrl,
            control_history,
            applied_force: vec![0.; n],
            applied_body_wrenches: vec![[0.; 6]; model.bodies.len()],
            actuator_force: vec![0.; model.output_count()],
            sensordata: vec![0.; model.sensor_values],
            sensor_history: if model
                .sensors
                .iter()
                .any(|sensor| sensor.sampling.samples > 0)
            {
                model
                    .sensors
                    .iter()
                    .map(|sensor| sensors::SensorHistory::new(sensor, model.timestep))
                    .collect()
            } else {
                Vec::new()
            },
            plugin_state: model
                .controllers
                .iter()
                .map(|controller| controller.reference(model, &qpos))
                .collect(),
            qpos,
            act: vec![0.; model.na],
            plastic: vec![0.; model.nplastic],
            energy: [0.; 2],
            solver_fwdinv: [0.; 2],
            kinetic_energy_valid: false,
            equality_active: model
                .equalities
                .iter()
                .map(|equality| equality.active)
                .collect(),
            act_rate: vec![0.; model.na],
            actuator_velocity_derivative: vec![0.; model.actuators.len()],
            actuator_position_derivative: vec![0.; model.actuators.len()],
            fluid_geoms: fluid::fluid_geoms(model),
            implicit_joints: if model.integrator == Integrator::Implicit {
                vec![implicit::JointMotion::default(); model.joints.len()]
            } else {
                Vec::new()
            },
            discrete_metric: (model.integrator == Integrator::Discrete)
                .then(|| DMatrix::zeros(n, n)),
            ipc: model.ipc.then(|| ipc::IpcState::new(model)),
            actuator_kinematics: (0..model.output_count())
                .map(|_| ActuatorKinematics::default())
                .collect(),
            discrete_diagonal: if model.integrator == Integrator::Discrete {
                vec![0.; n]
            } else {
                Vec::new()
            },
            discrete_backbone_diagonal: if model.integrator == Integrator::Discrete {
                vec![0.; n]
            } else {
                Vec::new()
            },
            discrete_coupled_dofs: if model.integrator == Integrator::Discrete {
                vec![false; n]
            } else {
                Vec::new()
            },
            dof_parents,
            sleep: sleep::Sleep::new(model, &dof_roots),
            dof_roots,
            motor_force: vec![dcmotor::Force::default(); model.actuators.len()],
            body_poses: vec![Pose::identity(); model.bodies.len()],
            geom_poses: vec![Pose::identity(); model.geoms.len()],
            site_poses: vec![Pose::identity(); model.sites.len()],
            flex_positions: Vec::new(),
            mass: DMatrix::zeros(n, n),
            bias: vec![0.; n],
            passive: vec![0.; n],
            gravity_compensation: vec![0.; n],
            motion: vec![Motion::default(); model.bodies.len()],
            anchors: vec![Vec3::zeros(); n],
            axes: vec![Vec3::zeros(); n],
            linear_dofs,
            smooth_force: vec![0.; n],
            joint_actuator_force: vec![0.; n],
            joint_limit_rows: vec![None; model.joints.len()],
            tendons,
            dof_damping,
            inverse_weight0: vec![0.; n],
            body_inverse_weight0: vec![[0.; 2]; model.bodies.len()],
            acceleration: vec![0.; n],
            candidate: vec![0.; n],
            gradient: vec![0.; n],
            factor: DMatrix::zeros(n, n),
            contacts: Vec::with_capacity(32),
            contact_fields,
            contact_mesh_planes: sensors::mesh_filter_planes(model),
            contact_loads: (contact_fields != 0
                || model.sensors.iter().any(|sensor| {
                    (model.sensors_enabled || sensor.sampling.delay > 0.)
                        && matches!(
                            sensor.kind,
                            crate::sensor::SensorKind::Touch
                                | crate::sensor::SensorKind::Force
                                | crate::sensor::SensorKind::Torque
                                | crate::sensor::SensorKind::Tactile
                        )
                }))
            .then(Vec::new),
            wrench_rows: needs_wrench.then(|| sensors::WrenchRows::new(model)),
            explicit_geoms: model
                .contacts
                .explicit
                .iter()
                .map(|pair| {
                    let [first, second] = pair.geoms;
                    (first.min(second), first.max(second))
                })
                .collect(),
            rows: Vec::with_capacity(64 * n),
            constraints: Vec::with_capacity(64),
            constraint_trees: Vec::new(),
            line_rows: Vec::with_capacity(64),
            dual_force: Vec::new(),
            joint_row: vec![0.; n],
            auxiliary_row: vec![0.; n],
            field: vec![(Vec3::zeros(), Vec3::zeros()); n],
            runge_kutta: (model.integrator == Integrator::RungeKutta).then(|| RungeKutta {
                position: vec![0.; model.qpos0.len()],
                velocity: vec![0.; n],
                activation: vec![0.; model.na],
                activation_rate: vec![0.; model.na],
                position_rate: vec![0.; n],
                velocity_rate: vec![0.; n],
                stage_rate: vec![0.; n],
                plastic_tendons: model
                    .tendons
                    .iter()
                    .enumerate()
                    .filter(|(_, tendon)| {
                        tendon.plastic_address.is_some()
                            && matches!(tendon.path, crate::mjcf::TendonPath::Spatial(_))
                    })
                    .map(|(index, _)| plasticity::SpatialTendon {
                        index,
                        length: 0.,
                        moment: vec![0.; n],
                    })
                    .collect(),
            }),
            drag: None,
        };
        data.kinematics(model);
        data.initialize_tendon_lengths(model);
        data.initialize_plasticity(model);
        let has_contacts = model.constraints_enabled
            && model.contacts.enabled
            && (!data.explicit_geoms.is_empty()
                || model.flexes.iter().any(|flex| flex.contact.masks != [0, 0])
                || model
                    .geoms
                    .iter()
                    .any(|geom| geom.contype != 0 || geom.conaffinity != 0));
        let has_equalities =
            model.constraints_enabled && model.equalities_enabled && !model.equalities.is_empty();
        let has_joint_friction = model.constraints_enabled
            && model.friction_loss_enabled
            && model.dofs.iter().any(|dof| dof.friction_loss > 0.);
        let has_joint_limits = model.constraints_enabled
            && model.limits_enabled
            && model.joints.iter().any(|joint| joint.range.is_some());
        let needs_dof_weights = has_equalities || has_joint_friction || has_joint_limits;
        if needs_dof_weights || has_contacts || !model.tendons.is_empty() {
            data.inertia_and_bias(model);
            data.tendon_passive(model);
            data.factor.copy_from(&data.mass);
            if factor(&mut data.factor).is_ok() {
                if needs_dof_weights {
                    data.inverse_weight0 = data.reference_dof_weights(model);
                }
                if has_contacts || has_equalities {
                    data.body_inverse_weight0 = data.reference_body_weights(model);
                }
                data.tendon_weights(model);
            }
        }
        data.initialize_sleep(model);
        data
    }

    pub fn set_controller_reference(&mut self, model: &Model, index: usize) {
        self.plugin_state[index] = model.controllers[index].reference(model, &self.qpos);
    }

    pub fn normalize_quaternions(&mut self, model: &Model) {
        normalize_positions(model, &mut self.qpos);
    }

    pub fn reset_keyframe(&mut self, model: &Model, id: usize) -> Result<(), String> {
        let key = model.keyframes.get(id).ok_or("Unknown keyframe")?;
        *self = Self::new(model);
        self.time = key.time;
        self.qpos.copy_from_slice(&key.qpos);
        self.qvel.copy_from_slice(&key.qvel);
        self.act.copy_from_slice(&key.act);
        self.plastic.copy_from_slice(&key.plastic);
        self.ctrl.copy_from_slice(&key.ctrl);
        self.mocap_pos.copy_from_slice(&key.mocap_pos);
        self.mocap_quat.copy_from_slice(&key.mocap_quat);
        self.kinematics(model);
        Ok(())
    }

    /// Recompute world poses after directly editing state.
    pub fn kinematics(&mut self, model: &Model) {
        for (id, body) in model.bodies.iter().enumerate().skip(1) {
            let parent = self.body_poses[body.parent];
            let local_pose = body.mocap_id.map_or(body.pose, |id| {
                let pos = Vec3::from_column_slice(&self.mocap_pos[3 * id..3 * id + 3]);
                let quat = read_quaternion(&self.mocap_quat[4 * id..4 * id + 4]);
                Pose::from_parts(Translation3::from(pos), quat)
            });
            let mut pose = parent * local_pose;
            let mut motion = self.motion[body.parent]
                .translated(pose.translation.vector - parent.translation.vector);
            for joint_id in body.joints.clone() {
                let joint = &model.joints[joint_id];
                let q = joint.qpos;
                let v = joint.dof;
                if matches!(joint.kind, JointKind::Free) {
                    pose.translation.vector = Vec3::from_column_slice(&self.qpos[q..q + 3]);
                    pose.rotation = read_quaternion(&self.qpos[q + 3..q + 7]);
                    motion.velocity = Vec3::from_column_slice(&self.qvel[v..v + 3]);
                    motion.angular =
                        pose.rotation * Vec3::from_column_slice(&self.qvel[v + 3..v + 6]);
                    for i in 0..3 {
                        let mut axis = Vec3::zeros();
                        axis[i] = 1.;
                        self.axes[v + i] = axis;
                        self.axes[v + i + 3] = pose.rotation * axis;
                        self.anchors[v + i + 3] = pose.translation.vector;
                    }
                    continue;
                }
                let axis = pose.rotation * joint.axis.into_inner();
                let anchor_offset = pose.rotation * joint.pos;
                let anchor = pose.translation.vector + anchor_offset;
                self.axes[v] = axis;
                self.anchors[v] = anchor;
                let coordinate = self.qpos[q] - joint.reference;
                let velocity = axis * self.qvel[v];
                let angular = motion.angular;
                match joint.kind {
                    JointKind::Slide => {
                        let offset = axis * coordinate;
                        self.record_joint_motion(
                            joint_id,
                            angular,
                            velocity,
                            offset,
                            Vec3::zeros(),
                        );
                        motion = motion.translated(offset);
                        motion.velocity += velocity;
                        motion.acceleration += 2. * motion.angular.cross(&velocity);
                        pose.translation.vector += offset;
                    }
                    JointKind::Hinge => {
                        let rotation =
                            UnitQuaternion::from_axis_angle(&Unit::new_unchecked(axis), coordinate);
                        motion = motion.translated(anchor_offset);
                        motion.alpha += motion.angular.cross(&velocity);
                        motion.angular += velocity;
                        let new_offset = rotation * anchor_offset;
                        self.record_joint_motion(
                            joint_id,
                            angular,
                            velocity,
                            anchor_offset,
                            -new_offset,
                        );
                        motion = motion.translated(-new_offset);
                        pose.translation.vector += anchor_offset - new_offset;
                        pose.rotation = rotation * pose.rotation;
                    }
                    JointKind::Ball => {
                        let rotation = pose.rotation * read_quaternion(&self.qpos[q..q + 4]);
                        let velocity = rotation * Vec3::from_column_slice(&self.qvel[v..v + 3]);
                        let new_offset = rotation * joint.pos;
                        motion = motion.translated(anchor_offset);
                        motion.alpha += motion.angular.cross(&velocity);
                        motion.angular += velocity;
                        self.record_joint_motion(
                            joint_id,
                            angular,
                            velocity,
                            anchor_offset,
                            -new_offset,
                        );
                        motion = motion.translated(-new_offset);
                        pose.translation.vector = anchor - new_offset;
                        pose.rotation = rotation;
                        for i in 0..3 {
                            let mut axis = Vec3::zeros();
                            axis[i] = 1.;
                            self.axes[v + i] = rotation * axis;
                            self.anchors[v + i] = anchor;
                        }
                    }
                    JointKind::Free => unreachable!(),
                }
            }
            self.body_poses[id] = pose;
            self.motion[id] = motion;
        }
        for (id, geom) in model.geoms.iter().enumerate() {
            let local = geom
                .same_frame
                .local_pose(geom.pose, model.bodies[geom.body].inertial_pose());
            self.geom_poses[id] = self.body_poses[geom.body] * local;
        }
        for (id, site) in model.sites.iter().enumerate() {
            let same_frame = model.site_frames.get(id).copied().unwrap_or_default();
            let local = same_frame.local_pose(site.pose, model.bodies[site.body].inertial_pose());
            self.site_poses[id] = self.body_poses[site.body] * local;
        }
        if !self.view_centers.is_empty() {
            model.subtree_centers(&self.body_poses, &self.view_masses, &mut self.view_centers);
        }
        self.flex_kinematics(model);
        self.tendon_kinematics(model);
        self.update_actuator_transmissions(model);
    }

    pub(crate) fn jacobian_column(&self, dof: usize, point: Vec3) -> (Vec3, Vec3) {
        let axis = self.axes[dof];
        if self.linear_dofs[dof] {
            (axis, Vec3::zeros())
        } else {
            (axis.cross(&(point - self.anchors[dof])), axis)
        }
    }

    pub(crate) fn apply_force_torque(
        &self,
        model: &Model,
        body: usize,
        force: Vec3,
        torque: Vec3,
        point: Vec3,
        target: &mut [f64],
    ) {
        for &dof in &model.bodies[body].ancestors {
            target[dof] += self.wrench_projection(dof, force, torque, point);
        }
    }

    fn wrench_projection(&self, dof: usize, force: Vec3, torque: Vec3, point: Vec3) -> f64 {
        let (linear, angular) = self.jacobian_column(dof, point);
        linear.dot(&force) + angular.dot(&torque)
    }

    fn inertia_and_bias(&mut self, model: &Model) {
        self.mass.fill(0.);
        self.bias.fill(0.);
        self.gravity_compensation.fill(0.);
        let gravity = model.effective_gravity();
        let compensate_gravity =
            model.has_gravity_compensation && (model.springs_enabled || model.dampers_enabled);
        for (dof, &damping) in self.dof_damping.iter().enumerate() {
            self.mass[(dof, dof)] = model.dofs[dof].armature;
            self.passive[dof] = if model.dampers_enabled {
                let speed = self.qvel[dof];
                -speed * passive::force_coefficient(damping, speed.abs())
            } else {
                0.
            };
        }
        for joint in &model.joints {
            if model.springs_enabled && joint.stiffness != [0.; 3] {
                passive::joint_spring_components(
                    model,
                    &self.qpos,
                    &self.plastic,
                    joint,
                    |start, displacement, coordinate| {
                        let coefficient = passive::force_coefficient(joint.stiffness, coordinate);
                        for (dof, &value) in displacement.iter().enumerate() {
                            self.passive[start + dof] -= coefficient * value;
                        }
                    },
                );
            }
        }
        // Project each body's inertia and bias wrench through its ordered joint chain.
        for (id, body) in model.bodies.iter().enumerate().skip(1) {
            if body.ancestors.is_empty()
                || (body.inertia.mass == 0. && body.inertia.tensor == Matrix3::zeros())
            {
                continue;
            }
            let pose = &self.body_poses[id];
            let offset = pose.rotation * body.inertia.center;
            let point = pose.translation.vector + offset;
            let motion = self.motion[id].translated(offset);
            let rotate = pose.rotation.to_rotation_matrix();
            let inertia: Matrix3<f64> =
                rotate.matrix() * body.inertia.tensor * rotate.matrix().transpose();
            let force = body.inertia.mass * (motion.acceleration - gravity);
            let compensation = compensate_gravity
                .then(|| (-body.inertia.mass * body.gravity_compensation) * gravity);
            let torque = inertia * motion.alpha + motion.angular.cross(&(inertia * motion.angular));
            for &joint in &body.ancestors {
                self.field[joint] = self.jacobian_column(joint, point);
            }
            for (i, &left) in body.ancestors.iter().enumerate() {
                let (va, wa) = self.field[left];
                self.bias[left] += va.dot(&force) + wa.dot(&torque);
                if let Some(compensation) = compensation {
                    self.gravity_compensation[left] += va.dot(&compensation);
                }
                let weighted_angular = inertia * wa;
                for &right in &body.ancestors[..=i] {
                    let (vb, wb) = self.field[right];
                    let value = body.inertia.mass * va.dot(&vb) + weighted_angular.dot(&wb);
                    self.mass[(left, right)] += value;
                    if left != right {
                        self.mass[(right, left)] += value;
                    }
                }
            }
        }
        for joint in &model.joints {
            if !joint.actuator_gravity_compensation {
                for dof in joint.dofs() {
                    self.passive[dof] += self.gravity_compensation[dof];
                }
            }
        }
    }

    fn inverse_diagonal(&mut self, dof: usize) -> f64 {
        self.candidate.fill(0.);
        self.candidate[dof] = 1.;
        solve_factored(&self.factor, &mut self.candidate);
        self.candidate[dof]
    }

    fn reference_dof_weights(&mut self, model: &Model) -> Vec<f64> {
        let mut inverse = (0..model.nv)
            .map(|dof| self.inverse_diagonal(dof))
            .collect::<Vec<_>>();
        for body in &model.bodies {
            for joint in &model.joints[body.joints.clone()] {
                if body.simple == 2 {
                    // MuJoCo's simple-slider reference weights use body mass,
                    // even when the actual inertia includes joint armature.
                    inverse[joint.dof] = 1. / body.inertia.mass.max(1e-15);
                    continue;
                }
                for group in inverse[joint.dofs()].chunks_mut(3) {
                    let mean = group.iter().sum::<f64>() / group.len() as f64;
                    group.fill(mean);
                }
            }
        }
        inverse
    }

    pub(crate) fn reference_inertia(model: &Model) -> Result<ReferenceInertia, String> {
        let mut data = Self::new(model);
        data.inertia_and_bias(model);
        data.tendon_passive(model);
        if model
            .actuators
            .iter()
            .any(|actuator| matches!(actuator.transmission, ActuatorTransmission::Body(_)))
        {
            data.prepare_rigid_contacts(model);
            data.update_body_transmissions(model);
        }
        let diagonal = data.mass.diagonal().as_slice().to_vec();
        data.factor.copy_from(&data.mass);
        factor(&mut data.factor)?;
        let inverse = data.reference_dof_weights(model);
        data.tendon_weights(model);
        let (actuator_acceleration, actuator_inverse_mass) = data
            .actuator_kinematics
            .iter()
            .map(|state| {
                data.candidate.fill(0.);
                state.add_force(&mut data.candidate, 1.);
                data.joint_row.copy_from_slice(&data.candidate);
                solve_factored(&data.factor, &mut data.candidate);
                let inverse_mass = dot(&data.joint_row, &data.candidate);
                (dot(&data.candidate, &data.candidate).sqrt(), inverse_mass)
            })
            .unzip();
        Ok(ReferenceInertia {
            diagonal,
            inverse_weight: inverse,
            body_weights: data.reference_body_weights(model),
            tendons: data
                .tendons
                .iter()
                .map(|tendon| ReferenceTendon {
                    length: tendon.reference_length,
                    spring_range: tendon.spring_range,
                    weight: tendon.inverse_weight,
                })
                .collect(),
            actuator_acceleration,
            actuator_inverse_mass,
            actuator_length: data
                .actuator_kinematics
                .iter()
                .map(|state| state.length)
                .collect(),
        })
    }

    pub(crate) fn reference_mean_inertia(model: &Model) -> f64 {
        let mut data = Self::new(model);
        data.inertia_and_bias(model);
        data.tendon_passive(model);
        data.mass.trace() / model.nv as f64
    }

    pub(crate) fn actuator_length_range(
        model: &Model,
        actuator: &Actuator,
        options: &muscle::LengthRangeOptions,
    ) -> Result<[f64; 2], String> {
        let mut extents = [[0.; 2]; 2];
        let decay = (-model.timestep / options.time_constant.max(0.01)).exp();
        for (side, direction) in [-1., 1.].into_iter().enumerate() {
            let mut data = Self::new(model);
            let mut transmission =
                std::array::from_fn::<_, 3, _>(|_| ActuatorKinematics::default());
            let mut low = f64::INFINITY;
            let mut high = f64::NEG_INFINITY;
            while data.time < options.duration {
                for velocity in &mut data.qvel {
                    *velocity *= decay;
                }
                data.kinematics(model);
                data.inertia_and_bias(model);
                data.tendon_passive(model);
                data.factor.copy_from(&data.mass);
                factor(&mut data.factor)?;
                data.applied_force.fill(0.);
                data.compute_actuator_transmission(model, actuator, &mut transmission);
                transmission[0].add_force(&mut data.applied_force, 1.);
                data.candidate.copy_from_slice(&data.applied_force);
                solve_factored(&data.factor, &mut data.candidate);
                let acceleration = dot(&data.candidate, &data.candidate).sqrt();
                let mut load = direction * options.acceleration / acceleration.max(1e-15);
                if options.maximum_force > 0. {
                    let norm = dot(&data.applied_force, &data.applied_force).sqrt() * load.abs();
                    if norm > options.maximum_force {
                        load *= options.maximum_force / norm;
                    }
                }
                for force in &mut data.applied_force {
                    *force *= load;
                }
                let length = transmission[0].length;
                data.step(model)?;
                if data.time > options.duration - options.interval {
                    low = low.min(length);
                    high = high.max(length);
                }
            }
            extents[side] = [low, high];
        }
        let range = [extents[0][0], extents[1][1]];
        let width = range[1] - range[0];
        if !width.is_finite()
            || width <= 0.
            || extents
                .iter()
                .any(|[low, high]| high - low > options.tolerance * width)
        {
            return Err(format!(
                "Actuator length range failed to converge for {:?}",
                actuator.name
            ));
        }
        Ok(range)
    }

    fn reference_body_weights(&mut self, model: &Model) -> Vec<[f64; 2]> {
        // The contact regularizer uses the mean diagonal of each body's
        // inverse spatial inertia at qpos0, evaluated at its center of mass.
        let mut has_child = vec![false; model.bodies.len()];
        let tendon_armature: BTreeSet<_> = model
            .tendons
            .iter()
            .filter(|tendon| tendon.armature != 0.)
            .flat_map(|tendon| tendon.path.columns(model))
            .collect();
        for body in model.bodies.iter().skip(1) {
            has_child[body.parent] = true;
        }
        model
            .bodies
            .iter()
            .enumerate()
            .map(|(i, body)| {
                if body.weld == 0 {
                    return [0.; 2];
                }
                let parent = &model.bodies[body.parent];
                // Independent bodies with aligned sliders use a scalar inverse mass.
                if !has_child[i]
                    && (body.parent == 0 || parent.parent == 0 && parent.joints.is_empty())
                    && body.inertia.center.norm_squared() < 1e-30
                    && body.inertia.rotation.angle() < 1e-15
                    && !body.joints.is_empty()
                    && !body
                        .ancestors
                        .iter()
                        .any(|dof| tendon_armature.contains(dof))
                    && model.joints[body.joints.clone()].iter().all(|joint| {
                        joint.kind == JointKind::Slide
                            && joint.pos.norm_squared() < 1e-30
                            && joint
                                .axis
                                .iter()
                                .filter(|&&coordinate| coordinate.abs() > 1e-15)
                                .count()
                                == 1
                    })
                {
                    return [body.inertia.mass.recip(), 0.];
                }
                let point = self.body_poses[i]
                    .transform_point(&body.inertia.center.into())
                    .coords;
                let mut weight = [0.; 2];
                for axis in 0..3 {
                    for (component, sum) in weight.iter_mut().enumerate() {
                        self.joint_row.fill(0.);
                        for &dof in &body.ancestors {
                            let (linear, angular) = self.jacobian_column(dof, point);
                            self.joint_row[dof] = if component == 0 {
                                linear[axis]
                            } else {
                                angular[axis]
                            };
                        }
                        self.candidate.copy_from_slice(&self.joint_row);
                        solve_factored(&self.factor, &mut self.candidate);
                        *sum += dot(&self.joint_row, &self.candidate) / 3.;
                    }
                }
                weight
            })
            .collect()
    }

    fn actuator_derivatives(&self, model: &Model, id: usize) -> (f64, f64) {
        let actuator = &model.actuators[id];
        let within_range = |force: f64, range: Option<[f64; 2]>, tolerance: f64| {
            range.is_none_or(|[low, high]| {
                force > low + tolerance * low.abs() && force < high - tolerance * high.abs()
            })
        };
        let target_unsaturated = match actuator.transmission.target() {
            Some(Transmission::Joint(id)) => within_range(
                self.joint_actuator_force[model.joints[id].dof],
                model.joints[id].force_range,
                0.,
            ),
            Some(Transmission::Tendon(id)) => within_range(
                self.tendons[id].electrical_actuator_force,
                model.tendons[id].force_range,
                1e-10,
            ),
            None => true,
        };
        let force = &self.actuator_force[actuator.outputs()];
        if actuator.gain_kind == GainKind::DcMotor {
            let motor = self.motor_force[id];
            let electrical =
                if target_unsaturated && within_range(motor.electrical, actuator.force_range, 0.) {
                    motor.electrical_slope
                } else {
                    0.
                };
            return (electrical + motor.mechanical_slope, 0.);
        }
        let unsaturated = if actuator.gain_kind == GainKind::So3 {
            actuator
                .force_range
                .is_none_or(|[_, max]| dot(force, force) < max * max)
        } else {
            target_unsaturated && within_range(force[0], actuator.force_range, 0.)
        };
        if unsaturated {
            (
                self.actuator_velocity_derivative[id],
                self.actuator_position_derivative[id],
            )
        } else {
            (0., 0.)
        }
    }

    fn actuator_force_terms(
        &self,
        actuator: &Actuator,
        input: f64,
        length: f64,
        velocity: f64,
    ) -> (f64, f64, f64) {
        if actuator.gain_kind == GainKind::Fixed && actuator.bias_kind == BiasKind::None {
            return (actuator.gain[0], 0., 0.);
        }
        let acceleration = actuator.reference_acceleration.unwrap_or(0.);
        let (gain, gain_slope) = match actuator.gain_kind {
            GainKind::Fixed => (actuator.gain[0], 0.),
            GainKind::User => (1., 0.),
            GainKind::Affine => {
                let [offset, position, speed, ..] = actuator.gain;
                (offset + position * length + speed * velocity, speed)
            }
            GainKind::Muscle => muscle::gain(
                length,
                velocity,
                actuator.length_ranges[0],
                acceleration,
                &actuator.gain,
            ),
            GainKind::Pid | GainKind::DcMotor | GainKind::So3 => {
                unreachable!("controller uses its own inputs")
            }
        };
        let (bias, bias_slope) = match actuator.bias_kind {
            BiasKind::None | BiasKind::User => (0., 0.),
            BiasKind::Affine => {
                let [offset, position, speed, ..] = actuator.bias;
                (offset + position * length + speed * velocity, speed)
            }
            BiasKind::Muscle => (
                muscle::bias(
                    length,
                    actuator.length_ranges[0],
                    acceleration,
                    &actuator.bias,
                ),
                0.,
            ),
            BiasKind::DcMotor | BiasKind::So3 => unreachable!("actuator computes its own bias"),
        };
        (gain, bias, gain_slope * input + bias_slope)
    }

    fn orientation_force(&mut self, actuator: &Actuator, controls: [f64; 4], timestep: f64) {
        let target = if actuator.control_spec == 2 {
            read_quaternion(&controls)
        } else {
            let mut setpoint = Vec3::from_column_slice(&controls[..3]);
            if let Some(activation) = &actuator.activation {
                for (k, value) in setpoint.iter_mut().enumerate() {
                    let slot = activation.index + k;
                    self.act_rate[slot] = *value;
                    let state = self.act[slot];
                    *value = if activation.early {
                        activation.advance(state, *value, timestep)
                    } else {
                        state
                    };
                }
            }
            UnitQuaternion::from_scaled_axis(setpoint)
        };
        let states = &self.actuator_kinematics[actuator.outputs()];
        let current = UnitQuaternion::from_scaled_axis(Vec3::new(
            states[0].length,
            states[1].length,
            states[2].length,
        ));
        let error = (current.inverse() * target).scaled_axis();
        for (k, output) in actuator.outputs().enumerate() {
            self.actuator_force[output] = actuator.gain[0] * error[k]
                + actuator.bias[0]
                + actuator.bias[2] * states[k].velocity(&self.qvel);
        }
    }

    fn pid_force(
        &mut self,
        model: &Model,
        actuator: &Actuator,
        controls: &[f64],
        length: f64,
        length_rate: f64,
    ) -> f64 {
        let mut command = [0.; 3];
        let mut input = controls.iter();
        for (flag, value) in [1, 2, 4].into_iter().zip(&mut command) {
            if actuator.control_spec & flag != 0 {
                *value = *input.next().unwrap();
            }
        }
        let [mut position, velocity, feedforward] = command;
        let period = actuator.rotational_period(model);
        let integral_gain = actuator.gain[0];
        let mut integral = 0.;
        if let Some(activation) = &actuator.activation {
            let mut slot = activation.index;
            let slew = activation.parameters[1];
            if slew > 0. {
                let previous = self.act[slot];
                let delta = slew * model.timestep;
                position = wrap_setpoint(position, previous, period)
                    .clamp(previous - delta, previous + delta);
                self.act_rate[slot] = (position - previous) / model.timestep;
                slot += 1;
            }
            if integral_gain > 0. {
                let state = self.act[slot];
                let limit = activation.parameters[0];
                let mut error = wrap_setpoint(position, length, period) - length;
                if limit > 0. {
                    if state >= limit {
                        error = error.min(0.);
                    } else if state <= -limit {
                        error = error.max(0.);
                    }
                }
                self.act_rate[slot] = error;
                integral = if activation.early {
                    activation.advance(state, error, model.timestep)
                } else {
                    state
                };
            }
        }
        position = wrap_setpoint(position, length, period);
        let [offset, kp, kv, ..] = actuator.bias;
        -kp * position - kv * velocity
            + feedforward
            + integral_gain * integral
            + (offset + kp * length + kv * length_rate)
    }

    fn prepare_smooth_dynamics(&mut self, model: &Model) {
        self.inertia_and_bias(model);
        self.flex_passive(model);
        self.tendon_passive(model);
        self.add_fluid_forces(model);
        self.prepare_rigid_contacts(model);
        self.update_body_transmissions(model);
    }

    fn finish_smooth_dynamics(
        &mut self,
        model: &Model,
        callback: &mut Option<&mut UserActuatorCallback>,
    ) {
        self.actuation(model, callback.as_deref_mut());
        for i in 0..self.qvel.len() {
            self.smooth_force[i] =
                self.passive[i] - self.bias[i] + self.applied_force[i] + self.candidate[i];
        }
        self.joint_actuator_force.copy_from_slice(&self.candidate);
        for (id, body) in model.bodies.iter().enumerate().skip(1) {
            let [fx, fy, fz, tx, ty, tz] = self.applied_body_wrenches[id];
            if self.applied_body_wrenches[id] == [0.; 6] || body.ancestors.is_empty() {
                continue;
            }
            let force = Vec3::new(fx, fy, fz);
            let torque = Vec3::new(tx, ty, tz);
            let center = self.body_poses[id]
                .transform_point(&body.inertia.center.into())
                .coords;
            for &dof in &body.ancestors {
                self.smooth_force[dof] += self.wrench_projection(dof, force, torque, center);
            }
        }
        if let Some(drag) = self.drag {
            let pose = &self.body_poses[drag.body];
            let offset = pose.rotation * drag.local_point;
            let point = pose.translation.vector + offset;
            let velocity = self.motion[drag.body].translated(offset).velocity;
            let force = 50. * (drag.target - point) - 8. * velocity;
            let force = force.cap_magnitude(150.);
            for &joint in &model.bodies[drag.body].ancestors {
                let linear = self.jacobian_column(joint, point).0;
                self.smooth_force[joint] += linear.dot(&force);
            }
        }
    }

    fn user_actuator_context<'a>(
        &'a self,
        actuator_id: usize,
        actuator: &'a Actuator,
        stage: ActuatorStage,
    ) -> UserActuatorContext<'a> {
        let kinematics = &self.actuator_kinematics[actuator.output_start];
        UserActuatorContext {
            actuator_id,
            stage,
            parameters: match stage {
                ActuatorStage::Dynamics => &actuator.activation.as_ref().unwrap().parameters,
                ActuatorStage::Gain => &actuator.gain,
                ActuatorStage::Bias => &actuator.bias,
            },
            time: self.time,
            length: kinematics.length,
            velocity: kinematics.velocity(&self.qvel),
            qpos: &self.qpos,
            qvel: &self.qvel,
            activation: actuator
                .activation
                .as_ref()
                .map_or(&[][..], |act| &self.act[act.index..act.index + act.count]),
            ctrl: &self.ctrl,
        }
    }

    fn actuation(&mut self, model: &Model, mut callback: Option<&mut UserActuatorCallback>) {
        self.actuator_force.fill(0.);
        self.act_rate.fill(0.);
        self.motor_force.fill(dcmotor::Force::default());
        self.candidate.fill(0.);
        for tendon in &mut self.tendons {
            tendon.actuator_force = 0.;
            tendon.electrical_actuator_force = 0.;
        }
        if !model.actuation_enabled {
            return;
        }
        if let Some(callback) = callback.as_deref_mut() {
            // Native evaluates all activation callbacks before any gain or bias callbacks.
            let mut rates = std::mem::take(&mut self.act_rate);
            for (id, actuator) in model.actuators.iter().enumerate() {
                if self.actuator_asleep(id) || model.disables_actuator(actuator) {
                    continue;
                }
                if let Some(act) = &actuator.activation
                    && act.kind == crate::mjcf::ActivationKind::User
                {
                    callback.evaluate(
                        self.user_actuator_context(id, actuator, ActuatorStage::Dynamics),
                        &mut rates[act.index..act.index + act.count],
                    );
                }
            }
            self.act_rate = rates;
        }
        for (id, actuator) in model.actuators.iter().enumerate() {
            if self.actuator_asleep(id) {
                self.actuator_position_derivative[id] = 0.;
                self.actuator_velocity_derivative[id] = 0.;
                continue;
            }
            if actuator.instance.is_some() || model.disables_actuator(actuator) {
                continue;
            }
            let output = actuator.output_start;
            let count = actuator.control_count();
            let mut controls = [0.; 4];
            let input = &mut controls[..count];
            if actuator.sampling.delay != 0.
                && let Some(Some(history)) = self.control_history.get(id)
            {
                history.read(actuator.sampling, self.time, input);
            } else {
                let start = actuator.control_start;
                input.copy_from_slice(&self.ctrl[start..start + count]);
            }
            if model.clamp_control {
                for (control, limit) in input.iter_mut().zip(actuator.control_limits) {
                    if let Some([low, high]) = limit {
                        *control = control.clamp(low, high);
                    }
                }
            }
            if actuator.gain_kind == GainKind::So3 {
                self.actuator_position_derivative[id] = actuator.bias[1];
                self.actuator_velocity_derivative[id] = actuator.bias[2];
                self.orientation_force(actuator, controls, model.timestep);
                continue;
            }
            let length = self.actuator_kinematics[output].length;
            let velocity = self.actuator_kinematics[output].velocity(&self.qvel);
            if actuator.gain_kind == GainKind::Pid {
                self.actuator_position_derivative[id] = actuator.bias[1];
                self.actuator_velocity_derivative[id] = actuator.bias[2];
                self.actuator_force[output] =
                    self.pid_force(model, actuator, &controls[..count], length, velocity);
                continue;
            }
            if actuator.gain_kind == GainKind::DcMotor {
                let activation = actuator.activation.as_ref().unwrap();
                let slots = activation.index..activation.index + activation.count;
                let force = dcmotor::evaluate(
                    actuator,
                    length,
                    velocity,
                    &controls[..count],
                    &self.act[slots.clone()],
                    &mut self.act_rate[slots],
                    model.timestep,
                );
                self.actuator_force[output] = force.electrical;
                self.motor_force[id] = force;
                continue;
            }
            let control = controls[0];
            let period = actuator.rotational_period(model);
            let input = if let Some(activation) = &actuator.activation {
                let index = activation.index + activation.count - 1;
                let state = self.act[index];
                let command = if matches!(
                    activation.kind,
                    crate::mjcf::ActivationKind::Filter | crate::mjcf::ActivationKind::FilterExact
                ) {
                    wrap_setpoint(control, state, period)
                } else {
                    control
                };
                let rate = if activation.kind == crate::mjcf::ActivationKind::User {
                    self.act_rate[index]
                } else {
                    activation.rate(state, command)
                };
                self.act_rate[index] = rate;
                if activation.early {
                    activation.advance(state, rate, model.timestep)
                } else {
                    state
                }
            } else {
                control
            };
            let input = if period > 0. {
                wrap_setpoint(input, length, period)
            } else {
                input
            };
            let (mut gain, mut bias, velocity_derivative) =
                self.actuator_force_terms(actuator, input, length, velocity);
            if let Some(callback) = callback.as_deref_mut() {
                if actuator.gain_kind == GainKind::User {
                    callback.evaluate(
                        self.user_actuator_context(id, actuator, ActuatorStage::Gain),
                        std::slice::from_mut(&mut gain),
                    );
                }
                if actuator.bias_kind == BiasKind::User {
                    callback.evaluate(
                        self.user_actuator_context(id, actuator, ActuatorStage::Bias),
                        std::slice::from_mut(&mut bias),
                    );
                }
            }
            self.actuator_velocity_derivative[id] = velocity_derivative;
            self.actuator_position_derivative[id] = if actuator.gain_kind == GainKind::Affine {
                actuator.gain[1] * input
            } else {
                0.
            } + if actuator.bias_kind == BiasKind::Affine {
                actuator.bias[1]
            } else {
                0.
            };
            self.actuator_force[output] = gain * input + bias;
        }
        for (i, controller) in model.controllers.iter().enumerate() {
            controller.compute(model, self, i);
        }
        for actuator in &model.actuators {
            if let ActuatorTransmission::Tendon(id) = actuator.transmission {
                self.tendons[id].actuator_force += self.actuator_force[actuator.output_start];
            }
        }
        for (id, actuator) in model.actuators.iter().enumerate() {
            if self.actuator_asleep(id) {
                continue;
            }
            let output = actuator.output_start;
            if let ActuatorTransmission::Tendon(tendon) = actuator.transmission
                && let Some([low, high]) = model.tendons[tendon].force_range
            {
                let total = self.tendons[tendon].actuator_force;
                if total != 0. {
                    self.actuator_force[output] *= total.clamp(low, high) / total;
                }
            }
            if let Some([a, b]) = actuator.force_range {
                if actuator.gain_kind == GainKind::So3 {
                    let forces = &mut self.actuator_force[actuator.outputs()];
                    let norm = Vec3::from_column_slice(forces).norm();
                    if norm > b {
                        let scale = b / norm;
                        forces.iter_mut().for_each(|force| *force *= scale);
                    }
                } else {
                    self.actuator_force[output] = self.actuator_force[output].clamp(a, b);
                }
            }
            if let ActuatorTransmission::Tendon(tendon) = actuator.transmission {
                self.tendons[tendon].electrical_actuator_force += self.actuator_force[output];
            }
            self.actuator_force[output] += self.motor_force[id].mechanical;
            for output in actuator.outputs() {
                self.actuator_kinematics[output]
                    .add_force(&mut self.candidate, self.actuator_force[output]);
            }
        }
        for tendon in &mut self.tendons {
            tendon.actuator_force = 0.;
        }
        for actuator in &model.actuators {
            if let ActuatorTransmission::Tendon(id) = actuator.transmission {
                self.tendons[id].actuator_force += self.actuator_force[actuator.output_start];
            }
        }
        if !model.actuators.is_empty() {
            for joint in &model.joints {
                if joint.actuator_gravity_compensation {
                    for dof in joint.dofs() {
                        self.candidate[dof] += self.gravity_compensation[dof];
                    }
                }
                if let Some([lo, hi]) = joint.force_range {
                    self.candidate[joint.dof] = self.candidate[joint.dof].clamp(lo, hi);
                }
            }
        }
    }

    fn contact_rows(&mut self, model: &Model) -> bool {
        self.dual_force.clear();
        self.rows.clear();
        self.constraints.clear();
        self.constraint_trees.clear();
        if let Some(sleep) = &mut self.sleep {
            sleep.passive_contact_roots.clear();
            sleep.flex_contact_woke = false;
        }
        if let Some(contacts) = &mut self.contact_loads {
            contacts.clear();
        }
        if let Some(rows) = &mut self.wrench_rows {
            rows.clear();
        }
        self.joint_limit_rows.fill(None);
        for tendon in &mut self.tendons {
            tendon.limit_row = None;
            tendon.limit_impedance = None;
        }
        if !model.constraints_enabled {
            return false;
        }
        if model.equalities_enabled {
            if self.wake_flex_equalities(model) {
                return true;
            }
            self.add_equality_rows(model);
        }
        if model.contacts.enabled {
            self.add_contact_rows(model);
            self.add_flex_plane_rows(model);
            self.add_flex_element_rows(model);
            self.add_flex_pair_rows(model);
            if self
                .sleep
                .as_ref()
                .is_some_and(|sleep| sleep.flex_contact_woke)
            {
                return true;
            }
        }
        self.add_joint_rows(model);
        self.add_tendon_rows(model);
        self.wake_constraint_islands(model)
    }

    fn prepare_rigid_contacts(&mut self, model: &Model) {
        self.contacts.clear();
        if model.constraints_enabled && model.contacts.enabled {
            loop {
                self.collect_contacts(model);
                if !self.wake_sleeping_contacts(model) {
                    break;
                }
                self.contacts.clear();
            }
        }
    }

    fn collect_contacts(&mut self, model: &Model) {
        for (index, pair) in model.contacts.explicit.iter().enumerate() {
            let [a, b] = pair.geoms;
            let margin = model
                .contacts
                .overrides
                .margin(pair.parameters.softness.margin)
                + pair.parameters.gap;
            self.collide_geoms(model, a, b, margin, Some(index));
        }
        for (i, a) in model.geoms.iter().enumerate() {
            if a.contype == 0 && a.conaffinity == 0 {
                continue;
            }
            let body_a = &model.bodies[a.body];
            for (j, b) in model.geoms.iter().enumerate().skip(i + 1) {
                let body_b = &model.bodies[b.body];
                if body_a.weld == body_b.weld
                    || (model.contacts.filter_parent
                        && body_a.weld != 0
                        && body_b.weld != 0
                        && (model.bodies[model.bodies[body_a.weld].parent].weld == body_b.weld
                            || model.bodies[model.bodies[body_b.weld].parent].weld == body_a.weld))
                    || (a.contype & b.conaffinity == 0 && b.contype & a.conaffinity == 0)
                    || self.explicit_geoms.contains(&(i, j))
                    || model
                        .contacts
                        .excludes
                        .binary_search_by_key(&body_signature(a.body, b.body), |exclude| {
                            exclude.signature
                        })
                        .is_ok()
                {
                    continue;
                }
                let margin = model
                    .contacts
                    .overrides
                    .margin(a.softness.margin + b.softness.margin)
                    + a.gap
                    + b.gap;
                self.collide_geoms(model, i, j, margin, None);
            }
        }
    }

    fn collide_geoms(
        &mut self,
        model: &Model,
        a: usize,
        b: usize,
        margin: f64,
        explicit: Option<usize>,
    ) {
        if !self.can_collide_while_sleeping(model, [model.geoms[a].body, model.geoms[b].body]) {
            return;
        }
        let start = self.contacts.len();
        let poses = [self.geom_poses[a], self.geom_poses[b]];
        Self::discrete_contacts(model, [a, b], poses, margin, |contact| {
            self.contacts.push(ContactPair {
                a,
                b,
                explicit,
                contact,
                speculative: false,
            });
        });
        if model.speculative_enabled && model.nativeccd_enabled {
            self.speculative_contacts(model, [a, b], explicit, start);
        }
    }

    fn discrete_contacts(
        model: &Model,
        [a, b]: [usize; 2],
        [p, q]: [Pose; 2],
        margin: f64,
        mut add: impl FnMut(Contact),
    ) {
        let mesh_pair = match (model.geoms[a].shape, model.geoms[b].shape) {
            (Shape::Plane, Shape::Mesh(mesh)) => Some((&p, &q, mesh, 1.)),
            (Shape::Mesh(mesh), Shape::Plane) => Some((&q, &p, mesh, -1.)),
            _ => None,
        };
        if let Some((plane, geom, mesh, sign)) = mesh_pair {
            plane_mesh(
                plane,
                geom,
                &model.meshes[mesh].vertices,
                &model.mesh_frames[mesh],
                margin,
                |mut contact| {
                    contact.normal *= sign;
                    add(contact);
                },
            );
            return;
        }
        if !model.nativeccd_enabled && legacy_ccd::collide(model, [a, b], [p, q], margin, &mut add)
        {
            return;
        }
        if model.nativeccd_enabled
            && model.multiccd_enabled
            && convex_manifold::collide(model, [a, b], [&p, &q], margin, &mut add)
        {
            return;
        }
        collide(
            &model.geoms[a],
            &model.geoms[b],
            &p,
            &q,
            &model.heightfields,
            margin,
            add,
        );
    }

    fn add_contact_rows(&mut self, model: &Model) {
        for i in 0..self.contacts.len() {
            let parameters = self.contacts[i].parameters(model);
            let ContactPair {
                a,
                b,
                explicit,
                contact,
                speculative,
            } = self.contacts[i];
            let ga = &model.geoms[a];
            let gb = &model.geoms[b];
            let tangent_hint = match (ga.shape, gb.shape, speculative) {
                (Shape::Plane, Shape::Capsule, false) => {
                    Some(self.geom_poses[b].rotation * Vec3::z())
                }
                (Shape::Capsule, Shape::Plane, false) => {
                    Some(self.geom_poses[a].rotation * Vec3::z())
                }
                _ => None,
            };
            self.add_contact_input(
                model,
                ContactInput {
                    contact,
                    speculative,
                    sides: [&[(ga.body, 1.)], &[(gb.body, 1.)]],
                    objects: [
                        sensors::ContactObject::Geom(a),
                        sensors::ContactObject::Geom(b),
                    ],
                    parameters,
                    tangent_hint,
                    surface_velocity: self.relative_surface_velocity(model, [a, b], contact.point),
                    self_collision: false,
                    passive_flex: false,
                    rods: [None; 2],
                    friction_reference: explicit.map_or([0.; 2], |pair| {
                        model.contacts.explicit[pair].friction_reference
                    }),
                },
            );
        }
    }

    fn add_contact_input(&mut self, model: &Model, input: ContactInput<'_>) {
        let ContactInput {
            contact,
            speculative,
            sides,
            objects,
            parameters,
            tangent_hint,
            surface_velocity: (surface_linear, surface_angular),
            friction_reference,
            self_collision,
            passive_flex,
            rods,
        } = input;
        if self.wake_flex_contact(model, objects) {
            return;
        }
        if passive_flex {
            self.record_passive_contact_for_sleep(model, sides);
        }
        let tangent = sensors::contact_tangent(contact.normal, tangent_hint);
        let record = self.begin_contact_load(model, contact, objects, tangent);
        let bodies = sides
            .iter()
            .flat_map(|side| side.iter().map(|&(body, _)| body))
            .chain(rods.into_iter().flatten().flat_map(|rod| {
                rod.flex.elements[2 * rod.element..2 * rod.element + 2]
                    .iter()
                    .map(|&vertex| rod.flex.vertices[vertex].0)
            }));
        let twist_dofs = rods.into_iter().flatten().filter_map(|rod| {
            let chain = rod.flex.elasticity.rod_chain.as_ref()?;
            let (edge, _) = chain.elements[rod.element]?;
            chain.joints[edge].map(|joint| model.joints[joint].dof)
        });
        let first_weld = model.bodies[sides[0][0].0].weld;
        let has_dynamics = !(twist_dofs.clone().next().is_none()
            && (bodies
                .clone()
                .all(|body| model.bodies[body].weld == first_weld)
                || bodies
                    .clone()
                    .all(|body| model.bodies[body].ancestors.is_empty())));
        let overrides = &model.contacts.overrides;
        let (mut softness, friction) = if overrides.enabled {
            (overrides.softness, overrides.friction)
        } else {
            (parameters.softness, parameters.friction)
        };
        if self_collision {
            softness.margin = 0.;
        }
        let in_gap = !speculative && contact.distance >= softness.margin;
        let responds = has_dynamics
            && if passive_flex {
                model.springs_enabled || model.dampers_enabled
            } else {
                !in_gap || parameters.adhesion != 0.
            };
        if !responds && self.contact_fields & crate::sensor::ContactField::VELOCITY == 0 {
            return;
        }
        self.field.fill((Vec3::zeros(), Vec3::zeros()));
        for (side, sign) in sides.into_iter().zip([-1., 1.]) {
            for &(body, weight) in side {
                let scale = sign * weight;
                for &joint in &model.bodies[body].ancestors {
                    let (linear, angular) = self.jacobian_column(joint, contact.point);
                    self.field[joint].0 += scale * linear;
                    self.field[joint].1 += scale * angular;
                }
            }
        }
        for (rod, sign) in rods.into_iter().zip([-1., 1.]) {
            if let Some(rod) = rod {
                self.adjust_rod_contact(model, rod, contact, sign);
            }
        }
        self.record_contact_velocity(record);
        if !responds {
            return;
        }
        for (output, (column, _)) in self.joint_row.iter_mut().zip(&self.field) {
            *output = column.dot(&contact.normal);
        }
        if passive_flex {
            self.add_passive_flex_contact(model, sides, contact.distance);
            return;
        }
        let friction = friction.map(|value| value.max(1e-5));
        let weight = sides
            .iter()
            .flat_map(|side| side.iter())
            .map(|&(body, weight)| weight * self.body_inverse_weight0[body][0])
            .sum();
        let first_row = self.constraints.len();
        let adhesion = parameters.adhesion;
        if adhesion != 0. && (model.springs_enabled || model.dampers_enabled) {
            for (dof, &normal) in self.joint_row.iter().enumerate() {
                self.passive[dof] -= adhesion * normal;
                self.smooth_force[dof] -= adhesion * normal;
            }
        }
        let position = contact.distance - softness.margin;
        let impedance = Self::position_impedance(softness, position);
        let mut frame = None;
        if parameters.dimension == 1 || in_gap {
            if let Some(row) = self.add_position_row_with_impedance(
                softness,
                position,
                model,
                ConstraintKind::FrictionlessContact,
                Some(weight),
                impedance,
                0.,
            ) {
                row.acceleration += adhesion / row.inverse_regularizer;
            }
        } else {
            let bitangent = contact.normal.cross(&tangent);
            frame = Some(sensors::ContactFriction {
                coefficients: friction,
                pyramid: !model.contacts.elliptic,
            });
            let directions = [tangent, bitangent, contact.normal, tangent, bitangent];
            let surface_speed = [
                tangent.dot(&surface_linear),
                bitangent.dot(&surface_linear),
                contact.normal.dot(&surface_angular),
                0.,
                0.,
            ];
            let dimension = parameters.dimension as usize;
            let friction_count = dimension - 1;
            let impedance_ratio = model.contacts.impedance_ratio.max(1e-15);
            if model.contacts.elliptic {
                let normal = self
                    .add_position_row_with_impedance(
                        softness,
                        position,
                        model,
                        ConstraintKind::EllipticContact {
                            dimension,
                            mu: friction[0] / impedance_ratio.sqrt(),
                        },
                        Some(weight),
                        impedance,
                        0.,
                    )
                    .expect("elliptic contact normal row");
                normal.acceleration += adhesion / normal.inverse_regularizer;
                let inverse_regularizer = normal.inverse_regularizer * impedance_ratio;
                let mut tangential_softness = softness;
                if !overrides.enabled && friction_reference != [0.; 2] {
                    tangential_softness.reference = friction_reference;
                }
                for axis in 0..friction_count {
                    for (output, (linear, angular)) in self.joint_row.iter_mut().zip(&self.field) {
                        *output = if axis < 2 { linear } else { angular }.dot(&directions[axis]);
                    }
                    let row = self
                        .add_position_row_with_impedance(
                            tangential_softness,
                            0.,
                            model,
                            ConstraintKind::EllipticFriction(friction[axis]),
                            None,
                            impedance,
                            surface_speed[axis],
                        )
                        .expect("elliptic contact friction row");
                    row.inverse_regularizer =
                        inverse_regularizer * (friction[axis] / friction[0]).powi(2);
                }
                self.mark_contact_trees(model, bodies, twist_dofs, first_row);
                self.finish_contact_load(record, first_row, adhesion, frame);
                return;
            }
            let mu2 = friction[0].powi(2);
            // MuJoCo scales the first pyramid row's regularizer and uses it for all edges.
            let pyramid_scale = 2. * mu2 / impedance_ratio;
            let mut diagonal = (!model.exact_constraint_diagonal).then_some(weight * (1. + mu2));
            self.auxiliary_row.copy_from_slice(&self.joint_row);
            // Each pair of opposing edges supplies two equal shares of the normal pull.
            let edge_adhesion = adhesion / (2. * f64::from(parameters.dimension - 1));
            for (axis, (direction, coefficient)) in directions
                .into_iter()
                .zip(friction)
                .enumerate()
                .take(parameters.dimension as usize - 1)
            {
                for sign in [1., -1.] {
                    for ((output, normal), (linear, angular)) in self
                        .joint_row
                        .iter_mut()
                        .zip(&self.auxiliary_row)
                        .zip(&self.field)
                    {
                        let column = if axis < 2 { linear } else { angular };
                        *output = normal + sign * coefficient * column.dot(&direction);
                    }
                    if axis == 0 && sign > 0. {
                        diagonal = Some(self.constraint_inverse_weight(model, diagonal));
                    }
                    if let Some(row) = self.add_position_row_with_impedance(
                        softness,
                        position,
                        model,
                        ConstraintKind::ContactPyramid(pyramid_scale),
                        diagonal,
                        impedance,
                        sign * coefficient * surface_speed[axis],
                    ) {
                        row.acceleration += edge_adhesion / row.inverse_regularizer;
                    }
                }
            }
        }
        self.mark_contact_trees(model, bodies, twist_dofs, first_row);
        self.finish_contact_load(record, first_row, adhesion, frame);
    }

    fn relative_surface_velocity(
        &self,
        model: &Model,
        geoms: [usize; 2],
        point: Vec3,
    ) -> (Vec3, Vec3) {
        let [(va, wa), (vb, wb)] = geoms.map(|id| self.geom_surface_velocity(model, id, point));
        (vb - va, wb - wa)
    }

    fn geom_surface_velocity(&self, model: &Model, id: usize, point: Vec3) -> (Vec3, Vec3) {
        let pose = &self.geom_poses[id];
        let local = &model.geoms[id].surface_velocity;
        let angular = pose.rotation * Vec3::from_column_slice(&local[3..]);
        let linear = pose.rotation * Vec3::from_column_slice(&local[..3])
            + angular.cross(&(point - pose.translation.vector));
        (linear, angular)
    }

    fn add_joint_rows(&mut self, model: &Model) {
        for (id, joint) in model.joints.iter().enumerate() {
            if model.friction_loss_enabled {
                for dof in joint.dofs() {
                    let parameters = model.dofs[dof];
                    if parameters.friction_loss <= 0. {
                        continue;
                    }
                    self.joint_row.fill(0.);
                    self.joint_row[dof] = 1.;
                    self.add_position_row(
                        parameters.friction,
                        0.,
                        model,
                        ConstraintKind::FrictionLoss(parameters.friction_loss),
                        Some(self.inverse_weight0[dof]),
                    );
                }
            }
            let Some([lo, hi]) = joint.range.filter(|_| model.limits_enabled) else {
                continue;
            };
            let q = joint.qpos;
            if matches!(joint.kind, JointKind::Ball) {
                let rotation = read_quaternion(&self.qpos[q..q + 4]);
                let distance = hi - rotation.angle();
                if distance < joint.softness.margin
                    && let Some(axis) = rotation.axis()
                {
                    self.joint_row.fill(0.);
                    for (dof, component) in joint.dofs().zip(axis.iter()) {
                        self.joint_row[dof] = -component;
                    }
                    self.add_joint_limit(id, joint.dof, joint.softness, distance, model);
                }
            } else {
                for (distance, sign) in [(self.qpos[q] - lo, 1.), (hi - self.qpos[q], -1.)] {
                    if distance >= joint.softness.margin {
                        continue;
                    }
                    self.joint_row.fill(0.);
                    self.joint_row[joint.dof] = sign;
                    self.add_joint_limit(id, joint.dof, joint.softness, distance, model);
                }
            }
        }
    }

    fn add_joint_limit(
        &mut self,
        joint: usize,
        dof: usize,
        softness: Softness,
        distance: f64,
        model: &Model,
    ) {
        let index = self.constraints.len();
        self.add_position_row(
            softness,
            distance,
            model,
            ConstraintKind::Limit,
            Some(self.inverse_weight0[dof]),
        );
        if self.constraints.len() > index {
            self.joint_limit_rows[joint].get_or_insert((index, distance - softness.margin));
        }
    }

    fn add_position_row(
        &mut self,
        softness: Softness,
        distance: f64,
        model: &Model,
        kind: ConstraintKind,
        inverse_weight: Option<f64>,
    ) {
        let position = distance - softness.margin;
        let impedance = Self::position_impedance(softness, position);
        self.add_position_row_with_impedance(
            softness,
            position,
            model,
            kind,
            inverse_weight,
            impedance,
            0.,
        );
    }

    fn position_impedance(softness: Softness, position: f64) -> f64 {
        let [low, high, width, mid, power] = softness.impedance;
        let power = power.max(1.);
        let low = low.clamp(0.0001, 0.9999);
        let high = high.clamp(0.0001, 0.9999);
        let fraction = (position.abs() / width.max(1e-15)).min(1.);
        let mid = mid.clamp(0.0001, 0.9999);
        let curve = if fraction < mid {
            fraction.powf(power) / mid.powf(power - 1.)
        } else {
            1. - (1. - fraction).powf(power) / (1. - mid).powf(power - 1.)
        };
        if width <= 1e-15 {
            (low + high) * 0.5
        } else {
            low + (high - low) * curve
        }
    }

    fn add_position_row_with_impedance(
        &mut self,
        softness: Softness,
        position: f64,
        model: &Model,
        kind: ConstraintKind,
        inverse_weight: Option<f64>,
        impedance: f64,
        surface_velocity: f64,
    ) -> Option<&mut Constraint> {
        if !kind.is_contact() && self.joint_row.iter().all(|x| x.abs() < 1e-14) {
            return None;
        }
        let constraint = self.position_constraint(
            softness,
            position,
            model,
            kind,
            inverse_weight,
            impedance,
            surface_velocity,
        );
        self.constraints.push(constraint);
        self.rows.extend_from_slice(&self.joint_row);
        self.constraints.last_mut()
    }

    fn position_constraint(
        &mut self,
        softness: Softness,
        position: f64,
        model: &Model,
        kind: ConstraintKind,
        inverse_weight: Option<f64>,
        impedance: f64,
        surface_velocity: f64,
    ) -> Constraint {
        let pyramid = matches!(kind, ConstraintKind::ContactPyramid(_));
        let elliptic_friction = matches!(kind, ConstraintKind::EllipticFriction(_));
        let velocity = dot(&self.joint_row, &self.qvel) + surface_velocity;
        let high = softness.impedance[1].clamp(0.0001, 0.9999);
        let [mut tau, ratio] = if (softness.reference[0] > 0.) != (softness.reference[1] > 0.) {
            [0.02, 1.]
        } else {
            softness.reference
        };
        let discrete = model.integrator == Integrator::Discrete;
        let dt = if discrete { model.timestep } else { 0. };
        let (mut stiffness, mut damping) = if tau > 0. {
            if model.reference_safety && !discrete {
                tau = tau.max(2. * model.timestep);
            }
            (
                1. / (high * tau * ratio).powi(2).max(1e-15),
                2. / (high * tau).max(1e-15),
            )
        } else {
            (-tau / high.powi(2), -ratio / high)
        };
        if elliptic_friction || matches!(kind, ConstraintKind::FrictionLoss(_)) {
            stiffness = 0.;
        }
        stiffness *= impedance;
        let excess = dt * dt * stiffness;
        if model.reference_safety
            && tau > 0.
            && excess > 1.
            && (kind.is_contact() || matches!(kind, ConstraintKind::Limit))
        {
            stiffness /= excess;
            let fmax = 0.9999 * (1. - impedance) / (impedance * (1. - 0.9999)).max(1e-15);
            damping = (damping / excess.sqrt()).min((fmax - 2.).max(0.) / dt);
        }
        let reference_scale = 1. / (1. + dt * (damping + dt * stiffness));
        let aref = (-damping * velocity - stiffness * (position + dt * velocity)) * reference_scale;
        let inverse_mass = if elliptic_friction {
            // The whole cone uses the normal regularizer, assigned after the row is built.
            0.
        } else if pyramid {
            inverse_weight.expect("pyramid regularization uses its first edge")
        } else {
            self.constraint_inverse_weight(model, inverse_weight)
        };
        let mut regularizer = ((1. - impedance) * inverse_mass / impedance).max(1e-15);
        if discrete {
            let minimum = ((1. - 0.9999) * inverse_mass / 0.9999).max(1e-15);
            regularizer = (regularizer * reference_scale).max(minimum);
        }
        if let ConstraintKind::ContactPyramid(scale) = kind {
            regularizer *= scale;
        }
        Constraint {
            acceleration: aref,
            inverse_regularizer: 1. / regularizer,
            reference_scale,
            kind,
            structural_trees: [0; 2],
        }
    }

    fn constraint_inverse_weight(&mut self, model: &Model, approximate: Option<f64>) -> f64 {
        let Some(weight) = approximate.filter(|_| !model.exact_constraint_diagonal) else {
            return self.exact_inverse_weight();
        };
        if model.integrator != Integrator::Discrete {
            return weight;
        }
        let mut bare = 0.;
        let mut effective = 0.;
        for (i, &entry) in self.joint_row.iter().enumerate() {
            bare += entry.powi(2) / self.mass[(i, i)].max(1e-15);
            effective += entry.powi(2) / self.discrete_diagonal[i].max(1e-15);
        }
        if bare > 1e-15 {
            weight * effective / bare
        } else {
            weight
        }
    }

    fn exact_inverse_weight(&mut self) -> f64 {
        // The squared norm of L^-1 Jᵀ equals J M^-1 Jᵀ for M = LLᵀ.
        for (i, &entry) in self.joint_row.iter().enumerate() {
            let correction = (0..i)
                .map(|j| self.factor[(i, j)] * self.candidate[j])
                .sum::<f64>();
            self.candidate[i] = (entry - correction) / self.factor[(i, i)];
        }
        dot(&self.candidate, &self.candidate)
    }

    fn solve_acceleration(
        &mut self,
        model: &Model,
        actuator_callback: &mut Option<&mut UserActuatorCallback>,
    ) -> Result<(), String> {
        let n = self.qvel.len();
        if n == 0 {
            if self.contact_fields != 0 {
                self.contact_rows(model);
            }
            return Ok(());
        }
        loop {
            self.factor.copy_from(&self.mass);
            if let Some(mut metric) = self.discrete_metric.take() {
                self.build_discrete_metric(model, &mut metric);
                self.discrete_metric = Some(metric);
            }
            factor(&mut self.factor)?;
            if !self.contact_rows(model) {
                break;
            }
            self.prepare_smooth_dynamics(model);
            self.finish_smooth_dynamics(model, actuator_callback);
        }
        if self.discrete_metric.is_some() {
            return self.solve_discrete_rows(model, !model.has_ipc_sheet());
        }
        self.solve_rows(model, None, true)
    }

    fn solve_discrete_rows(&mut self, model: &Model, constrained: bool) -> Result<(), String> {
        if let Some(mut metric) = self.discrete_metric.take() {
            // The row solver uses the effective inertia. Restore the physical
            // mass matrix afterward, including on a failed factorization.
            std::mem::swap(&mut self.mass, &mut metric);
            let result = self.solve_rows(model, Some(&metric), constrained);
            if result.is_ok() && constrained {
                for (dof, acceleration) in
                    self.free_body_accelerations(model, &self.mass, &self.smooth_force)
                {
                    self.acceleration[dof..dof + 6].copy_from_slice(acceleration.as_slice());
                }
            }
            std::mem::swap(&mut self.mass, &mut metric);
            self.discrete_metric = Some(metric);
            return result;
        }
        Ok(())
    }

    fn solve_rows(
        &mut self,
        model: &Model,
        bare_mass: Option<&DMatrix<f64>>,
        constrained: bool,
    ) -> Result<(), String> {
        let n = self.qvel.len();
        if let Some(physical_mass) = bare_mass {
            // Interpolated flex uses the backbone preconditioner even with Newton.
            // Its smooth acceleration is the iterate at the requested tolerance.
            let interpolated_stretch = model.uses_interpolated_stretch();
            if model.solver != Solver::ProjectedGaussSeidel
                && (interpolated_stretch
                    || ((model.solver == Solver::ConjugateGradient || model.noslip_iterations > 0)
                        && self.has_discrete_cg_couplings(model)))
            {
                self.solve_effective_pcg(
                    model,
                    physical_mass,
                    self.smooth_force.clone(),
                    interpolated_stretch,
                )?;
            } else {
                self.factor.copy_from(&self.mass);
                factor(&mut self.factor)?;
                self.acceleration.copy_from_slice(&self.smooth_force);
                solve_factored(&self.factor, &mut self.acceleration);
            }
        } else {
            self.acceleration.copy_from_slice(&self.smooth_force);
            solve_factored(&self.factor, &mut self.acceleration);
        }
        if let Some(sleep) = &mut self.sleep {
            // Native forward dynamics leaves the smooth acceleration of sleeping DOFs cached.
            sleep.cache_awake_accelerations(&self.acceleration);
            sleep.restore_sleeping_accelerations(&mut self.acceleration);
        }
        if let Some(ipc) = &mut self.ipc {
            ipc.smooth_acceleration.copy_from_slice(&self.acceleration);
        }
        if !constrained || self.constraints.is_empty() {
            return Ok(());
        }
        if model.solver == Solver::ProjectedGaussSeidel {
            return self.solve_pgs(model, bare_mass);
        }
        let smooth = (model.noslip_iterations > 0).then(|| self.acceleration.clone());
        let mut use_warmstart = false;
        if model.warmstart_enabled {
            for ((delta, &warm), &smooth) in self
                .candidate
                .iter_mut()
                .zip(&self.warmstart)
                .zip(&self.acceleration)
            {
                *delta = warm - smooth;
            }
            let inertia_cost = (0..n)
                .map(|i| {
                    let momentum = (0..n)
                        .map(|j| self.mass[(i, j)] * self.candidate[j])
                        .sum::<f64>();
                    0.5 * self.candidate[i] * momentum
                })
                .sum::<f64>();
            use_warmstart = inertia_cost + self.constraint_cost(&self.warmstart)
                <= self.constraint_cost(&self.acceleration);
        }
        for island in self.constraint_islands(model) {
            if use_warmstart {
                for &dof in &island.dofs {
                    self.acceleration[dof] = self.warmstart[dof];
                }
            }
            match model.solver {
                Solver::ConjugateGradient => self.solve_cg(model, &island, bare_mass)?,
                Solver::Newton => self.solve_newton(model, &island)?,
                Solver::ProjectedGaussSeidel => unreachable!("dual solver dispatched above"),
            }
        }
        if let Some(smooth) = smooth {
            self.solve_noslip(model, bare_mass, &smooth)?;
        } else if model.forward_inverse_enabled
            || self.wrench_rows.is_some()
            || self
                .contact_loads
                .as_ref()
                .is_some_and(|contacts| !contacts.is_empty())
        {
            self.store_primal_forces();
        }
        Ok(())
    }

    fn solve_newton(&mut self, model: &Model, island: &islands::Island) -> Result<(), String> {
        let dofs = &island.dofs;
        let n = dofs.len();
        let trace = dofs.iter().map(|&i| self.mass[(i, i)]).sum::<f64>();
        let scale = 1. / trace.max(1e-15);
        for iteration in 0..model.iterations {
            self.prepare_primal(island, true);
            let gradient = &self.gradient[..n];
            let candidate = &mut self.candidate[..n];
            let gradient_small = scale * dot(gradient, gradient).sqrt() < model.tolerance;
            if iteration > 0 && gradient_small {
                break;
            }
            factor_prefix(&mut self.factor, n)?;
            for (step, &gradient) in candidate.iter_mut().zip(gradient.iter()) {
                *step = -gradient;
            }
            solve_factored(&self.factor, candidate);
            let decrement = (-0.5 * scale * dot(gradient, candidate)).max(0.);
            if (iteration > 0 || gradient_small) && decrement < model.tolerance {
                break;
            }
            let (alpha, improvement) = self.step_primal(model, island, scale);
            if alpha == 0. || (improvement > 0. && improvement < model.tolerance) {
                break;
            }
        }
        Ok(())
    }

    fn prepare_primal(&mut self, island: &islands::Island, hessian: bool) {
        let dofs = &island.dofs;
        let nv = self.qvel.len();
        let gradient = &mut self.gradient[..dofs.len()];
        for (i, &row) in dofs.iter().enumerate() {
            let mut momentum = 0.;
            for (j, &column) in dofs.iter().enumerate() {
                let entry = self.mass[(row, column)];
                if hessian {
                    self.factor[(i, j)] = entry;
                }
                momentum += entry * self.acceleration[column];
            }
            gradient[i] = momentum - self.smooth_force[row];
        }
        self.line_rows.clear();
        for &id in &island.rows {
            let row = &self.rows[id * nv..(id + 1) * nv];
            let constraint = self.constraints[id];
            let residual = dofs
                .iter()
                .map(|&i| row[i] * self.acceleration[i])
                .sum::<f64>()
                - constraint.acceleration;
            self.line_rows.push((constraint, residual, 0.));
        }
        let mut index = 0;
        while index < island.rows.len() {
            let id = island.rows[index];
            let (constraint, residual, _) = self.line_rows[index];
            let dimension = constraint.block_len();
            if dimension > 1 {
                let cone = elliptic::evaluate(
                    self.line_rows[index..index + dimension]
                        .iter()
                        .map(|&(constraint, residual, _)| (constraint, residual)),
                );
                if cone.cost == 0. {
                    index += dimension;
                    continue;
                }
                let jacobian_column = |dof: usize| {
                    let mut column = elliptic::ConeVector::zeros();
                    for (target, &row) in column
                        .iter_mut()
                        .zip(&island.rows[index..index + dimension])
                    {
                        *target = self.rows[row * nv + dof];
                    }
                    column
                };
                for (i, &dof) in dofs.iter().enumerate() {
                    let column = jacobian_column(dof);
                    gradient[i] += cone.gradient.dot(&column);
                    if hessian {
                        let response = cone.hessian * column;
                        for (j, &other) in dofs[..=i].iter().enumerate() {
                            self.factor[(i, j)] += response.dot(&jacobian_column(other));
                        }
                    }
                }
                index += dimension;
                continue;
            }
            index += 1;
            let row = &self.rows[id * nv..(id + 1) * nv];
            let (slope, curvature) = constraint.derivatives(residual);
            if slope == 0. && curvature == 0. {
                continue;
            }
            for (i, &dof) in dofs.iter().enumerate() {
                gradient[i] += slope * row[dof];
                if hessian {
                    for (j, &column) in dofs[..=i].iter().enumerate() {
                        self.factor[(i, j)] += curvature * row[dof] * row[column];
                    }
                }
            }
        }
    }

    fn step_primal(&mut self, model: &Model, island: &islands::Island, scale: f64) -> (f64, f64) {
        let dofs = &island.dofs;
        let nv = self.qvel.len();
        let candidate = &self.candidate[..dofs.len()];
        let step_length = dot(candidate, candidate).sqrt();
        if step_length < 1e-15 {
            return (0., 0.);
        }

        for (&id, (_, _, direction)) in island.rows.iter().zip(&mut self.line_rows) {
            let row = &self.rows[id * nv..(id + 1) * nv];
            *direction = dofs
                .iter()
                .zip(candidate.iter())
                .map(|(&i, &step)| row[i] * step)
                .sum();
        }
        let mut slope = 0.;
        let mut curvature = 0.;
        for (&i, &step) in dofs.iter().zip(candidate.iter()) {
            let mass_step = dofs
                .iter()
                .zip(candidate.iter())
                .map(|(&j, &delta)| self.mass[(i, j)] * delta)
                .sum::<f64>();
            slope += self.acceleration[i] * mass_step - step * self.smooth_force[i];
            curvature += step * mass_step;
        }
        let (alpha, improvement) = line_search::search(
            &self.line_rows,
            slope,
            curvature,
            model.tolerance * model.ls_tolerance * step_length / scale,
            model.ls_iterations,
        );
        if alpha == 0. {
            return (0., 0.);
        }
        for (&dof, &step) in dofs.iter().zip(candidate.iter()) {
            self.acceleration[dof] += alpha * step;
        }
        (alpha, scale * improvement)
    }

    fn constraint_cost(&self, acceleration: &[f64]) -> f64 {
        let nv = acceleration.len();
        let mut cost = 0.;
        let mut i = 0;
        while i < self.constraints.len() {
            let constraint = self.constraints[i];
            let dimension = constraint.block_len();
            if dimension > 1 {
                cost += elliptic::evaluate_block(
                    &self.constraints[i..i + dimension],
                    &self.rows[i * nv..(i + dimension) * nv],
                    acceleration,
                )
                .cost;
            } else {
                cost += constraint.cost(
                    dot(&self.rows[i * nv..(i + 1) * nv], acceleration) - constraint.acceleration,
                );
            }
            i += dimension;
        }
        cost
    }

    /// Run forward dynamics without advancing time or changing position or velocity.
    #[cfg(test)]
    pub fn forward(&mut self, model: &Model) -> Result<(), String> {
        self.forward_with_callbacks(model, &mut EvaluationCallbacks::default())
    }

    pub(crate) fn forward_with_callbacks(
        &mut self,
        model: &Model,
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<(), String> {
        self.forward_with_sensor_stage(model, callbacks, SensorStage::Position)
    }

    fn forward_with_sensor_stage(
        &mut self,
        model: &Model,
        callbacks: &mut EvaluationCallbacks<'_>,
        first_stage: SensorStage,
    ) -> Result<(), String> {
        let previous_kinetic = self.energy[1];
        let cached_kinetic = (first_stage == SensorStage::Position && self.kinetic_energy_valid)
            .then_some(previous_kinetic);
        let control_sensors = callbacks.control.is_some() && model.actuation_enabled;
        self.forward_dynamics(model, callbacks, Some(first_stage))?;
        if model.sensors_enabled && !model.sensors.is_empty() {
            self.update_sensors(
                model,
                previous_kinetic,
                cached_kinetic,
                if control_sensors {
                    SensorStage::Acceleration
                } else {
                    first_stage
                },
                SensorStage::Acceleration,
                callbacks.sensor.is_some(),
            )?;
            if let Some(callback) = callbacks.sensor.as_deref_mut() {
                self.update_user_sensors(model, callback, &[SensorStage::Acceleration]);
            }
        }
        Ok(())
    }

    fn forward_dynamics(
        &mut self,
        model: &Model,
        callbacks: &mut EvaluationCallbacks<'_>,
        first_sensor_stage: Option<SensorStage>,
    ) -> Result<(), String> {
        self.wake_perturbed_trees(model);
        self.kinematics(model);
        self.prepare_smooth_dynamics(model);
        if model.sensors_enabled
            && let Some(first) = first_sensor_stage
        {
            if model.actuation_enabled && callbacks.control.is_some() {
                let kinetic = self.energy[1];
                let cached = (first == SensorStage::Position && self.kinetic_energy_valid)
                    .then_some(kinetic);
                if model.energy_enabled {
                    self.energy[0] = self.potential_energy(model);
                }
                self.update_sensors(
                    model,
                    kinetic,
                    cached,
                    first,
                    SensorStage::Velocity,
                    callbacks.sensor.is_some(),
                )?;
            }
            if let Some(sensor) = callbacks.sensor.as_deref_mut() {
                let stages = [SensorStage::Position, SensorStage::Velocity];
                let start = usize::from(first == SensorStage::Velocity);
                self.update_user_sensors(model, sensor, &stages[start..]);
            }
        }
        if model.actuation_enabled
            && let Some(control) = callbacks.control.as_deref_mut()
        {
            control.evaluate(
                ControlContext {
                    time: self.time,
                    qpos: &self.qpos,
                    qvel: &self.qvel,
                    act: &self.act,
                    sensordata: &self.sensordata,
                },
                ControlOutput {
                    ctrl: &mut self.ctrl,
                    applied_force: &mut self.applied_force,
                    applied_body_wrenches: &mut self.applied_body_wrenches,
                },
            );
        }
        self.finish_smooth_dynamics(model, &mut callbacks.actuator);
        self.solve_acceleration(model, &mut callbacks.actuator)?;
        if let Some(sleep) = &self.sleep {
            sleep.restore_sleeping_accelerations(&mut self.acceleration);
        }
        self.qacc.copy_from_slice(&self.acceleration);
        self.energy = if model.energy_enabled {
            [self.potential_energy(model), self.kinetic_energy()]
        } else {
            [0.; 2]
        };
        self.kinetic_energy_valid = model.energy_enabled;
        Ok(())
    }

    /// Advance one model timestep with the selected MuJoCo integrator.
    pub fn step(&mut self, model: &Model) -> Result<(), String> {
        self.step_with_callbacks(model, &mut [], &mut EvaluationCallbacks::default())
    }

    pub(crate) fn step_with_callbacks(
        &mut self,
        model: &Model,
        userdata: &mut [f64],
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<(), String> {
        if model.autoreset_enabled && (bad_dynamics(&self.qpos) || bad_dynamics(&self.qvel)) {
            self.reset_for_step(model, userdata);
        }
        self.forward_with_callbacks(model, callbacks)?;
        if model.autoreset_enabled && bad_dynamics(&self.qacc) {
            self.reset_for_step(model, userdata);
            self.forward_with_callbacks(model, callbacks)?;
        }
        if model.forward_inverse_enabled {
            self.compare_forward_inverse(model)?;
        }
        if model.ipc {
            return self.ipc_step(model, callbacks.sensor.as_deref_mut());
        }
        let time = self.time;
        self.prepare_sensor_history(model)?;
        let dt = model.timestep;
        if let Some(mut scratch) = self.runge_kutta.take() {
            let result = self.runge_kutta_step(model, &mut scratch, callbacks);
            self.runge_kutta = Some(scratch);
            return result;
        }
        let n = self.qvel.len();
        if n > 0 {
            if model.integrator == Integrator::Discrete {
                self.candidate.copy_from_slice(&self.qacc);
            } else {
                self.continuous_velocity_update(model)?;
            }
        }
        self.advance_activation(model, None);
        let mut histories_committed = false;
        if n > 0 {
            histories_committed = self.settle_islands(model, callbacks)?;
            if let Some(sleep) = &self.sleep {
                sleep.mask(&mut self.candidate);
            }
            for i in 0..n {
                self.qvel[i] += dt * self.candidate[i];
            }
            integrate_positions(model, &mut self.qpos, &self.qvel, dt, self.sleep.as_ref());
        }
        self.check_state()?;
        if !histories_committed {
            self.record_controls(model, time);
            self.commit_sensor_history(model, time);
        }
        self.advance_plasticity(model, None);
        self.warmstart.copy_from_slice(&self.qacc);
        self.time += dt;
        self.kinematics(model);
        Ok(())
    }

    fn reset_for_step(&mut self, model: &Model, userdata: &mut [f64]) {
        *self = Self::new(model);
        userdata.fill(0.);
    }

    fn build_continuous_velocity_metric(&mut self, model: &Model) -> bool {
        let dt = model.timestep;
        let implicit_velocity = matches!(
            model.integrator,
            Integrator::Implicit | Integrator::ImplicitFast
        );
        let integrate_dampers =
            model.dampers_enabled && (implicit_velocity || model.euler_damping_enabled);
        self.factor.copy_from(&self.mass);
        if integrate_dampers {
            for (dof, &damping) in self.dof_damping.iter().enumerate() {
                self.factor[(dof, dof)] += dt * passive::force_slope(damping, self.qvel[dof].abs());
            }
            if implicit_velocity {
                self.add_implicit_tendon_damping(model);
            }
        }
        if implicit_velocity && model.actuation_enabled {
            for (index, actuator) in model.actuators.iter().enumerate() {
                if model.disables_actuator(actuator) || self.actuator_asleep(index) {
                    continue;
                }
                let (derivative, _) = self.actuator_derivatives(model, index);
                if actuator.instance.is_none() && derivative != 0. {
                    for output in actuator.outputs() {
                        self.actuator_kinematics[output].add_damping(
                            &mut self.factor,
                            &self.dof_parents,
                            -dt * derivative,
                        );
                    }
                }
            }
        }
        if implicit_velocity {
            self.add_fluid_metric(model, None);
        }
        implicit_velocity
            || (integrate_dampers
                && (model
                    .dofs
                    .iter()
                    .any(|dof| dof.damping[0] > 0. || dof.damping[1..] != [0.; 2])
                    || model.actuators.iter().any(|actuator| {
                        actuator.has_passive_properties()
                            && matches!(
                                actuator.transmission.target(),
                                Some(Transmission::Joint(_))
                            )
                    })))
    }

    fn continuous_velocity_update(&mut self, model: &Model) -> Result<(), String> {
        let n = self.qvel.len();
        if self.build_continuous_velocity_metric(model) {
            // At finite solver tolerance, the constraint forces need not
            // balance M*qacc exactly. The implicit update uses the forces.
            self.candidate.copy_from_slice(&self.smooth_force);
            for (row, &force) in self.rows.chunks_exact(n).zip(&self.dual_force) {
                for (target, &jacobian) in self.candidate.iter_mut().zip(row) {
                    *target += force * jacobian;
                }
            }
            let mut i = self.dual_force.len();
            while i < self.constraints.len() {
                let constraint = self.constraints[i];
                let dimension = constraint.block_len();
                let rows = &self.rows[i * n..(i + dimension) * n];
                if dimension > 1 {
                    let cone = elliptic::evaluate_block(
                        &self.constraints[i..i + dimension],
                        rows,
                        &self.qacc,
                    );
                    for (row, &gradient) in rows.chunks_exact(n).zip(cone.gradient.iter()) {
                        for (force, &entry) in self.candidate.iter_mut().zip(row) {
                            *force -= gradient * entry;
                        }
                    }
                } else {
                    let residual = dot(rows, &self.qacc) - constraint.acceleration;
                    let (gradient, _) = constraint.derivatives(residual);
                    for (force, &entry) in self.candidate.iter_mut().zip(rows) {
                        *force -= gradient * entry;
                    }
                }
                i += dimension;
            }
            if model.integrator == Integrator::Implicit {
                self.add_bias_velocity_derivative(model);
                let factor = self.factor.clone().lu();
                let mut acceleration = nalgebra::DVectorViewMut::from_slice(&mut self.candidate, n);
                if !factor.solve_mut(&mut acceleration) {
                    return Err("Singular implicit velocity metric".into());
                }
                return Ok(());
            }
            let free = if model.integrator == Integrator::ImplicitFast {
                let free = self.free_body_accelerations(model, &self.factor, &self.candidate);
                for &(dof, _) in &free {
                    for row in dof..dof + 6 {
                        for col in dof..dof + 6 {
                            self.factor[(row, col)] = self.mass[(row, col)];
                        }
                    }
                }
                self.project_simple_body_metric(model);
                free
            } else {
                Vec::new()
            };
            factor(&mut self.factor)?;
            solve_factored(&self.factor, &mut self.candidate);
            for (dof, acceleration) in free {
                self.candidate[dof..dof + 6].copy_from_slice(acceleration.as_slice());
            }
        } else {
            self.candidate.copy_from_slice(&self.qacc);
        }
        Ok(())
    }

    fn project_simple_body_metric(&mut self, model: &Model) {
        // The global solve projects the derivative onto the nonzeros of M.
        for body in model.bodies.iter().filter(|body| body.simple != 0) {
            for &row in &body.ancestors {
                for &column in &body.ancestors {
                    if row != column {
                        self.factor[(row, column)] = 0.;
                    }
                }
            }
        }
    }

    fn check_state(&self) -> Result<(), String> {
        if self
            .qvel
            .iter()
            .chain(&self.qpos)
            .chain(&self.act)
            .any(|x| !x.is_finite())
        {
            return Err("MuJoCo state diverged. Reset the simulation before resuming.".into());
        }
        Ok(())
    }

    fn advance_activation(&mut self, model: &Model, rate: Option<&[f64]>) {
        if !model.actuation_enabled {
            return;
        }
        let rate = rate.unwrap_or(&self.act_rate);
        for (id, actuator) in model.actuators.iter().enumerate() {
            if self.actuator_asleep(id) {
                continue;
            }
            let transmission = &self.actuator_kinematics[actuator.output_start];
            if let Some(activation) = &actuator.activation {
                let slots = activation.index..activation.index + activation.count;
                if actuator.gain_kind == GainKind::DcMotor {
                    let velocity = transmission.velocity(&self.qvel);
                    dcmotor::advance(
                        actuator,
                        velocity,
                        &mut self.act[slots.clone()],
                        &rate[slots],
                        model.timestep,
                    );
                } else {
                    for i in slots.clone() {
                        self.act[i] = activation.advance(self.act[i], rate[i], model.timestep);
                    }
                    let period = actuator.rotational_period(model);
                    if actuator.gain_kind == GainKind::So3 {
                        let state = &mut self.act[slots];
                        let angle = Vec3::from_column_slice(state).norm();
                        if angle > std::f64::consts::PI {
                            let scale = wrap_setpoint(angle, 0., std::f64::consts::TAU) / angle;
                            state.iter_mut().for_each(|value| *value *= scale);
                        }
                    } else if period > 0. {
                        let index = activation.index + activation.count - 1;
                        self.act[index] =
                            wrap_setpoint(self.act[index], transmission.length, period);
                    }
                }
            }
        }
    }

    fn runge_kutta_step(
        &mut self,
        model: &Model,
        scratch: &mut RungeKutta,
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<(), String> {
        let start_time = self.time;
        let dt = model.timestep;
        scratch.position.copy_from_slice(&self.qpos);
        scratch.velocity.copy_from_slice(&self.qvel);
        scratch.activation.copy_from_slice(&self.act);
        scratch.activation_rate.fill(0.);
        scratch.stage_rate.copy_from_slice(&self.qvel);
        scratch.position_rate.fill(0.);
        scratch.velocity_rate.fill(0.);
        for saved in &mut scratch.plastic_tendons {
            let tendon = &self.tendons[saved.index];
            saved.length = tendon.length;
            saved.moment.copy_from_slice(&tendon.moment);
        }

        let mut integrate = || {
            for (stage, (fraction, weight)) in
                [(0.5, 1. / 6.), (0.5, 1. / 3.), (1., 1. / 3.), (0., 1. / 6.)]
                    .into_iter()
                    .enumerate()
            {
                for dof in 0..self.qvel.len() {
                    scratch.position_rate[dof] += weight * scratch.stage_rate[dof];
                    scratch.velocity_rate[dof] += weight * self.qacc[dof];
                }
                for (total, rate) in scratch.activation_rate.iter_mut().zip(&self.act_rate) {
                    *total += weight * rate;
                }
                if stage == 3 {
                    break;
                }
                let h = fraction * dt;
                for (i, value) in self.act.iter_mut().enumerate() {
                    *value = scratch.activation[i] + h * self.act_rate[i];
                }
                self.qpos.copy_from_slice(&scratch.position);
                integrate_positions(model, &mut self.qpos, &scratch.stage_rate, h, None);
                for dof in 0..self.qvel.len() {
                    self.qvel[dof] = scratch.velocity[dof] + h * self.qacc[dof];
                }
                self.time = start_time + h;
                // Integrate rotation-vector rates relative to the initial quaternion.
                for joint in &model.joints {
                    let dof = match joint.kind {
                        JointKind::Ball => joint.dof,
                        JointKind::Free => joint.dof + 3,
                        _ => {
                            scratch.stage_rate[joint.dof] = self.qvel[joint.dof];
                            continue;
                        }
                    };
                    if matches!(joint.kind, JointKind::Free) {
                        scratch.stage_rate[joint.dof..dof]
                            .copy_from_slice(&self.qvel[joint.dof..dof]);
                    }
                    let previous = Vec3::from_column_slice(&scratch.stage_rate[dof..dof + 3]);
                    let velocity = Vec3::from_column_slice(&self.qvel[dof..dof + 3]);
                    scratch.stage_rate[dof..dof + 3]
                        .copy_from_slice(expmap_rate(h * previous, velocity).as_slice());
                }
                self.check_state()?;
                self.forward_dynamics(model, callbacks, None)?;
            }
            self.qpos.copy_from_slice(&scratch.position);
            self.qvel.copy_from_slice(&scratch.velocity);
            self.act.copy_from_slice(&scratch.activation);
            if model.actuators.iter().any(|actuator| {
                actuator.gain_kind == GainKind::DcMotor || actuator.rotational_period(model) > 0.
            }) {
                self.kinematics(model);
            }
            self.time = start_time;
            self.advance_activation(model, Some(&scratch.activation_rate));
            let histories_committed = self.settle_islands(model, callbacks)?;
            for dof in 0..self.qvel.len() {
                if self
                    .sleep
                    .as_ref()
                    .is_some_and(|sleep| sleep.dof_asleep(dof))
                {
                    continue;
                }
                self.qvel[dof] = scratch.velocity[dof] + dt * scratch.velocity_rate[dof];
            }
            integrate_positions(
                model,
                &mut self.qpos,
                &scratch.position_rate,
                dt,
                self.sleep.as_ref(),
            );
            self.check_state()?;
            if !histories_committed {
                self.record_controls(model, start_time);
                self.commit_sensor_history(model, start_time);
            }
            Ok(())
        };
        let result = integrate();
        if result.is_ok() {
            if model.flexes.iter().any(|flex| {
                flex.elasticity.rod_chain.is_some()
                    || (model.springs_enabled && flex.elasticity.plastic_address.is_some())
            }) {
                std::mem::swap(&mut self.qpos, &mut scratch.position);
                self.kinematics(model);
                std::mem::swap(&mut self.qpos, &mut scratch.position);
            }
            self.advance_plasticity(model, Some(scratch));
            self.warmstart.copy_from_slice(&self.qacc);
            self.qacc.copy_from_slice(&scratch.velocity_rate);
            self.time = start_time + dt;
        } else {
            self.qpos.copy_from_slice(&scratch.position);
            self.qvel.copy_from_slice(&scratch.velocity);
            self.act.copy_from_slice(&scratch.activation);
            self.time = start_time;
        }
        self.kinematics(model);
        result
    }
}

fn bad_dynamics(values: &[f64]) -> bool {
    values.iter().any(|&value| !(-1e10..=1e10).contains(&value))
}

fn integrate_positions(
    model: &Model,
    position: &mut [f64],
    velocity: &[f64],
    dt: f64,
    sleep: Option<&sleep::Sleep>,
) {
    for joint in &model.joints {
        if sleep.is_some_and(|sleep| sleep.dof_asleep(joint.dof)) {
            continue;
        }
        let q = joint.qpos;
        let v = joint.dof;
        match joint.kind {
            JointKind::Slide | JointKind::Hinge => position[q] += dt * velocity[v],
            JointKind::Ball => integrate_rotation(&mut position[q..q + 4], &velocity[v..v + 3], dt),
            JointKind::Free => {
                for i in 0..3 {
                    position[q + i] += dt * velocity[v + i];
                }
                integrate_rotation(&mut position[q + 3..q + 7], &velocity[v + 3..v + 6], dt);
            }
        }
    }
}

fn expmap_rate(mut rotation: Vec3, velocity: Vec3) -> Vec3 {
    use std::f64::consts::{PI, TAU};
    let angle = rotation.norm();
    if angle > PI {
        rotation *= ((angle + PI).rem_euclid(TAU) - PI) / angle;
    }
    let theta_squared = rotation.norm_squared();
    let coefficient = if theta_squared < 0.01 {
        1. / 12. + theta_squared * (1. / 720. + theta_squared / 30240.)
    } else {
        let half_angle = theta_squared.sqrt() * 0.5;
        (1. - half_angle / half_angle.tan()) / theta_squared
    };
    let cross = rotation.cross(&velocity);
    velocity + 0.5 * cross + coefficient * rotation.cross(&cross)
}

fn read_quaternion(position: &[f64]) -> UnitQuaternion<f64> {
    let q = Quaternion::new(position[0], position[1], position[2], position[3]);
    UnitQuaternion::try_new(q, 1e-15).unwrap_or_else(UnitQuaternion::identity)
}

pub(crate) fn normalize_positions(model: &Model, qpos: &mut [f64]) {
    for joint in &model.joints {
        let start = match joint.kind {
            JointKind::Ball => joint.qpos,
            JointKind::Free => joint.qpos + 3,
            _ => continue,
        };
        let position = &mut qpos[start..start + 4];
        let rotation = read_quaternion(position);
        let q = rotation.quaternion();
        position.copy_from_slice(&[q.w, q.i, q.j, q.k]);
    }
}

fn integrate_rotation(position: &mut [f64], velocity: &[f64], timestep: f64) {
    let mut rotation = read_quaternion(position)
        * UnitQuaternion::from_scaled_axis(Vec3::from_column_slice(velocity) * timestep);
    rotation.renormalize();
    let q = rotation.quaternion();
    position.copy_from_slice(&[q.w, q.i, q.j, q.k]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Assets;

    #[test]
    fn friction_loss_resists_starting_and_caps_the_force() {
        let model = Model::from_xml(
            r#"<mujoco><option gravity="0 0 0"/>
            <worldbody><body>
                <joint name="slide" type="slide" frictionloss="1"/>
                <geom size=".1" mass="1"/>
            </body></worldbody>
            <actuator><motor joint="slide"/></actuator></mujoco>"#,
            &Assets::new(),
        )
        .unwrap();
        let mut data = Data::new(&model);
        data.ctrl[0] = 0.5;
        data.forward(&model).unwrap();
        assert!(data.qacc[0].abs() < 0.06);
        data.ctrl[0] = 2.;
        data.forward(&model).unwrap();
        assert!((data.qacc[0] - 1.).abs() < 1e-8);
        data.ctrl[0] = 0.;
        data.qvel[0] = -1.;
        data.forward(&model).unwrap();
        assert!((data.qacc[0] - 1.).abs() < 1e-8);
    }

    #[test]
    fn condim_four_resists_twisting_about_the_contact_normal() {
        for (condim, twists) in [(3, true), (4, false)] {
            let xml = format!(
                r#"<mujoco>
                <worldbody>
                    <geom type="plane" size="1 1 .1" condim="{condim}" friction="1 .03 .001"/>
                    <body pos="0 0 .099">
                        <joint type="slide"/><joint type="hinge"/>
                        <geom size=".1" mass="1"/>
                    </body>
                </worldbody>
            </mujoco>"#
            );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut data = Data::new(&model);
            data.qvel[1] = 2.;
            data.forward(&model).unwrap();
            if twists {
                assert_eq!(data.qacc[1], 0.);
            } else {
                assert!(data.qacc[1] < -0.01);
            }
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn factor(matrix: &mut DMatrix<f64>) -> Result<(), String> {
    factor_prefix(matrix, matrix.nrows())
}

fn factor_prefix(matrix: &mut DMatrix<f64>, size: usize) -> Result<(), String> {
    for i in 0..size {
        for j in 0..=i {
            let mut value = matrix[(i, j)];
            for k in 0..j {
                value -= matrix[(i, k)] * matrix[(j, k)];
            }
            if i == j {
                if !value.is_finite() || value <= 1e-15 {
                    return Err("MuJoCo inertia matrix is singular".into());
                }
                matrix[(i, j)] = value.sqrt();
            } else {
                matrix[(i, j)] = value / matrix[(j, j)];
            }
        }
    }
    Ok(())
}

fn solve_factored(matrix: &DMatrix<f64>, vector: &mut [f64]) {
    for i in 0..vector.len() {
        let correction = (0..i).map(|k| matrix[(i, k)] * vector[k]).sum::<f64>();
        vector[i] = (vector[i] - correction) / matrix[(i, i)];
    }
    for i in (0..vector.len()).rev() {
        let correction = (i + 1..vector.len())
            .map(|k| matrix[(k, i)] * vector[k])
            .sum::<f64>();
        vector[i] = (vector[i] - correction) / matrix[(i, i)];
    }
}
