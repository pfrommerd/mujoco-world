//! Shared model and simulation API. The Rust backend takes precedence when both
//! Cargo features are enabled, including in builds that compare the backends.

use std::rc::Rc;
#[derive(Clone, Copy)]
pub(crate) enum IntegrationMethod {
    Euler,
    Rk4,
    Implicit,
}

mod constraints;
#[cfg(test)]
mod integrator_tests;
mod keyframe;
pub use keyframe::Keyframe;
mod history;
pub(crate) use history::validate_buffer_timestamps;
mod warnings;
pub(crate) use history::HistoryTarget;
pub use history::{HistoryInfo, Interpolation};
pub use warnings::{WarningKind, WarningStat};
mod islands;
pub use islands::{
    ConstraintIsland, KinematicTree, SleepPolicy, SleepState, SleepStatus, SolverIteration,
    SolverStats,
};
mod contact;
pub use constraints::{
    ConeHessian, ConstraintRow, ConstraintSource, ConstraintState, ConstraintUpdate,
};
#[macro_use]
mod jacobian;
#[cfg(test)]
mod force_tests;
#[cfg(test)]
mod inertia_tests;
#[cfg(test)]
mod motion_tests;
#[cfg(test)]
mod name_tests;
#[cfg(test)]
mod query_tests;
pub use contact::{ContactInfo, ContactSide, ContactSpec};
mod inverse;
pub use inverse::InverseDerivatives;
mod transition;
pub use transition::Transition;

/// Last completed stage to reuse in forward or inverse dynamics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i32)]
pub enum DynamicsSkip {
    /// Evaluate all stages.
    #[default]
    None = 0,
    /// Reuse position results such as rigid contacts after a velocity change.
    Position = 1,
    /// Reuse position and velocity results after a control or force change.
    Velocity = 2,
}

#[cfg(feature = "rust-engine")]
impl DynamicsSkip {
    pub(crate) fn first_sensor_stage(self) -> crate::SensorStage {
        match self {
            Self::None => crate::SensorStage::Position,
            Self::Position => crate::SensorStage::Velocity,
            Self::Velocity => crate::SensorStage::Acceleration,
        }
    }
}

/// Stage selection for forward dynamics.
pub use DynamicsSkip as ForwardSkip;

/// World-oriented spatial quantities at the root subtree center of mass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyDynamics {
    /// Angular then linear spatial acceleration, including negative gravity.
    pub acceleration: [f64; 6],
    /// Interaction with the parent, in torque then force order.
    pub internal: [f64; 6],
    /// External loads, in torque then force order.
    pub external: [f64; 6],
}

/// World-space quantities for one body and all of its descendants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubtreeMotion {
    pub center_of_mass: [f64; 3],
    /// Velocity of the center of mass.
    pub linear_velocity: [f64; 3],
    /// Angular momentum about the subtree center of mass.
    pub angular_momentum: [f64; 3],
}

fn derivative_matrix(rows: usize, cols: usize) -> Result<Vec<f64>, String> {
    let n = rows
        .checked_mul(cols)
        .ok_or("Derivative matrix size overflow")?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(n)
        .map_err(|_| "Cannot allocate derivative matrix")?;
    values.resize(n, 0.);
    Ok(values)
}

use crate::{
    Assets, Camera, ControlContext, ControlOutput, Drag, Geom, Mesh, Pose, Site, State,
    StateMask, UserActuatorContext, UserSensorContext, control::ControlCallback, scene::Scene,
    user_actuator::UserActuatorCallback, user_sensor::UserSensorCallback,
};

#[derive(Default)]
pub(crate) struct EvaluationCallbacks<'a> {
    pub control: Option<&'a mut ControlCallback>,
    pub sensor: Option<&'a mut UserSensorCallback>,
    pub actuator: Option<&'a mut UserActuatorCallback>,
}

pub(crate) fn validate_state(len: usize, values: &[f64]) -> Result<(), String> {
    if values.len() != len || values.iter().any(|value| !value.is_finite()) {
        return Err(format!("Expected {len} finite numbers for MuJoCo state"));
    }
    Ok(())
}

pub(crate) fn validate_state_mask(
    signature: StateMask,
    len: usize,
    values: &[f64],
    component_size: impl Fn(State) -> usize,
    validate_history: impl Fn(&[f64]) -> Result<(), String>,
) -> Result<(), String> {
    validate_state(len, values)?;
    let mut remaining = values;
    for component in signature.components() {
        let (values, rest) = remaining.split_at(component_size(component));
        match component {
            State::EqualityActive if values.iter().any(|value| *value != 0. && *value != 1.) => {
                return Err("Equality activation state must contain only zero or one".into());
            }
            State::History => validate_history(values)?,
            _ => {}
        }
        remaining = rest;
    }
    Ok(())
}

pub(crate) fn validate_history_cursor(cursor: f64, samples: usize) -> Result<(), String> {
    if cursor < 0. || cursor >= samples as f64 || cursor.fract() != 0. {
        return Err("Invalid MuJoCo history buffer cursor".into());
    }
    Ok(())
}

fn pose_frame(pose: &Pose) -> crate::view::Frame {
    let q = pose.rotation.quaternion();
    crate::view::Frame {
        pos: pose.translation.vector.into(),
        mat: crate::view::quat_to_mat([q.w, q.i, q.j, q.k]),
    }
}

macro_rules! state_slices {
    ($rust:meta, $native:meta; $(($read:ident, $write:ident)),*) => {
        impl Data {
            #[cfg($rust)]
            fn derivative_scratch(&self) -> Self {
                Self {
                    inner: RustData::new(&self.model),
                    model: self.model.clone(),
                    userdata: self.userdata.clone(),
                    body_mocap_ids: self.body_mocap_ids.clone(),
                    drag: None,
                    split_pending: false,
                    user_sensor_callback: None,
                    user_actuator_callback: None,
                    control_callback: None,
                }
            }

            /// Differentiate inverse dynamics at the current position and velocity and
            /// the supplied acceleration. Subtract actuator forces when requested.
            /// Each row corresponds to one perturbed DOF, as in `mjd_inverseFD`.
            /// The current simulation state and cached outputs are preserved.
            pub fn inverse_fd(&mut self, acceleration: &[f64], eps: f64, subtract_actuation: bool) -> Result<InverseDerivatives, String> {
                validate_state(self.qvel().len(), acceleration)?;
                if !eps.is_finite() || eps <= 0. {
                    return Err("Inverse perturbation must be finite and positive".into());
                }
                #[cfg($rust)]
                let mut scratch = {
                    let mut scratch = self.derivative_scratch();
                    scratch.set_state(StateMask::INTEGRATION, &self.state(StateMask::INTEGRATION))?;
                    scratch
                };
                let mut callbacks = EvaluationCallbacks {
                    sensor: self.user_sensor_callback.as_mut(),
                    actuator: self.user_actuator_callback.as_mut(),
                    control: None,
                };
                #[cfg($rust)]
                let result = scratch.inner.inverse_fd(&self.model, acceleration, eps, subtract_actuation, &mut callbacks);
                #[cfg($native)]
                let result = self.inner.inverse_fd(acceleration, eps, subtract_actuation, &mut callbacks);
                self.finish_callback_evaluation(Ok(()))?;
                result
            }

            /// Finite-difference state and sensor Jacobians for a single step.
            ///
            /// Uses centered differences if requested and feasible within control limits.
            /// The simulation state and cached outputs stay intact. Registered callbacks
            /// run repeatedly on scratch data and should be deterministic.
            /// The Rust backend starts each perturbation with the same plastic rest references.
            pub fn transition_fd(&mut self, eps: f64, centered: bool) -> Result<Transition, String> {
                if !eps.is_finite() || eps <= 0. {
                    return Err("Transition perturbation must be finite and positive".into());
                }
                if self.state_size(State::History) != 0 {
                    return Err("Transition derivatives require a state without history".into());
                }
                #[cfg($rust)]
                {
                    if self.model.integrator == crate::mjcf::Integrator::RungeKutta || self.model.sleep {
                        return Err("Transition derivatives do not support RK4 or sleeping".into());
                    }
                    let mut scratch = self.derivative_scratch();
                    scratch.user_sensor_callback = self.user_sensor_callback.take();
                    scratch.user_actuator_callback = self.user_actuator_callback.take();
                    scratch.control_callback = self.control_callback.take();
                    let initial = self.state(StateMask::INTEGRATION);
                    let result = transition::rust::evaluate(&mut scratch, &self.model, &initial, eps, centered);
                    self.user_sensor_callback = scratch.user_sensor_callback;
                    self.user_actuator_callback = scratch.user_actuator_callback;
                    self.control_callback = scratch.control_callback;
                    result
                }
                #[cfg($native)]
                {
                    if self.state_size(State::Plastic) != 0 {
                        return Err("Native transition derivatives require a state without plasticity".into());
                    }
                    let mut callbacks = EvaluationCallbacks {
                        sensor: self.user_sensor_callback.as_mut(),
                        actuator: self.user_actuator_callback.as_mut(),
                        control: self.control_callback.as_mut(),
                    };
                    let result = self.inner.transition_fd(eps, centered, &mut callbacks);
                    self.finish_callback_evaluation(Ok(()))?;
                    result
                }
            }

            /// Build the joint-space mass matrix from the current kinematics.
            pub fn make_m(&mut self) -> Result<(), String> {
                #[cfg($rust)]
                {
                    self.inner.make_m(&self.model);
                    Ok(())
                }
                #[cfg($native)]
                self.inner.make_m()
            }

            /// Factor the current mass matrix for subsequent solves.
            pub fn factor_m(&mut self) -> Result<(), String> {
                #[cfg($rust)]
                return self.inner.factor_prepared_mass();
                #[cfg($native)]
                self.inner.factor_m()
            }

            /// Dense row-major joint-space inertia from the last dynamics evaluation.
            /// Call `forward` or `step1` after editing positions to refresh the matrix.
            pub fn full_m(&self) -> Vec<f64> {
                self.inner.mass_matrix_trace()
            }

            /// Multiply a velocity vector by the current joint-space inertia.
            pub fn mul_m(&self, vector: &[f64]) -> Result<Vec<f64>, String> {
                validate_state(self.qvel().len(), vector)?;
                #[cfg($rust)]
                return Ok(self.inner.mul_m(vector));
                #[cfg($native)]
                Ok(self.inner.mul_m(vector, false))
            }

            /// Multiply by the factor `sqrt(D) L` of `M = Lᵀ D L`.
            pub fn mul_m2(&self, vector: &[f64]) -> Result<Vec<f64>, String> {
                validate_state(self.qvel().len(), vector)?;
                #[cfg($rust)]
                return Ok(self.inner.mul_m2(&self.model, vector));
                #[cfg($native)]
                Ok(self.inner.mul_m(vector, true))
            }

            /// Solve `M x = rhs` for one or more consecutive vectors of length nv.
            pub fn solve_m(&mut self, rhs: &[f64]) -> Result<Vec<f64>, String> {
                self.solve_mass(rhs, false, None)
            }

            /// Apply `sqrt(inv(D)) inv(Lᵀ)` to consecutive right-hand sides.
            /// Supply a custom diagonal scale to replace `sqrt(inv(D))`.
            pub fn solve_m2(&mut self, rhs: &[f64], scale: Option<&[f64]>) -> Result<Vec<f64>, String> {
                self.solve_mass(rhs, true, scale)
            }

            fn solve_mass(&mut self, rhs: &[f64], half: bool, scale: Option<&[f64]>) -> Result<Vec<f64>, String> {
                let nv = self.qvel().len();
                if !rhs.is_empty() && (nv == 0 || !rhs.len().is_multiple_of(nv) || rhs.len() > i32::MAX as usize) {
                    return Err("Expected a sequence of complete generalized force vectors".into());
                }
                validate_state(rhs.len(), rhs)?;
                if let Some(scale) = scale {
                    validate_state(nv, scale)?;
                }
                #[cfg($rust)]
                return Ok(self.inner.solve_mass(&self.model, rhs, half, scale));
                #[cfg($native)]
                Ok(self.inner.solve_mass(rhs, half, scale))
            }

            /// Prepare frames, inertia, collisions and constraints for inverse dynamics.
            pub fn inv_position(&mut self) -> Result<(), String> {
                #[cfg($rust)]
                return self.inner.inv_position(&self.model);
                #[cfg($native)]
                self.inner.inv_position()
            }

            /// Refresh velocity, bias, passive forces and constraint references
            /// after inv_position. MuJoCo shares this computation with fwd_velocity.
            pub fn inv_velocity(&mut self) -> Result<(), String> {
                #[cfg($rust)]
                return self.inner.fwd_velocity(&self.model);
                #[cfg($native)]
                self.inner.inv_velocity()
            }

            /// Update constraint forces at the current qacc, leaving qacc and
            /// qfrc_inverse unchanged. Set qacc_mut() before calling this stage.
            pub fn inv_constraint(&mut self) -> Result<(), String> {
                #[cfg($rust)]
                {
                    self.inner.inv_constraint();
                    Ok(())
                }
                #[cfg($native)]
                self.inner.inv_constraint()
            }

            /// Return the generalized forces required for the supplied acceleration.
            ///
            /// Uses the current position and velocity. Time, position, velocity and the
            /// stored acceleration remain available for subsequent forward simulation.
            pub fn inverse_dynamics(&mut self, acceleration: &[f64]) -> Result<Vec<f64>, String> {
                self.inverse_skip(acceleration,crate::DynamicsSkip::None,true)
            }

            /// Evaluate inverse dynamics using the unchanged stages of a prior solve.
            /// Reuse Position after changing velocity, or Velocity when changing only
            /// acceleration. Sensor callbacks see the supplied acceleration during
            /// the acceleration stage. The stored acceleration is preserved.
            pub fn inverse_skip(&mut self, acceleration:&[f64],skip:crate::DynamicsSkip,skip_sensors:bool)->Result<Vec<f64>,String>{
                validate_state(self.qvel().len(), acceleration)?;
                self.split_pending=false;
                let mut callbacks=EvaluationCallbacks{
                    sensor:if skip_sensors {None} else {self.user_sensor_callback.as_mut()},
                    ..Default::default()
                };
                #[cfg($rust)]
                let result=self.inner.inverse_skip(&self.model,acceleration,skip,skip_sensors,&mut callbacks);
                #[cfg($native)]
                let result=self.inner.inverse_skip(acceleration,skip,skip_sensors,&mut callbacks);
                self.finish_callback_evaluation(result)?;
                Ok(self.qfrc_inverse().to_vec())
            }

            jacobian_methods!($rust, $native);

            /// Compute the translational and rotational Jacobians of a world-space point.
            /// Each output is a row-major 3-by-nv matrix. Refresh kinematics after editing positions.
            pub fn jac(&self, point: [f64; 3], body: usize, linear: &mut [f64], angular: &mut [f64]) -> Result<(), String> {
                let nv = self.qvel().len();
                if body >= self.body_poses().len() {
                    return Err("Unknown MuJoCo body".into());
                }
                if !point.iter().all(|value| value.is_finite()) {
                    return Err("MuJoCo Jacobian point must be finite".into());
                }
                if linear.len() != 3 * nv || angular.len() != 3 * nv {
                    return Err("Expected two row-major 3-by-nv matrices for the MuJoCo Jacobian".into());
                }
                #[cfg($rust)]
                {
                    linear.fill(0.);
                    angular.fill(0.);
                    for &dof in &self.model.bodies[body].ancestors {
                        let (translation, rotation) = self.inner.jacobian_column(dof, point.into());
                        for axis in 0..3 {
                            linear[axis * nv + dof] = translation[axis];
                            angular[axis * nv + dof] = rotation[axis];
                        }
                    }
                }
                #[cfg($native)]
                self.inner.point_jacobian(body, point, linear, angular);
                Ok(())
            }

            /// Query signed separation and nearest surface points using the current geom poses.
            /// Contact filtering is ignored. Refresh poses after editing positions.
            pub fn geom_distance(&mut self, first: usize, second: usize, cutoff: f64) -> Result<crate::GeomDistance, String> {
                if !cutoff.is_finite() { return Err("Distance cutoff must be finite".into()); }
                #[cfg($rust)]
                {
                    let model = &self.model;
                    if first >= model.geoms.len() || second >= model.geoms.len() {
                        return Err("Invalid geom ID".into());
                    }
                    let hit = crate::collision::geometry_query::geom_distance_witness(
                        model, &self.inner.geom_poses, first, second, cutoff
                    );
                    Ok(match hit {
                        Some(hit) => crate::GeomDistance { distance: hit.distance, points: hit.points.map(Into::into) },
                        None => crate::GeomDistance { distance: cutoff, points: [[0.; 3]; 2] },
                    })
                }
                #[cfg($native)]
                self.inner.geom_distance(first, second, cutoff)
            }

            /// Test a world-space point against a site at its current pose.
            pub fn inside_site(&self, site: usize, point: [f64; 3]) -> Result<bool, String> {
                if !point.iter().all(|v| v.is_finite()) { return Err("Point must be finite".into()); }
                #[cfg($rust)]
                {
                    if site >= self.model.sites.len() { return Err("Invalid site ID".into()); }
                    Ok(self.inner.inside_site(&self.model, site, point.into()))
                }
                #[cfg($native)]
                self.inner.inside_site(site, point)
            }

            /// Cast rays from a common origin in input order. A zero direction misses.
            /// The cutoff culls distant geom bounds for bodies with a collision BVH.
            pub fn multi_ray(&mut self, origin: [f64; 3], directions: &[[f64; 3]], options: crate::RayOptions, cutoff: f64) -> Result<Vec<Option<crate::RayHit>>, String> {
                if !origin.iter().all(|v| v.is_finite()) || !cutoff.is_finite()
                    || directions.iter().any(|d| !nalgebra::Vector3::from(*d).norm().is_finite()) {
                    return Err("Ray origin, directions and cutoff must be finite".into());
                }
                if directions.len() > i32::MAX as usize / 3 || options.exclude_body.is_some_and(|id| i32::try_from(id).is_err()) {
                    return Err("Ray count or body index exceeds native range".into());
                }
                if directions.is_empty() { return Ok(Vec::new()); }
                #[cfg($rust)]
                return Ok(self.inner.multi_ray(&self.model, origin, directions, options, cutoff));
                #[cfg($native)]
                Ok(self.inner.multi_ray(origin, directions, options, cutoff))
            }

            /// Intersect one geom regardless of visibility, body or intervening objects.
            /// Native MuJoCo exposes SDF intersections only through scene rays.
            pub fn ray_geom(&self, id: usize, origin: [f64; 3], direction: [f64; 3]) -> Result<Option<crate::RayHit>, String> {
                let norm = nalgebra::Vector3::from(direction).norm();
                if !origin.iter().all(|value| value.is_finite()) || !norm.is_finite() || norm < 1e-15 {
                    return Err("Geom ray requires a finite origin and a finite, nonzero direction".into());
                }
                #[cfg($rust)]
                return self.inner.ray_geom(&self.model, id, origin, direction);
                #[cfg($native)]
                self.inner.ray_geom(id, origin, direction)
            }

            /// Cast a ray against the current geom poses. Call `kinematics` after editing positions.
            pub fn ray(&self, origin: [f64; 3], direction: [f64; 3], options: crate::RayOptions) -> Result<Option<crate::RayHit>, String> {
                let norm = nalgebra::Vector3::from(direction).norm();
                if !origin.iter().all(|value| value.is_finite()) || !norm.is_finite() || norm < 1e-15 {
                    return Err("MuJoCo ray requires a finite origin and a finite, nonzero direction".into());
                }
                if options.exclude_body.is_some_and(|id| i32::try_from(id).is_err()) {
                    return Err("MuJoCo ray body ID exceeds the model index range".into());
                }
                #[cfg($rust)]
                let hit = self.inner.ray(&self.model, origin, direction, options);
                #[cfg($native)]
                let hit = self.inner.ray(origin, direction, options);
                Ok(hit)
            }

            $(
                pub fn $read(&self) -> &[f64] {
                    #[cfg($rust)]
                    return &self.inner.$read;
                    #[cfg($native)]
                    self.inner.$read()
                }
                pub fn $write(&mut self) -> &mut [f64] {
                    #[cfg($rust)]
                    return &mut self.inner.$read;
                    #[cfg($native)]
                    self.inner.$write()
                }
            )*
        }
    };
}

// Each backend instantiates the same public methods with its own owned model and data.
macro_rules! define_simulation {
    ($rust:meta, $native:meta) => {
        use super::*;
        #[cfg($native)]
        use crate::native as backend;
        #[cfg($rust)]
        use crate::{dynamics::Data as RustData, mjcf::Model as RustModel};

        pub struct Model {
            #[cfg($rust)]
            pub(super) inner: Rc<RustModel>,
            #[cfg($rust)]
            original_mjb: Option<Vec<u8>>,
            #[cfg($native)]
            inner: Rc<backend::Model>,
            scene: Scene,
        }

        impl Model {
            #[cfg(all(test, feature = "native-bindings", $rust))]
            pub(crate) fn collision_mesh_trace(&self) -> Vec<u64> {
                self.inner.collision_mesh_trace()
            }

            #[cfg(all(test, feature = "native-bindings", $rust))]
            pub(crate) fn reexport_mjb_trace(&self) -> Result<Vec<u8>, String> {
                crate::mjb::write(&self.inner, &self.scene)
            }

            #[cfg(all(test, feature = "native-bindings", $rust))]
            pub(crate) fn rod_weights_trace(&self) -> Vec<f64> {
                self.inner
                    .flexes
                    .iter()
                    .flat_map(|flex| flex.elasticity.rod.iter())
                    .flat_map(|hinge| match hinge.kind {
                        crate::mjb::RodBendKind::Single {
                            stiffness,
                            anisotropy,
                            curvature,
                            torsion,
                            signed_half_size,
                            ..
                        } => vec![stiffness, anisotropy, curvature, torsion, signed_half_size],
                        crate::mjb::RodBendKind::Pair { .. } => Vec::new(),
                    })
                    .collect()
            }

            #[cfg(all(test, feature = "native-bindings"))]
            pub(crate) fn qpos0_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.qpos0.clone();
                #[cfg($native)]
                unsafe {
                    std::slice::from_raw_parts(
                        self.inner.raw().qpos0,
                        self.inner.raw().nq.max(0) as usize,
                    )
                    .to_vec()
                }
            }

            #[cfg($native)]
            pub fn ffi(&self) -> &crate::ffi::mjModel {
                self.inner.raw()
            }

            pub(crate) fn from_xml_path(path: &std::path::Path) -> Result<Self, String> {
                #[cfg($rust)]
                {
                    let mut model = RustModel::from_file(path)?;
                    let scene = model.take_scene();
                    Ok(Self {
                        inner: Rc::new(model),
                        scene,
                        original_mjb: None,
                    })
                }
                #[cfg($native)]
                {
                    let inner = backend::Library::open_installed()?.load_file(path)?;
                    let scene = inner.scene();
                    Ok(Self { inner, scene })
                }
            }

            pub(crate) fn from_path_document(path: &std::path::Path, bytes: &[u8], assets: &crate::Assets) -> Result<Self, String> {
                #[cfg($rust)]
                {
                    let mut model = RustModel::from_file_document(path, bytes, assets)?;
                    let scene = model.take_scene();
                    Ok(Self { inner: Rc::new(model), scene, original_mjb: None })
                }
                #[cfg($native)]
                {
                    let inner = backend::Library::open_installed()?.load_file_document(path, bytes, assets)?;
                    let scene = inner.scene();
                    Ok(Self { inner, scene })
                }
            }

            pub fn from_xml(xml: &str, assets: &Assets) -> Result<Self, String> {
                Self::from_bytes("model.xml", xml.as_bytes(), assets)
            }

            pub fn from_bytes(entry: &str, bytes: &[u8], assets: &Assets) -> Result<Self, String> {
                if let Some((_, extension)) = entry.rsplit_once('.')
                    && (extension.eq_ignore_ascii_case("mjz") || extension.eq_ignore_ascii_case("zip"))
                {
                    return Self::from_archive(entry, bytes, assets);
                }
                let binary = entry
                    .rsplit_once('.')
                    .is_some_and(|(_, extension)| extension.eq_ignore_ascii_case("mjb"));
                let embedded = binary
                    .then(|| crate::mjb_bundle::embed_textures(entry, bytes, assets))
                    .transpose()?;
                let bytes = embedded.as_deref().unwrap_or(bytes);
                #[cfg($rust)]
                let (inner, scene) = {
                    let mut model = RustModel::from_bytes(entry, bytes, assets)?;
                    let scene = model.take_scene();
                    (Rc::new(model), scene)
                };
                #[cfg($native)]
                let inner = {
                    let library = backend::Library::open_installed()?;
                    if binary {
                        library.load_mjb(bytes)?
                    } else {
                        library.load_bundle(entry, bytes, assets)?
                    }
                };
                #[cfg($native)]
                let scene = inner.scene();
                Ok(Self {
                    inner,
                    scene,
                    #[cfg($rust)]
                    original_mjb: embedded.map(std::borrow::Cow::into_owned),
                })
            }

            fn from_archive(entry: &str, bytes: &[u8], assets: &Assets) -> Result<Self, String> {
                let mut archive = crate::mjz::open_archive(entry, std::io::Cursor::new(bytes))?;
                let root = crate::mjz::find_root(entry, &archive)?;
                if root.ends_with(".mjb") {
                    let model = crate::mjz::read_binary(entry, &root, &mut archive, assets)?;
                    return Self::from_bytes(&root, &model, &Assets::new());
                }
                let xml = crate::mjz::read_named(entry, &mut archive, &root)?
                    .ok_or_else(|| format!("{entry}: missing XML model {root:?}"))?;
                let aliases = crate::mjz::urdf_aliases(entry, &root, &mut archive, &xml, assets)?;
                let mount = crate::mjz::mount_path(entry);
                let document = format!("{mount}/{root}");
                #[cfg($rust)]
                let (inner, scene) = {
                    let mut model =
                        RustModel::from_archive(&mount, &document, &xml, bytes, assets, &aliases)?;
                    let scene = model.take_scene();
                    (Rc::new(model), scene)
                };
                #[cfg($native)]
                let inner = backend::Library::open_installed()?.load_archived_model(
                    &mount,
                    &document,
                    bytes,
                    assets.iter().chain(&aliases),
                )?;
                #[cfg($native)]
                let scene = inner.scene();
                Ok(Self {
                    inner,
                    scene,
                    #[cfg($rust)]
                    original_mjb: None,
                })
            }

            pub fn make_data(&self) -> Result<Data, String> {
                #[cfg($rust)]
                if self.inner.arena_memory == Some(0) {
                    return Err("Could not allocate MuJoCo data arena".into());
                }
                #[cfg($rust)]
                let userdata = {
                    let mut userdata = Vec::new();
                    userdata
                        .try_reserve_exact(self.inner.nuserdata)
                        .map_err(|error| format!("Could not allocate MuJoCo userdata: {error}"))?;
                    userdata.resize(self.inner.nuserdata, 0.);
                    userdata
                };
                #[cfg($rust)]
                let inner = RustData::new(&self.inner);
                #[cfg($native)]
                let inner = self.inner.make_data()?;
                Ok(Data {
                    inner,
                    body_mocap_ids: self.scene.body_mocap_ids.clone(),
                    drag: None,
                    user_sensor_callback: None,
                    user_actuator_callback: None,
                    control_callback: None,
                    split_pending: false,
                    #[cfg($rust)]
                    model: self.inner.clone(),
                    #[cfg($rust)]
                    userdata,
                })
            }

            pub fn name(&self) -> &str {
                &self.scene.name
            }
            pub fn timestep(&self) -> f64 {
                self.scene.timestep
            }
            /// Global visualization settings associated with the compiled model.
            #[cfg(any(test, feature = "viewer-metadata"))]
            pub fn visual(&self) -> &crate::VisualSettings {
                &self.scene.visual
            }
            /// Scene bounds and scaling statistics at the model's reference pose.
            pub fn statistics(&self) -> &crate::SceneStatistics {
                &self.scene.statistics
            }
            pub fn geoms(&self) -> &[Geom] {
                &self.scene.geoms
            }
            #[cfg(test)]
            pub(crate) fn geom_bounding_radius_trace(&self, geom: usize) -> f64 {
                #[cfg($rust)]
                return self.inner.geom_radius(&self.inner.geoms[geom]);
                #[cfg($native)]
                self.inner.geom_bounding_radius_trace(geom)
            }
            pub fn sites(&self) -> &[Site] {
                &self.scene.sites
            }
            pub fn tendons(&self) -> &[crate::TendonInfo] {
                &self.scene.tendons
            }
            pub fn meshes(&self) -> &[Mesh] {
                &self.scene.meshes
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn mesh_polygon_normals_trace(&self, mesh: usize) -> Vec<[f64; 3]> {
                #[cfg($rust)]
                return self.inner.mesh_polygon_normals_trace(mesh);
                #[cfg($native)]
                self.inner.mesh_polygon_normals_trace(mesh)
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn mesh_vertex_polygons_trace(&self, mesh: usize) -> Vec<Vec<usize>> {
                #[cfg($rust)]
                return self.inner.mesh_vertex_polygons_trace(mesh);
                #[cfg($native)]
                self.inner.mesh_vertex_polygons_trace(mesh)
            }
            /// Per-corner attributes in the same order as `meshes()`.
            #[cfg(any(test, feature = "viewer-metadata"))]
            pub fn mesh_attributes(&self) -> &[crate::MeshAttributes] {
                &self.scene.mesh_attributes
            }
            #[cfg(any(test, feature = "viewer-metadata"))]
            pub fn materials(&self) -> &[crate::Material] {
                &self.scene.materials
            }
            #[cfg(any(test, feature = "viewer-metadata"))]
            pub fn textures(&self) -> &[crate::Texture] {
                &self.scene.textures
            }
            pub fn heightfields(&self) -> &[crate::HeightField] {
                &self.scene.heightfields
            }
            pub fn flexes(&self) -> &[crate::Flex] {
                &self.scene.flexes
            }

            pub fn skins(&self) -> &[crate::Skin] {
                &self.scene.skins
            }
            pub fn cameras(&self) -> &[Camera] {
                &self.scene.cameras
            }
            #[cfg(any(test, feature = "viewer-metadata"))]
            pub fn lights(&self) -> &[crate::Light] {
                &self.scene.lights
            }
            /// Look up a nonempty name in a compiled object table. Body and XBody share IDs.
            pub fn name2id(&self, kind: crate::ObjectType, name: &str) -> Option<usize> {
                if name.is_empty() || name.contains('\0') { return None; }
                #[cfg($rust)]
                return self.inner.name2id(&self.scene, kind, name);
                #[cfg($native)]
                self.inner.name2id(kind, name)
            }

            /// Borrow an object's name. Unnamed objects and invalid IDs return None.
            pub fn id2name(&self, kind: crate::ObjectType, id: usize) -> Option<&str> {
                #[cfg($rust)]
                return self.inner.id2name(&self.scene, kind, id);
                #[cfg($native)]
                self.inner.id2name(kind, id)
            }

            /// MuJoCo input signature label at a zero-based index local to the actuator.
            pub fn actuator_input_name(&self, id: usize, input: usize) -> Option<&str> {
                self.inner.actuator_input_name(id, input)
            }

            /// Kinematic trees in compiled model order, excluding static bodies.
            pub fn kinematic_trees(&self) -> Vec<crate::KinematicTree> {
                self.inner.kinematic_trees()
            }

            /// Whether the resolved constraint Jacobian mode is sparse.
            pub fn is_sparse(&self) -> bool {
                #[cfg($rust)]
                return !crate::dynamics::uses_dense_jacobian(&self.inner);
                #[cfg($native)]
                self.inner.is_sparse()
            }

            /// Whether contact constraints use pyramidal friction cones.
            pub fn is_pyramidal(&self) -> bool {
                #[cfg($rust)]
                return !self.inner.contacts.elliptic;
                #[cfg($native)]
                self.inner.is_pyramidal()
            }

            /// Whether PGS or no-slip refinement requires the dual problem.
            pub fn is_dual(&self) -> bool {
                #[cfg($rust)]
                return matches!(self.inner.solver, crate::mjcf::Solver::ProjectedGaussSeidel)
                    || self.inner.noslip_iterations > 0;
                #[cfg($native)]
                self.inner.is_dual()
            }

            /// Upstream contact capacity before filtering for two geom IDs.
            /// MuJoCo 4.0.1 accepts a margin flag but uses the same bound for both values.
            pub fn max_contact(&self, a: usize, b: usize, has_margin: bool) -> Option<usize> {
                #[cfg($rust)]
                {
                    let _ = has_margin;
                    crate::collision::max_contact(&self.inner, a, b)
                }
                #[cfg($native)]
                self.inner.max_contact(a, b, has_margin)
            }

            /// Total mass of all bodies except the world.
            pub fn total_mass(&self) -> f64 {
                #[cfg($rust)]
                return self.inner.bodies.iter().skip(1).map(|b| b.inertia.mass).sum();
                #[cfg($native)]
                self.inner.total_mass()
            }

            pub fn actuator_names(&self) -> impl Iterator<Item = &str> {
                self.scene.actuator_names.iter().map(String::as_str)
            }
            pub fn actuator_id(&self, name: &str) -> Option<usize> {
                self.name2id(crate::ObjectType::Actuator, name)
            }
            /// Control history layout by actuator ID.
            pub fn ctrl_history_info(&self, id: usize) -> Option<crate::HistoryInfo> {
                self.inner.history_info(crate::simulation::HistoryTarget::Control(id))
            }

            /// Sensor history layout by sensor ID.
            pub fn sensor_history_info(&self, id: usize) -> Option<crate::HistoryInfo> {
                self.inner.history_info(crate::simulation::HistoryTarget::Sensor(id))
            }

            /// Compiled transmission, control and activation layout and limits.
            pub fn actuator_info(&self, id: usize) -> Option<crate::ActuatorInfo> {
                self.inner.actuator_info(id)
            }

            /// Control slots in `Data::ctrl()` for the given actuator, in MuJoCo input order.
            pub fn actuator_controls(&self, id: usize) -> Option<std::ops::Range<usize>> {
                self.scene
                    .actuator_controls
                    .get(id)
                    .map(|(range, _)| range.clone())
            }
            /// Force output slots in `Data::actuator_force()` for the given actuator.
            pub fn actuator_outputs(&self, id: usize) -> Option<std::ops::Range<usize>> {
                self.scene.actuator_outputs.get(id).cloned()
            }
            /// Labels in `Data::ctrl()` order.
            pub fn control_names(&self) -> impl Iterator<Item = String> + '_ {
                self.actuator_names()
                    .zip(&self.scene.actuator_controls)
                    .enumerate()
                    .flat_map(|(id, (name, (slots, spec)))| {
                        let name = if name.is_empty() {
                            format!("Actuator {}", id + 1)
                        } else {
                            name.into()
                        };
                        let is_orientation = self.scene.actuator_outputs[id].len() == 3;
                        let labels = ["position", "velocity", "feedforward", "voltage", "pressure"];
                        let orientation: &[&str] = if *spec == 2 {
                            &["w", "x", "y", "z"]
                        } else {
                            &["x", "y", "z"]
                        };
                        let mut scalar_inputs = labels
                            .into_iter()
                            .enumerate()
                            .filter(move |(index, _)| spec & (1 << index) != 0)
                            .map(|(_, input)| input);
                        slots.clone().enumerate().map(move |(index, _)| {
                            let input = if is_orientation {
                                orientation.get(index).copied()
                            } else if slots.len() > 1 {
                                scalar_inputs.next()
                            } else {
                                None
                            };
                            if let Some(input) = input {
                                format!("{name} {input}")
                            } else {
                                name.clone()
                            }
                        })
                    })
            }
            /// Integrate generalized positions in place, including local ball and free rotations.
            /// Negative time steps are allowed. No simulation state is accessed.
            pub fn integrate_pos(&self, position: &mut [f64], velocity: &[f64], dt: f64) -> Result<(), String> {
                use crate::view::ModelView;
                validate_state(self.nq(), position)?;
                validate_state(self.nv(), velocity)?;
                if !dt.is_finite() {
                    return Err("Position integration requires a finite time step".into());
                }
                #[cfg($rust)]
                crate::dynamics::integrate_pos(&self.inner, position, velocity, dt);
                #[cfg($native)]
                self.inner.integrate_pos(position, velocity, dt);
                Ok(())
            }

            /// Compute the velocity taking `first` to `second` in `dt`, using the shortest
            /// rotation for ball and free joints. The result has one entry per velocity DOF.
            pub fn differentiate_pos(&self, first: &[f64], second: &[f64], dt: f64) -> Result<Vec<f64>, String> {
                use crate::view::ModelView;
                validate_state(self.nq(), first)?;
                validate_state(self.nq(), second)?;
                if !dt.is_finite() || dt == 0. {
                    return Err("Position differentiation requires a finite nonzero time step".into());
                }
                let mut velocity = vec![0.; self.nv()];
                #[cfg($rust)]
                crate::dynamics::differentiate_pos(&self.inner, first, second, dt, &mut velocity);
                #[cfg($native)]
                self.inner.differentiate_pos(first, second, dt, &mut velocity);
                Ok(velocity)
            }

            /// Normalize every free and ball quaternion in a generalized position vector.
            pub fn normalize_quat(&self, position: &mut [f64]) -> Result<(), String> {
                use crate::view::ModelView;
                validate_state(self.nq(), position)?;
                #[cfg($rust)]
                crate::dynamics::normalize_positions(&self.inner, position);
                #[cfg($native)]
                self.inner.normalize_pos(position);
                Ok(())
            }

            pub fn joint_id(&self, name: &str) -> Option<usize> {
                self.name2id(crate::ObjectType::Joint, name)
            }
            pub(crate) fn plastic_start(&self, kind: crate::ObjectType, id: usize) -> Option<usize> {
                use crate::ObjectType::*;
                #[cfg($rust)]
                return match kind {
                    Joint => self.inner.joints.get(id)?.plastic_address,
                    Tendon => self.inner.tendons.get(id)?.plastic_address,
                    Flex => self.inner.flexes.get(id)?.elasticity.plastic_address,
                    _ => None,
                };
                #[cfg($native)]
                {
                    let m = self.inner.raw();
                    let (adr, count) = match kind {
                        Joint => (m.jnt_plasticadr, m.njnt),
                        Tendon => (m.tendon_plasticadr, m.ntendon),
                        Flex => (m.flex_plasticadr, m.nflex),
                        _ => return None,
                    };
                    if id >= count as usize { return None; }
                    usize::try_from(unsafe { *adr.add(id) }).ok()
                }
            }

            pub fn joint_qpos(&self, id: usize) -> Option<std::ops::Range<usize>> {
                let (_, kind, start, _) = *self.scene.joints.get(id)?;
                Some(start..start + kind.widths().0)
            }
            pub fn joint_dofs(&self, id: usize) -> Option<std::ops::Range<usize>> {
                let (_, kind, _, start) = *self.scene.joints.get(id)?;
                Some(start..start + kind.widths().1)
            }
            pub fn body_id(&self, name: &str) -> Option<usize> {
                self.name2id(crate::ObjectType::Body, name)
            }
            pub fn body_can_move(&self, id: usize) -> bool {
                self.scene.bodies.get(id).is_some_and(|body| body.1)
            }
            /// Index of the mocap pose that moves this body rigidly, if any.
            pub fn body_mocap_id(&self, id: usize) -> Option<usize> {
                self.scene.body_mocap_ids.get(id).copied().flatten()
            }
            pub fn geom_id(&self, name: &str) -> Option<usize> {
                self.name2id(crate::ObjectType::Geom, name)
            }
            pub fn site_id(&self, name: &str) -> Option<usize> {
                self.name2id(crate::ObjectType::Site, name)
            }
            pub fn camera_id(&self, name: &str) -> Option<usize> {
                self.name2id(crate::ObjectType::Camera, name)
            }
            /// Number of compiled slots, including unnamed slots reserved with nkey.
            pub fn keyframe_count(&self) -> usize {
                self.scene.keyframe_names.len()
            }

            /// Read a snapshot of the current contents of a keyframe slot.
            pub fn keyframe(&self, index: usize) -> Option<crate::Keyframe> {
                #[cfg($rust)]
                return self.inner.keyframe_updates.borrow().get(&index)
                    .or_else(|| self.inner.keyframes.get(index)).cloned();
                #[cfg($native)]
                self.inner.keyframe(index)
            }

            /// Save data from this model into an existing slot. All data instances
            /// see the new keyframe on their next reset to that slot.
            pub fn set_keyframe(&mut self, index: usize, data: &Data) -> Result<(), String> {
                if index >= self.keyframe_count() {
                    return Err("Unknown keyframe".into());
                }
                #[cfg($rust)]
                {
                    if !Rc::ptr_eq(&self.inner, &data.model) {
                        return Err("Keyframe data belongs to another model".into());
                    }
                    let d = &data.inner;
                    self.inner.keyframe_updates.borrow_mut().insert(index, crate::Keyframe {
                        name: self.inner.keyframes[index].name.clone(),
                        time: d.time,
                        qpos: d.qpos.clone(),
                        qvel: d.qvel.clone(),
                        act: d.act.clone(),
                        ctrl: d.ctrl.clone(),
                        mocap_pos: d.mocap_pos.clone(),
                        mocap_quat: d.mocap_quat.clone(),
                        plastic: d.plastic.clone(),
                    });
                    Ok(())
                }
                #[cfg($native)]
                self.inner.set_keyframe(index, &data.inner)
            }

            pub fn keyframe_id(&self, name: &str) -> Option<usize> {
                self.scene.keyframe_names.iter().position(|value| !name.is_empty() && value == name)
            }
            /// Index into `State::EqualityActive` for the named constraint.
            pub fn equality_id(&self, name: &str) -> Option<usize> {
                self.scene.equality_names.iter().position(|value| !name.is_empty() && value == name)
            }

            /// Number of compiled plugin instances, including anonymous ones.
            pub fn plugin_count(&self) -> usize {
                self.scene.controller_names.len()
            }

            /// Registered implementation name for a compiled plugin instance.
            pub fn plugin_kind(&self, id: usize) -> Option<&str> {
                #[cfg($rust)]
                return Some(&self.inner.plugins.get_index(id)?.1.kind);
                #[cfg($native)]
                self.inner.plugin_kind(id)
            }

            /// Get a plugin attribute as compiled. A recognized but unset
            /// attribute returns an empty string. Unknown attributes return None.
            pub fn plugin_config(&self, id: usize, attribute: &str) -> Option<&str> {
                #[cfg($rust)]
                {
                    let plugin = self.inner.plugins.get_index(id)?.1;
                    let (_, keys) = crate::builtin_plugins::layout(&plugin.kind)?;
                    if !keys.contains(&attribute) {
                        return None;
                    }
                    Some(plugin.config.get(attribute).map_or("", String::as_str))
                }
                #[cfg($native)]
                self.inner.plugin_config(id, attribute)
            }

            pub fn controller_id(&self, name: &str) -> Option<usize> {
                self.scene
                    .controller_names
                    .iter()
                    .position(|value| value == name)
            }

            pub fn custom_text(&self, name: &str) -> Option<&str> {
                self.scene
                    .custom
                    .text
                    .iter()
                    .find(|(key, _)| key == name)
                    .map(|(_, text)| text.as_str())
            }

            /// The values of a named MJCF custom numeric array.
            pub fn custom_numeric(&self, name: &str) -> Option<&[f64]> {
                self.scene
                    .custom
                    .numeric
                    .iter()
                    .find(|(key, _)| key == name)
                    .map(|(_, values)| values.as_slice())
            }

            /// The resolved objects and parameters of a named MJCF custom tuple.
            pub fn custom_tuple(&self, name: &str) -> Option<&[crate::TupleElement]> {
                self.scene
                    .custom
                    .tuples
                    .iter()
                    .find(|(key, _)| key == name)
                    .map(|(_, elements)| elements.as_slice())
            }

            /// The compiled number of user values per object of this type.
            pub fn object_user_width(&self, kind: crate::ObjectType) -> Option<usize> {
                self.scene.user_data.width(kind)
            }

            /// The compiled user values for an object, including any zero padding.
            pub fn object_user(&self, kind: crate::ObjectType, id: usize) -> Option<&[f64]> {
                self.scene.user_data.row(kind, id)
            }

            pub fn sensors(&self) -> &[crate::SensorInfo] {
                &self.scene.sensors
            }

            pub fn sensor_id(&self, name: &str) -> Option<usize> {
                self.name2id(crate::ObjectType::Sensor, name)
            }

            pub fn to_hermetic_mjb(&self) -> Result<Vec<u8>, String> {
                #[cfg($rust)]
                if let Some(texture) = self.scene.textures.iter().find(|texture| texture.width == 0) {
                    return Err(format!("Missing bytes for referenced texture {:?}", texture.name));
                }
                #[cfg($rust)]
                return match &self.original_mjb {
                    Some(bytes) => crate::mjb::export_with_keyframes(&self.inner, bytes),
                    None => crate::mjb::write(&self.inner, &self.scene),
                };
                #[cfg($native)]
                self.inner.to_hermetic_mjb()
            }
        }

        pub struct Data {
            #[cfg($rust)]
            inner: RustData,
            #[cfg($native)]
            inner: backend::Data,
            #[cfg($rust)]
            model: Rc<RustModel>,
            #[cfg($rust)]
            userdata: Vec<f64>,
            body_mocap_ids: Rc<[Option<usize>]>,
            user_sensor_callback: Option<UserSensorCallback>,
            user_actuator_callback: Option<UserActuatorCallback>,
            control_callback: Option<ControlCallback>,
            split_pending: bool,
            pub drag: Option<Drag>,
        }

        impl Data {
            #[cfg(all(test, $rust, feature = "native-bindings"))]
            pub(crate) fn set_ipc_trace_state(&mut self, multiplier: &[f64], age: &[i32]) {
                self.inner.set_ipc_trace_state(multiplier, age);
            }

            #[cfg(all(test, $rust, feature = "native-bindings"))]
            pub(crate) fn noslip_delassus_trace(&self) -> Vec<f64> {
                self.inner.noslip_delassus_trace().to_vec()
            }

            #[cfg(all(test, $rust, feature = "native-bindings"))]
            pub(crate) fn noslip_rhs_trace(&self) -> Vec<f64> {
                self.inner.noslip_rhs_trace().to_vec()
            }

            #[cfg(all(test, $rust, feature = "native-bindings"))]
            pub(crate) fn noslip_whitened_trace(&self) -> Vec<f64> {
                self.inner.noslip_whitened_trace().to_vec()
            }

            #[cfg(all(test, $rust, feature = "native-bindings"))]
            pub(crate) fn noslip_factor_trace(&self) -> Vec<f64> {
                self.inner.noslip_factor_trace().to_vec()
            }

            #[cfg(all(test, $native, feature = "rust-engine"))]
            pub(crate) fn noslip_delassus_trace(&self) -> Vec<f64> {
                self.inner.noslip_delassus_trace()
            }

            #[cfg(all(test, $native, feature = "rust-engine"))]
            pub(crate) fn noslip_rhs_trace(&self) -> Vec<f64> {
                self.inner.noslip_rhs_trace()
            }

            #[cfg(all(test, $native, feature = "rust-engine"))]
            pub(crate) fn noslip_whitened_trace(&self) -> Vec<f64> {
                self.inner.noslip_whitened_trace()
            }

            #[cfg(all(test, $native, feature = "rust-engine"))]
            pub(crate) fn noslip_factor_trace(&self) -> Vec<f64> {
                self.inner.noslip_factor_trace()
            }

            #[cfg(all(test, $rust))]
            pub(crate) fn generalized_constraint_force_trace(&self) -> &[f64] {
                self.inner.generalized_constraint_force_trace()
            }

            #[cfg(all(test, $native))]
            pub(crate) fn generalized_constraint_force_trace(&self) -> &[f64] {
                self.inner.generalized_constraint_force_trace()
            }

            #[cfg(all(test, $native))]
            pub(crate) fn folded_flex_trace(&self) -> Vec<usize> {
                self.inner.folded_flex_trace()
            }

            #[cfg(all(test, $native))]
            pub(crate) fn ccd_witness_trace(&self, geoms: [usize; 2]) -> Vec<f64> {
                self.inner.ccd_witness_trace(geoms)
            }

            #[cfg(all(test, $native))]
            pub(crate) fn ccd_contacts_trace(
                &self,
                geoms: [usize; 2],
                max_contacts: usize,
            ) -> Vec<f64> {
                self.inner.ccd_contacts_trace(geoms, max_contacts)
            }


            #[cfg($native)]
            pub fn ffi(&self) -> &crate::ffi::mjData {
                self.inner.raw()
            }

            pub(crate) fn qpos_qvel_mut(&mut self) -> (&mut [f64], &mut [f64]) {
                #[cfg($rust)]
                {
                    (&mut self.inner.qpos, &mut self.inner.qvel)
                }
                #[cfg($native)]
                {
                    self.inner.qpos_qvel_mut()
                }
            }

            /// Evaluate the model's user sensors during `forward` and `step`.
            ///
            /// The callback is invoked once per user sensor in stage and model order.
            /// Each output slice starts at zero and uses the authored cutoff after the
            /// callback returns. Registration survives resets of this simulation.
            /// On builds with unwinding, a callback panic is returned as a simulation error.
            /// The native backend requires the library's global sensor callback slot to
            /// be available and reports a simulation error if another application owns it.
            pub fn set_user_sensor_callback(
                &mut self,
                callback: impl FnMut(UserSensorContext<'_>, &mut [f64]) + 'static,
            ) {
                self.user_sensor_callback = Some(UserSensorCallback::new(callback));
            }

            /// Return user sensors to the default zero readings.
            pub fn clear_user_sensor_callback(&mut self) {
                self.user_sensor_callback = None;
            }

            /// Evaluate MJCF user actuator dynamics, gain, and bias during `forward` and `step`.
            ///
            /// The output contains one derivative per activation state for dynamics, or one
            /// scalar for gain or bias. Outputs start at the native defaults of zero for
            /// dynamics and bias and one for gain. Registration survives resets.
            /// Native MuJoCo's application actuator callback slots must be available.
            /// On builds with unwinding, a callback panic is returned as a simulation error.
            pub fn set_user_actuator_callback(
                &mut self,
                callback: impl FnMut(UserActuatorContext<'_>, &mut [f64]) + 'static,
            ) {
                self.user_actuator_callback = Some(UserActuatorCallback::new(callback));
            }

            /// Restore the native default behavior for user actuators.
            pub fn clear_user_actuator_callback(&mut self) {
                self.user_actuator_callback = None;
            }

            /// Supply control inputs and generalized forces during `forward` and `step`.
            ///
            /// The callback runs after position and velocity sensors and before actuation.
            /// It also runs during Runge–Kutta evaluations and is retained across resets.
            /// On builds with unwinding, a panic discards that invocation's outputs and
            /// is returned as a simulation error. The native callback slot must be available.
            pub fn set_control_callback(
                &mut self,
                callback: impl FnMut(ControlContext<'_>, ControlOutput<'_>) + 'static,
            ) {
                self.control_callback = Some(ControlCallback::new(callback));
            }

            /// Restore controls and applied forces to application-managed values.
            pub fn clear_control_callback(&mut self) {
                self.control_callback = None;
            }

            /// Prepare position and velocity dynamics, contacts and sensors, then invoke control.
            /// Time stays fixed. Only change controls or applied forces before calling `step2`.
            pub fn step1(&mut self) -> Result<(), String> {
                self.check_forward_tendon_equalities()?;
                self.split_pending = false;
                let drag = self.drag.filter(|&drag| !self.apply_mocap_drag(drag));
                let mut callbacks = EvaluationCallbacks {
                    sensor: self.user_sensor_callback.as_mut(),
                    actuator: self.user_actuator_callback.as_mut(),
                    control: self.control_callback.as_mut(),
                };
                #[cfg($rust)]
                let result = {
                    self.inner.drag = drag;
                    self.inner.step1(&self.model, &mut self.userdata, &mut callbacks)
                };
                #[cfg($native)]
                let result = {
                    let _ = drag;
                    self.inner.step1(&mut callbacks)
                };
                self.finish_callback_evaluation(result)?;
                self.split_pending = true;
                Ok(())
            }

            /// Apply inputs, solve constraints, sample acceleration sensors and advance time.
            /// As in MuJoCo, split RK4 steps use Euler integration.
            pub fn step2(&mut self) -> Result<(), String> {
                if !std::mem::take(&mut self.split_pending) {
                    return Err("step2 requires a successful step1".into());
                }
                let mut callbacks = EvaluationCallbacks {
                    sensor: self.user_sensor_callback.as_mut(),
                    actuator: self.user_actuator_callback.as_mut(),
                    control: self.control_callback.as_mut(),
                };
                #[cfg($rust)]
                let result = self.inner.step2(&self.model, &mut self.userdata, &mut callbacks);
                #[cfg($native)]
                let result = self.inner.step2(self.drag.filter(|drag| self.body_mocap_ids.get(drag.body).is_some_and(Option::is_none)), &mut callbacks);
                self.finish_callback_evaluation(result)
            }

            /// Advance one timestep with semi-implicit Euler using the current
            /// dynamics outputs. Call forward first to evaluate the forces.
            pub fn euler(&mut self) -> Result<(), String> {
                self.integrate(crate::simulation::IntegrationMethod::Euler)
            }

            /// Take an RK4 step using the current dynamics outputs as stage one.
            /// The three remaining stages evaluate dynamics and control callbacks.
            pub fn runge_kutta(&mut self) -> Result<(), String> {
                self.check_forward_tendon_equalities()?;
                self.integrate(crate::simulation::IntegrationMethod::Rk4)
            }

            /// Advance from the current dynamics outputs using the model's
            /// implicit or implicitfast integrator. Other configurations return an error.
            pub fn implicit(&mut self) -> Result<(), String> {
                self.integrate(crate::simulation::IntegrationMethod::Implicit)
            }

            fn integrate(&mut self, method: crate::simulation::IntegrationMethod) -> Result<(), String> {
                let mut callbacks = EvaluationCallbacks {
                    sensor: self.user_sensor_callback.as_mut(),
                    actuator: self.user_actuator_callback.as_mut(),
                    control: self.control_callback.as_mut(),
                };
                #[cfg($rust)]
                let result = self.inner.integrate(&self.model, method, &mut callbacks);
                #[cfg($native)]
                let result = self.inner.integrate(method, &mut callbacks);
                if result.is_ok() {
                    self.split_pending = false;
                }
                self.finish_callback_evaluation(result)
            }

            pub fn step(&mut self) -> Result<(), String> {
                self.step_with_sensor_stage(Some(crate::SensorStage::Position))
            }

            pub(in crate::simulation) fn step_with_sensor_stage(&mut self, _first_sensor_stage: Option<crate::SensorStage>) -> Result<(), String> {
                self.check_forward_tendon_equalities()?;
                self.split_pending = false;
                let drag = self.drag.filter(|&drag| !self.apply_mocap_drag(drag));
                let mut callbacks = EvaluationCallbacks {
                    sensor: self.user_sensor_callback.as_mut(),
                    actuator: self.user_actuator_callback.as_mut(),
                    control: self.control_callback.as_mut(),
                };
                #[cfg($rust)]
                let result = {
                    self.inner.drag = drag;
                    self.inner.step_with_callbacks(
                        &self.model, &mut self.userdata, &mut callbacks, _first_sensor_stage,
                    )
                };
                #[cfg($native)]
                let result = self.inner.step_with_drag(drag, &mut callbacks);
                self.finish_callback_evaluation(result)
            }

            pub fn forward(&mut self) -> Result<(), String> {
                self.forward_skip(crate::ForwardSkip::None, false)
            }

            /// Reuse stages from a previous forward evaluation without advancing time.
            /// The caller must keep the inputs of reused stages unchanged. Use None
            /// after reset, integration, or a change to positions or mocap poses.
            /// Skipping sensors preserves readings and suppresses user sensor callbacks.
            /// Control and actuator callbacks still run.
            pub fn forward_skip(&mut self, skip: crate::ForwardSkip, skip_sensors: bool) -> Result<(), String> {
                if matches!(skip, crate::ForwardSkip::None) {
                    self.check_forward_tendon_equalities()?;
                }
                self.split_pending = false;
                let drag = self.drag.filter(|&drag| !self.apply_mocap_drag(drag));
                let mut callbacks = EvaluationCallbacks {
                    sensor: self.user_sensor_callback.as_mut(),
                    actuator: self.user_actuator_callback.as_mut(),
                    control: self.control_callback.as_mut(),
                };
                #[cfg($rust)]
                let result = {
                    self.inner.drag = drag;
                    self.inner
                        .forward_skip(&self.model, &mut callbacks, skip, skip_sensors)
                };
                #[cfg($native)]
                let result = self.inner.forward_skip(drag, &mut callbacks, skip, skip_sensors);
                self.finish_callback_evaluation(result)
            }

            fn finish_callback_evaluation(&mut self, result: Result<(), String>) -> Result<(), String> {
                let sensor_result = self
                    .user_sensor_callback
                    .as_mut()
                    .map_or(Ok(()), UserSensorCallback::finish);
                let actuator_result = self
                    .user_actuator_callback
                    .as_mut()
                    .map_or(Ok(()), UserActuatorCallback::finish);
                let control_result = self
                    .control_callback
                    .as_mut()
                    .map_or(Ok(()), ControlCallback::finish);
                result
                    .and(sensor_result)
                    .and(actuator_result)
                    .and(control_result)
            }

            fn apply_mocap_drag(&mut self, drag: Drag) -> bool {
                let Some(id) = self.body_mocap_ids.get(drag.body).copied().flatten() else {
                    return false;
                };
                self.kinematics();
                let point = self.body_poses()[drag.body].transform_point(&drag.local_point.into());
                let offset = drag.target - point.coords;
                for (coordinate, delta) in self.mocap_pos_mut()[3 * id..3 * id + 3]
                    .iter_mut()
                    .zip(offset.iter())
                {
                    *coordinate += delta;
                }
                true
            }

            /// Count and most recent information for a MuJoCo warning category.
            pub fn warning(&self, kind: crate::WarningKind) -> crate::WarningStat {
                self.inner.warning(kind)
            }

            /// Record an application warning in the same counters used by the engine.
            pub fn record_warning(&mut self, kind: crate::WarningKind, info: i32) {
                self.inner.record_warning(kind, info)
            }

            /// Check positions and apply the model's automatic reset policy.
            pub fn check_pos(&mut self) {
                #[cfg($rust)]
                self.inner.check_pos(&self.model, &mut self.userdata);
                #[cfg($native)]
                self.inner.check_pos();
            }

            /// Check awake velocities and apply the model's automatic reset policy.
            pub fn check_vel(&mut self) {
                #[cfg($rust)]
                self.inner.check_vel(&self.model, &mut self.userdata);
                #[cfg($native)]
                self.inner.check_vel();
            }

            /// Check awake accelerations. An automatic reset also reruns forward dynamics.
            pub fn check_acc(&mut self) -> Result<(), String> {
                let mut callbacks = EvaluationCallbacks {
                    sensor: self.user_sensor_callback.as_mut(),
                    actuator: self.user_actuator_callback.as_mut(),
                    control: self.control_callback.as_mut(),
                };
                #[cfg($rust)]
                let result = self.inner.check_acc(&self.model, &mut self.userdata, &mut callbacks);
                #[cfg($native)]
                let result = self.inner.check_acc(&mut callbacks);
                self.finish_callback_evaluation(result)
            }

            /// Reset control inputs to zero or the identity quaternion.
            /// Leaves activation, input histories and any pending split step intact.
            pub fn reset_ctrl(&mut self) {
                #[cfg($rust)]
                RustData::reset_ctrl(&self.model, &mut self.inner.ctrl);
                #[cfg($native)]
                self.inner.reset_ctrl();
            }

            pub fn reset(&mut self) {
                self.split_pending = false;
                self.drag = None;
                #[cfg($rust)]
                {
                    self.inner = RustData::new(&self.model);
                    self.userdata.fill(0.);
                }
                #[cfg($native)]
                self.inner.reset();
            }

            pub fn reset_keyframe(&mut self, index: usize) -> Result<(), String> {
                #[cfg($rust)]
                {
                    self.inner.reset_keyframe(&self.model, index)?;
                    self.userdata.fill(0.);
                }
                #[cfg($native)]
                self.inner.reset_keyframe(index)?;
                self.split_pending = false;
                self.drag = None;
                Ok(())
            }

            /// Refresh body, geom, site, camera, flex and tendon geometry.
            /// Wake sleeping trees affected by edits to state or applied forces.
            /// Actuator transmissions and velocity-stage outputs retain their last values.
            pub fn kinematics(&mut self) {
                #[cfg($rust)]
                self.inner.refresh_position_kinematics(&self.model);
                #[cfg($native)]
                self.inner.kinematics();
            }

            pub fn normalize_quaternions(&mut self) {
                #[cfg($rust)]
                self.inner.normalize_quaternions(&self.model);
                #[cfg($native)]
                self.inner.normalize_quaternions();
            }

            /// State slice for one compiled instance. Stateless plugins return an empty slice.
            pub fn plugin_state(&self, id: usize) -> Option<&[f64]> {
                #[cfg($rust)]
                return self.inner.plugin_state.get(id).map(Vec::as_slice);
                #[cfg($native)]
                self.inner.plugin_state(id)
            }

            /// Edit the instance's portion of State::Plugin in place.
            pub fn plugin_state_mut(&mut self, id: usize) -> Option<&mut [f64]> {
                #[cfg($rust)]
                return self.inner.plugin_state.get_mut(id).map(Vec::as_mut_slice);
                #[cfg($native)]
                self.inner.plugin_state_mut(id)
            }

            pub fn set_controller_reference(&mut self, index: usize) -> Result<(), String> {
                #[cfg($rust)]
                {
                    if index >= self.model.plugins.len() {
                        return Err("Unknown controller".into());
                    }
                    self.inner.set_controller_reference(&self.model, index);
                    Ok(())
                }
                #[cfg($native)]
                self.inner.set_controller_reference(index)
            }

            /// Compute center of mass, linear velocity and angular momentum for
            /// every subtree after forward dynamics. Indexed by body ID, world first.
            pub fn subtree_vel(&mut self) -> Vec<crate::SubtreeMotion> {
                #[cfg($rust)]
                return self.inner.subtree_vel(&self.model);
                #[cfg($native)]
                self.inner.subtree_vel()
            }

            /// Angular then linear velocity at the object origin after forward dynamics.
            /// Supports Body (inertial), XBody (regular), Geom, Site and Camera.
            /// Set local to express both vectors in object axes instead of world axes.
            /// Invalid IDs and objects without frames return None.
            pub fn object_velocity(&self, kind: crate::ObjectType, id: usize, local: bool) -> Option<[f64; 6]> {
                #[cfg($rust)]
                return self.inner.object_velocity(&self.model, kind, id, local);
                #[cfg($native)]
                self.inner.object_velocity(kind, id, local)
            }

            /// Angular then linear acceleration using the same frames as object_velocity.
            /// Includes MuJoCo's negative gravity offset. Run forward after state edits.
            /// The native backend refreshes the post-constraint acceleration cache.
            pub fn object_acceleration(&mut self, kind: crate::ObjectType, id: usize, local: bool) -> Option<[f64; 6]> {
                #[cfg($rust)]
                return self.inner.object_acceleration(&self.model, kind, id, local);
                #[cfg($native)]
                self.inner.object_acceleration(kind, id, local)
            }

            /// Recursive Newton-Euler generalized forces, optionally including qacc.
            /// Uses rigid-body inertia only. Run forward after changing state.
            pub fn rne(&mut self, include_acceleration: bool) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.rne(&self.model, include_acceleration);
                #[cfg($native)]
                self.inner.rne(include_acceleration)
            }

            /// Post-constraint accelerations and wrenches in body order, including world.
            /// Run forward after changing state.
            pub fn rne_post_constraint(&mut self) -> Vec<crate::BodyDynamics> {
                #[cfg($rust)]
                return self.inner.rne_post_constraint(&self.model);
                #[cfg($native)]
                self.inner.rne_post_constraint()
            }

            /// Detect contacts using current poses and discard previous constraint rows.
            /// Call fwd_kinematics first after changing positions.
            pub fn collision(&mut self) -> Result<(), String> {
                #[cfg($rust)]
                {
                    self.inner.collision(&self.model);
                    Ok(())
                }
                #[cfg($native)]
                self.inner.collision()
            }

            /// Build constraint rows, islands and projections after collision
            /// detection with an up-to-date factored mass matrix.
            pub fn make_constraint(&mut self) -> Result<(), String> {
                #[cfg($rust)]
                return self.inner.make_constraint(&self.model);
                #[cfg($native)]
                self.inner.make_constraint()
            }

            /// Append a contact and invalidate previous constraint rows. Returns
            /// the new contact ID. Rebuild constraints before computing forces.
            /// The next collision pass replaces all injected contacts.
            pub fn add_contact(&mut self, contact: crate::ContactSpec) -> Result<usize, String> {
                contact.validate()?;
                #[cfg($rust)]
                return self.inner.add_contact(&self.model, contact);
                #[cfg($native)]
                self.inner.add_contact(contact)
            }

            /// Number of rigid and flex contacts from the last collision pass.
            pub fn ncon(&self) -> usize { self.inner.ncon() }

            /// Contact geometry and frame, indexed from zero through ncon() - 1.
            pub fn contact(&self, id: usize) -> Option<crate::ContactInfo> {
                self.inner.contact(id)
            }

            /// Snapshot the contact sides, frame and solver inputs, including
            /// the local vertex or element index for flex sides.
            pub fn contact_spec(&self, id: usize) -> Option<crate::ContactSpec> {
                self.inner.contact_spec(id)
            }

            /// Rows of the constraint Jacobian and efc_force for this contact.
            /// Returns None for unknown, excluded and unassembled contacts.
            pub fn contact_row_range(&self, id: usize) -> Option<std::ops::Range<usize>> {
                self.inner.contact_row_range(id)
            }

            /// Net contact-frame force followed by torque, including adhesion.
            /// Invalid and excluded contacts return zeros, as in mj_contactForce.
            pub fn contact_force(&self, id: usize) -> [f64; 6] {
                self.inner.contact_force(id)
            }

            pub fn time(&self) -> f64 {
                #[cfg($rust)]
                return self.inner.time;
                #[cfg($native)]
                self.inner.time()
            }

            pub fn body_poses(&self) -> &[Pose] {
                &self.inner.body_poses
            }

            /// Transform a body-local pose using the current kinematics.
            /// Body and Inertia select an entire frame. The Rotation variants
            /// retain the local translation and override only the orientation.
            pub fn local_to_global(&self, body: usize, local: Pose, frame: crate::SameFrame) -> Option<Pose> {
                use crate::SameFrame;
                let parent = *self.body_poses().get(body)?;
                let selected = match frame {
                    SameFrame::None => return Some(parent * local),
                    SameFrame::Body => return Some(parent),
                    SameFrame::BodyRotation => parent,
                    SameFrame::Inertia | SameFrame::InertiaRotation => {
                        #[cfg($rust)]
                        let inertia = parent * self.model.bodies[body].inertial_pose();
                        #[cfg($native)]
                        let inertia = self.inner.inertial_pose(body);
                        if frame == SameFrame::Inertia {
                            return Some(inertia);
                        }
                        inertia
                    }
                };
                Some(Pose::from_parts((parent * local.translation).translation, selected.rotation))
            }

            pub fn geom_poses(&self) -> &[Pose] {
                &self.inner.geom_poses
            }

            #[cfg(test)]
            pub(crate) fn narrowphase_witness_trace(&self, geoms: [usize; 2]) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.narrowphase_witness_trace(&self.model, geoms);
                #[cfg($native)]
                self.inner.narrowphase_witness_trace(geoms)
            }

            #[cfg(test)]
            pub(crate) fn geom_support_trace(
                &self,
                geom: usize,
                directions: &[nalgebra::Vector3<f64>],
            ) -> Vec<f64> {
                #[cfg($rust)]
                return self
                    .inner
                    .geom_support_trace(&self.model, geom, directions);
                #[cfg($native)]
                self.inner.geom_support_trace(geom, directions)
            }

            pub fn site_poses(&self) -> &[Pose] {
                &self.inner.site_poses
            }
            /// World-space vertex positions indexed by each compiled flex's vertex range.
            pub fn flex_positions(&self) -> &[nalgebra::Vector3<f64>] {
                &self.inner.flex_positions
            }

            /// Pick features of one flex using current world-space vertex positions.
            pub fn ray_flex(&self, id: usize, origin: [f64; 3], direction: [f64; 3], options: crate::FlexRayOptions) -> Result<Option<crate::FlexRayHit>, String> {
                let norm = nalgebra::Vector3::from(direction).norm();
                if !origin.iter().all(|value| value.is_finite()) || !norm.is_finite() || norm < 1e-15 {
                    return Err("Flex ray requires a finite origin and a finite, nonzero direction".into());
                }
                #[cfg($rust)]
                return self.inner.ray_flex(&self.model, id, origin, direction, options);
                #[cfg($native)]
                self.inner.ray_flex(id, origin, direction, options)
            }

            /// Current boxes in element order for a rectangular rod. Other flexes have no boxes.
            /// An element whose endpoints coincide has no current box.
            pub fn flex_boxes(&self, id: usize) -> Vec<Option<crate::FlexBox>> {
                #[cfg($rust)]
                {
                    self.model
                        .flexes
                        .get(id)
                        .map_or_else(Vec::new, |flex| {
                            self.inner
                                .rod_boxes(&self.model, flex)
                                .into_iter()
                                .map(|rod_box| rod_box.map(|rod_box| rod_box.geometry))
                                .collect()
                        })
                }
                #[cfg($native)]
                self.inner.flex_boxes(id)
            }

            /// Current world-space path, with pulley markers separating branches.
            /// Fixed tendons have an empty path.
            pub fn tendon_path(&self, id: usize) -> Option<&[crate::TendonPoint]> {
                self.inner.tendon_path(id)
            }

            /// Impedance of the most recent active limit row for this tendon.
            pub fn tendon_limit_impedance(&self, id: usize) -> Option<f64> {
                self.inner.tendon_limit_impedance(id)
            }

            /// Upper spring or free length and effective gravity for an undamped,
            /// frictionless, unactuated two-site tendon under gravity.
            pub fn passive_tendon_span(&self, id: usize) -> Option<(f64, nalgebra::Vector3<f64>)> {
                #[cfg($rust)]
                return self.inner.passive_tendon_span(&self.model, id);
                #[cfg($native)]
                self.inner.passive_tendon_span(id)
            }

            /// Potential and kinetic energy from MuJoCo's latest dynamics evaluation.
            pub fn energy(&self) -> [f64; 2] {
                #[cfg($rust)]
                return self.inner.energy;
                #[cfg($native)]
                self.inner.energy()
            }

            /// Recompute and store potential energy from the current position stage,
            /// even when automatic energy computation is disabled.
            pub fn energy_pos(&mut self) -> f64 {
                #[cfg($rust)]
                return self.inner.energy_pos(&self.model);
                #[cfg($native)]
                self.inner.energy_pos()
            }

            /// Recompute and store kinetic energy using the current mass matrix.
            pub fn energy_vel(&mut self) -> f64 {
                #[cfg($rust)]
                return self.inner.energy_vel();
                #[cfg($native)]
                self.inner.energy_vel()
            }

            /// Compare the last forward solve with inverse dynamics at its acceleration.
            /// Run after forward and before integration. Preserves forward constraint forces.
            /// With no constraints the result is zero and qfrc_inverse is unchanged.
            pub fn compare_fwd_inv(&mut self) -> Result<[f64; 2], String> {
                #[cfg($rust)]
                self.inner.compare_forward_inverse(&self.model)?;
                #[cfg($native)]
                self.inner.compare_fwd_inv()?;
                Ok(self.solver_fwdinv())
            }

            /// Convergence history from the last solve, for up to 20 islands.
            /// A monolithic constraint solve uses the first slot.
            pub fn solver_stats(&self)->Vec<crate::SolverStats>{
                self.inner.solver_stats()
            }

            /// L2 force differences from compare_fwd_inv or a step with `fwdinv` enabled.
            /// The first entry compares generalized constraint forces. The second
            /// compares applied and inverse forces.
            pub fn solver_fwdinv(&self) -> [f64; 2] {
                #[cfg($rust)]
                return self.inner.solver_fwdinv;
                #[cfg($native)]
                self.inner.solver_fwdinv()
            }

            /// Evaluate only the selected sensor stage using current dynamics outputs.
            /// Does not advance time, commit histories or run the control callback.
            /// Use forward_skip(ForwardSkip::None, true) to prepare all three stages.
            pub fn evaluate_sensor_stage(&mut self, stage: crate::SensorStage) -> Result<(), String> {
                #[cfg($rust)]
                let result = self.inner.evaluate_sensor_stage(&self.model, stage, self.user_sensor_callback.as_mut());
                #[cfg($native)]
                let result = self.inner.evaluate_sensor_stage(stage, &mut EvaluationCallbacks {
                    sensor: self.user_sensor_callback.as_mut(),
                    ..Default::default()
                });
                self.finish_callback_evaluation(result)
            }

            /// Latest sensor values. A time step samples the state before integration.
            pub fn sensordata(&self) -> &[f64] {
                #[cfg($rust)]
                return &self.inner.sensordata;
                #[cfg($native)]
                self.inner.sensordata()
            }

            /// Read an actuator input vector at time minus its configured delay.
            /// None selects model interpolation. Without history this returns the current input.
            pub fn read_ctrl(&self, id: usize, time: f64, interp: Option<crate::Interpolation>) -> Option<Vec<f64>> {
                self.read_history(crate::simulation::HistoryTarget::Control(id), time, interp)
            }

            /// Read a sensor at time minus its configured delay, or its current reading
            /// when no history exists. None selects model interpolation.
            pub fn read_sensor(&self, id: usize, time: f64, interp: Option<crate::Interpolation>) -> Option<Vec<f64>> {
                self.read_history(crate::simulation::HistoryTarget::Sensor(id), time, interp)
            }

            fn read_history(&self, target: crate::simulation::HistoryTarget, time: f64, interp: Option<crate::Interpolation>) -> Option<Vec<f64>> {
                if !time.is_finite() { return None; }
                #[cfg($rust)]
                return self.inner.read_history(&self.model, target, time, interp);
                #[cfg($native)]
                self.inner.read_history(target, time, interp)
            }

            /// Replace all control history samples in chronological order.
            /// Omit timestamps to keep the existing time grid and cursor.
            pub fn init_ctrl_history(&mut self, id: usize, times: Option<&[f64]>, values: &[f64]) -> Result<(), String> {
                self.init_history(crate::simulation::HistoryTarget::Control(id), times, values, 0.)
            }

            /// Replace all sensor history samples in chronological order. Phase sets
            /// the last interval tick. Omit timestamps to keep the current time grid.
            pub fn init_sensor_history(&mut self, id: usize, times: Option<&[f64]>, values: &[f64], phase: f64) -> Result<(), String> {
                self.init_history(crate::simulation::HistoryTarget::Sensor(id), times, values, phase)
            }

            fn init_history(&mut self, target: crate::simulation::HistoryTarget, times: Option<&[f64]>, values: &[f64], phase: f64) -> Result<(), String> {
                #[cfg($rust)]
                return self.inner.init_history(&self.model, target, times, values, phase);
                #[cfg($native)]
                self.inner.init_history(target, times, values, phase)
            }

            pub fn sensor(&self, id: usize) -> Option<&[f64]> {
                #[cfg($rust)]
                let (address, size) = self
                    .model
                    .sensors
                    .get(id)
                    .map(|sensor| (sensor.address, sensor.dimension()))?;
                #[cfg($native)]
                let (address, size) = self.inner.sensor_slots(id)?;
                self.sensordata().get(address..address.checked_add(size)?)
            }
            pub fn camera_pose(&self, id: usize) -> Pose {
                #[cfg($rust)]
                return self
                    .model
                    .camera_pose(&self.inner.body_poses, &self.inner.view_centers, id);
                #[cfg($native)]
                self.inner.camera_poses[id]
            }

            /// World position and unit direction of a light in `Model::lights()` order.
            #[cfg(any(test, feature = "viewer-metadata"))]
            pub fn light_pose(&self, id: usize) -> (nalgebra::Vector3<f64>, nalgebra::Vector3<f64>) {
                #[cfg($rust)]
                return self
                    .model
                    .light_pose(&self.inner.body_poses, &self.inner.view_centers, id);
                #[cfg($native)]
                self.inner.light_poses[id]
            }

            /// Number of scalars in the selected MuJoCo state.
            pub fn state_size(&self, signature: impl Into<StateMask>) -> usize {
                let signature = signature.into();
                #[cfg($rust)]
                return signature
                    .components()
                    .map(|part| self.state_component_size(part))
                    .sum();
                #[cfg($native)]
                self.inner.state_size(signature)
            }

            /// Pack state in the order used by MuJoCo's `mj_getState`.
            pub fn state(&self, signature: impl Into<StateMask>) -> Vec<f64> {
                let signature = signature.into();
                #[cfg($rust)]
                {
                    let mut values = Vec::with_capacity(self.state_size(signature));
                    for component in signature.components() {
                        match component {
                            State::History => self.inner.append_history_state(&mut values),
                            State::EqualityActive => {
                                values.extend(
                                    self.inner
                                        .equality_active
                                        .iter()
                                        .map(|value| f64::from(*value)),
                                );
                            }
                            State::Plugin => {
                                values.extend(self.inner.plugin_state.iter().flatten().copied())
                            }
                            _ => values.extend_from_slice(self.state_component_slice(component)),
                        }
                    }
                    values
                }
                #[cfg($native)]
                self.inner.state(signature)
            }

            /// Extract a subset of a packed state without reading or changing live values.
            /// The input must use this model's layout and the supplied source signature.
            pub fn extract_state(
                &self,
                values: &[f64],
                source: impl Into<StateMask>,
                subset: impl Into<StateMask>,
            ) -> Result<Vec<f64>, String> {
                let source = source.into();
                let subset = subset.into();
                if subset.bits() & !source.bits() != 0 {
                    return Err("Requested state is not a subset of the source signature".into());
                }
                if values.len() != self.state_size(source) {
                    return Err("Packed state length does not match the source signature".into());
                }
                let mut result = Vec::with_capacity(self.state_size(subset));
                let mut offset = 0;
                for component in source.components() {
                    let end = offset + self.state_size(component);
                    if subset.bits() & (component as u32) != 0 {
                        result.extend_from_slice(&values[offset..end]);
                    }
                    offset = end;
                }
                Ok(result)
            }

            /// Branch this simulation, sharing the model and copying all data,
            /// including derived quantities and any pending second half of a step.
            /// The new instance starts without user callbacks.
            pub fn try_clone(&self) -> Result<Self, String> {
                Ok(Self {
                    #[cfg($rust)]
                    inner: self.inner.clone(),
                    #[cfg($native)]
                    inner: self.inner.try_clone()?,
                    #[cfg($rust)]
                    model: self.model.clone(),
                    #[cfg($rust)]
                    userdata: self.userdata.clone(),
                    body_mocap_ids: self.body_mocap_ids.clone(),
                    user_sensor_callback: None,
                    user_actuator_callback: None,
                    control_callback: None,
                    split_pending: self.split_pending,
                    drag: self.drag,
                })
            }

            /// Copy all simulation data from another instance of this model.
            /// Preserves callbacks installed on the destination. No forward pass is run.
            pub fn copy_data_from(&mut self, source: &Self) -> Result<(), String> {
                #[cfg($rust)]
                {
                    if !Rc::ptr_eq(&self.model, &source.model) {
                        return Err("Data belongs to another model".into());
                    }
                    self.inner.clone_from(&source.inner);
                    self.userdata.clone_from(&source.userdata);
                }
                #[cfg($native)]
                self.inner.copy_data_from(&source.inner)?;
                self.split_pending = source.split_pending;
                self.drag = source.drag;
                Ok(())
            }

            /// Copy selected state components from another data instance of this model.
            /// Call forward afterward to refresh derived quantities.
            pub fn copy_state_from(&mut self, source: &Self, signature: impl Into<StateMask>) -> Result<(), String> {
                let signature = signature.into();
                #[cfg($rust)]
                {
                    if !Rc::ptr_eq(&self.model, &source.model) {
                        return Err("State belongs to another model".into());
                    }
                    for component in signature.components() {
                        match component {
                            State::EqualityActive => self.inner.equality_active.clone_from(&source.inner.equality_active),
                            State::Plugin => self.inner.plugin_state.clone_from(&source.inner.plugin_state),
                            State::History => self.inner.copy_history_from(&source.inner),
                            _ => self.restore_state_component(component, source.state_component_slice(component)),
                        }
                    }
                    Ok(())
                }
                #[cfg($native)]
                self.inner.copy_state_from(&source.inner, signature)
            }

            /// Restore packed state for this compiled model. Call `forward` to update derived values.
            /// Invalid input leaves the state unchanged.
            pub fn set_state(
                &mut self,
                signature: impl Into<StateMask>,
                values: &[f64],
            ) -> Result<(), String> {
                let signature = signature.into();
                #[cfg($rust)]
                {
                    validate_state_mask(
                        signature,
                        self.state_size(signature),
                        values,
                        |component| self.state_component_size(component),
                        |history| self.inner.validate_history_state(history),
                    )?;
                    let mut remaining = values;
                    for component in signature.components() {
                        let (values, rest) = remaining.split_at(self.state_component_size(component));
                        self.restore_state_component(component, values);
                        remaining = rest;
                    }
                    Ok(())
                }
                #[cfg($native)]
                self.inner.set_state(signature, values)
            }

            #[cfg($rust)]
            fn state_component_size(&self, component: State) -> usize {
                match component {
                    State::History => self.inner.history_state_size(),
                    State::EqualityActive => self.inner.equality_active.len(),
                    State::Plugin => self.inner.plugin_state.iter().map(Vec::len).sum(),
                    _ => self.state_component_slice(component).len(),
                }
            }

            #[cfg($rust)]
            fn state_component_slice(&self, component: State) -> &[f64] {
                match component {
                    State::Time => std::slice::from_ref(&self.inner.time),
                    State::Position => &self.inner.qpos,
                    State::Velocity => &self.inner.qvel,
                    State::Activation => &self.inner.act,
                    State::Plastic => &self.inner.plastic,
                    State::Warmstart => &self.inner.warmstart,
                    State::Control => &self.inner.ctrl,
                    State::AppliedForce => &self.inner.applied_force,
                    State::AppliedBodyWrench => self.inner.applied_body_wrenches.as_flattened(),
                    State::MocapPosition => &self.inner.mocap_pos,
                    State::MocapQuaternion => &self.inner.mocap_quat,
                    State::UserData => &self.userdata,
                    State::EqualityActive | State::Plugin | State::History => unreachable!(),
                }
            }

            #[cfg($rust)]
            fn restore_state_component(&mut self, component: State, values: &[f64]) {
                let target = match component {
                    State::Time => std::slice::from_mut(&mut self.inner.time),
                    State::Position => &mut self.inner.qpos,
                    State::Velocity => &mut self.inner.qvel,
                    State::Activation => &mut self.inner.act,
                    State::Plastic => &mut self.inner.plastic,
                    State::Warmstart => &mut self.inner.warmstart,
                    State::Control => &mut self.inner.ctrl,
                    State::AppliedForce => &mut self.inner.applied_force,
                    State::AppliedBodyWrench => self.inner.applied_body_wrenches.as_flattened_mut(),
                    State::MocapPosition => &mut self.inner.mocap_pos,
                    State::MocapQuaternion => &mut self.inner.mocap_quat,
                    State::UserData => &mut self.userdata,
                    State::History => return self.inner.restore_history_state(values),
                    State::EqualityActive => {
                        for (active, value) in self.inner.equality_active.iter_mut().zip(values) {
                            *active = *value == 1.;
                        }
                        return;
                    }
                    State::Plugin => {
                        for (target, value) in self.inner.plugin_state.iter_mut().flatten().zip(values) {
                            *target = *value;
                        }
                        return;
                    }
                };
                target.copy_from_slice(values);
            }
        }

        state_slices!(
            $rust, $native;
            (qpos, qpos_mut),
            (qvel, qvel_mut),
            (ctrl, ctrl_mut),
            (act, act_mut),
            (mocap_pos, mocap_pos_mut),
            (mocap_quat, mocap_quat_mut)
        );

        impl Data {
            /// World-frame force followed by torque at the center of mass, in body ID order.
            pub fn applied_body_wrenches(&self) -> &[[f64; 6]] {
                #[cfg($rust)]
                return &self.inner.applied_body_wrenches;
                #[cfg($native)]
                self.inner.applied_body_wrenches()
            }

            /// Mutably access the applied body wrenches. Entry zero is reserved for the world.
            pub fn applied_body_wrenches_mut(&mut self) -> &mut [[f64; 6]] {
                #[cfg($rust)]
                return &mut self.inner.applied_body_wrenches;
                #[cfg($native)]
                self.inner.applied_body_wrenches_mut()
            }

            /// Add the generalized force from a world-frame force and torque at a world point.
            ///
            /// The target has one entry per velocity coordinate. Refresh kinematics after
            /// editing positions before calling this method.
            pub fn apply_force_torque(
                &self,
                body: usize,
                force: nalgebra::Vector3<f64>,
                torque: nalgebra::Vector3<f64>,
                point: nalgebra::Vector3<f64>,
                target: &mut [f64],
            ) -> Result<(), String> {
                if body >= self.body_poses().len() {
                    return Err("Unknown MuJoCo body".into());
                }
                if target.len() != self.qvel().len() {
                    return Err("Generalized force target must match the velocity dimension".into());
                }
                if force
                    .iter()
                    .chain(torque.iter())
                    .chain(point.iter())
                    .any(|value| !value.is_finite())
                {
                    return Err("MuJoCo force, torque, and point must be finite".into());
                }
                #[cfg($rust)]
                self.inner
                    .apply_force_torque(&self.model, body, force, torque, point, target);
                #[cfg($native)]
                self.inner
                    .apply_force_torque(body, force, torque, point, target);
                Ok(())
            }

            /// Gravity, Coriolis and centrifugal bias forces.
            pub fn qfrc_bias(&self) -> &[f64] {
                #[cfg($rust)]
                return &self.inner.bias;
                #[cfg($native)]
                self.inner.qfrc_bias()
            }

            /// Generalized elastic forces from joints, tendons and flexes.
            pub fn qfrc_spring(&self) -> &[f64] {
                #[cfg($rust)]
                return &self.inner.spring_force;
                #[cfg($native)]
                self.inner.qfrc_spring()
            }

            /// Generalized damping forces from joints, tendons and flexes.
            pub fn qfrc_damper(&self) -> &[f64] {
                #[cfg($rust)]
                return &self.inner.damper_force;
                #[cfg($native)]
                self.inner.qfrc_damper()
            }

            /// Total generalized passive forces.
            pub fn qfrc_passive(&self) -> &[f64] {
                #[cfg($rust)]
                return &self.inner.passive;
                #[cfg($native)]
                self.inner.qfrc_passive()
            }

            /// Generalized gravity compensation, including compensation routed to actuators.
            pub fn qfrc_gravcomp(&self) -> &[f64] {
                #[cfg($rust)]
                return &self.inner.gravity_compensation;
                #[cfg($native)]
                self.inner.qfrc_gravcomp()
            }

            /// Generalized forces from fluid interaction.
            pub fn qfrc_fluid(&self) -> &[f64] {
                #[cfg($rust)]
                return &self.inner.fluid_force;
                #[cfg($native)]
                self.inner.qfrc_fluid()
            }

            /// Generalized adhesive pull from contact pairs.
            pub fn qfrc_adhesion(&self) -> &[f64] {
                #[cfg($rust)]
                return &self.inner.adhesion_force;
                #[cfg($native)]
                self.inner.qfrc_adhesion()
            }

            /// Refresh body and attached frames, flex geometry and tendon paths.
            /// Does not run collision detection or evaluate sensors.
            pub fn fwd_kinematics(&mut self) -> Result<(), String> {
                #[cfg($rust)]
                {
                    self.inner.fwd_kinematics(&self.model);
                    Ok(())
                }
                #[cfg($native)]
                self.inner.fwd_kinematics()
            }

            /// Refresh kinematics, mass, collisions, constraints and transmissions.
            pub fn fwd_position(&mut self) -> Result<(), String> {
                self.check_forward_tendon_equalities()?;
                #[cfg($rust)]
                return self.inner.fwd_position(&self.model);
                #[cfg($native)]
                self.inner.fwd_position()
            }

            fn check_forward_tendon_equalities(&self) -> Result<(), String> {
                #[cfg($rust)]
                let unsupported = self.model.sleep
                    && self.model.equalities.iter().zip(&self.inner.equality_active).any(|(equality, &active)| {
                        active && matches!(
                            equality.kind,
                            crate::mjcf::EqualityKind::Scalar {
                                first: crate::mjcf::Transmission::Tendon(_),
                                ..
                            }
                        )
                    });
                #[cfg($native)]
                let unsupported = self.inner.has_active_sleeping_tendon_equality();
                if unsupported {
                    return Err("Tendon equality does not yet support sleeping".into());
                }
                Ok(())
            }

            /// Refresh velocity-dependent quantities, passive forces and bias.
            /// Call fwd_position first if positions have changed.
            pub fn fwd_velocity(&mut self) -> Result<(), String> {
                #[cfg($rust)]
                return self.inner.fwd_velocity(&self.model);
                #[cfg($native)]
                self.inner.fwd_velocity()
            }

            /// Evaluate actuator forces and activation derivatives from current
            /// controls and transmission kinematics, without running control callbacks.
            pub fn fwd_actuation(&mut self) -> Result<(), String> {
                #[cfg($rust)]
                let result = {
                    self.inner.fwd_actuation(&self.model, self.user_actuator_callback.as_mut());
                    Ok(())
                };
                #[cfg($native)]
                let result = self.inner.fwd_actuation(&mut EvaluationCallbacks {
                    actuator: self.user_actuator_callback.as_mut(),
                    ..Default::default()
                });
                self.finish_callback_evaluation(result)
            }

            /// Compute smooth force and acceleration from the evaluated actuator,
            /// passive and applied forces. Leaves the final qacc untouched.
            pub fn fwd_acceleration(&mut self) -> Result<(), String> {
                #[cfg($rust)]
                return self.inner.fwd_acceleration(&self.model);
                #[cfg($native)]
                self.inner.fwd_acceleration()
            }

            /// Solve the constraint problem using the current smooth acceleration.
            /// Run fwd_acceleration first after changing the force inputs.
            pub fn fwd_constraint(&mut self) -> Result<(), String> {
                #[cfg($rust)]
                return self.inner.fwd_constraint(&self.model);
                #[cfg($native)]
                self.inner.fwd_constraint()
            }

            /// Actuator forces projected onto velocity coordinates.
            pub fn qfrc_actuator(&self) -> &[f64] {
                #[cfg($rust)]
                return &self.inner.joint_actuator_force;
                #[cfg($native)]
                self.inner.qfrc_actuator()
            }

            /// Externally supplied generalized forces.
            pub fn qfrc_applied(&self) -> &[f64] {
                #[cfg($rust)]
                return &self.inner.applied_force;
                #[cfg($native)]
                self.inner.qfrc_applied()
            }

            /// Net physical force before constraints and discrete metric corrections.
            pub fn qfrc_smooth(&self) -> &[f64] {
                #[cfg($rust)]
                return &self.inner.physical_smooth_force;
                #[cfg($native)]
                self.inner.qfrc_smooth()
            }

            /// Acceleration before applying constraints.
            pub fn qacc_smooth(&self) -> &[f64] {
                #[cfg($rust)]
                return &self.inner.smooth_acceleration;
                #[cfg($native)]
                self.inner.qacc_smooth()
            }

            /// Generalized force from the last inverse dynamics evaluation or constrained comparison.
            pub fn qfrc_inverse(&self) -> &[f64] {
                #[cfg($rust)]
                return &self.inner.inverse_force;
                #[cfg($native)]
                self.inner.qfrc_inverse()
            }

            /// Connected constraint islands in tree order. Empty when islands are disabled.
            pub fn islands(&self) -> Vec<crate::ConstraintIsland> {
                #[cfg($rust)]
                return self.inner.islands(&self.model);
                #[cfg($native)]
                self.inner.islands()
            }

            /// Current sleep state in model index order.
            pub fn sleep_status(&self) -> crate::SleepStatus {
                #[cfg($rust)]
                return self.inner.sleep_status(&self.model);
                #[cfg($native)]
                self.inner.sleep_status()
            }

            /// Snapshot of scalar constraint rows from the latest dynamics evaluation.
            pub fn constraint_rows(&self) -> Vec<crate::ConstraintRow> {
                self.inner.constraint_rows()
            }

            /// Current constraint Jacobian with one row per scalar constraint.
            pub fn constraint_jacobian(&self) -> crate::SparseJacobian {
                self.inner.constraint_jacobian()
            }

            /// Form J * acceleration - reference_acceleration for the current rows.
            pub fn constraint_residual(&self, acceleration: &[f64]) -> Result<Vec<f64>, String> {
                let mut residual = self.mul_jac_vec(acceleration)?;
                self.inner.subtract_constraint_reference(&mut residual);
                Ok(residual)
            }

            /// Evaluate the constraint potential at J * acceleration - reference_acceleration.
            /// Replaces efc_force and qfrc_constraint when rows exist, without
            /// integrating or changing qacc.
            /// Pass true to collect Hessians for contacts in the elliptic cone state.
            pub fn constraint_update(&mut self, residual: &[f64], hessians: bool) -> Result<crate::ConstraintUpdate, String> {
                validate_state(self.nefc(), residual)?;
                Ok(self.inner.constraint_update(residual, hessians))
            }

            /// Solved forces in constraint row order.
            pub fn efc_force(&self) -> &[f64] {
                #[cfg($rust)]
                return &self.inner.dual_force;
                #[cfg($native)]
                self.inner.efc_force()
            }

            /// Time derivatives of actuator activation states.
            pub fn act_dot(&self) -> &[f64] {
                #[cfg($rust)]
                return &self.inner.act_rate;
                #[cfg($native)]
                self.inner.act_dot()
            }

            /// Edit the activation derivatives between forward and direct integration.
            pub fn act_dot_mut(&mut self) -> &mut [f64] {
                #[cfg($rust)]
                return &mut self.inner.act_rate;
                #[cfg($native)]
                self.inner.act_dot_mut()
            }

            /// Edit evaluated accelerations for explicit integration or RK4's first stage.
            /// Implicit updates (including Euler with damping) solve from forces instead.
            pub fn qacc_mut(&mut self) -> &mut [f64] {
                #[cfg($rust)]
                return &mut self.inner.qacc;
                #[cfg($native)]
                self.inner.qacc_mut()
            }

            /// Mutable generalized force input. This is the AppliedForce state component.
            pub fn qfrc_applied_mut(&mut self) -> &mut [f64] {
                #[cfg($rust)]
                return &mut self.inner.applied_force;
                #[cfg($native)]
                self.inner.qfrc_applied_mut()
            }

            /// Generalized constraint forces, projected from solved constraint rows.
            pub fn qfrc_constraint(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.generalized_constraint_force.clone();
                #[cfg($native)]
                self.inner.qfrc_constraint()
            }

            pub fn qacc(&self) -> &[f64] {
                #[cfg($rust)]
                return &self.inner.qacc;
                #[cfg($native)]
                self.inner.qacc()
            }

            #[cfg(all(test, $rust))]
            pub(crate) fn contact_trace(&self) -> Vec<[f64; 7]> {
                self.inner.contact_trace()
            }

            #[cfg(test)]
            pub(crate) fn smooth_acceleration_trace(&self) -> &[f64] {
                #[cfg($rust)]
                return self.inner.smooth_acceleration_trace();
                #[cfg($native)]
                self.inner.smooth_acceleration_trace()
            }

            #[cfg(test)]
            pub(crate) fn smooth_force_components_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.smooth_force_components_trace();
                #[cfg($native)]
                self.inner.smooth_force_components_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn rod_chain_force_components_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.rod_chain_force_components_trace();
                #[cfg($native)]
                self.inner.rod_chain_force_components_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn effective_metric_product_trace(&self, vector: &[f64]) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.effective_metric_product_trace(vector);
                #[cfg($native)]
                self.inner.effective_metric_product_trace(vector)
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn effective_metric_rhs_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.effective_metric_rhs_trace();
                #[cfg($native)]
                self.inner.effective_metric_rhs_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn effective_pcg_product_trace(&self, vector: &[f64]) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.effective_pcg_product_trace(vector);
                #[cfg($native)]
                self.inner.effective_pcg_product_trace(vector)
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn effective_preconditioner_trace(&mut self, _rhs: &[f64]) -> Vec<f64> {
                #[cfg($rust)]
                return self
                    .inner
                    .effective_pcg_preconditioner_trace()
                    .to_vec();
                #[cfg($native)]
                self.inner.effective_preconditioner_trace(_rhs)
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn qh_solve_trace(&self, rhs: &[f64]) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.qh_solve_trace(&self.model, rhs);
                #[cfg($native)]
                self.inner.qh_solve_trace(rhs)
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn effective_preconditioner_inverse_trace(&mut self) -> Vec<f64> {
                #[cfg($rust)]
                return self
                    .inner
                    .effective_pcg_preconditioner_inverse_trace()
                    .to_vec();
                #[cfg($native)]
                self.inner.effective_preconditioner_inverse_trace()
            }

            #[cfg(all(test, feature = "rust-engine"))]
            pub(crate) fn mass_matrix_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.mass_matrix_trace();
                #[cfg($native)]
                self.inner.mass_matrix_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn crb_mass_matrix_probe(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self
                    .inner
                    .composite_mass_matrix(&self.model)
                    .as_slice()
                    .to_vec();
                #[cfg($native)]
                self.inner.mass_matrix_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn reference_factor_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.reference_factor_trace(&self.model);
                #[cfg($native)]
                self.inner.reference_factor_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn reference_factor_input_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.reference_factor_input_trace(&self.model);
                #[cfg($native)]
                self.inner.reference_factor_input_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn reference_factor_input_layout_trace(&self) -> Vec<usize> {
                #[cfg($rust)]
                return self.inner.reference_factor_input_layout_trace(&self.model);
                #[cfg($native)]
                self.inner.reference_factor_input_layout_trace()
            }

            #[cfg(test)]
            pub(crate) fn cg_preconditioner_factor_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.cg_preconditioner_factor_trace().to_vec();
                #[cfg($native)]
                self.inner.cg_preconditioner_factor_trace()
            }

            #[cfg(test)]
            pub(crate) fn constraint_force_trace(&self) -> &[f64] {
                #[cfg($rust)]
                return self.inner.constraint_force_trace();
                #[cfg($native)]
                self.inner.constraint_force_trace()
            }

            #[cfg(all(test, $native))]
            pub(crate) fn update_constraints_for_trace(&mut self, residual: &[f64]) {
                self.inner.update_constraints_for_trace(residual);
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn constraint_jacobian_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.constraint_jacobian_trace();
                #[cfg($native)]
                self.inner.constraint_jacobian_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings", $native))]
            pub(crate) fn constraint_jacobian_columns_trace(&self, row: usize) -> Vec<usize> {
                self.inner.constraint_jacobian_columns_trace(row)
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings", $rust))]
            pub(crate) fn constraint_jacobian_columns_trace(&self, row: usize) -> Vec<usize> {
                self.inner.constraint_jacobian_columns_trace(row)
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings", $native))]
            pub(crate) fn subtree_center_trace(&self) -> Vec<f64> {
                self.inner.subtree_center_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings", $rust))]
            pub(crate) fn subtree_center_trace(&self) -> Vec<f64> {
                self.inner.subtree_center_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings", $native))]
            pub(crate) fn spatial_dof_trace(&self) -> Vec<f64> {
                self.inner.spatial_dof_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings", $native))]
            pub(crate) fn rne_input_trace(&self) -> Vec<f64> {
                self.inner.rne_input_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings", $native))]
            pub(crate) fn rne_acceleration_trace(&self) -> Vec<f64> {
                self.inner.rne_acceleration_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings", $native))]
            pub(crate) fn rne_bias_trace(&self) -> Vec<f64> {
                self.inner.rne_bias_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings", $rust))]
            pub(crate) fn rne_bias_trace(&self) -> Vec<f64> {
                self.inner.rne_bias_trace(&self.model)
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings", $rust))]
            pub(crate) fn spatial_dof_trace(&self) -> Vec<f64> {
                self.inner.spatial_dof_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings", $rust))]
            pub(crate) fn rne_input_trace(&self) -> Vec<f64> {
                self.inner.rne_input_trace(&self.model)
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings", $rust))]
            pub(crate) fn rne_acceleration_trace(&self) -> Vec<f64> {
                self.inner.rne_acceleration_trace(&self.model)
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn constraint_reference_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.constraint_reference_trace();
                #[cfg($native)]
                self.inner.constraint_reference_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn constraint_residual_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.constraint_residual_trace();
                #[cfg($native)]
                self.inner.constraint_residual_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings", $native))]
            pub(crate) fn constraint_residual_for_acceleration_trace(
                &mut self,
                acceleration: &[f64],
            ) -> Vec<f64> {
                self.inner
                    .constraint_residual_for_acceleration_trace(acceleration)
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn constraint_position_velocity_trace(&self) -> (Vec<f64>, Vec<f64>) {
                #[cfg($rust)]
                return self.inner.constraint_position_velocity_trace();
                #[cfg($native)]
                self.inner.constraint_position_velocity_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn constraint_impedance_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.constraint_impedance_trace();
                #[cfg($native)]
                self.inner.constraint_impedance_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn body_inverse_weight_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.body_inverse_weight_trace();
                #[cfg($native)]
                self.inner.body_inverse_weight_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn body_mass_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.model.bodies.iter().map(|body| body.inertia.mass).collect();
                #[cfg($native)]
                self.inner.body_mass_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn body_simple_trace(&self) -> Vec<u8> {
                #[cfg($rust)]
                return self.model.bodies.iter().map(|body| body.simple).collect();
                #[cfg($native)]
                self.inner.body_simple_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn compiled_body_inertia_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self
                    .model
                    .bodies
                    .iter()
                    .enumerate()
                    .flat_map(|(id, body)| {
                        let root = if id == 0 {
                            0
                        } else {
                            let mut root = id;
                            while self.model.bodies[root].parent != 0 {
                                root = self.model.bodies[root].parent;
                            }
                            root
                        };
                        let rotation = body.inertia.rotation.quaternion();
                        let diagonal = body.inertia.local_diagonal.unwrap_or_else(|| {
                            nalgebra::Vector3::new(
                                body.inertia.tensor[(0, 0)],
                                body.inertia.tensor[(1, 1)],
                                body.inertia.tensor[(2, 2)],
                            )
                        });
                        body.inertia
                            .center
                            .iter()
                            .copied()
                            .chain([rotation.w, rotation.i, rotation.j, rotation.k])
                            .chain([diagonal.x, diagonal.y, diagonal.z])
                            .chain([body.inertia.mass, root as f64])
                    })
                    .collect();
                #[cfg($native)]
                self.inner.compiled_body_inertia_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn body_transform_trace(&self, body: usize) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.body_transform_trace(&self.model, body);
                #[cfg($native)]
                self.inner.body_transform_trace(body)
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn geom_local_pose_trace(&self, geom: usize) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.geom_local_pose_trace(&self.model, geom);
                #[cfg($native)]
                self.inner.geom_local_pose_trace(geom)
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn geom_world_position_trace(&self, geom: usize) -> [f64; 3] {
                self.inner.geom_world_position_trace(geom)
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn geom_world_rotation_trace(&self, geom: usize) -> [f64; 9] {
                self.inner.geom_world_rotation_trace(geom)
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn body_names_trace(&self) -> Vec<String> {
                #[cfg($rust)]
                return self
                    .model
                    .bodies
                    .iter()
                    .map(|body| body.name.clone())
                    .collect();
                #[cfg($native)]
                self.inner.body_names_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn geom_body_ids_trace(&self) -> Vec<usize> {
                #[cfg($rust)]
                return self.model.geoms.iter().map(|geom| geom.body).collect();
                #[cfg($native)]
                self.inner.geom_body_ids_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn constraint_diagonal_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.constraint_diagonal_trace();
                #[cfg($native)]
                self.inner.constraint_diagonal_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            #[allow(dead_code)]
            pub(crate) fn constraint_regularizer_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.constraint_regularizer_trace();
                #[cfg($native)]
                self.inner.constraint_regularizer_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn constraint_metric_diagonal_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.constraint_metric_diagonal_trace();
                #[cfg($native)]
                self.inner.constraint_metric_diagonal_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn discrete_metric_diagonal_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.discrete_metric_diagonal_trace();
                #[cfg($native)]
                self.inner.discrete_metric_diagonal_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn effective_metric_diagonal_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.effective_metric_diagonal_trace();
                #[cfg($native)]
                self.inner.effective_metric_diagonal_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn discrete_metric_base_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.discrete_metric_base_trace().to_vec();
                #[cfg($native)]
                self.inner.discrete_metric_base_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn discrete_flex_diagonal_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.discrete_flex_diagonal_trace().to_vec();
                #[cfg($native)]
                self.inner.discrete_flex_diagonal_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn discrete_qh_diagonal_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.discrete_qh_diagonal_trace();
                #[cfg($native)]
                self.inner.discrete_metric_base_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn plastic_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.plastic_trace().to_vec();
                #[cfg($native)]
                self.inner.plastic_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn dof_axis_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.dof_axis_trace();
                #[cfg($native)]
                self.inner.dof_axis_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn rod_chain_weights_trace(&mut self, flex: usize) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.rod_chain_weights_trace(&self.model, flex);
                #[cfg($native)]
                self.inner.rod_chain_weights_trace(flex)
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn rod_chain_frame_trace(&mut self, flex: usize) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.rod_chain_frame_trace(&self.model, flex);
                #[cfg($native)]
                return self.inner.rod_chain_frame_trace(flex);
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn rod_chain_angles_trace(&self, flex: usize) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.rod_chain_angles_trace(&self.model, flex);
                #[cfg($native)]
                self.inner.rod_chain_angles_trace(flex)
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            pub(crate) fn discrete_flex_metric_trace(&self) -> Vec<(usize, usize, f64)> {
                #[cfg($rust)]
                return self.inner.discrete_flex_metric_trace();
                #[cfg($native)]
                self.inner.discrete_flex_metric_trace()
            }


            #[cfg(test)]
            pub(crate) fn constraint_metadata_trace(&self) -> Vec<String> {
                #[cfg($rust)]
                return self.inner.constraint_metadata_trace();
                #[cfg($native)]
                self.inner.constraint_metadata_trace()
            }

            #[cfg(test)]
            pub(crate) fn contact_geom_transform_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.contact_geom_transform_trace();
                #[cfg($native)]
                self.inner.contact_geom_transform_trace()
            }

            #[cfg(test)]
            pub(crate) fn contact_geom_quaternion_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.contact_geom_quaternion_trace();
                #[cfg($native)]
                self.inner.contact_geom_quaternion_trace()
            }

            #[cfg(test)]
            pub(crate) fn contact_geometry_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.contact_geometry_trace();
                #[cfg($native)]
                self.inner.contact_geometry_trace()
            }

            #[cfg(test)]
            pub(crate) fn flex_position_trace(&self) -> Vec<f64> {
                #[cfg($rust)]
                return self.inner.flex_position_trace();
                #[cfg($native)]
                self.inner.flex_position_trace()
            }

            #[cfg(test)]
            pub(crate) fn contact_hessians_trace(&self) -> Vec<(usize, usize, Vec<f64>)> {
                #[cfg($rust)]
                return Vec::new();
                #[cfg($native)]
                self.inner.contact_hessians_trace()
            }

            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            #[allow(dead_code)]
            pub(crate) fn primal_newton_terms_trace(
                &mut self,
            ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
                #[cfg($rust)]
                return (
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                );
                #[cfg($native)]
                self.inner.primal_newton_terms_trace()
            }

            #[cfg(test)]
            pub(crate) fn contact_geom_names_trace(&self) -> Vec<String> {
                #[cfg($rust)]
                return self.inner.contact_geom_names_trace();
                #[cfg($native)]
                self.inner.contact_geom_names_trace()
            }

            #[cfg(test)]
            pub(crate) fn solver_iterations_trace(&self) -> Vec<u32> {
                #[cfg($rust)]
                return self.inner.solver_iterations_trace().to_vec();
                #[cfg($native)]
                self.inner.solver_iterations_trace()
            }

            #[cfg(all(test, $rust))]
            pub(crate) fn primal_hessian_trace(&self) -> Vec<f64> {
                self.inner.primal_hessian_trace().to_vec()
            }

            #[cfg(all(test, $rust))]
            pub(crate) fn newton_gradient_trace(&self) -> Vec<f64> {
                self.inner.newton_gradient_trace().to_vec()
            }

            #[cfg(all(test, $rust))]
            pub(crate) fn newton_momentum_trace(&self) -> Vec<f64> {
                self.inner.newton_momentum_trace().to_vec()
            }

            #[cfg(all(test, $rust))]
            pub(crate) fn newton_smooth_force_trace(&self) -> Vec<f64> {
                self.inner.newton_smooth_force_trace().to_vec()
            }

            #[cfg(all(test, $rust))]
            pub(crate) fn newton_constraint_gradient_trace(&self) -> Vec<f64> {
                self.inner.newton_constraint_gradient_trace().to_vec()
            }

            #[cfg(all(test, $rust))]
            pub(crate) fn newton_row_gradient_trace(&self) -> Vec<f64> {
                self.inner.newton_row_gradient_trace().to_vec()
            }

            #[cfg(all(test, $rust))]
            pub(crate) fn newton_row_indices_trace(&self) -> Vec<usize> {
                self.inner.newton_row_indices_trace().to_vec()
            }

            #[cfg(all(test, $rust))]
            pub(crate) fn newton_row_residual_trace(&self) -> Vec<(usize, f64)> {
                self.inner.newton_row_residual_trace().to_vec()
            }

            #[cfg(all(test, $rust))]
            pub(crate) fn newton_direction_trace(&self) -> Vec<f64> {
                self.inner.newton_direction_trace().to_vec()
            }

            #[cfg(all(test, $rust))]
            pub(crate) fn newton_dof_trace(&self) -> Vec<usize> {
                self.inner.newton_dof_trace().to_vec()
            }

            #[cfg(all(test, $rust))]
            pub(crate) fn newton_factor_trace(&self) -> Vec<f64> {
                self.inner.newton_factor_trace().to_vec()
            }

            #[cfg(test)]
            pub(crate) fn solver_improvement_trace(&self) -> Vec<Vec<f64>> {
                #[cfg($rust)]
                return self
                    .inner
                    .solver_improvement_trace()
                    .iter()
                    .map(|values| values.to_vec())
                    .collect();
                #[cfg($native)]
                self.inner.solver_improvement_trace()
            }

            #[cfg(test)]
            pub(crate) fn ipc_trace_state(&self) -> (Vec<f64>, Vec<i32>) {
                #[cfg($rust)]
                return self.inner.ipc_trace_state();
                #[cfg($native)]
                self.inner.ipc_trace_state()
            }

            /// Rebuild actuator lengths and moments from the current poses, tendon
            /// paths and contacts. Use forward to also refresh collisions and velocities.
            pub fn transmission(&mut self) {
                #[cfg($rust)]
                self.inner.prepared_transmission(&self.model);
                #[cfg($native)]
                self.inner.transmission();
            }

            /// Transmission lengths in output order after forward dynamics.
            pub fn actuator_length(&self) -> Vec<f64> {
                self.inner.actuator_length()
            }

            /// Transmission velocities cached by the latest velocity evaluation.
            pub fn actuator_velocity(&self) -> &[f64] {
                #[cfg($rust)]
                return &self.inner.actuator_velocity;
                #[cfg($native)]
                self.inner.actuator_velocity()
            }

            /// Moment arms with one sparse row per actuator output.
            pub fn actuator_moment(&self) -> crate::SparseJacobian {
                #[cfg($rust)]
                return self.inner.actuator_moment();
                #[cfg($native)]
                self.inner.transmission_rows(true)
            }

            /// Current tendon lengths, in tendon ID order.
            pub fn ten_length(&self) -> Vec<f64> {
                self.inner.ten_length()
            }

            /// Tendon velocities from the latest dynamics evaluation.
            pub fn ten_velocity(&self) -> Vec<f64> {
                self.inner.ten_velocity()
            }

            /// Tendon length Jacobian with one sparse row per tendon.
            pub fn tendon_jacobian(&self) -> crate::SparseJacobian {
                #[cfg($rust)]
                return self.inner.tendon_jacobian();
                #[cfg($native)]
                self.inner.transmission_rows(false)
            }

            pub fn actuator_force(&self) -> &[f64] {
                #[cfg($rust)]
                return &self.inner.actuator_force;
                #[cfg($native)]
                self.inner.actuator_force()
            }
        }

        impl crate::view::ModelView for Model {
            type Data = Data;

            fn object_id(&self, kind: crate::view::ObjectKind, name: &str) -> Option<usize> {
                use crate::view::ObjectKind;
                match kind {
                    ObjectKind::Actuator => self.actuator_id(name),
                    ObjectKind::Body => self.body_id(name),
                    ObjectKind::Camera => self.camera_id(name),
                    ObjectKind::Geom => self.geom_id(name),
                    ObjectKind::Joint => self.joint_id(name),
                    ObjectKind::Plugin => self.name2id(crate::ObjectType::Plugin, name),
                    ObjectKind::Site => self.site_id(name),
                }
            }
            fn nq(&self) -> usize {
                #[cfg($rust)]
                return self.inner.qpos0.len();
                #[cfg($native)]
                self.inner.dimensions().0
            }
            fn nv(&self) -> usize {
                #[cfg($rust)]
                return self.inner.nv;
                #[cfg($native)]
                self.inner.dimensions().1
            }
            fn ngeom(&self) -> usize {
                self.scene.geoms.len()
            }
            fn joint_type(&self, joint: usize) -> crate::view::JointType {
                use crate::{JointKind, view::JointType};
                match self.scene.joints[joint].1 {
                    JointKind::Free => JointType::Free,
                    JointKind::Ball => JointType::Ball,
                    JointKind::Slide => JointType::Slide,
                    JointKind::Hinge => JointType::Hinge,
                }
            }
            fn joint_qposadr(&self, joint: usize) -> usize {
                self.scene.joints[joint].2
            }
            fn joint_dofadr(&self, joint: usize) -> usize {
                self.scene.joints[joint].3
            }
            fn body_parent(&self, body: usize) -> usize {
                #[cfg($rust)]
                return self.inner.bodies[body].parent;
                #[cfg($native)]
                self.inner.body_parent(body)
            }
            fn geom_body(&self, geom: usize) -> usize {
                self.scene.geoms[geom].body
            }
            fn geom_type(&self, geom: usize) -> crate::view::GeomType {
                #[cfg($rust)]
                let code = self.inner.geoms[geom].mujoco_type();
                #[cfg($native)]
                let code = self.inner.geom_type(geom);
                crate::view::GeomType::from_code(code)
            }
            fn geom_size(&self, geom: usize) -> [f64; 3] {
                self.scene.geoms[geom].size.into()
            }
            fn geom_collides(&self, geom: usize) -> bool {
                #[cfg($rust)]
                return {
                    let geom = &self.inner.geoms[geom];
                    geom.contype != 0 || geom.conaffinity != 0
                };
                #[cfg($native)]
                self.inner.geom_collision(geom).0
            }
            fn geom_margin(&self, geom: usize) -> f64 {
                #[cfg($rust)]
                return self.inner.geoms[geom].softness.margin;
                #[cfg($native)]
                self.inner.geom_collision(geom).1
            }
            fn geom_mesh_vertices(&self, geom: usize) -> Vec<[f64; 3]> {
                match self.scene.geoms[geom].shape {
                    crate::Shape::Mesh(mesh) => self.scene.meshes[mesh]
                        .vertices
                        .iter()
                        .map(|v| [v.x, v.y, v.z])
                        .collect(),
                    _ => Vec::new(),
                }
            }
            fn actuator_controls(&self, actuator: usize) -> std::ops::Range<usize> {
                Model::actuator_controls(self, actuator).unwrap_or(0..0)
            }
            fn make_data(&self) -> Result<Data, String> {
                Model::make_data(self)
            }
        }

        impl crate::view::DataView for Data {
            fn qpos(&self) -> &[f64] {
                Data::qpos(self)
            }
            fn qpos_mut(&mut self) -> &mut [f64] {
                Data::qpos_mut(self)
            }
            fn qvel(&self) -> &[f64] {
                Data::qvel(self)
            }
            fn qvel_mut(&mut self) -> &mut [f64] {
                Data::qvel_mut(self)
            }
            fn ctrl(&self) -> &[f64] {
                Data::ctrl(self)
            }
            fn ctrl_mut(&mut self) -> &mut [f64] {
                Data::ctrl_mut(self)
            }
            fn body_frame(&self, body: usize) -> crate::view::Frame {
                pose_frame(&self.body_poses()[body])
            }
            fn body_quat(&self, body: usize) -> [f64; 4] {
                let q = self.body_poses()[body].rotation.quaternion();
                [q.w, q.i, q.j, q.k]
            }
            fn geom_frame(&self, geom: usize) -> crate::view::Frame {
                pose_frame(&self.geom_poses()[geom])
            }
            fn site_frame(&self, site: usize) -> crate::view::Frame {
                pose_frame(&self.site_poses()[site])
            }
            fn camera_frame(&self, camera: usize) -> crate::view::Frame {
                pose_frame(&self.camera_pose(camera))
            }
            fn contacts(&self) -> Vec<crate::view::ContactRecord> {
                self.inner.contact_records()
            }
            fn forward(&mut self) -> Result<(), String> {
                Data::forward(self)
            }
            fn step1(&mut self) -> Result<(), String> {
                Data::step1(self)
            }
            fn step2(&mut self) -> Result<(), String> {
                Data::step2(self)
            }
            fn step(&mut self) -> Result<(), String> {
                Data::step(self)
            }
            fn normalize_quaternions(&mut self) {
                Data::normalize_quaternions(self)
            }
            fn set_controller_reference(&mut self, plugin: usize, joints: &[usize]) -> Result<(), String> {
                let values = crate::view::controller_reference(self.qpos(), joints, |joint| {
                    #[cfg($rust)]
                    return self.model.joints.get(joint).map(|j| j.qpos);
                    #[cfg($native)]
                    self.inner.joint_position_address(joint)
                })?;
                let state = self.plugin_state_mut(plugin).ok_or("Unknown controller plugin")?;
                crate::view::seed_reference(state, &values)
            }
        }

    };
}

#[cfg(feature = "rust-engine")]
pub mod rust {
    define_simulation!(all(), any());
    pub type MjModel = crate::wrappers::mj_model::BackendModel<Model>;
    pub type MjData<M> = crate::wrappers::mj_data::BackendData<M, Model>;
    pub type MjSpec = crate::wrappers::mj_editing::BackendSpec<Model>;
}

#[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
pub mod native {
    define_simulation!(any(), all());
    pub type MjModel = crate::wrappers::mj_model::BackendModel<Model>;
    pub type MjData<M> = crate::wrappers::mj_data::BackendData<M, Model>;
    pub type MjSpec = crate::wrappers::mj_editing::BackendSpec<Model>;
}

#[cfg(all(
    not(feature = "rust-engine"),
    feature = "native-bindings",
    not(target_arch = "wasm32")
))]
pub use native::{Data, Model};
#[cfg(feature = "rust-engine")]
pub use rust::{Data, Model};

#[cfg(test)]
mod state_mask_tests {
    use super::*;

    const MODEL: &str = r#"<mujoco model="checkpoint">
        <option timestep=".01" gravity="0 0 0"/>
        <size nuserdata="2"/>
        <worldbody>
            <body name="slider">
                <joint name="axis" type="slide" axis="1 0 0" stiffness="2" springyield=".4"
                       damping=".2"/>
                <geom size=".1" mass="2"/>
            </body>
            <body name="target" mocap="true" pos="0 1 0">
                <geom size=".1" contype="0" conaffinity="0"/>
            </body>
        </worldbody>
        <equality><joint joint1="axis" active="false"/></equality>
        <actuator>
            <general joint="axis" dyntype="filter" dynprm=".05" nsample="5"
                     delay=".02" interp="linear"/>
        </actuator>
        <sensor><jointpos joint="axis" nsample="4" delay=".01"/></sensor>
    </mujoco>"#;

    fn checkpoint_xml() -> String {
        MODEL
            .replace("nuserdata=\"2\"", "nuserdata=\"2\" nkey=\"2\"")
            .replace(
                "</mujoco>",
                r#"<keyframe><key name="saved" time=".5"/></keyframe></mujoco>"#,
            )
    }

    #[test]
    fn local_to_global_frame_modes() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::SameFrame::*;
        let xml = r#"<mujoco><worldbody><body pos="1 2 3" euler="0 0 90">
          <freejoint/><inertial pos=".2 0 0" euler="90 0 0" mass="1" diaginertia="1 1 1"/>
          <site pos="0 .4 0" euler="0 90 0"/><site pos=".2 0 0" euler="90 0 0"/>
          <site pos="0 .4 0"/><site pos="0 .4 0" euler="90 0 0"/>
          </body></worldbody></mujoco>"#;
        let model = Model::from_xml(xml, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.forward().unwrap();
        let local = Pose::new(
            nalgebra::Vector3::new(0., 0.4, 0.),
            nalgebra::Vector3::y() * std::f64::consts::FRAC_PI_2,
        );
        for (frame, site) in [None, Inertia, BodyRotation, InertiaRotation]
            .into_iter()
            .zip(data.site_poses())
        {
            let actual = data.local_to_global(1, local, frame).unwrap();
            assert!((actual.to_homogeneous() - site.to_homogeneous()).amax() < 1e-10);
        }
        assert_eq!(
            data.local_to_global(1, local, Body),
            Some(data.body_poses()[1])
        );
        assert!(data.local_to_global(2, local, None).is_none());
    }

    #[test]
    fn extract_state_and_reset_controls() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(MODEL, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.ctrl_mut()[0] = 0.75;
        data.set_state(State::UserData, &[2., 3.]).unwrap();
        for _ in 0..7 {
            data.step().unwrap();
        }
        data.step1().unwrap();
        let full = StateMask::INTEGRATION;
        let packed = data.state(full);
        let subset = State::Time | State::History | State::Control | State::UserData;
        let expected = data.state(subset);
        data.reset_ctrl();
        assert_eq!(data.ctrl_mut(), &[0.]);
        assert_eq!(data.extract_state(&packed, full, subset).unwrap(), expected);
        let rest = StateMask::from_bits(full.bits() & !(State::Control as u32)).unwrap();
        assert_eq!(
            data.extract_state(&packed, full, rest).unwrap(),
            data.state(rest)
        );
        assert!(data.extract_state(&packed[1..], full, subset).is_err());
        assert!(data.extract_state(&expected, subset, full).is_err());
        assert!(
            data.extract_state(&packed, full, StateMask::from_bits(0).unwrap())
                .unwrap()
                .is_empty()
        );
        data.step2().unwrap();

        let xml = r#"<mujoco><worldbody><body><joint name="b" type="ball"/>
          <geom size=".1"/></body></worldbody><actuator><motor joint="b"/>
          <orientation joint="b" input="quat"/></actuator></mujoco>"#;
        let model = Model::from_xml(xml, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.ctrl_mut().fill(0.5);
        data.reset_ctrl();
        assert_eq!(data.ctrl_mut(), &[0., 1., 0., 0., 0.]);
    }

    #[test]
    fn actuator_input_aliases_and_blank_overrides_compile_and_round_trip() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <default><default class="quat"><orientation input="quat"/></default></default>
            <worldbody>
                <body><joint name="b" type="ball"/><geom size=".1"/></body>
                <body><joint name="j"/><geom size=".1"/></body>
            </worldbody>
            <actuator>
                <orientation joint="b" input=" pos "/>
                <orientation joint="b" input="vel"/>
                <orientation joint="b" class="quat" input=" "/>
                <pid joint="j" input=""/>
                <dcmotor joint="j" input=" " resistance="1" motorconst="1"/>
                <general joint="j" input="" gaintype="user"/>
            </actuator>
        </mujoco>"#;
        let assets = Assets::new();
        let source = Model::from_xml(xml, &assets).unwrap();
        let imported =
            Model::from_bytes("inputs.mjb", &source.to_hermetic_mjb().unwrap(), &assets).unwrap();
        let controls = [0..3, 3..7, 7..10, 10..12, 12..13, 13..14];
        let check = |actual: Vec<_>, defaults: &[f64]| {
            assert_eq!(actual, controls);
            assert_eq!(defaults[3], 1.);
            assert_eq!(defaults.iter().sum::<f64>(), 1.);
        };
        for model in [&source, &imported] {
            let data = model.make_data().unwrap();
            check(
                (0..controls.len()).map(|id| model.actuator_controls(id).unwrap()).collect(),
                data.ctrl(),
            );
        }
        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
            let data = native.make_data().unwrap();
            check(
                (0..controls.len()).map(|id| native.actuator_controls(id).unwrap()).collect(),
                data.ctrl(),
            );
        }
    }

    #[test]
    fn pid_auxiliary_ranges_enable_limits_only_for_increasing_bounds() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <default><pid input="pos vel ff" velrange="2 1" ffrange="3 3"/></default>
            <worldbody><body><joint name="j"/><geom size=".1"/></body></worldbody>
            <actuator><pid joint="j" posrange="-1 1"/></actuator>
        </mujoco>"#;
        let assets = Assets::new();
        let model = Model::from_xml(xml, &assets).unwrap();
        let loaded =
            Model::from_bytes("pid.mjb", &model.to_hermetic_mjb().unwrap(), &assets).unwrap();
        let expected = [Some([-1., 1.]), None, None];
        for model in [&model, &loaded] {
            assert_eq!(model.actuator_info(0).unwrap().control_limits, expected);
            let mut data = model.make_data().unwrap();
            data.set_state(State::Control, &[0., 0., 4.]).unwrap();
            data.forward().unwrap();
            assert_eq!(data.actuator_force(), &[4.]);
        }
        let invalid = xml.replace(
            r#"<pid joint="j" posrange="-1 1"/>"#,
            r#"<pid joint="j" input="vel ff" ctrllimited="true"/>"#,
        );
        assert!(Model::from_xml(&invalid, &assets).is_err());
        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            use crate::backends::native;
            let native = native::Model::from_xml(xml, &assets).unwrap();
            assert_eq!(native.actuator_info(0).unwrap().control_limits, expected);
            let mut data = native.make_data().unwrap();
            data.set_state(State::Control, &[0., 0., 4.]).unwrap();
            data.forward().unwrap();
            assert_eq!(data.actuator_force(), &[4.]);
            assert!(native::Model::from_xml(&invalid, &assets).is_err());
        }
    }

    #[test]
    fn actuator_shortcuts_retain_inherited_activation_ranges() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <default>
                <general dyntype="filterexact" dynprm=".2" actrange="-1 1" actlimited="false"/>
                <default class="small"><intvelocity actrange="-.4 .4" actlimited="false"/></default>
            </default>
            <worldbody><body><joint name="j"/><geom size=".1"/></body></worldbody>
            <actuator>
                <general joint="j"/>
                <position joint="j" timeconst=".3"/>
                <cylinder joint="j" class="small"/>
                <general joint="j" class="small"/>
                <dcmotor joint="j" resistance="1" motorconst="1"/>
            </actuator>
        </mujoco>"#;
        let assets = Assets::new();
        let source = Model::from_xml(xml, &assets).unwrap();
        let roundtrip =
            Model::from_bytes("ranges.mjb", &source.to_hermetic_mjb().unwrap(), &assets).unwrap();
        let expected = [None, Some([-1., 1.]), Some([-0.4, 0.4]), Some([-0.4, 0.4]), None];
        for model in [&source, &roundtrip] {
            for (id, limit) in expected.into_iter().enumerate() {
                assert_eq!(model.actuator_info(id).unwrap().activation_limit, limit);
            }
        }
        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
            for (id, limit) in expected.into_iter().enumerate() {
                assert_eq!(native.actuator_info(id).unwrap().activation_limit, limit);
            }
        }
    }

    #[test]
    fn copy_data_preserves_derived_values() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco><worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body name="ball" pos="0 0 .09"><freejoint/><geom size=".1"/></body>
          </worldbody><sensor><framepos objtype="body" objname="ball"/></sensor></mujoco>"#;
        let model = Model::from_xml(xml, &Assets::new()).unwrap();
        let mut src = model.make_data().unwrap();
        src.forward().unwrap();
        assert_eq!(src.ncon(), 1);
        assert!(!src.efc_force().is_empty());
        let mut dst = model.make_data().unwrap();
        dst.copy_data_from(&src).unwrap();
        for copy in [dst, src.try_clone().unwrap()] {
            assert_eq!(copy.ncon(), src.ncon());
            assert_eq!(copy.efc_force(), src.efc_force());
            assert_eq!(copy.solver_stats(), src.solver_stats());
            assert_eq!(copy.sensordata(), src.sensordata());
            assert_eq!(copy.qacc(), src.qacc());
        }
    }

    #[test]
    fn copy_data_branches_split_step() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(MODEL, &Assets::new()).unwrap();
        let mut src = model.make_data().unwrap();
        src.ctrl_mut()[0] = 0.75;
        src.set_state(State::UserData, &[4., 5.]).unwrap();
        for _ in 0..7 {
            src.step().unwrap();
        }
        src.step1().unwrap();
        src.set_control_callback(|_, _| panic!("source callback invoked"));
        let mut branch = src.try_clone().unwrap();
        let mut dst = model.make_data().unwrap();
        let called = std::rc::Rc::new(std::cell::Cell::new(false));
        let flag = called.clone();
        dst.set_control_callback(move |_, _| flag.set(true));
        dst.copy_data_from(&src).unwrap();
        let other = Model::from_xml(MODEL, &Assets::new()).unwrap();
        assert!(dst.copy_data_from(&other.make_data().unwrap()).is_err());
        assert!(!called.get());
        src.step2().unwrap();
        for copy in [&mut dst, &mut branch] {
            copy.step2().unwrap();
            assert_eq!(
                copy.state(StateMask::INTEGRATION),
                src.state(StateMask::INTEGRATION)
            );
        }
        branch.ctrl_mut()[0] = -0.25;
        assert_eq!(src.ctrl_mut()[0], 0.75);
        branch.step().unwrap();
        assert!(!called.get());
        dst.step().unwrap();
        assert!(called.get());
    }

    #[test]
    fn copy_state_and_save_live_keyframe() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let assets = Assets::new();
        let mut model = Model::from_xml(&checkpoint_xml(), &assets).unwrap();
        let mut src = model.make_data().unwrap();
        let mut dst = model.make_data().unwrap();
        src.ctrl_mut()[0] = 0.75;
        for _ in 0..7 {
            src.step().unwrap();
        }
        src.set_state(
            State::Position | State::Velocity | State::Activation,
            &[0.3, -0.1, 0.2],
        )
        .unwrap();
        src.set_state(
            State::MocapPosition | State::MocapQuaternion,
            &[1., 2., 3., 0.8, 0., 0., 0.6],
        )
        .unwrap();
        src.set_state(State::Plastic, &[0.125]).unwrap();
        src.set_state(State::UserData | State::EqualityActive, &[1., 2., 4.])
            .unwrap();
        src.qfrc_applied_mut()[0] = 3.;
        let partial = State::History | State::Velocity | State::EqualityActive | State::UserData;
        dst.copy_state_from(&src, partial).unwrap();
        assert_eq!(dst.state(partial), src.state(partial));
        assert_eq!(dst.qpos(), [0.]);
        assert_eq!(dst.time(), 0.);
        dst.copy_state_from(&src, StateMask::INTEGRATION).unwrap();
        assert_eq!(
            dst.state(StateMask::INTEGRATION),
            src.state(StateMask::INTEGRATION)
        );
        let mut pending = model.make_data().unwrap();
        pending.step1().unwrap();
        let saved = pending.state(StateMask::INTEGRATION);
        assert!(pending.reset_keyframe(model.keyframe_count()).is_err());
        assert_eq!(pending.state(StateMask::INTEGRATION), saved);
        pending.step2().unwrap();
        assert_eq!(pending.time(), model.timestep());

        pending.step1().unwrap();
        pending.reset_keyframe(0).unwrap();
        assert!(pending.step2().is_err());
        let foreign = Model::from_xml(&checkpoint_xml(), &assets)
            .unwrap()
            .make_data()
            .unwrap();
        assert!(
            dst.copy_state_from(&foreign, StateMask::INTEGRATION)
                .is_err()
        );
        assert_eq!(
            dst.state(StateMask::INTEGRATION),
            src.state(StateMask::INTEGRATION)
        );
        assert_eq!(model.keyframe_count(), 2);
        assert!(model.set_keyframe(0, &foreign).is_err());
        assert!(model.set_keyframe(2, &src).is_err());
        assert_eq!(model.keyframe(0).unwrap().time, 0.5);
        assert!(model.keyframe(2).is_none());
        model.set_keyframe(0, &src).unwrap();
        let snapshot = model.keyframe(0).unwrap();
        assert_eq!(snapshot.name, "saved");
        assert_eq!(snapshot.plastic, [0.125]);
        let mask = State::Time
            | State::Position
            | State::Velocity
            | State::Activation
            | State::MocapPosition
            | State::MocapQuaternion
            | State::Control
            | State::Plastic;
        let expected = src.state(mask);
        src.reset();
        dst.reset_keyframe(0).unwrap();
        assert_eq!(dst.state(mask), expected);
        assert_eq!(dst.state(State::UserData), [0., 0.]);
        assert_eq!(dst.qfrc_applied(), [0.]);
        let mut fresh = model.make_data().unwrap();
        fresh.reset_keyframe(0).unwrap();
        assert_eq!(fresh.state(mask), expected);
        let bytes = model.to_hermetic_mjb().unwrap();
        let mut loaded = Model::from_bytes("saved.mjb", &bytes, &assets).unwrap();
        assert_eq!(loaded.keyframe(0).unwrap(), snapshot);
        let mut edited = loaded.make_data().unwrap();
        edited.reset_keyframe(0).unwrap();
        edited.qpos_mut()[0] = 0.95;
        loaded.set_keyframe(1, &edited).unwrap();
        let exported = loaded.to_hermetic_mjb().unwrap();
        let roundtrip = Model::from_bytes("updated.mjb", &exported, &assets).unwrap();
        assert_eq!(roundtrip.keyframe(0).unwrap(), snapshot);
        assert_eq!(roundtrip.keyframe(1).unwrap().qpos, [0.95]);
        assert_eq!(roundtrip.keyframe(1).unwrap().name, "");
    }

    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    #[test]
    fn edited_native_binary_roundtrips_keyframes_only() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let assets = Assets::new();
        let mut native =
            crate::backends::native::Model::from_xml(&checkpoint_xml(), &assets).unwrap();
        let original = native.to_hermetic_mjb().unwrap();
        let mut rust = Model::from_bytes("checkpoint.mjb", &original, &assets).unwrap();
        let mut a = rust.make_data().unwrap();
        let mut b = native.make_data().unwrap();
        let mask = State::Time
            | State::Position
            | State::Velocity
            | State::Activation
            | State::Control
            | State::Plastic;
        let values = [0.2, 0.7, 0.1, 0.4, 0.6, 0.03];
        a.set_state(mask, &values).unwrap();
        b.set_state(mask, &values).unwrap();
        rust.set_keyframe(0, &a).unwrap();
        native.set_keyframe(0, &b).unwrap();
        assert_eq!(rust.keyframe(0), native.keyframe(0));
        let bytes = rust.to_hermetic_mjb().unwrap();
        assert_eq!(bytes, native.to_hermetic_mjb().unwrap());
        let loaded =
            crate::backends::native::Model::from_bytes("saved.mjb", &bytes, &assets).unwrap();
        let mut d = loaded.make_data().unwrap();
        d.reset_keyframe(0).unwrap();
        assert_eq!(d.state(mask), values);
    }
    #[test]
    fn shared_state_masks_pack_in_bit_order_and_validate_before_restore() {
        #[cfg(not(feature = "rust-engine"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(MODEL, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        let mask = State::UserData | State::EqualityActive | State::Time;
        assert_eq!(data.state_size(mask), 4);
        data.set_state(mask, &[0.125, 1., 5., 8.]).unwrap();
        assert_eq!(data.state(mask), [0.125, 1., 5., 8.]);
        assert_eq!(data.state(State::EqualityActive), [1.]);
        assert_eq!(data.state_size(StateMask::default()), 0);
        data.set_state(StateMask::default(), &[]).unwrap();
        assert_eq!(StateMask::from_bits(mask.bits()), Some(mask));
        assert_eq!(StateMask::from_bits(1 << 15), None);

        let initial = data.state(StateMask::INTEGRATION);
        assert!(data.set_state(mask, &[4., 0.5, 2., 3.]).is_err());
        assert!(data.set_state(mask, &[4., 0., 2., f64::NAN]).is_err());
        assert!(data.set_state(mask, &[4., 0., 2.]).is_err());
        let mask = State::Time | State::History;
        let mut invalid_history = data.state(mask);
        invalid_history[0] = 4.;
        invalid_history[2] = 5.;
        assert!(data.set_state(mask, &invalid_history).is_err());
        assert_eq!(data.state(StateMask::INTEGRATION), initial);
    }

    #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
    #[test]
    fn integration_state_transfers_between_rust_and_native_mjb_models() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let assets = Assets::new();
        let library = crate::native::Library::open_installed().unwrap();
        let native_xml = library
            .load_bundle("checkpoint.xml", MODEL.as_bytes(), &assets)
            .unwrap();
        let rust_xml = Model::from_xml(MODEL, &assets).unwrap();
        let rust_mjb = Model::from_bytes(
            "native.mjb",
            &native_xml.to_hermetic_mjb().unwrap(),
            &assets,
        )
        .unwrap();
        let native_mjb = library
            .load_mjb(&rust_xml.to_hermetic_mjb().unwrap())
            .unwrap();

        for (rust, native, start_in_rust) in [
            (&rust_mjb, &native_xml, false),
            (&rust_xml, &native_mjb, true),
        ] {
            let mut rust = rust.make_data().unwrap();
            let mut native = native.make_data().unwrap();
            let mask = StateMask::INTEGRATION;
            let inputs = State::Position
                | State::AppliedForce
                | State::AppliedBodyWrench
                | State::MocapPosition
                | State::MocapQuaternion
                | State::UserData;
            let initial = [
                &[0.16][..],                 // Position
                &[0.11],                     // Generalized force
                &[0.; 6],                    // World body wrench
                &[0.19, 0., 0., 0., 0., 0.], // Slider wrench
                &[0.; 6],                    // Mocap body wrench
                &[0.3, 1.3, 0.],             // Mocap position
                &[0.8, 0., 0., 0.6],         // Mocap orientation
                &[2., 8.],                   // User data
            ]
            .concat();
            if start_in_rust {
                rust.set_state(inputs, &initial).unwrap();
                for i in 0..13 {
                    rust.set_state(State::Control, &[0.25 + f64::from(i) * 0.02])
                        .unwrap();
                    rust.step().unwrap();
                }
                let checkpoint = rust.state(mask);
                native.set_state(mask, &checkpoint).unwrap();
                assert_eq!(native.state(mask), checkpoint);
            } else {
                native.set_state(inputs, &initial).unwrap();
                for i in 0..13 {
                    native
                        .set_state(State::Control, &[0.25 + f64::from(i) * 0.02])
                        .unwrap();
                    native.step();
                }
                let checkpoint = native.state(mask);
                rust.set_state(mask, &checkpoint).unwrap();
                assert_eq!(rust.state(mask), checkpoint);
            }

            let checkpoint = rust.state(mask);
            for bits in 0..=mask.bits() {
                let subset = StateMask::from_bits(bits).unwrap();
                let expected = native.state(subset);
                assert_eq!(rust.state_size(subset), expected.len(), "{subset:?}");
                assert_eq!(rust.state(subset), expected, "{subset:?}");
                assert_eq!(
                    rust.extract_state(&checkpoint, mask, subset).unwrap(),
                    expected,
                    "{subset:?}",
                );
            }
            for step in 0..30 {
                rust.step().unwrap();
                native.step();
                assert_eq!(rust.sensordata().len(), 1);
                assert_eq!(native.sensordata().len(), 1);
                assert!(
                    (rust.sensordata()[0] - native.sensordata()[0]).abs() < 1e-9,
                    "step {step}: delayed sensor output diverged",
                );
                for component in mask.components() {
                    for (a, b) in rust
                        .state(component)
                        .into_iter()
                        .zip(native.state(component))
                    {
                        assert!(
                            (a - b).abs() < 1e-9,
                            "step {step}, {component:?}: {a} vs {b}"
                        );
                    }
                }
            }
        }
    }
}


#[cfg(all(
    test,
    feature = "rust-engine",
    feature = "native-bindings",
    not(target_arch = "wasm32")
))]
#[test]
fn light_settings_and_placement_survive_fusion_and_hermetic_mjb() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
        <compiler fusestatic="true"/>
        <visual><headlight active="false"/></visual>
        <default>
            <light type="point"/>
            <default class="spot"><light directional="false"/></default>
        </default>
        <asset><texture name="environment" type="cube" builtin="flat" width="2"/></asset>
        <worldbody>
            <light name="sun" directional="true" dir="0 0 -1"/>
            <light name="image" type="image" texture="environment" intensity="2.5"/>
            <body name="moving" pos=".3 -.1 .4">
                <joint type="slide" axis="0 1 0"/><geom size=".1"/>
                <light name="fill" type="point" pos=".1 0 .2" castshadow="false"/>
            </body>
            <body name="bracket" pos=".7 -.5 1.1">
                <light name="key" class="spot" mode="targetbody" target="moving" pos=".12 .1 .2"
                    ambient=".1 .2 .3" diffuse=".2 .4 .6" specular=".3 .4 .5"
                    attenuation="1 .25 .125" cutoff="38" exponent="6" softness=".16"
                    intensity="2" range="6" bulbradius=".08"/>
                <light name="off" active="false"/>
            </body>
        </worldbody>
    </mujoco>"#;
    let assets = Assets::new();
    let library = crate::native::Library::open_installed().unwrap();
    let native = library
        .load_bundle("model.xml", xml.as_bytes(), &assets)
        .unwrap();
    let rust = Model::from_xml(xml, &assets).unwrap();
    let rust_import =
        Model::from_bytes("model.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
    let native_import = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
    let scene = native.scene();
    let lights = &scene.lights;
    use crate::LightKind;
    assert_eq!(
        lights
            .iter()
            .map(|light| (light.name.as_str(), light.kind))
            .collect::<Vec<_>>(),
        [
            ("sun", LightKind::Directional),
            ("image", LightKind::Image),
            ("key", LightKind::Spot),
            ("fill", LightKind::Point)
        ]
    );
    assert_eq!(lights[1].texture, Some(0));
    assert!(lights[2].cast_shadow);
    assert!(!lights[3].cast_shadow);
    assert_eq!(lights[2].attenuation, [1., 0.25, 0.125]);
    assert_eq!(lights[2].cutoff, 38.);
    for source in [
        rust.lights(),
        rust_import.lights(),
        &native_import.scene().lights,
    ] {
        assert_eq!(source, lights);
    }
    let mut native = native.make_data().unwrap();
    let mut native_import = native_import.make_data().unwrap();
    let mut rust = rust.make_data().unwrap();
    let mut rust_import = rust_import.make_data().unwrap();
    for qpos in [
        native.qpos_mut(),
        native_import.qpos_mut(),
        rust.qpos_mut(),
        rust_import.qpos_mut(),
    ] {
        qpos[0] = 0.45;
    }
    native.forward();
    native_import.forward();
    rust.forward().unwrap();
    rust_import.forward().unwrap();
    for (i, &(expected_pos, expected_dir)) in native.light_poses.iter().enumerate() {
        for (pos, dir) in [
            native_import.light_poses[i],
            rust.light_pose(i),
            rust_import.light_pose(i),
        ] {
            assert!((pos - expected_pos).norm() < 1e-12);
            assert!((dir - expected_dir).norm() < 1e-12);
        }
    }
}

#[cfg(all(
    test,
    feature = "rust-engine",
    feature = "native-bindings",
    not(target_arch = "wasm32")
))]
#[test]
fn geom_shadow_flags_match_native_through_hermetic_mjb() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
        <default><default class="no_shadow"><geom castshadow="false"/></default></default>
        <worldbody>
            <geom name="default" size=".1"/>
            <geom name="explicit" size=".1" castshadow="false"/>
            <body childclass="no_shadow">
                <geom name="inherited" size=".1"/>
                <geom name="override" size=".1" castshadow="true"/>
            </body>
        </worldbody>
    </mujoco>"#;
    let assets = Assets::new();
    let library = crate::native::Library::open_installed().unwrap();
    let native = library
        .load_bundle("model.xml", xml.as_bytes(), &assets)
        .unwrap();
    let rust = Model::from_xml(xml, &assets).unwrap();
    let native_import = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
    let rust_import =
        Model::from_bytes("model.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
    for geoms in [
        rust.geoms(),
        rust_import.geoms(),
        &native.scene().geoms,
        &native_import.scene().geoms,
    ] {
        let shadow_flags: Vec<_> = geoms
            .iter()
            .map(|geom| (geom.name.as_str(), geom.cast_shadow))
            .collect();
        assert_eq!(
            shadow_flags,
            [
                ("default", true),
                ("explicit", false),
                ("inherited", false),
                ("override", true)
            ]
        );
    }
}

#[cfg(all(test, not(feature = "rust-engine")))]
mod tests {
    use super::*;

    #[test]
    fn native_hermetic_mjb_is_reloadable_from_bytes() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(
            r#"<mujoco model="binary round trip">
                <asset><texture name="checker" type="2d" builtin="checker" width="8" height="8"/></asset>
                <worldbody><body pos="0 0 1"><freejoint name="floating"/><geom size=".1"/></body></worldbody>
            </mujoco>"#,
            &Assets::new(),
        ).unwrap();
        let bytes = model.to_hermetic_mjb().unwrap();
        let loaded = Model::from_bytes("roundtrip.mjb", &bytes, &Assets::new()).unwrap();
        assert_eq!(loaded.name(), model.name());
        assert_eq!(loaded.joint_qpos(0), Some(0..7));
        assert_eq!(
            loaded.make_data().unwrap().qpos(),
            model.make_data().unwrap().qpos()
        );
    }
}

#[cfg(test)]
mod bundle_tests {
    use super::*;

    #[test]
    fn explicit_entry_bytes_take_precedence_in_model_bundles() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        let library = std::env::var_os("MUJOCO_CORE_LIBRARY")
            .map(|_| crate::native::Library::open_installed().unwrap());
        let mesh =
            b"v 0 0 0\nv .21 0 0\nv 0 .17 0\nv 0 0 .13\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n";
        let urdf = br#"<robot name="entry arm">
            <mujoco><compiler strippath="false"/></mujoco>
            <link name="world"/>
            <link name="arm"><collision>
                <geometry><mesh filename="meshes/arm.obj"/></geometry>
            </collision></link>
            <joint name="hinge" type="continuous"><parent link="world"/><child link="arm"/>
                <axis xyz="0 1 0"/>
            </joint>
        </robot>"#;
        let mjcf = br#"<mujoco model="entry scene">
            <include file="parts/assets.xml"/>
            <worldbody><body><joint name="hinge" axis="0 1 0"/><geom mesh="arm"/></body></worldbody>
        </mujoco>"#;
        let included =
            br#"<included><asset><mesh name="arm" file="meshes/arm.obj"/></asset></included>"#;
        for (entry, source, name) in [
            ("robot/arm.urdf", urdf.as_slice(), "entry arm"),
            ("robot/scene.xml", mjcf.as_slice(), "entry scene"),
        ] {
            for supplied_entry in [
                entry.to_owned(),
                format!("./robot/parts/../{}", entry.rsplit_once('/').unwrap().1),
            ] {
                let assets = Assets::from([
                    (supplied_entry, b"<mujoco model=\"stale\"/>".to_vec()),
                    ("robot/parts/assets.xml".into(), included.to_vec()),
                    ("robot/meshes/arm.obj".into(), mesh.to_vec()),
                ]);
                let model = Model::from_bytes(entry, source, &assets).unwrap();
                assert_eq!(model.name(), name);
                assert_eq!(model.joint_id("hinge"), Some(0));
                assert_eq!(model.meshes()[0].faces.len(), 4);
                let bytes = model.to_hermetic_mjb().unwrap();
                let restored = Model::from_bytes("model.mjb", &bytes, &Assets::new()).unwrap();
                assert_eq!(restored.meshes()[0].faces, model.meshes()[0].faces);
                let mut data = model.make_data().unwrap();
                let mut replay = restored.make_data().unwrap();
                for _ in 0..6 {
                    data.step().unwrap();
                    replay.step().unwrap();
                }
                assert!(data.qpos()[0].abs() > 1e-6);
                assert!((replay.qpos()[0] - data.qpos()[0]).abs() < 1e-12);

                #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
                if let Some(library) = &library {
                    let reference = library.load_bundle(entry, source, &assets).unwrap();
                    let from_rust = library.load_mjb(&bytes).unwrap();
                    let from_native = Model::from_bytes(
                        "model.mjb",
                        &reference.to_hermetic_mjb().unwrap(),
                        &Assets::new(),
                    )
                    .unwrap();
                    let mut expected = reference.make_data().unwrap();
                    let mut exported = from_rust.make_data().unwrap();
                    let mut imported = from_native.make_data().unwrap();
                    for _ in 0..6 {
                        expected.step();
                        exported.step();
                        imported.step().unwrap();
                    }
                    for actual in [data.qpos(), exported.qpos(), imported.qpos()] {
                        assert!((actual[0] - expected.qpos()[0]).abs() < 1e-12);
                    }
                }
            }
        }
    }
}

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
mod flex_tests {
    use super::*;

    const FLEX_MODEL: &str = r#"<mujoco model="flex parity">
        <compiler angle="radian"/>
        <option timestep=".002" gravity=".1 -.3 -.6" integrator="INTEGRATOR"/>
        <worldbody>
            <body name="arm" pos=".3 -.07 .5" euler=".21 -.16 .32">
                <joint name="hinge" axis="0 0 1" damping=".04"/>
                <geom type="ellipsoid" size=".08 .1 .13" mass="1.2"/>
                <body name="slider" pos=".18 .17 -.02" euler=".16 .13 -.22">
                    <joint name="slide" type="slide" axis="-.1 .1 1"/>
                    <geom type="box" size=".065 .09 .07" mass=".8"/>
                </body>
            </body>
            <body name="floating" pos=".9 .22 .38" euler="-.21 .18 .3">
                <freejoint name="free"/>
                <geom type="ellipsoid" size=".075 .08 .1" mass="1.1"/>
            </body>
        </worldbody>
        <deformable>
            DEFORMABLE_FLEX
            <flex name="rigid" dim="1" body="arm" vertex=".07 .18 .11  .04 .24 .07"
                element="0 1" radius=".016">
                <contact contype="0" conaffinity="0"/>
            </flex>
        </deformable>
    </mujoco>"#;

    const LINE_FLEX: &str = r#"<flex name="cord" dim="1" body="world arm slider floating floating"
        vertex="-.1 .12 .24  .04 -.11 .08  .21 -.03 .04  -.1 .015 -.04  .05 .23 .06"
        element="0 1 1 2 2 3 3 4" radius=".014" rgba=".72 .13 .4 1" group="2">
        <contact contype="0" conaffinity="0"/>
        <edge stiffness="19" damping=".47"/>
    </flex>"#;

    const SHEET_FLEX: &str = r#"<flex name="cord" dim="2" body="world arm slider floating"
        vertex="-.1 .12 .24  .04 -.11 .08  .21 -.03 .04  -.1 .015 -.04"
        element="0 1 2  1 2 3" radius=".015">
        <contact contype="0" conaffinity="0"/>
        <edge damping=".32"/>
    </flex>"#;

    const VOLUME_FLEX: &str = r#"<flex name="cord" dim="3" body="world arm slider floating floating"
        vertex="-.1 .12 .24  .04 -.11 .08  .21 -.03 .04  -.1 .015 -.04  .05 .23 .06"
        element="0 1 2 3  1 2 3 4" radius="0">
        <contact contype="0" conaffinity="0"/>
        <edge damping=".22"/>
    </flex>"#;

    fn compare(actual: &[f64], expected: &[f64], tolerance: f64) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tolerance,
                "index {index}: {a:.12} vs {b:.12}"
            );
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn rust_flex_source_and_hermetic_mjb_match_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        for (flex, equality) in [
            (LINE_FLEX, ""),
            (
                SHEET_FLEX,
                r#"<equality><flex flex="cord" solimp=".8 .94 .06 .45 2"/></equality>"#,
            ),
            (
                VOLUME_FLEX,
                r#"<equality><flex flex="cord" solimp=".8 .94 .06 .45 2"/></equality>"#,
            ),
        ] {
            let xml = FLEX_MODEL
                .replace("INTEGRATOR", "Euler")
                .replace("DEFORMABLE_FLEX", flex)
                .replace(
                    "<worldbody>",
                    r#"<asset><material name="blue" rgba=".1 .2 .9 1"/></asset><worldbody>"#,
                )
                .replace(r#"name="rigid""#, r#"name="rigid" material="blue""#)
                .replace(
                    "</deformable>",
                    r#"<flex name="centered" dim="1" body="world arm" element="0 1">
                    <contact contype="0" conaffinity="0"/><edge damping=".4"/>
                </flex></deformable>"#,
                )
                .replace("</mujoco>", &format!("{equality}</mujoco>"));
            let upstream = library
                .load_bundle("reference.xml", xml.as_bytes(), &assets)
                .unwrap();
            let model = Model::from_xml(&xml, &assets).unwrap();
            let bytes = model.to_hermetic_mjb().unwrap();
            let exported = library.load_mjb(&bytes).unwrap();
            let reloaded = Model::from_bytes("exported.mjb", &bytes, &assets).unwrap();
            let expected = upstream.scene().flexes;
            assert_eq!(expected[1].material, Some(0));
            assert_eq!(expected[1].rgba, [0.1, 0.2, 0.9, 1.]);
            for actual in [model.flexes(), reloaded.flexes(), &exported.scene().flexes] {
                assert_eq!(actual.len(), expected.len());
                for (actual, expected) in actual.iter().zip(&expected) {
                    assert_eq!(actual.name, expected.name);
                    assert_eq!(actual.vertices, expected.vertices);
                    assert_eq!(actual.edges, expected.edges);
                    assert_eq!(actual.triangles, expected.triangles);
                    assert_eq!(actual.material, expected.material);
                    assert_eq!(actual.rgba, expected.rgba);
                }
            }
            let mut native = upstream.make_data().unwrap();
            let mut exported = exported.make_data().unwrap();
            let mut rust = model.make_data().unwrap();
            let mut reloaded = reloaded.make_data().unwrap();
            let mut qpos = rust.qpos().to_vec();
            qpos[0] += 0.13;
            qpos[1] -= 0.03;
            qpos[3] += 0.07;
            let qvel = [0.18, -0.22, 0.31, -0.19, 0.08, 0.2, -0.14, 0.3];
            for target in [
                rust.qpos_mut(),
                reloaded.qpos_mut(),
                native.qpos_mut(),
                exported.qpos_mut(),
            ] {
                target.copy_from_slice(&qpos);
            }
            for target in [
                rust.qvel_mut(),
                reloaded.qvel_mut(),
                native.qvel_mut(),
                exported.qvel_mut(),
            ] {
                target.copy_from_slice(&qvel);
            }
            for _ in 0..20 {
                native.forward();
                exported.forward();
                rust.forward().unwrap();
                reloaded.forward().unwrap();
                for actual in [rust.qacc(), reloaded.qacc(), exported.qacc()] {
                    compare(actual, native.qacc(), 1e-8);
                }
                for actual in [
                    rust.flex_positions(),
                    reloaded.flex_positions(),
                    &exported.flex_positions,
                ] {
                    assert_eq!(actual.len(), native.flex_positions.len());
                    for (actual, expected) in actual.iter().zip(&native.flex_positions) {
                        compare(actual.as_slice(), expected.as_slice(), 1e-10);
                    }
                }
                native.step();
                exported.step();
                rust.step().unwrap();
                reloaded.step().unwrap();
                for actual in [rust.qpos(), reloaded.qpos(), exported.qpos()] {
                    compare(actual, native.qpos(), 1e-10);
                }
                for actual in [rust.qvel(), reloaded.qvel(), exported.qvel()] {
                    compare(actual, native.qvel(), 1e-9);
                }
            }
        }
    }

    #[test]
    fn compiled_flex_equalities_match_native_when_toggled() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let line = LINE_FLEX.replace("stiffness=\"19\" ", "");
        for (flex, triangles) in [(line.as_str(), 0), (SHEET_FLEX, 2), (VOLUME_FLEX, 6)] {
            for integrator in ["Euler", "RK4", "implicitfast"] {
                let xml = FLEX_MODEL
                .replace("INTEGRATOR", integrator)
                .replace("DEFORMABLE_FLEX", flex)
                .replace(
                    "</mujoco>",
                    r#"<equality>
                        <flex name="length" flex="cord" solref=".034 .95" solimp=".8 .94 .06 .45 2"/>
                    </equality></mujoco>"#,
                );
                let native = library
                    .load_bundle("constrained.xml", xml.as_bytes(), &assets)
                    .unwrap();
                let bytes = native.to_hermetic_mjb().unwrap();
                let model = Model::from_bytes("constrained.mjb", &bytes, &assets).unwrap();
                assert_eq!(model.equality_id("length"), Some(0));
                let scene = native.scene();
                let flex = &model.flexes()[0];
                assert_eq!(flex.triangles.len(), triangles);
                assert_eq!(flex.triangles, scene.flexes[0].triangles);
                assert_eq!(flex.edges, scene.flexes[0].edges);
                assert_eq!(flex.dimension, scene.flexes[0].dimension);

                let mut reference = native.make_data().unwrap();
                let mut data = model.make_data().unwrap();
                let mut initial = data.qpos().to_vec();
                initial[0] += 0.13;
                initial[1] -= 0.03;
                initial[3] += 0.07;
                data.qpos_mut().copy_from_slice(&initial);
                reference.qpos_mut().copy_from_slice(&initial);
                let velocity = [0.18, -0.22, 0.31, -0.19, 0.08, 0.2, -0.14, 0.3];
                data.qvel_mut().copy_from_slice(&velocity);
                reference.qvel_mut().copy_from_slice(&velocity);
                for active in [1., 0., 1.] {
                    data.set_state(State::EqualityActive, &[active]).unwrap();
                    reference
                        .set_state(State::EqualityActive, &[active])
                        .unwrap();
                    for _ in 0..15 {
                        data.forward().unwrap();
                        reference.forward();
                        compare(data.qacc(), reference.qacc(), 1e-8);
                        data.step().unwrap();
                        reference.step();
                        compare(data.qvel(), reference.qvel(), 1e-9);
                        compare(data.qpos(), reference.qpos(), 1e-10);
                        assert_eq!(data.flex_positions().len(), reference.flex_positions.len());
                        for (&actual, &expected) in
                            data.flex_positions().iter().zip(&reference.flex_positions)
                        {
                            compare(actual.as_slice(), expected.as_slice(), 1e-10);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn compiled_line_flex_matches_native_kinematics_and_dynamics() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        for integrator in ["Euler", "RK4", "implicitfast"] {
            let xml = FLEX_MODEL
                .replace("INTEGRATOR", integrator)
                .replace("DEFORMABLE_FLEX", LINE_FLEX);
            let assets = Assets::new();
            let native_model = library
                .load_bundle("line.xml", xml.as_bytes(), &assets)
                .unwrap();
            let bytes = native_model.to_hermetic_mjb().unwrap();
            let model = Model::from_bytes("line.mjb", &bytes, &assets).unwrap();
            let roundtrip = model.to_hermetic_mjb().unwrap();
            let reloaded = Model::from_bytes("embedded.mjb", &roundtrip, &assets).unwrap();
            for model in [model, reloaded] {
                let [cord, rigid] = model.flexes() else {
                    panic!("Expected a deformable cord and a rigid line");
                };
                assert_eq!(cord.name, "cord");
                assert_eq!(cord.dimension, 1);
                assert_eq!(cord.vertices, 0..5);
                assert_eq!(cord.edges, [[0, 1], [1, 2], [2, 3], [3, 4]]);
                assert_eq!(cord.radius, 0.014);
                assert_eq!(cord.group, 2);
                assert_eq!(rigid.vertices, 5..7);
                assert_eq!(rigid.edges, [[0, 1]]);

                let mut reference = native_model.make_data().unwrap();
                let mut data = model.make_data().unwrap();
                let mut initial = data.qpos().to_vec();
                initial[0] = 0.26;
                initial[1] = -0.07;
                initial[2] += 0.05;
                initial[4] -= 0.09;
                for target in [data.qpos_mut(), reference.qpos_mut()] {
                    target.copy_from_slice(&initial);
                }
                let velocity = [0.25, -0.34, 0.08, 0.26, -0.18, 0.12, -0.22, 0.37];
                for target in [data.qvel_mut(), reference.qvel_mut()] {
                    target.copy_from_slice(&velocity);
                }
                data.kinematics();
                reference.kinematics();
                for (&actual, &expected) in
                    data.flex_positions().iter().zip(&reference.flex_positions)
                {
                    compare(actual.as_slice(), expected.as_slice(), 1e-10);
                }
                for _ in 0..30 {
                    data.forward().unwrap();
                    reference.forward();
                    compare(data.qacc(), reference.qacc(), 1e-8);
                    data.step().unwrap();
                    reference.step();
                    compare(data.qpos(), reference.qpos(), 1e-10);
                    compare(data.qvel(), reference.qvel(), 1e-9);
                    assert_eq!(data.flex_positions().len(), reference.flex_positions.len());
                    for (&actual, &expected) in
                        data.flex_positions().iter().zip(&reference.flex_positions)
                    {
                        compare(actual.as_slice(), expected.as_slice(), 1e-10);
                    }
                }
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn flex_plane_contacts_match_native_after_mjb_roundtrip() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let template = r#"<mujoco>
            <compiler angle="radian"/>
            <option integrator="INTEGRATOR" cone="CONE" timestep=".003" tolerance="1e-14"
                    gravity=".12 -.4 -3">
                <flag diagexact="EXACT"/>
            </option>
            <default><geom contype="0" conaffinity="0" size=".04" mass=".5"/></default>
            <worldbody>
                <geom type="plane" contype="2" conaffinity="1" size="0 0 .1"
                    pos=".015 .011 .002" euler=".03 -.04 .18" condim="1"
                    margin=".001" gap=".002" friction=".32 .013 .002"
                    surfacevel=".18 -.07 .03 .08 -.12 .42"/>
                <body name="a" pos="-.03 .05 .018">
                    <joint type="slide" axis="1 0 0" armature=".1" damping="4"/>
                    <joint type="slide" axis="0 1 0" armature=".2" damping="5"/>
                    <joint type="slide" axis="0 0 1" armature=".3" damping="6"/><geom/>
                </body>
                <body name="b" pos=".13 -.03 .019">
                    <freejoint/><geom/>
                </body>
            </worldbody>
            <deformable>
                <flex name="sheet" dim="DIM" body="BODIES" vertex="VERTICES"
                    element="ELEMENTS" radius=".025">
                    ELASTICITY
                    <contact SELFCOLLIDE contype="1" conaffinity="2" condim="CONTACT_DIM" margin=".002" gap=".003"
                        friction=".64 .019 .003" solmix=".65" solref=".015 .9"
                        solimp=".85 .94 .007 .4 2.5"/>
                </flex>
            </deformable>
        </mujoco>"#;
        for (dimension, bodies, vertices, elements, elasticity) in [
            ("1", "a b", "0 0 0  0 0 0", "0 1", ""),
            ("2", "a b world", "0 0 0  0 0 0  .07 .21 .18", "0 1 2", ""),
            (
                "2",
                "a b world world",
                "0 0 0  0 0 0  .07 .21 .18  -.12 .1 .15",
                "0 1 2  0 2 3",
                r#"<elasticity young="380" poisson=".28" thickness=".05" damping=".003" elastic2d="stretch"/>"#,
            ),
            (
                "3",
                "a b world world",
                "0 0 0  0 0 0  .07 .21 .18  -.12 .1 .15",
                "0 1 2 3",
                "",
            ),
        ] {
            for (integrator, cone, exact, condim) in [
                ("Euler", "pyramidal", "disable", "1"),
                ("Euler", "pyramidal", "enable", "6"),
                ("discrete", "elliptic", "enable", "4"),
            ] {
                let xml = template
                    .replace("CONTACT_DIM", condim)
                    .replace("DIM", dimension)
                    .replace("BODIES", bodies)
                    .replace("VERTICES", vertices)
                    .replace("ELEMENTS", elements)
                    .replace("INTEGRATOR", integrator)
                    .replace("CONE", cone)
                    .replace("EXACT", exact)
                    .replace("ELASTICITY", elasticity)
                    .replace(
                        "SELFCOLLIDE",
                        if elasticity.is_empty() {
                            ""
                        } else {
                            r#"selfcollide="none""#
                        },
                    );
                let native = library
                    .load_bundle("contact.xml", xml.as_bytes(), &assets)
                    .unwrap();
                let rust = Model::from_xml(&xml, &assets).unwrap();
                let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
                let imported =
                    Model::from_bytes("contact.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                        .unwrap();
                let mut native = [native.make_data().unwrap(), exported.make_data().unwrap()];
                let mut rust = [rust.make_data().unwrap(), imported.make_data().unwrap()];
                let velocity = [0.17, -0.19, -0.07, 0.14, 0.25, -0.11, 0.41, -0.32, 0.22];
                for data in &mut native {
                    data.qvel_mut().copy_from_slice(&velocity);
                }
                for data in &mut rust {
                    data.qvel_mut().copy_from_slice(&velocity);
                }
                let compare = |actual: &[f64], expected: &[f64], stage| {
                    assert_eq!(actual.len(), expected.len());
                    assert!(
                        actual
                            .iter()
                            .zip(expected)
                            .all(|(a, b)| (a - b).abs() < 2e-7),
                        "{stage}, {dimension}, {integrator}, {cone}, condim {condim}: {actual:?} vs {expected:?}"
                    );
                };
                for step in 0..12 {
                    native.iter_mut().for_each(|data| data.step());
                    compare(native[1].qacc(), native[0].qacc(), "exported acceleration");
                    if step == 0 {
                        assert!(native[0].qacc()[2] > 5.);
                    }
                    for data in &mut rust {
                        data.step().unwrap();
                        compare(data.qacc(), native[0].qacc(), "acceleration");
                        compare(data.qvel(), native[0].qvel(), "velocity");
                        compare(data.qpos(), native[0].qpos(), "position");
                    }
                }
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn rigid_flex_plane_contact_reduction_matches_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let mut vertices = Vec::new();
        let mut edges = Vec::new();
        for i in 0..64 {
            let angle = f64::from(i) * 2.399963229728653;
            let radius = 0.005 * f64::from(i + 3).sqrt();
            vertices.push(format!(
                "{} {} {}",
                radius * angle.cos(),
                radius * angle.sin(),
                0.0001 * f64::from(i),
            ));
            if i > 0 {
                edges.push(format!("{} {i}", i - 1));
            }
        }
        let xml = format!(
            r#"<mujoco>
            <option gravity="0 0 -3" tolerance="1e-14"/>
            <worldbody>
                <geom type="plane" size="0 0 .1" condim="1"/>
                <body name="rigid" pos="0 0 .007">
                    <freejoint/><geom size=".08" mass=".8" contype="0" conaffinity="0"/>
                </body>
            </worldbody>
            <deformable>
                <flex dim="1" name="edges" body="rigid" vertex="{}" element="{}" radius=".025">
                    <contact condim="1"/>
                </flex>
            </deformable>
        </mujoco>"#,
            vertices.join(" "),
            edges.join(" ")
        );
        let assets = Assets::new();
        let library = crate::native::Library::open_installed().unwrap();
        let native = library
            .load_bundle("rigid.xml", xml.as_bytes(), &assets)
            .unwrap();
        let model = Model::from_xml(&xml, &assets).unwrap();
        let exported = library.load_mjb(&model.to_hermetic_mjb().unwrap()).unwrap();
        let mut native = [native.make_data().unwrap(), exported.make_data().unwrap()];
        let mut rust = model.make_data().unwrap();
        let velocity = [0., 0., -0.1, 0.13, 0.17, 0.];
        for data in &mut native {
            data.qvel_mut().copy_from_slice(&velocity);
        }
        rust.qvel_mut().copy_from_slice(&velocity);
        for _ in 0..6 {
            native.iter_mut().for_each(|data| data.step());
            rust.step().unwrap();
            compare(native[1].qacc(), native[0].qacc(), 1e-7);
            compare(rust.qacc(), native[0].qacc(), 1e-7);
            compare(rust.qvel(), native[0].qvel(), 1e-9);
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn flex_element_contacts_match_native_after_mjb_roundtrip() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let template = r#"<mujoco>
            MESH_ASSET
            <option integrator="INTEGRATOR" cone="CONE" timestep=".002" tolerance="1e-14"
                gravity=".1 -.4 -.5"><flag diagexact="EXACT" nativeccd="COLLISION_MODE"/></option>
            <default><geom contype="0" conaffinity="0" size=".04" mass=".8"/></default>
            <worldbody>
                <body name="sphere" pos=".046 .024 ZPOS">
                    <freejoint/>
                    <geom contype="2" conaffinity="1" GEOMETRY adhesion=".7"
                        friction=".54 .016 .004" surfacevel=".07 -.12 .03 .41 -.12 .32"/>
                </body>
                <body name="a" pos="-.12 0 0">
                    <joint type="slide" axis="1 0 0" armature=".1" damping=".9"/>
                    <joint type="slide" axis="0 1 0" armature=".2" damping=".5"/>
                    <joint type="slide" axis="0 0 1" armature=".3" damping=".6"/><geom/>
                </body>
                <body name="b" pos=".13 0 0">
                    <joint type="slide" axis="1 0 0" armature=".4"/>
                    <joint type="slide" axis="0 1 0" armature=".3"/>
                    <joint type="slide" axis="0 0 1" armature=".2"/><geom/>
                </body>
            </worldbody>
            <deformable>
                <flex name="element" dim="DIM" body="BODIES" vertex="VERTICES"
                    element="ELEMENTS" radius=".014">
                    <contact contype="1" conaffinity="2" condim="4" margin=".001" gap=".004"
                        solmix=".65" solref=".021 1.1" friction=".64 .027 .003"/>
                </flex>
            </deformable>
        </mujoco>"#;
        for (dimension, bodies, vertices, elements, height, geometry, accuracy) in [
            (
                "1",
                "a b",
                "0 0 0  0 0 0",
                "0 1",
                ".023",
                r#"size=".051""#,
                Some(1e-6),
            ),
            (
                "1",
                "a b",
                "0 0 0  0 0 0",
                "0 1",
                ".023",
                r#"type="capsule" size=".042 .052" quat=".942 .21 .22 .09""#,
                Some(1e-6),
            ),
            (
                "2",
                "a b world",
                "0 0 0  0 0 0  .01 .14 0",
                "0 1 2",
                ".023",
                r#"size=".051""#,
                Some(1e-6),
            ),
            (
                "2",
                "a b world",
                "0 0 0  0 0 0  .01 .14 0",
                "0 1 2",
                ".023",
                r#"type="capsule" size=".042 .052" quat=".942 .21 .22 .09""#,
                Some(1e-6),
            ),
            (
                "2",
                "a b world",
                "0 0 0  0 0 0  .01 .14 0",
                "0 1 2",
                ".029",
                r#"type="box" size=".043 .051 .034" quat=".992 .041 .077 .089""#,
                Some(1e-6),
            ),
            (
                "3",
                "a b world world",
                "0 0 0  0 0 0  .01 .14 0  .02 .04 -.14",
                "0 1 2 3",
                ".023",
                r#"size=".051""#,
                Some(1e-6),
            ),
            (
                "3",
                "a b world world",
                "0 0 0  0 0 0  .01 .14 0  .02 .04 -.14",
                "0 1 2 3",
                "-.036",
                r#"size=".051""#,
                Some(1e-6),
            ),
            (
                "3",
                "a b world world",
                "0 0 0  0 0 0  .01 .14 0  .02 .04 -.14",
                "0 1 2 3",
                ".045",
                r#"type="capsule" size=".042 .052" quat=".7071 0 .7071 0""#,
                Some(1e-6),
            ),
            (
                "3",
                "a b world world",
                "0 0 0  0 0 0  .01 .14 0  .02 .04 -.14",
                "0 1 2 3",
                "-.024",
                r#"type="capsule" size=".041 .063" quat=".942 .21 .22 .09""#,
                Some(1e-6),
            ),
            (
                "3",
                "a b world world",
                "0 0 0  0 0 0  .01 .14 0  .02 .04 -.14",
                "0 1 2 3",
                "-.08",
                r#"type="capsule" size=".03 .07" quat=".7071 0 .7071 0""#,
                Some(1e-6),
            ),
            (
                "3",
                "a b world world",
                "0 0 0  0 0 0  .01 .14 0  .02 .04 -1e-8",
                "0 1 2 3",
                ".075",
                r#"type="capsule" size=".042 .052" quat=".942 .21 .22 .09""#,
                // The two convex fallback implementations have different convergence tolerances.
                Some(2e-5),
            ),
            (
                "1",
                "a b",
                "0 0 0  0 0 0",
                "0 1",
                ".06",
                r#"type="cylinder" size=".04 .055" quat=".932 .062 .35 .063""#,
                None,
            ),
            (
                "1",
                "a b",
                "0 0 0  0 0 0",
                "0 1",
                ".049",
                r#"type="ellipsoid" size=".046 .037 .052" quat=".956 .19 .15 .16""#,
                None,
            ),
            (
                "1",
                "a b",
                "0 0 0  0 0 0",
                "0 1",
                ".025",
                r#"type="mesh" mesh="hull" quat=".972 .12 .09 .18""#,
                None,
            ),
            (
                "2",
                "a b world",
                "0 0 0  0 0 0  .01 .14 0",
                "0 1 2",
                ".06",
                r#"type="cylinder" size=".04 .055" quat=".932 .062 .35 .063""#,
                None,
            ),
            (
                "2",
                "a b world",
                "0 0 0  0 0 0  .01 .14 0",
                "0 1 2",
                ".049",
                r#"type="ellipsoid" size=".046 .037 .052" quat=".956 .19 .15 .16""#,
                None,
            ),
            (
                "2",
                "a b world",
                "0 0 0  0 0 0  .01 .14 0",
                "0 1 2",
                ".025",
                r#"type="mesh" mesh="hull" quat=".972 .12 .09 .18""#,
                None,
            ),
            (
                "3",
                "a b world world",
                "0 0 0  0 0 0  .01 .14 0  .02 .04 -.14",
                "0 1 2 3",
                ".06",
                r#"type="cylinder" size=".04 .055" quat=".932 .062 .35 .063""#,
                None,
            ),
            (
                "3",
                "a b world world",
                "0 0 0  0 0 0  .01 .14 0  .02 .04 -.14",
                "0 1 2 3",
                ".049",
                r#"type="ellipsoid" size=".046 .037 .052" quat=".956 .19 .15 .16""#,
                None,
            ),
            (
                "3",
                "a b world world",
                "0 0 0  0 0 0  .01 .14 0  .02 .04 -.14",
                "0 1 2 3",
                ".025",
                r#"type="mesh" mesh="hull" quat=".972 .12 .09 .18""#,
                None,
            ),
            (
                "3",
                "a b world world",
                "0 0 0  0 0 0  .01 .14 0  .02 .04 -.14",
                "0 1 2 3",
                ".043",
                r#"type="box" size=".043 .051 .034" quat=".992 .041 .077 .089""#,
                None,
            ),
        ] {
            for (integrator, cone, exact, nativeccd) in [
                ("Euler", "pyramidal", "disable", "enable"),
                ("discrete", "elliptic", "enable", "enable"),
                ("Euler", "pyramidal", "disable", "disable"),
                ("discrete", "elliptic", "enable", "disable"),
            ] {
                let mesh_asset = if geometry.contains("mesh=") {
                    r#"<asset><mesh name="hull" vertex="-.06 -.04 .03  .05 -.032 .04  .01 .061 .025  -.014 .003 -.059"/></asset>"#
                } else {
                    ""
                };
                let xml = template
                    .replace("MESH_ASSET", mesh_asset)
                    .replace("DIM", dimension)
                    .replace("BODIES", bodies)
                    .replace("VERTICES", vertices)
                    .replace("ELEMENTS", elements)
                    .replace("ZPOS", height)
                    .replace("GEOMETRY", geometry)
                    .replace("INTEGRATOR", integrator)
                    .replace("CONE", cone)
                    .replace("EXACT", exact)
                    .replace("COLLISION_MODE", nativeccd);
                let native = library
                    .load_bundle("sphere.xml", xml.as_bytes(), &assets)
                    .unwrap();
                let model = Model::from_xml(&xml, &assets).unwrap();
                let imported =
                    Model::from_bytes("sphere.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                        .unwrap();
                let exported = library.load_mjb(&model.to_hermetic_mjb().unwrap()).unwrap();
                let mut native = [native.make_data().unwrap(), exported.make_data().unwrap()];
                let mut rust = [model.make_data().unwrap(), imported.make_data().unwrap()];
                let velocity = [
                    0.17, -0.19, -0.07, 0.14, 0.25, -0.11, 0.41, -0.32, 0.22, -0.11, 0.15, 0.029,
                ];
                for data in &mut native {
                    data.qvel_mut().copy_from_slice(&velocity);
                }
                for data in &mut rust {
                    data.qvel_mut().copy_from_slice(&velocity);
                }
                let compare = |actual: &[f64], expected: &[f64], stage: &str, tolerance: f64| {
                    assert_eq!(actual.len(), expected.len());
                    let difference = actual
                        .iter()
                        .zip(expected)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0., f64::max);
                    assert!(
                        difference < tolerance,
                        "{stage}, {geometry} dim={dimension} height={height} {integrator} {cone} nativeccd={nativeccd}: {difference} exceeds {tolerance}"
                    );
                };
                for step in 0..10 {
                    native.iter_mut().for_each(|data| data.step());
                    compare(
                        native[1].qacc(),
                        native[0].qacc(),
                        "exported acceleration",
                        1e-6,
                    );
                    if step == 0 {
                        assert!(
                            native[0].qacc()[..3].iter().any(|value| value.abs() > 5.),
                            "{geometry} dim={dimension} height={height}"
                        );
                    }
                    for data in &mut rust {
                        data.step().unwrap();
                        let (acceleration, velocity, position) = if let Some(absolute) = accuracy {
                            (absolute, 1e-6, 1e-6)
                        } else {
                            // Convex collision witness differences are amplified by small
                            // inertias. Bound the acceleration relative to the native peak
                            // while checking position and velocity with absolute limits.
                            let peak = native[0]
                                .qacc()
                                .iter()
                                .map(|value| value.abs())
                                .fold(1., f64::max);
                            (0.03 * peak, 0.01, 1e-4)
                        };
                        compare(data.qacc(), native[0].qacc(), "acceleration", acceleration);
                        compare(data.qvel(), native[0].qvel(), "velocity", velocity);
                        compare(data.qpos(), native[0].qpos(), "position", position);
                    }
                }
            }
        }
    }

    #[cfg(all(feature = "native-bindings", feature = "rust-engine"))]
    #[test]
    fn replicated_sphere_tangencies_match_upstream() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco><option timestep=".001"/><worldbody>
            <replicate count="3" offset=".2 0 0">
                <replicate count="3" offset="0 .2 0">
                    <replicate count="5" offset="0 0 .2">
                        <body pos="-.2 -.2 1.8"><freejoint/>
                            <geom type="sphere" size=".1" mass=".03"/>
                        </body>
                    </replicate>
                </replicate>
            </replicate>
        </worldbody></mujoco>"#;
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let native_model = library
            .load_bundle("replicated-spheres.xml", xml.as_bytes(), &assets)
            .unwrap();
        let mut native = native_model.make_data().unwrap();
        let rust_model = Model::from_xml(xml, &assets).unwrap();
        let mut rust = rust_model.make_data().unwrap();
        native.forward();
        rust.forward().unwrap();
        let native_contacts = native.contact_geometry_trace();
        let rust_contacts = rust.contact_geometry_trace();
        assert_eq!(
            rust_contacts.len(),
            native_contacts.len(),
            "native contacts={} Rust contacts={}",
            native_contacts.len() / 9,
            rust_contacts.len() / 9
        );
        assert_eq!(rust_contacts, native_contacts);
    }

    #[cfg(all(feature = "native-bindings", feature = "rust-engine"))]
    #[test]
    fn ipc_rigid_and_flex_contacts_keep_upstream_pair_order() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option timestep=".002" gravity="0 0 -9.81" integrator="discrete">
                <flag ipc="enable"/>
            </option>
            <worldbody>
                <body pos="-.1 0 .11"><freejoint/><geom type="sphere" size=".04" mass=".1"/></body>
                <body pos=".025 0 .11"><freejoint/><geom type="sphere" size=".04" mass=".1"/></body>
                <geom type="cylinder" size=".25 .04" pos="0 0 .04"/>
                <flexcomp name="sheet" type="grid" count="4 4 1" spacing=".1 .1 .1"
                    pos="-.15 -.15 .13" dim="2" mass=".04" radius=".01">
                    <contact condim="3" selfcollide="none"/>
                    <elasticity young="100000" poisson=".3" thickness=".01"
                        elastic2d="both" damping=".01"/>
                </flexcomp>
            </worldbody>
        </mujoco>"#;
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let native = library
            .load_bundle("ipc-contact-order.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        native.forward();
        rust.forward().unwrap();
        let expected = native.contact_geometry_trace();
        let actual = rust.contact_geometry_trace();
        assert_eq!(
            actual.len(),
            expected.len(),
            "native and Rust contact counts"
        );
        let native_pairs = expected
            .chunks_exact(9)
            .map(|contact| [contact[0] as i32, contact[1] as i32])
            .collect::<Vec<_>>();
        for pair in [[1, 0], [2, 0], [1, -1], [2, -1]] {
            assert!(
                native_pairs.contains(&pair),
                "missing {pair:?} in {native_pairs:?}"
            );
        }
        let rigid_1 = native_pairs
            .iter()
            .position(|pair| *pair == [1, 0])
            .unwrap();
        let flex_1 = native_pairs
            .iter()
            .position(|pair| *pair == [1, -1])
            .unwrap();
        let rigid_2 = native_pairs
            .iter()
            .position(|pair| *pair == [2, 0])
            .unwrap();
        let flex_2 = native_pairs
            .iter()
            .position(|pair| *pair == [2, -1])
            .unwrap();
        assert!(
            rigid_1 < rigid_2 && rigid_2 < flex_1 && flex_1 < flex_2,
            "upstream orders rigid pairs before flex pairs: {native_pairs:?}"
        );
        for (index, (actual, expected)) in actual
            .chunks_exact(9)
            .zip(expected.chunks_exact(9))
            .enumerate()
        {
            assert_eq!(actual[..2], expected[..2], "contact pair {index}");
            for (axis, (actual, expected)) in actual.iter().zip(expected).enumerate().skip(2) {
                assert!(
                    (actual - expected).abs() < 1e-8,
                    "contact {index} component {axis}: {actual} vs {expected}"
                );
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn box_line_flex_manifolds_match_native_after_mjb_transfer() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        for (case, a, b, orientation, count) in [
            ("face", "-.026 .011 .061", ".041 .017 .063", "1 0 0 0", 2),
            ("parallel", "-.16 .014 .06", ".155 .014 .06", "1 0 0 0", 1),
            (
                "skew",
                "-.11 .038 .064",
                ".088 .083 .061",
                ".999 .017 -.019 .015",
                2,
            ),
            ("inside", ".01 .005 .01", ".065 .025 .102", "1 0 0 0", 1),
            ("corner", ".092 .064 .055", ".148 .109 .105", "1 0 0 0", 1),
            (
                "separated",
                "-.026 .011 .103",
                ".041 .017 .106",
                "1 0 0 0",
                0,
            ),
        ] {
            for (integrator, cone) in [("Euler", "pyramidal"), ("discrete", "elliptic")] {
                let xml = format!(
                    r#"<mujoco>
                        <option gravity="0 0 0" cone="{cone}" integrator="{integrator}"
                                timestep=".001" tolerance="1e-14" iterations="80"/>
                        <default><geom contype="0" conaffinity="0" size=".023" mass=".75"/></default>
                        <worldbody>
                            <body name="box">
                                <freejoint/>
                                <geom type="box" size=".075 .052 .04" quat="{orientation}"
                                      contype="1" conaffinity="2" margin=".002" gap=".003"
                                      surfacevel=".054 -.028 -.01 .24 .03 .15"
                                      friction=".64 .017 .002"/>
                            </body>
                            <body name="a" pos="{a}">
                                <joint type="slide" axis="1 0 0" armature=".1"/>
                                <joint type="slide" axis="0 1 0" armature=".2"/>
                                <joint type="slide" axis="0 0 1" armature=".3"/>
                                <geom/>
                            </body>
                            <body name="b" pos="{b}">
                                <joint type="slide" axis="1 0 0" armature=".3"/>
                                <joint type="slide" axis="0 1 0" armature=".2"/>
                                <joint type="slide" axis="0 0 1" armature=".1"/>
                                <geom mass="1.1"/>
                            </body>
                        </worldbody>
                        <deformable><flex name="line" dim="1" body="a b" element="0 1" radius=".029">
                            <contact contype="2" conaffinity="1" condim="4" solref=".019 1.1"
                                     margin=".002" gap=".003" friction=".56 .026 .003"/>
                        </flex></deformable>
                    </mujoco>"#,
                );
                let native = library
                    .load_bundle("line.xml", xml.as_bytes(), &assets)
                    .unwrap();
                let rust = Model::from_xml(&xml, &assets).unwrap();
                let from_native = Model::from_bytes(
                    "line.mjb",
                    &native.to_hermetic_mjb().unwrap(),
                    &Assets::new(),
                )
                .unwrap();
                let from_rust = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
                let mut native = [native.make_data().unwrap(), from_rust.make_data().unwrap()];
                let mut rust = [rust.make_data().unwrap(), from_native.make_data().unwrap()];
                let velocity = [
                    0.024, -0.053, 0.011, 0.025, -0.012, 0.06, 0.015, 0.018, -0.02, -0.017, 0.013,
                    -0.026,
                ];
                for data in &mut native {
                    data.qvel_mut().copy_from_slice(&velocity);
                }
                for data in &mut rust {
                    data.qvel_mut().copy_from_slice(&velocity);
                }
                let compare = |actual: &[f64], expected: &[f64], stage| {
                    assert_eq!(actual.len(), expected.len());
                    let error = actual
                        .iter()
                        .zip(expected)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0., f64::max);
                    assert!(
                        error < 2e-6,
                        "{case} {integrator} {stage}, error {error}: {actual:?} vs {expected:?}",
                    );
                };
                for step in 0..8 {
                    native.iter_mut().for_each(|data| data.step());
                    if step == 0 {
                        assert_eq!(native[0].contact_count(), count, "{case} {integrator}");
                    }
                    compare(native[1].qacc(), native[0].qacc(), "exported acceleration");
                    for data in &mut rust {
                        data.step().unwrap();
                        compare(data.qacc(), native[0].qacc(), "acceleration");
                        compare(data.qvel(), native[0].qvel(), "velocity");
                        compare(data.qpos(), native[0].qpos(), "position");
                    }
                }
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn rigid_capsule_box_manifold_matches_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        for order in [false, true] {
            let cuboid = r#"<body name="box">
                <freejoint/>
                <geom type="box" size=".075 .052 .04" mass=".75" quat=".999 .017 -.019 .015"/>
            </body>"#;
            let capsule = r#"<body name="capsule">
                <freejoint/>
                <geom type="capsule" fromto="-.11 .038 .064 .088 .083 .061" size=".029"
                      mass="1.1" friction=".58 .018 .003" condim="4"/>
            </body>"#;
            let [first, second] = if order {
                [capsule, cuboid]
            } else {
                [cuboid, capsule]
            };
            let xml = format!(
                r#"<mujoco><option timestep=".001" gravity="0 0 0" tolerance="1e-14"/>
                    <worldbody>{first}{second}</worldbody>
                </mujoco>"#
            );
            let native = library
                .load_bundle("rigid.xml", xml.as_bytes(), &assets)
                .unwrap();
            let native = &mut native.make_data().unwrap();
            let rust = Model::from_xml(&xml, &assets).unwrap();
            let rust = &mut rust.make_data().unwrap();
            let velocity = [
                0.024, -0.053, 0.011, 0.025, -0.012, 0.06, 0.015, 0.018, -0.02, -0.017, 0.013,
                -0.026,
            ];
            native.qvel_mut().copy_from_slice(&velocity);
            rust.qvel_mut().copy_from_slice(&velocity);
            for step in 0..8 {
                native.step();
                rust.step().unwrap();
                if step == 0 {
                    assert_eq!(native.contact_count(), 2);
                }
                for (a, b) in rust.qacc().iter().zip(native.qacc()) {
                    assert!(
                        (a - b).abs() < 2e-6,
                        "order={order}, step={step}: {a} vs {b}"
                    );
                }
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn heightfield_flex_contact_matches_native_and_transfers_without_assets() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let samples = [
            0.12_f32, 0.23, 0.18, 0.43, 0.63, 0.09, 0.27, 0.33, 0.52, 0.72, 0.11, 0.24, 0.29, 0.49,
            0.67, 0.0, 0.25, 0.4, 0.55, 1.0,
        ];
        let mut field = Vec::new();
        field.extend(4_i32.to_le_bytes());
        field.extend(5_i32.to_le_bytes());
        for sample in samples {
            field.extend(sample.to_le_bytes());
        }
        let assets = Assets::from([("terrain.bin".into(), field)]);
        let integrators = [
            ("Euler", "pyramidal", "enable"),
            ("discrete", "elliptic", "enable"),
            ("Euler", "pyramidal", "disable"),
            ("discrete", "elliptic", "disable"),
        ];
        for (dimension, x, y, z, rotation, expect_contact) in [
            (1, 0.079, 0.024, 0.064, "1 0 0 0", true),
            (2, 0.092, -0.005, 0.067, "1 0 0 0", true),
            (3, 0.079, 0.024, 0.060, ".999 .018 -.027 .011", true),
            (1, 0.315, 0.125, 0.045, "1 0 0 0", true),
            (2, 0.072, 0.034, 0.24, ".999 .018 -.027 .011", false),
            (3, 0.38, 0.024, 0.052, "1 0 0 0", false),
            (3, 0.079, 0.024, -0.25, "1 0 0 0", false),
        ] {
            let mut bodies = String::new();
            let mut names = Vec::new();
            let mut elements = Vec::new();
            for (index, [dx, dy, dz]) in [
                [0., 0., 0.],
                [0.10, 0.013, 0.080],
                [-0.016, 0.10, 0.062],
                [0.028, 0.036, 0.115],
            ]
            .into_iter()
            .take(dimension + 1)
            .enumerate()
            {
                let name = format!("v{index}");
                let (x, y, z) = (x + dx, y + dy, z + dz);
                bodies.push_str(&format!(
                    r#"<body name="{name}" pos="{x} {y} {z}">
                        <joint type="slide" axis="1 0 0" armature=".03"/>
                        <joint type="slide" axis="0 1 0" armature=".05"/>
                        <joint type="slide" axis="0 0 1" armature=".07"/>
                        <geom type="sphere" size=".025" mass=".7" contype="0" conaffinity="0"/>
                    </body>"#,
                ));
                elements.push(index.to_string());
                names.push(name);
            }
            let names = names.join(" ");
            let elements = elements.join(" ");
            for (integrator, cone, nativeccd) in integrators {
                let xml = format!(
                    r#"<mujoco>
                        <option gravity="0 0 0" cone="{cone}" timestep=".001"
                                integrator="{integrator}" tolerance="1e-13">
                            <flag nativeccd="{nativeccd}"/>
                        </option>
                        <asset><hfield name="field" file="terrain.bin" size=".3 .24 .105 .09"/></asset>
                        <worldbody>
                            <geom type="hfield" hfield="field" quat="{rotation}"
                                  margin=".002" gap=".003" friction=".7 .016 .006"
                                  surfacevel=".07 -.051 .013 .033 .011 -.015"/>
                            {bodies}
                        </worldbody>
                        <deformable>
                            <flex name="flex" dim="{dimension}" body="{names}" element="{elements}" radius=".021">
                                <contact condim="4" margin=".002" gap=".004" solref=".019 1.15"
                                         friction=".48 .022 .002"/>
                            </flex>
                        </deformable>
                    </mujoco>"#,
                );
                let native = library
                    .load_bundle("terrain.xml", xml.as_bytes(), &assets)
                    .unwrap();
                let model = Model::from_xml(&xml, &assets).unwrap();
                let from_native = Model::from_bytes(
                    "terrain.mjb",
                    &native.to_hermetic_mjb().unwrap(),
                    &Assets::new(),
                )
                .unwrap();
                let from_rust = library.load_mjb(&model.to_hermetic_mjb().unwrap()).unwrap();
                let mut native = [native.make_data().unwrap(), from_rust.make_data().unwrap()];
                let mut rust = [model.make_data().unwrap(), from_native.make_data().unwrap()];
                let velocity = |dof: usize| 0.011 * ((dof % 7) as f64 - 4.);
                for data in &mut native {
                    for (dof, value) in data.qvel_mut().iter_mut().enumerate() {
                        *value = velocity(dof);
                    }
                }
                for data in &mut rust {
                    for (dof, value) in data.qvel_mut().iter_mut().enumerate() {
                        *value = velocity(dof);
                    }
                }
                let compare = |actual: &[f64], expected: &[f64], stage, tolerance| {
                    assert_eq!(actual.len(), expected.len());
                    let max_error = actual
                        .iter()
                        .zip(expected)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0., f64::max);
                    assert!(
                        max_error < tolerance,
                        "{stage} dim={dimension} start=({x}, {y}, {z}) {integrator} nativeccd={nativeccd}: {max_error}: {actual:?} vs {expected:?}"
                    );
                };
                for step in 0..8 {
                    native.iter_mut().for_each(|data| data.step());
                    if step == 0 {
                        assert_eq!(
                            native[0].qacc().iter().any(|value| value.abs() > 0.1),
                            expect_contact,
                            "dim={dimension} start=({x}, {y}, {z}) {integrator}"
                        );
                    }
                    compare(
                        native[1].qacc(),
                        native[0].qacc(),
                        "exported acceleration",
                        2e-6,
                    );
                    for data in &mut rust {
                        data.step().unwrap();
                        compare(data.qacc(), native[0].qacc(), "acceleration", 0.2);
                        compare(data.qvel(), native[0].qvel(), "velocity", 0.001);
                        compare(data.qpos(), native[0].qpos(), "position", 1e-5);
                    }
                }
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn line_flex_pair_and_self_contacts_match_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let template = r#"<mujoco>
            <option gravity="0 0 0" integrator="INTEGRATOR" solver="SOLVER" cone="CONE"
                    timestep=".001" tolerance="1e-13" iterations="80"/>
            <default><geom contype="0" conaffinity="0" size=".025" mass=".7"/></default>
            <worldbody>
                <body name="a" pos="-.15 0 .08">
                    <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>
                    <joint type="slide" axis="0 0 1"/><geom/>
                </body>
                <body name="b" pos=".17 0 .08">
                    <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>
                    <joint type="slide" axis="0 0 1"/><geom/>
                </body>
                <body name="c" pos="POINT_C">
                    <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>
                    <joint type="slide" axis="0 0 1"/><geom/>
                </body>
                <body name="d" pos="POINT_D">
                    <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>
                    <joint type="slide" axis="0 0 1"/><geom/>
                </body>
            </worldbody>
            <deformable>FLEXES</deformable>
        </mujoco>"#;
        let parameters = r#"<contact condim="3" friction=".54 .02 .002" margin=".004" gap=".005"
                                         solref=".021 1.1" selfcollide="SELF"/>"#;
        for (kind, c, d) in [
            ("parallel", "-.092 .041 .091", ".147 .041 .091"),
            ("crossing", ".035 -.12 .114", ".054 .13 .111"),
            ("margin", ".035 -.12 .133", ".054 .13 .136"),
        ] {
            for self_collision in [false, true] {
                let flexes = if self_collision {
                    format!(
                        r#"<flex name="line" dim="1" body="a b c d" element="0 1 1 2 2 3" radius=".025">
                            {}</flex>"#,
                        parameters.replace("SELF", "narrow")
                    )
                } else {
                    let contact = parameters.replace("SELF", "none");
                    format!(
                        r#"<flex name="one" dim="1" body="a b" element="0 1" radius=".025">{contact}</flex>
                              <flex name="two" dim="1" body="c d" element="0 1" radius=".025">{contact}</flex>"#
                    )
                };
                for (integrator, solver, cone) in [
                    ("Euler", "Newton", "pyramidal"),
                    ("Euler", "PGS", "elliptic"),
                    ("discrete", "Newton", "elliptic"),
                ] {
                    let xml = template
                        .replace("POINT_C", c)
                        .replace("POINT_D", d)
                        .replace("FLEXES", &flexes)
                        .replace("INTEGRATOR", integrator)
                        .replace("SOLVER", solver)
                        .replace("CONE", cone);
                    let native = library
                        .load_bundle("lines.xml", xml.as_bytes(), &assets)
                        .unwrap();
                    let model = Model::from_xml(&xml, &assets).unwrap();
                    let imported =
                        Model::from_bytes("lines.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                            .unwrap();
                    let exported = library.load_mjb(&model.to_hermetic_mjb().unwrap()).unwrap();
                    let mut native = [native.make_data().unwrap(), exported.make_data().unwrap()];
                    let mut rust = [model.make_data().unwrap(), imported.make_data().unwrap()];
                    let velocity = [
                        0.03, -0.04, 0.02, 0.063, 0.021, 0.011, -0.018, -0.032, -0.03, -0.012,
                        0.07, -0.01,
                    ];
                    for data in &mut native {
                        data.qvel_mut().copy_from_slice(&velocity);
                    }
                    for data in &mut rust {
                        data.qvel_mut().copy_from_slice(&velocity);
                    }
                    let compare = |actual: &[f64], expected: &[f64], stage: &str| {
                        assert_eq!(actual.len(), expected.len());
                        assert!(
                            actual
                                .iter()
                                .zip(expected)
                                .all(|(a, b)| (a - b).abs() < 2e-6),
                            "{stage}, {kind} self={self_collision} {integrator} {solver}: {actual:?} vs {expected:?}"
                        );
                    };
                    for step in 0..8 {
                        native.iter_mut().for_each(|data| data.step());
                        compare(native[1].qacc(), native[0].qacc(), "exported acceleration");
                        if step == 0 {
                            assert_eq!(
                                native[0].qacc().iter().any(|value| value.abs() > 0.1),
                                !(self_collision && kind == "margin")
                            );
                        }
                        for data in &mut rust {
                            data.step().unwrap();
                            compare(data.qacc(), native[0].qacc(), "acceleration");
                            compare(data.qvel(), native[0].qvel(), "velocity");
                            compare(data.qpos(), native[0].qpos(), "position");
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn convex_flex_contacts_match_native_after_mjb_roundtrip() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let lower: [[f64; 3]; 4] = [
            [-0.15, 0., 0.],
            [0.17, 0., 0.],
            [0.02, 0.18, 0.],
            [0.05, 0.07, -0.14],
        ];
        let upper: [[f64; 3]; 4] = [
            [0.039, 0.015, 0.],
            [0.12, -0.03, 0.12],
            [-0.09, 0.17, 0.09],
            [0.02, 0.07, 0.16],
        ];
        for (a, b, self_mode, height) in [
            (1, 2, None, 0.034),
            (1, 3, None, 0.034),
            (2, 2, None, 0.034),
            (2, 3, None, 0.034),
            (3, 3, None, 0.034),
            (2, 2, Some("narrow"), 0.034),
            (3, 3, Some("narrow"), 0.034),
            (2, 2, Some("auto"), 0.034),
            (3, 3, Some("auto"), 0.034),
            (2, 2, Some("none"), 0.034),
            (2, 2, None, 0.053),
            (2, 2, Some("narrow"), 0.053),
            (3, 3, None, 0.09),
            (3, 3, None, -0.018),
        ] {
            let mut worldbody = String::new();
            let mut names = [Vec::new(), Vec::new()];
            for (side, (dimension, points)) in [(a, lower), (b, upper)].into_iter().enumerate() {
                for (vertex, [x, y, z]) in points.into_iter().take(dimension + 1).enumerate() {
                    let name = format!("vertex{side}_{vertex}");
                    let z = z + if side == 1 { height } else { 0. };
                    worldbody.push_str(&format!(
                        r#"<body name="{name}" pos="{x} {y} {z}">
                            <joint type="slide" axis="1 0 0" armature=".1"/>
                            <joint type="slide" axis="0 1 0" armature=".2"/>
                            <joint type="slide" axis="0 0 1" armature=".3"/>
                            <geom type="sphere" size=".021" mass=".7" contype="0" conaffinity="0"/>
                        </body>"#
                    ));
                    names[side].push(name);
                }
            }
            let element = |indices: std::ops::Range<usize>| {
                indices
                    .map(|index| index.to_string())
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            let flex = |name: &str, dimension, body: String, elements: String, mode| {
                format!(
                    r#"<flex name="{name}" dim="{dimension}" body="{body}" element="{elements}" radius=".024">
                        <contact condim="3" margin=".004" gap=".002" solref=".026 1.1"
                                 friction=".5 .02 .001" selfcollide="{mode}"/>
                    </flex>"#
                )
            };
            let flexes = if let Some(mode) = self_mode {
                flex(
                    "both",
                    a,
                    names.concat().join(" "),
                    element(0..a + b + 2),
                    mode,
                )
            } else {
                flex("lower", a, names[0].join(" "), element(0..a + 1), "none")
                    + &flex("upper", b, names[1].join(" "), element(0..b + 1), "none")
            };
            for (integrator, cone, midphase, nativeccd) in [
                ("Euler", "pyramidal", "enable", "enable"),
                ("discrete", "elliptic", "enable", "enable"),
                ("Euler", "pyramidal", "disable", "enable"),
                ("discrete", "elliptic", "disable", "enable"),
                ("Euler", "pyramidal", "enable", "disable"),
                ("discrete", "elliptic", "enable", "disable"),
            ] {
                if midphase == "disable" && self_mode != Some("auto") {
                    continue;
                }
                let xml = format!(
                    r#"<mujoco>
                        <option gravity="0 0 0" integrator="{integrator}" cone="{cone}"
                                tolerance="1e-13" timestep=".001">
                            <flag midphase="{midphase}" nativeccd="{nativeccd}"/>
                        </option>
                        <worldbody>{worldbody}</worldbody>
                        <deformable>{flexes}</deformable>
                    </mujoco>"#
                );
                let native = library
                    .load_bundle("pair.xml", xml.as_bytes(), &assets)
                    .unwrap();
                let model = Model::from_xml(&xml, &assets).unwrap();
                let native_mjb = native.to_hermetic_mjb().unwrap();
                let rust_mjb = model.to_hermetic_mjb().unwrap();
                for model_bytes in [&native_mjb, &rust_mjb] {
                    assert_eq!(
                        crate::mjb::read(model_bytes).unwrap().midphase_enabled,
                        midphase == "enable"
                    );
                }
                let imported = Model::from_bytes("pair.mjb", &native_mjb, &assets).unwrap();
                let exported = library.load_mjb(&rust_mjb).unwrap();
                let mut native = [native.make_data().unwrap(), exported.make_data().unwrap()];
                let mut rust = [model.make_data().unwrap(), imported.make_data().unwrap()];
                let velocity = |i| ((i * 7 % 11) as f64 - 5.) * 0.003;
                for data in &mut native {
                    for (i, target) in data.qvel_mut().iter_mut().enumerate() {
                        *target = velocity(i);
                    }
                }
                for data in &mut rust {
                    for (i, target) in data.qvel_mut().iter_mut().enumerate() {
                        *target = velocity(i);
                    }
                }
                let compare = |actual: &[f64], expected: &[f64], label, tolerance| {
                    assert_eq!(actual.len(), expected.len());
                    let difference = actual
                        .iter()
                        .zip(expected)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0., f64::max);
                    assert!(
                        difference < tolerance,
                        "{label}, {a}D : {b}D {self_mode:?} {height} {integrator} midphase={midphase} nativeccd={nativeccd}: {difference}: {actual:?} vs {expected:?}"
                    );
                };
                for step in 0..6 {
                    native.iter_mut().for_each(|data| data.step());
                    if step == 0 {
                        assert_eq!(
                            native[0].qacc().iter().any(|value| value.abs() > 0.1),
                            height < 0.09
                                && (self_mode.is_none()
                                    || self_mode != Some("none") && height < 0.048),
                            "{a}D : {b}D {self_mode:?} {height} {integrator}"
                        );
                    }
                    compare(
                        native[1].qacc(),
                        native[0].qacc(),
                        "exported acceleration",
                        1e-6,
                    );
                    for data in &mut rust {
                        data.step().unwrap();
                        // Native and Rust use different GJK/EPA termination rules for rounded elements.
                        compare(data.qacc(), native[0].qacc(), "acceleration", 0.15);
                        compare(data.qvel(), native[0].qvel(), "velocity", 6e-4);
                        compare(data.qpos(), native[0].qpos(), "position", 2e-6);
                    }
                }
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn shell_and_volume_plasticity_match_native_through_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        for (shape, material, expected_mode, count) in [
            (
                SHEET_FLEX,
                r#"elastic2d="stretch" thickness=".06" yield=".014""#,
                2,
                6,
            ),
            (
                SHEET_FLEX,
                r#"elastic2d="bend" thickness=".13" yield="0 .00001""#,
                1,
                5,
            ),
            (
                SHEET_FLEX,
                r#"elastic2d="both" thickness=".09" yield=".017 .00001""#,
                3,
                11,
            ),
            (VOLUME_FLEX, r#"yield=".024""#, 2, 12),
        ] {
            for (integrator, springs) in [
                ("Euler", true),
                ("RK4", true),
                ("discrete", true),
                ("Euler", false),
            ] {
                let shape = shape
                    .replace(r#"<edge damping=".32"/>"#, "")
                    .replace(r#"<edge damping=".22"/>"#, "")
                    .replace("</flex>", &format!(
                        r#"<elasticity young="370" poisson=".27" damping=".008" {material}/></flex>"#
                    ));
                let xml = FLEX_MODEL
                    .replace("INTEGRATOR", integrator)
                    .replace("DEFORMABLE_FLEX", &shape)
                    .replace("<option ", r#"<option tolerance="1e-13" "#);
                let xml = if expected_mode & 1 != 0 {
                    // Start with a planar shell so the shared edge has positive
                    // bending stiffness. Moving the floating body folds the shell.
                    xml.replace(r#" pos=".3 -.07 .5" euler=".21 -.16 .32""#, "")
                        .replace(r#" pos=".18 .17 -.02" euler=".16 .13 -.22""#, "")
                        .replace(r#" pos=".9 .22 .38" euler="-.21 .18 .3""#, "")
                        .replace(
                            "-.1 .12 .24  .04 -.11 .08  .21 -.03 .04  -.1 .015 -.04",
                            "0 0 0  .5 0 0  0 .4 0  .5 .4 0",
                        )
                } else {
                    xml
                };
                let spring = if springs { "enable" } else { "disable" };
                let xml = xml.replace(
                    &format!(r#"integrator="{integrator}"/>"#),
                    &format!(
                        r#"integrator="{integrator}"><flag contact="disable" spring="{spring}"/></option>"#
                    ),
                );
                let mut key_state = vec!["0"; count];
                key_state[0] = "1e-5";
                let xml = xml.replace(
                    "</mujoco>",
                    &format!(
                        r#"<keyframe><key name="rest" plastic="{}"/></keyframe></mujoco>"#,
                        key_state.join(" ")
                    ),
                );
                let native = library
                    .load_bundle("yield.xml", xml.as_bytes(), &assets)
                    .unwrap();
                let rust = Model::from_xml(&xml, &assets).unwrap();
                let native_bytes = native.to_hermetic_mjb().unwrap();
                let rust_bytes = rust.to_hermetic_mjb().unwrap();
                for bytes in [&native_bytes, &rust_bytes] {
                    let bin = crate::mjb::read(bytes).unwrap();
                    assert_eq!(bin.nplastic, count);
                    assert_eq!(bin.flexes[0].plastic_mode(), expected_mode);
                    if expected_mode & 1 != 0 {
                        assert!(
                            bin.flexes[0].elasticity.bending.iter().any(|hinge| {
                                hinge.opposite[1].is_some() && hinge.coefficients[11] > 0.
                            }),
                            "bending fixture requires a hinge with positive stiffness"
                        );
                    }
                }
                let imported = Model::from_bytes("yield.mjb", &native_bytes, &assets).unwrap();
                let exported = library.load_mjb(&rust_bytes).unwrap();
                let mut native = [native.make_data().unwrap(), exported.make_data().unwrap()];
                let mut rust = [rust, imported].map(|model| model.make_data().unwrap());
                let mut yielded = vec![false; count];
                for step in 0..23 {
                    if matches!(step, 0 | 12) {
                        for data in &mut native {
                            data.reset_keyframe(0).unwrap();
                        }
                        for data in &mut rust {
                            data.reset_keyframe(0).unwrap();
                        }
                        let mut qpos = native[0].qpos().to_vec();
                        let direction = if step == 0 { 1. } else { -1. };
                        qpos[0] += 0.13 * direction;
                        qpos[1] -= 0.06 * direction;
                        qpos[3] += 0.09 * direction;
                        qpos[4] -= 0.07 * direction;
                        let qvel = [0.18, -0.22, 0.31, -0.19, 0.08, 0.2, -0.14, 0.3];
                        for data in &mut native {
                            data.qpos_mut().copy_from_slice(&qpos);
                            data.qvel_mut().copy_from_slice(&qvel);
                        }
                        for data in &mut rust {
                            data.qpos_mut().copy_from_slice(&qpos);
                            data.qvel_mut().copy_from_slice(&qvel);
                        }
                    }
                    let initial = native[0].state(State::Plastic);
                    native.iter_mut().for_each(|data| data.step());
                    rust.iter_mut().for_each(|data| data.step().unwrap());
                    let state = native[0].state(State::Plastic);
                    for (index, (&a, &b)) in initial.iter().zip(&state).enumerate() {
                        yielded[index] |= (a - b).abs() > 1e-10;
                    }
                    let check = |actual: &[f64], expected: &[f64], stage: &str, tolerance| {
                        assert_eq!(actual.len(), expected.len());
                        for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                            assert!(
                                (a - b).abs() <= tolerance,
                                "{integrator} {material} springs={springs} step {step}: {stage} {index}: {a} vs {b}"
                            );
                        }
                    };
                    check(
                        &native[1].state(State::Plastic),
                        &state,
                        "native from Rust MJB plastic",
                        1e-9,
                    );
                    check(
                        native[1].qpos(),
                        native[0].qpos(),
                        "exported position",
                        1e-9,
                    );
                    check(
                        native[1].qvel(),
                        native[0].qvel(),
                        "exported velocity",
                        2e-8,
                    );
                    check(
                        native[1].qacc(),
                        native[0].qacc(),
                        "exported acceleration",
                        3e-7,
                    );
                    for (data, plastic_stage) in
                        rust.iter().zip(["Rust XML plastic", "Rust MJB plastic"])
                    {
                        check(data.qpos(), native[0].qpos(), "position", 1e-9);
                        check(data.qvel(), native[0].qvel(), "velocity", 2e-8);
                        check(data.qacc(), native[0].qacc(), "acceleration", 3e-7);
                        check(&data.state(State::Plastic), &state, plastic_stage, 1e-9);
                    }
                }
                if springs {
                    if expected_mode & 1 != 0 {
                        assert!(
                            yielded[count - 5..].iter().any(|&yielded| yielded),
                            "{integrator} {material}: shell did not yield in bending"
                        );
                    }
                    if expected_mode & 2 != 0 {
                        let end = if expected_mode == 3 { count - 5 } else { count };
                        assert!(
                            yielded[..end].iter().any(|&yielded| yielded),
                            "{integrator} {material}: material did not yield in stretching"
                        );
                    }
                } else {
                    assert!(!yielded.into_iter().any(|yielded| yielded));
                }
            }
        }
    }

    #[test]
    fn scaled_attachment_preserves_flex_plastic_keyframes() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let module = br#"<mujoco model="shell">
            <worldbody>
                <body name="sheet">
                    <body name="a"/>
                    <body name="b" pos=".5 0 0"/>
                    <body name="c" pos="0 .4 0"/>
                    <body name="d" pos=".5 .4 0">
                        <joint name="lift" type="slide" axis="0 0 1"/>
                        <geom size=".04" mass="1"/>
                    </body>
                </body>
            </worldbody>
            <deformable>
                <flex name="shell" dim="2" body="a b c d" element="0 1 2 1 2 3">
                    <contact contype="0" conaffinity="0"/>
                    <elasticity young="370" poisson=".27" thickness=".09"
                                elastic2d="both" yield=".017 .00001"/>
                </flex>
            </deformable>
            <keyframe>
                <key name="trained" qpos=".09" qvel=".12"
                     plastic=".0001 .0002 .0003 .0004 .0005 .0006 .0007 .0008 .0009 .001 .0011"/>
            </keyframe>
        </mujoco>"#;
        let xml = br#"<mujoco>
            <option gravity="0 0 0"><flag contact="disable"/></option>
            <asset><model file="shell.xml"/></asset>
            <worldbody>
                <frame scale="1.5" massscale="2.1">
                    <attach model="shell" body="sheet" prefix="s/"/>
                </frame>
                <body name="carrier">
                    <joint type="slide" stiffness=".8" springyield=".07" springref=".1"/>
                    <geom size=".09" mass=".9"/>
                </body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::from([("shell.xml".into(), module.to_vec())]);
        let native = library.load_bundle("assembly.xml", xml, &assets).unwrap();
        let rust = Model::from_bytes("assembly.xml", xml, &assets).unwrap();
        let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
        let imported = Model::from_bytes(
            "assembly.mjb",
            &native.to_hermetic_mjb().unwrap(),
            &Assets::new(),
        )
        .unwrap();
        let mut native = [native, exported].map(|model| model.make_data().unwrap());
        let mut rust = [rust, imported].map(|model| model.make_data().unwrap());
        for data in &mut native {
            data.reset_keyframe(0).unwrap();
        }
        for data in &mut rust {
            data.reset_keyframe(0).unwrap();
        }
        for _ in 0..8 {
            let plastic = native[0].state(State::Plastic);
            assert_eq!(plastic.len(), 12);
            compare(&native[1].state(State::Plastic), &plastic, 1e-10);
            for data in &rust {
                compare(&data.state(State::Plastic), &plastic, 1e-10);
                compare(data.qpos(), native[0].qpos(), 1e-10);
                compare(data.qvel(), native[0].qvel(), 1e-10);
            }
            native.iter_mut().for_each(|data| data.step());
            rust.iter_mut().for_each(|data| data.step().unwrap());
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn stable_neo_hookean_mjb_matches_native_with_damping_and_inversion() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        // Compiled from the archived XML with spec.flex("material").elastic3d = 1.
        let archive_name = "neo_hookean.mjz";
        let mut archive = crate::mjz::open_archive(
            archive_name,
            std::io::Cursor::new(include_bytes!("../tests/fixtures/neo_hookean.mjz")),
        )
        .unwrap();
        let bytes = crate::mjz::read_named(archive_name, &mut archive, "model.mjb")
            .unwrap()
            .unwrap();
        let offset = 5 * size_of::<i32>()
            + crate::mjb_layout::SIZES.len() * size_of::<i64>()
            + crate::mjb_layout::OPT_integrator;
        let mut explicit = bytes.clone();
        explicit[offset..offset + size_of::<i32>()].copy_from_slice(&0_i32.to_le_bytes());
        assert!(
            Model::from_bytes("tetrahedra.mjb", &explicit, &Assets::new())
                .err()
                .is_some_and(|error| error.contains("Stable Neo-Hookean"))
        );
        let model = Model::from_bytes("tetrahedra.mjb", &bytes, &Assets::new()).unwrap();
        let library = crate::native::Library::open_installed().unwrap();
        let native = library.load_mjb(&bytes).unwrap();
        let exported = model.to_hermetic_mjb().unwrap();
        assert_eq!(exported, bytes);
        let mut rust = model.make_data().unwrap();
        let mut native = native.make_data().unwrap();

        let reference = rust.qpos().to_vec();
        for height in [0.52, 0., -0.22] {
            rust.reset();
            native.reset();
            let mut qpos = reference.clone();
            qpos[0] += 0.09;
            qpos[8] -= 0.06;
            // The first body is fixed at the origin. Put the fourth vertex on
            // either side of the plane of the first three, and directly on it.
            for axis in 0..3 {
                qpos[14 + axis] = 0.2 * qpos[axis] + 0.35 * qpos[7 + axis];
            }
            qpos[16] += height;
            qpos[23] -= 0.02;
            for position in [rust.qpos_mut(), native.qpos_mut()] {
                position.copy_from_slice(&qpos);
            }
            for velocity in [rust.qvel_mut(), native.qvel_mut()] {
                for (i, value) in velocity.iter_mut().enumerate() {
                    *value = (i as f64 * 0.83).sin() * 0.17;
                }
            }
            for _ in 0..16 {
                rust.step().unwrap();
                native.step();
                compare(rust.qpos(), native.qpos(), 2e-9);
                compare(rust.qvel(), native.qvel(), 3e-8);
                compare(rust.qacc(), native.qacc(), 5e-7);
                compare(
                    &rust.state(State::Plastic),
                    &native.state(State::Plastic),
                    2e-9,
                );
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn circular_rods_match_native_through_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        for (points, edges, pairs) in [
            ("0 0 0 .2 0 0 .42 0 0 .61 0 0 .83 0 0", "0 1 1 2 2 3 3 4", 0),
            (
                "0 0 0 .2 .04 .03 .42 .1 -.04 .61 .22 .03 .83 .19 .05",
                "0 1 1 2 2 3 3 4",
                2,
            ),
            (
                "0 0 0 .2 .04 .03 .42 .1 -.04 .61 .22 .03 .45 .49 .05",
                "3 4 0 1 4 0 2 3 1 2",
                5,
            ),
        ] {
            for (integrator, flags) in [
                ("Euler", ""),
                ("RK4", ""),
                ("implicit", ""),
                ("implicitfast", ""),
                ("discrete", ""),
                ("discrete", r#"spring="disable""#),
                ("discrete", r#"damper="disable""#),
            ] {
                let edge = if integrator == "discrete" {
                    ""
                } else {
                    r#"<edge stiffness="9.7" damping=".13"/>"#
                };
                let shape = format!(
                    r#"<flex name="rod" dim="1"
                    body="world arm slider floating floating" vertex="{points}" element="{edges}" radius=".048">
                    <contact contype="0" conaffinity="0"/>
                    {edge}
                    <elasticity young="37000" poisson=".27" shear="12500" damping=".008" section="circle"/>
                </flex>"#
                );
                let xml = FLEX_MODEL
                    .replace("DEFORMABLE_FLEX", &shape)
                    .replace("INTEGRATOR", integrator)
                    .replace(
                        r#"gravity=".1 -.3 -.6""#,
                        r#"gravity=".1 -.3 -.6" tolerance="1e-13""#,
                    )
                    .replace(
                        &format!(r#"integrator="{integrator}"/>"#),
                        &format!(r#"integrator="{integrator}"><flag contact="disable" {flags}/></option>"#),
                    )
                    .replace(r#" pos=".3 -.07 .5" euler=".21 -.16 .32""#, "")
                    .replace(r#" pos=".18 .17 -.02" euler=".16 .13 -.22""#, "")
                    .replace(r#" pos=".9 .22 .38" euler="-.21 .18 .3""#, "");
                let native = library.load_bundle("rod.xml", xml.as_bytes(), &assets);
                if matches!(integrator, "implicit" | "implicitfast") {
                    assert!(native.err().unwrap().contains("flex elasticity"));
                    assert!(
                        Model::from_xml(&xml, &assets)
                            .err()
                            .unwrap()
                            .contains("flex elasticity")
                    );
                    continue;
                }
                let native = native.unwrap();
                let rust = Model::from_xml(&xml, &assets).unwrap();
                let native_bytes = native.to_hermetic_mjb().unwrap();
                let rust_bytes = rust.to_hermetic_mjb().unwrap();
                for bytes in [&native_bytes, &rust_bytes] {
                    let compiled = crate::mjb::read(bytes).unwrap();
                    assert_eq!(
                        compiled.flexes[0]
                            .elasticity
                            .rod
                            .iter()
                            .filter(|hinge| {
                                matches!(hinge.kind, crate::mjb::RodBendKind::Pair { .. })
                            })
                            .count(),
                        pairs
                    );
                }
                let imported = Model::from_bytes("rod.mjb", &native_bytes, &assets).unwrap();
                let exported = library.load_mjb(&rust_bytes).unwrap();
                let mut native = [native, exported].map(|model| model.make_data().unwrap());
                let mut rust = [rust, imported].map(|model| model.make_data().unwrap());
                let qpos = [0.09, -0.06, 0.02, 0.04, 0.06, 1., 0., 0., 0.];
                let qvel = [0.23, -0.19, 0.13, -0.16, 0.27, 0.06, -0.04, 0.17];
                for data in &mut native {
                    data.qpos_mut().copy_from_slice(&qpos);
                    data.qvel_mut().copy_from_slice(&qvel);
                }
                for data in &mut rust {
                    data.qpos_mut().copy_from_slice(&qpos);
                    data.qvel_mut().copy_from_slice(&qvel);
                }
                for step in 0..20 {
                    native.iter_mut().for_each(|data| data.step());
                    rust.iter_mut().for_each(|data| data.step().unwrap());
                    let check = |a: &[f64], b: &[f64], tolerance: f64, state: &str| {
                        for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
                            assert!(
                                (x - y).abs() <= tolerance,
                                "{integrator} rod with {pairs} pairs ({flags}), step {step}, {state} {i}: {x} vs {y}"
                            );
                        }
                    };
                    check(
                        native[1].qacc(),
                        native[0].qacc(),
                        3e-7,
                        "native export acceleration",
                    );
                    for (data, origin) in rust.iter().zip(["XML", "MJB"]) {
                        check(data.qacc(), native[0].qacc(), 3e-7, origin);
                        check(data.qpos(), native[0].qpos(), 2e-9, "position");
                        check(data.qvel(), native[0].qvel(), 2e-8, "velocity");
                    }
                }
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn material_frame_rods_match_native_through_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        for (section, clamped) in [
            (r#"section="circle""#, false),
            (r#"section="box" sectionsize=".064 .037""#, false),
            (r#"section="box" sectionsize=".037 .064""#, false),
            (r#"section="box" sectionsize=".037 .064""#, true),
        ] {
            let (ends, extras, root_twist, tail_twist) = if clamped {
                (
                    r#"body="b b c d d" vertex="-.21 -.04 -.025  0 0 0  0 0 0  0 0 0  .21 .03 .03""#,
                    r#"<joint axis="1 0 0" damping=".01"/>"#,
                    "",
                    "",
                )
            } else {
                (
                    r#"body="a b c d tail""#,
                    "",
                    r#"<body name="r0"><joint name="rod_twist_0"/><inertial pos="0 0 0" mass=".1" diaginertia=".013 .013 .013"/></body>"#,
                    r#"<body name="rt"><joint name="rod_twist"/><inertial pos="0 0 0" mass=".1" diaginertia=".018 .018 .018"/></body>"#,
                )
            };
            for (integrator, flags) in [
                ("Euler", ""),
                ("RK4", ""),
                ("discrete", ""),
                ("discrete", r#"spring="disable""#),
                ("discrete", r#"damper="disable""#),
            ] {
                let xml = format!(
                    r#"<mujoco>
                    <option integrator="{integrator}" timestep=".003" gravity=".1 -.3 -.6" tolerance="1e-13">
                        <flag contact="disable" {flags}/>
                    </option>
                    <worldbody>
                        <body name="a"/>
                        <body name="b" pos=".21 .04 .025">
                            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
                            {extras}
                            <geom size=".04" mass=".7"/>
                        </body>
                        <body name="c" pos=".42 .11 -.06">
                            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
                            <geom size=".04" mass=".9"/>
                        </body>
                        <body name="d" pos=".61 .23 .045">
                            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
                            {extras}
                            <geom size=".04" mass=".8"/>
                        </body>
                        <body name="tail" pos=".82 .26 .075">
                            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
                            <geom size=".04" mass="1"/>
                        </body>
                        {root_twist}
                        <body name="r1"><joint name="rod_twist_1"/><inertial pos="0 0 0" mass=".1" diaginertia=".014 .014 .014"/></body>
                        <body name="r2"><joint name="rod_twist_2"/><inertial pos="0 0 0" mass=".1" diaginertia=".015 .015 .015"/></body>
                        {tail_twist}
                    </worldbody>
                    <deformable>
                        <flex name="rod" dim="1" {ends} element="0 1 2 1 2 3 4 3">
                            <contact contype="0" conaffinity="0"/>
                            <elasticity young="37000" poisson=".27" damping=".008" {section}/>
                        </flex>
                    </deformable>
                </mujoco>"#
                );
                let native = library
                    .load_bundle("rod.xml", xml.as_bytes(), &assets)
                    .unwrap();
                let rust = Model::from_xml(&xml, &assets).unwrap();
                let native_bytes = native.to_hermetic_mjb().unwrap();
                let rust_bytes = rust.to_hermetic_mjb().unwrap();
                let imported = Model::from_bytes("rod.mjb", &native_bytes, &assets).unwrap();
                let exported = library.load_mjb(&rust_bytes).unwrap();
                let mut native = [native, exported].map(|model| model.make_data().unwrap());
                let mut rust = [rust, imported].map(|model| model.make_data().unwrap());
                let mut qpos = native[0].qpos().to_vec();
                let qvel: Vec<_> = (0..qpos.len())
                    .map(|i| 0.3 * (i as f64 * 0.81).cos())
                    .collect();
                for (i, value) in qpos.iter_mut().enumerate() {
                    let twist_start = if clamped { 14 } else { 12 };
                    *value += (i as f64 * 0.73).sin() * if i < twist_start { 0.045 } else { 0.7 };
                }
                for data in &mut native {
                    data.qpos_mut().copy_from_slice(&qpos);
                    data.qvel_mut().copy_from_slice(&qvel);
                }
                for data in &mut rust {
                    data.qpos_mut().copy_from_slice(&qpos);
                    data.qvel_mut().copy_from_slice(&qvel);
                }
                for step in 0..20 {
                    native.iter_mut().for_each(|data| data.step());
                    rust.iter_mut().for_each(|data| data.step().unwrap());
                    let check = |a: &[f64], b: &[f64], tolerance: f64, stage| {
                        assert_eq!(a.len(), b.len());
                        for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
                            assert!(
                                (x - y).abs() <= tolerance,
                                "{integrator} {section} clamped={clamped} {flags} step {step} {stage} {i}: {x} vs {y}"
                            );
                        }
                    };
                    check(
                        native[1].qacc(),
                        native[0].qacc(),
                        3e-7,
                        "exported acceleration",
                    );
                    let state = native[0].state(State::Plastic);
                    assert_eq!(state.len(), 27);
                    let boxes = native[0].flex_boxes(0);
                    assert_eq!(boxes.len(), if section.contains("box") { 4 } else { 0 });
                    for data in &rust {
                        check(data.qacc(), native[0].qacc(), 3e-7, "acceleration");
                        check(data.qpos(), native[0].qpos(), 2e-9, "position");
                        check(data.qvel(), native[0].qvel(), 2e-8, "velocity");
                        check(&data.state(State::Plastic), &state, 2e-9, "frames");
                        let actual = data.flex_boxes(0);
                        assert_eq!(actual.len(), boxes.len());
                        for (actual, expected) in actual.into_iter().zip(&boxes) {
                            let (actual, expected) = (actual.unwrap(), expected.unwrap());
                            check(
                                actual.pose.translation.vector.as_slice(),
                                expected.pose.translation.vector.as_slice(),
                                2e-9,
                                "box center",
                            );
                            check(
                                actual.half_size.as_slice(),
                                expected.half_size.as_slice(),
                                2e-9,
                                "box size",
                            );
                            assert!(actual.pose.rotation.angle_to(&expected.pose.rotation) < 2e-8);
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn rectangular_rod_contacts_match_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        for (surface, other_rod) in [
            (
                r#"<geom type="plane" pos="0 0 .03" size="1 1 .1" condim="6"/>"#,
                "",
            ),
            (
                r#"<geom type="sphere" pos=".13 .086 .05" size=".027" condim="6"/>"#,
                "",
            ),
            (
                r#"<geom type="capsule" pos=".13 .086 .05" size=".023 .012" condim="6"/>"#,
                "",
            ),
            (
                r#"<geom type="box" pos=".13 .085 .05" size=".039 .023 .026" condim="6"/>"#,
                "",
            ),
            (
                "",
                r#"<flex name="bar" dim="1" body="bar_body"
                vertex=".13 .086 .038 .13 .086 .062" element="0 1" radius=".023">
                <contact condim="6" friction="1 .005 .0001"/>
            </flex>"#,
            ),
        ] {
            // The plane activates several simultaneous six-dimensional cones.
            let (acc_tolerance, pos_tolerance, vel_tolerance) = if surface.contains("plane") {
                (1e-3, 2e-8, 2e-6)
            } else {
                (2e-6, 2e-9, 2e-8)
            };
            let xml = format!(
                r#"<mujoco>
                <option timestep=".0007" gravity="0 0 0" tolerance="1e-13" cone="elliptic"/>
                <worldbody>
                    {surface}
                    <body name="bar_body"/>
                    <body name="a" pos="-.25 0 .05"/>
                    <body name="b" pos="0 0 .05">
                        <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
                        <geom size=".04" mass=".7" contype="0" conaffinity="0"/>
                    </body>
                    <body name="c" pos=".25 0 .05">
                        <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
                        <geom size=".04" mass=".9" contype="0" conaffinity="0"/>
                    </body>
                    <body><joint name="rod_twist_0"/><inertial pos="0 0 0" mass=".1" diaginertia=".013 .013 .013"/></body>
                    <body><joint name="rod_twist"/><inertial pos="0 0 0" mass=".1" diaginertia=".015 .015 .015"/></body>
                </worldbody>
                <deformable>
                    <flex name="rod" dim="1" body="a b c" element="0 1 1 2">
                        <contact condim="6" selfcollide="none" friction=".7 .05 .018"/>
                        <elasticity young="34000" damping=".003" section="box" sectionsize=".08 .035"/>
                    </flex>
                    {other_rod}
                </deformable>
            </mujoco>"#
            );
            let upstream = library
                .load_bundle("rod.xml", xml.as_bytes(), &assets)
                .unwrap();
            let native_mjb = upstream.to_hermetic_mjb().unwrap();
            let model = Model::from_xml(&xml, &assets).unwrap();
            let imported = Model::from_bytes("rod.mjb", &native_mjb, &assets).unwrap();
            let exported = library.load_mjb(&model.to_hermetic_mjb().unwrap()).unwrap();
            let mut native = [upstream, exported].map(|model| model.make_data().unwrap());
            let mut rust = [model, imported].map(|model| model.make_data().unwrap());
            let qpos = [0., 0., 0., 0., 0., 0., 0.21, -0.27];
            let qvel = [-0.03, 0.09, -0.04, -0.02, 0.015, -0.03, 0.14, -0.11];
            for data in &mut native {
                data.qpos_mut().copy_from_slice(&qpos);
                data.qvel_mut().copy_from_slice(&qvel);
            }
            for data in &mut rust {
                data.qpos_mut().copy_from_slice(&qpos);
                data.qvel_mut().copy_from_slice(&qvel);
            }
            for step in 0..12 {
                native.iter_mut().for_each(|data| data.step());
                compare(native[1].qacc(), native[0].qacc(), acc_tolerance);
                for data in &mut rust {
                    data.step().unwrap();
                    for (i, (&a, &b)) in data.qacc().iter().zip(native[0].qacc()).enumerate() {
                        assert!(
                            (a - b).abs() < acc_tolerance,
                            "{surface}{other_rod}, step {step}, acceleration {i}: {a} vs {b}"
                        );
                    }
                    compare(data.qpos(), native[0].qpos(), pos_tolerance);
                    compare(data.qvel(), native[0].qvel(), vel_tolerance);
                }
            }
            assert!(
                native[0]
                    .qvel()
                    .iter()
                    .zip(qvel)
                    .any(|(after, before)| (after - before).abs() > 0.05),
                "{surface}{other_rod} did not generate enough contact response"
            );
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn native_interpolated_flex_mjbs_match_rust_motion_and_contacts() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        // The archive pairs the native-compiled binaries with their source MJCF.
        let archive_name = "interpolated_flexes.mjz";
        let mut archive = crate::mjz::open_archive(
            archive_name,
            std::io::Cursor::new(include_bytes!("../tests/fixtures/interpolated_flexes.mjz")),
        )
        .unwrap();
        for name in [
            "volume-q1",
            "volume-q2",
            "shell-q1",
            "shell-q2",
            "shell-bend",
            "contact-q2",
        ] {
            let entry = format!("{name}.mjb");
            let bytes = crate::mjz::read_named(archive_name, &mut archive, &entry)
                .unwrap()
                .unwrap();
            let model = Model::from_bytes(&entry, &bytes, &Assets::new()).unwrap();
            assert_eq!(model.to_hermetic_mjb().unwrap(), bytes);
            let mut rust = model.make_data().unwrap();
            let mut native = library.load_mjb(&bytes).unwrap().make_data().unwrap();
            let qpos: Vec<_> = (0..native.qpos().len())
                .map(|i| (i as f64 * 0.79).sin() * 0.029)
                .collect();
            let qvel: Vec<_> = (0..native.qvel().len())
                .map(|i| (i as f64 * 1.23).cos() * 0.13)
                .collect();
            native.qpos_mut().copy_from_slice(&qpos);
            native.qvel_mut().copy_from_slice(&qvel);
            rust.qpos_mut().copy_from_slice(&qpos);
            rust.qvel_mut().copy_from_slice(&qvel);
            for step in 0..16 {
                rust.step().unwrap();
                native.step();
                let check = |actual: &[f64], expected: &[f64], tolerance, stage| {
                    assert_eq!(actual.len(), expected.len());
                    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                        assert!(
                            (a - b).abs() <= tolerance,
                            "{name} step {step}, {stage} {i}: {a} vs {b}"
                        );
                    }
                };
                check(rust.qpos(), native.qpos(), 2e-9, "qpos");
                check(rust.qvel(), native.qvel(), 2e-8, "qvel");
                check(rust.qacc(), native.qacc(), 2e-6, "qacc");
                check(
                    &rust.state(State::Plastic),
                    &native.state(State::Plastic),
                    2e-9,
                    "plastic strain",
                );
                assert_eq!(rust.flex_positions().len(), native.flex_positions.len());
                for (a, b) in rust.flex_positions().iter().zip(&native.flex_positions) {
                    check(a.as_slice(), b.as_slice(), 2e-9, "vertex");
                }
                if name == "contact-q2" && step == 0 {
                    assert!(native.flex_positions.iter().any(|vertex| vertex.z < 0.03));
                }
            }
            if matches!(name, "volume-q1" | "shell-q2") {
                assert!(
                    native
                        .state(State::Plastic)
                        .iter()
                        .any(|value| value.abs() > 1e-3)
                );
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn scaled_frames_and_replication_match_native_flex_component_placement() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let rod = r#"<flexcomp name="line" type="direct" dim="1"
                         point=".02 .03 .04 .15 .05 .06 .24 .09 .05" radius=".008"
                         mass=".73" pos=".03 .02 -.01" euler="4 6 13">
                         <pin id="0"/>
                         <edge stiffness="64" damping=".21"/>
                         <contact contype="0" conaffinity="0"/>
                       </flexcomp>"#;
        let direct_replica = format!(
            r#"<mujoco><worldbody><replicate count="2" offset=".4 0 0">{rod}</replicate></worldbody></mujoco>"#
        );
        let native_error = library
            .load_bundle("replicate.xml", direct_replica.as_bytes(), &assets)
            .err()
            .expect("native MuJoCo requires a named parent body for flexcomp");
        assert!(
            native_error.contains("Parent body must have name"),
            "{native_error}"
        );
        let rust_error = Model::from_xml(&direct_replica, &assets)
            .err()
            .expect("a direct child of replicate has no named parent body");
        assert!(rust_error.contains("parent body must have"), "{rust_error}");

        for (frame_attrs, replicated) in [
            ("", false),
            (r#"scale="1.7" massscale=".5""#, false),
            (r#"scale="1.7 .85 1.3" scaling="geometry""#, false),
            (r#"massscale=".68""#, false),
            (r#"scale="1.3""#, true),
        ] {
            let (replicate, end_replicate) = if replicated {
                (
                    r#"<replicate count="2" offset=".55 0 0" euler="5 7 0" sep="-">"#,
                    "</replicate>",
                )
            } else {
                ("", "")
            };
            let attachment = if replicated {
                ""
            } else {
                r#"<frame pos="0 .5 .3"><attach frame="scaled" prefix="copy/"/></frame>"#
            };
            let xml = format!(
                r#"<mujoco>
                <option timestep=".0007" gravity=".1 .2 -1"/>
                <worldbody>
                  {replicate}
                  <body name="carrier" pos="0 -.03 .4" euler="-5 12 13">
                    <joint type="hinge" axis="0 1 0"/>
                    <geom size=".095" mass="1.7" contype="0" conaffinity="0"/>
                    <frame name="scaled" pos=".07 .05 .1" euler="11 4 -9" {frame_attrs}>
                      <geom name="marker" type="box" size=".025 .02 .035"
                            density="0" contype="0" conaffinity="0"/>
                      <frame pos="-.03 .01 .06" euler="5 -5 17">
                        {rod}
                        <flexcomp name="rigid" dim="2" count="2 2 1" spacing=".14 .1 .1"
                                  rigid="true" pos="0 0 .4"/>
                        <flexcomp name="soft" type="box" dim="3" dof="trilinear"
                                  count="2 2 2" spacing=".14 .1 .1" pos="0 0 .8">
                          <pin id="0"/>
                          <elasticity young="90" damping=".006"/>
                          <contact contype="0" conaffinity="0"/>
                        </flexcomp>
                      </frame>
                    </frame>
                  </body>
                  {end_replicate}
                  {attachment}
                </worldbody>
              </mujoco>"#
            );
            let native = library
                .load_bundle("scaled.xml", xml.as_bytes(), &assets)
                .unwrap_or_else(|error| panic!("{frame_attrs}: {error}"));
            let rust = Model::from_xml(&xml, &assets)
                .unwrap_or_else(|error| panic!("{frame_attrs}: {error}"));
            let bytes = rust.to_hermetic_mjb().unwrap();
            let native_from_rust = library.load_mjb(&bytes).unwrap();
            let rust_from_rust = Model::from_bytes("rust.mjb", &bytes, &assets).unwrap();
            let rust_from_native =
                Model::from_bytes("native.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                    .unwrap();
            let mut reference = native.make_data().unwrap();
            let mut source = rust.make_data().unwrap();
            let mut restored = rust_from_rust.make_data().unwrap();
            let mut imported = rust_from_native.make_data().unwrap();
            let mut exported = native_from_rust.make_data().unwrap();
            let initial: Vec<_> = (0..reference.qvel().len())
                .map(|i| (0.79 * i as f64).cos() * 0.16)
                .collect();
            for velocity in [
                reference.qvel_mut(),
                source.qvel_mut(),
                restored.qvel_mut(),
                imported.qvel_mut(),
                exported.qvel_mut(),
            ] {
                velocity.copy_from_slice(&initial);
            }
            for step in 0..8 {
                reference.step();
                source.step().unwrap();
                restored.step().unwrap();
                imported.step().unwrap();
                exported.step();
                for (path, positions, velocities) in [
                    (
                        "Rust MJB in native",
                        exported.flex_positions.as_slice(),
                        exported.qvel(),
                    ),
                    (
                        "native MJB in Rust",
                        imported.flex_positions(),
                        imported.qvel(),
                    ),
                    ("Rust XML", source.flex_positions(), source.qvel()),
                    ("Rust MJB", restored.flex_positions(), restored.qvel()),
                ] {
                    assert_eq!(
                        positions.len(),
                        reference.flex_positions.len(),
                        "{frame_attrs}"
                    );
                    for (i, (a, b)) in velocities.iter().zip(reference.qvel()).enumerate() {
                        assert!(
                            (a - b).abs() < 1e-9,
                            "{path} {frame_attrs} step {step} velocity {i}: {a} vs {b}"
                        );
                    }
                    for (actual, expected) in positions.iter().zip(&reference.flex_positions) {
                        assert!(
                            (actual - expected).norm() < 1e-10,
                            "{path} {frame_attrs} step {step}: {actual:?} vs {expected:?}"
                        );
                    }
                }
            }
            let scene = native.scene();
            for geoms in [
                rust.geoms(),
                rust_from_native.geoms(),
                rust_from_rust.geoms(),
            ] {
                assert_eq!(geoms.len(), scene.geoms.len());
                for (actual, expected) in geoms.iter().zip(&scene.geoms) {
                    compare(actual.size.as_slice(), expected.size.as_slice(), 1e-12);
                }
            }
            for flexes in [
                rust.flexes(),
                rust_from_native.flexes(),
                rust_from_rust.flexes(),
            ] {
                assert_eq!(flexes.len(), scene.flexes.len());
                for (actual, expected) in flexes.iter().zip(&scene.flexes) {
                    assert_eq!(actual.name, expected.name);
                    assert_eq!(actual.triangles, expected.triangles);
                    assert_eq!(actual.edges, expected.edges);
                }
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn procedural_flex_sources_and_mjbs_match_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        for (attributes, parameters) in [
            (
                r#"dim="1" count="4 1 1" type="grid" dof="full""#,
                r#"<pin range="0 1"/><edge equality="true" damping=".2" solref=".035 1.2"/>"#,
            ),
            (
                r#"dim="2" count="3 3 1" type="square" dof="2d""#,
                r#"<pin id="0 1"/><elasticity young="85" poisson=".27" thickness=".03" elastic2d="stretch"/>"#,
            ),
            (
                r#"dim="3" count="2 2 2" type="grid""#,
                r#"<pin gridrange="0 0 0 0 1 1"/><elasticity young="120" poisson=".26" damping=".02"/>"#,
            ),
            (
                r#"dim="1" type="direct" dof="radial" scale=".8 1.3 1"
                   point="0 0 0 .5 .5 0 .08 .03 0 .17 .05 0" element="0 2 2 3""#,
                r#"<edge stiffness="60" damping=".15"/>"#,
            ),
            (
                r#"dim="1" type="direct" scale=".8 1.3 1" radius=".005"
                   point="0 0 0 .08 .01 0 .17 .025 .01 .27 .055 .025""#,
                r#"<pin range="0 1"/><edge equality="true"/>
                   <elasticity young="1000" section="box" sectionsize=".006 .005"/>"#,
            ),
            (
                r#"dim="1" type="direct" scale=".9 1.2 1"
                   point="0 0 0 .11 .03 .02" element="""#,
                r#"<pin id="0"/><edge stiffness="45" damping=".1"/>"#,
            ),
            (
                r#"dim="1" type="circle" count="6 1 1""#,
                r#"<pin id="1"/><edge stiffness="40" damping=".13"/>"#,
            ),
            (
                r#"dim="1" count="6 1 1" radius=".005""#,
                r#"<pin range="0 1"/><edge equality="true"/>
                   <elasticity young="1200" section="box" sectionsize=".006 .005"/>"#,
            ),
            (r#"type="disc" count="4 3 1" rigid="true""#, ""),
        ] {
            let xml = format!(
                r#"<mujoco>
                  <option timestep=".0007" gravity=".1 -.3 -1" tolerance="1e-13"/>
                  <default><equality solref=".073 .99" solimp=".71 .8 .021"/></default>
                  <worldbody>
                    <body name="carrier" pos=".2 .3 .4">
                      <joint name="carrier" type="hinge" axis=".1 0 1"/>
                      <geom size=".12" mass="1.3" contype="0" conaffinity="0"/>
                      <frame pos=".025 -.02 .04" euler="7 11 19">
                        <flexcomp name="flex" {attributes} spacing=".12 .11 .1" mass=".73"
                                  inertiabox=".008" pos=".02 .03 -.01" euler="4 17 -8">
                          <contact contype="0" conaffinity="0"/>
                          {parameters}
                        </flexcomp>
                      </frame>
                    </body>
                  </worldbody>
                </mujoco>"#
            );
            let mut bundle = assets.clone();
            let xml = if attributes.contains(r#"type="square""#) {
                bundle.insert("module.xml".into(), xml.into_bytes());
                r#"<mujoco>
                  <option timestep=".0007" gravity=".1 -.3 -1" tolerance="1e-13"/>
                  <asset><model name="part" file="module.xml"/></asset>
                  <worldbody>
                    <frame pos="-.04 .01 .03" euler="-8 15 4">
                      <attach model="part" body="carrier" prefix="part_"/>
                    </frame>
                  </worldbody>
                </mujoco>"#
                    .into()
            } else {
                xml
            };
            let native_model = library
                .load_bundle("flex.xml", xml.as_bytes(), &bundle)
                .unwrap();
            let rust_model = Model::from_xml(&xml, &bundle).unwrap();
            let bytes = rust_model.to_hermetic_mjb().unwrap();
            let rust_reload = Model::from_bytes("flex.mjb", &bytes, &assets).unwrap();
            let native_reload = library.load_mjb(&bytes).unwrap();
            let native_bytes = native_model.to_hermetic_mjb().unwrap();
            let rust_from_native = Model::from_bytes("native.mjb", &native_bytes, &assets).unwrap();
            let expected = &native_model.scene().flexes[0];
            for flex in [
                rust_model.flexes(),
                rust_reload.flexes(),
                rust_from_native.flexes(),
                &native_reload.scene().flexes,
            ] {
                assert_eq!(flex[0].edges, expected.edges, "{attributes}");
                assert_eq!(flex[0].triangles, expected.triangles, "{attributes}");
            }
            let mut wanted = native_model.make_data().unwrap();
            let mut exported = native_reload.make_data().unwrap();
            let mut source = rust_model.make_data().unwrap();
            let mut reloaded = rust_reload.make_data().unwrap();
            let mut imported = rust_from_native.make_data().unwrap();
            let qpos: Vec<_> = (0..wanted.qpos().len())
                .map(|i| (0.71 * i as f64).sin() * 0.018)
                .collect();
            let qvel: Vec<_> = (0..wanted.qvel().len())
                .map(|i| (0.31 * i as f64).cos() * 0.16)
                .collect();
            for target in [
                source.qpos_mut(),
                reloaded.qpos_mut(),
                imported.qpos_mut(),
                wanted.qpos_mut(),
                exported.qpos_mut(),
            ] {
                target.copy_from_slice(&qpos);
            }
            for target in [
                source.qvel_mut(),
                reloaded.qvel_mut(),
                imported.qvel_mut(),
                wanted.qvel_mut(),
                exported.qvel_mut(),
            ] {
                target.copy_from_slice(&qvel);
            }
            for step in 0..10 {
                source.step().unwrap();
                reloaded.step().unwrap();
                imported.step().unwrap();
                wanted.step();
                exported.step();
                let compare = |what, actual: &[f64], expected: &[f64], tolerance| {
                    assert_eq!(actual.len(), expected.len(), "{attributes} {what}");
                    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                        assert!(
                            (a - b).abs() <= tolerance,
                            "{attributes} step {step} {what} {i}: {a} vs {b}"
                        );
                    }
                };
                for actual in [
                    source.qvel(),
                    reloaded.qvel(),
                    imported.qvel(),
                    exported.qvel(),
                ] {
                    compare("qvel", actual, wanted.qvel(), 2e-8);
                }
                for actual in [
                    source.flex_positions(),
                    reloaded.flex_positions(),
                    imported.flex_positions(),
                    &exported.flex_positions,
                ] {
                    assert_eq!(actual.len(), wanted.flex_positions.len());
                    for (a, b) in actual.iter().zip(&wanted.flex_positions) {
                        compare("vertex", a.as_slice(), b.as_slice(), 2e-9);
                    }
                }
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn interpolated_flex_sources_and_mjbs_match_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        for (dof, material, pin, integrator, contact, cut) in [
            (
                "trilinear",
                r#"yield=".012" damping=".012""#,
                r#"<pin id="0"/>"#,
                "discrete",
                false,
                false,
            ),
            (
                "quadratic",
                r#"damping=".012""#,
                r#"<pin grid="0 0 2"/>"#,
                "Euler",
                true,
                false,
            ),
            (
                "trilinear",
                r#"elastic2d="stretch" thickness=".032""#,
                "",
                "Euler",
                false,
                false,
            ),
            (
                "quadratic",
                r#"elastic2d="both" thickness=".032" yield=".014""#,
                r#"<pin gridrange="0 0 0 0 1 1"/>"#,
                "discrete",
                false,
                false,
            ),
            (
                "trilinear",
                r#"elastic2d="bend" thickness=".12""#,
                "",
                "Euler",
                false,
                false,
            ),
            (
                "trilinear",
                r#"damping=".012" yield=".017""#,
                r#"<pin id="0 2"/>"#,
                "discrete",
                false,
                true,
            ),
            (
                "quadratic",
                r#"damping=".012""#,
                r#"<pin grid="0 0 2"/>"#,
                "Euler",
                true,
                true,
            ),
        ] {
            let orientation = if cut && dof == "trilinear" {
                r#"euler="0 0 43""#
            } else if cut || material.contains("elastic2d") {
                r#"euler="6 11 -3""#
            } else {
                ""
            };
            let (spacing, cells) = if cut && dof == "trilinear" {
                (".32 .058 .09", "3 3 1")
            } else {
                (".12 .10 .09", "2 1 1")
            };
            let (ground, masks) = if contact {
                (
                    r#"<geom type="plane" pos="0 0 .097" size="2 2 .1" condim="1"/>"#,
                    r#"selfcollide="none" condim="1""#,
                )
            } else {
                ("", r#"contype="0" conaffinity="0""#)
            };
            let xml = format!(
                r#"<mujoco>
                    <option timestep=".001" gravity=".1 -.2 -.7" tolerance="1e-13" integrator="{integrator}"/>
                    <worldbody>
                      {ground}
                      <body name="base" pos=".1 -.04 .08" euler="3 -6 9">
                        <flexcomp name="flex" type="grid" dim="3" count="3 3 3" spacing="{spacing}"
                                  dof="{dof}" cellcount="{cells}" radius=".016" mass="1.5" pos=".02 -.03 .119" {orientation}>
                          <contact {masks}/>
                          <elasticity young="1230" poisson=".27" {material}/>
                          {pin}
                        </flexcomp>
                      </body>
                    </worldbody>
                  </mujoco>"#
            );
            let upstream = library
                .load_bundle("grid.xml", xml.as_bytes(), &assets)
                .unwrap();
            let model = Model::from_xml(&xml, &assets).unwrap();
            let bytes = model.to_hermetic_mjb().unwrap();
            let rust_roundtrip = Model::from_bytes("grid.mjb", &bytes, &assets).unwrap();
            let native_roundtrip = library.load_mjb(&bytes).unwrap();
            let from_native = Model::from_bytes(
                "native-grid.mjb",
                &upstream.to_hermetic_mjb().unwrap(),
                &assets,
            )
            .unwrap();
            let mut reference = upstream.make_data().unwrap();
            let mut exported = native_roundtrip.make_data().unwrap();
            let mut source = model.make_data().unwrap();
            let mut imported = from_native.make_data().unwrap();
            let mut restored = rust_roundtrip.make_data().unwrap();
            let qpos: Vec<_> = (0..reference.qpos().len())
                .map(|i| (i as f64 * 0.79).sin() * 0.024)
                .collect();
            let qvel: Vec<_> = (0..reference.qvel().len())
                .map(|i| (i as f64 * 1.23).cos() * 0.13)
                .collect();
            for data in [&mut source, &mut imported, &mut restored] {
                data.qpos_mut().copy_from_slice(&qpos);
                data.qvel_mut().copy_from_slice(&qvel);
            }
            for data in [&mut reference, &mut exported] {
                data.qpos_mut().copy_from_slice(&qpos);
                data.qvel_mut().copy_from_slice(&qvel);
            }
            for step in 0..10 {
                source.step().unwrap();
                imported.step().unwrap();
                restored.step().unwrap();
                exported.step();
                reference.step();
                if contact && step == 0 {
                    assert!(
                        reference
                            .flex_positions
                            .iter()
                            .any(|vertex| vertex.z < 0.113)
                    );
                }
                let check = |name, field, values: &[f64], expected: &[f64], tolerance| {
                    assert_eq!(values.len(), expected.len());
                    for (i, (&a, &b)) in values.iter().zip(expected).enumerate() {
                        assert!(
                            (a - b).abs() <= tolerance,
                            "{dof} {material} cut={cut} step {step} {name} {field} {i}: {a} vs {b}"
                        );
                    }
                };
                for (name, positions, velocity, plastic, vertices) in [
                    (
                        "source",
                        source.qpos(),
                        source.qvel(),
                        source.state(State::Plastic),
                        source.flex_positions(),
                    ),
                    (
                        "imported",
                        imported.qpos(),
                        imported.qvel(),
                        imported.state(State::Plastic),
                        imported.flex_positions(),
                    ),
                    (
                        "restored",
                        restored.qpos(),
                        restored.qvel(),
                        restored.state(State::Plastic),
                        restored.flex_positions(),
                    ),
                    (
                        "exported",
                        exported.qpos(),
                        exported.qvel(),
                        exported.state(State::Plastic),
                        exported.flex_positions.as_slice(),
                    ),
                ] {
                    check(name, "qpos", positions, reference.qpos(), 2e-9);
                    check(name, "qvel", velocity, reference.qvel(), 2e-8);
                    check(
                        name,
                        "plastic",
                        &plastic,
                        &reference.state(State::Plastic),
                        2e-9,
                    );
                    assert_eq!(vertices.len(), reference.flex_positions.len());
                    for (point, expected) in vertices.iter().zip(&reference.flex_positions) {
                        check(name, "vertex", point.as_slice(), expected.as_slice(), 2e-9);
                    }
                }
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn obj_polylines_drive_flex_components_and_transfer_through_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let obj = b"v 0 0 0\nv .2 .04 .02\nv .39 .1 .04\nv .59 .02 .06\nv .78 .09 .03\nv 1.2 .5 .18\ng discarded\nl 1 6\ng cord\nl 1 2 3\nl -4 -3 -2\no ignored\nl 1 6\n";
        let xml = r#"<mujoco>
            <option timestep=".002" gravity=".15 -.2 -1"/>
            <worldbody><flexcomp name="cord" type="mesh" file="cord.obj" dim="1" mass=".9">
                <pin id="0"/>
                <edge stiffness="25" damping=".03"/>
                <contact contype="0" conaffinity="0"/>
            </flexcomp></worldbody>
        </mujoco>"#;
        let assets = Assets::from([("cord.obj".into(), obj.to_vec())]);
        let library = crate::native::Library::open_installed().unwrap();
        let native = library
            .load_bundle("cord.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let import = Model::from_bytes(
            "native.mjb",
            &native.to_hermetic_mjb().unwrap(),
            &Assets::new(),
        )
        .unwrap();
        let export = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
        assert_eq!(rust.flexes()[0].edges, [[0, 1], [1, 2], [2, 3], [3, 4]]);
        assert_eq!(rust.flexes()[0].edges, native.scene().flexes[0].edges);
        assert_eq!(rust.flexes()[0].edges, import.flexes()[0].edges);
        let mut native = native.make_data().unwrap();
        let mut export = export.make_data().unwrap();
        let mut rust = [rust, import].map(|model| model.make_data().unwrap());
        let mut applied = vec![0.; native.qvel().len()];
        for i in 0..20 {
            applied[0] = (f64::from(i) * 0.2).sin();
            for data in [&mut native, &mut export] {
                data.set_state(State::AppliedForce, &applied).unwrap();
                data.step();
            }
            compare(export.qpos(), native.qpos(), 1e-10);
            for data in &mut rust {
                data.set_state(State::AppliedForce, &applied).unwrap();
                data.step().unwrap();
                compare(data.qpos(), native.qpos(), 1e-10);
                compare(data.qvel(), native.qvel(), 1e-9);
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn obj_and_stl_flex_components_match_native_through_hermetic_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let vertices = [
            [0., 0., 0.],
            [0.30, 0., 0.02],
            [0.02, 0.24, 0.01],
            [0.03, 0.04, 0.22],
        ];
        let faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        let mut obj = String::new();
        for [x, y, z] in vertices {
            obj.push_str(&format!("v {x} {y} {z}\n"));
        }
        for [a, b, c] in faces {
            obj.push_str(&format!("f {} {} {}\n", a + 1, b + 1, c + 1));
        }
        let mut stl = vec![0; 80];
        stl.extend(4_u32.to_le_bytes());
        for face in faces {
            stl.extend([0; 12]);
            for index in face {
                for coordinate in vertices[index] {
                    stl.extend(f32::to_le_bytes(coordinate as f32));
                }
            }
            stl.extend([0; 2]);
        }

        for (format, dimension, dof, named) in [
            ("obj", 2, "full", false),
            ("stl", 2, "quadratic", false),
            ("obj", 3, "quadratic", false),
            ("stl", 3, "trilinear", false),
            ("obj", 3, "trilinear", true),
            ("stl", 2, "full", true),
        ] {
            let file = format!("flex.{format}");
            let (asset, geometry) = if named {
                (
                    format!(
                        r#"<asset><mesh name="source" file="{file}" scale="1 .9 1.1" refpos=".01 -.02 .02"/></asset>"#
                    ),
                    r#"mesh="source""#.to_owned(),
                )
            } else {
                (String::new(), format!(r#"type="mesh" file="{file}""#))
            };
            let elasticity = if dimension == 2 {
                r#"<elasticity elastic2d="stretch" young="280" thickness=".024" poisson=".23"/>"#
            } else {
                r#"<elasticity young="310" poisson=".26" damping=".01"/>"#
            };
            let xml = format!(
                r#"<mujoco>
                  <compiler meshdir="meshes"/>
                  <option timestep=".0008" gravity=".1 -.2 -.7" tolerance="1e-13"/>
                  {asset}
                  <worldbody>
                    <flexcomp name="flex" {geometry} dim="{dimension}" origin=".07 .06 .06"
                              dof="{dof}" cellcount="2 1 1" mass=".82" scale="1.02 .98 1.12" pos=".01 -.03 .13">
                      <pin id="0"/>
                      <contact contype="0" conaffinity="0"/>
                      {elasticity}
                    </flexcomp>
                  </worldbody>
                </mujoco>"#
            );
            let assets = Assets::from([(
                format!("robot/meshes/{file}"),
                if format == "obj" {
                    obj.as_bytes().to_vec()
                } else {
                    stl.clone()
                },
            )]);
            let entry = "robot/model.xml";
            let native_model = library.load_bundle(entry, xml.as_bytes(), &assets).unwrap();
            let source = Model::from_bytes(entry, xml.as_bytes(), &assets).unwrap();
            let bytes = source.to_hermetic_mjb().unwrap();
            drop(assets);
            let expected = &native_model.scene().flexes[0];
            assert_eq!(
                source.flexes()[0].edges,
                expected.edges,
                "{format} {dimension} {dof} {named}"
            );
            assert_eq!(source.flexes()[0].triangles, expected.triangles);
            let restored_model = Model::from_bytes("flex.mjb", &bytes, &Assets::new()).unwrap();
            let mut upstream = native_model.make_data().unwrap();
            let mut native_mjb = library.load_mjb(&bytes).unwrap().make_data().unwrap();
            let mut rust = source.make_data().unwrap();
            let mut restored = restored_model.make_data().unwrap();
            let qpos: Vec<_> = (0..upstream.qpos().len())
                .map(|i| (0.61 * i as f64).sin() * 0.007)
                .collect();
            for target in [
                rust.qpos_mut(),
                restored.qpos_mut(),
                upstream.qpos_mut(),
                native_mjb.qpos_mut(),
            ] {
                target.copy_from_slice(&qpos);
            }
            for step in 0..6 {
                upstream.step();
                native_mjb.step();
                rust.step().unwrap();
                restored.step().unwrap();
                for actual in [rust.qvel(), restored.qvel(), native_mjb.qvel()] {
                    for (&a, &b) in actual.iter().zip(upstream.qvel()) {
                        assert!(
                            (a - b).abs() < 2e-8,
                            "{format} {dimension} {dof} {named} step {step}: {a} vs {b}"
                        );
                    }
                }
                for actual in [
                    rust.flex_positions(),
                    restored.flex_positions(),
                    &native_mjb.flex_positions,
                ] {
                    assert_eq!(actual.len(), upstream.flex_positions.len());
                    for (a, b) in actual.iter().zip(&upstream.flex_positions) {
                        assert!(
                            (a - b).norm() < 2e-8,
                            "{format} {dimension} {dof} {named} step {step}: {a:?} vs {b:?}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn procedural_box_shapes_match_native_geometry_and_dynamics() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        for (kind, dimension, dof) in [
            ("box", 2, "full"),
            ("cylinder", 2, "full"),
            ("ellipsoid", 2, "full"),
            ("box", 3, "radial"),
            ("cylinder", 3, "full"),
            ("ellipsoid", 3, "full"),
            ("box", 3, "trilinear"),
            ("cylinder", 3, "trilinear"),
            ("ellipsoid", 3, "quadratic"),
            ("ellipsoid", 2, "quadratic"),
            ("box", 1, "full"),
        ] {
            let elasticity = match dimension {
                2 => r#"<elasticity elastic2d="stretch" young="150" thickness=".014"/>"#,
                3 => r#"<elasticity young="150" poisson=".24" damping=".004"/>"#,
                _ => "",
            };
            let case = format!("{kind} dim={dimension} dof={dof}");
            let xml = format!(
                r#"<mujoco>
                  <option timestep=".0006" gravity=".2 -.1 -.7" tolerance="1e-13"/>
                  <asset>
                    <texture name="checks" type="2d" builtin="checker" width="8" height="8"/>
                    <material name="m" texture="checks"/>
                  </asset>
                  <worldbody>
                    <flexcomp name="sample" type="{kind}" dim="{dimension}" dof="{dof}"
                              count="3 4 3" cellcount="2 1 1" spacing=".07 .05 .08"
                              mass=".7" material="m" scale="1.1 .9 1.2" radius=".003"
                              pos=".02 -.03 .5" euler="12 -19 7">
                      <pin id="0"/>
                      <contact contype="0" conaffinity="0"/>
                      {elasticity}
                    </flexcomp>
                  </worldbody>
                </mujoco>"#
            );
            let model = Model::from_xml(&xml, &Assets::new())
                .unwrap_or_else(|error| panic!("{case}: {error}"));
            let native = library
                .load_bundle("model.xml", xml.as_bytes(), &Assets::new())
                .unwrap_or_else(|error| panic!("{case}: {error}"));
            let bytes = model.to_hermetic_mjb().unwrap();
            let rust_from_rust = Model::from_bytes("rust.mjb", &bytes, &Assets::new()).unwrap();
            let native_from_rust = library.load_mjb(&bytes).unwrap();
            let rust_from_native = Model::from_bytes(
                "native.mjb",
                &native.to_hermetic_mjb().unwrap(),
                &Assets::new(),
            )
            .unwrap();
            let expected = &native.scene().flexes[0];
            for actual in [
                &model.flexes()[0],
                &rust_from_rust.flexes()[0],
                &rust_from_native.flexes()[0],
                &native_from_rust.scene().flexes[0],
            ] {
                assert_eq!(actual.edges, expected.edges, "{case}");
                assert_eq!(actual.triangles, expected.triangles, "{case}");
                assert_eq!(
                    actual.triangle_texcoords, expected.triangle_texcoords,
                    "{case}"
                );
            }
            let mut expected = native.make_data().unwrap();
            let mut source = model.make_data().unwrap();
            let mut restored = rust_from_rust.make_data().unwrap();
            let mut from_native = rust_from_native.make_data().unwrap();
            let mut native_mjb = native_from_rust.make_data().unwrap();
            let initial: Vec<_> = (0..expected.qpos().len())
                .map(|i| (i as f64 * 0.63).sin() * 0.001)
                .collect();
            for qpos in [
                expected.qpos_mut(),
                source.qpos_mut(),
                restored.qpos_mut(),
                from_native.qpos_mut(),
                native_mjb.qpos_mut(),
            ] {
                assert_eq!(qpos.len(), initial.len(), "{case}");
                qpos.copy_from_slice(&initial);
            }
            for step in 0..4 {
                expected.step();
                source.step().unwrap();
                restored.step().unwrap();
                from_native.step().unwrap();
                native_mjb.step();
                for (positions, velocities) in [
                    (source.flex_positions(), source.qvel()),
                    (restored.flex_positions(), restored.qvel()),
                    (from_native.flex_positions(), from_native.qvel()),
                    (&native_mjb.flex_positions, native_mjb.qvel()),
                ] {
                    assert_eq!(positions.len(), expected.flex_positions.len(), "{case}");
                    for (a, b) in positions.iter().zip(&expected.flex_positions) {
                        assert!((a - b).norm() < 2e-9, "{case} step {step}: {a:?} vs {b:?}");
                    }
                    assert_eq!(velocities.len(), expected.qvel().len(), "{case}");
                    for (a, b) in velocities.iter().zip(expected.qvel()) {
                        assert!((a - b).abs() < 2e-8, "{case} step {step}: {a} vs {b}");
                    }
                }
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn flex_texture_coordinates_match_native_through_hermetic_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let xml = br#"<mujoco>
          <compiler passthrough="textures"/>
          <asset>
            <texture name="checks" type="2d" file="checks.png"/>
            <material name="m" texture="checks"/>
          </asset>
          <worldbody>
            <flexcomp name="seam" type="mesh" file="seam.obj" dim="2" rigid="true" material="m"/>
            <flexcomp name="plain" type="grid" count="2 2 1" dim="2" rigid="true" pos="0 0 1"/>
            <flexcomp name="grid" type="grid" count="2 2 1" dim="2" rigid="true" pos="0 0 2" material="m"/>
            <flexcomp name="volume" type="mesh" file="tetra.obj" dim="3" origin=".05 .05 .05"
                      rigid="true" pos="0 0 5" material="m"/>
          </worldbody>
          <deformable>
            <flex name="explicit" dim="2" body="world" material="m"
                  vertex="0 0 3 .3 0 3 0 .25 3" element="0 1 2" texcoord=".1 .2 .6 .25 .2 .8"/>
            <flex name="tetrahedron" dim="3" body="world" material="m"
                  vertex="0 0 4 .3 0 4 0 .25 4 0 0 4.25" element="0 2 1 3"
                  texcoord=".1 .2 .6 .25 .2 .8 .4 .5"/>
          </deformable>
        </mujoco>"#;
        let obj = b"v 0 0 0\nv .3 0 .01\nv 0 .25 -.012\nv .3 .25 .022\n\
                    vt .2 .12\nvt .83 .14\nvt .1 .93\nvt .9 .93\nvt .4 .41\n\
                    f 1/1 2/2 3/3\nf 2/5 4/4 3/3\n";
        let entry = "robot/model.xml";
        let tetra = b"v 0 0 0\nv .3 0 .02\nv .02 .24 .01\nv .03 .04 .22\n\
                      vt .2 .12\nvt .83 .14\nvt .1 .93\nvt .9 .93\nvt .4 .41\n\
                      f 1/1 3/3 2/2\nf 1/1 2/5 4/4\nf 1/1 4/4 3/3\nf 2/2 3/3 4/4\n";
        let pixels = [27, 50, 168, 230, 214, 190, 210, 196, 240, 40, 91, 127];
        let mut png = Vec::new();
        let mut encoder = png::Encoder::new(&mut png, 2, 2);
        encoder.set_color(png::ColorType::Rgb);
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&pixels)
            .unwrap();
        let assets = Assets::from([
            ("robot/seam.obj".into(), obj.to_vec()),
            ("robot/tetra.obj".into(), tetra.to_vec()),
            ("robot/checks.png".into(), png),
        ]);
        let native = library.load_bundle(entry, xml, &assets).unwrap();
        let rust = Model::from_bytes(entry, xml, &assets).unwrap();
        let rust_bytes = rust.to_hermetic_mjb().unwrap();
        let native_bytes = native.to_hermetic_mjb().unwrap();
        drop(assets);

        let rust_from_rust = Model::from_bytes("rust.mjb", &rust_bytes, &Assets::new()).unwrap();
        let rust_from_native =
            Model::from_bytes("native.mjb", &native_bytes, &Assets::new()).unwrap();
        let native_from_rust = library.load_mjb(&rust_bytes).unwrap();
        for textures in [
            rust.textures(),
            rust_from_rust.textures(),
            rust_from_native.textures(),
            &native.scene().textures,
            &native_from_rust.scene().textures,
        ] {
            assert_eq!(textures.len(), 1);
            assert_eq!(textures[0].pixels(), pixels);
        }
        let expected = &native.scene().flexes;
        let seam = expected.iter().find(|flex| flex.name == "seam").unwrap();
        assert_eq!(seam.triangle_texcoords[0][1], [0.83, 1. - 0.14]);
        assert_eq!(seam.triangle_texcoords[1][0], [0.4, 1. - 0.41]);
        let plain = expected.iter().find(|flex| flex.name == "plain").unwrap();
        assert!(plain.triangle_texcoords.is_empty());
        for actual in [
            rust.flexes(),
            rust_from_rust.flexes(),
            rust_from_native.flexes(),
            &native_from_rust.scene().flexes,
        ] {
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(expected) {
                assert_eq!(actual.name, expected.name);
                assert_eq!(actual.triangles, expected.triangles, "{}", actual.name);
                assert_eq!(
                    actual.triangle_texcoords, expected.triangle_texcoords,
                    "{}",
                    actual.name
                );
                assert_eq!(actual.material, expected.material, "{}", actual.name);
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn gmsh_flex_assets_match_native_without_source_files_after_mjb_export() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let vertices = [
            [0., 0., 0.],
            [0.28, 0.01, 0.02],
            [0.02, 0.21, 0.01],
            [0.05, 0.03, 0.25],
        ];
        for (version, binary, dimension, width) in [
            ("2.2", false, 3_u32, 4),
            ("2.2", false, 3, 8),
            ("2.2", true, 3, 4),
            ("2.2", true, 3, 16),
            ("2.2", true, 3, 8),
            ("4.1", false, 3, 8),
            ("4.1", false, 3, 16),
            ("4.1", true, 3, 4),
            ("4.1", true, 3, 16),
            ("4.1", true, 3, 8),
            ("2.2", false, 2, 4),
            ("2.2", false, 2, 8),
            ("2.2", true, 2, 4),
            ("2.2", true, 2, 8),
            ("4.1", false, 2, 8),
            ("4.1", true, 2, 4),
            ("4.1", true, 2, 8),
        ] {
            let count = dimension + 1;
            let kind = if dimension == 3 { 4_u32 } else { 2 };
            let mut mesh = format!("$MeshFormat\n{version} {} {width}\n", u8::from(binary)).into_bytes();
            if binary {
                mesh.extend(1_u32.to_le_bytes());
                mesh.push(b'\n');
            }
            mesh.extend(b"$EndMeshFormat\n$Nodes\n");
            if version == "2.2" {
                mesh.extend(format!("{count}\n").as_bytes());
                for tag in (1..=count).rev() {
                    let point: [f64; 3] = vertices[tag as usize - 1];
                    if binary {
                        mesh.extend(tag.to_le_bytes());
                        for value in point {
                            mesh.extend(value.to_le_bytes());
                        }
                    } else {
                        let [x, y, z] = point;
                        mesh.extend(format!("{tag} {x} {y} {z}\n").as_bytes());
                    }
                }
            } else if binary {
                for value in [1_u64, count.into(), 1, count.into()] {
                    mesh.extend(value.to_le_bytes());
                }
                for value in [dimension, 1, 0] {
                    mesh.extend(value.to_le_bytes());
                }
                mesh.extend(u64::from(count).to_le_bytes());
                for tag in 1..=u64::from(count) {
                    mesh.extend(tag.to_le_bytes());
                }
                for &[x, y, z] in &vertices[..count as usize] {
                    for value in [x, y, z] {
                        mesh.extend(f64::to_le_bytes(value));
                    }
                }
            } else {
                mesh.extend(format!("1 {count} 1 {count}\n{dimension} 1 0 {count}\n").as_bytes());
                for tag in 1..=count {
                    mesh.extend(format!("{tag}\n").as_bytes());
                }
                for [x, y, z] in &vertices[..count as usize] {
                    mesh.extend(format!("{x} {y} {z}\n").as_bytes());
                }
            }
            if binary {
                mesh.push(b'\n');
                if version == "2.2" {
                    // MuJoCo's 2.2 binary decoder requires a separator byte
                    // in addition to the newline before the end markers.
                    mesh.push(b'\n');
                }
            }
            mesh.extend(b"$EndNodes\n$Elements\n");
            match (version, binary) {
                ("2.2", false) => mesh.extend(format!("1\n1 {kind} 2 7 4").as_bytes()),
                ("2.2", true) => {
                    mesh.extend(b"1\n");
                    for value in [kind, 1, 2, 1, 7, 4] {
                        mesh.extend(value.to_le_bytes());
                    }
                }
                (_, false) => mesh.extend(format!("1 1 1 1\n{dimension} 1 {kind} 1\n1").as_bytes()),
                (_, true) => {
                    for value in [1_u64; 4] {
                        mesh.extend(value.to_le_bytes());
                    }
                    for value in [dimension, 1, kind] {
                        mesh.extend(value.to_le_bytes());
                    }
                    for value in [1_u64; 2] {
                        mesh.extend(value.to_le_bytes());
                    }
                }
            }
            for tag in 1..=count {
                match (version, binary) {
                    (_, false) => mesh.extend(format!(" {tag}").as_bytes()),
                    ("2.2", true) => mesh.extend(tag.to_le_bytes()),
                    (_, true) => mesh.extend(u64::from(tag).to_le_bytes()),
                }
            }
            if binary && version == "2.2" {
                mesh.push(b'\n');
            }
            mesh.extend(b"\n$EndElements\n");

            let shell = dimension == 2 && version == "4.1" && binary;
            let mechanics = if dimension == 3 || shell {
                r#"dof="quadratic" cellcount="2 1 1""#
            } else {
                r#"dof="full""#
            };
            let pin = if shell {
                r#"<pin grid="0 0"/>"#
            } else {
                r#"<pin id="0"/>"#
            };
            let elasticity = if dimension == 3 {
                r#"<elasticity young="300" poisson=".26" damping=".01"/>"#
            } else {
                r#"<elasticity young="300" elastic2d="stretch" thickness=".012" poisson=".26"/>"#
            };
            let xml = format!(
                r#"<mujoco>
                  <compiler meshdir="meshes" strippath="true"/>
                  <option timestep=".0008" gravity=".1 -.2 -.6"/>
                  <worldbody>
                    <flexcomp name="flex" type="gmsh" file="authoring/share.msh" {mechanics} pos=".1 -.03 .2">
                      <contact contype="0" conaffinity="0"/>
                      {pin}
                      {elasticity}
                    </flexcomp>
                  </worldbody>
                </mujoco>"#
            );
            let (entry, mesh_path) = if binary && version == "4.1" {
                ("robot/model.xml", "robot/meshes/share.msh")
            } else {
                ("robot.xml", "meshes/share.msh")
            };
            let assets = Assets::from([(mesh_path.into(), mesh)]);
            let reference = library
                .load_bundle(entry, xml.as_bytes(), &assets)
                .unwrap_or_else(|error| {
                    panic!("Gmsh {version} binary={binary} dim={dimension}: {error}")
                });
            let source = Model::from_bytes(entry, xml.as_bytes(), &assets).unwrap();
            let exported = source.to_hermetic_mjb().unwrap();
            drop(assets);
            let from_mjb = Model::from_bytes("flex.mjb", &exported, &Assets::new()).unwrap();
            assert_eq!(source.flexes()[0].dimension, dimension);
            assert_eq!(source.flexes()[0].edges, reference.scene().flexes[0].edges);
            let mut rust = source.make_data().unwrap();
            let mut restored = from_mjb.make_data().unwrap();
            let mut native = reference.make_data().unwrap();
            let mut native_mjb = library.load_mjb(&exported).unwrap().make_data().unwrap();
            let qpos: Vec<_> = (0..native.qpos().len())
                .map(|i| (0.69 * i as f64).sin() * 0.009)
                .collect();
            for target in [
                rust.qpos_mut(),
                restored.qpos_mut(),
                native.qpos_mut(),
                native_mjb.qpos_mut(),
            ] {
                target.copy_from_slice(&qpos);
            }
            for _ in 0..4 {
                rust.step().unwrap();
                restored.step().unwrap();
                native.step();
                native_mjb.step();
                for actual in [rust.qvel(), restored.qvel(), native_mjb.qvel()] {
                    assert_eq!(actual.len(), native.qvel().len());
                    for (&a, &b) in actual.iter().zip(native.qvel()) {
                        assert!(
                            (a - b).abs() < 2e-8,
                            "Gmsh {version} binary={binary} dim={dimension}: {a} vs {b}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn interpolated_direct_tetrahedra_match_native_and_roundtrip() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        for (dof, cellcount, points, topology, physics, integrator) in [
            (
                "trilinear",
                "3 2 2",
                "0 .01 .02  .31 -.04 .08  -.01 .22 .05  .57 .035 .19  .04 .03 .28  .33 .22 .21",
                "0 1 2 4  1 2 4 5",
                r#"<elasticity young="340" poisson=".28" damping=".011" yield=".015"/>"#,
                "discrete",
            ),
            (
                "quadratic",
                "2 2 1",
                "0 0 0  .17 .01 0  0 .15 .026  .026 .009 .20
                 .35 .18 .055  .53 .17 .07  .32 .33 .04  .38 .18 .23",
                "0 1 2 3  4 5 6 7",
                r#"<edge equality="strain" solref=".026 .9"/>"#,
                "Euler",
            ),
        ] {
            let xml = format!(
                r#"<mujoco>
                  <option timestep=".0007" gravity=".05 -.12 -.65" integrator="{integrator}"
                          tolerance="1e-13"/>
                  <worldbody>
                    <flexcomp name="mesh" type="direct" dim="3" dof="{dof}" cellcount="{cellcount}"
                              point="{points}" element="{topology}" mass=".81" inertiabox=".007"
                              pos=".01 -.02 .17" euler="5 -9 11" scale="1 .91 1.13">
                      <pin grid="0 0 0"/>
                      <contact contype="0" conaffinity="0"/>
                      {physics}
                    </flexcomp>
                  </worldbody>
                </mujoco>"#
            );
            let upstream = library
                .load_bundle("direct.xml", xml.as_bytes(), &assets)
                .unwrap();
            let reference_mjb = upstream.to_hermetic_mjb().unwrap();
            let imported = Model::from_bytes("reference.mjb", &reference_mjb, &assets).unwrap();
            let source = Model::from_xml(&xml, &assets).unwrap();
            let mjb = source.to_hermetic_mjb().unwrap();
            let reloaded = Model::from_bytes("direct.mjb", &mjb, &assets).unwrap();
            let exported = library.load_mjb(&mjb).unwrap();
            assert_eq!(source.flexes()[0].vertices, imported.flexes()[0].vertices);
            assert_eq!(source.flexes()[0].triangles, imported.flexes()[0].triangles);
            assert_eq!(
                source.inner.bodies.len(),
                imported.inner.bodies.len(),
                "{dof}"
            );
            for (actual, expected) in source.inner.bodies.iter().zip(&imported.inner.bodies) {
                assert_eq!(actual.name, expected.name);
                assert!(
                    (actual.inertia.mass - expected.inertia.mass).abs() < 1e-11,
                    "{dof} {}: {} vs {}",
                    actual.name,
                    actual.inertia.mass,
                    expected.inertia.mass
                );
            }
            let mut reference = upstream.make_data().unwrap();
            let mut native_roundtrip = exported.make_data().unwrap();
            let mut source = source.make_data().unwrap();
            let mut reloaded = reloaded.make_data().unwrap();
            let qpos: Vec<_> = (0..reference.qpos().len())
                .map(|i| (0.67 * i as f64).sin() * 0.008)
                .collect();
            let qvel: Vec<_> = (0..reference.qvel().len())
                .map(|i| (1.2 * i as f64).cos() * 0.07)
                .collect();
            for target in [
                reference.qpos_mut(),
                native_roundtrip.qpos_mut(),
                source.qpos_mut(),
                reloaded.qpos_mut(),
            ] {
                target.copy_from_slice(&qpos);
            }
            for target in [
                reference.qvel_mut(),
                native_roundtrip.qvel_mut(),
                source.qvel_mut(),
                reloaded.qvel_mut(),
            ] {
                target.copy_from_slice(&qvel);
            }
            assert_eq!(
                source.state(State::EqualityActive),
                reference.state(State::EqualityActive)
            );
            for step in 0..5 {
                source.step().unwrap();
                reloaded.step().unwrap();
                native_roundtrip.step();
                reference.step();
                let compare = |actual: &[f64], expected: &[f64], tolerance| {
                    assert_eq!(actual.len(), expected.len());
                    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                        assert!(
                            (a - b).abs() <= tolerance,
                            "{dof} step {step} index {i}: {a} vs {b}"
                        );
                    }
                };
                for actual in [source.qvel(), reloaded.qvel(), native_roundtrip.qvel()] {
                    compare(actual, reference.qvel(), 2e-8);
                }
                for actual in [
                    source.flex_positions(),
                    reloaded.flex_positions(),
                    &native_roundtrip.flex_positions,
                ] {
                    assert_eq!(actual.len(), reference.flex_positions.len());
                    for (point, expected) in actual.iter().zip(&reference.flex_positions) {
                        compare(point.as_slice(), expected.as_slice(), 2e-9);
                    }
                }
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn interpolated_flex_equalities_match_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        for (dof, shell, equality, integrator, jacobian, spacing) in [
            (
                "trilinear",
                false,
                "strain",
                "Euler",
                "sparse",
                ".12 .10 .09",
            ),
            (
                "quadratic",
                false,
                "strain",
                "implicit",
                "dense",
                ".12 .10 .09",
            ),
            ("trilinear", true, "strain", "Euler", "dense", ".12 .10 .09"),
            (
                "quadratic",
                true,
                "strain",
                "Euler",
                "sparse",
                ".12 .10 .09",
            ),
            ("trilinear", false, "true", "Euler", "sparse", ".12 .10 .09"),
            (
                "trilinear",
                false,
                "strain",
                "Euler",
                "sparse",
                ".20 .10 .10",
            ),
            (
                "quadratic",
                false,
                "strain",
                "Euler",
                "sparse",
                ".20 .10 .10",
            ),
            (
                "trilinear",
                false,
                "strain",
                "Euler",
                "sparse",
                ".32 .058 .09",
            ),
        ] {
            let cut = spacing == ".32 .058 .09";
            let lattice = if cut {
                r#"cellcount="3 3 1" euler="0 0 43""#
            } else {
                r#"cellcount="2 1 1""#
            };
            let material = if shell && dof == "trilinear" {
                r#"<elasticity elastic2d="bend" young="800" poisson=".23" thickness=".065" yield=".013"/>"#
            } else if shell {
                r#"<elasticity elastic2d="stretch" thickness=".02"/>"#
            } else {
                ""
            };
            let xml = format!(
                r#"<mujoco>
                  <option timestep=".001" gravity=".1 -.2 -.7" tolerance="1e-13"
                          integrator="{integrator}" jacobian="{jacobian}"/>
                  <worldbody>
                    <body name="anchor"><joint name="hinge"/><geom size=".05" contype="0" conaffinity="0"/></body>
                    <flexcomp name="flex" type="grid" dim="3" count="3 3 3" spacing="{spacing}"
                              dof="{dof}" {lattice} radius=".016" mass="1.5">
                      <contact contype="0" conaffinity="0"/>
                      <edge equality="{equality}"/>
                      <pin id="0 1"/>
                      {material}
                    </flexcomp>
                  </worldbody>
                  <deformable>
                    <flex name="explicit" dim="1" body="world" vertex="0 0 1 1 0 1" element="0 1">
                      <contact contype="0" conaffinity="0"/>
                    </flex>
                  </deformable>
                  <equality><joint name="lock" joint1="hinge"/></equality>
                </mujoco>"#
            );
            let upstream = library
                .load_bundle("strain.xml", xml.as_bytes(), &assets)
                .unwrap();
            let bytes = upstream.to_hermetic_mjb().unwrap();
            let model = Model::from_bytes("strain.mjb", &bytes, &assets).unwrap();
            assert_eq!(model.to_hermetic_mjb().unwrap(), bytes);
            let source_model = Model::from_xml(&xml, &assets).unwrap();
            assert_eq!(source_model.equality_id("lock"), Some(0));
            assert_eq!(source_model.flexes()[0].name, "explicit");
            let exported_bytes = source_model.to_hermetic_mjb().unwrap();
            let restored_model =
                Model::from_bytes("rust-strain.mjb", &exported_bytes, &assets).unwrap();
            let mut rust = model.make_data().unwrap();
            let mut native = library.load_mjb(&bytes).unwrap().make_data().unwrap();
            let mut source = source_model.make_data().unwrap();
            let mut restored = restored_model.make_data().unwrap();
            let mut exported = library
                .load_mjb(&exported_bytes)
                .unwrap()
                .make_data()
                .unwrap();
            let qpos: Vec<_> = (0..native.qpos().len())
                .map(|i| (i as f64 * 0.79).sin() * 0.014)
                .collect();
            let qvel: Vec<_> = (0..native.qvel().len())
                .map(|i| (i as f64 * 1.23).cos() * 0.13)
                .collect();
            rust.qpos_mut().copy_from_slice(&qpos);
            rust.qvel_mut().copy_from_slice(&qvel);
            source.qpos_mut().copy_from_slice(&qpos);
            source.qvel_mut().copy_from_slice(&qvel);
            restored.qpos_mut().copy_from_slice(&qpos);
            restored.qvel_mut().copy_from_slice(&qvel);
            exported.qpos_mut().copy_from_slice(&qpos);
            exported.qvel_mut().copy_from_slice(&qvel);
            native.qpos_mut().copy_from_slice(&qpos);
            native.qvel_mut().copy_from_slice(&qvel);
            let mut active = native.state(State::EqualityActive);
            let count = if equality == "true" {
                1
            } else if shell {
                10
            } else if cut {
                7
            } else {
                2
            };
            assert_eq!(active, vec![1.; count + 1]);
            assert_eq!(source.state(State::EqualityActive), active);
            assert_eq!(restored.state(State::EqualityActive), active);
            assert_eq!(exported.state(State::EqualityActive), active);
            for step in 0..12 {
                if step == 6 {
                    active[1] = 0.;
                    rust.set_state(State::EqualityActive, &active).unwrap();
                    native.set_state(State::EqualityActive, &active).unwrap();
                    source.set_state(State::EqualityActive, &active).unwrap();
                    restored.set_state(State::EqualityActive, &active).unwrap();
                    exported.set_state(State::EqualityActive, &active).unwrap();
                }
                rust.step().unwrap();
                source.step().unwrap();
                restored.step().unwrap();
                exported.step();
                native.step();
                for (name, qpos, qvel, qacc) in [
                    ("imported", rust.qpos(), rust.qvel(), rust.qacc()),
                    ("source", source.qpos(), source.qvel(), source.qacc()),
                    (
                        "restored",
                        restored.qpos(),
                        restored.qvel(),
                        restored.qacc(),
                    ),
                    (
                        "exported",
                        exported.qpos(),
                        exported.qvel(),
                        exported.qacc(),
                    ),
                ] {
                    for (field, actual, expected, tolerance) in [
                        ("qpos", qpos, native.qpos(), 2e-9),
                        ("qvel", qvel, native.qvel(), 2e-8),
                        ("qacc", qacc, native.qacc(), 2e-6),
                    ] {
                        assert_eq!(actual.len(), expected.len());
                        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                            assert!(
                                (a - b).abs() <= tolerance,
                                "{dof} shell={shell} equality={equality} spacing={spacing} step {step}, {name} {field} {i}: {a} vs {b}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn flex_integrator_compatibility_matches_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let bend = r#"<elasticity elastic2d="bend" young="370" thickness=".06"/>"#;
        let stretch = r#"<elasticity elastic2d="stretch" young="370" thickness=".06"/>"#;
        let edge = r#"<edge damping=".1"/>"#;
        for (integrator, solver, properties, valid) in [
            ("implicit", "Newton", bend, true),
            ("implicitfast", "Newton", bend, true),
            ("implicit", "Newton", stretch, false),
            ("implicitfast", "Newton", stretch, false),
            ("discrete", "PGS", bend, true),
            ("discrete", "PGS", stretch, false),
            ("discrete", "Newton", edge, false),
            ("implicit", "Newton", edge, true),
        ] {
            let xml = format!(
                r#"<mujoco>
                    <option integrator="{integrator}" solver="{solver}" timestep=".001">
                        <flag contact="disable"/>
                    </option>
                    <worldbody>
                        <flexcomp name="sheet" type="direct" dim="2" mass=".7"
                            point="0 0 0 .22 0 0 0 .17 0" element="0 1 2">
                            <pin id="0"/>
                            {properties}
                        </flexcomp>
                    </worldbody>
                </mujoco>"#
            );
            let native = library.load_bundle("flex.xml", xml.as_bytes(), &assets);
            let rust = Model::from_xml(&xml, &assets);
            assert_eq!(
                native.is_ok(),
                valid,
                "native {integrator}, {solver}, {properties}: {:?}",
                native.as_ref().err()
            );
            assert_eq!(
                rust.is_ok(),
                valid,
                "Rust {integrator}, {solver}, {properties}: {:?}",
                rust.as_ref().err()
            );
            if let (Ok(native), Ok(rust)) = (native, rust) {
                let imported =
                    Model::from_bytes("native.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                        .unwrap();
                let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
                let mut native = [native.make_data().unwrap(), exported.make_data().unwrap()];
                let mut rust = [rust.make_data().unwrap(), imported.make_data().unwrap()];
                for (a, b) in rust.iter_mut().zip(&mut native) {
                    a.qpos_mut()[0] = 0.006;
                    b.qpos_mut()[0] = 0.006;
                    a.qvel_mut()[0] = -0.03;
                    b.qvel_mut()[0] = -0.03;
                }
                for _ in 0..6 {
                    native.iter_mut().for_each(|data| data.step());
                    rust.iter_mut().for_each(|data| data.step().unwrap());
                    for velocity in [native[1].qvel(), rust[0].qvel(), rust[1].qvel()] {
                        assert_eq!(velocity.len(), native[0].qvel().len());
                        for (&actual, &expected) in velocity.iter().zip(native[0].qvel()) {
                            assert!(
                                (actual - expected).abs() < 1e-10,
                                "{integrator}, {properties}: {actual} vs {expected}"
                            );
                        }
                    }
                }
            }
        }

        let grid = |options: &str| {
            format!(
                r#"<mujoco>
                    <option integrator="discrete" {options}/>
                    <worldbody>
                        <flexcomp name="volume" type="grid" dim="3" count="3 3 3"
                            spacing=".1 .1 .1" dof="trilinear" cellcount="1 1 1">
                            <contact contype="0" conaffinity="0"/>
                            <elasticity young="370" poisson=".27"/>
                        </flexcomp>
                    </worldbody>
                </mujoco>"#
            )
        };
        let rigid = r#"<mujoco>
            <option integrator="discrete"/>
            <worldbody><body name="carrier"><freejoint/><geom size=".03"/></body></worldbody>
            <deformable>
                <flex name="rigid" dim="2" body="world" vertex="0 0 0 .22 0 0 0 .17 0"
                    element="0 1 2"><edge damping=".1"/></flex>
            </deformable>
        </mujoco>"#;
        let native_rigid = library
            .load_bundle("rigid.xml", rigid.as_bytes(), &assets)
            .unwrap();
        let rust_rigid = Model::from_xml(rigid, &assets).unwrap();
        let mut native_rigid = native_rigid.make_data().unwrap();
        let mut rust_rigid = rust_rigid.make_data().unwrap();
        for _ in 0..5 {
            native_rigid.step();
            rust_rigid.step().unwrap();
        }
        compare(rust_rigid.qvel(), native_rigid.qvel(), 1e-12);

        let valid = grid("");
        let native = library
            .load_bundle("grid.xml", valid.as_bytes(), &assets)
            .unwrap();
        let image = native.to_hermetic_mjb().unwrap();
        let portable = Model::from_bytes("grid.mjb", &image, &assets).unwrap();
        assert_eq!(portable.flexes().len(), 1);
        for (options, field, value) in [
            (r#"solver="PGS""#, crate::mjb_layout::OPT_solver, 0_i32),
            (
                r#"noslip_iterations="1""#,
                crate::mjb_layout::OPT_noslip_iterations,
                1,
            ),
        ] {
            let xml = grid(options);
            assert!(
                library
                    .load_bundle("grid.xml", xml.as_bytes(), &assets)
                    .err()
                    .is_some_and(|error| error.contains("PGS and noslip")),
                "{options}"
            );
            assert!(
                Model::from_xml(&xml, &assets)
                    .err()
                    .is_some_and(|error| error.contains("primal solver")),
                "{options}"
            );

            let mut invalid = image.clone();
            let offset =
                5 * size_of::<i32>() + crate::mjb_layout::SIZES.len() * size_of::<i64>() + field;
            invalid[offset..offset + size_of::<i32>()].copy_from_slice(&value.to_le_bytes());
            assert!(
                Model::from_bytes("grid.mjb", &invalid, &assets)
                    .err()
                    .is_some_and(|error| error.contains("primal solver")),
                "{options} in MJB"
            );
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn continuum_flex_elasticity_matches_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        for (flex, material, equality) in [
            (SHEET_FLEX, r#"elastic2d="stretch" thickness=".035""#, ""),
            (
                SHEET_FLEX,
                r#"elastic2d="bend" thickness=".13""#,
                r#"<equality><flex name="length" flex="cord" solref=".034 .95"/></equality>"#,
            ),
            (SHEET_FLEX, r#"elastic2d="both" thickness=".09""#, ""),
            (VOLUME_FLEX, "", ""),
        ] {
            for integrator in ["Euler", "RK4", "discrete"] {
                for damping in [0., 0.015] {
                    let flex = flex.replace(
                        "</flex>",
                        &format!(
                            r#"<elasticity young="370" poisson=".27" damping="{damping}" {material}/></flex>"#
                        ),
                    );
                    let flex = if integrator == "discrete" {
                        flex.replace(r#"<edge damping=".32"/>"#, "")
                            .replace(r#"<edge damping=".22"/>"#, "")
                    } else {
                        flex
                    };
                    let xml = FLEX_MODEL
                        .replace("INTEGRATOR", integrator)
                        .replace("DEFORMABLE_FLEX", &flex)
                        .replace("</mujoco>", &format!("{equality}</mujoco>"));
                    let xml = if integrator == "discrete" {
                        xml.replace("<option ", r#"<option tolerance="1e-13" "#)
                    } else {
                        xml
                    };
                    let upstream = library
                        .load_bundle("elastic.xml", xml.as_bytes(), &assets)
                        .unwrap();
                    let binary = upstream.to_hermetic_mjb().unwrap();
                    let compiled = Model::from_bytes("elastic.mjb", &binary, &assets).unwrap();
                    let source = Model::from_xml(&xml, &assets).unwrap();
                    let exported = source.to_hermetic_mjb().unwrap();
                    let native_raw = crate::mjb::read(&binary).unwrap();
                    let rust_raw = crate::mjb::read(&exported).unwrap();
                    let expected = &native_raw.flexes[0].elasticity;
                    let actual = &rust_raw.flexes[0].elasticity;
                    assert_eq!(actual.damping, expected.damping);
                    assert!(actual.is_active());
                    assert_eq!(actual.stretch.is_some(), expected.stretch.is_some());
                    if let (Some(actual), Some(expected)) = (&actual.stretch, &expected.stretch) {
                        assert_eq!(actual.elements.len(), expected.elements.len());
                        compare(&actual.rest_lengths, &expected.rest_lengths, 1e-12);
                        for (expected, actual) in expected.elements.iter().zip(&actual.elements) {
                            assert_eq!(expected.edges, actual.edges);
                            compare(&actual.stiffness, &expected.stiffness, 1e-8);
                        }
                    }
                    assert_eq!(actual.bending.len(), expected.bending.len());
                    for (actual, expected) in actual.bending.iter().zip(&expected.bending) {
                        assert_eq!(actual.opposite, expected.opposite);
                        compare(&actual.coefficients, &expected.coefficients, 1e-10);
                    }
                    let reloaded = Model::from_bytes("roundtrip.mjb", &exported, &assets).unwrap();
                    let exported = library.load_mjb(&exported).unwrap();
                    let mut native = upstream.make_data().unwrap();
                    let mut exported = exported.make_data().unwrap();
                    let mut rust =
                        [compiled, source, reloaded].map(|model| model.make_data().unwrap());
                    let mut qpos = native.qpos().to_vec();
                    qpos[0] += 0.13;
                    qpos[1] -= 0.03;
                    qpos[3] += 0.07;
                    native.qpos_mut().copy_from_slice(&qpos);
                    exported.qpos_mut().copy_from_slice(&qpos);
                    let qvel = [0.18, -0.22, 0.31, -0.19, 0.08, 0.2, -0.14, 0.3];
                    native.qvel_mut().copy_from_slice(&qvel);
                    exported.qvel_mut().copy_from_slice(&qvel);
                    for data in &mut rust {
                        data.qpos_mut().copy_from_slice(&qpos);
                        data.qvel_mut().copy_from_slice(&qvel);
                    }
                    for _ in 0..20 {
                        native.forward();
                        exported.forward();
                        compare(exported.qacc(), native.qacc(), 1e-8);
                        for data in &mut rust {
                            data.forward().unwrap();
                            compare(data.qacc(), native.qacc(), 1e-8);
                            data.step().unwrap();
                        }
                        native.step();
                        exported.step();
                        compare(exported.qpos(), native.qpos(), 1e-10);
                        compare(exported.qvel(), native.qvel(), 1e-9);
                        for data in &rust {
                            compare(data.qpos(), native.qpos(), 1e-10);
                            compare(data.qvel(), native.qvel(), 1e-9);
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn discrete_flex_stiffness_and_regularization_match_native_on_slider_trees() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let xml = r#"<mujoco>
            <option integrator="discrete" timestep=".012" gravity="0 0 -2" tolerance="1e-13">
                <flag diagexact="EXACT" spring="SPRING" damper="DAMPER"/>
            </option>
            <default><geom contype="0" conaffinity="0" size=".04" mass=".3"/></default>
            <worldbody>
                <body name="a" pos=".2 0 .3">
                    <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>
                    <joint type="slide" axis="0 0 1"/><geom pos=".03 0 0"/>
                </body>
                <body name="b" pos=".2 .21 .3">
                    <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>
                    <joint type="slide" axis="0 0 1"/><geom/>
                </body>
            </worldbody>
            <deformable>
                <flex name="sheet" dim="2" body="world a world b"
                    vertex="0 0 .3  0 0 0  0 .21 .3  0 0 0" element="0 1 2  1 3 2">
                    <contact contype="0" conaffinity="0"/>
                    <elasticity young="2100" poisson=".28" thickness=".12" damping=".006" elastic2d="bend"/>
                </flex>
            </deformable>
            <equality><flex flex="sheet" solref=".034 1.1"/></equality>
        </mujoco>"#;
        for exact in ["disable", "enable"] {
            for (spring, damper) in [
                ("enable", "enable"),
                ("enable", "disable"),
                ("disable", "enable"),
                ("disable", "disable"),
            ] {
                let xml = xml
                    .replace("EXACT", exact)
                    .replace("SPRING", spring)
                    .replace("DAMPER", damper);
                let native = library
                    .load_bundle("sheet.xml", xml.as_bytes(), &assets)
                    .unwrap();
                let model = Model::from_xml(&xml, &assets).unwrap();
                let binary = native.to_hermetic_mjb().unwrap();
                let imported = Model::from_bytes("sheet.mjb", &binary, &assets).unwrap();
                let mut native = native.make_data().unwrap();
                let mut rust = [model.make_data().unwrap(), imported.make_data().unwrap()];
                let qpos = [0.012, -0.007, -0.038, 0.004, 0.015, 0.027];
                let qvel = [0.13, -0.16, 0.29, -0.07, 0.25, -0.17];
                native.qpos_mut().copy_from_slice(&qpos);
                native.qvel_mut().copy_from_slice(&qvel);
                for data in &mut rust {
                    data.qpos_mut().copy_from_slice(&qpos);
                    data.qvel_mut().copy_from_slice(&qvel);
                }
                for _ in 0..15 {
                    native.step();
                    for data in &mut rust {
                        data.step().unwrap();
                        compare(data.qacc(), native.qacc(), 1e-8);
                        compare(data.qvel(), native.qvel(), 1e-9);
                        compare(data.qpos(), native.qpos(), 1e-10);
                    }
                }
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn passive_flex_contacts_use_the_discrete_metric_like_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        for (case, height, flags, geom) in [
            ("plane", ".024", "", r#"<geom type="plane" size="1 1 .1"/>"#),
            ("gap", ".046", "", r#"<geom type="plane" size="1 1 .1"/>"#),
            (
                "spring-disabled",
                ".024",
                r#"<flag spring="disable"/>"#,
                r#"<geom type="plane" size="1 1 .1"/>"#,
            ),
            (
                "passive-disabled",
                ".024",
                r#"<flag spring="disable" damper="disable"/>"#,
                r#"<geom type="plane" size="1 1 .1"/>"#,
            ),
            (
                "fixed sphere",
                ".054",
                "",
                r#"<geom type="sphere" pos=".013 .01 -.032" size=".069"/>"#,
            ),
            (
                "moving sphere",
                ".067",
                "",
                r#"<body name="sphere" pos=".013 .01 -.032">
                <freejoint/><geom type="sphere" size=".069" mass="1.4"/>
            </body>"#,
            ),
        ] {
            for solver in ["Newton", "CG"] {
                let geom = geom.replace("<geom ", r#"<geom contype="1" conaffinity="1" "#);
                let xml = format!(
                    r#"<mujoco>
                        <option integrator="discrete" solver="{solver}" gravity=".12 -.2 -.3"
                                timestep=".001" tolerance="1e-13" iterations="100">{flags}</option>
                        <default><geom type="sphere" size=".023" contype="0" conaffinity="0"/></default>
                        <worldbody>
                            {geom}
                            <body name="a" pos="-.02 .006 {height}">
                                <joint type="slide" axis="1 0 0" armature=".13"/>
                                <joint type="slide" axis="0 1 0" armature=".02"/>
                                <joint type="slide" axis="0 0 1" armature=".07"/>
                                <geom mass=".87"/>
                            </body>
                            <body name="b" pos=".12 -.03 .15">
                                <joint type="slide" axis="1 0 0" armature=".11"/>
                                <joint type="slide" axis="0 1 0" armature=".04"/>
                                <joint type="slide" axis="0 0 1" armature=".07"/>
                                <geom mass=".72"/>
                            </body>
                            <body name="c" pos=".017 .16 .135">
                                <joint type="slide" axis="1 0 0" armature=".09"/>
                                <joint type="slide" axis="0 1 0" armature=".04"/>
                                <joint type="slide" axis="0 0 1" armature=".02"/>
                                <geom mass=".63"/>
                            </body>
                        </worldbody>
                        <deformable><flex name="cloth" dim="2" body="a b c" element="0 1 2" radius=".04">
                            <contact contype="1" conaffinity="1" passive="true" margin=".009" gap=".004"
                                     condim="3" friction=".9 .012 .003"/>
                        </flex></deformable>
                    </mujoco>"#
                );
                if case == "plane" && solver == "Newton" {
                    for (from, to) in [
                        (r#"integrator="discrete""#, r#"integrator="Euler""#),
                        (r#"solver="Newton""#, r#"solver="PGS""#),
                        (
                            r#"solver="Newton""#,
                            r#"solver="Newton" noslip_iterations="1""#,
                        ),
                    ] {
                        let error = Model::from_xml(&xml.replace(from, to), &assets)
                            .err()
                            .expect("incompatible passive contact solver");
                        assert!(error.contains("Passive flex contact requires"), "{error}");
                    }
                }
                let native = library
                    .load_bundle("passive.xml", xml.as_bytes(), &assets)
                    .unwrap();
                let rust = Model::from_xml(&xml, &assets).unwrap();
                let from_native = Model::from_bytes(
                    "passive.mjb",
                    &native.to_hermetic_mjb().unwrap(),
                    &Assets::new(),
                )
                .unwrap();
                let from_rust = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
                let mut native = [native.make_data().unwrap(), from_rust.make_data().unwrap()];
                let mut rust = [rust.make_data().unwrap(), from_native.make_data().unwrap()];
                let speed = |dof: usize| ((dof * 3 % 7) as f64 - 3.) * 0.013;
                for data in &mut native {
                    for (dof, value) in data.qvel_mut().iter_mut().enumerate() {
                        *value = speed(dof);
                    }
                }
                for data in &mut rust {
                    for (dof, value) in data.qvel_mut().iter_mut().enumerate() {
                        *value = speed(dof);
                    }
                }
                let check = |actual: &[f64], expected: &[f64], quantity| {
                    assert_eq!(actual.len(), expected.len());
                    assert!(
                        actual
                            .iter()
                            .zip(expected)
                            .all(|(a, b)| (a - b).abs() < 2e-5),
                        "{case} {solver} {quantity}: {actual:?} vs {expected:?}"
                    );
                };
                for step in 0..8 {
                    native.iter_mut().for_each(|data| data.step());
                    if step == 0 {
                        assert!(native[0].contact_count() > 0, "{case} {solver}");
                        assert_eq!(
                            native[0].qacc().iter().any(|value| value.abs() > 1.),
                            case != "passive-disabled",
                            "{case} {solver}"
                        );
                    }
                    check(native[1].qacc(), native[0].qacc(), "exported acceleration");
                    for data in &mut rust {
                        data.step().unwrap();
                        check(data.qacc(), native[0].qacc(), "acceleration");
                        check(data.qpos(), native[0].qpos(), "position");
                        check(data.qvel(), native[0].qvel(), "velocity");
                    }
                }
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn passive_flex_pair_and_self_contact_match_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        for (dimension, self_collision, height) in
            [(2, false, 0.033), (2, true, 0.033), (3, false, 0.034)]
        {
            let mut world = String::new();
            let mut names = [Vec::new(), Vec::new()];
            let lower = [
                [-0.15, -0.11, 0.],
                [0.17, -0.11, 0.],
                [0.01, 0.17, 0.],
                [0.05, 0.07, -0.14],
            ];
            let upper = [
                [0.025, 0.032, height],
                [0.12, -0.03, 0.12],
                [-0.09, 0.17, 0.11],
                [0.02, 0.07, 0.16],
            ];
            for (side, positions) in [lower, upper].into_iter().enumerate() {
                for (vertex, [x, y, z]) in positions.into_iter().take(dimension + 1).enumerate() {
                    let name = format!("v{side}_{vertex}");
                    let mass = 0.48 + 0.11 * ((2 * vertex + side) % 5) as f64;
                    world.push_str(&format!(
                        r#"<body name="{name}" pos="{x} {y} {z}">
                            <joint type="slide" axis="1 0 0" armature=".11"/>
                            <joint type="slide" axis="0 1 0" armature=".17"/>
                            <joint type="slide" axis="0 0 1" armature=".3"/>
                            <geom size=".02" mass="{mass}" contype="0" conaffinity="0"/>
                        </body>"#
                    ));
                    names[side].push(name);
                }
            }
            let indices = |count| {
                (0..count)
                    .map(|i: usize| i.to_string())
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            let flex = |name, body, elements, passive, mode| {
                format!(
                    r#"<flex name="{name}" dim="{dimension}" body="{body}" element="{elements}" radius=".024">
                    <contact passive="{passive}" selfcollide="{mode}" friction=".64 .018 .006"/>
                </flex>"#
                )
            };
            let flexes = if self_collision {
                flex(
                    "self",
                    names.concat().join(" "),
                    indices(2 * (dimension + 1)),
                    "true",
                    "narrow",
                )
            } else {
                flex(
                    "lower",
                    names[0].join(" "),
                    indices(dimension + 1),
                    "false",
                    "none",
                ) + &flex(
                    "upper",
                    names[1].join(" "),
                    indices(dimension + 1),
                    "true",
                    "none",
                )
            };
            for solver in ["Newton", "CG"] {
                let xml = format!(
                    r#"<mujoco><option integrator="discrete" solver="{solver}" gravity="0 0 0"
                                      timestep=".002" tolerance="1e-13" iterations="120"/>
                        <worldbody>{world}</worldbody><deformable>{flexes}</deformable>
                    </mujoco>"#
                );
                let native = library
                    .load_bundle("pair.xml", xml.as_bytes(), &assets)
                    .unwrap();
                let native = &mut native.make_data().unwrap();
                let rust = Model::from_xml(&xml, &assets).unwrap();
                let rust = &mut rust.make_data().unwrap();
                for step in 0..6 {
                    native.step();
                    rust.step().unwrap();
                    if step == 0 {
                        assert_eq!(
                            native.contact_count(),
                            1,
                            "{dimension}D self={self_collision}"
                        );
                        assert!(native.qacc().iter().any(|value| value.abs() > 500.));
                    }
                    let check = |actual: &[f64], expected: &[f64], tolerance: f64, stage| {
                        let error = actual
                            .iter()
                            .zip(expected)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0., f64::max);
                        assert!(
                            error < tolerance,
                            "{dimension}D self={self_collision} {solver} {stage} step={step}: {error} {actual:?} vs {expected:?}"
                        );
                    };
                    check(rust.qacc(), native.qacc(), 1., "acceleration");
                    check(rust.qvel(), native.qvel(), 0.003, "velocity");
                    check(rust.qpos(), native.qpos(), 4e-5, "position");
                }
            }
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn flex_passive_flags_match_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let shell = SHEET_FLEX.replace(
            "</flex>",
            r#"<elasticity elastic2d="both" young="370" poisson=".27" thickness=".09" damping=".015"/></flex>"#,
        );
        for flex in [LINE_FLEX, shell.as_str()] {
            let mut initial_accelerations = Vec::new();
            for flags in [
                "",
                r#"spring="disable""#,
                r#"damper="disable""#,
                r#"spring="disable" damper="disable""#,
            ] {
                let xml = FLEX_MODEL
                    .replace(
                        r#"integrator="INTEGRATOR"/>"#,
                        &format!(r#"integrator="Euler"><flag {flags}/></option>"#),
                    )
                    .replace("DEFORMABLE_FLEX", flex);
                let upstream = library
                    .load_bundle("flex.xml", xml.as_bytes(), &assets)
                    .unwrap();
                let source = Model::from_xml(&xml, &assets).unwrap();
                let bytes = source.to_hermetic_mjb().unwrap();
                let exported = library.load_mjb(&bytes).unwrap();
                let native_bytes = upstream.to_hermetic_mjb().unwrap();
                let imported = Model::from_bytes("flex.mjb", &native_bytes, &assets).unwrap();
                let mut reference = upstream.make_data().unwrap();
                let mut exported = exported.make_data().unwrap();
                let mut rust = [source, imported].map(|model| model.make_data().unwrap());
                let mut qpos = reference.qpos().to_vec();
                qpos[0] += 0.13;
                qpos[1] -= 0.03;
                qpos[3] += 0.07;
                let qvel = [0.18, -0.22, 0.31, -0.19, 0.08, 0.2, -0.14, 0.3];
                reference.qpos_mut().copy_from_slice(&qpos);
                reference.qvel_mut().copy_from_slice(&qvel);
                exported.qpos_mut().copy_from_slice(&qpos);
                exported.qvel_mut().copy_from_slice(&qvel);
                for data in &mut rust {
                    data.qpos_mut().copy_from_slice(&qpos);
                    data.qvel_mut().copy_from_slice(&qvel);
                }
                reference.forward();
                initial_accelerations.push(reference.qacc().to_vec());
                for _ in 0..12 {
                    reference.step();
                    exported.step();
                    compare(exported.qacc(), reference.qacc(), 1e-8);
                    for data in &mut rust {
                        data.step().unwrap();
                        compare(data.qacc(), reference.qacc(), 1e-8);
                        compare(data.qvel(), reference.qvel(), 1e-9);
                    }
                }
            }
            assert_ne!(initial_accelerations[0], initial_accelerations[1]);
            assert_ne!(initial_accelerations[0], initial_accelerations[2]);
            assert_ne!(initial_accelerations[2], initial_accelerations[3]);
        }
    }

    #[cfg(feature = "rust-engine")]
    #[test]
    fn compiled_line_flex_accepts_mixed_geom_contacts() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let xml = FLEX_MODEL
            .replace("INTEGRATOR", "Euler")
            .replace("DEFORMABLE_FLEX", LINE_FLEX)
            .replace("contype=\"0\"", "contype=\"1\"");
        let assets = Assets::new();
        let native = library
            .load_bundle("line.xml", xml.as_bytes(), &assets)
            .unwrap();
        let binary = native.to_hermetic_mjb().unwrap();
        let imported = Model::from_bytes("line.mjb", &binary, &Assets::new()).unwrap();
        let mut expected = native.make_data().unwrap();
        let mut actual = imported.make_data().unwrap();
        for _ in 0..8 {
            expected.step();
            actual.step().unwrap();
            compare(actual.qpos(), expected.qpos(), 2e-6);
            compare(actual.qvel(), expected.qvel(), 2e-5);
        }
    }
}

#[cfg(all(
    test,
    feature = "rust-engine",
    feature = "native-bindings",
    not(target_arch = "wasm32")
))]
mod jacobian_tests {
    use super::*;
    use std::fmt::Write;

    #[test]
    fn large_model_accepts_native_sparse_and_auto_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let mut bodies = String::new();
        for id in 0..64 {
            write!(
                bodies,
                r#"<body><joint name="joint{id}" type="slide"/><geom size=".05" mass="1"/></body>"#,
            )
            .unwrap();
        }
        for mode in ["auto", "sparse", "dense"] {
            for flag in ["", r#"limit="disable""#, r#"frictionloss="disable""#] {
                let xml = format!(
                    r#"<mujoco>
                        <option gravity="0 0 0" jacobian="{mode}"><flag contact="disable" {flag}/></option>
                        <worldbody>{bodies}</worldbody>
                        <tendon>
                            <fixed range="-.1 .1" frictionloss=".2">
                                <joint joint="joint0" coef="1"/><joint joint="joint63" coef=".8"/>
                            </fixed>
                        </tendon>
                    </mujoco>"#
                );
                let upstream = library
                    .load_bundle("large.xml", xml.as_bytes(), &assets)
                    .unwrap();
                let native_bytes = upstream.to_hermetic_mjb().unwrap();
                let imported = Model::from_bytes("large.mjb", &native_bytes, &assets).unwrap();
                let rust = Model::from_xml(&xml, &assets).unwrap();
                let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
                let mut native = upstream.make_data().unwrap();
                let mut exported = exported.make_data().unwrap();
                let mut source = rust.make_data().unwrap();
                let mut imported = imported.make_data().unwrap();
                for qpos in [
                    native.qpos_mut(),
                    exported.qpos_mut(),
                    source.qpos_mut(),
                    imported.qpos_mut(),
                ] {
                    qpos[0] = 0.101;
                }
                for qvel in [
                    native.qvel_mut(),
                    exported.qvel_mut(),
                    source.qvel_mut(),
                    imported.qvel_mut(),
                ] {
                    qvel[63] = 0.06;
                }
                native.forward();
                exported.forward();
                source.forward().unwrap();
                imported.forward().unwrap();
                assert!(native.qacc()[0].abs() > 0.05);
                for qacc in [exported.qacc(), source.qacc(), imported.qacc()] {
                    assert_eq!(qacc.len(), 64);
                    for (&actual, &expected) in qacc.iter().zip(native.qacc()) {
                        assert!(
                            (actual - expected).abs() < 1e-8,
                            "{mode} {flag}: {actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(all(
    test,
    feature = "rust-engine",
    feature = "native-bindings",
    not(target_arch = "wasm32")
))]
mod option_flag_tests {
    use super::*;

    #[test]
    fn autoreset_matches_native_and_hermetic_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let mjcf = r#"<mujoco>
            <option integrator="INTEGRATOR" timestep=".004" gravity="0 0 -.3">
                <flag FLAGS/>
            </option>
            <size nuserdata="2"/>
            <worldbody><body>
                <joint name="slide" type="slide" axis="0 0 1"/>
                <geom size=".1" mass="2"/>
            </body></worldbody>
            <actuator><motor joint="slide"/></actuator>
            <sensor>
                <clock/>
                <jointpos joint="slide" nsample="3" delay=".005"/>
            </sensor>
        </mujoco>"#;
        let urdf = r#"<robot name="reset">
            <mujoco>
                <option integrator="INTEGRATOR" timestep=".004" gravity="0 0 -.3"><flag FLAGS/></option>
                <size nuserdata="2"/>
            </mujoco>
            <link name="world"/>
            <link name="slider">
                <inertial><mass value="2"/>
                    <inertia ixx=".1" iyy=".1" izz=".1" ixy="0" ixz="0" iyz="0"/>
                </inertial>
                <collision><geometry><sphere radius=".1"/></geometry></collision>
            </link>
            <joint name="slide" type="prismatic">
                <parent link="world"/><child link="slider"/><axis xyz="0 0 1"/>
            </joint>
        </robot>"#;
        for (entry, xml, integrator, flags, corrupted, value) in [
            ("model.xml", mjcf, "Euler", "", State::Position, f64::NAN),
            ("model.xml", mjcf, "Euler", "", State::Position, 1e10),
            ("model.xml", mjcf, "RK4", "", State::Velocity, 1.1e10),
            ("model.xml", mjcf, "implicit", "", State::AppliedForce, 3e10),
            (
                "model.xml",
                mjcf,
                "Euler",
                "autoreset=\"disable\"",
                State::Position,
                1.1e10,
            ),
            (
                "model.xml",
                mjcf,
                "RK4",
                "autoreset=\"disable\"",
                State::Velocity,
                1.1e10,
            ),
            (
                "model.xml",
                mjcf,
                "implicitfast",
                "autoreset=\"disable\"",
                State::AppliedForce,
                3e10,
            ),
            (
                "model.urdf",
                urdf,
                "discrete",
                "autoreset=\"enable\"",
                State::Velocity,
                1.1e10,
            ),
            (
                "model.urdf",
                urdf,
                "discrete",
                "autoreset=\"disable\"",
                State::AppliedForce,
                3e10,
            ),
        ] {
            let xml = xml
                .replace("INTEGRATOR", integrator)
                .replace("FLAGS", flags);
            let native = library.load_bundle(entry, xml.as_bytes(), &assets).unwrap();
            let rust = Model::from_bytes(entry, xml.as_bytes(), &assets).unwrap();
            let from_native =
                Model::from_bytes("native.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                    .unwrap();
            let from_rust = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
            let mut rust = [rust.make_data().unwrap(), from_native.make_data().unwrap()];
            let mut native = [native.make_data().unwrap(), from_rust.make_data().unwrap()];
            for (state, values) in [
                (State::Time, &[0.6][..]),
                (State::Position, &[0.24][..]),
                (State::Velocity, &[0.33][..]),
                (State::Warmstart, &[0.24][..]),
                (State::UserData, &[1.5, -3.][..]),
            ] {
                for data in &mut rust {
                    data.set_state(state, values).unwrap();
                }
                for data in &mut native {
                    data.set_state(state, values).unwrap();
                }
            }
            for data in &mut rust {
                if corrupted == State::Position {
                    data.qpos_mut()[0] = value;
                } else {
                    data.set_state(corrupted, &[value]).unwrap();
                }
            }
            for data in &mut native {
                if corrupted == State::Position {
                    data.qpos_mut()[0] = value;
                } else {
                    data.set_state(corrupted, &[value]).unwrap();
                }
            }
            for step in 0..3 {
                native.iter_mut().for_each(|data| data.step());
                rust.iter_mut().for_each(|data| data.step().unwrap());
                for state in [
                    State::Time,
                    State::Position,
                    State::Velocity,
                    State::Control,
                    State::AppliedForce,
                    State::UserData,
                    State::History,
                ] {
                    let expected = native[0].state(state);
                    for actual in [
                        rust[0].state(state),
                        rust[1].state(state),
                        native[1].state(state),
                    ] {
                        assert_eq!(actual.len(), expected.len());
                        for (actual, expected) in actual.iter().zip(&expected) {
                            assert!(
                                (actual - expected).abs() < 2e-10 * expected.abs().max(1.),
                                "{integrator} {flags} {corrupted:?} {value} step {step} {state:?}: {actual} vs {expected}"
                            );
                        }
                    }
                }
                let expected = native[0].time();
                if flags.contains("disable") || (value == 1e10 && step == 0) {
                    assert!(expected > 0.6);
                } else {
                    assert!(expected < 0.02);
                }
            }
        }
    }

    #[test]
    fn discrete_newton_matches_native_and_round_trips_through_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let mjcf = r#"<mujoco>
            <option integrator="discrete" timestep=".018" tolerance="1e-13" gravity="0 0 -1">
                <flag diagexact="EXACT" refsafe="REFSAFE"/>
            </option>
            <worldbody>
                <geom type="plane" size="0 0 .1" condim="CONDIM" solref=".004 .9"/>
                <body pos="0 0 .097">
                    <joint name="x" type="slide" axis="1 0 0" armature=".2" damping="12" stiffness="750"/>
                    <joint name="z" type="slide" axis="0 0 1" armature=".7" damping="23" stiffness="1150"/>
                    <geom size=".1" mass="1.2" condim="CONDIM" solref=".004 .9"/>
                </body>
                <body pos=".4 0 0">
                    <joint name="y" type="slide" axis="0 1 0" damping="9" frictionloss=".05"/>
                    <geom size=".08" mass=".9" contype="0" conaffinity="0"/>
                </body>
                <body pos="0 0 3"><freejoint/><geom type="box" size=".15 .09 .07" mass="2"
                    contype="0" conaffinity="0"/></body>
            </worldbody>
            <tendon><fixed name="coupled" stiffness="500" damping="8" springlength="0">
                <joint joint="x" coef=".7"/><joint joint="y" coef="-1.1"/>
            </fixed></tendon>
            <actuator>
                <position tendon="coupled" gear="-1.2" kp="400" kv="13"/>
                <position joint="z" kp="750" kv="18" forcerange="-40 40"/>
            </actuator>
        </mujoco>"#;
        let urdf = r#"<robot name="discrete">
            <mujoco><option integrator="discrete" timestep=".02" tolerance="1e-13">
                <flag diagexact="EXACT" refsafe="REFSAFE" contact="disable"/>
            </option></mujoco>
            <link name="world"/>
            <link name="a"><collision><geometry><box size=".3 .2 .1"/></geometry></collision></link>
            <link name="b"><collision><geometry><box size=".1 .2 .3"/></geometry></collision></link>
            <joint name="first" type="prismatic">
                <parent link="world"/><child link="a"/><axis xyz="1 0 0"/>
                <limit lower="-.3" upper=".1"/><dynamics damping="5"/>
            </joint>
            <joint name="second" type="prismatic">
                <parent link="a"/><child link="b"/><origin xyz=".25 0 0"/><axis xyz=".6 .8 0"/>
                <limit lower="-.3" upper=".3"/><mimic joint="first" multiplier="-.5" offset=".025"/>
                <dynamics damping="11" friction=".08"/>
            </joint>
        </robot>"#;
        for (entry, source, qpos, qvel, ctrl) in [
            (
                "contact.xml",
                mjcf.replace("CONDIM", "1"),
                vec![0.025, -0.001, 0.02, 0., 0., 3., 1., 0., 0., 0.],
                vec![0.18, -0.08, -0.23, 0., 0., 0., 2., -3.5, 4.],
                vec![0.021, -0.013],
            ),
            (
                "contact.xml",
                mjcf.replace("CONDIM", "3"),
                vec![0.025, -0.001, 0.02, 0., 0., 3., 1., 0., 0., 0.],
                vec![0.18, -0.08, -0.23, 0., 0., 0., 2., -3.5, 4.],
                vec![0.021, -0.013],
            ),
            (
                "arm.urdf",
                urdf.to_owned(),
                vec![0.105, -0.031],
                vec![0.18, -0.23],
                vec![],
            ),
        ] {
            for exact in ["disable", "enable"] {
                for refsafe in ["disable", "enable"] {
                    let xml = source.replace("EXACT", exact).replace("REFSAFE", refsafe);
                    let native = library.load_bundle(entry, xml.as_bytes(), &assets).unwrap();
                    let model = Model::from_bytes(entry, xml.as_bytes(), &assets).unwrap();
                    let exported = library.load_mjb(&model.to_hermetic_mjb().unwrap()).unwrap();
                    let imported = Model::from_bytes(
                        "discrete.mjb",
                        &native.to_hermetic_mjb().unwrap(),
                        &assets,
                    )
                    .unwrap();
                    let mut native = native.make_data().unwrap();
                    let mut exported = exported.make_data().unwrap();
                    let mut rust = [model.make_data().unwrap(), imported.make_data().unwrap()];
                    for data in [&mut native, &mut exported] {
                        data.qpos_mut().copy_from_slice(&qpos);
                        data.qvel_mut().copy_from_slice(&qvel);
                        data.ctrl_mut().copy_from_slice(&ctrl);
                    }
                    for data in &mut rust {
                        data.qpos_mut().copy_from_slice(&qpos);
                        data.qvel_mut().copy_from_slice(&qvel);
                        data.ctrl_mut().copy_from_slice(&ctrl);
                    }
                    let compare = |actual: &[f64], expected: &[f64], stage: &str| {
                        assert_eq!(actual.len(), expected.len());
                        assert!(
                            actual
                                .iter()
                                .zip(expected)
                                .all(|(a, b)| (a - b).abs() < 1e-7),
                            "{entry}, {exact}, {refsafe}, {stage}: {actual:?} vs {expected:?}"
                        );
                    };
                    native.forward();
                    for data in &mut rust {
                        data.forward().unwrap();
                        compare(data.qacc(), native.qacc(), "forward acceleration");
                    }
                    for _ in 0..12 {
                        native.step();
                        exported.step();
                        compare(exported.qacc(), native.qacc(), "exported acceleration");
                        for data in &mut rust {
                            data.step().unwrap();
                            compare(data.qacc(), native.qacc(), "step acceleration");
                            compare(data.qvel(), native.qvel(), "step velocity");
                            compare(data.qpos(), native.qpos(), "step position");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn adhesive_contacts_and_moving_surfaces_match_native_after_mjb_roundtrip() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let template = r#"<mujoco>
            <compiler angle="radian"/>
            <option integrator="INTEGRATOR" gravity="0 0 0" timestep=".003" tolerance="1e-13"/>
            <worldbody>
                <geom name="belt" type="plane" size="0 0 .1" euler="0 0 .34"
                    gap=".025" adhesion="2.4" condim="DIM" friction=".48 .043 .002"
                    surfacevel=".42 -.21 .9 .13 -.18 1.2" PRIORITY/>
                <body pos="0 0 .1">
                    <freejoint/>
                    <geom name="ball" size=".1" mass="1.2" adhesion="1.7" condim="DIM"
                        surfacevel="-.04 .07 -.3 .02 -.06 -.16" friction=".48 .043 .002"/>
                </body>
            </worldbody>
            PAIR
        </mujoco>"#;
        for integrator in ["Euler", "discrete"] {
            for (dim, priority, pair) in [
                ("1", "", ""),
                ("6", r#"priority="1""#, ""),
                (
                    "6",
                    "",
                    r#"<contact><pair geom1="belt" geom2="ball" condim="6"
                    gap=".025" adhesion="3.5" friction=".48 .41 .043 .002 .003"/></contact>"#,
                ),
            ] {
                let xml = template
                    .replace("INTEGRATOR", integrator)
                    .replace("DIM", dim)
                    .replace("PRIORITY", priority)
                    .replace("PAIR", pair);
                let native = library
                    .load_bundle("belt.xml", xml.as_bytes(), &assets)
                    .unwrap();
                let model = Model::from_xml(&xml, &assets).unwrap();
                let exported = library.load_mjb(&model.to_hermetic_mjb().unwrap()).unwrap();
                let imported =
                    Model::from_bytes("belt.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                        .unwrap();
                for height in [0.099, 0.108, 0.126] {
                    let mut native = native.make_data().unwrap();
                    let mut exported = exported.make_data().unwrap();
                    let mut rust = [model.make_data().unwrap(), imported.make_data().unwrap()];
                    let qpos = [0.06, -0.024, height, 1., 0., 0., 0.];
                    let qvel = [0.07, -0.03, -0.01, 0.23, 0.17, -0.38];
                    for data in [&mut native, &mut exported] {
                        data.qpos_mut().copy_from_slice(&qpos);
                        data.qvel_mut().copy_from_slice(&qvel);
                    }
                    for data in &mut rust {
                        data.qpos_mut().copy_from_slice(&qpos);
                        data.qvel_mut().copy_from_slice(&qvel);
                    }
                    let compare = |actual: &[f64], expected: &[f64], context: &str| {
                        assert_eq!(actual.len(), expected.len());
                        assert!(
                            actual
                                .iter()
                                .zip(expected)
                                .all(|(a, b)| (a - b).abs() < 1e-7),
                            "{context}, {integrator}, dim={dim}, priority={priority}, height={height}: {actual:?} vs {expected:?}"
                        );
                    };
                    native.forward();
                    for data in &mut rust {
                        data.forward().unwrap();
                        compare(data.qacc(), native.qacc(), "forward");
                    }
                    if height == 0.108 {
                        assert!(native.qacc()[2] < -1.);
                        assert!(native.qacc()[0].abs() < 1e-12 && native.qacc()[1].abs() < 1e-12);
                    } else if height == 0.126 {
                        assert!(native.qacc()[2].abs() < 1e-12);
                    }
                    for _ in 0..12 {
                        native.step();
                        exported.step();
                        compare(exported.qacc(), native.qacc(), "exported acceleration");
                        for data in &mut rust {
                            data.step().unwrap();
                            compare(data.qacc(), native.qacc(), "acceleration");
                            compare(data.qvel(), native.qvel(), "velocity");
                            compare(data.qpos(), native.qpos(), "position");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn conjugate_gradient_matches_native_at_limited_iterations() {
        compare_solver_at_limited_iterations("CG", crate::mjcf::Solver::ConjugateGradient, 0);
    }

    #[test]
    fn projected_gauss_seidel_matches_native_at_limited_iterations() {
        compare_solver_at_limited_iterations("PGS", crate::mjcf::Solver::ProjectedGaussSeidel, 0);
    }

    #[test]
    fn noslip_matches_native_after_newton_cg_and_pgs() {
        use crate::mjcf::Solver;
        for (name, solver) in [
            ("Newton", Solver::Newton),
            ("CG", Solver::ConjugateGradient),
            ("PGS", Solver::ProjectedGaussSeidel),
        ] {
            compare_solver_at_limited_iterations(name, solver, 4);
        }
    }

    fn compare_solver_at_limited_iterations(
        solver: &str,
        expected_solver: crate::mjcf::Solver,
        noslip: u32,
    ) {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let mjcf = r#"<mujoco>
            <option solver="SOLVER" cone="CONE" integrator="INTEGRATOR" jacobian="JACOBIAN"
                iterations="ITERATIONS" tolerance="1e-12" noslip_iterations="NOSLIP" noslip_tolerance=".00003" timestep=".004" gravity="0 0 -2">
                <flag warmstart="WARMSTART"/>
            </option>
            <worldbody>
                <geom type="plane" size="0 0 .1"/>
                <body pos="0 0 .095">
                    <joint name="x" type="slide" axis="1 0 0" damping="1.2" armature=".2" frictionloss=".06"/>
                    <joint name="y" type="slide" axis="0 1 0" damping=".7" armature="1.1"/>
                    <joint name="z" type="slide" axis="0 0 1" stiffness="120" damping="4" armature=".5"/>
                    <geom size=".1" mass="1.2"/>
                </body>
                <body pos=".5 0 0">
                    <joint name="a" type="slide" axis="1 0 0" damping="1.7" stiffness="220" range="-.1 .02"/>
                    <geom size=".1" mass=".8" contype="0" conaffinity="0"/>
                </body>
            </worldbody>
            <equality><joint joint1="a" joint2="x" polycoef=".015 -.45 0 0 0" solref=".031 1.1"/></equality>
            <tendon><fixed name="cross" stiffness="37" damping="3" springlength="0">
                <joint joint="y" coef="-.7"/><joint joint="a" coef="1.2"/>
            </fixed></tendon>
            <sensor><jointlimitfrc joint="a"/></sensor>
        </mujoco>"#;
        let urdf = r#"<robot name="cg">
            <mujoco><option solver="SOLVER" cone="CONE" integrator="INTEGRATOR" jacobian="JACOBIAN"
                iterations="ITERATIONS" tolerance="1e-12" noslip_iterations="NOSLIP" noslip_tolerance=".00003" timestep=".004" gravity="-.2 .3 -2"><flag warmstart="WARMSTART"/></option></mujoco>
            <link name="world"/>
            <link name="a"><collision><geometry><box size=".3 .2 .1"/></geometry></collision></link>
            <link name="b"><collision><geometry><box size=".1 .2 .3"/></geometry></collision></link>
            <joint name="base" type="prismatic">
                <parent link="world"/><child link="a"/><axis xyz="1 0 0"/>
                <limit lower="-.3" upper=".04"/><dynamics damping="3" friction=".11"/>
            </joint>
            <joint name="tip" type="prismatic">
                <parent link="a"/><child link="b"/><origin xyz=".4 0 0"/><axis xyz=".6 .8 0"/>
                <limit lower="-.03" upper=".03"/><mimic joint="base" multiplier="-.31" offset=".009"/>
                <dynamics damping="7" friction=".07"/>
            </joint>
        </robot>"#;
        for (entry, template, qpos, qvel) in [
            (
                "cg.xml",
                mjcf,
                &[0.025, -0.017, 0.001, 0.026][..],
                &[0.14, 0.21, -0.12, 0.31][..],
            ),
            ("cg.urdf", urdf, &[0.047, -0.033][..], &[0.18, -0.23][..]),
        ] {
            for integrator in ["Euler", "discrete"] {
                for (cone, jacobian) in [("pyramidal", "dense"), ("elliptic", "sparse")] {
                    let mut initial = Vec::new();
                    for iterations in ["0", "1", "2", "8"] {
                        let xml = template
                            .replace("SOLVER", solver)
                            .replace("INTEGRATOR", integrator)
                            .replace("ITERATIONS", iterations)
                            .replace("NOSLIP", &noslip.to_string())
                            .replace("CONE", cone)
                            .replace("JACOBIAN", jacobian)
                            .replace(
                                "WARMSTART",
                                if solver == "PGS" && jacobian == "sparse" {
                                    "disable"
                                } else {
                                    "enable"
                                },
                            );
                        let native = library.load_bundle(entry, xml.as_bytes(), &assets).unwrap();
                        let model = Model::from_bytes(entry, xml.as_bytes(), &assets).unwrap();
                        let bytes = model.to_hermetic_mjb().unwrap();
                        let exported = library.load_mjb(&bytes).unwrap();
                        let imported = Model::from_bytes(
                            "cg.mjb",
                            &native.to_hermetic_mjb().unwrap(),
                            &assets,
                        )
                        .unwrap();
                        let compiled = crate::mjb::read(&bytes).unwrap();
                        assert_eq!(compiled.solver, expected_solver);
                        assert_eq!(compiled.noslip_iterations, noslip);
                        assert_eq!(compiled.noslip_tolerance, 0.00003);
                        let mut native =
                            [native.make_data().unwrap(), exported.make_data().unwrap()];
                        let mut rust = [model.make_data().unwrap(), imported.make_data().unwrap()];
                        for data in &mut native {
                            data.qpos_mut().copy_from_slice(qpos);
                            data.qvel_mut().copy_from_slice(qvel);
                        }
                        for data in &mut rust {
                            data.qpos_mut().copy_from_slice(qpos);
                            data.qvel_mut().copy_from_slice(qvel);
                        }
                        let compare = |actual: &[f64], expected: &[f64], context: &str| {
                            assert_eq!(actual.len(), expected.len());
                            assert!(
                                actual
                                    .iter()
                                    .zip(expected)
                                    .all(|(a, b)| (a - b).abs() < 2e-6),
                                "{context}, {entry}, {solver}, {integrator}, {cone}, iterations={iterations}: {actual:?} vs {expected:?}"
                            );
                        };
                        let steps = if iterations == "0" { 1 } else { 8 };
                        for step in 0..steps {
                            native.iter_mut().for_each(|data| data.step());
                            compare(native[1].qacc(), native[0].qacc(), "exported acceleration");
                            if step == 0 {
                                initial.push(native[0].qacc().to_vec());
                            }
                            for data in &mut rust {
                                data.step().unwrap();
                                if data
                                    .qacc()
                                    .iter()
                                    .zip(native[0].qacc())
                                    .any(|(actual, expected)| (actual - expected).abs() >= 2e-6)
                                {
                                    panic!(
                                        "solver mismatch {entry} {solver} {integrator} {cone}/{jacobian} iterations={iterations} step={step}: qacc native/rust {:?}/{:?}; smooth native/rust {:?}/{:?}; contacts native/rust {:?}/{:?}; constraint force native/rust {:?}/{:?}; residual native/rust {:?}/{:?}; metadata native/rust {:?}/{:?}; iterations native/rust {:?}/{:?}",
                                        native[0].qacc(),
                                        data.qacc(),
                                        native[0].smooth_acceleration_trace(),
                                        data.smooth_acceleration_trace(),
                                        native[0].contact_trace(),
                                        data.contact_trace(),
                                        native[0].constraint_force_trace(),
                                        data.constraint_force_trace(),
                                        native[0].constraint_residual_trace(),
                                        data.constraint_residual_trace(),
                                        native[0].constraint_metadata_trace(),
                                        data.constraint_metadata_trace(),
                                        native[0].solver_iterations_trace(),
                                        data.solver_iterations_trace(),
                                    );
                                }
                                compare(
                                    data.qacc(),
                                    native[0].qacc(),
                                    &format!("step {step} acceleration"),
                                );
                                compare(
                                    data.qvel(),
                                    native[0].qvel(),
                                    &format!("step {step} velocity"),
                                );
                                compare(
                                    data.qpos(),
                                    native[0].qpos(),
                                    &format!("step {step} position"),
                                );
                                compare(
                                    data.sensordata(),
                                    native[0].sensordata(),
                                    "constraint sensors",
                                );
                            }
                        }
                    }
                    assert!(initial.windows(2).take(2).any(|pair| {
                        pair[0]
                            .iter()
                            .zip(&pair[1])
                            .any(|(a, b)| (a - b).abs() > 1e-4)
                    }));
                }
            }
        }
    }

    #[test]
    fn elliptic_cones_match_native_newton_and_round_trip_through_mjb() {
        compare_elliptic_solver("Newton", 0);
    }

    #[test]
    fn elliptic_cones_match_native_pgs_and_round_trip_through_mjb() {
        compare_elliptic_solver("PGS", 0);
    }

    #[test]
    fn elliptic_noslip_matches_native_for_sliding_spinning_and_rolling() {
        compare_elliptic_solver("Newton", 6);
    }

    fn compare_elliptic_solver(solver: &str, noslip: u32) {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let template = r#"<mujoco>
            <option solver="SOLVER" integrator="INTEGRATOR" cone="elliptic" gravity="0 0 -3" timestep=".004"
                    tolerance="1e-15" impratio="2.1" noslip_iterations="NOSLIP">
                <flag diagexact="EXACT"/>
            </option>
            <worldbody>
                <geom name="floor" type="plane" size="0 0 .1" adhesion="1.6"
                    surfacevel=".13 -.08 .1 .1 .2 -.5"/>
                <body pos=".09 .11 .097">
                    <joint type="free" damping=".04" armature=".008"/>
                    <geom name="ball" size=".1" mass="1.3"/>
                </body>
            </worldbody>
            <contact>
                <pair geom1="floor" geom2="ball" condim="DIM" adhesion="2.2"
                    friction=".43 .71 .023 .003 .006" solref=".013 1.1" solreffriction=".037 .8"/>
            </contact>
        </mujoco>"#;
        let mut saw_noslip_effect = false;
        for integrator in ["Euler", "implicitfast", "discrete"] {
            for exact in ["disable", "enable"] {
                for dimension in ["3", "4", "6"] {
                    let xml = template
                        .replace("NOSLIP", &noslip.to_string())
                        .replace("SOLVER", solver)
                        .replace("INTEGRATOR", integrator)
                        .replace("EXACT", exact)
                        .replace("DIM", dimension);
                    let native = library
                        .load_bundle("cone.xml", xml.as_bytes(), &assets)
                        .unwrap();
                    let baseline = (noslip > 0).then(|| {
                        let xml = xml.replace(
                            &format!(r#"noslip_iterations="{noslip}""#),
                            r#"noslip_iterations="0""#,
                        );
                        library
                            .load_bundle("cone.xml", xml.as_bytes(), &assets)
                            .unwrap()
                    });
                    let rust = Model::from_xml(&xml, &assets).unwrap();
                    let native_mjb = native.to_hermetic_mjb().unwrap();
                    let rust_mjb = rust.to_hermetic_mjb().unwrap();
                    let imported = Model::from_bytes("cone.mjb", &native_mjb, &assets).unwrap();
                    let exported = library.load_mjb(&rust_mjb).unwrap();
                    assert!(crate::mjb::read(&rust_mjb).unwrap().contacts.elliptic);
                    let compare = |actual: &[f64], expected: &[f64], context: &str| {
                        assert_eq!(actual.len(), expected.len());
                        assert!(
                            actual
                                .iter()
                                .zip(expected)
                                .all(|(a, b)| (a - b).abs() < 2e-6),
                            "{context}, {integrator}, dim={dimension}, exact={exact}: {actual:?} vs {expected:?}"
                        );
                    };
                    for velocity in [
                        [0.01, -0.005, -0.65, 0.01, 0.02, -0.04],
                        [0.42, -0.18, -0.08, 0.23, -0.52, 1.1],
                        [0.01, -0.005, 0.65, 0.01, 0.02, -0.04],
                    ] {
                        let mut native_data = native.make_data().unwrap();
                        let mut exported_data = exported.make_data().unwrap();
                        let mut rust_data =
                            [rust.make_data().unwrap(), imported.make_data().unwrap()];
                        for data in [&mut native_data, &mut exported_data] {
                            data.qvel_mut().copy_from_slice(&velocity);
                        }
                        for data in &mut rust_data {
                            data.qvel_mut().copy_from_slice(&velocity);
                        }
                        native_data.forward();
                        if let Some(baseline) = &baseline {
                            let mut baseline = baseline.make_data().unwrap();
                            baseline.qvel_mut().copy_from_slice(&velocity);
                            baseline.forward();
                            saw_noslip_effect |= baseline
                                .qacc()
                                .iter()
                                .zip(native_data.qacc())
                                .any(|(a, b)| (a - b).abs() > 1e-4);
                        }
                        for data in &mut rust_data {
                            data.forward().unwrap();
                            compare(data.qacc(), native_data.qacc(), "forward");
                        }
                        for _ in 0..8 {
                            native_data.step();
                            exported_data.step();
                            compare(
                                exported_data.qacc(),
                                native_data.qacc(),
                                "exported acceleration",
                            );
                            for data in &mut rust_data {
                                data.step().unwrap();
                                compare(data.qacc(), native_data.qacc(), "step acceleration");
                                compare(data.qvel(), native_data.qvel(), "step velocity");
                                compare(data.qpos(), native_data.qpos(), "step position");
                            }
                        }
                    }
                }
            }
        }
        assert!(noslip == 0 || saw_noslip_effect);
    }

    #[test]
    fn urdf_elliptic_contact_matches_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let urdf = r#"<robot name="elliptic">
            <mujoco><option cone="elliptic" timestep=".004" tolerance="1e-15"/></mujoco>
            <link name="ground"><collision>
                <origin xyz="0 0 -.08"/><geometry><box size="2 2 .16"/></geometry>
            </collision></link>
            <link name="ball"><collision><geometry><sphere radius=".1"/></geometry></collision></link>
            <joint name="ball_joint" type="floating">
                <parent link="ground"/><child link="ball"/><origin xyz=".07 -.03 .097"/>
            </joint>
        </robot>"#;
        let native = library
            .load_bundle("cone.urdf", urdf.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_bytes("cone.urdf", urdf.as_bytes(), &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        let velocity = [0.31, -0.26, -0.04, 0.37, 0.16, 0.42];
        native.qvel_mut().copy_from_slice(&velocity);
        rust.qvel_mut().copy_from_slice(&velocity);
        for _ in 0..12 {
            native.step();
            rust.step().unwrap();
            for (actual, expected) in [
                (rust.qacc(), native.qacc()),
                (rust.qvel(), native.qvel()),
                (rust.qpos(), native.qpos()),
            ] {
                assert_eq!(actual.len(), expected.len());
                assert!(
                    actual
                        .iter()
                        .zip(expected)
                        .all(|(a, b)| (a - b).abs() < 1e-6),
                    "{actual:?} vs {expected:?}"
                );
            }
        }
    }

    #[test]
    fn exact_constraint_diagonal_matches_native_for_contact_and_urdf() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let mjcf = r#"<mujoco>
            <option gravity="0 0 -2" jacobian="JACOBIAN" impratio="1.7"><flag diagexact="EXACT"/></option>
            <worldbody>
                <geom name="floor" type="plane" size="0 0 .1"/>
                <body>
                    <joint type="slide" axis="1 0 0" armature=".2"/>
                    <joint type="slide" axis="0 1 0" armature="2"/>
                    <joint type="slide" axis="0 0 1" armature=".7"/>
                    <geom name="ball" type="sphere" size=".1" mass="1.2"/>
                </body>
            </worldbody>
            <contact><pair geom1="floor" geom2="ball" condim="CONDIM" friction=".46 .73 .02 .003 .004"/></contact>
        </mujoco>"#;
        let urdf = r#"<robot name="articulated">
            <mujoco><option gravity=".1 .2 -2" jacobian="JACOBIAN">
                <flag diagexact="EXACT" contact="disable"/>
            </option></mujoco>
            <link name="world"/>
            <link name="arm"><collision><origin xyz=".15 -.05 .08"/>
                <geometry><box size=".3 .2 .1"/></geometry>
            </collision></link>
            <link name="finger"><collision><origin xyz=".12 .07 -.1"/>
                <geometry><box size=".12 .18 .16"/></geometry>
            </collision></link>
            <joint name="base" type="revolute">
                <parent link="world"/><child link="arm"/><axis xyz="-.2 .7 .4"/>
                <limit lower="-.7" upper=".14"/>
            </joint>
            <joint name="tip" type="revolute">
                <parent link="arm"/><child link="finger"/>
                <origin xyz=".29 .12 .19" rpy=".03 .16 -.09"/><axis xyz=".1 .65 -.34"/>
                <mimic joint="base" multiplier="-.39" offset=".015"/>
                <dynamics friction=".021"/>
            </joint>
        </robot>"#;
        for (entry, source, qpos, qvel) in [
            (
                "contact.xml",
                mjcf.replace("CONDIM", "1"),
                &[0.004, -0.012, 0.097][..],
                &[0.18, 0.25, -0.08][..],
            ),
            (
                "contact.xml",
                mjcf.replace("CONDIM", "3"),
                &[0.004, -0.012, 0.097][..],
                &[0.18, 0.25, -0.08][..],
            ),
            (
                "articulated.urdf",
                urdf.to_owned(),
                &[0.145, -0.061][..],
                &[0.08, -0.024][..],
            ),
        ] {
            for jacobian in ["dense", "sparse"] {
                let mut initial = Vec::new();
                for exact in ["disable", "enable"] {
                    let xml = source.replace("EXACT", exact).replace("JACOBIAN", jacobian);
                    let native = library.load_bundle(entry, xml.as_bytes(), &assets).unwrap();
                    let model = Model::from_bytes(entry, xml.as_bytes(), &assets).unwrap();
                    let rust_bytes = model.to_hermetic_mjb().unwrap();
                    let native_bytes = native.to_hermetic_mjb().unwrap();
                    let exported = library.load_mjb(&rust_bytes).unwrap();
                    let imported = Model::from_bytes("exact.mjb", &native_bytes, &assets).unwrap();
                    for image in [&rust_bytes, &native_bytes] {
                        assert_eq!(
                            crate::mjb::read(image).unwrap().exact_constraint_diagonal,
                            exact == "enable"
                        );
                    }
                    let mut native = [native.make_data().unwrap(), exported.make_data().unwrap()];
                    let mut rust = [model.make_data().unwrap(), imported.make_data().unwrap()];
                    for data in &mut native {
                        data.qpos_mut().copy_from_slice(qpos);
                        data.qvel_mut().copy_from_slice(qvel);
                    }
                    for data in &mut rust {
                        data.qpos_mut().copy_from_slice(qpos);
                        data.qvel_mut().copy_from_slice(qvel);
                    }
                    let compare = |actual: &[f64], expected: &[f64]| {
                        assert_eq!(actual.len(), expected.len());
                        assert!(
                            actual
                                .iter()
                                .zip(expected)
                                .all(|(a, b)| (a - b).abs() < 1e-8),
                            "{entry}, {jacobian}, {exact}: {actual:?} vs {expected:?}"
                        );
                    };
                    for step in 0..12 {
                        native.iter_mut().for_each(|data| data.step());
                        compare(native[1].qacc(), native[0].qacc());
                        if step == 0 {
                            initial.push(native[0].qacc().to_vec());
                        }
                        for data in &mut rust {
                            data.step().unwrap();
                            compare(data.qacc(), native[0].qacc());
                            compare(data.qvel(), native[0].qvel());
                        }
                    }
                }
                assert!(
                    initial[0]
                        .iter()
                        .zip(&initial[1])
                        .any(|(a, b)| (a - b).abs() > 1e-5)
                );
            }
        }
    }

    #[test]
    fn contact_overrides_match_native_for_implicit_and_explicit_pairs() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let model = r#"<mujoco>
            <option gravity="0 0 -2" o_margin=".017" o_solref=".04 .85"
                    o_solimp=".77 .93 .027 .35 2" o_friction=".46 .73 .02 .003 .004">
                <flag override="OVERRIDE"/>
            </option>
            <worldbody>
                <geom name="floor" type="plane" size="0 0 .1" margin=".001" friction=".15 .01 .003"/>
                <body>
                    <joint type="slide" axis="1 0 0"/>
                    <joint type="slide" axis="0 1 0"/>
                    <joint type="slide" axis="0 0 1"/>
                    <geom name="ball" type="sphere" size=".1" mass="1.2" margin=".001"/>
                </body>
            </worldbody>
            PAIR
        </mujoco>"#;
        let pair = r#"<contact><pair geom1="floor" geom2="ball" condim="3" margin=".003" gap=".004"
            friction=".25 .25 .001 .001 .001" solref=".05 .95"/></contact>"#;
        let mut initial_accelerations = Vec::new();
        for pair in ["", pair] {
            for status in ["disable", "enable"] {
                let xml = model.replace("OVERRIDE", status).replace("PAIR", pair);
                let upstream = library
                    .load_bundle("override.xml", xml.as_bytes(), &assets)
                    .unwrap();
                let source = Model::from_xml(&xml, &assets).unwrap();
                let rust_mjb = source.to_hermetic_mjb().unwrap();
                let exported = library.load_mjb(&rust_mjb).unwrap();
                let native_mjb = upstream.to_hermetic_mjb().unwrap();
                let reloaded = Model::from_bytes("override.mjb", &native_mjb, &assets).unwrap();
                for image in [&rust_mjb, &native_mjb] {
                    let model = crate::mjb::read(image).unwrap();
                    let parameters = &model.contacts.overrides;
                    assert_eq!(parameters.enabled, status == "enable");
                    assert_eq!(parameters.softness.margin, 0.017);
                    assert_eq!(parameters.softness.reference, [0.04, 0.85]);
                    assert_eq!(parameters.softness.impedance, [0.77, 0.93, 0.027, 0.35, 2.]);
                    assert_eq!(parameters.friction, [0.46, 0.73, 0.02, 0.003, 0.004]);
                }
                let mut native = [upstream.make_data().unwrap(), exported.make_data().unwrap()];
                let mut rust = [source.make_data().unwrap(), reloaded.make_data().unwrap()];
                for data in &mut native {
                    data.qpos_mut().copy_from_slice(&[0.004, -0.012, 0.108]);
                    data.qvel_mut().copy_from_slice(&[0.18, 0.25, -0.08]);
                }
                for data in &mut rust {
                    data.qpos_mut().copy_from_slice(&[0.004, -0.012, 0.108]);
                    data.qvel_mut().copy_from_slice(&[0.18, 0.25, -0.08]);
                }
                let compare = |actual: &[f64], expected: &[f64]| {
                    assert!(
                        actual
                            .iter()
                            .zip(expected)
                            .all(|(a, b)| (a - b).abs() < 1e-8),
                        "{status}, {pair}: {actual:?} vs {expected:?}"
                    );
                };
                for step in 0..15 {
                    native.iter_mut().for_each(|data| data.forward());
                    compare(native[1].qacc(), native[0].qacc());
                    for data in &mut rust {
                        data.forward().unwrap();
                        compare(data.qacc(), native[0].qacc());
                    }
                    if step == 0 {
                        initial_accelerations.push(native[0].qacc().to_vec());
                    }
                    native.iter_mut().for_each(|data| data.step());
                    for data in &mut rust {
                        data.step().unwrap();
                        compare(data.qvel(), native[0].qvel());
                    }
                }
            }
        }
        assert_eq!(initial_accelerations[0], [0., 0., -2.]);
        assert_ne!(initial_accelerations[0], initial_accelerations[1]);
        assert_eq!(initial_accelerations[0], initial_accelerations[2]);
        assert_eq!(initial_accelerations[1], initial_accelerations[3]);
    }

    #[test]
    fn refsafe_changes_urdf_joint_limits_like_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let model = r#"<robot name="limited">
            <mujoco><option timestep=".019" gravity="0 0 0"><flag refsafe="REFSAFE"/></option></mujoco>
            <link name="world"/>
            <link name="arm"><collision><geometry><sphere radius=".09"/></geometry></collision></link>
            <joint name="slide" type="prismatic">
                <parent link="world"/><child link="arm"/><limit lower="-.2" upper=".1"/>
            </joint>
        </robot>"#;
        let mut accelerations = Vec::new();
        for status in ["enable", "disable"] {
            let xml = model.replace("REFSAFE", status);
            let upstream = library
                .load_bundle("limits.urdf", xml.as_bytes(), &assets)
                .unwrap();
            let source = Model::from_bytes("limits.urdf", xml.as_bytes(), &assets).unwrap();
            let rust_mjb = source.to_hermetic_mjb().unwrap();
            let native_mjb = upstream.to_hermetic_mjb().unwrap();
            for image in [&rust_mjb, &native_mjb] {
                assert_eq!(
                    crate::mjb::read(image).unwrap().reference_safety,
                    status == "enable"
                );
            }
            let exported = library.load_mjb(&rust_mjb).unwrap();
            let reloaded = Model::from_bytes("limits.mjb", &native_mjb, &assets).unwrap();
            let mut native = [upstream.make_data().unwrap(), exported.make_data().unwrap()];
            let mut rust = [source.make_data().unwrap(), reloaded.make_data().unwrap()];
            for data in &mut native {
                data.qpos_mut()[0] = 0.107;
                data.qvel_mut()[0] = 0.015;
                data.forward();
            }
            for data in &mut rust {
                data.qpos_mut()[0] = 0.107;
                data.qvel_mut()[0] = 0.015;
                data.forward().unwrap();
                assert!((data.qacc()[0] - native[0].qacc()[0]).abs() < 1e-9);
            }
            assert!((native[1].qacc()[0] - native[0].qacc()[0]).abs() < 1e-9);
            accelerations.push(native[0].qacc()[0]);
        }
        assert!(accelerations[1] < accelerations[0]);
    }

    #[test]
    fn actuation_flags_and_groups_match_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let source = r#"<mujoco>
            <option integrator="INTEGRATOR" actuatorgroupdisable="GROUPS">
                <flag contact="disable" FLAGS/>
            </option>
            <worldbody>
                <body gravcomp=".7">
                    <joint name="slider" type="slide" axis="0 0 1" actuatorgravcomp="true"/>
                    <geom size=".1" mass="1.35"/>
                </body>
            </worldbody>
            <actuator>
                <position name="filtered" joint="slider" group="2" kp="4" kv="1.5" timeconst=".04"
                    ctrlrange="-.15 .14" damping=".3" armature=".21"/>
                <motor name="direct" joint="slider" group="30" ctrlrange="-.4 .2" forcerange="-.7 .6"/>
                <motor name="extra" joint="slider" group="31" ctrlrange="-.2 .1"/>
            </actuator>
        </mujoco>"#;
        for integrator in ["Euler", "implicitfast", "RK4"] {
            let mut initial_forces = Vec::new();
            for (groups, flags) in [
                ("", ""),
                ("", r#"clampctrl="disable""#),
                ("2", ""),
                ("2 30 2", ""),
                ("", r#"actuation="disable""#),
            ] {
                let xml = source
                    .replace("INTEGRATOR", integrator)
                    .replace("GROUPS", groups)
                    .replace("FLAGS", flags);
                let reference = library
                    .load_bundle("actuators.xml", xml.as_bytes(), &assets)
                    .unwrap();
                let rust = Model::from_xml(&xml, &assets).unwrap();
                let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
                let reloaded = Model::from_bytes(
                    "actuators.mjb",
                    &reference.to_hermetic_mjb().unwrap(),
                    &assets,
                )
                .unwrap();
                let mut native = [
                    reference.make_data().unwrap(),
                    exported.make_data().unwrap(),
                ];
                let mut rust = [rust.make_data().unwrap(), reloaded.make_data().unwrap()];
                for data in &mut native {
                    data.qpos_mut()[0] = 0.08;
                    data.qvel_mut()[0] = -0.23;
                    data.ctrl_mut().copy_from_slice(&[0.7, 0.52, 0.26]);
                    data.set_state(State::Activation, &[0.17]).unwrap();
                }
                for data in &mut rust {
                    data.qpos_mut()[0] = 0.08;
                    data.qvel_mut()[0] = -0.23;
                    data.ctrl_mut().copy_from_slice(&[0.7, 0.52, 0.26]);
                    data.set_state(State::Activation, &[0.17]).unwrap();
                }
                let compare = |actual: &[f64], expected: &[f64]| {
                    assert_eq!(actual.len(), expected.len());
                    assert!(
                        actual
                            .iter()
                            .zip(expected)
                            .all(|(a, b)| (a - b).abs() < 1e-9),
                        "{integrator}, {groups}, {flags}: {actual:?} vs {expected:?}"
                    );
                };
                for step in 0..12 {
                    native.iter_mut().for_each(|data| data.forward());
                    for data in &mut rust {
                        data.forward().unwrap();
                        compare(data.qacc(), native[0].qacc());
                        compare(data.actuator_force(), native[0].actuator_force());
                    }
                    compare(native[1].actuator_force(), native[0].actuator_force());
                    if step == 0 {
                        initial_forces.push(native[0].actuator_force().to_vec());
                    }
                    native.iter_mut().for_each(|data| data.step());
                    for data in &mut rust {
                        data.step().unwrap();
                        compare(data.qpos(), native[0].qpos());
                        compare(data.qvel(), native[0].qvel());
                        compare(
                            &data.state(State::Activation),
                            &native[0].state(State::Activation),
                        );
                    }
                    if !groups.is_empty() || flags.contains("actuation=") {
                        assert_eq!(native[0].state(State::Activation), [0.17]);
                    }
                }
            }
            assert_ne!(initial_forces[0], initial_forces[1]);
            assert_eq!(initial_forces[2], [0., 0.2, 0.1]);
            assert_eq!(initial_forces[3], [0., 0., 0.1]);
            assert_eq!(initial_forces[4], [0.; 3]);
        }
    }

    #[test]
    fn attached_urdf_actuator_groups_follow_native_conflict_policy() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::from([(
            "arm.urdf".into(),
            br#"<robot name="arm">
                <mujoco><option actuatorgroupdisable="2 30"/></mujoco>
                <link name="world"/>
                <link name="arm"><collision><geometry><sphere radius=".09"/></geometry></collision></link>
                <joint name="slide" type="prismatic"><parent link="world"/><child link="arm"/></joint>
            </robot>"#.to_vec(),
        )]);
        let xml = r#"<mujoco>
            <compiler conflict="POLICY"/>
            <option actuatorgroupdisable="0 2"><flag contact="disable"/></option>
            <asset><model file="arm.urdf"/></asset>
            <worldbody><attach model="arm" prefix="part_"/></worldbody>
            <actuator>
                <motor joint="part_slide" group="0"/>
                <motor joint="part_slide" group="2"/>
                <motor joint="part_slide" group="30"/>
            </actuator>
        </mujoco>"#;
        for policy in ["warning", "merge", "error"] {
            let xml = xml.replace("POLICY", policy);
            let native = library.load_bundle("assembly.xml", xml.as_bytes(), &assets);
            let rust = Model::from_xml(&xml, &assets);
            let Ok(native) = native else {
                assert!(rust.is_err(), "{policy}");
                continue;
            };
            let rust = rust.unwrap();
            let native_bytes = native.to_hermetic_mjb().unwrap();
            let rust_bytes = rust.to_hermetic_mjb().unwrap();
            let mask = if policy == "merge" {
                1 | 4 | (1 << 30)
            } else {
                1 | 4
            };
            for image in [&native_bytes, &rust_bytes] {
                assert_eq!(
                    crate::mjb::read(image).unwrap().disabled_actuator_groups,
                    mask,
                    "{policy}"
                );
            }
            let mut native = native.make_data().unwrap();
            let mut rust = rust.make_data().unwrap();
            native.ctrl_mut().copy_from_slice(&[0.2, -0.3, 0.5]);
            rust.ctrl_mut().copy_from_slice(&[0.2, -0.3, 0.5]);
            native.forward();
            rust.forward().unwrap();
            assert_eq!(rust.actuator_force(), native.actuator_force(), "{policy}");
        }
    }

    #[test]
    fn spring_and_damping_flags_match_native_mjcf_and_urdf() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let mjcf = r#"<mujoco>
            <option integrator="INTEGRATOR" timestep=".007" gravity=".3 -.4 -3">
                <flag contact="disable" FLAGS/>
            </option>
            <worldbody>
                <body gravcomp=".62">
                    <joint name="first" type="slide" axis=".6 -.1 1" stiffness="12" springref=".13"
                           damping="4" armature=".26"/>
                    <geom size=".09" mass="2"/>
                    <body pos=".1 .2 .3">
                        <joint name="second" type="hinge" stiffness="3" springref="4" damping=".7"/>
                        <geom type="box" size=".11 .16 .08" pos=".25 .03 .06" mass="1.5"/>
                    </body>
                </body>
            </worldbody>
            <tendon><fixed name="spring" stiffness="2 .5 .7" damping="3 .2 .1" springlength="-.07 .03"
                armature=".18"><joint joint="first" coef=".7"/><joint joint="second" coef="-.8"/></fixed></tendon>
            <actuator>
                <position joint="first" damping="3 .2 .4" armature=".12" kp="8" kv="2"/>
                <motor tendon="spring" damping=".7 .3 .2" armature=".08"/>
            </actuator>
        </mujoco>"#;
        let urdf = r#"<robot name="damped URDF">
            <mujoco><option integrator="INTEGRATOR" timestep=".007" gravity=".3 -.4 -3">
                <flag contact="disable" FLAGS/>
            </option></mujoco>
            <link name="world"/>
            <link name="slider">
                <collision><geometry><sphere radius=".09"/></geometry></collision>
            </link>
            <link name="arm">
                <collision><origin xyz=".25 .03 .06"/><geometry><box size=".22 .32 .16"/></geometry></collision>
            </link>
            <joint name="first" type="prismatic">
                <parent link="world"/><child link="slider"/><axis xyz=".6 -.1 1"/><dynamics damping="4"/>
            </joint>
            <joint name="second" type="revolute">
                <parent link="slider"/><child link="arm"/><origin xyz=".1 .2 .3"/><dynamics damping=".7"/>
            </joint>
        </robot>"#;
        for (entry, source) in [("flags.xml", mjcf), ("flags.urdf", urdf)] {
            for integrator in ["Euler", "implicitfast"] {
                let mut results = Vec::new();
                for flags in [
                    "",
                    r#"spring="disable""#,
                    r#"damper="disable""#,
                    r#"spring="disable" damper="disable""#,
                    r#"eulerdamp="disable""#,
                ] {
                    let xml = source
                        .replace("INTEGRATOR", integrator)
                        .replace("FLAGS", flags);
                    let reference = library.load_bundle(entry, xml.as_bytes(), &assets).unwrap();
                    let rust = Model::from_bytes(entry, xml.as_bytes(), &assets).unwrap();
                    let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
                    let reloaded = Model::from_bytes(
                        "flags.mjb",
                        &reference.to_hermetic_mjb().unwrap(),
                        &assets,
                    )
                    .unwrap();
                    let mut native = [
                        reference.make_data().unwrap(),
                        exported.make_data().unwrap(),
                    ];
                    let mut rust = [rust.make_data().unwrap(), reloaded.make_data().unwrap()];
                    for data in &mut native {
                        data.qpos_mut().copy_from_slice(&[0.23, -0.31]);
                        data.qvel_mut().copy_from_slice(&[0.47, -0.53]);
                    }
                    for data in &mut rust {
                        data.qpos_mut().copy_from_slice(&[0.23, -0.31]);
                        data.qvel_mut().copy_from_slice(&[0.47, -0.53]);
                    }
                    if entry == "flags.xml" {
                        for data in &mut native {
                            data.ctrl_mut().copy_from_slice(&[0.09, -0.7]);
                        }
                        for data in &mut rust {
                            data.ctrl_mut().copy_from_slice(&[0.09, -0.7]);
                        }
                    }
                    let compare = |actual: &[f64], expected: &[f64]| {
                        assert_eq!(actual.len(), expected.len());
                        assert!(
                            actual
                                .iter()
                                .zip(expected)
                                .all(|(a, b)| (a - b).abs() < 1e-8),
                            "{entry}, {integrator}, {flags}: {actual:?} vs {expected:?}"
                        );
                    };
                    for step in 0..15 {
                        native.iter_mut().for_each(|data| data.forward());
                        for data in &mut rust {
                            data.forward().unwrap();
                            compare(data.qacc(), native[0].qacc());
                        }
                        compare(native[1].qacc(), native[0].qacc());
                        let first_acc = native[0].qacc().to_vec();
                        native.iter_mut().for_each(|data| data.step());
                        for data in &mut rust {
                            data.step().unwrap();
                            compare(data.qpos(), native[0].qpos());
                            compare(data.qvel(), native[0].qvel());
                        }
                        compare(native[1].qvel(), native[0].qvel());
                        if step == 0 {
                            results.push((first_acc, native[0].qvel().to_vec()));
                        }
                    }
                }
                assert_ne!(results[0].0, results[2].0);
                assert_eq!(results[0].0, results[4].0);
                if integrator == "Euler" {
                    assert_ne!(results[0].1, results[4].1);
                } else {
                    assert_eq!(results[0].1, results[4].1);
                }
                if entry == "flags.xml" {
                    assert_ne!(results[0].0, results[1].0);
                    assert_ne!(results[2].0, results[3].0);
                }
            }
        }
    }
}

#[cfg(all(
    test,
    feature = "rust-engine",
    feature = "native-bindings",
    not(target_arch = "wasm32")
))]
mod urdf_tests {
    use super::*;

    #[test]
    fn urdf_fixed_link_fusion_preserves_native_fluid_forces() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        for (density, adapter_id) in [("0", None), ("1.2", Some(2))] {
            let urdf = format!(
                r#"<robot name="fluid vessel">
                    <mujoco><option density="{density}" wind=".3 -.1 .05"/></mujoco>
                    <link name="world"/>
                    <link name="hull">
                        <collision><geometry><box size=".32 .15 .14"/></geometry></collision>
                    </link>
                    <link name="adapter">
                        <collision><geometry><sphere radius=".075"/></geometry></collision>
                    </link>
                    <link name="marker"/>
                    <joint name="drive" type="continuous">
                        <parent link="world"/><child link="hull"/><axis xyz="0 1 0"/>
                    </joint>
                    <joint name="adapter_mount" type="fixed">
                        <parent link="hull"/><child link="adapter"/><origin xyz=".28 0 .1"/>
                    </joint>
                    <joint name="marker_mount" type="fixed">
                        <parent link="adapter"/><child link="marker"/><origin xyz="0 0 .1"/>
                    </joint>
                </robot>"#
            );
            let native = library
                .load_bundle("vessel.urdf", urdf.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_bytes("vessel.urdf", urdf.as_bytes(), &assets).unwrap();
            let native_import = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
            let rust_import =
                Model::from_bytes("vessel.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                    .unwrap();
            for body_names in [native.scene().bodies, native_import.scene().bodies] {
                assert_eq!(
                    body_names.iter().position(|body| body.0 == "adapter"),
                    adapter_id
                );
                assert!(!body_names.iter().any(|body| body.0 == "marker"));
            }
            for model in [&rust, &rust_import] {
                assert_eq!(model.body_id("adapter"), adapter_id);
                assert_eq!(model.body_id("marker"), None);
            }
            let mut reference = native.make_data().unwrap();
            let mut exported = native_import.make_data().unwrap();
            let mut rust = rust.make_data().unwrap();
            let mut imported = rust_import.make_data().unwrap();
            for qvel in [
                reference.qvel_mut(),
                exported.qvel_mut(),
                rust.qvel_mut(),
                imported.qvel_mut(),
            ] {
                qvel[0] = 3.;
            }
            for _ in 0..5 {
                reference.forward();
                exported.forward();
                rust.forward().unwrap();
                imported.forward().unwrap();
                for qacc in [exported.qacc(), rust.qacc(), imported.qacc()] {
                    assert!((qacc[0] - reference.qacc()[0]).abs() < 1e-9);
                }
                reference.step();
                exported.step();
                rust.step().unwrap();
                imported.step().unwrap();
            }
        }
    }

    #[test]
    fn ellipsoid_fluid_forces_match_native_and_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let source = r#"<mujoco>
            <compiler fusestatic="false" alignfree="false"/>
            <option integrator="INTEGRATOR" wind=".21 -.18 .33" density="13.5"
                    viscosity=".29" gravity="0 0 0" timestep=".003">
                <flag contact="disable"/>
            </option>
            <worldbody>
                <body name="hull" pos=".2 -.11 .61" quat=".96 .11 -.14 .2">
                    <freejoint/>
                    <geom type="ellipsoid" size=".15 .071 .096" pos=".04 -.03 .055"
                          quat=".91 .08 .23 -.21" mass="1.2"
                          fluidshape="ellipsoid" fluidcoef=".63 .18 1.1 1.0 .92"/>
                    <geom type="sphere" size=".11" pos="-.1 .03 .1" mass=".43"/>
                    <body pos=".16 .08 -.04" quat=".97 .03 -.15 .13">
                        <geom type="capsule" size=".057 .125" mass=".44" fluidshape="ellipsoid"/>
                    </body>
                </body>
                <body name="arm" pos="-.4 .15 .3" quat=".91 .17 -.25 .21">
                    <joint axis="1 .4 -.2" pos=".027 -.032 .024" damping=".15"/>
                    <geom type="cylinder" size=".063 .12" pos=".03 .08 -.06" mass=".5"
                          fluidshape="ellipsoid" fluidcoef=".7 .1 1.4 .66 .8"/>
                    <body pos=".22 -.04 .12">
                        <joint axis=".02 .15 .85" pos="-.02 .04 .08" damping=".06"/>
                        <geom type="box" size=".12 .045 .07" pos=".06 .084 -.11" mass=".7"
                              fluidshape="ellipsoid"/>
                    </body>
                </body>
            </worldbody>
        </mujoco>"#;
        for integrator in ["Euler", "RK4", "implicit", "implicitfast", "discrete"] {
            let xml = source.replace("INTEGRATOR", integrator);
            let native = library
                .load_bundle("fluid.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_bytes("fluid.xml", xml.as_bytes(), &assets).unwrap();
            let native_bytes = native.to_hermetic_mjb().unwrap();
            let rust_bytes = rust.to_hermetic_mjb().unwrap();
            let from_native = Model::from_bytes("fluid.mjb", &native_bytes, &assets).unwrap();
            let from_rust = library.load_mjb(&rust_bytes).unwrap();
            let compare = |actual: &[f64], expected: &[f64], stage: &str, step| {
                assert_eq!(actual.len(), expected.len());
                let error = actual
                    .iter()
                    .zip(expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0., f64::max);
                assert!(
                    error < 1e-9,
                    "{integrator} {stage} step={step}: {error}: {actual:?} vs {expected:?}"
                );
            };
            let decoded_native = crate::mjb::read(&native_bytes).unwrap();
            let decoded_rust = crate::mjb::read(&rust_bytes).unwrap();
            assert_eq!(decoded_native.geoms.len(), 5);
            assert_eq!(decoded_rust.geoms.len(), 5);
            for (index, (expected, actual)) in decoded_native
                .geoms
                .iter()
                .zip(&decoded_rust.geoms)
                .enumerate()
            {
                assert_eq!(expected.fluid.is_some(), index != 1);
                assert_eq!(actual.fluid.is_some(), expected.fluid.is_some());
                if let (Some(expected), Some(actual)) = (expected.fluid, actual.fluid) {
                    compare(&actual.to_mjb(), &expected.to_mjb(), "geom_fluid", index);
                }
            }
            let mut native = [native.make_data().unwrap(), from_rust.make_data().unwrap()];
            let mut rust = [rust.make_data().unwrap(), from_native.make_data().unwrap()];
            let qvel: Vec<_> = (0..native[0].qvel().len())
                .map(|i| ((i * 7 % 13) as f64 - 6.) * 0.19)
                .collect();
            for data in &mut native {
                data.qvel_mut().copy_from_slice(&qvel);
            }
            for data in &mut rust {
                data.qvel_mut().copy_from_slice(&qvel);
            }
            for step in 0..12 {
                native.iter_mut().for_each(|data| data.step());
                rust.iter_mut().for_each(|data| data.step().unwrap());
                compare(
                    native[1].qpos(),
                    native[0].qpos(),
                    "native from Rust MJB qpos",
                    step,
                );
                compare(
                    native[1].qvel(),
                    native[0].qvel(),
                    "native from Rust MJB qvel",
                    step,
                );
                for (path, data) in ["Rust from MJCF", "Rust from native MJB"]
                    .into_iter()
                    .zip(&rust)
                {
                    compare(data.qacc(), native[0].qacc(), &format!("{path} qacc"), step);
                    compare(data.qvel(), native[0].qvel(), &format!("{path} qvel"), step);
                    compare(data.qpos(), native[0].qpos(), &format!("{path} qpos"), step);
                }
            }
        }
    }

    #[test]
    fn urdf_inertia_box_fluid_forces_match_native_and_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let source = r#"<robot name="fluid drag">
            <mujoco>
                <compiler fusestatic="false"/>
                <option integrator="INTEGRATOR" wind=".23 -.27 .31" density="DENSITY"
                        viscosity="VISCOSITY" gravity="0 0 0" timestep=".003" tolerance="1e-13">
                    <flag contact="disable" FLAGS/>
                </option>
            </mujoco>
            <link name="world"/>
            <link name="hull">
                <inertial><origin xyz=".06 -.031 .09" rpy=".2 .4 -.18"/><mass value="1.66"/>
                    <inertia ixx=".14" iyy=".21" izz=".26" ixy=".04" ixz=".022" iyz="-.032"/>
                </inertial>
            </link>
            <link name="tail">
                <collision><origin xyz=".185 -.12 .074" rpy="-.3 .12 .27"/>
                    <geometry><box size=".34 .11 .15"/></geometry>
                </collision>
            </link>
            <link name="flap">
                <collision><origin xyz=".02 -.07 .09" rpy=".2 -.32 .07"/>
                    <geometry><capsule radius=".043" length=".24"/></geometry>
                </collision>
            </link>
            <link name="free">
                <collision><origin xyz="-.085 .04 .021" rpy=".132 -.16 -.26"/>
                    <geometry><box size=".3 .18 .08"/></geometry>
                </collision>
            </link>
            <joint name="base" type="floating">
                <parent link="world"/><child link="hull"/><origin rpy="-.24 .12 .46"/>
            </joint>
            <joint name="shaft" type="continuous">
                <parent link="hull"/><child link="tail"/><origin xyz=".25 .071 -.092" rpy=".28 .14 -.1"/>
                <axis xyz=".05 .27 .92"/>
            </joint>
            <joint name="slider" type="prismatic">
                <parent link="tail"/><child link="flap"/><origin xyz=".23 -.046 .075"/>
                <axis xyz=".65 .32 .58"/>
            </joint>
            <joint name="drifter" type="floating">
                <parent link="world"/><child link="free"/><origin xyz="-.43 .13 .52" rpy="-.23 .18 .27"/>
            </joint>
        </robot>"#;
        for integrator in ["Euler", "RK4", "implicit", "implicitfast", "discrete"] {
            for (density, viscosity, flags) in [
                ("8.3", ".48", ""),
                ("8.3", "0", ""),
                ("0", ".48", r#"spring="disable""#),
                ("8.3", ".48", r#"spring="disable" damper="disable""#),
            ] {
                let xml = source
                    .replace("INTEGRATOR", integrator)
                    .replace("DENSITY", density)
                    .replace("VISCOSITY", viscosity)
                    .replace("FLAGS", flags);
                let native = library
                    .load_bundle("fluid.urdf", xml.as_bytes(), &assets)
                    .unwrap();
                let rust = Model::from_bytes("fluid.urdf", xml.as_bytes(), &assets).unwrap();
                let native_bytes = native.to_hermetic_mjb().unwrap();
                let rust_bytes = rust.to_hermetic_mjb().unwrap();
                let from_native =
                    Model::from_bytes("fluid.mjb", &native_bytes, &Assets::new()).unwrap();
                let from_rust = library.load_mjb(&rust_bytes).unwrap();
                for bytes in [&native_bytes, &rust_bytes] {
                    let decoded = crate::mjb::read(bytes).unwrap();
                    assert_eq!(decoded.fluid.wind.as_slice(), &[0.23, -0.27, 0.31]);
                    assert_eq!(decoded.fluid.density, density.parse::<f64>().unwrap());
                    assert_eq!(decoded.fluid.viscosity, viscosity.parse::<f64>().unwrap());
                }
                let mut native = [native.make_data().unwrap(), from_rust.make_data().unwrap()];
                let mut rust = [rust.make_data().unwrap(), from_native.make_data().unwrap()];
                let nv = native[0].qvel().len();
                let qvel: Vec<_> = (0..nv).map(|i| ((i * 7 % 13) as f64 - 6.) * 0.13).collect();
                for data in &mut native {
                    data.qvel_mut().copy_from_slice(&qvel);
                }
                for data in &mut rust {
                    data.qvel_mut().copy_from_slice(&qvel);
                }
                for step in 0..12 {
                    native.iter_mut().for_each(|data| data.step());
                    let compare = |current: &[f64], expected: &[f64], stage| {
                        assert_eq!(current.len(), expected.len());
                        let error = current
                            .iter()
                            .zip(expected)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0., f64::max);
                        assert!(
                            error < 1e-8,
                            "{integrator} density={density} viscosity={viscosity} {flags} {stage} step={step}: {error}: {current:?} vs {expected:?}"
                        );
                    };
                    compare(native[1].qvel(), native[0].qvel(), "exported velocity");
                    for data in &mut rust {
                        data.step().unwrap();
                        compare(data.qvel(), native[0].qvel(), "velocity");
                        compare(data.qpos(), native[0].qpos(), "position");
                        compare(data.qacc(), native[0].qacc(), "acceleration");
                    }
                }
            }
        }
    }

    #[test]
    fn discrete_fluid_drag_and_contacts_match_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let template = r#"<mujoco>
            <option integrator="discrete" timestep=".003" tolerance="1e-13"
                    wind=".13 -.29 .08" density="9.4" viscosity=".82">
                <flag diagexact="EXACT"/>
            </option>
            <worldbody>
                <geom type="plane" size="1 1 .05"/>
                <body pos=".1 -.04 .06" quat=".963 .092 -.143 .21">
                    <freejoint/>
                    <geom size=".07" mass=".92" pos=".023 .048 -.018"/>
                    <geom size=".033" mass=".21" pos="-.082 -.071 -.024" contype="0" conaffinity="0"/>
                </body>
            </worldbody>
        </mujoco>"#;
        for exact in ["enable", "disable"] {
            let xml = template.replace("EXACT", exact);
            let native = library
                .load_bundle("drag.xml", xml.as_bytes(), &assets)
                .unwrap();
            let mut native = native.make_data().unwrap();
            let rust = Model::from_xml(&xml, &assets).unwrap();
            let mut rust = rust.make_data().unwrap();
            let qvel = [0.13, -0.3, -0.21, 0.27, 0.43, -0.35];
            native.qvel_mut().copy_from_slice(&qvel);
            rust.qvel_mut().copy_from_slice(&qvel);
            for step in 0..8 {
                native.step();
                rust.step().unwrap();
                if step == 0 {
                    assert_eq!(native.contact_count(), 1);
                }
                for (index, (&a, &b)) in rust.qvel().iter().zip(native.qvel()).enumerate() {
                    assert!(
                        (a - b).abs() < 1e-8,
                        "exact={exact} step={step} dof={index}: {a} vs {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn urdf_full_implicit_integration_matches_native_and_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let template = r#"<robot name="implicit URDF">
            <mujoco>
                <compiler fusestatic="false" alignfree="false"/>
                <option integrator="INTEGRATOR" timestep=".006" gravity=".3 -.6 -3.4">
                    <flag contact="disable"/>
                </option>
            </mujoco>
            <link name="world"/>
            <link name="base">
                <inertial><origin xyz=".06 -.08 .03" rpy=".17 .29 -.18"/><mass value="2.1"/>
                    <inertia ixx=".16" iyy=".24" izz=".28" ixy=".012" ixz="-.006" iyz=".017"/>
                </inertial>
            </link>
            <link name="ball">
                <collision><origin xyz=".15 -.05 .025" rpy=".31 .12 -.21"/>
                    <geometry><box size=".32 .13 .22"/></geometry>
                </collision>
            </link>
            <link name="slide">
                <collision><origin xyz=".04 .09 -.08" rpy="-.22 .12 .28"/>
                    <geometry><cylinder radius=".07" length=".26"/></geometry>
                </collision>
            </link>
            <link name="hinge">
                <inertial><origin xyz=".09 -.07 .055" rpy=".19 -.21 .13"/><mass value=".9"/>
                    <inertia ixx=".038" iyy=".051" izz=".063" ixy=".004" ixz=".002" iyz="-.001"/>
                </inertial>
            </link>
            <link name="tip">
                <collision><geometry><sphere radius=".07"/></geometry></collision>
            </link>
            <link name="rotor">
                <collision><origin xyz=".042 .025 -.03" rpy=".1 -.2 .31"/>
                    <geometry><box size=".39 .21 .125"/></geometry>
                </collision>
            </link>
            <joint name="root" type="BASE">
                <parent link="world"/><child link="base"/><origin xyz=".1 -.2 .13" rpy=".31 -.21 .12"/>
                <dynamics damping=".06"/>
            </joint>
            <joint name="socket" type="spherical">
                <parent link="base"/><child link="ball"/><origin xyz=".24 .13 -.17" rpy="-.2 .4 .18"/>
                <dynamics damping=".17"/>
            </joint>
            <joint name="track" type="prismatic">
                <parent link="ball"/><child link="slide"/><origin xyz=".29 -.12 .07" rpy=".1 .21 -.27"/>
                <axis xyz=".8 -.3 .4"/><dynamics damping=".28"/>
            </joint>
            <joint name="pivot" type="revolute">
                <parent link="slide"/><child link="hinge"/><origin xyz=".21 -.08 .14" rpy="-.13 -.17 .28"/>
                <axis xyz=".16 .47 .7"/><dynamics damping=".09"/>
            </joint>
            <joint name="fixed_tip" type="fixed">
                <parent link="hinge"/><child link="tip"/><origin xyz=".19 .06 -.14" rpy=".1 .2 .4"/>
            </joint>
            <joint name="rotor_free" type="floating">
                <parent link="world"/><child link="rotor"/><origin xyz=".25 -.37 .78" rpy="-.21 .17 .31"/>
                <dynamics damping=".04"/>
            </joint>
        </robot>"#;
        for base in ["floating", "fixed"] {
            let urdf = template
                .replace("BASE", base)
                .replace("INTEGRATOR", "implicit");
            let source = Model::from_bytes("arm.urdf", urdf.as_bytes(), &assets).unwrap();
            let expected = library
                .load_bundle("arm.urdf", urdf.as_bytes(), &assets)
                .unwrap();
            let from_rust = library
                .load_mjb(&source.to_hermetic_mjb().unwrap())
                .unwrap();
            let from_native = Model::from_bytes(
                "arm.mjb",
                &expected.to_hermetic_mjb().unwrap(),
                &Assets::new(),
            )
            .unwrap();
            let mut native = [
                expected.make_data().unwrap(),
                from_rust.make_data().unwrap(),
            ];
            let mut rust = [
                source.make_data().unwrap(),
                from_native.make_data().unwrap(),
            ];
            let other = library
                .load_bundle(
                    "arm.urdf",
                    urdf.replace("implicit", "implicitfast").as_bytes(),
                    &assets,
                )
                .unwrap();
            let mut other = other.make_data().unwrap();
            let mut qpos = source.inner.qpos0.clone();
            let qvel: Vec<_> = (0..source.inner.nv)
                .map(|i| 0.37 * ((5 * i % 13) as f64 - 6.))
                .collect();
            for joint in &source.inner.joints {
                use crate::JointKind;
                match joint.kind {
                    JointKind::Slide => qpos[joint.qpos] = 0.085,
                    JointKind::Hinge => qpos[joint.qpos] = 0.31,
                    JointKind::Ball => {
                        let orientation =
                            nalgebra::UnitQuaternion::from_euler_angles(0.51, 0.29, -0.34);
                        qpos[joint.qpos..joint.qpos + 4].copy_from_slice(&[
                            orientation.w,
                            orientation.i,
                            orientation.j,
                            orientation.k,
                        ]);
                    }
                    JointKind::Free => {}
                }
            }
            for data in native.iter_mut().chain([&mut other]) {
                data.qpos_mut().copy_from_slice(&qpos);
                data.qvel_mut().copy_from_slice(&qvel);
            }
            for data in &mut rust {
                data.qpos_mut().copy_from_slice(&qpos);
                data.qvel_mut().copy_from_slice(&qvel);
            }
            let compare = |current: &[f64], expected: &[f64], stage, step| {
                assert_eq!(current.len(), expected.len());
                for (index, (&a, &b)) in current.iter().zip(expected).enumerate() {
                    assert!(
                        (a - b).abs() < 1e-8,
                        "{base} {stage} step={step} index={index}: {a} vs {b}"
                    );
                }
            };
            for step in 0..24 {
                native.iter_mut().for_each(|data| data.step());
                compare(
                    native[1].qvel(),
                    native[0].qvel(),
                    "MJB exported velocity",
                    step,
                );
                for data in &mut rust {
                    data.step().unwrap();
                    compare(data.qacc(), native[0].qacc(), "acceleration", step);
                    compare(data.qvel(), native[0].qvel(), "velocity", step);
                    compare(data.qpos(), native[0].qpos(), "position", step);
                }
                if step == 0 {
                    other.step();
                    assert!(
                        other
                            .qvel()
                            .iter()
                            .zip(native[0].qvel())
                            .any(|(a, b)| (a - b).abs() > 1e-5)
                    );
                }
            }
        }
    }

    #[test]
    fn implicit_integrator_matches_native_for_offset_joints_and_actuation() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let xml = r#"<mujoco>
            <option integrator="implicit" timestep=".004" tolerance="1e-14">
                <flag contact="disable" eulerdamp="disable"/>
            </option>
            <worldbody>
                <body pos=".1 .2 .28" quat=".94 .11 -.16 .27">
                    <joint name="hinge" pos=".12 -.04 .06" axis=".8 -.2 .4" damping=".19"/>
                    <joint name="track" axis=".31 .81 -.23" armature=".16" damping=".23"/>
                    <geom type="box" size=".24 .11 .067" pos=".085 -.09 .12" mass="1.42"/>
                    <body pos=".37 -.15 .24" quat=".89 -.21 .07 .38">
                        <joint name="pivot" pos=".07 .057 -.072" axis="-.11 .32 .79" armature=".09"/>
                        <geom type="ellipsoid" size=".14 .08 .17" pos=".17 .08 -.11" mass=".82"/>
                    </body>
                </body>
            </worldbody>
            <tendon><fixed name="coupled" damping=".29">
                <joint joint="hinge" coef=".37"/><joint joint="pivot" coef="-.48"/>
            </fixed></tendon>
            <actuator>
                <velocity joint="track" kv="10" gear=".71"/>
                <velocity tendon="coupled" kv="1.6" gear="1.3"/>
            </actuator>
        </mujoco>"#;
        let reference = library
            .load_bundle("arm.xml", xml.as_bytes(), &assets)
            .unwrap();
        let mut native = reference.make_data().unwrap();
        let model = Model::from_xml(xml, &assets).unwrap();
        let mut rust = model.make_data().unwrap();
        let qpos = [0.41, -0.012, -0.54];
        let qvel = [-1.4, 1.3, 3.7];
        let ctrl = [0.74, -0.62];
        native.qpos_mut().copy_from_slice(&qpos);
        native.qvel_mut().copy_from_slice(&qvel);
        native.ctrl_mut().copy_from_slice(&ctrl);
        rust.qpos_mut().copy_from_slice(&qpos);
        rust.qvel_mut().copy_from_slice(&qvel);
        rust.ctrl_mut().copy_from_slice(&ctrl);
        for step in 0..24 {
            native.step();
            rust.step().unwrap();
            for (&a, &b) in rust.qvel().iter().zip(native.qvel()) {
                assert!((a - b).abs() < 1e-9, "step={step}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn urdf_constraint_islands_match_native_at_limited_iterations() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let urdf = r#"<robot name="active islands">
            <mujoco><option gravity="0 0 0" iterations="1" tolerance="0">
                <flag contact="disable" island="ISLAND"/>
            </option></mujoco>
            <link name="world"/>
            <link name="a"><collision><geometry><sphere radius=".075"/></geometry></collision></link>
            <link name="b"><collision><geometry><sphere radius=".13"/></geometry></collision></link>
            <link name="c"><collision><geometry><sphere radius=".12"/></geometry></collision></link>
            <joint name="first" type="prismatic">
                <parent link="world"/><child link="a"/><limit lower="-.2" upper=".1"/>
                <dynamics friction=".09" damping=".25"/>
            </joint>
            <joint name="second" type="prismatic">
                <parent link="world"/><child link="b"/><limit lower="-.09" upper=".2"/>
                <dynamics friction=".12" damping=".2"/>
                <mimic joint="first" multiplier="-.71" offset="-.004"/>
            </joint>
            <joint name="third" type="prismatic"><parent link="world"/><child link="c"/></joint>
        </robot>"#;
        let mut independent = Vec::new();
        for enabled in [true, false] {
            let xml = urdf.replace("ISLAND", if enabled { "enable" } else { "disable" });
            let upstream = library
                .load_bundle("islands.urdf", xml.as_bytes(), &assets)
                .unwrap();
            let model = Model::from_bytes("islands.urdf", xml.as_bytes(), &assets).unwrap();
            let bytes = model.to_hermetic_mjb().unwrap();
            let encoded = library.load_mjb(&bytes).unwrap();
            let native_bytes = upstream.to_hermetic_mjb().unwrap();
            let imported = Model::from_bytes("native.mjb", &native_bytes, &assets).unwrap();
            for image in [&bytes, &native_bytes] {
                assert_eq!(crate::mjb::read(image).unwrap().islands_enabled, enabled);
            }
            let mut native = [upstream.make_data().unwrap(), encoded.make_data().unwrap()];
            let mut rust = [model.make_data().unwrap(), imported.make_data().unwrap()];
            let qpos = [0.105, -0.1, 0.01];
            let qvel = [0.004, -0.003, 0.7];
            for data in &mut native {
                data.qpos_mut().copy_from_slice(&qpos);
                data.qvel_mut().copy_from_slice(&qvel);
            }
            for data in &mut rust {
                data.qpos_mut().copy_from_slice(&qpos);
                data.qvel_mut().copy_from_slice(&qvel);
            }
            let compare = |a: &[f64], b: &[f64]| {
                assert_eq!(a.len(), b.len());
                assert!(
                    a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9),
                    "island={enabled}: {a:?} vs {b:?}"
                );
            };
            for (phase, active) in [0., 1., 0.].into_iter().enumerate() {
                for data in &mut native {
                    data.set_state(State::EqualityActive, &[active]).unwrap();
                    data.set_state(State::Warmstart, &[0.1, 0.2, 0.4]).unwrap();
                    data.forward();
                }
                for data in &mut rust {
                    data.set_state(State::EqualityActive, &[active]).unwrap();
                    data.set_state(State::Warmstart, &[0.1, 0.2, 0.4]).unwrap();
                    data.forward().unwrap();
                }
                let expected = native[0].qacc();
                compare(native[1].qacc(), expected);
                for data in &rust {
                    compare(data.qacc(), expected);
                }
                if phase == 0 {
                    independent.push(expected.to_vec());
                }
                for data in &mut native {
                    data.step();
                }
                for data in &mut rust {
                    data.step().unwrap();
                    compare(data.qvel(), native[0].qvel());
                }
            }
        }
        assert!(
            independent[0]
                .iter()
                .zip(&independent[1])
                .any(|(a, b)| (a - b).abs() > 1e-5)
        );
    }

    #[test]
    fn urdf_checks_joint_names_after_lowering_fixed_and_planar_joints() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<robot name="joint names after lowering">
            <mujoco><option gravity=".2 -.3 -2"><flag contact="disable"/></option></mujoco>
            <link name="world"/>
            <link name="tray"><collision><geometry><box size=".24 .18 .13"/></geometry></collision></link>
            <link name="finger"><collision><geometry><sphere radius=".05"/></geometry></collision></link>
            <link name="tip"><collision><geometry><capsule radius=".03" length=".08"/></geometry></collision></link>
            <joint name="joint" type="TIP_TYPE">
                <parent link="finger"/><child link="tip"/><origin xyz=".07 -.05 .1"/>
            </joint>
            <joint name="joint" type="planar">
                <parent link="world"/><child link="tray"/><axis xyz=".1 .3 .8"/>
            </joint>
            <joint name="joint" type="continuous">
                <parent link="tray"/><child link="finger"/><origin xyz=".13 .08 .23"/>
                <axis xyz=".3 0 .7"/>
            </joint>
        </robot>"#;
        let assets = Assets::new();
        let library = crate::native::Library::open_installed().unwrap();
        for (tip_type, names) in [
            ("fixed", vec!["joint_TX", "joint_TY", "joint_RZ", "joint"]),
            (
                "continuous",
                vec!["joint_TX", "joint_TY", "joint_RZ", "", "joint"],
            ),
        ] {
            let source = xml.replace("TIP_TYPE", tip_type);
            let native = library
                .load_bundle("robot.urdf", source.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_bytes("robot.urdf", source.as_bytes(), &assets).unwrap();
            let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
            let imported =
                Model::from_bytes("robot.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                    .unwrap();
            for (native, rust) in [(&native, &rust), (&exported, &rust), (&native, &imported)] {
                assert!(
                    native
                        .scene()
                        .joints
                        .iter()
                        .map(|joint| joint.0.as_str())
                        .eq(names.iter().copied())
                );
                for (id, &name) in names
                    .iter()
                    .enumerate()
                    .filter(|(_, name)| !name.is_empty())
                {
                    assert_eq!(
                        rust.joint_qpos(rust.joint_id(name).unwrap()),
                        Some(id..id + 1)
                    );
                }
                let mut native = native.make_data().unwrap();
                let mut rust = rust.make_data().unwrap();
                assert_eq!(native.qvel().len(), names.len());
                assert_eq!(rust.qvel().len(), names.len());
                for (i, speed) in native.qvel_mut().iter_mut().enumerate() {
                    *speed = 0.15 - i as f64 * 0.09;
                }
                rust.qvel_mut().copy_from_slice(native.qvel());
                for _ in 0..10 {
                    native.step();
                    rust.step().unwrap();
                    for (actual, expected) in rust.qvel().iter().zip(native.qvel()) {
                        assert!((actual - expected).abs() < 1e-7);
                    }
                }
            }
        }
    }

    #[test]
    fn planar_urdf_joint_components_can_drive_mimic_joints() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let urdf = r#"<robot name="planar mimic">
            <mujoco><option gravity=".2 -.3 -2" integrator="INTEGRATOR" LINE_SEARCH>
                <flag contact="disable" WARMSTART/>
            </option></mujoco>
            <link name="world"/>
            <link name="tray"><collision><geometry><box size=".24 .18 .13"/></geometry></collision></link>
            <link name="finger"><collision><geometry><sphere radius=".05"/></geometry></collision></link>
            <joint name="finger_slide" type="prismatic">
                <parent link="tray"/><child link="finger"/><origin xyz=".13 .08 .23"/>
                <axis xyz=".3 0 .7"/><mimic joint="DRIVER" multiplier="-.57" offset=".012"/>
            </joint>
            <joint name="platform" type="planar">
                <parent link="world"/><child link="tray"/>
                <origin xyz=".3 .2 .6" rpy=".19 -.12 .22"/>AXIS
                <limit lower="-.2" upper=".1" effort="50"/><dynamics damping=".11" friction=".002"/>
            </joint>
        </robot>"#;
        for (axis, driver, equalities, integrator) in [
            ("", "platform_TX", 1, "Euler"),
            (r#"<axis xyz=".8 .3 .5"/>"#, "platform_TY", 1, "Euler"),
            (r#"<axis xyz="0 0 -2"/>"#, "platform_RZ", 1, "Euler"),
            (r#"<axis xyz="1e-8 0 -2"/>"#, "platform_TY", 1, "Euler"),
            ("", "platform", 0, "Euler"),
            (r#"<axis xyz=".8 .3 .5"/>"#, "platform_TY", 1, "RK4"),
        ] {
            let custom = driver == "platform_RZ";
            let (options, flag) = if custom {
                (
                    r#"ls_tolerance=".07" ls_iterations="17""#,
                    r#"warmstart="disable""#,
                )
            } else {
                ("", "")
            };
            let xml = urdf
                .replace("AXIS", axis)
                .replace("DRIVER", driver)
                .replace("INTEGRATOR", integrator)
                .replace("LINE_SEARCH", options)
                .replace("WARMSTART", flag);
            let upstream = library
                .load_bundle("planar.urdf", xml.as_bytes(), &assets)
                .unwrap();
            let source = Model::from_bytes("planar.urdf", xml.as_bytes(), &assets).unwrap();
            let bytes = source.to_hermetic_mjb().unwrap();
            let encoded = library.load_mjb(&bytes).unwrap();
            let native_bytes = upstream.to_hermetic_mjb().unwrap();
            for image in [&bytes, &native_bytes] {
                let options = crate::mjb::read(image).unwrap();
                assert_eq!(options.ls_tolerance, if custom { 0.07 } else { 0.01 });
                assert_eq!(options.ls_iterations, if custom { 17 } else { 50 });
                assert_eq!(options.warmstart_enabled, !custom);
            }
            let imported = Model::from_bytes("native.mjb", &native_bytes, &assets).unwrap();
            assert_eq!(upstream.scene().equality_names.len(), equalities);
            assert_eq!(encoded.scene().equality_names.len(), equalities);
            for (index, name) in ["platform_TX", "platform_TY", "platform_RZ", "finger_slide"]
                .into_iter()
                .enumerate()
            {
                assert_eq!(source.joint_id(name), Some(index));
            }
            let mut reference = upstream.make_data().unwrap();
            let mut encoded = encoded.make_data().unwrap();
            let mut source = source.make_data().unwrap();
            let mut imported = imported.make_data().unwrap();
            let initial_warmstart = [-0.4, 0.7, 0.2, -0.3];
            for data in [&mut reference, &mut encoded] {
                data.set_state(State::Warmstart, &initial_warmstart)
                    .unwrap();
                assert_eq!(data.state(State::Warmstart), initial_warmstart);
            }
            for data in [&mut source, &mut imported] {
                data.set_state(State::Warmstart, &initial_warmstart)
                    .unwrap();
                assert_eq!(data.state(State::Warmstart), initial_warmstart);
            }
            for initial in [
                reference.qpos_mut(),
                encoded.qpos_mut(),
                source.qpos_mut(),
                imported.qpos_mut(),
            ] {
                initial.copy_from_slice(&[0.104, 0.014, -0.09, 0.055]);
            }
            for initial in [
                reference.qvel_mut(),
                encoded.qvel_mut(),
                source.qvel_mut(),
                imported.qvel_mut(),
            ] {
                initial.copy_from_slice(&[0.09, -0.041, 0.1, -0.027]);
            }
            for step in 0..16 {
                reference.forward();
                encoded.forward();
                source.forward().unwrap();
                imported.forward().unwrap();
                for (kind, actual) in [
                    ("native with Rust MJB", encoded.qacc()),
                    ("Rust from URDF", source.qacc()),
                    ("Rust from native MJB", imported.qacc()),
                ] {
                    for (&a, &b) in actual.iter().zip(reference.qacc()) {
                        assert!(
                            (a - b).abs() < 1e-8,
                            "{kind}, {driver}, {axis}, step {step}: {a} vs {b}"
                        );
                    }
                }
                reference.step();
                encoded.step();
                source.step().unwrap();
                imported.step().unwrap();
                for actual in [source.qacc(), imported.qacc()] {
                    for (&a, &b) in actual.iter().zip(reference.qacc()) {
                        assert!(
                            (a - b).abs() < 1e-8,
                            "{driver}, {integrator}, step {step}: {a} vs {b}"
                        );
                    }
                }
                for actual in [
                    source.state(State::Warmstart),
                    imported.state(State::Warmstart),
                ] {
                    for (a, b) in actual.into_iter().zip(reference.state(State::Warmstart)) {
                        assert!(
                            (a - b).abs() < 1e-8,
                            "{driver}, {axis}, step {step}: {a} vs {b}"
                        );
                    }
                }
                for (kind, actual) in [
                    ("native with Rust MJB", encoded.qpos()),
                    ("Rust from URDF", source.qpos()),
                    ("Rust from native MJB", imported.qpos()),
                ] {
                    for (&a, &b) in actual.iter().zip(reference.qpos()) {
                        assert!(
                            (a - b).abs() < 1e-10,
                            "{kind}, {driver}, {axis}, step {step}: {a} vs {b}"
                        );
                    }
                }
            }
            source.reset();
            assert_eq!(source.state(State::Warmstart), [0.; 4]);
        }
    }

    #[test]
    fn attached_urdf_models_match_native_mjb_and_motion() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let urdf = br#"<robot name="robot">
            <mujoco><compiler discardvisual="false" meshdir="geometry"
                inertiafromgeom="true" boundmass="1"/></mujoco>
            <link name="base">
                <visual name="mount"><geometry><mesh filename="ros/mesh.obj"/></geometry></visual>
            </link>
            <link name="arm">
                <inertial>
                    <mass value="3"/>
                    <inertia ixx=".2" iyy=".3" izz=".4" ixy="0" ixz="0" iyz="0"/>
                </inertial>
                <collision name="arm_geom"><geometry><box size=".14 .26 .2"/></geometry></collision>
            </link>
            <link name="tip">
                <collision name="tip_geom"><geometry><sphere radius=".09"/></geometry></collision>
            </link>
            <joint name="arm_joint" type="revolute">
                <origin xyz=".2 .14 -.1" rpy=".2 -.3 .1"/>
                <parent link="base"/><child link="arm"/><axis xyz="0 0 1"/>
                <limit lower="-.45" upper=".6"/>
                <dynamics damping=".07"/>
            </joint>
            <joint name="tip_slide" type="prismatic">
                <origin xyz=".3 0 .15"/><parent link="arm"/><child link="tip"/>
                <mimic joint="arm_joint" multiplier=".3" offset=".01"/>
            </joint>
        </robot>"#;
        let xml = br#"<mujoco model="imports">
            <compiler angle="degree" meshdir="parent_geometry" autolimits="false" boundmass="5"/>
            <option gravity=".2 -.4 -2"><flag contact="disable"/></option>
            <default><joint damping="8"/><geom rgba="1 0 0 1"/></default>
            <asset><model file="robots/robot.urdf"/></asset>
            <worldbody>
                <frame pos="0 .2 .6" euler="15 -10 23"><attach model="robot" prefix="full/"/></frame>
                <body name="mount" pos=".5 .1 .3">
                    <attach model="robot" body="tip" prefix="part/"/>
                </body>
            </worldbody>
            <actuator>
                <motor name="turn" joint="full/arm_joint" nsample="5" delay=".005"
                       interp="linear" gear="1.2" damping=".08 .19 .026"/>
            </actuator>
        </mujoco>"#;
        let assets = Assets::from([
            ("robots/robot.urdf".into(), urdf.to_vec()),
            (
                "robots/geometry/mesh.obj".into(),
                b"v 0 0 0\nv .21 0 0\nv 0 .17 0\nv 0 0 .13\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n"
                    .to_vec(),
            ),
        ]);
        let library = crate::native::Library::open_installed().unwrap();
        let native = library.load_bundle("assembly.xml", xml, &assets).unwrap();
        let model = Model::from_bytes("assembly.xml", xml, &assets).unwrap();
        let bytes = model.to_hermetic_mjb().unwrap();
        let exported = library.load_mjb(&bytes).unwrap();
        let reloaded = Model::from_bytes("assembly.mjb", &bytes, &Assets::new()).unwrap();
        let from_native = Model::from_bytes(
            "assembly.mjb",
            &native.to_hermetic_mjb().unwrap(),
            &Assets::new(),
        )
        .unwrap();
        let scene = native.scene();
        assert_eq!(scene.equality_names.len(), 1);
        assert_eq!(scene.meshes.len(), 2);
        assert_eq!(model.joint_id("part/tip_slide"), Some(2));
        assert_eq!(model.actuator_id("turn"), Some(0));
        for geoms in [
            model.geoms(),
            reloaded.geoms(),
            from_native.geoms(),
            &exported.scene().geoms,
        ] {
            assert_eq!(geoms.len(), scene.geoms.len());
            for (actual, expected) in geoms.iter().zip(&scene.geoms) {
                assert_eq!(actual.name, expected.name);
                assert_eq!(actual.shape, expected.shape);
                assert_eq!(actual.rgba, expected.rgba);
            }
        }
        let mut reference = native.make_data().unwrap();
        let mut exported = exported.make_data().unwrap();
        let mut source = model.make_data().unwrap();
        let mut reloaded = reloaded.make_data().unwrap();
        let mut from_native = from_native.make_data().unwrap();
        for qpos in [
            reference.qpos_mut(),
            exported.qpos_mut(),
            source.qpos_mut(),
            reloaded.qpos_mut(),
            from_native.qpos_mut(),
        ] {
            qpos.copy_from_slice(&[0.41, 0.131, -0.08]);
        }
        for qvel in [
            reference.qvel_mut(),
            exported.qvel_mut(),
            source.qvel_mut(),
            reloaded.qvel_mut(),
            from_native.qvel_mut(),
        ] {
            qvel.copy_from_slice(&[0.21, 0.072, -0.16]);
        }
        for step in 0..12 {
            for controls in [
                reference.ctrl_mut(),
                exported.ctrl_mut(),
                source.ctrl_mut(),
                reloaded.ctrl_mut(),
                from_native.ctrl_mut(),
            ] {
                controls[0] = ((step as f64) * 0.51).sin() * 0.1;
            }
            reference.forward();
            exported.forward();
            source.forward().unwrap();
            reloaded.forward().unwrap();
            from_native.forward().unwrap();
            for actual in [
                source.qacc(),
                reloaded.qacc(),
                exported.qacc(),
                from_native.qacc(),
            ] {
                assert_eq!(actual.len(), reference.qacc().len());
                for (&actual, &expected) in actual.iter().zip(reference.qacc()) {
                    assert!((actual - expected).abs() < 1e-8, "{actual} vs {expected}");
                }
            }
            for poses in [
                source.geom_poses(),
                reloaded.geom_poses(),
                from_native.geom_poses(),
                &exported.geom_poses,
            ] {
                for (actual, expected) in poses.iter().zip(&reference.geom_poses) {
                    assert!(
                        (actual.translation.vector - expected.translation.vector).norm() < 1e-7
                    );
                    assert!(actual.rotation.angle_to(&expected.rotation) < 1e-7);
                }
            }
            reference.step();
            exported.step();
            source.step().unwrap();
            reloaded.step().unwrap();
            from_native.step().unwrap();
        }

        let duplicate = std::str::from_utf8(xml).unwrap().replace("part/", "full/");
        assert!(
            library
                .load_bundle("assembly.xml", duplicate.as_bytes(), &assets)
                .is_err()
        );
        let error = Model::from_bytes("assembly.xml", duplicate.as_bytes(), &assets)
            .err()
            .unwrap();
        assert!(error.contains("Duplicate body"), "{error}");
    }

    #[test]
    fn urdf_constraint_flags_match_native_after_mjb_roundtrip() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let urdf = r#"<robot name="constraint flags">
            <mujoco><option gravity="0 0 0"><flag FLAGS/></option></mujoco>
            <link name="world"/>
            <link name="carriage">
                <collision><geometry><box size=".2 .2 .2"/></geometry></collision>
            </link>
            <link name="follower">
                <collision><geometry><sphere radius=".12"/></geometry></collision>
            </link>
            <joint name="drive" type="prismatic">
                <parent link="world"/><child link="carriage"/>
                <limit lower="-.2" upper=".3"/><dynamics friction=".8"/>
            </joint>
            <joint name="copy" type="prismatic">
                <origin xyz="0 1 0"/><parent link="world"/><child link="follower"/>
                <mimic joint="drive" multiplier=".4" offset=".02"/>
            </joint>
        </robot>"#;
        let mut accelerations = Vec::new();
        for flags in [
            "",
            r#"frictionloss="disable""#,
            r#"limit="disable""#,
            r#"constraint="disable""#,
        ] {
            let xml = urdf.replace("FLAGS", flags);
            let native = library
                .load_bundle("robot.urdf", xml.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_bytes("robot.urdf", xml.as_bytes(), &assets).unwrap();
            let mjb = rust.to_hermetic_mjb().unwrap();
            let native_mjb = library.load_mjb(&mjb).unwrap();
            let rust_mjb = Model::from_bytes("robot.mjb", &mjb, &assets).unwrap();
            let native_source_mjb = native.to_hermetic_mjb().unwrap();
            let rust_from_native =
                Model::from_bytes("robot.mjb", &native_source_mjb, &assets).unwrap();
            let mut reference = native.make_data().unwrap();
            let mut exported = native_mjb.make_data().unwrap();
            let mut source = rust.make_data().unwrap();
            let mut reloaded = rust_mjb.make_data().unwrap();
            let mut imported = rust_from_native.make_data().unwrap();
            for qpos in [
                reference.qpos_mut(),
                exported.qpos_mut(),
                source.qpos_mut(),
                reloaded.qpos_mut(),
                imported.qpos_mut(),
            ] {
                qpos.copy_from_slice(&[0.301, 0.15]);
            }
            for qvel in [
                reference.qvel_mut(),
                exported.qvel_mut(),
                source.qvel_mut(),
                reloaded.qvel_mut(),
                imported.qvel_mut(),
            ] {
                qvel.copy_from_slice(&[0.03, 0.]);
            }
            reference.forward();
            exported.forward();
            source.forward().unwrap();
            reloaded.forward().unwrap();
            imported.forward().unwrap();
            for qacc in [
                exported.qacc(),
                source.qacc(),
                reloaded.qacc(),
                imported.qacc(),
            ] {
                assert_eq!(qacc.len(), reference.qacc().len());
                for (&actual, &expected) in qacc.iter().zip(reference.qacc()) {
                    assert!(
                        (actual - expected).abs() < 1e-8,
                        "{flags:?}: {actual} vs {expected}"
                    );
                }
            }
            accelerations.push(reference.qacc().to_vec());
        }
        assert_ne!(accelerations[0], accelerations[1]);
        assert_ne!(accelerations[0], accelerations[2]);
        assert_eq!(accelerations[3], [0., 0.]);

        let xml = urdf
            .replace("FLAGS", "")
            .replace("<option", r#"<compiler autolimits="false"/><option"#);
        assert!(
            library
                .load_bundle("robot.urdf", xml.as_bytes(), &assets)
                .is_err()
        );
        let error = Model::from_bytes("robot.urdf", xml.as_bytes(), &assets)
            .err()
            .unwrap();
        assert!(error.contains("range requires limited"), "{error}");
    }

    #[test]
    fn urdf_mesh_resources_resolve_like_native_vfs_and_embed_in_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let urdf = br#"<robot name="resource paths">
            <mujoco><compiler strippath="false" meshdir="geometry" fusestatic="false"/></mujoco>
            <link name="world"/>
            <link name="arm">
                <collision name="exact"><geometry><mesh filename="fixtures/exact.obj"/></geometry></collision>
                <collision name="ros">
                    <origin xyz=".6 0 0"/>
                    <geometry><mesh filename="package://robot/meshes/package.obj"/></geometry>
                </collision>
                <collision name="absolute">
                    <origin xyz="1.1 .1 -.1"/>
                    <geometry><mesh filename="/robot-assets/absolute.obj"/></geometry>
                </collision>
                <collision name="legacy">
                    <origin xyz="1.5 -.1 0"/>
                    <geometry><mesh filename="legacy/FlAt.OBJ"/></geometry>
                </collision>
            </link>
            <joint name="hinge" type="continuous">
                <parent link="world"/><child link="arm"/><axis xyz=".2 1 .1"/>
            </joint>
        </robot>"#;
        let mesh = |size| {
            format!(
                "v 0 0 0\nv {size} 0 0\nv 0 .12 0\nv 0 0 .18\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n"
            )
            .into_bytes()
        };
        let assets = Assets::from([
            ("robots/geometry/fixtures/exact.obj".into(), mesh(0.19)),
            ("unrelated/exact.obj".into(), mesh(0.63)),
            ("package://robot/meshes/package.obj".into(), mesh(0.22)),
            ("/robot-assets/absolute.obj".into(), mesh(0.25)),
            ("packed/flat.obj".into(), mesh(0.28)),
        ]);
        let upstream = library
            .load_bundle("robots/arm.urdf", urdf, &assets)
            .unwrap();
        let rust = Model::from_bytes("robots/arm.urdf", urdf, &assets).unwrap();
        drop(assets);
        let from_native = Model::from_bytes(
            "native.mjb",
            &upstream.to_hermetic_mjb().unwrap(),
            &Assets::new(),
        )
        .unwrap();
        let from_rust = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
        let mut reference = upstream.make_data().unwrap();
        let mut exported = from_rust.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        let mut imported = from_native.make_data().unwrap();
        for qvel in [
            reference.qvel_mut(),
            exported.qvel_mut(),
            rust.qvel_mut(),
            imported.qvel_mut(),
        ] {
            qvel[0] = 0.29;
        }
        for _ in 0..5 {
            reference.forward();
            exported.forward();
            rust.forward().unwrap();
            imported.forward().unwrap();
            for (positions, accelerations) in [
                (exported.geom_poses.as_slice(), exported.qacc()),
                (rust.geom_poses(), rust.qacc()),
                (imported.geom_poses(), imported.qacc()),
            ] {
                assert_eq!(positions.len(), 4);
                for (actual, expected) in positions.iter().zip(&reference.geom_poses) {
                    assert!(
                        (actual.translation.vector - expected.translation.vector).norm() < 1e-7
                    );
                    assert!(actual.rotation.angle_to(&expected.rotation) < 1e-7);
                }
                assert!((accelerations[0] - reference.qacc()[0]).abs() < 1e-7);
            }
            reference.step();
            exported.step();
            rust.step().unwrap();
            imported.step().unwrap();
        }
    }

    #[test]
    fn urdf_assets_and_rust_mjb_match_native_dynamics() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let urdf = br#"<robot name="URDF parity">
            <mujoco>
                <compiler discardvisual="false" coordinate="local" usethread="false"
                          saveinertial="true" savecompiled="false" savecanonical="false"/>
                <option timestep=".003" gravity=".2 -.3 -4"><flag contact="disable"/></option>
            </mujoco>
            <link name="world"/>
            <link name="arm">
                <inertial>
                    <origin xyz=".06 .02 .08" rpy=".1 -.2 .3"/>
                    <mass value="1.5"/>
                    <inertia ixx=".12" iyy=".16" izz=".2" ixy=".01" ixz=".014" iyz="-.02"/>
                </inertial>
                <visual name="mesh_visual">
                    <origin xyz=".12 .03 .08" rpy="-.4 .1 .2"/>
                    <geometry><mesh filename="package://robot/meshes/tetra.obj" scale=".5 .6 .8"/></geometry>
                </visual>
                <collision name="arm_collision"><geometry><box size=".16 .18 .2"/></geometry></collision>
            </link>
            <link name="tip">
                <collision name="tip_collision">
                    <geometry><capsule radius=".03" length=".12"/></geometry>
                </collision>
            </link>
            <link name="floating">
                <collision name="floating_collision"><geometry><sphere radius=".09"/></geometry></collision>
            </link>
            <joint name="hinge" type="revolute">
                <origin xyz=".2 .1 .4" rpy="-.1 .4 .2"/>
                <parent link="world"/><child link="arm"/>
                <axis xyz=".1 .6 .3"/><limit lower="-.6" upper=".7" effort="2"/>
                <dynamics damping=".04" friction=".03"/>
            </joint>
            <joint name="weld" type="fixed">
                <origin xyz=".1 .17 -.02" rpy=".4 .2 .1"/>
                <parent link="arm"/><child link="tip"/>
            </joint>
            <joint name="free" type="floating">
                <origin xyz="-1 .2 .5" rpy="-.1 -.4 .2"/>
                <parent link="world"/><child link="floating"/>
                <limit lower="-.4" upper=".6" effort="2"/>
                <dynamics damping=".05" friction=".02"/>
            </joint>
        </robot>"#;
        let assets = Assets::from([(
            "tetra.obj".into(),
            b"v 0 0 0\nv .21 0 0\nv 0 .17 0\nv 0 0 .13\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n"
                .to_vec(),
        )]);
        let library = crate::native::Library::open_installed().unwrap();
        let upstream = library.load_bundle("robot.urdf", urdf, &assets).unwrap();
        let model = Model::from_bytes("robot.urdf", urdf, &assets).unwrap();
        let bytes = model.to_hermetic_mjb().unwrap();
        let exported = library.load_mjb(&bytes).unwrap();
        let reloaded = Model::from_bytes("robot.mjb", &bytes, &Assets::new()).unwrap();
        let imported = Model::from_bytes(
            "upstream.mjb",
            &upstream.to_hermetic_mjb().unwrap(),
            &Assets::new(),
        )
        .unwrap();
        drop(assets);
        assert_eq!(
            model.joint_qpos(model.joint_id("free").unwrap()),
            Some(1..8)
        );
        let reference_scene = upstream.scene();
        for (geoms, meshes) in [
            (model.geoms(), model.meshes()),
            (reloaded.geoms(), reloaded.meshes()),
            (imported.geoms(), imported.meshes()),
            (&exported.scene().geoms, &exported.scene().meshes),
        ] {
            assert_eq!(meshes.len(), 1);
            assert_eq!(geoms.len(), reference_scene.geoms.len());
            for (actual, expected) in geoms.iter().zip(&reference_scene.geoms) {
                assert_eq!(actual.name, expected.name);
                assert_eq!(actual.shape, expected.shape);
            }
        }
        let mut native = upstream.make_data().unwrap();
        let mut exported = exported.make_data().unwrap();
        let mut rust = model.make_data().unwrap();
        let mut reloaded = reloaded.make_data().unwrap();
        let mut imported = imported.make_data().unwrap();
        let initial = [0.27, -0.31, 0.26, 0.17, -0.11, 0.19, -0.13];
        for target in [
            native.qvel_mut(),
            exported.qvel_mut(),
            rust.qvel_mut(),
            reloaded.qvel_mut(),
            imported.qvel_mut(),
        ] {
            target.copy_from_slice(&initial);
        }
        for _ in 0..20 {
            native.forward();
            exported.forward();
            rust.forward().unwrap();
            reloaded.forward().unwrap();
            imported.forward().unwrap();
            for actual in [
                exported.qacc(),
                rust.qacc(),
                reloaded.qacc(),
                imported.qacc(),
            ] {
                for (index, (&a, &b)) in actual.iter().zip(native.qacc()).enumerate() {
                    assert!((a - b).abs() < 1e-8, "acceleration {index}: {a} vs {b}");
                }
            }
            for actual in [
                &exported.geom_poses,
                rust.geom_poses(),
                reloaded.geom_poses(),
                imported.geom_poses(),
            ] {
                for (a, b) in actual.iter().zip(&native.geom_poses) {
                    assert!((a.translation.vector - b.translation.vector).norm() < 1e-7);
                    assert!(a.rotation.angle_to(&b.rotation) < 1e-7);
                }
            }
            native.step();
            exported.step();
            rust.step().unwrap();
            reloaded.step().unwrap();
            imported.step().unwrap();
            for actual in [
                exported.qpos(),
                rust.qpos(),
                reloaded.qpos(),
                imported.qpos(),
            ] {
                for (&a, &b) in actual.iter().zip(native.qpos()) {
                    assert!((a - b).abs() < 1e-9, "position: {a} vs {b}");
                }
            }
        }
    }
}

#[cfg(all(
    test,
    feature = "rust-engine",
    feature = "native-bindings",
    not(target_arch = "wasm32")
))]
mod attachment_tests {
    use super::*;

    #[test]
    fn body_fusion_and_simple_overrides_match_native_and_hermetic_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <compiler fusestatic="true"/>
            <worldbody>
                <body name="discarded" pos=".3 -.2 0" fuse="auto">
                    <body name="anchor" pos="0 .2 .3" fuse="false">
                        <body name="collider" pos=".1 .2 .3">
                            <geom name="anchor_geom" size=".055"/>
                        </body>
                    </body>
                </body>
                <body name="regular" pos=".8 .4 .3" simple="false">
                    <joint type="slide" axis="0 0 1"/>
                    <geom size=".14"/>
                </body>
                <body name="optimized" pos="1.5 .4 .3" simple="auto">
                    <joint type="slide" axis="0 0 1"/>
                    <geom size=".15"/>
                    <body name="fused_marker" simple="false"><site size=".03"/></body>
                </body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let library = crate::native::Library::open_installed().unwrap();
        let native = library
            .load_bundle("model.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let rust_bytes = rust.to_hermetic_mjb().unwrap();
        let native_bytes = native.to_hermetic_mjb().unwrap();
        let rust_import = Model::from_bytes("model.mjb", &native_bytes, &assets).unwrap();
        let native_import = library.load_mjb(&rust_bytes).unwrap();
        for bytes in [&rust_bytes, &native_bytes] {
            let compiled = crate::mjb::read(bytes).unwrap();
            let body_names: Vec<_> = compiled
                .bodies
                .iter()
                .map(|body| body.name.as_str())
                .collect();
            assert_eq!(body_names, ["world", "anchor", "regular", "optimized"]);
            assert_eq!(compiled.bodies[2].simple, 0);
            assert_eq!(compiled.bodies[3].simple, 2);
            assert_eq!(compiled.geoms[0].body, 1);
        }
        let mut reference = native.make_data().unwrap();
        let mut exported = native_import.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        let mut imported = rust_import.make_data().unwrap();
        for qpos in [
            reference.qpos_mut(),
            exported.qpos_mut(),
            rust.qpos_mut(),
            imported.qpos_mut(),
        ] {
            qpos.copy_from_slice(&[0.16, -0.07]);
        }
        reference.forward();
        exported.forward();
        rust.forward().unwrap();
        imported.forward().unwrap();
        for (geoms, qacc) in [
            (exported.geom_poses.as_slice(), exported.qacc()),
            (rust.geom_poses(), rust.qacc()),
            (imported.geom_poses(), imported.qacc()),
        ] {
            assert_eq!(geoms.len(), reference.geom_poses.len());
            for (actual, expected) in geoms.iter().zip(&reference.geom_poses) {
                assert!((actual.translation.vector - expected.translation.vector).norm() < 1e-12);
            }
            for (&actual, &expected) in qacc.iter().zip(reference.qacc()) {
                assert!((actual - expected).abs() < 1e-12);
            }
        }
        for attribute in ["fuse", "simple"] {
            let invalid =
                format!("<mujoco><worldbody><body {attribute}=\"true\"/></worldbody></mujoco>");
            assert!(Model::from_xml(&invalid, &assets).is_err());
            assert!(
                library
                    .load_bundle("model.xml", invalid.as_bytes(), &assets)
                    .is_err()
            );
        }
    }

    #[test]
    fn nested_replicas_match_native_geometry_references_and_motion() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco model="replicas">
            <compiler angle="radian" eulerseq="ZYX"/>
            <option gravity=".2 -.4 -2"><flag contact="disable"/></option>
            <default><default class="module"><joint damping=".07"/><geom material="tint"/></default></default>
            <asset><material name="tint" rgba=".2 .4 .6 1"/></asset>
            <worldbody>
                <body name="anchor" pos=".5 .4 .3">
                    <joint name="base" axis="0 1 0"/><geom name="anchor_geom" size=".08"/>
                </body>
                <frame pos=".1 -.2 .5" euler=".3 -.2 .1">
                    <replicate count="2" sep="/" offset=".7 .2 .1" euler=".23 -.28 .31" childclass="module">
                        <replicate count="3" sep="-" offset=".1 .2 -.04" euler=".13 .27 -.2">
                            <body name="module" pos=".15 -.02 .2" euler="-.4 .17 .13">
                                <joint name="slide" type="slide" axis="1 .2 0"/>
                                <joint name="hinge" axis="0 1 0"/>
                                <geom name="module_geom" type="box" size=".08 .06 .04" mass="1"/>
                                <site name="probe" pos=".12 .03 .04"/>
                            </body>
                        </replicate>
                    </replicate>
                </frame>
                <replicate count="10" sep="_" offset=".1 0 0"><geom name="marker" size=".01"/></replicate>
            </worldbody>
            <contact><pair name="pair" geom1="anchor_geom" geom2="module_geom"/></contact>
            <tendon><fixed name="coupler"><joint joint="base" coef=".4"/><joint joint="slide" coef="1"/></fixed></tendon>
            <actuator><motor name="drive" tendon="coupler"/></actuator>
            <equality>
                <joint name="bend" joint1="hinge" joint2="slide" polycoef="0 .2 0 0 0"/>
                <joint name="across" joint1="hinge" joint2="base"/>
            </equality>
            <sensor>
                <jointpos name="extension" joint="slide"/>
                <tendonpos name="travel" tendon="coupler"/>
                <framepos name="relative" objtype="site" objname="probe" reftype="body" refname="anchor"/>
            </sensor>
            <keyframe><key name="start" qpos=".14 .02 .005"/></keyframe>
        </mujoco>"#;
        let assets = Assets::new();
        let library = crate::native::Library::open_installed().unwrap();
        let native = library
            .load_bundle("replicas.xml", xml.as_bytes(), &assets)
            .unwrap();
        let source = Model::from_xml(xml, &assets).unwrap();
        let bytes = source.to_hermetic_mjb().unwrap();
        let exported = library.load_mjb(&bytes).unwrap();
        let reloaded = Model::from_bytes("replicas.mjb", &bytes, &assets).unwrap();
        let scene = native.scene();
        let encoded = exported.scene();
        assert_eq!(encoded.equality_names, scene.equality_names);
        assert_eq!(encoded.actuator_names, scene.actuator_names);
        assert_eq!(
            scene.actuator_names,
            [
                "drive-0/0",
                "drive-1/0",
                "drive-2/0",
                "drive-0/1",
                "drive-1/1",
                "drive-2/1"
            ]
        );
        assert_eq!(scene.equality_names.len(), 6);
        assert_eq!(scene.keyframe_names, ["start"]);
        assert!(source.geom_id("marker_09").is_some());
        assert!(source.sensor_id("relative-2/1").is_some());
        for geoms in [source.geoms(), reloaded.geoms(), &encoded.geoms] {
            assert_eq!(geoms.len(), scene.geoms.len());
            for (actual, expected) in geoms.iter().zip(&scene.geoms) {
                assert_eq!(actual.name, expected.name);
                assert_eq!(actual.material, expected.material);
            }
        }
        let mut native = native.make_data().unwrap();
        let mut exported = exported.make_data().unwrap();
        let mut source = source.make_data().unwrap();
        let mut reloaded = reloaded.make_data().unwrap();
        native.reset_keyframe(0).unwrap();
        exported.reset_keyframe(0).unwrap();
        source.reset_keyframe(0).unwrap();
        reloaded.reset_keyframe(0).unwrap();
        for ctrl in [
            native.ctrl_mut(),
            exported.ctrl_mut(),
            source.ctrl_mut(),
            reloaded.ctrl_mut(),
        ] {
            for (id, value) in ctrl.iter_mut().enumerate() {
                *value = 0.03 * (id as f64 + 1.);
            }
        }
        for _ in 0..12 {
            native.forward();
            exported.forward();
            source.forward().unwrap();
            reloaded.forward().unwrap();
            for (actual, expected) in [
                (source.qacc(), native.qacc()),
                (reloaded.qacc(), native.qacc()),
                (exported.qacc(), native.qacc()),
                (source.sensordata(), native.sensordata()),
                (reloaded.sensordata(), native.sensordata()),
                (exported.sensordata(), native.sensordata()),
            ] {
                assert_eq!(actual.len(), expected.len());
                for (&a, &b) in actual.iter().zip(expected) {
                    assert!((a - b).abs() < 1e-8, "{a} vs {b}");
                }
            }
            for poses in [
                source.geom_poses(),
                reloaded.geom_poses(),
                &exported.geom_poses,
            ] {
                for (actual, expected) in poses.iter().zip(&native.geom_poses) {
                    assert!(
                        (actual.translation.vector - expected.translation.vector).norm() < 1e-9
                    );
                    assert!(actual.rotation.angle_to(&expected.rotation) < 1e-9);
                }
            }
            native.step();
            exported.step();
            source.step().unwrap();
            reloaded.step().unwrap();
        }
    }

    #[test]
    fn replicated_attached_keyframe_points_to_the_first_replica() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <asset><model name="module" file="module.xml"/></asset>
            <worldbody>
                <replicate count="COUNT" sep="-" offset=".4 0 0">
                    <replicate count="2" sep="_" offset="0 .2 0">
                        <attach model="module" prefix="component/"/>
                    </replicate>
                </replicate>
                <body name="base"><joint/><geom size=".1"/></body>
            </worldbody>
        </mujoco>"#;
        let module = br#"<mujoco>
            <worldbody><body name="part"><joint name="slide" type="slide" ref=".06"/><geom size=".08"/></body></worldbody>
            <actuator><motor name="drive" joint="slide"/></actuator>
            <sensor><jointpos name="position" joint="slide"/></sensor>
            <keyframe><key name="extended" qpos=".12" qvel=".3" ctrl=".2"/></keyframe>
        </mujoco>"#;
        let assets = Assets::from([("module.xml".into(), module.to_vec())]);
        let library = crate::native::Library::open_installed().unwrap();
        for (count, expected) in [("0", &[0.][..]), ("2", &[0.12, 0.06, 0.06, 0.06, 0.])] {
            let xml = xml.replace("COUNT", count);
            let native = library
                .load_bundle("scene.xml", xml.as_bytes(), &assets)
                .unwrap();
            let source = Model::from_xml(&xml, &assets).unwrap();
            let bytes = source.to_hermetic_mjb().unwrap();
            let exported = library.load_mjb(&bytes).unwrap();
            assert_eq!(native.scene().keyframe_names, ["component/extended"]);
            assert_eq!(
                exported.scene().keyframe_names,
                native.scene().keyframe_names
            );
            assert_eq!(
                exported.scene().actuator_names,
                native.scene().actuator_names
            );
            let mut native = native.make_data().unwrap();
            let mut exported = exported.make_data().unwrap();
            let mut source = source.make_data().unwrap();
            native.reset_keyframe(0).unwrap();
            exported.reset_keyframe(0).unwrap();
            source.reset_keyframe(0).unwrap();
            assert_eq!(native.qpos(), expected);
            for state in [State::Position, State::Velocity, State::Control] {
                assert_eq!(source.state(state), native.state(state));
                assert_eq!(exported.state(state), native.state(state));
            }
        }
    }

    #[test]
    fn attached_keyframes_map_state_slots_like_native_mujoco() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let robot = br#"<mujoco model="robot">
            <worldbody>
                <body name="float" pos=".1 .2 .3"><freejoint/><geom size=".08"/></body>
                <body name="slide" pos="0 1 .2">
                    <joint name="travel" type="slide" ref=".4"/><geom size=".1"/>
                </body>
                <body name="tip" mocap="true" pos=".1 .2 .3"><geom size=".08"/></body>
                <body name="base" mocap="true" pos="0 1 0"><geom size=".08"/></body>
            </worldbody>
            <actuator><general joint="travel" dyntype="filter" dynprm=".1"/></actuator>
            <keyframe>
                <key name="pose" time="1.2" qpos=".4 .5 .6 1 0 0 0 .7"
                    qvel=".1 .2 .3 .4 .5 .6 .7" act=".11" ctrl=".2"
                    mpos=".7 .8 .9" mquat="1 0 0 0"/>
                <key name="initial"/>
                <key name="partial" qpos=".8"/>
                <key qpos=".9"/>
            </keyframe>
        </mujoco>"#;
        let nested = br#"<mujoco model="nested">
            <asset><model file="robot.xml"/></asset>
            <worldbody><frame name="inner" pos=".01 .02 .03">
                <attach model="robot" body="slide" prefix="inner/"/>
            </frame></worldbody>
            <keyframe><key name="local" qpos=".87" ctrl=".17"/></keyframe>
        </mujoco>"#;
        let assets = Assets::from([
            ("robot.xml".to_owned(), robot.to_vec()),
            ("nested.xml".to_owned(), nested.to_vec()),
        ]);
        let library = crate::native::Library::open_installed().unwrap();
        for attachments in [
            r#"<frame pos="1 2 3" euler="0 0 90" scale="2"><attach model="robot" prefix="r/"/></frame>"#,
            r#"<attach model="robot" body="slide" prefix="x/"/>
               <attach model="robot" body="tip" prefix="y/"/>
               <attach model="robot" body="float" prefix="z/"/>"#,
            r#"<attach model="robot" prefix="r/"/><attach body="r/slide" prefix="copy/"/>"#,
            r#"<frame scale="1.5"><attach model="nested" frame="inner" prefix="outer/"/></frame>"#,
        ] {
            let xml = format!(
                r#"<mujoco>
                <asset><model file="robot.xml"/><model file="nested.xml"/></asset>
                <worldbody>
                    <body name="parent"><joint name="base_joint" ref="15"/><geom size=".1"/></body>
                    {attachments}
                </worldbody>
                <actuator><motor joint="base_joint"/></actuator>
                <keyframe><key name="home" qpos=".22"/></keyframe>
            </mujoco>"#
            );
            let native = library
                .load_bundle("assembly.xml", xml.as_bytes(), &assets)
                .unwrap();
            let model = Model::from_xml(&xml, &assets).unwrap();
            let bytes = model.to_hermetic_mjb().unwrap();
            let exported = library.load_mjb(&bytes).unwrap();
            let reloaded = Model::from_bytes("assembly.mjb", &bytes, &Assets::new()).unwrap();
            let native_bytes = native.to_hermetic_mjb().unwrap();
            let imported = Model::from_bytes("native.mjb", &native_bytes, &Assets::new()).unwrap();
            let key_names = native.scene().keyframe_names;
            assert_eq!(key_names[0], "home");
            assert!(key_names.len() > 4);
            assert_eq!(exported.scene().keyframe_names, key_names);
            let mut native = native.make_data().unwrap();
            let mut exported = exported.make_data().unwrap();
            let mut source = model.make_data().unwrap();
            let mut binary = reloaded.make_data().unwrap();
            let mut imported = imported.make_data().unwrap();
            for (id, name) in key_names.iter().enumerate() {
                assert_eq!(model.keyframe_id(name), Some(id));
                assert_eq!(reloaded.keyframe_id(name), Some(id));
                native.reset_keyframe(id).unwrap();
                source.reset_keyframe(id).unwrap();
                exported.reset_keyframe(id).unwrap();
                binary.reset_keyframe(id).unwrap();
                imported.reset_keyframe(id).unwrap();
                for state in [
                    State::Time,
                    State::Position,
                    State::Velocity,
                    State::Control,
                    State::Activation,
                    State::MocapPosition,
                    State::MocapQuaternion,
                ] {
                    let expected = native.state(state);
                    for actual in [
                        source.state(state),
                        exported.state(state),
                        binary.state(state),
                        imported.state(state),
                    ] {
                        assert_eq!(actual.len(), expected.len());
                        for (&a, &b) in actual.iter().zip(&expected) {
                            assert!((a - b).abs() < 1e-10, "{name} {state:?}: {a} vs {b}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn self_attachments_share_assets_and_match_native_references() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let template = r#"<mujoco>
            <option gravity=".2 -.4 -2"><flag contact="disable"/></option>
            <default>
                <default class="source"><joint damping=".14"/><geom material="paint"/></default>
                <default class="destination"><joint damping="8"/><geom rgba="1 0 0 1"/></default>
            </default>
            <asset>
                <mesh name="mesh" vertex="0 0 0  .2 0 0  0 .17 0  0 0 .13"/>
                <material name="paint" rgba=".2 .4 .6 1"/>
            </asset>
            <worldbody>TREE</worldbody>
            <tendon>
                <fixed name="inner"><joint joint="a_joint" coef="1.2"/></fixed>
                <fixed name="cross"><joint joint="a_joint" coef="1"/><joint joint="b_joint" coef=".4"/></fixed>
            </tendon>
            <actuator><motor name="drive" tendon="inner"/><motor name="other_drive" tendon="cross"/></actuator>
            <equality><joint name="coupling" joint1="a_joint" joint2="b_joint" polycoef="0 .35 0 0 0"/></equality>
            <sensor>
                <tendonpos name="travel" tendon="cross"/>
                <jointpos name="angle" joint="a_joint"/>
                <framepos name="relative" objtype="body" objname="a" reftype="body" refname="b"/>
                <framepos name="inverse" objtype="body" objname="b" reftype="body" refname="a"/>
            </sensor>
            <custom><text name="global" data="shared metadata"/></custom>
            <keyframe><key name="initial" qpos=".015 -.04" ctrl=".01"/></keyframe>
        </mujoco>"#;
        let original = r#"<frame name="source_frame" childclass="source" pos=".2 .3 1">
            <body name="a" pos=".07 -.05 .11"><joint name="a_joint" axis="0 1 0"/>
                <geom name="visual" type="mesh" mesh="mesh" mass="1"/>
            </body>
        </frame>"#;
        let outside = r#"<body name="b" pos=".8 0 .3"><joint name="b_joint"/><geom size=".1" mass="1.3"/></body>"#;
        let copy = r#"<frame childclass="destination" pos=".4 .5 .2">
            <attach body="a" prefix="copy/"/>
        </frame>"#;
        let second = r#"<frame pos="-.4 0 .2"><attach body="copy/a" prefix="next/"/></frame>"#;
        let frame_copy = r#"<attach frame="source_frame" prefix="frame/"/>"#;
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        for (tree, cross_copied) in [
            (
                format!("{original}{outside}{copy}{second}{frame_copy}"),
                true,
            ),
            (
                format!("{original}{copy}{outside}{second}{frame_copy}"),
                false,
            ),
        ] {
            let xml = template.replace("TREE", &tree);
            let reference = library
                .load_bundle("self.xml", xml.as_bytes(), &assets)
                .unwrap();
            let source = Model::from_xml(&xml, &assets).unwrap();
            let bytes = source.to_hermetic_mjb().unwrap();
            let exported = library.load_mjb(&bytes).unwrap();
            let reloaded = Model::from_bytes("self.mjb", &bytes, &assets).unwrap();
            let expected = reference.scene();
            let exported_scene = exported.scene();
            assert_eq!(source.meshes().len(), 1);
            assert_eq!(source.materials().len(), 1);
            assert_eq!(source.custom_text("global"), Some("shared metadata"));
            assert_eq!(source.custom_text("copy/global"), None);
            assert_eq!(source.keyframe_id("initial"), Some(0));
            assert_eq!(source.keyframe_id("copy/initial"), None);
            assert_eq!(source.equality_id("copy/coupling"), None);
            assert_eq!(source.sensor_id("copy/relative").is_some(), cross_copied);
            assert_eq!(source.sensor_id("copy/inverse").is_some(), cross_copied);
            assert_eq!(
                source.actuator_id("copy/other_drive").is_some(),
                cross_copied
            );
            assert!(source.sensor_id("next/copy/angle").is_some());
            assert!(source.sensor_id("frame/relative").is_some());
            assert_eq!(exported_scene.equality_names, expected.equality_names);
            assert_eq!(exported_scene.actuator_names, expected.actuator_names);
            assert_eq!(
                source.actuator_names().collect::<Vec<_>>(),
                expected.actuator_names
            );
            for geoms in [source.geoms(), reloaded.geoms(), &exported_scene.geoms] {
                assert_eq!(geoms.len(), expected.geoms.len());
                for (actual, expected) in geoms.iter().zip(&expected.geoms) {
                    assert_eq!(actual.name, expected.name);
                    assert_eq!(actual.material, expected.material);
                }
            }
            let mut reference = reference.make_data().unwrap();
            let mut exported = exported.make_data().unwrap();
            let mut source = source.make_data().unwrap();
            let mut reloaded = reloaded.make_data().unwrap();
            reference.reset_keyframe(0).unwrap();
            exported.reset_keyframe(0).unwrap();
            source.reset_keyframe(0).unwrap();
            reloaded.reset_keyframe(0).unwrap();
            for qpos in [exported.qpos(), source.qpos(), reloaded.qpos()] {
                assert_eq!(qpos, reference.qpos());
            }
            for qpos in [
                reference.qpos_mut(),
                exported.qpos_mut(),
                source.qpos_mut(),
                reloaded.qpos_mut(),
            ] {
                qpos.copy_from_slice(&[0.05, 0.13, -0.22, 0.08, 0.1]);
            }
            for qvel in [
                reference.qvel_mut(),
                exported.qvel_mut(),
                source.qvel_mut(),
                reloaded.qvel_mut(),
            ] {
                qvel.copy_from_slice(&[0.2, -0.2, 0.14, 0.08, 0.12]);
            }
            for ctrl in [
                reference.ctrl_mut(),
                exported.ctrl_mut(),
                source.ctrl_mut(),
                reloaded.ctrl_mut(),
            ] {
                for (id, value) in ctrl.iter_mut().enumerate() {
                    *value = 0.01 * (id + 1) as f64;
                }
            }
            for _ in 0..10 {
                reference.forward();
                exported.forward();
                source.forward().unwrap();
                reloaded.forward().unwrap();
                for (actual, expected) in [
                    (source.qacc(), reference.qacc()),
                    (exported.qacc(), reference.qacc()),
                    (reloaded.qacc(), reference.qacc()),
                    (source.sensordata(), reference.sensordata()),
                    (exported.sensordata(), reference.sensordata()),
                    (reloaded.sensordata(), reference.sensordata()),
                ] {
                    assert_eq!(actual.len(), expected.len());
                    for (&actual, &expected) in actual.iter().zip(expected) {
                        assert!((actual - expected).abs() < 1e-8, "{actual} vs {expected}");
                    }
                }
                reference.step();
                exported.step();
                source.step().unwrap();
                reloaded.step().unwrap();
            }
        }
    }

    #[test]
    fn nested_mjcf_attachments_match_native_after_mjb_export() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let assets = Assets::from([
            ("parts/arm.xml".into(), br#"<mujoco model="arm">
                <compiler angle="radian" eulerseq="ZYX" meshdir="meshes"/>
                <default>
                    <geom rgba=".2 .4 .6 1"/>
                    <default class="shared"><joint damping=".2"/><geom material="paint"/></default>
                </default>
                <asset>
                    <mesh file="part.obj"/>
                    <texture name="checks" type="2d" builtin="checker" width="4" height="4"/>
                    <material name="paint" texture="checks"/>
                </asset>
                <worldbody><include file="parts_tree.xml"/></worldbody>
                <worldbody>
                    <body name="outside" pos="0 .8 0">
                        <joint name="outside_joint"/>
                        <geom size=".1" mass="1.4"/>
                    </body>
                </worldbody>
                <tendon><fixed name="transmission"><joint joint="hinge" coef="1.2"/></fixed></tendon>
                <actuator><motor name="drive" tendon="transmission"/></actuator>
                <equality><joint name="cross" joint1="hinge" joint2="outside_joint" polycoef="0 .4 0 0 0"/></equality>
                <sensor>
                    <actuatorfrc name="force" actuator="drive"/>
                    <jointpos name="angle" joint="hinge"/>
                    <framepos name="point" objtype="site" objname="probe"/>
                </sensor>
                <custom><text name="label" data="test assembly"/></custom>
            </mujoco>"#.to_vec()),
            ("parts/parts_tree.xml".into(), br#"<mujocoinclude>
                <frame name="outer" pos="1 .3 .2">
                    <frame name="selected" pos=".2 -.1 .3" euler=".2 -.3 .4" childclass="shared">
                        <body name="link" euler=".12 .17 -.2">
                            <joint name="hinge" range="-.35 .5" axis="0 1 .1"/>
                            <geom name="shape" type="mesh" mesh="part" mass="1" euler="-.4 .1 .2"/>
                            <site name="probe" pos=".11 .02 .18"/>
                        </body>
                    </frame>
                </frame>
            </mujocoinclude>"#.to_vec()),
            ("parts/meshes/part.obj".into(),
             b"v 0 0 0\nv .21 0 0\nv 0 .17 0\nv 0 0 .13\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n".to_vec()),
            ("carrier.xml".into(), br#"<mujoco model="carrier">
                <asset><model file="parts/arm.xml"/></asset>
                <worldbody><frame pos=".12 .08 .33"><attach model="arm" frame="selected" prefix="module/"/></frame></worldbody>
            </mujoco>"#.to_vec()),
        ]);
        let library = crate::native::Library::open_installed().unwrap();
        for (file, name, prefix, joints, equalities) in [
            ("parts/arm.xml", "arm", "part/", 2, 1),
            ("carrier.xml", "carrier", "part/module/", 1, 0),
        ] {
            let xml = format!(
                r#"<mujoco model="assembly">
                <compiler angle="degree" meshdir="parent_meshes" autolimits="false"/>
                <option gravity=".2 .5 -2"><flag contact="disable"/></option>
                <default><default class="shared"><joint damping="8"/><geom rgba="1 0 0 1"/></default></default>
                <asset><model file="{file}" content_type="text/xml"/></asset>
                <worldbody>
                    <body name="mount" childclass="shared" pos=".1 .2 .3">
                        <attach model="{name}" prefix="part/"/>
                    </body>
                </worldbody>
            </mujoco>"#
            );
            let native = library
                .load_bundle("assembly.xml", xml.as_bytes(), &assets)
                .unwrap();
            let source = Model::from_xml(&xml, &assets).unwrap();
            let bytes = source.to_hermetic_mjb().unwrap();
            let exported = library.load_mjb(&bytes).unwrap();
            let binary = Model::from_bytes("assembly.mjb", &bytes, &Assets::new()).unwrap();
            let scene = native.scene();
            let exported_scene = exported.scene();
            assert_eq!(source.actuator_id(&format!("{prefix}drive")), Some(0));
            assert_eq!(source.joint_id(&format!("{prefix}hinge")), Some(0));
            assert_eq!(source.sensor_id(&format!("{prefix}point")), Some(2));
            assert_eq!(
                source.custom_text(&format!("{prefix}label")),
                Some("test assembly")
            );
            assert_eq!(scene.equality_names.len(), equalities);
            assert_eq!(exported_scene.equality_names, scene.equality_names);
            assert_eq!(source.meshes().len(), 1);
            assert_eq!(source.materials().len(), 1);
            assert_eq!(source.textures().len(), 1);
            for geoms in [source.geoms(), binary.geoms(), &exported_scene.geoms] {
                assert_eq!(geoms.len(), scene.geoms.len());
                for (actual, expected) in geoms.iter().zip(&scene.geoms) {
                    assert_eq!(actual.name, expected.name);
                    assert_eq!(actual.shape, expected.shape);
                    assert_eq!(actual.rgba, expected.rgba);
                    assert_eq!(actual.material, expected.material);
                }
            }
            let mut native = native.make_data().unwrap();
            let mut exported = exported.make_data().unwrap();
            let mut source = source.make_data().unwrap();
            let mut binary = binary.make_data().unwrap();
            for qpos in [
                native.qpos_mut(),
                exported.qpos_mut(),
                source.qpos_mut(),
                binary.qpos_mut(),
            ] {
                assert_eq!(qpos.len(), joints);
                qpos[0] = 0.23;
            }
            for ctrl in [
                native.ctrl_mut(),
                exported.ctrl_mut(),
                source.ctrl_mut(),
                binary.ctrl_mut(),
            ] {
                ctrl[0] = 0.025;
            }
            for _ in 0..10 {
                native.forward();
                exported.forward();
                source.forward().unwrap();
                binary.forward().unwrap();
                for (actual, reference) in [
                    (source.qacc(), native.qacc()),
                    (binary.qacc(), native.qacc()),
                    (exported.qacc(), native.qacc()),
                    (source.sensordata(), native.sensordata()),
                    (binary.sensordata(), native.sensordata()),
                    (exported.sensordata(), native.sensordata()),
                ] {
                    assert_eq!(actual.len(), reference.len());
                    for (&actual, &expected) in actual.iter().zip(reference) {
                        assert!((actual - expected).abs() < 1e-8, "{actual} vs {expected}");
                    }
                }
                native.step();
                exported.step();
                source.step().unwrap();
                binary.step().unwrap();
            }
        }
    }
}

#[cfg(all(
    test,
    feature = "rust-engine",
    feature = "native-bindings",
    not(target_arch = "wasm32")
))]
mod sampling_tests {
    use super::*;

    #[test]
    fn delayed_actuator_controls_match_native_and_hermetic_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let mjcf = r#"<mujoco>
            <option integrator="INTEGRATOR" timestep=".008" gravity="0 0 0">
                <flag contact="disable" actuation="ACTUATION"/>
            </option>
            <default>
                <default class="lag">
                    <general nsample="8" delay=".019" interp="linear"/>
                    <motor interp="zoh"/>
                </default>
            </default>
            <worldbody>
                <body name="axis1">
                    <joint type="slide" name="x" axis="1 0 0" stiffness="1.3" damping=".2"/>
                    <geom type="sphere" size=".09" mass="1.2"/>
                </body>
                <body name="axis2">
                    <joint type="slide" name="y" axis="0 1 0" stiffness=".8" damping=".13"/>
                    <geom type="sphere" size=".08" mass=".91"/>
                </body>
                <body name="rotor">
                    <joint type="ball" name="rot" damping=".018"/>
                    <geom type="sphere" size=".24" mass="1.1"/>
                </body>
            </worldbody>
            <actuator>
                <motor name="held" joint="x" class="lag" ctrlrange="-.35 .25" gear="1.2"/>
                <general name="filtered" joint="x" dyntype="filter" dynprm=".051" gainprm="1.6"
                         actearly="true" nsample="6" delay=".015" interp="linear"/>
                <pid name="servo" joint="y" input="pos vel ff" kp="4" ki=".35" kv=".15"
                     ctrlrange="-.12 .15" velrange="-.22 .31" ffrange="-.7 .8"
                     nsample="6" delay=".021" interp="cubic"/>
                <motor name="history-only" joint="y" nsample="2" interp="linear" gear=".2"/>
                <general name="affine" joint="x" gaintype="affine" gainprm=".5 .22 -.15"
                         biastype="affine" biasprm=".03 -.22 -.15" nsample="5" delay=".014"/>
                <orientation name="rotor-servo" joint="rot" input="quat" kp=".44" kv=".06"
                             nsample="6" delay=".023" interp="cubic"/>
            </actuator>
            <sensor>
                <actuatorfrc name="force" actuator="servo" nsample="5" delay=".013" interp="cubic"/>
                <jointpos name="xpos" joint="x" nsample="3" interval=".019 -.003"/>
            </sensor>
            <keyframe><key name="jump" time=".314" qpos=".14 -.2 1 0 0 0" qvel="-.23 .18 0 .02 -.06"/></keyframe>
        </mujoco>"#;

        for (integrator, enabled) in [
            ("Euler", "enable"),
            ("RK4", "enable"),
            ("implicit", "enable"),
            ("implicitfast", "enable"),
            ("discrete", "enable"),
            ("Euler", "disable"),
        ] {
            let xml = mjcf
                .replace("INTEGRATOR", integrator)
                .replace("ACTUATION", enabled);
            let native = library
                .load_bundle("controls.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_bytes("controls.xml", xml.as_bytes(), &assets).unwrap();
            let native_mjb = native.to_hermetic_mjb().unwrap();
            let rust_mjb = rust.to_hermetic_mjb().unwrap();
            let reloaded = Model::from_bytes("controls.mjb", &native_mjb, &assets).unwrap();
            let exported = library.load_mjb(&rust_mjb).unwrap();
            let mut native = [native.make_data().unwrap(), exported.make_data().unwrap()];
            let mut rust = [rust.make_data().unwrap(), reloaded.make_data().unwrap()];
            let compare = |step: usize, stage: &str, actual: &[f64], expected: &[f64]| {
                assert_eq!(actual.len(), expected.len());
                for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (actual - expected).abs() < 3e-8,
                        "{integrator} actuation {enabled} at step {step}, {stage} channel {index}: {actual} vs {expected}"
                    );
                }
            };
            for step in 0..70 {
                match step {
                    16 => {
                        native[1].reset();
                        rust[1].reset();
                        for state in [
                            State::Time,
                            State::Position,
                            State::Velocity,
                            State::Activation,
                            State::Warmstart,
                            State::Control,
                            State::History,
                        ] {
                            let expected = native[0].state(state);
                            let actual = rust[0].state(state);
                            native[1].set_state(state, &actual).unwrap();
                            rust[1].set_state(state, &expected).unwrap();
                        }
                    }
                    29 => {
                        for data in &mut native {
                            data.reset_keyframe(0).unwrap();
                        }
                        for data in &mut rust {
                            data.reset_keyframe(0).unwrap();
                        }
                    }
                    51 => {
                        native.iter_mut().for_each(|data| data.reset());
                        rust.iter_mut().for_each(|data| data.reset());
                    }
                    _ => {}
                }
                if matches!(step, 0 | 29 | 51) {
                    for data in &rust {
                        compare(
                            step,
                            "initial history",
                            &data.state(State::History),
                            &native[0].state(State::History),
                        );
                        compare(step, "initial controls", data.ctrl(), native[0].ctrl());
                    }
                }
                let t = step as f64;
                let rotation = nalgebra::UnitQuaternion::from_scaled_axis(nalgebra::Vector3::new(
                    0.18 * (t * 0.13).cos(),
                    0.14 * (t * 0.19).sin(),
                    0.12 * (t * 0.41).cos(),
                ));
                let q = rotation.quaternion();
                let controls = [
                    (t * 0.67).sin(),
                    (t * 0.74).cos() * 0.23,
                    (t * 0.23).sin() * 0.61,
                    (t * 0.43).cos() * 0.49,
                    (t * 0.37).cos() * 0.92,
                    (t * 0.44).sin() * 0.37,
                    (t * 0.32).sin() * 0.47,
                    q.w,
                    q.i,
                    q.j,
                    q.k,
                ];
                for data in &mut native {
                    data.ctrl_mut().copy_from_slice(&controls);
                    data.forward();
                    data.forward();
                }
                for data in &mut rust {
                    data.ctrl_mut().copy_from_slice(&controls);
                    data.forward().unwrap();
                    data.forward().unwrap();
                    compare(
                        step,
                        "force before step",
                        data.actuator_force(),
                        native[0].actuator_force(),
                    );
                }
                native.iter_mut().for_each(|data| data.step());
                rust.iter_mut().for_each(|data| data.step().unwrap());
                for state in [
                    State::Position,
                    State::Velocity,
                    State::Activation,
                    State::Control,
                    State::History,
                ] {
                    let expected = native[0].state(state);
                    let stage = format!("{state:?}");
                    compare(step, &stage, &native[1].state(state), &expected);
                    for data in &rust {
                        compare(step, &stage, &data.state(state), &expected);
                    }
                }
                for data in &rust {
                    compare(step, "acceleration", data.qacc(), native[0].qacc());
                    compare(
                        step,
                        "sensor outputs",
                        data.sensordata(),
                        native[0].sensordata(),
                    );
                }
            }
        }
    }

    #[test]
    fn energy_matches_native_and_hermetic_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let mjcf = r#"<mujoco>
            <compiler angle="radian"/>
            <option integrator="INTEGRATOR" timestep=".006" gravity=".4 -.8 -3">
                <flag contact="disable" FLAGS/>
            </option>
            <worldbody>
                <body name="slider" pos=".1 .2 .3">
                    <joint name="slide" type="slide" axis=".6 -.1 1" stiffness="4 .8 .3"
                           springref=".13" springyield=".04" damping=".2" armature=".26"/>
                    <geom size=".09" mass="2"/>
                    <body pos=".1 .2 .3">
                        <joint name="ball" type="ball" stiffness="1.2 .6 .3"/>
                        <geom type="box" size=".11 .16 .08" pos=".25 .03 .06" mass="1.5"/>
                    </body>
                </body>
                <body name="floating" pos="1 .2 .3">
                    <joint type="free" stiffness="1.3 .7 .2"/>
                    <geom type="box" size=".19 .1 .07" pos=".12 -.07 .05" mass=".9"/>
                </body>
            </worldbody>
            <tendon><fixed name="spring" stiffness="2 .5 .7" springlength="-.07 .03"
                springyield=".08" armature=".18"><joint joint="slide" coef=".7"/></fixed></tendon>
            <actuator>
                <motor joint="slide" armature=".12"/>
                <motor tendon="spring" armature=".08"/>
            </actuator>
            <deformable>
                <flex name="cord" dim="1" body="world slider floating"
                      vertex="-.1 .12 .24 .04 -.11 .08 .21 -.03 .04" element="0 1 1 2">
                    <edge stiffness="EDGE_STIFFNESS"/>
                </flex>
            </deformable>
            <sensor>SENSORS</sensor>
        </mujoco>"#;
        let live = r#"<e_potential name="potential"/><e_kinetic name="kinetic" cutoff=".16"/>"#;
        let delayed = r#"<e_potential nsample="6" delay=".008" interp="linear"/>
                         <e_kinetic nsample="6" delay=".01" interp="cubic"/>"#;
        let mixed = format!("<e_kinetic name=\"live-kinetic\"/>{delayed}");
        for (integrator, flags, sensors) in [
            ("Euler", "", live),
            ("Euler", "", delayed),
            ("Euler", "", mixed.as_str()),
            ("Euler", "energy=\"enable\"", mixed.as_str()),
            ("Euler", "sensor=\"disable\"", delayed),
            ("implicit", "gravity=\"disable\"", live),
            ("discrete", "spring=\"disable\" energy=\"enable\"", live),
            ("RK4", "energy=\"enable\"", delayed),
            ("RK4", "", delayed),
            ("Euler", "energy=\"enable\" sensor=\"disable\"", ""),
        ] {
            let xml = mjcf
                .replace("INTEGRATOR", integrator)
                .replace(
                    "EDGE_STIFFNESS",
                    if integrator == "discrete" { "0" } else { "19" },
                )
                .replace("FLAGS", flags)
                .replace("SENSORS", sensors);
            let native = library
                .load_bundle("energy.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_bytes("energy.xml", xml.as_bytes(), &assets).unwrap();
            let from_native =
                Model::from_bytes("energy.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                    .unwrap();
            let from_rust = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
            let mut rust = [rust.make_data().unwrap(), from_native.make_data().unwrap()];
            let mut native = [native.make_data().unwrap(), from_rust.make_data().unwrap()];
            let position = [
                -0.24, 0.93, 0.22, -0.19, 0.17, 1.05, 0.19, 0.38, 0.98, -0.08, 0.1, -0.12,
            ];
            let velocity = [
                -0.23, 0.4, 0.17, 0.29, -0.38, 0.24, 0.17, -0.29, 0.42, -0.37,
            ];
            for data in &mut rust {
                data.set_state(State::Position, &position).unwrap();
                data.set_state(State::Velocity, &velocity).unwrap();
            }
            for data in &mut native {
                data.set_state(State::Position, &position).unwrap();
                data.set_state(State::Velocity, &velocity).unwrap();
            }
            for step in 0..18 {
                for advance in [false, true] {
                    for data in &mut native {
                        if advance {
                            data.step();
                        } else {
                            data.forward();
                        }
                    }
                    for data in &mut rust {
                        if advance {
                            data.step().unwrap();
                        } else {
                            data.forward().unwrap();
                        }
                    }
                    for (source, actual, expected) in [
                        (
                            "Rust energy",
                            rust[0].energy().as_slice(),
                            native[0].energy().as_slice(),
                        ),
                        (
                            "Native MJB energy",
                            rust[1].energy().as_slice(),
                            native[0].energy().as_slice(),
                        ),
                        (
                            "Rust MJB energy",
                            native[1].energy().as_slice(),
                            native[0].energy().as_slice(),
                        ),
                        ("Rust sensors", rust[0].sensordata(), native[0].sensordata()),
                        (
                            "Native MJB sensors",
                            rust[1].sensordata(),
                            native[0].sensordata(),
                        ),
                        (
                            "Rust MJB sensors",
                            native[1].sensordata(),
                            native[0].sensordata(),
                        ),
                    ] {
                        assert_eq!(actual.len(), expected.len());
                        for (channel, (actual, expected)) in actual.iter().zip(expected).enumerate()
                        {
                            assert!(
                                (actual - expected).abs() < 2e-8,
                                "{integrator} {flags} {sensors} step {step} advance {advance}, {source} channel {channel}: {actual} vs {expected}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn timed_sensor_samples_match_native_and_hermetic_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let mjcf = r#"<mujoco>
            <option integrator="INTEGRATOR" timestep=".01" gravity="0 0 0">
                <flag contact="disable" sensor="SENSORS"/>
            </option>
            <worldbody>
                <body name="arm">
                    <joint name="hinge" damping=".2" stiffness=".3"/>
                    <geom type="box" pos=".11 .06 .03" size=".12 .085 .05" mass="1.1"/>
                    <site name="tip" pos=".3 .13 -.08"/>
                </body>
            </worldbody>
            <actuator><motor name="motor" joint="hinge" gear=".085"/></actuator>
            <sensor>
                <clock name="live"/>
                <clock name="history-only" nsample="7"/>
                <clock name="long-delay" nsample="3" delay=".04"/>
                <clock name="held" nsample="6" interval=".025 -.016"/>
                <clock name="substep" nsample="2" interval=".006 -.002"/>
                <jointpos name="zoh" joint="hinge" nsample="6" delay=".021" interp="zoh"/>
                <jointvel name="linear" joint="hinge" nsample="6" delay=".021" interp="linear"/>
                <framepos name="cubic" objtype="site" objname="tip" nsample="6" delay=".037"
                          interval=".025 -.012" interp="cubic"/>
                <actuatorfrc name="force" actuator="motor" nsample="5" delay=".018" interp="cubic"/>
                <accelerometer name="accel" site="tip" nsample="5" delay=".018" interp="linear"/>
                <subtreelinvel name="comvel" body="arm" nsample="5" delay=".017" interp="cubic"/>
                <clock name="one-sample" nsample="1" delay=".012" interp="cubic"/>
            </sensor>
            <keyframe><key name="start" time=".37" qpos=".25" qvel="-.15" ctrl=".08"/></keyframe>
        </mujoco>"#;

        for (integrator, enabled) in [
            ("Euler", "enable"),
            ("implicit", "enable"),
            ("implicitfast", "enable"),
            ("RK4", "enable"),
            ("discrete", "enable"),
            ("RK4", "disable"),
        ] {
            let xml = mjcf
                .replace("INTEGRATOR", integrator)
                .replace("SENSORS", enabled);
            let native = library
                .load_bundle("sampling.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_bytes("sampling.xml", xml.as_bytes(), &assets).unwrap();
            let native_mjb = native.to_hermetic_mjb().unwrap();
            let rust_mjb = rust.to_hermetic_mjb().unwrap();
            let reloaded = Model::from_bytes("sampling.mjb", &native_mjb, &assets).unwrap();
            let exported = library.load_mjb(&rust_mjb).unwrap();
            let mut native = [native.make_data().unwrap(), exported.make_data().unwrap()];
            let mut rust = [rust.make_data().unwrap(), reloaded.make_data().unwrap()];
            let compare = |step: usize, stage: &str, actual: &[f64], expected: &[f64]| {
                assert_eq!(actual.len(), expected.len());
                for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (actual - expected).abs() < 2e-9,
                        "{integrator} {enabled} at step {step}, {stage} channel {index}: {actual} vs {expected}"
                    );
                }
            };
            for step in 0..72 {
                if step == 30 {
                    for data in &mut native {
                        data.reset_keyframe(0).unwrap();
                    }
                    for data in &mut rust {
                        data.reset_keyframe(0).unwrap();
                    }
                } else if step == 51 {
                    native.iter_mut().for_each(|data| data.reset());
                    rust.iter_mut().for_each(|data| data.reset());
                } else if step == 25 {
                    native[1].reset();
                    rust[1].reset();
                    for state in [
                        State::Time,
                        State::Position,
                        State::Velocity,
                        State::History,
                    ] {
                        let native_state = native[0].state(state);
                        let rust_state = rust[0].state(state);
                        native[1].set_state(state, &rust_state).unwrap();
                        rust[1].set_state(state, &native_state).unwrap();
                    }
                }
                let ctrl = ((step as f64) * 0.71).sin() + ((step as f64) * 0.24).cos();
                for data in &mut native {
                    data.ctrl_mut()[0] = ctrl;
                    data.forward();
                    data.forward();
                }
                for data in &mut rust {
                    data.ctrl_mut()[0] = ctrl;
                    data.forward().unwrap();
                    data.forward().unwrap();
                    compare(step, "forward", data.sensordata(), native[0].sensordata());
                }
                native.iter_mut().for_each(|data| data.step());
                rust.iter_mut().for_each(|data| data.step().unwrap());
                compare(
                    step,
                    "native from Rust MJB",
                    native[1].sensordata(),
                    native[0].sensordata(),
                );
                let history = native[0].state(State::History);
                compare(
                    step,
                    "native from Rust MJB history",
                    &native[1].state(State::History),
                    &history,
                );
                for data in &rust {
                    compare(step, "step", data.sensordata(), native[0].sensordata());
                    compare(step, "history", &data.state(State::History), &history);
                }
            }
        }
    }
}

#[cfg(all(
    test,
    feature = "rust-engine",
    feature = "native-bindings",
    not(target_arch = "wasm32")
))]
mod plasticity_tests {
    use super::*;

    #[test]
    fn attached_plastic_keyframes_scale_and_match_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let module = br#"<mujoco model="module">
            <worldbody>
                <body name="slider">
                    <joint name="joint" type="slide" axis="0 1 0" springref=".04"
                           stiffness="1.1 .73 .21" damping=".11 .19 .03" springyield=".09"/>
                    <geom size=".14" mass="1.2"/>
                </body>
            </worldbody>
            <tendon>
                <fixed name="link" stiffness="1.3" springlength=".03 .08" springyield=".1">
                    <joint joint="joint" coef=".63"/>
                </fixed>
            </tendon>
            <keyframe><key name="trained" qpos=".26" qvel="-.15" plastic=".17 .11 .18"/></keyframe>
        </mujoco>"#;
        let xml = br#"<mujoco>
            <option gravity="0 0 0"><flag contact="disable"/></option>
            <asset><model file="module.xml"/></asset>
            <worldbody>
                <body name="carrier">
                    <joint name="carrier_slide" type="slide" axis="1 0 0" springref=".1"
                           stiffness=".8" springyield=".07"/>
                    <geom size=".19" mass=".9"/>
                </body>
                <frame scale="1.5"><attach model="module" body="slider" prefix="a/"/></frame>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::from([("module.xml".into(), module.to_vec())]);
        let native = library.load_bundle("assembly.xml", xml, &assets).unwrap();
        let rust = Model::from_bytes("assembly.xml", xml, &assets).unwrap();
        let bytes = rust.to_hermetic_mjb().unwrap();
        let exported = library.load_mjb(&bytes).unwrap();
        let mut native = native.make_data().unwrap();
        let mut exported = exported.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        native.reset_keyframe(0).unwrap();
        exported.reset_keyframe(0).unwrap();
        rust.reset_keyframe(0).unwrap();
        let check = |actual: &[f64], expected: &[f64]| {
            assert_eq!(actual.len(), expected.len());
            for (&a, &b) in actual.iter().zip(expected) {
                assert!((a - b).abs() < 1e-10, "{actual:?} vs {expected:?}");
            }
        };
        check(&native.state(State::Plastic), &[0.1, 0.255, 0.165, 0.27]);
        for _ in 0..10 {
            native.step();
            exported.step();
            rust.step().unwrap();
            check(&rust.state(State::Plastic), &native.state(State::Plastic));
            check(
                &exported.state(State::Plastic),
                &native.state(State::Plastic),
            );
            check(rust.qpos(), native.qpos());
            check(rust.qvel(), native.qvel());
            check(rust.qacc(), native.qacc());
        }
    }

    #[test]
    fn polynomial_joint_springs_and_dampers_match_native_and_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let source = r#"<mujoco>
            <compiler angle="degree" alignfree="false"/>
            <option integrator="INTEGRATOR" solver="SOLVER" timestep=".007" gravity="0 0 0" tolerance="1e-13">
                <flag contact="disable" FLAGS/>
            </option>
            <default>
                <default class="linear-track"><joint damping="0 .27 .11" stiffness=".14 -1.3 .37"/></default>
            </default>
            <worldbody>
                <body pos=".15 -.2 .5">
                    <joint class="linear-track" name="slide" type="slide" axis="1 0 0"
                           springref=".025" springyield=".27" stiffness=".2" damping="0 .33"/>
                    <geom size=".13" mass="1.1"/>
                    <body pos=".15 .1 -.03">
                        <joint name="hinge" axis="1 -.37 .2" springref="-8" springyield="19"
                               springdamper=".75 .82" stiffness="-1 -.17 .3" damping=".022 .017 -.002"/>
                        <geom pos=".1 .07 .15" size=".13" mass=".71"/>
                    </body>
                </body>
                <body pos="-.3 .25 .2">
                    <joint name="ball" type="ball" stiffness=".4 .99 .15" damping=".019 .04 .01"/>
                    <geom size=".22" mass="1.3"/>
                </body>
                <body pos="-.25 -.14 .3" quat=".98 .03 .13 .12">
                    <joint name="free" type="free" stiffness=".16 -.27 .2" damping=".23 -.25 .03"/>
                    <geom size=".27" mass="1.6"/>
                </body>
            </worldbody>
            <tendon>
                <fixed name="coupled" stiffness="1.3 -.61 .23" damping=".042 .14 -.018"
                       springlength="-.03 .06">
                    <joint joint="slide" coef=".81"/><joint joint="hinge" coef="-.39"/>
                </fixed>
            </tendon>
            <actuator>
                <motor joint="slide" gear=".53" damping=".061 -.11 .03"/>
                <motor joint="slide" gear="-.31" damping=".056 .12 -.021"/>
                <motor tendon="coupled" gear=".32" damping=".13 -.08 .03"/>
            </actuator>
            <keyframe><key name="start"
                qpos=".34 -.26 .91 .31 -.12 .17   .12 -.43 .27 .87 -.25 .11 .22"
                qvel="-.66 .44 .17 .29 -.38     .95 -.35 .51 .68 -.77 .52"/></keyframe>
        </mujoco>"#;
        for (integrator, solver, flags) in [
            ("Euler", "Newton", ""),
            ("Euler", "Newton", r#"eulerdamp="disable""#),
            ("RK4", "Newton", ""),
            ("implicit", "Newton", ""),
            ("implicitfast", "Newton", ""),
            ("discrete", "Newton", ""),
            ("discrete", "PGS", ""),
            ("discrete", "Newton", r#"spring="disable""#),
            ("discrete", "Newton", r#"damper="disable""#),
        ] {
            let xml = source
                .replace("INTEGRATOR", integrator)
                .replace("SOLVER", solver)
                .replace("FLAGS", flags);
            let native = library
                .load_bundle("polynomial.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_bytes("polynomial.xml", xml.as_bytes(), &assets).unwrap();
            let native_bytes = native.to_hermetic_mjb().unwrap();
            let rust_bytes = rust.to_hermetic_mjb().unwrap();
            let from_native = Model::from_bytes("polynomial.mjb", &native_bytes, &assets).unwrap();
            let from_rust = library.load_mjb(&rust_bytes).unwrap();
            let mut native = [native.make_data().unwrap(), from_rust.make_data().unwrap()];
            let mut rust = [rust.make_data().unwrap(), from_native.make_data().unwrap()];
            for data in &mut native {
                data.reset_keyframe(0).unwrap();
            }
            for data in &mut rust {
                data.reset_keyframe(0).unwrap();
            }
            let compare = |step: usize, stage: &str, actual: &[f64], expected: &[f64]| {
                assert_eq!(actual.len(), expected.len());
                for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (actual - expected).abs() < 2e-8,
                        "{integrator} {solver} {flags} step {step} {stage}[{index}]: {actual} vs {expected}"
                    );
                }
            };
            let compiled_native = crate::mjb::read(&native_bytes).unwrap();
            let compiled_rust = crate::mjb::read(&rust_bytes).unwrap();
            for (i, (actual, expected)) in compiled_rust
                .joints
                .iter()
                .zip(&compiled_native.joints)
                .enumerate()
            {
                compare(
                    i,
                    "compiled stiffness",
                    &actual.stiffness,
                    &expected.stiffness,
                );
            }
            for (i, (actual, expected)) in compiled_rust
                .dofs
                .iter()
                .zip(&compiled_native.dofs)
                .enumerate()
            {
                compare(i, "compiled damping", &actual.damping, &expected.damping);
            }
            for step in 0..19 {
                let t = (step as f64) * 0.51;
                let controls = [0.07 * t.sin(), 0.04 * t.cos(), -0.03 * (2. * t).cos()];
                for data in &mut native {
                    data.ctrl_mut().copy_from_slice(&controls);
                    data.step();
                }
                for data in &mut rust {
                    data.ctrl_mut().copy_from_slice(&controls);
                    data.step().unwrap();
                    compare(step, "position", data.qpos(), native[0].qpos());
                    compare(step, "acceleration", data.qacc(), native[0].qacc());
                    compare(step, "velocity", data.qvel(), native[0].qvel());
                    compare(
                        step,
                        "plastic state",
                        &data.state(State::Plastic),
                        &native[0].state(State::Plastic),
                    );
                }
                compare(
                    step,
                    "exported MJB velocity",
                    native[1].qvel(),
                    native[0].qvel(),
                );
            }
        }
    }

    #[test]
    fn joint_and_tendon_yield_match_native_and_hermetic_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let mjcf = r#"<mujoco>
            <compiler angle="degree"/>
            <option integrator="INTEGRATOR" timestep=".006" gravity="0 0 0">
                <flag contact="disable" spring="SPRING"/>
            </option>
            <worldbody>
                <site name="base" pos="-.3 .21 .09"/>
                <body pos=".08 .07 .03">
                    <joint type="slide" name="slide" axis=".8 .6 0" springref=".02"
                           stiffness="1.6" damping=".08" springyield=".032"/>
                    <geom size=".12" mass=".8"/>
                    <site name="anchor" pos=".11 -.03 .16"/>
                    <body pos=".12 .04 -.08">
                        <joint name="hinge" axis="1 .4 .2" ref="3" springref="-4"
                               stiffness=".22" damping=".012" springyield="6"/>
                        <geom size=".13" mass=".6" pos=".06 -.02 .05"/>
                        <site name="tip" pos="-.02 .16 .15"/>
                    </body>
                </body>
                <body pos="-.5 .12 -.08">
                    <joint type="ball" name="ball" stiffness=".32" damping=".014" springyield="9"/>
                    <geom size=".15" mass=".8"/>
                </body>
            </worldbody>
            <tendon>
                <fixed name="fixed" stiffness=".85" damping=".04" springlength="0 .042" springyield=".025">
                    <joint joint="slide" coef=".81"/><joint joint="hinge" coef=".39"/>
                </fixed>
                <spatial name="path" stiffness="1.3" damping=".037" springyield=".028">
                    <site site="base"/><site site="anchor"/><site site="tip"/>
                </spatial>
            </tendon>
            <keyframe>
                <key name="authored" qpos=".24 -.32 .91 .31 -.12 .17" qvel="-.23 .4 .17 .29 -.38"
                     plastic=".1 -.097 .95 -.15 .18 .2 0 .078 .61 .74"/>
                <key name="rest"/>
                <key name="partial" plastic=".12 nan 1 0 0 0 nan .078 nan nan"/>
                <key name="zero_reference" qpos="0 0 .94 .2 .16 .14" plastic=".04 0 0 0 0 0 0 .078 nan nan"/>
            </keyframe>
        </mujoco>"#;
        for (integrator, spring) in [
            ("Euler", "enable"),
            ("RK4", "enable"),
            ("implicit", "enable"),
            ("implicitfast", "enable"),
            ("discrete", "enable"),
            ("RK4", "disable"),
        ] {
            let xml = mjcf
                .replace("INTEGRATOR", integrator)
                .replace("SPRING", spring);
            let native = library
                .load_bundle("springs.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_bytes("springs.xml", xml.as_bytes(), &assets).unwrap();
            let native_bytes = native.to_hermetic_mjb().unwrap();
            let rust_bytes = rust.to_hermetic_mjb().unwrap();
            let from_native = Model::from_bytes("springs.mjb", &native_bytes, &assets).unwrap();
            let from_rust = library.load_mjb(&rust_bytes).unwrap();
            let mut reference = native.make_data().unwrap();
            let mut exported = from_rust.make_data().unwrap();
            let mut rust = [rust.make_data().unwrap(), from_native.make_data().unwrap()];
            let compare = |step: usize, stage: &str, actual: &[f64], expected: &[f64]| {
                assert_eq!(actual.len(), expected.len());
                for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (actual - expected).abs() < 3e-8,
                        "{integrator} spring {spring} step {step} {stage}[{i}]: {actual} vs {expected}"
                    );
                }
            };
            for step in 0..44 {
                if matches!(step, 0 | 17 | 36 | 40) {
                    let index = match step {
                        0 => 0,
                        17 => 1,
                        36 => 2,
                        _ => 3,
                    };
                    reference.reset_keyframe(index).unwrap();
                    exported.reset_keyframe(index).unwrap();
                    rust.iter_mut()
                        .for_each(|data| data.reset_keyframe(index).unwrap());
                } else if step == 33 {
                    reference.reset();
                    exported.reset();
                    rust.iter_mut().for_each(|data| data.reset());
                }
                if step == 7 {
                    let mut saved = reference.state(State::Plastic);
                    saved[0] -= 0.013;
                    rust[0].set_state(State::Plastic, &saved).unwrap();
                    exported
                        .set_state(State::Plastic, &rust[0].state(State::Plastic))
                        .unwrap();
                    reference.set_state(State::Plastic, &saved).unwrap();
                    rust[1]
                        .set_state(State::Plastic, &reference.state(State::Plastic))
                        .unwrap();
                }
                if matches!(step, 10 | 24) {
                    let position = if step == 10 {
                        [-0.18, -0.6]
                    } else {
                        [0.27, 0.48]
                    };
                    reference.qpos_mut()[..2].copy_from_slice(&position);
                    exported.qpos_mut()[..2].copy_from_slice(&position);
                    for data in &mut rust {
                        data.qpos_mut()[..2].copy_from_slice(&position);
                    }
                }
                let pre = reference.state(State::Plastic);
                assert_eq!(pre.len(), 10);
                reference.forward();
                exported.forward();
                for data in &mut rust {
                    data.forward().unwrap();
                    compare(step, "pre-step plastic", &data.state(State::Plastic), &pre);
                    compare(step, "forward acceleration", data.qacc(), reference.qacc());
                }
                reference.step();
                exported.step();
                rust.iter_mut().for_each(|data| data.step().unwrap());
                let post = reference.state(State::Plastic);
                if spring == "disable" {
                    assert_eq!(post, pre);
                } else if matches!(step, 0 | 10 | 24) {
                    assert_ne!(post, pre);
                }
                compare(
                    step,
                    "native-from-Rust MJB plastic",
                    &exported.state(State::Plastic),
                    &post,
                );
                for data in &mut rust {
                    compare(step, "plastic", &data.state(State::Plastic), &post);
                    compare(step, "position", data.qpos(), reference.qpos());
                    compare(step, "velocity", data.qvel(), reference.qvel());
                    compare(step, "acceleration", data.qacc(), reference.qacc());
                }
            }
        }
    }
}
