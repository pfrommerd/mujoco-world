//! Double-precision rigid body dynamics for the supported MuJoCo model subset.
//! Constraint regularization follows MuJoCo 4.0.1 engine_core_constraint.c.
use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{DMatrix, Quaternion, Translation3, UnitQuaternion};

use crate::{
    ActuatorStage, ControlContext, ControlOutput, Drag, JointKind, SensorStage, Shape,
    UserActuatorContext,
    collision::{Contact, collide, convex_manifold, legacy_ccd, plane_mesh},
    mjcf::{
        Actuator, ActuatorTransmission, BiasKind, ContactParameters, GainKind, Integrator,
        JacobianMode, Model, Pose, Softness, Solver, Transmission, Vec3, body_signature, dcmotor,
        muscle,
    },
    simulation::EvaluationCallbacks,
    user_actuator::UserActuatorCallback,
};

mod broadphase;
mod cg;
mod constraint_jacobian;
mod constraints;
mod custom_contact;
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
mod inertia_factor;
mod ipc;
mod islands;
mod jacobian;
mod line_search;
mod passive;
mod plasticity;
mod sensors;
mod sheet_metric;
mod sleep;
mod speculative;
mod stats;
mod tendon_wrap;
mod tendons;
mod transmission;
mod warnings;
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
    regularizer: f64,
    reference_scale: f64,
    position_gain: f64,
    velocity_gain: f64,
    surface_velocity: f64,
    spatial_bias: Option<(usize, f64)>,
    approximate_weight: Option<f64>,
    adhesion_reference: f64,
    position: f64,
    velocity: f64,
    reference_velocity: f64,
    impedance: f64,
    #[cfg(test)]
    contact_id: Option<usize>,
    source: crate::ConstraintSource,
    kind: ConstraintKind,
    structural_trees: [usize; 2],
}

#[derive(Clone, Copy, Debug)]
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
            if limit < 0. {
                // Signed joint friction uses the first matching branch of
                // MuJoCo's piecewise constraint, including overlapping bounds.
                let gradient = if residual <= -self.regularizer * limit {
                    -limit
                } else {
                    limit
                };
                return (gradient, 0.);
            }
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
            if limit < 0. {
                let slope = if residual <= -self.regularizer * limit {
                    -limit
                } else {
                    limit
                };
                return -0.5 * self.regularizer * limit * limit + slope * residual;
            }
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
    custom_excluded: Option<bool>,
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

#[derive(Clone)]
struct ContactSnapshot {
    custom_excluded: Option<bool>,
    contact: Contact,
    speculative: bool,
    sides: [crate::ContactSide; 2],
    parameters: ContactParameters,
    tangent_hint: Option<Vec3>,
    surface_velocity: (Vec3, Vec3),
    friction_reference: [f64; 2],
    self_collision: bool,
    passive_flex: bool,
    rods: [Option<(usize, Option<usize>)>; 2],
}

struct ContactGeometry<'a> {
    objects: [sensors::ContactObject<'a>; 2],
    weights: [Vec<(usize, f64)>; 2],
    rods: [Option<RodContact<'a>>; 2],
}

impl ContactSnapshot {
    fn geometry<'a>(&self, data: &Data, model: &'a Model) -> ContactGeometry<'a> {
        use crate::ContactSide::*;
        use flex::contact::flex_body_weights;
        use sensors::ContactObject;
        let objects = self.sides.map(|side| match side {
            Geom(id) => ContactObject::Geom(id),
            FlexVertex { flex, vertex } => ContactObject::FlexVertex(&model.flexes[flex], vertex),
            FlexElement { flex, element } => {
                ContactObject::FlexElement(&model.flexes[flex], element)
            }
        });
        let rods = std::array::from_fn(|side| {
            let (element, vertex) = self.rods[side]?;
            let flex = match objects[side] {
                ContactObject::FlexVertex(flex, _) | ContactObject::FlexElement(flex, _) => flex,
                ContactObject::Geom(_) => unreachable!("rod contact needs a flex side"),
            };
            Some(RodContact {
                flex,
                element,
                vertex,
            })
        });
        let weights = [0, 1].map(|i| match self.sides[i] {
            Geom(id) => vec![(model.geoms[id].body, 1.)],
            FlexVertex { flex, vertex } => flex_body_weights(&model.flexes[flex], &[vertex], &[1.]),
            FlexElement { flex, element } => data.contact_element_weights(
                &model.flexes[flex],
                element,
                self.contact.point,
                self.sides[1 - i].vertex_in_flex(flex),
            ),
        });
        ContactGeometry {
            objects,
            weights,
            rods,
        }
    }

    fn assemble(&self, data: &mut Data, model: &Model) {
        let ContactGeometry {
            objects,
            weights,
            rods,
        } = self.geometry(data, model);
        data.assemble_contact_input::<false>(
            model,
            ContactInput {
                custom_excluded: self.custom_excluded,
                contact: self.contact,
                speculative: self.speculative,
                sides: [&weights[0], &weights[1]],
                objects,
                parameters: self.parameters,
                tangent_hint: self.tangent_hint,
                surface_velocity: self.surface_velocity,
                friction_reference: self.friction_reference,
                self_collision: self.self_collision,
                passive_flex: self.passive_flex,
                rods,
            },
        );
    }
}

#[derive(Clone, Copy)]
struct RodContact<'a> {
    flex: &'a crate::mjb::EdgeFlex,
    element: usize,
    vertex: Option<usize>,
}

#[derive(Clone)]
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

/// Body-relative geom and site poses, as (body, local pose).
struct FrameLocals {
    geoms: Vec<(usize, Pose)>,
    sites: Vec<(usize, Pose)>,
}

impl FrameLocals {
    fn new(model: &Model) -> Self {
        let geoms = model
            .geoms
            .iter()
            .map(|geom| {
                let local = geom
                    .same_frame
                    .local_pose(geom.pose, model.bodies[geom.body].inertial_pose());
                (geom.body, local)
            })
            .collect();
        let sites = model
            .sites
            .iter()
            .enumerate()
            .map(|(id, site)| {
                let same_frame = model.site_frames.get(id).copied().unwrap_or_default();
                let local =
                    same_frame.local_pose(site.pose, model.bodies[site.body].inertial_pose());
                (site.body, local)
            })
            .collect();
        Self { geoms, sites }
    }
}

#[derive(Clone)]
pub struct Data {
    mass_factor_ready: bool,
    discrete_position_metric_ready: bool,
    discrete_backbone_factored: bool,
    discrete_backbone_reserved: bool,
    discrete_velocity_prepared: bool,
    discrete_smooth_shift: Option<Vec<f64>>,
    previous_mass_factor: Option<MassFactor>,
    position_qpos: Vec<f64>,
    position_mocap_pos: Vec<f64>,
    position_mocap_quat: Vec<f64>,
    /// Velocities used by the frame pass at the end of the last step.
    frames_qvel: Vec<f64>,
    /// Whether the frames from the end of the last step are still unused.
    frames_after_step: bool,
    frames_motion: Vec<Motion>,
    frames_tendon_speeds: Vec<f64>,
    pub time: f64,
    pub qpos: Vec<f64>,
    pub qvel: Vec<f64>,
    motion_qvel: Vec<f64>,
    rne_body_velocity: Vec<f64>,
    rne_dof_derivative: Vec<f64>,
    pub qacc: Vec<f64>,
    pub(crate) warmstart: Vec<f64>,
    pub act: Vec<f64>,
    pub(crate) plastic: Vec<f64>,
    pub(crate) equality_active: Vec<bool>,
    pub(crate) act_rate: Vec<f64>,
    actuator_velocity_derivative: Vec<f64>,
    actuator_position_derivative: Vec<f64>,
    implicit_joints: Vec<implicit::JointMotion>,
    fluid_geoms: Vec<Vec<usize>>,
    discrete_metric: Option<DMatrix<f64>>,
    discrete_metric_without_grid: Option<DMatrix<f64>>,
    // Preserve MuJoCo's efm_diag independently of the assembled matrix: the
    // matrix difference M_eff - M can round this contribution by an ULP.
    discrete_efm_diagonal: Vec<f64>,
    discrete_rod_bend_diagonal: Vec<f64>,
    discrete_rod_twist_dofs: Vec<bool>,
    discrete_rod_twist_rank1: Vec<(Vec<(usize, f64)>, f64)>,
    discrete_effective_base_diagonal: Vec<f64>,
    discrete_grid_metric: BTreeMap<(usize, usize), f64>,
    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    discrete_flex_metric: Vec<(usize, usize, f64)>,
    discrete_simple_grid_rows: Option<Vec<usize>>,
    ipc: Option<ipc::IpcState>,
    discrete_diagonal: Vec<f64>,
    discrete_backbone_diagonal: Vec<f64>,
    discrete_flex_diagonal: Vec<f64>,
    discrete_flex_stiffness: DMatrix<f64>,
    // The sorted XYZ vertex triples covered by the simple flex CSR matvec.
    discrete_flex_block_order: Vec<usize>,
    discrete_flex_qh_dof: Vec<bool>,
    discrete_coupled_dofs: Vec<bool>,
    discrete_transmission_dofs: Vec<bool>,
    sheet_metric: Option<sheet_metric::SheetMetricPattern>,
    sheet_metric_checked: bool,
    pub(crate) actuator_velocity: Vec<f64>,
    actuator_kinematics: Vec<ActuatorKinematics>,
    dof_parents: Vec<Option<usize>>,
    dof_roots: Vec<usize>,
    dof_body_roots: Vec<usize>,
    sleep: Option<sleep::Sleep>,
    motor_force: Vec<dcmotor::Force>,
    pub ctrl: Vec<f64>,
    effective_ctrl: Vec<f64>,
    warnings: [crate::WarningStat; 7],
    control_history: Vec<Option<history::History>>,
    pub mocap_pos: Vec<f64>,
    pub mocap_quat: Vec<f64>,
    pub applied_force: Vec<f64>,
    pub applied_body_wrenches: Vec<[f64; 6]>,
    pub actuator_force: Vec<f64>,
    pub sensordata: Vec<f64>,
    pub(crate) energy: [f64; 2],
    solver_stats: Vec<crate::SolverStats>,
    pub(crate) solver_fwdinv: [f64; 2],
    potential_energy_valid: bool,
    kinetic_energy_valid: bool,
    subtree_motion: std::cell::OnceCell<Vec<crate::SubtreeMotion>>,
    post_constraint: std::cell::OnceCell<sensors::wrench::PostConstraint>,
    sensor_history: Vec<Option<sensors::SensorHistory>>,
    pub body_poses: Vec<Pose>,
    body_subtree_centers: Vec<Vec3>,
    body_subtree_masses: Vec<f64>,
    view_masses: Vec<f64>,
    pub(crate) view_centers: Vec<Vec3>,
    pub geom_poses: Vec<Pose>,
    pub site_poses: Vec<Pose>,
    pub(crate) flex_positions: Vec<Vec3>,
    flex_grid_rotation_cache: Vec<Option<Vec<[f64; 4]>>>,
    pub(crate) plugin_state: Vec<Vec<f64>>,
    pub(crate) mass: DMatrix<f64>,
    /// Per row, the ascending columns the composite inertia pass writes.
    mass_pattern: Vec<Vec<usize>>,
    /// Whether every entry of `mass` outside `mass_pattern` is zero.
    mass_pattern_exact: bool,
    // Fixed qpos0 inertia including armature for MuJoCo's simple DOFs.
    simple_m0: Vec<Option<f64>>,
    pub(crate) bias: Vec<f64>,
    pub(crate) passive: Vec<f64>,
    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    rod_chain_spring_trace: Vec<f64>,
    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    rod_chain_damper_trace: Vec<f64>,
    pub(crate) gravity_compensation: Vec<f64>,
    motion: Vec<Motion>,
    anchors: Vec<Vec3>,
    axes: Vec<Vec3>,
    linear_dofs: Vec<bool>,
    smooth_force: Vec<f64>,
    pub(crate) joint_actuator_force: Vec<f64>,
    dof_damping: Vec<[f64; 3]>,
    dof_armature: Vec<f64>,
    joint_limit_rows: Vec<Option<(usize, f64)>>,
    tendons: Vec<TendonState>,
    inverse_weight0: Vec<f64>,
    body_inverse_weight0: Vec<[f64; 2]>,
    acceleration: Vec<f64>,
    pub(crate) smooth_acceleration: Vec<f64>,
    pub(crate) physical_smooth_force: Vec<f64>,
    pub(crate) spring_force: Vec<f64>,
    pub(crate) damper_force: Vec<f64>,
    pub(crate) fluid_force: Vec<f64>,
    pub(crate) adhesion_force: Vec<f64>,
    prepared_adhesion: Vec<f64>,
    collision_contact_demand: usize,
    collision_contact_warning: bool,
    constraint_arena_warning: bool,
    deferred_projection: Option<constraints::DeferredProjection>,
    prepared_flex_contact_spring: Vec<f64>,
    prepared_flex_contact_rows: Vec<(f64, Vec<(usize, f64)>)>,
    passive_contact_arena_entries: usize,
    weighted_contact_rows: [Option<usize>; 2],
    strain_equality_scratch: Vec<(usize, usize, usize)>,
    dense_skipped_rows: usize,
    flex_stiffness_arena: discrete::FlexStiffnessArena,
    pub(crate) inverse_force: Vec<f64>,
    #[cfg(test)]
    generated_contact_geometry_trace: Vec<[f64; 9]>,
    #[cfg(test)]
    generated_contact_names_trace: Vec<[String; 2]>,
    #[cfg(test)]
    constraint_force_trace: Vec<f64>,
    #[cfg(test)]
    generalized_constraint_force_trace: Vec<f64>,
    #[cfg(test)]
    solver_iterations_trace: Vec<u32>,
    #[cfg(test)]
    solver_improvement_trace: Vec<Vec<f64>>,
    #[cfg(test)]
    cg_preconditioner_factor_trace: Vec<f64>,
    #[cfg(test)]
    primal_hessian_trace: Vec<f64>,
    #[cfg(test)]
    newton_gradient_trace: Vec<f64>,
    #[cfg(test)]
    newton_momentum_trace: Vec<f64>,
    #[cfg(test)]
    newton_smooth_force_trace: Vec<f64>,
    #[cfg(test)]
    newton_constraint_gradient_trace: Vec<f64>,
    #[cfg(test)]
    newton_row_gradient_trace: Vec<f64>,
    #[cfg(test)]
    newton_row_indices_trace: Vec<usize>,
    #[cfg(test)]
    newton_row_residual_trace: Vec<(usize, f64)>,
    #[cfg(test)]
    newton_direction_trace: Vec<f64>,
    #[cfg(test)]
    newton_dof_trace: Vec<usize>,
    #[cfg(test)]
    newton_factor_trace: Vec<f64>,
    #[cfg(test)]
    effective_pcg_preconditioner_trace: Vec<f64>,
    #[cfg(test)]
    effective_pcg_preconditioner_inverse_trace: Vec<f64>,
    #[cfg(test)]
    noslip_delassus_trace: Vec<f64>,
    #[cfg(test)]
    noslip_rhs_trace: Vec<f64>,
    #[cfg(test)]
    noslip_whitened_trace: Vec<f64>,
    #[cfg(test)]
    noslip_factor_trace: Vec<f64>,
    candidate: Vec<f64>,
    gradient: Vec<f64>,
    factor: DMatrix<f64>,
    inertia_factor: inertia_factor::InertiaFactor,
    /// Spare Newton factors, reused across islands to avoid reallocating.
    newton_factor_pool: Vec<inertia_factor::InertiaFactor>,
    mass_columns: Vec<Vec<usize>>,
    primal_physical_mass_columns: Vec<Vec<usize>>,
    primal_effective_delta_columns: Vec<Vec<usize>>,
    constraint_columns: Vec<Vec<usize>>,
    /// The current island's Jacobian (sparse Jacobian mode only).
    island_jacobian: IslandJacobian,
    jtj_super_suffix: Vec<usize>,
    jtj_buffer: Vec<[f64; 4]>,
    prepared_cone_updates: Vec<(Vec<usize>, Vec<f64>)>,
    prepared_cone_blocks: Vec<(Vec<usize>, usize, Vec<f64>)>,
    prepared_hessian_diagonal: Vec<f64>,
    island_indices: Vec<usize>,
    custom_contacts: Vec<crate::ContactSpec>,
    contacts: Vec<ContactPair>,
    contact_loads: Vec<sensors::ContactLoad>,
    wrench_rows: sensors::WrenchRows,
    explicit_geoms: BTreeSet<(usize, usize)>,
    collision_cache: Option<std::sync::Arc<broadphase::CollisionCache>>,
    /// Geom and site poses relative to their bodies, which depend only on the model.
    frame_locals: Option<std::sync::Arc<FrameLocals>>,
    /// Constraint Jacobian, dense or sparse as `uses_dense_jacobian` selects.
    jacobian: constraint_jacobian::ConstraintJacobian,
    constraints: Vec<Constraint>,
    constraint_structural_columns: Vec<Vec<usize>>,
    pending_contact_columns: Vec<usize>,
    /// Columns of `joint_row` whose bits are nonzero, for unstructured rows.
    joint_row_support: Vec<usize>,
    /// The contact rows being added are `+0.` outside `pending_contact_columns`.
    contact_rows_structural: bool,
    constraint_trees: Vec<usize>,
    constraint_islands_prepared: bool,
    line_rows: Vec<(Constraint, f64, f64)>,
    primal_momentum: Vec<f64>,
    primal_jaref: Vec<f64>,
    primal_cache_valid: bool,
    /// Per-row constraint slopes for the island in `prepare_primal`. All zero between calls.
    primal_row_gradient: Vec<f64>,
    /// DOFs of simple bodies, refreshed once per constraint solve.
    primal_simple_dofs: Vec<bool>,
    /// J^T times the row slopes, indexed by DOF. All zero between calls.
    primal_constraint_gradient: Vec<f64>,
    pub(crate) dual_force: Vec<f64>,
    pub(crate) generalized_constraint_force: Vec<f64>,
    joint_row: Vec<f64>,
    auxiliary_row: Vec<f64>,
    field: Vec<(Vec3, Vec3)>,
    runge_kutta: Option<RungeKutta>,
    pub drag: Option<Drag>,
}

fn factor_cone_hessian(hessian: &elliptic::ConeMatrix, dimension: usize) -> elliptic::ConeMatrix {
    let mut lower = elliptic::ConeMatrix::zeros();
    for row in 0..dimension {
        let mut value = hessian[(row, row)];
        if row > 0 {
            let mut factors = [0.; 6];
            for column in 0..row {
                factors[column] = lower[(row, column)];
            }
            value -= mujoco_dot(&factors[..row], &factors[..row]);
        }
        let deficient = !(value >= 1e-15);
        lower[(row, row)] = if deficient { 1e-15 } else { value }.sqrt();
        if deficient {
            for trailing in row + 1..dimension {
                lower[(trailing, row)] = 0.;
            }
        } else {
            let inverse = 1. / lower[(row, row)];
            for trailing in row + 1..dimension {
                let mut left = [0.; 6];
                let mut right = [0.; 6];
                for column in 0..row {
                    left[column] = lower[(trailing, column)];
                    right[column] = lower[(row, column)];
                }
                lower[(trailing, row)] =
                    (hessian[(trailing, row)] - mujoco_dot(&left[..row], &right[..row])) * inverse;
            }
        }
    }
    lower
}

/// One island's constraint Jacobian in compressed sparse form, built once per
/// island solve. Columns are local island indices, kept in the ascending
/// global-DOF order of `constraint_columns`; structural zeros are retained.
#[derive(Clone, Default)]
struct IslandJacobian {
    /// Island row `k` has entries `row_start[k]..row_start[k + 1]`.
    row_start: Vec<usize>,
    columns: Vec<usize>,
    values: Vec<f64>,
    /// Local column `c` has entries `column_start[c]..column_start[c + 1]`
    /// as (constraint id, island row, value), in island row order.
    column_start: Vec<usize>,
    transpose: Vec<(usize, usize, f64)>,
    fill: Vec<usize>,
    gathered: Vec<f64>,
}

impl IslandJacobian {
    fn build(
        &mut self,
        rows: &[usize],
        size: usize,
        mut local: impl FnMut(usize) -> Option<usize>,
        row_columns: &[Vec<usize>],
        jacobian: &constraint_jacobian::ConstraintJacobian,
    ) {
        self.row_start.clear();
        self.columns.clear();
        self.values.clear();
        self.column_start.clear();
        self.column_start.resize(size + 1, 0);
        self.row_start.push(0);
        for &row in rows {
            self.gathered.clear();
            jacobian.gather(row, &row_columns[row], &mut self.gathered);
            for (&dof, &value) in row_columns[row].iter().zip(&self.gathered) {
                if let Some(column) = local(dof) {
                    self.columns.push(column);
                    self.values.push(value);
                    self.column_start[column + 1] += 1;
                }
            }
            self.row_start.push(self.columns.len());
        }
        for column in 0..size {
            self.column_start[column + 1] += self.column_start[column];
        }
        self.fill.clear();
        self.fill.extend_from_slice(&self.column_start[..size]);
        self.transpose.clear();
        self.transpose.resize(self.columns.len(), (0, 0, 0.));
        for (k, &row) in rows.iter().enumerate() {
            for entry in self.row_start[k]..self.row_start[k + 1] {
                let column = self.columns[entry];
                self.transpose[self.fill[column]] = (row, k, self.values[entry]);
                self.fill[column] += 1;
            }
        }
    }

    fn row_columns(&self, k: usize) -> &[usize] {
        &self.columns[self.row_start[k]..self.row_start[k + 1]]
    }

    fn row_values(&self, k: usize) -> &[f64] {
        &self.values[self.row_start[k]..self.row_start[k + 1]]
    }

    fn column(&self, column: usize) -> &[(usize, usize, f64)] {
        &self.transpose[self.column_start[column]..self.column_start[column + 1]]
    }

    /// J_k . vector with `vector` indexed by local column, in the
    /// mju_dotSparse reduction order.
    fn row_dot(&self, k: usize, vector: &[f64]) -> f64 {
        let columns = self.row_columns(k);
        mujoco_sparse_dot_pairs(
            self.row_values(k)
                .iter()
                .zip(columns)
                .map(|(&value, &column)| (value, vector[column])),
        )
    }
}

// Port of MuJoCo's mju_sqrMatTDSparseNumeric accumulation order for the
// lower triangle of J' * diag * J. Building each output entry as an ordinary
// dot product changes cancellation in small off-diagonal entries, which feeds
// directly into Newton's sparse Cholesky factorization.
fn add_sparse_jtj_lower(
    output: &mut DMatrix<f64>,
    jacobian: &IslandJacobian,
    diagonal: &[f64],
    size: usize,
    super_suffix: &mut Vec<usize>,
    buffer: &mut Vec<[f64; 4]>,
) {
    const MAX_SUPER: usize = 4;
    // MuJoCo's JT supernodes combine adjacent rows with identical columns.
    super_suffix.clear();
    super_suffix.resize(size, 0);
    if size > 1 {
        for row in (0..size - 1).rev() {
            let left = jacobian.column(row);
            let right = jacobian.column(row + 1);
            if left.len() == right.len() && left.iter().zip(right).all(|(a, b)| a.0 == b.0) {
                super_suffix[row] = super_suffix[row + 1] + 1;
            }
        }
    }

    buffer.clear();
    buffer.resize(size, [0.0; MAX_SUPER]);
    let mut row = 0;
    while row < size {
        let width = (super_suffix[row] + 1).min(MAX_SUPER).min(size - row);
        let transpose = jacobian.column(row);
        let nnz_t = transpose.len();
        if nnz_t == 0 {
            row += width;
            continue;
        }
        let buffer = &mut buffer[..row];
        buffer.fill([0.0; MAX_SUPER]);
        if width == 1 {
            let mut diagonal_value = 0.0;
            for &(constraint, k, value_t) in transpose {
                let scale = diagonal[constraint] * value_t;
                if scale == 0.0 {
                    continue;
                }
                diagonal_value += scale * value_t;
                for (&column, &value) in jacobian.row_columns(k).iter().zip(jacobian.row_values(k))
                {
                    if column >= row {
                        break;
                    }
                    buffer[column][0] += scale * value;
                }
            }
            for column in 0..row {
                output[(row, column)] = buffer[column][0];
            }
            output[(row, row)] = diagonal_value;
        } else {
            let mut block = [[0.0; MAX_SUPER]; MAX_SUPER];
            for entry in 0..nnz_t {
                let (constraint, k, _) = transpose[entry];
                let mut scale = [0.0; MAX_SUPER];
                for offset in 0..width {
                    scale[offset] = diagonal[constraint] * jacobian.column(row + offset)[entry].2;
                }
                for t in 0..width {
                    let value_t = jacobian.column(row + t)[entry].2;
                    for s in 0..MAX_SUPER {
                        block[t][s] += scale[s] * value_t;
                    }
                }
                for (&column, &value) in jacobian.row_columns(k).iter().zip(jacobian.row_values(k))
                {
                    if column >= row {
                        break;
                    }
                    for s in 0..width {
                        buffer[column][s] += scale[s] * value;
                    }
                }
            }
            for s in 0..width {
                for column in 0..row {
                    output[(row + s, column)] = buffer[column][s];
                }
                for t in 0..=s {
                    output[(row + s, row + t)] = block[t][s];
                }
            }
        }
        row += width;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RowStage {
    ForwardPosition,
    InversePosition,
    Velocity,
    MakeConstraint,
}

impl Data {
    #[cfg(test)]
    pub(crate) fn contact_trace(&self) -> Vec<[f64; 7]> {
        self.contacts
            .iter()
            .map(|pair| {
                [
                    pair.contact.distance,
                    pair.contact.point.x,
                    pair.contact.point.y,
                    pair.contact.point.z,
                    pair.contact.normal.x,
                    pair.contact.normal.y,
                    pair.contact.normal.z,
                ]
            })
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn narrowphase_witness_trace(&self, model: &Model, geoms: [usize; 2]) -> Vec<f64> {
        let [first, second] = geoms.map(|id| &model.geoms[id]);
        let margin = model
            .contacts
            .overrides
            .margin(first.softness.margin + second.softness.margin)
            + first.gap
            + second.gap;
        crate::collision::native_ccd::witness_trace(
            model,
            geoms,
            geoms.map(|id| self.geom_poses[id]),
            margin,
        )
    }

    #[cfg(test)]
    pub(crate) fn geom_support_trace(
        &self,
        model: &Model,
        geom: usize,
        directions: &[Vec3],
    ) -> Vec<f64> {
        let cache = std::cell::Cell::new(0);
        directions
            .iter()
            .flat_map(|&direction| {
                let point = crate::collision::legacy_ccd::geom_support(
                    model,
                    &model.geoms[geom],
                    &self.geom_poses[geom],
                    direction,
                    0.,
                    &cache,
                );
                [point.x, point.y, point.z]
            })
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn smooth_acceleration_trace(&self) -> &[f64] {
        &self.smooth_acceleration
    }

    #[cfg(test)]
    pub(crate) fn smooth_force_components_trace(&self) -> Vec<f64> {
        self.bias
            .iter()
            .chain(&self.passive)
            .chain(&self.applied_force)
            .chain(&self.joint_actuator_force)
            .copied()
            .collect()
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn rod_chain_force_components_trace(&self) -> Vec<f64> {
        self.rod_chain_spring_trace
            .iter()
            .chain(&self.rod_chain_damper_trace)
            .copied()
            .collect()
    }

    pub(crate) fn mul_m(&self, input: &[f64]) -> Vec<f64> {
        (&self.mass * nalgebra::DVectorView::from_slice(input, input.len()))
            .as_slice()
            .to_vec()
    }

    pub(crate) fn mul_m2(&self, model: &Model, input: &[f64]) -> Vec<f64> {
        if !self.mass_factor_ready {
            return vec![0.; input.len()];
        }
        let current;
        let (rows, cols, ld, _) = if let Some(factor) = &self.previous_mass_factor {
            factor
        } else {
            current = reference_ldlt(&self.mass, model);
            &current
        };
        (0..model.nv)
            .map(|i| {
                let diag = rows[i + 1] - 1;
                let off = rows[i]..diag;
                let value = input[i] + reference_sparse_dot(&cols[off.clone()], &ld[off], input);
                ld[diag].sqrt() * value
            })
            .collect()
    }

    pub(crate) fn solve_mass(
        &self,
        model: &Model,
        rhs: &[f64],
        half: bool,
        scale: Option<&[f64]>,
    ) -> Vec<f64> {
        if !self.mass_factor_ready {
            return match scale.filter(|_| half) {
                Some(scale) => rhs
                    .iter()
                    .zip(scale.iter().cycle())
                    .map(|(x, s)| x * s)
                    .collect(),
                None => vec![0.; rhs.len()],
            };
        }
        let current;
        let (rows, cols, ld, inv) = if let Some(factor) = &self.previous_mass_factor {
            factor
        } else {
            current = reference_ldlt(&self.mass, model);
            &current
        };
        let mut result = rhs.to_vec();
        for vector in result.chunks_exact_mut(model.nv.max(1)) {
            if half {
                solve_lower_transpose(rows, cols, ld, vector);
                for (i, x) in vector.iter_mut().enumerate() {
                    *x *= scale.map_or_else(|| inv[i].sqrt(), |weights| weights[i]);
                }
            } else {
                reference_solve_ldlt(rows, cols, ld, inv, vector);
            }
        }
        result
    }

    pub(crate) fn mass_matrix_trace(&self) -> Vec<f64> {
        let mut matrix = Vec::with_capacity(self.mass.nrows() * self.mass.ncols());
        for row in 0..self.mass.nrows() {
            for column in 0..self.mass.ncols() {
                matrix.push(self.mass[(row, column)]);
            }
        }
        matrix
    }

    pub(crate) fn composite_mass_matrix(&self, model: &Model) -> DMatrix<f64> {
        let rne_input = self.rne_input_trace(model);
        self.composite_mass_matrix_from_rne_input(model, &rne_input)
    }

    fn composite_mass_matrix_from_rne_input(
        &self,
        model: &Model,
        rne_input: &[f64],
    ) -> DMatrix<f64> {
        let mut matrix = DMatrix::zeros(0, 0);
        self.composite_mass_matrix_into(model, rne_input, &mut matrix, false);
        matrix
    }

    /// Write the composite mass matrix into `matrix`, reusing its storage.
    /// Reallocating nv x nv every step was a large share of the bias stage.
    /// Record the entries `composite_mass_matrix_into` writes, which hold
    /// every nonzero of a freshly built mass matrix.
    fn refresh_mass_pattern(&mut self, model: &Model) {
        let nv = model.nv;
        if self.mass_pattern.len() != nv {
            let mut dof_parent = vec![None; nv];
            for body in model.bodies.iter().skip(1) {
                for pair in body.ancestors.windows(2) {
                    dof_parent[pair[1]] = Some(pair[0]);
                }
            }
            let mut pattern = vec![Vec::new(); nv];
            for dof in 0..nv {
                pattern[dof].push(dof);
                if self.simple_m0[dof].is_some() {
                    continue;
                }
                let mut ancestor = dof_parent[dof];
                while let Some(column) = ancestor {
                    pattern[dof].push(column);
                    pattern[column].push(dof);
                    ancestor = dof_parent[column];
                }
            }
            for columns in &mut pattern {
                columns.sort_unstable();
                columns.dedup();
            }
            self.mass_pattern = pattern;
        }
        self.mass_pattern_exact = true;
    }

    /// With `reuse`, every entry of `matrix` this pass does not write must
    /// already be zero, so only the written entries are reset.
    fn composite_mass_matrix_into(
        &self,
        model: &Model,
        rne_input: &[f64],
        matrix: &mut DMatrix<f64>,
        reuse: bool,
    ) {
        let nbody = model.bodies.len();
        let nv = model.nv;
        let mut centers = vec![Vec3::zeros(); nbody];
        let subtree_masses = model.subtree_masses();
        model.subtree_centers(&self.body_poses, &subtree_masses, &mut centers);
        let mut root = vec![0; nbody];
        for body in 1..nbody {
            root[body] = if model.bodies[body].parent == 0 {
                body
            } else {
                root[model.bodies[body].parent]
            };
        }

        // Use the same world-space spatial inertias as RNE. Recomputing each
        // body's inertia here with a separate point transform changes the
        // final bits of the composite matrix in deep articulated models.
        let cinert_start = nbody * 6;
        let cinert = &rne_input[cinert_start..];
        let mut composite = cinert
            .chunks_exact(10)
            .map(|inertia| inertia.try_into().unwrap())
            .collect::<Vec<[f64; 10]>>();
        for body in (1..nbody).rev() {
            let parent = model.bodies[body].parent;
            if parent > 0 {
                for i in 0..10 {
                    composite[parent][i] += composite[body][i];
                }
            }
        }

        let mut body_for_dof = vec![0; nv];
        let mut dof_parent = vec![None; nv];
        for (body_id, body) in model.bodies.iter().enumerate().skip(1) {
            for joint in &model.joints[body.joints.clone()] {
                for dof in joint.dofs() {
                    body_for_dof[dof] = body_id;
                }
            }
            for pair in body.ancestors.windows(2) {
                dof_parent[pair[1]] = Some(pair[0]);
            }
        }
        let mut cdof = vec![[0.; 6]; nv];
        for dof in 0..nv {
            let body = body_for_dof[dof];
            let offset = centers[root[body]] - self.anchors[dof];
            if !self.linear_dofs[dof] {
                let axis = self.axes[dof];
                cdof[dof] = [
                    axis[0],
                    axis[1],
                    axis[2],
                    axis[1] * offset[2] - axis[2] * offset[1],
                    axis[2] * offset[0] - axis[0] * offset[2],
                    axis[0] * offset[1] - axis[1] * offset[0],
                ];
            } else {
                cdof[dof][3..].copy_from_slice(self.axes[dof].as_slice());
            }
        }

        let reuse = reuse && matrix.shape() == (nv, nv);
        if !reuse {
            if matrix.shape() == (nv, nv) {
                matrix.fill(0.);
            } else {
                *matrix = DMatrix::zeros(nv, nv);
            }
        }
        for dof in 0..nv {
            if let Some(diagonal) = self.simple_m0[dof] {
                matrix[(dof, dof)] = diagonal;
                continue;
            }
            let body = body_for_dof[dof];
            let inertial = composite[body];
            let v = cdof[dof];
            let product = [
                inertial[0] * v[0] + inertial[3] * v[1] + inertial[4] * v[2] - inertial[8] * v[4]
                    + inertial[7] * v[5],
                inertial[3] * v[0] + inertial[1] * v[1] + inertial[5] * v[2] + inertial[8] * v[3]
                    - inertial[6] * v[5],
                inertial[4] * v[0] + inertial[5] * v[1] + inertial[2] * v[2] - inertial[7] * v[3]
                    + inertial[6] * v[4],
                inertial[8] * v[1] - inertial[7] * v[2] + inertial[9] * v[3],
                inertial[6] * v[2] - inertial[8] * v[0] + inertial[9] * v[4],
                inertial[7] * v[0] - inertial[6] * v[1] + inertial[9] * v[5],
            ];
            let mut ancestor = Some(dof);
            matrix[(dof, dof)] = self.dof_armature[dof];
            while let Some(column) = ancestor {
                let value = mujoco_dot6(&cdof[column], &product);
                if reuse && column != dof {
                    matrix[(dof, column)] = 0.;
                }
                matrix[(dof, column)] += value;
                matrix[(column, dof)] = matrix[(dof, column)];
                ancestor = dof_parent[column];
            }
        }
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn effective_metric_product_trace(&self, vector: &[f64]) -> Vec<f64> {
        let metric = self.discrete_metric.as_ref().unwrap_or(&self.mass);
        assert_eq!(metric.ncols(), vector.len());
        metric
            .row_iter()
            .map(|row| row.iter().zip(vector).map(|(a, b)| a * b).sum())
            .collect()
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn effective_pcg_product_trace(&self, vector: &[f64]) -> Vec<f64> {
        let grid_rows = self.discrete_simple_grid_rows.as_deref();
        let metric = if grid_rows.is_some() {
            self.discrete_metric_without_grid.as_ref().unwrap()
        } else {
            self.discrete_metric.as_ref().unwrap_or(&self.mass)
        };
        let physical_mass_columns = (0..self.mass.nrows())
            .map(|row| {
                (0..row)
                    .filter(|&column| self.mass[(row, column)] != 0.)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let effective_delta_columns = (0..metric.nrows())
            .map(|row| {
                (0..metric.ncols())
                    .filter(|&column| metric[(row, column)] != self.mass[(row, column)])
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut product = self.effective_metric_product(
            metric,
            &self.mass,
            &physical_mass_columns,
            &effective_delta_columns,
            vector,
        );
        if let Some(rows) = grid_rows {
            self.add_simple_grid_metric_product(rows, vector, &mut product);
        }
        product
    }

    #[cfg(test)]
    pub(crate) fn effective_pcg_preconditioner_trace(&self) -> &[f64] {
        &self.effective_pcg_preconditioner_trace
    }

    #[cfg(test)]
    pub(crate) fn effective_pcg_preconditioner_inverse_trace(&self) -> &[f64] {
        &self.effective_pcg_preconditioner_inverse_trace
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn effective_metric_rhs_trace(&self) -> Vec<f64> {
        self.smooth_force.clone()
    }

    #[cfg(test)]
    pub(crate) fn primal_hessian_trace(&self) -> &[f64] {
        &self.primal_hessian_trace
    }

    #[cfg(test)]
    pub(crate) fn newton_gradient_trace(&self) -> &[f64] {
        &self.newton_gradient_trace
    }

    #[cfg(test)]
    pub(crate) fn newton_momentum_trace(&self) -> &[f64] {
        &self.newton_momentum_trace
    }

    #[cfg(test)]
    pub(crate) fn newton_smooth_force_trace(&self) -> &[f64] {
        &self.newton_smooth_force_trace
    }

    #[cfg(test)]
    pub(crate) fn newton_constraint_gradient_trace(&self) -> &[f64] {
        &self.newton_constraint_gradient_trace
    }

    #[cfg(test)]
    pub(crate) fn newton_row_gradient_trace(&self) -> &[f64] {
        &self.newton_row_gradient_trace
    }

    #[cfg(test)]
    pub(crate) fn newton_row_indices_trace(&self) -> &[usize] {
        &self.newton_row_indices_trace
    }

    #[cfg(test)]
    pub(crate) fn newton_row_residual_trace(&self) -> &[(usize, f64)] {
        &self.newton_row_residual_trace
    }

    #[cfg(test)]
    pub(crate) fn newton_direction_trace(&self) -> &[f64] {
        &self.newton_direction_trace
    }

    #[cfg(test)]
    pub(crate) fn newton_dof_trace(&self) -> &[usize] {
        &self.newton_dof_trace
    }

    #[cfg(test)]
    pub(crate) fn newton_factor_trace(&self) -> &[f64] {
        &self.newton_factor_trace
    }

    #[cfg(test)]
    pub(crate) fn constraint_force_trace(&self) -> &[f64] {
        &self.constraint_force_trace
    }

    #[cfg(test)]
    pub(crate) fn generalized_constraint_force_trace(&self) -> &[f64] {
        &self.generalized_constraint_force_trace
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn constraint_jacobian_trace(&self) -> Vec<f64> {
        self.jacobian.dense().to_vec()
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn constraint_reference_trace(&self) -> Vec<f64> {
        self.constraints
            .iter()
            .map(|constraint| constraint.acceleration)
            .collect()
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn constraint_residual_trace(&self) -> Vec<f64> {
        let n = self.acceleration.len();
        self.jacobian
            .dense()
            .chunks_exact(n)
            .zip(&self.constraints)
            .enumerate()
            .map(|(index, (row, constraint))| {
                let product = self.constraint_columns.get(index).map_or_else(
                    || mujoco_dot(row, &self.acceleration),
                    |columns| mujoco_sparse_dot(columns.iter().copied(), row, &self.acceleration),
                );
                product - constraint.acceleration
            })
            .collect()
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn constraint_jacobian_columns_trace(&self, row: usize) -> Vec<usize> {
        self.constraint_columns
            .get(row)
            .cloned()
            .unwrap_or_default()
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn subtree_center_trace(&self) -> Vec<f64> {
        self.body_subtree_centers
            .iter()
            .flat_map(|center| center.iter().copied())
            .collect()
    }

    pub(crate) fn spatial_dof_trace(&self) -> Vec<f64> {
        let mut result = Vec::with_capacity(self.axes.len() * 6);
        for dof in 0..self.axes.len() {
            let axis = self.axes[dof];
            if self.linear_dofs[dof] {
                result.extend([0., 0., 0., axis[0], axis[1], axis[2]]);
            } else {
                let offset =
                    self.body_subtree_centers[self.dof_body_roots[dof]] - self.anchors[dof];
                let linear = Vec3::new(
                    axis[1] * offset[2] - axis[2] * offset[1],
                    axis[2] * offset[0] - axis[0] * offset[2],
                    axis[0] * offset[1] - axis[1] * offset[0],
                );
                result.extend([axis[0], axis[1], axis[2], linear[0], linear[1], linear[2]]);
            }
        }
        result
    }

    fn rne_velocity_derivative_trace(&self, model: &Model) -> (Vec<f64>, Vec<f64>) {
        let dof = self.spatial_dof_trace();
        let mut velocity = vec![0.; model.bodies.len() * 6];
        let mut derivative = vec![0.; model.dofs.len() * 6];
        let cross_motion = |v: [f64; 6], axis: [f64; 6]| {
            let mut result = [0.; 6];
            result[0] = -v[2] * axis[1] + v[1] * axis[2];
            result[1] = v[2] * axis[0] - v[0] * axis[2];
            result[2] = -v[1] * axis[0] + v[0] * axis[1];
            result[3] = -v[2] * axis[4] + v[1] * axis[5];
            result[4] = v[2] * axis[3] - v[0] * axis[5];
            result[5] = -v[1] * axis[3] + v[0] * axis[4];
            result[3] += -v[5] * axis[1] + v[4] * axis[2];
            result[4] += v[5] * axis[0] - v[3] * axis[2];
            result[5] += -v[4] * axis[0] + v[3] * axis[1];
            result
        };
        for (body_id, body) in model.bodies.iter().enumerate().skip(1) {
            let parent = body.parent;
            velocity.copy_within(parent * 6..parent * 6 + 6, body_id * 6);
            for joint_id in body.joints.clone() {
                let joint = &model.joints[joint_id];
                let width = match joint.kind {
                    JointKind::Free => 6,
                    JointKind::Ball => 3,
                    _ => 1,
                };
                if matches!(joint.kind, JointKind::Free) {
                    let mut translational = [0.; 6];
                    for j in joint.dof..joint.dof + 3 {
                        for component in 0..6 {
                            translational[component] +=
                                dof[6 * j + component] * self.motion_qvel[j];
                        }
                    }
                    for component in 0..6 {
                        velocity[6 * body_id + component] += translational[component];
                    }
                    for j in joint.dof + 3..joint.dof + 6 {
                        let axis: [f64; 6] = dof[6 * j..6 * j + 6].try_into().unwrap();
                        derivative[6 * j..6 * j + 6].copy_from_slice(&cross_motion(
                            velocity[6 * body_id..6 * body_id + 6].try_into().unwrap(),
                            axis,
                        ));
                    }
                } else {
                    for j in joint.dof..joint.dof + width {
                        let axis: [f64; 6] = dof[6 * j..6 * j + 6].try_into().unwrap();
                        derivative[6 * j..6 * j + 6].copy_from_slice(&cross_motion(
                            velocity[6 * body_id..6 * body_id + 6].try_into().unwrap(),
                            axis,
                        ));
                    }
                }
                let start = if matches!(joint.kind, JointKind::Free) {
                    joint.dof + 3
                } else {
                    joint.dof
                };
                if matches!(joint.kind, JointKind::Free | JointKind::Ball) {
                    // mj_comVel groups each multi-DOF joint's mju_mulDofVec
                    // result before adding it to the parent velocity. Adding
                    // each axis directly changes the last bits for ball and
                    // free-joint angular velocities.
                    let mut local = [0.; 6];
                    for j in start..joint.dof + width {
                        let speed = self.motion_qvel[j];
                        for component in 0..6 {
                            local[component] += dof[6 * j + component] * speed;
                        }
                    }
                    for component in 0..6 {
                        velocity[6 * body_id + component] += local[component];
                    }
                } else {
                    for j in start..joint.dof + width {
                        let speed = self.motion_qvel[j];
                        for component in 0..6 {
                            velocity[6 * body_id + component] += dof[6 * j + component] * speed;
                        }
                    }
                }
            }
        }
        (velocity, derivative)
    }

    pub(crate) fn rne_input_trace(&self, model: &Model) -> Vec<f64> {
        let mut cvel = self.rne_body_velocity.clone();
        let mut roots = vec![0; model.bodies.len()];
        for (body_id, body) in model.bodies.iter().enumerate().skip(1) {
            roots[body_id] = if body.parent == 0 {
                body_id
            } else {
                roots[body.parent]
            };
        }
        let mut cinert = Vec::with_capacity(model.bodies.len() * 10);
        for (body_id, body) in model.bodies.iter().enumerate() {
            if body_id == 0 {
                cinert.extend([0.; 10]);
                continue;
            }
            let pose = self.body_poses[body_id];
            let center = self.body_subtree_centers[roots[body_id]];

            let body_rotation = crate::collision::geometry_query::rotation_matrix(&pose);
            let (principal_rotation, moment) = body.inertia.principal_axes();
            let inertial_pose = Pose::from_parts(
                pose.translation,
                mujoco_quaternion_product(pose.rotation, principal_rotation),
            );
            let rotation = crate::collision::geometry_query::rotation_matrix(&inertial_pose);
            let body_center = pose.translation.vector
                + Vec3::new(
                    body_rotation[(0, 0)] * body.inertia.center[0]
                        + body_rotation[(0, 1)] * body.inertia.center[1]
                        + body_rotation[(0, 2)] * body.inertia.center[2],
                    body_rotation[(1, 0)] * body.inertia.center[0]
                        + body_rotation[(1, 1)] * body.inertia.center[1]
                        + body_rotation[(1, 2)] * body.inertia.center[2],
                    body_rotation[(2, 0)] * body.inertia.center[0]
                        + body_rotation[(2, 1)] * body.inertia.center[1]
                        + body_rotation[(2, 2)] * body.inertia.center[2],
                );
            let offset = body_center - center;
            let mat = &rotation;
            let tmp = [
                mat[(0, 0)] * moment[0],
                mat[(1, 0)] * moment[0],
                mat[(2, 0)] * moment[0],
                mat[(0, 1)] * moment[1],
                mat[(1, 1)] * moment[1],
                mat[(2, 1)] * moment[1],
                mat[(0, 2)] * moment[2],
                mat[(1, 2)] * moment[2],
                mat[(2, 2)] * moment[2],
            ];
            let mass = body.inertia.mass;
            let mut inertia = [0.; 10];
            inertia[0] = mat[(0, 0)] * tmp[0] + mat[(0, 1)] * tmp[3] + mat[(0, 2)] * tmp[6];
            inertia[1] = mat[(1, 0)] * tmp[1] + mat[(1, 1)] * tmp[4] + mat[(1, 2)] * tmp[7];
            inertia[2] = mat[(2, 0)] * tmp[2] + mat[(2, 1)] * tmp[5] + mat[(2, 2)] * tmp[8];
            inertia[3] = mat[(0, 0)] * tmp[1] + mat[(0, 1)] * tmp[4] + mat[(0, 2)] * tmp[7];
            inertia[4] = mat[(0, 0)] * tmp[2] + mat[(0, 1)] * tmp[5] + mat[(0, 2)] * tmp[8];
            inertia[5] = mat[(1, 0)] * tmp[2] + mat[(1, 1)] * tmp[5] + mat[(1, 2)] * tmp[8];
            inertia[0] += mass * (offset[1] * offset[1] + offset[2] * offset[2]);
            inertia[1] += mass * (offset[0] * offset[0] + offset[2] * offset[2]);
            inertia[2] += mass * (offset[0] * offset[0] + offset[1] * offset[1]);
            inertia[3] -= mass * offset[0] * offset[1];
            inertia[4] -= mass * offset[0] * offset[2];
            inertia[5] -= mass * offset[1] * offset[2];
            inertia[6] = mass * offset[0];
            inertia[7] = mass * offset[1];
            inertia[8] = mass * offset[2];
            inertia[9] = mass;
            cinert.extend(inertia);
        }
        cvel.extend(cinert);
        cvel
    }

    pub(crate) fn rne_acceleration_trace(&self, model: &Model) -> Vec<f64> {
        self.spatial_accelerations(model, false)
    }

    fn spatial_accelerations(&self, model: &Model, include_acceleration: bool) -> Vec<f64> {
        let cdof = include_acceleration.then(|| self.spatial_dof_trace());
        let cdof_dot = &self.rne_dof_derivative;
        let gravity = model.effective_gravity();
        let mut result = Vec::with_capacity(model.bodies.len() * 6);
        result.extend([0.; 3]);
        result.extend(gravity.iter().map(|value| -*value));
        for body in model.bodies.iter().skip(1) {
            let mut local = [0.; 6];
            for joint_id in body.joints.clone() {
                for dof in model.joints[joint_id].dofs() {
                    let speed = self.qvel[dof];
                    for component in 0..6 {
                        local[component] += cdof_dot[6 * dof + component] * speed;
                        if let Some(axes) = &cdof {
                            local[component] += axes[6 * dof + component] * self.qacc[dof];
                        }
                    }
                }
            }
            let parent = body.parent * 6;
            for component in 0..6 {
                result.push(result[parent + component] + local[component]);
            }
        }
        result
    }

    pub(crate) fn rne_bias_trace(&self, model: &Model) -> Vec<f64> {
        self.rne(model, false)
    }

    pub(crate) fn rne(&self, model: &Model, include_acceleration: bool) -> Vec<f64> {
        let inputs = self.rne_input_trace(model);
        self.rne_from_inputs(model, &inputs, include_acceleration)
    }

    fn rne_from_inputs(
        &self,
        model: &Model,
        inputs: &[f64],
        include_acceleration: bool,
    ) -> Vec<f64> {
        let bodies = model.bodies.len();
        let nv = model.dofs.len();
        let cvel = &inputs[..6 * bodies];
        let cinert = &inputs[6 * bodies..];
        let cacc = self.spatial_accelerations(model, include_acceleration);
        let mut wrench = vec![[0.; 6]; bodies];
        for body in 1..bodies {
            let inertia = &cinert[body * 10..body * 10 + 10];
            let velocity: [f64; 6] = cvel[body * 6..body * 6 + 6].try_into().unwrap();
            let acceleration: [f64; 6] = cacc[body * 6..body * 6 + 6].try_into().unwrap();
            let mul = |v: &[f64; 6]| {
                [
                    inertia[0] * v[0] + inertia[3] * v[1] + inertia[4] * v[2] - inertia[8] * v[4]
                        + inertia[7] * v[5],
                    inertia[3] * v[0] + inertia[1] * v[1] + inertia[5] * v[2] + inertia[8] * v[3]
                        - inertia[6] * v[5],
                    inertia[4] * v[0] + inertia[5] * v[1] + inertia[2] * v[2] - inertia[7] * v[3]
                        + inertia[6] * v[4],
                    inertia[8] * v[1] - inertia[7] * v[2] + inertia[9] * v[3],
                    inertia[6] * v[2] - inertia[8] * v[0] + inertia[9] * v[4],
                    inertia[7] * v[0] - inertia[6] * v[1] + inertia[9] * v[5],
                ]
            };
            let inertial_acceleration = mul(&acceleration);
            let momentum = mul(&velocity);
            let mut cross = [0.; 6];
            cross[0] = -velocity[2] * momentum[1] + velocity[1] * momentum[2];
            cross[1] = velocity[2] * momentum[0] - velocity[0] * momentum[2];
            cross[2] = -velocity[1] * momentum[0] + velocity[0] * momentum[1];
            cross[3] = -velocity[2] * momentum[4] + velocity[1] * momentum[5];
            cross[4] = velocity[2] * momentum[3] - velocity[0] * momentum[5];
            cross[5] = -velocity[1] * momentum[3] + velocity[0] * momentum[4];
            cross[0] += -velocity[5] * momentum[4] + velocity[4] * momentum[5];
            cross[1] += velocity[5] * momentum[3] - velocity[3] * momentum[5];
            cross[2] += -velocity[4] * momentum[3] + velocity[3] * momentum[4];
            for component in 0..6 {
                wrench[body][component] = inertial_acceleration[component] + cross[component];
            }
        }
        for body in (1..bodies).rev() {
            let parent = model.bodies[body].parent;
            if parent > 0 {
                for component in 0..6 {
                    wrench[parent][component] += wrench[body][component];
                }
            }
        }
        let mut dof_body = vec![0; nv];
        for (body, item) in model.bodies.iter().enumerate().skip(1) {
            for joint in item.joints.clone() {
                for dof in model.joints[joint].dofs() {
                    dof_body[dof] = body;
                }
            }
        }
        let dof = self.spatial_dof_trace();
        let mut bias = vec![0.; nv];
        for index in 0..nv {
            let axis = &dof[6 * index..6 * index + 6];
            let force = &wrench[dof_body[index]];
            bias[index] = ((axis[0] * force[0] + axis[2] * force[2])
                + (axis[1] * force[1] + axis[3] * force[3]))
                + (axis[4] * force[4] + axis[5] * force[5]);
        }
        bias
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn constraint_position_velocity_trace(&self) -> (Vec<f64>, Vec<f64>) {
        (
            self.constraints
                .iter()
                .map(|constraint| constraint.position)
                .collect(),
            self.constraints
                .iter()
                .map(|constraint| constraint.velocity)
                .collect(),
        )
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn constraint_impedance_trace(&self) -> Vec<f64> {
        self.constraints
            .iter()
            .map(|constraint| constraint.impedance)
            .collect()
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn constraint_metric_diagonal_trace(&self) -> Vec<f64> {
        self.constraints
            .iter()
            .map(|constraint| {
                constraint.regularizer * constraint.impedance / (1. - constraint.impedance)
            })
            .collect()
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn discrete_metric_diagonal_trace(&self) -> Vec<f64> {
        self.discrete_diagonal
            .iter()
            .enumerate()
            .map(|(dof, &diagonal)| diagonal - self.mass[(dof, dof)])
            .collect()
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn effective_metric_diagonal_trace(&self) -> Vec<f64> {
        self.discrete_efm_diagonal
            .iter()
            .zip(&self.discrete_rod_bend_diagonal)
            .map(|(base, bend)| base + bend)
            .collect()
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn discrete_metric_base_trace(&self) -> &[f64] {
        &self.discrete_diagonal
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn discrete_flex_diagonal_trace(&self) -> &[f64] {
        &self.discrete_flex_diagonal
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn discrete_qh_diagonal_trace(&self) -> Vec<f64> {
        (0..self.discrete_diagonal.len())
            .map(|dof| self.discrete_qh_diagonal(dof))
            .collect()
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn plastic_trace(&self) -> &[f64] {
        &self.plastic
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn dof_axis_trace(&self) -> Vec<f64> {
        self.axes
            .iter()
            .flat_map(|axis| axis.iter().copied())
            .collect()
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn discrete_flex_metric_trace(&self) -> Vec<(usize, usize, f64)> {
        self.discrete_flex_metric.clone()
    }

    #[cfg(all(test, feature = "native-bindings"))]
    pub(crate) fn body_inverse_weight_trace(&self) -> Vec<f64> {
        self.body_inverse_weight0
            .iter()
            .flat_map(|weight| weight.iter().copied())
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn reference_factor_trace(&self, model: &Model) -> Vec<f64> {
        let (_, _, factor, inverse_diagonal) = reference_ldlt(&self.mass, model);
        factor.into_iter().chain(inverse_diagonal).collect()
    }

    #[cfg(test)]
    pub(crate) fn reference_factor_input_trace(&self, model: &Model) -> Vec<f64> {
        let (row_adr, columns, _, _) = reference_ldlt(&self.mass, model);
        (0..self.mass.nrows())
            .flat_map(|row| {
                columns[row_adr[row]..row_adr[row + 1]]
                    .iter()
                    .map(move |&column| self.mass[(row, column)])
            })
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn reference_factor_input_layout_trace(&self, model: &Model) -> Vec<usize> {
        let (row_adr, columns, _, _) = reference_ldlt(&self.mass, model);
        (0..self.mass.nrows())
            .flat_map(|row| {
                columns[row_adr[row]..row_adr[row + 1]]
                    .iter()
                    .flat_map(move |&column| [row, column])
            })
            .collect()
    }

    #[cfg(all(test, feature = "native-bindings"))]
    pub(crate) fn reference_weights_trace(&self) -> (Vec<f64>, Vec<f64>) {
        (
            self.inverse_weight0.clone(),
            self.body_inverse_weight_trace(),
        )
    }

    #[cfg(test)]
    pub(crate) fn body_transform_trace(&self, model: &Model, body: usize) -> Vec<f64> {
        let pose = self.body_poses[body];
        let rotation = crate::collision::geometry_query::rotation_matrix(&pose);
        let inertial = local_to_global_pose(pose, model.bodies[body].inertial_pose());
        let inertial_rotation = crate::collision::geometry_query::rotation_matrix(&inertial);
        let row_major = |matrix: &nalgebra::Matrix3<f64>| {
            [
                matrix[(0, 0)],
                matrix[(0, 1)],
                matrix[(0, 2)],
                matrix[(1, 0)],
                matrix[(1, 1)],
                matrix[(1, 2)],
                matrix[(2, 0)],
                matrix[(2, 1)],
                matrix[(2, 2)],
            ]
        };
        std::iter::once(body as f64)
            .chain(pose.translation.vector.iter().copied())
            .chain(row_major(&rotation))
            .chain(inertial.translation.vector.iter().copied())
            .chain(row_major(&inertial_rotation))
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn geom_local_pose_trace(&self, model: &Model, geom: usize) -> Vec<f64> {
        let geom = &model.geoms[geom];
        let quaternion = geom.pose.rotation.quaternion();
        std::iter::once(geom.same_frame as u8 as f64)
            .chain(geom.pose.translation.vector.iter().copied())
            .chain([quaternion.w, quaternion.i, quaternion.j, quaternion.k])
            .collect()
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn geom_world_position_trace(&self, geom: usize) -> [f64; 3] {
        self.geom_poses[geom].translation.vector.into()
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn geom_world_rotation_trace(&self, geom: usize) -> [f64; 9] {
        let matrix = crate::collision::geometry_query::rotation_matrix(&self.geom_poses[geom]);
        std::array::from_fn(|index| matrix[(index / 3, index % 3)])
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn constraint_diagonal_trace(&self) -> Vec<f64> {
        self.constraints
            .iter()
            .map(|constraint| constraint.inverse_regularizer)
            .collect()
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn constraint_regularizer_trace(&self) -> Vec<f64> {
        self.constraints
            .iter()
            .map(|constraint| constraint.regularizer)
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn constraint_metadata_trace(&self) -> Vec<String> {
        self.constraints
            .iter()
            .map(|constraint| {
                format!(
                    "contact {:?} {:?} aref {:.17e} D {:.17e}",
                    constraint.contact_id,
                    constraint.kind,
                    constraint.acceleration,
                    constraint.inverse_regularizer
                )
            })
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn contact_geom_transform_trace(&self) -> Vec<f64> {
        self.generated_contact_geometry_trace
            .iter()
            .flat_map(|contact| contact[..2].iter().copied())
            .filter_map(|id| (id >= 0.).then_some(id as usize))
            .flat_map(|id| {
                let pose = &self.geom_poses[id];
                let rotation = crate::collision::geometry_query::rotation_matrix(pose);
                std::iter::once(id as f64)
                    .chain(pose.translation.vector.iter().copied())
                    .chain((0..3).flat_map(move |row| (0..3).map(move |col| rotation[(row, col)])))
            })
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn contact_geom_quaternion_trace(&self) -> Vec<f64> {
        self.generated_contact_geometry_trace
            .iter()
            .flat_map(|contact| contact[..2].iter().copied())
            .filter_map(|id| (id >= 0.).then_some(id as usize))
            .flat_map(|id| {
                let quaternion = self.geom_poses[id].rotation.quaternion();
                [
                    id as f64,
                    quaternion.w,
                    quaternion.i,
                    quaternion.j,
                    quaternion.k,
                ]
            })
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn contact_geometry_trace(&self) -> Vec<f64> {
        self.generated_contact_geometry_trace
            .iter()
            .flat_map(|contact| contact.iter().copied())
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn flex_position_trace(&self) -> Vec<f64> {
        self.flex_positions
            .iter()
            .flat_map(|position| position.iter().copied())
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn contact_geom_names_trace(&self) -> Vec<String> {
        self.generated_contact_names_trace
            .iter()
            .flat_map(|names| names.iter().cloned())
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn solver_iterations_trace(&self) -> &[u32] {
        &self.solver_iterations_trace
    }

    #[cfg(test)]
    pub(crate) fn solver_improvement_trace(&self) -> &[Vec<f64>] {
        &self.solver_improvement_trace
    }

    #[cfg(test)]
    pub(crate) fn cg_preconditioner_factor_trace(&self) -> &[f64] {
        &self.cg_preconditioner_factor_trace
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn noslip_delassus_trace(&self) -> &[f64] {
        &self.noslip_delassus_trace
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn noslip_rhs_trace(&self) -> &[f64] {
        &self.noslip_rhs_trace
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn noslip_whitened_trace(&self) -> &[f64] {
        &self.noslip_whitened_trace
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn noslip_factor_trace(&self) -> &[f64] {
        &self.noslip_factor_trace
    }

    /// Geom contacts from the last collision pass, in detection order.
    pub(crate) fn reset_ctrl(model: &Model, ctrl: &mut [f64]) {
        ctrl.fill(0.);
        for actuator in &model.actuators {
            if actuator.quaternion_input() {
                ctrl[actuator.control_start] = 1.;
            }
        }
    }

    pub fn new(model: &Model) -> Self {
        Self::new_with_sleep(model, true)
    }

    fn new_with_sleep(model: &Model, enable_sleep: bool) -> Self {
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
        let mut dof_body_roots = vec![0; n];
        for (body_id, body) in model.bodies.iter().enumerate().skip(1) {
            let mut root = body_id;
            while model.bodies[root].parent != 0 {
                root = model.bodies[root].parent;
            }
            for joint in &model.joints[body.joints.clone()] {
                for dof in joint.dofs() {
                    dof_body_roots[dof] = root;
                }
            }
        }
        let (mocap_pos, mocap_quat) = model.initial_mocap_state();
        let mut dof_damping: Vec<_> = model
            .dofs
            .iter()
            .map(|dof| [0., dof.damping[1], dof.damping[2]])
            .collect();
        let mut dof_armature = vec![0.; n];
        let mut tendons = TendonState::new(model);
        for actuator in &model.actuators {
            let gear_squared = actuator.gear[0].powi(2);
            let damping = match actuator.transmission.target() {
                Some(Transmission::Joint(id)) => {
                    let dofs = model.joints[id].dofs();
                    for armature in &mut dof_armature[dofs.clone()] {
                        *armature += actuator.armature * gear_squared;
                    }
                    &mut dof_damping[dofs]
                }
                Some(Transmission::Tendon(id)) => std::slice::from_mut(&mut tendons[id].damping),
                None => continue,
            };
            for damping in damping {
                for (coefficient, reflected) in damping.iter_mut().zip(actuator.damping) {
                    *coefficient += reflected * gear_squared;
                }
            }
        }
        // MuJoCo sums the reflected linear terms before adding the intrinsic
        // values. Its polynomial terms start from the intrinsic coefficients.
        for ((armature, damping), dof) in dof_armature
            .iter_mut()
            .zip(&mut dof_damping)
            .zip(&model.dofs)
        {
            *armature += dof.armature;
            damping[0] += dof.damping[0];
        }
        for (state, tendon) in tendons.iter_mut().zip(&model.tendons) {
            state.damping[0] += tendon.damping[0];
        }
        let mut ctrl = vec![0.; model.nu];
        Self::reset_ctrl(model, &mut ctrl);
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
        let needs_site_centers = model.sensors.iter().any(|sensor| {
            sensor.kind == crate::sensor::SensorKind::InsideSite
                && sensor.object.kind == crate::sensor::ObjectType::Body
                && sensor.int_parameters[0] == 0
        });
        let view_masses = if model.needs_view_centers() || needs_site_centers {
            model.subtree_masses()
        } else {
            vec![]
        };
        let mut data = Self {
            mass_factor_ready: false,
            discrete_position_metric_ready: false,
            discrete_backbone_factored: false,
            discrete_backbone_reserved: false,
            discrete_velocity_prepared: false,
            discrete_smooth_shift: None,
            previous_mass_factor: None,
            view_centers: vec![Vec3::zeros(); view_masses.len()],
            view_masses,
            time: 0.,
            position_qpos: qpos.clone(),
            position_mocap_pos: mocap_pos.clone(),
            position_mocap_quat: mocap_quat.clone(),
            frames_qvel: vec![0.; n],
            frames_after_step: false,
            frames_motion: Vec::new(),
            frames_tendon_speeds: Vec::new(),
            mocap_pos,
            mocap_quat,
            qvel: vec![0.; n],
            motion_qvel: vec![0.; n],
            rne_body_velocity: vec![0.; 6 * model.bodies.len()],
            rne_dof_derivative: vec![0.; 6 * n],
            qacc: vec![0.; n],
            warmstart: vec![0.; n],
            effective_ctrl: vec![0.; ctrl.len()],
            warnings: Default::default(),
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
            plugin_state: {
                let mut state = vec![Vec::new(); model.plugins.len()];
                for controller in &model.controllers {
                    state[controller.plugin_id] = controller.reference(model, &qpos);
                }
                state
            },
            qpos,
            act: vec![0.; model.na],
            plastic: vec![0.; model.nplastic],
            energy: [0.; 2],
            solver_stats: Vec::new(),
            solver_fwdinv: [0.; 2],
            potential_energy_valid: false,
            kinetic_energy_valid: false,
            subtree_motion: std::cell::OnceCell::new(),
            post_constraint: std::cell::OnceCell::new(),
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
            discrete_metric_without_grid: None,
            discrete_efm_diagonal: if model.integrator == Integrator::Discrete {
                vec![0.; n]
            } else {
                Vec::new()
            },
            discrete_rod_bend_diagonal: if model.integrator == Integrator::Discrete {
                vec![0.; n]
            } else {
                Vec::new()
            },
            discrete_rod_twist_dofs: if model.integrator == Integrator::Discrete {
                vec![false; n]
            } else {
                Vec::new()
            },
            discrete_rod_twist_rank1: Vec::new(),
            discrete_effective_base_diagonal: if model.integrator == Integrator::Discrete {
                vec![0.; n]
            } else {
                Vec::new()
            },
            discrete_grid_metric: BTreeMap::new(),
            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            discrete_flex_metric: Vec::new(),
            discrete_simple_grid_rows: None,
            sheet_metric: None,
            sheet_metric_checked: false,
            ipc: model.ipc.then(|| ipc::IpcState::new(model)),
            actuator_velocity: vec![0.; model.output_count()],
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
            discrete_flex_diagonal: if model.integrator == Integrator::Discrete {
                vec![0.; n]
            } else {
                Vec::new()
            },
            discrete_flex_stiffness: if model.integrator == Integrator::Discrete {
                DMatrix::zeros(n, n)
            } else {
                DMatrix::zeros(0, 0)
            },
            discrete_flex_block_order: {
                if model.integrator == Integrator::Discrete {
                    let mut order = crate::mjb::flex_order::vertices(model)
                        .into_iter()
                        .filter_map(|dof| usize::try_from(dof).ok())
                        .collect::<Vec<_>>();
                    order.sort_unstable();
                    order.dedup();
                    order
                } else {
                    Vec::new()
                }
            },
            discrete_flex_qh_dof: if model.integrator == Integrator::Discrete {
                vec![false; n]
            } else {
                Vec::new()
            },
            discrete_coupled_dofs: if model.integrator == Integrator::Discrete {
                vec![false; n]
            } else {
                Vec::new()
            },
            discrete_transmission_dofs: if model.integrator == Integrator::Discrete {
                vec![false; n]
            } else {
                Vec::new()
            },
            dof_parents,
            sleep: enable_sleep
                .then(|| sleep::Sleep::new(model, &dof_roots))
                .flatten(),
            dof_roots,
            dof_body_roots,
            motor_force: vec![dcmotor::Force::default(); model.actuators.len()],
            body_poses: vec![Pose::identity(); model.bodies.len()],
            body_subtree_centers: vec![Vec3::zeros(); model.bodies.len()],
            body_subtree_masses: model.subtree_masses(),
            geom_poses: vec![Pose::identity(); model.geoms.len()],
            site_poses: vec![Pose::identity(); model.sites.len()],
            flex_positions: Vec::new(),
            flex_grid_rotation_cache: vec![None; model.flexes.len()],
            mass: DMatrix::zeros(n, n),
            mass_pattern: Vec::new(),
            mass_pattern_exact: false,
            simple_m0: vec![None; n],
            bias: vec![0.; n],
            passive: vec![0.; n],
            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            rod_chain_spring_trace: vec![0.; n],
            #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
            rod_chain_damper_trace: vec![0.; n],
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
            dof_armature,
            inverse_weight0: vec![0.; n],
            body_inverse_weight0: vec![[0.; 2]; model.bodies.len()],
            acceleration: vec![0.; n],
            smooth_acceleration: vec![0.; n],
            physical_smooth_force: vec![0.; n],
            spring_force: vec![0.; n],
            damper_force: vec![0.; n],
            fluid_force: vec![0.; n],
            adhesion_force: vec![0.; n],
            prepared_adhesion: vec![0.; n],
            collision_contact_demand: 0,
            collision_contact_warning: false,
            constraint_arena_warning: false,
            deferred_projection: None,
            prepared_flex_contact_rows: Vec::new(),
            passive_contact_arena_entries: 0,
            weighted_contact_rows: [None; 2],
            strain_equality_scratch: Vec::new(),
            dense_skipped_rows: 0,
            flex_stiffness_arena: model.flex_stiffness_arena(),
            prepared_flex_contact_spring: if model.integrator == Integrator::Discrete
                && !model.flexes.is_empty()
            {
                vec![0.; n]
            } else {
                Vec::new()
            },
            inverse_force: vec![0.; n],
            #[cfg(test)]
            generated_contact_geometry_trace: Vec::new(),
            #[cfg(test)]
            generated_contact_names_trace: Vec::new(),
            #[cfg(test)]
            constraint_force_trace: Vec::new(),
            #[cfg(test)]
            generalized_constraint_force_trace: vec![0.; n],
            #[cfg(test)]
            solver_iterations_trace: Vec::new(),
            #[cfg(test)]
            solver_improvement_trace: Vec::new(),
            #[cfg(test)]
            cg_preconditioner_factor_trace: Vec::new(),
            #[cfg(test)]
            primal_hessian_trace: Vec::new(),
            #[cfg(test)]
            newton_gradient_trace: Vec::new(),
            #[cfg(test)]
            newton_momentum_trace: Vec::new(),
            #[cfg(test)]
            newton_smooth_force_trace: Vec::new(),
            #[cfg(test)]
            newton_constraint_gradient_trace: Vec::new(),
            #[cfg(test)]
            newton_row_gradient_trace: Vec::new(),
            #[cfg(test)]
            newton_row_indices_trace: Vec::new(),
            #[cfg(test)]
            newton_row_residual_trace: Vec::new(),
            #[cfg(test)]
            newton_direction_trace: Vec::new(),
            #[cfg(test)]
            newton_dof_trace: Vec::new(),
            #[cfg(test)]
            newton_factor_trace: Vec::new(),
            #[cfg(test)]
            effective_pcg_preconditioner_trace: Vec::new(),
            #[cfg(test)]
            effective_pcg_preconditioner_inverse_trace: Vec::new(),
            #[cfg(test)]
            noslip_delassus_trace: Vec::new(),
            #[cfg(test)]
            noslip_rhs_trace: Vec::new(),
            #[cfg(test)]
            noslip_whitened_trace: Vec::new(),
            #[cfg(test)]
            noslip_factor_trace: Vec::new(),
            candidate: vec![0.; n],
            gradient: vec![0.; n],
            factor: DMatrix::zeros(n, n),
            inertia_factor: inertia_factor::InertiaFactor::default(),
            newton_factor_pool: Vec::new(),
            collision_cache: None,
            frame_locals: None,
            mass_columns: Vec::new(),
            primal_physical_mass_columns: Vec::new(),
            primal_effective_delta_columns: Vec::new(),
            constraint_columns: Vec::new(),
            island_jacobian: IslandJacobian::default(),
            jtj_super_suffix: Vec::new(),
            jtj_buffer: Vec::new(),
            prepared_cone_updates: Vec::new(),
            prepared_cone_blocks: Vec::new(),
            prepared_hessian_diagonal: Vec::new(),
            island_indices: vec![0; n],
            custom_contacts: Vec::new(),
            contacts: Vec::with_capacity(32),
            contact_loads: Vec::new(),
            wrench_rows: sensors::WrenchRows::new(model),
            explicit_geoms: model
                .contacts
                .explicit
                .iter()
                .map(|pair| {
                    let [first, second] = pair.geoms;
                    (first.min(second), first.max(second))
                })
                .collect(),
            jacobian: {
                let mut jacobian = constraint_jacobian::ConstraintJacobian::default();
                jacobian.reset(n, !uses_dense_jacobian(model));
                jacobian
            },
            constraints: Vec::with_capacity(64),
            constraint_structural_columns: Vec::with_capacity(64),
            pending_contact_columns: Vec::new(),
            joint_row_support: Vec::new(),
            contact_rows_structural: false,
            constraint_trees: Vec::new(),
            constraint_islands_prepared: false,
            line_rows: Vec::with_capacity(64),
            primal_momentum: vec![0.; n],
            primal_jaref: Vec::new(),
            primal_cache_valid: false,
            primal_row_gradient: Vec::new(),
            primal_simple_dofs: Vec::new(),
            primal_constraint_gradient: Vec::new(),
            dual_force: Vec::new(),
            generalized_constraint_force: vec![0.; n],
            joint_row: vec![0.; n],
            auxiliary_row: vec![0.; n],
            field: vec![(Vec3::zeros(), Vec3::zeros()); n],
            runge_kutta: (model.integrator == Integrator::RungeKutta)
                .then(|| Self::rk_scratch(model)),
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
            && model.dofs.iter().any(|dof| dof.friction_loss != 0.);
        let has_joint_limits = model.constraints_enabled
            && model.limits_enabled
            && model.joints.iter().any(|joint| joint.range.is_some());
        let needs_dof_weights = has_equalities || has_joint_friction || has_joint_limits;
        let needs_weights = needs_dof_weights || has_contacts || !model.tendons.is_empty();
        let simple_bodies = model
            .bodies
            .iter()
            .filter(|body| body.simple != 0 && !body.joints.is_empty());
        if needs_weights
            || (model.compiled_dof_m0.is_none() && simple_bodies.clone().next().is_some())
        {
            data.inertia_and_bias(model);
            data.tendon_passive(model);
        }
        // mj_crb uses the compiled diagonal directly. Rotating the inertia
        // back into the current frame introduces drift even for a pure hinge.
        for body in simple_bodies {
            for dof in model.joints[body.joints.clone()]
                .iter()
                .flat_map(|joint| joint.dofs())
            {
                let diagonal = model
                    .compiled_dof_m0
                    .as_ref()
                    .map_or(data.mass[(dof, dof)], |m0| m0[dof]);
                data.simple_m0[dof] = Some(diagonal);
                data.mass[(dof, dof)] = diagonal;
                for &other in &body.ancestors {
                    if other != dof {
                        data.mass[(dof, other)] = 0.;
                        data.mass[(other, dof)] = 0.;
                    }
                }
            }
        }
        if needs_weights {
            data.factor.copy_from(&data.mass);
            if data
                .inertia_factor
                .factor_mass(&mut data.factor, &data.mass, false)
                .is_ok()
            {
                if needs_dof_weights {
                    data.inverse_weight0 = model
                        .compiled_dof_invweight0
                        .clone()
                        .unwrap_or_else(|| data.reference_dof_weights(model));
                }
                if has_contacts || has_equalities {
                    data.body_inverse_weight0 = model
                        .compiled_body_invweight0
                        .clone()
                        .unwrap_or_else(|| data.reference_body_weights(model));
                }
                data.tendon_weights(model);
            }
        }
        if enable_sleep {
            // The reference calculation above populates working buffers.
            // Runtime reset leaves those outputs empty until their stages run.
            data.mass.fill(0.);
            data.factor.fill(0.);
            data.bias.fill(0.);
            data.passive.fill(0.);
            data.spring_force.fill(0.);
            data.damper_force.fill(0.);
            data.gravity_compensation.fill(0.);
            data.actuator_kinematics.fill(ActuatorKinematics::default());
            // Initial sleep evaluates dynamics before putting trees to sleep.
            data.initialize_sleep(model);
        }
        if data.sleep.as_ref().is_some_and(sleep::Sleep::has_sleepers) {
            data.tendon_kinematics(model);
        }
        data
    }

    pub fn set_controller_reference(&mut self, model: &Model, index: usize) {
        if let Some(controller) = model.controllers.iter().find(|c| c.plugin_id == index) {
            self.plugin_state[index] = controller.reference(model, &self.qpos);
        }
    }

    pub fn normalize_quaternions(&mut self, model: &Model) {
        normalize_positions(model, &mut self.qpos);
    }

    pub fn reset_keyframe(&mut self, model: &Model, id: usize) -> Result<(), String> {
        let updates = model.keyframe_updates.borrow();
        let key = updates
            .get(&id)
            .or_else(|| model.keyframes.get(id))
            .ok_or("Unknown keyframe")?;
        *self = Self::new(model);
        self.time = key.time;
        self.qpos.copy_from_slice(&key.qpos);
        self.qvel.copy_from_slice(&key.qvel);
        self.act.copy_from_slice(&key.act);
        self.plastic.copy_from_slice(&key.plastic);
        self.ctrl.copy_from_slice(&key.ctrl);
        self.mocap_pos.copy_from_slice(&key.mocap_pos);
        self.mocap_quat.copy_from_slice(&key.mocap_quat);
        self.refresh_position_kinematics(model);
        Ok(())
    }

    /// Recompute world poses after directly editing state.
    pub fn kinematics(&mut self, model: &Model) {
        self.kinematics_with_wake(model, false);
    }

    fn kinematics_with_wake(&mut self, model: &Model, wake: bool) {
        self.update_frames(model, wake);
        self.cache_spatial_velocity(model);
        self.update_actuator_transmissions(model);
    }

    fn cache_spatial_velocity(&mut self, model: &Model) {
        self.motion_qvel.copy_from_slice(&self.qvel);
        // Sleeping trees have zero spatial velocity and DOF derivatives.
        // Velocity-only stages can see edits to qvel before kinematics wakes them.
        if let Some(sleep) = &self.sleep {
            sleep.mask(&mut self.motion_qvel);
        }
        (self.rne_body_velocity, self.rne_dof_derivative) =
            self.rne_velocity_derivative_trace(model);
    }

    fn update_frames(&mut self, model: &Model, wake: bool) {
        // A step ends with a frame pass so the stepped state can be read, and
        // the next forward starts with another. When nothing it depends on
        // has changed in between, the second pass reproduces the same outputs.
        // Only the velocity outputs were rolled back after the first pass.
        if std::mem::take(&mut self.frames_after_step) && self.frames_reusable(model) {
            self.motion.clone_from(&self.frames_motion);
            for (tendon, &speed) in self.tendons.iter_mut().zip(&self.frames_tendon_speeds) {
                tendon.speed = speed;
            }
            return;
        }
        self.position_qpos.copy_from_slice(&self.qpos);
        self.position_mocap_pos.copy_from_slice(&self.mocap_pos);
        self.position_mocap_quat.copy_from_slice(&self.mocap_quat);
        self.evaluate_frames(model, wake);
        self.tendon_kinematics(model);
    }

    fn evaluate_frames(&mut self, model: &Model, wake: bool) {
        self.flex_grid_rotation_cache.fill(None);
        for (id, body) in model.bodies.iter().enumerate().skip(1) {
            let parent = self.body_poses[body.parent];
            let local_pose = body.mocap_id.map_or(body.pose, |id| {
                let pos = Vec3::from_column_slice(&self.mocap_pos[3 * id..3 * id + 3]);
                let quat = read_quaternion(&self.mocap_quat[4 * id..4 * id + 4]);
                Pose::from_parts(Translation3::from(pos), quat)
            });
            let mut pose = local_to_global_pose(parent, local_pose);
            let mut motion = self.motion[body.parent]
                .translated(pose.translation.vector - parent.translation.vector);
            for joint_id in body.joints.clone() {
                let joint = &model.joints[joint_id];
                let q = joint.qpos;
                let v = joint.dof;
                if matches!(joint.kind, JointKind::Free) {
                    pose.translation.vector = Vec3::from_column_slice(&self.qpos[q..q + 3]);
                    pose.rotation = read_quaternion(&self.qpos[q + 3..q + 7]);
                    let rotation = crate::collision::geometry_query::rotation_matrix(&pose);
                    motion.velocity = Vec3::from_column_slice(&self.qvel[v..v + 3]);
                    // mj_comVel forms free-joint angular velocity from the
                    // world rotation columns in DOF order (`mju_mulDofVec`),
                    // rather than rotating the vector through quaternion
                    // products. Preserve that summation order for RNE bias.
                    let mut angular = Vec3::zeros();
                    for dof_axis in 0..3 {
                        let speed = self.qvel[v + 3 + dof_axis];
                        for component in 0..3 {
                            angular[component] += rotation[(component, dof_axis)] * speed;
                        }
                    }
                    motion.angular = angular;
                    for i in 0..3 {
                        let mut axis = Vec3::zeros();
                        axis[i] = 1.;
                        self.axes[v + i] = axis;
                        // MuJoCo's free-joint angular Jacobian uses xmat columns.
                        self.axes[v + i + 3] =
                            Vec3::new(rotation[(0, i)], rotation[(1, i)], rotation[(2, i)]);
                        self.anchors[v + i + 3] = pose.translation.vector;
                    }
                    continue;
                }
                let axis = mujoco_rotate_vector(pose.rotation, joint.axis.into_inner());
                let anchor_offset = mujoco_rotate_vector(pose.rotation, joint.pos);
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
                        let local_rotation =
                            mujoco_axis_angle_quaternion(joint.axis.into_inner(), coordinate);
                        let new_rotation = mujoco_quaternion_product(pose.rotation, local_rotation);
                        motion = motion.translated(anchor_offset);
                        motion.alpha += motion.angular.cross(&velocity);
                        motion.angular += velocity;
                        let new_offset = mujoco_rotate_vector(new_rotation, joint.pos);
                        self.record_joint_motion(
                            joint_id,
                            angular,
                            velocity,
                            anchor_offset,
                            -new_offset,
                        );
                        motion = motion.translated(-new_offset);
                        pose.translation.vector = anchor - new_offset;
                        pose.rotation = new_rotation;
                    }
                    JointKind::Ball => {
                        let rotation = mujoco_quaternion_product(
                            pose.rotation,
                            read_quaternion(&self.qpos[q..q + 4]),
                        );
                        let velocity = mujoco_rotate_vector(
                            rotation,
                            Vec3::from_column_slice(&self.qvel[v..v + 3]),
                        );
                        let new_offset = mujoco_rotate_vector(rotation, joint.pos);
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
                            self.axes[v + i] = mujoco_rotate_vector(rotation, axis);
                            self.anchors[v + i] = anchor;
                        }
                    }
                    JointKind::Free => unreachable!(),
                }
            }
            pose.rotation = normalize_mujoco_quaternion(pose.rotation);
            self.body_poses[id] = pose;
            self.motion[id] = motion;
        }
        model.subtree_centers(
            &self.body_poses,
            &self.body_subtree_masses,
            &mut self.body_subtree_centers,
        );
        let locals = match &self.frame_locals {
            Some(locals)
                if locals.geoms.len() == model.geoms.len()
                    && locals.sites.len() == model.sites.len() =>
            {
                locals.clone()
            }
            _ => {
                let locals = std::sync::Arc::new(FrameLocals::new(model));
                self.frame_locals = Some(locals.clone());
                locals
            }
        };
        for (pose, &(body, local)) in self.geom_poses.iter_mut().zip(&locals.geoms) {
            *pose = local_to_global_pose(self.body_poses[body], local);
        }
        for (pose, &(body, local)) in self.site_poses.iter_mut().zip(&locals.sites) {
            *pose = local_to_global_pose(self.body_poses[body], local);
        }
        if !self.view_centers.is_empty() {
            model.subtree_centers(&self.body_poses, &self.view_masses, &mut self.view_centers);
        }
        if wake {
            self.wake_perturbed_trees(model);
        }
        self.flex_kinematics(model);
    }

    pub(crate) fn jacobian_column(&self, dof: usize, point: Vec3) -> (Vec3, Vec3) {
        let axis = self.axes[dof];
        if self.linear_dofs[dof] {
            (axis, Vec3::zeros())
        } else {
            // Match mj_jac's cdof-based operation order: express the spatial
            // DOF at the kinematic subtree COM, then translate that motion to
            // the query point. The direct axis x (point - anchor) formula is
            // equivalent but rounds differently for contact Jacobians.
            let center = self.body_subtree_centers[self.dof_body_roots[dof]];
            let center_from_anchor = center - self.anchors[dof];
            let point_from_center = point - center;
            let cdof_linear = Vec3::new(
                axis[1] * center_from_anchor[2] - axis[2] * center_from_anchor[1],
                axis[2] * center_from_anchor[0] - axis[0] * center_from_anchor[2],
                axis[0] * center_from_anchor[1] - axis[1] * center_from_anchor[0],
            );
            let point_offset = Vec3::new(
                axis[1] * point_from_center[2] - axis[2] * point_from_center[1],
                axis[2] * point_from_center[0] - axis[0] * point_from_center[2],
                axis[0] * point_from_center[1] - axis[1] * point_from_center[0],
            );
            (cdof_linear + point_offset, axis)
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
        // MuJoCo projects a spatial wrench with mji_dot6, whose fixed
        // six-component grouping differs from adding two independent 3D dot
        // products. Keep the angular and linear terms in that exact order;
        // bias forces at near-zero velocity can be sensitive to the rounding.
        ((angular[0] * torque[0] + angular[2] * torque[2])
            + (angular[1] * torque[1] + linear[0] * force[0]))
            + (linear[1] * force[1] + linear[2] * force[2])
    }

    fn inertia_and_bias(&mut self, model: &Model) {
        self.update_bias_and_passive(model, true);
    }

    fn update_bias_and_passive(&mut self, model: &Model, update_mass: bool) {
        self.bias.fill(0.);
        self.gravity_compensation.fill(0.);
        self.spring_force.fill(0.);
        self.fluid_force.fill(0.);
        self.adhesion_force.fill(0.);
        #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
        {
            self.rod_chain_spring_trace.fill(0.);
            self.rod_chain_damper_trace.fill(0.);
        }
        let gravity = model.effective_gravity();
        let compensate_gravity =
            model.has_gravity_compensation && (model.springs_enabled || model.dampers_enabled);
        for (dof, &damping) in self.dof_damping.iter().enumerate() {
            self.passive[dof] = if model.dampers_enabled {
                let speed = self.qvel[dof];
                -speed * passive::force_coefficient(damping, speed.abs())
            } else {
                0.
            };
        }
        self.damper_force.copy_from_slice(&self.passive);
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
                            self.spring_force[start + dof] -= coefficient * value;
                            self.passive[start + dof] -= coefficient * value;
                        }
                    },
                );
            }
        }
        // Gravity compensation is accumulated per body at the authored inertial
        // center. RNE below computes qfrc_bias in MuJoCo's spatial order.
        for id in (1..model.bodies.len()).rev() {
            let body = &model.bodies[id];
            if body.ancestors.is_empty() || body.inertia.mass == 0. {
                continue;
            }
            let pose = &self.body_poses[id];
            let offset = pose.rotation * body.inertia.center;
            let point = pose.translation.vector + offset;
            let compensation = compensate_gravity
                .then(|| (-body.inertia.mass * body.gravity_compensation) * gravity);
            for &joint in &body.ancestors {
                if let Some(compensation) = compensation {
                    self.gravity_compensation[joint] +=
                        self.wrench_projection(joint, compensation, Vec3::zeros(), point);
                }
            }
        }
        let rne_input = self.rne_input_trace(model);
        self.bias = self.rne_from_inputs(model, &rne_input, false);
        if update_mass {
            let mut mass = std::mem::take(&mut self.mass);
            self.composite_mass_matrix_into(model, &rne_input, &mut mass, self.mass_pattern_exact);
            self.mass = mass;
            self.refresh_mass_pattern(model);
        }
        for joint in &model.joints {
            if !joint.actuator_gravity_compensation {
                for dof in joint.dofs() {
                    self.passive[dof] += self.gravity_compensation[dof];
                }
            }
        }
    }

    fn reference_dof_weights(&mut self, model: &Model) -> Vec<f64> {
        // MuJoCo computes the qpos0 reference weights with mj_factorM and
        // mj_solveM, whose sparse LDL reductions round differently from the
        // runtime Cholesky factor used by the dynamics solve.
        let (row_adr, row_columns, qld, inverse_diagonal) = reference_ldlt(&self.mass, model);
        let mut inverse = (0..model.nv)
            .map(|dof| {
                let mut unit = vec![0.; model.nv];
                unit[dof] = 1.;
                reference_solve_ldlt(&row_adr, &row_columns, &qld, &inverse_diagonal, &mut unit);
                unit[dof]
            })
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
        // Reference weights describe the compiled model before runtime sleep filtering.
        let mut data = Self::new_with_sleep(model, false);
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
        data.inertia_factor
            .factor_mass(&mut data.factor, &data.mass, false)?;
        let inverse = data.reference_dof_weights(model);
        data.tendon_weights(model);
        let (actuator_acceleration, actuator_inverse_mass) = data
            .actuator_kinematics
            .iter()
            .map(|state| {
                data.candidate.fill(0.);
                state.add_force(&mut data.candidate, 1.);
                data.joint_row.copy_from_slice(&data.candidate);
                data.inertia_factor.solve(&data.factor, &mut data.candidate);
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
        let mut data = Self::new_with_sleep(model, false);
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
                data.inertia_factor
                    .factor_mass(&mut data.factor, &data.mass, false)?;
                data.applied_force.fill(0.);
                data.compute_actuator_transmission(model, actuator, &mut transmission);
                transmission[0].add_force(&mut data.applied_force, 1.);
                data.candidate.copy_from_slice(&data.applied_force);
                data.inertia_factor.solve(&data.factor, &mut data.candidate);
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
        // `mj_jacBodyCom` forms each point Jacobian from the body COM offset
        // relative to the root subtree COM, then adds the angular cross
        // product. Preserve that operation order here: directly evaluating
        // axis x (point - anchor) is algebraically equivalent but rounds
        // differently in the reference inverse weights.
        let mut subtree_centers = vec![Vec3::zeros(); model.bodies.len()];
        model.subtree_centers(
            &self.body_poses,
            &model.subtree_masses(),
            &mut subtree_centers,
        );
        // MuJoCo's reference weights use mj_factorM/mj_solveM (sparse LDL),
        // whereas the dynamics solve uses the engine's Cholesky path.
        // Preserve the model's ancestor sparsity and update order here.
        let (row_adr, row_columns, qld, inverse_diagonal) = reference_ldlt(&self.mass, model);
        model
            .bodies
            .iter()
            .enumerate()
            .map(|(i, body)| {
                if body.weld == 0 {
                    return [0.; 2];
                }
                if body.simple == 2 {
                    return [1. / body.inertia.mass.max(1e-15), 0.];
                }
                let point = local_to_global_point(self.body_poses[i], body.inertia.center);
                let mut root = i;
                while model.bodies[root].parent != 0 {
                    root = model.bodies[root].parent;
                }
                let mut weight = [0.; 2];
                for axis in 0..3 {
                    for (component, sum) in weight.iter_mut().enumerate() {
                        self.joint_row.fill(0.);
                        let offset = point - subtree_centers[root];
                        for &dof in &body.ancestors {
                            let angular = if self.linear_dofs[dof] {
                                Vec3::zeros()
                            } else {
                                self.axes[dof]
                            };
                            let linear = if self.linear_dofs[dof] {
                                self.axes[dof]
                            } else {
                                let com_from_anchor = subtree_centers[root] - self.anchors[dof];
                                let cdof_linear = Vec3::new(
                                    angular[1] * com_from_anchor[2]
                                        - angular[2] * com_from_anchor[1],
                                    angular[2] * com_from_anchor[0]
                                        - angular[0] * com_from_anchor[2],
                                    angular[0] * com_from_anchor[1]
                                        - angular[1] * com_from_anchor[0],
                                );
                                let point_offset = Vec3::new(
                                    angular[1] * offset[2] - angular[2] * offset[1],
                                    angular[2] * offset[0] - angular[0] * offset[2],
                                    angular[0] * offset[1] - angular[1] * offset[0],
                                );
                                cdof_linear + point_offset
                            };
                            self.joint_row[dof] = if component == 0 {
                                linear[axis]
                            } else {
                                angular[axis]
                            };
                        }
                        self.candidate.copy_from_slice(&self.joint_row);
                        reference_solve_ldlt(
                            &row_adr,
                            &row_columns,
                            &qld,
                            &inverse_diagonal,
                            &mut self.candidate,
                        );
                        *sum += mujoco_dot(&self.joint_row, &self.candidate);
                    }
                }
                [weight[0] / 3., weight[1] / 3.]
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
            if !target_unsaturated
                && matches!(actuator.transmission.target(), Some(Transmission::Joint(_)))
            {
                return (0., 0.);
            }
            let motor = self.motor_force[id];
            let (velocity, length) =
                if target_unsaturated && within_range(motor.electrical, actuator.force_range, 0.) {
                    (motor.electrical_slope, motor.electrical_length_slope)
                } else {
                    (0., 0.)
                };
            return (
                velocity + motor.mechanical_slope,
                length + motor.mechanical_length_slope,
            );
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
    ) -> (f64, f64, f64, f64) {
        if actuator.gain_kind == GainKind::Fixed && actuator.bias_kind == BiasKind::None {
            return (actuator.gain[0], 0., 0., 0.);
        }
        let acceleration = actuator.reference_acceleration.unwrap_or(0.);
        let (gain, gain_velocity, gain_length) = match actuator.gain_kind {
            GainKind::Fixed => (actuator.gain[0], 0., 0.),
            GainKind::User => (1., 0., 0.),
            GainKind::Affine => {
                let [offset, position, speed, ..] = actuator.gain;
                (
                    offset + position * length + speed * velocity,
                    speed,
                    position,
                )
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
        let (bias, bias_velocity, bias_length) = match actuator.bias_kind {
            BiasKind::None | BiasKind::User => (0., 0., 0.),
            BiasKind::Affine => {
                let [offset, position, speed, ..] = actuator.bias;
                (
                    offset + position * length + speed * velocity,
                    speed,
                    position,
                )
            }
            BiasKind::Muscle => {
                let (force, slope) = muscle::bias(
                    length,
                    actuator.length_ranges[0],
                    acceleration,
                    &actuator.bias,
                );
                (force, 0., slope)
            }
            BiasKind::DcMotor | BiasKind::So3 => unreachable!("actuator computes its own bias"),
        };
        (
            gain,
            bias,
            gain_velocity * input + bias_velocity,
            gain_length * input + bias_length,
        )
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
                + actuator.bias[2] * self.actuator_velocity[output];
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

    pub(crate) fn fwd_kinematics(&mut self, model: &Model) {
        self.refresh_position_kinematics(model);
        self.wake_tendon_trees(model);
    }

    pub(crate) fn refresh_position_kinematics(&mut self, model: &Model) {
        self.position_frames(model, true);
    }

    fn position_frames(&mut self, model: &Model, wake: bool) {
        // The shared frame recursion also computes velocities. Keep the
        // last velocity-stage outputs until fwd_velocity is requested.
        let motion = self.motion.clone();
        let speeds: Vec<_> = self.tendons.iter().map(|t| t.speed).collect();
        self.update_frames(model, wake);
        self.motion = motion;
        for (tendon, speed) in self.tendons.iter_mut().zip(speeds) {
            tendon.speed = speed;
        }
    }

    /// Whether the last frame pass used exactly the current inputs. Waking and
    /// flex or IPC state also feed the pass, so reuse is limited to models
    /// without them.
    fn frames_reusable(&self, model: &Model) -> bool {
        let same = |a: &[f64], b: &[f64]| {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
        };
        self.sleep.is_none()
            && !model.sleep
            && model.flexes.is_empty()
            && !model.ipc
            && same(&self.qpos, &self.position_qpos)
            && same(&self.qvel, &self.frames_qvel)
            && same(&self.mocap_pos, &self.position_mocap_pos)
            && same(&self.mocap_quat, &self.position_mocap_quat)
    }

    pub(crate) fn fwd_position(&mut self, model: &Model) -> Result<(), String> {
        self.potential_energy_valid = false;
        self.fwd_kinematics(model);
        self.prepare_rigid_contacts(model);
        self.wake_equalities(model);
        self.position_stage(model, RowStage::ForwardPosition)
    }

    pub(crate) fn inv_position(&mut self, model: &Model) -> Result<(), String> {
        self.potential_energy_valid = false;
        self.refresh_position_kinematics(model);
        self.detect_inverse_contacts(model);
        self.position_stage(model, RowStage::InversePosition)
    }

    fn detect_inverse_contacts(&mut self, model: &Model) {
        self.constraint_arena_warning = false;
        self.collision(model);
    }

    pub(crate) fn make_m(&mut self, model: &Model) {
        if self.mass_factor_ready && self.previous_mass_factor.is_none() {
            self.previous_mass_factor = Some(reference_ldlt(&self.mass, model));
        }
        self.update_mass_matrix(model);
    }

    fn update_mass_matrix(&mut self, model: &Model) {
        self.mass = self.composite_mass_matrix(model);
        self.refresh_mass_pattern(model);
        self.add_tendon_inertia();
    }

    fn mark_mass_factored(&mut self) {
        self.mass_factor_ready = true;
        self.previous_mass_factor = None;
    }

    pub(crate) fn factor_prepared_mass(&mut self) -> Result<(), String> {
        self.factor_m()?;
        self.mark_mass_factored();
        Ok(())
    }

    fn position_stage(&mut self, model: &Model, stage: RowStage) -> Result<(), String> {
        self.discrete_smooth_shift = None;
        self.discrete_velocity_prepared = false;
        self.update_mass_matrix(model);
        self.transmission(model);
        self.build_constraint_rows(model, stage)?;
        if stage == RowStage::ForwardPosition && model.integrator == Integrator::Discrete {
            for row in &mut self.constraints {
                row.acceleration = 0.;
                row.regularizer = 0.;
                row.inverse_regularizer = 0.;
            }
        }
        self.update_body_transmissions_for_stage(model, true);
        self.mark_mass_factored();
        self.discrete_position_metric_ready = self.discrete_metric.is_some();
        self.discrete_backbone_reserved = self.reserves_discrete_backbone(model);
        Ok(())
    }

    pub(crate) fn make_constraint(&mut self, model: &Model) -> Result<(), String> {
        self.constraint_arena_warning = false;
        self.build_constraint_rows(model, RowStage::MakeConstraint)
    }

    fn build_constraint_rows(&mut self, model: &Model, stage: RowStage) -> Result<(), String> {
        // Contact assembly computes adhesion and discrete flex forces
        // alongside the Jacobian. Those belong to the velocity stage.
        let passive = self.passive.clone();
        let adhesion = self.adhesion_force.clone();
        let spring = self.spring_force.clone();
        let result = self.assemble_stage_rows(model, stage);
        self.passive = passive;
        self.adhesion_force = adhesion;
        self.spring_force = spring;
        result
    }

    pub(crate) fn fwd_velocity(&mut self, model: &Model) -> Result<(), String> {
        model.check_rne_workspace(0)?;
        let sleeping_forces = self.cache_sleeping_passive_forces();
        self.velocity_kinematics(model);
        self.refresh_velocity_forces(model, false);
        self.cache_actuator_velocities(model);
        self.apply_prepared_contact_forces();
        self.restore_sleeping_passive_forces(sleeping_forces);
        self.refresh_constraint_velocities(model);
        Ok(())
    }

    // Position staging wakes perturbed trees. Velocity staging leaves their
    // cached passive outputs in place until that happens.
    fn cache_sleeping_passive_forces(&self) -> Vec<(usize, [f64; 6])> {
        let mut sleeping_forces = Vec::new();
        if let Some(sleep) = self.sleep.as_ref().filter(|sleep| sleep.has_sleepers()) {
            for dof in (0..self.qvel.len()).filter(|&dof| sleep.dof_asleep(dof)) {
                sleeping_forces.push((
                    dof,
                    [
                        self.passive[dof],
                        self.spring_force[dof],
                        self.damper_force[dof],
                        self.gravity_compensation[dof],
                        self.fluid_force[dof],
                        self.adhesion_force[dof],
                    ],
                ));
            }
        }
        sleeping_forces
    }

    fn restore_sleeping_passive_forces(&mut self, sleeping_forces: Vec<(usize, [f64; 6])>) {
        for (dof, [passive, spring, damper, gravcomp, fluid, adhesion]) in sleeping_forces {
            if self
                .sleep
                .as_ref()
                .is_none_or(|sleep| !sleep.dof_asleep(dof))
            {
                continue;
            }
            self.passive[dof] = passive;
            self.spring_force[dof] = spring;
            self.damper_force[dof] = damper;
            self.gravity_compensation[dof] = gravcomp;
            self.fluid_force[dof] = fluid;
            self.adhesion_force[dof] = adhesion;
        }
    }

    fn apply_prepared_contact_forces(&mut self) {
        self.adhesion_force.copy_from_slice(&self.prepared_adhesion);
        for (passive, &adhesion) in self.passive.iter_mut().zip(&self.adhesion_force) {
            *passive += adhesion;
        }
        for (dof, &force) in self.prepared_flex_contact_spring.iter().enumerate() {
            self.spring_force[dof] += force;
            self.passive[dof] += force;
        }
    }

    fn velocity_kinematics(&mut self, model: &Model) {
        self.discrete_smooth_shift = None;
        self.discrete_velocity_prepared = self.discrete_position_metric_ready;
        self.kinetic_energy_valid = false;
        self.subtree_motion.take();
        // Refresh motion with live velocities at the last evaluated position.
        std::mem::swap(&mut self.qpos, &mut self.position_qpos);
        std::mem::swap(&mut self.mocap_pos, &mut self.position_mocap_pos);
        std::mem::swap(&mut self.mocap_quat, &mut self.position_mocap_quat);
        self.evaluate_frames(model, false);
        std::mem::swap(&mut self.mocap_quat, &mut self.position_mocap_quat);
        std::mem::swap(&mut self.mocap_pos, &mut self.position_mocap_pos);
        std::mem::swap(&mut self.qpos, &mut self.position_qpos);
        self.cache_spatial_velocity(model);
        self.tendon_velocity_kinematics(model);
    }

    fn assemble_stage_rows(&mut self, model: &Model, stage: RowStage) -> Result<(), String> {
        // Preserve the previous acceleration-stage force while building
        // the metric and constraint references for the next solve.
        let physical = self.physical_smooth_force.clone();
        let smooth = self.smooth_force.clone();
        let result = loop {
            let inverse = stage == RowStage::InversePosition;
            if model.nv > 0 {
                let result = if inverse {
                    self.factor_inverse_metric(model)
                } else {
                    self.factor_forward_metric(model)
                };
                if let Err(error) = result {
                    break Err(error);
                }
            }
            let woke = match self.assemble_contact_rows(model, stage) {
                Ok(woke) => woke,
                Err(error) => break Err(error),
            };
            if !woke {
                self.dual_force.resize(self.constraints.len(), 0.);
                break Ok(());
            }
            self.prepare_rigid_contacts(model);
            if stage != RowStage::Velocity {
                self.transmission(model);
            } else {
                self.refresh_velocity_forces(model, false);
                self.update_body_transmissions(model);
                self.cache_actuator_velocities(model);
            }
        };
        self.physical_smooth_force = physical;
        self.smooth_force = smooth;
        result
    }

    fn prepare_smooth_dynamics(&mut self, model: &Model) {
        let sleeping_forces = self.cache_sleeping_passive_forces();
        self.refresh_smooth_dynamics(model, true, true);
        self.restore_sleeping_passive_forces(sleeping_forces);
    }

    fn refresh_smooth_dynamics(&mut self, model: &Model, detect_contacts: bool, update_mass: bool) {
        self.refresh_velocity_forces(model, update_mass);
        if detect_contacts {
            self.prepare_rigid_contacts(model);
        }
        self.update_body_transmissions(model);
        self.cache_actuator_velocities(model);
    }

    fn refresh_velocity_forces(&mut self, model: &Model, update_mass: bool) {
        self.update_bias_and_passive(model, update_mass);
        self.flex_passive(model);
        self.tendon_passive_forces(model);
        if update_mass {
            self.add_tendon_inertia();
        }
        self.add_fluid_forces(model);
    }

    fn project_applied_wrenches(&self, model: &Model, mut add: impl FnMut(usize, f64)) {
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
                add(dof, self.wrench_projection(dof, force, torque, center));
            }
        }
    }

    fn finish_smooth_dynamics(
        &mut self,
        model: &Model,
        callback: &mut Option<&mut UserActuatorCallback>,
    ) {
        self.fwd_actuation(model, callback.as_deref_mut());
        self.assemble_smooth_force(model);
    }

    pub(crate) fn fwd_actuation(
        &mut self,
        model: &Model,
        callback: Option<&mut UserActuatorCallback>,
    ) {
        self.actuation(model, callback);
        self.joint_actuator_force.copy_from_slice(&self.candidate);
    }

    fn assemble_smooth_force(&mut self, model: &Model) {
        for i in 0..self.qvel.len() {
            if self.sleep.as_ref().is_some_and(|sleep| sleep.dof_asleep(i)) {
                self.smooth_force[i] = self.physical_smooth_force[i];
                continue;
            }
            self.smooth_force[i] = self.passive[i] - self.bias[i]
                + self.applied_force[i]
                + self.joint_actuator_force[i];
        }
        let mut smooth = std::mem::take(&mut self.smooth_force);
        self.project_applied_wrenches(model, |i, force| smooth[i] += force);
        self.smooth_force = smooth;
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
        // Discrete integration modifies the solver RHS with effective metric
        // terms. Keep the physical force for qfrc_smooth, adding only physical
        // contributions from contact assembly below.
        self.physical_smooth_force
            .copy_from_slice(&self.smooth_force);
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
            velocity: self.actuator_velocity[actuator.output_start],
            qpos: &self.qpos,
            qvel: &self.qvel,
            activation: actuator
                .activation
                .as_ref()
                .map_or(&[][..], |act| &self.act[act.index..act.index + act.count]),
            ctrl: &self.ctrl,
        }
    }

    fn actuator_control_at(&self, model: &Model, id: usize) -> [f64; 4] {
        let actuator = &model.actuators[id];
        let start = actuator.control_start;
        let count = actuator.control_count();
        let mut controls = [0.; 4];
        let input = &mut controls[..count];
        if actuator.sampling.delay != 0.
            && let Some(Some(history)) = self.control_history.get(id)
        {
            history.read(actuator.sampling, self.time, input);
        } else {
            input.copy_from_slice(&self.ctrl[start..start + count]);
        }
        if model.clamp_control {
            for (control, limit) in input.iter_mut().zip(actuator.control_limits) {
                if let Some([low, high]) = limit {
                    *control = control.clamp(low, high);
                }
            }
        }
        controls
    }

    fn refresh_inverse_actuator_derivatives(&mut self, model: &Model) {
        // Inverse dynamics uses current inputs for the metric while keeping
        // the forces and activation rates from the last actuation stage.
        for (id, actuator) in model.actuators.iter().enumerate() {
            if actuator.instance.is_some()
                || model.disables_actuator(actuator)
                || self.actuator_asleep(id)
            {
                continue;
            }
            let output = actuator.output_start;
            let length = self.actuator_kinematics[output].length;
            let velocity = self.actuator_velocity[output];
            match actuator.gain_kind {
                GainKind::DcMotor => {
                    let activation = actuator.activation.as_ref().unwrap();
                    let slots = activation.index..activation.index + activation.count;
                    let control = self.actuator_control_at(model, id);
                    self.motor_force[id] = dcmotor::evaluate(
                        actuator,
                        length,
                        velocity,
                        &control[..actuator.control_count()],
                        &self.act[slots],
                        &mut [0.; dcmotor::Slots::MAX_COUNT][..activation.count],
                        model.timestep,
                    );
                }
                GainKind::Pid | GainKind::So3 => {
                    self.actuator_velocity_derivative[id] = actuator.bias[2];
                    self.actuator_position_derivative[id] = actuator.bias[1];
                }
                _ => {
                    let input = if let Some(activation) = &actuator.activation {
                        let slot = activation.index + activation.count - 1;
                        if activation.early {
                            activation.advance(self.act[slot], self.act_rate[slot], model.timestep)
                        } else {
                            self.act[slot]
                        }
                    } else {
                        self.actuator_control_at(model, id)[0]
                    };
                    let (_, _, velocity_slope, length_slope) =
                        self.actuator_force_terms(actuator, input, length, velocity);
                    self.actuator_velocity_derivative[id] = velocity_slope;
                    self.actuator_position_derivative[id] = length_slope;
                }
            }
        }
    }

    fn actuation(&mut self, model: &Model, mut callback: Option<&mut UserActuatorCallback>) {
        self.actuator_force.fill(0.);
        self.motor_force.fill(dcmotor::Force::default());
        self.candidate.fill(0.);
        for tendon in &mut self.tendons {
            tendon.actuator_force = 0.;
            tendon.electrical_actuator_force = 0.;
        }
        if !model.actuation_enabled {
            return;
        }
        // Asleep actuators keep the last derivative until they wake.
        for (id, actuator) in model.actuators.iter().enumerate() {
            if !self.actuator_asleep(id)
                && let Some(activation) = &actuator.activation
            {
                self.act_rate[activation.index..activation.index + activation.count].fill(0.);
            }
        }
        // Delay and clamp before checking the entire control vector. An invalid
        // slot disables all inputs for this evaluation, leaving raw ctrl intact.
        for (id, actuator) in model.actuators.iter().enumerate() {
            let start = actuator.control_start;
            let count = actuator.control_count();
            let control = self.actuator_control_at(model, id);
            self.effective_ctrl[start..start + count].copy_from_slice(&control[..count]);
        }
        if let Some(index) = self.effective_ctrl.iter().position(|&x| warnings::bad(x)) {
            self.record_warning(crate::WarningKind::BadControl, index as i32);
            self.effective_ctrl.fill(0.);
        }
        if let Some(callback) = callback.as_deref_mut() {
            // Native evaluates all activation callbacks before any gain or bias callbacks.
            let mut rates = std::mem::take(&mut self.act_rate);
            for (id, actuator) in model.actuators.iter().enumerate() {
                if self.actuator_asleep(id) {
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
            let disabled = model.disables_actuator(actuator);
            if actuator.instance.is_some() && actuator.plugin_pid.is_none() {
                continue;
            }
            let output = actuator.output_start;
            let count = actuator.control_count();
            let mut controls = [0.; 4];
            let start = actuator.control_start;
            controls[..count].copy_from_slice(&self.effective_ctrl[start..start + count]);
            if actuator.gain_kind == GainKind::So3 {
                self.actuator_position_derivative[id] = actuator.bias[1];
                self.actuator_velocity_derivative[id] = actuator.bias[2];
                self.orientation_force(actuator, controls, model.timestep);
                if disabled {
                    self.actuator_force[actuator.outputs()].fill(0.);
                    self.actuator_position_derivative[id] = 0.;
                    self.actuator_velocity_derivative[id] = 0.;
                }
                continue;
            }
            let length = self.actuator_kinematics[output].length;
            let velocity = self.actuator_velocity[output];
            if let Some(pid) = actuator.plugin_pid {
                // The plugin reads raw control for its setpoint. Engine-owned
                // activation dynamics still consume the delayed engine input.
                let raw_control = self.ctrl[start];
                let setpoint = actuator.control_limits[0]
                    .map_or(raw_control, |[lo, hi]| raw_control.clamp(lo, hi));
                self.actuator_force[output] = pid.force(
                    actuator,
                    self.time,
                    model.timestep,
                    setpoint,
                    controls[0],
                    length,
                    velocity,
                    &self.act,
                    &mut self.act_rate,
                );
                continue;
            }
            if actuator.gain_kind == GainKind::Pid {
                self.actuator_position_derivative[id] = actuator.bias[1];
                self.actuator_velocity_derivative[id] = actuator.bias[2];
                let force = self.pid_force(model, actuator, &controls[..count], length, velocity);
                if disabled {
                    self.actuator_position_derivative[id] = 0.;
                    self.actuator_velocity_derivative[id] = 0.;
                } else {
                    self.actuator_force[output] = force;
                }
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
                if !disabled {
                    self.actuator_force[output] = force.electrical;
                    self.motor_force[id] = force;
                }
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
            if disabled {
                continue;
            }
            let input = if period > 0. {
                wrap_setpoint(input, length, period)
            } else {
                input
            };
            let (mut gain, mut bias, velocity_derivative, position_derivative) =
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
            self.actuator_position_derivative[id] = position_derivative;
            self.actuator_force[output] = gain * input + bias;
        }
        for controller in &model.controllers {
            controller.compute(model, self);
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

    fn contact_rows(&mut self, model: &Model) -> Result<bool, String> {
        self.assemble_contact_rows(model, RowStage::Velocity)
    }

    pub(crate) fn collision(&mut self, model: &Model) {
        self.clear_constraint_rows();
        self.collision_contact_warning = false;
        self.custom_contacts.clear();
        self.contacts.clear();
        if model.constraints_enabled && model.contacts.enabled {
            self.collect_contacts(model);
            self.visit_contacts::<true>(model);
        }
    }

    // Both passes visit rigid and flex contacts in the same order. The
    // detection pass stops before touching forces or solving constraints.
    fn visit_contacts<const DETECT_ONLY: bool>(&mut self, model: &Model) {
        self.collision_contact_demand = 0;
        let interleave_flex_geom_contacts =
            model.ipc && model.flexes.iter().any(|flex| flex.info.dimension == 2);
        if interleave_flex_geom_contacts {
            let boxes = self.flex_element_contact_boxes(model);
            let bodyflex_candidates =
                broadphase::flex_body_pairs(model, &self.geom_poses, &self.flex_positions);
            for geom in 0..model.geoms.len() {
                self.add_contact_rows_for_geom::<DETECT_ONLY>(model, Some(geom));
                self.add_flex_element_rows_for_geom::<DETECT_ONLY>(
                    model,
                    geom,
                    &boxes,
                    &bodyflex_candidates,
                );
            }
        } else {
            self.add_contact_rows::<DETECT_ONLY>(model);
            self.add_flex_element_rows::<DETECT_ONLY>(model);
        }
        self.add_flex_plane_rows::<DETECT_ONLY>(model);
        self.add_flex_pair_rows::<DETECT_ONLY>(model);
        if !self.collision_contact_warning
            && Self::arena_contact_capacity(model)
                .is_some_and(|capacity| self.collision_contact_demand > capacity)
        {
            self.record_warning(
                crate::WarningKind::ContactFull,
                self.collision_contact_demand.min(i32::MAX as usize) as i32,
            );
            self.collision_contact_warning = true;
        }
        for i in 0..self.custom_contacts.len() {
            self.visit_custom_contact::<DETECT_ONLY>(model, self.custom_contacts[i]);
        }
    }

    fn clear_constraint_rows(&mut self) {
        self.prepared_adhesion.fill(0.);
        self.prepared_flex_contact_spring.fill(0.);
        self.prepared_flex_contact_rows.clear();
        self.passive_contact_arena_entries = 0;
        self.contact_loads.clear();
        self.clear_solver_rows();
    }

    fn clear_solver_rows(&mut self) {
        self.constraint_islands_prepared = false;
        self.deferred_projection = None;
        self.weighted_contact_rows = [None; 2];
        self.strain_equality_scratch.clear();
        self.dense_skipped_rows = 0;
        self.dual_force.clear();
        self.jacobian.clear();
        self.constraints.clear();
        self.constraint_structural_columns.clear();
        #[cfg(test)]
        {
            self.generated_contact_geometry_trace.clear();
            self.generated_contact_names_trace.clear();
        }
        self.constraint_trees.clear();
        if let Some(sleep) = &mut self.sleep {
            sleep.passive_contact_roots.clear();
        }
        self.wrench_rows.clear();
        self.joint_limit_rows.fill(None);
        for tendon in &mut self.tendons {
            tendon.limit_row = None;
            tendon.limit_impedance = None;
        }
    }

    fn finish_constraint_rows(&mut self, model: &Model, stage: RowStage) -> Result<(), String> {
        self.check_constraint_arena(model, stage)?;
        self.constraint_islands_prepared = stage != RowStage::InversePosition;
        Ok(())
    }

    fn assemble_contact_rows(&mut self, model: &Model, stage: RowStage) -> Result<bool, String> {
        let wake = !matches!(stage, RowStage::InversePosition | RowStage::MakeConstraint);
        // Explicit rebuilds consume the previous collision results. Kinematics
        // may have moved geoms and flexes since detection.
        let existing = (!wake).then(|| std::mem::take(&mut self.contact_loads));
        self.clear_constraint_rows();
        if let Some(contacts) = &existing
            && let Err(error) = self.check_sleeping_contact_rows(model, contacts)
        {
            self.contact_loads = existing.unwrap();
            self.clear_contact_constraint_rows();
            return Err(error);
        }
        // Manually supplied contacts remain visible even when constraint
        // generation or automatic collision handling is disabled.
        if existing.is_none() && (!model.constraints_enabled || !model.contacts.enabled) {
            for i in 0..self.custom_contacts.len() {
                self.visit_custom_contact::<false>(model, self.custom_contacts[i]);
            }
        }
        if !model.constraints_enabled {
            if let Some(existing) = existing {
                for contact in existing {
                    contact.snapshot.assemble(self, model);
                }
            }
            self.finish_constraint_rows(model, stage)?;
            return Ok(false);
        }
        // With no generalized velocities MuJoCo skips constraint creation,
        // preserving collision-stage contacts and their original exclusions.
        if model.nv == 0 {
            if let Some(existing) = existing {
                self.contact_loads = existing;
                self.clear_contact_constraint_rows();
            } else if model.contacts.enabled {
                self.visit_contacts::<true>(model);
            }
            self.finish_constraint_rows(model, stage)?;
            return Ok(false);
        }
        if model.equalities_enabled {
            self.add_equality_rows(model);
        }
        self.add_joint_friction_rows(model);
        self.add_tendon_friction_rows(model);
        self.add_joint_limit_rows(model);
        self.add_tendon_limit_rows(model);
        if let Some(existing) = existing {
            self.collision_contact_demand = 0;
            for contact in existing {
                contact.snapshot.assemble(self, model);
            }
        } else if model.contacts.enabled {
            self.visit_contacts::<false>(model);
        }
        self.finish_constraint_rows(model, stage)?;
        Ok(wake && self.wake_constraint_islands(model))
    }

    fn prepare_rigid_contacts(&mut self, model: &Model) {
        self.collision_contact_warning = false;
        self.constraint_arena_warning = false;
        self.custom_contacts.clear();
        self.contacts.clear();
        if model.constraints_enabled && model.contacts.enabled {
            self.collect_contacts(model);
            if self
                .sleep
                .as_ref()
                .is_some_and(|sleep| sleep.has_sleepers())
            {
                self.contact_loads.clear();
                self.visit_contacts::<true>(model);
                let woke = self.wake_sleeping_contacts(model);
                self.contact_loads.clear();
                if !woke {
                    return;
                }
                // Rebuild contacts for the enlarged awake set. Newly visible
                // contacts are considered for wake-up next position stage.
                self.contacts.clear();
                self.collect_contacts(model);
            }
        }
    }

    fn collect_contacts(&mut self, model: &Model) {
        // MuJoCo skips collision detection when the world is the only
        // body or flex, even when it contains predefined geom pairs.
        if model.bodies.len() == 1 && model.flexes.is_empty() {
            return;
        }
        let geom_sweeps = self.broadphase_geom_sweeps(model);
        let cache = match &self.collision_cache {
            Some(cache) if cache.geoms_by_body.len() == model.bodies.len() => cache.clone(),
            _ => {
                let cache = std::sync::Arc::new(broadphase::CollisionCache::new(model));
                self.collision_cache = Some(cache.clone());
                cache
            }
        };
        let geoms_by_body = &cache.geoms_by_body;
        let mut body_pairs = broadphase::rigid_body_pairs(
            &cache,
            model,
            &self.geom_poses,
            &self.flex_positions,
            &geom_sweeps,
        );
        // Planes are absent from finite broadphase bounds, even outside world.
        body_pairs.extend_from_slice(&cache.always_pairs);
        // Visit pairs in ascending order, as a sorted set would.
        body_pairs.sort_unstable();
        body_pairs.dedup();
        let body_sweeps =
            (model.midphase_enabled && model.speculative_enabled && model.nativeccd_enabled)
                .then(|| self.body_sweep_bounds(model));
        let use_midphase = |bodies: [usize; 2]| {
            model.midphase_enabled
                && bodies.iter().any(|&id| geoms_by_body[id].len() > 1)
                && bodies.iter().all(|&body| {
                    model
                        .body_bvh
                        .get(body)
                        .is_some_and(|tree| !tree.nodes.is_empty())
                })
                && body_sweeps.as_ref().is_none_or(|sweeps| {
                    let [(min1, max1), (min2, max2)] = bodies.map(|id| sweeps[id]);
                    let max = max1.max(max2);
                    max == 0. || max < min1.min(min2)
                })
        };
        for (index, pair) in model.contacts.explicit.iter().enumerate() {
            let [a, b] = pair.geoms;
            let margin = model
                .contacts
                .overrides
                .margin(pair.parameters.softness.margin)
                + pair.parameters.gap;
            self.collide_geoms(model, a, b, margin, Some(index), false, &geom_sweeps);
        }
        let mut candidate_geoms = Vec::new();
        let mut bvh_pending = Vec::new();
        for (body_a, body_b) in body_pairs {
            // A fixed child moves with its welded ancestor.
            if body_dof_count(model, body_a) == 0 && body_dof_count(model, body_b) == 0 {
                continue;
            }
            // These filters depend only on the bodies, and on the union of
            // their geoms' collision bits, so a rejected pair yields no
            // geom pairs: skip its traversal.
            let first_body = &model.bodies[body_a];
            let second_body = &model.bodies[body_b];
            let [(contype_a, affinity_a), (contype_b, affinity_b)] =
                [body_a, body_b].map(|body| cache.collision_bits[body]);
            if first_body.weld == second_body.weld
                || (model.contacts.filter_parent
                    && first_body.weld != 0
                    && second_body.weld != 0
                    && (model.bodies[model.bodies[first_body.weld].parent].weld
                        == second_body.weld
                        || model.bodies[model.bodies[second_body.weld].parent].weld
                            == first_body.weld))
                || (contype_a & affinity_b == 0 && contype_b & affinity_a == 0)
                || model
                    .contacts
                    .excludes
                    .binary_search_by_key(&body_signature(body_a, body_b), |exclude| {
                        exclude.signature
                    })
                    .is_ok()
            {
                continue;
            }
            let test_leaf_bounds = use_midphase([body_a, body_b]);
            candidate_geoms.clear();
            if test_leaf_bounds {
                broadphase::body_bvh_geom_pairs(
                    model,
                    [body_a, body_b],
                    &self.body_poses,
                    &mut candidate_geoms,
                    &mut bvh_pending,
                );
            } else {
                for &geom_a in &geoms_by_body[body_a] {
                    candidate_geoms
                        .extend(geoms_by_body[body_b].iter().map(|&geom_b| [geom_a, geom_b]));
                }
            }
            for &[geom_a, geom_b] in &candidate_geoms {
                let first = &model.geoms[geom_a];
                if first.contype == 0 && first.conaffinity == 0 {
                    continue;
                }
                let [i, j] = if geom_a < geom_b {
                    [geom_a, geom_b]
                } else {
                    [geom_b, geom_a]
                };
                let a = &model.geoms[i];
                let b = &model.geoms[j];
                let first_body = &model.bodies[body_a];
                let second_body = &model.bodies[body_b];
                if first_body.weld == second_body.weld
                    || (model.contacts.filter_parent
                        && first_body.weld != 0
                        && second_body.weld != 0
                        && (model.bodies[model.bodies[first_body.weld].parent].weld
                            == second_body.weld
                            || model.bodies[model.bodies[second_body.weld].parent].weld
                                == first_body.weld))
                    || (a.contype & b.conaffinity == 0 && b.contype & a.conaffinity == 0)
                    || self.explicit_geoms.contains(&(i, j))
                    || model
                        .contacts
                        .excludes
                        .binary_search_by_key(&body_signature(body_a, body_b), |exclude| {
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
                self.collide_geoms(model, i, j, margin, None, test_leaf_bounds, &geom_sweeps);
            }
        }
        #[cfg(test)]
        if std::env::var_os("MUJOCO_PARITY_TRACE_GEOMS").is_some() {
            for pair in self
                .contacts
                .iter()
                .filter(|pair| pair.a == 4 && pair.b == 5)
            {
                let bodies = [model.geoms[pair.a].body, model.geoms[pair.b].body];
                println!(
                    "PARITY_RUST_BODY_PAIR\tgeoms=[{}, {}]\tbodies={:?}\tparents={:?}\twelds={:?}\tancestors={:?}\tjoints={:?}\tcontact_dist={}",
                    pair.a,
                    pair.b,
                    bodies,
                    bodies.map(|body| model.bodies[body].parent),
                    bodies.map(|body| model.bodies[body].weld),
                    bodies.map(|body| model.bodies[body].ancestors.clone()),
                    bodies.map(|body| model.bodies[body].joints.clone()),
                    pair.contact.distance
                );
            }
        }
        // The broadphase processes body pairs in signature order. Within each
        // pair, predefined collisions precede the automatically detected ones.
        // BVH traversal sorts its results by the narrowphase geom pair.
        self.contacts.sort_by_key(|pair| {
            let bodies = [pair.a, pair.b].map(|id| model.geoms[id].body);
            let signature = body_signature(bodies[0], bodies[1]);
            if let Some(index) = pair.explicit {
                (signature, 0, index, 0)
            } else if use_midphase(bodies) {
                (signature, 1, pair.a, pair.b)
            } else {
                let [a, b] = if bodies[0] <= bodies[1] {
                    [pair.a, pair.b]
                } else {
                    [pair.b, pair.a]
                };
                (signature, 1, a, b)
            }
        });
    }

    fn collide_geoms(
        &mut self,
        model: &Model,
        a: usize,
        b: usize,
        margin: f64,
        explicit: Option<usize>,
        test_leaf_bounds: bool,
        sweeps: &[(Vec3, f64)],
    ) {
        let bodies = [a, b].map(|id| model.geoms[id].body);
        let allowed = if explicit.is_some() {
            self.explicit_contact_is_awake(model, bodies)
        } else {
            self.can_collide_while_sleeping(model, bodies)
        };
        if !allowed {
            return;
        }
        let [a, b] = if model.geoms[a].mujoco_type() <= model.geoms[b].mujoco_type() {
            [a, b]
        } else {
            [b, a]
        };
        let start = self.contacts.len();
        let poses = [self.geom_poses[a], self.geom_poses[b]];
        if !broadphase::geom_spheres_overlap(model, [a, b], poses, [sweeps[a], sweeps[b]], margin)
            || (test_leaf_bounds && !broadphase::geom_bounds_overlap(model, a, b, poses, margin))
        {
            return;
        }
        Self::discrete_contacts(model, [a, b], poses, margin, |contact| {
            self.contacts.push(ContactPair {
                a,
                b,
                explicit,
                contact,
                speculative: false,
            });
        });
        if model.speculative_enabled
            && model.nativeccd_enabled
            && model.geoms[a].sdf.is_none()
            && model.geoms[b].sdf.is_none()
        {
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
        if crate::collision::sdf::collide(model, [a, b], [p, q], &mut add) {
            return;
        }
        if model.nativeccd_enabled
            && let Shape::HeightField(field) = model.geoms[a].shape
        {
            if !matches!(model.geoms[b].shape, Shape::Plane | Shape::HeightField(_)) {
                crate::collision::native_ccd::terrain_contacts(
                    model,
                    field,
                    b,
                    [p, q],
                    margin,
                    add,
                );
            }
            return;
        }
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
            && crate::collision::native_ccd::collide_single(model, [a, b], [p, q], margin, &mut add)
        {
            return;
        }
        if model.nativeccd_enabled
            && model.multiccd_enabled
            && convex_manifold::collide(model, [a, b], [&p, &q], margin, &mut add)
        {
            return;
        }
        collide(&model.geoms[a], &model.geoms[b], &p, &q, margin, add);
    }

    fn add_contact_rows<const DETECT_ONLY: bool>(&mut self, model: &Model) {
        self.add_contact_rows_for_geom::<DETECT_ONLY>(model, None);
    }

    fn add_contact_rows_for_geom<const DETECT_ONLY: bool>(
        &mut self,
        model: &Model,
        primary_geom: Option<usize>,
    ) {
        for i in 0..self.contacts.len() {
            if primary_geom.is_some_and(|geom| self.contacts[i].a.min(self.contacts[i].b) != geom) {
                continue;
            }
            #[cfg(test)]
            let first_constraint = self.constraints.len();
            let mut contact = self.contacts[i].contact;
            if model.nativeccd_enabled {
                normalize_contact_frame_normal(&mut contact.normal);
            }
            self.contacts[i].contact = contact;
            let parameters = self.contacts[i].parameters(model);
            let ContactPair {
                a,
                b,
                explicit,
                speculative,
                ..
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
            self.add_contact_input::<DETECT_ONLY>(
                model,
                ContactInput {
                    custom_excluded: None,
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
            #[cfg(test)]
            for constraint in &mut self.constraints[first_constraint..] {
                constraint.contact_id = Some(i);
            }
        }
    }

    fn add_contact_input<const DETECT_ONLY: bool>(
        &mut self,
        model: &Model,
        input: ContactInput<'_>,
    ) {
        self.assemble_contact_input::<DETECT_ONLY>(model, input);
    }

    fn contact_motion_columns(
        &self,
        model: &Model,
        contact: Contact,
        sides: [&[(usize, f64)]; 2],
        objects: [sensors::ContactObject<'_>; 2],
        rods: [Option<RodContact<'_>>; 2],
        columns: &mut [(Vec3, Vec3)],
        full: bool,
    ) {
        if full {
            columns.fill((Vec3::zeros(), Vec3::zeros()));
        } else {
            // Only the side bodies' ancestor columns are read afterwards.
            for &(body, _) in sides.iter().flat_map(|side| side.iter()) {
                for &joint in &model.bodies[body].ancestors {
                    columns[joint] = (Vec3::zeros(), Vec3::zeros());
                }
            }
        }
        for (weights, sign) in sides.into_iter().zip([-1., 1.]) {
            for &(body, weight) in weights {
                let scale = sign * weight;
                for &joint in &model.bodies[body].ancestors {
                    let (linear, angular) = self.jacobian_column(joint, contact.point);
                    columns[joint].0 += scale * linear;
                    columns[joint].1 += scale * angular;
                }
            }
        }
        for (side, (rod, sign)) in rods.into_iter().zip([-1., 1.]).enumerate() {
            if let Some(rod) = rod {
                let plane = matches!(
                    objects[1 - side],
                    sensors::ContactObject::Geom(id) if model.geoms[id].shape == Shape::Plane
                );
                self.adjust_rod_contact(model, rod, contact, sign, plane, columns);
            }
        }
    }

    fn assemble_contact_input<const DETECT_ONLY: bool>(
        &mut self,
        model: &Model,
        input: ContactInput<'_>,
    ) {
        let mut input = input;
        for side in 0..2 {
            if let (Some(rod), sensors::ContactObject::FlexVertex(flex, vertex)) =
                (input.rods[side], input.objects[1 - side])
                && std::ptr::eq(rod.flex, flex)
                && flex.elements[2 * rod.element..2 * rod.element + 2].contains(&vertex)
            {
                input.rods[side] = None;
            }
        }
        if input.custom_excluded.is_none() {
            if let Some(capacity) = Self::arena_contact_capacity(model) {
                self.collision_contact_demand += 1;
                if self.contact_loads.len() >= capacity {
                    return;
                }
            }
            let overrides = &model.contacts.overrides;
            if overrides.enabled {
                input.parameters.softness = overrides.softness;
                input.parameters.friction = overrides.friction;
                input.friction_reference = overrides.softness.reference;
            }
            if input.self_collision {
                input.parameters.softness.margin = 0.;
            }
            input.parameters.friction = input.parameters.friction.map(|x| x.max(1e-5));
        }
        let ContactInput {
            custom_excluded,
            contact,
            speculative,
            sides,
            objects,
            parameters,
            tangent_hint,
            surface_velocity: (surface_linear, surface_angular),
            friction_reference,
            self_collision: _,
            passive_flex,
            rods,
        } = input;
        let (tangent, bitangent) =
            sensors::contact_tangents(contact.normal, tangent_hint, model.nativeccd_enabled);
        if DETECT_ONLY {
            self.begin_contact_load(model, &input, tangent);
            return;
        }
        let single_body_sides = objects.iter().all(|object| match object {
            sensors::ContactObject::Geom(_) => true,
            sensors::ContactObject::FlexVertex(flex, _) => {
                flex.grid.is_none() && flex.elasticity.rod_chain.is_none()
            }
            sensors::ContactObject::FlexElement(..) => false,
        });
        let twist_dofs = rods.into_iter().flatten().filter_map(|rod| {
            let chain = rod.flex.elasticity.rod_chain.as_ref()?;
            let (edge, _) = chain.elements[rod.element]?;
            chain.joints[edge].map(|joint| model.joints[joint].dof)
        });
        self.pending_contact_columns.clear();
        if single_body_sides && !uses_dense_jacobian(model) {
            // A shared ancestor moves both sides at the same contact point.
            let [first, second] = sides.map(|side| &model.bodies[side[0].0].ancestors);
            let shared = first.iter().zip(second).take_while(|(a, b)| a == b).count();
            self.pending_contact_columns
                .extend_from_slice(&first[shared..]);
            self.pending_contact_columns
                .extend_from_slice(&second[shared..]);
        } else {
            self.pending_contact_columns.extend(
                sides
                    .iter()
                    .flat_map(|side| side.iter().map(|&(body, _)| body))
                    .chain(rods.iter().flatten().flat_map(|rod| {
                        rod.flex.elements[2 * rod.element..2 * rod.element + 2]
                            .iter()
                            .map(|&vertex| rod.flex.vertices[vertex].0)
                    }))
                    .flat_map(|body| model.bodies[body].ancestors.iter().copied()),
            );
            self.pending_contact_columns.extend(twist_dofs.clone());
        }
        self.pending_contact_columns.sort_unstable();
        self.pending_contact_columns.dedup();
        #[cfg(test)]
        {
            let object_id = |object| match object {
                sensors::ContactObject::Geom(id) => id as f64,
                sensors::ContactObject::FlexVertex(_, _)
                | sensors::ContactObject::FlexElement(_, _) => -1.,
            };
            let object_name = |object| match object {
                sensors::ContactObject::Geom(id) => model.geoms[id].name.clone(),
                sensors::ContactObject::FlexVertex(_, _)
                | sensors::ContactObject::FlexElement(_, _) => String::new(),
            };
            self.generated_contact_geometry_trace.push([
                object_id(objects[0]),
                object_id(objects[1]),
                contact.point.x,
                contact.point.y,
                contact.point.z,
                contact.normal.x,
                contact.normal.y,
                contact.normal.z,
                contact.distance,
            ]);
            self.generated_contact_names_trace
                .push([object_name(objects[0]), object_name(objects[1])]);
        }
        if passive_flex {
            self.record_passive_contact_for_sleep(model, sides);
        }
        let record = self.begin_contact_load(model, &input, tangent);
        let bodies = sides
            .iter()
            .flat_map(|side| side.iter().map(|&(body, _)| body))
            .chain(rods.into_iter().flatten().flat_map(|rod| {
                rod.flex.elements[2 * rod.element..2 * rod.element + 2]
                    .iter()
                    .map(|&vertex| rod.flex.vertices[vertex].0)
            }));
        let first_weld = model.bodies[sides[0][0].0].weld;
        let has_dynamics = !(twist_dofs.clone().next().is_none()
            && (bodies
                .clone()
                .all(|body| model.bodies[body].weld == first_weld)
                || bodies
                    .clone()
                    .all(|body| model.bodies[body].ancestors.is_empty())));
        let softness = parameters.softness;
        let friction = parameters.friction;
        let in_gap = !speculative && contact.distance >= softness.margin;
        if model.constraints_enabled && model.contacts.enabled && (!has_dynamics || passive_flex) {
            self.contact_loads[record].excluded = true;
        }
        // Manually injected adhesion remains part of the reported contact
        // load even when the model has no authored adhesive geom or pair.
        let adhesion =
            if custom_excluded.is_some() && parameters.adhesion != 0. && !model.has_adhesion() {
                0.
            } else {
                parameters.adhesion
            };
        let excluded = custom_excluded == Some(true);
        let passive_enabled = model.springs_enabled || model.dampers_enabled;
        let adhesive_pull = has_dynamics
            && model.contacts.enabled
            && !passive_flex
            && passive_enabled
            && adhesion != 0.;
        let responds = has_dynamics
            && model.constraints_enabled
            && model.contacts.enabled
            && !excluded
            && if passive_flex {
                passive_enabled
            } else {
                !in_gap || parameters.adhesion != 0.
            };
        if !responds && !adhesive_pull {
            return;
        }
        // In sparse mode the contact rows are nonzero only on the pending
        // columns. When every row's value for a zero motion column is +0,
        // the dense rows are exactly +0 elsewhere, so only those columns are
        // computed and stored.
        let structural = !uses_dense_jacobian(model)
            && single_body_sides
            && !adhesive_pull
            && !passive_flex
            && rods.iter().all(Option::is_none)
            && {
                let zero = Vec3::zeros();
                let positive = |value: f64| value.to_bits() == 0;
                let normal_zero = mujoco_contact_projection(&zero, &contact.normal);
                let mut positive_zeros = positive(normal_zero);
                if parameters.dimension > 1 && !in_gap {
                    let friction = parameters.friction.map(|value| value.max(1e-5));
                    let directions = [tangent, bitangent, contact.normal, tangent, bitangent];
                    for axis in 0..parameters.dimension as usize - 1 {
                        if model.contacts.elliptic {
                            positive_zeros &=
                                positive(mujoco_contact_projection(&zero, &directions[axis]));
                        } else {
                            for sign in [1., -1.] {
                                positive_zeros &= positive(
                                    normal_zero
                                        + sign * friction[axis] * zero.dot(&directions[axis]),
                                );
                            }
                        }
                    }
                }
                positive_zeros
            };
        let mut field = std::mem::take(&mut self.field);
        self.contact_motion_columns(
            model,
            contact,
            sides,
            objects,
            rods,
            &mut field,
            !structural,
        );
        self.field = field;
        if structural {
            self.joint_row.fill(0.);
            for &dof in &self.pending_contact_columns {
                self.joint_row[dof] =
                    mujoco_contact_projection(&self.field[dof].0, &contact.normal);
            }
        } else {
            for (output, (column, _)) in self.joint_row.iter_mut().zip(&self.field) {
                *output = mujoco_contact_projection(column, &contact.normal);
            }
        }
        if adhesive_pull {
            for (dof, &normal) in self.joint_row.iter().enumerate() {
                self.prepared_adhesion[dof] -= adhesion * normal;
                self.adhesion_force[dof] -= adhesion * normal;
                self.physical_smooth_force[dof] -= adhesion * normal;
                self.passive[dof] -= adhesion * normal;
                self.smooth_force[dof] -= adhesion * normal;
            }
        }
        if !responds {
            return;
        }
        if passive_flex {
            let width = if uses_dense_jacobian(model) {
                model.nv
            } else {
                self.pending_contact_columns.len()
            };
            self.add_passive_flex_contact(model, sides, contact.distance, width);
            return;
        }
        self.contact_rows_structural = structural;
        let friction = friction.map(|value| value.max(1e-5));
        let weight = sides
            .iter()
            .flat_map(|side| side.iter())
            .map(|&(body, weight)| weight * self.body_inverse_weight0[body][0])
            .sum();
        let first_row = self.constraints.len();
        if !single_body_sides {
            self.weighted_contact_rows[usize::from(parameters.dimension > 3)]
                .get_or_insert(first_row);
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
                row.adhesion_reference = adhesion;
                row.acceleration += adhesion / row.inverse_regularizer;
            }
        } else {
            frame = Some(sensors::ContactFriction {
                coefficients: friction,
                pyramid: !model.contacts.elliptic,
            });
            let directions = [tangent, bitangent, contact.normal, tangent, bitangent];
            let mut surface_speed = [
                tangent.dot(&surface_linear),
                bitangent.dot(&surface_linear),
                contact.normal.dot(&surface_angular),
                0.,
                0.,
            ];
            // Upstream enables surface velocity in constraint rows only
            // when a compiled geom has nonzero surface velocity.
            if custom_excluded.is_some()
                && surface_speed != [0.; 5]
                && !model.has_surface_velocity()
            {
                surface_speed.fill(0.);
            }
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
                normal.adhesion_reference = adhesion;
                normal.acceleration += adhesion / normal.inverse_regularizer;
                let normal_regularizer = normal.regularizer;
                let tangent_regularizer = normal_regularizer / impedance_ratio;
                let mu = friction[0] * (tangent_regularizer / normal_regularizer).sqrt();
                normal.kind = ConstraintKind::EllipticContact { dimension, mu };
                let mut tangential_softness = softness;
                if friction_reference != [0.; 2]
                    && !Softness::reference_is_mixed(friction_reference)
                {
                    tangential_softness.reference = friction_reference;
                }
                for axis in 0..friction_count {
                    if structural {
                        for &dof in &self.pending_contact_columns {
                            let (linear, angular) = &self.field[dof];
                            self.joint_row[dof] = mujoco_contact_projection(
                                if axis < 2 { linear } else { angular },
                                &directions[axis],
                            );
                        }
                    } else {
                        for (output, (linear, angular)) in
                            self.joint_row.iter_mut().zip(&self.field)
                        {
                            *output = mujoco_contact_projection(
                                if axis < 2 { linear } else { angular },
                                &directions[axis],
                            );
                        }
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
                    let regularizer = tangent_regularizer * friction[0] * friction[0]
                        / (friction[axis] * friction[axis]);
                    row.inverse_regularizer = 1. / regularizer;
                    row.regularizer = regularizer;
                }
                self.contact_rows_structural = false;
                self.mark_constraint_trees(model, bodies, twist_dofs, first_row);
                self.finish_contact_load(record, first_row, parameters.adhesion, frame);
                return;
            }
            let mu2 = friction[0].powi(2);
            // MuJoCo scales the first pyramid row's regularizer and uses it for all edges.
            let pyramid_scale = 2. * mu2 / impedance_ratio;
            let mut diagonal = (!model.exact_constraint_diagonal).then_some(weight * (1. + mu2));
            let approximate_weight = diagonal;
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
                    if structural {
                        for &dof in &self.pending_contact_columns {
                            let (linear, angular) = &self.field[dof];
                            let column = if axis < 2 { linear } else { angular };
                            self.joint_row[dof] = self.auxiliary_row[dof]
                                + sign * coefficient * column.dot(&direction);
                        }
                    } else {
                        for ((output, normal), (linear, angular)) in self
                            .joint_row
                            .iter_mut()
                            .zip(&self.auxiliary_row)
                            .zip(&self.field)
                        {
                            let column = if axis < 2 { linear } else { angular };
                            *output = normal + sign * coefficient * column.dot(&direction);
                        }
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
                        row.approximate_weight = approximate_weight;
                        row.adhesion_reference = edge_adhesion;
                        row.acceleration += edge_adhesion / row.inverse_regularizer;
                    }
                }
            }
        }
        self.contact_rows_structural = false;
        self.mark_constraint_trees(model, bodies, twist_dofs, first_row);
        self.finish_contact_load(record, first_row, parameters.adhesion, frame);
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

    fn add_joint_friction_rows(&mut self, model: &Model) {
        if !model.friction_loss_enabled {
            return;
        }
        for joint in &model.joints {
            for dof in joint.dofs() {
                if self.sleep.as_ref().is_some_and(|s| s.dof_asleep(dof)) {
                    continue;
                }
                let parameters = model.dofs[dof];
                if parameters.friction_loss == 0. {
                    continue;
                }
                self.joint_row.fill(0.);
                self.joint_row[dof] = 1.;
                let start = self.constraints.len();
                self.add_position_row(
                    parameters.friction,
                    0.,
                    model,
                    ConstraintKind::FrictionLoss(parameters.friction_loss),
                    Some(self.inverse_weight0[dof]),
                );
                self.mark_rows(start, crate::ConstraintSource::DofFriction(dof));
            }
        }
    }

    fn add_joint_limit_rows(&mut self, model: &Model) {
        for (id, joint) in model.joints.iter().enumerate() {
            let Some([lo, hi]) = joint.range.filter(|_| model.limits_enabled) else {
                continue;
            };
            if self.sleep.as_ref().is_some_and(|s| s.dof_asleep(joint.dof)) {
                continue;
            }
            let q = joint.qpos;
            if matches!(joint.kind, JointKind::Ball) {
                let rotation = read_quaternion(&self.qpos[q..q + 4]);
                let angular_displacement = quaternion_displacement(rotation.quaternion());
                let angle = angular_displacement.norm();
                let distance = hi.max(lo) - angle;
                if distance < joint.softness.margin {
                    let axis = if angle < 1e-15 {
                        Vec3::x()
                    } else {
                        angular_displacement * (1. / angle)
                    };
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
        let position = distance - softness.margin;
        let columns =
            if matches!(model.joints[joint].kind, JointKind::Ball) && !uses_dense_jacobian(model) {
                model.joints[joint].dofs().collect()
            } else {
                Vec::new()
            };
        self.add_position_row_with_columns(
            softness,
            position,
            model,
            ConstraintKind::Limit,
            Some(self.inverse_weight0[dof]),
            Self::position_impedance(softness, position),
            0.,
            columns,
        );
        if self.constraints.len() > index {
            self.mark_rows(index, crate::ConstraintSource::JointLimit(joint));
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
        let mid = mid.clamp(0.0001, 0.9999);
        if low == high || width <= 1e-15 {
            return 0.5 * (low + high);
        }
        let mut fraction = position / width;
        if fraction < 0. {
            fraction = -fraction;
        }
        if fraction >= 1. || fraction <= 0. {
            return if fraction >= 1. { high } else { low };
        }
        let curve = if power == 1. {
            fraction
        } else if fraction <= mid {
            (1. / Self::upstream_power(mid, power - 1.)) * Self::upstream_power(fraction, power)
        } else {
            1. - (1. / Self::upstream_power(1. - mid, power - 1.))
                * Self::upstream_power(1. - fraction, power)
        };
        low + curve * (high - low)
    }

    fn upstream_power(base: f64, exponent: f64) -> f64 {
        if exponent == 1. {
            base
        } else if exponent == 2. {
            base * base
        } else {
            base.powf(exponent)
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
        let columns = if kind.is_contact() {
            self.pending_contact_columns.clone()
        } else {
            Vec::new()
        };
        self.add_position_row_with_columns(
            softness,
            position,
            model,
            kind,
            inverse_weight,
            impedance,
            surface_velocity,
            columns,
        )
    }

    fn add_position_row_with_columns(
        &mut self,
        softness: Softness,
        position: f64,
        model: &Model,
        kind: ConstraintKind,
        inverse_weight: Option<f64>,
        impedance: f64,
        surface_velocity: f64,
        columns: Vec<usize>,
    ) -> Option<&mut Constraint> {
        // Sparse rows without structural columns: find the nonzero entries
        // once for the zero test, the velocity and storage.
        let unstructured = !kind.is_contact() && columns.is_empty();
        let mut support = std::mem::take(&mut self.joint_row_support);
        support.clear();
        let sparse_support = unstructured && !uses_dense_jacobian(model);
        if sparse_support {
            push_nonzero_bit_columns(&self.joint_row, &mut support);
        }
        if unstructured {
            if uses_dense_jacobian(model) {
                if self.joint_row.iter().all(|&value| value == 0.) {
                    // Dense counting reserves the row before testing whether its Jacobian is zero.
                    self.dense_skipped_rows += 1;
                    self.joint_row_support = support;
                    return None;
                }
            } else if support
                .iter()
                .all(|&column| self.joint_row[column].abs() < 1e-14)
            {
                self.joint_row_support = support;
                return None;
            }
        }
        let constraint = self.position_constraint(
            softness,
            position,
            model,
            kind,
            inverse_weight,
            impedance,
            surface_velocity,
            &columns,
            sparse_support.then_some(support.as_slice()),
        );
        let row = self.constraints.len();
        self.constraints.push(constraint);
        if !kind.is_contact() && !columns.is_empty() {
            self.mark_constraint_trees(model, std::iter::empty(), columns.iter().copied(), row);
        }
        if self.contact_rows_structural && kind.is_contact() && !columns.is_empty() {
            self.jacobian.push_columns(&self.joint_row, &columns);
        } else if sparse_support {
            self.jacobian.push_columns(&self.joint_row, &support);
        } else {
            self.jacobian.push(&self.joint_row);
        }
        self.joint_row_support = support;
        self.constraint_structural_columns.push(columns);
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
        columns: &[usize],
        support: Option<&[usize]>,
    ) -> Constraint {
        let pyramid = matches!(kind, ConstraintKind::ContactPyramid(_));
        let elliptic_friction = matches!(kind, ConstraintKind::EllipticFriction(_));
        let dense_jacobian = uses_dense_jacobian(model);
        let velocity = if dense_jacobian {
            mujoco_dot(&self.joint_row, &self.qvel) + surface_velocity
        } else {
            let velocity = if kind.is_contact() || !columns.is_empty() {
                mujoco_sparse_dot(columns.iter().copied(), &self.joint_row, &self.qvel)
            } else if let Some(support) = support {
                // The same nonzero columns, in the same order, as the scan below.
                let columns = support
                    .iter()
                    .copied()
                    .filter(|&column| self.joint_row[column] != 0.);
                mujoco_sparse_dot(columns, &self.joint_row, &self.qvel)
            } else {
                let columns = self
                    .joint_row
                    .iter()
                    .enumerate()
                    .filter_map(|(index, &value)| (value != 0.).then_some(index));
                mujoco_sparse_dot(columns, &self.joint_row, &self.qvel)
            };
            velocity + surface_velocity
        };
        let high = softness.impedance[1].clamp(0.0001, 0.9999);
        let [mut tau, ratio] = softness.effective_reference();
        let discrete = model.integrator == Integrator::Discrete;
        let dt = if discrete { model.timestep } else { 0. };
        let (mut stiffness, mut damping) = if tau > 0. {
            if model.reference_safety && !discrete {
                tau = tau.max(2. * model.timestep);
            }
            (
                1. / (high * high * tau * tau * ratio * ratio).max(1e-15),
                2. / (high * tau).max(1e-15),
            )
        } else {
            (-tau / (high * high), -ratio / high)
        };
        if elliptic_friction || matches!(kind, ConstraintKind::FrictionLoss(_)) {
            stiffness = 0.;
        }
        // Keep stiffness and impedance separate through reference safety and
        // `aref`, matching mj_referenceConstraint's discrete operation order.
        let excess = dt * dt * stiffness * impedance;
        if model.reference_safety
            && tau > 0.
            && excess > 1.
            && (kind.is_contact() || matches!(kind, ConstraintKind::Limit))
        {
            stiffness = 1. / (dt * dt * impedance);
            let fmax = 0.9999 * (1. - impedance) / (impedance * (1. - 0.9999)).max(1e-15);
            damping = (damping / excess.sqrt()).min((fmax - 2.).max(0.) / dt);
        }
        let implicit_factor = 1. + dt * damping + dt * dt * stiffness * impedance;
        let reference_scale = 1. / implicit_factor;
        let aref = (-damping * velocity - stiffness * impedance * (position + dt * velocity))
            / implicit_factor;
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
            // mj_makeImpedance divides R by the implicit factor directly.
            // Multiplying by the separately rounded reference scale changes
            // the contact regularizer by an ULP on sensitive discrete solves.
            regularizer = (regularizer / implicit_factor).max(minimum);
        }
        if let ConstraintKind::ContactPyramid(scale) = kind {
            regularizer *= scale;
        }
        Constraint {
            acceleration: aref,
            inverse_regularizer: 1. / regularizer,
            regularizer,
            reference_scale,
            position_gain: -stiffness * impedance / implicit_factor,
            velocity_gain: (-damping - stiffness * impedance * dt) / implicit_factor,
            surface_velocity,
            spatial_bias: None,
            approximate_weight: inverse_weight,
            adhesion_reference: 0.,
            position,
            velocity,
            reference_velocity: velocity,
            impedance,
            source: crate::ConstraintSource::Internal,
            #[cfg(test)]
            contact_id: None,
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
            let squared = entry * entry;
            bare += squared / self.mass[(i, i)].max(1e-15);
            effective += squared / self.discrete_diagonal[i].max(1e-15);
        }
        if bare > 1e-15 {
            // Upstream first forms the diagonal-class metric ratio, then
            // scales diagApprox by that ratio in mj_regularizeConstraint.
            weight * (effective / bare)
        } else {
            weight
        }
    }

    fn exact_inverse_weight(&mut self) -> f64 {
        // The squared norm of L^-1 Jᵀ equals J M^-1 Jᵀ for M = LLᵀ.
        self.candidate.copy_from_slice(&self.joint_row);
        self.inertia_factor
            .forward(&self.factor, &mut self.candidate);
        dot(&self.candidate, &self.candidate)
    }

    pub(crate) fn factor_m(&mut self) -> Result<(), String> {
        self.factor.copy_from(&self.mass);
        let pattern = self
            .mass_pattern_exact
            .then_some(self.mass_pattern.as_slice());
        if let Some(id) = self.inertia_factor.factor_mass_with_pattern(
            &mut self.factor,
            &self.mass,
            true,
            pattern,
        )? {
            self.record_warning(crate::WarningKind::Inertia, id as i32);
        }
        Ok(())
    }

    fn factor_forward_metric(&mut self, model: &Model) -> Result<(), String> {
        if let Some(mut metric) = self.discrete_metric.take() {
            self.discrete_smooth_shift = None;
            self.factor.copy_from(&self.mass);
            self.build_discrete_metric(model, &mut metric);
            self.discrete_metric = Some(metric);
            self.inertia_factor.factor(&mut self.factor)?;
            Ok(())
        } else {
            self.factor_m()
        }
    }

    /// Compute the unconstrained acceleration from the prepared dynamics.
    pub(crate) fn fwd_acceleration(&mut self, model: &Model) -> Result<(), String> {
        if self.qvel.is_empty() {
            return Ok(());
        }
        self.assemble_smooth_force(model);
        // Before a position pass MuJoCo has no mass factor to apply. The
        // smooth force is still available, with zero smooth acceleration.
        if !self.mass_factor_ready {
            self.smooth_acceleration.fill(0.);
            return Ok(());
        }
        if !self.discrete_position_metric_ready {
            let solution = self.solve_mass(model, &self.smooth_force, false, None);
            self.solve_smooth(model, None, Some(&solution))?;
            return Ok(());
        }
        // The effective backbone is first factored during the solve. Flex
        // blocks can have independent position-stage factors.
        if !self.discrete_backbone_factored
            && self.discrete_backbone_reserved
            && model.flexes.iter().all(|flex| !flex.elasticity.is_active())
        {
            self.smooth_acceleration.fill(0.);
            return Ok(());
        }
        if let Some(shift) = &self.discrete_smooth_shift {
            for (force, correction) in self.smooth_force.iter_mut().zip(shift) {
                *force += correction;
            }
        } else {
            self.factor_forward_metric(model)?;
            self.apply_prepared_flex_contact_metric(model);
            if !self.discrete_velocity_prepared {
                self.smooth_force
                    .copy_from_slice(&self.physical_smooth_force);
            }
            self.cache_discrete_smooth_shift();
        }
        if let Some(mut metric) = self.discrete_metric.take() {
            if !self.discrete_backbone_factored
                && self.discrete_backbone_reserved
                && let Some(acceleration) = self.solve_startup_flex_blocks(&metric)
            {
                self.discrete_metric = Some(metric);
                self.solve_smooth(model, None, Some(&acceleration))?;
                return Ok(());
            }
            let pattern_exact = std::mem::replace(&mut self.mass_pattern_exact, false);
            std::mem::swap(&mut self.mass, &mut metric);
            let result = self.solve_smooth(model, Some(&metric), None);
            std::mem::swap(&mut self.mass, &mut metric);
            self.mass_pattern_exact = pattern_exact;
            self.discrete_metric = Some(metric);
            result?;
        } else {
            self.solve_smooth(model, None, None)?;
        }
        Ok(())
    }

    pub(crate) fn fwd_constraint(&mut self, model: &Model) -> Result<(), String> {
        let smooth = self.smooth_acceleration.clone();
        self.dual_force.clear();
        let result = if self.discrete_position_metric_ready
            && self.constraints.first().is_some_and(|row| row.inverse_regularizer == 0.)
        {
            // Position-stage rows carry no weight until discrete regularization.
            self.dual_force.resize(self.constraints.len(), 0.);
            if model.solver == Solver::ConjugateGradient
                && self.discrete_backbone_reserved
                && !self.discrete_backbone_factored
                && model.flexes.iter().all(|flex| !flex.elasticity.is_active())
            {
                // A position-stage backbone has storage but no numerical
                // preconditioner. CG cannot take its first search step.
                self.solve_discrete_rows(model, false, Some(&smooth))?;
                self.qacc.copy_from_slice(&self.acceleration);
                return Ok(());
            }
            self.smooth_force.copy_from_slice(&self.physical_smooth_force);
            if let Some(shift) = &self.discrete_smooth_shift {
                for (force, correction) in self.smooth_force.iter_mut().zip(shift) {
                    *force += correction;
                }
            } else {
                self.factor_forward_metric(model)?;
                self.apply_prepared_flex_contact_metric(model);
                if !self.discrete_velocity_prepared {
                    self.smooth_force.copy_from_slice(&self.physical_smooth_force);
                }
                self.cache_discrete_smooth_shift();
            }
            let result = self.solve_discrete_rows(model, false, None);
            self.smooth_acceleration.copy_from_slice(&smooth);
            result
        } else if self.discrete_position_metric_ready {
            self.solve_discrete_rows(model, true, Some(&smooth))
        } else {
            self.solve_rows(model, None, true, Some(&smooth))
        };
        result?;
        self.qacc.copy_from_slice(&self.acceleration);
        Ok(())
    }

    fn cache_discrete_smooth_shift(&mut self) {
        let shift = self.discrete_smooth_shift.get_or_insert_with(Vec::new);
        shift.clear();
        shift.extend(
            self.smooth_force
                .iter()
                .zip(&self.physical_smooth_force)
                .map(|(effective, physical)| effective - physical),
        );
    }

    fn solve_acceleration(
        &mut self,
        model: &Model,
        actuator_callback: &mut Option<&mut UserActuatorCallback>,
        rebuild_rows: bool,
    ) -> Result<(), String> {
        self.solver_stats.clear();
        let n = self.qvel.len();
        #[cfg(test)]
        {
            self.constraint_force_trace.clear();
            self.solver_iterations_trace.clear();
            self.solver_improvement_trace.clear();
            self.newton_gradient_trace.clear();
            self.newton_momentum_trace.clear();
            self.newton_smooth_force_trace.clear();
            self.newton_constraint_gradient_trace.clear();
            self.newton_row_gradient_trace.clear();
            self.newton_row_indices_trace.clear();
            self.newton_row_residual_trace.clear();
            self.newton_direction_trace.clear();
            self.newton_dof_trace.clear();
            self.newton_factor_trace.clear();
        }
        if n == 0 {
            if rebuild_rows {
                self.contact_rows(model)?;
            }
            return Ok(());
        }
        loop {
            #[cfg(test)]
            let phase_started = std::time::Instant::now();
            self.factor_forward_metric(model)?;
            #[cfg(test)]
            if std::env::var_os("MUJOCO_PARITY_PROFILE_RUST_STEP").is_some() {
                println!(
                    "PARITY_PROFILE_RUST_SOLVE\tmetric_factor\t{:.6}",
                    phase_started.elapsed().as_secs_f64()
                );
            }
            #[cfg(test)]
            let phase_started = std::time::Instant::now();
            if !rebuild_rows {
                if self.discrete_metric.is_some() {
                    self.apply_prepared_flex_contact_metric(model);
                    self.refresh_discrete_constraint_references(model);
                }
                break;
            }
            if !self.contact_rows(model)? {
                break;
            }
            #[cfg(test)]
            if std::env::var_os("MUJOCO_PARITY_PROFILE_RUST_STEP").is_some() {
                println!(
                    "PARITY_PROFILE_RUST_SOLVE\tcontact_rows\t{:.6}",
                    phase_started.elapsed().as_secs_f64()
                );
            }
            #[cfg(test)]
            let phase_started = std::time::Instant::now();
            self.prepare_smooth_dynamics(model);
            self.finish_smooth_dynamics(model, actuator_callback);
            #[cfg(test)]
            if std::env::var_os("MUJOCO_PARITY_PROFILE_RUST_STEP").is_some() {
                println!(
                    "PARITY_PROFILE_RUST_SOLVE\tsmooth_dynamics\t{:.6}",
                    phase_started.elapsed().as_secs_f64()
                );
            }
        }
        if self.discrete_metric.is_some() {
            self.check_deferred_projection(model, true)?;
            self.cache_discrete_smooth_shift();
            self.discrete_backbone_factored = true;
            #[cfg(test)]
            let phase_started = std::time::Instant::now();
            let result = self.solve_discrete_rows(model, !model.has_ipc_sheet(), None);
            #[cfg(test)]
            if std::env::var_os("MUJOCO_PARITY_PROFILE_RUST_STEP").is_some() {
                println!(
                    "PARITY_PROFILE_RUST_SOLVE\tdiscrete_rows\t{:.6}",
                    phase_started.elapsed().as_secs_f64()
                );
            }
            return result;
        }
        self.solve_rows(model, None, true, None)
    }

    fn solve_discrete_rows(
        &mut self,
        model: &Model,
        constrained: bool,
        smooth: Option<&[f64]>,
    ) -> Result<(), String> {
        if let Some(mut metric) = self.discrete_metric.take() {
            // The row solver uses the effective inertia. Restore the physical
            // mass matrix afterward, including on a failed factorization.
            let pattern_exact = std::mem::replace(&mut self.mass_pattern_exact, false);
            std::mem::swap(&mut self.mass, &mut metric);
            let result = self.solve_rows(model, Some(&metric), constrained, smooth);
            if result.is_ok() && constrained {
                for (dof, acceleration) in
                    self.free_body_accelerations(model, &self.mass, &self.smooth_force)
                {
                    self.acceleration[dof..dof + 6].copy_from_slice(acceleration.as_slice());
                }
            }
            std::mem::swap(&mut self.mass, &mut metric);
            self.mass_pattern_exact = pattern_exact;
            self.discrete_metric = Some(metric);
            return result;
        }
        Ok(())
    }

    fn solve_smooth(
        &mut self,
        model: &Model,
        bare_mass: Option<&DMatrix<f64>>,
        smooth: Option<&[f64]>,
    ) -> Result<bool, String> {
        let mut mass_indexed = false;
        if let Some(smooth) = smooth {
            self.acceleration.copy_from_slice(smooth);
        } else if let Some(physical_mass) = bare_mass {
            if !self.sheet_metric_checked {
                self.sheet_metric = sheet_metric::SheetMetricPattern::new(model);
                self.sheet_metric_checked = true;
            }
            // The smooth solve uses the authored tolerance even with Newton
            // when flex terms require a preconditioned effective-metric solve.
            let flex_backbone_diagonal = model.uses_interpolated_stretch()
                || model.flexes.iter().any(|flex| {
                    flex.info.dimension == 3
                        && flex.grid.is_none()
                        && flex.has_elasticity()
                        && (model.springs_enabled
                            || (model.dampers_enabled && flex.elasticity.damping > 0.))
                });
            if self
                .sheet_metric
                .as_ref()
                .is_some_and(|pattern| pattern.covers(&self.discrete_coupled_dofs))
                || flex_backbone_diagonal
                || (model.solver != Solver::ProjectedGaussSeidel
                    && self.has_discrete_cg_couplings(model))
            {
                self.index_primal_mass(Some(physical_mass));
                mass_indexed = true;
                self.solve_effective_pcg(
                    model,
                    physical_mass,
                    self.smooth_force.clone(),
                    flex_backbone_diagonal,
                )?;
            } else {
                self.acceleration.copy_from_slice(&self.smooth_force);
                if model.flexes.is_empty() {
                    // Ordinary rigid-body forward dynamics uses MuJoCo's
                    // tree-structured sparse LDLᵀ solve for M. Reuse the
                    // Rust mj_factorM / mj_solveM port; the effective-metric
                    // flex path has its own factorization below.
                    let (row_adr, row_columns, factor, inverse_diagonal) =
                        reference_ldlt(&self.mass, model);
                    reference_solve_ldlt(
                        &row_adr,
                        &row_columns,
                        &factor,
                        &inverse_diagonal,
                        &mut self.acceleration,
                    );
                } else {
                    self.factor.copy_from(&self.mass);
                    self.inertia_factor.factor(&mut self.factor)?;
                    self.inertia_factor
                        .solve(&self.factor, &mut self.acceleration);
                }
            }
        } else {
            self.acceleration.copy_from_slice(&self.smooth_force);
            self.inertia_factor
                .solve(&self.factor, &mut self.acceleration);
        }
        if let Some(sleep) = &mut self.sleep {
            // Native forward dynamics leaves the smooth acceleration of sleeping DOFs cached.
            sleep.cache_awake_accelerations(&self.acceleration);
            sleep.restore_sleeping_accelerations(&mut self.acceleration);
        }
        self.smooth_acceleration.copy_from_slice(&self.acceleration);
        if let Some(ipc) = &mut self.ipc {
            ipc.smooth_acceleration.copy_from_slice(&self.acceleration);
        }
        Ok(mass_indexed)
    }

    fn solve_rows(
        &mut self,
        model: &Model,
        bare_mass: Option<&DMatrix<f64>>,
        constrained: bool,
        smooth: Option<&[f64]>,
    ) -> Result<(), String> {
        self.solve_rows_inner(model, bare_mass, constrained, smooth)?;
        self.refresh_constraint_force();
        Ok(())
    }

    fn solve_rows_inner(
        &mut self,
        model: &Model,
        bare_mass: Option<&DMatrix<f64>>,
        constrained: bool,
        smooth: Option<&[f64]>,
    ) -> Result<(), String> {
        self.solver_stats.clear();
        let n = self.qvel.len();
        let mass_indexed = self.solve_smooth(model, bare_mass, smooth)?;
        if !constrained || self.constraints.is_empty() {
            return Ok(());
        }
        if model.solver == Solver::ProjectedGaussSeidel {
            return self.solve_pgs(model, bare_mass);
        }
        if !mass_indexed {
            self.index_primal_mass(bare_mass);
        }
        self.index_primal_constraints();
        self.index_primal_simple_dofs(model);
        let smooth = (model.noslip_iterations > 0).then(|| self.acceleration.clone());
        let smooth_acceleration = self.acceleration.clone();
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
                    let momentum = self.mass_columns[i]
                        .iter()
                        .map(|&j| self.mass[(i, j)] * self.candidate[j])
                        .sum::<f64>();
                    0.5 * self.candidate[i] * momentum
                })
                .sum::<f64>();
            use_warmstart = inertia_cost + self.constraint_cost(&self.warmstart)
                <= self.constraint_cost(&self.acceleration);
        }
        let islands = self.solver_constraint_islands(model);
        #[cfg(test)]
        if std::env::var_os("MUJOCO_PARITY_TRACE_ISLANDS").is_some() {
            for (index, island) in islands.iter().enumerate() {
                println!(
                    "PARITY_RUST_ISLAND\t{index}\tdofs={} {:?}..{:?}\trows={} {:?}",
                    island.dofs.len(),
                    island.dofs.first(),
                    island.dofs.last(),
                    island.rows.len(),
                    island.rows
                );
            }
        }
        let unconstrained_dofs = if use_warmstart && model.ipc && model.islands_enabled {
            let mut unconstrained = vec![true; n];
            for island in self.connected_constraint_islands(model) {
                for dof in island.dofs {
                    unconstrained[dof] = false;
                }
            }
            Some(unconstrained)
        } else {
            None
        };
        let discrete_cg_factor = if model.solver == Solver::ConjugateGradient
            && model.iterations > 0
            && !islands.is_empty()
        {
            bare_mass
                .map(|physical_mass| self.factor_discrete_cg_preconditioner(model, physical_mass))
        } else {
            None
        };
        let physical_cg_factor = if model.solver == Solver::ConjugateGradient
            && model.iterations > 0
            && !islands.is_empty()
            && bare_mass.is_none()
        {
            Some(reference_ldlt(&self.mass, model))
        } else {
            None
        };
        for island in islands {
            // One extra slot marks islands outside the recording limit.
            if self.solver_stats.len() <= 20 {
                let nonzeros = if uses_dense_jacobian(model) {
                    island.rows.len() * island.dofs.len()
                } else {
                    island
                        .rows
                        .iter()
                        .map(|&id| self.constraint_columns[id].len())
                        .sum()
                };
                self.solver_stats.push(crate::SolverStats {
                    nonzeros,
                    ..Default::default()
                });
            }
            if island.rows.is_empty() {
                // MuJoCo skips the primal solver for a flex-coupled island
                // without constraints and retains its already computed
                // effective-metric smooth acceleration.
                #[cfg(test)]
                {
                    self.solver_iterations_trace.push(0);
                    self.solver_improvement_trace.push(Vec::new());
                }
                for &dof in &island.dofs {
                    self.acceleration[dof] = smooth_acceleration[dof];
                }
                continue;
            }
            for (index, &dof) in island.dofs.iter().enumerate() {
                self.island_indices[dof] = index;
            }
            {
                let dofs = &island.dofs;
                let indices = &self.island_indices;
                self.island_jacobian.build(
                    &island.rows,
                    dofs.len(),
                    |dof| island_index(dofs, indices, dof),
                    &self.constraint_columns,
                    &self.jacobian,
                );
            }
            if use_warmstart {
                for &dof in &island.dofs {
                    self.acceleration[dof] = if unconstrained_dofs
                        .as_ref()
                        .is_some_and(|unconstrained| unconstrained[dof])
                    {
                        smooth_acceleration[dof]
                    } else {
                        self.warmstart[dof]
                    };
                }
            }
            match model.solver {
                Solver::ConjugateGradient => self.solve_cg(
                    model,
                    &island,
                    bare_mass,
                    physical_cg_factor.as_ref(),
                    discrete_cg_factor.as_ref(),
                )?,
                Solver::Newton => self.solve_newton(model, &island, bare_mass)?,
                Solver::ProjectedGaussSeidel => unreachable!("dual solver dispatched above"),
            }
        }
        if let Some(smooth) = smooth {
            self.solve_noslip(model, bare_mass, &smooth)?;
        } else {
            self.store_primal_forces();
        }
        #[cfg(test)]
        {
            if model.noslip_iterations == 0 {
                self.generalized_constraint_force_trace.fill(0.);
                for (row, &force) in self.jacobian.dense().chunks_exact(n).zip(&self.dual_force) {
                    for (joint_force, &entry) in
                        self.generalized_constraint_force_trace.iter_mut().zip(row)
                    {
                        *joint_force += entry * force;
                    }
                }
            }
            self.constraint_force_trace
                .resize(self.constraints.len(), 0.);
            self.constraint_force_trace
                .copy_from_slice(&self.dual_force);
        }
        Ok(())
    }

    fn index_primal_mass(&mut self, physical_mass: Option<&DMatrix<f64>>) {
        // Visit nonzero columns in order to preserve the reduction order.
        let n = self.qvel.len();
        self.mass_columns.resize_with(n, Vec::new);
        for row in &mut self.mass_columns {
            row.clear();
        }
        if physical_mass.is_none() && self.mass_pattern_exact && self.mass_pattern.len() == n {
            // Every nonzero lies in the tree pattern: visit only those
            // entries, in the same ascending column order.
            for (row, columns) in self.mass_columns.iter_mut().enumerate() {
                columns.extend(
                    self.mass_pattern[row]
                        .iter()
                        .copied()
                        .filter(|&column| self.mass[(row, column)] != 0.),
                );
            }
        } else {
            // Column-major storage: visit columns in order, rows within each.
            let rows = self.mass.nrows();
            for (column, values) in self.mass.as_slice().chunks_exact(rows.max(1)).enumerate() {
                for (row, &value) in values.iter().enumerate() {
                    if value != 0. {
                        self.mass_columns[row].push(column);
                    }
                }
            }
        }
        self.primal_physical_mass_columns.clear();
        self.primal_effective_delta_columns.clear();
        if let Some(physical_mass) = physical_mass {
            let has_grid_metric = !self.discrete_grid_metric.is_empty();
            let effective_mass = if has_grid_metric {
                self.discrete_metric_without_grid.as_ref().unwrap()
            } else {
                &self.mass
            };
            self.primal_physical_mass_columns.resize_with(n, Vec::new);
            self.primal_effective_delta_columns.resize_with(n, Vec::new);
            for row in 0..n {
                let physical_columns = &mut self.primal_physical_mass_columns[row];
                physical_columns.clear();
                physical_columns
                    .extend((0..row).filter(|&column| physical_mass[(row, column)] != 0.));
                let delta_columns = &mut self.primal_effective_delta_columns[row];
                delta_columns.clear();
                delta_columns.extend((0..n).filter(|&column| {
                    effective_mass[(row, column)] != physical_mass[(row, column)]
                }));
            }
        }
    }

    fn index_primal_constraints(&mut self) {
        self.constraint_columns
            .resize_with(self.constraints.len(), Vec::new);
        let rows = self.jacobian.rows();
        for (row, (columns, structural)) in self
            .constraint_columns
            .iter_mut()
            .zip(&self.constraint_structural_columns)
            .enumerate()
            .take(rows)
        {
            columns.clear();
            self.jacobian.push_nonzero_columns(row, columns);
            columns.extend_from_slice(structural);
            columns.sort_unstable();
            columns.dedup();
        }
    }

    fn primal_mass_product(
        &self,
        vector: &[f64],
        physical_mass: Option<&DMatrix<f64>>,
    ) -> Vec<f64> {
        let n = self.qvel.len();
        if let Some(physical_mass) = physical_mass {
            let has_grid_metric = !self.discrete_grid_metric.is_empty();
            let effective_mass = if has_grid_metric {
                self.discrete_metric_without_grid.as_ref().unwrap()
            } else {
                &self.mass
            };
            let mut product = self.effective_metric_product(
                effective_mass,
                physical_mass,
                &self.primal_physical_mass_columns,
                &self.primal_effective_delta_columns,
                vector,
            );
            if let Some(rows) = self.discrete_simple_grid_rows.as_deref() {
                self.add_simple_grid_metric_product(rows, vector, &mut product);
            } else if has_grid_metric {
                self.add_grid_metric_product(vector, &mut product);
            }
            #[cfg(test)]
            if n > 432 && std::env::var_os("MUJOCO_PARITY_TRACE_CG_VECTOR").is_some() {
                println!("PARITY_RUST_MV_FINAL\trow=432\ttotal={:.17e}", product[432]);
            }
            return product;
        }
        let mut product = vec![0.; n];
        // Mirror MuJoCo's symmetric sparse multiply. It seeds each result from
        // the diagonal, then visits lower-triangle entries in descending column
        // order. Keep that reduction order: the CG solve is sensitive to the
        // last few bits of this product on stiff models.
        for row in 0..n {
            product[row] = self.mass[(row, row)] * vector[row];
            for &column in self.mass_columns[row].iter().rev() {
                if column < row {
                    let value = self.mass[(row, column)];
                    product[row] += value * vector[column];
                    product[column] += value * vector[row];
                }
            }
        }
        product
    }

    /// Refresh `primal_momentum` (M qacc) for the island's DOFs only.
    ///
    /// The solver reads momentum only at island DOFs, and recomputing all nv
    /// entries per island made scenes with many small islands quadratic.
    /// When no island row couples to a DOF outside the island and the DOFs
    /// are ascending, this visits the same entries in the same order as
    /// `primal_mass_product`, so the island entries are bitwise identical.
    /// Returns false without writing anything when that does not hold.
    fn island_primal_momentum(&mut self, dofs: &[usize]) -> bool {
        let closed = dofs.is_sorted()
            && dofs.iter().all(|&row| {
                self.mass_columns[row]
                    .iter()
                    .all(|&column| island_index(dofs, &self.island_indices, column).is_some())
            });
        if !closed || self.primal_momentum.len() != self.qvel.len() {
            return false;
        }
        for &row in dofs {
            self.primal_momentum[row] = self.mass[(row, row)] * self.acceleration[row];
            for &column in self.mass_columns[row].iter().rev() {
                if column < row {
                    let value = self.mass[(row, column)];
                    self.primal_momentum[row] += value * self.acceleration[column];
                    self.primal_momentum[column] += value * self.acceleration[row];
                }
            }
        }
        true
    }

    fn solve_newton(
        &mut self,
        model: &Model,
        island: &islands::Island,
        bare_mass: Option<&DMatrix<f64>>,
    ) -> Result<(), String> {
        self.primal_cache_valid = false;
        let dofs = &island.dofs;
        let n = dofs.len();
        let dense = uses_dense_jacobian(model);
        let structural_pattern = (!dense).then(|| self.primal_hessian_pattern(island));
        // The effective metric determines curvature; convergence is scaled
        // by the physical mass trace even during discrete integration.
        let mass = bare_mass.unwrap_or(&self.mass);
        let trace = dofs.iter().map(|&i| mass[(i, i)]).sum::<f64>();
        let scale = 1. / trace.max(1e-15);
        let mut dense_base: Option<DMatrix<f64>> = None;
        let mut newton_base_factor: Option<inertia_factor::InertiaFactor> = None;
        let mut newton_base_hessian: Option<DMatrix<f64>> = None;
        let mut previous_hessian_diagonal: Vec<f64> = Vec::new();
        #[cfg(test)]
        let mut iterations = 0;
        #[cfg(test)]
        let mut improvement_trace = Vec::new();
        for iteration in 0..model.iterations {
            self.prepare_primal(island, true, bare_mass, Some(iteration), dense);
            if !dense {
                if let Some(base_hessian) = &mut newton_base_hessian {
                    for (k, &row_id) in island.rows.iter().enumerate() {
                        let delta =
                            self.prepared_hessian_diagonal[row_id] - previous_hessian_diagonal[k];
                        if delta == 0. {
                            continue;
                        }
                        let columns = self.island_jacobian.row_columns(k);
                        let values = self.island_jacobian.row_values(k);
                        for (a, (&row_index, &row_value)) in columns.iter().zip(values).enumerate()
                        {
                            let scaled = delta * row_value;
                            if scaled == 0. {
                                continue;
                            }
                            for (&column_index, &column_value) in
                                columns[..=a].iter().zip(&values[..=a])
                            {
                                base_hessian[(row_index, column_index)] += scaled * column_value;
                            }
                        }
                    }
                    self.factor.view_mut((0, 0), (n, n)).copy_from(base_hessian);
                } else {
                    // Only the leading island block is live; copying all nv x nv
                    // entries made every one-dof island cost O(nv^2).
                    newton_base_hessian = Some(self.factor.view((0, 0), (n, n)).clone_owned());
                }
            }
            let gradient = &self.gradient[..n];
            #[cfg(test)]
            if dofs.first() == Some(&0)
                && std::env::var_os("MUJOCO_PARITY_TRACE_CG_VECTOR").is_some()
            {
                println!("PARITY_RUST_NEWTON_GRADIENT\titeration={iteration}\t{gradient:?}");
            }
            let gradient_norm = scale * mujoco_dot(gradient, gradient).sqrt();
            let gradient_small = gradient_norm < model.tolerance;
            #[cfg(test)]
            if std::env::var_os("MUJOCO_PARITY_TRACE_NEWTON").is_some() {
                println!(
                    "PARITY_DETAIL_RUST_NEWTON\tisland_dof={:?}\titeration={iteration}\tgradient={gradient_norm:.17e}\ttolerance={:.17e}\tgradient_small={gradient_small}",
                    dofs.first(),
                    model.tolerance
                );
            }
            if iteration > 0 && gradient_small {
                break;
            }
            if dense {
                // Keep the quadratic factor separate from the transient
                // elliptic cone updates, as in UpdateHessian/HessianCone.
                let mut valid = false;
                if let Some(base) = &mut dense_base {
                    valid = true;
                    for (k, &id) in island.rows.iter().enumerate() {
                        let delta =
                            self.prepared_hessian_diagonal[id] - previous_hessian_diagonal[k];
                        if delta == 0. {
                            continue;
                        }
                        let scale = delta.abs().sqrt();
                        let mut update = dofs
                            .iter()
                            .map(|&dof| scale * self.jacobian.dense()[id * self.qvel.len() + dof])
                            .collect::<Vec<_>>();
                        if !inertia_factor::update_dense(base, &mut update, delta > 0.) {
                            valid = false;
                            break;
                        }
                    }
                }
                if valid {
                    self.factor
                        .view_mut((0, 0), (n, n))
                        .copy_from(dense_base.as_ref().unwrap());
                } else {
                    self.inertia_factor
                        .factor_newton_dense(&mut self.factor, n)?;
                    dense_base = Some(self.factor.view((0, 0), (n, n)).clone_owned());
                }
                previous_hessian_diagonal.clear();
                previous_hessian_diagonal.extend(
                    island
                        .rows
                        .iter()
                        .map(|&id| self.prepared_hessian_diagonal[id]),
                );
                for (_, update) in &mut self.prepared_cone_updates {
                    inertia_factor::update_dense(&mut self.factor, update, true);
                }
            } else {
                let mut quadratic_update_cost = 0usize;
                let base_factor = if let Some(previous_factor) = &newton_base_factor {
                    let mut updated = self.newton_factor_pool.pop().unwrap_or_default();
                    updated.clone_from(previous_factor);
                    let mut rebuild = false;
                    let mut path_cost = Vec::new();
                    let mut values = Vec::new();
                    for (k, &row_id) in island.rows.iter().enumerate() {
                        let delta =
                            self.prepared_hessian_diagonal[row_id] - previous_hessian_diagonal[k];
                        if delta == 0. {
                            continue;
                        }
                        let columns = self.island_jacobian.row_columns(k);
                        let Some(&last_column) = columns.last() else {
                            continue;
                        };
                        path_cost.clear();
                        path_cost.resize(n, 0usize);
                        for row in 0..n {
                            let width = updated.newton_cols[row].len();
                            let parent = width
                                .checked_sub(2)
                                .map(|index| updated.newton_cols[row][index]);
                            path_cost[row] = width + parent.map_or(0, |parent| path_cost[parent]);
                        }
                        quadratic_update_cost += path_cost[last_column];
                        let scale = delta.abs().sqrt();
                        values.clear();
                        values.extend(
                            self.island_jacobian
                                .row_values(k)
                                .iter()
                                .map(|&value| value * scale),
                        );
                        if updated
                            .update_newton_rank_one(&values, columns, delta > 0.)
                            .is_err()
                        {
                            rebuild = true;
                            break;
                        }
                    }
                    if rebuild {
                        self.newton_factor_pool.push(updated);
                        let mut rebuilt = self.newton_factor_pool.pop().unwrap_or_default();
                        rebuilt.factor_newton_with_pattern(
                            &mut self.factor,
                            n,
                            structural_pattern.as_deref(),
                        )?;
                        rebuilt
                    } else {
                        updated
                    }
                } else {
                    let mut initial = self.newton_factor_pool.pop().unwrap_or_default();
                    initial.factor_newton_with_pattern(
                        &mut self.factor,
                        n,
                        structural_pattern.as_deref(),
                    )?;
                    initial
                };
                previous_hessian_diagonal.clear();
                previous_hessian_diagonal.extend(
                    island
                        .rows
                        .iter()
                        .map(|&id| self.prepared_hessian_diagonal[id]),
                );
                let mut path_cost = vec![0usize; n];
                let mut factor_flops = 0usize;
                for row in 0..n {
                    let width = base_factor.newton_cols[row].len();
                    let parent = width
                        .checked_sub(2)
                        .map(|index| base_factor.newton_cols[row][index]);
                    path_cost[row] = width + parent.map_or(0, |parent| path_cost[parent]);
                    factor_flops += width * width;
                }
                let mut cone_update_cost = 0usize;
                let mut cone_fold_cost = 0usize;
                for (columns, dimension, _) in &self.prepared_cone_blocks {
                    if let Some(&last_column) = columns.last() {
                        cone_update_cost += dimension * path_cost[last_column];
                        cone_fold_cost += dimension * columns.len() * columns.len();
                    }
                }
                let factor_update_cost = if newton_base_factor.is_some() {
                    10 * quadratic_update_cost
                } else {
                    3 * factor_flops
                };
                let fold_cones = !self.prepared_cone_blocks.is_empty()
                    && factor_update_cost + 10 * cone_update_cost
                        > 3 * (factor_flops + 2 * cone_fold_cost);
                #[cfg(test)]
                if std::env::var_os("MUJOCO_PARITY_TRACE_BASE_FACTOR_EACH_ITERATION").is_some() {
                    let mut entries = Vec::new();
                    for row in 0..n {
                        for &column in &base_factor.newton_cols[row] {
                            entries.push(format!(
                                "{row}:{column}:{:.17e}",
                                base_factor.newton_factor_value(row, column).unwrap_or(0.)
                            ));
                        }
                    }
                    eprintln!(
                        "RUST_BASE_FACTOR_EACH\tisland={:?}\titeration={iteration}\tentries={}",
                        dofs.first(),
                        entries.join(",")
                    );
                }
                if fold_cones {
                    for (columns, dimension, ltj) in &self.prepared_cone_blocks {
                        let nnz = columns.len();
                        for a in 0..nnz {
                            let row = columns[a];
                            for b in 0..=a {
                                let column = columns[b];
                                let value = if *dimension == 3 {
                                    ltj[a] * ltj[b]
                                        + ltj[nnz + a] * ltj[nnz + b]
                                        + ltj[2 * nnz + a] * ltj[2 * nnz + b]
                                } else {
                                    let mut value = 0.;
                                    for axis in 0..*dimension {
                                        value += ltj[axis * nnz + a] * ltj[axis * nnz + b];
                                    }
                                    value
                                };
                                self.factor[(row, column)] += value;
                            }
                        }
                    }
                    self.inertia_factor = inertia_factor::InertiaFactor::default();
                    self.inertia_factor.factor_newton_with_pattern(
                        &mut self.factor,
                        n,
                        structural_pattern.as_deref(),
                    )?;
                    self.newton_factor_pool.push(base_factor);
                    self.newton_factor_pool.extend(newton_base_factor.take());
                } else {
                    self.inertia_factor.clone_from(&base_factor);
                    for (columns, values) in &self.prepared_cone_updates {
                        self.inertia_factor
                            .update_newton_rank_one(values, columns, true)?;
                    }
                    self.newton_factor_pool
                        .extend(newton_base_factor.replace(base_factor));
                }
            }
            let candidate = &mut self.candidate[..n];
            #[cfg(test)]
            if std::env::var_os("MUJOCO_PARITY_TRACE_FACTOR_EACH_ITERATION").is_some() {
                let mut entries = Vec::new();
                for row in 0..n {
                    for &column in &self.inertia_factor.newton_cols[row] {
                        entries.push(format!(
                            "{row}:{column}:{:.17e}",
                            self.inertia_factor
                                .newton_factor_value(row, column)
                                .unwrap_or(0.)
                        ));
                    }
                }
                eprintln!(
                    "RUST_FACTOR_EACH\tisland={:?}\titeration={iteration}\tentries={}",
                    dofs.first(),
                    entries.join(",")
                );
            }
            #[cfg(test)]
            if self.newton_factor_trace.is_empty() {
                for row in 0..n {
                    for column in 0..=row {
                        let value = if self.inertia_factor.newton_cols.is_empty() {
                            self.factor[(row, column)]
                        } else {
                            self.inertia_factor
                                .newton_factor_value(row, column)
                                .unwrap_or(0.)
                        };
                        self.newton_factor_trace.push(value);
                    }
                }
            }
            #[cfg(test)]
            if iteration == 0
                && n == 84
                && dofs.first() == Some(&0)
                && std::env::var_os("MUJOCO_PARITY_TRACE_NEWTON_FACTOR").is_some()
            {
                let factor = &self.factor;
                let inertia_factor = &self.inertia_factor;
                let values = (0..n)
                    .flat_map(|row| {
                        (0..=row).map(move |column| {
                            if inertia_factor.newton_cols.is_empty() {
                                factor[(row, column)]
                            } else {
                                inertia_factor
                                    .newton_factor_value(row, column)
                                    .unwrap_or(0.)
                            }
                        })
                    })
                    .collect::<Vec<_>>();
                eprintln!(
                    "PARITY_RUST_NEWTON_FACTOR\tfirst_dof={:?}\titeration={iteration}\tvalues={values:?}",
                    dofs.first(),
                );
                let (columns, supernodes) = self.inertia_factor.newton_factor_layout();
                eprintln!(
                    "PARITY_RUST_NEWTON_FACTOR_LAYOUT\trow80_supernode={:?}\trow80_cols={:?}\trow81_cols={:?}\trow82_cols={:?}\trow83_cols={:?}",
                    supernodes.get(80),
                    columns.get(80),
                    columns.get(81),
                    columns.get(82),
                    columns.get(83)
                );
                if std::env::var_os("MUJOCO_PARITY_TRACE_HESSIAN_PATTERN").is_some() {
                    for (row, columns) in columns.iter().enumerate() {
                        eprintln!("PARITY_RUST_L_PATTERN\t{row}\t{columns:?}");
                    }
                }
            }
            #[cfg(test)]
            if std::env::var_os("MUJOCO_PARITY_TRACE_CONE_FOLD").is_some() {
                let columns = &self.inertia_factor.newton_cols;
                let mut path_cost = vec![0usize; n];
                let mut factor_flops = 0usize;
                for row in 0..n {
                    let width = columns[row].len();
                    let parent = width.checked_sub(2).map(|index| columns[row][index]);
                    path_cost[row] = width + parent.map_or(0, |parent| path_cost[parent]);
                    factor_flops += width * width;
                }
                let mut update_cost = 0usize;
                let mut fold_cost = 0usize;
                let mut cone_blocks = 0usize;
                let mut row_index = 0;
                while row_index < island.rows.len() {
                    let constraint = self.constraints[island.rows[row_index]];
                    let dimension = constraint.block_len();
                    if dimension > 1 {
                        let cone = elliptic::evaluate(
                            self.line_rows[row_index..row_index + dimension]
                                .iter()
                                .map(|&(constraint, residual, _)| (constraint, residual)),
                        );
                        if cone.cost > 0. && cone.state == crate::ConstraintState::Cone {
                            cone_blocks += 1;
                            let jacobian_columns = &self.constraint_columns[island.rows[row_index]];
                            let local_columns = jacobian_columns
                                .iter()
                                .filter_map(|&dof| island.dofs.binary_search(&dof).ok())
                                .collect::<Vec<_>>();
                            if let Some(&last_column) = local_columns.last() {
                                update_cost += dimension * path_cost[last_column];
                                fold_cost += dimension * local_columns.len().pow(2);
                            }
                        }
                        row_index += dimension;
                    } else {
                        row_index += 1;
                    }
                }
                println!(
                    "PARITY_DETAIL_CONE_FOLD\tcones={cone_blocks}\tupdate_cost={update_cost}\tfold_scatter={fold_cost}\tfactor_flops={factor_flops}\tfold={}",
                    10 * update_cost > 3 * (factor_flops + 2 * fold_cost)
                );
            }
            for (step, &gradient) in candidate.iter_mut().zip(gradient.iter()) {
                *step = -gradient;
            }
            #[cfg(test)]
            if self.newton_gradient_trace.is_empty() {
                self.newton_gradient_trace.extend(gradient.iter().copied());
                for &dof in dofs {
                    self.newton_momentum_trace.push(self.primal_momentum[dof]);
                    self.newton_smooth_force_trace.push(self.smooth_force[dof]);
                }
            }
            self.inertia_factor.solve(&self.factor, candidate);
            #[cfg(test)]
            if dofs.first() == Some(&0)
                && std::env::var_os("MUJOCO_PARITY_TRACE_CG_VECTOR").is_some()
            {
                println!(
                    "PARITY_RUST_NEWTON_DIRECTION\titeration={iteration}\t{:?}",
                    candidate
                );
            }
            #[cfg(test)]
            if self.newton_direction_trace.is_empty() {
                self.newton_direction_trace
                    .extend(candidate.iter().copied());
                self.newton_dof_trace.extend(dofs.iter().copied());
            }
            if iteration == 0 && self.solver_stats.len() <= 20 {
                let stats = self.solver_stats.last_mut().unwrap();
                stats.nonzeros = if let Some(pattern) = &structural_pattern {
                    let hessian: usize = pattern.iter().map(Vec::len).sum();
                    let factor: usize = self.inertia_factor.newton_cols.iter().map(Vec::len).sum();
                    hessian + factor * (1 + usize::from(model.contacts.elliptic))
                } else {
                    n * n
                };
            }
            let decrement = (-0.5 * scale * mujoco_dot(gradient, candidate)).max(0.);
            #[cfg(test)]
            if std::env::var_os("MUJOCO_PARITY_TRACE_NEWTON").is_some() {
                println!(
                    "PARITY_DETAIL_RUST_NEWTON_DECREMENT\tisland_dof={:?}\titeration={iteration}\tdecrement={decrement:.17e}",
                    dofs.first()
                );
            }
            if (iteration > 0 || gradient_small) && decrement < model.tolerance {
                break;
            }
            let (alpha, improvement) =
                self.step_primal(model, island, scale, bare_mass, iteration as usize);
            #[cfg(test)]
            if std::env::var_os("MUJOCO_PARITY_TRACE_NEWTON").is_some() {
                println!(
                    "PARITY_DETAIL_RUST_NEWTON_STEP\tisland_dof={:?}\titeration={iteration}\talpha={alpha:.17e}\timprovement={improvement:.17e}",
                    dofs.first()
                );
            }
            if alpha == 0. {
                break;
            }
            #[cfg(test)]
            {
                iterations += 1;
                improvement_trace.push(improvement);
            }
            if improvement > 0. && improvement < model.tolerance {
                break;
            }
        }
        #[cfg(test)]
        self.solver_iterations_trace.push(iterations);
        #[cfg(test)]
        self.solver_improvement_trace.push(improvement_trace);
        self.newton_factor_pool.extend(newton_base_factor);
        Ok(())
    }

    /// Mark DOFs of simple bodies. This scans every body, so it runs once per
    /// solve rather than once per island.
    fn index_primal_simple_dofs(&mut self, model: &Model) {
        self.primal_simple_dofs.clear();
        self.primal_simple_dofs.resize(self.qvel.len(), false);
        for body in &model.bodies {
            if body.simple != 0 {
                for dof in model.joints[body.joints.clone()]
                    .iter()
                    .flat_map(|joint| joint.dofs())
                {
                    self.primal_simple_dofs[dof] = true;
                }
            }
        }
    }

    fn primal_hessian_pattern(&self, island: &islands::Island) -> Vec<Vec<usize>> {
        let dofs = &island.dofs;
        // Rows collect columns with repeats, then sort and dedup at the end:
        // the same sorted sets as a BTreeSet per row, without its allocations.
        let mut pattern = vec![Vec::<usize>::new(); dofs.len()];
        let simple = &self.primal_simple_dofs;

        // M has the articulated ancestor pattern. MuJoCo stores simple-body
        // rows as diagonal-only, while descendants still include those DOFs
        // in their own ancestor rows.
        for (row, &dof) in dofs.iter().enumerate() {
            pattern[row].push(row);
            if !simple[dof] {
                let mut ancestor = self.dof_parents[dof];
                while let Some(column_dof) = ancestor {
                    if let Ok(column) = dofs.binary_search(&column_dof) {
                        pattern[row].push(column.min(row));
                    }
                    ancestor = self.dof_parents[column_dof];
                }
            }
        }

        // The symbolic J' * D * J structure is the union of every sparse
        // Jacobian row's outer-product support, including entries whose
        // current numeric value is zero.
        // Rows of one contact share their columns; a repeated column set adds
        // nothing to the union, so only its first row is expanded.
        let mut previous: Option<&[usize]> = None;
        let mut columns = Vec::new();
        for &constraint in &island.rows {
            let global = self.constraint_columns[constraint].as_slice();
            if previous == Some(global) {
                continue;
            }
            previous = Some(global);
            columns.clear();
            columns.extend(
                global
                    .iter()
                    .filter_map(|&dof| dofs.binary_search(&dof).ok()),
            );
            for (index, &row) in columns.iter().enumerate() {
                for &column in &columns[..=index] {
                    pattern[row.max(column)].push(row.min(column));
                }
            }
        }

        // Discrete metric terms can add support beyond M and J' * D * J.
        if let Some(metric) = &self.discrete_metric {
            for (row, &dof_row) in dofs.iter().enumerate() {
                for (column, &dof_column) in dofs[..=row].iter().enumerate() {
                    if metric[(dof_row, dof_column)] != 0. {
                        pattern[row].push(column);
                    }
                }
            }
        }
        for columns in &mut pattern {
            columns.sort_unstable();
            columns.dedup();
        }
        pattern
    }

    fn prepare_primal(
        &mut self,
        island: &islands::Island,
        hessian: bool,
        physical_mass: Option<&DMatrix<f64>>,
        iteration: Option<u32>,
        dense: bool,
    ) {
        let dofs = &island.dofs;
        let nv = self.qvel.len();
        #[cfg(test)]
        if std::env::var_os("MUJOCO_PARITY_TRACE_CONE_INPUT").is_some() {
            eprintln!(
                "PARITY_RUST_CONE_PASS\tfirst_dof={:?}\titeration={iteration:?}\trows={}",
                dofs.first(),
                island.rows.len()
            );
        }
        if !self.primal_cache_valid {
            if physical_mass.is_some() || !self.island_primal_momentum(dofs) {
                self.primal_momentum = self.primal_mass_product(&self.acceleration, physical_mass);
            }
            self.primal_jaref.resize(self.constraints.len(), 0.);
        }
        let gradient = &mut self.gradient[..dofs.len()];
        let index_in_island = |dof| island_index(dofs, &self.island_indices, dof);
        for i in 0..dofs.len() {
            gradient[i] = 0.;
        }
        for (i, _) in dofs.iter().enumerate() {
            if hessian {
                for (j, _) in dofs.iter().enumerate() {
                    self.factor[(i, j)] = 0.;
                }
            }
        }
        let mut cone_hessians = Vec::new();
        self.prepared_cone_updates.clear();
        self.prepared_cone_blocks.clear();
        // Reused nefc-sized buffers: only this island's rows are read, so only
        // they are reset. Allocating and zeroing all rows per island was
        // quadratic in scenes with many small islands.
        let mut row_gradient = std::mem::take(&mut self.primal_row_gradient);
        row_gradient.resize(self.constraints.len(), 0.);
        let mut hessian_diagonal = std::mem::take(&mut self.prepared_hessian_diagonal);
        if hessian {
            hessian_diagonal.resize(self.constraints.len(), 0.);
            for &id in &island.rows {
                hessian_diagonal[id] = 0.;
            }
        }
        self.line_rows.clear();
        for (k, &id) in island.rows.iter().enumerate() {
            let constraint = self.constraints[id];
            if !self.primal_cache_valid {
                // MuJoCo keeps the constraint residual in Jaref, rather than
                // the unshifted J*qacc value. Preserve that update order so
                // accepted Newton steps use the same floating-point arithmetic.
                let product = if dense {
                    dense_island_dot(
                        dofs,
                        &self.jacobian.dense()[id * nv..(id + 1) * nv],
                        &self.acceleration,
                    )
                } else {
                    let jacobian = &self.island_jacobian;
                    mujoco_sparse_dot_pairs(
                        jacobian
                            .row_values(k)
                            .iter()
                            .zip(jacobian.row_columns(k))
                            .map(|(&value, &column)| (value, self.acceleration[dofs[column]])),
                    )
                };
                self.primal_jaref[id] = product - constraint.acceleration;
            }
            let residual = self.primal_jaref[id];
            self.line_rows.push((constraint, residual, 0.));
        }
        self.primal_cache_valid = true;
        let mut index = 0;
        while index < island.rows.len() {
            let id = island.rows[index];
            let (constraint, residual, _) = self.line_rows[index];
            let dimension = constraint.block_len();
            if dimension > 1 {
                #[cfg(test)]
                if std::env::var_os("MUJOCO_PARITY_TRACE_CONE_INPUT").is_some() {
                    let ConstraintKind::EllipticContact { mu, .. } = constraint.kind else {
                        unreachable!("elliptic contact block must start with its normal");
                    };
                    let dual = self.line_rows[index..index + dimension]
                        .iter()
                        .enumerate()
                        .map(|(offset, &(row, residual, _))| {
                            residual
                                * if offset == 0 {
                                    mu
                                } else if let ConstraintKind::EllipticFriction(friction) = row.kind
                                {
                                    friction
                                } else {
                                    unreachable!("elliptic contact block has a friction row")
                                }
                        })
                        .collect::<Vec<_>>();
                    let residuals = self.line_rows[index..index + dimension]
                        .iter()
                        .map(|&(_, residual, _)| residual)
                        .collect::<Vec<_>>();
                    eprintln!(
                        "PARITY_RUST_CONE_INPUT\t{}\t{dimension}\t{residuals:?}\t{dual:?}",
                        constraint.contact_id.unwrap_or(usize::MAX)
                    );
                }
                let cone = elliptic::evaluate(
                    self.line_rows[index..index + dimension]
                        .iter()
                        .map(|&(constraint, residual, _)| (constraint, residual)),
                );
                #[cfg(test)]
                if std::env::var_os("MUJOCO_PARITY_TRACE_CONE_HESSIAN").is_some() {
                    let contact_id = self.constraints[id].contact_id.unwrap_or(usize::MAX);
                    let contact = self.contacts[contact_id];
                    let point = contact.contact.point;
                    let normal = contact.contact.normal;
                    let values = (0..dimension)
                        .flat_map(|row| {
                            (0..dimension).map(move |column| cone.hessian[(row, column)])
                        })
                        .collect::<Vec<_>>();
                    let residuals = self.line_rows[index..index + dimension]
                        .iter()
                        .map(|&(_, residual, _)| residual)
                        .collect::<Vec<_>>();
                    println!(
                        "PARITY_RUST_CONTACT_HESSIAN\t{contact_id}\t{dimension}\tgeom={},{}\tpoint={:.17e},{:.17e},{:.17e}\tnormal={:.17e},{:.17e},{:.17e}\tjar={residuals:?}\tvalues={values:?}",
                        contact.a,
                        contact.b,
                        point[0],
                        point[1],
                        point[2],
                        normal[0],
                        normal[1],
                        normal[2]
                    );
                }
                if cone.cost == 0. {
                    index += dimension;
                    continue;
                }
                if hessian && cone.state == crate::ConstraintState::Quadratic {
                    for offset in 0..dimension {
                        let row_id = island.rows[index + offset];
                        let constraint = self.constraints[row_id];
                        hessian_diagonal[row_id] = constraint.inverse_regularizer;
                    }
                } else if hessian {
                    cone_hessians.push((index, dimension, cone.hessian));
                }
                for offset in 0..dimension {
                    let row_id = island.rows[index + offset];
                    row_gradient[row_id] = cone.gradient[offset];
                }
                index += dimension;
                continue;
            }
            index += 1;
            let (slope, curvature) = constraint.derivatives(residual);
            if slope == 0. && curvature == 0. {
                continue;
            }
            row_gradient[id] = slope;
            if hessian {
                hessian_diagonal[id] = curvature;
            }
        }
        #[cfg(test)]
        if self.newton_row_gradient_trace.is_empty() {
            self.newton_row_gradient_trace
                .extend(row_gradient.iter().copied());
            self.newton_row_indices_trace
                .extend(island.rows.iter().copied());
            self.newton_row_residual_trace.extend(
                island
                    .rows
                    .iter()
                    .zip(&self.line_rows)
                    .map(|(&row, &(_, residual, _))| (row, residual)),
            );
        }
        // Dense mju_mulMatTVec accumulates whole rows in order. Sparse
        // mju_mulMatVecSparse reduces each transposed row in SIMD lanes.
        let mut constraint_gradient = std::mem::take(&mut self.primal_constraint_gradient);
        constraint_gradient.resize(nv, 0.);
        if dense {
            for &id in &island.rows {
                let slope = row_gradient[id];
                if slope != 0. {
                    for &dof in dofs {
                        constraint_gradient[dof] += self.jacobian.dense()[id * nv + dof] * slope;
                    }
                }
            }
        } else {
            for (local, &dof) in dofs.iter().enumerate() {
                constraint_gradient[dof] = mujoco_sparse_dot_pairs(
                    self.island_jacobian
                        .column(local)
                        .iter()
                        .map(|&(row_id, _, value)| (value, row_gradient[row_id])),
                );
            }
        }
        for (i, &dof) in dofs.iter().enumerate() {
            gradient[i] =
                self.primal_momentum[dof] - self.smooth_force[dof] + constraint_gradient[dof];
        }
        #[cfg(test)]
        if std::env::var_os("MUJOCO_PARITY_TRACE_AFTER_GRAD").is_some() {
            eprintln!(
                "RUST_AFTER_GRAD\tisland={:?}\titeration={iteration:?}\tgrad={:?}\tconstraint_gradient={:?}\trow_gradient={:?}",
                dofs.first(),
                gradient,
                dofs.iter()
                    .map(|&dof| constraint_gradient[dof])
                    .collect::<Vec<_>>(),
                island
                    .rows
                    .iter()
                    .map(|&row| row_gradient[row])
                    .collect::<Vec<_>>()
            );
        }
        #[cfg(test)]
        if dofs.first() == Some(&0)
            && iteration == Some(0)
            && std::env::var_os("MUJOCO_PARITY_TRACE_ROW_STATE").is_some()
        {
            eprintln!(
                "RUST_ROW_STATE\tisland=0\trows={:?}",
                island
                    .rows
                    .iter()
                    .map(|&row| (row, hessian_diagonal[row]))
                    .collect::<Vec<_>>()
            );
        }
        #[cfg(test)]
        if self.newton_constraint_gradient_trace.is_empty() {
            self.newton_constraint_gradient_trace
                .extend(dofs.iter().map(|&dof| constraint_gradient[dof]));
        }
        #[cfg(test)]
        if dofs.first() == Some(&0)
            && dofs.len() > 216
            && std::env::var_os("MUJOCO_PARITY_TRACE_CG_VECTOR").is_some()
        {
            let dof = dofs[216];
            println!(
                "PARITY_RUST_CG_PARTS\tlocal=216\tdof={dof}\tMa={:.17e}\tsmooth={:.17e}\tconstraint={:.17e}\tgradient={:.17e}",
                self.primal_momentum[dof],
                self.smooth_force[dof],
                constraint_gradient[dof],
                gradient[216]
            );
        }
        #[cfg(test)]
        if dofs.first() == Some(&0) && std::env::var_os("MUJOCO_PARITY_TRACE_CG_VECTOR").is_some() {
            println!(
                "PARITY_RUST_CG_PARTS\titeration={iteration:?}\tMa={:?}\tsmooth={:?}\tconstraint={:?}\tgradient={:?}",
                dofs.iter()
                    .map(|&dof| self.primal_momentum[dof])
                    .collect::<Vec<_>>(),
                dofs.iter()
                    .map(|&dof| self.smooth_force[dof])
                    .collect::<Vec<_>>(),
                dofs.iter()
                    .map(|&dof| constraint_gradient[dof])
                    .collect::<Vec<_>>(),
                gradient
            );
        }
        #[cfg(test)]
        if dofs.first() == Some(&0)
            && std::env::var_os("MUJOCO_PARITY_TRACE_CG_ROW_GRADIENT").is_some()
        {
            let values = island
                .rows
                .iter()
                .map(|&row| row_gradient[row])
                .collect::<Vec<_>>();
            println!("PARITY_RUST_CG_ROW_GRADIENT\t{:?}", values);
        }
        for &id in &island.rows {
            row_gradient[id] = 0.;
        }
        for &dof in dofs {
            constraint_gradient[dof] = 0.;
        }
        self.primal_row_gradient = row_gradient;
        self.primal_constraint_gradient = constraint_gradient;
        self.prepared_hessian_diagonal = hessian_diagonal;
        if hessian {
            // MuJoCo forms J' * D * J first, then adds the mass matrix, and
            // finally folds elliptic cone curvature into the Newton Hessian.
            add_sparse_jtj_lower(
                &mut self.factor,
                &self.island_jacobian,
                &self.prepared_hessian_diagonal,
                dofs.len(),
                &mut self.jtj_super_suffix,
                &mut self.jtj_buffer,
            );
            for (i, &row) in dofs.iter().enumerate() {
                for (j, &column) in dofs[..=i].iter().enumerate() {
                    self.factor[(i, j)] += self.mass[(row, column)];
                }
            }
            #[cfg(test)]
            if dofs.first() == Some(&0)
                && iteration == Some(0)
                && std::env::var_os("MUJOCO_PARITY_TRACE_BASE_HESSIAN").is_some()
            {
                let mut entries = Vec::new();
                for row in 0..dofs.len() {
                    for column in 0..=row {
                        entries.push(format!(
                            "{row}:{column}:{:.17e}",
                            self.factor[(row, column)]
                        ));
                    }
                }
                eprintln!("RUST_BASE_HESSIAN\tentries={}", entries.join(","));
            }
            let mut columns = Vec::new();
            let mut row_columns = Vec::new();
            let mut ltj = Vec::new();
            for (start, dimension, cone_hessian) in cone_hessians {
                // Upstream factors each local cone Hessian, multiplies it by
                // the contact Jacobian in sparse row order, then accumulates
                // LTJ' * LTJ into the shared sparse Hessian before factoring.
                let lower = factor_cone_hessian(&cone_hessian, dimension);
                columns.clear();
                row_columns.clear();
                if dense {
                    columns.extend((0..dofs.len()).map(|local| (local, dofs[local])));
                    row_columns.resize_with(dimension, || columns.clone());
                } else {
                    for &row_id in &island.rows[start..start + dimension] {
                        let pattern = self.constraint_columns[row_id]
                            .iter()
                            .filter_map(|&dof| index_in_island(dof).map(|local| (local, dof)))
                            .collect::<Vec<_>>();
                        row_columns.push(pattern);
                    }
                    columns.extend_from_slice(&row_columns[0]);
                }
                let nnz = columns.len();
                debug_assert!(row_columns.iter().all(|pattern| pattern.len() == nnz));
                ltj.resize(dimension * nnz, 0.);
                ltj.fill(0.);
                for row in 0..dimension {
                    let row_id = island.rows[start + row];
                    let jacobian = &self.jacobian.dense()[row_id * nv..(row_id + 1) * nv];
                    for column in 0..=row {
                        let target = &mut ltj[column * nnz..(column + 1) * nnz];
                        let scale = lower[(row, column)];
                        for (value, &(_, dof)) in target.iter_mut().zip(&row_columns[row]) {
                            *value += scale * jacobian[dof];
                        }
                    }
                }
                #[cfg(test)]
                if std::env::var_os("MUJOCO_PARITY_TRACE_CONE_LTJ").is_some() {
                    let contact_id = self.constraints[island.rows[start]]
                        .contact_id
                        .expect("cone rows have a contact id");
                    let contact = self.contacts[contact_id];
                    let point = contact.contact.point;
                    let normal = contact.contact.normal;
                    let residuals = self.line_rows[start..start + dimension]
                        .iter()
                        .map(|&(_, residual, _)| residual)
                        .collect::<Vec<_>>();
                    eprintln!(
                        "RUST_CONE_LTJ_FOLD\trow={}\tdim={dimension}\tnnz={nnz}\tgeom={},{}\tpoint={:.17e},{:.17e},{:.17e}\tnormal={:.17e},{:.17e},{:.17e}\tjar={residuals:?}\tcols={:?}\tvalues={:?}",
                        island.rows[start],
                        contact.a,
                        contact.b,
                        point[0],
                        point[1],
                        point[2],
                        normal[0],
                        normal[1],
                        normal[2],
                        columns.iter().map(|&(local, _)| local).collect::<Vec<_>>(),
                        ltj
                    );
                }
                if dense {
                    for update in ltj.chunks_exact(nnz) {
                        self.prepared_cone_updates
                            .push((Vec::new(), update.to_vec()));
                    }
                } else {
                    self.prepared_cone_blocks.push((
                        columns.iter().map(|&(local, _)| local).collect(),
                        dimension,
                        ltj.clone(),
                    ));
                    for row in 0..dimension {
                        self.prepared_cone_updates.push((
                            row_columns[row].iter().map(|&(local, _)| local).collect(),
                            ltj[row * nnz..(row + 1) * nnz].to_vec(),
                        ));
                    }
                }
            }
            #[cfg(test)]
            if dofs.first() == Some(&0)
                && iteration == Some(0)
                && std::env::var_os("MUJOCO_PARITY_TRACE_HCONE_MATRIX").is_some()
            {
                let mut entries = Vec::new();
                for row in 0..dofs.len() {
                    for column in 0..=row {
                        entries.push(format!(
                            "{row}:{column}:{:.17e}",
                            self.factor[(row, column)]
                        ));
                    }
                }
                eprintln!("RUST_HCONE_MATRIX\tentries={}", entries.join(","));
            }
            #[cfg(test)]
            if self.primal_hessian_trace.is_empty() {
                for row in 0..dofs.len() {
                    for column in 0..dofs.len() {
                        self.primal_hessian_trace.push(self.factor[(row, column)]);
                    }
                }
            }
        }
    }

    fn step_primal(
        &mut self,
        model: &Model,
        island: &islands::Island,
        scale: f64,
        physical_mass: Option<&DMatrix<f64>>,
        iteration: usize,
    ) -> (f64, f64) {
        let dofs = &island.dofs;
        let nv = self.qvel.len();
        let candidate = &self.candidate[..dofs.len()];
        let dense = uses_dense_jacobian(model);
        // The global-length search vector is only needed by dense products.
        let full_step = (dense || physical_mass.is_some() || cfg!(test)).then(|| {
            let mut full_step = vec![0.; self.qvel.len()];
            for (&dof, &step) in dofs.iter().zip(candidate) {
                full_step[dof] = step;
            }
            full_step
        });
        #[cfg(test)]
        if std::env::var_os("MUJOCO_PARITY_TRACE_CG_VECTOR").is_some() {
            println!(
                "PARITY_RUST_PRIMAL_SEARCH_VECTOR\tisland_dof={:?}\titeration={iteration}\t{:?}",
                dofs.first(),
                full_step.as_ref().unwrap()
            );
        }
        // MuJoCo packs each island into a local context. Its PrimalSearch
        // reductions therefore use compact island order, even when the global
        // DOF indices have gaps or start at a different SIMD lane.
        let step_length = mujoco_dot(candidate, candidate).sqrt();
        if step_length < 1e-15 {
            return (0., 0.);
        }
        debug_assert!(self.primal_cache_valid);
        let local_mass_step = if physical_mass.is_none() {
            self.primal_island_mass_product(dofs, candidate)
        } else {
            let mass_step = self.primal_mass_product(full_step.as_ref().unwrap(), physical_mass);
            dofs.iter().map(|&dof| mass_step[dof]).collect::<Vec<_>>()
        };
        let local_mass_acceleration = dofs
            .iter()
            .map(|&dof| self.primal_momentum[dof])
            .collect::<Vec<_>>();
        let local_smooth_force = dofs
            .iter()
            .map(|&dof| self.smooth_force[dof])
            .collect::<Vec<_>>();

        for (_row_index, (&id, (_, _, direction))) in
            island.rows.iter().zip(&mut self.line_rows).enumerate()
        {
            *direction = if dense {
                let row = &self.jacobian.dense()[id * nv..(id + 1) * nv];
                dense_island_dot(dofs, row, full_step.as_ref().unwrap())
            } else {
                self.island_jacobian.row_dot(_row_index, candidate)
            };
            #[cfg(test)]
            if std::env::var_os("MUJOCO_PARITY_TRACE_LS_ROWS").is_some() {
                println!(
                    "PARITY_DETAIL_RUST_LINE_COLUMNS\t{_row_index}\t{:?}",
                    &self.constraint_columns[id]
                );
                let row = self.jacobian.row(id);
                for &column in &self.constraint_columns[id] {
                    println!(
                        "PARITY_DETAIL_RUST_LINE_JVAL\t{_row_index}\t{column}\t{:.17e}",
                        row[column]
                    );
                }
            }
        }
        #[cfg(test)]
        if std::env::var_os("MUJOCO_PARITY_TRACE_LINE_DIRECTIONS").is_some() {
            eprintln!(
                "RUST_LINE_DIRECTIONS\tisland={:?}\titeration={iteration}\tvalues={:?}",
                dofs.first(),
                island
                    .rows
                    .iter()
                    .zip(&self.line_rows)
                    .map(|(&row, &(_, _, direction))| (row, direction))
                    .collect::<Vec<_>>()
            );
        }
        let mass_slope = mujoco_dot(candidate, &local_mass_acceleration);
        let smooth_slope = mujoco_dot(&local_smooth_force, candidate);
        let slope = mass_slope - smooth_slope;
        let curvature = mujoco_dot(candidate, &local_mass_step);
        #[cfg(test)]
        if std::env::var_os("MUJOCO_PARITY_TRACE_NEWTON").is_some() {
            println!(
                "PARITY_DETAIL_RUST_NEWTON_LINE_MODEL\tisland_dof={:?}\tmass_slope={mass_slope:.17e}\tsmooth_slope={smooth_slope:.17e}\tslope={slope:.17e}\tcurvature={curvature:.17e}\tstep_length={step_length:.17e}",
                dofs.first()
            );
        }
        let (alpha, improvement, _line_slope, evaluations) = line_search::search(
            &self.line_rows,
            slope,
            curvature,
            model.tolerance * model.ls_tolerance * step_length / scale,
            model.ls_iterations,
        );
        #[cfg(test)]
        if dofs.first() == Some(&0)
            && dofs.len() > 216
            && std::env::var_os("MUJOCO_PARITY_TRACE_CG_VECTOR").is_some()
        {
            println!(
                "PARITY_RUST_CG_UPDATE\titeration={iteration}\talpha={alpha:.17e}\tsearch={:.17e}\tMv={:.17e}\tMa={:.17e}",
                candidate[216], local_mass_step[216], self.primal_momentum[dofs[216]]
            );
        }
        #[cfg(test)]
        if std::env::var_os("MUJOCO_PARITY_TRACE_NEWTON").is_some() {
            println!(
                "PARITY_DETAIL_RUST_CG_LINE_SLOPE\tisland_dof={:?}\tslope={:.17e}",
                dofs.first(),
                _line_slope.abs() * scale / step_length
            );
        }
        if alpha == 0. {
            return (0., 0.);
        }
        for (&dof, &step) in dofs.iter().zip(candidate.iter()) {
            self.acceleration[dof] += alpha * step;
        }
        for (&dof, &step) in dofs.iter().zip(&local_mass_step) {
            self.primal_momentum[dof] += alpha * step;
        }
        for (&id, &(_, _, direction)) in island.rows.iter().zip(&self.line_rows) {
            self.primal_jaref[id] += alpha * direction;
        }
        #[cfg(test)]
        if std::env::var_os("MUJOCO_PARITY_TRACE_AFTER_UPDATE").is_some() {
            eprintln!(
                "RUST_AFTER_UPDATE\tisland={:?}\titeration={iteration}\talpha={alpha:.17e}\tqacc={:?}\tMa={:?}\tMv={:?}\tresidual={:?}",
                dofs.first(),
                dofs.iter()
                    .map(|&dof| self.acceleration[dof])
                    .collect::<Vec<_>>(),
                dofs.iter()
                    .map(|&dof| self.primal_momentum[dof])
                    .collect::<Vec<_>>(),
                local_mass_step,
                island
                    .rows
                    .iter()
                    .map(|&row| { (row, self.primal_jaref[row],) })
                    .collect::<Vec<_>>()
            );
        }
        #[cfg(test)]
        if std::env::var_os("MUJOCO_PARITY_TRACE_CONTACT_AFTER_UPDATE").is_some() {
            let mut row_index = 0;
            while row_index < island.rows.len() {
                let row_id = island.rows[row_index];
                let constraint = self.constraints[row_id];
                if let ConstraintKind::EllipticContact { .. } = constraint.kind {
                    let dimension = constraint.block_len();
                    let Some(contact_id) = constraint.contact_id else {
                        row_index += dimension;
                        continue;
                    };
                    let contact = self.contacts[contact_id];
                    let point = contact.contact.point;
                    let normal = contact.contact.normal;
                    let residuals = island.rows[row_index..row_index + dimension]
                        .iter()
                        .map(|&row| self.primal_jaref[row])
                        .collect::<Vec<_>>();
                    let directions = self.line_rows[row_index..row_index + dimension]
                        .iter()
                        .map(|&(_, _, direction)| direction)
                        .collect::<Vec<_>>();
                    eprintln!(
                        "RUST_CONTACT_AFTER_UPDATE\tisland={:?}\titeration={iteration}\talpha={alpha:.17e}\tgeom={},{}\tpoint={:.17e},{:.17e},{:.17e}\tnormal={:.17e},{:.17e},{:.17e}\tjv={directions:?}\tjar={residuals:?}",
                        dofs.first(),
                        contact.a,
                        contact.b,
                        point[0],
                        point[1],
                        point[2],
                        normal[0],
                        normal[1],
                        normal[2]
                    );
                    row_index += dimension;
                } else {
                    row_index += 1;
                }
            }
        }
        #[cfg(test)]
        if dofs.first() == Some(&0)
            && dofs.len() > 216
            && std::env::var_os("MUJOCO_PARITY_TRACE_CG_VECTOR").is_some()
        {
            let dof = dofs[216];
            println!(
                "PARITY_RUST_CG_AFTER\titeration={iteration}\tqacc={:.17e}\tMa={:.17e}",
                self.acceleration[dof], self.primal_momentum[dof]
            );
        }
        self.record_primal_step(
            island,
            model.solver,
            scale,
            crate::SolverIteration {
                improvement: scale * improvement,
                line_slope: _line_slope.abs() * scale / step_length,
                evaluations,
                ..Default::default()
            },
        );
        (alpha, scale * improvement)
    }

    fn primal_island_mass_product(&self, dofs: &[usize], vector: &[f64]) -> Vec<f64> {
        debug_assert_eq!(dofs.len(), vector.len());
        let mut product = vec![0.; dofs.len()];
        for row in 0..dofs.len() {
            let global_row = dofs[row];
            product[row] = self.mass[(global_row, global_row)] * vector[row];
            for column in (0..row).rev() {
                let value = self.mass[(global_row, dofs[column])];
                product[row] += value * vector[column];
                product[column] += value * vector[row];
            }
        }
        product
    }

    fn constraint_cost(&self, acceleration: &[f64]) -> f64 {
        let mut cost = 0.;
        let mut i = 0;
        while i < self.constraints.len() {
            let constraint = self.constraints[i];
            let dimension = constraint.block_len();
            if dimension > 1 {
                cost += elliptic::evaluate_block(
                    &self.constraints[i..i + dimension],
                    &self.jacobian.rows_slice(i, dimension),
                    acceleration,
                )
                .cost;
            } else {
                // `constraint_columns` lists the row's nonzeros in ascending
                // order, so this matches the dense sequential dot for finite
                // accelerations: the skipped products are exact zeros.
                let product = match self.constraint_columns.get(i) {
                    Some(columns) if self.constraint_columns.len() == self.constraints.len() => {
                        self.jacobian.dot_columns(i, columns, acceleration)
                    }
                    _ => dot(&self.jacobian.rows_slice(i, 1), acceleration),
                };
                cost += constraint.cost(product - constraint.acceleration);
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
        self.evaluate_forward(
            model,
            callbacks,
            crate::ForwardSkip::None,
            Some(SensorStage::Position),
        )
    }

    pub(crate) fn forward_skip(
        &mut self,
        model: &Model,
        callbacks: &mut EvaluationCallbacks<'_>,
        skip: crate::ForwardSkip,
        skip_sensors: bool,
    ) -> Result<(), String> {
        let first = skip.first_sensor_stage();
        self.evaluate_forward(model, callbacks, skip, (!skip_sensors).then_some(first))
    }

    fn evaluate_forward(
        &mut self,
        model: &Model,
        callbacks: &mut EvaluationCallbacks<'_>,
        skip: crate::ForwardSkip,
        first: Option<SensorStage>,
    ) -> Result<(), String> {
        let previous_kinetic = self.energy[1];
        let cached_kinetic = (first == Some(SensorStage::Position) && self.kinetic_energy_valid)
            .then_some(previous_kinetic);
        let control_sensors = callbacks.control.is_some() && model.actuation_enabled;
        self.prepare_forward(model, callbacks, first, false, skip)?;
        let rebuild_rows = skip == crate::ForwardSkip::None;
        self.finish_forward(model, callbacks, skip, rebuild_rows)?;
        if first.is_some() {
            self.post_constraint.take();
        }
        // If no control callback ran, the position sensors still need to
        // populate energy below. Otherwise preserve their earlier readings.
        if skip == crate::ForwardSkip::None && !model.energy_enabled && !control_sensors {
            self.energy = [0.; 2];
        }
        if let Some(first_stage) = first
            && model.sensors_enabled
            && !model.sensors.is_empty()
        {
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

    fn prepare_forward(
        &mut self,
        model: &Model,
        callbacks: &mut EvaluationCallbacks<'_>,
        first_sensor_stage: Option<SensorStage>,
        split: bool,
        skip: crate::ForwardSkip,
    ) -> Result<(), String> {
        if skip != crate::ForwardSkip::Velocity {
            model.check_rne_workspace(0)?;
        }
        match skip {
            crate::ForwardSkip::None => {
                self.discrete_smooth_shift = None;
                self.potential_energy_valid = false;
                self.kinematics_with_wake(model, true);
                self.subtree_motion.take();
                self.wake_tendon_trees(model);
            }
            crate::ForwardSkip::Position => self.velocity_kinematics(model),
            crate::ForwardSkip::Velocity => {}
        }
        let sleeping_forces = self.cache_sleeping_passive_forces();
        #[cfg(test)]
        let profile_rust_step = std::env::var_os("MUJOCO_PARITY_PROFILE_RUST_STEP").is_some();
        #[cfg(test)]
        let smooth_started = std::time::Instant::now();
        if skip != crate::ForwardSkip::Velocity
            || (self.discrete_metric.is_some() && !model.flexes.is_empty())
        {
            // Passive discrete flex contacts modify spring and passive forces during assembly.
            let position_stage = skip == crate::ForwardSkip::None;
            self.refresh_smooth_dynamics(model, position_stage, position_stage);
            if position_stage {
                // Run the equality wake pass once, after collision wake-up.
                // Active equalities still wake trees when row generation is disabled.
                if self.wake_equalities(model) {
                    self.refresh_smooth_dynamics(model, false, false);
                }
                self.mark_mass_factored();
                self.discrete_position_metric_ready = self.discrete_metric.is_some();
                self.discrete_backbone_reserved = self.reserves_discrete_backbone(model);
                self.discrete_velocity_prepared = self.discrete_position_metric_ready;
            }
        }
        #[cfg(test)]
        if profile_rust_step {
            println!(
                "PARITY_PROFILE_RUST_STEP\tsmooth\t{:.6}",
                smooth_started.elapsed().as_secs_f64()
            );
        }
        // Contact and limit sensors need the current rows before controls
        // are evaluated. Defer contact-dependent forces until controls are set.
        let early_readings = split || (model.actuation_enabled && callbacks.control.is_some());
        let body_transmissions = model
            .actuators
            .iter()
            .any(|actuator| matches!(actuator.transmission, ActuatorTransmission::Body(_)));
        if !split
            && (skip == crate::ForwardSkip::Position
                || (skip == crate::ForwardSkip::Velocity
                    && self.discrete_metric.is_some()
                    && !model.flexes.is_empty()))
        {
            self.apply_prepared_contact_forces();
            if skip == crate::ForwardSkip::Position {
                self.refresh_constraint_velocities(model);
            }
        } else if split
            || (skip == crate::ForwardSkip::None && body_transmissions)
            || (early_readings
                && model.sensors_enabled
                && first_sensor_stage.is_some_and(|first| first != SensorStage::Acceleration)
                && model.sensors.iter().any(|sensor| {
                    use crate::sensor::SensorKind::*;
                    matches!(
                        sensor.kind,
                        Contact
                            | Tactile
                            | JointLimitPosition
                            | JointLimitVelocity
                            | TendonLimitPosition
                            | TendonLimitVelocity
                    ) && sensor.stage() <= SensorStage::Velocity as i32
                }))
        {
            self.build_constraint_rows(model, RowStage::Velocity)?;
            if split {
                self.apply_prepared_contact_forces();
            }
        }
        if body_transmissions && skip != crate::ForwardSkip::Velocity {
            self.update_body_transmissions_for_stage(model, true);
            self.cache_actuator_velocities(model);
        }
        self.restore_sleeping_passive_forces(sleeping_forces);
        let previous_kinetic = self.energy[1];
        if early_readings && skip == crate::ForwardSkip::None && !model.energy_enabled {
            self.energy = [0.; 2];
        }
        if model.sensors_enabled
            && let Some(first) = first_sensor_stage
            && first != SensorStage::Acceleration
        {
            if early_readings {
                let cached = (first == SensorStage::Position && self.kinetic_energy_valid)
                    .then_some(previous_kinetic);
                if model.energy_enabled && skip == crate::ForwardSkip::None {
                    self.energy_pos(model);
                }
                self.update_sensors(
                    model,
                    previous_kinetic,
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
        Ok(())
    }

    fn finish_forward(
        &mut self,
        model: &Model,
        callbacks: &mut EvaluationCallbacks<'_>,
        skip: crate::ForwardSkip,
        rebuild_rows: bool,
    ) -> Result<(), String> {
        #[cfg(test)]
        let profile_rust_step = std::env::var_os("MUJOCO_PARITY_PROFILE_RUST_STEP").is_some();
        self.finish_smooth_dynamics(model, &mut callbacks.actuator);
        #[cfg(test)]
        let solve_started = std::time::Instant::now();
        self.solve_acceleration(model, &mut callbacks.actuator, rebuild_rows)?;
        #[cfg(test)]
        if profile_rust_step {
            println!(
                "PARITY_PROFILE_RUST_STEP\tconstraint_solve\t{:.6}",
                solve_started.elapsed().as_secs_f64()
            );
        }
        if let Some(sleep) = &self.sleep {
            sleep.restore_sleeping_accelerations(&mut self.acceleration);
        }
        self.qacc.copy_from_slice(&self.acceleration);
        if skip == crate::ForwardSkip::None && model.energy_enabled {
            self.energy_pos(model);
        }
        if skip != crate::ForwardSkip::Velocity {
            if model.energy_enabled {
                self.energy[1] = self.kinetic_energy();
            }
            self.kinetic_energy_valid = model.energy_enabled;
        }
        Ok(())
    }

    pub(crate) fn step1(
        &mut self,
        model: &Model,
        userdata: &mut [f64],
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<(), String> {
        self.check_pos(model, userdata);
        self.check_vel(model, userdata);
        self.prepare_forward(
            model,
            callbacks,
            Some(SensorStage::Position),
            true,
            crate::ForwardSkip::None,
        )?;
        if model.energy_enabled {
            self.energy_pos(model);
            self.energy_vel();
        } else {
            self.kinetic_energy_valid = false;
        }
        Ok(())
    }

    pub(crate) fn step2(
        &mut self,
        model: &Model,
        userdata: &mut [f64],
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<(), String> {
        let energy = self.energy;
        self.finish_forward(model, callbacks, crate::ForwardSkip::Velocity, false)?;
        self.post_constraint.take();
        if model.sensors_enabled && !model.sensors.is_empty() {
            self.update_sensors(
                model,
                energy[1],
                None,
                SensorStage::Acceleration,
                SensorStage::Acceleration,
                callbacks.sensor.is_some(),
            )?;
            if let Some(callback) = callbacks.sensor.as_deref_mut() {
                self.update_user_sensors(model, callback, &[SensorStage::Acceleration]);
            }
        }
        self.integrate_step(model, userdata, callbacks, true)
    }

    /// Advance one model timestep with the selected MuJoCo integrator.
    pub fn step(&mut self, model: &Model) -> Result<(), String> {
        self.step_with_callbacks(
            model,
            &mut [],
            &mut EvaluationCallbacks::default(),
            Some(SensorStage::Position),
        )
    }

    pub(crate) fn step_with_callbacks(
        &mut self,
        model: &Model,
        userdata: &mut [f64],
        callbacks: &mut EvaluationCallbacks<'_>,
        first_sensor_stage: Option<SensorStage>,
    ) -> Result<(), String> {
        #[cfg(test)]
        let profile_rust_step = std::env::var_os("MUJOCO_PARITY_PROFILE_RUST_STEP").is_some();
        #[cfg(test)]
        let step_started = std::time::Instant::now();
        self.check_pos(model, userdata);
        self.check_vel(model, userdata);
        self.evaluate_forward(model, callbacks, crate::ForwardSkip::None, first_sensor_stage)?;
        #[cfg(test)]
        if profile_rust_step {
            println!(
                "PARITY_PROFILE_RUST_STEP\tforward\t{:.6}",
                step_started.elapsed().as_secs_f64()
            );
        }
        self.integrate_step(model, userdata, callbacks, false)
    }

    fn integrate_step(
        &mut self,
        model: &Model,
        userdata: &mut [f64],
        callbacks: &mut EvaluationCallbacks<'_>,
        split: bool,
    ) -> Result<(), String> {
        self.check_acc(model, userdata, callbacks)?;
        if model.forward_inverse_enabled {
            self.compare_forward_inverse(model)?;
        }
        if model.ipc {
            return self.ipc_step(model, callbacks.sensor.as_deref_mut());
        }
        // Split steps evaluate controls once, so MuJoCo uses Euler for RK4.
        let method = if split && model.integrator == Integrator::RungeKutta {
            Integrator::Euler
        } else {
            model.integrator
        };
        self.advance_evaluated(model, method, callbacks)
    }

    fn rk_scratch(model: &Model) -> RungeKutta {
        let n = model.nv;
        RungeKutta {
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
        }
    }

    pub(crate) fn integrate(
        &mut self,
        model: &Model,
        method: crate::simulation::IntegrationMethod,
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<(), String> {
        use crate::simulation::IntegrationMethod;
        let method = match method {
            IntegrationMethod::Euler => Integrator::Euler,
            IntegrationMethod::Rk4 => Integrator::RungeKutta,
            IntegrationMethod::Implicit => match model.integrator {
                Integrator::Implicit | Integrator::ImplicitFast => model.integrator,
                _ => return Err("Implicit integration requires implicit or implicitfast".into()),
            },
        };
        self.advance_evaluated(model, method, callbacks)
    }

    fn advance_evaluated(
        &mut self,
        model: &Model,
        method: Integrator,
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<(), String> {
        #[cfg(test)]
        let profile_rust_step = std::env::var_os("MUJOCO_PARITY_PROFILE_RUST_STEP").is_some();
        #[cfg(test)]
        let step_started = std::time::Instant::now();
        let time = self.time;
        self.prepare_sensor_history(model)?;
        let dt = model.timestep;
        if method == Integrator::RungeKutta {
            let mut scratch = self
                .runge_kutta
                .take()
                .unwrap_or_else(|| Self::rk_scratch(model));
            let result = self.runge_kutta_step(model, &mut scratch, callbacks);
            self.runge_kutta = Some(scratch);
            return result;
        }
        let n = self.qvel.len();
        if n > 0 {
            if method == Integrator::Discrete {
                self.candidate.copy_from_slice(&self.qacc);
            } else {
                self.continuous_velocity_update(model, method)?;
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
        #[cfg(test)]
        if profile_rust_step {
            println!(
                "PARITY_PROFILE_RUST_STEP\tcompleted\t{:.6}",
                step_started.elapsed().as_secs_f64()
            );
        }
        self.warmstart.copy_from_slice(&self.qacc);
        self.time += dt;
        self.frames_after_step = false;
        let motion = self.motion.clone();
        let speeds: Vec<_> = self.tendons.iter().map(|t| t.speed).collect();
        self.update_frames(model, false);
        // Keep this pass's velocity outputs for reuse, then roll them back as
        // `position_frames` does until fwd_velocity is requested.
        self.frames_motion.clone_from(&self.motion);
        self.frames_tendon_speeds.clear();
        self.frames_tendon_speeds
            .extend(self.tendons.iter().map(|t| t.speed));
        self.motion = motion;
        for (tendon, speed) in self.tendons.iter_mut().zip(speeds) {
            tendon.speed = speed;
        }
        self.frames_qvel.copy_from_slice(&self.qvel);
        self.frames_after_step = true;
        Ok(())
    }

    fn reset_for_step(&mut self, model: &Model, userdata: &mut [f64]) {
        *self = Self::new(model);
        userdata.fill(0.);
    }

    fn build_continuous_velocity_metric(&mut self, model: &Model, method: Integrator) -> bool {
        let dt = model.timestep;
        let implicit_velocity = matches!(method, Integrator::Implicit | Integrator::ImplicitFast);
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

    fn continuous_velocity_update(
        &mut self,
        model: &Model,
        method: Integrator,
    ) -> Result<(), String> {
        let n = self.qvel.len();
        if self.build_continuous_velocity_metric(model, method) {
            // At finite solver tolerance, the constraint forces need not
            // balance M*qacc exactly. The implicit update uses the forces.
            self.candidate.copy_from_slice(&self.smooth_force);
            // Without -0 in the start values or non-finite forces, adding a
            // force times an unstored zero never changes an entry, so sparse
            // rows can skip them.
            let skip_zeros = self.jacobian.is_sparse()
                && self
                    .candidate
                    .iter()
                    .all(|value| value.to_bits() != (-0f64).to_bits())
                && self.dual_force.iter().all(|force| force.is_finite());
            let rows = self.jacobian.rows().min(self.dual_force.len());
            for (row, &force) in self.dual_force.iter().enumerate().take(rows) {
                if skip_zeros {
                    let candidate = &mut self.candidate;
                    self.jacobian.for_each_stored(row, |column, jacobian| {
                        candidate[column] += force * jacobian;
                    });
                } else {
                    for (target, &jacobian) in self
                        .candidate
                        .iter_mut()
                        .zip(self.jacobian.rows_slice(row, 1).iter())
                    {
                        *target += force * jacobian;
                    }
                }
            }
            let mut i = self.dual_force.len();
            while i < self.constraints.len() {
                let constraint = self.constraints[i];
                let dimension = constraint.block_len();
                let rows = &*self.jacobian.rows_slice(i, dimension);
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
            if method == Integrator::Implicit {
                self.add_bias_velocity_derivative(model);
                let factor = self.factor.clone().lu();
                let mut acceleration = nalgebra::DVectorViewMut::from_slice(&mut self.candidate, n);
                if !factor.solve_mut(&mut acceleration) {
                    return Err("Singular implicit velocity metric".into());
                }
                return Ok(());
            }
            let free = if method == Integrator::ImplicitFast {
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
            // Explicit Euler only adds diagonal damping to M, so the tree
            // pattern still holds every nonzero.
            let pattern = (method == Integrator::Euler && self.mass_pattern_exact)
                .then_some(self.mass_pattern.as_slice());
            self.inertia_factor
                .factor_with_pattern(&mut self.factor, pattern)?;
            self.inertia_factor.solve(&self.factor, &mut self.candidate);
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
        for actuator in &model.actuators {
            let disabled = model.disables_actuator(actuator);
            let transmission = &self.actuator_kinematics[actuator.output_start];
            if let Some(activation) = &actuator.activation {
                let slots = activation.index..activation.index + activation.count;
                if actuator.gain_kind == GainKind::DcMotor {
                    let velocity = transmission.velocity(&self.qvel);
                    let zero_rate;
                    let rates = if disabled {
                        zero_rate = vec![0.; slots.len()];
                        zero_rate.as_slice()
                    } else {
                        &rate[slots.clone()]
                    };
                    dcmotor::advance(
                        actuator,
                        velocity,
                        &mut self.act[slots.clone()],
                        rates,
                        model.timestep,
                    );
                } else {
                    for i in slots.clone() {
                        let rate = if disabled { 0. } else { rate[i] };
                        self.act[i] = activation.advance(self.act[i], rate, model.timestep);
                    }
                    let period = actuator.rotational_period(model);
                    if actuator.gain_kind == GainKind::So3 {
                        let state = &mut self.act[slots];
                        let angle = Vec3::from_column_slice(state).norm();
                        if angle > std::f64::consts::PI {
                            let scale = wrap_setpoint(angle, 0., std::f64::consts::TAU) / angle;
                            state.iter_mut().for_each(|value| *value *= scale);
                        }
                    } else if period > 0.
                        && activation.count > 0
                        && matches!(
                            activation.kind,
                            crate::mjcf::ActivationKind::Integrator
                                | crate::mjcf::ActivationKind::Filter
                                | crate::mjcf::ActivationKind::FilterExact
                        )
                    {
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
                self.evaluate_forward(model, callbacks, crate::ForwardSkip::None, None)?;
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
        self.position_frames(model, false);
        result
    }
}

fn body_dof_count(model: &Model, body: usize) -> usize {
    let weld_body = model.bodies[body].weld;
    model.bodies[weld_body]
        .joints
        .clone()
        .map(|joint| model.joints[joint].kind.widths().1)
        .sum()
}

pub(crate) fn integrate_pos(model: &Model, position: &mut [f64], velocity: &[f64], dt: f64) {
    integrate_positions(model, position, velocity, dt, None);
}

pub(crate) fn differentiate_pos(
    model: &Model,
    first: &[f64],
    second: &[f64],
    dt: f64,
    velocity: &mut [f64],
) {
    for joint in &model.joints {
        let mut q = joint.qpos;
        let mut v = joint.dof;
        let linear = match joint.kind {
            JointKind::Free => 3,
            JointKind::Ball => 0,
            _ => 1,
        };
        for _ in 0..linear {
            velocity[v] = (second[q] - first[q]) / dt;
            q += 1;
            v += 1;
        }
        if matches!(joint.kind, JointKind::Free | JointKind::Ball) {
            // MuJoCo conjugates the first quaternion and uses both inputs as
            // supplied. Normalization is a separate operation.
            let relative = raw_quaternion(&first[q..]).conjugate() * raw_quaternion(&second[q..]);
            let angular = quaternion_displacement(&relative) * (1. / dt);
            velocity[v..v + 3].copy_from_slice(angular.as_slice());
        }
    }
}

fn quaternion_displacement(quat: &Quaternion<f64>) -> Vec3 {
    let vector = Vec3::new(quat.i, quat.j, quat.k);
    let length = vector.norm();
    let mut angle = 2. * length.atan2(quat.w);
    if angle > std::f64::consts::PI {
        angle -= std::f64::consts::TAU;
    }
    let axis = if length < 1e-15 {
        Vec3::x()
    } else {
        vector / length
    };
    axis * angle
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
    normalize_mujoco_quaternion(UnitQuaternion::new_unchecked(raw_quaternion(position)))
}

fn raw_quaternion(position: &[f64]) -> Quaternion<f64> {
    let [w, x, y, z] = [position[0], position[1], position[2], position[3]];
    Quaternion::new(w, x, y, z)
}

fn normalize_mujoco_quaternion(rotation: UnitQuaternion<f64>) -> UnitQuaternion<f64> {
    let quaternion = rotation.quaternion();
    let [w, x, y, z] = [quaternion.w, quaternion.i, quaternion.j, quaternion.k];
    let length = ((w * w + x * x) + (y * y + z * z)).sqrt();
    if length < 1e-15 || !length.is_finite() {
        return UnitQuaternion::identity();
    }
    let mut quaternion = *quaternion;
    // MuJoCo's mju_normalize4 leaves quaternions within mjMINVAL of unit norm
    // unchanged, and rescales all others by the reciprocal norm.
    if (length - 1.).abs() > 1e-15 {
        quaternion *= 1. / length;
    }
    UnitQuaternion::new_unchecked(quaternion)
}

fn mujoco_quaternion_product(
    first: UnitQuaternion<f64>,
    second: UnitQuaternion<f64>,
) -> UnitQuaternion<f64> {
    let a = first.quaternion();
    let b = second.quaternion();
    UnitQuaternion::new_unchecked(Quaternion::new(
        (a.w * b.w - a.i * b.i) + (-a.j * b.j - a.k * b.k),
        (a.w * b.i + a.i * b.w) + (a.j * b.k - a.k * b.j),
        (a.w * b.j - a.i * b.k) + (a.j * b.w + a.k * b.i),
        (a.w * b.k + a.i * b.j) + (-a.j * b.i + a.k * b.w),
    ))
}

fn mujoco_axis_angle_quaternion(axis: Vec3, angle: f64) -> UnitQuaternion<f64> {
    if angle == 0. {
        return UnitQuaternion::identity();
    }
    let half_angle = angle * 0.5;
    let sine = half_angle.sin();
    UnitQuaternion::new_unchecked(Quaternion::new(
        half_angle.cos(),
        axis.x * sine,
        axis.y * sine,
        axis.z * sine,
    ))
}

fn mujoco_rotate_vector(rotation: UnitQuaternion<f64>, vector: Vec3) -> Vec3 {
    let q = rotation.quaternion();
    if q.w == 1. && q.i == 0. && q.j == 0. && q.k == 0. {
        return vector;
    }
    let temporary = Vec3::new(
        q.w * vector.x + q.j * vector.z - q.k * vector.y,
        q.w * vector.y + q.k * vector.x - q.i * vector.z,
        q.w * vector.z + q.i * vector.y - q.j * vector.x,
    );
    Vec3::new(
        vector.x + 2. * (q.j * temporary.z - q.k * temporary.y),
        vector.y + 2. * (q.k * temporary.x - q.i * temporary.z),
        vector.z + 2. * (q.i * temporary.y - q.j * temporary.x),
    )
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
    let rotation = read_quaternion(position);
    let q = rotation.quaternion();
    let [x, y, z] = [velocity[0], velocity[1], velocity[2]];
    let length = (x * x + y * y + z * z).sqrt();
    let angle = timestep * length;
    if angle == 0. {
        position.copy_from_slice(&[q.w, q.i, q.j, q.k]);
        return;
    }
    let axis = if length < 1e-15 {
        Vec3::x()
    } else {
        Vec3::new(x, y, z) * (1. / length)
    };
    let (sin, w) = (0.5 * angle).sin_cos();
    let [x, y, z]: [f64; 3] = (axis * sin).into();
    position.copy_from_slice(&[
        (q.w * w - q.i * x) + (-q.j * y - q.k * z),
        (q.w * x + q.i * w) + (q.j * z - q.k * y),
        (q.w * y - q.i * z) + (q.j * w + q.k * x),
        (q.w * z + q.i * y) + (-q.j * x + q.k * w),
    ]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Assets;

    #[test]
    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    fn world_geom_contacts_top_level_free_body_like_native() {
        let xml = r#"<mujoco>
            <worldbody>
                <geom name="ground" type="plane" size="0 0 .01"/>
                <body name="ball" pos="0 0 .09">
                    <freejoint/>
                    <geom name="ball_geom" type="sphere" size=".1"/>
                </body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let library = crate::native::Library::open_installed().unwrap();
        let native_model = library
            .load_bundle("world-parent-contact.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust_model = Model::from_xml(xml, &assets).unwrap();
        let mut native = native_model.make_data().unwrap();
        let mut rust = Data::new(&rust_model);
        native.forward();
        rust.forward(&rust_model).unwrap();
        assert_eq!(rust.contact_trace(), native.contact_trace());
        assert_eq!(rust.contact_trace().len(), 1);
    }

    #[test]
    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    fn interpolated_grid_metric_product_matches_upstream_block_kernel() {
        let xml = r#"<mujoco>
            <option integrator="discrete" solver="CG" iterations="4" tolerance="1e-10"/>
            <worldbody>
                <flexcomp name="surface" type="grid" dim="3" count="2 2 2"
                          spacing=".1 .08 .07" dof="trilinear" cellcount="1 1 1"
                          radius=".001" mass=".05">
                    <elasticity young="1000" poisson=".1" damping=".01"/>
                    <contact contype="0" conaffinity="0"/>
                </flexcomp>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let library = crate::native::Library::open_installed().unwrap();
        let native_model = library
            .load_bundle("interpolated-grid-metric.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust_model = Model::from_xml(xml, &assets).unwrap();
        let mut native = native_model.make_data().unwrap();
        let mut rust = Data::new(&rust_model);
        native.forward();
        rust.forward(&rust_model).unwrap();

        let rows = rust
            .simple_grid_metric_rows(&rust_model)
            .expect("fixture must use MuJoCo's simple interpolated-grid metric");
        assert!(!rows.is_empty());
        let nv = rust_model.dofs.len();
        let (row_adr, columns, qld, inverse_diagonal) =
            rust.factor_discrete_cg_preconditioner(&rust_model, &rust.mass);
        let mut rust_factor = vec![0.; nv * nv + nv];
        for row in 0..nv {
            for address in row_adr[row]..row_adr[row + 1] {
                rust_factor[row * nv + columns[address]] = qld[address];
            }
        }
        rust_factor[nv * nv..].copy_from_slice(&inverse_diagonal);
        let native_factor = native.cg_preconditioner_factor_trace();
        assert_eq!(native_factor.len(), rust_factor.len());
        for (index, (&native, &candidate)) in native_factor.iter().zip(&rust_factor).enumerate() {
            assert_eq!(
                native.to_bits(),
                candidate.to_bits(),
                "interpolated-grid qH factor differs at entry {index}: native {native:.17e}, Rust {candidate:.17e}"
            );
        }
        let rhs = native.effective_metric_rhs_trace();
        let expected_preconditioner = native.effective_preconditioner_trace(&rhs);
        let actual_preconditioner = rust.effective_pcg_preconditioner_trace();
        for (dof, (&upstream, &candidate)) in expected_preconditioner
            .iter()
            .zip(actual_preconditioner)
            .enumerate()
        {
            assert_eq!(
                upstream.to_bits(),
                candidate.to_bits(),
                "interpolated-grid preconditioner differs at DOF {dof}: native {upstream:.17e}, Rust {candidate:.17e}"
            );
        }
        let vector = native.smooth_acceleration_trace().to_vec();
        let expected = native.effective_metric_product_trace(&vector);
        let metric = rust.discrete_metric_without_grid.as_ref().unwrap();
        let physical_columns = (0..vector.len())
            .map(|row| {
                (0..row)
                    .filter(|&column| rust.mass[(row, column)] != 0.)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let delta_columns = (0..vector.len())
            .map(|row| {
                (0..vector.len())
                    .filter(|&column| metric[(row, column)] != rust.mass[(row, column)])
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut actual = rust.effective_metric_product(
            metric,
            &rust.mass,
            &physical_columns,
            &delta_columns,
            &vector,
        );
        rust.add_simple_grid_metric_product(&rows, &vector, &mut actual);
        for (dof, (&upstream, &candidate)) in expected.iter().zip(&actual).enumerate() {
            assert_eq!(
                upstream.to_bits(),
                candidate.to_bits(),
                "interpolated-grid effective metric product differs at DOF {dof}: native {upstream:.17e}, Rust {candidate:.17e}"
            );
        }
    }

    #[test]
    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    fn discrete_effective_pcg_product_matches_upstream_sparse_kernel() {
        let xml = r#"<mujoco>
            <option timestep="0.01" gravity="0 0 0" integrator="discrete"
                    solver="CG" iterations="8" tolerance="1e-12"/>
            <worldbody>
                <body>
                    <joint name="root" type="hinge" axis="0 0 1"/>
                    <geom type="capsule" fromto="0 0 0 .2 0 0" size=".04" mass="1"/>
                    <body pos=".2 0 0">
                        <joint name="spring" type="hinge" axis="0 1 0" stiffness="300" damping="2"/>
                        <geom type="capsule" fromto="0 0 0 .2 0 0" size=".03" mass=".6"/>
                    </body>
                </body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let library = crate::native::Library::open_installed().unwrap();
        let native_model = library
            .load_bundle("effective-pcg.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust_model = Model::from_xml(xml, &assets).unwrap();
        let mut native = native_model.make_data().unwrap();
        let mut rust = Data::new(&rust_model);
        native.forward();
        rust.forward(&rust_model).unwrap();

        let vector = [0.375, -0.8125];
        let expected = native.effective_metric_product_trace(&vector);
        let actual = rust.effective_pcg_product_trace(&vector);
        assert_eq!(expected.len(), vector.len());
        assert_eq!(actual.len(), vector.len());
        let physical_mass = native.mass_matrix_trace();
        let physical_product = (0..vector.len())
            .map(|row| {
                physical_mass[row * vector.len()..(row + 1) * vector.len()]
                    .iter()
                    .zip(vector)
                    .map(|(mass, value)| mass * value)
                    .sum::<f64>()
            })
            .collect::<Vec<_>>();
        assert!(
            expected
                .iter()
                .zip(&physical_product)
                .any(|(effective, physical)| (effective - physical).abs() > 1e-12),
            "fixture must exercise the discrete stiffness contribution"
        );
        for (dof, (expected, actual)) in expected.iter().zip(&actual).enumerate() {
            assert_eq!(
                expected.to_bits(),
                actual.to_bits(),
                "effective PCG product at DOF {dof}: native {expected:.17e}, Rust {actual:.17e}"
            );
        }
    }

    #[test]
    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    fn articulated_interpolated_flex_does_not_fold_its_diagonal_into_qh() {
        let xml = r#"<mujoco>
            <option timestep="0.01" gravity="0 0 -9.81" integrator="discrete"
                    solver="Newton" iterations="20" tolerance="1e-8"/>
            <worldbody>
                <body name="carrier">
                    <joint name="hinge" type="hinge" axis="0 1 0"/>
                    <geom type="box" size=".1 .1 .1" mass="1"/>
                    <flexcomp name="soft" type="grid" dim="3" count="2 2 2"
                              spacing=".1 .1 .1" dof="trilinear" cellcount="1 1 1"
                              radius=".001" mass=".5">
                        <elasticity young="1000" poisson=".1" damping=".05"/>
                        <contact contype="0" conaffinity="0"/>
                        <pin id="0"/>
                    </flexcomp>
                </body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let library = crate::native::Library::open_installed().unwrap();
        let native_model = library
            .load_bundle("articulated-interpolated-flex.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust_model = Model::from_xml(xml, &assets).unwrap();
        let mut native = native_model.make_data().unwrap();
        let mut rust = Data::new(&rust_model);
        native.forward();
        rust.forward(&rust_model).unwrap();

        let rhs = native.effective_metric_rhs_trace();
        let expected = native.effective_preconditioner_trace(&rhs);
        let actual = rust.effective_pcg_preconditioner_trace();
        assert_eq!(expected.len(), actual.len());
        let maximum_error = expected
            .iter()
            .zip(actual)
            .map(|(native, rust)| (native - rust).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            maximum_error < 2e-12,
            "preconditioner error {maximum_error:e}"
        );

        let native_smooth = native.smooth_acceleration_trace();
        let rust_smooth = rust.smooth_acceleration_trace();
        let maximum_smooth_error = native_smooth
            .iter()
            .zip(rust_smooth)
            .map(|(native, rust)| (native - rust).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            maximum_smooth_error < 2e-11,
            "smooth acceleration error {maximum_smooth_error:e}"
        );
    }

    #[test]
    #[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
    #[ignore = "requires pinned MuJoCo 4.0.1 shared library"]
    fn quaternion_position_integration_matches_upstream_bits() {
        let library = crate::native::Library::open_installed().unwrap();
        let cases = [
            (
                [0.9238795325112867, 0.0, 0.3826834323650898, 0.0],
                [0.000_123_456_789, -0.002_345_678_91, 0.000_000_001_7],
                0.006,
            ),
            (
                [0.7071067811865476, -0.7071067811865475, 0.0, 0.0],
                [0.25, -0.125, 0.03125],
                0.006,
            ),
            ([1.0, 0.0, 0.0, 0.0], [1.0e-8, -2.0e-8, 3.0e-8], 0.006),
        ];
        let mut cases = cases.into_iter().collect::<Vec<_>>();
        let mut seed = 0x6a09_e667_f3bc_c909_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / ((1_u64 << 53) as f64) * 2. - 1.
        };
        for index in 0..2048 {
            let quaternion = [next(), next(), next(), next()];
            let velocity = [next() * 10., next() * 10., next() * 10.];
            let timestep = [0.001, 0.006, 0.01][index % 3];
            cases.push((quaternion, velocity, timestep));
        }
        for (case, (mut rust, velocity, timestep)) in cases.into_iter().enumerate() {
            let mut upstream = rust;
            integrate_rotation(&mut rust, &velocity, timestep);
            library.integrate_quaternion(&mut upstream, &velocity, timestep);
            assert_eq!(
                rust.map(f64::to_bits),
                upstream.map(f64::to_bits),
                "quaternion integration differs in case {case}: q={rust:?}, native={upstream:?}"
            );
        }
    }

    #[test]
    fn position_impedance_uses_upstream_power_shortcuts_and_midpoint_branch() {
        let softness = Softness {
            reference: [0.02, 1.],
            impedance: [0.2, 0.8, 1., 0.5, 2.],
            margin: 0.,
        };
        for position in [0.37, 0.5, 0.61] {
            let y = if position <= 0.5 {
                (1. / 0.5) * (position * position)
            } else {
                1. - (1. / 0.5) * ((1. - position) * (1. - position))
            };
            let expected = 0.2 + y * (0.8 - 0.2);
            assert_eq!(
                Data::position_impedance(softness, position).to_bits(),
                expected.to_bits()
            );
        }
    }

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

    #[test]
    fn sparse_dot_matches_mujoco_four_lane_reduction_and_scalar_tail() {
        let row = [1.0e16, 1., -1.0e16, 1., 1.];
        let vector = [1.; 5];
        assert_eq!(mujoco_sparse_dot(0..5, &row, &vector), 3.);
    }

    #[test]
    fn island_solver_dots_use_packed_local_lane_alignment() {
        let compact = [1.0e8, 1., 0., 1.];
        let mut global = [0.; 5];
        global[1..].copy_from_slice(&compact);
        let compact_dot = mujoco_dot(&compact, &compact);
        let global_dot = mujoco_dot(&global, &global);
        assert_eq!(compact_dot, 1.0e16 + 2.);
        assert_eq!(global_dot, 1.0e16);
        assert_eq!(
            dense_island_dot(&[1, 2, 3, 4], &global, &global),
            compact_dot
        );

        // Dense products sum the tail before adding it to the lane reduction.
        let row = [1e16, 0., 0., 0., -1e16, 1.];
        let vector = [1.; 6];
        assert_eq!(dense_island_dot(&[0, 1, 2, 3, 4, 5], &row, &vector), 0.);
        assert_eq!(mujoco_sparse_dot(0..6, &row, &vector), 1.);

        #[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
        {
            let library = crate::native::Library::open_installed().unwrap();
            assert_eq!(compact_dot, library.dot(&compact, &compact));
        }
    }

    #[test]
    #[cfg(all(
        feature = "native-bindings",
        feature = "rust-engine",
        not(target_arch = "wasm32")
    ))]
    fn sparse_jacobian_products_match_upstream_kernel() {
        let mut xml = String::from(
            "<mujoco><option gravity=\"0 0 0\" jacobian=\"sparse\" solver=\"CG\"/>\
             <worldbody><geom name=\"floor\" type=\"plane\" size=\"1 1 .1\"/>\
             <body name=\"link0\" pos=\"0 0 .1\"><joint name=\"j0\" type=\"slide\" axis=\"0 0 1\"/>\
             <inertial pos=\"0 0 0\" mass=\".1\" diaginertia=\".001 .001 .001\"/>",
        );
        for index in 1..8 {
            xml.push_str(&format!(
                "<body name=\"link{index}\"><joint name=\"j{index}\" type=\"slide\" axis=\"0 0 1\"/>\
                 <inertial pos=\"0 0 0\" mass=\".1\" diaginertia=\".001 .001 .001\"/>"
            ));
        }
        xml.push_str("<geom name=\"tip\" type=\"sphere\" size=\".1\"/>");
        for _ in 0..7 {
            xml.push_str("</body>");
        }
        xml.push_str("</body></worldbody></mujoco>");

        let assets = Assets::new();
        let library = crate::native::Library::open_installed().unwrap();
        let native_model = library
            .load_bundle("sparse-jacobian.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust_model = Model::from_xml(&xml, &assets).unwrap();
        let mut native = native_model.make_data().unwrap();
        let mut rust = Data::new(&rust_model);
        native.forward();
        rust.forward(&rust_model).unwrap();

        let nv = rust.acceleration.len();
        let mut vectors = vec![vec![1.0e16, 1., -1.0e16, 1., 1., -1., 3., 2.]];
        for column in 0..nv {
            let mut basis = vec![0.; nv];
            basis[column] = 1.;
            vectors.push(basis);
        }
        for case in 0..16 {
            vectors.push(
                (0..nv)
                    .map(|index| (((index * 17 + case * 11) % 31) as f64 - 15.) * 0.125)
                    .collect(),
            );
        }
        for vector in vectors {
            let upstream = native.mul_jac_vec(&vector);
            for (row_index, row) in rust.jacobian.dense().chunks_exact(nv).enumerate() {
                let columns = rust
                    .constraint_columns
                    .get(row_index)
                    .expect("constraint sparsity should be initialized");
                let expected = mujoco_sparse_dot(columns.iter().copied(), row, &vector);
                assert_eq!(
                    expected.to_bits(),
                    upstream[row_index].to_bits(),
                    "sparse Jacobian product row {row_index}: Rust {expected:.17e}, upstream {:.17e}",
                    upstream[row_index]
                );
            }
        }
    }

    #[test]
    #[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
    fn newton_dot_matches_pinned_mujoco_reduction_bit_for_bit() {
        let library = crate::native::Library::open_installed().unwrap();
        let mut seed = 0x6a09_e667_f3bc_c909_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / ((1_u64 << 53) as f64) * 2. - 1.
        };

        for length in 0..=257 {
            let left: Vec<_> = (0..length)
                .map(|index| match index % 8 {
                    0 => 1.0e16,
                    1 => 1.,
                    2 => -1.0e16,
                    3 => -1.,
                    _ => next() * 1.0e5,
                })
                .collect();
            let right: Vec<_> = (0..length)
                .map(|index| match index % 5 {
                    0 => 1.,
                    1 => -1.,
                    _ => next(),
                })
                .collect();
            let rust = mujoco_dot(&left, &right);
            let upstream = library.dot(&left, &right);
            assert_eq!(
                rust.to_bits(),
                upstream.to_bits(),
                "dot product differs at length {length}: Rust {rust:.17e}, native {upstream:.17e}"
            );
        }
    }

    #[test]
    fn sparse_pair_dot_matches_transposed_jacobian_reduction() {
        let mut seed = 0xbb67_ae85_84ca_a73b_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / ((1_u64 << 53) as f64) * 2. - 1.
        };
        for length in 0..=257 {
            let row = (0..length)
                .map(|index| match index % 7 {
                    0 => 1.0e16,
                    1 => 1.,
                    2 => -1.0e16,
                    _ => next() * 1.0e5,
                })
                .collect::<Vec<_>>();
            let vector = (0..length)
                .map(|index| match index % 5 {
                    0 => 1.,
                    1 => -1.,
                    _ => next(),
                })
                .collect::<Vec<_>>();
            let expected = mujoco_sparse_dot(0..length, &row, &vector);
            let actual = mujoco_sparse_dot_pairs(row.iter().copied().zip(vector.iter().copied()));
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "sparse pair reduction differs at nnz {length}: {actual:.17e} vs {expected:.17e}"
            );
        }
    }

    #[test]
    #[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
    fn scalar_newton_hessian_matches_native_mass_and_constraint_curvature() {
        let xml = r#"<mujoco>
            <option timestep="0.01" gravity="0 0 0" solver="Newton" cone="elliptic"
                    iterations="8" tolerance="1e-12"/>
            <worldbody>
                <geom name="ground" type="plane" size="1 1 .1" condim="1"/>
                <body name="ball" pos="0 0 .09">
                    <joint name="vertical" type="slide" axis="0 0 1"/>
                    <geom name="sphere" size=".1" mass="1" condim="1"/>
                </body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let library = crate::native::Library::open_installed().unwrap();
        let native_model = library
            .load_bundle("scalar.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust_model = Model::from_xml(xml, &assets).unwrap();
        let mut native = native_model.make_data().unwrap();
        let mut rust = Data::new(&rust_model);
        native.forward();
        rust.forward(&rust_model).unwrap();

        let native_mass = native.mass_matrix_trace();
        let native_jacobian = native.constraint_jacobian_trace();
        let native_diagonal = native.constraint_diagonal_trace();
        assert_eq!(native_mass.len(), 1, "fixture should have one DOF");
        assert_eq!(
            native_diagonal.len(),
            1,
            "fixture should have one contact row"
        );
        assert_eq!(native_jacobian.len(), 1);
        assert!(native_diagonal[0] > 0., "contact should be quadratic");

        let expected =
            native_mass[0] + native_diagonal[0] * native_jacobian[0] * native_jacobian[0];
        assert_eq!(
            rust.primal_hessian_trace().len(),
            1,
            "Newton Hessian was not built"
        );
        let actual = rust.primal_hessian_trace()[0];
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "Rust Newton Hessian {actual:.17e} differs from native assembly {expected:.17e}"
        );
    }

    #[test]
    #[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
    fn sparse_jtj_accumulation_matches_native_kernel_bit_for_bit() {
        use std::{env, path::Path};

        type SparseSquare = unsafe extern "C" fn(
            *mut f64,
            i32,
            *const i32,
            *const i32,
            *const i32,
            *const i32,
            *const f64,
            *const i32,
            *const i32,
            *const i32,
            *const f64,
            *const i32,
            *const i32,
            *const i32,
            *const i32,
            *const f64,
            *mut crate::native_ffi::mjData_,
        );

        let Some(path) = env::var_os("MUJOCO_CORE_LIBRARY") else {
            return;
        };
        if !Path::new(&path).is_file() {
            return;
        }
        let library = unsafe { libloading::Library::new(path) }.unwrap();
        let sparse_square: SparseSquare =
            unsafe { *library.get(b"mju_sqrMatTDSparseNumeric\0").unwrap() };
        let model = crate::native::Library::open_installed()
            .unwrap()
            .load_bundle("jtj.xml", b"<mujoco><worldbody/></mujoco>", &Assets::new())
            .unwrap();
        let data = model.make_data().unwrap();

        let row_count = 24;
        let column_count = 12;
        let mut dense_jacobian = vec![0.0; row_count * column_count];
        let mut row_columns = vec![Vec::new(); row_count];
        let mut row_nnz = Vec::with_capacity(row_count);
        let mut row_adr = Vec::with_capacity(row_count);
        let mut column_indices = Vec::new();
        let mut values = Vec::new();
        for row in 0..row_count {
            row_adr.push(column_indices.len() as i32);
            for column in 0..column_count {
                if column < 5 || (row * 7 + column * 11) % 5 != 0 {
                    let value = (((row * 17 + column * 13) % 29) as f64 - 14.0) * 0.03125;
                    dense_jacobian[row * column_count + column] = value;
                    row_columns[row].push(column);
                    column_indices.push(column as i32);
                    values.push(value);
                }
            }
            row_nnz.push((column_indices.len() as i32) - row_adr[row]);
        }

        let mut transpose_rows = vec![Vec::<(usize, f64)>::new(); column_count];
        for row in 0..row_count {
            for &column in &row_columns[row] {
                transpose_rows[column].push((row, dense_jacobian[row * column_count + column]));
            }
        }
        let mut transpose_nnz = Vec::with_capacity(column_count);
        let mut transpose_adr = Vec::with_capacity(column_count);
        let mut transpose_columns = Vec::new();
        let mut transpose_values = Vec::new();
        for entries in &transpose_rows {
            transpose_adr.push(transpose_columns.len() as i32);
            transpose_nnz.push(entries.len() as i32);
            for &(row, value) in entries {
                transpose_columns.push(row as i32);
                transpose_values.push(value);
            }
        }
        let mut super_suffix = vec![0_i32; column_count];
        for row in (0..column_count - 1).rev() {
            let left = &transpose_rows[row];
            let right = &transpose_rows[row + 1];
            if left.len() == right.len() && left.iter().zip(right).all(|(a, b)| a.0 == b.0) {
                super_suffix[row] = super_suffix[row + 1] + 1;
            }
        }

        let diagonal = (0..row_count)
            .map(|row| match row % 7 {
                0 => 0.0,
                1 => 0.125,
                2 => 1.0e5,
                3 => 1.0e-6,
                _ => 0.25 + row as f64 * 0.03125,
            })
            .collect::<Vec<_>>();
        let result_nnz = (1..=column_count as i32).collect::<Vec<_>>();
        let mut result_adr = Vec::with_capacity(column_count);
        let mut result_columns = Vec::new();
        for row in 0..column_count {
            result_adr.push(result_columns.len() as i32);
            result_columns.extend((0..=row).map(|column| column as i32));
        }
        let mut native_result = vec![0.0; (column_count * (column_count + 1) / 2) as usize];
        unsafe {
            sparse_square(
                native_result.as_mut_ptr(),
                column_count as i32,
                result_nnz.as_ptr(),
                result_adr.as_ptr(),
                result_columns.as_ptr(),
                std::ptr::null(),
                values.as_ptr(),
                row_nnz.as_ptr(),
                row_adr.as_ptr(),
                column_indices.as_ptr(),
                transpose_values.as_ptr(),
                transpose_nnz.as_ptr(),
                transpose_adr.as_ptr(),
                transpose_columns.as_ptr(),
                super_suffix.as_ptr(),
                diagonal.as_ptr(),
                data.raw() as *const _ as *mut crate::native_ffi::mjData_,
            );
        }

        let mut rust_result = DMatrix::zeros(column_count, column_count);
        let mut jacobian = constraint_jacobian::ConstraintJacobian::default();
        jacobian.reset(column_count, true);
        for row in dense_jacobian.chunks_exact(column_count) {
            jacobian.push(row);
        }
        let mut island_jacobian = IslandJacobian::default();
        island_jacobian.build(
            &(0..row_count).collect::<Vec<_>>(),
            column_count,
            Some,
            &row_columns,
            &jacobian,
        );
        add_sparse_jtj_lower(
            &mut rust_result,
            &island_jacobian,
            &diagonal,
            column_count,
            &mut Vec::new(),
            &mut Vec::new(),
        );
        for row in 0..column_count {
            for column in 0..=row {
                let index = result_adr[row] as usize + column;
                let actual = rust_result[(row, column)];
                let expected = native_result[index];
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "J' diag J differs at ({row}, {column}): Rust={actual:.17e}, native={expected:.17e}"
                );
            }
        }
    }

    #[test]
    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    fn composite_rigid_body_mass_matrix_matches_native() {
        let xml = r#"<mujoco><option gravity="0 0 0"/>
            <worldbody>
                <body name="root" pos=".1 -.2 .3">
                    <joint name="root-hinge" type="hinge" axis=".2 .4 .7"/>
                    <geom type="box" size=".13 .07 .19" mass="1.3"
                          quat=".9238795325 0 0 .3826834324"/>
                    <body name="middle" pos=".2 .1 -.1" euler=".2 -.1 .3">
                        <joint name="middle-hinge" type="hinge" axis="-.3 .8 .1"/>
                        <geom type="capsule" fromto="0 0 0 .3 .1 .2" size=".06" mass=".7"/>
                        <body name="tip" pos=".3 .1 .2">
                            <joint name="tip-slide" type="slide" axis=".1 .7 -.4"/>
                            <geom type="ellipsoid" size=".08 .12 .17" mass=".4"/>
                        </body>
                    </body>
                </body>
                <body name="independent-root" pos="-.3 .2 .1">
                    <joint name="independent-hinge" type="hinge" axis=".4 .1 .8"/>
                    <geom type="sphere" size=".09" mass=".6"/>
                </body>
            </worldbody></mujoco>"#;
        let assets = Assets::new();
        let library = crate::native::Library::open_installed().unwrap();
        let native_model = library
            .load_bundle("crb-probe.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust_model = Model::from_xml(xml, &assets).unwrap();
        let mut native = native_model.make_data().unwrap();
        let mut rust = Data::new(&rust_model);
        native.forward();
        rust.forward(&rust_model).unwrap();

        let expected = native.mass_matrix_trace();
        let actual = rust.composite_mass_matrix(&rust_model);
        for row in 0..rust_model.nv {
            for column in 0..rust_model.nv {
                let native = expected[row * rust_model.nv + column];
                let candidate = actual[(row, column)];
                assert!(
                    native.to_bits() == candidate.to_bits(),
                    "CRB mass ({row}, {column}) differs: native {native:.17e}, Rust {candidate:.17e}"
                );
            }
        }
    }

    #[test]
    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    fn spatial_rne_bias_matches_native_for_free_and_ball_joints() {
        let xml = r#"<mujoco><option gravity="0.3 -1.2 -9.1"/>
            <worldbody>
                <body name="free-root" pos=".1 -.2 .3">
                    <freejoint/>
                    <inertial pos=".1 -.2 .05" mass="1.4" diaginertia=".13 .19 .27"
                              quat=".9238795325 .3826834324 0 0"/>
                    <body name="ball-child" pos=".2 .1 -.1" euler=".2 -.1 .3">
                        <joint name="ball" type="ball"/>
                        <inertial pos="-.05 .03 .08" mass=".7" diaginertia=".09 .14 .21"
                                  quat=".9659258263 0 .2588190451 0"/>
                        <geom type="sphere" size=".05" mass="0"/>
                    </body>
                </body>
            </worldbody></mujoco>"#;
        let assets = Assets::new();
        let library = crate::native::Library::open_installed().unwrap();
        let native_model = library
            .load_bundle("spatial-rne.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust_model = Model::from_xml(xml, &assets).unwrap();
        let mut native = native_model.make_data().unwrap();
        let mut rust = Data::new(&rust_model);
        let velocity = [0.2, -0.1, 0.4, 0.7, -0.3, 0.5, -0.6, 0.8, 0.25];
        native.set_state(crate::State::Velocity, &velocity).unwrap();
        rust.qvel.copy_from_slice(&velocity);
        native.forward();
        rust.forward(&rust_model).unwrap();

        let expected = native.smooth_force_components_trace();
        let expected = &expected[..rust_model.nv];
        for (dof, (&native_bias, &rust_bias)) in expected.iter().zip(&rust.bias).enumerate() {
            assert!(
                (native_bias - rust_bias).abs() < 1e-12,
                "RNE bias at DOF {dof}: native {native_bias:.17e}, Rust {rust_bias:.17e}"
            );
        }
    }

    #[test]
    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    fn sparse_sibling_contacts_skip_shared_dofs() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco><option jacobian="sparse" gravity="0 0 0"/>
            <worldbody><body>
                <joint type="slide" axis="0 0 1"/>
                <geom size=".01" mass="1" contype="0" conaffinity="0"/>
                <body pos="-.08 0 0"><joint type="slide" axis="1 0 0"/><geom size=".1" mass="1"/></body>
                <body pos=".08 0 0"><joint type="slide" axis="1 0 0"/><geom size=".1" mass="1"/></body>
            </body></worldbody></mujoco>"#;
        let assets = Assets::new();
        let library = crate::native::Library::open_installed().unwrap();
        let native_model = library
            .load_bundle("siblings.xml", xml.as_bytes(), &assets)
            .unwrap();
        let mut native = native_model.make_data().unwrap();
        native.fwd_position().unwrap();
        let model = Model::from_xml(xml, &assets).unwrap();
        let mut data = Data::new(&model);
        data.fwd_position(&model).unwrap();
        assert_eq!(data.ncon(), 1);
        assert_eq!(data.constraints.len(), 4);
        for (row, columns) in data.constraint_structural_columns.iter().enumerate() {
            assert_eq!(columns, &[1, 2]);
            assert_eq!(*columns, native.constraint_jacobian_columns_trace(row));
        }
    }

    #[test]
    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    fn sparse_contact_velocity_uses_structural_jacobian_columns() {
        let xml = r#"<mujoco><option jacobian="sparse" gravity="0 0 -9.81"/>
            <worldbody>
                <geom name="ground" type="plane" size="2 2 .1" condim="3"/>
                <body name="link0" pos="0 0 .09">
                    <joint name="hinge0" type="hinge" axis="1 0 0"/>
                    <geom type="sphere" size=".01" pos="0 0 .15" mass=".1"/>
                    <body name="link1" pos=".13 .02 0">
                        <joint name="hinge1" type="hinge" axis="0 1 0"/>
                        <geom type="sphere" size=".01" pos="0 0 .15" mass=".1"/>
                        <body name="link2" pos=".11 -.03 0">
                            <joint name="hinge2" type="hinge" axis="0 0 1"/>
                            <geom type="sphere" size=".01" pos="0 0 .15" mass=".1"/>
                            <body name="link3" pos=".09 .04 0">
                                <joint name="hinge3" type="hinge" axis="0 0 1"/>
                                <geom name="ball" type="sphere" size=".1" mass="1" condim="3"/>
                            </body>
                        </body>
                    </body>
                </body>
            </worldbody></mujoco>"#;
        let assets = Assets::new();
        let library = crate::native::Library::open_installed().unwrap();
        let native_model = library
            .load_bundle("sparse-contact-velocity.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust_model = Model::from_xml(xml, &assets).unwrap();
        let mut native = native_model.make_data().unwrap();
        let mut rust = Data::new(&rust_model);
        let velocity = [0.13, -0.21, 0.31, -0.47];
        native.set_state(crate::State::Velocity, &velocity).unwrap();
        rust.qvel.copy_from_slice(&velocity);
        native.forward();
        rust.forward(&rust_model).unwrap();

        let native_rows = native.constraint_position_velocity_trace();
        let rust_rows = rust.constraint_position_velocity_trace();
        assert!(
            !native_rows.0.is_empty(),
            "fixture should generate contacts"
        );
        let nv = rust_model.nv;
        assert!(
            rust.constraints
                .iter()
                .enumerate()
                .any(|(row, constraint)| {
                    constraint.kind.is_contact()
                        && rust.constraint_structural_columns[row]
                            .iter()
                            .any(|&column| rust.jacobian.dense()[row * nv + column] == 0.)
                }),
            "fixture should include zero-valued structural contact columns"
        );
        assert_eq!(native_rows.0.len(), rust_rows.0.len());
        assert_eq!(native_rows.1.len(), rust_rows.1.len());
        for (row, (native, rust)) in native_rows
            .0
            .iter()
            .zip(&rust_rows.0)
            .chain(native_rows.1.iter().zip(&rust_rows.1))
            .enumerate()
        {
            assert_eq!(
                native.to_bits(),
                rust.to_bits(),
                "sparse constraint row {row}: native {native:.17e}, Rust {rust:.17e}"
            );
        }
    }

    #[test]
    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    fn primal_sparse_mass_product_matches_native_with_identical_matrix() {
        let xml = r#"<mujoco><option gravity="0 0 0" jacobian="sparse"/>
            <worldbody>
                <body name="root" pos=".1 -.2 .3">
                    <joint name="root-hinge" type="hinge" axis=".2 .4 .7"/>
                    <geom type="box" size=".13 .07 .19" mass="1.3"/>
                    <body name="middle" pos=".2 .1 -.1" euler=".2 -.1 .3">
                        <joint name="middle-hinge" type="hinge" axis="-.3 .8 .1"/>
                        <geom type="capsule" fromto="0 0 0 .3 .1 .2" size=".06" mass=".7"/>
                        <body name="tip" pos=".3 .1 .2">
                            <joint name="tip-slide" type="slide" axis=".1 .7 -.4"/>
                            <geom type="ellipsoid" size=".08 .12 .17" mass=".4"/>
                        </body>
                    </body>
                </body>
            </worldbody></mujoco>"#;
        let assets = Assets::new();
        let library = crate::native::Library::open_installed().unwrap();
        let native_model = library
            .load_bundle("mass-product.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust_model = Model::from_xml(xml, &assets).unwrap();
        let mut native = native_model.make_data().unwrap();
        let mut rust = Data::new(&rust_model);
        native.forward();
        rust.forward(&rust_model).unwrap();

        // Isolate the sparse multiply from any upstream/Rust mass assembly
        // differences by feeding both kernels the same compiled matrix.
        let nv = rust_model.nv;
        let native_mass = native.mass_matrix_trace();
        for row in 0..nv {
            for column in 0..nv {
                rust.mass[(row, column)] = native_mass[row * nv + column];
            }
        }
        rust.index_primal_mass(None);
        let vector = (0..nv)
            .map(|index| match index % 6 {
                0 => 1.0e8,
                1 => 1.,
                2 => -1.0e8,
                3 => -1.,
                4 => 1.0e-8,
                _ => -1.0e-8,
            })
            .collect::<Vec<_>>();
        let expected = native.mass_product_trace(&vector);
        let actual = rust.primal_mass_product(&vector, None);
        for (dof, (expected, actual)) in expected.iter().zip(&actual).enumerate() {
            assert_eq!(
                expected.to_bits(),
                actual.to_bits(),
                "M*v differs at DOF {dof}: native {expected:.17e}, Rust {actual:.17e}"
            );
        }
        let island = (0..3).collect::<Vec<_>>();
        let local = rust.primal_island_mass_product(&island, &vector[..3]);
        for (dof, (expected, actual)) in expected[..3].iter().zip(local).enumerate() {
            assert_eq!(
                expected.to_bits(),
                actual.to_bits(),
                "packed-island M*v differs at DOF {dof}: native {expected:.17e}, Rust {actual:.17e}"
            );
        }
    }

    #[test]
    #[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
    fn elliptic_cone_hessian_matches_native_constraint_update_bits() {
        let xml = r#"<mujoco>
            <option timestep="0.01" gravity="0 0 0" solver="Newton" cone="elliptic"
                    iterations="4"/>
            <worldbody>
                <geom name="ground" type="plane" size="1 1 .1" condim="3"
                      friction="1 .2 .01"/>
                <body name="ball" pos="0 0 .09">
                    <freejoint/>
                    <geom name="sphere" size=".1" mass="1" condim="3"
                          friction="1 .2 .01"/>
                </body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let library = crate::native::Library::open_installed().unwrap();
        let native_model = library
            .load_bundle("cone.xml", xml.as_bytes(), &assets)
            .unwrap();
        let mut native = native_model.make_data().unwrap();
        native.forward();

        let (row, dimension, mu, friction) = native
            .contact_solver_parameters_trace()
            .into_iter()
            .find(|(row, dimension, _, _)| *row != usize::MAX && *dimension == 3)
            .expect("fixture should generate a condim=3 elliptic contact");
        assert!(mu > 0. && friction[0] > 0.);
        let diagonal = native.constraint_diagonal_trace();
        // Keep these in the cone's middle region while varying normal force
        // and tangent direction. This catches operation-order differences
        // that a single axis-aligned tangent does not expose.
        for (normal_dual, tangent_x, tangent_y) in [
            (1.0, 2.0, 0.0),
            (0.2, 1.1, 0.0),
            (0.35, 0.66, 0.88),
            (-0.1, -0.88, 0.66),
        ] {
            let mut residual = vec![0.; diagonal.len()];
            residual[row] = normal_dual / mu;
            residual[row + 1] = (tangent_x / mu) / friction[0];
            residual[row + 2] = (tangent_y / mu) / friction[1];
            native.update_constraints_for_trace(&residual);
            let native_hessian = native
                .contact_hessians_trace()
                .into_iter()
                .next()
                .expect("native contact Hessian is missing");
            assert_eq!(native_hessian.1, dimension);

            let mut block = Vec::with_capacity(dimension);
            for offset in 0..dimension {
                let kind = if offset == 0 {
                    ConstraintKind::EllipticContact { dimension, mu }
                } else {
                    ConstraintKind::EllipticFriction(friction[offset - 1])
                };
                block.push((
                    Constraint {
                        acceleration: 0.,
                        inverse_regularizer: diagonal[row + offset],
                        regularizer: 1. / diagonal[row + offset],
                        reference_scale: 1.,
                        position_gain: 0.,
                        velocity_gain: 0.,
                        surface_velocity: 0.,
                        spatial_bias: None,
                        approximate_weight: None,
                        adhesion_reference: 0.,
                        position: 0.,
                        velocity: 0.,
                        reference_velocity: 0.,
                        impedance: 0.,
                        source: crate::ConstraintSource::Internal,
                        #[cfg(test)]
                        contact_id: Some(0),
                        kind,
                        structural_trees: [0; 2],
                    },
                    residual[row + offset],
                ));
            }
            let rust = elliptic::evaluate(block.into_iter());
            let native_force = native.constraint_force_trace();
            for offset in 0..dimension {
                assert_eq!(
                    (-rust.gradient[offset]).to_bits(),
                    native_force[row + offset].to_bits(),
                    "Rust elliptic cone force differs from native at row {} for ({normal_dual}, {tangent_x}, {tangent_y})",
                    row + offset
                );
            }
            let rust_factor = factor_cone_hessian(&rust.hessian, dimension);
            let mut native_factor = native_hessian.2.clone();
            assert!(library.chol_factor(&mut native_factor, dimension) <= dimension as i32);
            for factor_row in 0..dimension {
                for column in 0..=factor_row {
                    assert_eq!(
                        rust_factor[(factor_row, column)].to_bits(),
                        native_factor[factor_row * dimension + column].to_bits(),
                        "Rust cone Cholesky differs from native at ({factor_row}, {column})"
                    );
                }
            }
            let rust_values: Vec<_> = (0..dimension)
                .flat_map(|r| (0..dimension).map(move |c| rust.hessian[(r, c)]))
                .collect();
            assert_eq!(
                rust_values
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                native_hessian
                    .2
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "Rust elliptic cone Hessian differs from native constraint update for ({normal_dual}, {tangent_x}, {tangent_y})"
            );
        }
    }

    #[test]
    fn simple_body_uses_fixed_reference_mass_after_rotation() {
        let mut model = Model::from_xml(
            r#"<mujoco><worldbody><body>
                <joint type="slide" axis="1 0 0"/>
                <joint type="slide" axis="0 1 0"/>
                <joint name="spin" type="hinge" axis="0 0 1"/>
                <geom type="ellipsoid" size=".025 .02 .015" contype="0" conaffinity="0"/>
            </body></worldbody>
            <actuator><motor joint="spin" armature=".000001" gear="2"/></actuator>
            </mujoco>"#,
            &Assets::new(),
        )
        .unwrap();
        let mut data = Data::new(&model);
        data.forward(&model).unwrap();
        let reference = data.mass.clone();
        assert!((reference[(2, 2)] - (6.440264939859077e-6 + 4e-6)).abs() < 1e-20);
        for angle in [0.1, -0.36, 0.8, 1.2] {
            data.qpos[2] = angle;
            data.forward(&model).unwrap();
            assert_eq!(data.mass, reference);
        }

        // An imported MJB supplies the diagonal including reflected armature.
        model.compiled_dof_m0 = Some(vec![2., 3., 4.]);
        let mut imported = Data::new(&model);
        imported.forward(&model).unwrap();
        assert_eq!(imported.mass.diagonal().as_slice(), &[2., 3., 4.]);
    }

    #[test]
    fn reference_sparse_ldlt_solves_ancestor_mass_matrix() {
        let model = Model::from_xml(
            r#"<mujoco><worldbody>
                <body><joint type="hinge" axis="0 0 1"/><geom type="sphere" size=".1" mass="1"/>
                    <body pos=".2 0 0"><joint type="hinge" axis="0 1 0"/><geom type="sphere" size=".1" mass=".7"/>
                        <body pos=".2 0 0"><joint type="hinge" axis="1 0 0"/><geom type="sphere" size=".1" mass=".4"/></body>
                    </body>
                </body>
            </worldbody></mujoco>"#,
            &Assets::new(),
        )
        .unwrap();
        let mut data = Data::new(&model);
        data.forward(&model).unwrap();
        let (row_adr, columns, qld, inverse_diagonal) = reference_ldlt(&data.mass, &model);
        for basis in 0..model.dofs.len() {
            let mut actual = vec![0.; model.dofs.len()];
            actual[basis] = 1.;
            reference_solve_ldlt(&row_adr, &columns, &qld, &inverse_diagonal, &mut actual);
            let expected = data
                .mass
                .clone()
                .lu()
                .solve(&{
                    let mut rhs = nalgebra::DVector::zeros(model.dofs.len());
                    rhs[basis] = 1.;
                    rhs
                })
                .unwrap();
            for (actual, expected) in actual.iter().zip(expected.iter()) {
                assert!((actual - expected).abs() < 1e-10);
            }
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

pub(crate) fn uses_dense_jacobian(model: &Model) -> bool {
    matches!(model.jacobian_mode, JacobianMode::Dense)
        || (matches!(model.jacobian_mode, JacobianMode::Auto) && model.nv < 60)
}

fn dense_island_dot(dofs: &[usize], row: &[f64], vector: &[f64]) -> f64 {
    if dofs.len() == row.len() {
        return mujoco_dot(row, vector);
    }
    dense_dot_products(dofs.len(), |i| {
        let dof = dofs[i];
        row[dof] * vector[dof]
    })
}

fn mujoco_dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    dense_dot_products(a.len(), |i| a[i] * b[i])
}

#[inline]
fn dense_dot_products(len: usize, product: impl Fn(usize) -> f64) -> f64 {
    let mut lanes = [0.; 4];
    let mut index = 0;
    while len >= 4 && index <= len - 4 {
        for lane in 0..4 {
            lanes[lane] += product(index + lane);
        }
        index += 4;
    }
    let mut result = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
    match len - index {
        3 => result += product(index) + product(index + 1) + product(index + 2),
        2 => result += product(index) + product(index + 1),
        1 => result += product(index),
        _ => {}
    }
    result
}

fn mujoco_dot6(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    // mji_dot6's grouping is distinct from the generic mju_dot reduction.
    ((a[0] * b[0] + a[2] * b[2]) + (a[1] * b[1] + a[3] * b[3])) + (a[4] * b[4] + a[5] * b[5])
}

fn mujoco_contact_projection(vector: &Vec3, direction: &Vec3) -> f64 {
    // Match mju_dot3's unconditional left-to-right three-term reduction.
    direction[0] * vector[0] + direction[1] * vector[1] + direction[2] * vector[2]
}

fn normalize_contact_frame_normal(normal: &mut Vec3) {
    // mj_setContact calls mju_makeFrame after narrowphase. That normalizes the
    // CCD witness normal a second time before storing or using the contact.
    let norm = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    if norm >= 1e-15 {
        let inverse = 1. / norm;
        normal[0] *= inverse;
        normal[1] *= inverse;
        normal[2] *= inverse;
    } else {
        *normal = Vec3::x();
    }
}

#[cfg(test)]
mod contact_frame_tests {
    use super::normalize_contact_frame_normal;
    use nalgebra::Vector3 as Vec3;

    #[test]
    fn native_ccd_contact_frame_normal_is_normalized_again() {
        let mut normal = Vec3::new(0., -0.98304626108446258, 0.18335770659521897);
        normalize_contact_frame_normal(&mut normal);
        assert_eq!(normal[0], 0.);
        assert!((normal[1] - -0.9830462610844628).abs() <= f64::EPSILON);
        assert!((normal[2] - 0.183357706595219).abs() <= f64::EPSILON);
    }

    #[test]
    fn undefined_contact_frame_normal_uses_upstream_x_axis_fallback() {
        let mut normal = Vec3::zeros();
        normalize_contact_frame_normal(&mut normal);
        assert_eq!(normal, Vec3::x());
    }
}

type MassFactor = (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>);

fn reference_ldlt(mass: &DMatrix<f64>, model: &Model) -> MassFactor {
    let nv = model.dofs.len();
    let mut parent = vec![-1i32; nv];
    let mut simple = vec![false; nv];
    for body in model.bodies.iter().skip(1) {
        let body_dofs = model.joints[body.joints.clone()]
            .iter()
            .map(|joint| joint.dofs().len())
            .sum::<usize>();
        let previous = body.ancestors.len().saturating_sub(body_dofs);
        let mut previous_dof = if previous == 0 {
            -1
        } else {
            body.ancestors[previous - 1] as i32
        };
        for joint in &model.joints[body.joints.clone()] {
            for dof in joint.dofs() {
                parent[dof] = previous_dof;
                previous_dof = dof as i32;
                simple[dof] = body.simple != 0;
            }
        }
    }
    sparse_ldlt_factor(mass, &parent, &simple)
}

fn reference_block_ldlt(
    global: &(Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>),
    dofs: &[usize],
) -> (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>) {
    let (global_row_adr, global_columns, global_factor, global_inverse_diagonal) = global;
    let mut global_to_local = vec![usize::MAX; global_inverse_diagonal.len()];
    for (local, &global) in dofs.iter().enumerate() {
        global_to_local[global] = local;
    }

    let mut row_adr = Vec::with_capacity(dofs.len() + 1);
    let mut columns = Vec::new();
    let mut factor = Vec::new();
    let mut inverse_diagonal = Vec::with_capacity(dofs.len());
    for (local_row, &global_row) in dofs.iter().enumerate() {
        row_adr.push(columns.len());
        for address in global_row_adr[global_row]..global_row_adr[global_row + 1] {
            let global_column = global_columns[address];
            let local_column = global_to_local[global_column];
            if local_column != usize::MAX {
                columns.push(local_column);
                factor.push(global_factor[address]);
            }
        }
        inverse_diagonal.push(global_inverse_diagonal[global_row]);
        debug_assert_eq!(columns.last(), Some(&local_row));
    }
    row_adr.push(columns.len());
    (row_adr, columns, factor, inverse_diagonal)
}

pub(super) fn sparse_ldlt_factor(
    mass: &DMatrix<f64>,
    parent: &[i32],
    simple: &[bool],
) -> (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>) {
    let nv = parent.len();
    let mut simple = simple.to_vec();
    let mut simple_run = 0usize;
    for is_simple in simple.iter_mut().rev() {
        simple_run = if *is_simple { simple_run + 1 } else { 0 };
        *is_simple = simple_run != 0;
    }

    let mut row_adr = Vec::with_capacity(nv);
    let mut row_columns = Vec::new();
    let mut qld = Vec::new();
    let mut inverse_diagonal = vec![0.; nv];
    for row in 0..nv {
        row_adr.push(row_columns.len());
        let mut columns = vec![row];
        if !simple[row] {
            let mut column = parent[row];
            while column >= 0 {
                columns.push(column as usize);
                column = parent[column as usize];
            }
        }
        columns.reverse();
        qld.extend(columns.iter().map(|&column| mass[(row, column)]));
        row_columns.extend(columns);
    }
    row_adr.push(qld.len());

    for row in (0..nv).rev() {
        let start = row_adr[row];
        let end = row_adr[row + 1] - 1;
        // Match mj_factorI: clamp non-positive or near-singular pivots before
        // computing the inverse diagonal. Most compiled inertias are safely
        // above this threshold, but preserving the clamp matters for the
        // reference inverse weights and singular-model behavior.
        if qld[end] < 1e-15 {
            qld[end] = 1e-15;
        }
        let inv_d = 1. / qld[end];
        inverse_diagonal[row] = inv_d;
        for address in (start..end).rev() {
            let ancestor = row_columns[address];
            let scale = -qld[address] * inv_d;
            let update_start = row_adr[ancestor];
            let update_len = row_adr[ancestor + 1] - update_start;
            let source = qld[start..start + update_len].to_vec();
            for (offset, value) in source.into_iter().enumerate() {
                qld[update_start + offset] += scale * value;
            }
        }
        for value in &mut qld[start..end] {
            *value *= inv_d;
        }
    }
    (row_adr, row_columns, qld, inverse_diagonal)
}

fn solve_lower_transpose(
    row_adr: &[usize],
    row_columns: &[usize],
    qld: &[f64],
    vector: &mut [f64],
) {
    for row in (0..vector.len()).rev() {
        let start = row_adr[row];
        let end = row_adr[row + 1];
        let value = vector[row];
        if value != 0. {
            for address in start..end - 1 {
                vector[row_columns[address]] -= qld[address] * value;
            }
        }
    }
}
pub(super) fn reference_solve_ldlt(
    row_adr: &[usize],
    row_columns: &[usize],
    qld: &[f64],
    inverse_diagonal: &[f64],
    vector: &mut [f64],
) {
    solve_lower_transpose(row_adr, row_columns, qld, vector);
    for (value, &inverse) in vector.iter_mut().zip(inverse_diagonal) {
        *value *= inverse;
    }
    for row in 0..vector.len() {
        let start = row_adr[row];
        let end = row_adr[row + 1];
        let nnz = end - start - 1;
        if nnz != 0 {
            let columns = &row_columns[start..start + nnz];
            let values = &qld[start..start + nnz];
            vector[row] -= reference_sparse_dot(columns, values, vector);
        }
    }
}

fn reference_sparse_dot(columns: &[usize], values: &[f64], vector: &[f64]) -> f64 {
    let mut lanes = [0.; 4];
    let mut index = 0;
    while index + 4 <= columns.len() {
        for lane in 0..4 {
            lanes[lane] += values[index + lane] * vector[columns[index + lane]];
        }
        index += 4;
    }
    let mut result = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
    while index < columns.len() {
        result += values[index] * vector[columns[index]];
        index += 1;
    }
    result
}

fn mujoco_sparse_dot(columns: impl Iterator<Item = usize>, row: &[f64], vector: &[f64]) -> f64 {
    let mut lanes = [0.; 4];
    let mut tail = [0.; 3];
    let mut columns = columns;
    let tail_len = loop {
        let mut products = [0.; 4];
        let mut count = 0;
        while count < 4 {
            let Some(column) = columns.next() else {
                break;
            };
            products[count] = row[column] * vector[column];
            count += 1;
        }
        if count == 4 {
            for lane in 0..4 {
                lanes[lane] += products[lane];
            }
        } else {
            tail[..count].copy_from_slice(&products[..count]);
            break count;
        }
    };
    let mut result = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
    for value in &tail[..tail_len] {
        result += value;
    }
    result
}

fn mujoco_sparse_dot_pairs(pairs: impl Iterator<Item = (f64, f64)>) -> f64 {
    let mut lanes = [0.; 4];
    let mut pairs = pairs;
    let mut vector_chunks = 0;
    loop {
        let mut products = [0.; 4];
        let mut count = 0;
        while count < 4 {
            let Some((left, right)) = pairs.next() else {
                break;
            };
            products[count] = left * right;
            count += 1;
        }
        if count == 4 {
            for lane in 0..4 {
                lanes[lane] += products[lane];
            }
            vector_chunks += 1;
        } else {
            // mju_dotSparse_avx reduces the vector lanes first, then adds its
            // scalar tail one product at a time.
            let mut result = if vector_chunks == 0 {
                0.
            } else {
                (lanes[0] + lanes[2]) + (lanes[1] + lanes[3])
            };
            for product in &products[..count] {
                result += product;
            }
            return result;
        }
    }
}

fn local_to_global_pose(parent: Pose, local: Pose) -> Pose {
    Pose::from_parts(
        Translation3::from(local_to_global_point(parent, local.translation.vector)),
        mujoco_quaternion_product(parent.rotation, local.rotation),
    )
}

fn local_to_global_point(parent: Pose, position: Vec3) -> Vec3 {
    let matrix = crate::collision::geometry_query::rotation_matrix(&parent);
    let offset = Vec3::new(
        matrix[(0, 0)] * position.x + matrix[(0, 1)] * position.y + matrix[(0, 2)] * position.z,
        matrix[(1, 0)] * position.x + matrix[(1, 1)] * position.y + matrix[(1, 2)] * position.z,
        matrix[(2, 0)] * position.x + matrix[(2, 1)] * position.y + matrix[(2, 2)] * position.z,
    );
    parent.translation.vector + offset
}

fn island_index(dofs: &[usize], indices: &[usize], dof: usize) -> Option<usize> {
    // Only the current island's entries are refreshed. Verify membership
    // against the island so an index from a prior island cannot be reused.
    let index = indices[dof];
    (dofs.get(index) == Some(&dof)).then_some(index)
}

/// Append the indices of entries whose bits are nonzero (so `-0.` counts),
/// in ascending order, skipping all-zero blocks.
fn push_nonzero_bit_columns(values: &[f64], columns: &mut Vec<usize>) {
    const BLOCK: usize = 8;
    let mut blocks = values.chunks_exact(BLOCK);
    let mut offset = 0;
    for block in &mut blocks {
        if block.iter().fold(0u64, |any, value| any | value.to_bits()) != 0 {
            columns.extend(
                (0..BLOCK)
                    .filter(|&j| block[j].to_bits() != 0)
                    .map(|j| offset + j),
            );
        }
        offset += BLOCK;
    }
    let tail = blocks.remainder();
    columns.extend(
        (0..tail.len())
            .filter(|&j| tail[j].to_bits() != 0)
            .map(|j| offset + j),
    );
}

/// Append the indices of nonzero entries in ascending order. Constraint rows
/// are dense over all DOFs but mostly zero, so all-zero blocks are skipped
/// with a check the compiler can vectorize.
fn push_nonzero_columns(values: &[f64], columns: &mut Vec<usize>) {
    const BLOCK: usize = 8;
    let mut blocks = values.chunks_exact(BLOCK);
    let mut offset = 0;
    for block in &mut blocks {
        if block.iter().fold(false, |any, &value| any | (value != 0.)) {
            columns.extend((0..BLOCK).filter(|&j| block[j] != 0.).map(|j| offset + j));
        }
        offset += BLOCK;
    }
    let tail = blocks.remainder();
    columns.extend(
        (0..tail.len())
            .filter(|&j| tail[j] != 0.)
            .map(|j| offset + j),
    );
}
