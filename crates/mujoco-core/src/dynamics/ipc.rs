//! Discrete IPC integration over the effective inertia and published contact rows.

use std::collections::BTreeMap;
use std::sync::Arc;

use parry3d_f64::{
    query::{ClosestPoints, details::closest_points_support_map_support_map},
    shape::{Ball, SharedShape, SupportMap},
};

use crate::{SensorStage, collision::Ellipsoid, user_sensor::UserSensorCallback};

use super::{
    Constraint, ConstraintKind, Data, JointKind, Model, Pose, Shape, Vec3,
    dual::read_primal_forces, integrate_positions,
};

mod flex_contact;
mod point_distance;

const BAND: f64 = 0.003;
const STANDOFF: f64 = 0.001;
const STIFFNESS_PER_MASS: f64 = 5e7;

pub(super) struct IpcState {
    pub(super) smooth_acceleration: Vec<f64>,
    multiplier: Vec<f64>,
    age: Vec<i32>,
}

impl IpcState {
    pub(super) fn new(model: &Model) -> Self {
        let count = model.flexes.last().map_or(0, |flex| flex.info.vertices.end);
        Self {
            smooth_acceleration: vec![0.; model.nv],
            multiplier: vec![0.; count],
            age: vec![0; count],
        }
    }
}

impl Model {
    pub(super) fn has_ipc_sheet(&self) -> bool {
        self.ipc && self.flexes.iter().any(|flex| flex.info.dimension == 2)
    }

    pub(super) fn ipc_vertex_geom(&self, id: usize) -> bool {
        let geom = &self.geoms[id];
        self.ipc
            && self.bodies[geom.body].weld == 0
            && matches!(
                geom.shape,
                Shape::Plane
                    | Shape::Sphere
                    | Shape::Capsule
                    | Shape::Cylinder
                    | Shape::Box
                    | Shape::Ellipsoid
                    | Shape::Mesh(_)
            )
    }
}

struct Vertex {
    id: usize,
    flex: usize,
    body: Option<usize>,
    point: Vec3,
    jacobian: Vec<(usize, Vec3)>,
    mass: f64,
    free: bool,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum ContactKey {
    Surface(usize, usize),
    VertexTriangle([usize; 4]),
    EdgeEdge([usize; 4]),
    CornerTriangle(usize, usize, [usize; 3]),
    StaticEdgeEdge(usize, usize, [usize; 2]),
}

#[derive(Clone)]
struct ContactPair {
    key: ContactKey,
    geometry: Option<StaticContact>,
    vertices: [usize; 4],
    count: usize,
    split: usize,
    normal: Vec3,
    weights: [f64; 4],
    origin_gap: f64,
    band: f64,
    detection_offset: f64,
    jacobian: Vec<(usize, f64)>,
    stiffness: f64,
    multiplier: f64,
    age: i32,
}

impl ContactPair {
    fn new(
        key: ContactKey,
        geometry: Option<StaticContact>,
        vertices: &[Vertex],
        model: &Model,
    ) -> Self {
        let (ids, count, split) = match key {
            ContactKey::Surface(_, vertex) => ([vertex; 4], 1, 1),
            ContactKey::VertexTriangle(ids) => (ids, 4, 1),
            ContactKey::EdgeEdge(ids) => (ids, 4, 2),
            ContactKey::CornerTriangle(_, _, [a, b, c]) => ([a, b, c, a], 3, 3),
            ContactKey::StaticEdgeEdge(_, _, [a, b]) => ([a, b, a, a], 2, 2),
        };
        let first_radius = model.flexes[vertices[ids[0]].flex].info.radius;
        let second_radius = if count == split {
            0.
        } else {
            model.flexes[vertices[ids[split]].flex].info.radius
        };
        let mass = ids[..count]
            .iter()
            .map(|&id| vertices[id].mass)
            .filter(|&mass| mass > 0.)
            .reduce(f64::min)
            .unwrap_or(1e-9);
        Self {
            key,
            geometry,
            vertices: ids,
            count,
            split,
            normal: Vec3::zeros(),
            weights: [0.; 4],
            origin_gap: 0.,
            band: BAND.min(if count == split {
                first_radius
            } else {
                first_radius.min(second_radius)
            }),
            detection_offset: first_radius + second_radius,
            jacobian: Vec::new(),
            stiffness: STIFFNESS_PER_MASS * mass,
            multiplier: 0.,
            age: 0,
        }
    }

    fn participants(&self) -> &[usize] {
        &self.vertices[..self.count]
    }

    fn seed(&mut self, ipc: &IpcState, vertices: &[Vertex]) {
        self.multiplier = self
            .participants()
            .iter()
            .map(|&id| ipc.multiplier[vertices[id].id])
            .fold(0., f64::max);
        self.age = self
            .participants()
            .iter()
            .map(|&id| ipc.age[vertices[id].id])
            .min()
            .unwrap();
    }

    fn standoff(&self) -> f64 {
        self.band.min(STANDOFF)
    }

    fn offset(&self, displacement: &[Vec3]) -> f64 {
        self.origin_gap + self.normal.dot(&self.weighted_displacement(displacement))
    }

    fn weighted_displacement(&self, displacement: &[Vec3]) -> Vec3 {
        self.participants()
            .iter()
            .zip(self.weights)
            .map(|(&id, weight)| weight * displacement[id])
            .sum()
    }

    fn coefficient(&self) -> f64 {
        let quiet = if self.age >= 0 {
            self.age
        } else {
            (-self.age - 6).max(0)
        };
        self.stiffness * 0.9_f64.powi(quiet)
    }

    fn residual(&self, displacement: &[Vec3]) -> f64 {
        self.offset(displacement) - self.standoff() - self.multiplier / self.stiffness
    }

    fn linearize(&mut self, vertices: &[Vertex], displacement: &[Vec3]) {
        let points = self
            .vertices
            .map(|id| vertices[id].point + displacement[id]);
        let (gap, normal, weights) = self.sample(points, true);
        self.weights = weights;
        self.origin_gap = gap - normal.dot(&self.weighted_displacement(displacement));
        self.normal = normal;
        self.jacobian.clear();
        for (index, weight) in self.vertices[..self.count].iter().zip(weights) {
            self.jacobian.extend(
                vertices[*index]
                    .jacobian
                    .iter()
                    .map(|&(dof, column)| (dof, weight * normal.dot(&column))),
            );
        }
    }

    fn sample(&self, points: [Vec3; 4], cutoff: bool) -> (f64, Vec3, [f64; 4]) {
        match &self.geometry {
            Some(StaticContact::Surface(surface)) => {
                let (mut gap, normal) = surface.sample(points[0]);
                // Native GJK distance queries use a cutoff for the contact proxy.
                if cutoff
                    && matches!(
                        surface.shape,
                        Shape::Cylinder | Shape::Ellipsoid | Shape::Mesh(_)
                    )
                    && gap > BAND + self.detection_offset
                {
                    gap = 1e30;
                }
                (gap, normal, [1., 0., 0., 0.])
            }
            Some(StaticContact::Corner(point, radius)) => {
                flex_contact::corner_triangle(*point, points, *radius)
            }
            Some(StaticContact::Edge(edge, radius)) => {
                flex_contact::static_edge_edge(*edge, points, *radius)
            }
            None => flex_contact::sample(self.key, points),
        }
    }

    fn near_sweep(&self, vertices: &[Vertex], from: &[Vec3], to: &[Vec3]) -> bool {
        let points = self.vertices.map(|id| vertices[id].point + from[id]);
        let gap = self.sample(points, false).0;
        if self.count == self.split {
            let travel = self
                .participants()
                .iter()
                .map(|&id| (to[id] - from[id]).norm())
                .fold(0., f64::max);
            return gap < self.detection_offset + self.band + travel;
        }
        let (first, second) = self.participants().split_at(self.split);
        let relative_travel = first
            .iter()
            .flat_map(|&a| {
                second
                    .iter()
                    .map(move |&b| ((to[a] - from[a]) - (to[b] - from[b])).norm())
            })
            .fold(0., f64::max);
        gap > 0. && gap < self.detection_offset + self.band + relative_travel
    }

    fn arrival(&self, vertices: &[Vertex], from: &[Vec3], to: &[Vec3]) -> (f64, Option<f64>) {
        let points = self.vertices.map(|id| vertices[id].point + from[id]);
        let movement = self.vertices.map(|id| to[id] - from[id]);
        let gap = self.sample(points, true).0;
        let (first, second) = movement[..self.count].split_at(self.split);
        let same_flex = self.geometry.is_none()
            && vertices[self.vertices[0]].flex == vertices[self.vertices[self.split]].flex;
        let mean = if same_flex {
            movement.iter().sum::<Vec3>() * 0.25
        } else {
            Vec3::zeros()
        };
        let max_travel = |side: &[Vec3]| {
            side.iter()
                .map(|motion| (motion - mean).norm())
                .fold(0., f64::max)
        };
        let bound = max_travel(first) + max_travel(second);
        if gap <= 0. || bound <= (0.8 * gap).max(1e-12) {
            return (gap, None);
        }
        let target = 0.2 * gap;
        let mut time = 0.;
        for _ in 0..32 {
            let advanced = std::array::from_fn(|i| points[i] + time * movement[i]);
            let remaining = self.sample(advanced, false).0 - target;
            if remaining <= 1e-9 * gap {
                break;
            }
            time += remaining / bound;
            if time >= 1. {
                return (gap, Some(1.));
            }
        }
        (gap, Some(time))
    }
}

#[derive(Clone)]
enum StaticContact {
    Surface(Arc<StaticSurface>),
    Corner(Vec3, f64),
    Edge([Vec3; 2], f64),
}

struct StaticSurface {
    shape: Shape,
    size: Vec3,
    pose: Pose,
    mesh: Option<SharedShape>,
    mesh_planes: Vec<(Vec3, f64)>,
    ccd_iterations: u32,
    ccd_tolerance: f64,
}

impl StaticSurface {
    fn new(model: &Model, id: usize, pose: Pose) -> Self {
        let geom = &model.geoms[id];
        let (mesh, mesh_planes) = if let Shape::Mesh(mesh) = geom.shape {
            let planes = model.mesh_frames[mesh]
                .polygons
                .iter()
                .map(|polygon| {
                    let first = model.meshes[mesh].vertices[polygon.vertices[0]]
                        .cast::<f32>()
                        .cast::<f64>();
                    (polygon.normal, polygon.normal.dot(&first))
                })
                .collect();
            (geom.collider.clone(), planes)
        } else {
            (None, Vec::new())
        };
        Self {
            shape: geom.shape,
            size: geom.size,
            pose,
            mesh,
            mesh_planes,
            ccd_iterations: model.ccd_iterations,
            ccd_tolerance: model.ccd_tolerance,
        }
    }

    fn sample(&self, world: Vec3) -> (f64, Vec3) {
        let delta = world - self.pose.translation.vector;
        if self.shape == Shape::Sphere {
            return (
                delta.norm() - self.size.x,
                delta.try_normalize(1e-12).unwrap_or_else(Vec3::z),
            );
        }
        let point = self.pose.rotation.inverse_transform_vector(&delta);
        let (gap, normal) = match self.shape {
            Shape::Plane => (point.z, Vec3::z()),
            Shape::Capsule => {
                let radial = Vec3::new(
                    point.x,
                    point.y,
                    point.z - point.z.clamp(-self.size.y, self.size.y),
                );
                (
                    radial.norm() - self.size.x,
                    radial.try_normalize(1e-12).unwrap_or_else(Vec3::x),
                )
            }
            Shape::Box => {
                let exterior = point - point.zip_map(&self.size, |p, size| p.clamp(-size, size));
                let distance = exterior.norm();
                if distance > 0. {
                    (distance, exterior / distance)
                } else {
                    let face = self.size - point.abs();
                    let axis = (0..3).min_by(|&a, &b| face[a].total_cmp(&face[b])).unwrap();
                    let mut normal = Vec3::zeros();
                    normal[axis] = if point[axis] > 0. { 1. } else { -1. };
                    (-face[axis], normal)
                }
            }
            Shape::Cylinder => {
                let radial = Vec3::new(point.x, point.y, 0.);
                let side = radial.norm() - self.size.x;
                let end = point.z.abs() - self.size.y;
                let side_normal = radial.try_normalize(1e-12).unwrap_or_else(Vec3::x);
                let end_normal = Vec3::z() * if point.z >= 0. { 1. } else { -1. };
                let distance = side.max(0.).hypot(end.max(0.));
                if distance > 0. {
                    (
                        distance,
                        (side_normal * side.max(0.) + end_normal * end.max(0.)) / distance,
                    )
                } else if side > end {
                    (side, side_normal)
                } else {
                    (end, end_normal)
                }
            }
            Shape::Ellipsoid => {
                let scaled = point.component_div(&self.size);
                let norm = scaled.norm();
                if let Some((gap, normal)) = point_distance::outside(
                    world,
                    self.pose.translation.vector,
                    |direction| {
                        Ellipsoid(self.size)
                            .support_point(&self.pose, &direction)
                            .coords
                    },
                    self.ccd_tolerance,
                    self.ccd_iterations,
                ) {
                    return (gap, normal);
                } else {
                    let normal = scaled
                        .component_div(&self.size)
                        .try_normalize(1e-12)
                        .unwrap_or_else(Vec3::z);
                    ((norm - 1.) * self.size.min(), normal)
                }
            }
            Shape::Mesh(_) => {
                let face = self
                    .mesh_planes
                    .iter()
                    .map(|&(normal, distance)| (normal.dot(&point) - distance, normal))
                    .reduce(|a, b| if b.0 > a.0 { b } else { a })
                    .unwrap_or((1e30, Vec3::z()));
                if face.0 > 0. {
                    self.mesh
                        .as_ref()
                        .and_then(|shape| convex_point_distance(shape.as_support_map()?, point))
                        .unwrap_or(face)
                } else {
                    face
                }
            }
            _ => unreachable!("IPC static primitive"),
        };
        (gap, self.pose.rotation * normal)
    }
}

fn convex_point_distance(shape: &dyn SupportMap, point: Vec3) -> Option<(f64, Vec3)> {
    let pose = Pose::translation(point.x, point.y, point.z);
    let ClosestPoints::WithinMargin(nearest, _) =
        closest_points_support_map_support_map(&pose, shape, &Ball::new(0.), f64::INFINITY)
    else {
        return None;
    };
    let delta = point - nearest.coords;
    let distance = delta.norm();
    (distance > 1e-12).then(|| (distance, delta / distance))
}

impl Data {
    pub(super) fn ipc_step(
        &mut self,
        model: &Model,
        callback: Option<&mut UserSensorCallback>,
    ) -> Result<(), String> {
        let mut ipc = self.ipc.take().expect("IPC state");
        let result = self.ipc_endpoint(model, &mut ipc);
        self.ipc = Some(ipc);
        let velocity = result?;
        let time = self.time;
        let dt = model.timestep;

        for ((acceleration, &before), &after) in self.qacc.iter_mut().zip(&self.qvel).zip(&velocity)
        {
            *acceleration = (after - before) / dt;
        }
        if !self.constraints.is_empty() {
            self.dual_force.resize(self.constraints.len(), 0.);
            read_primal_forces(
                &self.constraints,
                &self.rows,
                &self.qacc,
                &mut self.dual_force,
            );
        }
        if model.has_ipc_sheet() && model.sensors_enabled && !model.sensors.is_empty() {
            self.update_sensors(
                model,
                self.energy[1],
                None,
                SensorStage::Acceleration,
                SensorStage::Acceleration,
                callback.is_some(),
            )?;
            if let Some(callback) = callback {
                self.update_user_sensors(model, callback, &[SensorStage::Acceleration]);
            }
        }
        self.prepare_sensor_history(model)?;
        self.record_controls(model, time);
        self.commit_sensor_history(model, time);
        self.advance_activation(model, None);
        self.qvel = velocity;
        integrate_positions(model, &mut self.qpos, &self.qvel, dt, None);
        self.check_state()?;
        self.advance_plasticity(model, None);
        self.time += dt;
        self.kinematics(model);
        Ok(())
    }

    fn ipc_endpoint(&mut self, model: &Model, ipc: &mut IpcState) -> Result<Vec<f64>, String> {
        if self.qvel.is_empty() {
            return Ok(Vec::new());
        }
        let vertices = self.ipc_vertices(model)?;
        let contacts_enabled = model.contacts.enabled && model.constraints_enabled;
        let mut surfaces = Vec::new();
        if contacts_enabled {
            for (geom_id, geom) in model.geoms.iter().enumerate() {
                if !model.ipc_vertex_geom(geom_id) || (geom.contype == 0 && geom.conaffinity == 0) {
                    continue;
                }
                let surface =
                    Arc::new(StaticSurface::new(model, geom_id, self.geom_poses[geom_id]));
                for (vertex_id, vertex) in vertices.iter().enumerate() {
                    let flex = &model.flexes[vertex.flex];
                    if vertex.jacobian.is_empty()
                        || !flex.contact.overlaps([geom.contype, geom.conaffinity])
                    {
                        continue;
                    }
                    surfaces.push(ContactPair::new(
                        ContactKey::Surface(geom_id, vertex_id),
                        Some(StaticContact::Surface(Arc::clone(&surface))),
                        &vertices,
                        model,
                    ));
                }
            }
        }
        let topology =
            flex_contact::Topology::new(model, &vertices, &self.geom_poses, contacts_enabled);
        let candidates = |from: &[Vec3], to: &[Vec3]| {
            let mut candidates = topology.candidates(model, &vertices, from, to);
            candidates.extend(
                surfaces
                    .iter()
                    .filter(|pair| pair.near_sweep(&vertices, from, to))
                    .cloned(),
            );
            candidates
        };

        let dt = model.timestep;
        let predictor: Vec<_> = self
            .qvel
            .iter()
            .zip(&ipc.smooth_acceleration)
            .map(|(&v, &a)| v + dt * a)
            .collect();
        let predicted = displacements(&vertices, &predictor, dt);
        let n = self.qvel.len();
        let native_rows = self.constraints.len();
        let mut committed = vec![Vec3::zeros(); vertices.len()];
        let mut active: BTreeMap<_, _> = candidates(&committed, &predicted)
            .into_iter()
            .map(|mut pair| {
                pair.seed(ipc, &vertices);
                (pair.key, pair)
            })
            .collect();
        let mut velocity = vec![0.; n];
        let mut swept_roots = vec![false; n];
        for vertex in &vertices {
            for &(dof, _) in &vertex.jacobian {
                swept_roots[self.dof_roots[dof]] = true;
                if vertex.free && active.is_empty() {
                    velocity[dof] = predictor[dof];
                }
            }
        }
        let mut accepted = velocity.clone();
        let mut progress = 0.;
        let mut stalled = 0;
        let warmstart = self.warmstart.clone();

        for _ in 0..1024 {
            for pair in active.values_mut() {
                pair.linearize(&vertices, &committed);
            }
            let result = self.ipc_proposal(
                model,
                &vertices,
                &active,
                &predicted,
                &velocity,
                native_rows,
            );
            self.constraints.truncate(native_rows);
            self.rows.truncate(native_rows * n);
            self.warmstart.copy_from_slice(&warmstart);
            let proposal = result?;
            let direction: Vec<_> = proposal
                .iter()
                .zip(&velocity)
                .map(|(&to, &from)| to - from)
                .collect();
            let converged = direction.iter().all(|entry| entry.abs() <= 0.05);
            let objective = self.ipc_merit(model, ipc, &active, &vertices, &velocity);
            let mut alpha = 1.;
            let mut trial = velocity.clone();
            for _ in 0..8 {
                for ((trial, &v), &change) in trial.iter_mut().zip(&velocity).zip(&direction) {
                    *trial = v + alpha * change;
                }
                if converged
                    || self.ipc_merit(model, ipc, &active, &vertices, &trial) <= objective + 1e-12
                {
                    break;
                }
                alpha *= 0.5;
            }
            velocity = trial;
            let position = displacements(&vertices, &velocity, dt);

            for pair in active.values_mut() {
                let gap = pair.offset(&position) - pair.standoff();
                if gap > pair.multiplier / pair.stiffness {
                    pair.multiplier = 0.;
                    pair.age = if pair.age >= 0 {
                        pair.age + 1
                    } else {
                        pair.age - 1
                    };
                } else {
                    pair.multiplier -= gap * pair.stiffness;
                    pair.age = if pair.age == 0 || pair.age > 5 { 0 } else { -1 };
                }
            }
            active.retain(|_, pair| !(pair.age > 25 || (pair.multiplier <= 0. && pair.age < -44)));
            for vertex in &vertices {
                ipc.multiplier[vertex.id] = 0.;
            }
            for pair in active.values() {
                for &participant in pair.participants() {
                    let id = vertices[participant].id;
                    ipc.multiplier[id] = ipc.multiplier[id].max(pair.multiplier);
                }
            }
            for vertex in &vertices {
                let age = &mut ipc.age[vertex.id];
                *age = if ipc.multiplier[vertex.id] > 0. {
                    if *age == 0 || *age > 5 { 0 } else { -1 }
                } else if *age >= 0 {
                    age.saturating_add(1)
                } else {
                    age.saturating_sub(1)
                };
            }

            let fraction = merge_swept_contacts(
                candidates(&committed, &position),
                &mut active,
                ipc,
                &vertices,
                &committed,
                &position,
            );
            for (dof, accepted) in accepted.iter_mut().enumerate() {
                if !swept_roots[self.dof_roots[dof]] {
                    *accepted = velocity[dof];
                } else if fraction > 1e-6 {
                    *accepted += fraction * (velocity[dof] - *accepted);
                }
            }
            committed = displacements(&vertices, &accepted, dt);
            progress += (1. - progress) * fraction;
            if progress >= 1. - 1e-6 && (alpha >= 1. - 1e-9 || converged) {
                break;
            }
            stalled = if fraction > 1e-6 { 0 } else { stalled + 1 };
            if stalled >= 64 {
                break;
            }
        }

        Ok(accepted)
    }

    fn ipc_vertices(&self, model: &Model) -> Result<Vec<Vertex>, String> {
        let mut vertices = Vec::new();
        let mut vertices_per_body = vec![0; model.bodies.len()];
        let mut pinned_per_body = vec![0; model.bodies.len()];
        for &(body, _) in model
            .flexes
            .iter()
            .filter(|flex| flex.grid.is_none())
            .flat_map(|flex| &flex.vertices)
        {
            vertices_per_body[body] += 1;
        }
        for (id, flex) in model
            .flexes
            .iter()
            .enumerate()
            .filter(|(_, flex)| flex.info.dimension == 2)
        {
            if flex.grid.is_some() {
                // Native IPC resolves contact at the interpolated surface built during forward
                // kinematics, treating those vertices as fixed during the sweep. The lattice
                // nodes advance through the articulated part of the discrete solve.
                vertices.extend(flex.info.vertices.clone().map(|vertex| Vertex {
                    id: vertex,
                    flex: id,
                    body: None,
                    point: self.flex_positions[vertex],
                    jacobian: Vec::new(),
                    mass: 0.,
                    free: false,
                }));
                continue;
            }
            for (local, &(body, offset)) in flex.vertices.iter().enumerate() {
                let vertex = flex.info.vertices.start + local;
                let point = self.flex_positions[vertex];
                let joints = &model.joints[model.bodies[body].joints.clone()];
                let free = joints.len() == 3
                    && joints.iter().all(|joint| joint.kind == JointKind::Slide)
                    && offset == Vec3::zeros()
                    && vertices_per_body[body] == 1;
                let dofs = &model.bodies[body].ancestors;
                if free && dofs.len() != 3 {
                    return Err("IPC free vertices require a fixed slide frame".into());
                }
                if dofs.iter().any(|&dof| !self.linear_dofs[dof]) {
                    return Err(
                        "IPC vertices can only be pinned to static or translating bodies".into(),
                    );
                }
                if !free && !dofs.is_empty() {
                    pinned_per_body[body] += 1;
                }
                let mass = if free {
                    self.mass[(dofs[0], dofs[0])]
                } else {
                    0.
                };
                let jacobian = dofs
                    .iter()
                    .map(|&dof| (dof, self.jacobian_column(dof, point).0))
                    .collect();
                vertices.push(Vertex {
                    id: vertex,
                    flex: id,
                    body: Some(body),
                    point,
                    jacobian,
                    mass,
                    free,
                });
            }
        }
        if pinned_per_body.iter().any(|&count| count != 0) {
            let subtree_masses = model.subtree_masses();
            for vertex in &mut vertices {
                if let Some(body) = vertex.body
                    && !vertex.free
                    && !vertex.jacobian.is_empty()
                {
                    vertex.mass = subtree_masses[body] / pinned_per_body[body] as f64;
                }
            }
        }
        Ok(vertices)
    }

    fn ipc_proposal(
        &mut self,
        model: &Model,
        vertices: &[Vertex],
        pairs: &BTreeMap<ContactKey, ContactPair>,
        predictor: &[Vec3],
        velocity: &[f64],
        native_rows: usize,
    ) -> Result<Vec<f64>, String> {
        let n = self.qvel.len();
        let dt = model.timestep;
        let here = displacements(vertices, velocity, dt);
        let mut working: Vec<_> = pairs
            .values()
            .map(|pair| pair.residual(predictor) < 0. || pair.residual(&here) < 0.)
            .collect();
        loop {
            self.constraints.truncate(native_rows);
            self.rows.truncate(native_rows * n);
            for (pair, &enabled) in pairs.values().zip(&working) {
                if !enabled {
                    continue;
                }
                let row_start = self.rows.len();
                self.rows.resize(row_start + n, 0.);
                for &(dof, jacobian) in &pair.jacobian {
                    self.rows[row_start + dof] += dt * dt * jacobian;
                }
                let motion = pair
                    .jacobian
                    .iter()
                    .map(|&(dof, jacobian)| jacobian * self.qvel[dof])
                    .sum::<f64>();
                self.constraints.push(Constraint {
                    acceleration: pair.standoff() + pair.multiplier / pair.stiffness
                        - pair.origin_gap
                        - dt * motion,
                    inverse_regularizer: pair.coefficient() / (dt * dt),
                    reference_scale: 1.,
                    kind: ConstraintKind::FrictionlessContact,
                    structural_trees: [0; 2],
                });
            }
            self.solve_discrete_rows(model, true)?;
            let proposal: Vec<_> = self
                .qvel
                .iter()
                .zip(&self.acceleration)
                .map(|(&v, &a)| v + dt * a)
                .collect();
            let points = displacements(vertices, &proposal, dt);
            let mut added = false;
            for (pair, enabled) in pairs.values().zip(&mut working) {
                if !*enabled && pair.residual(&points) < -1e-8 {
                    *enabled = true;
                    added = true;
                }
            }
            if !added {
                return Ok(proposal);
            }
            self.warmstart.copy_from_slice(&self.acceleration);
        }
    }

    fn ipc_merit(
        &self,
        model: &Model,
        ipc: &IpcState,
        pairs: &BTreeMap<ContactKey, ContactPair>,
        vertices: &[Vertex],
        velocity: &[f64],
    ) -> f64 {
        let dt = model.timestep;
        let acceleration: Vec<_> = velocity
            .iter()
            .zip(&self.qvel)
            .map(|(&trial, &before)| (trial - before) / dt)
            .collect();
        let delta: Vec<_> = acceleration
            .iter()
            .zip(&ipc.smooth_acceleration)
            .map(|(&a, &b)| a - b)
            .collect();
        let metric = self.discrete_metric.as_ref().unwrap();
        let inertia = 0.5
            * delta
                .iter()
                .zip(metric.row_iter())
                .map(|(&a, row)| a * row.iter().zip(&delta).map(|(&m, &b)| m * b).sum::<f64>())
                .sum::<f64>();
        let points = displacements(vertices, velocity, dt);
        let contact = pairs
            .values()
            .map(|pair| 0.5 * pair.coefficient() * pair.residual(&points).min(0.).powi(2))
            .sum::<f64>();
        (inertia + self.constraint_cost(&acceleration)) * dt * dt + contact
    }
}

fn displacements(vertices: &[Vertex], velocity: &[f64], dt: f64) -> Vec<Vec3> {
    vertices
        .iter()
        .map(|vertex| {
            dt * vertex
                .jacobian
                .iter()
                .map(|&(dof, jacobian)| jacobian * velocity[dof])
                .sum::<Vec3>()
        })
        .collect()
}

fn merge_swept_contacts(
    candidates: Vec<ContactPair>,
    active: &mut BTreeMap<ContactKey, ContactPair>,
    ipc: &IpcState,
    vertices: &[Vertex],
    from: &[Vec3],
    to: &[Vec3],
) -> f64 {
    let mut first = vec![1_f64; vertices.len()];
    let mut arrivals = Vec::new();
    for pair in candidates {
        let (gap, time) = pair.arrival(vertices, from, to);
        if gap <= 0. {
            arrivals.push((pair, None));
        } else if let Some(time) = time {
            for &id in pair.participants() {
                first[id] = first[id].min(time);
            }
            arrivals.push((pair, Some(time)));
        }
    }
    for (mut pair, time) in arrivals {
        if time.is_none_or(|time| {
            pair.participants()
                .iter()
                .any(|&id| time <= first[id] + 1e-12)
        }) {
            active.entry(pair.key).or_insert_with(|| {
                pair.seed(ipc, vertices);
                pair
            });
        }
    }
    first.into_iter().fold(1., f64::min)
}

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
mod tests {
    use crate::{Assets, Model, native::Library};

    #[test]
    fn ipc_interpolated_shell_matches_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
          <option integrator="discrete" timestep=".002" gravity="0 0 0" tolerance="1e-12">
            <flag ipc="enable"/>
          </option>
          <worldbody>
            <geom type="plane" size="0 0 .05"/>
            <flexcomp name="shell" type="grid" dim="2" count="3 3 1" spacing=".05 .05 .05"
                      dof="trilinear" cellcount="1 1 1" radius=".004" mass=".08" pos="0 0 .025"
                      euler="6 11 -3">
              <contact selfcollide="none"/>
              <elasticity young="110" poisson=".27" thickness=".004" elastic2d="stretch"/>
            </flexcomp>
          </worldbody>
        </mujoco>"#;
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        let native = library
            .load_bundle("shell.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
        let imported =
            Model::from_bytes("shell.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
        for (case, native, rust) in [
            ("XML", &native, &rust),
            ("Rust MJB", &exported, &rust),
            ("native MJB", &native, &imported),
        ] {
            let mut native = native.make_data().unwrap();
            let mut rust = rust.make_data().unwrap();
            assert_eq!(native.qvel().len(), rust.qvel().len());
            for dof in (2..native.qvel().len()).step_by(3) {
                native.qvel_mut()[dof] = -0.7;
                rust.qvel_mut()[dof] = -0.7;
            }
            for step in 1..=24 {
                native.step();
                rust.step().unwrap();
                assert_eq!(native.contact_count(), 0);
                for dof in (2..native.qvel().len()).step_by(3) {
                    let expected = -0.7 * 0.002 * f64::from(step);
                    assert!((native.qpos()[dof] - expected).abs() < 1e-10);
                    assert!(
                        (rust.qpos()[dof] - native.qpos()[dof]).abs() < 1e-10,
                        "{case}, step {step}, DOF {dof}"
                    );
                    assert!(
                        (rust.qvel()[dof] - native.qvel()[dof]).abs() < 1e-9,
                        "{case}, step {step}, DOF {dof}"
                    );
                }
            }
        }
    }

    #[test]
    fn ipc_direct_flex_can_contact_an_interpolated_shell() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
          <option integrator="discrete" timestep=".002" gravity="0 0 0" tolerance="1e-12">
            <flag ipc="enable"/>
          </option>
          <worldbody>
            <flexcomp name="shell" type="grid" dim="2" count="3 3 1" spacing=".05 .05 .05"
                      dof="trilinear" cellcount="1 1 1" radius=".004" mass=".08" euler="6 11 -3">
              <contact selfcollide="none"/>
              <elasticity young="110" poisson=".27" thickness=".004" elastic2d="stretch"/>
            </flexcomp>
            <flexcomp name="patch" type="grid" dim="2" count="2 2 1" spacing=".015 .015 .015"
                      radius=".004" mass=".06" pos=".007 .011 .016">
              <contact selfcollide="none"/>
            </flexcomp>
          </worldbody>
        </mujoco>"#;
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        let native = library
            .load_bundle("sheets.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
        let imported =
            Model::from_bytes("sheets.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
        for (case, native, rust) in [
            ("XML", &native, &rust),
            ("Rust MJB", &exported, &rust),
            ("native MJB", &native, &imported),
        ] {
            let first_patch = 8 * 3;
            let mut native = native.make_data().unwrap();
            let mut rust = rust.make_data().unwrap();
            assert_eq!(native.qvel().len(), first_patch + 4 * 3);
            assert_eq!(rust.qvel().len(), native.qvel().len());
            for dof in (first_patch + 2..native.qvel().len()).step_by(3) {
                native.qvel_mut()[dof] = -0.7;
                rust.qvel_mut()[dof] = -0.7;
            }
            let mut impulse_seen = false;
            for step in 0..20 {
                native.step();
                rust.step().unwrap();
                assert_eq!(native.contact_count(), 0);
                for dof in 0..native.qvel().len() {
                    assert!(
                        (rust.qpos()[dof] - native.qpos()[dof]).abs() < 1e-8,
                        "{case}, step {step}, DOF {dof}"
                    );
                    assert!(
                        (rust.qvel()[dof] - native.qvel()[dof]).abs() < 1e-6,
                        "{case}, step {step}, DOF {dof}"
                    );
                    if dof < first_patch {
                        assert!(
                            native.qvel()[dof].abs() < 1e-10,
                            "{case}, step {step}, lattice DOF {dof}"
                        );
                    } else if (dof - first_patch) % 3 == 2 {
                        impulse_seen |= (native.qvel()[dof] + 0.7).abs() > 0.01;
                    }
                }
            }
            assert!(impulse_seen, "{case}");
        }
    }

    #[test]
    fn ipc_flex_contact_matches_native_for_vertex_face_and_edge_edge() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        let lower = [(-0.05, -0.05), (0.05, -0.05), (0., 0.05)];
        for (kind, upper) in [
            ("vertex-face", [(-0.01, -0.01), (0.01, -0.01), (0., 0.01)]),
            ("edge-edge", [(-0.10, -0.01), (-0.08, 0.025), (0.10, 0.005)]),
        ] {
            let mut bodies = String::new();
            for (i, (x, y)) in lower.into_iter().chain(upper).enumerate() {
                let z = if i < 3 { 0. } else { 0.012 };
                bodies.push_str(&format!(
                    r#"<body name="p{i}" pos="{x} {y} {z}">
                        <inertial pos="0 0 0" mass=".02" diaginertia=".001 .001 .001"/>
                        <joint type="slide" axis="1 0 0"/>
                        <joint type="slide" axis="0 1 0"/>
                        <joint type="slide" axis="0 0 1"/>
                    </body>"#
                ));
            }
            for (topology, flex, collides) in [
                (
                    "two flexes",
                    r#"<flex name="lower" dim="2" body="p0 p1 p2" element="0 1 2" radius=".004"/>
                       <flex name="upper" dim="2" body="p3 p4 p5" element="0 1 2" radius=".004"/>"#,
                    true,
                ),
                (
                    "self contact",
                    r#"<flex name="sheet" dim="2" body="p0 p1 p2 p3 p4 p5" element="0 1 2 3 4 5"
                             radius=".004"><contact selfcollide="narrow"/></flex>"#,
                    true,
                ),
                (
                    "self contact disabled",
                    r#"<flex name="sheet" dim="2" body="p0 p1 p2 p3 p4 p5" element="0 1 2 3 4 5"
                             radius=".004"><contact selfcollide="none"/></flex>"#,
                    false,
                ),
            ] {
                let xml = format!(
                    r#"<mujoco>
                        <option integrator="discrete" gravity="0 0 0" timestep=".002" tolerance="1e-12">
                            <flag ipc="enable"/>
                        </option>
                        <worldbody>{bodies}</worldbody>
                        <deformable>{flex}</deformable>
                    </mujoco>"#
                );
                let native = library
                    .load_bundle("sheet.xml", xml.as_bytes(), &assets)
                    .unwrap();
                let rust = Model::from_xml(&xml, &assets).unwrap();
                let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
                let imported =
                    Model::from_bytes("sheet.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                        .unwrap();
                for (format, native, rust) in [
                    ("XML", &native, &rust),
                    ("Rust MJB", &exported, &rust),
                    ("native MJB", &native, &imported),
                ] {
                    let mut native = native.make_data().unwrap();
                    let mut rust = rust.make_data().unwrap();
                    for i in 0..6 {
                        let speed = if i < 3 { 1. } else { -1. };
                        native.qvel_mut()[3 * i + 2] = speed;
                        rust.qvel_mut()[3 * i + 2] = speed;
                    }
                    let mut impulse_seen = false;
                    for step in 0..8 {
                        native.step();
                        rust.step().unwrap();
                        assert_eq!(native.contact_count(), 0);
                        impulse_seen |= (native.qvel()[2] - 1.).abs() > 0.01;
                        for (field, actual, expected, tolerance) in [
                            ("position", rust.qpos(), native.qpos(), 1e-8),
                            ("velocity", rust.qvel(), native.qvel(), 1e-6),
                        ] {
                            for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                                assert!(
                                    (a - b).abs() < tolerance,
                                    "{kind}, {topology}, {format}, step {step}, {field} {i}: native {b}, Rust {a}"
                                );
                            }
                        }
                    }
                    assert_eq!(impulse_seen, collides, "{kind}, {topology}");
                }
            }
        }
    }

    #[test]
    fn ipc_sheet_static_contact_matches_native_in_mjb_and_xml() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option integrator="discrete" gravity="0 0 -9.81" timestep=".002" tolerance="1e-12">
                <flag ipc="enable"/>
            </option>
            <asset><mesh name="floor" vertex="-.25 -.25 -.02 -.25 -.25 .02
                  -.25 .25 -.02 -.25 .25 .02 .25 -.25 -.02 .25 -.25 .02
                  .25 .25 -.02 .25 .25 .02"/></asset>
            <worldbody>
                OBSTACLE
                <flexcomp name="cloth" type="grid" dim="2" count="2 2 1" spacing=".05 .05 .05"
                          radius=".005" mass=".08" pos="0 0 .012">
                    <contact selfcollide="none"/>
                    <elasticity young="110" poisson=".27" thickness=".004" elastic2d="stretch"/>
                </flexcomp>
            </worldbody>
            <sensor><framelinacc objtype="xbody" objname="cloth_0"/></sensor>
        </mujoco>"#;
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        for obstacle in [
            r#"<geom type="plane" size="0 0 .05"/>"#,
            r#"<geom type="box" size=".25 .25 .02" pos="0 0 -.02"/>"#,
            r#"<geom type="cylinder" size=".25 .02" pos="0 0 -.02"/>"#,
            r#"<geom type="mesh" mesh="floor" pos="0 0 -.02"/>"#,
            r#"<geom type="ellipsoid" size=".25 .22 .02" pos="0 0 -.0198"/>"#,
        ] {
            let xml = xml.replace("OBSTACLE", obstacle);
            let native = library
                .load_bundle("sheet.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_xml(&xml, &assets).unwrap();
            let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
            let imported =
                Model::from_bytes("sheet.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                    .unwrap();
            for ((native, rust), speed) in
                [(&native, &rust), (&exported, &rust), (&native, &imported)]
                    .into_iter()
                    .flat_map(|pair| [-0.7, -8.].map(|speed| (pair, speed)))
            {
                let mut native = native.make_data().unwrap();
                let mut rust = rust.make_data().unwrap();
                for dof in (2..native.qvel().len()).step_by(3) {
                    native.qvel_mut()[dof] = speed;
                    rust.qvel_mut()[dof] = speed;
                }
                for step in 0..20 {
                    native.step();
                    rust.step().unwrap();
                    for (field, actual, expected, tolerance) in [
                        ("position", rust.qpos(), native.qpos(), 1e-8),
                        ("velocity", rust.qvel(), native.qvel(), 1e-6),
                        (
                            "acceleration sensor",
                            rust.sensordata(),
                            native.sensordata(),
                            1e-4,
                        ),
                    ] {
                        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                            assert!(
                                (a - b).abs() < tolerance,
                                "{obstacle}, speed {speed}, step {step}, {field} {i}: native {b}, Rust {a}"
                            );
                        }
                    }
                }
                assert!(native.qpos()[2] > -0.012);
            }
        }
    }

    #[test]
    fn ipc_static_features_contact_triangle_interiors_and_edges() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        for obstacle in [
            r#"<geom type="sphere" size=".006" pos=".009 -.010 -.006"/>"#,
            r#"<geom type="capsule" size=".006" fromto="-.09 .006 -.006 .09 .006 -.006"/>"#,
            r#"<geom type="box" size=".004 .005 .006" pos=".009 -.010 -.006"/>"#,
        ] {
            let xml = format!(
                r#"<mujoco>
                  <option integrator="discrete" gravity="0 0 0" timestep=".002" tolerance="1e-12">
                    <flag ipc="enable"/>
                  </option>
                  <worldbody>
                    {obstacle}
                    <flexcomp name="cloth" type="grid" dim="2" count="2 2 1" spacing=".05 .05 .05"
                              radius=".004" mass=".08" pos="0 0 .012">
                        <contact selfcollide="none"/>
                    </flexcomp>
                  </worldbody>
                </mujoco>"#
            );
            let native = library
                .load_bundle("sheet.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_xml(&xml, &assets).unwrap();
            let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
            let imported =
                Model::from_bytes("sheet.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                    .unwrap();
            for (format, native, rust) in [
                ("XML", &native, &rust),
                ("Rust MJB", &exported, &rust),
                ("native MJB", &native, &imported),
            ] {
                let mut native = native.make_data().unwrap();
                let mut rust = rust.make_data().unwrap();
                for dof in (2..native.qvel().len()).step_by(3) {
                    native.qvel_mut()[dof] = -0.7;
                    rust.qvel_mut()[dof] = -0.7;
                }
                let mut impulse_seen = false;
                for step in 0..12 {
                    native.step();
                    rust.step().unwrap();
                    for dof in (2..native.qvel().len()).step_by(3) {
                        impulse_seen |= (native.qvel()[dof] + 0.7).abs() > 0.01;
                    }
                    for (field, actual, expected, tolerance) in [
                        ("position", rust.qpos(), native.qpos(), 1e-8),
                        ("velocity", rust.qvel(), native.qvel(), 1e-6),
                    ] {
                        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                            assert!(
                                (a - b).abs() < tolerance,
                                "{obstacle}, {format}, step {step}, {field} {i}: native {b}, Rust {a}"
                            );
                        }
                    }
                }
                assert!(impulse_seen, "{obstacle}, {format}");
            }
        }
    }

    #[test]
    fn ipc_vertices_share_the_mass_and_motion_of_their_sliding_attachment() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
              <option integrator="discrete" timestep=".002" tolerance="1e-12">
                <flag ipc="enable"/>
              </option>
              <worldbody>
                <geom type="plane" size="0 0 .05"/>
                <body name="attachment" pos="0 0 .012">
                  <inertial pos="0 0 0" mass=".09" diaginertia=".001 .001 .001"/>
                  <joint type="slide" axis="0 0 1"/>
                </body>
              </worldbody>
              <deformable>
                <flex name="sheet" dim="2" radius=".004" body="attachment"
                      vertex="-.03 -.03 0 .03 -.03 0 0 .03 0" element="0 1 2">
                  <contact selfcollide="none"/>
                </flex>
              </deformable>
            </mujoco>"#;
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        let native = library
            .load_bundle("attachment.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
        let imported = Model::from_bytes(
            "attachment.mjb",
            &native.to_hermetic_mjb().unwrap(),
            &assets,
        )
        .unwrap();
        for (native, rust) in [(&native, &rust), (&exported, &rust), (&native, &imported)] {
            let mut native = native.make_data().unwrap();
            let mut rust = rust.make_data().unwrap();
            native.qvel_mut()[0] = -0.7;
            rust.qvel_mut()[0] = -0.7;
            for step in 0..20 {
                native.step();
                rust.step().unwrap();
                assert!(
                    (native.qpos()[0] - rust.qpos()[0]).abs() < 1e-8,
                    "step {step}, native position {}, Rust {}",
                    native.qpos()[0],
                    rust.qpos()[0]
                );
                assert!(
                    (native.qvel()[0] - rust.qvel()[0]).abs() < 1e-6,
                    "step {step}, native velocity {}, Rust {}",
                    native.qvel()[0],
                    rust.qvel()[0]
                );
            }
            assert!(native.qpos()[0] > -0.012);
        }
    }

    #[test]
    fn ipc_articulated_urdf_retains_native_limit_steps() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let urdf = br#"<robot name="limit">
            <mujoco><option integrator="discrete" gravity="1 0 0" timestep=".002">
                <flag ipc="enable" contact="disable"/>
            </option></mujoco>
            <link name="world"/>
            <link name="slider">
                <inertial><mass value="1.2"/><inertia ixx=".01" ixy="0" ixz="0" iyy=".02" iyz="0" izz=".03"/></inertial>
            </link>
            <joint name="slide" type="prismatic">
                <parent link="world"/><child link="slider"/><axis xyz="1 0 0"/>
                <limit lower="-.1" upper=".1"/>
                <dynamics damping=".6"/>
            </joint>
        </robot>"#;
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        let native = library.load_bundle("limit.urdf", urdf, &assets).unwrap();
        let rust = Model::from_bytes("limit.urdf", urdf, &assets).unwrap();
        let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
        let imported =
            Model::from_bytes("limit.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
        for (native, rust) in [(&native, &rust), (&exported, &rust), (&native, &imported)] {
            let mut native = native.make_data().unwrap();
            let mut rust = rust.make_data().unwrap();
            native.qpos_mut()[0] = 0.102;
            rust.qpos_mut()[0] = 0.102;
            native.qvel_mut()[0] = 0.18;
            rust.qvel_mut()[0] = 0.18;
            native.forward();
            rust.forward().unwrap();
            assert!(native.qacc()[0] < 0.);
            assert!((native.qacc()[0] - rust.qacc()[0]).abs() < 1e-9);
            for step in 0..20 {
                native.step();
                rust.step().unwrap();
                assert!(
                    (native.qpos()[0] - rust.qpos()[0]).abs() < 1e-10,
                    "position at step {step}"
                );
                assert!(
                    (native.qvel()[0] - rust.qvel()[0]).abs() < 1e-9,
                    "velocity at step {step}"
                );
            }
        }
    }
}
