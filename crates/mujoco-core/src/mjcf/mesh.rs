use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{Matrix3, Quaternion, Translation3, UnitQuaternion, Vector3};
use parry3d_f64::{
    shape::{ConvexPolyhedron, SharedShape},
    transformation::try_convex_hull,
};

use super::{
    Compiler, Element, Inertia, Pose, Vec3, gmsh,
    mass::{principal_axes, principal_basis},
    values,
};
use crate::{Mesh, MeshAttributes, Shape};

pub(super) mod builtin;
mod hull_polygons;
mod limited_hull;
mod qhull;

#[cfg(all(test, feature = "native-bindings"))]
mod tests;

pub(super) fn mesh_name(node: &Element) -> Result<&str, String> {
    node.attr("name")
        .or_else(|| {
            let basename = node.attr("file")?.rsplit(['/', '\\']).next()?;
            Some(basename.rsplit_once('.').map_or(basename, |(stem, _)| stem))
        })
        .filter(|name| !name.is_empty())
        .ok_or_else(|| "Mesh requires a name".into())
}

impl Compiler<'_> {
    pub(super) fn mesh_id(&self, name: &str) -> Result<usize, String> {
        self.meshes
            .get(name)
            .copied()
            .ok_or_else(|| format!("Unknown mesh {name:?}"))
    }

    pub(super) fn fit_mesh(
        &self,
        node: &Element,
        id: usize,
        shape: Shape,
        mut size: [f64; 3],
        scale: f64,
    ) -> Result<([f64; 3], Vec3), String> {
        let fit_aabb = node
            .source_compiler
            .as_ref()
            .map_or(self.fit_aabb, |source| source.fit_aabb);
        let frame = &self.model.mesh_frames[id];
        let (half_size, offset) = if fit_aabb {
            ((frame.max - frame.min) * 0.5, (frame.max + frame.min) * 0.5)
        } else {
            let moments = self.mesh_inertias[id].moments_per_mass;
            let half_size = (Vec3::repeat(moments.sum()) - 2. * moments)
                .map(|value| (6. * value.max(0.)).sqrt() * 0.5);
            (half_size, Vec3::zeros())
        };
        let [x, y, z] = half_size.into();
        let radial = if fit_aabb { x.max(y) } else { (x + y) / 2. };
        match shape {
            Shape::Sphere => {
                size[0] = if fit_aabb {
                    half_size.max()
                } else {
                    half_size.sum() / 3.
                }
            }
            Shape::Capsule => {
                size[0] = radial;
                size[1] = if fit_aabb {
                    z - radial
                } else {
                    (z - radial / 2.).max(0.)
                };
            }
            Shape::Cylinder => {
                size[0] = radial;
                size[1] = z;
            }
            Shape::Box | Shape::Ellipsoid => size = [x, y, z],
            _ => return Err(
                "Only spheres, capsules, cylinders, boxes, and ellipsoids can be fitted to meshes"
                    .into(),
            ),
        }
        Ok((size.map(|length| length * scale), offset))
    }

    pub(super) fn mesh(
        &mut self,
        node: &Element,
        name: String,
        instance: Matrix3<f64>,
        needs_collision_hull: bool,
    ) -> Result<(), String> {
        node.check(
            "name file content_type vertex face normal texcoord scale refpos refquat smoothnormal inertia builtin params maxhullvert material",
        )?;
        let file = node.attr("file").filter(|file| !file.is_empty());
        let (mut mesh, mut attributes, default_shell) = if !node.children.is_empty() {
            // The analytic distance function remains in plugin coordinates.
            // Scaling just the generated mesh would disagree with collision queries.
            if instance != Matrix3::identity() || node.array("scale", [1.; 3])? != [1.; 3] {
                return Err(format!("SDF plugin mesh {name:?} cannot be scaled"));
            }
            let (_, field) = self.field(node)?;
            (field.mesh(), MeshAttributes::default(), false)
        } else if let Some(file) = file {
            let path = self.asset_path(node, file)?;
            let (mesh, attributes) = Mesh::from_file(&self.assets.bytes(&path), file, node)
                .map_err(|error| format!("{path}: {error}"))?;
            (mesh, attributes, false)
        } else if let Some(kind) = node.attr("builtin") {
            builtin::create(kind, &values(node.required("params")?)?)?
        } else {
            (Mesh::from_inline(node)?, MeshAttributes::default(), false)
        };
        let inertia_mode = MeshInertiaMode::read(node, default_shell)?;
        if mesh.vertices.len() < 4 {
            return Err(format!("Mesh {name:?} needs at least four vertices"));
        }
        let max_hull = node
            .attr("maxhullvert")
            .unwrap_or("-1")
            .parse::<i32>()
            .map_err(|_| format!("Mesh {name:?} has invalid maxhullvert"))?;
        if max_hull != -1 && max_hull < 4 {
            return Err(format!(
                "Mesh {name:?} maxhullvert must be -1 or at least 4"
            ));
        }
        let need_hull = needs_collision_hull
            || inertia_mode == MeshInertiaMode::Convex
            || mesh.faces.is_empty();
        let mut hull = if need_hull {
            let limit = (max_hull >= 4 && (max_hull as usize) < mesh.vertices.len())
                .then_some(max_hull as usize);
            Some(qhull::hull(&mesh.vertices, limit)?)
        } else {
            None
        };
        attributes.read_inline(node)?;
        // MuJoCo builds the graph and groups coplanar triangle faces before
        // applying the mesh scale, reference pose, and model-instance frame.
        // Anisotropic scaling can move normals across a rounded-angle bucket;
        // grouping afterward changes the compiled collision polygons.
        let hull_faces = hull.as_ref().map(|hull| hull.faces.clone());
        if mesh.faces.is_empty()
            && let Some(faces) = &hull_faces
        {
            mesh.faces.clone_from(faces);
        } else {
            mesh.ensure_faces(&name)?;
        }
        attributes.fill_corners(&mesh, node.boolean("smoothnormal", false)?)?;
        let mut collision_faces = hull_faces;
        let mut compiled_polygons = collision_faces
            .as_ref()
            .map(|faces| hull_polygons::compile(&mesh.vertices, faces));
        let mut scale = Vec3::from(node.array("scale", [1.; 3])?);
        let instance = if instance == Matrix3::from_diagonal(&instance.diagonal()) {
            scale.component_mul_assign(&instance.diagonal());
            Matrix3::identity()
        } else {
            instance
        };
        let normal_map = instance
            .try_inverse()
            .ok_or("Singular mesh instance scale")?
            .transpose();
        if scale.iter().any(|scale| *scale == 0.) {
            return Err(format!("Zero mesh scale for {name:?}"));
        }
        let offset = Vec3::from(node.array("refpos", [0.; 3])?);
        let [w, x, y, z] = node.array("refquat", [1., 0., 0., 0.])?;
        let rotation = Quaternion::new(w, x, y, z);
        if rotation.norm_squared() < 1e-30 {
            return Err(format!("Zero reference quaternion in mesh {name:?}"));
        }
        let rotation = UnitQuaternion::new_normalize(rotation);
        for vertex in &mut mesh.vertices {
            *vertex = instance
                * rotation
                    .inverse_transform_vector(&(*vertex - offset))
                    .component_mul(&scale);
            if !vertex.iter().all(|coordinate| coordinate.is_finite()) {
                return Err(format!("Nonfinite vertex in mesh {name:?}"));
            }
        }
        for normal in &mut attributes.normals {
            *normal = (normal_map
                * rotation
                    .inverse_transform_vector(&Vec3::from(normal.map(f64::from)))
                    .component_div(&scale))
            .try_normalize(1e-14)
            .unwrap_or_else(Vec3::z)
            .cast::<f32>()
            .into();
        }
        if scale.iter().filter(|scale| **scale < 0.).count() % 2 != 0 {
            for face in &mut mesh.faces {
                face.swap(1, 2);
            }
            for face in collision_faces.iter_mut().flatten() {
                face.swap(1, 2);
            }
            if let Some(graph) = hull.as_mut().and_then(|hull| hull.graph.as_mut()) {
                let face_start = graph.len() - 3 * graph[1] as usize;
                for face in graph[face_start..].chunks_exact_mut(3) {
                    face.swap(1, 2);
                }
            }
            for polygon in compiled_polygons.iter_mut().flatten() {
                polygon.vertices[1..].reverse();
            }
            for face in attributes
                .face_normals
                .iter_mut()
                .chain(&mut attributes.face_texcoords)
            {
                face.swap(1, 2);
            }
        }
        let (center, tensor, measure) = inertia_mode
            .properties(&mesh, collision_faces.as_deref())
            .map_err(|error| format!("Mesh {name:?}: {error}"))?;
        // The upstream mesh compiler resolves principal axes at float32 vertex precision.
        let (axes, moments) = principal_axes(tensor, 1e-7);
        let (center, axes) = if node.children.is_empty() {
            (center, axes)
        } else {
            (Vec3::zeros(), UnitQuaternion::identity())
        };
        let rotation = principal_basis(axes);
        let inertia_box = Vec3::from_fn(|axis, _| {
            let other = [(axis + 1) % 3, (axis + 2) % 3];
            0.5 * (6. * (moments[other[0]] + moments[other[1]] - moments[axis]) / measure).sqrt()
        });
        let sum = moments.sum();
        if moments.min() <= 0. || 2. * moments.max() > sum * (1. + 1e-6) + 1e-9 {
            return Err(format!("Mesh {name:?} has invalid principal inertias"));
        }
        let bounds_rotation = rotation.transpose();
        for vertex in &mut mesh.vertices {
            *vertex = bounds_rotation * (*vertex - center);
        }
        let (min, max) = mesh_bounds(&mesh);
        let ray_bvh = MeshRayNode::build(&mesh);
        let compiled_polygons =
            compiled_polygons.map(|polygons| hull_polygons::with_normals(polygons, &mesh.vertices));
        for vertex in &mut mesh.vertices {
            *vertex = vertex.cast::<f32>().cast();
        }
        for normal in &mut attributes.normals {
            *normal = (bounds_rotation * Vec3::from(normal.map(f64::from)))
                .cast::<f32>()
                .into();
        }
        self.mesh_inertias.push(MeshInertia {
            measure,
            moments_per_mass: moments / measure,
            inertia_box,
            shell: inertia_mode == MeshInertiaMode::Shell,
        });
        let (polygons, support) = if !need_hull {
            (Vec::new(), None)
        } else if let Some((polygons, support)) =
            compiled_polygons.zip(hull.as_ref().and_then(|hull| match &hull.graph {
                Some(graph) => MeshSupport::from_qhull_graph(&mesh.vertices, graph),
                None => MeshSupport::from_faces(&mesh.vertices, collision_faces.as_deref()?),
            }))
        {
            (polygons, Some(support))
        } else {
            let polygons = mesh_polygons(&mesh);
            let support = MeshSupport::from_polygons(&mesh.vertices, &polygons);
            (polygons, support)
        };
        self.model.mesh_frames.push(MeshFrame {
            name,
            pose: Pose::from_parts(Translation3::from(center), axes),
            scale,
            min,
            max,
            octree: Default::default(),
            ray_bvh,
            tangents: mesh_tangents(&mesh, &attributes),
            polygons,
            support,
        });
        std::rc::Rc::make_mut(&mut self.model.meshes).push(mesh);
        self.model.mesh_attributes.push(attributes);
        self.mesh_materials
            .push(node.attr("material").map(str::to_owned));
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub(crate) struct MeshFrame {
    pub(crate) name: String,
    pub(crate) pose: Pose,
    pub(crate) scale: Vec3,
    pub(crate) min: Vec3,
    pub(crate) max: Vec3,
    pub(crate) octree: std::rc::Rc<Vec<MeshSdfNode>>,
    pub(crate) ray_bvh: Vec<MeshRayNode>,
    pub(crate) tangents: Vec<[[f32; 3]; 2]>,
    pub(crate) polygons: Vec<MeshPolygon>,
    pub(crate) support: Option<MeshSupport>,
}

#[derive(Clone, Debug)]
pub(crate) struct MeshRayNode {
    pub(crate) min: Vec3,
    pub(crate) max: Vec3,
    pub(crate) kind: MeshRayNodeKind,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum MeshRayNodeKind {
    Face(usize),
    Branch([Option<usize>; 2]),
}

impl MeshRayNode {
    pub(crate) fn build(mesh: &Mesh) -> Vec<Self> {
        let mut faces: Vec<_> = mesh
            .faces
            .iter()
            .enumerate()
            .map(|(id, face)| {
                let [a, b, c] = face.map(|v| mesh.vertices[v as usize]);
                let [u, v] = [a - c, b - c];
                let normal = u.cross(&v);
                let area_squared = normal.norm_squared();
                let center = if area_squared > 0. {
                    (u.norm_squared() * v - v.norm_squared() * u).cross(&normal)
                        / (2. * area_squared)
                        + c
                } else {
                    (a + b + c) / 3.
                };
                (id, a.inf(&b).inf(&c), a.sup(&b).sup(&c), center)
            })
            .collect();
        if faces.is_empty() {
            return Vec::new();
        }
        let mut nodes = Vec::with_capacity(2 * faces.len() - 1);
        Self::append(&mut nodes, &mut faces);
        nodes
    }

    fn append(nodes: &mut Vec<Self>, faces: &mut [(usize, Vec3, Vec3, Vec3)]) {
        const EPS: f64 = 1e-14;
        let (mut min, mut max) = faces[1..]
            .iter()
            .fold((faces[0].1, faces[0].2), |(lo, hi), (_, min, max, _)| {
                (lo.inf(min), hi.sup(max))
            });
        for i in 0..3 {
            if max[i] - min[i] < EPS {
                min[i] -= EPS;
                max[i] += EPS;
            }
        }
        if faces.len() == 1 {
            nodes.push(Self {
                min,
                max,
                kind: MeshRayNodeKind::Face(faces[0].0),
            });
            return;
        }
        let spans = max - min;
        let mut axis = 0;
        for i in 1..3 {
            if spans[i] >= spans[axis] + EPS {
                axis = i;
            }
        }
        let mid = faces.len() / 2;
        faces.select_nth_unstable_by(mid, |(a, _, _, ca), (b, _, _, cb)| {
            ca[axis].total_cmp(&cb[axis]).then(a.cmp(b))
        });
        let left = nodes.len() + 1;
        nodes.push(Self {
            min,
            max,
            kind: MeshRayNodeKind::Branch([Some(left), Some(left + 2 * mid - 1)]),
        });
        let (first, second) = faces.split_at_mut(mid);
        Self::append(nodes, first);
        Self::append(nodes, second);
    }
}

/// MuJoCo's compiled convex hull adjacency and cold-start support vertices.
#[derive(Clone, Debug)]
pub(crate) struct MeshSupport {
    pub graph: Vec<i32>,
    pub extrema: [i32; 27],
}

impl MeshSupport {
    // MuJoCo switches to exhaustive support searches for smaller meshes.
    pub(crate) const HILLCLIMB_MIN: usize = 10;

    fn from_qhull_graph(vertices: &[Vec3], graph: &[i32]) -> Option<Self> {
        if graph.len() < 2 {
            return None;
        }
        let count = usize::try_from(graph[0]).ok()?;
        let faces = usize::try_from(graph[1]).ok()?;
        if graph.len() != 2 + 3 * count + 6 * faces
            || count < 4
            || graph[2 + count..2 + 2 * count]
                .iter()
                .any(|&id| id < 0 || id as usize >= vertices.len())
        {
            return None;
        }
        let ids = &graph[2 + count..2 + 2 * count];
        let mut graph = graph.to_vec();
        let mut local = vec![-1; vertices.len()];
        for (index, &id) in ids.iter().enumerate() {
            local[id as usize] = index as i32;
        }
        let edge_start = 2 + 2 * count;
        let edge_end = edge_start + count + 3 * faces;
        for neighbor in &mut graph[edge_start..edge_end] {
            if *neighbor >= 0 {
                *neighbor = local[*neighbor as usize];
            }
        }
        let extrema = std::array::from_fn(|index| {
            let cx = (index / 9) as f32 - 1.;
            let cy = (index / 3 % 3) as f32 - 1.;
            let cz = (index % 3) as f32 - 1.;
            let mut best = 0;
            let mut max = f32::NEG_INFINITY;
            for (local, &id) in ids.iter().enumerate() {
                let point = vertices[id as usize].cast::<f32>();
                let value = point.x * cx + point.y * cy + point.z * cz;
                if value > max {
                    max = value;
                    best = local;
                }
            }
            best as i32
        });
        Some(Self { graph, extrema })
    }

    fn from_polygons(vertices: &[Vec3], polygons: &[MeshPolygon]) -> Option<Self> {
        let faces: Vec<_> = polygons
            .iter()
            .flat_map(|polygon| {
                polygon.vertices[1..]
                    .windows(2)
                    .map(|edge| [polygon.vertices[0] as u32, edge[0] as u32, edge[1] as u32])
            })
            .collect();
        Self::from_faces(vertices, &faces)
    }

    fn from_faces(vertices: &[Vec3], faces: &[[u32; 3]]) -> Option<Self> {
        let ids: Vec<_> = faces
            .iter()
            .flatten()
            .map(|&id| id as usize)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if ids.len() < 4 {
            return None;
        }
        let local: BTreeMap<_, _> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        let mut adjacent = vec![BTreeSet::new(); ids.len()];
        // The MJB graph contains triangulated hull faces and all their edges,
        // including the diagonals of coplanar polygons.
        for &[a, b, c] in faces {
            for (first, second) in [(a, b), (b, c), (c, a)] {
                let (first, second) = (local[&(first as usize)], local[&(second as usize)]);
                adjacent[first].insert(second);
                adjacent[second].insert(first);
            }
        }
        let degree_sum: usize = adjacent.iter().map(BTreeSet::len).sum();
        if degree_sum != 3 * faces.len() {
            return None;
        }
        let mut graph = vec![ids.len() as i32, faces.len() as i32];
        let mut offset = 0;
        for neighbors in &adjacent {
            graph.push(offset as i32);
            offset += neighbors.len() + 1;
        }
        graph.extend(ids.iter().map(|&id| id as i32));
        for neighbors in adjacent {
            graph.extend(neighbors.into_iter().map(|id| id as i32));
            graph.push(-1);
        }
        graph.extend(faces.iter().flatten().map(|&id| id as i32));
        let extrema = std::array::from_fn(|i| {
            let project = |id: usize| {
                let [x, y, z]: [f32; 3] = vertices[id].cast::<f32>().into();
                x * ((i / 9) as f32 - 1.)
                    + y * ((i / 3 % 3) as f32 - 1.)
                    + z * ((i % 3) as f32 - 1.)
            };
            let mut best = 0;
            let mut projection = project(ids[0]);
            for (j, &id) in ids.iter().enumerate().skip(1) {
                let candidate = project(id);
                if candidate > projection {
                    projection = candidate;
                    best = j;
                }
            }
            best as i32
        });
        Some(Self { graph, extrema })
    }

    pub(crate) fn vertex_ids(&self) -> &[i32] {
        let count = self.graph[0] as usize;
        &self.graph[2 + count..2 + 2 * count]
    }

    fn polyhedron(&self, vertices: &[Vec3]) -> Option<ConvexPolyhedron> {
        let ids = self.vertex_ids();
        let faces = self.graph[1] as usize;
        let offset = 2 + 3 * ids.len() + 3 * faces;
        let mut local = vec![0; vertices.len()];
        let points = ids
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                local[id as usize] = i as u32;
                vertices[id as usize].into()
            })
            .collect();
        let triangles: Vec<_> = self.graph[offset..]
            .chunks_exact(3)
            .map(|face| std::array::from_fn(|i| local[face[i] as usize]))
            .collect();
        ConvexPolyhedron::from_convex_mesh(points, &triangles)
    }

    pub(crate) fn deepest(&self, vertices: &[Vec3], normal: Vec3) -> usize {
        self.vertex_ids()[self.support_vertex(vertices, -normal, None)] as usize
    }

    pub(crate) fn support_vertex(
        &self,
        vertices: &[Vec3],
        direction: Vec3,
        cached: Option<usize>,
    ) -> usize {
        let ids = self.vertex_ids();
        let [x, y, z] = <[f64; 3]>::from(direction)
            .map(|value| (1 + i32::from(value > 0.4) - i32::from(value < -0.4)) as usize);
        let mut current = self.extrema[x * 9 + y * 3 + z] as usize;
        let projection = |id: usize| mesh_support_dot(direction, vertices[ids[id] as usize]);
        if let Some(cached) = cached {
            if projection(cached) >= projection(current) {
                current = cached;
            }
        }
        self.hillclimb(vertices, direction, current)
    }

    pub(crate) fn hillclimb(
        &self,
        vertices: &[Vec3],
        direction: Vec3,
        mut current: usize,
    ) -> usize {
        let ids = self.vertex_ids();
        let projection = |id: usize| mesh_support_dot(direction, vertices[ids[id] as usize]);
        let mut depth = projection(current);
        let edge_base = 2 + 2 * ids.len();
        loop {
            let previous = current;
            let start = edge_base + self.graph[2 + current] as usize;
            for &neighbor in self.graph[start..].iter().take_while(|&&id| id >= 0) {
                let neighbor = neighbor as usize;
                let next = projection(neighbor);
                if next > depth {
                    depth = next;
                    current = neighbor;
                }
            }
            if current == previous {
                return current;
            }
        }
    }
}

// Match engine_collision_convex.c::dot3f's explicit multiply/add order. The
// vertex coordinates are float32 values promoted to f64 before projection.
fn mesh_support_dot(direction: Vec3, vertex: Vec3) -> f64 {
    direction.x * vertex.x + direction.y * vertex.y + direction.z * vertex.z
}

pub(crate) fn mesh_tangents(mesh: &Mesh, attributes: &MeshAttributes) -> Vec<[[f32; 3]; 2]> {
    if Some(attributes.normals.len()) != mesh.vertices.len().checked_mul(3) {
        return Vec::new();
    }
    attributes
        .normals
        .chunks_exact(3)
        .map(|frame| [frame[1], frame[2]])
        .collect()
}

#[derive(Clone, Debug)]
pub(crate) struct MeshSdfNode {
    pub depth: i32,
    pub children: [i32; 8],
    pub bounds: [f64; 6],
    pub coefficients: [f64; 8],
}

pub(crate) fn mesh_sdf_distance(nodes: &[MeshSdfNode], point: Vec3) -> f64 {
    let [x, y, z, hx, hy, hz] = nodes[0].bounds;
    let offset = point - Vec3::new(x, y, z);
    let outside = offset.abs() - Vec3::new(hx, hy, hz);
    let mut projected = point;
    if outside.max() > 0. {
        // MuJoCo projects just inside the root bounds before sampling the boundary.
        for (axis, distance) in outside.iter().enumerate() {
            if *distance >= 0. {
                projected[axis] -= (distance + 1e-6).copysign(offset[axis]);
            }
        }
    }
    let (node, fraction) = mesh_sdf_leaf(nodes, projected);
    let weights = [Vec3::repeat(1.) - fraction, fraction];
    let value: f64 = node
        .coefficients
        .iter()
        .enumerate()
        .map(|(corner, coefficient)| {
            let weight: f64 = (0..3)
                .map(|axis| weights[(corner >> axis) & 1][axis])
                .product();
            weight * coefficient
        })
        .sum();
    value + outside.sup(&Vec3::zeros()).norm()
}

pub(crate) fn mesh_sdf_gradient(nodes: &[MeshSdfNode], point: Vec3) -> Vec3 {
    let [x, y, z, hx, hy, hz] = nodes[0].bounds;
    if ((point - Vec3::new(x, y, z)).abs() - Vec3::new(hx, hy, hz)).max() > 0. {
        let distance = mesh_sdf_distance(nodes, point);
        return Vec3::from_fn(|axis, _| {
            let mut offset = point;
            offset[axis] += 1e-8;
            (mesh_sdf_distance(nodes, offset) - distance) / 1e-8
        });
    }

    let (node, fraction) = mesh_sdf_leaf(nodes, point);
    let weights = [Vec3::repeat(1.) - fraction, fraction];
    Vec3::from_fn(|axis, _| {
        let bit = 1 << axis;
        let first = (axis + 1) % 3;
        let second = (axis + 2) % 3;
        let derivative: f64 = (0..8)
            .filter(|corner| corner & bit == 0)
            .map(|corner| {
                let difference = node.coefficients[corner | bit] - node.coefficients[corner];
                difference
                    * weights[(corner >> first) & 1][first]
                    * weights[(corner >> second) & 1][second]
            })
            .sum();
        derivative / (2. * node.bounds[axis + 3])
    })
}

fn mesh_sdf_leaf(nodes: &[MeshSdfNode], point: Vec3) -> (&MeshSdfNode, Vec3) {
    let mut node = &nodes[0];
    loop {
        let [x, y, z, hx, hy, hz] = node.bounds;
        let relative = point - Vec3::new(x - hx, y - hy, z - hz);
        let fraction = relative.component_div(&Vec3::new(2. * hx, 2. * hy, 2. * hz));
        if node.children[0] == -1 {
            return (node, fraction);
        }
        let octant = usize::from(fraction.x >= 0.5)
            | (usize::from(fraction.y >= 0.5) << 1)
            | (usize::from(fraction.z >= 0.5) << 2);
        node = &nodes[node.children[octant] as usize];
    }
}

#[cfg(test)]
#[test]
fn octree_gradient_uses_leaf_coefficients_and_exterior_distance() {
    let field = [MeshSdfNode {
        depth: 0,
        children: [-1; 8],
        bounds: [0., 0., 0., 2., 1., 0.5],
        coefficients: std::array::from_fn(|corner| {
            12. * (corner & 1) as f64 - 4. * ((corner >> 1) & 1) as f64
                + ((corner >> 2) & 1) as f64
        }),
    }];
    let interior = mesh_sdf_gradient(&field, Vec3::new(0.5, 0.25, 0.125));
    assert_eq!(interior, Vec3::new(3., -2., 1.));
    let exterior = mesh_sdf_gradient(&field, Vec3::new(3., 0.25, 0.125));
    assert!((exterior - Vec3::new(1., -2., 1.)).norm() < 1e-6);
}

impl MeshFrame {
    pub(crate) fn support_graph(&self, vertices: usize) -> Option<&MeshSupport> {
        self.support
            .as_ref()
            .filter(|_| vertices >= MeshSupport::HILLCLIMB_MIN)
    }

    pub(crate) fn collision_hull(&self, mesh: &Mesh) -> Option<SharedShape> {
        let points: Vec<_> = if let Some(graph) = self.support_graph(mesh.vertices.len()) {
            graph
                .vertex_ids()
                .iter()
                .map(|&id| mesh.vertices[id as usize].into())
                .collect()
        } else {
            mesh.vertices.iter().copied().map(Into::into).collect()
        };
        if let Some(graph) = self.support_graph(mesh.vertices.len()) {
            let hull = ConvexPolyhedron::from_convex_hull(&points);
            if hull
                .as_ref()
                .is_some_and(|hull| hull.points().len() == points.len() && hull.faces().len() >= 4)
            {
                return hull.map(SharedShape::new);
            }
            return graph.polyhedron(&mesh.vertices).map(SharedShape::new);
        }
        let hull = ConvexPolyhedron::from_convex_hull(&points);
        if hull.as_ref().is_some_and(|hull| hull.faces().len() >= 4) {
            return hull.map(SharedShape::new);
        }
        // MuJoCo searches the entire mesh below the graph threshold, including
        // vertices excluded by a cap. Rebuild that full hull if Parry sees a
        // thin solid as planar.
        if mesh.vertices.len() >= 4
            && let Ok(faces) = limited_hull::faces(&mesh.vertices, mesh.vertices.len())
            && let Some(graph) = MeshSupport::from_faces(&mesh.vertices, &faces)
            && let Some(precise) = graph.polyhedron(&mesh.vertices)
        {
            return Some(SharedShape::new(precise));
        }
        hull.map(SharedShape::new)
    }

    pub(crate) fn extent(&self) -> Vec3 {
        self.min.abs().sup(&self.max.abs())
    }
}

pub(crate) fn mesh_bounds(mesh: &Mesh) -> (Vec3, Vec3) {
    mesh.vertices.iter().fold(
        (Vec3::repeat(f64::INFINITY), Vec3::repeat(f64::NEG_INFINITY)),
        |(min, max), vertex| (min.inf(vertex), max.sup(vertex)),
    )
}

#[derive(Clone, Debug)]
pub(crate) struct MeshPolygon {
    pub normal: Vec3,
    pub vertices: Vec<usize>,
}

fn vertex_key(point: &nalgebra::Point3<f64>) -> [u64; 3] {
    [point.x, point.y, point.z].map(|value| if value == 0. { 0 } else { value.to_bits() })
}

pub(crate) fn mesh_polygons(mesh: &Mesh) -> Vec<MeshPolygon> {
    let mut points = Vec::new();
    let mut indices = BTreeMap::new();
    for (id, vertex) in mesh.vertices.iter().enumerate() {
        let point = vertex.cast::<f32>().cast::<f64>().into();
        indices.insert(vertex_key(&point), id);
        points.push(point);
    }
    let Some(hull) = ConvexPolyhedron::from_convex_hull(&points) else {
        return Vec::new();
    };
    polygons_from_hull(&hull, |id| indices[&vertex_key(&hull.points()[id])])
}

fn polygons_from_hull(
    hull: &ConvexPolyhedron,
    vertex_id: impl Fn(usize) -> usize,
) -> Vec<MeshPolygon> {
    hull.faces()
        .iter()
        .map(|face| {
            let start = face.first_vertex_or_edge as usize;
            let end = start + face.num_vertices_or_edges as usize;
            MeshPolygon {
                normal: *face.normal,
                vertices: hull.vertices_adj_to_face()[start..end]
                    .iter()
                    .map(|&id| vertex_id(id as usize))
                    .collect(),
            }
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MeshInertiaMode {
    Convex,
    Exact,
    Legacy,
    Shell,
}

impl MeshInertiaMode {
    fn read(node: &Element, default_shell: bool) -> Result<Self, String> {
        let mode = match node.attr("inertia").unwrap_or("legacy") {
            "convex" => Self::Convex,
            "exact" => Self::Exact,
            "legacy" => Self::Legacy,
            "shell" => Self::Shell,
            mode => return Err(format!("Invalid mesh inertia mode {mode:?}")),
        };
        if default_shell && (mode == Self::Legacy || node.attr("builtin") == Some("plate")) {
            Ok(Self::Shell)
        } else {
            Ok(mode)
        }
    }

    fn properties(
        &self,
        mesh: &Mesh,
        limited: Option<&[[u32; 3]]>,
    ) -> Result<(Vec3, Matrix3<f64>, f64), String> {
        if *self == Self::Exact {
            let mut edges = BTreeSet::new();
            for &[a, b, c] in &mesh.faces {
                let [p, q, r] = [a, b, c].map(|vertex| mesh.vertices[vertex as usize]);
                if triangle_area(p, q, r) > super::mass::MIN_INERTIA.sqrt() {
                    for edge in [(a, b), (b, c), (c, a)] {
                        if !edges.insert(edge) {
                            return Err(format!(
                                "Inconsistent orientation around mesh edge {edge:?}"
                            ));
                        }
                    }
                }
            }
        }
        let points = &mesh.vertices;
        let triangles = |origin: Vec3| {
            mesh.faces
                .iter()
                .map(move |face| face.map(|i| points[i as usize] - origin))
        };
        let mut area = 0.;
        let mut weighted_center = Vec3::zeros();
        for triangle in triangles(Vec3::zeros()) {
            let (weight, _, center) = triangle_properties(triangle);
            area += weight;
            weighted_center += weight * center;
        }
        if area < 1e-15 {
            return Err("Mesh has no surface area".into());
        }
        let origin = weighted_center / area;
        let hull = if *self == Self::Convex && limited.is_none() {
            let points = points.iter().copied().map(Into::into).collect::<Vec<_>>();
            let (vertices, faces) = try_convex_hull(&points)
                .map_err(|error| format!("Cannot construct convex mesh hull: {error:?}"))?;
            Some(Mesh {
                vertices: vertices.into_iter().map(|point| point.coords).collect(),
                faces,
            })
        } else {
            None
        };
        let solids = hull.as_ref().unwrap_or(mesh);
        let faces = if *self == Self::Convex {
            limited.unwrap_or(&solids.faces)
        } else {
            &solids.faces
        };
        let surface = |center: Vec3| {
            faces
                .iter()
                .map(move |face| face.map(|i| solids.vertices[i as usize] - center))
        };
        let mut first_moment = Vec3::zeros();
        let mut first_measure = 0.;
        for triangle in surface(Vec3::zeros()) {
            let (area, normal, center) = triangle_properties(triangle);
            let weight = self.measure(area, normal, center - origin);
            first_measure += weight;
            first_moment += weight * (center * 3. / 4. + origin / 4.);
        }
        if first_measure < 1e-15 {
            return Err("Mesh has no positive volume or surface area".into());
        }
        let center = first_moment / first_measure;
        let mut measure = 0.;
        let mut products = [0.; 6];
        let divisor = if *self == Self::Shell { 12. } else { 20. };
        for [a, b, c] in surface(center) {
            let (area, normal, center) = triangle_properties([a, b, c]);
            let weight = self.measure(area, normal, center);
            measure += weight;
            for ((i, j), product) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
                .into_iter()
                .zip(&mut products)
            {
                *product += weight / divisor
                    * (2. * (a[i] * a[j] + b[i] * b[j] + c[i] * c[j])
                        + a[i] * b[j]
                        + a[j] * b[i]
                        + a[i] * c[j]
                        + a[j] * c[i]
                        + b[i] * c[j]
                        + b[j] * c[i]);
            }
        }
        let [xx, yy, zz, xy, xz, yz] = products;
        let tensor = Matrix3::new(yy + zz, -xy, -xz, -xy, xx + zz, -yz, -xz, -yz, xx + yy);
        if !tensor.iter().all(|moment| moment.is_finite())
            || !measure.is_finite()
            || measure < 1e-15
        {
            return Err("Invalid mesh mass properties".into());
        }
        Ok((center, tensor, measure))
    }

    fn measure(&self, area: f64, normal: Vec3, offset: Vec3) -> f64 {
        match self {
            Self::Shell => area,
            Self::Legacy => (offset.dot(&normal) * area / 3.).abs(),
            Self::Convex | Self::Exact => offset.dot(&normal) * area / 3.,
        }
    }
}

fn triangle_properties([a, b, c]: [Vec3; 3]) -> (f64, Vec3, Vec3) {
    let normal = (b - a).cross(&(c - a));
    let length = normal.norm();
    let center = (a + b + c) / 3.;
    if length < 1e-15 {
        (0., Vec3::zeros(), center)
    } else {
        (0.5 * length, normal / length, center)
    }
}

fn triangle_area(a: Vec3, b: Vec3, c: Vec3) -> f64 {
    0.5 * (b - a).cross(&(c - a)).norm()
}

pub(super) struct MeshInertia {
    measure: f64,
    moments_per_mass: Vec3,
    inertia_box: Vec3,
    pub shell: bool,
}

impl MeshInertia {
    pub(super) fn with_mass(&self, density: f64, mass: Option<f64>) -> Inertia {
        let mass = mass.unwrap_or(density * self.measure);
        let inertia = Vec3::new(
            mass * (self.inertia_box.y.powi(2) + self.inertia_box.z.powi(2)) / 3.,
            mass * (self.inertia_box.x.powi(2) + self.inertia_box.z.powi(2)) / 3.,
            mass * (self.inertia_box.x.powi(2) + self.inertia_box.y.powi(2)) / 3.,
        );
        Inertia {
            mass,
            tensor: Matrix3::from_diagonal(&inertia),
            ..Inertia::default()
        }
    }
}

impl Mesh {
    pub(super) fn ensure_faces(&mut self, name: &str) -> Result<(), String> {
        if !self.faces.is_empty() {
            return Ok(());
        }
        self.faces = self.hull_faces(name, 0..self.vertices.len())?;
        Ok(())
    }

    fn hull_faces(
        &self,
        name: &str,
        ids: impl Iterator<Item = usize>,
    ) -> Result<Vec<[u32; 3]>, String> {
        let key = |point: Vec3| <[u64; 3]>::from(point.map(f64::to_bits));
        let mut points = Vec::new();
        let mut lookup = BTreeMap::new();
        for id in ids {
            let vertex = self.vertices[id];
            points.push(vertex.into());
            lookup.insert(key(vertex), id as u32);
        }
        let (vertices, faces) = try_convex_hull(&points)
            .map_err(|error| format!("Cannot construct hull for mesh {name:?}: {error:?}"))?;
        // Map hull corners back to the original vertices, including their attributes.
        let indices = vertices
            .iter()
            .map(|vertex| {
                lookup
                    .get(&key(vertex.coords))
                    .copied()
                    .ok_or_else(|| format!("Invalid hull vertex for mesh {name:?}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(faces
            .into_iter()
            .map(|face| face.map(|i| indices[i as usize]))
            .collect())
    }

    fn obj(bytes: &[u8]) -> Result<(Self, MeshAttributes), String> {
        let mut mesh = Self {
            vertices: Vec::new(),
            faces: Vec::new(),
        };
        let mut attributes = MeshAttributes::default();
        let mut polygons = Vec::new();
        let mut line_faces = Vec::new();
        let mut has_lines_or_points = false;
        let mut finished_first_shape = false;
        // OBJ geometry uses ASCII tokens. Comments and names may use legacy encodings.
        for line in String::from_utf8_lossy(bytes).split(['\r', '\n']) {
            let mut words = line.split('#').next().unwrap().split_ascii_whitespace();
            match words.next() {
                Some("v") => mesh.vertices.push(Vec3::from(
                    parse_obj_coordinates::<3>(words)?.map(f64::from),
                )),
                Some("vn") => attributes.normals.push(parse_obj_coordinates(words)?),
                Some("vt") => {
                    let [u, v] = parse_obj_coordinates(words)?;
                    attributes.texcoords.push([u, 1. - v]);
                }
                Some("f") if !finished_first_shape => {
                    let corners = words
                        .map(|word| {
                            let mut parts = word.split('/');
                            let vertex = obj_index(parts.next(), mesh.vertices.len(), false)?;
                            let texcoord =
                                obj_index(parts.next(), attributes.texcoords.len(), true)?;
                            let normal = obj_index(parts.next(), attributes.normals.len(), true)?;
                            if vertex < 0 || parts.next().is_some() {
                                return Err("Invalid OBJ face corner");
                            }
                            Ok((vertex as u32, normal, texcoord))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    if corners.len() >= 3 {
                        polygons.push(corners);
                    }
                }
                Some("l") if !finished_first_shape => {
                    let mut previous = None;
                    for word in words {
                        let index = obj_index(word.split('/').next(), mesh.vertices.len(), false)?;
                        let vertex = u32::try_from(index).map_err(|_| "Invalid OBJ line vertex")?;
                        if let Some(start) = previous {
                            line_faces.push([start, vertex, vertex]);
                            has_lines_or_points = true;
                        }
                        previous = Some(vertex);
                    }
                }
                Some("p") if words.next().is_some() => has_lines_or_points = true,
                Some(boundary @ ("g" | "o")) if !finished_first_shape => {
                    append_obj_faces(&mut mesh, &mut attributes, &mut polygons);
                    // A group must contain faces. An object can also contain lines or points.
                    finished_first_shape =
                        !mesh.faces.is_empty() || (boundary == "o" && has_lines_or_points);
                    if !finished_first_shape {
                        line_faces.clear();
                        has_lines_or_points = false;
                    }
                }
                _ => {}
            }
        }
        append_obj_faces(&mut mesh, &mut attributes, &mut polygons);
        if attributes
            .face_texcoords
            .iter()
            .flatten()
            .any(|&index| index < 0 || index as usize >= attributes.texcoords.len())
        {
            attributes.texcoords.clear();
            attributes.face_texcoords.clear();
        }
        if mesh.faces.is_empty() {
            mesh.faces = line_faces;
            attributes.face_normals.resize(mesh.faces.len(), [-1; 3]);
            attributes.face_texcoords.resize(mesh.faces.len(), [-1; 3]);
        }
        if mesh
            .faces
            .iter()
            .flatten()
            .any(|&index| index as usize >= mesh.vertices.len())
        {
            return Err("OBJ face vertex is out of range".into());
        }
        Ok((mesh, attributes))
    }

    pub(super) fn from_file(
        bytes: &[u8],
        path: &str,
        node: &Element,
    ) -> Result<(Self, MeshAttributes), String> {
        let content_type = node.attr("content_type").unwrap_or("");
        let (mut mesh, attributes) = if gmsh::matches_file(path, content_type) {
            (gmsh::read(bytes)?.into_surface(), MeshAttributes::default())
        } else if crate::scene::asset_content_type(content_type, path) == "model/vnd.mujoco.msh" {
            Self::msh(bytes)?
        } else {
            // Native OBJ and STL decoders check the filename even when selected by content type.
            match path.rsplit_once('.').map(|(_, extension)| extension) {
                Some("obj" | "OBJ") => Self::obj(bytes)?,
                Some("stl" | "STL") => (Self::stl(bytes)?, MeshAttributes::default()),
                _ => return Err("Expected an OBJ, binary STL, or MSH mesh".into()),
            }
        };
        mesh.read_inline_geometry(node)?;
        Ok((mesh, attributes))
    }

    pub(super) fn from_inline(node: &Element) -> Result<Self, String> {
        let mut mesh = Self {
            vertices: Vec::new(),
            faces: Vec::new(),
        };
        mesh.read_inline_geometry(node)?;
        if mesh.vertices.len() < 4 {
            return Err("Inline mesh requires at least four vertices".into());
        }
        Ok(mesh)
    }

    fn read_inline_geometry(&mut self, node: &Element) -> Result<(), String> {
        let positions = values(node.attr("vertex").unwrap_or_default())?;
        if positions.len() % 3 != 0 {
            return Err("Inline mesh vertices require three coordinates each".into());
        }
        if !positions.is_empty() {
            if !self.vertices.is_empty() {
                return Err("Repeated mesh vertex specification".into());
            }
            self.vertices = positions
                .chunks_exact(3)
                .map(|position| Vec3::from_column_slice(position).cast::<f32>().cast())
                .collect();
        }
        let indices = node
            .attr("face")
            .unwrap_or_default()
            .split_ascii_whitespace()
            .map(|word| {
                word.parse::<u32>()
                    .map_err(|_| "Invalid inline mesh face index")
            })
            .collect::<Result<Vec<_>, _>>()?;
        if indices.len() % 3 != 0
            || indices
                .iter()
                .any(|&index| index as usize >= self.vertices.len())
        {
            return Err("Invalid inline mesh faces".into());
        }
        if !indices.is_empty() {
            if !self.faces.is_empty() {
                return Err("Repeated mesh face specification".into());
            }
            self.faces = indices
                .chunks_exact(3)
                .map(|face| [face[0], face[1], face[2]])
                .collect();
        }
        Ok(())
    }

    fn msh(bytes: &[u8]) -> Result<(Self, MeshAttributes), String> {
        let (header, data) = bytes.split_at_checked(16).ok_or("Truncated MSH header")?;
        let number =
            |index: usize| i32::from_le_bytes(header[index * 4..index * 4 + 4].try_into().unwrap());
        let [vertices, normals, texcoords, faces] = [0, 1, 2, 3].map(number);
        if vertices < 4
            || faces < 0
            || normals != 0 && normals != vertices
            || texcoords != 0 && texcoords != vertices
        {
            return Err("Invalid MSH element counts".into());
        }
        let length = 12 * (i64::from(vertices) + i64::from(normals) + i64::from(faces))
            + 8 * i64::from(texcoords);
        if usize::try_from(length).ok() != Some(data.len()) {
            return Err("Invalid MSH file length".into());
        }
        let (positions, trailing) = data.split_at(vertices as usize * 12);
        let (normal_data, trailing) = trailing.split_at(normals as usize * 12);
        let (texcoord_data, indices) = trailing.split_at(texcoords as usize * 8);
        let vertices = positions
            .chunks_exact(12)
            .map(|position| {
                Vec3::from_fn(|axis, _| {
                    f64::from(f32::from_le_bytes(
                        position[4 * axis..4 * axis + 4].try_into().unwrap(),
                    ))
                })
            })
            .collect::<Vec<_>>();
        let faces = indices
            .chunks_exact(12)
            .map(|face| {
                let indices = [0, 4, 8]
                    .map(|start| u32::from_le_bytes(face[start..start + 4].try_into().unwrap()));
                if indices
                    .iter()
                    .all(|&index| (index as usize) < vertices.len())
                {
                    Ok(indices)
                } else {
                    Err("MSH face index is out of range")
                }
            })
            .collect::<Result<_, _>>()?;
        Ok((
            Self { vertices, faces },
            MeshAttributes {
                normals: read_msh_floats(normal_data),
                texcoords: read_msh_floats(texcoord_data),
                ..Default::default()
            },
        ))
    }
}

impl MeshAttributes {
    pub(super) fn read_inline(&mut self, node: &Element) -> Result<(), String> {
        if let Some(text) = node
            .attr("normal")
            .filter(|text| !text.trim_ascii().is_empty())
        {
            if !self.normals.is_empty() {
                return Err("Repeated mesh normal specification".into());
            }
            self.normals = inline_attributes(text)?;
            self.face_normals.clear();
        }
        if let Some(text) = node
            .attr("texcoord")
            .filter(|text| !text.trim_ascii().is_empty())
        {
            if !self.texcoords.is_empty() {
                return Err("Repeated mesh texcoord specification".into());
            }
            self.texcoords = inline_attributes(text)?;
            self.face_texcoords.clear();
        }
        if self
            .normals
            .iter()
            .flatten()
            .chain(self.texcoords.iter().flatten())
            .any(|value| !value.is_finite())
        {
            return Err("Nonfinite mesh normal or texture coordinate".into());
        }
        Ok(())
    }

    fn fill_corners(&mut self, mesh: &Mesh, smooth: bool) -> Result<(), String> {
        if self.normals.is_empty() {
            self.normals = generate_normals(mesh, smooth);
            self.face_normals.clear();
        }
        if self.face_normals.is_empty() {
            let normals_per_vertex = self.normals.len() / mesh.vertices.len();
            self.face_normals = mesh
                .faces
                .iter()
                .map(|face| face.map(|vertex| (vertex as usize * normals_per_vertex) as i32))
                .collect();
        }
        if self.texcoords.is_empty() {
            self.face_texcoords = vec![[-1; 3]; mesh.faces.len()];
        } else if self.face_texcoords.is_empty() {
            self.face_texcoords = mesh
                .faces
                .iter()
                .map(|face| face.map(|vertex| vertex as i32))
                .collect();
        }
        if self
            .face_normals
            .iter()
            .flatten()
            .any(|&i| i >= self.normals.len() as i32)
            || self
                .face_texcoords
                .iter()
                .flatten()
                .any(|&i| i >= self.texcoords.len() as i32)
        {
            return Err(
                "Mesh corner references an out-of-range normal or texture coordinate".into(),
            );
        }
        Ok(())
    }
}

fn parse_obj_coordinates<const N: usize>(
    words: std::str::SplitAsciiWhitespace<'_>,
) -> Result<[f32; N], String> {
    let mut result = [0_f32; N];
    for (value, word) in result.iter_mut().zip(words) {
        *value = word.parse().map_err(|_| "Invalid OBJ coordinate")?;
        if !value.is_finite() {
            return Err("Nonfinite OBJ coordinate".into());
        }
    }
    Ok(result)
}

fn obj_index(word: Option<&str>, count: usize, allow_zero: bool) -> Result<i32, &'static str> {
    let Some(word) = word.filter(|word| !word.is_empty()) else {
        return Ok(-1);
    };
    let index: i64 = word.parse().map_err(|_| "Invalid OBJ face index")?;
    if index == 0 && allow_zero {
        return Ok(-1);
    }
    let index = if index < 0 {
        count as i64 + index
    } else {
        index - 1
    };
    if index < 0 {
        return Err("OBJ face index is out of range");
    }
    i32::try_from(index).map_err(|_| "OBJ face index is out of range")
}

fn append_obj_faces(
    mesh: &mut Mesh,
    attributes: &mut MeshAttributes,
    polygons: &mut Vec<Vec<(u32, i32, i32)>>,
) {
    for corners in polygons.drain(..) {
        // Triangles can keep forward references. Triangulating a polygon needs its positions
        // when the OBJ reader finishes the current shape.
        if corners.len() > 3
            && corners
                .iter()
                .any(|corner| corner.0 as usize >= mesh.vertices.len())
        {
            continue;
        }
        triangulate_obj_face(&mesh.vertices, &corners, |triangle| {
            let face = triangle.map(|index| corners[index]);
            mesh.faces.push(face.map(|corner| corner.0));
            attributes.face_normals.push(face.map(|corner| corner.1));
            attributes.face_texcoords.push(face.map(|corner| corner.2));
        });
    }
}

fn triangulate_obj_face(
    positions: &[Vec3],
    corners: &[(u32, i32, i32)],
    mut emit: impl FnMut([usize; 3]),
) {
    let point = |i: usize| positions[corners[i].0 as usize].cast::<f32>();
    match corners.len() {
        0..=2 => return,
        3 => {
            emit([0, 1, 2]);
            return;
        }
        4 => {
            if (point(2) - point(0)).norm_squared() < (point(3) - point(1)).norm_squared() {
                emit([0, 1, 2]);
                emit([0, 2, 3]);
            } else {
                emit([0, 1, 3]);
                emit([1, 2, 3]);
            }
            return;
        }
        _ => {}
    }

    let mut axes = [1, 2];
    for i in 0..corners.len() {
        let [a, b, c] = [i, (i + 1) % corners.len(), (i + 2) % corners.len()].map(point);
        let normal = (b - a).cross(&(c - b)).abs();
        if normal.max() > f32::EPSILON {
            if normal.x <= normal.y || normal.x <= normal.z {
                axes[0] = 0;
                if normal.z > normal.x && normal.z > normal.y {
                    axes[1] = 1;
                }
            }
            break;
        }
    }

    let projected = |index| {
        let p = point(index);
        [p[axes[0]], p[axes[1]]]
    };
    let mut remaining: Vec<_> = (0..corners.len()).collect();
    let mut start = 0;
    let mut attempts = remaining.len();
    let mut previous_len = remaining.len();
    while remaining.len() > 3 && attempts > 0 {
        let count = remaining.len();
        start %= count;
        if previous_len == count {
            attempts -= 1;
        } else {
            attempts = count;
            previous_len = count;
        }
        let offsets = [start, (start + 1) % count, (start + 2) % count];
        let indices = offsets.map(|i| remaining[i]);
        let triangle = indices.map(projected);
        let [[ax, ay], [bx, by], [cx, cy]] = triangle;
        let turn = (bx - ax) * (cy - by) - (by - ay) * (cx - bx);
        let area = 0.5 * (ax * by - ay * bx);
        if turn * area < 0.
            || (3..count)
                .any(|i| obj_point_inside(triangle, projected(remaining[(start + i) % count])))
        {
            start += 1;
            continue;
        }
        emit(indices);
        remaining.remove(offsets[1]);
    }
    if let [a, b, c] = remaining.as_slice() {
        emit([*a, *b, *c]);
    }
}

fn obj_point_inside(triangle: [[f32; 2]; 3], [x, y]: [f32; 2]) -> bool {
    let mut inside = false;
    for (start, end) in [(0, 2), (1, 0), (2, 1)] {
        let [ax, ay] = triangle[start];
        let [bx, by] = triangle[end];
        if (ay > y) != (by > y) && x < (bx - ax) * (y - ay) / (by - ay) + ax {
            inside = !inside;
        }
    }
    inside
}

fn inline_attributes<const N: usize>(text: &str) -> Result<Vec<[f32; N]>, String> {
    let coordinates = values(text)?;
    if coordinates.len() % N != 0 {
        return Err(format!("Expected groups of {N} mesh attribute coordinates"));
    }
    Ok(coordinates
        .chunks_exact(N)
        .map(|entry| std::array::from_fn(|i| entry[i] as f32))
        .collect())
}

fn generate_normals(mesh: &Mesh, smooth: bool) -> Vec<[f32; 3]> {
    let area_vector = |face: &[u32; 3]| {
        let [a, b, c] = face.map(|vertex| mesh.vertices[vertex as usize]);
        (b - a).cross(&(c - a))
    };
    let mut normals = vec![Vector3::<f32>::zeros(); mesh.vertices.len()];
    for face in &mesh.faces {
        let weighted = area_vector(face);
        for &corner in face {
            normals[corner as usize] = (normals[corner as usize].cast::<f64>() + weighted).cast();
        }
    }
    if !smooth {
        let mut removed = vec![Vector3::<f32>::zeros(); mesh.vertices.len()];
        for face in &mesh.faces {
            let weighted = area_vector(face);
            if let Some(direction) = weighted.try_normalize(1e-14) {
                for &corner in face {
                    let corner = corner as usize;
                    let direction_at_vertex = normals[corner]
                        .cast::<f64>()
                        .try_normalize(1e-14)
                        .unwrap_or_else(Vec3::x);
                    if direction.dot(&direction_at_vertex) < 0.8 {
                        removed[corner] = (removed[corner].cast::<f64>() + weighted).cast();
                    }
                }
            }
        }
        for (normal, removed) in normals.iter_mut().zip(removed) {
            *normal -= removed;
        }
    }
    normals
        .into_iter()
        .map(|normal| {
            normal
                .try_normalize(1e-14)
                .unwrap_or_else(Vector3::z)
                .into()
        })
        .collect()
}

fn read_msh_floats<const N: usize>(bytes: &[u8]) -> Vec<[f32; N]> {
    bytes
        .chunks_exact(N * 4)
        .map(|entry| {
            std::array::from_fn(|i| f32::from_le_bytes(entry[i * 4..i * 4 + 4].try_into().unwrap()))
        })
        .collect()
}
