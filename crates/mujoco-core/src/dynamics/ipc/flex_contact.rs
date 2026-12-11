use std::collections::{BTreeSet, HashMap};

use super::{BAND, ContactKey, ContactPair, Model, Pose, Shape, StaticContact, Vec3, Vertex};
use crate::dynamics::flex::contact::project_triangle;

const MIN_VALUE: f64 = 1e-15;

#[derive(Clone, Copy)]
enum Feature {
    Vertex(usize),
    Triangle([usize; 3]),
    Edge([usize; 2]),
    Corner {
        geom: usize,
        id: usize,
        point: Vec3,
        radius: f64,
    },
    StaticEdge {
        geom: usize,
        id: usize,
        points: [Vec3; 2],
        radius: f64,
    },
}

impl Feature {
    fn owner(self, vertices: &[Vertex]) -> Owner {
        match self {
            Self::Vertex(vertex) => Owner::Flex(vertices[vertex].flex),
            Self::Triangle([vertex, _, _]) | Self::Edge([vertex, _]) => {
                Owner::Flex(vertices[vertex].flex)
            }
            Self::Corner { geom, .. } | Self::StaticEdge { geom, .. } => Owner::Geom(geom),
        }
    }

    fn vertices(&self) -> &[usize] {
        match self {
            Self::Vertex(vertex) => std::slice::from_ref(vertex),
            Self::Triangle(vertices) => vertices,
            Self::Edge(vertices) => vertices,
            Self::Corner { .. } | Self::StaticEdge { .. } => &[],
        }
    }

    fn contact(self, other: Self) -> Option<(ContactKey, Option<StaticContact>)> {
        match (self, other) {
            (Self::Vertex(vertex), Self::Triangle([a, b, c]))
            | (Self::Triangle([a, b, c]), Self::Vertex(vertex)) => {
                Some((ContactKey::VertexTriangle([vertex, a, b, c]), None))
            }
            (Self::Edge(a), Self::Edge(b)) => {
                let [[a, b], [c, d]] = if a < b { [a, b] } else { [b, a] };
                Some((ContactKey::EdgeEdge([a, b, c, d]), None))
            }
            (
                Self::Corner {
                    geom,
                    id,
                    point,
                    radius,
                },
                Self::Triangle(triangle),
            )
            | (
                Self::Triangle(triangle),
                Self::Corner {
                    geom,
                    id,
                    point,
                    radius,
                },
            ) => Some((
                ContactKey::CornerTriangle(geom, id, triangle),
                Some(StaticContact::Corner(point, radius)),
            )),
            (
                Self::StaticEdge {
                    geom,
                    id,
                    points,
                    radius,
                },
                Self::Edge(edge),
            )
            | (
                Self::Edge(edge),
                Self::StaticEdge {
                    geom,
                    id,
                    points,
                    radius,
                },
            ) => Some((
                ContactKey::StaticEdgeEdge(geom, id, edge),
                Some(StaticContact::Edge(points, radius)),
            )),
            _ => None,
        }
    }
}

fn adjacent_flex_features(first: Feature, second: Feature) -> bool {
    match (first, second) {
        (Feature::Vertex(vertex), Feature::Triangle(triangle))
        | (Feature::Triangle(triangle), Feature::Vertex(vertex)) => triangle.contains(&vertex),
        (Feature::Edge(first), Feature::Edge(second)) => {
            first.iter().any(|vertex| second.contains(vertex))
        }
        _ => false,
    }
}

pub(super) struct Topology {
    features: Vec<Feature>,
    flex_bvh_ranks: Vec<FlexBvhRanks>,
    has_possible_pairs: bool,
}

#[derive(Default)]
struct FlexBvhRanks {
    element_by_vertices: HashMap<[usize; 3], usize>,
    edge_by_vertices: HashMap<[usize; 2], usize>,
    source_edge_by_vertices: HashMap<[usize; 2], usize>,
}

impl Topology {
    pub(super) fn new(model: &Model, vertices: &[Vertex], poses: &[Pose], enabled: bool) -> Self {
        let mut features = Vec::new();
        let mut edges = BTreeSet::new();
        if !enabled {
            return Self {
                features,
                flex_bvh_ranks: Vec::new(),
                has_possible_pairs: false,
            };
        }
        let mut start = 0;
        for flex in model.flexes.iter().filter(|flex| flex.info.dimension == 2) {
            let end = start + flex.info.vertices.len();
            if flex.contact.masks != [0, 0] {
                features.extend((start..end).map(Feature::Vertex));
                for triangle in flex.elements.chunks_exact(3) {
                    let [a, b, c] = [triangle[0], triangle[1], triangle[2]].map(|id| start + id);
                    features.push(Feature::Triangle([a, b, c]));
                    edges.extend([[a, b], [b, c], [c, a]].map(|[a, b]| [a.min(b), a.max(b)]));
                }
            }
            start = end;
        }
        debug_assert_eq!(start, vertices.len());
        features.extend(edges.into_iter().map(Feature::Edge));
        if !vertices.is_empty() {
            for (id, geom) in model.geoms.iter().enumerate() {
                if model.ipc_vertex_geom(id) && (geom.contype != 0 || geom.conaffinity != 0) {
                    add_static_features(&mut features, model, id, &poses[id]);
                }
            }
        }
        let mut owners = Vec::new();
        for owner in features.iter().map(|&feature| feature.owner(vertices)) {
            if !owners.iter().any(|known: &Owner| known.same(owner)) {
                owners.push(owner);
            }
        }
        let has_possible_pairs = owners.iter().enumerate().any(|(index, &first)| {
            owners[index..]
                .iter()
                .any(|&second| first.may_overlap(second, model))
        });
        let flex_bvh_ranks = build_flex_bvh_ranks(model);
        Self {
            features,
            flex_bvh_ranks,
            has_possible_pairs,
        }
    }

    pub(super) fn candidates(
        &self,
        model: &Model,
        vertices: &[Vertex],
        from: &[Vec3],
        to: &[Vec3],
        initial: bool,
    ) -> Vec<ContactPair> {
        // Avoid rebuilding and sorting every per-element bound when the model's
        // flex masks and self-collision settings rule out all owner pairs.
        if !self.has_possible_pairs {
            return Vec::new();
        }
        let mut bounds: Vec<_> = self
            .features
            .iter()
            .map(|&feature| Bounds::new(feature, model, vertices, from, to))
            .collect();
        bounds.sort_unstable_by(|a, b| a.min.x.total_cmp(&b.min.x));
        // Self collision and collision masks are properties of a whole flex, so
        // reject those feature runs before doing the quadratic sweep. Thin bags
        // can have thousands of mutually overlapping element bounds even when
        // their flex has self collision disabled.
        let mut groups: Vec<(Owner, Vec<&Bounds>)> = Vec::new();
        for bound in &bounds {
            if let Some((_, group)) = groups.iter_mut().find(|(owner, _)| owner.same(bound.owner)) {
                group.push(bound);
            } else {
                groups.push((bound.owner, vec![bound]));
            }
        }
        let mut candidates = Vec::new();
        for (group_index, (owner_a, a_group)) in groups.iter().enumerate() {
            for (owner_b, b_group) in &groups[group_index..] {
                if !owner_a.may_overlap(*owner_b, model) {
                    continue;
                }
                for (i, a) in a_group.iter().enumerate() {
                    let start = if owner_a.same(*owner_b) { i + 1 } else { 0 };
                    for b in b_group[start..].iter().take_while(|b| b.min.x <= a.max.x) {
                        if b.max.x < a.min.x {
                            continue;
                        }
                        if a.max.y < b.min.y
                            || b.max.y < a.min.y
                            || a.max.z < b.min.z
                            || b.max.z < a.min.z
                        {
                            continue;
                        }
                        let Some((key, geometry)) = a.feature.contact(b.feature) else {
                            continue;
                        };
                        if !a.overlaps(b, model, vertices) {
                            continue;
                        }
                        let pair = ContactPair::new(key, geometry, vertices, model);
                        if pair.near_sweep(vertices, from, to, initial) {
                            candidates.push(pair);
                        }
                    }
                }
            }
        }
        // MuJoCo keeps the order in which its candidate units visit flexes,
        // vertices, and element BVH leaves. Restore that semantic ordering
        // after the Rust AABB sweep so contact rows reach the IPC solve in a
        // reproducible upstream order.
        candidates.sort_by_key(|pair| {
            native_candidate_order(pair, model, vertices, &self.flex_bvh_ranks)
        });
        candidates
    }
}

fn native_candidate_order(
    pair: &ContactPair,
    model: &Model,
    vertices: &[Vertex],
    bvh_ranks: &[FlexBvhRanks],
) -> (u8, usize, usize, usize, usize, usize, usize) {
    match pair.key {
        ContactKey::Surface(geom, vertex) => (0, geom, vertex, 0, 0, 0, 0),
        ContactKey::CornerTriangle(geom, corner, [a, b, c]) => {
            let flex = vertices[a].flex;
            let element = triangle_element(model, flex, [a, b, c], bvh_ranks);
            (1, flex, corner, element, geom, 0, 0)
        }
        ContactKey::StaticEdgeEdge(geom, edge, [a, b]) => {
            let flex = vertices[a].flex;
            let element = edge_element(model, flex, [a, b], bvh_ranks);
            (2, flex, edge, element, geom, 0, 0)
        }
        ContactKey::VertexTriangle([vertex, a, b, c]) => {
            let flex = vertices[a].flex;
            let element = triangle_element(model, flex, [a, b, c], bvh_ranks);
            (3, flex, vertex, element, a, b, c)
        }
        ContactKey::EdgeEdge([a, b, c, d]) => {
            let first_flex = vertices[a].flex;
            let second_flex = vertices[c].flex;
            let (source_flex, source, target_flex, target) = if first_flex <= second_flex {
                (first_flex, [a, b], second_flex, [c, d])
            } else {
                (second_flex, [c, d], first_flex, [a, b])
            };
            let source_element = source_edge_element(model, source_flex, source, bvh_ranks);
            let target_element = edge_element(model, target_flex, target, bvh_ranks);
            (
                4,
                target_flex,
                source_flex,
                source_element,
                target_element,
                0,
                0,
            )
        }
    }
}

fn triangle_element(
    model: &Model,
    flex: usize,
    triangle: [usize; 3],
    bvh_ranks: &[FlexBvhRanks],
) -> usize {
    let start = model.flexes[flex].info.vertices.start;
    let mut local = triangle.map(|vertex| vertex - start);
    local.sort_unstable();
    bvh_ranks
        .get(flex)
        .and_then(|ranks| ranks.element_by_vertices.get(&local))
        .copied()
        .unwrap_or(usize::MAX)
}

fn edge_element(model: &Model, flex: usize, edge: [usize; 2], bvh_ranks: &[FlexBvhRanks]) -> usize {
    let start = model.flexes[flex].info.vertices.start;
    let mut local = edge.map(|vertex| vertex - start);
    local.sort_unstable();
    bvh_ranks
        .get(flex)
        .and_then(|ranks| ranks.edge_by_vertices.get(&local))
        .copied()
        .unwrap_or(usize::MAX)
}

fn source_edge_element(
    model: &Model,
    flex: usize,
    edge: [usize; 2],
    bvh_ranks: &[FlexBvhRanks],
) -> usize {
    let start = model.flexes[flex].info.vertices.start;
    let mut local = edge.map(|vertex| vertex - start);
    local.sort_unstable();
    bvh_ranks
        .get(flex)
        .and_then(|ranks| ranks.source_edge_by_vertices.get(&local))
        .copied()
        .unwrap_or(usize::MAX)
}

struct ElementBounds {
    id: usize,
    center: Vec3,
    min: Vec3,
    max: Vec3,
}

fn build_flex_bvh_ranks(model: &Model) -> Vec<FlexBvhRanks> {
    const MJEPS: f64 = 1e-15;
    let reference_poses = model.reference_body_poses();
    model
        .flexes
        .iter()
        .map(|flex| {
            if flex.info.dimension != 2 || flex.info.vertices.is_empty() {
                return FlexBvhRanks::default();
            }
            let positions = if flex.grid.is_none() {
                flex.vertices
                    .iter()
                    .map(|&(body, offset)| {
                        reference_poses[body].transform_point(&offset.into()).coords
                    })
                    .collect::<Vec<_>>()
            } else {
                // Interpolated flexes have no directly attached surface
                // vertices in the compiled model. Their leaf order is only a
                // tie-break for a rare equal candidate key, so element order
                // is a stable fallback until a grid-specific reference map is
                // available.
                return FlexBvhRanks {
                    element_by_vertices: flex
                        .info
                        .triangles
                        .iter()
                        .enumerate()
                        .map(|(index, triangle)| {
                            let mut triangle = *triangle;
                            triangle.sort_unstable();
                            (triangle, index)
                        })
                        .collect(),
                    edge_by_vertices: flex
                        .info
                        .edges
                        .iter()
                        .enumerate()
                        .map(|(index, edge)| {
                            let mut edge = *edge;
                            edge.sort_unstable();
                            (edge, index)
                        })
                        .collect(),
                    source_edge_by_vertices: flex
                        .info
                        .edges
                        .iter()
                        .enumerate()
                        .map(|(index, edge)| {
                            let mut edge = *edge;
                            edge.sort_unstable();
                            (edge, index)
                        })
                        .collect(),
                };
            };
            let radius = flex.info.radius;
            let mut elements: Vec<_> = flex
                .elements
                .chunks_exact(3)
                .enumerate()
                .map(|(id, triangle)| {
                    let a = positions[triangle[0]];
                    let b = positions[triangle[1]];
                    let c = positions[triangle[2]];
                    let min = a.inf(&b).inf(&c) - Vec3::repeat(radius);
                    let max = a.sup(&b).sup(&c) + Vec3::repeat(radius);
                    ElementBounds {
                        id,
                        center: (min + max) * 0.5,
                        min,
                        max,
                    }
                })
                .collect();
            let mut leaf_order = Vec::with_capacity(elements.len());
            native_bvh_leaf_order(&mut elements, MJEPS, &mut leaf_order);
            let mut element_ranks = vec![usize::MAX; elements.len()];
            let mut edge_ranks = vec![usize::MAX; flex.info.edges.len()];
            let edge_indices: HashMap<_, _> = flex
                .info
                .edges
                .iter()
                .enumerate()
                .map(|(index, edge)| {
                    let mut edge = *edge;
                    edge.sort_unstable();
                    (edge, index)
                })
                .collect();
            let mut next_edge_rank = 0;
            for (rank, &element) in leaf_order.iter().enumerate() {
                element_ranks[element] = rank;
                let [a, b, c] = flex.info.triangles[element];
                // MuJoCo's simplex edge table visits (1,2), (2,0), (0,1).
                for mut endpoints in [[b, c], [c, a], [a, b]] {
                    endpoints.sort_unstable();
                    if let Some(&edge) = edge_indices.get(&endpoints)
                        && edge_ranks[edge] == usize::MAX
                    {
                        edge_ranks[edge] = next_edge_rank;
                        next_edge_rank += 1;
                    }
                }
            }
            let element_by_vertices = flex
                .info
                .triangles
                .iter()
                .enumerate()
                .map(|(index, triangle)| {
                    let mut triangle = *triangle;
                    triangle.sort_unstable();
                    (triangle, element_ranks[index])
                })
                .collect();
            let edge_by_vertices = edge_indices
                .into_iter()
                .map(|(endpoints, index)| (endpoints, edge_ranks[index]))
                .collect();
            let source_edge_by_vertices = flex
                .info
                .edges
                .iter()
                .enumerate()
                .map(|(index, edge)| {
                    let mut edge = *edge;
                    edge.sort_unstable();
                    (edge, index)
                })
                .collect();
            FlexBvhRanks {
                element_by_vertices,
                edge_by_vertices,
                source_edge_by_vertices,
            }
        })
        .collect()
}

fn native_bvh_leaf_order(elements: &mut [ElementBounds], epsilon: f64, leaves: &mut Vec<usize>) {
    if elements.len() <= 1 {
        if let Some(element) = elements.first() {
            leaves.push(element.id);
        }
        return;
    }
    let (min, max) = elements[1..]
        .iter()
        .fold((elements[0].min, elements[0].max), |(min, max), element| {
            (min.inf(&element.min), max.sup(&element.max))
        });
    let span = max - min;
    let mut axis = 0;
    if span.y >= span.x + epsilon {
        axis = 1;
    }
    if span.z >= span[axis] + epsilon {
        axis = 2;
    }
    let middle = elements.len() / 2;
    elements.select_nth_unstable_by(middle, |a, b| {
        let delta = a.center[axis] - b.center[axis];
        if delta.abs() > epsilon {
            delta.total_cmp(&0.)
        } else {
            a.id.cmp(&b.id)
        }
    });
    let (left, right) = elements.split_at_mut(middle);
    // mjc_candidates pushes child zero and then child one on a LIFO stack,
    // so it visits the right subtree first.
    native_bvh_leaf_order(right, epsilon, leaves);
    native_bvh_leaf_order(left, epsilon, leaves);
}

fn add_static_features(features: &mut Vec<Feature>, model: &Model, geom: usize, pose: &Pose) {
    let shape = model.geoms[geom].shape;
    let size = model.geoms[geom].size;
    let world = |point: Vec3| pose.transform_point(&point.into()).coords;
    let mut corners = Vec::new();
    let mut edges = Vec::new();
    let radius = match shape {
        Shape::Sphere => {
            corners.push(pose.translation.vector);
            size.x
        }
        Shape::Capsule => {
            let axis = [
                world(Vec3::new(0., 0., -size.y)),
                world(Vec3::new(0., 0., size.y)),
            ];
            corners.extend(axis);
            edges.push(axis);
            size.x
        }
        Shape::Box => {
            for x in [-size.x, size.x] {
                for y in [-size.y, size.y] {
                    for z in [-size.z, size.z] {
                        corners.push(world(Vec3::new(x, y, z)));
                    }
                }
            }
            for axis in 0..3 {
                let first = (axis + 1) % 3;
                let second = (axis + 2) % 3;
                for a in [-size[first], size[first]] {
                    for b in [-size[second], size[second]] {
                        let mut start = Vec3::zeros();
                        start[first] = a;
                        start[second] = b;
                        let mut end = start;
                        start[axis] = -size[axis];
                        end[axis] = size[axis];
                        edges.push([world(start), world(end)]);
                    }
                }
            }
            0.
        }
        Shape::Mesh(mesh) => {
            corners.extend(
                model.meshes[mesh]
                    .vertices
                    .iter()
                    .map(|point| world(point.cast::<f32>().cast::<f64>())),
            );
            for polygon in &model.mesh_frames[mesh].polygons {
                for (a, b) in polygon
                    .vertices
                    .iter()
                    .zip(polygon.vertices.iter().cycle().skip(1))
                {
                    if a < b {
                        edges.push([corners[*a], corners[*b]]);
                    }
                }
            }
            0.
        }
        _ => return,
    };
    features.extend(
        corners
            .into_iter()
            .enumerate()
            .map(|(id, point)| Feature::Corner {
                geom,
                id,
                point,
                radius,
            }),
    );
    features.extend(
        edges
            .into_iter()
            .enumerate()
            .map(|(id, points)| Feature::StaticEdge {
                geom,
                id,
                points,
                radius,
            }),
    );
}

#[derive(Clone, Copy)]
enum Owner {
    Flex(usize),
    Geom(usize),
}

impl Owner {
    fn same(self, other: Self) -> bool {
        matches!((self, other), (Self::Flex(a), Self::Flex(b)) if a == b)
            || matches!((self, other), (Self::Geom(a), Self::Geom(b)) if a == b)
    }

    fn may_overlap(self, other: Self, model: &Model) -> bool {
        match (self, other) {
            (Self::Flex(a), Self::Flex(b)) => {
                let contact = model.flexes[a].contact;
                contact.overlaps(model.flexes[b].contact.masks)
                    && (a != b || contact.self_collision != 0)
            }
            (Self::Flex(flex), Self::Geom(geom)) | (Self::Geom(geom), Self::Flex(flex)) => {
                let geom = &model.geoms[geom];
                model.flexes[flex]
                    .contact
                    .overlaps([geom.contype, geom.conaffinity])
            }
            (Self::Geom(_), Self::Geom(_)) => false,
        }
    }
}

struct Bounds {
    feature: Feature,
    owner: Owner,
    min: Vec3,
    max: Vec3,
}

impl Bounds {
    fn new(
        feature: Feature,
        model: &Model,
        vertices: &[Vertex],
        from: &[Vec3],
        to: &[Vec3],
    ) -> Self {
        if let Feature::Corner {
            geom,
            point,
            radius,
            ..
        } = feature
        {
            return Self::fixed(feature, geom, [point; 2], radius);
        }
        if let Feature::StaticEdge {
            geom,
            points,
            radius,
            ..
        } = feature
        {
            return Self::fixed(feature, geom, points, radius);
        }
        let ids = feature.vertices();
        let first = &vertices[ids[0]];
        let position = first.point + from[ids[0]];
        let mut min = position;
        let mut max = position;
        for &id in ids {
            let begin = vertices[id].point + from[id];
            let end = vertices[id].point + to[id];
            min = min.inf(&begin).inf(&end);
            max = max.sup(&begin).sup(&end);
        }
        // Conservative even for proposals that reverse or have large tangential travel.
        let travel = ids
            .iter()
            .map(|&id| (to[id] - from[id]).norm())
            .fold(0., f64::max);
        let radius = model.flexes[first.flex].info.radius;
        let padding = Vec3::repeat(radius + radius.min(BAND) + travel);
        Self {
            feature,
            owner: Owner::Flex(first.flex),
            min: min - padding,
            max: max + padding,
        }
    }

    fn fixed(feature: Feature, geom: usize, [a, b]: [Vec3; 2], radius: f64) -> Self {
        let padding = Vec3::repeat(radius);
        Self {
            feature,
            owner: Owner::Geom(geom),
            min: a.inf(&b) - padding,
            max: a.sup(&b) + padding,
        }
    }

    fn overlaps(&self, other: &Self, model: &Model, vertices: &[Vertex]) -> bool {
        match (self.owner, other.owner) {
            (Owner::Flex(a), Owner::Flex(b)) => {
                let contact = model.flexes[a].contact;
                contact.overlaps(model.flexes[b].contact.masks)
                    && (a != b || contact.self_collision != 0)
                    // Native continuous collision omits vertex/triangle and
                    // edge/edge pairs that share a flex vertex: these are
                    // topological neighbours, not self-contact candidates.
                    && (a != b || !adjacent_flex_features(self.feature, other.feature))
                    && !self.feature.vertices().iter().any(|&left| {
                        vertices[left].body.is_some_and(|body| {
                            other
                                .feature
                                .vertices()
                                .iter()
                                .any(|&right| vertices[right].body == Some(body))
                        })
                    })
            }
            (Owner::Flex(flex), Owner::Geom(geom)) | (Owner::Geom(geom), Owner::Flex(flex)) => {
                let geom = &model.geoms[geom];
                model.flexes[flex]
                    .contact
                    .overlaps([geom.contype, geom.conaffinity])
            }
            (Owner::Geom(_), Owner::Geom(_)) => false,
        }
    }
}

pub(super) fn sample(key: ContactKey, [a, b, c, d]: [Vec3; 4]) -> (f64, Vec3, [f64; 4]) {
    let (delta, weights) = match key {
        ContactKey::VertexTriangle(_) => {
            let (closest, [u, v, w]) = project_triangle(a, [b, c, d]);
            (a - closest, [1., -u, -v, -w])
        }
        ContactKey::EdgeEdge(_) => {
            let (ab, cd) = (b - a, d - c);
            let (s, t) = closest_segment_parameters(a - c, ab, cd);
            ((a + s * ab) - (c + t * cd), [1. - s, s, t - 1., -t])
        }
        _ => unreachable!("static contact is sampled separately"),
    };
    gap_normal(delta, weights, 0.)
}

pub(super) fn corner_triangle(
    point: Vec3,
    [a, b, c, _]: [Vec3; 4],
    radius: f64,
) -> (f64, Vec3, [f64; 4]) {
    let (closest, [u, v, w]) = project_triangle(point, [a, b, c]);
    gap_normal(point - closest, [-u, -v, -w, 0.], radius)
}

pub(super) fn static_edge_edge(
    [a, b]: [Vec3; 2],
    [c, d, ..]: [Vec3; 4],
    radius: f64,
) -> (f64, Vec3, [f64; 4]) {
    let (ab, cd) = (b - a, d - c);
    let (s, t) = closest_segment_parameters(a - c, ab, cd);
    gap_normal((a + s * ab) - (c + t * cd), [t - 1., -t, 0., 0.], radius)
}

fn gap_normal(delta: Vec3, weights: [f64; 4], radius: f64) -> (f64, Vec3, [f64; 4]) {
    let gap = delta.norm();
    let normal = if gap >= MIN_VALUE {
        delta / gap
    } else {
        Vec3::zeros()
    };
    (gap - radius, normal, weights)
}

fn closest_segment_parameters(relative: Vec3, a: Vec3, b: Vec3) -> (f64, f64) {
    const MIN_VALUE: f64 = 1e-15;
    const SIN2: f64 = 1e-8;
    let [ab, cd, ca] = [a, b, relative];
    let [dot1, dot2, dot3, dot4, dot5] = [
        ipc_dot3(ab, ab),
        ipc_dot3(cd, cd),
        ipc_dot3(cd, ca),
        ipc_dot3(ab, ca),
        ipc_dot3(ab, cd),
    ];
    if dot1 <= MIN_VALUE {
        return (
            0.,
            if dot2 <= MIN_VALUE {
                0.
            } else {
                (dot3 / dot2).clamp(0., 1.)
            },
        );
    }
    if dot2 <= MIN_VALUE {
        return ((-dot4 / dot1).clamp(0., 1.), 0.);
    }

    let s0 = -dot4 / dot1;
    let s1 = (dot5 - dot4) / dot1;
    let cross = ipc_cross(ab, cd);
    let determinant = ipc_dot3(cross, cross);
    if determinant > SIN2 * dot1 * dot2 {
        let cross_ca = ipc_cross(cd, ca);
        let s = (ipc_dot3(cross, cross_ca) / determinant).clamp(0., 1.);
        clamp_segment_parameters(s, (dot5 * s + dot3) / dot2, s0, s1)
    } else {
        clamp_segment_parameters(0., dot3 / dot2, s0, s1)
    }
}

fn ipc_dot3(a: Vec3, b: Vec3) -> f64 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

fn ipc_cross(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )
}

fn clamp_segment_parameters(s: f64, t: f64, s0: f64, s1: f64) -> (f64, f64) {
    if t < 0. {
        (s0.clamp(0., 1.), 0.)
    } else if t > 1. {
        (s1.clamp(0., 1.), 1.)
    } else {
        (s, t)
    }
}

#[cfg(test)]
mod tests {
    use super::{Feature, Topology, Vec3, Vertex, adjacent_flex_features, gap_normal};
    use crate::{Assets, mjcf::Model};

    #[test]
    fn topology_skips_bounds_when_owner_masks_rule_out_all_pairs() {
        let xml = r#"<mujoco>
          <option integrator="discrete"><flag ipc="enable"/></option>
          <worldbody>
            <flexcomp name="sheet" type="grid" dim="2" count="3 3 1"
                      spacing=".05 .05 .05" dof="trilinear" cellcount="1 1 1"
                      radius=".004" mass=".08" pos="0 0 .025" euler="6 11 -3">
              <contact selfcollide="none"/>
              <elasticity young="110" poisson=".27" thickness=".004" elastic2d="stretch"/>
            </flexcomp>
          </worldbody>
        </mujoco>"#;
        let model = Model::from_xml(xml, &Assets::new()).unwrap();
        let vertices = model
            .flexes
            .iter()
            .enumerate()
            .flat_map(|(flex, compiled)| {
                compiled.info.vertices.clone().map(move |id| Vertex {
                    id,
                    flex,
                    body: None,
                    point: Vec3::zeros(),
                    jacobian: Vec::new(),
                    mass: 0.,
                    free: false,
                })
            })
            .collect::<Vec<_>>();
        let topology = Topology::new(&model, &vertices, &[], true);
        assert!(!topology.has_possible_pairs);
        let positions = vec![Vec3::zeros(); vertices.len()];
        assert!(
            topology
                .candidates(&model, &vertices, &positions, &positions, true)
                .is_empty()
        );
    }

    #[test]
    fn flex_self_contact_excludes_topologically_adjacent_features() {
        assert!(adjacent_flex_features(
            Feature::Vertex(4),
            Feature::Triangle([2, 4, 8])
        ));
        assert!(adjacent_flex_features(
            Feature::Triangle([2, 4, 8]),
            Feature::Vertex(4)
        ));
        assert!(adjacent_flex_features(
            Feature::Edge([1, 4]),
            Feature::Edge([4, 7])
        ));
        assert!(!adjacent_flex_features(
            Feature::Vertex(4),
            Feature::Triangle([2, 5, 8])
        ));
        assert!(!adjacent_flex_features(
            Feature::Edge([1, 4]),
            Feature::Edge([5, 7])
        ));
    }

    #[test]
    fn gap_normal_matches_native_min_value_guard() {
        let delta = Vec3::new(5e-13, 0., 0.);
        let (_, normal, _) = gap_normal(delta, [1., 0., 0., 0.], 0.);
        assert_eq!(normal, Vec3::x());

        let (_, zero_normal, _) = gap_normal(Vec3::zeros(), [1., 0., 0., 0.], 0.);
        assert_eq!(zero_normal, Vec3::zeros());
    }
}
