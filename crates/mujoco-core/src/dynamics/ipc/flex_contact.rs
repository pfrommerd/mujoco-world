use std::collections::BTreeSet;

use super::{BAND, ContactKey, ContactPair, Model, Pose, Shape, StaticContact, Vec3, Vertex};
use crate::dynamics::flex::contact::project_triangle;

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

pub(super) struct Topology {
    features: Vec<Feature>,
}

impl Topology {
    pub(super) fn new(model: &Model, vertices: &[Vertex], poses: &[Pose], enabled: bool) -> Self {
        let mut features = Vec::new();
        let mut edges = BTreeSet::new();
        if !enabled {
            return Self { features };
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
        Self { features }
    }

    pub(super) fn candidates(
        &self,
        model: &Model,
        vertices: &[Vertex],
        from: &[Vec3],
        to: &[Vec3],
    ) -> Vec<ContactPair> {
        let mut bounds: Vec<_> = self
            .features
            .iter()
            .map(|&feature| Bounds::new(feature, model, vertices, from, to))
            .collect();
        bounds.sort_unstable_by(|a, b| a.min.x.total_cmp(&b.min.x));
        let mut candidates = Vec::new();
        for (i, a) in bounds.iter().enumerate() {
            for b in bounds[i + 1..].iter().take_while(|b| b.min.x <= a.max.x) {
                if a.max.y < b.min.y || b.max.y < a.min.y || a.max.z < b.min.z || b.max.z < a.min.z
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
                if pair.near_sweep(vertices, from, to) {
                    candidates.push(pair);
                }
            }
        }
        candidates
    }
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
    let normal = if gap > 1e-12 {
        delta / gap
    } else {
        Vec3::zeros()
    };
    (gap - radius, normal, weights)
}

fn closest_segment_parameters(relative: Vec3, a: Vec3, b: Vec3) -> (f64, f64) {
    let aa = a.norm_squared();
    let bb = b.norm_squared();
    let ar = a.dot(&relative);
    let br = b.dot(&relative);
    if aa <= 1e-15 {
        return (
            0.,
            if bb <= 1e-15 {
                0.
            } else {
                (br / bb).clamp(0., 1.)
            },
        );
    }
    if bb <= 1e-15 {
        return ((-ar / aa).clamp(0., 1.), 0.);
    }

    let ab = a.dot(&b);
    let cross = a.cross(&b);
    let determinant = cross.norm_squared();
    let s = if determinant > 1e-8 * aa * bb {
        (cross.dot(&b.cross(&relative)) / determinant).clamp(0., 1.)
    } else {
        0.
    };
    let t = (ab * s + br) / bb;
    if t < 0. {
        ((-ar / aa).clamp(0., 1.), 0.)
    } else if t > 1. {
        (((ab - ar) / aa).clamp(0., 1.), 1.)
    } else {
        (s, t)
    }
}
