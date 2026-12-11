//! Seed construction, horizon expansion, and witness recovery for EPA.

use nalgebra::Matrix3;

use super::{MIN_DISTANCE_SQUARED, MIN_VALUE, Vec3, Vertex, dot, norm, simplex};

const TETRAHEDRON: [[usize; 3]; 4] = [[0, 1, 2], [0, 3, 1], [0, 2, 3], [3, 2, 1]];
// First three vertices form the equator and the last two are the poles.
const BIPYRAMID: [[usize; 3]; 6] = [
    [3, 0, 1],
    [3, 2, 0],
    [3, 1, 2],
    [4, 1, 0],
    [4, 0, 2],
    [4, 2, 1],
];

#[derive(Clone, Copy)]
struct Face {
    vertices: [usize; 3],
    neighbors: [usize; 3],
    projection: Vec3,
    squared_distance: f64,
    map_slot: Option<usize>,
    deleted: bool,
}

struct Polytope {
    vertices: Vec<Vertex>,
    faces: Vec<Face>,
    candidates: Vec<usize>,
    center: Vec3,
}

impl Polytope {
    fn new(vertices: Vec<Vertex>, faces: &[[usize; 3]], center: Vec3) -> Option<Self> {
        let mut polytope = Self {
            vertices,
            faces: Vec::new(),
            candidates: Vec::new(),
            center,
        };
        for (i, &vertices) in faces.iter().enumerate() {
            let mut neighbors = [0; 3];
            for edge in 0..3 {
                let start = vertices[edge];
                let end = vertices[(edge + 1) % 3];
                neighbors[edge] = faces.iter().enumerate().find_map(|(j, face)| {
                    (i != j && face.contains(&start) && face.contains(&end)).then_some(j)
                })?;
            }
            let face = polytope.add_face(vertices, neighbors)?;
            polytope.insert_candidate(face);
        }
        Some(polytope)
    }

    fn add_face(&mut self, vertices: [usize; 3], neighbors: [usize; 3]) -> Option<usize> {
        let [a, b, c] = vertices.map(|i| self.vertices[i].point);
        let mut projection = simplex::plane(c, b, a)?;
        if dot(projection, a - self.center) < 0. {
            projection = -projection;
        }
        let index = self.faces.len();
        self.faces.push(Face {
            vertices,
            neighbors,
            projection,
            squared_distance: dot(projection, projection),
            map_slot: None,
            deleted: false,
        });
        Some(index)
    }

    fn insert_candidate(&mut self, face: usize) {
        self.faces[face].map_slot = Some(self.candidates.len());
        self.candidates.push(face);
    }

    fn delete_face(&mut self, face: usize) {
        if let Some(slot) = self.faces[face].map_slot.take() {
            self.candidates.swap_remove(slot);
            if let Some(&moved) = self.candidates.get(slot) {
                self.faces[moved].map_slot = Some(slot);
            }
        }
        self.faces[face].deleted = true;
    }

    fn horizon(
        &mut self,
        face: usize,
        point: Vec3,
        max_edges: usize,
    ) -> Option<Vec<(usize, usize)>> {
        let mut edges = Vec::new();
        let mut stack = Vec::new();
        let initial = self.faces[face];
        self.delete_face(face);
        // DFS starts at the selected face and visits the remaining neighbors
        // cyclically. The resulting edge order also orders the new faces.
        Self::push_neighbors(initial, [0, 1, 2], &mut stack);
        while let Some((face_id, vertex)) = stack.pop() {
            let face = self.faces[face_id];
            if face.deleted {
                continue;
            }
            let edge = face.vertices.iter().position(|&id| id == vertex)?;
            let visible = dot(face.projection, point) - face.squared_distance
                > (MIN_VALUE * face.squared_distance.sqrt()).max(MIN_VALUE);
            if visible {
                self.delete_face(face_id);
                Self::push_neighbors(face, [(edge + 1) % 3, (edge + 2) % 3], &mut stack);
            } else {
                edges.push((face_id, edge));
                if edges.len() > max_edges {
                    return None;
                }
            }
        }
        (edges.len() >= 3).then_some(edges)
    }

    fn push_neighbors<const N: usize>(
        face: Face,
        edges: [usize; N],
        stack: &mut Vec<(usize, usize)>,
    ) {
        for i in edges.into_iter().rev() {
            stack.push((face.neighbors[i], face.vertices[(i + 1) % 3]));
        }
    }
}

fn support_along(support: &impl Fn(Vec3) -> Vertex, direction: Vec3) -> Vertex {
    let len = norm(direction);
    support(if len > MIN_VALUE {
        direction / len
    } else {
        Vec3::x()
    })
}

fn repeated_support(vertices: &[Vertex], candidate: Vertex, discrete: bool) -> bool {
    discrete
        && vertices.iter().any(|existing| {
            existing.first_support == candidate.first_support
                && existing.second_support == candidate.second_support
        })
}

fn signed_volumes(a: Vec3, b: Vec3, triangle: [Vec3; 3]) -> [f64; 3] {
    let axis = b - a;
    let [u, v, w] = triangle.map(|point| point - a);
    [
        simplex::determinant(u, v, axis),
        simplex::determinant(v, w, axis),
        simplex::determinant(w, u, axis),
    ]
}

fn crosses(volumes: [f64; 3], tolerance: f64) -> bool {
    volumes.iter().all(|&v| v >= tolerance) || volumes.iter().all(|&v| v <= -tolerance)
}

fn same_side([a, b, c]: [Vec3; 3], opposite: Vec3) -> bool {
    let normal = (b - a).cross(&(c - a));
    let left = dot(normal, opposite - a);
    let right = dot(normal, -a);
    (left > 0. && right > 0.) || (left < 0. && right < 0.)
}

fn closest_face(poly: &Polytope) -> (usize, f64) {
    poly.faces
        .iter()
        .enumerate()
        .map(|(i, f)| (i, f.squared_distance))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap()
}

fn tetrahedron(
    vertices: [Vertex; 4],
    support: &impl Fn(Vec3) -> Vertex,
    tolerance: f64,
) -> Option<Polytope> {
    let points = vertices.map(|v| v.point);
    let [a, b, c, d] = points;
    let center = (a + b + c + d) * 0.25;
    let try_triangle =
        |face: [usize; 3]| triangle(face.map(|i| vertices[i]), support, tolerance, true);
    for face in TETRAHEDRON {
        let [a, b, c] = face.map(|i| points[i]);
        let projection = simplex::plane(c, b, a);
        if projection.is_none_or(|point| dot(point, point) < MIN_DISTANCE_SQUARED) {
            return try_triangle(face);
        }
    }
    let poly = Polytope::new(vertices.to_vec(), &TETRAHEDRON, center)?;
    if (0..4).all(|i| {
        same_side(
            [points[i], points[(i + 1) % 4], points[(i + 2) % 4]],
            points[(i + 3) % 4],
        )
    }) {
        Some(poly)
    } else {
        let (face, distance) = closest_face(&poly);
        (distance < MIN_DISTANCE_SQUARED)
            .then(|| try_triangle(TETRAHEDRON[face]))
            .flatten()
    }
}

fn on_triangle(points: [Vec3; 3], point: Vec3) -> bool {
    let weights = simplex::triangle_affine(points, point);
    weights.iter().all(|&value| value >= 0.)
        && norm(simplex::weighted(points, weights) - point) < MIN_VALUE
}

fn recover_bipyramid(indices: &mut [usize; 5], volumes: [f64; 3]) -> bool {
    for i in 0..3 {
        if volumes[i] > 0. && volumes[(i + 1) % 3] < -MIN_VALUE && volumes[(i + 2) % 3] < -MIN_VALUE
        {
            *indices = [
                indices[(i + 2) % 3],
                indices[4],
                indices[3],
                indices[i],
                indices[(i + 1) % 3],
            ];
            return true;
        }
    }
    let i = (0..3)
        .min_by(|&i, &j| volumes[i].total_cmp(&volumes[j]))
        .unwrap();
    [indices[0], indices[1]] = [indices[i], indices[(i + 1) % 3]];
    false
}

fn center(vertices: &[Vertex], indices: &[usize], fraction: f64) -> Vec3 {
    indices
        .iter()
        .map(|&i| vertices[i].point)
        .reduce(|a, b| a + b)
        .unwrap()
        * fraction
}

fn triangle(
    vertices: [Vertex; 3],
    support: &impl Fn(Vec3) -> Vertex,
    tolerance: f64,
    allow_segment: bool,
) -> Option<Polytope> {
    let points = vertices.map(|v| v.point);
    let [a, b, c] = points;
    let normal = (b - a).cross(&(c - a));
    let length = norm(normal);
    if length < MIN_VALUE {
        return None;
    }
    let negative = support_along(support, -normal);
    let positive = support_along(support, normal);
    if on_triangle(points, positive.point)
        || on_triangle(points, negative.point)
        || dot(normal, positive.point - a) < MIN_VALUE * length
        || dot(-normal, negative.point - a) < MIN_VALUE * length
    {
        return None;
    }

    let all = [vertices[0], vertices[1], vertices[2], negative, positive];
    let mut indices = [0, 1, 2, 4, 3];
    let volumes = signed_volumes(positive.point, negative.point, points);
    let bipyramid = crosses(volumes, 0.) || recover_bipyramid(&mut indices, volumes);
    let (faces, opposite, active) = if bipyramid {
        (&BIPYRAMID[..], &[2, 1, 0, 2, 1, 0][..], &indices[..])
    } else {
        const RECOVERED_TETRAHEDRON: [[usize; 3]; 4] = [[0, 1, 3], [0, 4, 1], [0, 3, 4], [4, 3, 1]];
        (&RECOVERED_TETRAHEDRON[..], &[4, 3, 1, 0][..], &indices[..])
    };
    let polytope_center = if bipyramid {
        center(&all, active, 0.2)
    } else {
        center(
            &all,
            &[indices[0], indices[1], indices[3], indices[4]],
            0.25,
        )
    };
    let faces: Vec<_> = faces.iter().map(|face| face.map(|i| active[i])).collect();
    let poly = Polytope::new(all.to_vec(), &faces, polytope_center);
    if poly.as_ref().is_none_or(|p| {
        p.faces
            .iter()
            .any(|f| f.squared_distance < MIN_DISTANCE_SQUARED)
    }) {
        if allow_segment {
            for [u, v] in [[0, 1], [1, 2], [2, 0]] {
                if dot(points[u], points[v]) < 0.
                    && simplex::line(points[u], points[v])
                        .is_some_and(|p| dot(p, p) < MIN_DISTANCE_SQUARED)
                {
                    return segment([vertices[u], vertices[v]], support, tolerance);
                }
            }
        }
        return None;
    }
    let poly = poly?;
    let contains = poly.faces.iter().zip(opposite).all(|(face, &opposite)| {
        face.squared_distance < tolerance * tolerance
            || same_side(
                face.vertices.map(|i| all[i].point),
                all[indices[opposite]].point,
            )
    });
    contains.then_some(poly)
}

fn segment(
    [first, second]: [Vertex; 2],
    support: &impl Fn(Vec3) -> Vertex,
    tolerance: f64,
) -> Option<Polytope> {
    let [a, b] = [first.point, second.point];
    let axis = b - a;
    let coordinate = (0..3)
        .min_by(|&i, &j| axis[i].abs().total_cmp(&axis[j].abs()))
        .unwrap();
    let perpendicular = [Vec3::x(), Vec3::y(), Vec3::z()][coordinate].cross(&axis);
    let [x, y, z] = (axis / norm(axis)).into();
    let cos = -0.5;
    let sin = 0.86602540378;
    let scale = 1. - cos;
    let rotation = Matrix3::new(
        cos + x * x * scale,
        x * y * scale - z * sin,
        x * z * scale + y * sin,
        y * x * scale + z * sin,
        cos + y * y * scale,
        y * z * scale - x * sin,
        z * x * scale - y * sin,
        z * y * scale + x * sin,
        cos + z * z * scale,
    );
    let rotate = |v| Vec3::from_fn(|i, _| dot(rotation.row(i).transpose(), v));
    let next = rotate(perpendicular);
    let mut equator = [perpendicular, next, rotate(next)].map(|d| support_along(support, d));
    let squared = dot(axis, axis);
    let volume_tolerance = MIN_VALUE * squared * squared.sqrt();
    let volumes = signed_volumes(a, b, equator.map(|v| v.point));
    if !crosses(volumes, volume_tolerance) {
        let i = (0..3)
            .min_by(|&i, &j| volumes[i].total_cmp(&volumes[j]))
            .unwrap();
        let [u, v, w] = [i, (i + 1) % 3, (i + 2) % 3].map(|i| equator[i].point);
        let edge = v - u;
        let sign = if dot(w - a, axis) >= 0.5 * squared {
            1e-3
        } else {
            -1e-3
        };
        let direction = edge.cross(&axis) + axis * (sign * norm(edge));
        let extra = support_along(support, direction);
        for j in [i, (i + 1) % 3, (i + 2) % 3] {
            let mut replacement = equator;
            replacement[j] = extra;
            let ordered = [i, (i + 1) % 3, (i + 2) % 3].map(|index| replacement[index].point);
            if crosses(signed_volumes(a, b, ordered), volume_tolerance) {
                equator = replacement;
                break;
            }
        }
    }

    let faces = [
        [0, 2, 3],
        [0, 4, 2],
        [0, 3, 4],
        [1, 3, 2],
        [1, 2, 4],
        [1, 4, 3],
    ];
    let vertices = [first, second, equator[0], equator[1], equator[2]];
    let center = center(&vertices, &[0, 1, 2, 3, 4], 0.2);
    let is_convex = crosses(signed_volumes(a, b, equator.map(|v| v.point)), 0.);
    for (face, [_, u, v]) in faces.into_iter().enumerate() {
        let [p, q, r] = faces[face].map(|i| vertices[i].point);
        if simplex::plane(r, q, p).is_none_or(|point| dot(point, point) < MIN_DISTANCE_SQUARED) {
            let lhs = [first, vertices[u], vertices[v]];
            let rhs = [second, vertices[v], vertices[u]];
            let quality = |tri: [Vertex; 3]| {
                let points = tri.map(|v| v.point);
                let [a, b, c] = points;
                let normal = (b - a).cross(&(c - a));
                let closest = simplex::weighted(points, simplex::triangle_weights(points));
                (dot(normal, normal), dot(closest, closest))
            };
            let (area1, distance1) = quality(lhs);
            let (area2, distance2) = quality(rhs);
            let prefer_rhs = if (area1 < MIN_VALUE) != (area2 < MIN_VALUE) {
                area1 < MIN_VALUE
            } else {
                distance2 < distance1
            };
            return triangle(
                if prefer_rhs { rhs } else { lhs },
                support,
                tolerance,
                false,
            );
        }
    }
    if !is_convex {
        return None;
    }
    Polytope::new(vertices.to_vec(), &faces, center)
}

pub(super) struct Penetration {
    pub distance: f64,
    pub witnesses: [Vec3; 2],
    pub first_support: [Option<usize>; 3],
    pub second_support: [Option<usize>; 3],
}

pub(super) fn penetration(
    seed: &[Vertex],
    support: &impl Fn(Vec3) -> Vertex,
    tolerance: f64,
    iterations: u32,
    discrete: bool,
) -> Option<Penetration> {
    let mut poly = match seed {
        &[a, b] => segment([a, b], support, tolerance),
        &[a, b, c] => triangle([a, b, c], support, tolerance, true),
        &[a, b, c, d] => tetrahedron([a, b, c, d], support, tolerance),
        _ => None,
    }?;
    let mut upper = f64::INFINITY;
    let mut upper_squared = f64::INFINITY;
    let mut previous = None;
    'expand: for iteration in 0..iterations.min(1000) {
        let Some(face_id) = poly.candidates.iter().copied().min_by(|&i, &j| {
            poly.faces[i]
                .squared_distance
                .total_cmp(&poly.faces[j].squared_distance)
        }) else {
            break;
        };
        let face = poly.faces[face_id];
        let lower_squared = face.squared_distance;
        if lower_squared > upper_squared {
            break;
        }
        previous = Some(face);
        if lower_squared <= 0. {
            break;
        }
        let lower = lower_squared.sqrt();
        let vertex = support_along(support, face.projection);
        let bound = dot(face.projection, vertex.point) / lower;
        if bound < upper {
            upper = bound;
            upper_squared = upper * upper;
        }
        if bound - lower < tolerance {
            if iteration == 0 && upper < lower - tolerance {
                return None;
            }
            break;
        }
        // MuJoCo's EPA terminates when a discrete pair returns a support
        // vertex pair already present in the polytope. Without this check a
        // repeated mesh/box support can create a zero-area horizon expansion
        // and select a different final face in near-degenerate contacts.
        if repeated_support(&poly.vertices, vertex, discrete) {
            break;
        }
        let edges = poly.horizon(
            face_id,
            vertex.point,
            24 + iterations.saturating_sub(35) as usize,
        )?;
        let first_face = poly.faces.len();
        if edges.len()
            > (iterations as usize)
                .saturating_mul(6)
                .saturating_sub(first_face)
        {
            break;
        }
        let apex = poly.vertices.len();
        poly.vertices.push(vertex);
        let edge_count = edges.len();
        for (i, (neighbor, edge)) in edges.into_iter().enumerate() {
            let boundary = &mut poly.faces[neighbor];
            let a = boundary.vertices[edge];
            let b = boundary.vertices[(edge + 1) % 3];
            boundary.neighbors[edge] = first_face + i;
            let neighbors = [
                first_face + (i + edge_count - 1) % edge_count,
                neighbor,
                first_face + (i + 1) % edge_count,
            ];
            let Some(new) = poly.add_face([apex, b, a], neighbors) else {
                break 'expand;
            };
            let distance = poly.faces[new].squared_distance;
            if distance == 0. {
                break 'expand;
            }
            if distance >= lower_squared && distance <= upper_squared {
                poly.insert_candidate(new);
            }
        }
    }
    let face = previous?;
    let vertices = face.vertices.map(|i| poly.vertices[i]);
    let weights = simplex::triangle_affine(vertices.map(|v| v.point), face.projection);
    #[cfg(test)]
    if std::env::var_os("MUJOCO_PARITY_TRACE_CAPSULE_MESH").is_some() {
        eprintln!(
            "PARITY_EPA_FACE\tverts={:?}\tprojection={:?}\td2={}\tweights={weights:?}\twitnesses={:?}",
            face.vertices,
            face.projection,
            face.squared_distance,
            vertices.map(|v| (v.point, v.witnesses, v.first_support, v.second_support))
        );
    }
    let witnesses =
        std::array::from_fn(|i| simplex::weighted(vertices.map(|v| v.witnesses[i]), weights));
    Some(Penetration {
        distance: face.squared_distance.sqrt(),
        witnesses,
        first_support: vertices.map(|vertex| vertex.first_support),
        second_support: vertices.map(|vertex| vertex.second_support),
    })
}

#[cfg(test)]
mod tests {
    use super::super::{Vec3, Vertex};
    use super::repeated_support;

    #[test]
    fn repeated_support_requires_both_indices_and_discrete_shapes() {
        let vertex = |first_support, second_support| Vertex {
            point: Vec3::zeros(),
            witnesses: [Vec3::zeros(); 2],
            first_support,
            second_support,
        };
        let existing = [vertex(Some(7), Some(3)), vertex(Some(8), Some(4))];
        assert!(repeated_support(&existing, vertex(Some(7), Some(3)), true));
        assert!(!repeated_support(&existing, vertex(Some(7), Some(4)), true));
        assert!(!repeated_support(
            &existing,
            vertex(Some(7), Some(3)),
            false
        ));
        assert!(!repeated_support(&existing, vertex(None, None), true));
    }
}
