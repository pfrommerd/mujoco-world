//! Closest-point subalgorithm from MuJoCo's GJK implementation.

use super::{MIN_VALUE, Vec3, dot};

pub(super) fn line(a: Vec3, b: Vec3) -> Option<Vec3> {
    let edge = b - a;
    let squared = dot(edge, edge);
    (squared >= MIN_VALUE * MIN_VALUE).then(|| b - (dot(b, edge) / squared) * edge)
}

pub(super) fn plane(a: Vec3, b: Vec3, c: Vec3) -> Option<Vec3> {
    let ab = b - a;
    let ac = c - a;
    let bc = c - b;
    let normals = [bc.cross(&ab), ab.cross(&ac), ac.cross(&bc)];
    for (i, (normal, point)) in normals.into_iter().zip([b, a, c]).enumerate() {
        let squared = dot(normal, normal);
        if squared == 0. {
            return None;
        }
        let offset = dot(normal, point);
        if i == 2 || (offset != 0. && squared > MIN_VALUE) {
            return Some(normal * (offset / squared));
        }
    }
    unreachable!()
}

pub(super) fn determinant(a: Vec3, b: Vec3, c: Vec3) -> f64 {
    dot(a, b.cross(&c))
}

fn same_sign(a: f64, b: f64) -> bool {
    (a > 0. && b > 0.) || (a < 0. && b < 0.)
}

pub(super) fn weighted<const N: usize>(vertices: [Vec3; N], weights: [f64; N]) -> Vec3 {
    weights
        .into_iter()
        .zip(vertices)
        .map(|(weight, vertex)| weight * vertex)
        .reduce(|a, b| a + b)
        .unwrap_or_default()
}

fn segment_weights(a: Vec3, b: Vec3) -> [f64; 2] {
    let Some(point) = line(a, b) else {
        return [0., 1.];
    };
    let d = a - b;
    // Later coordinates win ties.
    let axis = (0..3)
        .max_by(|&i, &j| d[i].abs().total_cmp(&d[j].abs()))
        .unwrap();
    let left = point[axis] - b[axis];
    let right = a[axis] - point[axis];
    match (same_sign(d[axis], left), same_sign(d[axis], right)) {
        (true, true) => [left / d[axis], right / d[axis]],
        (true, false) => [1., 0.],
        _ => [0., 1.],
    }
}

fn triangle_cofactors([a, b, c]: [Vec3; 3], point: Vec3) -> (f64, [f64; 3]) {
    let ab = b - a;
    let ac = c - a;
    let minors = [
        ab.y * ac.z - ab.z * ac.y,
        ab.x * ac.z - ab.z * ac.x,
        ab.x * ac.y - ab.y * ac.x,
    ];
    let axis = if minors[0].abs() >= minors[1].abs() && minors[0].abs() >= minors[2].abs() {
        0
    } else if minors[1].abs() >= minors[2].abs() {
        1
    } else {
        2
    };
    let [x, y] = [[1, 2], [0, 2], [0, 1]][axis];
    let [u, v, w] = [a - point, b - point, c - point];
    let area = |u: Vec3, v: Vec3| u[x] * v[y] - v[x] * u[y];
    (minors[axis], [area(v, w), area(w, u), area(u, v)])
}

pub(super) fn triangle_affine(vertices: [Vec3; 3], point: Vec3) -> [f64; 3] {
    let (_, cofactors) = triangle_cofactors(vertices, point);
    let sum = cofactors.into_iter().sum::<f64>();
    cofactors.map(|value| value / sum)
}

pub(super) fn triangle_weights(vertices: [Vec3; 3]) -> [f64; 3] {
    let [a, b, c] = vertices;
    let mut inside = [false; 3];
    if let Some(point) = plane(a, b, c) {
        let (minor, cofactors) = triangle_cofactors(vertices, point);
        inside = cofactors.map(|value| same_sign(minor, value));
        if inside.into_iter().all(|value| value) {
            let sum = cofactors.into_iter().sum::<f64>();
            return cofactors.map(|value| value / sum);
        }
    }

    let mut best = f64::INFINITY;
    let mut result = [0.; 3];
    for (excluded, [i, j]) in [[1, 2], [0, 2], [0, 1]].into_iter().enumerate() {
        if !inside[excluded] {
            let segment = [vertices[i], vertices[j]];
            let weights = segment_weights(segment[0], segment[1]);
            let point = weighted(segment, weights);
            let distance = dot(point, point);
            if distance < best {
                best = distance;
                result = [0.; 3];
                result[i] = weights[0];
                result[j] = weights[1];
            }
        }
    }
    result
}

pub(super) fn closest_weights(points: [Vec3; 4], length: usize) -> [f64; 4] {
    match length {
        1 => [1., 0., 0., 0.],
        2 => {
            let [u, v] = gjk_segment_weights(points[0], points[1]);
            [u, v, 0., 0.]
        }
        3 => {
            let [u, v, w] = gjk_triangle_weights([points[0], points[1], points[2]]);
            [u, v, w, 0.]
        }
        4 => gjk_tetrahedron_weights(points),
        _ => unreachable!(),
    }
}

// These routines mirror engine_collision_gjk.c's projectOriginLine,
// projectOriginPlane, S1D, S2D and S3D. The existing helpers above are also
// used by EPA, whose closest-point operations have different call sites.
pub(super) fn gjk_project_line(a: Vec3, b: Vec3) -> Option<Vec3> {
    let difference = b - a;
    let squared = dot(difference, difference);
    if squared < MIN_VALUE * MIN_VALUE {
        return None;
    }
    let scale = -(dot(b, difference) / squared);
    Some(b + scale * difference)
}

pub(super) fn gjk_project_plane([a, b, c]: [Vec3; 3]) -> Option<Vec3> {
    let diff21 = b - a;
    let diff31 = c - a;
    let diff32 = c - b;

    let normal = diff32.cross(&diff21);
    let offset = dot(normal, b);
    let squared = dot(normal, normal);
    if squared == 0. {
        return None;
    }
    if offset != 0. && squared > MIN_VALUE {
        return Some(normal * (offset / squared));
    }

    let normal = diff21.cross(&diff31);
    let offset = dot(normal, a);
    let squared = dot(normal, normal);
    if squared == 0. {
        return None;
    }
    if offset != 0. && squared > MIN_VALUE {
        return Some(normal * (offset / squared));
    }

    let normal = diff31.cross(&diff32);
    let offset = dot(normal, c);
    let squared = dot(normal, normal);
    if squared == 0. {
        return None;
    }
    Some(normal * (offset / squared))
}

fn gjk_segment_weights(a: Vec3, b: Vec3) -> [f64; 2] {
    let Some(point) = gjk_project_line(a, b) else {
        return [0., 1.];
    };
    let difference = a - b;
    let mut axis = 0;
    for candidate in 1..3 {
        if difference[candidate].abs() >= difference[axis].abs() {
            axis = candidate;
        }
    }
    let left = point[axis] - b[axis];
    let right = a[axis] - point[axis];
    match (
        same_sign(difference[axis], left),
        same_sign(difference[axis], right),
    ) {
        (true, true) => [left / difference[axis], right / difference[axis]],
        (true, false) => [1., 0.],
        _ => [0., 1.],
    }
}

fn gjk_triangle_weights([a, b, c]: [Vec3; 3]) -> [f64; 3] {
    let mut inside = [false; 3];
    if let Some(point) = gjk_project_plane([a, b, c]) {
        let d21 = b - a;
        let d31 = c - a;
        let minors = [
            d21.y * d31.z - d21.z * d31.y,
            d21.x * d31.z - d21.z * d31.x,
            d21.x * d31.y - d21.y * d31.x,
        ];
        let axis = if minors[0].abs() >= minors[1].abs() && minors[0].abs() >= minors[2].abs() {
            0
        } else if minors[1].abs() >= minors[2].abs() {
            1
        } else {
            2
        };
        let [x, y] = [[1, 2], [0, 2], [0, 1]][axis];
        let [u, v, w] = [a - point, b - point, c - point];
        let area = |first: Vec3, second: Vec3| first[x] * second[y] - second[x] * first[y];
        let cofactors = [area(v, w), area(w, u), area(u, v)];
        inside = cofactors.map(|value| same_sign(minors[axis], value));
        if inside.into_iter().all(|value| value) {
            let sum = cofactors[0] + cofactors[1] + cofactors[2];
            return cofactors.map(|value| value / sum);
        }
    }

    let mut best = f64::MAX;
    let mut result = [0.; 3];
    for (excluded, [i, j]) in [[1, 2], [0, 2], [0, 1]].into_iter().enumerate() {
        if !inside[excluded] {
            let weights = gjk_segment_weights([a, b, c][i], [a, b, c][j]);
            let point = weights[0] * [a, b, c][i] + weights[1] * [a, b, c][j];
            let distance = dot(point, point);
            if distance < best {
                best = distance;
                result = [0.; 3];
                result[i] = weights[0];
                result[j] = weights[1];
            }
        }
    }
    result
}

fn gjk_tetrahedron_weights([a, b, c, d]: [Vec3; 4]) -> [f64; 4] {
    let cofactors = [
        -determinant(b, c, d),
        determinant(a, c, d),
        -determinant(a, b, d),
        determinant(a, b, c),
    ];
    let sum = cofactors[0] + cofactors[1] + cofactors[2] + cofactors[3];
    let inside = cofactors.map(|value| same_sign(sum, value));
    if inside.into_iter().all(|value| value) {
        return cofactors.map(|value| value / sum);
    }

    let mut best = f64::MAX;
    let mut result = [0.; 4];
    for (excluded, indices) in [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]
        .into_iter()
        .enumerate()
    {
        if !inside[excluded] {
            let triangle = indices.map(|i| [a, b, c, d][i]);
            let weights = gjk_triangle_weights(triangle);
            let point =
                weights[0] * triangle[0] + weights[1] * triangle[1] + weights[2] * triangle[2];
            let distance = dot(point, point);
            if distance < best {
                best = distance;
                result = [0.; 4];
                for (index, weight) in indices.into_iter().zip(weights) {
                    result[index] = weight;
                }
            }
        }
    }
    result
}
