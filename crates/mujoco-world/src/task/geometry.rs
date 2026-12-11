//! Geometry used by task expressions: quaternions, planar coverage, and sampled surfaces.
use mujoco_core::view::{Frame, GeomType, ModelView};

use super::spec::Triangle;

pub(crate) type Vec3 = [f64; 3];

pub(crate) fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(s: f64, a: Vec3) -> Vec3 {
    a.map(|x| s * x)
}

/// Hamilton product of WXYZ quaternions.
pub(crate) fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let (av, bv) = ([a[1], a[2], a[3]], [b[1], b[2], b[3]]);
    let dot = av[0] * bv[0] + av[1] * bv[1] + av[2] * bv[2];
    let v = add(add(scale(a[0], bv), scale(b[0], av)), cross(av, bv));
    [a[0] * b[0] - dot, v[0], v[1], v[2]]
}

/// Rotate a vector by a unit WXYZ quaternion.
pub(crate) fn rotate(q: [f64; 4], v: Vec3) -> Vec3 {
    let axis = [q[1], q[2], q[3]];
    add(
        v,
        scale(2., cross(axis, add(cross(axis, v), scale(q[0], v)))),
    )
}

/// `mju_mat2Quat` for a row-major rotation matrix.
pub(crate) fn mat_to_quat(mat: &[f64; 9]) -> [f64; 4] {
    let mut q = [0.; 4];
    if mat[0] + mat[4] + mat[8] > 0. {
        q[0] = 0.5 * (1. + mat[0] + mat[4] + mat[8]).sqrt();
        q[1] = 0.25 * (mat[7] - mat[5]) / q[0];
        q[2] = 0.25 * (mat[2] - mat[6]) / q[0];
        q[3] = 0.25 * (mat[3] - mat[1]) / q[0];
    } else if mat[0] > mat[4] && mat[0] > mat[8] {
        q[1] = 0.5 * (1. + mat[0] - mat[4] - mat[8]).sqrt();
        q[0] = 0.25 * (mat[7] - mat[5]) / q[1];
        q[2] = 0.25 * (mat[1] + mat[3]) / q[1];
        q[3] = 0.25 * (mat[2] + mat[6]) / q[1];
    } else if mat[4] > mat[8] {
        q[2] = 0.5 * (1. - mat[0] + mat[4] - mat[8]).sqrt();
        q[0] = 0.25 * (mat[2] - mat[6]) / q[2];
        q[1] = 0.25 * (mat[1] + mat[3]) / q[2];
        q[3] = 0.25 * (mat[5] + mat[7]) / q[2];
    } else {
        q[3] = 0.5 * (1. - mat[0] - mat[4] + mat[8]).sqrt();
        q[0] = 0.25 * (mat[3] - mat[1]) / q[3];
        q[1] = 0.25 * (mat[2] + mat[6]) / q[3];
        q[2] = 0.25 * (mat[5] + mat[7]) / q[3];
    }
    // mju_normalize4
    let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm < 1e-15 {
        [1., 0., 0., 0.]
    } else if (norm - 1.).abs() > 1e-15 {
        q.map(|x| x / norm)
    } else {
        q
    }
}

/// `R p + t` for a frame.
fn to_world(frame: &Frame, p: Vec3) -> Vec3 {
    let m = &frame.mat;
    [
        m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + frame.pos[0],
        m[3] * p[0] + m[4] * p[1] + m[5] * p[2] + frame.pos[1],
        m[6] * p[0] + m[7] * p[1] + m[8] * p[2] + frame.pos[2],
    ]
}

/// `R^T (p - t)` for a frame.
fn to_local(frame: &Frame, p: Vec3) -> Vec3 {
    let m = &frame.mat;
    let d = [
        p[0] - frame.pos[0],
        p[1] - frame.pos[1],
        p[2] - frame.pos[2],
    ];
    [
        m[0] * d[0] + m[3] * d[1] + m[6] * d[2],
        m[1] * d[0] + m[4] * d[1] + m[7] * d[2],
        m[2] * d[0] + m[5] * d[1] + m[8] * d[2],
    ]
}

type Point = [f64; 2];

fn cross2(a: Point, b: Point) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn sub2(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}

fn area(polygon: &[Point]) -> f64 {
    polygon
        .iter()
        .zip(polygon.iter().cycle().skip(1))
        .map(|(&a, &b)| cross2(a, b))
        .sum::<f64>()
        .abs()
        * 0.5
}

/// Sutherland–Hodgman clipping of a polygon by a triangle.
fn clip(subject: &[Point], triangle: &[Point; 3]) -> Vec<Point> {
    let direction = cross2(
        sub2(triangle[1], triangle[0]),
        sub2(triangle[2], triangle[0]),
    )
    .signum();
    let mut polygon = subject.to_vec();
    for (&start, &end) in triangle.iter().zip(triangle.iter().cycle().skip(1)) {
        let Some(&last) = polygon.last() else {
            break;
        };
        let edge = sub2(end, start);
        let mut next = Vec::with_capacity(polygon.len() + 1);
        let mut previous = last;
        let mut before = direction * cross2(edge, sub2(last, start));
        for &point in &polygon {
            let after = direction * cross2(edge, sub2(point, start));
            if (before < 0.) != (after < 0.) {
                let t = before / (before - after);
                next.push([
                    previous[0] + (point[0] - previous[0]) * t,
                    previous[1] + (point[1] - previous[1]) * t,
                ]);
            }
            if after >= 0. {
                next.push(point);
            }
            previous = point;
            before = after;
        }
        polygon = next;
    }
    polygon
}

/// Fraction of the target triangles placed at `goal` covered by the block at `pose`.
pub(crate) fn coverage(goal: [f64; 3], pose: [f64; 3], a: &[Triangle], b: &[Triangle]) -> f64 {
    let place = |[x, y, angle]: [f64; 3], triangles: &[Triangle]| -> Vec<[Point; 3]> {
        let (s, c) = angle.sin_cos();
        triangles
            .iter()
            .map(|triangle| triangle.map(|[px, py]| [px * c - py * s + x, px * s + py * c + y]))
            .collect()
    };
    let target = place(goal, a);
    let block = place(pose, b);
    let overlap: f64 = target
        .iter()
        .flat_map(|a| block.iter().map(move |b| area(&clip(a, b))))
        .sum();
    let total: f64 = target.iter().map(|t| area(t)).sum();
    nan_clamp(overlap / total, 0., 1.)
}

/// `np.clip`, which propagates NaN.
pub(crate) fn nan_clamp(x: f64, lo: f64, hi: f64) -> f64 {
    nan_min(nan_max(x, lo), hi)
}

pub(crate) fn nan_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.min(b)
    }
}

pub(crate) fn nan_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// `np.linspace`.
fn linspace(start: f64, stop: f64, count: usize, endpoint: bool) -> Vec<f64> {
    let divisions = if endpoint {
        count.saturating_sub(1)
    } else {
        count
    };
    let step = (stop - start) / divisions as f64;
    let mut values: Vec<f64> = (0..count).map(|i| i as f64 * step + start).collect();
    if endpoint && count > 1 {
        values[count - 1] = stop;
    }
    values
}

/// Points on a geom's surface in its own frame.
pub(crate) fn surface(model: &impl ModelView, geom: usize) -> Result<Vec<Vec3>, String> {
    let size = model.geom_size(geom);
    let kind = model.geom_type(geom);
    let mut points = Vec::new();
    match kind {
        GeomType::Mesh | GeomType::Sdf => return Ok(model.geom_mesh_vertices(geom)),
        GeomType::Box => {
            for axis in 0..3 {
                let others: Vec<usize> = (0..3).filter(|&i| i != axis).collect();
                let count = 2.max((size[axis] / 0.001).ceil() as usize + 1);
                let line = linspace(-size[axis], size[axis], count, true);
                for y in [-1., 1.] {
                    for z in [-1., 1.] {
                        for &t in &line {
                            let mut point = [0.; 3];
                            point[axis] = t;
                            point[others[0]] = size[others[0]] * y;
                            point[others[1]] = size[others[1]] * z;
                            points.push(point);
                        }
                    }
                }
            }
        }
        GeomType::Cylinder | GeomType::Capsule | GeomType::Sphere | GeomType::Ellipsoid => {
            let (radius, half) = (size[0], size[1]);
            let largest = size.into_iter().fold(f64::NEG_INFINITY, f64::max);
            let count = 32.max((2. * std::f64::consts::PI * largest / 0.002).ceil() as usize);
            let angles = linspace(0., 2. * std::f64::consts::PI, count, false);
            let mut rings = Vec::new();
            match kind {
                GeomType::Cylinder => rings.extend([-half, half].map(|z| (radius, radius, z))),
                GeomType::Capsule => {
                    let count = 2.max((half / 0.001).ceil() as usize + 1);
                    rings.extend(
                        linspace(-half, half, count, true)
                            .into_iter()
                            .map(|z| (radius, radius, z)),
                    );
                    for sign in [-1., 1.] {
                        for a in linspace(0., std::f64::consts::FRAC_PI_2, 9, true)
                            .into_iter()
                            .skip(1)
                        {
                            rings.push((
                                radius * a.cos(),
                                radius * a.cos(),
                                sign * (half + radius * a.sin()),
                            ));
                        }
                    }
                }
                _ => {
                    let [rx, ry, rz] = if kind == GeomType::Sphere {
                        [radius; 3]
                    } else {
                        size
                    };
                    let count = 17.max((std::f64::consts::PI * rz / 0.002).ceil() as usize + 1);
                    let half_pi = std::f64::consts::FRAC_PI_2;
                    rings.extend(
                        linspace(-half_pi, half_pi, count, true)
                            .into_iter()
                            .map(|a| (rx * a.cos(), ry * a.cos(), rz * a.sin())),
                    );
                }
            }
            for (rx, ry, z) in rings {
                points.extend(angles.iter().map(|a| [a.cos() * rx, a.sin() * ry, z]));
            }
        }
        _ => return Err(format!("Unsupported task surface geometry type {kind:?}")),
    }
    Ok(points)
}

/// Whether sampled points of one geom come within `tolerance` of a box geom.
pub(crate) fn near_box(
    points: &[Vec3],
    source: &Frame,
    target: &Frame,
    half: [f64; 3],
    tolerance: f64,
) -> bool {
    points.iter().any(|&p| {
        let local = to_local(target, to_world(source, p));
        let q: [f64; 3] = std::array::from_fn(|i| local[i].abs() - half[i]);
        let outside = q.map(|x| x.max(0.));
        let distance = (outside.iter().map(|x| x * x).sum::<f64>()).sqrt()
            + q.into_iter().fold(f64::NEG_INFINITY, f64::max).min(0.);
        distance < tolerance
    })
}

/// Lowest point of a body's collision geometry below its frame after rotating it by `quat`.
pub(crate) fn bottom<M: ModelView>(
    model: &M,
    data: &M::Data,
    body: usize,
    quat: [f64; 4],
) -> Result<f64, String> {
    use mujoco_core::view::DataView;
    let frame = data.body_frame(body);
    let mut lowest = f64::INFINITY;
    for geom in 0..model.ngeom() {
        if !model.geom_collides(geom) {
            continue;
        }
        let mut owner = model.geom_body(geom);
        while owner != 0 && owner != body {
            owner = model.body_parent(owner);
        }
        if owner != body {
            continue;
        }
        let geom_frame = data.geom_frame(geom);
        for point in surface(model, geom)? {
            let local = to_local(&frame, to_world(&geom_frame, point));
            lowest = lowest.min(rotate(quat, local)[2]);
        }
    }
    if !lowest.is_finite() {
        return Err("Task bottom query requires collision geometry".into());
    }
    Ok(-lowest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quaternion_helpers_match_mujoco() {
        let q = [0.5_f64.sqrt(), 0., 0., 0.5_f64.sqrt()];
        let v = rotate(q, [1., 0., 0.]);
        assert!((v[0]).abs() < 1e-15 && (v[1] - 1.).abs() < 1e-15);
        let mat = mujoco_core::view::quat_to_mat(q);
        let back = mat_to_quat(&mat);
        assert!(back.iter().zip(q).all(|(a, b)| (a - b).abs() < 1e-15));
        assert_eq!(qmul([1., 0., 0., 0.], q), q);
    }

    #[test]
    fn coverage_of_identical_squares_is_complete() {
        let square = [
            [[0., 0.], [1., 0.], [1., 1.]],
            [[0., 0.], [1., 1.], [0., 1.]],
        ];
        assert!((coverage([0.; 3], [0.; 3], &square, &square) - 1.).abs() < 1e-12);
        assert_eq!(coverage([0.; 3], [5., 5., 0.], &square, &square), 0.);
        assert!(coverage([0.; 3], [0.; 3], &[[[0.; 2]; 3]], &square).is_nan());
    }

    #[test]
    fn linspace_matches_numpy() {
        assert_eq!(linspace(0., 1., 5, true), [0., 0.25, 0.5, 0.75, 1.]);
        assert_eq!(linspace(0., 1., 4, false), [0., 0.25, 0.5, 0.75]);
    }
}
