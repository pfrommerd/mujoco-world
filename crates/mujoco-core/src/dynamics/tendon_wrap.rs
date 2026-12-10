//! Spatial tendon wrapping geometry following MuJoCo 4.0.1 engine_util_misc.c.
//! Upstream algorithms copyright 2021 DeepMind Technologies Limited, Apache-2.0.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use nalgebra::{Rotation2, Vector2};

use super::{Pose, Vec3};

type Vec2 = Vector2<f64>;
const MIN: f64 = 1e-15;

pub(super) fn wrap(
    endpoints: [Vec3; 2],
    pose: &Pose,
    radius: f64,
    sphere: bool,
    side: Option<Vec3>,
) -> Option<([Vec3; 2], f64)> {
    let local = |point: Vec3| pose.inverse_transform_point(&point.into()).coords;
    let points = endpoints.map(local);
    if points.iter().any(|p| p.norm_squared() < MIN * MIN) {
        return None;
    }
    let [x, y] = if sphere {
        let x = points[0].normalize();
        let normal = points[0]
            .cross(&points[1])
            .try_normalize(MIN)
            .unwrap_or_else(|| {
                let mut axis = Vec3::repeat(1.);
                let [a, b, c] = [x.x.abs(), x.y.abs(), x.z.abs()];
                let largest = if b > a && b > c {
                    1
                } else if c > a && c > b {
                    2
                } else {
                    0
                };
                axis[largest] = 0.;
                x.cross(&axis).normalize()
            });
        [x, normal.cross(&x).normalize()]
    } else {
        [Vec3::x(), Vec3::y()]
    };
    let project = |point: Vec3| Vec2::new(x.dot(&point), y.dot(&point));
    let ends = points.map(project);
    let side = side.map(local);
    let (tangents, mut arc) = if side.is_some_and(|p| p.norm() < radius) {
        inside(ends, radius)?
    } else {
        let guide = side.map(|point| normalize(project(point)) * radius);
        outside(ends, guide, radius)?
    };
    let mut contacts = tangents.map(|point| x * point.x + y * point.y);
    if !sphere {
        let entry = (ends[0] - tangents[0]).norm();
        let exit = (ends[1] - tangents[1]).norm();
        let total = (entry + arc + exit).max(MIN);
        let dz = points[1].z - points[0].z;
        contacts[0].z = points[0].z + dz * entry / total;
        contacts[1].z = points[0].z + dz * (entry + arc) / total;
        arc = arc.hypot(contacts[1].z - contacts[0].z);
    }
    Some((
        contacts.map(|p| pose.transform_point(&p.into()).coords),
        arc,
    ))
}

fn normalize(vector: Vec2) -> Vec2 {
    vector.try_normalize(MIN).unwrap_or_else(Vec2::x)
}

fn angle(first: Vec2, last: Vec2) -> f64 {
    first.perp(&last).atan2(first.dot(&last))
}

fn intersects([start, end]: [Vec2; 2], [a, b]: [Vec2; 2]) -> bool {
    let (u, v) = (a - start, b - end);
    let determinant = u.perp(&v);
    if determinant.abs() < MIN {
        return false;
    }
    let (w, d) = (start - end, a - b);
    let sign = determinant.signum();
    v.perp(&w) * sign >= 0.
        && v.perp(&d) * sign < 0.
        && u.perp(&w) * sign >= 0.
        && u.perp(&d) * sign < 0.
}

fn outside(ends: [Vec2; 2], side: Option<Vec2>, radius: f64) -> Option<([Vec2; 2], f64)> {
    let [a, b] = ends;
    let squared = ends.map(|p| p.norm_squared());
    let r2 = radius * radius;
    let span = b - a;
    if radius < MIN || squared.iter().any(|value| *value < r2) || span.norm_squared() < MIN {
        return None;
    }
    let fraction = (-a.dot(&span) / span.norm_squared()).clamp(0., 1.);
    let clear = (a + span * fraction).norm_squared() > r2;
    let winding = side.map(|guide| angle(a, guide) + angle(guide, b));
    if clear && winding.is_none_or(|sweep| (sweep - angle(a, b)).abs() < PI) {
        return None;
    }
    let tangent = |point: Vec2, squared: f64, sign: f64| {
        let perpendicular = Vec2::new(-point.y, point.x);
        (point * r2 + perpendicular * (sign * radius * (squared - r2).sqrt())) / squared
    };
    let candidates =
        [-1., 1.].map(|sign| [tangent(a, squared[0], sign), tangent(b, squared[1], -sign)]);
    let score = |points: [Vec2; 2]| {
        if intersects(ends, points) {
            -10000.
        } else {
            -(points[1] - points[0]).norm_squared()
        }
    };
    let ccw = winding.map_or_else(
        || score(candidates[0]) <= score(candidates[1]),
        |sweep| sweep > 0.,
    );
    let points = candidates[usize::from(ccw)];
    if intersects(ends, points) {
        return None;
    }
    let arc = if let Some(sweep) = winding {
        (sweep - angle(a, points[0]) - angle(points[1], b)).abs()
    } else {
        let sweep = angle(points[0], points[1]);
        let magnitude = sweep.abs();
        if magnitude > 1e-6 && (sweep > 0.) != ccw {
            TAU - magnitude
        } else {
            magnitude
        }
    };
    Some((points, radius * arc))
}

fn inside([a, b]: [Vec2; 2], radius: f64) -> Option<([Vec2; 2], f64)> {
    let (len_a, len_b) = (a.norm(), b.norm());
    if len_a <= radius || len_b <= radius || radius < MIN {
        return None;
    }
    let span = b - a;
    let squared = span.norm_squared();
    if squared > MIN {
        let fraction = -a.dot(&span) / squared;
        if fraction > 0. && fraction < 1. && (a + span * fraction).norm() <= radius {
            return None;
        }
    }
    let fallback = || ([normalize((a + b) * 0.5) * radius; 2], 0.);
    let cosine = (len_a * len_a + len_b * len_b - squared) / (2. * len_a * len_b);
    if cosine < -1. + MIN {
        return None;
    }
    if cosine > 1. - MIN {
        return Some(fallback());
    }
    let gamma = cosine.acos();
    let (ratio_a, ratio_b) = (radius / len_a, radius / len_b);
    let residual = |phi: f64| {
        let z = phi.sin();
        (ratio_a * z).asin() + (ratio_b * z).asin() - 2. * phi + gamma
    };
    let mut phi = FRAC_PI_2;
    if residual(phi) > 0. {
        return Some(fallback());
    }
    for _ in 0..20 {
        let error = residual(phi);
        let z = phi.sin();
        if error.abs() <= 1e-6 {
            let (axis, ratio) = if a.perp(&b) > 0. {
                (a, ratio_a)
            } else {
                (b, ratio_b)
            };
            let point = radius * (Rotation2::new(phi - (ratio * z).asin()) * normalize(axis));
            return Some(([point; 2], 0.));
        }
        let derivative = phi.cos()
            * (ratio_a / (1. - (z * ratio_a).powi(2)).sqrt().max(MIN)
                + ratio_b / (1. - (z * ratio_b).powi(2)).sqrt().max(MIN))
            - 2.;
        let next = phi - error / derivative;
        if derivative > -MIN || next > phi || residual(next) > 1e-6 {
            break;
        }
        phi = next;
    }
    Some(fallback())
}
