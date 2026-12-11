//! Minkowski Portal Refinement, following Daniel Fiser's libccd (see NOTICE).

use super::{Contact, Vec3};

pub(super) fn penetration(
    centers: [Vec3; 2],
    support: impl FnMut(Vec3) -> [Vec3; 2],
    margin: f64,
    tolerance: f64,
    iterations: u32,
) -> Option<Contact> {
    penetration_libccd(centers, support, margin, tolerance, iterations)
}

#[derive(Clone, Copy, Default)]
struct PortalVertex {
    delta: Vec3,
    points: [Vec3; 2],
}

impl PortalVertex {
    fn new(points: [Vec3; 2]) -> Self {
        Self {
            delta: points[0] - points[1],
            points,
        }
    }
}

fn penetration_libccd(
    centers: [Vec3; 2],
    mut support_fn: impl FnMut(Vec3) -> [Vec3; 2],
    margin: f64,
    tolerance: f64,
    iterations: u32,
) -> Option<Contact> {
    let mut portal = [PortalVertex::default(); 4];
    portal[0] = PortalVertex::new(centers);
    if vec_eq(portal[0].delta, Vec3::zeros()) {
        portal[0].delta.x += 10. * f64::EPSILON;
    }
    let mut get = |direction| PortalVertex::new(support_fn(direction));

    let mut direction = vec_normalize(-portal[0].delta);
    portal[1] = get(direction);
    let dot = vec_dot(portal[1].delta, direction);
    if near_zero(dot) || dot < 0. {
        return None;
    }

    direction = portal[0].delta.cross(&portal[1].delta);
    if near_zero(vec_dot(direction, direction)) {
        if vec_eq(portal[1].delta, Vec3::zeros()) {
            return Some(Contact {
                point: (portal[1].points[0] + portal[1].points[1]) * 0.5,
                normal: Vec3::zeros(),
                distance: margin,
            });
        }
        let depth = vec_norm(portal[1].delta);
        return Some(Contact {
            point: (portal[1].points[0] + portal[1].points[1]) * 0.5,
            normal: portal[1].delta / depth,
            distance: margin - depth,
        });
    }
    direction = vec_normalize(direction);
    portal[2] = get(direction);
    let dot = vec_dot(portal[2].delta, direction);
    if near_zero(dot) || dot < 0. {
        return None;
    }
    let mut len = 3;

    let mut va = portal[1].delta - portal[0].delta;
    let mut vb = portal[2].delta - portal[0].delta;
    direction = va.cross(&vb);
    direction = vec_normalize(direction);
    let dot = vec_dot(direction, portal[0].delta);
    if dot > 0. {
        portal.swap(1, 2);
        direction = -direction;
    }

    while len < 4 {
        portal[3] = get(direction);
        let dot = vec_dot(portal[3].delta, direction);
        if near_zero(dot) || dot < 0. {
            return None;
        }
        let mut cont = false;
        va = portal[1].delta.cross(&portal[3].delta);
        let dot = vec_dot(va, portal[0].delta);
        if dot < 0. && !near_zero(dot) {
            portal[2] = portal[3];
            cont = true;
        }
        if !cont {
            va = portal[3].delta.cross(&portal[2].delta);
            let dot = vec_dot(va, portal[0].delta);
            if dot < 0. && !near_zero(dot) {
                portal[1] = portal[3];
                cont = true;
            }
        }
        if cont {
            va = portal[1].delta - portal[0].delta;
            vb = portal[2].delta - portal[0].delta;
            direction = vec_normalize(va.cross(&vb));
        } else {
            len = 4;
        }
    }

    // libccd separates portal refinement (intersection classification) from
    // penetration extraction. In particular, a support point that cannot
    // keep the origin inside the portal proves the shapes are disjoint; do
    // not turn a small portal advance into a contact in that case.
    loop {
        direction = portal_direction(&portal);
        if portal_encapsulates_origin(&portal, direction) {
            break;
        }
        let next = get(direction);
        if !portal_can_encapsulate_origin(next.delta, direction)
            || portal_reached_tolerance(&portal, next.delta, direction, tolerance)
        {
            return None;
        }
        expand_portal(&mut portal, next);
    }

    let mut refinement_iterations = 0_u32;
    loop {
        direction = portal_direction(&portal);
        let next = get(direction);
        if portal_reached_tolerance(&portal, next.delta, direction, tolerance)
            || refinement_iterations > iterations
        {
            let mut witness = Vec3::zeros();
            let depth2 = point_triangle_distance_squared(
                Vec3::zeros(),
                portal[1].delta,
                portal[2].delta,
                portal[3].delta,
                Some(&mut witness),
            );
            let depth = depth2.sqrt();
            if near_zero(depth) {
                return None;
            }
            let point = portal_position(&portal, direction)?;
            return Some(Contact {
                point,
                normal: vec_normalize(witness),
                distance: margin - depth,
            });
        }
        expand_portal(&mut portal, next);
        refinement_iterations += 1;
    }
}

fn vec_dot(a: Vec3, b: Vec3) -> f64 {
    let mut dot = a.x * b.x;
    dot += a.y * b.y;
    dot += a.z * b.z;
    dot
}

fn vec_norm(v: Vec3) -> f64 {
    vec_dot(v, v).sqrt()
}

fn vec_normalize(mut v: Vec3) -> Vec3 {
    let scale = 1. / vec_norm(v);
    v *= scale;
    v
}

fn near_zero(value: f64) -> bool {
    value.abs() < f64::EPSILON
}

fn ccd_eq(a: f64, b: f64) -> bool {
    let diff = (a - b).abs();
    if diff < f64::EPSILON {
        true
    } else if b.abs() > a.abs() {
        diff < f64::EPSILON * b.abs()
    } else {
        diff < f64::EPSILON * a.abs()
    }
}

fn vec_eq(a: Vec3, b: Vec3) -> bool {
    ccd_eq(a.x, b.x) && ccd_eq(a.y, b.y) && ccd_eq(a.z, b.z)
}

fn portal_direction(portal: &[PortalVertex; 4]) -> Vec3 {
    let v2v1 = portal[2].delta - portal[1].delta;
    let v3v1 = portal[3].delta - portal[1].delta;
    vec_normalize(v2v1.cross(&v3v1))
}

fn portal_encapsulates_origin(portal: &[PortalVertex; 4], direction: Vec3) -> bool {
    let dot = vec_dot(direction, portal[1].delta);
    near_zero(dot) || dot > 0.
}

fn portal_can_encapsulate_origin(next: Vec3, direction: Vec3) -> bool {
    let dot = vec_dot(next, direction);
    near_zero(dot) || dot > 0.
}

fn portal_reached_tolerance(
    portal: &[PortalVertex; 4],
    next: Vec3,
    direction: Vec3,
    tolerance: f64,
) -> bool {
    let mut min = vec_dot(next, direction) - vec_dot(portal[1].delta, direction);
    let value = vec_dot(next, direction) - vec_dot(portal[2].delta, direction);
    min = min.min(value);
    let value = vec_dot(next, direction) - vec_dot(portal[3].delta, direction);
    min = min.min(value);
    ccd_eq(min, tolerance) || min < tolerance
}

fn expand_portal(portal: &mut [PortalVertex; 4], next: PortalVertex) {
    let v4v0 = next.delta.cross(&portal[0].delta);
    let mut dot = vec_dot(portal[1].delta, v4v0);
    if dot > 0. {
        dot = vec_dot(portal[2].delta, v4v0);
        if dot > 0. {
            portal[1] = next;
        } else {
            portal[3] = next;
        }
    } else {
        dot = vec_dot(portal[3].delta, v4v0);
        if dot > 0. {
            portal[2] = next;
        } else {
            portal[1] = next;
        }
    }
}

fn portal_position(portal: &[PortalVertex; 4], direction: Vec3) -> Option<Vec3> {
    let [v0, v1, v2, v3] = portal.map(|v| v.delta);
    let mut cross = v1.cross(&v2);
    let mut weights = [
        vec_dot(cross, v3),
        vec_dot(v3.cross(&v2), v0),
        vec_dot(v0.cross(&v1), v3),
        vec_dot(v2.cross(&v1), v0),
    ];
    let mut total = weights[0] + weights[1];
    total += weights[2];
    total += weights[3];
    if near_zero(total) || total < 0. {
        cross = v2.cross(&v3);
        weights = [
            0.,
            vec_dot(cross, direction),
            vec_dot(v3.cross(&v1), direction),
            vec_dot(v1.cross(&v2), direction),
        ];
        total = weights[1] + weights[2];
        total += weights[3];
    }
    if total.abs() < f64::MIN_POSITIVE {
        return None;
    }
    let inverse = 1. / total;
    let mut points = [Vec3::zeros(); 2];
    for (vertex, weight) in portal.iter().zip(weights) {
        points[0] += vertex.points[0] * weight;
        points[1] += vertex.points[1] * weight;
    }
    points[0] *= inverse;
    points[1] *= inverse;
    Some((points[0] + points[1]) * 0.5)
}

fn point_segment_distance_squared(point: Vec3, start: Vec3, end: Vec3) -> (f64, Vec3) {
    let direction = end - start;
    let from_point = start - point;
    let mut t = -vec_dot(from_point, direction);
    t /= vec_dot(direction, direction);
    if t < 0. || near_zero(t) {
        (vec_dot(start - point, start - point), start)
    } else if t > 1. || ccd_eq(t, 1.) {
        (vec_dot(end - point, end - point), end)
    } else {
        let witness = start + direction * t;
        (vec_dot(witness - point, witness - point), witness)
    }
}

fn point_triangle_distance_squared(
    point: Vec3,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    mut witness: Option<&mut Vec3>,
) -> f64 {
    let d1 = b - a;
    let d2 = c - a;
    let from_point = a - point;
    let u = vec_dot(from_point, from_point);
    let v = vec_dot(d1, d1);
    let w = vec_dot(d2, d2);
    let p = vec_dot(from_point, d1);
    let q = vec_dot(from_point, d2);
    let r = vec_dot(d1, d2);
    let determinant = w * v - r * r;
    let (s, t) = if near_zero(determinant) {
        (-1., -1.)
    } else {
        let s = (q * r - w * p) / determinant;
        (s, (-s * r - q) / w)
    };
    if (near_zero(s) || s > 0.)
        && (ccd_eq(s, 1.) || s < 1.)
        && (near_zero(t) || t > 0.)
        && (ccd_eq(t, 1.) || t < 1.)
        && (ccd_eq(t + s, 1.) || t + s < 1.)
    {
        if let Some(witness) = witness.as_deref_mut() {
            *witness = a + d1 * s + d2 * t;
            let delta = *witness - point;
            vec_dot(delta, delta)
        } else {
            let mut dist = s * s * v;
            dist += t * t * w;
            dist += 2. * s * t * r;
            dist += 2. * s * p;
            dist += 2. * t * q;
            dist += u;
            dist
        }
    } else {
        let (mut dist, mut nearest) = point_segment_distance_squared(point, a, b);
        let (next, next_nearest) = point_segment_distance_squared(point, a, c);
        if next < dist {
            dist = next;
            nearest = next_nearest;
        }
        let (next, next_nearest) = point_segment_distance_squared(point, b, c);
        if next < dist {
            dist = next;
            nearest = next_nearest;
        }
        if let Some(witness) = witness {
            *witness = nearest;
        }
        dist
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sphere_support(centers: [Vec3; 2], radii: [f64; 2], direction: Vec3) -> [Vec3; 2] {
        [
            centers[0] + radii[0] * direction,
            centers[1] - radii[1] * direction,
        ]
    }

    #[test]
    fn separated_shapes_are_rejected_during_portal_refinement() {
        let centers = [Vec3::zeros(), Vec3::new(2.1, 0., 0.)];
        assert!(
            penetration(
                centers,
                |direction| sphere_support(centers, [1., 1.], direction),
                0.,
                1e-10,
                35,
            )
            .is_none()
        );
    }

    #[test]
    fn overlapping_shapes_produce_penetration() {
        let centers = [Vec3::zeros(), Vec3::new(1.9, 0., 0.)];
        let contact = penetration(
            centers,
            |direction| sphere_support(centers, [1., 1.], direction),
            0.,
            1e-10,
            35,
        );
        assert!(contact.is_some());
    }
}
