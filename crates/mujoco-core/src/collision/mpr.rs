//! Minkowski Portal Refinement, following Daniel Fiser's libccd (see NOTICE).

use super::{Contact, Vec3};

#[derive(Clone, Copy)]
struct Vertex {
    delta: Vec3,
    points: [Vec3; 2],
}

impl Vertex {
    fn new(points: [Vec3; 2]) -> Self {
        Self {
            delta: points[0] - points[1],
            points,
        }
    }
}

pub(super) fn penetration(
    centers: [Vec3; 2],
    mut support: impl FnMut(Vec3) -> [Vec3; 2],
    margin: f64,
    tolerance: f64,
    iterations: u32,
) -> Option<Contact> {
    let mut center = Vertex::new(centers);
    if center.delta.abs().max() < f64::EPSILON {
        center.delta.x += 10. * f64::EPSILON;
    }
    let mut vertex = |direction| Vertex::new(support(direction));
    let direction = unit(-center.delta)?;
    let first = vertex(direction);
    if first.delta.dot(&direction) < f64::EPSILON {
        return None;
    }
    let cross = center.delta.cross(&first.delta);
    if cross.norm_squared() < f64::EPSILON {
        let depth = first.delta.norm();
        return Some(Contact {
            point: (first.points[0] + first.points[1]) * 0.5,
            normal: first.delta / depth,
            distance: margin - depth,
        });
    }
    let direction = unit(cross)?;
    let second = vertex(direction);
    if second.delta.dot(&direction) < f64::EPSILON {
        return None;
    }
    let mut face = [first, second, second];
    let initial_normal = |face: &[Vertex; 3]| {
        unit((face[0].delta - center.delta).cross(&(face[1].delta - center.delta)))
    };
    if initial_normal(&face)?.dot(&center.delta) > 0. {
        face.swap(0, 1);
    }

    // Find a portal crossed by the ray from the difference's interior to the origin.
    let mut found = false;
    for _ in 0..1024 {
        let direction = initial_normal(&face)?;
        let next = vertex(direction);
        if next.delta.dot(&direction) < f64::EPSILON {
            return None;
        }
        if face[0].delta.cross(&next.delta).dot(&center.delta) <= -f64::EPSILON {
            face[1] = next;
        } else if next.delta.cross(&face[1].delta).dot(&center.delta) <= -f64::EPSILON {
            face[0] = next;
        } else {
            face[2] = next;
            found = true;
            break;
        }
    }
    if !found {
        return None;
    }
    let mut refinement = 0;
    let mut encloses = false;
    let mut discovery = 0;
    loop {
        let [a, b, c] = face.map(|v| v.delta);
        let direction = unit((b - a).cross(&(c - a)))?;
        encloses |= direction.dot(&a) > -f64::EPSILON;
        let next = vertex(direction);
        let extent = next.delta.dot(&direction);
        let improvement = face
            .iter()
            .map(|v| extent - v.delta.dot(&direction))
            .fold(f64::INFINITY, f64::min);
        let converged = improvement <= tolerance + f64::EPSILON;
        if encloses {
            if converged || refinement > iterations {
                let nearest = closest_on_face(a, b, c);
                let depth = nearest.norm();
                if depth < f64::EPSILON {
                    return None;
                }
                return Some(Contact {
                    point: position(center, face, direction)?,
                    normal: nearest / depth,
                    distance: margin - depth,
                });
            }
            refinement += 1;
        } else {
            if extent < -f64::EPSILON || converged || discovery == 1024 {
                return None;
            }
            discovery += 1;
        }
        let interior_ray = next.delta.cross(&center.delta);
        let replace = match (
            a.dot(&interior_ray) > 0.,
            b.dot(&interior_ray) > 0.,
            c.dot(&interior_ray) > 0.,
        ) {
            (true, true, _) => 0,
            (true, false, _) => 2,
            (false, _, true) => 1,
            _ => 0,
        };
        if face[replace].delta == next.delta && !encloses {
            return None;
        }
        face[replace] = next;
    }
}

fn unit(vector: Vec3) -> Option<Vec3> {
    vector.try_normalize(0.)
}

fn closest_on_face(a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let (u, v, w) = (ab.norm_squared(), ac.norm_squared(), ab.dot(&ac));
    let (p, q) = (a.dot(&ab), a.dot(&ac));
    let determinant = u * v - w * w;
    if determinant.abs() >= f64::EPSILON {
        let s = (q * w - v * p) / determinant;
        let t = (-s * w - q) / v;
        if s >= -f64::EPSILON && t >= -f64::EPSILON && s + t <= 1. + f64::EPSILON {
            return a + s * ab + t * ac;
        }
    }
    [(a, b), (a, c), (b, c)]
        .into_iter()
        .map(|(a, b)| {
            let edge = b - a;
            let t = -a.dot(&edge) / edge.norm_squared();
            if t < f64::EPSILON || !t.is_finite() {
                a
            } else if t >= 1. - f64::EPSILON {
                b
            } else {
                a + t * edge
            }
        })
        .reduce(|a, b| {
            if b.norm_squared() < a.norm_squared() {
                b
            } else {
                a
            }
        })
        .unwrap()
}

fn position(center: Vertex, face: [Vertex; 3], direction: Vec3) -> Option<Vec3> {
    let o = center.delta;
    let [a, b, c] = face.map(|v| v.delta);
    let mut weights = [
        a.cross(&b).dot(&c),
        c.cross(&b).dot(&o),
        o.cross(&a).dot(&c),
        b.cross(&a).dot(&o),
    ];
    let mut total: f64 = weights.iter().sum();
    if total < f64::EPSILON {
        weights = [
            0.,
            b.cross(&c).dot(&direction),
            c.cross(&a).dot(&direction),
            a.cross(&b).dot(&direction),
        ];
        total = weights.iter().sum();
    }
    if total.abs() < f64::MIN_POSITIVE {
        return None;
    }
    let [first, second] = [0, 1].map(|i| {
        [center, face[0], face[1], face[2]]
            .iter()
            .zip(weights)
            .map(|(vertex, weight)| vertex.points[i] * weight)
            .sum::<Vec3>()
            / total
    });
    Some((first + second) * 0.5)
}
