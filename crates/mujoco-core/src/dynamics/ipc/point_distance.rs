use super::Vec3;
use crate::dynamics::flex::contact::project_triangle;

/// GJK distance and outward normal from a convex shape to a point.
pub(super) fn outside(
    point: Vec3,
    center: Vec3,
    support: impl Fn(Vec3) -> Vec3,
    tolerance: f64,
    iterations: u32,
) -> Option<(f64, Vec3)> {
    let mut witness = point - center;
    let mut nearest = witness;
    if nearest.norm() < 1e-15 {
        nearest = Vec3::x();
    }
    let mut simplex = [Vec3::zeros(); 4];
    let mut count = 0;
    let epsilon = 0.5 * tolerance * tolerance;
    for iteration in 0..iterations {
        let distance = nearest.norm();
        let next = point - support(nearest / distance);
        // The duality gap bounds the remaining distance-minimization error.
        if iteration != 0 && nearest.dot(&(nearest - next)) < epsilon {
            break;
        }
        simplex[count] = next;
        let weights = simplex_weights(&simplex[..=count])?;
        count = 0;
        witness.fill(0.);
        for (i, weight) in weights.into_iter().enumerate() {
            if weight != 0. {
                witness += weight * simplex[i];
                simplex[count] = simplex[i];
                count += 1;
            }
        }

        let projection = match simplex[..count] {
            [a, b] => {
                let line = b - a;
                a - line * (a.dot(&line) / line.norm_squared())
            }
            [a, b, c] => {
                let normal = (b - a).cross(&(c - a));
                normal * (normal.dot(&a) / normal.norm_squared())
            }
            _ => witness,
        };
        nearest = if projection.iter().all(|component| component.is_finite()) {
            projection
        } else {
            witness
        };
        let new_distance = nearest.norm();
        if new_distance < 1e-15 {
            return None;
        }
        if iteration != 0 && (new_distance - distance).abs() < 1e-15 {
            break;
        }
    }
    let distance = nearest.norm();
    witness
        .try_normalize(1e-15)
        .map(|normal| (distance, normal))
}

fn simplex_weights(points: &[Vec3]) -> Option<[f64; 4]> {
    Some(match *points {
        [_] => [1., 0., 0., 0.],
        [a, b] => {
            let line = b - a;
            let t = if line.norm_squared() == 0. {
                0.
            } else {
                (-a.dot(&line) / line.norm_squared()).clamp(0., 1.)
            };
            [1. - t, t, 0., 0.]
        }
        [a, b, c] => {
            let (_, [a, b, c]) = project_triangle(Vec3::zeros(), [a, b, c]);
            [a, b, c, 0.]
        }
        [a, b, c, d] => {
            let (u, v, w) = (b - a, c - a, d - a);
            let determinant = u.dot(&v.cross(&w));
            let (x, y, z) = (
                -a.dot(&v.cross(&w)) / determinant,
                -a.dot(&w.cross(&u)) / determinant,
                -a.dot(&u.cross(&v)) / determinant,
            );
            if determinant != 0. && [1. - x - y - z, x, y, z].into_iter().all(|w| w >= 0.) {
                return None;
            }
            let mut best = (f64::INFINITY, [0.; 4]);
            for indices in [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]] {
                let (closest, weights) =
                    project_triangle(Vec3::zeros(), indices.map(|i| points[i]));
                let squared = closest.norm_squared();
                if squared < best.0 {
                    let mut full = [0.; 4];
                    for (index, weight) in indices.into_iter().zip(weights) {
                        full[index] = weight;
                    }
                    best = (squared, full);
                }
            }
            best.1
        }
        _ => unreachable!("a 3D simplex has one to four points"),
    })
}
