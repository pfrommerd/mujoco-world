use std::collections::BTreeMap;

use parry3d_f64::{
    bounding_volume::Aabb, query::details::intersection_test_aabb_triangle, shape::Triangle,
};

use super::{CutCells, Domain, FICTITIOUS_DENSITY, Lattice, Vec3, composite_gauss};

impl CutCells {
    pub(crate) fn from_surface(
        points: &[Vec3],
        elements: &[usize],
        lo: Vec3,
        hi: Vec3,
        cells: [usize; 3],
        order: usize,
    ) -> Self {
        let extent = hi - lo;
        let span = extent.component_div(&Vec3::from(cells.map(|n| n as f64)));
        let center = (lo + hi) / 2.;
        let triangles: Vec<_> = elements
            .chunks_exact(3)
            .map(|ids| {
                Triangle::new(
                    points[ids[0]].into(),
                    points[ids[1]].into(),
                    points[ids[2]].into(),
                )
            })
            .collect();

        if is_closed(points, elements, lo, extent) {
            let signed_volumes: Vec<_> = triangles
                .iter()
                .map(|t| {
                    let [a, b, c] = [t.a, t.b, t.c].map(|p| p.coords - center);
                    a.dot(&b.cross(&c))
                })
                .collect();
            let volume: f64 = signed_volumes.iter().sum();
            if volume.abs() > 1e-12 * span.x * span.y * span.z {
                // The signed cones sum to the enclosed volume even when the center lies outside.
                let cones = triangles.iter().zip(signed_volumes).map(|(t, signed)| {
                    (
                        [center, t.a.coords, t.b.coords, t.c.coords],
                        volume.signum() * signed.signum(),
                    )
                });
                let mut cut = Self::integrate_tetrahedra(cones, lo, hi, cells, order);
                cull_outside_cells(&mut cut, &triangles, lo, span);
                return cut;
            }
        }

        let samples = composite_gauss(order);
        let inset =
            Vec3::from(cells.map(|count| if count > 1 { 0.02 } else { 0. })).component_mul(&span);
        let count: usize = cells.iter().product();
        let mut any_inside = false;
        let mut domains = Vec::with_capacity(count);
        let mut touched = Vec::with_capacity(count);
        let mut cores = Vec::with_capacity(count);
        for index in 0..count {
            let corner = lo
                + Vec3::from(Lattice::unflatten(index, cells).map(|i| i as f64))
                    .component_mul(&span);
            let bounds = Aabb::new(corner.into(), (corner + span).into());
            let nearby: Vec<_> = triangles
                .iter()
                .filter(|t| intersection_test_aabb_triangle(&bounds, t))
                .collect();
            let core = intersects(&nearby, corner + inset, corner + span - inset);
            touched.push(!nearby.is_empty());
            cores.push(core);

            if nearby.is_empty() || (!core && count > 1) {
                let inside = contains(&triangles, corner + span / 2.);
                any_inside |= inside;
                if nearby.is_empty() || !inside {
                    domains.push(if inside { Domain::Full } else { Domain::Empty });
                    continue;
                }
            }

            let mut alphas = Vec::with_capacity(samples.len().pow(3));
            let half = span / 2.;
            let subcells: [Option<bool>; 8] = std::array::from_fn(|index| {
                let part = Vec3::from([
                    (index / 4) as f64,
                    ((index / 2) % 2) as f64,
                    (index % 2) as f64,
                ]);
                let min = corner + part.component_mul(&half);
                (!intersects(&nearby, min, min + half))
                    .then(|| contains(&triangles, min + half / 2.))
            });
            for &(x, _) in &samples {
                for &(y, _) in &samples {
                    for &(z, _) in &samples {
                        let point = Vec3::new(x, y, z);
                        let cell = 4 * usize::from(x >= 0.5)
                            + 2 * usize::from(y >= 0.5)
                            + usize::from(z >= 0.5);
                        let inside = subcells[cell].unwrap_or_else(|| {
                            contains(&triangles, corner + point.component_mul(&span))
                        });
                        any_inside |= inside;
                        alphas.push(if inside { 1. } else { FICTITIOUS_DENSITY });
                    }
                }
            }
            domains.push(if alphas.iter().all(|&value| value == 1.) {
                Domain::Full
            } else {
                Domain::Partial(alphas.into_boxed_slice())
            });
        }
        if !any_inside {
            let occupied = if cores.iter().any(|&active| active) {
                cores
            } else {
                touched
            };
            for (domain, active) in domains.iter_mut().zip(occupied) {
                *domain = if active || count == 1 {
                    Domain::Full
                } else {
                    Domain::Empty
                };
            }
        }
        Self {
            cells,
            order,
            domains,
        }
    }
}

fn intersects(triangles: &[&Triangle], lo: Vec3, hi: Vec3) -> bool {
    let bounds = Aabb::new(lo.into(), hi.into());
    triangles
        .iter()
        .any(|t| intersection_test_aabb_triangle(&bounds, t))
}

fn cull_outside_cells(cut: &mut CutCells, triangles: &[Triangle], lo: Vec3, span: Vec3) {
    let inset =
        Vec3::from(cut.cells.map(|count| if count > 1 { 0.02 } else { 0. })).component_mul(&span);
    for (index, domain) in cut.domains.iter_mut().enumerate() {
        if !matches!(domain, Domain::Partial(_)) {
            continue;
        }
        let corner = lo
            + Vec3::from(Lattice::unflatten(index, cut.cells).map(|i| i as f64))
                .component_mul(&span);
        let core = Aabb::new((corner + inset).into(), (corner + span - inset).into());
        if !triangles
            .iter()
            .any(|t| intersection_test_aabb_triangle(&core, t))
            && !contains(triangles, corner + span / 2.)
        {
            *domain = Domain::Empty;
        }
    }
}

fn is_closed(points: &[Vec3], elements: &[usize], lo: Vec3, extent: Vec3) -> bool {
    let inverse_tolerance = 1e9 / extent.max().max(1e-6);
    let quantized: Vec<_> = points
        .iter()
        .map(|point| {
            ((*point - lo) * inverse_tolerance)
                .into_iter()
                .map(|value| value.round() as i64)
                .collect::<Vec<_>>()
        })
        .collect();
    let mut edges = BTreeMap::<_, (usize, i32)>::new();
    let mut count = 0;
    for ids in elements.chunks_exact(3) {
        let [a, b, c] = [0, 1, 2].map(|index| &quantized[ids[index]]);
        if a == b || b == c || a == c {
            continue;
        }
        count += 1;
        for (from, to) in [(a, b), (b, c), (c, a)] {
            let (edge, direction) = if from < to {
                ((from, to), 1)
            } else {
                ((to, from), -1)
            };
            let entry = edges.entry(edge).or_default();
            entry.0 += 1;
            entry.1 += direction;
        }
    }
    count >= 4
        && edges
            .values()
            .all(|&(uses, orientation)| uses >= 2 && orientation == 0)
}

fn contains(triangles: &[Triangle], origin: Vec3) -> bool {
    let angle: f64 = triangles
        .iter()
        .map(|triangle| {
            let [a, b, c] = [triangle.a, triangle.b, triangle.c].map(|p| p.coords - origin);
            let [na, nb, nc] = [a.norm(), b.norm(), c.norm()];
            let numerator = a.dot(&b.cross(&c));
            let denominator = na * nb * nc + a.dot(&b) * nc + b.dot(&c) * na + c.dot(&a) * nb;
            numerator.atan2(denominator)
        })
        .sum();
    angle.abs() >= std::f64::consts::TAU * (0.5 - 1e-5)
}
