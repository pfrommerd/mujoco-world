//! Finite-cell quadrature for solids embedded in a regular lattice.

use super::{Lattice, Vec3, stiffness::gauss};
use moments::{Moments, Projector};

mod moments;
mod surface;

const FICTITIOUS_DENSITY: f64 = 1e-6;

#[derive(Clone, Debug)]
pub(crate) struct CutCells {
    cells: [usize; 3],
    order: usize,
    domains: Vec<Domain>,
}

#[derive(Clone, Debug)]
enum Domain {
    Empty,
    Full,
    Partial(Box<[f64]>),
}

impl CutCells {
    pub(crate) fn from_box(
        corners: [Vec3; 8],
        lo: Vec3,
        hi: Vec3,
        cells: [usize; 3],
        order: usize,
    ) -> Self {
        let initial = box_faces(corners);
        let span = (hi - lo).component_div(&Vec3::from(cells.map(|n| n as f64)));
        let inverse = span.map(f64::recip);
        let count = cells.iter().product();
        let projector = Projector::new(order);
        let inset = cells.map(|n| if n > 1 { 0.02 } else { 0. });
        let mut domains = Vec::with_capacity(count);
        let mut cores = Vec::with_capacity(count);
        for index in 0..count {
            let cell = Vec3::from(Lattice::unflatten(index, cells).map(|i| i as f64));
            let origin = lo + cell.component_mul(&span);
            let mut faces = clip_cell(initial.clone(), origin, inverse);
            if faces.is_empty() {
                domains.push(Domain::Empty);
                cores.push(false);
                continue;
            }

            let mut moments = [[[0.; 5]; 5]; 5];
            projector.integrate(&faces, &mut moments);
            cores.push(clip_core(&mut faces, inset));
            domains.push(fit_domain(&projector, moments, order));
        }
        Self::with_core(cells, order, domains, cores)
    }

    pub(crate) fn from_tetrahedra(
        points: &[Vec3],
        elements: &[usize],
        lo: Vec3,
        hi: Vec3,
        cells: [usize; 3],
        order: usize,
    ) -> Self {
        let tetrahedra = elements
            .chunks_exact(4)
            .map(|element| ([0, 1, 2, 3].map(|i| points[element[i]]), 1.));
        Self::integrate_tetrahedra(tetrahedra, lo, hi, cells, order)
    }

    fn integrate_tetrahedra(
        tetrahedra: impl Iterator<Item = ([Vec3; 4], f64)>,
        lo: Vec3,
        hi: Vec3,
        cells: [usize; 3],
        order: usize,
    ) -> Self {
        let span = (hi - lo).component_div(&Vec3::from(cells.map(|n| n as f64)));
        let inverse = span.map(f64::recip);
        let tolerance = 1e-14 * span.x * span.y * span.z;
        let extent = hi - lo;
        let inset = cells.map(|n| if n > 1 { 0.02 } else { 0. });
        let mut tets = Vec::new();
        let mut candidates = vec![Vec::new(); cells.iter().product()];
        let mut any_volume = false;
        for ([a, b, c, d], orientation) in tetrahedra {
            let determinant = (b - a).dot(&(c - a).cross(&(d - a)));
            let has_volume = determinant.abs() > tolerance;
            any_volume |= has_volume;
            let tet = if determinant < 0. {
                [a, c, b, d]
            } else {
                [a, b, c, d]
            };
            let (min, max) = tet
                .iter()
                .fold((a, a), |(min, max), point| (min.inf(point), max.sup(point)));
            let bounds = |point: Vec3, epsilon: f64| {
                std::array::from_fn::<_, 3, _>(|axis| {
                    let coordinate = (point[axis] - lo[axis]) / extent[axis] + epsilon;
                    ((coordinate * cells[axis] as f64).floor() as usize).min(cells[axis] - 1)
                })
            };
            let [i0, j0, k0] = bounds(min, -1e-9);
            let [i1, j1, k1] = bounds(max, 1e-9);
            for i in i0..=i1 {
                for j in j0..=j1 {
                    for k in k0..=k1 {
                        candidates[(i * cells[1] + j) * cells[2] + k].push(tets.len());
                    }
                }
            }
            tets.push((tet, has_volume, orientation));
        }
        let projector = Projector::new(order);
        let (domains, cores) = candidates
            .into_iter()
            .enumerate()
            .map(|(index, nearby)| {
                let cell = Vec3::from(Lattice::unflatten(index, cells).map(|i| i as f64));
                let origin = lo + cell.component_mul(&span);
                let mut moments = [[[0.; 5]; 5]; 5];
                let mut overlap = false;
                let mut core = false;
                for id in nearby {
                    let (tet, has_volume, orientation) = tets[id];
                    let faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
                        .map(|face| face.map(|vertex| tet[vertex]).to_vec());
                    let mut clipped = clip_cell(faces.into(), origin, inverse);
                    if clipped.is_empty() {
                        continue;
                    }
                    overlap = true;
                    if has_volume {
                        projector.integrate_oriented(&clipped, &mut moments, orientation);
                    }
                    core |= clip_core(&mut clipped, inset);
                }
                let domain = if overlap {
                    if any_volume {
                        fit_domain(&projector, moments, order)
                    } else {
                        Domain::Full
                    }
                } else {
                    Domain::Empty
                };
                (domain, core)
            })
            .unzip();
        Self::with_core(cells, order, domains, cores)
    }

    fn with_core(
        cells: [usize; 3],
        order: usize,
        mut domains: Vec<Domain>,
        cores: Vec<bool>,
    ) -> Self {
        if cores.iter().any(|&active| active) {
            for (domain, active) in domains.iter_mut().zip(cores) {
                if !active {
                    *domain = Domain::Empty;
                }
            }
        }
        Self {
            cells,
            order,
            domains,
        }
    }

    pub(super) fn is_active(&self, index: usize) -> bool {
        !matches!(self.domains[index], Domain::Empty)
    }

    pub(super) fn alpha(&self, index: usize) -> Option<&[f64]> {
        if let Domain::Partial(alpha) = &self.domains[index] {
            Some(alpha)
        } else {
            None
        }
    }

    pub(super) fn nearest(&self, index: usize, coordinate: Vec3) -> usize {
        if self.is_active(index) {
            return index;
        }
        let scaled = coordinate.component_mul(&Vec3::from(self.cells.map(|n| n as f64)));
        let mut best = (f64::INFINITY, index);
        for cell in 0..self.domains.len() {
            if self.is_active(cell) {
                let lo = Vec3::from(Lattice::unflatten(cell, self.cells).map(|n| n as f64));
                let nearest = scaled.sup(&lo).inf(&lo.add_scalar(1.));
                let distance = (scaled - nearest).norm_squared();
                if distance < best.0 {
                    best = (distance, cell);
                }
            }
        }
        best.1
    }

    pub(crate) fn nodal_weights(&self) -> Vec<f64> {
        let order = self.order;
        let shape = self.cells.map(|n| n * order + 1);
        let samples = composite_gauss(order);
        let full = if order == 1 {
            [0.5, 0.5, 0.]
        } else {
            [1. / 6., 2. / 3., 1. / 6.]
        };
        let degrees = order + 1;
        let basis: Vec<[f64; 3]> = samples
            .iter()
            .map(|&(s, w)| {
                if order == 1 {
                    [(1. - s) * w, s * w, 0.]
                } else {
                    [
                        0.5 * (1. - s) * (1. - s) * w,
                        (0.5 + s * (1. - s)) * w,
                        0.5 * s * s * w,
                    ]
                }
            })
            .collect();
        let mut weights = vec![0.; shape.iter().product()];
        for cell in 0..self.domains.len() {
            if !self.is_active(cell) {
                continue;
            }
            let [cx, cy, cz] = Lattice::unflatten(cell, self.cells).map(|i| i * order);
            for i in 0..degrees {
                for j in 0..degrees {
                    for k in 0..degrees {
                        let full = full[i] * full[j] * full[k];
                        let weight = if let Some(alpha) = self.alpha(cell) {
                            let mut sum = 0.;
                            let mut q = 0;
                            for x in &basis {
                                for y in &basis {
                                    for z in &basis {
                                        sum += x[i] * y[j] * z[k] * alpha[q];
                                        q += 1;
                                    }
                                }
                            }
                            sum.max(0.02 * full)
                        } else {
                            full
                        };
                        weights[((cx + i) * shape[1] + cy + j) * shape[2] + cz + k] += weight;
                    }
                }
            }
        }
        weights
    }
}

fn fit_domain(projector: &Projector, moments: Moments, order: usize) -> Domain {
    let volume = moments[0][0][0];
    if volume >= 1. - 1e-7 {
        Domain::Full
    } else if volume <= 1e-12 {
        Domain::Partial(vec![FICTITIOUS_DENSITY; (2 * (order + 1)).pow(3)].into())
    } else {
        Domain::Partial(projector.fit(moments))
    }
}

fn clip_cell(mut faces: Vec<Vec<Vec3>>, origin: Vec3, inverse: Vec3) -> Vec<Vec<Vec3>> {
    for polygon in &mut faces {
        for point in polygon {
            *point = (*point - origin).component_mul(&inverse);
        }
    }
    for axis in 0..3 {
        clip(&mut faces, axis, 0., false);
        clip(&mut faces, axis, 1., true);
    }
    faces
}

fn clip_core(faces: &mut Vec<Vec<Vec3>>, inset: [f64; 3]) -> bool {
    for (axis, margin) in inset.into_iter().enumerate().filter(|&(_, m)| m > 0.) {
        clip(faces, axis, margin, false);
        clip(faces, axis, 1. - margin, true);
    }
    !faces.is_empty()
}

pub(super) fn composite_gauss(order: usize) -> Vec<(f64, f64)> {
    [0., 0.5]
        .into_iter()
        .flat_map(|lo| gauss(order, lo, lo + 0.5))
        .collect()
}

fn box_faces(corners: [Vec3; 8]) -> Vec<Vec<Vec3>> {
    let mut faces = Vec::with_capacity(6);
    for axis in 0..3 {
        let a = 1 << ((axis + 1) % 3);
        let b = 1 << ((axis + 2) % 3);
        faces.push([0, b, a + b, a].map(|i| corners[i]).to_vec());
        let high = 1 << axis;
        faces.push([0, a, a + b, b].map(|i| corners[high + i]).to_vec());
    }
    faces
}

fn clip(faces: &mut Vec<Vec<Vec3>>, axis: usize, bound: f64, upper: bool) {
    let sign = if upper { 1. } else { -1. };
    let distance = |point: Vec3| sign * (point[axis] - bound);
    let mut cap = Vec::<Vec3>::new();
    for face in faces.iter_mut() {
        let mut polygon = Vec::with_capacity(face.len() + 2);
        let mut last = *face.last().unwrap();
        let mut d_last = distance(last);
        for &point in &*face {
            let d = distance(point);
            if (d <= 0.) != (d_last <= 0.) {
                let mut edge = last + (point - last) * (d_last / (d_last - d));
                edge[axis] = bound;
                if cap.iter().all(|p| (p - edge).norm_squared() > 1e-24) {
                    cap.push(edge);
                }
                polygon.push(edge);
            }
            if d <= 0. {
                polygon.push(point);
            }
            last = point;
            d_last = d;
        }
        *face = polygon;
    }
    faces.retain(|face| face.len() >= 3);
    if cap.len() >= 3 {
        let center = cap.iter().sum::<Vec3>() / cap.len() as f64;
        let u = (axis + 1) % 3;
        let v = (axis + 2) % 3;
        let angle = |point: &Vec3| sign * (point[v] - center[v]).atan2(point[u] - center[u]);
        cap.sort_by(|a, b| angle(a).total_cmp(&angle(b)));
        faces.push(cap);
    }
}
