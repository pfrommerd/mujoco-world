//! Compile strain constraint modes in MuJoCo's cyclic Jacobi sweep order.

use super::{Lattice, Vec3};

impl Lattice {
    pub(super) fn strain_modes(
        &self,
        span: Vec3,
        normal: Option<usize>,
        material: [f64; 3],
        alpha: Option<&[f64]>,
    ) -> Box<[f64]> {
        let mut matrix = self.stiffness(span, normal, material, alpha);
        let side = self.order + 1;
        let dofs = 3 * side.pow(if normal.is_some() { 2 } else { 3 });
        let eigenvectors = jacobi(&mut matrix, dofs);
        let eigenvalues = (0..dofs).map(|i| -matrix[i * dofs + i]);
        let threshold = eigenvalues
            .clone()
            .fold(0_f64, |max, value| max.max(value.abs()))
            * 1e-8;
        let mut modes = Vec::new();
        for (i, value) in eigenvalues.enumerate() {
            if value > threshold {
                let scale = value.sqrt();
                modes.extend(eigenvectors.chunks_exact(dofs).map(|row| scale * row[i]));
            }
        }

        if let Some(axis) = normal {
            let [young, poisson, thickness] = material;
            let rigidity = young * thickness.powi(3) / (12. * (1. - poisson * poisson));
            let area = span[(axis + 1) % 3] * span[(axis + 2) % 3];
            // The alternating corner mode on a rectangular face is already
            // orthogonal to all rigid translations and rotations.
            let scale = 0.5 * (4. * rigidity * (1. - poisson) / area).sqrt();
            if scale > 0. {
                for i in 0..side {
                    for j in 0..side {
                        let pattern = (1. - 2. * i as f64 / self.order as f64)
                            * (1. - 2. * j as f64 / self.order as f64);
                        let mut displacement = Vec3::zeros();
                        displacement[axis] = scale * pattern;
                        modes.extend_from_slice(displacement.as_slice());
                    }
                }
            }
        }
        modes.into_boxed_slice()
    }
}

fn jacobi(matrix: &mut [f64], n: usize) -> Vec<f64> {
    let mut vectors = vec![0.; n * n];
    for i in 0..n {
        vectors[i * n + i] = 1.;
    }
    for _ in 0..200 {
        let mut off_diagonal = 0.;
        for i in 0..n {
            for j in i + 1..n {
                let value = matrix[i * n + j];
                off_diagonal += value * value;
            }
        }
        if off_diagonal < 1e-24 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let pq = matrix[p * n + q];
                if pq.abs() < 1e-15 {
                    continue;
                }
                let tau = (matrix[q * n + q] - matrix[p * n + p]) / (2. * pq);
                let sign = if tau >= 0. { 1. } else { -1. };
                let t = sign / (tau.abs() + (1. + tau * tau).sqrt());
                let c = 1. / (1. + t * t).sqrt();
                let s = t * c;

                matrix[p * n + p] -= t * pq;
                matrix[q * n + q] += t * pq;
                matrix[p * n + q] = 0.;
                matrix[q * n + p] = 0.;
                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let rp = matrix[r * n + p];
                    let rq = matrix[r * n + q];
                    let (rp, rq) = (c * rp - s * rq, s * rp + c * rq);
                    matrix[r * n + p] = rp;
                    matrix[p * n + r] = rp;
                    matrix[r * n + q] = rq;
                    matrix[q * n + r] = rq;
                }
                for row in vectors.chunks_exact_mut(n) {
                    let (rp, rq) = (row[p], row[q]);
                    row[p] = c * rp - s * rq;
                    row[q] = s * rp + c * rq;
                }
            }
        }
    }
    vectors
}
