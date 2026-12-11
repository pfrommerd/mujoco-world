//! Linear elasticity for tensor-product hexahedra and shell faces.

use nalgebra::Matrix3;

use super::{Lattice, Vec3, cut::composite_gauss};

pub(super) fn gauss(order: usize, lo: f64, hi: f64) -> Vec<(f64, f64)> {
    let mid = (lo + hi) * 0.5;
    let half = (hi - lo) * 0.5;
    if order == 1 {
        let delta = half / 3_f64.sqrt();
        vec![(mid - delta, half), (mid + delta, half)]
    } else {
        let delta = half * (3_f64 / 5.).sqrt();
        vec![
            (mid, 8. / 9. * half),
            (mid - delta, 5. / 9. * half),
            (mid + delta, 5. / 9. * half),
        ]
    }
}

impl Lattice {
    pub(super) fn stiffness(
        &self,
        span: Vec3,
        normal: Option<usize>,
        [young, poisson, thickness]: [f64; 3],
        alpha: Option<&[f64]>,
    ) -> Box<[f64]> {
        let size = self.order + 1;
        let axes: &[usize] = match normal {
            Some(0) => &[1, 2],
            Some(1) => &[2, 0],
            Some(_) => &[0, 1],
            None => &[0, 1, 2],
        };
        let determinant = axes.iter().map(|&axis| span[axis]).product::<f64>();
        let inverse = span.map(f64::recip);
        let mu = young / (2. * (1. + poisson));
        let lambda = if normal.is_some() {
            young * poisson / (1. - poisson * poisson)
        } else {
            young * poisson / (1. + poisson) / (1. - 2. * poisson)
        };
        let rule = if alpha.is_some() {
            composite_gauss(self.order)
        } else {
            gauss(self.order, 0., 1.)
        };
        // Strain modes depend on the Jacobi sweep order, including for repeated
        // eigenvalues. Keep the quadrature and contraction in upstream order.
        let samples = rule
            .iter()
            .map(|&(s, w)| {
                let basis = if size == 2 {
                    self.basis(s)
                } else {
                    [2. * s * s - 3. * s + 1., 4. * (s - s * s), 2. * s * s - s]
                };
                (basis, self.basis_derivative(s), w)
            })
            .collect::<Vec<_>>();
        let points = size.pow(axes.len() as u32);
        let width = 3 * points;
        let mut matrix = vec![0.; width * width];
        let tensor_size = if normal.is_some() {
            [size, size, 1]
        } else {
            [size; 3]
        };
        let indices: Vec<_> = (0..points)
            .map(|i| Self::unflatten(i, tensor_size))
            .collect();
        let mut gradients = vec![Vec3::zeros(); points];
        let mut metric = alpha.map(|_| vec![Matrix3::zeros(); points * points]);
        let nq = rule.len();
        let quadrature_size = if normal.is_some() {
            [nq, nq, 1]
        } else {
            [nq; 3]
        };
        for q in 0..nq.pow(axes.len() as u32) {
            let q_index = Self::unflatten(q, quadrature_size);
            let weight = axes
                .iter()
                .enumerate()
                .map(|(a, _)| samples[q_index[a]].2)
                .product::<f64>()
                * determinant
                * normal.map_or(1., |_| thickness)
                * alpha.map_or(1., |alpha| alpha[q]);
            for (node, index) in gradients.iter_mut().zip(&indices) {
                for (a, &axis) in axes.iter().enumerate() {
                    let gradient = axes
                        .iter()
                        .enumerate()
                        .map(|(b, _)| {
                            let sample = &samples[q_index[b]];
                            if a == b {
                                sample.1[index[b]]
                            } else {
                                sample.0[index[b]]
                            }
                        })
                        .product::<f64>();
                    node[axis] = inverse[axis] * gradient;
                }
            }
            if let Some(metric) = &mut metric {
                for (i, a) in gradients.iter().enumerate() {
                    let a = weight * a;
                    for (j, b) in gradients.iter().enumerate().skip(i) {
                        metric[i * points + j] += a * b.transpose();
                    }
                }
                continue;
            }
            for (i, a) in gradients.iter().enumerate() {
                for (j, b) in gradients.iter().enumerate() {
                    for &k in axes {
                        for &l in axes {
                            let strain = strain_product(*a, *b, k, l);
                            let entry = &mut matrix[(3 * i + k) * width + 3 * j + l];
                            *entry -= lambda * a[k] * b[l] * weight;
                            *entry -= 2. * mu * strain * weight;
                        }
                    }
                }
            }
        }
        if let Some(metric) = metric {
            for i in 0..points {
                for j in 0..points {
                    let g = if i <= j {
                        metric[i * points + j]
                    } else {
                        metric[j * points + i].transpose()
                    };
                    let trace = mu * (g[(0, 0)] + g[(1, 1)] + g[(2, 2)]);
                    for k in 0..3 {
                        for l in 0..3 {
                            matrix[(3 * i + k) * width + 3 * j + l] = -(lambda * g[(k, l)]
                                + mu * g[(l, k)]
                                + if k == l { trace } else { 0. });
                        }
                    }
                }
            }
        }
        matrix.into_boxed_slice()
    }
}

// Trace of the product of the symmetric strains from two single-axis DOFs.
fn strain_product(a: Vec3, b: Vec3, k: usize, l: usize) -> f64 {
    if k != l {
        let cross = (0.5 * a[l]) * (0.5 * b[k]);
        return cross + cross;
    }
    let products = std::array::from_fn::<_, 3, _>(|i| {
        if i == k {
            a[k] * b[k]
        } else {
            (0.5 * a[i]) * (0.5 * b[i])
        }
    });
    let diagonal = std::array::from_fn::<_, 3, _>(|i| {
        if i == k {
            products[0] + products[1] + products[2]
        } else {
            products[i]
        }
    });
    diagonal[0] + diagonal[1] + diagonal[2]
}
