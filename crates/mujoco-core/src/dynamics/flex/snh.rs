//! Stable Neo-Hookean tetrahedra in the MuJoCo MJB edge basis.

use nalgebra::{Matrix3, SMatrix, SVector};

use super::Vec3;
use crate::mjb::StretchElement;

const EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [2, 0], [2, 3], [0, 3], [1, 3]];
type EdgeVector = SVector<f64, 6>;
type EdgeMetric = SMatrix<f64, 6, 6>;

pub(super) fn geometry(
    points: [Vec3; 4],
    element: &StretchElement,
    rest_lengths: &[f64],
    plastic: Option<&[f64]>,
) -> (Matrix3<f64>, EdgeVector) {
    let current = Matrix3::from_columns(&[1, 2, 3].map(|i| points[i] - points[0]));
    let elongation = EdgeVector::from_fn(|i, _| {
        let [a, b] = EDGES[i];
        (points[b] - points[a]).norm_squared()
            - rest_lengths[element.edges[i]].powi(2)
            - plastic.map_or(0., |state| state[i])
    });
    (current, elongation)
}

pub(super) fn forces(
    stiffness: &[f64; 24],
    reference: &Matrix3<f64>,
    current: &Matrix3<f64>,
    elongation: &EdgeVector,
    springs: bool,
    damping: Option<(f64, [Vec3; 4])>,
) -> ([Vec3; 4], [Vec3; 4]) {
    let mut forces = [Vec3::zeros(); 4];
    if springs {
        let tension = quadratic_metric(stiffness) * elongation
            + (2. * stiffness[21]) * gram_gradient(&cofactor(&gram(elongation.as_slice())));
        let points = vertices(current);
        for ([a, b], tension) in EDGES.into_iter().zip(tension.iter()) {
            let force = *tension * (points[b] - points[a]);
            forces[a] += force;
            forces[b] -= force;
        }
        let inverse_volume = stiffness[23];
        let pressure = 2. * stiffness[22] * (current.determinant() * inverse_volume - 1.);
        let gradients = vertices_with_origin(cofactor(current) * inverse_volume);
        for (force, gradient) in forces.iter_mut().zip(gradients) {
            *force -= pressure * gradient;
        }
    }
    let mut dampers = [Vec3::zeros(); 4];
    if let Some((damping, velocities)) = damping {
        let projected = Projected::new(stiffness, reference, current, elongation);
        for (row, force) in forces.iter_mut().enumerate() {
            for (column, velocity) in velocities.iter().enumerate() {
                let term = damping * (projected.block(row, column) * velocity);
                *force -= term;
                dampers[row] -= term;
            }
        }
    }
    (forces, dampers)
}

pub(super) struct Projected {
    rotation: Matrix3<f64>,
    gradients: [Vec3; 4],
    stretch: Matrix3<f64>,
    modes: [[f64; 2]; 3],
}

impl Projected {
    pub(super) fn new(
        stiffness: &[f64; 24],
        reference: &Matrix3<f64>,
        current: &Matrix3<f64>,
        elongation: &EdgeVector,
    ) -> Self {
        let shape_gradients = cofactor(reference) * stiffness[23];
        let deformation = current * shape_gradients.transpose();
        let svd = deformation.svd(true, true);
        let mut rotation = svd.u.unwrap();
        let mut basis = svd.v_t.unwrap().transpose();
        let mut sigma = svd.singular_values;
        // Carry reflection in the last principal stretch so the volume stays signed.
        for frame in [&mut rotation, &mut basis] {
            if frame.determinant() < 0. {
                frame.column_mut(2).neg_mut();
                sigma[2] = -sigma[2];
            }
        }
        let gradients = vertices_with_origin(basis.transpose() * shape_gradients);
        let points = vertices(&(basis.transpose() * reference));
        let edges = EDGES.map(|[a, b]| points[b] - points[a]);
        let diagonal =
            std::array::from_fn::<_, 3, _>(|i| EdgeVector::from_fn(|e, _| edges[e][i].powi(2)));
        let mut metric = quadratic_metric(stiffness);
        let gram_delta = gram(elongation.as_slice());
        let cubic_scale = 2. * stiffness[21];
        let tension = metric * elongation + cubic_scale * gram_gradient(&cofactor(&gram_delta));
        for column in 0..6 {
            let mut unit = EdgeVector::zeros();
            unit[column] = 1.;
            let variation = gram(unit.as_slice());
            let derivative = Matrix3::from_columns(&[[1, 2], [2, 0], [0, 1]].map(|[a, b]| {
                variation.column(a).cross(&gram_delta.column(b))
                    + gram_delta.column(a).cross(&variation.column(b))
            }));
            metric
                .column_mut(column)
                .axpy(cubic_scale, &gram_gradient(&derivative), 1.);
        }
        let geometric = diagonal.map(|edge| tension.dot(&edge));
        let volume_stiffness = 2. * stiffness[22];
        let pressure = volume_stiffness * (sigma.product() - 1.);
        let cofactors = [
            sigma[1] * sigma[2],
            sigma[2] * sigma[0],
            sigma[0] * sigma[1],
        ];
        let stretch = Matrix3::from_fn(|i, j| {
            let volume = volume_stiffness * cofactors[i] * cofactors[j];
            let extra = if i == j {
                geometric[i]
            } else {
                pressure * sigma[3 - i - j]
            };
            2. * sigma[i] * sigma[j] * diagonal[i].dot(&(metric * diagonal[j])) + volume + extra
        });
        let eigen = stretch.symmetric_eigen();
        let positive = eigen.eigenvalues.map(|value| value.max(0.));
        let stretch =
            eigen.eigenvectors * Matrix3::from_diagonal(&positive) * eigen.eigenvectors.transpose();
        let modes = [[0, 1], [0, 2], [1, 2]].map(|[i, j]| {
            let cross = EdgeVector::from_fn(|e, _| edges[e][i] * edges[e][j]);
            let material = cross.dot(&(metric * cross));
            let geometric = 0.5 * (geometric[i] + geometric[j]);
            let pressure = pressure * sigma[3 - i - j];
            [
                ((sigma[i] + sigma[j]).powi(2) * material + geometric - pressure).max(0.),
                ((sigma[i] - sigma[j]).powi(2) * material + geometric + pressure).max(0.),
            ]
        });
        Self {
            rotation,
            gradients,
            stretch,
            modes,
        }
    }

    pub(super) fn block(&self, row: usize, column: usize) -> Matrix3<f64> {
        let a = self.gradients[row];
        let b = self.gradients[column];
        let mut block = self.stretch.component_mul(&(a * b.transpose()));
        for (mode, [i, j]) in [[0, 1], [0, 2], [1, 2]].into_iter().enumerate() {
            let [shear, flip] = self.modes[mode];
            let sum = 0.5 * (shear + flip);
            let difference = 0.5 * (shear - flip);
            block[(i, i)] += sum * a[j] * b[j];
            block[(j, j)] += sum * a[i] * b[i];
            block[(i, j)] += difference * a[j] * b[i];
            block[(j, i)] += difference * a[i] * b[j];
        }
        self.rotation * block * self.rotation.transpose()
    }
}

fn vertices(edges: &Matrix3<f64>) -> [Vec3; 4] {
    [
        Vec3::zeros(),
        edges.column(0).into(),
        edges.column(1).into(),
        edges.column(2).into(),
    ]
}

fn vertices_with_origin(gradients: Matrix3<f64>) -> [Vec3; 4] {
    let [_, a, b, c] = vertices(&gradients);
    [-a - b - c, a, b, c]
}

fn quadratic_metric(stiffness: &[f64; 24]) -> EdgeMetric {
    let mut metric = EdgeMetric::zeros();
    let mut coefficients = stiffness.iter();
    for i in 0..6 {
        for j in i..6 {
            let coefficient = *coefficients.next().unwrap();
            metric[(i, j)] = coefficient;
            metric[(j, i)] = coefficient;
        }
    }
    metric
}

fn cofactor(matrix: &Matrix3<f64>) -> Matrix3<f64> {
    Matrix3::from_columns(
        &[[1, 2], [2, 0], [0, 1]].map(|[a, b]| matrix.column(a).cross(&matrix.column(b))),
    )
}

fn gram(edges: &[f64]) -> Matrix3<f64> {
    let [a, d, b, f, c, e]: [f64; 6] = edges.try_into().unwrap();
    let [ab, ac, bc] = [(a + b - d) / 2., (a + c - e) / 2., (b + c - f) / 2.];
    Matrix3::new(a, ab, ac, ab, b, bc, ac, bc, c)
}

fn gram_gradient(cof: &Matrix3<f64>) -> EdgeVector {
    let (ab, ac, bc) = (cof[(0, 1)], cof[(0, 2)], cof[(1, 2)]);
    EdgeVector::from_row_slice(&[
        cof[(0, 0)] + ab + ac,
        -ab,
        cof[(1, 1)] + ab + bc,
        -bc,
        cof[(2, 2)] + ac + bc,
        -ac,
    ])
}

pub(super) fn gram_determinant(edges: &[f64]) -> (f64, EdgeVector) {
    let gram = gram(edges);
    (gram.determinant(), gram_gradient(&cofactor(&gram)))
}
