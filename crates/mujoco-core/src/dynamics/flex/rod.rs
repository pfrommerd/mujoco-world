//! Circular rod bending and geometric torsion.

use nalgebra::{Matrix2, Matrix3, Matrix4, SMatrix, SVector, Vector2, Vector4};

use super::{Data, Model, Vec3};
use crate::mjb::{EdgeFlex, RodBend, RodBendKind};

const MIN_LENGTH: f64 = 1e-15;
const CURVATURE_SMOOTHING: f64 = 1e-4;

type HingeJacobian = SMatrix<f64, 4, 3>;

pub(super) struct RodTerms {
    pub vertices: [usize; 4],
    pub count: usize,
    pub jacobian: [HingeJacobian; 4],
    pub stiffness: Matrix4<f64>,
    pub damping: Matrix4<f64>,
    gradient: Vector4<f64>,
}

impl RodTerms {
    pub(super) fn evaluate(hinge: &RodBend, points: &[Vec3]) -> Option<Self> {
        let [a, b, c] = hinge.vertices;
        let (kb, jacobian) = binormal([points[a], points[b], points[c]])?;
        match hinge.kind {
            RodBendKind::Single {
                stiffness,
                curvature,
                ..
            } => {
                let bend = Bend::new(kb, stiffness, curvature);
                let mut terms = Self {
                    vertices: [a, b, c, 0],
                    count: 3,
                    jacobian: [HingeJacobian::zeros(); 4],
                    stiffness: Matrix4::zeros(),
                    damping: Matrix4::zeros(),
                    gradient: Vector4::zeros(),
                };
                terms
                    .stiffness
                    .fixed_view_mut::<3, 3>(0, 0)
                    .copy_from(&bend.stiffness);
                terms
                    .damping
                    .fixed_view_mut::<3, 3>(0, 0)
                    .copy_from(&bend.damping);
                terms
                    .gradient
                    .fixed_rows_mut::<3>(0)
                    .copy_from(&bend.gradient);
                for (slot, block) in terms.jacobian.iter_mut().zip(jacobian) {
                    slot.fixed_rows_mut::<3>(0).copy_from(&block);
                }
                Some(terms)
            }
            RodBendKind::Pair {
                last,
                stiffness,
                curvature,
                torsion: [tc, ts],
            } => {
                let (other_bend, other_jacobian) = binormal([points[b], points[c], points[last]])?;
                let tangent = (points[c] - points[b]).normalize();
                let seed = if tangent.x.abs() < 0.7 {
                    Vec3::x()
                } else {
                    Vec3::y()
                };
                let u = tangent.cross(&seed).normalize();
                let v = tangent.cross(&u);
                // The pair metric uses the binormal Jacobians in the shared
                // edge frame, held fixed for the force and tangent evaluation.
                let frame = SMatrix::<f64, 3, 2>::from_columns(&[u, v]).transpose();
                let left = Bend::new(frame * kb, stiffness[0], curvature[0]);
                let right = Bend::new(frame * other_bend, stiffness[1], curvature[1]);
                let kt = tc.hypot(ts);
                let rotation = Matrix2::new(tc, -ts, ts, tc);
                let mut terms = Self {
                    vertices: [a, b, c, last],
                    count: 4,
                    jacobian: [HingeJacobian::zeros(); 4],
                    stiffness: Matrix4::zeros(),
                    damping: Matrix4::zeros(),
                    gradient: Vector4::zeros(),
                };
                for (i, (left, right)) in jacobian.into_iter().zip(other_jacobian).enumerate() {
                    terms.jacobian[i]
                        .fixed_rows_mut::<2>(0)
                        .copy_from(&(frame * left));
                    terms.jacobian[i + 1]
                        .fixed_rows_mut::<2>(2)
                        .copy_from(&(frame * right));
                }
                let (nl, ml) = left.smoothed_binormal();
                let (nr, mr) = right.smoothed_binormal();
                let gl = left.gradient + 2. * ml * (kt * nl - rotation.transpose() * nr);
                let gr = right.gradient + 2. * mr * (kt * nr - rotation * nl);
                terms.gradient.fixed_rows_mut::<2>(0).copy_from(&gl);
                terms.gradient.fixed_rows_mut::<2>(2).copy_from(&gr);
                let ll = left.stiffness + 2. * kt * ml * ml;
                let rr = right.stiffness + 2. * kt * mr * mr;
                let lr = -2. * ml * rotation.transpose() * mr;
                terms.stiffness.fixed_view_mut::<2, 2>(0, 0).copy_from(&ll);
                terms.stiffness.fixed_view_mut::<2, 2>(2, 2).copy_from(&rr);
                terms.stiffness.fixed_view_mut::<2, 2>(0, 2).copy_from(&lr);
                terms
                    .stiffness
                    .fixed_view_mut::<2, 2>(2, 0)
                    .copy_from(&lr.transpose());
                terms
                    .damping
                    .fixed_view_mut::<2, 2>(0, 0)
                    .copy_from(&left.damping);
                terms
                    .damping
                    .fixed_view_mut::<2, 2>(2, 2)
                    .copy_from(&right.damping);
                if left.length >= MIN_LENGTH && right.length >= MIN_LENGTH {
                    let [sl, sr] = [
                        left.smoothing * right.relative_length / right.smoothed_length,
                        right.smoothing * left.relative_length / left.smoothed_length,
                    ];
                    let q = Vector4::new(
                        sl * left.direction.y,
                        -sl * left.direction.x,
                        -sr * right.direction.y,
                        sr * right.direction.x,
                    );
                    terms.damping += 2. * kt * q * q.transpose();
                }
                Some(terms)
            }
        }
    }
}

impl Data {
    pub(super) fn flex_rods(&mut self, model: &Model, flex: &EdgeFlex, damping: f64) {
        if flex.elasticity.rod_chain.is_some() && self.flex_rod_chain(model, flex, damping) {
            return;
        }
        for hinge in &flex.elasticity.rod {
            let Some(terms) =
                RodTerms::evaluate(hinge, &self.flex_positions[flex.info.vertices.clone()])
            else {
                continue;
            };
            let vertices = &terms.vertices[..terms.count];
            let mut weight = if model.springs_enabled {
                terms.gradient
            } else {
                Vector4::zeros()
            };
            let mut damping_weight = Vector4::zeros();
            if damping != 0. {
                let mut rate = Vector4::zeros();
                for (i, &vertex) in vertices.iter().enumerate() {
                    let point = self.flex_positions[flex.info.vertices.start + vertex];
                    let velocity =
                        self.flex_vertex_velocity(model, flex, vertex, point, &self.qvel);
                    rate += terms.jacobian[i] * velocity;
                }
                damping_weight = damping * terms.damping * rate;
                weight += damping_weight;
            }
            for (i, &vertex) in vertices.iter().enumerate() {
                self.add_flex_vertex_force(
                    model,
                    flex,
                    vertex,
                    -terms.jacobian[i].transpose() * weight,
                    -terms.jacobian[i].transpose() * damping_weight,
                );
            }
        }
    }
}

struct Bend<const N: usize> {
    vector: SVector<f64, N>,
    length: f64,
    direction: SVector<f64, N>,
    relative_length: f64,
    smoothed_length: f64,
    smoothing: f64,
    gradient: SVector<f64, N>,
    stiffness: SMatrix<f64, N, N>,
    damping: SMatrix<f64, N, N>,
}

impl<const N: usize> Bend<N> {
    fn new(vector: SVector<f64, N>, stiffness: f64, reference: f64) -> Self {
        let length = vector.norm();
        let direction = if length < MIN_LENGTH {
            SVector::zeros()
        } else {
            vector / length
        };
        let identity = SMatrix::identity();
        let radial = direction * direction.transpose();
        let twice = 2. * stiffness;
        let damping = twice
            * if length < MIN_LENGTH {
                identity
            } else {
                radial
            };
        let smooth_sq = CURVATURE_SMOOTHING.powi(2);
        let rest_scale = (1. + smooth_sq).sqrt();
        let relative_length = if reference == 0. {
            0.
        } else {
            length / reference
        };
        let smoothed_sq = relative_length * relative_length + smooth_sq;
        let smoothed_length = smoothed_sq.sqrt();
        let (smoothing, gradient, stiffness) = if reference == 0. {
            (0., twice * vector, twice * identity)
        } else {
            let tangential = 1. - rest_scale / smoothed_length;
            let longitudinal = 1. - rest_scale * smooth_sq / (smoothed_length * smoothed_sq);
            let stiffness = if length < MIN_LENGTH {
                SMatrix::zeros()
            } else {
                twice * (tangential.max(0.) * (identity - radial) + longitudinal.max(0.) * radial)
            };
            (
                rest_scale / (smoothed_length * reference),
                twice * tangential * vector,
                stiffness,
            )
        };
        Self {
            vector,
            length,
            direction,
            relative_length,
            smoothed_length,
            smoothing,
            gradient,
            stiffness,
            damping,
        }
    }
}

impl Bend<2> {
    fn smoothed_binormal(&self) -> (Vector2<f64>, Matrix2<f64>) {
        let reduction = (self.relative_length / self.smoothed_length).powi(2);
        (
            self.smoothing * self.vector,
            self.smoothing
                * (Matrix2::identity() - reduction * self.direction * self.direction.transpose()),
        )
    }
}

pub(super) fn binormal([a, b, c]: [Vec3; 3]) -> Option<(Vec3, [Matrix3<f64>; 3])> {
    let e0 = b - a;
    let e1 = c - b;
    let norm3 = |vector: &Vec3| {
        ((vector[0] * vector[0] + vector[1] * vector[1]) + vector[2] * vector[2]).sqrt()
    };
    let [l0, l1] = [norm3(&e0), norm3(&e1)];
    let dot = (e0[0] * e1[0] + e0[1] * e1[1]) + e0[2] * e1[2];
    let denominator = l0 * l1 + dot;
    if l0.min(l1).min(denominator) < MIN_LENGTH {
        return None;
    }
    // Keep mj_rodHinge's scalar operation order: scale the cross product by
    // 2/denom, then form the denominator gradients before differentiating kb.
    let cross = Vec3::new(
        e0.y * e1.z - e0.z * e1.y,
        e0.z * e1.x - e0.x * e1.z,
        e0.x * e1.y - e0.y * e1.x,
    );
    let scale = 2. / denominator;
    let bend = cross * scale;
    let g0 = (l1 / l0) * e0 + e1;
    let g1 = (l0 / l1) * e1 + e0;
    let mut a0 = Matrix3::zeros();
    let mut a1 = Matrix3::zeros();
    for row in 0..3 {
        for column in 0..3 {
            let cross0 = match (row, column) {
                (0, 1) => e1.z,
                (0, 2) => -e1.y,
                (1, 0) => -e1.z,
                (1, 2) => e1.x,
                (2, 0) => e1.y,
                (2, 1) => -e1.x,
                _ => 0.,
            };
            let cross1 = match (row, column) {
                (0, 1) => -e0.z,
                (0, 2) => e0.y,
                (1, 0) => e0.z,
                (1, 2) => -e0.x,
                (2, 0) => -e0.y,
                (2, 1) => e0.x,
                _ => 0.,
            };
            a0[(row, column)] = (2. * cross0 - bend[row] * g0[column]) / denominator;
            a1[(row, column)] = (2. * cross1 - bend[row] * g1[column]) / denominator;
        }
    }
    Some((bend, [-a0, a0 - a1, a1]))
}
