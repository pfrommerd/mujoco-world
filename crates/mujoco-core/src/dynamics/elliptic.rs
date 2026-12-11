use nalgebra::{SMatrix, SVector};

use super::{Constraint, ConstraintKind, dot};

pub(super) type ConeVector = SVector<f64, 6>;
pub(super) type ConeMatrix = SMatrix<f64, 6, 6>;

pub(super) struct ConeEvaluation {
    pub cost: f64,
    pub gradient: ConeVector,
    pub hessian: ConeMatrix,
}

/// Evaluate the convex contact potential in residual coordinates. The normal
/// and friction rows form one block, including all mixed Hessian terms.
pub(super) fn evaluate(mut rows: impl Iterator<Item = (Constraint, f64)>) -> ConeEvaluation {
    let (normal, n) = rows.next().expect("elliptic contact normal");
    let ConstraintKind::EllipticContact { mu, .. } = normal.kind else {
        unreachable!("elliptic contact block must start with its normal");
    };
    let mut tangent = ConeVector::zeros();
    let mut friction = ConeVector::zeros();
    let mut gradient = ConeVector::zeros();
    let mut hessian = ConeMatrix::zeros();
    let mut quadratic = 0.5 * normal.inverse_regularizer * n * n;
    gradient[0] = normal.inverse_regularizer * n;
    hessian[(0, 0)] = normal.inverse_regularizer;
    for (i, (row, residual)) in rows.enumerate() {
        let ConstraintKind::EllipticFriction(coefficient) = row.kind else {
            unreachable!("elliptic contact block has a non-friction row");
        };
        let i = i + 1;
        tangent[i] = coefficient * residual;
        friction[i] = coefficient;
        gradient[i] = row.inverse_regularizer * residual;
        hessian[(i, i)] = row.inverse_regularizer;
        quadratic += 0.5 * gradient[i] * residual;
    }
    let length = tangent.norm();
    if n >= length {
        return ConeEvaluation {
            cost: 0.,
            gradient: ConeVector::zeros(),
            hessian: ConeMatrix::zeros(),
        };
    }
    if mu * mu * n + length <= 0. || length == 0. {
        return ConeEvaluation {
            cost: quadratic,
            gradient,
            hessian,
        };
    }

    // Between the cone and its polar, the potential is quadratic in the
    // distance n-|t|. The norm's curvature couples the friction dimensions.
    let gap = n - length;
    let weight = normal.inverse_regularizer / (1. + mu * mu);
    let tangent_gradient = tangent.component_mul(&friction) / length;
    let mut gap_gradient = -tangent_gradient;
    gap_gradient[0] = 1.;
    let tangent_curvature = ConeMatrix::from_diagonal(&friction.component_mul(&friction))
        - tangent_gradient * tangent_gradient.transpose();
    ConeEvaluation {
        cost: 0.5 * weight * gap * gap,
        gradient: (weight * gap) * gap_gradient,
        hessian: weight
            * (gap_gradient * gap_gradient.transpose() - (gap / length) * tangent_curvature),
    }
}

/// Evaluate a cone block from its contiguous Jacobian rows.
pub(super) fn evaluate_block(
    constraints: &[Constraint],
    jacobian: &[f64],
    acceleration: &[f64],
) -> ConeEvaluation {
    evaluate(
        constraints
            .iter()
            .copied()
            .zip(jacobian.chunks_exact(acceleration.len()))
            .map(|(constraint, row)| {
                (constraint, dot(row, acceleration) - constraint.acceleration)
            }),
    )
}
