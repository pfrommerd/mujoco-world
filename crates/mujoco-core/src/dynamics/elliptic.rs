use nalgebra::{SMatrix, SVector};

use super::{Constraint, ConstraintKind, dot};

pub(super) type ConeVector = SVector<f64, 6>;
pub(super) type ConeMatrix = SMatrix<f64, 6, 6>;

pub(super) struct ConeEvaluation {
    pub cost: f64,
    pub gradient: ConeVector,
    pub hessian: ConeMatrix,
    pub state: crate::ConstraintState,
}

/// Evaluate the convex contact potential in residual coordinates. The normal
/// and friction rows form one block, including all mixed Hessian terms.
pub(super) fn evaluate(mut rows: impl Iterator<Item = (Constraint, f64)>) -> ConeEvaluation {
    let (normal, n) = rows.next().expect("elliptic contact normal");
    let ConstraintKind::EllipticContact { mu, .. } = normal.kind else {
        unreachable!("elliptic contact block must start with its normal");
    };
    let mut dual = ConeVector::zeros();
    let mut friction = ConeVector::zeros();
    let mut gradient = ConeVector::zeros();
    let mut hessian = ConeMatrix::zeros();
    let mut dimension = 1;
    let mut quadratic = 0.5 * normal.inverse_regularizer * n * n;
    gradient[0] = normal.inverse_regularizer * n;
    hessian[(0, 0)] = normal.inverse_regularizer;
    dual[0] = n * mu;
    for (i, (row, residual)) in rows.enumerate() {
        let ConstraintKind::EllipticFriction(coefficient) = row.kind else {
            unreachable!("elliptic contact block has a non-friction row");
        };
        let i = i + 1;
        dimension += 1;
        dual[i] = residual * coefficient;
        friction[i] = coefficient;
        gradient[i] = row.inverse_regularizer * residual;
        hessian[(i, i)] = row.inverse_regularizer;
        quadratic += 0.5 * gradient[i] * residual;
    }
    let normal_dual = dual[0];
    let tangent_norm = super::mujoco_dot(
        &dual.as_slice()[1..dimension],
        &dual.as_slice()[1..dimension],
    )
    .sqrt();
    if normal_dual >= mu * tangent_norm || (tangent_norm <= 0. && normal_dual >= 0.) {
        return ConeEvaluation {
            cost: 0.,
            gradient: ConeVector::zeros(),
            hessian: ConeMatrix::zeros(),
            state: crate::ConstraintState::Satisfied,
        };
    }
    if mu * normal_dual + tangent_norm <= 0. || (tangent_norm <= 0. && normal_dual < 0.) {
        return ConeEvaluation {
            cost: quadratic,
            gradient,
            hessian,
            state: crate::ConstraintState::Quadratic,
        };
    }

    // Match MuJoCo 4.0.1's mj_constraintUpdate_impl dual-cone force and local
    // Hessian arithmetic, including its normalized tangent vector and order.
    let diagonal_scale = normal.inverse_regularizer / (mu * mu * (1. + mu * mu));
    let normal_minus_tangent = normal_dual - mu * tangent_norm;
    let normal_gradient = diagonal_scale * normal_minus_tangent * mu;
    gradient[0] = normal_gradient;
    let mut unit_tangent = ConeVector::zeros();
    for i in 1..dimension {
        unit_tangent[i] = dual[i] / tangent_norm;
        gradient[i] = -normal_gradient * unit_tangent[i] * friction[i];
    }
    let cost = 0.5 * diagonal_scale * normal_minus_tangent * normal_minus_tangent;

    hessian[(0, 0)] = 1.;
    for j in 1..dimension {
        hessian[(0, j)] = -mu * unit_tangent[j];
    }
    let mut scale = mu * (normal_dual / tangent_norm);
    for k in 1..dimension {
        for j in k..dimension {
            hessian[(k, j)] = scale * unit_tangent[j] * unit_tangent[k];
        }
    }
    scale = mu * mu - scale;
    for j in 1..dimension {
        hessian[(j, j)] += scale;
    }
    for k in 0..dimension {
        scale = diagonal_scale * if k == 0 { mu } else { friction[k] };
        for j in k..dimension {
            hessian[(k, j)] *= scale * if j == 0 { mu } else { friction[j] };
        }
    }
    for k in 0..dimension {
        for j in k + 1..dimension {
            hessian[(j, k)] = hessian[(k, j)];
        }
    }
    ConeEvaluation {
        cost,
        gradient,
        hessian,
        state: crate::ConstraintState::Cone,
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
