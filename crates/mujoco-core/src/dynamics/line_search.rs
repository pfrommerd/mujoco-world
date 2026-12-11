use std::cell::Cell;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(test)]
static LINE_ACCUMULATOR_CALLS: AtomicUsize = AtomicUsize::new(0);

use super::{Constraint, ConstraintKind};

#[derive(Clone, Copy)]
struct Point {
    alpha: f64,
    change: f64,
    slope: f64,
    curvature: f64,
}

impl Point {
    fn newton(self) -> f64 {
        self.alpha - self.slope / self.curvature
    }
}

fn bracket_improves(bracket_slope: f64, candidate_slope: f64) -> bool {
    (bracket_slope < 0. && candidate_slope < 0. && bracket_slope < candidate_slope)
        || (bracket_slope > 0. && candidate_slope > 0. && bracket_slope > candidate_slope)
}

/// Newton line search for the convex constraint objective.
pub(super) fn search(
    rows: &[(Constraint, f64, f64)],
    smooth_slope: f64,
    smooth_curvature: f64,
    tolerance: f64,
    iterations: u32,
) -> (f64, f64, f64, usize) {
    // PrimalPrepare packs MuJoCo's rows into three contiguous groups before
    // PrimalEval: equalities, friction-loss rows, then limits and contacts.
    // Rust assembles constraints in model traversal order, so reproduce that
    // packing here to preserve upstream's floating-point accumulation order.
    let ordered_rows = upstream_row_order(rows);
    let rows = ordered_rows.as_slice();
    let evaluations = Cell::new(0_u64);
    let iterations = u64::from(iterations);
    #[cfg(test)]
    if std::env::var_os("MUJOCO_PARITY_TRACE_LS_ROWS").is_some() {
        for (index, &(constraint, start, direction)) in rows.iter().enumerate() {
            println!(
                "PARITY_DETAIL_RUST_LINE_ROW\t{index}\t{:?}\t{:.17e}\t{:.17e}\t{:.17e}",
                constraint.kind, start, direction, constraint.inverse_regularizer
            );
        }
    }
    let evaluate = |alpha| {
        evaluations.set(evaluations.get() + 1);
        let point = evaluate_point(rows, smooth_slope, smooth_curvature, alpha);
        #[cfg(test)]
        if std::env::var_os("MUJOCO_PARITY_TRACE_NEWTON").is_some() {
            println!(
                "PARITY_DETAIL_RUST_LINE_POINT\tevaluation={}\talpha={:.17e}\tcost={:.17e}\tslope={:.17e}\tcurvature={:.17e}",
                evaluations.get(),
                point.alpha,
                point.change,
                point.slope,
                point.curvature
            );
        }
        point
    };
    let finish = |alpha: f64, improvement: f64, slope: f64| {
        #[cfg(test)]
        if std::env::var_os("MUJOCO_PARITY_TRACE_NEWTON").is_some() {
            println!(
                "PARITY_DETAIL_RUST_LINE_SEARCH\tevaluations={}\talpha={alpha:.17e}\timprovement={improvement:.17e}\tslope={slope:.17e}",
                evaluations.get()
            );
        }
        (alpha, improvement, slope, evaluations.get() as usize)
    };
    let zero = evaluate(0.);
    let mut first = evaluate(zero.newton());
    if first.slope.abs() < tolerance && (first.alpha == 0. || first.change < 0.) {
        return finish(first.alpha, -first.change, first.slope);
    }

    let direction = if first.slope < 0. { 1. } else { -1. };
    let mut second = zero;
    while first.slope * direction <= -tolerance && evaluations.get() < iterations {
        second = first;
        first = evaluate(first.newton());
        if first.slope.abs() < tolerance && first.change < 0. {
            return finish(first.alpha, -first.change, first.slope);
        }
    }
    if evaluations.get() >= iterations {
        return finish(first.alpha, -first.change, first.slope);
    }

    let mut second_next = first;
    let mut first_next = evaluate(first.newton());
    while evaluations.get() < iterations {
        let midpoint = evaluate(0.5 * (first.alpha + second.alpha));
        let points = [first_next, second_next, midpoint];
        if let Some(point) = points
            .iter()
            .filter(|point| point.slope.abs() < tolerance)
            .min_by(|a, b| a.change.total_cmp(&b.change))
        {
            return finish(point.alpha, -point.change, point.slope);
        }
        let mut updated = false;
        for (bracket, next) in [
            (&mut first, &mut first_next),
            (&mut second, &mut second_next),
        ] {
            let previous = bracket.slope;
            for point in points {
                // Match updateBracket's ordered sign comparisons. Multiplying
                // the slopes can underflow to zero for small derivatives and
                // incorrectly leave the bracket unchanged.
                if bracket_improves(bracket.slope, point.slope) {
                    *bracket = point;
                }
            }
            if bracket.slope != previous {
                *next = evaluate(bracket.newton());
                updated = true;
            }
        }
        if !updated {
            return finish(midpoint.alpha, -midpoint.change, midpoint.slope);
        }
    }
    let best = if first.change <= second.change {
        first
    } else {
        second
    };
    if best.change < 0. {
        finish(best.alpha, -best.change, best.slope)
    } else {
        finish(0., 0., 0.)
    }
}

fn upstream_row_order(rows: &[(Constraint, f64, f64)]) -> Vec<(Constraint, f64, f64)> {
    let mut ordered_rows = Vec::with_capacity(rows.len());
    ordered_rows.extend(
        rows.iter()
            .copied()
            .filter(|(constraint, _, _)| matches!(constraint.kind, ConstraintKind::Equality)),
    );
    ordered_rows.extend(
        rows.iter().copied().filter(|(constraint, _, _)| {
            matches!(constraint.kind, ConstraintKind::FrictionLoss(_))
        }),
    );
    ordered_rows.extend(rows.iter().copied().filter(|(constraint, _, _)| {
        !matches!(
            constraint.kind,
            ConstraintKind::Equality | ConstraintKind::FrictionLoss(_)
        )
    }));
    ordered_rows
}

fn evaluate_point(
    rows: &[(Constraint, f64, f64)],
    smooth_slope: f64,
    smooth_curvature: f64,
    alpha: f64,
) -> Point {
    let mut change = 0.;
    let mut derivative = [0.; 2];
    // Match PrimalEval: accumulate the smooth and scalar constraint
    // quadratics in coefficient form, then evaluate their sum once.
    let mut quadratic = [0., smooth_slope, 0.5 * smooth_curvature];

    let mut index = 0;
    while index < rows.len() {
        let (constraint, start, direction) = rows[index];
        let dimension = constraint.block_len();
        if dimension > 1 {
            let block = &rows[index..index + dimension];
            let (cost, slope, curvature) = elliptic_line_point(block, alpha);
            change += cost;
            derivative[0] += slope;
            derivative[1] += curvature;
            trace_line_accumulator(index, alpha, change, derivative, quadratic);
            index += dimension;
            continue;
        }
        index += 1;
        let residual = start + alpha * direction;
        let weight = constraint.inverse_regularizer;
        if let ConstraintKind::FrictionLoss(limit) = constraint.kind {
            // Match MuJoCo's piecewise Huber difference. In particular, retain
            // its absolute-cost subtraction when the step crosses a zone:
            // changing this algebra changes the final bits of Newton's alpha.
            // MuJoCo stores the regularizer R separately and forms the Huber
            // bound as R * frictionloss. Reusing that value preserves both
            // the intended scaling and the upstream operation order.
            let bound = constraint.regularizer * limit;
            let start_zone = if -bound < start && start < bound {
                0
            } else if start <= -bound {
                -1
            } else {
                1
            };
            let current_zone = if -bound < residual && residual < bound {
                0
            } else if residual <= -bound {
                -1
            } else {
                1
            };
            let cost_at = |value: f64| {
                if -bound < value && value < bound {
                    0.5 * weight * value * value
                } else if value <= -bound {
                    limit * (-0.5 * bound - value)
                } else {
                    limit * (-0.5 * bound + value)
                }
            };
            change += match (start_zone, current_zone) {
                (0, 0) => 0.5 * weight * (residual - start) * (residual + start),
                (-1, -1) => limit * (start - residual),
                (1, 1) => limit * (residual - start),
                _ => cost_at(residual) - cost_at(start),
            };
            if -bound < residual && residual < bound {
                derivative[0] += weight * residual * direction;
                derivative[1] += weight * direction * direction;
            } else if residual <= -bound {
                derivative[0] += -limit * direction;
            } else {
                derivative[0] += limit * direction;
            }
            trace_line_accumulator(index - 1, alpha, change, derivative, quadratic);
            continue;
        }
        let weighted_start = weight * start;
        let mut constant = start * weighted_start;
        let linear = direction * weighted_start;
        let mut quadratic_term = direction * weight * direction;
        constant *= 0.5;
        quadratic_term *= 0.5;
        let start_cost = if start < 0. { constant } else { 0. };
        if matches!(constraint.kind, ConstraintKind::Equality) {
            quadratic[1] += linear;
            quadratic[2] += quadratic_term;
        } else if residual < 0. {
            quadratic[0] += constant - start_cost;
            quadratic[1] += linear;
            quadratic[2] += quadratic_term;
        } else {
            change -= start_cost;
        }
        trace_line_accumulator(index - 1, alpha, change, derivative, quadratic);
    }
    change += alpha * alpha * quadratic[2] + alpha * quadratic[1] + quadratic[0];
    derivative[0] += 2. * alpha * quadratic[2] + quadratic[1];
    derivative[1] += 2. * quadratic[2];
    Point {
        alpha,
        change,
        slope: derivative[0],
        // MuJoCo only substitutes mjMINVAL when the curvature is non-positive.
        // A positive subnormal-scale curvature is kept as-is by PrimalEval.
        curvature: if derivative[1] <= 0.0 {
            1e-15
        } else {
            derivative[1]
        },
    }
}

#[cfg(test)]
fn trace_line_accumulator(
    row: usize,
    alpha: f64,
    change: f64,
    derivative: [f64; 2],
    quadratic: [f64; 3],
) {
    if alpha == 0. && row == 0 && std::env::var_os("MUJOCO_PARITY_TRACE_LS_ACCUM").is_some() {
        println!(
            "PARITY_RUST_LINE_ACCUM\tcall={}\t{row}\t{change:.17e}\t{:.17e}\t{:.17e}\t{:.17e}\t{:.17e}\t{:.17e}",
            LINE_ACCUMULATOR_CALLS.fetch_add(1, Ordering::Relaxed),
            derivative[0],
            derivative[1],
            quadratic[0],
            quadratic[1],
            quadratic[2]
        );
    }
}

#[cfg(not(test))]
fn trace_line_accumulator(
    _row: usize,
    _alpha: f64,
    _change: f64,
    _derivative: [f64; 2],
    _quadratic: [f64; 3],
) {
}

// Keep the cone line search's operation order and rationalized cost delta in
// sync with MuJoCo's PrimalPrepare/PrimalEval. Evaluating two absolute cone
// costs and subtracting them loses precision when the Newton step is small
// relative to the contact potential.
fn elliptic_line_point(rows: &[(Constraint, f64, f64)], alpha: f64) -> (f64, f64, f64) {
    let (normal_constraint, start_normal, direction_normal) = rows[0];
    let ConstraintKind::EllipticContact { mu, .. } = normal_constraint.kind else {
        unreachable!("elliptic contact block must start with its normal");
    };
    let mut quadratic = [0., 0., 0.];
    let mut tangent_start = [0.; 5];
    let mut tangent_direction = [0.; 5];
    for (axis, &(row, start, direction)) in rows.iter().enumerate() {
        let weighted_start = row.inverse_regularizer * start;
        quadratic[0] += start * weighted_start;
        quadratic[1] += direction * weighted_start;
        quadratic[2] += direction * row.inverse_regularizer * direction;
        if axis > 0 {
            let ConstraintKind::EllipticFriction(friction) = row.kind else {
                unreachable!("elliptic contact tangent row must be friction");
            };
            tangent_start[axis - 1] = start * friction;
            tangent_direction[axis - 1] = direction * friction;
        }
    }
    quadratic[0] *= 0.5;
    quadratic[2] *= 0.5;

    let mut tangent_start_squared = 0.;
    let mut tangent_squared = 0.;
    let mut tangent_velocity_dot = 0.;
    let mut tangent_squared_delta = 0.;
    let mut tangent_at_alpha = [0.; 5];
    for axis in 0..rows.len() - 1 {
        let start = tangent_start[axis];
        let direction = tangent_direction[axis];
        let current = start + alpha * direction;
        tangent_at_alpha[axis] = current;
        tangent_start_squared += start * start;
        tangent_squared += current * current;
        tangent_velocity_dot += current * direction;
        tangent_squared_delta += alpha * direction * (start + current);
    }
    let start_tangent = tangent_start_squared.sqrt();
    let tangent = tangent_squared.sqrt();
    let normal_start_scaled = start_normal * mu;
    let normal_direction_scaled = direction_normal * mu;
    let normal = normal_start_scaled + alpha * normal_direction_scaled;
    let d_m = normal_constraint.inverse_regularizer / (mu * mu * (1. + mu * mu));

    let zone = |normal: f64, tangent: f64| {
        if tangent <= 0. {
            if normal < 0. { 2 } else { 1 }
        } else if normal >= mu * tangent {
            1
        } else if mu * normal + tangent <= 0. {
            2
        } else {
            3
        }
    };
    let start_zone = zone(normal_start_scaled, start_tangent);
    let current_zone = zone(normal, tangent);
    let cost = match (start_zone, current_zone) {
        (1, 1) => 0.,
        (2, 2) => alpha * alpha * quadratic[2] + alpha * quadratic[1],
        (3, 3) => {
            let tangent_delta = tangent_squared_delta / (tangent + start_tangent);
            let residual_delta = alpha * normal_direction_scaled - mu * tangent_delta;
            let residual_start = normal_start_scaled - mu * start_tangent;
            0.5 * d_m * residual_delta * (2. * residual_start + residual_delta)
        }
        (3, 2) => {
            let delta = alpha * (alpha * quadratic[2] + quadratic[1]);
            let boundary = mu * normal_start_scaled + start_tangent;
            delta + 0.5 * d_m * boundary * boundary
        }
        (2, 3) => {
            let delta = alpha * (alpha * quadratic[2] + quadratic[1]);
            let boundary = mu * normal + tangent;
            delta - 0.5 * d_m * boundary * boundary
        }
        (1, 2) => alpha * alpha * quadratic[2] + alpha * quadratic[1] + quadratic[0],
        (1, 3) => {
            let residual = normal - mu * tangent;
            0.5 * d_m * residual * residual
        }
        (3, 1) => {
            let residual = normal_start_scaled - mu * start_tangent;
            -0.5 * d_m * residual * residual
        }
        (2, 1) => -quadratic[0],
        _ => 0.,
    };

    let (slope, curvature) = if tangent_squared <= 0. {
        if normal < 0. {
            (2. * alpha * quadratic[2] + quadratic[1], 2. * quadratic[2])
        } else {
            (0., 0.)
        }
    } else if normal >= mu * tangent || mu * normal + tangent <= 0. {
        if normal >= mu * tangent {
            (0., 0.)
        } else {
            (2. * alpha * quadratic[2] + quadratic[1], 2. * quadratic[2])
        }
    } else {
        let mut tangent_unit = [0.; 5];
        for axis in 0..rows.len() - 1 {
            tangent_unit[axis] = tangent_at_alpha[axis] / tangent;
        }
        let tangent_velocity = tangent_velocity_dot / tangent;
        let mut determinant = 0.;
        for j in 0..rows.len() - 1 {
            for k in j + 1..rows.len() - 1 {
                let cross =
                    tangent_unit[j] * tangent_direction[k] - tangent_unit[k] * tangent_direction[j];
                determinant += cross * cross;
            }
        }
        let normal_velocity = normal_direction_scaled;
        let residual_velocity = normal_velocity - mu * tangent_velocity;
        (
            d_m * (normal - mu * tangent) * residual_velocity,
            d_m * (residual_velocity * residual_velocity
                + (normal / tangent - mu) * (-mu * determinant)),
        )
    };
    (cost, slope, curvature)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::elliptic;

    fn row(kind: ConstraintKind, weight: f64) -> Constraint {
        Constraint {
            acceleration: 0.,
            inverse_regularizer: weight,
            regularizer: 1. / weight,
            reference_scale: 1.,
            position_gain: 0.,
            velocity_gain: 0.,
            surface_velocity: 0.,
            spatial_bias: None,
            approximate_weight: None,
            adhesion_reference: 0.,
            position: 0.,
            velocity: 0.,
            reference_velocity: 0.,
            impedance: 0.,
            source: crate::ConstraintSource::Internal,
            #[cfg(test)]
            contact_id: None,
            kind,
            structural_trees: [0, 0],
        }
    }

    #[test]
    fn line_search_rows_follow_upstream_constraint_groups() {
        let input = [
            (row(ConstraintKind::Limit, 1.), 0., 0.),
            (row(ConstraintKind::FrictionLoss(1.), 1.), 0., 0.),
            (row(ConstraintKind::Equality, 1.), 0., 0.),
            (row(ConstraintKind::FrictionlessContact, 1.), 0., 0.),
            (row(ConstraintKind::FrictionLoss(2.), 1.), 0., 0.),
            (row(ConstraintKind::Equality, 2.), 0., 0.),
        ];
        let ordered = upstream_row_order(&input);
        let groups = ordered
            .iter()
            .map(|(constraint, _, _)| match constraint.kind {
                ConstraintKind::Equality => 0,
                ConstraintKind::FrictionLoss(_) => 1,
                _ => 2,
            })
            .collect::<Vec<_>>();
        assert_eq!(groups, [0, 0, 1, 1, 2, 2]);
        assert!(matches!(ordered[4].0.kind, ConstraintKind::Limit));
        assert!(matches!(
            ordered[5].0.kind,
            ConstraintKind::FrictionlessContact
        ));
    }

    #[test]
    fn bracket_update_sign_check_does_not_underflow() {
        let cases = [(-1e-200, -5e-201), (1e-200, 5e-201)];
        for (bracket, candidate) in cases {
            assert_eq!(bracket * candidate, 0.);
            assert!(bracket_improves(bracket, candidate));
        }
    }

    #[test]
    fn stable_elliptic_line_cost_and_derivatives_match_cone_potential() {
        let mu = 0.5;
        let rows = [
            (
                row(ConstraintKind::EllipticContact { dimension: 3, mu }, 100.),
                0.2,
                0.1,
            ),
            (row(ConstraintKind::EllipticFriction(0.5), 25.), 0.8, -0.2),
            (row(ConstraintKind::EllipticFriction(0.25), 25.), -0.4, 0.15),
        ];
        for alpha in [-0.5, 0., 0.25, 1., 2.] {
            let (cost, slope, curvature) = elliptic_line_point(&rows, alpha);
            let initial = elliptic::evaluate(rows.iter().map(|&(row, start, _)| (row, start)));
            let current = elliptic::evaluate(
                rows.iter()
                    .map(|&(row, start, direction)| (row, start + alpha * direction)),
            );
            let mut direction = elliptic::ConeVector::zeros();
            for (axis, row) in rows.iter().enumerate() {
                direction[axis] = row.2;
            }
            let expected_slope = current.gradient.dot(&direction);
            let expected_curvature = direction.dot(&(current.hessian * direction));
            assert!((cost - (current.cost - initial.cost)).abs() < 1e-12);
            assert!((slope - expected_slope).abs() < 1e-12);
            assert!((curvature - expected_curvature).abs() < 1e-12);
        }
    }

    #[test]
    fn friction_loss_line_search_matches_upstream_huber_zones() {
        let constraint = row(ConstraintKind::FrictionLoss(1.), 2.);
        let cases: [(f64, f64, f64, f64, f64, f64); 3] = [
            (0.25, 0.1, 1., 0.06, 0.07, 0.02),
            (0.4, 0.2, 1., 0.19, 0.2, 0.),
            (-0.8, -0.1, 1., 0.1, 0.1, 0.),
        ];
        for (start, direction, alpha, expected_cost, expected_slope, expected_curvature) in cases {
            let point = evaluate_point(&[(constraint, start, direction)], 0., 0., alpha);
            assert!((point.change - expected_cost).abs() < 1e-15);
            assert!((point.slope - expected_slope).abs() < 1e-15);
            assert!((point.curvature - expected_curvature.max(1e-15)).abs() < 1e-15);
        }
    }

    #[test]
    fn friction_loss_boundary_uses_stored_regularizer() {
        let mut constraint = row(ConstraintKind::FrictionLoss(1.), 10.);
        // The upstream data stores R and D separately. Choose neighboring
        // representable values so reconstructing R as 1 / D moves the zone
        // boundary by one ULP.
        constraint.regularizer = 0.1_f64.next_down();
        let point = evaluate_point(&[(constraint, constraint.regularizer, 1.)], 0., 0., 0.);
        assert_eq!(point.slope, 1.);
        assert_eq!(point.curvature, 1e-15);
    }

    #[test]
    fn positive_sub_minimum_line_curvature_matches_upstream() {
        let curvature = 5e-16;
        let point = evaluate_point(&[], 0., curvature, 0.);
        assert_eq!(point.curvature, curvature);
    }

    #[test]
    fn stable_elliptic_line_point_matches_cone_potential_across_zones() {
        let mut seed = 0x9e37_79b9_u64;
        let mut sample = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 11) as f64 / (1_u64 << 53) as f64) * 4. - 2.
        };
        for _ in 0..1000 {
            let mu = 0.05 + sample().abs() * 0.7;
            let first_friction = 0.1 + sample().abs();
            let second_friction = 0.1 + sample().abs();
            let normal_weight = 1. + sample().abs() * 100.;
            let rows = [
                (
                    row(
                        ConstraintKind::EllipticContact { dimension: 3, mu },
                        normal_weight,
                    ),
                    sample(),
                    sample(),
                ),
                (
                    row(
                        ConstraintKind::EllipticFriction(first_friction),
                        normal_weight * first_friction.powi(2) / mu.powi(2),
                    ),
                    sample(),
                    sample(),
                ),
                (
                    row(
                        ConstraintKind::EllipticFriction(second_friction),
                        normal_weight * second_friction.powi(2) / mu.powi(2),
                    ),
                    sample(),
                    sample(),
                ),
            ];
            let alpha = sample();
            let (cost, slope, curvature) = elliptic_line_point(&rows, alpha);
            let initial = elliptic::evaluate(rows.iter().map(|&(row, start, _)| (row, start)));
            let current = elliptic::evaluate(
                rows.iter()
                    .map(|&(row, start, direction)| (row, start + alpha * direction)),
            );
            let mut direction = elliptic::ConeVector::zeros();
            for (axis, row) in rows.iter().enumerate() {
                direction[axis] = row.2;
            }
            let expected_cost = current.cost - initial.cost;
            let expected_slope = current.gradient.dot(&direction);
            let expected_curvature = direction.dot(&(current.hessian * direction));
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.);
            assert!(close(cost, expected_cost), "cost {cost} != {expected_cost}");
            assert!(
                close(slope, expected_slope),
                "slope {slope} != {expected_slope}"
            );
            assert!(
                close(curvature, expected_curvature),
                "curvature {curvature} != {expected_curvature}"
            );
        }
    }
}
