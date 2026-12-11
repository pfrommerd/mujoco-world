use std::cell::Cell;

use super::{Constraint, ConstraintKind, elliptic};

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

/// Newton line search for the convex constraint objective.
pub(super) fn search(
    rows: &[(Constraint, f64, f64)],
    smooth_slope: f64,
    smooth_curvature: f64,
    tolerance: f64,
    iterations: u32,
) -> (f64, f64) {
    let evaluations = Cell::new(0_u64);
    let iterations = u64::from(iterations);
    let evaluate = |alpha| {
        evaluations.set(evaluations.get() + 1);
        evaluate_point(rows, smooth_slope, smooth_curvature, alpha)
    };
    let zero = evaluate(0.);
    let mut first = evaluate(zero.newton());
    if first.slope.abs() < tolerance && (first.alpha == 0. || first.change < 0.) {
        return (first.alpha, -first.change);
    }

    let direction = if first.slope < 0. { 1. } else { -1. };
    let mut second = zero;
    while first.slope * direction <= -tolerance && evaluations.get() < iterations {
        second = first;
        first = evaluate(first.newton());
        if first.slope.abs() < tolerance && first.change < 0. {
            return (first.alpha, -first.change);
        }
    }
    if evaluations.get() >= iterations {
        return (first.alpha, -first.change);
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
            return (point.alpha, -point.change);
        }
        let mut updated = false;
        for (bracket, next) in [
            (&mut first, &mut first_next),
            (&mut second, &mut second_next),
        ] {
            let previous = bracket.slope;
            for point in points {
                if point.slope * bracket.slope > 0. && point.slope.abs() < bracket.slope.abs() {
                    *bracket = point;
                }
            }
            if bracket.slope != previous {
                *next = evaluate(bracket.newton());
                updated = true;
            }
        }
        if !updated {
            return (midpoint.alpha, -midpoint.change);
        }
    }
    let best = if first.change <= second.change {
        first
    } else {
        second
    };
    if best.change < 0. {
        (best.alpha, -best.change)
    } else {
        (0., 0.)
    }
}

fn evaluate_point(
    rows: &[(Constraint, f64, f64)],
    smooth_slope: f64,
    smooth_curvature: f64,
    alpha: f64,
) -> Point {
    let mut slope = smooth_slope;
    let mut curvature = smooth_curvature;
    let mut change = 0.;
    let mut nonlinear_slope = 0.;
    let mut nonlinear_curvature = 0.;

    let mut index = 0;
    while index < rows.len() {
        let (constraint, start, direction) = rows[index];
        let dimension = constraint.block_len();
        if dimension > 1 {
            let block = &rows[index..index + dimension];
            let initial = elliptic::evaluate(block.iter().map(|&(row, start, _)| (row, start)));
            let current = elliptic::evaluate(
                block
                    .iter()
                    .map(|&(row, start, direction)| (row, start + alpha * direction)),
            );
            let mut direction = elliptic::ConeVector::zeros();
            for (entry, &(_, _, slope)) in direction.iter_mut().zip(block) {
                *entry = slope;
            }
            change += current.cost - initial.cost;
            nonlinear_slope += current.gradient.dot(&direction);
            nonlinear_curvature += direction.dot(&(current.hessian * direction));
            index += dimension;
            continue;
        }
        index += 1;
        let residual = start + alpha * direction;
        let weight = constraint.inverse_regularizer;
        if let ConstraintKind::FrictionLoss(limit) = constraint.kind {
            // The friction cost is quadratic within the friction bound and linear outside.
            let bound = limit / weight;
            let old = start.abs().min(bound);
            let new = residual.abs().min(bound);
            change += 0.5 * weight * (new - old) * (new + old)
                + limit * ((residual.abs() - bound).max(0.) - (start.abs() - bound).max(0.));
            let (gradient, hessian) = constraint.derivatives(residual);
            nonlinear_slope += direction * gradient;
            nonlinear_curvature += direction * direction * hessian;
            continue;
        }
        let equality = matches!(constraint.kind, ConstraintKind::Equality);
        let active = equality || residual < 0.;
        let was_active = equality || start < 0.;
        if active {
            slope += weight * start * direction;
            curvature += weight * direction * direction;
        }
        if was_active != active {
            let offset = 0.5 * weight * start * start;
            change += if active { offset } else { -offset };
        }
    }
    Point {
        alpha,
        change: change + alpha * (slope + 0.5 * alpha * curvature),
        slope: nonlinear_slope + slope + alpha * curvature,
        curvature: (curvature + nonlinear_curvature).max(1e-15),
    }
}
