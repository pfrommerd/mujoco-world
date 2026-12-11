use nalgebra::{SMatrix, SVector};

use super::{Data, Model, snh::gram_determinant};
use crate::mjb::FlexStretch;

const EPSILON: f64 = 1e-15;

impl Data {
    pub(in crate::dynamics) fn advance_flex_plasticity(
        &mut self,
        model: &Model,
        velocity: Option<&[f64]>,
    ) {
        for (id, flex) in model.flexes.iter().enumerate() {
            let Some(start) = flex.elasticity.plastic_address else {
                continue;
            };
            if !self.updates_flex_plasticity(id) {
                continue;
            }
            if let Some(grid) = &flex.grid {
                self.advance_grid_plasticity(
                    model,
                    grid,
                    start,
                    flex.elasticity.yield_strain[0],
                    velocity,
                );
                continue;
            }
            let velocity = velocity.unwrap_or(&self.qvel);
            // MuJoCo predicts the end-of-step vertices using the position-stage
            // Jacobian. This differs from full kinematics for rotating bodies.
            let points: Vec<_> = self.flex_positions[flex.info.vertices.clone()]
                .iter()
                .enumerate()
                .map(|(index, &point)| {
                    point
                        + model.timestep
                            * self.flex_vertex_velocity(model, flex, index, point, velocity)
                })
                .collect();
            let end_stretch = start + flex.plastic_stretch_size();
            let (stretch_state, bend_state) =
                self.plastic[start..start + flex.plastic_size()].split_at_mut(end_stretch - start);
            if !stretch_state.is_empty() {
                let stretch = flex.elasticity.stretch.as_ref().unwrap();
                let edge_squared = flex
                    .info
                    .edges
                    .iter()
                    .map(|&[a, b]| (points[b] - points[a]).norm_squared())
                    .collect::<Vec<_>>();
                if flex.info.dimension == 2 {
                    update_stretch::<3>(
                        stretch,
                        &edge_squared,
                        stretch_state,
                        flex.elasticity.yield_strain[0],
                    );
                } else {
                    update_stretch::<6>(
                        stretch,
                        &edge_squared,
                        stretch_state,
                        flex.elasticity.yield_strain[0],
                    );
                }
            }
            if !bend_state.is_empty() {
                let curvature_yield =
                    2. * flex.elasticity.yield_strain[1] / flex.elasticity.shell_thickness;
                for ((&[a, b], hinge), plastic) in flex
                    .info
                    .edges
                    .iter()
                    .zip(&flex.elasticity.bending)
                    .zip(bend_state)
                {
                    let [Some(c), Some(d)] = hinge.opposite else {
                        continue;
                    };
                    let b23 = hinge.coefficients[11];
                    let rest = hinge.rest_length;
                    if b23 <= EPSILON || rest <= EPSILON {
                        continue;
                    }
                    let [ab, ac, ad] = [b, c, d].map(|v| points[v] - points[a]);
                    let [normal_a, normal_b] = [ad.cross(&ab), ab.cross(&ac)];
                    let (area_a, area_b) = (normal_a.norm(), normal_b.norm());
                    if area_a * area_b <= EPSILON {
                        continue;
                    }
                    let angle = (ad.dot(&normal_b) * rest).atan2(normal_b.dot(&normal_a));
                    let reference = hinge.coefficients[16];
                    let rest_angle = (-(reference + *plastic) * rest).atan2(b23);
                    let yield_angle = 0.5 * (area_a + area_b) * curvature_yield / rest;
                    let error = angle - rest_angle;
                    if error.abs() > yield_angle {
                        let next =
                            (angle - error.clamp(-yield_angle, yield_angle)).clamp(-1.3, 1.3);
                        *plastic = -(b23 / rest) * next.tan() - reference;
                    }
                }
            }
        }
    }
}

fn update_stretch<const N: usize>(
    stretch: &FlexStretch,
    squared: &[f64],
    state: &mut [f64],
    threshold: f64,
) {
    for (element, plastic) in stretch.elements.iter().zip(state.chunks_exact_mut(N)) {
        let g = SVector::<f64, N>::from_fn(|i, _| stretch.rest_lengths[element.edges[i]].powi(2));
        let elastic =
            SVector::<f64, N>::from_fn(|i, _| squared[element.edges[i]] - g[i] - plastic[i]);
        let mut metric = SMatrix::<f64, N, N>::zeros();
        let mut coefficients = element.stiffness.iter();
        for i in 0..N {
            for j in i..N {
                let coefficient = *coefficients.next().unwrap();
                metric[(i, j)] = coefficient;
                metric[(j, i)] = coefficient;
            }
        }
        let tension = metric * elastic;
        let hydrostatic = metric * g;
        let bulk = g.dot(&hydrostatic);
        if bulk.abs() <= EPSILON {
            continue;
        }
        let alpha = g.dot(&tension) / bulk;
        let strain_dev = elastic - alpha * g;
        let tension_dev = tension - alpha * hydrostatic;

        // Evaluate the metric trace in the rest-edge basis.
        let mut trace = (0..N).map(|e| g[e] * g[e] * metric[(e, e)]).sum::<f64>();
        let faces: &[[usize; 3]] = if N == 3 {
            &[[0, 1, 2]]
        } else {
            &[[0, 1, 2], [0, 4, 5], [1, 3, 5], [2, 3, 4]]
        };
        for &[a, b, c] in faces {
            trace += 0.5
                * ((g[a] + g[b] - g[c]).powi(2) * metric[(a, b)]
                    + (g[a] + g[c] - g[b]).powi(2) * metric[(a, c)]
                    + (g[b] + g[c] - g[a]).powi(2) * metric[(b, c)]);
        }
        if N == 6 {
            let s = [g[0] + g[3], g[1] + g[4], g[2] + g[5]];
            trace += 0.5
                * ((s[1] - s[2]).powi(2) * metric[(0, 3)]
                    + (s[2] - s[0]).powi(2) * metric[(1, 4)]
                    + (s[0] - s[1]).powi(2) * metric[(2, 5)]);
        }
        let dimension = if N == 3 { 2. } else { 3. };
        let shear = (trace - bulk / dimension) / (N - 1) as f64;
        if shear <= EPSILON {
            continue;
        }
        let dilation = if N == 3 { alpha.max(0.) } else { 0. };
        let dev_norm_sq = (strain_dev.dot(&tension_dev) / (4. * shear)).max(0.);
        let equivalent_strain = (2. * dev_norm_sq / 3. + dilation * dilation).sqrt();
        if equivalent_strain <= threshold {
            continue;
        }
        let scale = 1. - threshold / equivalent_strain;
        let mut updated =
            SVector::<f64, N>::from_column_slice(plastic) + scale * (strain_dev + dilation * g);
        if N == 6 {
            updated -= g * (hydrostatic.dot(&updated) / bulk);
            let (rest_det, _) = gram_determinant(g.as_slice());
            let (plastic_det, gradient) = gram_determinant(updated.as_slice());
            let linear = gradient
                .iter()
                .zip(g.iter())
                .map(|(a, b)| a * b)
                .sum::<f64>();
            let mut volume_scale = 1.;
            if rest_det > EPSILON {
                let square = (-linear / (3. * rest_det)).max(0.);
                if square > EPSILON {
                    let root = square.sqrt();
                    let ratio = (rest_det - plastic_det) / (2. * rest_det * root * square);
                    volume_scale = if ratio >= 1. {
                        let weight = (ratio + (ratio * ratio - 1.).max(0.).sqrt()).cbrt();
                        root * (weight + weight.recip())
                    } else {
                        2. * root * (ratio.max(-1.).acos() / 3.).cos()
                    };
                }
            }
            updated += (volume_scale - 1.) * g;
        }
        for i in 0..N {
            plastic[i] = updated[i].max(-0.99 * g[i]);
        }
    }
}
