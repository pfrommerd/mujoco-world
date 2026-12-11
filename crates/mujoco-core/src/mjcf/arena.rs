//! Static sparse-flex workspace sizing for compiled models.

use super::{JacobianMode, Model};
use std::collections::BTreeSet;

impl Model {
    pub(crate) fn check_rne_workspace(&self, outer_stack: usize) -> Result<(), String> {
        // mj_rne marks a stack frame and allocates two spatial vectors per body.
        let required = outer_stack + 24 + 2 * 6 * size_of::<f64>() * self.bodies.len();
        if let Some(arena) = self.arena_memory
            && (arena & !7) < required
        {
            return Err(format!(
                "MuJoCo arena is too small for RNE ({arena} bytes, needs {required})"
            ));
        }
        Ok(())
    }

    pub(super) fn flex_arena_estimate(&self, rows: u128) -> [u128; 4] {
        if self.flexes.is_empty()
            || matches!(self.jacobian_mode, JacobianMode::Dense)
            || matches!(self.jacobian_mode, JacobianMode::Auto) && self.nv < 60
        {
            return [0; 4];
        }
        let mut body_slots = vec![None; self.bodies.len()];
        let mut colliding = vec![false; self.bodies.len()];
        let mut has_isolated = false;
        for (id, flex) in self
            .flexes
            .iter()
            .enumerate()
            .filter(|(_, flex)| !flex.is_rigid())
        {
            let [kind, affinity] = flex.contact.masks;
            let collides = (kind & affinity != 0 && flex.contact.self_collision != 0)
                || self.flexes.iter().enumerate().any(|(other_id, other)| {
                    id != other_id && other.contact.overlaps([kind, affinity])
                });
            has_isolated |= !collides;
            let points = flex
                .grid
                .as_ref()
                .map_or(flex.vertices.as_slice(), |grid| &grid.nodes);
            for &(body, _) in points {
                let weld = self.bodies[body].weld;
                if weld != 0 && !self.bodies[weld].joints.is_empty() {
                    body_slots[weld] = Some(0);
                    colliding[weld] |= collides;
                }
            }
        }

        let mut widths = Vec::new();
        let mut colliding_dofs = 0;
        for (body, slot) in body_slots.iter_mut().enumerate() {
            if slot.is_some() {
                *slot = Some(widths.len());
                let dofs = self.joints[self.bodies[body].joints.clone()]
                    .iter()
                    .map(|joint| joint.dofs().len() as u128)
                    .sum();
                widths.push(dofs);
                if colliding[body] {
                    colliding_dofs += dofs;
                }
            }
        }
        let flex_dofs: u128 = widths.iter().sum();
        if flex_dofs == 0 || !has_isolated && flex_dofs <= rows {
            return [0; 4];
        }

        let mut upper = vec![BTreeSet::new(); widths.len()];
        for flex in self.flexes.iter().filter(|flex| !flex.is_rigid()) {
            let points = flex
                .grid
                .as_ref()
                .map_or(flex.vertices.as_slice(), |grid| &grid.nodes);
            let slots: Vec<_> = points
                .iter()
                .map(|&(body, _)| body_slots[self.bodies[body].weld])
                .collect();
            let mut clique = |vertices: &[usize]| {
                for (i, &a) in vertices.iter().enumerate() {
                    let Some(a) = slots[a] else { continue };
                    for b in vertices[i + 1..].iter().filter_map(|&v| slots[v]) {
                        if a != b {
                            upper[a.min(b)].insert(a.max(b));
                        }
                    }
                }
            };
            if let Some(grid) = &flex.grid {
                grid.visit_arena_stencils(&mut clique);
                continue;
            }
            for element in flex.elements.chunks_exact(flex.info.dimension as usize + 1) {
                clique(element);
            }
            for (edge, &[a, b]) in flex.info.edges.iter().enumerate() {
                if let Some([c, d]) = flex.elasticity.bending.get(edge).map(|bend| bend.opposite)
                    && let (Some(c), Some(d)) = (c, d)
                {
                    clique(&[a, b, c, d]);
                } else {
                    clique(&[a, b]);
                }
            }
            for rod in &flex.elasticity.rod {
                if let crate::mjb::RodBendKind::Pair { last, .. } = rod.kind {
                    let [a, b, c] = rod.vertices;
                    clique(&[a, b, c, last]);
                } else {
                    clique(&rod.vertices);
                }
            }
        }

        // Count scalar nonzeros in the block Hessian and its reverse Cholesky factor.
        let mut parent = vec![None; widths.len()];
        let mut seen = vec![usize::MAX; widths.len()];
        let diagonal: u128 = widths.iter().map(|&width| width * (width + 1) / 2).sum();
        let (mut hessian, mut factor) = (diagonal, diagonal);
        for (row, neighbors) in upper.iter().enumerate().rev() {
            seen[row] = row;
            for &neighbor in neighbors {
                hessian += widths[row] * widths[neighbor];
                let mut column = neighbor;
                while seen[column] != row {
                    seen[column] = row;
                    factor += widths[row] * widths[column];
                    if let Some(next) = parent[column] {
                        column = next;
                    } else {
                        parent[column] = Some(row);
                        break;
                    }
                }
            }
        }
        [flex_dofs, colliding_dofs, hessian, factor]
    }
}
