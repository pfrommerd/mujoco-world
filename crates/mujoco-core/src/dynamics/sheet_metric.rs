//! The block graph used by the discrete sheet metric preconditioner.

use std::collections::{BTreeMap, BTreeSet};

use nalgebra::DMatrix;

use super::Model;

#[derive(Clone)]
pub(super) struct SheetMetricPattern {
    // Both sets of axes in each block describe translations of one vertex.
    dofs: Vec<usize>,
    neighbors: Vec<BTreeSet<usize>>,
    covered: Vec<bool>,
}

impl SheetMetricPattern {
    pub(super) fn new(model: &Model) -> Option<Self> {
        let flexes: Vec<_> = model
            .flexes
            .iter()
            .filter(|flex| flex.has_metric_terms() && !flex.is_rigid())
            .collect();
        if flexes.is_empty()
            || flexes
                .iter()
                .any(|flex| flex.info.dimension != 2 || flex.grid.is_some())
        {
            return None;
        }
        let mut dofs = Vec::new();
        for dof in crate::mjb::flex_order::vertices(model)
            .into_iter()
            .take_while(|&d| d >= 0)
        {
            let dof = dof as usize;
            if dof + 3 > model.nv {
                return None;
            }
            dofs.push(dof);
        }
        if dofs.is_empty() || dofs.len() > 8192 {
            return None;
        }
        let mut covered = vec![false; model.nv];
        for &dof in &dofs {
            if covered[dof..dof + 3].contains(&true) {
                return None;
            }
            covered[dof..dof + 3].fill(true);
        }
        let by_dof: BTreeMap<_, _> = dofs.iter().enumerate().map(|(i, &dof)| (dof, i)).collect();
        let body_blocks: Vec<_> = model
            .bodies
            .iter()
            .map(|body| {
                let [first, _, _] = body.ancestors.as_slice() else {
                    return None;
                };
                by_dof.get(first).copied()
            })
            .collect();
        let mut neighbors = vec![BTreeSet::new(); dofs.len()];
        for flex in &flexes {
            for &[a, b] in &flex.info.edges {
                let [Some(a), Some(b)] = [a, b].map(|v| body_blocks[flex.vertices[v].0]) else {
                    continue;
                };
                if a != b {
                    neighbors[a].insert(b);
                    neighbors[b].insert(a);
                }
            }
        }
        if neighbors.iter().all(BTreeSet::is_empty) {
            return None;
        }
        // The compiled order stores the first eliminated vertex last.
        for vertex in (0..dofs.len()).rev() {
            let remaining: Vec<_> = neighbors[vertex].range(..vertex).copied().collect();
            for (i, &a) in remaining.iter().enumerate() {
                for &b in &remaining[..i] {
                    neighbors[a].insert(b);
                    neighbors[b].insert(a);
                }
            }
        }
        Some(Self {
            dofs,
            neighbors,
            covered,
        })
    }

    pub(super) fn covers(&self, coupled_dofs: &[bool]) -> bool {
        self.covered == coupled_dofs
    }

    pub(super) fn fill(
        &self,
        factor: &mut DMatrix<f64>,
        effective: &DMatrix<f64>,
        backbone: &DMatrix<f64>,
        backbone_diagonal: &[f64],
    ) {
        factor.copy_from(backbone);
        for (dof, &diagonal) in backbone_diagonal.iter().enumerate() {
            factor[(dof, dof)] = diagonal;
        }
        for (i, &first) in self.dofs.iter().enumerate() {
            for row in first..first + 3 {
                for column in first..row {
                    factor[(row, column)] = effective[(row, column)];
                }
                factor[(row, row)] =
                    effective[(row, row)] - (backbone_diagonal[row] - backbone[(row, row)]);
            }
            for (j, &second) in self.dofs[..i].iter().enumerate() {
                let keep = self.neighbors[i].contains(&j);
                for a in first..first + 3 {
                    for b in second..second + 3 {
                        let (row, column) = (a.max(b), a.min(b));
                        let entry = effective[(row, column)];
                        if keep {
                            factor[(row, column)] = entry;
                        } else {
                            factor[(row, column)] = 0.;
                            factor[(row, row)] += entry.abs();
                            factor[(column, column)] += entry.abs();
                        }
                    }
                }
            }
        }
    }
}
