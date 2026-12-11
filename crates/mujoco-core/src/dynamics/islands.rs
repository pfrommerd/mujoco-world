use super::{Data, Integrator, Model};

pub(super) struct Island {
    pub dofs: Vec<usize>,
    pub rows: Vec<usize>,
}

impl Data {
    pub(super) fn mark_constraint_bodies(
        &mut self,
        model: &Model,
        bodies: [usize; 2],
        first_row: usize,
    ) {
        self.mark_contact_trees(model, bodies.into_iter(), std::iter::empty(), first_row);
    }

    pub(super) fn mark_contact_trees(
        &mut self,
        model: &Model,
        bodies: impl Iterator<Item = usize>,
        extra_dofs: impl Iterator<Item = usize>,
        first_row: usize,
    ) {
        if first_row == self.constraints.len() {
            return;
        }
        let first = self.constraint_trees.len();
        for root in bodies
            .filter_map(|body| model.bodies[body].ancestors.first().copied())
            .chain(extra_dofs.map(|dof| self.dof_roots[dof]))
        {
            if !self.constraint_trees[first..].contains(&root) {
                self.constraint_trees.push(root);
            }
        }
        for constraint in &mut self.constraints[first_row..] {
            constraint.structural_trees = [first, self.constraint_trees.len()];
        }
    }

    pub(super) fn constraint_islands(&self, model: &Model) -> Vec<Island> {
        if !model.islands_enabled || model.ipc {
            return vec![Island {
                dofs: (0..self.dof_roots.len()).collect(),
                rows: (0..self.constraints.len()).collect(),
            }];
        }
        self.connected_constraint_islands(model)
    }

    pub(super) fn connected_constraint_islands(&self, model: &Model) -> Vec<Island> {
        self.build_islands(model, false)
    }

    pub(super) fn sleep_islands(&self, model: &Model) -> Vec<Island> {
        let flex_metric = model.integrator == Integrator::Discrete
            && model.flexes.iter().any(|flex| flex.has_metric_terms());
        if !model.islands_enabled || (self.constraints.is_empty() && !flex_metric) {
            return Vec::new();
        }
        self.build_islands(model, flex_metric)
    }

    fn build_islands(&self, model: &Model, flex_metric: bool) -> Vec<Island> {
        let n = self.dof_roots.len();
        let count = self.constraints.len();
        let mut parents = (0..n).collect::<Vec<_>>();
        if model.integrator == Integrator::Discrete {
            for (i, &tree) in self.dof_roots.iter().enumerate() {
                for (j, &other) in self.dof_roots[..i].iter().enumerate() {
                    if tree != other && self.mass[(i, j)] != 0. {
                        let a = find(&mut parents, tree);
                        let b = find(&mut parents, other);
                        parents[a.max(b)] = a.min(b);
                    }
                }
            }
        }
        let mut row_tree = Vec::with_capacity(count);
        for (row, constraint) in self.rows.chunks_exact(n).zip(&self.constraints) {
            let [start, end] = constraint.structural_trees;
            let mut trees = self.constraint_trees[start..end].iter().copied().chain(
                row.iter()
                    .zip(&self.dof_roots)
                    .filter_map(|(&entry, &root)| (entry != 0.).then_some(root)),
            );
            // Rows without a Jacobian are filtered when the constraints are assembled.
            let first = trees.next().expect("Constraint has no dynamic tree");
            for tree in trees {
                let a = find(&mut parents, first);
                let b = find(&mut parents, tree);
                parents[a.max(b)] = a.min(b);
            }
            row_tree.push(first);
        }
        let mut islands = Vec::<Island>::new();
        let mut island_by_root = vec![None; n];
        let mut metric_roots = Vec::new();
        // Passive contacts and elastic flexes can couple trees without any constraint rows.
        if flex_metric && let Some(sleep) = &self.sleep {
            for (id, flex) in model.flexes.iter().enumerate() {
                if !flex.has_metric_terms() {
                    continue;
                }
                metric_roots.extend(merge_metric_trees(&mut parents, sleep.awake_flex_roots(id)));
            }
            for roots in &sleep.passive_contact_roots {
                metric_roots.extend(merge_metric_trees(&mut parents, roots.iter().copied()));
            }
        }
        for tree in metric_roots {
            let root = find(&mut parents, tree);
            island_by_root[root].get_or_insert_with(|| {
                let next = islands.len();
                islands.push(Island {
                    dofs: Vec::new(),
                    rows: Vec::new(),
                });
                next
            });
        }
        for (row, tree) in row_tree.into_iter().enumerate() {
            let root = find(&mut parents, tree);
            let index = *island_by_root[root].get_or_insert_with(|| {
                let next = islands.len();
                islands.push(Island {
                    dofs: Vec::new(),
                    rows: Vec::new(),
                });
                next
            });
            islands[index].rows.push(row);
        }
        for (dof, &tree) in self.dof_roots.iter().enumerate() {
            if let Some(index) = island_by_root[find(&mut parents, tree)] {
                islands[index].dofs.push(dof);
            }
        }
        islands
    }
}

fn merge_metric_trees(
    parents: &mut [usize],
    mut trees: impl Iterator<Item = usize>,
) -> Option<usize> {
    let first = trees.next()?;
    let second = trees.next()?;
    for tree in std::iter::once(second).chain(trees) {
        let a = find(parents, first);
        let b = find(parents, tree);
        parents[a.max(b)] = a.min(b);
    }
    Some(first)
}

fn find(parents: &mut [usize], mut tree: usize) -> usize {
    while parents[tree] != tree {
        parents[tree] = parents[parents[tree]];
        tree = parents[tree];
    }
    tree
}

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
mod tests {
    use crate::{Assets, Model, State};

    #[test]
    fn a_contact_connects_both_trees_even_when_one_jacobian_entry_vanishes() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let xml = r#"<mujoco>
            <option gravity="0 0 0" iterations="0"/>
            <default><geom condim="1" size=".1" mass="1"/></default>
            <worldbody>
                <body pos="-.18 0 0">
                    <joint type="slide" axis="1 0 0"/><geom/>
                </body>
                <body>
                    <joint type="slide" axis="0 1 0"/><geom/>
                </body>
                <body pos="1 0 0">
                    <joint type="slide" axis="0 1 0"/><geom/>
                </body>
            </worldbody>
        </mujoco>"#;
        let native = library
            .load_bundle("contact.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        let warmstart = [-1., 0.05, -0.02];
        native.set_state(State::Warmstart, &warmstart).unwrap();
        rust.set_state(State::Warmstart, &warmstart).unwrap();
        native.forward();
        rust.forward().unwrap();
        // Only the third body is outside the contact island and starts from
        // its smooth acceleration instead of the warm-start guess.
        assert_eq!(native.qacc(), [-1., 0.05, 0.]);
        assert_eq!(rust.qacc(), native.qacc());
    }

    #[test]
    fn a_zero_jacobian_contact_still_keeps_its_tree_in_the_solve() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let xml = r#"<mujoco>
            <option gravity="0 0 0" iterations="0"><flag diagexact="enable"/></option>
            <worldbody>
                <geom type="plane" size="0 0 .1" condim="1"/>
                <body pos="0 0 .09">
                    <joint axis="0 0 1"/><geom size=".1" mass="1" condim="1"/>
                </body>
                <body pos="1 0 1">
                    <joint type="slide" axis="1 0 0" range="-.2 .1"/><geom size=".1" mass="1"/>
                </body>
            </worldbody>
        </mujoco>"#;
        let native = library
            .load_bundle("contact.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        native.qpos_mut()[1] = 0.106;
        rust.qpos_mut()[1] = 0.106;
        let warmstart = [0.06, -1.];
        native.set_state(State::Warmstart, &warmstart).unwrap();
        rust.set_state(State::Warmstart, &warmstart).unwrap();
        native.forward();
        rust.forward().unwrap();
        assert_eq!(native.qacc(), warmstart);
        assert_eq!(rust.qacc(), native.qacc());
    }
}
