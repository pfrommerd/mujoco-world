use super::{Data, Integrator, Model, Solver};
use crate::mjcf::{BiasKind, GainKind};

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
        self.mark_constraint_trees(model, bodies.into_iter(), std::iter::empty(), first_row);
    }

    pub(super) fn mark_constraint_trees(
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

    /// `constraint_islands` for the row solver, which has just indexed each
    /// row's columns. Scanning those instead of the dense rows gives the
    /// same islands without an nefc x nv pass.
    pub(super) fn solver_constraint_islands(&self, model: &Model) -> Vec<Island> {
        if !model.islands_enabled || model.ipc {
            return self.constraint_islands(model);
        }
        let flex_terms = model.flexes.iter().any(|flex| flex.has_metric_terms());
        if self.constraints.is_empty()
            && !(model.sleep && model.integrator == Integrator::Discrete && flex_terms)
        {
            return Vec::new();
        }
        let columns = (self.constraint_columns.len() == self.constraints.len())
            .then_some(self.constraint_columns.as_slice());
        self.build_islands(model, flex_terms, columns)
    }

    pub(super) fn connected_constraint_islands(&self, model: &Model) -> Vec<Island> {
        let flex_terms = model.flexes.iter().any(|flex| flex.has_metric_terms());
        if self.constraints.is_empty()
            && !(model.sleep && model.integrator == Integrator::Discrete && flex_terms)
        {
            return Vec::new();
        }
        self.build_islands(model, flex_terms, None)
    }

    pub(super) fn sleep_islands(&self, model: &Model) -> Vec<Island> {
        if !model.islands_enabled {
            return Vec::new();
        }
        self.connected_constraint_islands(model)
    }

    /// `columns`, when given, must list a superset of each row's nonzero
    /// columns in ascending order.
    fn build_islands(
        &self,
        model: &Model,
        flex_terms: bool,
        columns: Option<&[Vec<usize>]>,
    ) -> Vec<Island> {
        let n = self.dof_roots.len();
        let count = self.constraints.len();
        let mut parents = (0..n).collect::<Vec<_>>();
        let mut metric_roots = Vec::new();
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
            if model.solver != Solver::ProjectedGaussSeidel
                && (count != 0 || (model.sleep && flex_terms))
            {
                let mut merge_dofs = |dofs: Vec<usize>| {
                    let mut roots = dofs
                        .into_iter()
                        .filter(|&dof| self.sleep.as_ref().is_none_or(|s| !s.dof_asleep(dof)))
                        .map(|dof| self.dof_roots[dof])
                        .collect::<Vec<_>>();
                    roots.sort_unstable();
                    roots.dedup();
                    metric_roots.extend(merge_metric_trees(&mut parents, roots.into_iter()));
                };
                for (id, tendon) in model.tendons.iter().enumerate() {
                    if !model.tendon_has_metric_terms(id)
                        || tendon.compiled_trees.is_some_and(|(count, _)| count < 2)
                    {
                        continue;
                    }
                    // The static tendon Jacobian can name a tree even when
                    // its coefficient is zero or its current moment vanishes.
                    merge_dofs(tendon.columns(model));
                }
                if model.actuation_enabled {
                    for actuator in &model.actuators {
                        use crate::ActuatorTransmission::*;
                        if matches!(actuator.transmission, Joint { .. } | BallOrientation(_) | Body(_)) {
                            continue;
                        }
                        if matches!(
                            actuator.gain_kind,
                            GainKind::Affine | GainKind::So3 | GainKind::DcMotor | GainKind::Muscle
                        ) || matches!(
                            actuator.bias_kind,
                            BiasKind::Affine | BiasKind::So3 | BiasKind::DcMotor | BiasKind::Muscle
                        ) {
                            let (dofs, _) = model.actuator_sleep_targets(
                                actuator.transmission,
                                |id| model.tendons[id].columns(model),
                            );
                            merge_dofs(dofs);
                        }
                    }
                }
            }
        }
        let mut row_tree = Vec::with_capacity(count);
        let rows = self.jacobian.rows();
        for (index, constraint) in self.constraints.iter().enumerate().take(rows) {
            let [start, end] = constraint.structural_trees;
            let structural = &self.constraint_trees[start..end];
            let mut first = structural.first().copied();
            let mut join = |first: usize, tree: usize| {
                let a = find(&mut parents, first);
                let b = find(&mut parents, tree);
                parents[a.max(b)] = a.min(b);
            };
            for &tree in structural.iter().skip(1) {
                join(first.unwrap(), tree);
            }
            // A tree's DOFs are contiguous, so consecutive nonzero entries
            // usually share a root. Repeating a union is a no-op, and the
            // component root is always its smallest tree, so skipping
            // repeats leaves the islands unchanged.
            let mut previous = None;
            let mut visit = |dof: usize, value: f64| {
                let root = self.dof_roots[dof];
                if value == 0. || previous == Some(root) {
                    return;
                }
                previous = Some(root);
                match first {
                    None => first = Some(root),
                    Some(first) => join(first, root),
                }
            };
            // Every nonzero lies in the row's column list and among the
            // stored entries, so either ascending walk visits the same ones.
            match columns {
                Some(columns) if !self.jacobian.is_sparse() => {
                    let row = self.jacobian.row(index);
                    columns[index].iter().for_each(|&dof| visit(dof, row[dof]));
                }
                _ => self.jacobian.for_each_stored(index, visit),
            }
            // Rows without a Jacobian are filtered when the constraints are assembled.
            row_tree.push(first.expect("Constraint has no dynamic tree"));
        }
        // Passive contacts and elastic flexes can couple trees without any constraint rows.
        if flex_terms {
            for (id, flex) in model.flexes.iter().enumerate() {
                if !flex.has_metric_terms() {
                    continue;
                }
                let roots = if let Some(sleep) = &self.sleep {
                    sleep.awake_flex_roots(id).collect::<Vec<_>>()
                } else {
                    flex.attachment_bodies()
                        .filter_map(|body| model.bodies[body].ancestors.first().copied())
                        .chain(
                            flex.twist_joints()
                                .map(|joint| model.joints[joint].dof)
                                .map(|dof| self.dof_roots[dof]),
                        )
                        .collect()
                };
                let mut roots = roots;
                roots.sort_unstable();
                roots.dedup();
                metric_roots.extend(merge_metric_trees(&mut parents, roots.into_iter()));
            }
            if model.integrator == Integrator::Discrete
                && let Some(sleep) = &self.sleep
            {
                for roots in &sleep.passive_contact_roots {
                    metric_roots.extend(merge_metric_trees(&mut parents, roots.iter().copied()));
                }
            }
        }
        // MuJoCo assigns island ids by ascending canonical tree root. Creating
        // them as constraints are encountered can reverse independent islands
        // when the first constraint belongs to a higher numbered tree.
        let mut roots = Vec::with_capacity(metric_roots.len() + row_tree.len());
        for tree in metric_roots.iter().chain(&row_tree) {
            roots.push(find(&mut parents, *tree));
        }
        roots.sort_unstable();
        roots.dedup();
        let mut islands = Vec::with_capacity(roots.len());
        let mut island_by_root = vec![None; n];
        for root in roots {
            let index = islands.len();
            island_by_root[root] = Some(index);
            islands.push(Island {
                dofs: Vec::new(),
                rows: Vec::new(),
            });
        }
        for (row, tree) in row_tree.into_iter().enumerate() {
            let root = find(&mut parents, tree);
            let index = island_by_root[root].expect("constraint island root was not created");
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
    use super::*;
    use crate::{Assets, Model, State};

    #[test]
    fn passive_actuator_damping_couples_tendon_trees_with_actuation_disabled() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let xml = r#"<mujoco>
            <option integrator="discrete">
                <flag actuation="disable" contact="disable" damper="DAMPER"/>
            </option>
            <worldbody>
                <body><joint name="a" frictionloss="1"/><geom size=".1"/></body>
                <body pos="1 0 0"><joint name="b"/><geom size=".1"/></body>
            </worldbody>
            <tendon><fixed name="t"><joint joint="a" coef="1"/><joint joint="b" coef="1"/></fixed></tendon>
            <actuator><motor tendon="t" damping=".3"/></actuator>
        </mujoco>"#;
        for (flag, count) in [("enable", 2), ("disable", 1)] {
            let xml = xml.replace("DAMPER", flag);
            let native_model = library
                .load_bundle("tendon-damping.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust_model = super::Model::from_xml(&xml, &assets).unwrap();
            let mut native = native_model.make_data().unwrap();
            let mut rust = Data::new(&rust_model);
            native.forward();
            rust.forward(&rust_model).unwrap();
            assert_eq!(native.raw().nisland, 1);
            assert_eq!(native.raw().nidof, count);
            let islands = rust.constraint_islands(&rust_model);
            assert_eq!(islands.len(), 1);
            assert_eq!(islands[0].dofs.len(), count as usize);
        }
    }

    #[test]
    fn explicit_integrators_join_elastic_flex_trees_when_constraints_exist() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let xml = r#"<mujoco>
            <option integrator="INTEGRATOR"><flag contact="disable"/></option>
            <worldbody>
                <flexcomp name="sheet" type="grid" dim="2" count="2 2 1" spacing=".3 .3 .3" mass="1">
                    <elasticity young="30" poisson=".27" thickness=".04" elastic2d="stretch"/>
                </flexcomp>
            </worldbody>
            EQUALITY
        </mujoco>"#;
        for integrator in ["Euler", "RK4"] {
            for (equality, count) in [
                ("", 0),
                (r#"<equality><connect body1="sheet_0" anchor="0 0 0"/></equality>"#, 1),
            ] {
                let xml = xml.replace("INTEGRATOR", integrator).replace("EQUALITY", equality);
                let native_model = library.load_bundle("sheet.xml", xml.as_bytes(), &assets).unwrap();
                let rust_model = super::Model::from_xml(&xml, &assets).unwrap();
                let mut native = native_model.make_data().unwrap();
                let mut rust = Data::new(&rust_model);
                native.forward();
                rust.forward(&rust_model).unwrap();
                let islands = rust.constraint_islands(&rust_model);
                assert_eq!(native.raw().nisland, count as i32);
                assert_eq!(islands.len(), count);
                let dofs = islands.iter().map(|island| island.dofs.len()).sum::<usize>();
                assert_eq!(native.raw().nidof, (count * rust_model.nv) as i32);
                assert_eq!(dofs, native.raw().nidof as usize);
            }
        }
    }

    #[test]
    fn discrete_flex_metric_joins_constraint_islands_without_sleep_support() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let xml = r#"<mujoco>
            <option integrator="discrete" solver="CG" iterations="2"/>
            <worldbody>
                <flexcomp name="surface" type="grid" dim="3" count="2 2 2"
                          spacing=".1 .08 .07" dof="trilinear" cellcount="1 1 1"
                          radius=".001" mass=".05">
                    <elasticity young="1000" poisson=".1" damping=".01"/>
                    <contact contype="0" conaffinity="0"/>
                </flexcomp>
            </worldbody>
            <equality><connect body1="surface_0_0_0" anchor="0 0 0"/></equality>
        </mujoco>"#;
        let native_model = library
            .load_bundle("flex-metric-islands.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust_model = super::Model::from_xml(xml, &assets).unwrap();
        let mut native = native_model.make_data().unwrap();
        let mut rust = Data::new(&rust_model);
        native.forward();
        rust.forward(&rust_model).unwrap();

        let native_raw = native.raw();
        let native_islands = native_raw.nisland as usize;
        assert_eq!(native_islands, 1, "fixture should have one coupled island");
        let native_dofs = unsafe { *native_raw.island_nv as usize };
        let rust_islands = rust.constraint_islands(&rust_model);
        assert_eq!(rust_islands.len(), native_islands);
        assert_eq!(rust_islands[0].dofs.len(), native_dofs);
        assert_eq!(rust_islands[0].dofs.len(), rust_model.dofs.len());
        for (dof, (&candidate, &reference)) in rust.qacc.iter().zip(native.qacc()).enumerate() {
            assert!(
                (candidate - reference).abs() <= 1e-9,
                "qacc[{dof}] differs: Rust {candidate:.17e}, MuJoCo {reference:.17e}"
            );
        }
    }

    #[test]
    fn unconstrained_discrete_flex_island_uses_smooth_acceleration() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let xml = r#"<mujoco>
            <option integrator="discrete" solver="CG" iterations="2"/>
            <worldbody>
                <flexcomp name="constrained" type="grid" dim="3" count="2 2 2"
                          spacing=".1 .08 .07" dof="trilinear" cellcount="1 1 1"
                          radius=".001" mass=".05">
                    <elasticity young="1000" poisson=".1" damping=".01"/>
                    <contact contype="0" conaffinity="0"/>
                </flexcomp>
                <flexcomp name="free" type="grid" dim="3" count="2 2 2"
                          pos="1 0 0" spacing=".1 .08 .07" dof="trilinear"
                          cellcount="1 1 1" radius=".001" mass=".05">
                    <elasticity young="1000" poisson=".1" damping=".01"/>
                    <contact contype="0" conaffinity="0"/>
                </flexcomp>
            </worldbody>
            <equality><connect body1="constrained_0_0_0" anchor="0 0 0"/></equality>
        </mujoco>"#;
        let native_model = library
            .load_bundle("empty-flex-island.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust_model = super::Model::from_xml(xml, &assets).unwrap();
        let mut native = native_model.make_data().unwrap();
        let mut rust = Data::new(&rust_model);
        native.forward();
        rust.forward(&rust_model).unwrap();

        let native_raw = native.raw();
        assert_eq!(
            native_raw.nisland, 2,
            "fixture must include a free flex island"
        );
        let native_iterations = native.solver_iterations_trace();
        assert_eq!(native_iterations.len(), 2);
        assert!(
            native_iterations.contains(&0),
            "free flex island should skip CG"
        );
        assert_eq!(rust.solver_iterations_trace(), native_iterations);
        for (island, (candidate, reference)) in rust
            .solver_improvement_trace()
            .iter()
            .zip(native.solver_improvement_trace())
            .enumerate()
        {
            assert_eq!(candidate.len(), reference.len());
            for (iteration, (&candidate, &reference)) in
                candidate.iter().zip(&reference).enumerate()
            {
                assert!(
                    (candidate - reference).abs() <= 1e-12,
                    "island {island} iteration {iteration}: Rust {candidate:.17e}, MuJoCo {reference:.17e}"
                );
            }
        }

        let rust_islands = rust.constraint_islands(&rust_model);
        assert_eq!(rust_islands.len(), 2);
        let free = rust_islands
            .iter()
            .find(|island| island.rows.is_empty())
            .expect("one flex island has no constraint rows");
        assert!(!free.dofs.is_empty());
        for &dof in &free.dofs {
            assert_eq!(rust.acceleration[dof], rust.smooth_acceleration[dof]);
        }
        let native_qacc = native.qacc();
        for (dof, (&candidate, &reference)) in rust.qacc.iter().zip(native_qacc).enumerate() {
            assert!(
                (candidate - reference).abs() <= 1e-12,
                "qacc[{dof}] differs: Rust {candidate:.17e}, MuJoCo {reference:.17e}"
            );
        }
    }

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

impl Model {
    pub(crate) fn kinematic_trees(&self) -> Vec<crate::KinematicTree> {
        let mut trees = Vec::new();
        for (id, body) in self.bodies.iter().enumerate() {
            let Some(&root) = body.ancestors.first() else {
                continue;
            };
            let joints = &self.joints[body.joints.clone()];
            if joints.first().is_some_and(|j| j.dof == root) {
                trees.push(crate::KinematicTree {
                    bodies: id..id,
                    dofs: root..root,
                    sleep_policy: body.sleep,
                });
            }
            let tree = trees.last_mut().unwrap();
            tree.bodies.end = id + 1;
            if let Some(j) = joints.last() {
                tree.dofs.end = j.dofs().end;
            }
        }
        trees
    }
}

impl Data {
    pub(crate) fn islands(&self, model: &Model) -> Vec<crate::ConstraintIsland> {
        if !self.constraint_islands_prepared || self.dof_roots.is_empty() {
            return vec![];
        }
        let islands = self.sleep_islands(model);
        if islands.is_empty() {
            return vec![];
        }
        let mut ids = vec![0; self.dof_roots.len()];
        for (id, tree) in model.kinematic_trees().into_iter().enumerate() {
            ids[tree.dofs].fill(id);
        }
        islands
            .into_iter()
            .map(|Island { dofs, rows }| {
                let mut trees: Vec<_> = dofs.iter().map(|&i| ids[i]).collect();
                trees.dedup();
                crate::ConstraintIsland { trees, dofs, rows }
            })
            .collect()
    }
}
