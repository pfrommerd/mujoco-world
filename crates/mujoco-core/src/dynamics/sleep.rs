use std::ops::Range;

use super::{Data, Integrator, Model};
use crate::{
    SensorStage,
    mjcf::{EqualityKind, SleepPolicy},
    simulation::EvaluationCallbacks,
};

const MIN_AWAKE_STEPS: u8 = 10;

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Awake(u8),
    // The shared tree index identifies all trees that went to sleep together.
    Asleep(usize),
}

struct Tree {
    policy: SleepPolicy,
    state: State,
    dofs: Range<usize>,
    positions: Range<usize>,
    bodies: Vec<usize>,
}

pub(super) struct Sleep {
    trees: Vec<Tree>,
    dof_tree: Vec<usize>,
    snapshot: Vec<f64>,
    smooth_acceleration: Vec<f64>,
    asleep: usize,
    actuator_trees: Vec<Vec<usize>>,
    tendon_trees: Vec<Vec<usize>>,
    flex_trees: Vec<Vec<usize>>,
    nonmetric_flex_tree: Vec<bool>,
    pub(super) flex_contact_woke: bool,
    pub(super) passive_contact_roots: Vec<Vec<usize>>,
}

impl Sleep {
    pub(super) fn new(model: &Model, roots: &[usize]) -> Option<Self> {
        if !model.sleep || roots.is_empty() {
            return None;
        }
        let mut trees = Vec::<Tree>::new();
        let mut dof_tree = vec![0; roots.len()];
        for body in &model.bodies {
            let joints = &model.joints[body.joints.clone()];
            let (Some(first), Some(last)) = (joints.first(), joints.last()) else {
                continue;
            };
            let dofs = first.dof..last.dofs().end;
            let positions = first.qpos..last.qpos + last.kind.widths().0;
            let root = roots[first.dof];
            let tree = if root == first.dof {
                trees.push(Tree {
                    policy: body.sleep,
                    state: State::Awake(0),
                    dofs: dofs.clone(),
                    positions,
                    bodies: Vec::new(),
                });
                trees.len() - 1
            } else {
                let tree = dof_tree[root];
                trees[tree].dofs.end = dofs.end;
                trees[tree].positions.end = positions.end;
                tree
            };
            dof_tree[dofs].fill(tree);
        }
        for (body, data) in model.bodies.iter().enumerate() {
            if let Some(&dof) = data.ancestors.first() {
                trees[dof_tree[dof]].bodies.push(body);
            }
        }
        let tendon_dofs: Vec<_> = model
            .tendons
            .iter()
            .map(|tendon| tendon.path.columns(model))
            .collect();
        let unique_trees = |dofs: &[usize]| {
            let mut targets = dofs.iter().map(|&dof| dof_tree[dof]).collect::<Vec<_>>();
            targets.sort_unstable();
            targets.dedup();
            targets
        };
        let tendon_trees = tendon_dofs.iter().map(|dofs| unique_trees(dofs)).collect();
        let actuator_trees = model
            .actuators
            .iter()
            .map(|actuator| {
                let (dofs, mocap) =
                    model.actuator_sleep_targets(actuator.transmission, &tendon_dofs);
                if mocap {
                    return Vec::new();
                }
                unique_trees(&dofs)
            })
            .collect();
        let flex_trees: Vec<_> = model
            .flexes
            .iter()
            .map(|flex| {
                let dofs: Vec<_> = flex
                    .attachment_bodies()
                    .filter_map(|body| model.bodies[body].ancestors.first().copied())
                    .chain(flex.twist_joints().map(|joint| model.joints[joint].dof))
                    .collect();
                unique_trees(&dofs)
            })
            .collect();
        let mut nonmetric_flex_tree = vec![false; trees.len()];
        if model.integrator != Integrator::Discrete {
            for (id, flex) in model.flexes.iter().enumerate() {
                if !model.flex_has_sleep_constraint(id) && flex.has_metric_terms() {
                    for &tree in &flex_trees[id] {
                        nonmetric_flex_tree[tree] = true;
                    }
                }
            }
        }
        Some(Self {
            trees,
            dof_tree,
            snapshot: model.qpos0.clone(),
            smooth_acceleration: vec![0.; model.nv],
            asleep: 0,
            actuator_trees,
            tendon_trees,
            flex_trees,
            nonmetric_flex_tree,
            flex_contact_woke: false,
            passive_contact_roots: Vec::new(),
        })
    }

    fn wake(&mut self, tree: usize, steps: u8) -> bool {
        let State::Asleep(group) = self.trees[tree].state else {
            return false;
        };
        for tree in &mut self.trees {
            if tree.state == State::Asleep(group) {
                tree.state = State::Awake(steps);
                self.asleep -= 1;
            }
        }
        true
    }

    fn body_tree(&self, model: &Model, body: usize) -> Option<usize> {
        model
            .bodies
            .get(body)?
            .ancestors
            .first()
            .map(|&dof| self.dof_tree[dof])
    }

    fn wake_contact_pair(&mut self, model: &Model, bodies: [usize; 2]) -> bool {
        let trees = bodies.map(|body| self.body_tree(model, body));
        let states = trees.map(|tree| tree.map(|tree| self.trees[tree].state));
        for (index, state) in states.into_iter().enumerate() {
            if !matches!(state, Some(State::Asleep(_))) {
                continue;
            }
            let other = 1 - index;
            let steps = match states[other] {
                Some(State::Awake(steps)) => steps,
                None if model.bodies[model.bodies[bodies[other]].weld]
                    .mocap_id
                    .is_some() =>
                {
                    0
                }
                _ => continue,
            };
            return self.wake(trees[index].unwrap(), steps);
        }
        false
    }

    pub(super) fn dof_asleep(&self, dof: usize) -> bool {
        self.asleep != 0 && matches!(self.trees[self.dof_tree[dof]].state, State::Asleep(_))
    }

    pub(super) fn has_sleepers(&self) -> bool {
        self.asleep != 0
    }

    pub(super) fn tendon_asleep(&self, id: usize) -> Option<bool> {
        let trees = &self.tendon_trees[id];
        (!trees.is_empty()).then(|| {
            trees.len() <= 2
                && trees
                    .iter()
                    .all(|&tree| matches!(self.trees[tree].state, State::Asleep(_)))
        })
    }

    pub(super) fn awake_flex_roots(&self, id: usize) -> impl Iterator<Item = usize> + '_ {
        self.flex_trees[id].iter().filter_map(|&tree| {
            matches!(self.trees[tree].state, State::Awake(_)).then_some(self.trees[tree].dofs.start)
        })
    }

    pub(super) fn body_asleep(&self, model: &Model, body: usize) -> bool {
        self.asleep != 0
            && self
                .body_tree(model, body)
                .is_some_and(|tree| matches!(self.trees[tree].state, State::Asleep(_)))
    }

    pub(super) fn mask(&self, values: &mut [f64]) {
        if self.asleep != 0 {
            for tree in &self.trees {
                if matches!(tree.state, State::Asleep(_)) {
                    values[tree.dofs.clone()].fill(0.);
                }
            }
        }
    }

    pub(super) fn cache_awake_accelerations(&mut self, acceleration: &[f64]) {
        for tree in &self.trees {
            if matches!(tree.state, State::Awake(_)) {
                self.smooth_acceleration[tree.dofs.clone()]
                    .copy_from_slice(&acceleration[tree.dofs.clone()]);
            }
        }
    }

    pub(super) fn restore_sleeping_accelerations(&self, acceleration: &mut [f64]) {
        if self.has_sleepers() {
            for tree in &self.trees {
                if matches!(tree.state, State::Asleep(_)) {
                    acceleration[tree.dofs.clone()]
                        .copy_from_slice(&self.smooth_acceleration[tree.dofs.clone()]);
                }
            }
        }
    }
}

impl Data {
    pub(super) fn record_passive_contact_for_sleep(
        &mut self,
        model: &Model,
        sides: [&[(usize, f64)]; 2],
    ) {
        let Some(sleep) = &mut self.sleep else {
            return;
        };
        if model.integrator != Integrator::Discrete {
            return;
        }
        let mut roots = Vec::new();
        for &(body, _) in sides.into_iter().flatten() {
            if let Some(&root) = model.bodies[body].ancestors.first()
                && !sleep.dof_asleep(root)
                && !roots.contains(&root)
            {
                roots.push(root);
            }
        }
        if roots.len() > 1 {
            sleep.passive_contact_roots.push(roots);
        }
    }

    pub(super) fn flex_can_collide_with_body(
        &self,
        model: &Model,
        flex: usize,
        body: usize,
    ) -> bool {
        self.sleep.as_ref().is_none_or(|sleep| {
            !sleep.has_sleepers()
                || sleep.awake_flex_roots(flex).next().is_some()
                || (!model.bodies[body].ancestors.is_empty() && !sleep.body_asleep(model, body))
        })
    }

    pub(super) fn flexes_can_collide(&self, flexes: [usize; 2]) -> bool {
        self.sleep.as_ref().is_none_or(|sleep| {
            !sleep.has_sleepers()
                || flexes
                    .iter()
                    .any(|&id| sleep.awake_flex_roots(id).next().is_some())
        })
    }

    pub(super) fn wake_flex_contact(
        &mut self,
        model: &Model,
        objects: [super::sensors::ContactObject<'_>; 2],
    ) -> bool {
        let Some(sleep) = self.sleep.as_mut().filter(|sleep| sleep.has_sleepers()) else {
            return false;
        };
        if objects
            .iter()
            .all(|object| matches!(object, super::sensors::ContactObject::Geom(_)))
        {
            return false;
        }
        let woke = sleep.wake_contact_pair(model, objects.map(|object| object.body(model)));
        sleep.flex_contact_woke |= woke;
        woke
    }

    pub(super) fn flex_asleep(&self, id: usize) -> bool {
        self.sleep.as_ref().is_some_and(|sleep| {
            sleep.has_sleepers()
                && !sleep.flex_trees[id].is_empty()
                && sleep.awake_flex_roots(id).next().is_none()
        })
    }

    pub(super) fn wake_flex_equalities(&mut self, model: &Model) -> bool {
        let Some(sleep) = self.sleep.as_mut().filter(|sleep| sleep.has_sleepers()) else {
            return false;
        };
        let mut woke = false;
        for (equality, active) in model.equalities.iter().zip(&self.equality_active) {
            if !active {
                continue;
            }
            let flex = match equality.kind {
                EqualityKind::FlexEdges(flex) | EqualityKind::FlexStrain { flex, .. } => flex,
                _ => continue,
            };
            let steps = sleep.flex_trees[flex]
                .iter()
                .filter_map(|&tree| match sleep.trees[tree].state {
                    State::Awake(steps) => Some(steps),
                    State::Asleep(_) => None,
                })
                .min();
            if let Some(steps) = steps {
                for index in 0..sleep.flex_trees[flex].len() {
                    woke |= sleep.wake(sleep.flex_trees[flex][index], steps);
                }
            }
        }
        woke
    }

    pub(super) fn actuator_asleep(&self, id: usize) -> bool {
        self.sleep.as_ref().is_some_and(|sleep| {
            let trees = &sleep.actuator_trees[id];
            sleep.asleep != 0
                && !trees.is_empty()
                && trees
                    .iter()
                    .all(|&tree| matches!(sleep.trees[tree].state, State::Asleep(_)))
        })
    }

    pub(super) fn initialize_sleep(&mut self, model: &Model) {
        if !self.sleep.as_ref().is_some_and(|sleep| {
            sleep
                .trees
                .iter()
                .any(|tree| tree.policy == SleepPolicy::Init)
        }) {
            return;
        }
        // Evaluate the reference pose before sleeping so attached sensors
        // retain the readings from when their trees were awake.
        if self
            .forward_with_callbacks(model, &mut EvaluationCallbacks::default())
            .is_ok()
        {
            self.sleep_ready_islands(model, true);
            self.sleep.as_mut().unwrap().smooth_acceleration.fill(0.);
        }
        // The first forward evaluation regenerates rows using the initial sleep states.
        self.contacts.clear();
        self.constraints.clear();
        self.rows.clear();
    }

    pub(super) fn wake_perturbed_trees(&mut self, model: &Model) {
        let Some(sleep) = self.sleep.as_mut().filter(|sleep| sleep.asleep != 0) else {
            return;
        };
        if let Some(tree) = self.drag.and_then(|drag| sleep.body_tree(model, drag.body)) {
            sleep.wake(tree, 0);
        }
        for id in 0..sleep.trees.len() {
            let tree = &sleep.trees[id];
            if matches!(tree.state, State::Asleep(_))
                && (sleep.nonmetric_flex_tree[id]
                    || self.qpos[tree.positions.clone()]
                        .iter()
                        .zip(&sleep.snapshot[tree.positions.clone()])
                        .any(|(&value, &saved)| value.to_bits() != saved.to_bits())
                    || !is_zero(&self.applied_force[tree.dofs.clone()])
                    || tree
                        .bodies
                        .iter()
                        .any(|&body| !is_zero(&self.applied_body_wrenches[body]))
                    || !is_zero(&self.qvel[tree.dofs.clone()]))
            {
                sleep.wake(id, 0);
            }
        }
    }

    pub(super) fn can_collide_while_sleeping(&self, model: &Model, bodies: [usize; 2]) -> bool {
        let Some(sleep) = self.sleep.as_ref().filter(|sleep| sleep.asleep != 0) else {
            return true;
        };
        let [a, b] = bodies.map(|body| sleep.body_asleep(model, body));
        let awake = |body| {
            sleep.body_tree(model, body).is_some()
                || model.bodies[model.bodies[body].weld].mocap_id.is_some()
        };
        match (a, b) {
            (false, false) => true,
            (true, false) => awake(bodies[1]),
            (false, true) => awake(bodies[0]),
            (true, true) => false,
        }
    }

    pub(super) fn wake_sleeping_contacts(&mut self, model: &Model) -> bool {
        let Some(sleep) = self.sleep.as_mut().filter(|sleep| sleep.asleep != 0) else {
            return false;
        };
        let mut woke = false;
        for contact in &self.contacts {
            woke |= sleep.wake_contact_pair(
                model,
                [contact.a, contact.b].map(|geom| model.geoms[geom].body),
            );
        }
        woke
    }

    pub(super) fn wake_constraint_islands(&mut self, model: &Model) -> bool {
        if self.constraints.is_empty()
            || !self.sleep.as_ref().is_some_and(|sleep| sleep.asleep != 0)
        {
            return false;
        }
        let islands = self.connected_constraint_islands(model);
        let sleep = self.sleep.as_mut().unwrap();
        let mut woke = false;
        for island in islands {
            let steps = island
                .dofs
                .iter()
                .filter_map(|&dof| match sleep.trees[sleep.dof_tree[dof]].state {
                    State::Awake(steps) => Some(steps),
                    State::Asleep(_) => None,
                })
                .min();
            if let Some(steps) = steps {
                for dof in island.dofs {
                    woke |= sleep.wake(sleep.dof_tree[dof], steps);
                }
            }
        }
        woke
    }

    pub(super) fn settle_islands(
        &mut self,
        model: &Model,
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<bool, String> {
        let settled = self.sleep_ready_islands(model, false);
        if settled.is_empty() {
            return Ok(false);
        }
        self.record_controls(model, self.time);
        self.commit_sensor_history(model, self.time);
        // Refresh velocity and acceleration at the pre-integration pose.
        // Native MuJoCo updates its awake tree indices after this evaluation.
        let sleep = self.sleep.as_mut().unwrap();
        for &(id, _) in &settled {
            sleep.trees[id].state = State::Awake(MIN_AWAKE_STEPS);
            sleep.asleep -= 1;
        }
        let candidate = self.candidate.clone();
        let energy = self.energy;
        let result = self.forward_with_sensor_stage(model, callbacks, SensorStage::Velocity);
        self.candidate = candidate;
        if !model.energy_enabled {
            self.energy = energy;
        }
        let sleep = self.sleep.as_mut().unwrap();
        for (id, group) in settled {
            sleep.trees[id].state = State::Asleep(group);
            sleep.asleep += 1;
        }
        result.map(|()| true)
    }

    fn sleep_ready_islands(&mut self, model: &Model, initialize: bool) -> Vec<(usize, usize)> {
        if self.sleep.is_none() || (!model.islands_enabled && !self.constraints.is_empty()) {
            return Vec::new();
        }
        let islands = self.sleep_islands(model);
        let sleep = self.sleep.as_mut().unwrap();
        for (id, tree) in sleep.trees.iter_mut().enumerate() {
            let State::Awake(steps) = tree.state else {
                continue;
            };
            let steps = if initialize && tree.policy == SleepPolicy::Init {
                MIN_AWAKE_STEPS
            } else {
                steps
            };
            let slow = if model.sleep_tolerance == 0. {
                is_zero(&self.qvel[tree.dofs.clone()])
            } else {
                tree.dofs.clone().all(|dof| {
                    self.qvel[dof].abs() * model.dof_lengths[dof] < model.sleep_tolerance
                })
            };
            let can_sleep = !matches!(tree.policy, SleepPolicy::Never | SleepPolicy::AutoNever)
                && !sleep.nonmetric_flex_tree[id]
                && is_zero(&self.applied_force[tree.dofs.clone()])
                && tree
                    .bodies
                    .iter()
                    .all(|&body| is_zero(&self.applied_body_wrenches[body]))
                && slow;
            tree.state = State::Awake(if can_sleep {
                (steps + 1).min(MIN_AWAKE_STEPS)
            } else {
                0
            });
        }
        if let Some(id) = self.drag.and_then(|drag| sleep.body_tree(model, drag.body)) {
            sleep.trees[id].state = State::Awake(0);
        }

        let mut constrained = vec![false; sleep.trees.len()];
        let mut settled = Vec::new();
        let ready = State::Awake(MIN_AWAKE_STEPS);
        for island in islands {
            let trees = island.dofs.into_iter().map(|dof| sleep.dof_tree[dof]);
            let mut group = None;
            let mut all_ready = true;
            for tree in trees.clone() {
                group.get_or_insert(tree);
                constrained[tree] = true;
                all_ready &= sleep.trees[tree].state == ready;
            }
            if all_ready && let Some(group) = group {
                for id in trees {
                    if sleep.trees[id].state == ready {
                        sleep.trees[id].state = State::Asleep(group);
                        settled.push((id, group));
                    }
                }
            }
        }
        for (id, tree) in sleep.trees.iter_mut().enumerate() {
            if !constrained[id] && tree.state == ready {
                tree.state = State::Asleep(id);
                settled.push((id, id));
            }
            if initialize
                && tree.policy == SleepPolicy::Init
                && matches!(tree.state, State::Awake(_))
            {
                tree.state = State::Awake(0);
            }
        }
        for &(id, _) in &settled {
            let tree = &sleep.trees[id];
            sleep.snapshot[tree.positions.clone()]
                .copy_from_slice(&self.qpos[tree.positions.clone()]);
            self.qvel[tree.dofs.clone()].fill(0.);
            self.qacc[tree.dofs.clone()].fill(0.);
        }
        sleep.asleep += settled.len();
        settled
    }
}

fn is_zero(values: &[f64]) -> bool {
    values.iter().all(|value| value.to_bits() == 0)
}

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
mod tests {
    use crate::{Assets, Model, State, native};

    fn data_pairs(name: &str, xml: &str) -> Vec<(native::Data, crate::Data)> {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return Vec::new();
        }
        let library = native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let native = library.load_bundle(name, xml.as_bytes(), &assets).unwrap();
        let rust = Model::from_bytes(name, xml.as_bytes(), &assets).unwrap();
        let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
        let imported =
            Model::from_bytes("native.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
        vec![
            (native.make_data().unwrap(), rust.make_data().unwrap()),
            (exported.make_data().unwrap(), imported.make_data().unwrap()),
        ]
    }

    fn close(native: &[f64], rust: &[f64]) {
        assert_eq!(native.len(), rust.len());
        for (id, (&a, &b)) in native.iter().zip(rust).enumerate() {
            assert!(
                (a - b).abs() < 1e-9,
                "component {id}: native {a} vs Rust {b}"
            );
        }
    }

    #[test]
    fn wrench_on_a_welded_child_wakes_its_tree_and_prevents_sleep() {
        let xml = r#"<mujoco>
            <option timestep=".003" gravity="0 0 0"><flag sleep="enable"/></option>
            <worldbody>
                <body name="moving" sleep="init">
                    <joint type="slide" axis="1 0 0"/>
                    <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/>
                    <body name="child" pos="0 .1 0">
                        <inertial mass="1" pos=".02 0 0" diaginertia=".1 .1 .1"/>
                    </body>
                </body>
                <body name="other" sleep="init">
                    <joint type="slide" axis="1 0 0"/>
                    <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/>
                </body>
            </worldbody>
        </mujoco>"#;
        for (mut native, mut rust) in data_pairs("wrench.xml", xml) {
            native.forward();
            rust.forward().unwrap();
            assert_eq!(native.awake_tree_count(), 0);
            let mut applied = [0.; 24];
            applied[13] = 0.21;
            for _ in 0..15 {
                native
                    .set_state(State::AppliedBodyWrench, &applied)
                    .unwrap();
                rust.set_state(State::AppliedBodyWrench, &applied).unwrap();
                native.step();
                rust.step().unwrap();
                assert_eq!(native.awake_tree_count(), 1);
                close(native.qvel(), rust.qvel());
            }
            applied.fill(0.);
            native
                .set_state(State::AppliedBodyWrench, &applied)
                .unwrap();
            rust.set_state(State::AppliedBodyWrench, &applied).unwrap();
            for _ in 0..15 {
                native.step();
                rust.step().unwrap();
            }
            assert_eq!(native.awake_tree_count(), 0);
            applied[12] = 0.4;
            native
                .set_state(State::AppliedBodyWrench, &applied)
                .unwrap();
            rust.set_state(State::AppliedBodyWrench, &applied).unwrap();
            native.forward();
            rust.forward().unwrap();
            assert_eq!(native.awake_tree_count(), 1);
            assert_eq!(native.qacc(), &[0.2, 0.]);
            close(native.qacc(), rust.qacc());
        }
    }

    #[test]
    fn sleeping_rigid_islands_wake_via_edits_or_collision() {
        let xml = r#"<mujoco>
            <option gravity="0 0 -9.81"><flag sleep="enable"/></option>
            <default><geom condim="1" size=".1" mass="1"/></default>
            <worldbody>
                <body pos="0 0 1" sleep="init">
                    <joint type="slide" axis="0 0 1"/><geom/>
                </body>
                <body pos="0 0 1.19" sleep="init">
                    <joint type="slide" axis="0 0 1"/><geom/>
                </body>
                <body pos="0 0 3" sleep="never">
                    <joint type="slide" axis="0 0 1"/><geom/>
                </body>
            </worldbody>
        </mujoco>"#;
        for (mut native, mut rust) in data_pairs("sleep.xml", xml) {
            native.forward();
            rust.forward().unwrap();
            assert_eq!(&native.qacc()[..2], &[0., 0.]);
            assert_eq!(native.contact_count(), 0);
            close(native.qacc(), rust.qacc());
            native.step();
            rust.step().unwrap();
            close(native.qpos(), rust.qpos());

            native
                .set_state(State::AppliedForce, &[1., 0., 0.])
                .unwrap();
            rust.set_state(State::AppliedForce, &[1., 0., 0.]).unwrap();
            native.forward();
            rust.forward().unwrap();
            assert_eq!(native.contact_count(), 1);
            assert!(native.qacc()[1] > 0.);
            close(native.qacc(), rust.qacc());

            native.reset();
            rust.reset();
            native.qpos_mut()[2] = -1.63;
            rust.qpos_mut()[2] = -1.63;
            native.forward();
            rust.forward().unwrap();
            assert_eq!(native.contact_count(), 2);
            close(native.qacc(), rust.qacc());

            native.reset();
            rust.reset();
            native.qpos_mut()[0] += 0.0001;
            rust.qpos_mut()[0] += 0.0001;
            native.forward();
            rust.forward().unwrap();
            assert_eq!(native.contact_count(), 1);
            close(native.qacc(), rust.qacc());
        }
    }

    #[test]
    fn sleeping_urdf_trees_use_dof_length_and_tolerance() {
        let urdf = r#"<robot name="sleep">
            <mujoco><option gravity="0 0 0" sleep_tolerance=".007">
                <flag sleep="enable" contact="disable"/>
            </option></mujoco>
            <link name="world"/>
            <link name="slider"><collision><geometry><sphere radius=".1"/></geometry></collision></link>
            <link name="hinge"><collision><geometry><sphere radius=".1"/></geometry></collision></link>
            <joint name="slide" type="prismatic">
                <parent link="world"/><child link="slider"/><axis xyz="1 0 0"/>
            </joint>
            <joint name="rotate" type="continuous">
                <parent link="world"/><child link="hinge"/><axis xyz="0 0 1"/>
            </joint>
        </robot>"#;
        for (mut native, mut rust) in data_pairs("sleep.urdf", urdf) {
            let velocity = [0.008, 0.06];
            native.qvel_mut().copy_from_slice(&velocity);
            rust.qvel_mut().copy_from_slice(&velocity);
            for _ in 0..9 {
                native.step();
                rust.step().unwrap();
                assert_eq!(native.qvel(), velocity);
                close(native.qvel(), rust.qvel());
                close(native.qpos(), rust.qpos());
            }
            native.step();
            rust.step().unwrap();
            assert_eq!(native.qvel(), &[0.008, 0.]);
            close(native.qvel(), rust.qvel());
            close(native.qpos(), rust.qpos());
            native.qvel_mut()[1] = 0.08;
            rust.qvel_mut()[1] = 0.08;
            native.step();
            rust.step().unwrap();
            assert_eq!(native.qvel(), &[0.008, 0.08]);
            close(native.qvel(), rust.qvel());
            close(native.qpos(), rust.qpos());
        }

        let accelerating = urdf.replace("gravity=\"0 0 0\"", "gravity=\".001 0 0\"");
        for (mut native, mut rust) in data_pairs("sleep.urdf", &accelerating) {
            for _ in 0..9 {
                native.step();
                rust.step().unwrap();
                close(native.qpos(), rust.qpos());
                close(native.qvel(), rust.qvel());
            }
            assert!(native.qvel()[0] > 0.);
            let position = native.qpos()[0];
            native.step();
            rust.step().unwrap();
            assert_eq!(native.qpos()[0], position);
            assert_eq!(native.qvel()[0], 0.);
            close(native.qpos(), rust.qpos());
            close(native.qvel(), rust.qvel());
        }
    }

    #[test]
    fn automatic_sleep_respects_actuated_and_connected_trees() {
        let xml = r#"<mujoco>
            <option gravity="0 0 0"><flag sleep="enable" contact="disable"/></option>
            <worldbody>
                <body sleep="allowed">
                    <joint name="allowed" type="slide"/><geom size=".1" mass="1"/>
                </body>
                <body>
                    <joint name="actuated" type="slide"/><geom size=".1" mass="1"/>
                </body>
                <body>
                    <joint name="connected" type="slide"/><geom size=".1" mass="1"/>
                </body>
            </worldbody>
            <equality><joint joint1="actuated" joint2="connected"/></equality>
            <actuator><motor joint="allowed"/><motor joint="actuated"/></actuator>
        </mujoco>"#;
        for (mut native, mut rust) in data_pairs("sleep.xml", xml) {
            let velocity = [0.0001; 3];
            native.qvel_mut().copy_from_slice(&velocity);
            rust.qvel_mut().copy_from_slice(&velocity);
            for _ in 0..15 {
                native.step();
                rust.step().unwrap();
                close(native.qpos(), rust.qpos());
                close(native.qvel(), rust.qvel());
            }
            close(native.qvel(), &[0., 0.0001, 0.0001]);
            native.ctrl_mut()[0] = 1.;
            rust.ctrl_mut()[0] = 1.;
            native.forward();
            rust.forward().unwrap();
            assert_eq!(native.actuator_force(), &[0., 0.]);
            close(native.actuator_force(), rust.actuator_force());
            native.qvel_mut()[0] = 0.1;
            rust.qvel_mut()[0] = 0.1;
            native.forward();
            rust.forward().unwrap();
            assert_eq!(native.actuator_force(), &[1., 0.]);
            close(native.actuator_force(), rust.actuator_force());
            close(native.qacc(), rust.qacc());
        }
    }

    #[test]
    fn sleeping_sensors_preserve_their_native_readings() {
        let xml = r#"<mujoco>
            <option gravity=".01 0 0"><flag sleep="enable" contact="disable"/></option>
            <worldbody>
                <body name="initial" pos="0 0 1" sleep="init">
                    <joint name="initial" type="slide" axis="1 0 0"/><geom size=".1" mass="1"/><site name="initial"/>
                </body>
                <body name="settling" pos="0 0 2">
                    <joint name="settling" type="slide" axis="1 0 0"/><geom size=".1" mass="1"/><site name="settling"/>
                </body>
            </worldbody>
            <sensor>
                <framelinacc objtype="site" objname="initial"/>
                <framelinacc objtype="site" objname="settling"/>
                <jointvel joint="settling"/>
                <jointvel joint="settling" nsample="4" delay=".004"/>
                <clock/>
                <user name="calls" dim="1" needstage="vel" objtype="site" objname="settling"/>
            </sensor>
        </mujoco>"#;
        for integrator in ["Euler", "RK4"] {
            let xml = xml.replace("<option ", &format!("<option integrator=\"{integrator}\" "));
            for (mut native, mut rust) in data_pairs("sleep.xml", &xml) {
                close(native.sensordata(), rust.sensordata());
                let mut native_calls = 0.;
                let mut rust_calls = 0.;
                let mut callback =
                    crate::user_sensor::UserSensorCallback::new(move |_, reading| {
                        native_calls += 1.;
                        reading[0] = native_calls;
                    });
                rust.set_user_sensor_callback(move |_, reading| {
                    rust_calls += 1.;
                    reading[0] = rust_calls;
                });
                for step in 0..14 {
                    native.step_with_user_sensors(Some(&mut callback)).unwrap();
                    rust.step().unwrap();
                    close(native.sensordata(), rust.sensordata());
                    close(native.qvel(), rust.qvel());
                    close(native.qpos(), rust.qpos());
                    close(native.qacc(), rust.qacc());
                    if step == 8 {
                        assert_eq!(native.sensordata()[6], 0.);
                        assert!(native.sensordata()[7] > 0.);
                        assert_eq!(native.sensordata()[9], 10.);
                    }
                }
                if integrator == "Euler" {
                    assert_eq!(native.sensordata()[7], 0.);
                } else {
                    // RK4 evaluates its next stage with the cached unconstrained acceleration.
                    assert!(native.sensordata()[7] > 0.);
                }
                native.qvel_mut()[1] = 0.05;
                rust.qvel_mut()[1] = 0.05;
                native
                    .forward_with_user_sensors(Some(&mut callback))
                    .unwrap();
                rust.forward().unwrap();
                assert_eq!(native.sensordata()[6], 0.05);
                close(native.sensordata(), rust.sensordata());
            }
        }
    }

    #[test]
    fn sleeping_contact_readings_are_cached_but_site_queries_stay_live() {
        let xml = r#"<mujoco>
            <option><flag sleep="enable"/></option>
            <worldbody>
                <geom name="floor" type="plane" size="0 0 .1" condim="1"/>
                <body name="sleeping" pos="0 0 .09" sleep="init">
                    <joint type="slide" axis="0 0 1"/>
                    <geom name="sphere" size=".1" mass="1" condim="1"/>
                    <site name="query" size=".2"/>
                </body>
                <body name="target" mocap="true" pos="0 0 1">
                    <geom size=".05" contype="0" conaffinity="0"/>
                </body>
            </worldbody>
            <sensor>
                <contact body1="sleeping" geom2="floor" data="found"/>
                <contact site="query" geom2="floor" data="found"/>
                <rangefinder site="query"/>
                <framepos objtype="site" objname="query" reftype="xbody" refname="target"/>
            </sensor>
        </mujoco>"#;
        for (mut native, mut rust) in data_pairs("sleep.xml", xml) {
            native.forward();
            rust.forward().unwrap();
            close(&native.sensordata()[..3], &[1., 0., 0.86]);
            close(native.sensordata(), rust.sensordata());
            native
                .set_state(State::MocapPosition, &[0., 0., 1.5])
                .unwrap();
            rust.set_state(State::MocapPosition, &[0., 0., 1.5])
                .unwrap();
            native.forward();
            rust.forward().unwrap();
            close(&native.sensordata()[..3], &[1., 0., 1.36]);
            close(native.sensordata(), rust.sensordata());
        }
    }

    #[test]
    fn elastic_flex_trees_sleep_as_a_discrete_island() {
        let xml = r#"<mujoco>
            <option integrator="INTEGRATOR" gravity="0 0 0" tolerance="1e-13">
                <flag sleep="enable" contact="disable"/>
            </option>
            <worldbody>
                <flexcomp name="sheet" type="grid" dim="2" count="2 2 1" spacing=".3 .3 .3" mass="1">
                    <elasticity young="30" poisson=".27" thickness=".04" elastic2d="stretch"/>
                </flexcomp>
            </worldbody>
        </mujoco>"#;
        for integrator in ["Euler", "discrete"] {
            for (mut native, mut rust) in
                data_pairs("flex_sleep.xml", &xml.replace("INTEGRATOR", integrator))
            {
                let mut same_velocity = vec![0.; native.qvel().len()];
                for joint in same_velocity.chunks_exact_mut(3) {
                    joint[0] = 0.0002;
                }
                native.qvel_mut().copy_from_slice(&same_velocity);
                rust.qvel_mut().copy_from_slice(&same_velocity);
                let mut force = vec![0.; same_velocity.len()];
                force[2] = 0.00001;
                native.set_state(State::AppliedForce, &force).unwrap();
                rust.set_state(State::AppliedForce, &force).unwrap();
                for _ in 0..12 {
                    native.step();
                    rust.step().unwrap();
                    assert_eq!(native.awake_tree_count(), 4);
                    close(native.qvel(), rust.qvel());
                }
                force[2] = 0.;
                native.set_state(State::AppliedForce, &force).unwrap();
                rust.set_state(State::AppliedForce, &force).unwrap();
                for _ in 0..10 {
                    native.step();
                    rust.step().unwrap();
                    close(native.qvel(), rust.qvel());
                    close(native.qpos(), rust.qpos());
                }
                assert_eq!(
                    native.awake_tree_count(),
                    if integrator == "discrete" { 0 } else { 4 }
                );
                native.qvel_mut()[0] = 0.02;
                rust.qvel_mut()[0] = 0.02;
                native.step();
                rust.step().unwrap();
                assert_eq!(native.awake_tree_count(), 4);
                close(native.qvel(), rust.qvel());
            }
        }
    }

    #[test]
    fn sleeping_flex_ignores_static_contact_until_hit_by_an_awake_tree() {
        let xml = r#"<mujoco>
            <option><flag sleep="enable"/></option>
            <worldbody>
                <geom type="plane" size="0 0 .1" condim="1"/>
                <body name="flexbody" pos="0 0 .035" sleep="init">
                    <joint type="slide" axis="0 0 1"/>
                    <inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>
                </body>
                <body pos="0 0 .4" sleep="never">
                    <joint type="slide" axis="0 0 1"/>
                    <geom size=".035" mass="1" condim="1"/>
                </body>
            </worldbody>
            <deformable>
                <flex name="line" body="flexbody" dim="1" radius=".04"
                      vertex="-.08 0 0 .08 0 0" element="0 1">
                    <contact condim="1"/>
                </flex>
            </deformable>
            <sensor><contact data="found" num="8"/></sensor>
        </mujoco>"#;
        for (mut native, mut rust) in data_pairs("flex_sleep_contact.xml", xml) {
            native.forward();
            rust.forward().unwrap();
            assert_eq!(native.awake_tree_count(), 1);
            assert_eq!(native.contact_count(), 0);
            close(native.sensordata(), rust.sensordata());
            native.qpos_mut()[1] = -0.305;
            rust.qpos_mut()[1] = -0.305;
            native.forward();
            rust.forward().unwrap();
            assert_eq!(native.awake_tree_count(), 2);
            assert!(native.contact_count() > 1);
            close(native.sensordata(), rust.sensordata());
        }
    }

    #[test]
    fn flex_equality_wakes_all_its_sleeping_trees() {
        let xml = r#"<mujoco>
            <option gravity=".01 0 0"><flag sleep="enable" contact="disable"/></option>
            <default><joint type="slide" axis="1 0 0"/><geom size=".03" mass="1"/></default>
            <worldbody>
                <body name="a" pos="0 0 0" sleep="init"><joint/><geom/></body>
                <body name="b" pos=".2 0 0" sleep="init"><joint/><geom/></body>
                <body name="c" pos="0 .4 0" sleep="init"><joint/><geom/></body>
                <body name="d" pos=".2 .4 0" sleep="init"><joint/><geom/></body>
            </worldbody>
            <deformable>
                <flex name="lines" body="a b c d" dim="1"
                      vertex="0 0 0 0 0 0 0 0 0 0 0 0" element="0 1 2 3"/>
            </deformable>
            <equality><flex flex="lines"/></equality>
        </mujoco>"#;
        for (mut native, mut rust) in data_pairs("flex_sleep_equality.xml", xml) {
            native.forward();
            rust.forward().unwrap();
            assert_eq!(native.awake_tree_count(), 0);
            close(native.qacc(), rust.qacc());
            let force = [0.1, 0., 0., 0.];
            native.set_state(State::AppliedForce, &force).unwrap();
            rust.set_state(State::AppliedForce, &force).unwrap();
            native.forward();
            rust.forward().unwrap();
            assert_eq!(native.awake_tree_count(), 4);
            assert!(native.qacc()[2] > 0.);
            close(native.qacc(), rust.qacc());
        }
    }

    #[test]
    fn passive_flex_contacts_join_sleep_islands_without_constraint_rows() {
        let xml = r#"<mujoco>
            <option integrator="discrete" gravity="0 0 0" tolerance="1e-13">
                <flag sleep="enable"/>
            </option>
            <worldbody>
                <flexcomp name="lower" type="grid" dim="2" count="2 2 1" spacing=".3 .3 .3"
                          radius=".015" mass="1">
                    <contact passive="true" margin=".009" selfcollide="none"/>
                </flexcomp>
                <flexcomp name="upper" type="grid" dim="2" count="2 2 1" spacing=".3 .3 .3"
                          radius=".015" mass="1" pos="0 0 .035">
                    <contact passive="true" margin=".009" selfcollide="none"/>
                </flexcomp>
            </worldbody>
        </mujoco>"#;
        for (mut native, mut rust) in data_pairs("passive_flex_sleep.xml", xml) {
            let dofs = native.qvel().len();
            for dof in (0..dofs).step_by(3) {
                native.qvel_mut()[dof] = 0.0002;
                rust.qvel_mut()[dof] = 0.0002;
            }
            let mut force = vec![0.; dofs];
            force[0] = 0.0000001;
            native.set_state(State::AppliedForce, &force).unwrap();
            rust.set_state(State::AppliedForce, &force).unwrap();
            native.forward();
            assert!(native.contact_count() > 0);
            for _ in 0..12 {
                native.step();
                rust.step().unwrap();
                assert_eq!(native.awake_tree_count(), 8);
                close(native.qvel(), rust.qvel());
            }
            force[0] = 0.;
            native.set_state(State::AppliedForce, &force).unwrap();
            rust.set_state(State::AppliedForce, &force).unwrap();
            for _ in 0..10 {
                native.step();
                rust.step().unwrap();
                close(native.qvel(), rust.qvel());
            }
            assert_eq!(native.awake_tree_count(), 0);
        }
    }
}
