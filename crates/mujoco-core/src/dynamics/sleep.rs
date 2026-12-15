use std::ops::Range;

use super::{Data, Integrator, Model, Pose};
use crate::{
    SensorStage,
    mjcf::{EqualityKind, EqualityTargets, SleepPolicy, Transmission},
    simulation::EvaluationCallbacks,
};

const MIN_AWAKE_STEPS: u8 = 10;

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Awake(u8),
    // The shared tree index identifies all trees that went to sleep together.
    Asleep(usize),
}

#[derive(Clone)]
struct Tree {
    policy: SleepPolicy,
    state: State,
    dofs: Range<usize>,
    bodies: Vec<usize>,
}

#[derive(Clone)]
pub(super) struct Sleep {
    trees: Vec<Tree>,
    dof_tree: Vec<usize>,
    sleeping_poses: Vec<Pose>,
    smooth_acceleration: Vec<f64>,
    asleep: usize,
    // None means always evaluated. Some(empty) means a two-site actuator
    // has only static targets and is skipped while sleep filtering is active.
    actuator_trees: Vec<Option<Vec<usize>>>,
    tendon_trees: Vec<(usize, Vec<usize>)>,
    flex_trees: Vec<Vec<usize>>,
    nonmetric_flex_tree: Vec<bool>,
    pub(super) passive_contact_roots: Vec<Vec<usize>>,
}

impl Sleep {
    pub(super) fn new(model: &Model, roots: &[usize]) -> Option<Self> {
        if !model.sleep {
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
            let root = roots[first.dof];
            let tree = if root == first.dof {
                trees.push(Tree {
                    policy: body.sleep,
                    state: State::Awake(0),
                    dofs: dofs.clone(),
                    bodies: Vec::new(),
                });
                trees.len() - 1
            } else {
                let tree = dof_tree[root];
                trees[tree].dofs.end = dofs.end;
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
        let tendon_trees: Vec<_> = model
            .tendons
            .iter()
            .zip(&tendon_dofs)
            .map(|(tendon, dofs)| match tendon.compiled_trees {
                Some((count, ids)) if count <= 2 => {
                    (count, ids.into_iter().take(count).map(|id| id as usize).collect())
                }
                Some((count, _)) => (count, unique_trees(&tendon.columns(model))),
                None => {
                    let trees = unique_trees(dofs);
                    (trees.len(), trees)
                }
            })
            .collect();
        let actuator_trees = model
            .actuators
            .iter()
            .map(|actuator| {
                if let crate::ActuatorTransmission::Tendon(id) = actuator.transmission {
                    let (count, trees) = &tendon_trees[id];
                    return (1..=2).contains(count).then(|| trees.clone());
                }
                let (dofs, mocap) =
                    model.actuator_sleep_targets(actuator.transmission, |id| tendon_dofs[id].clone());
                let trees = unique_trees(&dofs);
                let two_site = matches!(
                    actuator.transmission,
                    crate::ActuatorTransmission::SliderCrank { .. }
                        | crate::ActuatorTransmission::SiteOrientation { .. }
                );
                (!mocap && (two_site || !trees.is_empty())).then_some(trees)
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
            sleeping_poses: vec![Pose::identity(); model.bodies.len()],
            smooth_acceleration: vec![0.; model.nv],
            asleep: 0,
            actuator_trees,
            tendon_trees,
            flex_trees,
            nonmetric_flex_tree,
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

    fn wake_contact_pair(&mut self, model: &Model, bodies: [usize; 2], before: &[State]) -> bool {
        let trees = bodies.map(|body| self.body_tree(model, body));
        let states = trees.map(|tree| tree.map(|tree| before[tree]));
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
        let (count, trees) = &self.tendon_trees[id];
        (*count != 0).then(|| {
            *count <= 2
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
        self.flex_has_awake_dofs(model, flex)
            || (!model.bodies[body].ancestors.is_empty()
                && self
                    .sleep
                    .as_ref()
                    .is_none_or(|sleep| !sleep.body_asleep(model, body)))
    }

    pub(super) fn flexes_can_collide(&self, model: &Model, flexes: [usize; 2]) -> bool {
        flexes.iter().any(|&id| self.flex_has_awake_dofs(model, id))
    }

    fn flex_has_awake_dofs(&self, model: &Model, id: usize) -> bool {
        if let Some(sleep) = &self.sleep {
            return sleep.awake_flex_roots(id).next().is_some();
        }
        let flex = &model.flexes[id];
        flex.attachment_bodies()
            .any(|body| !model.bodies[body].ancestors.is_empty())
            || flex.twist_joints().next().is_some()
    }

    pub(super) fn check_sleeping_contact_rows(
        &self,
        model: &Model,
        contacts: &[super::sensors::ContactLoad],
    ) -> Result<(), String> {
        use crate::ContactSide::*;
        let Some(sleep) = self.sleep.as_ref().filter(|sleep| sleep.has_sleepers()) else {
            return Ok(());
        };
        if !model.constraints_enabled || !model.contacts.enabled {
            return Ok(());
        }
        for (id, contact) in contacts.iter().enumerate() {
            if contact.excluded || contact.snapshot.passive_flex {
                continue;
            }
            let sides = contact.snapshot.sides;
            let both_geoms = sides.iter().all(|side| matches!(side, Geom(_)));
            for (side, body) in sides.into_iter().zip(contact.bodies) {
                if sleep.body_asleep(model, body) {
                    match side {
                        Geom(geom) if both_geoms => {
                            return Err(format!("contact {id} involves sleeping geom {geom}"));
                        }
                        FlexVertex { flex, .. } | FlexElement { flex, .. } => {
                            return Err(format!("contact {id} involves sleeping flex {flex}"));
                        }
                        Geom(_) => {}
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn flex_asleep(&self, id: usize) -> bool {
        self.sleep.as_ref().is_some_and(|sleep| {
            sleep.has_sleepers()
                && !sleep.flex_trees[id].is_empty()
                && sleep.awake_flex_roots(id).next().is_none()
        })
    }

    pub(super) fn wake_tendon_trees(&mut self, model: &Model) -> bool {
        let Some(sleep) = self.sleep.as_mut().filter(|sleep| sleep.has_sleepers()) else {
            return false;
        };
        // Tendon lengths were computed using the current awake set. A tree
        // woken in this sweep cannot make another tendon eligible until its
        // kinematics have been evaluated.
        let awake_steps: Vec<_> = sleep
            .trees
            .iter()
            .map(|tree| match tree.state {
                State::Awake(steps) => Some(steps),
                State::Asleep(_) => None,
            })
            .collect();
        let mut woke = false;
        for (id, tendon) in model.tendons.iter().enumerate() {
            let count = sleep.tendon_trees[id].0;
            if count < 2 {
                continue;
            }
            let length = self.tendons[id].length;
            let constrained = count == 2
                && model.constraints_enabled
                && ((model.friction_loss_enabled && tendon.friction_loss > 0.)
                    || (model.limits_enabled
                        && tendon.range.is_some_and(|[lo, hi]| {
                            (length - lo).min(hi - length) < tendon.limit.margin
                        })));
            let metric = model.integrator == Integrator::Discrete
                && model.tendon_has_metric_terms(id);
            if !constrained && !metric {
                continue;
            }
            let steps = sleep.tendon_trees[id].1
                .iter()
                .filter_map(|&tree| awake_steps[tree])
                .min();
            if let Some(steps) = steps {
                for index in 0..sleep.tendon_trees[id].1.len() {
                    woke |= sleep.wake(sleep.tendon_trees[id].1[index], steps);
                }
            }
        }
        woke
    }

    pub(super) fn wake_equalities(&mut self, model: &Model) -> bool {
        if model.equalities.is_empty() {
            return false;
        }
        let Some(sleep) = self.sleep.as_mut().filter(|sleep| sleep.has_sleepers()) else {
            return false;
        };
        // The wake flags are published after the entire equality pass.
        let states: Vec<_> = sleep.trees.iter().map(|tree| tree.state).collect();
        let mut woke = false;
        for (equality, active) in model.equalities.iter().zip(&self.equality_active) {
            if !active {
                continue;
            }
            let flex = match &equality.kind {
                EqualityKind::FlexEdges(flex) | EqualityKind::FlexStrain { flex, .. } => *flex,
                kind => {
                    let trees = match kind {
                        EqualityKind::Spatial { targets, .. } => {
                            let bodies = match targets {
                                EqualityTargets::Bodies { ids, .. } => *ids,
                                EqualityTargets::Sites(ids) => ids.map(|id| model.sites[id].body),
                            };
                            bodies.map(|body| {
                                let tree = sleep.body_tree(model, body);
                                let mocap =
                                    model.bodies[model.bodies[body].weld].mocap_id.is_some();
                                (tree, mocap)
                            })
                        }
                        EqualityKind::Scalar {
                            first: Transmission::Joint(first),
                            second: Some(Transmission::Joint(second)),
                            ..
                        } => [*first, *second]
                            .map(|id| (Some(sleep.dof_tree[model.joints[id].dof]), false)),
                        _ => continue,
                    };
                    let endpoints = trees.map(|(tree, mocap)| {
                        tree.map(|tree| states[tree])
                            .or_else(|| mocap.then_some(State::Awake(0)))
                    });
                    for side in 0..2 {
                        if let (Some(tree), Some(State::Asleep(group)), Some(other)) =
                            (trees[side].0, endpoints[side], endpoints[1 - side])
                            && other != State::Asleep(group)
                        {
                            woke |= sleep.wake(tree, 0);
                        }
                    }
                    continue;
                }
            };
            let steps = sleep.flex_trees[flex]
                .iter()
                .filter_map(|&tree| match states[tree] {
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
            sleep.actuator_trees[id].as_ref().is_some_and(|trees| {
                trees
                    .iter()
                    .all(|&tree| matches!(sleep.trees[tree].state, State::Asleep(_)))
            })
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
            self.smooth_acceleration.fill(0.);
            self.smooth_force.fill(0.);
            self.physical_smooth_force.fill(0.);
        }
        // The first forward evaluation regenerates rows using the initial sleep states.
        self.contacts.clear();
        self.constraints.clear();
        self.jacobian.clear();
        self.constraint_islands_prepared = false;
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
                    || tree.bodies.iter().any(|&body| {
                        if model.bodies[body].joints.is_empty() {
                            return false;
                        }
                        let pose = self.body_poses[body];
                        let saved = sleep.sleeping_poses[body];
                        pose.translation != saved.translation
                            || pose.rotation.quaternion() != saved.rotation.quaternion()
                    })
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

    pub(super) fn explicit_contact_is_awake(&self, model: &Model, bodies: [usize; 2]) -> bool {
        !model.sleep
            || bodies.into_iter().any(|body| {
                model.bodies[model.bodies[body].weld].mocap_id.is_some()
                    || (!model.bodies[body].ancestors.is_empty()
                        && self
                            .sleep
                            .as_ref()
                            .is_none_or(|sleep| !sleep.body_asleep(model, body)))
            })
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
        let states: Vec<_> = sleep.trees.iter().map(|tree| tree.state).collect();
        for contact in &self.contact_loads {
            woke |= sleep.wake_contact_pair(model, contact.bodies, &states);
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
        let result = self.evaluate_forward(
            model,
            callbacks,
            crate::ForwardSkip::None,
            Some(SensorStage::Velocity),
        );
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
            for &body in &tree.bodies {
                sleep.sleeping_poses[body] = self.body_poses[body];
            }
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
    fn imported_tendon_sleep_uses_compiled_tree_membership() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::backends::native::Model as NativeModel;
        let assets = crate::Assets::new();
        let xml = r#"<mujoco>
            <option gravity="0 0 0"><flag sleep="enable"/></option>
            <worldbody>
                <body sleep="init"><joint name="j" type="slide" ref=".2"/><geom size=".1"/></body>
                <body sleep="never" pos="2 0 0"><freejoint/><geom size=".1"/></body>
            </worldbody>
            <tendon><fixed name="t"><joint joint="j" coef="2"/></fixed></tendon>
        </mujoco>"#;
        let source = NativeModel::from_xml(xml, &assets).unwrap();
        let mut bytes = source.to_hermetic_mjb().unwrap();
        let image = crate::mjb_bundle::File::read(&bytes).unwrap();
        let count = image.arrays["tendon_treenum"].as_ptr() as usize - bytes.as_ptr() as usize;
        let ids = image.arrays["tendon_treeid"].as_ptr() as usize - bytes.as_ptr() as usize;
        for expected in [0., 0.4] {
            let native_model = NativeModel::from_bytes("sleep.mjb", &bytes, &assets).unwrap();
            let rust_model = crate::Model::from_bytes("sleep.mjb", &bytes, &assets).unwrap();
            let mut native = native_model.make_data().unwrap();
            let mut rust = rust_model.make_data().unwrap();
            native.forward().unwrap();
            rust.forward().unwrap();
            assert_eq!(native.sleep_status().tree_awake, [false, true]);
            assert_eq!(rust.sleep_status().tree_awake, [false, true]);
            close(&native.ten_length(), &[expected]);
            close(&native.ten_length(), &rust.ten_length());
            bytes[count..count + 4].copy_from_slice(&0_i32.to_le_bytes());
            bytes[ids..ids + 4].copy_from_slice(&(-1_i32).to_le_bytes());
        }
    }

    #[test]
    fn static_slider_crank_transmission_updates_when_all_trees_are_awake() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option><flag sleep="enable"/></option>
            <worldbody>
                <site name="crank" pos=".1 0 .1"/><site name="slider"/>
                <body sleep="never" pos="2 0 0"><freejoint/><geom size=".1"/></body>
            </worldbody>
            <actuator>
                <general cranksite="crank" slidersite="slider" cranklength=".5"/>
            </actuator>
        </mujoco>"#;
        let assets = crate::Assets::new();
        let native_model = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
        let rust_model = crate::Model::from_xml(xml, &assets).unwrap();
        let mut native = native_model.make_data().unwrap();
        let mut rust = rust_model.make_data().unwrap();
        native.ctrl_mut()[0] = 2.;
        rust.ctrl_mut()[0] = 2.;
        native.forward().unwrap();
        rust.forward().unwrap();
        assert!(native.actuator_length()[0].abs() > 0.1);
        close(&native.actuator_length(), &rust.actuator_length());
        close(native.actuator_force(), &[0.]);
        close(native.actuator_force(), rust.actuator_force());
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
    fn imported_dof_length_controls_tree_sleep() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::backends::native::Model as NativeModel;
        let xml = r#"<mujoco>
            <option gravity="0 0 0" sleep_tolerance=".001">
                <flag sleep="enable" contact="disable"/>
            </option>
            <worldbody>
                <body sleep="allowed"><joint type="slide"/><geom size=".1"/></body>
                <body sleep="allowed"><joint type="slide"/><geom size=".1"/></body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let model = NativeModel::from_xml(xml, &assets).unwrap();
        let mut bytes = model.to_hermetic_mjb().unwrap();
        let image = crate::mjb_bundle::File::read(&bytes).unwrap();
        let offset = image.arrays["dof_length"].as_ptr() as usize - bytes.as_ptr() as usize;
        bytes[offset..offset + 8].copy_from_slice(&0.1_f64.to_le_bytes());

        let native = NativeModel::from_bytes("sleep.mjb", &bytes, &assets).unwrap();
        let rust = Model::from_bytes("sleep.mjb", &bytes, &assets).unwrap();
        let reexported = NativeModel::from_bytes(
            "reexported.mjb",
            &rust.to_hermetic_mjb().unwrap(),
            &assets,
        )
        .unwrap();
        for reference in [native, reexported] {
            let mut native = reference.make_data().unwrap();
            let mut rust = rust.make_data().unwrap();
            native.qvel_mut().fill(0.002);
            rust.qvel_mut().fill(0.002);
            for _ in 0..15 {
                native.step().unwrap();
                rust.step().unwrap();
                close(native.qvel(), rust.qvel());
            }
            assert_eq!(native.qvel(), &[0., 0.002]);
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
    fn velocity_stage_preserves_passive_forces_until_position_stage_wakes_tree() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option gravity="0 0 0"><flag sleep="enable" contact="disable"/></option>
            <worldbody>
                <body sleep="init">
                    <joint type="slide" damping="2" stiffness="3" springref=".1"/>
                    <geom size=".1" mass="1"/>
                </body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        native.forward().unwrap();
        rust.forward().unwrap();
        let cached = native.qfrc_passive()[0];
        close(native.qfrc_passive(), rust.qfrc_passive());
        native.qvel_mut()[0] = 0.2;
        rust.qvel_mut()[0] = 0.2;
        native.fwd_velocity().unwrap();
        rust.fwd_velocity().unwrap();
        assert_eq!(native.qfrc_passive(), &[cached]);
        close(native.qfrc_passive(), rust.qfrc_passive());
        native
            .forward_skip(crate::ForwardSkip::Position, true)
            .unwrap();
        rust.forward_skip(crate::ForwardSkip::Position, true)
            .unwrap();
        assert_eq!(native.qfrc_passive(), &[cached]);
        close(native.qfrc_passive(), rust.qfrc_passive());
        let sleeping = native.sleep_status();
        let skip = crate::DynamicsSkip::Position;
        let expected = native.inverse_skip(&[0.], skip, true).unwrap();
        let actual = rust.inverse_skip(&[0.], skip, true).unwrap();
        assert_eq!(native.sleep_status(), sleeping);
        assert_eq!(rust.sleep_status(), sleeping);
        assert_eq!(native.qfrc_passive(), &[cached]);
        close(native.qfrc_passive(), rust.qfrc_passive());
        close(&expected, &actual);

        let expected = native.inverse_dynamics(&[0.]).unwrap();
        let actual = rust.inverse_dynamics(&[0.]).unwrap();
        assert_ne!(native.sleep_status(), sleeping);
        assert_eq!(rust.sleep_status(), native.sleep_status());
        assert_ne!(native.qfrc_passive(), &[cached]);
        close(native.qfrc_passive(), rust.qfrc_passive());
        close(&expected, &actual);
    }

    #[test]
    fn tendon_wake_sweep_uses_awake_state_from_kinematics() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option gravity="0 0 0" jacobian="dense">
                <flag sleep="enable" contact="disable"/>
            </option>
            <worldbody>
                <body sleep="init"><joint name="a" type="slide"/><geom size=".1"/></body>
                <body sleep="init"><joint name="b" type="slide" ref=".4"/><geom size=".1"/></body>
                <body sleep="init"><joint name="c" type="slide" ref=".4"/><geom size=".1"/></body>
            </worldbody>
            <tendon>
                <fixed limited="true" range=".3 .5">
                    <joint joint="a" coef="1"/><joint joint="b" coef="1"/>
                </fixed>
                <fixed limited="true" range=".7 .9">
                    <joint joint="b" coef="1"/><joint joint="c" coef="1"/>
                </fixed>
            </tendon>
        </mujoco>"#;
        let assets = Assets::new();
        let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        assert_eq!(native.sleep_status().tree_awake, [false, false, false]);
        native.qpos_mut()[0] = 0.3;
        rust.qpos_mut()[0] = 0.3;
        native.fwd_kinematics().unwrap();
        rust.fwd_kinematics().unwrap();
        assert_eq!(native.sleep_status().tree_awake, [true, true, false]);
        assert_eq!(rust.sleep_status(), native.sleep_status());
        close(&native.ten_length(), &rust.ten_length());

        native.reset();
        rust.reset();
        native.qpos_mut()[0] = 0.3;
        rust.qpos_mut()[0] = 0.3;
        native.forward().unwrap();
        rust.forward().unwrap();
        assert_eq!(native.sleep_status().tree_awake, [true, true, false]);
        assert_eq!(rust.sleep_status(), native.sleep_status());
        close(&native.ten_length(), &rust.ten_length());
    }

    #[test]
    fn velocity_stage_keeps_tendon_jacobian_at_last_position_stage() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option gravity="0 0 0"><flag sleep="enable" contact="disable"/></option>
            <worldbody>
                <body sleep="init">
                    <joint name="a" type="slide"/>
                    <geom size=".1" mass="1"/>
                </body>
                <body sleep="init">
                    <joint name="b" type="slide" ref=".4"/>
                    <geom size=".1" mass="1"/>
                </body>
            </worldbody>
            <tendon>
                <fixed><joint joint="b" coef="2"/></fixed>
                <fixed limited="true" range=".7 .9">
                    <joint joint="a" coef="1"/><joint joint="b" coef="2"/>
                </fixed>
            </tendon>
        </mujoco>"#;
        let assets = Assets::new();
        let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        assert_eq!(native.sleep_status().tree_awake, [false, false]);
        native.qpos_mut()[0] = 0.3;
        rust.qpos_mut()[0] = 0.3;
        native.fwd_kinematics().unwrap();
        rust.fwd_kinematics().unwrap();
        assert_eq!(native.sleep_status().tree_awake, [true, true]);
        assert_eq!(rust.sleep_status(), native.sleep_status());
        let cached = native.tendon_jacobian();
        assert!(cached.row(0).unwrap().is_empty());
        assert_eq!(rust.tendon_jacobian(), native.tendon_jacobian());
        native.qvel_mut()[1] = 0.2;
        rust.qvel_mut()[1] = 0.2;
        native.fwd_velocity().unwrap();
        rust.fwd_velocity().unwrap();
        assert_eq!(native.tendon_jacobian(), cached);
        assert_eq!(rust.tendon_jacobian(), cached);
        close(&native.ten_velocity(), &[0., 0.4]);
        close(&native.ten_velocity(), &rust.ten_velocity());
    }

    #[test]
    fn sleeping_spatial_tendon_skips_armature_bias_until_wake() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option gravity="0 0 0"><flag sleep="enable" contact="disable"/></option>
            <worldbody>
                <body sleep="ANCHOR_SLEEP">
                    <joint type="slide" axis="1 0 0"/>
                    <geom size=".1" mass="1"/>
                    <site name="anchor"/>
                </body>
                <body sleep="init" pos="1 0 0">
                    <joint type="slide" axis="1 0 0"/>
                    <joint type="slide" axis="0 1 0"/>
                    <geom size=".1" mass="1"/>
                    <site name="tip"/>
                </body>
            </worldbody>
            <tendon><spatial armature=".7"><site site="anchor"/><site site="tip"/></spatial></tendon>
        </mujoco>"#;
        let assets = Assets::new();
        for anchor_sleep in ["init", "never"] {
            let xml = xml.replace("ANCHOR_SLEEP", anchor_sleep);
            let native = crate::backends::native::Model::from_xml(&xml, &assets).unwrap();
            let rust = Model::from_xml(&xml, &assets).unwrap();
            let mut native = native.make_data().unwrap();
            let mut rust = rust.make_data().unwrap();
            native.forward().unwrap();
            rust.forward().unwrap();
            native.qvel_mut()[2] = 0.5;
            rust.qvel_mut()[2] = 0.5;
            native.fwd_velocity().unwrap();
            rust.fwd_velocity().unwrap();
            let body = crate::ObjectType::Body;
            assert_eq!(native.object_velocity(body, 2, false), Some([0.; 6]));
            assert_eq!(rust.object_velocity(body, 2, false), Some([0.; 6]));
            close(native.qfrc_bias(), &[0.; 3]);
            close(native.qfrc_bias(), rust.qfrc_bias());

            native.forward().unwrap();
            rust.forward().unwrap();
            assert!(native.sleep_status().tree_awake[1]);
            let anchor_bias = if native.sleep_status().tree_awake[0] { -0.175 } else { 0. };
            close(native.qfrc_bias(), &[anchor_bias, 0.175, 0.]);
            close(native.qfrc_bias(), rust.qfrc_bias());

            let skip = crate::DynamicsSkip::Position;
            let expected = native.inverse_skip(&[0.; 3], skip, true).unwrap();
            let actual = rust.inverse_skip(&[0.; 3], skip, true).unwrap();
            close(&expected, &[-0.175, 0.175, 0.]);
            close(&expected, &actual);
        }
    }

    #[test]
    fn inverse_skip_uses_zero_spatial_velocity_for_sleeping_free_body() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option gravity="0 0 0" integrator="discrete">
                <flag sleep="enable" contact="disable"/>
            </option>
            <worldbody>
                <body sleep="init">
                    <freejoint/><geom type="box" size=".1 .2 .3" mass="1"/>
                </body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        native.forward().unwrap();
        rust.forward().unwrap();
        let angular_velocity = [2., 3., 4.];
        native.qvel_mut()[3..].copy_from_slice(&angular_velocity);
        rust.qvel_mut()[3..].copy_from_slice(&angular_velocity);
        let acceleration = [0., 0., 0., 0.4, 0.5, 0.6];
        let skip = crate::DynamicsSkip::Position;
        let expected = native.inverse_skip(&acceleration, skip, true).unwrap();
        let actual = rust.inverse_skip(&acceleration, skip, true).unwrap();
        assert_eq!(native.sleep_status().tree_awake, [false]);
        assert_eq!(rust.sleep_status(), native.sleep_status());
        close(&expected, &actual);
        close(native.qfrc_bias(), rust.qfrc_bias());

        let expected = native.inverse_dynamics(&acceleration).unwrap();
        let actual = rust.inverse_dynamics(&acceleration).unwrap();
        assert_eq!(native.sleep_status().tree_awake, [true]);
        assert_eq!(rust.sleep_status(), native.sleep_status());
        close(&expected, &actual);
    }

    #[test]
    fn constraint_stage_matches_discrete_free_body_with_sleeping_dofs() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option gravity="0 0 0" integrator="discrete">
                <flag sleep="enable" contact="disable"/>
            </option>
            <worldbody>
                <body sleep="init"><freejoint/><geom size=".1" mass="1"/></body>
                <body sleep="never"><freejoint/><geom size=".1" mass="1"/></body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        native.forward().unwrap();
        rust.forward().unwrap();
        let mut wrenches = [0.; 18];
        wrenches[6] = 1.;
        wrenches[12] = 2.;
        native.set_state(State::AppliedBodyWrench, &wrenches).unwrap();
        rust.set_state(State::AppliedBodyWrench, &wrenches).unwrap();
        native.fwd_acceleration().unwrap();
        rust.fwd_acceleration().unwrap();
        close(native.qacc_smooth(), rust.qacc_smooth());
        native.fwd_constraint().unwrap();
        rust.fwd_constraint().unwrap();
        assert_eq!(native.sleep_status().tree_awake, [false, true]);
        assert_eq!(rust.sleep_status(), native.sleep_status());
        close(native.qacc(), rust.qacc());
        close(&native.qacc()[..6], &[0.; 6]);
        close(&native.qacc()[6..], &[2., 0., 0., 0., 0., 0.]);

        native.forward().unwrap();
        rust.forward().unwrap();
        assert_eq!(native.sleep_status().tree_awake, [true, true]);
        close(&native.qacc()[..6], &[1., 0., 0., 0., 0., 0.]);
        close(native.qacc(), rust.qacc());
    }

    #[test]
    fn acceleration_stage_keeps_sleeping_smooth_force_cached() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option gravity="0 0 0" integrator="INTEGRATOR">
                <flag sleep="enable" contact="disable"/>
            </option>
            <worldbody>
                <body sleep="init">
                    <joint type="slide" stiffness="3" springref=".1"/>
                    <geom size=".1" mass="1"/>
                </body>
                <body sleep="never">
                    <joint type="slide"/>
                    <geom size=".1" mass="1"/>
                </body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        for integrator in ["Euler", "discrete"] {
            let xml = xml.replace("INTEGRATOR", integrator);
            let native = crate::backends::native::Model::from_xml(&xml, &assets).unwrap();
            let rust = Model::from_xml(&xml, &assets).unwrap();
            let mut native = native.make_data().unwrap();
            let mut rust = rust.make_data().unwrap();
            native.forward().unwrap();
            rust.forward().unwrap();
            let cached = native.qfrc_smooth()[0];
            close(native.qfrc_smooth(), rust.qfrc_smooth());
            native.set_state(State::AppliedForce, &[1., 2.]).unwrap();
            rust.set_state(State::AppliedForce, &[1., 2.]).unwrap();
            native.fwd_acceleration().unwrap();
            rust.fwd_acceleration().unwrap();
            close(native.qfrc_smooth(), &[cached, 2.]);
            close(native.qfrc_smooth(), rust.qfrc_smooth());
            close(native.qacc_smooth(), rust.qacc_smooth());
            native.forward().unwrap();
            rust.forward().unwrap();
            close(native.qfrc_smooth(), &[1.3, 2.]);
            close(native.qfrc_smooth(), rust.qfrc_smooth());
        }
    }

    #[test]
    fn forward_preserves_passive_cache_for_trees_that_stay_asleep() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option gravity="0 0 0"><flag sleep="enable" contact="disable"/></option>
            <worldbody>
                <body sleep="init">
                    <joint type="slide" stiffness="4" springyield=".1"/>
                    <geom size=".1" mass="1"/>
                </body>
                <body sleep="init">
                    <joint type="slide" damping="2"/>
                    <geom size=".1" mass="1"/>
                </body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        native.forward().unwrap();
        rust.forward().unwrap();
        native.set_state(State::Plastic, &[0.5]).unwrap();
        rust.set_state(State::Plastic, &[0.5]).unwrap();
        native.qvel_mut()[1] = 0.2;
        rust.qvel_mut()[1] = 0.2;
        native.forward().unwrap();
        rust.forward().unwrap();
        assert_eq!(native.sleep_status().tree_awake, [false, true]);
        assert_eq!(rust.sleep_status(), native.sleep_status());
        close(native.qfrc_passive(), &[0., -0.4]);
        close(native.qfrc_passive(), rust.qfrc_passive());

        native.qvel_mut()[0] = 0.1;
        rust.qvel_mut()[0] = 0.1;
        native.forward().unwrap();
        rust.forward().unwrap();
        assert_eq!(native.sleep_status().tree_awake, [true, true]);
        close(native.qfrc_passive(), &[2., -0.4]);
        close(native.qfrc_passive(), rust.qfrc_passive());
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
    fn tendon_limit_wakes_bodies_named_by_zero_weight_terms() {
        let xml = r#"<mujoco><option gravity=".1 0 0"><flag sleep="enable"/></option>
            <default><joint type="slide" axis="1 0 0"/><geom size=".1" mass="1" contype="0" conaffinity="0"/></default>
            <worldbody>
                <body sleep="init"><joint name="a"/><geom/></body>
                <body sleep="init" pos="1 0 0"><joint name="b"/><geom/></body>
            </worldbody><tendon>
                <fixed range="-.1 .1"><joint joint="a" coef="1"/><joint joint="b" coef="0"/></fixed>
            </tendon></mujoco>"#;
        for (mut native, mut rust) in data_pairs("sleep-tendon-limit.xml", xml) {
            for (position, awake) in [(0.05, 1), (0.2, 2)] {
                native.qpos_mut()[0] = position;
                rust.qpos_mut()[0] = position;
                native.forward();
                rust.forward().unwrap();
                assert_eq!(native.awake_tree_count(), awake);
                close(native.qacc(), rust.qacc());
            }
        }
    }

    #[test]
    fn enabling_equalities_wakes_separate_sleeping_islands_and_mocap_welds() {
        for (second, equality, expected_awake) in [
            (
                r#"<body name="two" pos="1 0 0" sleep="init"><joint name="j2"/><geom/></body>"#,
                r#"<joint joint1="j1" joint2="j2" active="false"/>"#,
                2,
            ),
            (
                r#"<body name="two" mocap="true"/>"#,
                r#"<weld body1="one" body2="two" active="false"/>"#,
                1,
            ),
        ] {
            let xml = format!(
                r#"<mujoco>
                <option gravity=".1 0 0"><flag sleep="enable" contact="disable"/></option>
                <default><joint type="slide" axis="1 0 0"/><geom size=".1" mass="1"/></default>
                <worldbody>
                    <body name="one" sleep="init"><joint name="j1"/><geom/></body>
                    {second}
                </worldbody>
                <equality>{equality}</equality>
                </mujoco>"#
            );
            for (mut native, mut rust) in data_pairs("wake-equality.xml", &xml) {
                native.forward();
                rust.forward().unwrap();
                assert_eq!(native.awake_tree_count(), 0);
                close(native.qacc(), rust.qacc());
                if expected_awake == 1 {
                    native
                        .set_state(State::MocapPosition, &[0.02, 0., 0.])
                        .unwrap();
                    rust.set_state(State::MocapPosition, &[0.02, 0., 0.])
                        .unwrap();
                }
                native.set_state(State::EqualityActive, &[1.]).unwrap();
                rust.set_state(State::EqualityActive, &[1.]).unwrap();
                native.forward();
                rust.forward().unwrap();
                assert_eq!(native.awake_tree_count(), expected_awake);
                assert!(rust.qacc()[0] > 0.);
                close(native.qacc(), rust.qacc());
            }
        }
    }

    #[test]
    fn active_equalities_wake_trees_without_creating_disabled_rows() {
        let xml = r#"<mujoco>
            <option gravity="0 0 0"><flag sleep="enable" contact="disable" FLAG="disable"/></option>
            <default><joint type="slide"/><geom size=".1"/></default>
            <worldbody>
                <body sleep="init"><joint name="a"/><geom/></body>
                <body sleep="init" pos="1 0 0"><joint name="b"/><geom/></body>
            </worldbody>
            <equality><joint joint1="a" joint2="b" active="false"/></equality>
        </mujoco>"#;
        for flag in ["equality", "constraint"] {
            for (mut native, mut rust) in data_pairs("wake-disabled.xml", &xml.replace("FLAG", flag)) {
                assert_eq!(native.awake_tree_count(), 0);
                assert_eq!(rust.sleep_status().tree_awake, [false, false]);
                native.set_state(State::EqualityActive, &[1.]).unwrap();
                rust.set_state(State::EqualityActive, &[1.]).unwrap();
                native.forward();
                rust.forward().unwrap();
                assert_eq!(native.awake_tree_count(), 2);
                assert_eq!(rust.sleep_status().tree_awake, [true, true]);
                assert!(native.efc_force().is_empty());
                assert_eq!(rust.nefc(), 0);
            }
        }
    }

    #[test]
    fn flex_collision_wakes_tree_before_equality_pass() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option gravity="0 0 0"><flag sleep="enable" equality="disable"/></option>
            <default><joint type="slide" axis="0 0 1"/><geom size=".05" mass="1"/></default>
            <worldbody>
                <body sleep="never" pos="0 0 .4"><joint/><geom/></body>
                <body name="flex" sleep="init"><joint name="b"/><geom contype="0" conaffinity="0"/></body>
                <body name="far" sleep="init" pos="1 0 0"><joint name="c"/><geom contype="0" conaffinity="0"/></body>
            </worldbody>
            <deformable>
                <flex name="line" body="flex" dim="1" radius=".04"
                      vertex="-.1 0 0 .1 0 0" element="0 1"/>
                <flex name="link" body="flex far" dim="1" element="0 1">
                    <contact contype="0" conaffinity="0"/>
                </flex>
            </deformable>
            <equality><flex flex="link"/></equality>
        </mujoco>"#;
        let assets = Assets::new();
        let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        for position_only in [true, false] {
            native.reset();
            rust.reset();
            assert_eq!(native.sleep_status().tree_awake, [true, false, false]);
            native.qpos_mut()[0] = -0.34;
            rust.qpos_mut()[0] = -0.34;
            if position_only {
                native.fwd_position().unwrap();
                rust.fwd_position().unwrap();
            } else {
                native.forward().unwrap();
                rust.forward().unwrap();
            }
            assert_eq!(native.sleep_status().tree_awake, [true, true, true]);
            assert_eq!(rust.sleep_status(), native.sleep_status());
            assert_eq!(rust.ncon(), native.ncon());
            assert_eq!(rust.nefc(), native.nefc());
        }
    }

    #[test]
    fn collision_wake_pass_does_not_repeat_after_collision_refresh() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option gravity="0 0 0"><flag sleep="enable"/></option>
            <default><joint type="slide" axis="1 0 0"/><geom size=".1" condim="1" gap=".02"/></default>
            <worldbody>
                <body sleep="never" pos="-1 0 0"><joint/><geom/></body>
                <body sleep="init"><joint/><geom/></body>
                <body sleep="init" pos=".21 0 0"><joint/><geom/></body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        for position_only in [true, false] {
            native.reset();
            rust.reset();
            assert_eq!(native.sleep_status().tree_awake, [true, false, false]);
            native.qpos_mut()[0] = 0.82;
            rust.qpos_mut()[0] = 0.82;
            if position_only {
                native.fwd_position().unwrap();
                rust.fwd_position().unwrap();
            } else {
                native.forward().unwrap();
                rust.forward().unwrap();
            }
            assert_eq!(native.sleep_status().tree_awake, [true, true, false]);
            assert_eq!(rust.sleep_status(), native.sleep_status());
            assert_eq!(rust.ncon(), native.ncon());
            assert_eq!(rust.nefc(), native.nefc());
        }
    }

    #[test]
    fn flex_equality_waits_for_next_wake_sweep_after_joint_equality() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option gravity="0 0 0">
                <flag sleep="enable" contact="disable" equality="disable"/>
            </option>
            <default><joint type="slide" axis="1 0 0"/><geom size=".03" mass="1"/></default>
            <worldbody>
                <body name="a" sleep="init"><joint name="a"/><geom/></body>
                <body name="b" sleep="init" pos="1 0 0"><joint name="b"/><geom/></body>
                <body name="c" sleep="init" pos="2 0 0"><joint/><geom/></body>
            </worldbody>
            <deformable><flex name="line" body="b c" dim="1" element="0 1"/></deformable>
            <equality><joint joint1="a" joint2="b"/><flex flex="line"/></equality>
        </mujoco>"#;
        let assets = Assets::new();
        let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        for position_only in [true, false] {
            native.reset();
            rust.reset();
            assert_eq!(native.sleep_status().tree_awake, [false, false, false]);
            native.qvel_mut()[0] = 0.2;
            rust.qvel_mut()[0] = 0.2;
            if position_only {
                native.fwd_position().unwrap();
                rust.fwd_position().unwrap();
            } else {
                native.forward().unwrap();
                rust.forward().unwrap();
            }
            assert_eq!(native.sleep_status().tree_awake, [true, true, false]);
            assert_eq!(rust.sleep_status(), native.sleep_status());
            native.forward().unwrap();
            rust.forward().unwrap();
            assert_eq!(native.sleep_status().tree_awake, [true, true, true]);
            assert_eq!(rust.sleep_status(), native.sleep_status());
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

impl Data {
    pub(crate) fn sleep_status(&self, model: &Model) -> crate::SleepStatus {
        use crate::SleepState::*;
        let mut body_states = vec![Static; model.bodies.len()];
        for (i, b) in model.bodies.iter().enumerate() {
            if b.mocap_id.is_some() || body_states[b.parent] == Awake {
                body_states[i] = Awake;
            }
        }
        let mut tree_awake = vec![];
        let mut awake_dofs = vec![];
        for (id, tree) in model.kinematic_trees().into_iter().enumerate() {
            let awake = self
                .sleep
                .as_ref()
                .is_none_or(|s| matches!(s.trees[id].state, State::Awake(_)));
            tree_awake.push(awake);
            body_states[tree.bodies].fill(if awake { Awake } else { Asleep });
            if awake {
                awake_dofs.extend(tree.dofs);
            }
        }
        crate::SleepStatus {
            tree_awake,
            body_states,
            awake_dofs,
        }
    }
}
