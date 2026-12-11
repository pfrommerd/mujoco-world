//! Bind a task program to a model and evaluate it against simulation state.
use std::{collections::BTreeMap, ops::Range, sync::Arc};

use mujoco_core::view::{DataView, Frame, GeomType, ModelView, ObjectKind};
use serde::Serialize;
use serde_json::{Map, Value as Json};

use super::{
    geometry::{self, Vec3, nan_clamp, nan_max, nan_min},
    keyboard::{self, KeyBinding},
    random::{Pcg, seed_words},
    spec::{Binary, Expr, GeomRef, Indices, PoseKind, Spec, Ternary, Triangle, Unary, Write},
    value::{Scalar, Value},
};

/// Largest settle count and separation attempts, to bound reset time.
const MAX_SETTLE: u64 = 1_000_000;
const MAX_ATTEMPTS: u64 = 100_000;

/// A task program bound to one model's objects.
pub struct Task {
    spec: Spec,
    exports: BTreeMap<String, String>,
    initial: Vec<Assignment>,
    targets: Vec<Assignment>,
    separations: Vec<BoundSeparation>,
    controls: Vec<ControlGroup>,
    control_initial: Vec<Node>,
    actions: Vec<(String, usize)>,
    states: Vec<(Node, Node)>,
    observations: Vec<(String, Node)>,
    reward: Option<Node>,
    success: Vec<Node>,
    terminate: Vec<Node>,
    subgoals: Vec<(String, Node)>,
    camera: Option<(String, usize)>,
    keyboard: Vec<KeyBinding>,
    uses_contacts: bool,
}

/// Action controls declared by one `task.controls` call.
#[derive(Clone, Debug, PartialEq)]
pub struct ControlGroup {
    /// Positions in the action vector.
    pub actions: Range<usize>,
    pub osc: Option<OscBinding>,
}

/// An operational-space controller seeded at reset.
#[derive(Clone, Debug, PartialEq)]
pub struct OscBinding {
    pub instance: String,
    pub plugin: usize,
    pub joints: Vec<usize>,
    /// First position coordinate of each joint.
    pub qpos: Vec<usize>,
    /// Emitted name of the site the first initial control reads, when it reads one.
    pub site: Option<String>,
}

struct Assignment {
    velocity: bool,
    slots: Vec<usize>,
    value: Node,
}

struct BoundSeparation {
    moving: Vec<usize>,
    fixed: Vec<usize>,
    distance: f64,
    attempts: u64,
    /// Initial position writes that touch a moving coordinate.
    draws: Vec<usize>,
}

/// Episode bookkeeping for one rollout.
#[derive(Clone, Debug)]
pub struct Run {
    values: Vec<Value>,
    steps: u64,
    reset_valid: bool,
}

impl Run {
    pub fn steps(&self) -> u64 {
        self.steps
    }

    pub fn reset_valid(&self) -> bool {
        self.reset_valid
    }
}

/// State observations.
#[derive(Clone, Debug, PartialEq)]
pub enum Observation {
    /// The sole, unnamed observation.
    Single(Vec<f32>),
    Named(Vec<(String, ObservedValue)>),
    /// Joint positions and velocities when the task declares no observations.
    Joints {
        qpos: Vec<f64>,
        qvel: Vec<f64>,
    },
}

/// One observation in single precision, keeping whether it was a scalar.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum ObservedValue {
    Scalar(f32),
    Vector(Vec<f32>),
}

impl Serialize for Observation {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Single(values) => values.serialize(serializer),
            Self::Named(values) => {
                let map: Map<String, Json> = values
                    .iter()
                    .map(|(name, value)| (name.clone(), serde_json::to_value(value).unwrap()))
                    .collect();
                map.serialize(serializer)
            }
            Self::Joints { qpos, qvel } => {
                serde_json::json!({"qpos": qpos, "qvel": qvel}).serialize(serializer)
            }
        }
    }
}

/// Observation, reward, and flags at the current state.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Output {
    pub observation: Observation,
    pub reward: f64,
    pub success: bool,
    pub terminated: bool,
    pub truncated: bool,
    pub reset_valid: bool,
    /// Named sub-goals and whether each holds.
    pub subgoals: Vec<(String, bool)>,
}

#[derive(Clone, Debug)]
enum Node {
    Const(Value),
    Cat(Vec<Node>),
    Unary(Unary, Box<Node>),
    Binary(Binary, Box<[Node; 2]>),
    Ternary(Ternary, Box<[Node; 3]>),
    Joint {
        slots: Range<usize>,
        velocity: bool,
    },
    State(usize, Arc<str>),
    Pose {
        kind: PoseKind,
        id: usize,
        quat: bool,
    },
    Index(Box<Node>, Indices),
    Uniform {
        low: f64,
        high: f64,
        draw: u64,
    },
    Normal {
        mean: f64,
        deviation: f64,
        draw: u64,
    },
    Choice {
        values: Vec<Value>,
        draw: u64,
    },
    Coverage {
        goal: Box<Node>,
        pose: Box<Node>,
        a: Arc<[Triangle]>,
        b: Arc<[Triangle]>,
    },
    Contact {
        a: Arc<[bool]>,
        /// `None` matches any other geom.
        b: Option<Arc<[bool]>>,
    },
    SampledContact(Arc<[SampledPair]>),
}

/// Sampled surface points of a source geom tested against a target box geom.
#[derive(Debug)]
struct BoxCheck {
    source: usize,
    surface: Arc<Vec<Vec3>>,
    target: usize,
    half: [f64; 3],
}

#[derive(Debug)]
struct SampledPair {
    tolerance: f64,
    checks: Vec<BoxCheck>,
}

struct Binder<'a, M: ModelView> {
    model: &'a M,
    exports: &'a BTreeMap<String, String>,
    states: BTreeMap<&'a str, usize>,
    surfaces: BTreeMap<usize, Arc<Vec<Vec3>>>,
    scratch: Option<M::Data>,
    uses_contacts: bool,
}

impl<'a, M: ModelView> Binder<'a, M> {
    fn emitted(&self, name: &'a str) -> &'a str {
        self.exports.get(name).map_or(name, String::as_str)
    }

    fn id(&self, kind: ObjectKind, name: &str) -> Result<usize, String> {
        let emitted = self.exports.get(name).map_or(name, String::as_str);
        self.model
            .object_id(kind, emitted)
            .ok_or_else(|| format!("Task references unknown MuJoCo {} {name:?}", kind.name()))
    }

    fn joint_slots(&self, name: &str, velocity: bool) -> Result<Range<usize>, String> {
        joint_slots(self.model, self.exports, name, velocity)
    }

    fn assignment(&mut self, write: &'a Write) -> Result<Assignment, String> {
        let slots: Vec<usize> = self.joint_slots(&write.name, write.velocity)?.collect();
        let slots = match &write.index {
            None => slots,
            Some(index) => {
                let indices = match index {
                    Indices::One(i) => std::slice::from_ref(i),
                    Indices::Many(is) => is.as_slice(),
                };
                indices
                    .iter()
                    .map(|&i| {
                        usize::try_from(i)
                            .ok()
                            .and_then(|i| slots.get(i).copied())
                            .ok_or_else(|| {
                                format!("Invalid task coordinate for joint {:?}", write.name)
                            })
                    })
                    .collect::<Result<_, _>>()?
            }
        };
        Ok(Assignment {
            velocity: write.velocity,
            slots,
            value: self.node(&write.value)?,
        })
    }

    fn geom_set(&self, entries: &[GeomRef]) -> Result<Arc<[bool]>, String> {
        let mut set = vec![false; self.model.ngeom()];
        for entry in entries {
            match entry {
                GeomRef::Geom(name) => set[self.id(ObjectKind::Geom, name)?] = true,
                GeomRef::Body { body } => {
                    let root = self.id(ObjectKind::Body, body)?;
                    for (geom, member) in set.iter_mut().enumerate() {
                        let mut owner = self.model.geom_body(geom);
                        while owner > 0 && owner != root {
                            owner = self.model.body_parent(owner);
                        }
                        *member |= owner == root;
                    }
                }
            }
        }
        Ok(set.into())
    }

    fn surface(&mut self, geom: usize) -> Result<Arc<Vec<Vec3>>, String> {
        if let Some(surface) = self.surfaces.get(&geom) {
            return Ok(surface.clone());
        }
        let surface = Arc::new(geometry::surface(self.model, geom)?);
        self.surfaces.insert(geom, surface.clone());
        Ok(surface)
    }

    fn node(&mut self, expr: &'a Expr) -> Result<Node, String> {
        Ok(match expr {
            Expr::Const(value) => Node::Const(value.clone()),
            Expr::Cat(items) => Node::Cat(
                items
                    .iter()
                    .map(|x| self.node(x))
                    .collect::<Result<_, _>>()?,
            ),
            Expr::Unary(op, a) => Node::Unary(*op, Box::new(self.node(a)?)),
            Expr::Binary(op, xs) => {
                Node::Binary(*op, Box::new([self.node(&xs[0])?, self.node(&xs[1])?]))
            }
            Expr::Ternary(op, xs) => Node::Ternary(
                *op,
                Box::new([self.node(&xs[0])?, self.node(&xs[1])?, self.node(&xs[2])?]),
            ),
            Expr::Qpos(name) | Expr::Qvel(name) => {
                let velocity = matches!(expr, Expr::Qvel(_));
                Node::Joint {
                    slots: self.joint_slots(name, velocity)?,
                    velocity,
                }
            }
            Expr::State(name) => {
                let index = *self
                    .states
                    .get(name.as_str())
                    .ok_or_else(|| format!("Unknown task state {name:?}"))?;
                Node::State(index, name.as_str().into())
            }
            Expr::Pos(kind, name) | Expr::Quat(kind, name) => {
                let object = match kind {
                    PoseKind::Body => ObjectKind::Body,
                    PoseKind::Geom => ObjectKind::Geom,
                    PoseKind::Site => ObjectKind::Site,
                    PoseKind::Camera => ObjectKind::Camera,
                };
                Node::Pose {
                    kind: *kind,
                    id: self.id(object, name)?,
                    quat: matches!(expr, Expr::Quat(..)),
                }
            }
            Expr::Index(a, at) => Node::Index(Box::new(self.node(a)?), at.clone()),
            &Expr::Uniform { low, high, draw } => Node::Uniform { low, high, draw },
            &Expr::Normal {
                mean,
                deviation,
                draw,
            } => Node::Normal {
                mean,
                deviation,
                draw,
            },
            Expr::Choice { values, draw } => {
                if values.is_empty() {
                    return Err("Task choice needs at least one value".into());
                }
                Node::Choice {
                    values: values.clone(),
                    draw: *draw,
                }
            }
            Expr::Coverage { goal, pose, a, b } => Node::Coverage {
                goal: Box::new(self.node(goal)?),
                pose: Box::new(self.node(pose)?),
                a: a.as_slice().into(),
                b: b.as_slice().into(),
            },
            Expr::Bottom { body, quat } => {
                let body = self.id(ObjectKind::Body, body)?;
                if self.scratch.is_none() {
                    let mut data = self.model.make_data()?;
                    data.forward()?;
                    self.scratch = Some(data);
                }
                let data = self.scratch.as_ref().expect("allocated above");
                Node::Const(Value::number(geometry::bottom(
                    self.model, data, body, *quat,
                )?))
            }
            Expr::SampledContact { a, b, slack } => {
                let a = a
                    .iter()
                    .map(|name| self.id(ObjectKind::Geom, name))
                    .collect::<Result<Vec<_>, _>>()?;
                let b = b
                    .iter()
                    .map(|name| self.id(ObjectKind::Geom, name))
                    .collect::<Result<Vec<_>, _>>()?;
                let mut pairs = Vec::new();
                for &first in &a {
                    for &second in &b {
                        let tolerance = self
                            .model
                            .geom_margin(first)
                            .max(self.model.geom_margin(second))
                            + slack;
                        let mut checks = Vec::new();
                        for (source, target) in [(first, second), (second, first)] {
                            if self.model.geom_type(target) == GeomType::Box {
                                let surface = self.surface(source)?;
                                checks.push(BoxCheck {
                                    source,
                                    surface,
                                    target,
                                    half: self.model.geom_size(target),
                                });
                            }
                        }
                        pairs.push(SampledPair { tolerance, checks });
                    }
                }
                Node::SampledContact(pairs.into())
            }
            Expr::Contact { a, b } => {
                self.uses_contacts = true;
                Node::Contact {
                    a: self.geom_set(a)?,
                    b: (!b.is_empty()).then(|| self.geom_set(b)).transpose()?,
                }
            }
        })
    }
}

fn joint_slots(
    model: &impl ModelView,
    exports: &BTreeMap<String, String>,
    name: &str,
    velocity: bool,
) -> Result<Range<usize>, String> {
    let emitted = exports.get(name).map_or(name, String::as_str);
    let joint = model
        .object_id(ObjectKind::Joint, emitted)
        .ok_or_else(|| format!("Task references unknown MuJoCo joint {name:?}"))?;
    let (positions, velocities) = model.joint_type(joint).widths();
    Ok(if velocity {
        let start = model.joint_dofadr(joint);
        start..start + velocities
    } else {
        let start = model.joint_qposadr(joint);
        start..start + positions
    })
}

impl Task {
    /// Resolve every name in `spec` against `model`.
    pub fn bind<M: ModelView>(
        spec: Spec,
        exports: BTreeMap<String, String>,
        model: &M,
    ) -> Result<Self, String> {
        let image = spec.image.unwrap_or([128, 128]);
        if image.iter().any(|&side| side == 0 || side > 4096) {
            return Err("Task observation image dimensions must be in 1..=4096".into());
        }
        if spec.horizon == Some(0) {
            return Err("Task horizon must be an integer greater than or equal to 1".into());
        }
        if spec.settle.is_some_and(|settle| settle > MAX_SETTLE) {
            return Err(format!("Task settle cannot exceed {MAX_SETTLE} timesteps"));
        }
        let mut task = Self {
            exports: BTreeMap::new(),
            initial: Vec::new(),
            targets: Vec::new(),
            separations: Vec::new(),
            controls: Vec::new(),
            control_initial: Vec::new(),
            actions: Vec::new(),
            states: Vec::new(),
            observations: Vec::new(),
            reward: None,
            success: Vec::new(),
            terminate: Vec::new(),
            subgoals: Vec::new(),
            camera: None,
            keyboard: Vec::new(),
            uses_contacts: false,
            spec: Spec::default(),
        };
        let mut binder = Binder {
            model,
            exports: &exports,
            states: spec
                .states
                .iter()
                .enumerate()
                .map(|(index, state)| (state.0.as_str(), index))
                .collect(),
            surfaces: BTreeMap::new(),
            scratch: None,
            uses_contacts: false,
        };
        if let Some(camera) = &spec.camera {
            let id = binder.id(ObjectKind::Camera, camera)?;
            task.camera = Some((binder.emitted(camera).to_owned(), id));
        }
        for group in &spec.controls {
            if group.names.len() != group.initial.len() {
                return Err("Task controls require one initial value per action".into());
            }
            let start = task.actions.len();
            for name in &group.names {
                let actuator = binder.id(ObjectKind::Actuator, name)?;
                let slots = model.actuator_controls(actuator);
                if slots.is_empty() {
                    return Err(format!("Task actuator {name:?} has no control slot"));
                }
                task.actions
                    .push((binder.emitted(name).to_owned(), slots.start));
            }
            let osc = group
                .osc
                .as_ref()
                .map(|osc| -> Result<_, String> {
                    let joints = osc
                        .joints
                        .iter()
                        .map(|joint| binder.id(ObjectKind::Joint, joint))
                        .collect::<Result<Vec<_>, _>>()?;
                    let site = match group.initial.first() {
                        Some(Expr::Index(inner, _)) => match &**inner {
                            Expr::Pos(PoseKind::Site, name) => {
                                Some(binder.emitted(name).to_owned())
                            }
                            _ => None,
                        },
                        _ => None,
                    };
                    Ok(OscBinding {
                        instance: binder.emitted(&osc.instance).to_owned(),
                        plugin: binder.id(ObjectKind::Plugin, &osc.instance)?,
                        qpos: joints
                            .iter()
                            .map(|&joint| model.joint_qposadr(joint))
                            .collect(),
                        joints,
                        site,
                    })
                })
                .transpose()?;
            task.controls.push(ControlGroup {
                actions: start..task.actions.len(),
                osc,
            });
            for initial in &group.initial {
                task.control_initial.push(binder.node(initial)?);
            }
        }
        let mut used = std::collections::BTreeSet::new();
        if !task.actions.iter().all(|(_, slot)| used.insert(*slot)) {
            return Err("Task declares duplicate action controls".into());
        }
        for write in &spec.initial {
            let assignment = binder.assignment(write)?;
            task.initial.push(assignment);
        }
        for write in &spec.targets {
            let assignment = binder.assignment(write)?;
            task.targets.push(assignment);
        }
        for separation in &spec.separations {
            if !(1..=MAX_ATTEMPTS).contains(&separation.attempts) {
                return Err("Task separation attempts must be a positive integer".into());
            }
            let slots = |names: &[String]| -> Result<Vec<usize>, String> {
                let mut slots = Vec::new();
                for name in names {
                    slots.extend(binder.joint_slots(name, false)?);
                }
                Ok(slots)
            };
            let moving = slots(&separation.moving)?;
            let fixed = slots(&separation.fixed)?;
            if moving.len() != fixed.len() && fixed.len() != 1 && moving.len() != 1 {
                return Err("Task separation joints have incompatible dimensions".into());
            }
            let draws = task
                .initial
                .iter()
                .enumerate()
                .filter(|(_, write)| {
                    !write.velocity && write.slots.iter().any(|slot| moving.contains(slot))
                })
                .map(|(index, _)| index)
                .collect();
            task.separations.push(BoundSeparation {
                moving,
                fixed,
                distance: separation.distance,
                attempts: separation.attempts,
                draws,
            });
        }
        for state in &spec.states {
            task.states
                .push((binder.node(&state.1)?, binder.node(&state.2)?));
        }
        for observation in &spec.observations {
            task.observations
                .push((observation.0.clone(), binder.node(&observation.1)?));
        }
        task.reward = spec.reward.as_ref().map(|x| binder.node(x)).transpose()?;
        for expr in &spec.success {
            task.success.push(binder.node(expr)?);
        }
        for expr in &spec.terminate {
            task.terminate.push(binder.node(expr)?);
        }
        for subgoal in &spec.subgoals {
            task.subgoals
                .push((subgoal.0.clone(), binder.node(&subgoal.1)?));
        }
        task.keyboard = keyboard::resolve(&spec.keyboard, &task.actions, &exports)?;
        task.uses_contacts = binder.uses_contacts;
        drop(binder);
        task.spec = spec;
        task.exports = exports;
        Ok(task)
    }

    pub fn spec(&self) -> &Spec {
        &self.spec
    }

    pub fn exports(&self) -> &BTreeMap<String, String> {
        &self.exports
    }

    /// Emitted actuator names and their control slots, in action order.
    pub fn actions(&self) -> &[(String, usize)] {
        &self.actions
    }

    pub fn action_indices(&self) -> Vec<usize> {
        self.actions.iter().map(|(_, slot)| *slot).collect()
    }

    pub fn controls(&self) -> &[ControlGroup] {
        &self.controls
    }

    /// Emitted camera name and id for image observations.
    pub fn camera(&self) -> Option<(&str, usize)> {
        self.camera.as_ref().map(|(name, id)| (name.as_str(), *id))
    }

    pub fn groups(&self) -> Option<&[u32]> {
        self.spec.groups.as_deref()
    }

    /// Image observation width and height.
    pub fn image(&self) -> [u32; 2] {
        self.spec.image.unwrap_or([128, 128])
    }

    pub fn horizon(&self) -> Option<u64> {
        self.spec.horizon
    }

    pub fn settle(&self) -> u64 {
        self.spec.settle.unwrap_or(0)
    }

    pub fn instructions(&self) -> &[String] {
        &self.spec.instructions
    }

    pub fn meta(&self) -> Option<&Map<String, Json>> {
        self.spec.meta.as_ref()
    }

    pub fn subgoal_names(&self) -> impl Iterator<Item = &str> {
        self.subgoals.iter().map(|(name, _)| name.as_str())
    }

    pub fn keyboard(&self) -> &[KeyBinding] {
        &self.keyboard
    }

    /// Whether any expression reads the contact list, which needs a forward pass
    /// after each step to describe the new positions.
    pub fn uses_contacts(&self) -> bool {
        self.uses_contacts
    }

    /// Position or velocity coordinates of a joint, accepting public names.
    pub fn joint_slots(
        &self,
        model: &impl ModelView,
        name: &str,
        velocity: bool,
    ) -> Result<Range<usize>, String> {
        joint_slots(model, &self.exports, name, velocity)
    }

    /// Initialize freshly allocated simulation state for an episode.
    pub fn reset<D: DataView>(&self, data: &mut D, seed: u64) -> Result<Run, String> {
        for write in &self.initial {
            self.write(data, write, Some(seed))?;
        }
        let mut valid = true;
        for (i, separation) in self.separations.iter().enumerate() {
            let mut separated = false;
            for attempt in 0..separation.attempts {
                let qpos = data.qpos();
                let size = separation.moving.len().max(separation.fixed.len());
                let at =
                    |slots: &[usize], k: usize| qpos[slots[if slots.len() == 1 { 0 } else { k }]];
                let distance = (0..size)
                    .map(|k| (at(&separation.moving, k) - at(&separation.fixed, k)).powi(2))
                    .sum::<f64>()
                    .sqrt();
                separated = distance >= separation.distance;
                if separated {
                    break;
                }
                if attempt + 1 < separation.attempts {
                    let [retry] = seed_words::<1>(&[seed, i as u64, attempt]);
                    for &draw in &separation.draws {
                        self.write(data, &self.initial[draw], Some(retry))?;
                    }
                }
            }
            valid &= separated;
        }
        data.normalize_quaternions();
        data.forward()?;
        let mut initial = self.control_initial.iter();
        for group in &self.controls {
            if let Some(osc) = &group.osc {
                data.set_controller_reference(osc.plugin, &osc.joints)?;
            }
            for action in group.actions.clone() {
                let node = initial.next().expect("one initial value per action");
                let value = Eval::new(data, &[], None).eval(node)?;
                data.ctrl_mut()[self.actions[action].1] = single(&value, "control")?;
            }
        }
        for _ in 0..self.settle() {
            self.advance(data)?;
        }
        let context = Eval::new(&*data, &[], Some(seed));
        let values = self
            .states
            .iter()
            .map(|(initial, _)| context.eval(initial))
            .collect::<Result<_, _>>()?;
        Ok(Run {
            values,
            steps: 0,
            reset_valid: valid,
        })
    }

    /// Advance one timestep and update derived quantities, as `mj_step` then `mj_forward`.
    pub fn advance<D: DataView>(&self, data: &mut D) -> Result<(), String> {
        data.step()?;
        data.forward()
    }

    fn write<D: DataView>(
        &self,
        data: &mut D,
        write: &Assignment,
        seed: Option<u64>,
    ) -> Result<(), String> {
        let value = Eval::new(&*data, &[], seed).eval(&write.value)?;
        if value.len() != write.slots.len() {
            return Err(format!(
                "Task value with {} coordinates cannot set {} joint coordinates",
                value.len(),
                write.slots.len()
            ));
        }
        let target = if write.velocity {
            data.qvel_mut()
        } else {
            data.qpos_mut()
        };
        for (&slot, x) in write.slots.iter().zip(value.scalars()) {
            target[slot] = x.number();
        }
        Ok(())
    }

    /// Update states after the caller advanced the simulation by one timestep.
    pub fn record_tick<D: DataView>(&self, data: &D, run: &mut Run) -> Result<Output, String> {
        let context = Eval::new(data, &run.values, None);
        let values = self
            .states
            .iter()
            .map(|(_, update)| context.eval(update))
            .collect::<Result<_, _>>()?;
        run.values = values;
        run.steps += 1;
        self.evaluate(data, run)
    }

    /// Observation, reward, and flags without advancing the episode.
    pub fn evaluate<D: DataView>(&self, data: &D, run: &Run) -> Result<Output, String> {
        let context = Eval::new(data, &run.values, None);
        let mut success = !self.success.is_empty();
        for node in &self.success {
            success &= truth(&context.eval(node)?)?;
        }
        let mut terminated = false;
        for node in &self.terminate {
            terminated |= truth(&context.eval(node)?)?;
        }
        let subgoals = self
            .subgoals
            .iter()
            .map(|(name, node)| Ok((name.clone(), truth(&context.eval(node)?)?)))
            .collect::<Result<_, String>>()?;
        let observation = self.observe(data, run)?;
        let reward = match &self.reward {
            Some(node) => single(&context.eval(node)?, "reward")?,
            None => f64::from(u8::from(success)),
        };
        Ok(Output {
            observation,
            reward,
            success,
            terminated,
            truncated: self
                .spec
                .horizon
                .is_some_and(|horizon| run.steps >= horizon),
            reset_valid: run.reset_valid,
            subgoals,
        })
    }

    /// State observations at the current state.
    pub fn observe<D: DataView>(&self, data: &D, run: &Run) -> Result<Observation, String> {
        if self.observations.is_empty() {
            return Ok(Observation::Joints {
                qpos: data.qpos().to_vec(),
                qvel: data.qvel().to_vec(),
            });
        }
        let context = Eval::new(data, &run.values, None);
        let single_precision = |value: Value| match value {
            Value::Scalar(x) => ObservedValue::Scalar(x.number() as f32),
            Value::Vector(xs) => {
                ObservedValue::Vector(xs.iter().map(|x| x.number() as f32).collect())
            }
        };
        let mut named = Vec::new();
        for (name, node) in &self.observations {
            let value = single_precision(context.eval(node)?);
            if let Some(index) = named.iter().position(|(other, _)| other == name) {
                named[index] = (name.clone(), value);
            } else {
                named.push((name.clone(), value));
            }
        }
        if let Some((_, unnamed)) = named.iter().find(|(name, _)| name.is_empty()) {
            return Ok(Observation::Single(match unnamed {
                ObservedValue::Scalar(x) => vec![*x],
                ObservedValue::Vector(xs) => xs.clone(),
            }));
        }
        Ok(Observation::Named(named))
    }

    /// Planning joint positions for the goal, starting from `current`.
    pub fn target_qpos<M: ModelView>(
        &self,
        model: &M,
        current: &[f64],
    ) -> Result<Vec<f64>, String> {
        if current.len() != model.nq() {
            return Err(format!(
                "Expected {} joint position coordinates",
                model.nq()
            ));
        }
        if self.targets.is_empty() {
            return Ok(current.to_vec());
        }
        let mut data = model.make_data()?;
        data.qpos_mut().copy_from_slice(current);
        for write in &self.targets {
            data.forward()?;
            self.write(&mut data, write, None)?;
        }
        data.normalize_quaternions();
        Ok(data.qpos().to_vec())
    }
}

/// NumPy truthiness for a scalar or one-element vector.
fn truth(value: &Value) -> Result<bool, String> {
    match value.scalars() {
        [x] => Ok(x.truth()),
        _ => Err("The truth value of a task vector with several elements is ambiguous".into()),
    }
}

fn single(value: &Value, what: &str) -> Result<f64, String> {
    match value.scalars() {
        [x] => Ok(x.number()),
        _ => Err(format!("Task {what} must be a scalar")),
    }
}

struct Eval<'a, D> {
    data: &'a D,
    states: &'a [Value],
    seed: Option<u64>,
}

impl<'a, D: DataView> Eval<'a, D> {
    fn new(data: &'a D, states: &'a [Value], seed: Option<u64>) -> Self {
        Self { data, states, seed }
    }

    fn random(&self, draw: u64) -> Result<Pcg, String> {
        let seed = self
            .seed
            .ok_or("Task random expressions require a reset context")?;
        Ok(Pcg::new(seed, draw))
    }

    fn frame(&self, kind: PoseKind, id: usize) -> Frame {
        match kind {
            PoseKind::Body => self.data.body_frame(id),
            PoseKind::Geom => self.data.geom_frame(id),
            PoseKind::Site => self.data.site_frame(id),
            PoseKind::Camera => self.data.camera_frame(id),
        }
    }

    fn eval(&self, node: &Node) -> Result<Value, String> {
        Ok(match node {
            Node::Const(value) => value.clone(),
            Node::Cat(items) => {
                let mut out = Vec::new();
                for item in items {
                    out.extend_from_slice(self.eval(item)?.scalars());
                }
                Value::Vector(out)
            }
            Node::Unary(op, a) => unary(*op, self.eval(a)?)?,
            Node::Binary(op, xs) => binary(*op, &self.eval(&xs[0])?, &self.eval(&xs[1])?)?,
            Node::Ternary(op, xs) => {
                let [a, b, c] = [self.eval(&xs[0])?, self.eval(&xs[1])?, self.eval(&xs[2])?];
                match op {
                    Ternary::Clip => broadcast([&a, &b, &c], |[x, lo, hi]| {
                        Scalar::Number(nan_clamp(x.number(), lo.number(), hi.number()))
                    })?,
                    Ternary::Select => {
                        broadcast([&a, &b, &c], |[c, x, y]| if c.truth() { x } else { y })?
                    }
                }
            }
            Node::Joint { slots, velocity } => {
                let source = if *velocity {
                    self.data.qvel()
                } else {
                    self.data.qpos()
                };
                match &source[slots.clone()] {
                    [x] => Value::number(*x),
                    xs => Value::vector(xs.iter().copied()),
                }
            }
            Node::State(index, name) => self
                .states
                .get(*index)
                .cloned()
                .ok_or_else(|| format!("Task state {name:?} is not available during reset"))?,
            Node::Pose { kind, id, quat } => {
                if !quat {
                    Value::vector(self.frame(*kind, *id).pos)
                } else if *kind == PoseKind::Body {
                    Value::vector(self.data.body_quat(*id))
                } else {
                    Value::vector(geometry::mat_to_quat(&self.frame(*kind, *id).mat))
                }
            }
            Node::Index(a, at) => {
                let Value::Vector(items) = self.eval(a)? else {
                    return Err("Task index needs a vector".into());
                };
                let get = |i: i64| -> Result<Scalar, String> {
                    let index = if i < 0 { items.len() as i64 + i } else { i };
                    usize::try_from(index)
                        .ok()
                        .and_then(|index| items.get(index).copied())
                        .ok_or_else(|| format!("Task index {i} is out of bounds"))
                };
                match at {
                    Indices::One(i) => Value::Scalar(get(*i)?),
                    Indices::Many(is) => {
                        Value::Vector(is.iter().map(|&i| get(i)).collect::<Result<_, _>>()?)
                    }
                }
            }
            &Node::Uniform { low, high, draw } => {
                Value::number(self.random(draw)?.uniform(low, high))
            }
            &Node::Normal {
                mean,
                deviation,
                draw,
            } => Value::number(self.random(draw)?.normal(mean, deviation)),
            Node::Choice { values, draw } => {
                let count = u32::try_from(values.len()).map_err(|e| e.to_string())?;
                values[self.random(*draw)?.choice(count) as usize].clone()
            }
            Node::Coverage { goal, pose, a, b } => {
                let goal = three(&self.eval(goal)?, "coverage goal")?;
                let pose = three(&self.eval(pose)?, "coverage pose")?;
                Value::number(geometry::coverage(goal, pose, a, b))
            }
            Node::Contact { a, b } => {
                let member = |set: &[bool], geom: usize| set.get(geom).copied().unwrap_or(false);
                let other = |geom: usize| b.as_deref().is_none_or(|b| member(b, geom));
                Value::boolean(self.data.contacts().into_iter().any(|contact| {
                    let [g1, g2] = contact.geoms;
                    !contact.exclude
                        && contact.dist <= 0.
                        && ((member(a, g1) && other(g2)) || (member(a, g2) && other(g1)))
                }))
            }
            Node::SampledContact(pairs) => Value::boolean(pairs.iter().any(|pair| {
                pair.checks.iter().any(|check| {
                    geometry::near_box(
                        &check.surface,
                        &self.data.geom_frame(check.source),
                        &self.data.geom_frame(check.target),
                        check.half,
                        pair.tolerance,
                    )
                })
            })),
        })
    }
}

fn three(value: &Value, what: &str) -> Result<[f64; 3], String> {
    <[f64; 3]>::try_from(value.numbers()).map_err(|_| format!("Task {what} needs 3 coordinates"))
}

fn fixed<const N: usize>(value: &Value, op: &str) -> Result<[f64; N], String> {
    <[f64; N]>::try_from(value.numbers())
        .map_err(|_| format!("Task {op} needs a {N}-dimensional vector"))
}

/// NumPy broadcasting over scalars and equal-length (or one-element) vectors.
fn broadcast<const N: usize>(
    values: [&Value; N],
    f: impl Fn([Scalar; N]) -> Scalar,
) -> Result<Value, String> {
    let mut size = None;
    for value in values {
        if let Value::Vector(xs) = value {
            size = match size {
                None | Some(1) => Some(xs.len()),
                Some(n) if xs.len() == n || xs.len() == 1 => Some(n),
                Some(_) => return Err("Task vectors have incompatible lengths".into()),
            };
        }
    }
    let at = |value: &Value, i: usize| match value {
        Value::Scalar(x) => *x,
        Value::Vector(xs) => xs[if xs.len() == 1 { 0 } else { i }],
    };
    Ok(match size {
        None => Value::Scalar(f(values.map(|value| at(value, 0)))),
        Some(n) => Value::Vector(
            (0..n)
                .map(|i| f(values.map(|value| at(value, i))))
                .collect(),
        ),
    })
}

fn map(value: Value, f: impl Fn(f64) -> f64) -> Value {
    match value {
        Value::Scalar(x) => Value::number(f(x.number())),
        Value::Vector(xs) => Value::vector(xs.into_iter().map(|x| f(x.number()))),
    }
}

fn norm(value: &Value) -> f64 {
    value.numbers().iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn unary(op: Unary, value: Value) -> Result<Value, String> {
    Ok(match op {
        Unary::Abs => map(value, f64::abs),
        Unary::Cos => map(value, f64::cos),
        Unary::Sin => map(value, f64::sin),
        Unary::Arccos => map(value, f64::acos),
        Unary::Neg => map(value, |x| -x),
        Unary::Tanh => map(value, f64::tanh),
        Unary::Exp => map(value, f64::exp),
        Unary::Sqrt => map(value, |x| nan_max(x, 0.).sqrt()),
        Unary::Float => map(value, |x| x),
        Unary::Not => match value {
            Value::Scalar(x) => Value::boolean(!x.truth()),
            Value::Vector(xs) => {
                Value::Vector(xs.into_iter().map(|x| Scalar::Bool(!x.truth())).collect())
            }
        },
        Unary::All => Value::boolean(value.scalars().iter().all(|x| x.truth())),
        Unary::Any => Value::boolean(value.scalars().iter().any(|x| x.truth())),
        Unary::Sum => Value::number(value.numbers().iter().sum()),
        Unary::Amax | Unary::Amin => {
            let numbers = value.numbers();
            if numbers.is_empty() {
                return Err(format!("Task {} needs at least one value", op.name()));
            }
            let pick = if op == Unary::Amax { nan_max } else { nan_min };
            Value::number(numbers.into_iter().reduce(pick).expect("nonempty"))
        }
        Unary::Norm => Value::number(norm(&value)),
        Unary::Unit => {
            let length = norm(&value);
            let divisor = if 1e-12 > length { 1e-12 } else { length };
            map(value, |x| x / divisor)
        }
        Unary::Qinv => {
            let q = fixed::<4>(&value, "qinv")?;
            let squared = q.iter().map(|x| x * x).sum::<f64>();
            Value::vector([q[0], -q[1], -q[2], -q[3]].map(|x| x / squared))
        }
    })
}

fn binary(op: Binary, a: &Value, b: &Value) -> Result<Value, String> {
    let numeric = |f: fn(f64, f64) -> f64| {
        broadcast([a, b], |[x, y]| Scalar::Number(f(x.number(), y.number())))
    };
    let compare = |f: fn(f64, f64) -> bool| {
        broadcast([a, b], |[x, y]| Scalar::Bool(f(x.number(), y.number())))
    };
    Ok(match op {
        Binary::Add => numeric(|x, y| x + y)?,
        Binary::Sub => numeric(|x, y| x - y)?,
        Binary::Mul => numeric(|x, y| x * y)?,
        Binary::Div => numeric(|x, y| x / y)?,
        Binary::Minimum => numeric(nan_min)?,
        Binary::Maximum => numeric(nan_max)?,
        Binary::Lt => compare(|x, y| x < y)?,
        Binary::Le => compare(|x, y| x <= y)?,
        Binary::Gt => compare(|x, y| x > y)?,
        Binary::Ge => compare(|x, y| x >= y)?,
        Binary::And => broadcast([a, b], |[x, y]| Scalar::Bool(x.truth() && y.truth()))?,
        Binary::Or => broadcast([a, b], |[x, y]| Scalar::Bool(x.truth() || y.truth()))?,
        Binary::Dot => match (a, b) {
            (Value::Vector(x), Value::Vector(y)) => {
                if x.len() != y.len() {
                    return Err("Task dot needs vectors of equal length".into());
                }
                Value::number(x.iter().zip(y).map(|(x, y)| x.number() * y.number()).sum())
            }
            _ => numeric(|x, y| x * y)?,
        },
        Binary::Cross => Value::vector(geometry::cross(fixed(a, "cross")?, fixed(b, "cross")?)),
        Binary::Qmul => Value::vector(geometry::qmul(fixed(a, "qmul")?, fixed(b, "qmul")?)),
        Binary::Rotate => Value::vector(geometry::rotate(fixed(a, "rotate")?, fixed(b, "rotate")?)),
    })
}
