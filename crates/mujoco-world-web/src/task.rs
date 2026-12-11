//! Initialize a simulation and evaluate the declarative task from its current state.
use std::collections::{BTreeMap, BTreeSet};

use mujoco_core::{Data, Model};
use nalgebra::{Isometry3, Quaternion, Vector2, Vector3};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::random::{Pcg, seed_words};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metadata {
    task: Spec,
    exports: BTreeMap<String, String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Spec {
    initial: Vec<Write>,
    #[serde(rename = "targets")]
    _targets: Vec<Write>,
    separations: Vec<Separation>,
    controls: Vec<Controls>,
    keyboard: Vec<crate::keyboard::Binding>,
    states: Vec<(String, Value, Value)>,
    observations: Vec<(String, Value)>,
    reward: Option<Value>,
    success: Vec<Value>,
    terminate: Vec<Value>,
    horizon: Option<u64>,
    settle: usize,
    camera: Option<String>,
    groups: Option<Vec<u32>>,
    image: Option<[u32; 2]>,
    #[serde(rename = "controller")]
    _controller: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Write {
    name: String,
    value: Value,
    index: Option<Value>,
    velocity: bool,
}

#[derive(Debug, Deserialize)]
struct Separation {
    moving: Vec<String>,
    fixed: Vec<String>,
    distance: f64,
    attempts: usize,
}

#[derive(Debug, Deserialize)]
struct Controls {
    names: Vec<String>,
    initial: Vec<Value>,
    osc: Option<Osc>,
}

#[derive(Debug, Deserialize)]
struct Osc {
    instance: String,
    joints: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
enum Scalar {
    Number(f64),
    Bool(bool),
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
enum Sample {
    Scalar(Scalar),
    Vector(Vec<Scalar>),
}

impl Scalar {
    fn number(&self) -> f64 {
        match self {
            Self::Number(x) => *x,
            Self::Bool(x) => f64::from(*x),
        }
    }
    fn truth(&self) -> bool {
        self.number() != 0.
    }
    fn from_json(value: &Value) -> Result<Self, String> {
        if let Some(number) = value.as_f64() {
            Ok(Self::Number(number))
        } else if let Some(boolean) = value.as_bool() {
            Ok(Self::Bool(boolean))
        } else {
            Err("Expected a numeric or boolean task value".into())
        }
    }
}

impl Sample {
    fn number(x: f64) -> Self {
        Self::Scalar(Scalar::Number(x))
    }
    fn boolean(x: bool) -> Self {
        Self::Scalar(Scalar::Bool(x))
    }
    fn vector(xs: impl IntoIterator<Item = f64>) -> Self {
        Self::Vector(xs.into_iter().map(Scalar::Number).collect())
    }
    fn from_json(value: &Value) -> Result<Self, String> {
        if let Some(values) = value.as_array() {
            Ok(Self::Vector(
                values
                    .iter()
                    .map(Scalar::from_json)
                    .collect::<Result<_, _>>()?,
            ))
        } else {
            Ok(Self::Scalar(Scalar::from_json(value)?))
        }
    }
    fn scalars(&self) -> &[Scalar] {
        match self {
            Self::Scalar(x) => std::slice::from_ref(x),
            Self::Vector(xs) => xs,
        }
    }
    fn scalar(&self) -> Result<&Scalar, String> {
        if let Self::Scalar(x) = self {
            Ok(x)
        } else {
            Err("Expected scalar task expression".into())
        }
    }
    fn numbers<const N: usize>(&self) -> Result<[f64; N], String> {
        match self.scalars().len() == N {
            true => Ok(std::array::from_fn(|i| self.scalars()[i].number())),
            false => Err(format!("Expected {N} task coordinates")),
        }
    }
    fn map(&self, f: impl Fn(&Scalar) -> Scalar) -> Self {
        match self {
            Self::Scalar(x) => Self::Scalar(f(x)),
            Self::Vector(xs) => Self::Vector(xs.iter().map(f).collect()),
        }
    }
    fn elementwise<const N: usize>(
        values: [&Self; N],
        f: impl Fn([&Scalar; N]) -> Scalar,
    ) -> Result<Self, String> {
        let size = values.iter().find_map(|value| match value {
            Self::Vector(xs) => Some(xs.len()),
            _ => None,
        });
        if let Some(size) = size {
            for value in values {
                if let Self::Vector(xs) = value
                    && xs.len() != size
                {
                    return Err("Incompatible task vector lengths".into());
                }
            }
            Ok(Self::Vector(
                (0..size)
                    .map(|i| {
                        f(values.map(|value| match value {
                            Self::Scalar(x) => x,
                            Self::Vector(xs) => &xs[i],
                        }))
                    })
                    .collect(),
            ))
        } else {
            Ok(Self::Scalar(f(values.map(|value| &value.scalars()[0]))))
        }
    }
}

pub struct Run {
    values: BTreeMap<String, Sample>,
    ticks: u64,
    reset_valid: bool,
}

#[derive(Serialize)]
pub struct Output {
    pub observation: Value,
    pub reward: f64,
    pub success: bool,
    pub terminated: bool,
    pub truncated: bool,
    pub reset_valid: bool,
}

struct Context<'a> {
    meta: &'a Metadata,
    model: &'a Model,
    data: &'a Data,
    state: &'a BTreeMap<String, Sample>,
    random_seed: Option<u64>,
}

impl Metadata {
    pub(crate) fn from_custom_text(json: &str) -> Result<Option<Self>, String> {
        #[derive(Deserialize)]
        struct Embedded {
            version: u32,
            task: Value,
            exports: BTreeMap<String, String>,
        }
        let metadata: Embedded = serde_json::from_str(json)
            .map_err(|error| format!("Invalid mujoco_world.task metadata: {error}"))?;
        if metadata.version != 1 {
            return Err(format!(
                "Unsupported mujoco_world.task version {}",
                metadata.version
            ));
        }
        if metadata.task.is_null() {
            return Ok(None);
        }
        let task = serde_json::from_value(metadata.task)
            .map_err(|error| format!("Invalid mujoco_world.task metadata: {error}"))?;
        Ok(Some(Self {
            task,
            exports: metadata.exports,
        }))
    }

    pub fn parse(json: &str) -> Result<Option<Self>, String> {
        if json.is_empty() {
            return Ok(None);
        }
        serde_json::from_str(json)
            .map(Some)
            .map_err(|e| format!("Invalid task metadata: {e}"))
    }

    fn name<'a>(&'a self, name: &'a str) -> &'a str {
        self.exports.get(name).map(String::as_str).unwrap_or(name)
    }

    fn joint(&self, model: &Model, name: &str) -> Result<usize, String> {
        model
            .joint_id(self.name(name))
            .ok_or_else(|| format!("Unknown task joint {name:?}"))
    }

    fn joint_slots(
        &self,
        model: &Model,
        name: &str,
        velocity: bool,
    ) -> Result<std::ops::Range<usize>, String> {
        let id = self.joint(model, name)?;
        Ok(if velocity {
            model.joint_dofs(id).unwrap()
        } else {
            model.joint_qpos(id).unwrap()
        })
    }

    fn write_slots(&self, model: &Model, write: &Write) -> Result<Vec<usize>, String> {
        let slots = self.joint_slots(model, &write.name, write.velocity)?;
        let Some(index) = &write.index else {
            return Ok(slots.collect());
        };
        let indexes = index
            .as_array()
            .map_or(std::slice::from_ref(index), Vec::as_slice);
        indexes
            .iter()
            .map(|index| {
                index
                    .as_u64()
                    .and_then(|index| usize::try_from(index).ok())
                    .filter(|&index| index < slots.len())
                    .map(|index| slots.start + index)
                    .ok_or_else(|| format!("Invalid task coordinate for joint {:?}", write.name))
            })
            .collect()
    }

    pub fn camera(&self, model: &Model) -> Result<Option<usize>, String> {
        self.task
            .camera
            .as_ref()
            .map(|name| {
                model
                    .camera_id(self.name(name))
                    .ok_or_else(|| format!("Unknown task camera {name:?}"))
            })
            .transpose()
    }

    pub fn image(&self) -> [u32; 2] {
        self.task.image.unwrap_or([128, 128])
    }
    pub fn groups(&self) -> Option<&[u32]> {
        self.task.groups.as_deref()
    }

    pub fn action_controls(&self, model: &Model) -> Result<Vec<(String, usize)>, String> {
        let mut used = BTreeSet::new();
        self.task
            .controls
            .iter()
            .flat_map(|group| &group.names)
            .map(|name| {
                let emitted = self.name(name);
                let index = model
                    .actuator_id(emitted)
                    .and_then(|id| model.actuator_controls(id))
                    .filter(|slots| slots.len() == 1)
                    .map(|slots| slots.start)
                    .ok_or_else(|| format!("Unknown task actuator {name:?}"))?;
                if !used.insert(index) {
                    return Err(format!("Duplicate task actuator {name:?}"));
                }
                Ok((emitted.into(), index))
            })
            .collect()
    }

    pub(crate) fn keyboard(&self, model: &Model) -> Result<crate::keyboard::Keyboard, String> {
        if self.task.keyboard.is_empty() {
            return Ok(Default::default());
        }
        crate::keyboard::Keyboard::compile(
            &self.task.keyboard,
            &self.action_controls(model)?,
            &self.exports,
        )
    }

    pub fn reset(&self, model: &Model, seed: u64) -> Result<(Data, Run), String> {
        let mut data = model.make_data()?;
        let mut reset_valid = true;
        let mut run = Run {
            values: BTreeMap::new(),
            ticks: 0,
            reset_valid: true,
        };
        self.camera(model)?;
        if self
            .image()
            .into_iter()
            .any(|side| side == 0 || side > 4096)
        {
            return Err("Task observation image dimensions must be in 1..=4096".into());
        }
        if self.task.horizon == Some(0) || self.task.settle > 1_000_000 {
            return Err(
                "Task horizon must be positive and settle cannot exceed 1000000 timesteps".into(),
            );
        }
        for write in &self.task.initial {
            self.write(model, &mut data, write, seed)?;
        }
        for (i, separation) in self.task.separations.iter().enumerate() {
            let moving = separation
                .moving
                .iter()
                .map(|name| self.joint_slots(model, name, false))
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .flatten()
                .collect::<Vec<_>>();
            let fixed = separation
                .fixed
                .iter()
                .map(|name| self.joint_slots(model, name, false))
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .flatten()
                .collect::<Vec<_>>();
            if moving.len() != fixed.len()
                || separation.attempts == 0
                || separation.attempts > 100_000
                || separation.distance < 0.
            {
                return Err("Invalid task separation dimensions, distance, or attempts".into());
            }
            let draws = self
                .task
                .initial
                .iter()
                .filter(|write| !write.velocity)
                .filter_map(|write| {
                    self.write_slots(model, write)
                        .ok()?
                        .iter()
                        .any(|slot| moving.contains(slot))
                        .then_some(write)
                })
                .collect::<Vec<_>>();
            let mut separated = false;
            for attempt in 0..separation.attempts {
                let distance = moving
                    .iter()
                    .zip(&fixed)
                    .map(|(&a, &b)| (data.qpos()[a] - data.qpos()[b]).powi(2))
                    .sum::<f64>();
                separated = distance.sqrt() >= separation.distance;
                if separated {
                    break;
                }
                if attempt + 1 < separation.attempts {
                    let [retry_seed] = seed_words(&[seed, i as u64, attempt as u64]);
                    for write in &draws {
                        self.write(model, &mut data, write, retry_seed)?;
                    }
                }
            }
            reset_valid &= separated;
        }
        data.normalize_quaternions();
        data.kinematics();
        let actions = self.action_controls(model)?;
        let mut start = 0;
        for group in &self.task.controls {
            if group.names.len() != group.initial.len() {
                return Err("Task controls need one initial value per action".into());
            }
            if let Some(osc) = &group.osc {
                let index = model
                    .controller_id(self.name(&osc.instance))
                    .ok_or_else(|| format!("Unknown OSC instance {:?}", osc.instance))?;
                for name in &osc.joints {
                    self.joint(model, name)?;
                }
                data.set_controller_reference(index)?;
            }
            for (expr, (_, index)) in group
                .initial
                .iter()
                .zip(&actions[start..start + group.names.len()])
            {
                data.ctrl_mut()[*index] = Context {
                    meta: self,
                    model,
                    data: &data,
                    state: &run.values,
                    random_seed: None,
                }
                .evaluate(expr)?
                .scalar()?
                .number();
            }
            start += group.names.len();
        }
        for _ in 0..self.task.settle {
            data.step()?;
        }
        let context = Context {
            meta: self,
            model,
            data: &data,
            state: &run.values,
            random_seed: Some(seed),
        };
        run.values = self
            .task
            .states
            .iter()
            .map(|(name, initial, _)| Ok((name.clone(), context.evaluate(initial)?)))
            .collect::<Result<_, String>>()?;
        run.reset_valid = reset_valid;
        self.inspect(model, &data, &run)?;
        let mut trial = Run {
            values: run.values.clone(),
            ticks: 0,
            reset_valid,
        };
        self.record_tick(model, &data, &mut trial)?;
        Ok((data, run))
    }

    fn write(
        &self,
        model: &Model,
        data: &mut Data,
        write: &Write,
        seed: u64,
    ) -> Result<(), String> {
        let slots = self.write_slots(model, write)?;
        let context = Context {
            meta: self,
            model,
            data,
            state: &BTreeMap::new(),
            random_seed: Some(seed),
        };
        let value = context.evaluate(&write.value)?;
        let values = value.scalars();
        if values.len() != slots.len() || values.iter().any(|value| !value.number().is_finite()) {
            return Err(format!(
                "Task reset for {:?} needs {} finite coordinates",
                write.name,
                slots.len()
            ));
        }
        let target = if write.velocity {
            data.qvel_mut()
        } else {
            data.qpos_mut()
        };
        for (slot, value) in slots.into_iter().zip(values) {
            target[slot] = value.number();
        }
        Ok(())
    }

    /// Update task bookkeeping after the caller advances the engine.
    pub fn record_tick(&self, model: &Model, data: &Data, run: &mut Run) -> Result<Output, String> {
        let context = Context {
            meta: self,
            model,
            data,
            state: &run.values,
            random_seed: None,
        };
        run.values = self
            .task
            .states
            .iter()
            .map(|(name, _, update)| Ok((name.clone(), context.evaluate(update)?)))
            .collect::<Result<_, String>>()?;
        run.ticks += 1;
        self.inspect(model, data, run)
    }

    pub fn inspect(&self, model: &Model, data: &Data, run: &Run) -> Result<Output, String> {
        let context = Context {
            meta: self,
            model,
            data,
            state: &run.values,
            random_seed: None,
        };
        let mut named = serde_json::Map::new();
        for (name, expr) in &self.task.observations {
            let sample = context
                .evaluate(expr)?
                .map(|x| Scalar::Number(f64::from(x.number() as f32)));
            named.insert(
                name.clone(),
                serde_json::to_value(sample).map_err(|e| e.to_string())?,
            );
        }
        let observation = if named.is_empty() {
            serde_json::json!({"qpos": data.qpos(), "qvel": data.qvel()})
        } else if let Some(unnamed) = named.remove("") {
            unnamed
        } else {
            Value::Object(named)
        };
        let flags = |list: &[Value]| {
            list.iter()
                .map(|expr| Ok(context.evaluate(expr)?.scalar()?.truth()))
                .collect::<Result<Vec<_>, String>>()
        };
        let success =
            !self.task.success.is_empty() && flags(&self.task.success)?.into_iter().all(|x| x);
        let terminated = flags(&self.task.terminate)?.into_iter().any(|x| x);
        let reward = self
            .task
            .reward
            .as_ref()
            .map(|expr| Ok::<_, String>(context.evaluate(expr)?.scalar()?.number()))
            .transpose()?
            .unwrap_or(f64::from(success));
        Ok(Output {
            observation,
            reward,
            success,
            terminated,
            truncated: self.task.horizon.is_some_and(|limit| run.ticks >= limit),
            reset_valid: run.reset_valid,
        })
    }
}

impl Context<'_> {
    fn evaluate(&self, expr: &Value) -> Result<Sample, String> {
        let op = string(&expr["op"])?;
        let args = expr
            .get("args")
            .map(array)
            .transpose()?
            .unwrap_or_default()
            .iter()
            .map(|arg| self.evaluate(arg))
            .collect::<Result<Vec<_>, _>>()?;
        let unary = |f: fn(f64) -> f64| -> Result<Sample, String> {
            let [a] = args.as_slice() else {
                return Err(format!("Task {op} needs one argument"));
            };
            Ok(a.map(|x| Scalar::Number(f(x.number()))))
        };
        let binary = |f: fn(f64, f64) -> Scalar| -> Result<Sample, String> {
            let [a, b] = args.as_slice() else {
                return Err(format!("Task {op} needs two arguments"));
            };
            Sample::elementwise([a, b], |[a, b]| f(a.number(), b.number()))
        };
        match op {
            "const" => Sample::from_json(&expr["value"]),
            "qpos" | "qvel" => {
                let velocity = op == "qvel";
                let slots = self
                    .meta
                    .joint_slots(self.model, string(&expr["name"])?, velocity)?;
                let values = if velocity {
                    &self.data.qvel()[slots]
                } else {
                    &self.data.qpos()[slots]
                };
                Ok(match values {
                    [value] => Sample::number(*value),
                    values => Sample::vector(values.iter().copied()),
                })
            }
            "pos" | "quat" => {
                let name = self.meta.name(string(&expr["name"])?);
                let lookup = |index: Option<usize>, poses: &[Isometry3<f64>]| {
                    index.and_then(|i| poses.get(i)).copied()
                };
                let pose = match string(&expr["kind"])? {
                    "geom" => lookup(self.model.geom_id(name), self.data.geom_poses()),
                    "body" => lookup(self.model.body_id(name), self.data.body_poses()),
                    "site" => lookup(self.model.site_id(name), self.data.site_poses()),
                    "camera" => self
                        .model
                        .camera_id(name)
                        .map(|id| self.data.camera_pose(id)),
                    _ => None,
                }
                .ok_or_else(|| format!("Unknown task pose {name:?}"))?;
                if op == "pos" {
                    Ok(Sample::vector(pose.translation.vector.iter().copied()))
                } else {
                    let q = pose.rotation.quaternion();
                    Ok(Sample::vector([q.w, q.i, q.j, q.k]))
                }
            }
            "state" => {
                let name = string(&expr["name"])?;
                self.state
                    .get(name)
                    .cloned()
                    .ok_or_else(|| format!("Unknown task state {name:?}"))
            }
            "uniform" | "choice" => {
                let seed = self
                    .random_seed
                    .ok_or("Random task expression requires reset")?;
                let draw = expr["draw"].as_u64().ok_or("Missing draw ID")?;
                let mut rng = Pcg::new(seed, draw);
                if op == "uniform" {
                    let lo = number(&expr["low"])?;
                    let hi = number(&expr["high"])?;
                    if hi < lo {
                        return Err("Task uniform range is reversed".into());
                    }
                    Ok(Sample::number(lo + (hi - lo) * rng.unit()))
                } else {
                    let values = array(&expr["values"])?;
                    let count = u32::try_from(values.len()).map_err(|e| e.to_string())?;
                    if count == 0 {
                        return Err("Task choice needs values".into());
                    }
                    Sample::from_json(&values[rng.choice(count) as usize])
                }
            }
            "normal" if number(&expr["deviation"])? == 0. => {
                self.random_seed
                    .ok_or("Random task expression requires reset")?;
                expr["draw"].as_u64().ok_or("Missing draw ID")?;
                Ok(Sample::number(number(&expr["mean"])?))
            }
            "cat" => Ok(Sample::Vector(
                args.iter()
                    .flat_map(|arg| arg.scalars().iter().cloned())
                    .collect(),
            )),
            "index" => {
                let [Sample::Vector(items)] = args.as_slice() else {
                    return Err("Task index needs a vector".into());
                };
                let at = |value: &Value| {
                    let index = value.as_i64().ok_or("Invalid task index")?;
                    let index = if index < 0 {
                        items.len() as i64 + index
                    } else {
                        index
                    };
                    items
                        .get(index as usize)
                        .cloned()
                        .ok_or("Task index out of bounds")
                };
                if let Some(indices) = expr["at"].as_array() {
                    Ok(Sample::Vector(
                        indices.iter().map(at).collect::<Result<_, _>>()?,
                    ))
                } else {
                    Ok(Sample::Scalar(at(&expr["at"])?))
                }
            }
            "abs" => unary(f64::abs),
            "sin" => unary(f64::sin),
            "cos" => unary(f64::cos),
            "arccos" => unary(f64::acos),
            "tanh" => unary(f64::tanh),
            "neg" => unary(|x| -x),
            "float" => unary(|x| x),
            "not" => Ok(Sample::boolean(!one(&args)?.scalar()?.truth())),
            "all" => Ok(Sample::boolean(
                one(&args)?.scalars().iter().all(Scalar::truth),
            )),
            "norm" | "unit" => {
                let x = one(&args)?;
                let norm = x
                    .scalars()
                    .iter()
                    .map(|x| x.number().powi(2))
                    .sum::<f64>()
                    .sqrt();
                if op == "unit" {
                    Ok(x.map(|v| Scalar::Number(v.number() / norm.max(1e-12))))
                } else {
                    Ok(Sample::number(norm))
                }
            }
            "qinv" => {
                let [w, x, y, z] = one(&args)?.numbers()?;
                let divisor = w * w + x * x + y * y + z * z;
                if divisor == 0. {
                    return Err("Cannot invert zero task quaternion".into());
                }
                Ok(Sample::vector([w, -x, -y, -z].map(|x| x / divisor)))
            }
            "add" => binary(|a, b| Scalar::Number(a + b)),
            "sub" => binary(|a, b| Scalar::Number(a - b)),
            "mul" => binary(|a, b| Scalar::Number(a * b)),
            "div" => binary(|a, b| Scalar::Number(a / b)),
            "minimum" => binary(|a, b| Scalar::Number(a.min(b))),
            "lt" => binary(|a, b| Scalar::Bool(a < b)),
            "le" => binary(|a, b| Scalar::Bool(a <= b)),
            "gt" => binary(|a, b| Scalar::Bool(a > b)),
            "ge" => binary(|a, b| Scalar::Bool(a >= b)),
            "and" => binary(|a, b| Scalar::Bool(a != 0. && b != 0.)),
            "dot" => {
                let [a, b] = args.as_slice() else {
                    return Err("Task dot needs two arguments".into());
                };
                if a.scalars().len() != b.scalars().len() {
                    return Err("Invalid task dot dimensions".into());
                }
                Ok(Sample::number(
                    a.scalars()
                        .iter()
                        .zip(b.scalars())
                        .map(|(a, b)| a.number() * b.number())
                        .sum(),
                ))
            }
            "cross" | "qmul" | "rotate" => {
                let [a, b] = args.as_slice() else {
                    return Err(format!("Task {op} needs two arguments"));
                };
                if op == "cross" {
                    return Ok(Sample::vector(
                        vector(a)?.cross(&vector(b)?).iter().copied(),
                    ));
                }
                let q = quaternion(a)?;
                if op == "qmul" {
                    let product = q * quaternion(b)?;
                    return Ok(Sample::vector([product.w, product.i, product.j, product.k]));
                }
                let v = vector(b)?;
                let axis = q.vector().into_owned();
                Ok(Sample::vector(
                    (v + 2. * axis.cross(&(axis.cross(&v) + q.w * v)))
                        .iter()
                        .copied(),
                ))
            }
            "select" | "clip" => {
                let [a, b, c] = args.as_slice() else {
                    return Err(format!("Task {op} needs three arguments"));
                };
                Sample::elementwise([a, b, c], |[a, b, c]| {
                    if op == "clip" {
                        Scalar::Number(a.number().max(b.number()).min(c.number()))
                    } else if a.truth() {
                        b.clone()
                    } else {
                        c.clone()
                    }
                })
            }
            "coverage" => {
                let [goal, pose] = args.as_slice() else {
                    return Err("Task coverage needs goal and pose".into());
                };
                let target = triangles(goal.numbers()?, &expr["a"])?;
                let block = triangles(pose.numbers()?, &expr["b"])?;
                let mut overlap = 0.;
                let total = target.iter().map(|t| area(t)).sum::<f64>();
                if total <= 0. {
                    return Err("Task coverage needs positive target area".into());
                }
                for a in &target {
                    for b in &block {
                        overlap += area(&clip_polygon(a, b));
                    }
                }
                Ok(Sample::number((overlap / total).clamp(0., 1.)))
            }
            _ => Err(format!("Unsupported browser task expression {op:?}")),
        }
        .and_then(|sample| {
            if sample.scalars().iter().any(|v| !v.number().is_finite()) {
                Err(format!("Nonfinite result from task {op}"))
            } else {
                Ok(sample)
            }
        })
    }
}

fn string(value: &Value) -> Result<&str, String> {
    value.as_str().ok_or_else(|| "Expected task string".into())
}
fn number(value: &Value) -> Result<f64, String> {
    value.as_f64().ok_or_else(|| "Expected task number".into())
}
fn array(value: &Value) -> Result<&[Value], String> {
    value
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| "Expected task array".into())
}
fn one(args: &[Sample]) -> Result<&Sample, String> {
    if let [a] = args {
        Ok(a)
    } else {
        Err("Expected one task argument".into())
    }
}
fn vector(a: &Sample) -> Result<Vector3<f64>, String> {
    Ok(a.numbers()?.into())
}
fn quaternion(a: &Sample) -> Result<Quaternion<f64>, String> {
    let [w, x, y, z] = a.numbers()?;
    Ok(Quaternion::new(w, x, y, z))
}

type Point = Vector2<f64>;

fn triangles([x, y, angle]: [f64; 3], value: &Value) -> Result<Vec<[Point; 3]>, String> {
    let (sin, cos) = angle.sin_cos();
    array(value)?
        .iter()
        .map(|triangle| {
            let [a, b, c] = array(triangle)? else {
                return Err("Coverage expects triangles".into());
            };
            let transform = |point: &Value| -> Result<Point, String> {
                let [a, b] = array(point)? else {
                    return Err("Coverage expects two-dimensional vertices".into());
                };
                let (a, b) = (number(a)?, number(b)?);
                Ok(Point::new(x + cos * a - sin * b, y + sin * a + cos * b))
            };
            Ok([transform(a)?, transform(b)?, transform(c)?])
        })
        .collect()
}

fn cross(a: Point, b: Point) -> f64 {
    a.x * b.y - a.y * b.x
}

fn area(polygon: &[Point]) -> f64 {
    polygon
        .iter()
        .zip(polygon.iter().cycle().skip(1))
        .map(|(&a, &b)| cross(a, b))
        .sum::<f64>()
        .abs()
        * 0.5
}

fn clip_polygon(subject: &[Point; 3], clip: &[Point; 3]) -> Vec<Point> {
    let orientation = cross(clip[1] - clip[0], clip[2] - clip[0]).signum();
    let mut polygon = subject.to_vec();
    let mut next = Vec::with_capacity(7);
    for (&a, &b) in clip.iter().zip(clip.iter().cycle().skip(1)) {
        let Some(&last) = polygon.last() else {
            break;
        };
        let mut previous = last;
        let mut before = orientation * cross(b - a, last - a);
        for &point in &polygon {
            let after = orientation * cross(b - a, point - a);
            if (before < 0.) != (after < 0.) {
                next.push(previous + (point - previous) * (before / (before - after)));
            }
            if after >= 0. {
                next.push(point);
            }
            previous = point;
            before = after;
        }
        std::mem::swap(&mut polygon, &mut next);
        next.clear();
    }
    polygon
}
