//! The declarative task program and its JSON form.
//!
//! TSX worlds build a [`Spec`] through the `task`, `e`, and `dist` bindings. The
//! compiler stores its serde serialization in the model's `mujoco_world.task`
//! custom text, and every runtime reads it back into the same types.
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};
use serde_json::{Map, Value as Json, json};

use super::keyboard::Binding;
use super::value::{Scalar, Value};

/// A complete task program.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Spec {
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub initial: Vec<Write>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub targets: Vec<Write>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub separations: Vec<Separation>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub controls: Vec<Controls>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub keyboard: Vec<Binding>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub states: Vec<State>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub observations: Vec<ObservationSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reward: Option<Expr>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub success: Vec<Expr>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub terminate: Vec<Expr>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub subgoals: Vec<Subgoal>,
    #[serde(skip_serializing_if = "Option::is_none", deserialize_with = "count")]
    pub horizon: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none", deserialize_with = "count")]
    pub settle: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub controller: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub groups: Option<Vec<u32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image: Option<[u32; 2]>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub instructions: Vec<String>,
    /// Free-form JSON metadata, merged from every `task.meta` call.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meta: Option<Map<String, Json>>,
}

/// Accept integral JavaScript numbers, which can arrive as floats.
fn count<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<u64>, D::Error> {
    let Some(value) = Option::<f64>::deserialize(deserializer)? else {
        return Ok(None);
    };
    if value.fract() != 0. || !(0. ..=u64::MAX as f64).contains(&value) {
        return Err(D::Error::custom(
            "Task settle and horizon must be non-negative integers",
        ));
    }
    Ok(Some(value as u64))
}

/// Assign a joint's position or velocity coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Write {
    pub name: String,
    pub value: Expr,
    /// Coordinates of the joint to write; all of them when absent.
    #[serde(default)]
    pub index: Option<Indices>,
    pub velocity: bool,
}

/// Redraw the initial positions of `moving` until they are `distance` from `fixed`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Separation {
    pub moving: Vec<String>,
    pub fixed: Vec<String>,
    pub distance: f64,
    pub attempts: u64,
}

/// A group of action controls and their reset values.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Controls {
    pub names: Vec<String>,
    pub initial: Vec<Expr>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub osc: Option<Osc>,
}

/// An operational-space controller whose reference is seeded at reset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Osc {
    pub instance: String,
    pub joints: Vec<String>,
}

/// A value carried across steps: `[name, initial, update]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct State(pub String, pub Expr, pub Expr);

/// A named observation, or the sole observation when the name is empty.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ObservationSpec(pub String, pub Expr);

/// A named predicate reported alongside success.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Subgoal(pub String, pub Expr);

/// One coordinate index or a list of them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Indices {
    One(i64),
    Many(Vec<i64>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PoseKind {
    Body,
    Geom,
    Site,
    Camera,
}

/// A geom by name, or every geom in a body's subtree.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum GeomRef {
    Geom(String),
    Body { body: String },
}

/// A triangle of planar points.
pub type Triangle = [[f64; 2]; 3];

macro_rules! operators {
    ($name:ident, $arity:literal, $($variant:ident = $text:literal),* $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum $name {
            $($variant),*
        }

        impl $name {
            pub const ALL: &[Self] = &[$(Self::$variant),*];
            pub const ARITY: usize = $arity;

            pub const fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => $text),*
                }
            }

            pub fn from_name(name: &str) -> Option<Self> {
                match name {
                    $($text => Some(Self::$variant),)*
                    _ => None,
                }
            }
        }
    };
}

operators!(
    Unary,
    1,
    Abs = "abs",
    Cos = "cos",
    Sin = "sin",
    Arccos = "arccos",
    Neg = "neg",
    Norm = "norm",
    Unit = "unit",
    Not = "not",
    All = "all",
    Any = "any",
    Float = "float",
    Qinv = "qinv",
    Tanh = "tanh",
    Sqrt = "sqrt",
    Exp = "exp",
    Sum = "sum",
    Amax = "amax",
    Amin = "amin",
);
operators!(
    Binary,
    2,
    Add = "add",
    Sub = "sub",
    Mul = "mul",
    Div = "div",
    Minimum = "minimum",
    Maximum = "maximum",
    Lt = "lt",
    Le = "le",
    Gt = "gt",
    Ge = "ge",
    And = "and",
    Or = "or",
    Dot = "dot",
    Cross = "cross",
    Qmul = "qmul",
    Rotate = "rotate",
);
operators!(Ternary, 3, Clip = "clip", Select = "select");

/// A task expression evaluated against simulation state.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Const(Value),
    /// Concatenate scalars and vectors.
    Cat(Vec<Expr>),
    Unary(Unary, Box<Expr>),
    Binary(Binary, Box<[Expr; 2]>),
    Ternary(Ternary, Box<[Expr; 3]>),
    Qpos(String),
    Qvel(String),
    State(String),
    Pos(PoseKind, String),
    Quat(PoseKind, String),
    Index(Box<Expr>, Indices),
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
    /// Fraction of the goal triangles `a` at `goal` covered by `b` at `pose`.
    Coverage {
        goal: Box<Expr>,
        pose: Box<Expr>,
        a: Vec<Triangle>,
        b: Vec<Triangle>,
    },
    /// Distance from a body's frame to the bottom of its collision geometry.
    Bottom {
        body: String,
        quat: [f64; 4],
    },
    /// Whether sampled surface points of `a` and `b` boxes come within `slack`.
    SampledContact {
        a: Vec<String>,
        b: Vec<String>,
        slack: f64,
    },
    /// Whether an active contact touches `a` and `b` (any other geom when empty).
    Contact {
        a: Vec<GeomRef>,
        b: Vec<GeomRef>,
    },
}

impl Expr {
    /// Child expressions, in evaluation order.
    pub fn children(&self) -> Vec<&Expr> {
        match self {
            Self::Cat(args) => args.iter().collect(),
            Self::Unary(_, a) | Self::Index(a, _) => vec![a],
            Self::Binary(_, args) => args.iter().collect(),
            Self::Ternary(_, args) => args.iter().collect(),
            Self::Coverage { goal, pose, .. } => vec![goal, pose],
            _ => Vec::new(),
        }
    }

    fn to_json(&self) -> Json {
        let args = |args: &mut dyn Iterator<Item = &Expr>| -> Json {
            Json::Array(args.map(Expr::to_json).collect())
        };
        match self {
            Self::Const(value) => json!({"op": "const", "value": value}),
            Self::Cat(items) => json!({"op": "cat", "args": args(&mut items.iter())}),
            Self::Unary(op, a) => json!({"op": op.name(), "args": [a.to_json()]}),
            Self::Binary(op, xs) => json!({"op": op.name(), "args": args(&mut xs.iter())}),
            Self::Ternary(op, xs) => json!({"op": op.name(), "args": args(&mut xs.iter())}),
            Self::Qpos(name) => json!({"op": "qpos", "name": name}),
            Self::Qvel(name) => json!({"op": "qvel", "name": name}),
            Self::State(name) => json!({"op": "state", "name": name}),
            Self::Pos(kind, name) => json!({"op": "pos", "kind": kind, "name": name}),
            Self::Quat(kind, name) => json!({"op": "quat", "kind": kind, "name": name}),
            Self::Index(a, at) => json!({"op": "index", "args": [a.to_json()], "at": at}),
            Self::Uniform { low, high, draw } => {
                json!({"op": "uniform", "low": low, "high": high, "draw": draw})
            }
            Self::Normal {
                mean,
                deviation,
                draw,
            } => json!({"op": "normal", "mean": mean, "deviation": deviation, "draw": draw}),
            Self::Choice { values, draw } => {
                json!({"op": "choice", "values": values, "draw": draw})
            }
            Self::Coverage { goal, pose, a, b } => json!({
                "op": "coverage", "args": [goal.to_json(), pose.to_json()], "a": a, "b": b,
            }),
            Self::Bottom { body, quat } => json!({"op": "bottom", "name": body, "quat": quat}),
            Self::SampledContact { a, b, slack } => {
                json!({"op": "sampled_contact", "a": a, "b": b, "slack": slack})
            }
            Self::Contact { a, b } => json!({"op": "contact", "a": a, "b": b}),
        }
    }

    fn from_json(value: Json) -> Result<Self, String> {
        let Json::Object(mut node) = value else {
            return Err("Expected a task expression object".into());
        };
        let op = match node.remove("op") {
            Some(Json::String(op)) => op,
            _ => return Err("Task expression is missing its op".into()),
        };
        let fields: &[&str] = match op.as_str() {
            "const" => &["value"],
            "cat" => &["args"],
            "qpos" | "qvel" | "state" => &["name"],
            "pos" | "quat" => &["kind", "name"],
            "index" => &["args", "at"],
            "uniform" => &["low", "high", "draw"],
            "normal" => &["mean", "deviation", "draw"],
            "choice" => &["values", "draw"],
            "coverage" => &["args", "a", "b"],
            "bottom" => &["name", "quat"],
            "sampled_contact" => &["a", "b", "slack"],
            "contact" => &["a", "b"],
            _ if Unary::from_name(&op).is_some()
                || Binary::from_name(&op).is_some()
                || Ternary::from_name(&op).is_some() =>
            {
                &["args"]
            }
            _ => return Err(format!("Unknown task expression {op:?}")),
        };
        if let Some(extra) = node.keys().find(|key| !fields.contains(&key.as_str())) {
            return Err(format!("Unknown field {extra:?} in task expression {op:?}"));
        }
        let mut take = |field: &str| {
            node.remove(field)
                .ok_or_else(|| format!("Task expression {op:?} is missing {field:?}"))
        };
        fn parse<T: serde::de::DeserializeOwned>(op: &str, value: Json) -> Result<T, String> {
            serde_json::from_value(value).map_err(|error| format!("Invalid task {op}: {error}"))
        }
        let args = |value: Json, arity: Option<usize>| -> Result<Vec<Expr>, String> {
            let Json::Array(items) = value else {
                return Err(format!("Task {op} arguments must be an array"));
            };
            if arity.is_some_and(|arity| arity != items.len()) {
                return Err(format!("Incorrect argument count for task {op}"));
            }
            items.into_iter().map(Expr::from_json).collect()
        };
        let fixed = |value: Json, arity| args(value, Some(arity));
        Ok(match op.as_str() {
            "const" => Self::Const(parse(&op, take("value")?)?),
            "cat" => Self::Cat(args(take("args")?, None)?),
            "qpos" => Self::Qpos(parse(&op, take("name")?)?),
            "qvel" => Self::Qvel(parse(&op, take("name")?)?),
            "state" => Self::State(parse(&op, take("name")?)?),
            "pos" => Self::Pos(parse(&op, take("kind")?)?, parse(&op, take("name")?)?),
            "quat" => Self::Quat(parse(&op, take("kind")?)?, parse(&op, take("name")?)?),
            "index" => {
                let [a] = <[Expr; 1]>::try_from(fixed(take("args")?, 1)?).unwrap();
                Self::Index(Box::new(a), parse(&op, take("at")?)?)
            }
            "uniform" => Self::Uniform {
                low: parse(&op, take("low")?)?,
                high: parse(&op, take("high")?)?,
                draw: parse(&op, take("draw")?)?,
            },
            "normal" => Self::Normal {
                mean: parse(&op, take("mean")?)?,
                deviation: parse(&op, take("deviation")?)?,
                draw: parse(&op, take("draw")?)?,
            },
            "choice" => Self::Choice {
                values: parse(&op, take("values")?)?,
                draw: parse(&op, take("draw")?)?,
            },
            "coverage" => {
                let [goal, pose] = <[Expr; 2]>::try_from(fixed(take("args")?, 2)?).unwrap();
                Self::Coverage {
                    goal: Box::new(goal),
                    pose: Box::new(pose),
                    a: parse(&op, take("a")?)?,
                    b: parse(&op, take("b")?)?,
                }
            }
            "bottom" => Self::Bottom {
                body: parse(&op, take("name")?)?,
                quat: parse(&op, take("quat")?)?,
            },
            "sampled_contact" => Self::SampledContact {
                a: parse(&op, take("a")?)?,
                b: parse(&op, take("b")?)?,
                slack: parse(&op, take("slack")?)?,
            },
            "contact" => Self::Contact {
                a: parse(&op, take("a")?)?,
                b: parse(&op, take("b")?)?,
            },
            _ => {
                let items = take("args")?;
                if let Some(unary) = Unary::from_name(&op) {
                    let [a] = <[Expr; 1]>::try_from(fixed(items, 1)?).unwrap();
                    Self::Unary(unary, Box::new(a))
                } else if let Some(binary) = Binary::from_name(&op) {
                    let xs = <[Expr; 2]>::try_from(fixed(items, 2)?).unwrap();
                    Self::Binary(binary, Box::new(xs))
                } else {
                    let ternary = Ternary::from_name(&op).expect("checked above");
                    let xs = <[Expr; 3]>::try_from(fixed(items, 3)?).unwrap();
                    Self::Ternary(ternary, Box::new(xs))
                }
            }
        })
    }

    pub fn number(value: f64) -> Self {
        Self::Const(Value::Scalar(Scalar::Number(value)))
    }
}

impl Serialize for Expr {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.to_json().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Expr {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::from_json(Json::deserialize(deserializer)?).map_err(D::Error::custom)
    }
}

impl Spec {
    /// Parse the JSON form, as stored in the `mujoco_world.task` custom text.
    pub fn from_json(text: &str) -> Result<Self, String> {
        from_json(text).map_err(|error| format!("Invalid task: {error}"))
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("task specs serialize to JSON")
    }

    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// Parse JSON without serde_json's nesting limit, since goals nest deeply.
pub fn from_json<T: serde::de::DeserializeOwned>(text: &str) -> serde_json::Result<T> {
    let mut deserializer = serde_json::Deserializer::from_str(text);
    deserializer.disable_recursion_limit();
    let value = T::deserialize(&mut deserializer)?;
    deserializer.end()?;
    Ok(value)
}
