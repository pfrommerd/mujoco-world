//! Declarative tasks: the program TSX worlds declare, and its evaluation.
//!
//! A [`Spec`] is built in TSX through the `task`, `e`, and `dist` bindings and
//! travels as JSON in the model's `mujoco_world.task` custom text. [`Task::bind`]
//! resolves it against any [`ModelView`](mujoco_core::view::ModelView), and the
//! bound task resets and evaluates episodes on any
//! [`DataView`](mujoco_core::view::DataView): the browser's Rust engine, the
//! native bindings, or state borrowed from the `mujoco` Python package.
mod eval;
mod geometry;
pub mod keyboard;
mod random;
mod spec;
mod value;
mod ziggurat;

#[cfg(feature = "compiler")]
pub(crate) mod js;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value as Json};

pub use eval::{ControlGroup, Observation, ObservedValue, OscBinding, Output, Run, Task};
pub use keyboard::{Axis, Binding, Command, KeyBinding, KeyCommand};
pub use spec::{
    Binary, Controls, Expr, GeomRef, Indices, ObservationSpec, Osc, PoseKind, Separation, Spec,
    State, Subgoal, Ternary, Triangle, Unary, Write, from_json,
};
pub use value::{Scalar, Value};

/// Name of the custom text that carries a world's task and public names.
pub const TASK_TEXT: &str = "mujoco_world.task";

/// The contents of the `mujoco_world.task` custom text.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metadata {
    pub version: u32,
    pub task: Option<Spec>,
    pub parameters: Map<String, Json>,
    pub exports: BTreeMap<String, String>,
}

impl Metadata {
    pub const VERSION: u32 = 1;

    /// Parse and check the custom text.
    pub fn parse(text: &str) -> Result<Self, String> {
        let metadata: Self =
            from_json(text).map_err(|error| format!("Invalid {TASK_TEXT} metadata: {error}"))?;
        if metadata.version != Self::VERSION {
            return Err(format!(
                "Unsupported {TASK_TEXT} version {}",
                metadata.version
            ));
        }
        Ok(metadata)
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("task metadata serializes to JSON")
    }
}
