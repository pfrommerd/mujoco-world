//! Web export and viewer for portable mujoco-world bundles.
use std::collections::BTreeMap;

use mujoco_core::{Assets, Data, Model};
use mujoco_world::task::{Metadata, Run, Spec, TASK_TEXT, Task, from_json};
use serde::Deserialize;

mod keyboard;

#[cfg(any(test, target_arch = "wasm32"))]
mod graphics;

#[cfg(target_arch = "wasm32")]
mod ui;
#[cfg(target_arch = "wasm32")]
mod viewer;
#[cfg(target_arch = "wasm32")]
pub use ui::launch;
#[cfg(target_arch = "wasm32")]
mod renderer;

pub use mujoco_world::task;

pub struct World {
    pub model: Model,
    pub data: Data,
    pub task: Option<(Task, Run)>,
    keyboard: keyboard::Keyboard,
    seed: u64,
}

/// Task metadata supplied beside a model that does not embed it.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Supplied {
    task: Spec,
    exports: BTreeMap<String, String>,
}

impl World {
    pub fn load(xml: &str, assets: &Assets, task: &str, seed: u64) -> Result<Self, String> {
        Self::load_bytes("model.xml", xml.as_bytes(), assets, task, seed)
    }

    /// Load a model and start its task, preferring task metadata embedded in the model.
    pub fn load_bytes(
        entry: &str,
        bytes: &[u8],
        assets: &Assets,
        task: &str,
        seed: u64,
    ) -> Result<Self, String> {
        let model = Model::from_bytes(entry, bytes, assets)?;
        let program = if let Some(text) = model.custom_text(TASK_TEXT) {
            let metadata = Metadata::parse(text)?;
            metadata.task.map(|spec| (spec, metadata.exports))
        } else if task.is_empty() {
            None
        } else {
            let supplied: Supplied =
                from_json(task).map_err(|error| format!("Invalid task metadata: {error}"))?;
            Some((supplied.task, supplied.exports))
        };
        let task = program
            .map(|(spec, exports)| Task::bind(spec, exports, &model))
            .transpose()?;
        let keyboard = task
            .as_ref()
            .map(|task| keyboard::Keyboard::new(task.keyboard()))
            .unwrap_or_default();
        let (data, task) = if let Some(task) = task {
            let (data, run) = start(&model, &task, seed)?;
            (data, Some((task, run)))
        } else {
            (model.make_data()?, None)
        };
        Ok(Self {
            model,
            data,
            task,
            keyboard,
            seed,
        })
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.keyboard.clear();
        if let Some((task, run)) = &mut self.task {
            (self.data, *run) = start(&self.model, task, self.seed)?;
        } else {
            self.data.reset();
        }
        Ok(())
    }
}

/// Reset an episode, then evaluate it and a trial tick so unsupported
/// expressions fail at load rather than during playback.
fn start(model: &Model, task: &Task, seed: u64) -> Result<(Data, Run), String> {
    let mut data = model.make_data()?;
    let run = task.reset(&mut data, seed)?;
    task.evaluate(&data, &run)?;
    task.record_tick(&data, &mut run.clone())?;
    Ok((data, run))
}
