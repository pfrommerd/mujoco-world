//! Web export and viewer for portable mujoco-world bundles.
use std::collections::BTreeMap;

use mujoco_core::{Assets, Data, Model};
use mujoco_world::task::{Metadata, Run, Spec, TASK_TEXT, Task, from_json};
use serde::Deserialize;

mod keyboard;

#[cfg(any(test, target_arch="wasm32"))]
mod graphics;

#[cfg(target_arch = "wasm32")]
mod browser;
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

#[cfg(all(feature = "extension-module", not(target_arch = "wasm32")))]
mod python {
    use super::*;
    use mujoco_world::{AssetRepository, CompiledWorld, pack_mjz};
    use pyo3::{
        exceptions::PyValueError,
        prelude::*,
        types::{PyBytes, PyDict},
    };
    use std::path::{Path, PathBuf};

    type SourceBundle<'py> = (String, Bound<'py, PyDict>, Option<String>);

    #[pyclass(frozen)]
    struct SourceRepository {
        repository: AssetRepository,
        root: PathBuf,
    }

    #[pymethods]
    impl SourceRepository {
        #[new]
        fn new(py: Python<'_>, start: PathBuf) -> PyResult<Self> {
            py.detach(|| {
                if !start.is_dir() {
                    return Err(format!(
                        "Repository discovery needs a directory: {}",
                        start.display()
                    ));
                }
                let repository = AssetRepository::discover(&start)?;
                let root = repository
                    .project_root()
                    .ok_or("Repository has no project root")?
                    .to_owned();
                Ok(Self { repository, root })
            })
            .map_err(PyValueError::new_err)
        }

        fn compile<'py>(&self, py: Python<'py>, source: &str) -> PyResult<SourceBundle<'py>> {
            let CompiledWorld {
                xml,
                assets,
                task,
                exports,
                ..
            } = py
                .detach(|| self.compile_source(source))
                .map_err(PyValueError::new_err)?;
            let metadata = task
                .map(|task| serde_json::json!({ "task": task, "exports": exports }).to_string());
            let files = PyDict::new(py);
            for (name, data) in assets {
                files.set_item(name, PyBytes::new(py, &data))?;
            }
            Ok((xml, files, metadata))
        }

        fn compile_mjb<'py>(&self, py: Python<'py>, source: &str) -> PyResult<Bound<'py, PyBytes>> {
            let bytes = py
                .detach(|| {
                    let path = Path::new(source);
                    let is_archive =
                        path.extension()
                            .and_then(|ext| ext.to_str())
                            .is_some_and(|ext| {
                                ["mjb", "mjz", "zip"]
                                    .iter()
                                    .any(|kind| ext.eq_ignore_ascii_case(kind))
                            });
                    let model = if is_archive && !source.starts_with('@') {
                        let resolved = self.local_source(source)?;
                        let bytes = std::fs::read(&resolved)
                            .map_err(|error| format!("{resolved}: {error}"))?;
                        let entry = path
                            .file_name()
                            .and_then(|name| name.to_str())
                            .ok_or("Invalid model filename")?;
                        Model::from_bytes(entry, &bytes, &Assets::new())?
                    } else {
                        let world = self.compile_source(source)?;
                        let assets = world
                            .assets
                            .into_iter()
                            .map(|(name, bytes)| (name, bytes.to_vec()))
                            .collect();
                        Model::from_xml(&world.xml, &assets)?
                    };
                    model.to_hermetic_mjb()
                })
                .map_err(PyValueError::new_err)?;
            Ok(PyBytes::new(py, &bytes))
        }

        fn read_model_file<'py>(
            &self,
            py: Python<'py>,
            source: &str,
        ) -> PyResult<Bound<'py, PyBytes>> {
            let data = py
                .detach(|| {
                    let path = self.local_source(source)?;
                    std::fs::read(&path).map_err(|error| format!("{path}: {error}"))
                })
                .map_err(PyValueError::new_err)?;
            Ok(PyBytes::new(py, &data))
        }

        fn source_location(&self, py: Python<'_>, source: &str) -> PyResult<(PathBuf, String)> {
            py.detach(|| {
                self.local_source(source)
                    .map(|path| (self.root.clone(), path))
            })
            .map_err(PyValueError::new_err)
        }
    }

    impl SourceRepository {
        fn compile_source(&self, source: &str) -> Result<CompiledWorld, String> {
            let source = if source.starts_with('@') {
                source.to_owned()
            } else {
                self.local_source(source)?
            };
            self.repository
                .load(&source)?
                .compile(0, &Default::default())
        }

        fn local_source(&self, source: &str) -> Result<String, String> {
            if source.contains("://") {
                return Err("Enter a local source path or a configured repository alias".into());
            }
            let path = self.root.join(Path::new(source));
            let resolved = path.canonicalize().map_err(|e| format!("{source}: {e}"))?;
            if !resolved.starts_with(&self.root) {
                return Err("World source is outside the project root".into());
            }
            if !resolved.is_file() {
                return Err("World path must be a source file or repository alias".into());
            }
            resolved
                .into_os_string()
                .into_string()
                .map_err(|_| "World path is not UTF-8".into())
        }
    }

    #[pyfunction]
    fn encode_mjb<'py>(
        py: Python<'py>,
        entry: String,
        model: Vec<u8>,
        assets: Assets,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py
            .detach(|| Model::from_bytes(&entry, &model, &assets)?.to_hermetic_mjb())
            .map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyfunction]
    fn encode_mjz<'py>(
        py: Python<'py>,
        xml: Vec<u8>,
        assets: Assets,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py
            .detach(|| pack_mjz(&xml, &assets))
            .map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyfunction]
    fn validate(
        py: Python<'_>,
        entry: String,
        model: Vec<u8>,
        assets: Assets,
        metadata: String,
        task_seed: u64,
    ) -> PyResult<String> {
        py.detach(|| {
            World::load_bytes(&entry, &model, &assets, &metadata, task_seed)
                .map(|world| world.model.name().to_owned())
        })
        .map_err(PyValueError::new_err)
    }

    #[pymodule]
    fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
        module.add_class::<SourceRepository>()?;
        module.add_function(wrap_pyfunction!(validate, module)?)?;
        module.add_function(wrap_pyfunction!(encode_mjb, module)?)?;
        module.add_function(wrap_pyfunction!(encode_mjz, module)?)?;
        Ok(())
    }
}
