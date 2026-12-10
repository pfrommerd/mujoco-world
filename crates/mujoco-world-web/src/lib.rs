//! Web export and viewer for portable mujoco-world bundles.
use mujoco_core::{Assets, Data, Model};

mod keyboard;
mod random;
pub mod task;

#[cfg(target_arch = "wasm32")]
mod browser;
#[cfg(target_arch = "wasm32")]
mod renderer;

pub struct World {
    pub model: Model,
    pub data: Data,
    pub task: Option<(task::Metadata, task::Run)>,
    keyboard: keyboard::Keyboard,
    seed: u64,
}

impl World {
    pub fn load(xml: &str, assets: &Assets, task: &str, seed: u64) -> Result<Self, String> {
        let model = Model::from_xml(xml, assets)?;
        let metadata = task::Metadata::parse(task)?;
        let keyboard = metadata
            .as_ref()
            .map(|metadata| metadata.keyboard(&model))
            .transpose()?
            .unwrap_or_default();
        let (data, task) = if let Some(metadata) = metadata {
            let (data, run) = metadata.reset(&model, seed)?;
            (data, Some((metadata, run)))
        } else {
            (Data::new(&model), None)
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
            (self.data, *run) = task.reset(&self.model, self.seed)?;
        } else {
            self.data = Data::new(&self.model);
        }
        Ok(())
    }
}

#[cfg(all(feature = "extension-module", not(target_arch = "wasm32")))]
mod python {
    use super::*;
    use mujoco_world_compiler::{AssetRepository, CompiledWorld};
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
                .detach(|| {
                    let source = if source.starts_with('@') {
                        source.to_owned()
                    } else {
                        self.local_source(source)?
                    };
                    self.repository
                        .load(&source)?
                        .compile(0, &Default::default())
                })
                .map_err(PyValueError::new_err)?;
            let metadata = task
                .map(|task| serde_json::json!({ "task": task, "exports": exports }).to_string());
            let files = PyDict::new(py);
            for (name, data) in assets {
                files.set_item(name, PyBytes::new(py, &data))?;
            }
            Ok((xml, files, metadata))
        }
    }

    impl SourceRepository {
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
    fn validate(
        py: Python<'_>,
        xml: String,
        assets: Assets,
        metadata: String,
        task_seed: u64,
    ) -> PyResult<String> {
        py.detach(|| World::load(&xml, &assets, &metadata, task_seed).map(|world| world.model.name))
            .map_err(PyValueError::new_err)
    }

    #[pymodule]
    fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
        module.add_class::<SourceRepository>()?;
        module.add_function(wrap_pyfunction!(validate, module)?)?;
        Ok(())
    }
}
