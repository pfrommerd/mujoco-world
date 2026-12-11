use crate::{AssetRepository, Bundle};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyBytes, PyDict},
};
use pyo3_object_store::{PyLocalStore, PyObjectStore};
use std::{collections::BTreeMap, path::PathBuf};

type PythonWorld<'py> = (
    String,
    Bound<'py, PyDict>,
    String,
    BTreeMap<String, String>,
    Option<String>,
);

#[pyclass(name = "AssetRepository", module = "mujoco_world._native")]
struct PythonRepository(AssetRepository);

#[pymethods]
impl PythonRepository {
    #[new]
    fn new() -> Self {
        Self(AssetRepository::new())
    }

    #[staticmethod]
    fn discover(py: Python<'_>, start: PathBuf) -> PyResult<Self> {
        py.detach(|| AssetRepository::discover(&start))
            .map(Self)
            .map_err(PyValueError::new_err)
    }

    #[staticmethod]
    fn from_sources(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        py.detach(|| AssetRepository::from_sources(&path))
            .map(Self)
            .map_err(PyValueError::new_err)
    }

    #[getter]
    fn project_root(&self) -> Option<PathBuf> {
        self.0.project_root().map(ToOwned::to_owned)
    }

    fn mount(&mut self, name: &str, store: &Bound<'_, PyAny>, prefix: &str) -> PyResult<()> {
        if let Ok(local) = store.cast::<PyLocalStore>() {
            return self
                .0
                .mount_local_store(name, local.get().as_ref().clone(), prefix)
                .map_err(PyValueError::new_err);
        }
        let store = store
            .extract::<PyObjectStore>()
            .map_err(|_| PyTypeError::new_err("store must be created by mujoco_world.obstore"))?;
        self.0
            .mount(name, store.into_dyn(), prefix)
            .map_err(PyValueError::new_err)
    }

    fn load(slf: PyRef<'_, Self>, py: Python<'_>, source: &str) -> PyResult<PythonBundle> {
        let repository = slf.0.clone();
        drop(slf);
        py.detach(|| repository.load(source))
            .map(PythonBundle)
            .map_err(PyValueError::new_err)
    }

    fn mirror_typescript(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        roots: Vec<String>,
        directory: PathBuf,
    ) -> PyResult<PathBuf> {
        let repository = slf.0.clone();
        drop(slf);
        let roots = roots.iter().map(String::as_str).collect::<Vec<_>>();
        py.detach(|| repository.mirror_typescript(&roots, &directory))
            .map_err(PyValueError::new_err)
    }
}

#[pyclass(name = "Bundle", module = "mujoco_world._native", frozen)]
struct PythonBundle(Bundle);

#[pymethods]
impl PythonBundle {
    fn compile<'py>(
        &self,
        py: Python<'py>,
        parameters: &str,
        seed: u64,
    ) -> PyResult<PythonWorld<'py>> {
        let parameters =
            serde_json::from_str(parameters).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let world = py
            .detach(|| self.0.compile(seed, &parameters))
            .map_err(PyValueError::new_err)?;
        let assets = PyDict::new(py);
        for (key, data) in world.assets {
            assets.set_item(key, PyBytes::new(py, &data))?;
        }
        Ok((
            world.xml,
            assets,
            serde_json::Value::Object(world.parameters).to_string(),
            world.exports,
            world.task.map(|task| task.to_json()),
        ))
    }

    fn schema(&self, py: Python<'_>) -> PyResult<String> {
        let schema = py
            .detach(|| self.0.schema())
            .map_err(PyValueError::new_err)?;
        serde_json::to_string(&schema).map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

#[pyfunction]
fn pack_mjz<'py>(
    py: Python<'py>,
    xml: Vec<u8>,
    assets: BTreeMap<String, Vec<u8>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let bytes = py
        .detach(|| crate::pack_mjz(&xml, &assets))
        .map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &bytes))
}

#[pymodule]
fn _native(py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonRepository>()?;
    module.add_class::<PythonBundle>()?;
    module.add_function(wrap_pyfunction!(pack_mjz, module)?)?;
    module.add_class::<crate::python_task::PythonTask>()?;

    let store = PyModule::new(py, "_obstore")?;
    obstore::register(py, &store)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("mujoco_world.obstore._obstore", &store)?;
    store.setattr("__name__", "mujoco_world.obstore._obstore")?;
    Ok(())
}
