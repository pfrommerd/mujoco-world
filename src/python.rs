use crate::{AssetRepository, Bundle};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyBytes, PyDict},
};
use pyo3_object_store::PyObjectStore;
use std::collections::BTreeMap;

type PythonWorld<'py> = (String, Bound<'py, PyDict>, String, BTreeMap<String, String>);

#[pyclass(name = "AssetRepository", module = "mujoco_world._native")]
struct PythonRepository(AssetRepository);

#[pymethods]
impl PythonRepository {
    #[new]
    fn new() -> Self {
        Self(AssetRepository::new())
    }

    fn mount(&mut self, name: &str, store: &Bound<'_, PyAny>, prefix: &str) -> PyResult<()> {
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
        ))
    }

    fn schema(&self, py: Python<'_>) -> PyResult<String> {
        let schema = py
            .detach(|| self.0.schema())
            .map_err(PyValueError::new_err)?;
        serde_json::to_string(&schema).map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

#[pymodule]
fn _native(py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonRepository>()?;
    module.add_class::<PythonBundle>()?;

    let store = PyModule::new(py, "_obstore")?;
    obstore::register(py, &store)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("mujoco_world.obstore._obstore", &store)?;
    store.setattr("__name__", "mujoco_world.obstore._obstore")?;
    Ok(())
}
