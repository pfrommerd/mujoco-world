use crate::{AssetRepository, Repositories};
use pyo3::{
    exceptions::{PyFileNotFoundError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyBytes, PyDict},
};
use std::sync::Arc;

fn error(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}

#[pyclass(name = "AssetRepository", module = "mujoco_world", frozen)]
struct PythonRepository(AssetRepository);

#[pymethods]
impl PythonRepository {
    #[new]
    #[pyo3(signature = (store, prefix = ""))]
    fn new(store: &Bound<'_, PyAny>, prefix: &str) -> PyResult<Self> {
        let py = store.py();
        if !store.is_instance(&py.import("obstore.store")?.getattr("ObjectStore")?)? {
            return Err(PyTypeError::new_err("store must be an obstore ObjectStore"));
        }
        // Keep the supplied store alive. Reconstructing it across native modules
        // would lose memory-backed objects, pooled connections, and custom credentials.
        let getter = py.import("obstore")?.getattr("get")?.unbind();
        let store = store.clone().unbind();
        AssetRepository::python(
            Arc::new(move |key| {
                Python::attach(|py| match getter.call1(py, (store.bind(py), key)) {
                    Ok(result) => {
                        let buffer = result
                            .call_method0(py, "bytes")
                            .map_err(|e| e.to_string())?;
                        let raw = py
                            .get_type::<PyBytes>()
                            .call1((buffer,))
                            .and_then(|value| value.cast_into::<PyBytes>().map_err(Into::into))
                            .map_err(|e: PyErr| e.to_string())?;
                        Ok(Some(bytes::Bytes::copy_from_slice(raw.as_bytes())))
                    }
                    Err(e) if e.is_instance_of::<PyFileNotFoundError>(py) => Ok(None),
                    Err(e) => Err(e.to_string()),
                })
            }),
            prefix,
        )
        .map(Self)
        .map_err(error)
    }
}

fn mounts(repositories: &Bound<'_, PyDict>) -> PyResult<Repositories> {
    repositories
        .iter()
        .map(|(name, repository)| {
            let repository = repository.extract::<PyRef<'_, PythonRepository>>()?;
            Ok((name.extract()?, repository.0.clone()))
        })
        .collect()
}

#[pyfunction]
fn compile<'py>(
    py: Python<'py>,
    source: &str,
    repositories: &Bound<'_, PyDict>,
    parameters: &str,
    seed: u64,
) -> PyResult<(String, Bound<'py, PyDict>, String)> {
    let repositories = mounts(repositories)?;
    let parameters = serde_json::from_str(parameters).map_err(|e| error(e.to_string()))?;
    let world = py
        .detach(|| crate::compile_world(source, &repositories, seed, &parameters))
        .map_err(error)?;
    let assets = PyDict::new(py);
    for (key, data) in world.assets {
        assets.set_item(key, PyBytes::new(py, &data))?;
    }
    Ok((
        world.xml,
        assets,
        serde_json::Value::Object(world.parameters).to_string(),
    ))
}

#[pyfunction]
fn schema(py: Python<'_>, source: &str, repositories: &Bound<'_, PyDict>) -> PyResult<String> {
    let repositories = mounts(repositories)?;
    let schema = py
        .detach(|| crate::parameter_schema(source, &repositories))
        .map_err(error)?;
    serde_json::to_string(&schema).map_err(|e| error(e.to_string()))
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonRepository>()?;
    module.add_function(wrap_pyfunction!(compile, module)?)?;
    module.add_function(wrap_pyfunction!(schema, module)?)?;
    Ok(())
}
