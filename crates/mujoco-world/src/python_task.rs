//! The Python `Task`: the Rust evaluator over `mujoco.MjModel` and `mujoco.MjData`.
//!
//! Models and data stay owned by the `mujoco` package. Each call borrows their
//! raw pointers through the same loaded MuJoCo library, so plugins registered
//! from Python stay visible to the steps the task takes.
use std::{
    collections::BTreeMap,
    ffi::c_void,
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock},
};

use mujoco_core::{
    raw::{RawData, RawLibrary, RawModel},
    view::{DataView, ModelView},
};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyList, PyTuple},
};

use crate::task::{Observation, ObservedValue, Output, Run, Spec, Task};

static LIBRARY: OnceLock<Arc<RawLibrary>> = OnceLock::new();

fn value_error(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}

/// The MuJoCo library loaded by the `mujoco` package.
fn library(py: Python<'_>) -> PyResult<Arc<RawLibrary>> {
    if let Some(library) = LIBRARY.get() {
        return Ok(library.clone());
    }
    let file: PathBuf = py.import("mujoco")?.getattr("__file__")?.extract()?;
    let directory = file
        .parent()
        .ok_or_else(|| value_error("Cannot locate the mujoco package"))?;
    let path = std::fs::read_dir(directory)
        .map_err(|error| value_error(format!("{}: {error}", directory.display())))?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| {
                    name == "mujoco.dll"
                        || name.starts_with("libmujoco.so")
                        || (name.starts_with("libmujoco") && name.ends_with(".dylib"))
                })
        })
        .ok_or_else(|| value_error("The mujoco package does not contain its shared library"))?;
    // The mujoco package loaded this library already, so this returns the same copy.
    let library = unsafe { RawLibrary::open(&path) }.map_err(value_error)?;
    Ok(LIBRARY.get_or_init(|| library).clone())
}

fn address(object: &Bound<'_, PyAny>) -> PyResult<*mut c_void> {
    let address: usize = object.getattr("_address")?.extract()?;
    Ok(address as *mut c_void)
}

#[pyclass(module = "mujoco_world._native", frozen)]
struct TaskRun(Mutex<Run>);

#[pyclass(name = "Task", module = "mujoco_world._native", frozen)]
pub(crate) struct PythonTask {
    task: Task,
    model: Py<PyAny>,
    library: Arc<RawLibrary>,
    runs: Py<PyAny>,
}

impl PythonTask {
    fn raw_model(&self, py: Python<'_>) -> PyResult<RawModel> {
        let pointer = address(self.model.bind(py))?;
        // The task holds the MjModel for its lifetime.
        unsafe { RawModel::from_raw(self.library.clone(), pointer) }.map_err(value_error)
    }

    /// Borrow `data` after checking that it belongs to this task's model.
    fn raw_data(&self, py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<RawData> {
        if !data.getattr("model")?.is(self.model.bind(py)) {
            return Err(value_error("MjData belongs to a different MuJoCo model"));
        }
        let model = self.raw_model(py)?;
        // `data` is a live MjData of this model, used while the GIL is held.
        unsafe { model.borrow_data(address(data)?) }.map_err(value_error)
    }

    fn run<'py>(&self, py: Python<'py>, data: &Bound<'py, PyAny>) -> PyResult<Bound<'py, TaskRun>> {
        let found = self.runs.bind(py).call_method1("get", (data,))?;
        found
            .cast_into::<TaskRun>()
            .map_err(|_| value_error("MjData must come from this task's reset()"))
    }

    fn check_mode(mode: &str, renderer: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        if !matches!(mode, "state" | "image" | "both") {
            return Err(value_error(format!(
                "Unknown task observation mode {mode:?}"
            )));
        }
        if mode != "state" && renderer.is_none() {
            return Err(value_error(
                "An image observation requires a renderer callback",
            ));
        }
        Ok(())
    }

    fn observation<'py>(
        &self,
        py: Python<'py>,
        observation: Option<Observation>,
        data: &Bound<'py, PyAny>,
        mode: &str,
        renderer: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let numpy = py.import("numpy")?;
        let state = match observation {
            None => None,
            Some(Observation::Single(values)) => {
                Some(numpy.call_method1("asarray", (values, numpy.getattr("float32")?))?)
            }
            Some(Observation::Named(values)) => {
                let named = PyDict::new(py);
                for (name, value) in values {
                    let value = match value {
                        ObservedValue::Scalar(x) => numpy.getattr("float32")?.call1((x,))?,
                        ObservedValue::Vector(xs) => {
                            numpy.call_method1("asarray", (xs, numpy.getattr("float32")?))?
                        }
                    };
                    named.set_item(name, value)?;
                }
                Some(named.into_any())
            }
            Some(Observation::Joints { .. }) => {
                let joints = PyDict::new(py);
                joints.set_item("qpos", data.getattr("qpos")?.call_method0("copy")?)?;
                joints.set_item("qvel", data.getattr("qvel")?.call_method0("copy")?)?;
                Some(joints.into_any())
            }
        };
        if mode == "state" {
            return Ok(state.expect("state observation"));
        }
        let [width, height] = self.task.image();
        let keywords = PyDict::new(py);
        keywords.set_item("camera", self.task.camera().map(|(name, _)| name))?;
        keywords.set_item("width", width)?;
        keywords.set_item("height", height)?;
        keywords.set_item(
            "groups",
            self.task
                .groups()
                .map(|groups| PyTuple::new(py, groups))
                .transpose()?,
        )?;
        let image = renderer
            .expect("checked renderer")
            .call((self.model.bind(py), data), Some(&keywords))?;
        if mode == "image" {
            return Ok(image);
        }
        let both = PyDict::new(py);
        both.set_item("state", state)?;
        both.set_item("image", image)?;
        Ok(both.into_any())
    }

    fn result<'py>(
        &self,
        py: Python<'py>,
        output: Output,
        data: &Bound<'py, PyAny>,
        mode: &str,
        renderer: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let info = PyDict::new(py);
        info.set_item("success", output.success)?;
        info.set_item("reset_valid", output.reset_valid)?;
        if !output.subgoals.is_empty() {
            let subgoals = PyDict::new(py);
            for (name, holds) in output.subgoals {
                subgoals.set_item(name, holds)?;
            }
            info.set_item("subgoals", subgoals)?;
        }
        let observation = self.observation(
            py,
            (mode != "image").then_some(output.observation),
            data,
            mode,
            renderer,
        )?;
        PyTuple::new(
            py,
            [
                observation,
                output.reward.into_pyobject(py)?.into_any(),
                pyo3::types::PyBool::new(py, output.terminated)
                    .to_owned()
                    .into_any(),
                pyo3::types::PyBool::new(py, output.truncated)
                    .to_owned()
                    .into_any(),
                info.into_any(),
            ],
        )
    }

    fn json<'py>(py: Python<'py>, value: &impl serde::Serialize) -> PyResult<Bound<'py, PyAny>> {
        let text = serde_json::to_string(value).map_err(|error| value_error(error.to_string()))?;
        py.import("json")?.call_method1("loads", (text,))
    }
}

#[pymethods]
impl PythonTask {
    #[new]
    fn new(
        py: Python<'_>,
        model: Bound<'_, PyAny>,
        spec: &str,
        exports: BTreeMap<String, String>,
    ) -> PyResult<Self> {
        let spec = Spec::from_json(spec).map_err(value_error)?;
        let library = library(py)?;
        // The model object is alive for this call.
        let raw = unsafe { RawModel::from_raw(library.clone(), address(&model)?) }
            .map_err(value_error)?;
        let task = Task::bind(spec, exports, &raw).map_err(value_error)?;
        let runs = py
            .import("weakref")?
            .getattr("WeakKeyDictionary")?
            .call0()?;
        Ok(Self {
            task,
            model: model.unbind(),
            library,
            runs: runs.unbind(),
        })
    }

    #[getter]
    fn model(&self, py: Python<'_>) -> Py<PyAny> {
        self.model.clone_ref(py)
    }

    /// Emitted name of the camera for image observations.
    #[getter]
    fn camera(&self) -> Option<String> {
        self.task.camera().map(|(name, _)| name.to_owned())
    }

    #[getter]
    fn groups<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        self.task
            .groups()
            .map(|groups| PyTuple::new(py, groups))
            .transpose()
    }

    #[getter]
    fn image_size(&self) -> (u32, u32) {
        let [width, height] = self.task.image();
        (width, height)
    }

    #[getter]
    fn controller(&self) -> Option<String> {
        self.task.spec().controller.clone()
    }

    #[getter]
    fn horizon(&self) -> Option<u64> {
        self.task.horizon()
    }

    #[getter]
    fn instructions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.task.instructions())
    }

    /// Free-form metadata from `task.meta`.
    #[getter]
    fn metadata<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self.task.meta() {
            Some(meta) => Self::json(py, meta),
            None => Ok(PyDict::new(py).into_any()),
        }
    }

    #[getter]
    fn subgoal_names<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.task.subgoal_names().collect::<Vec<_>>())
    }

    #[getter]
    fn action_names<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.task.actions().iter().map(|(name, _)| name))
    }

    #[getter]
    fn action_size(&self) -> usize {
        self.task.actions().len()
    }

    /// Control slots of the actions, in action order.
    #[getter]
    fn action_indices(&self) -> Vec<usize> {
        self.task.action_indices()
    }

    /// Authored keyboard bindings for clients that provide interactive input.
    #[getter]
    fn keyboard<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let bindings = Self::json(py, &self.task.spec().keyboard)?;
        PyTuple::new(py, bindings.cast_into::<PyList>()?.iter())
    }

    /// Action groups: their slice of the action vector and any OSC controller.
    #[getter]
    fn controls<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let groups = self
            .task
            .controls()
            .iter()
            .map(|group| -> PyResult<_> {
                let entry = PyDict::new(py);
                entry.set_item(
                    "actions",
                    pyo3::types::PySlice::new(
                        py,
                        group.actions.start as isize,
                        group.actions.end as isize,
                        1,
                    ),
                )?;
                let osc = group
                    .osc
                    .as_ref()
                    .map(|osc| -> PyResult<_> {
                        let entry = PyDict::new(py);
                        entry.set_item("instance", &osc.instance)?;
                        entry.set_item("plugin", osc.plugin)?;
                        entry.set_item("joints", &osc.joints)?;
                        entry.set_item("qpos", &osc.qpos)?;
                        entry.set_item("site", &osc.site)?;
                        Ok(entry)
                    })
                    .transpose()?;
                entry.set_item("osc", osc)?;
                Ok(entry)
            })
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, groups)
    }

    /// Position (or velocity) coordinates of a joint, by public or emitted name.
    #[pyo3(signature = (name, velocity = false))]
    fn joint_slots(&self, py: Python<'_>, name: &str, velocity: bool) -> PyResult<Vec<usize>> {
        let model = self.raw_model(py)?;
        self.task
            .joint_slots(&model, name, velocity)
            .map(Iterator::collect)
            .map_err(value_error)
    }

    /// Create and initialize an independent rollout state.
    #[pyo3(signature = (seed = None))]
    fn reset<'py>(
        &self,
        py: Python<'py>,
        seed: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let seed = match seed {
            None => Some(0),
            Some(seed) if seed.is_instance_of::<pyo3::types::PyBool>() => None,
            Some(seed) => seed
                .call_method0("__index__")
                .ok()
                .and_then(|index| index.extract::<u64>().ok()),
        }
        .ok_or_else(|| value_error("Task seed must be an unsigned 64-bit integer"))?;
        let data = py
            .import("mujoco")?
            .getattr("MjData")?
            .call1((self.model.bind(py),))?;
        let mut raw = self.raw_data(py, &data)?;
        let run = self.task.reset(&mut raw, seed).map_err(value_error)?;
        self.runs
            .bind(py)
            .set_item(&data, Bound::new(py, TaskRun(Mutex::new(run)))?)?;
        Ok(data)
    }

    /// Apply an action over one model timestep and evaluate the task.
    #[pyo3(signature = (data, action, *, mode = "state", renderer = None))]
    fn step<'py>(
        &self,
        py: Python<'py>,
        data: Bound<'py, PyAny>,
        action: Bound<'py, PyAny>,
        mode: &str,
        renderer: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        Self::check_mode(mode, renderer.as_ref())?;
        let mut raw = self.raw_data(py, &data)?;
        self.run(py, &data)?;
        let action = py
            .import("numpy")?
            .call_method1("asarray", (action, "float64"))?
            .call_method0("ravel")?
            .call_method0("tolist")?
            .extract::<Vec<f64>>();
        let size = self.task.actions().len();
        let action = action
            .ok()
            .filter(|action| action.len() == size && action.iter().all(|x| x.is_finite()))
            .ok_or_else(|| value_error(format!("Expected {size} finite action controls")))?;
        for ((_, slot), value) in self.task.actions().iter().zip(action) {
            raw.ctrl_mut()[*slot] = value;
        }
        self.task.advance(&mut raw).map_err(value_error)?;
        self.record_tick(py, data, mode, renderer)
    }

    /// Advance task bookkeeping after the caller advances MuJoCo.
    #[pyo3(signature = (data, *, mode = "state", renderer = None))]
    fn record_tick<'py>(
        &self,
        py: Python<'py>,
        data: Bound<'py, PyAny>,
        mode: &str,
        renderer: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        Self::check_mode(mode, renderer.as_ref())?;
        let raw = self.raw_data(py, &data)?;
        let run = self.run(py, &data)?;
        let output = {
            let mut run = run.get().0.lock().expect("task run lock");
            self.task.record_tick(&raw, &mut run).map_err(value_error)?
        };
        self.result(py, output, &data, mode, renderer.as_ref())
    }

    /// Read observation, reward, flags, and info without advancing the episode.
    #[pyo3(signature = (data, *, mode = "state", renderer = None))]
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        data: Bound<'py, PyAny>,
        mode: &str,
        renderer: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        Self::check_mode(mode, renderer.as_ref())?;
        let raw = self.raw_data(py, &data)?;
        let run = self.run(py, &data)?;
        let output = {
            let run = run.get().0.lock().expect("task run lock");
            self.task.evaluate(&raw, &run).map_err(value_error)?
        };
        self.result(py, output, &data, mode, renderer.as_ref())
    }

    /// Read state, image, or both from a rollout.
    #[pyo3(signature = (data, *, mode = "state", renderer = None))]
    fn observe<'py>(
        &self,
        py: Python<'py>,
        data: Bound<'py, PyAny>,
        mode: &str,
        renderer: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::check_mode(mode, renderer.as_ref())?;
        let raw = self.raw_data(py, &data)?;
        let run = self.run(py, &data)?;
        let observation = if mode == "image" {
            None
        } else {
            let run = run.get().0.lock().expect("task run lock");
            Some(self.task.observe(&raw, &run).map_err(value_error)?)
        };
        self.observation(py, observation, &data, mode, renderer.as_ref())
    }

    /// Return planning joint coordinates derived from a copy of `current_qpos`.
    fn target_qpos<'py>(
        &self,
        py: Python<'py>,
        current_qpos: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let model = self.raw_model(py)?;
        let numpy = py.import("numpy")?;
        let current = numpy.call_method1("asarray", (current_qpos, "float64"))?;
        let shape: Vec<usize> = current.getattr("shape")?.extract()?;
        if shape != [model.nq()] {
            return Err(value_error(format!(
                "Expected {} joint position coordinates",
                model.nq()
            )));
        }
        let current: Vec<f64> = current.call_method0("tolist")?.extract()?;
        let target = self
            .task
            .target_qpos(&model, &current)
            .map_err(value_error)?;
        numpy.call_method1("asarray", (target, "float64"))
    }
}
