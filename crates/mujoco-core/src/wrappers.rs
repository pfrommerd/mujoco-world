//! Owned model and simulation wrappers with a common API across both engines.

use std::{ops::Deref, path::Path};

use crate::{
    Assets,
    view::{DataView, ModelView},
};

mod recompile;
type Renames = Vec<(crate::ObjectType, String, String)>;
mod sealed {
    pub trait Sealed {}
}

/// Backend implementations supplied by this crate.
#[doc(hidden)]
pub trait EngineModel: sealed::Sealed + ModelView {
    fn transfer_state(
        &self,
        data: &Self::Data,
        target: &Self,
        out: &mut Self::Data,
        renames: &[(crate::ObjectType, String, String)],
    ) -> Result<(), String>;
    fn load_path(path: &Path) -> Result<Self, String>
    where
        Self: Sized;
    fn load_bytes(entry: &str, bytes: &[u8], assets: &Assets) -> Result<Self, String>
    where
        Self: Sized;
    fn load_path_document(path: &Path, bytes: &[u8], assets: &Assets) -> Result<Self, String>
    where
        Self: Sized;
    fn qpos_qvel_mut(data: &mut Self::Data) -> (&mut [f64], &mut [f64]);
    fn actuator_outputs(&self, id: usize) -> Option<std::ops::Range<usize>>;
    fn actuator_force(data: &Self::Data) -> &[f64];
    fn sensor_id(&self, name: &str) -> Option<usize>;
    fn sensor_output(data: &Self::Data, id: usize) -> Option<&[f64]>;
}

macro_rules! engine {
    ($model:path) => {
        impl sealed::Sealed for $model {}
        impl EngineModel for $model {
            recompile::recompile_methods!();
            fn load_path(path: &Path) -> Result<Self, String> {
                Self::from_xml_path(path)
            }
            fn load_bytes(entry: &str, bytes: &[u8], assets: &Assets) -> Result<Self, String> {
                Self::from_bytes(entry, bytes, assets)
            }
            fn load_path_document(
                path: &Path,
                bytes: &[u8],
                assets: &Assets,
            ) -> Result<Self, String> {
                Self::from_path_document(path, bytes, assets)
            }
            fn qpos_qvel_mut(data: &mut Self::Data) -> (&mut [f64], &mut [f64]) {
                data.qpos_qvel_mut()
            }
            fn actuator_outputs(&self, id: usize) -> Option<std::ops::Range<usize>> {
                self.actuator_outputs(id)
            }
            fn actuator_force(data: &Self::Data) -> &[f64] {
                data.actuator_force()
            }
            fn sensor_id(&self, name: &str) -> Option<usize> {
                self.sensor_id(name)
            }
            fn sensor_output(data: &Self::Data, id: usize) -> Option<&[f64]> {
                data.sensor(id)
            }
        }
    };
}
#[cfg(feature = "rust-engine")]
engine!(crate::backends::rust::Model);
#[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
engine!(crate::backends::native::Model);

pub mod mj_vfs {
    //! In-memory model files and their dependencies.
    use crate::Assets;

    #[derive(Clone, Debug, Default)]
    pub struct MjVfs {
        pub(super) assets: Assets,
    }

    impl MjVfs {
        pub fn new() -> Self {
            Self::default()
        }

        /// Add a file under a relative virtual path.
        pub fn add_from_buffer(
            &mut self,
            name: impl AsRef<std::path::Path>,
            bytes: &[u8],
        ) -> Result<(), String> {
            let name = name
                .as_ref()
                .to_str()
                .ok_or("Expected a UTF-8 VFS filename")?;
            let name = super::virtual_path(name)?;
            match self.assets.entry(name) {
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(bytes.to_vec());
                    Ok(())
                }
                std::collections::btree_map::Entry::Occupied(entry) => {
                    Err(format!("VFS already contains {:?}", entry.key()))
                }
            }
        }

        pub fn delete_file(&mut self, name: &str) -> Result<(), String> {
            let name = super::virtual_path(name)?;
            self.assets
                .remove(&name)
                .map(|_| ())
                .ok_or_else(|| format!("VFS file {name:?} not found"))
        }

        pub fn contains_buffer(&self, name: &str) -> bool {
            super::virtual_path(name).is_ok_and(|name| self.assets.contains_key(&name))
        }
    }
}

fn virtual_path(name: &str) -> Result<String, String> {
    let name = crate::bundle_path::join("", name)?;
    if name.is_empty() {
        return Err("Expected a file path in the MuJoCo VFS".into());
    }
    Ok(name)
}

pub mod mj_model {
    //! The immutable compiled simulation model.
    use super::{Assets, Deref, EngineModel, MjVfs, Path, mj_data::BackendData, virtual_path};

    pub type MjModel = BackendModel<crate::Model>;

    #[doc(hidden)]
    pub struct BackendModel<B: EngineModel>(pub(super) B, pub(super) super::Renames);

    impl<B: EngineModel> BackendModel<B> {
        pub fn from_xml(path: impl AsRef<Path>) -> Result<Self, String> {
            B::load_path(path.as_ref()).map(|model| Self(model, Vec::new()))
        }

        pub fn from_xml_string(data: &str) -> Result<Self, String> {
            Self::from_bytes("model.xml", data.as_bytes(), &Assets::new())
        }

        pub fn from_xml_vfs(path: impl AsRef<Path>, vfs: &MjVfs) -> Result<Self, String> {
            let path = path
                .as_ref()
                .to_str()
                .ok_or("Expected a UTF-8 model path")?;
            let entry = virtual_path(path)?;
            let bytes = vfs
                .assets
                .get(&entry)
                .ok_or_else(|| format!("VFS file {entry:?} not found"))?;
            Self::from_bytes(&entry, bytes, &vfs.assets)
        }

        pub fn from_buffer(data: &[u8]) -> Result<Self, String> {
            Self::from_bytes("model.mjb", data, &Assets::new())
        }

        /// Load a compiled model, embedding referenced textures that are present on disk.
        pub fn from_mjb(path: impl AsRef<Path>) -> Result<Self, String> {
            let path = path.as_ref();
            let data =
                std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
            let directory = path.parent().unwrap_or_else(|| Path::new(""));
            let data = crate::mjb_bundle::embed_available_textures_from(&data, |resource| {
                let resource = directory.join(resource);
                match std::fs::read(&resource) {
                    Ok(bytes) => Ok(Some(std::borrow::Cow::Owned(bytes))),
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
                    Err(error) => Err(format!("{}: {error}", resource.display())),
                }
            })?;
            Self::from_buffer(&data)
        }

        pub fn from_mjb_vfs(path: impl AsRef<Path>, vfs: &MjVfs) -> Result<Self, String> {
            let path = path
                .as_ref()
                .to_str()
                .ok_or("Expected a UTF-8 model path")?;
            let entry = virtual_path(path)?;
            let bytes = vfs
                .assets
                .get(&entry)
                .ok_or_else(|| format!("VFS file {entry:?} not found"))?;
            // Binary loading selects the format independently of the virtual filename.
            let (directory, filename) = entry.rsplit_once('/').unwrap_or(("", entry.as_str()));
            let entry = if filename.to_ascii_lowercase().ends_with(".mjb") {
                entry
            } else {
                crate::bundle_path::join(directory, "model.mjb")?
            };
            Self::from_bytes(&entry, bytes, &vfs.assets)
        }

        /// Load a model with an explicit bundle entry and dependencies.
        pub fn from_bytes(entry: &str, data: &[u8], assets: &Assets) -> Result<Self, String> {
            B::load_bytes(entry, data, assets).map(|model| Self(model, Vec::new()))
        }

        pub fn try_make_data(&self) -> Result<BackendData<&Self, B>, String> {
            BackendData::try_new(self)
        }

        pub fn make_data(&self) -> BackendData<&Self, B> {
            self.try_make_data()
                .expect("Could not allocate MuJoCo simulation data")
        }
    }

    impl<B: EngineModel> AsRef<Self> for BackendModel<B> {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    impl<B: EngineModel> Deref for BackendModel<B> {
        type Target = B;
        fn deref(&self) -> &B {
            &self.0
        }
    }
}

pub mod mj_data {
    //! Per-simulation data and named views.
    use std::ops::{DerefMut, Range};

    use super::{DataView, Deref, EngineModel, mj_model::BackendModel};
    use crate::view::{JointType, ObjectKind};

    pub type MjData<M> = BackendData<M, crate::Model>;

    #[doc(hidden)]
    pub struct BackendData<M: AsRef<BackendModel<B>>, B: EngineModel> {
        model: M,
        data: B::Data,
    }

    impl<M: AsRef<BackendModel<B>>, B: EngineModel> BackendData<M, B> {
        pub fn try_new(model: M) -> Result<Self, String> {
            let data = model.as_ref().0.make_data()?;
            Ok(Self { model, data })
        }

        pub fn new(model: M) -> Self {
            Self::try_new(model).expect("Could not allocate MuJoCo simulation data")
        }

        pub(super) fn restore_from<N: AsRef<BackendModel<B>>>(
            &mut self,
            source: &BackendData<N, B>,
        ) -> Result<(), String> {
            let target = self.model.as_ref();
            let edits = target
                .1
                .strip_prefix(source.model().1.as_slice())
                .unwrap_or_default();
            source
                .model()
                .0
                .transfer_state(&source.data, &target.0, &mut self.data, edits)
        }

        pub fn model(&self) -> &BackendModel<B> {
            self.model.as_ref()
        }

        pub fn joint(&self, name: &str) -> Option<MjJointDataInfo> {
            let model = &self.model().0;
            let id = model.object_id(ObjectKind::Joint, name)?;
            let (nq, nv) = match model.joint_type(id) {
                JointType::Free => (7, 6),
                JointType::Ball => (4, 3),
                JointType::Slide | JointType::Hinge => (1, 1),
            };
            let qpos = model.joint_qposadr(id);
            let qvel = model.joint_dofadr(id);
            Some(MjJointDataInfo {
                id,
                name: name.to_owned(),
                qpos: qpos..qpos + nq,
                qvel: qvel..qvel + nv,
            })
        }

        pub fn actuator(&self, name: &str) -> Option<MjActuatorDataInfo> {
            let model = &self.model().0;
            let id = model.object_id(ObjectKind::Actuator, name)?;
            Some(MjActuatorDataInfo {
                name: name.to_owned(),
                id,
                ctrl: model.actuator_controls(id),
                force: model.actuator_outputs(id)?,
            })
        }

        pub fn sensor(&self, name: &str) -> Option<MjSensorDataInfo> {
            let id = self.model().0.sensor_id(name)?;
            Some(MjSensorDataInfo {
                name: name.to_owned(),
                id,
            })
        }

        /// Run the first phase of a split step, leaving time unchanged.
        pub fn try_step1(&mut self) -> Result<(), String> {
            self.data.step1()
        }
        pub fn step1(&mut self) {
            self.try_step1().expect("MuJoCo step1 failed");
        }

        /// Complete a split step using the current controls and applied forces.
        pub fn try_step2(&mut self) -> Result<(), String> {
            self.data.step2()
        }
        pub fn step2(&mut self) {
            self.try_step2().expect("MuJoCo step2 failed");
        }

        pub fn try_step(&mut self) -> Result<(), String> {
            self.data.step()
        }

        pub fn step(&mut self) {
            self.try_step().expect("MuJoCo step failed");
        }

        pub fn try_forward(&mut self) -> Result<(), String> {
            self.data.forward()
        }

        pub fn forward(&mut self) {
            self.try_forward().expect("MuJoCo forward failed");
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct MjActuatorDataInfo {
        pub name: String,
        pub id: usize,
        ctrl: Range<usize>,
        force: Range<usize>,
    }

    pub struct MjActuatorDataView<'a> {
        pub ctrl: &'a [f64],
        pub force: &'a [f64],
    }

    pub struct MjActuatorDataViewMut<'a> {
        pub ctrl: &'a mut [f64],
    }

    impl MjActuatorDataInfo {
        pub fn try_view<'a, M: AsRef<BackendModel<B>>, B: EngineModel>(
            &self,
            data: &'a BackendData<M, B>,
        ) -> Option<MjActuatorDataView<'a>> {
            if data.actuator(&self.name).as_ref() != Some(self) {
                return None;
            }
            Some(MjActuatorDataView {
                ctrl: data.ctrl().get(self.ctrl.clone())?,
                force: B::actuator_force(&data.data).get(self.force.clone())?,
            })
        }

        pub fn view<'a, M: AsRef<BackendModel<B>>, B: EngineModel>(
            &self,
            data: &'a BackendData<M, B>,
        ) -> MjActuatorDataView<'a> {
            self.try_view(data)
                .expect("The actuator view does not match this model")
        }

        pub fn try_view_mut<'a, M: AsRef<BackendModel<B>>, B: EngineModel>(
            &self,
            data: &'a mut BackendData<M, B>,
        ) -> Option<MjActuatorDataViewMut<'a>> {
            self.try_view(data)?;
            Some(MjActuatorDataViewMut {
                ctrl: data.ctrl_mut().get_mut(self.ctrl.clone())?,
            })
        }

        pub fn view_mut<'a, M: AsRef<BackendModel<B>>, B: EngineModel>(
            &self,
            data: &'a mut BackendData<M, B>,
        ) -> MjActuatorDataViewMut<'a> {
            self.try_view_mut(data)
                .expect("The actuator view does not match this model")
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct MjSensorDataInfo {
        pub name: String,
        pub id: usize,
    }

    pub struct MjSensorDataView<'a> {
        pub sensordata: &'a [f64],
    }

    impl MjSensorDataInfo {
        pub fn try_view<'a, M: AsRef<BackendModel<B>>, B: EngineModel>(
            &self,
            data: &'a BackendData<M, B>,
        ) -> Option<MjSensorDataView<'a>> {
            if data.model().0.sensor_id(&self.name) != Some(self.id) {
                return None;
            }
            Some(MjSensorDataView {
                sensordata: B::sensor_output(&data.data, self.id)?,
            })
        }

        pub fn view<'a, M: AsRef<BackendModel<B>>, B: EngineModel>(
            &self,
            data: &'a BackendData<M, B>,
        ) -> MjSensorDataView<'a> {
            self.try_view(data)
                .expect("The sensor view does not match this model")
        }
    }

    impl<M: AsRef<BackendModel<B>>, B: EngineModel> Deref for BackendData<M, B> {
        type Target = B::Data;
        fn deref(&self) -> &B::Data {
            &self.data
        }
    }

    impl<M: AsRef<BackendModel<B>>, B: EngineModel> DerefMut for BackendData<M, B> {
        fn deref_mut(&mut self) -> &mut B::Data {
            &mut self.data
        }
    }

    #[derive(Clone, Debug)]
    pub struct MjJointDataInfo {
        pub id: usize,
        pub name: String,
        qpos: Range<usize>,
        qvel: Range<usize>,
    }

    pub struct MjJointDataView<'a> {
        pub qpos: &'a [f64],
        pub qvel: &'a [f64],
    }

    pub struct MjJointDataViewMut<'a> {
        pub qpos: &'a mut [f64],
        pub qvel: &'a mut [f64],
    }

    impl MjJointDataInfo {
        pub fn try_view<'a, M: AsRef<BackendModel<B>>, B: EngineModel>(
            &self,
            data: &'a BackendData<M, B>,
        ) -> Option<MjJointDataView<'a>> {
            let joint = data.joint(&self.name)?;
            if joint.id != self.id || joint.qpos != self.qpos || joint.qvel != self.qvel {
                return None;
            }
            Some(MjJointDataView {
                qpos: data.qpos().get(self.qpos.clone())?,
                qvel: data.qvel().get(self.qvel.clone())?,
            })
        }

        pub fn view<'a, M: AsRef<BackendModel<B>>, B: EngineModel>(
            &self,
            data: &'a BackendData<M, B>,
        ) -> MjJointDataView<'a> {
            self.try_view(data)
                .expect("The joint view does not match this model")
        }

        pub fn try_view_mut<'a, M: AsRef<BackendModel<B>>, B: EngineModel>(
            &self,
            data: &'a mut BackendData<M, B>,
        ) -> Option<MjJointDataViewMut<'a>> {
            self.try_view(data)?;
            let (qpos, qvel) = B::qpos_qvel_mut(&mut data.data);
            Some(MjJointDataViewMut {
                qpos: qpos.get_mut(self.qpos.clone())?,
                qvel: qvel.get_mut(self.qvel.clone())?,
            })
        }

        pub fn view_mut<'a, M: AsRef<BackendModel<B>>, B: EngineModel>(
            &self,
            data: &'a mut BackendData<M, B>,
        ) -> MjJointDataViewMut<'a> {
            self.try_view_mut(data)
                .expect("The joint view does not match this model")
        }
    }
}

pub use mj_data::MjData;
pub mod mj_editing;
pub use mj_editing::{Attachment, MjSpec, MjsBody, MjsSite};
pub use mj_model::MjModel;
pub use mj_vfs::MjVfs;
