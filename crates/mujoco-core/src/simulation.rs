//! Shared model and simulation API. The Rust backend takes precedence when both
//! Cargo features are enabled, including in builds that compare the backends.

use std::rc::Rc;

use crate::{Assets, Camera, Drag, Geom, Light, Mesh, Pose, Site, State, scene::Scene};

#[cfg(not(feature = "rust-engine"))]
use crate::native as backend;
#[cfg(feature = "rust-engine")]
use crate::{dynamics::Data as RustData, mjcf::Model as RustModel};

pub struct Model {
    #[cfg(feature = "rust-engine")]
    inner: Rc<RustModel>,
    #[cfg(feature = "rust-engine")]
    original_mjb: Option<Vec<u8>>,
    #[cfg(not(feature = "rust-engine"))]
    inner: Rc<backend::Model>,
    scene: Scene,
}

impl Model {
    pub fn from_xml(xml: &str, assets: &Assets) -> Result<Self, String> {
        Self::from_bytes("model.xml", xml.as_bytes(), assets)
    }

    pub fn from_bytes(entry: &str, bytes: &[u8], assets: &Assets) -> Result<Self, String> {
        if let Some((_, extension)) = entry.rsplit_once('.')
            && (extension.eq_ignore_ascii_case("mjz") || extension.eq_ignore_ascii_case("zip"))
        {
            let (root, model, files) = crate::mjz::unpack(entry, bytes)?;
            return Self::from_bytes(&root, &model, &files);
        }
        #[cfg(feature = "rust-engine")]
        let (inner, scene) = {
            let mut model = RustModel::from_bytes(entry, bytes, assets)?;
            let scene = model.take_scene();
            (Rc::new(model), scene)
        };
        #[cfg(not(feature = "rust-engine"))]
        let inner = {
            let library = backend::Library::open_installed()?;
            if entry.to_ascii_lowercase().ends_with(".mjb") {
                library.load_mjb(bytes)?
            } else {
                library.load_bundle(entry, bytes, assets)?
            }
        };
        #[cfg(not(feature = "rust-engine"))]
        let scene = inner.scene();
        Ok(Self {
            inner,
            scene,
            #[cfg(feature = "rust-engine")]
            original_mjb: entry
                .rsplit_once('.')
                .is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("mjb"))
                .then(|| bytes.to_vec()),
        })
    }

    pub fn make_data(&self) -> Result<Data, String> {
        #[cfg(feature = "rust-engine")]
        let inner = RustData::new(&self.inner);
        #[cfg(not(feature = "rust-engine"))]
        let inner = self.inner.make_data()?;
        Ok(Data {
            inner,
            drag: None,
            #[cfg(feature = "rust-engine")]
            model: self.inner.clone(),
        })
    }

    pub fn name(&self) -> &str {
        &self.scene.name
    }
    pub fn timestep(&self) -> f64 {
        self.scene.timestep
    }
    pub fn geoms(&self) -> &[Geom] {
        &self.scene.geoms
    }
    pub fn sites(&self) -> &[Site] {
        &self.scene.sites
    }
    pub fn tendons(&self) -> &[crate::TendonInfo] {
        &self.scene.tendons
    }
    pub fn meshes(&self) -> &[Mesh] {
        &self.scene.meshes
    }
    /// Per-corner attributes in the same order as `meshes()`.
    pub fn mesh_attributes(&self) -> &[crate::MeshAttributes] {
        &self.scene.mesh_attributes
    }
    pub fn materials(&self) -> &[crate::Material] {
        &self.scene.materials
    }
    pub fn textures(&self) -> &[crate::Texture] {
        &self.scene.textures
    }
    pub fn heightfields(&self) -> &[crate::HeightField] {
        &self.scene.heightfields
    }
    pub fn cameras(&self) -> &[Camera] {
        &self.scene.cameras
    }
    pub fn lights(&self) -> &[Light] {
        &self.scene.lights
    }
    pub fn actuator_names(&self) -> impl Iterator<Item = &str> {
        self.scene.actuator_names.iter().map(String::as_str)
    }
    pub fn actuator_id(&self, name: &str) -> Option<usize> {
        self.actuator_names().position(|value| value == name)
    }
    pub fn joint_id(&self, name: &str) -> Option<usize> {
        self.scene.joints.iter().position(|value| value.0 == name)
    }
    pub fn joint_qpos(&self, id: usize) -> Option<std::ops::Range<usize>> {
        let (_, kind, start, _) = *self.scene.joints.get(id)?;
        Some(start..start + kind.widths().0)
    }
    pub fn joint_dofs(&self, id: usize) -> Option<std::ops::Range<usize>> {
        let (_, kind, _, start) = *self.scene.joints.get(id)?;
        Some(start..start + kind.widths().1)
    }
    pub fn body_id(&self, name: &str) -> Option<usize> {
        self.scene.bodies.iter().position(|value| value.0 == name)
    }
    pub fn body_can_move(&self, id: usize) -> bool {
        self.scene.bodies.get(id).is_some_and(|body| body.1)
    }
    pub fn geom_id(&self, name: &str) -> Option<usize> {
        self.geoms().iter().position(|value| value.name == name)
    }
    pub fn site_id(&self, name: &str) -> Option<usize> {
        self.sites().iter().position(|value| value.name == name)
    }
    pub fn camera_id(&self, name: &str) -> Option<usize> {
        self.cameras().iter().position(|value| value.name == name)
    }
    pub fn keyframe_id(&self, name: &str) -> Option<usize> {
        self.scene
            .keyframe_names
            .iter()
            .position(|value| value == name)
    }
    pub fn controller_id(&self, name: &str) -> Option<usize> {
        self.scene
            .controller_names
            .iter()
            .position(|value| value == name)
    }

    pub fn custom_text(&self, name: &str) -> Option<&str> {
        self.scene.custom_text.get(name).map(String::as_str)
    }

    pub fn sensors(&self) -> &[crate::SensorInfo] {
        &self.scene.sensors
    }

    pub fn sensor_id(&self, name: &str) -> Option<usize> {
        self.sensors()
            .iter()
            .position(|sensor| !name.is_empty() && sensor.name == name)
    }

    pub fn to_hermetic_mjb(&self) -> Result<Vec<u8>, String> {
        #[cfg(feature = "rust-engine")]
        return match &self.original_mjb {
            Some(bytes) => Ok(bytes.clone()),
            None => crate::mjb::write(&self.inner, &self.scene),
        };
        #[cfg(not(feature = "rust-engine"))]
        self.inner.to_hermetic_mjb()
    }
}

pub struct Data {
    #[cfg(feature = "rust-engine")]
    inner: RustData,
    #[cfg(not(feature = "rust-engine"))]
    inner: backend::Data,
    #[cfg(feature = "rust-engine")]
    model: Rc<RustModel>,
    pub drag: Option<Drag>,
}

impl Data {
    pub fn step(&mut self) -> Result<(), String> {
        #[cfg(feature = "rust-engine")]
        {
            self.inner.drag = self.drag;
            self.inner.step(&self.model)
        }
        #[cfg(not(feature = "rust-engine"))]
        {
            if let Some(drag) = self.drag {
                self.inner.with_drag(drag, backend::Data::step);
            } else {
                self.inner.step();
            }
            Ok(())
        }
    }

    pub fn forward(&mut self) -> Result<(), String> {
        #[cfg(feature = "rust-engine")]
        {
            self.inner.drag = self.drag;
            self.inner.forward(&self.model)
        }
        #[cfg(not(feature = "rust-engine"))]
        {
            if let Some(drag) = self.drag {
                self.inner.with_drag(drag, backend::Data::forward);
            } else {
                self.inner.forward();
            }
            Ok(())
        }
    }

    pub fn reset(&mut self) {
        self.drag = None;
        #[cfg(feature = "rust-engine")]
        {
            self.inner = RustData::new(&self.model);
        }
        #[cfg(not(feature = "rust-engine"))]
        self.inner.reset();
    }

    pub fn reset_keyframe(&mut self, index: usize) -> Result<(), String> {
        #[cfg(feature = "rust-engine")]
        self.inner.reset_keyframe(&self.model, index)?;
        #[cfg(not(feature = "rust-engine"))]
        self.inner.reset_keyframe(index)?;
        self.drag = None;
        Ok(())
    }

    pub fn kinematics(&mut self) {
        #[cfg(feature = "rust-engine")]
        self.inner.kinematics(&self.model);
        #[cfg(not(feature = "rust-engine"))]
        self.inner.kinematics();
    }

    pub fn normalize_quaternions(&mut self) {
        #[cfg(feature = "rust-engine")]
        self.inner.normalize_quaternions(&self.model);
        #[cfg(not(feature = "rust-engine"))]
        self.inner.normalize_quaternions();
    }

    pub fn set_controller_reference(&mut self, index: usize) -> Result<(), String> {
        #[cfg(feature = "rust-engine")]
        {
            if index >= self.model.controllers.len() {
                return Err("Unknown controller".into());
            }
            self.inner.set_controller_reference(&self.model, index);
            Ok(())
        }
        #[cfg(not(feature = "rust-engine"))]
        self.inner.set_controller_reference(index)
    }

    pub fn time(&self) -> f64 {
        #[cfg(feature = "rust-engine")]
        return self.inner.time;
        #[cfg(not(feature = "rust-engine"))]
        self.inner.time()
    }

    pub fn body_poses(&self) -> &[Pose] {
        &self.inner.body_poses
    }
    pub fn geom_poses(&self) -> &[Pose] {
        &self.inner.geom_poses
    }
    pub fn site_poses(&self) -> &[Pose] {
        &self.inner.site_poses
    }

    /// Current world-space path, with pulley markers separating branches.
    /// Fixed tendons have an empty path.
    pub fn tendon_path(&self, id: usize) -> Option<&[crate::TendonPoint]> {
        self.inner.tendon_path(id)
    }

    /// Sensor values from the most recent forward pass. A time step samples the state
    /// before integration, as in MuJoCo.
    pub fn sensordata(&self) -> &[f64] {
        #[cfg(feature = "rust-engine")]
        return &self.inner.sensordata;
        #[cfg(not(feature = "rust-engine"))]
        self.inner.sensordata()
    }

    pub fn sensor(&self, id: usize) -> Option<&[f64]> {
        #[cfg(feature = "rust-engine")]
        let (address, size) = self
            .model
            .sensors
            .get(id)
            .map(|sensor| (sensor.address, sensor.dimension()))?;
        #[cfg(not(feature = "rust-engine"))]
        let (address, size) = self.inner.sensor_slots(id)?;
        self.sensordata().get(address..address.checked_add(size)?)
    }
    pub fn camera_pose(&self, id: usize) -> Pose {
        #[cfg(feature = "rust-engine")]
        return self.model.camera_pose(&self.inner.body_poses, id);
        #[cfg(not(feature = "rust-engine"))]
        self.inner.camera_poses[id]
    }

    pub fn state(&self, component: State) -> Vec<f64> {
        #[cfg(feature = "rust-engine")]
        match component {
            State::Time => vec![self.inner.time],
            State::Position => self.inner.qpos.clone(),
            State::Velocity => self.inner.qvel.clone(),
            State::Control => self.inner.ctrl.clone(),
            State::AppliedForce => self.inner.applied_force.clone(),
            State::Plugin => self.inner.plugin_state.iter().flatten().copied().collect(),
        }
        #[cfg(not(feature = "rust-engine"))]
        self.inner.state(component)
    }

    pub fn set_state(&mut self, component: State, values: &[f64]) -> Result<(), String> {
        #[cfg(feature = "rust-engine")]
        {
            let target = match component {
                State::Time => std::slice::from_mut(&mut self.inner.time),
                State::Position => &mut self.inner.qpos,
                State::Velocity => &mut self.inner.qvel,
                State::Control => &mut self.inner.ctrl,
                State::AppliedForce => &mut self.inner.applied_force,
                State::Plugin => {
                    let len = self.inner.plugin_state.iter().map(Vec::len).sum();
                    validate_state(len, values)?;
                    for (target, value) in self.inner.plugin_state.iter_mut().flatten().zip(values)
                    {
                        *target = *value;
                    }
                    return Ok(());
                }
            };
            validate_state(target.len(), values)?;
            target.copy_from_slice(values);
            Ok(())
        }
        #[cfg(not(feature = "rust-engine"))]
        self.inner.set_state(component, values)
    }
}

macro_rules! state_slices {
    ($(($read:ident, $write:ident)),*) => {
        impl Data {
            $(
                pub fn $read(&self) -> &[f64] {
                    #[cfg(feature = "rust-engine")]
                    return &self.inner.$read;
                    #[cfg(not(feature = "rust-engine"))]
                    self.inner.$read()
                }
                pub fn $write(&mut self) -> &mut [f64] {
                    #[cfg(feature = "rust-engine")]
                    return &mut self.inner.$read;
                    #[cfg(not(feature = "rust-engine"))]
                    self.inner.$write()
                }
            )*
        }
    };
}

state_slices!((qpos, qpos_mut), (qvel, qvel_mut), (ctrl, ctrl_mut));

impl Data {
    pub fn qacc(&self) -> &[f64] {
        #[cfg(feature = "rust-engine")]
        return &self.inner.qacc;
        #[cfg(not(feature = "rust-engine"))]
        self.inner.qacc()
    }
    pub fn actuator_force(&self) -> &[f64] {
        #[cfg(feature = "rust-engine")]
        return &self.inner.actuator_force;
        #[cfg(not(feature = "rust-engine"))]
        self.inner.actuator_force()
    }
}

pub(crate) fn validate_state(len: usize, values: &[f64]) -> Result<(), String> {
    if values.len() != len || values.iter().any(|value| !value.is_finite()) {
        return Err(format!("Expected {len} finite numbers for MuJoCo state"));
    }
    Ok(())
}

#[cfg(all(test, not(feature = "rust-engine")))]
mod tests {
    use super::*;

    #[test]
    fn native_hermetic_mjb_is_reloadable_from_bytes() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(
            r#"<mujoco model="binary round trip">
                <asset><texture name="checker" type="2d" builtin="checker" width="8" height="8"/></asset>
                <worldbody><body pos="0 0 1"><freejoint name="floating"/><geom size=".1"/></body></worldbody>
            </mujoco>"#,
            &Assets::new(),
        ).unwrap();
        let bytes = model.to_hermetic_mjb().unwrap();
        let loaded = Model::from_bytes("roundtrip.mjb", &bytes, &Assets::new()).unwrap();
        assert_eq!(loaded.name(), model.name());
        assert_eq!(loaded.joint_qpos(0), Some(0..7));
        assert_eq!(
            loaded.make_data().unwrap().qpos(),
            model.make_data().unwrap().qpos()
        );
    }
}
