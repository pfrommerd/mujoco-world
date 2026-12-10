//! Native API backed by the official MuJoCo 4.0.1 shared library.
//! The C signatures and constants are from the Apache-2.0 MuJoCo 4.0.1 headers.
use nalgebra::{Matrix3, Quaternion, Translation3, UnitQuaternion, Vector3};
use std::{
    collections::BTreeSet,
    ffi::{CStr, CString, c_char, c_int, c_void},
    path::{Path, PathBuf},
    ptr::{NonNull, null, null_mut},
    rc::Rc,
    sync::Mutex,
};

use crate::{
    Camera, Drag, Geom, JointKind, Light, Mesh, MeshAttributes, Pose, Shape, Site,
    native_ffi::{mjData_ as mjData, mjModel_ as mjModel},
    scene::Scene,
};

const VERSION: c_int = 4_000_001;

pub use crate::State;

#[repr(C)]
struct MjVfs {
    implementation: *mut c_void,
}

type Load = unsafe extern "C" fn(*const c_char, *const MjVfs, *mut c_char, c_int) -> *mut mjModel;
type LoadBuffer = unsafe extern "C" fn(*const c_void, i64) -> *mut mjModel;
type EmbedAssets = unsafe extern "C" fn(*const mjModel, *mut c_char, c_int) -> *mut mjModel;
type ModelSize = unsafe extern "C" fn(*const mjModel) -> i64;
type SaveModel = unsafe extern "C" fn(*const mjModel, *const c_char, *mut c_void, i64);
type LoadPluginLibrary = unsafe extern "C" fn(*const c_char);
type PluginConfig = unsafe extern "C" fn(*const mjModel, c_int, *const c_char) -> *const c_char;
type DefaultVfs = unsafe extern "C" fn(*mut MjVfs);
type AddBuffer = unsafe extern "C" fn(*mut MjVfs, *const c_char, *const c_void, c_int) -> c_int;
type DeleteVfs = unsafe extern "C" fn(*mut MjVfs);
type Allocate = unsafe extern "C" fn(*const mjModel) -> *mut mjData;
type DeleteModel = unsafe extern "C" fn(*mut mjModel);
type DeleteData = unsafe extern "C" fn(*mut mjData);
type Advance = unsafe extern "C" fn(*const mjModel, *mut mjData);
type ResetKeyframe = unsafe extern "C" fn(*const mjModel, *mut mjData, c_int);
type Size = unsafe extern "C" fn(*const mjModel, c_int) -> c_int;
type Get = unsafe extern "C" fn(*const mjModel, *const mjData, *mut f64, c_int);
type Set = unsafe extern "C" fn(*const mjModel, *mut mjData, *const f64, c_int);
type Normalize = unsafe extern "C" fn(*const mjModel, *mut f64);
type ApplyForce = unsafe extern "C" fn(
    *const mjModel,
    *mut mjData,
    *const f64,
    *const f64,
    *const f64,
    c_int,
    *mut f64,
);
type PointJacobian =
    unsafe extern "C" fn(*const mjModel, *const mjData, *mut f64, *mut f64, *const f64, c_int);

pub struct Library {
    _library: libloading::Library,
    load: Load,
    load_buffer: LoadBuffer,
    embed_assets: EmbedAssets,
    model_size: ModelSize,
    save_model: SaveModel,
    load_plugin: LoadPluginLibrary,
    plugin_config: PluginConfig,
    default_vfs: DefaultVfs,
    add_buffer: AddBuffer,
    delete_vfs: DeleteVfs,
    delete_model: DeleteModel,
    make_data: Allocate,
    delete_data: DeleteData,
    step: Advance,
    forward: Advance,
    reset: Advance,
    reset_keyframe: ResetKeyframe,
    size: Size,
    get: Get,
    set: Set,
    kinematics: Advance,
    tendon: Advance,
    com_position: Advance,
    camlight: Advance,
    normalize: Normalize,
    apply_force: ApplyForce,
    point_jacobian: PointJacobian,
}

impl Library {
    #[cfg(not(feature = "rust-engine"))]
    pub(crate) fn open_installed() -> Result<Rc<Self>, String> {
        let configured = std::env::var_os("MUJOCO_CORE_LIBRARY");
        let path = configured.as_deref().map(Path::new).unwrap_or_else(|| {
            Path::new(if cfg!(target_os = "windows") {
                "mujoco.dll"
            } else if cfg!(target_os = "macos") {
                "libmujoco.4.0.1.dylib"
            } else {
                "libmujoco.so.4.0.1"
            })
        });
        // Only the process operator configures the library, independently of model files.
        let library = unsafe { Self::open(path) }
            .map_err(|error| format!("{}: {error} (set MUJOCO_CORE_LIBRARY)", path.display()))?;
        if let Some(plugin) = std::env::var_os("MUJOCO_CORE_PLUGINS") {
            static REGISTERED: Mutex<BTreeSet<(PathBuf, PathBuf)>> = Mutex::new(BTreeSet::new());
            let plugin = std::fs::canonicalize(&plugin)
                .map_err(|error| format!("MUJOCO_CORE_PLUGINS: {error}"))?;
            if !plugin.is_file() {
                return Err("MUJOCO_CORE_PLUGINS must point to a shared library file".into());
            }
            let plugin_path =
                CString::new(plugin.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
            let key = (
                std::fs::canonicalize(path).unwrap_or_else(|_| path.to_owned()),
                plugin,
            );
            let mut registered = REGISTERED
                .lock()
                .map_err(|_| "Could not lock the MuJoCo plugin registry")?;
            if registered.insert(key) {
                // The process operator explicitly supplies the trusted plugin library.
                unsafe { (library.load_plugin)(plugin_path.as_ptr()) };
            }
        }
        Ok(library)
    }

    /// Open the official double-precision MuJoCo 4.0.1 shared library.
    ///
    /// # Safety
    /// The path must be a trusted shared library with the official MuJoCo ABI.
    pub unsafe fn open(path: &Path) -> Result<Rc<Self>, String> {
        let library = unsafe { libloading::Library::new(path) }.map_err(|e| e.to_string())?;
        // The library is trusted by the caller and kept alive for all copied symbols.
        unsafe fn load<T: Copy>(lib: &libloading::Library, name: &[u8]) -> Result<T, String> {
            unsafe { lib.get::<T>(name) }
                .map(|symbol| *symbol)
                .map_err(|e| e.to_string())
        }
        unsafe {
            let version: unsafe extern "C" fn() -> c_int = load(&library, b"mj_version")?;
            let abi = version();
            if abi != VERSION {
                return Err(format!(
                    "Expected MuJoCo 4.0.1 ABI ({VERSION}), found {abi}"
                ));
            }
            Ok(Rc::new(Self {
                load: load(&library, b"mj_loadXML")?,
                load_buffer: load(&library, b"mj_loadModelBuffer")?,
                embed_assets: load(&library, b"mj_embedAssets")?,
                model_size: load(&library, b"mj_sizeModel")?,
                save_model: load(&library, b"mj_saveModel")?,
                load_plugin: load(&library, b"mj_loadPluginLibrary")?,
                plugin_config: load(&library, b"mj_getPluginConfig")?,
                default_vfs: load(&library, b"mj_defaultVFS")?,
                add_buffer: load(&library, b"mj_addBufferVFS")?,
                delete_vfs: load(&library, b"mj_deleteVFS")?,
                delete_model: load(&library, b"mj_deleteModel")?,
                make_data: load(&library, b"mj_makeData")?,
                delete_data: load(&library, b"mj_deleteData")?,
                step: load(&library, b"mj_step")?,
                forward: load(&library, b"mj_forward")?,
                reset: load(&library, b"mj_resetData")?,
                reset_keyframe: load(&library, b"mj_resetDataKeyframe")?,
                size: load(&library, b"mj_stateSize")?,
                get: load(&library, b"mj_getState")?,
                set: load(&library, b"mj_setState")?,
                kinematics: load(&library, b"mj_kinematics")?,
                tendon: load(&library, b"mj_tendon")?,
                com_position: load(&library, b"mj_comPos")?,
                camlight: load(&library, b"mj_camlight")?,
                normalize: load(&library, b"mj_normalizeQuat")?,
                apply_force: load(&library, b"mj_applyFT")?,
                point_jacobian: load(&library, b"mj_jac")?,
                _library: library,
            }))
        }
    }

    pub fn load_mjb(self: &Rc<Self>, bytes: &[u8]) -> Result<Rc<Model>, String> {
        let size = i64::try_from(bytes.len()).map_err(|_| "MJB buffer is too large")?;
        let ptr = unsafe { (self.load_buffer)(bytes.as_ptr().cast(), size) };
        let ptr = NonNull::new(ptr).ok_or("Could not load MuJoCo 4.0.1 MJB")?;
        Ok(Rc::new(Model {
            library: self.clone(),
            ptr,
        }))
    }

    pub fn load_bundle(
        self: &Rc<Self>,
        entry: &str,
        bytes: &[u8],
        assets: &crate::Assets,
    ) -> Result<Rc<Model>, String> {
        let mut vfs = Vfs {
            library: self,
            raw: MjVfs {
                implementation: null_mut(),
            },
        };
        unsafe { (self.default_vfs)(&mut vfs.raw) };
        let path = CString::new(entry).map_err(|e| e.to_string())?;
        vfs.add(&path, bytes)?;
        for (name, bytes) in assets {
            let name = CString::new(name.as_str()).map_err(|e| e.to_string())?;
            vfs.add(&name, bytes)?;
        }
        self.load_from_vfs(&path, Some(&vfs.raw))
    }

    fn load_from_vfs(
        self: &Rc<Self>,
        path: &CStr,
        vfs: Option<&MjVfs>,
    ) -> Result<Rc<Model>, String> {
        let mut error = [0; 1024];
        let ptr = unsafe {
            (self.load)(
                path.as_ptr(),
                vfs.map_or(null(), std::ptr::from_ref),
                error.as_mut_ptr(),
                error.len() as c_int,
            )
        };
        let ptr = NonNull::new(ptr).ok_or_else(|| error_message(&mut error))?;
        Ok(Rc::new(Model {
            library: self.clone(),
            ptr,
        }))
    }
}

struct Vfs<'a> {
    library: &'a Library,
    raw: MjVfs,
}

impl Vfs<'_> {
    fn add(&mut self, name: &CStr, bytes: &[u8]) -> Result<(), String> {
        let len = c_int::try_from(bytes.len()).map_err(|_| "MuJoCo VFS file is too large")?;
        let result = unsafe {
            (self.library.add_buffer)(&mut self.raw, name.as_ptr(), bytes.as_ptr().cast(), len)
        };
        if result != 0 {
            return Err(format!(
                "Cannot add {:?} to the MuJoCo VFS ({result})",
                name
            ));
        }
        Ok(())
    }
}

impl Drop for Vfs<'_> {
    fn drop(&mut self) {
        unsafe { (self.library.delete_vfs)(&mut self.raw) }
    }
}

fn error_message(buffer: &mut [c_char; 1024]) -> String {
    buffer[1023] = 0;
    unsafe { CStr::from_ptr(buffer.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

pub struct Model {
    library: Rc<Library>,
    ptr: NonNull<mjModel>,
}

impl Model {
    fn raw(&self) -> &mjModel {
        // The pointer is owned by this model and was allocated by the checked ABI.
        unsafe { self.ptr.as_ref() }
    }

    pub(crate) fn scene(&self) -> Scene {
        let m = self.raw();
        // The lengths and the indices below come from the compiled model.
        unsafe {
            let name = |address| {
                if address < 0 {
                    return String::new();
                }
                CStr::from_ptr(m.names.add(address as usize))
                    .to_string_lossy()
                    .into_owned()
            };
            let geoms = (0..m.ngeom as usize)
                .map(|i| {
                    let shape = native_shape(*m.geom_type.add(i), *m.geom_dataid.add(i));
                    let size = Vector3::from(array(m.geom_size, i));
                    Geom {
                        name: name(*m.name_geomadr.add(i)),
                        body: *m.geom_bodyid.add(i) as usize,
                        pose: quaternion_pose(array(m.geom_pos, i), array(m.geom_quat, i)),
                        shape,
                        size,
                        rgba: array(m.geom_rgba, i),
                        group: *m.geom_group.add(i) as u32,
                    }
                })
                .collect();
            let meshes = (0..m.nmesh as usize)
                .map(|i| {
                    let vertex = *m.mesh_vertadr.add(i) as usize;
                    let face = *m.mesh_faceadr.add(i) as usize;
                    Mesh {
                        vertices: (vertex..vertex + *m.mesh_vertnum.add(i) as usize)
                            .map(|j| Vector3::from(array::<_, 3>(m.mesh_vert, j).map(f64::from)))
                            .collect(),
                        faces: (face..face + *m.mesh_facenum.add(i) as usize)
                            .map(|j| array::<_, 3>(m.mesh_face, j).map(|x| x as u32))
                            .collect(),
                    }
                })
                .collect();
            let sites = (0..m.nsite as usize)
                .map(|i| Site {
                    name: name(*m.name_siteadr.add(i)),
                    body: *m.site_bodyid.add(i) as usize,
                    pose: quaternion_pose(array(m.site_pos, i), array(m.site_quat, i)),
                    shape: native_shape(*m.site_type.add(i), -1),
                    size: array(m.site_size, i).into(),
                    rgba: array(m.site_rgba, i),
                    group: *m.site_group.add(i) as u32,
                })
                .collect();
            let cameras = (0..m.ncam as usize)
                .map(|i| Camera {
                    name: name(*m.name_camadr.add(i)),
                    body: *m.cam_bodyid.add(i) as usize,
                    pose: quaternion_pose(array(m.cam_pos, i), array(m.cam_quat, i)),
                    fovy: *m.cam_fovy.add(i),
                    orthographic: *m.cam_projection.add(i) != 0,
                })
                .collect();
            let lights = (0..m.nlight as usize)
                .filter(|&i| *m.light_active.add(i))
                .map(|i| Light {
                    body: *m.light_bodyid.add(i) as usize,
                    position: array(m.light_pos, i).into(),
                    direction: array(m.light_dir, i).into(),
                    directional: *m.light_type.add(i) == 1,
                    ambient: array(m.light_ambient, i),
                    diffuse: array(m.light_diffuse, i),
                })
                .collect();
            let mut bodies: Vec<(String, bool)> = Vec::with_capacity(m.nbody as usize);
            for i in 0..m.nbody as usize {
                let parent = *m.body_parentid.add(i) as usize;
                let moves = *m.body_dofnum.add(i) != 0 || i != 0 && bodies[parent].1;
                bodies.push((name(*m.name_bodyadr.add(i)), moves));
            }
            let joints = (0..m.njnt as usize)
                .map(|i| {
                    let kind = match *m.jnt_type.add(i) {
                        0 => JointKind::Free,
                        1 => JointKind::Ball,
                        2 => JointKind::Slide,
                        _ => JointKind::Hinge,
                    };
                    (
                        name(*m.name_jntadr.add(i)),
                        kind,
                        *m.jnt_qposadr.add(i) as usize,
                        *m.jnt_dofadr.add(i) as usize,
                    )
                })
                .collect();
            Scene {
                name: name(0),
                timestep: m.opt.timestep,
                geoms,
                meshes,
                mesh_attributes: (0..m.nmesh as usize)
                    .map(|i| {
                        let face = *m.mesh_faceadr.add(i) as usize;
                        let face_count = *m.mesh_facenum.add(i) as usize;
                        let normal = *m.mesh_normaladr.add(i);
                        let normal_count = *m.mesh_normalnum.add(i);
                        let texcoord = *m.mesh_texcoordadr.add(i);
                        let texcoord_count = *m.mesh_texcoordnum.add(i);
                        MeshAttributes {
                            normals: (normal..normal + normal_count)
                                .map(|j| array(m.mesh_normal, j as usize))
                                .collect(),
                            texcoords: (texcoord..texcoord + texcoord_count)
                                .map(|j| array(m.mesh_texcoord, j as usize))
                                .collect(),
                            face_normals: (face..face + face_count)
                                .map(|j| array(m.mesh_facenormal, j))
                                .collect(),
                            face_texcoords: (face..face + face_count)
                                .map(|j| {
                                    if texcoord_count == 0 {
                                        [-1; 3]
                                    } else {
                                        array(m.mesh_facetexcoord, j)
                                    }
                                })
                                .collect(),
                        }
                    })
                    .collect(),
                heightfields: (0..m.nhfield as usize)
                    .map(|id| {
                        let rows = *m.hfield_nrow.add(id) as usize;
                        let cols = *m.hfield_ncol.add(id) as usize;
                        let address = *m.hfield_adr.add(id) as usize;
                        crate::HeightField {
                            name: name(*m.name_hfieldadr.add(id)),
                            rows,
                            cols,
                            size: array(m.hfield_size, id),
                            elevations: view(m.hfield_data.add(address), rows * cols).into(),
                        }
                    })
                    .collect(),
                sites,
                tendons: (0..m.ntendon as usize)
                    .map(|id| crate::TendonInfo {
                        name: name(*m.name_tendonadr.add(id)),
                        width: *m.tendon_width.add(id),
                        rgba: array(m.tendon_rgba, id),
                        group: *m.tendon_group.add(id) as u32,
                    })
                    .collect(),
                cameras,
                lights,
                bodies,
                joints,
                actuator_names: (0..m.nu as usize)
                    .map(|i| name(*m.name_actuatoradr.add(i)))
                    .collect(),
                controller_names: (0..m.nplugin as usize)
                    .map(|i| name(*m.name_pluginadr.add(i)))
                    .collect(),
                keyframe_names: (0..m.nkey as usize)
                    .map(|i| name(*m.name_keyadr.add(i)))
                    .collect(),
                sensors: (0..m.nsensor as usize)
                    .map(|i| crate::SensorInfo {
                        name: name(*m.name_sensoradr.add(i)),
                        address: *m.sensor_adr.add(i) as usize,
                        dimension: *m.sensor_dim.add(i) as usize,
                    })
                    .collect(),
                custom_text: (0..m.ntext as usize)
                    .map(|i| {
                        let data = CStr::from_ptr(m.text_data.add(*m.text_adr.add(i) as usize));
                        (
                            name(*m.name_textadr.add(i)),
                            data.to_string_lossy().into_owned(),
                        )
                    })
                    .collect(),
            }
        }
    }
    /// Serialize with by-reference assets embedded, using the official MJB format.
    pub fn to_hermetic_mjb(&self) -> Result<Vec<u8>, String> {
        let mut error = [0; 1024];
        let ptr = unsafe {
            (self.library.embed_assets)(self.ptr.as_ptr(), error.as_mut_ptr(), error.len() as c_int)
        };
        let embedded = Self {
            library: self.library.clone(),
            ptr: NonNull::new(ptr).ok_or_else(|| error_message(&mut error))?,
        };
        let size = unsafe { (self.library.model_size)(embedded.ptr.as_ptr()) };
        let len = usize::try_from(size).map_err(|_| "Invalid MJB size")?;
        let mut bytes = vec![0; len];
        unsafe {
            (self.library.save_model)(
                embedded.ptr.as_ptr(),
                null(),
                bytes.as_mut_ptr().cast(),
                size,
            );
        }
        Ok(bytes)
    }

    pub fn make_data(self: &Rc<Self>) -> Result<Data, String> {
        let ptr = NonNull::new(unsafe { (self.library.make_data)(self.ptr.as_ptr()) })
            .ok_or("mj_makeData failed")?;
        let mut data = Data {
            model: self.clone(),
            ptr,
            body_poses: Vec::new(),
            geom_poses: Vec::new(),
            site_poses: Vec::new(),
            camera_poses: Vec::new(),
            tendon_paths: vec![Vec::new(); self.raw().ntendon as usize],
        };
        data.kinematics();
        Ok(data)
    }
}

unsafe fn array<T: Copy, const N: usize>(source: *const T, index: usize) -> [T; N] {
    unsafe { source.cast::<[T; N]>().add(index).read() }
}

unsafe fn view<'a, T>(data: *const T, size: usize) -> &'a [T] {
    if size == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(data, size) }
    }
}

unsafe fn view_mut<'a, T>(data: *mut T, size: usize) -> &'a mut [T] {
    if size == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(data, size) }
    }
}

fn quaternion_pose(position: [f64; 3], [w, x, y, z]: [f64; 4]) -> Pose {
    Pose::from_parts(
        Translation3::from(position),
        UnitQuaternion::new_normalize(Quaternion::new(w, x, y, z)),
    )
}

fn native_shape(kind: c_int, data: c_int) -> Shape {
    match kind {
        0 => Shape::Plane,
        1 if data >= 0 => Shape::HeightField(data as usize),
        2 => Shape::Sphere,
        3 => Shape::Capsule,
        4 => Shape::Ellipsoid,
        5 => Shape::Cylinder,
        7 if data >= 0 => Shape::Mesh(data as usize),
        _ => Shape::Box,
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe {
            (self.library.delete_model)(self.ptr.as_ptr());
        }
    }
}

pub struct Data {
    model: Rc<Model>,
    ptr: NonNull<mjData>,
    pub(crate) body_poses: Vec<Pose>,
    pub(crate) geom_poses: Vec<Pose>,
    pub(crate) site_poses: Vec<Pose>,
    pub(crate) camera_poses: Vec<Pose>,
    tendon_paths: Vec<Vec<crate::TendonPoint>>,
}

impl Data {
    fn raw(&self) -> &mjData {
        unsafe { self.ptr.as_ref() }
    }

    pub(crate) fn set_controller_reference(&mut self, index: usize) -> Result<(), String> {
        let model = self.model.raw();
        if index >= model.nplugin as usize {
            return Err("Unknown controller".into());
        }
        // The native controller stores one reference position per configured joint.
        unsafe {
            let size = *model.plugin_statenum.add(index) as usize;
            if size == 0 {
                return Ok(());
            }
            let start = *model.plugin_stateadr.add(index) as usize;
            if start
                .checked_add(size)
                .is_none_or(|end| end > model.npluginstate as usize)
            {
                return Err("Invalid controller state range".into());
            }
            let joints =
                (self.model.library.plugin_config)(model, index as c_int, c"joints".as_ptr());
            if joints.is_null() {
                return Err("Controller has no joint reference configuration".into());
            }
            let joints = CStr::from_ptr(joints)
                .to_str()
                .map_err(|error| error.to_string())?;
            let mut reference = Vec::with_capacity(size);
            for name in joints.split_ascii_whitespace() {
                let joint = (0..model.njnt as usize)
                    .find(|&joint| {
                        let address = *model.name_jntadr.add(joint);
                        address >= 0
                            && CStr::from_ptr(model.names.add(address as usize)).to_bytes()
                                == name.as_bytes()
                    })
                    .ok_or_else(|| format!("Unknown controller joint {name:?}"))?;
                let position = *model.jnt_qposadr.add(joint) as usize;
                reference.push(self.qpos()[position]);
            }
            crate::simulation::validate_state(size, &reference)?;
            std::slice::from_raw_parts_mut(self.raw().plugin_state.add(start), size)
                .copy_from_slice(&reference);
        }
        Ok(())
    }

    pub(crate) fn kinematics(&mut self) {
        unsafe {
            (self.model.library.kinematics)(self.model.ptr.as_ptr(), self.ptr.as_ptr());
            (self.model.library.com_position)(self.model.ptr.as_ptr(), self.ptr.as_ptr());
            (self.model.library.camlight)(self.model.ptr.as_ptr(), self.ptr.as_ptr());
            if !self.tendon_paths.is_empty() {
                (self.model.library.tendon)(self.model.ptr.as_ptr(), self.ptr.as_ptr());
            }
        }
        self.refresh_poses();
    }

    fn refresh_poses(&mut self) {
        let raw = self.ptr;
        let m = self.model.raw();
        // MuJoCo owns the model-sized Cartesian buffers for the lifetime of this data.
        unsafe {
            let d = raw.as_ref();
            self.body_poses.clear();
            self.body_poses.extend(
                (0..m.nbody as usize).map(|i| quaternion_pose(array(d.xpos, i), array(d.xquat, i))),
            );
            for (poses, count, positions, rotations) in [
                (&mut self.geom_poses, m.ngeom, d.geom_xpos, d.geom_xmat),
                (&mut self.site_poses, m.nsite, d.site_xpos, d.site_xmat),
                (&mut self.camera_poses, m.ncam, d.cam_xpos, d.cam_xmat),
            ] {
                poses.clear();
                poses.extend((0..count as usize).map(|i| {
                    let matrix = Matrix3::from_row_slice(&array::<_, 9>(rotations, i));
                    Pose::from_parts(
                        Translation3::from(array(positions, i)),
                        UnitQuaternion::from_matrix(&matrix),
                    )
                }));
            }
            for (id, path) in self.tendon_paths.iter_mut().enumerate() {
                path.clear();
                let count = *d.ten_wrapnum.add(id) as usize;
                let start = *d.ten_wrapadr.add(id) as usize;
                if start.saturating_add(count) > 2 * m.nwrap as usize {
                    continue;
                }
                path.extend((start..start + count).map(|index| {
                    let position = Vector3::from(array::<_, 3>(d.wrap_xpos, index));
                    match *d.wrap_obj.add(index) {
                        -2 => crate::TendonPoint::Pulley,
                        -1 => crate::TendonPoint::Site(position),
                        geom => crate::TendonPoint::Wrap {
                            position,
                            geom: geom as usize,
                        },
                    }
                }));
            }
        }
    }

    pub(crate) fn normalize_quaternions(&mut self) {
        let positions = self.raw().qpos;
        unsafe { (self.model.library.normalize)(self.model.raw(), positions) };
    }
    pub(crate) fn tendon_path(&self, id: usize) -> Option<&[crate::TendonPoint]> {
        self.tendon_paths.get(id).map(Vec::as_slice)
    }

    pub(crate) fn with_drag(&mut self, drag: Drag, update: impl FnOnce(&mut Self)) {
        self.kinematics();
        let Some(pose) = self.body_poses.get(drag.body) else {
            update(self);
            return;
        };
        let point = pose.transform_point(&drag.local_point.into()).coords;
        let nv = self.model.raw().nv as usize;
        let mut jacobian = vec![0.; 3 * nv];
        unsafe {
            (self.model.library.point_jacobian)(
                self.model.raw(),
                self.ptr.as_ptr(),
                jacobian.as_mut_ptr(),
                null_mut(),
                point.as_ptr(),
                drag.body as c_int,
            );
        }
        let velocity = Vector3::from_fn(|axis, _| {
            jacobian[axis * nv..(axis + 1) * nv]
                .iter()
                .zip(self.qvel())
                .map(|(a, b)| a * b)
                .sum::<f64>()
        });
        let force = (50. * (drag.target - point) - 8. * velocity).cap_magnitude(150.);
        let original = self.state(State::AppliedForce);
        unsafe {
            (self.model.library.apply_force)(
                self.model.raw(),
                self.ptr.as_ptr(),
                force.as_ptr(),
                null(),
                point.as_ptr(),
                drag.body as c_int,
                self.raw().qfrc_applied,
            );
        }
        update(self);
        unsafe { view_mut(self.raw().qfrc_applied, nv).copy_from_slice(&original) };
    }

    pub(crate) fn time(&self) -> f64 {
        self.raw().time
    }

    pub(crate) fn qpos(&self) -> &[f64] {
        unsafe { view(self.raw().qpos, self.model.raw().nq as usize) }
    }
    pub(crate) fn qpos_mut(&mut self) -> &mut [f64] {
        unsafe { view_mut(self.raw().qpos, self.model.raw().nq as usize) }
    }
    pub(crate) fn qvel(&self) -> &[f64] {
        unsafe { view(self.raw().qvel, self.model.raw().nv as usize) }
    }
    pub(crate) fn qvel_mut(&mut self) -> &mut [f64] {
        unsafe { view_mut(self.raw().qvel, self.model.raw().nv as usize) }
    }
    pub(crate) fn ctrl(&self) -> &[f64] {
        unsafe { view(self.raw().ctrl, self.model.raw().nu as usize) }
    }
    pub(crate) fn ctrl_mut(&mut self) -> &mut [f64] {
        unsafe { view_mut(self.raw().ctrl, self.model.raw().nu as usize) }
    }
    pub(crate) fn qacc(&self) -> &[f64] {
        unsafe { view(self.raw().qacc, self.model.raw().nv as usize) }
    }
    pub(crate) fn actuator_force(&self) -> &[f64] {
        unsafe { view(self.raw().actuator_force, self.model.raw().nout as usize) }
    }
    pub(crate) fn sensordata(&self) -> &[f64] {
        unsafe { view(self.raw().sensordata, self.model.raw().nsensordata as usize) }
    }
    pub(crate) fn sensor_slots(&self, id: usize) -> Option<(usize, usize)> {
        let model = self.model.raw();
        if id >= model.nsensor as usize {
            return None;
        }
        Some(unsafe {
            (
                *model.sensor_adr.add(id) as usize,
                *model.sensor_dim.add(id) as usize,
            )
        })
    }

    pub fn step(&mut self) {
        unsafe {
            (self.model.library.step)(self.model.ptr.as_ptr(), self.ptr.as_ptr());
        }
        self.kinematics();
    }
    pub fn forward(&mut self) {
        unsafe {
            (self.model.library.forward)(self.model.ptr.as_ptr(), self.ptr.as_ptr());
        }
        self.refresh_poses();
    }
    pub fn reset(&mut self) {
        unsafe {
            (self.model.library.reset)(self.model.ptr.as_ptr(), self.ptr.as_ptr());
        }
        self.kinematics();
    }

    pub(crate) fn reset_keyframe(&mut self, index: usize) -> Result<(), String> {
        if index >= self.model.raw().nkey as usize {
            return Err("Unknown keyframe".into());
        }
        unsafe {
            (self.model.library.reset_keyframe)(
                self.model.ptr.as_ptr(),
                self.ptr.as_ptr(),
                index as c_int,
            )
        };
        self.kinematics();
        Ok(())
    }
    pub fn state(&self, state: State) -> Vec<f64> {
        let len = unsafe { (self.model.library.size)(self.model.ptr.as_ptr(), state as c_int) };
        let mut output = vec![0.; len as usize];
        unsafe {
            (self.model.library.get)(
                self.model.ptr.as_ptr(),
                self.ptr.as_ptr(),
                output.as_mut_ptr(),
                state as c_int,
            );
        }
        output
    }
    pub fn set_state(&mut self, state: State, value: &[f64]) -> Result<(), String> {
        let len = unsafe { (self.model.library.size)(self.model.ptr.as_ptr(), state as c_int) };
        crate::simulation::validate_state(len as usize, value)?;
        unsafe {
            (self.model.library.set)(
                self.model.ptr.as_ptr(),
                self.ptr.as_ptr(),
                value.as_ptr(),
                state as c_int,
            );
        }
        Ok(())
    }
}

impl Drop for Data {
    fn drop(&mut self) {
        unsafe {
            (self.model.library.delete_data)(self.ptr.as_ptr());
        }
    }
}
