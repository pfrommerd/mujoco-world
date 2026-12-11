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
    Camera, Drag, Geom, JointKind, Light, LightKind, Material, Mesh, MeshAttributes, Pose, Shape,
    Site, Texture, TextureColorSpace, TextureKind,
    native_ffi::{mjData_ as mjData, mjModel_ as mjModel},
    scene::{Scene, is_ktx_file},
    simulation::EvaluationCallbacks,
    user_data::{ObjectUserData, UserKind, UserRows},
    user_sensor::UserSensorCallback,
};

mod callbacks;
mod plugin_slots;

const VERSION: c_int = 4_000_001;
const LIMIT_TENDON_CONSTRAINT: c_int = 4;

pub use crate::State;
use crate::StateMask;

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
type FindPlugin = unsafe extern "C" fn(*const c_char, *mut c_int) -> *const c_void;
type PluginCount = unsafe extern "C" fn() -> c_int;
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
type IsCatenary = unsafe extern "C" fn(*const mjModel, *const mjData, c_int, *mut f64) -> c_int;
type Catenary =
    unsafe extern "C" fn(*const f64, *const f64, *const f64, f64, *mut f64, c_int) -> c_int;
type RodBoxSize = unsafe extern "C" fn(*const mjModel, c_int, *mut f64) -> c_int;
type RodBoxElement = unsafe extern "C" fn(
    *const mjModel,
    *const mjData,
    c_int,
    c_int,
    *mut f64,
    *mut f64,
    *mut f64,
) -> c_int;

pub struct Library {
    _library: libloading::Library,
    load: Load,
    load_buffer: LoadBuffer,
    embed_assets: EmbedAssets,
    model_size: ModelSize,
    save_model: SaveModel,
    load_plugin: LoadPluginLibrary,
    find_plugin: FindPlugin,
    plugin_count: PluginCount,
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
    flex: Advance,
    rod_box_size: RodBoxSize,
    rod_box_element: RodBoxElement,
    tendon: Advance,
    com_position: Advance,
    camlight: Advance,
    normalize: Normalize,
    apply_force: ApplyForce,
    point_jacobian: PointJacobian,
    is_catenary: IsCatenary,
    catenary: Catenary,
    sensor_callback: *mut Option<callbacks::NativeCallback>,
    control_callback: *mut Option<callbacks::NativeControl>,
    actuator_callbacks: [*mut Option<callbacks::NativeActuator>; 3],
}

impl Library {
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
                find_plugin: load(&library, b"mjp_getPlugin")?,
                plugin_count: load(&library, b"mjp_pluginCount")?,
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
                flex: load(&library, b"mj_flex")?,
                rod_box_size: load(&library, b"mj_rodBoxSize")?,
                rod_box_element: load(&library, b"mj_rodBoxElem")?,
                tendon: load(&library, b"mj_tendon")?,
                com_position: load(&library, b"mj_comPos")?,
                camlight: load(&library, b"mj_camlight")?,
                normalize: load(&library, b"mj_normalizeQuat")?,
                apply_force: load(&library, b"mj_applyFT")?,
                point_jacobian: load(&library, b"mj_jac")?,
                is_catenary: load(&library, b"mjv_isCatenary")?,
                catenary: load(&library, b"mjv_catenary")?,
                sensor_callback: load(&library, b"mjcb_sensor")?,
                control_callback: load(&library, b"mjcb_control")?,
                actuator_callbacks: [
                    load(&library, b"mjcb_act_dyn")?,
                    load(&library, b"mjcb_act_gain")?,
                    load(&library, b"mjcb_act_bias")?,
                ],
                _library: library,
            }))
        }
    }

    pub fn load_mjb(self: &Rc<Self>, bytes: &[u8]) -> Result<Rc<Model>, String> {
        let bytes = self.remap_plugin_slots(bytes)?;
        let size = i64::try_from(bytes.len()).map_err(|_| "MJB buffer is too large")?;
        let ptr = callbacks::shared(|| unsafe { (self.load_buffer)(bytes.as_ptr().cast(), size) });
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
        let mut vfs = Vfs::new(self);
        let path = CString::new(entry).map_err(|e| e.to_string())?;
        vfs.add(&path, bytes)?;
        for (name, bytes) in assets {
            // The caller provided the entry document separately from its dependencies.
            if crate::bundle_path::same_entry(entry, name) {
                continue;
            }
            let name = CString::new(name.as_str()).map_err(|e| e.to_string())?;
            vfs.add(&name, bytes)?;
        }
        self.load_from_vfs(&path, Some(&vfs.raw))
    }

    #[cfg(any(not(feature = "rust-engine"), test))]
    pub(crate) fn load_archived_model<'a>(
        self: &Rc<Self>,
        archive: &str,
        document: &str,
        bytes: &[u8],
        assets: impl IntoIterator<Item = (&'a String, &'a Vec<u8>)>,
    ) -> Result<Rc<Model>, String> {
        let mut vfs = Vfs::new(self);
        let archive = CString::new(archive).map_err(|e| e.to_string())?;
        let document = CString::new(document).map_err(|e| e.to_string())?;
        vfs.add(&archive, bytes)?;
        for (name, bytes) in assets {
            if name.as_bytes() == archive.as_bytes() || name.as_bytes() == document.as_bytes() {
                continue;
            }
            let name = CString::new(name.as_str()).map_err(|e| e.to_string())?;
            vfs.add(&name, bytes)?;
        }
        self.load_from_vfs(&document, Some(&vfs.raw))
    }

    fn load_from_vfs(
        self: &Rc<Self>,
        path: &CStr,
        vfs: Option<&MjVfs>,
    ) -> Result<Rc<Model>, String> {
        let mut error = [0; 1024];
        let ptr = callbacks::shared(|| unsafe {
            (self.load)(
                path.as_ptr(),
                vfs.map_or(null(), std::ptr::from_ref),
                error.as_mut_ptr(),
                error.len() as c_int,
            )
        });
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

impl<'a> Vfs<'a> {
    fn new(library: &'a Library) -> Self {
        let mut raw = MjVfs {
            implementation: null_mut(),
        };
        unsafe { (library.default_vfs)(&mut raw) };
        Self { library, raw }
    }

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

    pub(crate) fn dimensions(&self) -> (usize, usize) {
        (self.raw().nq as usize, self.raw().nv as usize)
    }

    pub(crate) fn body_parent(&self, body: usize) -> usize {
        unsafe { *self.raw().body_parentid.add(body) as usize }
    }

    /// Whether the geom collides, and its contact margin.
    pub(crate) fn geom_collision(&self, geom: usize) -> (bool, f64) {
        let m = self.raw();
        unsafe {
            (
                *m.geom_contype.add(geom) != 0 || *m.geom_conaffinity.add(geom) != 0,
                *m.geom_margin.add(geom),
            )
        }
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
            let index = |id: i32| usize::try_from(id).ok();
            let materials: Vec<_> = (0..m.nmat as usize)
                .map(|i| Material {
                    name: name(*m.name_matadr.add(i)),
                    textures: array::<_, 10>(m.mat_texid, i).map(index),
                    uniform: *m.mat_texuniform.add(i),
                    repeat: array(m.mat_texrepeat, i),
                    rgba: array(m.mat_rgba, i),
                    emission: *m.mat_emission.add(i),
                    specular: *m.mat_specular.add(i),
                    shininess: *m.mat_shininess.add(i),
                    reflectance: *m.mat_reflectance.add(i),
                    metallic: *m.mat_metallic.add(i),
                    roughness: *m.mat_roughness.add(i),
                })
                .collect();
            let textures = (0..m.ntex as usize)
                .map(|i| {
                    let width = *m.tex_width.add(i) as u32;
                    let height = *m.tex_height.add(i) as u32;
                    let channels = *m.tex_nchannel.add(i) as u8;
                    let offset = *m.tex_adr.add(i);
                    let path = |address: c_int| {
                        usize::try_from(address)
                            .ok()
                            .filter(|&start| start < m.npaths as usize)
                            .and_then(|start| {
                                let bytes = view(
                                    m.paths.cast::<u8>().add(start),
                                    m.npaths as usize - start,
                                );
                                CStr::from_bytes_until_nul(bytes).ok()
                            })
                            .map(CStr::to_string_lossy)
                            .unwrap_or_default()
                    };
                    let ktx = is_ktx_file(
                        &path(*m.tex_contenttypeadr.add(i)),
                        &path(*m.tex_pathadr.add(i)),
                    );
                    let length = (width as usize)
                        .checked_mul(height as usize)
                        .and_then(|pixels| pixels.checked_mul(channels as usize));
                    let pixels = match (usize::try_from(offset), length) {
                        (Ok(start), Some(length))
                            if length > 0
                                && start
                                    .checked_add(length)
                                    .is_some_and(|end| end <= m.ntexdata as usize) =>
                        {
                            view(m.tex_data.add(start), length).into()
                        }
                        _ => Rc::from([]),
                    };
                    Texture {
                        name: name(*m.name_texadr.add(i)),
                        kind: TextureKind::from_code(*m.tex_type.add(i))
                            .unwrap_or(TextureKind::TwoDimensional),
                        color_space: TextureColorSpace::from_code(*m.tex_colorspace.add(i))
                            .unwrap_or(TextureColorSpace::Auto),
                        width,
                        height,
                        channels,
                        pixels,
                        ktx,
                    }
                })
                .collect();
            let geoms = (0..m.ngeom as usize)
                .map(|i| {
                    let shape = native_shape(*m.geom_type.add(i), *m.geom_dataid.add(i));
                    let size = Vector3::from(array(m.geom_size, i));
                    let material = index(*m.geom_matid.add(i));
                    Geom {
                        name: name(*m.name_geomadr.add(i)),
                        body: *m.geom_bodyid.add(i) as usize,
                        pose: quaternion_pose(array(m.geom_pos, i), array(m.geom_quat, i)),
                        shape,
                        size,
                        rgba: crate::scene::appearance(
                            array(m.geom_rgba, i),
                            material.and_then(|id| materials.get(id)),
                        ),
                        group: *m.geom_group.add(i) as u32,
                        material,
                        cast_shadow: *m.geom_castshadow.add(i),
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
                .map(|i| {
                    let material = index(*m.site_matid.add(i));
                    Site {
                        name: name(*m.name_siteadr.add(i)),
                        body: *m.site_bodyid.add(i) as usize,
                        pose: quaternion_pose(array(m.site_pos, i), array(m.site_quat, i)),
                        shape: native_shape(*m.site_type.add(i), *m.site_dataid.add(i)),
                        size: array(m.site_size, i).into(),
                        rgba: crate::scene::appearance(
                            array(m.site_rgba, i),
                            material.and_then(|id| materials.get(id)),
                        ),
                        group: *m.site_group.add(i) as u32,
                        material,
                    }
                })
                .collect();
            let cameras = (0..m.ncam as usize)
                .map(|i| Camera {
                    name: name(*m.name_camadr.add(i)),
                    body: *m.cam_bodyid.add(i) as usize,
                    pose: quaternion_pose(array(m.cam_pos, i), array(m.cam_quat, i)),
                    fovy: *m.cam_fovy.add(i),
                    orthographic: *m.cam_projection.add(i) != 0,
                    ipd: *m.cam_ipd.add(i),
                    resolution: array(m.cam_resolution, i),
                    output: *m.cam_output.add(i),
                    intrinsics: {
                        let [fx, fy, cx, cy] = array(m.cam_intrinsic, i);
                        crate::CameraIntrinsics {
                            sensor_size: array(m.cam_sensorsize, i),
                            focal_length: [fx, fy],
                            principal_point: [cx, cy],
                        }
                    },
                })
                .collect();
            let lights = (0..m.nlight as usize)
                .filter(|&i| *m.light_active.add(i))
                .map(|i| Light {
                    name: name(*m.name_lightadr.add(i)),
                    body: *m.light_bodyid.add(i) as usize,
                    position: array(m.light_pos, i).into(),
                    direction: array(m.light_dir, i).into(),
                    directional: *m.light_type.add(i) == LightKind::Directional as i32,
                    kind: LightKind::from_code(*m.light_type.add(i))
                        .expect("compiled MuJoCo light type"),
                    texture: index(*m.light_texid.add(i)),
                    cast_shadow: *m.light_castshadow.add(i),
                    ambient: array(m.light_ambient, i),
                    diffuse: array(m.light_diffuse, i),
                    specular: array(m.light_specular, i),
                    attenuation: array(m.light_attenuation, i),
                    cutoff: *m.light_cutoff.add(i),
                    softness: *m.light_softness.add(i),
                    exponent: *m.light_exponent.add(i),
                    intensity: *m.light_intensity.add(i),
                    range: *m.light_range.add(i),
                    bulb_radius: *m.light_bulbradius.add(i),
                })
                .collect();
            let body_mocap_ids: Rc<[Option<usize>]> = (0..m.nbody as usize)
                .map(|i| {
                    let weld = *m.body_weldid.add(i) as usize;
                    usize::try_from(*m.body_mocapid.add(weld)).ok()
                })
                .collect();
            let mut bodies: Vec<(String, bool)> = Vec::with_capacity(m.nbody as usize);
            for i in 0..m.nbody as usize {
                let parent = *m.body_parentid.add(i) as usize;
                let moves = body_mocap_ids[i].is_some()
                    || *m.body_dofnum.add(i) != 0
                    || i != 0 && bodies[parent].1;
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
                // mjVisual consists of contiguous 32-bit fields in the checked native ABI.
                visual: crate::VisualSettings::decode(
                    std::slice::from_raw_parts(
                        std::ptr::from_ref(&m.vis).cast(),
                        std::mem::size_of_val(&m.vis),
                    ),
                    u32::from_ne_bytes,
                ),
                statistics: crate::SceneStatistics {
                    mean_inertia: m.stat.meaninertia,
                    mean_mass: m.stat.meanmass,
                    mean_size: m.stat.meansize,
                    extent: m.stat.extent,
                    center: m.stat.center,
                },
                geoms,
                flexes: (0..m.nflex as usize)
                    .map(|i| {
                        let first = *m.flex_vertadr.add(i) as usize;
                        let count = *m.flex_vertnum.add(i) as usize;
                        let edge_start = *m.flex_edgeadr.add(i) as usize;
                        let edge_count = *m.flex_edgenum.add(i) as usize;
                        let dimension = *m.flex_dim.add(i) as u32;
                        let triangles = match dimension {
                            2 => (
                                m.flex_elem,
                                *m.flex_elemdataadr.add(i),
                                *m.flex_elemnum.add(i),
                            ),
                            3 => (
                                m.flex_shell,
                                *m.flex_shelldataadr.add(i),
                                *m.flex_shellnum.add(i),
                            ),
                            _ => (m.flex_elem, 0, 0),
                        };
                        let (indices, offset, count_triangles) = triangles;
                        let triangles: Vec<_> = (0..count_triangles as usize)
                            .map(|triangle| {
                                array::<_, 3>(indices.add(offset as usize), triangle)
                                    .map(|vertex| vertex as usize)
                            })
                            .collect();
                        let triangle_texcoords = if let Ok(start) =
                            usize::try_from(*m.flex_texcoordadr.add(i))
                        {
                            let addresses = view(m.flex_texcoordadr, m.nflex as usize);
                            let end = addresses[i + 1..]
                                .iter()
                                .find_map(|&address| usize::try_from(address).ok())
                                .unwrap_or(m.nflextexcoord as usize);
                            let coords =
                                view(m.flex_texcoord.cast::<[f32; 2]>(), m.nflextexcoord as usize);
                            let corner_indices = if dimension == 2 {
                                view(
                                    m.flex_elemtexcoord.add(offset as usize),
                                    triangles.len() * 3,
                                )
                            } else {
                                &[]
                            };
                            crate::scene::flex_triangle_texcoords(
                                dimension,
                                &triangles,
                                coords.get(start..end).unwrap_or_default(),
                                corner_indices,
                            )
                        } else {
                            Vec::new()
                        };
                        let first_element = *m.flex_elemadr.add(i) as usize;
                        let material = index(*m.flex_matid.add(first_element));
                        crate::Flex {
                            name: name(*m.name_flexadr.add(i)),
                            dimension,
                            vertices: first..first + count,
                            edges: (edge_start..edge_start + edge_count)
                                .map(|edge| {
                                    array::<_, 2>(m.flex_edge, edge).map(|vertex| vertex as usize)
                                })
                                .collect(),
                            triangles,
                            triangle_texcoords,
                            radius: *m.flex_radius.add(i),
                            rgba: crate::scene::appearance(
                                array(m.flex_rgba, i),
                                material.map(|id| &materials[id]),
                            ),
                            group: *m.flex_group.add(i) as u32,
                            material,
                        }
                    })
                    .collect(),
                skins: (0..m.nskin as usize)
                    .map(|i| {
                        let range = |address: *const i32, number: *const i32, row| {
                            let start = *address.add(row) as usize;
                            start..start + *number.add(row) as usize
                        };
                        let vertices = range(m.skin_vertadr, m.skin_vertnum, i);
                        let texcoords = if let Some(start) = index(*m.skin_texcoordadr.add(i)) {
                            (start..start + vertices.len())
                                .map(|id| array(m.skin_texcoord, id))
                                .collect()
                        } else {
                            Vec::new()
                        };
                        let bones = range(m.skin_boneadr, m.skin_bonenum, i)
                            .map(|id| crate::SkinBone {
                                body: *m.skin_bonebodyid.add(id) as usize,
                                bind_position: array(m.skin_bonebindpos, id),
                                bind_quaternion: array(m.skin_bonebindquat, id),
                                weights: range(m.skin_bonevertadr, m.skin_bonevertnum, id)
                                    .map(|row| {
                                        (
                                            *m.skin_bonevertid.add(row) as usize,
                                            *m.skin_bonevertweight.add(row),
                                        )
                                    })
                                    .collect(),
                            })
                            .collect();
                        crate::Skin {
                            name: name(*m.name_skinadr.add(i)),
                            vertices: vertices.map(|id| array(m.skin_vert, id)).collect(),
                            triangles: range(m.skin_faceadr, m.skin_facenum, i)
                                .map(|id| array(m.skin_face, id).map(|vertex| vertex as usize))
                                .collect(),
                            texcoords,
                            bones,
                            group: (*m.skin_group.add(i)).clamp(0, 5) as u32,
                            rgba: array(m.skin_rgba, i),
                            material: index(*m.skin_matid.add(i)),
                            inflate: *m.skin_inflate.add(i),
                        }
                    })
                    .collect(),
                meshes: Rc::new(meshes),
                textures,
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
                    .map(|id| {
                        let material = index(*m.tendon_matid.add(id));
                        crate::TendonInfo {
                            name: name(*m.name_tendonadr.add(id)),
                            width: *m.tendon_width.add(id),
                            rgba: crate::scene::appearance(
                                array(m.tendon_rgba, id),
                                material.and_then(|id| materials.get(id)),
                            ),
                            material,
                            group: *m.tendon_group.add(id) as u32,
                        }
                    })
                    .collect(),
                materials,
                cameras,
                lights,
                bodies,
                body_mocap_ids,
                joints,
                actuator_names: (0..m.nactuator as usize)
                    .map(|i| name(*m.name_actuatoradr.add(i)))
                    .collect(),
                actuator_controls: (0..m.nactuator as usize)
                    .map(|i| {
                        let start = *m.actuator_ctrladr.add(i) as usize;
                        let count = *m.actuator_ctrlnum.add(i) as usize;
                        (start..start + count, *m.actuator_ctrlspec.add(i))
                    })
                    .collect(),
                actuator_outputs: (0..m.nactuator as usize)
                    .map(|i| {
                        let start = *m.actuator_outadr.add(i) as usize;
                        let count = *m.actuator_outnum.add(i) as usize;
                        start..start + count
                    })
                    .collect(),
                equality_names: (0..m.neq as usize)
                    .map(|i| name(*m.name_eqadr.add(i)))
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
                custom: crate::custom::CustomData {
                    text: (0..m.ntext as usize)
                        .map(|i| {
                            let data = CStr::from_ptr(m.text_data.add(*m.text_adr.add(i) as usize));
                            (
                                name(*m.name_textadr.add(i)),
                                data.to_string_lossy().into_owned(),
                            )
                        })
                        .collect(),
                    numeric: (0..m.nnumeric as usize)
                        .map(|i| {
                            let values = std::slice::from_raw_parts(
                                m.numeric_data.add(*m.numeric_adr.add(i) as usize),
                                *m.numeric_size.add(i) as usize,
                            );
                            (name(*m.name_numericadr.add(i)), values.to_vec())
                        })
                        .collect(),
                    tuples: (0..m.ntuple as usize)
                        .map(|i| {
                            let start = *m.tuple_adr.add(i) as usize;
                            let elements = (start..start + *m.tuple_size.add(i) as usize)
                                .map(|index| crate::TupleElement {
                                    object_type: crate::ObjectType::from_code(
                                        *m.tuple_objtype.add(index),
                                    )
                                    .expect("validated MuJoCo tuple type"),
                                    object_id: *m.tuple_objid.add(index),
                                    parameter: *m.tuple_objprm.add(index),
                                })
                                .collect();
                            (name(*m.name_tupleadr.add(i)), elements)
                        })
                        .collect(),
                },
                user_data: ObjectUserData(UserKind::ALL.map(|kind| {
                    let (count, width, pointer) = match kind {
                        UserKind::Body => (m.nbody, m.nuser_body, m.body_user),
                        UserKind::Joint => (m.njnt, m.nuser_jnt, m.jnt_user),
                        UserKind::Geom => (m.ngeom, m.nuser_geom, m.geom_user),
                        UserKind::Site => (m.nsite, m.nuser_site, m.site_user),
                        UserKind::Camera => (m.ncam, m.nuser_cam, m.cam_user),
                        UserKind::Tendon => (m.ntendon, m.nuser_tendon, m.tendon_user),
                        UserKind::Actuator => (m.nactuator, m.nuser_actuator, m.actuator_user),
                        UserKind::Sensor => (m.nsensor, m.nuser_sensor, m.sensor_user),
                    };
                    let (count, width) = (count as usize, width as usize);
                    let size = count * width;
                    let values = if size == 0 {
                        Vec::new()
                    } else {
                        std::slice::from_raw_parts(pointer, size).to_vec()
                    };
                    UserRows {
                        count,
                        width,
                        values,
                    }
                })),
            }
        }
    }
    /// Serialize with by-reference assets embedded, using the official MJB format.
    pub fn to_hermetic_mjb(&self) -> Result<Vec<u8>, String> {
        let mut error = [0; 1024];
        let ptr = callbacks::shared(|| unsafe {
            (self.library.embed_assets)(self.ptr.as_ptr(), error.as_mut_ptr(), error.len() as c_int)
        });
        let embedded = Self {
            library: self.library.clone(),
            ptr: NonNull::new(ptr).ok_or_else(|| error_message(&mut error))?,
        };
        embedded.save_mjb()
    }

    fn save_mjb(&self) -> Result<Vec<u8>, String> {
        let size = unsafe { (self.library.model_size)(self.ptr.as_ptr()) };
        let len = usize::try_from(size).map_err(|_| "Invalid MJB size")?;
        let mut bytes = vec![0; len];
        unsafe {
            (self.library.save_model)(self.ptr.as_ptr(), null(), bytes.as_mut_ptr().cast(), size);
        }
        Ok(bytes)
    }

    pub fn make_data(self: &Rc<Self>) -> Result<Data, String> {
        let ptr = NonNull::new(callbacks::shared(|| unsafe {
            (self.library.make_data)(self.ptr.as_ptr())
        }))
        .ok_or("mj_makeData failed")?;
        let mut data = Data {
            model: self.clone(),
            ptr,
            body_poses: Vec::new(),
            geom_poses: Vec::new(),
            site_poses: Vec::new(),
            flex_positions: Vec::new(),
            camera_poses: Vec::new(),
            light_poses: Vec::new(),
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
    pub(crate) flex_positions: Vec<Vector3<f64>>,
    pub(crate) camera_poses: Vec<Pose>,
    pub(crate) light_poses: Vec<(Vector3<f64>, Vector3<f64>)>,
    tendon_paths: Vec<Vec<crate::TendonPoint>>,
}

impl Data {
    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn reference_skin_vertices(&self) -> Vec<crate::SkinVertex> {
        // Only the prefixes of mjvScene and mjvOption through the skin fields
        // are used by mjv_updateActiveSkin in the checked 4.0.1 ABI.
        #[repr(C)]
        struct SkinScene {
            maxgeom: c_int,
            ngeom: c_int,
            geoms: *mut c_void,
            geomorder: *mut c_int,
            nflex: c_int,
            flex_arrays: [*mut c_void; 12],
            flex_flags: [u8; 4],
            nskin: c_int,
            skin_indices: [*mut c_int; 3],
            positions: *mut f32,
            normals: *mut f32,
        }
        #[repr(C)]
        struct SkinOptions {
            label: c_int,
            frame: c_int,
            groups_before_skin: [[u8; 6]; 6],
            skingroup: [u8; 6],
        }
        type Update =
            unsafe extern "C" fn(*const mjModel, *const mjData, *mut SkinScene, *const SkinOptions);
        let m = self.model.raw();
        let mut positions = vec![[0_f32; 3]; m.nskinvert as usize];
        let mut normals = positions.clone();
        let mut scene = SkinScene {
            maxgeom: 0,
            ngeom: 0,
            geoms: null_mut(),
            geomorder: null_mut(),
            nflex: 0,
            flex_arrays: [null_mut(); 12],
            flex_flags: [0; 4],
            nskin: m.nskin as c_int,
            skin_indices: [null_mut(); 3],
            positions: positions.as_mut_ptr().cast(),
            normals: normals.as_mut_ptr().cast(),
        };
        let options = SkinOptions {
            label: 0,
            frame: 0,
            groups_before_skin: [[0; 6]; 6],
            skingroup: [1; 6],
        };
        unsafe {
            let update = self
                .model
                .library
                ._library
                .get::<Update>(b"mjv_updateActiveSkin")
                .unwrap();
            update(m, self.raw(), &mut scene, &options);
        }
        positions
            .into_iter()
            .zip(normals)
            .map(|(position, normal)| crate::SkinVertex { position, normal })
            .collect()
    }

    pub(crate) fn flex_boxes(&self, id: usize) -> Vec<Option<crate::FlexBox>> {
        let model = self.model.raw();
        if id >= model.nflex as usize {
            return Vec::new();
        }
        unsafe {
            let lib = &self.model.library;
            if (lib.rod_box_size)(model, id as c_int, std::ptr::null_mut()) == 0 {
                return Vec::new();
            }
            (0..*model.flex_elemnum.add(id))
                .map(|element| {
                    let (mut position, mut rotation, mut half_size) = ([0.; 3], [0.; 9], [0.; 3]);
                    let valid = (lib.rod_box_element)(
                        model,
                        self.ptr.as_ptr(),
                        id as c_int,
                        element,
                        position.as_mut_ptr(),
                        rotation.as_mut_ptr(),
                        half_size.as_mut_ptr(),
                    );
                    (valid != 0).then(|| crate::FlexBox {
                        pose: Pose::from_parts(
                            Translation3::from(position),
                            UnitQuaternion::from_matrix(&Matrix3::from_row_slice(&rotation)),
                        ),
                        half_size: half_size.into(),
                    })
                })
                .collect()
        }
    }

    fn raw(&self) -> &mjData {
        unsafe { self.ptr.as_ref() }
    }

    pub(crate) fn contact_records(&self) -> Vec<crate::view::ContactRecord> {
        let d = self.raw();
        let count = usize::try_from(d.ncon).unwrap_or(0);
        unsafe { view(d.contact, count) }
            .iter()
            .filter_map(|contact| {
                Some(crate::view::ContactRecord {
                    geoms: [
                        usize::try_from(contact.geom[0]).ok()?,
                        usize::try_from(contact.geom[1]).ok()?,
                    ],
                    dist: contact.dist,
                    exclude: contact.exclude != 0,
                })
            })
            .collect()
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
            if self.model.raw().nflex != 0 {
                (self.model.library.flex)(self.model.ptr.as_ptr(), self.ptr.as_ptr());
            }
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
            self.flex_positions.clear();
            self.flex_positions.extend(
                (0..m.nflexvert as usize).map(|i| Vector3::from(array(d.flexvert_xpos, i))),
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
            self.light_poses.clear();
            self.light_poses.extend(
                (0..m.nlight as usize)
                    .filter(|&i| *m.light_active.add(i))
                    .map(|i| (array(d.light_xpos, i).into(), array(d.light_xdir, i).into())),
            );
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

    pub(crate) fn tendon_limit_impedance(&self, id: usize) -> Option<f64> {
        let id = c_int::try_from(id).ok()?;
        let data = self.raw();
        let first = (data.ne + data.nf) as usize;
        let end = first + data.nl as usize;
        (first..end).rev().find_map(|row| unsafe {
            (*data.efc_type.add(row) == LIMIT_TENDON_CONSTRAINT && *data.efc_id.add(row) == id)
                .then(|| *data.efc_KBIP.add(4 * row + 2))
        })
    }

    pub(crate) fn tendon_catenary(&self, id: usize, points: u16) -> Option<Vec<Vector3<f64>>> {
        let [
            crate::TendonPoint::Site(start),
            crate::TendonPoint::Site(end),
        ] = self.tendon_path(id)?
        else {
            return None;
        };
        let model = self.model.raw();
        if unsafe { *model.tendon_num.add(id) } != 2 || points < 3 {
            return None;
        }
        let mut length = 0.;
        let hanging = unsafe {
            (self.model.library.is_catenary)(model, self.raw(), id as c_int, &mut length)
        };
        if hanging == 0 {
            return None;
        }
        if (end - start).norm() >= length {
            return Some(vec![*start, *end]);
        }
        let mut output = vec![[0.; 3]; points as usize];
        let count = unsafe {
            (self.model.library.catenary)(
                start.as_ptr(),
                end.as_ptr(),
                model.opt.gravity.as_ptr(),
                length,
                output.as_mut_ptr().cast::<f64>(),
                c_int::from(points),
            )
        };
        let count = usize::try_from(count).ok()?;
        Some(
            output
                .get(..count)?
                .iter()
                .copied()
                .map(Vector3::from)
                .collect(),
        )
    }

    fn advance_with_drag(
        &mut self,
        drag: Drag,
        function: Advance,
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<(), String> {
        self.kinematics();
        let Some(pose) = self.body_poses.get(drag.body) else {
            return self.advance(function, callbacks, None);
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
        let mut forces = callbacks::DragForce {
            applied: self.state(State::AppliedForce),
            offset: vec![0.; nv],
        };
        unsafe {
            (self.model.library.apply_force)(
                self.model.raw(),
                self.ptr.as_ptr(),
                force.as_ptr(),
                null(),
                point.as_ptr(),
                drag.body as c_int,
                forces.offset.as_mut_ptr(),
            );
            forces.apply(view_mut(self.raw().qfrc_applied, nv));
        }
        let result = self.advance(function, callbacks, Some(&mut forces));
        unsafe { view_mut(self.raw().qfrc_applied, nv).copy_from_slice(&forces.applied) };
        result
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
    #[cfg(not(feature = "rust-engine"))]
    pub(crate) fn applied_body_wrenches(&self) -> &[[f64; 6]] {
        unsafe {
            view(
                self.raw().xfrc_applied.cast(),
                self.model.raw().nbody as usize,
            )
        }
    }
    #[cfg(not(feature = "rust-engine"))]
    pub(crate) fn applied_body_wrenches_mut(&mut self) -> &mut [[f64; 6]] {
        unsafe {
            view_mut(
                self.raw().xfrc_applied.cast(),
                self.model.raw().nbody as usize,
            )
        }
    }
    pub(crate) fn mocap_pos(&self) -> &[f64] {
        unsafe { view(self.raw().mocap_pos, 3 * self.model.raw().nmocap as usize) }
    }
    pub(crate) fn mocap_pos_mut(&mut self) -> &mut [f64] {
        unsafe { view_mut(self.raw().mocap_pos, 3 * self.model.raw().nmocap as usize) }
    }
    pub(crate) fn mocap_quat(&self) -> &[f64] {
        unsafe { view(self.raw().mocap_quat, 4 * self.model.raw().nmocap as usize) }
    }
    pub(crate) fn mocap_quat_mut(&mut self) -> &mut [f64] {
        unsafe { view_mut(self.raw().mocap_quat, 4 * self.model.raw().nmocap as usize) }
    }

    pub(crate) fn qacc(&self) -> &[f64] {
        unsafe { view(self.raw().qacc, self.model.raw().nv as usize) }
    }
    #[cfg(any(not(feature = "rust-engine"), test))]
    pub(crate) fn apply_force_torque(
        &self,
        body: usize,
        force: Vector3<f64>,
        torque: Vector3<f64>,
        point: Vector3<f64>,
        target: &mut [f64],
    ) {
        unsafe {
            (self.model.library.apply_force)(
                self.model.raw(),
                self.ptr.as_ptr(),
                force.as_ptr(),
                torque.as_ptr(),
                point.as_ptr(),
                body as c_int,
                target.as_mut_ptr(),
            );
        }
    }
    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn contact_count(&self) -> usize {
        self.raw().ncon as usize
    }
    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn contact_positions(&self) -> impl Iterator<Item = [f64; 3]> + '_ {
        unsafe { view(self.raw().contact, self.contact_count()) }
            .iter()
            .map(|contact| contact.pos)
    }
    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn awake_tree_count(&self) -> usize {
        self.raw().ntree_awake as usize
    }
    pub(crate) fn actuator_force(&self) -> &[f64] {
        unsafe { view(self.raw().actuator_force, self.model.raw().nout as usize) }
    }
    pub(crate) fn sensordata(&self) -> &[f64] {
        unsafe { view(self.raw().sensordata, self.model.raw().nsensordata as usize) }
    }
    pub(crate) fn energy(&self) -> [f64; 2] {
        self.raw().energy
    }
    pub(crate) fn solver_fwdinv(&self) -> [f64; 2] {
        self.raw().solver_fwdinv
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

    #[cfg(test)]
    pub fn step(&mut self) {
        self.step_with_user_sensors(None)
            .expect("native step without a callback");
    }

    #[cfg(test)]
    pub(crate) fn step_with_user_sensors(
        &mut self,
        callback: Option<&mut UserSensorCallback>,
    ) -> Result<(), String> {
        self.step_with_callbacks(&mut EvaluationCallbacks {
            sensor: callback,
            ..Default::default()
        })
    }

    #[cfg(test)]
    pub(crate) fn step_with_callbacks(
        &mut self,
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<(), String> {
        self.step_with_drag(None, callbacks)
    }

    pub(crate) fn step_with_drag(
        &mut self,
        drag: Option<Drag>,
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<(), String> {
        let step = self.model.library.step;
        if let Some(drag) = drag {
            self.advance_with_drag(drag, step, callbacks)?;
        } else {
            self.advance(step, callbacks, None)?;
        }
        self.kinematics();
        Ok(())
    }

    #[cfg(test)]
    pub fn forward(&mut self) {
        self.forward_with_user_sensors(None)
            .expect("native forward without a callback");
    }

    #[cfg(test)]
    pub(crate) fn forward_with_user_sensors(
        &mut self,
        callback: Option<&mut UserSensorCallback>,
    ) -> Result<(), String> {
        self.forward_with_callbacks(&mut EvaluationCallbacks {
            sensor: callback,
            ..Default::default()
        })
    }

    #[cfg(test)]
    pub(crate) fn forward_with_callbacks(
        &mut self,
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<(), String> {
        self.forward_with_drag(None, callbacks)
    }

    pub(crate) fn forward_with_drag(
        &mut self,
        drag: Option<Drag>,
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<(), String> {
        let forward = self.model.library.forward;
        if let Some(drag) = drag {
            self.advance_with_drag(drag, forward, callbacks)?;
        } else {
            self.advance(forward, callbacks, None)?;
        }
        self.refresh_poses();
        Ok(())
    }

    fn advance(
        &self,
        function: Advance,
        callbacks: &mut EvaluationCallbacks<'_>,
        drag: Option<&mut callbacks::DragForce>,
    ) -> Result<(), String> {
        callbacks::advance(
            &self.model.library,
            function,
            self.model.ptr.as_ptr(),
            self.ptr.as_ptr(),
            callbacks,
            drag,
        )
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
    pub fn state_size(&self, signature: impl Into<StateMask>) -> usize {
        let signature = signature.into().bits() as c_int;
        unsafe { (self.model.library.size)(self.model.ptr.as_ptr(), signature) as usize }
    }

    pub fn state(&self, signature: impl Into<StateMask>) -> Vec<f64> {
        let signature = signature.into();
        let mut output = vec![0.; self.state_size(signature)];
        unsafe {
            (self.model.library.get)(
                self.model.ptr.as_ptr(),
                self.ptr.as_ptr(),
                output.as_mut_ptr(),
                signature.bits() as c_int,
            );
        }
        output
    }

    pub fn set_state(
        &mut self,
        signature: impl Into<StateMask>,
        values: &[f64],
    ) -> Result<(), String> {
        let signature = signature.into();
        crate::simulation::validate_state_mask(
            signature,
            self.state_size(signature),
            values,
            |component| self.state_size(component),
            |history| self.validate_history_state(history),
        )?;
        unsafe {
            (self.model.library.set)(
                self.model.ptr.as_ptr(),
                self.ptr.as_ptr(),
                values.as_ptr(),
                signature.bits() as c_int,
            );
        }
        Ok(())
    }

    fn validate_history_state(&self, values: &[f64]) -> Result<(), String> {
        let m = self.model.raw();
        let groups = [
            (m.nactuator, m.actuator_history, m.actuator_historyadr),
            (m.nsensor, m.sensor_history, m.sensor_historyadr),
        ];
        for (count, history, addresses) in groups {
            for i in 0..count as usize {
                let samples = unsafe { *history.add(2 * i) };
                if samples > 0 {
                    let address = unsafe { *addresses.add(i) };
                    let cursor = usize::try_from(address)
                        .ok()
                        .and_then(|address| values.get(address + 1))
                        .ok_or("Invalid MuJoCo history buffer address")?;
                    crate::simulation::validate_history_cursor(*cursor, samples as usize)?;
                }
            }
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

#[cfg(all(test, feature = "rust-engine"))]
mod attachment_option_tests {
    use super::*;

    #[test]
    fn sdf_options_survive_mjcf_urdf_and_hermetic_mjb_transfer() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let robot = r#"<robot name="robot">
            <mujoco><option sdf_initpoints="72" sdf_iterations="0"/></mujoco>
            <link name="world"/>
            <link name="base"><collision><geometry><sphere radius=".1"/></geometry></collision></link>
            <joint name="base_joint" type="floating"><parent link="world"/><child link="base"/></joint>
        </robot>"#;
        let assets = crate::Assets::from([("robot.urdf".into(), robot.as_bytes().to_vec())]);
        let options = |model: &Model| {
            let opt = &model.raw().opt;
            [opt.sdf_initpoints, opt.sdf_iterations]
        };
        for (entry, source, expected) in [
            ("default.xml", "<mujoco/>", [40, 10]),
            (
                "model.xml",
                r#"<mujoco><option sdf_initpoints="53" sdf_iterations="-1"/></mujoco>"#,
                [53, -1],
            ),
            ("standalone.urdf", robot, [72, 0]),
            (
                "attached.xml",
                r#"<mujoco>
                    <compiler conflict="merge"/>
                    <option sdf_initpoints="60" sdf_iterations="12"/>
                    <asset><model file="robot.urdf"/></asset>
                    <worldbody><attach model="robot" prefix="payload/"/></worldbody>
                </mujoco>"#,
                [72, 12],
            ),
        ] {
            let native = library
                .load_bundle(entry, source.as_bytes(), &assets)
                .unwrap();
            assert_eq!(options(&native), expected, "{entry}");
            let rust = crate::Model::from_bytes(entry, source.as_bytes(), &assets).unwrap();
            let imported = crate::Model::from_bytes(
                "transport.mjb",
                &native.to_hermetic_mjb().unwrap(),
                &crate::Assets::new(),
            )
            .unwrap();
            for model in [rust, imported] {
                let decoded = library.load_mjb(&model.to_hermetic_mjb().unwrap()).unwrap();
                assert_eq!(options(&decoded), expected, "{entry}");
            }
        }
    }

    #[test]
    fn camera_intrinsics_frusta_and_sensors_match_native_mujoco() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        #[repr(C)]
        struct VisualCamera {
            kind: c_int,
            fixed_id: c_int,
            track_id: c_int,
            look_at: [f64; 3],
            distance: f64,
            azimuth: f64,
            elevation: f64,
            orthographic: c_int,
        }
        type CameraFrustum =
            unsafe extern "C" fn(*mut f32, *mut f32, *mut f32, *const mjModel, *const VisualCamera);

        let xml = r#"<mujoco>
            <visual><map znear=".025" zfar="75"/></visual>
            <statistic extent="7.5"/>
            <default><camera fovy="48" resolution="640 480"/></default>
            <worldbody>
                <frame scale="2.5" pos=".1 .2 .3" euler="3 7 11">
                    <camera name="physical" sensorsize=".036 .024" focal=".03 .025"
                        principal=".004 -.003" ipd=".057" output="rgb depth distance normal segmentation"/>
                </frame>
                <camera name="pixel" sensorsize=".036 .024" resolution="800 600"
                    focal=".05 .023" focalpixel="725 0" principal=".001 .007" principalpixel="0 -100"
                    pos="-.17 .37 .23" euler="7 -5 13" output="distance segmentation"/>
                <camera name="perspective"/>
                <camera name="ortho" projection="orthographic" fovy="4"/>
                <body pos=".3 .2 -1.7">
                    <joint type="slide" axis=".6 .1 .5" damping=".04"/>
                    <geom size=".05" mass="1"/>
                    <site name="point" pos=".1 -.03 .2"/>
                </body>
            </worldbody>
            <sensor>
                <camprojection name="physical_px" site="point" camera="physical"/>
                <camprojection name="pixel_px" site="point" camera="pixel"/>
                <camprojection name="perspective_px" site="point" camera="perspective"/>
                <camprojection name="ortho_px" site="point" camera="ortho"/>
            </sensor>
        </mujoco>"#;
        let assets = crate::Assets::new();
        let library = Library::open_installed().unwrap();
        let frustum =
            unsafe { library._library.get::<CameraFrustum>(b"mjv_cameraFrustum") }.unwrap();
        let reference = library
            .load_bundle("camera.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = crate::Model::from_xml(xml, &assets).unwrap();
        let native_to_rust =
            crate::Model::from_bytes("camera.mjb", &reference.to_hermetic_mjb().unwrap(), &assets)
                .unwrap();
        let rust_to_native = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
        let exported = rust_to_native.scene();
        let expected = reference.scene();
        for cameras in [rust.cameras(), native_to_rust.cameras(), &exported.cameras] {
            assert_eq!(cameras.len(), expected.cameras.len());
            for (id, (actual, expected)) in cameras.iter().zip(&expected.cameras).enumerate() {
                assert_eq!(actual.name, expected.name);
                assert_eq!(actual.intrinsics, expected.intrinsics, "{}", actual.name);
                assert_eq!(actual.resolution, expected.resolution);
                assert_eq!(actual.output, expected.output);
                assert_eq!(actual.orthographic, expected.orthographic);
                assert!(
                    (actual.fovy - expected.fovy).abs() < 1e-5,
                    "{}: {} vs {}",
                    actual.name,
                    actual.fovy,
                    expected.fovy
                );
                assert!((actual.ipd - expected.ipd).abs() < 1e-14);
                assert!(
                    (actual.pose.to_homogeneous() - expected.pose.to_homogeneous()).norm() < 1e-14
                );

                let mut vertical = [0.; 2];
                let mut horizontal = [0.; 2];
                let mut clip = [0.; 2];
                let camera = VisualCamera {
                    kind: 2,
                    fixed_id: id as c_int,
                    track_id: -1,
                    look_at: [0.; 3],
                    distance: 0.,
                    azimuth: 0.,
                    elevation: 0.,
                    orthographic: 0,
                };
                unsafe {
                    frustum(
                        vertical.as_mut_ptr(),
                        horizontal.as_mut_ptr(),
                        clip.as_mut_ptr(),
                        reference.raw(),
                        &camera,
                    );
                }
                let [top, bottom] = vertical.map(f64::from);
                let [near, far] = clip.map(f64::from);
                for aspect in [1., 16. / 9.] {
                    let [left, right] = if horizontal == [0.; 2] {
                        [-(top + bottom) * aspect / 2., (top + bottom) * aspect / 2.]
                    } else {
                        [-f64::from(horizontal[0]), f64::from(horizontal[1])]
                    };
                    let projection = actual.projection(
                        aspect,
                        f64::from(rust.visual().map.znear) * rust.statistics().extent,
                        f64::from(rust.visual().map.zfar) * rust.statistics().extent,
                    );
                    for ([x, y, z], expected) in [
                        ([left, -bottom, -near], [-1., -1., -1.]),
                        ([right, top, -near], [1., 1., -1.]),
                    ] {
                        let point = projection * nalgebra::Vector4::new(x, y, z, 1.);
                        for (actual, expected) in (point.xyz() / point.w).iter().zip(expected) {
                            assert!((actual - expected).abs() < 3e-7);
                        }
                    }
                    let point = projection * nalgebra::Vector4::new(0., 0., -far, 1.);
                    assert!((point.z / point.w - 1.).abs() < 1e-12);
                }
            }
        }
        let mut baseline = reference.make_data().unwrap();
        let mut exported = rust_to_native.make_data().unwrap();
        let mut source = rust.make_data().unwrap();
        let mut imported = native_to_rust.make_data().unwrap();
        for _ in 0..10 {
            baseline.forward();
            exported.forward();
            source.forward().unwrap();
            imported.forward().unwrap();
            assert_eq!(baseline.sensordata().len(), 8);
            for actual in [
                source.sensordata(),
                imported.sensordata(),
                exported.sensordata(),
            ] {
                assert_eq!(actual.len(), baseline.sensordata().len());
                for (actual, expected) in actual.iter().zip(baseline.sensordata()) {
                    assert!((actual - expected).abs() < 1e-9, "{actual} vs {expected}");
                }
            }
            baseline.step();
            exported.step();
            source.step().unwrap();
            imported.step().unwrap();
        }
    }

    #[test]
    fn invalid_camera_calibration_matches_native_mujoco() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let assets = crate::Assets::new();
        let library = Library::open_installed().unwrap();
        for attributes in [
            r#"fovy="30" sensorsize=".03 .02""#,
            r#"focalpixel="100 200""#,
            r#"sensorsize=".03 .02" resolution="0 10""#,
            r#"output="depth depth""#,
            r#"fovy="180" projection="orthographic""#,
        ] {
            let xml = format!("<mujoco><worldbody><camera {attributes}/></worldbody></mujoco>");
            assert!(
                library
                    .load_bundle("camera.xml", xml.as_bytes(), &assets)
                    .is_err()
            );
            assert!(crate::Model::from_xml(&xml, &assets).is_err());
        }
    }

    #[test]
    fn visual_settings_and_statistics_roundtrip_against_native_mujoco() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let body = r#"<worldbody>
            <geom type="plane" size="2 1 .1"/>
            <body name="link" pos=".3 -.8 1.2" euler="12 7 3">
                <joint pos=".02 .01 -.03" armature=".02"/>
                <geom type="box" pos=".2 .03 .1" size=".09 .06 .07" mass="1.2"/>
                <body name="tip" pos=".45 -.1 .2">
                    <joint type="slide" pos="0 .05 .01"/><geom size=".05" mass=".6"/>
                    <site pos=".4 .3 .8"/>
                </body>
            </body>
        </worldbody>"#;
        let authored = r#"<visual>
            <global cameraid="0" orthographic="true" fovy="3.1" ipd=".055" elevation="-27"
                azimuth="103" offwidth="800" offheight="600" ellipsoidinertia="true" bvactive="true"/>
            <quality shadowsize="512" offsamples="2" numslices="11" numstacks="10" numquads="9"/>
            <headlight ambient=".2 .3 .4" diffuse=".7 .1 .3" specular=".2 .9 .7" active="1"/>
            <map znear=".025" zfar="34" shadowclip="1.3" torque=".15" fogstart="6"/>
            <scale contactwidth=".11" slidercrank=".24" frustum="5"/>
            <rgba fog=".2 .25 .3 1" bvactive=".21 .44 .23 .8" rangefinder=".4 .2 .6 1"/>
        </visual>
        <visual><global realtime=".8" fovy="4.1"/><map fogend="21"/></visual>
        <statistic extent="7.5" center="1 2.3 3.9" meansize=".8" meanmass="1.1" meaninertia=".11"/>"#;
        let assets = crate::Assets::new();
        let library = Library::open_installed().unwrap();
        for visual in ["", authored] {
            let xml = format!("<mujoco>{visual}{body}</mujoco>");
            let native = library
                .load_bundle("scene.xml", xml.as_bytes(), &assets)
                .unwrap();
            let source = crate::Model::from_xml(&xml, &assets).unwrap();
            let bytes = source.to_hermetic_mjb().unwrap();
            let exported = library.load_mjb(&bytes).unwrap();
            let reloaded = crate::Model::from_bytes("scene.mjb", &bytes, &assets).unwrap();
            let native_bytes = native.to_hermetic_mjb().unwrap();
            let imported = crate::Model::from_bytes("native.mjb", &native_bytes, &assets).unwrap();
            let scene = native.scene();
            let encoded_scene = exported.scene();
            for settings in [
                &encoded_scene.visual,
                source.visual(),
                reloaded.visual(),
                imported.visual(),
            ] {
                assert_eq!(settings, &scene.visual);
            }
            for stats in [
                &encoded_scene.statistics,
                source.statistics(),
                reloaded.statistics(),
                imported.statistics(),
            ] {
                let expected = scene.statistics;
                for (actual, expected) in [
                    (stats.extent, expected.extent),
                    (stats.mean_size, expected.mean_size),
                    (stats.mean_mass, expected.mean_mass),
                    (stats.mean_inertia, expected.mean_inertia),
                ]
                .into_iter()
                .chain(stats.center.into_iter().zip(expected.center))
                {
                    assert!((actual - expected).abs() < 1e-12, "{actual} vs {expected}");
                }
            }
        }
    }

    #[test]
    fn visual_attachment_conflicts_match_native_mujoco() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let child = br#"<mujoco model="module">
            <visual><global realtime=".4" fovy="77"/><map znear=".04" zfar="73"/>
                <headlight active="false"/></visual>
            <statistic extent="17"/>
            <worldbody><geom size=".1"/></worldbody>
        </mujoco>"#;
        let assets = crate::Assets::from([("module.xml".into(), child.to_vec())]);
        let library = Library::open_installed().unwrap();
        for (policy, fields, succeeds) in [
            (
                "merge",
                r#"<global realtime=".8" fovy="42"/><map znear=".06" zfar="56"/>"#,
                true,
            ),
            (
                "warning",
                r#"<global realtime=".8" fovy="42"/><map znear=".06" zfar="56"/>"#,
                true,
            ),
            ("error", r#"<global fovy="42"/><map znear="4e-2"/>"#, true),
            ("error", r#"<map znear="0.01"/>"#, false),
        ] {
            let xml = format!(
                r#"<mujoco><compiler conflict="{policy}"/><visual>{fields}</visual>
                    <asset><model file="module.xml"/></asset>
                    <worldbody><attach model="module" prefix="child/"/></worldbody>
                </mujoco>"#
            );
            let native = library.load_bundle("scene.xml", xml.as_bytes(), &assets);
            let rust = crate::Model::from_xml(&xml, &assets);
            if succeeds {
                let native = native.unwrap().scene();
                let rust = rust.unwrap();
                let exported = library
                    .load_mjb(&rust.to_hermetic_mjb().unwrap())
                    .unwrap()
                    .scene();
                assert_eq!(rust.visual(), &native.visual);
                assert_eq!(exported.visual, native.visual);
                assert_eq!(rust.visual().global.fovy, 42.);
                assert_eq!(rust.statistics().extent, native.statistics.extent);
            } else {
                assert!(native.is_err());
                let error = rust.err().unwrap();
                assert!(
                    error.contains("Attach conflict") && error.contains("znear"),
                    "{error}"
                );
            }
        }
    }

    #[test]
    fn automatic_rigid_arena_matches_native_for_large_models() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        assert_eq!(std::mem::size_of::<crate::native_ffi::mjContact>(), 608);
        let bodies = r#"<body><joint type="slide"/><geom size=".04" mass="1"/></body>"#.repeat(128);
        let xml = format!(
            r#"<mujoco><option><flag contact="disable"/></option><worldbody>{bodies}</worldbody></mujoco>"#
        );
        let assets = crate::Assets::new();
        let library = Library::open_installed().unwrap();
        let native = library
            .load_bundle("large.xml", xml.as_bytes(), &assets)
            .unwrap();
        let source = crate::Model::from_xml(&xml, &assets).unwrap();
        let encoded = library
            .load_mjb(&source.to_hermetic_mjb().unwrap())
            .unwrap();
        assert!(native.raw().narena > 13 * 1024 * 1024);
        assert_eq!(encoded.raw().narena, native.raw().narena);
    }

    #[test]
    fn capsule_scene_matches_native_after_mjcf_and_urdf_mjb_transfer() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let mjcf = br#"<mujoco><worldbody>
            <geom type="capsule" fromto=".2 0 .3 .7 .8 1" size=".09"/>
            <site type="capsule" fromto=".8 0 .6 1.2 .3 .5" size=".04"/>
        </worldbody></mujoco>"#;
        let urdf = br#"<robot name="capsule">
            <link name="world"/>
            <link name="arm"><collision name="arm_capsule">
                <origin xyz=".05 -.02 .08" rpy=".1 .4 -.2"/>
                <geometry><capsule radius=".09" length=".6"/></geometry>
            </collision></link>
            <joint name="hinge" type="revolute">
                <parent link="world"/><child link="arm"/><axis xyz=".3 1 .1"/>
            </joint>
        </robot>"#;
        let assets = crate::Assets::new();
        let library = Library::open_installed().unwrap();
        for (filename, bytes, sites) in [
            ("capsule.xml", mjcf.as_slice(), 1),
            ("capsule.urdf", urdf.as_slice(), 0),
        ] {
            let native = library.load_bundle(filename, bytes, &assets).unwrap();
            let rust = crate::Model::from_bytes(filename, bytes, &assets).unwrap();
            let native_scene = native.scene();
            let native_data = native.make_data().unwrap();
            assert_eq!(native_scene.geoms.len(), 1);
            assert_eq!(native_scene.sites.len(), sites);
            assert_eq!(native_scene.geoms[0].shape, crate::Shape::Capsule);

            let from_native = crate::Model::from_bytes(
                "capsule.mjb",
                &native.to_hermetic_mjb().unwrap(),
                &assets,
            )
            .unwrap();
            let from_rust = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
            let from_rust_scene = from_rust.scene();
            let from_rust_data = from_rust.make_data().unwrap();
            let rust_data = rust.make_data().unwrap();
            let from_native_data = from_native.make_data().unwrap();
            for (geoms, sites, geom_poses, site_poses) in [
                (
                    rust.geoms(),
                    rust.sites(),
                    rust_data.geom_poses(),
                    rust_data.site_poses(),
                ),
                (
                    from_native.geoms(),
                    from_native.sites(),
                    from_native_data.geom_poses(),
                    from_native_data.site_poses(),
                ),
                (
                    from_rust_scene.geoms.as_slice(),
                    from_rust_scene.sites.as_slice(),
                    from_rust_data.geom_poses.as_slice(),
                    from_rust_data.site_poses.as_slice(),
                ),
            ] {
                assert_eq!(geoms.len(), native_scene.geoms.len(), "{filename}");
                assert_eq!(sites.len(), native_scene.sites.len(), "{filename}");
                let check = |shape,
                             size: Vector3<f64>,
                             pose: &crate::Pose,
                             expected_size: Vector3<f64>,
                             expected_pose: &crate::Pose| {
                    assert_eq!(shape, crate::Shape::Capsule, "{filename}");
                    assert!((size - expected_size).norm() < 1e-12, "{filename}");
                    assert!(
                        (pose.translation.vector - expected_pose.translation.vector).norm() < 1e-10,
                        "{filename}"
                    );
                    let axis = pose.rotation * Vector3::z();
                    let expected_axis = expected_pose.rotation * Vector3::z();
                    assert!(
                        (1. - axis.dot(&expected_axis).abs()).abs() < 1e-10,
                        "{filename}"
                    );
                };
                check(
                    geoms[0].shape,
                    geoms[0].size,
                    &geom_poses[0],
                    native_scene.geoms[0].size,
                    &native_data.geom_poses[0],
                );
                for (index, site) in sites.iter().enumerate() {
                    check(
                        site.shape,
                        site.size,
                        &site_poses[index],
                        native_scene.sites[index].size,
                        &native_data.site_poses[index],
                    );
                }
            }
        }
    }

    #[test]
    fn legacy_urdf_workspace_sizes_match_native_mujoco() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let urdf = r#"<robot name="sized">
            <mujoco><size SIZE/></mujoco>
            <link name="world"/>
            <link name="arm"><collision><geometry><box size=".2 .3 .4"/></geometry></collision></link>
            <joint name="hinge" type="revolute"><parent link="world"/><child link="arm"/></joint>
        </robot>"#;
        let assets = crate::Assets::new();
        let workspace = |model: &super::Model| {
            let raw = model.raw();
            (raw.narena, raw.njmax, raw.nconmax)
        };
        for size in [
            "",
            r#"njmax="250" nconmax="419""#,
            r#"nstack="280000" nconmax="12""#,
            r#"njmax="0" nconmax="0" nstack="80000""#,
            r#"njmax="-1" nconmax="-1" nstack="-1""#,
            r#"memory="2M" njmax="14" nconmax="5" nstack="360000""#,
        ] {
            let xml = urdf.replace("SIZE", size);
            let reference = library
                .load_bundle("arm.urdf", xml.as_bytes(), &assets)
                .unwrap();
            let rust = crate::Model::from_bytes("arm.urdf", xml.as_bytes(), &assets).unwrap();
            for image in [
                reference.to_hermetic_mjb().unwrap(),
                rust.to_hermetic_mjb().unwrap(),
            ] {
                let reloaded = crate::Model::from_bytes("arm.mjb", &image, &assets).unwrap();
                let native = library
                    .load_mjb(&reloaded.to_hermetic_mjb().unwrap())
                    .unwrap();
                assert_eq!(workspace(&native), workspace(&reference), "{size}");
            }
        }

        let child = urdf.replace("SIZE", r#"njmax="415" nconmax="111" nstack="340000""#);
        let assets = crate::Assets::from([("arm.urdf".into(), child.into_bytes())]);
        let xml = r#"<mujoco>
            <compiler conflict="POLICY"/>
            <size njmax="810" nconmax="52" nstack="60000"/>
            <asset><model name="arm" file="arm.urdf"/></asset>
            <worldbody><attach model="arm" prefix="mounted/"/></worldbody>
        </mujoco>"#;
        for (policy, contacts) in [("warning", 52), ("merge", 111)] {
            let xml = xml.replace("POLICY", policy);
            let reference = library
                .load_bundle("parent.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust = crate::Model::from_xml(&xml, &assets).unwrap();
            let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
            assert_eq!(workspace(&exported), workspace(&reference));
            assert_eq!(reference.raw().njmax, 810);
            assert_eq!(reference.raw().nconmax, contacts);
        }
        let xml = xml.replace("POLICY", "error");
        assert!(
            library
                .load_bundle("parent.xml", xml.as_bytes(), &assets)
                .is_err()
        );
        assert!(crate::Model::from_xml(&xml, &assets).is_err());
        let defaults = urdf.replace("SIZE", r#"njmax="-1" nconmax="-1" nstack="-1""#);
        let assets = crate::Assets::from([("arm.urdf".into(), defaults.into_bytes())]);
        let reference = library
            .load_bundle("parent.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = crate::Model::from_xml(&xml, &assets).unwrap();
        let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
        assert_eq!(workspace(&exported), workspace(&reference));
    }

    #[test]
    fn attachment_conflicts_and_arena_sizes_match_native_mujoco() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let robot = br#"<robot name="robot">
            <mujoco>
                <option timestep=".004" gravity=".3 0 -2" integrator="RK4" iterations="28" tolerance="7e-6">
                    <flag contact="disable"/>
                </option>
                <size memory="2M" nuserdata="4" nkey="3"/>
            </mujoco>
            <link name="world"/>
            <link name="arm"><collision>
                <origin xyz=".05 -.02 .08"/><geometry><box size=".2 .19 .22"/></geometry>
            </collision></link>
            <joint name="hinge" type="revolute">
                <parent link="world"/><child link="arm"/><axis xyz=".3 1 .1"/>
            </joint>
        </robot>"#;
        let stage = br#"<mujoco model="stage">
            <compiler conflict="merge"/>
            <option timestep=".005" iterations="16"/>
            <asset><model file="robot.urdf"/></asset>
            <worldbody><attach model="robot" prefix="inner/"/></worldbody>
        </mujoco>"#;
        let assets = crate::Assets::from([
            ("robot.urdf".into(), robot.to_vec()),
            ("stage.xml".into(), stage.to_vec()),
        ]);
        let library = Library::open_installed().unwrap();
        let xml = |policy: &str, model: &str, authored: &str| {
            let file = if model == "stage" {
                "stage.xml"
            } else {
                "robot.urdf"
            };
            format!(
                r#"<mujoco>
                <compiler conflict="{policy}"/>
                {authored}
                <asset><model file="{file}"/></asset>
                <worldbody><attach model="{model}" prefix="outer/"/></worldbody>
            </mujoco>"#
            )
        };
        let standalone = crate::Model::from_bytes("robot.urdf", robot, &assets).unwrap();
        let standalone = library
            .load_mjb(&standalone.to_hermetic_mjb().unwrap())
            .unwrap();
        let original = library
            .load_bundle("robot.urdf", robot, &crate::Assets::new())
            .unwrap();
        assert_eq!(standalone.raw().narena, original.raw().narena);
        let explicit = r#"<option timestep=".006" iterations="12" tolerance="1e-8">
            <flag contact="enable" frictionloss="disable"/>
        </option><size memory="1M" nuserdata="8" nkey="1"/>"#;
        for (mode, model, authored, timestep, arena, userdata, keys) in [
            ("warning", "robot", explicit, 0.006, 1_048_576, 8, 1),
            ("error", "robot", "", 0.002, 13_631_488, 0, 0),
            ("merge", "robot", explicit, 0.004, 2_097_152, 8, 3),
            ("merge", "stage", explicit, 0.004, 2_097_152, 8, 3),
            (
                "error",
                "robot",
                r#"<option timestep="4e-3"/><size memory="2048k"/>"#,
                0.004,
                2_097_152,
                0,
                0,
            ),
        ] {
            let xml = xml(mode, model, authored);
            let native = library
                .load_bundle("scene.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust = crate::Model::from_xml(&xml, &assets).unwrap();
            let bytes = rust.to_hermetic_mjb().unwrap();
            let encoded = library.load_mjb(&bytes).unwrap();
            let reloaded =
                crate::Model::from_bytes("scene.mjb", &bytes, &crate::Assets::new()).unwrap();
            let (expected, actual) = (native.raw(), encoded.raw());
            assert_eq!(expected.opt.timestep, timestep);
            assert_eq!(expected.narena, arena);
            assert_eq!(expected.nuserdata, userdata);
            assert_eq!(expected.nkey, keys);
            assert_eq!(actual.narena, expected.narena);
            assert_eq!(actual.opt.timestep, expected.opt.timestep);
            assert_eq!(actual.opt.tolerance, expected.opt.tolerance);
            assert_eq!(actual.opt.iterations, expected.opt.iterations);
            assert_eq!(actual.opt.integrator, expected.opt.integrator);
            assert_eq!(actual.opt.gravity, expected.opt.gravity);
            assert_eq!(actual.opt.disableflags, expected.opt.disableflags);
            assert_eq!(actual.nkey, expected.nkey);
            assert_eq!(actual.nuserdata, expected.nuserdata);

            let mut native = native.make_data().unwrap();
            let mut rust = rust.make_data().unwrap();
            let mut reloaded = reloaded.make_data().unwrap();
            for _ in 0..8 {
                native.step();
                rust.step().unwrap();
                reloaded.step().unwrap();
                for actual in [rust.qpos(), reloaded.qpos()] {
                    assert!((actual[0] - native.qpos()[0]).abs() < 1e-10);
                }
                assert!((native.time() - rust.time()).abs() < 1e-14);
            }
        }
        for (policy, authored, field) in [
            ("error", r#"<option timestep=".002"/>"#, "timestep"),
            (
                "error",
                r#"<option><flag contact="enable" frictionloss="disable"/></option>"#,
                "contact",
            ),
            ("merge", r#"<option gravity="0 0 -9.81"/>"#, "gravity"),
        ] {
            let xml = xml(policy, "robot", authored);
            assert!(
                library
                    .load_bundle("scene.xml", xml.as_bytes(), &assets)
                    .is_err()
            );
            let error = crate::Model::from_xml(&xml, &assets).err().unwrap();
            assert!(
                error.contains("Attach conflict") && error.contains(field),
                "{error}"
            );
        }
    }
}

#[cfg(test)]
mod referenced_texture_tests {
    use super::*;
    use crate::Assets;

    #[test]
    fn upstream_mjb_texture_references_become_hermetic_from_bundle() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }

        struct Fixture(PathBuf);
        impl Drop for Fixture {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = std::env::temp_dir().join(format!(
            "mujoco-core-texture-reference-{}",
            std::process::id()
        ));
        std::fs::create_dir(&dir).unwrap();
        let fixture = Fixture(dir);
        std::fs::write(
            fixture.0.join("model.xml"),
            r#"<mujoco>
                <compiler passthrough="textures"/>
                <asset>
                    <texture name="albedo" type="2d" nchannel="4" file="surface.png"/>
                    <texture name="flat" type="2d" builtin="flat" width="3" height="4"/>
                    <texture name="cube" type="cube" file="surface.png"/>
                    <texture name="packed" type="2d" file="payload.asset" content_type="image/ktx;profile=rgba"/>
                    <material name="surface" texture="albedo"/>
                </asset>
                <worldbody>
                    <body pos="0 0 1"><freejoint/><geom type="box" size=".1 .2 .3" material="surface"/></body>
                </worldbody>
            </mujoco>"#,
        )
        .unwrap();
        let rgba = [
            12, 42, 195, 23, 104, 65, 92, 127, 220, 14, 149, 255, 64, 102, 183, 0,
        ];
        let mut png = Vec::new();
        let mut encoder = png::Encoder::new(&mut png, 2, 2);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&rgba)
            .unwrap();
        std::fs::write(fixture.0.join("surface.png"), &png).unwrap();
        let mut ktx = b"\xabKTX 11\xbb\r\n\x1a\n".to_vec();
        ktx.extend(
            [
                0x0403_0201_u32,
                0x1401,
                1,
                0x1908,
                0x8058,
                0x1908,
                1,
                1,
                0,
                0,
                1,
                1,
                0,
                4,
            ]
            .into_iter()
            .flat_map(u32::to_le_bytes),
        );
        ktx.extend([12, 41, 40, 193]);
        std::fs::write(fixture.0.join("payload.asset"), &ktx).unwrap();
        let library = Library::open_installed().unwrap();
        let path = CString::new(fixture.0.join("model.xml").to_str().unwrap()).unwrap();
        let native = library.load_from_vfs(&path, None).unwrap();
        let reference_mjb = native.save_mjb().unwrap();
        let expected = native.to_hermetic_mjb().unwrap();
        let referenced = crate::mjb_bundle::File::read(&reference_mjb).unwrap();
        assert_eq!(referenced.int("tex_width", 0).unwrap(), 0);
        assert_eq!(referenced.int("tex_width", 1).unwrap(), 3);
        assert_eq!(referenced.int("tex_width", 2).unwrap(), 0);
        assert_eq!(referenced.int("tex_width", 3).unwrap(), 0);
        drop(fixture);

        let assets = Assets::from([
            ("scene/textures/surface.png".into(), png),
            ("scene/textures/payload.asset".into(), ktx.clone()),
        ]);
        let embedded =
            crate::mjb_bundle::embed_textures("scene/model.mjb", &reference_mjb, &assets).unwrap();
        assert_eq!(embedded.as_ref(), expected);
        let model = crate::Model::from_bytes("scene/model.mjb", &reference_mjb, &assets).unwrap();
        let textures = model.textures();
        assert_eq!(textures[0].pixels(), rgba);
        assert_eq!(textures[0].color_space, TextureColorSpace::Srgb);
        assert_eq!(textures[2].kind, TextureKind::Cube);
        assert_eq!((textures[2].width, textures[2].height), (2, 2));
        assert_eq!(textures[3].ktx_bytes(), Some(ktx.as_slice()));
        assert_eq!(model.to_hermetic_mjb().unwrap(), expected);
        let mut archive = crate::mjz::test_archive(
            [
                ("scene/model.mjb", reference_mjb.as_slice()),
                ("unused.dat", b"unused in the MJB".as_slice()),
            ]
            .into_iter()
            .chain(
                assets
                    .iter()
                    .map(|(path, bytes)| (path.as_str(), bytes.as_slice())),
            ),
        );
        crate::mjz::corrupt_test_member(&mut archive, "unused.dat");
        let bundled = crate::Model::from_bytes("scene.mjz", &archive, &Assets::new()).unwrap();
        assert_eq!(bundled.to_hermetic_mjb().unwrap(), expected);
        let archive = crate::mjz::test_archive([
            ("scene/model.mjb", reference_mjb.as_slice()),
            (
                "scene/textures/surface.png",
                assets["scene/textures/surface.png"].as_slice(),
            ),
        ]);
        let external = Assets::from([("scene/textures/payload.asset".into(), ktx.clone())]);
        let bundled = crate::Model::from_bytes("scene.mjz", &archive, &external).unwrap();
        assert_eq!(bundled.to_hermetic_mjb().unwrap(), expected);

        let model = crate::Model::from_bytes("moved.mjb", &expected, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.step().unwrap();
        let mut native = library.load_mjb(&expected).unwrap().make_data().unwrap();
        native.step();
        assert_eq!(data.qpos(), native.qpos());
        let error = crate::Model::from_bytes("moved.mjb", &reference_mjb, &Assets::new())
            .err()
            .expect("missing texture should fail");
        assert!(error.contains("surface.png"), "{error}");
    }
}
