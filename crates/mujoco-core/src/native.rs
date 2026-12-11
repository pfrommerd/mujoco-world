//! Native API backed by the official MuJoCo 4.0.1 shared library.
//! The C signatures and constants are from the Apache-2.0 MuJoCo 4.0.1 headers.
use nalgebra::{Matrix3, Quaternion, Translation3, UnitQuaternion, Vector3};
use std::{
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
};

#[cfg(test)]
use crate::user_sensor::UserSensorCallback;

mod callbacks;
mod plugin_slots;

const VERSION: c_int = crate::native_ffi::mjVERSION_HEADER as c_int;
const LIMIT_TENDON_CONSTRAINT: c_int = 4;

pub use crate::State;
use crate::StateMask;

use crate::native_ffi::{
    mjSpec, mjVFS as MjVfs, mjpPlugin, mjsElement, mjsPlugin, mjsText,
    mjtEnableBit_mjENBL_INVDISCRETE, mjtIntegrator_mjINT_RK4, mjtObj, mjtObj_mjOBJ_PLUGIN,
    mjtObj_mjOBJ_TEXT,
};

type Parse = unsafe extern "C" fn(*const c_char, *const MjVfs, *mut c_char, c_int) -> *mut mjSpec;
type Compile = unsafe extern "C" fn(*mut mjSpec, *const MjVfs) -> *mut mjModel;
type DeleteSpec = unsafe extern "C" fn(*mut mjSpec);
type SpecError = unsafe extern "C" fn(*mut mjSpec) -> *const c_char;
type FirstElement = unsafe extern "C" fn(*const mjSpec, mjtObj) -> *mut mjsElement;
type NextElement = unsafe extern "C" fn(*const mjSpec, *const mjsElement) -> *mut mjsElement;
type AsPlugin = unsafe extern "C" fn(*mut mjsElement) -> *mut mjsPlugin;
type SpecString = unsafe extern "C" fn(*const c_void) -> *const c_char;
type AddText = unsafe extern "C" fn(*mut mjSpec) -> *mut mjsText;
type FindElement = unsafe extern "C" fn(*const mjSpec, mjtObj, *const c_char) -> *mut mjsElement;
type AsText = unsafe extern "C" fn(*mut mjsElement) -> *mut mjsText;
type SetName = unsafe extern "C" fn(*mut mjsElement, *const c_char) -> c_int;
type SetString = unsafe extern "C" fn(*mut c_void, *const c_char);
type LoadBuffer = unsafe extern "C" fn(*const c_void, i64) -> *mut mjModel;
type EmbedAssets = unsafe extern "C" fn(*const mjModel, *mut c_char, c_int) -> *mut mjModel;
type ModelSize = unsafe extern "C" fn(*const mjModel) -> i64;
type SaveModel = unsafe extern "C" fn(*const mjModel, *const c_char, *mut c_void, i64);
type LoadPluginLibrary = unsafe extern "C" fn(*const c_char);
type FindPlugin = unsafe extern "C" fn(*const c_char, *mut c_int) -> *const mjpPlugin;
type PluginAtSlot = unsafe extern "C" fn(c_int) -> *const mjpPlugin;
type PluginConfig = unsafe extern "C" fn(*const mjModel, c_int, *const c_char) -> *const c_char;
type DefaultVfs = unsafe extern "C" fn(*mut MjVfs);
type AddBuffer = unsafe extern "C" fn(*mut MjVfs, *const c_char, *const c_void, c_int) -> c_int;
type DeleteVfs = unsafe extern "C" fn(*mut MjVfs);
type Allocate = unsafe extern "C" fn(*const mjModel) -> *mut mjData;
type DeleteModel = unsafe extern "C" fn(*mut mjModel);
type DeleteData = unsafe extern "C" fn(*mut mjData);
type ReadHistory =
    unsafe extern "C" fn(*const mjModel, *const mjData, c_int, f64, *mut f64, c_int) -> *const f64;
type Advance = unsafe extern "C" fn(*const mjModel, *mut mjData);
type AssetRay = unsafe extern "C" fn(
    *const mjModel,
    *const mjData,
    c_int,
    *const f64,
    *const f64,
    *mut f64,
) -> f64;
type GeomDistance =
    unsafe extern "C" fn(*const mjModel, *mut mjData, c_int, c_int, f64, *mut f64) -> f64;
type FullMass = unsafe extern "C" fn(*const mjModel, *const mjData, *mut f64);
type SolveMass = unsafe extern "C" fn(*const mjModel, *mut mjData, *mut f64, *const f64, c_int);
type SolveMass2 =
    unsafe extern "C" fn(*const mjModel, *mut mjData, *mut f64, *const f64, *const f64, c_int);
type MulMass = unsafe extern "C" fn(*const mjModel, *const mjData, *mut f64, *const f64);
#[cfg(test)]
type EffectiveMetricAdd =
    unsafe extern "C" fn(*const mjModel, *mut mjData, *mut f64, *const f64, c_int);
#[cfg(all(test, feature = "rust-engine"))]
type EffectivePreconditioner =
    unsafe extern "C" fn(*const mjModel, *mut mjData, *mut f64, *const f64);
#[cfg(test)]
type QuatIntegrate = unsafe extern "C" fn(*mut f64, *const f64, f64);
#[cfg(test)]
type MjuDot = unsafe extern "C" fn(*const f64, *const f64, c_int) -> f64;
#[cfg(test)]
type MjuCholFactor = unsafe extern "C" fn(*mut f64, c_int, f64) -> c_int;
#[cfg(test)]
type MjuCholSolve = unsafe extern "C" fn(*mut f64, *const f64, *const f64, c_int);
type ConstraintUpdate =
    unsafe extern "C" fn(*const mjModel, *mut mjData, *const f64, *mut f64, c_int);
type InverseSkip = unsafe extern "C" fn(*const mjModel, *mut mjData, c_int, c_int);
type ResetKeyframe = unsafe extern "C" fn(*const mjModel, *mut mjData, c_int);
type Size = unsafe extern "C" fn(*const mjModel, c_int) -> c_int;
type Get = unsafe extern "C" fn(*const mjModel, *const mjData, *mut f64, c_int);
type Set = unsafe extern "C" fn(*const mjModel, *mut mjData, *const f64, c_int);
type ObjectMotion =
    unsafe extern "C" fn(*const mjModel, *const mjData, c_int, c_int, *mut f64, c_int);
type InverseFd = unsafe extern "C" fn(
    *const mjModel,
    *mut mjData,
    f64,
    bool,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut f64,
);
type TransitionFd = unsafe extern "C" fn(
    *const mjModel,
    *mut mjData,
    f64,
    bool,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut f64,
);
type IntegratePos = unsafe extern "C" fn(*const mjModel, *mut f64, *const f64, f64);
type DifferentiatePos = unsafe extern "C" fn(*const mjModel, *mut f64, f64, *const f64, *const f64);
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
type FrameJacobian = unsafe extern "C" fn(*const mjModel, *const mjData, *mut f64, *mut f64, c_int);
type SubtreeMatrix = unsafe extern "C" fn(*const mjModel, *mut mjData, *mut f64, c_int);
type PointJacobian =
    unsafe extern "C" fn(*const mjModel, *const mjData, *mut f64, *mut f64, *const f64, c_int);
type MulJacVec = unsafe extern "C" fn(*const mjModel, *const mjData, *mut f64, *const f64);
type RodBoxSize = unsafe extern "C" fn(*const mjModel, c_int, *mut f64) -> c_int;
#[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
type SolveLD = unsafe extern "C" fn(
    *mut f64,
    *const f64,
    *const f64,
    c_int,
    c_int,
    *const c_int,
    *const c_int,
    *const c_int,
    *const c_int,
);
type RodChain = unsafe extern "C" fn(
    *const mjModel,
    *mut mjData,
    c_int,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut f64,
) -> c_int;
type RodBoxElement = unsafe extern "C" fn(
    *const mjModel,
    *const mjData,
    c_int,
    c_int,
    *mut f64,
    *mut f64,
    *mut f64,
) -> c_int;
type RayCast = unsafe extern "C" fn(
    *const mjModel,
    *const mjData,
    *const f64,
    *const f64,
    *const u8,
    bool,
    c_int,
    *mut c_int,
    *mut f64,
) -> f64;

pub struct Library {
    _library: libloading::Library,
    parse: Parse,
    compile: Compile,
    delete_spec: DeleteSpec,
    spec_error: SpecError,
    first_element: FirstElement,
    next_element: NextElement,
    as_plugin: AsPlugin,
    spec_string: SpecString,
    add_text: AddText,
    find_spec: unsafe extern "C" fn(*const mjSpec, *const c_char) -> *mut mjSpec,
    set_deep_copy: unsafe extern "C" fn(*mut mjSpec, c_int) -> c_int,
    attach_element: unsafe extern "C" fn(
        *mut mjsElement,
        *const mjsElement,
        *const c_char,
        *const c_char,
    ) -> *mut mjsElement,
    find_element: FindElement,
    as_text: AsText,
    set_name: SetName,
    set_string: SetString,
    load_buffer: LoadBuffer,
    embed_assets: EmbedAssets,
    model_size: ModelSize,
    save_model: SaveModel,
    load_plugin: LoadPluginLibrary,
    find_plugin: FindPlugin,
    plugin_at_slot: PluginAtSlot,
    companion: PathBuf,
    plugin_config: PluginConfig,
    default_vfs: DefaultVfs,
    add_buffer: AddBuffer,
    delete_vfs: DeleteVfs,
    delete_model: DeleteModel,
    make_data: Allocate,
    copy_data: unsafe extern "C" fn(*mut mjData, *const mjModel, *const mjData) -> *mut mjData,
    delete_data: DeleteData,
    step: Advance,
    step1: Advance,
    step2: Advance,
    euler: Advance,
    implicit: Advance,
    rk4: unsafe extern "C" fn(*const mjModel, *mut mjData, c_int),
    forward: Advance,
    forward_skip: InverseSkip,
    inside_site: unsafe extern "C" fn(*const mjModel, *const mjData, c_int, *const f64) -> c_int,
    ray_mesh: AssetRay,
    ray_hfield: AssetRay,
    ray_geom: unsafe extern "C" fn(
        *const f64,
        *const f64,
        *const f64,
        *const f64,
        *const f64,
        c_int,
        *mut f64,
    ) -> f64,
    ray_flex: unsafe extern "C" fn(
        *const mjModel,
        *const mjData,
        c_int,
        bool,
        bool,
        bool,
        bool,
        c_int,
        *const f64,
        *const f64,
        *mut c_int,
        *mut f64,
    ) -> f64,
    multi_ray: unsafe extern "C" fn(
        *const mjModel,
        *mut mjData,
        *const f64,
        *const f64,
        *const u8,
        bool,
        c_int,
        *mut c_int,
        *mut f64,
        *mut f64,
        c_int,
        f64,
    ),
    name2id: unsafe extern "C" fn(*const mjModel, c_int, *const c_char) -> c_int,
    id2name: unsafe extern "C" fn(*const mjModel, c_int, c_int) -> *const c_char,
    actuator_input_name: unsafe extern "C" fn(*const mjModel, c_int, c_int) -> *const c_char,
    total_mass: unsafe extern "C" fn(*const mjModel) -> f64,
    geom_distance: GeomDistance,
    full_mass: FullMass,
    mul_mass: MulMass,
    mul_mass2: MulMass,
    solve_mass: SolveMass,
    solve_mass2: SolveMass2,
    #[cfg(test)]
    effective_metric_add: EffectiveMetricAdd,
    #[cfg(all(test, feature = "rust-engine"))]
    effective_preconditioner: EffectivePreconditioner,
    #[cfg(test)]
    quat_integrate: QuatIntegrate,
    #[cfg(test)]
    mju_dot: MjuDot,
    #[cfg(test)]
    chol_factor: MjuCholFactor,
    #[cfg(test)]
    chol_solve: MjuCholSolve,
    is_pyramidal: unsafe extern "C" fn(*const mjModel) -> c_int,
    is_dual: unsafe extern "C" fn(*const mjModel) -> c_int,
    max_contact: unsafe extern "C" fn(*const mjModel, c_int, c_int, c_int) -> c_int,
    is_sparse: unsafe extern "C" fn(*const mjModel) -> c_int,
    constraint_update: ConstraintUpdate,
    fwd_kinematics: Advance,
    inv_position: Advance,
    add_contact: unsafe extern "C" fn(
        *const mjModel,
        *mut mjData,
        *const crate::native_ffi::mjContact,
    ) -> c_int,
    collision: Advance,
    make_m: Advance,
    factor_m: Advance,
    make_constraint: Advance,
    island: Advance,
    project_constraint: Advance,
    fwd_position: Advance,
    inv_velocity: Advance,
    fwd_velocity: Advance,
    fwd_actuation: Advance,
    fwd_acceleration: Advance,
    inv_constraint: Advance,
    fwd_constraint: Advance,
    sensor_pos: Advance,
    sensor_vel: Advance,
    sensor_acc: Advance,
    energy_pos: Advance,
    energy_vel: Advance,
    compare_fwd_inv: Advance,
    inverse_skip: InverseSkip,
    read_ctrl: ReadHistory,
    read_sensor: ReadHistory,
    init_ctrl_history:
        unsafe extern "C" fn(*const mjModel, *mut mjData, c_int, *const f64, *const f64),
    init_sensor_history:
        unsafe extern "C" fn(*const mjModel, *mut mjData, c_int, *const f64, *const f64, f64),
    check_pos: Advance,
    check_vel: Advance,
    check_acc: Advance,
    warning: unsafe extern "C" fn(*mut mjData, c_int, c_int),
    reset: Advance,
    reset_ctrl: Advance,
    copy_state: unsafe extern "C" fn(*const mjModel, *const mjData, *mut mjData, c_int),
    set_keyframe: unsafe extern "C" fn(*mut mjModel, *const mjData, c_int),
    reset_keyframe: ResetKeyframe,
    size: Size,
    get: Get,
    set: Set,
    kinematics: Advance,
    flex: Advance,
    rod_box_size: RodBoxSize,
    rod_box_element: RodBoxElement,
    transmission: Advance,
    tendon: Advance,
    com_position: Advance,
    camlight: Advance,
    normalize: Normalize,
    contact_force: unsafe extern "C" fn(*const mjModel, *const mjData, c_int, *mut f64),
    object_velocity: ObjectMotion,
    object_acceleration: ObjectMotion,
    subtree_vel: Advance,
    rne: unsafe extern "C" fn(*const mjModel, *mut mjData, i32, *mut f64),
    rne_post_constraint: Advance,
    inverse_fd: InverseFd,
    transition_fd: TransitionFd,
    integrate_pos: IntegratePos,
    differentiate_pos: DifferentiatePos,
    apply_force: ApplyForce,
    jac_body: FrameJacobian,
    jac_body_com: FrameJacobian,
    jac_site: FrameJacobian,
    jac_geom: FrameJacobian,
    jac_dot: PointJacobian,
    jac_subtree_com: SubtreeMatrix,
    angmom_mat: SubtreeMatrix,
    point_jacobian: PointJacobian,
    mul_jac_vec: MulJacVec,
    mul_jac_transpose_vec: MulJacVec,
    ray: RayCast,
    sensor_callback: *mut Option<callbacks::NativeCallback>,
    control_callback: *mut Option<callbacks::NativeControl>,
    actuator_callbacks: [*mut Option<callbacks::NativeActuator>; 3],
}

impl Library {
    #[cfg(test)]
    pub(crate) fn integrate_quaternion(
        &self,
        quaternion: &mut [f64; 4],
        velocity: &[f64; 3],
        scale: f64,
    ) {
        unsafe { (self.quat_integrate)(quaternion.as_mut_ptr(), velocity.as_ptr(), scale) }
    }

    #[cfg(test)]
    pub(crate) fn dot(&self, left: &[f64], right: &[f64]) -> f64 {
        assert_eq!(left.len(), right.len());
        let len = c_int::try_from(left.len()).expect("dot product length exceeds c_int");
        unsafe { (self.mju_dot)(left.as_ptr(), right.as_ptr(), len) }
    }

    #[cfg(test)]
    pub(crate) fn chol_factor(&self, matrix: &mut [f64], size: usize) -> i32 {
        let size = c_int::try_from(size).expect("Cholesky matrix dimension exceeds c_int");
        unsafe { (self.chol_factor)(matrix.as_mut_ptr(), size, 1e-15) }
    }

    #[cfg(test)]
    pub(crate) fn chol_solve(&self, factor: &[f64], rhs: &[f64]) -> Vec<f64> {
        assert_eq!(factor.len(), rhs.len() * rhs.len());
        let size = c_int::try_from(rhs.len()).expect("Cholesky matrix dimension exceeds c_int");
        let mut solution = vec![0.; rhs.len()];
        unsafe {
            (self.chol_solve)(solution.as_mut_ptr(), factor.as_ptr(), rhs.as_ptr(), size);
        }
        solution
    }

    pub(crate) fn open_installed() -> Result<Rc<Self>, String> {
        let path = if let Some(path) = std::env::var_os("MUJOCO_CORE_LIBRARY") {
            std::path::absolute(path).map_err(|error| error.to_string())?
        } else {
            PathBuf::from(if cfg!(target_os = "windows") {
                "mujoco.dll"
            } else if cfg!(target_os = "macos") {
                "libmujoco.4.0.1.dylib"
            } else {
                "libmujoco.so.4.0.1"
            })
        };
        // Only the process operator configures the library, independently of model files.
        let library = unsafe { Self::open(&path) }
            .map_err(|error| format!("{}: {error} (set MUJOCO_CORE_LIBRARY)", path.display()))?;
        library.register_companion()?;
        Ok(library)
    }

    fn register_companion(&self) -> Result<(), String> {
        if !self.companion.is_absolute() {
            return Ok(());
        }
        static REGISTRY: Mutex<()> = Mutex::new(());
        let _lock = REGISTRY
            .lock()
            .map_err(|_| "Could not lock the MuJoCo plugin registry")?;
        // Use the official distribution's plugin directory beside the
        // operator-selected MuJoCo library. MJCF never supplies a load path.
        for (stem, name) in [
            ("sdf_plugin", "mujoco.sdf.torus"),
            ("sensor", "mujoco.sensor.touch_grid"),
            ("actuator", "mujoco.pid"),
        ] {
            let path = self.companion.with_file_name("plugin").join(format!(
                "{}{stem}{}",
                std::env::consts::DLL_PREFIX,
                std::env::consts::DLL_SUFFIX
            ));
            if path.is_file() && self.plugin_slot(name).is_err() {
                let path =
                    CString::new(path.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
                unsafe { (self.load_plugin)(path.as_ptr()) };
                self.plugin_slot(name)?;
            }
        }
        if !self.companion.is_file() {
            return Ok(());
        }
        if crate::builtin_plugins::NAMES
            .iter()
            .all(|name| self.plugin_slot(name).is_ok())
        {
            return Ok(());
        }
        let path = CString::new(self.companion.as_os_str().as_encoded_bytes())
            .map_err(|e| e.to_string())?;
        unsafe { (self.load_plugin)(path.as_ptr()) };
        for name in crate::builtin_plugins::NAMES {
            self.plugin_slot(name)?;
        }
        Ok(())
    }

    pub(crate) fn plugin_slot(&self, name: &str) -> Result<c_int, String> {
        crate::builtin_plugins::check(name)?;
        let name_c = CString::new(name).map_err(|e| e.to_string())?;
        let mut slot = -1;
        let plugin = unsafe { (self.find_plugin)(name_c.as_ptr(), &mut slot) };
        if plugin.is_null() {
            return Err(format!(
                "MuJoCo built-in plugin {name:?} is unavailable. Install {} alongside MuJoCo 4.0.1.",
                self.companion.display()
            ));
        }
        Ok(slot)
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
                parse: load(&library, b"mj_parseXML")?,
                compile: load(&library, b"mj_compile")?,
                delete_spec: load(&library, b"mj_deleteSpec")?,
                spec_error: load(&library, b"mjs_getError")?,
                first_element: load(&library, b"mjs_firstElement")?,
                next_element: load(&library, b"mjs_nextElement")?,
                as_plugin: load(&library, b"mjs_asPlugin")?,
                spec_string: load(&library, b"mjs_getString")?,
                add_text: load(&library, b"mjs_addText")?,
                find_spec: load(&library, b"mjs_findSpec")?,
                set_deep_copy: load(&library, b"mjs_setDeepCopy")?,
                attach_element: load(&library, b"mjs_attach")?,
                find_element: load(&library, b"mjs_findElement")?,
                as_text: load(&library, b"mjs_asText")?,
                set_name: load(&library, b"mjs_setName")?,
                set_string: load(&library, b"mjs_setString")?,
                load_buffer: load(&library, b"mj_loadModelBuffer")?,
                embed_assets: load(&library, b"mj_embedAssets")?,
                model_size: load(&library, b"mj_sizeModel")?,
                save_model: load(&library, b"mj_saveModel")?,
                load_plugin: load(&library, b"mj_loadPluginLibrary")?,
                find_plugin: load(&library, b"mjp_getPlugin")?,
                plugin_at_slot: load(&library, b"mjp_getPluginAtSlot")?,
                companion: path.with_file_name(format!(
                    "{}mujoco_world_plugins{}",
                    std::env::consts::DLL_PREFIX,
                    std::env::consts::DLL_SUFFIX
                )),
                plugin_config: load(&library, b"mj_getPluginConfig")?,
                default_vfs: load(&library, b"mj_defaultVFS")?,
                add_buffer: load(&library, b"mj_addBufferVFS")?,
                delete_vfs: load(&library, b"mj_deleteVFS")?,
                delete_model: load(&library, b"mj_deleteModel")?,
                copy_data: load(&library, b"mj_copyData")?,
                make_data: load(&library, b"mj_makeData")?,
                delete_data: load(&library, b"mj_deleteData")?,
                step: load(&library, b"mj_step")?,
                step1: load(&library, b"mj_step1")?,
                euler: load(&library, b"mj_Euler")?,
                implicit: load(&library, b"mj_implicit")?,
                rk4: load(&library, b"mj_RungeKutta")?,
                step2: load(&library, b"mj_step2")?,
                forward_skip: load(&library, b"mj_forwardSkip")?,
                forward: load(&library, b"mj_forward")?,
                inside_site: load(&library, b"mj_insideSite")?,
                ray_mesh: load(&library, b"mj_rayMesh")?,
                ray_hfield: load(&library, b"mj_rayHfield")?,
                ray_geom: load(&library, b"mju_rayGeom")?,
                ray_flex: load(&library, b"mj_rayFlex")?,
                multi_ray: load(&library, b"mj_multiRay")?,
                name2id: load(&library, b"mj_name2id")?,
                id2name: load(&library, b"mj_id2name")?,
                actuator_input_name: load(&library, b"mj_actuatorInputName")?,
                total_mass: load(&library, b"mj_getTotalmass")?,
                geom_distance: load(&library, b"mj_geomDistance")?,
                full_mass: load(&library, b"mj_fullM")?,
                mul_mass: load(&library, b"mj_mulM")?,
                mul_mass2: load(&library, b"mj_mulM2")?,
                solve_mass: load(&library, b"mj_solveM")?,
                solve_mass2: load(&library, b"mj_solveM2")?,
                #[cfg(test)]
                effective_metric_add: load(&library, b"mj_effMulAdd")?,
                #[cfg(all(test, feature = "rust-engine"))]
                effective_preconditioner: load(&library, b"mj_effPrec")?,
                #[cfg(test)]
                quat_integrate: load(&library, b"mju_quatIntegrate")?,
                #[cfg(test)]
                mju_dot: load(&library, b"mju_dot")?,
                #[cfg(test)]
                chol_factor: load(&library, b"mju_cholFactor")?,
                #[cfg(test)]
                chol_solve: load(&library, b"mju_cholSolve")?,
                is_pyramidal: load(&library, b"mj_isPyramidal")?,
                is_dual: load(&library, b"mj_isDual")?,
                max_contact: load(&library, b"mj_maxContact")?,
                is_sparse: load(&library, b"mj_isSparse")?,
                constraint_update: load(&library, b"mj_constraintUpdate")?,
                fwd_kinematics: load(&library, b"mj_fwdKinematics")?,
                inv_position: load(&library, b"mj_invPosition")?,
                add_contact: load(&library, b"mj_addContact")?,
                collision: load(&library, b"mj_collision")?,
                make_m: load(&library, b"mj_makeM")?,
                factor_m: load(&library, b"mj_factorM")?,
                make_constraint: load(&library, b"mj_makeConstraint")?,
                island: load(&library, b"mj_island")?,
                project_constraint: load(&library, b"mj_projectConstraint")?,
                fwd_position: load(&library, b"mj_fwdPosition")?,
                inv_velocity: load(&library, b"mj_invVelocity")?,
                fwd_velocity: load(&library, b"mj_fwdVelocity")?,
                fwd_actuation: load(&library, b"mj_fwdActuation")?,
                fwd_acceleration: load(&library, b"mj_fwdAcceleration")?,
                inv_constraint: load(&library, b"mj_invConstraint")?,
                fwd_constraint: load(&library, b"mj_fwdConstraint")?,
                sensor_pos: load(&library, b"mj_sensorPos")?,
                sensor_vel: load(&library, b"mj_sensorVel")?,
                sensor_acc: load(&library, b"mj_sensorAcc")?,
                energy_pos: load(&library, b"mj_energyPos")?,
                energy_vel: load(&library, b"mj_energyVel")?,
                compare_fwd_inv: load(&library, b"mj_compareFwdInv")?,
                inverse_skip: load(&library, b"mj_inverseSkip")?,
                read_ctrl: load(&library, b"mj_readCtrl")?,
                read_sensor: load(&library, b"mj_readSensor")?,
                init_ctrl_history: load(&library, b"mj_initCtrlHistory")?,
                init_sensor_history: load(&library, b"mj_initSensorHistory")?,
                check_pos: load(&library, b"mj_checkPos")?,
                check_vel: load(&library, b"mj_checkVel")?,
                check_acc: load(&library, b"mj_checkAcc")?,
                warning: load(&library, b"mj_warning")?,
                reset_ctrl: load(&library, b"mj_resetCtrl")?,
                reset: load(&library, b"mj_resetData")?,
                copy_state: load(&library, b"mj_copyState")?,
                set_keyframe: load(&library, b"mj_setKeyframe")?,
                reset_keyframe: load(&library, b"mj_resetDataKeyframe")?,
                size: load(&library, b"mj_stateSize")?,
                get: load(&library, b"mj_getState")?,
                set: load(&library, b"mj_setState")?,
                kinematics: load(&library, b"mj_kinematics")?,
                flex: load(&library, b"mj_flex")?,
                rod_box_size: load(&library, b"mj_rodBoxSize")?,
                rod_box_element: load(&library, b"mj_rodBoxElem")?,
                transmission: load(&library, b"mj_transmission")?,
                tendon: load(&library, b"mj_tendon")?,
                com_position: load(&library, b"mj_comPos")?,
                camlight: load(&library, b"mj_camlight")?,
                normalize: load(&library, b"mj_normalizeQuat")?,
                contact_force: load(&library, b"mj_contactForce")?,
                object_velocity: load(&library, b"mj_objectVelocity")?,
                object_acceleration: load(&library, b"mj_objectAcceleration")?,
                subtree_vel: load(&library, b"mj_subtreeVel")?,
                rne: load(&library, b"mj_rne")?,
                rne_post_constraint: load(&library, b"mj_rnePostConstraint")?,
                inverse_fd: load(&library, b"mjd_inverseFD")?,
                transition_fd: load(&library, b"mjd_transitionFD")?,
                integrate_pos: load(&library, b"mj_integratePos")?,
                differentiate_pos: load(&library, b"mj_differentiatePos")?,
                apply_force: load(&library, b"mj_applyFT")?,
                jac_body: load(&library, b"mj_jacBody")?,
                jac_body_com: load(&library, b"mj_jacBodyCom")?,
                jac_site: load(&library, b"mj_jacSite")?,
                jac_geom: load(&library, b"mj_jacGeom")?,
                jac_dot: load(&library, b"mj_jacDot")?,
                jac_subtree_com: load(&library, b"mj_jacSubtreeCom")?,
                angmom_mat: load(&library, b"mj_angmomMat")?,
                point_jacobian: load(&library, b"mj_jac")?,
                mul_jac_vec: load(&library, b"mj_mulJacVec")?,
                mul_jac_transpose_vec: load(&library, b"mj_mulJacTVec")?,
                ray: load(&library, b"mj_ray")?,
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
        Ok(Rc::new(Model::from_compiled(self.clone(), ptr)))
    }

    pub fn load_bundle(
        self: &Rc<Self>,
        entry: &str,
        bytes: &[u8],
        assets: &crate::Assets,
    ) -> Result<Rc<Model>, String> {
        let lowered = crate::wrappers::mj_editing::lower_attachments(entry, bytes, assets)?;
        let (bytes, assets, requests) = match &lowered {
            Some(plan) => (plan.xml.as_bytes(), &plan.assets, plan.requests.as_slice()),
            None => (bytes, assets, &[][..]),
        };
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
        self.load_with_attachments(&path, Some(&vfs.raw), requests)
    }

    pub(crate) fn load_file(self: &Rc<Self>, path: &Path) -> Result<Rc<Model>, String> {
        let path = CString::new(path.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
        self.load_from_vfs(&path, None)
    }

    pub(crate) fn load_file_document(
        self: &Rc<Self>,
        path: &Path,
        bytes: &[u8],
        assets: &crate::Assets,
    ) -> Result<Rc<Model>, String> {
        let path = std::path::absolute(path).map_err(|e| e.to_string())?;
        let path = path.to_str().ok_or("Expected a UTF-8 model path")?;
        self.load_bundle(path, bytes, assets)
    }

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
        self.load_with_attachments(path, vfs, &[])
    }

    fn load_with_attachments(
        self: &Rc<Self>,
        path: &CStr,
        vfs: Option<&MjVfs>,
        attachments: &[crate::wrappers::mj_editing::Pending],
    ) -> Result<Rc<Model>, String> {
        let vfs = vfs.map_or(null(), std::ptr::from_ref);
        callbacks::shared(|| {
            let mut error = [0; 1024];
            let ptr = unsafe {
                (self.parse)(path.as_ptr(), vfs, error.as_mut_ptr(), error.len() as c_int)
            };
            let Some(ptr) = NonNull::new(ptr) else {
                let error = error_message(&mut error);
                if let Some((_, tail)) = error.split_once("plugin ")
                    && let Some((name, _)) = tail.split_once(" not found")
                {
                    self.plugin_slot(name)?;
                }
                return Err(error);
            };
            let spec = Spec { library: self, ptr };
            if !attachments.is_empty() {
                spec.apply_attachments(attachments)?;
            }
            spec.check_plugins()?;
            let model = spec.compile(vfs)?;
            if model.raw().nplugin > 0 {
                spec.write_plugin_metadata(&model)?;
                return spec.compile(vfs).map(Rc::new);
            }
            Ok(Rc::new(model))
        })
    }
}

struct Spec<'a> {
    library: &'a Rc<Library>,
    ptr: NonNull<mjSpec>,
}

impl Spec<'_> {
    fn apply_attachments(
        &self,
        requests: &[crate::wrappers::mj_editing::Pending],
    ) -> Result<(), String> {
        let api = self.library;
        let spec = self.ptr.as_ptr();
        // The parsed spec owns the placeholder frames and model assets.
        // Copy before attaching so the same model remains available for reuse.
        unsafe {
            (api.set_deep_copy)(spec, 1);
        }
        for req in requests {
            let frame = unsafe {
                (api.find_element)(spec, crate::ObjectType::Frame as u32, req.frame.as_ptr())
            };
            if frame.is_null() {
                return Err("Missing attachment frame".into());
            }
            let model = match &req.model {
                Some(name) => unsafe { (api.find_spec)(spec, name.as_ptr()) },
                None => spec,
            };
            if model.is_null() {
                return Err("Unknown attachment model".into());
            }
            let child = match &req.source {
                Some((kind, name)) => unsafe {
                    (api.find_element)(model, *kind as u32, name.as_ptr())
                },
                // mjSpec starts with mjsElement* element in MuJoCo 4.0.1.
                None => unsafe { *model.cast::<*mut mjsElement>() },
            };
            if child.is_null() {
                return Err("Unknown attachment source".into());
            }
            let result = unsafe {
                (api.attach_element)(frame, child, req.prefix.as_ptr(), req.suffix.as_ptr())
            };
            if result.is_null() {
                return Err(unsafe { CStr::from_ptr((api.spec_error)(spec)) }
                    .to_string_lossy()
                    .into_owned());
            }
        }
        unsafe {
            (api.set_deep_copy)(spec, 0);
        }
        Ok(())
    }

    fn compile(&self, vfs: *const MjVfs) -> Result<Model, String> {
        let spec = self.ptr.as_ptr();
        let model = unsafe { (self.library.compile)(spec, vfs) };
        let ptr = NonNull::new(model).ok_or_else(|| unsafe {
            CStr::from_ptr((self.library.spec_error)(spec))
                .to_string_lossy()
                .into_owned()
        })?;
        Ok(Model::from_compiled(self.library.clone(), ptr))
    }

    fn write_plugin_metadata(&self, model: &Model) -> Result<(), String> {
        use serde_json::{Map, Value};
        let mut instances = Map::new();
        let mut anonymous = 0;
        let api = self.library;
        let m = model.raw();
        for id in 0..m.nplugin as usize {
            unsafe {
                let address = *m.name_pluginadr.add(id);
                if address < 0 {
                    return Err("MuJoCo plugin instances must have a name for MJB transfer".into());
                }
                let instance = CStr::from_ptr(m.names.add(address as usize)).to_string_lossy();
                let slot = *m.plugin.add(id);
                let kind = api.plugin_name_at_slot(slot)?;
                let plugin = &*(api.plugin_at_slot)(slot);
                let mut config = Map::new();
                for &attribute in view(plugin.attributes, plugin.nattribute as usize) {
                    let value = (api.plugin_config)(m, id as c_int, attribute);
                    if !value.is_null() && *value != 0 {
                        let attribute = CStr::from_ptr(attribute).to_string_lossy().into_owned();
                        let value = CStr::from_ptr(value).to_string_lossy().into_owned();
                        config.insert(attribute, Value::String(value));
                    }
                }
                let old = instances.insert(
                    crate::builtin_plugins::instance_key(&instance, &mut anonymous),
                    serde_json::json!({"kind": kind, "config": config}),
                );
                if old.is_some() {
                    return Err(format!("Duplicate MuJoCo plugin instance at index {id}"));
                }
            }
        }
        let value =
            CString::new(Value::Object(instances).to_string()).map_err(|e| e.to_string())?;
        let name = CString::new(crate::mjb_bundle::PLUGIN_TEXT).unwrap();
        let spec = self.ptr.as_ptr();
        unsafe {
            let element = (api.find_element)(spec, mjtObj_mjOBJ_TEXT, name.as_ptr());
            let text = if element.is_null() {
                let text = (api.add_text)(spec);
                if text.is_null() || (api.set_name)((*text).element, name.as_ptr()) != 0 {
                    return Err("Could not add MuJoCo plugin metadata".into());
                }
                text
            } else {
                (api.as_text)(element)
            };
            if text.is_null() {
                return Err("Could not access MuJoCo plugin metadata".into());
            }
            (api.set_string)((*text).data, value.as_ptr());
        }
        Ok(())
    }

    fn check_plugins(&self) -> Result<(), String> {
        let api = self.library;
        let spec = self.ptr.as_ptr();
        unsafe {
            let mut element = (api.first_element)(spec, mjtObj_mjOBJ_PLUGIN);
            while !element.is_null() {
                if let Some(plugin) = (api.as_plugin)(element).as_ref() {
                    let name = (api.spec_string)(plugin.plugin_name);
                    if !name.is_null() {
                        let name = CStr::from_ptr(name).to_str().map_err(|e| e.to_string())?;
                        if !name.is_empty() {
                            crate::builtin_plugins::check(name)?;
                        }
                    }
                }
                element = (api.next_element)(spec, element);
            }
        }
        Ok(())
    }
}

impl Drop for Spec<'_> {
    fn drop(&mut self) {
        unsafe { (self.library.delete_spec)(self.ptr.as_ptr()) };
    }
}

struct Vfs<'a> {
    library: &'a Library,
    raw: MjVfs,
}

impl<'a> Vfs<'a> {
    fn new(library: &'a Library) -> Self {
        let mut raw = MjVfs { impl_: null_mut() };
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
    fn from_compiled(library: Rc<Library>, ptr: NonNull<mjModel>) -> Self {
        // Negative sample counts allocate no storage. Native stepping expects
        // an absent buffer to have a zero count when other buffers are present.
        // The model is still exclusively owned here.
        unsafe {
            let model = ptr.as_ref();
            for (layout, count) in [
                (model.actuator_history, model.nactuator),
                (model.sensor_history, model.nsensor),
            ] {
                for id in 0..count as usize {
                    let samples = &mut *layout.add(2 * id);
                    *samples = (*samples).max(0);
                }
            }
        }
        Self { library, ptr }
    }

    pub(crate) fn plugin_kind(&self, id: usize) -> Option<&str> {
        let m = self.raw();
        let slot = *unsafe { view(m.plugin, m.nplugin as usize) }.get(id)?;
        self.library.plugin_name_at_slot(slot).ok()
    }

    pub(crate) fn plugin_config(&self, id: usize, attribute: &str) -> Option<&str> {
        let id = c_int::try_from(id).ok()?;
        let key = CString::new(attribute).ok()?;
        let value = unsafe { (self.library.plugin_config)(self.raw(), id, key.as_ptr()) };
        if value.is_null() {
            return None;
        }
        unsafe { CStr::from_ptr(value) }.to_str().ok()
    }

    pub(crate) fn name2id(&self, kind: crate::ObjectType, name: &str) -> Option<usize> {
        let name = CString::new(name).ok()?;
        usize::try_from(unsafe { (self.library.name2id)(self.raw(), kind as c_int, name.as_ptr()) })
            .ok()
    }

    pub(crate) fn id2name(&self, kind: crate::ObjectType, id: usize) -> Option<&str> {
        let ptr = unsafe { (self.library.id2name)(self.raw(), kind as c_int, id.try_into().ok()?) };
        if ptr.is_null() {
            return None;
        }
        // The model owns the names buffer.
        unsafe { CStr::from_ptr(ptr) }.to_str().ok()
    }

    pub(crate) fn actuator_info(&self, id: usize) -> Option<crate::ActuatorInfo> {
        use crate::ActuatorTransmission::*;
        let m = self.raw();
        if id >= m.nactuator as usize {
            return None;
        }
        // All per-actuator arrays have nactuator entries. Input and output
        // arrays are indexed via their own compiled addresses and widths.
        unsafe {
            let [first, second] = array(m.actuator_trnid, id);
            let first = usize::try_from(first).ok()?;
            let reference = usize::try_from(second).ok();
            let transmission = match *m.actuator_trntype.add(id) {
                kind @ (0 | 1) => Joint {
                    id: first,
                    parent: kind == 1,
                },
                2 => SliderCrank {
                    crank: first,
                    slider: reference?,
                    length: *m.actuator_cranklength.add(id),
                },
                3 => Tendon(first),
                4 => Site {
                    site: first,
                    reference,
                },
                5 => Body(first),
                6 => match reference {
                    Some(reference) => SiteOrientation {
                        site: first,
                        reference,
                    },
                    None => BallOrientation(first),
                },
                _ => return None,
            };
            let start = *m.actuator_ctrladr.add(id) as usize;
            let controls = start..start + *m.actuator_ctrlnum.add(id) as usize;
            let start = *m.actuator_outadr.add(id) as usize;
            let outputs = start..start + *m.actuator_outnum.add(id) as usize;
            let activation = usize::try_from(*m.actuator_actadr.add(id))
                .ok()
                .map(|start| start..start + *m.actuator_actnum.add(id) as usize);
            Some(crate::ActuatorInfo {
                group: *m.actuator_group.add(id),
                transmission,
                activation,
                control_limits: controls
                    .clone()
                    .map(|i| {
                        (*m.actuator_ctrllimited.add(i)).then(|| array(m.actuator_ctrlrange, i))
                    })
                    .collect(),
                activation_limit: (*m.actuator_actlimited.add(id))
                    .then(|| array(m.actuator_actrange, id)),
                force_limit: (*m.actuator_forcelimited.add(id))
                    .then(|| array(m.actuator_forcerange, id)),
                length_ranges: outputs
                    .clone()
                    .map(|i| array(m.actuator_lengthrange, i))
                    .collect(),
                controls,
                outputs,
            })
        }
    }

    pub(crate) fn actuator_input_name(&self, id: usize, input: usize) -> Option<&str> {
        let ptr = unsafe {
            (self.library.actuator_input_name)(
                self.raw(),
                id.try_into().ok()?,
                input.try_into().ok()?,
            )
        };
        if ptr.is_null() {
            return None;
        }
        // Static strings remain valid while this model holds the library.
        unsafe { CStr::from_ptr(ptr) }.to_str().ok()
    }

    pub(crate) fn is_sparse(&self) -> bool {
        unsafe { (self.library.is_sparse)(self.raw()) != 0 }
    }

    pub(crate) fn is_dual(&self) -> bool {
        unsafe { (self.library.is_dual)(self.raw()) != 0 }
    }

    pub(crate) fn is_pyramidal(&self) -> bool {
        unsafe { (self.library.is_pyramidal)(self.raw()) != 0 }
    }

    pub(crate) fn max_contact(&self, a: usize, b: usize, margin: bool) -> Option<usize> {
        let count = self.raw().ngeom as usize;
        if a >= count || b >= count {
            return None;
        }
        Some(unsafe {
            (self.library.max_contact)(self.raw(), a as c_int, b as c_int, margin.into()) as usize
        })
    }

    pub(crate) fn total_mass(&self) -> f64 {
        unsafe { (self.library.total_mass)(self.raw()) }
    }

    #[cfg(all(test, feature = "native-bindings"))]
    pub(crate) fn geom_bounding_radius_trace(&self, geom: usize) -> f64 {
        unsafe { *self.raw().geom_rbound.add(geom) }
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn mesh_polygon_normals_trace(&self, mesh: usize) -> Vec<[f64; 3]> {
        let model = self.raw();
        let start = unsafe { (*model.mesh_polyadr.add(mesh)).max(0) as usize };
        let count = unsafe { (*model.mesh_polynum.add(mesh)).max(0) as usize };
        let normals =
            unsafe { std::slice::from_raw_parts(model.mesh_polynormal.add(3 * start), 3 * count) };
        normals
            .chunks_exact(3)
            .map(|normal| [normal[0], normal[1], normal[2]])
            .collect()
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn mesh_vertex_polygons_trace(&self, mesh: usize) -> Vec<Vec<usize>> {
        let model = self.raw();
        unsafe {
            let vertex_start = (*model.mesh_vertadr.add(mesh)).max(0) as usize;
            let vertex_count = (*model.mesh_vertnum.add(mesh)).max(0) as usize;
            (0..vertex_count)
                .map(|vertex| {
                    let address = vertex_start + vertex;
                    let start = (*model.mesh_polymapadr.add(address)).max(0) as usize;
                    let count = (*model.mesh_polymapnum.add(address)).max(0) as usize;
                    std::slice::from_raw_parts(model.mesh_polymap.add(start), count)
                        .iter()
                        .map(|&polygon| polygon.max(0) as usize)
                        .collect()
                })
                .collect()
        }
    }

    pub(crate) fn raw(&self) -> &mjModel {
        // The pointer is owned by this model and was allocated by the checked ABI.
        unsafe { self.ptr.as_ref() }
    }

    pub(crate) fn integrate_pos(&self, position: &mut [f64], velocity: &[f64], dt: f64) {
        assert_eq!((position.len(), velocity.len()), self.dimensions());
        unsafe {
            (self.library.integrate_pos)(self.raw(), position.as_mut_ptr(), velocity.as_ptr(), dt)
        }
    }

    pub(crate) fn differentiate_pos(
        &self,
        first: &[f64],
        second: &[f64],
        dt: f64,
        velocity: &mut [f64],
    ) {
        assert_eq!((first.len(), velocity.len()), self.dimensions());
        assert_eq!(first.len(), second.len());
        unsafe {
            (self.library.differentiate_pos)(
                self.raw(),
                velocity.as_mut_ptr(),
                dt,
                first.as_ptr(),
                second.as_ptr(),
            )
        }
    }

    pub(crate) fn normalize_pos(&self, position: &mut [f64]) {
        assert_eq!(position.len(), self.dimensions().0);
        unsafe { (self.library.normalize)(self.raw(), position.as_mut_ptr()) }
    }

    pub(crate) fn dimensions(&self) -> (usize, usize) {
        (self.raw().nq as usize, self.raw().nv as usize)
    }

    pub(crate) fn body_parent(&self, body: usize) -> usize {
        unsafe { *self.raw().body_parentid.add(body) as usize }
    }

    pub(crate) fn geom_type(&self, geom: usize) -> i32 {
        let m = self.raw();
        assert!(geom < m.ngeom as usize);
        unsafe { *m.geom_type.add(geom) }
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

fn check_derivative_workspace(model: &mjModel, frames: usize, lengths: &[usize]) -> Result<(), String> {
    // MuJoCo's double-precision workspace vectors and the 24-byte stack
    // frames use 8-byte alignment. Check the fixed allocations before FFI.
    let bytes = lengths.iter().try_fold(24 * frames, |used, &len| {
        used.checked_add(len.checked_mul(size_of::<f64>())?)
    });
    if bytes.is_none_or(|bytes| bytes > (model.narena as usize & !7)) {
        return Err("Finite-difference workspace exceeds the native arena".into());
    }
    Ok(())
}

unsafe fn native_flex_contact_body(model: &mjModel, side: crate::ContactSide) -> i32 {
    use crate::ContactSide::*;
    let flex = match side {
        FlexVertex { flex, .. } | FlexElement { flex, .. } => flex,
        Geom(_) => unreachable!("flex contact side required"),
    };
    unsafe {
        let first_dynamic = |bodies: &[i32]| {
            bodies.iter().copied()
                .find(|&body| *model.body_treeid.add(body as usize) >= 0)
                .unwrap_or(bodies[0])
        };
        if *model.flex_interp.add(flex) != 0 {
            let start = *model.flex_nodeadr.add(flex) as usize;
            let len = *model.flex_nodenum.add(flex) as usize;
            return first_dynamic(view(model.flex_nodebodyid.add(start), len));
        }
        let start = *model.flex_vertadr.add(flex) as usize;
        match side {
            FlexVertex { vertex, .. } => *model.flex_vertbodyid.add(start + vertex),
            FlexElement { element, .. } => {
                let width = *model.flex_dim.add(flex) as usize + 1;
                let offset = *model.flex_elemdataadr.add(flex) as usize + width * element;
                let mut bodies = [0; 4];
                for (body, &vertex) in bodies.iter_mut().zip(view(model.flex_elem.add(offset), width)) {
                    *body = *model.flex_vertbodyid.add(start + vertex as usize);
                }
                first_dynamic(&bodies[..width])
            }
            Geom(_) => unreachable!(),
        }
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
        7 | 8 if data >= 0 => Shape::Mesh(data as usize),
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
    pub fn copy_data_from(&mut self, source: &Self) -> Result<(), String> {
        if !Rc::ptr_eq(&self.model, &source.model) {
            return Err("Data belongs to another model".into());
        }
        if source.raw().pstack != 0 || self.raw().pstack != 0 {
            return Err("Cannot copy data with an active stack".into());
        }
        let dest = callbacks::shared(|| unsafe {
            (self.model.library.copy_data)(self.ptr.as_ptr(), self.model.raw(), source.raw())
        });
        if dest.is_null() {
            return Err("mj_copyData failed".into());
        }
        self.body_poses.clone_from(&source.body_poses);
        self.geom_poses.clone_from(&source.geom_poses);
        self.site_poses.clone_from(&source.site_poses);
        self.flex_positions.clone_from(&source.flex_positions);
        self.camera_poses.clone_from(&source.camera_poses);
        self.light_poses.clone_from(&source.light_poses);
        self.tendon_paths.clone_from(&source.tendon_paths);
        Ok(())
    }

    pub fn try_clone(&self) -> Result<Self, String> {
        let mut data = self.model.make_data()?;
        data.copy_data_from(self)?;
        Ok(data)
    }

    #[cfg(test)]
    // Test-only mirror of the pinned 4.0.1 internal CCD ABI. This lets
    // differential tests inspect EPA's selected support face, not only its
    // final distance and witnesses.
    pub(crate) fn ccd_witness_trace(&self, geoms: [usize; 2]) -> Vec<f64> {
        self.ccd_contacts_trace(geoms, 1)
    }

    #[cfg(test)]
    pub(crate) fn ccd_contacts_trace(&self, geoms: [usize; 2], max_contacts: usize) -> Vec<f64> {
        use std::{ffi::c_void, mem::MaybeUninit};

        type CcdSize = unsafe extern "C" fn(c_int, c_int, c_int) -> usize;
        type InitCcdObj =
            unsafe extern "C" fn(*mut CcdObj, *const mjModel, *const mjData, c_int, f64);
        type Ccd =
            unsafe extern "C" fn(*const CcdConfig, *mut CcdStatus, *mut CcdObj, *mut CcdObj) -> f64;
        type Gjk = unsafe extern "C" fn(
            *mut CcdObj,
            *mut CcdObj,
            *mut f64,
            *mut f64,
            f64,
            f64,
            c_int,
        ) -> f64;

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct CcdObj {
            geom: c_int,
            geom_type: c_int,
            size: [f64; 4],
            pos: [f64; 3],
            mat: [f64; 9],
            vertindex: c_int,
            meshindex: c_int,
            flex: c_int,
            elem: c_int,
            vert: c_int,
            margin: f64,
            rotate: [f64; 4],
            suppvert: [f64; 12],
            suppind: [c_int; 4],
            nsupp: c_int,
            data: [u64; 20],
            center: Option<unsafe extern "C" fn(*mut f64, *const CcdObj)>,
            support: Option<unsafe extern "C" fn(*mut f64, *mut CcdObj, *const f64)>,
        }
        #[repr(C)]
        struct CcdConfig {
            max_iterations: c_int,
            tolerance: f64,
            max_contacts: c_int,
            dist_cutoff: f64,
            buffer: *mut c_void,
            npolygonmax: c_int,
            nmeshdegmax: c_int,
        }
        #[repr(C)]
        struct CcdStatus {
            separated: c_int,
            dist: [f64; 50],
            x1: [f64; 150],
            x2: [f64; 150],
            nx: c_int,
            max_iterations: c_int,
            tolerance: f64,
            max_contacts: c_int,
            dist_cutoff: f64,
            gjk_iterations: c_int,
            epa_iterations: c_int,
            epa_status: c_int,
        }

        unsafe {
            let library = &self.model.library._library;
            let size = *library.get::<CcdSize>(b"mjc_ccdSize").unwrap();
            let init = *library.get::<InitCcdObj>(b"mjc_initCCDObj").unwrap();
            let ccd = *library.get::<Ccd>(b"mjc_ccd").unwrap();
            let model = self.model.ptr.as_ptr();
            let raw_model = model.as_ref().unwrap();
            let bytes = size(
                raw_model.npolygonmax as c_int,
                raw_model.nmeshdegmax as c_int,
                raw_model.opt.ccd_iterations,
            );
            let mut buffer = vec![0u64; bytes.div_ceil(8)];
            let config = CcdConfig {
                max_iterations: raw_model.opt.ccd_iterations,
                tolerance: raw_model.opt.ccd_tolerance,
                max_contacts: max_contacts.clamp(1, 50) as c_int,
                dist_cutoff: 0.,
                buffer: buffer.as_mut_ptr().cast(),
                npolygonmax: raw_model.npolygonmax as c_int,
                nmeshdegmax: raw_model.nmeshdegmax as c_int,
            };
            let mut first = MaybeUninit::<CcdObj>::uninit();
            let mut second = MaybeUninit::<CcdObj>::uninit();
            init(
                first.as_mut_ptr(),
                model,
                self.ptr.as_ptr(),
                geoms[0] as c_int,
                0.,
            );
            init(
                second.as_mut_ptr(),
                model,
                self.ptr.as_ptr(),
                geoms[1] as c_int,
                0.,
            );
            let mut first = first.assume_init();
            let mut second = second.assume_init();
            if std::env::var_os("MUJOCO_PARITY_TRACE_NATIVE_GJK").is_some() {
                let gjk = *library.get::<Gjk>(b"mjc_gjk").unwrap();
                let mut gjk_first = first;
                let mut gjk_second = second;
                let mut x1 = [0.; 3];
                let mut x2 = [0.; 3];
                (gjk_first.center.unwrap())(x1.as_mut_ptr(), &gjk_first);
                (gjk_second.center.unwrap())(x2.as_mut_ptr(), &gjk_second);
                let distance = gjk(
                    &mut gjk_first,
                    &mut gjk_second,
                    x1.as_mut_ptr(),
                    x2.as_mut_ptr(),
                    1e3,
                    raw_model.opt.ccd_tolerance,
                    raw_model.opt.ccd_iterations,
                );
                println!(
                    "PARITY_DETAIL_NATIVE_GJK_SEED\tgeoms={geoms:?}\tdistance={distance:?}\tcount={}/{}\tindices={:?}/{:?}\tpoints={:?}/{:?}",
                    gjk_first.nsupp,
                    gjk_second.nsupp,
                    &gjk_first.suppind[..gjk_first.nsupp.max(0) as usize],
                    &gjk_second.suppind[..gjk_second.nsupp.max(0) as usize],
                    &gjk_first.suppvert[..3 * gjk_first.nsupp.max(0) as usize],
                    &gjk_second.suppvert[..3 * gjk_second.nsupp.max(0) as usize],
                );
            }
            let mut status = MaybeUninit::<CcdStatus>::zeroed().assume_init();
            let distance = ccd(&config, &mut status, &mut first, &mut second);
            let mut trace = vec![
                distance,
                status.nx as f64,
                status.gjk_iterations as f64,
                status.epa_iterations as f64,
                status.epa_status as f64,
                first.nsupp as f64,
                second.nsupp as f64,
            ];
            trace.extend(first.suppind[..3].iter().map(|&v| v as f64));
            trace.extend(second.suppind[..3].iter().map(|&v| v as f64));
            trace.extend_from_slice(&first.suppvert[..9]);
            trace.extend_from_slice(&second.suppvert[..9]);
            let count = (status.nx.max(0) as usize).min(max_contacts.clamp(1, 50));
            trace.extend_from_slice(&status.x1[..3 * count]);
            trace.extend_from_slice(&status.x2[..3 * count]);
            trace.extend_from_slice(&status.dist[..count]);
            trace
        }
    }

    #[cfg(test)]
    pub(crate) fn narrowphase_witness_trace(&self, geoms: [usize; 2]) -> Vec<f64> {
        let mut fromto = [0.; 6];
        let distance = unsafe {
            (self.model.library.geom_distance)(
                self.model.ptr.as_ptr(),
                self.ptr.as_ptr(),
                geoms[0] as c_int,
                geoms[1] as c_int,
                1e3,
                fromto.as_mut_ptr(),
            )
        };
        std::iter::once(distance).chain(fromto).collect()
    }

    #[cfg(test)]
    pub(crate) fn geom_support_trace(&self, geom: usize, directions: &[Vector3<f64>]) -> Vec<f64> {
        use std::mem::MaybeUninit;

        type LegacySupport = unsafe extern "C" fn(*const CcdObj, *const f64, *mut f64);
        type CcdSize = unsafe extern "C" fn(c_int, c_int, c_int) -> usize;
        type InitCcdObj =
            unsafe extern "C" fn(*mut CcdObj, *const mjModel, *const mjData, c_int, f64);

        #[repr(C)]
        struct CcdObj {
            geom: c_int,
            geom_type: c_int,
            size: [f64; 4],
            pos: [f64; 3],
            mat: [f64; 9],
            vertindex: c_int,
            meshindex: c_int,
            flex: c_int,
            elem: c_int,
            vert: c_int,
            margin: f64,
            rotate: [f64; 4],
            suppvert: [f64; 12],
            suppind: [c_int; 4],
            nsupp: c_int,
            data: [u64; 20],
            center: Option<unsafe extern "C" fn(*mut f64, *const CcdObj)>,
            support: Option<unsafe extern "C" fn(*mut f64, *mut CcdObj, *const f64)>,
        }

        unsafe {
            let library = &self.model.library._library;
            let size = *library.get::<CcdSize>(b"mjc_ccdSize").unwrap();
            let init = *library.get::<InitCcdObj>(b"mjc_initCCDObj").unwrap();
            let support = *library.get::<LegacySupport>(b"mjccd_support").unwrap();
            let model = self.model.ptr.as_ptr();
            let raw_model = model.as_ref().unwrap();
            let bytes = size(
                raw_model.npolygonmax as c_int,
                raw_model.nmeshdegmax as c_int,
                raw_model.opt.ccd_iterations,
            );
            let mut buffer = vec![0u64; bytes.div_ceil(8)];
            let mut object = MaybeUninit::<CcdObj>::uninit();
            init(
                object.as_mut_ptr(),
                model,
                self.ptr.as_ptr(),
                geom as c_int,
                0.,
            );
            let object = object.assume_init();
            let mut trace = Vec::with_capacity(3 * directions.len());
            for direction in directions {
                let direction = [direction.x, direction.y, direction.z];
                let mut point = [0.; 3];
                support(&object, direction.as_ptr(), point.as_mut_ptr());
                trace.extend(point);
            }
            // Keep scratch alive until all support callbacks have returned.
            std::hint::black_box(&mut buffer);
            trace
        }
    }

    #[cfg(test)]
    pub(crate) fn folded_flex_trace(&self) -> Vec<usize> {
        let data = self.raw();
        unsafe {
            view(data.efm_dofid, data.nefmdof.max(0) as usize)
                .iter()
                .map(|&dof| dof.max(0) as usize)
                .collect()
        }
    }

    #[cfg(test)]
    pub(crate) fn smooth_acceleration_trace(&self) -> &[f64] {
        unsafe { view(self.raw().qacc_smooth, self.model.raw().nv as usize) }
    }

    #[cfg(test)]
    pub(crate) fn generalized_constraint_force_trace(&self) -> &[f64] {
        unsafe { view(self.raw().qfrc_constraint, self.model.raw().nv as usize) }
    }

    #[cfg(test)]
    pub(crate) fn smooth_force_components_trace(&self) -> Vec<f64> {
        let data = self.raw();
        let nv = self.model.raw().nv.max(0) as usize;
        unsafe {
            [
                data.qfrc_bias,
                data.qfrc_passive,
                data.qfrc_applied,
                data.qfrc_actuator,
            ]
            .into_iter()
            .flat_map(|values| view(values, nv).iter().copied())
            .collect()
        }
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn rod_chain_force_components_trace(&self) -> Vec<f64> {
        let data = self.raw();
        let nv = self.model.raw().nv.max(0) as usize;
        unsafe {
            view(data.qfrc_spring, nv)
                .iter()
                .chain(view(data.qfrc_damper, nv))
                .copied()
                .collect()
        }
    }

    pub(crate) fn mul_m(&self, input: &[f64], half: bool) -> Vec<f64> {
        let m = self.model.raw();
        assert_eq!(input.len(), m.nv as usize);
        let mut result = vec![0.; input.len()];
        if !result.is_empty() {
            let op = if half {
                self.model.library.mul_mass2
            } else {
                self.model.library.mul_mass
            };
            unsafe { op(m, self.raw(), result.as_mut_ptr(), input.as_ptr()) };
        }
        result
    }

    pub(crate) fn solve_mass(
        &mut self,
        rhs: &[f64],
        half: bool,
        scale: Option<&[f64]>,
    ) -> Vec<f64> {
        if rhs.is_empty() {
            return Vec::new();
        }
        let m = self.model.raw();
        let nv = m.nv as usize;
        assert!(nv > 0 && rhs.len().is_multiple_of(nv) && rhs.len() <= i32::MAX as usize);
        let n = (rhs.len() / nv) as c_int;
        let mut result = vec![0.; rhs.len()];
        let ptr = self.ptr.as_ptr();
        if half {
            let weights;
            let scale = match scale {
                Some(scale) => scale,
                None => {
                    weights = unsafe { view(self.raw().qLDiagInv, nv) }
                        .iter()
                        .map(|x| x.sqrt())
                        .collect::<Vec<_>>();
                    &weights
                }
            };
            assert_eq!(scale.len(), nv);
            unsafe {
                (self.model.library.solve_mass2)(
                    m,
                    ptr,
                    result.as_mut_ptr(),
                    rhs.as_ptr(),
                    scale.as_ptr(),
                    n,
                )
            }
        } else {
            unsafe { (self.model.library.solve_mass)(m, ptr, result.as_mut_ptr(), rhs.as_ptr(), n) }
        }
        result
    }

    pub(crate) fn mass_matrix_trace(&self) -> Vec<f64> {
        let model = self.model.raw();
        let data = self.raw();
        let nv = model.nv.max(0) as usize;
        let mut matrix = vec![0.; nv * nv];
        unsafe {
            (self.model.library.full_mass)(model, data, matrix.as_mut_ptr());
        }
        matrix
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn crb_mass_matrix_probe(&self) -> Vec<f64> {
        self.mass_matrix_trace()
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn reference_factor_trace(&self) -> Vec<f64> {
        let model = self.model.raw();
        let data = self.raw();
        let factor_len = model.nC.max(0) as usize;
        let nv = model.nv.max(0) as usize;
        unsafe {
            view(data.qLD, factor_len)
                .iter()
                .chain(view(data.qLDiagInv, nv).iter())
                .copied()
                .collect()
        }
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn reference_factor_input_trace(&self) -> Vec<f64> {
        let model = self.model.raw();
        let data = self.raw();
        unsafe { view(data.M, model.nC.max(0) as usize).to_vec() }
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn reference_factor_input_layout_trace(&self) -> Vec<usize> {
        let model = self.model.raw();
        let nv = model.nv.max(0) as usize;
        let nnz = model.nC.max(0) as usize;
        unsafe {
            let rowadr = view(model.M_rowadr, nv);
            let rownnz = view(model.M_rownnz, nv);
            let colind = view(model.M_colind, nnz);
            let mut layout = Vec::with_capacity(2 * nnz);
            for row in 0..nv {
                let start = rowadr[row].max(0) as usize;
                let end = start + rownnz[row].max(0) as usize;
                for &column in &colind[start..end] {
                    layout.extend([row, column.max(0) as usize]);
                }
            }
            layout
        }
    }

    #[cfg(test)]
    pub(crate) fn effective_metric_product_trace(&self, vector: &[f64]) -> Vec<f64> {
        let model = self.model.raw();
        let data = self.raw() as *const mjData as *mut mjData;
        let mut product = vec![0.; model.nv.max(0) as usize];
        assert_eq!(product.len(), vector.len());
        unsafe {
            (self.model.library.mul_mass)(model, data, product.as_mut_ptr(), vector.as_ptr());
            (self.model.library.effective_metric_add)(
                model,
                data,
                product.as_mut_ptr(),
                vector.as_ptr(),
                1,
            );
        }
        product
    }

    #[cfg(test)]
    pub(crate) fn effective_metric_rhs_trace(&self) -> Vec<f64> {
        let data = self.raw();
        let nv = self.model.raw().nv.max(0) as usize;
        let mut rhs = unsafe { view(data.qfrc_smooth, nv).to_vec() };
        unsafe {
            if !data.efm_c.is_null() {
                for (value, &addition) in rhs.iter_mut().zip(view(data.efm_c, nv)) {
                    *value += addition;
                }
            }
            if !data.efm_ca.is_null() {
                for (value, &addition) in rhs.iter_mut().zip(view(data.efm_ca, nv)) {
                    *value += addition;
                }
            }
        }
        rhs
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn effective_preconditioner_trace(&mut self, rhs: &[f64]) -> Vec<f64> {
        let model = self.model.raw();
        let data = self.raw() as *const mjData as *mut mjData;
        let mut result = vec![0.; model.nv.max(0) as usize];
        assert_eq!(result.len(), rhs.len());
        unsafe {
            (self.model.library.effective_preconditioner)(
                model,
                data,
                result.as_mut_ptr(),
                rhs.as_ptr(),
            );
        }
        #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_PARITY_TRACE_EFF_CHOL").is_some() {
            let count = unsafe { self.raw().nefmdof.max(0) as usize };
            let order_count = self.model.raw().nefmCvert.max(0) as usize;
            let dofs = if count == 0 || self.raw().efm_dofid.is_null() {
                Vec::new()
            } else {
                unsafe { view(self.raw().efm_dofid, count).to_vec() }
            };
            let header = if self.raw().efm_L.is_null() {
                f64::NAN
            } else {
                unsafe { *self.raw().efm_L }
            };
            let order = if order_count == 0 || self.model.raw().efmC_perm.is_null() {
                Vec::new()
            } else {
                unsafe { view(self.model.raw().efmC_perm, order_count).to_vec() }
            };
            eprintln!(
                "NATIVE_EFF_CHOL active={} status={} blocks={} dofs={:?} order={:?}",
                self.raw().efm_active,
                header,
                count,
                dofs,
                order
            );
            static LOG_FACTOR: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if std::env::var_os("MUJOCO_PARITY_TRACE_EFF_CHOL_MATRIX").is_some()
                && !LOG_FACTOR.swap(true, std::sync::atomic::Ordering::Relaxed)
                && header == 1.
            {
                let nblocks = count;
                let dimension = 3 * nblocks;
                let packed = unsafe { self.raw().efm_L.add(1).cast::<i32>() };
                let n_l = unsafe { *packed }.max(0) as usize;
                let block_slots = n_l.saturating_sub(6 * nblocks) / 9;
                let packed_ints = 2 + 8 * nblocks + n_l + 2 * block_slots;
                let packed_nums = packed_ints.div_ceil(2);
                let row_nnz =
                    unsafe { std::slice::from_raw_parts(packed.add(1 + nblocks), dimension) };
                let row_adr = unsafe {
                    std::slice::from_raw_parts(packed.add(1 + nblocks + dimension), dimension)
                };
                let col_ind = unsafe {
                    std::slice::from_raw_parts(packed.add(1 + nblocks + 2 * dimension), n_l)
                };
                let bt_adr = unsafe {
                    std::slice::from_raw_parts(
                        packed.add(1 + nblocks + 2 * dimension + n_l),
                        nblocks + 1,
                    )
                };
                let bt_rows = unsafe {
                    std::slice::from_raw_parts(
                        packed.add(1 + nblocks + 2 * dimension + n_l + nblocks + 1),
                        block_slots,
                    )
                };
                let factor = unsafe {
                    std::slice::from_raw_parts(self.raw().efm_L.add(1 + packed_nums), n_l)
                };
                let mut dense = vec![0.; dimension * dimension];
                for row in 0..dimension {
                    let start = row_adr[row].max(0) as usize;
                    let end = start + row_nnz[row].max(0) as usize;
                    for address in start..end {
                        let column = col_ind[address].max(0) as usize;
                        if column < dimension {
                            dense[row * dimension + column] = factor[address];
                        }
                    }
                }
                eprintln!("NATIVE_FLEX_FACTOR order={order:?} dimension={dimension}");
                let block_pattern: Vec<Vec<usize>> = (0..nblocks)
                    .map(|p| {
                        let start = row_adr[3 * p].max(0) as usize;
                        let count = row_nnz[3 * p].max(1) as usize - 1;
                        (0..count)
                            .step_by(3)
                            .map(|i| (col_ind[start + i].max(0) as usize) / 3)
                            .collect()
                    })
                    .collect();
                let block_descendants: Vec<Vec<usize>> = (0..nblocks)
                    .map(|p| {
                        let start = bt_adr[p].max(0) as usize;
                        let end = bt_adr[p + 1].max(0) as usize;
                        bt_rows[start..end]
                            .iter()
                            .map(|&row| row.max(0) as usize)
                            .collect()
                    })
                    .collect();
                eprintln!("NATIVE_FLEX_FACTOR_PATTERN {block_pattern:?}");
                eprintln!("NATIVE_FLEX_FACTOR_DESC {block_descendants:?}");
                for (p, &start) in order.iter().take(nblocks).enumerate() {
                    let mut values = Vec::new();
                    for a in 0..3 {
                        let row = start.max(0) as usize + a;
                        let k_begin =
                            unsafe { (*self.raw().efm_K_rowadr.add(row)).max(0) as usize };
                        let k_count =
                            unsafe { (*self.raw().efm_K_rownnz.add(row)).max(0) as usize };
                        let m_begin =
                            unsafe { (*self.model.raw().M_rowadr.add(row)).max(0) as usize };
                        let m_count =
                            unsafe { (*self.model.raw().M_rownnz.add(row)).max(0) as usize };
                        let mut k_diag = 0.;
                        let mut m_diag = 0.;
                        for offset in 0..k_count {
                            let address = k_begin + offset;
                            if unsafe { *self.raw().efm_K_colind.add(address) } == row as i32 {
                                k_diag = unsafe { *self.raw().efm_K_val.add(address) };
                            }
                        }
                        for offset in 0..m_count {
                            let address = m_begin + offset;
                            if unsafe { *self.model.raw().M_colind.add(address) } == row as i32 {
                                m_diag = unsafe { *self.raw().M.add(address) };
                            }
                        }
                        values.push((k_diag, m_diag));
                    }
                    eprintln!("NATIVE_FLEX_INPUT_DIAG {p} {start} {values:?}");
                }
                for (row, values) in dense.chunks(dimension).enumerate() {
                    eprintln!("NATIVE_FLEX_FACTOR_ROW {row} {values:?}");
                }
            }
        }
        result
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn qh_solve_trace(&self, rhs: &[f64]) -> Vec<f64> {
        let model = self.model.raw();
        let data = self.raw();
        let nv = model.nv.max(0) as usize;
        assert_eq!(rhs.len(), nv);
        let mut result = rhs.to_vec();
        let function: SolveLD = unsafe {
            *self
                .model
                .library
                ._library
                .get::<SolveLD>(b"mj_solveLD\0")
                .expect("pinned MuJoCo exports mj_solveLD")
        };
        unsafe {
            function(
                result.as_mut_ptr(),
                data.qH,
                data.qHDiagInv,
                model.nv as c_int,
                1,
                model.M_rownnz,
                model.M_rowadr,
                model.M_colind,
                std::ptr::null(),
            );
        }
        result
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn effective_preconditioner_inverse_trace(&mut self) -> Vec<f64> {
        let nv = self.model.raw().nv.max(0) as usize;
        let mut result = Vec::with_capacity(nv * nv);
        for column in 0..nv {
            let mut basis = vec![0.; nv];
            basis[column] = 1.;
            result.extend(self.effective_preconditioner_trace(&basis));
        }
        result
    }

    #[cfg(test)]
    pub(crate) fn effective_pcg_product_trace(&self, vector: &[f64]) -> Vec<f64> {
        self.effective_metric_product_trace(vector)
    }

    #[cfg(test)]
    pub(crate) fn cg_preconditioner_factor_trace(&self) -> Vec<f64> {
        let model = self.model.raw();
        let data = self.raw();
        let nv = model.nv.max(0) as usize;
        let mut matrix = vec![0.; nv * nv + nv];
        unsafe {
            for row in 0..nv {
                let start = (*model.M_rowadr.add(row)).max(0) as usize;
                let count = (*model.M_rownnz.add(row)).max(0) as usize;
                for offset in 0..count {
                    let address = start + offset;
                    let column = *model.M_colind.add(address);
                    if column >= 0 && (column as usize) < nv {
                        matrix[row * nv + column as usize] = *data.qH.add(address);
                    }
                }
            }
            std::ptr::copy_nonoverlapping(data.qHDiagInv, matrix.as_mut_ptr().add(nv * nv), nv);
        }
        matrix
    }

    #[cfg(test)]
    pub(crate) fn constraint_force_trace(&self) -> &[f64] {
        unsafe { view(self.raw().efc_force, self.raw().nefc as usize) }
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn constraint_jacobian_trace(&self) -> Vec<f64> {
        let data = self.raw();
        let nv = self.model.raw().nv.max(0) as usize;
        let nefc = data.nefc.max(0) as usize;
        let mut result = vec![0.; nefc * nv];
        let mut basis = vec![0.; nv];
        let mut product = vec![0.; nefc];
        for column in 0..nv {
            basis[column] = 1.;
            unsafe {
                (self.model.library.mul_jac_vec)(
                    self.model.raw(),
                    data,
                    product.as_mut_ptr(),
                    basis.as_ptr(),
                );
            }
            for row in 0..nefc {
                result[row * nv + column] = product[row];
            }
            basis[column] = 0.;
        }
        result
    }

    pub(crate) fn nefc(&self) -> usize {
        self.raw().nefc.max(0) as usize
    }
    pub(crate) fn mul_jac_vec(&self, vector: &[f64]) -> Vec<f64> {
        let data = self.raw();
        let model = self.model.raw();
        let nv = model.nv.max(0) as usize;
        assert_eq!(vector.len(), nv);
        let mut result = vec![0.; data.nefc.max(0) as usize];
        unsafe {
            (self.model.library.mul_jac_vec)(model, data, result.as_mut_ptr(), vector.as_ptr());
        }
        result
    }

    pub(crate) fn mul_jac_t_vec(&self, vector: &[f64]) -> Vec<f64> {
        let data = self.raw();
        let model = self.model.raw();
        assert_eq!(vector.len(), data.nefc.max(0) as usize);
        let mut result = vec![0.; model.nv.max(0) as usize];
        unsafe {
            (self.model.library.mul_jac_transpose_vec)(
                model,
                data,
                result.as_mut_ptr(),
                vector.as_ptr(),
            );
        }
        result
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn mass_product_trace(&mut self, vector: &[f64]) -> Vec<f64> {
        let model = self.model.raw();
        let data = self.raw();
        assert_eq!(vector.len(), model.nv.max(0) as usize);
        let mut result = vec![0.; vector.len()];
        unsafe {
            (self.model.library.mul_mass)(
                model,
                data as *const mjData as *mut mjData,
                result.as_mut_ptr(),
                vector.as_ptr(),
            );
        }
        result
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn constraint_reference_trace(&self) -> Vec<f64> {
        let data = self.raw();
        unsafe { view(data.efc_aref, data.nefc.max(0) as usize).to_vec() }
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn constraint_residual_trace(&self) -> Vec<f64> {
        let model = self.model.raw();
        let data = self.raw();
        let count = data.nefc.max(0) as usize;
        let mut residual = vec![0.; count];
        unsafe {
            (self.model.library.mul_jac_vec)(model, data, residual.as_mut_ptr(), data.qacc);
            for (value, &reference) in residual.iter_mut().zip(view(data.efc_aref, count).iter()) {
                *value -= reference;
            }
        }
        residual
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn constraint_residual_for_acceleration_trace(
        &mut self,
        acceleration: &[f64],
    ) -> Vec<f64> {
        let model = self.model.raw();
        let data = self.raw();
        let nv = model.nv.max(0) as usize;
        let count = data.nefc.max(0) as usize;
        assert_eq!(acceleration.len(), nv);
        let mut residual = vec![0.; count];
        unsafe {
            let qacc = view_mut(data.qacc, nv);
            let saved = qacc.to_vec();
            qacc.copy_from_slice(acceleration);
            (self.model.library.mul_jac_vec)(model, data, residual.as_mut_ptr(), data.qacc);
            qacc.copy_from_slice(&saved);
            for (value, &reference) in residual.iter_mut().zip(view(data.efc_aref, count).iter()) {
                *value -= reference;
            }
        }
        residual
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn constraint_jacobian_columns_trace(&self, row: usize) -> Vec<usize> {
        let data = self.raw();
        unsafe {
            if data.efc_J_rownnz.is_null() || data.efc_J_rowadr.is_null() {
                return (0..self.model.raw().nv.max(0) as usize).collect();
            }
            let start = (*data.efc_J_rowadr.add(row)).max(0) as usize;
            let count = (*data.efc_J_rownnz.add(row)).max(0) as usize;
            (start..start + count)
                .map(|address| (*data.efc_J_colind.add(address)).max(0) as usize)
                .collect()
        }
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn subtree_center_trace(&self) -> Vec<f64> {
        let model = self.model.raw();
        let data = self.raw();
        let count = model.nbody.max(0) as usize * 3;
        unsafe { view(data.subtree_com, count).to_vec() }
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn spatial_dof_trace(&self) -> Vec<f64> {
        let model = self.model.raw();
        let data = self.raw();
        let count = model.nv.max(0) as usize * 6;
        unsafe { view(data.cdof, count).to_vec() }
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn rne_input_trace(&self) -> Vec<f64> {
        let model = self.model.raw();
        let data = self.raw();
        let bodies = model.nbody.max(0) as usize;
        unsafe {
            view(data.cvel, bodies * 6)
                .iter()
                .chain(view(data.cinert, bodies * 10))
                .copied()
                .collect()
        }
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn rne_acceleration_trace(&self) -> Vec<f64> {
        let model = self.model.raw();
        let data = self.raw();
        let bodies = model.nbody.max(0) as usize;
        let dofs = model.nv.max(0) as usize;
        let mut result = vec![0.; bodies * 6];
        unsafe {
            for component in 0..3 {
                result[3 + component] = -model.opt.gravity[component];
            }
            for body in 1..bodies {
                let start = (*model.body_dofadr.add(body)).max(0) as usize;
                let count = (*model.body_dofnum.add(body)).max(0) as usize;
                let parent = *model.body_parentid.add(body) as usize;
                let mut local = [0.; 6];
                for dof in start..(start + count).min(dofs) {
                    let speed = *data.qvel.add(dof);
                    for component in 0..6 {
                        local[component] += *data.cdof_dot.add(6 * dof + component) * speed;
                    }
                }
                for component in 0..6 {
                    result[6 * body + component] =
                        result[6 * parent + component] + local[component];
                }
            }
        }
        result
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn rne_bias_trace(&self) -> Vec<f64> {
        let model = self.model.raw();
        let data = self.raw();
        unsafe { view(data.qfrc_bias, model.nv.max(0) as usize).to_vec() }
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn constraint_position_velocity_trace(&self) -> (Vec<f64>, Vec<f64>) {
        let data = self.raw();
        unsafe {
            let count = data.nefc.max(0) as usize;
            (
                view(data.efc_pos, count)
                    .iter()
                    .zip(view(data.efc_margin, count))
                    .map(|(position, margin)| position - margin)
                    .collect(),
                view(data.efc_vel, count).to_vec(),
            )
        }
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn constraint_impedance_trace(&self) -> Vec<f64> {
        let data = self.raw();
        let count = data.nefc.max(0) as usize;
        unsafe {
            (0..count)
                .map(|index| *data.efc_KBIP.add(4 * index + 2))
                .collect()
        }
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn body_inverse_weight_trace(&self) -> Vec<f64> {
        let model = self.model.raw();
        unsafe { view(model.body_invweight0, 2 * model.nbody.max(0) as usize).to_vec() }
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn body_mass_trace(&self) -> Vec<f64> {
        let model = self.model.raw();
        unsafe { view(model.body_mass, model.nbody.max(0) as usize).to_vec() }
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn body_simple_trace(&self) -> Vec<u8> {
        let model = self.model.raw();
        unsafe { view(model.body_simple, model.nbody.max(0) as usize).to_vec() }
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn compiled_body_inertia_trace(&self) -> Vec<f64> {
        let model = self.model.raw();
        let count = model.nbody.max(0) as usize;
        unsafe {
            (0..count)
                .flat_map(|body| {
                    let root = *model.body_rootid.add(body) as f64;
                    array::<_, 3>(model.body_ipos, body)
                        .into_iter()
                        .chain(array::<_, 4>(model.body_iquat, body))
                        .chain(array::<_, 3>(model.body_inertia, body))
                        .chain([*model.body_mass.add(body), root])
                })
                .collect()
        }
    }

    #[cfg(test)]
    pub(crate) fn body_transform_trace(&self, body: usize) -> Vec<f64> {
        let data = self.raw();
        unsafe {
            std::iter::once(body as f64)
                .chain(array::<_, 3>(data.xpos, body))
                .chain(array::<_, 9>(data.xmat, body))
                .chain(array::<_, 3>(data.xipos, body))
                .chain(array::<_, 9>(data.ximat, body))
                .collect()
        }
    }

    #[cfg(test)]
    pub(crate) fn geom_local_pose_trace(&self, geom: usize) -> Vec<f64> {
        let model = self.model.raw();
        unsafe {
            std::iter::once(*model.geom_sameframe.add(geom) as f64)
                .chain(array::<_, 3>(model.geom_pos, geom))
                .chain(array::<_, 4>(model.geom_quat, geom))
                .collect()
        }
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn geom_world_position_trace(&self, geom: usize) -> [f64; 3] {
        self.geom_poses[geom].translation.vector.into()
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn geom_world_rotation_trace(&self, geom: usize) -> [f64; 9] {
        let matrix = crate::collision::geometry_query::rotation_matrix(&self.geom_poses[geom]);
        std::array::from_fn(|index| matrix[(index / 3, index % 3)])
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn body_names_trace(&self) -> Vec<String> {
        let model = self.model.raw();
        unsafe {
            (0..model.nbody.max(0) as usize)
                .map(|body| {
                    let address = *model.name_bodyadr.add(body);
                    if address < 0 {
                        String::new()
                    } else {
                        CStr::from_ptr(model.names.add(address as usize))
                            .to_string_lossy()
                            .into_owned()
                    }
                })
                .collect()
        }
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn geom_body_ids_trace(&self) -> Vec<usize> {
        let model = self.model.raw();
        unsafe {
            view(model.geom_bodyid, model.ngeom.max(0) as usize)
                .iter()
                .map(|&body| body.max(0) as usize)
                .collect()
        }
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn constraint_diagonal_trace(&self) -> Vec<f64> {
        let data = self.raw();
        unsafe { view(data.efc_D, data.nefc.max(0) as usize).to_vec() }
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn constraint_regularizer_trace(&self) -> Vec<f64> {
        let data = self.raw();
        unsafe { view(data.efc_R, data.nefc.max(0) as usize).to_vec() }
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn constraint_metric_diagonal_trace(&self) -> Vec<f64> {
        let data = self.raw();
        unsafe { view(data.efc_diagA, data.nefc.max(0) as usize).to_vec() }
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn discrete_metric_diagonal_trace(&self) -> Vec<f64> {
        let data = self.raw();
        let nv = self.model.raw().nv.max(0) as usize;
        if data.efm_sdiag.is_null() {
            return Vec::new();
        }
        unsafe { view(data.efm_sdiag, nv).to_vec() }
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn effective_metric_diagonal_trace(&self) -> Vec<f64> {
        let data = self.raw();
        let nv = self.model.raw().nv.max(0) as usize;
        if data.efm_diag.is_null() {
            return vec![0.; nv];
        }
        unsafe { view(data.efm_diag, nv).to_vec() }
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn discrete_metric_base_trace(&self) -> Vec<f64> {
        let nv = self.model.raw().nv.max(0) as usize;
        let mass = self.mass_matrix_trace();
        let sdiag = self.discrete_metric_diagonal_trace();
        (0..nv)
            .map(|dof| mass[dof * nv + dof] + sdiag[dof])
            .collect()
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn discrete_flex_diagonal_trace(&self) -> Vec<f64> {
        let nv = self.model.raw().nv.max(0) as usize;
        let mut diagonal = vec![0.; nv];
        for (row, column, value) in self.discrete_flex_metric_trace() {
            if row == column {
                diagonal[row] = value;
            }
        }
        diagonal
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn discrete_qh_diagonal_trace(&self) -> Vec<f64> {
        self.discrete_metric_base_trace()
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn plastic_trace(&self) -> Vec<f64> {
        let count = self.model.raw().nplastic.max(0) as usize;
        if count == 0 || self.raw().plastic.is_null() {
            return Vec::new();
        }
        unsafe { view(self.raw().plastic, count).to_vec() }
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn dof_axis_trace(&self) -> Vec<f64> {
        let nv = self.model.raw().nv.max(0) as usize;
        let cdof = self.raw().cdof;
        if nv == 0 || cdof.is_null() {
            return Vec::new();
        }
        unsafe {
            (0..nv)
                .flat_map(|dof| {
                    let joint = *self.model.raw().dof_jntid.add(dof) as usize;
                    // mjJNT_SLIDE is enum value 2; cdof stores angular then
                    // linear components, while the Rust trace records the
                    // joint's world axis for either kind.
                    let component = if *self.model.raw().jnt_type.add(joint) == 2 {
                        3
                    } else {
                        0
                    };
                    view(cdof.add(6 * dof + component), 3).iter().copied()
                })
                .collect()
        }
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn rod_chain_weights_trace(&mut self, flex: usize) -> Vec<f64> {
        use std::ptr;

        let model = self.model.raw();
        let address = unsafe { *model.flex_bendingadr.add(flex) };
        if address < 0 {
            return Vec::new();
        }
        let address = address as usize;
        let hinges = unsafe { *model.flex_bending.add(address) as usize };
        let mut stiffness = vec![0.; 9 * hinges];
        let mut damping = vec![0.; 9 * hinges];
        let function: RodChain = unsafe {
            *self
                .model
                .library
                ._library
                .get::<RodChain>(b"mj_rodChain\0")
                .expect("pinned MuJoCo exports mj_rodChain")
        };
        let result = unsafe {
            function(
                model,
                self.raw() as *const mjData as *mut mjData,
                flex as c_int,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                stiffness.as_mut_ptr(),
                damping.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        if result == 0 {
            return Vec::new();
        }
        stiffness.extend(damping);
        stiffness
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn rod_chain_frame_trace(&mut self, flex: usize) -> Vec<f64> {
        use std::ptr;

        let model = self.model.raw();
        let address = unsafe { *model.flex_bendingadr.add(flex) };
        if address < 0 {
            return Vec::new();
        }
        let address = address as usize;
        let hinges = unsafe { *model.flex_bending.add(address) as usize };
        let edges = hinges + 1;
        let mut state = vec![0.; 6 * edges + hinges];
        let function: RodChain = unsafe {
            *self
                .model
                .library
                ._library
                .get::<RodChain>(b"mj_rodChain\0")
                .expect("pinned MuJoCo exports mj_rodChain")
        };
        let result = unsafe {
            function(
                model,
                self.raw() as *const mjData as *mut mjData,
                flex as c_int,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                state.as_mut_ptr(),
            )
        };
        if result == 0 { Vec::new() } else { state }
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn rod_chain_angles_trace(&self, flex: usize) -> Vec<f64> {
        let model = self.model.raw();
        let data = self.raw();
        unsafe {
            let address = *model.flex_bendingadr.add(flex);
            if address < 0 {
                return Vec::new();
            }
            let address = address as usize;
            let bending = model.flex_bending.add(address);
            let count = *bending as usize;
            if count == 0 {
                return Vec::new();
            }
            let vertadr = *model.flex_vertadr.add(flex) as usize;
            let first_vertex = *bending.add(1) as usize;
            let second_vertex = *bending.add(2) as usize;
            let root_clamped = *model.flex_vertbodyid.add(vertadr + first_vertex)
                == *model.flex_vertbodyid.add(vertadr + second_vertex);
            let mut joints = Vec::with_capacity(count + 1);
            let first_joint = *bending.add(1 + 7) as isize;
            joints.push(if root_clamped || first_joint < 1 {
                -1
            } else {
                first_joint - 1
            });
            for hinge in 0..count {
                joints.push(*bending.add(1 + 10 * hinge + 7) as isize);
            }
            joints
                .into_iter()
                .map(|joint| {
                    if joint < 0 {
                        0.
                    } else {
                        let qpos = *model.jnt_qposadr.add(joint as usize) as usize;
                        *data.qpos.add(qpos) - *model.qpos0.add(qpos)
                    }
                })
                .collect()
        }
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn discrete_flex_metric_trace(&self) -> Vec<(usize, usize, f64)> {
        let data = self.raw();
        let nv = self.model.raw().nv.max(0) as usize;
        if data.efm_K_rownnz.is_null() || data.efm_K_rowadr.is_null() {
            return Vec::new();
        }
        unsafe {
            let rownnz = view(data.efm_K_rownnz, nv);
            let rowadr = view(data.efm_K_rowadr, nv);
            let result = (0..nv)
                .flat_map(|row| {
                    let start = rowadr[row].max(0) as usize;
                    let count = rownnz[row].max(0) as usize;
                    (start..start + count).map(move |address| {
                        (
                            row,
                            (*data.efm_K_colind.add(address)).max(0) as usize,
                            *data.efm_K_val.add(address),
                        )
                    })
                })
                .collect();
            result
        }
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn noslip_delassus_trace(&self) -> Vec<f64> {
        let data = self.raw();
        let count = data.nefc.max(0) as usize;
        if count == 0 || data.efc_AR.is_null() {
            return Vec::new();
        }
        let mut matrix = vec![0.; count * count];
        unsafe {
            if data.efc_AR_rownnz.is_null() {
                for row in 0..count {
                    for column in 0..count {
                        matrix[row * count + column] = *data.efc_AR.add(row * count + column);
                    }
                }
            } else {
                let selected_rows = std::env::var("MUJOCO_PARITY_TRACE_AR_PATTERN")
                    .ok()
                    .map(|rows| {
                        rows.split(',')
                            .filter_map(|row| row.trim().parse::<usize>().ok())
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                for row in 0..count {
                    let start = (*data.efc_AR_rowadr.add(row)).max(0) as usize;
                    let nnz = (*data.efc_AR_rownnz.add(row)).max(0) as usize;
                    if selected_rows.contains(&row) {
                        let columns = (start..start + nnz)
                            .map(|offset| *data.efc_AR_colind.add(offset))
                            .collect::<Vec<_>>();
                        println!("PARITY_NATIVE_AR_PATTERN\t{row}\t{columns:?}");
                    }
                    for offset in start..start + nnz {
                        let column = (*data.efc_AR_colind.add(offset)).max(0) as usize;
                        if column < count {
                            matrix[row * count + column] = *data.efc_AR.add(offset);
                        }
                    }
                }
            }
            for i in 0..count {
                matrix[i * count + i] -= *data.efc_R.add(i);
            }
        }
        matrix
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn noslip_whitened_trace(&self) -> Vec<f64> {
        let model = self.model.raw();
        let data = self.raw();
        let count = data.nefc.max(0) as usize;
        let nv = model.nv.max(0) as usize;
        if count == 0 || nv == 0 || data.efc_Y.is_null() {
            return Vec::new();
        }
        let mut matrix = vec![0.; count * nv];
        unsafe {
            if data.efc_Y_rownnz.is_null() {
                matrix.copy_from_slice(view(data.efc_Y, count * nv));
            } else {
                for row in 0..count {
                    let start = (*data.efc_Y_rowadr.add(row)).max(0) as usize;
                    let nnz = (*data.efc_Y_rownnz.add(row)).max(0) as usize;
                    for address in start..start + nnz {
                        let column = (*data.efc_Y_colind.add(address)).max(0) as usize;
                        if column < nv {
                            matrix[row * nv + column] = *data.efc_Y.add(address);
                        }
                    }
                }
            }
        }
        matrix
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn noslip_factor_trace(&self) -> Vec<f64> {
        let model = self.model.raw();
        let data = self.raw();
        let nv = model.nv.max(0) as usize;
        let use_qh = data.efm_active != 0 && (!data.efm_diag.is_null() || data.nefmK > 0);
        let factor = if use_qh {
            (data.qH, data.qHDiagInv)
        } else {
            (data.qLD, data.qLDiagInv)
        };
        let (values, inverse_diagonal) = factor;
        if nv == 0 || values.is_null() || inverse_diagonal.is_null() {
            return Vec::new();
        }
        let factor_len = model.nC.max(0) as usize;
        unsafe {
            view(values, factor_len)
                .iter()
                .chain(view(inverse_diagonal, nv).iter())
                .copied()
                .collect()
        }
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn noslip_rhs_trace(&self) -> Vec<f64> {
        let data = self.raw();
        unsafe { view(data.efc_b, data.nefc.max(0) as usize).to_vec() }
    }

    #[cfg(test)]
    pub(crate) fn constraint_metadata_trace(&self) -> Vec<String> {
        let data = self.raw();
        let count = data.nefc.max(0) as usize;
        unsafe {
            (0..count)
                .map(|index| {
                    format!(
                        "type {} id {} state {} aref {:.17e} D {:.17e}",
                        *data.efc_type.add(index),
                        *data.efc_id.add(index),
                        *data.efc_state.add(index),
                        *data.efc_aref.add(index),
                        *data.efc_D.add(index),
                    )
                })
                .collect()
        }
    }

    #[cfg(test)]
    pub(crate) fn contact_geom_transform_trace(&self) -> Vec<f64> {
        let data = self.raw();
        let count = data.ncon.max(0) as usize;
        unsafe {
            view(data.contact, count)
                .iter()
                .flat_map(|contact| contact.geom)
                .flat_map(|id| {
                    if id < 0 {
                        return Vec::new().into_iter();
                    }
                    let id = id as usize;
                    let position = array::<_, 3>(data.geom_xpos, id);
                    let rotation = array::<_, 9>(data.geom_xmat, id);
                    std::iter::once(id as f64)
                        .chain(position)
                        .chain(rotation)
                        .collect::<Vec<_>>()
                        .into_iter()
                })
                .collect()
        }
    }

    #[cfg(test)]
    pub(crate) fn contact_geom_quaternion_trace(&self) -> Vec<f64> {
        let data = self.raw();
        let count = data.ncon.max(0) as usize;
        unsafe {
            view(data.contact, count)
                .iter()
                .flat_map(|contact| contact.geom)
                .flat_map(|id| {
                    if id < 0 {
                        return Vec::new().into_iter();
                    }
                    let id = id as usize;
                    std::iter::once(id as f64)
                        .chain(array::<_, 4>(data.geom_xquat, id))
                        .collect::<Vec<_>>()
                        .into_iter()
                })
                .collect()
        }
    }

    #[cfg(test)]
    pub(crate) fn contact_geometry_trace(&self) -> Vec<f64> {
        let data = self.raw();
        let count = usize::try_from(data.ncon).unwrap_or(0);
        unsafe {
            view(data.contact, count)
                .iter()
                .flat_map(|contact| {
                    [contact.geom[0] as f64, contact.geom[1] as f64]
                        .into_iter()
                        .chain(contact.pos)
                        .chain(contact.frame[..3].iter().copied())
                        .chain([contact.dist])
                })
                .collect()
        }
    }

    #[cfg(test)]
    pub(crate) fn flex_position_trace(&self) -> Vec<f64> {
        self.flex_positions
            .iter()
            .flat_map(|position| position.iter().copied())
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn contact_geom_names_trace(&self) -> Vec<String> {
        let data = self.raw();
        let model = self.model.raw();
        let count = usize::try_from(data.ncon).unwrap_or(0);
        unsafe {
            view(data.contact, count)
                .iter()
                .flat_map(|contact| contact.geom)
                .map(|id| {
                    if id < 0 {
                        return String::new();
                    }
                    let address = *model.name_geomadr.add(id as usize);
                    if address < 0 {
                        return String::new();
                    }
                    CStr::from_ptr(model.names.add(address as usize))
                        .to_string_lossy()
                        .into_owned()
                })
                .collect()
        }
    }

    #[cfg(test)]
    pub(crate) fn solver_iterations_trace(&self) -> Vec<u32> {
        let data = self.raw();
        let islands = (data.nisland.max(0) as usize).min(data.solver_niter.len());
        #[cfg(feature = "rust-engine")]
        if std::env::var_os("MUJOCO_PARITY_TRACE_ISLANDS").is_some() {
            for island in 0..islands {
                let dof_start = unsafe { (*data.island_idofadr.add(island)).max(0) as usize };
                let dof_count = unsafe { (*data.island_nv.add(island)).max(0) as usize };
                let row_start = unsafe { (*data.island_iefcadr.add(island)).max(0) as usize };
                let row_count = unsafe { (*data.island_nefc.add(island)).max(0) as usize };
                let dofs = unsafe { view(data.map_idof2dof.add(dof_start), dof_count).to_vec() };
                let rows = unsafe { view(data.map_iefc2efc.add(row_start), row_count).to_vec() };
                println!(
                    "PARITY_NATIVE_ISLAND\t{island}\tdofs={} {:?}..{:?}\trows={} {:?}",
                    dofs.len(),
                    dofs.first(),
                    dofs.last(),
                    rows.len(),
                    rows
                );
            }
        }
        data.solver_niter[..islands]
            .iter()
            .map(|&iterations| iterations.max(0) as u32)
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn solver_improvement_trace(&self) -> Vec<Vec<f64>> {
        let data = self.raw();
        let options = &self.model.raw().opt;
        const SOLVER_STATS_PER_ISLAND: usize = 200;
        let islands = (data.nisland.max(0) as usize).min(data.solver_niter.len());
        (0..islands)
            .map(|island| {
                let iterations =
                    (data.solver_niter[island].max(0) as usize).min(SOLVER_STATS_PER_ISLAND);
                data.solver[island * SOLVER_STATS_PER_ISLAND..]
                    .iter()
                    .take(iterations)
                    .map(|stat| {
                        #[cfg(test)]
                        if std::env::var_os("MUJOCO_PARITY_TRACE_NEWTON").is_some() {
                            println!(
                                "PARITY_DETAIL_NATIVE_SOLVER\tisland={island}\tsolver={}\ttolerance={:.17e}\tgradient={:.17e}\tline_slope={:.17e}\timprovement={:.17e}\tline_evaluations={}",
                                options.solver,
                                options.tolerance,
                                stat.gradient,
                                stat.lineslope,
                                stat.improvement,
                                stat.neval
                            );
                        }
                        stat.improvement
                    })
                    .collect()
            })
            .collect()
    }

    pub(crate) fn inverse_skip(
        &mut self,
        acceleration: &[f64],
        skip: crate::DynamicsSkip,
        skip_sensors: bool,
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<(), String> {
        self.check_inverse_integrator()?;
        if skip == crate::DynamicsSkip::None {
            self.preflight_inverse_contacts()?;
        }
        let model = self.model.raw();
        let n = model.nv as usize;
        let qacc = self.raw().qacc;
        callbacks::with_callbacks(
            &self.model.library,
            self.ptr.as_ptr(),
            callbacks,
            None,
            || unsafe {
                let saved = view(qacc, n).to_vec();
                view_mut(qacc, n).copy_from_slice(acceleration);
                (self.model.library.inverse_skip)(
                    model,
                    self.ptr.as_ptr(),
                    skip as c_int,
                    skip_sensors.into(),
                );
                view_mut(qacc, n).copy_from_slice(&saved);
            },
        )?;
        self.refresh_poses();
        Ok(())
    }

    pub(crate) fn frame_jac(
        &self,
        kind: crate::ObjectType,
        id: usize,
        linear: &mut [f64],
        angular: &mut [f64],
    ) -> Result<(), String> {
        use crate::ObjectType::*;
        let id = self.spatial_id(kind, id).ok_or("Unknown spatial object")?;
        let api = &self.model.library;
        let func = match kind {
            XBody => api.jac_body,
            Body => api.jac_body_com,
            Geom => api.jac_geom,
            Site => api.jac_site,
            _ => unreachable!(),
        };
        unsafe {
            func(
                self.model.raw(),
                self.raw(),
                linear.as_mut_ptr(),
                angular.as_mut_ptr(),
                id,
            )
        };
        Ok(())
    }

    pub(crate) fn jac_dot(
        &self,
        body: usize,
        point: [f64; 3],
        linear: &mut [f64],
        angular: &mut [f64],
    ) {
        unsafe {
            (self.model.library.jac_dot)(
                self.model.raw(),
                self.raw(),
                linear.as_mut_ptr(),
                angular.as_mut_ptr(),
                point.as_ptr(),
                body as c_int,
            )
        }
    }

    pub(crate) fn subtree_matrix(&mut self, body: usize, angular: bool, out: &mut [f64]) {
        let api = &self.model.library;
        let func = if angular {
            api.angmom_mat
        } else {
            api.jac_subtree_com
        };
        unsafe {
            func(
                self.model.raw(),
                self.ptr.as_ptr(),
                out.as_mut_ptr(),
                body as c_int,
            )
        }
    }

    pub(crate) fn point_jacobian(
        &self,
        body: usize,
        point: [f64; 3],
        linear: &mut [f64],
        angular: &mut [f64],
    ) {
        unsafe {
            (self.model.library.point_jacobian)(
                self.model.raw(),
                self.raw(),
                linear.as_mut_ptr(),
                angular.as_mut_ptr(),
                point.as_ptr(),
                body as c_int,
            );
        }
    }

    pub(crate) fn geom_distance(
        &mut self,
        first: usize,
        second: usize,
        cutoff: f64,
    ) -> Result<crate::GeomDistance, String> {
        let m = self.model.raw();
        if first >= m.ngeom as usize || second >= m.ngeom as usize {
            return Err("Invalid geom ID".into());
        }
        let mut points = [[0.; 3]; 2];
        let distance = unsafe {
            (self.model.library.geom_distance)(
                m,
                self.ptr.as_ptr(),
                first as c_int,
                second as c_int,
                cutoff,
                points.as_flattened_mut().as_mut_ptr(),
            )
        };
        Ok(crate::GeomDistance { distance, points })
    }

    pub(crate) fn inside_site(&self, site: usize, point: [f64; 3]) -> Result<bool, String> {
        if site >= self.model.raw().nsite as usize {
            return Err("Invalid site ID".into());
        }
        Ok(unsafe {
            (self.model.library.inside_site)(
                self.model.raw(),
                self.raw(),
                site as c_int,
                point.as_ptr(),
            )
        } != 0)
    }

    pub(crate) fn ray_geom(
        &self,
        id: usize,
        origin: [f64; 3],
        direction: [f64; 3],
    ) -> Result<Option<crate::RayHit>, String> {
        let m = self.model.raw();
        if id >= m.ngeom as usize {
            return Err("Invalid geom ID".into());
        }
        let kind = self.model.geom_type(id);
        let lib = &self.model.library;
        let d = self.raw();
        let mut normal = [0.; 3];
        // Validate the type before dispatch. MuJoCo raises a fatal error on a mismatched asset.
        let distance = unsafe {
            match kind {
                1 | 7 => {
                    let cast = if kind == 1 {
                        lib.ray_hfield
                    } else {
                        lib.ray_mesh
                    };
                    cast(
                        m,
                        d,
                        id as c_int,
                        origin.as_ptr(),
                        direction.as_ptr(),
                        normal.as_mut_ptr(),
                    )
                }
                0 | 2..=6 => (lib.ray_geom)(
                    d.geom_xpos.add(3 * id),
                    d.geom_xmat.add(9 * id),
                    m.geom_size.add(3 * id),
                    origin.as_ptr(),
                    direction.as_ptr(),
                    kind,
                    normal.as_mut_ptr(),
                ),
                _ => return Err("Native MuJoCo requires a scene ray for SDF geoms".into()),
            }
        };
        Ok((distance >= 0.).then_some(crate::RayHit {
            geom: id,
            distance,
            normal,
        }))
    }

    pub(crate) fn ray_flex(
        &self,
        id: usize,
        origin: [f64; 3],
        direction: [f64; 3],
        options: crate::FlexRayOptions,
    ) -> Result<Option<crate::FlexRayHit>, String> {
        if id >= self.model.raw().nflex as usize {
            return Err("Invalid flex ID".into());
        }
        let mut vertex = -1;
        let mut normal = [0.; 3];
        let distance = unsafe {
            (self.model.library.ray_flex)(
                self.model.raw(),
                self.ptr.as_ptr(),
                options.layer,
                options.vertices,
                options.edges,
                options.faces,
                options.skin,
                id as c_int,
                origin.as_ptr(),
                direction.as_ptr(),
                &mut vertex,
                normal.as_mut_ptr(),
            )
        };
        Ok((distance >= 0.).then_some(crate::FlexRayHit {
            vertex: vertex as usize,
            distance,
            normal,
        }))
    }

    pub(crate) fn multi_ray(
        &mut self,
        origin: [f64; 3],
        directions: &[[f64; 3]],
        options: crate::RayOptions,
        cutoff: f64,
    ) -> Vec<Option<crate::RayHit>> {
        let groups = options.geom_group.map(|groups| groups.map(u8::from));
        let n = directions.len();
        let mut geoms = vec![-1; n];
        let mut distances = vec![-1.; n];
        let mut normals = vec![[0.; 3]; n];
        unsafe {
            (self.model.library.multi_ray)(
                self.model.raw(),
                self.ptr.as_ptr(),
                origin.as_ptr(),
                directions.as_flattened().as_ptr(),
                groups.as_ref().map_or(null(), |g| g.as_ptr()),
                options.include_static,
                options.exclude_body.map_or(-1, |id| id as c_int),
                geoms.as_mut_ptr(),
                distances.as_mut_ptr(),
                normals.as_flattened_mut().as_mut_ptr(),
                n as c_int,
                cutoff,
            )
        };
        geoms
            .into_iter()
            .zip(distances)
            .zip(normals)
            .map(|((geom, distance), normal)| {
                (geom >= 0).then_some(crate::RayHit {
                    geom: geom as usize,
                    distance,
                    normal,
                })
            })
            .collect()
    }

    pub(crate) fn ray(
        &self,
        origin: [f64; 3],
        direction: [f64; 3],
        options: crate::RayOptions,
    ) -> Option<crate::RayHit> {
        let groups = options.geom_group.map(|groups| groups.map(u8::from));
        let group = groups.as_ref().map_or(null(), |groups| groups.as_ptr());
        let mut geom = -1;
        let mut normal = [0.; 3];
        let distance = unsafe {
            (self.model.library.ray)(
                self.model.raw(),
                self.raw(),
                origin.as_ptr(),
                direction.as_ptr(),
                group,
                options.include_static,
                options.exclude_body.map_or(-1, |id| id as c_int),
                &mut geom,
                normal.as_mut_ptr(),
            )
        };
        (distance >= 0.).then_some(crate::RayHit {
            geom: geom as usize,
            distance,
            normal,
        })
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

    pub(crate) fn raw(&self) -> &mjData {
        unsafe { self.ptr.as_ref() }
    }

    pub(crate) fn qpos_qvel_mut(&mut self) -> (&mut [f64], &mut [f64]) {
        let data = self.raw();
        let model = self.model.raw();
        // MuJoCo allocates position and velocity in distinct regions of mjData.
        unsafe {
            (
                view_mut(data.qpos, model.nq as usize),
                view_mut(data.qvel, model.nv as usize),
            )
        }
    }

    pub(crate) fn subtree_vel(&mut self) -> Vec<crate::SubtreeMotion> {
        let model = self.model.raw();
        unsafe { (self.model.library.subtree_vel)(model, self.ptr.as_ptr()) };
        let d = self.raw();
        (0..model.nbody as usize)
            .map(|id| {
                let read = |ptr: *const f64| unsafe { *ptr.add(3 * id).cast::<[f64; 3]>() };
                crate::SubtreeMotion {
                    center_of_mass: read(d.subtree_com),
                    linear_velocity: read(d.subtree_linvel),
                    angular_momentum: read(d.subtree_angmom),
                }
            })
            .collect()
    }

    fn spatial_id(&self, kind: crate::ObjectType, id: usize) -> Option<c_int> {
        use crate::ObjectType::*;
        let m = self.model.raw();
        let count = match kind {
            Body | XBody => m.nbody,
            Geom => m.ngeom,
            Site => m.nsite,
            Camera => m.ncam,
            _ => return None,
        };
        if id >= count as usize {
            return None;
        }
        id.try_into().ok()
    }

    pub(crate) fn object_velocity(
        &self,
        kind: crate::ObjectType,
        id: usize,
        local: bool,
    ) -> Option<[f64; 6]> {
        let id = self.spatial_id(kind, id)?;
        let mut out = [0.; 6];
        unsafe {
            (self.model.library.object_velocity)(
                self.model.raw(),
                self.raw(),
                kind as c_int,
                id,
                out.as_mut_ptr(),
                local.into(),
            )
        };
        Some(out)
    }

    pub(crate) fn object_acceleration(
        &mut self,
        kind: crate::ObjectType,
        id: usize,
        local: bool,
    ) -> Option<[f64; 6]> {
        let id = self.spatial_id(kind, id)?;
        let mut out = [0.; 6];
        // Forward dynamics can skip cacc when no acceleration sensor needs it.
        unsafe {
            (self.model.library.rne_post_constraint)(self.model.raw(), self.ptr.as_ptr());
            (self.model.library.object_acceleration)(
                self.model.raw(),
                self.raw(),
                kind as c_int,
                id,
                out.as_mut_ptr(),
                local.into(),
            );
        }
        Some(out)
    }

    pub(crate) fn ncon(&self) -> usize {
        self.raw().ncon.max(0) as usize
    }

    pub(crate) fn contact(&self, id: usize) -> Option<crate::ContactInfo> {
        let c = unsafe { view(self.raw().contact, self.ncon()) }.get(id)?;
        Some(crate::ContactInfo {
            geoms: c.geom.map(|i| usize::try_from(i).ok()),
            distance: c.dist,
            position: c.pos,
            frame: std::array::from_fn(|i| std::array::from_fn(|j| c.frame[3 * i + j])),
        })
    }

    pub(crate) fn contact_spec(&self, id: usize) -> Option<crate::ContactSpec> {
        use crate::ContactSide::*;
        let c = unsafe { view(self.raw().contact, self.ncon()) }.get(id)?;
        let side = |i: usize| {
            if let Ok(g) = usize::try_from(c.geom[i]) {
                return Some(Geom(g));
            }
            let flex = usize::try_from(c.flex[i]).ok()?;
            if let Ok(vertex) = usize::try_from(c.vert[i]) {
                Some(FlexVertex { flex, vertex })
            } else {
                Some(FlexElement {
                    flex,
                    element: usize::try_from(c.elem[i]).ok()?,
                })
            }
        };
        Some(crate::ContactSpec {
            sides: [side(0)?, side(1)?],
            position: c.pos,
            frame: std::array::from_fn(|i| std::array::from_fn(|j| c.frame[3 * i + j])),
            distance: c.dist,
            include_margin: c.includemargin,
            dimension: c.dim as usize,
            friction: c.friction,
            solref: c.solref,
            solreffriction: c.solreffriction,
            solimp: c.solimp,
            adhesion: c.adhesion,
            surface_velocity: c.surfacevel,
            excluded: c.exclude != 0,
        })
    }

    pub(crate) fn contact_row_range(&self, id: usize) -> Option<std::ops::Range<usize>> {
        let c = unsafe { view(self.raw().contact, self.ncon()) }.get(id)?;
        let start = usize::try_from(c.efc_address).ok()?;
        let dim = c.dim as usize;
        let count = if dim > 1 && self.model.is_pyramidal() {
            2 * (dim - 1)
        } else {
            dim
        };
        let end = start + count;
        (c.exclude == 0 && end <= self.nefc()).then_some(start..end)
    }

    pub(crate) fn contact_force(&self, id: usize) -> [f64; 6] {
        let mut out = [0.; 6];
        if self.contact_row_range(id).is_some() {
            unsafe {
                (self.model.library.contact_force)(
                    self.model.raw(),
                    self.raw(),
                    id as c_int,
                    out.as_mut_ptr(),
                )
            }
        }
        out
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

    pub(crate) fn subtract_constraint_reference(&self, residual: &mut [f64]) {
        let reference = unsafe { view(self.raw().efc_aref, self.nefc()) };
        for (value, reference) in residual.iter_mut().zip(reference) {
            *value -= reference;
        }
    }

    pub(crate) fn constraint_rows(&self) -> Vec<crate::ConstraintRow> {
        use crate::ConstraintSource::*;
        let d = self.raw();
        (0..self.nefc())
            .map(|i| unsafe {
                let id = *d.efc_id.add(i);
                let source = if let Ok(id) = usize::try_from(id) {
                    match *d.efc_type.add(i) {
                        0 => Equality(id),
                        1 => DofFriction(id),
                        2 => TendonFriction(id),
                        3 => JointLimit(id),
                        4 => TendonLimit(id),
                        5 => FrictionlessContact(id),
                        6 => PyramidalContact(id),
                        7 => EllipticContact(id),
                        _ => Internal,
                    }
                } else {
                    Internal
                };
                crate::ConstraintRow {
                    source,
                    position_error: *d.efc_pos.add(i) - *d.efc_margin.add(i),
                    velocity: *d.efc_vel.add(i),
                    reference_acceleration: *d.efc_aref.add(i),
                    regularizer: *d.efc_R.add(i),
                    inverse_regularizer: *d.efc_D.add(i),
                    impedance: *d.efc_KBIP.add(4 * i + 2),
                    friction_loss: *d.efc_frictionloss.add(i),
                }
            })
            .collect()
    }

    pub(crate) fn constraint_jacobian(&self) -> crate::SparseJacobian {
        let m = self.model.raw();
        let d = self.raw();
        let nv = m.nv as usize;
        let sparse = unsafe { (self.model.library.is_sparse)(m) != 0 };
        let mut result = crate::SparseJacobian::new(nv, self.nefc());
        for i in 0..self.nefc() {
            // MuJoCo stores dense rows contiguously and sparse rows in CSR.
            if sparse {
                let (start, len) = unsafe {
                    (
                        *d.efc_J_rowadr.add(i) as usize,
                        *d.efc_J_rownnz.add(i) as usize,
                    )
                };
                result.push(
                    (start..start + len)
                        .map(|j| unsafe { (*d.efc_J_colind.add(j) as usize, *d.efc_J.add(j)) }),
                );
            } else {
                result.push((0..nv).map(|j| (j, unsafe { *d.efc_J.add(i * nv + j) })));
            }
        }
        result
    }

    pub(crate) fn constraint_update(
        &mut self,
        residual: &[f64],
        hessians: bool,
    ) -> crate::ConstraintUpdate {
        use crate::ConstraintState::*;
        let mut cost = 0.;
        unsafe {
            (self.model.library.constraint_update)(
                self.model.raw(),
                self.ptr.as_ptr(),
                residual.as_ptr(),
                &mut cost,
                hessians.into(),
            )
        };
        let d = self.raw();
        let states: Vec<_> = unsafe { view(d.efc_state, self.nefc()) }
            .iter()
            .map(|&state| match state {
                0 => Satisfied,
                1 => Quadratic,
                2 => LinearNegative,
                3 => LinearPositive,
                4 => Cone,
                _ => unreachable!(),
            })
            .collect();
        let mut cone_hessians = Vec::new();
        if hessians {
            let contacts = unsafe { view(d.contact, self.ncon()) };
            for contact in contacts {
                let first_row = contact.efc_address as usize;
                if states.get(first_row) != Some(&Cone) {
                    continue;
                }
                let dimension = contact.dim as usize;
                cone_hessians.push(crate::ConeHessian {
                    first_row,
                    dimension,
                    values: contact.H[..dimension * dimension].to_vec(),
                });
            }
            cone_hessians.sort_unstable_by_key(|h| h.first_row);
        }
        crate::ConstraintUpdate {
            cost,
            states,
            cone_hessians,
        }
    }
    #[cfg(test)]
    pub(crate) fn update_constraints_for_trace(&mut self, residual: &[f64]) {
        let model = self.model.ptr.as_ptr();
        let data = self.ptr.as_ptr();
        assert_eq!(residual.len(), unsafe { (*data).nefc.max(0) as usize });
        unsafe {
            (self.model.library.constraint_update)(model, data, residual.as_ptr(), null_mut(), 1);
        }
    }

    #[cfg(all(test, feature = "rust-engine"))]
    pub(crate) fn primal_newton_terms_trace(
        &mut self,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let data = self.raw() as *const mjData;
        let nv = self.model.raw().nv.max(0) as usize;
        let nefc = unsafe { (*data).nefc.max(0) as usize };
        let warmstart = unsafe { view((*data).qacc_warmstart, nv).to_vec() };
        let smooth_force = unsafe { view((*data).qfrc_smooth, nv).to_vec() };
        let reference = self.constraint_reference_trace();
        let mut residual = self.mul_jac_vec(&warmstart);
        for (value, aref) in residual.iter_mut().zip(reference) {
            *value -= aref;
        }
        let row_residual = residual.clone();
        self.update_constraints_for_trace(&residual);
        let constraint_force = self.constraint_force_trace().to_vec();
        let momentum = self.mass_product_trace(&warmstart);
        // The Newton solver uses mju_mulMatVecSparse on its transposed island
        // Jacobian, whose per-DOF dot reduction differs from mj_mulJacTVec's
        // row scatter. Reproduce that reduction when the compiled Jacobian is
        // sparse so this diagnostic compares like with like.
        let constraint_gradient = unsafe {
            if (*data).efc_J_rownnz.is_null() || (*data).efc_J_rowadr.is_null() {
                self.mul_jac_t_vec(&constraint_force)
            } else {
                let mut result = vec![0.; nv];
                for (dof, output) in result.iter_mut().enumerate() {
                    let mut pairs = Vec::new();
                    for row in 0..nefc {
                        let start = (*(*data).efc_J_rowadr.add(row)).max(0) as usize;
                        let count = (*(*data).efc_J_rownnz.add(row)).max(0) as usize;
                        for address in start..start + count {
                            if (*(*data).efc_J_colind.add(address)).max(0) as usize == dof {
                                pairs.push((*(*data).efc_J.add(address), constraint_force[row]));
                                break;
                            }
                        }
                    }
                    *output = native_sparse_dot_pairs(&pairs);
                }
                result
            }
        };
        assert_eq!(constraint_force.len(), nefc);
        let gradient = (0..nv)
            .map(|dof| momentum[dof] - smooth_force[dof] - constraint_gradient[dof])
            .collect();
        let row_gradient = constraint_force.into_iter().map(|force| -force).collect();
        (
            momentum,
            smooth_force,
            constraint_gradient,
            gradient,
            row_gradient,
            row_residual,
        )
    }

    #[cfg(test)]
    pub(crate) fn contact_solver_parameters_trace(&self) -> Vec<(usize, usize, f64, Vec<f64>)> {
        let data = self.raw();
        let count = usize::try_from(data.ncon).unwrap_or(0);
        unsafe { view(data.contact, count) }
            .iter()
            .map(|contact| {
                let dimension = usize::try_from(contact.dim).unwrap_or(0).min(6);
                (
                    usize::try_from(contact.efc_address).unwrap_or(usize::MAX),
                    dimension,
                    contact.mu,
                    contact.friction[..dimension.saturating_sub(1)].to_vec(),
                )
            })
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn contact_hessians_trace(&self) -> Vec<(usize, usize, Vec<f64>)> {
        let data = self.raw();
        let count = usize::try_from(data.ncon).unwrap_or(0);
        unsafe { view(data.contact, count) }
            .iter()
            .enumerate()
            .map(|(id, contact)| {
                let dimension = usize::try_from(contact.dim).unwrap_or(0).min(6);
                (id, dimension, contact.H[..dimension * dimension].to_vec())
            })
            .collect()
    }

    fn plugin_state_range(&self, index: usize) -> Option<std::ops::Range<usize>> {
        let m = self.model.raw();
        let len = *unsafe { view(m.plugin_statenum, m.nplugin as usize) }.get(index)?;
        if len == 0 {
            return Some(0..0);
        }
        let start = usize::try_from(unsafe { *m.plugin_stateadr.add(index) }).ok()?;
        let end = start.checked_add(usize::try_from(len).ok()?)?;
        (end <= m.npluginstate as usize).then_some(start..end)
    }

    pub(crate) fn plugin_state(&self, index: usize) -> Option<&[f64]> {
        let range = self.plugin_state_range(index)?;
        let state = unsafe {
            view(
                self.raw().plugin_state,
                self.model.raw().npluginstate as usize,
            )
        };
        state.get(range)
    }

    pub(crate) fn plugin_state_mut(&mut self, index: usize) -> Option<&mut [f64]> {
        let range = self.plugin_state_range(index)?;
        let state = unsafe {
            view_mut(
                self.raw().plugin_state,
                self.model.raw().npluginstate as usize,
            )
        };
        state.get_mut(range)
    }

    pub(crate) fn joint_position_address(&self, joint: usize) -> Option<usize> {
        let m = self.model.raw();
        let addresses = unsafe { view(m.jnt_qposadr, m.njnt as usize) };
        usize::try_from(*addresses.get(joint)?).ok()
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

    pub(crate) fn inertial_pose(&self, body: usize) -> Pose {
        let d = self.raw();
        assert!(body < self.model.raw().nbody as usize);
        unsafe { quaternion_pose(array(d.xipos, body), array(d.xiquat, body)) }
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

    pub(crate) fn passive_tendon_span(&self, id: usize) -> Option<(f64, Vector3<f64>)> {
        let [crate::TendonPoint::Site(_), crate::TendonPoint::Site(_)] = self.tendon_path(id)?
        else {
            return None;
        };
        let m = self.model.raw();
        let d = self.raw();
        let gravity = Vector3::from(m.opt.gravity);
        // The path lookup bounds id. MuJoCo stores two polynomial coefficients
        // and two range endpoints per tendon, and two IDs per transmission.
        unsafe {
            let nonlinear = |p: *const f64| *p.add(2 * id) != 0. || *p.add(2 * id + 1) != 0.;
            const DISABLE_GRAVITY: i32 = 1 << 7;
            const TRANSMISSION_TENDON: i32 = 3;
            if m.opt.disableflags & DISABLE_GRAVITY != 0
                || gravity.norm() <= 1e-15
                || *m.tendon_num.add(id) != 2
                || *m.tendon_damping.add(id) != 0.
                || nonlinear(m.tendon_dampingpoly)
                || *m.tendon_frictionloss.add(id) != 0.
                || (0..m.nactuator as usize).any(|i| {
                    *m.actuator_trntype.add(i) == TRANSMISSION_TENDON
                        && *m.actuator_trnid.add(2 * i) == id as i32
                })
            {
                return None;
            }
            let spring = *m.tendon_stiffness.add(id) != 0. || nonlinear(m.tendon_stiffnesspoly);
            let range = if spring {
                let adr = *m.tendon_plasticadr.add(id);
                if adr >= 0 {
                    d.plastic.add(adr as usize)
                } else {
                    m.tendon_lengthspring.add(2 * id)
                }
            } else {
                if !*m.tendon_limited.add(id) {
                    return None;
                }
                m.tendon_range.add(2 * id)
            };
            let upper = *range.add(1);
            (*range == 0. && upper > (if spring { 0. } else { *d.ten_length.add(id) }))
                .then_some((upper, gravity))
        }
    }

    fn advance_with_drag(
        &mut self,
        drag: Drag,
        function: impl Into<AdvanceCall>,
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
    pub(crate) fn act(&self) -> &[f64] {
        unsafe { view(self.raw().act, self.model.raw().na as usize) }
    }
    pub(crate) fn act_mut(&mut self) -> &mut [f64] {
        unsafe { view_mut(self.raw().act, self.model.raw().na as usize) }
    }
    pub(crate) fn transmission(&mut self) {
        unsafe { (self.model.library.transmission)(self.model.raw(), self.ptr.as_ptr()) }
    }

    pub(crate) fn actuator_length(&self) -> Vec<f64> {
        unsafe { view(self.raw().actuator_length, self.model.raw().nout as usize).to_vec() }
    }
    pub(crate) fn actuator_velocity(&self) -> &[f64] {
        unsafe { view(self.raw().actuator_velocity, self.model.raw().nout as usize) }
    }
    pub(crate) fn ten_length(&self) -> Vec<f64> {
        unsafe { view(self.raw().ten_length, self.model.raw().ntendon as usize).to_vec() }
    }
    pub(crate) fn ten_velocity(&self) -> Vec<f64> {
        unsafe { view(self.raw().ten_velocity, self.model.raw().ntendon as usize).to_vec() }
    }

    pub(crate) fn transmission_rows(&self, actuator: bool) -> crate::SparseJacobian {
        let m = self.model.raw();
        let d = self.raw();
        let (rows, capacity, addresses, counts, columns, values) = if actuator {
            (
                m.nout,
                m.nJmom,
                d.moment_rowadr,
                d.moment_rownnz,
                d.moment_colind,
                d.actuator_moment,
            )
        } else {
            (
                m.ntendon,
                m.nJten,
                m.ten_J_rowadr,
                m.ten_J_rownnz,
                m.ten_J_colind,
                d.ten_J,
            )
        };
        let mut result = crate::SparseJacobian::new(m.nv as usize, rows as usize);
        for row in 0..rows as usize {
            // Only the used prefix of each sparse row is initialized.
            let (start, count) =
                unsafe { (*addresses.add(row) as usize, *counts.add(row) as usize) };
            assert!(
                count == 0
                    || start
                        .checked_add(count)
                        .is_some_and(|end| end <= capacity as usize)
            );
            result
                .push((0..count).map(|i| unsafe {
                    (*columns.add(start + i) as usize, *values.add(start + i))
                }));
        }
        result
    }

    pub(crate) fn ctrl(&self) -> &[f64] {
        unsafe { view(self.raw().ctrl, self.model.raw().nu as usize) }
    }
    pub(crate) fn ctrl_mut(&mut self) -> &mut [f64] {
        unsafe { view_mut(self.raw().ctrl, self.model.raw().nu as usize) }
    }
    pub(crate) fn applied_body_wrenches(&self) -> &[[f64; 6]] {
        unsafe {
            view(
                self.raw().xfrc_applied.cast(),
                self.model.raw().nbody as usize,
            )
        }
    }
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

    pub(crate) fn qfrc_spring(&self) -> &[f64] {
        unsafe { view(self.raw().qfrc_spring, self.model.raw().nv as usize) }
    }
    pub(crate) fn qfrc_damper(&self) -> &[f64] {
        unsafe { view(self.raw().qfrc_damper, self.model.raw().nv as usize) }
    }
    pub(crate) fn qfrc_bias(&self) -> &[f64] {
        unsafe { view(self.raw().qfrc_bias, self.model.raw().nv as usize) }
    }
    pub(crate) fn qfrc_passive(&self) -> &[f64] {
        unsafe { view(self.raw().qfrc_passive, self.model.raw().nv as usize) }
    }
    pub(crate) fn qfrc_gravcomp(&self) -> &[f64] {
        unsafe { view(self.raw().qfrc_gravcomp, self.model.raw().nv as usize) }
    }
    pub(crate) fn qfrc_fluid(&self) -> &[f64] {
        unsafe { view(self.raw().qfrc_fluid, self.model.raw().nv as usize) }
    }
    pub(crate) fn qfrc_adhesion(&self) -> &[f64] {
        unsafe { view(self.raw().qfrc_adhesion, self.model.raw().nv as usize) }
    }
    pub(crate) fn qfrc_actuator(&self) -> &[f64] {
        unsafe { view(self.raw().qfrc_actuator, self.model.raw().nv as usize) }
    }
    pub(crate) fn qfrc_applied(&self) -> &[f64] {
        unsafe { view(self.raw().qfrc_applied, self.model.raw().nv as usize) }
    }
    pub(crate) fn qfrc_smooth(&self) -> &[f64] {
        unsafe { view(self.raw().qfrc_smooth, self.model.raw().nv as usize) }
    }
    pub(crate) fn qacc_smooth(&self) -> &[f64] {
        unsafe { view(self.raw().qacc_smooth, self.model.raw().nv as usize) }
    }
    pub(crate) fn qfrc_inverse(&self) -> &[f64] {
        unsafe { view(self.raw().qfrc_inverse, self.model.raw().nv as usize) }
    }
    pub(crate) fn efc_force(&self) -> &[f64] {
        unsafe { view(self.raw().efc_force, self.nefc()) }
    }
    pub(crate) fn act_dot_mut(&mut self) -> &mut [f64] {
        unsafe { view_mut(self.raw().act_dot, self.model.raw().na as usize) }
    }
    pub(crate) fn qacc_mut(&mut self) -> &mut [f64] {
        unsafe { view_mut(self.raw().qacc, self.model.raw().nv as usize) }
    }
    pub(crate) fn act_dot(&self) -> &[f64] {
        unsafe { view(self.raw().act_dot, self.model.raw().na as usize) }
    }
    pub(crate) fn qfrc_applied_mut(&mut self) -> &mut [f64] {
        unsafe { view_mut(self.raw().qfrc_applied, self.model.raw().nv as usize) }
    }
    pub(crate) fn qfrc_constraint(&self) -> Vec<f64> {
        unsafe { view(self.raw().qfrc_constraint, self.model.raw().nv as usize).to_vec() }
    }
    pub(crate) fn qacc(&self) -> &[f64] {
        unsafe { view(self.raw().qacc, self.model.raw().nv as usize) }
    }

    #[cfg(test)]
    pub(crate) fn ipc_trace_state(&self) -> (Vec<f64>, Vec<i32>) {
        if self.model.raw().opt.enableflags & crate::native_ffi::mjtEnableBit_mjENBL_IPC as c_int
            == 0
        {
            return (Vec::new(), Vec::new());
        }
        let count = self.model.raw().nflexvert as usize;
        unsafe {
            (
                view(self.raw().flexvert_lambda, count).to_vec(),
                view(self.raw().flexvert_conage, count).to_vec(),
            )
        }
    }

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
    pub(crate) fn contact_trace(&self) -> Vec<[f64; 7]> {
        unsafe { view(self.raw().contact, self.contact_count()) }
            .iter()
            .map(|contact| {
                [
                    contact.dist,
                    contact.pos[0],
                    contact.pos[1],
                    contact.pos[2],
                    contact.frame[0],
                    contact.frame[1],
                    contact.frame[2],
                ]
            })
            .collect()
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
    pub(crate) fn inverse_fd(
        &self,
        acceleration: &[f64],
        eps: f64,
        subtract: bool,
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<crate::InverseDerivatives, String> {
        let m = self.model.raw();
        // These options cause a fatal error in the upstream implementation.
        if m.opt.integrator == mjtIntegrator_mjINT_RK4 as i32
            || m.opt.enableflags & crate::native_ffi::mjtEnableBit_mjENBL_SLEEP as i32 != 0
            || m.opt.noslip_iterations != 0
        {
            return Err(
                "Inverse derivatives do not support RK4, sleeping or the no-slip solver".into(),
            );
        }
        self.check_inverse_integrator()?;
        let nv = m.nv as usize;
        let ns = m.nsensordata as usize;
        let nc = m.nC as usize;
        assert_eq!(nv, acceleration.len());
        if nv
            .checked_mul(ns.max(nv).max(nc))
            .is_none_or(|n| n > i32::MAX as usize)
        {
            return Err("Inverse derivative matrix exceeds native index range".into());
        }
        if nv != 0 {
            check_derivative_workspace(m, 1, &[m.nq as usize, nv, nv, ns, nc])?;
        }
        // M stores the diagonal last on each compressed lower-triangle row.
        let mut entries = Vec::with_capacity(nc);
        let columns = unsafe { view(m.M_colind, nc) };
        for row in 0..nv {
            let start = unsafe { *m.M_rowadr.add(row) } as usize;
            let len = unsafe { *m.M_rownnz.add(row) } as usize;
            entries.extend(
                columns[start..start + len]
                    .iter()
                    .map(|&col| [row, col as usize]),
            );
        }
        assert_eq!(entries.len(), nc);
        let mut out = crate::InverseDerivatives::zeros(nv, ns, entries)?;
        if nv == 0 {
            return Ok(out);
        }
        let mut scratch = self.model.make_data()?;
        scratch.set_state(StateMask::INTEGRATION, &self.state(StateMask::INTEGRATION))?;
        unsafe { view_mut(scratch.raw().qacc, nv).copy_from_slice(acceleration) };
        let ptr = scratch.ptr.as_ptr();
        let output = |v: &mut Vec<f64>| {
            if v.is_empty() {
                std::ptr::null_mut()
            } else {
                v.as_mut_ptr()
            }
        };
        callbacks::with_callbacks(&self.model.library, ptr, callbacks, None, || unsafe {
            (self.model.library.inverse_fd)(
                m,
                ptr,
                eps,
                subtract,
                output(&mut out.df_dq),
                output(&mut out.df_dv),
                output(&mut out.df_da),
                output(&mut out.ds_dq),
                output(&mut out.ds_dv),
                output(&mut out.ds_da),
                output(&mut out.dm_dq),
            )
        })?;
        Ok(out)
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

    pub(crate) fn step1(&mut self, callbacks: &mut EvaluationCallbacks<'_>) -> Result<(), String> {
        self.advance(self.model.library.step1, callbacks, None)?;
        self.refresh_poses();
        Ok(())
    }

    pub(crate) fn integrate(
        &mut self,
        method: crate::simulation::IntegrationMethod,
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<(), String> {
        use crate::native_ffi::{mjtIntegrator_mjINT_IMPLICIT, mjtIntegrator_mjINT_IMPLICITFAST};
        use crate::simulation::IntegrationMethod;
        let library = &self.model.library;
        let call = match method {
            IntegrationMethod::Euler => AdvanceCall::Standard(library.euler),
            IntegrationMethod::Rk4 => AdvanceCall::Rk4(library.rk4),
            IntegrationMethod::Implicit => {
                let integrator = self.model.raw().opt.integrator as u32;
                if integrator != mjtIntegrator_mjINT_IMPLICIT
                    && integrator != mjtIntegrator_mjINT_IMPLICITFAST
                {
                    return Err("Implicit integration requires implicit or implicitfast".into());
                }
                AdvanceCall::Standard(library.implicit)
            }
        };
        self.advance(call, callbacks, None)?;
        self.kinematics();
        Ok(())
    }

    pub(crate) fn step2(
        &mut self,
        drag: Option<Drag>,
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<(), String> {
        let step = self.model.library.step2;
        if let Some(drag) = drag {
            self.advance_with_drag(drag, step, callbacks)?;
        } else {
            self.advance(step, callbacks, None)?;
        }
        self.kinematics();
        Ok(())
    }

    pub(crate) fn transition_fd(
        &self,
        eps: f64,
        centered: bool,
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<crate::Transition, String> {
        let m = self.model.raw();
        // The native API raises a fatal error for these options.
        if m.opt.integrator == mjtIntegrator_mjINT_RK4 as i32
            || m.opt.enableflags & crate::native_ffi::mjtEnableBit_mjENBL_SLEEP as i32 != 0
        {
            return Err("Transition derivatives do not support RK4 or sleeping".into());
        }
        let nx = (2 * m.nv + m.na) as usize;
        let nu = m.nu as usize;
        let ns = m.nsensordata as usize;
        // The native routine allocates transposed copies of the requested
        // matrices in mjData's arena using signed int element counts.
        let count = (nx + nu)
            .checked_mul(nx + ns)
            .ok_or("Transition matrix size overflow")?;
        if count > i32::MAX as usize || count > m.narena as usize / size_of::<f64>() {
            return Err("Transition matrices exceed the native arena".into());
        }
        // The transposed outputs stay live while mjd_stepFD stores the
        // baseline and perturbed states, three sensor samples and controls.
        let state = m.nq as usize + m.nv as usize + m.na as usize;
        const DISABLE_WARMSTART: i32 = 1 << 9;
        let mut restore_mask = crate::StateMask::FULL_PHYSICS | State::Control;
        if m.opt.disableflags & DISABLE_WARMSTART == 0 {
            restore_mask = restore_mask | State::Warmstart;
        }
        let restore = self.state_size(restore_mask);
        let sampled_sensors = if count == 0 { 0 } else { ns };
        check_derivative_workspace(
            m,
            2,
            &[count, restore, state, state, state, state, sampled_sensors, sampled_sensors, sampled_sensors, nu],
        )?;
        let mut matrices = crate::Transition::zeros(nx, nu, ns)?;
        let mut scratch = self.model.make_data()?;
        scratch.set_state(StateMask::INTEGRATION, &self.state(StateMask::INTEGRATION))?;
        let output = |v: &mut Vec<f64>| {
            if v.is_empty() {
                std::ptr::null_mut()
            } else {
                v.as_mut_ptr()
            }
        };
        let ptr = scratch.ptr.as_ptr();
        callbacks::with_callbacks(&self.model.library, ptr, callbacks, None, || unsafe {
            (self.model.library.transition_fd)(
                m,
                ptr,
                eps,
                centered,
                output(&mut matrices.a),
                output(&mut matrices.b),
                output(&mut matrices.c),
                output(&mut matrices.d),
            )
        })?;
        Ok(matrices)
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

    pub(crate) fn forward_skip(
        &mut self,
        drag: Option<Drag>,
        callbacks: &mut EvaluationCallbacks<'_>,
        skip: crate::ForwardSkip,
        skip_sensors: bool,
    ) -> Result<(), String> {
        if skip == crate::ForwardSkip::None && !skip_sensors {
            return self.forward_with_drag(drag, callbacks);
        }
        let call = AdvanceCall::Skip(self.model.library.forward_skip, skip, skip_sensors);
        if let Some(drag) = drag {
            self.advance_with_drag(drag, call, callbacks)?;
        } else {
            self.advance(call, callbacks, None)?;
        }
        self.refresh_poses();
        Ok(())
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
        function: impl Into<AdvanceCall>,
        callbacks: &mut EvaluationCallbacks<'_>,
        drag: Option<&mut callbacks::DragForce>,
    ) -> Result<(), String> {
        callbacks::advance(
            &self.model.library,
            function.into(),
            self.model.ptr.as_ptr(),
            self.ptr.as_ptr(),
            callbacks,
            drag,
        )
    }
    pub(crate) fn reset_ctrl(&mut self) {
        unsafe { (self.model.library.reset_ctrl)(self.model.raw(), self.ptr.as_ptr()) }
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
                    let buffer = usize::try_from(address)
                        .ok()
                        .and_then(|address| values.get(address..))
                        .ok_or("Invalid MuJoCo history buffer address")?;
                    crate::simulation::validate_buffer_timestamps(buffer, samples as usize)?;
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
    fn camera_intrinsics_and_sensors_match_native_mujoco() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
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
            for (actual, expected) in cameras.iter().zip(&expected.cameras) {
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
    fn imported_arena_limits_velocity_and_inverse_stages() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::backends::native::Model as NativeModel;
        let assets = crate::Assets::new();
        let source = NativeModel::from_xml("<mujoco/>", &assets).unwrap();
        let mut bytes = source.to_hermetic_mjb().unwrap();
        let index = crate::mjb_layout::SIZES
            .iter()
            .position(|&name| name == "narena")
            .unwrap();
        let offset = 5 * size_of::<i32>() + index * size_of::<i64>();
        // The native staged functions terminate the process on stack overflow.
        // Exercise the rejected MJB only in Rust, and check the boundary in both engines.
        for (capacity, velocity, inverse) in [
            (119_i64, false, false),
            (120, true, false),
            (144, true, true),
        ] {
            bytes[offset..offset + 8].copy_from_slice(&capacity.to_le_bytes());
            let rust_model = crate::Model::from_bytes("tiny.mjb", &bytes, &assets).unwrap();
            let mut rust = rust_model.make_data().unwrap();
            rust.fwd_kinematics().unwrap();
            assert_eq!(rust.fwd_velocity().is_ok(), velocity);
            assert_eq!(rust.inverse_dynamics(&[]).is_ok(), inverse);
            if velocity {
                let native_model = NativeModel::from_bytes("tiny.mjb", &bytes, &assets).unwrap();
                let mut native = native_model.make_data().unwrap();
                native.fwd_kinematics().unwrap();
                native.fwd_velocity().unwrap();
                if inverse {
                    native.inverse_dynamics(&[]).unwrap();
                }
            }
        }
    }

    #[test]
    fn mjcf_size_sections_validate_and_apply_legacy_arena_capacity() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = crate::Assets::new();
        for size in [
            r#"<size memory="1M" nstack="-1"/>"#,
            r#"<size memory="-1" njmax="200"/>"#,
            r#"<size nstack="0" njmax="0" nconmax="0"/>"#,
            r#"<size memory="119"/>"#,
        ] {
            let xml = format!("<mujoco>{size}</mujoco>");
            assert!(library.load_bundle("size.xml", xml.as_bytes(), &assets).is_err());
            assert!(crate::Model::from_xml(&xml, &assets).is_err());
        }
        for size in [
            r#"<size memory="120"/>"#,
            r#"<size nstack="1000" njmax="0" nconmax="0"/>"#,
            r#"<size njmax="0" nconmax="0"/>"#,
            r#"<size njmax="250" nconmax="419"/>"#,
            r#"<size memory="1M"/><size nstack="1000" njmax="200"/>"#,
        ] {
            let xml = format!("<mujoco>{size}</mujoco>");
            let native = library.load_bundle("size.xml", xml.as_bytes(), &assets).unwrap();
            let rust = crate::mjcf::Model::from_xml(&xml, &assets).unwrap();
            assert_eq!(rust.arena_memory, Some(native.raw().narena as usize), "{size}");
        }
    }

    #[test]
    fn sparse_flex_arena_sizes_match_native_mujoco() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = crate::Assets::new();
        for (dim, count, dof, collision) in [
            (2, "8 8 1", "full", "none"),
            (3, "6 6 6", "full", "none"),
            (3, "6 6 6", "trilinear", "auto"),
        ] {
            let xml = format!(r#"<mujoco>
                <option jacobian="sparse" cone="elliptic"/>
                <size njmax="25" nconmax="0"/>
                <worldbody>
                    <flexcomp name="flex" type="grid" dim="{dim}" count="{count}"
                              cellcount="3 3 3" spacing=".1 .1 .1" dof="{dof}">
                        <contact selfcollide="{collision}"/>
                        <elasticity young="1000" thickness=".01"/>
                    </flexcomp>
                </worldbody>
            </mujoco>"#);
            let native = library.load_bundle("flex.xml", xml.as_bytes(), &assets).unwrap();
            let mut rust = crate::mjcf::Model::from_xml(&xml, &assets).unwrap();
            assert_eq!(rust.arena_memory, Some(native.raw().narena as usize), "{dim} {dof}");
            let scene = rust.take_scene();
            let bytes = crate::mjb::write(&rust, &scene).unwrap();
            let roundtrip = library.load_mjb(&bytes).unwrap();
            assert_eq!(roundtrip.raw().narena, native.raw().narena, "{dim} {dof}");

            let default_xml = xml.replace(r#"<size njmax="25" nconmax="0"/>"#, "");
            let native_default = library
                .load_bundle("flex.xml", default_xml.as_bytes(), &assets)
                .unwrap();
            let rust_default = crate::mjcf::Model::from_xml(&default_xml, &assets).unwrap();
            assert_eq!(
                rust_default.arena_memory,
                Some(native_default.raw().narena as usize),
                "default size for {dim} {dof}",
            );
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
fn native_sparse_dot_pairs(pairs: &[(f64, f64)]) -> f64 {
    let mut lanes = [0.; 4];
    let chunks = pairs.len() / 4;
    for (index, (left, right)) in pairs[..chunks * 4].iter().enumerate() {
        lanes[index % 4] += left * right;
    }
    let mut result = if chunks == 0 {
        0.
    } else {
        (lanes[0] + lanes[2]) + (lanes[1] + lanes[3])
    };
    for (left, right) in &pairs[chunks * 4..] {
        result += left * right;
    }
    result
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
        let binary_path = fixture.0.join("model.mjb");
        std::fs::write(&binary_path, &reference_mjb).unwrap();
        let model = crate::prelude::MjModel::from_mjb(&binary_path).unwrap();
        assert_eq!(model.to_hermetic_mjb().unwrap(), expected);
        std::fs::remove_file(fixture.0.join("payload.asset")).unwrap();
        let source = crate::prelude::MjModel::from_xml(fixture.0.join("model.xml")).unwrap();
        #[cfg(feature = "rust-engine")]
        assert_eq!(source.textures()[0].pixels(), rgba);
        #[cfg(not(feature = "rust-engine"))]
        assert!(source.textures()[0].pixels().is_empty());
        assert!(source.textures()[3].pixels().is_empty());
        let mut source_data = source.try_make_data().unwrap();
        source_data.try_step().unwrap();
        for (embed, loads) in [("false", true), ("true", false)] {
            let xml = format!(
                r#"<mujoco><asset><texture type="2d" file="unavailable.png" embed="{embed}"/></asset></mujoco>"#
            );
            assert_eq!(crate::Model::from_xml(&xml, &Assets::new()).is_ok(), loads);
            assert_eq!(
                crate::backends::native::Model::from_xml(&xml, &Assets::new()).is_ok(),
                loads
            );
        }
        let model = crate::prelude::MjModel::from_mjb(&binary_path).unwrap();
        assert_eq!(model.textures()[0].pixels(), rgba);
        assert!(model.textures()[3].pixels().is_empty());
        assert!(model.to_hermetic_mjb().is_err());
        let mut data = model.try_make_data().unwrap();
        data.try_step().unwrap();
        let mut reference = native.make_data().unwrap();
        reference.step();
        assert_eq!(data.qpos(), reference.qpos());
        assert_eq!(source_data.qpos(), reference.qpos());
        drop(fixture);

        let headless = crate::Model::from_bytes("scene/model.mjb", &reference_mjb, &Assets::new())
            .unwrap();
        assert!(headless.textures()[0].pixels().is_empty());
        assert_eq!((headless.textures()[1].width, headless.textures()[1].height), (3, 4));
        assert!(headless.to_hermetic_mjb().is_err());
        let mut simulation = headless.make_data().unwrap();
        simulation.step().unwrap();
        let mut native_headless = library.load_mjb(&reference_mjb).unwrap().make_data().unwrap();
        native_headless.step();
        assert_eq!(simulation.qpos(), native_headless.qpos());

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
        let partial = crate::Model::from_bytes("scene.mjz", &archive, &Assets::new()).unwrap();
        assert_eq!(partial.textures()[0].pixels(), rgba);
        assert!(partial.textures()[3].pixels().is_empty());
        assert!(partial.to_hermetic_mjb().is_err());
        let bundled = crate::Model::from_bytes("scene.mjz", &archive, &external).unwrap();
        assert_eq!(bundled.to_hermetic_mjb().unwrap(), expected);

        let model = crate::Model::from_bytes("moved.mjb", &expected, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.step().unwrap();
        let mut native = library.load_mjb(&expected).unwrap().make_data().unwrap();
        native.step();
        assert_eq!(data.qpos(), native.qpos());
    }
}

impl Model {
    pub(crate) fn kinematic_trees(&self) -> Vec<crate::KinematicTree> {
        let m = self.raw();
        (0..m.ntree as usize)
            .map(|i| unsafe {
                let body = *m.tree_bodyadr.add(i) as usize;
                let dof = *m.tree_dofadr.add(i) as usize;
                crate::KinematicTree {
                    bodies: body..body + *m.tree_bodynum.add(i) as usize,
                    dofs: dof..dof + *m.tree_dofnum.add(i) as usize,
                    sleep_policy: crate::SleepPolicy::from_code(*m.tree_sleep_policy.add(i))
                        .unwrap(),
                }
            })
            .collect()
    }
}
impl Data {
    pub(crate) fn islands(&self) -> Vec<crate::ConstraintIsland> {
        let m = self.model.raw();
        let d = self.raw();
        if d.nisland == 0 {
            return vec![];
        }
        let mut islands = vec![crate::ConstraintIsland::default(); d.nisland as usize];
        unsafe {
            for (i, &id) in view(d.tree_island, m.ntree as usize).iter().enumerate() {
                if id >= 0 {
                    islands[id as usize].trees.push(i);
                }
            }
            for (i, &id) in view(d.dof_island, m.nv as usize).iter().enumerate() {
                if id >= 0 {
                    islands[id as usize].dofs.push(i);
                }
            }
            for (i, &id) in view(d.efc_island, d.nefc as usize).iter().enumerate() {
                if id >= 0 {
                    islands[id as usize].rows.push(i);
                }
            }
        }
        islands
    }
    pub(crate) fn sleep_status(&self) -> crate::SleepStatus {
        use crate::SleepState::*;
        let m = self.model.raw();
        let d = self.raw();
        unsafe {
            crate::SleepStatus {
                tree_awake: view(d.tree_awake, m.ntree as usize)
                    .iter()
                    .map(|&v| v != 0)
                    .collect(),
                body_states: view(d.body_awake, m.nbody as usize)
                    .iter()
                    .map(|&v| match v {
                        -1 => Static,
                        0 => Asleep,
                        _ => Awake,
                    })
                    .collect(),
                awake_dofs: view(d.dof_awake_ind, d.nv_awake as usize)
                    .iter()
                    .map(|&v| v as usize)
                    .collect(),
            }
        }
    }
}

impl Data {
    pub(crate) fn rne(&mut self, include_acceleration: bool) -> Vec<f64> {
        let m = self.model.raw();
        let mut forces = vec![0.; m.nv as usize];
        unsafe {
            (self.model.library.rne)(
                m,
                self.ptr.as_ptr(),
                include_acceleration.into(),
                forces.as_mut_ptr(),
            );
        }
        forces
    }
    pub(crate) fn rne_post_constraint(&mut self) -> Vec<crate::BodyDynamics> {
        let m = self.model.raw();
        unsafe {
            (self.model.library.rne_post_constraint)(m, self.ptr.as_ptr());
            let d = self.raw();
            (0..m.nbody as usize)
                .map(|i| crate::BodyDynamics {
                    acceleration: d.cacc.cast::<[f64; 6]>().add(i).read(),
                    internal: d.cfrc_int.cast::<[f64; 6]>().add(i).read(),
                    external: d.cfrc_ext.cast::<[f64; 6]>().add(i).read(),
                })
                .collect()
        }
    }
}

impl Data {
    fn check_inverse_integrator(&self) -> Result<(), String> {
        let model = self.model.raw();
        if model.opt.integrator == mjtIntegrator_mjINT_RK4 as c_int
            && model.opt.enableflags & mjtEnableBit_mjENBL_INVDISCRETE as c_int != 0
        {
            return Err("Discrete inverse dynamics is not supported by the RK4 integrator".into());
        }
        if model.opt.integrator == crate::native_ffi::mjtIntegrator_mjINT_DISCRETE as c_int
            && model.opt.enableflags & mjtEnableBit_mjENBL_INVDISCRETE as c_int != 0
            && model.opt.enableflags & crate::native_ffi::mjtEnableBit_mjENBL_IPC as c_int != 0
        {
            return Err("Discrete inverse dynamics is not supported with IPC".into());
        }
        Ok(())
    }

    pub(crate) fn compare_fwd_inv(&mut self) -> Result<(), String> {
        if self.raw().nefc != 0 {
            self.check_inverse_integrator()?;
        }
        callbacks::shared(|| unsafe {
            (self.model.library.compare_fwd_inv)(self.model.raw(), self.ptr.as_ptr())
        });
        Ok(())
    }

    pub(crate) fn fwd_kinematics(&mut self) -> Result<(), String> {
        self.advance(
            self.model.library.fwd_kinematics,
            &mut EvaluationCallbacks::default(),
            None,
        )?;
        self.refresh_poses();
        Ok(())
    }

    pub(crate) fn inv_position(&mut self) -> Result<(), String> {
        self.preflight_inverse_contacts()?;
        self.advance(
            self.model.library.inv_position,
            &mut EvaluationCallbacks::default(),
            None,
        )?;
        self.refresh_poses();
        Ok(())
    }

    fn needs_sleeping_contact_check(&self) -> bool {
        const DISABLE_CONSTRAINT_OR_CONTACT: i32 = (1 << 0) | (1 << 4);
        let m = self.model.raw();
        m.opt.disableflags & DISABLE_CONSTRAINT_OR_CONTACT == 0
            && m.opt.enableflags & crate::native_ffi::mjtEnableBit_mjENBL_SLEEP as i32 != 0
            && (self.raw().ntree_awake as usize) < m.ntree as usize
    }

    pub(crate) fn has_active_sleeping_tendon_equality(&self) -> bool {
        const EQ_TENDON: c_int = 3;
        let model = self.model.raw();
        model.opt.enableflags & crate::native_ffi::mjtEnableBit_mjENBL_SLEEP as i32 != 0
            && (0..model.neq as usize).any(|id| unsafe {
                *model.eq_type.add(id) == EQ_TENDON && *self.raw().eq_active.add(id)
            })
    }

    fn preflight_inverse_contacts(&mut self) -> Result<(), String> {
        if self.needs_sleeping_contact_check() {
            // Native inverse position detects contacts without waking trees.
            // Check the detected list before the native constraint builder can
            // raise a fatal error on a sleeping contact.
            self.kinematics();
            self.collision()?;
            self.check_sleeping_contact_rows()?;
        }
        Ok(())
    }

    fn check_sleeping_contact_rows(&self) -> Result<(), String> {
        if !self.needs_sleeping_contact_check() {
            return Ok(());
        }
        use crate::ContactSide::*;
        let m = self.model.raw();
        let d = self.raw();
        let ipc = m.opt.enableflags & crate::native_ffi::mjtEnableBit_mjENBL_IPC as i32 != 0;
        for id in 0..self.ncon() {
            let Some(contact) = self.contact_spec(id).filter(|contact| !contact.excluded) else {
                continue;
            };
            let [a, b] = contact.sides;
            let both_geoms = matches!((a, b), (Geom(_), Geom(_)));
            for (side, other) in [(a, b), (b, a)] {
                // The compiled contact IDs and flex topology are owned by this model.
                let error = unsafe {
                    let asleep = |body: i32| *d.body_awake.add(body as usize) == 0;
                    match side {
                        Geom(geom) if both_geoms && asleep(*m.geom_bodyid.add(geom)) => {
                            Some(format!("contact {id} involves sleeping geom {geom}"))
                        }
                        Geom(_) => None,
                        FlexVertex { flex, .. } | FlexElement { flex, .. } => {
                            let passive = |flex: usize| {
                                !ipc && *m.flex_passive.add(flex) != 0
                                    && !*m.flex_rigid.add(flex)
                                    && *m.flex_dim.add(flex) >= 2
                            };
                            let passive_contact = match other {
                                Geom(geom) => {
                                    passive(flex)
                                        && *m.body_weldid.add(*m.geom_bodyid.add(geom) as usize) == 0
                                }
                                FlexVertex { flex: other, .. } | FlexElement { flex: other, .. } => {
                                    passive(flex) || passive(other)
                                }
                            };
                            (!passive_contact && asleep(native_flex_contact_body(m, side)))
                                .then(|| format!("contact {id} involves sleeping flex {flex}"))
                        }
                    }
                };
                if let Some(error) = error {
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn add_contact(&mut self, spec: crate::ContactSpec) -> Result<usize, String> {
        use crate::ContactSide::*;
        let m = self.model.raw();
        let d = self.raw();
        let mut geom = [-1; 2];
        let mut flex = [-1; 2];
        let mut vert = [-1; 2];
        let mut elem = [-1; 2];
        for (i, side) in spec.sides.iter().copied().enumerate() {
            // Validate local IDs before handing the record to MuJoCo, which
            // trusts them when projecting the contact onto its bodies.
            unsafe {
                let asleep = |body: i32| body >= 0 && *d.body_awake.add(body as usize) == 0;
                let sleeping = match side {
                    Geom(g) if g < m.ngeom as usize => {
                        geom[i] = g as i32;
                        asleep(*m.geom_bodyid.add(g))
                    }
                    FlexVertex { flex: f, .. } | FlexElement { flex: f, .. }
                        if f < m.nflex as usize =>
                    {
                        flex[i] = f as i32;
                        match side {
                            FlexVertex { vertex, .. }
                                if vertex < *m.flex_vertnum.add(f) as usize =>
                            {
                                vert[i] = vertex as i32
                            }
                            FlexElement { element, .. }
                                if element < *m.flex_elemnum.add(f) as usize =>
                            {
                                elem[i] = element as i32
                            }
                            _ => return Err("Invalid flex contact index".into()),
                        }
                        if *m.flex_interp.add(f) != 0 {
                            let start = *m.flex_nodeadr.add(f) as usize;
                            (0..*m.flex_nodenum.add(f) as usize)
                                .any(|j| asleep(*m.flex_nodebodyid.add(start + j)))
                        } else {
                            let start = *m.flex_vertadr.add(f) as usize;
                            let vertex_asleep = |j| asleep(*m.flex_vertbodyid.add(start + j));
                            if vert[i] >= 0 {
                                vertex_asleep(vert[i] as usize)
                            } else {
                                let stride = *m.flex_dim.add(f) as usize + 1;
                                let base =
                                    *m.flex_elemdataadr.add(f) as usize + stride * elem[i] as usize;
                                (0..stride)
                                    .any(|j| vertex_asleep(*m.flex_elem.add(base + j) as usize))
                            }
                        }
                    }
                    _ => return Err("Invalid contact side".into()),
                };
                if sleeping && !spec.excluded {
                    return Err("Contact side is asleep".into());
                }
            }
        }
        let con = crate::native_ffi::mjContact {
            dist: spec.distance,
            pos: spec.position,
            frame: std::array::from_fn(|k| spec.frame[k / 3][k % 3]),
            includemargin: spec.include_margin,
            friction: spec.friction,
            solref: spec.solref,
            solreffriction: spec.solreffriction,
            solimp: spec.solimp,
            adhesion: spec.adhesion,
            surfacevel: spec.surface_velocity,
            mu: 0.,
            H: [0.; 36],
            dim: spec.dimension as i32,
            geom1: geom[0],
            geom2: geom[1],
            geom,
            flex,
            elem,
            vert,
            exclude: spec.excluded.into(),
            efc_address: -1,
        };
        let id = self.ncon();
        let status = callbacks::shared(|| unsafe {
            (self.model.library.add_contact)(m, self.ptr.as_ptr(), &con)
        });
        if status == 0 {
            Ok(id)
        } else {
            Err("Contact buffer full".into())
        }
    }

    pub(crate) fn collision(&mut self) -> Result<(), String> {
        self.advance(
            self.model.library.collision,
            &mut EvaluationCallbacks::default(),
            None,
        )
    }

    pub(crate) fn make_m(&mut self) -> Result<(), String> {
        self.advance(
            self.model.library.make_m,
            &mut EvaluationCallbacks::default(),
            None,
        )
    }

    pub(crate) fn factor_m(&mut self) -> Result<(), String> {
        self.advance(
            self.model.library.factor_m,
            &mut EvaluationCallbacks::default(),
            None,
        )
    }

    pub(crate) fn make_constraint(&mut self) -> Result<(), String> {
        self.check_sleeping_contact_rows()?;
        let lib = &self.model.library;
        for stage in [lib.make_constraint, lib.island, lib.project_constraint] {
            self.advance(stage, &mut EvaluationCallbacks::default(), None)?;
        }
        Ok(())
    }

    pub(crate) fn fwd_position(&mut self) -> Result<(), String> {
        self.advance(
            self.model.library.fwd_position,
            &mut EvaluationCallbacks::default(),
            None,
        )?;
        self.refresh_poses();
        Ok(())
    }

    pub(crate) fn inv_velocity(&mut self) -> Result<(), String> {
        self.advance(
            self.model.library.inv_velocity,
            &mut EvaluationCallbacks::default(),
            None,
        )
    }

    pub(crate) fn fwd_velocity(&mut self) -> Result<(), String> {
        self.advance(
            self.model.library.fwd_velocity,
            &mut EvaluationCallbacks::default(),
            None,
        )
    }

    pub(crate) fn fwd_actuation(
        &mut self,
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<(), String> {
        self.advance(self.model.library.fwd_actuation, callbacks, None)
    }

    pub(crate) fn fwd_acceleration(&mut self) -> Result<(), String> {
        self.advance(
            self.model.library.fwd_acceleration,
            &mut EvaluationCallbacks::default(),
            None,
        )
    }

    pub(crate) fn inv_constraint(&mut self) -> Result<(), String> {
        self.advance(
            self.model.library.inv_constraint,
            &mut EvaluationCallbacks::default(),
            None,
        )
    }

    pub(crate) fn fwd_constraint(&mut self) -> Result<(), String> {
        self.advance(
            self.model.library.fwd_constraint,
            &mut EvaluationCallbacks::default(),
            None,
        )
    }

    pub(crate) fn evaluate_sensor_stage(
        &mut self,
        stage: crate::SensorStage,
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<(), String> {
        let library = &self.model.library;
        let call = match stage {
            crate::SensorStage::Position => library.sensor_pos,
            crate::SensorStage::Velocity => library.sensor_vel,
            crate::SensorStage::Acceleration => library.sensor_acc,
        };
        self.advance(call, callbacks, None)
    }

    pub(crate) fn energy_pos(&mut self) -> f64 {
        unsafe { (self.model.library.energy_pos)(self.model.raw(), self.ptr.as_ptr()) };
        self.raw().energy[0]
    }

    pub(crate) fn energy_vel(&mut self) -> f64 {
        unsafe { (self.model.library.energy_vel)(self.model.raw(), self.ptr.as_ptr()) };
        self.raw().energy[1]
    }
}

enum AdvanceCall {
    Rk4(unsafe extern "C" fn(*const mjModel, *mut mjData, c_int)),
    Standard(Advance),
    Skip(InverseSkip, crate::ForwardSkip, bool),
}
impl From<Advance> for AdvanceCall {
    fn from(call: Advance) -> Self {
        Self::Standard(call)
    }
}

impl Data {
    pub(crate) fn solver_stats(&self) -> Vec<crate::SolverStats> {
        let d = self.raw();
        let count = (d.nisland as usize)
            .max(usize::from(d.nefc > 0))
            .min(d.solver_niter.len());
        let limit = d.solver.len() / d.solver_niter.len();
        (0..count)
            .map(|i| {
                let iterations = d.solver_niter[i].max(0) as usize;
                let history = d.solver[i * limit..]
                    .iter()
                    .take(iterations.min(limit))
                    .map(|s| crate::SolverIteration {
                        improvement: s.improvement,
                        gradient: s.gradient,
                        line_slope: s.lineslope,
                        active: s.nactive as usize,
                        changes: s.nchange as usize,
                        evaluations: s.neval as usize,
                        updates: s.nupdate as usize,
                    })
                    .collect();
                crate::SolverStats {
                    nonzeros: d.solver_nnz[i].max(0) as usize,
                    iterations,
                    history,
                }
            })
            .collect()
    }
}

impl Data {
    pub(crate) fn warning(&self, kind: crate::WarningKind) -> crate::WarningStat {
        let w = self.raw().warning[kind as usize];
        crate::WarningStat {
            count: w.number as u32,
            last_info: w.lastinfo,
        }
    }
    pub(crate) fn record_warning(&mut self, kind: crate::WarningKind, info: i32) {
        unsafe { (self.model.library.warning)(self.ptr.as_ptr(), kind as c_int, info) }
    }
    pub(crate) fn check_pos(&mut self) {
        unsafe { (self.model.library.check_pos)(self.model.raw(), self.ptr.as_ptr()) }
        self.refresh_poses();
    }
    pub(crate) fn check_vel(&mut self) {
        unsafe { (self.model.library.check_vel)(self.model.raw(), self.ptr.as_ptr()) }
        self.refresh_poses();
    }
    pub(crate) fn check_acc(
        &mut self,
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<(), String> {
        self.advance(self.model.library.check_acc, callbacks, None)?;
        self.refresh_poses();
        Ok(())
    }
}

use crate::simulation::HistoryTarget;
impl Model {
    pub(crate) fn history_info(&self, target: HistoryTarget) -> Option<crate::HistoryInfo> {
        let m = self.raw();
        unsafe {
            let (layout, dimension, delay, interval) = match target {
                HistoryTarget::Control(id) if id < m.nactuator as usize => (
                    m.actuator_history.add(2 * id),
                    *m.actuator_ctrlnum.add(id),
                    *m.actuator_delay.add(id),
                    [0.; 2],
                ),
                HistoryTarget::Sensor(id) if id < m.nsensor as usize => (
                    m.sensor_history.add(2 * id),
                    *m.sensor_dim.add(id),
                    *m.sensor_delay.add(id),
                    array(m.sensor_interval, id),
                ),
                _ => return None,
            };
            Some(crate::HistoryInfo {
                samples: (*layout).max(0) as usize,
                dimension: dimension as usize,
                interpolation: crate::Interpolation::from_code(*layout.add(1)),
                delay,
                interval,
            })
        }
    }
}

impl Data {
    pub(crate) fn read_history(
        &self,
        target: HistoryTarget,
        time: f64,
        interp: Option<crate::Interpolation>,
    ) -> Option<Vec<f64>> {
        let info = self.model.history_info(target)?;
        if info.dimension == 0 {
            return Some(Vec::new());
        }
        if info.samples == 0 {
            let m = self.model.raw();
            let (current, start) = unsafe {
                match target {
                    HistoryTarget::Control(id) => (self.ctrl(), *m.actuator_ctrladr.add(id)),
                    HistoryTarget::Sensor(id) => (self.sensordata(), *m.sensor_adr.add(id)),
                }
            };
            let start = usize::try_from(start).ok()?;
            return Some(current.get(start..start + info.dimension)?.to_vec());
        }
        let (read, id) = match target {
            HistoryTarget::Control(id) => (self.model.library.read_ctrl, id),
            HistoryTarget::Sensor(id) => (self.model.library.read_sensor, id),
        };
        let mut result = vec![0.; info.dimension];
        unsafe {
            let ptr = read(
                self.model.raw(),
                self.raw(),
                id as c_int,
                time,
                result.as_mut_ptr(),
                interp.map_or(-1, |i| i as c_int),
            );
            if !ptr.is_null() {
                result.copy_from_slice(view(ptr, info.dimension));
            }
        }
        Some(result)
    }
    pub(crate) fn init_history(
        &mut self,
        target: HistoryTarget,
        times: Option<&[f64]>,
        values: &[f64],
        phase: f64,
    ) -> Result<(), String> {
        let info = self
            .model
            .history_info(target)
            .ok_or("Unknown actuator or sensor")?;
        info.validate(times, values, phase)?;
        let m = self.model.raw();
        unsafe {
            // Native initialization raises a fatal error for unsorted times,
            // even when those times came from a restored state.
            if times.is_none() {
                let addr = match target {
                    HistoryTarget::Control(id) => *m.actuator_historyadr.add(id),
                    HistoryTarget::Sensor(id) => *m.sensor_historyadr.add(id),
                };
                let buffer = self.raw().history.add(addr as usize);
                let oldest = (*buffer.add(1) as usize + 1) % info.samples;
                info.check_times(view(buffer.add(2), info.samples), oldest)?;
            }
            let times = times.map_or(null(), |t| t.as_ptr());
            match target {
                HistoryTarget::Control(id) => (self.model.library.init_ctrl_history)(
                    m,
                    self.ptr.as_ptr(),
                    id as c_int,
                    times,
                    values.as_ptr(),
                ),
                HistoryTarget::Sensor(id) => (self.model.library.init_sensor_history)(
                    m,
                    self.ptr.as_ptr(),
                    id as c_int,
                    times,
                    values.as_ptr(),
                    phase,
                ),
            }
        }
        Ok(())
    }
}

impl Model {
    pub(crate) fn keyframe(&self, index: usize) -> Option<crate::Keyframe> {
        let m = self.raw();
        if index >= m.nkey as usize {
            return None;
        }
        let row = |ptr: *const f64, n: usize| {
            if n == 0 {
                Vec::new()
            } else {
                unsafe { view(ptr.add(index * n), n).to_vec() }
            }
        };
        Some(crate::Keyframe {
            name: self
                .id2name(crate::ObjectType::Keyframe, index)
                .unwrap_or_default()
                .into(),
            time: unsafe { *m.key_time.add(index) },
            qpos: row(m.key_qpos, m.nq as usize),
            qvel: row(m.key_qvel, m.nv as usize),
            act: row(m.key_act, m.na as usize),
            ctrl: row(m.key_ctrl, m.nu as usize),
            mocap_pos: row(m.key_mpos, 3 * m.nmocap as usize),
            mocap_quat: row(m.key_mquat, 4 * m.nmocap as usize),
            plastic: row(m.key_plastic, m.nplastic as usize),
        })
    }

    pub(crate) fn set_keyframe(&self, index: usize, data: &Data) -> Result<(), String> {
        if !std::ptr::eq(self, data.model.as_ref()) {
            return Err("Keyframe data belongs to another model".into());
        }
        if index >= self.raw().nkey as usize {
            return Err("Unknown keyframe".into());
        }
        unsafe {
            (self.library.set_keyframe)(self.ptr.as_ptr(), data.raw(), index as c_int);
        }
        Ok(())
    }
}

impl Data {
    pub(crate) fn copy_state_from(
        &mut self,
        source: &Self,
        signature: StateMask,
    ) -> Result<(), String> {
        if !Rc::ptr_eq(&self.model, &source.model) {
            return Err("State belongs to another model".into());
        }
        unsafe {
            (self.model.library.copy_state)(
                self.model.raw(),
                source.raw(),
                self.ptr.as_ptr(),
                signature.bits() as c_int,
            );
        }
        Ok(())
    }
}
