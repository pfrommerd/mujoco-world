//! Borrowed views over upstream MuJoCo 4.0.1 `mjModel` and `mjData` pointers.
//!
//! Use these to share state with another owner of the same shared library, such
//! as the `mujoco` Python package. Fields are read straight from the checked
//! 4.0.1 struct layout, so the views never hold stale copies.
use std::{
    ffi::{CString, c_char, c_int, c_void},
    ops::Range,
    path::Path,
    ptr::NonNull,
    sync::Arc,
};

use crate::{
    native_ffi::{mjData_ as mjData, mjModel_ as mjModel},
    view::{ContactRecord, DataView, Frame, GeomType, JointType, ModelView, ObjectKind},
};

const VERSION: c_int = crate::native_ffi::mjVERSION_HEADER as c_int;

type Advance = unsafe extern "C" fn(*const mjModel, *mut mjData);
type Normalize = unsafe extern "C" fn(*const mjModel, *mut f64);
type NameToId = unsafe extern "C" fn(*const mjModel, c_int, *const c_char) -> c_int;
type Allocate = unsafe extern "C" fn(*const mjModel) -> *mut mjData;
type Delete = unsafe extern "C" fn(*mut mjData);

/// The functions of a loaded MuJoCo 4.0.1 library that the views call.
pub struct RawLibrary {
    _library: libloading::Library,
    forward: Advance,
    step: Advance,
    step1: Advance,
    step2: Advance,
    normalize: Normalize,
    name_to_id: NameToId,
    make_data: Allocate,
    delete_data: Delete,
}

impl RawLibrary {
    /// Open the MuJoCo 4.0.1 shared library at `path`.
    ///
    /// Opening a library that the process already loaded returns that copy, so
    /// plugins registered by its other users stay visible.
    ///
    /// # Safety
    /// The path must be a trusted shared library with the official MuJoCo ABI.
    pub unsafe fn open(path: &Path) -> Result<Arc<Self>, String> {
        let library = unsafe { libloading::Library::new(path) }
            .map_err(|error| format!("{}: {error}", path.display()))?;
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
            Ok(Arc::new(Self {
                forward: load(&library, b"mj_forward")?,
                step: load(&library, b"mj_step")?,
                step1: load(&library, b"mj_step1")?,
                step2: load(&library, b"mj_step2")?,
                normalize: load(&library, b"mj_normalizeQuat")?,
                name_to_id: load(&library, b"mj_name2id")?,
                make_data: load(&library, b"mj_makeData")?,
                delete_data: load(&library, b"mj_deleteData")?,
                _library: library,
            }))
        }
    }
}

/// A borrowed `mjModel`.
#[derive(Clone)]
pub struct RawModel {
    library: Arc<RawLibrary>,
    ptr: NonNull<mjModel>,
}

/// A borrowed or owned `mjData` for a [`RawModel`].
pub struct RawData {
    library: Arc<RawLibrary>,
    model: NonNull<mjModel>,
    ptr: NonNull<mjData>,
    owned: bool,
    split_pending: bool,
}

unsafe fn view<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

unsafe fn view_mut<'a, T>(ptr: *mut T, len: usize) -> &'a mut [T] {
    if len == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(ptr, len) }
    }
}

unsafe fn row<const N: usize>(ptr: *const f64, index: usize) -> [f64; N] {
    unsafe { std::array::from_fn(|i| *ptr.add(N * index + i)) }
}

impl RawModel {
    /// Borrow a model allocated by `library`.
    ///
    /// # Safety
    /// `ptr` must be a valid `mjModel*` from this library that outlives the view
    /// and every [`RawData`] created from it, and must not be resized meanwhile.
    pub unsafe fn from_raw(library: Arc<RawLibrary>, ptr: *const c_void) -> Result<Self, String> {
        let ptr = NonNull::new(ptr.cast_mut().cast()).ok_or("Null MuJoCo model pointer")?;
        Ok(Self { library, ptr })
    }

    /// Borrow simulation state of this model.
    ///
    /// # Safety
    /// `ptr` must be a valid `mjData*` made for this model that outlives the view
    /// and is not accessed elsewhere while the view is in use.
    pub unsafe fn borrow_data(&self, ptr: *mut c_void) -> Result<RawData, String> {
        let ptr = NonNull::new(ptr.cast()).ok_or("Null MuJoCo data pointer")?;
        Ok(RawData {
            library: self.library.clone(),
            model: self.ptr,
            ptr,
            owned: false,
            split_pending: false,
        })
    }

    fn m(&self) -> &mjModel {
        // The caller of `from_raw` guarantees the pointer stays valid.
        unsafe { self.ptr.as_ref() }
    }
}

fn object_code(kind: ObjectKind) -> c_int {
    match kind {
        ObjectKind::Body => 1,
        ObjectKind::Joint => 3,
        ObjectKind::Geom => 5,
        ObjectKind::Site => 6,
        ObjectKind::Camera => 7,
        ObjectKind::Actuator => 19,
        ObjectKind::Plugin => 25,
    }
}

impl ModelView for RawModel {
    type Data = RawData;

    fn object_id(&self, kind: ObjectKind, name: &str) -> Option<usize> {
        let name = CString::new(name).ok()?;
        let id = unsafe {
            (self.library.name_to_id)(self.ptr.as_ptr(), object_code(kind), name.as_ptr())
        };
        usize::try_from(id).ok()
    }
    fn nq(&self) -> usize {
        self.m().nq as usize
    }
    fn nv(&self) -> usize {
        self.m().nv as usize
    }
    fn ngeom(&self) -> usize {
        self.m().ngeom as usize
    }
    fn joint_type(&self, joint: usize) -> JointType {
        match unsafe { *self.m().jnt_type.add(joint) } {
            0 => JointType::Free,
            1 => JointType::Ball,
            2 => JointType::Slide,
            _ => JointType::Hinge,
        }
    }
    fn joint_qposadr(&self, joint: usize) -> usize {
        unsafe { *self.m().jnt_qposadr.add(joint) as usize }
    }
    fn joint_dofadr(&self, joint: usize) -> usize {
        unsafe { *self.m().jnt_dofadr.add(joint) as usize }
    }
    fn body_parent(&self, body: usize) -> usize {
        unsafe { *self.m().body_parentid.add(body) as usize }
    }
    fn geom_body(&self, geom: usize) -> usize {
        unsafe { *self.m().geom_bodyid.add(geom) as usize }
    }
    fn geom_type(&self, geom: usize) -> GeomType {
        GeomType::from_code(unsafe { *self.m().geom_type.add(geom) })
    }
    fn geom_size(&self, geom: usize) -> [f64; 3] {
        unsafe { row(self.m().geom_size, geom) }
    }
    fn geom_collides(&self, geom: usize) -> bool {
        let m = self.m();
        unsafe { *m.geom_contype.add(geom) != 0 || *m.geom_conaffinity.add(geom) != 0 }
    }
    fn geom_margin(&self, geom: usize) -> f64 {
        unsafe { *self.m().geom_margin.add(geom) }
    }
    fn geom_mesh_vertices(&self, geom: usize) -> Vec<[f64; 3]> {
        let m = self.m();
        if !matches!(self.geom_type(geom), GeomType::Mesh | GeomType::Sdf) {
            return Vec::new();
        }
        unsafe {
            let Ok(mesh) = usize::try_from(*m.geom_dataid.add(geom)) else {
                return Vec::new();
            };
            let start = *m.mesh_vertadr.add(mesh) as usize;
            let count = *m.mesh_vertnum.add(mesh) as usize;
            view(m.mesh_vert.add(3 * start), 3 * count)
                .as_chunks::<3>()
                .0
                .iter()
                .map(|v| v.map(f64::from))
                .collect()
        }
    }
    fn actuator_controls(&self, actuator: usize) -> Range<usize> {
        let m = self.m();
        unsafe {
            let start = *m.actuator_ctrladr.add(actuator);
            let count = *m.actuator_ctrlnum.add(actuator);
            match (usize::try_from(start), usize::try_from(count)) {
                (Ok(start), Ok(count)) => start..start + count,
                _ => 0..0,
            }
        }
    }
    fn make_data(&self) -> Result<RawData, String> {
        let ptr = unsafe { (self.library.make_data)(self.ptr.as_ptr()) };
        let ptr = NonNull::new(ptr).ok_or("Could not allocate MuJoCo data")?;
        Ok(RawData {
            library: self.library.clone(),
            model: self.ptr,
            ptr,
            owned: true,
            split_pending: false,
        })
    }
}

impl RawData {
    fn m(&self) -> &mjModel {
        unsafe { self.model.as_ref() }
    }
    fn d(&self) -> &mjData {
        unsafe { self.ptr.as_ref() }
    }
    fn frame(pos: *const f64, mat: *const f64, index: usize) -> Frame {
        unsafe {
            Frame {
                pos: row(pos, index),
                mat: row(mat, index),
            }
        }
    }
}

impl Drop for RawData {
    fn drop(&mut self) {
        if self.owned {
            unsafe { (self.library.delete_data)(self.ptr.as_ptr()) }
        }
    }
}

impl DataView for RawData {
    fn qpos(&self) -> &[f64] {
        unsafe { view(self.d().qpos, self.m().nq as usize) }
    }
    fn qpos_mut(&mut self) -> &mut [f64] {
        unsafe { view_mut(self.d().qpos, self.m().nq as usize) }
    }
    fn qvel(&self) -> &[f64] {
        unsafe { view(self.d().qvel, self.m().nv as usize) }
    }
    fn qvel_mut(&mut self) -> &mut [f64] {
        unsafe { view_mut(self.d().qvel, self.m().nv as usize) }
    }
    fn ctrl(&self) -> &[f64] {
        unsafe { view(self.d().ctrl, self.m().nu as usize) }
    }
    fn ctrl_mut(&mut self) -> &mut [f64] {
        unsafe { view_mut(self.d().ctrl, self.m().nu as usize) }
    }
    fn body_frame(&self, body: usize) -> Frame {
        Self::frame(self.d().xpos, self.d().xmat, body)
    }
    fn body_quat(&self, body: usize) -> [f64; 4] {
        unsafe { row(self.d().xquat, body) }
    }
    fn geom_frame(&self, geom: usize) -> Frame {
        Self::frame(self.d().geom_xpos, self.d().geom_xmat, geom)
    }
    fn site_frame(&self, site: usize) -> Frame {
        Self::frame(self.d().site_xpos, self.d().site_xmat, site)
    }
    fn camera_frame(&self, camera: usize) -> Frame {
        Self::frame(self.d().cam_xpos, self.d().cam_xmat, camera)
    }
    fn contacts(&self) -> Vec<ContactRecord> {
        let d = self.d();
        let count = usize::try_from(d.ncon).unwrap_or(0);
        unsafe { view(d.contact, count) }
            .iter()
            .filter_map(|contact| {
                Some(ContactRecord {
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
    fn forward(&mut self) -> Result<(), String> {
        self.split_pending = false;
        unsafe { (self.library.forward)(self.model.as_ptr(), self.ptr.as_ptr()) };
        Ok(())
    }
    fn step(&mut self) -> Result<(), String> {
        self.split_pending = false;
        unsafe { (self.library.step)(self.model.as_ptr(), self.ptr.as_ptr()) };
        Ok(())
    }
    fn step1(&mut self) -> Result<(), String> {
        unsafe { (self.library.step1)(self.model.as_ptr(), self.ptr.as_ptr()) };
        self.split_pending = true;
        Ok(())
    }
    fn step2(&mut self) -> Result<(), String> {
        if !std::mem::take(&mut self.split_pending) {
            return Err("step2 requires a successful step1".into());
        }
        unsafe { (self.library.step2)(self.model.as_ptr(), self.ptr.as_ptr()) };
        Ok(())
    }
    fn normalize_quaternions(&mut self) {
        unsafe { (self.library.normalize)(self.model.as_ptr(), self.d().qpos) };
    }
    fn set_controller_reference(&mut self, plugin: usize, joints: &[usize]) -> Result<(), String> {
        let (m, d) = (self.m(), self.d());
        if plugin >= m.nplugin as usize {
            return Err("Unknown controller plugin".into());
        }
        let (start, count) = unsafe {
            (
                *m.plugin_stateadr.add(plugin),
                *m.plugin_statenum.add(plugin),
            )
        };
        let (Ok(start), Ok(count)) = (usize::try_from(start), usize::try_from(count)) else {
            return Err("Controller plugin has no state".into());
        };
        let addresses = unsafe { view(m.jnt_qposadr, m.njnt as usize) };
        let values = crate::view::controller_reference(self.qpos(), joints, |joint| {
            usize::try_from(*addresses.get(joint)?).ok()
        })?;
        let state = unsafe { view_mut(d.plugin_state, m.npluginstate as usize) };
        let end = start
            .checked_add(count)
            .ok_or("Invalid controller state range")?;
        let slots = state
            .get_mut(start..end)
            .ok_or("Invalid controller state range")?;
        crate::view::seed_reference(slots, &values)
    }
}
