//! Native API backed by the official MuJoCo 4.0.1 shared library.
//! The C signatures and constants are from the Apache-2.0 MuJoCo 4.0.1 headers.
use std::{
    ffi::{CStr, CString, c_char, c_int, c_void},
    path::Path,
    ptr::{NonNull, null},
    rc::Rc,
};

const VERSION: c_int = 4_000_001;

#[derive(Clone, Copy)]
#[repr(i32)]
pub enum State {
    Time = 1,
    Position = 1 << 1,
    Velocity = 1 << 2,
    Control = 1 << 6,
    AppliedForce = 1 << 7,
    Plugin = 1 << 13,
}

type Load = unsafe extern "C" fn(*const c_char, *const c_void, *mut c_char, c_int) -> *mut c_void;
type Allocate = unsafe extern "C" fn(*const c_void) -> *mut c_void;
type Delete = unsafe extern "C" fn(*mut c_void);
type Advance = unsafe extern "C" fn(*const c_void, *mut c_void);
type Size = unsafe extern "C" fn(*const c_void, c_int) -> c_int;
type Get = unsafe extern "C" fn(*const c_void, *const c_void, *mut f64, c_int);
type Set = unsafe extern "C" fn(*const c_void, *mut c_void, *const f64, c_int);
type LoadPlugin = unsafe extern "C" fn(*const c_char);

pub struct Library {
    _library: libloading::Library,
    load: Load,
    delete_model: Delete,
    make_data: Allocate,
    delete_data: Delete,
    step: Advance,
    forward: Advance,
    reset: Advance,
    size: Size,
    get: Get,
    set: Set,
    load_plugin: LoadPlugin,
}

impl Library {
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
                delete_model: load(&library, b"mj_deleteModel")?,
                make_data: load(&library, b"mj_makeData")?,
                delete_data: load(&library, b"mj_deleteData")?,
                step: load(&library, b"mj_step")?,
                forward: load(&library, b"mj_forward")?,
                reset: load(&library, b"mj_resetData")?,
                size: load(&library, b"mj_stateSize")?,
                get: load(&library, b"mj_getState")?,
                set: load(&library, b"mj_setState")?,
                load_plugin: load(&library, b"mj_loadPluginLibrary")?,
                _library: library,
            }))
        }
    }

    /// Load an official-ABI plugin into this instance of MuJoCo.
    ///
    /// # Safety
    /// The plugin must be trusted and built against the same library.
    pub unsafe fn load_plugin(&self, path: &Path) -> Result<(), String> {
        let path = path_string(path)?;
        unsafe {
            (self.load_plugin)(path.as_ptr());
        }
        Ok(())
    }

    pub fn load_xml(self: &Rc<Self>, path: &Path) -> Result<Rc<Model>, String> {
        let path = path_string(path)?;
        let mut error = [0; 1024];
        let ptr = unsafe {
            (self.load)(
                path.as_ptr(),
                null(),
                error.as_mut_ptr(),
                error.len() as c_int,
            )
        };
        let ptr = NonNull::new(ptr).ok_or_else(|| {
            error[1023] = 0;
            unsafe { CStr::from_ptr(error.as_ptr()) }
                .to_string_lossy()
                .into_owned()
        })?;
        Ok(Rc::new(Model {
            library: self.clone(),
            ptr,
        }))
    }
}

fn path_string(path: &Path) -> Result<CString, String> {
    CString::new(path.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())
}

pub struct Model {
    library: Rc<Library>,
    ptr: NonNull<c_void>,
}

impl Model {
    pub fn make_data(self: &Rc<Self>) -> Result<Data, String> {
        let ptr = NonNull::new(unsafe { (self.library.make_data)(self.ptr.as_ptr()) })
            .ok_or("mj_makeData failed")?;
        Ok(Data {
            model: self.clone(),
            ptr,
        })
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
    ptr: NonNull<c_void>,
}

impl Data {
    pub fn step(&mut self) {
        unsafe {
            (self.model.library.step)(self.model.ptr.as_ptr(), self.ptr.as_ptr());
        }
    }
    pub fn forward(&mut self) {
        unsafe {
            (self.model.library.forward)(self.model.ptr.as_ptr(), self.ptr.as_ptr());
        }
    }
    pub fn reset(&mut self) {
        unsafe {
            (self.model.library.reset)(self.model.ptr.as_ptr(), self.ptr.as_ptr());
        }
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
        if value.len() != len as usize || value.iter().any(|x| !x.is_finite()) {
            return Err(format!(
                "Expected {len} finite numbers for native MuJoCo state"
            ));
        }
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
