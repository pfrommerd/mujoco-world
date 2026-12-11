use std::{cell::Cell, sync::RwLock};

use super::{AdvanceCall, Library, mjData, mjModel, view, view_mut};
use crate::{
    ActuatorStage, ControlContext, ControlOutput, ObjectType, SensorStage, UserActuatorContext,
    UserSensorContext, simulation::EvaluationCallbacks,
};

pub(super) type NativeCallback = unsafe extern "C" fn(*const mjModel, *mut mjData, i32);
pub(super) type NativeActuator = unsafe extern "C" fn(*const mjModel, *const mjData, i32) -> f64;
pub(super) type NativeControl = unsafe extern "C" fn(*const mjModel, *mut mjData);

// MuJoCo's callback slots are process-global. Callback-enabled evaluations
// borrow the slots exclusively and restore them before releasing the lock.
static CALLBACK_SLOT: RwLock<()> = RwLock::new(());

#[derive(Clone, Copy)]
enum Access {
    Shared,
    Exclusive,
}

thread_local! {
    static ACCESS: Cell<Option<Access>> = const { Cell::new(None) };
    static ACTIVE: Cell<*mut Dispatch<'static>> = const { Cell::new(std::ptr::null_mut()) };
}

struct AccessScope;

impl AccessScope {
    fn enter(access: Access) -> Self {
        ACCESS.set(Some(access));
        Self
    }
}

impl Drop for AccessScope {
    fn drop(&mut self) {
        ACCESS.set(None);
    }
}

pub(super) fn shared<T>(run: impl FnOnce() -> T) -> T {
    if ACCESS.get().is_some() {
        return run();
    }
    let _lock = CALLBACK_SLOT
        .read()
        .unwrap_or_else(|error| error.into_inner());
    let _scope = AccessScope::enter(Access::Shared);
    run()
}

fn exclusive<T>(run: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    match ACCESS.get() {
        Some(Access::Exclusive) => run(),
        Some(Access::Shared) => {
            Err("Cannot install a user callback from an active native callback".into())
        }
        None => {
            let _lock = CALLBACK_SLOT
                .write()
                .unwrap_or_else(|error| error.into_inner());
            let _scope = AccessScope::enter(Access::Exclusive);
            run()
        }
    }
}

struct Dispatch<'a> {
    data: *mut mjData,
    callbacks: EvaluationCallbacks<'a>,
    drag: Option<&'a mut DragForce>,
}

pub(super) struct DragForce {
    pub applied: Vec<f64>,
    pub offset: Vec<f64>,
}

impl DragForce {
    pub fn apply(&self, forces: &mut [f64]) {
        for ((force, &applied), &offset) in forces.iter_mut().zip(&self.applied).zip(&self.offset) {
            *force = applied + offset;
        }
    }
}

struct DispatchScope(*mut Dispatch<'static>);

impl Drop for DispatchScope {
    fn drop(&mut self) {
        ACTIVE.set(self.0);
    }
}

struct CallbackScope<T> {
    slot: *mut Option<T>,
    previous_callback: Option<T>,
}

impl<T: Copy> CallbackScope<T> {
    fn install(slot: *mut Option<T>, callback: T) -> Self {
        // The caller holds the exclusive callback lock for these ABI-checked slots.
        let previous_callback = unsafe { slot.replace(Some(callback)) };
        Self {
            slot,
            previous_callback,
        }
    }
}

impl<T> Drop for CallbackScope<T> {
    fn drop(&mut self) {
        unsafe { self.slot.write(self.previous_callback.take()) };
    }
}

pub(super) fn advance(
    library: &Library,
    function: AdvanceCall,
    model: *const mjModel,
    data: *mut mjData,
    callbacks: &mut EvaluationCallbacks<'_>,
    drag: Option<&mut DragForce>,
) -> Result<(), String> {
    with_callbacks(library, data, callbacks, drag, || unsafe {
        match function {
            AdvanceCall::Rk4(call) => call(model, data, 4),
            AdvanceCall::Standard(call) => call(model, data),
            AdvanceCall::Skip(call, stage, sensors) => {
                call(model, data, stage as i32, sensors.into())
            }
        }
    })
}

pub(super) fn with_callbacks(
    library: &Library,
    data: *mut mjData,
    callbacks: &mut EvaluationCallbacks<'_>,
    drag: Option<&mut DragForce>,
    run: impl FnOnce(),
) -> Result<(), String> {
    if callbacks.sensor.is_none() && callbacks.actuator.is_none() && callbacks.control.is_none() {
        shared(run);
        return Ok(());
    }
    exclusive(|| {
        let slots = [
            (
                library.actuator_callbacks[0],
                invoke_dynamics as NativeActuator,
            ),
            (library.actuator_callbacks[1], invoke_gain as NativeActuator),
            (library.actuator_callbacks[2], invoke_bias as NativeActuator),
        ];
        if callbacks.sensor.is_some()
            && unsafe { library.sensor_callback.read() }
                .is_some_and(|callback| !std::ptr::fn_addr_eq(callback, invoke as NativeCallback))
        {
            return Err(
                "The native MuJoCo library already has an application sensor callback".into(),
            );
        }
        if callbacks.actuator.is_some()
            && slots.iter().any(|&(slot, trampoline)| {
                unsafe { slot.read() }
                    .is_some_and(|callback| !std::ptr::fn_addr_eq(callback, trampoline))
            })
        {
            return Err(
                "The native MuJoCo library already has an application actuator callback".into(),
            );
        }
        if callbacks.control.is_some()
            && unsafe { library.control_callback.read() }.is_some_and(|callback| {
                !std::ptr::fn_addr_eq(callback, invoke_control as NativeControl)
            })
        {
            return Err(
                "The native MuJoCo library already has an application control callback".into(),
            );
        }
        let _control = callbacks.control.is_some().then(|| {
            CallbackScope::install(library.control_callback, invoke_control as NativeControl)
        });
        let _sensor = callbacks
            .sensor
            .is_some()
            .then(|| CallbackScope::install(library.sensor_callback, invoke as NativeCallback));
        let _actuator = callbacks
            .actuator
            .is_some()
            .then(|| slots.map(|(slot, trampoline)| CallbackScope::install(slot, trampoline)));
        let mut dispatch = Dispatch {
            data,
            drag,
            callbacks: EvaluationCallbacks {
                sensor: callbacks.sensor.as_deref_mut(),
                actuator: callbacks.actuator.as_deref_mut(),
                control: callbacks.control.as_deref_mut(),
            },
        };
        let _dispatch = DispatchScope(ACTIVE.replace(std::ptr::from_mut(&mut dispatch).cast()));
        run();
        Ok(())
    })
}

unsafe extern "C" fn invoke(model: *const mjModel, data: *mut mjData, stage: i32) {
    const USER_SENSOR: i32 = 48;
    let active = ACTIVE.get();
    if active.is_null() || unsafe { (*active).data } != data {
        return;
    }
    let Some(stage) = SensorStage::from_code(stage) else {
        return;
    };
    // MuJoCo calls this synchronously after clearing the user outputs for this
    // stage. A nested evaluation installs a separate dispatch for its data.
    let Some(callback) = (unsafe { &mut (*active).callbacks.sensor }).as_deref_mut() else {
        return;
    };
    let model = unsafe { &*model };
    let data = unsafe { &*data };
    let object = |kind, id: i32| ObjectType::from_code(kind).zip(usize::try_from(id).ok());
    for sensor_id in 0..model.nsensor as usize {
        unsafe {
            if *model.sensor_type.add(sensor_id) != USER_SENSOR
                || *model.sensor_needstage.add(sensor_id) != stage as i32
            {
                continue;
            }
            let address = *model.sensor_adr.add(sensor_id) as usize;
            let dimension = *model.sensor_dim.add(sensor_id) as usize;
            callback.evaluate(
                UserSensorContext {
                    sensor_id,
                    stage,
                    object: object(
                        *model.sensor_objtype.add(sensor_id),
                        *model.sensor_objid.add(sensor_id),
                    ),
                    reference: object(
                        *model.sensor_reftype.add(sensor_id),
                        *model.sensor_refid.add(sensor_id),
                    ),
                    time: data.time,
                    qpos: view(data.qpos, model.nq as usize),
                    qvel: view(data.qvel, model.nv as usize),
                    qacc: (stage == SensorStage::Acceleration)
                        .then(|| view(data.qacc, model.nv as usize)),
                    ctrl: view(data.ctrl, model.nu as usize),
                },
                view_mut(data.sensordata.wrapping_add(address), dimension),
            );
        }
    }
}

unsafe extern "C" fn invoke_control(model: *const mjModel, data: *mut mjData) {
    let active = ACTIVE.get();
    if active.is_null() || unsafe { (*active).data } != data {
        return;
    }
    let Some(callback) = (unsafe { &mut (*active).callbacks.control }).as_deref_mut() else {
        return;
    };
    // MuJoCo provides distinct state and input arrays for this evaluation.
    unsafe {
        let model = &*model;
        let data = &*data;
        let context = ControlContext {
            time: data.time,
            qpos: view(data.qpos, model.nq as usize),
            qvel: view(data.qvel, model.nv as usize),
            act: view(data.act, model.na as usize),
            sensordata: view(data.sensordata, model.nsensordata as usize),
        };
        let ctrl = view_mut(data.ctrl, model.nu as usize);
        let applied = view_mut(data.qfrc_applied, model.nv as usize);
        let applied_body_wrenches = view_mut(data.xfrc_applied.cast(), model.nbody as usize);
        if let Some(drag) = (&mut (*active).drag).as_deref_mut() {
            callback.evaluate(
                context,
                ControlOutput {
                    ctrl,
                    applied_force: &mut drag.applied,
                    applied_body_wrenches,
                },
            );
            drag.apply(applied);
        } else {
            callback.evaluate(
                context,
                ControlOutput {
                    ctrl,
                    applied_force: applied,
                    applied_body_wrenches,
                },
            );
        }
    }
}

unsafe extern "C" fn invoke_dynamics(model: *const mjModel, data: *const mjData, id: i32) -> f64 {
    unsafe { invoke_actuator(model, data, id, ActuatorStage::Dynamics) }
}

unsafe extern "C" fn invoke_gain(model: *const mjModel, data: *const mjData, id: i32) -> f64 {
    unsafe { invoke_actuator(model, data, id, ActuatorStage::Gain) }
}

unsafe extern "C" fn invoke_bias(model: *const mjModel, data: *const mjData, id: i32) -> f64 {
    unsafe { invoke_actuator(model, data, id, ActuatorStage::Bias) }
}

unsafe fn invoke_actuator(
    model: *const mjModel,
    data: *const mjData,
    id: i32,
    stage: ActuatorStage,
) -> f64 {
    let default = if stage == ActuatorStage::Gain { 1. } else { 0. };
    let active = ACTIVE.get();
    if active.is_null() || !std::ptr::eq(unsafe { (*active).data }, data) {
        return default;
    }
    let Some(callback) = (unsafe { &mut (*active).callbacks.actuator }).as_deref_mut() else {
        return default;
    };
    // Indices and buffers come from the ABI-checked model executing this callback.
    unsafe {
        let model = &*model;
        let data = &*data;
        let id = id as usize;
        let start = *model.actuator_actadr.add(id);
        let count = *model.actuator_actnum.add(id) as usize;
        let output = *model.actuator_outadr.add(id) as usize;
        let parameters = match stage {
            ActuatorStage::Dynamics => model.actuator_dynprm,
            ActuatorStage::Gain => model.actuator_gainprm,
            ActuatorStage::Bias => model.actuator_biasprm,
        };
        let context = UserActuatorContext {
            actuator_id: id,
            stage,
            parameters: &*parameters.add(10 * id).cast::<[f64; 10]>(),
            time: data.time,
            length: *data.actuator_length.add(output),
            velocity: *data.actuator_velocity.add(output),
            qpos: view(data.qpos, model.nq as usize),
            qvel: view(data.qvel, model.nv as usize),
            activation: if count == 0 {
                &[]
            } else {
                view(data.act.add(start as usize), count)
            },
            ctrl: view(data.ctrl, model.nu as usize),
        };
        let mut scalar = default;
        if stage == ActuatorStage::Dynamics && count > 1 {
            callback.evaluate(context, view_mut(data.act_dot.add(start as usize), count));
        } else {
            callback.evaluate(context, std::slice::from_mut(&mut scalar));
        }
        scalar
    }
}
