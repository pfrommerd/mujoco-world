//! MuJoCo simulation through the crate-root `Model`, `Data`, and scene types.
//! The default `rust-engine` feature selects the Rust port of MuJoCo 4.0.1.
//! Use `--no-default-features --features native-bindings` to select the C backend.
//! Upstream algorithms are from Google DeepMind's Apache-2.0 MuJoCo project.
//!
//! Both features expose the same imports to consumers.
//!
//! ```
//! use mujoco_core::{Data, Mesh, Model, Shape};
//! ```
//!
//! ```compile_fail
//! use mujoco_core::rust;
//! ```
//!
//! ```compile_fail
//! use mujoco_core::native;
//! ```

use std::collections::BTreeMap;

/// File bytes indexed by their paths in a model bundle.
pub type Assets = BTreeMap<String, Vec<u8>>;

/// Custom text entry used for the serialized mujoco-world task.
pub const TASK_TEXT: &str = "mujoco_world.task";

/// Simulation state components, using MuJoCo's state bit values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum State {
    Time = 1,
    Position = 1 << 1,
    Velocity = 1 << 2,
    Activation = 1 << 3,
    /// Time-indexed buffers for delayed controls and sampled sensors.
    History = 1 << 4,
    /// Acceleration saved for the next constraint solve.
    Warmstart = 1 << 5,
    Control = 1 << 6,
    AppliedForce = 1 << 7,
    /// World-frame force and torque at each body's center of mass, six values per body.
    AppliedBodyWrench = 1 << 8,
    EqualityActive = 1 << 9,
    MocapPosition = 1 << 10,
    MocapQuaternion = 1 << 11,
    /// Per-simulation values allocated by the model's `nuserdata` setting.
    UserData = 1 << 12,
    Plugin = 1 << 13,
    /// Mutable spring rest references, in MuJoCo's compiled state order.
    Plastic = 1 << 14,
}

/// An upstream MuJoCo state signature. Selected components are packed in bit order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct StateMask(u32);

impl StateMask {
    pub const PHYSICS: Self = Self(
        State::Position as u32
            | State::Velocity as u32
            | State::Activation as u32
            | State::History as u32
            | State::Plastic as u32,
    );
    pub const FULL_PHYSICS: Self =
        Self(Self::PHYSICS.0 | State::Time as u32 | State::Plugin as u32);
    pub const USER: Self = Self(
        State::Control as u32
            | State::AppliedForce as u32
            | State::AppliedBodyWrench as u32
            | State::EqualityActive as u32
            | State::MocapPosition as u32
            | State::MocapQuaternion as u32
            | State::UserData as u32,
    );
    pub const INTEGRATION: Self =
        Self(Self::FULL_PHYSICS.0 | Self::USER.0 | State::Warmstart as u32);

    /// Construct a signature from the bits used by MuJoCo.
    pub const fn from_bits(bits: u32) -> Option<Self> {
        if bits & !Self::INTEGRATION.0 == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }

    pub const fn bits(self) -> u32 {
        self.0
    }

    #[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn components(self) -> impl Iterator<Item = State> {
        [
            State::Time,
            State::Position,
            State::Velocity,
            State::Activation,
            State::History,
            State::Warmstart,
            State::Control,
            State::AppliedForce,
            State::AppliedBodyWrench,
            State::EqualityActive,
            State::MocapPosition,
            State::MocapQuaternion,
            State::UserData,
            State::Plugin,
            State::Plastic,
        ]
        .into_iter()
        .filter(move |component| self.0 & *component as u32 != 0)
    }
}

impl From<State> for StateMask {
    fn from(state: State) -> Self {
        Self(state as u32)
    }
}

impl<Rhs: Into<StateMask>> std::ops::BitOr<Rhs> for StateMask {
    type Output = StateMask;

    fn bitor(self, rhs: Rhs) -> Self::Output {
        Self(self.0 | rhs.into().0)
    }
}

impl<Rhs: Into<StateMask>> std::ops::BitOr<Rhs> for State {
    type Output = StateMask;

    fn bitor(self, rhs: Rhs) -> Self::Output {
        StateMask::from(self) | rhs
    }
}

#[cfg(all(feature = "native-bindings", target_arch = "wasm32"))]
compile_error!("native-bindings requires a native target");

#[cfg(all(
    feature = "native-bindings",
    any(not(feature = "rust-engine"), test),
    not(target_arch = "wasm32")
))]
#[cfg_attr(feature = "rust-engine", allow(dead_code))]
mod native;

#[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
mod native_ffi;

#[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
pub mod raw;

pub mod view;

#[cfg(any(
    feature = "rust-engine",
    all(feature = "native-bindings", not(target_arch = "wasm32"))
))]
mod simulation;
#[cfg(any(
    feature = "rust-engine",
    all(feature = "native-bindings", not(target_arch = "wasm32"))
))]
pub use simulation::{Data, Model};

#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
mod custom;
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
mod scene;
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
mod skin;
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
pub use skin::{Skin, SkinBone, SkinVertex};
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
mod user_data;
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
pub use custom::{ObjectType, TupleElement};
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
mod control;
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
pub use control::{ControlContext, ControlOutput};
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
mod user_actuator;
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
pub use user_actuator::{ActuatorStage, UserActuatorContext};
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
mod user_sensor;
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
pub use user_sensor::{SensorStage, UserSensorContext};
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
mod visual;
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
pub use visual::{
    HeadlightMode, SceneStatistics, VisualColors, VisualGlobal, VisualHeadlight, VisualMap,
    VisualQuality, VisualScale, VisualSettings,
};
#[cfg(feature = "rust-engine")]
mod sampling;
#[cfg(feature = "rust-engine")]
mod sensor;
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
pub use scene::{
    Camera, CameraIntrinsics, CapsuleVertex, Drag, Flex, FlexBox, Geom, HeightField, JointKind,
    Light, LightKind, Material, Mesh, MeshAttributes, Pose, SensorInfo, Shape, Site, TendonInfo,
    TendonPoint, Texture, TextureColorSpace, TextureKind, TextureRgba8, TextureRole,
    capsule_vertices,
};

#[cfg(any(
    feature = "rust-engine",
    all(feature = "native-bindings", not(target_arch = "wasm32"))
))]
mod bundle_path;
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
mod mjz;

#[cfg(feature = "rust-engine")]
mod collision;
#[cfg(feature = "rust-engine")]
mod collision_heightfield;
#[cfg(feature = "rust-engine")]
mod controllers;
#[cfg(feature = "rust-engine")]
mod dynamics;
#[cfg(feature = "rust-engine")]
mod mjb;
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
mod mjb_bundle;
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
#[cfg_attr(not(feature = "rust-engine"), allow(dead_code))]
mod mjb_layout;
#[cfg(feature = "rust-engine")]
mod mjcf;

#[cfg(all(
    test,
    feature = "rust-engine",
    feature = "native-bindings",
    not(target_arch = "wasm32")
))]
mod parity_audit;
