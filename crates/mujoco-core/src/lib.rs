//! MuJoCo simulation through the crate-root `Model` and `Data` types.
//! The default `rust-engine` feature selects the Rust port of MuJoCo 4.0.1.
//! Convex hulls also use Rust by default. The optional `native-qhull` feature
//! selects vendored C Qhull for comparisons that require its triangle order.
//! Use `--no-default-features --features native-bindings` to select the C backend.
//! Upstream algorithms are from Google DeepMind's Apache-2.0 MuJoCo project.
//!
//! Both backends expose the same simulation API. Rendering lives in
//! `mujoco-world-web`, which owns drawing, geometry preparation, camera
//! projection, and texture conversion. Its `viewer-metadata` dependency feature
//! gives it access to compiled model assets and light transforms.
//!
//! ```compile_fail
//! use mujoco_core::renderer;
//! ```
//!
//! ```compile_fail
//! use mujoco_core::capsule_vertices;
//! ```
//!
//! ```compile_fail
//! use mujoco_core::TextureRgba8;
//! ```
//!
//! ```compile_fail
//! fn sample(data: &mujoco_core::Data) {
//!     let _ = data.tendon_curve(0, 16);
//! }
//! ```
//!
//! ```compile_fail
//! fn project(camera: &mujoco_core::Camera) {
//!     let _ = camera.projection(1.0, 0.01, 100.0);
//! }
//! ```
//!
//! ```compile_fail
//! fn deform(skin: &mujoco_core::Skin) {
//!     let _ = skin.deform(&[], &mut Vec::new());
//! }
//! ```
//!
//! ```compile_fail
//! # #[cfg(feature = "viewer-metadata")]
//! fn shadow(light: &mujoco_core::Light, model: &mujoco_core::Model) {
//!     let _ = light.shadow_transform(
//!         Default::default(), Default::default(), model.statistics(), model.visual(),
//!     );
//! }
//! # #[cfg(not(feature = "viewer-metadata"))]
//! # use mujoco_core::Light;
//! ```
//!
//! ```no_run
//! use mujoco_core::prelude::*;
//!
//! # fn main() -> Result<(), String> {
//! let model = MjModel::from_xml_string("<mujoco/>")?;
//! let mut data = model.try_make_data()?;
//! data.try_step()?;
//! # Ok(())
//! # }
//! ```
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

/// Signed geom separation and world-space surface points in argument order.
/// When no pair is found within the cutoff, distance is the cutoff and points are zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeomDistance {
    pub distance: f64,
    pub points: [[f64; 3]; 2],
}

/// Visibility and body filters for a ray query in world coordinates.
#[derive(Clone, Copy, Debug)]
pub struct RayOptions {
    pub geom_group: Option<[bool; 6]>,
    pub include_static: bool,
    pub exclude_body: Option<usize>,
}

impl Default for RayOptions {
    fn default() -> Self {
        Self {
            geom_group: None,
            include_static: true,
            exclude_body: None,
        }
    }
}

/// Intersection with a compiled geom at `origin + distance * direction`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    pub geom: usize,
    pub distance: f64,
    pub normal: [f64; 3],
}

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

#[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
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
pub use simulation::{
    BodyDynamics, ConeHessian, ConstraintIsland, ConstraintRow, ConstraintSource, ConstraintState,
    ConstraintUpdate, ContactInfo, ContactSide, ContactSpec, Data, DynamicsSkip, ForwardSkip,
    HistoryInfo, Interpolation, InverseDerivatives, Keyframe, KinematicTree, Model, SleepPolicy,
    SleepState, SleepStatus, SolverIteration, SolverStats, SubtreeMotion, Transition, WarningKind,
    WarningStat,
};

/// Select a specific implementation when multiple backend features are enabled.
pub mod backends {
    #[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
    pub use crate::simulation::native;
    #[cfg(feature = "rust-engine")]
    pub use crate::simulation::rust;
}

#[cfg(any(
    feature = "rust-engine",
    all(feature = "native-bindings", not(target_arch = "wasm32"))
))]
pub mod wrappers;

#[cfg(any(
    feature = "rust-engine",
    all(feature = "native-bindings", not(target_arch = "wasm32"))
))]
pub mod prelude {
    pub use crate::wrappers::{Attachment, MjData, MjModel, MjSpec, MjVfs, MjsBody, MjsSite};
}

/// C layouts for interoperation with the official native backend.
#[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
pub mod ffi {
    pub use crate::native_ffi::{mjContact, mjData_ as mjData, mjModel_ as mjModel};
}

#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
mod builtin_plugins;

#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
mod custom;
#[cfg(any(
    feature = "rust-engine",
    all(feature = "native-bindings", not(target_arch = "wasm32"))
))]
mod transmission;
#[cfg(any(
    feature = "rust-engine",
    all(feature = "native-bindings", not(target_arch = "wasm32"))
))]
pub use transmission::{ActuatorInfo, ActuatorTransmission, SparseJacobian};
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
mod flex_ray;
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
mod scene;
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
pub use flex_ray::{FlexRayHit, FlexRayOptions};
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
mod skin;
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
pub use skin::{Skin, SkinBone, SkinHit};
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
pub use visual::SceneStatistics;
#[cfg(all(
    any(feature = "rust-engine", feature = "native-bindings"),
    feature = "viewer-metadata"
))]
pub use visual::{
    HeadlightMode, VisualColors, VisualGlobal, VisualHeadlight, VisualMap, VisualQuality,
    VisualScale, VisualSettings,
};
#[cfg(all(
    any(feature = "rust-engine", feature = "native-bindings"),
    not(feature = "viewer-metadata")
))]
pub(crate) use visual::VisualSettings;
#[cfg(feature = "rust-engine")]
mod sampling;
#[cfg(feature = "rust-engine")]
mod sensor;
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
pub use scene::{
    Camera, CameraIntrinsics, Drag, Flex, FlexBox, Geom, HeightField, JointKind, Mesh, Pose,
    SameFrame, SensorInfo, Shape, Site, TendonInfo, TendonPoint,
};
#[cfg(all(
    any(feature = "rust-engine", feature = "native-bindings"),
    feature = "viewer-metadata"
))]
pub use scene::{
    Light, LightKind, Material, MeshAttributes, Texture, TextureColorSpace, TextureKind,
    TextureRole,
};
#[cfg(all(
    any(feature = "rust-engine", feature = "native-bindings"),
    not(feature = "viewer-metadata")
))]
pub(crate) use scene::{
    Light, LightKind, Material, MeshAttributes, Texture, TextureColorSpace, TextureKind,
    TextureRole,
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
