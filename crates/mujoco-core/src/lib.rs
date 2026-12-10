//! MuJoCo simulation through the crate-root `Model`, `Data`, and scene types.
//! The default `rust-engine` feature selects the Rust port of MuJoCo 4.0.1.
//! Use `--no-default-features --features native-bindings` to select the C backend.
//! Upstream algorithms are from Google DeepMind's Apache-2.0 MuJoCo project.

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
    Control = 1 << 6,
    AppliedForce = 1 << 7,
    Plugin = 1 << 13,
}

#[cfg(all(feature = "native-bindings", target_arch = "wasm32"))]
compile_error!("native-bindings requires a native target");

#[cfg(all(
    feature = "native-bindings",
    not(feature = "rust-engine"),
    not(target_arch = "wasm32")
))]
mod native;

#[cfg(all(
    feature = "native-bindings",
    not(feature = "rust-engine"),
    not(target_arch = "wasm32")
))]
mod native_ffi;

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
mod scene;
#[cfg(feature = "rust-engine")]
mod sensor;
#[cfg(any(feature = "rust-engine", feature = "native-bindings"))]
pub use scene::{
    Camera, Drag, Geom, HeightField, JointKind, Light, Material, Mesh, MeshAttributes, Pose, SensorInfo,
    Shape, Site, TendonInfo, TendonPoint, Texture, TextureColorSpace, TextureKind, TextureRole,
};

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
#[cfg(feature = "rust-engine")]
mod mjb_layout;
#[cfg(feature = "rust-engine")]
mod mjcf;
