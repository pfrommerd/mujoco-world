//! MuJoCo backends. The Rust engine ports a subset of MuJoCo 4.0.1.
//! Upstream algorithms are from Google DeepMind's Apache-2.0 MuJoCo project.

#[cfg(all(feature = "native-bindings", target_arch = "wasm32"))]
compile_error!("native-bindings requires a native target");

#[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
pub mod native;

#[cfg(all(
    feature = "native-bindings",
    not(feature = "rust-engine"),
    not(target_arch = "wasm32")
))]
pub use native::{Data, Library, Model, State};

#[cfg(feature = "rust-engine")]
mod collision;
#[cfg(feature = "rust-engine")]
mod controllers;
#[cfg(feature = "rust-engine")]
mod dynamics;
#[cfg(feature = "rust-engine")]
mod mjcf;

#[cfg(feature = "rust-engine")]
pub use dynamics::{Data, Drag};
#[cfg(feature = "rust-engine")]
pub use mjcf::{Assets, Camera, Geom, JointKind, Light, Mesh, Model, Shape};
