//! Compile JSX worlds into portable MJCF for the upstream MuJoCo engine, and run
//! the declarative tasks they register.
//!
//! The [`task`] module is always available and builds for WebAssembly. The
//! compiler and asset repositories need the default `compiler` feature.
pub mod task;

#[cfg(feature = "compiler")]
mod jsx;
#[cfg(feature = "compiler")]
mod mirror;
#[cfg(feature = "compiler")]
mod portable;
#[cfg(feature = "compiler")]
mod repository;
#[cfg(feature = "compiler")]
mod setup;
#[cfg(feature = "compiler")]
mod sources_config;
#[cfg(feature = "compiler")]
mod world;
#[cfg(feature = "compiler")]
mod xml;

#[cfg(feature = "python")]
mod python;
#[cfg(feature = "python")]
mod python_task;

#[cfg(feature = "compiler")]
pub use jsx::{Kind, Parameter};
#[cfg(feature = "compiler")]
pub use portable::pack_mjz;
#[cfg(feature = "compiler")]
pub use repository::AssetRepository;
#[cfg(feature = "compiler")]
pub use world::{Bundle, CompiledWorld};
