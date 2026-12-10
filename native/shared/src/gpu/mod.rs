//! Bloom's render backend layer: the one way from the renderer to a graphics API.
//!
//! The backend is chosen at compile time and this module's types are that
//! backend's types: no trait objects, no function tables, no id lookups, so
//! the layer costs nothing. Today wgpu is the only backend. `types.rs` holds the
//! names that are Bloom's own, converted when an object is created; every other
//! name is still an alias of wgpu's.
//!
//! No code outside this folder names a graphics API crate. CI runs
//! `python3 tools/gpu_facade.py --check`; without `--check` the script rewrites
//! `wgpu::` to `gpu::`, which is how later renderer work is brought over.

#[cfg(all(feature = "metal-hybrid", not(target_vendor = "apple")))]
compile_error!("metal-hybrid is for Apple's systems");
#[cfg(all(feature = "metal-hybrid", feature = "graph-check"))]
compile_error!("graph-check reads wgpu's tracking, which does not see metal-hybrid's passes");

mod frame_buffer;
#[cfg(feature = "metal-hybrid")]
mod hybrid;
#[cfg(feature = "metal-hybrid")]
mod metal;
mod targets;
mod types;
mod wgpu_backend;
mod wgpu_commands;
mod wgpu_device;
#[cfg(feature = "graph-check")]
mod wgpu_graph_check;
mod wgpu_objects;
mod wgpu_rays;
pub use frame_buffer::{frame_ended, FrameBuffer};
pub use targets::*;
pub use types::*;
pub use wgpu_backend::*;
