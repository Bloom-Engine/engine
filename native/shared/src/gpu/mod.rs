//! Bloom's render backend layer: the one way from the renderer to a graphics API.
//!
//! The backend is chosen at compile time and this module's types are that
//! backend's types: no trait objects, no function tables, no id lookups, so
//! the layer costs nothing. wgpu is the default, `metal-native` is Metal without
//! it. `types.rs` and `descriptors.rs` hold what they share.
//!
//! No code outside this folder names a graphics API crate. CI runs
//! `python3 tools/gpu_facade.py --check`; without `--check` the script rewrites
//! `wgpu::` to `gpu::`, which is how later renderer work is brought over.

#[cfg(all(feature = "metal-hybrid", not(target_vendor = "apple")))]
compile_error!("metal-hybrid is for Apple's systems");
#[cfg(all(feature = "metal-native", not(target_vendor = "apple")))]
compile_error!("metal-native is for Apple's systems");
#[cfg(all(
    feature = "metal-native",
    any(
        feature = "metal-hybrid",
        feature = "vulkan-hybrid",
        feature = "graph-check",
        feature = "frame-buffer-check"
    )
))]
compile_error!("metal-native has no wgpu for the checks and the hybrid to work on");
#[cfg(all(feature = "metal-hybrid", feature = "graph-check"))]
compile_error!("graph-check reads wgpu's tracking, which does not see metal-hybrid's passes");
#[cfg(all(
    feature = "vulkan-hybrid",
    any(feature = "metal-hybrid", feature = "graph-check")
))]
compile_error!("vulkan-hybrid goes with neither metal-hybrid nor graph-check");

#[cfg(all(feature = "vulkan-backend", feature = "metal-native"))]
compile_error!("one backend: vulkan-backend or metal-native");
#[cfg(all(
    feature = "vulkan-backend",
    any(
        feature = "metal-hybrid",
        feature = "vulkan-hybrid",
        feature = "graph-check",
        feature = "frame-buffer-check"
    )
))]
compile_error!("vulkan-backend has no wgpu for the checks and the hybrid to work on");

mod descriptors;
mod frame_buffer;
#[cfg(feature = "metal-hybrid")]
mod hybrid;
#[cfg(any(feature = "metal-hybrid", feature = "metal-native"))]
mod metal;
mod targets;
mod types;
#[cfg(feature = "vulkan-native")]
mod vulkan;
#[cfg(feature = "vulkan-hybrid")]
use vulkan::{halves as metal, hybrid};
#[cfg(not(bloom_native))]
mod wgpu_backend;
#[cfg(not(bloom_native))]
mod wgpu_commands;
#[cfg(not(bloom_native))]
mod wgpu_device;
#[cfg(feature = "graph-check")]
mod wgpu_graph_check;
#[cfg(not(bloom_native))]
mod wgpu_objects;
#[cfg(not(bloom_native))]
mod wgpu_rays;
pub use descriptors::*;
#[cfg(not(bloom_native))]
pub use frame_buffer::frame_ended;
pub use frame_buffer::FrameBuffer;
#[cfg(feature = "metal-native")]
pub use metal::native::*;
#[cfg(feature = "vulkan-backend")]
pub use vulkan::native::*;
pub use targets::*;
pub use types::*;
#[cfg(not(bloom_native))]
pub use wgpu_backend::*;
