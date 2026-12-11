//! Bloom's render backend layer: the one way from the renderer to a graphics API.
//!
//! The backend is chosen at compile time and this module's types are that
//! backend's types: no trait objects, no function tables, no id lookups, so
//! the layer costs nothing. wgpu is the default, `metal-native` is Metal without
//! it, `vulkan-backend` Vulkan and `d3d12-backend` Direct3D 12. `types.rs` and `descriptors.rs` hold what they share.
//!
//! No code outside this folder names a graphics API crate. CI runs
//! `python3 tools/gpu_facade.py --check`; without `--check` the script rewrites
//! `wgpu::` to `gpu::`, which is how later renderer work is brought over.

#[cfg(all(feature = "metal-native", not(target_vendor = "apple")))]
compile_error!("metal-native is for Apple's systems");
#[cfg(all(
    feature = "metal-native",
    any(
        feature = "vulkan-hybrid",
        feature = "graph-check",
        feature = "frame-buffer-check"
    )
))]
compile_error!("metal-native has no wgpu for the checks and the hybrid to work on");
#[cfg(all(feature = "vulkan-hybrid", feature = "graph-check"))]
compile_error!("graph-check reads wgpu's tracking, which does not see vulkan-hybrid's passes");

#[cfg(all(feature = "vulkan-backend", feature = "metal-native"))]
compile_error!("one backend: vulkan-backend or metal-native");
#[cfg(all(
    feature = "vulkan-backend",
    any(
        feature = "vulkan-hybrid",
        feature = "graph-check",
        feature = "frame-buffer-check"
    )
))]
compile_error!("vulkan-backend has no wgpu for the checks and the hybrid to work on");

#[cfg(all(feature = "d3d12-backend", not(windows)))]
compile_error!("d3d12-backend is for Windows");
#[cfg(all(
    feature = "d3d12-backend",
    any(feature = "vulkan-backend", feature = "metal-native")
))]
compile_error!("one backend: d3d12-backend, vulkan-backend or metal-native");
#[cfg(all(
    feature = "d3d12-backend",
    any(
        feature = "vulkan-hybrid",
        feature = "graph-check",
        feature = "frame-buffer-check"
    )
))]
compile_error!("d3d12-backend has no wgpu for the checks and the hybrid to work on");

// Shaders cooked before the game runs, for every backend of Bloom's own.
#[cfg(any(bloom_native, feature = "shader-cook", feature = "d3d12-cook"))]
mod cooked;
#[cfg(any(feature = "d3d12-backend", all(windows, feature = "d3d12-cook")))]
mod d3d12;
mod descriptors;
mod frame_buffer;
#[cfg(feature = "metal-native")]
mod metal;
mod targets;
#[cfg(bloom_native)]
mod totals;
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
#[cfg(feature = "d3d12-backend")]
pub use d3d12::native::*;
pub use descriptors::*;
#[cfg(not(bloom_native))]
pub use frame_buffer::frame_ended;
pub use frame_buffer::FrameBuffer;
#[cfg(feature = "metal-native")]
pub use metal::native::*;
pub use targets::*;
#[cfg(bloom_native)]
pub use totals::totals;
pub use types::*;
#[cfg(feature = "vulkan-backend")]
pub use vulkan::native::*;
#[cfg(not(bloom_native))]
pub use wgpu_backend::*;
