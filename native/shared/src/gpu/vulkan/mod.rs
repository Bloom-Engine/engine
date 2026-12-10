//! Bloom's Vulkan backend (feature `vulkan-native`): Windows, Linux, Android.
//!
//! Nothing of the backend is here yet. `hybrid_probe` is the test that decided
//! how it is brought up: one pass recorded with Vulkan inside a frame wgpu owns.

#[cfg(feature = "shader-cook")]
pub mod cook;
#[cfg(all(test, feature = "graph-check"))]
mod hybrid_probe;
