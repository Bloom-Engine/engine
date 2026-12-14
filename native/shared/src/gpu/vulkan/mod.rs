//! Bloom's Vulkan backend (feature `vulkan-native`): Windows, Linux, Android.
//!
//! Nothing of the backend is here yet. `hybrid_probe` is the test that decided
//! how it is brought up: one pass recorded with Vulkan inside a frame wgpu owns.

pub mod convert;
#[cfg(any(feature = "shader-cook", bloom_vulkan))]
pub mod cook;
#[cfg(any(feature = "shader-cook", bloom_vulkan))]
pub mod cooked;
pub mod group;
#[cfg(feature = "vulkan-hybrid")]
pub mod halves;
#[cfg(feature = "vulkan-hybrid")]
pub mod hybrid;
#[cfg(all(test, feature = "graph-check"))]
mod hybrid_probe;
#[cfg(bloom_vulkan)]
pub mod native;
pub mod pass;
pub mod pipeline;
pub mod record;
#[cfg(test)]
mod testing;
