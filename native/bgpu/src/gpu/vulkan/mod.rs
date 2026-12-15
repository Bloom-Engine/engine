//! Bloom's Vulkan backend (feature `vulkan-native`): Windows, Linux, Android.
//!
//! The backend itself is `native`; the rest is shared with the cookers.

pub mod convert;
#[cfg(any(feature = "shader-cook", bloom_vulkan))]
pub mod cook;
#[cfg(any(feature = "shader-cook", bloom_vulkan))]
pub mod cooked;
pub mod group;
#[cfg(bloom_vulkan)]
pub mod native;
pub mod pass;
pub mod pipeline;
pub mod record;
#[cfg(test)]
mod testing;
