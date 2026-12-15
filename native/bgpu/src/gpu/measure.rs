//! Measurement switches: what changes a backend to compare it with itself, never for a build to
//! keep (RFC 0004, section 2). Each is a `BGPU_MEASURE_*` variable, read only with the `measure`
//! feature, which is off by default, so a shipped program cannot be changed by them:
//!
//! - `BGPU_MEASURE_ZERO_IN_SHADER=1`: Vulkan zeroes workgroup memory in the shader, not by the
//!   driver.
//! - `BGPU_MEASURE_DISPATCH_APART=1` or `=0`: Vulkan records dispatches before a frame's first
//!   render pass in a command buffer of their own, or not, whatever the driver.
//! - `BGPU_MEASURE_SKIP_ZEROING=1`, with `d3d12-garbage`: Direct3D 12 writes no zeros, so the
//!   garbage shows wherever zeroing was needed.
//! - `BGPU_MEASURE_DXC_AT_ONCE=<n>`: how many shaders Direct3D 12 compiles at once.
//! - `BGPU_MEASURE_AS_HINTS=0`: Metal leaves its newer acceleration-structure hints off.
//!
//! And at build time (`option_env!`), Vulkan on a Mac only: `BGPU_MEASURE_NO_TRACKER`,
//! `BGPU_MEASURE_NO_BARRIERS` and `BGPU_MEASURE_FULL_BARRIERS` (`vulkan/native/recorder.rs`).

/// `BGPU_MEASURE_<name>`, with the `measure` feature; without it, never set.
#[allow(dead_code)] // Read by some backends only.
pub(crate) fn var(name: &str) -> Option<String> {
    if !cfg!(feature = "measure") {
        return None;
    }
    std::env::var(format!("BGPU_MEASURE_{name}")).ok()
}
