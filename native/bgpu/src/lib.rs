//! bgpu, Bloom GPU: one set of native GPU backends behind a wgpu-shaped API.
//!
//! The backend is chosen at compile time, one per build (build.rs, `default_backend`): Bloom's Metal
//! on Apple's systems, Bloom's Vulkan on Linux and Android (64-bit), Bloom's Direct3D 12 on Windows,
//! Bloom's WebGPU in the browser (wasm32 with the feature `web`), or an external backend
//! (`external-backend`). A feature names another where the target allows it. The types are that
//! backend's types: no trait objects and no dispatch at run time.
//!
//! Everything is in [`gpu`] and re-exported here, so `bgpu::Device` and `bgpu::gpu::Device` are the
//! same type. Bloom's engine uses it as `bloom_shared::gpu` (docs/rfc/0004-bgpu.md).
#![allow(static_mut_refs)]

pub mod gpu;
pub use gpu::*;

/// The test-device helpers of the library tests of bgpu and of the crates that use it (feature
/// `test-support`): a "skip:" line without a device, `BLOOM_GPU_TESTS_REQUIRED=1`, and one test at
/// a time on WARP.
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub mod test_device;

/// Where the Metal backend reports that the GPU stopped a command.
#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
mod ffi {
    pub(crate) fn log_error(msg: &str) {
        eprintln!("{msg}");
    }
}

/// The golden tests in a browser (feature `web-goldens`): a wait on the device suspends until the
/// page reports every device's work done. The import is the one the engine's test runner gives
/// (`bloom_goldens.gpu_done`, tools/web_goldens.py), as a suspending import.
#[cfg(all(target_arch = "wasm32", feature = "web-goldens"))]
mod web_goldens {
    #[link(wasm_import_module = "bloom_goldens")]
    extern "C" {
        fn gpu_done();
    }

    pub(crate) fn wait_for_gpu() {
        unsafe { gpu_done() }
    }
}
