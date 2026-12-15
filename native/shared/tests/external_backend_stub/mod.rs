//! A stub external backend: the seam's proof in this repository (docs/gpu-interface.md, "An
//! external backend"). Built with `--features external-backend,vulkan-backend` and
//! `BLOOM_EXTERNAL_BACKEND` naming this folder, it is compiled into bloom-shared as
//! `gpu::external`, and its `native` is the build's backend: here, the Vulkan base's types, so the
//! golden suite through it must give the Vulkan run's results.
//!
//! A real external backend declares the same names in its own `native` (the list in
//! `native/bgpu/src/gpu/interface.rs` is what they must do), wrapping or replacing the base's, or with no base.

pub mod native {
    // `external::native` in `gpu`: two levels up is `gpu`, where the base is.
    pub use super::super::vulkan::native::*;
}
