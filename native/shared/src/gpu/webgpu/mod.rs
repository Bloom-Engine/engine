//! Bloom's WebGPU backend for the browser (docs/webgpu-backend.md).
//!
//! `js/bloom_gpu.js` holds the browser's objects and is called one command at a time
//! (`imports.rs`). `native` is the backend the renderer sees.

mod imports;
pub mod native;
