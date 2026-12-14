//! Bloom's Direct3D 12 backend: the default on every Windows target (run on x86_64 with MSVC;
//! ARM64 and the GNU toolchain compiled only), elsewhere feature `d3d12-backend`. Kept possible for the Xbox (no part of it needs the desktop but the window's
//! swap chain, `native/surface.rs`).
//!
//! `cook.rs` turns WGSL into HLSL with naga and HLSL into DXIL with DXC; `cooked.rs` is this
//! backend's part of the pack of cooked shaders; `native/` is the backend itself.

pub mod cook;
#[cfg(any(feature = "d3d12-backend", bloom_d3d12))]
pub mod cooked;
#[cfg(any(feature = "d3d12-backend", bloom_d3d12))]
pub mod native;
