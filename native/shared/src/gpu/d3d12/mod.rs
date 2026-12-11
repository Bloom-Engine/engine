//! Bloom's Direct3D 12 backend (feature `d3d12-backend`): Windows, and kept possible for
//! the Xbox (no part of it needs the desktop but the window's swap chain, `native/surface.rs`).
//!
//! `cook.rs` turns WGSL into HLSL with naga and HLSL into DXIL with DXC; `cooked.rs` is this
//! backend's part of the pack of cooked shaders; `native/` is the backend itself.

pub mod cook;
#[cfg(feature = "d3d12-backend")]
pub mod cooked;
#[cfg(feature = "d3d12-backend")]
pub mod native;
