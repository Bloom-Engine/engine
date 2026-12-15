//! Bloom's own names for what the GPU interface takes and gives that is not an object: the
//! same for every backend, and no backend's: the backends use them as they are.
//!
//! Each name keeps the shape and the meaning of wgpu's of the same name, so a call site does not
//! change when its backend does. Where the text of a definition follows wgpu's (wgpu-types and
//! wgpu, version 29), it is used under wgpu's licence, MIT or Apache-2.0 at the user's option:
//! Copyright (c) 2021 The gfx-rs developers.
//!
//! Slice 1 of the vocabulary (docs/gpu-interface.md): what wgpu itself defined, not wgpu-types.

use std::borrow::Cow;

use super::Label;

mod binding;
mod device;
mod format;
mod instance;
mod limits;
mod options;
mod passes;
mod pipeline;
mod rays;
mod state;
mod texture;
mod upscaler;
pub use binding::*;
pub use device::*;
pub use format::*;
pub use instance::*;
pub use limits::*;
#[allow(unused_imports)] // Some are read by some backends only.
pub(crate) use options::{
    apply as apply_options, dxc_folder, set_dxc_folder, ARRAY_CHECKS, BARRIER_CHECKS, CHECKS,
    HLSL_ON_ERROR, NO_PLATFORM_UPSCALER, NO_RESIDENCY_SETS, PASS_STATS, SHADERS_STRICT,
    SHADER_CHECKS,
};
pub use options::{Agility, CookedShaders, Diagnostics, Lacking, Options};
pub use passes::*;
pub use pipeline::*;
/// Window and display handles: the crate wgpu uses too.
pub use raw_window_handle as rwh;
pub use rays::*;
pub use state::*;
pub use texture::*;
pub use upscaler::*;

/// The source of a shader module: WGSL text, the one form the renderer hands over.
#[derive(Clone, Debug)]
pub enum ShaderSource<'a> {
    Wgsl(Cow<'a, str>),
}

/// What a shader module is made from.
#[derive(Clone, Debug)]
pub struct ShaderModuleDescriptor<'a> {
    pub label: Label<'a>,
    pub source: ShaderSource<'a>,
}

/// What a bind group layout is made from.
#[derive(Clone, Debug)]
pub struct BindGroupLayoutDescriptor<'a> {
    pub label: Label<'a>,
    pub entries: &'a [BindGroupLayoutEntry],
}

/// How a pipeline's stage is compiled: values for the shader's overridable constants (by `@id`
/// as a decimal number, or by name; the last one given wins), and whether workgroup memory
/// starts at zero.
#[derive(Clone, Debug)]
pub struct PipelineCompilationOptions<'a> {
    pub constants: &'a [(&'a str, f64)],
    pub zero_initialize_workgroup_memory: bool,
}

impl Default for PipelineCompilationOptions<'_> {
    fn default() -> Self {
        Self {
            constants: &[],
            zero_initialize_workgroup_memory: true,
        }
    }
}

/// What a mapped buffer is mapped for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MapMode {
    Read,
    Write,
}

/// Which errors an error scope catches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ErrorFilter {
    Validation,
    OutOfMemory,
    Internal,
}

/// A buffer could not be mapped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferAsyncError;

impl std::fmt::Display for BufferAsyncError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Error occurred when trying to async map a buffer")
    }
}

impl std::error::Error for BufferAsyncError {}

/// What a surface is made for, safely: on the web, a canvas. (A native window comes in through
/// `SurfaceTargetUnsafe`.)
pub enum SurfaceTarget<'window> {
    #[cfg(target_arch = "wasm32")]
    Canvas(web_sys::HtmlCanvasElement),
    #[doc(hidden)]
    _Window(
        std::marker::PhantomData<&'window ()>,
        std::convert::Infallible,
    ),
}

/// What a surface is made for, from raw handles: the caller keeps them valid for as long as the
/// surface lives.
pub enum SurfaceTargetUnsafe {
    /// A window and, where the system has one, its display.
    RawHandle {
        raw_display_handle: Option<raw_window_handle::RawDisplayHandle>,
        raw_window_handle: raw_window_handle::RawWindowHandle,
    },
    /// A `CAMetalLayer` the caller made (`*mut CAMetalLayer`).
    #[cfg(target_vendor = "apple")]
    CoreAnimationLayer(*mut std::ffi::c_void),
}

/// `[gpu::VertexAttribute; N]` from `location => format` pairs, packed in order: each offset is
/// the sum of the sizes before it.
#[macro_export]
macro_rules! vertex_attr_array {
    ($($location:expr => $format:ident),* $(,)?) => {
        $crate::vertex_attr_array!(@attrs 0; []; $($location => $format,)*)
    };
    (@attrs $offset:expr; [$($done:expr,)*];) => {
        [$($done,)*]
    };
    (@attrs $offset:expr; [$($done:expr,)*]; $location:expr => $format:ident, $($rest:tt)*) => {
        $crate::vertex_attr_array!(
            @attrs $offset + $crate::gpu::VertexFormat::$format.size();
            [$($done,)* $crate::gpu::VertexAttribute {
                format: $crate::gpu::VertexFormat::$format,
                offset: $offset,
                shader_location: $location,
            },];
            $($rest)*
        )
    };
}
pub use crate::vertex_attr_array;

pub mod util {
    /// The arguments of an indexed indirect draw, as the GPU reads them.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct DrawIndexedIndirectArgs {
        pub index_count: u32,
        pub instance_count: u32,
        pub first_index: u32,
        pub base_vertex: i32,
        pub first_instance: u32,
    }

    impl DrawIndexedIndirectArgs {
        /// The 20 bytes the GPU reads.
        pub fn as_bytes(&self) -> &[u8] {
            // SAFETY: repr(C), five 4-byte fields, no padding.
            unsafe {
                std::slice::from_raw_parts(
                    (self as *const Self).cast::<u8>(),
                    std::mem::size_of::<Self>(),
                )
            }
        }
    }

    /// The order of a texture's data with more than one layer and level: every level of the
    /// first layer first (`LayerMajor`), or every layer of the first level first (`MipMajor`).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum TextureDataOrder {
        #[default]
        LayerMajor,
        MipMajor,
    }
}
