//! What a bind group layout's entries are, and what samplers are made from (slice 3). Shapes and
//! values as wgpu-types 29 (under wgpu's MIT/Apache-2.0 licence). Shader stages keep WebGPU's
//! bits: the browser backend hands them on as they are.

use super::super::types::flags;
use super::super::Label;
use super::format::TextureFormat;
use super::state::CompareFunction;
use super::texture::{TextureSampleType, TextureViewDimension};
use std::num::NonZeroU32;

/// A size in bytes that is not zero.
pub type BufferSize = std::num::NonZeroU64;

flags! {
    /// The shader stages a binding is visible to. WebGPU's bits for the first three.
    ShaderStages:
    VERTEX = 0;
    FRAGMENT = 1;
    COMPUTE = 2;
    TASK = 3;
    MESH = 4;
    RAY_GENERATION = 5;
    ANY_HIT = 6;
    CLOSEST_HIT = 7;
    MISS = 8;
}

impl ShaderStages {
    pub const NONE: Self = Self::empty();
    pub const VERTEX_FRAGMENT: Self = Self::VERTEX.union(Self::FRAGMENT);
}

/// One entry of a bind group layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BindGroupLayoutEntry {
    pub binding: u32,
    pub visibility: ShaderStages,
    pub ty: BindingType,
    /// An array of this many, if it is one.
    pub count: Option<NonZeroU32>,
}

/// What is bound.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum BindingType {
    Buffer {
        ty: BufferBindingType,
        has_dynamic_offset: bool,
        min_binding_size: Option<BufferSize>,
    },
    Sampler(SamplerBindingType),
    Texture {
        sample_type: TextureSampleType,
        view_dimension: TextureViewDimension,
        multisampled: bool,
    },
    StorageTexture {
        access: StorageTextureAccess,
        format: TextureFormat,
        view_dimension: TextureViewDimension,
    },
    AccelerationStructure {
        vertex_return: bool,
    },
    ExternalTexture,
}

impl BindingType {
    pub fn has_dynamic_offset(&self) -> bool {
        match *self {
            Self::Buffer {
                has_dynamic_offset, ..
            } => has_dynamic_offset,
            _ => false,
        }
    }
}

/// How a bound buffer is used.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum BufferBindingType {
    #[default]
    Uniform,
    Storage {
        read_only: bool,
    },
}

/// How a bound sampler samples.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SamplerBindingType {
    Filtering,
    NonFiltering,
    Comparison,
}

/// How a storage texture is accessed.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum StorageTextureAccess {
    WriteOnly,
    ReadOnly,
    ReadWrite,
    Atomic,
}

/// What a sampler is made from.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplerDescriptor<'a> {
    pub label: Label<'a>,
    pub address_mode_u: AddressMode,
    pub address_mode_v: AddressMode,
    pub address_mode_w: AddressMode,
    pub mag_filter: FilterMode,
    pub min_filter: FilterMode,
    pub mipmap_filter: MipmapFilterMode,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
    pub compare: Option<CompareFunction>,
    pub anisotropy_clamp: u16,
    pub border_color: Option<SamplerBorderColor>,
}

impl Default for SamplerDescriptor<'_> {
    fn default() -> Self {
        Self {
            label: None,
            address_mode_u: AddressMode::default(),
            address_mode_v: AddressMode::default(),
            address_mode_w: AddressMode::default(),
            mag_filter: FilterMode::default(),
            min_filter: FilterMode::default(),
            mipmap_filter: MipmapFilterMode::default(),
            lod_min_clamp: 0.0,
            lod_max_clamp: 32.0,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        }
    }
}

/// What a sampler reads outside 0 to 1.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Hash, Eq, PartialEq)]
pub enum AddressMode {
    #[default]
    ClampToEdge = 0,
    Repeat = 1,
    MirrorRepeat = 2,
    ClampToBorder = 3,
}

/// How a sampler filters within a level.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Hash, Eq, PartialEq)]
pub enum FilterMode {
    #[default]
    Nearest = 0,
    Linear = 1,
}

/// How a sampler filters between levels.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Hash, Eq, PartialEq)]
pub enum MipmapFilterMode {
    #[default]
    Nearest = 0,
    Linear = 1,
}

/// The colour a sampler reads outside 0 to 1 with `ClampToBorder`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum SamplerBorderColor {
    TransparentBlack,
    OpaqueBlack,
    OpaqueWhite,
    Zero,
}
