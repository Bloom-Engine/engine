//! The interface's values in Vulkan's words.
//!
//! The backend's own table, so that it does not need wgpu's. While wgpu is the
//! reference, `tests` holds it against wgpu-hal's table.

use crate::gpu::{AstcBlock, AstcChannel, TextureFormat};
use ash::vk;

/// A clear value for a target of `format`, in the member of Vulkan's union the format reads:
/// `uint32` for unsigned integer formats, `int32` for signed, `float32` for the rest. The union's
/// bits are taken as they are: `u32::MAX` given as `float32` reads as 0x4F800000 in an `Rg32Uint`
/// target (issue 329, B5: the visibility IDs on a Radeon).
pub fn clear_color(format: TextureFormat, c: crate::gpu::Color) -> vk::ClearColorValue {
    use TextureFormat as T;
    match format {
        T::R8Uint
        | T::R16Uint
        | T::R32Uint
        | T::Rg8Uint
        | T::Rg16Uint
        | T::Rg32Uint
        | T::Rgba8Uint
        | T::Rgba16Uint
        | T::Rgba32Uint
        | T::Rgb10a2Uint
        // Never a render target today (a storage and atomic format); here so that one would not
        // clear as float bits either.
        | T::R64Uint => vk::ClearColorValue {
            uint32: [c.r as u32, c.g as u32, c.b as u32, c.a as u32],
        },
        T::R8Sint
        | T::R16Sint
        | T::R32Sint
        | T::Rg8Sint
        | T::Rg16Sint
        | T::Rg32Sint
        | T::Rgba8Sint
        | T::Rgba16Sint
        | T::Rgba32Sint => vk::ClearColorValue {
            int32: [c.r as i32, c.g as i32, c.b as i32, c.a as i32],
        },
        _ => vk::ClearColorValue {
            float32: [c.r as f32, c.g as f32, c.b as f32, c.a as f32],
        },
    }
}

/// Vulkan's format for `format`, with the "24plus" depth formats as `DepthFormats::PREFERRED`
/// gives them: a texture, view, target or pipeline takes its device's (`Core::depth`).
pub fn format(format: TextureFormat) -> vk::Format {
    try_format(format).unwrap_or_else(|| panic!("gpu: no Vulkan format for {format:?}"))
}

/// Vulkan's format for `format`, if it has one: all of WebGPU's but `NV12` and `P010`. Whether
/// the GPU can use it is the adapter's to say (its features).
pub fn try_format(format: TextureFormat) -> Option<vk::Format> {
    use vk::Format as F;
    use TextureFormat as T;
    Some(match format {
        T::R8Unorm => F::R8_UNORM,
        T::R8Snorm => F::R8_SNORM,
        T::R8Uint => F::R8_UINT,
        T::R8Sint => F::R8_SINT,
        T::R16Uint => F::R16_UINT,
        T::R16Sint => F::R16_SINT,
        T::R16Unorm => F::R16_UNORM,
        T::R16Snorm => F::R16_SNORM,
        T::R16Float => F::R16_SFLOAT,
        T::Rg8Unorm => F::R8G8_UNORM,
        T::Rg8Snorm => F::R8G8_SNORM,
        T::Rg8Uint => F::R8G8_UINT,
        T::Rg8Sint => F::R8G8_SINT,
        T::R32Uint => F::R32_UINT,
        T::R32Sint => F::R32_SINT,
        T::R32Float => F::R32_SFLOAT,
        T::Rg16Uint => F::R16G16_UINT,
        T::Rg16Sint => F::R16G16_SINT,
        T::Rg16Unorm => F::R16G16_UNORM,
        T::Rg16Snorm => F::R16G16_SNORM,
        T::Rg16Float => F::R16G16_SFLOAT,
        T::Rgba8Unorm => F::R8G8B8A8_UNORM,
        T::Rgba8UnormSrgb => F::R8G8B8A8_SRGB,
        T::Rgba8Snorm => F::R8G8B8A8_SNORM,
        T::Rgba8Uint => F::R8G8B8A8_UINT,
        T::Rgba8Sint => F::R8G8B8A8_SINT,
        T::Bgra8Unorm => F::B8G8R8A8_UNORM,
        T::Bgra8UnormSrgb => F::B8G8R8A8_SRGB,
        T::Rgb9e5Ufloat => F::E5B9G9R9_UFLOAT_PACK32,
        T::Rgb10a2Uint => F::A2B10G10R10_UINT_PACK32,
        T::Rgb10a2Unorm => F::A2B10G10R10_UNORM_PACK32,
        T::Rg11b10Ufloat => F::B10G11R11_UFLOAT_PACK32,
        T::R64Uint => F::R64_UINT,
        T::Rg32Uint => F::R32G32_UINT,
        T::Rg32Sint => F::R32G32_SINT,
        T::Rg32Float => F::R32G32_SFLOAT,
        T::Rgba16Uint => F::R16G16B16A16_UINT,
        T::Rgba16Sint => F::R16G16B16A16_SINT,
        T::Rgba16Unorm => F::R16G16B16A16_UNORM,
        T::Rgba16Snorm => F::R16G16B16A16_SNORM,
        T::Rgba16Float => F::R16G16B16A16_SFLOAT,
        T::Rgba32Uint => F::R32G32B32A32_UINT,
        T::Rgba32Sint => F::R32G32B32A32_SINT,
        T::Rgba32Float => F::R32G32B32A32_SFLOAT,
        T::Depth16Unorm => F::D16_UNORM,
        T::Depth32Float => F::D32_SFLOAT,
        // "24plus" is a least: the preferred formats here, the device's in `DepthFormats`.
        T::Depth24Plus => F::D32_SFLOAT,
        T::Depth24PlusStencil8 | T::Depth32FloatStencil8 => F::D32_SFLOAT_S8_UINT,
        T::Stencil8 => F::S8_UINT,
        T::Bc1RgbaUnorm => F::BC1_RGBA_UNORM_BLOCK,
        T::Bc1RgbaUnormSrgb => F::BC1_RGBA_SRGB_BLOCK,
        T::Bc2RgbaUnorm => F::BC2_UNORM_BLOCK,
        T::Bc2RgbaUnormSrgb => F::BC2_SRGB_BLOCK,
        T::Bc3RgbaUnorm => F::BC3_UNORM_BLOCK,
        T::Bc3RgbaUnormSrgb => F::BC3_SRGB_BLOCK,
        T::Bc4RUnorm => F::BC4_UNORM_BLOCK,
        T::Bc4RSnorm => F::BC4_SNORM_BLOCK,
        T::Bc5RgUnorm => F::BC5_UNORM_BLOCK,
        T::Bc5RgSnorm => F::BC5_SNORM_BLOCK,
        T::Bc6hRgbUfloat => F::BC6H_UFLOAT_BLOCK,
        T::Bc6hRgbFloat => F::BC6H_SFLOAT_BLOCK,
        T::Bc7RgbaUnorm => F::BC7_UNORM_BLOCK,
        T::Bc7RgbaUnormSrgb => F::BC7_SRGB_BLOCK,
        T::Etc2Rgb8Unorm => F::ETC2_R8G8B8_UNORM_BLOCK,
        T::Etc2Rgb8UnormSrgb => F::ETC2_R8G8B8_SRGB_BLOCK,
        T::Etc2Rgb8A1Unorm => F::ETC2_R8G8B8A1_UNORM_BLOCK,
        T::Etc2Rgb8A1UnormSrgb => F::ETC2_R8G8B8A1_SRGB_BLOCK,
        T::Etc2Rgba8Unorm => F::ETC2_R8G8B8A8_UNORM_BLOCK,
        T::Etc2Rgba8UnormSrgb => F::ETC2_R8G8B8A8_SRGB_BLOCK,
        T::EacR11Unorm => F::EAC_R11_UNORM_BLOCK,
        T::EacR11Snorm => F::EAC_R11_SNORM_BLOCK,
        T::EacRg11Unorm => F::EAC_R11G11_UNORM_BLOCK,
        T::EacRg11Snorm => F::EAC_R11G11_SNORM_BLOCK,
        T::Astc { block, channel } => astc(block, channel),
        T::NV12 | T::P010 => return None,
    })
}

fn astc(block: AstcBlock, channel: AstcChannel) -> vk::Format {
    use vk::Format as F;
    use AstcBlock as B;
    let (unorm, srgb, hdr) = match block {
        B::B4x4 => (
            F::ASTC_4X4_UNORM_BLOCK,
            F::ASTC_4X4_SRGB_BLOCK,
            F::ASTC_4X4_SFLOAT_BLOCK,
        ),
        B::B5x4 => (
            F::ASTC_5X4_UNORM_BLOCK,
            F::ASTC_5X4_SRGB_BLOCK,
            F::ASTC_5X4_SFLOAT_BLOCK,
        ),
        B::B5x5 => (
            F::ASTC_5X5_UNORM_BLOCK,
            F::ASTC_5X5_SRGB_BLOCK,
            F::ASTC_5X5_SFLOAT_BLOCK,
        ),
        B::B6x5 => (
            F::ASTC_6X5_UNORM_BLOCK,
            F::ASTC_6X5_SRGB_BLOCK,
            F::ASTC_6X5_SFLOAT_BLOCK,
        ),
        B::B6x6 => (
            F::ASTC_6X6_UNORM_BLOCK,
            F::ASTC_6X6_SRGB_BLOCK,
            F::ASTC_6X6_SFLOAT_BLOCK,
        ),
        B::B8x5 => (
            F::ASTC_8X5_UNORM_BLOCK,
            F::ASTC_8X5_SRGB_BLOCK,
            F::ASTC_8X5_SFLOAT_BLOCK,
        ),
        B::B8x6 => (
            F::ASTC_8X6_UNORM_BLOCK,
            F::ASTC_8X6_SRGB_BLOCK,
            F::ASTC_8X6_SFLOAT_BLOCK,
        ),
        B::B8x8 => (
            F::ASTC_8X8_UNORM_BLOCK,
            F::ASTC_8X8_SRGB_BLOCK,
            F::ASTC_8X8_SFLOAT_BLOCK,
        ),
        B::B10x5 => (
            F::ASTC_10X5_UNORM_BLOCK,
            F::ASTC_10X5_SRGB_BLOCK,
            F::ASTC_10X5_SFLOAT_BLOCK,
        ),
        B::B10x6 => (
            F::ASTC_10X6_UNORM_BLOCK,
            F::ASTC_10X6_SRGB_BLOCK,
            F::ASTC_10X6_SFLOAT_BLOCK,
        ),
        B::B10x8 => (
            F::ASTC_10X8_UNORM_BLOCK,
            F::ASTC_10X8_SRGB_BLOCK,
            F::ASTC_10X8_SFLOAT_BLOCK,
        ),
        B::B10x10 => (
            F::ASTC_10X10_UNORM_BLOCK,
            F::ASTC_10X10_SRGB_BLOCK,
            F::ASTC_10X10_SFLOAT_BLOCK,
        ),
        B::B12x10 => (
            F::ASTC_12X10_UNORM_BLOCK,
            F::ASTC_12X10_SRGB_BLOCK,
            F::ASTC_12X10_SFLOAT_BLOCK,
        ),
        B::B12x12 => (
            F::ASTC_12X12_UNORM_BLOCK,
            F::ASTC_12X12_SRGB_BLOCK,
            F::ASTC_12X12_SFLOAT_BLOCK,
        ),
    };
    match channel {
        AstcChannel::Unorm => unorm,
        AstcChannel::UnormSrgb => srgb,
        AstcChannel::Hdr => hdr,
    }
}

/// The formats a device gives WebGPU's "24plus" depth formats, chosen once by its adapter. Vulkan
/// promises a depth-stencil target in only one of D32_SFLOAT_S8_UINT and D24_UNORM_S8_UINT, and
/// in only one of D32_SFLOAT and X8_D24_UNORM_PACK32 (D24 is missing on AMD, D32 with stencil on
/// some phones and emulators): 32-bit where the device draws into it, as on Metal, else 24-bit.
/// WebGPU never copies the depth of either, so which it is shows only in precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthFormats {
    pub depth24plus: vk::Format,
    pub depth24plus_stencil8: vk::Format,
}

impl DepthFormats {
    pub const PREFERRED: Self = Self {
        depth24plus: vk::Format::D32_SFLOAT,
        depth24plus_stencil8: vk::Format::D32_SFLOAT_S8_UINT,
    };

    /// The device's format for `format`.
    pub fn format(self, format: TextureFormat) -> vk::Format {
        self.try_format(format)
            .unwrap_or_else(|| panic!("gpu: no Vulkan format for {format:?}"))
    }

    /// The device's format for `format`, if Vulkan has one (`try_format`).
    pub fn try_format(self, format: TextureFormat) -> Option<vk::Format> {
        match format {
            TextureFormat::Depth24Plus => Some(self.depth24plus),
            TextureFormat::Depth24PlusStencil8 => Some(self.depth24plus_stencil8),
            _ => try_format(format),
        }
    }
}

/// A depth or stencil format, with or without the other: an attachment of it is a depth target.
/// (Only D16 and D32 were here: Depth24PlusStencil8 and Depth32FloatStencil8, which are
/// D32_SFLOAT_S8_UINT, were described to Vulkan as colour attachments, and the validation
/// layer said VUID-VkAttachmentDescription-format-03281 and 03283.)
pub fn is_depth(format: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        format,
        F::D16_UNORM
            | F::X8_D24_UNORM_PACK32
            | F::D32_SFLOAT
            | F::S8_UINT
            | F::D16_UNORM_S8_UINT
            | F::D24_UNORM_S8_UINT
            | F::D32_SFLOAT_S8_UINT
    )
}

/// The aspects of a view of all of an image of `format`.
pub fn aspects(format: vk::Format) -> vk::ImageAspectFlags {
    use vk::{Format as F, ImageAspectFlags as A};
    match format {
        F::S8_UINT => A::STENCIL,
        F::D16_UNORM_S8_UINT | F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT => {
            A::DEPTH | A::STENCIL
        }
        format if is_depth(format) => A::DEPTH,
        _ => A::COLOR,
    }
}

pub fn samples(count: u32) -> vk::SampleCountFlags {
    vk::SampleCountFlags::from_raw(count)
}

pub fn stencil_operation(operation: crate::gpu::StencilOperation) -> vk::StencilOp {
    use crate::gpu::StencilOperation as S;
    match operation {
        S::Keep => vk::StencilOp::KEEP,
        S::Zero => vk::StencilOp::ZERO,
        S::Replace => vk::StencilOp::REPLACE,
        S::Invert => vk::StencilOp::INVERT,
        S::IncrementClamp => vk::StencilOp::INCREMENT_AND_CLAMP,
        S::DecrementClamp => vk::StencilOp::DECREMENT_AND_CLAMP,
        S::IncrementWrap => vk::StencilOp::INCREMENT_AND_WRAP,
        S::DecrementWrap => vk::StencilOp::DECREMENT_AND_WRAP,
    }
}

pub fn compare(function: crate::gpu::CompareFunction) -> vk::CompareOp {
    use crate::gpu::CompareFunction as C;
    match function {
        C::Never => vk::CompareOp::NEVER,
        C::Less => vk::CompareOp::LESS,
        C::LessEqual => vk::CompareOp::LESS_OR_EQUAL,
        C::Equal => vk::CompareOp::EQUAL,
        C::GreaterEqual => vk::CompareOp::GREATER_OR_EQUAL,
        C::Greater => vk::CompareOp::GREATER,
        C::NotEqual => vk::CompareOp::NOT_EQUAL,
        C::Always => vk::CompareOp::ALWAYS,
    }
}

pub fn blend_factor(factor: crate::gpu::BlendFactor) -> vk::BlendFactor {
    use crate::gpu::BlendFactor as B;
    use vk::BlendFactor as V;
    match factor {
        B::Zero => V::ZERO,
        B::One => V::ONE,
        B::Src => V::SRC_COLOR,
        B::OneMinusSrc => V::ONE_MINUS_SRC_COLOR,
        B::SrcAlpha => V::SRC_ALPHA,
        B::OneMinusSrcAlpha => V::ONE_MINUS_SRC_ALPHA,
        B::Dst => V::DST_COLOR,
        B::OneMinusDst => V::ONE_MINUS_DST_COLOR,
        B::DstAlpha => V::DST_ALPHA,
        B::OneMinusDstAlpha => V::ONE_MINUS_DST_ALPHA,
        B::SrcAlphaSaturated => V::SRC_ALPHA_SATURATE,
        B::Constant => V::CONSTANT_COLOR,
        B::OneMinusConstant => V::ONE_MINUS_CONSTANT_COLOR,
        B::Src1 => V::SRC1_COLOR,
        B::OneMinusSrc1 => V::ONE_MINUS_SRC1_COLOR,
        B::Src1Alpha => V::SRC1_ALPHA,
        B::OneMinusSrc1Alpha => V::ONE_MINUS_SRC1_ALPHA,
    }
}

pub fn blend_operation(operation: crate::gpu::BlendOperation) -> vk::BlendOp {
    use crate::gpu::BlendOperation as B;
    match operation {
        B::Add => vk::BlendOp::ADD,
        B::Subtract => vk::BlendOp::SUBTRACT,
        B::ReverseSubtract => vk::BlendOp::REVERSE_SUBTRACT,
        B::Min => vk::BlendOp::MIN,
        B::Max => vk::BlendOp::MAX,
    }
}

pub fn topology(topology: crate::gpu::PrimitiveTopology) -> vk::PrimitiveTopology {
    use crate::gpu::PrimitiveTopology as T;
    match topology {
        T::PointList => vk::PrimitiveTopology::POINT_LIST,
        T::LineList => vk::PrimitiveTopology::LINE_LIST,
        T::LineStrip => vk::PrimitiveTopology::LINE_STRIP,
        T::TriangleList => vk::PrimitiveTopology::TRIANGLE_LIST,
        T::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
    }
}

pub fn stages(stages: crate::gpu::ShaderStages) -> vk::ShaderStageFlags {
    let mut flags = vk::ShaderStageFlags::empty();
    if stages.contains(crate::gpu::ShaderStages::VERTEX) {
        flags |= vk::ShaderStageFlags::VERTEX;
    }
    if stages.contains(crate::gpu::ShaderStages::FRAGMENT) {
        flags |= vk::ShaderStageFlags::FRAGMENT;
    }
    if stages.contains(crate::gpu::ShaderStages::COMPUTE) {
        flags |= vk::ShaderStageFlags::COMPUTE;
    }
    flags
}

/// The descriptor type of a binding, as wgpu-hal picks it.
pub fn descriptor_type(ty: &crate::gpu::BindingType) -> vk::DescriptorType {
    use crate::gpu::{BindingType as B, BufferBindingType as U};
    match *ty {
        B::Buffer {
            ty,
            has_dynamic_offset,
            ..
        } => match (ty, has_dynamic_offset) {
            (U::Uniform, false) => vk::DescriptorType::UNIFORM_BUFFER,
            (U::Uniform, true) => vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
            (U::Storage { .. }, false) => vk::DescriptorType::STORAGE_BUFFER,
            (U::Storage { .. }, true) => vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
        },
        B::Sampler(_) => vk::DescriptorType::SAMPLER,
        B::Texture { .. } => vk::DescriptorType::SAMPLED_IMAGE,
        B::StorageTexture { .. } => vk::DescriptorType::STORAGE_IMAGE,
        B::AccelerationStructure { .. } => vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
        B::ExternalTexture => panic!("gpu: no external textures on Vulkan"),
    }
}

/// Vertex formats the engine's pipelines use.
pub fn vertex_format(format: crate::gpu::VertexFormat) -> vk::Format {
    use crate::gpu::VertexFormat as V;
    use vk::Format as F;
    match format {
        V::Float32 => F::R32_SFLOAT,
        V::Float32x2 => F::R32G32_SFLOAT,
        V::Float32x3 => F::R32G32B32_SFLOAT,
        V::Float32x4 => F::R32G32B32A32_SFLOAT,
        V::Uint32 => F::R32_UINT,
        V::Uint32x2 => F::R32G32_UINT,
        V::Uint32x3 => F::R32G32B32_UINT,
        V::Uint32x4 => F::R32G32B32A32_UINT,
        V::Sint32 => F::R32_SINT,
        V::Sint32x2 => F::R32G32_SINT,
        V::Sint32x4 => F::R32G32B32A32_SINT,
        V::Uint16x2 => F::R16G16_UINT,
        V::Uint16x4 => F::R16G16B16A16_UINT,
        V::Unorm16x2 => F::R16G16_UNORM,
        V::Unorm16x4 => F::R16G16B16A16_UNORM,
        V::Snorm16x2 => F::R16G16_SNORM,
        V::Snorm16x4 => F::R16G16B16A16_SNORM,
        V::Float16x2 => F::R16G16_SFLOAT,
        V::Float16x4 => F::R16G16B16A16_SFLOAT,
        V::Uint8x4 => F::R8G8B8A8_UINT,
        V::Unorm8x4 => F::R8G8B8A8_UNORM,
        V::Snorm8x4 => F::R8G8B8A8_SNORM,
        V::Unorm10_10_10_2 => F::A2B10G10R10_UNORM_PACK32,
        other => panic!("gpu: no Vulkan format for the vertex format {other:?}"),
    }
}
