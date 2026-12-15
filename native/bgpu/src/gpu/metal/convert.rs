//! wgpu's values in Metal's words.

use crate::gpu::{
    AstcBlock, AstcChannel, BlendFactor, BlendOperation, ColorWrites, CompareFunction,
    TextureFormat, TextureViewDimension,
};
use crate::gpu::{Face, FrontFace, PrimitiveTopology, VertexFormat};
use objc2_metal::*;

pub fn format(format: TextureFormat) -> MTLPixelFormat {
    try_format(format).unwrap_or_else(|| panic!("gpu: no Metal format for {format:?}"))
}

/// Metal's format for `format`, if it has one: all of WebGPU's but `R64Uint`, `NV12` and `P010`.
/// Whether the GPU can use it is the adapter's to say (its features).
pub fn try_format(format: TextureFormat) -> Option<MTLPixelFormat> {
    use MTLPixelFormat as M;
    use TextureFormat as T;
    Some(match format {
        T::R8Unorm => M::R8Unorm,
        T::R8Snorm => M::R8Snorm,
        T::R8Uint => M::R8Uint,
        T::R8Sint => M::R8Sint,
        T::R16Uint => M::R16Uint,
        T::R16Sint => M::R16Sint,
        T::R16Unorm => M::R16Unorm,
        T::R16Snorm => M::R16Snorm,
        T::R16Float => M::R16Float,
        T::Rg8Unorm => M::RG8Unorm,
        T::Rg8Snorm => M::RG8Snorm,
        T::Rg8Uint => M::RG8Uint,
        T::Rg8Sint => M::RG8Sint,
        T::R32Uint => M::R32Uint,
        T::R32Sint => M::R32Sint,
        T::R32Float => M::R32Float,
        T::Rg16Uint => M::RG16Uint,
        T::Rg16Sint => M::RG16Sint,
        T::Rg16Unorm => M::RG16Unorm,
        T::Rg16Snorm => M::RG16Snorm,
        T::Rg16Float => M::RG16Float,
        T::Rgba8Unorm => M::RGBA8Unorm,
        T::Rgba8UnormSrgb => M::RGBA8Unorm_sRGB,
        T::Rgba8Snorm => M::RGBA8Snorm,
        T::Rgba8Uint => M::RGBA8Uint,
        T::Rgba8Sint => M::RGBA8Sint,
        T::Bgra8Unorm => M::BGRA8Unorm,
        T::Bgra8UnormSrgb => M::BGRA8Unorm_sRGB,
        T::Rgb9e5Ufloat => M::RGB9E5Float,
        T::Rgb10a2Uint => M::RGB10A2Uint,
        T::Rgb10a2Unorm => M::RGB10A2Unorm,
        T::Rg11b10Ufloat => M::RG11B10Float,
        T::Rg32Uint => M::RG32Uint,
        T::Rg32Sint => M::RG32Sint,
        T::Rg32Float => M::RG32Float,
        T::Rgba16Uint => M::RGBA16Uint,
        T::Rgba16Sint => M::RGBA16Sint,
        T::Rgba16Unorm => M::RGBA16Unorm,
        T::Rgba16Snorm => M::RGBA16Snorm,
        T::Rgba16Float => M::RGBA16Float,
        T::Rgba32Uint => M::RGBA32Uint,
        T::Rgba32Sint => M::RGBA32Sint,
        T::Rgba32Float => M::RGBA32Float,
        T::Depth16Unorm => M::Depth16Unorm,
        T::Depth32Float => M::Depth32Float,
        // "24plus" is a least: Apple silicon has no 24-bit depth with stencil (wgpu does the same).
        T::Depth24Plus => M::Depth32Float,
        T::Depth24PlusStencil8 | T::Depth32FloatStencil8 => M::Depth32Float_Stencil8,
        T::Stencil8 => M::Stencil8,
        T::Bc1RgbaUnorm => M::BC1_RGBA,
        T::Bc1RgbaUnormSrgb => M::BC1_RGBA_sRGB,
        T::Bc2RgbaUnorm => M::BC2_RGBA,
        T::Bc2RgbaUnormSrgb => M::BC2_RGBA_sRGB,
        T::Bc3RgbaUnorm => M::BC3_RGBA,
        T::Bc3RgbaUnormSrgb => M::BC3_RGBA_sRGB,
        T::Bc4RUnorm => M::BC4_RUnorm,
        T::Bc4RSnorm => M::BC4_RSnorm,
        T::Bc5RgUnorm => M::BC5_RGUnorm,
        T::Bc5RgSnorm => M::BC5_RGSnorm,
        T::Bc6hRgbUfloat => M::BC6H_RGBUfloat,
        T::Bc6hRgbFloat => M::BC6H_RGBFloat,
        T::Bc7RgbaUnorm => M::BC7_RGBAUnorm,
        T::Bc7RgbaUnormSrgb => M::BC7_RGBAUnorm_sRGB,
        T::Etc2Rgb8Unorm => M::ETC2_RGB8,
        T::Etc2Rgb8UnormSrgb => M::ETC2_RGB8_sRGB,
        T::Etc2Rgb8A1Unorm => M::ETC2_RGB8A1,
        T::Etc2Rgb8A1UnormSrgb => M::ETC2_RGB8A1_sRGB,
        T::Etc2Rgba8Unorm => M::EAC_RGBA8,
        T::Etc2Rgba8UnormSrgb => M::EAC_RGBA8_sRGB,
        T::EacR11Unorm => M::EAC_R11Unorm,
        T::EacR11Snorm => M::EAC_R11Snorm,
        T::EacRg11Unorm => M::EAC_RG11Unorm,
        T::EacRg11Snorm => M::EAC_RG11Snorm,
        T::Astc { block, channel } => astc(block, channel),
        T::R64Uint | T::NV12 | T::P010 => return None,
    })
}

fn astc(block: AstcBlock, channel: AstcChannel) -> MTLPixelFormat {
    use AstcBlock as B;
    use MTLPixelFormat as M;
    let (plain, srgb, hdr) = match block {
        B::B4x4 => (M::ASTC_4x4_LDR, M::ASTC_4x4_sRGB, M::ASTC_4x4_HDR),
        B::B5x4 => (M::ASTC_5x4_LDR, M::ASTC_5x4_sRGB, M::ASTC_5x4_HDR),
        B::B5x5 => (M::ASTC_5x5_LDR, M::ASTC_5x5_sRGB, M::ASTC_5x5_HDR),
        B::B6x5 => (M::ASTC_6x5_LDR, M::ASTC_6x5_sRGB, M::ASTC_6x5_HDR),
        B::B6x6 => (M::ASTC_6x6_LDR, M::ASTC_6x6_sRGB, M::ASTC_6x6_HDR),
        B::B8x5 => (M::ASTC_8x5_LDR, M::ASTC_8x5_sRGB, M::ASTC_8x5_HDR),
        B::B8x6 => (M::ASTC_8x6_LDR, M::ASTC_8x6_sRGB, M::ASTC_8x6_HDR),
        B::B8x8 => (M::ASTC_8x8_LDR, M::ASTC_8x8_sRGB, M::ASTC_8x8_HDR),
        B::B10x5 => (M::ASTC_10x5_LDR, M::ASTC_10x5_sRGB, M::ASTC_10x5_HDR),
        B::B10x6 => (M::ASTC_10x6_LDR, M::ASTC_10x6_sRGB, M::ASTC_10x6_HDR),
        B::B10x8 => (M::ASTC_10x8_LDR, M::ASTC_10x8_sRGB, M::ASTC_10x8_HDR),
        B::B10x10 => (M::ASTC_10x10_LDR, M::ASTC_10x10_sRGB, M::ASTC_10x10_HDR),
        B::B12x10 => (M::ASTC_12x10_LDR, M::ASTC_12x10_sRGB, M::ASTC_12x10_HDR),
        B::B12x12 => (M::ASTC_12x12_LDR, M::ASTC_12x12_sRGB, M::ASTC_12x12_HDR),
    };
    match channel {
        AstcChannel::Unorm => plain,
        AstcChannel::UnormSrgb => srgb,
        AstcChannel::Hdr => hdr,
    }
}

pub fn vertex_format(format: VertexFormat) -> MTLVertexFormat {
    use MTLVertexFormat as M;
    use VertexFormat as V;
    match format {
        V::Float32 => M::Float,
        V::Float32x2 => M::Float2,
        V::Float32x3 => M::Float3,
        V::Float32x4 => M::Float4,
        V::Uint32 => M::UInt,
        V::Uint32x4 => M::UInt4,
        V::Uint8x4 => M::UChar4,
        V::Unorm8x4 => M::UChar4Normalized,
        V::Uint16x4 => M::UShort4,
        other => panic!("gpu: no Metal vertex format for {other:?}"),
    }
}

pub fn texture_type(dimension: TextureViewDimension, multisampled: bool) -> MTLTextureType {
    match (dimension, multisampled) {
        (TextureViewDimension::D2, true) => MTLTextureType::Type2DMultisample,
        (TextureViewDimension::D1, _) => MTLTextureType::Type1D,
        (TextureViewDimension::D2, _) => MTLTextureType::Type2D,
        (TextureViewDimension::D2Array, _) => MTLTextureType::Type2DArray,
        (TextureViewDimension::Cube, _) => MTLTextureType::TypeCube,
        (TextureViewDimension::CubeArray, _) => MTLTextureType::TypeCubeArray,
        (TextureViewDimension::D3, _) => MTLTextureType::Type3D,
    }
}

pub fn stencil_operation(operation: crate::gpu::StencilOperation) -> MTLStencilOperation {
    use crate::gpu::StencilOperation as S;
    match operation {
        S::Keep => MTLStencilOperation::Keep,
        S::Zero => MTLStencilOperation::Zero,
        S::Replace => MTLStencilOperation::Replace,
        S::Invert => MTLStencilOperation::Invert,
        S::IncrementClamp => MTLStencilOperation::IncrementClamp,
        S::DecrementClamp => MTLStencilOperation::DecrementClamp,
        S::IncrementWrap => MTLStencilOperation::IncrementWrap,
        S::DecrementWrap => MTLStencilOperation::DecrementWrap,
    }
}

pub fn compare(function: CompareFunction) -> MTLCompareFunction {
    use MTLCompareFunction as M;
    match function {
        CompareFunction::Never => M::Never,
        CompareFunction::Less => M::Less,
        CompareFunction::Equal => M::Equal,
        CompareFunction::LessEqual => M::LessEqual,
        CompareFunction::Greater => M::Greater,
        CompareFunction::NotEqual => M::NotEqual,
        CompareFunction::GreaterEqual => M::GreaterEqual,
        CompareFunction::Always => M::Always,
    }
}

pub fn blend_operation(operation: BlendOperation) -> MTLBlendOperation {
    match operation {
        BlendOperation::Add => MTLBlendOperation::Add,
        BlendOperation::Subtract => MTLBlendOperation::Subtract,
        BlendOperation::ReverseSubtract => MTLBlendOperation::ReverseSubtract,
        BlendOperation::Min => MTLBlendOperation::Min,
        BlendOperation::Max => MTLBlendOperation::Max,
    }
}

pub fn blend_factor(factor: BlendFactor) -> MTLBlendFactor {
    use BlendFactor as B;
    use MTLBlendFactor as M;
    match factor {
        B::Zero => M::Zero,
        B::One => M::One,
        B::Src => M::SourceColor,
        B::OneMinusSrc => M::OneMinusSourceColor,
        B::SrcAlpha => M::SourceAlpha,
        B::OneMinusSrcAlpha => M::OneMinusSourceAlpha,
        B::Dst => M::DestinationColor,
        B::OneMinusDst => M::OneMinusDestinationColor,
        B::DstAlpha => M::DestinationAlpha,
        B::OneMinusDstAlpha => M::OneMinusDestinationAlpha,
        B::SrcAlphaSaturated => M::SourceAlphaSaturated,
        B::Constant => M::BlendColor,
        B::OneMinusConstant => M::OneMinusBlendColor,
        B::Src1 => M::Source1Color,
        B::OneMinusSrc1 => M::OneMinusSource1Color,
        B::Src1Alpha => M::Source1Alpha,
        B::OneMinusSrc1Alpha => M::OneMinusSource1Alpha,
        // No catch-all: a factor added to the vocabulary must be mapped here before this compiles
        // (the constant factors once fell through to a panic at pipeline creation).
    }
}

pub fn write_mask(mask: ColorWrites) -> MTLColorWriteMask {
    let mut out = MTLColorWriteMask::empty();
    for (ours, metal) in [
        (ColorWrites::RED, MTLColorWriteMask::Red),
        (ColorWrites::GREEN, MTLColorWriteMask::Green),
        (ColorWrites::BLUE, MTLColorWriteMask::Blue),
        (ColorWrites::ALPHA, MTLColorWriteMask::Alpha),
    ] {
        if mask.contains(ours) {
            out |= metal;
        }
    }
    out
}

pub fn primitive(topology: PrimitiveTopology) -> MTLPrimitiveType {
    match topology {
        PrimitiveTopology::PointList => MTLPrimitiveType::Point,
        PrimitiveTopology::LineList => MTLPrimitiveType::Line,
        PrimitiveTopology::LineStrip => MTLPrimitiveType::LineStrip,
        PrimitiveTopology::TriangleList => MTLPrimitiveType::Triangle,
        PrimitiveTopology::TriangleStrip => MTLPrimitiveType::TriangleStrip,
    }
}

pub fn cull(face: Option<Face>) -> MTLCullMode {
    match face {
        None => MTLCullMode::None,
        Some(Face::Front) => MTLCullMode::Front,
        Some(Face::Back) => MTLCullMode::Back,
    }
}

pub fn winding(face: FrontFace) -> MTLWinding {
    match face {
        FrontFace::Ccw => MTLWinding::CounterClockwise,
        FrontFace::Cw => MTLWinding::Clockwise,
    }
}
