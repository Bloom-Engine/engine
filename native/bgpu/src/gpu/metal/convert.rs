//! wgpu's values in Metal's words.

use crate::gpu::{
    AstcBlock, AstcChannel, BlendFactor, BlendOperation, ColorWrites, CompareFunction,
    TextureFormat, TextureViewDimension,
};
use crate::gpu::{Face, FrontFace, PrimitiveTopology, VertexFormat};
use objc2_metal::*;

pub fn format(format: TextureFormat) -> MTLPixelFormat {
    use MTLPixelFormat as M;
    use TextureFormat as T;
    match format {
        T::R8Unorm => M::R8Unorm,
        T::Rg8Unorm => M::RG8Unorm,
        T::R16Float => M::R16Float,
        T::Rg16Float => M::RG16Float,
        T::Rgba16Float => M::RGBA16Float,
        T::R32Uint => M::R32Uint,
        T::R32Float => M::R32Float,
        T::Rg32Uint => M::RG32Uint,
        T::Rg32Float => M::RG32Float,
        T::Rgba32Float => M::RGBA32Float,
        T::Rgba8Unorm => M::RGBA8Unorm,
        T::Rgba8UnormSrgb => M::RGBA8Unorm_sRGB,
        T::Rgba8Uint => M::RGBA8Uint,
        T::Bgra8Unorm => M::BGRA8Unorm,
        T::Bgra8UnormSrgb => M::BGRA8Unorm_sRGB,
        T::Rgb10a2Unorm => M::RGB10A2Unorm,
        T::Rg11b10Ufloat => M::RG11B10Float,
        T::Depth16Unorm => M::Depth16Unorm,
        T::Depth32Float => M::Depth32Float,
        // "24plus" is a least: Apple silicon has no 24-bit depth with stencil (wgpu does the same).
        T::Depth24Plus => M::Depth32Float,
        T::Depth24PlusStencil8 | T::Depth32FloatStencil8 => M::Depth32Float_Stencil8,
        T::Stencil8 => M::Stencil8,
        T::Bc7RgbaUnorm => M::BC7_RGBAUnorm,
        T::Bc7RgbaUnormSrgb => M::BC7_RGBAUnorm_sRGB,
        T::Astc { block, channel } => astc(block, channel),
        other => panic!("gpu: no Metal format for {other:?}"),
    }
}

fn astc(block: AstcBlock, channel: AstcChannel) -> MTLPixelFormat {
    use AstcBlock as B;
    use MTLPixelFormat as M;
    let (plain, srgb) = match block {
        B::B4x4 => (M::ASTC_4x4_LDR, M::ASTC_4x4_sRGB),
        B::B5x5 => (M::ASTC_5x5_LDR, M::ASTC_5x5_sRGB),
        B::B6x6 => (M::ASTC_6x6_LDR, M::ASTC_6x6_sRGB),
        B::B8x8 => (M::ASTC_8x8_LDR, M::ASTC_8x8_sRGB),
        B::B10x10 => (M::ASTC_10x10_LDR, M::ASTC_10x10_sRGB),
        B::B12x12 => (M::ASTC_12x12_LDR, M::ASTC_12x12_sRGB),
        other => panic!("gpu: no Metal format for ASTC {other:?}"),
    };
    match channel {
        AstcChannel::Unorm => plain,
        AstcChannel::UnormSrgb => srgb,
        AstcChannel::Hdr => panic!("gpu: no HDR ASTC yet"),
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
