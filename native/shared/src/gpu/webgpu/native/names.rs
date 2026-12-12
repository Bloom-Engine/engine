//! A name of the WebGPU specification as its index in the lists of `js/bloom_gpu.js`. The two
//! files must agree; `tests::lists_agree` reads the JavaScript file and compares.

use super::{
    AddressMode, AstcBlock, AstcChannel, BlendFactor, BlendOperation, CompareFunction, Face,
    FilterMode, FrontFace, IndexFormat, MipmapFilterMode, PrimitiveTopology, StorageTextureAccess,
    TextureAspect, TextureDimension, TextureFormat, TextureSampleType, TextureViewDimension,
    VertexFormat, VertexStepMode,
};

/// The formats in the order of the JavaScript list.
pub const FORMATS: [TextureFormat; 67] = {
    use TextureFormat::*;
    [
        R8Unorm,
        R8Snorm,
        R8Uint,
        R8Sint,
        R16Uint,
        R16Sint,
        R16Float,
        Rg8Unorm,
        Rg8Snorm,
        Rg8Uint,
        Rg8Sint,
        R32Uint,
        R32Sint,
        R32Float,
        Rg16Uint,
        Rg16Sint,
        Rg16Float,
        Rgba8Unorm,
        Rgba8UnormSrgb,
        Rgba8Snorm,
        Rgba8Uint,
        Rgba8Sint,
        Bgra8Unorm,
        Bgra8UnormSrgb,
        Rgb9e5Ufloat,
        Rgb10a2Uint,
        Rgb10a2Unorm,
        Rg11b10Ufloat,
        Rg32Uint,
        Rg32Sint,
        Rg32Float,
        Rgba16Uint,
        Rgba16Sint,
        Rgba16Float,
        Rgba32Uint,
        Rgba32Sint,
        Rgba32Float,
        Stencil8,
        Depth16Unorm,
        Depth24Plus,
        Depth24PlusStencil8,
        Depth32Float,
        Depth32FloatStencil8,
        Bc1RgbaUnorm,
        Bc1RgbaUnormSrgb,
        Bc2RgbaUnorm,
        Bc2RgbaUnormSrgb,
        Bc3RgbaUnorm,
        Bc3RgbaUnormSrgb,
        Bc4RUnorm,
        Bc4RSnorm,
        Bc5RgUnorm,
        Bc5RgSnorm,
        Bc6hRgbUfloat,
        Bc6hRgbFloat,
        Bc7RgbaUnorm,
        Bc7RgbaUnormSrgb,
        Etc2Rgb8Unorm,
        Etc2Rgb8UnormSrgb,
        Etc2Rgb8A1Unorm,
        Etc2Rgb8A1UnormSrgb,
        Etc2Rgba8Unorm,
        Etc2Rgba8UnormSrgb,
        EacR11Unorm,
        EacR11Snorm,
        EacRg11Unorm,
        EacRg11Snorm,
    ]
};

/// The ASTC blocks in the order of the JavaScript list, which has each as unorm, then sRGB.
const ASTC: [AstcBlock; 14] = {
    use AstcBlock::*;
    [
        B4x4, B5x4, B5x5, B6x5, B6x6, B8x5, B8x6, B8x8, B10x5, B10x6, B10x8, B10x10, B12x10, B12x12,
    ]
};

/// A format the browser has. One it lacks (16-bit normalised, the video formats, HDR ASTC) is a
/// fault of the caller: the adapter's features do not offer them.
pub fn format(format: TextureFormat) -> u32 {
    if let TextureFormat::Astc { block, channel } = format {
        let at = ASTC
            .iter()
            .position(|b| *b == block)
            .expect("an ASTC block");
        let srgb = match channel {
            AstcChannel::Unorm => 0,
            AstcChannel::UnormSrgb => 1,
            AstcChannel::Hdr => panic!("gpu: the browser has no HDR ASTC"),
        };
        return (FORMATS.len() + at * 2 + srgb) as u32;
    }
    match FORMATS.iter().position(|f| *f == format) {
        Some(at) => at as u32,
        None => panic!("gpu: the browser has no texture format {format:?}"),
    }
}

pub fn texture_dimension(dimension: TextureDimension) -> u32 {
    match dimension {
        TextureDimension::D1 => 0,
        TextureDimension::D2 => 1,
        TextureDimension::D3 => 2,
    }
}

pub fn view_dimension(dimension: TextureViewDimension) -> u32 {
    match dimension {
        TextureViewDimension::D1 => 0,
        TextureViewDimension::D2 => 1,
        TextureViewDimension::D2Array => 2,
        TextureViewDimension::Cube => 3,
        TextureViewDimension::CubeArray => 4,
        TextureViewDimension::D3 => 5,
    }
}

pub fn aspect(aspect: TextureAspect) -> u32 {
    match aspect {
        TextureAspect::All => 0,
        TextureAspect::StencilOnly => 1,
        TextureAspect::DepthOnly => 2,
        other => panic!("gpu: the browser has no texture aspect {other:?}"),
    }
}

pub fn address(mode: AddressMode) -> u32 {
    match mode {
        AddressMode::ClampToEdge => 0,
        AddressMode::Repeat => 1,
        AddressMode::MirrorRepeat => 2,
        other => panic!("gpu: the browser has no address mode {other:?}"),
    }
}

pub fn filter(mode: FilterMode) -> u32 {
    match mode {
        FilterMode::Nearest => 0,
        FilterMode::Linear => 1,
    }
}

pub fn mipmap_filter(mode: MipmapFilterMode) -> u32 {
    match mode {
        MipmapFilterMode::Nearest => 0,
        MipmapFilterMode::Linear => 1,
    }
}

/// 0 is "none"; the functions are 1 to 8.
pub fn compare(function: Option<CompareFunction>) -> u32 {
    match function {
        None => 0,
        Some(CompareFunction::Never) => 1,
        Some(CompareFunction::Less) => 2,
        Some(CompareFunction::Equal) => 3,
        Some(CompareFunction::LessEqual) => 4,
        Some(CompareFunction::Greater) => 5,
        Some(CompareFunction::NotEqual) => 6,
        Some(CompareFunction::GreaterEqual) => 7,
        Some(CompareFunction::Always) => 8,
    }
}

pub fn topology(topology: PrimitiveTopology) -> u32 {
    match topology {
        PrimitiveTopology::PointList => 0,
        PrimitiveTopology::LineList => 1,
        PrimitiveTopology::LineStrip => 2,
        PrimitiveTopology::TriangleList => 3,
        PrimitiveTopology::TriangleStrip => 4,
    }
}

pub fn front_face(face: FrontFace) -> u32 {
    match face {
        FrontFace::Ccw => 0,
        FrontFace::Cw => 1,
    }
}

pub fn cull(face: Option<Face>) -> u32 {
    match face {
        None => 0,
        Some(Face::Front) => 1,
        Some(Face::Back) => 2,
    }
}

pub fn index_format(format: IndexFormat) -> u32 {
    match format {
        IndexFormat::Uint16 => 0,
        IndexFormat::Uint32 => 1,
    }
}

pub fn step_mode(mode: VertexStepMode) -> u32 {
    match mode {
        VertexStepMode::Vertex => 0,
        VertexStepMode::Instance => 1,
    }
}

/// The vertex formats in the order of the JavaScript list.
pub const VERTEX_FORMATS: [VertexFormat; 41] = {
    use VertexFormat::*;
    [
        Uint8,
        Uint8x2,
        Uint8x4,
        Sint8,
        Sint8x2,
        Sint8x4,
        Unorm8,
        Unorm8x2,
        Unorm8x4,
        Snorm8,
        Snorm8x2,
        Snorm8x4,
        Uint16,
        Uint16x2,
        Uint16x4,
        Sint16,
        Sint16x2,
        Sint16x4,
        Unorm16,
        Unorm16x2,
        Unorm16x4,
        Snorm16,
        Snorm16x2,
        Snorm16x4,
        Float16,
        Float16x2,
        Float16x4,
        Float32,
        Float32x2,
        Float32x3,
        Float32x4,
        Uint32,
        Uint32x2,
        Uint32x3,
        Uint32x4,
        Sint32,
        Sint32x2,
        Sint32x3,
        Sint32x4,
        Unorm10_10_10_2,
        Unorm8x4Bgra,
    ]
};

pub fn vertex_format(format: VertexFormat) -> u32 {
    match VERTEX_FORMATS.iter().position(|f| *f == format) {
        Some(at) => at as u32,
        None => panic!("gpu: the browser has no vertex format {format:?}"),
    }
}

pub fn blend_factor(factor: BlendFactor) -> u32 {
    use BlendFactor::*;
    match factor {
        Zero => 0,
        One => 1,
        Src => 2,
        OneMinusSrc => 3,
        SrcAlpha => 4,
        OneMinusSrcAlpha => 5,
        Dst => 6,
        OneMinusDst => 7,
        DstAlpha => 8,
        OneMinusDstAlpha => 9,
        SrcAlphaSaturated => 10,
        Constant => 11,
        OneMinusConstant => 12,
        Src1 => 13,
        OneMinusSrc1 => 14,
        Src1Alpha => 15,
        OneMinusSrc1Alpha => 16,
    }
}

pub fn blend_operation(operation: BlendOperation) -> u32 {
    match operation {
        BlendOperation::Add => 0,
        BlendOperation::Subtract => 1,
        BlendOperation::ReverseSubtract => 2,
        BlendOperation::Min => 3,
        BlendOperation::Max => 4,
    }
}

pub fn stencil_operation(operation: super::borrowed::StencilOperation) -> u32 {
    use super::borrowed::StencilOperation::*;
    match operation {
        Keep => 0,
        Zero => 1,
        Replace => 2,
        Invert => 3,
        IncrementClamp => 4,
        DecrementClamp => 5,
        IncrementWrap => 6,
        DecrementWrap => 7,
    }
}

pub fn sample_type(sample: TextureSampleType) -> u32 {
    match sample {
        TextureSampleType::Float { filterable: true } => 0,
        TextureSampleType::Float { filterable: false } => 1,
        TextureSampleType::Depth => 2,
        TextureSampleType::Sint => 3,
        TextureSampleType::Uint => 4,
    }
}

pub fn storage_access(access: StorageTextureAccess) -> u32 {
    match access {
        StorageTextureAccess::WriteOnly => 0,
        StorageTextureAccess::ReadOnly => 1,
        StorageTextureAccess::ReadWrite => 2,
        other => panic!("gpu: the browser has no storage access {other:?}"),
    }
}
