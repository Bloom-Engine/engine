//! wgpu's plain data as Direct3D 12's: as wgpu's Direct3D 12 backend maps it (wgpu-hal
//! `auxil/dxgi/conv.rs`, `dx12/conv.rs`), so the two draw the same.

use crate::gpu::{
    BlendComponent, BlendFactor, BlendOperation, ColorTargetState, CompareFunction,
    DepthStencilState, StencilFaceState, StencilOperation, TextureFormat, VertexFormat,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

pub fn format(format: TextureFormat) -> DXGI_FORMAT {
    try_format(format).unwrap_or_else(|| panic!("gpu: no {format:?} on Direct3D 12"))
}

/// Direct3D 12's format for `format`, if it has one: all of WebGPU's but ETC2, EAC, ASTC, `NV12`
/// and `P010`, which no adapter here reports.
pub fn try_format(format: TextureFormat) -> Option<DXGI_FORMAT> {
    use TextureFormat as F;
    Some(match format {
        F::R8Unorm => DXGI_FORMAT_R8_UNORM,
        F::R8Snorm => DXGI_FORMAT_R8_SNORM,
        F::R8Uint => DXGI_FORMAT_R8_UINT,
        F::R8Sint => DXGI_FORMAT_R8_SINT,
        F::R16Uint => DXGI_FORMAT_R16_UINT,
        F::R16Sint => DXGI_FORMAT_R16_SINT,
        F::R16Unorm => DXGI_FORMAT_R16_UNORM,
        F::R16Snorm => DXGI_FORMAT_R16_SNORM,
        F::R16Float => DXGI_FORMAT_R16_FLOAT,
        F::Rg8Unorm => DXGI_FORMAT_R8G8_UNORM,
        F::Rg8Snorm => DXGI_FORMAT_R8G8_SNORM,
        F::Rg8Uint => DXGI_FORMAT_R8G8_UINT,
        F::Rg8Sint => DXGI_FORMAT_R8G8_SINT,
        F::Rg16Unorm => DXGI_FORMAT_R16G16_UNORM,
        F::Rg16Snorm => DXGI_FORMAT_R16G16_SNORM,
        F::R32Uint => DXGI_FORMAT_R32_UINT,
        F::R32Sint => DXGI_FORMAT_R32_SINT,
        F::R32Float => DXGI_FORMAT_R32_FLOAT,
        F::Rg16Uint => DXGI_FORMAT_R16G16_UINT,
        F::Rg16Sint => DXGI_FORMAT_R16G16_SINT,
        F::Rg16Float => DXGI_FORMAT_R16G16_FLOAT,
        F::Rgba8Unorm => DXGI_FORMAT_R8G8B8A8_UNORM,
        F::Rgba8UnormSrgb => DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        F::Bgra8UnormSrgb => DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
        F::Rgba8Snorm => DXGI_FORMAT_R8G8B8A8_SNORM,
        F::Bgra8Unorm => DXGI_FORMAT_B8G8R8A8_UNORM,
        F::Rgba8Uint => DXGI_FORMAT_R8G8B8A8_UINT,
        F::Rgba8Sint => DXGI_FORMAT_R8G8B8A8_SINT,
        F::Rgb9e5Ufloat => DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
        F::Rgb10a2Uint => DXGI_FORMAT_R10G10B10A2_UINT,
        F::Rgb10a2Unorm => DXGI_FORMAT_R10G10B10A2_UNORM,
        F::Rg11b10Ufloat => DXGI_FORMAT_R11G11B10_FLOAT,
        F::R64Uint => DXGI_FORMAT_R32G32_UINT,
        F::Rg32Uint => DXGI_FORMAT_R32G32_UINT,
        F::Rg32Sint => DXGI_FORMAT_R32G32_SINT,
        F::Rg32Float => DXGI_FORMAT_R32G32_FLOAT,
        F::Rgba16Uint => DXGI_FORMAT_R16G16B16A16_UINT,
        F::Rgba16Sint => DXGI_FORMAT_R16G16B16A16_SINT,
        F::Rgba16Unorm => DXGI_FORMAT_R16G16B16A16_UNORM,
        F::Rgba16Snorm => DXGI_FORMAT_R16G16B16A16_SNORM,
        F::Rgba16Float => DXGI_FORMAT_R16G16B16A16_FLOAT,
        F::Rgba32Uint => DXGI_FORMAT_R32G32B32A32_UINT,
        F::Rgba32Sint => DXGI_FORMAT_R32G32B32A32_SINT,
        F::Rgba32Float => DXGI_FORMAT_R32G32B32A32_FLOAT,
        F::Stencil8 => DXGI_FORMAT_D24_UNORM_S8_UINT,
        F::Depth16Unorm => DXGI_FORMAT_D16_UNORM,
        F::Depth24Plus => DXGI_FORMAT_D24_UNORM_S8_UINT,
        F::Depth24PlusStencil8 => DXGI_FORMAT_D24_UNORM_S8_UINT,
        F::Depth32Float => DXGI_FORMAT_D32_FLOAT,
        F::Depth32FloatStencil8 => DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        F::Bc1RgbaUnorm => DXGI_FORMAT_BC1_UNORM,
        F::Bc1RgbaUnormSrgb => DXGI_FORMAT_BC1_UNORM_SRGB,
        F::Bc2RgbaUnorm => DXGI_FORMAT_BC2_UNORM,
        F::Bc2RgbaUnormSrgb => DXGI_FORMAT_BC2_UNORM_SRGB,
        F::Bc3RgbaUnorm => DXGI_FORMAT_BC3_UNORM,
        F::Bc3RgbaUnormSrgb => DXGI_FORMAT_BC3_UNORM_SRGB,
        F::Bc4RUnorm => DXGI_FORMAT_BC4_UNORM,
        F::Bc4RSnorm => DXGI_FORMAT_BC4_SNORM,
        F::Bc5RgUnorm => DXGI_FORMAT_BC5_UNORM,
        F::Bc5RgSnorm => DXGI_FORMAT_BC5_SNORM,
        F::Bc6hRgbUfloat => DXGI_FORMAT_BC6H_UF16,
        F::Bc6hRgbFloat => DXGI_FORMAT_BC6H_SF16,
        F::Bc7RgbaUnorm => DXGI_FORMAT_BC7_UNORM,
        F::Bc7RgbaUnormSrgb => DXGI_FORMAT_BC7_UNORM_SRGB,
        F::Etc2Rgb8Unorm
        | F::Etc2Rgb8UnormSrgb
        | F::Etc2Rgb8A1Unorm
        | F::Etc2Rgb8A1UnormSrgb
        | F::Etc2Rgba8Unorm
        | F::Etc2Rgba8UnormSrgb
        | F::EacR11Unorm
        | F::EacR11Snorm
        | F::EacRg11Unorm
        | F::EacRg11Snorm
        | F::Astc { .. }
        | F::NV12
        | F::P010 => return None,
    })
}

/// The format of the resource: typeless where views of it differ in kind (a depth texture a
/// shader reads, a colour texture seen as sRGB and not).
pub fn resource_format(format: TextureFormat, shown: bool, cast: bool) -> DXGI_FORMAT {
    use TextureFormat as F;
    if format.is_depth_stencil_format() && shown {
        return match format {
            F::Depth16Unorm => DXGI_FORMAT_R16_TYPELESS,
            F::Depth32Float => DXGI_FORMAT_R32_TYPELESS,
            F::Depth32FloatStencil8 => DXGI_FORMAT_R32G8X24_TYPELESS,
            _ => DXGI_FORMAT_R24G8_TYPELESS,
        };
    }
    if cast {
        return match format {
            F::Rgba8Unorm | F::Rgba8UnormSrgb => DXGI_FORMAT_R8G8B8A8_TYPELESS,
            F::Bgra8Unorm | F::Bgra8UnormSrgb => DXGI_FORMAT_B8G8R8A8_TYPELESS,
            F::Bc1RgbaUnorm | F::Bc1RgbaUnormSrgb => DXGI_FORMAT_BC1_TYPELESS,
            F::Bc2RgbaUnorm | F::Bc2RgbaUnormSrgb => DXGI_FORMAT_BC2_TYPELESS,
            F::Bc3RgbaUnorm | F::Bc3RgbaUnormSrgb => DXGI_FORMAT_BC3_TYPELESS,
            F::Bc7RgbaUnorm | F::Bc7RgbaUnormSrgb => DXGI_FORMAT_BC7_TYPELESS,
            other => self::format(other),
        };
    }
    self::format(format)
}

/// The format a shader reads one aspect of a depth or stencil texture in.
pub fn shown_format(format: TextureFormat, stencil: bool) -> DXGI_FORMAT {
    use TextureFormat as F;
    match (format, stencil) {
        (F::Depth16Unorm, false) => DXGI_FORMAT_R16_UNORM,
        (F::Depth32Float, false) => DXGI_FORMAT_R32_FLOAT,
        (F::Depth32FloatStencil8, false) => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        (F::Depth24Plus | F::Depth24PlusStencil8, false) => DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        (F::Depth32FloatStencil8, true) => DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
        (F::Stencil8 | F::Depth24PlusStencil8, true) => DXGI_FORMAT_X24_TYPELESS_G8_UINT,
        (other, _) => self::format(other),
    }
}

/// The format of one aspect in a copy between a buffer and a texture.
pub fn copy_format(format: TextureFormat, stencil: bool) -> DXGI_FORMAT {
    use TextureFormat as F;
    match (format, stencil) {
        (F::Depth16Unorm, _) => DXGI_FORMAT_R16_UNORM,
        (F::Depth32Float | F::Depth32FloatStencil8, false) => DXGI_FORMAT_R32_FLOAT,
        (F::Stencil8 | F::Depth24PlusStencil8 | F::Depth32FloatStencil8, true) => {
            DXGI_FORMAT_R8_UINT
        }
        (other, _) => self::format(other),
    }
}

pub fn vertex_format(format: VertexFormat) -> DXGI_FORMAT {
    use VertexFormat as V;
    match format {
        V::Unorm8 => DXGI_FORMAT_R8_UNORM,
        V::Snorm8 => DXGI_FORMAT_R8_SNORM,
        V::Uint8 => DXGI_FORMAT_R8_UINT,
        V::Sint8 => DXGI_FORMAT_R8_SINT,
        V::Unorm8x2 => DXGI_FORMAT_R8G8_UNORM,
        V::Snorm8x2 => DXGI_FORMAT_R8G8_SNORM,
        V::Uint8x2 => DXGI_FORMAT_R8G8_UINT,
        V::Sint8x2 => DXGI_FORMAT_R8G8_SINT,
        V::Unorm8x4 => DXGI_FORMAT_R8G8B8A8_UNORM,
        V::Snorm8x4 => DXGI_FORMAT_R8G8B8A8_SNORM,
        V::Uint8x4 => DXGI_FORMAT_R8G8B8A8_UINT,
        V::Sint8x4 => DXGI_FORMAT_R8G8B8A8_SINT,
        V::Unorm16 => DXGI_FORMAT_R16_UNORM,
        V::Snorm16 => DXGI_FORMAT_R16_SNORM,
        V::Uint16 => DXGI_FORMAT_R16_UINT,
        V::Sint16 => DXGI_FORMAT_R16_SINT,
        V::Float16 => DXGI_FORMAT_R16_FLOAT,
        V::Unorm16x2 => DXGI_FORMAT_R16G16_UNORM,
        V::Snorm16x2 => DXGI_FORMAT_R16G16_SNORM,
        V::Uint16x2 => DXGI_FORMAT_R16G16_UINT,
        V::Sint16x2 => DXGI_FORMAT_R16G16_SINT,
        V::Float16x2 => DXGI_FORMAT_R16G16_FLOAT,
        V::Unorm16x4 => DXGI_FORMAT_R16G16B16A16_UNORM,
        V::Snorm16x4 => DXGI_FORMAT_R16G16B16A16_SNORM,
        V::Uint16x4 => DXGI_FORMAT_R16G16B16A16_UINT,
        V::Sint16x4 => DXGI_FORMAT_R16G16B16A16_SINT,
        V::Float16x4 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        V::Uint32 => DXGI_FORMAT_R32_UINT,
        V::Sint32 => DXGI_FORMAT_R32_SINT,
        V::Float32 => DXGI_FORMAT_R32_FLOAT,
        V::Uint32x2 => DXGI_FORMAT_R32G32_UINT,
        V::Sint32x2 => DXGI_FORMAT_R32G32_SINT,
        V::Float32x2 => DXGI_FORMAT_R32G32_FLOAT,
        V::Uint32x3 => DXGI_FORMAT_R32G32B32_UINT,
        V::Sint32x3 => DXGI_FORMAT_R32G32B32_SINT,
        V::Float32x3 => DXGI_FORMAT_R32G32B32_FLOAT,
        V::Uint32x4 => DXGI_FORMAT_R32G32B32A32_UINT,
        V::Sint32x4 => DXGI_FORMAT_R32G32B32A32_SINT,
        V::Float32x4 => DXGI_FORMAT_R32G32B32A32_FLOAT,
        V::Unorm10_10_10_2 => DXGI_FORMAT_R10G10B10A2_UNORM,
        V::Unorm8x4Bgra => DXGI_FORMAT_B8G8R8A8_UNORM,
        other => panic!("gpu: no vertex format {other:?} on Direct3D 12"),
    }
}

pub fn compare(function: CompareFunction) -> D3D12_COMPARISON_FUNC {
    use CompareFunction as C;
    match function {
        C::Never => D3D12_COMPARISON_FUNC_NEVER,
        C::Less => D3D12_COMPARISON_FUNC_LESS,
        C::LessEqual => D3D12_COMPARISON_FUNC_LESS_EQUAL,
        C::Equal => D3D12_COMPARISON_FUNC_EQUAL,
        C::GreaterEqual => D3D12_COMPARISON_FUNC_GREATER_EQUAL,
        C::Greater => D3D12_COMPARISON_FUNC_GREATER,
        C::NotEqual => D3D12_COMPARISON_FUNC_NOT_EQUAL,
        C::Always => D3D12_COMPARISON_FUNC_ALWAYS,
    }
}

fn blend_factor(factor: BlendFactor, alpha: bool) -> D3D12_BLEND {
    use BlendFactor as B;
    match factor {
        B::Zero => D3D12_BLEND_ZERO,
        B::One => D3D12_BLEND_ONE,
        B::Src if alpha => D3D12_BLEND_SRC_ALPHA,
        B::Src => D3D12_BLEND_SRC_COLOR,
        B::OneMinusSrc if alpha => D3D12_BLEND_INV_SRC_ALPHA,
        B::OneMinusSrc => D3D12_BLEND_INV_SRC_COLOR,
        B::Dst if alpha => D3D12_BLEND_DEST_ALPHA,
        B::Dst => D3D12_BLEND_DEST_COLOR,
        B::OneMinusDst if alpha => D3D12_BLEND_INV_DEST_ALPHA,
        B::OneMinusDst => D3D12_BLEND_INV_DEST_COLOR,
        B::SrcAlpha => D3D12_BLEND_SRC_ALPHA,
        B::OneMinusSrcAlpha => D3D12_BLEND_INV_SRC_ALPHA,
        B::DstAlpha => D3D12_BLEND_DEST_ALPHA,
        B::OneMinusDstAlpha => D3D12_BLEND_INV_DEST_ALPHA,
        B::Constant => D3D12_BLEND_BLEND_FACTOR,
        B::OneMinusConstant => D3D12_BLEND_INV_BLEND_FACTOR,
        B::SrcAlphaSaturated => D3D12_BLEND_SRC_ALPHA_SAT,
        B::Src1 if alpha => D3D12_BLEND_SRC1_ALPHA,
        B::Src1 => D3D12_BLEND_SRC1_COLOR,
        B::OneMinusSrc1 if alpha => D3D12_BLEND_INV_SRC1_ALPHA,
        B::OneMinusSrc1 => D3D12_BLEND_INV_SRC1_COLOR,
        B::Src1Alpha => D3D12_BLEND_SRC1_ALPHA,
        B::OneMinusSrc1Alpha => D3D12_BLEND_INV_SRC1_ALPHA,
    }
}

fn blend_component(
    component: &BlendComponent,
    alpha: bool,
) -> (D3D12_BLEND_OP, D3D12_BLEND, D3D12_BLEND) {
    let operation = match component.operation {
        BlendOperation::Add => D3D12_BLEND_OP_ADD,
        BlendOperation::Subtract => D3D12_BLEND_OP_SUBTRACT,
        BlendOperation::ReverseSubtract => D3D12_BLEND_OP_REV_SUBTRACT,
        BlendOperation::Min => D3D12_BLEND_OP_MIN,
        BlendOperation::Max => D3D12_BLEND_OP_MAX,
    };
    (
        operation,
        blend_factor(component.src_factor, alpha),
        blend_factor(component.dst_factor, alpha),
    )
}

pub fn targets(
    targets: &[Option<ColorTargetState>],
) -> [D3D12_RENDER_TARGET_BLEND_DESC; D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT as usize] {
    let unused = D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: false.into(),
        LogicOpEnable: false.into(),
        SrcBlend: D3D12_BLEND_ZERO,
        DestBlend: D3D12_BLEND_ZERO,
        BlendOp: D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: D3D12_BLEND_ZERO,
        DestBlendAlpha: D3D12_BLEND_ZERO,
        BlendOpAlpha: D3D12_BLEND_OP_ADD,
        LogicOp: D3D12_LOGIC_OP_CLEAR,
        RenderTargetWriteMask: 0,
    };
    let mut out = [unused; D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT as usize];
    for (raw, target) in out.iter_mut().zip(targets) {
        let Some(target) = target else {
            continue;
        };
        raw.RenderTargetWriteMask = target.write_mask.bits() as u8;
        if let Some(blend) = &target.blend {
            let (color_op, color_src, color_dst) = blend_component(&blend.color, false);
            let (alpha_op, alpha_src, alpha_dst) = blend_component(&blend.alpha, true);
            raw.BlendEnable = true.into();
            raw.BlendOp = color_op;
            raw.SrcBlend = color_src;
            raw.DestBlend = color_dst;
            raw.BlendOpAlpha = alpha_op;
            raw.SrcBlendAlpha = alpha_src;
            raw.DestBlendAlpha = alpha_dst;
        }
    }
    out
}

fn stencil_op(op: StencilOperation) -> D3D12_STENCIL_OP {
    use StencilOperation as S;
    match op {
        S::Keep => D3D12_STENCIL_OP_KEEP,
        S::Zero => D3D12_STENCIL_OP_ZERO,
        S::Replace => D3D12_STENCIL_OP_REPLACE,
        S::IncrementClamp => D3D12_STENCIL_OP_INCR_SAT,
        S::IncrementWrap => D3D12_STENCIL_OP_INCR,
        S::DecrementClamp => D3D12_STENCIL_OP_DECR_SAT,
        S::DecrementWrap => D3D12_STENCIL_OP_DECR,
        S::Invert => D3D12_STENCIL_OP_INVERT,
    }
}

fn stencil_face(face: &StencilFaceState) -> D3D12_DEPTH_STENCILOP_DESC {
    D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: stencil_op(face.fail_op),
        StencilDepthFailOp: stencil_op(face.depth_fail_op),
        StencilPassOp: stencil_op(face.pass_op),
        StencilFunc: compare(face.compare),
    }
}

pub fn depth_stencil(state: &DepthStencilState) -> D3D12_DEPTH_STENCIL_DESC {
    D3D12_DEPTH_STENCIL_DESC {
        DepthEnable: state.is_depth_enabled().into(),
        DepthWriteMask: match state.depth_write_enabled.unwrap_or_default() {
            true => D3D12_DEPTH_WRITE_MASK_ALL,
            false => D3D12_DEPTH_WRITE_MASK_ZERO,
        },
        DepthFunc: compare(state.depth_compare.unwrap_or_default()),
        StencilEnable: state.stencil.is_enabled().into(),
        StencilReadMask: state.stencil.read_mask as u8,
        StencilWriteMask: state.stencil.write_mask as u8,
        FrontFace: stencil_face(&state.stencil.front),
        BackFace: stencil_face(&state.stencil.back),
    }
}

pub fn sampler(desc: &crate::gpu::SamplerDescriptor<'_>) -> D3D12_SAMPLER_DESC {
    use crate::gpu::{AddressMode as A, FilterMode as F, MipmapFilterMode as M};
    let filter = |mode| match mode {
        F::Nearest => D3D12_FILTER_TYPE_POINT,
        F::Linear => D3D12_FILTER_TYPE_LINEAR,
    };
    let mip = match desc.mipmap_filter {
        M::Nearest => D3D12_FILTER_TYPE_POINT,
        M::Linear => D3D12_FILTER_TYPE_LINEAR,
    };
    let reduction = match desc.compare {
        Some(_) => D3D12_FILTER_REDUCTION_TYPE_COMPARISON,
        None => D3D12_FILTER_REDUCTION_TYPE_STANDARD,
    };
    let mut raw = D3D12_FILTER(
        (filter(desc.min_filter).0 << D3D12_MIN_FILTER_SHIFT)
            | (filter(desc.mag_filter).0 << D3D12_MAG_FILTER_SHIFT)
            | (mip.0 << D3D12_MIP_FILTER_SHIFT)
            | (reduction.0 << D3D12_FILTER_REDUCTION_TYPE_SHIFT),
    );
    if desc.anisotropy_clamp != 1 {
        raw.0 |= D3D12_FILTER_ANISOTROPIC.0;
    }
    let address = |mode| match mode {
        A::Repeat => D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        A::MirrorRepeat => D3D12_TEXTURE_ADDRESS_MODE_MIRROR,
        A::ClampToEdge => D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        A::ClampToBorder => D3D12_TEXTURE_ADDRESS_MODE_BORDER,
    };
    use crate::gpu::SamplerBorderColor as B;
    D3D12_SAMPLER_DESC {
        Filter: raw,
        AddressU: address(desc.address_mode_u),
        AddressV: address(desc.address_mode_v),
        AddressW: address(desc.address_mode_w),
        MipLODBias: 0.0,
        MaxAnisotropy: desc.anisotropy_clamp as u32,
        ComparisonFunc: compare(desc.compare.unwrap_or(CompareFunction::Never)),
        BorderColor: match desc.border_color {
            Some(B::TransparentBlack | B::Zero) | None => [0.0; 4],
            Some(B::OpaqueBlack) => [0.0, 0.0, 0.0, 1.0],
            Some(B::OpaqueWhite) => [1.0; 4],
        },
        MinLOD: desc.lod_min_clamp,
        MaxLOD: desc.lod_max_clamp,
    }
}
