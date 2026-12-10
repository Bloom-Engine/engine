//! The interface's values in Vulkan's words.
//!
//! The backend's own table, so that it does not need wgpu's. While wgpu is the
//! reference, `tests` holds it against wgpu-hal's table.

use ash::vk;
use wgpu::{AstcBlock, AstcChannel, TextureFormat};

pub fn format(format: TextureFormat) -> vk::Format {
    use vk::Format as F;
    use TextureFormat as T;
    match format {
        T::R8Unorm => F::R8_UNORM,
        T::R8Uint => F::R8_UINT,
        T::Rg8Unorm => F::R8G8_UNORM,
        T::R16Uint => F::R16_UINT,
        T::R16Float => F::R16_SFLOAT,
        T::Rg16Float => F::R16G16_SFLOAT,
        T::Rgba16Float => F::R16G16B16A16_SFLOAT,
        T::R32Uint => F::R32_UINT,
        T::R32Float => F::R32_SFLOAT,
        T::Rg32Uint => F::R32G32_UINT,
        T::Rg32Float => F::R32G32_SFLOAT,
        T::Rgba32Uint => F::R32G32B32A32_UINT,
        T::Rgba32Float => F::R32G32B32A32_SFLOAT,
        T::Rgba8Unorm => F::R8G8B8A8_UNORM,
        T::Rgba8UnormSrgb => F::R8G8B8A8_SRGB,
        T::Rgba8Snorm => F::R8G8B8A8_SNORM,
        T::Rgba8Uint => F::R8G8B8A8_UINT,
        T::Bgra8Unorm => F::B8G8R8A8_UNORM,
        T::Bgra8UnormSrgb => F::B8G8R8A8_SRGB,
        T::Rgb10a2Unorm => F::A2B10G10R10_UNORM_PACK32,
        T::Rg11b10Ufloat => F::B10G11R11_UFLOAT_PACK32,
        T::Depth16Unorm => F::D16_UNORM,
        T::Depth32Float => F::D32_SFLOAT,
        T::Bc1RgbaUnorm => F::BC1_RGBA_UNORM_BLOCK,
        T::Bc1RgbaUnormSrgb => F::BC1_RGBA_SRGB_BLOCK,
        T::Bc3RgbaUnorm => F::BC3_UNORM_BLOCK,
        T::Bc3RgbaUnormSrgb => F::BC3_SRGB_BLOCK,
        T::Bc4RUnorm => F::BC4_UNORM_BLOCK,
        T::Bc5RgUnorm => F::BC5_UNORM_BLOCK,
        T::Bc7RgbaUnorm => F::BC7_UNORM_BLOCK,
        T::Bc7RgbaUnormSrgb => F::BC7_SRGB_BLOCK,
        T::Etc2Rgb8Unorm => F::ETC2_R8G8B8_UNORM_BLOCK,
        T::Etc2Rgb8UnormSrgb => F::ETC2_R8G8B8_SRGB_BLOCK,
        T::Etc2Rgba8Unorm => F::ETC2_R8G8B8A8_UNORM_BLOCK,
        T::Etc2Rgba8UnormSrgb => F::ETC2_R8G8B8A8_SRGB_BLOCK,
        T::Astc { block, channel } => astc(block, channel),
        other => panic!("gpu: no Vulkan format for {other:?}"),
    }
}

fn astc(block: AstcBlock, channel: AstcChannel) -> vk::Format {
    use vk::Format as F;
    use AstcBlock as B;
    let (unorm, srgb) = match block {
        B::B4x4 => (F::ASTC_4X4_UNORM_BLOCK, F::ASTC_4X4_SRGB_BLOCK),
        B::B5x4 => (F::ASTC_5X4_UNORM_BLOCK, F::ASTC_5X4_SRGB_BLOCK),
        B::B5x5 => (F::ASTC_5X5_UNORM_BLOCK, F::ASTC_5X5_SRGB_BLOCK),
        B::B6x5 => (F::ASTC_6X5_UNORM_BLOCK, F::ASTC_6X5_SRGB_BLOCK),
        B::B6x6 => (F::ASTC_6X6_UNORM_BLOCK, F::ASTC_6X6_SRGB_BLOCK),
        B::B8x5 => (F::ASTC_8X5_UNORM_BLOCK, F::ASTC_8X5_SRGB_BLOCK),
        B::B8x6 => (F::ASTC_8X6_UNORM_BLOCK, F::ASTC_8X6_SRGB_BLOCK),
        B::B8x8 => (F::ASTC_8X8_UNORM_BLOCK, F::ASTC_8X8_SRGB_BLOCK),
        B::B10x5 => (F::ASTC_10X5_UNORM_BLOCK, F::ASTC_10X5_SRGB_BLOCK),
        B::B10x6 => (F::ASTC_10X6_UNORM_BLOCK, F::ASTC_10X6_SRGB_BLOCK),
        B::B10x8 => (F::ASTC_10X8_UNORM_BLOCK, F::ASTC_10X8_SRGB_BLOCK),
        B::B10x10 => (F::ASTC_10X10_UNORM_BLOCK, F::ASTC_10X10_SRGB_BLOCK),
        B::B12x10 => (F::ASTC_12X10_UNORM_BLOCK, F::ASTC_12X10_SRGB_BLOCK),
        B::B12x12 => (F::ASTC_12X12_UNORM_BLOCK, F::ASTC_12X12_SRGB_BLOCK),
    };
    match channel {
        AstcChannel::Unorm => unorm,
        AstcChannel::UnormSrgb => srgb,
        AstcChannel::Hdr => panic!("gpu: no Vulkan format for HDR ASTC yet"),
    }
}

pub fn is_depth(format: vk::Format) -> bool {
    matches!(format, vk::Format::D16_UNORM | vk::Format::D32_SFLOAT)
}

pub fn samples(count: u32) -> vk::SampleCountFlags {
    vk::SampleCountFlags::from_raw(count)
}
