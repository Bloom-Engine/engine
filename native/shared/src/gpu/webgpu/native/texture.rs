//! Textures and their views.

use super::super::imports;
use super::core::{self, Handle};
use super::names;
use super::{
    Extent3d, Origin3d, TextureAspect, TextureDescriptor, TextureDimension, TextureFormat,
    TextureUsages, TextureViewDescriptor,
};
use std::sync::Arc;

#[derive(Debug)]
struct Inner {
    handle: Handle,
    size: Extent3d,
    mips: u32,
    samples: u32,
    dimension: TextureDimension,
    format: TextureFormat,
    usage: TextureUsages,
}

#[derive(Debug, Clone)]
pub struct Texture(Arc<Inner>);

#[derive(Debug, Clone)]
pub struct TextureView(Arc<Handle>, Texture);

impl PartialEq for Texture {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Texture {}

impl PartialEq for TextureView {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for TextureView {}

/// WebGPU's usage bits are wgpu's first five, in the same places.
pub(super) fn usage_bits(usage: TextureUsages) -> u32 {
    usage.bits() & 0x1F
}

impl Texture {
    pub(super) fn new(desc: &TextureDescriptor<'_>) -> Self {
        let (label, label_len) = core::label(desc.label);
        let handle = unsafe {
            imports::texture_create(
                desc.size.width,
                desc.size.height,
                desc.size.depth_or_array_layers,
                desc.mip_level_count,
                desc.sample_count,
                names::texture_dimension(desc.dimension),
                names::format(desc.format),
                usage_bits(desc.usage),
                label,
                label_len,
            )
        };
        Self::of(
            handle,
            desc.size,
            desc.mip_level_count,
            desc.sample_count,
            desc.dimension,
            desc.format,
            desc.usage,
        )
    }

    /// A texture the browser made: the canvas's.
    pub(super) fn of(
        handle: u32,
        size: Extent3d,
        mips: u32,
        samples: u32,
        dimension: TextureDimension,
        format: TextureFormat,
        usage: TextureUsages,
    ) -> Self {
        Self(Arc::new(Inner {
            handle: Handle(handle),
            size,
            mips,
            samples,
            dimension,
            format,
            usage,
        }))
    }

    #[inline(always)]
    pub(super) fn handle(&self) -> u32 {
        self.0.handle.0
    }

    pub fn size(&self) -> Extent3d {
        self.0.size
    }

    pub fn width(&self) -> u32 {
        self.0.size.width
    }

    pub fn height(&self) -> u32 {
        self.0.size.height
    }

    pub fn depth_or_array_layers(&self) -> u32 {
        self.0.size.depth_or_array_layers
    }

    pub fn mip_level_count(&self) -> u32 {
        self.0.mips
    }

    pub fn sample_count(&self) -> u32 {
        self.0.samples
    }

    pub fn dimension(&self) -> TextureDimension {
        self.0.dimension
    }

    pub fn format(&self) -> TextureFormat {
        self.0.format
    }

    pub fn usage(&self) -> TextureUsages {
        self.0.usage
    }

    pub fn as_image_copy(&self) -> super::TexelCopyTextureInfo<'_> {
        super::TexelCopyTextureInfo {
            texture: self,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        }
    }

    pub fn create_view(&self, desc: &TextureViewDescriptor<'_>) -> TextureView {
        let handle = unsafe {
            imports::texture_view_create(
                self.handle(),
                desc.format.map_or(0, |format| names::format(format) + 1),
                desc.dimension
                    .map_or(0, |dimension| names::view_dimension(dimension) + 1),
                names::aspect(desc.aspect),
                desc.base_mip_level,
                desc.mip_level_count.unwrap_or(0),
                desc.base_array_layer,
                desc.array_layer_count.unwrap_or(0),
            )
        };
        TextureView(Arc::new(Handle(handle)), self.clone())
    }

    pub fn destroy(&self) {
        unsafe { imports::destroy(self.handle()) };
    }
}

impl TextureView {
    #[inline(always)]
    pub(super) fn handle(&self) -> u32 {
        self.0 .0
    }

    pub fn texture(&self) -> &Texture {
        &self.1
    }
}
