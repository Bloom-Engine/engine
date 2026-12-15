//! Textures and their views.
#![allow(unused_variables)]

use crate::gpu::{
    Extent3d, TexelCopyTextureInfo, TextureDimension, TextureFormat, TextureUsages,
    TextureViewDescriptor,
};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Texture {}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TextureView {}

impl Texture {
    pub fn size(&self) -> Extent3d {
        todo!()
    }
    pub fn width(&self) -> u32 {
        todo!()
    }
    pub fn height(&self) -> u32 {
        todo!()
    }
    pub fn depth_or_array_layers(&self) -> u32 {
        todo!()
    }
    pub fn mip_level_count(&self) -> u32 {
        todo!()
    }
    pub fn sample_count(&self) -> u32 {
        todo!()
    }
    pub fn dimension(&self) -> TextureDimension {
        todo!()
    }
    pub fn format(&self) -> TextureFormat {
        todo!()
    }
    pub fn usage(&self) -> TextureUsages {
        todo!()
    }
    /// The whole first mip as a copy's source or destination.
    pub fn as_image_copy(&self) -> TexelCopyTextureInfo<'_> {
        todo!()
    }
    pub fn create_view(&self, desc: &TextureViewDescriptor<'_>) -> TextureView {
        todo!()
    }
    /// WebGPU's `GPUTexture.destroy()`: the texture is unusable after it.
    pub fn destroy(&self) {
        todo!()
    }
}

impl TextureView {
    pub fn texture(&self) -> &Texture {
        todo!()
    }
}
