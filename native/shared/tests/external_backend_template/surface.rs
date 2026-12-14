//! A window's surface and the textures it presents.
#![allow(unused_variables)]

use super::adapter::Adapter;
use super::device::Device;
use super::texture::Texture;
use crate::gpu::{SurfaceCapabilities, SurfaceConfiguration};
use std::marker::PhantomData;

#[derive(Debug)]
pub struct Surface<'window> {
    window: PhantomData<&'window ()>,
}

#[derive(Debug)]
pub struct SurfaceTexture {
    pub texture: Texture,
}

#[derive(Debug)]
pub enum CurrentSurfaceTexture {
    Success(SurfaceTexture),
    Suboptimal(SurfaceTexture),
    Timeout,
    Occluded,
    Outdated,
    Lost,
    Validation,
}

impl Surface<'_> {
    pub fn get_capabilities(&self, adapter: &Adapter) -> SurfaceCapabilities {
        todo!()
    }
    pub fn get_default_config(
        &self,
        adapter: &Adapter,
        width: u32,
        height: u32,
    ) -> Option<SurfaceConfiguration> {
        todo!()
    }
    pub fn configure(&self, device: &Device, config: &SurfaceConfiguration) {
        todo!()
    }
    pub fn get_current_texture(&self) -> CurrentSurfaceTexture {
        todo!()
    }
}

impl SurfaceTexture {
    pub fn present(self) {
        todo!()
    }
}
