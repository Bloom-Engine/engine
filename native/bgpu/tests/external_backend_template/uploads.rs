//! `util::DeviceExt`: buffers and textures made with their contents.
#![allow(unused_variables)]

use super::super::vocab::util::TextureDataOrder;
use super::buffer::Buffer;
use super::device::{Device, Queue};
use super::texture::Texture;
use crate::gpu::{BufferInitDescriptor, TextureDescriptor};

pub trait DeviceExt {
    fn create_buffer_init(&self, desc: &BufferInitDescriptor<'_>) -> Buffer;
    fn create_texture_with_data(
        &self,
        queue: &Queue,
        desc: &TextureDescriptor<'_>,
        order: TextureDataOrder,
        data: &[u8],
    ) -> Texture;
}

impl DeviceExt for Device {
    fn create_buffer_init(&self, desc: &BufferInitDescriptor<'_>) -> Buffer {
        todo!()
    }
    fn create_texture_with_data(
        &self,
        queue: &Queue,
        desc: &TextureDescriptor<'_>,
        order: TextureDataOrder,
        data: &[u8],
    ) -> Texture {
        todo!()
    }
}
