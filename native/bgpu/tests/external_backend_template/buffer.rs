//! Buffers, their parts, and mapping.
#![allow(unused_variables)]

use crate::gpu::{BindingResource, BufferAsyncError, BufferMapState, BufferUsages, MapMode};
use std::marker::PhantomData;
use std::ops::RangeBounds;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Buffer {}

/// A part of a buffer: bound as vertices or indices, or mapped.
#[derive(Clone, Copy, Debug)]
pub struct BufferSlice<'a> {
    buffer: PhantomData<&'a Buffer>,
}

/// A mapped part, read as bytes.
#[derive(Debug)]
pub struct Mapped<'a>(&'a [u8]);

impl std::ops::Deref for Mapped<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.0
    }
}

/// A mapped part, written as bytes.
#[derive(Debug)]
pub struct MappedMut<'a>(&'a mut [u8]);

impl std::ops::Deref for MappedMut<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.0
    }
}

impl std::ops::DerefMut for MappedMut<'_> {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.0
    }
}

impl Buffer {
    pub fn size(&self) -> u64 {
        todo!()
    }
    pub fn usage(&self) -> BufferUsages {
        todo!()
    }
    pub fn as_entire_binding(&self) -> BindingResource<'_> {
        todo!()
    }
    pub fn slice(&self, range: impl RangeBounds<u64>) -> BufferSlice<'_> {
        todo!()
    }
    pub fn unmap(&self) {
        todo!()
    }
    pub fn map_state(&self) -> BufferMapState {
        todo!()
    }
    /// WebGPU's `GPUBuffer.destroy()`: the buffer is unusable after it.
    pub fn destroy(&self) {
        todo!()
    }
}

impl<'a> BufferSlice<'a> {
    pub fn map_async(
        &self,
        mode: MapMode,
        callback: impl FnOnce(Result<(), BufferAsyncError>) + Send + 'static,
    ) {
        todo!()
    }
    pub fn get_mapped_range(&self) -> Mapped<'a> {
        todo!()
    }
    pub fn get_mapped_range_mut(&self) -> MappedMut<'a> {
        todo!()
    }
}
