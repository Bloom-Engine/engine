//! Buffers, their parts, and mapping.
#![allow(unused_variables)]

use crate::gpu::{BindingResource, BufferAsyncError, BufferUsages, MapMode};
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
}
