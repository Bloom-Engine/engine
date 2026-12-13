//! Buffers. A mapped buffer's bytes live in the browser, not in wasm memory: a mapped range is
//! copied out when it is read, and what is written into a buffer mapped at creation is copied in
//! when it is unmapped.

use super::super::imports;
use super::core::{self, Handle};
use super::{BufferAsyncError, MapMode};
use crate::gpu::{BindingResource, BufferBinding, BufferDescriptor, BufferUsages};
use std::ops::{Bound, Deref, DerefMut, RangeBounds};
use std::sync::{Arc, Mutex};

#[derive(Debug)]
struct Inner {
    handle: Handle,
    size: u64,
    usage: BufferUsages,
    /// What a buffer mapped at creation is filled with, until `unmap` hands it over.
    filling: Mutex<Option<Vec<u8>>>,
}

#[derive(Debug, Clone)]
pub struct Buffer(Arc<Inner>);

impl PartialEq for Buffer {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Buffer {}

/// WebGPU's usage bits are the first ten of Bloom's, in the same places.
fn usage_bits(usage: BufferUsages) -> u32 {
    const IN_ORDER: [BufferUsages; 10] = [
        BufferUsages::MAP_READ,
        BufferUsages::MAP_WRITE,
        BufferUsages::COPY_SRC,
        BufferUsages::COPY_DST,
        BufferUsages::INDEX,
        BufferUsages::VERTEX,
        BufferUsages::UNIFORM,
        BufferUsages::STORAGE,
        BufferUsages::INDIRECT,
        BufferUsages::QUERY_RESOLVE,
    ];
    let mut bits = 0;
    for (bit, flag) in IN_ORDER.into_iter().enumerate() {
        if usage.contains(flag) {
            bits |= 1 << bit;
        }
    }
    bits
}

impl Buffer {
    pub(super) fn new(desc: &BufferDescriptor<'_>) -> Self {
        let (label, label_len) = core::label(desc.label);
        let handle = unsafe {
            imports::buffer_create(
                desc.size as f64,
                usage_bits(desc.usage),
                desc.mapped_at_creation as u32,
                label,
                label_len,
            )
        };
        let filling = desc.mapped_at_creation.then(|| vec![0; desc.size as usize]);
        Self(Arc::new(Inner {
            handle: Handle(handle),
            size: desc.size,
            usage: desc.usage,
            filling: Mutex::new(filling),
        }))
    }

    #[inline(always)]
    pub(super) fn handle(&self) -> u32 {
        self.0.handle.0
    }

    pub fn size(&self) -> u64 {
        self.0.size
    }

    pub fn usage(&self) -> BufferUsages {
        self.0.usage
    }

    pub fn as_entire_binding(&self) -> BindingResource<'_> {
        BindingResource::Buffer(BufferBinding {
            buffer: self,
            offset: 0,
            size: None,
        })
    }

    pub fn slice(&self, range: impl RangeBounds<u64>) -> BufferSlice<'_> {
        let offset = match range.start_bound() {
            Bound::Included(&at) => at,
            Bound::Excluded(&at) => at + 1,
            Bound::Unbounded => 0,
        };
        let end = match range.end_bound() {
            Bound::Included(&at) => at + 1,
            Bound::Excluded(&at) => at,
            Bound::Unbounded => self.0.size,
        };
        BufferSlice {
            buffer: self,
            offset,
            size: end - offset,
        }
    }

    pub fn unmap(&self) {
        if let Some(bytes) = self.0.filling.lock().unwrap().take() {
            unsafe { imports::buffer_fill(self.handle(), 0.0, bytes.as_ptr(), bytes.len()) };
        }
        unsafe { imports::buffer_unmap(self.handle()) };
    }

    pub fn destroy(&self) {
        unsafe { imports::destroy(self.handle()) };
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BufferSlice<'a> {
    pub(super) buffer: &'a Buffer,
    pub(super) offset: u64,
    pub(super) size: u64,
}

impl<'a> BufferSlice<'a> {
    pub fn map_async(
        &self,
        mode: MapMode,
        callback: impl FnOnce(Result<(), BufferAsyncError>) + Send + 'static,
    ) {
        let token =
            core::later(move |ok| callback(if ok { Ok(()) } else { Err(BufferAsyncError) }));
        let write = matches!(mode, MapMode::Write) as u32;
        unsafe {
            imports::buffer_map(
                self.buffer.handle(),
                write,
                self.offset as f64,
                self.size as f64,
                token,
            )
        };
    }

    /// The bytes of a mapped buffer, copied out of the browser.
    pub fn get_mapped_range(&self) -> Mapped {
        let mut bytes = vec![0u8; self.size as usize];
        unsafe {
            imports::buffer_read(
                self.buffer.handle(),
                self.offset as f64,
                bytes.as_mut_ptr(),
                bytes.len(),
            )
        };
        Mapped(bytes)
    }

    /// The bytes of a buffer mapped at creation, to fill. They reach the browser at `unmap`.
    pub fn get_mapped_range_mut(&self) -> MappedMut<'a> {
        MappedMut {
            buffer: self.buffer,
            offset: self.offset as usize,
            bytes: vec![0; self.size as usize],
        }
    }
}

#[derive(Debug)]
pub struct Mapped(Vec<u8>);

impl Deref for Mapped {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0
    }
}

#[derive(Debug)]
pub struct MappedMut<'a> {
    buffer: &'a Buffer,
    offset: usize,
    bytes: Vec<u8>,
}

impl Deref for MappedMut<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

impl DerefMut for MappedMut<'_> {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.bytes
    }
}

impl Drop for MappedMut<'_> {
    fn drop(&mut self) {
        if let Some(filling) = self.buffer.0.filling.lock().unwrap().as_mut() {
            filling[self.offset..self.offset + self.bytes.len()].copy_from_slice(&self.bytes);
        }
    }
}
