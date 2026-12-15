//! Buffers. Committed resources: one heap each, as many as the engine makes (a few hundred).
//!
//! Memory the GPU alone sees is made without the zeroing the system would do
//! (`D3D12_HEAP_FLAG_CREATE_NOT_ZEROED`) and is zeroed by the next submission
//! (`uploads.rs`), as wgpu does it. Memory the CPU sees is zeroed by the CPU.

use super::core::{must, Com, Core, Kept};
use super::device::Queue;
use super::device::Shared;
use crate::gpu::descriptors::{BindingResource, BufferBinding};
use crate::gpu::life::Life;
use crate::gpu::mapping::{self, MappedMut};
use crate::gpu::types::{BufferDescriptor, BufferUsages};
use crate::gpu::{BufferMapState, MapMode};
use std::borrow::Cow;
use std::ops::{Bound, Deref, RangeBounds};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Weak};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

/// Where a buffer's memory is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Heap {
    /// The GPU's.
    Device,
    /// The CPU writes, the GPU reads.
    Upload,
    /// The GPU writes, the CPU reads.
    Readback,
}

/// The Direct3D 12 buffer and its memory, released together.
#[derive(Debug)]
pub struct RawBuffer {
    core: Arc<Core>,
    pub raw: Com<ID3D12Resource>,
    /// Its address for the GPU.
    pub address: u64,
    /// Its address for the CPU, if the CPU sees it: mapped while it lives.
    pub mapped: Mapping,
    /// Bytes, a multiple of 256.
    pub size: u64,
}

#[derive(Debug)]
pub struct Mapping(pub *mut u8);
// SAFETY: memory of the buffer, which is shared as the buffer is.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Drop for RawBuffer {
    fn drop(&mut self) {
        self.core.count(|c| &c.buffers, -1);
        self.core.count(|c| &c.buffer_memory, -(self.size as isize));
    }
}

pub fn resource_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC1 {
    D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        SamplerFeedbackMipRegion: Default::default(),
    }
}

pub fn heap_properties(kind: D3D12_HEAP_TYPE) -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: kind,
        ..Default::default()
    }
}

impl RawBuffer {
    /// `storage`: shaders write it.
    pub fn new(core: &Arc<Core>, size: u64, heap: Heap, storage: bool) -> Self {
        let size = size.max(4).next_multiple_of(256);
        let flags = match storage && heap == Heap::Device {
            true => D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            false => D3D12_RESOURCE_FLAG_NONE,
        };
        let kind = match heap {
            Heap::Device => D3D12_HEAP_TYPE_DEFAULT,
            Heap::Upload => D3D12_HEAP_TYPE_UPLOAD,
            Heap::Readback => D3D12_HEAP_TYPE_READBACK,
        };
        let mut raw: Option<ID3D12Resource> = None;
        must(
            unsafe {
                core.raw.CreateCommittedResource3(
                    &heap_properties(kind),
                    D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
                    &resource_desc(size, flags),
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    None,
                    None,
                    None,
                    &mut raw,
                )
            },
            "a buffer",
        );
        let raw = raw.expect("made");
        let mapped = match heap {
            Heap::Device => std::ptr::null_mut(),
            _ => {
                let mut at = std::ptr::null_mut();
                must(
                    unsafe { raw.Map(0, None, Some(&mut at)) },
                    "a buffer mapped",
                );
                at.cast()
            }
        };
        core.count(|c| &c.buffers, 1);
        core.count(|c| &c.buffer_memory, size as isize);
        Self {
            core: core.clone(),
            address: unsafe { raw.GetGPUVirtualAddress() },
            raw: Com(raw),
            mapped: Mapping(mapped),
            size,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Buffer(Kept<RawBuffer>, Arc<Info>);

#[derive(Debug)]
pub(super) struct Info {
    /// False until its memory is zeroed or written all over.
    zeroed: AtomicBool,
    /// For `map_async`. Not counted: an object must not keep its device's owner alive from
    /// the list of dropped objects.
    shared: Weak<Shared>,
    size: u64,
    usage: BufferUsages,
    /// For messages (`Buffer::name`).
    label: Option<Box<str>>,
    map: Arc<mapping::Mapping>,
    /// Destroyed (`destroy`).
    life: Life,
}

impl PartialEq for Buffer {
    fn eq(&self, other: &Self) -> bool {
        self.0.same(&other.0)
    }
}
impl Eq for Buffer {}

impl Buffer {
    /// Zeroed if the CPU sees its memory; if not, that is the caller's.
    pub(super) fn new(shared: &Arc<Shared>, desc: &BufferDescriptor<'_>) -> Self {
        let heap = if desc.usage.contains(BufferUsages::MAP_READ) {
            Heap::Readback
        } else if desc.usage.contains(BufferUsages::MAP_WRITE) {
            Heap::Upload
        } else {
            Heap::Device
        };
        let storage = desc.usage.contains(BufferUsages::STORAGE);
        let raw = RawBuffer::new(&shared.core, desc.size, heap, storage);
        let seen = !raw.mapped.0.is_null();
        if seen {
            unsafe { std::ptr::write_bytes(raw.mapped.0, 0, raw.size as usize) };
        }
        // Made by a destroyed device: invalid, and no error says so (`Device::destroy`).
        let life = Life::default();
        if shared.errors.is_lost() {
            life.invalidate();
        }
        Self(
            Kept::new(&shared.core, raw),
            Arc::new(Info {
                zeroed: AtomicBool::new(seen),
                shared: Arc::downgrade(shared),
                size: desc.size,
                usage: desc.usage,
                label: desc.label.map(Into::into),
                // Upload and readback heaps are mapped for their life; the default heap is not.
                map: Arc::new(mapping::Mapping::new(
                    desc.mapped_at_creation,
                    heap != Heap::Device,
                    desc.size,
                )),
                life,
            }),
        )
    }

    #[inline(always)]
    pub(super) fn raw(&self) -> &Kept<RawBuffer> {
        &self.0
    }

    pub(crate) fn life(&self) -> &Life {
        &self.1.life
    }

    /// WebGPU's `destroy`. Here it only marks the buffer, with or without `Validation::Full`:
    /// mapping or writing it is an error from now on, and its memory goes with the last handle,
    /// as a committed resource's memory goes only with the resource (`life.rs`).
    pub fn destroy(&self) {
        self.1.life.destroy();
    }

    pub(super) fn take_unzeroed(&self) -> bool {
        !self.1.zeroed.load(Relaxed) && !self.1.zeroed.swap(true, Relaxed)
    }

    pub(super) fn unzeroed(&self) -> bool {
        !self.1.zeroed.load(Relaxed)
    }

    pub(super) fn info(&self) -> Weak<Info> {
        Arc::downgrade(&self.1)
    }

    #[inline(always)]
    pub fn size(&self) -> u64 {
        self.1.size
    }

    pub fn usage(&self) -> BufferUsages {
        self.1.usage
    }

    #[inline(always)]
    pub fn as_entire_binding(&self) -> BindingResource<'_> {
        BindingResource::Buffer(BufferBinding {
            buffer: self,
            offset: 0,
            size: None,
        })
    }

    #[inline(always)]
    pub fn slice(&self, range: impl RangeBounds<u64>) -> BufferSlice<'_> {
        let from = match range.start_bound() {
            Bound::Included(at) => *at,
            Bound::Excluded(at) => at + 1,
            Bound::Unbounded => 0,
        };
        let to = match range.end_bound() {
            Bound::Included(to) => to + 1,
            Bound::Excluded(to) => *to,
            Bound::Unbounded => self.1.size,
        };
        // Past the buffer: a validation error, and the part that is in it.
        let (from, to) = if from <= to && to <= self.1.size {
            (from, to)
        } else {
            self.invalid(format!("slice: {from}..{to} of {}", self.name()));
            let from = from.min(self.1.size);
            (from, to.clamp(from, self.1.size))
        };
        BufferSlice {
            buffer: self,
            offset: from,
            size: to - from,
        }
    }

    /// Unmapped. A buffer mapped when made whose memory the CPU does not see gets the CPU's copy,
    /// through the queue's `write_buffer` (`mapping.rs`); the others stay mapped in memory, so
    /// there is nothing else to do.
    pub fn unmap(&self) {
        if let Some(bytes) = self.1.map.unmap() {
            if let Some(shared) = self.1.shared.upgrade() {
                Queue(shared).write_buffer(self, 0, &bytes);
            }
        }
    }

    /// Its label, or its size, for messages: not its handles.
    pub(super) fn name(&self) -> String {
        match &self.1.label {
            Some(label) => format!("buffer {label:?}"),
            None => format!("an unlabeled buffer of {} bytes", self.1.size),
        }
    }

    /// A validation error of this buffer's device.
    fn invalid(&self, message: String) {
        if let Some(shared) = self.1.shared.upgrade() {
            shared.errors.invalid(message);
        }
    }

    /// Where the buffer's mapping is (WebGPU's `mapState`).
    pub fn map_state(&self) -> BufferMapState {
        self.1.map.state()
    }
}

/// Part of a buffer, to draw from or to map.
#[derive(Clone, Copy, Debug)]
pub struct BufferSlice<'a> {
    pub(super) buffer: &'a Buffer,
    pub(super) offset: u64,
    pub(super) size: u64,
}

impl<'a> BufferSlice<'a> {
    /// Calls back in the first poll after all that is submitted now is done (`mapping.rs`). The
    /// buffer's state is `Pending` until then, and `Mapped` after.
    pub fn map_async(
        &self,
        _mode: MapMode,
        callback: impl FnOnce(Result<(), crate::gpu::BufferAsyncError>) + Send + 'static,
    ) {
        if self.buffer.1.life.destroyed() {
            let name = self.buffer.name();
            self.buffer
                .invalid(format!("map_async: {name} is destroyed"));
            return callback(Err(crate::gpu::BufferAsyncError));
        }
        let map = self.buffer.1.map.clone();
        match self.buffer.1.shared.upgrade() {
            // A destroyed or lost device maps nothing.
            Some(shared) if shared.errors.is_lost() => callback(Err(crate::gpu::BufferAsyncError)),
            Some(shared) => {
                map.pending();
                shared.when_done(Box::new(move || {
                    map.mapped();
                    callback(Ok(()))
                }))
            }
            None => callback(Err(crate::gpu::BufferAsyncError)),
        }
    }

    /// After `map_async` has called back, or on a buffer mapped when made. Otherwise a validation
    /// error, and zeros.
    pub fn get_mapped_range(&self) -> Mapped<'a> {
        Mapped(match self.start("read") {
            Some(start) => {
                Cow::Borrowed(unsafe { std::slice::from_raw_parts(start, self.size as usize) })
            }
            None => Cow::Owned(vec![0; self.size as usize]),
        })
    }

    /// To write: a buffer with `MAP_WRITE` after `map_async` has called back, or one mapped when
    /// made. Otherwise a validation error, and bytes that go nowhere.
    pub fn get_mapped_range_mut(&self) -> MappedMut<'a> {
        match self.start("write") {
            Some(start) => unsafe { MappedMut::new(start, self.size) },
            None => MappedMut::nowhere(self.size),
        }
    }

    /// The first byte of the slice in memory the CPU sees, or in the CPU's copy of a buffer mapped
    /// when made.
    fn start(&self, to: &str) -> Option<*mut u8> {
        if self.buffer.1.life.destroyed() {
            let name = self.buffer.name();
            self.buffer
                .invalid(format!("{name} is destroyed: it cannot be mapped to {to}"));
            return None;
        }
        if let Some(start) = self.buffer.1.map.made_bytes(self.offset, self.size) {
            return Some(start);
        }
        let state = self.buffer.1.map.state();
        if state != BufferMapState::Mapped {
            let buffer = self.buffer;
            buffer.invalid(format!(
                "{} is {state:?}, not mapped: it cannot be mapped to {to}",
                buffer.name()
            ));
            return None;
        }
        let start = self.buffer.0.mapped.0;
        assert!(
            !start.is_null(),
            "gpu: a buffer to {to}, in memory the CPU sees"
        );
        Some(unsafe { start.add(self.offset as usize) })
    }
}

/// Bytes of a buffer the GPU is done with.
#[derive(Debug)]
pub struct Mapped<'a>(Cow<'a, [u8]>);

impl Deref for Mapped<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0
    }
}

impl Info {
    pub(super) fn take_unzeroed(&self) -> bool {
        !self.zeroed.swap(true, Relaxed)
    }
}
