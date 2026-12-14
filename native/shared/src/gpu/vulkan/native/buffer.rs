//! Buffers.

use super::core::{lock, Core, Kept};
use super::device::Shared;
use super::memory::Allocation;
use crate::gpu::descriptors::{BindingResource, BufferBinding};
use crate::gpu::types::{BufferDescriptor, BufferUsages};
use crate::gpu::MapMode;
use ash::vk;
use std::ops::{Bound, Deref, RangeBounds};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Weak};

/// The Vulkan buffer and its memory, destroyed together.
#[derive(Debug)]
pub struct RawBuffer {
    core: Arc<Core>,
    pub raw: vk::Buffer,
    pub allocation: Allocation,
}

impl Drop for RawBuffer {
    fn drop(&mut self) {
        unsafe { self.core.raw.destroy_buffer(self.raw, None) };
        lock(&self.core.memory).free(&self.core.raw, &self.allocation);
        self.core.count(|c| &c.buffers, -1);
        self.core
            .count(|c| &c.buffer_memory, -(self.allocation.size as isize));
    }
}

impl RawBuffer {
    /// `host`: memory the CPU reads and writes.
    pub fn new(core: &Arc<Core>, size: u64, usage: vk::BufferUsageFlags, host: bool) -> Self {
        let info = vk::BufferCreateInfo::default()
            .size(size.max(4))
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let device = &core.raw;
        let raw = unsafe { device.create_buffer(&info, None) }.expect("gpu: a buffer");
        let needs = unsafe { device.get_buffer_memory_requirements(raw) };
        let seen = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let (wanted, at_least) = match host {
            true => (seen | vk::MemoryPropertyFlags::HOST_CACHED, seen),
            false => (
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                vk::MemoryPropertyFlags::empty(),
            ),
        };
        let allocation = lock(&core.memory).allocate(device, needs, wanted, at_least);
        unsafe { device.bind_buffer_memory(raw, allocation.memory, allocation.offset) }
            .expect("gpu: a buffer's memory");
        core.count(|c| &c.buffers, 1);
        core.count(|c| &c.buffer_memory, allocation.size as isize);
        Self {
            core: core.clone(),
            raw,
            allocation,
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
}

/// The same buffer, not the same contents.
impl PartialEq for Buffer {
    fn eq(&self, other: &Self) -> bool {
        self.0.same(&other.0)
    }
}
impl Eq for Buffer {}

fn usage(usage: BufferUsages) -> vk::BufferUsageFlags {
    // Every buffer can be copied from and to: uploads, zeroing and readback need it.
    let mut out = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    for (ours, theirs) in [
        (BufferUsages::INDEX, vk::BufferUsageFlags::INDEX_BUFFER),
        (BufferUsages::VERTEX, vk::BufferUsageFlags::VERTEX_BUFFER),
        (BufferUsages::UNIFORM, vk::BufferUsageFlags::UNIFORM_BUFFER),
        (BufferUsages::STORAGE, vk::BufferUsageFlags::STORAGE_BUFFER),
        (
            BufferUsages::INDIRECT,
            vk::BufferUsageFlags::INDIRECT_BUFFER,
        ),
        // Read by a build, by its address: only on a device with ray queries (`rays.rs`).
        (
            BufferUsages::BLAS_INPUT,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        ),
    ] {
        if usage.contains(ours) {
            out |= theirs;
        }
    }
    out
}

impl Buffer {
    /// Zeroed if the CPU sees its memory; if not, that is the caller's.
    pub(super) fn new(shared: &Arc<Shared>, desc: &BufferDescriptor<'_>) -> Self {
        let host = desc.usage.contains(BufferUsages::MAP_READ)
            || desc.usage.contains(BufferUsages::MAP_WRITE);
        let raw = RawBuffer::new(&shared.core, desc.size, usage(desc.usage), host);
        let seen = !raw.allocation.mapped.is_null();
        if seen {
            let bytes = desc.size.max(4) as usize;
            unsafe { std::ptr::write_bytes(raw.allocation.mapped, 0, bytes) };
        }
        Self(
            Kept::new(&shared.core, raw),
            Arc::new(Info {
                zeroed: AtomicBool::new(seen),
                shared: Arc::downgrade(shared),
                size: desc.size,
                usage: desc.usage,
            }),
        )
    }

    #[inline(always)]
    pub(super) fn raw(&self) -> &Kept<RawBuffer> {
        &self.0
    }

    /// True once: the caller zeroes it, or writes all of it.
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
        assert!(
            from <= to && to <= self.1.size,
            "gpu: {from}..{to} of {self:?}"
        );
        BufferSlice {
            buffer: self,
            offset: from,
            size: to - from,
        }
    }

    /// The memory stays mapped, so there is nothing to do.
    pub fn unmap(&self) {}
}

/// Part of a buffer, to draw from or to map.
#[derive(Clone, Copy, Debug)]
pub struct BufferSlice<'a> {
    pub(super) buffer: &'a Buffer,
    pub(super) offset: u64,
    size: u64,
}

impl<'a> BufferSlice<'a> {
    /// Calls back in the first poll after all that is submitted now is done.
    pub fn map_async(
        &self,
        _mode: MapMode,
        callback: impl FnOnce(Result<(), crate::gpu::BufferAsyncError>) + Send + 'static,
    ) {
        match self.buffer.1.shared.upgrade() {
            Some(shared) => shared.when_done(Box::new(move || callback(Ok(())))),
            None => callback(Err(crate::gpu::BufferAsyncError)),
        }
    }

    /// After `map_async` has called back.
    pub fn get_mapped_range(&self) -> Mapped<'a> {
        let usage = self.buffer.1.usage;
        assert!(
            usage.contains(BufferUsages::MAP_READ),
            "gpu: {usage:?} cannot be read"
        );
        let start = self.buffer.0.allocation.mapped;
        assert!(
            !start.is_null(),
            "gpu: a buffer to read, in memory the CPU sees"
        );
        Mapped(unsafe {
            std::slice::from_raw_parts(start.add(self.offset as usize), self.size as usize)
        })
    }
}

/// Bytes of a buffer the GPU is done with.
#[derive(Debug)]
pub struct Mapped<'a>(&'a [u8]);

impl Deref for Mapped<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.0
    }
}

impl Info {
    /// As `Buffer::take_unzeroed`, for who holds no buffer.
    pub(super) fn take_unzeroed(&self) -> bool {
        !self.zeroed.swap(true, Relaxed)
    }
}
