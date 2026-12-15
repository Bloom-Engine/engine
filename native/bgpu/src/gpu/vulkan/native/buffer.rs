//! Buffers.

use super::core::{lock, Core, Kept};
use super::device::Queue;
use super::device::Shared;
use super::memory::Allocation;
use crate::gpu::descriptors::{BindingResource, BufferBinding};
use crate::gpu::life::Life;
use crate::gpu::mapping::{MappedMut, Mapping};
use crate::gpu::types::{BufferDescriptor, BufferUsages};
use crate::gpu::{BufferMapState, MapMode};
use ash::vk;
use std::borrow::Cow;
use std::ops::{Bound, Deref, RangeBounds};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Arc, Weak};

/// The Vulkan buffer and its memory, destroyed together.
#[derive(Debug)]
pub struct RawBuffer {
    core: Arc<Core>,
    pub raw: vk::Buffer,
    pub allocation: Allocation,
    /// Its memory is freed already (`destroy`): the buffer is never used again, and goes later.
    freed: AtomicBool,
}

impl Drop for RawBuffer {
    fn drop(&mut self) {
        unsafe { self.core.raw.destroy_buffer(self.raw, None) };
        self.free_memory();
        self.core.count(|c| &c.buffers, -1);
    }
}

impl RawBuffer {
    /// Frees its memory, once. Before it drops only for a destroyed buffer (`life.rs`), which
    /// nothing uses from then on: Vulkan lets a buffer outlive its memory if it is not used.
    fn free_memory(&self) {
        if !self.freed.swap(true, Relaxed) {
            lock(&self.core.memory).free(&self.core.raw, &self.allocation);
            self.core
                .count(|c| &c.buffer_memory, -(self.allocation.size as isize));
        }
    }
}

/// Frees a destroyed buffer's memory when dropped, from the device's list (`Core::drop_later`).
struct FreeBuffer(Arc<RawBuffer>);

impl Drop for FreeBuffer {
    fn drop(&mut self) {
        self.0.free_memory();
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
            freed: AtomicBool::new(false),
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
    map: Arc<Mapping>,
    /// Destroyed (`destroy`).
    life: Life,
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
        // Mapped when made, in memory the CPU does not see: `unmap` copies the CPU's bytes in.
        let mut wanted = desc.usage;
        if desc.mapped_at_creation && !host {
            wanted |= BufferUsages::COPY_DST;
        }
        let raw = RawBuffer::new(&shared.core, desc.size, usage(wanted), host);
        let seen = !raw.allocation.mapped.is_null();
        // Made by a destroyed device: invalid, and no error says so (`Device::destroy`).
        let life = Life::default();
        if shared.errors.is_lost() {
            life.invalidate();
        }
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
                label: desc.label.map(Into::into),
                map: Arc::new(Mapping::new(desc.mapped_at_creation, host, desc.size)),
                life,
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

    pub(crate) fn life(&self) -> &Life {
        &self.1.life
    }

    /// WebGPU's `destroy`. With `Validation::Full`, its memory is freed once the work submitted so
    /// far is done, and a command buffer that names it is refused (`life.rs`); unless it is mapped
    /// now, as a range of it may still be held. Without it nothing is freed early: the memory
    /// goes with the last handle. Either way, mapping it is an error from now on.
    pub fn destroy(&self) {
        if !self.1.life.destroy() {
            return;
        }
        let unmapped = self.1.map.state() == BufferMapState::Unmapped;
        if unmapped && self.0.core().full.load(SeqCst) {
            let core = self.0.core();
            core.drop_later(Box::new(FreeBuffer(self.0.shared())));
        }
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
    size: u64,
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
        let start = self.buffer.0.allocation.mapped;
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
    /// As `Buffer::take_unzeroed`, for who holds no buffer.
    pub(super) fn take_unzeroed(&self) -> bool {
        !self.zeroed.swap(true, Relaxed)
    }
}
