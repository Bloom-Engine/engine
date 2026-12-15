//! A buffer's mapping, the same on Bloom's native backends (Metal, Vulkan, Direct3D 12): its state as
//! WebGPU names it, and the bytes of a buffer mapped when made whose memory the CPU does not see.
//!
//! A buffer with `MAP_READ` or `MAP_WRITE` lives in memory the CPU sees, mapped for its whole life
//! (Metal's shared storage, Direct3D 12's upload and readback heaps, Vulkan's host-visible coherent
//! memory), so mapping it is a matter of waiting for the GPU (`map_async`) and of the state. Any
//! other buffer made with `mapped_at_creation` gets a zeroed copy on the CPU instead, which `unmap`
//! hands to the queue's `write_buffer`: ordered as any other write, and counted as an upload.
//!
//! The browser's backend keeps only the state here: its mapped bytes are the browser's.
//!
//! `map_async` still waits for all the work submitted before it, not only the work that used the
//! buffer (docs/rfc/0004-bgpu.md, section 6, item 1): correct, and slower than it could be.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::sync::Mutex;

/// Where a buffer's mapping is: WebGPU's `GPUBufferMapState`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufferMapState {
    /// Not mapped: the GPU may use it.
    Unmapped,
    /// `map_async` was called and has not called back yet.
    Pending,
    /// Mapped, by `map_async` or when made: the CPU may read or write it.
    Mapped,
}

const UNMAPPED: u8 = 0;
const PENDING: u8 = 1;
const MAPPED: u8 = 2;

/// Kept in the part of a buffer its clones share, so they all see one state.
#[derive(Debug)]
pub(crate) struct Mapping {
    state: AtomicU8,
    /// The CPU's copy of a buffer mapped when made whose memory the CPU does not see.
    made: Mutex<Option<Box<[u8]>>>,
}

impl Mapping {
    /// `seen`: whether the CPU sees the buffer's memory.
    pub(crate) fn new(mapped_at_creation: bool, seen: bool, size: u64) -> Self {
        let made = (mapped_at_creation && !seen).then(|| vec![0; size as usize].into_boxed_slice());
        Self {
            state: AtomicU8::new(if mapped_at_creation { MAPPED } else { UNMAPPED }),
            made: Mutex::new(made),
        }
    }

    pub(crate) fn state(&self) -> BufferMapState {
        match self.state.load(Relaxed) {
            PENDING => BufferMapState::Pending,
            MAPPED => BufferMapState::Mapped,
            _ => BufferMapState::Unmapped,
        }
    }

    /// `map_async` was called.
    pub(crate) fn pending(&self) {
        self.state.store(PENDING, Relaxed);
    }

    /// `map_async` calls back with success. An `unmap` in between wins: the state stays unmapped.
    pub(crate) fn mapped(&self) {
        let _ = self
            .state
            .compare_exchange(PENDING, MAPPED, Relaxed, Relaxed);
    }

    /// `map_async` calls back with an error: unmapped again, as WebGPU has it.
    pub(crate) fn failed(&self) {
        let _ = self
            .state
            .compare_exchange(PENDING, UNMAPPED, Relaxed, Relaxed);
    }

    /// The CPU's copy of a buffer mapped when made, from `at`, `size` bytes: `None` for a buffer
    /// whose memory the CPU sees. Valid until `unmap`.
    pub(crate) fn made_bytes(&self, at: u64, size: u64) -> Option<*mut u8> {
        let mut made = self
            .made
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let bytes = made.as_mut()?;
        assert!(
            at + size <= bytes.len() as u64,
            "gpu: {size} bytes at {at} of a buffer of {}",
            bytes.len()
        );
        Some(unsafe { bytes.as_mut_ptr().add(at as usize) })
    }

    /// Unmapped. The bytes to write to the buffer, for one mapped when made whose memory the CPU
    /// does not see.
    pub(crate) fn unmap(&self) -> Option<Box<[u8]>> {
        self.state.store(UNMAPPED, Relaxed);
        self.made
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
    }
}

/// Bytes of a mapped buffer, to write: a buffer with `MAP_WRITE`, or one mapped when made.
#[derive(Debug)]
pub struct MappedMut<'a>(Bytes<'a>);

#[derive(Debug)]
enum Bytes<'a> {
    Buffer(&'a mut [u8]),
    /// The buffer was not mapped: a validation error was reported, and what is written here goes
    /// nowhere.
    Nowhere(Vec<u8>),
}

impl<'a> MappedMut<'a> {
    /// # Safety
    /// `start` points at `size` bytes that stay valid and unaliased for `'a`.
    pub(crate) unsafe fn new(start: *mut u8, size: u64) -> Self {
        Self(Bytes::Buffer(unsafe {
            std::slice::from_raw_parts_mut(start, size as usize)
        }))
    }

    /// For a buffer that was not mapped, after its validation error.
    pub(crate) fn nowhere(size: u64) -> Self {
        Self(Bytes::Nowhere(vec![0; size as usize]))
    }
}

impl std::ops::Deref for MappedMut<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match &self.0 {
            Bytes::Buffer(bytes) => bytes,
            Bytes::Nowhere(bytes) => bytes,
        }
    }
}

impl std::ops::DerefMut for MappedMut<'_> {
    fn deref_mut(&mut self) -> &mut [u8] {
        match &mut self.0 {
            Bytes::Buffer(bytes) => bytes,
            Bytes::Nowhere(bytes) => bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_buffer_mapped_when_made_is_mapped_until_unmapped() {
        let unseen = Mapping::new(true, false, 16);
        assert_eq!(unseen.state(), BufferMapState::Mapped);
        assert!(unseen.made_bytes(4, 8).is_some());
        let bytes = unseen.unmap().expect("the CPU's copy");
        assert_eq!(&*bytes, &[0; 16]);
        assert_eq!(unseen.state(), BufferMapState::Unmapped);
        assert!(unseen.made_bytes(0, 4).is_none());

        let seen = Mapping::new(true, true, 16);
        assert_eq!(seen.state(), BufferMapState::Mapped);
        assert!(seen.made_bytes(0, 4).is_none());
        assert!(seen.unmap().is_none());
    }

    #[test]
    fn map_async_goes_pending_then_mapped_and_an_unmap_between_wins() {
        let mapping = Mapping::new(false, true, 16);
        assert_eq!(mapping.state(), BufferMapState::Unmapped);
        mapping.pending();
        assert_eq!(mapping.state(), BufferMapState::Pending);
        mapping.mapped();
        assert_eq!(mapping.state(), BufferMapState::Mapped);
        mapping.unmap();
        mapping.pending();
        mapping.unmap();
        mapping.mapped();
        assert_eq!(mapping.state(), BufferMapState::Unmapped);
        mapping.pending();
        mapping.failed();
        assert_eq!(mapping.state(), BufferMapState::Unmapped);
    }
}
