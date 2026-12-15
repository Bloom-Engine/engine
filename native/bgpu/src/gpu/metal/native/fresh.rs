//! New memory reads as zero. A texture is zeroed ahead of the submission that uses
//! it first, unless that writes all of it: one that nothing uses costs no memory.
//! A buffer is zeroed at the next submission.

use super::queue::{Shared, State};
use super::{Texture, TextureView};
use crate::gpu::metal;
use crate::gpu::{LoadOp, StoreOp};
use objc2::rc::{Retained, Weak};
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::*;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// A buffer that must read as zero. What is gone before something is submitted is not kept.
pub struct Zero {
    object: Weak<AnyObject>,
    /// What it points to, to be found by.
    at: *const AnyObject,
}
// Metal's objects may be used from any thread.
unsafe impl Send for Zero {}

/// What recorded commands do first to textures that were fresh then. The order of the
/// submissions decides, not that of the recording, so it is only acted on there.
#[derive(Debug, Default)]
pub struct FirstUses(Vec<(Texture, First)>);

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum First {
    /// Reads it, or writes part of it.
    Use,
    WriteAll,
}

impl FirstUses {
    #[inline(always)]
    pub fn add(&mut self, texture: &Texture, first: First) {
        if texture.is_fresh() {
            self.add_fresh(texture, first);
        }
    }

    #[cold]
    fn add_fresh(&mut self, texture: &Texture, first: First) {
        if !self.0.iter().any(|(known, _)| known == texture) {
            self.0.push((texture.clone(), first));
        }
    }

    #[inline(always)]
    pub fn add_target<V>(&mut self, view: &TextureView, load: LoadOp<V>, store: StoreOp) {
        let texture = view.texture();
        if texture.is_fresh() {
            let first = match (load, store) {
                // Nothing of it is kept: still fresh.
                (LoadOp::Clear(_), StoreOp::Discard) => return,
                (LoadOp::Clear(_), StoreOp::Store) if texture.is_one_image() => First::WriteAll,
                _ => First::Use,
            };
            self.add_fresh(texture, first);
        }
    }

    #[inline(always)]
    pub fn add_group(&mut self, fresh: &Option<std::sync::Arc<FreshGroup>>) {
        if let Some(group) = fresh {
            if !group.settled.load(Relaxed) {
                self.add_unsettled(group);
            }
        }
    }

    #[cold]
    fn add_unsettled(&mut self, group: &FreshGroup) {
        let mut settled = true;
        for texture in &group.textures {
            if texture.is_fresh() {
                settled = false;
                self.add_fresh(texture, First::Use);
            }
        }
        group.settled.store(settled, Relaxed);
    }
}

/// The textures of a bind group that were fresh when it was made.
#[derive(Debug)]
pub struct FreshGroup {
    textures: Vec<Texture>,
    settled: AtomicBool,
}

impl FreshGroup {
    pub fn new(textures: Vec<Texture>) -> Option<std::sync::Arc<Self>> {
        let settled = AtomicBool::new(false);
        (!textures.is_empty()).then(|| std::sync::Arc::new(Self { textures, settled }))
    }
}

impl State {
    /// Ahead of the commands these are the first uses of.
    pub fn settle(&mut self, shared: &Shared, uses: FirstUses) {
        for (texture, first) in uses.0 {
            self.settle_one(shared, &texture, first);
        }
    }

    pub fn settle_one(&mut self, shared: &Shared, texture: &Texture, first: First) {
        // Under the lock: settled once.
        if !texture.is_fresh() {
            return;
        }
        if first == First::Use {
            self.fill(shared, texture, &shared.zeros);
        }
        texture.settled();
    }

    fn fill(&mut self, shared: &Shared, texture: &Texture, with: &metal::Buffer) {
        let uploads = self.uploads(shared);
        let (commands, blit) = (&uploads.commands, &mut uploads.blit);
        metal::zero_texture(commands, blit, with, texture.raw(), &texture.desc());
    }

    /// All buffers that are new and were not written to read as zero from here on.
    pub fn zero_buffers(&mut self, shared: &Shared) {
        for zero in std::mem::take(&mut self.zeros) {
            self.zero(shared, zero);
        }
    }

    /// Before something is written to the buffer.
    pub fn zero_first(&mut self, shared: &Shared, buffer: *const AnyObject) {
        // What is written to at once was made last.
        if let Some(found) = self.zeros.iter().rposition(|zero| zero.at == buffer) {
            let zero = self.zeros.remove(found);
            self.zero(shared, zero);
        }
    }

    fn zero(&mut self, shared: &Shared, zero: Zero) {
        let Some(object) = zero.object.load() else {
            return;
        };
        let uploads = self.uploads(shared);
        // It is what it was made as.
        let buffer: Retained<ProtocolObject<dyn MTLBuffer>> =
            unsafe { Retained::cast_unchecked(object) };
        metal::zero_buffer(&uploads.commands, &mut uploads.blit, &buffer.into());
    }
}

/// Bytes of new memory after which what was dropped meanwhile is freed if it can be.
const SWEEP: usize = 16 << 20;

impl Shared {
    pub fn zero_later(&self, buffer: &metal::Buffer) {
        self.state().zeros.push(Zero {
            object: Weak::new(buffer.as_object()),
            at: buffer.as_object(),
        });
    }

    /// A renderer that replaces its targets before it draws should not hold both.
    pub fn made(&self, bytes: usize) {
        let mut state = self.state();
        state.made += bytes;
        if state.made > SWEEP {
            state.made = 0;
            drop(state);
            self.sweep();
        }
    }

    /// Garbage, so that whatever reads the texture before it is zeroed shows it.
    /// Metal's new memory mostly happens to be zero.
    #[cfg(feature = "unwritten-check")]
    pub fn spoil(&self, texture: &Texture) {
        static GARBAGE: std::sync::OnceLock<metal::Buffer> = std::sync::OnceLock::new();
        let garbage = GARBAGE.get_or_init(|| {
            let options = MTLResourceOptions::StorageModeShared;
            let buffer = self.raw.newBufferWithLength_options(metal::ZEROS, options);
            let buffer = metal::Buffer::from(buffer.expect("gpu: memory for garbage"));
            let bytes = buffer.contents().as_ptr().cast::<u8>();
            unsafe { std::ptr::write_bytes(bytes, 0x7b, metal::ZEROS) };
            buffer
        });
        // Multisampled ones are only ever cleared to zero.
        if texture.sample_count() == 1 {
            self.state().fill(self, texture, garbage);
        }
    }
}
