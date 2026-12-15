//! Buffers and textures destroyed before their last handle drops (`destroy`, WebGPU's).
//!
//! With `Validation::Full` a destroyed object's memory is freed early, through the device's list of
//! dropped objects, so after the work submitted so far and while no encoder is open, as a drop is.
//! That keeps it for the command buffers recorded before. A command recorded after that names it
//! is a recording error, so its command buffer is invalid (`DeviceErrors::uses`); and a command
//! buffer recorded before, submitted after, is refused at the submit, as WebGPU refuses one that
//! uses a destroyed object (`Uses`). So no command that names freed memory reaches the GPU.
//!
//! Without it, `destroy` frees nothing early: it marks the object, and mapping it is an error. The
//! memory goes with the last handle, as before, and the renderer pays nothing.

use std::sync::atomic::{AtomicU8, Ordering::AcqRel, Ordering::Acquire, Ordering::Release};
use std::sync::Arc;

/// Whether a buffer or texture is destroyed, or invalid from the start (`feature_check.rs`),
/// shared by its handles. Either way it may not be used.
#[derive(Clone, Debug, Default)]
pub(crate) struct Life(Arc<AtomicU8>);

const ALIVE: u8 = 0;
const DESTROYED: u8 = 1;
const INVALID: u8 = 2;

impl Life {
    /// Marks it destroyed: true the first time, and not for an invalid object, whose memory goes
    /// with its last handle.
    pub fn destroy(&self) -> bool {
        let swapped = self.0.compare_exchange(ALIVE, DESTROYED, AcqRel, Acquire);
        swapped.is_ok()
    }

    /// Made invalid: a validation error when made, and every use after.
    #[cfg_attr(bloom_d3d12, allow(dead_code))]
    pub fn invalidate(&self) {
        self.0.store(INVALID, Release);
    }

    /// Invalid from the start: its creation was refused, and it may stand in with another format
    /// or size (`feature_check::instead`), so no command may name it, with or without `Full`.
    pub fn invalid(&self) -> bool {
        self.0.load(Acquire) == INVALID
    }

    /// Destroyed or invalid: it may not be used.
    pub fn destroyed(&self) -> bool {
        self.0.load(Acquire) != ALIVE
    }

    /// Why it may not be used, for messages: "<what> is destroyed".
    pub fn why(&self) -> &'static str {
        match self.0.load(Acquire) {
            INVALID => "is invalid (its creation was refused)",
            _ => "is destroyed",
        }
    }
}

/// The buffers and textures a command buffer names, kept with `Validation::Full` only: one
/// destroyed by the time it is submitted makes it refused.
#[derive(Debug, Default)]
pub(crate) struct Uses(Vec<Life>);

impl Uses {
    pub fn add(&mut self, life: &Life) {
        // The same object named again and again (a vertex buffer per draw) is kept once in a row.
        if !self
            .0
            .last()
            .is_some_and(|last| Arc::ptr_eq(&last.0, &life.0))
        {
            self.0.push(life.clone());
        }
    }

    pub fn destroyed(&self) -> bool {
        self.0.iter().any(Life::destroyed)
    }
}

/// The lives of the buffers and textures `desc` names, for its bind group (`Validation::Full`).
/// Also under an external backend: the base it is built over calls it.
#[cfg(not(bloom_webgpu))]
pub(crate) fn lives(desc: &crate::gpu::BindGroupDescriptor<'_>) -> Box<[Life]> {
    use crate::gpu::BindingResource as R;
    let mut lives = Vec::new();
    for entry in desc.entries {
        match &entry.resource {
            R::Buffer(binding) => lives.push(binding.buffer.life().clone()),
            R::TextureView(view) => lives.push(view.texture().life().clone()),
            R::TextureViewArray(views) => {
                lives.extend(views.iter().map(|view| view.texture().life().clone()))
            }
            _ => {}
        }
    }
    lives.into()
}
