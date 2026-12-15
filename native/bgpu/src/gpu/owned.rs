//! Passes that do not borrow their encoder (wgpu's `forget_lifetime`), for a WebGPU-API program
//! that keeps a pass as an object of its own: the pass owns the encoder until it ends, and `end`
//! gives it back. wgpu locks the encoder at run time instead; here the type does, so the
//! renderer's passes, which borrow, pay nothing, and every backend has it without code of its own.
//! A layer that offers WebGPU's encoder keeps it in a slot that is empty while a pass is open, and
//! reports a call on the encoder then as WebGPU's "encoder is locked" error.
//!
//! The pass is made from the encoder in a box and lives no longer than it (`Drop`, `end`). It is
//! reached only in `with`, whose closure must work for every lifetime, so it cannot keep the pass
//! beyond the call. It can swap in only a pass that outlives every lifetime, one that borrows a
//! leaked `&'static mut` encoder: harmless, since the pass swapped out is then dropped within the
//! call, while the box still lives, and the one swapped in borrows nothing the box holds. A panic
//! in `begin`, or in the pass's own drop when it ends, frees the box all the same (`Boxed`).

use super::{CommandEncoder, ComputePass, RenderPass};
use std::mem::ManuallyDrop;

/// A render pass that owns its encoder (`CommandEncoder::into_render_pass`). `Send` where the
/// backend's pass and encoder are (`Owner`), so a layer may keep it in a `Mutex`.
pub struct OwnedRenderPass {
    pass: ManuallyDrop<RenderPass<'static>>,
    encoder: Owner<CommandEncoder>,
}

/// A compute pass that owns its encoder (`CommandEncoder::into_compute_pass`).
pub struct OwnedComputePass {
    pass: ManuallyDrop<ComputePass<'static>>,
    encoder: Owner<CommandEncoder>,
}

/// The boxed encoder a pass owns, as a pointer, since the pass borrows it.
#[derive(Clone, Copy)]
struct Owner<E>(*mut E);

// SAFETY: the box is the pass's alone (`into_*_pass` makes it, `ends` frees it) and nothing else
// points into it but the pass beside it; moved to another thread, both go. So the pass may move
// if the encoder may: the owned pass is `Send` exactly when this and its backend pass are.
unsafe impl<E: Send> Send for Owner<E> {}

impl CommandEncoder {
    /// A render pass begun by `begin` (`begin_render`, `begin_render_occluded`), owning the
    /// encoder until it ends: `encoder.into_render_pass(|e| e.begin_render(&targets))`.
    pub fn into_render_pass(
        self,
        begin: impl for<'e> FnOnce(&'e mut CommandEncoder) -> RenderPass<'e>,
    ) -> OwnedRenderPass {
        let boxed = Boxed(Box::into_raw(Box::new(self)));
        // SAFETY: the box is freed only after the pass has been dropped (`ends`), or by `boxed`
        // if `begin` panics, after what it made.
        let pass = begin(unsafe { &mut *boxed.0 });
        let pass = unsafe { std::mem::transmute::<RenderPass<'_>, RenderPass<'static>>(pass) };
        OwnedRenderPass {
            pass: ManuallyDrop::new(pass),
            encoder: Owner(boxed.keep()),
        }
    }

    /// A compute pass begun by `begin`, owning the encoder until it ends.
    pub fn into_compute_pass(
        self,
        begin: impl for<'e> FnOnce(&'e mut CommandEncoder) -> ComputePass<'e>,
    ) -> OwnedComputePass {
        let boxed = Boxed(Box::into_raw(Box::new(self)));
        // SAFETY: as in `into_render_pass`.
        let pass = begin(unsafe { &mut *boxed.0 });
        let pass = unsafe { std::mem::transmute::<ComputePass<'_>, ComputePass<'static>>(pass) };
        OwnedComputePass {
            pass: ManuallyDrop::new(pass),
            encoder: Owner(boxed.keep()),
        }
    }
}

/// The boxed encoder while nothing else frees it: a panic before `keep` frees it here.
struct Boxed(*mut CommandEncoder);

impl Boxed {
    /// Its pointer, for what frees it from here on.
    fn keep(self) -> *mut CommandEncoder {
        ManuallyDrop::new(self).0
    }
}

impl Drop for Boxed {
    fn drop(&mut self) {
        // SAFETY: from `Box::into_raw`; dropped only by unwinding, after what borrowed it.
        drop(unsafe { Box::from_raw(self.0) });
    }
}

/// Ends `pass`, then takes back the encoder it was made from. If the pass's drop panics, the
/// encoder is freed all the same.
///
/// SAFETY: `encoder` is from `Box::into_raw`, `pass` borrows it, and neither is used again.
unsafe fn ends<P>(pass: &mut ManuallyDrop<P>, encoder: *mut CommandEncoder) -> CommandEncoder {
    let boxed = Boxed(encoder);
    unsafe {
        ManuallyDrop::drop(pass);
        *Box::from_raw(boxed.keep())
    }
}

impl OwnedRenderPass {
    /// Records into the pass: `pass.with(|p| p.draw(0..3, 0..1))`.
    #[inline(always)]
    pub fn with<R>(&mut self, record: impl for<'p> FnOnce(&mut RenderPass<'p>) -> R) -> R {
        record(&mut *self.pass)
    }

    /// Ends the pass and gives back its encoder.
    pub fn end(self) -> CommandEncoder {
        let mut this = ManuallyDrop::new(self);
        // Read first: `&mut this.pass` borrows all of `this`, through `DerefMut`.
        let encoder = this.encoder.0;
        // SAFETY: `this` is not dropped, so neither is used again.
        unsafe { ends(&mut this.pass, encoder) }
    }
}

impl Drop for OwnedRenderPass {
    /// Not ended: the pass ends and the encoder is dropped with it, never submitted.
    fn drop(&mut self) {
        // SAFETY: drop runs once.
        drop(unsafe { ends(&mut self.pass, self.encoder.0) });
    }
}

impl OwnedComputePass {
    /// Records into the pass: `pass.with(|p| p.dispatch_workgroups(1, 1, 1))`.
    #[inline(always)]
    pub fn with<R>(&mut self, record: impl for<'p> FnOnce(&mut ComputePass<'p>) -> R) -> R {
        record(&mut *self.pass)
    }

    /// Ends the pass and gives back its encoder.
    pub fn end(self) -> CommandEncoder {
        let mut this = ManuallyDrop::new(self);
        let encoder = this.encoder.0;
        // SAFETY: as in `OwnedRenderPass::end`.
        unsafe { ends(&mut this.pass, encoder) }
    }
}

impl Drop for OwnedComputePass {
    fn drop(&mut self) {
        // SAFETY: drop runs once.
        drop(unsafe { ends(&mut self.pass, self.encoder.0) });
    }
}

impl std::fmt::Debug for OwnedRenderPass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OwnedRenderPass")
    }
}

impl std::fmt::Debug for OwnedComputePass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OwnedComputePass")
    }
}
