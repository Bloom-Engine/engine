//! Passes that do not borrow their encoder (wgpu's `forget_lifetime`), for a WebGPU-API program
//! that keeps a pass as an object of its own: the pass owns the encoder until it ends, and `end`
//! gives it back. wgpu locks the encoder at run time instead; here the type does, so the
//! renderer's passes, which borrow, pay nothing, and every backend has it without code of its own.
//! A layer that offers WebGPU's encoder keeps it in a slot that is empty while a pass is open, and
//! reports a call on the encoder then as WebGPU's "encoder is locked" error.
//!
//! The pass is made from the encoder in a box and lives no longer than it (`Drop`, `end`). It is
//! reached only in `with`, whose closure must work for every lifetime: it cannot keep the pass,
//! nor swap another into its place, so the pass cannot outlive or leave the box.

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
        let encoder = Box::into_raw(Box::new(self));
        // SAFETY: the box is freed only after the pass has been dropped (`ends`).
        let pass = begin(unsafe { &mut *encoder });
        let pass = unsafe { std::mem::transmute::<RenderPass<'_>, RenderPass<'static>>(pass) };
        OwnedRenderPass {
            pass: ManuallyDrop::new(pass),
            encoder: Owner(encoder),
        }
    }

    /// A compute pass begun by `begin`, owning the encoder until it ends.
    pub fn into_compute_pass(
        self,
        begin: impl for<'e> FnOnce(&'e mut CommandEncoder) -> ComputePass<'e>,
    ) -> OwnedComputePass {
        let encoder = Box::into_raw(Box::new(self));
        // SAFETY: as in `into_render_pass`.
        let pass = begin(unsafe { &mut *encoder });
        let pass = unsafe { std::mem::transmute::<ComputePass<'_>, ComputePass<'static>>(pass) };
        OwnedComputePass {
            pass: ManuallyDrop::new(pass),
            encoder: Owner(encoder),
        }
    }
}

/// Ends `pass`, then takes back the encoder it was made from.
///
/// SAFETY: `encoder` is from `Box::into_raw`, `pass` borrows it, and neither is used again.
unsafe fn ends<P>(pass: &mut ManuallyDrop<P>, encoder: *mut CommandEncoder) -> CommandEncoder {
    unsafe {
        ManuallyDrop::drop(pass);
        *Box::from_raw(encoder)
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
