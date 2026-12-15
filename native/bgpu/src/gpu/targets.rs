//! What a render pass draws into, described on the stack where the pass begins.

use super::{Color, Label, RenderPassTimestampWrites, TextureView};

/// What a target holds when the pass begins.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LoadOp<V> {
    Clear(V),
    Load,
}

/// What becomes of it when the pass ends. On a tiled GPU `Discard` saves
/// writing the target to memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreOp {
    Store,
    Discard,
}

#[derive(Clone, Copy, Debug)]
pub struct ColorTarget<'a> {
    pub view: &'a TextureView,
    pub load: LoadOp<Color>,
    /// Of `view`. With a resolve target, `Discard` still resolves: only the samples are not kept.
    pub store: StoreOp,
    /// A view of one sample a texel, same format and size, that the samples of a multisampled
    /// `view` are averaged into when the pass ends: WebGPU's `resolveTarget`.
    pub resolve_target: Option<&'a TextureView>,
}

impl<'a> ColorTarget<'a> {
    /// Both ends are always said: there is no default to forget `Discard` in.
    #[inline(always)]
    pub fn new(view: &'a TextureView, load: LoadOp<Color>, store: StoreOp) -> Self {
        Self {
            view,
            load,
            store,
            resolve_target: None,
        }
    }

    /// Resolves the multisampled `view` into `resolve` when the pass ends.
    #[inline(always)]
    pub fn with_resolve_target(self, resolve: &'a TextureView) -> Self {
        Self {
            resolve_target: Some(resolve),
            ..self
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DepthTarget<'a> {
    pub view: &'a TextureView,
    pub load: LoadOp<f32>,
    pub store: StoreOp,
}

impl<'a> DepthTarget<'a> {
    #[inline(always)]
    pub fn new(view: &'a TextureView, load: LoadOp<f32>, store: StoreOp) -> Self {
        Self { view, load, store }
    }
}

/// The targets of one render pass. Nothing keeps them: a backend that needs an
/// object for them (a Vulkan framebuffer) finds it by the views' identity.
#[derive(Clone, Debug)]
pub struct RenderTargets<'a> {
    pub label: Label<'a>,
    /// By slot, at most `MAX_COLOR_TARGETS`. `None` leaves a slot empty that
    /// the pipelines' layout has.
    pub color: &'a [Option<ColorTarget<'a>>],
    pub depth: Option<DepthTarget<'a>>,
    pub timestamps: Option<RenderPassTimestampWrites<'a>>,
}

pub(super) const MAX_COLOR_TARGETS: usize = 8;
