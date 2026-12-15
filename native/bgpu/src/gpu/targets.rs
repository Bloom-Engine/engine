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

/// A depth, stencil or depth-and-stencil target. `load` and `store` are of the depth; of a format
/// without depth they are not used.
#[derive(Clone, Copy, Debug)]
pub struct DepthTarget<'a> {
    pub view: &'a TextureView,
    pub load: LoadOp<f32>,
    pub store: StoreOp,
    /// Of the stencil, of a format that has one. `None` follows the depth's load: a clear of the
    /// depth clears the stencil to 0, a load (or a read-only depth) loads it; it is stored
    /// (`stencil_ops`).
    pub stencil: Option<(LoadOp<u32>, StoreOp)>,
    /// WebGPU's `depthReadOnly`: the pass tests against the depth and does not write it, and may
    /// sample it. It is loaded and kept, whatever `load` and `store` say.
    pub depth_read_only: bool,
    /// WebGPU's `stencilReadOnly`, as `depth_read_only` for the stencil.
    pub stencil_read_only: bool,
}

impl<'a> DepthTarget<'a> {
    #[inline(always)]
    pub fn new(view: &'a TextureView, load: LoadOp<f32>, store: StoreOp) -> Self {
        Self {
            view,
            load,
            store,
            stencil: None,
            depth_read_only: false,
            stencil_read_only: false,
        }
    }

    /// The depth is read, not written (`depth_read_only`).
    #[inline(always)]
    pub fn read_only_depth(self) -> Self {
        Self {
            depth_read_only: true,
            ..self
        }
    }

    /// The stencil is read, not written (`stencil_read_only`).
    #[inline(always)]
    pub fn read_only_stencil(self) -> Self {
        Self {
            stencil_read_only: true,
            ..self
        }
    }

    /// The depth's load and store as the backends apply them: loaded and kept when read-only.
    #[inline(always)]
    pub fn depth_ops(&self) -> (LoadOp<f32>, StoreOp) {
        match self.depth_read_only {
            true => (LoadOp::Load, StoreOp::Store),
            false => (self.load, self.store),
        }
    }

    /// No aspect of its format is written in the pass: the pass may sample it.
    pub fn read_only(&self) -> bool {
        let format = self.view.texture().format();
        (self.depth_read_only || !format.has_depth_aspect())
            && (self.stencil_read_only || !format.has_stencil_aspect())
    }

    /// The stencil's load and store.
    #[inline(always)]
    pub fn with_stencil(self, load: LoadOp<u32>, store: StoreOp) -> Self {
        Self {
            stencil: Some((load, store)),
            ..self
        }
    }

    /// The stencil's load and store as the backends apply them: `stencil`, or what follows from
    /// the depth's load.
    #[inline(always)]
    pub fn stencil_ops(&self) -> (LoadOp<u32>, StoreOp) {
        if self.stencil_read_only {
            return (LoadOp::Load, StoreOp::Store);
        }
        // Unsaid, it follows what the depth does: loaded when the depth is read-only.
        self.stencil.unwrap_or(match self.depth_ops().0 {
            LoadOp::Clear(_) => (LoadOp::Clear(0), StoreOp::Store),
            LoadOp::Load => (LoadOp::Load, StoreOp::Store),
        })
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

impl DepthTarget<'_> {
    /// The aspects (depth, stencil) the pass holds read-only, of those its format has.
    #[cfg_attr(bloom_webgpu, allow(dead_code))]
    pub(crate) fn read_only_aspects(&self) -> [bool; 2] {
        let format = self.view.texture().format();
        [
            self.depth_read_only && format.has_depth_aspect(),
            self.stencil_read_only && format.has_stencil_aspect(),
        ]
    }
}

/// The aspects (depth, stencil) a pipeline writes, by WebGPU's rule: what a pass that holds
/// one read-only refuses (`writes_read_only`).
#[cfg_attr(bloom_webgpu, allow(dead_code))]
pub(crate) fn writes(
    state: Option<&crate::gpu::DepthStencilState>,
    cull_mode: Option<crate::gpu::Face>,
) -> [bool; 2] {
    state.map_or([false; 2], |state| {
        [
            !state.is_depth_read_only(),
            !state.is_stencil_read_only(cull_mode),
        ]
    })
}

/// What `set_pipeline` reports when a pipeline writes an aspect the pass holds read-only, as
/// WebGPU does (the browser checks it on the web). The pipeline is not set.
#[cfg_attr(bloom_webgpu, allow(dead_code))]
pub(crate) fn writes_read_only(pass: [bool; 2], pipeline: [bool; 2]) -> Option<String> {
    let aspect = match (pass[0] && pipeline[0], pass[1] && pipeline[1]) {
        (true, true) => "depth and stencil",
        (true, false) => "depth",
        (false, true) => "stencil",
        (false, false) => return None,
    };
    Some(format!(
        "set_pipeline: the pipeline writes the {aspect}, which the pass holds read-only"
    ))
}

/// Whether a pipeline of these targets blends with the blend constant: where a pass sets it to
/// WebGPU's 0 before that pipeline draws, if the pass has not set it. Other pipelines leave it
/// unset, so a pass that blends with no constant records nothing for it.
#[cfg_attr(not(any(bloom_vulkan, bloom_d3d12)), allow(dead_code))]
pub(crate) fn uses_blend_constant(targets: &[Option<crate::gpu::ColorTargetState>]) -> bool {
    use crate::gpu::BlendFactor as F;
    let constant = |factor| matches!(factor, F::Constant | F::OneMinusConstant);
    targets
        .iter()
        .flatten()
        .filter_map(|target| target.blend)
        .any(|blend| {
            [blend.color, blend.alpha]
                .iter()
                .any(|c| constant(c.src_factor) || constant(c.dst_factor))
        })
}
