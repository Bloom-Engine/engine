//! Split screen: two to four 3D views in one frame, each with its own camera,
//! drawn into its own rectangle of the window, then ONE 2D overlay across the
//! whole window (each player's HUD goes into its rectangle).
//!
//! # Design
//!
//! The deferred pipeline renders one view per pass of the frame graph. With a
//! view count of 2..4 the engine runs the whole graph once per view
//! (`Engine::end_frame`), each run with its own camera and its own command
//! buffer submission, so every `queue.write_buffer` a view makes (camera, scene
//! node and per-draw uniforms, lights, shadow cascades) lands before that
//! view's passes and after the previous view's. The swapchain frame is acquired
//! by the first view and presented after the last.
//!
//! - **Layout** is fixed by the count: 2 = top and bottom halves, 3 and 4 =
//!   quarters (row-major: top-left, top-right, bottom-left, bottom-right; with
//!   3 the bottom-right quarter is left to the game's 2D overlay).
//! - **Sizes**: every internal target (G-buffer, HDR, bloom, SSAO, the
//!   output-resolution post chain) is sized to ONE view (`pipeline_size`), not
//!   the window, so four quarters cost about what one full-window frame does,
//!   plus the per-view fixed passes. `render_scale` applies on top.
//! - **Post effects per view**: bloom, tonemap, exposure, vignette, colour
//!   grade, fog, SSAO (without its temporal accumulation), shadows (cascades fit
//!   to each view's camera) and DoF run per view. Effects that need a history of
//!   the SAME view are off while split: TAA (the plain upscale is used), SSR,
//!   SSGI, motion blur, and the occlusion culler (its readback belongs to the
//!   previous frame's camera). Their settings are restored when the count goes
//!   back to 0, and they are kept untouched in the meantime (the frame only
//!   masks them).
//! - **Draws**: retained scene nodes are re-prepared per view. Immediate draws
//!   (`drawModel`, material and instanced draws, the immediate 3D batch) are
//!   world-space and recorded once; their baked clip matrices are re-derived for
//!   each view from the model matrix each draw already carries.
//! - **Render to texture** (`beginTextureMode`) ignores the split: that frame
//!   renders view 0 only.
//!
//! A game that never sets a view count takes none of these paths.

use super::draw2d::FrameTarget;
use super::types::Uniforms3D;
use super::{mat4_multiply, Renderer, MODEL_UNIFORM_STRIDE};
use crate::gpu;

pub const MAX_SPLIT_VIEWS: usize = 4;

#[derive(Clone, Copy)]
pub struct SplitCamera {
    pub pos: [f32; 3],
    pub target: [f32; 3],
    pub up: [f32; 3],
    pub fovy: f32,
    pub projection: f32,
    pub set: bool,
}

impl Default for SplitCamera {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 10.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fovy: 45.0,
            projection: 0.0,
            set: false,
        }
    }
}

/// Feature flags the split frame masks, saved before the first view and put
/// back after the last.
#[derive(Clone, Copy, Default)]
pub struct SplitMasked {
    taa: bool,
    ssr: bool,
    ssgi: bool,
    motion_blur: bool,
}

#[derive(Default)]
pub struct SplitState {
    /// 0 = off (one view, the classic path). 2..4 = that many views.
    pub count: u32,
    pub cameras: [SplitCamera; MAX_SPLIT_VIEWS],
    /// Inside a split frame: the view being rendered.
    pub active: bool,
    pub index: u32,
    /// The swapchain frame, from the first view's acquire to the last view's present.
    pub(super) held_output: Option<FrameTarget>,
    /// The beginMode3D camera of this frame (fallback for a view whose camera was never set).
    pub(super) user_camera: SplitCamera,
    pub(super) masked: SplitMasked,
}

impl Renderer {
    /// Columns and rows of the layout for `count` views.
    fn split_grid(count: u32) -> (u32, u32) {
        match count {
            2 => (1, 2),
            3 | 4 => (2, 2),
            _ => (1, 1),
        }
    }

    pub fn split_view_count(&self) -> u32 {
        self.split.count
    }

    /// Size of every internal render target and of one view's projection:
    /// the surface while not split, one view's rectangle while split.
    pub(crate) fn pipeline_size(&self) -> (u32, u32) {
        let (sw, sh) = (self.surface_config.width, self.surface_config.height);
        if self.split.count < 2 {
            return (sw, sh);
        }
        let (cols, rows) = Self::split_grid(self.split.count);
        ((sw / cols).max(1), (sh / rows).max(1))
    }

    /// View `i`'s rectangle in surface pixels (x, y, w, h).
    pub(crate) fn split_view_rect_px(&self, i: u32) -> (u32, u32, u32, u32) {
        let (pw, ph) = self.pipeline_size();
        let (cols, _) = Self::split_grid(self.split.count);
        let col = i % cols;
        let row = i / cols;
        (col * pw, row * ph, pw, ph)
    }

    /// View `i`'s rectangle in logical points (the 2D overlay's units): x, y, w, h.
    pub fn split_view_rect_logical(&self, i: u32) -> [f32; 4] {
        let lw = self.logical_width as f32;
        let lh = self.logical_height as f32;
        let (cols, rows) = Self::split_grid(self.split.count);
        if self.split.count < 2 || i >= self.split.count {
            return [0.0, 0.0, lw, lh];
        }
        let w = lw / cols as f32;
        let h = lh / rows as f32;
        [(i % cols) as f32 * w, (i / cols) as f32 * h, w, h]
    }

    /// 0 or 1 = one view (default). 2..4 = that many. Rebuilds the render
    /// targets at the new view size when the count changes.
    pub fn set_split_view_count(&mut self, n: u32) {
        let n = if n < 2 {
            0
        } else {
            n.min(MAX_SPLIT_VIEWS as u32)
        };
        if n == self.split.count {
            return;
        }
        self.split.count = n;
        self.reset_temporal_history();
        let (w, h) = self.native_size();
        let (lw, lh) = (self.logical_width, self.logical_height);
        self.resize(w, h, lw, lh);
    }

    pub fn set_split_view_camera(&mut self, i: u32, cam: SplitCamera) {
        if (i as usize) < MAX_SPLIT_VIEWS {
            self.split.cameras[i as usize] = SplitCamera { set: true, ..cam };
        }
    }

    pub(super) fn split_camera(&self, i: u32) -> SplitCamera {
        let c = self.split.cameras[i as usize];
        if c.set {
            c
        } else {
            self.split.user_camera
        }
    }

    pub(super) fn camera_projection(&self, camera: SplitCamera) -> [[f32; 4]; 4] {
        let (pw, ph) = self.pipeline_size();
        let aspect = pw as f32 / ph.max(1) as f32;
        let (near, far) = (self.camera_near, self.camera_far);
        if camera.projection < 0.5 {
            super::mat4_perspective(camera.fovy.to_radians(), aspect, near, far)
        } else {
            let top = camera.fovy / 2.0;
            super::mat4_ortho(-top * aspect, top * aspect, -top, top, near, far)
        }
    }

    /// Remember the game's beginMode3D camera (fallback for unset views).
    pub(super) fn split_note_user_camera(&mut self, cam: SplitCamera) {
        self.split.user_camera = SplitCamera { set: true, ..cam };
    }

    /// Before the first view: mask the history-bound effects.
    pub fn split_frame_begin(&mut self) {
        self.split.masked = SplitMasked {
            taa: self.taa_enabled,
            ssr: self.ssr_enabled,
            ssgi: self.ssgi_enabled,
            motion_blur: self.motion_blur_enabled,
        };
        self.taa_enabled = false;
        self.ssr_enabled = false;
        self.ssgi_enabled = false;
        self.motion_blur_enabled = false;
        self.taa_history_valid = false;
        self.ssr_history_valid = false;
        self.probe_history_valid = false;
        self.split.active = true;
        self.split.index = 0;
    }

    /// After the last view: unmask (the game's settings stay as it set them).
    pub fn split_frame_end(&mut self) {
        let m = self.split.masked;
        self.taa_enabled = m.taa;
        self.ssr_enabled = m.ssr;
        self.ssgi_enabled = m.ssgi;
        self.motion_blur_enabled = m.motion_blur;
        self.split.active = false;
        self.split.index = 0;
        // a frame that ended early (lost swapchain) must not keep a frame
        if let Some(out) = self.split.held_output.take() {
            self.present_frame(out);
        }
    }

    /// Point the renderer at view `i`: its camera, the clip matrices of the
    /// frame's immediate draws re-derived for it, a fresh SSAO accumulation.
    pub fn split_view_begin(&mut self, i: u32) {
        self.split.index = i;
        let c = self.split_camera(i);
        self.begin_mode_3d(
            c.pos[0],
            c.pos[1],
            c.pos[2],
            c.target[0],
            c.target[1],
            c.target[2],
            c.up[0],
            c.up[1],
            c.up[2],
            c.fovy,
            c.projection,
        );
        self.render_mode = super::RenderMode::ScreenSpace;
        // no history across views: zero velocity, SSAO from this view alone
        self.velocity_ref_vp = self.current_vp_matrix;
        self.prev_vp_matrix = self.current_vp_matrix;
        self.material_system
            .set_velocity_reference_vp(self.current_vp_matrix);
        self.ssao_history_frame = 0;
        self.split_rebake_draws();
    }

    pub(crate) fn split_is_last_view(&self) -> bool {
        !self.split.active || self.split.index + 1 >= self.split.count
    }

    /// Recompute the camera-dependent words of every staged draw uniform for
    /// the current view: cached models and material draws (pool scratches,
    /// flushed in end_frame_with_scene).
    fn split_rebake_draws(&mut self) {
        let vp = self.current_vp_matrix;
        let size = std::mem::size_of::<Uniforms3D>();
        for slot in 0..self.next_model_uniform_slot {
            let off = slot * MODEL_UNIFORM_STRIDE;
            if self.model_uniform_scratch.len() < off + size {
                break;
            }
            let mut u: Uniforms3D =
                bytemuck::pod_read_unaligned(&self.model_uniform_scratch[off..off + size]);
            // skinned draws carry the bare view-projection (joints hold the placement)
            let mvp = if u.misc[1] > 0.5 {
                vp
            } else {
                mat4_multiply(vp, u.model)
            };
            u.mvp = mvp;
            u.prev_mvp = mvp;
            self.model_uniform_scratch[off..off + size].copy_from_slice(bytemuck::bytes_of(&u));
        }
        // immediate 3D batch: written by begin_mode_3d above with this view's vp
        self.material_system.split_rebake(vp);
    }
}

impl Renderer {
    /// How the final composite opens the window's frame: the first view (and
    /// every unsplit frame) clears it, later views keep what is there.
    pub(super) fn split_output_load(&self) -> gpu::LoadOp<gpu::Color> {
        if self.split.active && self.split.index > 0 {
            gpu::LoadOp::Load
        } else {
            gpu::LoadOp::Clear(gpu::Color::TRANSPARENT)
        }
    }

    /// Confine the final composite to the current view's rectangle (no-op unsplit).
    pub(super) fn split_output_viewport(&self, pass: &mut gpu::RenderPass<'_>) {
        if !self.split.active {
            return;
        }
        let (x, y, w, h) = self.split_view_rect_px(self.split.index);
        pass.set_viewport(x as f32, y as f32, w as f32, h as f32, 0.0, 1.0);
        pass.set_scissor_rect(x, y, w, h);
    }
}
