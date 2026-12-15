//! Traced room light, step 1b: the first bounce by rays (docs: room light by rays, section 2).
//!
//! With `set_traced_gi` on and a hardware ray scene, the path tracer runs in a fourth mode of its
//! own, the traced diffuse (kernel mode 3), in the place of the SSGI probes: half resolution (the
//! SSGI target's grid), one cosine ray a pixel from the G-buffer surface; on a miss the
//! environment the forward pass lights with (the one sky source, 7.2); on a hit the sun through a
//! shadow ray and the point lights, times the hit's textured albedo and vertex colour, and one
//! further bounce. Its realtime accumulation (reprojection on the velocity target) and depth-guided
//! a-trous filter are the path tracer's own; the result, irradiance over pi with no albedo in it,
//! is written to the SSGI target, which the composite multiplies by the albedo target. The frame
//! stays the raster's (`pt_owns_frame` is false): the forward pass gives its diffuse sky up
//! (`traced_gi_flag`), direct light and specular are untouched.
//!
//! The path tracer proper (`set_path_tracing`) wins: while it owns the frame this mode is off.

use super::*;
use crate::gpu;

impl Renderer {
    /// The traced diffuse is asked for and the hardware can carry it: SSGI on, ray queries.
    pub(super) fn traced_gi_wanted(&self) -> bool {
        self.traced_gi && self.ssgi_enabled && self.pt_supported()
    }

    /// The path tracer's kernel is needed this frame, as the frame (`pt_active`) or as the traced
    /// diffuse: its ray-scene geometry and pipelines are kept ready for either.
    pub(super) fn pt_kernel_wanted(&self) -> bool {
        self.pt_active() || self.traced_gi_wanted()
    }

    /// The path tracer runs as the traced diffuse this frame, in the SSGI pass's place.
    pub(super) fn traced_gi_pt(&self) -> bool {
        self.traced_gi_wanted()
            && !self.pt_active()
            && self.pt_pipeline.is_some()
            && self.pt_atrous_mid_pipeline.is_some()
            && self.pt_atrous_final_pipeline.is_some()
    }

    /// The lighting uniform's `bounce_terms.w`, bits: 1 = the traced term carries the diffuse sky
    /// (`traced_gi_flag`), 2 = the forward IBL specular is left out (`set_env_specular`).
    pub(super) fn bounce_terms_w(&self) -> f32 {
        self.traced_gi_flag() + if self.env_specular_off { 2.0 } else { 0.0 }
    }

    /// Whether the forward pass adds the environment's specular (on by default). Off, a surface
    /// reflects no sky or IBL at all: for measuring the diffuse light alone (the golden test
    /// room), and until traced room light occludes the specular too (ROOMLIGHT 7.3), the forward
    /// specular reflects open sky in a shut room.
    pub fn set_env_specular(&mut self, on: bool) {
        self.env_specular_off = !on;
        self.lighting_uniforms.bounce_terms[3] = self.bounce_terms_w();
    }

    /// The SSGI target's size: the traced diffuse's grid (it writes one texel a trace texel).
    pub(super) fn traced_gi_grid(&self) -> (u32, u32) {
        let t = &self.ssgi_rt_textures[0];
        (t.width(), t.height())
    }

    /// Whether the camera jumped since the traced diffuse's last frame: more than a metre, or a
    /// turn of more than about 30 degrees (the view rotations' Frobenius distance over 0.7). A
    /// cut leaves the history nothing of the new view, and the kernel's reprojection, neighbour
    /// seeding and surface-flip paths would borrow the old view's light for texels that only
    /// line up by screen position and depth: a shut room seen after the plaza kept the plaza's
    /// light for tens of frames. So a cut resets it (ROOMLIGHT 3: about 8-15 noisy frames).
    pub(super) fn traced_gi_camera_cut(&mut self) -> bool {
        let pos = self.current_camera_pos;
        let v = self.current_view_matrix;
        let rot = [
            [v[0][0], v[0][1], v[0][2]],
            [v[1][0], v[1][1], v[1][2]],
            [v[2][0], v[2][1], v[2][2]],
        ];
        let cut = match self.pt_gi_prev_cam.replace((pos, rot)) {
            None => false,
            Some((p, r)) => {
                let moved: f32 = (0..3).map(|i| (pos[i] - p[i]).powi(2)).sum();
                let turned: f32 = (0..3)
                    .flat_map(|i| (0..3).map(move |j| (i, j)))
                    .map(|(i, j)| (rot[i][j] - r[i][j]).powi(2))
                    .sum();
                moved > 1.0 || turned > 0.49
            }
        };
        cut
    }
}

/// The path tracer's sky for the traced diffuse (bindings 23 and 24 of its group): the
/// environment the forward pass lights with (`traced_sky_view`) and a filtering sampler.
pub(super) fn pt_sky_layout_entries() -> [gpu::BindGroupLayoutEntry; 2] {
    [
        gpu::BindGroupLayoutEntry {
            binding: 23,
            visibility: gpu::ShaderStages::COMPUTE,
            ty: gpu::BindingType::Texture {
                sample_type: gpu::TextureSampleType::Float { filterable: true },
                view_dimension: gpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        gpu::BindGroupLayoutEntry {
            binding: 24,
            visibility: gpu::ShaderStages::COMPUTE,
            ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
            count: None,
        },
    ]
}
