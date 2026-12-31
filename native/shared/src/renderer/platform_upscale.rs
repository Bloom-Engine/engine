//! The platform upscaler in the renderer (docs/rfc/0003-platform-upscaler.md, sections 2 and 5):
//! where the backend has one (MetalFX's temporal scaler on Bloom's Metal) and the switch is on, it
//! reconstructs and upscales the composed frame in place of the TAA pass and the upscale pass.
//!
//! - **The switch:** `set_platform_upscaler(bool)`, or `BLOOM_PLATFORM_UPSCALER=on|off`. Off by
//!   default: the default flips only after a game comparison, in its own change.
//! - **When:** decided at setup and at a resize, never per frame. The upscaler is made when the
//!   switch is on, the device has one, and the render scale is inside its range. A frame then uses
//!   it while TAA is on (TAA off, or a split frame, takes the plain upscale as before).
//! - **Until:** a sign that the GPU or the system is in trouble; from the next frame on TAA takes over,
//!   until the switch is turned off and on again (platform_upscale_fallback.rs).
//! - **What it costs where off or missing:** a backend without one declares an uninhabited
//!   `gpu::PlatformUpscaler`, so `active` is always `None` there and every branch on it folds away.
//! - **Inputs:** `composed_rt` (jittered linear HDR), `depth_texture` (not reversed),
//!   `velocity_rt` (current minus previous, UV units, y up, so the scale is `(-w, +h)` in input
//!   pixels), the Halton jitter in input pixels, Bloom's own exposure as a 1x1 R16Float, and,
//!   where the device takes one, the reactive mask: the translucent pass's `transparency-reactive`
//!   on frames that have it, else a render-size mask cleared to 0 once (trust the history); the
//!   opaque and cut-out materials a game marked are drawn into it (material_reactive_mask.rs).
//! - **Output:** `upscale_rt`, made with the usages the upscaler asks for; the post chain after it
//!   reads it as it reads the plain upscale's output. MetalFX writes alpha 1 (measured in
//!   bgpu/tests/platform_upscaler.rs), and the composite weighs AO by the scene's indirect
//!   weight in alpha. So the composite reads the weight from `composed_rt` itself, bilinear at its
//!   own pixel: the weight the plain upscale gives it. Only where a stage in between needs it in
//!   the upscaled picture does an alpha-only pass carry it there first (`AoWeight`). AO stays after
//!   the upscale, as on every other path.
//! - **Resets:** every place that drops TAA history clears `taa_history_valid`; the upscaler's
//!   `reset` is that flag, so a cut, a resize, a scale change, a TAA toggle or a raster/path-tracer
//!   switch resets both paths alike.
//! - **The sky's motion:** the sky writes its rotation motion while the upscaler is in use (the
//!   platform upscaler cannot find the sky by depth as TAA does); zero otherwise, as before.
//! - **Not yet:** a dynamic input size inside one upscaler (a render-scale change recreates it with
//!   the targets).

use super::*;
use crate::gpu;

#[path = "platform_upscale_fallback.rs"]
mod fallback;
use fallback::Fallback;

/// The jitter offset MetalFX is given, as a multiple of Bloom's projection jitter in input pixels
/// (`current_jitter_ndc * size / 2`, y up): x negated, y kept. Set by the still-camera measurement
/// in tests/golden_render/platform_upscaler.rs, which renders every sign: on an M1 Max this one is
/// 3.4 to 6.2 dB closer to the native-scale frame than the other three.
const JITTER_SIGN: [f32; 2] = [-1.0, 1.0];

const EXPOSURE_COPY_WGSL: &str = r#"
@group(0) @binding(0) var exposure_tex: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vid & 1u) * 4u) - 1.0;
    let y = f32((vid >> 1u) * 4u) - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(textureLoad(exposure_tex, vec2<i32>(0, 0), 0).r, 0.0, 0.0, 1.0);
}
"#;

/// Where the composite finds the scene's indirect weight, by which it weighs AO.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum AoWeight {
    /// In the alpha of the picture it reads: every frame without the platform upscaler.
    Source,
    /// The same, after the alpha-only pass has carried it into the platform upscaler's output.
    /// Motion blur writes alpha 1 where it blurs but hands a still pixel's alpha on, so only its
    /// output says which weight holds. Chromatic aberration reads the weight between pixels. Depth
    /// of field hands the centre pixel's alpha on and could do without; it keeps the pass.
    Carried,
    /// In `composed_rt`, at the composite's own pixel. Subsurface scattering and the sharpening
    /// pass hand their input's alpha on unchanged, so they do not need it either.
    Scene,
}

impl AoWeight {
    fn choose(platform: bool, motion_blur: bool, dof: bool, chromatic_aberration: bool) -> Self {
        if !platform {
            Self::Source
        } else if motion_blur || dof || chromatic_aberration {
            Self::Carried
        } else {
            Self::Scene
        }
    }
}

/// The switch, what the device offers, and the upscaler in use.
pub(crate) struct PlatformUpscale {
    /// The switch (module docs).
    requested: bool,
    /// What the device offers; `None` where there is none, or `BLOOM_PLATFORM_UPSCALER=off`.
    limits: Option<gpu::PlatformUpscalerLimits>,
    /// Whether it was left for TAA, and what for.
    fallback: Fallback,
    /// The upscaler in use, made at setup or at a resize.
    active: Option<gpu::PlatformUpscaler>,
    /// The output size and the largest input size it was made for.
    made_for: [u32; 4],
    /// Upscalers made since the renderer was: one serves every render scale at an output size.
    made: u64,
    /// Frames it has upscaled since the renderer was made: the tests' proof that it ran.
    frames: u64,
    /// The jitter's sign per axis (`JITTER_SIGN`) and the motion's, both flipped only by the
    /// conventions' measurement (`probe_platform_upscaler_conventions`).
    jitter_sign: [f32; 2],
    motion_sign: f32,
    /// The sky's motion left out, only by the same measurement.
    sky_motion_off: bool,
    /// Bloom's exposure for the upscaler: a 1x1 R16Float, with the value last cleared into it
    /// (manual exposure), and the pipeline that copies auto exposure's value into it.
    exposure: Option<gpu::Texture>,
    exposure_cleared: Option<f32>,
    exposure_copy: Option<(
        gpu::RenderPipeline,
        gpu::BindGroupLayout,
        [Option<gpu::BindGroup>; 2],
    )>,
    /// The reactive mask for frames without the translucent pass's (R8Unorm, input size, made
    /// with the upscaler where the device takes a mask), and whether it has been cleared.
    reactive_none: Option<(gpu::Texture, bool)>,
    /// The upscale shader writing only alpha (module docs).
    alpha_pipeline: Option<gpu::RenderPipeline>,
    /// A stand-in for the upscaler, where there is none.
    #[cfg(test)]
    probe: tests::Probe,
}

impl PlatformUpscale {
    pub(super) fn new(device: &gpu::Device) -> Self {
        let requested = std::env::var("BLOOM_PLATFORM_UPSCALER").is_ok_and(|v| v.trim() == "on");
        Self {
            requested,
            limits: device.platform_upscaler_limits(),
            fallback: Fallback::watch(gpu::commands_timed_out()),
            active: None,
            made_for: [0; 4],
            made: 0,
            frames: 0,
            jitter_sign: JITTER_SIGN,
            motion_sign: 1.0,
            sky_motion_off: false,
            exposure: None,
            exposure_cleared: None,
            exposure_copy: None,
            reactive_none: None,
            alpha_pipeline: None,
            #[cfg(test)]
            probe: Default::default(),
        }
    }

    pub(super) fn is_active(&self) -> bool {
        #[cfg(test)]
        if self.probe.stand_in.is_some() {
            return self.fallback.left().is_none();
        }
        self.active.is_some()
    }

    pub(super) fn alpha_pipeline(&self) -> Option<&gpu::RenderPipeline> {
        self.alpha_pipeline.as_ref()
    }
}

impl Renderer {
    /// Turn the platform upscaler on or off (module docs). Takes effect at once, through a resize:
    /// the targets are remade and the temporal history starts again. Returns whether the request
    /// holds: false when it is turned on where there is none, or the render scale is outside its
    /// range (it is then used once a later resize brings the scale inside), or it was left for TAA
    /// on a sign of trouble (platform_upscale_fallback.rs): off and on again is a new try.
    pub fn set_platform_upscaler(&mut self, on: bool) -> bool {
        if on != self.platform_upscale.requested {
            self.platform_upscale.requested = on;
            self.platform_upscale.fallback = Fallback::watch(gpu::commands_timed_out());
            let (w, h) = if self.native_width > 0 && self.native_height > 0 {
                (self.native_width, self.native_height)
            } else {
                (self.surface_config.width, self.surface_config.height)
            };
            self.resize(w, h, self.logical_width, self.logical_height);
        }
        on == self.platform_upscale.is_active()
    }

    /// Whether the platform upscaler is in use (made, for frames with TAA on).
    pub fn platform_upscaler_active(&self) -> bool {
        self.platform_upscale.is_active()
    }

    /// What the device's platform upscaler takes; `None` where there is none.
    pub fn platform_upscaler_limits(&self) -> Option<gpu::PlatformUpscalerLimits> {
        self.platform_upscale.limits
    }

    /// Frames the platform upscaler has upscaled since the renderer was made.
    pub fn platform_upscaled_frames(&self) -> u64 {
        self.platform_upscale.frames
    }

    /// Platform upscalers made since the renderer was: a change of the render scale makes none.
    pub fn platform_upscalers_made(&self) -> u64 {
        self.platform_upscale.made
    }

    /// For the measurement of the conventions only (tests/golden_render/platform_upscaler.rs):
    /// flip the sign of the jitter the platform upscaler is given, per axis, and of the motion, or
    /// leave the sky's motion out.
    #[doc(hidden)]
    pub fn probe_platform_upscaler_conventions(
        &mut self,
        jitter: [bool; 2],
        motion: bool,
        sky_motion: bool,
    ) {
        let flip = |on: bool, sign: f32| if on { -sign } else { sign };
        self.platform_upscale.jitter_sign = [
            flip(jitter[0], JITTER_SIGN[0]),
            flip(jitter[1], JITTER_SIGN[1]),
        ];
        self.platform_upscale.motion_sign = flip(motion, 1.0);
        self.platform_upscale.sky_motion_off = !sky_motion;
    }

    /// Where this frame's composite finds the indirect weight.
    pub(super) fn ao_weight(&self) -> AoWeight {
        #[cfg(test)]
        if let Some(forced) = self.platform_upscale.probe.ao_weight {
            return forced;
        }
        AoWeight::choose(
            self.taa_enabled && self.platform_upscale.is_active(),
            self.motion_blur_on(),
            self.dof_on(),
            self.chromatic_aberration > 0.0,
        )
    }

    /// The sky's motion flag (`SkyUniforms::intensity.w`): 1 while the platform upscaler is in
    /// use, so the sky writes where each direction was last frame. TAA finds the sky by depth and
    /// reprojects it itself, so its path keeps writing zero and its frames do not change.
    pub(super) fn sky_motion(&self) -> f32 {
        if self.taa_enabled
            && self.platform_upscale.is_active()
            && !self.platform_upscale.sky_motion_off
        {
            1.0
        } else {
            0.0
        }
    }

    /// The previous frame's unjittered view-projection, for the sky's motion.
    pub(super) fn sky_prev_vp(&self) -> [[f32; 4]; 4] {
        mat4_multiply(self.prev_proj_matrix_unjittered, self.prev_view_matrix)
    }

    /// At setup and at every resize, before the TAA targets: make the upscaler for an output of
    /// `width` x `height` and an input of `rw` x `rh`, or drop it (module docs).
    pub(super) fn rebuild_platform_upscaler(&mut self, width: u32, height: u32, rw: u32, rh: u32) {
        let state = &mut self.platform_upscale;
        let kept = state.active.take();
        state.reactive_none = None;
        let Some(limits) = state
            .limits
            .filter(|_| state.requested && state.fallback.left().is_none())
        else {
            return;
        };
        let scale_x = rw as f32 / width.max(1) as f32;
        let scale_y = rh as f32 / height.max(1) as f32;
        let inside = |s: f32| s >= limits.min_scale - 1e-3 && s <= limits.max_scale + 1e-3;
        if !inside(scale_x) || !inside(scale_y) {
            return;
        }
        let extent = |width, height| gpu::Extent2d { width, height };
        // Made once for every render scale there is: making one takes the system a quarter of a
        // second, and a governor changes the scale in play.
        let range = (limits.min_scale, limits.max_scale.min(1.0));
        let largest = |size: u32| ((size as f32 * range.1).ceil() as u32).clamp(1, size.max(1));
        let wanted = [
            width,
            height,
            largest(width).max(rw),
            largest(height).max(rh),
        ];
        state.active = kept.filter(|_| state.made_for == wanted).or_else(|| {
            state.made += 1;
            self.device
                .create_platform_upscaler(&gpu::PlatformUpscalerDescriptor {
                    max_input: extent(wanted[2], wanted[3]),
                    output: extent(width, height),
                    color: HDR_FORMAT,
                    depth: DEPTH_FORMAT,
                    motion: VELOCITY_FORMAT,
                    output_format: HDR_FORMAT,
                    reactive: limits.reactive_mask.then_some(gpu::TextureFormat::R8Unorm),
                    dynamic_scale: Some(range),
                })
        });
        state.made_for = wanted;
        if state.active.is_some() && limits.reactive_mask {
            let texture = self.device.create_texture(&gpu::TextureDescriptor {
                label: Some("platform_upscale_reactive_none"),
                size: gpu::Extent3d {
                    width: rw,
                    height: rh,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format: gpu::TextureFormat::R8Unorm,
                usage: gpu::TextureUsages::RENDER_ATTACHMENT | limits.input_usage,
                view_formats: &[],
            });
            state.reactive_none = Some((texture, false));
        }
        if state.active.is_some() && state.alpha_pipeline.is_none() {
            state.alpha_pipeline = Some(masked_upscale_pipeline(
                &self.device,
                &self.upscale_layout,
                gpu::ColorWrites::ALPHA,
            ));
        }
        if state.active.is_some() && state.exposure.is_none() {
            state.exposure = Some(self.device.create_texture(&gpu::TextureDescriptor {
                label: Some("platform_upscale_exposure"),
                size: gpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format: gpu::TextureFormat::R16Float,
                usage: gpu::TextureUsages::RENDER_ATTACHMENT
                    | limits.input_usage
                    | gpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            }));
            state.exposure_cleared = None;
        }
    }

    /// The surface-size target the upscale stage writes: also the platform upscaler's output while
    /// one is in use, made with the usages it asks for.
    pub(super) fn create_upscale_rt(
        &self,
        width: u32,
        height: u32,
    ) -> (gpu::Texture, gpu::TextureView) {
        let Some(limits) = self
            .platform_upscale
            .limits
            .filter(|_| self.platform_upscale.is_active())
        else {
            return create_dof_rt(&self.device, width, height);
        };
        let texture = self.device.create_texture(&gpu::TextureDescriptor {
            label: Some("upscale_rt (platform upscaler output)"),
            size: gpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: limits.output_usage
                | gpu::TextureUsages::RENDER_ATTACHMENT
                | gpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&gpu::TextureViewDescriptor::default());
        (texture, view)
    }

    /// The platform upscale, in place of the TAA pass and the upscale pass: false (and nothing
    /// recorded) when no upscaler is in use.
    pub(super) fn record_platform_upscale(
        &mut self,
        encoder: &mut gpu::CommandEncoder,
        profiler: &mut crate::profiler::Profiler,
    ) -> bool {
        if !self.platform_upscale.is_active() {
            return false;
        }
        #[cfg(test)]
        if self.record_stand_in(encoder) {
            return true;
        }
        self.record_platform_upscale_exposure(encoder);
        if let Some((texture, cleared @ false)) = self.platform_upscale.reactive_none.as_mut() {
            let view = texture.create_view(&gpu::TextureViewDescriptor::default());
            encoder.begin_render(&gpu::RenderTargets {
                label: Some("platform_upscale_reactive_clear"),
                color: &[Some(gpu::ColorTarget::new(
                    &view,
                    gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                    gpu::StoreOp::Store,
                ))],
                depth: None,
                timestamps: None,
            });
            *cleared = true;
        }
        // The translucent pass's mask on frames that have one (the same meaning: 1 drops the
        // history), with the marked opaque and cut-out materials drawn in
        // (material_reactive_mask.rs); else theirs alone; else the cleared one.
        let translucent_id = if self.temporal_reactive_active {
            self.last_frame_plan
                .as_ref()
                .and_then(|plan| Some((plan.plan_id, plan.resource("transparency-reactive")?.id)))
        } else {
            None
        };
        let material_mask = match self.platform_upscale.limits {
            Some(limits) if self.platform_upscale.reactive_none.is_some() => self
                .record_material_reactive_mask(
                    encoder,
                    profiler,
                    translucent_id,
                    limits.input_usage,
                ),
            _ => false,
        };
        let translucent_mask = translucent_id
            .and_then(|(plan, id)| self.transient_pool.compiled_texture(plan, id))
            .or_else(|| {
                material_mask
                    .then(|| self.material_reactive_mask.own_target())
                    .flatten()
            });
        let (rw, rh) = (
            self.composed_rt_texture.width(),
            self.composed_rt_texture.height(),
        );
        // Bloom's projection jitter in input pixels (y up); module docs for the sign.
        let (sign, motion) = (
            self.platform_upscale.jitter_sign,
            self.platform_upscale.motion_sign,
        );
        let jitter_px = [
            sign[0] * self.current_jitter_ndc[0] * rw as f32 * 0.5,
            sign[1] * self.current_jitter_ndc[1] * rh as f32 * 0.5,
        ];
        let reset = !self.taa_history_valid;
        let state = &mut self.platform_upscale;
        let Some(upscaler) = state.active.as_mut() else {
            return false;
        };
        encoder.platform_upscale(
            upscaler,
            &gpu::PlatformUpscaleInputs {
                color: &self.composed_rt_texture,
                depth: &self.depth_texture,
                motion: &self.velocity_rt_texture,
                reactive: state
                    .reactive_none
                    .as_ref()
                    .map(|(none, _)| translucent_mask.unwrap_or(none)),
                exposure: state.exposure.as_ref(),
                output: &self.upscale_rt_texture,
                input_size: gpu::Extent2d {
                    width: rw,
                    height: rh,
                },
                jitter_px,
                // velocity_rt is (current - previous) in UV units, y up; the upscaler wants input
                // pixels to the previous place, y down.
                motion_scale: [-motion * rw as f32, motion * rh as f32],
                depth_reversed: false,
                reset,
            },
        );
        state.frames += 1;
        // The present step advances the jitter and keeps the previous view-projection as for TAA.
        self.taa_history_valid = true;
        self.taa_history_written = true;
        true
    }

    /// Bloom's exposure into the upscaler's 1x1 R16Float: auto exposure's last value (the pass
    /// runs after the upscale, so the previous frame's), else the manual multiplier, cleared in
    /// only when it changes. 1 before auto exposure has a value.
    fn record_platform_upscale_exposure(&mut self, encoder: &mut gpu::CommandEncoder) {
        let auto = self.auto_exposure && self.exposure_history_valid;
        let value = if self.auto_exposure {
            1.0
        } else {
            self.manual_exposure
        };
        let state = &mut self.platform_upscale;
        let Some(texture) = state.exposure.as_ref() else {
            return;
        };
        if !auto && state.exposure_cleared == Some(value) {
            return;
        }
        let view = texture.create_view(&gpu::TextureViewDescriptor::default());
        let load = if auto {
            gpu::LoadOp::Load
        } else {
            gpu::LoadOp::Clear(gpu::Color {
                r: value as f64,
                g: 0.0,
                b: 0.0,
                a: 1.0,
            })
        };
        let pipeline = if auto {
            let idx = self.exposure_current_idx;
            let (pipeline, layout, groups) = state
                .exposure_copy
                .get_or_insert_with(|| exposure_copy_pipeline(&self.device));
            let group = groups[idx].get_or_insert_with(|| {
                self.device.create_bind_group(&gpu::BindGroupDescriptor {
                    label: Some("platform_upscale_exposure_bg"),
                    layout,
                    entries: &[gpu::BindGroupEntry {
                        binding: 0,
                        resource: gpu::BindingResource::TextureView(&self.exposure_views[idx]),
                    }],
                })
            });
            Some((&*pipeline, &*group))
        } else {
            None
        };
        let mut pass = encoder.begin_render(&gpu::RenderTargets {
            label: Some("platform_upscale_exposure"),
            color: &[Some(gpu::ColorTarget::new(
                &view,
                load,
                gpu::StoreOp::Store,
            ))],
            depth: None,
            timestamps: None,
        });
        if let Some((pipeline, group)) = pipeline {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        }
        drop(pass);
        state.exposure_cleared = if auto { None } else { Some(value) };
    }
}

fn exposure_copy_pipeline(
    device: &gpu::Device,
) -> (
    gpu::RenderPipeline,
    gpu::BindGroupLayout,
    [Option<gpu::BindGroup>; 2],
) {
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("platform_upscale_exposure_shader"),
        source: gpu::ShaderSource::Wgsl(EXPOSURE_COPY_WGSL.into()),
    });
    let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
        label: Some("platform_upscale_exposure_layout"),
        entries: &[gpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: gpu::ShaderStages::FRAGMENT,
            ty: gpu::BindingType::Texture {
                sample_type: gpu::TextureSampleType::Float { filterable: false },
                view_dimension: gpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }],
    });
    let pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
        label: Some("platform_upscale_exposure_pl"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("platform_upscale_exposure_pipeline"),
        layout: Some(&pipeline_layout),
        vertex: gpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(gpu::FragmentState {
            module: &module,
            entry_point: Some("fs_main"),
            targets: &[Some(gpu::ColorTargetState {
                format: gpu::TextureFormat::R16Float,
                blend: None,
                write_mask: gpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: gpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: gpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    (pipeline, layout, [None, None])
}

/// The upscale shader (bilinear through its uniform) writing only some channels of upscale_rt.
fn masked_upscale_pipeline(
    device: &gpu::Device,
    layout: &gpu::BindGroupLayout,
    write_mask: gpu::ColorWrites,
) -> gpu::RenderPipeline {
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("platform_upscale_alpha_shader"),
        source: gpu::ShaderSource::Wgsl(UPSCALE_SHADER_WGSL.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
        label: Some("platform_upscale_alpha_pl"),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("platform_upscale_alpha_pipeline"),
        layout: Some(&pipeline_layout),
        vertex: gpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(gpu::FragmentState {
            module: &module,
            entry_point: Some("fs_main"),
            targets: &[Some(gpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: None,
                write_mask,
            })],
            compilation_options: Default::default(),
        }),
        primitive: gpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: gpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

#[cfg(test)]
#[path = "platform_upscale_tests.rs"]
mod tests;
