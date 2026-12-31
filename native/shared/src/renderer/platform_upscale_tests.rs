//! Where the composite finds the AO's weight after a platform upscaler (`AoWeight`), without one:
//! a stand-in draws the upscaled picture as MetalFX leaves it, alpha 1 throughout.

use super::*;
use crate::engine::EngineState;
use crate::renderer::quality_readback::ReadbackKind;

#[derive(Default)]
pub(super) struct Probe {
    /// Draws `composed_rt`'s colour into upscale_rt in place of the platform upscaler.
    pub(super) stand_in: Option<gpu::RenderPipeline>,
    /// In place of what `AoWeight::choose` says.
    pub(super) ao_weight: Option<AoWeight>,
    /// The system's memory pressure, as `watch_platform_upscaler` finds it.
    pub(super) pressure: crate::app_services::memory_warning::MemoryPressure,
}

impl Renderer {
    /// The stand-in's frame; false (and nothing recorded) where a test has set none.
    pub(super) fn record_stand_in(&mut self, encoder: &mut gpu::CommandEncoder) -> bool {
        let Some(pipeline) = &self.platform_upscale.probe.stand_in else {
            return false;
        };
        let bilinear = UpscaleParams { params: [0.0; 4] };
        self.upscale_uniform_buffer.write(&self.queue, &bilinear);
        let group = self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("stand_in_bg"),
            layout: &self.upscale_layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: self.upscale_uniform_buffer.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::TextureView(&self.composed_rt_view),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu::BindingResource::Sampler(&self.composite_sampler),
                },
            ],
        });
        let mut pass = encoder.begin_render(&gpu::RenderTargets {
            label: Some("stand_in_upscale"),
            color: &[Some(gpu::ColorTarget::new(
                &self.upscale_rt_view,
                gpu::LoadOp::Clear(gpu::Color {
                    r: 0.0,
                    g: 0.0,
                    b: 0.0,
                    a: 1.0,
                }),
                gpu::StoreOp::Store,
            ))],
            depth: None,
            timestamps: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        self.taa_history_valid = true;
        self.taa_history_written = true;
        true
    }
}

#[test]
fn the_weight_is_carried_only_for_a_stage_that_needs_it() {
    use AoWeight::{Carried, Scene, Source};
    for (platform, motion_blur, dof, aberration, want) in [
        (false, false, false, false, Source),
        (false, false, true, true, Source),
        (true, false, false, false, Scene),
        (true, false, true, false, Carried),
        (true, false, false, true, Carried),
        (true, true, false, false, Carried),
        (true, true, true, true, Carried),
        (false, true, false, false, Source),
    ] {
        assert_eq!(
            AoWeight::choose(platform, motion_blur, dof, aberration),
            want,
            "platform {platform}, motion blur {motion_blur}, dof {dof}, aberration {aberration}"
        );
    }
    // What the table rests on: the alpha at every way out of the stages between the upscaler and
    // the composite, early returns included.
    for (stage, shader, want) in [
        (
            "subsurface scattering",
            SSS_SHADER_WGSL,
            [
                "return center_color;",
                "return vec4<f32>(result, center_color.a);",
            ],
        ),
        (
            "sharpening pass",
            RCAS_SHADER_WGSL,
            [
                "return center;",
                "return vec4<f32>(clamp(sharpened, floor_rgb, ceil_rgb), center.a);",
            ],
        ),
        // A still pixel keeps its alpha, a blurred one gets 1: neither `Scene` nor `Source`.
        (
            "motion blur",
            MOTION_BLUR_SHADER_WGSL,
            [
                "return textureSampleLevel(color_tex, color_samp, in.uv, 0.0);",
                "return vec4<f32>(color_sum / weight_sum, 1.0);",
            ],
        ),
    ] {
        let (_, main) = shader.split_once("fn fs_main(").expect(stage);
        let returns: Vec<_> = main
            .lines()
            .map(str::trim)
            .filter(|line| line.starts_with("return"))
            .collect();
        assert_eq!(returns, want, "{stage}: does it still hand its alpha on?");
    }
}

fn engine(width: u32, height: u32, scale: f32) -> Option<EngineState> {
    let instance = gpu::Instance::new(crate::gpu_env::descriptor());
    let adapter = crate::test_device::found(
        "AO weight: no adapter",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let (device, queue) = crate::test_device::found(
        "AO weight: no device",
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok(),
    )?;
    let mut r = Renderer::new_headless(device, queue, width, height);
    r.set_platform_upscaler(false);
    r.set_auto_exposure(false);
    r.set_ssr_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssao_enabled(true);
    r.set_taa_enabled(true);
    r.set_render_scale(scale);
    let pipeline = |mask| masked_upscale_pipeline(&r.device, &r.upscale_layout, mask);
    let (colour, alpha) = (
        pipeline(gpu::ColorWrites::COLOR),
        pipeline(gpu::ColorWrites::ALPHA),
    );
    r.platform_upscale.probe.stand_in = Some(colour);
    r.platform_upscale.alpha_pipeline = Some(alpha);
    Some(EngineState::new(r))
}

/// Blocks on the ground in the sun: AO at their feet, on lit and on shaded ground.
fn frame(eng: &mut EngineState) -> Vec<u8> {
    frame_from(eng, 3.0)
}

/// The same with the eye at `x`.
fn frame_from(eng: &mut EngineState, x: f32) -> Vec<u8> {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.begin_mode_3d(x, 2.5, 5.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    r.set_ambient_light(180.0, 210.0, 255.0, 0.4);
    r.set_directional_light(0.6, 1.0, 0.25, 255.0, 230.0, 190.0, 1.5);
    r.draw_cube(0.0, -0.1, 0.0, 20.0, 0.2, 20.0, 150.0, 140.0, 120.0, 255.0);
    for x in [-1.6, -0.5, 0.6, 1.7] {
        r.draw_cube(x, 0.5, 0.0, 0.8, 1.0, 0.8, 200.0, 120.0, 80.0, 255.0);
    }
    r.screenshot_requested = true;
    eng.end_frame();
    eng.renderer.screenshot_data.take().unwrap().2
}

/// The composite up to its weight: the weight in red, its source's alpha in green.
fn weight_pipeline(r: &Renderer) -> LazyRenderPipeline {
    let (head, _) = COMPOSITE_SHADER_WGSL
        .split_once("    // Last-chance NaN/Inf scrub")
        .expect("the composite reads the weight before its NaN scrub");
    let source = format!("{head}return vec4<f32>(indirect_weight, centre_sample.a, 0.0, 1.0); }}");
    let module = r.device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("ao_weight_test"),
        source: gpu::ShaderSource::Wgsl(source.into()),
    });
    let layout = r
        .device
        .create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&r.composite_layout)],
            immediate_size: 0,
        });
    LazyRenderPipeline::new(&r.device, &fullscreen(&module, &layout))
}

fn fullscreen<'a>(
    module: &'a gpu::ShaderModule,
    layout: &'a gpu::PipelineLayout,
) -> gpu::RenderPipelineDescriptor<'a> {
    gpu::RenderPipelineDescriptor {
        label: Some("ao_weight_test"),
        layout: Some(layout),
        vertex: gpu::VertexState {
            module,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(gpu::FragmentState {
            module,
            entry_point: Some("fs_main"),
            targets: &[Some(gpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: None,
                write_mask: gpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    }
}

/// A known alpha for each render pixel: sixteenths from 0 to 1, with hard steps between
/// neighbours and at the borders. The shader's twin is in `PATTERN`.
fn pattern(x: u32, y: u32) -> f32 {
    ((x * 7 + y * 13 + (x / 5) * (y / 3)) % 17) as f32 / 16.0
}

const PATTERN: &str = "
@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32((i & 1u) * 4u) - 1.0, f32((i >> 1u) * 4u) - 1.0, 0.0, 1.0);
}
@fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<u32>(pos.xy);
    let step = (p.x * 7u + p.y * 13u + (p.x / 5u) * (p.y / 3u)) % 17u;
    return vec4<f32>(0.5, 0.25, 0.125, f32(step) / 16.0);
}";

fn upload_pattern(r: &Renderer) {
    let module = r.device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("ao_weight_pattern"),
        source: gpu::ShaderSource::Wgsl(PATTERN.into()),
    });
    let layout = r
        .device
        .create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[],
            immediate_size: 0,
        });
    let pipeline = r
        .device
        .create_render_pipeline(&fullscreen(&module, &layout));
    let mut encoder = r
        .device
        .create_command_encoder(&gpu::CommandEncoderDescriptor { label: None });
    let mut pass = encoder.begin_render(&gpu::RenderTargets {
        label: Some("ao_weight_pattern"),
        color: &[Some(gpu::ColorTarget::new(
            &r.composed_rt_view,
            gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
            gpu::StoreOp::Store,
        ))],
        depth: None,
        timestamps: None,
    });
    pass.set_pipeline(&pipeline);
    pass.draw(0..3, 0..1);
    drop(pass);
    r.queue.submit([encoder.finish()]);
}

/// The post chain and the composite over the pattern: each output pixel's weight, and the alpha of
/// the picture the composite reads.
fn weights(eng: &mut EngineState, forced: Option<AoWeight>) -> Vec<[f32; 2]> {
    let r = &mut eng.renderer;
    r.platform_upscale.probe.ao_weight = forced;
    let (texture, view) = create_hdr_rt(&r.device, r.surface_config.width, r.surface_config.height);
    let mut encoder = r
        .device
        .create_command_encoder(&gpu::CommandEncoderDescriptor { label: None });
    r.record_postfx_tail(&mut encoder, &mut eng.profiler);
    r.record_final_composite_pass(&mut encoder, &mut eng.profiler, &view, 0);
    let read = r.record_quality_texture(
        &mut encoder,
        &texture,
        "weight",
        ReadbackKind::Hdr,
        gpu::TextureAspect::All,
        8,
    );
    r.queue.submit([encoder.finish()]);
    let slice = read.buffer.slice(..);
    slice.map_async(gpu::MapMode::Read, |result| result.unwrap());
    let _ = r.device.poll(gpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    let bytes = slice.get_mapped_range();
    let half = |p: &[u8], i: usize| half::f16::from_le_bytes([p[2 * i], p[2 * i + 1]]).to_f32();
    let out = bytes
        .chunks_exact(read.padded_bytes_per_row as usize)
        .flat_map(|row| row[..read.width as usize * 8].chunks_exact(8))
        .map(|p| [half(p, 0), half(p, 1)])
        .collect();
    drop(bytes);
    read.buffer.unmap();
    out
}

#[test]
fn the_composite_reads_the_weight_the_pass_carried() {
    // The two routes sample the same texture at the same places. The old one rounds to a half float
    // once more and reads the result back at a pixel's centre: under two steps of a half float.
    const ROUTES: f32 = 1.0 / 1024.0;
    // A sampler places a sample to 1/256 of a texel at worst on each axis.
    const SAMPLER: f32 = 1.0 / 128.0 + ROUTES;
    for (width, height, scale) in [(192, 108, 0.67), (128, 72, 0.5), (150, 90, 0.8)] {
        let Some(mut eng) = engine(width, height, scale) else {
            return;
        };
        frame(&mut eng);
        upload_pattern(&eng.renderer);
        eng.renderer.composite_pipeline = weight_pipeline(&eng.renderer);
        let old = weights(&mut eng, Some(AoWeight::Carried));
        let new = weights(&mut eng, None);
        assert_eq!(eng.renderer.ao_weight(), AoWeight::Scene);
        assert_eq!(
            (old.len(), new.len()),
            ((width * height) as usize, old.len())
        );

        let (rw, rh) = eng.renderer.render_extent();
        let (mut routes, mut sampler, mut inexact) = (0.0f32, 0.0f32, 0);
        for (i, (old, new)) in old.iter().zip(&new).enumerate() {
            let at = |i: u32, size: u32, texels: u32| {
                let f = (i as f32 + 0.5) / size as f32 * texels as f32 - 0.5;
                let texel = |t: f32| t.clamp(0.0, texels as f32 - 1.0) as u32;
                (texel(f.floor()), texel(f.floor() + 1.0), f - f.floor())
            };
            let (x0, x1, fx) = at(i as u32 % width, width, rw);
            let (y0, y1, fy) = at(i as u32 / width, height, rh);
            let row = |y| pattern(x0, y) * (1.0 - fx) + pattern(x1, y) * fx;
            let want = row(y0) * (1.0 - fy) + row(y1) * fy;
            sampler = sampler.max((new[0] - want).abs());
            routes = routes.max((new[0] - old[0]).abs());
            inexact += usize::from(new[0] != old[0]);
            // The upscaled picture: the weight where it was carried, else as the upscaler left it.
            assert_eq!(
                old[1], old[0],
                "pixel {i}: the carried weight is the source's alpha"
            );
            assert_eq!(new[1], 1.0, "pixel {i}: the alpha-only pass ran");
        }
        eprintln!(
            "{width}x{height} from {rw}x{rh}: routes {routes} apart at most, {inexact} pixels not \
             bit for bit; {sampler} from the bilinear sum"
        );
        assert!(routes <= ROUTES, "the routes are {routes} apart");
        assert!(sampler <= SAMPLER, "{sampler} from the bilinear sum");
    }
}

#[test]
fn whole_frames_keep_their_picture() {
    use AoWeight::{Carried, Scene, Source};
    type Setup = fn(&mut Renderer);
    let effects: [(&str, Setup, AoWeight); 6] = [
        ("no effect", |_| {}, Scene),
        ("sharpening pass", |r| r.set_cas_strength(0.5), Scene),
        (
            "subsurface scattering",
            |r| {
                r.set_sss_enabled(true);
                r.set_sss_strength(0.5);
            },
            Scene,
        ),
        (
            "motion blur",
            |r| {
                r.set_motion_blur_enabled(true);
                r.set_motion_blur_strength(0.5);
            },
            Carried,
        ),
        (
            "depth of field",
            |r| {
                r.set_dof_enabled(true);
                r.set_dof_aperture(0.05);
                r.set_dof_focus_distance(5.0);
            },
            Carried,
        ),
        (
            "chromatic aberration",
            |r| r.set_chromatic_aberration(0.01),
            Carried,
        ),
    ];
    for (name, setup, route) in effects {
        // A fresh engine for each picture: the same jitter and AO history.
        let run = |forced| {
            let mut eng = engine(192, 108, 0.67)?;
            setup(&mut eng.renderer);
            eng.renderer.platform_upscale.probe.ao_weight = forced;
            for _ in 0..3 {
                frame(&mut eng);
            }
            let picture = frame(&mut eng);
            eng.renderer.platform_upscale.probe.ao_weight = None;
            assert_eq!(eng.renderer.ao_weight(), route, "{name}");
            Some(picture)
        };
        let (Some(old), Some(new)) = (run(Some(Carried)), run(None)) else {
            return;
        };
        let apart = |a: &[u8], b: &[u8]| {
            assert_eq!(a.len(), b.len());
            let steps = a.iter().zip(b).map(|(a, b)| a.abs_diff(*b));
            (
                steps.clone().max().unwrap(),
                steps.filter(|d| *d > 0).count(),
            )
        };
        let (most, count) = apart(&old, &new);
        eprintln!(
            "{name}: {most} steps apart at most, {count} of {} values",
            old.len()
        );
        // The weight's last half-float step can turn an 8-bit rounding, never two; the same route
        // again, nothing.
        assert!(
            most <= u8::from(route == Scene),
            "{name}: {most} steps apart"
        );
        // The weight shows in every one of these pictures: without it, AO darkens what the sun
        // lights. So the pass may not be left out where the composite reads its source's alpha.
        let (most, _) = apart(&old, &run(Some(Source)).unwrap());
        assert!(most > 4, "{name}: only {most} steps without the weight");
    }
}

/// The platform upscaler left in the middle of a run (platform_upscale_fallback.rs), the camera
/// moving: from the frame of the sign on, each picture is bit for bit that of a run on TAA whose
/// history starts at that frame. So none is black, and none shows what was there before.
#[test]
fn a_sign_of_trouble_hands_the_run_to_taa() {
    use crate::app_services::memory_warning::MemoryPressure;
    const BEFORE: u32 = 5;
    const AFTER: u32 = 4;
    let eye = |frame: u32| 3.0 - frame as f32 * 0.15;
    let signs: [(&str, fn(&mut Renderer)); 2] = [
        ("GPU timeout", |r| r.probe_platform_upscaler_timeout()),
        ("critical memory", |r| {
            r.platform_upscale.probe.pressure = MemoryPressure::Critical;
            // The next look is up to a second away.
            r.platform_upscale.fallback = Fallback::watch(gpu::commands_timed_out());
        }),
    ];
    for (name, sign) in signs {
        let (Some(mut left), Some(mut taa)) = (engine(192, 108, 0.67), engine(192, 108, 0.67))
        else {
            return;
        };
        taa.renderer.platform_upscale.probe.stand_in = None;
        assert!(!taa.renderer.platform_upscaler_active());
        // The switch as a game that turned it on has it.
        left.renderer.platform_upscale.requested = true;
        // A warning alone is no sign.
        left.renderer.platform_upscale.probe.pressure = MemoryPressure::Warning;
        for frame in 0..BEFORE {
            let upscaled = frame_from(&mut left, eye(frame));
            let own = frame_from(&mut taa, eye(frame));
            assert!(left.renderer.platform_upscaler_active(), "{name}: {frame}");
            assert_ne!(upscaled, own, "{name}: the stand-in did not draw");
        }
        let scale = left.renderer.render_scale();
        sign(&mut left.renderer);
        let r = &mut taa.renderer;
        (r.taa_current_idx, r.taa_frame_index) = (0, 0);
        (r.taa_history_valid, r.taa_history_written) = (false, false);
        let mut last = Vec::new();
        for frame in BEFORE..BEFORE + AFTER {
            let after = frame_from(&mut left, eye(frame));
            let own = frame_from(&mut taa, eye(frame));
            assert!(!left.renderer.platform_upscaler_active(), "{name}: {frame}");
            let lit = own.chunks_exact(4).filter(|p| p[0] > 16).count();
            assert!(
                lit > own.len() / 16,
                "{name}: the picture to compare with is black"
            );
            let apart = after.iter().zip(&own).filter(|(a, b)| a != b).count();
            assert_eq!(apart, 0, "{name}: frame {frame} is not TAA's");
            assert_ne!(after, last, "{name}: frame {frame} is the one before");
            last = after;
        }
        let r = &mut left.renderer;
        assert_eq!(r.render_scale(), scale, "{name}");
        // Asked for again without having been off: still left. A resize does not bring it back.
        r.platform_upscale.probe.pressure = MemoryPressure::Normal;
        assert!(!r.set_platform_upscaler(true), "{name}");
        r.set_render_scale(0.75);
        frame(&mut left);
        assert!(!left.renderer.platform_upscaler_active(), "{name}");
        // Off and on: a new try.
        left.renderer.set_platform_upscaler(false);
        assert!(left.renderer.set_platform_upscaler(true), "{name}");
        frame(&mut left);
        assert!(left.renderer.platform_upscaler_active(), "{name}");
        // Past the test harness's capture: a CI log says that it ran, and did not return for want of a device.
        use std::io::Write;
        let _ = writeln!(
            std::io::stderr(),
            "platform upscaler hand-over, stand-in: {name}: left for TAA after {BEFORE} frames, bit for bit \
             from there on"
        );
    }
}
