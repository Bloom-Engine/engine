//! The full TAA between half scale and 0.75: which path a render scale takes, the numbers that path
//! uses, and the single-pixel dots it leaves on thin detail before the sky under a moving camera.

use std::io::Write as _;

use crate::engine::EngineState;
use crate::gpu;
use crate::renderer::quality_capture::TAA_FULL_FILTER_MIN_SCALE;
use crate::renderer::shaders::TAA_SHADER_WGSL;
use crate::renderer::{formats, halton, LazyRenderPipeline, Renderer};

const W: u32 = 320;
const H: u32 = 180;
/// Frames before the first counted one: past the four without history and one round of the jitter.
const WARM: u32 = 20;
/// Counted frames: a round of the jitter.
const COUNTED: u32 = 16;

/// Every switch of the path, as the shader writes it.
const SWITCH: &str = "reconstruction_scale >= TAA_FULL_FILTER_MIN_SCALE";

#[test]
fn every_switch_of_the_path_has_the_one_threshold() {
    let constant = format!("const TAA_FULL_FILTER_MIN_SCALE: f32 = {TAA_FULL_FILTER_MIN_SCALE};");
    assert_eq!(TAA_SHADER_WGSL.matches(&constant).count(), 1);
    // The filter's corners with its statistics, their use, the coverage, the depth and velocity
    // lookup, the cross' footprint and the settled detail.
    assert_eq!(TAA_SHADER_WGSL.matches(SWITCH).count(), 6);
    assert!(!TAA_SHADER_WGSL.contains("reconstruction_scale >= 0.75"));
    assert!(!TAA_SHADER_WGSL.contains("reconstruction_scale < 0.75"));
    // 0.75 and above had the full path before, half scale has its own still.
    for scale in [0.65f32, 0.67, 0.75, 0.9, 1.0] {
        assert!(scale >= TAA_FULL_FILTER_MIN_SCALE, "{scale}");
    }
    for scale in [0.5f32, 0.6, 0.64] {
        assert!(scale < TAA_FULL_FILTER_MIN_SCALE, "{scale}");
    }
}

/// `lanczos2_approx_sq4` for one tap.
fn lanczos2(x: f64) -> f64 {
    let x2 = (x * x).min(4.0);
    let a = 0.4 * x2 - 1.0;
    let b = 0.25 * x2 - 1.0;
    (1.5625 * a * a - 0.5625) * b * b
}

/// The mean raw weight of the nine-read filter at `scale`, over the jitter's sixteen phases and the
/// output pixels of sixty columns and rows.
fn mean_weight(scale: f64) -> f64 {
    let bias = (4.0f64 / 3.0).min(1.0 / scale.max(0.5));
    // (separable: the weights of a row and of a column multiply, for the same phase of the jitter)
    let axis = |jitter: f64| {
        (0..60)
            .map(|pixel| {
                let phase = ((pixel as f64 + 0.5) * scale - 0.5 + jitter).rem_euclid(1.0);
                (-1..=2)
                    .map(|tap| lanczos2((tap as f64 - phase) * bias))
                    .sum::<f64>()
            })
            .sum::<f64>()
            / 60.0
    };
    (1..=16)
        .map(|i| axis(halton(i, 2) as f64 - 0.5) * axis(halton(i, 3) as f64 - 0.5))
        .sum::<f64>()
        / 16.0
}

/// The coverage's divisor holds for every scale of the full path up to 0.75, and gives the mean the
/// half-scale path is frozen at.
#[test]
fn the_coverage_has_the_same_mean_from_half_scale_to_three_quarters() {
    for line in [
        "let kernel_bias = min(4.0 / 3.0, 1.0 / max(reconstruction_scale, 0.5));",
        "return (1.5625 * a * a - 0.5625) * b * b;",
        "clamp(reconstructed.weight / 0.74, 0.25, 2.0),",
        "\n            0.784,\n",
    ] {
        assert_eq!(TAA_SHADER_WGSL.matches(line).count(), 1, "{line}");
    }
    for scale in [0.5, 0.65, 0.67, 0.7, 0.75] {
        let coverage = mean_weight(scale) / 0.74;
        assert!((coverage - 0.784).abs() < 0.002, "{scale}: {coverage}");
    }
    // Above, the kernel narrows with the scale and the coverage grows, as before.
    assert!(mean_weight(0.85) / 0.74 > 0.95);
}

fn engine() -> Option<EngineState> {
    let instance = gpu::Instance::new(crate::gpu_env::descriptor());
    let adapter = crate::test_device::found(
        "taa scale: no adapter",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let (device, queue) = crate::test_device::found(
        "taa scale: no device",
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok(),
    )?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, W, H));
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    let r = &mut eng.renderer;
    r.set_auto_exposure(false);
    r.set_manual_exposure(1.0);
    r.set_ssao_enabled(false);
    r.set_ssr_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_bloom_enabled(false);
    r.set_shadows_enabled(false);
    r.set_motion_blur_enabled(false);
    r.set_aerial_perspective_strength(0.0);
    r.set_sharpen_strength(0.0);
    r.set_cas_strength(0.0);
    // The engine's own full TAA, upscaling.
    r.set_platform_upscaler(false);
    r.set_taa_fast(false);
    r.set_temporal_upscale(true);
    r.set_taa_enabled(true);
    Some(eng)
}

/// Dark poles and wires a pixel or less across before the sky, bright stakes on dark ground, all
/// leaning, seen by a camera that has moved `x` metres sideways and turns a little with it. The
/// picture's brightness, 0 to 255, or nothing without a `shot`.
fn frame(eng: &mut EngineState, x: f32, shot: bool) -> Vec<f32> {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.set_clear_color(140.0, 170.0, 210.0, 255.0);
    r.begin_mode_3d(x, 1.6, 6.0, x * 1.3, 1.2, -10.0, 0.2, 1.0, 0.0, 50.0, 0.0);
    r.set_directional_light(0.4, 0.8, 0.4, 255.0, 250.0, 240.0, 2.0);
    r.set_ambient_light(200.0, 210.0, 230.0, 0.5);
    r.draw_plane(0.0, 0.0, -10.0, 80.0, 80.0, 45.0, 43.0, 38.0, 255.0);
    for row in 0..5 {
        let z = -2.0 - row as f64 * 5.0;
        let width = 0.02 + 0.01 * (row % 3) as f64;
        for column in -9..=9 {
            let x = column as f64 * 0.8 + row as f64 * 0.23;
            r.draw_cube(x, 1.5, z, width, 3.0, width, 25.0, 25.0, 25.0, 255.0);
        }
        let y = 1.9 + row as f64 * 0.25;
        r.draw_cube(0.0, y, z, 30.0, 0.03, 0.03, 25.0, 25.0, 25.0, 255.0);
    }
    for i in 0..29 {
        let (x, z) = ((i - 14) as f64 * 0.5, -1.0 - (i % 5) as f64 * 2.0);
        r.draw_cube(x, 0.12, z, 0.03, 0.24, 0.03, 235.0, 235.0, 235.0, 255.0);
    }
    r.screenshot_requested = shot;
    eng.end_frame();
    if !shot {
        return Vec::new();
    }
    let (width, height, bgra) = eng.renderer.screenshot_data.take().expect("no screenshot");
    assert_eq!((width, height), (W, H));
    bgra.chunks_exact(4)
        .map(|p| 0.0722 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.2126 * p[2] as f32)
        .collect()
}

/// The counted pictures of a drive at `speed` metres a frame, with the same jitter in every one.
fn drive(eng: &mut EngineState, scale: f32, speed: f32) -> Vec<Vec<f32>> {
    eng.renderer.set_render_scale(scale);
    eng.renderer.reset_temporal_history();
    for i in 0..WARM {
        frame(eng, i as f32 * speed, false);
    }
    (WARM..WARM + COUNTED)
        .map(|i| frame(eng, i as f32 * speed, true))
        .collect()
}

/// Pixels brighter than all eight neighbours, or darker than all of them, by 12 of 255 or more.
fn dots(picture: &[f32]) -> usize {
    let (w, h) = (W as usize, H as usize);
    let mut count = 0;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let (mut low, mut high) = (f32::MAX, f32::MIN);
            for near in [y - 1, y, y + 1].map(|row| row * w + x) {
                for i in [near - 1, near, near + 1] {
                    if i != y * w + x {
                        low = low.min(picture[i]);
                        high = high.max(picture[i]);
                    }
                }
            }
            let here = picture[y * w + x];
            count += usize::from(here >= high + 12.0 || here <= low - 12.0);
        }
    }
    count
}

fn mean_dots(pictures: &[Vec<f32>]) -> f64 {
    pictures.iter().map(|p| dots(p)).sum::<usize>() as f64 / pictures.len() as f64
}

/// The mean change of a pixel from one picture to the next.
fn mean_step(pictures: &[Vec<f32>]) -> f64 {
    let steps = pictures.windows(2).flat_map(|pair| {
        pair[0]
            .iter()
            .zip(&pair[1])
            .map(|(a, b)| f64::from((a - b).abs()))
    });
    steps.sum::<f64>() / ((pictures.len() - 1) * pictures[0].len()) as f64
}

/// Written past the test harness, which keeps a passing test's prints to itself.
fn report(line: &str) {
    let _ = writeln!(std::io::stderr(), "taa scale: {line}");
}

/// The TAA pipeline with `source` for its shader.
fn pipeline(r: &Renderer, source: String) -> LazyRenderPipeline {
    let module = r.device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("taa_scale_test"),
        source: gpu::ShaderSource::Wgsl(source.into()),
    });
    let layout = r
        .device
        .create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("taa_scale_test"),
            bind_group_layouts: &[Some(&r.taa_layout)],
            immediate_size: 0,
        });
    let target = |format, write_mask| {
        Some(gpu::ColorTargetState {
            format,
            blend: None,
            write_mask,
        })
    };
    LazyRenderPipeline::new(
        &r.device,
        &gpu::RenderPipelineDescriptor {
            label: Some("taa_scale_test"),
            layout: Some(&layout),
            vertex: gpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(gpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                targets: &[
                    target(formats::HDR_FORMAT, gpu::ColorWrites::ALL),
                    target(
                        formats::TAA_DEPTH_HISTORY_FORMAT,
                        gpu::ColorWrites::RED | gpu::ColorWrites::GREEN,
                    ),
                ],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        },
    )
}

/// Texts to replace in the shader, each there once.
type Edits = &'static [(&'static str, &'static str)];

/// The full path with one part as it is at half scale. Two parts are not here, since they change
/// nothing in a moving picture: the footprint of the clamp's cross, which no frame with a history
/// reads while the filter's own statistics are in use, and the settled detail of a still camera.
const PUT_BACK: [(&str, Edits); 6] = [
    (
        "everything (the path as it was)",
        &[(
            "const TAA_FULL_FILTER_MIN_SCALE: f32 = 0.65;",
            "const TAA_FULL_FILTER_MIN_SCALE: f32 = 0.75;",
        )],
    ),
    (
        "the filter without its corners",
        &[
            (
                "accumulated = accumulated +\n            corner0",
                "let unused_sum =\n            corner0",
            ),
            (
                "weight = dot(weights_x, vec4<f32>(1.0)) * dot(weights_y, vec4<f32>(1.0));",
                "",
            ),
            (
                "footprint_min = min(\n            footprint_min,",
                "let unused_min = min(\n            footprint_min,",
            ),
            (
                "footprint_max = max(\n            footprint_max,",
                "let unused_max = max(\n            footprint_max,",
            ),
        ],
    ),
    (
        "the clamp's own cross",
        &[(
            "use_fractional_statistics = reconstruction_scale >= TAA_FULL_FILTER_MIN_SCALE;",
            "use_fractional_statistics = false;",
        )],
    ),
    (
        "the frozen coverage",
        &[("clamp(reconstructed.weight / 0.74, 0.25, 2.0),", "0.784,")],
    ),
    (
        "depth and velocity at the output pixel",
        &[(
            "reconstruction_scale >= TAA_FULL_FILTER_MIN_SCALE && reconstruction_scale < 0.95",
            "false",
        )],
    ),
    (
        "no detail lock",
        &[(
            "camera_moving && depth < TAA_SKY_DEPTH &&\n                reconstructed.stddev.x",
            "false && depth < TAA_SKY_DEPTH &&\n                reconstructed.stddev.x",
        )],
    ),
];

fn put_back(edits: Edits) -> String {
    let mut source = TAA_SHADER_WGSL.to_owned();
    for (from, to) in edits {
        assert_eq!(source.matches(from).count(), 1, "{from}");
        source = source.replacen(from, to, 1);
    }
    source
}

#[test]
fn the_variants_with_a_part_put_back_are_valid() {
    for (name, edits) in PUT_BACK {
        let source = put_back(edits);
        let module = gpu::naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&source)));
        gpu::naga::valid::Validator::new(
            gpu::naga::valid::ValidationFlags::all(),
            gpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    }
}

/// 0.67 leaves about as many dots as 0.75, and changes about as much from picture to picture in a
/// slow drive, where a filter that pulses shows. Many of the dots are real: thin leaning poles have
/// them in a supersampled picture too, so a blurrier resolve has fewer, half scale the fewest.
/// The limits: a model of this resolve on the processor, over scenes like this one, had 0.88 to
/// 1.02 times the dots of 0.75 at 0.67 and up to 1.2 times its change; a game had 0.65 times the
/// dots. In that model the path as it was stays below the limit too: this bounds what the full path
/// does and does not show that it is the better one. Which path is taken is the first test's. The
/// parts put back are printed only.
#[test]
fn thin_detail_in_motion_is_as_calm_at_two_thirds_as_at_three_quarters() {
    let Some(mut eng) = engine() else {
        return;
    };
    // About a third of an output pixel a frame at ten metres; then a tenth of that.
    let (drive_speed, slow) = (0.015, 0.0015);
    let [three_quarters, two_thirds, half] =
        [0.75, 0.67, 0.5].map(|scale| mean_dots(&drive(&mut eng, scale, drive_speed)));
    report(&format!(
        "dots per picture: {three_quarters:.1} at 0.75, {two_thirds:.1} at 0.67, {half:.1} at 0.5"
    ));
    let [slow_three_quarters, slow_two_thirds] =
        [0.75, 0.67].map(|scale| mean_step(&drive(&mut eng, scale, slow)));
    report(&format!(
        "change per picture, slow: {slow_three_quarters:.3} at 0.75, {slow_two_thirds:.3} at 0.67"
    ));
    for (name, edits) in PUT_BACK {
        eng.renderer.taa_pipeline = pipeline(&eng.renderer, put_back(edits));
        let count = mean_dots(&drive(&mut eng, 0.67, drive_speed));
        report(&format!("dots at 0.67 with {name}: {count:.1}"));
    }
    assert!(
        three_quarters >= 10.0,
        "nothing to count: {three_quarters} dots at 0.75"
    );
    assert!(
        two_thirds <= 1.25 * three_quarters,
        "{two_thirds} dots at 0.67, {three_quarters} at 0.75"
    );
    assert!(
        slow_two_thirds <= 1.35 * slow_three_quarters,
        "0.67 changes by {slow_two_thirds} a picture, 0.75 by {slow_three_quarters}"
    );
}
