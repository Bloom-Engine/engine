//! The full TAA between half scale and 0.75: which path a render scale takes, the numbers that path
//! uses, and the single-pixel dots and the sharpness of thin detail before the sky under a moving
//! camera.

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

/// What a frame draws, with its camera `at` somewhere along its way.
type Scene = fn(&mut Renderer, f32);

/// Dark poles and wires a pixel or less across before the sky, bright stakes on dark ground, all
/// leaning, seen by a camera that has moved `x` metres sideways and turns a little with it.
fn thin_lines(r: &mut Renderer, x: f32) {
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
}

/// The brightness of a picture of `scene`, 0 to 255, or nothing without a `shot`.
fn frame(eng: &mut EngineState, scene: Scene, at: f32, shot: bool) -> Vec<f32> {
    eng.begin_frame();
    scene(&mut eng.renderer, at);
    eng.renderer.screenshot_requested = shot;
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

/// The counted pictures of a drive through `scene` at `speed` a frame, with the same jitter in
/// every one.
fn drive(eng: &mut EngineState, scene: Scene, scale: f32, speed: f32) -> Vec<Vec<f32>> {
    drive_for(eng, scene, scale, speed, COUNTED)
}

/// `drive` with `counted` pictures.
fn drive_for(
    eng: &mut EngineState,
    scene: Scene,
    scale: f32,
    speed: f32,
    counted: u32,
) -> Vec<Vec<f32>> {
    eng.renderer.set_render_scale(scale);
    eng.renderer.reset_temporal_history();
    for i in 0..WARM {
        frame(eng, scene, i as f32 * speed, false);
    }
    (WARM..WARM + counted)
        .map(|i| frame(eng, scene, i as f32 * speed, true))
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

/// The mean absolute Laplacian: how much fine detail the pictures hold, real or not.
fn sharpness(pictures: &[Vec<f32>]) -> f64 {
    let (w, h) = (W as usize, H as usize);
    let mut sum = 0.0;
    for picture in pictures {
        for y in 1..h - 1 {
            for i in y * w + 1..(y + 1) * w - 1 {
                let around = picture[i - 1] + picture[i + 1] + picture[i - w] + picture[i + w];
                sum += f64::from((4.0 * picture[i] - around).abs());
            }
        }
    }
    sum / (pictures.len() * (w - 2) * (h - 2)) as f64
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
    pipeline_at(r, source, "fs_main")
}

/// The one of the full or of the fast resolve, by its entry point.
fn pipeline_at(r: &Renderer, source: String, entry: &'static str) -> LazyRenderPipeline {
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
                entry_point: Some(entry),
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

/// 0.67 leaves about as many dots as 0.75, keeps the fine detail, and changes about as much from
/// picture to picture in a slow drive, where a filter that pulses shows. Many of the dots are real:
/// thin leaning poles have them in a supersampled picture too, so a blurrier resolve has fewer, half
/// scale the fewest. Hence the limits on both sides.
///
/// The upper ones: a model of this resolve on the processor, over scenes like this one, had 0.88 to
/// 1.02 times the dots of 0.75 at 0.67 and up to 1.2 times its change. The lower one on the dots: on one GPU 0.67 had 0.90 times the dots of 0.75, the path as it
/// was 0.78 and half scale 0.27, so 0.6 is between a resolve that keeps the poles and one that loses
/// them. The lower one on the sharpness is reasoned, not measured: a line thinner than a render
/// pixel is drawn wider and fainter by the ratio of the scales, 0.89, which without any help from
/// the history leaves 0.89 squared, 0.8, of its Laplacian; half scale would leave 0.44.
///
/// The path as it was is within these limits too: they bound what the full path does and do not
/// show that it is the better one. Which path is taken is the first test's. The parts put back are
/// printed only.
#[test]
fn thin_detail_in_motion_at_two_thirds_is_near_three_quarters() {
    let Some(mut eng) = engine() else {
        return;
    };
    // About a third of an output pixel a frame at ten metres; then a tenth of that.
    let (drive_speed, slow) = (0.015, 0.0015);
    let [(three_quarters, sharp_three_quarters), (two_thirds, sharp_two_thirds), (half, sharp_half)] =
        [0.75, 0.67, 0.5].map(|scale| {
            let pictures = drive(&mut eng, thin_lines, scale, drive_speed);
            (mean_dots(&pictures), sharpness(&pictures))
        });
    report(&format!(
        "dots per picture: {three_quarters:.1} at 0.75, {two_thirds:.1} at 0.67, {half:.1} at 0.5"
    ));
    report(&format!(
        "sharpness: {sharp_three_quarters:.3} at 0.75, {sharp_two_thirds:.3} at 0.67, \
         {sharp_half:.3} at 0.5"
    ));
    let [slow_three_quarters, slow_two_thirds] =
        [0.75, 0.67].map(|scale| mean_step(&drive(&mut eng, thin_lines, scale, slow)));
    report(&format!(
        "change per picture, slow: {slow_three_quarters:.3} at 0.75, {slow_two_thirds:.3} at 0.67"
    ));
    for (name, edits) in PUT_BACK {
        eng.renderer.taa_pipeline = pipeline(&eng.renderer, put_back(edits));
        let pictures = drive(&mut eng, thin_lines, 0.67, drive_speed);
        report(&format!(
            "dots at 0.67 with {name}: {:.1}, sharpness {:.3}",
            mean_dots(&pictures),
            sharpness(&pictures)
        ));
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
        two_thirds >= 0.6 * three_quarters,
        "thin detail is lost: {two_thirds} dots at 0.67, {three_quarters} at 0.75"
    );
    assert!(
        sharp_two_thirds >= 0.7 * sharp_three_quarters,
        "detail is lost: sharpness {sharp_two_thirds} at 0.67, {sharp_three_quarters} at 0.75"
    );
    assert!(
        slow_two_thirds <= 1.35 * slow_three_quarters,
        "0.67 changes by {slow_two_thirds} a picture, 0.75 by {slow_three_quarters}"
    );
}

/// `set_taa_soft_current`.
#[cfg(all(feature = "models3d", not(target_arch = "wasm32")))]
#[path = "taa_soft_tests.rs"]
mod soft_current;

/// `set_taa_near_match`.
#[cfg(all(feature = "models3d", not(target_arch = "wasm32")))]
#[path = "taa_near_tests.rs"]
mod near_match;

/// The kind of picture a game counted its dots in: a distant stand of small cut-out trees, dark
/// before a bright sky and before each other, and a far island's edge before the same sky.
#[cfg(all(feature = "models3d", not(target_arch = "wasm32")))]
mod distant_stand {
    use super::*;
    use crate::models::{MaterialAlphaMode, MeshData};
    use crate::renderer::Vertex3D;

    const STAND: u64 = 0x07AA_57A2;
    /// The tree picture's size.
    const TEXELS: u32 = 32;
    const ROWS: u32 = 13;
    /// Metres of the camera above the sea.
    const EYE: f32 = 60.0;
    /// The island's distance: past the 10 km from which the far match counts all as equally far.
    const ISLAND: f32 = 14_000.0;

    /// 0 to 1, always the same for the same `i`.
    pub(super) fn noise(i: u32) -> f32 {
        let mut h = i.wrapping_mul(0x9E37_79B9);
        h ^= h >> 15;
        h = h.wrapping_mul(0x85EB_CA6B);
        h ^= h >> 13;
        (h & 0xFFFF) as f32 / 65_535.0
    }

    /// A ragged crown with holes and a few lighter clumps, on a trunk.
    fn tree() -> Vec<u8> {
        (0..TEXELS * TEXELS)
            .flat_map(|i| {
                let (x, y) = (i % TEXELS, i / TEXELS);
                let clump = noise(1000 + y / 3 * 16 + x / 3);
                let half = (y + 2) as f32 * 0.45 * (0.6 + 0.4 * noise(2000 + y / 4));
                let off = (x as f32 - 15.5).abs();
                let solid = if y < 28 {
                    off < half && clump > 0.22
                } else {
                    off < 2.0
                };
                let [r, g, b] = if clump > 0.8 {
                    [92, 100, 70]
                } else {
                    [46, 54, 38]
                };
                [r, g, b, if solid { 255 } else { 0 }]
            })
            .collect()
    }

    /// A row's distance and the height of its ground, a slope that rises past the horizon.
    fn row(row: u32) -> (f32, f32) {
        let away = 260.0 + row as f32 * 50.0;
        (away, EYE + away * (-0.1 + 0.0125 * row as f32))
    }

    pub(super) fn vertex(position: [f32; 3], shade: f32, uv: [f32; 2]) -> Vertex3D {
        Vertex3D {
            position,
            normal: [0.0, 0.0, 1.0],
            color: [shade, shade, shade, 1.0],
            uv,
            ..Default::default()
        }
    }

    pub(super) fn mesh(
        vertices: Vec<Vertex3D>,
        indices: Vec<u32>,
        cutout: Option<u32>,
    ) -> MeshData {
        MeshData {
            material_name: None,
            vertices: vertices.into(),
            secondary_tex_coords: None,
            fabric: None,
            indices,
            texture_idx: cutout,
            normal_texture_idx: None,
            metallic_roughness_texture_idx: None,
            specular_glossiness_factor: None,
            emissive_texture_idx: None,
            occlusion_texture_idx: None,
            metallic_factor: 0.0,
            roughness_factor: 1.0,
            emissive_factor: [0.0; 3],
            alpha_mode: if cutout.is_some() {
                MaterialAlphaMode::Mask
            } else {
                MaterialAlphaMode::Opaque
            },
            alpha_cutoff: 0.5,
            alpha_coverage_mips: cutout.is_some(),
            double_sided: true,
            transmission: Default::default(),
            layered_pbr: Default::default(),
            texture_params: Default::default(),
            morph: None,
        }
    }

    /// About 1,270 cards, 9 to 15 metres high, four metres apart in rows: 4 to 20 pixels each.
    fn trees(texture: u32) -> MeshData {
        let (mut vertices, mut indices) = (Vec::new(), Vec::new());
        for i in 0..ROWS {
            let (away, ground) = row(i);
            for column in 0..(away * 0.7 / 4.0) as u32 {
                let k = i * 200 + column;
                let x = -0.6 * away + column as f32 * 4.0 + 3.0 * noise(k);
                let height = 9.0 + 6.0 * noise(k + 5000);
                let z = -away - 20.0 * noise(k + 9000);
                let shade = 0.5 + 0.5 * noise(k + 13_000);
                let (half, low) = (height * 0.5, ground - 1.0);
                let first = vertices.len() as u32;
                vertices.extend([
                    vertex([x - half, low, z], shade, [0.0, 1.0]),
                    vertex([x + half, low, z], shade, [1.0, 1.0]),
                    vertex([x + half, low + height, z], shade, [1.0, 0.0]),
                    vertex([x - half, low + height, z], shade, [0.0, 0.0]),
                ]);
                indices.extend([0, 1, 2, 0, 2, 3].map(|corner| first + corner));
            }
        }
        mesh(vertices, indices, Some(texture))
    }

    /// The island: a dark face whose upper edge has a step of up to 70 metres every 30 metres. A
    /// pixel is some 40 metres there.
    fn island() -> MeshData {
        let (mut vertices, mut indices) = (Vec::new(), Vec::new());
        for i in 0..=512u32 {
            let along = i as f32;
            let hills = (along / 512.0 * std::f32::consts::PI).sin()
                * (0.6 + 0.4 * (along * 0.043).sin())
                * 240.0;
            let x = along * 30.0 - 3000.0;
            let top = 120.0 + hills + 70.0 * noise(20_000 + i);
            vertices.push(vertex([x, 0.0, -ISLAND], 0.1, [0.0; 2]));
            vertices.push(vertex([x, top, -ISLAND], 0.1, [0.0; 2]));
            if i > 0 {
                let here = i * 2;
                indices.extend([here - 2, here, here + 1, here - 2, here + 1, here - 1]);
            }
        }
        mesh(vertices, indices, None)
    }

    /// The scene from `z`, turned by `yaw` to the right, leaning a little so that no edge lies
    /// along the pixels.
    fn view(r: &mut Renderer, z: f32, yaw: f32) {
        r.set_clear_color(215.0, 228.0, 245.0, 255.0);
        let (sin, cos) = yaw.sin_cos();
        let (x, ahead) = (sin * 100.0, z - cos * 100.0);
        r.begin_mode_3d(0.0, EYE, z, x, EYE, ahead, 0.05, 1.0, 0.0, 30.0, 0.0);
        r.set_directional_light(0.4, 0.8, 0.4, 255.0, 250.0, 240.0, 1.0);
        r.set_ambient_light(200.0, 210.0, 230.0, 0.5);
        r.draw_plane(0.0, 0.0, 0.0, 60_000.0, 60_000.0, 60.0, 75.0, 90.0, 255.0);
        for i in 0..ROWS {
            // The ground behind each row, below the crowns: the last ones stand before the sky.
            let (away, ground) = row(i);
            let (away, top) = (f64::from(away), f64::from(ground) - 5.0);
            r.draw_cube(
                away * -0.25,
                top * 0.5,
                -away - 24.0,
                away * 0.72,
                top,
                4.0,
                40.0,
                46.0,
                34.0,
                255.0,
            );
        }
        r.draw_model_cached(STAND, [0.0; 3], 1.0, [1.0; 4]);
    }

    /// Straight ahead by `metres`.
    fn approach(r: &mut Renderer, metres: f32) {
        view(r, -metres, 0.0);
    }

    /// On the spot, to the right by `angle` radians.
    fn turn(r: &mut Renderer, angle: f32) {
        view(r, 0.0, angle);
    }

    /// Prints the dots and the sharpness at 0.75, at 0.67, and at 0.67 with the path as it was, each
    /// without and with the far match. The path as it was has fewer dots because it is blurrier, so
    /// nothing is asserted about them: only that there is something to count. (A supersampled drawing of the
    /// scene on the processor has some 100 dots, all of them real.)
    #[test]
    fn a_distant_stand_and_a_far_edge_before_the_sky() {
        let Some(mut eng) = engine() else {
            return;
        };
        let r = &mut eng.renderer;
        r.set_camera_clip_planes(1.0, 100_000.0);
        let texture =
            r.register_texture_kind_with_alpha_coverage(TEXELS, TEXELS, &tree(), false, Some(0.5));
        assert!(r.cache_model_if_static(STAND, &[trees(texture), island()]));
        // The approach moves the nearest trees by up to about a pixel a frame and the island not at
        // all; the turn moves everything by 0.4 of a pixel.
        let motions: [(&str, Scene, f32); 2] =
            [("approach", approach, 1.5), ("slow turn", turn, 0.0012)];
        let mut least = f64::MAX;
        for (path, scales) in [("full path", &[0.75, 0.67][..]), ("old path", &[0.67][..])] {
            if path == "old path" {
                let (_, edits) = PUT_BACK[0];
                eng.renderer.taa_pipeline = pipeline(&eng.renderer, put_back(edits));
            }
            for (motion, scene, speed) in motions {
                for far_match in [false, true] {
                    eng.renderer.set_taa_far_match(far_match);
                    for &scale in scales {
                        let pictures = drive(&mut eng, scene, scale, speed);
                        let dots = mean_dots(&pictures);
                        least = least.min(if scale == 0.75 { dots } else { f64::MAX });
                        report(&format!(
                            "distant stand, {motion}, far match {}, {scale} {path}: {dots:.1} \
                             dots, sharpness {:.3}",
                            if far_match { "on" } else { "off" },
                            sharpness(&pictures)
                        ));
                    }
                }
            }
        }
        assert!(least >= 10.0, "nothing to count: {least} dots at 0.75");
    }

    /// Counted frames for the beat: four rounds of the jitter, of which the drift's window leaves
    /// three.
    const BEAT_COUNTED: u32 = 4 * COUNTED;

    /// How much of `values`, one for each picture, comes back with every round of the jitter: the
    /// correlation of the values with those a round later, and the distance from the highest to the
    /// lowest of the round's sixteen means, in percent of the mean value. The slow drift, a mean over
    /// one round around each value, is taken off first.
    fn beat(values: &[f64]) -> (f64, f64) {
        let round = COUNTED as usize;
        let rest: Vec<f64> = values
            .windows(round + 1)
            .map(|near| {
                let ends = (near[0] + near[round]) * 0.5;
                let drift = (ends + near[1..round].iter().sum::<f64>()) / round as f64;
                near[round / 2] - drift
            })
            .collect();
        let product = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let (early, late) = (&rest[..rest.len() - round], &rest[round..]);
        let power = (product(early, early) * product(late, late)).sqrt();
        let (mut low, mut high) = (f64::MAX, f64::MIN);
        for phase in 0..round {
            let same = rest.iter().skip(phase).step_by(round);
            let mean = same.clone().sum::<f64>() / same.count() as f64;
            low = low.min(mean);
            high = high.max(mean);
        }
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        (
            product(early, late) / power.max(1e-12),
            100.0 * (high - low) / mean.max(1e-12),
        )
    }

    #[test]
    fn a_beat_is_told_from_a_drift() {
        let series = |swing: f64| -> Vec<f64> {
            (0..BEAT_COUNTED)
                .map(|i| 100.0 + 0.5 * f64::from(i) + if i % COUNTED == 5 { swing } else { 0.0 })
                .collect()
        };
        let (again, height) = beat(&series(0.0));
        assert!(again.abs() < 0.01 && height < 0.01, "{again} {height}");
        // One picture in sixteen higher by 40, on a mean of 118.25.
        let (again, height) = beat(&series(40.0));
        assert!(again > 0.99, "{again}");
        assert!((height - 4000.0 / 118.25).abs() < 0.01, "{height}");
    }

    /// Prints the beat of the dots and of the sharpness with the jitter's sixteen frames at 0.67, for
    /// the full path and the path as it was, in a slow approach and a slow turn. A game at 0.68 had a
    /// strong one with the path as it was (38 to 57 % of the mean) and a weaker one with the full path
    /// (6, 9 and 27 % in three motions); this scene need not, so nothing is asserted about the paths.
    #[test]
    fn the_beat_of_a_distant_stand_with_the_jitter() {
        let Some(mut eng) = engine() else {
            return;
        };
        let r = &mut eng.renderer;
        r.set_camera_clip_planes(1.0, 100_000.0);
        let texture =
            r.register_texture_kind_with_alpha_coverage(TEXELS, TEXELS, &tree(), false, Some(0.5));
        assert!(r.cache_model_if_static(STAND, &[trees(texture), island()]));
        r.set_taa_far_match(false);
        let motions: [(&str, Scene, f32); 2] = [
            ("slow approach", approach, 0.5),
            ("slow turn", turn, 0.0012),
        ];
        for path in ["full path", "old path"] {
            if path == "old path" {
                let (_, edits) = PUT_BACK[0];
                eng.renderer.taa_pipeline = pipeline(&eng.renderer, put_back(edits));
            }
            for (motion, scene, speed) in motions {
                let pictures = drive_for(&mut eng, scene, 0.67, speed, BEAT_COUNTED);
                let counts: Vec<f64> = pictures.iter().map(|p| dots(p) as f64).collect();
                let sharp: Vec<f64> = pictures
                    .iter()
                    .map(|p| sharpness(std::slice::from_ref(p)))
                    .collect();
                let ((dots_again, dots_height), (sharp_again, sharp_height)) =
                    (beat(&counts), beat(&sharp));
                report(&format!(
                    "beat over {COUNTED} frames, {motion}, 0.67 {path}: dots {dots_again:.2}, high \
                     to low {dots_height:.1} % of {:.1}; sharpness {sharp_again:.2}, {sharp_height:.2} \
                     % of {:.3}",
                    mean_dots(&pictures),
                    sharpness(&pictures)
                ));
            }
        }
    }
}
