//! Per-material temporal-reactive coverage (docs/temporal-reactive-coverage.md).
//!
//! A thin, still overlay at alpha 0.2 lies over a slanted hard edge under TAA for 60 frames. By
//! default its coverage rejects a fifth of the edge's history every frame (tests/
//! taa_reactive_fraction.rs), so the edge is smoothed over a shorter window than without it. With
//! the overlay's coverage turned off
//! (`set_material_reactive_profile(suffix, 0)`) the edge is as smooth as with no overlay at all,
//! at native resolution and at half (TSR).
//! Smoothness is the step energy between neighbouring rows across the edge, over the edge's
//! contrast squared. A custom material with an authored `fs_reactive` is turned off and on by
//! handle (`set_material_reactive`).

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D};

const SIZE: u32 = 96;
const BOARD: u64 = 0x0EAC_7001;
const OVERLAY: u64 = 0x0EAC_7002;
const PARTICLE: u64 = 0x0EAC_7003;
const OVERLAY_NAME: &str = "test_eye_occlusion";

fn engine() -> Option<EngineState> {
    engine_sized(SIZE)
}

fn engine_sized(size: u32) -> Option<EngineState> {
    engine_with(size, false)
}

/// `timestamps`: with the adapter's features, for the profiler's GPU times.
fn engine_with(size: u32, timestamps: bool) -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        backend_options: gpu::BackendOptions::from_env_or_default(),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    if adapter.get_info().device_type == gpu::DeviceType::Cpu {
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        required_features: if timestamps {
            adapter.features()
        } else {
            gpu::Features::empty()
        },
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, size, size));
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    let r = &mut eng.renderer;
    r.set_taa_enabled(true);
    r.set_render_scale(1.0);
    r.set_ssao_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    r.set_manual_exposure(1.0);
    r.set_motion_blur_enabled(false);
    r.set_aerial_perspective_strength(0.0);
    r.set_shadows_enabled(false);
    r.set_transparency_composition_mode(0);
    // no sky light: the board's own emission alone
    r.load_env_from_hdr(4, 2, &[0.0; 4 * 2 * 3]);
    r.set_env_intensity(0.0);
    Some(eng)
}

fn mesh(
    name: &str,
    corners: [[f32; 2]; 4],
    z: f32,
    color: [f32; 4],
    emissive: f32,
    blend: bool,
) -> MeshData {
    let v = |[x, y]: [f32; 2]| Vertex3D {
        position: [x, y, z],
        normal: [0.0, 0.0, 1.0],
        color,
        uv: [0.0; 2],
        joints: [0.0; 4],
        weights: [1.0, 0.0, 0.0, 0.0],
        tangent: [1.0, 0.0, 0.0, 1.0],
    };
    MeshData {
        material_name: Some(name.into()),
        vertices: corners.map(v).to_vec().into(),
        secondary_tex_coords: None,
        fabric: None,
        indices: vec![0, 1, 2, 0, 2, 3],
        texture_idx: None,
        normal_texture_idx: None,
        metallic_roughness_texture_idx: None,
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: None,
        metallic_factor: 0.0,
        roughness_factor: 1.0,
        emissive_factor: [emissive; 3],
        alpha_mode: if blend {
            MaterialAlphaMode::Blend
        } else {
            MaterialAlphaMode::Opaque
        },
        alpha_cutoff: 0.0,
        alpha_coverage_mips: false,
        double_sided: true,
        transmission: Default::default(),
        layered_pbr: Default::default(),
        texture_params: Default::default(),
        morph: None,
    }
}

/// A bright and a dark half meeting on an edge that leans a tenth of a pixel a row, and a still
/// black overlay at alpha 0.2 just in front of its middle.
fn cache_scene(r: &mut Renderer) {
    let bright = mesh(
        "test_board_bright",
        [[-1.0, -1.0], [-0.1, -1.0], [0.1, 1.0], [-1.0, 1.0]],
        0.0,
        [1.0; 4],
        0.8,
        false,
    );
    let dark = mesh(
        "test_board_dark",
        [[-0.1, -1.0], [1.0, -1.0], [1.0, 1.0], [0.1, 1.0]],
        0.0,
        [1.0; 4],
        0.08,
        false,
    );
    assert!(r.cache_model_if_static(BOARD, &[bright, dark]));
    let overlay = mesh(
        OVERLAY_NAME,
        [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
        0.02,
        [0.0, 0.0, 0.0, 0.2],
        0.0,
        true,
    );
    assert!(r.cache_model_if_static(OVERLAY, &[overlay]));
}

/// Luminance rows of the last of `frames` still frames.
fn hold(eng: &mut EngineState, frames: u32, overlay: bool) -> Vec<Vec<f32>> {
    eng.renderer.reset_temporal_history();
    let mut shot = None;
    for i in 0..frames {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 30.0, 0.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.0);
        r.draw_model_cached(BOARD, [0.0; 3], 1.0, [1.0; 4]);
        if overlay {
            r.draw_model_cached(OVERLAY, [0.0; 3], 1.0, [1.0; 4]);
        }
        if i + 1 == frames {
            r.screenshot_requested = true;
        }
        eng.end_frame();
        if i + 1 == frames {
            shot = eng.renderer.screenshot_data.take();
        }
    }
    let (w, h, data) = shot.expect("a screenshot");
    (0..h as usize)
        .map(|y| {
            (0..w as usize)
                .map(|x| {
                    let p = &data[(y * w as usize + x) * 4..][..3];
                    (f32::from(p[0]) + f32::from(p[1]) + f32::from(p[2])) / (3.0 * 255.0)
                })
                .collect()
        })
        .collect()
}

/// Step energy between neighbouring rows across the edge, where the overlay is, over the edge's
/// contrast squared, per row. A render-pixel stair puts a whole contrast into one pixel every
/// ten rows; a smoothed edge spreads a tenth of it over a pixel or two each row.
fn step_energy(rows: &[Vec<f32>]) -> f32 {
    let n = rows.len();
    let (top, bottom) = (n / 2 - 18, n / 2 + 18);
    let (left, right) = (n / 2 - 8, n / 2 + 8);
    let mut energy = 0.0;
    let mut contrast = 0.0;
    for y in top..bottom {
        for x in left..right {
            let d = rows[y + 1][x] - rows[y][x];
            energy += d * d;
        }
        let side = |from: usize| rows[y][from..from + 4].iter().sum::<f32>() / 4.0;
        contrast += side(left - 6) - side(right + 2);
    }
    let rows_counted = (bottom - top) as f32;
    let contrast = contrast / rows_counted;
    assert!(contrast > 0.1, "the edge is missing (contrast {contrast})");
    energy / (contrast * contrast * rows_counted)
}

#[test]
fn a_still_overlay_without_reactive_coverage_keeps_the_edge_smooth() {
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU device");
        return;
    };
    cache_scene(&mut eng.renderer);

    eng.renderer.set_taa_enabled(false);
    let aliased = step_energy(&hold(&mut eng, 4, false));
    eng.renderer.set_taa_enabled(true);
    let clean = step_energy(&hold(&mut eng, 60, false));
    let default_rows = hold(&mut eng, 60, true);
    let default = step_energy(&default_rows);
    let paths = eng.renderer.quality_runtime_paths_json();
    assert!(
        paths.contains("\"temporal_reactive\":{\"enabled\":true,\"active\":true"),
        "the blended overlay did not select reactive TAA"
    );

    // A scale of 1 is the default exactly, and a suffix that names nothing changes nothing.
    assert!(eng
        .renderer
        .set_material_reactive_profile("_not_this_one", 0.0));
    assert!(eng
        .renderer
        .set_material_reactive_profile(OVERLAY_NAME, 1.0));
    let same = hold(&mut eng, 60, true);
    assert_eq!(same, default_rows, "scale 1 must be the default coverage");

    assert!(eng
        .renderer
        .set_material_reactive_profile("_occlusion", 0.0));
    assert_eq!(eng.renderer.material_reactive_cut(OVERLAY_NAME), 1.0);
    let off = step_energy(&hold(&mut eng, 60, true));
    assert!(eng
        .renderer
        .set_material_reactive_profile("_occlusion", 0.5));
    let half = step_energy(&hold(&mut eng, 60, true));

    // TSR: half the render resolution.
    eng.renderer.set_render_scale(0.5);
    assert!(eng
        .renderer
        .set_material_reactive_profile("_occlusion", 1.0));
    let tsr_clean = step_energy(&hold(&mut eng, 60, false));
    let tsr_default = step_energy(&hold(&mut eng, 60, true));
    assert!(eng
        .renderer
        .set_material_reactive_profile("_occlusion", 0.0));
    let tsr_off = step_energy(&hold(&mut eng, 60, true));
    eng.renderer.set_render_scale(1.0);

    assert!(eng
        .renderer
        .set_material_reactive_profile("_occlusion", 1.0));
    let back = hold(&mut eng, 60, true);
    assert_eq!(
        back, default_rows,
        "clearing the rule brings the default back"
    );
    assert!(!eng.renderer.set_material_reactive_profile("", 0.0));
    assert!(!eng.renderer.set_material_reactive_profile("x", 1.5));

    println!(
        "row step energy / contrast^2 per row: no TAA {aliased:.4}; native: no overlay \
         {clean:.4}, overlay default {default:.4}, scale 0.5 {half:.4}, off {off:.4}; \
         TSR 0.5: no overlay {tsr_clean:.4}, overlay default {tsr_default:.4}, off {tsr_off:.4}"
    );
    assert!(
        aliased > 3.0 * clean,
        "the scene must show a stair without TAA ({aliased:.4} vs {clean:.4})"
    );
    assert!(
        default > off && default <= 2.0 * clean && tsr_default <= 2.0 * tsr_clean,
        "the default overlay coverage must cost some edge smoothing, in proportion to its alpha \
         ({default:.4} vs {clean:.4} without it and {off:.4} with it off, TSR {tsr_default:.4} \
         vs {tsr_clean:.4})"
    );
    for (label, off, clean) in [("native", off, clean), ("TSR", tsr_off, tsr_clean)] {
        assert!(
            (off - clean).abs() <= 0.15 * clean,
            "{label}: with its coverage off the overlay's edge must match the edge without it \
             ({off:.4} vs {clean:.4})"
        );
    }
    // The history footprint keeps the coverage as a fraction, so a half scale lies between.
    assert!(
        off <= half && half <= default,
        "a half scale must lie between none and the full coverage ({off:.4}, {half:.4}, \
         {default:.4})"
    );
}

const PARTICLE_SHADER: &str = r#"
#include "material_abi.wgsl"

struct ParticleInput {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) color: vec4<f32>,
  @location(3) uv: vec2<f32>,
  @location(4) joints: vec4<f32>,
  @location(5) weights: vec4<f32>,
  @location(6) tangent: vec4<f32>,
  @location(7) instance_pos: vec3<f32>,
  @location(8) instance_rot_y: f32,
  @location(9) instance_scale: f32,
  @location(10) instance_tint: vec4<f32>,
};

struct VsOut {
  @builtin(position) clip_position: vec4<f32>,
  @location(0) tint: vec4<f32>,
};

@vertex
fn vs_main(in: ParticleInput) -> VsOut {
  var out: VsOut;
  let world = in.position * in.instance_scale + in.instance_pos;
  out.clip_position = view.view_proj * vec4<f32>(world, 1.0);
  out.tint = in.color * in.instance_tint;
  return out;
}

@fragment
fn fs_main(in: VsOut) -> TranslucentOut {
  var out: TranslucentOut;
  out.hdr = in.tint;
  return out;
}

@fragment
fn fs_reactive(in: VsOut) -> ReactiveTranslucentOut {
  var out: ReactiveTranslucentOut;
  out.hdr = in.tint;
  out.reactive = in.tint.a;
  return out;
}
"#;

#[test]
fn a_custom_material_turns_its_authored_coverage_off_and_on() {
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU device");
        return;
    };
    let quad = mesh(
        "test_particle",
        [[-0.3, -0.3], [0.3, -0.3], [0.3, 0.3], [-0.3, 0.3]],
        0.0,
        [1.0, 1.0, 1.0, 0.2],
        0.0,
        true,
    );
    assert!(eng.renderer.cache_model_if_static(PARTICLE, &[quad]));
    let material = eng
        .renderer
        .compile_material_instanced_bucket(PARTICLE_SHADER, 3, false)
        .expect("the particle material compiles");
    let instances = eng
        .renderer
        .create_instance_buffer(&[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0], 1);
    let active = |eng: &mut EngineState| {
        for _ in 0..3 {
            eng.begin_frame();
            let r = &mut eng.renderer;
            r.begin_mode_3d(0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 30.0, 0.0);
            r.submit_material_draw_instanced(material, PARTICLE, 0, instances, 1);
            eng.end_frame();
        }
        eng.renderer
            .quality_runtime_paths_json()
            .contains("\"temporal_reactive\":{\"enabled\":true,\"active\":true")
    };
    assert!(
        active(&mut eng),
        "the authored coverage selects reactive TAA"
    );
    assert!(eng.renderer.set_material_reactive(material, 0));
    assert!(
        !active(&mut eng),
        "turned off, the custom material alone must not select reactive TAA"
    );
    assert!(eng.renderer.set_material_reactive(material, 1));
    assert!(active(&mut eng), "turned on again, it selects it again");
    assert!(!eng.renderer.set_material_reactive(material, 2));
    assert!(!eng.renderer.set_material_reactive(0, 0));
    assert!(!eng.renderer.set_material_reactive(9999, 0));
    eng.renderer.destroy_instance_buffer(instances);
}

/// How a test's material comes to its first reactive draw.
#[derive(Clone, Copy, PartialEq)]
enum Sibling {
    /// The game waits until `materials_ready`.
    Ahead,
    /// The game draws at once.
    AtTheDraw,
}

/// The board under a glowing card of `shader`, with a still overlay that writes no coverage but
/// makes every frame reactive: the last of 40 frames, from an engine of its own.
fn glow(shader: &str, sibling: Sibling, muted: bool) -> Option<Vec<Vec<f32>>> {
    let mut eng = engine()?;
    cache_scene(&mut eng.renderer);
    let quad = mesh(
        "test_particle",
        [[-0.4, -0.4], [0.4, -0.4], [0.4, 0.4], [-0.4, 0.4]],
        0.04,
        [0.2, 0.2, 0.2, 0.2],
        0.0,
        true,
    );
    let r = &mut eng.renderer;
    assert!(r.cache_model_if_static(PARTICLE, &[quad]));
    assert!(r.set_material_reactive_profile(OVERLAY_NAME, 0.0));
    let instances = r.create_instance_buffer(&[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0], 1);
    let frame = |eng: &mut EngineState, material: Option<u32>, overlay: bool| {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 30.0, 0.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.0);
        r.draw_model_cached(BOARD, [0.0; 3], 1.0, [1.0; 4]);
        if overlay {
            r.draw_model_cached(OVERLAY, [0.0; 3], 1.0, [1.0; 4]);
        }
        if let Some(material) = material {
            r.submit_material_draw_instanced(material, PARTICLE, 0, instances, 1);
        }
        eng.end_frame();
    };
    let made = |eng: &EngineState, count: u32| {
        let paths = eng.renderer.quality_runtime_paths_json();
        paths.contains(&format!("\"reactive_custom_pipeline_count\":{count},"))
    };
    let ready = |eng: &mut EngineState| {
        let start = std::time::Instant::now();
        while !eng.renderer.materials_ready() {
            assert!(start.elapsed().as_secs() < 240, "never ready");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    };
    // Frames without the material: what they need is there afterwards.
    for _ in 0..3 {
        frame(&mut eng, None, false);
    }
    assert!(eng.renderer.materials_ready(), "nothing to make");
    let material = eng
        .renderer
        .compile_material_instanced_bucket(shader, 3, false)
        .expect("the material compiles");
    let own_coverage = shader.contains("fn fs_reactive");
    if sibling == Sibling::Ahead && own_coverage {
        ready(&mut eng);
        assert!(made(&eng, 1), "ready, and nothing was drawn with it");
    }
    if muted {
        assert!(eng.renderer.set_material_reactive(material, 0));
        assert!(made(&eng, 0), "the sibling of the other setting is gone");
    }
    if sibling == Sibling::Ahead && own_coverage && !muted {
        // A frame with this material alone, so that nothing else can be new in it.
        frame(&mut eng, Some(material), false);
        let paths = eng.renderer.quality_runtime_paths_json();
        assert!(paths.contains("\"temporal_reactive\":{\"enabled\":true,\"active\":true"));
        let paths: serde_json::Value = serde_json::from_str(&paths).expect("valid JSON");
        assert_eq!(
            paths["steady_state_resources"]["pipeline_creations"]["first_use"].as_u64(),
            Some(0),
            "the first reactive draw found its pipelines made"
        );
    } else {
        frame(&mut eng, Some(material), false);
    }
    eng.renderer.reset_temporal_history();
    for i in 0..40 {
        eng.renderer.screenshot_requested = i == 39;
        frame(&mut eng, Some(material), true);
        assert!(
            made(&eng, 1),
            "a reactive frame has the sibling it draws with"
        );
    }
    let (w, h, data) = eng.renderer.screenshot_data.take().expect("a screenshot");
    let luminance = |x: usize, y: usize| {
        let p = &data[(y * w as usize + x) * 4..][..3];
        p.iter().map(|c| f32::from(*c)).sum::<f32>() / (3.0 * 255.0)
    };
    let row = |y: usize| (0..w as usize).map(|x| luminance(x, y)).collect();
    Some((0..h as usize).map(row).collect())
}

/// The sibling is made while nothing is drawn with it, the first reactive draw then makes no
/// pipeline, and the picture is the one of a game that draws at once. Muted, the material draws
/// as one without `fs_reactive`.
#[test]
fn a_custom_material_finds_its_reactive_sibling_made() {
    // Past libtest, which keeps the prints of a test that passes.
    let say = |line: &str| {
        use std::io::Write;
        let _ = writeln!(std::io::stderr(), "reactive sibling ahead: {line}");
    };
    let Some(ahead) = glow(PARTICLE_SHADER, Sibling::Ahead, false) else {
        say("skipped, no GPU device");
        return;
    };
    let run = |shader: &str, sibling, muted| glow(shader, sibling, muted).expect("a device");
    let at_the_draw = run(PARTICLE_SHADER, Sibling::AtTheDraw, false);
    assert!(
        ahead == at_the_draw,
        "made ahead or at the draw: one picture"
    );

    let (plain, _) = PARTICLE_SHADER
        .split_once("@fragment\nfn fs_reactive")
        .expect("the authored coverage");
    let plain = run(plain, Sibling::Ahead, false);
    let muted = run(PARTICLE_SHADER, Sibling::Ahead, true);
    assert!(muted == plain, "muted, it draws as without `fs_reactive`");
    assert!(muted != ahead, "its coverage shows in the picture");
    say("ran");
}

// ---------------------------------------------------------------------------------------------
// Opaque and cut-out materials in the platform upscaler's reactive mask
// (`set_material_reactive_value`, an authored `fs_reactive_mask`; material_reactive_mask.rs).
//
// A cut-out card in front of a board, under the platform upscaler at render scale 0.75. The card's
// left half survives the alpha cut and its right half is cut away. With no value the mask is not
// drawn and the frames are byte-identical to a rule that names nothing; with 0.8 the mask holds
// about 0.8 on the left half only. A card sweeping sideways leaves a trail that the mask shortens.

const MASK_SIZE: u32 = 128;
const MASK_SCALE: f32 = 0.75;
const MASK_BOARD: u64 = 0x0EAC_7101;
const MASK_CARD: u64 = 0x0EAC_7102;
const MASK_CUSTOM: u64 = 0x0EAC_7103;

/// An engine with the platform upscaler in use and taking a mask, else `None` (said as "skip:").
fn upscaled_engine() -> Option<EngineState> {
    let mut eng = engine_sized(MASK_SIZE)?;
    let r = &mut eng.renderer;
    r.set_render_scale(MASK_SCALE);
    if !r.set_platform_upscaler(true) || !r.platform_upscaler_limits()?.reactive_mask {
        eprintln!("skip: no platform upscaler taking a reactive mask here");
        return None;
    }
    Some(eng)
}

/// A quad of two halves split at x = 0; `alphas` are the halves' vertex alphas, uv.x runs 0..1.
fn halves(
    name: &str,
    half_width: f32,
    z: f32,
    alphas: [f32; 2],
    alpha_mode: MaterialAlphaMode,
) -> MeshData {
    let (w, h) = (half_width, 0.4);
    let v = |x: f32, y: f32, a: f32| Vertex3D {
        position: [x, y, z],
        normal: [0.0, 0.0, 1.0],
        color: [1.0, 1.0, 1.0, a],
        uv: [(x / w + 1.0) * 0.5, 0.0],
        joints: [0.0; 4],
        weights: [1.0, 0.0, 0.0, 0.0],
        tangent: [1.0, 0.0, 0.0, 1.0],
    };
    let mut m = mesh(name, [[0.0; 2]; 4], z, [1.0; 4], 0.8, false);
    m.vertices = vec![
        v(-w, -h, alphas[0]),
        v(0.0, -h, alphas[0]),
        v(0.0, h, alphas[0]),
        v(-w, h, alphas[0]),
        v(0.0, -h, alphas[1]),
        v(w, -h, alphas[1]),
        v(w, h, alphas[1]),
        v(0.0, h, alphas[1]),
    ]
    .into();
    m.indices = vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
    m.alpha_mode = alpha_mode;
    m.alpha_cutoff = if alpha_mode == MaterialAlphaMode::Mask {
        0.5
    } else {
        0.0
    };
    m
}

fn cache_mask_scene(r: &mut Renderer) {
    let board = mesh(
        "test_mask_board",
        [[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]],
        0.0,
        [1.0; 4],
        0.15,
        false,
    );
    assert!(r.cache_model_if_static(MASK_BOARD, &[board]));
    let card = halves(
        "test_mask_leaf",
        0.5,
        0.0,
        [1.0, 0.1],
        MaterialAlphaMode::Mask,
    );
    assert!(r.cache_model_if_static(MASK_CARD, &[card]));
}

/// `frames` frames from a fresh history, the card at `card_x(frame)` (z 0.3); the last frame's
/// screenshot (RGBA8, output size).
fn run_mask(eng: &mut EngineState, frames: u32, card_x: impl Fn(u32) -> f32) -> Vec<u8> {
    eng.renderer.reset_temporal_history();
    let mut shot = None;
    for i in 0..frames {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 30.0, 0.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.0);
        r.draw_model_cached(MASK_BOARD, [0.0; 3], 1.0, [1.0; 4]);
        r.draw_model_cached(MASK_CARD, [card_x(i), 0.0, 0.3], 1.0, [1.0; 4]);
        if i + 1 == frames {
            r.screenshot_requested = true;
        }
        eng.end_frame();
        if i + 1 == frames {
            shot = eng.renderer.screenshot_data.take();
        }
    }
    shot.expect("a screenshot").2
}

/// Mean of a 5 x 5 window of the mask around the render pixel under world (x, y) at depth z.
fn mask_at(mask: &(u32, u32, Vec<u8>), x: f32, y: f32, z: f32) -> f32 {
    let (w, h, px) = mask;
    let half = (3.0 - z) * (15f32.to_radians()).tan();
    let col = ((x / half + 1.0) * 0.5 * *w as f32) as i32;
    let row = ((1.0 - y / half) * 0.5 * *h as f32) as i32;
    let mut sum = 0.0;
    for dy in -2..=2 {
        for dx in -2..=2 {
            sum += f32::from(px[((row + dy) * *w as i32 + col + dx) as usize]);
        }
    }
    sum / 25.0 / 255.0
}

#[test]
fn a_cut_out_material_writes_its_value_where_it_survives_the_cut() {
    let Some(mut eng) = upscaled_engine() else {
        return;
    };
    cache_mask_scene(&mut eng.renderer);
    let still = |_| 0.0;

    let default = run_mask(&mut eng, 8, still);
    assert_eq!(eng.renderer.material_reactive_mask_draws(), 0);
    assert!(eng.renderer.read_material_reactive_mask().is_none());
    assert!(eng
        .renderer
        .set_material_reactive_value("_not_this_one", 0.8));
    assert!(eng.renderer.set_material_reactive_value("_leaf", 0.0));
    let unmatched = run_mask(&mut eng, 8, still);
    assert_eq!(eng.renderer.material_reactive_mask_draws(), 0);
    assert!(
        default == unmatched,
        "a rule that marks nothing must leave the frame byte-identical"
    );
    assert!(!eng.renderer.set_material_reactive_value("", 0.5));
    assert!(!eng.renderer.set_material_reactive_value("_leaf", 1.5));

    assert!(eng.renderer.set_material_reactive_value("_leaf", 0.8));
    run_mask(&mut eng, 8, still);
    assert_eq!(eng.renderer.material_reactive_mask_draws(), 1);
    let mask = eng
        .renderer
        .read_material_reactive_mask()
        .expect("the mask was drawn");
    let kept = mask_at(&mask, -0.25, 0.0, 0.3);
    let cut = mask_at(&mask, 0.25, 0.0, 0.3);
    let board = mask_at(&mask, 0.0, 0.65, 0.0);
    eprintln!("mask: kept half {kept:.3}, cut half {cut:.3}, board {board:.3}");
    assert!(
        (kept - 0.8).abs() < 0.01,
        "the surviving half holds {kept:.3}, not 0.8"
    );
    assert_eq!(cut, 0.0, "the cut-away half must write nothing");
    assert_eq!(board, 0.0, "an unmarked material must write nothing");

    // Cleared again: no pass, and the frame is the default's.
    assert!(eng.renderer.set_material_reactive_value("_leaf", 0.0));
    let cleared = run_mask(&mut eng, 8, still);
    assert_eq!(eng.renderer.material_reactive_mask_draws(), 0);
    assert!(
        default == cleared,
        "a cleared rule must give the default frame back"
    );
}

/// A comb of thin cut-out strips, like leaf blades: `STRIPS` strips of alpha 1, a render pixel
/// and a half wide, with cut-away (alpha 0.1) gaps twice that between them.
const STRIPS: usize = 12;
const STRIP: f32 = 0.02;
const COMB_HALF_WIDTH: f32 = STRIPS as f32 * STRIP * 1.5;
const MASK_COMB: u64 = 0x0EAC_7104;

fn comb() -> MeshData {
    let mut m = mesh(
        "test_mask_comb_leaf",
        [[0.0; 2]; 4],
        0.0,
        [1.0; 4],
        0.8,
        false,
    );
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let h = 0.4;
    for i in 0..STRIPS * 2 {
        let (x0, w, a) = {
            let x = -COMB_HALF_WIDTH + (i / 2) as f32 * STRIP * 3.0;
            if i % 2 == 0 {
                (x, STRIP, 1.0)
            } else {
                (x + STRIP, STRIP * 2.0, 0.1)
            }
        };
        let base = vertices.len() as u32;
        for (x, y) in [(x0, -h), (x0 + w, -h), (x0 + w, h), (x0, h)] {
            vertices.push(Vertex3D {
                position: [x, y, 0.0],
                normal: [0.0, 0.0, 1.0],
                color: [1.0, 1.0, 1.0, a],
                uv: [0.0; 2],
                joints: [0.0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    m.vertices = vertices.into();
    m.indices = indices;
    m.alpha_mode = MaterialAlphaMode::Mask;
    m.alpha_cutoff = 0.5;
    m
}

/// Mean absolute luminance difference of two RGBA8 frames over output columns `cols` and rows
/// `rows`.
fn region_error(
    a: &[u8],
    b: &[u8],
    cols: std::ops::Range<usize>,
    rows: std::ops::Range<usize>,
) -> f64 {
    let lum = |p: &[u8]| (f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2])) / (3.0 * 255.0);
    let w = MASK_SIZE as usize;
    let mut sum = 0.0;
    let mut n = 0;
    for y in rows {
        for x in cols.clone() {
            let i = (y * w + x) * 4;
            sum += (lum(&a[i..]) - lum(&b[i..])).abs();
            n += 1;
        }
    }
    sum / n as f64
}

/// A comb of thin cut-out strips sweeping sideways (about two render pixels a frame), against a
/// still, converged reference at its last place: the error on the comb itself (the old frames the
/// upscaler keeps on thin detail) and in the trail it left. A measurement: it asserts only that
/// the mask runs and changes the comb's pixels; the numbers are in the docs.
#[test]
fn a_marked_sweeping_comb_against_a_still_reference() {
    let Some(mut eng) = upscaled_engine() else {
        return;
    };
    cache_mask_scene(&mut eng.renderer);
    assert!(eng.renderer.cache_model_if_static(MASK_COMB, &[comb()]));
    const FRAMES: u32 = 24;
    const STEP: f32 = 0.03;
    let sweep = |i: u32| -0.36 + STEP * i as f32;
    let end = sweep(FRAMES - 1);
    // Output columns of the comb at its last place (z 0.3), and of the trail to its left.
    let half = 2.7 * 15f32.to_radians().tan();
    let col = |x: f32| ((x / half + 1.0) * 0.5 * MASK_SIZE as f32) as usize;
    let comb_cols = col(end - COMB_HALF_WIDTH) - 2..col(end + COMB_HALF_WIDTH) + 2;
    let trail_cols = col(end - COMB_HALF_WIDTH - 0.3)..comb_cols.start;
    let rows = col(-0.35)..col(0.35);
    let run = |eng: &mut EngineState, frames: u32, x: &dyn Fn(u32) -> f32| {
        eng.renderer.reset_temporal_history();
        let mut shot = None;
        for i in 0..frames {
            eng.begin_frame();
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 255.0);
            r.begin_mode_3d(0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 30.0, 0.0);
            r.set_ambient_light(255.0, 255.0, 255.0, 0.0);
            r.draw_model_cached(MASK_BOARD, [0.0; 3], 1.0, [1.0; 4]);
            r.draw_model_cached(MASK_COMB, [x(i), 0.0, 0.3], 1.0, [1.0; 4]);
            r.screenshot_requested = i + 1 == frames;
            eng.end_frame();
            if i + 1 == frames {
                shot = eng.renderer.screenshot_data.take();
            }
        }
        shot.expect("a screenshot").2
    };
    let mut on_comb = Vec::new();
    for value in [0.0, 0.5, 0.8, 1.0] {
        assert!(eng
            .renderer
            .set_material_reactive_value("_comb_leaf", value));
        let reference = run(&mut eng, 32, &|_| end);
        let moving = run(&mut eng, FRAMES, &sweep);
        let comb = region_error(&moving, &reference, comb_cols.clone(), rows.clone());
        let trail = region_error(&moving, &reference, trail_cols.clone(), rows.clone());
        eprintln!(
            "sweeping comb, value {value}: mean error on the comb {comb:.5}, in its trail {trail:.5}"
        );
        on_comb.push(comb);
    }
    assert!(
        on_comb[2] < 0.75 * on_comb[0],
        "a value of 0.8 must cut the error on the sweeping comb by a quarter or more ({:.5} \
         against {:.5} without)",
        on_comb[2],
        on_comb[0]
    );
}

/// What the mask pass costs: 400 combs (19 200 cut-out triangles) over a 1920 x 1080 frame at
/// render scale 0.67, value 0 (no pass) against 0.8, in alternating blocks. The pass's own GPU
/// time and every pass's sum. A measurement: run it alone, by name.
#[test]
#[ignore = "a measurement: run it alone"]
fn measure_the_mask_pass() {
    let Some(mut eng) = engine_with(1920, true) else {
        eprintln!("skip: no GPU device");
        return;
    };
    eng.renderer.resize(1920, 1080, 1920, 1080);
    eng.renderer.set_render_scale(0.67);
    if !eng.renderer.set_platform_upscaler(true) {
        eprintln!("skip: no platform upscaler here");
        return;
    }
    cache_mask_scene(&mut eng.renderer);
    assert!(eng.renderer.cache_model_if_static(MASK_COMB, &[comb()]));
    let block = |eng: &mut EngineState, value: f32| -> (f64, f64) {
        assert!(eng
            .renderer
            .set_material_reactive_value("_comb_leaf", value));
        eng.profiler.set_enabled(false);
        eng.profiler.set_enabled(true);
        for _ in 0..60 {
            eng.begin_frame();
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 255.0);
            r.begin_mode_3d(0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 30.0, 0.0);
            r.set_ambient_light(255.0, 255.0, 255.0, 0.0);
            r.draw_model_cached(MASK_BOARD, [0.0; 3], 1.0, [1.0; 4]);
            for i in 0..400 {
                let (x, y) = ((i % 20) as f32 * 0.08 - 0.8, (i / 20) as f32 * 0.04 - 0.4);
                r.draw_model_cached(MASK_COMB, [x, y, 0.3 + i as f32 * 1e-4], 1.0, [1.0; 4]);
            }
            eng.end_frame();
        }
        let rows = eng.profiler.snapshot();
        let gpu = |label: &str| {
            rows.iter()
                .find_map(|(l, _, g)| (*l == label).then_some((*g)?))
                .unwrap_or(0.0)
                / 1000.0
        };
        let total: f64 = rows.iter().filter_map(|(_, _, g)| *g).sum::<f64>() / 1000.0;
        (gpu("material_reactive_mask"), total)
    };
    block(&mut eng, 0.0);
    block(&mut eng, 0.8);
    let mut pass = Vec::new();
    let mut deltas = Vec::new();
    for pair in 0..10 {
        let ((_, off), (on_pass, on)) = if pair % 2 == 0 {
            let off = block(&mut eng, 0.0);
            (off, block(&mut eng, 0.8))
        } else {
            let on = block(&mut eng, 0.8);
            (block(&mut eng, 0.0), on)
        };
        println!("pair {pair}: unused {off:.3} ms, used {on:.3} ms (the pass {on_pass:.3} ms)");
        pass.push(on_pass);
        deltas.push(on - off);
    }
    pass.sort_by(f64::total_cmp);
    deltas.sort_by(f64::total_cmp);
    println!(
        "mask pass {:.3} ms GPU (median of 10; {:.3} to {:.3}); every pass's sum {:+.3} ms",
        (pass[4] + pass[5]) / 2.0,
        pass[0],
        pass[9],
        (deltas[4] + deltas[5]) / 2.0
    );
}

const MASK_SHADER: &str = r#"
#include "material_abi.wgsl"
struct CardIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) color: vec4<f32>,
  @location(3) uv: vec2<f32>,
  @location(4) joints: vec4<f32>,
  @location(5) weights: vec4<f32>,
  @location(6) tangent: vec4<f32>,
  @location(7) instance_pos: vec3<f32>,
  @location(8) instance_rot_y: f32,
  @location(9) instance_scale: f32,
  @location(10) instance_tint: vec4<f32>,
};
struct CardOut {
  @builtin(position) clip_position: vec4<f32>,
  @location(0) u: f32,
};
@vertex
fn vs_main(in: CardIn) -> CardOut {
  var out: CardOut;
  out.clip_position = view.view_proj * vec4<f32>(in.position * in.instance_scale + in.instance_pos, 1.0);
  out.u = in.uv.x;
  return out;
}
@fragment
fn fs_main(in: CardOut) -> OpaqueOut {
  if (in.u > 0.5) { discard; }
  var out: OpaqueOut;
  out.hdr = vec4<f32>(0.8, 0.8, 0.8, 1.0);
  out.material = vec2<f32>(0.0, 1.0);
  out.velocity = vec2<f32>(0.0, 0.0);
  out.albedo = vec4<f32>(1.0);
  return out;
}
@fragment
fn fs_reactive_mask(in: CardOut) -> @location(0) f32 {
  if (in.u > 0.5) { discard; }
  return 0.6;
}
"#;

#[test]
fn a_custom_opaque_material_writes_its_authored_mask_value() {
    let Some(mut eng) = upscaled_engine() else {
        return;
    };
    cache_mask_scene(&mut eng.renderer);
    let card = halves(
        "test_mask_custom",
        0.5,
        0.0,
        [1.0, 1.0],
        MaterialAlphaMode::Opaque,
    );
    assert!(eng.renderer.cache_model_if_static(MASK_CUSTOM, &[card]));
    let material = eng
        .renderer
        .compile_material_instanced_bucket(MASK_SHADER, 1, false)
        .expect("the card material compiles");
    let instances = eng
        .renderer
        .create_instance_buffer(&[0.0, 0.0, 0.3, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0], 1);
    eng.renderer.reset_temporal_history();
    for _ in 0..4 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.begin_mode_3d(0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 30.0, 0.0);
        r.draw_model_cached(MASK_BOARD, [0.0; 3], 1.0, [1.0; 4]);
        r.submit_material_draw_instanced(material, MASK_CUSTOM, 0, instances, 1);
        eng.end_frame();
    }
    assert_eq!(eng.renderer.material_reactive_mask_draws(), 1);
    let mask = eng
        .renderer
        .read_material_reactive_mask()
        .expect("the mask was drawn");
    let kept = mask_at(&mask, -0.25, 0.0, 0.3);
    let cut = mask_at(&mask, 0.25, 0.0, 0.3);
    eprintln!("custom mask: kept half {kept:.3}, cut half {cut:.3}");
    assert!(
        (kept - 0.6).abs() < 0.01,
        "the kept half holds {kept:.3}, not 0.6"
    );
    assert_eq!(cut, 0.0, "the discarded half must write nothing");
    eng.renderer.destroy_instance_buffer(instances);
}
