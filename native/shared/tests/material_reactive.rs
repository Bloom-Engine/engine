//! Per-material temporal-reactive coverage (docs/temporal-reactive-coverage.md).
//!
//! A thin, still overlay at alpha 0.2 lies over a slanted hard edge under TAA for 60 frames. By
//! default its coverage rejects the edge's history: TAA keeps the reactive footprint of the last
//! frame as one bit, so a still overlay of any alpha over 0.01 rejects all of it, every frame, and
//! the edge shows its whole render-pixel stair. With the overlay's coverage turned off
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
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, SIZE, SIZE));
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
        default > 1.5 * clean && tsr_default > 1.5 * tsr_clean,
        "the default overlay coverage no longer costs edge smoothing ({default:.4} vs \
         {clean:.4}, TSR {tsr_default:.4} vs {tsr_clean:.4}); the test lost its subject"
    );
    for (label, off, clean) in [("native", off, clean), ("TSR", tsr_off, tsr_clean)] {
        assert!(
            (off - clean).abs() <= 0.15 * clean,
            "{label}: with its coverage off the overlay's edge must match the edge without it \
             ({off:.4} vs {clean:.4})"
        );
    }
    // Any coverage over 0.01 sets the one-bit history footprint, so a still half-scaled
    // overlay is still rejected in full: the scale matters for moving overlays only.
    assert!(
        half >= off,
        "a half scale is not smoother than none ({half:.4} vs {off:.4})"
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
