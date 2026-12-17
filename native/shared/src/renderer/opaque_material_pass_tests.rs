//! A frame with custom materials and neither model nor node draws them in the main pass, as a frame
//! with models does, and looks as it did from the second pass it used to take. A reflection probe
//! keeps that second pass (`main_pass_draws_opaque_materials`), so a probe that no material reads
//! gives the old way's picture.

use crate::engine::EngineState;
use crate::gpu;
use crate::renderer::Renderer;

const SIZE: u32 = 128;
const BOX: u64 = 0x0B0C_5101;

/// A colour from the place, and something in every target of the pass.
const SHADER: &str = r#"
#include "material_abi.wgsl"
struct VsOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) world: vec3<f32>,
};
@vertex
fn vs_main(in: VertexInput) -> VsOut {
  var out: VsOut;
  out.clip = draw.mvp * vec4<f32>(in.position, 1.0);
  out.world = (draw.model * vec4<f32>(in.position, 1.0)).xyz;
  return out;
}
@fragment
fn fs_main(in: VsOut) -> OpaqueOut {
  var out: OpaqueOut;
  let color = fract(abs(in.world) * 1.7) * vec3<f32>(0.9, 0.6, 0.3) + 0.05;
  out.hdr = vec4<f32>(color, 1.0);
  out.material = vec2<f32>(0.3, 0.4);
  out.velocity = vec2<f32>(0.01, -0.004);
  out.albedo = vec4<f32>(color, 1.0);
  return out;
}
"#;

fn engine(effects: bool) -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::all(),
        ..crate::gpu_env::descriptor()
    });
    let adapter = crate::test_device::found(
        "opaque_material_pass_tests.rs: no adapter",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let (device, queue) = crate::test_device::found(
        "opaque_material_pass_tests.rs: no device",
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            label: Some("opaque_material_pass_test"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok(),
    )?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, SIZE, SIZE));
    let r = &mut eng.renderer;
    // With the effects, the velocity, material and depth targets reach the picture too.
    r.set_taa_enabled(effects);
    r.set_ssao_enabled(effects);
    r.set_motion_blur_enabled(effects);
    r.set_ssr_enabled(effects);
    r.set_ssgi_enabled(false);
    r.set_render_scale(1.0);
    r.set_manual_exposure(1.0);
    let cube = eng.models.gen_mesh_cube(1.5, 1.5, 1.5);
    let mesh = (*eng.models.get(cube).expect("the box").meshes[0]).clone();
    assert!(eng.renderer.cache_model_if_static(BOX, &[mesh]));
    Some(eng)
}

/// Two overlapping boxes of the material, one of them through an immediate cube, under a moving
/// camera. `model` draws the box as a model too.
fn frame(eng: &mut EngineState, material: u32, n: u32, model: bool) {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.set_clear_color(60.0, 90.0, 140.0, 255.0);
    let x = 3.0 + n as f32 * 0.05;
    r.begin_mode_3d(x, 2.0, 4.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    r.set_directional_light(-0.4, -1.0, -0.3, 255.0, 250.0, 240.0, 1.0);
    r.draw_cube(0.8, 0.0, 0.3, 1.2, 0.8, 1.2, 200.0, 60.0, 40.0, 255.0);
    r.submit_material_draw(material, BOX, 0, [0.0; 3], 1.0, [1.0; 4]);
    r.submit_material_draw(material, BOX, 0, [-0.9, 0.2, -0.8], 1.0, [1.0; 4]);
    if model {
        r.draw_model_cached(BOX, [0.0, -1.5, 0.0], 1.0, [1.0; 4]);
    }
    eng.end_frame();
}

/// The last of six frames, and whether the materials had a pass of their own in it.
fn run(effects: bool, probe: bool, model: bool) -> Option<(Vec<u8>, bool)> {
    let mut eng = engine(effects)?;
    let material = eng
        .renderer
        .compile_material(SHADER)
        .expect("the material compiles");
    if probe {
        let probe = eng
            .renderer
            .create_planar_reflection(-5.0, [0.0, 1.0, 0.0], 32);
        assert!(probe != 0);
    }
    eng.profiler.set_enabled(true);
    for n in 0..6 {
        eng.renderer.screenshot_requested = n == 5;
        frame(&mut eng, material, n, model);
    }
    let rows = eng.profiler.snapshot();
    let has = |name: &str| rows.iter().any(|(label, _, _)| *label == name);
    assert!(has("main_hdr_pass"), "no main pass: {rows:?}");
    let own_pass = has("material_pass");
    let (_, _, pixels) = eng.renderer.screenshot_data.take().expect("a picture");
    Some((pixels, own_pass))
}

#[test]
fn materials_alone_share_the_main_pass_and_look_the_same() {
    for effects in [false, true] {
        let Some((pixels, own_pass)) = run(effects, false, false) else {
            return;
        };
        let (before, own_pass_before) = run(effects, true, false).expect("a device");
        assert!(!own_pass, "effects {effects}: a second pass");
        assert!(own_pass_before, "a probe no longer keeps the second pass");
        let different = pixels.as_chunks::<4>().0.iter().any(|p| *p != pixels[..4]);
        assert!(different, "effects {effects}: an empty picture");
        let off = pixels.iter().zip(&before).map(|(a, b)| a.abs_diff(*b));
        let off = off.max().unwrap_or(255);
        println!("materials alone, effects {effects}: off by {off}");
        assert!(
            off <= 1,
            "effects {effects}: off by {off} from the second pass"
        );
    }
}

#[test]
fn materials_beside_a_model_share_the_main_pass_with_and_without_a_probe() {
    for probe in [false, true] {
        let Some((_, own_pass)) = run(false, probe, true) else {
            return;
        };
        assert!(!own_pass, "probe {probe}: a second pass");
    }
}
