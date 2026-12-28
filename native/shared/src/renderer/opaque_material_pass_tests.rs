//! A frame with custom materials draws them in the main pass, with or without models, nodes or a
//! reflection probe (the probes are drawn before it, issue 640), and a probe no material reads
//! changes nothing in the picture. A material that shows a probe shows this frame's reflection.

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
        assert!(
            !own_pass_before,
            "effects {effects}: a probe brought back the second pass"
        );
        let different = pixels.as_chunks::<4>().0.iter().any(|p| *p != pixels[..4]);
        assert!(different, "effects {effects}: an empty picture");
        let off = pixels.iter().zip(&before).map(|(a, b)| a.abs_diff(*b));
        let off = off.max().unwrap_or(255);
        println!("materials alone, effects {effects}: off by {off} with a probe");
        assert!(
            off <= 1,
            "effects {effects}: a probe no material reads changed the picture by {off}"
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

#[test]
fn unflagged_material_loop_matches_main() {
    use crate::renderer::{mat4_translate, IDENTITY_MAT4};
    let Some(mut eng) = engine(false) else { return };
    let r = &mut eng.renderer;
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    let cube = eng.models.gen_mesh_cube(0.65, 0.65, 0.65);
    let mut parts = Vec::new();
    for y in [-0.45, 0.45] {
        let mut mesh = (*eng.models.get(cube).unwrap().meshes[0]).clone();
        let mut vertices = mesh.vertices.to_vertices();
        for v in &mut vertices {
            v.position[1] += y;
            v.weights = [1., 0., 0., 0.];
        }
        mesh.vertices = vertices.into();
        parts.push(mesh);
    }
    assert!(r.cache_model_if_static(42, &parts));
    let shader = |args: &str, position: &str, color: &str| {
        format!(
            r#"
#include "material_abi.wgsl"
@vertex fn vs_main(v: VertexInput{args}) -> @builtin(position) vec4<f32> {{
    return {position};
}}
@fragment fn fs_main() -> OpaqueOut {{
    var out: OpaqueOut;
    out.hdr = {color};
    out.albedo = out.hdr;
    return out;
}}
"#
        )
    };
    let plain = r
        .compile_material(&shader(
            "",
            "draw.mvp * vec4<f32>(v.position, 1.)",
            "draw.model_tint",
        ))
        .unwrap();
    let skinned = r
        .compile_material(&shader(
            "",
            "view.view_proj * world_position_from_skinned(v.position, v, true)",
            "draw.model_tint",
        ))
        .unwrap();
    let batch = r
        .compile_material_instanced(&shader(
            ", @location(7) offset: vec3<f32>, @location(9) scale: f32",
            "view.view_proj * vec4<f32>(v.position * scale + offset, 1.)",
            "vec4<f32>(0.,0.,1.,1.)",
        ))
        .unwrap();
    let instances = r.create_instance_buffer(
        &[
            1., -0.45, 0., 0., 0.4, 1., 1., 1., 1., 1., 0.45, 0., 0., 0.4, 1., 1., 1., 1.,
        ],
        2,
    );
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.set_clear_color(0., 0., 0., 255.);
    r.begin_mode_3d(0., 0., 5., 0., 0., 0., 0., 1., 0., 45., 0.);
    let pose = [mat4_translate(IDENTITY_MAT4, [0.1, 0., 0.])];
    assert_eq!(r.place_staged_joint_group(&pose, &pose), Some(0.));
    // The per-mesh calls must leave the next figure's pose queued.
    r.set_joint_matrices(&[IDENTITY_MAT4]);
    r.submit_material_draw(plain, BOX, 0, [-1., 0., 0.], 0.4, [1., 0., 0., 1.]);
    for i in 0..parts.len() {
        r.submit_material_draw(skinned, 42, i, [0.; 3], 1., [0., 1., 0., 1.]);
    }
    r.submit_material_draw_instanced(batch, BOX, 0, instances, 2);
    assert_eq!(r.pending_skin_groups, [vec![IDENTITY_MAT4]]);
    assert_eq!(r.frame_joint_data, pose);
    let system = &r.material_system;
    let draws: Vec<_> = system
        .commands
        .iter()
        .map(|c| (c.material, c.mesh_handle, c.mesh_idx, c.draw_slot))
        .collect();
    assert_eq!(
        draws,
        [
            (plain, BOX, 0, 0),
            (skinned, 42, 0, 1),
            (skinned, 42, 1, 2),
            (batch, BOX, 0, 3)
        ]
    );
    assert!(system.translucent_commands.is_empty());
    assert_eq!(system.per_draw_scratch.len(), 4);
    for slot in &system.per_draw_scratch {
        assert_eq!(slot.uniforms.skin_info, [0; 4]);
        assert_eq!(slot.uniforms.fade, [0.; 4]);
    }
    // Capture the same inputs and output in both checkouts on the same GPU.
    let capture = std::env::var_os("BLOOM_MATERIAL_CAPTURE").map(std::path::PathBuf::from);
    if let Some(path) = &capture {
        std::fs::write(
            path.with_extension("uniforms"),
            bytemuck::cast_slice(&system.per_draw_scratch),
        )
        .unwrap();
        let list: Vec<_> = system
            .commands
            .iter()
            .map(|c| (c.view_depth, c.instance, c.model, c.local_cast))
            .collect();
        std::fs::write(
            path.with_extension("draws"),
            format!("{draws:?} {list:?} {:?}", r.frame_joint_data),
        )
        .unwrap();
    }
    r.screenshot_requested = true;
    eng.end_frame();
    let (_, _, pixels) = eng.renderer.screenshot_data.take().unwrap();
    if let Some(path) = capture {
        std::fs::write(path.with_extension("rgba"), &pixels).unwrap();
    }
    for i in 0..3 {
        let visible = pixels
            .chunks_exact(4)
            .filter(|p| {
                let other = p[(i + 1) % 3].max(p[(i + 2) % 3]);
                p[i].saturating_sub(other) > 20
            })
            .count();
        assert!(visible > 100, "only {visible} pixels of channel {i}");
    }
}

/// A material left out by the diagnostics (material_cost.rs) is missing from the picture and the
/// others are not, in the main pass and in the translucent one.
#[test]
fn a_material_left_out_is_the_only_one_missing() {
    use crate::renderer::material_pipeline::{Bucket, FragmentProfile};
    let Some(mut eng) = engine(false) else { return };
    let r = &mut eng.renderer;
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    let shader = |output: &str, color: &str| {
        format!(
            r#"
#include "material_abi.wgsl"
@vertex fn vs_main(v: VertexInput) -> @builtin(position) vec4<f32> {{
    return draw.mvp * vec4<f32>(v.position, 1.);
}}
@fragment fn fs_main() -> {output} {{
    var out: {output};
    out.hdr = {color};
    return out;
}}
"#
        )
    };
    let red = r
        .compile_material(&shader("OpaqueOut", "vec4<f32>(1., 0., 0., 1.)"))
        .expect("the red compiles");
    let green = r
        .compile_material(&shader("OpaqueOut", "vec4<f32>(0., 1., 0., 1.)"))
        .expect("the green compiles");
    let blue = r
        .compile_material_with_options(
            &shader("TranslucentOut", "vec4<f32>(0., 0., 1., 1.)"),
            FragmentProfile::Translucent,
            Bucket::Transparent,
            false,
            false,
        )
        .expect("the blue compiles");
    let materials = [red, green, blue];
    for left_out in [None, Some(0), Some(1), Some(2)] {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0., 0., 0., 255.);
        r.begin_mode_3d(0., 0., 5., 0., 0., 0., 0., 1., 0., 45., 0.);
        for (i, material) in materials.into_iter().enumerate() {
            let at = [i as f32 - 1., 0., 0.];
            r.submit_material_draw(material, BOX, 0, at, 0.4, [1.; 4]);
        }
        r.material_system.cost.left_out =
            left_out.map(|i: usize| materials[i]).into_iter().collect();
        r.screenshot_requested = true;
        eng.end_frame();
        let (_, _, mut pixels) = eng.renderer.screenshot_data.take().expect("a picture");
        // The bytes are in the surface's order, which is BGRA without a window. Here it matters
        // which of the three is red.
        if matches!(
            eng.renderer.surface_format(),
            gpu::TextureFormat::Bgra8Unorm | gpu::TextureFormat::Bgra8UnormSrgb
        ) {
            for pixel in pixels.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
        }
        for i in 0..3 {
            let visible = pixels
                .chunks_exact(4)
                .filter(|p| {
                    let other = p[(i + 1) % 3].max(p[(i + 2) % 3]);
                    p[i].saturating_sub(other) > 20
                })
                .count();
            if left_out == Some(i) {
                assert_eq!(visible, 0, "channel {i} is left out");
            } else {
                assert!(
                    visible > 100,
                    "only {visible} pixels of channel {i} without {left_out:?}"
                );
            }
        }
    }
}

/// A mirror: the probe's picture where the floor is.
const MIRROR: &str = r#"
#include "material_abi.wgsl"
struct VsOut { @builtin(position) clip: vec4<f32> };
@vertex
fn vs_main(in: VertexInput) -> VsOut {
  var out: VsOut;
  out.clip = draw.mvp * vec4<f32>(in.position, 1.0);
  return out;
}
@fragment
fn fs_main(in: VsOut) -> OpaqueOut {
  var out: OpaqueOut;
  let uv = in.clip.xy / vec2<f32>(128.0);
  let refl = textureSampleLevel(planar_reflection_tex, planar_reflection_samp, uv, 0.0).rgb;
  out.hdr = vec4<f32>(refl * 0.9 + vec3<f32>(0.02), 1.0);
  out.material = vec2<f32>(0.0, 0.1);
  out.velocity = vec2<f32>(0.0);
  out.albedo = vec4<f32>(0.5, 0.5, 0.5, 1.0);
  return out;
}
"#;

/// Plain red.
const RED: &str = r#"
#include "material_abi.wgsl"
struct VsOut { @builtin(position) clip: vec4<f32> };
@vertex
fn vs_main(in: VertexInput) -> VsOut {
  var out: VsOut;
  // (the view's matrix, not draw.mvp: the probe draws it from the mirrored view)
  out.clip = view.view_proj * draw.model * vec4<f32>(in.position, 1.0);
  return out;
}
@fragment
fn fs_main(in: VsOut) -> OpaqueOut {
  var out: OpaqueOut;
  out.hdr = vec4<f32>(1.5, 0.02, 0.02, 1.0);
  out.material = vec2<f32>(0.0, 0.5);
  out.velocity = vec2<f32>(0.0);
  out.albedo = vec4<f32>(1.0, 0.0, 0.0, 1.0);
  return out;
}
"#;

/// A frame with a model in it draws the opaque materials in the main pass (issue 640): a floor
/// whose material shows a planar probe must show this frame's reflection, not the last one's. A
/// red box appears for the first time in frame 3; its reflection must be in frame 3 too.
#[test]
fn an_opaque_material_shows_this_frames_reflection_beside_a_model() {
    let Some(mut eng) = engine(false) else {
        return;
    };
    let mirror = eng
        .renderer
        .compile_material(MIRROR)
        .expect("the mirror compiles");
    let red = eng
        .renderer
        .compile_material(RED)
        .expect("the red compiles");
    let probe = eng
        .renderer
        .create_planar_reflection(0.0, [0.0, 1.0, 0.0], 0);
    eng.renderer.set_material_reflection_probe(mirror, probe);
    let shot = |eng: &mut EngineState, n: u32| {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(20.0, 20.0, 30.0, 255.0);
        r.begin_mode_3d(0.0, 2.5, 6.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 50.0, 0.0);
        r.set_directional_light(-0.4, -1.0, -0.3, 255.0, 250.0, 240.0, 1.0);
        // The floor: the box scaled to 12 m, its top at y = 0.
        r.submit_material_draw(mirror, BOX, 0, [0.0, -6.0, 0.0], 8.0, [1.0; 4]);
        if n >= 3 {
            r.submit_material_draw(red, BOX, 0, [0.0, 1.2, 0.0], 1.0, [1.0; 4]);
        }
        // a model in the frame: the materials share the main pass
        r.draw_model_cached(BOX, [9.0, 4.0, -9.0], 0.5, [1.0; 4]);
        r.screenshot_requested = true;
        eng.end_frame();
        eng.renderer.screenshot_data.take().expect("a picture").2
    };
    let reds = |rgba: &[u8], rows: std::ops::Range<u32>| {
        rows.flat_map(|y| (0..SIZE).map(move |x| ((y * SIZE + x) * 4) as usize))
            .filter(|&i| rgba[i].max(rgba[i + 2]) > 120 && rgba[i + 1] < 60)
            .count()
    };
    let mut frames = Vec::new();
    for n in 0..5 {
        frames.push(shot(&mut eng, n));
    }
    // Below the box: the floor, where its reflection lies.
    let lower = SIZE * 2 / 3..SIZE;
    let (first, later) = (reds(&frames[3], lower.clone()), reds(&frames[4], lower));
    println!("red in the floor's reflection: {first} pixels the first frame, {later} the next");
    assert!(
        later > 20,
        "no reflection of the box at all ({later} red pixels)"
    );
    assert!(
        first * 10 >= later * 9,
        "the reflection came a frame late: {first} red pixels in the box's first frame, {later} in the next"
    );
}
