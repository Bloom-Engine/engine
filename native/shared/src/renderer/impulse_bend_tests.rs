//! A model flagged with `set_model_impulse_bend` leans in the field with the built-in model
//! material, its sun shadow leans with it, and its motion vectors carry the bend's change.
use crate::engine::EngineState;
use crate::gpu;
use crate::renderer::Renderer;

const SIZE: u32 = 192;
const COLUMN: u64 = 0x1B3D_0832;
const GROUND: u64 = 0x1B3D_0833;

/// With every feature the adapter has, as a game asks for (the high tier, and so virtual
/// shadow pages where requested, needs the binding arrays).
fn engine() -> Option<EngineState> {
    engine_with(gpu::Features::all())
}

fn engine_with(features: gpu::Features) -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::all(),
        ..crate::gpu_env::descriptor()
    });
    let adapter = crate::test_device::found(
        "impulse_bend_tests.rs: no adapter",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let (device, queue) = crate::test_device::found(
        "impulse_bend_tests.rs: no device",
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            label: Some("impulse_bend_test"),
            required_features: adapter.features() & features,
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok(),
    )?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, SIZE, SIZE));
    // A fixed frame time, so the spring takes the same steps on any machine.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_ssao_enabled(false);
    r.set_motion_blur_enabled(false);
    r.set_ssr_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    r.set_render_scale(1.0);
    r.set_manual_exposure(1.0);
    r.set_shadows_enabled(true);
    // A column 0.4 m square and 2 m tall about its origin, drawn standing on the ground.
    let column = eng.models.gen_mesh_cube(0.4, 2.0, 0.4);
    let mesh = (*eng.models.get(column).expect("the column").meshes[0]).clone();
    assert!(eng.renderer.cache_model_if_static(COLUMN, &[mesh]));
    let ground = eng.models.gen_mesh_cube(8.0, 0.1, 8.0);
    let mesh = (*eng.models.get(ground).expect("the ground").meshes[0]).clone();
    assert!(eng.renderer.cache_model_if_static(GROUND, &[mesh]));
    // A quick, critically damped spring, so the column settles in a few frames.
    assert!(eng.renderer.set_impulse_spring(20.0, 1.0));
    Some(eng)
}

/// A low body west of the column: the field's spring pushes the column east, by half at its
/// axis (one metre into a two-metre radius). Too far below for the live push to reach the top.
fn body(eng: &mut EngineState, x: f32) {
    let r = &mut eng.renderer;
    assert!(r.set_foliage_interactor(0, [x, 0.0, 0.0], [x, 0.1, 0.0], 2.0, 0.0));
    assert!(r.set_foliage_interactor_count(1));
}

/// What lights the scene: the sun from the east, or a shadowed lamp east of the column
/// (a cube of `set_local_light_shadows`, or a virtual-shadow page when those are on) with the
/// sun off. Either way the column's shadow falls west.
#[derive(Clone, Copy, PartialEq)]
enum Light {
    Sun,
    Lamp,
}

fn frame(eng: &mut EngineState, shot: bool) -> Option<Vec<u8>> {
    frame_with(eng, shot, Light::Sun, true)
}

/// One frame from the front and above; the picture as RGBA when `shot`.
fn frame_with(eng: &mut EngineState, shot: bool, light: Light, column: bool) -> Option<Vec<u8>> {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.screenshot_requested = shot;
    r.set_clear_color(20.0, 30.0, 60.0, 255.0);
    r.begin_mode_3d(0.0, 6.0, 5.0, 0.0, 0.5, -1.2, 0.0, 1.0, 0.0, 50.0, 0.0);
    r.set_ambient_light(255.0, 255.0, 255.0, 0.15);
    match light {
        // Towards the sun: up and east.
        Light::Sun => r.set_directional_light(1.0, 1.0, 0.0, 255.0, 255.0, 255.0, 3.0),
        Light::Lamp => {
            r.set_directional_light(1.0, 1.0, 0.0, 255.0, 255.0, 255.0, 0.0);
            let lamp = [1.2, 3.5, 0.0];
            let shadowed = if crate::virtual_shadows::virtual_shadows_requested() {
                r.add_shadowed_point_light(lamp[0], lamp[1], lamp[2], 12.0, 1.0, 1.0, 1.0, 40.0)
            } else {
                r.add_point_light_with_shadow(lamp[0], lamp[1], lamp[2], 12.0, 1.0, 1.0, 1.0, 40.0)
            };
            assert!(shadowed, "a shadowed lamp");
        }
    }
    r.draw_model_cached(GROUND, [0.0, -0.05, -1.0], 1.0, [0.8, 0.8, 0.8, 1.0]);
    if column {
        r.draw_model_cached(COLUMN, [0.0, 1.0, 0.0], 1.0, [0.1, 0.9, 0.1, 1.0]);
    }
    eng.end_frame();
    let (_, _, mut data) = eng.renderer.screenshot_data.take()?;
    if matches!(
        eng.renderer.surface_format(),
        gpu::TextureFormat::Bgra8Unorm | gpu::TextureFormat::Bgra8UnormSrgb
    ) {
        for px in data.chunks_exact_mut(4) {
            px.swap(0, 2);
        }
    }
    Some(data)
}

/// The mean x of the pixels `select` picks in rows `rows` (from the top).
fn centroid(
    rgba: &[u8],
    rows: std::ops::Range<u32>,
    select: impl Fn([u8; 4]) -> bool,
) -> (f32, usize) {
    let (mut sum, mut n) = (0.0, 0);
    for y in rows {
        for x in 0..SIZE {
            let i = ((y * SIZE + x) * 4) as usize;
            if select(rgba[i..i + 4].try_into().unwrap()) {
                sum += x as f32;
                n += 1;
            }
        }
    }
    (sum / n.max(1) as f32, n)
}

fn green(p: [u8; 4]) -> bool {
    p[1] > 60 && p[1] as u32 > 2 * p[0] as u32 && p[1] as u32 > 2 * p[2] as u32
}

/// Shadow: a grey ground pixel much darker than in `empty`, the same view without the column.
fn shadow_mask(rgba: &[u8], empty: &[u8]) -> Vec<bool> {
    let sum = |p: &[u8]| p[0] as u32 + p[1] as u32 + p[2] as u32;
    rgba.chunks_exact(4)
        .zip(empty.chunks_exact(4))
        .map(|(p, e)| {
            let grey = p[0].abs_diff(p[1]) < 16 && p[1].abs_diff(p[2]) < 16;
            grey && sum(e) > 60 && 10 * sum(p) < 8 * sum(e)
        })
        .collect()
}

/// The westmost picture column holding at least two shadow pixels, and the shadow's size.
fn shadow_tip(mask: &[bool]) -> (u32, usize) {
    let count = |x: u32| (0..SIZE).filter(|&y| mask[(y * SIZE + x) as usize]).count();
    let tip = (0..SIZE).find(|&x| count(x) >= 2).expect("no shadow");
    (tip, (0..SIZE).map(count).sum())
}

/// The rows the column's top covers: the topmost picked rows.
fn top_rows(rgba: &[u8], select: impl Fn([u8; 4]) -> bool, count: u32) -> std::ops::Range<u32> {
    let first = (0..SIZE)
        .find(|&y| {
            (0..SIZE).any(|x| {
                select(
                    rgba[((y * SIZE + x) * 4) as usize..][..4]
                        .try_into()
                        .unwrap(),
                )
            })
        })
        .expect("nothing picked");
    first..(first + count).min(SIZE)
}

/// The column leans east of the body, its foot stays, and the tip of its shadow under
/// `light` moves east with its top.
fn lean_and_shadow(light: Light) {
    let Some(mut eng) = engine() else {
        return;
    };
    if light == Light::Lamp
        && !crate::virtual_shadows::virtual_shadows_requested()
        && !eng.renderer.set_local_light_shadows(2, 512)
    {
        eprintln!("skip: no shadows from local lights on this device");
        return;
    }
    let vsm = std::env::var("BLOOM_VSM").is_ok_and(|v| v == "1");
    assert_eq!(
        eng.renderer.shadow_map.virtual_map.requested(),
        vsm,
        "the sun's path"
    );
    body(&mut eng, -1.0);
    let settle = |eng: &mut EngineState, column: bool| {
        for _ in 0..40 {
            frame_with(eng, false, light, column);
        }
        frame_with(eng, true, light, column).expect("a picture")
    };
    let empty = settle(&mut eng, false);
    let upright = settle(&mut eng, true);
    assert!(eng.renderer.set_model_impulse_bend(COLUMN, 0.6, 1.0));
    let bent = settle(&mut eng, true);

    // The column's top: the upper rows of green.
    let (before, n0) = centroid(&upright, top_rows(&upright, green, 12), green);
    let (after, n1) = centroid(&bent, top_rows(&bent, green, 12), green);
    println!("column top x: {before:.1} ({n0} px) upright, {after:.1} ({n1} px) bent");
    assert!(n0 > 20 && n1 > 20, "the column is in the picture");
    // 0.3 m east at the top (0.6 x half the push) is several pixels at this distance.
    assert!(
        after - before > 3.0,
        "the column leans east: {before} -> {after}"
    );
    // The bottom stays where it was.
    let foot = (SIZE * 3 / 5)..(SIZE * 4 / 5);
    let (foot_before, _) = centroid(&upright, foot.clone(), green);
    let (foot_after, _) = centroid(&bent, foot, green);
    assert!(
        (foot_after - foot_before).abs() < 1.5,
        "the foot stays: {foot_before} -> {foot_after}"
    );

    // The shadow falls west; its tip, cast by the top, moves east with the top.
    let (shadow_before, s0) = shadow_tip(&shadow_mask(&upright, &empty));
    let (shadow_after, s1) = shadow_tip(&shadow_mask(&bent, &empty));
    println!(
        "shadow tip x: {shadow_before} ({s0} px of shadow) upright, {shadow_after} ({s1} px) bent"
    );
    assert!(s0 > 30 && s1 > 30, "the shadow is in the picture");
    assert!(
        shadow_after >= shadow_before + 3,
        "the shadow leans with the column: {shadow_before} -> {shadow_after}"
    );

    // The body leaves. Once the field is still the caster goes back to the cached static
    // shadows (impulse_activity.rs), drawn with the field as it is now: upright again.
    assert!(eng.renderer.set_foliage_interactor_count(0));
    let released = settle(&mut eng, true);
    let (shadow_released, _) = shadow_tip(&shadow_mask(&released, &empty));
    let (top_released, _) = centroid(&released, top_rows(&released, green, 12), green);
    println!("released: column top x {top_released:.1}, shadow tip x {shadow_released}");
    assert!(
        (top_released - before).abs() < 1.0,
        "the column stands again"
    );
    assert!(
        shadow_released.abs_diff(shadow_before) <= 1,
        "the still shadow is the upright one: {shadow_before} -> {shadow_released}"
    );
}

#[test]
fn a_bent_model_and_its_shadow_lean_away_from_the_body() {
    lean_and_shadow(Light::Sun);
}

#[test]
fn a_bent_model_and_its_lamp_shadow_lean_away_from_the_body() {
    lean_and_shadow(Light::Lamp);
}

/// The same tests in a process of their own per path the game ships on: the sun through
/// virtual shadow pages (and lamps through their local pages), the mobile shading and the
/// low-tier shading (Apple TV and phones). Those are chosen once a process, from the
/// environment.
#[test]
fn bent_models_on_every_path() {
    if std::env::var_os("BLOOM_BEND_CHILD").is_some() {
        return;
    }
    let exe = std::env::current_exe().expect("the test binary");
    for (variable, path) in [
        ("BLOOM_VSM", "virtual shadow pages"),
        ("BLOOM_MOBILE_SHADING", "mobile shading"),
        ("BLOOM_LOW_TIER", "low-tier shading"),
    ] {
        for test in [
            "a_bent_model_and_its_shadow_lean_away_from_the_body",
            "a_bent_model_and_its_lamp_shadow_lean_away_from_the_body",
            "the_bend_reaches_the_motion_vectors_as_its_change_only",
            "the_path_is_the_one_asked_for",
        ] {
            let name = format!("{}::{test}", module_path!().split_once("::").unwrap().1);
            let output = std::process::Command::new(&exe)
                .args(["--exact", &name, "--nocapture", "--test-threads=1"])
                .env("BLOOM_BEND_CHILD", "1")
                .env(variable, "1")
                .output()
                .expect("run the test binary");
            let log = String::from_utf8_lossy(&output.stdout).into_owned()
                + &String::from_utf8_lossy(&output.stderr);
            println!("--- {path}: {test}\n{log}");
            assert!(output.status.success(), "{path}: {test} failed");
            assert!(log.contains("1 passed"), "{path}: {test} did not run");
        }
    }
}

/// In a child of `bent_models_on_every_path`: the environment chose the path.
#[test]
fn the_path_is_the_one_asked_for() {
    if std::env::var_os("BLOOM_BEND_CHILD").is_none() {
        return;
    }
    let on = |v: &str| std::env::var(v).is_ok_and(|v| v == "1");
    let Some(eng) = engine() else {
        return;
    };
    if on("BLOOM_VSM") {
        assert!(crate::virtual_shadows::virtual_shadows_requested());
        assert!(eng.renderer.shadow_map.virtual_map.requested());
    }
    if on("BLOOM_MOBILE_SHADING") {
        assert!(super::super::mobile_shading::mobile_shading_enabled());
    }
    if on("BLOOM_LOW_TIER") {
        assert!(super::super::low_tier::low_tier());
    }
}

/// The scene pipelines that draw static models have a twin with the bend in its vertex stage
/// (`override BLOOM_BEND`), which `get` gives once a model is bent; until then the plain one,
/// whose vertex stage has none of the bend's code.
#[test]
fn the_scene_pipelines_have_a_bent_twin() {
    let Some(eng) = engine() else {
        return;
    };
    let r = &eng.renderer;
    for pipelines in [
        &r.scene_depth_pipeline,
        &r.scene_depth_opaque_pipeline,
        &*r.scene_pipeline,
        &*r.scene_pipeline_prepassed,
    ] {
        assert!(pipelines.full.bendable() && pipelines.compact.bendable());
    }
}

/// Grass that reads the field, and nothing that presses it: no splat, no interactor, no
/// field call. The field's pass runs on the first frame only (it clears the textures), and the
/// profiler, timing the passes, never reports it after that: a pass that does not run asks for
/// no timestamps (on Metal, a pair given out and not written keeps an older frame's times).
#[test]
fn grass_nothing_presses_runs_no_field_pass() {
    const BLADES: u64 = 0x1B3D_0835;
    const GRASS: &str = r#"// bloom: reads_impulse
#include "material_abi.wgsl"
struct In {
  @location(0) position: vec3<f32>,
  @location(7) instance_pos: vec3<f32>,
};
@vertex
fn vs_main(in: In) -> @builtin(position) vec4<f32> {
  let base = in.instance_pos + 0.2 * in.position;
  let push = impulse_push(base.xz);
  let world = base + vec3<f32>(push.x, -impulse_at(base.xz) - impulse_prev_at(base.xz), push.y);
  return view.view_proj * vec4<f32>(world, 1.0);
}
@fragment
fn fs_main() -> OpaqueOut {
  return OpaqueOut(vec4<f32>(0.1, 0.6, 0.1, 1.0), vec2<f32>(0.0, 0.85), vec2<f32>(0.0), vec4<f32>(0.1, 0.6, 0.1, 1.0));
}
"#;
    let Some(mut eng) = engine_with(gpu::Features::all()) else {
        return;
    };
    let blade = eng.models.gen_mesh_cube(0.05, 1.0, 0.05);
    let mesh = (*eng.models.get(blade).expect("a blade").meshes[0]).clone();
    assert!(eng.renderer.cache_model_if_static(BLADES, &[mesh]));
    let material = eng
        .renderer
        .compile_material_instanced_bucket(GRASS, 1, false)
        .expect("the grass material");
    let raw: Vec<f32> = (0..64)
        .flat_map(|i| {
            let (x, z) = ((i % 8) as f32 * 0.5 - 2.0, (i / 8) as f32 * 0.5 - 3.0);
            [x, 0.0, z, 0.0, 1.0, 0.2, 0.6, 0.2, 1.0]
        })
        .collect();
    let instances = eng.renderer.create_instance_buffer(&raw, 64);
    let draw = |eng: &mut EngineState| {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(20.0, 30.0, 60.0, 255.0);
        r.begin_mode_3d(0.0, 3.0, 4.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 50.0, 0.0);
        r.set_directional_light(0.4, 1.0, 0.3, 255.0, 255.0, 255.0, 3.0);
        r.draw_model_cached(GROUND, [0.0, -0.05, -1.0], 1.0, [0.8, 0.8, 0.8, 1.0]);
        r.submit_material_draw_instanced(material, BLADES, 0, instances, 64);
        eng.end_frame();
    };
    // Timed from the first frame, as a game profiling from its start: the first frame's
    // pass writes its timestamps into one frame slot of the profiler's ring.
    eng.profiler.set_enabled(true);
    for _ in 0..4 {
        draw(&mut eng);
    }
    assert_eq!(eng.renderer.impulse_field.passes, 1, "the first frame only");
    // A fresh window, without the first frame (`set_enabled` clears it).
    eng.profiler.set_enabled(false);
    eng.profiler.set_enabled(true);
    for _ in 0..30 {
        draw(&mut eng);
    }
    assert_eq!(eng.renderer.impulse_field.passes, 1, "and none after");
    let timed = eng.profiler.snapshot();
    if eng.profiler.has_gpu() {
        assert!(
            timed
                .iter()
                .any(|(label, _, gpu)| *label == "main_hdr_pass" && gpu.is_some()),
            "the passes are timed: {timed:?}"
        );
    }
    assert!(
        !timed.iter().any(|(label, _, _)| *label == "impulse_field"),
        "no field pass is reported: {timed:?}"
    );
}

/// A frame with its picture and its motion vectors from the MRT capture: (x, y) in UV units.
fn motion(eng: &mut EngineState, label: &str) -> (Vec<u8>, Vec<[f32; 2]>) {
    let dir =
        std::env::temp_dir().join(format!("bloom-impulse-bend-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    eng.renderer.pending_mrt_capture_dir = Some(dir.to_string_lossy().into_owned());
    let picture = frame(eng, true).expect("a picture");
    let bytes = std::fs::read(dir.join("motion-vectors.raw")).expect("the MRT capture");
    let _ = std::fs::remove_dir_all(&dir);
    let motion = bytes
        .chunks_exact(4)
        .map(|p| {
            let half = |i: usize| half::f16::from_le_bytes([p[i], p[i + 1]]).to_f32();
            [half(0), half(2)]
        })
        .collect();
    (picture, motion)
}

/// `bend_push_one` of `common/impulse_bend.wgsl` for a sphere.
fn push(p: [f32; 3], centre: [f32; 3], radius: f32) -> [f32; 3] {
    let away: [f32; 3] = std::array::from_fn(|i| p[i] - centre[i]);
    let d = away.iter().map(|v| v * v).sum::<f32>().sqrt();
    if d >= radius || d < 1e-5 {
        return [0.0; 3];
    }
    away.map(|v| v * (radius - d) / d)
}

/// Where `p` lands in the frame, in NDC.
fn ndc(vp: &[[f32; 4]; 4], p: [f32; 3]) -> [f32; 2] {
    let clip: [f32; 4] =
        std::array::from_fn(|r| (0..3).map(|c| vp[c][r] * p[c]).sum::<f32>() + vp[3][r]);
    [clip[0] / clip[3], clip[1] / clip[3]]
}

#[test]
fn the_bend_reaches_the_motion_vectors_as_its_change_only() {
    let Some(mut eng) = engine() else {
        return;
    };
    // Only the live push: an amount this small leaves the spring's lean out.
    assert!(eng.renderer.set_model_impulse_bend(COLUMN, 1e-6, 1.0));
    // A ball of 0.6 m at the column's top height walks east past its west face.
    let ball = |x: f32| [x, 2.0, 0.0];
    let set_ball = |eng: &mut EngineState, x: f32| {
        let r = &mut eng.renderer;
        assert!(r.set_foliage_interactor(0, ball(x), ball(x), 0.6, 0.0));
        assert!(r.set_foliage_interactor_count(1));
    };
    // The top face's first triangle, standing on the column's model origin at (0, 1, 0).
    let cube = eng.models.gen_mesh_cube(0.4, 2.0, 0.4);
    let mesh = &eng.models.get(cube).expect("the column").meshes[0];
    let positions = mesh.vertices.positions().to_vec();
    let triangle: [[f32; 3]; 3] = mesh
        .indices
        .chunks_exact(3)
        .map(|t| std::array::from_fn(|i| positions[t[i] as usize]))
        .find(|t: &[[f32; 3]; 3]| t.iter().all(|p| p[1] > 0.99))
        .expect("a top triangle")
        .map(|p| [p[0], p[1] + 1.0, p[2]]);

    // Held: bent and still, so last frame's bend equals this frame's.
    set_ball(&mut eng, -0.5);
    for _ in 0..4 {
        frame(&mut eng, false);
    }
    let (picture, held) = motion(&mut eng, "held");
    let column: Vec<usize> = (0..(SIZE * SIZE) as usize)
        .filter(|&i| green(picture[i * 4..i * 4 + 4].try_into().unwrap()))
        .collect();
    assert!(column.len() > 100);
    let worst = column
        .iter()
        .map(|&i| held[i][0].hypot(held[i][1]))
        .fold(0.0f32, f32::max);
    println!("held: largest motion on the column {worst:.6}");
    assert!(worst < 1e-4, "a still bend has no motion: {worst}");

    // Moving: at the middle of that triangle the motion vector is the change of its bent
    // corners on screen, last frame's ball to this frame's.
    for step in 1..=3 {
        let (was, now) = (-0.5 + 0.08 * (step - 1) as f32, -0.5 + 0.08 * step as f32);
        set_ball(&mut eng, now);
        let (_, moving) = motion(&mut eng, "moving");
        let vp = eng.renderer.current_vp_matrix;
        let bent = |x: f32| {
            triangle.map(|p| {
                let o = push(p, ball(x), 0.6);
                [p[0] + o[0], p[1] + o[1], p[2] + o[2]]
            })
        };
        let (before, after) = (
            bent(was).map(|p| ndc(&vp, p)),
            bent(now).map(|p| ndc(&vp, p)),
        );
        // A pixel well inside the triangle as drawn this frame, and its barycentric weights.
        let to_ndc = |x: u32, y: u32| {
            [
                (x as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0,
                1.0 - (y as f32 + 0.5) / SIZE as f32 * 2.0,
            ]
        };
        let weights = |q: [f32; 2]| {
            let [a, b, c] = after;
            let area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
            let wb = ((q[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (q[1] - a[1])) / area;
            let wc = ((b[0] - a[0]) * (q[1] - a[1]) - (q[0] - a[0]) * (b[1] - a[1])) / area;
            [1.0 - wb - wc, wb, wc]
        };
        let (px, py, w) = (0..SIZE)
            .flat_map(|y| (0..SIZE).map(move |x| (x, y)))
            .map(|(x, y)| (x, y, weights(to_ndc(x, y))))
            .max_by(|a, b| {
                let inner = |w: [f32; 3]| w[0].min(w[1]).min(w[2]);
                inner(a.2).total_cmp(&inner(b.2))
            })
            .unwrap();
        assert!(
            w.iter().all(|&w| w > 0.1),
            "a pixel inside the triangle: {w:?}"
        );
        // The velocity target is half the NDC change (`shade_main_scene`).
        let expected: [f32; 2] = std::array::from_fn(|c| {
            (0..3)
                .map(|k| w[k] * (after[k][c] - before[k][c]))
                .sum::<f32>()
                * 0.5
        });
        let got = moving[(py * SIZE + px) as usize];
        println!("step {step}: pixel ({px}, {py}) motion {got:?}, expected {expected:?}");
        assert!(
            expected[0] > 1e-3,
            "the ball pushes the corner east on screen"
        );
        for c in 0..2 {
            assert!(
                (got[c] - expected[c]).abs()
                    < 0.1 * expected[0].abs().max(expected[1].abs()) + 1e-4,
                "step {step}: motion {got:?} against the bend's change {expected:?}"
            );
        }
    }
}

/// GPU time of the main and shadow passes with 100 dense bushes (4096 vertices each) bent
/// and 64 bodies walking among them, against the same bushes unbent: blocks of 130 frames
/// (the profiler averages 120),
/// alternating, so a busy machine weighs on both alike.
#[test]
#[ignore = "GPU timing"]
fn bend_cost() {
    const BUSH: u64 = 0x1B3D_0834;
    let Some(mut eng) = engine_with(gpu::Features::TIMESTAMP_QUERY) else {
        return;
    };
    let cube = eng.models.gen_mesh_cube(1.0, 1.0, 1.0);
    let mut mesh = (*eng.models.get(cube).expect("a cube").meshes[0]).clone();
    let n = 64u32;
    let vertices: Vec<crate::renderer::Vertex3D> = (0..n * n)
        .map(|i| {
            let (u, v) = (
                (i % n) as f32 / (n - 1) as f32,
                (i / n) as f32 / (n - 1) as f32,
            );
            let angle = u * std::f32::consts::TAU;
            crate::renderer::Vertex3D {
                position: [0.5 * angle.cos(), v * 1.2, 0.5 * angle.sin()],
                normal: [angle.cos(), 0.0, angle.sin()],
                color: [1.0; 4],
                uv: [u, v],
                joints: [0.0; 4],
                weights: [0.0; 4],
                tangent: [1.0, 0.0, 0.0, 1.0],
            }
        })
        .collect();
    let mut indices = Vec::new();
    for y in 0..n - 1 {
        for x in 0..n - 1 {
            let i = y * n + x;
            indices.extend([i, i + 1, i + n, i + 1, i + n + 1, i + n]);
        }
    }
    mesh.vertices = crate::models::VertexStore::from_vertices(&vertices);
    mesh.indices = indices;
    assert!(eng.renderer.cache_model_if_static(BUSH, &[mesh]));
    eng.profiler.set_enabled(true);
    let mut samples: [Vec<(f64, f64)>; 2] = Default::default();
    for block in 0..8 {
        let bent = block % 2 == 1;
        assert!(eng
            .renderer
            .set_model_impulse_bend(BUSH, if bent { 0.4 } else { 0.0 }, 1.2));
        for f in 0..130 {
            let t = (block * 130 + f) as f32 / 60.0;
            let r = &mut eng.renderer;
            for i in 0..64 {
                let (dz, dx) = (t + i as f32).sin_cos();
                let (x, z) = (
                    (i % 8) as f32 * 1.5 - 5.0 + dx,
                    (i / 8) as f32 * 1.5 - 5.0 + dz,
                );
                assert!(r.set_foliage_interactor(i, [x, 0.3, z], [x, 1.6, z], 0.4, 0.3));
            }
            assert!(r.set_foliage_interactor_count(64));
            eng.begin_frame();
            let r = &mut eng.renderer;
            r.set_clear_color(20.0, 30.0, 60.0, 255.0);
            r.begin_mode_3d(0.0, 9.0, 12.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 50.0, 0.0);
            r.set_directional_light(0.4, 1.0, 0.3, 255.0, 255.0, 255.0, 3.0);
            for i in 0..100 {
                let (x, z) = ((i % 10) as f32 * 1.2 - 5.4, (i / 10) as f32 * 1.2 - 5.4);
                r.draw_model_cached(BUSH, [x, 0.0, z], 1.0, [0.2, 0.7, 0.2, 1.0]);
            }
            eng.end_frame();
        }
        let rows = eng.profiler.snapshot();
        let gpu = |name: &str| {
            rows.iter()
                .filter(|(label, _, _)| label.contains(name))
                .filter_map(|(_, _, gpu)| *gpu)
                .sum::<f64>()
        };
        samples[usize::from(bent)].push((gpu("main_hdr") + gpu("depth_prepass"), gpu("shadow")));
    }
    for (name, s) in ["unbent", "bent"].iter().zip(&samples) {
        let main: Vec<String> = s.iter().map(|v| format!("{:.2}", v.0 / 1000.0)).collect();
        let shadow: Vec<String> = s.iter().map(|v| format!("{:.2}", v.1 / 1000.0)).collect();
        println!("{name}: prepass + main ms {main:?}, shadow ms {shadow:?}");
    }
}
