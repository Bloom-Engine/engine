//! Character shadow tiles draw other figures from their proxies (`renderer::RAY_PROXY_MATERIAL`)
//! and give a figure out of view no tile; self-checking, no reference image. Its own test binary:
//! the tiles are reserved once per process, before the first renderer exists.
//!
//! Two neutral figures (a head, a body, legs and an arm on its own joint) in a low sun from the
//! right: the neighbour, off to the right, shades the one in the picture. The proxy has a real
//! one's 4,000 triangles and is 2 mm thinner all round; a second one has 768.
//!
//! `BLOOM_KEEP_CHARACTER_TILES=<directory>` keeps the pictures.

use bloom_shared::character_shadows::{set_full_tiles, store_capacity};
use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D, RAY_PROXY_MATERIAL};

const W: u32 = 640;
const H: u32 = 640;
const FIGURE: u64 = 0xC4A3_0001;
const BARE: u64 = 0xC4A3_0002;
const COARSE: u64 = 0xC4A3_0003;
const PROP: u64 = 0xC4A3_0004;
const SUN: [f64; 3] = [0.9, 0.25, 0.35];
const SHOULDER_HEIGHT: f32 = 1.38;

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
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, W, H));
    // The engine's fixed clock: time-driven content then depends on the frame count alone.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    eng.renderer.set_taa_enabled(false);
    eng.renderer.set_render_scale(1.0);
    eng.renderer.set_shadows_enabled(true);
    eng.renderer.set_sun_angular_diameter(0.53);
    Some(eng)
}

/// The figure's ellipsoids, `segments` around and `rings` up, `thinner` metres off each radius.
fn body(name: &str, segments: u32, rings: u32, thinner: f32) -> MeshData {
    // (centre, radii, joint)
    let parts: [([f32; 3], [f32; 3], f32); 4] = [
        ([0.0, 1.62, 0.0], [0.085, 0.12, 0.1], 0.0),
        ([0.0, 1.12, 0.0], [0.19, 0.34, 0.12], 0.0),
        ([0.0, 0.45, 0.0], [0.14, 0.45, 0.11], 0.0),
        ([0.23, 1.1, 0.0], [0.035, 0.3, 0.04], 1.0),
    ];
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    for (centre, radii, joint) in parts {
        let base = vertices.len() as u32;
        for j in 0..=rings {
            let (up, y) = (j as f32 / rings as f32 * std::f32::consts::PI).sin_cos();
            for i in 0..=segments {
                let (s, c) = (i as f32 / segments as f32 * std::f32::consts::TAU).sin_cos();
                let unit = [up * c, y, up * s];
                let n: [f32; 3] = std::array::from_fn(|a| unit[a] / radii[a]);
                let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                vertices.push(Vertex3D {
                    position: std::array::from_fn(|a| centre[a] + unit[a] * (radii[a] - thinner)),
                    normal: n.map(|v| v / l),
                    color: [1.0; 4],
                    uv: [0.0; 2],
                    joints: [joint, 0.0, 0.0, 0.0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                });
            }
        }
        for j in 0..rings {
            for i in 0..segments {
                let a = base + j * (segments + 1) + i;
                let b = a + segments + 1;
                indices.extend([a, a + 1, b + 1, a, b + 1, b]);
            }
        }
    }
    MeshData {
        material_name: Some(name.into()),
        vertices: vertices.into(),
        secondary_tex_coords: None,
        fabric: None,
        indices,
        texture_idx: None,
        normal_texture_idx: None,
        metallic_roughness_texture_idx: None,
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: None,
        metallic_factor: 0.0,
        roughness_factor: 1.0,
        emissive_factor: [0.0; 3],
        alpha_mode: MaterialAlphaMode::Opaque,
        alpha_cutoff: 0.0,
        alpha_coverage_mips: false,
        double_sided: false,
        transmission: Default::default(),
        layered_pbr: Default::default(),
        texture_params: Default::default(),
        morph: None,
    }
}

/// The rest pose, and the arm lifted by `angle` past the front round the shoulder.
fn pose(angle: f32) -> [[[f32; 4]; 4]; 2] {
    let (s, c) = angle.sin_cos();
    let y = SHOULDER_HEIGHT;
    let turned = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, c, -s, 0.0],
        [0.0, s, c, 0.0],
        [0.0, y - c * y, s * y, 1.0],
    ];
    [pose_identity(), turned]
}

fn pose_identity() -> [[f32; 4]; 4] {
    std::array::from_fn(|c| std::array::from_fn(|r| f32::from(u8::from(c == r))))
}

#[derive(Copy, Clone)]
struct Neighbour {
    model: u64,
    at: [f32; 3],
    arm: f32,
}

/// `frames` frames of the figure at the origin and its neighbour; the last picture.
/// `ahead` false: the camera looks away from both.
fn render(eng: &mut EngineState, frames: u32, who: Option<Neighbour>, ahead: bool) -> Vec<u8> {
    let mut shot = None;
    for i in 0..frames {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(77.0, 102.0, 153.0, 255.0);
        let (eye, z) = ([0.0, 1.45, 1.5], if ahead { 0.0 } else { 9.0 });
        r.begin_mode_3d(
            eye[0], eye[1], eye[2], 0.0, 1.35, z, 0.0, 1.0, 0.0, 40.0, 0.0,
        );
        r.set_directional_light(SUN[0], SUN[1], SUN[2], 255.0, 245.0, 230.0, 3.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.15);
        r.draw_plane(0.0, 0.0, 0.0, 12.0, 12.0, 0.6, 0.55, 0.5, 1.0);
        r.set_joint_matrices_scaled(0x10_0001, &pose(0.0), 1.0, [0.0; 3], 0.0, 1.0);
        r.draw_model_cached_skinned(FIGURE, [0.0; 3], 1.0, [0.8, 0.7, 0.6, 1.0]);
        if let Some(n) = who {
            r.set_joint_matrices_scaled(0x10_0002, &pose(n.arm), 1.0, n.at, 0.0, 1.0);
            r.draw_model_cached_skinned(n.model, n.at, 1.0, [0.6, 0.7, 0.8, 1.0]);
        }
        r.screenshot_requested = i + 1 == frames;
        eng.end_frame();
        if i + 1 == frames {
            shot = eng.renderer.screenshot_data.take();
        }
    }
    shot.expect("no screenshot").2
}

fn keep(name: &str, rgba: &[u8]) {
    if let Some(directory) = std::env::var_os("BLOOM_KEEP_CHARACTER_TILES") {
        let path = std::path::Path::new(&directory).join(format!("tile-proxy-{name}.png"));
        image::save_buffer(&path, rgba, W, H, image::ColorType::Rgba8).unwrap();
    }
}

/// Mean difference in 8-bit values, and the share of pixels over 24.
fn difference(a: &[u8], b: &[u8]) -> (f64, f64) {
    let (mut sum, mut over) = (0.0f64, 0usize);
    for (a, b) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        let d = (0..3).map(|k| a[k].abs_diff(b[k])).max().unwrap_or(0);
        sum += f64::from(d);
        over += usize::from(d > 24);
    }
    let pixels = f64::from(W * H);
    (sum / pixels, over as f64 / pixels)
}

/// The same picture: no farther from the full one than a second full render of the scene is (the
/// filter's noise, which moves with the frame count).
fn assert_same(eng: &mut EngineState, name: &str, who: Neighbour, ahead: bool) {
    let shots = [true, true, false].map(|full| {
        set_full_tiles(full);
        render(eng, 4, Some(who), ahead)
    });
    let [first, again, drawn] = &shots;
    let ((noise, _), (mean, over)) = (difference(first, again), difference(first, drawn));
    eprintln!(
        "{name}: mean {mean:.3} (noise {noise:.3}), {:.3} % over 24",
        100.0 * over
    );
    assert!(
        mean < 1.5 * noise + 0.05 && over == 0.0,
        "{name}: {mean:.3} of {noise:.3}, {over:.5}"
    );
}

/// The picture with every caster in full, then as the engine draws it; and the first tile's figures.
fn both(eng: &mut EngineState, name: &str, who: Neighbour) -> (Vec<u8>, Vec<u8>, [u32; 3]) {
    set_full_tiles(true);
    let full = render(eng, 4, Some(who), true);
    set_full_tiles(false);
    let drawn = render(eng, 4, Some(who), true);
    keep(&format!("{name}-full"), &full);
    keep(&format!("{name}-drawn"), &drawn);
    (full, drawn, eng.renderer.character_shadow_tile_figures()[0])
}

#[test]
fn other_figures_cast_into_a_tile_from_their_proxies() {
    assert!(store_capacity(2));
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let whole = body("figure", 96, 64, 0.0);
    let proxy = body(RAY_PROXY_MATERIAL, 24, 20, 0.002);
    let coarse = body(RAY_PROXY_MATERIAL, 12, 8, 0.002);
    let coarse_count = coarse.indices.len() as u32 / 3;
    let (full_count, proxy_count) = (
        whole.indices.len() as u32 / 3,
        proxy.indices.len() as u32 / 3,
    );
    assert!(eng
        .renderer
        .cache_model_if_static(FIGURE, &[whole.clone(), proxy]));
    assert!(eng
        .renderer
        .cache_model_if_static(COARSE, &[whole.clone(), coarse]));
    assert!(eng.renderer.cache_model_if_static(BARE, &[whole]));
    assert!(eng.renderer.set_character_shadows(2, 10.0));
    // (along the sun's way over the ground, so its shadow falls on the figure)
    let beside = |distance: f32, arm: f32, model: u64| Neighbour {
        model,
        at: [distance, 0.0, distance * (SUN[2] / SUN[0]) as f32],
        arm,
    };
    let alone = render(&mut eng, 4, None, true);
    keep("alone", &alone);

    // A metre off: from the proxy, in the picture the full meshes give, in either pose of its arm.
    let mut poses = Vec::new();
    for (name, arm, model, count) in [
        ("far-arm-down", 0.0, FIGURE, proxy_count),
        ("far-arm-up", 2.85, FIGURE, proxy_count),
        ("far-coarse", 0.0, COARSE, coarse_count),
    ] {
        let (full, drawn, figures) = both(&mut eng, name, beside(1.1, arm, model));
        let (mean, over) = difference(&full, &drawn);
        let (cast, cast_over) = difference(&alone, &drawn);
        eprintln!(
            "{name}: {figures:?} triangles; mean {mean:.3}, {:.3} % over 24 (its shadow: {cast:.2}, {:.1} %)",
            100.0 * over,
            100.0 * cast_over
        );
        assert_eq!(figures, [full_count, 0, count], "{name}");
        assert!(cast > 1.0, "{name}: the neighbour casts no shadow: {cast}");
        assert!(
            mean < 0.5 && over < 0.005,
            "{name}: the proxy changes the picture: mean {mean:.3}, {over:.4} over 24"
        );
        poses.push((full, drawn));
    }
    // The proxy moves with the arm: where the raised arm changes the full meshes' shadow, the
    // proxy's is that of the raised arm.
    let ((down, _), (up, up_drawn)) = (&poses[0], &poses[1]);
    let off = |a: &[u8], b: &[u8], i: usize| f64::from(a[i].abs_diff(b[i]));
    let arm: Vec<usize> = (0..down.len())
        .step_by(4)
        .filter(|&i| off(down, up, i) > 24.0)
        .collect();
    let mean =
        |a: &[u8], b: &[u8]| arm.iter().map(|&i| off(a, b, i)).sum::<f64>() / arm.len() as f64;
    let (own, moved) = (mean(up_drawn, up), mean(up_drawn, down));
    eprintln!(
        "raised arm by proxy, over its {} pixels: {own:.1} from the full one, {moved:.1} from the lowered",
        arm.len()
    );
    assert!(arm.len() > 500, "the arm's shadow does not move");
    assert!(
        own < 0.25 * moved,
        "the proxy does not follow the pose: {own:.1} own, {moved:.1} the other"
    );

    // Without a proxy: its full meshes, the same picture.
    let (_, _, figures) = both(&mut eng, "bare", beside(1.1, 0.0, BARE));
    assert_eq!(figures, [full_count, full_count, 0], "no proxy to draw");
    assert_same(&mut eng, "bare", beside(1.1, 0.0, BARE), true);

    // Walking up: the proxy until the line, then the full meshes, the same picture.
    let mut line = None;
    for i in 0..60 {
        let who = beside(1.1 - 0.015 * i as f32, 0.0, FIGURE);
        render(&mut eng, 1, Some(who), true);
        if eng.renderer.character_shadow_tile_figures()[0][2] == 0 {
            line = Some(1.1 - 0.015 * i as f32);
            break;
        }
    }
    let line = line.expect("a near figure is never drawn in full");
    render(&mut eng, 1, Some(beside(1.1, 0.0, FIGURE)), true);
    // (the greatest step there is: what changes as the full meshes take over)
    let (full, drawn, figures) = both(&mut eng, "line", beside(line + 0.015, 0.0, FIGURE));
    let (mean, over) = difference(&full, &drawn);
    both(&mut eng, "line-coarse", beside(line + 0.015, 0.0, COARSE));
    eprintln!(
        "last by proxy at {:.3} m between middles: mean {mean:.3}, {:.3} % over 24",
        line + 0.015,
        100.0 * over
    );
    assert_eq!(figures, [full_count, 0, proxy_count]);
    assert!(
        mean < 0.5 && over < 0.005,
        "a step at the line: mean {mean:.3}, {over:.4} over 24"
    );
    for (name, distance) in [("near", line), ("touching", 0.42)] {
        let (_, _, figures) = both(&mut eng, name, beside(distance, 0.0, FIGURE));
        assert_eq!(figures, [full_count, full_count, 0], "{name}");
        assert_same(&mut eng, name, beside(distance, 0.0, FIGURE), true);
    }
    // Swaying 2 cm on the line it stays as it is.
    let mut kinds = Vec::new();
    for i in 0..60 {
        let who = beside(line + 0.02 * (i as f32 * 0.8).sin(), 0.0, FIGURE);
        render(&mut eng, 1, Some(who), true);
        kinds.push(eng.renderer.character_shadow_tile_figures()[0][1] > 0);
    }
    let changes = kinds.windows(2).filter(|k| k[0] != k[1]).count();
    assert!(changes <= 1, "it flickers on the line: {changes} changes");

    // The neighbour out of the picture had no tile of its own in all of this, and cast; with both
    // out of it there is no tile at all.
    let far = beside(1.1, 0.0, FIGURE);
    render(&mut eng, 2, Some(far), true);
    assert_eq!(eng.renderer.character_shadow_tiles_drawn(), 1);
    set_full_tiles(true);
    render(&mut eng, 2, Some(far), true);
    assert_eq!(eng.renderer.character_shadow_tiles_drawn(), 2);
    render(&mut eng, 2, Some(far), false);
    assert_eq!(eng.renderer.character_shadow_tiles_drawn(), 2);
    set_full_tiles(false);
    render(&mut eng, 2, Some(far), false);
    assert_eq!(eng.renderer.character_shadow_tiles_drawn(), 0);
    assert_same(&mut eng, "away", far, false);

    // A figure left out of the sun's shadows casts none by its proxy either.
    render_without_sun_cast(&mut eng, far);
    assert_eq!(
        eng.renderer.character_shadow_tile_figures(),
        &[[full_count, 0, 0]]
    );

    near_figure_is_held_in_any_order(&mut eng, line);
    props_are_no_figures(&mut eng, full_count);
    no_tiles_without_shadows(&mut eng);
}

/// One frame of the figure and, each if given, its neighbour, a third figure far off to the side
/// that is drawn before them, and a prop at a place: the first tile's figures.
fn frame_with(
    eng: &mut EngineState,
    who: Option<Neighbour>,
    first: bool,
    prop: Option<[f32; 3]>,
) -> Vec<[u32; 3]> {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.begin_mode_3d(0.0, 1.45, 1.5, 0.0, 1.35, 0.0, 0.0, 1.0, 0.0, 40.0, 0.0);
    r.set_directional_light(SUN[0], SUN[1], SUN[2], 255.0, 245.0, 230.0, 3.0);
    if first {
        let at = [-6.0, 0.0, 0.0];
        r.set_joint_matrices_scaled(0x10_0003, &pose(0.0), 1.0, at, 0.0, 1.0);
        r.draw_model_cached_skinned(FIGURE, at, 1.0, [1.0; 4]);
    }
    r.set_joint_matrices_scaled(0x10_0001, &pose(0.0), 1.0, [0.0; 3], 0.0, 1.0);
    r.draw_model_cached_skinned(FIGURE, [0.0; 3], 1.0, [0.8, 0.7, 0.6, 1.0]);
    if let Some(n) = who {
        r.set_joint_matrices_scaled(0x10_0002, &pose(n.arm), 1.0, n.at, 0.0, 1.0);
        r.draw_model_cached_skinned(n.model, n.at, 1.0, [0.6, 0.7, 0.8, 1.0]);
    }
    if let Some(at) = prop {
        r.draw_model_cached(PROP, at, 1.0, [1.0; 4]);
    }
    eng.end_frame();
    eng.renderer.character_shadow_tile_figures().to_vec()
}

/// A near figure is held to 0.1 m past the line, also when a figure drawn before it moves its pose
/// in the joint buffer.
fn near_figure_is_held_in_any_order(eng: &mut EngineState, line: f32) {
    let at = |distance: f32| {
        Some(Neighbour {
            model: FIGURE,
            at: [distance, 0.0, distance * (SUN[2] / SUN[0]) as f32],
            arm: 0.0,
        })
    };
    assert!(frame_with(eng, at(line - 0.02), false, None)[0][1] > 0);
    let held = at(line + 0.05);
    assert!(frame_with(eng, held, false, None)[0][1] > 0, "not held");
    for first in [true, false, true] {
        let figures = frame_with(eng, held, first, None);
        assert!(figures[0][1] > 0, "another before it {first}: {figures:?}");
    }
}

/// A prop that moves is cast into the tile and is no figure's.
fn props_are_no_figures(eng: &mut EngineState, full_count: u32) {
    let mut prop = body("prop", 16, 8, 0.0);
    let mut vertices = prop.vertices.to_vertices();
    vertices.iter_mut().for_each(|v| v.weights = [0.0; 4]);
    prop.vertices = vertices.into();
    let count = prop.indices.len() as u32 / 3;
    assert!(eng.renderer.cache_model_if_static(PROP, &[prop]));
    let mut moving = Vec::new();
    for i in 0..4 {
        let at = [0.5 + 0.01 * i as f32, 0.0, 0.2];
        let figures = frame_with(eng, None, false, Some(at));
        assert_eq!(
            figures,
            [[full_count, 0, 0]],
            "the prop counted as a figure"
        );
        moving.push(eng.renderer.character_shadow_tile_load()[0][1]);
    }
    assert_eq!(moving[3], full_count + count, "the prop is not in the tile");
}

/// With the shadows off the last frame drew no tile: nothing is reported of an earlier one.
fn no_tiles_without_shadows(eng: &mut EngineState) {
    assert_eq!(frame_with(eng, None, false, None).len(), 1);
    eng.renderer.set_shadows_enabled(false);
    assert!(frame_with(eng, None, false, None).is_empty());
    let r = &eng.renderer;
    assert_eq!(r.character_shadow_tiles_drawn(), 0);
    assert!(r.character_shadow_tile_sizes().is_empty());
    assert!(r.character_shadow_tile_load().is_empty());
    assert!(r.character_shadow_seed_cells().is_empty());
    eng.renderer.set_shadows_enabled(true);
    assert_eq!(frame_with(eng, None, false, None).len(), 1);
}

fn render_without_sun_cast(eng: &mut EngineState, who: Neighbour) {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.begin_mode_3d(0.0, 1.45, 1.5, 0.0, 1.35, 0.0, 0.0, 1.0, 0.0, 40.0, 0.0);
    r.set_directional_light(SUN[0], SUN[1], SUN[2], 255.0, 245.0, 230.0, 3.0);
    r.set_joint_matrices_scaled(0x10_0001, &pose(0.0), 1.0, [0.0; 3], 0.0, 1.0);
    r.draw_model_cached_skinned(FIGURE, [0.0; 3], 1.0, [0.8, 0.7, 0.6, 1.0]);
    r.set_immediate_cast_shadows(false);
    r.set_joint_matrices_scaled(0x10_0002, &pose(who.arm), 1.0, who.at, 0.0, 1.0);
    r.draw_model_cached_skinned(who.model, who.at, 1.0, [0.6, 0.7, 0.8, 1.0]);
    r.set_immediate_cast_shadows(true);
    eng.end_frame();
}
