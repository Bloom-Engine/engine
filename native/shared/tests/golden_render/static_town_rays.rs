//! A mostly static town in the ray scene: a few very large static meshes (one of 3.6M indices),
//! a few hundred small static pieces, and a handful of skinned figures. `accel_rebuild` is what
//! the ray scene costs a frame; once the static meshes' BLAS are built it should be the figures'
//! work alone, and nothing at all when nothing moves.

#[allow(unused_imports)]
use super::super::*;
use bloom_shared::renderer::RaySceneBuilds;

const FIGURE: u64 = 0x7A11_0002;

fn grid(n: usize, size: f32, skinned: bool) -> (Vec<Vertex3D>, Vec<u32>) {
    let mut vertices = Vec::with_capacity((n + 1) * (n + 1));
    for j in 0..=n {
        for i in 0..=n {
            let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
            vertices.push(Vertex3D {
                // A little relief, so the BLAS is not a flat sheet.
                position: [
                    u * size,
                    v * size,
                    (u * 40.0).sin() * (v * 30.0).cos() * 0.05,
                ],
                normal: [0.0, 0.0, 1.0],
                color: [0.6, 0.55, 0.5, 1.0],
                uv: [u, v],
                joints: [0.0; 4],
                weights: if skinned {
                    [1.0, 0.0, 0.0, 0.0]
                } else {
                    [0.0; 4]
                },
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
    }
    let mut indices = Vec::with_capacity(n * n * 6);
    let row = n as u32 + 1;
    for j in 0..n as u32 {
        for i in 0..n as u32 {
            let a = j * row + i;
            let b = a + row;
            indices.extend_from_slice(&[a, a + 1, b + 1, a, b + 1, b]);
        }
    }
    (vertices, indices)
}

fn cache_figure(eng: &mut EngineState, n: usize) {
    let (vertices, indices) = grid(n, 1.0, true);
    assert!(eng.renderer.cache_model_if_static(
        FIGURE,
        &[MeshData {
            material_name: None,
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
            double_sided: true,
            transmission: Default::default(),
            layered_pbr: Default::default(),
            texture_params: Default::default(),
            morph: None,
        }]
    ));
}

fn translation(p: [f32; 3]) -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [p[0], p[1], p[2], 1.0],
    ]
}

/// The town: one wall of 1.2M triangles (3.6M indices), `big` more of 320k, and `small` cubes.
fn build_town(eng: &mut EngineState, big: usize, small: usize) {
    let (v, i) = grid(775, 30.0, false);
    assert_eq!(i.len(), 775 * 775 * 6);
    let wall = eng.scene.create_node();
    eng.scene.update_geometry(wall, v, i);
    eng.scene
        .set_transform(wall, translation([-15.0, -2.0, -30.0]));
    for b in 0..big {
        let (v, i) = grid(400, 12.0, false);
        let node = eng.scene.create_node();
        eng.scene.update_geometry(node, v, i);
        eng.scene
            .set_transform(node, translation([-24.0 + b as f32 * 13.0, -2.0, -18.0]));
    }
    for s in 0..small {
        let (v, i) = cube_verts(0.3, [0.7, 0.6, 0.5, 1.0]);
        let node = eng.scene.create_node();
        eng.scene.update_geometry(node, v, i);
        eng.scene.set_transform(
            node,
            translation([(s % 30) as f32 - 15.0, -1.5, -4.0 - (s / 30) as f32]),
        );
    }
}

/// A frame's draws: the camera and the figures (posed anew when `moving`).
fn draw(eng: &mut EngineState, figures: usize, moving: bool, clock: f32) {
    let r = &mut eng.renderer;
    r.set_clear_color(40.0, 60.0, 90.0, 255.0);
    r.begin_mode_3d(0.0, 1.5, 6.0, 0.0, 0.5, -10.0, 0.0, 1.0, 0.0, 60.0, 0.0);
    r.set_ambient_light(255.0, 255.0, 255.0, 0.3);
    r.set_directional_light(0.3, -1.0, 0.2, 255.0, 255.0, 255.0, 1.0);
    for f in 0..figures {
        let sway = if moving {
            (clock * 0.05 + f as f32).sin() * 0.05
        } else {
            0.0
        };
        let pose = translation([f as f32 * 1.5 - 3.0, -1.0 + sway, -3.0]);
        r.set_joint_matrices_scaled(0x7A30_0000 + f as u64, &[pose], 1.0, [0.0; 3], 0.0, 1.0);
        r.draw_model_cached_skinned(FIGURE, [0.0; 3], 1.0, [1.0; 4]);
    }
}

fn frame(eng: &mut EngineState, figures: usize, moving: bool, clock: f32) {
    eng.begin_frame();
    draw(eng, figures, moving, clock);
    eng.end_frame();
}

struct Row {
    accel_ms: f64,
    skin_ms: f64,
    gpu_sum_ms: f64,
    wall_ms: f64,
    built: f64,
    refitted: f64,
    scenes: f64,
}

fn measure(
    eng: &mut EngineState,
    figures: usize,
    moving: bool,
    frames: usize,
    clock: &mut f32,
) -> Row {
    eng.profiler.set_enabled(false);
    eng.profiler.set_enabled(true);
    let _ = bloom_shared::gpu::build_totals(); // (taken: the counts restart here)
    let start = std::time::Instant::now();
    for _ in 0..frames {
        *clock += 1.0;
        frame(eng, figures, moving, *clock);
    }
    let wall_ms = start.elapsed().as_secs_f64() * 1000.0 / frames as f64;
    let counts = bloom_shared::gpu::build_totals();
    let rows = eng.profiler.snapshot();
    let gpu = |label: &str| {
        rows.iter()
            .find_map(|(l, _, g)| (*l == label).then_some(*g))
            .flatten()
            .map_or(0.0, |us| us / 1000.0)
    };
    let gpu_sum_ms = rows.iter().filter_map(|(_, _, g)| *g).sum::<f64>() / 1000.0;
    let per = |a: u64| a as f64 / frames as f64;
    Row {
        accel_ms: gpu("accel_rebuild"),
        skin_ms: gpu("accel_skin"),
        gpu_sum_ms,
        wall_ms,
        built: per(counts.meshes_built),
        refitted: per(counts.meshes_refitted),
        scenes: per(counts.scenes_built),
    }
}

/// A measurement, run by name and alone:
///
///     cargo test --release --test golden_render a_static_town_rebuilds_its_ray_scene \
///         -- --ignored --nocapture
///
/// FIGURE_TRIS (default 60000) sets each figure's triangles, FIGURES (default 4) their number,
/// TOWN_PIECES (default 300) the small static pieces; BLOOM_PASS_STATS=1 counts the builds,
/// BLOOM_RAY_SKIN_ROW=1 times the pre-skin on a row of its own (accel_skin), BLOOM_RAY_BUILD_LOG=1
/// prints why each BLAS was built.
#[test]
#[ignore = "a measurement: run it alone"]
fn a_static_town_rebuilds_its_ray_scene() {
    let _guard = lock_rt_goldens();
    let Some((mut eng, _)) = try_engine_rt().expect("a high-tier GPU device") else {
        eprintln!("skip: no high-tier GPU device");
        return;
    };
    let tris: usize = std::env::var("FIGURE_TRIS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60_000);
    let env = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let (figures, pieces) = (env("FIGURES", 4), env("TOWN_PIECES", 300));
    let n = ((tris / 2) as f64).sqrt().round() as usize;
    // RAY_POOL=1: the skin pool on, as a game with a crowd runs it.
    eng.renderer
        .set_ray_scene_skin_pool(std::env::var("RAY_POOL").is_ok_and(|v| v == "1"));
    // RAY_CUT=1, RAY_TURNS=1: the skin cut (20 m, 5 m behind) and turns (from 8 m, every 2).
    if std::env::var("RAY_CUT").is_ok_and(|v| v == "1") {
        eng.renderer.set_ray_skin_cut(20.0, 5.0);
    }
    if std::env::var("RAY_TURNS").is_ok_and(|v| v == "1") {
        eng.renderer.set_ray_skin_turns(8.0, 2);
    }
    cache_figure(&mut eng, n);
    build_town(&mut eng, 4, pieces);
    let mut clock = 0.0;
    // Let every static BLAS be built (one a frame) before measuring.
    for _ in 0..40 {
        clock += 1.0;
        frame(&mut eng, figures, true, clock);
    }
    for serial in [true, false] {
        eng.profiler.set_serial_passes(Some(serial));
        for (figures, moving, what) in [
            (0, false, "static only"),
            (figures, false, "figures held"),
            (figures, true, "figures moving"),
        ] {
            measure(&mut eng, figures, moving, 20, &mut clock);
            let r = measure(&mut eng, figures, moving, 90, &mut clock);
            eprintln!(
                "TOWN serial={serial} {pieces} pieces, {figures} {what} ({tris} tris each): accel_rebuild {:.2} ms \
                 (accel_skin {:.2}), gpu rows {:.2} ms, frame {:.2} ms; a frame {:.2} \
                 built {:.2} refitted {:.2} scenes",
                r.accel_ms, r.skin_ms, r.gpu_sum_ms, r.wall_ms, r.built, r.refitted, r.scenes
            );
        }
    }
    eprintln!(
        "TOWN builds by reason: {:?}",
        eng.renderer.ray_build_counts()
    );
}

/// The ray scene is built only when something in it changed: not while a static town and its
/// figures stand still, again when a figure moves or a static piece is moved, and the picture is
/// the same as with a build every frame.
#[test]
fn a_still_ray_scene_is_not_built_again() {
    let _guard = lock_rt_goldens();
    let run = |skip: bool| -> Option<(Vec<RaySceneBuilds>, Vec<u8>)> {
        let (mut eng, _) = try_engine_rt().expect("a high-tier GPU device")?;
        eng.renderer.set_ray_scene_build_skip(skip);
        cache_figure(&mut eng, 20);
        let (v, i) = grid(40, 12.0, false);
        let floor = eng.scene.create_node();
        eng.scene.update_geometry(floor, v, i);
        let mut lying = translation([-6.0, -1.0, 2.0]);
        lying[1] = [0.0, 0.0, -1.0, 0.0];
        lying[2] = [0.0, 1.0, 0.0, 0.0];
        eng.scene.set_transform(floor, lying);
        let (v, i) = cube_verts(0.4, [0.8, 0.7, 0.6, 1.0]);
        let cube = eng.scene.create_node();
        eng.scene.update_geometry(cube, v, i);
        eng.scene
            .set_transform(cube, translation([1.0, -0.6, -2.0]));
        let mut counts = Vec::new();
        let mut clock = 0.0;
        let mut step = |eng: &mut EngineState, figures: usize, moving: bool, frames: usize| {
            for _ in 0..frames {
                clock += 1.0;
                frame(eng, figures, moving, clock);
            }
            eng.renderer.ray_scene_builds()
        };
        counts.push(step(&mut eng, 1, true, 8)); // 0: the figure moving
        counts.push(step(&mut eng, 1, false, 2)); // 1: held (its first held frames)
        counts.push(step(&mut eng, 1, false, 10)); // 2: held
        eng.scene
            .set_transform(cube, translation([1.2, -0.6, -2.0]));
        counts.push(step(&mut eng, 1, false, 1)); // 3: a static piece moved
        counts.push(step(&mut eng, 1, false, 10)); // 4: held again
        counts.push(step(&mut eng, 1, true, 10)); // 5: moving again
        counts.push(step(&mut eng, 0, false, 10)); // 6: no figure
        counts.push(step(&mut eng, 1, false, 4)); // 7: held, before the picture
        let (_, _, rgba) = render(&mut eng, 1, |eng| draw(eng, 1, false, clock));
        Some((counts, rgba))
    };
    let Some((on, picture)) = run(true) else {
        eprintln!("skip: no high-tier GPU device");
        return;
    };
    let (off, reference) = run(false).expect("the same device");
    eprintln!("ray scene builds, skipping: {on:?}");
    eprintln!("ray scene builds, every frame: {off:?}");
    if off[5].built == off[4].built {
        eprintln!("skip: no ray scene built here (no hardware ray queries)");
        return;
    }
    let built = |c: &[RaySceneBuilds], k: usize| c[k].built - c[k - 1].built;
    // Held: nothing built after its first held frames, every frame skipped.
    assert_eq!(built(&on, 2), 0, "a still scene was built again: {on:?}");
    assert_eq!(on[2].skipped - on[1].skipped, 10, "{on:?}");
    // A static piece moved: built that frame, then held again.
    assert_eq!(built(&on, 3), 1, "{on:?}");
    assert_eq!(built(&on, 4), 0, "{on:?}");
    // The figure moving: built every frame, as without the skip.
    assert_eq!(built(&on, 5), 10, "{on:?}");
    assert_eq!(built(&off, 2), 10, "{off:?}");
    // The figure gone: built once without it, then nothing.
    assert_eq!(built(&on, 6), 1, "{on:?}");
    let differ = picture
        .chunks_exact(4)
        .zip(reference.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(
        differ, 0,
        "{differ} pixels differ from the scene built every frame"
    );
}
