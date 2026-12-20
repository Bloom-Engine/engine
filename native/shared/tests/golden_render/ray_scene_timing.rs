//! The ray scene's rebuild is booked to itself (bgpu's `build_acceleration_structures_timed`),
//! and the skin cut takes the bodies past it (`renderer/pt_dyn_still.rs`).
//!
//! Skinned meshes re-enter the ray scene every frame: a compute pass skins them and their BLAS
//! are built again. Untimed, the builds' GPU time landed under completion shares on whatever timed
//! pass ended next. Here many skinned grids, posed anew each frame and
//! kept behind the camera (no raster work grows with them), are counted 64 and then 256: the
//! frame's GPU time grows, and `accel_rebuild` must take most of that growth.

#[allow(unused_imports)]
use super::*;

#[path = "static_town_rays.rs"]
mod static_town_rays;

const GRID: u64 = 0x7A11_0001;

fn cache_grid(eng: &mut EngineState) {
    let n = 40usize;
    let mut vertices = Vec::with_capacity((n + 1) * (n + 1));
    for j in 0..=n {
        for i in 0..=n {
            vertices.push(Vertex3D {
                position: [i as f32 / n as f32, j as f32 / n as f32, 0.0],
                normal: [0.0, 0.0, 1.0],
                color: [0.5, 0.5, 0.5, 1.0],
                uv: [0.0; 2],
                joints: [0.0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
    }
    let mut indices = Vec::with_capacity(n * n * 6);
    for j in 0..n as u32 {
        for i in 0..n as u32 {
            let a = j * (n as u32 + 1) + i;
            let b = a + n as u32 + 1;
            indices.extend_from_slice(&[a, a + 1, b + 1, a, b + 1, b]);
        }
    }
    assert!(eng.renderer.cache_model_if_static(
        GRID,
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
    assert!(eng.renderer.is_model_skinned(GRID));
}

/// Each row's GPU ms (means over the last frames of `frames`); None if accel_rebuild is not timed.
fn timed(
    eng: &mut EngineState,
    grids: usize,
    frames: usize,
    clock: &mut f32,
) -> Option<std::collections::HashMap<&'static str, f64>> {
    eng.profiler.set_enabled(false);
    eng.profiler.set_enabled(true);
    for _ in 0..frames {
        *clock += 1.0;
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 40.0, 255.0);
        // Looking along +z; the grids stand at z < 0, behind the camera.
        r.begin_mode_3d(0.0, 1.0, 0.0, 0.0, 1.0, 5.0, 0.0, 1.0, 0.0, 60.0, 0.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.3);
        r.set_directional_light(0.3, -1.0, 0.2, 255.0, 255.0, 255.0, 1.0);
        for g in 0..grids {
            // A pose that changes every frame, so no grid is kept as it was.
            let mut pose = [[0.0f32; 4]; 4];
            pose[0][0] = 1.0;
            pose[1][1] = 1.0;
            pose[2][2] = 1.0;
            pose[3] = [
                (g % 16) as f32 * 1.2 - 9.0,
                (*clock * 0.01 + g as f32).sin() * 0.05,
                -3.0 - (g / 16) as f32 * 1.2,
                1.0,
            ];
            r.set_joint_matrices_scaled(0x7A20_0000 + g as u64, &[pose], 1.0, [0.0; 3], 0.0, 1.0);
            r.draw_model_cached_skinned(GRID, [0.0; 3], 1.0, [1.0; 4]);
        }
        eng.end_frame();
    }
    let rows = eng.profiler.snapshot();
    if std::env::var("RAY_TIMING_ROWS").is_ok() {
        let b = bloom_shared::gpu::build_totals();
        eprintln!(
            "builds at {grids} over {frames} frames: {} meshes built, {} refitted, {} scenes",
            b.meshes_built, b.meshes_refitted, b.scenes_built
        );
    }
    if std::env::var("RAY_TIMING_ROWS").is_ok() {
        let mut shown: Vec<_> = rows
            .iter()
            .filter_map(|(l, _, g)| g.map(|g| (g, *l)))
            .collect();
        shown.sort_by(|a, b| b.0.total_cmp(&a.0));
        eprintln!("rows at {grids}: {:?}", &shown[..shown.len().min(8)]);
    }
    let rows: std::collections::HashMap<&'static str, f64> = rows
        .iter()
        .filter_map(|(label, _, gpu)| gpu.map(|gpu| (*label, gpu / 1000.0)))
        .collect();
    rows.contains_key("accel_rebuild").then_some(rows)
}

/// A measurement, run by name and alone (other goldens' engines on the same GPU land inside its
/// windows, and no share of the time stands then):
///
///     cargo test --release --test golden_render the_ray_scenes_rebuild_is_booked_to_itself \
///         -- --ignored --nocapture
#[test]
#[ignore = "a measurement: run it alone"]
fn the_ray_scenes_rebuild_is_booked_to_itself() {
    // (the ray-traced goldens share one device; timed side by side they would time each other)
    let _guard = lock_rt_goldens();
    let Some((mut eng, _)) = try_engine_rt().expect("a high-tier GPU device") else {
        eprintln!("skip: no high-tier GPU device");
        return;
    };
    // Each pass's own time: this engine's frame graph waits for the GPU after every node, so
    // nothing runs beside the builds (other engines of the process are left as they are). (With completion shares on a loaded GPU, the refit running beside the
    // depth and Hi-Z passes slowed them by 0 to 9 ms a round, and the test failed one run in two.)
    eng.profiler.set_serial_passes(Some(true));
    eng.renderer.set_shadows_enabled(false);
    cache_grid(&mut eng);
    let mut clock = 0.0;
    let Some(_) = timed(&mut eng, 64, 30, &mut clock) else {
        eprintln!(
            "skip: no ray scene rebuild timed here (no hardware ray queries or no GPU timestamps)"
        );
        return;
    };
    // Rounds of 64, 256 and 64 grids; in each, how much each row grew from 64 (before and
    // after, averaged) to 256, and accel_rebuild's share of it; the median share is judged.
    let mut shares = Vec::new();
    for _ in 0..3 {
        let few = timed(&mut eng, 64, 60, &mut clock).expect("timed");
        let many = timed(&mut eng, 256, 60, &mut clock).expect("timed");
        let back = timed(&mut eng, 64, 60, &mut clock).expect("timed");
        let mut growth: Vec<(f64, &str)> = many
            .iter()
            .map(|(label, ms)| {
                let before =
                    (few.get(label).unwrap_or(&0.0) + back.get(label).unwrap_or(&0.0)) / 2.0;
                (ms - before, *label)
            })
            .collect();
        growth.sort_by(|a, b| b.0.total_cmp(&a.0));
        let grew: f64 = growth.iter().map(|(g, _)| g.max(0.0)).sum();
        let accel_grew = growth
            .iter()
            .find_map(|(g, label)| (*label == "accel_rebuild").then_some(*g))
            .unwrap_or(0.0);
        eprintln!(
            "ray scene rebuild, 64 to 256 grids: the rows grew {grew:.2} ms, accel_rebuild \
             {accel_grew:.2}; most: {:?}",
            &growth[..growth.len().min(3)]
        );
        assert!(
            grew > 0.3,
            "256 skinned grids did not cost measurably more than 64: {grew:.2} ms"
        );
        shares.push(accel_grew / grew);
    }
    shares.sort_by(f64::total_cmp);
    // With the builds untimed, accel_rebuild took 5 % (0.57 of 12.45 ms).
    assert!(
        shares[1] > 0.7,
        "accel_rebuild took a median {:.0} % of the GPU time 192 more skinned grids added \
         (rounds {shares:.2?}): the builds' time is booked elsewhere",
        shares[1] * 100.0
    );
}

/// accel_rebuild's GPU ms with 256 skinned grids standing 2 to 24 m before a camera 250 m from
/// the origin, posed anew every frame and placed as a game places a body (the palette holds the
/// position, and the draw is given it too).
const TOWN: [f32; 3] = [-250.0, 20.0, -40.0];
const TOWN_GRIDS: usize = 256;

/// Where grid `g` of the town stands.
fn town_grid(g: usize) -> [f32; 3] {
    let ahead = 2.0 + 22.0 * g as f32 / (TOWN_GRIDS - 1) as f32;
    [
        TOWN[0] + ((g % 5) as f32 - 2.0) * 1.5,
        TOWN[1],
        TOWN[2] - ahead,
    ]
}

/// (accel_rebuild's GPU ms, bodies cut a frame), over the last frames of `frames`.
fn timed_in_town(eng: &mut EngineState, cut: f32, frames: usize, clock: &mut f32) -> (f64, f64) {
    timed_in_town_turns(eng, cut, (0.0, 0), frames, clock)
}

/// `timed_in_town` with posing in turns (`set_ray_skin_turns(from, every)`).
fn timed_in_town_turns(
    eng: &mut EngineState,
    cut: f32,
    turns: (f32, u32),
    frames: usize,
    clock: &mut f32,
) -> (f64, f64) {
    const GRIDS: usize = TOWN_GRIDS;
    eng.renderer
        .set_ray_skin_cut(cut, if cut > 0.0 { 3.0 } else { 0.0 });
    eng.renderer.set_ray_skin_turns(turns.0, turns.1);
    eng.profiler.set_enabled(false);
    eng.profiler.set_enabled(true);
    let _ = bloom_shared::renderer::take_skins_cut();
    for _ in 0..frames {
        *clock += 1.0;
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 40.0, 255.0);
        r.begin_mode_3d(
            TOWN[0],
            TOWN[1] + 1.5,
            TOWN[2],
            TOWN[0],
            TOWN[1] + 1.0,
            TOWN[2] - 10.0,
            0.0,
            1.0,
            0.0,
            60.0,
            0.0,
        );
        r.set_ambient_light(255.0, 255.0, 255.0, 0.3);
        r.set_directional_light(0.3, -1.0, 0.2, 255.0, 255.0, 255.0, 1.0);
        for g in 0..GRIDS {
            let at = town_grid(g);
            let mut pose = [[0.0f32; 4]; 4];
            pose[0][0] = 1.0;
            pose[1][1] = 1.0;
            pose[2][2] = 1.0;
            pose[3] = [0.0, (*clock * 0.01 + g as f32).sin() * 0.05, 0.0, 1.0];
            r.set_joint_matrices_scaled(0x7A30_0000 + g as u64, &[pose], 1.0, at, 0.0, 1.0);
            r.draw_model_cached_skinned(GRID, at, 1.0, [1.0; 4]);
        }
        eng.end_frame();
    }
    let rows = eng.profiler.snapshot();
    let accel = rows
        .iter()
        .find_map(|(label, _, gpu)| (*label == "accel_rebuild").then_some(*gpu))
        .flatten()
        .unwrap_or(0.0)
        / 1000.0;
    (
        accel,
        bloom_shared::renderer::take_skins_cut() as f64 / frames as f64,
    )
}

/// The ray-scene skin cut (`setRaySkinCut`) spares the bodies past it the skinning and the refit,
/// in a town far from the origin too: with 256 bodies from 2 to 24 m and the cut at 12 m, those
/// past 12 m are cut and the others are not. (The cut once took a body's palette through its model matrix, so 250 m
/// from the origin every body seemed 500 m off and all were cut, the nearest too.)
#[test]
fn the_skin_cut_spares_the_far_bodies_in_a_town_far_from_the_origin() {
    let _guard = lock_rt_goldens();
    let Some((mut eng, _)) = try_engine_rt().expect("a high-tier GPU device") else {
        eprintln!("skip: no high-tier GPU device");
        return;
    };
    eng.renderer.set_shadows_enabled(false);
    cache_grid(&mut eng);
    let mut clock = 0.0;
    if timed_in_town(&mut eng, 0.0, 30, &mut clock).0 <= 0.0 {
        eprintln!("skip: no ray scene rebuild timed here");
        return;
    }
    // Which bodies stand past 12 m from the eye (the eye 1.5 m up; a body's centre at its feet).
    let eye = [TOWN[0], TOWN[1] + 1.5, TOWN[2]];
    let far = (0..TOWN_GRIDS)
        .filter(|&g| {
            let at = town_grid(g);
            let d: f32 = (0..3).map(|k| (at[k] - eye[k]).powi(2)).sum::<f32>().sqrt();
            d > 12.0
        })
        .count() as f64;
    // No cut, the cut at 12 m, and a cut at 1 m that takes every body. The cut is judged by the
    // bodies it cuts, which do not depend on the machine's load; the times are printed.
    let (whole_ms, none) = timed_in_town(&mut eng, 0.0, 60, &mut clock);
    let (cut_ms, at12) = timed_in_town(&mut eng, 12.0, 60, &mut clock);
    let (all_ms, at1) = timed_in_town(&mut eng, 1.0, 60, &mut clock);
    eprintln!(
        "skin cut: {far} of {TOWN_GRIDS} bodies past 12 m. Cut a frame: {none:.1} without the \
         cut, {at12:.1} at 12 m, {at1:.1} at 1 m; accel_rebuild {whole_ms:.2}, {cut_ms:.2}, \
         {all_ms:.2} ms"
    );
    assert_eq!(none, 0.0, "bodies were cut without a cut");
    // (a body's first frames and its staggered full rebuild are never cut)
    assert!(
        at12 <= far && at12 > 0.8 * far,
        "the cut at 12 m took {at12:.1} bodies a frame; {far} stand past it (the near ones must \
         stay, the far ones go)"
    );
    assert!(
        at1 > 0.8 * TOWN_GRIDS as f64,
        "the cut at 1 m took only {at1:.1} of {TOWN_GRIDS} bodies a frame"
    );
}

/// Posing in turns (`setRaySkinTurns`): with turns from 12 m one frame in three, the bodies past
/// 12 m are held two frames in three, the nearer ones posed every frame.
#[test]
fn turns_pose_the_bodies_past_their_distance_one_frame_in_three() {
    let _guard = lock_rt_goldens();
    let Some((mut eng, _)) = try_engine_rt().expect("a high-tier GPU device") else {
        eprintln!("skip: no high-tier GPU device");
        return;
    };
    eng.renderer.set_shadows_enabled(false);
    cache_grid(&mut eng);
    let mut clock = 0.0;
    if timed_in_town(&mut eng, 0.0, 30, &mut clock).0 <= 0.0 {
        eprintln!("skip: no ray scene rebuild timed here");
        return;
    }
    let eye = [TOWN[0], TOWN[1] + 1.5, TOWN[2]];
    let far = (0..TOWN_GRIDS)
        .filter(|&g| {
            let at = town_grid(g);
            let d: f32 = (0..3).map(|k| (at[k] - eye[k]).powi(2)).sum::<f32>().sqrt();
            d > 12.0
        })
        .count() as f64;
    let mut pairs = Vec::new();
    for _ in 0..2 {
        let whole = timed_in_town_turns(&mut eng, 0.0, (0.0, 0), 60, &mut clock);
        let turns = timed_in_town_turns(&mut eng, 0.0, (12.0, 3), 60, &mut clock);
        pairs.push((whole, turns));
    }
    eprintln!(
        "skin turns: {far} of {TOWN_GRIDS} bodies past 12 m; (accel_rebuild ms, held a frame) \
         without / with turns: {pairs:?}"
    );
    for ((_, none), (_, held)) in &pairs {
        assert!(*none < 0.5, "held without turns: {none}");
        let want = far * 2.0 / 3.0;
        assert!(
            (held - want).abs() <= far * 0.05 + 1.0,
            "held {held:.1} a frame, want about {want:.1} (two thirds of {far})"
        );
    }
}
