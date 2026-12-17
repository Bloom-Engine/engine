//! The ray scene's rebuild is booked to itself (`renderer/gpu_time_mark.rs`).
//!
//! Skinned meshes re-enter the ray scene every frame: a compute pass skins them and their BLAS
//! are built again. The builds carry no timestamps, so under completion shares their GPU time used
//! to land on whatever timed pass ended next. Here many skinned grids, posed anew each frame and
//! kept behind the camera (no raster work grows with them), are counted 64 and then 256: the
//! frame's GPU time grows, and `accel_rebuild` must take most of that growth.

#[allow(unused_imports)]
use super::*;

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

/// (accel_rebuild's GPU ms, the frame's GPU ms), means over the last frames of `frames`.
fn timed(
    eng: &mut EngineState,
    grids: usize,
    frames: usize,
    clock: &mut f32,
) -> Option<(f64, f64)> {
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
    let accel = rows
        .iter()
        .find_map(|(label, _, gpu)| (*label == "accel_rebuild").then_some(*gpu))??;
    let frame: f64 = rows.iter().filter_map(|(_, _, gpu)| *gpu).sum();
    Some((accel / 1000.0, frame / 1000.0))
}

#[test]
fn the_ray_scenes_rebuild_is_booked_to_itself() {
    let Some((mut eng, _)) = try_engine_rt().expect("a high-tier GPU device") else {
        eprintln!("skip: no high-tier GPU device");
        return;
    };
    eng.renderer.set_shadows_enabled(false);
    cache_grid(&mut eng);
    let mut clock = 0.0;
    let Some(_) = timed(&mut eng, 64, 30, &mut clock) else {
        eprintln!(
            "skip: no ray scene rebuild timed here (no hardware ray queries or no GPU timestamps)"
        );
        return;
    };
    let (few_accel, few_frame) = timed(&mut eng, 64, 90, &mut clock).expect("timed");
    let (many_accel, many_frame) = timed(&mut eng, 256, 90, &mut clock).expect("timed");
    let (back_accel, back_frame) = timed(&mut eng, 64, 90, &mut clock).expect("timed");
    let (few_accel, few_frame) = (
        (few_accel + back_accel) / 2.0,
        (few_frame + back_frame) / 2.0,
    );
    let grew = many_frame - few_frame;
    let accel_grew = many_accel - few_accel;
    eprintln!(
        "ray scene rebuild: 64 grids {few_accel:.2} ms of a {few_frame:.2} ms GPU frame, 256 grids \
         {many_accel:.2} of {many_frame:.2}: the frame grew {grew:.2} ms, accel_rebuild {accel_grew:.2}"
    );
    assert!(
        grew > 0.3,
        "256 skinned grids did not cost measurably more than 64: {grew:.2} ms"
    );
    assert!(
        accel_grew > 0.7 * grew,
        "of {grew:.2} ms more GPU time, accel_rebuild took only {accel_grew:.2}: the builds' time \
         is booked elsewhere"
    );
}
