//! A skinned mesh that did not move keeps its ray-scene geometry (`pt_dyn_still.rs`), and the
//! picture traced through it is the one traced without keeping: one square on two joints,
//! path-traced (realtime) on a device with hardware ray queries, held still for four frames and
//! then moved by a joint for two, once keeping and once not, with the skin pool off and on.

use crate::engine::EngineState;
use crate::gpu;
use crate::models::{MaterialAlphaMode, MeshData};
use crate::renderer::{Renderer, Vertex3D};

const HANDLE: u64 = 0x5717_1000;
const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn engine() -> Option<EngineState> {
    let what = "pt_dyn_still_tests.rs";
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::all(),
        ..crate::gpu_env::descriptor()
    });
    let adapter = crate::test_device::found(
        &format!("{what}: no adapter"),
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    if !adapter
        .features()
        .contains(gpu::Features::EXPERIMENTAL_RAY_QUERY)
    {
        crate::test_device::proved_nothing(&format!("{what}: no hardware ray queries"));
        return None;
    }
    let (device, queue) = crate::test_device::found(
        &format!("{what}: no device"),
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            label: Some("pt_dyn_still_test"),
            required_features: gpu::Features::EXPERIMENTAL_RAY_QUERY,
            required_limits: adapter.limits(),
            experimental_features: unsafe { gpu::ExperimentalFeatures::enabled() },
            ..Default::default()
        }))
        .ok(),
    )?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, 64, 64));
    if !eng.renderer.hw_rt_enabled {
        crate::test_device::proved_nothing(&format!("{what}: the renderer took no ray queries"));
        return None;
    }
    eng.renderer.set_path_tracing(2);
    eng.renderer.set_path_tracing_seed(7);
    Some(eng)
}

/// A square of half size 1 facing the camera, every vertex on joint 1.
fn cache_square(eng: &mut EngineState) {
    cache_square_with(eng, None, Default::default(), None);
}

/// As `cache_square`, with a second UV set and a layered material.
fn cache_square_with(
    eng: &mut EngineState,
    secondary_tex_coords: Option<Vec<[f32; 2]>>,
    layered_pbr: crate::models::MaterialLayeredPbr,
    fabric: Option<crate::models::MaterialFabric>,
) {
    cache_square_as(eng, HANDLE, secondary_tex_coords, layered_pbr, fabric);
}

/// As `cache_square_with`, under model handle `handle`.
fn cache_square_as(
    eng: &mut EngineState,
    handle: u64,
    secondary_tex_coords: Option<Vec<[f32; 2]>>,
    layered_pbr: crate::models::MaterialLayeredPbr,
    fabric: Option<crate::models::MaterialFabric>,
) {
    let vertex = |x: f32, y: f32| Vertex3D {
        position: [x, y, 0.0],
        normal: [0.0, 0.0, 1.0],
        color: [1.0; 4],
        uv: [0.0; 2],
        joints: [1.0, 0.0, 0.0, 0.0],
        weights: [1.0, 0.0, 0.0, 0.0],
        tangent: [1.0, 0.0, 0.0, 1.0],
    };
    assert!(eng.renderer.cache_model_if_static(
        handle,
        &[MeshData {
            material_name: None,
            vertices: vec![
                vertex(-1.0, -1.0),
                vertex(1.0, -1.0),
                vertex(1.0, 1.0),
                vertex(-1.0, 1.0),
            ]
            .into(),
            secondary_tex_coords,
            fabric,
            indices: vec![0, 1, 2, 0, 2, 3],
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
            layered_pbr,
            texture_params: Default::default(),
            morph: None,
        }]
    ));
    assert!(eng.renderer.is_model_skinned(handle));
}

/// One frame with joint 1 moved `x` to the side; what it kept and the picture.
fn frame(eng: &mut EngineState, x: f32) -> (bool, Vec<u8>) {
    frame_at(eng, x, 0.0)
}

/// As `frame`, with the model drawn `at` to the side.
fn frame_at(eng: &mut EngineState, x: f32, at: f32) -> (bool, Vec<u8>) {
    frame_of(eng, HANDLE, x, at)
}

/// As `frame_at`, drawing model `handle`.
fn frame_of(eng: &mut EngineState, handle: u64, x: f32, at: f32) -> (bool, Vec<u8>) {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.set_clear_color(40.0, 40.0, 40.0, 255.0);
    r.begin_mode_3d(0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    r.add_directional_light(0.0, 0.0, -1.0, 1.0, 1.0, 1.0, 3.0);
    let mut moved = IDENTITY;
    moved[3] = [x, 0.0, 0.0, 1.0];
    // Placed as a game places a body: the palette holds the position (the skin places weighted
    // vertices by it alone), and the draw is given the same.
    r.set_joint_matrices_scaled(0x5717, &[IDENTITY, moved], 1.0, [at, 0.0, 0.0], 0.0, 1.0);
    r.draw_model_cached_skinned(handle, [at, 0.0, 0.0], 1.0, [0.9, 0.5, 0.2, 1.0]);
    r.screenshot_requested = true;
    eng.end_frame();
    let kept = eng
        .renderer
        .pt_dyn_still
        .kept
        .first()
        .copied()
        .unwrap_or(false);
    let (_, _, picture) = eng
        .renderer
        .screenshot_data
        .take()
        .expect("a headless picture");
    (kept, picture)
}

/// Four frames still, then two with the joint moved.
const MOVES: [f32; 6] = [0.0, 0.0, 0.0, 0.0, 0.8, 0.8];

/// The frames, and why each decision went as it did.
type Run = (Vec<(bool, Vec<u8>)>, Vec<&'static str>);

fn run(pool: bool, keeping: bool) -> Option<Run> {
    let mut eng = engine()?;
    eng.renderer.set_ray_scene_skin_pool(pool);
    eng.renderer.pt_dyn_still.off = !keeping;
    cache_square(&mut eng);
    let frames = MOVES.iter().map(|&x| frame(&mut eng, x)).collect();
    Some((frames, std::mem::take(&mut eng.renderer.pt_dyn_still.why)))
}

/// Pixels that differ by more than a few levels in any channel.
fn differing(a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(), b.len());
    a.chunks_exact(4)
        .zip(b.chunks_exact(4))
        .filter(|(p, q)| p.iter().zip(q.iter()).any(|(x, y)| x.abs_diff(*y) > 4))
        .count()
}

fn check(pool: bool) {
    let (Some((keeping, why)), Some((not, _))) = (run(pool, true), run(pool, false)) else {
        return;
    };
    let label = if pool { "pool on" } else { "pool off" };
    let kept: Vec<bool> = keeping.iter().map(|f| f.0).collect();
    eprintln!("{label}: kept by frame {kept:?}");
    // Without keeping, nothing is kept.
    assert!(not.iter().all(|f| !f.0), "{label}: kept with keeping off");
    // The first frame of the window is skinned, and so is the frame the joint moved.
    assert!(!kept[0], "{label}: the first frame was kept");
    assert!(!kept[4], "{label}: the frame a joint moved was kept");
    // A still window is kept once its geometry has settled in the megabuffer.
    assert!(
        kept[1..4].iter().any(|&k| k),
        "{label}: a still window was never kept (why, by decision: {why:?})"
    );
    // The joint did move the square in the traced picture.
    let pixels = keeping[0].1.len() / 4;
    assert!(
        differing(&keeping[3].1, &keeping[4].1) > pixels / 200,
        "{label}: the moved joint did not move the square"
    );
    // And every frame traces what it traces without keeping.
    for (n, (a, b)) in keeping.iter().zip(not.iter()).enumerate() {
        let off = differing(&a.1, &b.1);
        assert!(
            off <= pixels / 1000,
            "{label}: frame {n} differs from the frame traced without keeping in {off} pixels"
        );
    }
}

#[test]
fn a_still_skinned_mesh_keeps_its_ray_geometry_and_traces_the_same() {
    check(false);
}

#[test]
fn a_still_skinned_mesh_in_the_skin_pool_keeps_its_ray_geometry_and_traces_the_same() {
    check(true);
}

/// A pool window not drawn for longer than the idle limit lets its BLAS go; drawn again, it is
/// skinned and built afresh (not kept) and traces what it traces when its BLAS was never dropped.
/// The square is drawn twice, then for four frames only a second square (a skinned draw keeps the
/// pool running) while the first's window waits, then the first again. Limit 2 drops the BLAS;
/// limit 0 never does. The ray scene is traced by SSGI, not the path tracer: the pool is not used
/// while the path tracer's static geometry shares the megabuffers (`build_static_pt_geometry`).
fn idle_run(limit: u32) -> Option<(Option<bool>, bool, Option<bool>, Vec<u8>, String)> {
    const OTHER: u64 = HANDLE + 1;
    let mut eng = engine()?;
    eng.renderer.set_path_tracing(0);
    eng.renderer.set_ssgi_enabled(true);
    eng.renderer.set_ray_scene_skin_pool(true);
    eng.renderer.set_ray_scene_skin_pool_idle_frames(limit);
    cache_square(&mut eng);
    cache_square_as(&mut eng, OTHER, None, Default::default(), None);
    for _ in 0..2 {
        frame(&mut eng, 0.0);
    }
    let mut seen = format!(
        "drawn: windows {}, pool {}",
        eng.renderer.ray_scene_skinned_meshes(),
        eng.renderer.pt_dyn_pool.describe()
    );
    for n in 0..4 {
        frame_of(&mut eng, OTHER, 0.0, 3.0);
        seen += &format!(
            "\nwaiting {n}: windows {}, pool {}",
            eng.renderer.ray_scene_skinned_meshes(),
            eng.renderer.pt_dyn_pool.describe()
        );
    }
    let waited = eng.renderer.pt_dyn_pool.holds_blas(HANDLE);
    let (kept, picture) = frame(&mut eng, 0.0);
    let after = eng.renderer.pt_dyn_pool.holds_blas(HANDLE);
    Some((waited, kept, after, picture, seen))
}

#[test]
fn an_idle_pool_window_drops_its_blas_and_traces_the_same_when_drawn_again() {
    let (Some(dropping), Some(holding)) = (idle_run(2), idle_run(0)) else {
        return;
    };
    assert_eq!(
        holding.0,
        Some(true),
        "limit 0: the waiting window held its BLAS\n{}",
        holding.4
    );
    assert_eq!(
        dropping.0,
        Some(false),
        "limit 2: the waiting window let its BLAS go\n{}",
        dropping.4
    );
    assert!(
        !dropping.1,
        "a window drawn again after its BLAS went was kept, not skinned"
    );
    assert_eq!(dropping.2, Some(true), "drawn again, the window has a BLAS");
    let pixels = dropping.3.len() / 4;
    let off = differing(&dropping.3, &holding.3);
    assert!(
        off <= pixels / 1000,
        "drawn again after the drop, the square traces differently in {off} pixels"
    );
}

/// Past the ray-scene cut a skinned mesh keeps its last pose and moves with its body: the square,
/// 6 m from the camera with the cut at 1 m, drawn three frames in place and two moved 0.8 m (its
/// palette and its model matrix both). With the cut it is kept on the moved frames, its instance
/// moved 0.8 m, once, not by each of the two; without,
/// skinned again. The picture is the same either way (only where it is moved, not its pose,
/// changed). In realtime path tracing the first hit is the raster's, so the picture checks that
/// nothing went wrong rather than the moved geometry itself; the instance transform checks that.
#[test]
fn a_skinned_mesh_past_the_cut_keeps_its_pose_and_moves_with_its_body() {
    const AT: [f32; 5] = [0.0, 0.0, 0.0, 0.8, 0.8];
    let run = |cut: f32| -> Option<Vec<(bool, [f32; 12], Vec<u8>)>> {
        let mut eng = engine()?;
        eng.renderer.set_ray_skin_cut(cut, 0.0);
        cache_square(&mut eng);
        Some(
            AT.iter()
                .map(|&at| {
                    let (kept, picture) = frame_at(&mut eng, 0.0, at);
                    (kept, eng.renderer.pt_dyn_still.transform(0), picture)
                })
                .collect(),
        )
    };
    let (Some(cut), Some(not)) = (run(1.0), run(0.0)) else {
        return;
    };
    eprintln!(
        "cut: kept {:?}",
        cut.iter().map(|f| f.0).collect::<Vec<_>>()
    );
    assert!(!cut[0].0, "the first frame was kept");
    assert!(
        cut[3].0 && cut[4].0,
        "the moved square past the cut was not kept"
    );
    assert!(!not[3].0, "the moved square was kept without the cut");
    for f in &cut[3..] {
        assert!(
            (f.1[3] - 0.8).abs() < 1e-4,
            "instance not moved with the body: {:?}",
            f.1
        );
    }
    let pixels = cut[0].2.len() / 4;
    for (n, (a, b)) in cut.iter().zip(not.iter()).enumerate() {
        let off = differing(&a.2, &b.2);
        assert!(
            off <= pixels / 1000,
            "frame {n} differs from the uncut one in {off} pixels"
        );
    }
}

/// In turns (`set_ray_skin_turns`), a skinned mesh past the turns' distance whose pose changes
/// every frame is posed one frame in three and held on the other two; without turns, posed every
/// frame. The square is 6 m off, the turns from 1 m.
#[test]
fn a_skinned_mesh_past_the_turns_is_posed_one_frame_in_every() {
    let run = |every: u32| -> Option<Vec<bool>> {
        let mut eng = engine()?;
        eng.renderer.set_ray_skin_turns(1.0, every);
        cache_square(&mut eng);
        Some(
            (0..13)
                .map(|n| frame_at(&mut eng, 0.1 * n as f32, 0.0).0)
                .collect(),
        )
    };
    let (Some(turns), Some(not)) = (run(3), run(0)) else {
        return;
    };
    eprintln!("turns: kept {turns:?}");
    assert!(!turns[0], "the first frame was kept");
    assert!(not.iter().all(|&k| !k), "kept without turns: {not:?}");
    // After the first, every window of three frames holds one turn and two held frames.
    for (n, three) in turns[1..].chunks(3).enumerate() {
        let posed = three.iter().filter(|&&k| !k).count();
        assert_eq!(
            posed,
            1,
            "frames {}..{}: posed {posed} times: {turns:?}",
            1 + 3 * n,
            4 + 3 * n
        );
    }
}

#[test]
fn turns_take_neighbouring_frames_and_every_window_its_turn() {
    for every in [2u32, 3, 4] {
        for turn in 0..8usize {
            let posed = (0..every * 5)
                .filter(|&f| super::is_turn(f, turn, every))
                .count();
            assert_eq!(posed, 5, "window {turn}, one in {every}");
        }
        // Neighbours differ in frame.
        assert!(
            (0..every).all(|f| !(super::is_turn(f, 0, every) && super::is_turn(f, 1, every))),
            "windows 0 and 1 share a turn, one in {every}"
        );
    }
    assert!(
        (0..10).all(|f| super::is_turn(f, 3, 1)),
        "every 1 is every frame"
    );
}

/// Cloth with a fabric carries a second UV set the ray scene never reads: the pool keeps its
/// window. A layered material may read it, and there the pool still steps aside.
#[test]
fn a_second_uv_set_takes_the_pool_away_only_from_a_layered_material() {
    let windows = |uv1: bool, layered: bool| -> Option<usize> {
        let mut eng = engine()?;
        eng.renderer.set_path_tracing(0);
        eng.renderer.set_ssgi_enabled(true);
        eng.renderer.pt_texture_arrays_enabled = true;
        eng.renderer.set_ray_scene_skin_pool(true);
        let material = if layered {
            crate::models::MaterialLayeredPbr {
                clearcoat_authored: true,
                clearcoat_factor: 1.0,
                ..Default::default()
            }
        } else {
            Default::default()
        };
        assert_eq!(material.is_active(), layered);
        cache_square_with(&mut eng, uv1.then(|| vec![[0.0; 2]; 4]), material, None);
        for _ in 0..3 {
            frame(&mut eng, 0.0);
        }
        Some(eng.renderer.pt_dyn_pool.wins.len())
    };
    let Some(plain) = windows(false, false) else {
        return;
    };
    assert_eq!(
        plain, 1,
        "the pool holds no window for a plain skinned mesh"
    );
    assert_eq!(windows(true, false), Some(1), "a second UV set alone");
    assert_eq!(windows(true, true), Some(0), "a layered material with one");
}

/// A garment drawn with a registered fabric (fabric_layer.rs) is such a mesh: it is drawn with
/// the fabric's variant and the pool keeps its window, so the characters beside it keep theirs.
#[test]
fn a_garment_with_a_registered_fabric_keeps_the_pool() {
    use crate::renderer::fabric_layer::{FabricDesc, FabricMaps};
    let Some(mut eng) = engine() else {
        return;
    };
    eng.renderer.set_path_tracing(0);
    eng.renderer.set_ssgi_enabled(true);
    eng.renderer.pt_texture_arrays_enabled = true;
    eng.renderer.set_ray_scene_skin_pool(true);
    let map = [128u8, 128, 255, 255].repeat(16);
    eng.renderer
        .register_fabric(
            "a_wool_tabby",
            &FabricDesc {
                tile_m: 0.04,
                yarns: [28, 52],
                weave_repeat: [2, 2],
                range: [1.0; 3],
                sheen: [0.5; 3],
                sheen_roughness: 0.55,
                sheen_fit: None,
            },
            &FabricMaps {
                size: 4,
                colour: &map,
                packed: &map,
                normal: &map,
            },
        )
        .expect("registers");
    cache_square_with(
        &mut eng,
        Some(vec![[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]),
        Default::default(),
        Some(crate::models::MaterialFabric::new("a_wool_tabby", 0.04)),
    );
    for _ in 0..3 {
        frame(&mut eng, 0.0);
    }
    let meshes = eng.renderer.model_gpu_cache[&HANDLE].as_ref().unwrap();
    assert!(meshes[0]
        .fabric
        .as_ref()
        .is_some_and(|f| f.drawn().is_some()));
    assert_eq!(eng.renderer.pt_dyn_pool.wins.len(), 1);
}

/// Each BLAS build of a skinned mesh is booked to its reason (`ray_build_log.rs`): a window's first
/// BLAS (new), one built again after the window was idle past the limit (idle), one for a draw
/// more than a metre from where its window was last drawn (moved), and the periodic rebuild of a
/// refitted BLAS after `DYN_BLAS_REBUILD_INTERVAL` refits (rebuild), not before.
#[test]
fn the_build_log_names_why_each_blas_was_built() {
    use crate::renderer::RayBuildWhy as Why;
    const OTHER: u64 = HANDLE + 1;
    let Some(mut eng) = engine() else {
        return;
    };
    eng.renderer.set_path_tracing(0);
    eng.renderer.set_ssgi_enabled(true);
    eng.renderer.set_ray_scene_skin_pool(true);
    eng.renderer.set_ray_scene_skin_pool_idle_frames(2);
    eng.renderer.set_ray_build_log(true);
    cache_square(&mut eng);
    cache_square_as(&mut eng, OTHER, None, Default::default(), None);
    let count = |eng: &EngineState, why: Why| {
        eng.renderer
            .ray_build_counts()
            .iter()
            .find(|(w, _)| *w == why)
            .map_or(0, |(_, n)| *n)
    };
    let dynamic = |eng: &EngineState| -> u64 {
        eng.renderer
            .ray_build_counts()
            .iter()
            .filter(|(w, _)| *w != Why::Static)
            .map(|(_, n)| *n)
            .sum()
    };
    for _ in 0..2 {
        frame(&mut eng, 0.0);
    }
    assert_eq!(
        count(&eng, Why::New),
        1,
        "{:?}",
        eng.renderer.ray_build_counts()
    );
    for _ in 0..4 {
        frame_of(&mut eng, OTHER, 0.0, 3.0);
    }
    assert_eq!(
        count(&eng, Why::New),
        2,
        "{:?}",
        eng.renderer.ray_build_counts()
    );
    frame(&mut eng, 0.0);
    assert_eq!(
        count(&eng, Why::Idle),
        1,
        "{:?}",
        eng.renderer.ray_build_counts()
    );
    frame_at(&mut eng, 0.0, 3.0);
    assert_eq!(
        count(&eng, Why::Moved),
        1,
        "{:?}",
        eng.renderer.ray_build_counts()
    );
    // Posed anew every frame where it stands: refitted, and rebuilt once its refits reach the
    // interval (counted from its build, staggered by window).
    let before = dynamic(&eng);
    for f in 0..crate::renderer::pt_dynamic_skin::DYN_BLAS_REBUILD_INTERVAL + 20 {
        frame_at(&mut eng, 0.01 * (f % 7) as f32 + 0.01, 3.0);
    }
    if crate::renderer::pt_dynamic_skin::DYN_BLAS_REFIT {
        assert_eq!(
            count(&eng, Why::Rebuild),
            1,
            "{:?}",
            eng.renderer.ray_build_counts()
        );
        assert_eq!(
            dynamic(&eng) - before,
            1,
            "{:?}",
            eng.renderer.ray_build_counts()
        );
    }
}
