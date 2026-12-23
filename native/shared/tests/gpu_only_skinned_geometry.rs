//! `setModelSkinnedCpuGeometry(false)`: a skinned, morphed figure with a detail level that keeps
//! nothing on the CPU loads, measures and draws as one that does.
#![cfg(feature = "models3d")]

use bloom_shared::app_services::memory_figures::{cpu_geometry_bytes, skinned_cpu_geometry_bytes};
use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{
    set_cpu_geometry_kept, set_skinned_cpu_geometry_kept, skinned_cpu_geometry_kept,
};
use bloom_shared::renderer::{Renderer, IDENTITY_MAT4};
use serde_json::json;
use std::io::Write;
use std::sync::Arc;

const SIZE: u32 = 192;
/// Quads along a side of the figure's sheet; the detail level has a quarter of them.
const CELLS: usize = 24;
const VERTICES: usize = (CELLS + 1) * (CELLS + 1);
const FINE: usize = CELLS * CELLS * 6;
const COARSE: usize = FINE / 4;
/// The pose's key.
const KEY: u64 = 0x5C1;
/// The switch is the process's: one test at a time sets it. A test holds this from before its first device
/// to its end (`one`): on WARP its first device takes the turn to use WARP, which the test's thread gives
/// back only when it ends (bgpu's `test_device::warp_turn`), so a test that let go of the switch between
/// two devices would wait for ever for the test that then took it and waits for the turn.
static SWITCH: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn one() -> std::sync::MutexGuard<'static, ()> {
    SWITCH.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Case {
    /// Bounced light from rays the GPU traces, which hit the figure too.
    rays: bool,
    /// The ray scene's windows kept from frame to frame.
    pool: bool,
    level: i32,
    morph: f32,
    /// A skin profile for the figure's material: before the load, or after it.
    profile: Option<When>,
    /// The size everything is drawn at: 1 is a figure of 2 m.
    size: f32,
    /// `set_skin_lod_first`.
    first: u32,
    cpu_morphs: bool,
    /// The figure has a part that hangs on no joint, too.
    rigid: bool,
}

/// What stays on the CPU: `setModelSkinnedCpuGeometry` and `setModelCpuGeometry`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Keep {
    skinned: bool,
    rigid: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum When {
    BeforeLoad,
    AfterLoad,
}

/// Past the test harness, which shows what a passing test prints only with `--nocapture`: a log says
/// which cases ran, and which did not.
fn say(line: std::fmt::Arguments) {
    let _ = writeln!(std::io::stderr(), "gpu_only_skinned_geometry: {line}");
}

/// An engine, or what the machine lacks for it.
fn try_engine(rays: bool) -> Result<EngineState, &'static str> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .map_err(|_| "no GPU adapter")?;
    let (required_features, experimental_features) = if rays {
        (gpu::Features::EXPERIMENTAL_RAY_QUERY, unsafe {
            gpu::ExperimentalFeatures::enabled()
        })
    } else {
        (gpu::Features::empty(), Default::default())
    };
    if !adapter.features().contains(required_features) {
        return Err("no ray queries");
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_features,
        required_limits: adapter.limits(),
        experimental_features,
        ..Default::default()
    }))
    .map_err(|_| "no GPU device")?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, SIZE, SIZE));
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    eng.renderer.set_taa_enabled(false);
    eng.renderer.set_render_scale(1.0);
    eng.renderer.set_shadows_enabled(true);
    eng.renderer.set_ssgi_enabled(rays);
    assert_eq!(eng.renderer.hw_rt_enabled, rays);
    Ok(eng)
}

/// A sheet of 2 x 2 m that hangs on two joints, with a target that pushes a dome out of its middle,
/// and the same sheet with fewer triangles as its detail level. `rigid`: a smaller sheet beside it that
/// hangs on no joint.
fn figure_glb(rigid: bool) -> Vec<u8> {
    let side = CELLS + 1;
    let (mut positions, mut normals, mut colors) = (Vec::new(), Vec::new(), Vec::new());
    let (mut joints, mut weights, mut deltas) = (Vec::<u16>::new(), Vec::new(), Vec::new());
    for row in 0..side {
        for column in 0..side {
            let (s, t) = (column as f32 / CELLS as f32, row as f32 / CELLS as f32);
            let (x, y) = (s * 2.0 - 1.0, t * 2.0);
            // (bumps: the light grazes their far sides, where a skin profile carries it around)
            positions.extend([x, y, (x * 5.0).sin() * 0.15 + (y * 4.0).sin() * 0.15]);
            let slope = [-(x * 5.0).cos() * 0.75, -(y * 4.0).cos() * 0.6, 1.0f32];
            let length = slope.iter().map(|v| v * v).sum::<f32>().sqrt();
            normals.extend(slope.map(|v| v / length));
            colors.extend([0.3 + 0.6 * s, 0.3 + 0.6 * t, 0.4, 1.0]);
            joints.extend([0, 1, 0, 0]);
            weights.extend([1.0 - t, t, 0.0, 0.0]);
            let dome = (1.0 - x * x - (y - 1.0) * (y - 1.0)).max(0.0);
            deltas.extend([0.0, 0.0, 0.6 * dome]);
        }
    }
    let grid = |step: usize| {
        let mut indices = Vec::<u32>::new();
        for row in (0..CELLS).step_by(step) {
            for column in (0..CELLS).step_by(step) {
                let a = (row * side + column) as u32;
                let (b, up) = (a + step as u32, (step * side) as u32);
                indices.extend([a, b, b + up, a, b + up, a + up]);
            }
        }
        indices
    };
    let (fine, coarse) = (grid(1), grid(2));
    assert_eq!((fine.len(), coarse.len()), (FINE, COARSE));

    let mut binary = Vec::<u8>::new();
    let (mut views, mut accessors) = (Vec::new(), Vec::new());
    let mut add = |bytes: &[u8], component: u32, count: usize, kind: &str| {
        views.push(json!({"buffer":0,"byteOffset":binary.len(),"byteLength":bytes.len()}));
        binary.extend(bytes);
        accessors.push(
            json!({"bufferView":views.len() - 1,"componentType":component,
            "count":count,"type":kind}),
        );
    };
    add(bytemuck::cast_slice(&positions), 5126, VERTICES, "VEC3");
    add(bytemuck::cast_slice(&normals), 5126, VERTICES, "VEC3");
    add(bytemuck::cast_slice(&colors), 5126, VERTICES, "VEC4");
    add(bytemuck::cast_slice(&joints), 5123, VERTICES, "VEC4");
    add(bytemuck::cast_slice(&weights), 5126, VERTICES, "VEC4");
    add(bytemuck::cast_slice(&deltas), 5126, VERTICES, "VEC3");
    add(bytemuck::cast_slice(&fine), 5125, FINE, "SCALAR");
    add(bytemuck::cast_slice(&coarse), 5125, COARSE, "SCALAR");
    accessors[0]["min"] = json!([-1.0, 0.0, -0.3]);
    accessors[0]["max"] = json!([1.0, 2.0, 0.3]);
    accessors[5]["min"] = json!([0.0, 0.0, 0.0]);
    accessors[5]["max"] = json!([0.0, 0.0, 0.6]);
    let mesh = |indices: u32| {
        json!({"extras":{"targetNames":["dome"]},"primitives":[{"material":0,"indices":indices,
            "attributes":{"POSITION":0,"NORMAL":1,"COLOR_0":2,"JOINTS_0":3,"WEIGHTS_0":4},
            "targets":[{"POSITION":5}]}]})
    };
    let mut document = json!({
        "asset":{"version":"2.0"}, "scene":0, "scenes":[{"nodes":[0]}],
        "nodes":[
            {"children":[1,2,3],"extras":{"skin_lod":[{"mesh":1,"from_m":5,"picture_px":100,
                "vfov_deg":90,"triangles":COARSE / 3,"replaces":[[0,0]]}]}},
            {"mesh":0,"skin":0}, {"mesh":1,"skin":0}, {"children":[4]}, {}
        ],
        "skins":[{"joints":[3,4]}],
        "materials":[{"name":"figure_skin","doubleSided":true,
            "pbrMetallicRoughness":{"metallicFactor":0.0,"roughnessFactor":0.3}}],
        "meshes":[mesh(6), mesh(7)],
        "buffers":[{"byteLength":binary.len()}],
        "bufferViews":views, "accessors":accessors
    });
    if rigid {
        document["meshes"]
            .as_array_mut()
            .unwrap()
            .push(json!({"primitives":[{"material":0,"indices":7,
            "attributes":{"POSITION":0,"NORMAL":1,"COLOR_0":2}}]}));
        let nodes = document["nodes"].as_array_mut().unwrap();
        nodes.push(json!({"mesh":2,"translation":[-1.3,0.2,0.5],"scale":[0.5,0.5,0.5]}));
        nodes[0]["children"].as_array_mut().unwrap().push(json!(5));
    }
    let mut document = document.to_string().into_bytes();
    while document.len() % 4 != 0 {
        document.push(b' ');
    }
    let mut out = b"glTF".to_vec();
    for word in [2, 28 + document.len() + binary.len(), document.len()] {
        out.extend((word as u32).to_le_bytes());
    }
    out.extend(b"JSON");
    out.extend(&document);
    out.extend((binary.len() as u32).to_le_bytes());
    out.extend(b"BIN\0");
    out.extend(&binary);
    out
}

struct Shown {
    bounds: ([f32; 3], [f32; 3]),
    /// Of the models, of those the skinned meshes, and of the renderer's cache.
    held: (u64, u64, u64),
    in_rays: usize,
    picture: Vec<u8>,
}

/// `loadModelAsync`, and the frames until the model is in.
fn load_async(eng: &mut EngineState, glb: &[u8]) -> f64 {
    let name = format!("bloom-gpu-only-skinned-{}.glb", std::process::id());
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, glb).unwrap();
    let handle = eng
        .async_models
        .request(&path, &mut eng.models, &mut eng.renderer);
    let started = std::time::Instant::now();
    while handle != 0.0
        && !eng.async_models.is_ready(&eng.models, handle)
        && started.elapsed().as_secs() < 30
    {
        eng.begin_frame();
        eng.end_frame();
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let _ = std::fs::remove_file(&path);
    handle
}

/// The figure with its skinned geometry kept or not, loaded by `loadModel`.
fn show(kept: bool, case: Case) -> Result<Shown, &'static str> {
    let keep = Keep {
        skinned: kept,
        rigid: true,
    };
    show_loaded(keep, false, case)
}

/// The figure, posed and morphed, in front of a white wall and on a white floor. The test holds `one`.
fn show_loaded(keep: Keep, in_frames: bool, case: Case) -> Result<Shown, &'static str> {
    let mut eng = try_engine(case.rays)?;
    let profile = |eng: &mut EngineState, when| {
        if case.profile == Some(when) {
            let widths = [0.9, 0.4, 0.2];
            assert!(eng.renderer.set_skin_material_profile("_skin", widths));
        }
    };
    eng.renderer.set_ray_scene_skin_pool(case.pool);
    eng.renderer.set_skin_lod_first(case.first);
    if case.cpu_morphs {
        assert!(!eng.renderer.set_morph_cpu_fallback(true));
    }
    profile(&mut eng, When::BeforeLoad);
    set_skinned_cpu_geometry_kept(keep.skinned);
    set_cpu_geometry_kept(keep.rigid);
    let glb = figure_glb(case.rigid);
    let handle = if in_frames {
        load_async(&mut eng, &glb)
    } else {
        eng.models.load_model_with_textures(&glb, &mut eng.renderer)
    };
    set_skinned_cpu_geometry_kept(true);
    set_cpu_geometry_kept(true);
    assert_ne!(handle, 0.0, "the model did not load");
    let model = eng.models.get(handle).expect("the model comes in");
    assert_eq!(model.meshes.len(), 2 + usize::from(case.rigid));
    assert_eq!(model.skin_lod.thresholds.len(), 1);
    for (mesh, indices) in model.meshes.iter().zip([FINE, COARSE]) {
        assert_eq!(
            (mesh.vertices.len(), mesh.index_count()),
            (VERTICES, indices)
        );
        assert_eq!(mesh.morph.as_ref().unwrap().names.as_slice(), ["dome"]);
    }
    let bounds = (model.bbox_min, model.bbox_max);
    let models = cpu_geometry_bytes(&eng.models, &eng.scene);
    let skinned = skinned_cpu_geometry_bytes(&eng.models);

    let cube = eng.models.gen_mesh_cube(1.0, 1.0, 1.0);
    let cube = Arc::clone(&eng.models.get(cube).unwrap().meshes[0]);
    for (scale, at) in [
        ([6.0, 0.1, 6.0], [0.0, -0.1, 0.0]),
        ([6.0, 6.0, 0.1], [0.0, 2.0, -1.0]),
    ] {
        let node = eng.scene.create_node();
        let mut transform = IDENTITY_MAT4;
        for axis in 0..3 {
            transform[axis][axis] = scale[axis] * case.size;
            transform[3][axis] = at[axis] * case.size;
        }
        eng.scene
            .attach_model_mesh(node, Arc::clone(&cube), transform, true);
    }

    let bits = handle.to_bits();
    eng.renderer.set_skin_lod_force(case.level);
    let (mut picture, mut in_rays) = (None, 0);
    const FRAMES: usize = 10;
    for frame in 0..FRAMES {
        if frame == 2 {
            profile(&mut eng, When::AfterLoad);
        }
        eng.begin_frame();
        eng.renderer.set_clear_color(20.0, 24.0, 30.0, 255.0);
        let [x, y, z, look] = [1.2, 1.6, 4.0, 1.0].map(|v: f32| v * case.size);
        eng.renderer
            .begin_mode_3d(x, y, z, 0.0, look, 0.0, 0.0, 1.0, 0.0, 50.0, 0.0);
        eng.renderer
            .add_directional_light(-0.5, -0.8, -0.6, 1.0, 1.0, 1.0, 2.0);
        // the upper joint leans, a little further every frame
        let (sin, cos) = (0.02 * frame as f32).sin_cos();
        let mut upper = IDENTITY_MAT4;
        (upper[0][0], upper[0][2]) = (cos, -sin);
        (upper[2][0], upper[2][2]) = (sin, cos);
        upper[3][0] = 0.1;
        eng.renderer.set_joint_matrices_scaled(
            KEY,
            &[IDENTITY_MAT4, upper],
            case.size,
            [0.0; 3],
            0.0,
            1.0,
        );
        eng.renderer.stage_morph_weights(KEY, &[case.morph]);
        let model = eng.models.get(handle).unwrap();
        assert!(eng.renderer.cache_model_data(bits, model));
        assert!(eng.renderer.is_model_skinned(bits));
        eng.renderer
            .draw_model_cached_skinned(bits, [0.0; 3], case.size, [1.0; 4]);
        eng.renderer.screenshot_requested = frame + 1 == FRAMES;
        eng.end_frame();
        in_rays += eng.renderer.ray_scene_skinned_meshes() as usize;
        picture = eng.renderer.screenshot_data.take();
    }
    if !keep.skinned && !case.cpu_morphs {
        // Deltas that are on the GPU alone can't be morphed on the CPU: it stays as it is.
        assert!(eng.renderer.set_morph_cpu_fallback(true));
    }
    Ok(Shown {
        bounds,
        held: (models, skinned, eng.renderer.cached_skin_geometry_bytes()),
        in_rays,
        picture: picture.expect("no picture").2,
    })
}

/// The largest difference of a channel, and how many pixels differ by more than 2.
fn difference(a: &[u8], b: &[u8]) -> (u8, usize) {
    assert_eq!(a.len(), b.len());
    let worst = |(a, b): (&[u8], &[u8])| (a.iter().zip(b)).map(|(a, b)| a.abs_diff(*b)).max();
    let all: Vec<u8> = (a.chunks(4).zip(b.chunks(4))).filter_map(worst).collect();
    (
        all.iter().copied().max().unwrap_or(0),
        all.iter().filter(|&&d| d > 2).count(),
    )
}

/// Both pictures, the same; `None` where there is no such device.
fn compare(case: Case) -> Option<(Shown, Shown)> {
    let kept = match show(true, case) {
        Ok(kept) => kept,
        Err(lacks) => {
            say(format_args!("skip: {lacks}: {case:?}"));
            return None;
        }
    };
    let dropped = show(false, case).expect("the device there was a moment ago");
    assert_eq!(kept.bounds, dropped.bounds);
    assert_eq!(kept.in_rays, dropped.in_rays, "{case:?}: in the ray scene");
    assert_eq!(kept.in_rays > 0, case.rays, "{case:?}: {}", kept.in_rays);
    let (worst, pixels) = difference(&kept.picture, &dropped.picture);
    assert!(
        worst <= 2,
        "{case:?}: the pictures differ by up to {worst}, {pixels} pixels by more than 2"
    );
    say(format_args!(
        "ran: {case:?}: {:?} bytes held, {:?} without",
        kept.held, dropped.held
    ));
    Some((kept, dropped))
}

/// Everything there was to save is gone: what is left is each mesh's boxes and its fixed part.
fn assert_dropped(held: (u64, u64, u64)) {
    assert!(held.0 < 2048, "{held:?} bytes are still on the CPU");
    assert_eq!((held.1, held.2), (0, 0));
}

const MORPHED: Case = Case {
    rays: false,
    pool: false,
    level: 0,
    morph: 0.8,
    profile: None,
    size: 1.0,
    first: 0,
    cpu_morphs: false,
    rigid: false,
};

#[test]
fn a_figure_on_the_gpu_alone_looks_the_same() {
    let _one = one();
    assert!(skinned_cpu_geometry_kept(), "kept is the default");
    let Some((kept, dropped)) = compare(MORPHED) else {
        return;
    };
    // Per vertex: position, normal, colour and weights, each its own; then the indices.
    let least = (2 * VERTICES * (12 + 12 + 16 + 16) + (FINE + COARSE) * 4) as u64;
    assert!(kept.held.0 > least, "{:?}", kept.held);
    assert!(kept.held.1 > least && kept.held.1 <= kept.held.0);
    // The renderer's own: whole vertices, and the indices again.
    let whole = (2 * VERTICES * 96 + (FINE + COARSE) * 4) as u64;
    assert_eq!(kept.held.2, whole);
    assert_dropped(dropped.held);

    // Neither the morph nor the detail level is one that shows nothing.
    let rest = compare(Case {
        morph: 0.0,
        ..MORPHED
    });
    let moved = difference(&kept.picture, &rest.unwrap().0.picture).1;
    assert!(moved > 500, "the morph moves only {moved} pixels");
    compare(Case {
        level: 1,
        ..MORPHED
    });
}

/// The parts of a figure that hang on no joint go with either switch, the others with
/// `setModelSkinnedCpuGeometry(false)`; the ray scene has them all whatever the two say.
#[test]
fn rays_hit_the_rigid_parts_of_a_figure_with_either_switch() {
    let _one = one();
    for pool in [false, true] {
        let case = Case {
            rays: true,
            pool,
            rigid: true,
            ..MORPHED
        };
        let kept = match show(true, case) {
            Ok(kept) => kept,
            Err(lacks) => {
                say(format_args!("skip: {lacks}: {case:?}"));
                return;
            }
        };
        let bare = show(
            true,
            Case {
                rigid: false,
                ..case
            },
        )
        .unwrap();
        assert_eq!(kept.in_rays, 2 * bare.in_rays, "the figure and its part");
        let part = kept.held.0 - bare.held.0;
        assert!(part > (VERTICES * 24 + COARSE * 4) as u64, "{part}");
        for (skinned, rigid) in [(true, true), (true, false), (false, true), (false, false)] {
            for in_frames in [false, true] {
                let keep = Keep { skinned, rigid };
                let shown = show_loaded(keep, in_frames, case).unwrap();
                let what = format!("{keep:?}, in frames {in_frames}, pool {pool}");
                assert_eq!(shown.bounds, kept.bounds, "{what}");
                assert_eq!(shown.in_rays, kept.in_rays, "{what}: in the ray scene");
                // what is left is the skinned meshes' copies, where they are kept, and some boxes
                let figure = match (skinned, rigid) {
                    (true, true) => kept.held.0,
                    (true, false) => bare.held.0,
                    (false, _) => 0,
                };
                assert!(
                    (figure..figure + 2048).contains(&shown.held.0),
                    "{what}: {:?} held, of {:?}, {:?} without the part",
                    shown.held,
                    kept.held,
                    bare.held
                );
                assert_eq!(shown.held.1 > 0, skinned, "{what}");
                let (worst, pixels) = difference(&shown.picture, &kept.picture);
                say(format_args!(
                    "ran: {what}: {:?} bytes held, {pixels} pixels differ, up to {worst}",
                    shown.held
                ));
                // (the frames an async load takes, never the same number, move the rays' noise on:
                // its picture differs by a few pixels with everything kept, too)
                assert!(in_frames || worst <= 2, "{what}: {pixels}, up to {worst}");
            }
        }
    }
}

#[test]
fn rays_hit_a_figure_on_the_gpu_alone_as_before() {
    let _one = one();
    for pool in [false, true] {
        for morph in [0.0, 0.8] {
            let case = Case {
                rays: true,
                pool,
                morph,
                ..MORPHED
            };
            if let Some((_, dropped)) = compare(case) {
                assert_dropped(dropped.held);
            }
        }
    }
}

/// A profile carries light around a curve by how tight the curve is, all of its width at a radius of a
/// centimetre. The sheet's bumps have one of a quarter of a metre and more, so at full size the profile
/// is there and nobody sees it; at a fiftieth it is as wide as it gets.
#[test]
fn a_skin_profile_reaches_a_figure_loaded_after_it() {
    let _one = one();
    let small = Case {
        size: 0.02,
        ..MORPHED
    };
    let early = Case {
        profile: Some(When::BeforeLoad),
        ..small
    };
    let late = Case {
        profile: Some(When::AfterLoad),
        ..small
    };
    let Some((profiled, dropped)) = compare(early) else {
        return;
    };
    assert_dropped(dropped.held);
    let (plain, _) = compare(small).unwrap();
    let (worst, shaded) = difference(&profiled.picture, &plain.picture);
    say(format_args!(
        "ran: the profile changes {shaded} pixels, by up to {worst}"
    ));
    assert!(shaded > 1000, "the profile changes only {shaded} pixels");
    // After it: a figure with its copy gets the profile all the same, and one without is drawn as if
    // there were none, as the call's documentation says.
    let kept = show(true, late).unwrap();
    assert!(difference(&kept.picture, &profiled.picture).0 <= 2);
    let dropped = show(false, late).unwrap();
    assert!(difference(&dropped.picture, &plain.picture).0 <= 2);
}

#[test]
fn a_level_left_out_keeps_its_copy() {
    let _one = one();
    let case = Case {
        first: 1,
        level: 1,
        ..MORPHED
    };
    let Some((kept, dropped)) = compare(case) else {
        return;
    };
    // the finest level is not drawn, so it has no buffers to be read from
    let half = kept.held.1 / 2;
    assert!(
        dropped.held.1 > half && dropped.held.1 < kept.held.1,
        "{:?} of {:?}",
        dropped.held,
        kept.held
    );
    assert_eq!(dropped.held.2, 0);
}

#[test]
fn a_figure_morphed_on_the_cpu_keeps_its_copy() {
    let _one = one();
    let case = Case {
        cpu_morphs: true,
        ..MORPHED
    };
    if let Some((kept, dropped)) = compare(case) {
        assert_eq!(kept.held, dropped.held);
    }
}

/// `loadModelAsync` makes the figure's buffers over frames and drops the copy as the plain load does.
#[test]
fn an_async_load_drops_a_figures_copy() {
    let _one = one();
    let mut eng = match try_engine(false) {
        Ok(eng) => eng,
        Err(lacks) => {
            say(format_args!("skip: {lacks}: an async load"));
            return;
        }
    };
    set_skinned_cpu_geometry_kept(false);
    let handle = load_async(&mut eng, &figure_glb(false));
    set_skinned_cpu_geometry_kept(true);
    let model = eng.models.get(handle).expect("the model comes in");
    assert_eq!(model.meshes.len(), 2);
    assert!(model.meshes.iter().all(|m| m.indices.is_empty()));
    let held = cpu_geometry_bytes(&eng.models, &eng.scene);
    assert_dropped((held, skinned_cpu_geometry_bytes(&eng.models), 0));
    say(format_args!("ran: an async load"));
}
