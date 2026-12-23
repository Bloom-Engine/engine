//! `setModelCpuGeometry(false)`: a static model that keeps nothing on the CPU loads, measures and draws
//! as one that does. The switch is the process's, so this file holds one test.
#![cfg(feature = "models3d")]

use bloom_shared::app_services::memory_figures::cpu_geometry_bytes;
use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::set_cpu_geometry_kept;
use bloom_shared::renderer::Renderer;
use std::sync::Arc;

const SIZE: u32 = 192;
/// `set_cpu_geometry_kept` is process-wide: one test at a time sets it. A test holds this from before its
/// first device to its end. On WARP a test's first device takes the turn to use WARP, and the test's thread
/// gives that back only when it ends (bgpu's `test_device::warp_turn`): a test that let go of the flag
/// between two devices still had the turn, the other test had the flag, and both waited for ever.
static KEPT_FLAG: std::sync::Mutex<()> = std::sync::Mutex::new(());
const SIDE: usize = 24;

/// Where the bounced light comes from.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Bounce {
    /// None, as at the lower quality levels (a phone's, an Apple TV's).
    Off,
    /// Rays traced by the GPU, which reads the meshes' own buffers.
    Rays,
}

fn try_engine(bounce: Bounce) -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    let (required_features, experimental_features) = match bounce {
        Bounce::Off => (gpu::Features::empty(), Default::default()),
        Bounce::Rays => (gpu::Features::EXPERIMENTAL_RAY_QUERY, unsafe {
            gpu::ExperimentalFeatures::enabled()
        }),
    };
    if !adapter.features().contains(required_features) {
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_features,
        required_limits: adapter.limits(),
        experimental_features,
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, SIZE, SIZE));
    // The engine's fixed clock: time-driven content (the sky, wind, dither noise, drift) then
    // depends on the frame count, not on how long a cold first run took.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    eng.renderer.set_taa_enabled(false);
    eng.renderer.set_render_scale(1.0);
    eng.renderer.set_ssgi_enabled(bounce != Bounce::Off);
    assert_eq!(eng.renderer.hw_rt_enabled, bounce == Bounce::Rays);
    Some(eng)
}

/// A GLB with one hilly, coloured sheet, placed twice: as it is, and turned and moved.
fn glb() -> Vec<u8> {
    glb_meshes(1)
}

/// `meshes` glTF meshes over the same accessors; mesh 0 is placed twice.
fn glb_meshes(meshes: usize) -> Vec<u8> {
    let (mut positions, mut normals, mut colors) = (Vec::new(), Vec::new(), Vec::new());
    let height = |x: f32, z: f32| (x * 5.0).sin() * 0.15 + (z * 4.0).cos() * 0.1;
    for row in 0..SIDE {
        for column in 0..SIDE {
            let at = |i: usize| i as f32 / (SIDE - 1) as f32 * 2.0 - 1.0;
            let (x, z) = (at(column), at(row));
            positions.extend([x, height(x, z), z]);
            let slope = [-(x * 5.0).cos() * 0.75, 1.0, (z * 4.0).sin() * 0.4];
            let length = slope.iter().map(|v| v * v).sum::<f32>().sqrt();
            normals.extend(slope.map(|v| v / length));
            colors.extend([0.5 + x * 0.4, 0.5 + z * 0.4, 0.3, 1.0]);
        }
    }
    let mut indices = Vec::new();
    for row in 0..SIDE - 1 {
        for column in 0..SIDE - 1 {
            let a = (row * SIDE + column) as u32;
            let below = a + SIDE as u32;
            indices.extend([a, below, a + 1, a + 1, below, below + 1]);
        }
    }
    let mut binary: Vec<u8> = Vec::new();
    let mut views = Vec::new();
    for floats in [&positions, &normals, &colors] {
        views.push((binary.len(), floats.len() * 4));
        binary.extend(floats.iter().flat_map(|v: &f32| v.to_le_bytes()));
    }
    views.push((binary.len(), indices.len() * 4));
    binary.extend(indices.iter().flat_map(|v: &u32| v.to_le_bytes()));
    let views: Vec<String> = views
        .iter()
        .map(|(at, length)| format!(r#"{{"buffer":0,"byteOffset":{at},"byteLength":{length}}}"#))
        .collect();
    let count = SIDE * SIDE;
    let mut json = format!(
        r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[{}]}}],
        "nodes":[{{"mesh":0}},{{"mesh":0,"translation":[0.4,0.9,-0.3],"rotation":[0.0,0.0,0.38268343,0.92387953]}}{}],
        "meshes":[{}],
        "buffers":[{{"byteLength":{}}}],"bufferViews":[{}],
        "accessors":[
        {{"bufferView":0,"componentType":5126,"count":{count},"type":"VEC3","min":[-1.0,-0.25,-1.0],"max":[1.0,0.25,1.0]}},
        {{"bufferView":1,"componentType":5126,"count":{count},"type":"VEC3"}},
        {{"bufferView":2,"componentType":5126,"count":{count},"type":"VEC4"}},
        {{"bufferView":3,"componentType":5125,"count":{},"type":"SCALAR"}}]}}"#,
        (0..meshes + 1).map(|n| n.to_string()).collect::<Vec<_>>().join(","),
        (1..meshes)
            .map(|m| format!(r#",{{"mesh":{m},"translation":[{}.0,0.0,0.0]}}"#, m * 3))
            .collect::<String>(),
        vec![r#"{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"COLOR_0":2},"indices":3}]}"#; meshes]
            .join(","),
        binary.len(),
        views.join(","),
        indices.len()
    )
    .into_bytes();
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    let mut out = Vec::new();
    out.extend(b"glTF");
    for word in [
        2,
        (28 + json.len() + binary.len()) as u32,
        json.len() as u32,
    ] {
        out.extend(word.to_le_bytes());
    }
    out.extend(b"JSON");
    out.extend(&json);
    out.extend((binary.len() as u32).to_le_bytes());
    out.extend(b"BIN\0");
    out.extend(&binary);
    out
}

struct Shown {
    bounds: ([f32; 3], [f32; 3]),
    on_cpu: usize,
    counts: (usize, usize),
    picked: bool,
    picture: Vec<u8>,
}

/// The model as two nodes, as a node's reduced level, and drawn with `drawModel`. The caller holds `KEPT_FLAG`.
fn show(keep: bool, bounce: Bounce) -> Option<Shown> {
    let mut eng = try_engine(bounce)?;
    set_cpu_geometry_kept(keep);
    let file = glb();
    let handle = eng
        .models
        .load_model_with_textures(&file, &mut eng.renderer);
    set_cpu_geometry_kept(true);
    assert_ne!(handle, 0.0, "the model did not load");
    let model = eng.models.get(handle).unwrap();
    let bounds = (model.bbox_min, model.bbox_max);
    assert_eq!(model.meshes.len(), 2);
    assert!(
        Arc::ptr_eq(&model.meshes[0], &model.meshes[1]),
        "two placements share one mesh"
    );
    let mesh = Arc::clone(&model.meshes[0]);
    for placement in 0..2 {
        let node = eng.scene.create_node();
        let transform = model.mesh_transform(placement);
        eng.scene
            .attach_model_mesh(node, Arc::clone(&mesh), transform, true);
    }
    // a node that always shows its reduced level
    let node = eng.scene.create_node();
    eng.scene
        .attach_model_mesh(node, Arc::clone(&mesh), model.mesh_transform(0), true);
    eng.scene
        .set_lod_model_mesh(node, 0, Arc::clone(&mesh), 2.0);
    let mut aside = bloom_shared::renderer::IDENTITY_MAT4;
    aside[3] = [-2.2, 0.0, 0.0, 1.0];
    eng.scene.set_transform(node, aside);

    let held = cpu_geometry_bytes(&eng.models, &eng.scene);
    if keep {
        // one mesh, however many placements, nodes and levels: 40 bytes a vertex and its indices
        let least = (SIDE * SIDE * 40 + (SIDE - 1) * (SIDE - 1) * 24) as u64;
        assert!((least..least * 2).contains(&held), "{held} bytes");
    } else {
        assert!(held < 1024, "{held} bytes are still on the CPU");
    }

    let picked =
        bloom_shared::picking::raycast_scene(&eng.scene, &[0.1, 5.0, 0.1], &[0.0, -1.0, 0.0]);
    let mut picture = None;
    for frame in 0..4 {
        eng.begin_frame();
        eng.renderer.set_clear_color(20.0, 24.0, 30.0, 255.0);
        eng.renderer
            .begin_mode_3d(0.0, 4.0, 5.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 50.0, 0.0);
        eng.renderer
            .add_directional_light(-0.4, -1.0, -0.3, 1.0, 1.0, 1.0, 2.0);
        let model = eng.models.get(handle).unwrap();
        let bits = handle.to_bits();
        assert!(eng.renderer.cache_model_if_static_with_transforms(
            bits,
            &model.meshes,
            &model.mesh_transforms
        ));
        assert!(!eng.renderer.is_model_skinned(bits));
        eng.renderer
            .draw_model_cached(bits, [2.2, 0.0, 0.0], 0.8, [1.0; 4]);
        eng.renderer.screenshot_requested = frame == 3;
        eng.end_frame();
        picture = eng.renderer.screenshot_data.take();
    }
    Some(Shown {
        bounds,
        on_cpu: mesh.vertices.positions().len() + mesh.indices.len(),
        counts: (mesh.vertices.len(), mesh.index_count()),
        picked: picked.hit,
        picture: picture.expect("no picture").2,
    })
}

/// Bounced light without ray queries is not here: its field is built from the CPU copy, so a mesh
/// without one is missing from it, as the call's documentation says.
#[test]
fn a_model_on_the_gpu_alone_looks_the_same() {
    let _kept = KEPT_FLAG.lock().unwrap_or_else(|e| e.into_inner());
    for bounce in [Bounce::Off, Bounce::Rays] {
        let (Some(kept), Some(dropped)) = (show(true, bounce), show(false, bounce)) else {
            eprintln!("bounced light {bounce:?}: no such device, skipped");
            continue;
        };
        compare(bounce, &kept, &dropped);
    }
}

fn compare(bounce: Bounce, kept: &Shown, dropped: &Shown) {
    let count = (SIDE * SIDE, (SIDE - 1) * (SIDE - 1) * 6);
    assert_eq!(kept.counts, count);
    assert_eq!(dropped.counts, count);
    assert_eq!(kept.on_cpu, count.0 + count.1);
    assert_eq!(dropped.on_cpu, 0, "the CPU copy is still there");
    assert_eq!(kept.bounds, dropped.bounds);
    assert!(kept.picked);
    assert!(!dropped.picked, "picking passes over it");

    // Something is drawn, and the same in both.
    let first = &kept.picture[..4];
    let drawn = kept.picture.chunks(4).filter(|&p| p != first).count();
    assert!(drawn > 4000, "only {drawn} pixels are drawn");
    let worst = kept
        .picture
        .iter()
        .zip(&dropped.picture)
        .map(|(a, b)| a.abs_diff(*b))
        .max();
    assert!(
        worst <= Some(2),
        "bounced light {bounce:?}: the pictures differ by up to {worst:?}"
    );
}

/// `setModelCpuGeometry(false)` and `loadModelAsync`: the meshes' buffers are made a mesh at a time
/// within the build budget (encoded on a loader thread), not all in the frame the model comes in.
#[test]
fn an_async_load_makes_gpu_only_meshes_over_frames() {
    let _kept = KEPT_FLAG.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut eng) = try_engine(Bounce::Off) else {
        eprintln!("no device, skipped");
        return;
    };
    let dir = std::env::temp_dir().join(format!("bloom-gpu-only-async-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("meshes.glb");
    std::fs::write(&path, glb_meshes(4)).unwrap();
    set_cpu_geometry_kept(false);
    // 0 ms: the first mesh of a frame always goes, no second
    eng.scene.set_load_hold_budget_ms(0.0);
    let handle = eng
        .async_models
        .request(&path, &mut eng.models, &mut eng.renderer);
    assert_ne!(handle, 0.0);
    let started = std::time::Instant::now();
    let mut steps = Vec::new();
    while !eng.async_models.is_ready(&eng.models, handle) {
        assert!(started.elapsed().as_secs() < 30, "the model comes in");
        eng.begin_frame();
        eng.end_frame();
        if let Some(built) = eng.async_models.meshes_built(handle) {
            steps.push(built);
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    set_cpu_geometry_kept(true);
    let _ = std::fs::remove_dir_all(&dir);
    // 5 places, 4 meshes: a step a frame (the twin of mesh 0 has nothing of its own to build)
    let mut last = 0;
    for &(built, total) in &steps {
        assert_eq!(total, 5);
        let made = built - usize::from(built > 1); // place 1 is the twin: nothing to make
        assert!(made <= last + 1, "{steps:?}: more than one mesh in a frame");
        last = made;
    }
    assert!(steps.len() >= 3, "{steps:?}: built over frames");
    let model = eng.models.get(handle).unwrap();
    assert!(
        Arc::ptr_eq(&model.meshes[0], &model.meshes[1]),
        "the twin shares its mesh"
    );
    let held = cpu_geometry_bytes(&eng.models, &eng.scene);
    assert!(held < 1024, "{held} bytes are still on the CPU");
}
