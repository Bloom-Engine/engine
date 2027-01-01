//! A figure's ray proxy (`renderer::RAY_PROXY_MATERIAL`) casts a lamp's shadow in the figure's
//! morphed shape: a skirt that a weight has moved over a seated figure's legs was shaded in black
//! patches by the unmoved one, which the proxy still had.
//!
//! The figure is loaded from a glTF file laid out as real ones are: the body has two face shapes
//! and then the skirt, the proxy the skirt alone, so the shared target is third in one mesh and
//! first in the other, and only its name joins them. Each picture is compared with that of a figure
//! whose vertices are authored where the weights put them. Every picture has an engine of its own
//! and the same number of frames, so that equal scenes give equal bytes.
//!
//! `BLOOM_KEEP_PROXY_MORPH=<directory>` keeps the pictures.
#![cfg(feature = "models3d")]

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::renderer::{Renderer, IDENTITY_MAT4, RAY_PROXY_MATERIAL};
use serde_json::json;
use std::io::Write;

const W: u32 = 256;
const H: u32 = 160;
const KEY: u64 = 0x9A5;
const FRAMES: usize = 30;
/// How far the skirt target moves the figure at weight 1, in metres.
const SHIFT: f32 = 1.6;
/// Vertices of the box each mesh is.
const VERTICES: u32 = 24;

/// Past the test harness, which shows what a passing test prints only with `--nocapture`.
fn say(line: std::fmt::Arguments) {
    let _ = writeln!(std::io::stderr(), "ray_proxy_morph: {line}");
}

fn engine() -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        backend_options: gpu::BackendOptions::from_env_or_default(),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        // (lamps have cubes on the highest renderer tier alone, which needs binding arrays)
        required_features: adapter.features(),
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, W, H));
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_render_scale(1.0);
    r.set_auto_exposure(false);
    r.set_manual_exposure(1.0);
    r.set_shadows_enabled(true);
    r.set_local_light_shadows(1, 256);
    r.local_light_shadows_on_scene_models().then_some(eng)
}

#[derive(Clone, Copy, Debug)]
struct Figure {
    /// The meshes have their targets.
    targets: bool,
    /// The figure's skin asks for centres of rotation (its proxy never gets any).
    centres: bool,
    /// The figure has a proxy.
    proxy: bool,
    /// Where the vertices are authored: this share of `SHIFT` along x.
    authored: f32,
}

const PLAIN: Figure = Figure {
    targets: true,
    centres: false,
    proxy: true,
    authored: 0.0,
};

/// A flat box a metre up on two joints, and the same box as its ray proxy.
fn glb(figure: Figure) -> Vec<u8> {
    let (mut positions, mut normals) = (Vec::<f32>::new(), Vec::<f32>::new());
    let mut indices = Vec::<u32>::new();
    let half = [0.5f32, 0.1, 0.5];
    for axis in 0..3 {
        for sign in [-1.0f32, 1.0] {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let base = positions.len() as u32 / 3;
            for (a, b) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let (mut p, mut n) = ([0.0f32; 3], [0.0f32; 3]);
                (p[axis], p[u], p[v]) = (sign * half[axis], a * half[u], b * half[v]);
                n[axis] = sign;
                positions.extend([p[0] + figure.authored * SHIFT, p[1] + 1.0, p[2]]);
                normals.extend(n);
            }
            let quad = if sign > 0.0 {
                [0, 1, 2, 0, 2, 3]
            } else {
                [0, 2, 1, 0, 3, 2]
            };
            indices.extend(quad.map(|i| base + i));
        }
    }
    let count = VERTICES as usize;
    assert_eq!(positions.len(), 3 * count);
    let joints = [[0u16, 1, 0, 0]; VERTICES as usize];
    let weights = [[0.5f32, 0.5, 0.0, 0.0]; VERTICES as usize];
    let face = [[0.0f32, 0.05, 0.0]; VERTICES as usize];
    let skirt = [[SHIFT, 0.0, 0.0]; VERTICES as usize];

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
    add(bytemuck::cast_slice(&positions), 5126, count, "VEC3");
    add(bytemuck::cast_slice(&normals), 5126, count, "VEC3");
    add(bytemuck::cast_slice(&joints), 5123, count, "VEC4");
    add(bytemuck::cast_slice(&weights), 5126, count, "VEC4");
    add(bytemuck::cast_slice(&face), 5126, count, "VEC3");
    add(bytemuck::cast_slice(&skirt), 5126, count, "VEC3");
    add(
        bytemuck::cast_slice(&indices),
        5125,
        indices.len(),
        "SCALAR",
    );
    let x = figure.authored * SHIFT;
    accessors[0]["min"] = json!([x - 0.5, 0.9, -0.5]);
    accessors[0]["max"] = json!([x + 0.5, 1.1, 0.5]);
    for (accessor, delta) in [(4, face[0]), (5, skirt[0])] {
        accessors[accessor]["min"] = json!(delta);
        accessors[accessor]["max"] = json!(delta);
    }
    let mesh = |material: u32, names: &[&str], deltas: &[u32]| {
        let mut mesh = json!({"primitives":[{"material":material,"indices":6,
            "attributes":{"POSITION":0,"NORMAL":1,"JOINTS_0":2,"WEIGHTS_0":3}}]});
        if figure.targets {
            mesh["extras"] = json!({"targetNames":names});
            let targets: Vec<_> = deltas.iter().map(|d| json!({"POSITION":d})).collect();
            mesh["primitives"][0]["targets"] = json!(targets);
        }
        mesh
    };
    let mut meshes = vec![mesh(0, &["jawOpen", "blink", "skirt"], &[4, 4, 5])];
    let mut nodes = vec![
        json!({"children":[1,2]}),
        json!({}),
        json!({}),
        json!({"mesh":0,"skin":0}),
    ];
    if figure.proxy {
        meshes.push(mesh(1, &["skirt"], &[5]));
        nodes.push(json!({"mesh":1,"skin":0}));
    }
    let roots: Vec<_> = [0].into_iter().chain(3..nodes.len()).collect();
    let document = json!({
        "asset":{"version":"2.0"}, "scene":0, "scenes":[{"nodes":roots}], "nodes":nodes,
        "skins":[{"joints":[1,2],"extras":{"bloomCenterOfRotation":figure.centres}}],
        "materials":[
            {"name":"figure","pbrMetallicRoughness":{"metallicFactor":0.0,"roughnessFactor":1.0}},
            {"name":RAY_PROXY_MATERIAL}
        ],
        "meshes":meshes, "buffers":[{"byteLength":binary.len()}],
        "bufferViews":views, "accessors":accessors
    });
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
    picture: Vec<u8>,
    /// The morph pass's jobs and vertices in the last frame.
    morphed: (u32, u32),
}

/// The figure under a lamp and over a floor, at night. Its joints never move; `skirt` is the
/// target's weight by frame.
fn show(name: &str, figure: Figure, skirt: impl Fn(usize) -> f32) -> Option<Shown> {
    let mut eng = engine()?;
    let handle = eng
        .models
        .load_model_with_textures(&glb(figure), &mut eng.renderer);
    assert_ne!(handle, 0.0, "{name}: the model did not load");
    let model = eng.models.get(handle).unwrap();
    assert_eq!(model.meshes.len(), 1 + usize::from(figure.proxy));
    assert_eq!(model.meshes[0].vertices.cor.is_some(), figure.centres);
    if figure.proxy {
        assert!(model.meshes[1].vertices.cor.is_none());
    }
    if figure.targets {
        for mesh in &model.meshes {
            let names = &mesh.morph.as_ref().expect("its targets are kept").names;
            assert_eq!(names.as_slice(), ["jawOpen", "blink", "skirt"]);
        }
    }
    let bits = handle.to_bits();
    assert!(eng.renderer.cache_model_data(bits, model));
    let slab = eng.models.gen_mesh_cube(12.0, 0.1, 12.0);
    let floor = slab.to_bits();
    assert!(eng
        .renderer
        .cache_model_data(floor, eng.models.get(slab).unwrap()));
    let mut picture = None;
    for frame in 0..FRAMES {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(1.2, 3.2, 5.5, 1.2, 0.3, 0.0, 0.0, 1.0, 0.0, 50.0, 0.0);
        r.set_directional_light(0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        r.set_ambient_light(0.0, 0.0, 0.0, 0.0);
        r.add_point_light_with_shadow(0.0, 3.0, 0.0, 12.0, 1.0, 0.9, 0.7, 30.0);
        r.draw_model_cached(floor, [0.0, -0.05, 0.0], 1.0, [0.8, 0.8, 0.8, 1.0]);
        r.set_joint_matrices_scaled(KEY, &[IDENTITY_MAT4; 2], 1.0, [0.0; 3], 0.0, 1.0);
        r.stage_morph_weights(KEY, &[0.0, 0.0, skirt(frame)]);
        r.draw_model_cached_skinned(bits, [0.0; 3], 1.0, [0.6, 0.5, 0.4, 1.0]);
        r.screenshot_requested = frame + 1 == FRAMES;
        eng.end_frame();
        picture = eng.renderer.screenshot_data.take();
    }
    let picture = picture.expect("a headless picture").2;
    if let Some(directory) = std::env::var_os("BLOOM_KEEP_PROXY_MORPH") {
        let path = std::path::Path::new(&directory).join(format!("proxy-morph-{name}.png"));
        image::save_buffer(&path, &picture, W, H, image::ColorType::Rgba8).unwrap();
    }
    let stats = eng.renderer.morph_frame_stats();
    Some(Shown {
        picture,
        morphed: (stats.jobs, stats.vertices),
    })
}

/// Pixels that differ by more than 24 of 255 in a channel.
fn differing(a: &Shown, b: &Shown) -> usize {
    a.picture
        .chunks_exact(4)
        .zip(b.picture.chunks_exact(4))
        .filter(|(a, b)| (0..3).any(|k| a[k].abs_diff(b[k]) > 24))
        .count()
}

#[test]
fn a_lamp_shades_with_the_proxy_in_its_figures_morphed_shape() {
    let still = |weight: f32| move |_: usize| weight;
    let Some(plain) = show(
        "no-targets",
        Figure {
            targets: false,
            ..PLAIN
        },
        still(0.0),
    ) else {
        say(format_args!(
            "skip: no GPU, or no lamp shadows on models here"
        ));
        return;
    };
    // Weights at zero: no morph job, and byte for byte the figure that has no targets.
    let zero = show("zero", PLAIN, still(0.0)).unwrap();
    assert_eq!(zero.morphed, (0, 0));
    assert!(
        zero.picture == plain.picture,
        "targets at zero change the picture"
    );

    let authored = |share: f32| Figure {
        targets: false,
        authored: share,
        ..PLAIN
    };
    let moved = show("authored-moved", authored(1.0), still(0.0)).unwrap();
    let half = show("authored-half", authored(0.5), still(0.0)).unwrap();
    let apart = [
        differing(&plain, &moved),
        differing(&plain, &half),
        differing(&half, &moved),
    ];
    say(format_args!(
        "pixels between rest, half and moved: {apart:?}"
    ));
    assert!(apart.iter().all(|&pixels| pixels > 500), "{apart:?}");

    let figure = |centres: bool, proxy: bool| Figure {
        centres,
        proxy,
        ..PLAIN
    };
    // The weight changes in the picture's own frame, and the joints stand still throughout.
    let steps = |frame: usize| if frame + 1 == FRAMES { 0.5 } else { 1.0 };
    let shots = [
        (
            "morphed",
            show("morphed", figure(false, true), still(1.0)),
            &moved,
            2,
        ),
        (
            "centres",
            show("centres", figure(true, true), still(1.0)),
            &moved,
            2,
        ),
        (
            "changing",
            show("changing", figure(false, true), steps),
            &half,
            2,
        ),
        (
            "no-proxy",
            show("no-proxy", figure(false, false), still(1.0)),
            &moved,
            1,
        ),
    ];
    let mut wrong = Vec::new();
    for (name, shown, expected, jobs) in shots {
        let shown = shown.unwrap();
        let pixels = differing(&shown, expected);
        let (count, vertices) = shown.morphed;
        say(format_args!(
            "ran: {name}: {pixels} pixels off, {count} morph jobs over {vertices} vertices"
        ));
        assert_eq!(shown.morphed, (jobs, jobs * VERTICES), "{name}");
        if pixels > 40 {
            wrong.push(format!("{name}: {pixels} pixels"));
        }
    }
    assert!(
        wrong.is_empty(),
        "not the picture of a figure authored in that shape: {}",
        wrong.join(", ")
    );
}
