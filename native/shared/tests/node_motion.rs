//! (d) A mesh on a glTF node that moves, attached to a scene node (scene/node_motion.rs):
//!
//! - it is drawn and casts its shadow where the clip puts it: the picture of the moving fan equals
//!   the picture of a fan placed there by hand, and differs from the fan at rest;
//! - the cached sun shadows are not redrawn for it (`shadow_version` stays);
//! - in the ray scene it is one TLAS instance that moves: no BLAS is built again, and a fan of
//!   100k triangles costs about what one of 12 does.
//!
//! Runs on a GPU adapter and skips without one; the ray scene part needs ray queries.
//! `BLOOM_TEST_PICTURES=<folder>` writes the pictures there as PNGs (node_motion_rest, _moving and
//! _placed; a relative folder is under native/shared, where cargo runs tests). The test fails when
//! the variable is set and a picture was not written, and prints where each one went.
#![cfg(feature = "models3d")]

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::renderer::{Renderer, Vertex3D};

const SIZE: u32 = 160;

fn try_engine(rays: bool) -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    if adapter.get_info().device_type == gpu::DeviceType::Cpu {
        return None;
    }
    let (features, experimental) = if rays {
        (gpu::Features::EXPERIMENTAL_RAY_QUERY, unsafe {
            gpu::ExperimentalFeatures::enabled()
        })
    } else {
        (gpu::Features::empty(), Default::default())
    };
    if !adapter.features().contains(features) {
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_features: features,
        required_limits: adapter.limits(),
        experimental_features: experimental,
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, SIZE, SIZE));
    // The engine's fixed clock: time-driven content (the sky, wind, dither noise, drift) then
    // depends on the frame count, not on how long a cold first run took.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    eng.renderer.set_taa_enabled(false);
    eng.renderer.set_motion_blur_enabled(false);
    eng.renderer.set_render_scale(1.0);
    eng.renderer.set_shadows_enabled(true);
    eng.renderer.set_ssgi_enabled(rays);
    (eng.renderer.hw_rt_enabled == rays).then_some(eng)
}

/// A GLB: a bar (2 x 0.2 x 0.4) of `n` x `n` quads a face on node "Fan" at (0, 1.5, 0), turning
/// about y a quarter a second for two seconds.
fn fan_glb(n: usize) -> Vec<u8> {
    let (mut positions, mut normals, mut indices) = (Vec::new(), Vec::new(), Vec::new());
    let half = [1.0f32, 0.1, 0.2];
    for axis in 0..3 {
        for sign in [-1.0f32, 1.0] {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let base = positions.len() as u32;
            for i in 0..=n {
                for j in 0..=n {
                    let mut p = [0.0f32; 3];
                    p[axis] = sign * half[axis];
                    p[u] = (i as f32 / n as f32 * 2.0 - 1.0) * half[u];
                    p[v] = (j as f32 / n as f32 * 2.0 - 1.0) * half[v];
                    let mut normal = [0.0f32; 3];
                    normal[axis] = sign;
                    positions.push(p);
                    normals.push(normal);
                }
            }
            let at = |i: usize, j: usize| base + (i * (n + 1) + j) as u32;
            for i in 0..n {
                for j in 0..n {
                    let quad = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
                    // facing out on both signs
                    if sign > 0.0 {
                        indices.extend([quad[0], quad[1], quad[2], quad[0], quad[2], quad[3]]);
                    } else {
                        indices.extend([quad[0], quad[2], quad[1], quad[0], quad[3], quad[2]]);
                    }
                }
            }
        }
    }
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let times = [0.0f32, 1.0, 2.0];
    let turns = [
        [0.0f32, 0.0, 0.0, 1.0],
        [0.0, s, 0.0, s],
        [0.0, 1.0, 0.0, 0.0],
    ];

    let mut data: Vec<u8> = Vec::new();
    let mut views = Vec::new();
    let mut add = |bytes: Vec<u8>| {
        views.push(format!(
            r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#,
            data.len(),
            bytes.len()
        ));
        data.extend(bytes);
        while data.len() % 4 != 0 {
            data.push(0);
        }
    };
    let floats = |values: &[f32]| {
        values
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    };
    add(floats(&positions.concat()));
    add(floats(&normals.concat()));
    add(indices.iter().flat_map(|x| x.to_le_bytes()).collect());
    add(floats(&times));
    add(floats(&turns.concat()));
    let accessors = [
        format!(
            r#"{{"bufferView":0,"componentType":5126,"count":{},"type":"VEC3","min":[-1,-0.1,-0.2],"max":[1,0.1,0.2]}}"#,
            positions.len()
        ),
        format!(
            r#"{{"bufferView":1,"componentType":5126,"count":{},"type":"VEC3"}}"#,
            normals.len()
        ),
        format!(
            r#"{{"bufferView":2,"componentType":5125,"count":{},"type":"SCALAR"}}"#,
            indices.len()
        ),
        r#"{"bufferView":3,"componentType":5126,"count":3,"type":"SCALAR","min":[0],"max":[2]}"#
            .to_string(),
        r#"{"bufferView":4,"componentType":5126,"count":3,"type":"VEC4"}"#.to_string(),
    ];
    let mut json = format!(
        r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],
        "nodes":[{{"name":"Fan","mesh":0,"translation":[0,1.5,0]}}],
        "materials":[{{"pbrMetallicRoughness":{{"baseColorFactor":[0.8,0.05,0.05,1],"metallicFactor":0}}}}],
        "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1}},"indices":2,"material":0}}]}}],
        "animations":[{{"samplers":[{{"input":3,"output":4}}],
          "channels":[{{"sampler":0,"target":{{"node":0,"path":"rotation"}}}}]}}],
        "buffers":[{{"byteLength":{}}}],"bufferViews":[{}],"accessors":[{}]}}"#,
        data.len(),
        views.join(","),
        accessors.join(",")
    )
    .into_bytes();
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    let mut out = b"glTF".to_vec();
    out.extend(2u32.to_le_bytes());
    out.extend(((12 + 8 + json.len() + 8 + data.len()) as u32).to_le_bytes());
    out.extend((json.len() as u32).to_le_bytes());
    out.extend(b"JSON");
    out.extend(json);
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(b"BIN\0");
    out.extend(data);
    out
}

fn add_ground(eng: &mut EngineState) {
    let corner = |x: f32, z: f32| Vertex3D {
        position: [x, 0.0, z],
        normal: [0.0, 1.0, 0.0],
        color: [0.8, 0.8, 0.8, 1.0],
        uv: [0.0, 0.0],
        joints: [0.0; 4],
        weights: [0.0; 4],
        tangent: [1.0, 0.0, 0.0, 1.0],
    };
    let s = 5.0;
    let vertices = vec![corner(-s, -s), corner(s, -s), corner(s, s), corner(-s, s)];
    let node = eng.scene.create_node();
    eng.scene
        .update_geometry(node, vertices, vec![0, 2, 1, 0, 3, 2]);
}

struct Fan {
    eng: EngineState,
    animation: f64,
    node: f64,
    rest: [[f32; 4]; 4],
}

/// The fan as a scene node; `follows`: it follows the clip (else it stands where it is put).
fn fan(rays: bool, n: usize, follows: bool) -> Option<Fan> {
    let mut eng = try_engine(rays)?;
    add_ground(&mut eng);
    let glb = fan_glb(n);
    let model = eng.models.load_model_with_textures(&glb, &mut eng.renderer);
    let animation = eng.models.load_model_animation(&glb);
    assert_ne!(model, 0.0, "the model loads");
    assert_ne!(animation, 0.0, "the animation loads");
    let data = eng.models.get(model).unwrap();
    assert_eq!(data.mesh_joint(0), Some(0), "the fan moves with joint 0");
    let (mesh, rest) = (
        std::sync::Arc::clone(&data.meshes[0]),
        data.mesh_transform(0),
    );
    let node = eng.scene.create_node();
    eng.scene.attach_model_mesh(node, mesh, rest, true);
    if follows {
        eng.scene.set_node_joint(node, Some(0));
        assert!(eng.scene.set_node_animation(node, animation));
    }
    Some(Fan {
        eng,
        animation,
        node,
        rest,
    })
}

impl Fan {
    /// One frame with the clip at `time`; the picture when `name` is given.
    fn frame(&mut self, time: f32, name: Option<&str>) -> Option<Vec<u8>> {
        let eng = &mut self.eng;
        eng.models.update_model_animation(self.animation, 0, time);
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(20.0, 24.0, 30.0, 255.0);
        r.begin_mode_3d(0.0, 6.0, 4.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 50.0, 0.0);
        r.set_ambient_light(180.0, 180.0, 190.0, 0.2);
        // (towards the sun, colour in 0..255: as draw_controls.rs and character_shadow_tiles.rs)
        r.set_directional_light(0.5, 1.0, 0.3, 255.0, 250.0, 240.0, 2.0);
        let path = name.and_then(picture_path);
        if name.is_some() {
            r.screenshot_requested = true;
            r.pending_screenshot_path = path.clone();
        }
        eng.end_frame();
        if let Some(path) = path {
            assert!(
                std::path::Path::new(&path).is_file(),
                "the picture {path} was not written"
            );
            eprintln!("node_motion: wrote {path}");
        }
        eng.renderer.screenshot_data.take().map(|shot| shot.2)
    }
}

/// Where picture `name` goes when `BLOOM_TEST_PICTURES` names a folder (made if missing), as an
/// absolute path.
fn picture_path(name: &str) -> Option<String> {
    let folder = std::path::absolute(std::env::var_os("BLOOM_TEST_PICTURES")?).ok()?;
    std::fs::create_dir_all(&folder).expect("the BLOOM_TEST_PICTURES folder");
    Some(
        folder
            .join(format!("node_motion_{name}.png"))
            .to_string_lossy()
            .into_owned(),
    )
}

/// Pixels of the red fan: red well over green (byte 0 or 2, the picture being RGBA or BGRA).
fn fan_pixels(picture: &[u8]) -> usize {
    picture
        .chunks(4)
        .filter(|p| p[0].max(p[2]) > p[1].saturating_add(40))
        .count()
}

/// Pixels whose colour differs by more than 24 in a channel.
fn different(a: &[u8], b: &[u8]) -> usize {
    a.chunks(4)
        .zip(b.chunks(4))
        .filter(|(p, q)| p.iter().zip(*q).take(3).any(|(x, y)| x.abs_diff(*y) > 24))
        .count()
}

/// The fan turned by `turn` (radians about y) about its own place, as a node transform.
fn turned_about(rest: [[f32; 4]; 4], turn: f32) -> [[f32; 4]; 4] {
    let (s, c) = turn.sin_cos();
    let [x, z] = [rest[3][0], rest[3][2]];
    // T * R * T^-1, column-major
    [
        [c, 0.0, -s, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [s, 0.0, c, 0.0],
        [x - (c * x + s * z), 0.0, z - (-s * x + c * z), 1.0],
    ]
}

#[test]
fn a_moving_node_draws_and_casts_where_the_clip_puts_it() {
    let (Some(mut moving), Some(mut placed)) = (fan(false, 1, true), fan(false, 1, false)) else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    for _ in 0..4 {
        moving.frame(0.0, None);
        placed.frame(0.0, None);
    }
    let at_rest = moving.frame(0.0, Some("rest")).expect("a picture");
    // (a first run lit the scene from below: fan and ground were one grey, and nothing "moved")
    assert!(
        fan_pixels(&at_rest) > 100,
        "the fan is not seen: {} red pixels",
        fan_pixels(&at_rest)
    );
    let shadows_before = moving.eng.scene.shadow_version;
    // turning: the last frames each move it, up to a quarter turn at t = 1
    for step in 1..10 {
        moving.frame(step as f32 * 0.1, None);
    }
    let turned = moving.frame(1.0, Some("moving")).expect("a picture");
    assert_eq!(
        moving.eng.scene.shadow_version, shadows_before,
        "the cached shadows were redrawn for a moving node"
    );

    let quarter = turned_about(placed.rest, std::f32::consts::FRAC_PI_2);
    placed.eng.scene.set_transform(placed.node, quarter);
    for _ in 0..4 {
        placed.frame(0.0, None);
    }
    let by_hand = placed.frame(0.0, Some("placed")).expect("a picture");

    let pixels = (SIZE * SIZE) as usize;
    let moved = different(&at_rest, &turned);
    let off = different(&turned, &by_hand);
    assert!(
        moved > pixels / 80,
        "the fan and its shadow did not move: {moved} pixels"
    );
    assert!(
        off < pixels / 100,
        "the moving fan is not where the clip puts it: {off} pixels differ"
    );
}

/// Median seconds of a frame while the fan turns, and whether its BLAS stayed as built.
fn turning_cost(n: usize) -> Option<(f64, bool)> {
    let mut fan = fan(true, n, true)?;
    for frame in 0..30 {
        fan.frame(0.0, None);
        if frame > 3 && bloom_shared::renderer::blas_pending() == 0 {
            break;
        }
    }
    assert_eq!(
        bloom_shared::renderer::blas_pending(),
        0,
        "the ray scene is not built"
    );
    let geometry = fan.eng.scene.geometry_version;
    let mut times = Vec::new();
    let mut kept = true;
    for step in 0..40 {
        let tlas = fan.eng.scene.tlas_version;
        let started = std::time::Instant::now();
        fan.frame(step as f32 * 0.05, None);
        times.push(started.elapsed().as_secs_f64());
        kept &= fan.eng.scene.pending_blas_builds.is_empty()
            && fan.eng.scene.geometry_version == geometry
            && fan.eng.scene.nodes.get(fan.node).unwrap().blas.is_some();
        if step > 0 {
            assert_ne!(
                fan.eng.scene.tlas_version, tlas,
                "the TLAS instance did not move"
            );
            assert_eq!(
                fan.eng.renderer.tlas_built_version, fan.eng.scene.tlas_version,
                "the TLAS was not rebuilt"
            );
        }
    }
    times.sort_by(f64::total_cmp);
    Some((times[times.len() / 2], kept))
}

#[test]
fn a_moving_node_costs_the_ray_scene_one_instance_whatever_its_triangles() {
    let (Some((small, small_kept)), Some((large, large_kept))) =
        (turning_cost(1), turning_cost(91))
    else {
        eprintln!("no ray-query device: skipped");
        return;
    };
    assert!(
        small_kept && large_kept,
        "a BLAS was built again for a moving node"
    );
    eprintln!(
        "turning: 12 triangles {:.2} ms, 99372 {:.2} ms",
        small * 1e3,
        large * 1e3
    );
    assert!(
        large < small * 2.0 + 0.004,
        "a moving node of 99372 triangles costs {:.2} ms a frame against {:.2} for 12",
        large * 1e3,
        small * 1e3
    );
}
