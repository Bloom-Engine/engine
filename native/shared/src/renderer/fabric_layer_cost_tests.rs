//! What the fabric layer costs, part by part: the whole frame's GPU time with cloth filling a
//! frame of 2048 x 2048, the variant at each level of detail, and the same patch
//! without the layer, all in alternating blocks of one run, so that a busy machine weighs on
//! all of them alike. Times from different runs do not compare. Ignored: it measures, it
//! does not judge.
//!
//! The frame's time is judged, not the scene pass's own row: on a tile-based GPU a pass's
//! timestamps can miss its fragment work. The row and the wall clock are printed beside it, and
//! `the_clock_sees_the_layers_work` shows that the time grows with the work.
//!
//!     FABRIC_COST_LIGHTS=8 cargo test --release --lib fabric_layer::cost_tests -- --ignored --nocapture

use super::*;
use crate::engine::EngineState;
use crate::models::{MaterialAlphaMode, MaterialFabric, MeshData};
use crate::renderer::Vertex3D;

const SIZE: u32 = 2048;
const TEXELS: u32 = 256;
const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// The levels of `set_fabric_detail`, highest first, each with the lamps on their own copy of
/// the light function (as shipped) and with the lamps told apart by a flag inside the one
/// function (the form the copy replaced).
const PARTS: [(&str, u32, bool); 6] = [
    ("level 2, the sun over five facets", 2, false),
    ("level 2, lamps by a flag", 2, true),
    ("level 1, the sun's light at three points", 1, false),
    ("level 1, lamps by a flag", 1, true),
    ("level 0, the layer's reads alone", 0, false),
    ("level 0, lamps by a flag", 0, true),
];

/// The variant of one part: the pipelines are rebuilt when the level or the lamps' form changes.
fn choose(eng: &mut EngineState, level: u32, by_flag: bool) {
    let was = LAMPS_BY_FLAG.swap(by_flag, std::sync::atomic::Ordering::Relaxed);
    if was != by_flag {
        // (a level it is not at, so that the next call rebuilds)
        eng.renderer.set_fabric_detail((level + 1) % 3);
    }
    eng.renderer.set_fabric_detail(level);
}

fn engine() -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::all(),
        ..crate::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    if !adapter.features().contains(gpu::Features::TIMESTAMP_QUERY) {
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        required_features: gpu::Features::TIMESTAMP_QUERY,
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, SIZE, SIZE));
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    r.set_ssao_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    r.set_aerial_perspective_strength(0.0);
    r.set_shadows_enabled(false);
    r.load_env_from_hdr(16, 8, &[0.2; 16 * 8 * 3]);
    r.set_env_intensity(1.0);
    Some(eng)
}

/// A plain weave of rounded yarns, 32 by 32 on the tile, with fuzz and a fitted lobe of
/// plausible numbers (the cost does not depend on them).
fn register(eng: &mut EngineState) {
    let (mut albedo, mut packed, mut normal) = (Vec::new(), Vec::new(), Vec::new());
    for y in 0..TEXELS {
        for x in 0..TEXELS {
            let warp_over = (x / 8 + y / 8) % 2 == 0;
            let across = if warp_over { x % 8 } else { y % 8 } as f32 / 3.5 - 1.0;
            let shade = 120 + ((x / 8 * 7 + y / 8 * 13) % 5) as u8 * 20;
            albedo.extend([shade, shade, shade, 255]);
            packed.extend([200, ((1.0 - across * across) * 255.0) as u8, 200, 255]);
            let slope = 0.6 * across;
            let (nx, ny) = if warp_over {
                (slope, 0.0)
            } else {
                (0.0, slope)
            };
            let nz = (1.0 - nx * nx - ny * ny).sqrt();
            normal.extend([nx, ny, nz].map(|c| ((c * 0.5 + 0.5) * 255.0) as u8));
            normal.push(255);
        }
    }
    let (range, colour) = encode_colour(&albedo, &[]);
    let mut fit = [[0.0f32; 3]; 8];
    for (i, at) in fit.iter_mut().enumerate() {
        let t = i as f32 / 7.0;
        *at = [0.12 + 0.2 * t, -0.6 * t, 0.03 + 0.25 * t];
    }
    let desc = FabricDesc {
        tile_m: 0.04,
        yarns: [32, 32],
        weave_repeat: [2, 2],
        range,
        sheen: [0.8, 0.7, 0.6],
        sheen_roughness: 0.55,
        sheen_fit: Some(fit),
    };
    let maps = FabricMaps {
        size: TEXELS,
        colour: &colour,
        packed: &packed,
        normal: &normal,
    };
    assert_eq!(
        eng.renderer.register_fabric("cost_weave", &desc, &maps),
        Ok(())
    );
}

fn cache(eng: &mut EngineState, handle: u64, fabric: &str) {
    let corner = |x: f32, y: f32| Vertex3D {
        position: [x, y, 0.0],
        normal: [0.0, 0.0, 1.0],
        color: [0.5, 0.4, 0.3, 0.998],
        uv: [0.0, 0.0],
        joints: [0.0; 4],
        weights: [1.0, 0.0, 0.0, 0.0],
        tangent: [1.0, 0.0, 0.0, 1.0],
    };
    let at = [(-0.3, -0.3), (0.3, -0.3), (0.3, 0.3), (-0.3, 0.3)];
    let mesh = MeshData {
        material_name: Some("cost_cloth".into()),
        vertices: at.map(|(x, y)| corner(x, y)).to_vec().into(),
        secondary_tex_coords: Some(at.map(|(x, y)| [x, y]).to_vec()),
        fabric: Some(MaterialFabric::new(fabric, 0.04)),
        indices: vec![0, 1, 2, 0, 2, 3],
        texture_idx: None,
        normal_texture_idx: None,
        metallic_roughness_texture_idx: None,
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: None,
        metallic_factor: 0.0,
        roughness_factor: 0.8,
        emissive_factor: [0.0; 3],
        alpha_mode: MaterialAlphaMode::Opaque,
        alpha_cutoff: 0.0,
        alpha_coverage_mips: false,
        double_sided: true,
        transmission: Default::default(),
        layered_pbr: Default::default(),
        texture_params: Default::default(),
        morph: None,
    };
    assert!(eng.renderer.cache_model_if_static(handle, &[mesh]));
}

/// The mean time of a frame over a block of them, in milliseconds, from three clocks: the whole
/// frame's GPU time, the scene pass's row, and the wall clock with the GPU waited for.
fn block(eng: &mut EngineState, handle: u64, lights: usize, frames: usize) -> [f64; 3] {
    eng.profiler.set_enabled(false);
    eng.profiler.set_enabled(true);
    let finish = |eng: &EngineState| {
        let _ = eng.renderer.device.poll(gpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
    };
    finish(eng);
    let start = std::time::Instant::now();
    for _ in 0..frames {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 24.0, 0.0);
        r.set_directional_light(0.5, 0.0, 0.866, 255.0, 255.0, 255.0, 3.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.0);
        for i in 0..lights {
            let a = i as f32 / lights.max(1) as f32 * std::f32::consts::TAU;
            r.add_point_light(0.3 * a.cos(), 0.3 * a.sin(), 0.25, 3.0, 1.0, 0.9, 0.8, 0.2);
        }
        r.set_joint_matrices_scaled(0x10_0001, &[IDENTITY], 1.0, [0.0; 3], 0.0, 1.0);
        r.draw_model_cached_skinned(handle, [0.0; 3], 1.0, [1.0, 1.0, 1.0, 1.0]);
        eng.end_frame();
    }
    finish(eng);
    let wall = start.elapsed().as_secs_f64() * 1000.0 / frames as f64;
    let frame = eng.profiler.avg_frame_gpu_us() / 1000.0;
    let rows = eng.profiler.snapshot();
    let row = rows
        .iter()
        .find_map(|(label, _, gpu)| (*label == "main_hdr_pass").then_some((*gpu)?))
        .expect("the scene pass's GPU time")
        / 1000.0;
    [frame, row, wall]
}

const CLOCKS: [&str; 3] = ["whole frame", "pass row", "wall clock"];
/// A quarter of a 2560 x 1440 frame, as a part of this one.
const QUARTER_1440P: f64 = 921_600.0 / (SIZE as f64 * SIZE as f64);

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0
}

#[test]
#[ignore = "a measurement: FABRIC_COST_LIGHTS, FABRIC_COST_ROUNDS, FABRIC_COST_FRAMES"]
fn what_the_layer_costs_part_by_part() {
    let number = |name: &str, or: usize| {
        std::env::var(name).map_or(or, |v| v.parse().expect("a whole number"))
    };
    let lights = number("FABRIC_COST_LIGHTS", 8);
    let rounds = number("FABRIC_COST_ROUNDS", 8);
    let frames = number("FABRIC_COST_FRAMES", 40);
    let Some(mut eng) = engine() else {
        println!("no GPU timestamps here: nothing measured");
        return;
    };
    register(&mut eng);
    cache(&mut eng, 1, "cost_weave");
    cache(&mut eng, 2, "not registered");
    block(&mut eng, 1, lights, frames);
    block(&mut eng, 2, lights, frames);
    // each round: every part and the plain patch once, starting one further on each time
    let mut times = vec![vec![[0.0; 3]; PARTS.len() + 1]; rounds];
    for (round, row) in times.iter_mut().enumerate() {
        for step in 0..=PARTS.len() {
            let which = (step + round) % (PARTS.len() + 1);
            row[which] = if which == PARTS.len() {
                block(&mut eng, 2, lights, frames)
            } else {
                choose(&mut eng, PARTS[which].1, PARTS[which].2);
                block(&mut eng, 1, lights, frames)
            };
        }
    }
    println!(
        "{lights} lamps and the sun, {} million pixels of cloth",
        (SIZE * SIZE / 10000) as f64 / 100.0
    );
    for (clock, name) in CLOCKS.iter().enumerate() {
        let of = |part: usize, round: &Vec<[f64; 3]>| round[part][clock];
        let mut plain: Vec<f64> = times.iter().map(|r| of(PARTS.len(), r)).collect();
        println!("{name}: the plain patch {:.2} ms", median(&mut plain));
        for (part, (what, _, _)) in PARTS.iter().enumerate() {
            let over = |r: &Vec<[f64; 3]>| of(part, r) - of(PARTS.len(), r);
            let mut ms: Vec<f64> = times.iter().map(over).collect();
            let mut share: Vec<f64> = times.iter().map(|r| over(r) / of(PARTS.len(), r)).collect();
            let m = median(&mut ms);
            println!(
                "  {what}: {m:.2} ms over the plain patch ({:.2} to {:.2}), {:.2} of its time; \
                 {:.2} ms on a quarter of a 1440p frame",
                ms[0],
                ms[ms.len() - 1],
                median(&mut share),
                m * QUARTER_1440P
            );
        }
    }
}

/// Asked before any frame, `fabrics_ready` starts the compile, and comes true; a new level starts
/// it again.
#[test]
fn the_fabrics_say_when_they_can_be_drawn() {
    let Some(mut eng) = engine() else { return };
    assert!(eng.renderer.fabrics_ready(), "nothing registered");
    register(&mut eng);
    for level in [2, 1] {
        eng.renderer.set_fabric_detail(level);
        let start = std::time::Instant::now();
        while !eng.renderer.fabrics_ready() {
            assert!(start.elapsed().as_secs() < 120, "never ready");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        println!("level {level}: ready after {:?}", start.elapsed());
    }
}

fn wait_until_ready(eng: &mut EngineState) {
    let start = std::time::Instant::now();
    while !eng.renderer.fabrics_ready() {
        assert!(start.elapsed().as_secs() < 240, "never ready");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// A figure that fades between its mesh levels leaves the depth prepass, and its cloth takes other
/// pipelines: those are compiled with the rest, and once more after a model skinned round its own
/// centres made all of them new, then with the twins that such a garment is drawn with.
#[test]
fn a_fading_garment_finds_its_shaders_compiled() {
    // Past libtest, which keeps the prints of a test that passes.
    let say = |line: &str| {
        use std::io::Write;
        let _ = writeln!(std::io::stderr(), "fading garment: {line}");
    };
    let Some(mut eng) = engine() else {
        say("skipped, no GPU with timestamps here");
        return;
    };
    register(&mut eng);
    wait_until_ready(&mut eng);
    let r = &mut eng.renderer;
    let ways: &[f32] = match r.fabric_level_by_size() {
        true => &[1.0, 0.5, 0.0],
        false => &[1.0],
    };
    let prepass = crate::renderer::scene_pass::depth_prepass_draws_default();
    let passes: &[bool] = if prepass { &[true, false] } else { &[false] };
    let forms = passes.len() * ways.len() * 2;
    let compiled = |r: &Renderer, centred: bool| {
        let full = crate::renderer::vertex_formats::VertexLayout::Full96;
        for &prepassed in passes {
            for &fine in ways {
                for lamps in [false, true] {
                    let pipeline = r.fabric_pipeline(lamps, fine, prepassed).get(full);
                    let built = match centred {
                        true => pipeline.cor_built(),
                        false => pipeline.is_built(),
                    };
                    assert!(
                        built,
                        "prepassed {prepassed}, fine {fine}, lamps {lamps}, centred {centred}"
                    );
                }
            }
        }
    };
    assert_eq!(r.fabrics_drawn_with().len(), forms, "and nothing else");
    compiled(r, false);

    r.enable_center_pipelines();
    r.fabric_layer.note_centred();
    // Before `fabrics_ready` starts them: after it some could be compiled already.
    let built = r.fabrics_drawn_with().iter().any(|p| p.is_built());
    assert!(!built, "all of them are new");
    wait_until_ready(&mut eng);
    let r = &eng.renderer;
    assert_eq!(r.fabrics_drawn_with().len(), 2 * forms);
    compiled(r, false);
    compiled(r, true);
    say(&format!("ran, {forms} forms"));
}

#[test]
#[ignore = "a measurement: shows that the clocks above grow with the layer's work"]
fn the_clock_sees_the_layers_work() {
    const TIMES: [u32; 5] = [1, 4, 8, 16, 32];
    let Some(mut eng) = engine() else {
        println!("no GPU timestamps here: nothing measured");
        return;
    };
    register(&mut eng);
    cache(&mut eng, 1, "cost_weave");
    block(&mut eng, 1, 8, 20);
    let mut seen = vec![[[0.0; 3]; TIMES.len()]; 4];
    for round in &mut seen {
        for (n, times) in TIMES.iter().enumerate() {
            READ_TIMES.store(*times, std::sync::atomic::Ordering::Relaxed);
            // (a level it is not at, so that the pipelines are built anew)
            eng.renderer.set_fabric_detail(0);
            eng.renderer.set_fabric_detail(1);
            block(&mut eng, 1, 8, 4);
            round[n] = block(&mut eng, 1, 8, 20);
        }
    }
    READ_TIMES.store(1, std::sync::atomic::Ordering::Relaxed);
    for (clock, name) in CLOCKS.iter().enumerate() {
        let line: Vec<String> = TIMES
            .iter()
            .enumerate()
            .map(|(n, times)| {
                let mut v: Vec<f64> = seen.iter().map(|r| r[n][clock]).collect();
                format!("x{times} {:.2} ms", median(&mut v))
            })
            .collect();
        println!(
            "level 1, the layer read again and again, {name}: {}",
            line.join(", ")
        );
    }
}
