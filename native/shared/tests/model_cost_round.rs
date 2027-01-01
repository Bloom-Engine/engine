//! `model:<file>` and `model_material:<name>` in `BLOOM_SKIP`, `BLOOM_PERF_AB` and
//! `BLOOM_MATERIAL_COST` (docs/debug-views.md), with models loaded from files: at once, and by
//! `loadModelAsync` with nothing kept on the CPU. The variables are read once a process, so each
//! test runs this file again with them set and reads what the engine printed.
#![cfg(feature = "models3d")]

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::set_cpu_geometry_kept;
use bloom_shared::renderer::Renderer;
use serde_json::json;
use std::io::Write;

const SIZE: u32 = 96;
/// The first window's first frame, and the frames of a block (perf_ab.rs).
const FROM: u32 = 8;
const BLOCK: u32 = 320;
/// How many frames the child draws.
const FRAMES: &str = "BLOOM_TEST_MODEL_COST_FRAMES";
const DONE: &str = "model cost child: all frames drawn";

/// Two triangles beside each other, each of its own material.
fn glb(materials: [&str; 2]) -> Vec<u8> {
    let mut binary = Vec::<u8>::new();
    for left in [-1.0f32, 0.1] {
        for [x, y] in [[0.0f32, -0.5f32], [0.9, -0.5], [0.0, 0.5]] {
            binary.extend(bytemuck::cast_slice(&[left + x, y, 0.0]));
        }
    }
    let mut document = json!({
        "asset":{"version":"2.0"}, "scene":0, "scenes":[{"nodes":[0]}], "nodes":[{"mesh":0}],
        "materials":materials.map(|name| json!({"name":name,"emissiveFactor":[1.0,0.5,0.2]})),
        "meshes":[{"primitives":[
            {"material":0,"attributes":{"POSITION":0}},
            {"material":1,"attributes":{"POSITION":1}}
        ]}],
        "buffers":[{"byteLength":binary.len()}],
        "bufferViews":[
            {"buffer":0,"byteOffset":0,"byteLength":36},
            {"buffer":0,"byteOffset":36,"byteLength":36}
        ],
        "accessors":[
            {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3",
                "min":[-1.0,-0.5,0.0],"max":[-0.1,0.5,0.0]},
            {"bufferView":1,"componentType":5126,"count":3,"type":"VEC3",
                "min":[0.1,-0.5,0.0],"max":[1.0,0.5,0.0]}
        ]
    })
    .to_string()
    .into_bytes();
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
        required_features: adapter.features() & gpu::Features::TIMESTAMP_QUERY,
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, SIZE, SIZE));
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_ssao_enabled(false);
    r.set_ssr_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    r.set_shadows_enabled(false);
    Some(eng)
}

/// `figure.glb` loaded at once and `crate.glb` by `loadModelAsync`, without geometry on the CPU.
fn load(eng: &mut EngineState) -> [f64; 2] {
    let folder = std::env::temp_dir().join(format!("bloom-model-cost-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let figure = folder.join("figure.glb");
    let data = glb(["skin", "cloth"]);
    std::fs::write(&figure, &data).unwrap();
    let at_once =
        eng.models
            .load_model_with_textures_from_source_path(&data, &figure, &mut eng.renderer);
    set_cpu_geometry_kept(false);
    let box_file = folder.join("crate.glb");
    std::fs::write(&box_file, glb(["wood", "iron"])).unwrap();
    let in_frames = eng
        .async_models
        .request(&box_file, &mut eng.models, &mut eng.renderer);
    assert!(at_once != 0.0 && in_frames != 0.0);
    let started = std::time::Instant::now();
    while !eng.async_models.is_ready(&eng.models, in_frames) {
        assert!(started.elapsed().as_secs() < 60, "the model never came in");
        eng.async_models
            .pump(&mut eng.models, &mut eng.renderer, &mut eng.scene);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let _ = std::fs::remove_dir_all(&folder);
    [at_once, in_frames]
}

/// What the tests below run in a process of its own: two models, frame after frame.
#[test]
#[ignore = "run by the other tests of this file"]
fn child() {
    let Some(frames) = std::env::var(FRAMES).ok().and_then(|n| n.parse().ok()) else {
        return;
    };
    let Some(mut eng) = engine() else {
        return;
    };
    let models = load(&mut eng);
    for _ in 0..frames {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0., 0., 0., 255.);
        r.begin_mode_3d(0., 0., 5., 0., 0., 0., 0., 1., 0., 45., 0.);
        for (model, y) in models.into_iter().zip([-0.6, 0.6]) {
            let data = eng.models.get(model).expect("the model");
            assert!(eng.renderer.cache_model_data(model.to_bits(), data));
            eng.renderer
                .draw_model_cached(model.to_bits(), [0., y, 0.], 1., [1.; 4]);
        }
        eng.end_frame();
    }
    eprintln!("{DONE}");
}

/// The engine's lines a child printed with these variables; `None` without a GPU.
fn printed(frames: u32, variables: &[(&str, &str)]) -> Option<Vec<String>> {
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command.args(["--exact", "child", "--ignored", "--nocapture"]);
    for name in [
        "BLOOM_SKIP",
        "BLOOM_PERF_AB",
        "BLOOM_PERF_AB_PASS",
        "BLOOM_MATERIAL_COST",
    ] {
        command.env_remove(name);
    }
    let output = command
        .env(FRAMES, frames.to_string())
        .env("BLOOM_GPU_TIME", "1")
        .env("BLOOM_PERF_AB_FROM", FROM.to_string())
        .envs(variables.iter().copied())
        .output()
        .expect("the child runs");
    let text = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(output.status.success(), "{text}");
    if !text.contains(DONE) {
        show("skip: no GPU device");
        return None;
    }
    let lines = text.lines().filter(|line| !line.starts_with("bloom gpu:"));
    Some(lines.map(str::to_string).collect())
}

/// Into the log of a passing run too, where the test harness keeps `eprintln!` back.
fn show(text: &str) {
    let _ = writeln!(std::io::stderr(), "{text}");
}

const UNMATCHED: &str = "bloom material-cost: NOT MEASURED, no such name has drawn: ";

/// How many lines hold `part`.
fn count(lines: &[String], part: &str) -> usize {
    lines.iter().filter(|line| line.contains(part)).count()
}

#[test]
fn the_names_survive_loading_and_an_unknown_one_is_said_once() {
    let skip = "model:figure,model_material:iron,model_material:crate/skin,model:barn";
    let Some(lines) = printed(FROM + 20, &[("BLOOM_SKIP", skip)]) else {
        return;
    };
    assert_eq!(count(&lines, "bloom model_material #"), 4, "{lines:#?}");
    for (name, left_out) in [
        ("figure.glb/skin", true),
        ("figure.glb/cloth", true),
        ("crate.glb/wood", false),
        ("crate.glb/iron", true),
    ] {
        let line = lines.iter().find(|line| line.contains(name)).expect(name);
        show(line);
        assert!(line.contains(&format!("{name}, opaque, static, of model #")));
        assert_eq!(line.ends_with(" (left out)"), left_out, "{line}");
    }
    let unknown = "is named model_material:crate/skin, model:barn;";
    assert_eq!(count(&lines, unknown), 1, "{lines:#?}");
    assert_eq!(count(&lines, "bloom model-cost:"), 1, "{lines:#?}");
}

/// No round and no `BLOOM_PERF_AB`, so no result will ever carry the names.
#[test]
fn a_skipped_name_that_means_nothing_is_repeated() {
    let skip = ("BLOOM_SKIP", "model:figur,material:grass");
    let Some(lines) = printed(FROM + BLOCK + 2, &[skip]) else {
        return;
    };
    let line = format!("{UNMATCHED}material:grass, model:figur (did you mean model:figure?)");
    assert_eq!(count(&lines, &line), 1, "{lines:#?}");
    show(&format!("cost names: {line}"));
}

#[test]
fn without_the_tags_nothing_is_said_of_models() {
    let skip = ("BLOOM_SKIP", "material:figure");
    let Some(lines) = printed(FROM + 20, &[skip]) else {
        return;
    };
    assert_eq!(count(&lines, "bloom model"), 0, "{lines:#?}");
}

#[test]
fn the_ab_line_is_of_a_model_material() {
    let tag = "skip:model_material:cloth";
    let variables = [("BLOOM_PERF_AB", tag), ("BLOOM_SKIP", "model:barn")];
    let Some(lines) = printed(FROM + BLOCK + 2, &variables) else {
        return;
    };
    let line = lines
        .iter()
        .find(|line| line.starts_with(&format!("bloom perf-ab {tag}: on ")));
    show(line.unwrap_or_else(|| panic!("no line: {lines:#?}")));
    assert_eq!(count(&lines, "(left out in the off windows)"), 1);
    // once at the end of the warm-up, and once after the result
    assert_eq!(count(&lines, "bloom model-cost:"), 1, "{lines:#?}");
    let missing = format!("{UNMATCHED}model:barn");
    assert_eq!(count(&lines, &missing), 1, "{lines:#?}");
    let at = lines
        .iter()
        .position(|line| line.starts_with("bloom perf-ab "));
    assert_eq!(lines[at.unwrap() + 1], missing, "{lines:#?}");
    show(&format!("cost names: {missing}"));
}

#[test]
fn the_round_is_over_models_and_their_materials() {
    // the control, a whole model, and the two materials of the other
    let named = "model:crate,model_material:figure/*,model:barn,grass";
    let Some(lines) = printed(FROM + 4 * BLOCK + 2, &[("BLOOM_MATERIAL_COST", named)]) else {
        return;
    };
    assert_eq!(count(&lines, "is named model:barn;"), 1, "{lines:#?}");
    let first = lines
        .iter()
        .position(|line| line.starts_with("bloom material-cost round 1: 3 entries, "));
    let table = &lines[first.unwrap_or_else(|| panic!("no table: {lines:#?}"))..][..8];
    show(&table.join("\n"));
    let rows = &table[2..6];
    for (columns, source) in [
        (["model", "all", "2", "2", "2"], "crate.glb #"),
        (["model", "opaque", "1", "1", "1"], "figure.glb/skin #"),
        (["model", "opaque", "1", "1", "1"], "figure.glb/cloth #"),
        (["control", "-", "-", "-", "-"], "nothing left out"),
    ] {
        let row = rows.iter().find(|row| row.contains(source)).expect(source);
        let found: Vec<&str> = row.split_whitespace().take(5).collect();
        assert_eq!(found, columns, "{table:#?}");
        let first_ms = row.split_whitespace().nth(5).unwrap();
        assert!(first_ms.parse::<f64>().is_ok(), "{row}");
    }
    assert!(table[6].starts_with("Lower bounds"), "{table:#?}");
    assert!(table[7].starts_with("A model left out"), "{table:#?}");
    let missing = format!("{UNMATCHED}material:grass, model:barn");
    let after = lines.get(first.unwrap() + 8);
    assert_eq!(after, Some(&missing), "{lines:#?}");
    assert_eq!(count(&lines, UNMATCHED), 1, "{lines:#?}");
    show(&format!("cost names: {missing}"));
}
