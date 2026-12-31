//! `BLOOM_PERF_AB` and `BLOOM_MATERIAL_COST` print the time of one pass beside the frame's
//! (docs/debug-views.md). The variables are read once a process, so each test runs this file again
//! with them set and reads what the engine printed.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::renderer::Renderer;
use std::io::Write;

const SIZE: u32 = 96;
const BOX: u64 = 0x0B0C_5102;
/// The first window's first frame, and the frames of a block (perf_ab.rs).
const FROM: u32 = 8;
const BLOCK: u32 = 320;
/// How many frames the child draws.
const FRAMES: &str = "BLOOM_TEST_PASS_TIME_FRAMES";
const DONE: &str = "pass time child: all frames drawn";

fn shader(color: &str) -> String {
    format!(
        r#"
#include "material_abi.wgsl"
@vertex fn vs_main(v: VertexInput) -> @builtin(position) vec4<f32> {{
    return draw.mvp * vec4<f32>(v.position, 1.);
}}
@fragment fn fs_main() -> OpaqueOut {{
    var out: OpaqueOut;
    out.hdr = vec4<f32>({color}, 1.);
    return out;
}}
"#
    )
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
    let cube = eng.models.gen_mesh_cube(1.5, 1.5, 1.5);
    let mesh = (*eng.models.get(cube).expect("the box").meshes[0]).clone();
    assert!(eng.renderer.cache_model_if_static(BOX, &[mesh]));
    Some(eng)
}

/// What the tests below run in a process of its own: two materials, frame after frame.
#[test]
#[ignore = "run by the other tests of this file"]
fn child() {
    let Some(frames) = std::env::var(FRAMES).ok().and_then(|n| n.parse().ok()) else {
        return;
    };
    let Some(mut eng) = engine() else {
        return;
    };
    let materials = ["1., 0., 0.", "0., 1., 0."].map(|color| {
        let r = &mut eng.renderer;
        r.compile_material(&shader(color)).expect("it compiles")
    });
    assert_eq!(materials, [1, 2], "the handles the tests name");
    for _ in 0..frames {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0., 0., 0., 255.);
        r.begin_mode_3d(0., 0., 5., 0., 0., 0., 0., 1., 0., 45., 0.);
        for (i, material) in materials.into_iter().enumerate() {
            r.submit_material_draw(material, BOX, 0, [i as f32 - 0.5, 0., 0.], 0.6, [1.; 4]);
        }
        eng.end_frame();
        assert!(!eng.profiler.is_enabled());
    }
    eprintln!("{DONE}");
}

/// The lines a child printed with these variables; `None` without a GPU.
fn printed(frames: u32, variables: &[(&str, &str)]) -> Option<Vec<String>> {
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command.args(["--exact", "child", "--ignored", "--nocapture"]);
    for name in ["BLOOM_PERF_AB", "BLOOM_PERF_AB_PASS", "BLOOM_MATERIAL_COST"] {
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

/// How many lines hold `part`.
fn count(lines: &[String], part: &str) -> usize {
    lines.iter().filter(|line| line.contains(part)).count()
}

/// Whether the child's device times passes. If not, it said so once.
fn times_passes(lines: &[String]) -> bool {
    let without = count(lines, "cannot time passes");
    assert!(without <= 1, "{lines:#?}");
    if without == 1 {
        show("this device cannot time passes: the frame's time alone was checked");
    }
    without == 0
}

/// The number after `before` in `line`.
fn number(line: &str, before: &str) -> f64 {
    let rest = line.split_once(before).expect(before).1;
    let number = rest.split_whitespace().next().unwrap();
    number.parse().expect("a number")
}

#[test]
fn the_ab_line_has_the_pass_that_the_off_windows_leave_out() {
    let ab = ("BLOOM_PERF_AB", "skip:hdr_pass");
    let Some(lines) = printed(FROM + BLOCK + 2, &[ab]) else {
        return;
    };
    let line = lines
        .iter()
        .find(|line| line.starts_with("bloom perf-ab skip:hdr_pass: on "));
    let line = line.unwrap_or_else(|| panic!("no line: {lines:#?}"));
    show(line);
    if !times_passes(&lines) {
        assert!(!line.contains("; pass "), "{line}");
        return;
    }
    // every frame counted has its pass time, in a window of the right state
    let (_, pass) = line.split_once("; pass main_hdr_pass ").expect("the pass");
    assert!(number(pass, "on ") > 0.0, "{line}");
    assert_eq!(number(pass, "off "), 0.0, "{line}");
    assert!(pass.contains("(128 + 128 frames)"), "{line}");
}

#[test]
fn a_pass_that_is_not_there_is_said_once_and_none_asks_for_none() {
    let ab = ("BLOOM_PERF_AB", "overlay");
    let frames = FROM + 2 * BLOCK + 2;
    let Some(lines) = printed(frames, &[ab, ("BLOOM_PERF_AB_PASS", "no_such_pass")]) else {
        return;
    };
    assert_eq!(count(&lines, "bloom perf-ab overlay: on "), 2, "{lines:#?}");
    assert_eq!(count(&lines, "; pass "), 0, "{lines:#?}");
    assert_eq!(count(&lines, "no time of the pass no_such_pass"), 1);

    let none = printed(FROM + BLOCK + 2, &[ab, ("BLOOM_PERF_AB_PASS", "none")]);
    let lines = none.expect("the GPU of the run before");
    assert_eq!(count(&lines, "bloom perf-ab overlay: on "), 1, "{lines:#?}");
    assert_eq!(count(&lines, "; pass "), 0, "{lines:#?}");
    assert_eq!(count(&lines, "of the pass"), 0, "{lines:#?}");
}

#[test]
fn the_material_round_is_of_the_named_ones_and_has_the_pass() {
    // a round of two entries: the control and material 1
    let named = ("BLOOM_MATERIAL_COST", "material:1,no_such_material");
    let Some(lines) = printed(FROM + 2 * BLOCK + 2, &[named]) else {
        return;
    };
    assert_eq!(count(&lines, "is named no_such_material;"), 1, "{lines:#?}");
    let first = lines
        .iter()
        .position(|line| line.starts_with("bloom material-cost round 1: "));
    let table = &lines[first.unwrap_or_else(|| panic!("no table: {lines:#?}"))..][..5];
    show(&table.join("\n"));
    assert!(table[0].contains("round 1: 1 materials, "), "{table:#?}");
    let mut rows: Vec<Vec<&str>> = table[2..4]
        .iter()
        .map(|row| row.split_whitespace().collect())
        .collect();
    rows.sort_by_key(|row| row[0] == "control");
    assert_eq!([rows[0][0], rows[1][0]], ["1", "control"], "{table:#?}");
    assert!(table[4].starts_with("Lower bounds"), "{table:#?}");
    let passes = times_passes(&lines);
    assert_eq!(table[0].contains("of its pass main_hdr_pass of "), passes);
    for row in rows {
        // after material, bucket, draws, instances and triangles
        let numbers = row[5..]
            .iter()
            .map_while(|column| column.parse::<f64>().ok());
        assert_eq!(numbers.count(), if passes { 6 } else { 3 }, "{table:#?}");
    }
}
