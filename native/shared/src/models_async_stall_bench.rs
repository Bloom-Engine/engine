//! Where a mid-session model load stops a frame, and how long: `loadModel` in a
//! frame against `loadModelAsync` over frames, on the same large model (many
//! meshes, large PNG textures), with the first frames that draw it.
//!
//! Ignored by default (it renders for timing): run it alone, in release, on a
//! GPU, e.g. `cargo test --release --lib stall_bench -- --ignored --nocapture`.
//! `BLOOM_STALL_DIR` keeps the generated model between runs; `BLOOM_STALL_MESHES`,
//! `BLOOM_STALL_TEXTURES` and `BLOOM_STALL_TEXTURE_SIZE` size it.

use super::*;
use crate::engine::EngineState;
use std::time::Instant;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn engine(width: u32, height: u32) -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..crate::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    if adapter.get_info().device_type == gpu::DeviceType::Cpu {
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        required_features: adapter.features(),
        ..Default::default()
    }))
    .ok()?;
    let mut renderer = Renderer::new_headless(device, queue, width, height);
    renderer.apply_quality_preset(4);
    Some(EngineState::new(renderer))
}

/// A noisy RGBA PNG (noise so it neither compresses nor decodes trivially).
fn noise_png(size: u32, seed: u32) -> Vec<u8> {
    let mut s = seed.wrapping_mul(2_654_435_761).max(1);
    let image = image::RgbaImage::from_fn(size, size, |x, y| {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        let n = (s & 0x3f) as u8;
        image::Rgba([
            ((x / 8) as u8).wrapping_add(n),
            ((y / 8) as u8).wrapping_add(n),
            (seed * 40) as u8 ^ n,
            255,
        ])
    });
    let mut out = std::io::Cursor::new(Vec::new());
    image.write_to(&mut out, image::ImageFormat::Png).unwrap();
    out.into_inner()
}

/// A glb of `meshes` grid meshes (`cols` x `rows` quads each, every one its own
/// geometry) on a grid of nodes, over `textures` PNG materials of `size`.
fn write_big_model(path: &Path, meshes: usize, textures: usize, size: u32) {
    const COLS: u32 = 96;
    const ROWS: u32 = 64;
    let mut bin: Vec<u8> = Vec::new();
    let mut views = Vec::new();
    let mut accessors = Vec::new();
    let mut gl_meshes = Vec::new();
    let mut nodes = Vec::new();
    let push_view = |bin: &mut Vec<u8>, views: &mut Vec<String>, bytes: &[u8]| -> usize {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        views.push(format!(
            r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#,
            bin.len(),
            bytes.len()
        ));
        bin.extend_from_slice(bytes);
        views.len() - 1
    };
    let side = (meshes as f32).sqrt().ceil() as usize;
    for m in 0..meshes {
        let (mut pos, mut nrm, mut uv, mut idx) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let phase = m as f32 * 0.37;
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for j in 0..=ROWS {
            for i in 0..=COLS {
                let (u, v) = (i as f32 / COLS as f32, j as f32 / ROWS as f32);
                let p = [
                    u * 4.0,
                    0.3 * ((u * 9.0 + phase).sin() * (v * 7.0).cos()),
                    v * 4.0,
                ];
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
                p.iter()
                    .for_each(|c| pos.extend_from_slice(&c.to_le_bytes()));
                [0f32, 1., 0.]
                    .iter()
                    .for_each(|c| nrm.extend_from_slice(&c.to_le_bytes()));
                [u, v]
                    .iter()
                    .for_each(|c| uv.extend_from_slice(&c.to_le_bytes()));
            }
        }
        for j in 0..ROWS {
            for i in 0..COLS {
                let a = j * (COLS + 1) + i;
                for q in [a, a + COLS + 1, a + 1, a + 1, a + COLS + 1, a + COLS + 2] {
                    idx.extend_from_slice(&q.to_le_bytes());
                }
            }
        }
        let verts = (COLS + 1) * (ROWS + 1);
        let base = accessors.len();
        let vp = push_view(&mut bin, &mut views, &pos);
        accessors.push(format!(
            r#"{{"bufferView":{vp},"componentType":5126,"count":{verts},"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}}"#,
            lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]
        ));
        let vn = push_view(&mut bin, &mut views, &nrm);
        accessors.push(format!(
            r#"{{"bufferView":{vn},"componentType":5126,"count":{verts},"type":"VEC3"}}"#
        ));
        let vu = push_view(&mut bin, &mut views, &uv);
        accessors.push(format!(
            r#"{{"bufferView":{vu},"componentType":5126,"count":{verts},"type":"VEC2"}}"#
        ));
        let vi = push_view(&mut bin, &mut views, &idx);
        accessors.push(format!(
            r#"{{"bufferView":{vi},"componentType":5125,"count":{},"type":"SCALAR"}}"#,
            COLS * ROWS * 6
        ));
        gl_meshes.push(format!(
            r#"{{"primitives":[{{"attributes":{{"POSITION":{},"NORMAL":{},"TEXCOORD_0":{}}},"indices":{},"material":{}}}]}}"#,
            base,
            base + 1,
            base + 2,
            base + 3,
            m % textures
        ));
        let (x, z) = ((m % side) as f32 * 4.5, (m / side) as f32 * 4.5);
        nodes.push(format!(r#"{{"mesh":{m},"translation":[{x},0,{z}]}}"#));
    }
    let mut images = Vec::new();
    for t in 0..textures {
        let png = noise_png(size, t as u32 + 1);
        let v = push_view(&mut bin, &mut views, &png);
        images.push(format!(r#"{{"bufferView":{v},"mimeType":"image/png"}}"#));
    }
    let textures_json: Vec<String> = (0..textures)
        .map(|t| format!(r#"{{"source":{t}}}"#))
        .collect();
    let materials: Vec<String> = (0..textures)
        .map(|t| format!(r#"{{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":{t}}}}}}}"#))
        .collect();
    let node_list: Vec<String> = (0..meshes).map(|m| m.to_string()).collect();
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[{}]}}],"nodes":[{}],"meshes":[{}],"materials":[{}],"textures":[{}],"images":[{}],"accessors":[{}],"bufferViews":[{}],"buffers":[{{"byteLength":{}}}]}}"#,
        node_list.join(","),
        nodes.join(","),
        gl_meshes.join(","),
        materials.join(","),
        textures_json.join(","),
        images.join(","),
        accessors.join(","),
        views.join(","),
        bin.len()
    );
    let mut json = json.into_bytes();
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let total = 12 + 8 + json.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    std::fs::write(path, out).unwrap();
}

/// The model file, made once; copies under other names so no load shares another's.
fn model_files(n: usize) -> Vec<PathBuf> {
    let dir = std::env::var("BLOOM_STALL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("bloom_stall_bench"));
    std::fs::create_dir_all(&dir).unwrap();
    let meshes = env_usize("BLOOM_STALL_MESHES", 400);
    let textures = env_usize("BLOOM_STALL_TEXTURES", 16);
    let size = env_usize("BLOOM_STALL_TEXTURE_SIZE", 2048) as u32;
    let base = dir.join(format!("big_{meshes}_{textures}_{size}.glb"));
    if !base.exists() {
        let started = Instant::now();
        write_big_model(&base, meshes, textures, size);
        eprintln!(
            "made {} in {:.1} s",
            base.display(),
            started.elapsed().as_secs_f64()
        );
    }
    (0..n)
        .map(|i| {
            let copy = dir.join(format!("big_{meshes}_{textures}_{size}_{i}.glb"));
            if !copy.exists() {
                std::fs::copy(&base, &copy).unwrap();
            }
            copy
        })
        .collect()
}

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}

/// One frame: the game's part (`game`) inside, as a frame callback would run it.
/// Returns (CPU ms of the frame, ms until the GPU finished it too).
fn frame(eng: &mut EngineState, game: impl FnOnce(&mut EngineState)) -> (f64, f64) {
    let started = Instant::now();
    eng.begin_frame();
    game(eng);
    eng.renderer
        .begin_mode_3d(30.0, 25.0, -25.0, 45.0, 0.0, 45.0, 0.0, 1.0, 0.0, 60.0, 0.0);
    eng.end_frame();
    let cpu = ms(started);
    let _ = eng.renderer.device.poll(gpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    (cpu, ms(started))
}

/// Nodes for every mesh of `handle` (deferred while it loads).
fn attach_all(eng: &mut EngineState, handle: f64, meshes: usize) {
    for mi in 0..meshes {
        let node = eng.scene.create_node();
        let EngineState {
            ref mut async_models,
            ref mut scene,
            ref models,
            ..
        } = *eng;
        if async_models.defer_attach(handle, scene, node, mi) {
            continue;
        }
        let Some(model) = models.get(handle) else {
            return;
        };
        let mesh = Arc::clone(&model.meshes[mi]);
        scene.attach_model_mesh(
            node,
            mesh,
            model.mesh_transform(mi),
            model.mesh_cast_shadow(mi),
        );
        scene.set_node_joint(node, model.mesh_joint(mi));
    }
}

/// A warm scene: a small model drawn for some frames so the steady frame is known.
fn warm(eng: &mut EngineState, frames: usize) -> f64 {
    let mut worst = 0f64;
    for i in 0..frames {
        let (cpu, _) = frame(eng, |_| {});
        if i >= frames / 2 {
            worst = worst.max(cpu);
        }
    }
    worst
}

struct Run {
    worst_cpu: f64,
    worst_cpu_frame: usize,
    worst_gpu: f64,
    frames_to_ready: usize,
    steady: f64,
}

fn sync_run(path: &Path, meshes: usize) -> Option<Run> {
    let mut eng = engine(1280, 720)?;
    let steady = warm(&mut eng, 60);
    let (mut worst_cpu, mut worst_frame, mut worst_gpu) = (0f64, 0, 0f64);
    for i in 0..40 {
        let (cpu, gpu) = frame(&mut eng, |eng| {
            if i == 0 {
                let handle = load_sync(eng, path);
                assert!(handle != 0.0);
                attach_all(eng, handle, meshes);
            }
        });
        if cpu > worst_cpu {
            (worst_cpu, worst_frame) = (cpu, i);
        }
        worst_gpu = worst_gpu.max(gpu);
        if i < 4 {
            eprintln!("  sync frame {i}: cpu {cpu:.1} ms, with gpu {gpu:.1} ms");
        }
    }
    Some(Run {
        worst_cpu,
        worst_cpu_frame: worst_frame,
        worst_gpu,
        frames_to_ready: 1,
        steady,
    })
}

fn async_run(path: &Path, meshes: usize, budget_mb: Option<usize>) -> Option<Run> {
    let mut eng = engine(1280, 720)?;
    if let Some(mb) = budget_mb {
        eng.async_models.set_upload_budget(mb << 20);
    }
    if std::env::var("BLOOM_STALL_PROFILE").is_ok() {
        eng.profiler.set_enabled(true);
    }
    let steady = warm(&mut eng, 60);
    let (mut worst_cpu, mut worst_frame, mut worst_gpu) = (0f64, 0, 0f64);
    let mut handle = 0.0;
    let mut ready_at = None;
    let mut i = 0;
    loop {
        let (cpu, gpu) = frame(&mut eng, |eng| {
            if i == 0 {
                handle = request(eng, path);
                assert!(handle != 0.0);
                attach_all(eng, handle, meshes);
            }
        });
        if cpu > worst_cpu {
            (worst_cpu, worst_frame) = (cpu, i);
        }
        worst_gpu = worst_gpu.max(gpu);
        if cpu > 2.0 * steady.max(8.0) {
            eprintln!("  async frame {i}: cpu {cpu:.1} ms, with gpu {gpu:.1} ms");
        }
        if ready_at.is_none() && eng.async_models.is_ready(&eng.models, handle) {
            ready_at = Some(i);
        }
        i += 1;
        if ready_at.is_some_and(|r| i > r + 40) {
            break;
        }
        assert!(i < 20_000, "the load ends");
        // a game's frame at 60 Hz: the threads work meanwhile
        std::thread::sleep(std::time::Duration::from_millis(4));
    }
    Some(Run {
        worst_cpu,
        worst_cpu_frame: worst_frame,
        worst_gpu,
        frames_to_ready: ready_at.unwrap_or(0),
        steady,
    })
}

/// The stages of one load, each on the calling thread as `loadModel` runs them,
/// then the first frames that draw the model.
fn breakdown(path: &Path, meshes: usize) -> Option<()> {
    let mut eng = engine(1280, 720)?;
    eng.profiler.set_enabled(true);
    warm(&mut eng, 30);
    let t = Instant::now();
    // SAFETY: a file this bench wrote, not rewritten meanwhile.
    let (data, _meta) = unsafe { crate::file_map::read_with_metadata(path) }.ok()?;
    let read = ms(t);
    let t = Instant::now();
    let staged = crate::models::load_referenced_cancel(&data, path, &AtomicBool::new(false))?;
    let parse = ms(t);
    let streaming = eng.renderer.texture_streaming_floor();
    let features = eng.renderer.device_features();
    let t = Instant::now();
    let mut decoded = HashMap::new();
    let images: Vec<Tex> = staged
        .textures
        .into_iter()
        .map(|tex| {
            prepare(
                tex,
                path,
                streaming,
                0,
                features,
                &HashSet::new(),
                &mut decoded,
            )
        })
        .collect();
    let decode = ms(t);
    let t = Instant::now();
    let mut shares = ModelShares::default();
    eng.renderer.shared_import_begin();
    let slots: Vec<u32> = images
        .into_iter()
        .map(|tex| commit(tex, &mut eng.renderer, &mut shares).unwrap_or(0))
        .collect();
    eng.renderer.shared_import_end(true);
    let upload = ms(t);
    let t = Instant::now();
    let mut model = staged.model;
    remap_textures(&mut model, &slots);
    model.release_cpu_geometry(&eng.renderer);
    let buffers = ms(t);
    let t = Instant::now();
    let handle = eng.models.models.alloc(model);
    attach_all(&mut eng, handle, meshes);
    let attach = ms(t);
    eprintln!("| stage | ms |\n|---|---|");
    eprintln!("| file read (mapped) | {read:.1} |");
    eprintln!("| glTF parse + vertex build | {parse:.1} |");
    eprintln!("| image decode + mips | {decode:.1} |");
    eprintln!("| texture upload (GPU) | {upload:.1} |");
    eprintln!("| mesh buffers (GPU) | {buffers:.1} |");
    eprintln!("| scene nodes | {attach:.1} |");
    for i in 0..4 {
        let pending_before = eng.scene.pending_blas_builds.len();
        let (cpu, gpu) = frame(&mut eng, |_| {});
        let rows: Vec<String> = eng
            .profiler
            .snapshot()
            .into_iter()
            .take(6)
            .map(|(label, cpu, _)| format!("{label} {cpu:.1}"))
            .collect();
        eprintln!(
            "| draw frame {i} | cpu {cpu:.1}, with gpu {gpu:.1} (BLAS waiting {pending_before}; avg rows: {}) |",
            rows.join(", ")
        );
    }
    Some(())
}

/// The picture `frames` frames after the model shows, the frame's clock fixed.
fn picture_after(eng: &mut EngineState, frames: usize) -> Vec<u8> {
    for i in 0..frames {
        eng.begin_frame();
        eng.renderer
            .begin_mode_3d(30.0, 25.0, -25.0, 45.0, 0.0, 45.0, 0.0, 1.0, 0.0, 60.0, 0.0);
        if i + 1 == frames {
            eng.renderer.screenshot_requested = true;
        }
        eng.end_frame();
    }
    eng.renderer.screenshot_data.take().expect("a picture").2
}

/// Frames drawn after the model shows: past its BLAS builds, one a frame, so the ray scene is whole in both.
const AFTER: usize = 480;

fn sync_picture(path: &Path, meshes: usize) -> Option<Vec<u8>> {
    let mut a = engine(640, 360)?;
    a.set_quality_fixed_timestep(Some(1.0 / 60.0));
    warm(&mut a, 10);
    let handle = load_sync(&mut a, path);
    attach_all(&mut a, handle, meshes);
    Some(picture_after(&mut a, AFTER))
}

/// The mean channel difference and the share of channels more than 8 apart.
fn difference(first: &[u8], second: &[u8]) -> (f64, f64) {
    assert_eq!(first.len(), second.len());
    let diffs: Vec<u32> = first
        .iter()
        .zip(second)
        .map(|(x, y)| u32::from(x.abs_diff(*y)))
        .collect();
    let mean = diffs.iter().map(|&d| f64::from(d)).sum::<f64>() / diffs.len() as f64;
    let far = diffs.iter().filter(|&&d| d > 8).count() as f64 / diffs.len() as f64;
    (mean, far)
}

/// The model loaded with `loadModel` twice and with `loadModelAsync`, drawn the
/// same number of frames after it shows: the difference of the two sync
/// pictures (the renderer's own frame-to-frame noise), and of sync and async.
fn compare_pictures(
    sync_path: &Path,
    again_path: &Path,
    async_path: &Path,
    meshes: usize,
) -> Option<((f64, f64), (f64, f64))> {
    let first = sync_picture(sync_path, meshes)?;
    let again = sync_picture(again_path, meshes)?;
    let mut b = engine(640, 360)?;
    b.set_quality_fixed_timestep(Some(1.0 / 60.0));
    warm(&mut b, 10);
    let handle = request(&mut b, async_path);
    attach_all(&mut b, handle, meshes);
    while !b.async_models.is_ready(&b.models, handle) {
        frame(&mut b, |_| {});
    }
    let second = picture_after(&mut b, AFTER);
    Some((difference(&first, &again), difference(&first, &second)))
}

#[test]
#[ignore = "renders for timing: run alone, in release, on a GPU"]
fn stall_bench() {
    let meshes = env_usize("BLOOM_STALL_MESHES", 400);
    let files = model_files(8);
    let Some(probe) = engine(64, 64) else {
        eprintln!("skipped: no non-CPU GPU adapter");
        return;
    };
    eprintln!(
        "hw_rt {}, streaming {}",
        probe.renderer.hw_rt_enabled,
        probe.renderer.texture_streaming_on()
    );
    drop(probe);
    let only = std::env::var("BLOOM_STALL_ONLY").unwrap_or_default();
    if only.is_empty() {
        eprintln!("breakdown:");
        breakdown(&files[0], meshes);
    }
    let report = |name: &str, run: Option<Run>| {
        if let Some(r) = run {
            eprintln!(
                "{name}: steady {:.1} ms; worst frame cpu {:.1} ms (frame {}), worst with gpu {:.1} ms; ready after {} frames",
                r.steady, r.worst_cpu, r.worst_cpu_frame, r.worst_gpu, r.frames_to_ready
            );
        }
    };
    if only.is_empty() {
        report("sync", sync_run(&files[1], meshes));
    }
    let run = async_run(&files[2], meshes, None);
    let worst = run.as_ref().map(|r| r.worst_cpu);
    report("async", run);
    // no frame stops for the load: the budgets (4 ms of geometry, 64 MB of textures) plus a busy machine's margin
    if std::env::var("BLOOM_STALL_PROFILE").is_err() {
        assert!(
            worst.is_none_or(|w| w < 100.0),
            "an async load stopped a frame {worst:?} ms"
        );
    }
    if only.is_empty() || only == "compare" {
        if let Some(((noise, noise_far), (mean, far))) =
            compare_pictures(&files[4], &files[6], &files[5], meshes)
        {
            eprintln!(
                "picture: sync vs sync mean {noise:.3}, {:.3}% channels over 8; sync vs async mean {mean:.3}, \
                 {:.3}% over 8",
                noise_far * 100.0,
                far * 100.0
            );
            // the golden suite's tolerance (mean 2, outliers 1%); the sync pictures are bit-identical to each other,
            // the async one is not quite (0.77% of channels over 8 in the last run; cause not isolated yet)
            assert!(mean < 2.0 && far < 0.01, "the model draws the same");
        }
    }
    if only.is_empty() {
        report("async 16MB", async_run(&files[3], meshes, Some(16)));
    }
    if only.is_empty() || only == "gpuonly" {
        // setModelCpuGeometry(false): the meshes' buffers made a mesh at a time within the budget
        crate::models::set_cpu_geometry_kept(false);
        let run = async_run(&files[7], meshes, None);
        crate::models::set_cpu_geometry_kept(true);
        report("async, geometry on the GPU alone", run);
    }
}

fn load_sync(eng: &mut EngineState, path: &Path) -> f64 {
    let data = std::fs::read(path).unwrap();
    let EngineState {
        ref mut models,
        ref mut renderer,
        ..
    } = *eng;
    models.load_model_with_textures_from_source_path(&data, path, renderer)
}

fn request(eng: &mut EngineState, path: &Path) -> f64 {
    let EngineState {
        ref mut async_models,
        ref mut models,
        ref mut renderer,
        ..
    } = *eng;
    async_models.request(path, models, renderer)
}
