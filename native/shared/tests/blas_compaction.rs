//! The static meshes' acceleration structures are compacted once built (scene/blas_compaction.rs):
//! their memory falls and the old ones are freed, with nothing else to be seen of it: the same
//! picture, the same scene version, whatever becomes of a mesh while it waits.
//!
//! Each test prints `ran:` or `skip:` with what it found: a machine without ray queries (CI's Macs
//! may have none) passes them having run only the one about that.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::gpu::memory::{self, Kind};
use bloom_shared::renderer::{blas_pending, Renderer, Vertex3D};
use bloom_shared::scene::StaticBlasMemory;
use std::sync::{Mutex, MutexGuard};

const BUDGET: u64 = 32 << 20;

/// The counts of memory are the process's: one test at a time.
fn one() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    ONE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn engine_with(rays: bool, (w, h): (u32, u32), budget: u64) -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    let ray_query = gpu::Features::EXPERIMENTAL_RAY_QUERY;
    if rays && !adapter.features().contains(ray_query) {
        return None;
    }
    let features = if rays {
        adapter.features()
    } else {
        adapter.features() - ray_query
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_features: features,
        required_limits: adapter.limits(),
        experimental_features: unsafe { gpu::ExperimentalFeatures::enabled() },
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, w, h));
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    eng.scene.set_blas_compaction_budget(budget);
    eng.renderer.set_ssgi_enabled(true);
    (eng.renderer.hw_rt_enabled == rays).then_some(eng)
}

/// An engine that traces rays, or the test's `skip:` line.
fn engine(test: &str, budget: u64) -> Option<EngineState> {
    let eng = engine_with(true, (96, 96), budget);
    if eng.is_none() {
        eprintln!("skip: {test}: no ray queries on this device");
    }
    eng
}

/// A square of `2 n n` triangles with some relief; `seed` makes its geometry its own.
fn sheet(n: u32, size: f32, seed: f32) -> (Vec<Vertex3D>, Vec<u32>) {
    let row = n + 1;
    let vertices = (0..row * row).map(|i| {
        let (u, v) = ((i % row) as f32 / n as f32, (i / row) as f32 / n as f32);
        Vertex3D {
            position: [
                (u - 0.5) * size,
                ((u * 9.0 + seed).sin() * (v * 7.0).cos()) * 0.2,
                (v - 0.5) * size,
            ],
            normal: [0.0, 1.0, 0.0],
            color: [0.8, 0.5 + 0.3 * u, 0.4, 1.0],
            uv: [u, v],
            joints: [0.0; 4],
            weights: [0.0; 4],
            tangent: [1.0, 0.0, 0.0, 1.0],
        }
    });
    let indices = (0..n * n).flat_map(|i| {
        let a = i / n * row + i % n;
        let b = a + row;
        [a, b + 1, a + 1, a, b, b + 1]
    });
    (vertices.collect(), indices.collect())
}

fn add(eng: &mut EngineState, n: u32, seed: f32, at: [f32; 3]) -> f64 {
    let (vertices, indices) = sheet(n, 2.0, seed);
    let node = eng.scene.create_node();
    eng.scene.update_geometry(node, vertices, indices);
    let mut place = [[0.0; 4]; 4];
    (0..4).for_each(|i| place[i][i] = 1.0);
    place[3][..3].copy_from_slice(&at);
    eng.scene.set_transform(node, place);
    node
}

fn frame(eng: &mut EngineState) {
    eng.begin_frame();
    eng.renderer
        .begin_mode_3d(0.0, 4.0, 5.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 50.0, 0.0);
    eng.renderer
        .add_directional_light(-0.4, -1.0, -0.3, 1.0, 1.0, 1.0, 2.0);
    eng.end_frame();
}

/// Frames until nothing waits to be built or compacted, and how many.
fn settle(eng: &mut EngineState) -> usize {
    for frames in 1..=600 {
        frame(eng);
        if blas_pending() == 0 && eng.scene.static_blas_memory().waiting == 0 {
            return frames;
        }
    }
    panic!(
        "still waiting after 600 frames: {:?}",
        eng.scene.static_blas_memory()
    );
}

/// The structures the scene no longer names are freed: what the backend counts is what it names.
fn assert_the_old_are_freed(eng: &mut EngineState) {
    let named = eng.scene.static_blas_memory().bytes as i64;
    if !memory::counted() {
        return;
    }
    for _ in 0..20 {
        if memory::live(Kind::Blas) == named {
            return;
        }
        frame(eng);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    panic!(
        "{} bytes of BLASes live, {named} named by the scene",
        memory::live(Kind::Blas)
    );
}

/// A device whose structures get smaller (the software ones' do not).
fn compacts(test: &str, m: StaticBlasMemory) -> bool {
    if m.compacted == 0 {
        eprintln!("skip: {test}: this device's structures get no smaller: {m:?}");
    }
    m.compacted > 0
}

#[test]
fn a_still_scene_is_compacted_without_a_new_scene_version() {
    let _one = one();
    let test = "a still scene";
    let Some(mut eng) = engine(test, BUDGET) else {
        return;
    };
    // Four meshes; two nodes more share the first one's.
    for i in 0..6 {
        let mesh = if i < 4 { i } else { 0 };
        add(&mut eng, 100, mesh as f32, [i as f32 - 2.5, 0.0, 0.0]);
    }
    let mut before = 0;
    let mut version = None;
    let mut frames = 0;
    for i in 1..=600 {
        frame(&mut eng);
        let m = eng.scene.static_blas_memory();
        before = before.max(m.bytes);
        if i > 1 && blas_pending() == 0 {
            // Built: nothing in the scene changes from here on, though compaction goes on.
            let v = *version.get_or_insert(eng.scene.tlas_version);
            assert_eq!(eng.scene.tlas_version, v, "compaction raised the version");
            assert_eq!(eng.renderer.tlas_built_version, v);
            if m.waiting == 0 {
                frames = i;
                break;
            }
        }
    }
    assert!(
        frames > 0,
        "never done: {:?}",
        eng.scene.static_blas_memory()
    );
    let m = eng.scene.static_blas_memory();
    if !compacts(test, m) {
        return;
    }
    assert_eq!((m.count, m.compacted), (4, 4), "{m:?}");
    assert_eq!(m.compacted_before, before);
    assert!(m.bytes * 10 < before * 8, "{before} -> {m:?}");
    assert_the_old_are_freed(&mut eng);
    // Done: a still scene builds nothing more.
    let builds = eng.renderer.ray_scene_builds().built;
    (0..40).for_each(|_| frame(&mut eng));
    assert_eq!(eng.renderer.ray_scene_builds().built, builds);
    // A node that joins later takes the compacted structure of its geometry.
    add(&mut eng, 100, 2.0, [0.0, 0.0, 2.0]);
    settle(&mut eng);
    assert_eq!(eng.scene.static_blas_memory(), m);
    eprintln!(
        "ran: {test}: {before} -> {} bytes in {frames} frames",
        m.bytes
    );
}

#[test]
fn the_pictures_are_the_same_with_and_without() {
    let _one = one();
    for (what, path_traced) in [("SSGI", false), ("path traced", true)] {
        let shot = |budget: u64| -> Option<(Vec<u8>, StaticBlasMemory)> {
            let mut eng = engine(what, budget)?;
            if path_traced {
                eng.renderer.set_path_tracing(2);
                eng.renderer.set_path_tracing_seed(7);
            }
            for i in 0..4 {
                let h = i as f32;
                add(&mut eng, 60, h, [h - 1.5, h * 0.4, h * 0.3 - 1.0]);
            }
            // The copies come while the histories fill, and the picture well after them.
            (0..60).for_each(|_| frame(&mut eng));
            eng.renderer.screenshot_requested = true;
            frame(&mut eng);
            let (_, _, picture) = eng.renderer.screenshot_data.take().expect("a picture");
            Some((picture, eng.scene.static_blas_memory()))
        };
        let Some((off, none)) = shot(0) else {
            return;
        };
        assert_eq!((none.compacted, none.waiting), (0, 0), "off: {none:?}");
        assert!(
            off.chunks_exact(4).any(|p| p != &off[..4]),
            "an empty picture"
        );
        let (again, _) = shot(0).expect("the same device");
        let (on, m) = shot(BUDGET).expect("the same device");
        if !compacts(what, m) {
            return;
        }
        let differ = |a: &[u8], b: &[u8]| {
            let pixels = a.chunks_exact(4).zip(b.chunks_exact(4));
            pixels.filter(|(a, b)| a != b).count()
        };
        eprintln!(
            "ran: {what}: {} pixels differ with compaction, {} between two runs without; {m:?}",
            differ(&off, &on),
            differ(&off, &again)
        );
        assert_eq!(differ(&off, &again), 0, "{what} is not repeatable");
        assert_eq!(differ(&off, &on), 0, "{what} differs with compaction");
    }
}

#[test]
fn meshes_removed_and_replaced_while_they_wait() {
    let _one = one();
    let test = "removed and replaced";
    let Some(mut eng) = engine(test, BUDGET) else {
        return;
    };
    eng.renderer.set_blas_build_triangle_budget(1 << 20, None);
    let kept = add(&mut eng, 100, 0.0, [0.0; 3]);
    let gone = add(&mut eng, 100, 1.0, [1.0, 0.0, 0.0]);
    let replaced = add(&mut eng, 100, 2.0, [2.0, 0.0, 0.0]);
    let shared = add(&mut eng, 100, 3.0, [3.0, 0.0, 0.0]);
    let sharing = add(&mut eng, 100, 3.0, [4.0, 0.0, 0.0]);
    let mut waited = eng.scene.static_blas_memory().waiting;
    for _ in 0..3 {
        frame(&mut eng);
        waited = waited.max(eng.scene.static_blas_memory().waiting);
        if waited > 0 {
            break;
        }
    }
    assert!(waited > 0, "nothing ever waited");
    eng.scene.destroy_node(gone);
    eng.scene.destroy_node(sharing);
    let (vertices, indices) = sheet(60, 2.0, 9.0);
    eng.scene.update_geometry(replaced, vertices, indices);
    settle(&mut eng);
    let m = eng.scene.static_blas_memory();
    assert_eq!(m.count, 3, "{m:?}");
    if !compacts(test, m) {
        return;
    }
    assert_eq!(m.compacted, 3, "{m:?}");
    assert_the_old_are_freed(&mut eng);
    // The ray scene freed while meshes wait, and back.
    let (vertices, indices) = sheet(80, 2.0, 11.0);
    eng.scene.update_geometry(kept, vertices, indices);
    frame(&mut eng);
    eng.renderer.set_ray_scene(false);
    frame(&mut eng);
    assert_eq!(eng.scene.static_blas_memory(), StaticBlasMemory::default());
    assert_the_old_are_freed(&mut eng);
    eng.renderer.set_ray_scene(true);
    settle(&mut eng);
    let m = eng.scene.static_blas_memory();
    assert_eq!((m.count, m.compacted), (3, 3), "{m:?}");
    eng.scene.destroy_node(shared);
    settle(&mut eng);
    assert_eq!(eng.scene.static_blas_memory().count, 2);
    assert_the_old_are_freed(&mut eng);
    eprintln!("ran: {test}: {m:?}");
}

/// As a streamed world does: every frame a tile of meshes comes, and one goes, some of them before
/// their turn and some with a geometry that was here before.
#[test]
fn tiles_that_come_and_go() {
    let _one = one();
    let test = "tiles";
    let Some(mut eng) = engine(test, 1 << 20) else {
        return;
    };
    eng.renderer.set_blas_build_triangle_budget(100_000, None);
    let mut tiles = std::collections::VecDeque::new();
    let mut most = 0;
    for i in 0..120 {
        let tile: Vec<f64> = (0..3)
            .map(|k| {
                let seed = (i % 17 * 3 + k) as f32;
                add(&mut eng, 50, seed, [k as f32, 0.0, (i % 5) as f32])
            })
            .collect();
        tiles.push_back(tile);
        // (a tile lives 2 to 9 frames)
        while tiles.len() > 2 + i % 8 {
            for node in tiles.pop_front().unwrap_or_default() {
                eng.scene.destroy_node(node);
            }
        }
        frame(&mut eng);
        most = most.max(eng.scene.static_blas_memory().compacted);
    }
    settle(&mut eng);
    let m = eng.scene.static_blas_memory();
    if !compacts(test, m) {
        return;
    }
    assert_eq!(m.compacted, m.count, "{m:?}");
    assert_the_old_are_freed(&mut eng);
    eprintln!("ran: {test}: up to {most} compacted while they came and went, then {m:?}");
}

#[test]
fn nothing_happens_without_ray_queries() {
    let _one = one();
    let Some(mut eng) = engine_with(false, (96, 96), BUDGET) else {
        eprintln!("skip: without ray queries: no GPU device");
        return;
    };
    add(&mut eng, 60, 0.0, [0.0; 3]);
    (0..10).for_each(|_| frame(&mut eng));
    assert_eq!(eng.scene.static_blas_memory(), StaticBlasMemory::default());
    eprintln!("ran: without ray queries: no BLAS, nothing waits");
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(f64::NAN)
}

/// A measurement, run by name and alone:
///
///     cargo test --release --test blas_compaction what_it_costs -- --ignored --nocapture
///
/// The bytes, the frames until done, the CPU time of the ray scene's row and the GPU time of the
/// frames that copy, and the GPU time of tracing with and without, two engines taking turns.
#[test]
#[ignore = "a measurement: run it alone"]
fn what_it_costs() {
    let _one = one();
    let town = |budget: u64| -> Option<EngineState> {
        let mut eng = engine_with(true, (960, 540), budget)?;
        eng.renderer.set_blas_build_triangle_budget(400_000, None);
        for i in 0..5 {
            let n = if i == 0 { 1000 } else { 400 };
            let x = i as f32 * 1.5 - 3.0;
            add(&mut eng, n, i as f32, [x, -0.3, -1.0]);
        }
        for i in 0..300 {
            let at = [
                (i % 20) as f32 * 0.3 - 3.0,
                0.1,
                (i / 20) as f32 * 0.3 - 2.0,
            ];
            add(&mut eng, 30, 10.0 + i as f32, at);
        }
        Some(eng)
    };
    let Some(mut off) = town(0) else {
        eprintln!("skip: a measurement: no ray queries on this device");
        return;
    };
    let mut on = town(BUDGET).expect("the same device");
    let mib = |bytes: u64| bytes as f64 / (1u64 << 20) as f64;

    // Loading, with the profiler: the row's CPU time in the frames that copied, and in the frames
    // of the engine that never does.
    let (mut copying, mut without) = (Vec::new(), Vec::new());
    let row = |eng: &mut EngineState| {
        eng.profiler.set_enabled(false);
        eng.profiler.set_enabled(true);
        frame(eng);
        let rows = eng.profiler.snapshot();
        rows.iter()
            .find_map(|(label, cpu, _)| (*label == "accel_rebuild").then_some(*cpu))
            .unwrap_or(0.0)
    };
    let (mut first, mut last, mut highest) = (0, 0, 0);
    for i in 1..=600 {
        without.push(row(&mut off));
        let had = on.scene.static_blas_memory().compacted;
        let cpu = row(&mut on);
        let m = on.scene.static_blas_memory();
        highest = highest.max(m.bytes);
        if m.compacted > had {
            copying.push(cpu);
            first = if first == 0 { i } else { first };
            last = i;
        }
        if i > 20 && m.waiting == 0 && blas_pending() == 0 && i > last + 40 {
            break;
        }
    }
    let m = on.scene.static_blas_memory();
    eprintln!(
        "ran: {} static meshes, {:.1} -> {:.1} MiB ({} compacted: {:.1} -> {:.1}); copies in {} \
         frames, {first} to {last}",
        m.count,
        mib(off.scene.static_blas_memory().bytes),
        mib(m.bytes),
        m.compacted,
        mib(m.compacted_before),
        mib(m.compacted_bytes),
        copying.len()
    );
    let worst = copying.iter().copied().fold(0.0, f64::max);
    let worst_without = without.iter().copied().fold(0.0, f64::max);
    eprintln!(
        "ran: accel_rebuild CPU: {:.0} us median and {worst:.0} at worst in the frames that copy; \
         {:.0} and {worst_without:.0} without compaction",
        median(&mut copying),
        median(&mut without[..last.max(1)])
    );

    // The same frames again without the profiler's waits, on the GPU frame clock: the scene is
    // freed and built anew.
    for eng in [&mut off, &mut on] {
        eng.profiler.set_enabled(false);
        eng.profiler.set_gpu_frame_clock(true);
        eng.renderer.set_ray_scene(false);
        frame(eng);
        eng.renderer.set_ray_scene(true);
    }
    let mut gpu = [Vec::new(), Vec::new()];
    let mut did_copy = Vec::new();
    for i in 0..200usize {
        for (k, eng) in [&mut off, &mut on].into_iter().enumerate() {
            let had = eng.scene.static_blas_memory().compacted;
            frame(eng);
            if k == 1 {
                did_copy.push(eng.scene.static_blas_memory().compacted > had);
            }
            if let Some((ms, age)) = eng.profiler.gpu_frame_time() {
                if let Some(of) = i.checked_sub(age as usize) {
                    gpu[k].push((of, ms));
                }
            }
        }
    }
    let of = |k: usize, copied: bool| -> Vec<f64> {
        let these = gpu[k].iter();
        these
            .filter(|(i, _)| did_copy.get(*i) == Some(&copied))
            .map(|(_, ms)| *ms)
            .collect()
    };
    eprintln!(
        "ran: GPU frame: {:.2} ms median in the {} frames that copy, {:.2} in the same frames of \
         the engine without; {:.2} and {:.2} in the other frames",
        median(&mut of(1, true)),
        did_copy.iter().filter(|c| **c).count(),
        median(&mut of(0, true)),
        median(&mut of(1, false)),
        median(&mut of(0, false)),
    );

    for path_traced in [false, true] {
        for eng in [&mut off, &mut on] {
            eng.renderer
                .set_path_tracing(if path_traced { 2 } else { 0 });
            (0..30).for_each(|_| frame(eng));
        }
        let mut times = [Vec::new(), Vec::new()];
        for _ in 0..16 {
            for (k, eng) in [&mut off, &mut on].into_iter().enumerate() {
                for i in 0..10 {
                    frame(eng);
                    // (the round's first readings are of the round before)
                    if i >= 4 {
                        times[k].extend(eng.profiler.gpu_frame_time().map(|(ms, _)| ms));
                    }
                }
            }
        }
        let [mut a, mut b] = times;
        let (a, b) = (median(&mut a), median(&mut b));
        eprintln!(
            "ran: {}: GPU frame {a:.3} ms without, {b:.3} ms compacted ({:+.1} %)",
            if path_traced { "path traced" } else { "SSGI" },
            (b / a - 1.0) * 100.0
        );
    }
}
