//! What the static meshes' acceleration structures take while a level loads: each is made when it
//! is built (scene/blas_builds.rs) and builds wait while too much is not compacted yet
//! (scene/blas_compaction.rs), so the peak stays near the final size.
//!
//! Each test prints `ran:` or `skip:` with what it found: a machine without ray queries (CI's Macs
//! may have none) passes them having run none.

#[path = "support/blas.rs"]
mod support;

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::gpu::memory::{self, Kind};
use bloom_shared::renderer::{blas_pending, RayBuildWhy};
use bloom_shared::scene::StaticBlasMemory;
use std::time::{Duration, Instant};
use support::*;

const BUDGET: u64 = 32 << 20;

/// A level's meshes: a few large ones, some middling, many small.
const LEVEL: [(usize, u32); 3] = [(8, 300), (60, 100), (400, 45)];

/// The BLASes built so far for scene nodes.
fn built(eng: &EngineState) -> u64 {
    let counts = eng.renderer.ray_build_counts();
    let of = |(why, count): (RayBuildWhy, u64)| (why == RayBuildWhy::Static).then_some(count);
    counts.into_iter().find_map(of).unwrap_or(0)
}

fn in_the_ray_scene(eng: &EngineState, node: f64) -> bool {
    eng.scene.nodes.get(node).is_some_and(|n| n.blas.is_some()) && blas_pending() == 0
}

/// One BLAS a frame, so that what is second in the queue waits. Whatever becomes of the node that
/// queued a geometry, the others that hold it get it built, once.
#[test]
fn every_mesh_is_built_once_whatever_becomes_of_the_node_that_queued_it() {
    let _one = one();
    type Change = fn(&mut EngineState, f64);
    let changes: [(&str, Change); 5] = [
        ("destroyed", |eng, node| eng.scene.destroy_node(node)),
        ("its geometry replaced", |eng, node| {
            let (vertices, indices) = sheet(30, 2.0, 50.0);
            eng.scene.update_geometry(node, vertices, indices);
        }),
        ("its geometry emptied", |eng, node| {
            eng.scene.update_geometry(node, Vec::new(), Vec::new());
        }),
        ("given another waiting geometry", |eng, node| {
            let (vertices, indices) = sheet(40, 2.0, 2.0);
            eng.scene.update_geometry(node, vertices, indices);
        }),
        ("hidden until its geometry goes", |eng, node| {
            eng.scene.set_hidden_residency(1);
            eng.scene.set_visible(node, false);
        }),
    ];
    // geometries built in all: the first, the shared one, 2 and 3, and what the change brings
    for ((what, change), builds) in changes.into_iter().zip([4, 5, 4, 4, 4]) {
        let Some(mut eng) = engine(what, BUDGET) else {
            return;
        };
        add(&mut eng, 40, 0.0, [-2.0, 0.0, 0.0]);
        let queued = add(&mut eng, 40, 1.0, [0.0; 3]);
        let shares = add(&mut eng, 40, 1.0, [2.0, 0.0, 0.0]);
        let others = [2.0, 3.0].map(|seed| add(&mut eng, 40, seed, [seed, 0.0, 2.0]));
        frame(&mut eng);
        assert_eq!(built(&eng), 1, "{what}");
        change(&mut eng, queued);
        settle(&mut eng);
        for node in others.into_iter().chain([shares]) {
            assert!(
                in_the_ray_scene(&eng, node),
                "{what}: a mesh was never built"
            );
        }
        assert_eq!(built(&eng), builds, "{what}");
        assert_the_old_are_freed(&mut eng);
        eprintln!("ran: the node that queued a shared mesh is {what}: {builds} builds");
    }
}

/// A frame, and the GPU is done with it.
fn whole_frame(eng: &mut EngineState) {
    frame(eng);
    let _ = eng.renderer.device.poll(gpu::PollType::wait_indefinitely());
}

/// 40 meshes of 7,200 triangles, two of them built a frame.
fn small_level(test: &str, budget: u64, limit: u64) -> Option<EngineState> {
    let mut eng = engine(test, budget)?;
    eng.scene.set_blas_loading_limit(limit);
    eng.renderer.set_blas_build_triangle_budget(15_000, None);
    whole_frame(&mut eng);
    for i in 0..40 {
        let at = [(i % 8) as f32 - 4.0, 0.0, (i / 8) as f32];
        add(&mut eng, 60, i as f32, at);
    }
    Some(eng)
}

/// What the structures took at most while the level loaded, the frames until all were in the ray
/// scene, and how often the scene's version rose.
fn load(eng: &mut EngineState) -> (u64, usize, u64) {
    let version = eng.scene.tlas_version;
    let (mut peak, mut frames) = (0, 0);
    for i in 1..=600 {
        whole_frame(eng);
        let named = eng.scene.static_blas_memory();
        peak = peak.max(named.bytes);
        if memory::counted() {
            peak = peak.max(memory::live(Kind::Blas) as u64);
        }
        if frames == 0 && blas_pending() == 0 {
            frames = i;
        }
        if frames > 0 && named.waiting == 0 {
            return (peak, frames, eng.scene.tlas_version - version);
        }
    }
    panic!("not loaded: {:?}", eng.scene.static_blas_memory());
}

#[test]
fn the_peak_is_the_final_size_the_limit_and_a_frames_builds() {
    let _one = one();
    let test = "the peak";
    let limit = 8 << 20;
    // One copy a frame while two meshes are built: without a limit the copies fall behind.
    let Some(mut free) = small_level(test, 1, 0) else {
        return;
    };
    let (free_peak, free_frames, free_versions) = load(&mut free);
    let m = free.scene.static_blas_memory();
    assert_the_old_are_freed(&mut free);
    drop(free);
    if !compacts(test, m) {
        return;
    }
    let mut eng = small_level(test, 1, limit).expect("the same device");
    let (peak, frames, versions) = load(&mut eng);
    let full = m.compacted_before;
    let batch = full / 20;
    eprintln!(
        "ran: {test}: {full} bytes at full size, {} compacted; at most {free_peak} in {free_frames} \
         frames without a limit, {peak} in {frames} with {limit}",
        m.bytes
    );
    assert_eq!(eng.scene.static_blas_memory(), m);
    assert!(free_frames <= 21, "one step a frame without a limit");
    // (a frame's copies are there with what they are copied from)
    assert!(peak <= m.bytes + limit + 2 * batch, "{peak}");
    assert!(free_peak > peak + limit, "{free_peak} against {peak}");
    // The scene grew in as many steps: no history starts again more often.
    assert_eq!(versions, free_versions);
    assert_the_old_are_freed(&mut eng);
}

#[test]
fn builds_never_wait_without_compaction_and_never_for_long_with_it() {
    let _one = one();
    let test = "no stall";
    // The least limit there is: any built structure is past it.
    let loads = [(0, 0), (0, 1), (BUDGET, 1)].map(|(budget, limit)| {
        let mut eng = small_level(test, budget, limit)?;
        let (_, frames, versions) = load(&mut eng);
        let count = eng.scene.static_blas_memory().count;
        assert_eq!((count, built(&eng)), (40, 40));
        Some((frames, versions))
    });
    let [Some(off), Some(off_limited), Some(on)] = loads else {
        return;
    };
    assert_eq!(off, off_limited);
    assert_eq!(off.1, on.1);
    // 20 steps, each after 8 waiting frames at most
    assert!(on.0 <= 20 * 9, "{on:?}");
    eprintln!(
        "ran: {test}: {off:?} (frames, versions) without compaction, {on:?} with a limit of 1"
    );
}

#[test]
fn the_ray_scene_off_and_on_while_a_level_loads() {
    let _one = one();
    let test = "off and on while loading";
    let Some(mut eng) = small_level(test, BUDGET, 4 << 20) else {
        return;
    };
    (0..5).for_each(|_| whole_frame(&mut eng));
    let before = built(&eng);
    assert!(before > 0 && before < 40, "{before}");
    assert!(blas_pending() > 0);
    eng.renderer.set_ray_scene(false);
    whole_frame(&mut eng);
    assert_eq!(eng.scene.static_blas_memory(), StaticBlasMemory::default());
    assert_eq!((blas_pending(), built(&eng)), (0, before));
    eng.renderer.set_ray_scene(true);
    load(&mut eng);
    assert_eq!(eng.scene.static_blas_memory().count, 40);
    assert_eq!(built(&eng), before + 40);
    assert_the_old_are_freed(&mut eng);
    eprintln!("ran: {test}: {before} built, freed, then all 40");
}

/// A measurement, run by name and alone:
///
///     cargo test --release --test blas_loading_peak what_loading_takes -- --ignored --nocapture
///
/// For each triangle budget: the peak, what it is made of, and the frames until every mesh is in
/// the ray scene and until all are compacted. Frames come 16 ms apart, as on a screen.
#[test]
#[ignore = "a measurement: run it alone"]
fn what_loading_takes() {
    let _one = one();
    let mib = |bytes: i64| bytes as f64 / (1u64 << 20) as f64;
    let times = numbers("BLAS_LEVELS", &[1])[0] as usize;
    for (triangles, limit) in cases() {
        let Some(mut eng) = engine("loading", BUDGET) else {
            return;
        };
        eng.renderer.set_blas_build_triangle_budget(triangles, None);
        eng.scene.set_blas_loading_limit(limit);
        (0..4).for_each(|_| frame(&mut eng));
        for (k, (count, n)) in LEVEL.into_iter().enumerate() {
            for i in 0..count * times {
                let seed = (k * 10_000 + i) as f32 * 0.1;
                add(&mut eng, n, seed, [(i % 9) as f32 - 4.0, 0.0, k as f32]);
            }
        }
        // what the device has allocated and no kind counts: above all memory to build in
        let uncounted = || {
            memory::device_allocated().unwrap_or(0) as i64
                - memory::report().total().unwrap_or(0) as i64
        };
        let before = uncounted();
        let version = eng.scene.tlas_version;
        let (mut peak, mut at, mut scratch, mut slowest) = (0, String::new(), 0, 0.0f64);
        let (mut in_after, mut done) = ((0, 0.0), 0);
        let load = Instant::now();
        for i in 1..=2000 {
            let start = Instant::now();
            frame(&mut eng);
            if i > 1 {
                slowest = slowest.max(start.elapsed().as_secs_f64() * 1e3);
            }
            let live = memory::live(Kind::Blas);
            let m = eng.scene.static_blas_memory();
            scratch = scratch.max(uncounted() - before);
            let unbuilt = eng.scene.pending_blas_builds.iter();
            let unbuilt = unbuilt
                .filter_map(|h| eng.scene.nodes.get(*h)?.blas.as_ref())
                .map(|b| b.size() as i64)
                .sum::<i64>();
            if live > peak {
                peak = live;
                at = format!(
                    "frame {i}: not built {:.0}, built and full {:.0}, compacted {:.0}, copied from {:.0}",
                    mib(unbuilt),
                    mib(m.bytes as i64 - m.compacted_bytes as i64 - unbuilt),
                    mib(m.compacted_bytes as i64),
                    mib(live - m.bytes as i64),
                );
            }
            if in_after.0 == 0 && blas_pending() == 0 {
                // (the GPU may be frames behind)
                let _ = eng.renderer.device.poll(gpu::PollType::wait_indefinitely());
                in_after = (i, load.elapsed().as_secs_f64());
            }
            if in_after.0 > 0 && m.waiting == 0 {
                done = i;
                break;
            }
            std::thread::sleep(Duration::from_millis(16).saturating_sub(start.elapsed()));
        }
        (0..10).for_each(|_| frame(&mut eng));
        eprintln!(
            "ran: loading, {triangles} triangles a frame, limit {} MiB: peak {:.0} MiB, final {:.0}; {at}; \
             building memory up to {:.0}; all in at frame {} (built after {:.2} s), compacted at {done}; version +{}; \
             slowest frame {slowest:.1} ms",
            limit >> 20,
            mib(peak),
            mib(memory::live(Kind::Blas)),
            mib(scratch),
            in_after.0,
            in_after.1,
            eng.scene.tlas_version - version,
        );
    }
}

/// A list of numbers from the environment, or these.
fn numbers(name: &str, or: &[u64]) -> Vec<u64> {
    std::env::var(name).map_or(or.to_vec(), |list| {
        list.split(',').filter_map(|n| n.parse().ok()).collect()
    })
}

/// Triangles a frame and limits, `BLAS_TRIANGLES` and `BLAS_LIMITS` (MiB) if set.
fn cases() -> Vec<(u32, u64)> {
    let limits = numbers("BLAS_LIMITS", &[0, 512]);
    let budgets = numbers("BLAS_TRIANGLES", &[0, 40_000, 400_000, 2_000_000]);
    let each = |t| limits.iter().map(move |l| (t as u32, l << 20));
    budgets.into_iter().flat_map(each).collect()
}
