//! The CPU's half of a distance range: the range itself, and the cells it keeps. (The GPU's half
//! is in tests/instance_cull.rs.)

use super::*;
use crate::renderer::material_instancing::{pack_instances, PackedInstances};

const COUNT: u32 = 5000;

/// 9 floats an instance on a 100 m square, 71 a row.
fn field() -> Vec<f32> {
    (0..COUNT)
        .flat_map(|i| {
            let (x, z) = ((i % 71) as f32 * 1.4, (i / 71) as f32 * 1.4);
            [x, 0.1 * (i % 7) as f32, z, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        })
        .collect()
}

fn cells(pack: &PackedInstances) -> Cells<'_> {
    Cells {
        count: pack.count,
        tiles: &pack.tiles,
        extent: pack.extent.as_ref(),
        lod: pack.lod,
    }
}

fn draw(near: f32, far: f32, count: u32, keep: f32, origin: [f32; 3]) -> InstanceDrawInfo {
    InstanceDrawInfo {
        buffer_handle: 1,
        count,
        keep,
        origin,
        cull_margin: Some(0.0),
        range: Some(InstanceRange::new(near, far)),
    }
}

fn distance(pack: &PackedInstances, i: u32, eye: [f32; 3]) -> f32 {
    let at = &pack.data[i as usize * 12..][..3];
    ((at[0] - eye[0]).powi(2) + (at[1] - eye[1]).powi(2) + (at[2] - eye[2]).powi(2)).sqrt()
}

#[test]
fn touching_ranges_share_no_instance_and_leave_none_out() {
    let ranges = [
        InstanceRange::new(0.0, 8.0),
        InstanceRange::new(8.0, 45.0),
        InstanceRange::new(45.0, f32::INFINITY),
    ];
    for d in [0.0, 7.999, 8.0, 8.001, 44.99, 45.0, 1.0e6] {
        assert_eq!(ranges.iter().filter(|r| r.holds(d)).count(), 1, "{d}");
    }
}

#[test]
fn odd_numbers_are_taken_as_no_limit_or_as_nothing() {
    let all = InstanceRange::new(f32::NAN, f32::NAN);
    assert!(all.holds(0.0) && all.holds(1.0e6));
    assert!(InstanceRange::new(-3.0, 5.0).holds(0.0));
    for (near, far) in [(8.0, 8.0), (8.0, 2.0), (0.0, 0.0), (0.0, -1.0)] {
        let none = InstanceRange::new(near, far);
        assert!(none.is_empty(), "{near} to {far}");
        assert!(none.for_shadows([0.0; 3]).is_empty(), "widened or not");
    }
}

#[test]
fn a_cell_left_out_has_no_instance_in_the_range() {
    let raw = field();
    let pack = pack_instances(&raw, COUNT, None, false);
    for eye in [[50.0, 1.7, 50.0], [-20.0, 3.0, 10.0], [0.0, 0.0, 0.0]] {
        for (near, far) in [(0.0, 8.0), (8.0, 45.0), (45.0, 60.0)] {
            let range = InstanceRange::new(near, far);
            let shadow = range.for_shadows(eye);
            let stepped = shadow.eye.expect("the shadows' own eye");
            let mut left_out = 0;
            for tile in &pack.tiles {
                let any = (tile.first..tile.first + tile.count)
                    .any(|i| range.holds(distance(&pack, i, eye)));
                if !range.reaches(eye, [0.0; 3], tile) {
                    left_out += tile.count;
                    assert!(!any, "{near} to {far} from {eye:?}");
                }
                // the shadows' wider range keeps every cell the exact one does
                assert!(
                    !range.reaches(eye, [0.0; 3], tile) || shadow.reaches(stepped, [0.0; 3], tile)
                );
            }
            if far == 8.0 {
                assert!(left_out > COUNT * 3 / 4, "{left_out} left out near by");
            }
        }
    }
}

#[test]
fn the_shadows_eye_stands_still_between_its_steps() {
    let range = InstanceRange::new(8.0, 45.0);
    let a = range.for_shadows([10.1, 1.7, -3.0]);
    assert_eq!(a, range.for_shadows([10.9, 1.9, -2.5]));
    assert_ne!(a, range.for_shadows([14.5, 1.7, -3.0]));
}

#[test]
fn a_small_buffer_is_one_cell() {
    let raw = field();
    let pack = pack_instances(&raw, 100, None, false);
    assert!(
        pack.tiles.is_empty(),
        "drawn whole without a range, as ever"
    );
    let cell = pack.extent.as_ref().expect("one cell");
    assert_eq!((cell.first, cell.count), (0, 100));
    let near = InstanceRange::new(0.0, 8.0);
    assert!(near.reaches([0.0; 3], [0.0; 3], cell));
    assert!(!near.reaches([0.0, 50.0, 0.0], [0.0; 3], cell));
    // a tiled one has its tiles instead
    assert!(pack_instances(&raw, COUNT, None, false).extent.is_none());
    let lod = InstanceLod::new(10.0, 40.0, 0.5, 0.1, 0.0);
    assert!(pack_instances(&raw, 100, lod, false).extent.is_none());
    assert!(pack_instances(&[], 0, None, false).extent.is_none());
}

#[test]
fn the_runs_are_apart_in_order_and_hold_every_instance_in_the_range() {
    let pack = pack_instances(&field(), COUNT, None, false);
    let eye = [50.0, 1.7, 50.0];
    for gap in [0, GPU_GAP] {
        for (near, far) in [(0.0, 8.0), (8.0, 45.0)] {
            let info = draw(near, far, COUNT, 1.0, [0.0; 3]);
            let got = runs(&cells(&pack), &info, eye, None, None, gap);
            assert!(got.iter().all(|run| run.start < run.end));
            assert!(got.windows(2).all(|w| w[0].end + gap < w[1].start));
            for i in 0..COUNT {
                let inside = InstanceRange::new(near, far).holds(distance(&pack, i, eye));
                assert!(!inside || got.iter().any(|run| run.contains(&i)), "{i}");
            }
        }
    }
    // the origin moves the instances, so the eye with them sees the same cells
    let there = [400.0, 0.0, -250.0];
    let moved: [f32; 3] = std::array::from_fn(|k| eye[k] + there[k]);
    let at_home = runs(
        &cells(&pack),
        &draw(0.0, 8.0, COUNT, 1.0, [0.0; 3]),
        eye,
        None,
        None,
        0,
    );
    let away = draw(0.0, 8.0, COUNT, 1.0, there);
    assert_eq!(
        runs(&cells(&pack), &away, moved, None, None, 0),
        at_home,
        "moved with the eye"
    );
    assert!(runs(&cells(&pack), &away, eye, None, None, 0).is_empty());
}

#[test]
fn keep_thinning_and_the_count_shorten_the_runs() {
    let lod = InstanceLod::new(10.0, 40.0, 0.25, 0.1, 0.0).unwrap();
    let pack = pack_instances(&field(), COUNT, Some(lod), false);
    let eye = [50.0, 1.7, 50.0];
    let total = |count, keep, lod_eye, gap| -> u32 {
        let info = draw(0.0, f32::INFINITY, count, keep, [0.0; 3]);
        let got = runs(&cells(&pack), &info, eye, None, lod_eye, gap);
        assert!(got.iter().all(|run| run.end <= count));
        got.iter().map(|run| run.len() as u32).sum()
    };
    assert_eq!(total(COUNT, 1.0, None, 0), COUNT);
    let half: u32 = pack.tiles.iter().map(|t| t.count.div_ceil(2)).sum();
    // (no gap is closed over what `keep` left out)
    assert_eq!(total(COUNT, 0.5, None, GPU_GAP), half);
    assert_eq!(total(COUNT, 0.0, None, 0), 0);
    let thinned = total(COUNT, 1.0, Some(eye), GPU_GAP);
    assert!(thinned < COUNT && thinned > COUNT / 4, "{thinned}");
    assert_eq!(total(1000, 1.0, None, 0), 1000);
}

#[test]
fn a_buffer_the_cpu_does_not_know_is_one_run() {
    let unknown = Cells {
        count: 300,
        tiles: &[],
        extent: None,
        lod: None,
    };
    let info = draw(0.0, 8.0, 200, 1.0, [0.0; 3]);
    assert_eq!(runs(&unknown, &info, [900.0; 3], None, None, 0), [0..200]);
    let nothing = draw(8.0, 8.0, 200, 1.0, [0.0; 3]);
    assert!(runs(&unknown, &nothing, [0.0; 3], None, None, 0).is_empty());
}

/// Far from the world's origin the GPU's sum (instance + origin) is rounded by more than the
/// difference the CPU takes: the instance is then drawn where its cell seems not to reach.
#[test]
fn a_cell_far_from_the_origin_keeps_what_the_gpu_finds_in_the_range() {
    let mut in_range = 0;
    for far_out in [1.0e3f32, 1.0e5, 1.0e6, 1.0e7] {
        for step in 0..200 {
            let at = 8.0 + step as f32 * 0.0125;
            let raw = [at, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0];
            let pack = pack_instances(&raw, 1, None, false);
            let cell = pack.extent.as_ref().expect("one cell");
            let origin = [far_out, 0.0, -far_out];
            let eye = [far_out + 8.0, 0.0, -far_out];
            // the shader's sum and its distance
            let d = ((at + origin[0]) - eye[0]).abs();
            for (near, far) in [(0.0, 0.001), (0.5, 1.0), (1.0, 2.0)] {
                let range = InstanceRange::new(near, far);
                if range.holds(d) {
                    in_range += 1;
                    assert!(range.reaches(eye, origin, cell), "{at} at {far_out}: {d}");
                }
            }
        }
    }
    assert!(in_range > 100, "{in_range} looked at");
    // near the origin it stays a matter of centimetres
    let cell = pack_instances(&field(), 100, None, false).extent.unwrap();
    assert!(cell_slack([300.0, 2.0, -200.0], [0.0; 3], &cell) < 0.021);
}

/// `loadInstanceBuffer` refuses such numbers; `createInstanceBuffer` takes what it is given.
#[test]
fn instances_without_a_place_are_left_out_and_do_not_panic() {
    let lod = InstanceLod::new(10.0, 40.0, 0.25, 0.1, 0.0);
    for (count, lod) in [(1, None), (100, None), (COUNT, None), (COUNT, lod)] {
        for axis in 0..3 {
            let mut raw = field();
            raw.chunks_exact_mut(9)
                .for_each(|inst| inst[axis] = f32::NAN);
            let pack = pack_instances(&raw, count, lod, false);
            let info = draw(0.0, f32::INFINITY, count, 1.0, [0.0; 3]);
            let eye = [50.0, 1.7, 50.0];
            assert!(runs(&cells(&pack), &info, eye, None, Some(eye), 0).is_empty());
        }
    }
}
