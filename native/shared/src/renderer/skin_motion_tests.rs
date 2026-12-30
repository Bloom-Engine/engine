use super::skin_motion::{place_scaled, place_transformed, KeyedHistory};
use super::{Renderer, IDENTITY_MAT4};
use crate::gpu;

type Mat4 = [[f32; 4]; 4];

const KEY: u64 = 0x5E1F;

/// A two-joint pose standing at `x`.
fn at(x: f32) -> Vec<Mat4> {
    let mut arm = IDENTITY_MAT4;
    arm[3] = [x + 0.25, 1.5, 0.0, 1.0];
    let mut hip = IDENTITY_MAT4;
    hip[3] = [x, 1.0, 0.0, 1.0];
    vec![hip, arm]
}

/// The previous pose each of `poses` gets when they are staged in this order in frame `epoch`.
fn frame(
    history: &mut KeyedHistory<Mat4>,
    epoch: u64,
    poses: &[Vec<Mat4>],
) -> Vec<Option<Vec<Mat4>>> {
    poses
        .iter()
        .map(|pose| history.stage(KEY, epoch, pose).map(<[Mat4]>::to_vec))
        .collect()
}

#[test]
fn every_draw_of_one_pose_gets_the_first_draws_previous_pose() {
    let mut history = KeyedHistory::default();
    // The first frame knows nothing, however often the pose is staged.
    assert_eq!(
        frame(&mut history, 1, &[at(0.0), at(0.0), at(0.0)]),
        [None, None, None]
    );
    for (epoch, draws) in [(2, 2), (3, 3), (4, 1), (5, 2)] {
        let x = epoch as f32;
        let last = if epoch == 2 { at(0.0) } else { at(x - 1.0) };
        assert_eq!(
            frame(&mut history, epoch, &vec![at(x); draws]),
            vec![Some(last); draws],
            "frame {epoch}"
        );
    }
    assert_eq!(history.len(), 1);
}

#[test]
fn a_frame_without_the_figure_ends_its_history() {
    let mut history = KeyedHistory::default();
    frame(&mut history, 1, &[at(0.0), at(0.0)]);
    assert_eq!(frame(&mut history, 3, &[at(2.0), at(2.0)]), [None, None]);
    assert_eq!(
        frame(&mut history, 4, &[at(3.0), at(3.0)]),
        [Some(at(2.0)), Some(at(2.0))]
    );
    history.forget(KEY);
    assert_eq!(frame(&mut history, 5, &[at(4.0), at(4.0)]), [None, None]);
}

#[test]
fn the_frame_counter_may_wrap() {
    let mut history = KeyedHistory::default();
    frame(&mut history, u64::MAX, &[at(0.0)]);
    assert_eq!(
        frame(&mut history, 0, &[at(1.0), at(1.0)]),
        [Some(at(0.0)), Some(at(0.0))]
    );
}

#[test]
fn two_figures_under_one_key_never_get_each_others_pose() {
    let (a, b) = (|x: f32| at(x), |x: f32| at(50.0 + x));
    let mut history = KeyedHistory::default();
    assert_eq!(frame(&mut history, 1, &[a(0.0), b(0.0)]), [None, None]);
    // The same order, each with its hair; the other order; one gone; the other gone.
    for (epoch, poses) in [
        (2, vec![a(1.0), a(1.0), b(1.0), b(1.0)]),
        (3, vec![b(2.0), a(2.0)]),
        (4, vec![a(3.0), b(3.0), a(3.0)]),
        (5, vec![b(4.0), b(4.0)]),
    ] {
        let previous = frame(&mut history, epoch, &poses);
        assert!(previous.iter().all(Option::is_none), "frame {epoch}");
    }
    // Alone for a whole frame, the figure that stayed is known again, and the one that comes back
    // after it is new.
    assert_eq!(
        frame(&mut history, 6, &[b(5.0), a(5.0), b(5.0)]),
        [Some(b(4.0)), None, Some(b(4.0))]
    );
}

#[test]
fn neighbours_far_from_the_origin_are_two_figures() {
    for (x, apart) in [(1_000.0, 0.005), (100_000.0, 0.5)] {
        let mut history = KeyedHistory::default();
        let two = [at(x), at(x + apart)];
        assert_eq!(frame(&mut history, 1, &two), [None, None]);
        assert_eq!(frame(&mut history, 2, &two), [None, None], "at {x}");
    }
}

#[test]
fn rounding_near_zero_does_not_make_two_figures() {
    let mut history = KeyedHistory::default();
    frame(&mut history, 1, &[at(0.0), at(2e-6)]);
    assert_eq!(
        frame(&mut history, 2, &[at(1.0), at(1.0)]),
        [Some(at(0.0)), Some(at(0.0))]
    );
}

#[test]
fn another_joint_count_is_another_figure_or_a_length_the_caller_sees() {
    let mut history = KeyedHistory::default();
    let short = vec![IDENTITY_MAT4];
    frame(&mut history, 1, &[at(0.0)]);
    let previous = frame(&mut history, 2, &[short.clone(), short.clone()]);
    assert_eq!(previous, [Some(at(0.0)), Some(at(0.0))]);
    // Two lengths in one frame are two figures.
    frame(&mut history, 3, &[short.clone(), at(0.0)]);
    assert_eq!(frame(&mut history, 4, &[short]), [None]);
}

#[test]
fn both_ways_to_place_a_pose_are_the_same_figure() {
    let (sin, cos) = 0.7f32.sin_cos();
    let bones = at(0.3);
    let scaled = |x: f32| place_scaled(&bones, 1.2, [x, 2.0, -31.0], sin, cos);
    let whole = |x: f32| {
        place_transformed(
            &bones,
            [
                [1.2 * cos, 0.0, -1.2 * sin, 0.0],
                [0.0, 1.2, 0.0, 0.0],
                [1.2 * sin, 0.0, 1.2 * cos, 0.0],
                [x, 2.0, -31.0, 1.0],
            ],
        )
    };
    let mut history = KeyedHistory::default();
    frame(&mut history, 1, &[scaled(417.0), whole(417.0)]);
    let previous = frame(&mut history, 2, &[whole(417.1), scaled(417.1)]);
    assert_eq!(previous, [Some(scaled(417.0)), Some(scaled(417.0))]);
}

#[test]
fn old_keys_are_forgotten() {
    let mut history = KeyedHistory::default();
    history.stage(1, 10, &[0.5f32]);
    history.stage(2, 12, &[0.5f32]);
    history.forget_older(13, 2);
    assert!(!history.contains(1) && history.contains(2));
    history.clear();
    assert_eq!(history.len(), 0);
}

/// A line that shows in the log of a passing test too.
fn report(line: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "skinned motion staging: {line}");
}

fn renderer() -> Option<Renderer> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::all(),
        ..crate::gpu_env::descriptor()
    });
    let adapter = crate::test_device::found(
        "skinned motion staging: no adapter",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let (device, queue) = crate::test_device::found(
        "skinned motion staging: no device",
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            required_features: adapter.features(),
            ..Default::default()
        }))
        .ok(),
    )?;
    Some(Renderer::new_headless(device, queue, 64, 64))
}

/// Body and hair through the renderer: the queued previous palettes, and the morph weights
/// staged with them.
#[test]
fn the_renderer_stages_the_previous_pose_and_weights_for_each_draw() {
    let Some(mut r) = renderer() else {
        report("skipped, no GPU device");
        return;
    };
    let bones = at(0.0);
    let mut place = IDENTITY_MAT4;
    for i in 0..3 {
        let (x, weight) = (i as f32, 0.25 * (i + 1) as f32);
        place[3][0] = x;
        r.begin_frame_at(f64::from(i) / 60.0);
        r.set_joint_matrices_scaled(KEY, &bones, 1.0, [x, 0.0, 0.0], 0.0, 1.0);
        r.stage_morph_weights(KEY, &[weight]);
        r.set_joint_matrices_transformed(KEY, &bones, place);
        r.stage_morph_weights(KEY, &[weight]);
        let (last_x, last_weight) = if i == 0 {
            (x, weight)
        } else {
            (x - 1.0, weight - 0.25)
        };
        assert_eq!(r.pending_skin_groups, vec![at(x); 2], "frame {i}");
        assert_eq!(r.pending_skin_groups_prev, vec![at(last_x); 2], "frame {i}");
        assert_eq!(
            r.morph.staged_weights(),
            [weight, last_weight, weight, last_weight],
            "frame {i}"
        );
        r.flush_joint_matrices();
    }
    assert_eq!(r.animation_history_counts().0, 1);
    report("ran");
}
