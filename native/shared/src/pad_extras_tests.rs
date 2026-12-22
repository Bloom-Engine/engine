use super::*;
use std::f32::consts::{FRAC_PI_2, PI};

const DT: f32 = 1.0 / 60.0;

fn still(accel: [f32; 3]) -> MotionSample {
    MotionSample {
        gyro: [0.0; 3],
        accel,
        has_gyro: true,
    }
}

/// What a pad held at this pitch, and then rolled, feels.
fn held(pitch: f32, roll: f32) -> [f32; 3] {
    [
        roll.sin(),
        pitch.cos() * roll.cos(),
        -pitch.sin() * roll.cos(),
    ]
}

fn near(a: f32, b: f32, by: f32) {
    assert!((a - b).abs() < by, "{a} is not {b}");
}

#[test]
fn a_still_pad_reads_level_and_does_not_drift() {
    let mut tilt = TiltFusion::default();
    let mut sample = still([0.0, 1.0, 0.0]);
    // a gyro is never quite 0 at rest: half a degree a second here
    sample.gyro = [0.009, 0.009, -0.009];
    for _ in 0..60 * 60 {
        tilt.update(Some(&sample), DT);
    }
    near(tilt.pitch(), 0.0, 0.01);
    near(tilt.roll(), 0.0, 0.01);
}

#[test]
fn a_tilted_pad_reads_its_tilt_at_once() {
    for (pitch, roll) in [
        (0.5, 0.0),
        (-1.2, 0.0),
        (0.0, 0.7),
        (-0.6, -0.4),
        (2.5, 0.2),
    ] {
        let mut tilt = TiltFusion::default();
        tilt.update(Some(&still(held(pitch, roll))), DT);
        near(tilt.pitch(), pitch, 1e-4);
        near(tilt.roll(), roll, 1e-4);
    }
}

#[test]
fn signs_are_what_the_player_does() {
    let felt = |accel| {
        let mut tilt = TiltFusion::default();
        tilt.update(Some(&still(accel)), DT);
        tilt
    };
    // Top edge raised: up leans to the top edge (-Z).
    assert!(felt([0.0, 0.9, -0.4]).pitch() > 0.3);
    // Left side down, right side up: up leans to the right side (+X).
    assert!(felt([0.4, 0.9, 0.0]).roll() > 0.3);
    // Upright, face to the player: up is the top edge.
    near(felt([0.0, 0.0, -1.0]).pitch(), FRAC_PI_2, 1e-4);
    // Upright and turned to the left like a wheel: the same roll as lying flat.
    near(felt([0.5, 0.0, -0.866]).roll(), 0.5236, 1e-3);
}

/// For a backend's own mapping: (pitch, roll) of a pad that lay `level` and then turned for half a second as
/// `turning` says, by its gyro alone, and of a pad that lies as `turned`, by gravity alone. `turning` must
/// feel far more than 1 g, so that its acceleration is not believed.
pub(crate) fn by_gyro_and_by_gravity(
    level: MotionSample,
    turning: MotionSample,
    turned: MotionSample,
) -> [(f32, f32); 2] {
    assert!(length(turning.accel) > 2.0);
    let mut gyro = TiltFusion::default();
    gyro.update(Some(&level), DT);
    for _ in 0..30 {
        gyro.update(Some(&turning), DT);
    }
    let mut gravity = TiltFusion::default();
    gravity.update(Some(&turned), DT);
    [gyro, gravity].map(|tilt| (tilt.pitch(), tilt.roll()))
}

#[test]
fn gyro_and_accelerometer_agree_on_every_sign() {
    // Turned by the gyro alone (the accelerometer feels a shake and is not believed), the tilt goes
    // where the accelerometer then says it is.
    for (axis, turned) in [(0, held(0.5, 0.0)), (2, held(0.0, 0.5))] {
        let mut tilt = TiltFusion::default();
        tilt.update(Some(&still([0.0, 1.0, 0.0])), DT);
        let mut sample = still([0.0, 3.0, 0.0]);
        sample.gyro[axis] = 0.5 * 60.0 / 30.0;
        for _ in 0..30 {
            tilt.update(Some(&sample), DT);
        }
        let mut seen = TiltFusion::default();
        seen.update(Some(&still(turned)), DT);
        near(tilt.pitch(), seen.pitch(), 1e-3);
        near(tilt.roll(), seen.roll(), 1e-3);
    }
    // A turn about up changes neither.
    let mut tilt = TiltFusion::default();
    let mut sample = still([0.0, 1.0, 0.0]);
    sample.gyro[1] = 3.0;
    for _ in 0..120 {
        tilt.update(Some(&sample), DT);
    }
    near(tilt.pitch().abs() + tilt.roll().abs(), 0.0, 1e-3);
}

#[test]
fn shaking_does_not_move_the_tilt() {
    let mut tilt = TiltFusion::default();
    let rest = held(-0.5, 0.0);
    tilt.update(Some(&still(rest)), DT);
    for i in 0..300 {
        // 2 g to the side and back, six times a second
        let shove = 2.0 * (i as f32 * DT * 6.0 * 2.0 * PI).sin();
        tilt.update(Some(&still([shove, rest[1], rest[2]])), DT);
        near(tilt.pitch(), -0.5, 0.1);
        near(tilt.roll(), 0.0, 0.1);
    }
}

#[test]
fn a_dropout_keeps_the_tilt_and_a_long_one_starts_afresh() {
    let mut tilt = TiltFusion::default();
    tilt.update(Some(&still(held(0.4, 0.0))), DT);
    let mut broken = still([f32::NAN, 1.0, 0.0]);
    broken.gyro[0] = f32::INFINITY;
    for _ in 0..60 {
        tilt.update(None, DT);
        tilt.update(Some(&broken), DT);
        near(tilt.pitch(), 0.4, 1e-4);
    }
    // It comes back held otherwise: believed at once, not over half a second.
    tilt.update(Some(&still(held(-0.8, 0.0))), DT);
    near(tilt.pitch(), -0.8, 1e-4);
    // Bad times do no harm.
    tilt.update(Some(&still(held(-0.8, 0.0))), f32::NAN);
    tilt.update(Some(&still(held(-0.8, 0.0))), -1.0);
    near(tilt.pitch(), -0.8, 1e-4);
}

#[test]
fn a_pad_without_a_gyro_follows_the_accelerometer() {
    let mut tilt = TiltFusion::default();
    let mut sample = still(held(0.0, 0.0));
    sample.has_gyro = false;
    tilt.update(Some(&sample), DT);
    sample.accel = held(0.6, 0.0);
    for _ in 0..40 {
        tilt.update(Some(&sample), DT);
    }
    near(tilt.pitch(), 0.6, 0.01);
}

#[test]
fn the_mean_of_a_frame_and_a_silent_pad() {
    let mut mean = MotionMean::default();
    assert_eq!(mean.take(DT), None);
    for x in [1.0, 2.0, 3.0] {
        mean.push(MotionSample {
            gyro: [x, 0.0, 0.0],
            ..still([0.0, 1.0, 0.0])
        });
    }
    let sample = mean.take(DT).unwrap();
    assert_eq!((sample.gyro[0], sample.accel[1]), (2.0, 1.0));
    assert_eq!(mean.take(DT), Some(sample)); // no report this frame
    for _ in 0..10 {
        mean.take(DT);
    }
    assert_eq!(mean.take(DT), None);
}

#[test]
fn trigger_effects_are_clamped() {
    let e = TriggerEffect::new(1.0, -3.0, 9.0, 0.5, 0.5);
    assert_eq!(
        (e.mode, e.start, e.strength),
        (TriggerMode::Resistance, 0.0, 1.0)
    );
    assert_eq!((e.end, e.frequency), (0.0, 0.0));
    let e = TriggerEffect::new(2.0, 1.0, 0.5, 0.0, 0.0);
    assert_eq!((e.mode, e.start, e.end), (TriggerMode::Weapon, 0.9, 1.0));
    let e = TriggerEffect::new(2.0, 0.5, 0.5, 0.2, 0.0);
    assert!(e.end > e.start);
    let e = TriggerEffect::new(3.0, f64::NAN, 1.0, 0.0, f64::INFINITY);
    assert_eq!(
        (e.mode, e.start, e.frequency),
        (TriggerMode::Vibration, 0.0, 1.0)
    );
    for off in [
        TriggerEffect::new(0.0, 0.5, 1.0, 1.0, 1.0),
        TriggerEffect::new(7.0, 0.5, 1.0, 1.0, 1.0),
        TriggerEffect::new(-1.0, 0.5, 1.0, 1.0, 1.0),
        TriggerEffect::new(f64::NAN, 0.5, 1.0, 1.0, 1.0),
        TriggerEffect::new(1.0, 0.5, f64::NAN, 1.0, 1.0),
        TriggerEffect::new(3.0, 0.5, 1.0, 1.0, 0.0),
    ] {
        assert_eq!(off, TriggerEffect::OFF);
    }
}

#[test]
fn numbers_no_pad_has() {
    assert_eq!(index(2.0), 2);
    assert_eq!(index(-1.0), usize::MAX);
    assert_eq!(index(f64::NAN), usize::MAX);
}

#[test]
fn requests_do_nothing_without_the_feature() {
    let mut pad = PadExtras::default();
    pad.set_light(1.0, 2.0, 3.0);
    pad.set_player_lights(1.0);
    pad.set_trigger_effect(0, TriggerEffect::new(1.0, 0.0, 1.0, 0.0, 0.0));
    pad.set_motion_enabled(true);
    assert_eq!(*pad.outputs(), PadOutputs::default());

    let all = ExtrasFrame {
        features: 63,
        ..Default::default()
    };
    pad.report(&all, DT);
    pad.set_light(300.0, f64::NAN, -4.0);
    pad.set_player_lights(9.0);
    pad.set_trigger_effect(1, TriggerEffect::new(1.0, 0.0, 1.0, 0.0, 0.0));
    pad.set_trigger_effect(2, TriggerEffect::new(1.0, 0.0, 1.0, 0.0, 0.0));
    let outputs = pad.outputs();
    assert_eq!(
        (outputs.light, outputs.player),
        (Some([255, 0, 0]), Some(4))
    );
    assert_eq!(outputs.triggers[0], TriggerEffect::OFF);
    assert_eq!(outputs.triggers[1].mode, TriggerMode::Resistance);
}

#[test]
fn motion_reads_only_while_it_is_on() {
    let mut pad = PadExtras::default();
    pad.inject_motion([1.0, 2.0, 3.0], held(0.3, 0.0));
    assert_eq!(pad.features(), FEATURE_MOTION);
    assert_eq!((pad.gyro(0), pad.accel(1), pad.tilt(0)), (0.0, 0.0, 0.0));
    pad.set_motion_enabled(true);
    pad.inject_motion([1.0, 2.0, 3.0], held(0.3, 0.0));
    assert_eq!((pad.gyro(0), pad.gyro(2), pad.gyro(3)), (1.0, 3.0, 0.0));
    near(pad.tilt(0), 0.3, 1e-4);
    assert_eq!((pad.tilt(1), pad.tilt(2)), (0.0, 0.0));
    pad.set_motion_enabled(false);
    assert_eq!((pad.gyro(0), pad.accel(1), pad.tilt(0)), (0.0, 0.0, 0.0));
}

#[test]
fn injected_touches() {
    let mut pad = PadExtras::default();
    pad.inject_touch(1, 0.25, 7.0, true);
    pad.inject_touch(5, 0.5, 0.5, true);
    assert_eq!((pad.touch_count(), pad.features()), (1, FEATURE_TOUCHPAD));
    assert_eq!(
        (pad.touch(1, 0), pad.touch(1, 1), pad.touch(1, 2)),
        (0.25, 1.0, 1.0)
    );
    assert_eq!(
        (pad.touch(0, 2), pad.touch(9, 0), pad.touch(1, 9)),
        (0.0, 0.0, 0.0)
    );
    pad.inject_touch(1, 0.25, 0.5, false);
    assert_eq!((pad.touch_count(), pad.touch(1, 0)), (0, 0.0));
}
