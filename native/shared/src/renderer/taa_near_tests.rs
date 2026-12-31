//! The near match (`set_taa_near_match`): off it is the picture as it was, on it keeps the history of
//! a surface that travels with the camera, and no old light or foreign surface with it.

use super::distant_stand::{mesh, noise, vertex};
use super::soft_current::difference;
use super::*;
use crate::models::MaterialAlphaMode;

/// Metres a frame the camera drives forward: far past what the depth test forgives.
const SPEED: f32 = 0.4;
/// The setting: past the vehicle and the panels, six metres away.
const NEAR: f64 = 9.0;
/// Metres from the camera to the panels, and of half a panel's side.
const AWAY: f32 = 6.0;
const HALF: f32 = 1.5;
/// Output pixels a metre at that distance, with the 50 degrees every scene here has.
const PER_METRE: f32 = 32.17;

const PANEL: u64 = 0x07AA_4EA0;
const BRIGHT: u64 = 0x07AA_4EA1;
const DARK: u64 = 0x07AA_4EA2;
const MIDDLE: u64 = 0x07AA_4EA3;

fn say(line: &str) {
    let _ = writeln!(std::io::stderr(), "taa near: {line}");
}

/// The shader's two resolves without the setting's code.
const WITHOUT: Edits = &[
    ("min(standing_error, present_error)", "standing_error"),
    ("* select(1.0, motion_alpha, near_match);", ";"),
    (") * (1.0 - travels);", ");"),
    (" && !kept_distance) {", ") {"),
];
/// Without the part that lets go of the detail lock.
const LOCK_STAYS: Edits = &[(") * (1.0 - travels);", ");")];
/// Without the part that weighs the background rushing past.
const DIVERGENCE_STAYS: Edits = &[("* select(1.0, motion_alpha, near_match);", ";")];

/// A camera at the origin's height that has driven `at` metres forward, leaning a little.
fn chase_camera(r: &mut Renderer, at: f32, projection: f32) {
    let field = if projection > 0.5 { 6.0 } else { 50.0 };
    r.begin_mode_3d(
        0.0,
        1.6,
        -at,
        0.0,
        1.0,
        -10.0 - at,
        0.2,
        1.0,
        0.0,
        field,
        projection,
    );
    r.set_directional_light(0.4, 0.8, 0.4, 255.0, 250.0, 240.0, 2.0);
    r.set_ambient_light(200.0, 210.0, 230.0, 0.5);
}

/// The vehicle, six metres before the camera: a body with ribs, thin wings, struts and rods.
fn vehicle(r: &mut Renderer, at: f32) {
    let z = f64::from(-at - AWAY);
    r.draw_cube(0.0, 1.0, z, 1.2, 0.5, 1.6, 150.0, 40.0, 35.0, 255.0);
    r.draw_cube(0.0, 1.35, z, 3.0, 0.05, 0.4, 225.0, 225.0, 215.0, 255.0);
    r.draw_cube(0.0, 0.7, z, 2.4, 0.03, 0.3, 30.0, 30.0, 35.0, 255.0);
    for i in 0..9 {
        let x = f64::from(i - 4);
        r.draw_cube(
            x * 0.13,
            1.0,
            z + 0.81,
            0.04,
            0.5,
            0.02,
            230.0,
            220.0,
            190.0,
            255.0,
        );
        r.draw_cube(
            x * 0.35,
            1.03,
            z,
            0.025,
            0.66,
            0.025,
            20.0,
            20.0,
            25.0,
            255.0,
        );
        r.draw_cube(
            x * 0.3,
            1.65,
            z + 0.1,
            0.02,
            0.6,
            0.02,
            240.0,
            240.0,
            240.0,
            255.0,
        );
    }
}

/// What stands still: ground with a bar every metre, and posts along both sides of the way.
fn way(r: &mut Renderer) {
    r.draw_plane(0.0, 0.0, -45.0, 120.0, 120.0, 70.0, 80.0, 55.0, 255.0);
    for i in 0..70 {
        let z = 4.0 - f64::from(i);
        r.draw_cube(0.0, 0.02, z, 40.0, 0.04, 0.3, 175.0, 165.0, 135.0, 255.0);
    }
    for i in 0..26 {
        let z = 2.0 - f64::from(i) * 2.5;
        for x in [-6.5, -3.0, 3.0, 6.5] {
            let grey = if i % 2 == 0 { 45.0 } else { 205.0 };
            r.draw_cube(x, 1.5, z, 0.25, 3.0, 0.25, grey, grey, grey, 255.0);
        }
    }
}

/// The vehicle travelling with the camera while the way rushes past.
fn chase(r: &mut Renderer, at: f32) {
    r.set_clear_color(140.0, 170.0, 210.0, 255.0);
    chase_camera(r, at, 0.0);
    vehicle(r, at);
    way(r);
}

/// The same by an orthographic camera.
fn chase_orthographic(r: &mut Renderer, at: f32) {
    r.set_clear_color(140.0, 170.0, 210.0, 255.0);
    chase_camera(r, at, 1.0);
    vehicle(r, at);
    way(r);
}

/// The way alone: near things that stand still, seen by a moving camera.
fn way_alone(r: &mut Renderer, at: f32) {
    r.set_clear_color(140.0, 170.0, 210.0, 255.0);
    chase_camera(r, at, 0.0);
    way(r);
}

/// The same at four centimetres a frame, where the motion itself gives the newest frame no weight.
fn way_slowly(r: &mut Renderer, at: f32) {
    way_alone(r, at * 0.1);
}

/// `thin_lines` at 16 millimetres a frame.
fn thin_lines_slowly(r: &mut Renderer, at: f32) {
    thin_lines(r, at * 0.04);
}

/// The vehicle moves and the camera does not.
fn parked_camera(r: &mut Renderer, at: f32) {
    r.set_clear_color(140.0, 170.0, 210.0, 255.0);
    chase_camera(r, 0.0, 0.0);
    vehicle(r, at * 0.2);
    way(r);
}

fn vehicle_before_white(r: &mut Renderer, at: f32) {
    r.set_clear_color(255.0, 255.0, 255.0, 255.0);
    chase_camera(r, at, 0.0);
    vehicle(r, at);
}

fn vehicle_before_black(r: &mut Renderer, at: f32) {
    r.set_clear_color(0.0, 0.0, 0.0, 255.0);
    chase_camera(r, at, 0.0);
    vehicle(r, at);
}

/// An upright camera driving forward, and the light `turned` from straight ahead.
fn panel_camera(r: &mut Renderer, at: f32, turned: f32) {
    r.set_clear_color(140.0, 170.0, 210.0, 255.0);
    r.begin_mode_3d(
        0.0,
        1.6,
        -at,
        0.0,
        1.6,
        -10.0 - at,
        0.0,
        1.0,
        0.0,
        50.0,
        0.0,
    );
    r.set_directional_light(
        turned.sin().into(),
        0.2,
        turned.cos().into(),
        255.0,
        255.0,
        255.0,
        2.0,
    );
    r.set_ambient_light(255.0, 255.0, 255.0, 0.2);
}

/// A finely patterned panel travelling with the camera while the light turns away from it.
fn turning_light(r: &mut Renderer, at: f32) {
    panel_camera(r, at, at * 0.09);
    r.draw_model_cached(PANEL, [0.0, 1.6, -at - AWAY], 1.0, [1.0; 4]);
    way(r);
}

/// Metres the front panel has slid to the right: three output pixels a frame.
fn slid(at: f32) -> f32 {
    at / SPEED * 3.0 / PER_METRE - 2.2
}

/// Two panels travelling with the camera, a centimetre apart in depth: `front` slides aside and
/// uncovers the one behind it, whose place on the screen has the front's history.
fn uncovers(r: &mut Renderer, at: f32, front: u64) {
    panel_camera(r, at, 0.0);
    r.draw_model_cached(DARK, [0.0, 1.6, -at - AWAY - 0.01], 1.6, [1.0; 4]);
    r.draw_model_cached(front, [slid(at), 1.6, -at - AWAY], 1.0, [1.0; 4]);
}

fn uncovers_unlike(r: &mut Renderer, at: f32) {
    uncovers(r, at, BRIGHT);
}

fn uncovers_alike(r: &mut Renderer, at: f32) {
    uncovers(r, at, MIDDLE);
}

/// `engine` with the panels: random greys from `low` to `high`, two output pixels a texel.
fn engine_with_panels() -> Option<EngineState> {
    const TEXELS: u32 = 48;
    let mut eng = engine()?;
    let r = &mut eng.renderer;
    for (handle, low, high) in [
        (PANEL, 140.0, 190.0),
        (BRIGHT, 200.0, 250.0),
        (DARK, 60.0, 110.0),
        (MIDDLE, 90.0, 140.0),
    ] {
        let grey: Vec<u8> = (0..TEXELS * TEXELS)
            .flat_map(|i| {
                let value = (low + noise(i + low as u32 * 7919) * (high - low)) as u8;
                [value, value, value, 255]
            })
            .collect();
        let texture =
            r.register_texture_kind_with_alpha_coverage(TEXELS, TEXELS, &grey, false, None);
        let corner = |x: f32, y: f32| {
            let uv = [(x + 1.0) * 0.5, (1.0 - y) * 0.5];
            vertex([x * HALF, y * HALF, 0.0], 1.0, uv)
        };
        let corners = vec![
            corner(-1.0, -1.0),
            corner(1.0, -1.0),
            corner(1.0, 1.0),
            corner(-1.0, 1.0),
        ];
        let mut quad = mesh(corners, vec![0, 1, 2, 0, 2, 3], Some(texture));
        quad.alpha_mode = MaterialAlphaMode::Opaque;
        quad.alpha_coverage_mips = false;
        assert!(r.cache_model_if_static(handle, &[quad]));
    }
    // Whatever only a first frame does is over.
    drive_for(&mut eng, turning_light, 0.67, SPEED, 1);
    Some(eng)
}

fn drive_near(eng: &mut EngineState, scene: Scene, scale: f32, near: f64) -> Vec<Vec<f32>> {
    eng.renderer.set_taa_near_match(near);
    let pictures = drive(eng, scene, scale, SPEED);
    eng.renderer.set_taa_near_match(0.0);
    pictures
}

/// The counted pictures that are held against a settled one.
const HELD: [usize; 4] = [0, 5, 10, 15];

/// What the `HELD` pictures should look like: the scene standing still there, settled at native scale.
fn settled(eng: &mut EngineState, scene: Scene) -> Vec<Vec<f32>> {
    eng.renderer.set_taa_near_match(0.0);
    eng.renderer.set_render_scale(1.0);
    HELD.map(|i| {
        let at = (WARM as usize + i) as f32 * SPEED;
        eng.renderer.reset_temporal_history();
        for _ in 0..48 {
            frame(eng, scene, at, false);
        }
        frame(eng, scene, at, true)
    })
    .into()
}

/// Mean distance of the pixels `inside` from the settled pictures, and the mean signed one.
fn error(
    pictures: &[Vec<f32>],
    settled: &[Vec<f32>],
    inside: impl Fn(usize, usize) -> bool,
) -> (f64, f64) {
    let (mut apart, mut signed, mut count) = (0.0, 0.0, 0u32);
    for (held, right) in HELD.iter().zip(settled) {
        for (i, (a, b)) in pictures[*held].iter().zip(right).enumerate() {
            if inside(*held, i) {
                apart += f64::from((a - b).abs());
                signed += f64::from(a - b);
                count += 1;
            }
        }
    }
    assert!(count > 200, "nothing to compare: {count} pixels");
    (apart / f64::from(count), signed / f64::from(count))
}

/// The mean brightness of the pixels `inside` in the settled pictures.
fn level(settled: &[Vec<f32>], inside: impl Fn(usize, usize) -> bool) -> f64 {
    let (mut sum, mut count) = (0.0, 0u32);
    for (held, picture) in HELD.iter().zip(settled) {
        for (i, value) in picture.iter().enumerate().skip(W as usize) {
            if inside(*held, i) {
                sum += f64::from(*value);
                count += 1;
            }
        }
    }
    sum / f64::from(count.max(1))
}

/// The pixels the vehicle covers, wholly or in part: there a white and a black background don't show
/// with their full difference.
fn vehicle_mask(eng: &mut EngineState) -> Vec<bool> {
    let white = settled(eng, vehicle_before_white).swap_remove(0);
    let black = settled(eng, vehicle_before_black).swap_remove(0);
    let apart: Vec<f32> = white.iter().zip(&black).map(|(w, b)| w - b).collect();
    let full = apart.iter().copied().fold(0.0, f32::max);
    assert!(full > 100.0, "white and black are {full} apart");
    apart.iter().map(|a| *a < 0.9 * full).collect()
}

/// The mean change from picture to picture in the mask, where the right picture hardly changes.
fn flicker(pictures: &[Vec<f32>], mask: &[bool]) -> f64 {
    let cut: Vec<Vec<f32>> = pictures
        .iter()
        .map(|p| {
            p.iter()
                .zip(mask)
                .filter(|(_, m)| **m)
                .map(|(p, _)| *p)
                .collect()
        })
        .collect();
    mean_step(&cut)
}

#[test]
fn the_near_matchs_variants_are_valid() {
    let reactive = crate::renderer::temporal_reactive::taa_reactive_shader_source();
    // The reactive resolve is made from the same text and has all of it.
    for (text, _) in WITHOUT {
        assert_eq!(reactive.matches(text).count(), 1, "{text}");
    }
    for source in [
        reactive,
        put_back(WITHOUT),
        put_back(LOCK_STAYS),
        put_back(DIVERGENCE_STAYS),
    ] {
        let module = gpu::naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        gpu::naga::valid::Validator::new(
            gpu::naga::valid::ValidationFlags::all(),
            gpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    }
}

/// Off, the picture is bit for bit the one of an engine that never touched the setting, and the one
/// of the shader without its code, in the full resolve and in the fast one.
#[test]
fn off_changes_nothing() {
    let Some(mut eng) = engine_with_panels() else {
        return;
    };
    let runs = [(false, 1.0), (false, 0.67), (false, 0.5), (true, 0.67)];
    let never = runs.map(|(fast, scale)| {
        eng.renderer.set_taa_fast(fast);
        drive(&mut eng, chase, scale, SPEED)
    });
    for ((fast, scale), untouched) in runs.iter().zip(&never) {
        eng.renderer.set_taa_fast(*fast);
        let on = drive_near(&mut eng, chase, *scale, NEAR);
        let off = drive_near(&mut eng, chase, *scale, 0.0);
        let (count, largest, _) = difference(untouched, &off);
        assert_eq!(count, 0, "off at {scale}, fast {fast}: up to {largest}");
        let (count, largest, mean) = difference(untouched, &on);
        say(&format!(
            "on against off at {scale}, {} resolve: {count} pixels of {COUNTED} pictures differ, by \
             up to {largest:.1}, mean {mean:.3}",
            if *fast { "fast" } else { "full" }
        ));
        assert!(count > 0, "on does nothing at {scale}, fast {fast}");
    }
    eng.renderer.taa_pipeline = pipeline(&eng.renderer, put_back(WITHOUT));
    eng.renderer.taa_pipeline_fast = pipeline_at(&eng.renderer, put_back(WITHOUT), "fs_main_fast");
    for ((fast, scale), untouched) in runs.iter().zip(&never) {
        eng.renderer.set_taa_fast(*fast);
        let without = drive(&mut eng, chase, *scale, SPEED);
        let (count, largest, _) = difference(untouched, &without);
        assert_eq!(
            count, 0,
            "without the code at {scale}, fast {fast}: up to {largest}"
        );
    }
}

/// On, nothing changes with a camera that stands (even when the vehicle moves), with every surface
/// beyond the distance, or with an orthographic camera.
#[test]
fn a_still_camera_far_surfaces_and_an_orthographic_camera_stay() {
    let Some(mut eng) = engine_with_panels() else {
        return;
    };
    // The nearest thing the driving camera sees is over two metres away.
    let cases: [(&str, Scene, f64); 3] = [
        ("a standing camera", parked_camera, 1000.0),
        ("beyond the distance", chase, 1.5),
        ("an orthographic camera", chase_orthographic, 1000.0),
    ];
    for fast in [false, true] {
        eng.renderer.set_taa_fast(fast);
        for (name, scene, near) in cases {
            for scale in [1.0, 0.67] {
                let off = drive_near(&mut eng, scene, scale, 0.0);
                let on = drive_near(&mut eng, scene, scale, near);
                let (count, largest, _) = difference(&off, &on);
                say(&format!(
                    "{name}, {scale}, {} resolve: {count} pixels differ, by up to {largest:.1}",
                    if fast { "fast" } else { "full" }
                ));
                assert_eq!(count, 0, "{name} at {scale}, fast {fast}: up to {largest}");
            }
        }
    }
}

/// The vehicle that travels with the camera flickers less, and at native scale and two thirds it is
/// nearer to its settled picture. Half scale has a third of the flicker and the same error (16.56
/// for 16.57 on one GPU): there most of the distance to a picture at native scale is the resolve's
/// own softness, so only a loss is ruled out. The same limit holds for the mobile upscale.
#[test]
fn a_vehicle_seen_from_behind_is_smoothed() {
    let Some(mut eng) = engine_with_panels() else {
        return;
    };
    let mask = vehicle_mask(&mut eng);
    let right = settled(&mut eng, chase);
    let inside = |_: usize, i: usize| mask[i];
    say(&format!(
        "the vehicle covers {} pixels",
        mask.iter().filter(|m| **m).count()
    ));
    for (fast, scale) in [(false, 1.0), (false, 0.67), (false, 0.5), (true, 0.67)] {
        eng.renderer.set_taa_fast(fast);
        let [(off, step_off), (on, step_on)] = [0.0, NEAR].map(|near| {
            let pictures = drive_near(&mut eng, chase, scale, near);
            (
                error(&pictures, &right, inside).0,
                flicker(&pictures, &mask),
            )
        });
        say(&format!(
            "vehicle, {scale}, {} resolve: error {off:.2} off, {on:.2} on; flicker {step_off:.2} \
             off, {step_on:.2} on",
            if fast { "fast" } else { "full" }
        ));
        let limit = if fast || scale < 0.6 { 1.02 } else { 0.95 };
        assert!(
            on < limit * off,
            "error at {scale}, fast {fast}: {on} on, {off} off"
        );
        assert!(
            step_on < 0.9 * step_off,
            "flicker at {scale}, fast {fast}: {step_on} on, {step_off} off"
        );
    }
    eng.renderer.set_taa_fast(false);
    for (name, edits) in [("divergence", DIVERGENCE_STAYS), ("lock", LOCK_STAYS)] {
        eng.renderer.taa_pipeline = pipeline(&eng.renderer, put_back(edits));
        for scale in [1.0, 0.67] {
            let pictures = drive_near(&mut eng, chase, scale, NEAR);
            say(&format!(
                "vehicle, {scale}, on, the {name} as it was: error {:.2}, flicker {:.2}",
                error(&pictures, &right, inside).0,
                flicker(&pictures, &mask)
            ));
        }
    }
}

/// While the light turns away by two degrees a frame, a patterned panel that travels with the camera
/// keeps clearly less of the old light than with the detail lock left as it was. Not none: any
/// history lags behind a light that turns, and without the setting the panel has no history.
#[test]
fn turning_light_leaves_less_behind_without_the_lock() {
    let Some(mut eng) = engine_with_panels() else {
        return;
    };
    let right = settled(&mut eng, turning_light);
    let inside = |_: usize, i: usize| {
        let (x, y) = (i % W as usize, i / W as usize);
        x.abs_diff(W as usize / 2) < 40 && y.abs_diff(H as usize / 2) < 40
    };
    let lag = |eng: &mut EngineState, scale: f32, near: f64| {
        let pictures = drive_near(eng, turning_light, scale, near);
        error(&pictures, &right, inside)
    };
    let scales = [1.0, 0.67];
    let with = scales.map(|scale| (lag(&mut eng, scale, 0.0), lag(&mut eng, scale, NEAR)));
    eng.renderer.taa_pipeline = pipeline(&eng.renderer, put_back(LOCK_STAYS));
    for (scale, (off, on)) in scales.into_iter().zip(with) {
        let stays = lag(&mut eng, scale, NEAR);
        say(&format!(
            "turning light, {scale}: error {:.2} off, {:.2} on, {:.2} on with the lock as it was; \
             too bright by {:.2}, {:.2}, {:.2}",
            off.0, on.0, stays.0, off.1, on.1, stays.1
        ));
        // Native scale has no detail lock.
        if scale < 0.95 {
            assert!(
                on.1 < 0.7 * stays.1,
                "old light: {} on, {} locked",
                on.1,
                stays.1
            );
        }
    }
}

/// A panel uncovered by another one at nearly the same distance: the depth can't tell their histories
/// apart, the limits on the colour leave only a little of the other one.
#[test]
fn a_surface_uncovered_at_the_same_distance_takes_little_of_the_other() {
    let Some(mut eng) = engine_with_panels() else {
        return;
    };
    let scenes: [(&str, Scene); 2] = [
        ("bright over dark", uncovers_unlike),
        ("alike", uncovers_alike),
    ];
    // Uncovered in the last four frames: twelve pixels behind the front panel's left edge.
    let uncovered = |held: usize, i: usize| {
        let (x, y) = ((i % W as usize) as f32, i / W as usize);
        let edge = 160.0 + (slid((WARM as usize + held) as f32 * SPEED) - HALF) * PER_METRE;
        x > edge - 13.0 && x < edge - 1.0 && y.abs_diff(H as usize / 2) < 40
    };
    for (name, scene) in scenes {
        let right = settled(&mut eng, scene);
        // The front panel's own brightness, as far to the other side of its edge.
        let front = level(&right, |held, i| uncovered(held, i - 14));
        say(&format!(
            "uncovered, {name}: brightness {:.1}, that of the panel before it {front:.1}",
            level(&right, uncovered)
        ));
        for scale in [1.0, 0.67] {
            let [off, on] = [0.0, NEAR]
                .map(|near| error(&drive_near(&mut eng, scene, scale, near), &right, uncovered));
            say(&format!(
                "uncovered, {name}, {scale}: error {:.2} off, {:.2} on; too bright by {:.2}, {:.2}",
                off.0, on.0, off.1, on.1
            ));
            assert!(on.1.abs() < 8.0, "{name}: a ghost of {} at {scale}", on.1);
        }
    }
}

/// Things that stand still within the distance: the setting reaches them too (their outlines take
/// more history), and must not make them worse.
#[test]
fn near_things_that_stand_still_are_no_worse() {
    let Some(mut eng) = engine_with_panels() else {
        return;
    };
    let scenes: [(&str, Scene); 3] = [
        ("the way", way_alone),
        ("the way, slowly", way_slowly),
        ("thin lines, slowly sideways", thin_lines_slowly),
    ];
    for (name, scene) in scenes {
        let right = settled(&mut eng, scene);
        for scale in [1.0, 0.67] {
            let [(off, step_off), (on, step_on)] = [0.0, 1000.0].map(|near| {
                let pictures = drive_near(&mut eng, scene, scale, near);
                (
                    error(&pictures, &right, |_, _| true).0,
                    mean_step(&pictures),
                )
            });
            say(&format!(
                "standing, {name}, {scale}: error {off:.3} off, {on:.3} on; change per picture \
                 {step_off:.3} off, {step_on:.3} on"
            ));
            assert!(on <= 1.05 * off, "{name} at {scale}: {on} on, {off} off");
        }
    }
}
