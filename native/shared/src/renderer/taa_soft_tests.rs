//! The soft read of the newest frame (`set_taa_soft_current`): off it is the picture as it was, on it
//! takes single-pixel dots off a surface in fast motion, and it leaves everything else alone.

use super::distant_stand::{mesh, noise, vertex};
use super::*;
use crate::models::MaterialAlphaMode;

const WALL: u64 = 0x07AA_50F7;
/// The wall's texture, a random grey in every texel.
const TEXELS: u32 = 256;
/// Metres to the wall, and of half its side. A texel is then some 2.5 output pixels wide, so the
/// texture is magnified at every scale here and no mip level or filter has a say.
const AWAY: f32 = 10.0;
const HALF: f32 = 16.5;
/// Metres a frame: 2.7 output pixels, past the speed from which the newest frame has its full share
/// of 0.85.
const FAST: f32 = 0.14;
/// The measured radius.
const RADIUS: f64 = 0.25;

const SCENES: [(&str, Scene); 2] = [("wall", wall), ("thin lines", thin_lines_fast)];

fn say(line: &str) {
    let _ = writeln!(std::io::stderr(), "taa soft: {line}");
}

/// A wall seen by a camera that has moved `along` it, leaning so that no texel lies along the pixels.
fn wall(r: &mut Renderer, along: f32) {
    r.set_clear_color(140.0, 170.0, 210.0, 255.0);
    let x = along - 2.5;
    r.begin_mode_3d(x, 0.0, 0.0, x, 0.0, -AWAY, 0.1, 1.0, 0.0, 50.0, 0.0);
    r.set_directional_light(0.2, 0.3, 0.9, 255.0, 255.0, 255.0, 1.5);
    r.set_ambient_light(255.0, 255.0, 255.0, 0.5);
    r.draw_model_cached(WALL, [0.0; 3], 1.0, [1.0; 4]);
}

/// `thin_lines` in fast motion: the way starts further to the left, so the poles last.
fn thin_lines_fast(r: &mut Renderer, x: f32) {
    thin_lines(r, x - 2.5);
}

fn engine_with_wall() -> Option<EngineState> {
    let mut eng = engine()?;
    let r = &mut eng.renderer;
    let grey: Vec<u8> = (0..TEXELS * TEXELS)
        .flat_map(|i| {
            let value = (noise(i) * 255.0) as u8;
            [value, value, value, 255]
        })
        .collect();
    let texture = r.register_texture_kind_with_alpha_coverage(TEXELS, TEXELS, &grey, false, None);
    let corner = |x: f32, y: f32| {
        let uv = [(x + 1.0) * 0.5, (1.0 - y) * 0.5];
        vertex([x * HALF, y * HALF, -AWAY], 1.0, uv)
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
    assert!(r.cache_model_if_static(WALL, &[quad]));
    // Whatever only a first frame does is over.
    drive_for(&mut eng, wall, 0.67, FAST, 1);
    Some(eng)
}

/// The shader's resolve without the setting, line for line as it was before it.
const WITHOUT: Edits = &[
    (
        "if (u.options.w > 0.0 && use_fractional_statistics) {",
        "if (false) {",
    ),
    (
        "outline_phase), newest.rgb, alpha);",
        "outline_phase), current, alpha);",
    ),
    (
        "clamp(\n        newest_detail,",
        "clamp(\n        current - center_rgb,",
    ),
    (
        "mix(history_w, newest.a, alpha)",
        "mix(history_w, current_w, alpha)",
    ),
];

/// Pixels that differ, the largest difference, and the mean one.
pub(super) fn difference(a: &[Vec<f32>], b: &[Vec<f32>]) -> (usize, f32, f64) {
    assert_eq!(a.len(), b.len());
    let (mut count, mut largest, mut sum, mut all) = (0, 0.0f32, 0.0, 0u32);
    for (a, b) in a.iter().flatten().zip(b.iter().flatten()) {
        let apart = (a - b).abs();
        count += usize::from(apart > 0.0);
        largest = largest.max(apart);
        sum += f64::from(apart);
        all += 1;
    }
    (count, largest, sum / f64::from(all))
}

/// Off, the picture is bit for bit the one of an engine that never touched the setting, and the one of
/// the shader without it. Below the full path's scales and at native scale, on is the same too.
#[test]
fn off_and_outside_the_full_path_nothing_changes() {
    let Some(mut eng) = engine_with_wall() else {
        return;
    };
    let never: Vec<_> = [0.67, 0.75, 0.6, 0.5, 1.0]
        .map(|scale| (scale, drive(&mut eng, wall, scale, FAST)))
        .into();
    for (scale, untouched) in &never {
        eng.renderer.set_taa_soft_current(RADIUS);
        let on = drive(&mut eng, wall, *scale, FAST);
        eng.renderer.set_taa_soft_current(0.0);
        let off = drive(&mut eng, wall, *scale, FAST);
        let (count, largest, _) = difference(untouched, &off);
        assert_eq!(count, 0, "off at {scale}: up to {largest}");
        let (count, largest, mean) = difference(untouched, &on);
        say(&format!(
            "on against off at {scale}, fast: {count} pixels of {COUNTED} pictures differ, by up to \
             {largest:.1}, mean {mean:.3}"
        ));
        let full = (TAA_FULL_FILTER_MIN_SCALE..0.95).contains(scale);
        assert_eq!(count > 0, full, "on at {scale}: up to {largest}");
    }
    eng.renderer.taa_pipeline = pipeline(&eng.renderer, put_back(WITHOUT));
    for (scale, untouched) in &never[..2] {
        let without = drive(&mut eng, wall, *scale, FAST);
        let (count, largest, _) = difference(untouched, &without);
        assert_eq!(count, 0, "without the code at {scale}: up to {largest}");
    }
}

/// On a textured wall that passes fast the soft read takes most of the dots.
///
/// A model of both filters on the processor, one frame alone over such a texture, kept 6 to 10 % of
/// the dots and 0.60 (at 0.67) to 0.69 (at 0.75) of the sharpness; 15 % of clamped history comes on top
/// here. The limits, 60 % and 0.45, leave room for the light, the tone curve and that history.
///
/// Thin poles and wires are printed only. The model, without a history, had specks smaller than a render
/// pixel counted up to 1.7 times as often with the soft filter, so no limit was set for them; the
/// engine's own pictures of the poles have about a third of the dots and half the sharpness.
#[test]
fn a_textured_wall_in_fast_motion_has_fewer_dots() {
    let Some(mut eng) = engine_with_wall() else {
        return;
    };
    for (name, scene) in SCENES {
        for scale in [0.67, 0.75] {
            let [(off, sharp_off), (on, sharp_on)] = [0.0, RADIUS].map(|radius| {
                eng.renderer.set_taa_soft_current(radius);
                let pictures = drive(&mut eng, scene, scale, FAST);
                (mean_dots(&pictures), sharpness(&pictures))
            });
            say(&format!(
                "{name}, fast, {scale}: dots {off:.1} off, {on:.1} on; sharpness {sharp_off:.3} off, \
                 {sharp_on:.3} on"
            ));
            if name == "wall" {
                assert!(off >= 10.0, "nothing to count: {off} dots at {scale}");
                assert!(on <= 0.6 * off, "{on} dots on, {off} off at {scale}");
                assert!(
                    sharp_on >= 0.45 * sharp_off,
                    "too soft at {scale}: {sharp_on} on, {sharp_off} off"
                );
            }
        }
    }
}

/// Frames until a still picture has settled.
const SETTLED: u32 = 64;

/// `COUNTED` pictures of a still camera after `SETTLED` frames, the radius `before` in those and
/// `after` in the pictures.
fn still(eng: &mut EngineState, scene: Scene, before: f64, after: f64) -> Vec<Vec<f32>> {
    eng.renderer.set_render_scale(0.67);
    eng.renderer.reset_temporal_history();
    eng.renderer.set_taa_soft_current(before);
    for _ in 0..SETTLED {
        frame(eng, scene, 2.5, false);
    }
    eng.renderer.set_taa_soft_current(after);
    (0..COUNTED).map(|_| frame(eng, scene, 2.5, true)).collect()
}

/// Switched on in a settled still picture it changes next to nothing: hardly a pixel there leans on
/// the newest frame. Not none by design: the colour test may hand it a pixel even at rest, where the
/// jitter hits a thin pole in one frame and misses it in the next (those are printed only). On from the reset, the first frame with a
/// history is read softly, and what is left of it after the settling is small.
#[test]
fn a_settled_still_picture_stays() {
    let Some(mut eng) = engine_with_wall() else {
        return;
    };
    for (name, scene) in SCENES {
        let off = still(&mut eng, scene, 0.0, 0.0);
        let switched = difference(&off, &still(&mut eng, scene, 0.0, RADIUS));
        let always = difference(&off, &still(&mut eng, scene, RADIUS, RADIUS));
        for (when, (count, largest, mean)) in
            [("once settled", switched), ("from the reset", always)]
        {
            say(&format!(
                "{name}, still, on {when}: {count} pixels of {COUNTED} pictures differ, by up to \
                 {largest:.1}, mean {mean:.4}"
            ));
        }
        if name == "wall" {
            let (count, largest, _) = switched;
            let all = off.iter().map(Vec::len).sum::<usize>();
            assert!(
                count * 1000 <= all,
                "settled: {count} of {all} pixels, up to {largest}"
            );
            let (_, _, mean) = always;
            assert!(mean < 0.5, "from the reset: {mean} of 255 in the mean");
        }
    }
}
