//! `indirect_diffuse_irradiance_both_sides` (shaders/common/indirect_both_sides.wgsl) against two
//! calls of `indirect_diffuse_irradiance`, one for the normal and one for its opposite: the same
//! places and normals in one shader, for every kind of baked light and of bounced light.

use super::indirect_light_tests::{bounce_grid, engine, read, BOX, SIZE};
use crate::engine::EngineState;
use crate::renderer::Renderer;

/// A face that fills the picture. Each pixel has a place and a normal of its own and shows how far
/// the two ways are apart (red), and the light of the two calls: the front's (green), the back's
/// (blue), each the sum of its colours.
///
/// The places reach more than a probe's spacing past the volume and the box below. Every third is on
/// a grid of half a metre, which has all the probes, the planes between the cells and the borders in
/// it. Every fourth normal is along an axis.
const COMPARE: &str = r#"
#include "material_abi.wgsl"
#include "common/indirect_light.wgsl"
fn test_random(seed: u32) -> f32 {
  let state = seed * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return f32(((word >> 22u) ^ word) >> 8u) / 16777216.0;
}
fn test_place(i: u32) -> vec3<f32> {
  let at = vec3<f32>(test_random(8u * i), test_random(8u * i + 1u), test_random(8u * i + 2u));
  let p = at * vec3<f32>(12.0, 14.0, 14.0) - vec3<f32>(5.5, 8.0, 5.5);
  return select(p, 0.5 * round(2.0 * p), i % 3u == 0u);
}
fn test_normal(i: u32) -> vec3<f32> {
  if (i % 4u == 0u) {
    let which = (i / 4u) % 6u;
    let axis = which / 2u;
    return vec3<f32>(f32(axis == 0u), f32(axis == 1u), f32(axis == 2u)) * (1.0 - 2.0 * f32(which % 2u));
  }
  let z = 2.0 * test_random(8u * i + 3u) - 1.0;
  let turn = 6.2831853 * test_random(8u * i + 4u);
  return vec3<f32>(sqrt(max(1.0 - z * z, 0.0)) * vec2<f32>(cos(turn), sin(turn)), z);
}
@vertex
fn vs_main(in: VertexInput) -> @builtin(position) vec4<f32> {
  return view.view_proj * draw.model * vec4<f32>(in.position, 1.0);
}
@fragment
fn fs_main(@builtin(position) clip: vec4<f32>) -> OpaqueOut {
  let px = vec2<u32>(clip.xy);
  let i = px.x + 96u * px.y;
  let p = test_place(i);
  let n = test_normal(i);
  let both = indirect_diffuse_irradiance_both_sides(p, n);
  let front = indirect_diffuse_irradiance(p, n);
  let back = indirect_diffuse_irradiance(p, -n);
  let off = max(abs(both.front - front), abs(both.back - back));
  var out: OpaqueOut;
  out.hdr = vec4<f32>(max(off.x, max(off.y, off.z)), dot(front, vec3<f32>(1.0)), dot(back, vec3<f32>(1.0)), 1.0);
  out.material = vec2<f32>(0.0, 1.0);
  out.albedo = vec4<f32>(1.0);
  return out;
}
"#;

/// `count` probes that differ from one another. They are more directional than real ones, so that
/// many a field is below zero on one side. `validity` adds a box's 17th number.
fn probes(count: usize, validity: bool) -> String {
    let mut text = String::new();
    for probe in 0..count {
        for i in 0..16 {
            let wave = ((probe * 29 + i * 11) as f32 * 0.43).sin();
            let value = if i % 4 == 0 {
                0.3 + 0.2 * wave
            } else {
                0.5 * wave
            };
            text.push_str(&format!(" {value}"));
        }
        if validity {
            text.push_str([" 1", " 0.4", " 1", " 0"][probe % 4]);
        }
    }
    text
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Baked {
    None,
    /// With its full filter or without.
    Volume(bool),
    Box(bool),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Bounce {
    None,
    Even,
    Grid,
}

fn light(r: &mut Renderer, baked: Baked, bounce: Bounce, traced: bool) {
    r.set_ambient_light(200.0, 150.0, 100.0, 0.6);
    r.set_directional_light(0.4, 0.7, 0.5, 255.0, 255.0, 255.0, 0.0);
    // (an empty text takes the box away as well)
    assert!(r.set_irradiance_volume("", false));
    match baked {
        Baked::None => {}
        // From -2.5 to 5, 2.5 and 5.
        Baked::Volume(full) => {
            let text = format!("-2.5 -2.5 -2.5 2.5 2.5 2.5{}", probes(48, false));
            assert!(r.set_irradiance_volume(&text, full));
            r.set_irradiance_intensity(0.8);
        }
        // From -2.5 to 2.5, 2.5 and 3.5.
        Baked::Box(full) => {
            let text = format!("-2.5 -2.5 -2.5 2.5 5 1.5 3 2 5{}", probes(30, true));
            assert!(r.set_irradiance_box(0.0, &text, full));
            assert!(r.set_irradiance_box_intensity(0.0, 0.8));
        }
    }
    let grid = if bounce == Bounce::Grid {
        bounce_grid()
    } else {
        String::new()
    };
    assert!(r.set_bounce_grid(&grid));
    if bounce != Bounce::None {
        r.set_bounce_light(0.9, 0.7, 0.5, 0.8);
        r.set_bounce_terms(0.7, 0.4);
    }
    // The flag alone: the traced light itself needs ray queries.
    r.lighting_uniforms.bounce_terms[3] = f32::from(u8::from(traced));
}

fn picture(
    eng: &mut EngineState,
    material: u32,
    baked: Baked,
    bounce: Bounce,
    traced: bool,
) -> Vec<[f32; 4]> {
    for _ in 0..2 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        // (a pixel the face does not cover would show a difference of 1)
        r.set_clear_color(255.0, 255.0, 255.0, 255.0);
        r.begin_mode_3d(0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
        light(r, baked, bounce, traced);
        r.submit_material_draw(material, BOX, 0, [0.0; 3], 1.0, [1.0; 4]);
        eng.end_frame();
    }
    let picture = read(&eng.renderer, &eng.renderer.hdr_rt_texture);
    assert_eq!(picture.len(), (SIZE * SIZE) as usize);
    picture
}

#[test]
fn both_sides_are_two_calls() {
    let Some(mut eng) = engine() else { return };
    assert_eq!(SIZE, 96, "the width in the shader");
    let material = eng
        .renderer
        .compile_material(COMPARE)
        .expect("the material");
    let mut seen: Vec<Vec<[f32; 4]>> = Vec::new();
    for baked in [
        Baked::None,
        Baked::Volume(false),
        Baked::Volume(true),
        Baked::Box(false),
        Baked::Box(true),
    ] {
        for bounce in [Bounce::None, Bounce::Even, Bounce::Grid] {
            let what = format!("{baked:?}, bounce {bounce:?}");
            let shown = picture(&mut eng, material, baked, bounce, false);
            for (at, &[off, front, back, _]) in shown.iter().enumerate() {
                // (Rounding alone. A probe of small validity beside one of 1 makes it larger.)
                assert!(
                    off <= 0.0005,
                    "{what}: pixel {at} is {off} apart, front {front}, back {back}"
                );
                assert!(
                    front > 0.01 && back > 0.01,
                    "{what}: pixel {at} has no light: {front}, {back}"
                );
            }
            // Is there anything to compare? The sides differ but in the flat ambient light, and
            // each light gives a picture of its own.
            let sides = shown.iter().filter(|p| (p[1] - p[2]).abs() > 0.05).count();
            if (baked, bounce) != (Baked::None, Bounce::None) {
                assert!(sides > shown.len() / 4, "{what}: {sides} pixels with sides");
            }
            let lights: Vec<_> = shown.iter().map(|p| [0.0, p[1], p[2], 0.0]).collect();
            assert!(
                !seen.contains(&lights),
                "{what}: the picture of another light"
            );
            seen.push(lights);
        }
    }
    // Traced room light brings all of it: neither side has any.
    let traced = picture(&mut eng, material, Baked::Volume(true), Bounce::Grid, true);
    assert!(traced.iter().all(|p| p[..3] == [0.0; 3]), "traced light");
}
