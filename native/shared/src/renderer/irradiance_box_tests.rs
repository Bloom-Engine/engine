//! Irradiance boxes (`set_irradiance_box`): the text and the stored block on the CPU, the lookup on
//! the GPU against the volume of `set_irradiance_volume` and against a plain blend, and what a pixel
//! of either costs:
//!
//!     cargo test --release --lib irradiance_box_tests::what_it_costs -- --ignored --nocapture

use super::indirect_light_tests::{engine, engine_with, read, volume, BOX, SIZE};
use crate::engine::EngineState;
use crate::gpu;
use crate::renderer::irradiance_boxes::{parse, MAX_PROBES, SMALLEST_WEIGHT};
use crate::renderer::lighting_upload::LightingUploadTracker;
use crate::renderer::types::LightingUniforms;
use std::mem::{offset_of, size_of};

/// A probe as text: four rows of four, and the validity.
const PROBE_NUMBERS: usize = 17;

/// A box to be written as text, and the numbers it was made from.
#[derive(Clone)]
struct Baked {
    origin: [f32; 3],
    spacing: [f32; 3],
    count: [usize; 3],
    probes: Vec<[f32; PROBE_NUMBERS]>,
}

impl Baked {
    /// Probes that all differ, each layer along z with a colour of its own; validity 1.
    fn new(count: [usize; 3]) -> Self {
        let layer = count[0] * count[1];
        let probes = (0..layer * count[2]).map(|probe| {
            std::array::from_fn(|i| {
                let wave = ((probe * 31 + i * 7) as f32 * 0.61).sin();
                let of_the_layer = ((probe / layer * 3 + i / 4) as f32 * 1.7).sin();
                match i {
                    16 => 1.0,
                    _ if i % 4 == 0 => 0.6 + 0.3 * of_the_layer + 0.1 * wave,
                    _ => 0.15 * wave,
                }
            })
        });
        Self {
            origin: [-2.0, 0.5, -20.0],
            spacing: [1.5, 1.25, 3.5],
            count,
            probes: probes.collect(),
        }
    }

    /// Every kind of validity, whole cells of unusable probes among them.
    fn with_mixed_validity(mut self) -> Self {
        let layer = self.count[0] * self.count[1];
        for (at, probe) in self.probes.iter_mut().enumerate() {
            let solid = (3..5).contains(&(at / layer));
            probe[16] = if solid {
                0.0
            } else {
                [1.0, 0.0, 0.3, 1.0, 0.75][at * 7 % 5]
            };
        }
        self
    }

    fn text(&self) -> String {
        let [a, b, c] = self.origin;
        let [d, e, f] = self.spacing;
        let [g, h, i] = self.count;
        let mut text = format!("{a} {b} {c} {d} {e} {f} {g} {h} {i}\n");
        for value in self.probes.iter().flatten() {
            text.push_str(&format!("{value} "));
        }
        text
    }

    fn far_corner(&self) -> [f32; 3] {
        std::array::from_fn(|a| self.origin[a] + (self.count[a] - 1) as f32 * self.spacing[a])
    }
}

fn set(lighting: &mut LightingUniforms, baked: &Baked, contact: bool) {
    assert!(lighting.set_irradiance_box(0.0, &baked.text(), contact));
}

fn stored_weight(lighting: &LightingUniforms, probe: usize) -> u8 {
    (lighting.irradiance_validity[probe / 16][probe / 4 % 4] >> (probe % 4 * 8)) as u8
}

fn stored_rows(lighting: &LightingUniforms, probe: usize) -> [f32; 16] {
    std::array::from_fn(|i| {
        let word = lighting.irradiance_probes[2 * probe + i / 8][i / 2 % 4];
        half::f16::from_bits((word >> (i % 2 * 16)) as u16).to_f32()
    })
}

/// What the text says about a place and a normal, by the plain rules: the blend of the probes round
/// it (all eight, or the tetrahedron's four), each also by its `weight`, and the open sky outside.
/// Rows and weights come from the caller, so that a test can leave the engine's own out of it.
fn expected(
    baked: &Baked,
    rows: &dyn Fn(usize) -> [f32; 16],
    weight: &dyn Fn(usize) -> f32,
    full: bool,
    [p, n]: [[f32; 3]; 2],
    [sky, sun]: [[f32; 3]; 2],
) -> [f32; 3] {
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let grid: [f32; 3] = std::array::from_fn(|a| (p[a] - baked.origin[a]) / baked.spacing[a]);
    let cell: [f32; 3] = std::array::from_fn(|a| grid[a].clamp(0.0, (baked.count[a] - 1) as f32));
    let low: [usize; 3] = std::array::from_fn(|a| (cell[a] as usize).min(baked.count[a] - 2));
    let f: [f32; 3] = std::array::from_fn(|a| cell[a] - low[a] as f32);
    // The axes from the largest share to the smallest: the tetrahedron's way from corner to corner.
    let mut order = [0, 1, 2];
    order.sort_by(|&a, &b| f[b].total_cmp(&f[a]));
    let (mut sum, mut weights) = ([0f32; 4], 0f32);
    for corner in 0..8usize {
        let share = if full {
            (0..3)
                .map(|a| {
                    if corner >> a & 1 == 1 {
                        f[a]
                    } else {
                        1.0 - f[a]
                    }
                })
                .product()
        } else {
            let steps = corner.count_ones() as usize;
            if order[..steps].iter().any(|&a| corner >> a & 1 == 0) {
                continue;
            }
            let from = if steps == 0 { 1.0 } else { f[order[steps - 1]] };
            from - if steps == 3 { 0.0 } else { f[order[steps]] }
        };
        let at: [usize; 3] = std::array::from_fn(|a| low[a] + (corner >> a & 1));
        let probe = at[0] + baked.count[0] * (at[1] + baked.count[1] * at[2]);
        let (rows, share) = (rows(probe), share * weight(probe));
        for (sum, row) in sum.iter_mut().zip(rows.chunks_exact(4)) {
            *sum += share * (row[0] + dot([row[1], row[2], row[3]], n));
        }
        weights += share;
    }
    let away: [f32; 3] = std::array::from_fn(|a| grid[a] - cell[a]);
    let edge = (1.0 - dot(away, away).sqrt()).clamp(0.0, 1.0);
    let sun = sun.map(|v| v / dot(sun, sun).sqrt());
    let open = 0.82 + 0.58 * n[1] + 0.18 * dot(n, sun);
    std::array::from_fn(|c| {
        let inside = (sum[c] / weights).max(0.0) + sky[c] * (sum[3] / weights).max(0.06);
        sky[c] * open * (1.0 - edge) + inside * edge
    })
}

// ---- On the CPU ----

#[test]
fn a_text_that_is_not_a_box_changes_nothing() {
    let good = Baked::new([4, 3, 5]);
    let mut lighting = LightingUniforms::defaults();
    set(&mut lighting, &good, true);
    assert!(lighting.set_irradiance_box_intensity(0.0, 0.7));
    let before = lighting;
    let same = |lighting: &LightingUniforms, what: &str| {
        assert!(
            bytemuck::bytes_of(lighting) == bytemuck::bytes_of(&before),
            "{what} changed the block"
        );
    };
    let other = Baked::new([2, 2, 3]);
    let changed = |change: &dyn Fn(&mut Vec<String>)| {
        let mut words: Vec<String> = other.text().split_whitespace().map(str::to_owned).collect();
        change(&mut words);
        words.join(" ")
    };
    let word = |at: usize, value: &str| changed(&|words| words[at] = value.to_owned());
    let mut too_many = Baked::new([4, 5, 13]).text();
    assert_eq!(4 * 5 * 13, MAX_PROBES + 4);
    too_many.push(' ');
    let mut solid = other.clone();
    solid.probes.iter_mut().for_each(|probe| probe[16] = 0.0);
    let cases = [
        ("a missing number", changed(&|words| drop(words.pop()))),
        (
            "a number too many",
            changed(&|words| words.push("1".into())),
        ),
        ("white space only", " \n".into()),
        ("a word", word(12, "abc")),
        ("not a number", word(12, "NaN")),
        ("an infinite number", word(1, "inf")),
        ("no spacing", word(3, "0")),
        ("a negative spacing", word(4, "-1")),
        ("half a probe", word(6, "2.5")),
        ("one probe a side", word(6, "1")),
        ("a negative count", word(7, "-2")),
        ("a huge count", word(8, "4294967298")),
        ("too many probes", too_many),
        ("a validity above 1", word(9 + 16, "1.01")),
        ("a negative validity", word(9 + 16, "-0.01")),
        ("a coefficient past a half float", word(9, "65505")),
        ("no usable probe", solid.text()),
    ];
    for (what, text) in cases {
        assert!(!lighting.set_irradiance_box(0.0, &text, false), "{what}");
        same(&lighting, what);
    }
    for which in [1.0, 2.0, -1.0, 0.5, f64::NAN] {
        assert!(!lighting.set_irradiance_box(which, &other.text(), false));
        assert!(!lighting.set_irradiance_box(which, "", false));
        assert!(!lighting.set_irradiance_box_intensity(which, 2.0));
        same(&lighting, "a box that does not exist");
    }
    for value in [f64::NAN, f64::INFINITY, 1e300] {
        assert!(!lighting.set_irradiance_box_intensity(0.0, value));
        same(&lighting, "an intensity that is no number");
    }
    assert!(lighting.set_irradiance_box(0.0, &other.text(), false));
    assert_eq!(lighting.irradiance_boxes[0].origin[3], 1.0, "the intensity");
    assert!(lighting.set_irradiance_box(0.0, "", false));
    assert_eq!(lighting.irradiance_state, [0.0; 4]);
    assert!(!lighting.set_irradiance_box_intensity(0.0, 2.0), "no box");
}

/// Data fitted to pictures uses probes inside walls on purpose: with validity 1 the engine must not
/// touch them.
#[test]
fn validity_one_everywhere_is_the_plain_blend() {
    let mut baked = Baked::new([4, 3, 16]);
    // Black, negative and very bright probes among them: nothing for the engine to judge.
    baked.probes[17][..16].fill(0.0);
    baked.probes[18][..16].fill(-3.0);
    baked.probes[19][..16].fill(60000.0);
    let mut lighting = LightingUniforms::defaults();
    set(&mut lighting, &baked, false);
    for (at, probe) in baked.probes.iter().enumerate() {
        assert_eq!(stored_weight(&lighting, at), 255, "probe {at}");
        let sent: [f32; 16] = std::array::from_fn(|i| half::f16::from_f32(probe[i]).to_f32());
        assert_eq!(stored_rows(&lighting, at), sent, "probe {at}");
    }
    // And with equal weights the weighted blend is the blend without any.
    let rows = |at: usize| stored_rows(&lighting, at);
    let stored = |at: usize| f32::from(stored_weight(&lighting, at));
    for i in 0..4000 {
        let p = std::array::from_fn(|a| {
            let along = ((i * [7, 13, 29][a] + 3) % 101) as f32 / 100.0 * 1.4 - 0.2;
            baked.origin[a] + along * (baked.far_corner()[a] - baked.origin[a])
        });
        let around = [[0.48, 0.6, 0.64], [-0.48, -0.6, 0.64]][i % 2];
        let light = [[0.5, 0.4, 0.3], [0.4, 0.7, 0.5]];
        for full in [false, true] {
            let weighed = expected(&baked, &rows, &stored, full, [p, around], light);
            let plain = expected(&baked, &rows, &|_| 1.0, full, [p, around], light);
            for (a, b) in weighed.into_iter().zip(plain) {
                assert!((a - b).abs() <= 1e-4 + 1e-5 * b.abs(), "{p:?}: {a} and {b}");
            }
        }
    }
}

#[test]
fn only_probes_of_validity_zero_are_filled() {
    // One usable probe in a corner reaches all of them.
    let mut baked = Baked::new([4, 4, 16]);
    assert_eq!(baked.probes.len(), MAX_PROBES);
    let one = baked.probes[255];
    for probe in &mut baked.probes[..255] {
        *probe = [60000.0; PROBE_NUMBERS];
        probe[16] = 0.0;
    }
    let parsed = parse(&baked.text()).expect("a box");
    for (at, rows) in parsed.probes.iter().enumerate() {
        for (value, one) in rows.as_flattened().iter().zip(one) {
            assert!((value - one).abs() < 1e-3, "probe {at}: {value}, not {one}");
        }
        let weight = if at == 255 { 255 } else { SMALLEST_WEIGHT };
        assert_eq!(parsed.weights[at], weight, "probe {at}");
    }

    // The mean of the neighbours, the nearer the more: along x they are 1 m away, along z 4 m.
    let mut baked = Baked::new([3, 2, 3]);
    baked.spacing = [1.0, 100.0, 4.0];
    let at = |x: usize, z: usize| x + 6 * z;
    for (i, probe) in baked.probes.iter_mut().enumerate() {
        *probe = [9.0; PROBE_NUMBERS];
        probe[16] = 0.0;
        let value = [(at(0, 1), 1.0), (at(2, 1), 2.0), (at(1, 0), 6.0)];
        if let Some((_, value)) = value.into_iter().find(|(at, _)| *at == i) {
            *probe = [value; PROBE_NUMBERS];
            // Very little validity still is some: its numbers stay, and count here in full.
            probe[16] = if i == at(1, 0) { 0.001 } else { 0.5 };
        }
    }
    let parsed = parse(&baked.text()).expect("a box");
    let mean = (1.0 + 2.0 + 6.0 / 4.0) / (1.0 + 1.0 + 1.0 / 4.0);
    assert!((parsed.probes[at(1, 1)][2][1] - mean).abs() < 1e-5);
    assert_eq!(parsed.probes[at(1, 0)], [[6.0; 4]; 4]);
    assert_eq!(parsed.weights[at(1, 0)], SMALLEST_WEIGHT);
    assert_eq!(parsed.weights[at(0, 1)], 128);
    assert!(parsed.weights.iter().all(|&w| w >= SMALLEST_WEIGHT));
}

#[test]
fn a_box_stays_over_frames_and_goes_up_once() {
    let mut lighting = LightingUniforms::defaults();
    let mut tracker = LightingUploadTracker::new(lighting);
    let mut uploaded = |lighting: &LightingUniforms| -> Vec<std::ops::Range<usize>> {
        tracker.plan(lighting).ranges().cloned().collect()
    };
    let boxes = offset_of!(LightingUniforms, irradiance_state);
    // The outer box's probes are the first half of the last field.
    let inner_probes = size_of::<LightingUniforms>() - MAX_PROBES * 32;

    set(&mut lighting, &Baked::new([4, 4, 16]), true);
    let ranges = uploaded(&lighting);
    assert_eq!(ranges.len(), 1, "{ranges:?}");
    assert!(
        ranges[0].start >= boxes && ranges[0].end <= inner_probes,
        "{ranges:?}"
    );

    let before = lighting;
    lighting = lighting.next_frame();
    assert!(bytemuck::bytes_of(&lighting)[boxes..] == bytemuck::bytes_of(&before)[boxes..]);
    assert!(uploaded(&lighting).is_empty(), "nothing changed");
    // What an ordinary frame changes does not take the box along.
    lighting.camera_pos[0] = 5.0;
    lighting.specular_history[0] = 0.5;
    assert!(uploaded(&lighting).iter().all(|range| range.end <= boxes));

    assert!(lighting.set_irradiance_box_intensity(0.0, 0.5));
    let bytes: usize = uploaded(&lighting).iter().map(|range| range.len()).sum();
    assert_eq!(bytes, 4, "the intensity alone");
    assert!(lighting.set_irradiance_box(0.0, "", false));
    let ranges = uploaded(&lighting);
    let probes = offset_of!(LightingUniforms, irradiance_validity);
    assert!(ranges.iter().all(|range| range.end <= probes), "{ranges:?}");
    // The second box's words were never touched.
    let block = bytemuck::bytes_of(&lighting);
    assert!(block[inner_probes..].iter().all(|&byte| byte == 0));
}

// ---- On the GPU ----

/// A face that fills the picture; each pixel shows LIGHT(p, n) for a place `p` between LOW and HIGH
/// and a normal `n` that follow from the pixel alone.
const PLACES: &str = r#"
#include "material_abi.wgsl"
#include "common/indirect_light.wgsl"
// indirect_diffuse_irradiance as it was before there were boxes: the test of the uniform block and
// the volume's function, with nothing round them.
fn light_before(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  if (traced_light_carries_diffuse()) { return vec3<f32>(0.0); }
  var light = lighting.ambient.rgb * lighting.ambient.a;
  if (lighting.probe_origin.w > 0.0) { light = irradiance_grid(p, n, light); }
  return light + bounce_irradiance(p, n);
}
@vertex
fn vs_main(in: VertexInput) -> @builtin(position) vec4<f32> {
  return view.view_proj * draw.model * vec4<f32>(in.position, 1.0);
}
@fragment
fn fs_main(@builtin(position) clip: vec4<f32>) -> OpaqueOut {
  var out: OpaqueOut;
  out.hdr = vec4<f32>(shade(clip.xy), 1.0);
  out.material = vec2<f32>(0.0, 1.0);
  out.albedo = vec4<f32>(1.0);
  return out;
}
"#;

fn vector([x, y, z]: [f32; 3]) -> String {
    format!("vec3<f32>({x:?}, {y:?}, {z:?})")
}

/// Pixels with whole numbers for places, which `place` has on the CPU.
fn places(light: &str, low: [f32; 3], high: [f32; 3]) -> String {
    let (low, high) = (vector(low), vector(high));
    format!(
        "{PLACES}
fn shade(at: vec2<f32>) -> vec3<f32> {{
  let px = vec2<u32>(at);
  let share = vec3<f32>(vec3<u32>(px, (px.x * 7u + px.y * 13u) % 96u)) / 95.0;
  let p = {low} + ({high} - {low}) * share;
  let turn = vec3<u32>(px.x, px.y, (px.x + px.y) / 2u) % 2u;
  let n = vec3<f32>(0.48, 0.6, 0.64) * (1.0 - 2.0 * vec3<f32>(turn));
  return {light}(p, n);
}}"
    )
}

fn place(pixel: usize, low: [f32; 3], high: [f32; 3]) -> [[f32; 3]; 2] {
    let (x, y) = (pixel % SIZE as usize, pixel / SIZE as usize);
    let share = [x, y, (x * 7 + y * 13) % 96].map(|v| v as f32 / 95.0);
    let turn = [x % 2, y % 2, (x + y) / 2 % 2].map(|v| 1.0 - 2.0 * v as f32);
    [
        std::array::from_fn(|a| low[a] + (high[a] - low[a]) * share[a]),
        std::array::from_fn(|a| [0.48, 0.6, 0.64][a] * turn[a]),
    ]
}

fn frame(eng: &mut EngineState, material: u32) {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.set_clear_color(0.0, 0.0, 0.0, 255.0);
    r.begin_mode_3d(0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    r.set_ambient_light(200.0, 150.0, 100.0, 0.6);
    r.set_directional_light(0.4, 0.7, 0.5, 255.0, 255.0, 255.0, 0.0);
    r.submit_material_draw(material, BOX, 0, [0.0; 3], 1.0, [1.0; 4]);
    eng.end_frame();
}

fn picture(eng: &mut EngineState, material: u32) -> Vec<[f32; 4]> {
    for _ in 0..2 {
        frame(eng, material);
    }
    let picture = read(&eng.renderer, &eng.renderer.hdr_rt_texture);
    assert_eq!(picture.len(), (SIZE * SIZE) as usize);
    assert!(
        picture.iter().all(|p| p[..3].iter().any(|&v| v > 0.0)),
        "the face does not fill the picture"
    );
    picture
}

/// The first pixel further apart than what two half floats and two ways to add up leave.
fn assert_close(a: &[[f32; 4]], b: &[[f32; 4]], what: &str) {
    for (at, (a, b)) in a.iter().zip(b).enumerate() {
        let far = (0..3).any(|c| (a[c] - b[c]).abs() > 0.003 + 0.003 * b[c]);
        assert!(!far, "{what}: pixel {at} is {a:?}, not {b:?}");
    }
}

/// The volume's pictures are the same to the bit as with its function alone.
#[test]
fn the_volumes_pictures_do_not_change() {
    let Some(mut eng) = engine() else { return };
    let (low, high) = ([-4.0; 3], [6.5; 3]);
    let [before, now] = ["light_before", "indirect_diffuse_irradiance"].map(|light| {
        let source = places(light, low, high);
        eng.renderer.compile_material(&source).expect("a material")
    });
    let mut seen: Vec<Vec<[f32; 4]>> = Vec::new();
    for (what, data, contact) in [
        ("no volume", String::new(), false),
        ("the volume", volume(-2.5, 2.5), false),
        ("the volume with contact", volume(-2.5, 2.5), true),
    ] {
        assert!(eng.renderer.set_irradiance_volume(&data, contact));
        let (before, now) = (picture(&mut eng, before), picture(&mut eng, now));
        let differ = before.iter().zip(&now).filter(|(a, b)| a != b).count();
        let values = before.iter().flatten().zip(now.iter().flatten());
        let most = values.map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert_eq!(
            differ, 0,
            "{what}: that many pixels differ, by {most} at most"
        );
        assert!(!seen.contains(&now), "{what}: the picture of another case");
        seen.push(now);
    }
}

#[test]
fn a_box_of_the_volumes_probes_gives_the_volumes_light() {
    let Some(mut eng) = engine() else { return };
    let text = volume(-2.5, 2.5);
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut boxed = format!("{} 4 3 4", words[..6].join(" "));
    for probe in words[6..].chunks(16) {
        boxed.push_str(&format!(" {} 1", probe.join(" ")));
    }
    let source = places("indirect_diffuse_irradiance", [-6.0; 3], [8.0; 3]);
    let material = eng.renderer.compile_material(&source).expect("a material");
    let none = picture(&mut eng, material);
    for contact in [false, true] {
        let r = &mut eng.renderer;
        assert!(r.set_irradiance_volume(&text, contact));
        r.set_irradiance_intensity(1.0);
        let old = picture(&mut eng, material);
        assert!(eng.renderer.set_irradiance_box(0.0, &boxed, contact));
        assert_eq!(eng.renderer.lighting_uniforms.probe_origin[3], 0.0);
        let new = picture(&mut eng, material);
        assert_close(&new, &old, &format!("contact {contact}"));
        assert!(old != none);

        // Each takes the other's place, and an empty string takes whichever is on.
        assert!(eng.renderer.set_irradiance_box_intensity(0.0, 0.25));
        assert!(picture(&mut eng, material) != new, "the intensity");
        assert!(eng.renderer.set_irradiance_volume(&text, contact));
        assert!(picture(&mut eng, material) == old, "the volume again");
        assert!(eng.renderer.set_irradiance_box(0.0, &boxed, contact));
        assert!(eng.renderer.set_irradiance_volume("", false));
        assert!(picture(&mut eng, material) == none, "neither");
    }
}

#[test]
fn a_box_of_any_shape_is_the_blend_of_its_probes() {
    let Some(mut eng) = engine() else { return };
    let plain = Baked::new([4, 3, 16]);
    let mixed = plain.clone().with_mixed_validity();
    let largest = Baked::new([2, 32, 4]);
    // More than one spacing past the probes on every side, so the open sky is in it as well.
    for (what, baked) in [
        ("validity 1", &plain),
        ("mixed validity", &mixed),
        ("256 probes", &largest),
    ] {
        let (first, last) = (baked.origin, baked.far_corner());
        let low = std::array::from_fn(|a| first[a] - 1.2 * baked.spacing[a]);
        let high = std::array::from_fn(|a| last[a] + 1.2 * baked.spacing[a]);
        let source = places("indirect_diffuse_irradiance", low, high);
        let material = eng.renderer.compile_material(&source).expect("a material");
        for contact in [false, true] {
            let r = &mut eng.renderer;
            assert!(r.set_irradiance_box(0.0, &baked.text(), contact));
            let shown = picture(&mut eng, material);
            let lighting = &eng.renderer.lighting_uniforms;
            assert_eq!(lighting.irradiance_contact(), f32::from(u8::from(contact)));
            let [r, g, b, a] = lighting.ambient;
            let [x, y, z, _] = lighting.light_dir;
            let light = [[r * a, g * a, b * a], [x, y, z]];
            // Validity 1 against the numbers as they were sent, else as they were filled.
            let sent = |at: usize| std::array::from_fn(|i| baked.probes[at][i]);
            let filled = |at: usize| stored_rows(lighting, at);
            let weight = |at: usize| f32::from(stored_weight(lighting, at));
            let is_plain = baked.probes.iter().all(|probe| probe[16] == 1.0);
            let expected: Vec<[f32; 4]> = (0..shown.len())
                .map(|pixel| {
                    let place = place(pixel, low, high);
                    let [r, g, b] = if is_plain {
                        expected(baked, &sent, &|_| 1.0, contact, place, light)
                    } else {
                        expected(baked, &filled, &weight, contact, place, light)
                    };
                    [r, g, b, 1.0]
                })
                .collect();
            assert_close(&shown, &expected, &format!("{what}, contact {contact}"));
            // The box went up with the first frame. The second had the view's data to send at most.
            let sent = eng
                .renderer
                .lighting_upload_tracker
                .frame_stats()
                .byte_count;
            let view = offset_of!(LightingUniforms, irradiance_state);
            assert!(
                sent <= view as u64,
                "{what}: {sent} bytes in a steady frame"
            );
        }
    }
}

// ---- What it costs ----

/// Mean times of a block of frames, in milliseconds.
#[derive(Clone, Copy)]
struct Times {
    /// The GPU's busy time of the whole frame. Not one pass: passes overlap on a tile-based GPU.
    gpu: f64,
    /// On the clock, with the wait for the GPU that the profiler adds.
    wall: f64,
}

fn block(eng: &mut EngineState, material: u32, frames: usize) -> Times {
    eng.profiler.set_enabled(false);
    eng.profiler.set_enabled(true);
    let start = std::time::Instant::now();
    for _ in 0..frames {
        frame(eng, material);
    }
    Times {
        gpu: eng.profiler.avg_frame_gpu_us() / 1000.0,
        wall: start.elapsed().as_secs_f64() * 1000.0 / frames as f64,
    }
}

/// The value a share of the way up the sorted ones.
fn at(values: &[f64], share: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[((sorted.len() - 1) as f64 * share).round() as usize]
}

/// Every pixel looks its light up once, and REPEAT times at places a little apart: the difference is
/// REPEAT - 1 lookups and nothing else. The volume and no volume are measured with the shader from
/// before the boxes too, in the same rounds, so what the boxes added to them shows as a paired
/// difference. (The block is the larger one in both; only its size in memory differs from before.)
#[test]
#[ignore = "a measurement: IRRADIANCE_ROUNDS, _FRAMES, _WIDTH, _HEIGHT, _REPEAT"]
fn what_it_costs() {
    let number = |name: &str, or: usize| {
        std::env::var(name).map_or(or, |v| v.parse().expect("a whole number"))
    };
    let rounds = number("IRRADIANCE_ROUNDS", 16).max(4);
    // (the profiler keeps the last 120)
    let frames = number("IRRADIANCE_FRAMES", 20).clamp(1, 120);
    let width = number("IRRADIANCE_WIDTH", 1920) as u32;
    let height = number("IRRADIANCE_HEIGHT", 1080) as u32;
    let repeat = number("IRRADIANCE_REPEAT", 16).max(2);
    let timed = gpu::Features::TIMESTAMP_QUERY;
    let Some(mut eng) = engine_with(width, height, timed)
        .filter(|eng| eng.renderer.device_features().contains(timed))
    else {
        println!("no GPU timestamps here: nothing measured");
        return;
    };
    // Both 48 probes and these fill the same places; a pixel is next to its neighbours in them.
    let baked = Baked::new([4, 3, 16]).with_mixed_validity();
    let (low, high) = (baked.origin, baked.far_corner());
    let old = {
        let step: [f32; 3] = std::array::from_fn(|a| (high[a] - low[a]) / [3.0, 2.0, 3.0][a]);
        let probes = volume(0.0, 1.0);
        let probes: Vec<&str> = probes.split_whitespace().skip(6).collect();
        let header = low.iter().chain(&step).map(|v| format!("{v} "));
        header.collect::<String>() + &probes.join(" ")
    };
    let mut materials = |light: &str| {
        [1, repeat].map(|repeat| {
            let (low, high) = (vector(low), vector(high));
            let source = format!(
                "{PLACES}
fn shade(at: vec2<f32>) -> vec3<f32> {{
  let share = at / vec2<f32>({width}.0, {height}.0);
  let p = {low} + ({high} - {low}) * vec3<f32>(share, 0.5 * (share.x + share.y)) * 0.9;
  var sum = vec3<f32>(0.0);
  for (var i = 0; i < {repeat}; i++) {{
    let n = normalize(vec3<f32>(0.48, 0.6, 0.64 - 0.05 * f32(i)));
    sum += {light}(p + f32(i) * vec3<f32>(0.013, 0.007, 0.031), n);
  }}
  return sum / {repeat}.0;
}}"
            );
            eng.renderer.compile_material(&source).expect("a material")
        })
    };
    let before = materials("light_before");
    let now = materials("indirect_diffuse_irradiance");
    #[derive(Clone, Copy, PartialEq)]
    enum Light {
        None,
        Volume,
        Box,
    }
    let cases = [
        ("none, before", Light::None, false, before),
        ("none", Light::None, false, now),
        ("volume, before", Light::Volume, false, before),
        ("volume", Light::Volume, false, now),
        ("volume + contact, before", Light::Volume, true, before),
        ("volume + contact", Light::Volume, true, now),
        ("box", Light::Box, false, now),
        ("box + contact", Light::Box, true, now),
    ];
    let set = |eng: &mut EngineState, light: Light, contact: bool| {
        let r = &mut eng.renderer;
        assert!(r.set_irradiance_volume("", false));
        match light {
            Light::None => {}
            Light::Volume => assert!(r.set_irradiance_volume(&old, contact)),
            Light::Box => assert!(r.set_irradiance_box(0.0, &baked.text(), contact)),
        }
    };
    // Is the light there, all over the picture?
    for (name, light, contact, materials) in cases {
        set(&mut eng, light, contact);
        for material in materials {
            frame(&mut eng, material);
            frame(&mut eng, material);
            let picture = read(&eng.renderer, &eng.renderer.hdr_rt_texture);
            assert_eq!(picture.len(), (width * height) as usize);
            assert!(picture.iter().all(|p| p[1] > 0.0), "{name}: black pixels");
        }
    }
    // Each round has every case once and starts one further on, so a busy machine weighs on all.
    let count = cases.len() * 2;
    let mut runs: Vec<Vec<Times>> = vec![Vec::with_capacity(rounds); count];
    for round in 0..=rounds {
        for step in 0..count {
            let which = (step + round) % count;
            let (_, light, contact, materials) = cases[which / 2];
            set(&mut eng, light, contact);
            // (the frame that sends a box up is not in the time)
            frame(&mut eng, materials[which % 2]);
            let times = block(&mut eng, materials[which % 2], frames);
            // The first round warms up.
            if round > 0 {
                runs[which].push(times);
            }
        }
    }
    println!(
        "irradiance: {width} x {height}, every pixel; {rounds} rounds of {frames} frames; \
         milliseconds of the whole frame"
    );
    let of =
        |run: usize, get: fn(&Times) -> f64| -> Vec<f64> { runs[run].iter().map(get).collect() };
    let gpu: fn(&Times) -> f64 = |t| t.gpu;
    let wall: fn(&Times) -> f64 = |t| t.wall;
    // One lookup a pixel, free of the rest of the frame.
    let lookup = |case: usize| -> Vec<f64> {
        let (once, often) = (of(2 * case, gpu), of(2 * case + 1, gpu));
        let pairs = often.iter().zip(&once);
        pairs.map(|(a, b)| (a - b) / (repeat - 1) as f64).collect()
    };
    for (case, (name, ..)) in cases.iter().enumerate() {
        println!(
            "irradiance: {name:<25} GPU {:.3} with one lookup a pixel, {:.3} with {repeat}; on the \
             clock {:.3} and {:.3}; a lookup {:.4}",
            at(&of(2 * case, gpu), 0.5),
            at(&of(2 * case + 1, gpu), 0.5),
            at(&of(2 * case, wall), 0.5),
            at(&of(2 * case + 1, wall), 0.5),
            at(&lookup(case), 0.5),
        );
    }
    // The lookups' own time, or nothing this prints is worth reading.
    let (once, often) = (at(&of(4, gpu), 0.5), at(&of(5, gpu), 0.5));
    if often < 1.5 * once {
        println!(
            "irradiance: NOT VALID: {repeat} lookups took {often:.3} ms and one {once:.3}, which is \
             too little growth to tell them from the rest (more IRRADIANCE_REPEAT?)"
        );
        return;
    }
    for (what, a, b) in [
        ("none: now - before", 1, 0),
        ("volume: now - before", 3, 2),
        ("volume + contact: now - before", 5, 4),
        ("volume - none", 3, 1),
        ("box - volume", 6, 3),
        ("box + contact - volume + contact", 7, 5),
    ] {
        let difference = |a: Vec<f64>, b: Vec<f64>| -> Vec<f64> {
            a.iter().zip(&b).map(|(a, b)| a - b).collect()
        };
        let frame = difference(of(2 * a, gpu), of(2 * b, gpu));
        let lookup = difference(lookup(a), lookup(b));
        println!(
            "irradiance: {what:<33} the frame {:+.3} (half of the rounds {:+.3} to {:+.3}); a lookup \
             {:+.4} ({:+.4} to {:+.4})",
            at(&frame, 0.5),
            at(&frame, 0.25),
            at(&frame, 0.75),
            at(&lookup, 0.5),
            at(&lookup, 0.25),
            at(&lookup, 0.75),
        );
    }
}
