//! `set_material_texture`: a game's own texture in a custom material, read back from the scene's HDR
//! target. It is sampled as stored, repeats and is filtered; it stays through everything that makes
//! the material's bind group again, and unloading it is safe.

use super::indirect_light_tests::{engine_with, read, BOX};
use crate::engine::EngineState;
use crate::gpu;

const SIZE: u32 = 64;
/// The picture's side, in texels. It covers `REPEAT` pixels of the target.
const TEXELS: usize = 4;
const REPEAT: usize = 16;
/// From this row down the shader reads the picture's last mip level, its average. On Android the
/// picture has level 0 only ([`build_rgba_mip_chain`](super::texture_store::build_rgba_mip_chain)).
const AVERAGE_FROM: usize = 48;
/// `load_texture_rgba8`'s kind for linear numbers.
const DATA: u32 = 2;
const OCCLUSION: f64 = 4.0;
const WHITE: Picture = [[255; 4]; TEXELS * TEXELS];

type Picture = [[u8; 4]; TEXELS * TEXELS];

const VERTEX: &str = r#"
#include "material_abi.wgsl"
@vertex
fn vs_main(in: VertexInput) -> @builtin(position) vec4<f32> {
  return draw.mvp * vec4<f32>(in.position, 1.0);
}
"#;

/// The occlusion slot over the whole view, unlit: colour on the left, alpha on the right.
const PICTURE: &str = r#"
@fragment
fn fs_main(@builtin(position) at: vec4<f32>) -> OpaqueOut {
  let level = select(0.0, 2.0, at.y >= 48.0);
  let texel = textureSampleLevel(occ_tex, occ_samp, at.xy / 16.0, level);
  var out: OpaqueOut;
  out.hdr = vec4<f32>(select(texel.rgb, texel.aaa, at.x >= 32.0), 1.0);
  out.material = vec2<f32>(0.0, 1.0);
  out.velocity = vec2<f32>(0.0, 0.0);
  out.albedo = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  return out;
}
"#;

/// The five slots side by side, eight pixels each.
const SLOTS: &str = r#"
@fragment
fn fs_main(@builtin(position) at: vec4<f32>) -> OpaqueOut {
  let uv = at.xy / 16.0;
  var bands = array<vec3<f32>, 5>(
    textureSampleLevel(base_color_tex, base_color_samp, uv, 0.0).rgb,
    textureSampleLevel(normal_tex, normal_samp, uv, 0.0).rgb,
    textureSampleLevel(mr_tex, mr_samp, uv, 0.0).rgb,
    textureSampleLevel(em_tex, em_samp, uv, 0.0).rgb,
    textureSampleLevel(occ_tex, occ_samp, uv, 0.0).rgb,
  );
  var out: OpaqueOut;
  out.hdr = vec4<f32>(bands[min(u32(at.x) / 8u, 4u)], 1.0);
  out.material = vec2<f32>(0.0, 1.0);
  out.velocity = vec2<f32>(0.0, 0.0);
  out.albedo = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  return out;
}
"#;

/// Four different numbers in each texel, black and white side by side in red.
fn picture() -> Picture {
    std::array::from_fn(|i| {
        [
            if i % 2 == 0 { 255 } else { 0 },
            (i * 17) as u8,
            (255 - i * i) as u8,
            (i * 53 % 256) as u8,
        ]
    })
}

fn engine() -> Option<EngineState> {
    let mut eng = engine_with(SIZE, SIZE, gpu::Features::empty())?;
    let r = &mut eng.renderer;
    r.set_manual_exposure(1.0);
    r.set_shadows_enabled(false);
    r.set_aerial_perspective_strength(0.0);
    Some(eng)
}

fn compile(eng: &mut EngineState, fragment: &str) -> u32 {
    eng.renderer
        .compile_material(&format!("{VERTEX}{fragment}"))
        .expect("the material compiles")
}

fn load(eng: &mut EngineState, picture: &Picture) -> f64 {
    let side = TEXELS as u32;
    let texels = picture.as_flattened();
    let handle = eng
        .textures
        .load_texture_rgba8(&mut eng.renderer, side, side, texels, DATA);
    assert!(handle > 0.0);
    handle
}

fn bind(eng: &mut EngineState, material: u32, slot: f64, texture: f64) -> bool {
    eng.textures
        .set_material_texture(&mut eng.renderer, f64::from(material), slot, texture)
}

/// Start a frame of a box that fills the view, drawn with `material`.
fn draw(eng: &mut EngineState, material: u32) {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.begin_mode_3d(0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    r.submit_material_draw(material, BOX, 0, [0.0; 3], 1.0, [1.0; 4]);
}

fn target(eng: &EngineState) -> Vec<[f32; 4]> {
    let pixels = read(&eng.renderer, &eng.renderer.hdr_rt_texture);
    assert_eq!(pixels.len(), (SIZE * SIZE) as usize);
    pixels
}

/// What [`PICTURE`] shows of `picture` at a pixel: a repeating bilinear filter over the stored
/// numbers, or their average where there are mip levels.
fn wanted(picture: &Picture, x: usize, y: usize) -> [f32; 3] {
    let texel = |x: usize, y: usize, c: usize| {
        f32::from(picture[(y % TEXELS) * TEXELS + x % TEXELS][c]) / 255.0
    };
    // The two texels around a pixel's centre and the second one's weight.
    let around = |pixel: usize| {
        let at = (pixel as f32 + 0.5) * TEXELS as f32 / REPEAT as f32 - 0.5 + TEXELS as f32;
        (at as usize, at.fract())
    };
    std::array::from_fn(|c| {
        let c = if x >= SIZE as usize / 2 { 3 } else { c };
        if y >= AVERAGE_FROM && !cfg!(target_os = "android") {
            let sum: f32 = (0..picture.len()).map(|i| texel(i, i / TEXELS, c)).sum();
            return sum / picture.len() as f32;
        }
        let ((x, s), (y, t)) = (around(x), around(y));
        let row = |y: usize| texel(x, y, c) * (1.0 - s) + texel(x + 1, y, c) * s;
        row(y) * (1.0 - t) + row(y + 1) * t
    })
}

/// Draw `material` ([`PICTURE`]) and compare every pixel with `picture`.
#[track_caller]
fn assert_shows(eng: &mut EngineState, material: u32, picture: &Picture, when: &str) {
    draw(eng, material);
    eng.end_frame();
    assert_target(eng, picture, when);
}

#[track_caller]
fn assert_target(eng: &EngineState, picture: &Picture, when: &str) {
    for (i, got) in target(eng).iter().enumerate() {
        let (x, y) = (i % SIZE as usize, i / SIZE as usize);
        let want = wanted(picture, x, y);
        assert!(
            (0..3).all(|c| (got[c] - want[c]).abs() < 0.015),
            "{when}: {got:?} at {x},{y}, not {want:?}"
        );
    }
}

#[test]
fn a_material_shows_the_texture_as_stored_and_white_again_with_zero() {
    let Some(mut eng) = engine() else { return };
    let material = compile(&mut eng, PICTURE);
    let picture = picture();
    let texture = load(&mut eng, &picture);
    assert_shows(&mut eng, material, &WHITE, "before the first call");
    assert!(bind(&mut eng, material, OCCLUSION, texture));
    assert_shows(&mut eng, material, &picture, "bound");

    // Refused, and what is bound stays.
    let id = f64::from(material);
    let refused = [
        (id, 5.0, texture),
        (id, -1.0, texture),
        (id, f64::NAN, texture),
        (id, OCCLUSION, 9999.0),
        (0.0, OCCLUSION, texture),
        (id + 1.0, OCCLUSION, texture),
        // Not whole numbers: cut off, each would name what is bound.
        (id, OCCLUSION + 0.5, 0.0),
        (id + 0.5, OCCLUSION, 0.0),
        (id, OCCLUSION, texture + 0.5),
        (f64::INFINITY, OCCLUSION, 0.0),
    ];
    for (material, slot, texture) in refused {
        let r = &mut eng.renderer;
        assert!(
            !eng.textures
                .set_material_texture(r, material, slot, texture),
            "material {material}, slot {slot}, texture {texture}"
        );
    }
    assert_shows(&mut eng, material, &picture, "after refused calls");

    assert!(bind(&mut eng, material, OCCLUSION, 0.0));
    assert_shows(&mut eng, material, &WHITE, "0");
}

#[test]
fn each_slot_has_its_own_texture() {
    let Some(mut eng) = engine() else { return };
    let material = compile(&mut eng, SLOTS);
    let colour = |slot: usize| [40 + 40 * slot as u8, 20 * slot as u8, 255, 255];
    for slot in 0..5 {
        let texture = load(&mut eng, &[colour(slot); TEXELS * TEXELS]);
        assert!(bind(&mut eng, material, slot as f64, texture));
    }
    draw(&mut eng, material);
    eng.end_frame();
    let pixels = target(&eng);
    for slot in 0..5 {
        let got = pixels[(SIZE / 2 * SIZE) as usize + 8 * slot + 4];
        let want = colour(slot).map(|v| f32::from(v) / 255.0);
        assert!(
            (0..3).all(|c| (got[c] - want[c]).abs() < 0.01),
            "slot {slot}: {got:?}, not {want:?}"
        );
    }
}

#[test]
fn the_texture_stays_when_the_bind_group_is_made_again() {
    let Some(mut eng) = engine() else { return };
    let material = compile(&mut eng, PICTURE);
    let picture = picture();
    let texture = load(&mut eng, &picture);
    assert!(bind(&mut eng, material, OCCLUSION, texture));

    let params = |eng: &mut EngineState, params: &[u8]| {
        let r = &mut eng.renderer;
        r.material_system
            .set_user_params(&r.device, &r.queue, material, params)
            .expect("the parameters are taken");
    };
    params(&mut eng, &[1; 16]);
    assert_shows(&mut eng, material, &picture, "parameters");
    params(&mut eng, &[]);
    assert_shows(&mut eng, material, &picture, "no parameters");

    eng.renderer.set_material_shading_model(material, 1);
    assert_shows(&mut eng, material, &picture, "shading model");
    eng.renderer
        .set_material_foliage(material, [0.2, 0.4, 0.1], 0.5, 0.5);
    assert_shows(&mut eng, material, &picture, "foliage");

    let layer = [255u8; 16];
    let array = eng
        .renderer
        .create_texture_array_ex(&[(&layer[..], 2, 2)], 1, 1);
    assert_ne!(array, 0);
    eng.renderer.set_material_texture_array(material, 0, array);
    assert_shows(&mut eng, material, &picture, "texture array");
    eng.renderer.set_texture_array_anisotropy(8);
    assert_shows(&mut eng, material, &picture, "array anisotropy");

    let probe = eng
        .renderer
        .create_planar_reflection(-5.0, [0.0, 1.0, 0.0], 32);
    eng.renderer.set_material_reflection_probe(material, probe);
    assert_shows(&mut eng, material, &picture, "reflection probe");
    eng.renderer.set_material_reflection_probe(material, 0);
    assert_shows(&mut eng, material, &picture, "no reflection probe");
}

/// The same for a linked probe's picture, here a texture in the probe's place.
#[test]
fn a_linked_probe_stays_when_parameters_are_set() {
    let Some(mut eng) = engine() else { return };
    let shader = PICTURE.replace(
        "occ_tex, occ_samp",
        "planar_reflection_tex, planar_reflection_samp",
    );
    let material = compile(&mut eng, &shader);
    let picture = picture();
    load(&mut eng, &picture);
    let r = &mut eng.renderer;
    let loaded = r.textures.last().expect("the picture's texture");
    let view = loaded.create_view(&Default::default());
    r.material_system
        .set_reflection_probe(&r.device, material, 1, &view)
        .expect("the probe is linked");
    assert_shows(&mut eng, material, &picture, "linked");

    let params = |eng: &mut EngineState, params: &[u8]| {
        let r = &mut eng.renderer;
        r.material_system
            .set_user_params(&r.device, &r.queue, material, params)
            .expect("the parameters are taken");
    };
    params(&mut eng, &[]);
    assert_shows(&mut eng, material, &picture, "no parameters yet");
    params(&mut eng, &[1; 16]);
    assert_shows(&mut eng, material, &picture, "the first parameters");
    params(&mut eng, &[2; 16]);
    assert_shows(&mut eng, material, &picture, "other parameters");
    params(&mut eng, &[]);
    assert_shows(&mut eng, material, &picture, "no parameters");

    // Unlinked, it does not come back.
    eng.renderer.set_material_reflection_probe(material, 0);
    params(&mut eng, &[1; 16]);
    let black = [[0; 4]; TEXELS * TEXELS];
    assert_shows(&mut eng, material, &black, "unlinked");
}

/// A reload that makes the shader an impulse reader, or an ordinary one again, moves the material to
/// the other bind group layout.
#[test]
fn the_texture_stays_through_a_hot_reload() {
    use crate::renderer::material_pipeline::{Bucket, FragmentProfile};
    let Some(mut eng) = engine() else { return };
    let ordinary = format!("{VERTEX}{PICTURE}");
    let impulse = format!("// bloom: reads_impulse\n{ordinary}");
    let path = std::env::temp_dir().join(format!(
        "bloom-material-texture-{}.wgsl",
        std::process::id()
    ));
    std::fs::write(&path, &ordinary).unwrap();
    let material = eng
        .renderer
        .compile_material_from_file(&path, FragmentProfile::Opaque, Bucket::Opaque, false)
        .expect("the material compiles");
    let picture = picture();
    let texture = load(&mut eng, &picture);
    assert!(bind(&mut eng, material, OCCLUSION, texture));
    assert_shows(&mut eng, material, &picture, "from a file");

    for (source, reads) in [(&impulse, true), (&ordinary, false)] {
        std::fs::write(&path, source).unwrap();
        // An event soon after another one, as from the file watcher, is dropped: ask again.
        for _ in 0..50 {
            eng.renderer
                .material_hot_reload
                .test_inject_event(path.clone());
            eng.begin_frame();
            eng.end_frame();
            if eng.renderer.material_system.reads_impulse(material) == reads {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(130));
        }
        assert_eq!(
            eng.renderer.material_system.reads_impulse(material),
            reads,
            "reloaded"
        );
        assert_shows(&mut eng, material, &picture, "reloaded");
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn an_unloaded_texture_gives_white_back_in_every_material() {
    let Some(mut eng) = engine() else { return };
    let materials = [compile(&mut eng, PICTURE), compile(&mut eng, PICTURE)];
    let picture = picture();
    let texture = load(&mut eng, &picture);
    for material in materials {
        assert!(bind(&mut eng, material, OCCLUSION, texture));
        assert_shows(&mut eng, material, &picture, "bound");
    }
    // Between the draw and the frame's end, too.
    draw(&mut eng, materials[0]);
    eng.textures.unload_texture(texture, &mut eng.renderer);
    eng.end_frame();
    assert_target(&eng, &WHITE, "unloaded within the frame");
    eng.textures.unload_texture(texture, &mut eng.renderer);
    assert!(!bind(&mut eng, materials[0], OCCLUSION, texture));

    // The next texture does not turn up in the old one's place.
    let next = load(&mut eng, &picture);
    for material in materials {
        assert_shows(&mut eng, material, &WHITE, "unloaded");
    }
    assert!(bind(&mut eng, materials[1], OCCLUSION, next));
    assert_shows(&mut eng, materials[1], &picture, "another one bound");
}

#[test]
fn a_rewritten_or_replaced_texture_shows_what_is_there_now() {
    let Some(mut eng) = engine() else { return };
    let material = compile(&mut eng, PICTURE);
    let texture = load(&mut eng, &WHITE);
    assert!(bind(&mut eng, material, OCCLUSION, texture));
    let picture = picture();
    let side = TEXELS as u32;
    let texels = picture.as_flattened();
    assert!(eng.textures.update_texture_rgba8(
        &mut eng.renderer,
        texture,
        side,
        side,
        texels,
        DATA
    ));
    assert_shows(&mut eng, material, &picture, "rewritten");

    // Another size makes another texture in the same place.
    let (old, new) = ([10u8, 20, 30, 40], [200u8, 150, 100, 50]);
    let r = &mut eng.renderer;
    let index = r.register_texture_no_mips(1, 1, &old);
    assert!(r.set_material_texture(material, 4, Some(index)));
    assert_shows(&mut eng, material, &[old; TEXELS * TEXELS], "one texel");
    eng.renderer
        .replace_texture_no_mips(index, 2, 2, &new.repeat(4));
    assert_shows(&mut eng, material, &[new; TEXELS * TEXELS], "replaced");
}
