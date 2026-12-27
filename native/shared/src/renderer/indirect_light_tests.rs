//! The indirect light of custom materials (shaders/common/indirect_light.wgsl) against the built-in
//! material's: one box, once with each, compared in the HDR target.

use crate::engine::EngineState;
use crate::gpu;
use crate::renderer::material_pipeline::{Bucket, FragmentProfile};
use crate::renderer::quality_readback::ReadbackKind;
use crate::renderer::Renderer;

pub(super) const SIZE: u32 = 96;
pub(super) const BOX: u64 = 0x1D_0001;

const PLAIN: &str = r#"
#include "material_abi.wgsl"
#include "common/indirect_light.wgsl"
struct VsOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) world: vec3<f32>,
  @location(1) normal: vec3<f32>,
};
@vertex
fn vs_main(in: VertexInput) -> VsOut {
  var out: VsOut;
  // (the view's matrix, not draw.mvp, which is the main camera's in a planar probe too)
  out.clip = view.view_proj * draw.model * vec4<f32>(in.position, 1.0);
  out.world = (draw.model * vec4<f32>(in.position, 1.0)).xyz;
  out.normal = (draw.model * vec4<f32>(in.normal, 0.0)).xyz;
  return out;
}
@fragment
fn fs_main(in: VsOut) -> OpaqueOut {
  var out: OpaqueOut;
  out.hdr = vec4<f32>(indirect_diffuse_irradiance(in.world, normalize(in.normal)), 1.0);
  out.material = vec2<f32>(0.0, 1.0);
  out.albedo = vec4<f32>(1.0);
  return out;
}
"#;

/// `PLAIN` as a refractive material, which binds the scene's colour and depth too.
fn refractive() -> String {
    let head = PLAIN.split("@fragment").next().unwrap();
    format!(
        "{head}@fragment
fn fs_main(in: VsOut, @builtin(front_facing) front: bool) -> TranslucentOut {{
  let behind = textureSampleLevel(scene_color_tex, scene_color_samp, vec2<f32>(0.5), 0.0).rgb;
  if (!front) {{ discard; }}
  var out: TranslucentOut;
  out.hdr = vec4<f32>(indirect_diffuse_irradiance(in.world, normalize(in.normal)) + 0.0 * behind, 1.0);
  return out;
}}"
    )
}

/// `PLAIN` instanced, bent by nothing in the impulse field.
fn instanced() -> String {
    let source = PLAIN
        .replace(
            "fn vs_main(in: VertexInput) -> VsOut {",
            "fn vs_main(in: VertexInput, @location(7) at: vec3<f32>) -> VsOut {
  let root = vec4<f32>(at + impulse_at(at.xz), 0.0);",
        )
        .replace(
            "view.view_proj * draw.model * vec4<f32>(in.position, 1.0)",
            "view.view_proj * (vec4<f32>(in.position, 1.0) + root)",
        )
        .replace(
            "(draw.model * vec4<f32>(in.position, 1.0)).xyz",
            "in.position + root.xyz",
        );
    assert_eq!(source.matches("root").count(), 3);
    format!("// bloom: reads_impulse\n{source}")
}

pub(super) fn engine() -> Option<EngineState> {
    engine_with(SIZE, SIZE, gpu::Features::empty())
}

/// With those of the `wanted` features that the device has.
pub(super) fn engine_with(width: u32, height: u32, wanted: gpu::Features) -> Option<EngineState> {
    let what = "indirect_light_tests.rs";
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::all(),
        ..crate::gpu_env::descriptor()
    });
    let adapter = crate::test_device::found(
        &format!("{what}: no adapter"),
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let (device, queue) = crate::test_device::found(
        &format!("{what}: no device"),
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            label: Some("indirect_light_test"),
            required_limits: adapter.limits(),
            required_features: adapter.features() & wanted,
            ..Default::default()
        }))
        .ok(),
    )?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, width, height));
    let mesh = eng.models.gen_mesh_cube(2.0, 2.0, 2.0);
    let mesh = (*eng.models.get(mesh).unwrap().meshes[0]).clone();
    let r = &mut eng.renderer;
    r.set_render_scale(1.0);
    r.set_auto_exposure(false);
    r.set_taa_enabled(false);
    r.set_ssao_enabled(false);
    r.set_ssr_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_bloom_enabled(false);
    // Only the indirect diffuse light: no environment, and `light` gives the sun no strength.
    r.set_env_intensity(0.0);
    assert!(r.cache_model_if_static(BOX, &[mesh]));
    Some(eng)
}

pub(super) fn read(r: &Renderer, texture: &gpu::Texture) -> Vec<[f32; 4]> {
    let mut encoder = r.device.create_command_encoder(&Default::default());
    let read = r.record_quality_texture(
        &mut encoder,
        texture,
        "indirect",
        ReadbackKind::Hdr,
        gpu::TextureAspect::All,
        8,
    );
    r.queue.submit([encoder.finish()]);
    let slice = read.buffer.slice(..);
    slice.map_async(gpu::MapMode::Read, |result| result.unwrap());
    let _ = r.device.poll(gpu::PollType::wait_indefinitely());
    let mapped = slice.get_mapped_range();
    let bytes: &[u8] = &mapped;
    bytes
        .chunks_exact(read.padded_bytes_per_row as usize)
        .flat_map(|row| row[..read.width as usize * 8].chunks_exact(8))
        .map(|p| {
            std::array::from_fn(|c| half::f16::from_le_bytes([p[2 * c], p[2 * c + 1]]).to_f32())
        })
        .collect()
}

/// 48 probes that differ from one another, the first at `origin`, `step` metres apart.
pub(super) fn volume(origin: f32, step: f32) -> String {
    let mut words = vec![origin, origin, origin, step, step, step];
    for i in 0..48 * 4 {
        let wave = |k: usize| ((i * 7 + k * 5) as f32 * 0.61).sin();
        words.extend([
            0.35 + 0.2 * wave(0),
            0.1 * wave(1),
            0.1 * wave(2),
            0.1 * wave(3),
        ]);
    }
    words.iter().map(|w| format!("{w} ")).collect()
}

/// A box of 3 x 2 x 5 probes that differ from one another and in their validity.
fn boxed(origin: f32, step: f32) -> String {
    let mut text = format!(
        "{origin} {origin} {origin} {step} {} {}",
        2.0 * step,
        0.6 * step
    );
    text.push_str(" 3 2 5");
    for probe in 0..30 {
        for i in 0..16 {
            let wave = ((probe * 29 + i * 11) as f32 * 0.43).sin();
            let value = if i % 4 == 0 {
                0.4 + 0.2 * wave
            } else {
                0.1 * wave
            };
            text.push_str(&format!(" {value}"));
        }
        text.push_str([" 1", " 0.4", " 1", " 0"][probe % 4]);
    }
    text
}

pub(super) fn bounce_grid() -> String {
    let mut words = vec![-4.0, -4.0, 0.5, 16.0];
    for i in 0..16 * 16 * 8 {
        words.push(0.5 + 0.45 * (i as f32 * 0.37).sin());
    }
    words.iter().map(|w| format!("{w} ")).collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Case {
    /// Origin and spacing of the irradiance volume, and its full filter.
    volume: Option<(f32, f32, bool)>,
    /// The same of an irradiance box in its place.
    boxed: Option<(f32, f32, bool)>,
    bounce: bool,
    grid: bool,
    traced: bool,
}

fn light(r: &mut Renderer, case: Case) {
    r.set_ambient_light(200.0, 150.0, 100.0, 0.6);
    r.set_directional_light(0.4, 0.7, 0.5, 255.0, 255.0, 255.0, 0.0);
    match case.volume {
        Some((origin, step, full)) => assert!(r.set_irradiance_volume(&volume(origin, step), full)),
        None => assert!(r.set_irradiance_volume("", false)),
    }
    if let Some((origin, step, full)) = case.boxed {
        assert!(r.set_irradiance_box(0.0, &boxed(origin, step), full));
    }
    assert!(r.set_bounce_grid(&if case.grid {
        bounce_grid()
    } else {
        String::new()
    }));
    if case.bounce {
        r.set_bounce_light(0.9, 0.7, 0.5, 0.8);
        r.set_bounce_terms(0.7, 0.4);
    }
    // The flag alone: the traced light itself needs ray queries.
    r.lighting_uniforms.bounce_terms[3] = f32::from(u8::from(case.traced));
}

#[derive(Clone, Copy)]
enum Draw {
    BuiltIn,
    Material(u32),
    Instanced(u32, u32),
}

fn picture(eng: &mut EngineState, case: Case, eye_y: f32, draw: Draw) -> Vec<[f32; 4]> {
    // (a pipeline variant or a view group made in the first frame serves the second as well)
    for _ in 0..2 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(3.0, eye_y, 4.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
        light(r, case);
        match draw {
            Draw::BuiltIn => r.draw_model_cached(BOX, [0.0; 3], 1.0, [1.0; 4]),
            Draw::Material(m) => r.submit_material_draw(m, BOX, 0, [0.0; 3], 1.0, [1.0; 4]),
            Draw::Instanced(m, buffer) => {
                r.submit_material_draw_instanced(m, BOX, 0, buffer, 1);
            }
        }
        eng.end_frame();
    }
    read(&eng.renderer, &eng.renderer.hdr_rt_texture)
}

fn cases() -> Vec<Case> {
    let dark = Case {
        volume: None,
        boxed: None,
        bounce: false,
        grid: false,
        traced: false,
    };
    // One volume holds the box, the other lets go of it at its edge.
    let (round, inside) = (Some((-2.5, 2.5, false)), Some((-0.3, 0.3, false)));
    let full = Some((-2.5, 2.5, true));
    let mut cases = vec![dark];
    for volume in [None, round, full, inside] {
        for (bounce, grid) in [(false, false), (true, false), (true, true)] {
            let case = Case {
                volume,
                bounce,
                grid,
                ..dark
            };
            if case != dark {
                cases.push(case);
            }
        }
    }
    // The same three of a box: round the cube, with the full filter, and let go of at its edge.
    for (boxed, bounce) in [
        ((-2.5, 2.5, false), true),
        ((-2.5, 2.5, true), false),
        ((-0.3, 0.3, false), false),
    ] {
        cases.push(Case {
            boxed: Some(boxed),
            bounce,
            grid: bounce,
            ..dark
        });
    }
    cases.push(Case {
        volume: round,
        boxed: None,
        bounce: true,
        grid: true,
        traced: true,
    });
    cases
}

/// `a` has as its box what `b` has as its volume, and they are alike in everything else.
fn box_for_volume(a: &Case, b: &Case) -> bool {
    let swapped = Case {
        volume: a.boxed,
        boxed: a.volume,
        ..*a
    };
    a.boxed.is_some() && swapped == *b
}

fn brightest(pixels: &[[f32; 4]]) -> f32 {
    pixels
        .iter()
        .flat_map(|p| &p[..3])
        .fold(0.0, |a, b| b.max(a))
}

/// Every kind of custom material, from above and from below (up, side and down facing surfaces).
#[test]
fn a_custom_material_gets_the_built_in_materials_indirect_light() {
    let Some(mut eng) = engine() else { return };
    let r = &mut eng.renderer;
    let plain = r.compile_material(PLAIN).expect("the plain material");
    let glass = r
        .compile_material_with_options(
            &refractive(),
            FragmentProfile::Translucent,
            Bucket::Refractive,
            true,
            false,
        )
        .expect("the refractive material");
    let grass = r
        .compile_material_instanced(&instanced())
        .expect("the instanced material that reads the impulse field");
    assert!(r.set_material_casts_shadow(grass, 3, 1.0, true));
    let one = r.create_instance_buffer(&[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0], 1);
    let kinds = [
        ("plain", Draw::Material(plain)),
        ("refractive", Draw::Material(glass)),
        ("instanced, impulse", Draw::Instanced(grass, one)),
    ];
    let mut seen: Vec<(Case, Vec<[f32; 4]>)> = Vec::new();
    for case in cases() {
        for eye_y in [2.5, -2.5] {
            let built_in = picture(&mut eng, case, eye_y, Draw::BuiltIn);
            // (the mobile and the low-tier shading do not read the flag of the traced light)
            let comparable = !(case.traced && super::scene_shading_reduced());
            let most = brightest(&built_in);
            if !case.traced {
                assert!(most > 0.1, "{case:?}: no light at all");
            } else if comparable {
                assert_eq!(most, 0.0, "{case:?}: the traced light brings it all");
            }
            for (name, draw) in kinds {
                let custom = picture(&mut eng, case, eye_y, draw);
                if case.traced {
                    assert_eq!(brightest(&custom), 0.0, "{case:?}, {name}: traced light");
                }
                if !comparable {
                    continue;
                }
                // (a pixel at the box's outline may fall to the other side)
                let far = built_in
                    .iter()
                    .zip(&custom)
                    .filter(|(a, b)| (0..3).any(|c| (a[c] - b[c]).abs() > 0.003 + 0.003 * a[c]))
                    .count();
                assert!(
                    far <= 40,
                    "{case:?}, {name}, eye at {eye_y}: {far} pixels differ from the built-in"
                );
            }
            if eye_y > 0.0 && comparable {
                for (other, picture) in &seen {
                    // A box in the very place of a volume may give its picture, rightly: the cube
                    // out of reach of both shows the open sky.
                    if box_for_volume(&case, other) || box_for_volume(other, &case) {
                        continue;
                    }
                    assert!(
                        built_in != *picture,
                        "{case:?} and {other:?} give one picture: the comparison is empty"
                    );
                }
                seen.push((case, built_in));
            }
        }
    }
}

/// The same with the mobile shading, which is chosen once a process, from the environment.
#[test]
fn a_custom_material_gets_the_mobile_shadings_indirect_light() {
    let test = "a_custom_material_gets_the_built_in_materials_indirect_light";
    let name = format!("{}::{test}", module_path!().split_once("::").unwrap().1);
    let output = std::process::Command::new(std::env::current_exe().expect("the test binary"))
        .args(["--exact", &name, "--nocapture", "--test-threads=1"])
        .env("BLOOM_MOBILE_SHADING", "1")
        .output()
        .expect("run the test binary");
    let log = String::from_utf8_lossy(&output.stdout).into_owned()
        + &String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{log}");
    assert!(log.contains("1 passed"), "it did not run: {log}");
}

/// A planar probe and the second of two split views have view data of their own.
#[test]
fn a_planar_probe_and_a_split_view_get_the_indirect_light() {
    let Some(mut eng) = engine() else { return };
    let case = Case {
        volume: None,
        boxed: None,
        bounce: true,
        grid: false,
        traced: false,
    };
    // What the wall that faces the camera gets, the ambient light and the bounce on it.
    let wall: [f32; 3] = std::array::from_fn(|c| {
        [200.0, 150.0, 100.0][c] / 255.0 * 0.6 + [0.9, 0.7, 0.5][c] * 0.8 * (0.55 * 0.5 + 0.45)
    });
    let walls = |pixels: &[[f32; 4]]| {
        pixels
            .iter()
            .filter(|p| (0..3).all(|c| (p[c] - wall[c]).abs() < 0.005))
            .count()
    };
    // For a failure's message: what the picture holds, by halves (the reflection is in the lower).
    let describe = |pixels: &[[f32; 4]]| {
        let half = |name: &str, pixels: &[[f32; 4]]| {
            let near = |p: &&[f32; 4]| (0..3).all(|c| (p[c] - wall[c]).abs() < 0.05);
            let sum = |p: &[f32; 4]| p[0] + p[1] + p[2];
            let brightest = pixels.iter().max_by(|a, b| sum(a).total_cmp(&sum(b)));
            format!(
                "{name} half: {} pixels of the wall's colour, {} within 0.05, {} not black, brightest {:?}",
                walls(pixels),
                pixels.iter().filter(near).count(),
                pixels.iter().filter(|p| sum(p) > 0.0).count(),
                brightest.unwrap()
            )
        };
        let (upper, lower) = pixels.split_at(pixels.len() / 2);
        format!(
            "wall {wall:?}; {}; {}",
            half("upper", upper),
            half("lower", lower)
        )
    };
    let r = &mut eng.renderer;
    // A floor that shows the probe as it is. The probe is there before the lit material: its
    // view group is made again for it.
    let mirror = r
        .compile_material(
            &PLAIN
                .replace("#include \"common/indirect_light.wgsl\"\n", "")
                .replace(
                    "indirect_diffuse_irradiance(in.world, normalize(in.normal))",
                    "textureSampleLevel(planar_reflection_tex, planar_reflection_samp,
                        in.clip.xy / frame.render_resolution, 0.0).rgb",
                ),
        )
        .expect("the mirror");
    let probe = r.create_planar_reflection(0.0, [0.0, 1.0, 0.0], SIZE);
    r.set_material_reflection_probe(mirror, probe);
    let mut lit = 0;
    let shot = |eng: &mut EngineState, lit: u32| {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, 3.0, 9.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
        light(r, case);
        r.submit_material_draw(mirror, BOX, 0, [0.0, -8.0, 0.0], 8.0, [1.0; 4]);
        if lit != 0 {
            r.submit_material_draw(lit, BOX, 0, [0.0, 1.5, 0.0], 1.0, [1.0; 4]);
        }
        eng.end_frame();
        read(&eng.renderer, &eng.renderer.hdr_rt_texture)
    };
    assert_eq!(walls(&shot(&mut eng, lit)), 0);
    lit = eng.renderer.compile_material(PLAIN).expect("the lit one");
    let with_probe = shot(&mut eng, lit);
    eng.renderer.set_material_reflection_probe(mirror, 0);
    let without = shot(&mut eng, lit);
    let (both, direct) = (walls(&with_probe), walls(&without));
    println!("the wall's light: {direct} pixels, {both} with its reflection");
    assert!(
        direct > 100,
        "the wall itself: {direct} pixels; {}",
        describe(&without)
    );
    // (by the geometry 836 pixels, and 568 more in the mirror)
    assert!(
        both > direct + 400,
        "no reflection of it: {both} pixels to {direct}; with the probe: {}; without: {}",
        describe(&with_probe),
        describe(&without)
    );

    let r = &mut eng.renderer;
    r.set_split_view_count(2);
    for (view, x) in [(0, 60.0), (1, 0.0)] {
        r.set_split_view_camera(
            view,
            crate::renderer::split_views::SplitCamera {
                pos: [x, 1.5, 6.0],
                target: [x, 1.5, 0.0],
                ..Default::default()
            },
        );
    }
    // The target holds the last view drawn. Only the second camera has the box in view, in 576
    // pixels.
    let split = shot(&mut eng, lit);
    let second = walls(&split);
    println!("the second view: {second} pixels");
    assert!(
        second > 400,
        "the second view: {second} of {} pixels; {}",
        split.len(),
        describe(&split)
    );
}
