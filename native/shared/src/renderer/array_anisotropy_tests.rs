//! Ground seen at a low angle through a material's texture arrays, at each anisotropy
//! (`set_texture_array_anisotropy`): that the setting reaches the picture, what it costs, and a pair
//! of pictures to look at. The last two are ignored; they measure and draw, they do not judge.
//!
//!     cargo test --release --lib array_anisotropy_tests::what_it_costs -- --ignored --nocapture
//!     ANISOTROPY_PICTURES=<folder> cargo test --release --lib array_anisotropy_tests::pictures -- --ignored --nocapture
//!
//! ANISOTROPY_ALBEDO and ANISOTROPY_NORMAL name cooked arrays (`bloom-cook texture-array`, the file
//! with its ending) to use instead of the made-up ground.

use crate::compressed_texture::{BlockFormat, CompressedArray};
use crate::engine::EngineState;
use crate::gpu;
use crate::renderer::material_system::{TEX_ARRAY_FORMAT_LINEAR, TEX_ARRAY_FORMAT_SRGB};
use crate::renderer::Renderer;

const GROUND: u64 = 0x7AA5_5101;
const LAYERS: u32 = 4;

/// Three layers blended over the ground, albedo and normal of each: six samples a pixel, taken REPEAT
/// times at places of their own (the measurement's way above the noise; the pictures take them once).
const SHADER: &str = r#"
#include "material_abi.wgsl"
const REPEAT: i32 = 1;
struct VsOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) world: vec3<f32>,
};
@vertex
fn vs_main(in: VertexInput) -> VsOut {
  var out: VsOut;
  out.clip = draw.mvp * vec4<f32>(in.position, 1.0);
  out.world = (draw.model * vec4<f32>(in.position, 1.0)).xyz;
  return out;
}
@fragment
fn fs_main(in: VsOut) -> OpaqueOut {
  let uv = in.world.xz / 2.0;
  let blend = 0.5 + 0.5 * sin(in.world.xz * 0.15);
  let share = vec3<f32>(blend.x * blend.y, blend.x * (1.0 - blend.y), 1.0 - blend.x);
  let count = i32(textureNumLayers(albedo_array));
  var color = vec3<f32>(0.0);
  var slope = vec2<f32>(0.0);
  for (var i = 0; i < 3 * REPEAT; i = i + 1) {
    let layer = (i % 3) % count;
    let at = uv + f32(i / 3) * vec2<f32>(0.37, 0.61);
    let weight = share[i % 3] / f32(REPEAT);
    color += weight * textureSample(albedo_array, albedo_array_samp, at, layer).rgb;
    slope += weight * (textureSample(normal_array, albedo_array_samp, at, layer).rg * 2.0 - 1.0);
  }
  let n = normalize(vec3<f32>(slope.x, 1.0, slope.y));
  let light = 0.3 + 0.9 * max(dot(n, normalize(vec3<f32>(0.5, 0.5, 0.3))), 0.0);
  var out: OpaqueOut;
  out.hdr = vec4<f32>(color * light, 1.0);
  out.material = vec2<f32>(0.0, 0.9);
  out.velocity = vec2<f32>(0.0, 0.0);
  out.albedo = vec4<f32>(color, 1.0);
  return out;
}
"#;

fn engine(width: u32, height: u32, wanted: gpu::Features) -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..crate::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    let info = adapter.get_info();
    println!("anisotropy: on {} ({:?})", info.name, info.backend);
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        required_features: adapter.features() & wanted,
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, width, height));
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    r.set_ssao_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_shadows_enabled(false);
    r.set_manual_exposure(1.0);
    let cube = eng.models.gen_mesh_cube(400.0, 0.1, 400.0);
    let mesh = (*eng.models.get(cube).expect("the ground").meshes[0]).clone();
    assert!(eng.renderer.cache_model_if_static(GROUND, &[mesh]));
    Some(eng)
}

fn material(eng: &mut EngineState, albedo: u32, normal: u32, repeat: usize) -> u32 {
    assert!(albedo != 0 && normal != 0, "the arrays were made");
    let material = eng
        .renderer
        .compile_material(&SHADER.replace("REPEAT: i32 = 1;", &format!("REPEAT: i32 = {repeat};")))
        .expect("the ground's material compiles");
    eng.renderer.set_material_texture_array(material, 0, albedo);
    eng.renderer.set_material_texture_array(material, 1, normal);
    material
}

/// One frame from eye height. The horizon is at the picture's upper edge, so the ground fills it.
fn frame(eng: &mut EngineState, material: u32) {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.set_clear_color(140.0, 160.0, 190.0, 255.0);
    r.begin_mode_3d(0.0, 1.75, 0.0, 0.0, -0.375, -10.0, 0.0, 1.0, 0.0, 24.0, 0.0);
    r.submit_material_draw(material, GROUND, 0, [0.0; 3], 1.0, [1.0; 4]);
    eng.end_frame();
}

fn picture(eng: &mut EngineState, material: u32) -> (u32, u32, Vec<u8>) {
    frame(eng, material);
    eng.renderer.screenshot_requested = true;
    frame(eng, material);
    let (width, height, mut pixels) = eng.renderer.screenshot_data.take().expect("a picture");
    if matches!(
        eng.renderer.surface_format(),
        gpu::TextureFormat::Bgra8Unorm | gpu::TextureFormat::Bgra8UnormSrgb
    ) {
        for pixel in pixels.chunks_exact_mut(4) {
            pixel.swap(0, 2);
        }
    }
    (width, height, pixels)
}

/// The layers as RGBA8 with the engine's own mips.
fn plain_array(
    eng: &mut EngineState,
    size: u32,
    srgb: bool,
    texel: fn(u32, u32, u32) -> [u8; 4],
) -> u32 {
    let layers: Vec<Vec<u8>> = (0..LAYERS)
        .map(|layer| {
            (0..size * size)
                .flat_map(|at| texel(layer, at % size, at / size))
                .collect()
        })
        .collect();
    let layers: Vec<(&[u8], u32, u32)> = layers
        .iter()
        .map(|texels| (&texels[..], size, size))
        .collect();
    let format = if srgb {
        TEX_ARRAY_FORMAT_SRGB
    } else {
        TEX_ARRAY_FORMAT_LINEAR
    };
    eng.renderer.create_texture_array_ex(&layers, format, 0)
}

fn flat(_: u32, _: u32, _: u32) -> [u8; 4] {
    [128, 128, 255, 255]
}

/// Lines that run away from the eye: 16 pairs on the tile.
fn lines(_: u32, x: u32, _: u32) -> [u8; 4] {
    let grey = if x / 4 % 2 == 0 { 40 } else { 220 };
    [grey, grey, grey, 255]
}

/// Stones with gaps between them, and grain on them.
fn stones(layer: u32, x: u32, y: u32) -> [u8; 4] {
    let row = y / 64;
    let across = (x + row % 2 * 32) % 512;
    let (inside_x, inside_y) = (across % 64, y % 64);
    let gap = inside_x < 5 || inside_y < 5;
    let hash = |a: u32, b: u32| {
        let mixed = (a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA77)).wrapping_add(layer);
        (mixed ^ (mixed >> 15)).wrapping_mul(0x2C1B_3C6D) >> 24
    };
    let grain = hash(x, y) / 8;
    let stone = 90 + hash(across / 64 + 17, row) / 4 + grain;
    let shade = if gap { 30 + grain / 2 } else { stone };
    let tint = [[10, 8, 5], [12, 9, 6], [8, 10, 7], [10, 10, 10]][layer as usize % 4];
    let [r, g, b] = tint.map(|share| (shade * share / 10).min(255) as u8);
    [r, g, b, 255]
}

/// How much a pixel differs from its right neighbour, on average over a band of rows (0 the top).
fn detail(width: u32, pixels: &[u8], rows: std::ops::Range<u32>) -> f64 {
    let (mut sum, mut count) = (0u64, 0u64);
    for y in rows {
        for x in 0..width - 1 {
            let at = ((y * width + x) * 4) as usize;
            sum += u64::from(pixels[at].abs_diff(pixels[at + 4]));
            count += 1;
        }
    }
    sum as f64 / count as f64
}

#[test]
fn distant_ground_is_sharper_with_more_samples() {
    let Some(mut eng) = crate::test_device::found(
        "array_anisotropy_tests.rs: no device",
        engine(256, 256, gpu::Features::empty()),
    ) else {
        return;
    };
    let albedo = plain_array(&mut eng, 128, true, lines);
    let normal = plain_array(&mut eng, 4, false, flat);
    let material = self::material(&mut eng, albedo, normal, 1);
    let mut at = |samples: u32| {
        eng.renderer.set_texture_array_anisotropy(samples);
        let (width, height, pixels) = picture(&mut eng, material);
        // 10 to 30 m away: the lines are still wider than a pixel, the footprint is long.
        detail(width, &pixels, height / 8..height / 3)
    };
    let blurred = at(1);
    let details = [2, 4, 8, 16].map(&mut at);
    let again = at(1);
    println!("anisotropy: detail {blurred:.2} at 1, then at 2, 4, 8 and 16: {details:.2?}");
    assert!(
        details[3] > 1.5 * blurred && details[3] > 2.0,
        "16 samples show no more than one: {details:?} against {blurred}"
    );
    assert!(
        (again - blurred).abs() < 0.05,
        "back at 1 the picture is another one: {again} against {blurred}"
    );
}

/// Cooked arrays that cost what a game's do: every block its own colours, so nothing is cached that
/// a game would not cache. RGBA8 where the device has no BC.
fn costly_arrays(eng: &mut EngineState) -> (u32, u32) {
    let named = ["ANISOTROPY_ALBEDO", "ANISOTROPY_NORMAL"].map(|name| std::env::var(name).ok());
    let mut made = [2048u32, 1024].into_iter().zip(named).map(|(size, path)| {
        let file = match &path {
            Some(path) => std::fs::read(path).expect("the array's file"),
            None => {
                let mut state = 0x1234_5678_9ABC_DEF1u64;
                let mut blocks = |level: u32| -> Vec<u8> {
                    let bytes = BlockFormat::Bc7.level_bytes(size >> level, size >> level);
                    let mut out = Vec::with_capacity(bytes * LAYERS as usize);
                    while out.len() < bytes * LAYERS as usize {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        out.extend_from_slice(&state.to_le_bytes());
                        // Mode 6, whatever the rest is.
                        let mode = out.len() - 8;
                        if mode % 16 == 0 {
                            out[mode] = out[mode] & 0x80 | 0x40;
                        }
                    }
                    out
                };
                let array = CompressedArray {
                    format: BlockFormat::Bc7,
                    width: size,
                    height: size,
                    srgb: size == 2048,
                    layers: LAYERS,
                    levels: (0..=size.ilog2()).map(&mut blocks).collect(),
                };
                array.to_ktx2().expect("serialises")
            }
        };
        let name = path.unwrap_or_else(|| format!("made-up blocks, {size}"));
        let (array, note) = eng.renderer.load_texture_array(&name, &file);
        println!(
            "anisotropy: {name}: {}",
            note.unwrap_or_else(|| "compressed on the GPU".to_string())
        );
        array
    });
    (made.next().unwrap(), made.next().unwrap())
}

/// The scene pass's mean GPU time over a block of frames, in milliseconds.
fn block(eng: &mut EngineState, material: u32, frames: usize) -> f64 {
    eng.profiler.set_enabled(false);
    eng.profiler.set_enabled(true);
    for _ in 0..frames {
        frame(eng, material);
    }
    let rows = eng.profiler.snapshot();
    rows.iter()
        .find_map(|(label, _, gpu)| (*label == "main_hdr_pass").then_some((*gpu)?))
        .expect("the scene pass's GPU time")
        / 1000.0
}

#[test]
#[ignore = "a measurement: ANISOTROPY_ROUNDS, _FRAMES, _SIZE, _REPEAT"]
fn what_it_costs() {
    const SAMPLES: [u32; 4] = [1, 4, 8, 16];
    let number = |name: &str, or: usize| {
        std::env::var(name).map_or(or, |v| v.parse().expect("a whole number"))
    };
    let rounds = number("ANISOTROPY_ROUNDS", 12).max(1);
    let frames = number("ANISOTROPY_FRAMES", 40);
    let size = number("ANISOTROPY_SIZE", 2048) as u32;
    let repeat = number("ANISOTROPY_REPEAT", 16).max(1);
    let features = gpu::Features::TIMESTAMP_QUERY
        | gpu::Features::TEXTURE_COMPRESSION_BC
        | gpu::Features::TEXTURE_COMPRESSION_ASTC;
    let eng = engine(size, size, features);
    let Some(mut eng) = eng.filter(|eng| {
        eng.renderer
            .device_features()
            .contains(gpu::Features::TIMESTAMP_QUERY)
    }) else {
        println!("no GPU timestamps here: nothing measured");
        return;
    };
    let (albedo, normal) = costly_arrays(&mut eng);
    let material = self::material(&mut eng, albedo, normal, repeat);
    for samples in SAMPLES {
        eng.renderer.set_texture_array_anisotropy(samples);
        block(&mut eng, material, frames);
    }
    // Each round has every setting once and starts one further on, so a busy machine weighs on all.
    let mut times = SAMPLES.map(|_| Vec::with_capacity(rounds));
    for round in 0..rounds {
        for step in 0..SAMPLES.len() {
            let which = (step + round) % SAMPLES.len();
            eng.renderer.set_texture_array_anisotropy(SAMPLES[which]);
            times[which].push(block(&mut eng, material, frames));
        }
    }
    // The value a share of the way up the sorted ones.
    let at = |values: &[f64], share: f64| {
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        sorted[((sorted.len() - 1) as f64 * share).round() as usize]
    };
    println!(
        "anisotropy: ground over {size} x {size} pixels, six samples each, {repeat} times; \
         {rounds} rounds of {frames} frames; the scene pass"
    );
    for (samples, values) in SAMPLES.iter().zip(&times) {
        // Against the same round's time at 1: the machine's load is in both.
        let over: Vec<f64> = values.iter().zip(&times[0]).map(|(a, b)| a - b).collect();
        println!(
            "anisotropy: {samples:>2}: median {:.3} ms, fastest {:.3} ms; over 1: {:+.3} ms, half \
             of the rounds {:+.3} to {:+.3}; for six samples once: {:+.4} ms",
            at(values, 0.5),
            at(values, 0.0),
            at(&over, 0.5),
            at(&over, 0.25),
            at(&over, 0.75),
            at(&over, 0.5) / repeat as f64
        );
    }
}

#[test]
#[ignore = "draws pictures into the folder ANISOTROPY_PICTURES"]
fn pictures() {
    let Ok(folder) = std::env::var("ANISOTROPY_PICTURES") else {
        println!("ANISOTROPY_PICTURES names no folder: nothing drawn");
        return;
    };
    let features = gpu::Features::TEXTURE_COMPRESSION_BC | gpu::Features::TEXTURE_COMPRESSION_ASTC;
    let mut eng = engine(1920, 1080, features).expect("a device");
    let mut array = |variable: &str, made_up: fn(u32, u32, u32) -> [u8; 4], srgb: bool| {
        let Ok(path) = std::env::var(variable) else {
            return plain_array(&mut eng, 512, srgb, made_up);
        };
        let file = std::fs::read(&path).expect("the array's file");
        let (array, note) = eng.renderer.load_texture_array(&path, &file);
        println!("anisotropy: {path}: {note:?}");
        array
    };
    let albedo = array("ANISOTROPY_ALBEDO", stones, true);
    let normal = array("ANISOTROPY_NORMAL", flat, false);
    let material = self::material(&mut eng, albedo, normal, 1);
    for samples in [1, 8] {
        eng.renderer.set_texture_array_anisotropy(samples);
        let (width, height, pixels) = picture(&mut eng, material);
        let path = format!("{folder}/anisotropy-{samples}.png");
        image::save_buffer(&path, &pixels, width, height, image::ColorType::Rgba8)
            .expect("the picture is written");
        println!("anisotropy: {path}");
    }
}
