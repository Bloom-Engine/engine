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

/// Mean times of a block of frames, in milliseconds.
#[derive(Clone, Copy)]
struct Times {
    /// The GPU's busy time of the whole frame. Not one pass: passes overlap on a tile-based GPU, and
    /// the profiler shares that time out between them.
    gpu: f64,
    /// On the clock, with the wait for the GPU that the profiler adds: a witness for the GPU time.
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

/// The cost of six samples a pixel (three layers, albedo and normal) at each anisotropy: the ground
/// with the samples taken once and REPEAT times, whose difference has nothing else in it.
#[test]
#[ignore = "a measurement: ANISOTROPY_ROUNDS, _FRAMES, _SIZE, _REPEAT"]
fn what_it_costs() {
    const SAMPLES: [u32; 4] = [1, 4, 8, 16];
    let number = |name: &str, or: usize| {
        std::env::var(name).map_or(or, |v| v.parse().expect("a whole number"))
    };
    let rounds = number("ANISOTROPY_ROUNDS", 12).max(1);
    // (the profiler keeps the last 120)
    let frames = number("ANISOTROPY_FRAMES", 20).clamp(1, 120);
    let size = number("ANISOTROPY_SIZE", 2048) as u32;
    let repeat = number("ANISOTROPY_REPEAT", 32).max(2);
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
    let materials = [1, repeat].map(|repeat| material(&mut eng, albedo, normal, repeat));
    // Is the ground there, with each material, and does the setting reach it?
    for (material, times) in materials.into_iter().zip([1, repeat]) {
        let details = SAMPLES.map(|samples| {
            eng.renderer.set_texture_array_anisotropy(samples);
            let (width, height, pixels) = picture(&mut eng, material);
            detail(width, &pixels, height / 8..height / 3)
        });
        println!("anisotropy: samples taken {times} times: detail {details:.2?}");
        assert!(details[3] > 0.0, "the ground is not in the picture");
    }
    // Each round has every case once and starts one further on, so a busy machine weighs on all.
    let cases = SAMPLES.len() * materials.len();
    let mut runs: Vec<Vec<Times>> = vec![Vec::with_capacity(rounds); cases];
    for round in 0..=rounds {
        for step in 0..cases {
            let which = (step + round) % cases;
            eng.renderer
                .set_texture_array_anisotropy(SAMPLES[which / materials.len()]);
            let times = block(&mut eng, materials[which % materials.len()], frames);
            // The first round warms up.
            if round > 0 {
                runs[which].push(times);
            }
        }
    }
    println!(
        "anisotropy: ground over {size} x {size} pixels, six samples each; {rounds} rounds of \
         {frames} frames; milliseconds of the whole frame"
    );
    let gpu = |times: &Times| times.gpu;
    let wall = |times: &Times| times.wall;
    let of = |case: usize, get: &dyn Fn(&Times) -> f64| -> Vec<f64> {
        runs[case].iter().map(get).collect()
    };
    for (index, samples) in SAMPLES.iter().enumerate() {
        let (once, often) = (index * 2, index * 2 + 1);
        println!(
            "anisotropy: {samples:>2}: GPU {:.3} with the samples once, {:.3} with them {repeat} \
             times; on the clock {:.3} and {:.3}",
            at(&of(once, &gpu), 0.5),
            at(&of(often, &gpu), 0.5),
            at(&of(once, &wall), 0.5),
            at(&of(often, &wall), 0.5),
        );
    }
    // The samples' own time, or nothing this prints is worth reading.
    let (once, often) = (at(&of(0, &gpu), 0.5), at(&of(1, &gpu), 0.5));
    if often < 2.0 * once {
        println!(
            "anisotropy: NOT VALID: {repeat} times the samples took {often:.3} ms and not \
             {once:.3}, which is no growth. The rows of a frame with them {repeat} times:"
        );
        eng.renderer.set_texture_array_anisotropy(1);
        block(&mut eng, materials[1], frames);
        for (label, cpu, gpu) in eng.profiler.snapshot() {
            println!("anisotropy:   {label}: CPU {cpu:.0} us, GPU {gpu:.0?} us");
        }
        return;
    }
    let costs: Vec<Vec<f64>> = (0..SAMPLES.len())
        .map(|index| {
            let (once, often) = (of(index * 2, &gpu), of(index * 2 + 1, &gpu));
            let pairs = often.iter().zip(&once);
            pairs.map(|(a, b)| (a - b) / (repeat - 1) as f64).collect()
        })
        .collect();
    for (samples, cost) in SAMPLES.iter().zip(&costs) {
        let over: Vec<f64> = cost.iter().zip(&costs[0]).map(|(a, b)| a - b).collect();
        println!(
            "anisotropy: {samples:>2}: the six samples cost {:.3} ms, {:+.3} over 1, half of the \
             rounds {:+.3} to {:+.3}",
            at(cost, 0.5),
            at(&over, 0.5),
            at(&over, 0.25),
            at(&over, 0.75),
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
