//! Cooked fabrics against the same fabrics from their images: the file, the formats' errors, and
//! the cloth as the engine draws it, near, at 0.78 m and far off, under a front and a raking light.
//! The cloths are generated here: a plain weave and a 2/2 twill of twisted yarns.

use super::*;
use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MaterialFabric, MeshData};
use bloom_shared::renderer::fabric_layer::{encode_colour, FabricError, PackedFiles};
use bloom_shared::renderer::{Renderer, Vertex3D};
use std::time::Instant;

const TILE_M: f32 = 0.04;
const YARNS: u32 = 32;
const PICTURE: u32 = 384;
const CLOTH: u64 = 0xFAB0_0001;
const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Weave {
    Plain,
    Twill,
}

fn hash(a: u32, b: u32) -> f32 {
    let mut h = a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA77);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    (h & 0xFFFF) as f32 / 65535.0
}

/// A generated cloth: yarns rounded across, dipping under their neighbours, of twisted fibres with
/// loose ones between, each yarn with its own shade.
fn cloth(weave: Weave, size: u32) -> (FabricDesc, PackedFiles) {
    let per_yarn = (size / YARNS) as f32;
    let at = |x: u32, y: u32| -> (f32, f32) {
        let (x, y) = (x % size, y % size);
        let (u, v) = (x as f32 / per_yarn, y as f32 / per_yarn);
        let (yarn_u, yarn_v) = (u as u32, v as u32);
        let warp_over = match weave {
            Weave::Plain => (yarn_u + yarn_v) % 2 == 0,
            Weave::Twill => (yarn_u + yarn_v) % 4 < 2,
        };
        let (across, along, yarn) = if warp_over {
            (u.fract(), v, yarn_u)
        } else {
            (v.fract(), u, yarn_v + 1000)
        };
        let across = across * 2.0 - 1.0;
        let dip = (std::f32::consts::PI * along.fract()).sin();
        // six fibres round the yarn, turning once in two yarn widths (whole turns on the tile)
        let twist = (std::f32::consts::TAU * (across * 3.0 + along * 0.5)).sin();
        let loose = hash(x, y) - 0.5;
        let height = (1.0 - across * across) * (0.55 + 0.3 * dip) + 0.06 * twist + 0.05 * loose;
        let shade = 0.45 + 0.25 * hash(yarn, 7) + 0.08 * twist + 0.12 * loose + 0.12 * height;
        (height.clamp(0.0, 1.0), shade)
    };
    let count = (size * size) as usize;
    let mut albedo = Vec::with_capacity(count * 4);
    let (mut packed, mut normal) = (albedo.clone(), albedo.clone());
    let mut occlusion = Vec::with_capacity(count);
    let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    for y in 0..size {
        for x in 0..size {
            let (height, shade) = at(x, y);
            let slope = |a: f32, b: f32| (a - b) * per_yarn * 0.18;
            let dx = slope(at(x + 1, y).0, at(x + size - 1, y).0);
            let dy = slope(at(x, y + 1).0, at(x, y + size - 1).0);
            let length = (1.0 + dx * dx + dy * dy).sqrt();
            let direction = [-dx / length, dy / length, 1.0 / length];
            normal.extend(direction.map(|c| byte(c * 0.5 + 0.5)));
            normal.push(255);
            albedo.extend([shade, shade * 0.93, shade * 0.8].map(byte));
            albedo.push(255);
            occlusion.push(byte(0.45 + 0.6 * height));
            packed.extend([0.9 - 0.2 * height, height, 0.5 + 0.4 * height, 1.0].map(byte));
        }
    }
    let (range, colour) = encode_colour(&albedo, &occlusion);
    let desc = FabricDesc {
        range,
        ..FabricDesc::from_numbers(
            f64::from(TILE_M),
            [f64::from(YARNS); 2],
            [if weave == Weave::Plain { 2.0 } else { 4.0 }; 2],
            [0.35, 0.33, 0.3],
            0.5,
        )
    };
    let maps = PackedFiles {
        size,
        range,
        colour,
        packed,
        normal,
    };
    (desc, maps)
}

fn engine() -> Option<EngineState> {
    engine_with(gpu::Features::TEXTURE_COMPRESSION_BC | gpu::Features::TEXTURE_COMPRESSION_ASTC)
}

/// An engine on a device that samples no more than `blocks`.
fn engine_with(blocks: gpu::Features) -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        backend_options: gpu::BackendOptions::from_env_or_default(),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    if adapter.get_info().device_type == gpu::DeviceType::Cpu {
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_features: adapter.features() & blocks,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, PICTURE, PICTURE));
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    r.set_ssao_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    r.set_env_intensity(0.0);
    r.set_aerial_perspective_strength(0.0);
    r.set_shadows_enabled(false);
    Some(eng)
}

/// Six metres of cloth square in the plane z = 0, facing +z, on one joint.
fn cache_cloth(eng: &mut EngineState, fabric: &str, tile_m: f32) {
    let corners = [(-3.0f32, -3.0f32), (3.0, -3.0), (3.0, 3.0), (-3.0, 3.0)];
    let white = eng.renderer.register_texture(1, 1, &[255, 255, 0, 255]);
    let vertices: Vec<Vertex3D> = corners
        .into_iter()
        .map(|(x, y)| Vertex3D {
            position: [x, y, 0.0],
            normal: [0.0, 0.0, 1.0],
            color: [0.4, 0.4, 0.4, 0.998],
            uv: [x, y],
            joints: [0.0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
        })
        .collect();
    let mesh = MeshData {
        material_name: Some("cloth".into()),
        vertices: vertices.into(),
        secondary_tex_coords: Some(corners.into_iter().map(|(x, y)| [x, y]).collect()),
        fabric: Some(MaterialFabric::new(fabric, tile_m)),
        indices: vec![0, 1, 2, 0, 2, 3],
        texture_idx: None,
        normal_texture_idx: None,
        metallic_roughness_texture_idx: Some(white),
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: None,
        metallic_factor: 0.0,
        roughness_factor: 0.8,
        emissive_factor: [0.0; 3],
        alpha_mode: MaterialAlphaMode::Opaque,
        alpha_cutoff: 0.0,
        alpha_coverage_mips: false,
        double_sided: true,
        transmission: Default::default(),
        layered_pbr: Default::default(),
        texture_params: Default::default(),
        morph: None,
    };
    assert!(eng.renderer.cache_model_if_static(CLOTH, &[mesh]));
}

/// The distances, in metres. A pixel is that of a 2160-line picture with a 40 degree view: a
/// quarter of a millimetre at 0.78 m.
const DISTANCES: [(&str, f32); 3] = [("near", 0.25), ("0.78 m", 0.78), ("far", 4.0)];
/// The light's angle to the cloth's normal, in degrees.
const LIGHTS: [(&str, f32); 2] = [("front", 15.0), ("raking", 78.0)];

/// The cloth's HDR picture, RGB, seen 20 degrees off square.
fn render(eng: &mut EngineState, distance: f32, light: f32) -> Vec<[f32; 3]> {
    let dir = std::env::temp_dir().join(format!("bloom-cooked-fabric-{}", std::process::id()));
    let fovy = 2.0 * (20f32.to_radians().tan() * PICTURE as f32 / 2160.0).atan();
    let (off, light) = (20f32.to_radians(), light.to_radians());
    let frames = 3;
    for f in 0..frames {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        let eye = [distance * off.sin(), distance * off.cos()];
        r.begin_mode_3d(
            eye[0],
            0.0,
            eye[1],
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            fovy.to_degrees(),
            0.0,
        );
        let (x, y) = (light.sin() * 0.8, light.sin() * 0.6);
        let [x, y, z] = [x, y, light.cos()].map(f64::from);
        r.set_directional_light(x, y, z, 255.0, 255.0, 255.0, 3.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.1);
        r.set_joint_matrices_scaled(0x10_0001, &[IDENTITY], 1.0, [0.0; 3], 0.0, 1.0);
        r.draw_model_cached_skinned(CLOTH, [0.0; 3], 1.0, [1.0, 1.0, 1.0, 1.0]);
        if f + 1 == frames {
            r.screenshot_requested = true;
            r.pending_quality_capture_dir = Some(dir.to_string_lossy().into_owned());
        }
        eng.end_frame();
    }
    let data = std::fs::read(dir.join("hdr-scene.pfm")).expect("HDR capture");
    let _ = std::fs::remove_dir_all(&dir);
    let texels = &data[data.len() - (PICTURE * PICTURE * 12) as usize..];
    let float = |b: &[u8]| f32::from_le_bytes(b.try_into().unwrap());
    texels
        .as_chunks::<12>()
        .0
        .iter()
        .map(|b| [float(&b[..4]), float(&b[4..8]), float(&b[8..])])
        .collect()
}

/// A picture as a screen shows it, its mean at a middle grey: 8 bits of sRGB.
fn shown(picture: &[[f32; 3]], mean: f32) -> Vec<[u8; 3]> {
    let encode = |v: f32| {
        let v = (v / mean * 0.2).clamp(0.0, 1.0);
        let v = if v <= 0.003_130_8 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (v * 255.0).round() as u8
    };
    picture.iter().map(|texel| texel.map(encode)).collect()
}

fn mean(picture: &[[f32; 3]]) -> f32 {
    picture.iter().map(|t| t[1]).sum::<f32>() / picture.len() as f32
}

fn contrast(picture: &[[f32; 3]]) -> f32 {
    let mean = mean(picture);
    let variance = picture.iter().map(|t| (t[1] - mean).powi(2)).sum::<f32>();
    (variance / picture.len() as f32).sqrt() / mean
}

#[derive(Clone, Copy, Debug)]
struct Difference {
    /// The mean light, cooked over plain, less one.
    light: f32,
    /// The weave's contrast, the same way.
    contrast: f32,
    /// The mean and the largest difference of a pixel, in steps of an 8-bit screen, and the step
    /// that one pixel in a thousand passes.
    mean: f32,
    thousandth: u8,
    largest: u8,
}

fn difference(plain: &[[f32; 3]], cooked: &[[f32; 3]]) -> Difference {
    let level = mean(plain);
    let (a, b) = (shown(plain, level), shown(cooked, level));
    let pairs = a.iter().zip(&b);
    let mut steps: Vec<u8> = pairs
        .map(|(a, b)| (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap())
        .collect();
    steps.sort_unstable();
    Difference {
        light: mean(cooked) / level - 1.0,
        contrast: contrast(cooked) / contrast(plain) - 1.0,
        mean: steps.iter().map(|s| f32::from(*s)).sum::<f32>() / steps.len() as f32,
        thousandth: steps[steps.len() * 999 / 1000],
        largest: *steps.last().unwrap(),
    }
}

/// Every view of the fabric registered now.
fn views(eng: &mut EngineState) -> Vec<Vec<[f32; 3]>> {
    let mut pictures = Vec::new();
    for (_, distance) in DISTANCES {
        for (_, light) in LIGHTS {
            pictures.push(render(eng, distance, light));
        }
    }
    pictures
}

fn view_name(index: usize) -> String {
    format!("{} {}", DISTANCES[index / 2].0, LIGHTS[index % 2].0)
}

fn samples(eng: &EngineState, family: BlockFormat) -> bool {
    let features = eng.renderer.device.features();
    features.contains(family.required_feature())
}

/// `built` with one map's texels replaced by what `change` makes of each level, all RGBA8.
fn changed<'a>(
    built: &'a BuiltFabric,
    map: usize,
    change: impl Fn(&[u8], u32) -> Vec<u8>,
) -> CookedFabric<'a> {
    let maps = [0, 1, 2].map(|index| CookedMap {
        format: MapFormat::Rgba8,
        levels: built.maps[index]
            .iter()
            .enumerate()
            .map(|(level, texels)| match index == map {
                true => Cow::Owned(change(texels, built.size >> level)),
                false => Cow::Borrowed(&texels[..]),
            })
            .collect(),
    });
    CookedFabric {
        facts: built.facts.clone(),
        size: built.size,
        maps,
    }
}

/// The normal map's two halves (mean slopes, spreads) in a BC5 texture each, decoded: what a split
/// would show.
fn split(texels: &[u8], edge: u32) -> Vec<u8> {
    let half = |at: usize| {
        let two: Vec<u8> = texels
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|t| [t[at], t[at + 1], 0, 255])
            .collect();
        let quality = Quality::named("thorough").unwrap();
        let blocks =
            crate::texture_array::encode_square(&two, edge, false, BlockFormat::Bc5, quality);
        decode(&blocks.unwrap(), edge, edge, BlockFormat::Bc5).unwrap()
    };
    let (means, spreads) = (half(0), half(2));
    let pairs = means
        .as_chunks::<4>()
        .0
        .iter()
        .zip(spreads.as_chunks::<4>().0);
    pairs.flat_map(|(m, s)| [m[0], m[1], s[0], s[1]]).collect()
}

/// The measurement behind the formats: each map alone in each format, for the generated cloths, or
/// for a fabric of your own named by BLOOM_FABRIC="<prefix> <tile> <yarns u> <v> <repeat u> <v>
/// <sheen r> <g> <b> <roughness>" (BLOOM_FABRIC_COOKED, its cooked name, is timed
/// beside it). Pictures go to BLOOM_FABRIC_OUT.
#[test]
#[ignore = "a measurement"]
fn measure_the_formats() {
    let mut eng = engine().expect("a GPU");
    let mut cloths = Vec::new();
    if let Ok(own) = std::env::var("BLOOM_FABRIC") {
        let (prefix, numbers) = own.split_once(' ').unwrap();
        let n: Vec<f64> = numbers.split(' ').map(|n| n.parse().unwrap()).collect();
        let read = |what: &str| std::fs::read(format!("{prefix}_{what}.png")).unwrap();
        let files = ["albedo", "ao", "rough", "height", "sheen", "normal"].map(read);
        let maps = FabricFiles {
            albedo: &files[0],
            occlusion: &files[1],
            roughness: &files[2],
            height: &files[3],
            sheen: &files[4],
            normal: &files[5],
        }
        .maps()
        .unwrap();
        let desc = FabricDesc {
            range: maps.range,
            ..FabricDesc::from_numbers(n[0], [n[1], n[2]], [n[3], n[4]], [n[5], n[6], n[7]], n[8])
        };
        for _ in 0..3 {
            let start = Instant::now();
            let registered = eng.renderer.register_fabric_prefix("timed", &desc, prefix);
            println!("from the images: {registered:?} in {:?}", start.elapsed());
            if let Ok(cooked) = std::env::var("BLOOM_FABRIC_COOKED") {
                let start = Instant::now();
                let registered = eng.renderer.register_cooked_fabric_prefix("timed", &cooked);
                println!("from {cooked}: {registered:?} in {:?}", start.elapsed());
            }
        }
        cloths.push(("own".to_string(), desc, maps));
    } else {
        for weave in [Weave::Plain, Weave::Twill] {
            let (desc, maps) = cloth(weave, 1024);
            cloths.push((format!("{weave:?}"), desc, maps));
        }
    }
    let quality = Quality::named("thorough").unwrap();
    let out = std::env::var("BLOOM_FABRIC_OUT").ok();
    for (cloth, desc, maps) in &cloths {
        cache_cloth(&mut eng, "measured", desc.tile_m);
        let start = Instant::now();
        let registered = eng
            .renderer
            .register_fabric("measured", desc, &maps.as_maps());
        assert_eq!(registered, Ok(()));
        println!("{cloth}: built and registered in {:?}", start.elapsed());
        let plain = views(&mut eng);
        let built = build_fabric(desc, &maps.as_maps()).unwrap();
        let mut forms: Vec<(String, Vec<u8>)> = Vec::new();
        for (family, name) in [(BC7, "bc"), (ASTC, "astc")] {
            if !samples(&eng, family) {
                println!("  (this device samples no {name})");
                continue;
            }
            let (all, errors) = compress(&built, family, [false; 3], quality).unwrap();
            println!("  {name}: {}", errors.join("\n        "));
            forms.push((format!("{name} all"), all.to_bytes().unwrap()));
            let mut shipped = compress(&built, family, [true; 3], quality).unwrap().0;
            for (map, raw) in RAW_BY_DEFAULT.into_iter().enumerate() {
                if !raw {
                    shipped.maps[map] = all.maps[map].clone();
                }
            }
            forms.push((format!("{name} as cooked"), shipped.to_bytes().unwrap()));
            for (map, called) in MAPS.iter().enumerate() {
                let mut one = compress(&built, family, [true; 3], quality).unwrap().0;
                one.maps[map] = all.maps[map].clone();
                forms.push((format!("{name} {called}"), one.to_bytes().unwrap()));
            }
        }
        let halves = changed(&built, 2, split).to_bytes().unwrap();
        forms.push(("normal as two bc5".to_string(), halves));
        for (form, file) in &forms {
            let start = Instant::now();
            assert_eq!(
                eng.renderer.register_cooked_fabric("measured", file),
                Ok(None)
            );
            let took = start.elapsed();
            println!("  {form} ({took:?})");
            for (index, cooked) in views(&mut eng).iter().enumerate() {
                let d = difference(&plain[index], cooked);
                println!(
                    "    {:14} light {:+.2}%, contrast {:+.2}%, steps of 255: mean {:.2}, one in 1000 {}, largest {}",
                    view_name(index), d.light * 100.0, d.contrast * 100.0, d.mean, d.thousandth, d.largest
                );
                if let Some(out) = &out {
                    for (what, picture) in [("png", &plain[index]), (form.as_str(), cooked)] {
                        let texels = shown(picture, mean(&plain[index])).as_flattened().to_vec();
                        let path = format!("{out}/{cloth}_{}_{what}.png", view_name(index))
                            .replace(' ', "-");
                        image::RgbImage::from_raw(PICTURE, PICTURE, texels)
                            .unwrap()
                            .save(path)
                            .unwrap();
                    }
                }
            }
        }
    }
}

/// The formats `bloom-cook fabric` uses, through the file and the device, in every view.
#[test]
fn cooked_cloth_looks_the_same() {
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let quality = Quality::named("thorough").unwrap();
    cache_cloth(&mut eng, "cloth", TILE_M);
    for weave in [Weave::Plain, Weave::Twill] {
        // (32 texels a yarn; at 16 the generated fibres are noise from texel to texel, and BC7
        // makes the cloth 0.7% brighter)
        let (desc, maps) = cloth(weave, 1024);
        let registered = eng
            .renderer
            .register_fabric("cloth", &desc, &maps.as_maps());
        assert_eq!(registered, Ok(()));
        let plain = views(&mut eng);
        let built = build_fabric(&desc, &maps.as_maps()).unwrap();
        for family in [BC7, ASTC] {
            if !samples(&eng, family) {
                continue;
            }
            let (cooked, _) = compress(&built, family, RAW_BY_DEFAULT, quality).unwrap();
            let file = cooked.to_bytes().unwrap();
            // (it replaces the fabric of that name)
            assert_eq!(
                eng.renderer.register_cooked_fabric("cloth", &file),
                Ok(None)
            );
            for (index, cooked) in views(&mut eng).iter().enumerate() {
                let d = difference(&plain[index], cooked);
                println!("{weave:?} {family:?} {}: {d:?}", view_name(index));
                assert!(contrast(&plain[index]) > 0.02, "a weave to compare");
                assert!(d.light.abs() < 0.005, "the light: {d:?}");
                assert!(d.contrast.abs() < 0.015, "the weave: {d:?}");
                assert!(
                    d.mean < 2.0 && d.thousandth <= 8 && d.largest <= 16,
                    "{d:?}"
                );
            }
        }
    }
}

/// The exact maps through the file draw the very picture of `register_fabric`; a file's memory is
/// what its formats take; a refused one leaves the fabric there; a device without the blocks draws
/// the cloth from half the size.
#[test]
fn a_cooked_file_registers_counts_and_falls_back() {
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let (desc, maps) = cloth(Weave::Plain, 256);
    let built = build_fabric(&desc, &maps.as_maps()).unwrap();
    let quality = Quality::named("fast").unwrap();
    let file = |family, raw| {
        let (cooked, _) = compress(&built, family, raw, quality).unwrap();
        (cooked.to_bytes().unwrap(), gpu_bytes(&cooked) as u64)
    };
    cache_cloth(&mut eng, "cloth", TILE_M);
    // (`getTextureMemory`'s fourth owner)
    let fabrics = |eng: &mut EngineState| eng.renderer.texture_memory().owners[3];
    assert_eq!(fabrics(&mut eng), 0);
    let registered = eng
        .renderer
        .register_fabric("cloth", &desc, &maps.as_maps());
    assert_eq!(registered, Ok(()));
    let nameless = eng.renderer.register_fabric("", &desc, &maps.as_maps());
    assert_eq!(nameless, Err(FabricError::Name));
    let whole = fabrics(&mut eng);
    let plain = render(&mut eng, 0.78, 78.0);

    let (exact, bytes) = file(BC7, [true; 3]);
    assert_eq!(
        eng.renderer.register_cooked_fabric("cloth", &exact),
        Ok(None)
    );
    assert_eq!(fabrics(&mut eng), bytes);
    assert_eq!(bytes, whole);
    assert!(
        render(&mut eng, 0.78, 78.0) == plain,
        "the same texels, the same picture"
    );

    let nameless = eng.renderer.register_cooked_fabric("", &exact);
    assert_eq!(nameless, Err(FabricError::Name));
    let mut broken = exact.clone();
    broken.truncate(exact.len() - 9);
    let refused = eng.renderer.register_cooked_fabric("cloth", &broken);
    assert_eq!(refused, Err(FabricError::Cooked));
    assert!(
        render(&mut eng, 0.78, 78.0) == plain,
        "a refused file changes nothing"
    );

    for family in [BC7, ASTC] {
        let (file, bytes) = file(family, RAW_BY_DEFAULT);
        let note = eng.renderer.register_cooked_fabric("cloth", &file).unwrap();
        if samples(&eng, family) {
            assert_eq!(note, None);
            assert_eq!(fabrics(&mut eng), bytes, "{family:?}");
            // (a level smaller than a block still takes one)
            assert!(bytes < whole / 2 + 128, "half: {bytes} of {whole}");
        } else {
            assert!(note.unwrap().contains("128x128"));
            assert_eq!(fabrics(&mut eng), whole.div_ceil(4) - 1, "a level less");
        }
    }

    // a device that samples neither
    let Some(mut bare) = engine_with(gpu::Features::empty()) else {
        return;
    };
    cache_cloth(&mut bare, "cloth", TILE_M);
    for family in [BC7, ASTC] {
        let file = file(family, RAW_BY_DEFAULT).0;
        let note = bare
            .renderer
            .register_cooked_fabric("cloth", &file)
            .unwrap();
        assert!(note.unwrap().contains("128x128"));
        let d = difference(&render(&mut eng, 4.0, 15.0), &render(&mut bare, 4.0, 15.0));
        assert!(d.light.abs() < 0.01, "far off, the same cloth: {d:?}");
    }
}

#[test]
fn the_command_writes_both_files_and_says_what_is_wrong() {
    let dir = std::env::temp_dir().join(format!("bloom-fabric-cook-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let grey = |what: &str, size: u32| {
        let image = image::RgbImage::from_fn(size, size, |x, y| {
            image::Rgb([120 + (x % 4) as u8 * 9, 120 + (y % 4) as u8 * 9, 230])
        });
        image.save(dir.join(format!("grey_{what}.png"))).unwrap();
    };
    for what in ["albedo", "ao", "rough", "height", "sheen", "normal"] {
        grey(what, 32);
    }
    let prefix = dir.join("grey").to_string_lossy().into_owned();
    let run = |flags: &str| {
        let args: Vec<String> = flags.split(' ').map(str::to_owned).collect();
        fabric_command(&prefix, &prefix, &args)
    };
    let good = "--tile 0.04 --yarns 8,8 --repeat 2,2 --sheen 0.3,0.2,0.1,0.5 --quality fast";
    let report = run(good).unwrap();
    assert!(report.contains("normal: RGBA8, exact"), "{report}");
    for (suffix, family) in [(".bc.fabric", BC7), (".astc.fabric", ASTC)] {
        let file = std::fs::read(format!("{prefix}{suffix}")).unwrap();
        let read = CookedFabric::from_bytes(&file).unwrap();
        assert_eq!((read.size, read.facts.desc.yarns), (32, [8, 8]));
        assert_eq!(read.maps[0].format, MapFormat::Blocks(family));
        assert_eq!(read.maps[2].format, MapFormat::Rgba8);
    }
    for (flags, why) in [
        (good.replace("2,2", "3,2"), "Weave"),
        (good.replace("8,8", "8"), "2 numbers"),
        (good.replace("--tile 0.04 ", ""), "--tile"),
        (format!("{good} --raw bark"), "bark"),
        (format!("{good} --family etc"), "etc"),
    ] {
        let error = run(&flags).unwrap_err();
        assert!(error.contains(why), "{flags}: {error}");
    }
    grey("sheen", 16);
    assert!(run(good).unwrap_err().contains("one size"));
    std::fs::remove_dir_all(&dir).unwrap();
}
