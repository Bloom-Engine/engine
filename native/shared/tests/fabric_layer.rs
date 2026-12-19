//! The tiling fabric layer (`register_fabric`): a skinned garment whose material names a fabric
//! takes that fabric's yarns over its second texture coordinates. A small generated weave
//! stands in for a real fabric here; real ones are measured against a path-traced reference
//! (tools/fabric_reference).

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MaterialFabric, MeshData};
use bloom_shared::renderer::fabric_layer::{encode_colour, FabricDesc, FabricError, FabricMaps};
use bloom_shared::renderer::{Renderer, Vertex3D};

const SIZE: u32 = 256;
const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];
const NEW: u64 = 0xFAB0_0001;
const WORN: u64 = 0xFAB0_0002;
/// The generated fabric: 8 by 8 yarns of 8 texels on a 4 cm tile, a plain weave.
const TEXELS: u32 = 64;
const TILE_M: f32 = 0.04;
/// The picture is 16 cm of cloth wide: 64 pixels a tile, 8 a yarn.
const TILE_PX: usize = 64;

fn engine() -> Option<EngineState> {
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
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, SIZE, SIZE));
    // The engine's fixed clock: time-driven content (the sky, wind, dither noise, drift) then
    // depends on the frame count, not on how long a cold first run took.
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

fn hash(a: u32, b: u32) -> f32 {
    let mut h = a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA77);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    (h & 0xFFFF) as f32 / 65535.0
}

/// The generated weave's maps: every yarn crossing has its own shade (what makes one tile
/// differ from itself moved by a repeat), the yarns are rounded across their width.
fn weave() -> (FabricDesc, Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut albedo = Vec::new();
    let mut packed = Vec::new();
    let mut normal = Vec::new();
    for y in 0..TEXELS {
        for x in 0..TEXELS {
            let (yarn_u, yarn_v) = (x / 8, y / 8);
            let warp_over = (yarn_u + yarn_v) % 2 == 0;
            // across the yarn on top: -1 at one edge, 1 at the other
            let across = if warp_over { x % 8 } else { y % 8 } as f32 / 3.5 - 1.0;
            let shade = 0.25 + 0.5 * hash(yarn_u, yarn_v);
            let v = (shade.powf(1.0 / 2.2) * 255.0) as u8;
            albedo.extend([v, v, v, 255]);
            let height = 1.0 - across * across;
            packed.extend([200, (height * 255.0) as u8, 255, 255]);
            let slope = 0.45 * across;
            let (nx, ny) = if warp_over {
                (slope, 0.0)
            } else {
                (0.0, slope)
            };
            let nz = (1.0 - nx * nx - ny * ny).sqrt();
            normal.extend([
                ((nx * 0.5 + 0.5) * 255.0) as u8,
                ((ny * 0.5 + 0.5) * 255.0) as u8,
                ((nz * 0.5 + 0.5) * 255.0) as u8,
                255,
            ]);
        }
    }
    let (range, colour) = encode_colour(&albedo, &[]);
    let desc = FabricDesc {
        tile_m: TILE_M,
        yarns: [8, 8],
        weave_repeat: [2, 2],
        range,
        // (no fuzz: the picture's mean is then the garment's own)
        sheen: [0.0; 3],
        sheen_roughness: 0.5,
        sheen_fit: None,
    };
    (desc, colour, packed, normal)
}

/// A square of cloth 32 cm wide in the plane z = 0, facing +z, on one joint; its second
/// coordinates are its metres. `wear` is the blue of its metal-rough map; the worn one's
/// material also says metal, as a glTF material left at its default does.
fn cache_cloth(eng: &mut EngineState, handle: u64, wear: u8, metallic_factor: f32) {
    let own = eng
        .renderer
        .register_texture(2, 2, &[255, 255, wear, 255].repeat(4));
    let corners = [(0.0f32, 0.0f32), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
    let vertices: Vec<Vertex3D> = corners
        .into_iter()
        .map(|(u, v)| Vertex3D {
            position: [(u - 0.5) * 0.32, (v - 0.5) * 0.32, 0.0],
            normal: [0.0, 0.0, 1.0],
            color: [0.5, 0.5, 0.5, 0.998],
            uv: [u, v],
            joints: [0.0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
        })
        .collect();
    let mesh = MeshData {
        material_name: Some("test_cloth".into()),
        vertices: vertices.into(),
        secondary_tex_coords: Some(
            corners
                .into_iter()
                .map(|(u, v)| [(u - 0.5) * 0.32, (v - 0.5) * 0.32])
                .collect(),
        ),
        fabric: Some(MaterialFabric::new("test_weave", TILE_M)),
        indices: vec![0, 1, 2, 0, 2, 3],
        texture_idx: None,
        normal_texture_idx: None,
        metallic_roughness_texture_idx: Some(own),
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: None,
        metallic_factor,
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
    assert!(eng.renderer.cache_model_if_static(handle, &[mesh]));
}

/// The cloth's HDR picture, green: seen square on from half a metre, 16 cm of it across, the
/// sun 30 degrees off its normal.
fn render(eng: &mut EngineState, handle: u64, tag: &str) -> Vec<f32> {
    let dir = std::env::temp_dir().join(format!("bloom-fabric-layer-{}-{tag}", std::process::id()));
    let frames = 4;
    for f in 0..frames {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 18.18, 0.0);
        r.set_directional_light(0.5, 0.0, 0.8660254, 255.0, 255.0, 255.0, 3.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.2);
        r.set_joint_matrices_scaled(0x10_0001, &[IDENTITY], 1.0, [0.0; 3], 0.0, 1.0);
        r.draw_model_cached_skinned(handle, [0.0; 3], 1.0, [1.0, 1.0, 1.0, 1.0]);
        if f + 1 == frames {
            r.screenshot_requested = true;
            r.pending_quality_capture_dir = Some(dir.to_string_lossy().into_owned());
        }
        eng.end_frame();
    }
    let data = std::fs::read(dir.join("hdr-scene.pfm")).expect("HDR capture");
    let _ = std::fs::remove_dir_all(&dir);
    let mut parts = data.splitn(4, |b| *b == b'\n');
    assert_eq!(parts.next(), Some(&b"PF"[..]));
    parts.next();
    parts.next();
    parts
        .next()
        .unwrap()
        .chunks_exact(12)
        .map(|b| f32::from_le_bytes([b[4], b[5], b[6], b[7]]))
        .collect()
}

struct Measured {
    mean: f32,
    /// Standard deviation over mean.
    contrast: f32,
    /// The pattern's correlation with itself one tile to the side.
    repeat: f32,
}

fn measure(image: &[f32]) -> Measured {
    let size = SIZE as usize;
    let mean = image.iter().sum::<f32>() / image.len() as f32;
    let variance = image.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / image.len() as f32;
    let (mut product, mut n) = (0.0f32, 0.0f32);
    for y in 0..size {
        for x in 0..size - TILE_PX {
            product += (image[y * size + x] - mean) * (image[y * size + x + TILE_PX] - mean);
            n += 1.0;
        }
    }
    Measured {
        mean,
        contrast: variance.sqrt() / mean,
        repeat: product / n / variance.max(1e-12),
    }
}

#[test]
fn a_garment_takes_its_fabric_and_wear_takes_the_yarns_out() {
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    cache_cloth(&mut eng, NEW, 0, 0.0);
    cache_cloth(&mut eng, WORN, 255, 1.0);
    let plain = measure(&render(&mut eng, NEW, "plain"));
    assert!(plain.mean > 0.05, "the cloth is lit: {}", plain.mean);
    assert!(plain.contrast < 0.01, "and plain: {}", plain.contrast);

    let (desc, colour, packed, normal) = weave();
    let maps = FabricMaps {
        size: TEXELS,
        colour: &colour,
        packed: &packed,
        normal: &normal,
    };
    let cut = FabricDesc {
        yarns: [7, 8],
        ..desc.clone()
    };
    assert_eq!(
        eng.renderer.register_fabric("test_weave", &cut, &maps),
        Err(FabricError::Weave)
    );
    let refused = measure(&render(&mut eng, NEW, "refused"));
    assert!(
        (refused.mean - plain.mean).abs() < 1e-4 && refused.contrast < 0.01,
        "a refused fabric changes nothing: {} against {}",
        refused.mean,
        plain.mean
    );
    assert_eq!(
        eng.renderer.register_fabric("test_weave", &desc, &maps),
        Ok(())
    );

    // the yarns are there, moved cell by cell: the picture does not repeat at one tile
    let woven = measure(&render(&mut eng, NEW, "woven"));
    assert!(woven.contrast > 0.15, "yarns: {}", woven.contrast);
    assert!(woven.repeat < 0.3, "repeat, cells moved: {}", woven.repeat);
    // the fabric's colour has a mean of one: the garment keeps its own brightness (the yarns'
    // slopes take a little of the sun)
    let kept = woven.mean / plain.mean;
    assert!((0.92..1.04).contains(&kept), "mean kept: {kept}");

    // the same without the move: every tile is the one beside it
    assert!(eng.renderer.set_fabric_material_shift("_cloth", false));
    let lattice = measure(&render(&mut eng, NEW, "lattice"));
    assert!(
        lattice.repeat > 0.7,
        "repeat, cells as they lie: {}",
        lattice.repeat
    );
    assert!(
        (lattice.contrast / woven.contrast - 1.0).abs() < 0.15,
        "the move changes where the yarns are, not how strong: {} against {}",
        lattice.contrast,
        woven.contrast
    );
    assert!(eng.renderer.set_fabric_material_shift("_cloth", true));

    // worn through: no yarns, the garment's own colour; and its blue texel is wear, not
    // metal, whatever the material's metallic factor says
    let worn = measure(&render(&mut eng, WORN, "worn"));
    println!(
        "plain {:.4} ({:.4}); woven {:.4} ({:.4}, repeat {:.3}); lattice repeat {:.3}; worn {:.4} ({:.4})",
        plain.mean, plain.contrast, woven.mean, woven.contrast, woven.repeat, lattice.repeat,
        worn.mean, worn.contrast
    );
    assert!(worn.contrast < 0.01, "worn smooth: {}", worn.contrast);
    let own = worn.mean / plain.mean;
    assert!(
        (0.97..1.03).contains(&own),
        "worn cloth is the plain cloth: {own}"
    );
}

/// A fabric from its six files: packed as `register_fabric` takes them, and refused when a
/// file is no image or not the size of the others.
#[test]
fn a_fabric_registers_from_its_files() {
    use bloom_shared::renderer::fabric_layer::FabricFiles;
    let Some(mut eng) = engine() else {
        eprintln!("no adapter: nothing proved");
        return;
    };
    let (desc, albedo, packed, normal) = weave();
    let png = |texels: &[u8], size: u32| {
        let mut file = std::io::Cursor::new(Vec::new());
        image::RgbaImage::from_raw(size, size, texels.to_vec())
            .unwrap()
            .write_to(&mut file, image::ImageFormat::Png)
            .unwrap();
        file.into_inner()
    };
    let channel = |c: usize| -> Vec<u8> {
        packed
            .chunks_exact(4)
            .flat_map(|t| [t[c], t[c], t[c], 255])
            .collect()
    };
    let white = vec![255u8; (TEXELS * TEXELS * 4) as usize];
    let (albedo, occlusion, normal) = (
        png(&albedo, TEXELS),
        png(&white, TEXELS),
        png(&normal, TEXELS),
    );
    let (roughness, height, sheen) = (
        png(&channel(0), TEXELS),
        png(&channel(1), TEXELS),
        png(&channel(2), TEXELS),
    );
    let small = png(&white[..(TEXELS * TEXELS) as usize], TEXELS / 2);
    let files = FabricFiles {
        albedo: &albedo,
        occlusion: &occlusion,
        roughness: &roughness,
        height: &height,
        sheen: &sheen,
        normal: &normal,
    };
    assert_eq!(
        eng.renderer.register_fabric_files(
            "from_files",
            &desc,
            &FabricFiles {
                height: &small,
                ..files
            }
        ),
        Err(FabricError::Files)
    );
    assert_eq!(
        eng.renderer.register_fabric_files(
            "from_files",
            &desc,
            &FabricFiles {
                sheen: b"no image",
                ..files
            }
        ),
        Err(FabricError::Files)
    );
    assert_eq!(
        eng.renderer
            .register_fabric_files("from_files", &desc, &files),
        Ok(())
    );
}
