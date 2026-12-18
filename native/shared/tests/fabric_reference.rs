//! Renders the fabric reference scenes of tools/fabric_reference/spec.json with the engine, as
//! linear float maps, for tools/fabric_reference/measure.py to compare with Cycles. Not a
//! pass/fail test by itself (ignored), and the fabric's files are not in this repository:
//!
//!     FABRIC_REF_FABRIC=<prefix> FABRIC_REF_OUT=<dir> \
//!         cargo test --release --test fabric_reference -- --ignored --nocapture
//!
//! `<prefix>_albedo.png`, `_ao.png`, `_rough.png`, `_height.png`, `_sheen.png`, `_normal.png`
//! and `<prefix>.json` (the tile's size, the sheen and the albedo's mean), as the Cycles script
//! takes them. FABRIC_REF_SHIFT=0: cells as they lie. FABRIC_REF_TEXELS=<n>: the maps reduced to
//! n texels a side first. BLOOM_MOBILE_SHADING=1 gives the reduced shader's column.
//! FABRIC_REF_THREADS=<width>,<shade> varies the threads of both patches.
//! FABRIC_REF_LOOK=<contrast>,<relief> scales yarn contrast and relief on both patches.
//!
//! The second coordinates are the patch's metres, v along +y. glTF's v runs down the image and
//! Cycles' up it, so the engine's picture is Cycles' with the warp turned end for end; the sun
//! leans across the warps, so the measures are the same.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MaterialFabric, MeshData};
use bloom_shared::renderer::fabric_layer::{encode_colour, FabricDesc, FabricMaps};
use bloom_shared::renderer::{Renderer, Vertex3D};
use serde_json::Value;

const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn engine(size: u32) -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        backend_options: gpu::BackendOptions::from_env_or_default(),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        // (for FABRIC_REF_TIME)
        required_features: adapter.features() & gpu::Features::TIMESTAMP_QUERY,
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, size, size));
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

/// One byte a texel from a grey map of any depth.
fn grey(prefix: &str, what: &str) -> (u32, Vec<u8>) {
    let image =
        image::open(format!("{prefix}_{what}.png")).unwrap_or_else(|e| panic!("{what}: {e}"));
    (image.width(), image.to_luma8().into_raw())
}

fn rgba(prefix: &str, what: &str) -> Vec<u8> {
    image::open(format!("{prefix}_{what}.png"))
        .unwrap_or_else(|e| panic!("{what}: {e}"))
        .to_rgba8()
        .into_raw()
}

/// A four-byte map at half its size: the mean of each four texels, `decode` and `encode` about
/// it (colour is averaged as light, a normal as a vector).
fn halved(size: u32, map: &[u8], decode: fn(u8) -> f32, encode: fn(f32) -> u8) -> Vec<u8> {
    let (size, half) = (size as usize, size as usize / 2);
    let mut out = Vec::with_capacity(half * half * 4);
    for y in 0..half {
        for x in 0..half {
            for c in 0..4 {
                let sum: f32 = [(0, 0), (1, 0), (0, 1), (1, 1)]
                    .iter()
                    .map(|(dx, dy)| decode(map[((2 * y + dy) * size + 2 * x + dx) * 4 + c]))
                    .sum();
                out.push(encode(sum * 0.25));
            }
        }
    }
    out
}

fn srgb_decode(v: u8) -> f32 {
    let v = v as f32 / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn srgb_encode(v: f32) -> u8 {
    let v = if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (v * 255.0).round() as u8
}

/// The patch on one joint: `points` rows of (position, normal, metres of cloth), two to a column.
fn cache_patch(
    eng: &mut EngineState,
    handle: u64,
    columns: &[([f32; 3], [f32; 3], f32)],
    length: f32,
    tile_m: f32,
    colour: [f32; 3],
    roughness: f32,
    fabric: &str,
) {
    let mut vertices = Vec::new();
    let mut metres = Vec::new();
    let mut indices = Vec::new();
    for (i, (position, normal, u)) in columns.iter().enumerate() {
        for end in [-0.5f32, 0.5] {
            vertices.push(Vertex3D {
                position: [position[0], end * length, position[2]],
                normal: *normal,
                color: [colour[0], colour[1], colour[2], 0.998],
                uv: [0.0, 0.0],
                joints: [0.0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
            metres.push([*u, end * length]);
        }
        if i > 0 {
            let a = (i as u32 - 1) * 2;
            indices.extend([a, a + 2, a + 3, a, a + 3, a + 1]);
        }
    }
    let mut material = MaterialFabric::new(fabric, tile_m);
    let pair = |key: &str, fields: &str| {
        let input = std::env::var(key).ok()?;
        let (a, b) = input
            .split_once(',')
            .unwrap_or_else(|| panic!("{key}={fields}"));
        Some([a, b].map(|s| s.trim().parse::<f32>().expect(key)))
    };
    if let Some([width, shade]) = pair("FABRIC_REF_THREADS", "<width>,<shade>") {
        material.thread_width = width.clamp(0.0, 0.5);
        material.thread_shade = shade.clamp(0.0, 0.5);
    }
    if let Some([contrast, relief]) = pair("FABRIC_REF_LOOK", "<contrast>,<relief>") {
        material.thread_contrast = contrast.clamp(0.25, 3.0);
        material.thread_relief = relief.clamp(0.0, 2.0);
    }
    let mesh = MeshData {
        material_name: Some("reference_cloth".into()),
        vertices: vertices.into(),
        secondary_tex_coords: Some(metres),
        fabric: Some(material),
        indices,
        texture_idx: None,
        normal_texture_idx: None,
        metallic_roughness_texture_idx: None,
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: None,
        metallic_factor: 0.0,
        roughness_factor: roughness,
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

/// FABRIC_REF_SHEEN_TABLE: a published table of the fitted fuzz lobe, 32 roughnesses by 32
/// cosines of three numbers each as `Vector3f(a, b, r)` entries (not in this repository); the
/// fabric's lobe is read from it at its roughness.
fn sheen_fit(roughness: f32) -> Option<[[f32; 3]; 8]> {
    // (FABRIC_REF_SHEEN_FIT: the output of tools/fabric_reference/fit_fuzz.py --json, the lobe
    // fitted to measurements; read at the fabric's roughness between its two neighbours)
    if let Ok(path) = std::env::var("FABRIC_REF_SHEEN_FIT") {
        let fits: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let mut rows: Vec<(f32, [[f32; 3]; 8])> = fits
            .as_object()
            .unwrap()
            .iter()
            .map(|(at, fit)| {
                let mut row = [[0.0; 3]; 8];
                for (i, entry) in row.iter_mut().enumerate() {
                    *entry = [0, 1, 2].map(|k| fit[i][k].as_f64().unwrap() as f32);
                }
                (at.parse().unwrap(), row)
            })
            .collect();
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        let above = rows
            .iter()
            .position(|r| r.0 >= roughness)
            .unwrap_or(rows.len() - 1)
            .max(1);
        let (lo, hi) = (&rows[above - 1], &rows[above]);
        let t = ((roughness - lo.0) / (hi.0 - lo.0)).clamp(0.0, 1.0);
        let mut fit = [[0.0; 3]; 8];
        for i in 0..8 {
            for k in 0..3 {
                fit[i][k] = lo.1[i][k] + (hi.1[i][k] - lo.1[i][k]) * t;
            }
        }
        return Some(fit);
    }
    let text = std::fs::read_to_string(std::env::var("FABRIC_REF_SHEEN_TABLE").ok()?).unwrap();
    let table: Vec<[f32; 3]> = text
        .split("Vector3f(")
        .skip(1)
        .map(|entry| {
            let mut numbers = entry.split(')').next().unwrap().split(',');
            [0; 3].map(|_| numbers.next().unwrap().trim().parse().unwrap())
        })
        .collect();
    assert_eq!(table.len(), 32 * 32);
    let at = |row: f32, col: f32| -> [f32; 3] {
        let (r, c) = ((row as usize).min(30), (col as usize).min(30));
        let (rf, cf) = (row - r as f32, col - c as f32);
        [0, 1, 2].map(|k| {
            let v = |r: usize, c: usize| table[r * 32 + c][k];
            (v(r, c) * (1.0 - cf) + v(r, c + 1) * cf) * (1.0 - rf)
                + (v(r + 1, c) * (1.0 - cf) + v(r + 1, c + 1) * cf) * rf
        })
    };
    let mut fit = [[0.0; 3]; 8];
    for (i, entry) in fit.iter_mut().enumerate() {
        *entry = at(
            roughness.clamp(0.0, 1.0) * 31.0,
            (1.0 - i as f32 / 7.0) * 31.0,
        );
    }
    Some(fit)
}

#[test]
#[ignore = "needs a fabric's files: FABRIC_REF_FABRIC and FABRIC_REF_OUT"]
fn render_the_reference_cases() {
    let prefix = std::env::var("FABRIC_REF_FABRIC").expect("FABRIC_REF_FABRIC");
    let out = std::path::PathBuf::from(std::env::var("FABRIC_REF_OUT").expect("FABRIC_REF_OUT"));
    std::fs::create_dir_all(&out).unwrap();
    let spec: Value =
        serde_json::from_str(include_str!("../../../tools/fabric_reference/spec.json")).unwrap();
    let fabric: Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{prefix}.json")).unwrap()).unwrap();
    let number = |v: &Value| v.as_f64().unwrap() as f32;
    let three = |v: &Value| [number(&v[0]), number(&v[1]), number(&v[2])];

    // the fabric's three maps from its files
    let (mut size, occlusion) = grey(&prefix, "ao");
    let (_, rough) = grey(&prefix, "rough");
    let (_, height) = grey(&prefix, "height");
    let (_, sheen) = grey(&prefix, "sheen");
    let mut albedo = rgba(&prefix, "albedo");
    for (texel, occlusion) in albedo.chunks_exact_mut(4).zip(&occlusion) {
        texel[3] = *occlusion;
    }
    let mut packed: Vec<u8> = (0..rough.len())
        .flat_map(|i| [rough[i], height[i], sheen[i], 255])
        .collect();
    let mut normal = rgba(&prefix, "normal");
    let texels =
        std::env::var("FABRIC_REF_TEXELS").map_or(size, |t| t.parse().expect("FABRIC_REF_TEXELS"));
    while size > texels {
        let plain = (|v| v as f32, |v: f32| v.round() as u8);
        // (colour as light; its alpha, the occlusion, is not colour, but a mean of light is
        // close enough for a reduced reference map)
        albedo = halved(size, &albedo, srgb_decode, srgb_encode);
        packed = halved(size, &packed, plain.0, plain.1);
        normal = halved(size, &normal, plain.0, plain.1);
        size /= 2;
    }
    let occlusion: Vec<u8> = albedo.chunks_exact(4).map(|t| t[3]).collect();
    let (range, colour) = encode_colour(&albedo, &occlusion);
    // (the fabric's own numbers where its file has them, as render_cycles.py takes them)
    let count = |v: &serde_json::Value, i: usize| v[i].as_u64().map(|n| n as u32);
    // The spec gives only repeats. Keep the yarn count too when the fabric gives it.
    let weave = [0, 1].map(
        |i| match (count(&fabric["yarns"], i), count(&fabric["repeat"], i)) {
            (Some(yarns), Some(repeat)) => (yarns, repeat),
            _ => (
                count(&spec["fabric"]["weave_repeats_per_tile"], i).expect("repeats"),
                1,
            ),
        },
    );
    let desc = FabricDesc {
        tile_m: number(&fabric["tile_mm"]) / 1000.0,
        yarns: weave.map(|(yarns, _)| yarns),
        weave_repeat: weave.map(|(_, repeat)| repeat),
        range,
        // (FABRIC_REF_SHEEN=0: without the fuzz, against the reference rendered so)
        sheen: if std::env::var("FABRIC_REF_SHEEN").is_ok_and(|s| s == "0") {
            [0.0; 3]
        } else {
            three(&fabric["fabric"]["sheen"])
        },
        sheen_roughness: number(&fabric["fabric"]["sheen_rough"]),
        sheen_fit: sheen_fit(number(&fabric["fabric"]["sheen_rough"])),
    };
    {
        // (what registration works out for the fuzz at a distance, for the record)
        use bloom_shared::renderer::fabric_layer::{far_fuzz, fuzz_fit, normal_moment_mips};
        let levels = normal_moment_mips(size, &normal);
        let whole = levels.last().unwrap();
        let fit = desc
            .sheen_fit
            .unwrap_or_else(|| fuzz_fit(desc.sheen_roughness));
        let albedo = fit.map(|at| at[2]);
        let table = far_fuzz(
            [whole[0] as f32 / 127.5 - 1.0, whole[1] as f32 / 127.5 - 1.0],
            [whole[2] as f32 / 255.0, whole[3] as f32 / 255.0],
            &fit,
        );
        println!(
            "whole tile: spread {:.3} {:.3}; reflectance {albedo:.3?}",
            whole[2] as f32 / 255.0,
            whole[3] as f32 / 255.0
        );
        for (row, turn) in table[0].iter().zip(&table[1]) {
            println!("  far fuzz {row:.3?} turning {turn:.3?}");
        }
    }
    let mean_colour = three(&fabric["mean_linear"]);
    let mean_roughness = rough.iter().map(|v| *v as f32).sum::<f32>() / rough.len() as f32 / 255.0;

    // (timed at 2048 x 2048, 4.2 million pixels of cloth: a small frame leaves the GPU idling
    // at a low clock, and its milliseconds say little)
    let width = if std::env::var("FABRIC_REF_TIME").is_ok() {
        2048
    } else {
        spec["image"]["width"].as_u64().unwrap() as u32
    };
    let Some(mut eng) = engine(width) else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    // (FABRIC_REF_PLAIN=1: the fabric is not registered, and the patches are the plain material)
    let plain = std::env::var("FABRIC_REF_PLAIN").is_ok_and(|s| s == "1");
    eng.renderer
        .register_fabric(
            if plain {
                "not the patches'"
            } else {
                "reference"
            },
            &desc,
            &FabricMaps {
                size,
                colour: &colour,
                packed: &packed,
                normal: &normal,
            },
        )
        .expect("the fabric registers");
    if std::env::var("FABRIC_REF_SHIFT").is_ok_and(|s| s == "0") {
        assert!(eng
            .renderer
            .set_fabric_material_shift("reference_cloth", false));
    }

    let flat = &spec["patch"]["flat"]["size_m"];
    let w = number(&flat[0]);
    cache_patch(
        &mut eng,
        1,
        &[
            ([-w / 2.0, 0.0, 0.0], [0.0, 0.0, 1.0], -w / 2.0),
            ([w / 2.0, 0.0, 0.0], [0.0, 0.0, 1.0], w / 2.0),
        ],
        number(&flat[1]),
        desc.tile_m,
        mean_colour,
        mean_roughness,
        "reference",
    );
    let radius = number(&spec["patch"]["cylinder"]["radius_m"]);
    let arc = 100.0f32.to_radians();
    let columns: Vec<_> = (0..=256)
        .map(|i| {
            let a = (i as f32 / 256.0 * 2.0 - 1.0) * arc;
            (
                [radius * a.sin(), 0.0, radius * a.cos() - radius],
                [a.sin(), 0.0, a.cos()],
                a * radius,
            )
        })
        .collect();
    cache_patch(
        &mut eng,
        2,
        &columns,
        number(&spec["patch"]["cylinder"]["length_m"]),
        desc.tile_m,
        mean_colour,
        mean_roughness,
        "reference",
    );

    eng.renderer.load_env_from_hdr(
        16,
        8,
        &vec![number(&spec["sky"]["radiance_linear"]); 16 * 8 * 3],
    );
    eng.renderer.set_env_intensity(1.0);
    if let Ok(level) = std::env::var("FABRIC_REF_DETAIL") {
        eng.renderer
            .set_fabric_detail(level.parse().expect("FABRIC_REF_DETAIL=0..2"));
    }
    // (FABRIC_REF_ONE_LEVEL=1: level 2 at every distance, where it would go over to level 1)
    if std::env::var("FABRIC_REF_ONE_LEVEL").is_ok_and(|o| o == "1") {
        eng.renderer.set_fabric_level_by_size(false);
    }
    if std::env::var("FABRIC_REF_FACET_SHADE").is_ok_and(|s| s == "0") {
        eng.renderer.set_fabric_facet_shading(false);
    }
    let fov = number(&spec["camera"]["fov_y_deg"]);
    let sun = number(&spec["sun"]["irradiance_linear"]);
    if let Ok(lights) = std::env::var("FABRIC_REF_TIME") {
        // The same patch without the layer (its fabric is not registered), for the cost.
        cache_patch(
            &mut eng,
            3,
            &[
                ([-w / 2.0, 0.0, 0.0], [0.0, 0.0, 1.0], -w / 2.0),
                ([w / 2.0, 0.0, 0.0], [0.0, 0.0, 1.0], w / 2.0),
            ],
            number(&flat[1]),
            desc.tile_m,
            mean_colour,
            mean_roughness,
            "not registered",
        );
        time_the_layer(
            &mut eng,
            fov,
            sun,
            lights.parse().expect("FABRIC_REF_TIME=<lights>"),
        );
        return;
    }
    // (FABRIC_REF_LAMP=1: a lamp in the sun's place, judged against the same references)
    let lamp = std::env::var("FABRIC_REF_LAMP").is_ok_and(|l| l == "1");
    for case in spec["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let handle = if case["patch"] == "flat" { 1 } else { 2 };
        let a = number(&case["sun_from_normal_deg"]).to_radians();
        let distance = number(&case["camera_distance_m"]);
        let lamps = case["lamps"].as_u64().unwrap_or(0) as usize;
        // (and at the far distance the cloth moved a third of a pixel to the side, as one frame
        // of a slow pan, on the cylinder slid round it: `<case>_pan.pfm`)
        let pixel = 2.0 * distance * (fov.to_radians() / 2.0).tan() / width as f32;
        let pans: &[(f32, &str)] = if distance >= 4.0 {
            &[(0.0, ""), (0.37, "_pan")]
        } else {
            &[(0.0, "")]
        };
        for (pan, tag) in pans {
            let dir = out.join(format!("capture-{name}{tag}"));
            let frames = 4;
            for f in 0..frames {
                eng.begin_frame();
                let r = &mut eng.renderer;
                r.set_clear_color(0.0, 0.0, 0.0, 255.0);
                r.begin_mode_3d(0.0, 0.0, distance, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, fov, 0.0);
                r.set_directional_light(
                    a.sin() as f64,
                    0.0,
                    a.cos() as f64,
                    255.0,
                    255.0,
                    255.0,
                    if lamp || lamps > 0 { 0.0 } else { sun as f64 },
                );
                // (far off, so that the patch has the sun's even light; one stands on the sun's
                // side, more in a ring round the camera's axis and share the sun's strength)
                let count = if lamps > 0 { lamps } else { lamp as usize };
                for i in 0..count {
                    let fall = 1.0 - 20.0f32 / 4000.0;
                    let round = i as f32 / count as f32 * std::f32::consts::TAU;
                    let out = 20.0 * a.sin();
                    let (x, y, z) = (out * round.cos(), out * round.sin(), 20.0 * a.cos());
                    let strength = sun / (fall * fall) / count as f32;
                    r.add_point_light(x, y, z, 4000.0, 1.0, 1.0, 1.0, strength);
                }
                // (the sky is the environment below: it gives the specular light as well)
                r.set_ambient_light(255.0, 255.0, 255.0, 0.0);
                // (the cloth moves with its joint)
                let mut joint = IDENTITY;
                // (FABRIC_REF_SIDEWAYS=1: the cylinder itself moved, to show what that measures)
                let sideways = std::env::var("FABRIC_REF_SIDEWAYS").is_ok_and(|s| s == "1");
                if handle == 2 && !sideways {
                    // (round the cylinder's axis: the cloth slides and the cylinder stays, or
                    // the shading across it would move under the measured region and count
                    // as flicker)
                    let (sine, cosine) = (pan * pixel / radius).sin_cos();
                    joint[0] = [cosine, 0.0, -sine, 0.0];
                    joint[2] = [sine, 0.0, cosine, 0.0];
                    joint[3] = [radius * sine, 0.0, radius * cosine - radius, 1.0];
                } else {
                    joint[3][0] = pan * pixel;
                }
                r.set_joint_matrices_scaled(0x10_0001, &[joint], 1.0, [0.0; 3], 0.0, 1.0);
                r.draw_model_cached_skinned(handle, [0.0; 3], 1.0, [1.0, 1.0, 1.0, 1.0]);
                if f + 1 == frames {
                    r.screenshot_requested = true;
                    r.pending_quality_capture_dir = Some(dir.to_string_lossy().into_owned());
                }
                eng.end_frame();
            }
            std::fs::copy(
                dir.join("hdr-scene.pfm"),
                out.join(format!("{name}{tag}.pfm")),
            )
            .expect("HDR capture");
            let _ = std::fs::remove_dir_all(&dir);
        }
        println!("wrote {name}.pfm");
    }
}

/// FABRIC_REF_TIME=<point lights>: the scene pass's GPU time with the cloth filling the frame at
/// 0.3 m, the layer against the same patch without it, in alternating blocks of one run (so a
/// busy machine weighs on both alike). Prints each block and the paired difference.
fn time_the_layer(eng: &mut EngineState, fov: f32, sun: f32, lights: usize) {
    // (FABRIC_REF_TIME_FRAMES: frames a block, 90 unless given)
    let frames: usize = std::env::var("FABRIC_REF_TIME_FRAMES")
        .map_or(90, |f| f.parse().expect("FABRIC_REF_TIME_FRAMES"));
    let block = |eng: &mut EngineState, handle: u64| -> f64 {
        eng.profiler.set_enabled(false);
        eng.profiler.set_enabled(true);
        for _ in 0..frames {
            eng.begin_frame();
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 255.0);
            r.begin_mode_3d(0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, fov, 0.0);
            r.set_directional_light(0.5, 0.0, 0.866, 255.0, 255.0, 255.0, sun as f64);
            r.set_ambient_light(255.0, 255.0, 255.0, 0.0);
            for i in 0..lights {
                let a = i as f32 / lights.max(1) as f32 * std::f32::consts::TAU;
                r.add_point_light(0.3 * a.cos(), 0.3 * a.sin(), 0.25, 3.0, 1.0, 0.9, 0.8, 0.2);
            }
            r.set_joint_matrices_scaled(0x10_0001, &[IDENTITY], 1.0, [0.0; 3], 0.0, 1.0);
            r.draw_model_cached_skinned(handle, [0.0; 3], 1.0, [1.0, 1.0, 1.0, 1.0]);
            eng.end_frame();
        }
        let rows = eng.profiler.snapshot();
        rows.iter()
            .find_map(|(label, _, gpu)| (*label == "main_hdr_pass").then_some((*gpu)?))
            .unwrap_or_else(|| panic!("the scene pass's GPU time; rows: {rows:?}"))
            / 1000.0
    };
    block(eng, 1);
    block(eng, 3);
    let mut differences = Vec::new();
    for pair in 0..8 {
        // (the order turned round every pair)
        let (with, without) = if pair % 2 == 0 {
            let a = block(eng, 1);
            (a, block(eng, 3))
        } else {
            let b = block(eng, 3);
            (block(eng, 1), b)
        };
        println!("pair {pair}: layer {with:.3} ms, plain {without:.3} ms");
        differences.push(with - without);
    }
    differences.sort_by(f64::total_cmp);
    println!(
        "{lights} point lights: the layer costs {:.3} ms on 4.19 million pixels (median of 8 pairs; {:.3} to {:.3})",
        (differences[3] + differences[4]) / 2.0,
        differences[0],
        differences[7]
    );
}
