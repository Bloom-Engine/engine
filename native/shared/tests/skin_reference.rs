//! Renders the subsurface-scattering reference scenes of tools/skin_reference/spec.json with the
//! engine, as linear float maps, for tools/skin_reference/measure.py to compare with Cycles' random
//! walk. Not a pass/fail test by itself (ignored): run it with an output directory,
//!
//!     SKIN_REF_OUT=<dir> cargo test --release --test skin_reference -- --ignored --nocapture
//!
//! and measure `<dir>/<case>.pfm` against the Cycles EXRs. Coordinates are the spec's: the camera and
//! the light are placed in the same frame as the geometry, so its up axis does not matter.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D};
use serde_json::Value;

const SKIN_SUFFIX: &str = "skin_reference_skin";
const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn engine(w: u32, h: u32) -> Option<EngineState> {
    // a character shadow tile, as on a character close up: millimetre shadows
    // (SKIN_REF_TILES=0: the cascades alone, for comparison)
    let tiles = std::env::var("SKIN_REF_TILES").map_or(1, |t| t.parse().expect("SKIN_REF_TILES"));
    // SKIN_REF_SHADOW_MAP: the cascade and tile map size (1024, 2048, 4096; the default otherwise)
    if let Ok(size) = std::env::var("SKIN_REF_SHADOW_MAP") {
        assert!(bloom_shared::shadows::store_cascade_map_size(
            size.parse().expect("SKIN_REF_SHADOW_MAP")
        ));
    }
    bloom_shared::character_shadows::store_capacity(tiles);
    // SKIN_REF_SCATTER=0: the profile's wrap alone, without the scattering passes
    bloom_shared::renderer::skin_scattering::store_requested(scatter());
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
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, w, h));
    // The engine's fixed clock: time-driven content (the sky, wind, dither noise, drift) then
    // depends on the frame count, not on how long a cold first run took.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    let r = &mut eng.renderer;
    // direct light and what scatters under the skin, nothing else
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    // (SKIN_REF_SSAO=1: with screen-space ambient occlusion, to see it with the contact term)
    r.set_ssao_enabled(std::env::var("SKIN_REF_SSAO").is_ok_and(|s| s == "1"));
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    r.set_env_intensity(0.0);
    r.set_aerial_perspective_strength(0.0);
    r.set_shadows_enabled(true);
    // the scenes sit 4 m from the camera: keep the cascades on them
    r.set_shadow_distance(6.0);
    // no shadow floor: the floor stands for bounce light, and these scenes have none
    // (vertex occlusion marks the surfaces as rooms', whose floor is 0)
    r.set_vertex_occlusion(true);
    Some(eng)
}

fn scatter() -> bool {
    std::env::var("SKIN_REF_SCATTER").map_or(true, |s| s != "0")
}

fn vec3(v: &Value) -> [f32; 3] {
    std::array::from_fn(|i| v[i].as_f64().expect("number") as f32)
}

fn vertex(p: [f32; 3], n: [f32; 3], skinned: bool) -> Vertex3D {
    Vertex3D {
        position: p,
        normal: n,
        color: [1.0, 1.0, 1.0, 0.998],
        uv: [0.0; 2],
        joints: [0.0; 4],
        weights: if skinned {
            [1.0, 0.0, 0.0, 0.0]
        } else {
            [0.0; 4]
        },
        tangent: [1.0, 0.0, 0.0, 1.0],
    }
}

fn push_box(v: &mut Vec<Vertex3D>, idx: &mut Vec<u32>, c: [f32; 3], s: [f32; 3], skinned: bool) {
    let lo: [f32; 3] = std::array::from_fn(|i| c[i] - s[i] / 2.0);
    let hi: [f32; 3] = std::array::from_fn(|i| c[i] + s[i] / 2.0);
    for (axis, sign) in [
        (0, -1.0f32),
        (0, 1.0),
        (1, -1.0),
        (1, 1.0),
        (2, -1.0),
        (2, 1.0),
    ] {
        let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
        let base = v.len() as u32;
        let mut n = [0.0f32; 3];
        n[axis] = sign;
        for (i, j) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
            let mut p = [0.0f32; 3];
            p[axis] = if sign > 0.0 { hi[axis] } else { lo[axis] };
            p[a] = if i == 0 { lo[a] } else { hi[a] };
            p[b] = if j == 0 { lo[b] } else { hi[b] };
            v.push(vertex(p, n, skinned));
        }
        if sign > 0.0 {
            idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        } else {
            idx.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
        }
    }
}

fn push_sphere(v: &mut Vec<Vertex3D>, idx: &mut Vec<u32>, c: [f32; 3], r: f32, skinned: bool) {
    let (seg, rings) = (256u32, 128u32);
    let base = v.len() as u32;
    for i in 0..=rings {
        let th = std::f32::consts::PI * i as f32 / rings as f32;
        for j in 0..=seg {
            let ph = std::f32::consts::TAU * j as f32 / seg as f32;
            let n = [th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin()];
            v.push(vertex(std::array::from_fn(|k| c[k] + r * n[k]), n, skinned));
        }
    }
    for i in 0..rings {
        for j in 0..seg {
            let a = base + i * (seg + 1) + j;
            let b = a + seg + 1;
            idx.extend_from_slice(&[a, a + 1, b, a + 1, b + 1, b]);
        }
    }
}

fn mesh(
    name: Option<&str>,
    vertices: Vec<Vertex3D>,
    indices: Vec<u32>,
    roughness: f32,
) -> MeshData {
    MeshData {
        material_name: name.map(Into::into),
        vertices: vertices.into(),
        secondary_tex_coords: None,
        fabric: None,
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
        double_sided: false,
        transmission: Default::default(),
        layered_pbr: Default::default(),
        texture_params: Default::default(),
        morph: None,
    }
}

#[test]
#[ignore = "renders the skin reference scenes for measure.py; set SKIN_REF_OUT"]
fn render_skin_reference_scenes() {
    let out = std::env::var("SKIN_REF_OUT").expect("set SKIN_REF_OUT to an output directory");
    std::fs::create_dir_all(&out).expect("output directory");
    // SKIN_REF_SPEC: another spec file (a sweep's variant of the scenes)
    let spec_path = std::env::var("SKIN_REF_SPEC").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tools/skin_reference/spec.json"
        )
        .to_owned()
    });
    let spec: Value =
        serde_json::from_str(&std::fs::read_to_string(&spec_path).expect("spec")).expect("json");
    let (w, h) = (
        spec["image"]["width"].as_u64().unwrap() as u32,
        spec["image"]["height"].as_u64().unwrap() as u32,
    );
    let only = std::env::var("SKIN_REF_CASE").ok();
    let skin = &spec["skin"];
    let albedo = vec3(&skin["albedo_linear"]);
    let roughness = skin["roughness"].as_f64().unwrap() as f32;
    let tiles = std::env::var("SKIN_REF_TILES").map_or(1, |t| t.parse().expect("SKIN_REF_TILES"));
    let Some(mut eng) = engine(w, h) else {
        eprintln!("no GPU adapter; nothing rendered");
        return;
    };
    // the profile's widths are wrap fractions (what stands in for scattering at a distance);
    // the scattering passes read the spec's radii
    eng.renderer
        .set_skin_material_profile(SKIN_SUFFIX, [0.5, 0.2, 0.1]);
    if scatter() {
        assert!(eng
            .renderer
            .set_skin_scattering(vec3(&skin["radius_mm"]), albedo));
        if let Some(taps) = std::env::var("SKIN_REF_CONTACT_TAPS")
            .ok()
            .and_then(|s| s.parse().ok())
        {
            eng.renderer.set_skin_contact_taps(taps);
        }
    }

    for (case_index, case) in spec["cases"].as_array().unwrap().iter().enumerate() {
        let name = case["name"].as_str().unwrap();
        if only.as_deref().is_some_and(|o| o != name) {
            continue;
        }
        // one skinned model: the skin, and the opaque black parts (the bar over the slab) as its
        // second mesh, so that they cast into the character's tile at its resolution
        let handle = 0x5C1A_0000 + case_index as u64;
        let (mut sv, mut si, mut bv, mut bi) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for g in case["geometry"].as_array().unwrap() {
            let is_skin = g["material"] == "skin";
            let (v, i) = if is_skin {
                (&mut sv, &mut si)
            } else {
                (&mut bv, &mut bi)
            };
            match g["kind"].as_str().unwrap() {
                "box" => push_box(v, i, vec3(&g["center"]), vec3(&g["size"]), true),
                "sphere" => push_sphere(
                    v,
                    i,
                    vec3(&g["center"]),
                    g["radius"].as_f64().unwrap() as f32,
                    true,
                ),
                other => panic!("unknown geometry {other}"),
            }
        }
        for v in bv.iter_mut() {
            // black: the tint multiplies the vertex colour
            v.color = [0.0, 0.0, 0.0, 0.998];
        }
        let skin_name = format!("ref_{SKIN_SUFFIX}");
        let mut meshes = vec![mesh(Some(&skin_name), sv, si, roughness)];
        if !bv.is_empty() {
            meshes.push(mesh(None, bv, bi, 1.0));
        }
        assert!(eng.renderer.cache_model_if_static(handle, &meshes));
        assert!(eng.renderer.is_model_skinned(handle));
        let sun = &case["sun"];
        let dir = vec3(&sun["direction"]);
        let irradiance = sun["irradiance_w_m2"].as_f64().unwrap();
        eng.renderer
            .set_sun_angular_diameter(sun["angular_diameter_deg"].as_f64().unwrap() as f32);
        let cam = &case["camera"];
        let (p, at, up) = (
            vec3(&cam["position"]),
            vec3(&cam["look_at"]),
            vec3(&cam["up"]),
        );
        // (a long lens: the shadow cascades fit a perspective frustum)
        let fov = cam["fov_deg"].as_f64().unwrap() as f32;
        let frames = 12;
        for f in 0..frames {
            eng.begin_frame();
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 255.0);
            r.begin_mode_3d(
                p[0], p[1], p[2], at[0], at[1], at[2], up[0], up[1], up[2], fov, 0.0,
            );
            r.set_directional_light(
                dir[0] as f64,
                dir[1] as f64,
                dir[2] as f64,
                255.0,
                255.0,
                255.0,
                irradiance,
            );
            // (a uniform sky, where the case has one)
            let sky = case
                .get("world_background_linear")
                .map_or([0.0; 3], |v| vec3(v));
            r.set_ambient_light(
                sky[0] as f64 * 255.0,
                sky[1] as f64 * 255.0,
                sky[2] as f64 * 255.0,
                if sky == [0.0; 3] { 0.0 } else { 1.0 },
            );
            r.set_character_shadows(tiles, 20.0);
            r.set_joint_matrices_scaled(0x10_0001, &[IDENTITY], 1.0, [0.0; 3], 0.0, 1.0);
            r.draw_model_cached_skinned(
                handle,
                [0.0; 3],
                1.0,
                [albedo[0], albedo[1], albedo[2], 1.0],
            );
            if f + 1 == frames {
                r.screenshot_requested = true;
                r.pending_quality_capture_dir = Some(format!("{out}/{name}.capture"));
            }
            eng.end_frame();
            if f + 1 == frames {
                // the picture as composed (what ambient occlusion did is only there)
                if let Some((w, h, rgba)) = eng.renderer.screenshot_data.take() {
                    image::save_buffer(
                        format!("{out}/{name}.final.png"),
                        &rgba,
                        w,
                        h,
                        image::ColorType::Rgba8,
                    )
                    .expect("final picture");
                }
            }
        }
        let from = format!("{out}/{name}.capture/hdr-scene.pfm");
        std::fs::copy(&from, format!("{out}/{name}.pfm")).unwrap_or_else(|e| panic!("{from}: {e}"));
        println!("wrote {out}/{name}.pfm");
    }
}
