//! The woven costume profiles (`set_fiber_material_profile`): -2 draws its own yarn relief and a
//! grazing sheen from the metallic-roughness map's red channel; -3 keeps the sheen and leaves the
//! relief out, for cloth whose yarns are in its own maps.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D};

const SIZE: u32 = 256;
const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];
const CLOTH: u64 = 0xC107_0001;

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

/// A square of cloth 20 cm wide in the plane z = 0, facing +z, UV 0..1 over it; its
/// metallic-roughness map says wool everywhere (red 1).
fn cache_cloth(eng: &mut EngineState) {
    let wool = eng
        .renderer
        .register_texture(2, 2, &[255, 150, 0, 255].repeat(4));
    let vertices: Vec<Vertex3D> = [(0.0f32, 0.0f32), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        .into_iter()
        .map(|(u, v)| Vertex3D {
            position: [(u - 0.5) * 0.2, (v - 0.5) * 0.2, 0.0],
            normal: [0.0, 0.0, 1.0],
            color: [0.5, 0.5, 0.5, 0.998],
            uv: [u, v],
            joints: [0.0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
        })
        .collect();
    let mesh = MeshData {
        material_name: Some("test_cloth_weave".into()),
        vertices: vertices.into(),
        secondary_tex_coords: None,
        fabric: None,
        indices: vec![0, 1, 2, 0, 2, 3],
        texture_idx: None,
        normal_texture_idx: None,
        metallic_roughness_texture_idx: Some(wool),
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: None,
        metallic_factor: 1.0,
        roughness_factor: 1.0,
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

/// The cloth's HDR picture: the eye low over it (10 degrees), the sun opposite at 45 degrees.
fn render(eng: &mut EngineState, tag: &str) -> Vec<f32> {
    let dir =
        std::env::temp_dir().join(format!("bloom-fiber-profile-{}-{tag}", std::process::id()));
    let frames = 4;
    for f in 0..frames {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        // 2 cm of cloth across the picture
        r.begin_mode_3d(0.2954, 0.0, 0.0521, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 3.8, 0.0);
        r.set_directional_light(-0.70710678, 0.0, 0.70710678, 255.0, 255.0, 255.0, 3.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.2);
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
    let mut parts = data.splitn(4, |b| *b == b'\n');
    assert_eq!(parts.next(), Some(&b"PF"[..]));
    parts.next();
    parts.next();
    parts
        .next()
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// Mean and, as a share of it, the mean difference between neighbours along a row: the middle
/// half of the picture, green.
fn mean_and_ripple(image: &[f32]) -> (f32, f32) {
    let (mut sum, mut ripple, mut n) = (0.0f32, 0.0f32, 0.0f32);
    for y in SIZE / 4..SIZE * 3 / 4 {
        for x in SIZE / 4..SIZE * 3 / 4 {
            let at = |x: u32| image[((y * SIZE + x) * 3 + 1) as usize];
            sum += at(x);
            ripple += (at(x + 1) - at(x)).abs();
            n += 1.0;
        }
    }
    (sum / n, ripple / sum)
}

#[test]
fn profile_minus_3_keeps_the_woven_sheen_and_leaves_the_yarn_relief_out() {
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    cache_cloth(&mut eng);
    assert!(!eng.renderer.set_fiber_material_profile("_weave", -4.0));
    let (plain, plain_ripple) = mean_and_ripple(&render(&mut eng, "plain"));
    assert!(eng.renderer.set_fiber_material_profile("_weave", -2.0));
    let (woven, woven_ripple) = mean_and_ripple(&render(&mut eng, "woven"));
    assert!(eng.renderer.set_fiber_material_profile("_weave", -3.0));
    let (sheen, sheen_ripple) = mean_and_ripple(&render(&mut eng, "sheen"));
    println!(
        "plain {plain} ({plain_ripple}), woven {woven} ({woven_ripple}), sheen only {sheen} ({sheen_ripple})"
    );
    assert!(plain > 0.01, "the cloth is in the picture: {plain}");
    // the built-in weave is seen as ripple; -3 has none of it
    assert!(
        woven_ripple > 4.0 * plain_ripple.max(1e-4),
        "{woven_ripple}"
    );
    assert!(
        sheen_ripple < 1.5 * plain_ripple.max(1e-4),
        "{sheen_ripple}"
    );
    // the sheen is there: brighter than the plain cloth at this angle, as -2 is
    assert!(sheen > 1.03 * plain, "{sheen} against {plain}");
    assert!(woven > 1.03 * plain, "{woven} against {plain}");
}
