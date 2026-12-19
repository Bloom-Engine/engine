//! A custom material in full sun: what `sample_sun_shadow_n` (common/shadows.wgsl) gives a card
//! that nothing shadows. It must be 1; less is the shadow lookup darkening every custom material
//! in the sun.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D};

const SIZE: u32 = 128;

const SHADER: &str = r#"
#include "material_abi.wgsl"
#include "common/shadows.wgsl"
struct VsOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) world: vec3<f32>,
  @location(1) normal: vec3<f32>,
};
@vertex
fn vs_main(in: VertexInput) -> VsOut {
  var out: VsOut;
  out.clip = draw.mvp * vec4<f32>(in.position, 1.0);
  out.world = (draw.model * vec4<f32>(in.position, 1.0)).xyz;
  out.normal = (draw.model * vec4<f32>(in.normal, 0.0)).xyz;
  return out;
}
@fragment
fn fs_main(in: VsOut) -> OpaqueOut {
  let visible = sample_sun_shadow_n(in.world, normalize(in.normal));
  var out: OpaqueOut;
  out.hdr = vec4<f32>(vec3<f32>(visible), 1.0);
  out.material = vec2<f32>(0.0, 1.0);
  out.velocity = vec2<f32>(0.0, 0.0);
  out.albedo = vec4<f32>(1.0);
  return out;
}
"#;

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
    r.set_manual_exposure(1.0);
    r.set_shadows_enabled(true);
    Some(eng)
}

/// A 1 m card facing +z, at the origin.
fn card() -> MeshData {
    let vertices: Vec<Vertex3D> = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]
        .iter()
        .map(|p: &[f32; 2]| Vertex3D {
            position: [p[0], p[1], 0.0],
            normal: [0.0, 0.0, 1.0],
            color: [1.0; 4],
            uv: [0.0; 2],
            joints: [0.0; 4],
            weights: [0.0; 4],
            tangent: [1.0, 0.0, 0.0, 1.0],
        })
        .collect();
    MeshData {
        material_name: None,
        vertices: vertices.into(),
        indices: vec![0, 1, 2, 0, 2, 3],
        secondary_tex_coords: None,
        fabric: None,
        texture_idx: None,
        normal_texture_idx: None,
        metallic_roughness_texture_idx: None,
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: None,
        metallic_factor: 0.0,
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
    }
}

#[test]
fn a_custom_card_in_full_sun_is_not_shadowed() {
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let material = eng.renderer.compile_material(SHADER).expect("compiles");
    assert!(eng.renderer.cache_model_if_static(0xC5A0_0001, &[card()]));
    for (sun, name) in [
        ([0.0f64, 0.0, 1.0], "square on"),
        ([0.5, 0.3, 0.81], "at 36 degrees"),
        ([0.9, 0.2, 0.39], "at 67 degrees"),
    ] {
        let mut shot = None;
        for f in 0..6 {
            eng.begin_frame();
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 255.0);
            r.begin_mode_3d(0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 40.0, 0.0);
            r.set_directional_light(sun[0], sun[1], sun[2], 255.0, 255.0, 255.0, 1.0);
            r.submit_material_draw(material, 0xC5A0_0001, 0, [0.0; 3], 1.0, [1.0; 4]);
            r.screenshot_requested = f == 5;
            eng.end_frame();
            shot = eng.renderer.screenshot_data.take().or(shot);
        }
        let (_, _, rgba) = shot.expect("a picture");
        // the middle 32 x 32 pixels, all on the card (8-bit, tonemapped: a lit card is bright)
        let mut values = Vec::new();
        for y in SIZE / 2 - 16..SIZE / 2 + 16 {
            for x in SIZE / 2 - 16..SIZE / 2 + 16 {
                values.push(rgba[((y * SIZE + x) * 4) as usize]);
            }
        }
        let dark = values.iter().filter(|v| **v < 128).count() as f32 / values.len() as f32;
        let mean = values.iter().map(|v| *v as f32).sum::<f32>() / values.len() as f32;
        println!(
            "custom card, sun {name}: mean {mean:.1} of 255, {:.1} % of the pixels shadowed",
            dark * 100.0
        );
        assert!(
            dark < 0.01,
            "sun {name}: {:.1} % of a card in full sun reads as shadowed",
            dark * 100.0
        );
    }
}
