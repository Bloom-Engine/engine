//! `set_temporal_mip_bias` in the picture: a wall with fine stripes at a render scale of 0.67, in the
//! scene's HDR target before TAA. The stripes are there down to the texture's second level and gone
//! (one grey) from its third on, so the contrast tells which levels were read.

use super::indirect_light_tests::{engine_with, read};
use crate::engine::EngineState;
use crate::gpu;
use crate::models::{MaterialAlphaMode, MeshData};
use crate::renderer::Vertex3D;

const SIZE: u32 = 192;
const SCALE: f32 = 0.67;
const TEXELS: u32 = 64;
/// The wall is this far away and the camera's view this wide (degrees).
const AWAY: f32 = 4.0;
const FOV: f32 = 45.0;
/// Two walls (handles), and the level an output pixel's footprint asks for on each, where the render
/// scale's bias alone has it read. On the first that is mostly the grey third level, and one level
/// finer mostly stripes. The second is for a GPU that takes two samples even along a footprint as
/// long as it is wide and reads a level finer for it (the engine's own textures allow 16).
const WALLS: [(u64, f32); 2] = [(0x031B_1A50, 1.7), (0x031B_1A51, 2.7)];

/// The stripes of layer 0, unlit. `SAMPLE` is how it reads them.
const SHADER: &str = r#"
#include "material_abi.wgsl"
struct VsOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) uv: vec2<f32>,
};
@vertex
fn vs_main(in: VertexInput) -> VsOut {
  var out: VsOut;
  out.clip = draw.mvp * vec4<f32>(in.position, 1.0);
  out.uv = in.uv;
  return out;
}
@fragment
fn fs_main(in: VsOut) -> OpaqueOut {
  let dx = dpdx(in.uv);
  let dy = dpdy(in.uv);
  let s = exp2(bloom_mip_bias());
  var out: OpaqueOut;
  out.hdr = vec4<f32>(SAMPLE.rgb, 1.0);
  out.material = vec2<f32>(0.0, 1.0);
  out.velocity = vec2<f32>(0.0, 0.0);
  out.albedo = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  return out;
}
"#;

/// Stripes two texels wide, white and black.
fn stripes() -> Vec<u8> {
    (0..TEXELS * TEXELS)
        .flat_map(|i| {
            let value = if (i % TEXELS) & 2 == 0 { 255 } else { 0 };
            [value, value, value, 255]
        })
        .collect()
}

/// A wall that fills the view, its texture turned so that the stripes meet the pixels in every
/// phase. Turned, not stretched: the footprint is as long as it is wide, whatever the filtering.
fn wall(texture: u32, level: f32) -> MeshData {
    let output_pixel = 2.0 * AWAY * (FOV.to_radians() / 2.0).tan() / SIZE as f32;
    let uv_per_metre = level.exp2() / output_pixel / TEXELS as f32;
    let (sin, cos) = 0.3f32.sin_cos();
    let vertex = |x: f32, y: f32| Vertex3D {
        position: [x, y, 0.0],
        normal: [0.0, 0.0, 1.0],
        color: [1.0; 4],
        uv: [
            (x * cos - y * sin) * uv_per_metre,
            (x * sin + y * cos) * uv_per_metre,
        ],
        ..Default::default()
    };
    let vertices = vec![
        vertex(-3.0, -3.0),
        vertex(3.0, -3.0),
        vertex(3.0, 3.0),
        vertex(-3.0, 3.0),
    ];
    MeshData {
        material_name: None,
        vertices: vertices.into(),
        secondary_tex_coords: None,
        fabric: None,
        indices: vec![0, 1, 2, 0, 2, 3],
        texture_idx: Some(texture),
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

/// A wall by the engine's own material, or by a custom one.
fn picture(eng: &mut EngineState, wall: u64, material: Option<u32>) -> Vec<[f32; 4]> {
    // TAA from its start, so that every picture has the same jitter.
    eng.renderer.set_taa_enabled(false);
    eng.renderer.set_taa_enabled(true);
    // (the first frame may still build its pipelines)
    for _ in 0..2 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, 0.0, AWAY, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, FOV, 0.0);
        // Flat light alone, the same on the whole wall.
        r.set_ambient_light(255.0, 255.0, 255.0, 1.0);
        r.set_directional_light(0.0, 0.0, 1.0, 255.0, 255.0, 255.0, 0.0);
        match material {
            None => r.draw_model_cached(wall, [0.0; 3], 1.0, [1.0; 4]),
            Some(material) => {
                r.submit_material_draw(material, wall, 0, [0.0; 3], 1.0, [1.0; 4]);
            }
        }
        eng.end_frame();
    }
    let pixels = read(&eng.renderer, &eng.renderer.hdr_rt_texture);
    let (width, height) = eng.renderer.render_extent();
    assert_eq!(pixels.len(), (width * height) as usize);
    assert!(width < SIZE, "drawn below native");
    pixels
}

/// The standard deviation of green over its mean. The wall has to be there.
fn contrast(pixels: &[[f32; 4]]) -> f32 {
    let count = pixels.len() as f32;
    let mean = pixels.iter().map(|p| p[1]).sum::<f32>() / count;
    assert!(mean > 0.05, "no wall in the picture: mean {mean}");
    let variance = pixels.iter().map(|p| (p[1] - mean).powi(2)).sum::<f32>() / count;
    variance.sqrt() / mean
}

fn furthest(a: &[[f32; 4]], b: &[[f32; 4]]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .flat_map(|(p, q)| (0..3).map(move |c| (p[c] - q[c]).abs()))
        .fold(0.0, f32::max)
}

#[test]
fn a_finer_bias_keeps_the_stripes_of_built_in_and_custom_materials() {
    let Some(mut eng) = engine_with(SIZE, SIZE, gpu::Features::empty()) else {
        return;
    };
    let r = &mut eng.renderer;
    r.set_platform_upscaler(false);
    r.set_shadows_enabled(false);
    r.set_aerial_perspective_strength(0.0);
    r.set_render_scale(SCALE);
    let texels = stripes();
    let texture = r.register_texture(TEXELS, TEXELS, &texels);
    for (handle, level) in WALLS {
        assert!(r.cache_model_if_static(handle, &[wall(texture, level)]));
    }
    let array = r.create_texture_array_ex(&[(texels.as_slice(), TEXELS, TEXELS)], 1, 0);
    assert_ne!(array, 0);
    let mut custom = |sample: &str| {
        let material = r
            .compile_material(&SHADER.replace("SAMPLE", sample))
            .unwrap_or_else(|e| panic!("{sample}: {e:?}"));
        r.set_material_texture_array(material, 0, array);
        material
    };
    let biased =
        custom("textureSampleBias(albedo_array, albedo_array_samp, in.uv, 0, bloom_mip_bias())");
    let scaled =
        custom("textureSampleGrad(albedo_array, albedo_array_samp, in.uv, 0, dx * s, dy * s)");
    let plain = custom("textureSample(albedo_array, albedo_array_samp, in.uv, 0)");

    // Of each material: the contrast of the first wall at 0.
    let mut at_rest = Vec::new();
    for (name, material) in [
        ("built in", None),
        ("custom, bias", Some(biased)),
        ("custom, gradients", Some(scaled)),
    ] {
        let mut gain = 0.0f32;
        for (wall, level) in WALLS {
            // (for the first of them before the setter's first call)
            let before = picture(&mut eng, wall, material);
            assert!(eng.renderer.set_temporal_mip_bias(-1.0));
            let finer = picture(&mut eng, wall, material);
            // Refused: -1 stays.
            assert!(!eng.renderer.set_temporal_mip_bias(f64::NAN));
            let kept = picture(&mut eng, wall, material);
            assert!(eng.renderer.set_temporal_mip_bias(0.0));
            let after = picture(&mut eng, wall, material);

            let (rest, fine) = (contrast(&before), contrast(&finer));
            println!("{name}, level {level}: contrast {rest} at 0, {fine} at -1");
            assert!(
                furthest(&before, &after) < 2e-3,
                "{name}: 0 is not as before"
            );
            assert!(furthest(&finer, &kept) < 2e-3, "{name}: NaN changed it");
            if wall == WALLS[0].0 {
                at_rest.push(rest);
            }
            gain = gain.max(fine - rest);
        }
        assert!(gain > 0.2, "{name}: -1 brings {gain} of contrast");
    }

    // A material that does not ask stays as it was, without the render scale's part too, which the
    // one that asks has at 0.
    let wall = WALLS[0].0;
    let before = picture(&mut eng, wall, Some(plain));
    assert!(eng.renderer.set_temporal_mip_bias(-1.0));
    let after = picture(&mut eng, wall, Some(plain));
    let (unasked, asked) = (contrast(&before), at_rest[1]);
    println!("custom, without the function: contrast {unasked}");
    assert!(furthest(&before, &after) < 2e-3, "biased without asking");
    assert!(
        asked > 0.08 && unasked < 0.5 * asked,
        "{unasked} without, {asked} with the function"
    );
}
