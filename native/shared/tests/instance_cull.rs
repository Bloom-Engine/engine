//! #767: instanced draws placed by a per-draw origin (`submit_material_draw_instanced_at`), culled
//! one instance at a time on the GPU in the main view. White cubes on black.
//!
//! `BLOOM_TEST_PICTURES=<folder>` writes each measured picture there as a PNG.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D};

const SIZE: u32 = 160;
const CUBE: u64 = 0x767C_0001;
/// Where the material puts the buffer's instances: far from the world's origin, as a ring that
/// follows the camera is.
const ORIGIN: [f32; 3] = [400.0, 0.0, -250.0];

const SHADER: &str = r#"
#include "material_abi.wgsl"
struct CubeIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) color: vec4<f32>,
  @location(3) uv: vec2<f32>,
  @location(4) joints: vec4<f32>,
  @location(5) weights: vec4<f32>,
  @location(6) tangent: vec4<f32>,
  @location(7) instance_pos: vec3<f32>,
  @location(8) instance_rot_y: f32,
  @location(9) instance_scale: f32,
  @location(10) instance_tint: vec4<f32>,
};
@vertex
fn vs_main(in: CubeIn) -> @builtin(position) vec4<f32> {
  // the material's own origin, as a game's ring adds the camera's grid square
  let world = in.position * in.instance_scale + in.instance_pos + vec3<f32>(400.0, 0.0, -250.0);
  return view.view_proj * vec4<f32>(world, 1.0);
}
@fragment
fn fs_main() -> OpaqueOut {
  var out: OpaqueOut;
  out.hdr = vec4<f32>(1.0);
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
    r.set_shadows_enabled(false);
    Some(eng)
}

/// A cube of 1 m about its origin (counter-clockwise from outside).
fn cube() -> MeshData {
    let vertices: Vec<Vertex3D> = (0..8)
        .map(|i| Vertex3D {
            position: [0, 1, 2].map(|axis| if i >> axis & 1 == 1 { 0.5 } else { -0.5 }),
            normal: [0.0, 1.0, 0.0],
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
        indices: vec![
            0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5, 0, 1, 5, 0, 5, 4, 2, 6, 7, 2, 7, 3, 0, 2, 3, 0, 3,
            1, 4, 5, 7, 4, 7, 6,
        ],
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

/// 9 floats an instance, at scale 1.
fn instances(places: &[[f32; 3]]) -> Vec<f32> {
    places
        .iter()
        .flat_map(|&[x, y, z]| [x, y, z, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        .collect()
}

struct Scene {
    eng: EngineState,
    material: u32,
}

impl Scene {
    fn new() -> Option<Self> {
        let mut eng = engine()?;
        assert!(eng.renderer.cache_model_if_static(CUBE, &[cube()]));
        let material = eng
            .renderer
            .compile_material_instanced(SHADER)
            .expect("compiles");
        Some(Self { eng, material })
    }

    /// Two frames of `(buffer, count)` from `eye` (relative to `ORIGIN`) towards `ORIGIN`; the
    /// last one's picture, and the culled draw's instance count (None: not culled).
    fn frame(
        &mut self,
        name: &str,
        (buffer, count): (u32, u32),
        eye: [f32; 3],
        margin: f32,
    ) -> (Vec<u8>, Option<u32>) {
        let mut shot = None;
        for f in 0..2 {
            self.eng.begin_frame();
            let r = &mut self.eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 255.0);
            let [x, y, z] = [0, 1, 2].map(|k| ORIGIN[k] + eye[k]);
            let [tx, ty, tz] = ORIGIN;
            r.begin_mode_3d(x, y, z, tx, ty, tz, 0.0, 1.0, 0.0, 45.0, 0.0);
            r.submit_material_draw_instanced_at(
                self.material,
                CUBE,
                0,
                (buffer, count),
                ORIGIN,
                margin,
            );
            r.screenshot_requested = f == 1;
            if f == 1 {
                r.pending_screenshot_path = std::env::var("BLOOM_TEST_PICTURES")
                    .ok()
                    .map(|folder| format!("{folder}/instance_cull_{name}.png"));
            }
            self.eng.end_frame();
            shot = self.eng.renderer.screenshot_data.take().or(shot);
        }
        let counts = self.eng.renderer.instance_cull_counts();
        let (_, _, rgba) = shot.expect("a picture");
        (rgba, counts.first().map(|&(_, n)| n))
    }
}

/// Pixels whose green is lit (green is second in RGBA and BGRA alike).
fn lit(rgba: &[u8]) -> usize {
    rgba.chunks(4).filter(|p| p[1] > 128).count()
}

#[test]
fn a_ring_placed_by_its_origin_is_culled_where_it_is_drawn() {
    let Some(mut scene) = Scene::new() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    // 21 x 21 cubes 3 m apart about the buffer's own origin
    let places: Vec<[f32; 3]> = (0..21 * 21)
        .map(|i| {
            [
                (i % 21) as f32 * 3.0 - 30.0,
                0.0,
                (i / 21) as f32 * 3.0 - 30.0,
            ]
        })
        .collect();
    let count = places.len() as u32;
    let buffer = scene
        .eng
        .renderer
        .create_instance_buffer(&instances(&places), count);
    // low over the ring, looking along it: much of it behind or beside the camera
    let eye = [0.0, 4.0, 26.0];

    let (culled, kept) = scene.frame("culled", (buffer, count), eye, 0.5);
    scene.eng.renderer.set_instance_cull_enabled(false);
    let (whole, none) = scene.frame("whole", (buffer, count), eye, 0.5);
    scene.eng.renderer.set_instance_cull_enabled(true);

    let kept = kept.expect("the draw was culled");
    println!(
        "{kept} of {count} instances kept; lit pixels {} and {}",
        lit(&culled),
        lit(&whole)
    );
    assert_eq!(none, None, "switched off, nothing is culled");
    assert!(kept > 0 && kept < count, "{kept} of {count} kept");
    assert!(
        lit(&whole) > 500,
        "the ring is in view: {} pixels",
        lit(&whole)
    );
    // the same picture: instances in any order, so equal-depth ties may differ
    let differ = culled
        .chunks(4)
        .zip(whole.chunks(4))
        .filter(|(a, b)| a.iter().zip(b.iter()).any(|(x, y)| x.abs_diff(*y) > 16))
        .count();
    assert!(
        differ * 1000 <= (SIZE * SIZE) as usize,
        "{differ} pixels differ between the culled and the whole draw"
    );
}

#[test]
fn an_instance_across_the_near_plane_or_inside_the_margin_survives() {
    let Some(mut scene) = Scene::new() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    // The camera 10 m from the origin, looking at it; a square picture, so 22.5 degrees to each
    // side. A cube reaches 0.866 m from its centre.
    let eye = [0.0, 0.0, 10.0];
    let half = 22.5f32.to_radians();
    // 1.166 m (its reach + 0.3) outside the left plane, level with the origin
    let beside = -(10.0 * half.tan() + (0.866 + 0.3) / half.cos());
    let places = [
        // at the eye: across the near plane
        eye,
        // just outside the view: kept by a margin over 0.3, not by none
        [beside, 0.0, 0.0],
        // behind the camera
        [0.0, 0.0, 30.0],
    ];
    let buffer = scene
        .eng
        .renderer
        .create_instance_buffer(&instances(&places), 3);
    let (_, with_margin) = scene.frame("margin", (buffer, 3), eye, 0.5);
    let (_, without) = scene.frame("no_margin", (buffer, 3), eye, 0.0);
    assert_eq!(
        with_margin,
        Some(2),
        "across the near plane and inside the margin"
    );
    assert_eq!(without, Some(1), "across the near plane only");
}
