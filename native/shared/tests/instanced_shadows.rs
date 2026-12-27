//! Instanced custom materials in the sun's shadow (`set_material_casts_shadow`). The ground shows
//! `sample_sun_shadow_n` in red and blue and full green; the casters are white. A pixel with green
//! and little red and blue is ground in shadow, whichever order a backend's picture has (RGBA or
//! BGRA: green is second in both).
//!
//! `BLOOM_TEST_PICTURES=<folder>` writes each measured picture there as a PNG.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D};

const SIZE: u32 = 192;
const GROUND: u64 = 0x1A5D_0001;
const CUBE: u64 = 0x1A5D_0002;
/// The cube `ASIDE_BY` metres along z from its pivot.
const ASIDE: u64 = 0x1A5D_0003;
const ASIDE_BY: f32 = -40.0;

const GROUND_SHADER: &str = r#"
#include "material_abi.wgsl"
#include "common/shadows.wgsl"
#include "common/grass_ground.wgsl"
struct VsOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) world: vec3<f32>,
};
@vertex
fn vs_main(in: VertexInput) -> VsOut {
  var out: VsOut;
  out.world = (draw.model * vec4<f32>(in.position, 1.0)).xyz;
  out.clip = view.view_proj * vec4<f32>(out.world, 1.0);
  return out;
}
@fragment
fn fs_main(in: VsOut) -> OpaqueOut {
  // no grass: the helper must leave the shadow as it is
  let lit = sample_sun_shadow_n(in.world, vec3<f32>(0.0, 1.0, 0.0))
          * grass_ground_sun(0.0, in.world, 1.0) * grass_ground_sky(0.0);
  var out: OpaqueOut;
  out.hdr = vec4<f32>(lit, 1.0, lit, 1.0);
  out.material = vec2<f32>(0.0, 1.0);
  out.velocity = vec2<f32>(0.0, 0.0);
  out.albedo = vec4<f32>(1.0);
  return out;
}
"#;

/// Moves a metre along x for each unit of wind. `CUT` is what the fragment shaders do first.
const CASTER_SHADER: &str = r#"
#include "material_abi.wgsl"
struct CasterIn {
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
struct VsOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) local: vec3<f32>,
};
@vertex
fn vs_main(in: CasterIn) -> VsOut {
  var out: VsOut;
  var world = in.position * in.instance_scale + in.instance_pos;
  world.x = world.x + frame.wind.z;
  out.clip = view.view_proj * vec4<f32>(world, 1.0);
  out.local = in.position;
  return out;
}
@fragment
fn fs_main(in: VsOut) -> OpaqueOut {
  CUT
  var out: OpaqueOut;
  out.hdr = vec4<f32>(1.0);
  out.material = vec2<f32>(0.0, 1.0);
  out.velocity = vec2<f32>(0.0, 0.0);
  out.albedo = vec4<f32>(1.0);
  return out;
}
SHADOW
"#;

fn caster_shader(cut: &str, shadow: &str) -> String {
    CASTER_SHADER.replace("CUT", cut).replace("SHADOW", shadow)
}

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

fn mesh(corners: &[[f32; 3]], indices: Vec<u32>) -> MeshData {
    let vertices: Vec<Vertex3D> = corners
        .iter()
        .map(|&position| Vertex3D {
            position,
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
        indices,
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

/// 8 m of ground, and a cube of 1 m (counter-clockwise from outside), about its pivot and aside.
fn load_meshes(r: &mut Renderer) {
    let ground = mesh(
        &[
            [-4.0, 0.0, -4.0],
            [-4.0, 0.0, 4.0],
            [4.0, 0.0, 4.0],
            [4.0, 0.0, -4.0],
        ],
        vec![0, 1, 2, 0, 2, 3],
    );
    let corners: Vec<[f32; 3]> = (0..8)
        .map(|i| [0, 1, 2].map(|axis| if i >> axis & 1 == 1 { 0.5 } else { -0.5 }))
        .collect();
    let aside: Vec<[f32; 3]> = corners
        .iter()
        .map(|&[x, y, z]| [x, y, z + ASIDE_BY])
        .collect();
    let faces = vec![
        0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5, 0, 1, 5, 0, 5, 4, 2, 6, 7, 2, 7, 3, 0, 2, 3, 0, 3, 1,
        4, 5, 7, 4, 7, 6,
    ];
    let aside = mesh(&aside, faces.clone());
    let cube = mesh(&corners, faces);
    assert!(r.cache_model_if_static(GROUND, &[ground]));
    assert!(r.cache_model_if_static(CUBE, &[cube]));
    assert!(r.cache_model_if_static(ASIDE, &[aside]));
}

/// 9 floats an instance.
fn instances(places: &[[f32; 4]]) -> Vec<f32> {
    places
        .iter()
        .flat_map(|&[x, y, z, scale]| [x, y, z, 0.0, scale, 1.0, 1.0, 1.0, 1.0])
        .collect()
}

struct Scene {
    eng: EngineState,
    ground: u32,
}

impl Scene {
    fn new() -> Option<Self> {
        let mut eng = engine()?;
        load_meshes(&mut eng.renderer);
        let ground = eng
            .renderer
            .compile_material(GROUND_SHADER)
            .expect("compiles");
        Some(Self { eng, ground })
    }

    fn caster(&mut self, source: &str) -> u32 {
        let r = &mut self.eng.renderer;
        r.compile_material_instanced(source).expect("compiles")
    }

    /// A few frames, the last one's ground in shadow: how many pixels, and their mean x.
    fn shadow(
        &mut self,
        name: &str,
        (material, buffer, count): (u32, u32, u32),
        wind: f32,
    ) -> (usize, f32) {
        self.shadow_of(name, wind, |r| {
            r.submit_material_draw_instanced(material, CUBE, 0, buffer, count);
        })
    }

    /// As `shadow`, of what `draw` submits.
    fn shadow_of(&mut self, name: &str, wind: f32, draw: impl Fn(&mut Renderer)) -> (usize, f32) {
        let mut shot = None;
        for f in 0..6 {
            self.eng.begin_frame();
            let r = &mut self.eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 255.0);
            r.set_wind(1.0, 0.0, wind, 1.0);
            r.begin_mode_3d(0.0, 8.0, 4.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
            r.set_directional_light(0.7, 0.7, 0.1, 255.0, 255.0, 255.0, 1.0);
            r.submit_material_draw(self.ground, GROUND, 0, [0.0; 3], 1.0, [1.0; 4]);
            draw(r);
            r.screenshot_requested = f == 5;
            if f == 5 {
                r.pending_screenshot_path = std::env::var("BLOOM_TEST_PICTURES")
                    .ok()
                    .map(|folder| format!("{folder}/instanced_shadows_{name}.png"));
            }
            self.eng.end_frame();
            shot = self.eng.renderer.screenshot_data.take().or(shot);
        }
        let (_, _, rgba) = shot.expect("a picture");
        let dark: Vec<u32> = (0..SIZE * SIZE)
            .filter(|i| {
                let p = &rgba[(i * 4) as usize..];
                p[1] > 128 && p[0] < 64 && p[2] < 64
            })
            .map(|i| i % SIZE)
            .collect();
        let mean = dark.iter().sum::<u32>() as f32 / dark.len().max(1) as f32;
        (dark.len(), mean)
    }
}

#[test]
fn an_instanced_material_casts_when_asked() {
    let Some(mut scene) = Scene::new() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let material = scene.caster(&caster_shader("", ""));
    let buffer = scene
        .eng
        .renderer
        .create_instance_buffer(&instances(&[[0.0, 1.0, 0.0, 1.0]]), 1);
    let (before, _) = scene.shadow("not_asked", (material, buffer, 1), 0.0);
    assert_eq!(before, 0, "nothing casts unless asked");

    let r = &mut scene.eng.renderer;
    assert!(r.set_material_casts_shadow(material, 3, 1.0, false));
    let (still, still_x) = scene.shadow("asked", (material, buffer, 1), 0.0);
    println!("shadow of one cube: {still} pixels around x {still_x:.1}");
    assert!(still > 300, "the cube casts: {still} pixels");
    assert!(still_x < SIZE as f32 / 2.0, "away from the sun");

    // The camera stands still: cached depth is not drawn again.
    let (drawn, _) = scene.eng.renderer.material_shadow_triangles();
    scene.shadow("again", (material, buffer, 1), 0.0);
    let (again, moving) = scene.eng.renderer.material_shadow_triangles();
    assert_eq!((again, moving), (drawn, 0), "cached casters drawn again");

    // In the wind (a metre to the right): at rest unless it moves.
    let (_, rest_x) = scene.shadow("wind_at_rest", (material, buffer, 1), 1.0);
    let r = &mut scene.eng.renderer;
    assert!(r.set_material_casts_shadow(material, 3, 1.0, true));
    let (_, blown_x) = scene.shadow("wind_moving", (material, buffer, 1), 1.0);
    println!("in the wind: at rest x {rest_x:.1}, moving x {blown_x:.1}");
    assert!(blown_x > still_x + 8.0, "the shadow goes with the cube");

    let r = &mut scene.eng.renderer;
    assert!(r.set_material_casts_shadow(material, 0, 1.0, true));
    let (after, _) = scene.shadow("off_again", (material, buffer, 1), 0.0);
    assert_eq!(after, 0, "switched off again");
}

/// The camera is about 8 m from the origin, and 37 m from the pivot of the cube that lies aside.
#[test]
fn a_ranged_draw_casts_inside_its_range() {
    let Some(mut scene) = Scene::new() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let material = scene.caster(&caster_shader("", ""));
    let r = &mut scene.eng.renderer;
    assert!(r.set_material_casts_shadow(material, 3, 1.0, false));
    let here = r.create_instance_buffer(&instances(&[[0.0, 1.0, 0.0, 1.0]]), 1);
    let aside = r.create_instance_buffer(&instances(&[[0.0, 1.0, -ASIDE_BY, 1.0]]), 1);
    let mut shadow = |name, mesh, buffer, range| {
        let (pixels, _) = scene.shadow_of(name, 0.0, |r| {
            let one = (buffer, 1, 1.0);
            r.submit_material_draw_instanced_range(material, mesh, 0, one, range, [0.0; 3], 0.0);
        });
        println!("{name}: {pixels} pixels in shadow");
        pixels
    };
    assert!(shadow("in_range", CUBE, here, [0.0, 20.0]) > 300);
    assert_eq!(shadow("out_of_range", CUBE, here, [100.0, 200.0]), 0);
    // the pivot is far outside the cascade that holds the cube
    assert!(shadow("pivot_aside", ASIDE, aside, [30.0, 45.0]) > 300);
}

#[test]
fn a_cut_out_casts_what_it_leaves() {
    let Some(mut scene) = Scene::new() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let buffer = scene
        .eng
        .renderer
        .create_instance_buffer(&instances(&[[0.0, 1.0, 0.0, 1.0]]), 1);
    let cut = "if (in.local.z > 0.0) { discard; }";
    let own = format!("@fragment fn fs_shadow(in: VsOut) {{ {cut} }}");
    let mut pixels = Vec::new();
    for (name, cut, shadow) in [
        ("whole", "", ""),
        ("cut_fs_main", cut, ""),
        ("cut_fs_shadow", cut, own.as_str()),
    ] {
        let material = scene.caster(&caster_shader(cut, shadow));
        let r = &mut scene.eng.renderer;
        assert!(r.set_material_casts_shadow(material, 3, 1.0, false));
        pixels.push(scene.shadow(name, (material, buffer, 1), 0.0).0);
    }
    println!("whole, cut by fs_main, cut by fs_shadow: {pixels:?}");
    assert!(pixels[1] * 10 < pixels[0] * 7 && pixels[1] * 10 > pixels[0] * 3);
    assert_eq!(pixels[1], pixels[2], "both entry points cut the same");
}

#[test]
fn a_share_of_the_instances_casts() {
    let Some(mut scene) = Scene::new() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let material = scene.caster(&caster_shader("", ""));
    let places: Vec<[f32; 4]> = (0..400)
        .map(|i| {
            let (x, z) = ((i % 20) as f32, (i / 20) as f32);
            [x * 0.3 - 2.85, 0.3, z * 0.3 - 2.85, 0.1]
        })
        .collect();
    let buffer = scene.eng.renderer.create_instance_buffer_lod(
        &instances(&places),
        400,
        [100.0, 200.0, 0.1, 0.15, 0.0],
    );
    let mut pixels = Vec::new();
    for share in [1.0, 0.25] {
        let r = &mut scene.eng.renderer;
        assert!(r.set_material_casts_shadow(material, 3, share, false));
        pixels.push(
            scene
                .shadow(&format!("share_{share}"), (material, buffer, 400), 0.0)
                .0,
        );
    }
    println!("all, a quarter: {pixels:?}");
    assert!(pixels[0] > 400);
    assert!(pixels[1] * 10 < pixels[0] * 5 && pixels[1] * 10 > pixels[0]);
}

#[test]
fn what_cannot_cast_says_so() {
    let Some(mut scene) = Scene::new() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let ground = scene.ground;
    let r = &mut scene.eng.renderer;
    assert!(!r.set_material_casts_shadow(ground, 3, 1.0, false));
    assert!(!r.set_material_casts_shadow(0, 3, 1.0, false));
    assert!(!r.set_material_casts_shadow(999, 3, 1.0, false));
}
