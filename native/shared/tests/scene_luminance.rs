//! #819: the scene-luminance meter (`Renderer::scene_luminance`), read back without a wait.
//!
//! A material covers the whole picture with a luminance it computes from the pixel, so the
//! metered values are known: a flat field, and a gradient over 12 stops with a few bright spikes.
//! The meter samples a 64×64 grid; at 256 pixels a side its samples fall on pixel centres
//! 4g + 2, so the expected percentiles are computed from the same pixels on the CPU.
//! The scene compose pass caps the composite source at a luminance of 50
//! (`SCENE_COMPOSE_SHADER_WGSL`), so the metered values stay below that cap.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D};

const SIZE: u32 = 256;
const QUAD: u64 = 0x819C_0001;

/// A material whose HDR output is `LUMINANCE(x, y)` (grey), in pixel coordinates; the quad's
/// vertices are placed straight in clip space, so it covers the picture.
fn shader(luminance: &str) -> String {
    format!(
        r#"
#include "material_abi.wgsl"
struct VsOut {{
  @builtin(position) clip: vec4<f32>,
}};
@vertex
fn vs_main(in: VertexInput) -> VsOut {{
  var out: VsOut;
  out.clip = vec4<f32>(in.position.xy, 0.5, 1.0);
  return out;
}}
fn luminance(x: f32, y: f32) -> f32 {{
  return {luminance};
}}
@fragment
fn fs_main(v: VsOut) -> OpaqueOut {{
  var out: OpaqueOut;
  let l = luminance(floor(v.clip.x), floor(v.clip.y));
  out.hdr = vec4<f32>(l, l, l, 1.0);
  out.material = vec2<f32>(0.0, 1.0);
  out.velocity = vec2<f32>(0.0, 0.0);
  out.albedo = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  return out;
}}
"#
    )
}

/// The gradient: 2^-7 at the left edge to 2^5 at the right, with 40 on the 16 sample pixels
/// where x and y are both 2 modulo 64. All of it is under the compose pass's cap of 50: a
/// brighter pixel reaches the composite source, and so the meter, as 50.
const GRADIENT: &str = "select(exp2(-7.0 + 12.0 * x / 256.0), 40.0, \
     u32(x) % 64u == 2u && u32(y) % 64u == 2u)";

fn gradient_at(x: u32, y: u32) -> f64 {
    if x % 64 == 2 && y % 64 == 2 {
        40.0
    } else {
        (-7.0 + 12.0 * x as f64 / 256.0).exp2()
    }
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
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, SIZE, SIZE));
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

/// Two triangles over -1..1 in x and y.
fn quad() -> MeshData {
    let vertices: Vec<Vertex3D> = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
        .iter()
        .map(|&[x, y]| Vertex3D {
            position: [x, y, 0.0],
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

struct Scene {
    eng: EngineState,
    material: u32,
}

impl Scene {
    fn new(luminance: &str) -> Option<Self> {
        let mut eng = engine()?;
        assert!(eng.renderer.cache_model_if_static(QUAD, &[quad()]));
        let material = eng
            .renderer
            .compile_material(&shader(luminance))
            .expect("compiles");
        Some(Self { eng, material })
    }

    fn frame(&mut self) {
        self.eng.begin_frame();
        let r = &mut self.eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
        r.submit_material_draw(self.material, QUAD, 0, [0.0; 3], 1.0, [1.0; 4]);
        self.eng.end_frame();
    }

    /// Asks every frame until a reading comes back (the first ask starts the meter), then a few
    /// frames more so it is of this scene's settled picture; each percentile of `percentiles`.
    fn read(&mut self, percentiles: &[f64]) -> Vec<f64> {
        let mut frames = 0;
        while self.eng.renderer.scene_luminance(50.0).is_none() {
            assert!(frames < 60, "no reading after {frames} frames");
            self.frame();
            frames += 1;
        }
        for _ in 0..4 {
            self.frame();
            self.eng.renderer.scene_luminance(50.0);
        }
        println!(
            "first reading after {frames} frames; age {:?}",
            self.eng.renderer.scene_luminance_age()
        );
        percentiles
            .iter()
            .map(|&p| self.eng.renderer.scene_luminance(p).expect("a reading"))
            .collect()
    }
}

fn near(got: f64, want: f64, ratio: f64) -> bool {
    got > 0.0 && (got / want).max(want / got) <= ratio
}

#[test]
fn a_flat_scene_reads_its_luminance() {
    let Some(mut scene) = Scene::new("3.0") else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let got = scene.read(&[0.0, 10.0, 50.0, 90.0, 100.0]);
    println!("flat 3.0: {got:?}");
    for l in got {
        assert!(near(l, 3.0, 1.02), "read {l} for 3.0");
    }
}

#[test]
fn percentiles_match_the_cpu_within_a_bin_and_keep_their_order() {
    let Some(mut scene) = Scene::new(GRADIENT) else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let mut samples: Vec<f64> = (0..64 * 64)
        .map(|n| gradient_at(4 * (n % 64) + 2, 4 * (n / 64) + 2))
        .collect();
    samples.sort_by(f64::total_cmp);
    let percentiles = [1.0, 10.0, 25.0, 50.0, 75.0, 90.0, 99.0, 99.9];
    let got = scene.read(&percentiles);
    let mut below = 0.0;
    for (&p, &l) in percentiles.iter().zip(&got) {
        let rank = ((p / 100.0 * samples.len() as f64) as usize).min(samples.len() - 1);
        let want = samples[rank];
        println!("p{p}: {l} (cpu {want})");
        // a bin is a quarter stop
        assert!(near(l, want, 2f64.powf(0.25)), "p{p}: {l}, cpu {want}");
        assert!(l > below, "p{p} is not above the percentile below it");
        below = l;
    }
}

#[test]
fn the_meter_reads_the_same_with_auto_exposure_on_or_off() {
    let Some(mut scene) = Scene::new("0.5") else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let off = scene.read(&[50.0])[0];
    scene.eng.renderer.set_auto_exposure(true);
    let on = scene.read(&[50.0])[0];
    println!("auto-exposure off {off}, on {on}");
    assert!(near(off, 0.5, 1.02), "off: {off}");
    assert!(near(on, 0.5, 1.02), "on: {on}");
}

#[test]
fn the_meter_runs_only_while_asked() {
    let Some(mut scene) = Scene::new("1.0") else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    for _ in 0..3 {
        scene.frame();
    }
    assert_eq!(
        scene.eng.renderer.scene_luminance_age(),
        None,
        "never asked: nothing metered"
    );
    scene.read(&[50.0]);
    // asked no more: it meters on for 120 frames, then stops and its reading ages
    for _ in 0..300 {
        scene.frame();
    }
    let age = scene.eng.renderer.scene_luminance_age().expect("kept");
    assert!(
        age >= 150,
        "still metering: the reading is {age} frames old"
    );
}
