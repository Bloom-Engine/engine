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
/// The cube `ASIDE_BY` metres along x from its pivot.
const ASIDE: u64 = 0x767C_0002;
const ASIDE_BY: f32 = -40.0;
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

/// A floor that shows its planar probe in green.
const MIRROR: &str = r#"
#include "material_abi.wgsl"
@vertex
fn vs_main(in: VertexInput) -> @builtin(position) vec4<f32> {
  return view.view_proj * draw.model * vec4<f32>(in.position, 1.0);
}
@fragment
fn fs_main(@builtin(position) at: vec4<f32>) -> OpaqueOut {
  let seen = textureSampleLevel(planar_reflection_tex, planar_reflection_samp,
                                at.xy / frame.render_resolution, 0.0).g;
  var out: OpaqueOut;
  out.hdr = vec4<f32>(0.0, seen, 0.0, 1.0);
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
        instances: (u32, u32),
        eye: [f32; 3],
        margin: f32,
    ) -> (Vec<u8>, Option<u32>) {
        let (rgba, counts) = self.shoot(name, eye, |r, material| {
            r.submit_material_draw_instanced_at(material, CUBE, 0, instances, ORIGIN, margin);
        });
        (rgba, counts.first().copied())
    }

    /// As `frame`, for a draw of each of `ranges`: the picture and each draw's instance count.
    fn ranges(
        &mut self,
        name: &str,
        (buffer, count, keep): (u32, u32, f32),
        eye: [f32; 3],
        ranges: &[[f32; 2]],
    ) -> (Vec<u8>, Vec<u32>) {
        self.shoot(name, eye, |r, material| {
            for &range in ranges {
                let instances = (buffer, count, keep);
                r.submit_material_draw_instanced_range(
                    material, CUBE, 0, instances, range, ORIGIN, 0.0,
                );
            }
        })
    }

    /// Two frames of what `draw` submits: the last one's picture, and the instance count of each
    /// draw the GPU culled.
    fn shoot(
        &mut self,
        name: &str,
        eye: [f32; 3],
        draw: impl Fn(&mut Renderer, u32),
    ) -> (Vec<u8>, Vec<u32>) {
        let mut shot = None;
        for f in 0..2 {
            self.eng.begin_frame();
            let r = &mut self.eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 255.0);
            let [x, y, z] = [0, 1, 2].map(|k| ORIGIN[k] + eye[k]);
            let [tx, ty, tz] = ORIGIN;
            r.begin_mode_3d(x, y, z, tx, ty, tz, 0.0, 1.0, 0.0, 45.0, 0.0);
            draw(r, self.material);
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
        (rgba, counts.into_iter().map(|(_, n)| n).collect())
    }
}

/// Pixels whose green is lit (green is second in RGBA and BGRA alike).
fn lit(rgba: &[u8]) -> usize {
    rgba.chunks(4).filter(|p| p[1] > 128).count()
}

/// Pixels that differ visibly.
fn differing(a: &[u8], b: &[u8]) -> usize {
    a.chunks(4)
        .zip(b.chunks(4))
        .filter(|(a, b)| a.iter().zip(b.iter()).any(|(x, y)| x.abs_diff(*y) > 16))
        .count()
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
    let differ = differing(&culled, &whole);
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

/// 48 x 48 cubes 1.7 m apart about the buffer's own origin: enough to be tiled.
fn town() -> Vec<[f32; 3]> {
    (0..48 * 48)
        .map(|i| {
            let (x, z) = ((i % 48) as f32, (i / 48) as f32);
            [x * 1.7 - 40.0, 0.0, z * 1.7 - 40.0]
        })
        .collect()
}

/// How many of `places` are at `near <= d < far` from `eye`, both relative to `ORIGIN`, as the
/// shader adds them up. None of them may be so close to a border that rounding decides.
fn within(places: &[[f32; 3]], eye: [f32; 3], [near, far]: [f32; 2]) -> u32 {
    let mut n = 0;
    for p in places {
        let d = (0..3)
            .map(|k| ((p[k] + ORIGIN[k]) - (eye[k] + ORIGIN[k])).powi(2))
            .sum::<f32>()
            .sqrt();
        for border in [near, far] {
            assert!(
                border == 0.0 || (d - border).abs() > 1e-4,
                "{p:?} is on the border at {border}"
            );
        }
        n += u32::from(d >= near && d < far);
    }
    n
}

#[test]
fn touching_ranges_draw_every_instance_once_and_only_their_own() {
    let Some(mut scene) = Scene::new() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let places = town();
    let count = places.len() as u32;
    let r = &mut scene.eng.renderer;
    let buffer = r.create_instance_buffer(&instances(&places), count);
    let all = (buffer, count, 1.0);
    let eye = [0.3, 4.0, 26.0];
    let levels = [[0.0, 8.0], [8.0, 45.0], [45.0, f32::INFINITY]];

    // without the frustum the counts are the ranges' alone
    scene.eng.renderer.set_instance_cull_enabled(false);
    let (_, counts) = scene.ranges("levels", all, eye, &levels);
    let expected: Vec<u32> = levels.map(|range| within(&places, eye, range)).to_vec();
    assert!(expected.iter().all(|&n| n > 0), "{expected:?}");
    assert_eq!(counts, expected);
    assert_eq!(counts.iter().sum::<u32>(), count, "the full set, each once");
    // out of every instance's reach, the wrong way round, and a part of the buffer
    let (_, none) = scene.ranges("none", all, eye, &[[500.0, 600.0], [8.0, 8.0]]);
    assert_eq!(none, [0, 0]);
    let part = (buffer, 700, 1.0);
    let (_, some) = scene.ranges("part", part, eye, &[[0.0, f32::INFINITY]]);
    assert_eq!(some, [700]);
    scene.eng.renderer.set_instance_cull_enabled(true);

    // with it, the touching ranges together keep what a draw without a range keeps
    let (whole, kept) = scene.frame("no_range", (buffer, count), eye, 0.0);
    let kept = kept.expect("the draw was culled");
    let (split, counts) = scene.ranges("split", all, eye, &levels);
    assert!(kept < count, "{kept} of {count} in view");
    assert_eq!(counts.iter().sum::<u32>(), kept);
    // and the same picture
    let differ = differing(&whole, &split);
    assert!(lit(&whole) > 500, "{} pixels lit", lit(&whole));
    assert!(
        differ * 1000 <= (SIZE * SIZE) as usize,
        "{differ} pixels differ between one draw and its three ranges"
    );
    // one level alone is not that picture
    let (near, _) = scene.ranges("near", all, eye, &levels[..1]);
    assert!(lit(&near) < lit(&whole));

    // a draw without a range beside ranged ones: its count and its picture as before them
    let (beside, counts) = scene.shoot("beside", eye, |r, material| {
        let none = [500.0, 600.0];
        r.submit_material_draw_instanced_range(material, CUBE, 0, all, none, ORIGIN, 0.0);
        r.submit_material_draw_instanced_at(material, CUBE, 0, (buffer, count), ORIGIN, 0.0);
    });
    assert_eq!(counts, [0, kept]);
    assert!(differing(&whole, &beside) * 1000 <= (SIZE * SIZE) as usize);
}

/// The probe measures the range from its mirrored camera, which is farther from what stands on the
/// mirror than the camera is, and leaves out by the mesh's own bounds what its view does not hold.
#[test]
fn a_planar_probe_reflects_what_is_in_the_range() {
    let Some(mut scene) = Scene::new() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let r = &mut scene.eng.renderer;
    let mut aside = cube();
    let mut vertices = aside.vertices.to_vertices();
    vertices.iter_mut().for_each(|v| v.position[0] += ASIDE_BY);
    aside.vertices = vertices.into();
    assert!(r.cache_model_if_static(ASIDE, &[aside]));
    let mirror = r.compile_material(MIRROR).expect("the mirror");
    let probe = r.create_planar_reflection(0.0, [0.0, 1.0, 0.0], SIZE);
    r.set_material_reflection_probe(mirror, probe);
    let here = r.create_instance_buffer(&instances(&[[0.0, 1.5, 0.0]]), 1);
    let beside = r.create_instance_buffer(&instances(&[[-ASIDE_BY, 1.5, 0.0]]), 1);
    // 9.1 m from the cube, its mirror image 10.1 m
    let eye = [0.0, 3.0, 9.0];
    let mut reflected = |name, mesh, buffer, range| {
        let (rgba, _) = scene.shoot(name, eye, |r, material| {
            let floor = [ORIGIN[0], ORIGIN[1] - 8.0, ORIGIN[2]];
            r.submit_material_draw(mirror, CUBE, 0, floor, 16.0, [1.0; 4]);
            let one = (buffer, 1, 1.0);
            r.submit_material_draw_instanced_range(material, mesh, 0, one, range, ORIGIN, 0.0);
        });
        // (green is second in RGBA and BGRA alike; the cube itself is white)
        let green = |p: &&[u8]| p[1] > 128 && p[0] < 64 && p[2] < 64;
        let pixels = rgba.chunks(4).filter(green).count();
        println!("{name}: {pixels} pixels of the reflection");
        pixels
    };
    assert!(reflected("probe_in", CUBE, here, [0.0, 20.0]) > 50);
    assert_eq!(reflected("probe_out", CUBE, here, [100.0, 200.0]), 0);
    // between the two distances: the reflection alone
    assert!(reflected("probe_only", CUBE, here, [9.6, 20.0]) > 50);
    // the pivot is far outside the probe's view
    assert!(reflected("probe_aside", ASIDE, beside, [30.0, 60.0]) > 50);
}

#[test]
fn a_range_is_thinned_as_its_buffer_is() {
    let Some(mut scene) = Scene::new() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let places = town();
    let count = places.len() as u32;
    let r = &mut scene.eng.renderer;
    // whole up to 12 m, a quarter left from 24 m on
    let lod = [12.0, 24.0, 0.25, 0.05, 0.0];
    let buffer = r.create_instance_buffer_lod(&instances(&places), count, lod);
    r.set_instance_cull_enabled(false);
    let eye = [0.3, 4.0, 26.0];
    let ranges = [[0.0, 12.0], [24.0, f32::INFINITY]];
    let [near, far] = ranges.map(|range| within(&places, eye, range));

    let (_, counts) = scene.ranges("thinned", (buffer, count, 1.0), eye, &ranges);
    assert_eq!(counts[0], near, "nothing is thinned near by");
    // (every tile rounds its own quarter up)
    let share = counts[1] as f32 / far as f32;
    assert!((0.22..0.30).contains(&share), "{share} of the far ones");

    // half of every tile, and of the far ones still the thinning's quarter
    let (_, kept) = scene.ranges("kept", (buffer, count, 0.5), eye, &ranges);
    let share = kept[0] as f32 / near as f32;
    assert!((0.35..0.65).contains(&share), "{share} of the near ones");
    assert_eq!(kept[1], counts[1]);
}

#[test]
fn an_instance_file_makes_the_buffer_its_floats_would() {
    let Some(mut scene) = Scene::new() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let places = town();
    let count = places.len() as u32;
    let mut file = b"BINS".to_vec();
    file.extend(1u32.to_le_bytes());
    file.extend(count.to_le_bytes());
    file.extend(instances(&places).iter().flat_map(|v| v.to_le_bytes()));
    let none = [0.0, 0.0, 1.0, 0.0, 0.0];
    let r = &mut scene.eng.renderer;
    let by_hand = r.create_instance_buffer(&instances(&places), count);
    let loaded = r.load_instance_buffer("town.bins", &file, none);
    assert!(loaded != 0);
    assert_eq!(r.instance_buffer_count(loaded), count);
    assert!(r.instance_buffer_lod(loaded).is_none());
    let thinned = r.load_instance_buffer("town.bins", &file, [10.0, 40.0, 0.25, 0.1, 0.0]);
    assert!(r.instance_buffer_lod(thinned).is_some());
    // refused, not a panic
    assert_eq!(r.load_instance_buffer("short.bins", &file[..500], none), 0);
    assert_eq!(r.load_instance_buffer("empty.bins", &[], none), 0);
    r.destroy_instance_buffer(thinned);
    assert_eq!(r.instance_buffer_count(thinned), 0);
    assert_eq!(r.instance_buffer_count(0), 0);

    let eye = [0.3, 4.0, 26.0];
    let (a, kept) = scene.frame("by_hand", (by_hand, count), eye, 0.0);
    let (b, same) = scene.frame("loaded", (loaded, count), eye, 0.0);
    assert_eq!(kept, same);
    assert!(differing(&a, &b) * 1000 <= (SIZE * SIZE) as usize);
}
