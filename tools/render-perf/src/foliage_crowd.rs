//! `foliage-crowd`: an open field of grass that reads the impulse field, pressed by splats
//! every frame, a walking crowd of skinned figures, the sun's cascades and four shadowed
//! lamps, with SSGI on. No foliage interactor and no bent model: a game that only presses
//! grass should pay nothing for those.
use bloom_shared::engine::EngineState;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D, RAY_PROXY_MATERIAL};

/// Grass rings (one material each), patches per ring side and blades per patch.
const RINGS: usize = 4;
const PATCH_SIDE: u32 = 120;
const BLADES_PER_PATCH: u32 = 24;
const PATCH_SPACING: f32 = 0.5;
const FIGURES: u32 = 160;
const SPLATS: u32 = 40;
const LAMPS: u32 = 4;
const BLADE_MESH: u64 = 0x7EF0_0101;
const HOUSE_MESH: u64 = 0x7EF0_0102;
/// Houses a side of the street grid round the field: still shadow casters.
const HOUSES_SIDE: u32 = 12;
/// Vertices a side of a house's dome.
const HOUSE_GRID: u32 = 128;
const FIGURE_MODEL: &str = "examples/test-gltf-watch/assets/Fox.glb";

const BLADE_SHADER: &str = r#"// bloom: reads_impulse
#include "material_abi.wgsl"
struct InstancedVertexInput {
  @location(0)  position:       vec3<f32>,
  @location(1)  normal:         vec3<f32>,
  @location(2)  color:          vec4<f32>,
  @location(3)  uv:             vec2<f32>,
  @location(4)  joints:         vec4<f32>,
  @location(5)  weights:        vec4<f32>,
  @location(6)  tangent:        vec4<f32>,
  @location(7)  instance_pos:   vec3<f32>,
  @location(8)  instance_rot_y: f32,
  @location(9)  instance_scale: f32,
  @location(10) instance_tint:  vec4<f32>,
};
struct VsOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) normal: vec3<f32>,
  @location(1) tint:   vec3<f32>,
  @location(2) curr:   vec4<f32>,
  @location(3) prev:   vec4<f32>,
  @location(4) h:      f32,
};
@vertex
fn vs_main(in: InstancedVertexInput) -> VsOut {
  let c = cos(in.instance_rot_y);
  let s = sin(in.instance_rot_y);
  let local = in.position * in.instance_scale;
  let base = in.instance_pos + vec3<f32>(c * local.x + s * local.z, local.y, -s * local.x + c * local.z);
  let h = clamp(in.position.y / 0.6, 0.0, 1.0);
  let lean = h * h;
  let push = impulse_push(base.xz);
  let down = impulse_at(base.xz);
  let prev_down = impulse_prev_at(base.xz);
  let world = base + lean * vec3<f32>(0.35 * push.x, -0.45 * down, 0.35 * push.y);
  let prev_world = base + lean * vec3<f32>(0.35 * push.x, -0.45 * prev_down, 0.35 * push.y);
  var out: VsOut;
  out.clip = view.view_proj * vec4<f32>(world, 1.0);
  out.curr = out.clip;
  out.prev = view.prev_view_proj * vec4<f32>(prev_world, 1.0);
  out.normal = normalize(vec3<f32>(-s, 0.3, c));
  out.tint = in.instance_tint.rgb;
  out.h = h;
  return out;
}
@fragment
fn fs_main(in: VsOut) -> OpaqueOut {
  let albedo = in.tint * mix(0.45, 1.0, in.h);
  let lit = albedo * (0.25 + 0.75 * max(dot(normalize(in.normal), normalize(vec3<f32>(0.4, 1.0, 0.3))), 0.0));
  let velocity = in.curr.xy / in.curr.w - in.prev.xy / in.prev.w;
  return OpaqueOut(vec4<f32>(lit, 1.0), vec2<f32>(0.0, 0.85), velocity * 0.5, vec4<f32>(albedo, 1.0));
}
"#;

/// The height fog: `start` is d0 and the ramp in metres (`setFogStart`; 0, 0 is fog from
/// the camera), `falloff` the density's fall per metre of height.
#[derive(Clone, Copy, Debug)]
pub struct Fog {
    pub start: [f32; 2],
    pub falloff: f32,
}

impl Default for Fog {
    fn default() -> Self {
        Self {
            start: [0.0; 2],
            falloff: 0.05,
        }
    }
}

/// Toward the sun, without `--sun`.
const SUN: [f64; 3] = [0.45, 0.8, 0.35];

pub struct FoliageCrowd {
    materials: Vec<u32>,
    buffers: Vec<(u32, u32)>,
    figure: f64,
    animation: f64,
    /// Whether the walkers press the grass.
    splats: bool,
    frame: u32,
    /// `--figure-at D`: one figure alone, D metres ahead of a still camera, by the lamps.
    pub figure_at: Option<f32>,
    /// `--figures N`: with `--figure-at`, N figures side by side there (a group by a door).
    pub figures: u32,
    /// `--wall PIECES`: a town block of about 1.2 M triangles (37 x 10 x 28 m) whose walls
    /// stand 0.35 m behind and 0.6 m beside the figure, split into PIECES meshes.
    pub wall: u32,
    /// `--sun X,Y,Z`: the direction toward the sun.
    pub sun: [f64; 3],
}

/// Mesh ids of the block's pieces.
const WALL_MESH: u64 = 0x7EF0_0200;
/// Quads a metre along the block's walls (with 30 a metre up: about 1.2 M triangles).
const WALL_QUADS_PER_M: f32 = 16.5;

/// The town block of `--wall`: a front wall (x -18.5..18.5, z = 0) and a side wall
/// (x = 0, z 0..-28), both 10 m high with a few centimetres of relief, as `pieces` meshes
/// cut along their length. Local frame: the corner at the origin.
fn wall_pieces(pieces: u32) -> Vec<MeshData> {
    let pieces = pieces.max(1);
    // (start, direction, length) of each wall along the ground
    let walls: [([f32; 3], [f32; 3], f32); 2] = [
        ([-18.5, 0.0, 0.0], [1.0, 0.0, 0.0], 37.0),
        ([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 28.0),
    ];
    let total: f32 = walls.iter().map(|w| w.2).sum();
    let rows = 300u32;
    let mut out = Vec::new();
    for k in 0..pieces {
        let (a, b) = (
            k as f32 / pieces as f32 * total,
            (k + 1) as f32 / pieces as f32 * total,
        );
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut along = 0.0;
        for (start, dir, len) in walls {
            let (lo, hi) = ((a - along).max(0.0), (b - along).min(len));
            along += len;
            if hi <= lo {
                continue;
            }
            let cols = (((hi - lo) * WALL_QUADS_PER_M).ceil() as u32).max(1);
            let normal = [-dir[2], 0.0, dir[0]];
            let base = vertices.len() as u32;
            for j in 0..=rows {
                for i in 0..=cols {
                    let t = lo + (hi - lo) * i as f32 / cols as f32;
                    let y = 10.0 * j as f32 / rows as f32;
                    let relief = 0.03 * ((t * 7.1).sin() * (y * 5.3).cos());
                    vertices.push(Vertex3D {
                        position: [
                            start[0] + dir[0] * t + normal[0] * relief,
                            y,
                            start[2] + dir[2] * t + normal[2] * relief,
                        ],
                        normal,
                        color: [1.0; 4],
                        uv: [t, y],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                        ..Default::default()
                    });
                }
            }
            let n = cols + 1;
            for j in 0..rows {
                for i in 0..cols {
                    let q = base + j * n + i;
                    indices.extend([q, q + n, q + 1, q + 1, q + n, q + n + 1]);
                }
            }
        }
        out.push(mesh(vertices, indices));
    }
    out
}

/// A patch of blades, each a 7-vertex tapered strip, scattered over half a metre.
fn blade_patch() -> MeshData {
    let mut seed = 7u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / 16_777_216.0
    };
    let profile = [
        [-0.012, 0.0],
        [0.012, 0.0],
        [-0.010, 0.2],
        [0.010, 0.2],
        [-0.006, 0.4],
        [0.006, 0.4],
        [0.0, 0.6],
    ];
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for _ in 0..BLADES_PER_PATCH {
        let (x, z, angle, height) = (
            rand() * PATCH_SPACING,
            rand() * PATCH_SPACING,
            rand() * std::f32::consts::TAU,
            0.6 + 0.6 * rand(),
        );
        let (s, c) = angle.sin_cos();
        let base = vertices.len() as u32;
        for [px, py] in profile {
            vertices.push(Vertex3D {
                position: [x + c * px, py * height, z - s * px],
                normal: [s, 0.0, c],
                color: [1.0; 4],
                uv: [px * 40.0 + 0.5, py],
                tangent: [c, 0.0, -s, 1.0],
                ..Default::default()
            });
        }
        for tri in [0, 1, 2, 2, 1, 3, 2, 3, 4, 4, 3, 5, 4, 5, 6] {
            indices.push(base + tri);
        }
    }
    mesh(vertices, indices)
}

/// A house of real detail: a dome of `HOUSE_GRID`² vertices, 4 m across and 3 m high, so
/// the vertex stages carry a game's share of the frame.
fn house() -> MeshData {
    let n = HOUSE_GRID;
    let mut vertices = Vec::with_capacity((n * n) as usize);
    for j in 0..n {
        for i in 0..n {
            let (u, v) = (i as f32 / (n - 1) as f32, j as f32 / (n - 1) as f32);
            let (x, z) = (2.0 * u - 1.0, 2.0 * v - 1.0);
            let r2 = (x * x + z * z).min(1.0);
            let y = 3.0 * (1.0 - r2).sqrt();
            let normal = [x, (1.0 - r2).sqrt().max(0.1), z];
            vertices.push(Vertex3D {
                position: [2.0 * x, y, 2.0 * z],
                normal,
                color: [1.0; 4],
                uv: [u, v],
                tangent: [1.0, 0.0, 0.0, 1.0],
                ..Default::default()
            });
        }
    }
    let mut indices = Vec::with_capacity(((n - 1) * (n - 1) * 6) as usize);
    for j in 0..n - 1 {
        for i in 0..n - 1 {
            let a = j * n + i;
            indices.extend([a, a + n, a + 1, a + 1, a + n, a + n + 1]);
        }
    }
    mesh(vertices, indices)
}

fn mesh(vertices: Vec<Vertex3D>, indices: Vec<u32>) -> MeshData {
    MeshData {
        material_name: None,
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

/// With `grass` false: no grass, no splats and no impulse field call, only the crowd.
pub fn setup(engine: &mut EngineState, grass: bool, fog: Fog) -> Result<FoliageCrowd, String> {
    engine.set_quality_fixed_timestep(Some(1.0 / 60.0));
    let renderer = &mut engine.renderer;
    renderer.set_shadows_enabled(true);
    renderer.set_ssgi_enabled(true);
    if !renderer.set_local_light_shadows(LAMPS, 512) {
        return Err("the local light shadows were not configured".to_owned());
    }
    // Height fog from the eye, as a street by day has.
    renderer.set_fog_color(0.75, 0.8, 0.9);
    renderer.set_fog_density(0.004);
    renderer.set_fog_height_falloff(0.0, fog.falloff);
    renderer.set_fog_start(fog.start[0], fog.start[1]);
    if !renderer.cache_model_if_static(HOUSE_MESH, &[house()]) {
        return Err("the house was not cached".to_owned());
    }
    let (materials, buffers) = if grass {
        grass_rings(renderer)?
    } else {
        Default::default()
    };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../")
        .join(FIGURE_MODEL);
    let data = std::fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    let EngineState {
        ref mut models,
        ref mut renderer,
        ..
    } = *engine;
    let figure = models.load_model_with_textures_from_source_path(&data, &path, renderer);
    if figure == 0.0 {
        return Err("the figure did not load".to_owned());
    }
    // (its own handle: with the model's the figures stood in the rest pose, all on one pose key)
    let animation = models.load_model_animation(&data);
    if animation == 0.0 {
        return Err("the figure's animation did not load".to_owned());
    }
    Ok(FoliageCrowd {
        materials,
        buffers,
        figure,
        animation,
        splats: grass,
        frame: 0,
        figure_at: None,
        figures: 1,
        wall: 0,
        sun: SUN,
    })
}

/// `--figure-detail N`: each of the figure's triangles cut into N² (N = 16: the 578-triangle
/// fox becomes about 148 k triangles, a scanned person's count). Joints and weights come from
/// the nearest corner, so the pose stays the fox's.
pub fn detail_figure(engine: &mut EngineState, scene: &FoliageCrowd, n: u32) {
    let Some(model) = engine.models.models.get_mut(scene.figure) else {
        return;
    };
    let n = n.max(1);
    for mesh in &mut model.meshes {
        if mesh.material_name.as_deref() == Some(RAY_PROXY_MATERIAL) {
            continue;
        }
        let mut data: MeshData = (**mesh).clone();
        let source = data.vertices.to_vertices();
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for tri in data.indices.chunks_exact(3) {
            let corner = [
                source[tri[0] as usize],
                source[tri[1] as usize],
                source[tri[2] as usize],
            ];
            let base = vertices.len() as u32;
            // rows j = 0..=n, row j has n - j + 1 vertices
            let _ = base;
            let mut starts = Vec::with_capacity(n as usize + 1);
            for j in 0..=n {
                starts.push(vertices.len() as u32);
                for i in 0..=(n - j) {
                    let w = [
                        (n - i - j) as f32 / n as f32,
                        i as f32 / n as f32,
                        j as f32 / n as f32,
                    ];
                    let mix = |f: &dyn Fn(&Vertex3D) -> &[f32]| -> Vec<f32> {
                        let (a, b, c) = (f(&corner[0]), f(&corner[1]), f(&corner[2]));
                        (0..a.len())
                            .map(|k| w[0] * a[k] + w[1] * b[k] + w[2] * c[k])
                            .collect()
                    };
                    let near = (0..3).max_by(|&x, &y| w[x].total_cmp(&w[y])).unwrap_or(0);
                    let mut v = corner[near];
                    v.position.copy_from_slice(&mix(&|v| &v.position));
                    v.normal.copy_from_slice(&mix(&|v| &v.normal));
                    v.uv.copy_from_slice(&mix(&|v| &v.uv));
                    vertices.push(v);
                }
            }
            for j in 0..n {
                for i in 0..(n - j) {
                    let a = starts[j as usize] + i;
                    let b = a + 1;
                    let c = starts[j as usize + 1] + i;
                    indices.extend([a, b, c]);
                    if i + 1 < n - j {
                        indices.extend([b, c + 1, c]);
                    }
                }
            }
        }
        data.vertices = vertices.into();
        data.indices = indices;
        *mesh = std::sync::Arc::new(data);
    }
}

/// `--figure-proxy`: the figure as it is loaded, about 5 mm thinner, as its proxy
/// (`RAY_PROXY_MATERIAL`). Before [`detail_figure`], which leaves the proxy as it is.
pub fn proxy_figure(engine: &mut EngineState, scene: &FoliageCrowd) {
    let Some(model) = engine.models.models.get_mut(scene.figure) else {
        return;
    };
    let proxies: Vec<_> = (model.meshes.iter())
        .map(|mesh| {
            let mut proxy: MeshData = (**mesh).clone();
            let mut vertices = proxy.vertices.to_vertices();
            for vertex in &mut vertices {
                // (the fox's own units, about 1 cm: 0.4 of them off its surface)
                for (at, out) in vertex.position.iter_mut().zip(vertex.normal) {
                    *at -= 0.4 * out;
                }
            }
            proxy.vertices = vertices.into();
            proxy.material_name = Some(RAY_PROXY_MATERIAL.into());
            std::sync::Arc::new(proxy)
        })
        .collect();
    model.meshes.extend(proxies);
}

/// Cache `--wall`'s pieces (one model each, so each is its own caster).
pub fn add_wall(
    engine: &mut EngineState,
    scene: &mut FoliageCrowd,
    pieces: u32,
) -> Result<(), String> {
    for (k, piece) in wall_pieces(pieces).into_iter().enumerate() {
        if !engine
            .renderer
            .cache_model_if_static(WALL_MESH + k as u64, &[piece])
        {
            return Err("the wall was not cached".to_owned());
        }
    }
    scene.wall = pieces.max(1);
    Ok(())
}

type Rings = (Vec<u32>, Vec<(u32, u32)>);

/// The impulse field round the eye and four rings of grass reading it.
fn grass_rings(renderer: &mut Renderer) -> Result<Rings, String> {
    if !renderer.set_impulse_field(128.0, 512.0, true) || !renderer.set_impulse_decay_seconds(1.6) {
        return Err("the impulse field was not configured".to_owned());
    }
    if !renderer.cache_model_if_static(BLADE_MESH, &[blade_patch()]) {
        return Err("the blade patch was not cached".to_owned());
    }
    let mut materials = Vec::new();
    let mut buffers = Vec::new();
    let mut seed = 11u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / 16_777_216.0
    };
    let half = PATCH_SIDE as f32 * PATCH_SPACING * 0.5;
    for ring in 0..RINGS {
        // Bucket 1: cut-out, as grass seen from both sides is.
        let material = renderer
            .compile_material_instanced_bucket(BLADE_SHADER, 1, false)
            .map_err(|error| format!("the blade material: {error:?}"))?;
        // Each ring one quadrant of the field around the origin.
        let (qx, qz) = ((ring % 2) as f32 * half, (ring / 2) as f32 * half);
        let side = PATCH_SIDE / 2;
        let mut raw = Vec::with_capacity((side * side * 9) as usize);
        for i in 0..side * side {
            let x = qx - half + (i % side) as f32 * PATCH_SPACING + 0.2 * rand();
            let z = qz - half + (i / side) as f32 * PATCH_SPACING + 0.2 * rand();
            let green = 0.6 + 0.4 * rand();
            raw.extend([
                x,
                0.0,
                z,
                rand() * std::f32::consts::TAU,
                0.8 + 0.4 * rand(),
                0.18 * green,
                0.42 * green,
                0.08,
                1.0,
            ]);
        }
        let count = side * side;
        buffers.push((renderer.create_instance_buffer(&raw, count), count));
        materials.push(material);
    }
    Ok((materials, buffers))
}

pub fn draw(engine: &mut EngineState, scene: &mut FoliageCrowd) {
    let t = scene.frame as f32 / 60.0;
    scene.frame += 1;
    let renderer = &mut engine.renderer;
    renderer.set_clear_color(120.0, 160.0, 220.0, 255.0);
    // A walker's eye, turning slowly over the field; or still, on the one figure.
    let (s, c) = match scene.figure_at {
        Some(_) => (0.0, 1.0),
        None => (0.15 * t).sin_cos(),
    };
    renderer.begin_mode_3d(
        0.0,
        1.7,
        0.0,
        8.0 * s,
        1.0,
        -8.0 * c,
        0.0,
        1.0,
        0.0,
        60.0,
        0.0,
    );
    renderer.set_ambient_light(150.0, 170.0, 200.0, 0.3);
    let [x, y, z] = scene.sun;
    renderer.set_directional_light(x, y, z, 255.0, 242.0, 225.0, 3.0);
    for lamp in 0..LAMPS {
        let a = lamp as f32 / LAMPS as f32 * std::f32::consts::TAU;
        renderer.add_point_light_with_shadow(
            6.0 * a.cos(),
            2.5,
            6.0 * a.sin(),
            9.0,
            1.0,
            0.8,
            0.6,
            6.0,
        );
    }
    renderer.draw_plane(0.0, 0.0, 0.0, 200.0, 200.0, 70.0, 60.0, 40.0, 255.0);
    for i in 0..HOUSES_SIDE * HOUSES_SIDE {
        let (x, z) = (
            (i % HOUSES_SIDE) as f32 * 9.0 - 49.5,
            (i / HOUSES_SIDE) as f32 * 9.0 - 49.5,
        );
        // The middle stays open for the walkers.
        if x.abs() < 18.0 && z.abs() < 18.0 {
            continue;
        }
        renderer.draw_model_cached(HOUSE_MESH, [x, 0.0, z], 1.0, [0.8, 0.75, 0.65, 1.0]);
    }
    if let Some(d) = scene.figure_at {
        // The block's corner 0.6 m right of the figure and 0.35 m behind it.
        for k in 0..scene.wall {
            renderer.draw_model_cached(
                WALL_MESH + k as u64,
                [0.6, 0.0, -d - 0.35],
                1.0,
                [0.75, 0.7, 0.6, 1.0],
            );
        }
    }
    for (material, (buffer, count)) in scene.materials.iter().zip(&scene.buffers) {
        renderer.submit_material_draw_instanced(*material, BLADE_MESH, 0, *buffer, *count);
    }
    let figure = scene.figure;
    let handle_bits = figure.to_bits();
    let figures = if scene.figure_at.is_some() {
        scene.figures.max(1)
    } else {
        FIGURES
    };
    for i in 0..figures {
        // Walkers on circles round the eye, pressing the grass where they go; or the one figure
        // ahead, walking on the spot across the view.
        let radius = 3.0 + (i % 8) as f32 * 1.5;
        let a = i as f32 * 2.4 + 0.25 * t * (1.0 + (i % 3) as f32 * 0.2);
        let (position, a) = match scene.figure_at {
            Some(d) => (
                [-0.7 * i as f32, 0.0, -d - 0.1 * (i % 2) as f32],
                std::f32::consts::FRAC_PI_2,
            ),
            None => ([radius * a.cos(), 0.0, radius * a.sin()], a),
        };
        let EngineState {
            ref mut models,
            ref mut renderer,
            ..
        } = *engine;
        bloom_shared::anim_morph::sample_and_stage(
            models,
            renderer,
            scene.animation,
            1,
            t + i as f32 * 0.37,
            0.012,
            position,
            -a,
        );
        if let Some(model) = engine.models.get(figure) {
            if engine.renderer.cache_model_data(handle_bits, model) {
                engine
                    .renderer
                    .draw_model_cached_skinned(handle_bits, position, 0.012, [1.0; 4]);
            }
        }
        if scene.splats && i < SPLATS {
            engine
                .renderer
                .impulse_field
                .submit_splat(position[0], position[2], 0.5, 0.4);
        }
    }
}
