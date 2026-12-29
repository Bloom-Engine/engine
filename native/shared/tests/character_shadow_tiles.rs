//! Character shadow tiles (`bloom_shared::character_shadows`), self-checking,
//! no reference image. Its own test binary: the tiles are reserved once per
//! process, before the first renderer exists.
//!
//! A skinned "character": a receiver slab facing the camera and, 8 cm in front
//! of it toward the sun, a rod 6 mm wide, about the size of the detail on a
//! neck under a chin. With the tiles the rod's shadow on the slab is a dark
//! line; and every pixel away from the character (the ground beyond the tile's
//! margin, the sky) is the same with the tiles on and off.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MaterialLayeredPbr, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D};

const W: u32 = 512;
const H: u32 = 512;
const HANDLE: u64 = 0xC4A2_0001;
// a plank far toward the sun (beyond the tile's reach): static, not skinned
const PLANK: u64 = 0xC4A2_0002;
const PLANK_DISTANCE: f32 = 4.0;
// a static wall close to the character (a doorway's jamb): over the slab's upper
// left, this far toward the sun
const WALL: u64 = 0xC4A2_0003;
const WALL_DISTANCE: f32 = 0.4;
// the character again with a clearcoat; and with a map placed by its second texture coordinates
const COATED: u64 = 0xC4A2_000A;
const COATED_UV1: u64 = 0xC4A2_000B;
const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];
// toward the sun: from the front, above and to the left of the camera
const SUN: [f64; 3] = [-0.35, 0.8, 0.6];
// the slab and the rod, in metres
const SLAB_MIN: [f32; 3] = [-0.25, 1.0, -0.02];
const SLAB_MAX: [f32; 3] = [0.25, 1.6, 0.0];
const ROD_HALF_WIDTH: f32 = 0.003;
const ROD_Z: f32 = 0.08;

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
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, W, H));
    // The engine's fixed clock: time-driven content (the sky, wind, dither noise, drift) then
    // depends on the frame count, not on how long a cold first run took.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    eng.renderer.set_taa_enabled(false);
    eng.renderer.set_render_scale(1.0);
    Some(eng)
}

fn push_box(vertices: &mut Vec<Vertex3D>, indices: &mut Vec<u32>, lo: [f32; 3], hi: [f32; 3]) {
    // (axis, sign): six faces, each a quad facing out
    for (axis, sign) in [
        (0, -1.0f32),
        (0, 1.0),
        (1, -1.0),
        (1, 1.0),
        (2, -1.0),
        (2, 1.0),
    ] {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        let base = vertices.len() as u32;
        let mut normal = [0.0f32; 3];
        normal[axis] = sign;
        for (a, b) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
            let mut p = [0.0f32; 3];
            p[axis] = if sign > 0.0 { hi[axis] } else { lo[axis] };
            p[u] = if a == 0 { lo[u] } else { hi[u] };
            p[v] = if b == 0 { lo[v] } else { hi[v] };
            vertices.push(Vertex3D {
                position: p,
                normal,
                color: [1.0; 4],
                uv: [0.0; 2],
                joints: [0.0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
        if sign > 0.0 {
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        } else {
            indices.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
        }
    }
}

fn cache_character(eng: &mut EngineState) {
    cache_character_as(eng, HANDLE, Default::default());
}

/// The same character under a rough coat: lit much as the plain one, with nothing mirrored in it.
fn cache_coated(eng: &mut EngineState, handle: u64) {
    let coat = MaterialLayeredPbr {
        clearcoat_authored: true,
        clearcoat_factor: 1.0,
        clearcoat_roughness_factor: 0.8,
        occlusion_uv1: handle == COATED_UV1,
        ..Default::default()
    };
    cache_character_as(eng, handle, coat);
}

fn cache_character_as(eng: &mut EngineState, handle: u64, layered: MaterialLayeredPbr) {
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    push_box(&mut vertices, &mut indices, SLAB_MIN, SLAB_MAX);
    push_box(
        &mut vertices,
        &mut indices,
        [-ROD_HALF_WIDTH, 1.0, ROD_Z - ROD_HALF_WIDTH],
        [ROD_HALF_WIDTH, 1.75, ROD_Z + ROD_HALF_WIDTH],
    );
    cache_boxes_as(eng, handle, vertices, indices, layered);
    assert!(eng.renderer.is_model_skinned(handle));
}

/// The plank: over the slab's right half, `PLANK_DISTANCE` toward the sun.
fn plank_centre() -> [f32; 3] {
    let l = (SUN[0] * SUN[0] + SUN[1] * SUN[1] + SUN[2] * SUN[2]).sqrt();
    let at = [0.15, 1.3, 0.0];
    std::array::from_fn(|c| at[c] + SUN[c] as f32 / l as f32 * PLANK_DISTANCE)
}

fn toward_sun(at: [f32; 3], distance: f32) -> [f32; 3] {
    let l = (SUN[0] * SUN[0] + SUN[1] * SUN[1] + SUN[2] * SUN[2]).sqrt();
    std::array::from_fn(|c| at[c] + SUN[c] as f32 / l as f32 * distance)
}

fn cache_wall(eng: &mut EngineState) {
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    let c = toward_sun([-0.17, 1.5, 0.0], WALL_DISTANCE);
    push_box(
        &mut vertices,
        &mut indices,
        [c[0] - 0.08, c[1] - 0.1, c[2] - 0.02],
        [c[0] + 0.08, c[1] + 0.1, c[2] + 0.02],
    );
    for v in vertices.iter_mut() {
        v.weights = [0.0; 4];
    }
    cache_boxes(eng, WALL, vertices, indices);
}

fn cache_plank(eng: &mut EngineState) {
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    let c = plank_centre();
    push_box(
        &mut vertices,
        &mut indices,
        [c[0] - 0.1, c[1] - 0.3, c[2] - 0.1],
        [c[0] + 0.1, c[1] + 0.3, c[2] + 0.1],
    );
    for v in vertices.iter_mut() {
        v.weights = [0.0; 4];
    }
    cache_boxes(eng, PLANK, vertices, indices);
}

fn cache_boxes(eng: &mut EngineState, handle: u64, vertices: Vec<Vertex3D>, indices: Vec<u32>) {
    cache_boxes_as(eng, handle, vertices, indices, Default::default());
}

fn cache_boxes_as(
    eng: &mut EngineState,
    handle: u64,
    vertices: Vec<Vertex3D>,
    indices: Vec<u32>,
    layered_pbr: MaterialLayeredPbr,
) {
    let secondary_tex_coords = layered_pbr
        .occlusion_uv1
        .then(|| vec![[0.0; 2]; vertices.len()]);
    assert!(eng.renderer.cache_model_if_static(
        handle,
        &[MeshData {
            material_name: None,
            vertices: vertices.into(),
            secondary_tex_coords,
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
            double_sided: false,
            transmission: Default::default(),
            layered_pbr,
            texture_params: Default::default(),
            morph: None,
        }]
    ));
}

fn render(eng: &mut EngineState, frames: u32, plank: bool) -> Vec<u8> {
    render_with(eng, frames, plank, false)
}

fn render_with(eng: &mut EngineState, frames: u32, plank: bool, wall: bool) -> Vec<u8> {
    render_character(eng, HANDLE, frames, plank, wall)
}

fn render_character(
    eng: &mut EngineState,
    handle: u64,
    frames: u32,
    plank: bool,
    wall: bool,
) -> Vec<u8> {
    let mut shot = None;
    for i in 0..frames {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(77.0, 102.0, 153.0, 255.0);
        r.begin_mode_3d(
            EYE[0],
            EYE[1],
            EYE[2],
            TARGET[0],
            TARGET[1],
            TARGET[2],
            0.0,
            1.0,
            0.0,
            FOV_DEGREES,
            0.0,
        );
        r.set_directional_light(SUN[0], SUN[1], SUN[2], 255.0, 245.0, 230.0, 3.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.15);
        r.draw_plane(0.0, 0.0, 0.0, 12.0, 12.0, 0.6, 0.55, 0.5, 1.0);
        r.set_joint_matrices_scaled(0x10_0001, &[IDENTITY], 1.0, [0.0; 3], 0.0, 1.0);
        r.draw_model_cached_skinned(handle, [0.0; 3], 1.0, [0.8, 0.7, 0.6, 1.0]);
        if plank {
            r.draw_model_cached(PLANK, [0.0; 3], 1.0, [0.5, 0.5, 0.5, 1.0]);
        }
        if wall {
            r.draw_model_cached(WALL, [0.0; 3], 1.0, [0.5, 0.5, 0.5, 1.0]);
        }
        if i + 1 == frames {
            r.screenshot_requested = true;
        }
        eng.end_frame();
        if i + 1 == frames {
            shot = eng.renderer.screenshot_data.take();
        }
    }
    let (_, _, data) = shot.expect("no screenshot");
    data
}

const EYE: [f32; 3] = [0.0, 1.5, 1.6];
const TARGET: [f32; 3] = [0.0, 1.0, 0.0];
const FOV_DEGREES: f32 = 50.0;

/// Where a world point lands in the picture (pixels).
fn project(p: [f32; 3]) -> (f32, f32) {
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let norm = |a: [f32; 3]| {
        let l = dot(a, a).sqrt();
        [a[0] / l, a[1] / l, a[2] / l]
    };
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let f = norm(sub(TARGET, EYE));
    let r = norm(cross(f, [0.0, 1.0, 0.0]));
    let u = cross(r, f);
    let d = sub(p, EYE);
    let t = (FOV_DEGREES.to_radians() * 0.5).tan();
    let (x, y) = (dot(d, r) / (dot(d, f) * t), dot(d, u) / (dot(d, f) * t));
    ((0.5 + 0.5 * x) * W as f32, (0.5 - 0.5 * y) * H as f32)
}

fn luma(rgba: &[u8], x: u32, y: u32) -> f32 {
    let i = ((y * W + x) * 4) as usize;
    0.2126 * rgba[i] as f32 + 0.7152 * rgba[i + 1] as f32 + 0.0722 * rgba[i + 2] as f32
}

/// The darkest and the median luma along a row across the slab, between `x0`
/// and `x1`.
fn row_profile(rgba: &[u8], y: u32, x0: u32, x1: u32) -> (f32, f32) {
    let mut row: Vec<f32> = (x0..x1).map(|x| luma(rgba, x, y)).collect();
    let min = row.iter().copied().fold(f32::MAX, f32::min);
    row.sort_by(f32::total_cmp);
    (min, row[row.len() / 2])
}

/// The lower edge of the shadow of a static eave 6 m toward the sun, down the
/// slab's left side: its 10-90 % width in pixels and its largest step from one
/// pixel to the next, as a share of the whole. The sun's penumbra there is 56 mm
/// across, about 20 pixels.
fn eave_edge(eng: &mut EngineState) -> (u32, f32) {
    const EAVE: u64 = 0xC4A2_0007;
    const X: f32 = -0.15;
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    let c = toward_sun([X, 1.5, 0.0], 6.0);
    push_box(
        &mut vertices,
        &mut indices,
        [c[0] - 0.3, c[1] - 0.2, c[2] - 0.005],
        [c[0] + 0.3, c[1] + 0.2, c[2] + 0.005],
    );
    for v in vertices.iter_mut() {
        v.weights = [0.0; 4];
    }
    cache_boxes(eng, EAVE, vertices, indices);
    let mut shot = None;
    for i in 0..4 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.begin_mode_3d(
            EYE[0],
            EYE[1],
            EYE[2],
            TARGET[0],
            TARGET[1],
            TARGET[2],
            0.0,
            1.0,
            0.0,
            FOV_DEGREES,
            0.0,
        );
        r.set_directional_light(SUN[0], SUN[1], SUN[2], 255.0, 245.0, 230.0, 3.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.15);
        r.set_joint_matrices_scaled(0x10_0001, &[IDENTITY], 1.0, [0.0; 3], 0.0, 1.0);
        r.draw_model_cached_skinned(HANDLE, [0.0; 3], 1.0, [0.8, 0.7, 0.6, 1.0]);
        r.draw_model_cached(EAVE, [0.0; 3], 1.0, [0.5, 0.5, 0.5, 1.0]);
        r.screenshot_requested = i == 3;
        eng.end_frame();
        shot = eng.renderer.screenshot_data.take();
    }
    let (_, _, rgba) = shot.expect("no screenshot");
    // a column's mean over 9 pixels: the filter's noise is not the edge
    let (x, y0) = project([X, 1.4, SLAB_MAX[2]]);
    let (_, y1) = project([X, 1.2, SLAB_MAX[2]]);
    let column: Vec<f32> = (y0 as u32..y1 as u32)
        .map(|y| {
            (0..9)
                .map(|d| luma(&rgba, x as u32 + d - 4, y))
                .sum::<f32>()
                / 9.0
        })
        .collect();
    let (dark, lit) = (column[0], column[column.len() - 1]);
    assert!(
        dark < 0.8 * lit,
        "the eave's shadow is missing ({dark} vs {lit})"
    );
    let level: Vec<f32> = column.iter().map(|l| (l - dark) / (lit - dark)).collect();
    let width = level.iter().filter(|l| (0.1..0.9).contains(*l)).count() as u32;
    let step = level.windows(2).map(|w| w[1] - w[0]).fold(0.0, f32::max);
    (width, step)
}

/// How far the shadow edge of a head cloth strays from a straight line, in
/// pixels (the worst row). A face-like slab, and 3 cm in front of it a sheet with
/// a slanted edge, both skinned, seen from 0.8 m at 0.22 mm a pixel: the
/// penumbra (0.3 mm) is narrower than the tile's texel, which the sun's slant
/// stretches on the slab, so the filter alone hides the texels' staircase.
fn cloth_edge_stray(eng: &mut EngineState) -> f32 {
    const FACE: u64 = 0xC4A2_0005;
    const CLOTH: u64 = 0xC4A2_0006;
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    push_box(
        &mut vertices,
        &mut indices,
        [-0.25, 0.0, -0.2],
        [0.25, 1.7, 0.0],
    );
    cache_boxes(eng, FACE, vertices, indices);
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    push_box(
        &mut vertices,
        &mut indices,
        [-0.2, 1.5, 0.03],
        [0.0, 1.65, 0.032],
    );
    for v in vertices.iter_mut().filter(|v| v.position[0] > -0.01) {
        v.position[0] += (v.position[1] - 1.5) * 0.3;
    }
    cache_boxes(eng, CLOTH, vertices, indices);
    // (its blocks beside the cloth are not the shadow's)
    eng.renderer.set_ssao_enabled(false);
    for i in 0..4 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(77.0, 102.0, 153.0, 255.0);
        r.begin_mode_3d(0.08, 1.57, 0.8, 0.08, 1.57, 0.0, 0.0, 1.0, 0.0, 8.0, 0.0);
        r.set_directional_light(-0.9, 0.3, 0.6, 255.0, 245.0, 230.0, 3.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.15);
        r.set_joint_matrices_scaled(0x10_0001, &[IDENTITY], 1.0, [0.0; 3], 0.0, 1.0);
        r.draw_model_cached_skinned(FACE, [0.0; 3], 1.0, [0.8, 0.7, 0.6, 1.0]);
        r.draw_model_cached_skinned(CLOTH, [0.0; 3], 1.0, [0.2, 0.2, 0.6, 1.0]);
        r.screenshot_requested = i == 3;
        eng.end_frame();
    }
    let (_, _, rgba) = eng.renderer.screenshot_data.take().expect("no screenshot");
    if let Some(directory) = std::env::var_os("BLOOM_KEEP_CHARACTER_TILES") {
        let path = std::path::Path::new(&directory).join("character-tiles-cloth.png");
        image::save_buffer(&path, &rgba, W, H, image::ColorType::Rgba8).unwrap();
    }
    edge_stray(&rgba)
}

/// How far a shadow edge running down the picture strays from a straight line, in pixels (the worst
/// row): each row's edge found from the lit side inward, between pixels, and a line fitted to them.
fn edge_stray(rgba: &[u8]) -> f32 {
    // the edge's place in each row, from the lit side inward, between pixels
    let edges: Vec<(f32, f32)> = (80..H - 80)
        .map(|y| {
            let lit = luma(rgba, W - 4, y);
            let half = 0.85 * lit;
            let x = (1..W - 4)
                .rev()
                .find(|&x| luma(rgba, x, y) < half)
                .unwrap_or_else(|| panic!("row {y}: no shadow"));
            let (a, b) = (luma(rgba, x, y), luma(rgba, x + 1, y));
            (y as f32, x as f32 + (half - a) / (b - a))
        })
        .collect();
    let n = edges.len() as f32;
    let (my, mx) = edges
        .iter()
        .fold((0.0, 0.0), |m, e| (m.0 + e.0 / n, m.1 + e.1 / n));
    let (num, den) = edges.iter().fold((0.0, 0.0), |s, e| {
        (s.0 + (e.0 - my) * (e.1 - mx), s.1 + (e.0 - my).powi(2))
    });
    edges
        .iter()
        .map(|e| (e.1 - mx - (e.0 - my) * num / den).abs())
        .fold(0.0, f32::max)
}

/// `cloth_edge_stray`'s picture with the slanted sheet static (scenery: a doorway's edge, a
/// branch) and `distance` metres from the face, moved along the sun's direction so its shadow
/// lands where the cloth's did. A static caster reaches the tile through the cascades' static
/// depth, at their resolution (about 5 mm a texel near the camera), so its edge steps in blocks
/// that size unless it is drawn into the tile itself. How far the edge strays from a line, px.
fn static_edge_stray(eng: &mut EngineState, distance: f32) -> f32 {
    const FACE: u64 = 0xC4A2_0005;
    const SHEET: u64 = 0xC4A2_0009;
    // (toward the sun: -0.9, 0.3, 0.6; along it until the sheet is `distance` out in z)
    let s = (distance - 0.03) / 0.6;
    let shift = [-0.9 * s, 0.3 * s, 0.6 * s];
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    push_box(
        &mut vertices,
        &mut indices,
        [-0.2, 1.5, 0.03],
        [0.0, 1.65, 0.032],
    );
    for v in vertices.iter_mut() {
        if v.position[0] > -0.01 {
            v.position[0] += (v.position[1] - 1.5) * 0.3;
        }
        for a in 0..3 {
            v.position[a] += shift[a];
        }
        v.weights = [0.0; 4];
    }
    cache_boxes(eng, SHEET, vertices, indices);
    eng.renderer.set_ssao_enabled(false);
    for i in 0..8 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(77.0, 102.0, 153.0, 255.0);
        r.begin_mode_3d(0.08, 1.57, 0.8, 0.08, 1.57, 0.0, 0.0, 1.0, 0.0, 8.0, 0.0);
        r.set_directional_light(-0.9, 0.3, 0.6, 255.0, 245.0, 230.0, 3.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.15);
        r.set_joint_matrices_scaled(0x10_0001, &[IDENTITY], 1.0, [0.0; 3], 0.0, 1.0);
        r.draw_model_cached_skinned(FACE, [0.0; 3], 1.0, [0.8, 0.7, 0.6, 1.0]);
        r.draw_model_cached(SHEET, [0.0; 3], 1.0, [0.2, 0.2, 0.6, 1.0]);
        r.screenshot_requested = i == 7;
        eng.end_frame();
    }
    let (_, _, rgba) = eng.renderer.screenshot_data.take().expect("no screenshot");
    if let Some(directory) = std::env::var_os("BLOOM_KEEP_CHARACTER_TILES") {
        let path = std::path::Path::new(&directory)
            .join(format!("character-tiles-static-{distance:.2}.png"));
        image::save_buffer(&path, &rgba, W, H, image::ColorType::Rgba8).unwrap();
    }
    edge_stray(&rgba)
}

/// Where the cloth's shadow edge (`cloth_edge_stray`'s scene, already cached) crosses the height of
/// 1.57 m on the face, in metres along x, seen from `eye` toward the face with a view of `fov`
/// degrees: the edge's rows unprojected onto the face's plane and fitted with a line.
fn cloth_edge_at(eng: &mut EngineState, eye: [f32; 3], fov: f32) -> f32 {
    const FACE: u64 = 0xC4A2_0005;
    const CLOTH: u64 = 0xC4A2_0006;
    let target = [0.08f32, 1.57, 0.0];
    for i in 0..2 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(77.0, 102.0, 153.0, 255.0);
        r.begin_mode_3d(
            eye[0], eye[1], eye[2], target[0], target[1], target[2], 0.0, 1.0, 0.0, fov, 0.0,
        );
        r.set_directional_light(-0.9, 0.3, 0.6, 255.0, 245.0, 230.0, 3.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.15);
        r.set_joint_matrices_scaled(0x10_0001, &[IDENTITY], 1.0, [0.0; 3], 0.0, 1.0);
        r.draw_model_cached_skinned(FACE, [0.0; 3], 1.0, [0.8, 0.7, 0.6, 1.0]);
        r.draw_model_cached_skinned(CLOTH, [0.0; 3], 1.0, [0.2, 0.2, 0.6, 1.0]);
        r.screenshot_requested = i == 1;
        eng.end_frame();
    }
    let (_, _, rgba) = eng.renderer.screenshot_data.take().expect("no screenshot");
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let norm = |a: [f32; 3]| {
        let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        [a[0] / l, a[1] / l, a[2] / l]
    };
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let f = norm(sub(target, eye));
    let r = norm(cross(f, [0.0, 1.0, 0.0]));
    let u = cross(r, f);
    let t = (fov.to_radians() * 0.5).tan();
    // the edge in each middle row, from the lit side inward, onto the face's plane (z = 0)
    let points: Vec<(f32, f32)> = (H / 2 - 40..H / 2 + 40)
        .map(|y| {
            let lit = luma(&rgba, W - 4, y);
            let half = 0.85 * lit;
            let x = (1..W - 4)
                .rev()
                .find(|&x| luma(&rgba, x, y) < half)
                .unwrap_or_else(|| panic!("row {y}: no shadow"));
            let (a, b) = (luma(&rgba, x, y), luma(&rgba, x + 1, y));
            let px = x as f32 + (half - a) / (b - a);
            let (nx, ny) = (
                (px + 0.5) / W as f32 * 2.0 - 1.0,
                1.0 - (y as f32 + 0.5) / H as f32 * 2.0,
            );
            let d: [f32; 3] = std::array::from_fn(|c| f[c] + nx * t * r[c] + ny * t * u[c]);
            let s = -eye[2] / d[2];
            (eye[1] + s * d[1], eye[0] + s * d[0])
        })
        .collect();
    let n = points.len() as f32;
    let (my, mx) = points
        .iter()
        .fold((0.0, 0.0), |m, p| (m.0 + p.0 / n, m.1 + p.1 / n));
    let (num, den) = points.iter().fold((0.0, 0.0), |s, p| {
        (s.0 + (p.0 - my) * (p.1 - mx), s.1 + (p.0 - my).powi(2))
    });
    mx + (1.57 - my) * num / den
}

/// How far the cloth's shadow edge moves on the face, in millimetres, from one frame to the next
/// (the most) while the camera orbits 12 degrees and while it backs off from 0.8 to 1.2 m.
fn edge_crawl(eng: &mut EngineState) -> (f32, f32) {
    let most = |at: Vec<f32>| {
        at.windows(2)
            .map(|w| (w[1] - w[0]).abs() * 1000.0)
            .fold(0.0, f32::max)
    };
    let orbit = (0..25)
        .map(|i| {
            let a = (-6.0 + 0.5 * i as f32).to_radians();
            cloth_edge_at(eng, [0.08 + 0.8 * a.sin(), 1.57, 0.8 * a.cos()], 8.0)
        })
        .collect();
    let zoom = (0..25)
        .map(|i| cloth_edge_at(eng, [0.08, 1.57, 0.8 + 0.4 * i as f32 / 24.0], 8.0))
        .collect();
    (most(orbit), most(zoom))
}

/// A hat above the face and out of the picture, between the sun and the face: its shadow on the
/// face is dark. The light share in the shadow's band against the face's lit part below it.
fn hat_out_of_view(eng: &mut EngineState) -> f32 {
    const FACE: u64 = 0xC4A2_0005;
    const HAT: u64 = 0xC4A2_0008;
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    push_box(
        &mut vertices,
        &mut indices,
        [-0.2, 1.75, 0.05],
        [0.3, 1.8, 0.25],
    );
    cache_boxes(eng, HAT, vertices, indices);
    for i in 0..4 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(77.0, 102.0, 153.0, 255.0);
        // about 11 cm of the face in view, from 1.51 to 1.63 m: the hat is above it
        r.begin_mode_3d(0.08, 1.57, 0.8, 0.08, 1.57, 0.0, 0.0, 1.0, 0.0, 8.0, 0.0);
        // the sun above and in front: the hat's shadow falls about 25 cm lower, on 1.5 to 1.6 m
        r.set_directional_light(0.0, 0.6, 0.8, 255.0, 245.0, 230.0, 3.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.15);
        r.set_joint_matrices_scaled(0x10_0001, &[IDENTITY], 1.0, [0.0; 3], 0.0, 1.0);
        r.draw_model_cached_skinned(FACE, [0.0; 3], 1.0, [0.8, 0.7, 0.6, 1.0]);
        r.draw_model_cached_skinned(HAT, [0.0; 3], 1.0, [0.3, 0.2, 0.1, 1.0]);
        r.screenshot_requested = i == 3;
        eng.end_frame();
    }
    let (_, _, rgba) = eng.renderer.screenshot_data.take().expect("no screenshot");
    if let Some(directory) = std::env::var_os("BLOOM_KEEP_CHARACTER_TILES") {
        let path = std::path::Path::new(&directory).join("character-tiles-hat.png");
        image::save_buffer(&path, &rgba, W, H, image::ColorType::Rgba8).unwrap();
    }
    let band = |y0: u32, y1: u32| {
        let values: Vec<f32> = (y0..y1)
            .flat_map(|y| (W / 4..W * 3 / 4).map(move |x| (x, y)))
            .map(|(x, y)| luma(&rgba, x, y))
            .collect();
        values.iter().sum::<f32>() / values.len() as f32
    };
    // the shadow's band near the top of the picture, against the lit face at its bottom
    band(H / 8, H * 3 / 8) / band(H * 7 / 8, H - 4)
}

/// The render passes `frames` frames recorded, each, and the last frame's picture.
fn passes_and_picture(eng: &mut EngineState, frames: u32) -> (Vec<u64>, Vec<u8>) {
    let mut passes = Vec::new();
    let mut rgba = Vec::new();
    for _ in 0..frames {
        let before = gpu::totals()[2];
        rgba = render(eng, 1, false);
        passes.push(gpu::totals()[2] - before);
    }
    (passes, rgba)
}

/// The darkest of the rod's shadow across the slab, as a share of the row's median (the rows of
/// the main test).
fn rod_darkness(rgba: &[u8]) -> f32 {
    let (left, top) = project([SLAB_MIN[0], SLAB_MAX[1], SLAB_MAX[2]]);
    let (right, bottom) = project([SLAB_MAX[0], SLAB_MIN[1], SLAB_MAX[2]]);
    (1..4)
        .map(|k| {
            let y = (top + (bottom - top) * k as f32 / 4.0) as u32;
            let (min, mid) = row_profile(rgba, y, left as u32 + 6, right as u32 - 6);
            min / mid.max(1.0)
        })
        .fold(f32::MAX, f32::min)
}

/// The largest step of a colour channel between two pictures, and how many pixels differ at all.
fn difference(a: &[u8], b: &[u8]) -> (u8, usize) {
    let steps = a
        .chunks_exact(4)
        .zip(b.chunks_exact(4))
        .map(|(p, q)| (0..3).map(|c| p[c].abs_diff(q[c])).max().unwrap_or(0));
    steps.fold((0u8, 0usize), |(most, pixels), step| {
        (most.max(step), pixels + usize::from(step > 0))
    })
}

/// Tiles in use with no character within their range (the camera 1.5 m off, the range 1 m): no
/// tile pass, the same passes and the same picture as with the tiles off. Then the character comes
/// within range, and the very first frame has its tile: the rod's shadow, with one more pass.
fn idle_tiles_cost_nothing(eng: &mut EngineState) {
    assert!(eng.renderer.set_character_shadows(0, 10.0));
    let (off_passes, off) = passes_and_picture(eng, 4);
    // (the frame's own dither moves a few character pixels by a step or two from frame to frame:
    // two runs with the tiles off are the measure)
    let (_, off_again) = passes_and_picture(eng, 4);
    assert!(eng.renderer.set_character_shadows(2, 1.0));
    let (idle_passes, idle) = passes_and_picture(eng, 4);
    assert_eq!(eng.renderer.character_shadow_tiles_drawn(), 0);
    eprintln!("passes a frame: tiles off {off_passes:?}, idle {idle_passes:?}");
    assert_eq!(
        idle_passes[1..],
        off_passes[1..],
        "tiles with no character in range ran passes of their own"
    );
    let (noise, noise_pixels) = difference(&off, &off_again);
    let (idle_off, idle_pixels) = difference(&off_again, &idle);
    eprintln!(
        "largest step: tiles off twice {noise} ({noise_pixels} px), \
         off and idle {idle_off} ({idle_pixels} px)"
    );
    assert!(
        idle_off <= noise.max(1),
        "tiles with no character in range change the picture: {idle_off} against {noise}"
    );
    assert!(eng.renderer.set_character_shadows(2, 10.0));
    let (near_passes, first) = passes_and_picture(eng, 1);
    assert_eq!(eng.renderer.character_shadow_tiles_drawn(), 1);
    let (first_dark, off_dark) = (rod_darkness(&first), rod_darkness(&off));
    eprintln!(
        "first frame in range: {near_passes:?} passes, rod {first_dark:.2} (cascades {off_dark:.2}), \
         tile {:?} texels",
        eng.renderer.character_shadow_tile_sizes()
    );
    assert_eq!(
        near_passes[0],
        off_passes[3] + 1,
        "the first frame in range has not drawn its one tile"
    );
    // and as dark as the frames after it: no pop as the tile comes in
    let steady = rod_darkness(&passes_and_picture(eng, 3).1);
    eprintln!("then {steady:.2}");
    assert!(
        first_dark < off_dark - 0.1 && (first_dark - steady).abs() < 0.03,
        "the first frame in range lacks the tile's shadow: {first_dark:.2}, then {steady:.2}, \
         cascades {off_dark:.2}"
    );
}

#[test]
fn tiles_resolve_a_thin_caster_and_leave_everything_else_alone() {
    assert!(bloom_shared::character_shadows::store_capacity(2));
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    // a late reservation is refused
    assert!(!bloom_shared::character_shadows::store_capacity(3));
    cache_character(&mut eng);
    cache_plank(&mut eng);
    cache_wall(&mut eng);
    // (one coated character before the tiles are in use, one later: `coated_characters_too`)
    cache_coated(&mut eng, COATED);
    eng.renderer.set_shadows_enabled(true);
    eng.renderer.set_sun_angular_diameter(0.53);
    assert!(
        !eng.renderer.set_character_shadows(3, 10.0),
        "above the capacity"
    );

    assert!(eng.renderer.set_character_shadows(0, 10.0));
    let off = render(&mut eng, 4, false);
    assert!(eng.renderer.set_character_shadows(2, 10.0));
    let on = render(&mut eng, 4, false);
    if let Some(directory) = std::env::var_os("BLOOM_KEEP_CHARACTER_TILES") {
        for (name, rgba) in [("off", &off), ("on", &on)] {
            let path = std::path::Path::new(&directory).join(format!("character-tiles-{name}.png"));
            image::save_buffer(&path, rgba, W, H, image::ColorType::Rgba8).unwrap();
            eprintln!("kept {path:?}");
        }
    }

    // The rod's shadow across the slab, along three rows of its face.
    let (left, top) = project([SLAB_MIN[0], SLAB_MAX[1], SLAB_MAX[2]]);
    let (right, bottom) = project([SLAB_MAX[0], SLAB_MIN[1], SLAB_MAX[2]]);
    let (x0, x1) = (left as u32 + 6, right as u32 - 6);
    let mut darkest_on = 0.0f32;
    let mut darkest_off = 0.0f32;
    for k in 1..4 {
        let y = (top + (bottom - top) * k as f32 / 4.0) as u32;
        let (min_on, mid_on) = row_profile(&on, y, x0, x1);
        let (min_off, mid_off) = row_profile(&off, y, x0, x1);
        darkest_on = darkest_on.max(min_on / mid_on.max(1.0));
        darkest_off = darkest_off.max(min_off / mid_off.max(1.0));
        eprintln!(
            "row {y}: tiles min/median {min_on:.0}/{mid_on:.0}, cascades {min_off:.0}/{mid_off:.0}"
        );
    }
    assert!(
        darkest_on < 0.7,
        "the tiles lost the 6 mm rod's shadow: {darkest_on}"
    );
    assert!(
        darkest_on < darkest_off,
        "the tiles' shadow is no darker than the cascades'"
    );

    // Away from the character nothing changes: everything outside its screen
    // box, widened by more than the tile's margin.
    let pad = 0.25;
    let corners = [
        [SLAB_MIN[0] - pad, SLAB_MIN[1] - pad, SLAB_MIN[2] - pad],
        [SLAB_MAX[0] + pad, 1.75 + pad, ROD_Z + pad],
    ];
    let (mut bx0, mut by0, mut bx1, mut by1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for &cx in &[corners[0][0], corners[1][0]] {
        for &cy in &[corners[0][1], corners[1][1]] {
            for &cz in &[corners[0][2], corners[1][2]] {
                let (x, y) = project([cx, cy, cz]);
                (bx0, by0, bx1, by1) = (bx0.min(x), by0.min(y), bx1.max(x), by1.max(y));
            }
        }
    }
    let mut changed = 0usize;
    let mut total = 0usize;
    for y in 0..H {
        for x in 0..W {
            if (bx0..=bx1).contains(&(x as f32)) && (by0..=by1).contains(&(y as f32)) {
                continue;
            }
            let i = ((y * W + x) * 4) as usize;
            total += 1;
            changed += usize::from(off[i..i + 3] != on[i..i + 3]);
        }
    }
    assert!(
        total > (W * H / 5) as usize,
        "the comparison area is too small: {total}"
    );
    assert_eq!(
        changed, 0,
        "{changed} of {total} pixels away from the character changed"
    );

    // A plank 4 m toward the sun, beyond the tile's reach, still shades the
    // slab's right half with the tiles on: the cascades answer for it.
    let half_luma = |rgba: &[u8], right: bool| {
        let (lx, ty) = project([if right { 0.15 } else { -0.15 }, 1.3, SLAB_MAX[2]]);
        let mut sum = 0.0;
        for dy in -4..=4 {
            for dx in -4..=4 {
                sum += luma(rgba, (lx as i32 + dx) as u32, (ty as i32 + dy) as u32);
            }
        }
        sum / 81.0
    };
    for (name, tiles) in [("cascades", 0), ("tiles", 2)] {
        assert!(eng.renderer.set_character_shadows(tiles, 10.0));
        let rgba = render(&mut eng, 4, true);
        let (left, right) = (half_luma(&rgba, false), half_luma(&rgba, true));
        eprintln!("plank, {name}: slab left {left:.0}, right {right:.0}");
        assert!(
            right < 0.7 * left,
            "{name}: the far plank's shadow is missing ({right} vs {left})"
        );
    }

    // A static wall 0.4 m from the slab (a doorway's jamb) shades its upper left
    // through the tile's seed, and where its shadow meets the rod's nothing is
    // darker than the rod's full shadow alone (no strip shadowed twice).
    let slab_darkest = |rgba: &[u8]| {
        let (left, top) = project([SLAB_MIN[0], SLAB_MAX[1], SLAB_MAX[2]]);
        let (right, bottom) = project([SLAB_MAX[0], SLAB_MIN[1], SLAB_MAX[2]]);
        let mut min = f32::MAX;
        for py in top as u32 + 4..bottom as u32 - 4 {
            for px in left as u32 + 6..right as u32 - 6 {
                min = min.min(luma(rgba, px, py));
            }
        }
        min
    };
    for (name, tiles) in [("cascades", 0), ("tiles", 2)] {
        assert!(eng.renderer.set_character_shadows(tiles, 10.0));
        let alone = slab_darkest(&render(&mut eng, 4, false));
        let rgba = render_with(&mut eng, 4, false, true);
        let (x, y) = project([-0.17, 1.5, SLAB_MAX[2]]);
        let (open_x, open_y) = project([0.15, 1.15, SLAB_MAX[2]]);
        let (shaded, open) = (
            luma(&rgba, x as u32, y as u32),
            luma(&rgba, open_x as u32, open_y as u32),
        );
        let with_wall = slab_darkest(&rgba);
        eprintln!(
            "wall, {name}: shaded {shaded:.0}, open {open:.0}; darkest {with_wall:.0} (without the wall {alone:.0})"
        );
        assert!(
            shaded < 0.7 * open,
            "{name}: the near wall's shadow is missing ({shaded} vs {open})"
        );
        assert!(
            with_wall >= alone.min(shaded) - 6.0,
            "{name}: a strip darker than full shadow ({with_wall} vs {alone})"
        );
    }

    // A far static caster (an eave, foliage) keeps its whole soft edge: a search
    // that ends inside the penumbra cuts it off, and the seed's texels show.
    let (width, step) = eave_edge(&mut eng);
    eprintln!("eave 6 m off: edge 10-90 % {width} px, largest step {step:.2}");
    // (Metal: 23 px and 0.06; with a search that ended 15 cm off, 15 px and 0.12)
    assert!(
        width >= 19 && step < 0.09,
        "the eave's soft edge is cut off: {width} px, step {step:.2}"
    );

    // A cloth over a face in a close-up: its shadow's edge is a line, not steps.
    let stray = cloth_edge_stray(&mut eng);
    eprintln!("cloth: the shadow's edge strays {stray:.2} px from a line");
    // (Metal: 4.6 px with the tile fitted to the whole character, 1.4 fitted to the part in view)
    assert!(
        stray < 2.2,
        "the cloth's shadow edge shows the tile's texels: {stray:.2} px off a line"
    );

    // Static scenery close to a face (a doorway's edge, a branch 30 cm off): its shadow's edge is a
    // line too, not the cascades' 5 mm blocks.
    let stray = static_edge_stray(&mut eng, 0.3);
    eprintln!("static sheet 0.3 m off: the shadow's edge strays {stray:.2} px from a line");
    // (Metal: 38.2 px seeded from the cascades alone, in blocks of their texels; 1.5 drawn into the tile)
    assert!(
        stray < 2.2,
        "static scenery's shadow edge on a face shows the cascades' blocks: {stray:.2} px off a line"
    );

    // The tile follows the part in view: a moving camera must not make the shadow crawl.
    let (orbit, zoom) = edge_crawl(&mut eng);
    eprintln!(
        "cloth: the edge moves at most {orbit:.2} mm a frame in an orbit, {zoom:.2} in a zoom"
    );
    // (Metal: 0.07 and 0.02 mm with the tile fitted to the view, 0.01 to the whole character;
    // a picture pixel is 0.22 mm on the face, the tile's texel about 0.3: its size changes in steps
    // and its origin snaps to whole texels)
    assert!(
        orbit < 0.2 && zoom < 0.2,
        "the cloth's shadow crawls as the camera moves: {orbit:.2} and {zoom:.2} mm a frame"
    );

    idle_tiles_cost_nothing(&mut eng);

    // A caster out of the picture still shadows what is in it.
    let hat = hat_out_of_view(&mut eng);
    eprintln!("hat out of view: its shadow's band has {hat:.2} of the lit face's light");
    // (Metal: 0.68 in 8-bit values, sky and ambient light left in the shadow; without the hat
    // in the tile the band is lit, as the face below it)
    assert!(
        hat < 0.8,
        "the hat out of view does not shadow the face: {hat:.2}"
    );

    seed_by_cells_is_the_same_picture(&mut eng);
    coated_characters_too(&mut eng);
}

/// How many pixels of a row across the slab are in the rod's shadow: darker than halfway between
/// the row's darkest and its median. The widest of the main test's three rows.
fn rod_width(rgba: &[u8]) -> usize {
    let (left, top) = project([SLAB_MIN[0], SLAB_MAX[1], SLAB_MAX[2]]);
    let (right, bottom) = project([SLAB_MAX[0], SLAB_MIN[1], SLAB_MAX[2]]);
    let (x0, x1) = (left as u32 + 6, right as u32 - 6);
    (1..4)
        .map(|k| {
            let y = (top + (bottom - top) * k as f32 / 4.0) as u32;
            let (min, mid) = row_profile(rgba, y, x0, x1);
            let half = 0.5 * (min + mid);
            (x0..x1).filter(|&x| luma(rgba, x, y) < half).count()
        })
        .max()
        .unwrap_or(0)
}

/// A character with a layered material (here a clearcoat) takes the tiles as a plain one does: the
/// rod's shadow as dark and as narrow. It was the one opaque kind of character without them, its
/// shadow the cascades' with the tiles on or off. With the tiles off again its picture is the one
/// it had, whether it was loaded before the tiles were in use or while they were switched off.
///
/// Every picture here starts from an empty temporal history. The bounce light's probes turn their
/// rays through 16 phases, a frame each, and blend with the frames before (`ssgi_pass.rs`), and
/// the ambient occlusion keeps a history too (`hiz.rs`): of two pictures of the same scene taken
/// one after the other, the second has other rays and part of what the first one showed. Without
/// the reset two pictures with the tiles off differ by up to 3 (`idle_tiles_cost_nothing`).
fn coated_characters_too(eng: &mut EngineState) {
    // (loaded while the tiles are off, after they were in use: its pipelines come with the switch)
    assert!(eng.renderer.set_character_shadows(0, 10.0));
    cache_coated(eng, COATED_UV1);
    let shoot = |eng: &mut EngineState, handle: u64, tiles: u32| {
        assert!(eng.renderer.set_character_shadows(tiles, 10.0));
        eng.renderer.reset_temporal_history();
        let rgba = render_character(eng, handle, 4, false, false);
        assert_eq!(eng.renderer.character_shadow_tiles_drawn(), tiles.min(1));
        rgba
    };
    let plain_before = shoot(eng, HANDLE, 0);
    let plain_off = rod_darkness(&plain_before);
    let plain = shoot(eng, HANDLE, 2);
    // (the control: what the same switching changes in the plain character's picture)
    let plain_changed = difference(&plain_before, &shoot(eng, HANDLE, 0));
    let plain_gain = difference(&plain_before, &plain);
    eprintln!(
        "plain: (largest step, pixels) on and off again {plain_changed:?}, off to on {plain_gain:?}"
    );
    let (plain_on, plain_width) = (rod_darkness(&plain), rod_width(&plain));
    for (name, handle) in [("coated", COATED), ("coated, second uv", COATED_UV1)] {
        let before = shoot(eng, handle, 0);
        let noise = difference(&before, &shoot(eng, handle, 0));
        let on = shoot(eng, handle, 2);
        let after = shoot(eng, handle, 0);
        if let Some(directory) = std::env::var_os("BLOOM_KEEP_CHARACTER_TILES") {
            for (state, rgba) in [("off", &before), ("on", &on)] {
                let path = std::path::Path::new(&directory)
                    .join(format!("character-tiles-{handle:x}-{state}.png"));
                image::save_buffer(&path, rgba, W, H, image::ColorType::Rgba8).unwrap();
            }
        }
        let (dark_off, dark_on, width) = (rod_darkness(&before), rod_darkness(&on), rod_width(&on));
        eprintln!(
            "{name}: rod {dark_on:.2} with tiles, {dark_off:.2} without, {width} px wide \
             (plain: {plain_on:.2}, {plain_off:.2}, {plain_width} px)"
        );
        // (a share of the plain one's gain: the coat's own reflection of the sky is not shadowed)
        assert!(
            dark_off - dark_on > 0.7 * (plain_off - plain_on),
            "{name}: the tiles do not darken the rod's shadow as they do the plain character's"
        );
        assert!(
            width <= plain_width + 2,
            "{name}: the rod's shadow is {width} px wide, the plain character's {plain_width}"
        );
        let changed = difference(&before, &after);
        let gain = difference(&before, &on);
        eprintln!(
            "{name}: (largest step, pixels) off twice {noise:?}, on and off again {changed:?}, \
             off to on {gain:?}"
        );
        let limit = noise.0.max(plain_changed.0).max(1);
        // A tile still read after the switch would leave the picture with the tiles on, or part of
        // it: that must stand well above the limit, or the comparison after it proves nothing.
        assert!(
            gain.0 > limit.saturating_mul(4),
            "{name}: the tiles change the picture by {}, too little to tell from the limit {limit}",
            gain.0
        );
        assert!(
            changed.0 <= limit,
            "{name}: tiles on and off again change the picture by {changed:?}, against {noise:?} \
             with them off and {plain_changed:?} for the plain character"
        );
    }
}

/// The seed drawn as one quad a cascade texel gives the picture the full-tile triangle gives,
/// with the far plank (seeded) and the near wall (drawn) shading the slab.
fn seed_by_cells_is_the_same_picture(eng: &mut EngineState) {
    use bloom_shared::character_shadows::set_seed_by_cells;
    assert!(eng.renderer.set_character_shadows(2, 10.0));
    set_seed_by_cells(false);
    let triangle = render_with(eng, 4, true, true);
    assert_eq!(eng.renderer.character_shadow_seed_cells(), &[0]);
    set_seed_by_cells(true);
    let cells = render_with(eng, 4, true, true);
    let drawn = eng.renderer.character_shadow_seed_cells().to_vec();
    if let Some(directory) = std::env::var_os("BLOOM_KEEP_CHARACTER_TILES") {
        for (name, rgba) in [("seed-triangle", &triangle), ("seed-cells", &cells)] {
            let path = std::path::Path::new(&directory).join(format!("character-tiles-{name}.png"));
            image::save_buffer(&path, rgba, W, H, image::ColorType::Rgba8).unwrap();
        }
    }
    let (mut sum, mut over) = (0.0f64, 0usize);
    for (a, b) in triangle.chunks_exact(4).zip(cells.chunks_exact(4)) {
        let d = (0..3).map(|k| a[k].abs_diff(b[k])).max().unwrap_or(0);
        sum += f64::from(d);
        over += usize::from(d > 24);
    }
    let pixels = (W * H) as usize;
    let mean = sum / pixels as f64;
    eprintln!(
        "seed by cells ({drawn:?} cells): mean {mean:.4}, {:.3} % over 24",
        100.0 * over as f64 / pixels as f64
    );
    assert!(
        drawn.len() == 1 && drawn[0] > 0,
        "no seed by cells: {drawn:?}"
    );
    assert!(
        mean < 0.5 && (over as f64) < 0.005 * pixels as f64,
        "the seed by cells changes the picture: mean {mean:.4}, {over} pixels over 24"
    );
}
