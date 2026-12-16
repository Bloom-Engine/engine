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
use bloom_shared::models::{MaterialAlphaMode, MeshData};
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
// a static plate 1 cm in front of the slab's lower left (a hood's edge or a door
// frame at a cheek): over x PLATE_X0..PLATE_X1, y PLATE_Y0..PLATE_Y1
const PLATE: u64 = 0xC4A2_0004;
const PLATE_GAP: f32 = 0.01;
const PLATE_X0: f32 = -0.24;
const PLATE_X1: f32 = -0.06;
const PLATE_Y0: f32 = 1.05;
const PLATE_Y1: f32 = 1.2;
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
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    push_box(&mut vertices, &mut indices, SLAB_MIN, SLAB_MAX);
    push_box(
        &mut vertices,
        &mut indices,
        [-ROD_HALF_WIDTH, 1.0, ROD_Z - ROD_HALF_WIDTH],
        [ROD_HALF_WIDTH, 1.75, ROD_Z + ROD_HALF_WIDTH],
    );
    cache_boxes(eng, HANDLE, vertices, indices);
    assert!(eng.renderer.is_model_skinned(HANDLE));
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

fn cache_plate(eng: &mut EngineState) {
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    push_box(
        &mut vertices,
        &mut indices,
        [PLATE_X0, PLATE_Y0, SLAB_MAX[2] + PLATE_GAP],
        [PLATE_X1, PLATE_Y1, SLAB_MAX[2] + PLATE_GAP + 0.002],
    );
    for v in vertices.iter_mut() {
        v.weights = [0.0; 4];
    }
    cache_boxes(eng, PLATE, vertices, indices);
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
    assert!(eng.renderer.cache_model_if_static(
        handle,
        &[MeshData {
            material_name: None,
            vertices: vertices.into(),
            secondary_tex_coords: None,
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
            layered_pbr: Default::default(),
            morph: None,
        }]
    ));
}

fn render(eng: &mut EngineState, frames: u32, plank: bool) -> Vec<u8> {
    render_with(eng, frames, plank, false, false)
}

fn render_with(
    eng: &mut EngineState,
    frames: u32,
    plank: bool,
    wall: bool,
    plate: bool,
) -> Vec<u8> {
    render_lit(eng, frames, plank, wall, plate, SUN)
}

fn render_lit(
    eng: &mut EngineState,
    frames: u32,
    plank: bool,
    wall: bool,
    plate: bool,
    sun: [f64; 3],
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
        r.set_directional_light(sun[0], sun[1], sun[2], 255.0, 245.0, 230.0, 3.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.15);
        r.draw_plane(0.0, 0.0, 0.0, 12.0, 12.0, 0.6, 0.55, 0.5, 1.0);
        r.set_joint_matrices_scaled(0x10_0001, &[IDENTITY], 1.0, [0.0; 3], 0.0, 1.0);
        r.draw_model_cached_skinned(HANDLE, [0.0; 3], 1.0, [0.8, 0.7, 0.6, 1.0]);
        if plank {
            r.draw_model_cached(PLANK, [0.0; 3], 1.0, [0.5, 0.5, 0.5, 1.0]);
        }
        if wall {
            r.draw_model_cached(WALL, [0.0; 3], 1.0, [0.5, 0.5, 0.5, 1.0]);
        }
        if plate {
            r.draw_model_cached(PLATE, [0.0; 3], 1.0, [0.5, 0.5, 0.5, 1.0]);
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
    cache_plate(&mut eng);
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

    // A static wall 0.4 m from the slab (a doorway's jamb, within the tile's
    // reach for static casters) shades its upper left, and where its shadow meets the rod's nothing is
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
        let rgba = render_with(&mut eng, 4, false, true, false);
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

    // A static plate 1 cm in front of the slab: the seed alone (cascade texels,
    // pushed back two of them) loses a contact that close or blocks its edge;
    // drawn into the tile, its shadow is there and its edge sharp. A low sun
    // from the left, so that the shadow of the plate's right edge falls 2 cm to
    // the right of it, where the camera sees the slab; measured along a row.
    const LOW_SUN: [f64; 3] = [-0.9, 0.1, 0.42];
    let shift = |c: usize| (LOW_SUN[c] / LOW_SUN[2]) as f32 * PLATE_GAP;
    let edge_x = PLATE_X1 - shift(0);
    let row_y = 0.5 * (PLATE_Y0 + PLATE_Y1) - shift(1);
    for (name, tiles) in [("cascades", 0), ("tiles", 2)] {
        assert!(eng.renderer.set_character_shadows(tiles, 10.0));
        let rgba = render_lit(&mut eng, 4, false, false, true, LOW_SUN);
        let at = |x: f32| project([x, row_y, SLAB_MAX[2]]);
        let py = at(edge_x).1 as u32;
        let shade = luma(&rgba, at(0.5 * (PLATE_X1 + edge_x)).0 as u32, py);
        let lit = luma(&rgba, at(edge_x + 0.04).0 as u32, py);
        // the 10-90 % width of the edge, in pixels (about 3 mm each)
        let (ex0, ex1) = (at(PLATE_X1 + 0.003).0 as u32, at(edge_x + 0.03).0 as u32);
        let level = |x: u32| (luma(&rgba, x, py) - shade) / (lit - shade).max(1.0);
        let first = (ex0..ex1).find(|&x| level(x) > 0.1);
        let last = (ex0..ex1).rev().find(|&x| level(x) < 0.9);
        let width = match (first, last) {
            (Some(a), Some(b)) => b as f32 - a as f32 + 1.0,
            _ => f32::NAN,
        };
        eprintln!(
            "plate 1 cm off, {name}: shadow {shade:.0}, lit {lit:.0}, edge 10-90 % {width} px"
        );
        if let Some(directory) = std::env::var_os("BLOOM_KEEP_CHARACTER_TILES") {
            let path =
                std::path::Path::new(&directory).join(format!("character-tiles-plate-{name}.png"));
            image::save_buffer(&path, &rgba, W, H, image::ColorType::Rgba8).unwrap();
        }
        if tiles > 0 {
            assert!(
                shade < 0.7 * lit,
                "{name}: the shadow of a static plate 1 cm off the face is missing ({shade} vs {lit})"
            );
            assert!(
                width <= 3.0,
                "{name}: the plate's shadow edge is {width} px wide"
            );
        }
    }
}
