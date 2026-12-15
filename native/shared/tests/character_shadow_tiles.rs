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
    assert!(eng.renderer.cache_model_if_static(
        HANDLE,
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
    assert!(eng.renderer.is_model_skinned(HANDLE));
}

fn render(eng: &mut EngineState, frames: u32) -> Vec<u8> {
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
        r.draw_model_cached_skinned(HANDLE, [0.0; 3], 1.0, [0.8, 0.7, 0.6, 1.0]);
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
    eng.renderer.set_shadows_enabled(true);
    eng.renderer.set_sun_angular_diameter(0.53);
    assert!(
        !eng.renderer.set_character_shadows(3, 10.0),
        "above the capacity"
    );

    assert!(eng.renderer.set_character_shadows(0, 10.0));
    let off = render(&mut eng, 4);
    assert!(eng.renderer.set_character_shadows(2, 10.0));
    let on = render(&mut eng, 4);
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
}
