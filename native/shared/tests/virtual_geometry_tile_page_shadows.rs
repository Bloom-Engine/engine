//! Virtual geometry casts into the character shadow tiles and the virtual
//! shadow pages (`BLOOM_VSM`) from its own clusters (issue #821).
//!
//! Each path in a process of its own (the tiles are reserved, and the shadow
//! pages chosen, once a process): the parent test runs this binary again for
//! each. In each, the same caster is drawn as an ordinary scene node and as a
//! virtual instance, and the pictures must agree within a stated tolerance;
//! a virtual model's stand-in mesh, present beside the instance, must cast
//! nothing while virtual shadows are on (and cast when they are off); and a
//! virtual instance that moves must cast where it is in the last frame.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::MaterialAlphaMode;
use bloom_shared::renderer::Vertex3D;
use bloom_shared::virtual_geometry::{GpuVirtualInstance, VirtualMeshId};
use std::sync::Arc;

#[path = "support/virtual_square.rs"]
mod square;
#[path = "support/warp.rs"]
mod warp;
use square::{difference, keep, mesh, take_rgba, vertex, QUAD, QUAD_INDICES, SIDE};

const CHILD: &str = "BLOOM_VG_TILE_PAGE_CHILD";

/// Mean difference under 0.5 of 255, and under 0.5 % of the compared pixels
/// off by more than 24 (an edge may land a texel apart).
const MEAN_TOLERANCE: f64 = 0.5;
const SHARE_TOLERANCE: f64 = 0.005;

fn engine(width: u32, height: u32) -> Option<EngineState> {
    unsafe { std::env::set_var("BLOOM_VISIBILITY_BUFFER", "shade") };
    unsafe { std::env::set_var("BLOOM_SKIP_SKY", "1") };
    if warp::virtual_geometry_skips() {
        return None;
    }
    let mut engine =
        match bloom_shared::attach::attach_headless_engine(gpu::Backends::PRIMARY, width, height) {
            Ok(engine) => engine,
            Err(error) if error.contains("no compatible adapter") => {
                eprintln!("skip: no native GPU adapter ({error})");
                return None;
            }
            Err(error) => panic!("headless renderer failed: {error}"),
        };
    engine.set_quality_fixed_timestep(Some(1.0 / 60.0));
    {
        let r = &mut engine.renderer;
        r.set_render_scale(1.0);
        r.set_taa_enabled(false);
        r.set_ssao_enabled(false);
        r.set_ssr_enabled(false);
        r.set_ssgi_enabled(false);
        r.set_bloom_enabled(false);
        r.set_motion_blur_enabled(false);
        r.set_sharpen_strength(0.0);
        r.set_auto_exposure(false);
        r.set_shadows_enabled(true);
    }
    square::enable(&mut engine.renderer).then_some(engine)
}

/// The square as an ordinary scene node with `model`, hidden.
fn ordinary_node(engine: &mut EngineState, vertices: Vec<Vertex3D>, model: [[f32; 4]; 4]) -> f64 {
    let node = engine.scene.create_node();
    engine
        .scene
        .update_geometry(node, vertices, QUAD_INDICES.to_vec());
    engine.scene.set_transform(node, model);
    engine.scene.set_visible(node, false);
    node
}

/// A stand-in mesh as a virtual model's node holds it: the square scaled by
/// `scale` (x and z) about its corner, at `model`.
fn stand_in(engine: &mut EngineState, model: [[f32; 4]; 4], scale: [f32; 2]) -> f64 {
    let node = engine.scene.create_node();
    let vertices: Vec<Vertex3D> = QUAD
        .iter()
        .map(|&p| vertex([p[0] * scale[0], 0.0, p[2] * scale[1]], [0.0, 1.0, 0.0]))
        .collect();
    engine.scene.attach_virtual_proxy(
        node,
        Arc::new(mesh(vertices, QUAD_INDICES.to_vec())),
        model,
        true,
        None,
    );
    node
}

fn instance(
    mesh: VirtualMeshId,
    model: [[f32; 4]; 4],
    previous: [[f32; 4]; 4],
) -> GpuVirtualInstance {
    GpuVirtualInstance::with_render_state(mesh, 1, model, previous, [1.0; 4])
        .expect("a valid placement")
}

/// Mean and share over 24 of the pixels where `keep` holds.
fn masked_difference(
    a: &[u8],
    b: &[u8],
    width: u32,
    keep: impl Fn(u32, u32) -> bool,
) -> (f64, f64) {
    let (mut pa, mut pb) = (Vec::new(), Vec::new());
    for (i, (x, y)) in (0..a.len() as u32 / 4)
        .map(|i| (i % width, i / width))
        .enumerate()
    {
        if keep(x, y) {
            pa.extend_from_slice(&a[i * 4..i * 4 + 4]);
            pb.extend_from_slice(&b[i * 4..i * 4 + 4]);
        }
    }
    difference(&pa, &pb, 24)
}

fn assert_close(what: &str, (mean, share): (f64, f64)) {
    assert!(
        mean < MEAN_TOLERANCE && share < SHARE_TOLERANCE,
        "{what}: mean {mean:.4}, {:.3} % of pixels over 24",
        share * 100.0
    );
}

// ---------------------------------------------------------------------------
// The character shadow tiles.

mod tiles {
    use super::*;

    pub const W: u32 = 512;
    pub const H: u32 = 512;
    const CHARACTER: u64 = 0xC4A2_0101;
    const IDENTITY: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    /// Toward the sun: from the front, above and to the left of the camera.
    const SUN: [f64; 3] = [-0.35, 0.8, 0.6];
    /// The character: a skinned slab facing the camera.
    const SLAB_MIN: [f32; 3] = [-0.25, 1.0, -0.02];
    const SLAB_MAX: [f32; 3] = [0.25, 1.6, 0.0];
    /// The caster: the square made a rod 6 mm wide and 0.5 m tall, standing
    /// 8 cm in front of the slab toward the sun (well within the tile's near
    /// reach): a still caster the tile draws at its own texels.
    pub const ROD_WIDTH: f32 = 0.006;
    const ROD_HEIGHT: f32 = 0.5;
    const ROD_Z: f32 = 0.08;
    const EYE: [f32; 3] = [0.0, 1.5, 1.6];
    const TARGET: [f32; 3] = [0.0, 1.0, 0.0];
    const FOV_DEGREES: f32 = 50.0;

    /// The square (x 0..SIDE, z 0..SIDE, facing +y) as the rod, its left edge
    /// at `x`: x scaled to the rod's width, z standing up to its height, y
    /// toward the camera.
    pub fn rod(x: f32) -> [[f32; 4]; 4] {
        [
            [ROD_WIDTH / SIDE, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, ROD_HEIGHT / SIDE, 0.0, 0.0],
            [x, 1.05, ROD_Z, 1.0],
        ]
    }

    pub const ROD_X: f32 = -0.003;

    fn push_box(vertices: &mut Vec<Vertex3D>, indices: &mut Vec<u32>, lo: [f32; 3], hi: [f32; 3]) {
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

    pub fn cache_character(engine: &mut EngineState) {
        let (mut vertices, mut indices) = (Vec::new(), Vec::new());
        push_box(&mut vertices, &mut indices, SLAB_MIN, SLAB_MAX);
        let mut slab = mesh(vertices, indices);
        slab.double_sided = false;
        slab.alpha_mode = MaterialAlphaMode::Opaque;
        assert!(engine.renderer.cache_model_if_static(CHARACTER, &[slab]));
        assert!(engine.renderer.is_model_skinned(CHARACTER));
    }

    /// Frames of the character under the sun, with `ordinary` shown or not
    /// and `instances` (one list a frame, the last repeated); the last frame.
    pub fn render(
        engine: &mut EngineState,
        frames: u32,
        ordinary: Option<f64>,
        hidden: &[f64],
        instances: &dyn Fn(u32) -> Vec<GpuVirtualInstance>,
    ) -> Vec<u8> {
        for &node in hidden {
            engine.scene.set_visible(node, false);
        }
        if let Some(node) = ordinary {
            engine.scene.set_visible(node, true);
        }
        let mut picture = None;
        for frame in 0..frames {
            engine.begin_frame();
            let r = &mut engine.renderer;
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
            r.set_joint_matrices_scaled(0x10_0001, &[IDENTITY], 1.0, [0.0; 3], 0.0, 1.0);
            r.draw_model_cached_skinned(CHARACTER, [0.0; 3], 1.0, [0.8, 0.7, 0.6, 1.0]);
            r.submit_virtual_geometry_current_view(&instances(frame), 1.0)
                .expect("the virtual submission is bounded");
            r.screenshot_requested = frame + 1 == frames;
            engine.end_frame();
            if frame + 1 == frames {
                picture = Some(take_rgba(&mut engine.renderer));
            }
        }
        if let Some(node) = ordinary {
            engine.scene.set_visible(node, false);
        }
        picture.expect("a picture")
    }

    /// Where a world point lands in the picture (pixels).
    pub fn project(p: [f32; 3]) -> (f32, f32) {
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

    /// The slab's pixels, without the rod itself (seen in front of it, in
    /// the camera's own pass, not a shadow) and a margin round it.
    pub fn slab_pixel(x: u32, y: u32) -> bool {
        let (left, top) = project([SLAB_MIN[0], SLAB_MAX[1], SLAB_MAX[2]]);
        let (right, bottom) = project([SLAB_MAX[0], SLAB_MIN[1], SLAB_MAX[2]]);
        let (rod_left, _) = project([ROD_X - 0.01, 1.3, ROD_Z]);
        let (rod_right, _) = project([ROD_X + ROD_WIDTH + 0.01, 1.3, ROD_Z]);
        let (x, y) = (x as f32, y as f32);
        x > left + 4.0
            && x < right - 4.0
            && y > top + 4.0
            && y < bottom - 4.0
            && !(x > rod_left - 4.0 && x < rod_right + 4.0)
    }

    fn luma(rgba: &[u8], x: u32, y: u32) -> f32 {
        let i = ((y * W + x) * 4) as usize;
        0.2126 * rgba[i] as f32 + 0.7152 * rgba[i + 1] as f32 + 0.0722 * rgba[i + 2] as f32
    }

    /// The rod's shadow on the slab at its darkest, as a share of the lit
    /// slab beside it: the darkest of three rows' minimum over its median,
    /// right of the rod (the sun is to the left: its shadow falls 5 cm
    /// right of it, and 11 cm lower).
    pub fn rod_shadow(rgba: &[u8]) -> f32 {
        let (right, _) = project([SLAB_MAX[0], 1.3, SLAB_MAX[2]]);
        let (rod_right, _) = project([ROD_X + ROD_WIDTH + 0.01, 1.3, ROD_Z]);
        let (x0, x1) = (rod_right as u32 + 4, right as u32 - 6);
        (0..3)
            .map(|k| {
                let (_, y) = project([0.0, 1.15 + 0.1 * k as f32, SLAB_MAX[2]]);
                let mut row: Vec<f32> = (x0..x1).map(|x| luma(rgba, x, y as u32)).collect();
                let min = row.iter().copied().fold(f32::MAX, f32::min);
                row.sort_by(f32::total_cmp);
                min / row[row.len() / 2].max(1.0)
            })
            .fold(f32::MAX, f32::min)
    }
}

fn tiles_child() {
    use tiles::*;
    assert!(bloom_shared::character_shadows::store_capacity(1));
    let Some(mut engine) = engine(W, H) else {
        return;
    };
    if !engine.renderer.set_character_shadows(1, 10.0) {
        eprintln!("skip: no character shadow tiles on this device");
        return;
    }
    cache_character(&mut engine);
    let (virtual_mesh, vertices) = square::register(&mut engine.renderer);
    let ordinary = ordinary_node(&mut engine, vertices, rod(ROD_X));
    let still = [instance(virtual_mesh, rod(ROD_X), rod(ROD_X))];
    let none = |_: u32| -> Vec<GpuVirtualInstance> { Vec::new() };
    let one = |_: u32| still.to_vec();

    let empty = render(&mut engine, 4, None, &[], &none);
    let ordinary_picture = render(&mut engine, 4, Some(ordinary), &[], &none);
    let views_before = engine.renderer.virtual_geometry_shadow_views();
    let virtual_picture = render(&mut engine, 4, None, &[], &one);
    let views_after = engine.renderer.virtual_geometry_shadow_views();
    // The cascades alone (no tile): the 6 mm rod's shadow, a few of their
    // texels, is far fainter.
    assert!(engine.renderer.set_character_shadows(0, 10.0));
    let virtual_cascades = render(&mut engine, 4, None, &[], &one);
    assert!(engine.renderer.set_character_shadows(1, 10.0));

    // A stand-in five times the rod's width beside the instance, as a
    // virtual model's node holds: nothing of it in the tile (or the
    // cascades) while the clusters cast; with virtual shadows off it casts.
    let wide = stand_in(&mut engine, rod(ROD_X - 2.0 * ROD_WIDTH), [5.0, 1.0]);
    let with_stand_in = render(&mut engine, 4, None, &[], &one);
    assert!(engine.renderer.set_virtual_geometry_shadows(false));
    let stand_in_casting = render(&mut engine, 4, None, &[], &one);
    assert!(engine.renderer.set_virtual_geometry_shadows(true));
    engine.scene.set_visible(wide, false);

    // The rod sliding 1 mm a frame toward +x: a mover, drawn into the tile
    // every frame; its last frame against the ordinary rod standing there.
    const FRAMES: u32 = 30;
    let at = |frame: u32| rod(ROD_X - 0.03 + 0.001 * frame as f32);
    let sliding = |frame: u32| {
        vec![instance(
            virtual_mesh,
            at(frame),
            at(frame.saturating_sub(1)),
        )]
    };
    let moving = render(&mut engine, FRAMES, None, &[], &sliding);
    engine.scene.set_transform(ordinary, at(FRAMES - 1));
    let standing = render(&mut engine, 4, Some(ordinary), &[], &none);

    for (name, pixels) in [
        ("tile-empty", &empty),
        ("tile-ordinary", &ordinary_picture),
        ("tile-virtual", &virtual_picture),
        ("tile-virtual-cascades", &virtual_cascades),
        ("tile-stand-in-off", &stand_in_casting),
        ("tile-moving", &moving),
        ("tile-standing", &standing),
    ] {
        keep(name, W, H, pixels);
    }

    let shadow = rod_shadow(&ordinary_picture);
    let unshadowed = rod_shadow(&empty);
    let virtual_shadow = rod_shadow(&virtual_picture);
    let cascade_shadow = rod_shadow(&virtual_cascades);
    let parity = masked_difference(&ordinary_picture, &virtual_picture, W, slab_pixel);
    let stand_in_parity = masked_difference(&virtual_picture, &with_stand_in, W, slab_pixel);
    let stand_in_off = masked_difference(&virtual_picture, &stand_in_casting, W, slab_pixel);
    // (the rod ends 1 mm left of where it stood: its own pixels stay masked)
    let moving_parity = masked_difference(&standing, &moving, W, slab_pixel);
    eprintln!(
        "tiles: rod shadow min/median ordinary {shadow:.2} (none {unshadowed:.2}), virtual \
         {virtual_shadow:.2}, virtual in the cascades alone {cascade_shadow:.2}; virtual vs \
         ordinary mean {:.4}, {:.3} %; with the stand-in {:.4}, {:.3} %; stand-in casting \
         (virtual shadows off) {:.4}, {:.3} %; moving vs standing {:.4}, {:.3} %; tile views \
         {:?} -> {:?}",
        parity.0,
        parity.1 * 100.0,
        stand_in_parity.0,
        stand_in_parity.1 * 100.0,
        stand_in_off.0,
        stand_in_off.1 * 100.0,
        moving_parity.0,
        moving_parity.1 * 100.0,
        views_before,
        views_after,
    );
    assert!(
        shadow < 0.8 && unshadowed > 0.9,
        "the ordinary rod's shadow is missing on the slab: {shadow:.2} (none {unshadowed:.2})"
    );
    assert!(
        views_after[0] > views_before[0],
        "no virtual-geometry view was drawn into the tile"
    );
    assert_close("tiles: virtual vs ordinary", parity);
    assert!(
        virtual_shadow < cascade_shadow,
        "the tile's virtual shadow is no darker than the cascades' ({virtual_shadow:.2} vs \
         {cascade_shadow:.2}): the clusters are not drawn at the tile's texels"
    );
    assert_close(
        "tiles: the stand-in casts while the clusters do",
        stand_in_parity,
    );
    assert!(
        stand_in_off.1 > 0.01,
        "with virtual shadows off the stand-in should cast its wider shadow"
    );
    assert_close(
        "tiles: the moving rod against the rod standing there",
        moving_parity,
    );
}

// ---------------------------------------------------------------------------
// The virtual shadow pages.

mod pages {
    use super::*;

    pub const SIZE: u32 = 160;
    /// The square, 4 m up, its corner here (out of the camera's view).
    const HEIGHT: f32 = 4.0;
    const CORNER: [f32; 2] = [-0.75, -0.75];
    /// Light from +x at 45 degrees: the shadow falls 4 m toward -x.
    const SUN: [f64; 3] = [1.0, 1.0, 0.0];
    /// A shadowed point light 8 m up at x = 2: the shadow falls around x = -2.
    const LAMP: [f32; 3] = [2.0, 8.0, 0.0];

    pub fn caster(dx: f32) -> [[f32; 4]; 4] {
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [CORNER[0] + dx, HEIGHT, CORNER[1], 1.0],
        ]
    }

    #[derive(Clone, Copy, PartialEq)]
    pub enum Light {
        Sun,
        Lamp,
    }

    pub fn ground(engine: &mut EngineState) -> f64 {
        let ground = engine.scene.create_node();
        engine.scene.update_geometry(
            ground,
            [[-6.0, -6.0], [6.0, -6.0], [6.0, 6.0], [-6.0, 6.0]]
                .iter()
                .map(|p| vertex([p[0], 0.0, p[1]], [0.0, 1.0, 0.0]))
                .collect(),
            vec![0, 2, 1, 0, 3, 2],
        );
        engine.scene.set_material_color(ground, 0.8, 0.8, 0.8, 1.0);
        ground
    }

    /// The square made the ground: 12 m a side, centred under the camera.
    pub fn floor() -> [[f32; 4]; 4] {
        [
            [12.0 / SIDE, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 12.0 / SIDE, 0.0],
            [-6.0, 0.0, -6.0, 1.0],
        ]
    }

    /// The ground where the shadow falls, from straight above; the last of
    /// `frames` frames.
    pub fn render(
        engine: &mut EngineState,
        light: Light,
        frames: u32,
        ordinary: Option<f64>,
        instances: &dyn Fn(u32) -> Vec<GpuVirtualInstance>,
    ) -> Vec<u8> {
        if let Some(node) = ordinary {
            engine.scene.set_visible(node, true);
        }
        let shadow_x = match light {
            Light::Sun => CORNER[0] + SIDE * 0.5 - HEIGHT,
            Light::Lamp => -2.0,
        };
        let mut picture = None;
        for frame in 0..frames {
            engine.begin_frame();
            let r = &mut engine.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 1.0);
            r.begin_mode_3d(
                shadow_x, 3.0, 0.001, shadow_x, 0.0, 0.0, 0.0, 0.0, -1.0, 70.0, 0.0,
            );
            match light {
                Light::Sun => {
                    r.set_ambient_light(255.0, 255.0, 255.0, 0.15);
                    r.set_directional_light(SUN[0], SUN[1], SUN[2], 255.0, 255.0, 255.0, 1.0);
                }
                Light::Lamp => {
                    r.set_ambient_light(255.0, 255.0, 255.0, 0.05);
                    r.set_directional_light(0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                    assert!(
                        r.add_shadowed_point_light(
                            LAMP[0], LAMP[1], LAMP[2], 20.0, 1.0, 1.0, 1.0, 120.0
                        ),
                        "the shadowed lamp is admitted to the shadow pages"
                    );
                }
            }
            r.submit_virtual_geometry_current_view(&instances(frame), 1.0)
                .expect("the virtual submission is bounded");
            r.screenshot_requested = frame + 1 == frames;
            engine.end_frame();
            if frame + 1 == frames {
                picture = Some(take_rgba(&mut engine.renderer));
            }
        }
        if let Some(node) = ordinary {
            engine.scene.set_visible(node, false);
        }
        picture.expect("a picture")
    }
}

fn pages_child() {
    use pages::*;
    let Some(mut engine) = engine(SIZE, SIZE) else {
        return;
    };
    let report: serde_json::Value =
        serde_json::from_str(&engine.renderer.renderer_capability_report_json())
            .expect("capability report");
    eprintln!(
        "virtual shadow pages: {}",
        report
            .get("virtual_shadows")
            .map_or("?".into(), |v| v.to_string())
    );
    let ground_node = ground(&mut engine);
    let (virtual_mesh, vertices) = square::register(&mut engine.renderer);
    let ordinary = ordinary_node(&mut engine, vertices, caster(0.0));
    let still = [instance(virtual_mesh, caster(0.0), caster(0.0))];
    let none = |_: u32| -> Vec<GpuVirtualInstance> { Vec::new() };
    let one = |_: u32| still.to_vec();

    for light in [Light::Sun, Light::Lamp] {
        let (name, frames) = match light {
            Light::Sun => ("sun", 8),
            Light::Lamp => ("lamp", 12),
        };
        let empty = render(&mut engine, light, frames, None, &none);
        let ordinary_picture = render(&mut engine, light, frames, Some(ordinary), &none);
        let views_before = engine.renderer.virtual_geometry_shadow_views();
        let virtual_picture = render(&mut engine, light, frames, None, &one);
        let views_after = engine.renderer.virtual_geometry_shadow_views();
        // A stand-in twice the square's size, as a virtual model's node holds.
        let mut model = caster(0.0);
        model[3][0] -= SIDE * 0.5;
        model[3][2] -= SIDE * 0.5;
        let wide = stand_in(&mut engine, model, [2.0, 2.0]);
        let with_stand_in = render(&mut engine, light, frames, None, &one);
        assert!(engine.renderer.set_virtual_geometry_shadows(false));
        let stand_in_casting = render(&mut engine, light, frames, None, &one);
        assert!(engine.renderer.set_virtual_geometry_shadows(true));
        engine.scene.set_visible(wide, false);
        for (picture, pixels) in [
            ("empty", &empty),
            ("ordinary", &ordinary_picture),
            ("virtual", &virtual_picture),
            ("stand-in-off", &stand_in_casting),
        ] {
            keep(&format!("pages-{name}-{picture}"), SIZE, SIZE, pixels);
        }
        let shadow = difference(&empty, &ordinary_picture, 24);
        let parity = difference(&ordinary_picture, &virtual_picture, 24);
        let stand_in_parity = difference(&virtual_picture, &with_stand_in, 24);
        let stand_in_off = difference(&virtual_picture, &stand_in_casting, 24);
        eprintln!(
            "pages, {name}: ordinary vs no caster {:.2} % of pixels; virtual vs ordinary mean \
             {:.4}, {:.3} %; with the stand-in {:.4}, {:.3} %; stand-in casting (virtual shadows \
             off) {:.2} %; page views {views_before:?} -> {views_after:?}",
            shadow.1 * 100.0,
            parity.0,
            parity.1 * 100.0,
            stand_in_parity.0,
            stand_in_parity.1 * 100.0,
            stand_in_off.1 * 100.0,
        );
        assert!(
            shadow.1 > 0.05,
            "{name}: the ordinary caster's shadow is missing"
        );
        assert!(
            views_after[1] > views_before[1],
            "{name}: no virtual-geometry view was drawn into a shadow page"
        );
        assert_close(&format!("pages, {name}: virtual vs ordinary"), parity);
        assert_close(
            &format!("pages, {name}: the stand-in casts while the clusters do"),
            stand_in_parity,
        );
        assert!(
            stand_in_off.1 > 0.02,
            "{name}: with virtual shadows off the stand-in should cast its larger shadow"
        );
    }

    // The square sliding 2 cm a frame under the sun: a mover, in the pages
    // redrawn every frame; its last frame against the square standing there.
    const FRAMES: u32 = 40;
    let at = |frame: u32| caster(0.02 * frame as f32);
    let sliding = |frame: u32| {
        vec![instance(
            virtual_mesh,
            at(frame),
            at(frame.saturating_sub(1)),
        )]
    };
    let moving = render(&mut engine, Light::Sun, FRAMES, None, &sliding);
    engine.scene.set_transform(ordinary, at(FRAMES - 1));
    let standing = render(&mut engine, Light::Sun, 8, Some(ordinary), &none);
    keep("pages-moving", SIZE, SIZE, &moving);
    keep("pages-standing", SIZE, SIZE, &standing);
    let moving_parity = difference(&standing, &moving, 24);
    eprintln!(
        "pages, moving vs standing: mean {:.4}, {:.3} %",
        moving_parity.0,
        moving_parity.1 * 100.0
    );
    assert_close(
        "pages: the moving square against the square standing there",
        moving_parity,
    );

    // Virtual instances are receivers: with the ordinary ground hidden, the
    // pages follow the camera's centre (no receiver); with a virtual ground
    // in its place, they are marked from its bounds, as from the ordinary
    // ground's.
    engine.scene.set_visible(ground_node, false);
    engine.scene.set_visible(ordinary, false);
    let marking = |engine: &EngineState| {
        let report: serde_json::Value =
            serde_json::from_str(&engine.renderer.renderer_capability_report_json())
                .expect("capability report");
        let pages = &report["runtime_support"]["virtual_shadows"];
        let backend = find(pages, "receiver_marking_backend")
            .and_then(|v| v.as_str())
            .unwrap_or("?")
            .to_string();
        let receivers = find(pages, "receiver_bounds_count")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        (backend, receivers)
    };
    render(&mut engine, Light::Sun, 4, None, &none);
    let (backend_none, receivers_none) = marking(&engine);
    let floor = [instance(virtual_mesh, floor(), floor())];
    let floor_picture = render(&mut engine, Light::Sun, 4, None, &|_| floor.to_vec());
    keep("pages-virtual-ground", SIZE, SIZE, &floor_picture);
    let (backend_floor, receivers_floor) = marking(&engine);
    eprintln!(
        "pages, receivers: none {backend_none} ({receivers_none}); virtual ground \
         {backend_floor} ({receivers_floor})"
    );
    assert_eq!(
        (backend_none.as_str(), receivers_none),
        ("center-fallback", 0),
        "with no receiver the pages follow the camera"
    );
    assert!(
        receivers_floor >= 1 && backend_floor != "center-fallback",
        "the virtual ground marks no page: {backend_floor} ({receivers_floor} receivers)"
    );
}

/// The first value named `key` anywhere in `value`.
fn find<'a>(value: &'a serde_json::Value, key: &str) -> Option<&'a serde_json::Value> {
    match value {
        serde_json::Value::Object(map) => map
            .get(key)
            .or_else(|| map.values().find_map(|v| find(v, key))),
        serde_json::Value::Array(items) => items.iter().find_map(|v| find(v, key)),
        _ => None,
    }
}

/// In a child process: the path named by `BLOOM_VG_TILE_PAGE_CHILD`.
#[test]
fn tile_page_child() {
    match std::env::var(CHILD).as_deref() {
        Ok("tiles") => tiles_child(),
        Ok("pages") => pages_child(),
        _ => {}
    }
}

#[test]
fn virtual_geometry_casts_into_the_character_tiles_and_the_shadow_pages() {
    if std::env::var_os(CHILD).is_some() {
        return;
    }
    let exe = std::env::current_exe().expect("the test binary");
    for (path, vsm) in [("tiles", false), ("pages", true)] {
        let mut command = std::process::Command::new(&exe);
        command
            .args([
                "--exact",
                "tile_page_child",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, path);
        if vsm {
            command.env("BLOOM_VSM", "1");
        } else {
            command.env_remove("BLOOM_VSM");
        }
        let output = command.output().expect("run the test binary");
        let log = String::from_utf8_lossy(&output.stdout).into_owned()
            + &String::from_utf8_lossy(&output.stderr);
        println!("--- {path}\n{log}");
        assert!(output.status.success(), "{path} failed");
        assert!(log.contains("1 passed"), "{path} did not run");
    }
}
