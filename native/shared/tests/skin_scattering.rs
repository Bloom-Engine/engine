//! Skin scattering against the engine itself: where the light on skin does not change over
//! millimetres the two passes add exactly nothing, and across a shadow edge they carry red
//! farther than green and green farther than blue. (The comparison with a path tracer is
//! tests/skin_reference.rs and tools/skin_reference.)

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D};

pub const SIZE: u32 = 256;
const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

pub fn engine() -> Option<EngineState> {
    // Both are settled once per process, before its first device: the tests of this binary run
    // on several threads, and each builds an engine. The first to come here reserves, the others
    // wait for it and see what it got (a second call would be refused as late, rightly).
    static RESERVED: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    let (tiles, scattering) = *RESERVED.get_or_init(|| {
        (
            bloom_shared::character_shadows::store_capacity(1),
            bloom_shared::renderer::skin_scattering::store_requested(true),
        )
    });
    assert!(tiles, "one character shadow tile was reserved");
    assert!(scattering, "the skin's scattering target was reserved");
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
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    r.set_ssao_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    r.set_env_intensity(0.0);
    r.set_aerial_perspective_strength(0.0);
    r.set_shadows_enabled(true);
    r.set_shadow_distance(6.0);
    r.set_vertex_occlusion(true);
    r.set_sun_angular_diameter(0.0);
    Some(eng)
}

fn push_box(v: &mut Vec<Vertex3D>, idx: &mut Vec<u32>, c: [f32; 3], s: [f32; 3], colour: f32) {
    let lo: [f32; 3] = std::array::from_fn(|i| c[i] - s[i] / 2.0);
    let hi: [f32; 3] = std::array::from_fn(|i| c[i] + s[i] / 2.0);
    for (axis, sign) in [
        (0, -1.0f32),
        (0, 1.0),
        (1, -1.0),
        (1, 1.0),
        (2, -1.0),
        (2, 1.0),
    ] {
        let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
        let base = v.len() as u32;
        let mut n = [0.0f32; 3];
        n[axis] = sign;
        for (i, j) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
            let mut p = [0.0f32; 3];
            p[axis] = if sign > 0.0 { hi[axis] } else { lo[axis] };
            p[a] = if i == 0 { lo[a] } else { hi[a] };
            p[b] = if j == 0 { lo[b] } else { hi[b] };
            v.push(Vertex3D {
                position: p,
                normal: n,
                color: [colour, colour, colour, 0.998],
                uv: [0.0; 2],
                joints: [0.0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
        if sign > 0.0 {
            idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        } else {
            idx.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
        }
    }
}

fn mesh(name: Option<&str>, vertices: Vec<Vertex3D>, indices: Vec<u32>) -> MeshData {
    MeshData {
        material_name: name.map(Into::into),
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
        roughness_factor: 0.45,
        emissive_factor: [0.0; 3],
        alpha_mode: MaterialAlphaMode::Opaque,
        alpha_cutoff: 0.0,
        alpha_coverage_mips: false,
        double_sided: false,
        transmission: Default::default(),
        layered_pbr: Default::default(),
        texture_params: Default::default(),
        morph: None,
    }
}

/// A thin bar 5 cm over the slab: its shadow crosses the middle of the picture.
pub const BAR: ([f32; 3], [f32; 3]) = ([-0.05, 0.0, 0.05], [0.02, 0.8, 0.002]);
/// The long lens 4 m away that sees 6 cm of the slab: eye height and field of view.
pub const LONG_LENS: (f32, f32) = (4.0, 0.859421);

/// A skin slab 20 cm square under a 45 degree sun; with `bar` (centre, size), a grey box
/// over it, drawn after it.
pub fn cache_scene(eng: &mut EngineState, handle: u64, bar: Option<([f32; 3], [f32; 3])>) {
    let (mut sv, mut si) = (Vec::new(), Vec::new());
    push_box(&mut sv, &mut si, [0.0, 0.0, -0.01], [0.2, 0.2, 0.02], 1.0);
    let mut meshes = vec![mesh(Some("flat_test_skin"), sv, si)];
    if let Some((centre, size)) = bar {
        let (mut bv, mut bi) = (Vec::new(), Vec::new());
        push_box(&mut bv, &mut bi, centre, size, 0.6);
        meshes.push(mesh(None, bv, bi));
    }
    assert!(eng.renderer.cache_model_if_static(handle, &meshes));
}

/// The HDR scene as linear floats, rows from the bottom.
pub fn render(eng: &mut EngineState, handle: u64, tag: &str, eye_z: f32, fov: f32) -> Vec<f32> {
    render_lit(eng, handle, tag, eye_z, fov, 3.0, 0.0)
}

/// The same under a sun of `sun` and a uniform sky of `sky`.
pub fn render_lit(
    eng: &mut EngineState,
    handle: u64,
    tag: &str,
    eye_z: f32,
    fov: f32,
    sun: f64,
    sky: f64,
) -> Vec<f32> {
    render_under(eng, handle, None, false, tag, eye_z, fov, sun, sky)
}

/// The same with a static model `leaf` drawn too (scenery: it is in no character's tile but by the
/// cascade's depth).
#[allow(clippy::too_many_arguments)]
pub fn render_under(
    eng: &mut EngineState,
    handle: u64,
    leaf: Option<u64>,
    env_light: bool,
    tag: &str,
    eye_z: f32,
    fov: f32,
    sun: f64,
    sky: f64,
) -> Vec<f32> {
    capture_hdr(eng, tag, |r, _| {
        r.begin_mode_3d(0.0, 0.0, eye_z, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, fov, 0.0);
        r.set_directional_light(-0.70710678, 0.0, 0.70710678, 255.0, 255.0, 255.0, sun);
        r.set_ambient_light(255.0, 255.0, 255.0, sky);
        // (image-based light is what the forward guess at a shaded point's sky scales)
        r.set_env_intensity(if leaf.is_some() || env_light {
            1.0
        } else {
            0.0
        });
        r.set_character_shadows(1, 20.0);
        r.set_joint_matrices_scaled(0x10_0001, &[IDENTITY], 1.0, [0.0; 3], 0.0, 1.0);
        r.draw_model_cached_skinned(handle, [0.0; 3], 1.0, [0.8, 0.52, 0.42, 1.0]);
        if let Some(leaf) = leaf {
            r.draw_model_cached(leaf, [0.0; 3], 1.0, [0.5, 0.5, 0.5, 1.0]);
        }
    })
}

fn capture_hdr(
    eng: &mut EngineState,
    tag: &str,
    mut draw: impl FnMut(&mut Renderer, u32),
) -> Vec<f32> {
    let dir = std::env::temp_dir().join(format!(
        "bloom-skin-scattering-{}-{tag}",
        std::process::id()
    ));
    let frames = 6;
    for f in 0..frames {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        draw(r, f);
        if f + 1 == frames {
            r.screenshot_requested = true;
            r.pending_quality_capture_dir = Some(dir.to_string_lossy().into_owned());
        }
        eng.end_frame();
    }
    let data = std::fs::read(dir.join("hdr-scene.pfm")).expect("HDR capture");
    let _ = std::fs::remove_dir_all(&dir);
    let mut parts = data.splitn(4, |b| *b == b'\n');
    assert_eq!(parts.next(), Some(&b"PF"[..]));
    assert_eq!(
        parts.next(),
        Some(format!("{SIZE} {SIZE}").as_bytes()),
        "capture size"
    );
    parts.next();
    parts
        .next()
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

#[test]
fn the_passes_add_nothing_to_evenly_lit_skin_and_spread_a_shadow_edge_by_colour() {
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    assert!(eng
        .renderer
        .set_skin_material_profile("flat_test_skin", [0.5, 0.2, 0.1]));
    assert!(eng
        .renderer
        .set_skin_scattering([3.67, 1.37, 0.68], [0.8, 0.52, 0.42]));
    assert_eq!(
        eng.renderer.skin_scattering_target_bytes(),
        2 * 8 * (SIZE * SIZE) as u64
    );
    cache_scene(&mut eng, 0x5CA7_0001, None);
    cache_scene(&mut eng, 0x5CA7_0002, Some(BAR));

    // evenly lit: bit for bit what the skin's own shading wrote
    eng.renderer.set_skin_scattering_spread(false);
    let plain = render(
        &mut eng,
        0x5CA7_0001,
        "flat-unspread",
        LONG_LENS.0,
        LONG_LENS.1,
    );
    eng.renderer.set_skin_scattering_spread(true);
    let spread = render(
        &mut eng,
        0x5CA7_0001,
        "flat-spread",
        LONG_LENS.0,
        LONG_LENS.1,
    );
    assert!(
        plain.iter().all(|v| *v > 0.1),
        "the slab fills the picture, lit"
    );
    let differing = plain
        .iter()
        .zip(&spread)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let worst = plain
        .iter()
        .zip(&spread)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "evenly lit: {differing} of {} values differ, by at most {worst:e}; centre {:?} / {:?}",
        plain.len(),
        &plain[(SIZE / 2 * SIZE + SIZE / 2) as usize * 3..][..3],
        &spread[(SIZE / 2 * SIZE + SIZE / 2) as usize * 3..][..3],
    );
    assert_eq!(differing, 0, "the passes changed evenly lit skin");

    // a shadow edge: light in the shadow beside it, red farthest; none of it without the passes
    eng.renderer.set_skin_scattering_spread(false);
    let hard = render(
        &mut eng,
        0x5CA7_0002,
        "edge-unspread",
        LONG_LENS.0,
        LONG_LENS.1,
    );
    eng.renderer.set_skin_scattering_spread(true);
    let soft = render(
        &mut eng,
        0x5CA7_0002,
        "edge-spread",
        LONG_LENS.0,
        LONG_LENS.1,
    );
    // the middle row; the shadow spans x = -11..+11 mm of the 60 mm across, lit to its left
    let row = |image: &[f32], x: u32| -> [f32; 3] {
        let i = ((SIZE / 2 * SIZE + x) * 3) as usize;
        [image[i], image[i + 1], image[i + 2]]
    };
    let px = |mm: f32| ((mm + 30.0) / 60.0 * SIZE as f32) as u32;
    let lit = row(&soft, px(-25.0));
    if std::env::var_os("BLOOM_SKIN_SCATTERING_ROW").is_some() {
        for x in (0..SIZE).step_by(4) {
            eprintln!("{x:4} {:?} {:?}", row(&hard, x), row(&soft, x));
        }
    }
    // in the shadow's left half, how many pixels (0.23 mm each) hold over 0.1 % of the lit level
    let reach = |image: &[f32], c: usize| -> usize {
        (px(-10.5)..px(0.0))
            .filter(|x| row(image, *x)[c] > 0.001 * lit[c])
            .count()
    };
    let (r, g, b) = (reach(&soft, 0), reach(&soft, 1), reach(&soft, 2));
    assert!(
        r > g && g >= b,
        "reach into the shadow, pixels: {r} {g} {b}"
    );
    assert!(
        reach(&hard, 0) < r,
        "without the passes red reaches as far: {} {r}",
        reach(&hard, 0)
    );
    // and the light is moved, not made: summed over the row the passes change red by under 1 %
    let total = |image: &[f32]| -> f32 { (0..SIZE).map(|x| row(image, x)[0]).sum() };
    let (before, after) = (total(&hard), total(&soft));
    assert!(
        (after / before - 1.0).abs() < 0.01,
        "red along the row: {before} without, {after} with"
    );
}

/// What lies close over skin takes sky from it (shaders/common/skin_contact.wgsl): beside the edge
/// of a sheet 8 mm up, half a height out, skin keeps 0.73 of a uniform sky (Cycles: 0.72 to 0.74;
/// tools/skin_reference, cloth_over_skin_8mm). With nothing over it, it keeps all of it.
#[test]
fn a_sheet_over_skin_takes_sky_from_it_and_bare_skin_keeps_all() {
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    assert!(eng
        .renderer
        .set_skin_material_profile("flat_test_skin", [0.5, 0.2, 0.1]));
    assert!(eng
        .renderer
        .set_skin_scattering([3.67, 1.37, 0.68], [0.8, 0.52, 0.42]));
    cache_scene(&mut eng, 0x5CA7_0011, None);
    // the sheet covers x < 0, its lower face 8 mm over the slab
    cache_scene(
        &mut eng,
        0x5CA7_0012,
        Some(([-0.2, 0.0, 0.00825], [0.4, 0.8, 0.0005])),
    );
    // a uniform sky and next to no sun (the tile is the sun's)
    let (sun, sky) = (0.0001, 1.0);
    let bare = render_lit(
        &mut eng,
        0x5CA7_0011,
        "sky-bare",
        LONG_LENS.0,
        LONG_LENS.1,
        sun,
        sky,
    );
    let under = render_lit(
        &mut eng,
        0x5CA7_0012,
        "sky-sheet",
        LONG_LENS.0,
        LONG_LENS.1,
        sun,
        sky,
    );
    let px = |mm: f32| ((mm + 30.0) / 60.0 * SIZE as f32) as u32;
    // the mean over a patch 9 pixels square on the middle row (the taps' disc is turned per pixel)
    let at = |image: &[f32], mm: f32| -> f32 {
        let (cx, cy) = (px(mm), SIZE / 2);
        let mut sum = 0.0;
        for y in cy - 4..=cy + 4 {
            for x in cx - 4..=cx + 4 {
                sum += image[((y * SIZE + x) * 3) as usize];
            }
        }
        sum / 81.0
    };
    // bare skin: one value over the whole picture, so nothing was taken anywhere
    let (lo, hi) = bare
        .chunks_exact(3)
        .fold((f32::MAX, f32::MIN), |(lo, hi), p| {
            (lo.min(p[0]), hi.max(p[0]))
        });
    assert!(
        lo > 0.1 && lo.to_bits() == hi.to_bits(),
        "bare skin: {lo} to {hi}"
    );
    // beside the sheet: 0.73 at half a height, 0.86 at one, 0.95 at two (Cycles +- 0.07)
    for (mm, want) in [(4.0, 0.73), (8.0, 0.86), (16.0, 0.95)] {
        let seen = at(&under, mm) / at(&bare, mm);
        assert!(
            (seen - want).abs() <= 0.07,
            "{mm} mm from the sheet's edge: {seen} of the sky, Cycles {want}"
        );
    }
}

/// Scenery far toward the sun (a leaf 1 m off) reaches the tile at the cascade's coarser texels and
/// stands there for the cloth under it. A tap that finds it is left out, so beside the sheet the
/// skin under the leaf's shadow stays as it is next to it: no step along the leaf's texels (there
/// was one of 0.056 when a single texel decided whether the forward guess applies).
#[test]
fn a_leaf_far_toward_the_sun_prints_no_step_on_skin_beside_a_sheet() {
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    assert!(eng
        .renderer
        .set_skin_material_profile("flat_test_skin", [0.5, 0.2, 0.1]));
    assert!(eng
        .renderer
        .set_skin_scattering([3.67, 1.37, 0.68], [0.8, 0.52, 0.42]));
    cache_scene(
        &mut eng,
        0x5CA7_0022,
        Some(([-0.2, 0.0, 0.00825], [0.4, 0.8, 0.0005])),
    );
    // 1 m toward the sun from 4 mm beside the sheet's edge; its shadow is a strip 1 cm wide
    let (mut v, mut i) = (Vec::new(), Vec::new());
    let centre = [0.004 - 0.70710678, 0.0, 0.70710678];
    push_box(&mut v, &mut i, centre, [0.03, 0.01, 0.002], 0.5);
    assert!(eng
        .renderer
        .cache_model_if_static(0x5CA7_0023, &[mesh(None, v, i)]));
    let (z, fov) = LONG_LENS;
    let open = render_under(
        &mut eng,
        0x5CA7_0022,
        None,
        true,
        "leaf-0",
        z,
        fov,
        0.0001,
        1.0,
    );
    let leaf = render_under(
        &mut eng,
        0x5CA7_0022,
        Some(0x5CA7_0023),
        true,
        "leaf-1",
        z,
        fov,
        0.0001,
        1.0,
    );
    let px = |mm: f32| ((mm + 30.0) / 60.0 * SIZE as f32) as u32;
    // 4 mm beside the edge (in the sheet's shadow), along the edge across the leaf's strip
    let at = |image: &[f32], y_mm: f32| -> f32 {
        let (cx, cy) = (px(4.0), px(y_mm));
        let mut sum = 0.0;
        for y in cy - 2..=cy + 2 {
            for x in cx - 4..=cx + 4 {
                sum += image[((y * SIZE + x) * 3) as usize];
            }
        }
        sum / 45.0
    };
    let level = at(&open, 0.0);
    assert!(level > 0.1, "{level}");
    let mut seen_leaf = false;
    for step in -12..12 {
        let (y0, y1) = (step as f32, step as f32 + 2.0);
        let (a, b) = (at(&leaf, y0) / level, at(&leaf, y1) / level);
        assert!(
            (a - b).abs() < 0.035,
            "a step of {} between {y0} and {y1} mm along the edge",
            a - b
        );
        let moved = a - at(&open, y0) / level;
        assert!(moved.abs() < 0.10, "{moved} under the leaf at {y0} mm");
        seen_leaf |= moved.abs() > 0.02;
    }
    // (the leaf is in the tile: without it this test would say nothing)
    assert!(seen_leaf, "the leaf did not reach the tile");
}

#[test]
fn fading_cloth_blocks_skin_scattering_under_an_orthographic_camera() {
    use bloom_shared::models::SkinLodPlacement::{Always, Only};
    use std::sync::Arc;
    let Some(mut eng) = engine() else { return };
    eng.set_quality_fixed_timestep(Some(0.125));
    assert!(eng
        .renderer
        .set_skin_material_profile("flat_test_skin", [0.5, 0.2, 0.1]));
    assert!(eng
        .renderer
        .set_skin_scattering([3.67, 1.37, 0.68], [0.8, 0.52, 0.42]));
    let handle = eng.models.gen_mesh_cube(1., 1., 1.);
    let model = eng.models.models.get_mut(handle).unwrap();
    let slab = |name, position, size, colour| {
        let (mut vertices, mut indices) = (Vec::new(), Vec::new());
        push_box(&mut vertices, &mut indices, position, size, colour);
        Arc::new(mesh(name, vertices, indices))
    };
    let skin = slab(
        Some("flat_test_skin"),
        [0., 0., -0.01],
        [0.2, 0.2, 0.02],
        1.,
    );
    let cloth = slab(None, [-0.01, 0., 0.0085], [0.02, 0.8, 0.001], 0.6);
    model.meshes = vec![skin, cloth.clone(), cloth];
    model.skin_lod.thresholds = vec![100.];
    model.skin_lod.placements = vec![Always, Only(0), Only(1)];
    assert!(eng.renderer.cache_model_data(handle.to_bits(), model));
    let capture = |eng: &mut EngineState, spread, tag| {
        eng.renderer.forget_animation(7);
        eng.renderer.set_skin_scattering_spread(spread);
        capture_hdr(eng, tag, |r, frame| {
            r.begin_mode_3d(0., 0., 0.8, 0., 0., 0., 0., 1., 0., 0.06, 1.);
            r.set_directional_light(-0.70710678, 0., 0.70710678, 255., 255., 255., 3.);
            r.set_ambient_light(255., 255., 255., 0.);
            r.set_character_shadows(1, 20.);
            r.set_skin_lod_bias(if frame < 4 { 1. } else { 0. });
            r.set_joint_matrices_scaled(7, &[IDENTITY], 1., [0.; 3], 0., 1.);
            r.draw_model_cached_skinned(handle.to_bits(), [0.; 3], 1., [0.8, 0.52, 0.42, 1.]);
        })
    };
    let plain = capture(&mut eng, false, "ortho-plain");
    let spread = capture(&mut eng, true, "ortho-spread");
    let changed = |xs: std::ops::Range<u32>| {
        (SIZE / 4..3 * SIZE / 4)
            .flat_map(|y| xs.clone().map(move |x| ((y * SIZE + x) * 3) as usize))
            .filter(|&i| plain[i..i + 3] != spread[i..i + 3])
            .count()
    };
    // The sheet casts one shadow edge onto exposed skin and one underneath itself.
    assert!(changed(150..180) > 100);
    assert_eq!(changed(50..120), 0);
}
