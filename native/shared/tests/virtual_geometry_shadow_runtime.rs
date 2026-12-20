//! Virtual geometry casts sun shadows (issue #821, step 2).
//!
//! The same 1.5 m square is drawn once as an ordinary scene node and once as
//! a virtual-geometry instance, high above the camera so only its shadow is
//! in the picture. The two pictures of the shadowed ground must agree within
//! a stated tolerance, and both must differ clearly from the ground with no
//! caster. Its own process: the visibility-shade mode is read once.

use bloom_geometry_format::{
    sha256, CLUSTER_RECORD_BYTES, ENDIAN_TAG, FLAG_COARSE_ROOT, FLAG_DOUBLE_SIDED, HEADER_BYTES,
    MAGIC, MIN_PAGE_BYTES, NO_RELATION, PAGE_RECORD_BYTES, VERSION,
};
use bloom_shared::gpu;
use bloom_shared::models::{
    MaterialAlphaMode, MaterialLayeredPbr, MaterialTransmission, MeshData, ModelData,
    ModelPrimitiveSource,
};
use bloom_shared::renderer::{Renderer, Vertex3D};
use bloom_shared::virtual_geometry::{
    GpuVirtualGeometryConfig, GpuVirtualInstance, GpuVirtualTraversalConfig, VirtualGeometryAsset,
};
use std::sync::Arc;

const SIZE: u32 = 160;
/// The caster: a horizontal square this wide, this high, its corner here.
const SIDE: f32 = 1.5;
const HEIGHT: f32 = 4.0;
const CORNER: [f32; 2] = [-0.75, -0.75];
/// Light from the +x side at 45 degrees: the shadow falls 4 m towards -x.
const SUN: [f64; 3] = [1.0, 1.0, 0.0];

/// The square in its own space: corners (0,0,0) to (SIDE,0,SIDE), facing +y.
const QUAD: [[f32; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [SIDE, 0.0, 0.0],
    [SIDE, 0.0, SIDE],
    [0.0, 0.0, SIDE],
];
const QUAD_INDICES: [u32; 6] = [0, 2, 1, 0, 3, 2];

fn caster_model() -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [CORNER[0], HEIGHT, CORNER[1], 1.0],
    ]
}

fn vertex(position: [f32; 3], normal: [f32; 3]) -> Vertex3D {
    Vertex3D {
        position,
        normal,
        color: [0.8, 0.8, 0.8, 1.0],
        uv: [position[0], position[2]],
        tangent: [1.0, 0.0, 0.0, 1.0],
        ..Default::default()
    }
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
        transmission: MaterialTransmission::default(),
        layered_pbr: MaterialLayeredPbr::default(),
        texture_params: Default::default(),
        morph: None,
    }
}

fn push_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(bytes: &mut Vec<u8>, value: u64) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_f32(bytes: &mut Vec<u8>, value: f32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

/// A one-cluster, one-page archive of [`QUAD`], double-sided, in the
/// version 1 (float32) vertex layout.
fn quad_archive(source_sha256: [u8; 32]) -> VirtualGeometryAsset {
    let mut payload = Vec::new();
    for position in QUAD {
        for value in position
            .into_iter()
            .chain([0.0, 1.0, 0.0])
            .chain([1.0, 0.0, 0.0, 1.0])
            .chain([position[0], position[2]])
            .chain([0.0, 0.0])
            .chain([0.8, 0.8, 0.8, 1.0])
        {
            payload.extend_from_slice(&value.to_le_bytes());
        }
    }
    let index_offset = payload.len() as u64;
    payload.extend(QUAD_INDICES.iter().map(|&index| index as u8));
    payload.resize(payload.len().div_ceil(16) * 16, 0);
    let payload_hash = sha256(&payload);
    let page_table_offset = HEADER_BYTES + CLUSTER_RECORD_BYTES;
    let compatibility_table_offset = page_table_offset + PAGE_RECORD_BYTES;
    let payload_offset = compatibility_table_offset;
    let file_bytes = payload_offset + payload.len();
    let mut bytes = Vec::with_capacity(file_bytes);
    bytes.extend_from_slice(&MAGIC);
    push_u32(&mut bytes, VERSION);
    push_u32(&mut bytes, HEADER_BYTES as u32);
    push_u32(&mut bytes, ENDIAN_TAG);
    push_u32(&mut bytes, 0);
    bytes.extend_from_slice(&source_sha256);
    bytes.extend_from_slice(&payload_hash);
    push_u32(&mut bytes, 1);
    push_u32(&mut bytes, 1);
    push_u32(&mut bytes, 0);
    push_u32(&mut bytes, 0);
    push_u64(&mut bytes, HEADER_BYTES as u64);
    push_u64(&mut bytes, page_table_offset as u64);
    push_u64(&mut bytes, compatibility_table_offset as u64);
    push_u64(&mut bytes, payload_offset as u64);
    push_u64(&mut bytes, payload.len() as u64);
    push_u64(&mut bytes, file_bytes as u64);
    push_u32(&mut bytes, MIN_PAGE_BYTES);
    push_u32(&mut bytes, 0);

    // The cluster: mesh 0, primitive 0, default material, a coarse root.
    push_u32(&mut bytes, 0);
    push_u32(&mut bytes, 0);
    push_u32(&mut bytes, 0);
    push_u32(&mut bytes, FLAG_COARSE_ROOT | FLAG_DOUBLE_SIDED);
    push_u32(&mut bytes, 0);
    push_u32(&mut bytes, QUAD.len() as u32);
    push_u32(&mut bytes, QUAD_INDICES.len() as u32 / 3);
    push_u32(&mut bytes, 0);
    push_u64(&mut bytes, 0);
    push_u64(&mut bytes, index_offset);
    for value in [0.0, 0.0, 0.0, SIDE, 0.0, SIDE] {
        push_f32(&mut bytes, value);
    }
    for value in [SIDE * 0.5, 0.0, SIDE * 0.5] {
        push_f32(&mut bytes, value);
    }
    push_f32(&mut bytes, SIDE * std::f32::consts::FRAC_1_SQRT_2);
    for value in [0.0, 1.0, 0.0] {
        push_f32(&mut bytes, value);
    }
    push_f32(&mut bytes, -1.0);
    push_f32(&mut bytes, 0.0);
    push_u32(&mut bytes, NO_RELATION);
    push_u32(&mut bytes, NO_RELATION);
    push_u32(&mut bytes, 0);
    push_u32(&mut bytes, 72);
    push_u32(&mut bytes, 0);
    assert_eq!(bytes.len(), page_table_offset);

    push_u64(&mut bytes, 0);
    push_u32(&mut bytes, payload.len() as u32);
    push_u32(&mut bytes, 0);
    push_u32(&mut bytes, 1);
    push_u32(&mut bytes, 0);
    bytes.extend_from_slice(&payload_hash);
    push_u64(&mut bytes, 0);
    assert_eq!(bytes.len(), payload_offset);
    bytes.extend_from_slice(&payload);
    VirtualGeometryAsset::from_bytes(bytes).expect("the square's archive is valid")
}

fn take_rgba(renderer: &mut Renderer) -> Vec<u8> {
    let (_, _, mut pixels) = renderer
        .screenshot_data
        .take()
        .expect("the frame produced a screenshot");
    if matches!(
        renderer.surface_format(),
        gpu::TextureFormat::Bgra8Unorm | gpu::TextureFormat::Bgra8UnormSrgb
    ) {
        for pixel in pixels.chunks_exact_mut(4) {
            pixel.swap(0, 2);
        }
    }
    pixels
}

/// Mean absolute difference over RGB (0-255) and the share of pixels whose
/// largest channel difference is above `threshold`.
fn difference(a: &[u8], b: &[u8], threshold: u8) -> (f64, f64) {
    let mut sum = 0u64;
    let mut over = 0usize;
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        let deltas = [0, 1, 2].map(|c| pa[c].abs_diff(pb[c]));
        sum += deltas.iter().map(|&d| u64::from(d)).sum::<u64>();
        if deltas.into_iter().max().unwrap_or(0) > threshold {
            over += 1;
        }
    }
    let pixels = a.len() / 4;
    (
        sum as f64 / (pixels * 3) as f64,
        over as f64 / pixels as f64,
    )
}

/// The ground, the caster as a virtual instance, and the caster as an
/// ordinary node (hidden until shown).
struct Scene {
    engine: bloom_shared::EngineState,
    instance: GpuVirtualInstance,
    ordinary: f64,
}

fn scene(local_lights: bool) -> Option<Scene> {
    unsafe { std::env::set_var("BLOOM_VISIBILITY_BUFFER", "shade") };
    unsafe { std::env::set_var("BLOOM_SKIP_SKY", "1") };
    let mut engine =
        match bloom_shared::attach::attach_headless_engine(gpu::Backends::PRIMARY, SIZE, SIZE) {
            Ok(engine) => engine,
            Err(error) if error.contains("no compatible adapter") => {
                eprintln!("skip: no native GPU adapter ({error})");
                return None;
            }
            Err(error) => panic!("headless renderer failed: {error}"),
        };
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
    if local_lights && !engine.renderer.set_local_light_shadows(4, 512) {
        eprintln!("skip: no local-light shadows on this device");
        return None;
    }
    let report: serde_json::Value =
        serde_json::from_str(&engine.renderer.renderer_capability_report_json())
            .expect("capability report is JSON");
    if report["runtime_support"]["gpu_driven"]["visibility_buffer_runtime"]["enabled"] != true {
        eprintln!("skip: visibility shading unavailable on this device");
        return None;
    }
    if let Err(error) = engine.renderer.enable_virtual_geometry(
        GpuVirtualGeometryConfig {
            capacity_bytes: u64::from(MIN_PAGE_BYTES) * 2,
            page_stride_bytes: MIN_PAGE_BYTES,
            max_meshes: 2,
            max_page_records: 4,
            max_cluster_records: 4,
            max_clusters_per_group: 4,
            max_hierarchy_levels: 4,
            max_upload_bytes_per_frame: u64::from(MIN_PAGE_BYTES) * 2,
            max_upload_pages_per_frame: 2,
            max_evictions_per_frame: 1,
        },
        GpuVirtualTraversalConfig {
            max_instances: 4,
            max_selected_clusters: 64,
            max_page_requests: 4,
        },
    ) {
        eprintln!("skip: virtual geometry unavailable ({error})");
        return None;
    }

    // The ground: a 12 m square at y = 0, an ordinary node.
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

    // The caster as a virtual instance.
    let source_hash = [7; 32];
    let asset = Arc::new(quad_archive(source_hash));
    let queue = engine.renderer.queue.clone();
    let virtual_mesh = engine
        .renderer
        .virtual_geometry_pool_mut()
        .expect("enabled")
        .register_mesh(&queue, asset)
        .expect("the square registers");
    let quad_vertices: Vec<Vertex3D> = QUAD.iter().map(|&p| vertex(p, [0.0, 1.0, 0.0])).collect();
    let model = ModelData {
        meshes: vec![Arc::new(mesh(quad_vertices.clone(), QUAD_INDICES.to_vec()))],
        mesh_transforms: vec![bloom_shared::renderer::IDENTITY_MAT4],
        mesh_cast_shadows: vec![true],
        mesh_joints: Vec::new(),
        skin_lod: Default::default(),
        mesh_sources: vec![Some(ModelPrimitiveSource {
            mesh_index: 0,
            primitive_index: 0,
            placement_index: 0,
        })],
        source_geometry_sha256: Some(source_hash),
        bbox_min: [0.0; 3],
        bbox_max: [SIDE, 0.0, SIDE],
    };
    engine
        .renderer
        .bind_model_virtual_materials(virtual_mesh, &model)
        .expect("the square's material binds");
    let instance = GpuVirtualInstance::with_render_state(
        virtual_mesh,
        1,
        caster_model(),
        caster_model(),
        [1.0; 4],
    )
    .expect("a valid placement");

    // The caster as an ordinary node, shown only for the ordinary picture.
    let ordinary = engine.scene.create_node();
    engine
        .scene
        .update_geometry(ordinary, quad_vertices, QUAD_INDICES.to_vec());
    engine.scene.set_transform(ordinary, caster_model());
    engine.scene.set_visible(ordinary, false);
    Some(Scene {
        engine,
        instance,
        ordinary,
    })
}

/// What lights the ground.
#[derive(Clone, Copy)]
enum Light {
    /// The sun from +x at 45 degrees; the shadow falls 4 m towards -x.
    Sun,
    /// A shadowed point light 8 m up at x = 2: the shadow falls around x = -2,
    /// twice the square's size.
    Lamp,
}

const LAMP: [f32; 3] = [2.0, 8.0, 0.0];

/// The ground where the shadow falls, looking straight down from under the
/// caster, with the ordinary node shown or not and these virtual instances.
fn capture(
    scene: &mut Scene,
    light: Light,
    ordinary_visible: bool,
    virtual_instances: &[GpuVirtualInstance],
) -> Vec<u8> {
    let engine = &mut scene.engine;
    engine.scene.set_visible(scene.ordinary, ordinary_visible);
    let (shadow_x, frames) = match light {
        Light::Sun => (CORNER[0] + SIDE * 0.5 - HEIGHT, 6),
        // A cube's faces are built two a frame and its shadow fades in
        // over 12: 30 frames hold the finished cube.
        Light::Lamp => (-2.0, 30),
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
                r.add_point_light_with_shadow(
                    LAMP[0], LAMP[1], LAMP[2], 20.0, 1.0, 1.0, 1.0, 120.0,
                );
            }
        }
        r.submit_virtual_geometry_current_view(virtual_instances, 1.0)
            .expect("the virtual submission is bounded");
        r.screenshot_requested = frame + 1 == frames;
        engine.end_frame();
        if frame + 1 == frames {
            picture = Some(take_rgba(&mut engine.renderer));
        }
    }
    picture.expect("a picture")
}

#[test]
fn a_virtual_caster_shadows_the_ground_like_the_same_mesh_drawn_ordinarily() {
    let Some(mut scene) = scene(false) else {
        return;
    };
    let instance = scene.instance;
    let empty = capture(&mut scene, Light::Sun, false, &[]);
    let ordinary_picture = capture(&mut scene, Light::Sun, true, &[]);
    let virtual_picture = capture(&mut scene, Light::Sun, false, &[instance]);
    // Switched off, the virtual caster casts nothing (and its stand-in is
    // not in this scene): the ground as with no caster.
    assert!(scene.engine.renderer.set_virtual_geometry_shadows(false));
    let virtual_unshadowed = capture(&mut scene, Light::Sun, false, &[instance]);
    assert!(scene.engine.renderer.set_virtual_geometry_shadows(true));
    let virtual_again = capture(&mut scene, Light::Sun, false, &[instance]);

    if let Some(directory) = std::env::var_os("BLOOM_VG_SHADOW_PICTURES") {
        for (name, pixels) in [
            ("empty", &empty),
            ("ordinary", &ordinary_picture),
            ("virtual", &virtual_picture),
        ] {
            let path = std::path::Path::new(&directory).join(format!("{name}.ppm"));
            let mut ppm = format!("P6\n{SIZE} {SIZE}\n255\n").into_bytes();
            for pixel in pixels.chunks_exact(4) {
                ppm.extend_from_slice(&pixel[..3]);
            }
            std::fs::write(path, ppm).expect("write picture");
        }
    }

    let (shadow_mean, shadow_share) = difference(&empty, &ordinary_picture, 24);
    let (mean, share) = difference(&ordinary_picture, &virtual_picture, 24);
    let (off_mean, off_share) = difference(&empty, &virtual_unshadowed, 24);
    let (again_mean, _) = difference(&virtual_picture, &virtual_again, 24);
    eprintln!(
        "sun shadow: ordinary vs no caster mean {shadow_mean:.3}, {:.2} % of pixels; \
         virtual vs ordinary mean {mean:.4}, {:.3} % of pixels over 24; \
         virtual shadows off vs no caster mean {off_mean:.4}, {:.3} %; \
         virtual again vs first {again_mean:.4}",
        shadow_share * 100.0,
        share * 100.0,
        off_share * 100.0,
    );
    // The shadow is there: the square's shadow is about 1.5 m of the 4.2 m
    // the picture spans, a tenth of it.
    assert!(
        shadow_share > 0.05,
        "the ordinary caster's shadow is missing ({:.2} % of pixels changed)",
        shadow_share * 100.0
    );
    // Tolerance: mean difference under 0.5 of 255, and under 0.5 % of the
    // pixels off by more than 24 (the shadow's edge may land a texel apart).
    assert!(
        mean < 0.5 && share < 0.005,
        "the virtual caster's shadow differs from the ordinary one: mean {mean:.4}, {:.3} % of pixels",
        share * 100.0
    );
    assert!(
        off_mean < 0.5 && off_share < 0.005,
        "with virtual shadows switched off the virtual caster still shadows the ground"
    );
    assert!(
        again_mean < 0.5,
        "switching virtual shadows back on restores them"
    );
}

#[test]
fn a_virtual_caster_shadows_a_point_light_like_the_same_mesh_drawn_ordinarily() {
    let Some(mut scene) = scene(true) else {
        return;
    };
    let instance = scene.instance;
    let empty = capture(&mut scene, Light::Lamp, false, &[]);
    let ordinary_picture = capture(&mut scene, Light::Lamp, true, &[]);
    let virtual_picture = capture(&mut scene, Light::Lamp, false, &[instance]);

    // A stand-in twice the square's size, as a virtual model's node holds:
    // with the clusters casting into the cube it must cast nothing there,
    // and with virtual shadows off it is what casts.
    let stand_in = scene.engine.scene.create_node();
    let double: Vec<Vertex3D> = QUAD
        .iter()
        .map(|&p| vertex([p[0] * 2.0, 0.0, p[2] * 2.0], [0.0, 1.0, 0.0]))
        .collect();
    let mut model = caster_model();
    model[3][0] -= SIDE * 0.5;
    model[3][2] -= SIDE * 0.5;
    scene.engine.scene.attach_virtual_proxy(
        stand_in,
        Arc::new(mesh(double, QUAD_INDICES.to_vec())),
        model,
        true,
        None,
    );
    let with_stand_in = capture(&mut scene, Light::Lamp, false, &[instance]);
    assert!(scene.engine.renderer.set_virtual_geometry_shadows(false));
    let stand_in_casting = capture(&mut scene, Light::Lamp, false, &[instance]);
    assert!(scene.engine.renderer.set_virtual_geometry_shadows(true));

    if let Some(directory) = std::env::var_os("BLOOM_VG_SHADOW_PICTURES") {
        for (name, pixels) in [
            ("lamp-empty", &empty),
            ("lamp-ordinary", &ordinary_picture),
            ("lamp-virtual", &virtual_picture),
            ("lamp-stand-in-off", &stand_in_casting),
        ] {
            let path = std::path::Path::new(&directory).join(format!("{name}.ppm"));
            let mut ppm = format!("P6\n{SIZE} {SIZE}\n255\n").into_bytes();
            for pixel in pixels.chunks_exact(4) {
                ppm.extend_from_slice(&pixel[..3]);
            }
            std::fs::write(path, ppm).expect("write picture");
        }
    }

    let (shadow_mean, shadow_share) = difference(&empty, &ordinary_picture, 24);
    let (mean, share) = difference(&ordinary_picture, &virtual_picture, 24);
    let (stand_in_mean, stand_in_share) = difference(&virtual_picture, &with_stand_in, 24);
    let (_, off_share) = difference(&virtual_picture, &stand_in_casting, 24);
    eprintln!(
        "point light shadow: ordinary vs no caster mean {shadow_mean:.3}, {:.2} % of pixels; \
         virtual vs ordinary mean {mean:.4}, {:.3} % of pixels over 24; \
         with the stand-in present mean {stand_in_mean:.4}, {:.3} %; \
         virtual shadows off (the stand-in casts) {:.2} % of pixels differ",
        shadow_share * 100.0,
        share * 100.0,
        stand_in_share * 100.0,
        off_share * 100.0,
    );
    assert!(
        shadow_share > 0.05,
        "the ordinary caster's lamp shadow is missing ({:.2} % of pixels changed)",
        shadow_share * 100.0
    );
    // Same tolerance as the sun: mean under 0.5 of 255, under 0.5 % of the
    // pixels off by more than 24.
    assert!(
        mean < 0.5 && share < 0.005,
        "the virtual caster's lamp shadow differs from the ordinary one: mean {mean:.4}, {:.3} %",
        share * 100.0
    );
    assert!(
        stand_in_mean < 0.5 && stand_in_share < 0.005,
        "the stand-in still casts into the cube while the clusters do"
    );
    assert!(
        off_share > 0.02,
        "with virtual shadows off the stand-in should cast its larger shadow"
    );
}

/// How [`slide`] moves the square.
#[derive(Clone, Copy, PartialEq)]
enum Slide {
    Ordinary,
    Virtual,
    /// The ordinary square standing still where the others end: the
    /// reference for their last frame.
    OrdinaryAtEnd,
}

/// The square sliding along +x, 2 cm a frame, under the sun and the lamp at
/// once; the last frame's picture and how many static shadow caches (sun
/// cascades, cube faces) were redrawn over the last 20 frames.
fn slide(scene: &mut Scene, how: Slide) -> (Vec<u8>, [u64; 2]) {
    const FRAMES: u32 = 60;
    let virtual_mover = how == Slide::Virtual;
    let at = |frame: u32| {
        let frame = if how == Slide::OrdinaryAtEnd {
            FRAMES - 1
        } else {
            frame
        };
        let mut model = caster_model();
        model[3][0] += frame as f32 * 0.02;
        model
    };
    let mut before = [0; 2];
    let mut picture = None;
    for frame in 0..FRAMES {
        if frame + 20 == FRAMES {
            before = scene.engine.renderer.shadow_cache_redraws();
        }
        let engine = &mut scene.engine;
        engine.scene.set_visible(scene.ordinary, !virtual_mover);
        if !virtual_mover {
            engine.scene.set_transform(scene.ordinary, at(frame));
        }
        engine.begin_frame();
        let r = &mut engine.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 1.0);
        r.begin_mode_3d(-3.0, 3.0, 0.001, -3.0, 0.0, 0.0, 0.0, 0.0, -1.0, 70.0, 0.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.05);
        r.set_directional_light(SUN[0], SUN[1], SUN[2], 255.0, 255.0, 255.0, 0.6);
        r.add_point_light_with_shadow(LAMP[0], LAMP[1], LAMP[2], 20.0, 1.0, 1.0, 1.0, 120.0);
        let instances = if virtual_mover {
            vec![GpuVirtualInstance::with_render_state(
                scene.instance.mesh_id(),
                1,
                at(frame),
                at(frame.saturating_sub(1)),
                [1.0; 4],
            )
            .expect("a valid placement")]
        } else {
            Vec::new()
        };
        r.submit_virtual_geometry_current_view(&instances, 1.0)
            .expect("the virtual submission is bounded");
        r.screenshot_requested = frame + 1 == FRAMES;
        engine.end_frame();
        if frame + 1 == FRAMES {
            picture = Some(take_rgba(&mut engine.renderer));
        }
    }
    let after = scene.engine.renderer.shadow_cache_redraws();
    (
        picture.expect("a picture"),
        [after[0] - before[0], after[1] - before[1]],
    )
}

#[test]
fn a_moving_virtual_caster_draws_over_the_shadow_caches_without_redrawing_them() {
    let Some(mut scene) = scene(true) else {
        return;
    };
    let (ordinary_picture, ordinary_redraws) = slide(&mut scene, Slide::Ordinary);
    let (virtual_picture, virtual_redraws) = slide(&mut scene, Slide::Virtual);
    let (reference, _) = slide(&mut scene, Slide::OrdinaryAtEnd);
    // The ordinary mover lags: a rigid mover is redrawn into a light's cube
    // every other frame. Its difference is printed, not judged.
    let (lag_mean, lag_share) = difference(&reference, &ordinary_picture, 24);
    if let Some(directory) = std::env::var_os("BLOOM_VG_SHADOW_PICTURES") {
        for (name, pixels) in [
            ("slide-ordinary", &ordinary_picture),
            ("slide-virtual", &virtual_picture),
            ("slide-reference", &reference),
        ] {
            let path = std::path::Path::new(&directory).join(format!("{name}.ppm"));
            let mut ppm = format!("P6\n{SIZE} {SIZE}\n255\n").into_bytes();
            for pixel in pixels.chunks_exact(4) {
                ppm.extend_from_slice(&pixel[..3]);
            }
            std::fs::write(path, ppm).expect("write picture");
        }
    }
    let (mean, share) = difference(&reference, &virtual_picture, 24);
    eprintln!(
        "moving caster: static caches redrawn over 20 frames, ordinary {ordinary_redraws:?}, \
         virtual {virtual_redraws:?}; last frame against the square standing there: virtual \
         mean {mean:.4}, {:.3} % of pixels over 24; ordinary mover mean {lag_mean:.4}, {:.3} %",
        share * 100.0,
        lag_share * 100.0
    );
    assert_eq!(
        virtual_redraws,
        [0, 0],
        "a moving virtual instance redrew static shadow caches (cascades, cube faces)"
    );
    assert!(
        mean < 0.5 && share < 0.005,
        "the moving virtual caster's shadows differ from the square standing where it is: mean {mean:.4}, {:.3} %",
        share * 100.0
    );
}

/// Child of the parity test: one picture of the square seen from above at
/// an angle (virtual clusters shaded from the visibility target, the ground
/// beside and under it, its sun and lamp shadows), written to the path in
/// `BLOOM_VG_PARITY_CHILD`. A process decides once whether it uses the
/// primitive index, so each path is its own process.
#[test]
fn virtual_geometry_parity_child() {
    let Some(path) = std::env::var_os("BLOOM_VG_PARITY_CHILD") else {
        return;
    };
    let Some(mut scene) = scene(true) else {
        std::fs::write(&path, b"skip").expect("write skip");
        return;
    };
    let instance = scene.instance;
    let report: serde_json::Value =
        serde_json::from_str(&scene.engine.renderer.renderer_capability_report_json())
            .expect("capability report");
    let composition = report["runtime_support"]["gpu_driven"]["visibility_buffer_runtime"]
        ["composition"]
        .as_str()
        .unwrap_or("?")
        .to_owned();
    let engine = &mut scene.engine;
    engine.scene.set_visible(scene.ordinary, false);
    let mut picture = None;
    for frame in 0..30 {
        engine.begin_frame();
        let r = &mut engine.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 1.0);
        r.begin_mode_3d(-1.0, 7.5, 5.0, -1.5, 1.5, 0.0, 0.0, 1.0, 0.0, 60.0, 0.0);
        // Dim enough that no lit surface clips to white.
        r.set_ambient_light(255.0, 255.0, 255.0, 0.03);
        r.set_directional_light(SUN[0], SUN[1], SUN[2], 255.0, 230.0, 200.0, 0.15);
        r.add_point_light_with_shadow(LAMP[0], LAMP[1], LAMP[2], 20.0, 0.6, 0.8, 1.0, 20.0);
        r.submit_virtual_geometry_current_view(&[instance], 1.0)
            .expect("the virtual submission is bounded");
        r.screenshot_requested = frame == 29;
        engine.end_frame();
        if frame == 29 {
            picture = Some(take_rgba(&mut engine.renderer));
        }
    }
    let after: serde_json::Value =
        serde_json::from_str(&engine.renderer.renderer_capability_report_json())
            .expect("capability report");
    let shaded = after["runtime_support"]["gpu_driven"]["visibility_buffer_runtime"]["composition"]
        .as_str()
        .unwrap_or("?")
        .to_owned();
    let mut bytes = format!("{composition}|{shaded}\n").into_bytes();
    bytes.extend(picture.expect("a picture"));
    std::fs::write(&path, bytes).expect("write the picture");
}

#[test]
fn virtual_geometry_draws_the_same_without_a_primitive_index() {
    if std::env::var_os("BLOOM_VG_PARITY_CHILD").is_some() {
        return;
    }
    let directory = std::env::temp_dir().join(format!("bloom-vg-parity-{}", std::process::id()));
    std::fs::create_dir_all(&directory).expect("parity folder");
    let run = |name: &str, refuse: bool| -> Option<(String, Vec<u8>)> {
        let out = directory.join(name);
        let mut command = std::process::Command::new(std::env::current_exe().expect("test binary"));
        command
            .args(["--exact", "virtual_geometry_parity_child", "--nocapture"])
            .env("BLOOM_VG_PARITY_CHILD", &out);
        if refuse {
            command.env("BLOOM_VISIBILITY_NO_PRIMITIVE_INDEX", "1");
        } else {
            command.env_remove("BLOOM_VISIBILITY_NO_PRIMITIVE_INDEX");
        }
        let status = command.status().expect("run the parity child");
        assert!(status.success(), "the {name} child failed");
        let bytes = std::fs::read(&out).expect("the child's picture");
        if bytes == b"skip" {
            return None;
        }
        let split = bytes.iter().position(|b| *b == b'\n').expect("header");
        Some((
            String::from_utf8_lossy(&bytes[..split]).into_owned(),
            bytes[split + 1..].to_vec(),
        ))
    };
    let Some((with_header, with_index)) = run("primitive-index", false) else {
        eprintln!("skip: no virtual geometry on this device");
        return;
    };
    let (without_header, without_index) =
        run("vertex-triangle", true).expect("the second child ran where the first did");
    eprintln!("compositions: with the primitive index {with_header}; without {without_header}");
    if with_header.contains("virtual-only") {
        eprintln!("skip: this device has no primitive index, both children took the same path");
        return;
    }
    assert!(
        without_header.ends_with("virtual-only+forward"),
        "the refused child did not shade virtual geometry alone: {without_header}"
    );
    let (mean, share) = difference(&with_index, &without_index, 24);
    let lit = with_index
        .chunks_exact(4)
        .filter(|pixel| pixel[0].max(pixel[1]).max(pixel[2]) > 8)
        .count() as f64
        / (with_index.len() / 4) as f64;
    eprintln!(
        "primitive-index parity: mean {mean:.4} of 255, {:.3} % of pixels over 24 ({:.1} % of the picture lit)",
        share * 100.0,
        lit * 100.0
    );
    if let Some(folder) = std::env::var_os("BLOOM_VG_SHADOW_PICTURES") {
        for (name, pixels) in [
            ("parity-index", &with_index),
            ("parity-vertex", &without_index),
        ] {
            let mut ppm = format!("P6\n{SIZE} {SIZE}\n255\n").into_bytes();
            for pixel in pixels.chunks_exact(4) {
                ppm.extend_from_slice(&pixel[..3]);
            }
            std::fs::write(
                std::path::Path::new(&folder).join(format!("{name}.ppm")),
                ppm,
            )
            .expect("write picture");
        }
    }
    assert!(lit > 0.2, "the parity picture is mostly empty");
    assert!(
        mean < 0.5 && share < 0.005,
        "virtual geometry without the primitive index differs: mean {mean:.4}, {:.3} %",
        share * 100.0
    );
    let _ = std::fs::remove_dir_all(&directory);
}
