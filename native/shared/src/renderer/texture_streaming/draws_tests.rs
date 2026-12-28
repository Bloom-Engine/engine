//! Every way to draw a model raises its textures to the level its size on screen needs, and lets
//! them go again; what the memory figures count. On the GPU; skipped without BC textures.

use super::super::{mat4_multiply, Renderer, Vertex3D, IDENTITY_MAT4};
use super::draws::largest_stretch;
use crate::compressed_texture::{BlockFormat, CompressedImage};
use crate::gpu;
use crate::models::{MeshData, ModelData};
use std::sync::Arc;

type Matrix = [[f32; 4]; 4];

/// Screen height; with a 90 degree view a pixel covers 1/256 m at one metre, so a 2048 texel
/// texture spread over one metre has 8 texels a pixel there: level floor(log2(8 d) - 1) at d metres.
const HEIGHT: u32 = 512;
const TEXELS: u32 = 2048;
/// The 256 texel level a texture starts at and never goes below.
pub(in crate::renderer) const FLOOR: u32 = 3;
/// BC7 is one byte a texel in blocks of 16. From level n down: the sum of 4^i for i = 2 to 11 - n,
/// and 16 each for the 2x2 and 1x1 levels.
const WHOLE: u64 = 5_592_432;
const FROM_LEVEL_1: u64 = 1_398_128;
const FROM_FLOOR: u64 = 87_408;

pub(in crate::renderer) const MODEL: u64 = 1;

pub(in crate::renderer) fn renderer() -> Option<Renderer> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::all(),
        ..crate::gpu_env::descriptor()
    });
    let adapter = crate::test_device::found(
        "streamed draws: no adapter",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    if !adapter
        .features()
        .contains(gpu::Features::TEXTURE_COMPRESSION_BC)
    {
        eprintln!("skipped: without BC7 the textures do not stream");
        return None;
    }
    let (device, queue) = crate::test_device::found(
        "streamed draws: no device",
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            required_features: adapter.features(),
            ..Default::default()
        }))
        .ok(),
    )?;
    Some(Renderer::new_headless(device, queue, HEIGHT, HEIGHT))
}

/// The texture as a file, which goes with the test.
struct File(std::path::PathBuf);
impl Drop for File {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

pub(in crate::renderer) struct Texture {
    pub(in crate::renderer) slot: u32,
    _file: File,
}

/// A 2048 texel BC7 texture that streams from its own file (when `r` streams).
pub(in crate::renderer) fn texture(r: &mut Renderer, test: &str) -> Texture {
    texture_with(r, test, 0x3fff << 42) // the full size black
}

/// The same with the two end colours of the full size's blocks given.
pub(in crate::renderer) fn texture_with(r: &mut Renderer, test: &str, full: u128) -> Texture {
    let levels = (0..=TEXELS.ilog2())
        .map(|level| {
            let dim = (TEXELS >> level).max(1);
            let blocks = BlockFormat::Bc7.level_bytes(dim, dim) / 16;
            // one colour a block (BC7's mode 6): the smaller levels white
            let ends = if level == 0 { full } else { (1 << 58) - 1 };
            (0x40 | ends << 7).to_le_bytes().repeat(blocks)
        })
        .collect();
    let bytes = CompressedImage {
        format: BlockFormat::Bc7,
        width: TEXELS,
        height: TEXELS,
        srgb: true,
        levels,
    }
    .to_ktx2()
    .unwrap();
    let name = format!("bloom_stream_draws_{test}_{}.ktx2", std::process::id());
    let file = File(std::env::temp_dir().join(name));
    std::fs::write(&file.0, &bytes).unwrap();
    r.set_streaming_source(Some(&file.0));
    let slot = r
        .register_compressed_streamed(&bytes, false, true, Some((0, bytes.len() as u64)))
        .expect("the texture is made");
    r.set_streaming_source(None);
    Texture { slot, _file: file }
}

/// A square metre along x from 0 to 1 and about y = 0, one texture across it.
pub(in crate::renderer) fn square(slot: u32, skinned: bool) -> MeshData {
    let corner = |x: f32, y: f32| Vertex3D {
        position: [x, y, 0.0],
        normal: [0.0, 0.0, 1.0],
        color: [1.0; 4],
        uv: [x, y + 0.5],
        joints: [0.0; 4],
        weights: [if skinned { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
        tangent: [1.0, 0.0, 0.0, 1.0],
    };
    MeshData {
        material_name: None,
        vertices: vec![
            corner(0.0, -0.5),
            corner(1.0, -0.5),
            corner(1.0, 0.5),
            corner(0.0, 0.5),
        ]
        .into(),
        secondary_tex_coords: None,
        fabric: None,
        indices: vec![0, 1, 2, 0, 2, 3],
        texture_idx: Some(slot),
        normal_texture_idx: None,
        metallic_roughness_texture_idx: None,
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: None,
        metallic_factor: 0.0,
        roughness_factor: 1.0,
        emissive_factor: [0.0; 3],
        alpha_mode: crate::models::MaterialAlphaMode::Opaque,
        alpha_cutoff: 0.0,
        alpha_coverage_mips: false,
        double_sided: false,
        transmission: Default::default(),
        layered_pbr: Default::default(),
        texture_params: Default::default(),
        morph: None,
    }
}

pub(in crate::renderer) fn model(mesh: MeshData) -> ModelData {
    ModelData {
        meshes: vec![Arc::new(mesh)],
        mesh_transforms: vec![IDENTITY_MAT4],
        mesh_cast_shadows: vec![true],
        mesh_sources: vec![None],
        mesh_joints: Vec::new(),
        skin_lod: Default::default(),
        source_geometry_sha256: None,
        bbox_min: [0.0, -0.5, 0.0],
        bbox_max: [1.0, 0.5, 0.0],
    }
}

pub(in crate::renderer) fn at(z: f32) -> Matrix {
    let mut matrix = IDENTITY_MAT4;
    matrix[3][2] = z;
    matrix
}

/// Frames with `draw` before a camera at the origin that looks along -z, until the texture in
/// `slot` has settled; the level it has then.
pub(in crate::renderer) fn settle(
    r: &mut Renderer,
    slot: u32,
    draw: &mut dyn FnMut(&mut Renderer),
) -> u32 {
    let (mut level, mut still) = (u32::MAX, 0);
    for _ in 0..5000 {
        r.begin_frame();
        r.begin_mode_3d(0., 0., 0., 0., 0., -1., 0., 1., 0., 90., 0.);
        let (metres, _) = r.streaming_pixel_metres();
        assert!((metres - 1.0 / 256.0).abs() < 1e-6, "{metres}");
        draw(r);
        let entry = &r.texture_streaming.entries[&slot];
        // (a level asked for on this frame is read from the next one on)
        if entry.resident_level == level && entry.pending.is_none() {
            still += 1;
        } else {
            still = 0;
        }
        level = entry.resident_level;
        if still == 10 {
            return level;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    panic!("the texture never settles");
}

/// `near` raises the texture to `level`, and `far` lets it go back to its small levels.
fn raises(
    r: &mut Renderer,
    slot: u32,
    what: &str,
    level: u32,
    near: &mut dyn FnMut(&mut Renderer),
    far: &mut dyn FnMut(&mut Renderer),
) {
    assert_eq!(settle(r, slot, near), level, "{what}: near");
    assert_eq!(settle(r, slot, far), FLOOR, "{what}: far");
}

fn streaming(r: &mut Renderer) {
    r.set_texture_streaming(256.0);
    // what is no longer asked for goes back at once, not only under pressure
    r.set_texture_streaming_trim(1);
}

pub(in crate::renderer) const WHITE: [f32; 4] = [1.0; 4];

#[test]
fn a_model_drawn_rotated_asks_for_its_textures() {
    let Some(mut r) = renderer() else { return };
    streaming(&mut r);
    let t = texture(&mut r, "rotated");
    assert!(r.cache_model_data(MODEL, &model(square(t.slot, false))));
    // Turned to run towards the camera, 2 m long: its near end is 1.2 m away (level 1). Unturned
    // it would be 3.2 m away (level 2), at half the size there 1 level further.
    let turn = -std::f32::consts::FRAC_PI_2;
    raises(
        &mut r,
        t.slot,
        "rotated",
        1,
        &mut |r| r.draw_model_cached_rotated(MODEL, [0., 0., -3.2], 2.0, turn, WHITE),
        &mut |r| r.draw_model_cached_rotated(MODEL, [0., 0., -60.], 2.0, turn, WHITE),
    );
}

/// The square turned to run towards the camera, 2 m long and 8 m high, its near end `near` away.
fn uneven(near: f32) -> Matrix {
    [
        [0.0, 0.0, 2.0, 0.0],
        [0.0, 8.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -near - 2.0, 1.0],
    ]
}

#[test]
fn a_model_drawn_by_matrix_asks_for_its_textures() {
    let Some(mut r) = renderer() else { return };
    streaming(&mut r);
    let t = texture(&mut r, "matrix");
    assert!(r.cache_model_data(MODEL, &model(square(t.slot, false))));
    // 8 d texels a pixel at 1 m of texture; stretched to 8 m high, d: 1.2 is level 0, 5 is 1.
    for (near, level) in [(1.2, 0), (5.0, 1)] {
        raises(
            &mut r,
            t.slot,
            "transform",
            level,
            &mut |r| r.draw_model_cached_transform(MODEL, uneven(near), WHITE),
            &mut |r| r.draw_model_cached_transform(MODEL, uneven(200.), WHITE),
        );
    }
    raises(
        &mut r,
        t.slot,
        "a subset by matrix",
        0,
        &mut |r| assert!(r.draw_model_cached_meshes_transform(MODEL, uneven(1.2), WHITE, &[0])),
        &mut |r| assert!(r.draw_model_cached_meshes_transform(MODEL, uneven(200.), WHITE, &[0])),
    );
    raises(
        &mut r,
        t.slot,
        "a subset",
        1,
        &mut |r| assert!(r.draw_model_cached_meshes(MODEL, [0., 0., -0.6], 1.0, WHITE, &[0])),
        &mut |r| assert!(r.draw_model_cached_meshes(MODEL, [0., 0., -60.], 1.0, WHITE, &[0])),
    );
    raises(
        &mut r,
        t.slot,
        "plain",
        1,
        &mut |r| r.draw_model_cached(MODEL, [0., 0., -0.6], 1.0, WHITE),
        &mut |r| r.draw_model_cached(MODEL, [0., 0., -60.], 1.0, WHITE),
    );
}

/// Its pose places a figure, whatever position it is drawn with, and gives it its size.
#[test]
fn a_figure_asks_from_where_its_pose_puts_it() {
    let Some(mut r) = renderer() else { return };
    streaming(&mut r);
    let t = texture(&mut r, "figure");
    assert!(r.cache_model_data(MODEL, &model(square(t.slot, true))));
    assert!(r.is_model_skinned(MODEL));
    let draw = |r: &mut Renderer, pose: Matrix, position: f32| {
        r.set_joint_matrices(&[pose]);
        r.draw_model_cached_skinned(MODEL, [0., 0., position], 1.0, WHITE);
    };
    raises(
        &mut r,
        t.slot,
        "posed near, drawn far",
        1,
        &mut |r| draw(r, at(-0.6), -60.),
        &mut |r| draw(r, at(-60.), -0.6),
    );
    // posed four times as large: 1/4 of the texels a metre, two levels sharper
    let mut large = at(-3.);
    (0..3).for_each(|axis| large[axis][axis] = 4.0);
    raises(
        &mut r,
        t.slot,
        "posed large",
        1,
        &mut |r| draw(r, large, -3.),
        &mut |r| draw(r, at(-60.), -60.),
    );
}

/// A budget for one whole texture and level 1 of another: the square alone has its whole one, and
/// gives a level back when a figure beside it wants as much.
#[test]
fn a_figure_is_sharper_than_the_scene_when_not_both_fit() {
    const FIGURE: u64 = 2;
    // 2.4 texels a pixel at 0.3 m: both want level 0
    fn scene(r: &mut Renderer) {
        r.draw_model_cached(MODEL, [0., 0., -0.3], 1.0, WHITE);
    }
    fn both(r: &mut Renderer) {
        scene(r);
        r.set_joint_matrices(&[at(-0.3)]);
        r.draw_model_cached_skinned(FIGURE, [0., 0., -0.3], 1.0, WHITE);
    }
    let Some(mut r) = renderer() else { return };
    r.set_texture_streaming(7.5);
    let still = texture(&mut r, "share_still");
    let figure = texture(&mut r, "share_figure");
    assert!(r.cache_model_data(MODEL, &model(square(still.slot, false))));
    assert!(r.cache_model_data(FIGURE, &model(square(figure.slot, true))));
    assert_eq!(settle(&mut r, still.slot, &mut scene), 0, "alone");
    assert_eq!(settle(&mut r, figure.slot, &mut both), 0, "the figure");
    assert_eq!(settle(&mut r, still.slot, &mut both), 1, "the scene");
    assert_eq!(r.texture_streaming_bytes().0, WHOLE + FROM_LEVEL_1);
}

/// A view the game announces raises what it will show, for a drawn model, a figure and a scene node
/// out of sight, and lets go when it is over.
#[test]
fn a_hinted_view_has_its_textures_before_the_camera_is_there() {
    const FIGURE: u64 = 2;
    let Some(mut r) = renderer() else { return };
    streaming(&mut r);
    let still = texture(&mut r, "hint_still");
    let figure = texture(&mut r, "hint_figure");
    assert!(r.cache_model_data(MODEL, &model(square(still.slot, false))));
    assert!(r.cache_model_data(FIGURE, &model(square(figure.slot, true))));
    let mut far = |r: &mut Renderer| {
        r.draw_model_cached_transform(MODEL, at(-60.), WHITE);
        r.set_joint_matrices(&[at(-60.)]);
        r.draw_model_cached_skinned(FIGURE, [0., 0., -60.], 1.0, WHITE);
    };
    assert_eq!(settle(&mut r, still.slot, &mut far), FLOOR);
    assert!(r.textures_settled());

    // 0.6 m in front of both
    r.hint_texture_view([0.5, 0.0, -59.4], 90.0, 100_000);
    assert!(!r.textures_settled(), "nothing has asked yet");
    assert_eq!(settle(&mut r, still.slot, &mut far), 1);
    assert_eq!(settle(&mut r, figure.slot, &mut far), 1);
    assert!(r.textures_settled());

    r.hint_texture_view([0.5, 0.0, -59.4], 90.0, 2);
    assert_eq!(settle(&mut r, still.slot, &mut far), FLOOR, "it is over");
    assert_eq!(settle(&mut r, figure.slot, &mut far), FLOOR);
    assert!(r.texture_streaming.hint.is_none());

    let mut scene = crate::scene::SceneGraph::new();
    let node = scene.create_node();
    let mesh = square(still.slot, false);
    scene.update_geometry(node, mesh.vertices.to_vertices().to_vec(), mesh.indices);
    scene.set_material_texture(node, still.slot);
    let mut asked = |r: &mut Renderer, shown: bool| {
        scene
            .nodes
            .get_mut(node)
            .unwrap()
            .set_in_view_for_test(shown);
        r.texture_streaming_observe_scene(&scene);
        let entry = r.texture_streaming.entries.get_mut(&still.slot).unwrap();
        std::mem::replace(&mut entry.wanted, u32::MAX) != u32::MAX
    };
    asked(&mut r, false); // (what the last draws asked)
    assert!(asked(&mut r, true));
    assert!(!asked(&mut r, false), "out of sight");
    r.hint_texture_view([0.5, 0.0, 0.6], 90.0, 1);
    assert!(asked(&mut r, false), "in the view to come");
}

/// The figures a game reads, with no world open.
#[test]
fn the_bytes_are_those_of_the_levels_in_place() {
    let Some(mut r) = renderer() else { return };
    assert_eq!(r.texture_streaming_bytes(), (0, 0));
    streaming(&mut r);
    let t = texture(&mut r, "bytes");
    assert_eq!(r.texture_streaming_bytes(), (FROM_FLOOR, WHOLE));
    assert!(r.cache_model_data(MODEL, &model(square(t.slot, false))));
    let level = settle(&mut r, t.slot, &mut |r| {
        r.draw_model_cached_transform(MODEL, at(-0.6), WHITE)
    });
    assert_eq!(level, 1);
    assert_eq!(r.texture_streaming_bytes(), (FROM_LEVEL_1, WHOLE));
    r.set_texture_streaming(0.0);
    let whole = texture(&mut r, "bytes_whole");
    assert_eq!(r.texture_sizes[whole.slot as usize], (TEXELS, TEXELS));
    assert_eq!(
        r.texture_streaming_bytes(),
        (FROM_LEVEL_1, WHOLE),
        "a texture that does not stream is in neither"
    );
    r.unload_texture(t.slot);
    assert_eq!(r.texture_streaming_bytes(), (0, 0), "unloaded");
}

/// Streaming off: the texture is whole, the draws are queued as ever and nothing is kept.
#[test]
fn without_streaming_draws_ask_for_nothing() {
    let Some(mut r) = renderer() else { return };
    r.set_texture_streaming(0.0);
    let t = texture(&mut r, "off");
    assert!(r.cache_model_data(MODEL, &model(square(t.slot, false))));
    for _ in 0..3 {
        r.begin_frame();
        r.begin_mode_3d(0., 0., 0., 0., 0., -1., 0., 1., 0., 90., 0.);
        r.draw_model_cached(MODEL, [0., 0., -1.], 1.0, WHITE);
        r.draw_model_cached_rotated(MODEL, [0., 0., -1.], 1.0, 1.0, WHITE);
        r.draw_model_cached_transform(MODEL, at(-1.), WHITE);
        assert_eq!(r.model_draw_commands.len(), 3);
    }
    assert!(r.texture_streaming.entries.is_empty() && r.texture_streaming.uv_density.is_empty());
    assert_eq!(r.texture_sizes[t.slot as usize], (TEXELS, TEXELS));
}

/// The mean of a picture close enough to the figure to sample the full size of its texture.
fn brightness(eng: &mut crate::engine::EngineState) -> f32 {
    let dir = std::env::temp_dir().join(format!("bloom_stream_fabric_{}", std::process::id()));
    let mut pose = at(-0.2);
    pose[3][0] = -0.5;
    for frame in 0..4 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.begin_mode_3d(0., 0., 0., 0., 0., -1., 0., 1., 0., 18., 0.);
        r.set_directional_light(0., 0., 1., 255., 255., 255., 3.);
        r.set_ambient_light(255., 255., 255., 0.2);
        r.set_joint_matrices(&[pose]);
        r.draw_model_cached_skinned(MODEL, [0., 0., -0.2], 1.0, WHITE);
        if frame == 3 {
            r.screenshot_requested = true;
            r.pending_quality_capture_dir = Some(dir.to_string_lossy().into_owned());
        }
        eng.end_frame();
    }
    let picture = std::fs::read(dir.join("hdr-scene.pfm")).expect("the picture");
    let _ = std::fs::remove_dir_all(&dir);
    let pixels = picture.splitn(4, |byte| *byte == b'\n').nth(3).unwrap();
    let values = pixels
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    values.sum::<f32>() / (pixels.len() / 4) as f32
}

/// A garment drawn with a registered fabric shows the levels that come in: its fabric's bind group
/// is made again with the texture.
#[test]
fn a_fabric_shows_the_raised_texture() {
    use crate::renderer::fabric_layer::{FabricDesc, FabricMaps};
    let Some(mut r) = renderer() else { return };
    r.set_texture_streaming(256.0);
    // only this test raises the texture
    r.set_texture_streaming_ceiling(256);
    let map = [128u8, 128, 255, 255].repeat(16);
    r.register_fabric(
        "tabby",
        &FabricDesc {
            tile_m: 0.04,
            yarns: [28, 52],
            weave_repeat: [2, 2],
            range: [1.0; 3],
            sheen: [0.5; 3],
            sheen_roughness: 0.55,
            sheen_fit: None,
        },
        &FabricMaps {
            size: 4,
            colour: &map,
            packed: &map,
            normal: &map,
        },
    )
    .expect("registers");
    let t = texture(&mut r, "fabric");
    let mut mesh = square(t.slot, true);
    mesh.secondary_tex_coords = Some(vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]]);
    mesh.fabric = Some(crate::models::MaterialFabric::new("tabby", 0.04));
    assert!(r.cache_model_data(MODEL, &model(mesh)));
    let mut eng = crate::engine::EngineState::new(r);
    let small = brightness(&mut eng);
    assert!(eng.renderer.set_texture_resident_level(t.slot, 0));
    let whole = brightness(&mut eng);
    assert!(
        small > 0.05 && whole < 0.3 * small,
        "white from the small levels, black from the full size: {small} {whole}"
    );
}

/// The temporal mip offset sharpens what is asked of the base colour and the normal map, which are
/// sampled with it, and of no other map; a texture used both ways gets the sharper level.
#[test]
fn a_temporal_offset_asks_more_of_the_biased_maps_only() {
    let Some(mut r) = renderer() else { return };
    r.taa_enabled = true;
    assert!(r.set_temporal_mip_bias(-1.0));
    // (slots no texture has: only what is asked of them counts)
    let slots = [9001, 9002, 9003, 9004, 9005];
    for slot in slots {
        let entry = super::StreamedTexture::test_entry();
        r.texture_streaming.entries.insert(slot, entry);
    }
    let mut asked = |slots: [u32; 5]| {
        r.want_textures(slots, 1.0, (4.0, 2.0 / 1080.0), false);
        slots.map(|slot| r.texture_streaming.entries[&slot].wanted)
    };
    assert_eq!(asked(slots), [1, 1, 2, 2, 2]);
    // the occlusion texture is another material's base colour, and stays the sharper
    assert_eq!(asked([9005, 9002, 9003, 9004, 9005]), [1, 1, 2, 2, 1]);
    assert_eq!(asked(slots), [1, 1, 2, 2, 1]);
}

#[test]
fn the_largest_stretch_is_the_largest_scale_and_never_less_than_the_real_one() {
    let (s, c) = 0.7f32.sin_cos();
    let turn = [
        [c, 0.0, -s, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [s, 0.0, c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mut scale = IDENTITY_MAT4;
    (scale[0][0], scale[1][1], scale[2][2]) = (0.5, -3.0, 2.0);
    assert!((largest_stretch(&mat4_multiply(turn, scale)) - 3.0).abs() < 1e-5);
    // scaled after the turn the axes are no longer at right angles
    scale[1][1] = 1.0;
    let sheared = mat4_multiply(scale, turn);
    let mut most = 0.0f32;
    for step in 0..1000 {
        let (y, x) = (step as f32 * 0.00628).sin_cos();
        let v = [0, 1, 2].map(|axis| sheared[0][axis] * x + sheared[2][axis] * y);
        most = most.max(v.iter().map(|k| k * k).sum::<f32>().sqrt());
    }
    let bound = largest_stretch(&sheared);
    assert!(bound >= most - 1e-4 && bound < 1.5 * most, "{bound} {most}");
}
