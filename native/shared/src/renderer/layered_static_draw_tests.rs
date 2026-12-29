//! Static cached models with a layered material, in a frame with enough other draws that the
//! GPU-driven batches submit them. The batches leave a layered mesh out, so the per-mesh loops
//! must draw it: such a mesh once fell between the two and was drawn by nobody.

use super::{Renderer, Vertex3D};
use crate::engine::EngineState;
use crate::gpu;
use crate::models::{MaterialLayeredPbr, MeshData};

const SIZE: u32 = 256;
const PLAIN: u64 = 0x1A7E_0001;
const OCCLUSION_UV1: u64 = 0x1A7E_0002;
const CLEARCOAT: u64 = 0x1A7E_0003;
const IRIDESCENT: u64 = 0x1A7E_0004;
const LAYERED: [(&str, u64, [f32; 3]); 3] = [
    ("occlusion on uv1", OCCLUSION_UV1, [-2.0, 1.5, 0.0]),
    ("clearcoat", CLEARCOAT, [0.0, 1.5, 0.0]),
    ("iridescence", IRIDESCENT, [2.0, 1.5, 0.0]),
];
/// Nothing stands here.
const EMPTY: [f32; 3] = [-1.0, 1.5, 0.0];
const CAMERA_Z: f32 = 6.0;
const FOV: f32 = 60.0;

/// A line that shows in the log of a passing test too: libtest keeps what the print macros write until
/// a test fails, and the log has to tell a run from a skip.
fn report(line: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "layered-static: {line}");
}

fn engine() -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..crate::gpu_env::descriptor()
    });
    let Some(adapter) = crate::test_device::found(
        "layered static draws: no GPU",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    ) else {
        report("skip: no GPU adapter");
        return None;
    };
    report(&format!("adapter: {}", adapter.get_info().name));
    let Some((device, queue)) = crate::test_device::found(
        "layered static draws: no device",
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            // (the GPU-driven path wants the indirect and the table features)
            required_features: adapter.features(),
            ..Default::default()
        }))
        .ok(),
    ) else {
        report("skip: the adapter gave no device");
        return None;
    };
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, SIZE, SIZE));
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    r.set_ssao_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_shadows_enabled(false);
    r.set_auto_exposure(false);
    r.set_manual_exposure(1.0);
    r.set_film_grain(0.0);
    r.set_aerial_perspective_strength(0.0);
    Some(eng)
}

/// A white square of side 1 facing the camera.
fn square() -> MeshData {
    let corner = |x: f32, y: f32| Vertex3D {
        position: [x, y, 0.0],
        normal: [0.0, 0.0, 1.0],
        color: [1.0; 4],
        uv: [x + 0.5, y + 0.5],
        joints: [0.0; 4],
        weights: [0.0; 4],
        tangent: [1.0, 0.0, 0.0, 1.0],
    };
    MeshData {
        material_name: None,
        vertices: vec![
            corner(-0.5, -0.5),
            corner(0.5, -0.5),
            corner(0.5, 0.5),
            corner(-0.5, 0.5),
        ]
        .into(),
        secondary_tex_coords: None,
        fabric: None,
        indices: vec![0, 1, 2, 0, 2, 3],
        texture_idx: None,
        normal_texture_idx: None,
        metallic_roughness_texture_idx: None,
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: None,
        metallic_factor: 0.0,
        roughness_factor: 1.0,
        emissive_factor: [0.0; 3],
        alpha_mode: Default::default(),
        alpha_cutoff: 0.0,
        alpha_coverage_mips: false,
        double_sided: false,
        transmission: Default::default(),
        layered_pbr: Default::default(),
        texture_params: Default::default(),
        morph: None,
    }
}

fn cache_models(eng: &mut EngineState) {
    let r = &mut eng.renderer;
    let occlusion = r.register_texture(4, 4, &[255; 4 * 4 * 4]);
    let layered = |layered_pbr| MeshData {
        layered_pbr,
        ..square()
    };
    let meshes = [
        (PLAIN, square()),
        (
            OCCLUSION_UV1,
            MeshData {
                occlusion_texture_idx: Some(occlusion),
                secondary_tex_coords: Some(vec![[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]]),
                ..layered(MaterialLayeredPbr {
                    occlusion_uv1: true,
                    ..Default::default()
                })
            },
        ),
        (
            CLEARCOAT,
            layered(MaterialLayeredPbr {
                clearcoat_authored: true,
                clearcoat_factor: 1.0,
                clearcoat_roughness_factor: 0.5,
                ..Default::default()
            }),
        ),
        (
            IRIDESCENT,
            layered(MaterialLayeredPbr {
                iridescence_authored: true,
                iridescence_factor: 1.0,
                ..Default::default()
            }),
        ),
    ];
    for (handle, mesh) in meshes {
        assert!(r.cache_model_if_static(handle, &[mesh]));
        let cached = &r.model_gpu_cache[&handle].as_ref().expect("cached")[0];
        assert!(
            matches!(cached.geometry, super::gpu_driven::MeshGeometry::Shared(_)),
            "{handle:#x} is in the shared arena"
        );
        // The shared test itself: the batches take the plain mesh and none of the layered ones.
        assert_eq!(
            cached.gpu_driven_slice(false, true).is_some(),
            handle == PLAIN,
            "{handle:#x}"
        );
        assert!(cached.gpu_driven_slice(true, true).is_none());
    }
}

/// Four frames of the layered squares in a row, above `plain` ordinary ones; the last one's RGBA.
fn picture(eng: &mut EngineState, plain: usize) -> Vec<u8> {
    for frame in 0..4 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, 0.0, CAMERA_Z, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, FOV, 0.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.3);
        r.set_directional_light(0.0, 0.0, 1.0, 255.0, 255.0, 255.0, 1.0);
        for (_, handle, at) in LAYERED {
            r.draw_model_cached(handle, at, 1.0, [1.0; 4]);
        }
        for i in 0..plain {
            let at = [
                (i % 10) as f32 * 0.5 - 2.25,
                -0.5 - (i / 10) as f32 * 0.5,
                0.0,
            ];
            r.draw_model_cached(PLAIN, at, 0.3, [1.0; 4]);
        }
        r.screenshot_requested = frame == 3;
        eng.end_frame();
    }
    let (w, h, rgba) = eng.renderer.screenshot_data.take().expect("a picture");
    assert_eq!((w, h), (SIZE, SIZE));
    rgba
}

/// Mean brightness of the 9 x 9 pixels at a world position in the plane z = 0.
fn brightness(rgba: &[u8], at: [f32; 3]) -> f32 {
    let half = SIZE as f32 / 2.0;
    let per_metre = half / (CAMERA_Z * (FOV.to_radians() / 2.0).tan());
    let x = (half + at[0] * per_metre) as usize;
    let y = (half - at[1] * per_metre) as usize;
    let mut sum = 0u32;
    for y in y - 4..=y + 4 {
        for x in x - 4..=x + 4 {
            let p = (y * SIZE as usize + x) * 4;
            sum += rgba[p..p + 3].iter().map(|&c| u32::from(c)).sum::<u32>();
        }
    }
    sum as f32 / (9.0 * 9.0 * 3.0)
}

#[test]
fn static_layered_models_are_drawn_beside_the_gpu_driven_batches() {
    let Some(mut eng) = engine() else {
        return;
    };
    let missing = match (
        eng.renderer.gpu_driven.enabled(),
        eng.renderer.scene_layered_pbr_available(),
    ) {
        (true, true) => None,
        (false, true) => Some("GPU-driven draws"),
        (true, false) => Some("layered pipelines"),
        (false, false) => Some("GPU-driven draws and layered pipelines"),
    };
    if let Some(missing) = missing {
        report(&format!("skip: no {missing} on this device"));
        return;
    }
    cache_models(&mut eng);

    let few = picture(&mut eng, 0);
    assert!(!eng.renderer.gpu_driven.submitting());
    let many = picture(&mut eng, 40);
    assert!(
        eng.renderer.gpu_driven.submitting(),
        "40 plain draws reach the batches"
    );

    let first_plain = [-2.25, -0.5, 0.0];
    assert!(
        brightness(&many, first_plain) > 40.0,
        "the plain squares are drawn"
    );
    for (name, _, at) in LAYERED {
        let (alone, batched) = (brightness(&few, at), brightness(&many, at));
        report(&format!(
            "{name}: {alone:.1} alone, {batched:.1} beside the batches"
        ));
        assert!(alone > 40.0, "{name}: not drawn in a small scene");
        assert!(
            (batched - alone).abs() < 4.0,
            "{name}: {batched:.1} beside the GPU-driven batches, {alone:.1} without them"
        );
    }
    assert!(brightness(&many, EMPTY) < 10.0, "nothing stands there");

    // Iridescence has a second pass that skips by the same test: its Fresnel for the reflections.
    // The flag says that pass was recorded with a draw, not what it wrote: its target is no copy
    // source, so no pixel of it is read here.
    eng.renderer.set_ssr_enabled(true);
    picture(&mut eng, 40);
    assert!(eng.renderer.gpu_driven.submitting());
    assert!(
        eng.renderer.iridescence_ssr_active,
        "no draw reached the reflections' Fresnel pass"
    );
    report("all squares checked");
}
