//! `model:<handle>` finds a skinned model's draws among the shadow casters, as `drawModel` and a
//! material draw submit them: the game's handle is an f64, and the model cache (whose key every
//! caster of a model carries) is keyed by its bits. A plain integer parse of the handle matched
//! nothing ("not among this frame's shadow casters").

use super::{super::set_test_config, CAPTURED};
use crate::engine::EngineState;
use crate::gpu;
use crate::models::load_gltf_staged;
use crate::renderer::{Renderer, IDENTITY_MAT4};

/// The handle a game holds for the model (`loadModel`'s return value).
const HANDLE: f64 = 120.0;

fn engine() -> Option<EngineState> {
    let instance = gpu::Instance::new(crate::gpu_env::descriptor());
    let adapter = crate::test_device::found(
        "sun_log_tests.rs: no adapter",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let (device, queue) = crate::test_device::found(
        "sun_log_tests.rs: no device",
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok(),
    )?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, 64, 64));
    eng.renderer.set_shadows_enabled(true);
    let model = load_gltf_staged(&crate::models::skin_lod_glb(Some(true)))
        .unwrap()
        .model;
    // as bloom_draw_model and bloom_draw_material key it
    assert!(eng.renderer.cache_model_data(HANDLE.to_bits(), &model));
    assert!(eng.renderer.is_model_skinned(HANDLE.to_bits()));
    Some(eng)
}

/// One frame with the figure drawn by `draw`, and the log's lines for it.
fn frame(eng: &mut EngineState, draw: impl FnOnce(&mut Renderer)) -> Vec<String> {
    CAPTURED.with_borrow_mut(Vec::clear);
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.begin_mode_3d(0.0, 1.0, 3.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    r.set_directional_light(-0.4, -1.0, -0.3, 255.0, 250.0, 240.0, 1.0);
    draw(r);
    eng.end_frame();
    CAPTURED.with_borrow_mut(std::mem::take)
}

fn assert_found(lines: &[String], path: &str) {
    assert!(!lines.is_empty(), "{path}: no sun line");
    for line in lines {
        assert!(
            line.starts_with("sun on model 120: bounds"),
            "{path}: {line}"
        );
        assert!(line.contains(" moving)"), "{path}: {line}");
        assert!(!line.contains("casts 0 draws"), "{path}: {line}");
        assert!(line.contains("first draw model 120 mesh"), "{path}: {line}");
    }
}

#[test]
fn a_skinned_model_is_found_by_the_handle_the_game_holds() {
    set_test_config("model:120");
    let Some(mut eng) = engine() else {
        set_test_config("");
        return;
    };
    // drawModel on a skinned model: the cached skinned draw, under its pose
    let lines = frame(&mut eng, |r| {
        r.set_joint_matrices_scaled(12, &[IDENTITY_MAT4], 1.0, [0.0; 3], 0.0, 1.0);
        r.draw_model_cached_skinned(HANDLE.to_bits(), [0.0; 3], 1.0, [1.0; 4]);
    });
    assert_found(&lines, "drawModel");
    // its meshes through a skinned material
    let material = eng
        .renderer
        .compile_material(
            r#"
#include "material_abi.wgsl"
@vertex fn vs_main(v: VertexInput) -> @builtin(position) vec4<f32> {
    return view.view_proj * world_position_from_skinned(v.position, v, true);
}
@fragment fn fs_main() -> OpaqueOut {
    var out: OpaqueOut;
    out.hdr = vec4<f32>(0.5, 0.5, 0.5, 1.0);
    out.albedo = out.hdr;
    return out;
}
"#,
        )
        .unwrap();
    let lines = frame(&mut eng, |r| {
        r.set_joint_matrices(&[IDENTITY_MAT4]);
        r.submit_material_draw(material, HANDLE.to_bits(), 0, [0.0; 3], 1.0, [1.0; 4]);
    });
    assert_found(&lines, "material draw");
    // another handle finds nothing
    set_test_config("model:121");
    let lines = frame(&mut eng, |r| {
        r.set_joint_matrices_scaled(12, &[IDENTITY_MAT4], 1.0, [0.0; 3], 0.0, 1.0);
        r.draw_model_cached_skinned(HANDLE.to_bits(), [0.0; 3], 1.0, [1.0; 4]);
    });
    assert!(
        lines.iter().all(|line| line.contains("not among")),
        "{lines:?}"
    );
    set_test_config("");
}
