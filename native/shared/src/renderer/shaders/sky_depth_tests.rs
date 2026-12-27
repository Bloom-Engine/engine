//! Which depths a pass takes for sky. Sky is the cleared depth (1.0, with one ulp of slack); the
//! passes once tested `depth >= 0.9999`, which with the engine's forward-Z projection also took
//! every surface past about 170 m (default near 0.01, far 1000) for sky: TAA smeared it (pull
//! request 362), and SSR, depth of field, fog, skin scattering and the AO blur mistreated it.

use crate::renderer::util::mat4_perspective;

/// The value every pass's WGSL gives `SKY_DEPTH` (TAA's `TAA_SKY_DEPTH`, the Hi-Z linearize pass's
/// literal).
const SKY_DEPTH: f32 = 0.99999994;

/// The depth the depth buffer holds for a surface `distance` metres in front of the camera, as the
/// renderer projects it (`mat4_perspective`, clip z over clip w, in f32).
fn stored_depth(distance: f32, near: f32, far: f32) -> f32 {
    let p = mat4_perspective(1.0, 16.0 / 9.0, near, far);
    let view_z = -distance;
    let clip_z = p[2][2] * view_z + p[3][2];
    let clip_w = p[2][3] * view_z;
    clip_z / clip_w
}

#[test]
fn far_geometry_is_not_sky_and_the_cleared_depth_is() {
    let (near, far) = (0.01, 1000.0);
    for distance in [250.0, 400.0, 900.0] {
        let depth = stored_depth(distance, near, far);
        // The old test called these sky; the new one must not.
        assert!(
            depth >= 0.9999,
            "{distance} m: depth {depth} (the old test's band)"
        );
        assert!(
            depth < SKY_DEPTH,
            "{distance} m: depth {depth} would be taken for sky"
        );
    }
    // Nearer geometry was never in doubt.
    assert!(stored_depth(10.0, near, far) < 0.9999);
    // The cleared depth and the far plane are sky.
    assert!(1.0 >= SKY_DEPTH);
    assert!(stored_depth(far, near, far) >= SKY_DEPTH);
}

/// Each pass's WGSL: the constant, and no 0.9999 depth test left.
fn holds_the_sky_depth(name: &str, wgsl: &str) {
    assert!(
        wgsl.contains("const SKY_DEPTH: f32 = 0.99999994;"),
        "{name}: no SKY_DEPTH constant"
    );
    for old in ["depth >= 0.9999)", "depth < 0.9999)", "d >= 0.9999)"] {
        assert!(!wgsl.contains(old), "{name}: still tests {old}");
    }
}

#[test]
fn the_passes_take_sky_as_the_cleared_depth() {
    holds_the_sky_depth("SSR temporal", super::ssr::SSR_TEMPORAL_SHADER_WGSL);
    holds_the_sky_depth("SSR", super::ssr::SSR_SHADER_WGSL);
    holds_the_sky_depth("depth of field", super::dof::DOF_SHADER_WGSL);
    holds_the_sky_depth("skin scattering", super::post::SSS_SHADER_WGSL);
    holds_the_sky_depth("AO blur", super::ao::SSAO_BLUR_SHADER_WGSL);
    holds_the_sky_depth("scene compose", super::post::SCENE_COMPOSE_SHADER_WGSL);
}

/// The refractive march's hit test is assembled into its shader by `scene_refractive_shader_source`;
/// its source text is held here.
#[test]
fn the_refractive_march_hits_far_geometry() {
    let source = include_str!("core_refractive.rs");
    assert!(source.contains("if (scene_depth < 0.99999994"));
    assert!(!source.contains("scene_depth < 0.9999\n"));
}
