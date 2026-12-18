//! `linearize_depth` (shaders/material_abi.wgsl) inverts what the engine's perspective projection
//! writes to the depth buffer: the projection's own z / w, without a remap to -1..1 (renderer/util.rs
//! `mat4_perspective`). It used to remap first and gave about half the distance.

const MATERIAL_ABI: &str = include_str!("../shaders/material_abi.wgsl");

#[test]
fn linearize_depth_gives_back_the_eye_distance() {
    // The shader's formula, as the test computes it.
    assert!(
        MATERIAL_ABI.contains("return -b / (z_ndc + a);"),
        "linearize_depth's formula changed: check this test"
    );
    for (near, far) in [(0.1f32, 500.0f32), (0.05, 2000.0), (0.5, 100.0)] {
        let p = bloom_shared::renderer::mat4_perspective(1.0, 16.0 / 9.0, near, far);
        let (a, b) = (p[2][2], p[3][2]);
        for z_eye in [-2.0 * near, -1.0, -10.0, -0.5 * far] {
            // clip = P * (0, 0, z, 1), column-major
            let clip_z = a * z_eye + b;
            let clip_w = p[2][3] * z_eye;
            let depth = clip_z / clip_w;
            assert!((0.0..=1.0).contains(&depth), "depth {depth} for z {z_eye}");
            let back = -b / (depth + a);
            assert!(
                ((back - z_eye) / z_eye).abs() < 1e-3,
                "near {near}, far {far}: z {z_eye} gave depth {depth}, linearized {back}"
            );
        }
    }
}
