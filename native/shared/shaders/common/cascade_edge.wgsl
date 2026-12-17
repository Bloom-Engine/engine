// The sun's cascade lookup of the scene shader (renderer/shaders/core.rs, whose
// sample_cascade_filtered is the filter; mobile_shading.rs puts its own
// sample_cascade in place of this one). The last cascade's shadows fade out over
// its outer tenth instead of ending at its edge: the far layer's box
// (far_shadow.rs), or the shadow distance.
fn cascade_edge_fade(cascade: i32, shadow_uv: vec2<f32>) -> f32 {
    let edge = max(abs(shadow_uv.x * 2.0 - 1.0), abs(shadow_uv.y * 2.0 - 1.0));
    return select(0.0, smoothstep(0.9, 1.0, edge), cascade == 2);
}

fn sample_cascade(cascade: i32, shadow_uv: vec2<f32>, depth_ref: f32) -> f32 {
    let lit = sample_cascade_filtered(cascade, shadow_uv, depth_ref);
    return mix(lit, 1.0, cascade_edge_fade(cascade, shadow_uv));
}
