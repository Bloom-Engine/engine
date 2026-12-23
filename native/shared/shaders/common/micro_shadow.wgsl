// Micro-shadowing (renderer/micro_shadow.rs): the material's AO also occludes direct light. Set per
// pixel by `set_micro_shadow`; the defaults (strength 0) leave every light as it was.
var<private> micro_shadow_ao: f32 = 1.0;
var<private> micro_shadow_strength: f32 = 0.0;
fn set_micro_shadow(lane: vec4<f32>, global_strength: f32, ao: f32) {
    micro_shadow_strength = select(global_strength, lane.x, lane.y > 0.5);
    micro_shadow_ao = ao;
}
// Chan 2018, "Material Advances in Call of Duty: WWII" (also Filament's computeMicroShadowing):
// the AO value read as the opening of a visibility cone about the normal, aperture
// 1 / sqrt(1 - ao); light from outside the cone is shadowed, saturate(N.L * aperture)^2. An open
// surface (ao 1) keeps all of it; a crease keeps only light from nearly straight above it.
fn micro_shadow(n_dot_l: f32) -> f32 {
    if (micro_shadow_strength <= 0.0) { return 1.0; }
    let aperture = inverseSqrt(1.0 - min(micro_shadow_ao, 0.9999));
    let shadow = saturate(n_dot_l * aperture);
    return mix(1.0, shadow * shadow, micro_shadow_strength);
}
