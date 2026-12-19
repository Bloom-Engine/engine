// Interleaved gradient noise, as in the scene and material ABI dissolves.
fn bloom_dissolve_noise(pixel: vec2<f32>, phase: f32) -> f32 {
    let p = floor(pixel) + 5.588238 * phase;
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}
fn bloom_keep_imposter(pixel: vec2<f32>, cut: u32) -> bool {
    let n = bloom_dissolve_noise(pixel, f32((cut >> 17u) & 63u));
    let boundary = f32(cut & 131071u) / 65536.0;
    // The incoming level owns ties, in either transition direction.
    return select((n < boundary), (n >= boundary), (cut >> 23u) != 0u);
}
fn bloom_keep_mesh(pixel: vec2<f32>, cut: u32) -> bool {
    return !bloom_keep_imposter(pixel,cut);
}
