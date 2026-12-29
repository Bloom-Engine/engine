@group(1) @binding(18) var previous_gtao: texture_2d<f32>;
@group(1) @binding(19) var previous_depth: texture_2d<f32>;

// Only opaque entry points opt in. Translucency shares the shading function,
// but is in neither the previous AO nor the depth and material SSR reads.
var<private> opaque_receiver: bool;

fn reproject_gtao(prev_ndc: vec2<f32>, depth: f32) -> vec2<f32> {
    let history = lighting.specular_history;
    let neutral = vec2<f32>(1.0);
    if (!opaque_receiver || history.z == 0.0 || !(depth > 0.0)) { return neutral; }
    let uv = (prev_ndc + history.xy) * vec2<f32>(0.5, -0.5) + 0.5;
    if (!all(uv >= vec2<f32>(0.0)) || !all(uv < neutral)) { return neutral; }

    // Reject mixed footprints: filtered AO could belong to a foreground blade.
    let size = vec2<i32>(textureDimensions(previous_depth));
    let p = vec2<i32>(floor(uv * vec2<f32>(size) - 0.5));
    let lo = max(p, vec2<i32>(0));
    let hi = min(p + 1, size - 1);
    let a = textureLoad(previous_depth, lo, 0).r;
    let b = textureLoad(previous_depth, vec2<i32>(hi.x, lo.y), 0).r;
    let c = textureLoad(previous_depth, vec2<i32>(lo.x, hi.y), 0).r;
    let d = textureLoad(previous_depth, hi, 0).r;
    let nearest = min(min(a, b), min(c, d));
    let farthest = max(max(a, b), max(c, d));
    if (nearest < depth * 0.98 || farthest > depth * 1.02 ||
        farthest > nearest * 1.02 || farthest >= 10000.0) { return neutral; }
    return textureSampleLevel(previous_gtao, brdf_lut_samp, uv, 0.0).rg;
}
