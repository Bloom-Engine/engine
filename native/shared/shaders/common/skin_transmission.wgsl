// Sunlight through thin skin (renderer/skin_scattering.rs), for the scattering variant of the
// skin's shader where character shadow tiles exist. SKIN_INV_LENGTH, SKIN_KM_A and SKIN_KM_B are
// written in per profile: 1 / diffusion length (1/m) and Kubelka and Munk's a and b, per channel.
// Returns the radiance leaving toward the viewer per unit of the sun's irradiance.
fn skin_transmission(world_pos: vec3<f32>, geo_n: vec3<f32>) -> vec3<f32> {
    if (lighting.dir_light_count.y < 0.5 || skin_weight <= 0.0) {
        return vec3<f32>(0.0);
    }
    let to_light = normalize(lighting.light_dir.xyz);
    // (squared: the light enters the far side and leaves this one, each at its cosine; a slab
    // crossed squarely keeps all of it, a convex terminator next to none)
    let away = max(dot(-geo_n, to_light), 0.0);
    if (away <= 0.0) {
        return vec3<f32>(0.0);
    }
    let count = min(character_shadows.count.x, 8u);
    for (var i = 0u; i < count; i = i + 1u) {
        let t = character_shadows.tiles[i];
        if (any(world_pos < t.lo.xyz) || any(world_pos > t.hi.xyz)) {
            continue;
        }
        // a texel much wider than the light's path under the skin measures no thickness
        let fade = 1.0 - smoothstep(0.0015, 0.004, t.lo.w);
        if (fade <= 0.0) {
            return vec3<f32>(0.0);
        }
        let clip = t.vp * vec4<f32>(world_pos, 1.0);
        let ndc = clip.xyz / clip.w;
        if (any(abs(ndc.xy) > vec2<f32>(1.0)) || ndc.z < 0.0 || ndc.z > 1.0) {
            continue;
        }
        let dims = vec2<i32>(textureDimensions(shadow_tex));
        let at = vec2<f32>(ndc.x * 0.5 + 0.5, 1.0 - (ndc.y * 0.5 + 0.5)) * vec2<f32>(dims) - 0.5;
        let base = vec2<i32>(floor(at));
        let f = at - floor(at);
        let layer = i32(character_shadows.count.y + i);
        let hi = dims - vec2<i32>(1);
        // What the sun met first, in the four texels around. A texel that holds nothing nearer
        // than this surface says nothing of a thickness (it is past the silhouette, where the
        // map holds what lies behind): only the others count, and by their share. Read all four
        // as one depth and a band a texel wide along every terminator came through as if the
        // skin were nothing thick.
        let ndc_per_m = length(vec3<f32>(t.vp[0][2], t.vp[1][2], t.vp[2][2]));
        var thickness = 0.0;
        var covered = 0.0;
        for (var k = 0; k < 4; k = k + 1) {
            let o = vec2<i32>(k & 1, k >> 1);
            let d = textureLoad(shadow_tex, clamp(base + o, vec2<i32>(0), hi), layer, 0);
            let w = mix(1.0 - f.x, f.x, f32(o.x)) * mix(1.0 - f.y, f.y, f32(o.y));
            if (d < ndc.z) {
                thickness += w * (ndc.z - d) / ndc_per_m;
                covered += w;
            }
        }
        if (covered <= 0.0) {
            return vec3<f32>(0.0);
        }
        thickness = thickness / covered;
        let x = min(vec3<f32>(thickness) * SKIN_INV_LENGTH, vec3<f32>(30.0));
        let through = SKIN_KM_B / (SKIN_KM_A * sinh(x) + SKIN_KM_B * cosh(x));
        return through * (away * away * covered * fade * clamp(skin_weight, 0.0, 1.0) / PI);
    }
    return vec3<f32>(0.0);
}
