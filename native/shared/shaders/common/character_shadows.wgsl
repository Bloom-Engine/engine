// Character shadow tiles (src/character_shadows.rs): layers count.y.. of the
// cascade array, one per nearby character, each fitted to that character from
// the sun at about a millimetre a texel.
struct CharacterShadowTile {
    vp: mat4x4<f32>,
    // xyz: the receiver bounds' minimum; w: the tile's texel in metres
    lo: vec4<f32>,
    // xyz: the receiver bounds' maximum; w: the handover margin in metres
    hi: vec4<f32>,
};
struct CharacterShadows {
    // x: tiles in use; y: the array layer of the first; z: 1 when temporal AA
    // resolves the frame (the filter noise moves on each frame)
    count: vec4<u32>,
    tiles: array<CharacterShadowTile, 8>,
};
@group(1) @binding(7) var<uniform> character_shadows: CharacterShadows;
// The least depth bias of a tile receiver, in metres.
const TILE_MIN_BIAS: f32 = 0.001;

// Interleaved gradient noise (Jimenez 2014) on the screen pixel. With temporal
// AA it moves on each frame, so that the AA averages the rotations of the discs
// below; without, it stays put.
fn character_tile_noise(frag_xy: vec2<f32>) -> f32 {
    let dt = lighting.frame_misc.x;
    let temporal = character_shadows.count.z != 0u && dt > 0.0;
    let frame = select(0.0, floor(lighting.wind.w / dt + 0.5), temporal);
    let p = floor(frag_xy) + 5.588238 * (frame % 64.0);
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// The sun's penumbra in a tile: CHARACTER_TILE_SEARCH reads find the mean depth
// of what stands between the receiver and the sun, and CHARACTER_TILE_TAPS
// comparisons spread over that distance times the tangent of the sun's angular
// diameter. Both discs are Vogel spirals turned by a noise of the screen pixel
// and the frame. The cascades' 16 fixed Poisson taps, spread over a penumbra
// tens of millimetre texels wide, copy the occluder's edge sixteen times: a
// fixed, texel-sized speckle where a soft edge belongs.
const CHARACTER_TILE_SEARCH: i32 = 16;
const CHARACTER_TILE_TAPS: i32 = 32;
// The widest penumbra's radius, in texels: the search and the filter both end there.
const CHARACTER_TILE_WIDEST: f32 = 48.0;
// How far off a blocker's penumbra is still found whole, in metres (foliage, an
// eave), as far as CHARACTER_TILE_WIDEST allows.
const CHARACTER_TILE_REACH: f32 = 10.0;

fn sample_character_tile_penumbra(
    layer: i32,
    vp: mat4x4<f32>,
    shadow_uv: vec2<f32>,
    depth_ref: f32,
    frag_xy: vec2<f32>,
) -> f32 {
    let dims = vec2<f32>(textureDimensions(shadow_tex));
    let texel = 1.0 / dims;
    let ndc_per_m = length(vec3<f32>(vp[0][2], vp[1][2], vp[2][2]));
    let texels_per_m = 0.5 * length(vec3<f32>(vp[0][0], vp[1][0], vp[2][0])) * dims.x;
    let k = lighting.light_color.w;
    let ang = character_tile_noise(frag_xy) * 6.2831853;
    let rot = vec2<f32>(cos(ang), sin(ang));
    // The search reaches the penumbra of a blocker CHARACTER_TILE_REACH away, its
    // reads denser toward the middle, where a near blocker's is. A read counts
    // only if what it found is far enough for its penumbra to come as far as the
    // receiver: the surface itself beside the receiver is not, nor a near edge.
    let reach = clamp(0.5 * k * CHARACTER_TILE_REACH * texels_per_m, 2.0, CHARACTER_TILE_WIDEST);
    let px_max = vec2<i32>(dims) - vec2<i32>(1);
    var sum = 0.0;
    var count = 0.0;
    for (var i = 0; i < CHARACTER_TILE_SEARCH; i = i + 1) {
        let fi = f32(i);
        let t = (fi + 0.5) / f32(CHARACTER_TILE_SEARCH);
        let r = t * t * t * reach;
        let a = fi * 2.3999632;
        let o = vec2<f32>(cos(a), sin(a)) * r;
        let ro = vec2<f32>(o.x * rot.x - o.y * rot.y, o.x * rot.y + o.y * rot.x);
        let px = clamp(vec2<i32>(shadow_uv * dims + ro), vec2<i32>(0), px_max);
        let gap = (depth_ref - textureLoad(shadow_tex, px, layer, 0)) / ndc_per_m;
        if (gap > 0.0 && 0.5 * k * gap * texels_per_m + 1.5 >= r) {
            sum += gap;
            count += 1.0;
        }
    }
    if (count < 0.5) {
        return 1.0;
    }
    let gap_m = sum / count;
    let radius = clamp(0.5 * k * gap_m * texels_per_m, 1.0, CHARACTER_TILE_WIDEST);
    // the receiver plane leans across a wide disc: a little more bias with the radius
    let ref_wide = depth_ref - (radius - 1.0) * 0.6 * ndc_per_m / texels_per_m;
    if (radius < 2.0) {
        return pcf_tent4(layer, shadow_uv, texel, ref_wide) * 0.25;
    }
    var lit = 0.0;
    for (var i = 0; i < CHARACTER_TILE_TAPS; i = i + 1) {
        let fi = f32(i);
        let r = sqrt((fi + 0.5) / f32(CHARACTER_TILE_TAPS)) * radius;
        let a = fi * 2.3999632;
        let o = vec2<f32>(cos(a), sin(a)) * r;
        let ro = vec2<f32>(o.x * rot.x - o.y * rot.y, o.x * rot.y + o.y * rot.x);
        lit += textureSampleCompareLevel(shadow_tex, shadow_samp, shadow_uv + ro * texel, layer, ref_wide);
    }
    return lit / f32(CHARACTER_TILE_TAPS);
}

// The sun's shadow at a receiver inside (or within the margin of) a character's
// tile: x the light that reaches it, y 1 where a tile answered and 0 where the
// cascades should. Across the margin the tile hands over to the cascades with
// the 4x4 ordered dither the cascades use at their splits.
fn sample_character_shadow(world_pos: vec3<f32>, geo_n: vec3<f32>, frag_xy: vec2<f32>) -> vec2<f32> {
    // (shadows off: the cascades' own gate answers)
    if (lighting.dir_light_count.y < 0.5) {
        return vec2<f32>(1.0, 0.0);
    }
    let count = min(character_shadows.count.x, 8u);
    for (var i = 0u; i < count; i = i + 1u) {
        let t = character_shadows.tiles[i];
        let outside = max(max(t.lo.xyz - world_pos, world_pos - t.hi.xyz), vec3<f32>(0.0));
        let dist = length(outside);
        if (dist >= t.hi.w) {
            continue;
        }
        if (dist > 0.0 && bayer4(u32(frag_xy.x), u32(frag_xy.y)) > 1.0 - dist / t.hi.w) {
            continue;
        }
        // The receiver's depth bias, in this tile's texel and growing with the
        // slope to the light. A surface the sun grazes (the side of a neck under
        // a chin, a cheek by the hood) crosses many depths within one texel, so a
        // flat one-texel bias read it as shadowing itself: texel-sized blocks of
        // acne. No receiver offset: along the normal it moved every shadow edge by
        // the offset times the tangent of the sun's angle (3.5 mm instead of
        // Cycles' 1.0 at a 45-degree sun), and toward the light it lifted points
        // up to 8 mm from their caster out of its shadow (an ear's fold, a nose
        // wing; tools/skin_reference, thin_gaps). Bias alone keeps the edge and
        // leaks only within the filter's width.
        let to_light = normalize(lighting.light_dir.xyz);
        let ndl = clamp(dot(geo_n, to_light), 0.0, 1.0);
        let sin_l = sqrt(1.0 - ndl * ndl);
        let slope = min(sin_l / max(ndl, 0.05), 8.0);
        let recv_pos = world_pos;
        let clip = t.vp * vec4<f32>(recv_pos, 1.0);
        let ndc = clip.xyz / clip.w;
        if (any(abs(ndc.xy) > vec2<f32>(1.0)) || ndc.z < 0.0 || ndc.z > 1.0) {
            continue;
        }
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 1.0 - (ndc.y * 0.5 + 0.5));
        let ndc_per_m = length(vec3<f32>(t.vp[0][2], t.vp[1][2], t.vp[2][2]));
        // (at least TILE_MIN_BIAS, a millimetre: skin is often a separate shell on
        // a body shell a millimetre or two below it; the body lies behind the lit
        // skin and the slope term covers where the sun grazes both. 3 mm leaked
        // light within 4 mm of a caster; game close-ups show no acne at 1 mm)
        let depth_ref = ndc.z - max(t.lo.w * (0.5 + slope), TILE_MIN_BIAS) * ndc_per_m;
        let layer = i32(character_shadows.count.y + i);
        if (lighting.light_color.w > 0.0) {
            return vec2<f32>(sample_character_tile_penumbra(layer, t.vp, uv, depth_ref, frag_xy), 1.0);
        }
        // A sun without a diameter has no penumbra: the tightest filter, the four-tap tent
        // (two texels from lit to dark). The cascades' sixteen Poisson taps at a texel and a
        // half made the edge a ramp four texels wide, 4 mm at a tile's millimetre texels,
        // wider than green and blue light scatters under skin at all (tools/skin_reference).
        let texel = 1.0 / vec2<f32>(textureDimensions(shadow_tex));
        return vec2<f32>(pcf_tent4(layer, uv, texel, depth_ref) * 0.25, 1.0);
    }
    return vec2<f32>(1.0, 0.0);
}
