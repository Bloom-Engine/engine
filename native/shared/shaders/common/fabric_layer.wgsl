// Tiling fabric layer (renderer/fabric_layer.rs): a registered fabric's yarns, tiled over a
// garment's second texture coordinates (metres of cloth, u across the warps, v along the warp).
// The garment's own maps keep the dye, the folds and the dirt; the fabric multiplies its yarn
// pattern in. Appended to the fabric variant of the scene shader, never to the ordinary one.

struct FabricUniforms {
    // x = tiles per metre, y and z = weave repeats per tile along u and v, w = 1 when each
    // tile-sized cell is moved by a hashed whole number of repeats
    tile: vec4<f32>,
    // rgb = the colour multiplier's range (the texture stores multiplier / range), w = the
    // fabric's mean roughness
    range: vec4<f32>,
    // rgb = the sheen's colour, w = its roughness
    sheen: vec4<f32>,
    // the sheen lobe's directional albedo at 1 - n.v = 0, 1/7 .. 1
    sheen_albedo_lo: vec4<f32>,
    sheen_albedo_hi: vec4<f32>,
    // xy = the spread of the whole tile's normals along u and v (standard deviations),
    // z = the mean of its occlusion map
    relief: vec4<f32>,
    // The fuzz lobe: a clamped cosine linearly transformed, its two matrix terms at the same
    // eight angles; the albedo table is its reflectance.
    sheen_a_lo: vec4<f32>,
    sheen_a_hi: vec4<f32>,
    sheen_b_lo: vec4<f32>,
    sheen_b_hi: vec4<f32>,
    // What the fuzz of the whole tile's yarns has over the fuzz of their mean normal
    // (fabric_layer.rs, far_fuzz): rows by the view's cosine to the cloth at the tables' eight
    // angles, columns by the light's at 1/8, 3/8, 5/8, 7/8.
    sheen_far: array<vec4<f32>, 8>,
    // and how that turns with the cosine of the angle between view and light round the normal
    sheen_far_turn: array<vec4<f32>, 8>,
    // What raised yarns make of a light's diffuse part and its fuzz (fabric_visible.rs),
    // at the same angles and with the same turn as sheen_far,
    seen_base: array<vec4<f32>, 8>,
    seen_base_turn: array<vec4<f32>, 8>,
    seen_fuzz: array<vec4<f32>, 8>,
    seen_fuzz_turn: array<vec4<f32>, 8>,
    // and on the fuzz under light from all around, at the tables' eight angles.
    seen_sky_lo: vec4<f32>,
    seen_sky_hi: vec4<f32>,
    // xy = variation in width and shade, zw = yarns per tile along u and v
    threads: vec4<f32>,
    // xy = yarn contrast and relief, zw unused
    look: vec4<f32>,
    // At level 0 the tile stands in for the sum over the yarns.
    level0_diffuse: array<vec4<f32>, 8>,
    level0_diffuse_turn: array<vec4<f32>, 8>,
    level0_fuzz: array<vec4<f32>, 8>,
    level0_fuzz_turn: array<vec4<f32>, 8>,
};

@group(2) @binding(11) var fabric_colour_tex: texture_2d<f32>;
@group(2) @binding(12) var fabric_packed_tex: texture_2d<f32>;
@group(2) @binding(13) var fabric_normal_tex: texture_2d<f32>;
@group(2) @binding(14) var fabric_samp: sampler;
@group(2) @binding(15) var<uniform> fabric: FabricUniforms;
@group(2) @binding(16) var fabric_thread_tex: texture_2d<f32>;

// Whether the fabric's normal map is read (the full shader), or colour and packed only.
const FABRIC_NORMAL: bool = true;
// How much of the light on the yarns is worked out (`set_fabric_detail`). 0: the tile's tables
// for the sun in full shading. 1: the sun's light summed at three points of the yarns' normals,
// its fuzz as the fitted lobe. 2: the sun's specular and fuzz summed over five facets as well.
// Lamps take the mean normal's lobes at every level: there are many of them.
const FABRIC_DETAIL: i32 = 2;
// Whether level 2 goes over to level 1 as the weave gets small in the picture: the cloth is then
// lit both ways, `fabric_fine` of it at level 2. Compiled for that stretch of distance alone.
const FABRIC_BLEND: bool = false;
var<private> fabric_fine: f32 = 1.0;
// Whether a facet that faces the light more than the cloth does is dimmed (`fabric_facet`).
const FABRIC_FACET_SHADE: bool = true;

// The garment's own metal-rough texel, read once for the variant and the scene shader.
var<private> fabric_mr: vec4<f32>;
var<private> fabric_colour: vec3<f32>;
var<private> fabric_occlusion: f32;
// What the fuzz leaves of the light for what lies under it, the base and its reflection alike.
var<private> fabric_kept: f32;
// (the same over the map's own mean: its pattern without its level)
var<private> fabric_hollows: f32;
// Wear and softer yarns weaken the shading at shallow angles.
var<private> fabric_raised: f32 = 1.0;
// The factor on the light's diffuse part (`fabric_seen`).
var<private> fabric_base_seen: f32 = 1.0;
// The factor on the fuzz under light from all around, at the pixel.
var<private> fabric_sky_seen: f32 = 1.0;
var<private> fabric_roughness_scale: f32;
var<private> fabric_variance: f32;
var<private> fabric_thread: f32;
var<private> fabric_sheen_weight: f32;
var<private> fabric_tangent_normal: vec3<f32>;
// The mean normal of the pixel's yarns as the mip holds it (not of length one), the spread of
// their normals along u and v, and after `fabric_yarn` the same in the world.
var<private> fabric_mean: vec3<f32>;
var<private> fabric_spread: vec2<f32>;
var<private> fabric_world_mean: vec3<f32>;
var<private> fabric_world_u: vec3<f32>;
var<private> fabric_world_v: vec3<f32>;
var<private> fabric_under: vec3<f32>;
var<private> fabric_framed: bool;
// Five facets of the pixel's yarns, the mean and one deviation each way along u and v, and what
// of each does not depend on the light: its normal, the tangent that lies toward the view, and
// (n.v, the fitted fuzz lobe's two terms, the fuzz's reflectance). Set by `fabric_yarn`.
var<private> fabric_facets: bool;
var<private> fabric_facet_n: array<vec3<f32>, 5>;
var<private> fabric_facet_x: array<vec3<f32>, 5>;
var<private> fabric_facet_view: array<vec4<f32>, 5>;
var<private> fabric_view: vec3<f32>;
// The same three of the mean normal alone, for where the facets are not used.
var<private> fabric_mean_n: vec3<f32>;
var<private> fabric_mean_x: vec3<f32>;
var<private> fabric_mean_view: vec4<f32>;
// The fuzz of a lamp, which is not summed over the yarns (the lamps' copy of the light function
// adds it): a cosine lobe of the mean normal's reflectance.
var<private> fabric_plain_fuzz: vec3<f32>;
// The garment's roughness with the fabric's, before the normals' spread widens it (alpha^2).
var<private> fabric_alpha2: f32;
var<private> fabric_dp1: vec3<f32>;
var<private> fabric_dp2: vec3<f32>;
var<private> fabric_duv1: vec2<f32>;
var<private> fabric_duv2: vec2<f32>;

fn fabric_hash(seed: u32) -> u32 {
    var h = seed;
    h ^= h >> 15u;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12u;
    h *= 0x297A2D39u;
    h ^= h >> 15u;
    return h;
}

// The move of a cell, in tiles: a whole number of weave repeats, so no yarn is cut at a cell's
// border (tools/fabric_reference/spec.json gives the same hash to the reference).
fn fabric_cell_shift(cell: vec2<f32>) -> vec2<f32> {
    let c = vec2<u32>(vec2<i32>(cell));
    let h = fabric_hash((c.x * 0x9E3779B1u) ^ (c.y * 0x85EBCA77u));
    let repeats = vec2<u32>(max(fabric.tile.yz, vec2<f32>(1.0)));
    return vec2<f32>(vec2<u32>(h % repeats.x, (h >> 16u) % repeats.y)) / vec2<f32>(repeats);
}

fn fabric_colour_at(at: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>) -> vec4<f32> {
    let colour = textureSampleGrad(fabric_colour_tex, fabric_samp, at, gx, gy);
    return vec4<f32>(colour.rgb * fabric.range.rgb, colour.a);
}

fn fabric_border_colour(own: vec3<f32>, tiles: vec2<f32>, cell: vec2<f32>, at: vec2<f32>,
                        gx: vec2<f32>, gy: vec2<f32>) -> vec3<f32> {
    let local = tiles - cell;
    let distance = min(local, 1.0 - local);
    // A fifth of the tile, or a yarn and a half if wider: narrower bands left most of the step
    // (measured at 0.3 m: the border 1.5 times the step inside a cell, 1.34 with a band of a yarn
    // and a half, 1.19 with a fifth); never past the cell's middle.
    let band = min(max(1.5 / fabric.threads.zw, vec2<f32>(0.2)), vec2<f32>(0.5));
    let inside = distance < band;
    if (!any(inside)) { return own; }

    let w = 0.5 * (1.0 - smoothstep(vec2<f32>(0.0), band, distance));
    let side = sign(local - 0.5);
    let du = vec2<f32>(side.x, 0.0);
    let dv = vec2<f32>(0.0, side.y);
    var shade = own - 1.0;
    if (inside.x) {
        let u = fabric_colour_at(at + fabric_cell_shift(cell + du), gx, gy);
        shade = mix(shade, u.rgb - 1.0, w.x);
    }
    if (inside.y) {
        var across = fabric_colour_at(at + fabric_cell_shift(cell + dv), gx, gy).rgb - 1.0;
        // All four cells must agree at a corner.
        if (inside.x) {
            let diagonal = fabric_colour_at(at + fabric_cell_shift(cell + side), gx, gy);
            across = mix(across, diagonal.rgb - 1.0, w.x);
        }
        shade = mix(shade, across, w.y);
    }
    // Restore the variation lost to each blend so the band keeps its contrast.
    let kept = w * w + (1.0 - w) * (1.0 - w);
    return max(1.0 + shade * inverseSqrt(kept.x * kept.y), vec3<f32>(0.0));
}

// Four uniform bytes of one hash give a nearly normal sum. Centre it on zero
// and divide by its standard deviation, sqrt(4 * 65535 / 12).
fn fabric_deviate(seed: u32) -> f32 {
    let h = fabric_hash(seed);
    let sum = (h & 255u) + ((h >> 8u) & 255u) + ((h >> 16u) & 255u) + (h >> 24u);
    return (f32(sum) - 510.0) * 0.006765875;
}

// One of the uniform's tables of eight, at 1 - n.v = 0, 1/7 .. 1.
fn fabric_table(lo: vec4<f32>, hi: vec4<f32>, n_dot_v: f32) -> f32 {
    // (each entry weighted by its nearness: the same line between two neighbours, without
    // choosing them)
    let x = clamp(1.0 - n_dot_v, 0.0, 1.0) * 7.0;
    let near = max(vec4<f32>(1.0) - abs(vec4<f32>(x) - vec4<f32>(0.0, 1.0, 2.0, 3.0)), vec4<f32>(0.0));
    let far = max(vec4<f32>(1.0) - abs(vec4<f32>(x) - vec4<f32>(4.0, 5.0, 6.0, 7.0)), vec4<f32>(0.0));
    return dot(lo, near) + dot(hi, far);
}

fn fabric_sheen_albedo(n_dot_v: f32) -> f32 {
    return fabric_table(fabric.sheen_albedo_lo, fabric.sheen_albedo_hi, n_dot_v);
}

// What of the fuzz on a facet depends on the view alone: (n.v, the fitted lobe's two terms, its
// reflectance), the three tables read with one set of weights.
fn fabric_view_of(cosine: f32) -> vec4<f32> {
    let n_dot_v = max(cosine, 1e-4);
    let x = clamp(1.0 - n_dot_v, 0.0, 1.0) * 7.0;
    let near = max(vec4<f32>(1.0) - abs(vec4<f32>(x) - vec4<f32>(0.0, 1.0, 2.0, 3.0)), vec4<f32>(0.0));
    let far = max(vec4<f32>(1.0) - abs(vec4<f32>(x) - vec4<f32>(4.0, 5.0, 6.0, 7.0)), vec4<f32>(0.0));
    return vec4<f32>(
        n_dot_v,
        dot(fabric.sheen_a_lo, near) + dot(fabric.sheen_a_hi, far),
        dot(fabric.sheen_b_lo, near) + dot(fabric.sheen_b_hi, far),
        dot(fabric.sheen_albedo_lo, near) + dot(fabric.sheen_albedo_hi, far));
}

// The unit tangent of the facet `n` that lies toward the view.
fn fabric_toward_view(n: vec3<f32>, cosine: f32) -> vec3<f32> {
    let x = fabric_view - n * cosine;
    let x2 = dot(x, x);
    if (x2 > 1e-8) { return x * inverseSqrt(x2); }
    return safe_scene_tangent(vec3<f32>(1.0, 0.0, 0.0) - n * n.x);
}

// The mean normal's part of the fuzz, kept for the lights. `shortening` is the length of the
// yarns' mean normal: the mean of their cosines to the view is the mean normal's cosine times
// it, and the tables are read there. Yarn sides turned from the view reflect more fuzz than
// the cloth's own normal does, and at a distance they are all that is left of the yarns.
fn fabric_set_mean(n: vec3<f32>, shortening: f32) {
    let cosine = dot(n, fabric_view);
    fabric_mean_n = n;
    fabric_mean_x = fabric_toward_view(n, cosine);
    fabric_mean_view = fabric_view_of(cosine * shortening);
    fabric_plain_fuzz = fabric.sheen.rgb * (fabric_sheen_weight * fabric_mean_view.w / PI);
}

// The fuzz's reflectance over five facets of the normals' distribution: the mean and one
// deviation each way along u and v (`du`, `dv`: those steps in the world).
fn fabric_facets_albedo(mean: vec3<f32>, du: vec3<f32>, dv: vec3<f32>, v: vec3<f32>) -> f32 {
    return 0.33333334 * fabric_sheen_albedo(abs(dot(normalize(mean), v)))
        + 0.16666667 * (fabric_sheen_albedo(abs(dot(normalize(mean + du), v)))
            + fabric_sheen_albedo(abs(dot(normalize(mean - du), v)))
            + fabric_sheen_albedo(abs(dot(normalize(mean + dv), v)))
            + fabric_sheen_albedo(abs(dot(normalize(mean - dv), v))));
}

// Read the fabric at the head of the fragment shader (uniform control flow: derivatives).
// `mr` is the garment's own metal-rough texel: blue is wear (cloth is not a metal), which takes
// the yarn relief out and lets the garment's own colour show, in the hollows first. A garment
// without that map (`own_map`: the binding is then a white texture) is not worn.
fn fabric_begin(uv1: vec2<f32>, world_pos: vec3<f32>, geo_normal: vec3<f32>, mr: vec4<f32>, own_map: bool, lod_bias: f32) {
    fabric_mr = mr;
    let wear = select(0.0, clamp(mr.b, 0.0, 1.0), own_map);
    let tiles = uv1 * fabric.tile.x;
    // (the mip level from the coordinates as they are: a cell's move must leave no mip seam)
    let scale = exp2(lod_bias);
    let gx = dpdx(tiles) * scale;
    let gy = dpdy(tiles) * scale;
    var map_gx = gx;
    var map_gy = gy;
    var at = tiles;
    // Count threads before moving cells so each runs on across them.
    let yarns = fabric.threads.zw;
    let pos = tiles * yarns;
    let index = floor(pos);
    let footprint = max(length(gx * yarns), length(gy * yarns));
    let fade = 1.0 - smoothstep(0.5, 2.0, footprint);
    if (fabric.threads.x > 0.0 && fade > 0.0) {
        let axis = vec2<u32>(0x68E31DA4u, 0xB5297A4Du);
        let seeds = (vec2<u32>(vec2<i32>(index)) * 0x9E3779B1u) ^ axis;
        let own = vec2<f32>(fabric_deviate(seeds.x), fabric_deviate(seeds.y));
        let groups = vec2<u32>(vec2<i32>(floor(index / 5.0)));
        let keys = (groups * 0x85EBCA77u) ^ vec2<u32>(0x1B56C4E9u, 0xC2B2AE35u);
        let shared_width = vec2<f32>(fabric_deviate(keys.x), fabric_deviate(keys.y));
        let z = fabric.threads.x * (0.6 * shared_width + 0.8 * own);
        let p = mix(vec2<f32>(1.0), clamp(exp(z), vec2<f32>(0.6), vec2<f32>(1.75)), fade);
        // Stretch the middle at the expense of the gap, keeping both edges fixed.
        let d = 2.0 * fract(pos) - 1.0;
        let t = abs(d);
        let within = 0.5 + 0.5 * sign(d) * (t / p + (1.0 - 1.0 / p) * t * t);
        at = (index + within) / yarns;
        // Only the fabric maps follow the local stretch of each thread.
        let slope = 1.0 / p + 2.0 * (1.0 - 1.0 / p) * t;
        map_gx *= slope;
        map_gy *= slope;
    }
    let unshifted = at;
    let cell = floor(tiles);
    if (fabric.tile.w > 0.5) {
        at += fabric_cell_shift(cell);
    }
    // (the colour one level sharper than the footprint's: a texel of that level under bilinear
    // filtering covers the pixel, where the footprint's own level blends two pixels' worth and
    // loses a third of the cloth's grain at a distance; its mean is the same at every level)
    let colour = fabric_colour_at(at, map_gx * 0.5, map_gy * 0.5);
    var multiplier = colour.rgb;
    if (fabric.tile.w > 0.5) {
        multiplier = fabric_border_colour(multiplier, tiles, cell, unshifted, map_gx * 0.5, map_gy * 0.5);
    }
    let packed = textureSampleGrad(fabric_packed_tex, fabric_samp, at, map_gx, map_gy);
    let height = packed.g;
    // (worn cloth: at full wear the garment's colour alone; before that the hollows first)
    let shown = wear * (1.0 - height * (1.0 - wear));
    let contrast = fabric.look.x;
    if (contrast != 1.0) {
        // Every mip averages to one. Match the slope there without going below black.
        let one = vec3<f32>(1.0);
        let dark = pow(multiplier, vec3<f32>(contrast));
        let bright = one + contrast * (multiplier - one);
        let cap = max(vec3<f32>(1.55), multiplier);
        multiplier = select(dark, min(bright, cap), multiplier >= one);
    }
    if (fabric.threads.y > 0.0) {
        // Read the thread's centre, but filter over every thread the pixel covers.
        let across = (index + 0.5) / 1024.0;
        let along = uv1 / (0.018 * 64.0);
        let knots_per_tile = 1.0 / (fabric.tile.x * 0.018 * 64.0);
        let warp_scale = vec2<f32>(yarns.x / 1024.0, knots_per_tile);
        let weft_scale = vec2<f32>(yarns.y / 1024.0, knots_per_tile);
        let warp = textureSampleGrad(fabric_thread_tex, fabric_samp, vec2<f32>(across.x, along.y),
                                     gx * warp_scale, gy * warp_scale).rb;
        let weft = textureSampleGrad(fabric_thread_tex, fabric_samp, vec2<f32>(across.y, along.x),
                                     gx.yx * weft_scale, gy.yx * weft_scale).ga;
        // The variance keeps the mean brightness when one pixel covers several threads.
        let sigma = fabric.threads.y;
        let mean = vec2<f32>(warp.x, weft.x);
        let variance = max(vec2<f32>(warp.y, weft.y) - mean * mean, vec2<f32>(0.0));
        let shade = clamp(exp(sigma * mean + 0.5 * sigma * sigma * variance), vec2<f32>(0.55), vec2<f32>(1.5));
        // Android has no coarser packed mip to blend the warp and weft.
        let warp_share = mix(0.5, packed.a, fade);
        multiplier *= mix(shade.y, shade.x, warp_share);
    }
    fabric_colour = mix(multiplier, vec3<f32>(1.0), shown);
    fabric_occlusion = mix(colour.a, 1.0, wear);
    fabric_hollows = mix(colour.a / max(fabric.relief.z, 0.01), 1.0, wear);
    fabric_roughness_scale = mix(packed.r / max(fabric.range.w, 0.01), 1.0, wear);
    fabric_thread = height;
    fabric_sheen_weight = packed.b;
    let relief = 1.0 - wear;
    let slopes = relief * fabric.look.y;
    fabric_raised = relief * min(fabric.look.y, 1.0);
    // (without the normal map the yarns' slopes are still there, unseen: the whole tile's)
    fabric_spread = fabric.relief.xy * slopes;
    fabric_mean = vec3<f32>(0.0, 0.0, sqrt(max(1.0 - dot(fabric_spread, fabric_spread), 0.05)));
    if (FABRIC_NORMAL) {
        // xy: the mean normal's, as the mip averaged them; zw: the spread about it
        // Read twice. The level of the pixel's footprint has the yarns' whole spread under the
        // pixel; half a level above it the mean still differs from pixel to pixel, as the yarns
        // do. (A whole level above, the weave stood out by up to two thirds too much under a low
        // sun where a pixel is as wide as a yarn, and flickered twice as much; at the
        // footprint's own level it is a quarter too faint where a pixel holds half a repeat.)
        // Shading goes by the sharper mean, with the spread about it that keeps the
        // footprint's second moment: so the light is right on average and the cloth's grain
        // is not blended away before it is shaded, which at a low sun is half its contrast.
        let wide = textureSampleGrad(fabric_normal_tex, fabric_samp, at, map_gx, map_gy);
        let nm = textureSampleGrad(fabric_normal_tex, fabric_samp, at, map_gx * 0.70710678, map_gy * 0.70710678);
        let wide_mean = wide.xy * 2.0 - 1.0;
        let sharp_mean = nm.xy * 2.0 - 1.0;
        let second = wide_mean * wide_mean + wide.zw * wide.zw;
        let mean = sharp_mean * slopes;
        fabric_spread = sqrt(max(second - sharp_mean * sharp_mean, nm.zw * nm.zw)) * slopes;
        fabric_mean = vec3<f32>(mean, sqrt(max(1.0 - dot(mean, mean) - dot(fabric_spread, fabric_spread), 0.0025)));
    }
    fabric_tangent_normal = normalize(fabric_mean);
    // (what the mip's average lost of the normals' spread widens the lobe as well)
    fabric_variance = dot(fabric_spread, fabric_spread);
    fabric_framed = false;
    fabric_facets = false;
    // (until `fabric_yarn` has the shading normal; a shading that never calls it keeps these)
    fabric_under = normalize(geo_normal);
    fabric_world_mean = fabric_under * fabric_mean.z;
    // The fabric normal's frame comes from these: TANGENT belongs to the first coordinates.
    fabric_dp1 = dpdx(world_pos);
    fabric_dp2 = dpdy(world_pos);
    fabric_duv1 = dpdx(uv1);
    fabric_duv2 = dpdy(uv1);
    // The fuzz's light is not also the base's: the base gives up what the fuzz reflects, over
    // the same facets (in the frame of the garment's own normal: its folds' normal map comes
    // later, and moves this little).
    let v = normalize(lighting.camera_pos.xyz - world_pos);
    fabric_view = v;
    let under = normalize(geo_normal);
    fabric_set_mean(under, length(fabric_mean));
    var albedo = fabric_mean_view.w;
    let det = fabric_duv1.x * fabric_duv2.y - fabric_duv1.y * fabric_duv2.x;
    let size = dot(fabric_duv1, fabric_duv1) + dot(fabric_duv2, fabric_duv2);
    if (FABRIC_NORMAL && FABRIC_DETAIL >= 2 && fabric_variance > 1e-5 && abs(det) > 1e-6 * size * size) {
        let tbn = compute_tbn(fabric_dp1, fabric_dp2, fabric_duv1, fabric_duv2, under);
        let over_facets = fabric_facets_albedo(tbn * fabric_mean, 1.7320508 * fabric_spread.x * tbn[0], 1.7320508 * fabric_spread.y * tbn[1], v);
        albedo = select(over_facets, mix(albedo, over_facets, fabric_fine), FABRIC_BLEND);
    }
    fabric_sky_seen = fabric_seen_sky(under);
    albedo *= fabric_sky_seen;
    let sheen_max = max(fabric.sheen.r, max(fabric.sheen.g, fabric.sheen.b));
    fabric_kept = max(1.0 - fabric_sheen_weight * sheen_max * albedo, 0.0);
    fabric_colour *= fabric_kept;
}

// The shading normal with the fabric's yarns on it, in place of the scene shader's own weave
// (xyz; w is that weave's roughness term, none here). `n` already has the garment's folds.
fn fabric_yarn(n: vec3<f32>) -> vec4<f32> {
    fabric_under = n;
    fabric_world_mean = n * fabric_mean.z;
    if (!FABRIC_NORMAL) { return vec4<f32>(n, 0.0); }
    // (a triangle without area in the second coordinates has no frame: the normal as it was)
    let det = fabric_duv1.x * fabric_duv2.y - fabric_duv1.y * fabric_duv2.x;
    let size = dot(fabric_duv1, fabric_duv1) + dot(fabric_duv2, fabric_duv2);
    if (abs(det) <= 1e-6 * size * size || size <= 0.0) { return vec4<f32>(n, 0.0); }
    // (compute_tbn follows the coordinates as they run on screen, mirrored or not)
    let tbn = compute_tbn(fabric_dp1, fabric_dp2, fabric_duv1, fabric_duv2, n);
    let mapped = tbn * fabric_tangent_normal;
    if (dot(mapped, mapped) <= 1e-12) { return vec4<f32>(n, 0.0); }
    fabric_world_mean = tbn * fabric_mean;
    fabric_world_u = tbn[0] * fabric_spread.x;
    fabric_world_v = tbn[1] * fabric_spread.y;
    fabric_framed = true;
    let yarn = normalize(mapped);
    if (FABRIC_DETAIL >= 2 && fabric_variance > 1e-5) {
        let du = 1.7320508 * fabric_world_u;
        let dv = 1.7320508 * fabric_world_v;
        fabric_facet_n[0] = normalize(fabric_world_mean);
        fabric_facet_n[1] = normalize(fabric_world_mean + du);
        fabric_facet_n[2] = normalize(fabric_world_mean - du);
        fabric_facet_n[3] = normalize(fabric_world_mean + dv);
        fabric_facet_n[4] = normalize(fabric_world_mean - dv);
        for (var i = 0; i < 5; i++) {
            let facet = fabric_facet_n[i];
            let cosine = dot(facet, fabric_view);
            fabric_facet_x[i] = fabric_toward_view(facet, cosine);
            fabric_facet_view[i] = fabric_view_of(cosine);
        }
        fabric_mean_n = fabric_facet_n[0];
        fabric_mean_x = fabric_facet_x[0];
        fabric_mean_view = fabric_facet_view[0];
        fabric_plain_fuzz = fabric.sheen.rgb * (fabric_sheen_weight * fabric_mean_view.w / PI);
        fabric_facets = true;
    }
    if (!fabric_facets || FABRIC_BLEND) {
        let fine_fuzz = fabric_plain_fuzz;
        // (Once a pixel holds most of a repeat of the weave, its mean normal is what chance left
        // of the yarns', and the fuzz goes by the cloth's own: what `fabric_far_fuzz` adds is
        // counted from there. At the pixel's mean the fuzz, which is thrown forward, grew where
        // the yarns turn from a low sun, and took a third of the cloth's contrast at 4 m.)
        let held = sqrt(abs(det) * fabric.tile.y * fabric.tile.z) * fabric.tile.x;
        let far = select(0.0, smoothstep(0.2, 0.6, held), FABRIC_DETAIL >= 1);
        fabric_set_mean(normalize(mix(yarn, n, far)), length(fabric_mean));
        if (FABRIC_BLEND && fabric_facets) { fabric_plain_fuzz = mix(fabric_plain_fuzz, fine_fuzz, fabric_fine); }
    }
    return vec4<f32>(yarn, 0.0);
}

// One yarn facet's share of a light: its cosine, and the dimming of facets that face the light
// more than the cloth itself does (they stand in their neighbours' shade), in the form the
// reference renderer gives a tilted shading normal.
fn fabric_facet(cosine: f32, facing: f32, cloth_cosine: f32) -> f32 {
    if (cosine <= 0.0) { return 0.0; }
    if (!FABRIC_FACET_SHADE) { return cosine; }
    let g = clamp(cloth_cosine / max(cosine * facing, 1e-6), 0.0, 1.0);
    return cosine * (g + g * g - g * g * g);
}

// What a light gives a pixel's worth of yarns: the mean of each facet's share, not the share of
// their mean normal. A mip holds the mean normal and the spread about it along u and v; the
// facets' cosines are taken as normally distributed and summed at three points. With steep
// yarns the difference is a fifth of the light at a high sun and more at a low one, and it
// would change with distance.
fn fabric_n_dot_l(n: vec3<f32>, l: vec3<f32>) -> f32 {
    // The factors were fitted with the same shade even on a single facet.
    if (FABRIC_DETAIL < 1 || fabric_variance <= 1e-5) { return fabric_lamp_n_dot_l(n, l); }
    let cloth = dot(fabric_under, l);
    if (cloth <= 0.0) { return 0.0; }
    let mean = dot(fabric_world_mean, l);
    var spread: f32;
    if (fabric_framed) {
        let u = dot(fabric_world_u, l);
        let v = dot(fabric_world_v, l);
        spread = sqrt(u * u + v * v);
    } else {
        // (no frame: the spread as if the same all round)
        spread = sqrt(0.5 * fabric_variance * max(1.0 - cloth * cloth, 0.0));
    }
    let step = 1.7320508 * spread;
    return 0.66666667 * fabric_facet(mean, fabric_mean.z, cloth)
        + 0.16666667 * (fabric_facet(mean - step, fabric_mean.z, cloth) + fabric_facet(mean + step, fabric_mean.z, cloth));
}

// The garment's roughness with the fabric's variation about its own mean, and the normal map's
// lost spread: half of it, as the spread is the sum of two directions' and a lobe is as wide in
// each. (One such lobe against the sum over the texels, six real fabrics under 18 lights and
// views each: 11 % off with half of it, 15 % with all, 24 % with none.)
fn fabric_roughness(roughness: f32) -> f32 {
    let r = clamp(roughness * fabric_roughness_scale, 0.045, 1.0);
    let alpha = r * r;
    fabric_alpha2 = alpha * alpha;
    return sqrt(sqrt(clamp(alpha * alpha + 0.5 * fabric_variance, 0.0, 1.0)));
}

// The roughness that masks the reflection: the yarns' own. (Their spread turns facets about and
// hides none; masked by the widened roughness, a low light's reflection was a fifth too weak.)
fn fabric_masking(widened: f32) -> f32 {
    return min(widened, fabric_alpha2);
}

// The fuzz's lobe for one light on a facet `n` whose tangent toward the view is `x`, and
// `view` = (n.v, the lobe's two terms, its reflectance): a clamped cosine transformed by a matrix
// that depends on the view's angle, the form multiple scattering in a layer of fibres is fitted
// with (fabric_fuzz_fit.rs, or the fabric's own numbers).
fn fabric_sheen_lobe(n: vec3<f32>, x: vec3<f32>, view: vec4<f32>, l: vec3<f32>) -> f32 {
    let n_dot_l = dot(n, l);
    if (n_dot_l <= 0.0) { return 0.0; }
    let w = vec3<f32>(view.y * dot(l, x) + view.z * n_dot_l, view.y * dot(l, cross(n, x)), n_dot_l);
    let len2 = dot(w, w);
    return view.w * w.z * view.y * view.y / (PI * len2 * len2 * max(n_dot_l, 1e-4));
}

// Where a light stands in the tables by view and light: between which two rows, the columns'
// weights, and the cosine of the angle between view and light round the cloth's normal.
struct FabricAt {
    row: u32,
    between_rows: f32,
    by_light: vec4<f32>,
    turn: f32,
};
fn fabric_at(l: vec3<f32>) -> FabricAt {
    let x = clamp(1.0 - dot(fabric_under, fabric_view), 0.0, 1.0) * 7.0;
    // (the two rows on either side of x: weighting all eight, as the small tables are read, cost a
    // quarter of what level 1 adds to a plain surface)
    let row = min(u32(x), 6u);
    let n_dot_l = dot(fabric_under, l);
    let y = clamp(n_dot_l * 4.0 - 0.5, 0.0, 3.0);
    let by_light = max(vec4<f32>(1.0) - abs(vec4<f32>(y) - vec4<f32>(0.0, 1.0, 2.0, 3.0)), vec4<f32>(0.0));
    // the view and the light as they lie on the cloth
    let on_cloth_v = fabric_view - fabric_under * dot(fabric_under, fabric_view);
    let on_cloth_l = l - fabric_under * n_dot_l;
    // (a light that stands straight over the cloth comes from no side: from the table's last row,
    // its cosine 7/8, the turn goes to none there, where its sign changes)
    let turn = dot(on_cloth_v, on_cloth_l) * inverseSqrt(max(dot(on_cloth_v, on_cloth_v), 1e-8))
        * min(inverseSqrt(max(dot(on_cloth_l, on_cloth_l), 1e-8)), 2.0655911);
    return FabricAt(row, x - f32(row), by_light, turn);
}

// The fuzz lobe below the highest level: `lobe`, the mean normal's, and what the yarn sides add
// to it (`sheen_far`, the whole tile's figure), by how much of the tile's spread of normals the
// pixel holds: none where it sees single yarns.
fn fabric_far_fuzz(at: FabricAt, lobe: f32) -> f32 {
    let tile = dot(fabric.relief.xy, fabric.relief.xy);
    if (tile <= 1e-6) { return lobe; }
    let row = mix(fabric.sheen_far[at.row], fabric.sheen_far[at.row + 1u], at.between_rows);
    let turn = mix(fabric.sheen_far_turn[at.row], fabric.sheen_far_turn[at.row + 1u], at.between_rows);
    return max(lobe + dot(row + turn * at.turn, at.by_light) * clamp(fabric_variance / tile, 0.0, 1.0), 0.0);
}

// Keep the plain light where a pixel sees single yarns.
var<private> fabric_sun: bool = false;

fn fabric_level0(l: vec3<f32>) -> vec2<f32> {
    // Other directional lights can call the same light function.
    if (!fabric_sun) { return vec2<f32>(1.0); }
    let factors = fabric_tile_factors(l);
    // Light from behind must gain nothing from the yarns.
    return select(factors, min(factors, vec2<f32>(1.0)), dot(fabric_under, l) <= 0.0);
}

fn fabric_tile_factors(l: vec3<f32>) -> vec2<f32> {
    let tile = dot(fabric.relief.xy, fabric.relief.xy);
    if (tile <= 1e-6) { return vec2<f32>(1.0); }
    let at = fabric_at(l);
    let diffuse = mix(fabric.level0_diffuse[at.row], fabric.level0_diffuse[at.row + 1u], at.between_rows);
    let diffuse_turn = mix(fabric.level0_diffuse_turn[at.row], fabric.level0_diffuse_turn[at.row + 1u], at.between_rows);
    let fuzz = mix(fabric.level0_fuzz[at.row], fabric.level0_fuzz[at.row + 1u], at.between_rows);
    let fuzz_turn = mix(fabric.level0_fuzz_turn[at.row], fabric.level0_fuzz_turn[at.row + 1u], at.between_rows);
    let factors = vec2<f32>(dot(diffuse + diffuse_turn * at.turn, at.by_light),
                            dot(fuzz + fuzz_turn * at.turn, at.by_light));
    return mix(vec2<f32>(1.0), max(factors, vec2<f32>(0.0)), clamp(fabric_variance / tile, 0.0, 1.0));
}

// The factors of one light on the diffuse part (x) and the fuzz (y): what is seen of raised yarns at
// this angle, and how it is lit, beside the smooth cloth's whole.
fn fabric_seen(at: FabricAt) -> vec2<f32> {
    // (the reduced shadings read no normals and take the whole tile's figures: left as they were)
    if (!FABRIC_NORMAL) { return vec2<f32>(1.0); }
    let base = mix(fabric.seen_base[at.row], fabric.seen_base[at.row + 1u], at.between_rows);
    let base_turn = mix(fabric.seen_base_turn[at.row], fabric.seen_base_turn[at.row + 1u], at.between_rows);
    let fuzz = mix(fabric.seen_fuzz[at.row], fabric.seen_fuzz[at.row + 1u], at.between_rows);
    let fuzz_turn = mix(fabric.seen_fuzz_turn[at.row], fabric.seen_fuzz_turn[at.row + 1u], at.between_rows);
    let seen = vec2<f32>(dot(base + base_turn * at.turn, at.by_light),
                         dot(fuzz + fuzz_turn * at.turn, at.by_light));
    return mix(vec2<f32>(1.0), max(seen, vec2<f32>(0.0)), fabric_raised);
}
fn fabric_seen_sky(n: vec3<f32>) -> f32 {
    if (FABRIC_DETAIL < 1 || !FABRIC_NORMAL) { return 1.0; }
    return mix(1.0, fabric_table(fabric.seen_sky_lo, fabric.seen_sky_hi, abs(dot(n, fabric_view))), fabric_raised);
}

// The specular and fuzz lobes of a pixel's worth of yarns for one light, per unit of the light
// they take together (`whole`, fabric_n_dot_l). The sun's are summed over the five facets, each
// with its share of the light: the lobes of the mean normal alone lose the steep yarn sides,
// which is most of what cloth reflects back at a distance. Below that level the sun's fuzz is
// the mean normal's lobe. (A lamp never comes here: `fabric_plain_fuzz`.)
// `mean_normal_specular` is the scene shader's own.
//
// The reflection: at the highest level summed over the same facets, each with the yarns' own
// roughness. Below it the scene's one lobe (`specular`), as wide as the yarns' spread makes it,
// with the masking of their own roughness in place of the widened one's (`fabric_masking`).
fn fabric_lobes(l: vec3<f32>, h: vec3<f32>, fresnel: vec3<f32>, whole: f32, specular: vec3<f32>) -> vec3<f32> {
    let mean_normal_specular = specular * fabric_kept;
    if (FABRIC_DETAIL == 0 && FABRIC_NORMAL) {
        let factors = fabric_level0(l);
        // The fuzz ratio already includes its share of n.l.
        fabric_base_seen = factors.x;
        return mean_normal_specular + fabric_plain_fuzz * factors.y;
    }
    if (FABRIC_DETAIL < 1) { return mean_normal_specular + fabric_plain_fuzz; }
    let at = fabric_at(l);
    let cloth = dot(fabric_under, l);
    // Light from behind reads the first column, but must gain nothing from the yarns.
    let factors = fabric_seen(at);
    let seen = select(factors, min(factors, vec2<f32>(1.0)), cloth <= 0.0);
    fabric_base_seen = seen.x;
    var coarse = vec3<f32>(0.0);
    if (FABRIC_BLEND || !fabric_facets || whole <= 1e-5) {
        coarse = mean_normal_specular
            + fabric.sheen.rgb * (fabric_sheen_weight * seen.y * fabric_far_fuzz(at, fabric_sheen_lobe(fabric_mean_n, fabric_mean_x, fabric_mean_view, l)));
        if (!fabric_facets || whole <= 1e-5) { return coarse; }
    }
    var fuzz = 0.0;
    var mirror = 0.0;
    for (var i = 0; i < 5; i++) {
        let facet = fabric_facet_n[i];
        let n_dot_l = dot(facet, l);
        if (n_dot_l <= 0.0) { continue; }
        let view = fabric_facet_view[i];
        let share = select(0.16666667, 0.33333334, i == 0) * fabric_facet(n_dot_l, dot(facet, fabric_under), cloth);
        fuzz += share * fabric_sheen_lobe(facet, fabric_facet_x[i], view, l);
        mirror += share * d_ggx(clamp(dot(facet, h), 0.0, 1.0), fabric_alpha2) * v_smith_ggx_correlated(n_dot_l, view.x, fabric_alpha2);
    }
    let fine = (mirror * fabric_kept) * fresnel / whole + fuzz * (seen.y * fabric_sheen_weight / whole) * fabric.sheen.rgb;
    if (FABRIC_BLEND) { return mix(coarse, fine, fabric_fine); }
    return fine;
}

// What the yarns under the pixel take of light from all around, as a share of what the cloth's
// own plane takes: `fabric_facet` summed over the hemisphere. A yarn side sees part of the sky
// behind the cloth's horizon and stands in its neighbours' shade for part of the rest. The share
// depends on the side's tilt alone and falls nearly in a line with its squared sine (within
// 0.05 up to a squared sine of 0.8), so its mean over the yarns is the line at their mean squared
// sine, which the moments hold: 1 - z^2, whatever the pixel's size.
fn fabric_sky_share() -> f32 {
    if (!FABRIC_FACET_SHADE) { return 1.0; }
    return 1.0 - 0.505 * clamp(1.0 - fabric_mean.z * fabric_mean.z, 0.0, 1.0);
}

// What the cloth's own relief leaves of light from all around: the yarns' share, or with their
// shading turned off the fabric's occlusion map. Not both: they are two measures of the same
// hollows. Against five real fabrics path traced as true relief under an even sky, the diffuse
// light was 0.14 of the sky too dark on average with both and 0.09 with the share alone.
// Without the normal map the share is the whole tile's, one number: the occlusion map then
// gives its pattern and the share the level.
fn fabric_sky_light() -> f32 {
    if (!FABRIC_FACET_SHADE) { return fabric_occlusion; }
    if (!FABRIC_NORMAL) { return fabric_sky_share() * fabric_hollows; }
    return fabric_sky_share();
}

// How much of the sky the yarns' surface reflects is read at these two: the yarns' mean cosine to
// the view (the mean normal's times its length, as the fuzz's) and their own roughness, without
// the spread of their normals. That spread widens where the reflection comes from, not how much
// there is: read at the widened roughness and facing the view, five real fabrics reflected 30 to
// 40 % too little; so read, and times the yarns' share of the sky, they were within 6 % of the
// path tracer.
fn fabric_sky_cosine(n_dot_v: f32) -> f32 {
    return n_dot_v * length(fabric_mean);
}
fn fabric_sky_roughness() -> f32 {
    return sqrt(sqrt(fabric_alpha2));
}

// The fuzz under light from all around, over the same five facets. Below that level, the mean
// normal's, read as the base's loss to the fuzz is (`fabric_begin`), at the yarns' mean cosine to
// the view: the cloth's own normal seen head on reflects half of what its yarn sides do, and
// under a low sun the sky is a large part of the light.
fn fabric_sheen_ambient() -> vec3<f32> {
    var albedo = fabric_mean_view.w;
    if (fabric_facets) {
        let over_facets = 0.33333334 * fabric_facet_view[0].w
            + 0.16666667 * (fabric_facet_view[1].w + fabric_facet_view[2].w + fabric_facet_view[3].w + fabric_facet_view[4].w);
        albedo = select(over_facets, mix(albedo, over_facets, fabric_fine), FABRIC_BLEND);
    }
    return fabric.sheen.rgb * (fabric_sheen_weight * albedo * fabric_sky_seen);
}

// The two strongest lights at the pixel, after their shadows: the direction to each times its
// strength (how much of it falls on the cloth), the strength, and the light. Only these are summed
// over the yarns. Lights from nearly one direction are one light here: a flame made of several
// would otherwise take both places, and stand for the light from every other side as well.
const FABRIC_SUMMED: i32 = 2;
const FABRIC_ONE_LIGHT: f32 = 0.94; // (the cosine: 20 degrees apart)
var<private> fabric_plain: vec3<f32> = vec3<f32>(0.0);
var<private> fabric_first_l: vec3<f32> = vec3<f32>(0.0);
var<private> fabric_first_light: vec3<f32> = vec3<f32>(0.0);
var<private> fabric_first: f32 = 0.0;
var<private> fabric_second_l: vec3<f32> = vec3<f32>(0.0);
var<private> fabric_second_light: vec3<f32> = vec3<f32>(0.0);
var<private> fabric_second: f32 = 0.0;

// The light on the mean normal alone, dimmed as one facet is: none from behind the cloth.
fn fabric_lamp_n_dot_l(n: vec3<f32>, l: vec3<f32>) -> f32 {
    let n_dot_l = max(dot(n, l), 0.0);
    if (FABRIC_DETAIL < 1) { return n_dot_l; }
    return fabric_facet(n_dot_l, fabric_tangent_normal.z, max(dot(fabric_under, l), 0.0));
}

// One light stands for choice.
fn fabric_consider(l: vec3<f32>, light: vec3<f32>) {
    if (FABRIC_DETAIL < 1) { return; }
    let strength = max(light.r, max(light.g, light.b)) * dot(fabric_under, l);
    if (strength <= 0.0) { return; }
    if (dot(fabric_first_l, l) > FABRIC_ONE_LIGHT * fabric_first) {
        fabric_first_l += strength * l;
        fabric_first += strength;
        fabric_first_light += light;
        return;
    }
    if (dot(fabric_second_l, l) > FABRIC_ONE_LIGHT * fabric_second) {
        fabric_second_l += strength * l;
        fabric_second += strength;
        fabric_second_light += light;
    } else if (strength > fabric_second) {
        fabric_second_l = strength * l;
        fabric_second = strength;
        fabric_second_light = light;
    }
    if (fabric_second > fabric_first) {
        let l_before = fabric_first_l;
        let light_before = fabric_first_light;
        let before = fabric_first;
        fabric_first_l = fabric_second_l;
        fabric_first_light = fabric_second_light;
        fabric_first = fabric_second;
        fabric_second_l = l_before;
        fabric_second_light = light_before;
        fabric_second = before;
    }
}

// What the sum over the yarns adds to `plain`, all the lights taken at the mean normal: the two
// strongest are summed, and the others changed by the ratio the sum made to those. So the lights
// left out are right on average too, and little changes where two lamps change places. (Within
// bounds: yarns that face the chosen lamps need not face the others.) The second is summed only
// where it is more than a little beside the first.
fn fabric_strongest(plain: vec3<f32>, n: vec3<f32>, v: vec3<f32>, diffuse: vec3<f32>, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    if (FABRIC_DETAIL < 1 || fabric_first <= 0.0) { return vec3<f32>(0.0); }
    // (all of it read here: the light function below puts its light up for choice again)
    let beside = fabric_second / fabric_first;
    let first_l = normalize(fabric_first_l);
    let first_light = fabric_first_light;
    let second_toward = fabric_second_l;
    let second_light = fabric_second_light;
    var taken = shade_pbr_f0_lamp(n, v, first_l, first_light, 1.0, diffuse, f0, roughness);
    var summed = shade_pbr_f0(n, v, first_l, first_light, 1.0, diffuse, f0, roughness);
    if (FABRIC_SUMMED > 1 && beside > 0.1) {
        let part = smoothstep(0.1, 0.3, beside);
        let second_l = normalize(second_toward);
        taken += part * shade_pbr_f0_lamp(n, v, second_l, second_light, 1.0, diffuse, f0, roughness);
        summed += part * shade_pbr_f0(n, v, second_l, second_light, 1.0, diffuse, f0, roughness);
    }
    let ratio = clamp(summed / max(taken, vec3<f32>(1e-6)), vec3<f32>(0.7), vec3<f32>(1.3));
    return summed - taken + max(plain - taken, vec3<f32>(0.0)) * (ratio - 1.0);
}
