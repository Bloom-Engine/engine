struct Params {
    circle: vec4f, // focus, scale, cap, grid height
    band: vec4f, // near, far, minimum z, taps per quadrant, or blocks
    projection: vec4f, // A, B, orthographic, use current TAA key
    jitter: vec4f, // depth UV offset, inverse grid scale, unused
    kernel: array<vec4f, 60>, // one quadrant of texels, or the blocks of gather_blocks
}
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var scene_depth: texture_depth_2d;
@group(0) @binding(4) var depth_key: texture_2d<f32>;
@group(0) @binding(5) var aux: texture_2d<f32>;
@group(0) @binding(6) var near_tex: texture_2d<f32>;

struct Vertex {
    @builtin(position) pos: vec4f,
}
@vertex fn vs_main(@builtin(vertex_index) i: u32) -> Vertex {
    let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return Vertex(vec4f(uv * vec2f(2,-2) + vec2f(-1,1), 0, 1));
}

fn distance_at(pos: vec2f) -> f32 {
    let ortho = u.projection.z > 0.5;
    var d: f32;
    if u.projection.w > 0.5 {
        d = textureLoad(depth_key, vec2i(pos), 0).r;
        // Orthographic clip-W is constant, so TAA stores raw NDC depth just like scene_depth.
        if !ortho { return d; }
    } else {
        let uv = pos / vec2f(textureDimensions(src)) + u.jitter.xy;
        let size = vec2i(textureDimensions(scene_depth));
        let base = vec2i(floor(uv * vec2f(size) - 0.5));
        d = 1.0;
        for (var i = 0; i < 4; i++) {
            let q = clamp(base + vec2i(i & 1, i >> 1), vec2i(0), size - 1);
            d = min(d, textureLoad(scene_depth, q, 0));
        }
    }
    if ortho { return (u.projection.y - d) / u.projection.x; }
    if d >= 0.99999994 { return 10000.0; }
    return u.projection.y / (d + u.projection.x);
}

// Signed radius in grid cells. The two band edges have zero radius.
fn coc(z: f32) -> f32 {
    let delta = z - u.circle.x;
    let off = max(0.0, delta - u.band.y) + min(0.0, delta + u.band.x);
    return clamp(u.circle.y * off / max(z, u.band.z), -u.circle.z, u.circle.z) * u.circle.w;
}

// A 2x2 block carries one layer. Keep the colour of sharp blocks for
// extending the background under partial foreground coverage.
fn reduce(a: vec4f, b: vec4f, c: vec4f, d: vec4f) -> vec4f {
    let radii = vec4f(a.a,b.a,c.a,d.a);
    let far = max(max(a.a,b.a), max(c.a,d.a));
    let near = min(min(a.a,b.a), min(c.a,d.a));
    // When all samples are far, keep the closest surface's radius.
    // Otherwise a small light inherits the larger background disc at its edges.
    let r = select(select(far, near, -near >= far), near, near > 0.0);
    let w = select(saturate(radii * sign(r)), vec4f(1), r == 0.0);
    let color = a.rgb*w.x + b.rgb*w.y + c.rgb*w.z + d.rgb*w.w;
    return vec4f(color / max(dot(w,vec4f(1)), 0.00001), r);
}

@fragment fn prefilter(v: Vertex) -> @location(0) vec4f {
    let p = vec2i(v.pos.xy) * 2;
    let q = min(p + 1, vec2i(textureDimensions(src)) - 1);
    let a = textureLoad(src, p, 0).rgb;
    let b = textureLoad(src, vec2i(q.x,p.y), 0).rgb;
    let c = textureLoad(src, vec2i(p.x,q.y), 0).rgb;
    let d = textureLoad(src, q, 0).rgb;
    let lo = vec2f(p) + 0.5;
    let hi = vec2f(q) + 0.5;
    if u.projection.w < 0.5 {
        // One closest-depth footprint centred on the block. With a shared
        // radius all four colours have equal weight, even at an odd edge.
        let radius = coc(distance_at((lo + hi) * 0.5));
        return vec4f((a + b + c + d) * 0.25, radius);
    }
    return reduce(vec4f(a, coc(distance_at(lo))), vec4f(b, coc(distance_at(vec2f(hi.x,lo.y)))),
                  vec4f(c, coc(distance_at(vec2f(lo.x,hi.y)))), vec4f(d, coc(distance_at(hi))));
}

@fragment fn downsample(v: Vertex) -> @location(0) vec4f {
    let p = vec2i(v.pos.xy) * 2;
    let q = min(p + 1, vec2i(textureDimensions(src)) - 1);
    return reduce(textureLoad(src,p,0), textureLoad(src,vec2i(q.x,p.y),0),
                  textureLoad(src,vec2i(p.x,q.y),0), textureLoad(src,q,0));
}

struct Layers {
    @location(0) far: vec4f,
    @location(1) near: vec4f,
}

// On the far side of focus, larger discs are farther away. Fade them
// out over one centre radius (at least one cell), preserving equal caps.
fn unoccluded(radius: f32, center: f32) -> f32 {
    let occlusion = smoothstep(0.0, max(1.0, center), radius - center);
    return select(1.0, 1.0 - occlusion, center > 0.0);
}

// Gather the equivalent of scattering each source over its own disc.
// Rejecting by raw depth instead loses a nearer light against a distant
// background, even when both radii are capped at exactly the same value.
fn accumulate(layers: ptr<function, Layers>, s: vec4f, edge: f32, center: f32) {
    let sample = vec4f(s.rgb, 1);
    let area = max(1.0, 3.14159265 * s.a * s.a);
    let weight = saturate(abs(s.a) + edge) / area;
    let visible = unoccluded(s.a, center);
    // Extend sharp background under near silhouettes.
    let background = select(0.0, saturate(-center + edge), s.a == 0.0 && center < 0.0);
    (*layers).far += sample * select(background, weight * visible, s.a > 0.0);
    (*layers).near += sample * (weight * saturate(-s.a));
}

fn fetch(p: vec2i, last: vec2i) -> vec4f {
    return textureLoad(src, clamp(p, vec2i(0), last), 0);
}

@fragment fn gather(v: Vertex) -> Layers {
    let p = vec2i(v.pos.xy);
    let last = vec2i(textureDimensions(src)) - 1;
    let center = textureLoad(src,p,0);
    var layers: Layers;
    accumulate(&layers, center, 0.5, center.a);
    for (var i = 0; i < i32(u.band.w); i++) {
        let tap = u.kernel[i].xyz;
        let a = vec2i(tap.xy);
        let b = vec2i(-a.y,a.x);
        let edge = 0.5 - tap.z;
        accumulate(&layers, fetch(p+a, last), edge, center.a);
        accumulate(&layers, fetch(p+b, last), edge, center.a);
        accumulate(&layers, fetch(p-a, last), edge, center.a);
        accumulate(&layers, fetch(p-b, last), edge, center.a);
    }
    return normalised(layers, center.a);
}

fn normalised(layers: Layers, center: f32) -> Layers {
    let far = layers.far / max(layers.far.a, 0.00001);
    // A fully near disc has no exposed background. Normalise by the actual
    // discrete area here so a small quadrature error cannot reveal a sharp
    // point through what should be opaque foreground.
    let opaque = layers.far.a == 0.0 && center <= -1.0;
    let divisor = max(select(1.0, 0.00001, opaque), layers.near.a);
    return Layers(far, layers.near / divisor);
}

// What stands in a block's alpha beside the sign of its layer: a half float whose bits are
//   1024 + place + 115 * radius, the radius in 1/32 of a texel, to 8 texels.
// The place is where the block's light is. Spread over the texels of the layer, it is which of the
// four those are, a mask of 1 to 15, less 1. Otherwise it is
//   15 + x + 5 * (y + 5 * (texels - 1)),
// x and y from the first texel's centre in quarters of a texel, texels how many carry the layer.
// The largest is 30578. From 1024 up to 31743 every value is a normal, finite half float, so it
// survives the target unchanged.
const PLACES: u32 = 115u;
// The bits of a half float in the place they have in an f32, and 1024 as above.
const HALF_BITS: u32 = (112u << 10u) + 1024u;

fn area_of(radius: vec4f) -> vec4f {
    return max(vec4f(1), radius * radius);
}

// One 2x2 block for the gather's outer part. Without the mask an outline that crosses the block
// loses its coverage, and the background shines through what should be opaque. Without the place of
// a small light, its disc would stand still and then jump as the light moves.
@fragment fn reduce_block(v: Vertex) -> @location(0) vec4f {
    // One more block all round the picture repeats its outermost texels, as `fetch` does.
    let p = (vec2i(v.pos.xy) - 1) * 2;
    let last = vec2i(textureDimensions(src)) - 1;
    let a = fetch(p, last);
    let b = fetch(p + vec2i(1,0), last);
    let c = fetch(p + vec2i(0,1), last);
    let d = fetch(p + vec2i(1,1), last);
    let radii = vec4f(a.a, b.a, c.a, d.a);
    let far = max(max(a.a,b.a), max(c.a,d.a));
    let near = min(min(a.a,b.a), min(c.a,d.a));
    // As in `reduce`, but a near surface that can reach a cell outside the block's surroundings
    // always wins: a far sample less is made up for by its neighbours, missing coverage is not.
    let r = select(select(far, near, -near >= far || near <= -1.5), near, near > 0.0);
    // A texel of another radius counts as much as it would have with its own.
    let share = min(vec4f(1), area_of(vec4f(r)) / area_of(radii));
    let w = select(saturate(radii * sign(r)) * share, vec4f(1), r == 0.0);
    let total = max(dot(w, vec4f(1)), 0.00001);
    let color = (a.rgb*w.x + b.rgb*w.y + c.rgb*w.z + d.rgb*w.w) / total;

    let one = vec3f(1);
    let sums = vec4f(dot(a.rgb,one), dot(b.rgb,one), dot(c.rgb,one), dot(d.rgb,one));
    // The small constant spreads the light of a black block evenly.
    let light = w * (max(sums, vec4f(0)) + 0.0001);
    let at = vec2f(light.y + light.w, light.z + light.w) / max(dot(light, vec4f(1)), 0.0000001);
    var texels = vec4u(w >= vec4f(0.5));
    if all(texels == vec4u(0)) { texels = vec4u(1); }
    // Where the light would be if all texels were as bright.
    let middle = vec2f(w.y + w.w, w.z + w.w) / total;
    var place = dot(texels, vec4u(1,2,4,8)) - 1u;
    if distance(at, middle) > 0.1 {
        let quarters = vec2u(clamp(round(at * 4.0), vec2f(0), vec2f(4)));
        let count = u32(clamp(round(total), 1.0, 4.0));
        place = 15u + quarters.x + 5u * (quarters.y + 5u * (count - 1u));
    }
    let size = select(clamp(u32(round(abs(r) * 32.0)), 1u, 256u), 0u, r == 0.0);
    let bits = bitcast<f32>((HALF_BITS + place + PLACES * size) << 13u);
    return vec4f(color, select(bits, -bits, r < 0.0));
}

fn fetch_block(p: vec2i, last: vec2i) -> vec4f {
    return textureLoad(aux, clamp(p + 1, vec2i(0), last), 0);
}

// `accumulate` for the four texels of a block. `delta` is the way from the gathering cell to the
// first of them.
fn accumulate_block(layers: ptr<function, Layers>, s: vec4f, delta: vec2f, center: f32) {
    let bits = (bitcast<u32>(abs(s.a)) >> 13u) - HALF_BITS;
    let place = bits % PLACES;
    let size = f32(bits / PLACES) / 32.0;
    var radius = select(size, -size, s.a < 0.0);
    // On one surface the rounding must not change the coverage.
    if abs(radius - center) < 0.03125 { radius = center; }
    // A block in focus fills in behind near outlines, within the centre's radius.
    let reach = select(abs(radius), -center, radius == 0.0) + 0.5;
    let x = delta.x + vec4f(0,1,0,1);
    let y = delta.y + vec4f(0,0,1,1);
    let covers = saturate(reach - sqrt(x * x + y * y));
    var mask = place + 1u;
    var light = 0.0;
    if place >= 15u {
        let spot = place - 15u;
        let texels = spot / 25u + 1u;
        let at = vec2f(vec2u(spot % 5u, (spot / 5u) % 5u)) * 0.25;
        light = f32(texels) * saturate(reach - length(delta + at));
        mask = select(0u, 15u, texels == 4u);
    }
    var cover = dot(covers, vec4f((vec4u(mask) >> vec4u(0,1,2,3)) & vec4u(1)));
    if mask == 0u { cover = light; }
    if place < 15u { light = cover; }
    let sample = vec4f(s.rgb * light, cover);
    let area = max(1.0, 3.14159265 * radius * radius);
    let background = select(0.0, 1.0, radius == 0.0 && center < 0.0);
    (*layers).far += sample * select(background, unoccluded(radius, center) / area, radius > 0.0);
    (*layers).near += sample * (saturate(-radius) / area);
}

// The gather with fewer reads for large radii on the half grid: single texels in the 3x3 blocks
// round the cell, whole blocks outside them. Every texel under the aperture still counts, so a
// small light still gives an even disc, which a sparse or a turned pattern breaks into dots.
// Nothing filters the picture after this pass.
@fragment fn gather_blocks(v: Vertex) -> Layers {
    let p = vec2i(v.pos.xy);
    let last = vec2i(textureDimensions(src)) - 1;
    let last_block = vec2i(textureDimensions(aux)) - 1;
    let center = textureLoad(src, p, 0).a;
    let home = p >> vec2u(1);
    var layers: Layers;
    for (var i = 0; i < 9; i++) {
        let q = (home + vec2i(i % 3, i / 3) - 1) * 2;
        let x = vec2f(q - p);
        accumulate(&layers, fetch(q, last), 0.5 - length(x), center);
        accumulate(&layers, fetch(q + vec2i(1,0), last), 0.5 - length(x + vec2f(1,0)), center);
        accumulate(&layers, fetch(q + vec2i(0,1), last), 0.5 - length(x + vec2f(0,1)), center);
        accumulate(&layers, fetch(q + vec2i(1,1), last), 0.5 - length(x + vec2f(1,1)), center);
    }
    // The kernel is made for a cell that is its block's first texel. Mirror it for the others.
    let side = 1 - 2 * (p & vec2i(1));
    let first = vec2f(home * 2 - p);
    for (var i = 0; i < i32(u.band.w); i += 4) {
        let a = vec2i(u.kernel[i].xy) * side;
        let b = vec2i(u.kernel[i + 1].xy) * side;
        let c = vec2i(u.kernel[i + 2].xy) * side;
        let d = vec2i(u.kernel[i + 3].xy) * side;
        accumulate_block(&layers, fetch_block(home + a, last_block), first + vec2f(a * 2), center);
        accumulate_block(&layers, fetch_block(home + b, last_block), first + vec2f(b * 2), center);
        accumulate_block(&layers, fetch_block(home + c, last_block), first + vec2f(c * 2), center);
        accumulate_block(&layers, fetch_block(home + d, last_block), first + vec2f(d * 2), center);
    }
    return normalised(layers, center);
}

@fragment fn composite(v: Vertex) -> @location(0) vec4f {
    let pixel = vec2i(v.pos.xy);
    let sharp = textureLoad(src, pixel, 0);
    let radius = coc(distance_at(v.pos.xy));
    let uv = v.pos.xy * u.jitter.z / vec2f(textureDimensions(aux));
    let far = textureSampleLevel(aux, linear_sampler, uv, 0.0);
    let near = textureSampleLevel(near_tex, linear_sampler, uv, 0.0);
    let coverage = select(0.0, smoothstep(0.0, 2.0 * u.jitter.z, abs(radius)), far.a > 0.0);
    // Bilinear sampling mixes the normalised gather with empty texels (alpha 0), so divide again.
    let behind = mix(sharp.rgb, far.rgb / max(far.a, 0.00001), coverage);
    return vec4f(behind * (1.0 - near.a) + near.rgb, sharp.a);
}
