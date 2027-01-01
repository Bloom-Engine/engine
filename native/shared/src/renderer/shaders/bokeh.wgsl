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

// Gather the equivalent of scattering each source over its own disc.
// Rejecting by raw depth instead loses a nearer light against a distant
// background, even when both radii are capped at exactly the same value.
fn accumulate(layers: ptr<function, Layers>, s: vec4f, edge: f32, center: f32) {
    deposit(layers, s, saturate(abs(s.a) + edge), saturate(-center + edge), center);
}

// `cover` is how much of the sample lies within its own radius, `spread` within the centre's.
fn deposit(layers: ptr<function, Layers>, s: vec4f, cover: f32, spread: f32, center: f32) {
    let sample = vec4f(s.rgb, 1);
    let area = max(1.0, 3.14159265 * s.a * s.a);
    let weight = cover / area;
    // On the far side of focus, larger discs are farther away. Fade them
    // out over one centre radius (at least one cell), preserving equal caps.
    let occlusion = smoothstep(0.0, max(1.0, center), s.a - center);
    let visible = select(1.0, 1.0 - occlusion, center > 0.0);
    // Extend sharp background under near silhouettes.
    let background = select(0.0, spread, s.a == 0.0 && center < 0.0);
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
//   1024 + x + 5 * (y + 5 * (texels - 1 + 4 * radius)).
// x, y: where the block's light is, in quarters of a texel from its first texel's centre, 0 to 4.
// texels: how many of the four belong to the layer. radius: in 1/32 of a texel, to 8 texels.
// The largest is 26723. From 1024 up to 31743 every value is a normal, finite half float, so it
// survives the target unchanged.
struct Block {
    color: vec3f,
    radius: f32,
    texels: f32,
    offset: vec2f, // of the light, from the block's centre
}

// One 2x2 block for the gather's outer part. `reduce` chooses its layer and colour. Counting the
// texels that carry the layer keeps the coverage of an outline that crosses the block. Without the
// place of the light in it, a small disc would stand still and then jump as its light moves.
@fragment fn reduce_block(v: Vertex) -> @location(0) vec4f {
    let p = vec2i(v.pos.xy) * 2;
    let q = min(p + 1, vec2i(textureDimensions(src)) - 1);
    let a = textureLoad(src, p, 0);
    let b = textureLoad(src, vec2i(q.x,p.y), 0);
    let c = textureLoad(src, vec2i(p.x,q.y), 0);
    let d = textureLoad(src, q, 0);
    let block = reduce(a, b, c, d);
    // A block in focus has no radius. It only fills in behind near outlines.
    let w = select(saturate(vec4f(a.a,b.a,c.a,d.a) * sign(block.a)), vec4f(1), block.a == 0.0);
    // The small constant puts a black block's light at its centre.
    let sums = vec4f(dot(a.rgb,vec3f(1)), dot(b.rgb,vec3f(1)), dot(c.rgb,vec3f(1)), dot(d.rgb,vec3f(1)));
    let light = w * (max(sums, vec4f(0)) + 0.0001);
    let place = vec2f(light.y + light.w, light.z + light.w) / max(dot(light, vec4f(1)), 0.000001);
    let at = vec2u(clamp(round(place * 4.0), vec2f(0), vec2f(4)));
    let texels = u32(clamp(round(dot(w, vec4f(1))), 1.0, 4.0));
    let size = min(u32(round(abs(block.a) * 32.0)), 256u);
    let radius = select(max(size, 1u), 0u, block.a == 0.0);
    let bits = 1024u + at.x + 5u * (at.y + 5u * (texels - 1u + 4u * radius));
    let packed = unpack2x16float(bits).x;
    return vec4f(block.rgb, select(packed, -packed, block.a < 0.0));
}

fn unpack_block(s: vec4f) -> Block {
    var bits = (pack2x16float(vec2f(abs(s.a), 0)) & 0xffffu) - 1024u;
    let x = bits % 5u;
    bits /= 5u;
    let y = bits % 5u;
    bits /= 5u;
    let radius = f32(bits >> 2u) / 32.0;
    return Block(s.rgb, select(radius, -radius, s.a < 0.0), f32((bits & 3u) + 1u),
                 vec2f(vec2u(x, y)) * 0.25 - 0.5);
}

fn fetch_block(p: vec2i, last: vec2i) -> vec4f {
    return textureLoad(aux, clamp(p, vec2i(0), last), 0);
}

// `delta` is the way from the gathering cell to the block's centre.
fn accumulate_block(layers: ptr<function, Layers>, s: vec4f, delta: vec2f, center: f32) {
    let block = unpack_block(s);
    // A block is wider than a texel, so the rim of its disc is a little softer.
    let edge = 0.5 - 0.8 * length(delta + block.offset);
    deposit(layers, vec4f(block.color, block.radius),
            block.texels * saturate(0.8 * abs(block.radius) + edge),
            block.texels * saturate(-0.8 * center + edge), center);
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
    let middle = vec2f(home * 2 - p) + 0.5;
    for (var i = 0; i < i32(u.band.w); i += 4) {
        let a = vec2i(u.kernel[i].xy) * side;
        let b = vec2i(u.kernel[i + 1].xy) * side;
        let c = vec2i(u.kernel[i + 2].xy) * side;
        let d = vec2i(u.kernel[i + 3].xy) * side;
        accumulate_block(&layers, fetch_block(home + a, last_block), middle + vec2f(a * 2), center);
        accumulate_block(&layers, fetch_block(home + b, last_block), middle + vec2f(b * 2), center);
        accumulate_block(&layers, fetch_block(home + c, last_block), middle + vec2f(c * 2), center);
        accumulate_block(&layers, fetch_block(home + d, last_block), middle + vec2f(d * 2), center);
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
