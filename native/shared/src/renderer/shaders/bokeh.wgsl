struct Params {
    circle: vec4f, // focus, scale, cap, grid height
    band: vec4f, // near, far, minimum z, taps per quadrant
    projection: vec4f, // A, B, orthographic, use current TAA key
    jitter: vec4f, // depth UV offset, inverse grid scale, unused
    kernel: array<vec4f, 56>,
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
    let sample = vec4f(s.rgb, 1);
    let area = max(1.0, 3.14159265 * s.a * s.a);
    let weight = saturate(abs(s.a) + edge) / area;
    // On the far side of focus, larger discs are farther away. Fade them
    // out over one centre radius (at least one cell), preserving equal caps.
    let occlusion = smoothstep(0.0, max(1.0, center), s.a - center);
    let visible = select(1.0, 1.0 - occlusion, center > 0.0);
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
    let far = layers.far / max(layers.far.a, 0.00001);
    // A fully near disc has no exposed background. Normalise by the actual
    // discrete area here so a small quadrature error cannot reveal a sharp
    // point through what should be opaque foreground.
    let opaque = layers.far.a == 0.0 && center.a <= -1.0;
    let divisor = max(select(1.0, 0.00001, opaque), layers.near.a);
    return Layers(far, layers.near / divisor);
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
