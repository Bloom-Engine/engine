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

fn distance_at(p: vec2i) -> f32 {
    let ortho = u.projection.z > 0.5;
    var d: f32;
    if u.projection.w > 0.5 {
        d = textureLoad(depth_key, p, 0).r;
        if !ortho { return d; }
    } else {
        let uv = (vec2f(p) + 0.5) / vec2f(textureDimensions(src)) + u.jitter.xy;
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

fn sample_input(p: vec2i) -> vec4f {
    return vec4f(textureLoad(src, p, 0).rgb, coc(distance_at(p)));
}

@fragment fn prefilter(v: Vertex) -> @location(0) vec4f {
    let p = vec2i(v.pos.xy) * 2;
    let q = min(p + 1, vec2i(textureDimensions(src)) - 1);
    return reduce(sample_input(p), sample_input(vec2i(q.x,p.y)),
                  sample_input(vec2i(p.x,q.y)), sample_input(q));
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
fn accumulate(layers: ptr<function, Layers>, s: vec4f, edge: f32, behind: f32) {
    let sample = vec4f(s.rgb, 1);
    let area = max(1.0, 3.14159265 * s.a * s.a);
    let weight = saturate(abs(s.a) + edge) / area;
    let background = select(0.0, behind, s.a == 0.0);
    (*layers).far += sample * select(background, weight, s.a > 0.0);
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
    accumulate(&layers, center, 0.5, 0.0);
    for (var i = 0; i < i32(u.band.w); i++) {
        let tap = u.kernel[i].xyz;
        let a = vec2i(tap.xy);
        let b = vec2i(-a.y,a.x);
        let edge = 0.5 - tap.z;
        // Extend sharp background under near silhouettes.
        let behind = saturate(-center.a + edge);
        accumulate(&layers, fetch(p+a, last), edge, behind);
        accumulate(&layers, fetch(p+b, last), edge, behind);
        accumulate(&layers, fetch(p-a, last), edge, behind);
        accumulate(&layers, fetch(p-b, last), edge, behind);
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
    let radius = coc(distance_at(pixel));
    let uv = v.pos.xy * u.jitter.z / vec2f(textureDimensions(aux));
    let far = textureSampleLevel(aux, linear_sampler, uv, 0.0);
    let near = textureSampleLevel(near_tex, linear_sampler, uv, 0.0);
    let coverage = select(0.0, smoothstep(0.0, 2.0 * u.jitter.z, abs(radius)), far.a > 0.0);
    let behind = mix(sharp.rgb, far.rgb / max(far.a, 0.00001), coverage);
    return vec4f(behind * (1.0 - near.a) + near.rgb, sharp.a);
}
