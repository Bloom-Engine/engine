// The probe pass (`pipeline.rs`). Cooked by hand: naga probe.wgsl probe.spv (naga 29).
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var source_sampler: sampler;

struct Corner {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> Corner {
    let uv = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return Corner(vec4<f32>(uv * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), 0.0, 1.0), uv);
}

@fragment
fn fs_main(corner: Corner) -> @location(0) vec4<f32> {
    // off the texel centres, so the filter and its rounding take part
    let texel = textureSample(source, source_sampler, corner.uv * 0.83 + vec2<f32>(0.031, 0.057));
    return vec4<f32>(texel.rgb * vec3<f32>(0.5, 1.75, 0.125) + texel.a * 0.01, 1.0);
}
