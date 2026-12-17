// Bloom shared-geometry storage ABI for visibility shading, version 3.
//
// The shared static-geometry arena holds unskinned meshes only, as the 40-byte
// StaticVertex3D (renderer/vertex_formats.rs): position 3 x f32, normal
// 4 x snorm16, tangent 4 x snorm8, color 4 x unorm16, uv 2 x f32. WGSL storage
// structs give vec3 and vec4 values 16-byte alignment, so the record is ten
// words, decoded explicitly as the vertex fetch decodes them. Joints and
// weights are not stored: they are zero for every arena vertex.

const BLOOM_VERTEX3D_WORDS: u32 = 10u;

struct BloomPackedVertex3D {
    words: array<u32, 10>,
};

struct BloomVertex3D {
    position: vec3<f32>,
    normal: vec3<f32>,
    color: vec4<f32>,
    uv: vec2<f32>,
    joints: vec4<f32>,
    weights: vec4<f32>,
    tangent: vec4<f32>,
};

fn bloom_decode_vertex3d(packed: BloomPackedVertex3D) -> BloomVertex3D {
    return BloomVertex3D(
        bitcast<vec3<f32>>(vec3<u32>(packed.words[0], packed.words[1], packed.words[2])),
        vec3<f32>(unpack2x16snorm(packed.words[3]), unpack2x16snorm(packed.words[4]).x),
        vec4<f32>(unpack2x16unorm(packed.words[6]), unpack2x16unorm(packed.words[7])),
        bitcast<vec2<f32>>(vec2<u32>(packed.words[8], packed.words[9])),
        vec4<f32>(0.0),
        vec4<f32>(0.0),
        unpack4x8snorm(packed.words[5]),
    );
}

fn bloom_interpolate2(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>, bary: vec3<f32>) -> vec2<f32> {
    return a * bary.x + b * bary.y + c * bary.z;
}

fn bloom_interpolate3(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, bary: vec3<f32>) -> vec3<f32> {
    return a * bary.x + b * bary.y + c * bary.z;
}

fn bloom_interpolate4(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, bary: vec3<f32>) -> vec4<f32> {
    return a * bary.x + b * bary.y + c * bary.z;
}
