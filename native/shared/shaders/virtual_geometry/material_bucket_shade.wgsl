// Virtual geometry's visibility shading in material buckets: the vertex stage
// draws the screen tiles the classification pass listed for this bucket
// (material_bucket_classify.wgsl), two triangles a tile, and the fragment
// stage shades the pixels whose material the bucket holds.

const BLOOM_BUCKET_TILE_SIZE: u32 = 16u;
const BLOOM_BUCKET_TILE_HEADER: u32 = 4u;

@vertex
fn vs_virtual_bucket_shade(
    @builtin(vertex_index) vertex_index: u32,
) -> VirtualVisibilityShadeVertexOut {
    let width = bucket_tiles[0];
    let height = bucket_tiles[1];
    let tile = bucket_tiles[BLOOM_BUCKET_TILE_HEADER + bucket.info.y + vertex_index / 6u];
    var corners = array<vec2<u32>, 6>(
        vec2<u32>(0u, 0u),
        vec2<u32>(1u, 0u),
        vec2<u32>(0u, 1u),
        vec2<u32>(0u, 1u),
        vec2<u32>(1u, 0u),
        vec2<u32>(1u, 1u),
    );
    let corner = corners[vertex_index % 6u];
    let pixel = min(
        (vec2<u32>(tile & 0xffffu, tile >> 16u) + corner) * BLOOM_BUCKET_TILE_SIZE,
        vec2<u32>(width, height),
    );
    let size = vec2<f32>(f32(max(width, 1u)), f32(max(height, 1u)));
    var out: VirtualVisibilityShadeVertexOut;
    out.position = vec4<f32>(
        f32(pixel.x) / size.x * 2.0 - 1.0,
        1.0 - f32(pixel.y) / size.y * 2.0,
        0.0,
        1.0,
    );
    return out;
}

// Whether this bucket shades the pixel of a virtual visibility ID. The
// classification pass makes the same decision from the same material slot.
// A draw index past the selection owns material slot 0, as does a selection
// without a material: both are bucket 0's, and shade as the fault or the
// fallback material, as with the binding-array table.
fn bloom_bucket_owns(draw_index: u32) -> bool {
    var slot = 0u;
    if (draw_index < arrayLength(&virtual_selected.records)) {
        slot = bloom_resource_slot(virtual_selected.records[draw_index].material_id);
    }
    if (slot == 0u) {
        return bucket.info.x == 0u;
    }
    for (var member = 0u; member < bucket.info.z; member += 1u) {
        if (bucket.members[member / 4u][member % 4u] == slot) {
            return true;
        }
    }
    return false;
}
