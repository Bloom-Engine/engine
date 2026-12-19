// Binned form of the shadow raster, for adapters without indirect-count
// submission (see visibility_raster_binned.wgsl).

struct VirtualBinnedSelectionIndices { records: array<u32>, };
@group(0) @binding(5) var<storage, read> virtual_binned_selection_indices:
    VirtualBinnedSelectionIndices;

@vertex
fn vs_virtual_shadow_binned(
    @builtin(vertex_index) corner: u32,
    @builtin(instance_index) binned_index: u32,
) -> @builtin(position) vec4<f32> {
    if (binned_index >= arrayLength(&virtual_binned_selection_indices.records)) {
        return BLOOM_VIRTUAL_SHADOW_DROPPED;
    }
    return bloom_virtual_shadow_vertex(
        virtual_binned_selection_indices.records[binned_index],
        corner,
    );
}
