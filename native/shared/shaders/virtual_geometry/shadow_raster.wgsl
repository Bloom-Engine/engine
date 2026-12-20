// Depth-only raster of selected virtual clusters into a shadow map (a sun
// cascade, a light's face). Pulls vertices from the resident pages exactly as
// the visibility raster does; writes depth only. Alpha-masked clusters stay
// with the ordinary renderer, whose cut-out shadow pipeline casts them.

// What the view draws of a selection it shares with other views:
// `draw_filter.x`, for a face of a light's cube selected as a whole, the
// selected-flag bit of this face (clusters without it are dropped; 0 for
// every other view); `draw_filter.y` the mode bits below; `draw_filter.zw`
// the page (column, row) of a page-grid selection.
struct VirtualShadowView { view_projection: mat4x4<f32>, draw_filter: vec4<u32>, };

// One page of a page-grid selection: clusters whose page range (selected
// flags bits 4-23, first and last column then row, 5 bits each) misses it
// are dropped.
const BLOOM_VIRTUAL_SHADOW_PAGE: u32 = 1u;
// Only the instances that hold still, or only those that move.
const BLOOM_VIRTUAL_SHADOW_STILL_ONLY: u32 = 2u;
const BLOOM_VIRTUAL_SHADOW_MOVING_ONLY: u32 = 4u;
const BLOOM_VIRTUAL_INSTANCE_SHADOW_MOVING: u32 = 16u;

fn bloom_virtual_shadow_page_missed(flags: u32, page: vec2<u32>) -> bool {
    let range = flags >> 4u;
    return page.x < (range & 31u) || page.x > ((range >> 5u) & 31u)
        || page.y < ((range >> 10u) & 31u) || page.y > ((range >> 15u) & 31u);
}

@group(0) @binding(0) var<storage, read> virtual_page_words: BloomVirtualRawWords;
@group(0) @binding(1) var<storage, read> virtual_clusters: VirtualClusterTable;
@group(0) @binding(2) var<storage, read> virtual_selected: VirtualSelectedTable;
@group(0) @binding(3) var<storage, read> virtual_instances: VirtualInstanceTable;
@group(0) @binding(4) var<uniform> virtual_shadow_view: VirtualShadowView;

// Outside every clip volume: the triangle is dropped before rasterization.
const BLOOM_VIRTUAL_SHADOW_DROPPED: vec4<f32> = vec4<f32>(2.0, 2.0, 2.0, 1.0);

fn bloom_virtual_shadow_vertex(selected_index: u32, corner: u32) -> vec4<f32> {
    if (selected_index >= arrayLength(&virtual_selected.records)) {
        return BLOOM_VIRTUAL_SHADOW_DROPPED;
    }
    let selection = virtual_selected.records[selected_index];
    let draw_filter = virtual_shadow_view.draw_filter;
    let face_bit = draw_filter.x;
    if ((selection.flags & BLOOM_VIRTUAL_FLAG_ALPHA_MASKED) != 0u
        || (face_bit != 0u && (selection.flags & face_bit) == 0u)
        || ((draw_filter.y & BLOOM_VIRTUAL_SHADOW_PAGE) != 0u
            && bloom_virtual_shadow_page_missed(selection.flags, draw_filter.zw))
        || selection.instance_index >= arrayLength(&virtual_instances.records)
        || selection.cluster_table_index >= arrayLength(&virtual_clusters.records)) {
        return BLOOM_VIRTUAL_SHADOW_DROPPED;
    }
    let instance = virtual_instances.records[selection.instance_index];
    let moving = (instance.instance_info.z & BLOOM_VIRTUAL_INSTANCE_SHADOW_MOVING) != 0u;
    if ((moving && (draw_filter.y & BLOOM_VIRTUAL_SHADOW_STILL_ONLY) != 0u)
        || (!moving && (draw_filter.y & BLOOM_VIRTUAL_SHADOW_MOVING_ONLY) != 0u)) {
        return BLOOM_VIRTUAL_SHADOW_DROPPED;
    }
    let cluster = virtual_clusters.records[selection.cluster_table_index];
    if (instance.instance_info.x != selection.mesh_id
        || cluster.payload.w != selection.mesh_id
        || corner >= cluster.page_lod_counts.w * 3u
        || selection.triangle_count != cluster.page_lod_counts.w) {
        return BLOOM_VIRTUAL_SHADOW_DROPPED;
    }
    let page_base = selection.physical_page_base;
    let local_vertex = bloom_virtual_load_local_index(page_base + cluster.payload.y + corner);
    if (local_vertex >= cluster.page_lod_counts.z) {
        return BLOOM_VIRTUAL_SHADOW_DROPPED;
    }
    let vertex = bloom_virtual_decode_vertex(
        page_base + cluster.payload.x + local_vertex * cluster.payload.z,
        (selection.flags >> BLOOM_VIRTUAL_VERTEX_ENCODING_SHIFT)
            & BLOOM_VIRTUAL_VERTEX_ENCODING_MASK,
        cluster.aabb_min_error.xyz,
        cluster.aabb_max_radius.xyz,
    );
    return virtual_shadow_view.view_projection
        * (instance.model * vec4<f32>(vertex.position, 1.0));
}

@vertex
fn vs_virtual_shadow(
    @builtin(vertex_index) corner: u32,
    @builtin(instance_index) selected_index: u32,
) -> @builtin(position) vec4<f32> {
    return bloom_virtual_shadow_vertex(selected_index, corner);
}
