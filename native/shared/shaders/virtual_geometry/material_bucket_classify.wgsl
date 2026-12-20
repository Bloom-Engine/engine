// Material buckets for virtual geometry's visibility shading on devices
// without texture binding arrays. One workgroup looks at one 16x16 tile of the
// visibility target, finds which buckets its virtual pixels need, and appends
// the tile to each of those buckets' lists. A bucket's draw then covers only
// its tiles (material_bucket_shade.wgsl).
//
// Header of `tiles`: render width, height, tiles across, tiles a bucket can
// hold. Then each bucket's list, `capacity` entries each. `args` holds one
// non-indexed indirect draw a bucket: six vertices a listed tile.

const TILE_SIZE: u32 = 16u;
const TILE_HEADER: u32 = 4u;
const MASK_WORDS: u32 = 32u;
const VISIBILITY_INVALID_DRAW_ID: u32 = 0xffffffffu;
const VISIBILITY_VIRTUAL_DRAW_BIT: u32 = 0x80000000u;
const VISIBILITY_DRAW_INDEX_MASK: u32 = 0x7fffffffu;
const RESOURCE_SLOT_MASK: u32 = 0x000fffffu;

struct SelectedCluster {
    mesh_id: u32,
    instance_index: u32,
    cluster_table_index: u32,
    physical_page_base: u32,
    lod_level: u32,
    triangle_count: u32,
    material_id: u32,
    flags: u32,
};

struct Params {
    // x = buckets, y = tiles across, z = tiles down, w = tiles a bucket holds
    counts: vec4<u32>,
};

@group(0) @binding(0) var ids: texture_2d<u32>;
@group(0) @binding(1) var<storage, read> selected: array<SelectedCluster>;
// Material slot -> bucket index + 1 (0: no bucket).
@group(0) @binding(2) var<storage, read> material_buckets: array<u32>;
@group(0) @binding(3) var<storage, read_write> tiles: array<u32>;
@group(0) @binding(4) var<storage, read_write> args: array<atomic<u32>>;
@group(0) @binding(5) var<uniform> params: Params;

var<workgroup> needed: array<atomic<u32>, MASK_WORDS>;

@compute @workgroup_size(64)
fn reset_args(@builtin(global_invocation_id) id: vec3<u32>) {
    let bucket = id.x;
    if (bucket == 0u) {
        let size = textureDimensions(ids);
        tiles[0] = size.x;
        tiles[1] = size.y;
        tiles[2] = params.counts.y;
        tiles[3] = params.counts.w;
    }
    if (bucket >= params.counts.x) {
        return;
    }
    atomicStore(&args[bucket * 4u], 0u);
    atomicStore(&args[bucket * 4u + 1u], 1u);
    atomicStore(&args[bucket * 4u + 2u], 0u);
    atomicStore(&args[bucket * 4u + 3u], 0u);
}

fn bucket_of(raw: vec2<u32>) -> u32 {
    if (raw.x == VISIBILITY_INVALID_DRAW_ID || (raw.x & VISIBILITY_VIRTUAL_DRAW_BIT) == 0u) {
        return 0u;
    }
    let draw = raw.x & VISIBILITY_DRAW_INDEX_MASK;
    var slot = 0u;
    if (draw < arrayLength(&selected)) {
        slot = selected[draw].material_id & RESOURCE_SLOT_MASK;
    }
    if (slot >= arrayLength(&material_buckets)) {
        return 0u;
    }
    return material_buckets[slot];
}

@compute @workgroup_size(8, 8)
fn classify(
    @builtin(workgroup_id) tile: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    if (lane < MASK_WORDS) {
        atomicStore(&needed[lane], 0u);
    }
    workgroupBarrier();
    let size = textureDimensions(ids);
    for (var corner = 0u; corner < 4u; corner += 1u) {
        let pixel = tile.xy * TILE_SIZE + local.xy * 2u + vec2<u32>(corner & 1u, corner >> 1u);
        if (pixel.x < size.x && pixel.y < size.y) {
            let bucket = bucket_of(textureLoad(ids, vec2<i32>(pixel), 0).xy);
            if (bucket != 0u && bucket <= MASK_WORDS * 32u) {
                atomicOr(&needed[(bucket - 1u) / 32u], 1u << ((bucket - 1u) % 32u));
            }
        }
    }
    workgroupBarrier();
    if (lane < MASK_WORDS) {
        var bits = atomicLoad(&needed[lane]);
        loop {
            if (bits == 0u) {
                break;
            }
            let bit = firstTrailingBit(bits);
            bits = bits & (bits - 1u);
            let bucket = lane * 32u + bit;
            if (bucket < params.counts.x) {
                let index = atomicAdd(&args[bucket * 4u], 6u) / 6u;
                if (index < params.counts.w) {
                    tiles[TILE_HEADER + bucket * params.counts.w + index] = tile.x | (tile.y << 16u);
                }
            }
        }
    }
}
