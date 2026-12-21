// Bloom global material indirection ABI, version 2, for devices without
// texture binding arrays (WebGPU, low-end Android): virtual geometry's
// visibility shading in material buckets.
//
// It replaces material_indirection.wgsl in that shader only. The material
// table, the resource generations and every function keep their names and
// results; what changes is where a texture comes from. Instead of one global
// binding array, a bucket binds the few texture and sampler pairs its
// materials use (entry 0 is always the fallback pair, slot 0 and slot 0), and
// a sample looks its pair up among them. One draw per bucket shades only the
// pixels whose material belongs to the bucket (material_bucket_shade.wgsl).
//
// The visibility pass samples with explicit gradients or levels only, which
// WGSL allows in non-uniform control flow. The implicit-derivative functions
// below are kept so the shared source compiles; the bucket shader never calls
// them (a unit test checks), and they sample level 0.

const BLOOM_RESOURCE_SLOT_MASK: u32 = 0x000fffffu;
const BLOOM_RESOURCE_GENERATION_SHIFT: u32 = 20u;
const BLOOM_GLOBAL_MATERIAL_RECORD_VERSION: u32 = 2u;
const BLOOM_GLOBAL_MATERIAL_VERSION_SHIFT: u32 = 24u;
const BLOOM_GLOBAL_MATERIAL_LOBE_MASK: u32 = 0x00ffffffu;
const BLOOM_BUCKET_ENTRIES: u32 = 6u;
const BLOOM_BUCKET_MEMBERS: u32 = 8u;

struct GlobalMaterialRecord {
  header:          vec4<u32>,
  base_color:      vec4<f32>,
  metal_rough:     vec4<f32>,
  emissive:        vec4<f32>,
  spec_gloss:      vec4<f32>,
  shading_model:   vec4<f32>,
  foliage_params:  vec4<f32>,
  texture_ids_0:   vec4<u32>,
  texture_ids_1:   vec4<u32>,
  texture_ids_2:   vec4<u32>,
  sampler_ids_0:   vec4<u32>,
  sampler_ids_1:   vec4<u32>,
  uv_transforms:   array<vec4<f32>, 10>,
  // x = micro-shadow strength, y = 1 when a rule set it (else the global default).
  micro_shadow:    vec4<f32>,
};

struct GlobalMaterialTable {
  records: array<GlobalMaterialRecord>,
};

struct GlobalResourceGenerationTable {
  entries: array<vec4<u32>>,
};

// One bucket. `texture_slots[i]` and `sampler_slots[i]` name the global
// slots bound as entry i; `members` the material slots it shades (0 marks an
// unused member, except member 0 of bucket 0, which owns material slot 0);
// `info.x` is the bucket's index, `info.y` where its tiles start in
// `bucket_tiles`, `info.z` the number of members.
struct BloomMaterialBucket {
  texture_slots: array<vec4<u32>, 2>,
  sampler_slots: array<vec4<u32>, 2>,
  members: array<vec4<u32>, 2>,
  info: vec4<u32>,
};

@group(2) @binding(0) var<storage, read> global_materials: GlobalMaterialTable;
@group(2) @binding(3) var<storage, read> global_resource_generations: GlobalResourceGenerationTable;
@group(2) @binding(4) var bucket_texture_0: texture_2d<f32>;
@group(2) @binding(5) var bucket_texture_1: texture_2d<f32>;
@group(2) @binding(6) var bucket_texture_2: texture_2d<f32>;
@group(2) @binding(7) var bucket_texture_3: texture_2d<f32>;
@group(2) @binding(8) var bucket_texture_4: texture_2d<f32>;
@group(2) @binding(9) var bucket_texture_5: texture_2d<f32>;
@group(2) @binding(10) var bucket_sampler_0: sampler;
@group(2) @binding(11) var bucket_sampler_1: sampler;
@group(2) @binding(12) var bucket_sampler_2: sampler;
@group(2) @binding(13) var bucket_sampler_3: sampler;
@group(2) @binding(14) var bucket_sampler_4: sampler;
@group(2) @binding(15) var bucket_sampler_5: sampler;
@group(2) @binding(16) var<uniform> bucket: BloomMaterialBucket;
// Header (render width, height, tiles across, unused), then the tiles of
// every bucket, packed x | y << 16.
@group(2) @binding(17) var<storage, read> bucket_tiles: array<u32>;

fn bloom_resource_slot(id: u32) -> u32 {
  return id & BLOOM_RESOURCE_SLOT_MASK;
}

fn bloom_resource_generation(id: u32) -> u32 {
  return id >> BLOOM_RESOURCE_GENERATION_SHIFT;
}

fn bloom_material_record(id: u32) -> GlobalMaterialRecord {
  let slot = bloom_resource_slot(id);
  if (slot == 0u || slot >= arrayLength(&global_materials.records)) {
    return global_materials.records[0u];
  }
  let candidate = global_materials.records[slot];
  if (candidate.header.x != bloom_resource_generation(id)) {
    return global_materials.records[0u];
  }
  return candidate;
}

fn bloom_global_material_record_version(material_record: GlobalMaterialRecord) -> u32 {
  return material_record.header.y >> BLOOM_GLOBAL_MATERIAL_VERSION_SHIFT;
}

fn bloom_global_material_lobe_mask(material_record: GlobalMaterialRecord) -> u32 {
  return material_record.header.y & BLOOM_GLOBAL_MATERIAL_LOBE_MASK;
}

fn bloom_texture_slot(id: u32) -> u32 {
  let slot = bloom_resource_slot(id);
  if (slot == 0u || slot >= arrayLength(&global_resource_generations.entries)) {
    return 0u;
  }
  if (global_resource_generations.entries[slot].x != bloom_resource_generation(id)) {
    return 0u;
  }
  return slot;
}

fn bloom_sampler_slot(id: u32) -> u32 {
  let slot = bloom_resource_slot(id);
  if (slot == 0u || slot >= arrayLength(&global_resource_generations.entries)) {
    return 0u;
  }
  if (global_resource_generations.entries[slot].y != bloom_resource_generation(id)) {
    return 0u;
  }
  return slot;
}

// The bucket entry bound for a texture and sampler pair; entry 0 (the
// fallback pair) when the bucket does not hold it.
fn bloom_bucket_entry(texture_slot: u32, sampler_slot: u32) -> u32 {
  for (var entry = 1u; entry < BLOOM_BUCKET_ENTRIES; entry += 1u) {
    if (bucket.texture_slots[entry / 4u][entry % 4u] == texture_slot
        && bucket.sampler_slots[entry / 4u][entry % 4u] == sampler_slot) {
      return entry;
    }
  }
  return 0u;
}

fn bloom_bucket_sample_grad(
  texture_slot: u32,
  sampler_slot: u32,
  uv: vec2<f32>,
  uv_dx: vec2<f32>,
  uv_dy: vec2<f32>,
) -> vec4<f32> {
  switch bloom_bucket_entry(texture_slot, sampler_slot) {
    case 1u: { return textureSampleGrad(bucket_texture_1, bucket_sampler_1, uv, uv_dx, uv_dy); }
    case 2u: { return textureSampleGrad(bucket_texture_2, bucket_sampler_2, uv, uv_dx, uv_dy); }
    case 3u: { return textureSampleGrad(bucket_texture_3, bucket_sampler_3, uv, uv_dx, uv_dy); }
    case 4u: { return textureSampleGrad(bucket_texture_4, bucket_sampler_4, uv, uv_dx, uv_dy); }
    case 5u: { return textureSampleGrad(bucket_texture_5, bucket_sampler_5, uv, uv_dx, uv_dy); }
    default: { return textureSampleGrad(bucket_texture_0, bucket_sampler_0, uv, uv_dx, uv_dy); }
  }
}

fn bloom_bucket_sample_level(
  texture_slot: u32,
  sampler_slot: u32,
  uv: vec2<f32>,
  level: f32,
) -> vec4<f32> {
  switch bloom_bucket_entry(texture_slot, sampler_slot) {
    case 1u: { return textureSampleLevel(bucket_texture_1, bucket_sampler_1, uv, level); }
    case 2u: { return textureSampleLevel(bucket_texture_2, bucket_sampler_2, uv, level); }
    case 3u: { return textureSampleLevel(bucket_texture_3, bucket_sampler_3, uv, level); }
    case 4u: { return textureSampleLevel(bucket_texture_4, bucket_sampler_4, uv, level); }
    case 5u: { return textureSampleLevel(bucket_texture_5, bucket_sampler_5, uv, level); }
    default: { return textureSampleLevel(bucket_texture_0, bucket_sampler_0, uv, level); }
  }
}

// A texture's size does not depend on the sampler: the first entry that
// binds the slot answers.
fn bloom_bucket_dimensions(texture_slot: u32) -> vec2<u32> {
  var entry = 0u;
  for (var candidate = BLOOM_BUCKET_ENTRIES - 1u; candidate > 0u; candidate -= 1u) {
    if (bucket.texture_slots[candidate / 4u][candidate % 4u] == texture_slot) {
      entry = candidate;
    }
  }
  switch entry {
    case 1u: { return textureDimensions(bucket_texture_1); }
    case 2u: { return textureDimensions(bucket_texture_2); }
    case 3u: { return textureDimensions(bucket_texture_3); }
    case 4u: { return textureDimensions(bucket_texture_4); }
    case 5u: { return textureDimensions(bucket_texture_5); }
    default: { return textureDimensions(bucket_texture_0); }
  }
}

fn bloom_srgb_channel_to_linear(v: f32) -> f32 {
  if (v <= 0.04045) {
    return v / 12.92;
  }
  return pow((v + 0.055) / 1.055, 2.4);
}

fn bloom_decode_registered_color(texture_slot: u32, value: vec4<f32>) -> vec4<f32> {
  let flags = global_resource_generations.entries[texture_slot].z;
  let srgb_content = (flags & 1u) != 0u;
  let hardware_decoded = (flags & 2u) != 0u;
  if (!srgb_content || hardware_decoded) {
    return value;
  }
  return vec4<f32>(
    bloom_srgb_channel_to_linear(value.r),
    bloom_srgb_channel_to_linear(value.g),
    bloom_srgb_channel_to_linear(value.b),
    value.a
  );
}

// Not called by the bucket shader (see the header): level 0.
fn bloom_sample_base_color(material_record: GlobalMaterialRecord, uv: vec2<f32>) -> vec4<f32> {
  let texture_slot = bloom_texture_slot(material_record.texture_ids_0.x);
  let sampler_slot = bloom_sampler_slot(material_record.sampler_ids_0.x);
  let sampled = bloom_bucket_sample_level(texture_slot, sampler_slot, uv, 0.0);
  return bloom_decode_registered_color(texture_slot, sampled) * material_record.base_color;
}

// Not called by the bucket shader (see the header): level 0.
fn bloom_sample_raw(
  texture_id: u32,
  sampler_id: u32,
  uv: vec2<f32>
) -> vec4<f32> {
  return bloom_bucket_sample_level(
    bloom_texture_slot(texture_id),
    bloom_sampler_slot(sampler_id),
    uv,
    0.0
  );
}

// Not called by the bucket shader (see the header): level 0.
fn bloom_sample_raw_bias(
  texture_id: u32,
  sampler_id: u32,
  uv: vec2<f32>,
  bias: f32
) -> vec4<f32> {
  return bloom_bucket_sample_level(
    bloom_texture_slot(texture_id),
    bloom_sampler_slot(sampler_id),
    uv,
    0.0
  );
}

fn bloom_sample_raw_level(
  texture_id: u32,
  sampler_id: u32,
  uv: vec2<f32>,
  level: f32
) -> vec4<f32> {
  return bloom_bucket_sample_level(
    bloom_texture_slot(texture_id),
    bloom_sampler_slot(sampler_id),
    uv,
    level
  );
}

fn bloom_base_color_dimensions(material_record: GlobalMaterialRecord) -> vec2<u32> {
  return bloom_bucket_dimensions(bloom_texture_slot(material_record.texture_ids_0.x));
}

// Not called by the bucket shader (see the header): level 0.
fn bloom_sample_registered_color_bias(
  texture_id: u32,
  sampler_id: u32,
  uv: vec2<f32>,
  bias: f32
) -> vec4<f32> {
  let texture_slot = bloom_texture_slot(texture_id);
  let sampled = bloom_bucket_sample_level(texture_slot, bloom_sampler_slot(sampler_id), uv, 0.0);
  return bloom_decode_registered_color(texture_slot, sampled);
}

// Not called by the bucket shader (see the header): level 0.
fn bloom_sample_normal_raw_bias(
  material_record: GlobalMaterialRecord,
  uv: vec2<f32>,
  bias: f32
) -> vec4<f32> {
  let texture_slot = bloom_texture_slot(material_record.texture_ids_0.y);
  if (texture_slot == 0u) {
    return vec4<f32>(128.0 / 255.0, 128.0 / 255.0, 1.0, 0.0);
  }
  return bloom_bucket_sample_level(
    texture_slot,
    bloom_sampler_slot(material_record.sampler_ids_0.y),
    uv,
    0.0
  );
}

// Not called by the bucket shader (see the header): level 0.
fn bloom_sample_normal(material_record: GlobalMaterialRecord, uv: vec2<f32>) -> vec3<f32> {
  let texture_slot = bloom_texture_slot(material_record.texture_ids_0.y);
  if (texture_slot == 0u) {
    return vec3<f32>(0.0, 0.0, 1.0);
  }
  let encoded = bloom_bucket_sample_level(
    texture_slot,
    bloom_sampler_slot(material_record.sampler_ids_0.y),
    uv,
    0.0
  ).xyz;
  return normalize(encoded * 2.0 - 1.0);
}
