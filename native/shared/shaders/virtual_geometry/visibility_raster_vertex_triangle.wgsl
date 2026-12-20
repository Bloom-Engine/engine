// The fragment stage without a primitive index: the triangle comes from the
// vertex stage (`VirtualVisibilityVertexOut::triangle`), the same number.

@fragment
fn fs_virtual_visibility(
    in: VirtualVisibilityVertexOut,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec2<u32> {
    // Masked clusters remain on compatibility rendering until this pass owns
    // the exact alpha-coverage texture/sampler and cutoff contract.
    if ((in.flags & BLOOM_VIRTUAL_FLAG_ALPHA_MASKED) != 0u) { discard; }
    // Match the ordinary retained-scene pipeline: glTF single-sided opaque
    // primitives cull back faces, while explicitly double-sided materials
    // retain both orientations. The raster builtin already includes any
    // winding reversal introduced by a mirrored instance transform.
    if ((in.flags & BLOOM_VIRTUAL_FLAG_DOUBLE_SIDED) == 0u && !front_facing) { discard; }
    return bloom_encode_virtual_visibility(in.draw_index, in.triangle, front_facing);
}
