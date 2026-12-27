// How much of the sky a point of skin sees past what lies close over it (a head cloth by a cheek, a
// collar on a neck, a nose over a lip), for the scattering variant of the skin's shader where
// character shadow tiles exist (renderer/skin_profile.rs).
//
// A character's tile is a height field of everything over it, seen from the sun, at about a
// millimetre a texel. SKIN_CONTACT_TAPS texels of it on a disc of SKIN_CONTACT_REACH metres round the
// point each stand for a patch of whatever the sun meets first there; the share of the cosine-weighted
// hemisphere those patches fill is summed (the form factor of a small patch), and the rest is what the
// point sees. The patches are taken to lie as the skin does, which is how a cloth over skin lies: a
// patch's size is known across the sun only, and its own facing is not in the tile. The taps crowd
// toward the point, where a patch counts most. Exact for a sheet level with the skin that the sun
// sees whole; blind to what the sun does not meet first (a cloth beside the skin on the side away
// from the sun) and to anything beyond the reach: under a sheet without end at height h it finds
// reach^2 / (reach^2 + h^2) of it.
//
// The tile keeps only what the sun meets first. Where something far off stands between the sun and
// the point's surroundings (a leaf, a roof's edge: static things reach the tile at the cascade's
// coarser texels), a tap finds that and not the cloth under it. Such a tap says nothing: it is left
// out and the others stand for it, so a leaf's texels do not print themselves on the skin. With
// under half the taps left the share fades to all of the sky, and under a whole roof nothing is
// found: the caller's guess is then all there is.
// Known error: the taps a far leaf takes are often the nearest ones, which count most, so skin
// beside a sheet reads up to 0.08 of the sky brighter under a leaf's shadow than next to it
// (tests/skin_scattering.rs, the leaf test).
//
// x: the share seen, 0..1. y: 1 where the caller should keep its own guess at the shade of what stands
// between the point and the sun, down to 0 where what was found within the reach fills half the sky or
// more (a cloth over the skin); 1 where the skin shades itself and nothing lies over it.
const SKIN_CONTACT_TAPS: i32 = 24;
const SKIN_CONTACT_REACH: f32 = 0.04;

fn skin_contact(world_pos: vec3<f32>, geo_n: vec3<f32>, frag_xy: vec2<f32>) -> vec2<f32> {
    if (lighting.dir_light_count.y < 0.5 || skin_weight <= 0.0) {
        return vec2<f32>(1.0, 1.0);
    }
    let count = min(character_shadows.count.x, 8u);
    for (var i = 0u; i < count; i = i + 1u) {
        let t = character_shadows.tiles[i];
        if (any(world_pos < t.lo.xyz) || any(world_pos > t.hi.xyz)) {
            continue;
        }
        // (a texel of several millimetres is no height field of a cloth's edge)
        let fade = 1.0 - smoothstep(0.0015, 0.004, t.lo.w);
        if (fade <= 0.0) {
            return vec2<f32>(1.0, 1.0);
        }
        let clip = t.vp * vec4<f32>(world_pos, 1.0);
        let ndc = clip.xyz / clip.w;
        if (any(abs(ndc.xy) > vec2<f32>(1.0)) || ndc.z < 0.0 || ndc.z > 1.0) {
            continue;
        }
        // The tile's axes in the world: a step of one in each of its coordinates.
        let row_x = vec3<f32>(t.vp[0][0], t.vp[1][0], t.vp[2][0]);
        let row_y = vec3<f32>(t.vp[0][1], t.vp[1][1], t.vp[2][1]);
        let row_z = vec3<f32>(t.vp[0][2], t.vp[1][2], t.vp[2][2]);
        let axis_x = row_x / dot(row_x, row_x);
        let axis_y = row_y / dot(row_y, row_y);
        let axis_z = row_z / dot(row_z, row_z);
        let to_light = normalize(lighting.light_dir.xyz);
        let dims = vec2<f32>(textureDimensions(shadow_tex));
        let hi = vec2<i32>(dims) - vec2<i32>(1);
        let layer = i32(character_shadows.count.y + i);
        let at = vec2<f32>(ndc.x * 0.5 + 0.5, 1.0 - (ndc.y * 0.5 + 0.5)) * dims;
        // the reach in the tile's coordinates, and the patch a tap stands for (across the sun)
        let reach_ndc = SKIN_CONTACT_REACH * length(row_x);
        // (a ring of the disc to each tap, as the sun sees it; as the skin lies it is larger by one
        // over the cosine of the sun on the skin, held under 5)
        let ring = 2.0 * SKIN_CONTACT_REACH * SKIN_CONTACT_REACH
            / (f32(SKIN_CONTACT_TAPS) * f32(SKIN_CONTACT_TAPS) * max(abs(dot(geo_n, to_light)), 0.2));
        let ang = character_tile_noise(frag_xy) * 6.2831853;
        let rot = vec2<f32>(cos(ang), sin(ang));
        var filled = 0.0;
        var inside = 0.0;
        var told = 0.0;
        let m_per_depth = length(axis_z);
        for (var k = 0; k < SKIN_CONTACT_TAPS; k = k + 1) {
            let fk = f32(k);
            let share = (fk + 0.5) / f32(SKIN_CONTACT_TAPS);
            let r = share * reach_ndc;
            let a = fk * 2.3999632;
            let o = vec2<f32>(cos(a), sin(a)) * r;
            let step = vec2<f32>(o.x * rot.x - o.y * rot.y, o.x * rot.y + o.y * rot.x);
            let px = vec2<i32>(at + vec2<f32>(step.x, -step.y) * 0.5 * dims);
            if (any(px < vec2<i32>(0)) || any(px > hi)) {
                continue;
            }
            // (the texel's centre, so that the patch is where its depth was taken)
            let tap_ndc = vec2<f32>(
                (f32(px.x) + 0.5) / dims.x * 2.0 - 1.0,
                1.0 - (f32(px.y) + 0.5) / dims.y * 2.0,
            );
            let d = textureLoad(shadow_tex, px, layer, 0);
            inside += 1.0;
            // (three reaches toward the sun: nothing of this neighbourhood)
            if ((ndc.z - d) * m_per_depth > 3.0 * SKIN_CONTACT_REACH) {
                continue;
            }
            told += 1.0;
            let v = axis_x * (tap_ndc.x - ndc.x) + axis_y * (tap_ndc.y - ndc.y) + axis_z * (d - ndc.z);
            let above = dot(geo_n, v);
            if (above <= 0.0) {
                continue;
            }
            // (pi r dr of the ring over pi; nearer than its own size a patch is not small)
            let tap_area = ring * (fk + 0.5);
            let d2 = max(dot(v, v), 0.25 * tap_area);
            filled += tap_area * above * above / (d2 * d2);
        }
        if (told < 0.5) {
            return vec2<f32>(1.0, 1.0);
        }
        // the taps that told nothing are taken to be as the others
        let found = clamp(filled * inside / told, 0.0, 1.0)
            * smoothstep(0.0, 0.5, told / inside) * fade * clamp(skin_weight, 0.0, 1.0);
        // (the guess gives way as what was found fills the sky: wholly from half of it)
        return vec2<f32>(1.0 - found, 1.0 - clamp(2.0 * found, 0.0, 1.0));
    }
    return vec2<f32>(1.0, 1.0);
}

// The forward pass's guess at how much less of the sky a shaded point sees (0.35 in the sun's shadow)
// is for the shade of far things and of the skin's own far side. What lies over the skin within the
// reach is in `skin_contact`'s share, so the guess gives way to it there.
fn skin_indirect_shadow(shadow_factor: f32, contact: vec2<f32>) -> f32 {
    let guess = indirect_shadow_factor(shadow_factor);
    return contact.x * mix(1.0, guess, contact.y);
}
