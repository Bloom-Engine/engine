// The indirect diffuse light on both sides of a thin surface from one lookup, for custom materials
// (common/indirect_light.wgsl includes this). A leaf or a blade of grass takes the light of its own
// side and, through it, of the other.
//
// These are the functions of common/indirect_diffuse.wgsl for a normal and its opposite, and have to
// follow them: the cell, the weights and every read are shared. (indirect_both_sides_tests.rs)
//
// A probe's field is linear in (1, normal), so it has an even part, the constant, and an odd part,
// the rest, which changes sign with the normal. What is not linear (no light below 0, the sky's
// floor, the open sky, the ground's and the walls' shares) is worked out for each side.

struct IrradianceBothSides {
    front: vec3<f32>, // for the normal
    back: vec3<f32>,  // for its opposite
};

// The two parts of a field: red, green, blue, sky.
struct IrradianceParts {
    even: vec4<f32>,
    odd: vec4<f32>,
};

// `sum` and `w` times a probe of the volume.
fn irradiance_grid_parts(sum: IrradianceParts, i: u32, n: vec3<f32>, w: f32) -> IrradianceParts {
    let sh = lighting.probe_sh[i];
    return IrradianceParts(
        sum.even + w * vec4<f32>(sh[0].x, sh[1].x, sh[2].x, sh[3].x),
        sum.odd + w * vec4<f32>(dot(n, sh[0].yzw), dot(n, sh[1].yzw), dot(n, sh[2].yzw), dot(n, sh[3].yzw)),
    );
}

// The same with a probe of the boxes.
fn irradiance_box_parts(sum: IrradianceParts, i: u32, n: vec3<f32>, w: f32) -> IrradianceParts {
    let a = lighting.irradiance_probes[2u * i];
    let b = lighting.irradiance_probes[2u * i + 1u];
    let red = vec4<f32>(unpack2x16float(a.x), unpack2x16float(a.y));
    let green = vec4<f32>(unpack2x16float(a.z), unpack2x16float(a.w));
    let blue = vec4<f32>(unpack2x16float(b.x), unpack2x16float(b.y));
    let open = vec4<f32>(unpack2x16float(b.z), unpack2x16float(b.w));
    return IrradianceParts(
        sum.even + w * vec4<f32>(red.x, green.x, blue.x, open.x),
        sum.odd + w * vec4<f32>(dot(n, red.yzw), dot(n, green.yzw), dot(n, blue.yzw), dot(n, open.yzw)),
    );
}

// The light of a blended field on one side.
fn irradiance_field_light(field: vec4<f32>, intensity: f32, sky: vec3<f32>) -> vec3<f32> {
    return max(field.rgb, vec3<f32>(0.0)) * intensity + sky * max(field.a, 0.06);
}

fn irradiance_field_sides(field: IrradianceParts, intensity: f32, sky: vec3<f32>) -> IrradianceBothSides {
    return IrradianceBothSides(
        irradiance_field_light(field.even + field.odd, intensity, sky),
        irradiance_field_light(field.even - field.odd, intensity, sky),
    );
}

// `irradiance_grid` for both sides, inside the volume and at its border.
fn irradiance_grid_both_sides(cell: vec3<f32>, n: vec3<f32>, sky: vec3<f32>) -> IrradianceBothSides {
    let ijk = vec3<u32>(min(floor(cell), vec3<f32>(2.0, 1.0, 2.0)));
    let f = cell - vec3<f32>(ijk);
    let index = ijk.x + 4u*ijk.y + 12u*ijk.z;
    var field = IrradianceParts(vec4<f32>(0.0), vec4<f32>(0.0));
    if (!BLOOM_DETAILED_SURFACE || lighting.probe_step.w == 0.0) {
        let largest = max(f.x, max(f.y, f.z));
        let smallest = min(f.x, min(f.y, f.z));
        let middle = f.x + f.y + f.z - largest - smallest;
        let first = select(select(12u, 4u, f.y >= f.z), 1u, f.x >= max(f.y, f.z));
        let last = select(select(12u, 4u, f.y < f.z), 1u, f.x < min(f.y, f.z));
        field = irradiance_grid_parts(field, index, n, 1.0 - largest);
        field = irradiance_grid_parts(field, index + first, n, largest - middle);
        field = irradiance_grid_parts(field, index + 17u - last, n, middle - smallest);
        field = irradiance_grid_parts(field, index + 17u, n, smallest);
    } else {
        for (var k = 0u; k < 8u; k++) {
            let corner = vec3<u32>(k & 1u, (k >> 1u) & 1u, k >> 2u);
            let w = select(1.0 - f, f, corner != vec3<u32>(0u));
            field = irradiance_grid_parts(field, index + corner.x + 4u*corner.y + 12u*corner.z, n, w.x*w.y*w.z);
        }
    }
    return irradiance_field_sides(field, lighting.probe_origin.w - 1.0, sky);
}

// `irradiance_box` for both sides, at a place in the box's grid.
fn irradiance_box_both_sides(b: u32, cell: vec3<f32>, n: vec3<f32>, sky: vec3<f32>) -> IrradianceBothSides {
    let v = lighting.irradiance_boxes[b];
    let ijk = vec3<u32>(min(floor(cell), vec3<f32>(v.count.xyz) - 2.0));
    let f = cell - vec3<f32>(ijk);
    let stride = vec3<u32>(1u, v.count.x, v.count.x * v.count.y);
    let first = v.count.w + ijk.x * stride.x + ijk.y * stride.y + ijk.z * stride.z;
    let full = BLOOM_DETAILED_SURFACE && v.fade_lo.w > 0.0;
    let largest = max(f.x, max(f.y, f.z));
    let smallest = min(f.x, min(f.y, f.z));
    let middle = f.x + f.y + f.z - largest - smallest;
    let one = select(select(stride.z, stride.y, f.y >= f.z), stride.x, f.x >= max(f.y, f.z));
    let last = select(select(stride.z, stride.y, f.y < f.z), stride.x, f.x < min(f.y, f.z));
    let far = stride.x + stride.y + stride.z;
    var at = vec4<u32>(0u, one, far - last, far);
    var share = vec4<f32>(1.0 - largest, largest - middle, middle - smallest, smallest);
    var sum = IrradianceParts(vec4<f32>(0.0), vec4<f32>(0.0));
    var weight = 0.0;
    for (var k = 0u; k < select(4u, 8u, full); k++) {
        var i = first + at[k & 3u];
        var w = share[k & 3u];
        if (full) {
            let corner = vec3<u32>(k & 1u, (k >> 1u) & 1u, k >> 2u);
            let c = select(1.0 - f, f, corner != vec3<u32>(0u));
            i = first + corner.x * stride.x + corner.y * stride.y + corner.z * stride.z;
            w = c.x * c.y * c.z;
        }
        w *= irradiance_validity(i);
        sum = irradiance_box_parts(sum, i, n, w);
        weight += w;
    }
    // (weight is never 0, as in irradiance_box)
    return irradiance_field_sides(IrradianceParts(sum.even / weight, sum.odd / weight), v.origin.w, sky);
}

// `indirect_irradiance` for both sides.
fn indirect_irradiance_both_sides(p: vec3<f32>, n: vec3<f32>, sky: vec3<f32>) -> IrradianceBothSides {
    let boxed = lighting.irradiance_state.x != 0.0;
    var grid = (p - lighting.probe_origin.xyz) * lighting.probe_step.xyz;
    var hi = vec3<f32>(3.0, 2.0, 3.0);
    if (boxed) {
        let v = lighting.irradiance_boxes[0];
        grid = (p - v.origin.xyz) * v.step.xyz;
        hi = vec3<f32>(v.count.xyz) - 1.0;
    }
    let cell = clamp(grid, vec3<f32>(0.0), hi);
    let edge = saturate(1.0 - length(grid - cell));
    let lean = 0.58*n.y + 0.18*dot(n, normalize(lighting.light_dir.xyz));
    let open_sky = IrradianceBothSides(sky * (0.82 + lean), sky * (0.82 - lean));
    if (edge <= 0.0) { return open_sky; }
    var inside = open_sky;
    if (boxed) {
        inside = irradiance_box_both_sides(0u, cell, n, sky);
    } else {
        inside = irradiance_grid_both_sides(cell, n, sky);
    }
    return IrradianceBothSides(mix(open_sky.front, inside.front, edge), mix(open_sky.back, inside.back, edge));
}

// `bounce_irradiance` for both sides: they see the walls alike, and the ground by how far each looks down.
fn bounce_irradiance_both_sides(p: vec3<f32>, n: vec3<f32>) -> IrradianceBothSides {
    if (lighting.bounce.a <= 0.0) { return IrradianceBothSides(vec3<f32>(0.0), vec3<f32>(0.0)); }
    let down = vec2<f32>(0.5 - 0.5 * n.y, 0.5 + 0.5 * n.y);
    let side = 1.0 - abs(n.y);
    let light = lighting.bounce.rgb * lighting.bounce.a;
    if (lighting.bounce_origin.w < 1.0) {
        return IrradianceBothSides(light * (0.55 * down.x + 0.45 * side), light * (0.55 * down.y + 0.45 * side));
    }
    let g = (p.xz - lighting.bounce_origin.xy) * lighting.bounce_origin.z - vec2<f32>(0.5);
    let c = floor(g);
    let f = g - c;
    let i = i32(c.x);
    let j = i32(c.y);
    let a = bounce_cell(i, j);
    let b = bounce_cell(i + 1, j);
    let d = bounce_cell(i, j + 1);
    let e = bounce_cell(i + 1, j + 1);
    let gr = mix(mix(bounce_word(2 * a), bounce_word(2 * b), f.x), mix(bounce_word(2 * d), bounce_word(2 * e), f.x), f.y);
    let wl = mix(mix(bounce_word(2 * a + 1), bounce_word(2 * b + 1), f.x), mix(bounce_word(2 * d + 1), bounce_word(2 * e + 1), f.x), f.y);
    let ground = gr.rgb * (gr.a * lighting.bounce_terms.x);
    let walls = wl.rgb * (wl.a * lighting.bounce_terms.y * side);
    return IrradianceBothSides(light * (ground * down.x + walls), light * (ground * down.y + walls));
}

// `indirect_diffuse_irradiance` for `normal` (front) and for `-normal` (back) with the reads of one
// call: the same light as two calls, to within rounding. For a surface that light passes through;
// where only one side counts, the single function is the cheaper one.
fn indirect_diffuse_irradiance_both_sides(world_pos: vec3<f32>, normal: vec3<f32>) -> IrradianceBothSides {
    if (traced_light_carries_diffuse()) { return IrradianceBothSides(vec3<f32>(0.0), vec3<f32>(0.0)); }
    let ambient = lighting.ambient.rgb * lighting.ambient.a;
    var light = IrradianceBothSides(ambient, ambient);
    if (irradiance_volume_on()) { light = indirect_irradiance_both_sides(world_pos, normal, ambient); }
    let bounce = bounce_irradiance_both_sides(world_pos, normal);
    return IrradianceBothSides(light.front + bounce.front, light.back + bounce.back);
}
