// Opt-in room lights (set_room_box / set_room_patch): the sun that comes in through a room's door or window falls on its
// floor (or, low, on its back wall) as a bright patch, and that patch lights the rest of the room: the walls round it, the
// ceiling over it, more the nearer and the more squarely they face it, and the room, giving the light back and forth, a
// little everywhere. The patch is a Lambertian disc (flux, radius, normal); a surface takes its irradiance
// flux cos_s cos_x / (pi (d2 + r2)) (exact on the axis of a disc) and the room's fill. Only inside the room's box, so no
// light leaks through a wall into the street; and only as far as the sun reaches the patch (its shadow there, so a patch
// the houses across the lane shade gives nothing). Irradiance, in the sun's units.
// The sun at a point of a room light's patch: one filtered depth compare in the first cascade that holds it (the
// patch is the same for every pixel; sample_shadow's penumbra search, five times a light, cost about a millisecond)
fn room_patch_vis(p: vec3<f32>, pn: vec3<f32>) -> f32 {
    if (lighting.dir_light_count.y < 0.5) { return 1.0; }
    let map_dim = f32(textureDimensions(shadow_tex).x);
    for (var c = 0; c < 3; c = c + 1) {
        var fit_r = lighting.shadow_cascade_splits.z;
        if (c == 0) { fit_r = lighting.shadow_cascade_splits.x; } else if (c == 1) { fit_r = lighting.shadow_cascade_splits.y; }
        let texel_m = 2.0 * fit_r / map_dim;
        let q = p + pn * texel_m * 1.5;
        let vp = lighting.shadow_cascade_vps[c];
        let lc = vp * vec4<f32>(q, 1.0);
        let nd = lc.xyz / lc.w;
        if (any(abs(nd.xy) > vec2<f32>(0.98)) || nd.z < 0.0 || nd.z > 1.0) { continue; }
        let uv = vec2<f32>(nd.x * 0.5 + 0.5, 1.0 - (nd.y * 0.5 + 0.5));
        let ndc_per_m = length(vec3<f32>(vp[0][2], vp[1][2], vp[2][2]));
        return textureSampleCompareLevel(shadow_tex, shadow_samp, uv, c, nd.z - texel_m * ndc_per_m);
    }
    return 1.0;
}

// The things standing in room light i (set_room_occluder: capsules, or spheres) shading its light at p: x, the share
// of the patch (centre pc, radius rp) a surface at p still sees past them; y, the share of the room's fill that still
// reaches it (each one's occlusion as a sphere's, at the capsule's nearest point: (n . d) (r / |d|)^2, so the floor
// darkens to a jar's foot). A point inside a capsule is on the thing itself and is not shaded by it.
fn room_occlusion(i: i32, p: vec3<f32>, n: vec3<f32>, pc: vec3<f32>, rp: f32) -> vec2<f32> {
    let count = min(i32(lighting.room_occ_count[i / 4][i % 4]), 16);
    var vis = vec2<f32>(1.0);
    if (count <= 0) { return vis; }
    let q = pc - p;
    let dist = length(q);
    let l = q / max(dist, 1e-4);
    let al = atan(rp / max(dist, 1e-3));
    for (var k = 0; k < count; k++) {
        let w = (i * 16 + k) * 2;
        let a = lighting.room_occ[w];
        let b = lighting.room_occ[w + 1].xyz;
        let r = a.w;
        let u = b - a.xyz;
        let uu = dot(u, u);
        // the fill: the capsule's nearest point to p as a sphere
        let s0 = select(0.0, clamp(dot(p - a.xyz, u) / uu, 0.0, 1.0), uu > 1e-8);
        let d0 = a.xyz + u * s0 - p;
        let l0 = length(d0);
        if (l0 <= r) { continue; }
        let rl = r / l0;
        vis.y *= 1.0 - saturate(dot(n, d0) / l0) * rl * rl;
        // the patch: the capsule's point nearest the line from p to the patch, if it stands between them
        let ub = dot(u, l);
        let w0 = a.xyz - p;
        let den = uu - ub * ub;
        let s1 = select(0.0, clamp((ub * dot(l, w0) - dot(u, w0)) / den, 0.0, 1.0), den > 1e-8);
        let c = w0 + u * s1;
        let t = dot(c, l);
        if (t <= 0.0 || t >= dist) { continue; }
        let h = length(c - l * t);
        let ao = atan(r / t);
        let th = atan(h / t);
        let lap = saturate((ao + al - th) / (2.0 * min(ao, al) + 1e-4));
        let cover = min(1.0, (ao * ao) / max(al * al, 1e-6));
        vis.x *= 1.0 - smoothstep(0.0, 1.0, lap) * cover;
    }
    return vis;
}

fn room_light_irradiance(p: vec3<f32>, n: vec3<f32>, frag_xy: vec2<f32>) -> vec3<f32> {
    let count = min(i32(lighting.room_count.x), 12);
    var e = vec3<f32>(0.0);
    for (var i = 0; i < count; i++) {
        let w = i * 5;
        let b0 = lighting.room_lights[w];
        let b1 = lighting.room_lights[w + 1];
        let d = p - b0.xyz;
        // into the box's own frame (its yaw undone about y)
        let lx = b0.w * d.x - b1.w * d.z;
        let lz = b1.w * d.x + b0.w * d.z;
        if (abs(lx) > b1.x || abs(d.y) > b1.y || abs(lz) > b1.z) { continue; }
        let fl = lighting.room_lights[w + 4];
        if (max(fl.r, max(fl.g, fl.b)) <= 0.0) { continue; }
        let pc = lighting.room_lights[w + 2];
        let pn = lighting.room_lights[w + 3].xyz;
        // (a patch with its fill negative is the sky's through a window: no sun to test, so no shadow test)
        // the sun's share of the patch: five taps over its disc (a door ajar lets in a stripe, not the opening's whole patch)
        var vis = 1.0;
        if (fl.w >= 0.0) {
            let ta = normalize(select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(pn.x) > 0.7) - pn * dot(pn, select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(pn.x) > 0.7)));
            let tb = cross(pn, ta);
            let rr = sqrt(pc.w) * 0.6;
            let c0 = pc.xyz + pn * 0.03;
            vis = 0.2 * (room_patch_vis(c0, pn) + room_patch_vis(c0 + ta * rr, pn) + room_patch_vis(c0 - ta * rr, pn)
                + room_patch_vis(c0 + tb * rr, pn) + room_patch_vis(c0 - tb * rr, pn));
        }
        if (vis <= 0.001) { continue; }
        let q = pc.xyz - p;
        let d2 = dot(q, q);
        let l = q * inverseSqrt(max(d2, 1e-6));
        let cos_x = max(dot(n, l), 0.0);
        let cos_s = max(-dot(pn, l), 0.0);
        // (the room's fill, its light given back and forth, is not even: it is most near what lights it and falls off across
        // the room, about as 2 R2 / (d2 + R2) with R the room's half diagonal: twice the mean beside the patch or the window,
        // half of it in the far corner of a room as long again. Opt-in with the rest of the room light.)
        let rr2 = b1.x * b1.x + b1.z * b1.z;
        let fall = 2.0 * rr2 / (d2 + rr2);
        let occ = room_occlusion(i, p, n, pc.xyz, sqrt(pc.w));
        e += fl.rgb * (vis * (occ.x * cos_x * cos_s / (PI * (d2 + pc.w)) + occ.y * abs(fl.w) * fall));
    }
    return e;
}
