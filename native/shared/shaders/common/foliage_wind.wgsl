// Hierarchical foliage wind — one field, shared by the scene pass that draws the
// tree and the shadow pass that casts it.
//
// WHY THREE LAYERS. A tree does not move as one thing. The trunk leans slowly
// under the whole wind load, the branches swing at their own rate, and the
// leaves flutter fast at the tips. Driving all of it from a single sine is what
// makes procedural foliage read as rippling cloth instead of wood.
//
// What was here before did less than that: the engine swayed *alpha-cut
// materials only*, so leaf cards fluttered and every trunk in every game was
// perfectly rigid — and the shadow shaders applied no wind at all, so the leaves
// moved while their shadows stayed nailed to the ground.
//
// WHERE THE WEIGHTS COME FROM. SH-013 planned to author them into vertex colours
// (R = bend, G = branch, B = flutter). That is the right answer for hand-modelled
// trees, but ours are procedurally generated, so the regions are known exactly and
// can simply be derived from where the vertex sits relative to the tree's base:
//
//   trunk bend   proportional to height^2   -- a cantilever: the crown travels, the roots do not
//   branch sway  proportional to reach out from the trunk axis
//   leaf flutter cutout cards only, small and fast
//
// So: no new vertex attribute, no GLB re-bake, no COLOR_0 (which the scene shader
// already spends on albedo tint), and it works on any foliage model the game flags.
//
// The offset is returned in WORLD space and added after the model transform.
// Displacing in local space would let each tree's per-instance yaw rotate the
// wind with it, and a stand of trees would bend in a dozen different directions.

// `rel` is the vertex's WORLD-space offset from its model origin (so it is
// already scaled and rotated -- the coefficients below are in metres and mean the
// same thing for a sapling and a giant).
// `wind` is the global wind vec4: xy = direction in the XZ plane, z = amplitude,
// w = elapsed seconds.
// `amount` scales the whole effect per draw; 0 = this is not foliage, don't move
// it. `is_leaf` is 1.0 for cutout cards, 0.0 for wood.
// ---------------------------------------------------------------------------
// THE WIND AS A FIELD (opt-in: a model flagged with an amount of 2 or more, see
// `setModelFoliageWindField`; the amount is then `amount - 2`).
//
// The three sines above give every tree a sway that repeats, and a calm day a
// forest of metronomes. Here nothing has a period of its own:
//
//   * `wind.z` is the weather's STRENGTH, 0 (dead still) .. 1 (a storm), not a
//     distance. What moves, and how far, follows from stiffness.
//   * GUSTS are a noise field carried downwind at the wind's speed. A tree's
//     load is the field at its own foot, so a gust reaches one tree, then its
//     neighbour, and a lull follows it across the slope.
//   * STIFFNESS. Trunk and main boughs do not move at all until the load is
//     well up (a still night: nothing), then lean downwind with the gust and
//     come back as it passes. Branches give earlier and wander slowly. Leaves
//     tremble quickly and by millimetres, in patches, most of them still at
//     any moment.
//   * every tree has its own amplitude and its own place in every noise.
//
// Value noise on a hash: no texture, a dozen instructions a call.
fn fw_hash2(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(0.1031, 0.1030));
    let r = q + dot(q, q.yx + 33.33);
    return fract((r.x + r.y) * r.x);
}
fn fw_noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(fw_hash2(i), fw_hash2(i + vec2<f32>(1.0, 0.0)), u.x),
               mix(fw_hash2(i + vec2<f32>(0.0, 1.0)), fw_hash2(i + vec2<f32>(1.0, 1.0)), u.x), u.y);
}
fn foliage_wind_field(rel: vec3<f32>, model_origin: vec3<f32>,
                      wind: vec4<f32>, amount: f32, is_leaf: f32) -> vec3<f32> {
    let s = clamp(wind.z, 0.0, 1.5);
    let t = wind.w;
    var d2 = wind.xy;
    let dl = length(d2);
    if (dl < 1e-4) { d2 = vec2<f32>(1.0, 0.0); } else { d2 = d2 / dl; }
    let dir  = vec3<f32>(d2.x, 0.0, d2.y);
    let side = vec3<f32>(-d2.y, 0.0, d2.x);

    let seed = fw_hash2(model_origin.xz * 0.731 + 3.7);
    let own  = (0.75 + 0.5 * seed) * amount;

    // the gusts: two sizes of them, carried downwind
    let gp   = model_origin.xz - d2 * ((2.0 + 9.0 * s) * t);
    let gust = smoothstep(0.25, 0.85, 0.65 * fw_noise2(gp / 38.0) + 0.35 * fw_noise2(gp / 11.0 + 17.3));
    let load = s * (0.3 + gust) * own;

    let h     = max(rel.y, 0.0);
    let reach = length(rel.xz);
    let hg    = clamp(h * 0.5, 0.0, 1.0);

    // trunk and boughs: rigid below a load of 0.3, then a lean that rises and falls with the gust
    let lt   = max(load - 0.3, 0.0);
    let bend = 0.012 * lt * sqrt(lt) * h * h;

    // branches: pushed downwind by the load, wandering slowly about that (each side of the crown in its own time)
    let azim = atan2(rel.z, rel.x);
    let bt   = t * (0.25 + 0.5 * s) + seed * 50.0;
    let bn   = fw_noise2(vec2<f32>(bt, azim * 0.8 + seed * 9.0)) * 2.0 - 1.0;
    let bn2  = fw_noise2(vec2<f32>(bt * 1.3 + 41.0, azim * 0.8 + seed * 5.0)) * 2.0 - 1.0;
    let lb   = 0.035 * load * sqrt(sqrt(load)) * sqrt(load) * reach * hg;
    let swing = lb * (0.6 + bn);
    let cross = lb * 0.45 * bn2;

    // leaves: a quick tremble where a breath of air is passing through the crown
    let wp    = model_origin + rel;
    let air   = fw_noise2(wp.xz * 1.3 - d2 * (t * (1.0 + 3.0 * s)) + wp.y * 0.7);
    let trem  = 0.25 + 0.75 * smoothstep(0.45, 0.8, air);
    let ft    = t * (3.5 + 4.0 * s);
    let q     = fw_noise2(vec2<f32>(ft + wp.x * 7.1 + wp.y * 5.3, wp.z * 6.7 + seed * 31.0)) * 2.0 - 1.0;
    let q2    = fw_noise2(vec2<f32>(ft * 1.17 + wp.z * 6.3 + 9.0, wp.x * 5.9 + wp.y * 4.1)) * 2.0 - 1.0;
    let fl    = is_leaf * (0.003 + 0.03 * load) * trem;

    var o = dir * (bend + swing + fl * q) + side * (cross + fl * 0.5 * q2);
    o.y = o.y + fl * 0.6 * q2 - bend * 0.15;
    return o;
}

fn foliage_wind_world(rel: vec3<f32>, model_origin: vec3<f32>,
                      wind: vec4<f32>, amount: f32, is_leaf: f32) -> vec3<f32> {
    if (amount <= 0.0 || wind.z <= 0.0) { return vec3<f32>(0.0, 0.0, 0.0); }
    if (amount >= 2.0) { return foliage_wind_field(rel, model_origin, wind, amount - 2.0, is_leaf); }

    let dir = vec3<f32>(wind.x, 0.0, wind.y);
    let amp = wind.z * amount;
    let t   = wind.w;

    // Per-tree phase from the model's world origin. Without it a stand of trees
    // sways in lockstep, which is the single most obvious tell of fake foliage.
    let ph = model_origin.x * 0.137 + model_origin.z * 0.241;

    let h     = max(rel.y, 0.0);
    let reach = length(rel.xz);

    // 1. TRUNK BEND — cantilever, so travel grows with the SQUARE of height: the
    //    base is planted, the crown swings. Slow (~0.15 Hz). This is the motion
    //    you read from 30 m away, and it is the one that did not exist at all.
    // Coefficients are tuned so amount = 1.0 is a real tree in a lazy breeze:
    // with the shooter's wind amplitude (0.10) a 4 m crown travels ~35 cm.
    let bend = amp * 0.22 * h * h * sin(t * 0.95 + ph);

    // 2. BRANCH SWAY — how far the vertex reaches out from the trunk axis. Medium
    //    (~0.4 Hz), phase-offset by azimuth so opposite limbs do not swing together.
    let azim  = atan2(rel.z, rel.x);
    // Gated by height as well as reach: without it the flare at the base of the
    // trunk has some reach and would shuffle its own roots.
    let swing = amp * 0.70 * reach * clamp(h * 0.5, 0.0, 1.0)
              * sin(t * 2.4 + ph + azim * 1.7);

    // 3. LEAF FLUTTER — cutout cards only. Fast (~1 Hz), small, and keyed on the
    //    vertex's own position so neighbouring cards break up rather than shimmer
    //    as a sheet.
    let fl = amp * 0.60 * is_leaf * sin(t * 6.0 + ph + h * 3.1 + reach * 5.0);

    var o = dir * (bend + swing + fl);
    // Leaves twist rather than only sliding downwind; and a leaning crown dips a
    // little, because the tip is swinging on an arc, not a rail.
    o.y = o.y + fl * 0.45 - bend * 0.15;
    return o;
}

// ---------------------------------------------------------------------------
// CLOTH IN THE SAME WIND (opt-in: a model flagged with an amount of 10 or more;
// `setModelClothWind`). Cloth is held where a plant is free and free where a plant
// is held, so it cannot use the plant's weights; it moves by the SAME gust field,
// so an awning lifts with the gust that bends the tree beside it.
//
// The model's own origin plane (local y = 0) is where the cloth is HELD: a
// curtain's rod, a washing line, the frame an awning is laced to. A vertex moves
// by how far it lies BELOW that plane in the model's own frame (so a frame may be
// tilted by the draw's transform), and what is on or above the plane does not move.
//
//   amount 10 .. 20   HANGING (a door curtain, a cloth on a line): it swings
//                     downwind like a pendulum, more the lower, lifting as it
//                     swings; ripples run down it; on a still night it breathes.
//   amount 20 .. 30   STRETCHED (an awning sagging between its ties): the belly
//                     rises and falls along the frame's own normal with the gust
//                     and ripples cross it.
//   amount 30 .. 40   HEAVY HANGING (opt-in, `setModelClothWindHeavy`: wet washing,
//                     a blanket, a rug on a line): it does not stream out like a
//                     flag. It swings as a pendulum of its own length, its angle
//                     bounded (tan rises with the load but never past about 50
//                     degrees), the length along it kept (the lower edge rises on
//                     a circle, never stretches), and it billows: the gust fills it
//                     unevenly across its width, a belly that grows and falls back
//                     with the gusts, the hem lagging behind the top.
//   The fraction above the ten is the cloth's own give (1 ordinary).
//
// `origin` and `up_w` are the model matrix's columns 3 and 1. They come as two vectors
// and not as the matrix on purpose: the shader compiler of the Adreno 618 driver
// (Pixel 4a, build 85da404) dies in vkCreateGraphicsPipelines when a matrix that is a
// function's parameter is handed on to a second function (docs/android-known-issues.md).
fn cloth_wind_world(local_pos: vec3<f32>, rel: vec3<f32>, origin: vec3<f32>, up_w: vec3<f32>,
                    wind: vec4<f32>, code: f32) -> vec3<f32> {
    let heavy = code >= 20.0;
    let stretched = code >= 10.0 && !heavy;
    let give  = code - select(select(0.0, 10.0, stretched), 20.0, heavy);
    let s = clamp(wind.z, 0.0, 1.5);
    let t = wind.w;
    var d2 = wind.xy;
    let dl = length(d2);
    if (dl < 1e-4) { d2 = vec2<f32>(1.0, 0.0); } else { d2 = d2 / dl; }
    let dir  = vec3<f32>(d2.x, 0.0, d2.y);
    let side = vec3<f32>(-d2.y, 0.0, d2.x);
    let sc   = length(up_w);
    let depth = max(-local_pos.y, 0.0) * sc;

    let seed = fw_hash2(origin.xz * 0.731 + 3.7);
    // the gusts: the plants' own field (foliage_wind_field), sampled where the cloth hangs
    let gp   = origin.xz - d2 * ((2.0 + 9.0 * s) * t);
    let gust = smoothstep(0.25, 0.85, 0.65 * fw_noise2(gp / 38.0) + 0.35 * fw_noise2(gp / 11.0 + 17.3));
    let load = s * (0.3 + gust) * give;
    // its own slow wandering about that, and ripples carried along it downwind
    let slow = fw_noise2(vec2<f32>(t * (0.35 + 0.7 * s) + seed * 40.0, seed * 9.0)) * 2.0 - 1.0;
    let wp   = origin + rel;
    let rp   = wp.xz * 2.1 - d2 * (t * (1.2 + 4.0 * s));
    let rip  = fw_noise2(rp + wp.y * 1.9) * 2.0 - 1.0;
    let rip2 = fw_noise2(rp * 1.7 + 31.0 - wp.y * 1.3) * 2.0 - 1.0;

    if (heavy) {
        // the swing: a bounded angle (load 1 about 30 degrees, a storm about 50), slower and heavier the longer the cloth
        // (the offset is `hw`, never `o`: gpu_driven.rs patches the scene shader's text where it returns `o`)
        let swing = load * (0.75 + 0.35 * slow) + 0.25 * load * rip;
        let ang = atan(0.65 * swing);
        // the hem lags the top: the angle grows down the cloth a little (a curve, not a board)
        let k = clamp(depth / 1.2, 0.0, 1.0);
        let a2 = ang * (0.8 + 0.3 * k);
        var hw = dir * (depth * sin(a2));
        hw.y = depth * (1.0 - cos(a2));
        // the billow: across its width (the side) the gust fills it unevenly, a belly downwind in the middle of the drop
        let belly = sin(3.14159 * k) * depth * load * (0.10 + 0.08 * rip) * (0.6 + 0.4 * rip2);
        hw = hw + dir * belly * cos(a2) - vec3<f32>(0.0, belly * sin(a2), 0.0);
        // a little sideways twist with the eddies, and the breath on a still night
        hw = hw + side * (depth * 0.12 * load * rip2) + dir * (0.006 * min(depth, 1.0) * rip2);
        return hw;
    }
    if (stretched) {
        let lift = depth * (load * (0.5 + 1.5 * slow) + 0.9 * load * rip + 0.012 * rip2);
        return up_w / max(sc, 1e-6) * lift + dir * (0.35 * depth * load);
    }
    let sw = depth * (load * (0.85 + 0.4 * slow) + 0.3 * load * rip) + 0.006 * min(depth, 1.0) * rip2;
    var o = dir * sw + side * (depth * (0.28 * load * rip2));
    o.y = o.y + sw * sw / (2.0 * max(depth, 0.08));
    return o;
}

// Convenience wrapper: local-space vertex in, wind-displaced local-space vertex
// out. Both the scene pass and the shadow pass want exactly this, and they must
// agree exactly or a tree detaches from its own shadow.
//
// The offset is computed in WORLD space (see above) and then brought back into
// local space by inverting the model's linear part. That inverse is exact for the
// transforms these draws use -- rotation plus UNIFORM scale -- because then
// M^-1 = M^T / s^2.
fn foliage_wind_local(local_pos: vec3<f32>, model: mat4x4<f32>,
                      wind: vec4<f32>, amount: f32, is_leaf: f32) -> vec3<f32> {
    if (amount <= 0.0 || wind.z <= 0.0) { return local_pos; }
    let origin = model[3].xyz;
    let rel    = (model * vec4<f32>(local_pos, 1.0)).xyz - origin;
    var wo     = vec3<f32>(0.0, 0.0, 0.0);
    if (amount >= 10.0) {
        wo = cloth_wind_world(local_pos, rel, origin, model[1].xyz, wind, amount - 10.0);
    } else {
        wo = foliage_wind_world(rel, origin, wind, amount, is_leaf);
    }
    let c0 = model[0].xyz;
    let s2 = max(dot(c0, c0), 1e-8);
    return local_pos + vec3<f32>(dot(model[0].xyz, wo),
                                 dot(model[1].xyz, wo),
                                 dot(model[2].xyz, wo)) / s2;
}
