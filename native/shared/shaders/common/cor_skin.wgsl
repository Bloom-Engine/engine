// Both poses use the matrix palette's page and slot. Zero scale marks an invalid joint.
struct CorJoint {
    rotation: vec4<f32>,
    scale: vec4<f32>,
};
struct CorPair {
    pose: array<CorJoint, 2>,
};
struct CorResult {
    position: vec4<f32>,
    rotation: vec4<f32>,
    scale: f32,
};

fn cor_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// A zero w asks the caller to use its original linear blend.
fn cor_skin(vertex: u32, v: vec3<f32>, indices: vec4<u32>, weights: vec4<f32>,
            history: u32, m0: mat4x4<f32>, m1: mat4x4<f32>, m2: mat4x4<f32>, m3: mat4x4<f32>) -> CorResult {
    let c = cor_centers[vertex];
    if (c.w == 0.0) { return CorResult(); }
    // Seams can list the same influences in a different order.
    var best = 0u;
    for (var k = 1u; k < 4u; k++) {
        if (weights[k] > weights[best] || (weights[k] == weights[best] && indices[k] < indices[best])) {
            best = k;
        }
    }
    let anchor = cor_joints[indices[best]].pose[history];
    let reference = anchor.rotation;
    let scale = anchor.scale.x;
    var sum = vec4<f32>(0.0);
    for (var k = 0u; k < 4u; k++) {
        let w = weights[k];
        if (w <= 0.0) { continue; }
        let joint = cor_joints[indices[k]].pose[history];
        let s = joint.scale.x;
        if (s == 0.0 || abs(s - scale) > 0.0001 * scale) {
            return CorResult();
        }
        let sign_w = select(w, -w, dot(reference, joint.rotation) < 0.0);
        sum += joint.rotation * sign_w;
    }
    if (dot(sum, sum) < 1e-16) { return CorResult(); }
    let q = normalize(sum);
    let center = m0 * c * weights.x + m1 * c * weights.y
               + m2 * c * weights.z + m3 * c * weights.w;
    return CorResult(vec4<f32>(center.xyz + scale * cor_rotate(q, v - c.xyz), 1.0), q, scale);
}
