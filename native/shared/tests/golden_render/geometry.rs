use super::Vertex3D;

/// Unit cube as scene-node geometry — 6 faces, outward winding (matches
/// scene-node conventions: prepare() recomputes bounds from positions).
pub(super) fn cube_verts(half: f32, color: [f32; 4]) -> (Vec<Vertex3D>, Vec<u32>) {
    let h = half;
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [0.0, 0.0, -1.0],
            [[-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h]],
        ),
        (
            [0.0, 0.0, 1.0],
            [[h, -h, h], [-h, -h, h], [-h, h, h], [h, h, h]],
        ),
        (
            [-1.0, 0.0, 0.0],
            [[-h, -h, h], [-h, -h, -h], [-h, h, -h], [-h, h, h]],
        ),
        (
            [1.0, 0.0, 0.0],
            [[h, -h, -h], [h, -h, h], [h, h, h], [h, h, -h]],
        ),
        (
            [0.0, 1.0, 0.0],
            [[-h, h, -h], [h, h, -h], [h, h, h], [-h, h, h]],
        ),
        (
            [0.0, -1.0, 0.0],
            [[-h, -h, h], [h, -h, h], [h, -h, -h], [-h, -h, -h]],
        ),
    ];
    let mut verts = Vec::new();
    let mut idx = Vec::new();
    for (normal, vs) in faces {
        let base = verts.len() as u32;
        for p in vs {
            verts.push(Vertex3D {
                position: p,
                normal,
                color,
                uv: [0.0, 0.0],
                joints: [0.0; 4],
                weights: [0.0; 4],
                tangent: [0.0; 4],
            });
        }
        idx.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
    }
    (verts, idx)
}
