//! Bounds: a box under a transform, and a skinned mesh's per-joint rest boxes.

use super::mat4_mul_vec4;

/// World AABB of a local AABB under an affine model matrix: transform the 8
/// corners and take component-wise min/max. Returns the "no bounds" sentinel
/// unchanged so callers can keep treating it as "never cull".
pub(crate) fn transform_aabb(
    model: &[[f32; 4]; 4],
    lmin: [f32; 3],
    lmax: [f32; 3],
) -> ([f32; 3], [f32; 3]) {
    if lmin[0] > lmax[0] {
        return (lmin, lmax);
    }
    let mut wmin = [f32::MAX; 3];
    let mut wmax = [f32::MIN; 3];
    for i in 0..8 {
        let corner = [
            if i & 1 == 0 { lmin[0] } else { lmax[0] },
            if i & 2 == 0 { lmin[1] } else { lmax[1] },
            if i & 4 == 0 { lmin[2] } else { lmax[2] },
            1.0,
        ];
        let wc = mat4_mul_vec4(model, &corner);
        for a in 0..3 {
            if wc[a] < wmin[a] {
                wmin[a] = wc[a];
            }
            if wc[a] > wmax[a] {
                wmax[a] = wc[a];
            }
        }
    }
    (wmin, wmax)
}

/// Per-joint rest bounds of a skinned mesh, and the bounds of its weightless
/// vertices (see `GpuMesh::joint_bounds`).
pub(super) fn skinned_joint_bounds(
    vertices: &crate::models::VertexStore,
) -> (Vec<([f32; 3], [f32; 3])>, ([f32; 3], [f32; 3])) {
    let empty = ([f32::MAX; 3], [f32::MIN; 3]);
    let grow = |b: &mut ([f32; 3], [f32; 3]), p: [f32; 3]| {
        for a in 0..3 {
            b.0[a] = b.0[a].min(p[a]);
            b.1[a] = b.1[a].max(p[a]);
        }
    };
    let mut joints: Vec<([f32; 3], [f32; 3])> = Vec::new();
    let mut rigid = empty;
    for (i, &p) in vertices.positions().iter().enumerate() {
        let (js, ws) = (vertices.joint(i), vertices.weight(i));
        let mut weighted = false;
        for k in 0..4 {
            if ws[k] > 0.0 {
                weighted = true;
                let j = js[k].max(0.0) as usize;
                if joints.len() <= j {
                    joints.resize(j + 1, empty);
                }
                grow(&mut joints[j], p);
            }
        }
        if !weighted {
            grow(&mut rigid, p);
        }
    }
    let sentinel = |b: ([f32; 3], [f32; 3])| {
        if b.0[0] > b.1[0] {
            ([1.0; 3], [-1.0; 3])
        } else {
            b
        }
    };
    (joints.into_iter().map(sentinel).collect(), sentinel(rigid))
}

#[cfg(test)]
mod skinned_bounds_tests {
    use super::*;
    use crate::renderer::Vertex3D;

    #[test]
    fn every_posed_vertex_lies_in_the_union_of_its_joints_posed_boxes() {
        // a deterministic scatter of vertices over 6 joints, up to 4 weights each
        let mut seed = 12345u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        let mut vertices = Vec::new();
        for _ in 0..400 {
            let mut weights = [rnd(), rnd(), rnd(), rnd()];
            if rnd() < 0.5 {
                weights[2] = 0.0;
                weights[3] = 0.0;
            }
            let sum: f32 = weights.iter().sum();
            vertices.push(Vertex3D {
                position: [rnd() - 0.5, rnd() * 1.8, rnd() * 0.4 - 0.2],
                normal: [0.0, 1.0, 0.0],
                color: [1.0; 4],
                uv: [0.0; 2],
                joints: std::array::from_fn(|_| (rnd() * 6.0).floor()),
                weights: weights.map(|w| w / sum),
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
        let store = crate::models::VertexStore::from_vertices(&vertices);
        let (joint_bounds, _) = skinned_joint_bounds(&store);
        // a pose: each joint a rotation about y and z with a translation
        let palette: Vec<[[f32; 4]; 4]> = (0..6)
            .map(|j| {
                let (a, b) = (j as f32 * 0.7, j as f32 * 0.4 - 1.0);
                let (ca, sa, cb, sb) = (a.cos(), a.sin(), b.cos(), b.sin());
                // column-major: R = Ry(a) * Rz(b), then translate
                [
                    [ca * cb, sb, -sa * cb, 0.0],
                    [-ca * sb, cb, sa * sb, 0.0],
                    [sa, 0.0, ca, 0.0],
                    [j as f32 * 0.3, 0.5, -0.2 * j as f32, 1.0],
                ]
            })
            .collect();
        let apply = |m: &[[f32; 4]; 4], p: [f32; 3]| -> [f32; 3] {
            std::array::from_fn(|r| m[0][r] * p[0] + m[1][r] * p[1] + m[2][r] * p[2] + m[3][r])
        };
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for (j, &(b0, b1)) in joint_bounds.iter().enumerate() {
            if b0[0] <= b1[0] {
                let (m0, m1) = transform_aabb(&palette[j], b0, b1);
                for a in 0..3 {
                    lo[a] = lo[a].min(m0[a]);
                    hi[a] = hi[a].max(m1[a]);
                }
            }
        }
        for v in &vertices {
            let mut posed = [0.0f32; 3];
            for k in 0..4 {
                if v.weights[k] > 0.0 {
                    let p = apply(&palette[v.joints[k] as usize], v.position);
                    for a in 0..3 {
                        posed[a] += v.weights[k] * p[a];
                    }
                }
            }
            for a in 0..3 {
                assert!(
                    posed[a] >= lo[a] - 1e-4 && posed[a] <= hi[a] + 1e-4,
                    "{posed:?} outside {lo:?}..{hi:?}"
                );
            }
        }
    }
}

// Keep the linear boxes too. Any subset of vertices can fall back this frame.
#[derive(Clone, Copy, Debug)]
pub(super) struct CenterBox {
    lo: [f32; 3],
    hi: [f32; 3],
    radius: f32,
}

fn length3(v: [f32; 3]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

impl CenterBox {
    pub(super) fn posed(&self, m: &[[f32; 4]; 4]) -> Option<super::model_cache::Box3> {
        if self.lo[0] > self.hi[0] {
            return None;
        }
        let (lo, hi) = transform_aabb(m, self.lo, self.hi);
        // The first influence supplies the scale. Allow for the relative tolerance on the others.
        let r = self.radius * length3([m[0][0], m[0][1], m[0][2]]) * 1.0002;
        Some((lo.map(|x| x - r), hi.map(|x| x + r)))
    }
}

#[cfg(feature = "models3d")]
pub(super) fn center_bounds(mesh: &crate::models::MeshData) -> Vec<CenterBox> {
    let v = &mesh.vertices;
    let Some(cor) = &v.cor else { return Vec::new() };
    let growth = mesh
        .morph
        .as_ref()
        .map_or(0.0, |targets| length3(targets.bound_growth));
    let mut boxes = Vec::new();
    for (i, (&c, &linear)) in cor
        .positions
        .iter()
        .zip(&cor.linear)
        .take(v.len())
        .enumerate()
    {
        if linear {
            continue;
        }
        let r = length3(std::array::from_fn(|k| v.positions()[i][k] - c[k])) + growth;
        for (index, w) in v.joint(i).into_iter().zip(v.weight(i)) {
            if w <= 0.0 {
                continue;
            }
            let j = index as usize;
            if boxes.len() <= j {
                boxes.resize(
                    j + 1,
                    CenterBox {
                        lo: [f32::MAX; 3],
                        hi: [f32::MIN; 3],
                        radius: 0.0,
                    },
                );
            }
            let b = &mut boxes[j];
            for k in 0..3 {
                b.lo[k] = b.lo[k].min(c[k]);
                b.hi[k] = b.hi[k].max(c[k]);
            }
            b.radius = b.radius.max(r);
        }
    }
    boxes
}
