use super::*;
use crate::{gpu, models::MeshData, models_cor};
use std::sync::Arc;

mod capture;
mod goldens;
mod timing;

type Matrix = [[f32; 4]; 4];
type Point = [f32; 3];
const SIDES: usize = 48;
const RINGS: usize = 33;
const RADIUS: f32 = 0.15;
const TOL: f32 = 1.6e-5;

fn rotation(axis: usize, degrees: f32) -> Matrix {
    let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
    let (sin, cos) = degrees.to_radians().sin_cos();
    let mut m = IDENTITY_MAT4;
    m[a][a] = cos;
    m[b][b] = cos;
    m[a][b] = sin;
    m[b][a] = -sin;
    m
}

fn cylinder(sides: usize, rings: usize) -> MeshData {
    let mut verts = Vec::new();
    let mut input = models_cor::Mesh::default();
    for row in 0..rings {
        let y = 1.6 * (row as f32 / (rings - 1) as f32 - 0.5);
        let t = (0.5 + y / 0.8).clamp(0.0, 1.0);
        for col in 0..sides {
            let (s, c) = (std::f32::consts::TAU * col as f32 / sides as f32).sin_cos();
            let position = [RADIUS * c, y, RADIUS * s];
            let influences = [(0, 0.0), (0, 1.0 - t), (1, t), (0, 0.0)];
            input.vertices.push(models_cor::Vertex {
                position,
                influences,
            });
            verts.push(Vertex3D {
                position,
                normal: [c, 0., s],
                joints: [0., 0., 1., 0.],
                weights: influences.map(|x| x.1),
                color: [1.; 4],
                tangent: [-s, 0., c, -1.],
                uv: [0.; 2],
            });
            if row + 1 < rings {
                let i = (row * sides + col) as u32;
                let j = (row * sides + (col + 1) % sides) as u32;
                let n = sides as u32;
                input.triangles.extend([[i, i + n, j], [j, i + n, j + n]]);
            }
        }
    }
    let mut vertices = crate::models::VertexStore::from(verts);
    vertices.cor = Some(Arc::new(models_cor::solve(&input)));
    MeshData {
        material_name: None,
        vertices,
        secondary_tex_coords: None,
        fabric: None,
        indices: input.triangles.into_iter().flatten().collect(),
        texture_idx: None,
        normal_texture_idx: None,
        metallic_roughness_texture_idx: None,
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: None,
        metallic_factor: 0.,
        roughness_factor: 1.,
        emissive_factor: [0.; 3],
        alpha_mode: MaterialAlphaMode::Opaque,
        alpha_cutoff: 0.,
        alpha_coverage_mips: false,
        double_sided: true,
        transmission: Default::default(),
        layered_pbr: Default::default(),
        texture_params: Default::default(),
        morph: None,
    }
}

fn sub(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] - b[i])
}
fn dot(a: Point, b: Point) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn length(v: Point) -> f32 {
    dot(v, v).sqrt()
}
fn transform(m: &Matrix, p: Point) -> Point {
    let [x, y, z, _] = mat4_mul_vec4(m, &[p[0], p[1], p[2], 1.]);
    [x, y, z]
}

// The fixture's second joint rotates around a known axis. Interpolate the half angle
// directly so this oracle never uses the production matrix decomposition.
fn reference(mesh: &MeshData, axis: usize, angle: f32, cor: bool) -> Vec<Point> {
    let m = rotation(axis, angle);
    let (s, c) = (angle.to_radians() * 0.5).sin_cos();
    let centers = mesh.vertices.cor.as_ref().unwrap();
    mesh.vertices
        .positions()
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let w = mesh.vertices.weight(i)[2];
            let blend = |v: Point| {
                let other = transform(&m, v);
                std::array::from_fn(|k| v[k] * (1.0 - w) + other[k] * w)
            };
            if !cor || centers.linear[i] {
                return blend(p);
            }
            let center = centers.positions[i];
            let theta = 2.0 * (w * s).atan2(1.0 - w + w * c);
            let offset = transform(&rotation(axis, theta.to_degrees()), sub(p, center));
            let base = blend(center);
            std::array::from_fn(|k| base[k] + offset[k])
        })
        .collect()
}

#[test]
fn cor_similarity() {
    use cor_skin::extract;
    for axis in 0..3 {
        let m = mat4_scale(rotation(axis, 180.), [0.01; 3]);
        let joint = extract(&m);
        assert!((joint.scale - 0.01).abs() < 1e-7);
        assert!((joint.rotation[axis].abs() - 1.0).abs() < 1e-6);
        assert!(joint.rotation[3].abs() < 1e-6);
        let mut shear = m;
        shear[axis][(axis + 1) % 3] += 0.0001;
        assert_eq!(extract(&shear).scale, 0.);
        for scale in [[1., 1., 1.1], [-1., 1., 1.], [0., 0., 0.], [f32::NAN; 3]] {
            assert_eq!(extract(&mat4_scale(m, scale)).scale, 0.);
        }
    }
    // Crossing the extraction branch can reverse the sign of a pair of near-identical rotations.
    let a = extract(&rotation(1, -119.9)).rotation;
    let b = extract(&rotation(1, -120.1)).rotation;
    assert!(a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>() < -0.999);
}

#[test]
fn cor_bounds_enclose_both_poses() {
    let mesh = cylinder(SIDES, RINGS);
    let (_, linear, _, centers) = model_cache::rest_bounds(&mesh, true);
    for (axis, angle) in [(1, 170.), (2, 110.)] {
        for scale in [0.01, 1., 3.] {
            let palette = [IDENTITY_MAT4, rotation(axis, angle)].map(|m| mat4_scale(m, [scale; 3]));
            let boxes = linear
                .iter()
                .zip(&palette)
                .map(|(&(a, b), m)| transform_aabb(m, a, b))
                .chain(centers.iter().zip(&palette).filter_map(|(b, m)| b.posed(m)));
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for (a, b) in boxes {
                for k in 0..3 {
                    lo[k] = lo[k].min(a[k]);
                    hi[k] = hi[k].max(b[k]);
                }
            }
            for p in reference(&mesh, axis, angle, true) {
                for k in 0..3 {
                    assert!((lo[k] - 1e-6..=hi[k] + 1e-6).contains(&(p[k] * scale)));
                }
            }
        }
    }
}

#[test]
fn cor_web_single_clip_stages_only_joints() {
    let body = include_str!("../../../web/src/material_ffi.rs")
        .split_once("pub fn bloom_update_model_animation(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(body.contains(".update_model_animation("));
    assert!(body.contains(".set_joint_matrices_scaled("));
    assert!(!body.contains("morph"));
}
