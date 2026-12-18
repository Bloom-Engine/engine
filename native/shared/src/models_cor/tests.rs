use super::*;

fn vertex(position: [f32; 3], a: u16, b: u16, weight: f32) -> Vertex {
    Vertex {
        position,
        influences: [(a, 1.0 - weight), (b, weight), (0, 0.0), (0, 0.0)],
    }
}

// Dense weights and ordered pairs keep the reference independent of the sparse index.
fn oracle(mesh: &Mesh) -> Centers {
    let joints = 1 + mesh
        .vertices
        .iter()
        .flat_map(|v| v.influences)
        .map(|p| p.0 as usize)
        .max()
        .unwrap();
    let weights: Vec<_> = mesh
        .vertices
        .iter()
        .map(|v| {
            let mut w = vec![0.0; joints];
            for (j, x) in v.influences {
                if x > 0.0 {
                    w[j as usize] += f64::from(x);
                }
            }
            let sum: f64 = w.iter().sum();
            if sum > 0.0 {
                w.iter_mut().for_each(|x| *x /= sum);
            }
            w
        })
        .collect();
    let mut result = Centers::default();
    for (vertex, w) in mesh.vertices.iter().zip(&weights) {
        let mut total = 0.0;
        let mut area_sum = 0.0;
        let mut numerator = [0.0; 3];
        for &tri in &mesh.triangles {
            let ids = tri.map(|i| i as usize);
            let [p, q, r] = ids.map(|i| mesh.vertices[i].position.map(f64::from));
            let (mut aa, mut ab, mut bb) = (0.0, 0.0, 0.0);
            for i in 0..3 {
                let (a, b) = (q[i] - p[i], r[i] - p[i]);
                aa += a * a;
                ab += a * b;
                bb += b * b;
            }
            let area = (aa * bb - ab * ab).max(0.0).sqrt() / 2.0;
            area_sum += area;
            let u = |j: usize| ids.iter().map(|&id| weights[id][j]).sum::<f64>() / 3.0;
            let mut similarity = 0.0;
            for j in 0..joints {
                for k in 0..joints {
                    if j != k {
                        let cross = w[j] * u(k) - w[k] * u(j);
                        similarity += w[j] * w[k] * u(j) * u(k) * (-cross.powi(2) / 0.01).exp();
                    }
                }
            }
            total += area * similarity;
            for i in 0..3 {
                numerator[i] += area * similarity * (p[i] + q[i] + r[i]) / 3.0;
            }
        }
        let linear = total <= area_sum * 2e-14;
        result.linear.push(linear);
        result.positions.push(if linear {
            vertex.position
        } else {
            numerator.map(|x| (x / total) as f32)
        });
    }
    result
}

#[test]
fn sparse_agrees_with_exhaustive() {
    let mut mesh = Mesh::default();
    for i in 0..45u32 {
        let x = i as f32;
        let mut v = vertex(
            [x.sin(), x.cos(), x * 0.1],
            (i % 5) as u16,
            ((i + 1) % 5) as u16,
            (x * 0.37).fract(),
        );
        v.influences[2] = ((i % 3) as u16, 0.14);
        v.influences[3] = (5, 0.13);
        mesh.vertices.push(v);
        if i >= 2 {
            mesh.triangles.push([i - 2, i - 1, i]);
        }
    }
    let expected = oracle(&mesh);
    let actual = solve_with_threads(&mesh, 1);
    assert_eq!(actual.linear, expected.linear);
    for (a, b) in actual
        .positions
        .iter()
        .flatten()
        .zip(expected.positions.iter().flatten())
    {
        assert!((a - b).abs() <= 1e-6, "{a} vs {b}");
    }
    for n in [2, 3, 8] {
        assert_eq!(actual, solve_with_threads(&mesh, n));
    }
}

#[test]
fn linear_for_one_joint_no_weight_and_no_matching_surface() {
    let mut v = vertex([0.0; 3], 2, 2, 0.5);
    v.influences = [(0, 0.0); 4];
    let mesh = Mesh {
        vertices: vec![
            v,
            vertex([1., 0., 0.], 2, 2, 0.4),
            vertex([0., 1., 0.], 1, 2, 0.0),
            vertex([1., 1., 0.], 7, 8, 0.5),
        ],
        triangles: vec![[0, 1, 2], [3, 3, 3]],
    };
    let result = solve(&mesh);
    assert_eq!(result.linear, [true; 4]);
    assert_eq!(result.positions[3], mesh.vertices[3].position);
}

fn cylinder(mesh: &mut Mesh, sides: u32, rings: u32, parent: u16, child: u16, vary: bool) {
    let base = mesh.vertices.len() as u32;
    for ring in 0..rings {
        let z = 2.0 * ring as f32 / (rings - 1) as f32 - 1.0;
        for side in 0..sides {
            let angle = std::f32::consts::TAU * side as f32 / sides as f32;
            let (y, x) = angle.sin_cos();
            let blend = if vary { z + x * 0.1 } else { z };
            let mut v = vertex([x, y, z], parent, child, (blend + 0.5).clamp(0.0, 1.0));
            if vary && child % 5 == 0 && blend.abs() < 0.25 {
                v.influences[2] = (0, 0.1);
            }
            mesh.vertices.push(v);
            if ring > 0 {
                let a = base + (ring - 1) * sides + side;
                let b = base + (ring - 1) * sides + (side + 1) % sides;
                mesh.triangles
                    .extend([[a, b, a + sides], [b, b + sides, a + sides]]);
            }
        }
    }
}

#[test]
fn two_bone_cylinder() {
    let mut mesh = Mesh::default();
    cylinder(&mut mesh, 32, 41, 0, 1, false);
    let centers = solve(&mesh);
    for (i, p) in centers.positions.iter().enumerate() {
        let z = mesh.vertices[i].position[2];
        if z.abs() < 0.25 {
            assert!(!centers.linear[i]);
            assert!(p[0].hypot(p[1]) < 1e-6 && (p[2] - z).abs() < 0.02, "{p:?}");
        }
    }
}

#[test]
#[ignore = "release solver timing"]
fn humanoid_300k() {
    // Spine, neck, arms, legs, and two hands with five three-joint fingers each.
    let mut parents = vec![
        0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19,
    ];
    for hand in [9, 13] {
        for _ in 0..5 {
            let first = parents.len() as u16 + 1;
            parents.extend([hand, first, first + 1]);
        }
    }
    let mut mesh = Mesh::default();
    for (i, parent) in parents.into_iter().enumerate() {
        cylinder(&mut mesh, 60, 100, parent, i as u16 + 1, true);
    }
    assert_eq!(mesh.vertices.len(), 300_000);
    let start = std::time::Instant::now();
    let result = solve(&mesh);
    let elapsed = start.elapsed();
    let blended = result.linear.iter().filter(|&&b| !b).count();
    eprintln!(
        "{} vertices, {} triangles, {blended} blended, {} threads: {elapsed:?}",
        mesh.vertices.len(),
        mesh.triangles.len(),
        std::thread::available_parallelism().unwrap()
    );
    assert!(blended > 140_000);
}
