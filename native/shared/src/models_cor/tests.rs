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
    measure(mesh);
}

fn adversary(n: u32, wide: bool) -> Mesh {
    let mut mesh = Mesh::default();
    for i in 0..n {
        let w = (i + 1) as f32 / (n + 1) as f32;
        let x = i as f32;
        let mut v = vertex([x.cos(), x.sin(), w], 0, 1, w);
        if wide {
            // Mix the partitions so all 66 pairs receive queries.
            let block = i / 3000;
            let mut permutation = [0u16, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
            let mut seed = block;
            for k in (1..12).rev() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                permutation.swap(k, (seed >> 8) as usize % (k + 1));
            }
            let j = 4 * (i % 3) as usize;
            v.influences = [
                (permutation[j], 0.5 * w),
                (permutation[j + 1], 0.5 * (1. - w)),
                (permutation[j + 2], 0.3),
                (permutation[j + 3], 0.2),
            ];
        }
        mesh.vertices.push(v);
        let next = |delta| {
            if wide {
                i / 3000 * 3000 + (i + delta) % 3000
            } else {
                (i + delta) % n
            }
        };
        mesh.triangles
            .extend([[i, next(1), next(2)], [i, next(4), next(2)]]);
    }
    mesh
}

#[test]
#[ignore = "release solver timing"]
fn twelve_joints_300k() {
    let mesh = adversary(300000, true);
    let mut keys = std::collections::HashSet::new();
    for v in &mesh.vertices {
        pairs(&canonical(v), |key, _, _| {
            keys.insert(key);
        });
    }
    assert_eq!(keys.len(), 66);
    measure(mesh);
}

#[test]
#[ignore = "release solver timing"]
fn dense_pair_300k() {
    measure(adversary(300000, false));
}

#[test]
fn dense_matches_exhaustive_within_diameter_bound() {
    for third in [false, true] {
        let mut mesh = adversary(300, false);
        if third {
            for (i, v) in mesh.vertices.iter_mut().enumerate() {
                v.influences[2] = (2, 0.2 + 0.1 * (i as f32).sin());
            }
        }
        let expected = oracle(&mesh);
        let got = solve_with_threads(&mesh, 3);
        assert_eq!(got.linear, expected.linear);
        assert_eq!(got, solve_with_threads(&mesh, 1));
        // A one-grid budget forces the three pairs through separate groups.
        let w: Vec<_> = mesh.vertices.iter().map(canonical).collect();
        let (sums, _) = pass(&mesh, &w, &w, 2, &AtomicBool::new(false), GRID_CELLS).unwrap();
        for (sum, p) in sums.iter().zip(&got.positions) {
            for i in 0..3 {
                assert!((sum[i] / sum[3] - f64::from(p[i])).abs() < 1e-6);
            }
        }
        for (p, q) in got.positions.iter().zip(expected.positions) {
            let distance = (0..3).map(|i| (p[i] - q[i]).powi(2)).sum::<f32>().sqrt();
            assert!(distance <= 3. * 0.000087, "{distance}");
        }
    }
}

#[test]
fn cancelled_solve_has_no_result() {
    let mesh = adversary(300, false);
    let cancel = AtomicBool::new(true);
    assert!(solve_cancel(&mesh, 2, &cancel).is_none());
    let w: Vec<_> = mesh.vertices.iter().map(canonical).collect();
    assert!(pass(&mesh, &w, &w, 2, &cancel, GRID_CELLS).is_none());
    assert!(exact(&[Sample(0)], &[], 0.5, 0.5, &cancel).is_none());
}

fn measure(mesh: Mesh) {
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
