//! Bind-space centres of rotation, Le & Hodgins (2016).
//! Integrate over a whole mesh so material seams do not split the surface.

use std::collections::HashMap;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod cache;
#[cfg(test)]
mod tests;

pub const SIGMA: f64 = 0.1;

#[derive(Clone, Copy, Debug)]
pub struct Vertex {
    pub position: [f32; 3],
    pub influences: [(u16, f32); 4],
}

#[derive(Default)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub triangles: Vec<[u32; 3]>,
}

#[derive(Debug, Default, PartialEq)]
pub struct Centers {
    pub positions: Vec<[f32; 3]>,
    pub linear: Vec<bool>,
}

type Weights = [(u16, f64); 4];

fn add(weights: &mut [(u16, f64)], joint: u16, weight: f64) {
    for slot in weights {
        if slot.1 == 0.0 || slot.0 == joint {
            *slot = (joint, slot.1 + weight);
            return;
        }
    }
}

fn canonical(vertex: &Vertex) -> Weights {
    let mut weights = [(0, 0.0); 4];
    for (joint, w) in vertex.influences {
        if w.is_finite() && w > 0.0 {
            add(&mut weights, joint, f64::from(w));
        }
    }
    let n = weights.iter().take_while(|w| w.1 > 0.0).count();
    weights[..n].sort_unstable_by_key(|w| w.0);
    let sum: f64 = weights[..n].iter().map(|w| w.1).sum();
    for (_, w) in &mut weights[..n] {
        *w /= sum;
    }
    weights
}

// Swapping j and k doubles both integrals, so visit each pair once.
fn pairs(weights: &[(u16, f64)], mut visit: impl FnMut((u16, u16), f64, f64)) {
    for (i, &(j, a)) in weights.iter().enumerate() {
        if a == 0.0 {
            break;
        }
        for &(k, b) in &weights[..i] {
            if k < j {
                visit((k, j), b, a);
            } else {
                visit((j, k), a, b);
            }
        }
    }
}

struct Sample {
    u: f64,
    v: f64,
    mass: f64,
    point: [f64; 3],
}

type Index = HashMap<(u16, u16), Vec<Sample>>;

fn index(mesh: &Mesh, weights: &[Weights]) -> (Index, f64) {
    let mut lists = Index::new();
    let mut surface = 0.0;
    for &tri in &mesh.triangles {
        let ids = tri.map(|i| i as usize);
        if ids.iter().any(|&i| i >= weights.len()) {
            continue;
        }
        let [a, b, c] = ids.map(|i| mesh.vertices[i].position.map(f64::from));
        let cross: [f64; 3] = std::array::from_fn(|i| {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            (b[j] - a[j]) * (c[k] - a[k]) - (c[j] - a[j]) * (b[k] - a[k])
        });
        let area = 0.5 * cross.iter().map(|x| x * x).sum::<f64>().sqrt();
        if area == 0.0 || !area.is_finite() {
            continue;
        }
        surface += area;
        let point = std::array::from_fn(|i| (a[i] + b[i] + c[i]) / 3.0);
        // A triangle can use twelve different joints even with four per corner.
        let mut mean = [(0, 0.0); 12];
        for i in ids {
            for (j, w) in weights[i] {
                if w == 0.0 {
                    break;
                }
                add(&mut mean, j, w / 3.0);
            }
        }
        pairs(&mean, |key, u, v| {
            lists.entry(key).or_default().push(Sample {
                u,
                v,
                mass: area * u * v,
                point,
            });
        });
    }
    (lists, surface)
}

fn integrate(w: &Weights, lists: &Index, surface: f64) -> Option<[f32; 3]> {
    let mut sum = [0.0; 3];
    let mut total = 0.0;
    pairs(w, |key, a, b| {
        let Some(samples) = lists.get(&key) else {
            return;
        };
        for s in samples {
            let d = (a * s.v - b * s.u) / SIGMA;
            let mass = a * b * s.mass * (-d * d).exp();
            total += mass;
            for (x, p) in sum.iter_mut().zip(s.point) {
                *x += mass * p;
            }
        }
    });
    // The test must give the same answer in metres and centimetres.
    (total > surface * 1e-14).then(|| sum.map(|x| (x / total) as f32))
}

pub fn solve(mesh: &Mesh) -> Centers {
    solve_with_threads(
        mesh,
        std::thread::available_parallelism().map_or(1, usize::from),
    )
}

fn solve_with_threads(mesh: &Mesh, threads: usize) -> Centers {
    let weights: Vec<_> = mesh.vertices.iter().map(canonical).collect();
    let (lists, surface) = index(mesh, &weights);
    // Exact clusters avoid moving a centre across a narrow blend. Assign IDs
    // in vertex order, never in hash table or worker completion order.
    let mut clusters = HashMap::new();
    let mut representatives = Vec::new();
    let ids: Vec<_> = weights
        .iter()
        .map(|w| {
            if w[1].1 == 0.0 {
                return None;
            }
            Some(
                *clusters
                    .entry(w.map(|(j, v)| (j, v.to_bits())))
                    .or_insert_with(|| {
                        representatives.push(w);
                        representatives.len() - 1
                    }),
            )
        })
        .collect();
    drop(clusters);
    let mut values = vec![None; representatives.len()];
    let evaluate = |i: usize| integrate(representatives[i], &lists, surface);
    #[cfg(not(target_arch = "wasm32"))]
    std::thread::scope(|scope| {
        // Interleave regions of different density. Each sum stays on one worker.
        let count = threads.max(1).min(values.len());
        let workers: Vec<_> = (0..count)
            .map(|start| {
                let range = (start..values.len()).step_by(count);
                scope.spawn(move || range.map(evaluate).collect::<Vec<_>>())
            })
            .collect();
        for (start, worker) in workers.into_iter().enumerate() {
            for (slot, center) in values[start..]
                .iter_mut()
                .step_by(count)
                .zip(worker.join().unwrap())
            {
                *slot = center;
            }
        }
    });
    #[cfg(target_arch = "wasm32")]
    for (i, slot) in values.iter_mut().enumerate() {
        *slot = evaluate(i);
    }
    let (positions, linear) = mesh
        .vertices
        .iter()
        .zip(ids)
        .map(|(vertex, id)| {
            let center = id.and_then(|i| values[i]);
            (center.unwrap_or(vertex.position), center.is_none())
        })
        .unzip();
    Centers { positions, linear }
}
