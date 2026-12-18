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

use std::sync::atomic::{AtomicBool, Ordering};
mod dense;

type Pair = (u16, u16);
type Sum = [f64; 4];

struct Triangle {
    mean: [f64; 12],
    point: Sum,
}

impl Triangle {
    fn new(mesh: &Mesh, weights: &[Weights], tri: [u32; 3]) -> Option<(Self, [u16; 12], usize)> {
        let ids = tri.map(|i| i as usize);
        if ids.iter().any(|&i| i >= weights.len()) {
            return None;
        }
        let [a, b, c] = ids.map(|i| mesh.vertices[i].position.map(f64::from));
        let cross: [f64; 3] = std::array::from_fn(|i| {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            (b[j] - a[j]) * (c[k] - a[k]) - (c[j] - a[j]) * (b[k] - a[k])
        });
        let area = 0.5 * cross.iter().map(|x| x * x).sum::<f64>().sqrt();
        if area == 0.0 || !area.is_finite() {
            return None;
        }
        let mut point = [area; 4];
        for i in 0..3 {
            point[i] *= (a[i] + b[i] + c[i]) / 3.0;
        }
        let mut mean = [(0, 0.0); 12];
        for i in ids {
            for (j, w) in weights[i] {
                if w == 0.0 {
                    break;
                }
                add(&mut mean, j, w / 3.0);
            }
        }
        let n = mean.iter().take_while(|p| p.1 > 0.0).count();
        Some((
            Self {
                mean: mean.map(|p| p.1),
                point,
            },
            mean.map(|p| p.0),
            n,
        ))
    }
}

// One triangle per batch slot. Two nibbles select the joint weights.
#[derive(Clone, Copy)]
struct Sample(u32);
impl Sample {
    fn read(self, batch: &[Triangle]) -> (f64, f64, &Sum) {
        let id = self.0 as usize;
        let t = &batch[id >> 8];
        (t.mean[(id >> 4) & 15], t.mean[id & 15], &t.point)
    }
}

fn accumulate(sum: &mut Sum, point: &Sum, mass: f64) {
    for k in 0..4 {
        sum[k] += mass * point[k];
    }
}

fn exact(
    samples: &[Sample],
    batch: &[Triangle],
    a: f64,
    b: f64,
    cancel: &AtomicBool,
) -> Option<Sum> {
    let mut sum = [0.; 4];
    for chunk in samples.chunks(1024) {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        for &s in chunk {
            let (u, v, point) = s.read(batch);
            let d = (a * v - b * u) / SIGMA;
            accumulate(&mut sum, point, u * v * (-d * d).exp());
        }
    }
    Some(sum)
}

const BATCH: usize = 65536;
const GRID_CELLS: usize = 128 * 128;

fn integrate(
    weights: &[Weights],
    sums: &mut [Sum],
    batch: &[Triangle],
    queries: &HashMap<Pair, usize>,
    threads: usize,
    cancel: &AtomicBool,
    mut lists: HashMap<Pair, Vec<Sample>>,
    grid_budget: usize,
) -> Option<()> {
    let mut keys: Vec<_> = lists
        .keys()
        .copied()
        .filter(|k| grid_budget >= GRID_CELLS && queries[k] >= 256 && lists[k].len() >= 512)
        .collect();
    keys.sort_unstable();
    // A full grid needs 128² cells. Process more groups rather than falling
    // back to exhaustive work when many joint pairs have dense weights.
    loop {
        let mut grids = HashMap::new();
        let mut remaining = grid_budget;
        while remaining >= GRID_CELLS {
            let Some(key) = keys.pop() else { break };
            let samples = lists.remove(&key)?;
            let bins = dense::bins(&samples, batch, cancel)?;
            remaining -= bins.len();
            grids.insert(key, bins);
        }
        let last = keys.is_empty();
        let sparse = last.then_some(&lists);
        integrate_group(weights, sums, batch, threads, cancel, sparse, &grids)?;
        if last {
            return Some(());
        }
    }
}

fn integrate_group(
    weights: &[Weights],
    sums: &mut [Sum],
    batch: &[Triangle],
    threads: usize,
    cancel: &AtomicBool,
    sparse: Option<&HashMap<Pair, Vec<Sample>>>,
    grids: &HashMap<Pair, Vec<dense::Bin>>,
) -> Option<()> {
    let run = |start: usize, out: &mut [Sum]| {
        for (sum, w) in out.iter_mut().zip(&weights[start..]) {
            if cancel.load(Ordering::Relaxed) {
                return;
            }
            pairs(w, |key, a, b| {
                let value = if let Some(bins) = grids.get(&key) {
                    dense::evaluate(bins, a, b, cancel)
                } else if let Some(samples) = sparse.and_then(|m| m.get(&key)) {
                    exact(samples, batch, a, b, cancel)
                } else {
                    return;
                };
                if let Some(value) = value {
                    accumulate(sum, &value, a * b);
                }
            });
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    std::thread::scope(|scope| {
        let size = sums.len().div_ceil(threads.clamp(1, 32)).max(1);
        for (i, slice) in sums.chunks_mut(size).enumerate() {
            let run = &run;
            scope.spawn(move || run(i * size, slice));
        }
    });
    #[cfg(target_arch = "wasm32")]
    run(0, sums);
    (!cancel.load(Ordering::Relaxed)).then_some(())
}

fn pass(
    mesh: &Mesh,
    weights: &[Weights],
    targets: &[Weights],
    threads: usize,
    cancel: &AtomicBool,
    grid_budget: usize,
) -> Option<(Vec<Sum>, f64)> {
    let mut queries = HashMap::new();
    for w in targets {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        pairs(w, |key, _, _| *queries.entry(key).or_default() += 1);
    }
    let mut sums = vec![[0.; 4]; targets.len()];
    let mut surface = 0.;
    if targets.is_empty() {
        return Some((sums, surface));
    }
    let mut batch = Vec::with_capacity(mesh.triangles.len().min(BATCH));
    for chunk in mesh.triangles.chunks(BATCH) {
        let mut lists = HashMap::<Pair, Vec<Sample>>::new();
        batch.clear();
        for &tri in chunk {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            let Some((t, joints, n)) = Triangle::new(mesh, weights, tri) else {
                continue;
            };
            surface += t.point[3];
            let base = batch.len() << 8;
            batch.push(t);
            for i in 0..n {
                for j in 0..i {
                    let (l, r) = if joints[i] < joints[j] {
                        (i, j)
                    } else {
                        (j, i)
                    };
                    let key = (joints[l], joints[r]);
                    if queries.contains_key(&key) {
                        lists
                            .entry(key)
                            .or_default()
                            .push(Sample((base | (l << 4) | r) as u32));
                    }
                }
            }
        }
        integrate(
            targets,
            &mut sums,
            &batch,
            &queries,
            threads,
            cancel,
            lists,
            grid_budget,
        )?;
    }
    Some((sums, surface))
}

pub fn solve(mesh: &Mesh) -> Centers {
    solve_with_threads(
        mesh,
        std::thread::available_parallelism().map_or(1, usize::from),
    )
}

fn solve_with_threads(mesh: &Mesh, threads: usize) -> Centers {
    solve_cancel(mesh, threads, &AtomicBool::new(false)).unwrap()
}

fn solve_cancel(mesh: &Mesh, threads: usize, cancel: &AtomicBool) -> Option<Centers> {
    let mut weights = Vec::with_capacity(mesh.vertices.len());
    let mut clusters = HashMap::new();
    let mut ids = Vec::with_capacity(mesh.vertices.len());
    let mut targets = Vec::new();
    for vertex in &mesh.vertices {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        let w = canonical(vertex);
        weights.push(w);
        ids.push((w[1].1 > 0.).then(|| {
            *clusters
                .entry(w.map(|(j, x)| (j, x.to_bits())))
                .or_insert_with(|| {
                    targets.push(w);
                    targets.len() - 1
                })
        }));
    }
    drop(clusters);
    let (mut sums, surface) = pass(mesh, &weights, &targets, threads, cancel, 2 * GRID_CELLS)?;
    let cutoff = surface * 1e-14;
    // Near the fallback threshold only the exact integral decides.
    let uncertain: Vec<_> = sums
        .iter()
        .enumerate()
        .filter(|(_, s)| s[3] > 0. && (s[3] - cutoff).abs() <= cutoff * 0.0001)
        .map(|(i, _)| i)
        .collect();
    if !uncertain.is_empty() {
        let retry: Vec<_> = uncertain.iter().map(|&i| targets[i]).collect();
        let (exact, _) = pass(mesh, &weights, &retry, threads, cancel, 0)?;
        for (i, sum) in uncertain.into_iter().zip(exact) {
            sums[i] = sum;
        }
    }
    let (positions, linear) = mesh
        .vertices
        .iter()
        .zip(ids)
        .map(|(v, id)| {
            let Some(s) = id.map(|i| sums[i]).filter(|s| s[3] > cutoff) else {
                return (v.position, true);
            };
            (std::array::from_fn(|i| (s[i] / s[3]) as f32), false)
        })
        .unzip();
    Some(Centers { positions, linear })
}
