//! All fabrics share the same thread shades. Their materials set how strongly they show.

use crate::gpu;
use half::f16;

const THREADS: usize = 1024;
const KNOTS: usize = 64;

// The shader's hash, kept above zero for the logarithm.
fn uniform(mut h: u32) -> f32 {
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A2D39);
    h ^= h >> 15;
    (h as f32 + 1.0) / 4294967296.0
}

// Separate Box-Muller draws keep the warp and weft independent.
fn normals(index: usize) -> [f32; 2] {
    let seed = 4 * index as u32;
    [seed + 1, seed + 3].map(|s| {
        let radius = (-2.0 * uniform(s).ln()).sqrt();
        radius * (std::f32::consts::TAU * uniform(s + 1)).cos()
    })
}

fn mips() -> Vec<Vec<[u16; 4]>> {
    let own: Vec<_> = (0..THREADS).map(normals).collect();
    let mut level: Vec<[f32; 4]> = (0..THREADS * KNOTS)
        .map(|i| {
            let a = own[i % THREADS];
            let b = normals(THREADS + i);
            let [warp, weft] = std::array::from_fn(|c| 0.8 * a[c] + 0.6 * b[c]);
            // Average the squares too so each material can apply its own spread.
            [warp, weft, warp * warp, weft * weft]
        })
        .collect();
    let mut levels = Vec::new();
    let (mut width, mut height) = (THREADS, KNOTS);
    loop {
        // Round only for storage so the coarser levels keep the same mean.
        levels.push(
            level
                .iter()
                .map(|z| z.map(|v| f16::from_f32(v).to_bits()))
                .collect(),
        );
        if width == 1 {
            return levels;
        }
        let mut next = Vec::with_capacity(width / 2 * (height / 2).max(1));
        for y in (0..height).step_by(2) {
            for x in (0..width).step_by(2) {
                let top = y * width + x;
                let bottom = (y + 1).min(height - 1) * width + x;
                next.push(std::array::from_fn(|c| {
                    (level[top][c] + level[top + 1][c] + level[bottom][c] + level[bottom + 1][c])
                        * 0.25
                }));
            }
        }
        level = next;
        width /= 2;
        height = (height / 2).max(1);
    }
}

pub(super) fn table(device: &gpu::Device, queue: &gpu::Queue) -> gpu::TextureView {
    let levels = mips();
    let bytes: Vec<&[u8]> = levels
        .iter()
        .map(|level| bytemuck::cast_slice(level))
        .collect();
    super::upload(
        device,
        queue,
        "fabric_thread_shade",
        gpu::TextureFormat::Rgba16Float,
        [THREADS as u32, KNOTS as u32],
        &bytes,
    )
}

#[test]
fn thread_shades_have_unit_spread_and_keep_both_moments() {
    let levels = mips();
    assert_eq!(levels.len(), 11);
    for texel in &levels[0] {
        for c in 0..2 {
            let z = f16::from_bits(texel[c]).to_f64();
            let square = f16::from_bits(texel[c + 2]).to_f64();
            // Both values round to half precision independently.
            assert!((square - z * z).abs() <= 0.002 * square + 1e-7);
        }
    }
    for c in 0..4 {
        // The squares average near one, where half precision rounds more coarsely.
        let tolerance = if c < 2 { 0.0001 } else { 0.001 };
        let mut previous = 0.0;
        for (i, level) in levels.iter().enumerate() {
            assert_eq!(level.len(), (THREADS >> i) * (KNOTS >> i).max(1));
            let values = level.iter().map(|z| f16::from_bits(z[c]).to_f64());
            let mean = values.clone().sum::<f64>() / level.len() as f64;
            if i == 0 && c < 2 {
                let variance = values.map(|z| (z - mean).powi(2)).sum::<f64>() / level.len() as f64;
                assert!(mean.abs() < 0.05, "channel {c} mean {mean}");
                assert!(
                    (variance.sqrt() - 1.0).abs() < 0.05,
                    "channel {c} variance {variance}"
                );
            } else if i > 0 {
                assert!(
                    (mean - previous).abs() < tolerance,
                    "channel {c} level {i}: {previous} to {mean}"
                );
            }
            previous = mean;
        }
    }
}
