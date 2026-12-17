//! What of a fabric's raised yarns is seen, and how it is lit, by the angle it is seen at.
//!
//! The fabric layer draws a smooth surface that carries the yarns' normals. Seen at a shallow
//! angle real yarns show the sides that face the viewer and hide the others, and those sides take
//! the light differently: cloth seen from the light's side is brighter than its maps say (linen by
//! half), and its fuzz weaker, as the sides seen are seen less edge on. Both follow from the height
//! map alone: which points a direction reaches over the yarns in its way.
//!
//! Worked out once when the fabric is registered, from a sample of its points, as factors on what
//! the smooth surface gives. Against path traced relief (a wool and a linen, light 30 and 75
//! degrees off, by the cloth's angle) the factors were within about a tenth where the smooth
//! surface was up to half off and more.

use super::{facet_share, SheenLobe};
use std::f32::consts::TAU;

/// Factors by the view's cosine to the cloth (rows, at 1 - n.v = 0, 1/7 .. 1) and the light's
/// (columns, at 1/8, 3/8, 5/8, 7/8). The first table gives the level, the second what to add
/// times the cosine of the angle between view and light round the normal.
#[derive(Clone, Copy, Debug)]
pub struct VisibleYarns {
    /// On the diffuse light of a light.
    pub base: [[[f32; 4]; 8]; 2],
    /// On its fuzz.
    pub fuzz: [[[f32; 4]; 8]; 2],
    /// On the fuzz under light from all around, and on what the fuzz takes from the base.
    pub sky: [f32; 8],
}

impl VisibleYarns {
    /// A fabric without relief.
    pub const FLAT: Self = Self {
        base: [[[1.0; 4]; 8], [[0.0; 4]; 8]],
        fuzz: [[[1.0; 4]; 8], [[0.0; 4]; 8]],
        sky: [1.0; 8],
    };
}

/// The directions round the normal.
const AROUND: usize = 8;
/// The heights are read on a grid of at most this many points a side, the yarns sampled at
/// `SAMPLED` squared of them.
const GRID: usize = 256;
const SAMPLED: usize = 48;

struct Point {
    /// The relief's normal, and how bright the yarn is beside the mean, and how much of it is fibre.
    n: [f32; 3],
    colour: f32,
    cover: f32,
    /// The steepest rise toward each direction: a ray that leaves steeper is free.
    horizon: [f32; AROUND],
    /// The part of the sky over it, weighted by its cosine to the cloth.
    open: f32,
}

/// `size`: the maps' edge. `colour`: the multiplier on the garment's colour at a texel.
/// `packed`: roughness, height, fuzz coverage. `normal`: tangent space. All four bytes a texel.
/// `albedo`: the mean of the garment's colour under the fabric, and `sheen` how bright its fuzz is:
/// both throw light from yarn to yarn. The height has no unit of its own here: the normal map's slopes give its scale.
pub fn visible_yarns(
    size: usize,
    colour: impl Fn(usize) -> f32,
    packed: &[u8],
    normal: &[u8],
    albedo: f32,
    sheen: f32,
    fit: &[[f32; 3]; 8],
) -> VisibleYarns {
    let edge = size.min(GRID);
    let step = size / edge;
    // each grid point: the mean height, slope (dz/dx, dz/dy), colour and coverage of its texels
    let mut height = vec![0.0f32; edge * edge];
    let mut slope = vec![[0.0f32; 2]; edge * edge];
    let mut look = vec![[0.0f32; 2]; edge * edge];
    for y in 0..edge {
        for x in 0..edge {
            let at = y * edge + x;
            for ty in 0..step {
                for tx in 0..step {
                    let t = (y * step + ty) * size + x * step + tx;
                    let n = [0, 1, 2].map(|c| normal[t * 4 + c] as f32 / 127.5 - 1.0);
                    let nz = n[2].max(0.1);
                    height[at] += packed[t * 4 + 1] as f32 / 255.0;
                    slope[at][0] -= n[0] / nz;
                    // (green is up, and the map's rows run down)
                    slope[at][1] -= n[1] / nz;
                    look[at][0] += colour(t);
                    look[at][1] += packed[t * 4 + 2] as f32 / 255.0;
                }
            }
            let of = 1.0 / (step * step) as f32;
            height[at] *= of;
            slope[at] = slope[at].map(|s| s * of);
            look[at] = look[at].map(|s| s * of);
        }
    }
    let wrap = |x: i32| x.rem_euclid(edge as i32) as usize;
    let h = |x: i32, y: i32| height[wrap(y) * edge + wrap(x)];
    // The scale that makes the heights' own slopes the normal map's, in grid steps.
    let (mut along, mut own) = (0.0f64, 0.0f64);
    for y in 0..edge as i32 {
        for x in 0..edge as i32 {
            let s = slope[y as usize * edge + x as usize];
            let dx = (h(x + 1, y) - h(x - 1, y)) * 0.5;
            let dy = (h(x, y - 1) - h(x, y + 1)) * 0.5;
            along += (s[0] * dx + s[1] * dy) as f64;
            own += (dx * dx + dy * dy) as f64;
        }
    }
    let scale = if own > 1e-12 {
        (along / own) as f32
    } else {
        0.0
    };
    // (no relief to speak of, or a height map that has nothing to do with the normals)
    if !(scale > 1e-3) {
        return VisibleYarns::FLAT;
    }
    for value in height.iter_mut() {
        *value *= scale;
    }
    let points = sample_points(edge, &height, &look);
    fit_yarns(&points, albedo, sheen, fit)
}

fn turn(k: usize) -> f32 {
    (k as f32 + 0.5) / AROUND as f32 * TAU
}

fn sample_points(edge: usize, height: &[f32], look: &[[f32; 2]]) -> Vec<Point> {
    let wrap = |x: i32| x.rem_euclid(edge as i32) as usize;
    let h = |x: f32, y: f32| {
        let (ix, iy) = (x.floor(), y.floor());
        let (fx, fy) = (x - ix, y - iy);
        let at = |dx: i32, dy: i32| height[wrap(iy as i32 + dy) * edge + wrap(ix as i32 + dx)];
        (at(0, 0) * (1.0 - fx) + at(1, 0) * fx) * (1.0 - fy)
            + (at(0, 1) * (1.0 - fx) + at(1, 1) * fx) * fy
    };
    let (low, high) = height
        .iter()
        .fold((f32::MAX, f32::MIN), |(l, t), v| (l.min(*v), t.max(*v)));
    // The lowest ray rises one step in twenty. Only an extreme map needs a cap.
    let reach = ((high - low) * 20.0).clamp(8.0, (64 * edge) as f32);

    let taken = SAMPLED.min(edge);
    let mut points = Vec::with_capacity(taken * taken);
    let mut seed = 0x9E37_79B9u32;
    for sy in 0..taken {
        for sx in 0..taken {
            // one point in each square of the grid, anywhere in it
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                (seed >> 8) as f32 / (1u32 << 24) as f32
            };
            let cell = edge as f32 / taken as f32;
            let x = (((sx as f32 + next()) * cell) as i32).min(edge as i32 - 1);
            let y = (((sy as f32 + next()) * cell) as i32).min(edge as i32 - 1);
            let (px, py) = (x as f32, y as f32);
            let here = h(px, py);
            let dx = (h(px + 1.0, py) - h(px - 1.0, py)) * 0.5;
            let dy = (h(px, py - 1.0) - h(px, py + 1.0)) * 0.5;
            let length = (1.0 + dx * dx + dy * dy).sqrt();
            let mut horizon = [0.0f32; AROUND];
            for (k, rise) in horizon.iter_mut().enumerate() {
                let (c, s) = (turn(k).cos(), turn(k).sin());
                let mut t = 1.0f32;
                let mut most = -9.0f32;
                while t <= reach {
                    most = most.max((h(px + c * t, py - s * t) - here) / t);
                    t = if t < 6.0 { t + 1.0 } else { t * 1.18 };
                }
                *rise = most;
            }
            let at = y as usize * edge + x as usize;
            points.push(Point {
                n: [-dx / length, -dy / length, 1.0 / length],
                colour: look[at][0],
                cover: look[at][1],
                open: horizon
                    .iter()
                    .map(|r| 1.0 / (1.0 + r.max(0.0).powi(2)))
                    .sum::<f32>()
                    / AROUND as f32,
                horizon,
            });
        }
    }
    points
}

fn fit_yarns(points: &[Point], albedo: f32, sheen: f32, fit: &[[f32; 3]; 8]) -> VisibleYarns {
    let lobe = SheenLobe::new(fit);
    let direction = |cosine: f32, k: usize| {
        let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
        [sine * turn(k).cos(), sine * turn(k).sin(), cosine]
    };
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    // whether a ray that leaves along `d` (round: k) is free
    let free = |p: &Point, d: [f32; 3], k: usize| {
        d[2] > p.horizon[k] * (1.0 - d[2] * d[2]).max(0.0).sqrt()
    };
    // What a point throws back of light from all around: its colour, and its fuzz (seen from all
    // around as well, so about its reflectance half way over).
    let round = sheen * lobe.view_of(0.5)[3];
    let throws = |p: &Point| (p.colour * albedo + p.cover * round).min(0.9);
    let mean_throw = points.iter().map(throws).sum::<f32>() / points.len() as f32;
    let area = points.iter().map(|p| 1.0 / p.n[2]).sum::<f32>();
    let mut out = VisibleYarns::FLAT;
    // A light's diffuse: what each point takes, with the yarns' shadows; what the hollows get from
    // the yarns about them.
    let lights: Vec<Vec<(Vec<f32>, f32)>> = (0..4)
        .map(|j| {
            (0..AROUND)
                .map(|k| {
                    let l = direction(j as f32 / 4.0 + 0.125, k);
                    let lit: Vec<f32> = points
                        .iter()
                        .map(|p| {
                            if free(p, l, k) {
                                dot(p.n, l).max(0.0)
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    let thrown = lit
                        .iter()
                        .zip(points)
                        .map(|(lit, p)| lit * throws(p) / p.n[2])
                        .sum::<f32>()
                        / area;
                    (lit, thrown)
                })
                .collect()
        })
        .collect();
    for i in 0..8 {
        let cosine = (1.0 - i as f32 / 7.0).max(0.05);
        let mut sums = [[[0.0f64; 2]; 5]; 4]; // per light's cosine: (seen, turned, smooth) x (base, fuzz)
        let mut sky = [0.0f64; 2];
        for kv in 0..AROUND {
            let v = direction(cosine, kv);
            // how much of the picture each point fills
            let fills: Vec<f32> = points
                .iter()
                .map(|p| {
                    if free(p, v, kv) {
                        dot(p.n, v).max(0.0) / p.n[2]
                    } else {
                        0.0
                    }
                })
                .collect();
            let filled = fills.iter().sum::<f32>().max(1e-6);
            let views: Vec<[f32; 4]> = points.iter().map(|p| lobe.view_of(dot(p.n, v))).collect();
            for ((p, fill), view) in points.iter().zip(&fills).zip(&views) {
                // (the smooth surface reads its fuzz at the cosine's size)
                let there = lobe.view_of(dot(p.n, v).abs())[3] * p.cover;
                // (where a yarn stands before the sky, what that yarn throws of the sky)
                let light = p.open + (1.0 - p.open) * mean_throw;
                sky[0] += (fill / filled * view[3] * p.cover * light) as f64;
                sky[1] += (there / points.len() as f32) as f64;
            }
            for (j, sums) in sums.iter_mut().enumerate() {
                for kl in 0..AROUND {
                    let l = direction(j as f32 / 4.0 + 0.125, kl);
                    let (lit, thrown) = &lights[j][kl];
                    let between = (turn(kl) - turn(kv)).cos() as f64;
                    let (mut seen, mut smooth) = ([0.0f32; 2], [0.0f32; 2]);
                    for (q, p) in points.iter().enumerate() {
                        let share = facet_share(dot(p.n, l), p.n[2], l[2]);
                        smooth[0] += p.colour * share;
                        seen[0] += fills[q] * p.colour * (lit[q] + thrown * (1.0 - p.open));
                        if p.cover > 0.0 && (share > 0.0 || fills[q] > 0.0) {
                            let fuzz = lobe.at(p.n, views[q], v, l) * p.cover;
                            smooth[1] += fuzz * share;
                            let round =
                                views[q][3] / std::f32::consts::PI * thrown * (1.0 - p.open);
                            seen[1] += fills[q] * (fuzz * lit[q] + p.cover * round);
                        }
                    }
                    for c in 0..2 {
                        let seen = (seen[c] / filled) as f64;
                        let smooth = (smooth[c] / points.len() as f32) as f64;
                        sums[0][c] += seen;
                        sums[1][c] += seen * between;
                        sums[2][c] += smooth;
                        sums[3][c] += smooth * between;
                        sums[4][c] += smooth * between * between;
                    }
                }
            }
        }
        for (c, [levels, turns]) in [&mut out.base, &mut out.fuzz].into_iter().enumerate() {
            for j in 0..4 {
                let (level, turned) = fit_column(sums[j].map(|pair| pair[c]));
                levels[i][j] = level as f32;
                turns[i][j] = turned as f32;
            }
        }
        if sky[1] > 1e-9 {
            out.sky[i] = ((sky[0] / sky[1]) as f32).clamp(0.0, 2.0);
        }
    }
    out
}

// The smooth cloth's light turns with t too, so fit both parts together.
fn fit_column([q0, q1, s0, s1, s2]: [f64; 5]) -> (f64, f64) {
    if s0 <= 1e-9 {
        return (1.0, 0.0);
    }
    let det = s0 * s2 - s1 * s1;
    if det <= 1e-6 * s0 * s0 {
        return ((q0 / s0).clamp(0.0, 4.0), 0.0);
    }
    let level = (q0 * s2 - q1 * s1) / det;
    let turned = (q1 * s0 - q0 * s1) / det;
    if turned.abs() > level {
        // One side would go negative. Fit the level with that side held at zero.
        let sign = turned.signum();
        let weight = s0 + 2.0 * sign * s1 + s2;
        if weight <= 0.0 {
            return (0.0, 0.0);
        }
        let level = ((q0 + sign * q1) / weight).clamp(0.0, 4.0);
        return (level, sign * level);
    }
    if !(0.0..=4.0).contains(&level) {
        let level = level.clamp(0.0, 4.0);
        let turned = (q1 - level * s1) / s2;
        return (level, turned.clamp(-level, level));
    }
    (level, turned)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Round yarns along v, `rise` high for a half width of one, 16 texels wide.
    fn yarns(size: usize, rise: f32) -> (Vec<u8>, Vec<u8>) {
        let (mut packed, mut normal) = (Vec::new(), Vec::new());
        for t in 0..size * size {
            let across = ((t % size % 16) as f32 + 0.5) / 8.0 - 1.0;
            let height = (1.0 - 0.9 * across * across).sqrt();
            let slope = -rise * 0.9 * across / height;
            let length = (1.0 + slope * slope).sqrt();
            packed.extend([200, (height * 255.0) as u8, 200, 255]);
            let n = [-slope / length, 0.0, 1.0 / length];
            normal.extend(n.map(|c| ((c * 0.5 + 0.5) * 255.0).round() as u8));
            normal.push(255);
        }
        (packed, normal)
    }

    fn seen(rise: f32) -> VisibleYarns {
        let (packed, normal) = yarns(64, rise);
        let fit = super::super::fuzz_fit(0.5);
        visible_yarns(64, |_| 1.0, &packed, &normal, 0.2, 0.5, &fit)
    }

    #[test]
    fn the_fit_holds_one_side_at_zero() {
        // Fuzz at row 7, column 2 of the raised yarns below, with the light also reversed.
        let (q0, q1) = (0.23581530, -0.04459393);
        let (s0, s1, s2) = (0.96132199, 0.48012714, 0.50465636);
        let expected = (q0 - q1) / (s0 - 2.0 * s1 + s2);
        for side in [1.0, -1.0] {
            let (level, turned) = fit_column([q0, side * q1, s0, side * s1, s2]);
            assert!((level - expected).abs() < 1e-12);
            assert_eq!(turned, -side * level);
        }
    }

    #[test]
    fn a_low_ray_meets_a_yarn_more_than_four_tiles_away() {
        let mut height = [0.0; 64];
        height[2 * 8 + 2] = 4.0;
        let points = sample_points(8, &height, &[[1.0; 2]; 64]);
        // From the origin the first direction meets the raised texel about 37 steps out.
        let cosine = 0.05f32;
        assert!(points[0].horizon[0] * (1.0 - cosine * cosine).sqrt() >= cosine);
    }

    /// The smallest maps a fabric may have.
    #[test]
    fn a_tile_of_four_texels_is_worked_out() {
        let packed: Vec<u8> = (0..16)
            .flat_map(|t| [200, [0, 255, 255, 0][t % 4], 200, 255])
            .collect();
        let normal: Vec<u8> = (0..16)
            .flat_map(|t| [[60, 128, 128, 196][t % 4], 128, 230, 255])
            .collect();
        let fit = super::super::fuzz_fit(0.5);
        let out = visible_yarns(4, |_| 1.0, &packed, &normal, 0.2, 0.5, &fit);
        assert!(out.sky.iter().all(|s| s.is_finite()));
    }

    /// Yarns that hardly rise leave the cloth's light as it is from every side: the smooth cloth's
    /// own turn with the light's side is not taken for the yarns'.
    #[test]
    fn nearly_flat_yarns_change_nothing() {
        let out = seen(0.01);
        for [levels, turns] in [out.base, out.fuzz] {
            for (level, turned) in levels.into_iter().zip(turns) {
                for j in 0..4 {
                    for t in [-1.0, 1.0] {
                        let factor = level[j] + turned[j] * t;
                        assert!((factor - 1.0).abs() < 0.05, "{level:?} {turned:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn raised_yarns_give_no_negative_light_from_either_side() {
        // The narrow fuzz lobe turns strongly enough to take the fit below zero.
        let (packed, normal) = yarns(16, 0.5);
        let fit = super::super::fuzz_fit(0.2);
        let out = visible_yarns(16, |_| 1.0, &packed, &normal, 0.2, 0.5, &fit);
        for [levels, turns] in [out.base, out.fuzz] {
            for (level, turned) in levels.into_iter().zip(turns) {
                for j in 0..4 {
                    assert!((0.0..=4.0).contains(&level[j]));
                    assert!(
                        level[j] - turned[j] >= 0.0 && level[j] + turned[j] >= 0.0,
                        "{level:?} {turned:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn cloth_without_relief_is_left_as_it_is() {
        let flat = [128u8, 128, 255, 255].repeat(64 * 64);
        let packed = [200u8, 128, 200, 255].repeat(64 * 64);
        let fit = super::super::fuzz_fit(0.5);
        let out = visible_yarns(64, |_| 1.0, &packed, &flat, 0.2, 0.5, &fit);
        assert_eq!(out.base, VisibleYarns::FLAT.base);
        assert_eq!(out.fuzz, VisibleYarns::FLAT.fuzz);
        assert_eq!(out.sky, VisibleYarns::FLAT.sky);
    }

    // A light at cosine 0.5 lies halfway between the middle columns.
    fn middle(row: [f32; 4]) -> f32 {
        (row[1] + row[2]) * 0.5
    }

    /// Seen at a shallow angle from the light's side, raised yarns show their lit sides: brighter
    /// than from the other side. Their fuzz under the sky is weaker than seen from straight above.
    #[test]
    fn raised_yarns_seen_from_the_lights_side_are_brighter() {
        let out = seen(1.0);
        let level = middle(out.base[0][5]);
        let turned = middle(out.base[1][5]);
        assert!(level + turned > 1.1, "{level} {turned}");
        assert!(level + turned > level - turned + 0.2, "{level} {turned}");
        assert!(out.sky[3] < 0.8 * out.sky[0], "{:?}", out.sky);
        // seen from straight above there are no sides
        assert!(out.base[1][0].iter().all(|t| t.abs() < 0.05));
    }

    /// The height map has no unit: the normal map's slopes give it one.
    #[test]
    fn the_relief_takes_its_height_from_the_normals() {
        let turned = |v: VisibleYarns| middle(v.base[1][5]);
        assert!(turned(seen(1.0)) > 1.5 * turned(seen(0.3)));
    }
}
