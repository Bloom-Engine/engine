//! The tile's light tables, worked out once per fabric at registration: what the fuzz of the whole
//! tile's yarns has over the fuzz of their mean normal (the far fuzz, levels 1 and 2), and what
//! level 1 makes of level 0's light on the yarns and its fuzz (level 0).

use super::*;

pub(super) type LightTable = [[[f32; 4]; 8]; 2];

pub(super) struct TileLight {
    pub(super) sheen_far: LightTable,
    pub(super) level0_diffuse: LightTable,
    pub(super) level0_fuzz: LightTable,
}

// The plain light turns too when the mean normal tilts.
#[derive(Default)]
pub(super) struct LightRatio {
    q0: f64,
    q1: f64,
    s0: f64,
    s1: f64,
    s2: f64,
}

impl LightRatio {
    pub(super) fn add(&mut self, light: f32, plain: f32, turn: f64) {
        let (light, plain) = (light as f64, plain as f64);
        self.q0 += light;
        self.q1 += light * turn;
        self.s0 += plain;
        self.s1 += plain * turn;
        self.s2 += plain * turn * turn;
    }

    // Fit both parts together as in fabric_visible::fit_column.
    pub(super) fn fit(self) -> (f64, f64) {
        let Self { q0, q1, s0, s1, s2 } = self;
        if s0 <= 1e-9 {
            return (1.0, 0.0);
        }
        let det = s0 * s2 - s1 * s1;
        if det <= 1e-6 * s0 * s0 {
            return ((q0 / s0).clamp(0.0, 4.0), 0.0);
        }
        let mut level = (q0 * s2 - q1 * s1) / det;
        let mut turned = (q1 * s0 - q0 * s1) / det;
        if turned.abs() > level {
            // Hold the dark side at zero and fit the other side again.
            let sign = turned.signum();
            let weight = s0 + 2.0 * sign * s1 + s2;
            level = ((q0 + sign * q1) / weight).max(0.0);
            turned = sign * level;
        }
        if level > 4.0 {
            return (4.0, ((q1 - 4.0 * s1) / s2).clamp(-4.0, 4.0));
        }
        (level, turned)
    }

    pub(super) fn write(self, table: &mut LightTable, i: usize, j: usize) {
        let (level, turned) = self.fit();
        table[0][i][j] = level as f32;
        table[1][i][j] = turned as f32;
    }
}

// The same five facets give the extra fuzz at level 1 and the whole fuzz at level 0.
pub(super) fn tile_light(mean: [f32; 2], spread: [f32; 2], fit: &[[f32; 3]; 8]) -> TileLight {
    use std::f32::consts::TAU;
    let sheen = SheenLobe::new(fit);
    let view_of = |cosine: f32| sheen.view_of(cosine);
    let lobe = |n, view, v, l| sheen.at(n, view, v, l);
    let facet = facet_share;
    let z = (1.0
        - mean[0] * mean[0]
        - mean[1] * mean[1]
        - spread[0] * spread[0]
        - spread[1] * spread[1])
        .max(0.0025)
        .sqrt();
    let m = [mean[0], mean[1], z];
    let length = dot3(m, m).sqrt();
    let step = [3f32.sqrt() * spread[0], 3f32.sqrt() * spread[1]];
    let facets = [
        (unit(m), 1.0 / 3.0),
        (unit([m[0] + step[0], m[1], m[2]]), 1.0 / 6.0),
        (unit([m[0] - step[0], m[1], m[2]]), 1.0 / 6.0),
        (unit([m[0], m[1] + step[1], m[2]]), 1.0 / 6.0),
        (unit([m[0], m[1] - step[1], m[2]]), 1.0 / 6.0),
    ];
    let around = 16;
    let direction = |cosine: f32, turn: usize| {
        let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
        let angle = (turn as f32 + 0.5) / around as f32 * TAU;
        [sine * angle.cos(), sine * angle.sin(), cosine]
    };
    let unchanged = [[[1.0; 4]; 8], [[0.0; 4]; 8]];
    let mut out = TileLight {
        sheen_far: [[[0.0; 4]; 8]; 2],
        level0_diffuse: unchanged,
        level0_fuzz: unchanged,
    };
    for i in 0..8 {
        for j in 0..4 {
            let (view_cosine, light_cosine) =
                ((1.0 - i as f32 / 7.0).max(0.02), j as f32 / 4.0 + 0.125);
            let (mut summed, mut turned, mut one) = (0.0f64, 0.0f64, 0.0f64);
            let mut diffuse = LightRatio::default();
            let mut fuzz = LightRatio::default();
            for turn_v in 0..around {
                let v = direction(view_cosine, turn_v);
                let views = facets.map(|(n, _)| view_of(dot3(n, v)));
                // (the shader's one lobe: the mean normal, its tables read at the yarns' mean
                // cosine to the view)
                let mean_view = view_of(dot3(facets[0].0, v) * length);
                for turn_l in 0..around {
                    let l = direction(light_cosine, turn_l);
                    let spread_l = ((spread[0] * l[0]).powi(2) + (spread[1] * l[1]).powi(2)).sqrt();
                    let (cosine, by) = (dot3(m, l), 3f32.sqrt() * spread_l);
                    let whole = 2.0 / 3.0 * facet(cosine, z, l[2])
                        + (facet(cosine - by, z, l[2]) + facet(cosine + by, z, l[2])) / 6.0;
                    let sum: f32 = facets
                        .iter()
                        .zip(&views)
                        .map(|((n, weight), view)| {
                            weight * facet(dot3(*n, l), n[2], l[2]) * lobe(*n, *view, v, l)
                        })
                        .sum();
                    let between =
                        (turn_l as f64 - turn_v as f64) / around as f64 * std::f64::consts::TAU;
                    let turn = between.cos();
                    let plain = dot3(facets[0].0, l).max(0.0);
                    diffuse.add(whole, plain, turn);
                    fuzz.add(sum, mean_view[3] / std::f32::consts::PI * plain, turn);
                    if whole <= 1e-5 {
                        continue;
                    }
                    // (the shader multiplies by `whole`)
                    let over = (sum - lobe(facets[0].0, mean_view, v, l) * whole) as f64;
                    summed += over;
                    turned += over * turn;
                    one += whole as f64;
                }
            }
            if one > 1e-9 {
                out.sheen_far[0][i][j] = ((summed / one) as f32).clamp(-64.0, 64.0);
                // (the first harmonic's weight is twice its mean product)
                out.sheen_far[1][i][j] = ((2.0 * turned / one) as f32).clamp(-64.0, 64.0);
            }
            // A flat tile never needs the change from plain fuzz to the fitted lobe.
            if spread[0] * spread[0] + spread[1] * spread[1] > 1e-6 {
                diffuse.write(&mut out.level0_diffuse, i, j);
                fuzz.write(&mut out.level0_fuzz, i, j);
            }
        }
    }
    out
}
