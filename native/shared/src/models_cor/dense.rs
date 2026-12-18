//! Taylor expansion of exp(-d²) in a cell of mean triangle weights.
//! With a+b <= 1, |delta d| <= 5/128. For |d| <= 10 the seventh
//! derivative divided by 7! is bounded by exp(-d²) times
//! sum(20^(7-2j) / (j! (7-2j)!)), j=0..3. Allow exp(20*5/128)
//! for variation across the cell. Relative kernel error < 8.6e-5.
//! Positive masses give centre error <= epsilon/(1-epsilon) times
//! the mesh diameter, before rounding. Recheck ambiguous cutoffs exactly.
use super::*;

pub(super) struct Bin {
    u: f64,
    v: f64,
    moments: [Sum; 28],
    diagonal: bool,
}

pub(super) fn bins(
    samples: &[Sample],
    batch: &[Triangle],
    cancel: &AtomicBool,
) -> Option<Vec<Bin>> {
    let mut diagonal = true;
    for &s in samples {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        let (u, v, _) = s.read(batch);
        if (u + v - 1.).abs() >= 1e-15 {
            diagonal = false;
            break;
        }
    }
    let resolution = 128.;
    let mut index = vec![usize::MAX; (resolution as usize).pow(2)];
    let mut bins = Vec::new();
    for &s in samples {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        let (u, v, point) = s.read(batch);
        let cell = |x: f64| ((x * resolution) as usize).min(resolution as usize - 1);
        let i = cell(u);
        let j = if diagonal {
            resolution as usize - 1 - i
        } else {
            cell(v)
        };
        let id = &mut index[i * resolution as usize + j];
        if *id == usize::MAX {
            *id = bins.len();
            bins.push(Bin {
                u: (i as f64 + 0.5) / resolution,
                v: (j as f64 + 0.5) / resolution,
                moments: [[0.; 4]; 28],
                diagonal,
            });
        }
        let bin = &mut bins[*id];
        let x = (bin.u - u) / SIGMA;
        let y = (v - bin.v) / SIGMA;
        let mut mx = u * v;
        let mut k = 0;
        for i in 0..=6 {
            let mut m = mx;
            for _ in 0..=if diagonal { 0 } else { 6 - i } {
                accumulate(&mut bin.moments[k], point, m);
                m *= y;
                k += 1;
            }
            mx *= x;
        }
    }
    Some(bins)
}

pub(super) fn evaluate(bins: &[Bin], a: f64, b: f64, cancel: &AtomicBool) -> Option<Sum> {
    let mut sum = [0.; 4];
    // Divide powers by factorials for the binomial expansion.
    let powers = |x: f64| {
        let mut p = [1.; 7];
        for i in 1..7 {
            p[i] = p[i - 1] * x / i as f64;
        }
        p
    };
    let pa = powers(a);
    let pb = powers(b);
    let both = powers(a + b);
    for chunk in bins.chunks(256) {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        for bin in chunk {
            let d = (a * bin.v - b * bin.u) / SIGMA;
            let mut derivatives = [0.; 7];
            derivatives[0] = (-d * d).exp();
            derivatives[1] = -2. * d * derivatives[0];
            for i in 2..7 {
                derivatives[i] =
                    -2. * (d * derivatives[i - 1] + (i - 1) as f64 * derivatives[i - 2]);
            }
            if bin.diagonal {
                for i in 0..7 {
                    accumulate(&mut sum, &bin.moments[i], derivatives[i] * both[i]);
                }
            } else {
                let mut k = 0;
                for i in 0..7 {
                    for j in 0..7 - i {
                        accumulate(
                            &mut sum,
                            &bin.moments[k],
                            derivatives[i + j] * pb[i] * pa[j],
                        );
                        k += 1;
                    }
                }
            }
        }
    }
    Some(sum)
}
