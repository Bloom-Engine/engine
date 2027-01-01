//! The gather with a limit on its reads (`gather_blocks`) against the one that reads every texel.
//! `BLOOM_KEEP_BOKEH=<directory>` keeps a sheet of both, with the quarter grid beside them.
use super::*;
use std::io::Write;

const W: u32 = 320;
const H: u32 = 320;
/// Just under 16 pixels: the largest radius of the half grid, and its dearest.
const CAP: f32 = 15.9 / H as f32;

/// Past the test harness, which keeps what a passing test prints to itself.
fn say(line: std::fmt::Arguments) {
    writeln!(std::io::stderr(), "bokeh taps: {line}").unwrap();
}

#[test]
fn every_texel_is_read_once() {
    for radius in [4.01f32, 5., 5.76, 6.5, 7.2, 7.95, 8.] {
        let count = block_count(radius);
        let all = 1 + 4 * kernel().partition_point(|tap| tap[2] < radius + 0.5);
        let reads = 36 + count;
        say(format_args!(
            "radius {radius} of the half grid: {all} reads before, {reads} now"
        ));
        assert!(count <= BLOCKS && reads * 10 < all * 9);
        for (px, py) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            // As the shader walks them, from the cell (px, py) of the block at the origin.
            let mut seen = std::collections::HashSet::new();
            let mut block = |x: i32, y: i32| {
                for (i, j) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    assert!(seen.insert((2 * x + i - px, 2 * y + j - py)));
                }
            };
            for i in 0..9 {
                block(i % 3 - 1, i / 3 - 1);
            }
            for tap in &block_kernel()[..count] {
                let (x, y) = (tap[0] as i32, tap[1] as i32);
                block(x * (1 - 2 * px), y * (1 - 2 * py));
            }
            for y in -9..=9 {
                for x in -9..=9 {
                    if ((x * x + y * y) as f32).sqrt() < radius + 0.5 {
                        assert!(seen.contains(&(x, y)), "{x},{y} at radius {radius}");
                    }
                }
            }
        }
    }
    // Where every texel takes few reads, they stay: 69 at most.
    assert!(!limits_taps(2, EVERY_TEXEL_RADIUS));
    assert_eq!(
        1 + 4 * kernel().partition_point(|tap| tap[2] < EVERY_TEXEL_RADIUS + 0.5),
        69
    );
    assert!(!limits_taps(4, 8.));
}

/// How much of the pixel a square light of `size` pixels round `at` covers.
fn light(x: u32, y: u32, at: [f32; 2], size: f32) -> f32 {
    let along = |p: u32, c: f32| {
        let p = p as f32;
        ((p + 1.).min(c + size / 2.) - p.max(c - size / 2.)).clamp(0., 1.)
    };
    along(x, at[0]) * along(y, at[1])
}

/// A head, shoulders and a thin staff, `inside` the outline and `outside` of it.
fn figure(x: u32, y: u32, inside: f32, outside: f32) -> Pixel {
    let (x, y) = (x as f32 + 0.5, y as f32 + 0.5);
    let body = ((x - 160.) / 42.).hypot((y - 90.) / 50.) < 1.
        || (y > 130. && (x - 160.).abs() < 70. - 20. * (y * 0.05).cos())
        || (x - 70. - y * 0.15).abs() < 4.;
    if body {
        let weave = if (x * 0.9).sin() * (y * 0.7).sin() > 0. {
            0.18
        } else {
            0.08
        };
        [weave, weave * 0.8, weave * 0.6, inside]
    } else {
        let v = y / H as f32;
        [0.5 + 0.3 * v, 0.7 + 0.15 * v, 1.1, outside]
    }
}

/// Forty lights of several sizes, colours and distances.
fn lights(x: u32, y: u32) -> Pixel {
    let mut p = [0.02, 0.02, 0.02, 60.];
    let mut seed = 7u32;
    let mut next = |n: u32| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 16) % n
    };
    for _ in 0..40 {
        let at = [(20 + next(280)) as f32, (20 + next(280)) as f32];
        let size = (2 + next(3)) as f32;
        let z = [12., 16., 30., 50.][next(4) as usize];
        let rgb = [next(80) as f32, next(80) as f32, next(80) as f32];
        let cover = light(x, y, at, size);
        if cover > 0. {
            p = [
                p[0] + rgb[0] * cover,
                p[1] + rgb[1] * cover,
                p[2] + rgb[2] * cover,
                z,
            ];
        }
    }
    p
}

/// As on a screen, in steps of an 8-bit picture.
fn shown(v: f32) -> f32 {
    (v / (1. + v)).max(0.).powf(1. / 2.2) * 255.
}

struct Difference {
    mean: f32,
    /// Only one channel in a hundred differs more.
    most: f32,
    max: f32,
}

fn difference(a: &[Pixel], b: &[Pixel]) -> Difference {
    let mut all: Vec<f32> = a
        .iter()
        .zip(b)
        .flat_map(|(a, b)| (0..3).map(|i| (shown(a[i]) - shown(b[i])).abs()))
        .collect();
    assert!(all.iter().all(|d| d.is_finite()));
    all.sort_by(f32::total_cmp);
    Difference {
        mean: all.iter().sum::<f32>() / all.len() as f32,
        most: all[all.len() * 99 / 100],
        max: all[all.len() - 1],
    }
}

/// Every texel, the limited reads, and the quarter grid.
fn three_ways(r: &mut Renderer) -> [Vec<Pixel>; 3] {
    r.bokeh.every_texel = true;
    let all = resolve(r, true, CAP);
    r.bokeh.every_texel = false;
    let limited = resolve(r, true, CAP);
    assert!(r.bokeh.targets.blocks.is_some());
    // The same radius does not fit the half grid of a smaller device class.
    r.bokeh.class = DeviceClass::MobileMid;
    let quarter = resolve(r, true, CAP);
    assert!(r.bokeh.targets.scale == 4 && r.bokeh.targets.blocks.is_none());
    r.bokeh.class = DeviceClass::Desktop;
    [all, limited, quarter]
}

type Draw = fn(u32, u32) -> Pixel;

#[test]
fn limited_reads_keep_the_picture() {
    let Some(mut eng) = engine(W, H, false) else {
        return;
    };
    let r = &mut eng.renderer;
    let scene = Scene::new(r);
    // Limits for the mean and for all but one channel in a hundred, in steps of an 8-bit picture.
    // Four steps within a soft outline are not seen. A disc's own colour must be exact: only its
    // rim, far less than a hundredth of the picture, may differ. Where many discs of unequal size
    // overlap, two lights can share a block, which has one radius: a rim moves by up to a pixel.
    let scenes: [(&str, Draw, f32, f32); 13] = [
        (
            "smooth background",
            |x, y| {
                let (u, v) = (x as f32 / W as f32, y as f32 / H as f32);
                [0.2 + 0.6 * v, 0.3 + 0.4 * u, 0.5, 11. + 25. * v]
            },
            0.1,
            0.5,
        ),
        (
            "light before a farther background",
            |x, y| {
                let c = light(x, y, [161., 161.], 2.);
                let z = if c > 0. { 25. } else { 60. };
                [256. * c, 180. * c, 100. * c, z]
            },
            0.05,
            0.5,
        ),
        (
            "light nearer than the focus",
            |x, y| {
                let c = light(x, y, [161., 161.], 2.);
                [256. * c, 180. * c, 100. * c, 4.]
            },
            0.05,
            0.5,
        ),
        (
            "figure far before the focus, sky",
            |x, y| figure(x, y, 4., 1000.),
            0.2,
            2.5,
        ),
        (
            "figure before the focus, sky",
            |x, y| figure(x, y, 7., 1000.),
            0.2,
            2.5,
        ),
        (
            "figure nearly in focus, sky",
            |x, y| figure(x, y, 8., 1000.),
            0.3,
            3.,
        ),
        (
            "figure little before the focus, sky",
            |x, y| figure(x, y, 8.5, 1000.),
            0.3,
            3.,
        ),
        (
            "figure little behind the focus, sky",
            |x, y| figure(x, y, 11.2, 1000.),
            0.1,
            2.,
        ),
        (
            "figure behind the focus, sky",
            |x, y| figure(x, y, 13., 1000.),
            0.35,
            4.5,
        ),
        (
            "figure far behind the focus, sky",
            |x, y| figure(x, y, 15., 1000.),
            0.35,
            4.5,
        ),
        (
            "sharp figure, blurred background",
            |x, y| figure(x, y, 10., 40.),
            0.05,
            0.5,
        ),
        (
            "stripe along the picture's edge",
            |x, y| {
                let white = (2..4).contains(&x) || (H - 4..H - 2).contains(&y);
                [if white { 1. } else { 0.02 }, 0.1, 0.1, 25.]
            },
            0.1,
            2.,
        ),
        ("forty lights", lights, 1., 16.),
    ];
    let mut sheet = image::RgbImage::new(3 * 300, scenes.len() as u32 * 300);
    let mut failed = Vec::new();
    let mut outlines = [0.; 2];
    for (row, (name, draw, mean, most)) in scenes.into_iter().enumerate() {
        scene.upload(r, draw);
        let pictures = three_ways(r);
        let limited = difference(&pictures[0], &pictures[1]);
        let quarter = difference(&pictures[0], &pictures[2]);
        say(format_args!(
            "{name}: mean {:.3}, 99 of 100 below {:.2}, max {:.1} (quarter grid {:.3}, {:.2}, {:.1})",
            limited.mean, limited.most, limited.max, quarter.mean, quarter.most, quarter.max
        ));
        if limited.mean > mean || limited.most > most {
            failed.push(name);
        }
        if name.ends_with("focus, sky") {
            outlines[0] += limited.mean;
            outlines[1] += quarter.mean;
        }
        for (column, picture) in pictures.iter().enumerate() {
            for y in 0..297 {
                for x in 0..297 {
                    // 99 pixels a side, three times as large.
                    let p = picture[((95 + y / 3) * W + 75 + x / 3) as usize];
                    let rgb = [p[0], p[1], p[2]].map(|v| shown(v).round() as u8);
                    sheet.put_pixel(
                        column as u32 * 300 + x,
                        row as u32 * 300 + y,
                        image::Rgb(rgb),
                    );
                }
            }
        }
    }
    if let Some(directory) = std::env::var_os("BLOOM_KEEP_BOKEH") {
        std::fs::create_dir_all(&directory).unwrap();
        sheet
            .save(std::path::Path::new(&directory).join("taps.png"))
            .unwrap();
    }
    assert!(failed.is_empty(), "{failed:?}");
    // The measure sees what the coarser grid does to the outlines of all the figures: six times as
    // much as the limited reads.
    assert!(outlines[1] > 4. * outlines[0], "{outlines:?}");
}

/// A small light moves by a quarter of a pixel at a time. Its disc must keep its brightness, stay
/// even and go along with it.
#[test]
fn a_disc_moves_with_its_light() {
    let Some(mut eng) = engine(W, H, false) else {
        return;
    };
    let r = &mut eng.renderer;
    let scene = Scene::new(r);
    for every_texel in [true, false] {
        r.bokeh.every_texel = every_texel;
        let (mut off, mut spread) = (0f32, 0f32);
        let (mut energies, mut centres) = (Vec::new(), Vec::new());
        for step in 0..=32 {
            // Across all positions within a block, and slowly through the rows as well.
            let at = [157. + step as f32 * 0.25, 161. + step as f32 * 0.07];
            scene.upload(r, |x, y| [256. * light(x, y, at, 2.), 0., 0., 25.]);
            let image = resolve(r, true, CAP);
            let (mut energy, mut sx, mut sy) = (0., 0., 0.);
            let (mut low, mut high, mut sum, mut n) = (f32::MAX, 0f32, 0., 0.);
            for (i, p) in image.iter().enumerate() {
                let x = (i as u32 % W) as f32 + 0.5;
                let y = (i as u32 / W) as f32 + 0.5;
                energy += p[0];
                sx += p[0] * x;
                sy += p[0] * y;
                if (x - at[0]).hypot(y - at[1]) < 10. {
                    low = low.min(p[0]);
                    high = high.max(p[0]);
                    sum += p[0];
                    n += 1.;
                }
            }
            assert!(energy > 0., "no disc");
            off = off.max((sx / energy - at[0]).hypot(sy / energy - at[1]));
            spread = spread.max((high - low) * n / sum);
            energies.push(energy);
            centres.push(sum / n);
        }
        let change = |v: &[f32]| {
            let low = v.iter().copied().fold(f32::MAX, f32::min);
            v.iter().copied().fold(0., f32::max) / low - 1.
        };
        let (flicker, energy) = (change(&centres), change(&energies));
        say(format_args!(
            "moving light, {}: disc at most {off:.3} px from it, unevenness {:.2} %, \
             brightness changes by {:.2} %, energy by {:.2} %",
            if every_texel {
                "every texel"
            } else {
                "limited"
            },
            100. * spread,
            100. * flicker,
            100. * energy
        ));
        // The place of a light is kept to an eighth of a texel each way: 0.354 pixels at most, along
        // the diagonal, and not to be seen on a disc of 32. Without it the disc would jump by a
        // whole pixel.
        assert!(off < 0.36, "disc {off} px from its light");
        assert!(spread < 0.03 && flicker < 0.02 && energy < 0.03);
    }
}

#[test]
fn small_radii_read_every_texel() {
    let Some(mut eng) = engine(W, H, false) else {
        return;
    };
    let r = &mut eng.renderer;
    let scene = Scene::new(r);
    scene.upload(r, |x, y| figure(x, y, 13., 1000.));
    for (pixels, limited) in [(6., false), (7.9, false), (8.2, true), (15.9, true)] {
        r.bokeh.every_texel = true;
        let all = resolve(r, true, pixels / H as f32);
        r.bokeh.every_texel = false;
        let picture = resolve(r, true, pixels / H as f32);
        assert_eq!(r.bokeh.targets.blocks.is_some(), limited, "{pixels} px");
        assert_eq!(picture != all, limited, "{pixels} px");
        say(format_args!(
            "figure at {pixels} px: mean {:.3}",
            difference(&all, &picture).mean
        ));
    }
}
