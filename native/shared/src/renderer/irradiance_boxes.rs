//! Baked irradiance boxes (`set_irradiance_box`): grids of L0/L1 probes with a free probe count and
//! a validity a probe. They live at the end of the lighting block, as half floats, and are looked
//! up by `irradiance_box` in shaders/common/indirect_diffuse.wgsl.
//!
//! The block has room for two boxes. Only the outer one, 0, can be set so far.

use super::types::{IrradianceBox, LightingUniforms};
use super::Renderer;

/// Probes a box can have.
pub(super) const MAX_PROBES: usize = 256;
/// The largest number a half float holds.
const LARGEST: f32 = 65504.;
/// The smallest weight a probe is stored with, in 255ths: the weights round a place never add up
/// to 0, so the shader needs no case for it.
pub(super) const SMALLEST_WEIGHT: u8 = 4;
/// `fade_lo` and `fade_hi` of a side that does not fade.
const NO_FADE: f32 = 1e6;

type Rows = [[f32; 4]; 4];

/// A box as the text describes it, its unusable probes filled.
#[derive(Clone, Debug)]
pub(super) struct ParsedBox {
    pub(super) origin: [f32; 3],
    pub(super) spacing: [f32; 3],
    pub(super) count: [u32; 3],
    pub(super) probes: Vec<Rows>,
    /// In 255ths, at least SMALLEST_WEIGHT.
    pub(super) weights: Vec<u8>,
}

/// None if anything about the text is not as `setIrradianceBox` documents it.
pub(super) fn parse(data: &str) -> Option<ParsedBox> {
    let mut words = data.split_ascii_whitespace();
    let mut number = || {
        let value = words.next()?.parse::<f32>().ok()?;
        value.is_finite().then_some(value)
    };
    let mut header = [0f32; 9];
    for value in &mut header {
        *value = number()?;
    }
    let [x, y, z, dx, dy, dz, nx, ny, nz] = header;
    let spacing = [dx, dy, dz];
    if !spacing.iter().all(|&d| d > 0. && d.recip().is_finite()) {
        return None;
    }
    let sides = [nx, ny, nz];
    if !sides
        .iter()
        .all(|&n| n.fract() == 0. && (2. ..=MAX_PROBES as f32).contains(&n))
    {
        return None;
    }
    let count = sides.map(|n| n as u32);
    let total = count.iter().product::<u32>() as usize;
    if total > MAX_PROBES {
        return None;
    }
    let mut probes = vec![[[0f32; 4]; 4]; total];
    let mut weights = vec![0u8; total];
    let mut usable = vec![false; total];
    for i in 0..total {
        for value in probes[i].iter_mut().flatten() {
            *value = number()?;
            if value.abs() > LARGEST {
                return None;
            }
        }
        let validity = number()?;
        if !(0. ..=1.).contains(&validity) {
            return None;
        }
        usable[i] = validity > 0.;
        weights[i] = ((validity * 255.).round() as u8).max(SMALLEST_WEIGHT);
    }
    if words.next().is_some() || !usable.contains(&true) {
        return None;
    }
    fill(&mut probes, usable, count, spacing);
    Some(ParsedBox {
        origin: [x, y, z],
        spacing,
        count,
        probes,
        weights,
    })
}

/// Give every unusable probe the mean of its usable neighbours, the nearer the more, and go on
/// outward from those until all have one. At least one probe is usable.
fn fill(probes: &mut [Rows], mut usable: Vec<bool>, count: [u32; 3], spacing: [f32; 3]) {
    let [nx, ny, nz] = count.map(|n| n as i32);
    let index = |x: i32, y: i32, z: i32| (x + nx * (y + ny * z)) as usize;
    while usable.contains(&false) {
        let mut filled = Vec::new();
        for (z, y, x) in
            (0..nz).flat_map(|z| (0..ny).flat_map(move |y| (0..nx).map(move |x| (z, y, x))))
        {
            if usable[index(x, y, z)] {
                continue;
            }
            let (mut sum, mut weight) = ([[0f32; 4]; 4], 0f32);
            for k in 0..27 {
                let (i, j, l) = (k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1);
                let (u, v, w) = (x + i, y + j, z + l);
                let inside = (0..nx).contains(&u) && (0..ny).contains(&v) && (0..nz).contains(&w);
                if !inside || !usable[index(u, v, w)] {
                    continue;
                }
                // (in units of the widest spacing, so that no box is too small or too large for it)
                let widest = spacing[0].max(spacing[1]).max(spacing[2]);
                let [a, b, c] = [i as f32, j as f32, l as f32];
                let away = [a * spacing[0], b * spacing[1], c * spacing[2]].map(|d| d / widest);
                let near = away
                    .iter()
                    .map(|d| d * d)
                    .sum::<f32>()
                    .sqrt()
                    .max(1e-3)
                    .recip();
                let from = &probes[index(u, v, w)];
                for (sum, value) in sum.iter_mut().flatten().zip(from.iter().flatten()) {
                    *sum += near * value;
                }
                weight += near;
            }
            if weight > 0. {
                filled.push((
                    index(x, y, z),
                    sum.map(|row| row.map(|value| value / weight)),
                ));
            }
        }
        for (at, rows) in filled {
            probes[at] = rows;
            usable[at] = true;
        }
    }
}

/// Two half floats in a word, the first one low, as the shader's `unpack2x16float` has them.
fn halves(a: f32, b: f32) -> u32 {
    let bits = |v: f32| u32::from(half::f16::from_f32(v).to_bits());
    bits(a) | bits(b) << 16
}

/// The box a caller names: only the outer one so far.
fn box_index(which: f64) -> Option<usize> {
    (which == 0.).then_some(0)
}

impl LightingUniforms {
    /// What the block starts a frame with: the defaults, and the baked light, which belongs to the
    /// loaded scene. (The bounce grid stays too; the bounce's strength and terms are a frame's own.)
    pub(super) fn next_frame(&self) -> Self {
        Self {
            probe_origin: self.probe_origin,
            probe_step: self.probe_step,
            probe_sh: self.probe_sh,
            bounce_origin: self.bounce_origin,
            bounce_cells: self.bounce_cells,
            irradiance_state: self.irradiance_state,
            irradiance_boxes: self.irradiance_boxes,
            irradiance_validity: self.irradiance_validity,
            irradiance_probes: self.irradiance_probes,
            ..Self::defaults()
        }
    }

    /// Whether the irradiance volume or a box asks for the contact term, 0 or 1. The shaders'
    /// `irradiance_contact`.
    pub(super) fn irradiance_contact(&self) -> f32 {
        self.probe_step[3].max(self.irradiance_state[1])
    }

    /// Turn the 4x3x4 volume of `set_irradiance_volume` off.
    pub(super) fn irradiance_volume_off(&mut self) {
        self.probe_origin[3] = 0.;
        self.probe_step[3] = 0.;
    }

    /// Turn a box off. Its probes stay where they are, unread, so there is little to upload.
    pub(super) fn irradiance_box_off(&mut self, index: usize) {
        self.irradiance_boxes[index].step[3] = 0.;
        self.sum_up_irradiance_boxes();
    }

    fn sum_up_irradiance_boxes(&mut self) {
        let on = self.irradiance_boxes.iter().filter(|b| b.step[3] > 0.);
        let contact = on.clone().any(|b| b.fade_lo[3] > 0.);
        let any = on.count() > 0;
        self.irradiance_state = [any as u8 as f32, contact as u8 as f32, 0., 0.];
    }

    pub(super) fn set_irradiance_box(&mut self, which: f64, data: &str, contact: bool) -> bool {
        let Some(index) = box_index(which) else {
            return false;
        };
        if data.is_empty() {
            self.irradiance_box_off(index);
            return true;
        }
        let Some(parsed) = parse(data) else {
            return false;
        };
        let first = index * MAX_PROBES;
        let [x, y, z] = parsed.origin;
        let [dx, dy, dz] = parsed.spacing.map(f32::recip);
        let [nx, ny, nz] = parsed.count;
        self.irradiance_boxes[index] = IrradianceBox {
            origin: [x, y, z, 1.],
            step: [dx, dy, dz, 1.],
            count: [nx, ny, nz, first as u32],
            fade_lo: [NO_FADE, NO_FADE, NO_FADE, contact as u8 as f32],
            fade_hi: [NO_FADE, NO_FADE, NO_FADE, 0.],
        };
        for (at, (rows, &weight)) in parsed.probes.iter().zip(&parsed.weights).enumerate() {
            let at = first + at;
            let words = &mut self.irradiance_probes[2 * at..2 * at + 2];
            let words = words.iter_mut().flatten();
            for (word, pair) in words.zip(rows.as_flattened().chunks_exact(2)) {
                *word = halves(pair[0], pair[1]);
            }
            let (word, shift) = (
                &mut self.irradiance_validity[at / 16][at / 4 % 4],
                at % 4 * 8,
            );
            *word = *word & !(0xFF << shift) | u32::from(weight) << shift;
        }
        self.sum_up_irradiance_boxes();
        if index == 0 {
            self.irradiance_volume_off();
        }
        true
    }

    pub(super) fn set_irradiance_box_intensity(&mut self, which: f64, value: f64) -> bool {
        let value = value as f32;
        let set = box_index(which).filter(|&index| self.irradiance_boxes[index].step[3] > 0.);
        let (Some(index), true) = (set, value.is_finite()) else {
            return false;
        };
        self.irradiance_boxes[index].origin[3] = value.max(0.);
        true
    }
}

impl Renderer {
    /// Set, replace or (with an empty string) remove a box of baked probes: `which` is 0, the outer
    /// box; 1 is reserved and returns false. The text: the first probe's position, the spacing, the
    /// counts (each at least 2, 256 probes at most), then 17 numbers a probe, x fastest: four L0/L1
    /// rows for red, green, blue and sky visibility, and its validity, 0 (unusable: filled from its
    /// neighbours) to 1, its weight in the blend. False, and nothing changes, if it is not that.
    ///
    /// The outer box and `set_irradiance_volume` take each other's place. It stays until set again.
    pub fn set_irradiance_box(&mut self, which: f64, data: &str, contact: bool) -> bool {
        self.lighting_uniforms
            .set_irradiance_box(which, data, contact)
    }

    /// Scale a box's red, green and blue, not its sky visibility. False if the box is not set.
    pub fn set_irradiance_box_intensity(&mut self, which: f64, value: f64) -> bool {
        self.lighting_uniforms
            .set_irradiance_box_intensity(which, value)
    }
}
