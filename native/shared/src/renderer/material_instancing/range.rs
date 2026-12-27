//! A distance range of an instanced draw: only the instances at `near <= d < far` metres from
//! the view's eye are drawn, so two meshes of one buffer (a detailed one near, a simple one
//! beyond) each pay for their own instances.
//!
//! The GPU tests single instances where it culls (`instance_cull.rs`: the main view's opaque and
//! cut-out draws, and their reactive mask). [`runs`] is the CPU's half: which of the buffer's
//! cells can hold such an instance at all. It costs one box distance a cell, on boxes the buffer
//! has anyway, and means a buffer spread over a town does not send all of it through the test for
//! a ring of 8 m. The GPU tests what is left of it.
//!
//! The passes the GPU does not cull for (planar probes, shadow casters, the translucent bucket)
//! draw those cells whole: every instance inside the range, and those outside it that share a cell
//! with the range. There two touching ranges can both draw an instance near the border.

use super::{distance_to_aabb, InstanceBuffer, InstanceDrawInfo, InstanceLod, InstanceTile};

/// Stands for "no far limit".
const NO_FAR: f32 = 1.0e30;
/// Metres a cell's box is taken to be wider at the least: see [`cell_slack`].
const CELL_SLACK: f32 = 0.02;
/// The shadow casters' eye moves in steps of this many metres (see [`InstanceRange::for_shadows`]).
const SHADOW_EYE_STEP: f32 = 4.0;
/// Instances outside every kept cell that are sent through the GPU's test with their neighbours,
/// rather than start another dispatch.
pub(crate) const GPU_GAP: u32 = 1024;

/// Metres a cell's box is taken to be wider, against rounding: the GPU adds the draw's `origin` to
/// the instance, the CPU takes it from the `eye`. Each sum or difference is off by one step of an
/// f32 of its size at most (an `EPSILON` of it), so the allowance grows with the coordinates: four
/// steps of all of them together are more than the few roundings of either side can add up to.
fn cell_slack(eye: [f32; 3], origin: [f32; 3], tile: &InstanceTile) -> f32 {
    let size: f32 = (0..3)
        .map(|a| eye[a].abs() + origin[a].abs() + tile.pmin[a].abs().max(tile.pmax[a].abs()))
        .sum();
    CELL_SLACK + 4.0 * f32::EPSILON * size
}

/// `near <= d < far`. Half open: of two ranges that touch, exactly one has an instance at the
/// border.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct InstanceRange {
    pub(crate) near: f32,
    pub(crate) far: f32,
    /// Measured from here and not from the view's eye.
    pub(crate) eye: Option<[f32; 3]>,
}

impl InstanceRange {
    /// A `near` that is negative or no number is 0; a `far` that is no number, or infinite, is no
    /// limit. With `far` at or under `near` nothing is drawn.
    pub fn new(near: f32, far: f32) -> Self {
        let far = if far.is_nan() { NO_FAR } else { far };
        Self {
            // (`max` takes the other number for a NaN)
            near: near.max(0.0),
            far: far.min(NO_FAR),
            eye: None,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.far <= self.near
    }

    /// The CPU twin of the shader's test.
    #[cfg(test)]
    fn holds(&self, d: f32) -> bool {
        d >= self.near && d < self.far
    }

    /// Whether a cell whose positions lie in this box, moved by `origin` and seen from `eye`, can
    /// hold an instance in the range.
    fn reaches(&self, eye: [f32; 3], origin: [f32; 3], tile: &InstanceTile) -> bool {
        let slack = cell_slack(eye, origin, tile);
        // the instances are drawn moved by the draw's origin; the eye moves the other way
        let eye: [f32; 3] = std::array::from_fn(|k| eye[k] - origin[k]);
        let farthest = (0..3)
            .map(|a| {
                (eye[a] - tile.pmin[a])
                    .abs()
                    .max((tile.pmax[a] - eye[a]).abs())
            })
            .fold(0.0f32, |sum, d| sum + d * d)
            .sqrt();
        distance_to_aabb(eye, tile.pmin, tile.pmax) - slack < self.far
            && farthest + slack >= self.near
    }

    /// The range as the shadow passes take it. A cached cascade is drawn again when its casters
    /// change; with the eye itself in that test it would be every frame the camera moves. So the
    /// eye goes in steps, and the range is wider by the farthest it can be from its step.
    pub(crate) fn for_shadows(self, eye: [f32; 3]) -> Self {
        if self.is_empty() {
            return self;
        }
        let off = SHADOW_EYE_STEP * 0.5 * 3f32.sqrt();
        Self {
            near: (self.near - off).max(0.0),
            far: (self.far + off).min(NO_FAR),
            eye: Some(eye.map(|v| (v / SHADOW_EYE_STEP).round() * SHADOW_EYE_STEP)),
        }
    }
}

/// A view's planes, and the bounds of the mesh the instances are of.
pub(crate) type Frustum<'a> = (&'a [[f32; 4]; 6], ([f32; 3], [f32; 3]));

/// What [`runs`] reads of an instance buffer.
pub(crate) struct Cells<'a> {
    count: u32,
    tiles: &'a [InstanceTile],
    extent: Option<&'a InstanceTile>,
    lod: Option<InstanceLod>,
}

impl<'a> From<&'a InstanceBuffer> for Cells<'a> {
    fn from(buffer: &'a InstanceBuffer) -> Self {
        Self {
            count: buffer.count,
            tiles: &buffer.tiles,
            extent: buffer.extent.as_ref(),
            lod: buffer.lod,
        }
    }
}

/// The parts of `buffer` that a ranged draw has to look at, in order and apart: the cells that
/// reach into its range and, with `frustum` (planes and the mesh's bounds), into the view; of
/// each the leading instances that `keep` and, with `lod_eye`, the distance thinning leave.
/// Parts up to `gap` instances apart become one. A buffer whose contents the CPU does not know
/// (a dynamic one) is one part. Empty for a draw without a range.
pub(crate) fn runs(
    buffer: &Cells<'_>,
    info: &InstanceDrawInfo,
    view_eye: [f32; 3],
    frustum: Option<Frustum<'_>>,
    lod_eye: Option<[f32; 3]>,
    gap: u32,
) -> Vec<std::ops::Range<u32>> {
    let mut runs: Vec<std::ops::Range<u32>> = Vec::new();
    let count = info.count.min(buffer.count);
    let Some(range) = info.range.filter(|r| !r.is_empty() && count > 0) else {
        return runs;
    };
    let cells = if buffer.tiles.is_empty() {
        buffer.extent.map_or(&[][..], std::slice::from_ref)
    } else {
        buffer.tiles
    };
    if cells.is_empty() {
        runs.push(0..count);
        return runs;
    }
    let eye = range.eye.unwrap_or(view_eye);
    let frustum = frustum.filter(|(_, (lmin, lmax))| lmin[0] <= lmax[0]);
    let local = |eye: [f32; 3]| std::array::from_fn(|k| eye[k] - info.origin[k]);
    let lod = buffer.lod.zip(lod_eye.map(local));
    // `keep` is a share of a cell's leading instances: a buffer without cells is drawn whole
    let keep = if buffer.tiles.is_empty() {
        1.0
    } else {
        info.keep
    };
    // (what is left out inside a cell must not come back as a gap)
    let gap = if keep < 1.0 || lod.is_some() { 0 } else { gap };
    for tile in cells {
        if !range.reaches(eye, info.origin, tile) {
            continue;
        }
        if let Some((planes, (lmin, lmax))) = frustum {
            let (bmin, bmax) = tile.placed_bounds(lmin, lmax, Some(info));
            if crate::scene::aabb_outside_frustum(planes, bmin, bmax) {
                continue;
            }
        }
        let mut n = tile.count;
        if keep < 1.0 {
            n = n.min((tile.count as f32 * keep).ceil() as u32);
        }
        if let Some((lod, eye)) = lod {
            let nearest = distance_to_aabb(eye, tile.pmin, tile.pmax);
            n = n.min(lod.prefix(tile.count, nearest, tile.lod_floor));
        }
        let (first, end) = (tile.first.min(count), (tile.first + n).min(count));
        if first == end {
            continue;
        }
        match runs.last_mut() {
            Some(last) if first <= last.end + gap => last.end = end,
            _ => runs.push(first..end),
        }
    }
    runs
}

impl super::MaterialSystem {
    /// [`runs`] of a ranged draw for a pass that draws them as they are. `None`: no range.
    pub(crate) fn range_runs(
        &self,
        info: Option<&InstanceDrawInfo>,
        eye: [f32; 3],
        frustum: Option<Frustum<'_>>,
        lod_eye: Option<[f32; 3]>,
    ) -> Option<Vec<std::ops::Range<u32>>> {
        let info = info.filter(|info| info.range.is_some())?;
        let buffer = self
            .instance_buffers
            .get((info.buffer_handle as usize).wrapping_sub(1))
            .and_then(|slot| slot.as_ref());
        Some(buffer.map_or_else(Vec::new, |b| {
            runs(&b.into(), info, eye, frustum, lod_eye, 0)
        }))
    }
}

#[cfg(test)]
mod tests;
