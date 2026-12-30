//! What a skinned figure looked like last frame, by animation handle: the previous joint palette
//! behind its motion vectors, and the previous morph weights.

use std::collections::HashMap;

type Mat4 = [[f32; 4]; 4];

/// The last values staged under each key, and those of the frame before.
///
/// One figure is often several draws (a body, then its hair), each staging the same pose again:
/// every one of them gets the previous values the first one got.
///
/// A key does not name a figure for certain. Two figures may play one animation handle, and then
/// one frame stages different poses under one key. Nothing says which of last frame's poses
/// belongs to which figure (one may be gone, or the order may differ), so the frame after such a
/// frame pairs nothing under that key, and within a frame only the first pose is ever paired. A
/// draw without a pair has no motion of its own, which is a smaller fault than another figure's.
///
/// What a key alone cannot show: if last frame had one figure and this frame's first pose is the
/// other one's, that pose is paired for this one frame.
pub(super) struct KeyedHistory<T> {
    entries: HashMap<u64, Entry<T>>,
}

struct Entry<T> {
    /// The frame `current` was staged in.
    epoch: u64,
    /// The first values staged in that frame, and those of the frame staged before it.
    current: Vec<T>,
    previous: Vec<T>,
    /// `previous` is what `current`'s figure had one frame earlier.
    paired: bool,
    /// Other values than `current` were staged in the same frame.
    shared: bool,
}

impl<T> Default for KeyedHistory<T> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }
}

impl<T: bytemuck::Pod> KeyedHistory<T> {
    /// Note that `now` was staged under `key` in frame `epoch`. Returns what the same figure had
    /// in the frame before (perhaps of another length), or `None` when that is not known.
    pub(super) fn stage(&mut self, key: u64, epoch: u64, now: &[T]) -> Option<&[T]> {
        use std::collections::hash_map::Entry as Slot;
        let entry = match self.entries.entry(key) {
            Slot::Vacant(slot) => {
                slot.insert(Entry {
                    epoch,
                    current: now.to_vec(),
                    previous: Vec::new(),
                    paired: false,
                    shared: false,
                });
                return None;
            }
            Slot::Occupied(slot) => slot.into_mut(),
        };
        if entry.epoch == epoch {
            if !same(&entry.current, now) {
                entry.shared = true;
                return None;
            }
        } else {
            entry.paired = entry.epoch.wrapping_add(1) == epoch && !entry.shared;
            entry.shared = false;
            entry.epoch = epoch;
            std::mem::swap(&mut entry.current, &mut entry.previous);
            entry.current.clear();
            entry.current.extend_from_slice(now);
        }
        entry.paired.then_some(entry.previous.as_slice())
    }

    pub(super) fn contains(&self, key: u64) -> bool {
        self.entries.contains_key(&key)
    }

    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(super) fn forget(&mut self, key: u64) {
        self.entries.remove(&key);
    }

    /// Forget the keys last staged more than `frames` before `epoch`.
    pub(super) fn forget_older(&mut self, epoch: u64, frames: u64) {
        self.entries
            .retain(|_, entry| epoch.saturating_sub(entry.epoch) <= frames);
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Whether two stagings are one figure's: equal but for rounding, since one draw may place it by
/// position and turn and the next by a whole matrix.
fn same<T: bytemuck::Pod>(a: &[T], b: &[T]) -> bool {
    // A few steps of an f32, so that figures close together far from the origin stay two; near
    // zero, what is left where larger numbers cancelled.
    const STEPS: f32 = 8.0 * f32::EPSILON;
    const NEAR_ZERO: f32 = 1e-5;
    let (a, b): (&[f32], &[f32]) = (bytemuck::cast_slice(a), bytemuck::cast_slice(b));
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(a, b)| (a - b).abs() <= (STEPS * a.abs()).max(NEAR_ZERO))
}

/// A pose scaled, turned about Y and moved to its place in the world.
pub(super) fn place_scaled(
    matrices: &[Mat4],
    scale: f32,
    position: [f32; 3],
    rot_sin: f32,
    rot_cos: f32,
) -> Vec<Mat4> {
    let mut scaled = Vec::with_capacity(matrices.len());
    for matrix in matrices {
        let mut transformed = *matrix;
        for col in 0..4 {
            transformed[col][0] *= scale;
            transformed[col][1] *= scale;
            transformed[col][2] *= scale;
        }
        for col in 0..4 {
            let x = transformed[col][0];
            let z = transformed[col][2];
            transformed[col][0] = rot_cos * x + rot_sin * z;
            transformed[col][2] = -rot_sin * x + rot_cos * z;
        }
        transformed[3][0] += position[0];
        transformed[3][1] += position[1];
        transformed[3][2] += position[2];
        scaled.push(transformed);
    }

    scaled
}

/// A pose placed by one whole model matrix.
pub(super) fn place_transformed(matrices: &[Mat4], model: Mat4) -> Vec<Mat4> {
    let mut placed = Vec::with_capacity(matrices.len());
    for matrix in matrices {
        let mut out = [[0.0f32; 4]; 4];
        for col in 0..4 {
            for row in 0..4 {
                out[col][row] = model[0][row] * matrix[col][0]
                    + model[1][row] * matrix[col][1]
                    + model[2][row] * matrix[col][2]
                    + model[3][row] * matrix[col][3];
            }
        }
        placed.push(out);
    }
    placed
}
