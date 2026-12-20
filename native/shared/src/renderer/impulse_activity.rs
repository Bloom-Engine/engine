//! Where the impulse field is still moving, on the CPU: 2 m cells of world XZ stamped with the
//! time until which a body or a splat there can still move what the field bends (its spring
//! settling, its memory fading). A bent shadow caster away from all of them holds still, so it
//! can stay in the cached static shadows instead of being redrawn every frame.
use std::collections::HashMap;

const CELL: f32 = 2.0;
/// A stamp larger than this many cells a side is clipped to its middle (a huge splat).
const MAX_CELLS: i32 = 64;

#[derive(Default)]
pub struct Activity {
    cells: HashMap<(i32, i32), f64>,
    now: f64,
    pruned: f64,
}

fn cells(min: [f32; 2], max: [f32; 2]) -> impl Iterator<Item = (i32, i32)> {
    let lo = min.map(|v| (v / CELL).floor() as i32);
    let hi = max.map(|v| (v / CELL).floor() as i32);
    let hi = [0, 1].map(|i| hi[i].min(lo[i] + MAX_CELLS));
    (lo[0]..=hi[0]).flat_map(move |x| (lo[1]..=hi[1]).map(move |z| (x, z)))
}

impl Activity {
    pub(super) fn tick(&mut self, dt: f32) {
        self.now += f64::from(dt);
        if self.now - self.pruned > 2.0 {
            let now = self.now;
            self.cells.retain(|_, until| *until > now);
            self.pruned = now;
        }
    }

    /// The field over `min..max` (world XZ) may move for `seconds` from now.
    pub(super) fn stamp(&mut self, min: [f32; 2], max: [f32; 2], seconds: f32) {
        if !(min[0].is_finite() && min[1].is_finite() && max[0].is_finite() && max[1].is_finite()) {
            return;
        }
        let until = self.now + f64::from(seconds);
        for cell in cells(min, max) {
            let slot = self.cells.entry(cell).or_insert(until);
            *slot = slot.max(until);
        }
    }

    /// Whether the field over `min..max` may still be moving.
    pub fn active(&self, min: [f32; 2], max: [f32; 2]) -> bool {
        cells(min, max).any(|cell| self.cells.get(&cell).is_some_and(|&t| t > self.now))
    }
}

/// Seconds for a spring of `hz` and `damping` to settle to 1% (at most 20).
pub(super) fn settle_seconds(hz: f32, damping: f32) -> f32 {
    let w = std::f32::consts::TAU * hz;
    (4.6 / (damping.max(0.05) * w)).min(20.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stamp_lasts_its_time_where_it_was_made() {
        let mut a = Activity::default();
        a.stamp([-0.5, -0.5], [0.5, 0.5], 1.0);
        assert!(a.active([0.0, 0.0], [0.2, 0.2]));
        assert!(!a.active([10.0, 10.0], [11.0, 11.0]));
        for _ in 0..59 {
            a.tick(1.0 / 60.0);
        }
        assert!(a.active([0.0, 0.0], [0.2, 0.2]));
        a.tick(2.0 / 60.0);
        assert!(!a.active([0.0, 0.0], [0.2, 0.2]));
        assert!((settle_seconds(1.5, 0.5) - 0.976).abs() < 0.01);
    }
}
