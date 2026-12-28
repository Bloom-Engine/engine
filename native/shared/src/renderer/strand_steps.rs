//! How many samples the longest strand of a head takes in the strand light map.
//!
//! A close head takes one every `set_strand_light` pixels. A small one would take a handful, and
//! `set_strand_light_steps` says how few it may take. Below the default of 24 the number is one of
//! `LEVELS`: every sample moves along its strand when it changes, so following the camera
//! row by row would make the light crawl over the hair. A level is left for a lower one only
//! when the head has become clearly smaller, so a figure near a boundary does not flip back and
//! forth. Each level still has a sample every `set_strand_light` pixels or closer (while the
//! lowest number is not above it), so a change between two of them is as small as the error that
//! spacing was chosen for.

use super::skin_lod::PoseKey;
use super::strand_light::{MAX_STEPS, MIN_STEPS};
use std::collections::HashMap;

const DEFAULT: u32 = MIN_STEPS as u32;
/// Rows a small head can have: each a third to a half more than the one before.
const LEVELS: [u32; 8] = [2, 3, 4, 6, 8, 12, 16, DEFAULT];
/// A lower level is taken when it would do for a head this much larger. Under 4/3, the closest
/// two levels are, so every level is reached.
const ROOM: f32 = 1.25;
/// Frames a figure that is not lit is remembered.
const KEPT: u64 = 300;

/// 2 to 24; what is not a count is the default.
pub(super) fn sane_floor(steps: f32) -> u32 {
    if steps.is_finite() && steps > 0.0 {
        (steps.round() as u32).clamp(LEVELS[0], DEFAULT)
    } else {
        DEFAULT
    }
}

/// The lowest level that has `wanted` rows; the default where none has.
fn level(wanted: f32, floor: u32) -> u32 {
    LEVELS
        .into_iter()
        .map(|level| level.max(floor))
        .find(|&level| level as f32 >= wanted)
        .unwrap_or(DEFAULT)
}

/// Rows for a strand that asks for `wanted` and had `before`.
fn choose(wanted: f32, floor: u32, before: Option<u32>) -> u32 {
    if floor == DEFAULT || wanted > MIN_STEPS {
        return wanted.clamp(MIN_STEPS, MAX_STEPS).ceil() as u32;
    }
    let enough = level(wanted, floor);
    match before.map(|before| before.clamp(floor, DEFAULT)) {
        Some(before) if before > enough => before.min(level(wanted * ROOM, floor)),
        _ => enough,
    }
}

/// One hair draw of this frame.
pub(super) struct Figure {
    /// Where its pose is in the joint buffer, as bits.
    pub joint_offset: u32,
    pub handle: u64,
    pub mesh: usize,
    /// The view of a split screen.
    pub view: u32,
}

/// Who a hair is on: the animation handle its pose came with, or else its place in the order the
/// poses were staged, or else where its pose is in the joint buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Who {
    /// The handle, and how many poses this frame had it before.
    Animation(u64, u32),
    Slot(usize),
    Place(u32),
}

pub(super) struct Levels {
    floor: u32,
    /// Whose this frame's staged poses are, by their place in the joint buffer.
    poses: HashMap<u32, Who>,
    /// Poses each handle has had this frame.
    count: HashMap<u64, u32>,
    /// The rows a figure's hair had, and the frame that was in.
    before: HashMap<(Who, u64, usize, u32), (u32, u64)>,
}

impl Default for Levels {
    fn default() -> Self {
        Self::new(DEFAULT)
    }
}

impl Levels {
    pub(super) fn new(floor: u32) -> Self {
        Self {
            floor,
            poses: HashMap::new(),
            count: HashMap::new(),
            before: HashMap::new(),
        }
    }

    /// The same number again changes nothing, so a game may set it every frame.
    pub(super) fn set_floor(&mut self, floor: u32) {
        if floor != self.floor {
            *self = Self::new(floor);
        }
    }

    pub(super) fn begin_frame(&mut self) {
        self.poses.clear();
        self.count.clear();
    }

    /// A pose was packed at `offset` in the joint buffer (as bits), staged as `key`.
    pub(super) fn note_pose(&mut self, offset: u32, key: Option<PoseKey>) {
        if self.floor == DEFAULT {
            return;
        }
        let who = match key {
            Some(PoseKey::Animation(key)) => {
                let nth = self.count.entry(key).or_default();
                *nth += 1;
                Who::Animation(key, *nth - 1)
            }
            Some(PoseKey::Slot(slot)) => Who::Slot(slot),
            Some(PoseKey::Unstaged) | None => return,
        };
        self.poses.insert(offset, who);
    }

    /// Rows for the figure's longest strand, which asks for `wanted`, in this frame.
    pub(super) fn steps(&mut self, figure: Figure, wanted: f32, frame: u64) -> u32 {
        if self.floor == DEFAULT {
            return choose(wanted, DEFAULT, None);
        }
        let who = self
            .poses
            .get(&figure.joint_offset)
            .copied()
            .unwrap_or(Who::Place(figure.joint_offset));
        let key = (who, figure.handle, figure.mesh, figure.view);
        let before = self.before.get(&key).map(|&(rows, _)| rows);
        if before.is_none() {
            // Someone new: a time to forget who has gone.
            self.before
                .retain(|_, &mut (_, seen)| frame.wrapping_sub(seen) <= KEPT);
        }
        let rows = choose(wanted, self.floor, before);
        self.before.insert(key, (rows, frame));
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_a_sample_every_few_pixels_and_never_under_24() {
        // 0.19 m of strand at 6,500 pixels a metre, one sample every 4 pixels, then every 2.
        assert_eq!(choose(0.192 * 6500.0 / 4.0, DEFAULT, None), 312);
        assert_eq!(choose(0.192 * 6500.0 / 2.0, DEFAULT, None), 624);
        assert_eq!(choose(0.192 * 100.0 / 4.0, DEFAULT, None), 24);
        assert_eq!(choose(0.192 * 1e6 / 4.0, DEFAULT, None), 1024);
        // What it had before does not matter.
        assert_eq!(choose(3.0, DEFAULT, Some(100)), 24);
        assert_eq!(choose(24.5, DEFAULT, Some(24)), 25);
    }

    #[test]
    fn a_lower_floor_changes_small_heads_only() {
        for wanted in [24.5, 30.0, 311.2, 5000.0] {
            assert_eq!(choose(wanted, 4, None), choose(wanted, DEFAULT, None));
        }
        assert_eq!(choose(24.0, 4, None), 24);
        assert_eq!(choose(12.1, 4, None), 16);
        assert_eq!(choose(12.0, 4, None), 12);
        assert_eq!(choose(1.0, 4, None), 4);
        // A floor between two levels is a level itself.
        assert_eq!(choose(1.0, 5, None), 5);
        assert_eq!(choose(5.5, 5, None), 6);
    }

    #[test]
    fn a_head_never_has_fewer_rows_than_it_asks_for() {
        for floor in 2..=24 {
            for before in [None, Some(2), Some(6), Some(24), Some(500)] {
                for tenth in 1..400 {
                    let wanted = tenth as f32 * 0.1;
                    let rows = choose(wanted, floor, before);
                    assert!(rows as f32 >= wanted && rows >= floor, "{wanted} {rows}");
                }
            }
        }
    }

    /// Rows over a head that asks for each of `wanted` in turn, and how often they changed.
    fn walk(floor: u32, wanted: impl Iterator<Item = f32>) -> (Vec<u32>, usize) {
        let mut rows: Vec<u32> = Vec::new();
        for wanted in wanted {
            rows.push(choose(wanted, floor, rows.last().copied()));
        }
        let changes = rows.windows(2).filter(|pair| pair[0] != pair[1]).count();
        (rows, changes)
    }

    #[test]
    fn a_head_at_a_boundary_keeps_its_rows() {
        for boundary in [4.0f32, 6.0, 8.0, 12.0, 16.0, 24.0] {
            // Up to a tenth either way, for a hundred frames.
            let sway = (0..100).map(|i| boundary * (1.0 + 0.1 * (i as f32 * 0.9).sin()));
            let (rows, changes) = walk(3, sway.map(|wanted| wanted.min(24.0)));
            assert!(changes <= 1, "{boundary}: {rows:?}");
        }
    }

    #[test]
    fn a_head_that_goes_away_and_comes_back_takes_each_level_once() {
        let away = (0..=1000).map(|i| 24.0 / (1.0 + i as f32 * 0.02));
        let (rows, changes) = walk(4, away.clone());
        assert_eq!((rows[0], rows[1000], changes), (24, 4, 5), "24 16 12 8 6 4");
        let back: Vec<f32> = away.collect();
        let (rows, changes) = walk(4, back.into_iter().rev());
        assert_eq!((rows[0], rows[1000], changes), (4, 24, 5));
    }

    #[test]
    fn a_floor_that_is_none_is_the_default() {
        assert_eq!([0.0, -3.0, f32::NAN].map(sane_floor), [24; 3]);
        assert_eq!([1.0, 5.6, 24.0, 90.0].map(sane_floor), [2, 6, 24, 24]);
    }

    #[test]
    fn a_figure_keeps_its_rows_when_its_place_among_the_poses_changes() {
        let hair = |joint_offset| Figure {
            joint_offset,
            handle: 1,
            mesh: 0,
            view: 0,
        };
        let mut levels = Levels::new(4);
        levels.note_pose(0, Some(PoseKey::Animation(70)));
        levels.note_pose(64, Some(PoseKey::Animation(71)));
        assert_eq!(levels.steps(hair(0), 11.0, 1), 12);
        assert_eq!(levels.steps(hair(64), 5.0, 1), 6);
        // The other is drawn first now. 7.0 is under 8 but not clearly.
        levels.begin_frame();
        levels.note_pose(0, Some(PoseKey::Animation(71)));
        levels.note_pose(64, Some(PoseKey::Animation(70)));
        assert_eq!(levels.steps(hair(64), 7.0, 2), 12);
        assert_eq!(levels.steps(hair(0), 5.0, 2), 6);
        levels.set_floor(4);
        assert_eq!(levels.steps(hair(64), 7.0, 2), 12);
        // Long out of sight, it is new.
        levels.begin_frame();
        levels.note_pose(0, Some(PoseKey::Animation(72)));
        levels.steps(hair(0), 5.0, 3 + KEPT);
        levels.begin_frame();
        levels.note_pose(0, Some(PoseKey::Animation(70)));
        assert_eq!(levels.steps(hair(0), 7.0, 4 + KEPT), 8);
    }

    #[test]
    fn a_pose_without_a_handle_is_known_by_its_slot() {
        let hair = |joint_offset| Figure {
            joint_offset,
            handle: 1,
            mesh: 0,
            view: 0,
        };
        let mut levels = Levels::new(4);
        levels.note_pose(64, Some(PoseKey::Slot(1)));
        levels.note_pose(128, Some(PoseKey::Slot(2)));
        assert_eq!(levels.steps(hair(64), 5.0, 1), 6);
        assert_eq!(levels.steps(hair(128), 11.0, 1), 12);
        // A figure before them has more joints now, so the second is where the third was.
        levels.begin_frame();
        levels.note_pose(128, Some(PoseKey::Slot(1)));
        assert_eq!(levels.steps(hair(128), 7.0, 2), 8);
    }
}
