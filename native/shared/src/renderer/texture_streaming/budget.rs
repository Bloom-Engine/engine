//! The arithmetic of the game's texture budget (`setTextureBudget`): what of it the streamed
//! textures may take, once the textures that can't stream have theirs. Numbers only; memory.rs
//! beside it counts the textures.

const MIB: u64 = 1 << 20;
/// Kept free: a texture's old and new levels are both in memory while one replaces the other, and as
/// many bytes as this may be on their way (`READ_BYTES_IN_FLIGHT`, and the one while covered).
const HEADROOM: u64 = 32 * MIB;
const COVERED_HEADROOM: u64 = 64 * MIB;
/// Up to this budget a texture's always-resident levels are 128 texels a side, not 256: a quarter
/// of the memory, which for a few thousand textures is much of such a budget.
const SMALL_BUDGET: u64 = 768 * MIB;
const SMALL_FLOOR_DIM: u32 = 128;
/// Frames between two counts of the textures that can't stream, when none was made or unloaded.
pub(super) const COUNT_EVERY: u32 = 30;
/// Counts the bytes without a name are the lowest of (`Lowest`): 120 frames.
const LOWEST_OF: usize = 4;

/// What the game said (`setTextureBudget`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum Budget {
    /// Nothing: `setTextureStreaming` alone counts, as before there was a budget.
    #[default]
    Unsaid,
    /// It had a budget and took it away.
    Lifted,
    Bytes(u64),
}

impl Budget {
    /// `megabytes` as the game gives it, 0 for none; `None` for what is not a budget.
    pub(super) fn from_megabytes(megabytes: f64, before: Self) -> Option<Self> {
        if !(megabytes >= 0.0) {
            return None;
        }
        let bytes = (megabytes * MIB as f64) as u64; // (`as` stops at u64::MAX)
        Some(match (bytes, before) {
            (0, Self::Unsaid) => Self::Unsaid,
            (0, _) => Self::Lifted,
            _ => Self::Bytes(bytes),
        })
    }

    pub(super) fn bytes(self) -> Option<u64> {
        match self {
            Self::Bytes(bytes) => Some(bytes),
            Self::Unsaid | Self::Lifted => None,
        }
    }

    /// The larger side of the levels a texture loaded now always keeps, `usual` without a budget.
    pub(super) fn floor_dim(self, usual: u32) -> u32 {
        match self {
            Self::Bytes(bytes) if bytes <= SMALL_BUDGET => SMALL_FLOOR_DIM.min(usual),
            _ => usual,
        }
    }

    /// Bytes the streamed textures may take: `share` with a budget, never more than what
    /// `setTextureStreaming` gave them (`asked`). Without either, `default` (streaming the
    /// environment turned on), or no limit when a budget was lifted.
    pub(super) fn limit(self, share: u64, asked: Option<u64>, default: u64) -> u64 {
        match (self, asked) {
            (Self::Bytes(_), Some(asked)) => share.min(asked),
            (Self::Bytes(_), None) => share,
            (_, Some(asked)) => asked,
            (Self::Lifted, None) => u64::MAX,
            (Self::Unsaid, None) => default,
        }
    }
}

/// What of `budget` is left to stream in when `fixed` bytes can't: never less than `floors`, the
/// levels that always stay.
pub(super) fn share(budget: u64, fixed: u64, floors: u64, covered: bool) -> u64 {
    let headroom = if covered { COVERED_HEADROOM } else { HEADROOM };
    budget
        .saturating_sub(fixed)
        .saturating_sub(headroom)
        .max(floors)
}

/// Bytes by which `budget` can't be met, with every streamed texture at its small levels.
pub(super) fn over(budget: u64, fixed: u64, floors: u64) -> u64 {
    fixed.saturating_add(floors).saturating_sub(budget)
}

/// The lowest of the last counts. The bytes the backend counts and the engine has no name for hold,
/// for a few frames, the levels being replaced; taken as they are they would shrink the share and
/// blur the textures at every swap.
#[derive(Debug, Default)]
pub(super) struct Lowest {
    last: [Option<u64>; LOWEST_OF],
    at: usize,
}

impl Lowest {
    pub(super) fn note(&mut self, bytes: u64) {
        self.last[self.at] = Some(bytes);
        self.at = (self.at + 1) % LOWEST_OF;
    }

    /// 0 before the first count.
    pub(super) fn get(&self) -> u64 {
        self.last.iter().flatten().copied().min().unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_can_not_stream_comes_off_the_share() {
        assert_eq!(share(1024 * MIB, 0, 0, false), 992 * MIB);
        assert_eq!(share(1024 * MIB, 600 * MIB, 10 * MIB, false), 392 * MIB);
        assert_eq!(share(1024 * MIB, 600 * MIB, 10 * MIB, true), 360 * MIB);
        assert_eq!(over(1024 * MIB, 600 * MIB, 10 * MIB), 0);
    }

    #[test]
    fn a_budget_that_can_not_be_met_leaves_the_floors() {
        assert_eq!(share(512 * MIB, 500 * MIB, 40 * MIB, false), 40 * MIB);
        assert_eq!(over(512 * MIB, 500 * MIB, 40 * MIB), 28 * MIB);
        assert_eq!(share(512 * MIB, 900 * MIB, 40 * MIB, true), 40 * MIB);
        assert_eq!(over(512 * MIB, 900 * MIB, 40 * MIB), 428 * MIB);
        assert_eq!(over(1, u64::MAX, 40), u64::MAX - 1);
    }

    #[test]
    fn without_a_budget_the_limit_is_what_it_was() {
        let none = Budget::from_megabytes(0.0, Budget::Unsaid).unwrap();
        assert_eq!(none, Budget::Unsaid);
        assert_eq!(none.limit(7, Some(100), 384), 100);
        assert_eq!(none.limit(7, None, 384), 384);
        assert_eq!(none.floor_dim(256), 256);
        assert_eq!(none.bytes(), None);
    }

    #[test]
    fn the_smaller_of_the_two_budgets_counts() {
        let budget = Budget::from_megabytes(2.0, Budget::Unsaid).unwrap();
        assert_eq!(budget, Budget::Bytes(2 * MIB));
        assert_eq!(budget.limit(7, Some(100), 384), 7);
        assert_eq!(budget.limit(700, Some(100), 384), 100);
        assert_eq!(budget.limit(700, None, 384), 700);
        // lifted again: what it made stream has no limit left
        let lifted = Budget::from_megabytes(0.0, budget).unwrap();
        assert_eq!(lifted.limit(7, None, 384), u64::MAX);
        assert_eq!(lifted.limit(7, Some(100), 384), 100);
        assert_eq!(Budget::from_megabytes(0.0, lifted), Some(Budget::Lifted));
    }

    #[test]
    fn what_is_not_a_budget_is_refused() {
        for megabytes in [-1.0, -0.5, f64::NAN, f64::NEG_INFINITY] {
            assert_eq!(Budget::from_megabytes(megabytes, Budget::Unsaid), None);
        }
        let most = Budget::from_megabytes(f64::INFINITY, Budget::Unsaid);
        assert_eq!(most, Some(Budget::Bytes(u64::MAX)));
    }

    #[test]
    fn a_small_budget_keeps_smaller_floors() {
        let of = |mb: f64| Budget::from_megabytes(mb, Budget::Unsaid).unwrap();
        assert_eq!(of(768.0).floor_dim(256), 128);
        assert_eq!(of(769.0).floor_dim(256), 256);
        assert_eq!(Budget::Lifted.floor_dim(256), 256);
    }

    #[test]
    fn a_swap_does_not_raise_the_unnamed_bytes_and_a_real_rise_does() {
        let mut other = Lowest::default();
        assert_eq!(other.get(), 0);
        other.note(100);
        assert_eq!(other.get(), 100, "the first count is taken as it is");
        for bytes in [164, 100, 130, 164] {
            other.note(bytes);
            assert_eq!(other.get(), 100);
        }
        other.note(90);
        assert_eq!(other.get(), 90, "less is taken at once");
        (0..LOWEST_OF).for_each(|_| other.note(300));
        assert_eq!(other.get(), 300, "and more once it stays");
    }
}
