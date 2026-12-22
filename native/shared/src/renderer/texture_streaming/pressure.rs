//! What a shortage of memory takes off the streamed textures (`setTextureBudget`), and how it comes
//! back. Numbers and seconds only; memory.rs beside it applies it, and app_services/memory_warning.rs
//! says where the word comes from.
//!
//! The cut is of what the textures had when the pressure began, or of their share when that is less:
//! part of a share they don't fill would free nothing. A worse pressure, or one that is back before
//! all is over, cuts from the same start, so that no cut is taken of what a cut left.
//!
//! Down at once, back slowly: the cap stays for `HOLD` seconds after the pressure ends and then rises
//! by a tenth of the start every `STEP`; past the start it doubles, until it reaches the share and is
//! gone. What the textures gave back can be what ended the pressure, and then their return brings it
//! on again. So a pressure that comes back soon after the cap rose holds it twice as long as the one
//! before, up to `LONGEST_HOLD`.

use crate::app_services::memory_warning::MemoryPressure;

const HOLD: f64 = 10.0;
const LONGEST_HOLD: f64 = 160.0;
const STEP: f64 = 5.0;
const STEP_PERCENT: u64 = 10;
/// Seconds after a rise within which a new pressure counts as the rise's doing.
const SOON: f64 = 120.0;
/// The start is never taken as less. A pressure that begins while the textures are still loading finds
/// next to nothing in use, and half of that would keep the picture at its small levels until all is
/// over. Textures that have less are no help to a system short of memory.
const LEAST_START: u64 = 128 << 20;

/// The percent of the start a pressure leaves; `None`: all, and no cap.
fn percent_under(pressure: MemoryPressure) -> Option<u64> {
    match pressure {
        MemoryPressure::Normal => None,
        MemoryPressure::Warning => Some(75),
        MemoryPressure::Critical => Some(50),
    }
}

/// The streamed textures' bytes, without a cap.
#[derive(Clone, Copy, Debug)]
pub(super) struct Bytes {
    /// What they may take.
    pub share: u64,
    /// What they have.
    pub used: u64,
}

#[derive(Clone, Copy, Debug)]
struct Cap {
    /// Bytes the textures had when the pressure began.
    start: u64,
    /// Of `start`, or of the share where that is less; over 100 on the way back.
    percent: u64,
}

impl Cap {
    fn of(&self, share: u64) -> u64 {
        let start = u128::from(self.start.min(share));
        let left = start * u128::from(self.percent) / 100;
        left.min(u128::from(share)) as u64
    }
}

#[derive(Debug)]
pub(super) struct Pressure {
    cap: Option<Cap>,
    /// When it may next rise.
    next: f64,
    /// Seconds it stays down once the pressure is over.
    hold: f64,
    rose: Option<f64>,
}

impl Default for Pressure {
    fn default() -> Self {
        Self {
            cap: None,
            next: 0.0,
            hold: HOLD,
            rose: None,
        }
    }
}

impl Pressure {
    /// The pressure is `pressure` at `now`, in seconds. True when that lowers the cap.
    pub(super) fn note(&mut self, pressure: MemoryPressure, now: f64, bytes: Bytes) -> bool {
        let most = percent_under(pressure);
        if let Some(percent) = most {
            if self.cap.is_none_or(|cap| cap.percent > percent) {
                self.lower(percent, now, bytes.used);
                return true;
            }
        }
        let Some(cap) = &mut self.cap else {
            return false;
        };
        if most == Some(cap.percent) {
            self.next = now + self.hold;
        } else if now >= self.next {
            let risen = if cap.percent < 100 {
                (cap.percent + STEP_PERCENT).min(100)
            } else {
                cap.percent.saturating_mul(2)
            };
            cap.percent = risen.min(most.unwrap_or(u64::MAX));
            self.next = now + STEP;
            self.rose = Some(now);
            if cap.percent >= 100 && cap.of(bytes.share) == bytes.share {
                self.cap = None;
            }
        }
        false
    }

    fn lower(&mut self, percent: u64, now: f64, used: u64) {
        let again = self.rose.is_some_and(|rose| now - rose < SOON);
        // (a warning that turns critical before anything rose is the same pressure)
        if again {
            self.hold = (2.0 * self.hold).min(LONGEST_HOLD);
        } else if self.cap.is_none() {
            self.hold = HOLD;
        }
        let start = match self.cap {
            None => used.max(LEAST_START),
            Some(cap) if cap.percent < 100 => cap.start,
            // past the start they may have grown; what is still being read again is no loss
            Some(cap) => cap.start.max(used),
        };
        self.cap = Some(Cap { start, percent });
        self.rose = None;
        self.next = now + self.hold;
    }

    /// Whether there is a cap now.
    pub(super) fn on(&self) -> bool {
        self.cap.is_some()
    }

    /// What is left of `share`, never less than `floors`, the levels that always stay.
    pub(super) fn of(&self, share: u64, floors: u64) -> u64 {
        match self.cap {
            None => share,
            Some(cap) => cap.of(share).max(floors.min(share)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use MemoryPressure::{Critical, Normal, Warning};

    const MB: u64 = 1 << 20;
    /// The share is in use whole: a percent is ten megabytes.
    const FULL: Bytes = Bytes {
        share: 1000 * MB,
        used: 1000 * MB,
    };

    fn mb(share: u64, used: u64) -> Bytes {
        Bytes {
            share: share * MB,
            used: used * MB,
        }
    }

    impl Pressure {
        fn percent(&self) -> u64 {
            self.of(FULL.share, 0) / (10 * MB)
        }

        /// Megabytes left of a share of `share`.
        fn left(&self, share: u64) -> u64 {
            self.of(share * MB, 0) / MB
        }
    }

    /// Half a second a look: the percent after each of `seconds`.
    fn pass(p: &mut Pressure, from: f64, seconds: u32, pressure: MemoryPressure) -> Vec<u64> {
        let look = |half: u32| {
            p.note(pressure, from + f64::from(half) * 0.5, FULL);
            p.percent()
        };
        (0..2 * seconds).map(look).collect()
    }

    /// A calm look a second: the megabytes left of `share` after each, all of it used that may be.
    fn calm(p: &mut Pressure, from: f64, seconds: u32, share: u64) -> Vec<u64> {
        let look = |second: u32| {
            let used = p.left(share);
            p.note(Normal, from + f64::from(second), mb(share, used));
            p.left(share)
        };
        (0..seconds).map(look).collect()
    }

    #[test]
    fn without_pressure_the_share_is_whole() {
        let mut p = Pressure::default();
        assert!(pass(&mut p, 0.0, 600, Normal).iter().all(|&at| at == 100));
        assert!(!p.on());
        assert_eq!(p.of(u64::MAX, 7), u64::MAX);
    }

    #[test]
    fn it_goes_down_at_once_and_never_below_the_floors() {
        let mut p = Pressure::default();
        assert!(p.note(Warning, 1.0, FULL));
        assert_eq!(p.of(1000 * MB, 10 * MB), 750 * MB);
        assert!(!p.note(Warning, 1.5, FULL), "said once");
        assert!(p.note(Critical, 2.0, FULL));
        assert_eq!(p.of(1000 * MB, 10 * MB), 500 * MB);
        assert_eq!(p.of(1000 * MB, 800 * MB), 800 * MB);
        assert_eq!(p.of(100, 200), 100, "nor more than the share");
        let mut most = Pressure::default();
        let all = Bytes {
            share: u64::MAX,
            used: u64::MAX,
        };
        most.note(Critical, 0.0, all);
        assert_eq!(most.of(u64::MAX, 0), u64::MAX / 2);
    }

    #[test]
    fn the_cut_is_of_what_was_in_use_or_of_the_share_when_that_is_less() {
        // far below the share, at it, and above it (a budget just made smaller)
        for (used, warning, critical) in [(400, 300, 200), (2000, 1500, 1000), (3000, 1500, 1000)] {
            let mut p = Pressure::default();
            p.note(Warning, 0.0, mb(2000, used));
            assert_eq!(p.left(2000), warning);
            // what is in use has fallen: the worse pressure cuts from the same start
            p.note(Critical, 1.0, mb(2000, warning));
            assert_eq!(p.left(2000), critical);
            let mut at_once = Pressure::default();
            at_once.note(Critical, 0.0, mb(2000, used));
            assert_eq!(at_once.left(2000), critical);
        }
    }

    #[test]
    fn past_the_start_the_cap_doubles_until_it_is_the_share_and_is_gone() {
        let mut p = Pressure::default();
        p.note(Critical, 0.0, mb(2000, 400));
        let back = calm(&mut p, 0.0, 60, 2000);
        let steps: Vec<u64> = (5..60).step_by(5).map(|second| back[second]).collect();
        assert_eq!(
            steps,
            [200, 240, 280, 320, 360, 400, 800, 1600, 2000, 2000, 2000]
        );
        assert!(!p.on());
        assert_eq!(p.left(5000), 5000, "nothing of it lasts");
        // a share without an end is reached too
        p.note(Critical, 1000.0, mb(2000, 0));
        for second in 0..400 {
            let all = Bytes {
                share: u64::MAX,
                used: 0,
            };
            p.note(Normal, 1000.0 + f64::from(second), all);
        }
        assert!(!p.on());
    }

    #[test]
    fn a_pressure_that_is_back_during_the_return_cuts_from_the_same_start() {
        let mut p = Pressure::default();
        p.note(Warning, 0.0, mb(2000, 400));
        assert_eq!(calm(&mut p, 0.0, 16, 2000)[15], 380);
        assert!(p.note(Warning, 16.0, mb(2000, 380)));
        assert_eq!(p.left(2000), 300);
        // past the start: of what they have grown to, and not of less than the start
        for (used, left) in [(700, 525), (390, 300)] {
            let mut p = Pressure::default();
            p.note(Warning, 0.0, mb(2000, 400));
            assert_eq!(calm(&mut p, 0.0, 26, 2000)[25], 800);
            p.note(Warning, 26.0, mb(2000, used));
            assert_eq!(p.left(2000), left);
        }
        // once it is gone, a new one is of what they have then
        let mut p = Pressure::default();
        p.note(Warning, 0.0, mb(2000, 400));
        calm(&mut p, 0.0, 60, 2000);
        assert!(!p.on());
        p.note(Warning, 60.0, mb(2000, 200));
        assert_eq!(p.left(2000), 150);
    }

    #[test]
    fn a_share_that_changes_meanwhile_counts_as_it_is() {
        let mut p = Pressure::default();
        p.note(Critical, 0.0, mb(1000, 400));
        // more budget is no room; one below the start is what is cut
        assert_eq!(
            [4000, 1000, 400, 300].map(|share| p.left(share)),
            [200, 200, 200, 150]
        );
        // the cap ends at the share there is then
        let back = calm(&mut p, 0.0, 31, 300);
        assert_eq!((back[29], back[30], p.on()), (270, 300, false));
        // and where the share grew on the way, at that one
        let mut p = Pressure::default();
        p.note(Critical, 0.0, mb(400, 400));
        calm(&mut p, 0.0, 26, 400);
        let back = calm(&mut p, 26.0, 20, 1000);
        assert_eq!([back[0], back[4], back[9], back[14]], [360, 400, 800, 1000]);
        assert!(!p.on());
    }

    #[test]
    fn a_pressure_that_begins_while_all_is_loading_leaves_a_picture() {
        let mut p = Pressure::default();
        p.note(Warning, 0.0, mb(1000, 3));
        assert_eq!(p.left(1000), 96);
        p.note(Critical, 1.0, mb(1000, 90));
        assert_eq!(p.left(1000), 64);
        assert_eq!(p.left(40), 20, "a share below that is cut as it is");
    }

    #[test]
    fn a_notice_holds_ten_seconds_and_is_gone_in_thirty() {
        let mut p = Pressure::default();
        p.note(Critical, 100.0, FULL);
        let after = pass(&mut p, 100.0, 40, Normal);
        let at = |second: usize| after[2 * second];
        assert_eq!([at(0), at(9), at(10), at(14)], [50, 50, 60, 60]);
        assert_eq!(
            [at(15), at(20), at(25), at(29), at(30)],
            [70, 80, 90, 90, 100]
        );
    }

    #[test]
    fn it_stays_down_as_long_as_the_pressure_does() {
        let mut p = Pressure::default();
        assert!(pass(&mut p, 0.0, 300, Critical).iter().all(|&at| at == 50));
        // it eases to a warning: up to what a warning leaves, and no further
        let eased = pass(&mut p, 300.0, 300, Warning);
        assert_eq!((eased[0], eased[599]), (50, 75));
        assert!(eased.is_sorted());
        let over = pass(&mut p, 600.0, 60, Normal);
        assert_eq!((over[0], over[18], over[119]), (75, 75, 100));
    }

    #[test]
    fn a_trembling_pressure_does_not_swing_the_share() {
        // critical every other look, then every eight seconds
        let mut p = Pressure::default();
        for look in 0..1200 {
            let pressure = [Critical, Normal][look % 2];
            p.note(pressure, look as f64 * 0.5, FULL);
            assert_eq!(p.percent(), 50);
        }
        for look in 1200..2400 {
            let pressure = if look % 16 == 0 { Critical } else { Normal };
            p.note(pressure, look as f64 * 0.5, FULL);
            assert_eq!(p.percent(), 50);
        }
    }

    #[test]
    fn a_pressure_the_textures_bring_on_themselves_comes_ever_less_often() {
        // critical whenever they have more than 80 percent
        let mut p = Pressure::default();
        p.note(Critical, 0.0, FULL);
        let mut falls = vec![0.0];
        for look in 1..4000 {
            let now = look as f64 * 0.5;
            let pressure = if p.percent() > 80 { Critical } else { Normal };
            if p.note(pressure, now, FULL) {
                falls.push(now);
            }
        }
        let apart: Vec<f64> = falls.windows(2).map(|two| two[1] - two[0]).collect();
        assert!(apart.is_sorted(), "{apart:?}");
        assert!(apart[0] > 20.0 && *apart.last().unwrap() > LONGEST_HOLD);
        assert!(falls.len() < 20, "{falls:?}");
    }

    #[test]
    fn long_after_the_last_one_a_pressure_is_a_first_one_again() {
        let mut p = Pressure::default();
        p.note(Critical, 0.0, FULL);
        pass(&mut p, 0.0, 20, Normal);
        p.note(Critical, 20.0, FULL);
        assert_eq!(p.hold, 2.0 * HOLD);
        pass(&mut p, 20.0, 60, Normal);
        assert!(!p.on());
        p.note(Warning, 1000.0, FULL);
        assert_eq!(p.hold, HOLD);
    }
}
