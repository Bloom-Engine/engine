//! What a shortage of memory takes off the share of the streamed textures (`setTextureBudget`), and
//! how it comes back. Numbers and seconds only; memory.rs beside it applies it, and
//! app_services/memory_warning.rs says where the word comes from.
//!
//! Down at once, back slowly: the share stays down for `HOLD` seconds after the pressure ends and then
//! comes back a tenth every `STEP`. What the textures gave back can be what ended the pressure, and
//! then their return brings it on again. So a pressure that comes back soon after the share rose
//! holds it twice as long as the one before, up to `LONGEST_HOLD`.

use crate::app_services::memory_warning::MemoryPressure;

const HOLD: f64 = 10.0;
const LONGEST_HOLD: f64 = 160.0;
const STEP: f64 = 5.0;
const STEP_PERCENT: u32 = 10;
/// Seconds after a rise within which a new pressure counts as the rise's doing.
const SOON: f64 = 120.0;

/// The share's percent under a pressure.
fn percent_under(pressure: MemoryPressure) -> u32 {
    match pressure {
        MemoryPressure::Normal => 100,
        MemoryPressure::Warning => 75,
        MemoryPressure::Critical => 50,
    }
}

#[derive(Debug)]
pub(super) struct Pressure {
    /// Of the share, now.
    percent: u32,
    /// When it may next rise.
    next: f64,
    /// Seconds it stays down once the pressure is over.
    hold: f64,
    rose: Option<f64>,
}

impl Default for Pressure {
    fn default() -> Self {
        Self {
            percent: 100,
            next: 0.0,
            hold: HOLD,
            rose: None,
        }
    }
}

impl Pressure {
    /// The pressure is `pressure` at `now`, in seconds. True when that lowers the share.
    pub(super) fn note(&mut self, pressure: MemoryPressure, now: f64) -> bool {
        let most = percent_under(pressure);
        if self.percent > most {
            let again = self.rose.is_some_and(|rose| now - rose < SOON);
            // (a warning that turns critical before anything rose is the same pressure)
            if again {
                self.hold = (2.0 * self.hold).min(LONGEST_HOLD);
            } else if self.percent == 100 {
                self.hold = HOLD;
            }
            self.rose = None;
            self.percent = most;
            self.next = now + self.hold;
            return true;
        }
        if self.percent == most {
            if pressure != MemoryPressure::Normal {
                self.next = now + self.hold;
            }
        } else if now >= self.next {
            self.percent = (self.percent + STEP_PERCENT).min(most);
            self.next = now + STEP;
            self.rose = Some(now);
        }
        false
    }

    /// Whether anything is taken off now.
    pub(super) fn on(&self) -> bool {
        self.percent < 100
    }

    pub(super) fn percent(&self) -> u32 {
        self.percent
    }

    /// What is left of `share`, never less than `floors`, the levels that always stay.
    pub(super) fn of(&self, share: u64, floors: u64) -> u64 {
        if !self.on() {
            return share;
        }
        let left = (u128::from(share) * u128::from(self.percent) / 100) as u64;
        left.max(floors.min(share))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use MemoryPressure::{Critical, Normal, Warning};

    /// Half a second a look: the percent after each of `seconds`.
    fn pass(p: &mut Pressure, from: f64, seconds: u32, pressure: MemoryPressure) -> Vec<u32> {
        let look = |half: u32| {
            p.note(pressure, from + f64::from(half) * 0.5);
            p.percent()
        };
        (0..2 * seconds).map(look).collect()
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
        assert!(p.note(Warning, 1.0));
        assert_eq!((p.percent(), p.of(1000, 10)), (75, 750));
        assert!(!p.note(Warning, 1.5), "said once");
        assert!(p.note(Critical, 2.0));
        assert_eq!((p.of(1000, 10), p.of(1000, 800)), (500, 800));
        assert_eq!(p.of(1000, 2000), 1000, "nor more than the share");
        assert_eq!(p.of(u64::MAX, 0), u64::MAX / 2);
    }

    #[test]
    fn a_notice_holds_ten_seconds_and_is_gone_in_thirty() {
        let mut p = Pressure::default();
        p.note(Critical, 100.0);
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
            p.note(pressure, look as f64 * 0.5);
            assert_eq!(p.percent(), 50);
        }
        for look in 1200..2400 {
            let pressure = if look % 16 == 0 { Critical } else { Normal };
            p.note(pressure, look as f64 * 0.5);
            assert_eq!(p.percent(), 50);
        }
    }

    #[test]
    fn a_pressure_the_textures_bring_on_themselves_comes_ever_less_often() {
        // critical whenever they have more than 80 percent
        let mut p = Pressure::default();
        p.note(Critical, 0.0);
        let mut falls = vec![0.0];
        for look in 1..4000 {
            let now = look as f64 * 0.5;
            let pressure = if p.percent() > 80 { Critical } else { Normal };
            if p.note(pressure, now) {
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
        p.note(Critical, 0.0);
        pass(&mut p, 0.0, 20, Normal);
        p.note(Critical, 20.0);
        assert_eq!(p.hold, 2.0 * HOLD);
        pass(&mut p, 20.0, 60, Normal);
        assert!(!p.on());
        p.note(Warning, 1000.0);
        assert_eq!(p.hold, HOLD);
    }
}
