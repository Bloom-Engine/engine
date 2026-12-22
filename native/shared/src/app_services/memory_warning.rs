//! The system's word that memory is short: read when asked (`system_pressure`), or given by a
//! notification (`NOTICE`). The texture budget goes by it (renderer/texture_streaming/pressure.rs).
//!
//! A notification comes on whichever thread the system picks: UIKit's on the main thread, Android's
//! on the Activity's, while the game draws on its own. So a notice is one atomic number: giving it
//! takes no lock, allocates nothing and touches no texture. The game thread takes it at its next
//! frame.

use super::device_info::device_metric;
use std::sync::atomic::{AtomicU32, Ordering};

#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub enum MemoryPressure {
    #[default]
    Normal,
    Warning,
    Critical,
}

/// The worst that was said since it was last taken.
pub struct Notice(AtomicU32);

/// What the system's notifications say.
pub static NOTICE: Notice = Notice::new();

impl Notice {
    pub const fn new() -> Self {
        Self(AtomicU32::new(0))
    }

    /// From any thread.
    pub fn give(&self, pressure: MemoryPressure) {
        self.0.fetch_max(pressure as u32, Ordering::Relaxed);
    }

    pub fn take(&self) -> MemoryPressure {
        match self.0.swap(0, Ordering::Relaxed) {
            0 => MemoryPressure::Normal,
            1 => MemoryPressure::Warning,
            _ => MemoryPressure::Critical,
        }
    }
}

impl Default for Notice {
    fn default() -> Self {
        Self::new()
    }
}

/// `ComponentCallbacks2.onTrimMemory`'s level. Only those of an app in front count: 10 (running
/// low) and 15 (running critical). From 20 on the app is out of sight, where it draws no frame that
/// could give anything back; it would come back blurred for what is over by then.
pub fn from_trim_memory(level: i32) -> MemoryPressure {
    match level {
        10..=14 => MemoryPressure::Warning,
        15..=19 => MemoryPressure::Critical,
        _ => MemoryPressure::Normal,
    }
}

/// MiB left before the system ends the app below which it is a warning, and critical (estimates,
/// not measured on a device).
const LEFT_WARNING_MB: f64 = 200.0;
const LEFT_CRITICAL_MB: f64 = 100.0;

/// The pressure now, on Apple's systems; elsewhere the system doesn't say.
pub fn system_pressure() -> MemoryPressure {
    judge(
        super::device_info::memory_pressure(),
        device_metric(5),
        crate::device_class::mobile_os(),
    )
}

/// `level`: `kern.memorystatus_vm_pressure_level` (1 normal, 2 warning, 4 critical, 0 unknown).
/// `left`: MiB the process may still take, 0 or less unknown (a simulator has no limit and says 0).
///
/// On a desktop a warning is mostly other programs' doing and the system pages: the game's
/// textures only follow a critical one.
fn judge(level: u32, left: f64, mobile: bool) -> MemoryPressure {
    let system = match level {
        4.. => MemoryPressure::Critical,
        2..=3 if mobile => MemoryPressure::Warning,
        _ => MemoryPressure::Normal,
    };
    let own = if !mobile || !(left > 0.0) || left >= LEFT_WARNING_MB {
        MemoryPressure::Normal
    } else if left >= LEFT_CRITICAL_MB {
        MemoryPressure::Warning
    } else {
        MemoryPressure::Critical
    };
    system.max(own)
}

#[cfg(test)]
mod tests {
    use super::MemoryPressure::{Critical, Normal, Warning};
    use super::*;

    #[test]
    fn a_notice_from_another_thread_is_taken_once_and_the_worst_counts() {
        let notice = Notice::new();
        assert_eq!(notice.take(), Normal);
        std::thread::scope(|threads| {
            for pressure in [Warning, Critical, Warning] {
                let notice = &notice;
                threads.spawn(move || notice.give(pressure));
            }
        });
        assert_eq!(notice.take(), Critical);
        assert_eq!(notice.take(), Normal);
    }

    #[test]
    fn android_levels_count_while_the_app_is_in_front() {
        let of = [0, 5, 10, 15, 20, 40, 60, 80, -1].map(from_trim_memory);
        let front = [Normal, Normal, Warning, Critical];
        assert_eq!(of[..4], front);
        assert!(of[4..].iter().all(|pressure| *pressure == Normal));
    }

    #[test]
    fn a_phone_follows_the_system_and_its_own_limit_a_desktop_only_a_critical_system() {
        for (level, left, phone, desktop) in [
            (1, -1.0, Normal, Normal),
            (0, 0.0, Normal, Normal),
            (1, 500.0, Normal, Normal),
            (1, 150.0, Warning, Normal),
            (1, 50.0, Critical, Normal),
            (2, 500.0, Warning, Normal),
            (2, 50.0, Critical, Normal),
            (4, 500.0, Critical, Critical),
            (1, f64::NAN, Normal, Normal),
        ] {
            assert_eq!(judge(level, left, true), phone, "{level} {left}");
            assert_eq!(judge(level, left, false), desktop, "{level} {left}");
        }
    }
}
