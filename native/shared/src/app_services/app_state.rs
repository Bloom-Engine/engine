//! App lifecycle: `getAppState()`, `getAppStateChanges()`, `getBackgroundSeconds()`.
//!
//! States (the same numbers as UIKit's `UIApplicationState`):
//!   0 active and in front,
//!   1 inactive (iOS/tvOS: a call, Notification Centre or the app switcher over it;
//!     macOS: another app is in front),
//!   2 in the background (iOS/tvOS: not on screen; macOS: hidden or minimized).
//!
//! The platform writes the state from its notifications (main thread); the game
//! reads it once a frame. The change counter goes up on every change, so a game
//! that polls can never miss a quick background-and-back.
//!
//! The frame gate ([`frame_gate_enter`] / [`frame_gate_leave`] /
//! [`wait_until_out_of_frame`]) keeps an iOS/tvOS game thread from submitting
//! GPU work while the app is in the background: iOS refuses, and may kill,
//! apps that do.
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub const ACTIVE: u32 = 0;
pub const INACTIVE: u32 = 1;
pub const BACKGROUND: u32 = 2;

static STATE: AtomicU32 = AtomicU32::new(ACTIVE);
static CHANGES: AtomicU32 = AtomicU32::new(0);
/// Clock seconds (f64 bits) when the current background period began; 0 = not in the background.
static BG_SINCE: AtomicU64 = AtomicU64::new(0);
/// Length of the last finished background period, seconds (f64 bits).
static LAST_BG: AtomicU64 = AtomicU64::new(0);

/// Seconds on a clock that keeps running while the device sleeps (a locked
/// phone), so a 10-minute absence reads as 10 minutes.
pub fn clock_seconds() -> f64 {
    #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
    {
        // Darwin's CLOCK_MONOTONIC counts sleep (mach_continuous_time);
        // Linux needs CLOCK_BOOTTIME for that.
        #[cfg(target_vendor = "apple")]
        let id = libc::CLOCK_MONOTONIC;
        #[cfg(not(target_vendor = "apple"))]
        let id = libc::CLOCK_BOOTTIME;
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        if unsafe { libc::clock_gettime(id, &mut ts) } == 0 {
            return ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9 + 1.0;
        }
    }
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(1.0)
}

/// The state at start-up, without counting it as a change.
pub fn init_app_state(state: u32) {
    let s = state.min(BACKGROUND);
    STATE.store(s, Ordering::SeqCst);
    if s == BACKGROUND {
        BG_SINCE.store(clock_seconds().to_bits(), Ordering::SeqCst);
    }
}

/// A platform notification: the app is now in `state`. Counts a change only
/// when the state really changes.
pub fn set_app_state(state: u32) {
    set_app_state_at(state, clock_seconds());
}

fn set_app_state_at(state: u32, now: f64) {
    let s = state.min(BACKGROUND);
    let old = STATE.swap(s, Ordering::SeqCst);
    if old == s {
        return;
    }
    if s == BACKGROUND {
        BG_SINCE.store(now.to_bits(), Ordering::SeqCst);
    } else if old == BACKGROUND {
        let since = f64::from_bits(BG_SINCE.swap(0, Ordering::SeqCst));
        let len = if since > 0.0 {
            (now - since).max(0.0)
        } else {
            0.0
        };
        LAST_BG.store(len.to_bits(), Ordering::SeqCst);
    }
    CHANGES.fetch_add(1, Ordering::SeqCst);
}

pub fn app_state() -> u32 {
    STATE.load(Ordering::SeqCst)
}

pub fn app_state_changes() -> u32 {
    CHANGES.load(Ordering::SeqCst)
}

/// How long the last background period lasted; while still in the background
/// (where the game runs at all, as on macOS), how long so far. 0 before any.
pub fn background_seconds() -> f64 {
    background_seconds_at(clock_seconds())
}

fn background_seconds_at(now: f64) -> f64 {
    let since = f64::from_bits(BG_SINCE.load(Ordering::SeqCst));
    if STATE.load(Ordering::SeqCst) == BACKGROUND && since > 0.0 {
        return (now - since).max(0.0);
    }
    f64::from_bits(LAST_BG.load(Ordering::SeqCst))
}

// ---- frame gate (iOS / tvOS game thread) ------------------------------------

static IN_FRAME: AtomicBool = AtomicBool::new(false);
static PARKED: AtomicBool = AtomicBool::new(false);
static PARK_COUNT: AtomicU32 = AtomicU32::new(0);

fn on_main_thread() -> bool {
    #[cfg(target_vendor = "apple")]
    {
        unsafe { libc::pthread_main_np() != 0 }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        false
    }
}

/// Game thread, at the start of `bloom_begin_drawing`. While the app is in the
/// background this blocks: it calls `finish_gpu` (wait for the work already
/// submitted), then sleeps until the app comes back. A game loop on the main
/// thread is never blocked (it must keep receiving the notifications).
pub fn frame_gate_enter(mut finish_gpu: impl FnMut()) {
    if on_main_thread() {
        return;
    }
    loop {
        // Dekker-style with wait_until_out_of_frame: mark first, then look.
        IN_FRAME.store(true, Ordering::SeqCst);
        if STATE.load(Ordering::SeqCst) != BACKGROUND {
            return;
        }
        IN_FRAME.store(false, Ordering::SeqCst);
        finish_gpu();
        PARKED.store(true, Ordering::SeqCst);
        PARK_COUNT.fetch_add(1, Ordering::SeqCst);
        while STATE.load(Ordering::SeqCst) == BACKGROUND {
            std::thread::sleep(Duration::from_millis(20));
        }
        PARKED.store(false, Ordering::SeqCst);
    }
}

/// Game thread, at the end of `bloom_end_drawing` (after the frame was submitted).
pub fn frame_gate_leave() {
    IN_FRAME.store(false, Ordering::SeqCst);
}

/// Main thread, in the did-enter-background handler after
/// `set_app_state(BACKGROUND)`: wait (at most `max`) until the game thread has
/// finished the frame it is in, so no GPU work is submitted once the handler
/// returns. True when it got out in time.
pub fn wait_until_out_of_frame(max: Duration) -> bool {
    let start = Instant::now();
    while IN_FRAME.load(Ordering::SeqCst) && !PARKED.load(Ordering::SeqCst) {
        if start.elapsed() >= max {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

/// How many times the game thread parked for the background (diagnostics).
pub fn park_count() -> u32 {
    PARK_COUNT.load(Ordering::SeqCst)
}

#[cfg(test)]
mod tests {
    use super::*;

    // One test touches the globals, so the steps run in order.
    #[test]
    fn states_changes_and_background_time() {
        init_app_state(ACTIVE);
        let c0 = app_state_changes();
        set_app_state_at(ACTIVE, 100.0);
        assert_eq!(app_state_changes(), c0, "same state is no change");
        set_app_state_at(INACTIVE, 100.0);
        set_app_state_at(BACKGROUND, 101.0);
        assert_eq!(app_state(), BACKGROUND);
        assert!(
            (background_seconds_at(103.5) - 2.5).abs() < 1e-9,
            "running time while away"
        );
        set_app_state_at(INACTIVE, 111.0);
        set_app_state_at(ACTIVE, 111.2);
        assert_eq!(app_state_changes(), c0 + 4);
        assert!(
            (background_seconds_at(500.0) - 10.0).abs() < 1e-9,
            "last period kept"
        );
        set_app_state_at(7, 112.0);
        assert_eq!(app_state(), BACKGROUND, "clamped");
        set_app_state_at(ACTIVE, 113.0);

        // frame gate: out of a frame at once; in a frame until left
        frame_gate_leave();
        assert!(wait_until_out_of_frame(Duration::from_millis(5)));
        IN_FRAME.store(true, Ordering::SeqCst);
        assert!(!wait_until_out_of_frame(Duration::from_millis(5)));
        frame_gate_leave();

        // a game thread parks in the background and goes on when active again
        let parks = park_count();
        set_app_state(BACKGROUND);
        let t = std::thread::spawn(|| {
            let mut gpu_waits = 0;
            frame_gate_enter(|| gpu_waits += 1);
            frame_gate_leave();
            gpu_waits
        });
        let start = Instant::now();
        while park_count() == parks && start.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(park_count(), parks + 1, "the game thread parked");
        assert!(wait_until_out_of_frame(Duration::from_millis(5)));
        assert!(!t.is_finished(), "still parked while in the background");
        set_app_state(ACTIVE);
        assert_eq!(t.join().unwrap(), 1, "waited for the GPU once");
    }
}
