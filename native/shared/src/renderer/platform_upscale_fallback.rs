//! When to leave the platform upscaler for Bloom's own TAA.
//!
//! MetalFX reports no error: Apple documents none for `encodeToCommandBuffer:`, and when it cannot go
//! on it may end the process from a thread of its own, where nothing here can catch it. So the
//! renderer goes by signs that the GPU or the system is in trouble, and leaves before the next frame:
//!
//! - the system stopped a command because the GPU took too long (`gpu::commands_timed_out`);
//! - the system's memory pressure is critical (`memory_warning::system_pressure`), asked once a
//!   second. A warning is not enough: a busy desktop is there for hours.
//!
//! This lowers the risk. It cannot help where the failure comes without either sign.
//!
//! Once left, it stays left until the game turns the switch off and on again
//! (`Renderer::set_platform_upscaler`): never back by itself, so the picture cannot go to and fro.

use crate::app_services::memory_warning::MemoryPressure;

/// Seconds between two looks at the memory pressure: a system call.
const LOOK_EVERY: f64 = 1.0;

/// The sign it was left for.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Sign {
    GpuTimeout,
    MemoryCritical,
}

impl Sign {
    fn reason(self) -> &'static str {
        match self {
            Self::GpuTimeout => "the GPU took too long over a command and the system stopped it",
            Self::MemoryCritical => "the system's memory pressure is critical",
        }
    }
}

#[derive(Debug)]
pub(super) struct Fallback {
    /// `gpu::commands_timed_out` when the watch began: only a later one is a sign.
    timeouts: u64,
    /// When the memory pressure was last looked at, in the renderer's seconds.
    looked: f64,
    left: Option<Sign>,
}

impl Fallback {
    /// The watch from now on, with `timeouts` commands timed out before it.
    pub(super) fn watch(timeouts: u64) -> Self {
        Self {
            timeouts,
            looked: f64::NEG_INFINITY,
            left: None,
        }
    }

    /// Why the platform upscaler was left; `None` while it may be used.
    pub(super) fn left(&self) -> Option<Sign> {
        self.left
    }

    /// Once a frame while the upscaler is in use, at `now` seconds: the sign to leave it for, said
    /// once. `pressure` is asked at most every `LOOK_EVERY`.
    pub(super) fn look(
        &mut self,
        now: f64,
        timeouts: u64,
        pressure: impl FnOnce() -> MemoryPressure,
    ) -> Option<Sign> {
        if self.left.is_some() {
            return None;
        }
        if timeouts != self.timeouts {
            self.left = Some(Sign::GpuTimeout);
        } else if (now - self.looked).abs() >= LOOK_EVERY {
            // (`abs`: a test's clock may start again)
            self.looked = now;
            if pressure() == MemoryPressure::Critical {
                self.left = Some(Sign::MemoryCritical);
            }
        }
        self.left
    }

    /// As if one more command had timed out, for the tests.
    pub(super) fn pretend_timeout(&mut self) {
        self.timeouts = self.timeouts.wrapping_sub(1);
    }
}

impl super::Renderer {
    /// At the start of every frame, before anything is recorded: leaves the platform upscaler if
    /// there is a sign (module docs). The render scale and every other target stay: memory may be
    /// short, so only TAA's own targets are made, by this frame's `ensure_postfx_targets`, and TAA
    /// starts from a clean history. The frames still on the GPU hold the upscaler until they are done
    /// (bgpu's `platform_upscale`).
    pub(in crate::renderer) fn watch_platform_upscaler(&mut self, now: f64) {
        if !self.platform_upscale.is_active() {
            return;
        }
        // Unit tests say the pressure themselves: the machine's is not theirs.
        #[cfg(test)]
        let pressure = self.platform_upscale.probe.pressure;
        #[cfg(test)]
        let pressure = || pressure;
        #[cfg(not(test))]
        let pressure = crate::app_services::memory_warning::system_pressure;
        let timeouts = crate::gpu::commands_timed_out();
        let fallback = &mut self.platform_upscale.fallback;
        if let Some(sign) = fallback.look(now, timeouts, pressure) {
            crate::ffi::log_error(&format!(
                "bloom: the platform upscaler is left for Bloom's own TAA: {}. It stays off until the \
                 game turns it off and on again",
                sign.reason()
            ));
            self.platform_upscale.active = None;
            self.platform_upscale.reactive_none = None;
            self.taa_current_idx = 0;
            self.taa_frame_index = 0;
            self.taa_history_valid = false;
            self.taa_history_written = false;
        }
    }

    /// For the tests only (tests/golden_render/platform_upscaler.rs): the next frame begins as if the
    /// GPU had taken too long over a command.
    #[doc(hidden)]
    pub fn probe_platform_upscaler_timeout(&mut self) {
        self.platform_upscale.fallback.pretend_timeout();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use MemoryPressure::{Critical, Normal, Warning};

    #[test]
    fn a_timeout_is_a_sign_once() {
        // Those before the watch began are not.
        let mut fallback = Fallback::watch(3);
        assert_eq!(fallback.look(0.0, 3, || Normal), None);
        assert_eq!(fallback.left(), None);
        // At once, not only when the pressure is looked at.
        assert_eq!(fallback.look(0.01, 4, || Normal), Some(Sign::GpuTimeout));
        for timeouts in [4, 5] {
            assert_eq!(fallback.look(9.0, timeouts, || Critical), None);
        }
        assert_eq!(fallback.left(), Some(Sign::GpuTimeout));
    }

    #[test]
    fn only_critical_pressure_is_a_sign() {
        let mut fallback = Fallback::watch(0);
        for (second, pressure) in [Normal, Warning, Warning, Normal].into_iter().enumerate() {
            assert_eq!(fallback.look(second as f64, 0, || pressure), None);
        }
        assert_eq!(
            fallback.look(4.0, 0, || Critical),
            Some(Sign::MemoryCritical)
        );
        // It is over: still left.
        assert_eq!(fallback.look(5.0, 0, || Normal), None);
        assert_eq!(fallback.left(), Some(Sign::MemoryCritical));
    }

    #[test]
    fn the_pressure_is_asked_once_a_second() {
        let mut fallback = Fallback::watch(0);
        let mut asked = 0;
        // 10 seconds at 64 frames a second.
        for frame in 0..640 {
            fallback.look(f64::from(frame) / 64.0, 0, || {
                asked += 1;
                Warning
            });
        }
        assert_eq!(asked, 10);
        // A clock that starts again does not stop the watch.
        assert_eq!(
            fallback.look(0.0, 0, || Critical),
            Some(Sign::MemoryCritical)
        );
    }

    #[test]
    fn a_new_watch_may_use_it_again_and_leave_it_again() {
        let mut fallback = Fallback::watch(0);
        assert_eq!(fallback.look(0.0, 1, || Normal), Some(Sign::GpuTimeout));
        fallback = Fallback::watch(1);
        assert_eq!(fallback.left(), None);
        assert_eq!(fallback.look(0.1, 1, || Normal), None);
        assert_eq!(
            fallback.look(1.1, 1, || Critical),
            Some(Sign::MemoryCritical)
        );
    }
}
