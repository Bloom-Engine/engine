//! Between the game's thread and a thread that writes a PlayStation pad's output reports: a write can
//! block (over Bluetooth, or to a pad that is leaving), and a frame never waits for one. Only the
//! latest wish is kept, so a slow pad falls behind by one report and not by a queue of them.
//! No I/O in here: the platform's thread runs `HidWriter::write_all_until_end` with a function that writes one report.

use crate::hid_pads::{light_setup_report, output_report, HidOutput, HidPadModel};
use crate::pad_extras::PadOutputs;
use crate::Instant;
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Duration;

#[derive(Default)]
struct State {
    want: HidOutput,
    /// What was written last.
    written: HidOutput,
    over: bool,
}

/// One pad's output, shared by the two threads.
#[derive(Default)]
pub struct HidWriter {
    state: Mutex<State>,
    changed: Condvar,
}

impl HidWriter {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The motors (0..255) and the game's requests, each frame; `PadOutputs::default()` and 0 end every effect.
    pub fn set(&self, low: u8, high: u8, asked: &PadOutputs) {
        let mut state = self.state();
        let want = state.want.next(low, high, asked);
        if want != state.want {
            state.want = want;
            self.changed.notify_all();
        }
    }

    /// The game is ending: end every effect, and wait for the report to be written, at most `limit`.
    /// A pad keeps its last report and would otherwise rumble on. Returns at once for a pad at rest.
    pub fn rest(&self, limit: Duration) {
        self.set(0, 0, &PadOutputs::default());
        let end = Instant::now() + limit;
        let mut state = self.state();
        while !state.over && state.written != state.want {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return;
            }
            state = match self.changed.wait_timeout(state, left) {
                Ok((state, _)) => state,
                Err(poisoned) => poisoned.into_inner().0,
            };
        }
    }

    /// The pad is gone: `write_all_until_end` returns.
    pub fn end(&self) {
        self.state().over = true;
        self.changed.notify_all();
    }

    /// Write every change until `end`. `write` gets one whole report; one that fails is not repeated.
    pub fn write_all_until_end(
        &self,
        model: HidPadModel,
        bluetooth: bool,
        mut write: impl FnMut(&[u8]),
    ) {
        let mut seq = 0u8;
        let mut state = self.state();
        loop {
            while !state.over && state.want == state.written {
                state = self.changed.wait(state).unwrap_or_else(|p| p.into_inner());
            }
            if state.over {
                return;
            }
            let want = state.want;
            let first_light = want.light.is_some() && state.written.light.is_none();
            drop(state);
            if first_light {
                if let Some(report) = light_setup_report(model, bluetooth, seq) {
                    write(&report);
                    seq = seq.wrapping_add(1);
                }
            }
            write(&output_report(model, bluetooth, seq, &want));
            seq = seq.wrapping_add(1);
            state = self.state();
            state.written = want;
            self.changed.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn start(
        model: HidPadModel,
        bluetooth: bool,
    ) -> (
        Arc<HidWriter>,
        Arc<Mutex<Vec<Vec<u8>>>>,
        std::thread::JoinHandle<()>,
    ) {
        let writer = Arc::new(HidWriter::default());
        let reports = Arc::new(Mutex::new(Vec::new()));
        let (w, r) = (writer.clone(), reports.clone());
        let thread = std::thread::spawn(move || {
            w.write_all_until_end(model, bluetooth, |report| {
                r.lock().unwrap().push(report.to_vec())
            })
        });
        (writer, reports, thread)
    }

    const LONG: Duration = Duration::from_secs(20);

    #[test]
    fn a_pad_nobody_asks_anything_of_is_left_alone() {
        let (writer, reports, thread) = start(HidPadModel::DualSense, false);
        writer.set(0, 0, &PadOutputs::default());
        writer.rest(LONG);
        writer.end();
        thread.join().unwrap();
        assert!(reports.lock().unwrap().is_empty());
    }

    #[test]
    fn rest_waits_until_the_effects_have_ended() {
        let (writer, reports, thread) = start(HidPadModel::DualShock4, false);
        let red = PadOutputs {
            light: Some([255, 0, 0]),
            ..PadOutputs::default()
        };
        writer.set(200, 50, &red);
        writer.rest(LONG);
        // (no `end` yet: the last report is out when `rest` returns)
        let last = reports.lock().unwrap().last().cloned();
        writer.end();
        thread.join().unwrap();
        // The light had been asked for, so it goes back to what a pad shows on its own.
        let last = last.expect("a report");
        assert_eq!((last[4], last[5]), (0, 0));
        assert_eq!(&last[6..9], &[0, 0, 64]);
    }

    #[test]
    fn a_light_over_bluetooth_is_set_up_once() {
        let (writer, reports, thread) = start(HidPadModel::DualSense, true);
        for red in [10, 20] {
            let light = PadOutputs {
                light: Some([red, 0, 0]),
                ..PadOutputs::default()
            };
            writer.set(0, 0, &light);
        }
        writer.rest(LONG);
        writer.end();
        thread.join().unwrap();
        let reports = reports.lock().unwrap();
        // Byte 41 of the report: "light bar setup" is valid.
        let setups = reports.iter().filter(|r| r[3 + 38] & 0x02 != 0).count();
        assert_eq!(setups, 1);
        assert!(reports[0][3 + 38] & 0x02 != 0, "the setup comes first");
        // The count goes up by one a report.
        for (i, report) in reports.iter().enumerate() {
            assert_eq!(usize::from(report[1] >> 4), i & 15);
        }
    }

    #[test]
    fn rest_gives_up_on_a_pad_that_does_not_answer() {
        let writer = HidWriter::default();
        writer.set(1, 1, &PadOutputs::default());
        writer.rest(Duration::from_millis(5)); // nobody writes
        writer.end();
        writer.write_all_until_end(HidPadModel::DualSense, false, |_| panic!("the pad is gone"));
    }
}
