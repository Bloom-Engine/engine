//! UIKit records on the main thread. Only the game thread touches InputState.
//! The polled API observes the last position and both button edges per frame.
//! Coalesce in arrival order into one entry per slot, even if rendering stalls.
//! The ordered event queue still gets every callback, uncoalesced and stamped
//! with its UIKit arrival time, posted under the same lock that picks the slot.

use super::{InputState, MAX_TOUCH_POINTS};
use crate::input_events::{post, Event, Phase, MOUSE};
use std::sync::Mutex;

#[derive(Clone, Copy, PartialEq)]
pub enum TouchPhase {
    Began,
    Moved,
    Ended,
    Cancelled,
}

#[derive(Clone, Copy, Default)]
struct Slot {
    // Opaque UITouch identity, never dereferenced. Free immediately on lift
    // so another finger can reuse this slot before the next drain.
    id: Option<usize>,
    position: (f64, f64),
    dirty: bool,
    began: bool,
    ended: bool,
}

#[derive(Default)]
struct Pending {
    slots: [Slot; MAX_TOUCH_POINTS],
    hover: Option<(f64, f64)>,
}

#[derive(Default)]
pub struct TouchQueue {
    pending: Mutex<Pending>,
    // Event id of slot 0. Direct touches use the touch ids; the tvOS remote
    // surface has no screen target and uses its own range.
    pointer_base: usize,
}

impl TouchQueue {
    /// Indirect contacts (the Siri Remote surface): queued pointer ids start
    /// at `pointer_base`, outside the touch and mouse ids.
    pub fn indirect(pointer_base: usize) -> Self {
        Self {
            pointer_base,
            ..Self::default()
        }
    }

    /// Copy view coordinates before taking the queue lock. The UITouch
    /// addresses are only used as identities, never as pointers on the game thread.
    ///
    /// # Safety
    /// Call on the main thread with UIKit's touch set for this callback.
    #[cfg(target_vendor = "apple")]
    pub unsafe fn record_uikit(
        &self,
        phase: TouchPhase,
        touches: *const objc2::runtime::AnyObject,
        location: impl Fn(&objc2::runtime::AnyObject) -> (f64, f64),
    ) {
        use objc2::{msg_send, rc::Retained, runtime::AnyObject};

        let scale = crate::display::display_scale();
        let mut samples = [(0, 0.0, 0.0); MAX_TOUCH_POINTS];
        let mut count = 0;
        if !touches.is_null() {
            let enumerator: Retained<AnyObject> = msg_send![&*touches, objectEnumerator];
            loop {
                let touch: *const AnyObject = msg_send![&*enumerator, nextObject];
                if touch.is_null() {
                    break;
                }
                // An oversized set can include tracked ids after ignored ones.
                // Keep scanning it without allocating or dropping a release.
                if count == samples.len() {
                    self.record(phase, &samples, scale);
                    count = 0;
                }
                let (x, y) = location(&*touch);
                samples[count] = (touch as usize, x, y);
                count += 1;
            }
        }
        self.record(phase, &samples[..count], scale);
    }

    fn record(&self, phase: TouchPhase, samples: &[(usize, f64, f64)], scale: f64) {
        let mut q = self.pending.lock().unwrap();
        for &(id, x, y) in samples {
            let index = match phase {
                TouchPhase::Began => q.slots.iter().position(|s| s.id.is_none()),
                _ => q.slots.iter().position(|s| s.id == Some(id)),
            };
            let Some(i) = index else { continue };
            if i == 0 {
                q.hover = None;
            }
            let slot = &mut q.slots[i];
            slot.position = (x * scale, y * scale);
            let kind = match phase {
                TouchPhase::Began => Phase::Down,
                TouchPhase::Moved => Phase::Move,
                TouchPhase::Ended => Phase::Up,
                TouchPhase::Cancelled => Phase::Cancel,
            };
            let (px, py) = slot.position;
            post(Event::Pointer(
                self.pointer_base + i,
                kind,
                [px as f32, py as f32],
            ));
            slot.dirty = true;
            match phase {
                TouchPhase::Began => {
                    slot.id = Some(id);
                    slot.began = true;
                }
                // UIKit cancels only the touches in the callback's set.
                TouchPhase::Ended | TouchPhase::Cancelled => {
                    slot.id = None;
                    slot.ended = true;
                }
                TouchPhase::Moved => {}
            }
        }
    }

    pub fn hover(&self, x: f64, y: f64, scale: f64) {
        let mut q = self.pending.lock().unwrap();
        if q.slots[0].id.is_none() {
            let (x, y) = (x * scale, y * scale);
            post(Event::Pointer(MOUSE, Phase::Move, [x as f32, y as f32]));
            q.hover = Some((x, y));
        }
    }

    /// Drain immediately after end_frame. Previously, Apple cleared ended touches
    /// immediately on the UIKit thread, so a tap shorter than a frame could be
    /// missed entirely or seen racily. As on Android, keep it visible for exactly
    /// one frame, including polls before beginDrawing.
    /// The ordered queue already has these events (posted by `record`), so the
    /// polled state is updated muted.
    pub fn drain(&self, input: &mut InputState, mirror_mouse: bool) {
        input.polled_only(|input| self.drain_polled(input, mirror_mouse));
    }

    fn drain_polled(&self, input: &mut InputState, mirror_mouse: bool) {
        let mut q = self.pending.lock().unwrap();
        for (i, slot) in q.slots.iter_mut().enumerate() {
            if !slot.dirty {
                continue;
            }
            let (x, y) = slot.position;
            let active = slot.id.is_some();
            let tap = slot.began && !active;
            input.set_touch(i, x, y, active || tap);
            if tap {
                // A whole tap since the last drain. A previously held finger
                // can lift immediately, but this one needs one poll first.
                input.release_touch(i, x, y);
            }
            if mirror_mouse && i == 0 {
                input.set_mouse_position(x, y);
                // Keep both edges even for down/up/down or up/down/up.
                input.mouse_press_latch[0] |= slot.began;
                input.mouse_release_latch[0] |= slot.ended;
                input.mouse_down[0] = active;
            }
            slot.dirty = false;
            slot.began = false;
            slot.ended = false;
        }
        if let Some((x, y)) = q.hover.take() {
            if mirror_mouse {
                input.set_mouse_position(x, y);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{InputState, TouchPhase, TouchPhase::*, TouchQueue, MAX_TOUCH_POINTS};
    use crate::input_events::{drain_platform, Event, Phase, MOUSE};
    use std::sync::{Mutex, MutexGuard};

    // Every queue posts to the one platform inbox; a test that floods it must
    // not evict another test's events.
    fn queue(pointer_base: usize) -> (MutexGuard<'static, ()>, TouchQueue) {
        static INBOX: Mutex<()> = Mutex::new(());
        let guard = INBOX.lock().unwrap_or_else(|e| e.into_inner());
        (guard, TouchQueue::indirect(pointer_base))
    }

    fn pointers(
        input: &mut InputState,
        ids: std::ops::Range<usize>,
    ) -> Vec<(usize, Phase, [f32; 2])> {
        drain_platform(input);
        input.begin_frame();
        let events = input.events.records().iter().filter_map(|r| match r.event {
            Event::Pointer(id, phase, at) if ids.contains(&id) => Some((id, phase, at)),
            _ => None,
        });
        events.collect()
    }

    #[test]
    fn every_callback_is_queued_in_order_and_the_drain_adds_none() {
        let (_inbox, q) = queue(0);
        let mut input = InputState::new();
        drain_platform(&mut input); // what earlier tests left behind
        input.begin_frame();
        q.hover(1.0, 1.0, 2.0);
        q.record(Began, &[(10, 1.0, 2.0), (11, 3.0, 4.0)], 2.0);
        q.hover(9.0, 9.0, 2.0); // slot 0 is held: no hover
        q.record(Moved, &[(10, 2.0, 2.0)], 2.0);
        q.record(Moved, &[(10, 3.0, 2.0)], 2.0);
        q.record(Cancelled, &[(11, 5.0, 6.0)], 2.0);
        q.record(Ended, &[(10, 4.0, 2.0)], 2.0);
        q.drain(&mut input, true);
        let mouse = |phase, x, y| (MOUSE, phase, [x, y]);
        assert_eq!(
            pointers(&mut input, 0..MOUSE + 1),
            [
                mouse(Phase::Move, 2.0, 2.0),
                (0, Phase::Down, [2.0, 4.0]),
                (1, Phase::Down, [6.0, 8.0]),
                (0, Phase::Move, [4.0, 4.0]),
                (0, Phase::Move, [6.0, 4.0]),
                (1, Phase::Cancel, [10.0, 12.0]),
                (0, Phase::Up, [8.0, 4.0]),
            ]
        );
    }

    #[test]
    fn indirect_touches_queue_their_own_ids() {
        let (_inbox, q) = queue(18);
        let mut input = InputState::new();
        drain_platform(&mut input); // what earlier tests left behind
        input.begin_frame();
        q.record(Began, &[(5, 1.0, 2.0)], 1.0);
        q.record(Ended, &[(5, 3.0, 4.0)], 1.0);
        q.drain(&mut input, false);
        assert_eq!(
            pointers(&mut input, 0..usize::MAX),
            [(18, Phase::Down, [1.0, 2.0]), (18, Phase::Up, [3.0, 4.0])]
        );
    }

    #[test]
    fn tap_between_polls_is_visible_for_one_frame() {
        assert_one_frame_touch(Ended);
    }

    #[test]
    fn cancellation_between_polls_releases_like_an_end() {
        assert_one_frame_touch(Cancelled);
    }

    fn assert_one_frame_touch(lift: TouchPhase) {
        let (_inbox, q) = queue(0);
        let mut input = InputState::new();
        input.begin_frame();
        q.record(Began, &[(10, 1.0, 2.0)], 2.0);
        q.record(Moved, &[(10, 3.0, 4.0)], 2.0);
        q.record(lift, &[(10, 5.0, 6.0)], 2.5);
        assert_eq!(input.get_touch_count(), 0);
        input.end_frame();

        q.drain(&mut input, true);
        assert_eq!(input.get_touch_count(), 1); // before beginDrawing
        input.begin_frame();
        assert_eq!(input.get_touch_count(), 1);
        assert_eq!((input.get_touch_x(0), input.get_touch_y(0)), (12.5, 15.0));
        assert_eq!((input.mouse_x, input.mouse_y), (12.5, 15.0));
        assert!(input.is_mouse_button_pressed(0));
        assert!(input.is_mouse_button_released(0));
        assert!(!input.is_mouse_button_down(0));
        input.end_frame();

        q.drain(&mut input, true);
        input.begin_frame();
        assert_eq!(input.get_touch_count(), 0);
        assert!(!input.is_mouse_button_pressed(0));
        assert!(!input.is_mouse_button_released(0));
    }

    #[test]
    fn slot_reuse_keeps_both_edges_and_the_last_finger() {
        let (_inbox, q) = queue(0);
        let mut input = InputState::new();
        q.record(Began, &[(7, 1.0, 2.0), (8, 3.0, 4.0)], 1.0);
        q.record(Ended, &[(7, 5.0, 6.0)], 1.0);
        q.record(Began, &[(9, 7.0, 8.0)], 1.0);
        q.record(Moved, &[(7, 0.0, 0.0), (8, 11.0, 12.0)], 1.0);
        q.drain(&mut input, true);
        input.begin_frame();
        assert_eq!(input.get_touch_count(), 2);
        assert_eq!(input.get_touch_x(1), 11.0);
        assert_eq!((input.mouse_x, input.mouse_y), (7.0, 8.0));
        assert!(input.is_mouse_button_down(0));
        assert!(input.is_mouse_button_pressed(0));
        assert!(input.is_mouse_button_released(0));
        input.end_frame();
        assert!(input.is_touch_active(0));

        q.record(Ended, &[(9, 9.0, 10.0)], 1.0);
        q.record(Moved, &[(8, 13.0, 14.0)], 1.0);
        q.drain(&mut input, true);
        input.begin_frame();
        assert!(!input.is_touch_active(0));
        assert!(input.is_touch_active(1));
        assert_eq!(input.get_touch_count(), 1);
        assert_eq!(input.mouse_x, 9.0);
        assert!(!input.is_mouse_button_down(0));
        assert!(input.is_mouse_button_released(0));
    }

    #[test]
    fn hover_respects_drag_and_arrival_order() {
        let (_inbox, q) = queue(0);
        let mut input = InputState::new();
        q.hover(1.0, 2.0, 2.0);
        q.record(Began, &[(1, 3.0, 4.0)], 2.0);
        q.hover(5.0, 6.0, 2.0);
        q.drain(&mut input, true);
        input.begin_frame();
        assert_eq!((input.mouse_x, input.mouse_y), (6.0, 8.0));
        assert!(input.is_mouse_button_down(0));
        input.end_frame();

        q.record(Ended, &[(1, 7.0, 8.0)], 2.0);
        q.hover(9.0, 10.0, 2.0);
        q.drain(&mut input, true);
        input.begin_frame();
        assert_eq!((input.mouse_x, input.mouse_y), (18.0, 20.0));
        assert_eq!(input.get_touch_x(0), 14.0);
        assert!(!input.is_mouse_button_down(0));
    }

    #[test]
    fn partial_cancel_releases_only_the_named_finger() {
        let (_inbox, q) = queue(0);
        let mut input = InputState::new();
        q.record(Began, &[(1, 1.0, 2.0), (2, 3.0, 4.0)], 1.0);
        q.drain(&mut input, true);
        input.begin_frame();
        assert_eq!(input.get_touch_count(), 2);
        input.end_frame();

        q.record(Cancelled, &[(2, 7.0, 8.0)], 1.0);
        q.record(Moved, &[(1, 5.0, 6.0), (2, 0.0, 0.0)], 1.0);
        q.drain(&mut input, true);
        input.begin_frame();
        assert_eq!(input.get_touch_count(), 1);
        assert!(input.is_touch_active(0));
        assert!(!input.is_touch_active(1));
        assert_eq!(input.get_touch_x(0), 5.0);
        assert_eq!(input.get_touch_x(1), 7.0);
        assert!(input.is_mouse_button_down(0));
        assert!(!input.is_mouse_button_released(0));
        input.end_frame();

        q.record(Began, &[(3, 9.0, 10.0)], 1.0);
        q.record(Cancelled, &[(1, 11.0, 12.0)], 1.0);
        q.drain(&mut input, true);
        input.begin_frame();
        assert!(!input.is_touch_active(0));
        assert!(input.is_touch_active(1));
        assert_eq!(input.get_touch_x(1), 9.0);
        assert_eq!(input.mouse_x, 11.0);
        assert!(input.is_mouse_button_released(0));
        assert!(!input.is_mouse_button_down(0));
    }

    #[test]
    fn indirect_touches_are_bounded_and_never_drive_the_mouse() {
        let (_inbox, q) = queue(0);
        let mut input = InputState::new();
        input.set_mouse_position(42.0, 43.0);
        for id in 0..=MAX_TOUCH_POINTS {
            q.record(Began, &[(id, 1.0, 2.0)], 2.0);
        }
        for x in 0..1000 {
            q.record(Moved, &[(0, x as f64, 2.0)], 2.0);
        }
        q.drain(&mut input, false);
        input.begin_frame();
        assert_eq!(input.get_touch_count(), MAX_TOUCH_POINTS);
        assert_eq!(input.get_touch_x(0), 1998.0);
        assert_eq!((input.mouse_x, input.mouse_y), (42.0, 43.0));
        assert!(!input.is_mouse_button_down(0));
        assert!(!input.is_mouse_button_pressed(0));
        input.end_frame();

        q.record(Cancelled, &[], 2.0);
        q.drain(&mut input, false);
        input.begin_frame();
        assert_eq!(input.get_touch_count(), MAX_TOUCH_POINTS);
        input.end_frame();

        let cancelled = std::array::from_fn::<_, MAX_TOUCH_POINTS, _>(|id| (id, 1.0, 2.0));
        q.record(Cancelled, &cancelled, 2.0);
        q.drain(&mut input, false);
        input.begin_frame();
        assert_eq!(input.get_touch_count(), 0);
        assert!(!input.is_mouse_button_released(0));
    }
}
