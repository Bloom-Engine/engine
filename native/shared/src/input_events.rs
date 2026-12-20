//! Platform input in arrival order. The frame snapshot is shared by all UI
//! contexts, each of which routes it once and tracks its own ownership.
use crate::{
    input::{InputState, MAX_GAMEPADS},
    Instant,
};
use std::{
    collections::VecDeque,
    sync::{LazyLock, Mutex, OnceLock},
};

pub const CAPACITY: usize = 512;
pub const MOUSE: usize = 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Down,
    Move,
    Up,
    Cancel,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    Key(usize, bool),
    Repeat(usize),
    Character(u32),
    Pointer(usize, Phase, [f32; 2]),
    Wheel([f32; 2], f64),
    Button(usize, usize, bool),
    Axis(usize, usize, f32),
    Device(usize, Option<u8>),
    Remote(usize, bool),
    Back,
    FocusLost,
    /// A screen reader's action on one UI node (`crate::accessibility`).
    Semantic(crate::accessibility::SemanticAction),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Record<T = Event> {
    pub frame: u64,
    pub seconds: f64,
    pub event: T,
}

pub fn timestamp() -> f64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

pub struct EventQueue<T = Event> {
    pending: VecDeque<Record<T>>,
    ready: Vec<Record<T>>,
    frame: u64,
    lost: u64,
    muted: bool,
}

impl<T> Default for EventQueue<T> {
    fn default() -> Self {
        Self {
            pending: VecDeque::with_capacity(CAPACITY),
            ready: Vec::with_capacity(CAPACITY),
            frame: 0,
            lost: 0,
            muted: false,
        }
    }
}

impl<T> EventQueue<T> {
    pub fn push(&mut self, event: T) {
        if !self.muted {
            self.push_at(timestamp(), event);
        }
    }
    pub fn push_at(&mut self, seconds: f64, event: T) {
        if self.pending.len() == CAPACITY {
            // Prefer a recent release to a stale press. The UI also cancels
            // outstanding captures when it detects a gap.
            self.pending.pop_front();
            self.lost += 1;
        }
        self.pending.push_back(Record {
            frame: self.frame + 1,
            seconds,
            event,
        });
    }
    pub fn begin_frame(&mut self) {
        self.frame += 1;
        self.ready.clear();
        self.ready.extend(self.pending.drain(..));
    }
    pub fn records(&self) -> &[Record<T>] {
        &self.ready
    }
    pub fn frame(&self) -> u64 {
        self.frame
    }
    pub fn overflow(&self) -> u64 {
        self.lost
    }
}

// UIKit remote events and Android callbacks arrive on another thread.
// Transfer timestamps unchanged, assigning the receiving frame at the fence.
static INBOX: LazyLock<Mutex<EventQueue>> = LazyLock::new(Default::default);
pub fn post(event: Event) {
    INBOX.lock().unwrap().push(event);
}
pub fn drain_platform(input: &mut InputState) {
    let mut inbox = INBOX.lock().unwrap();
    for r in input.events.receive(&mut *inbox) {
        input.events.push_at(r.seconds, r.event);
    }
}

impl EventQueue {
    /// Move a producer's pending records to its reusable read buffer and
    /// include any producer-side losses in the UI overflow counter.
    pub fn receive<'a, T>(&mut self, source: &'a mut EventQueue<T>) -> &'a [Record<T>] {
        self.lost += std::mem::take(&mut source.lost);
        source.begin_frame();
        source.records()
    }
}

#[derive(Default)]
pub(crate) struct PadEdges {
    kind: Option<u8>,
    buttons: u16,
    axes: [i8; 8],
    right_y: f32,
}

impl InputState {
    /// Mirrors, deferred edges and aliases still update the legacy snapshot,
    /// but their original event has already been queued.
    pub fn polled_only(&mut self, update: impl FnOnce(&mut Self)) {
        let prior = self.events.muted;
        self.events.muted = true;
        update(self);
        self.events.muted = prior;
    }
    pub fn pointer(&mut self, id: usize, phase: Phase, x: f64, y: f64) {
        self.events
            .push(Event::Pointer(id, phase, [x as f32, y as f32]));
    }
    /// Use the event coordinates even when no move has preceded this click.
    /// Keep the polled cursor where the original motion handler left it.
    pub fn mouse_button_at(&mut self, button: usize, down: bool, x: f64, y: f64) {
        self.pointer(
            MOUSE + button,
            if down { Phase::Down } else { Phase::Up },
            x,
            y,
        );
        self.polled_only(|i| {
            if down {
                i.set_mouse_button_down(button);
            } else {
                i.set_mouse_button_up(button);
            }
        });
    }
    pub fn wheel_at(&mut self, x: f64, y: f64, delta: f64) {
        self.events.push(Event::Wheel([x as f32, y as f32], delta));
        self.polled_only(|i| i.accumulate_mouse_wheel(delta));
    }
    pub fn cancel_touch(&mut self, id: usize, x: f64, y: f64, defer: bool) {
        self.pointer(id, Phase::Cancel, x, y);
        self.polled_only(|s| {
            if defer {
                s.release_touch(id, x, y)
            } else {
                s.set_touch(id, x, y, false)
            }
        });
    }
    pub(crate) fn pad_edges(&mut self, p: usize, now: f64) {
        if p >= MAX_GAMEPADS {
            return;
        }
        let kind = self
            .is_gamepad_available_at(p)
            .then(|| self.gamepad_kind_at(p));
        if self.edges[p].kind != kind {
            self.events.push_at(now, Event::Device(p, kind));
            self.edges[p].kind = kind;
        }
        for b in 0..16 {
            let down = self.gamepad_button_down_at(p, b);
            if down != (self.edges[p].buttons & (1 << b) != 0) {
                self.edges[p].buttons ^= 1 << b;
                self.events.push_at(now, Event::Button(p, b, down));
            }
        }
        for a in 0..8 {
            let v = self.gamepad_axis_at(p, a);
            let old = self.edges[p].axes[a];
            let next = if v.abs() >= 0.55 {
                v.signum() as i8
            } else if v * old as f32 <= 0.35 {
                0
            } else {
                old
            };
            // Right stick velocity also needs continuous updates inside a band.
            if old != next || (a == 3 && v != self.edges[p].right_y) {
                self.events.push_at(now, Event::Axis(p, a, v));
                self.edges[p].axes[a] = next;
                if a == 3 {
                    self.edges[p].right_y = v;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::PadFrame;
    #[test]
    fn arrival_order_frames_and_legacy_latches() {
        let mut i = InputState::new();
        i.inject_key_down(65);
        i.push_char(945);
        i.queue_key_repeat(65);
        i.inject_key_up(65);
        i.begin_frame();
        let r = i.events.records();
        assert_eq!(
            r.iter().map(|r| r.event).collect::<Vec<_>>(),
            [
                Event::Key(65, true),
                Event::Character(945),
                Event::Repeat(65),
                Event::Key(65, false)
            ]
        );
        assert!(r.iter().all(|r| r.frame == 1));
        assert!(r.windows(2).all(|p| p[0].seconds <= p[1].seconds));
        assert!(!i.is_key_down(65));
        assert_eq!(i.pop_char(), 945);
        i.events.push_at(4., Event::Back);
        assert_eq!(i.events.records().len(), 4);
        i.begin_frame();
        assert_eq!(
            i.events.records(),
            [Record {
                frame: 2,
                seconds: 4.,
                event: Event::Back
            }]
        );
    }
    #[test]
    fn bounded_overflow_keeps_recent_releases() {
        let mut q = EventQueue::default();
        for j in 0..CAPACITY + 7 {
            q.push_at(j as f64, Event::Character(j as u32));
        }
        q.begin_frame();
        assert_eq!(q.overflow(), 7);
        assert_eq!(q.records().len(), CAPACITY);
        assert_eq!(q.records()[0].seconds, 7.);
        q.begin_frame();
        assert!(q.records().is_empty());
    }
    #[test]
    fn pad_edges_at_poll_including_two_polls_and_hysteresis() {
        let mut i = InputState::new();
        let mut f = PadFrame {
            kind: 3,
            buttons: 5,
            ..Default::default()
        };
        f.axes[0] = 0.6;
        i.set_pad(3, Some(&f));
        f.axes[0] = 0.4;
        i.set_pad(3, Some(&f));
        f.buttons = 0;
        f.axes[0] = 0.35;
        i.set_pad(3, Some(&f));
        i.begin_frame();
        let r = i.events.records();
        assert_eq!(r[0].seconds, r[3].seconds);
        assert_eq!(
            r.iter().map(|r| r.event).collect::<Vec<_>>(),
            [
                Event::Device(3, Some(3)),
                Event::Button(3, 0, true),
                Event::Button(3, 2, true),
                Event::Axis(3, 0, 0.6),
                Event::Button(3, 0, false),
                Event::Button(3, 2, false),
                Event::Axis(3, 0, 0.35)
            ]
        );
    }
    #[test]
    fn android_quick_pad_taps_preserve_poll_latch() {
        use crate::pad_maps::{AndroidPadEvent, AndroidPads};
        let mut pads = AndroidPads::new();
        let mut input = InputState::new();
        let mut q = EventQueue::default();
        q.push(AndroidPadEvent::Connected {
            id: 8,
            vendor: 0,
            trigger_axes: false,
        });
        for down in [true, false, true, false] {
            q.push(AndroidPadEvent::Key {
                id: 8,
                key: 96,
                down,
            });
        }
        let records = input.events.receive(&mut q);
        pads.poll_events(&mut input, records);
        input.begin_frame();
        assert!(input.is_gamepad_button_pressed(0));
        assert_eq!(
            input
                .events
                .records()
                .iter()
                .filter(|r| r.event == Event::Button(0, 0, true))
                .count(),
            2
        );
        pads.poll_events(&mut input, &[]);
        input.begin_frame();
        assert!(input.is_gamepad_button_released(0));
        assert!(input.events.records().is_empty());
    }
    #[test]
    fn click_coordinates_and_mirrored_mouse_do_not_leak() {
        let mut input = InputState::new();
        input.mouse_button_at(0, true, 17., 45.);
        input.polled_only(|i| i.set_mouse_button_up(0));
        input.wheel_at(12., 30., 2.);
        input.begin_frame();
        assert_eq!(
            input.events.records()[0].event,
            Event::Pointer(MOUSE, Phase::Down, [17., 45.])
        );
        assert_eq!(
            input.events.records()[1].event,
            Event::Wheel([12., 30.], 2.)
        );
        assert_eq!(input.events.records().len(), 2);
        assert!(input.is_mouse_button_released(0));
        assert_eq!(input.mouse_x, 0.);
        assert_eq!(input.consume_mouse_wheel(), 2.);
    }
}
