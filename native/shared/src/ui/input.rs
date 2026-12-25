use super::*;
use crate::input::{BUTTON_DPAD_UP, BUTTON_EAST, BUTTON_SOUTH, MAX_GAMEPADS};

// Indices 0..3 follow Bloom's arrows and D-pad: up, down, left, right.
const KEYS: [usize; 8] = [256, 257, 258, 259, 9, 265, 27, 32];
const BUTTONS: [usize; 6] = [BUTTON_DPAD_UP, 11, 12, 13, BUTTON_SOUTH, BUTTON_EAST];

#[derive(Default)]
pub(super) struct Repeat {
    dir: Option<usize>,
    remaining: f64,
}
impl Repeat {
    pub(super) fn tick(&mut self, dir: Option<usize>, dt: f64) -> Option<usize> {
        if self.dir != dir {
            self.dir = dir;
            self.remaining = 0.350;
            return dir;
        }
        dir?;
        self.remaining -= dt.max(0.);
        if self.remaining <= 1e-9 {
            self.remaining = 0.090 - (-self.remaining).max(0.) % 0.090;
            return dir;
        }
        None
    }
}

use super::scroll::{Motion, Pointer};
use crate::input_events::{Event, Phase, CAPACITY};

#[derive(Default)]
pub(super) struct Seat {
    pub focus: u32,
    pub scope: u32,
    pub reveal: bool,
    pub repeat: Repeat,
    directions: u8,
    stick: Option<usize>,
    axes: [f32; 2],
    right: f32,
    pub confirm: u8,
    pub row: Option<(u32, usize)>,
}
impl Seat {
    pub fn set_focus(&mut self, id: u32) {
        self.focus = id;
        self.reveal = true;
    }
    fn direction_held(&self) -> Option<usize> {
        (0..4)
            .find(|d| self.directions & (0x11 << d) != 0)
            .or(self.stick)
    }
    fn axis(&mut self, a: usize, v: f32) {
        if a == 3 {
            self.right = v;
        }
        if a > 1 {
            return;
        }
        self.axes[a] = v;
        let [x, y] = self.axes;
        let values = [-y, y, -x, x];
        let strongest = if x.abs() > y.abs() {
            if x > 0. {
                3
            } else {
                2
            }
        } else if y > 0. {
            1
        } else {
            0
        };
        if values[strongest] >= 0.55 {
            self.stick = Some(strongest)
        } else if self.stick.is_some_and(|d| values[d] <= 0.35) {
            self.stick = None
        }
    }
    #[cfg(test)]
    pub fn direction(&mut self, input: &InputState, p: usize) -> Option<usize> {
        for a in 0..2 {
            self.axis(a, input.gamepad_axis_at(p, a));
        }
        self.direction_held()
    }
    pub fn cancel(&mut self) {
        self.repeat = Repeat::default();
        self.directions = 0;
        self.confirm = 0;
        self.stick = None;
        self.axes = [0.; 2];
        self.right = 0.;
    }
}

#[derive(Default)]
pub(super) struct Outcome {
    pub id: u32,
    pub clicks: u32,
    /// The slider value after this frame's drags and steps, in arrival order.
    pub slider: Option<f64>,
    pub selection: Option<f64>,
}

#[derive(Default)]
pub(super) struct Interaction {
    pub main: Seat,
    pub split: [Seat; MAX_GAMEPADS],
    pub seat: Option<usize>,
    pub hover: u32,
    pub back: bool,
    pub back_scope: u32,
    pub wants_keyboard: bool,
    pub wants_pointer: bool,
    pub pointers: [Pointer; 18],
    pub wheel: f64,
    pub motions: Vec<Motion>,
    pub reduced: bool,
    pub debug: u8,
    pub binding: u32,
    pub dropdown: u32,
    pub revision: u32,
    pub overflow: u64,
    outcomes: Vec<Outcome>,
    consumed: [u16; MAX_GAMEPADS],
    released: [u16; MAX_GAMEPADS],
    keys: [u64; 8],
    key_up: [u64; 8],
    frame: u64,
    prepared: u64,
    remote_confirm: bool,
    mouse: Option<[f32; 2]>,
    pub modal_active: bool,
    pub ax: super::semantics::AxState,
    no_back: bool,
}

impl std::ops::Deref for Interaction {
    type Target = Seat;
    fn deref(&self) -> &Seat {
        &self.main
    }
}
impl std::ops::DerefMut for Interaction {
    fn deref_mut(&mut self) -> &mut Seat {
        &mut self.main
    }
}
impl Interaction {
    pub fn new(capacity: usize) -> Self {
        Self {
            outcomes: Vec::with_capacity(CAPACITY + 8),
            motions: Vec::with_capacity(capacity),
            ..Default::default()
        }
    }
    pub fn nav(&mut self, p: usize) -> &mut Seat {
        if p < 4 && !self.modal_active && self.split[p].scope != 0 {
            &mut self.split[p]
        } else {
            &mut self.main
        }
    }
    pub fn result(&self, id: u32) -> Option<&Outcome> {
        self.outcomes.iter().find(|r| r.id == id)
    }
    pub fn outcome(&mut self, id: u32) -> &mut Outcome {
        if let Some(i) = self.outcomes.iter().position(|r| r.id == id) {
            return &mut self.outcomes[i];
        }
        self.outcomes.push(Outcome {
            id,
            ..Default::default()
        });
        self.outcomes.last_mut().unwrap()
    }
    pub fn consumed(&self, p: usize, b: usize) -> bool {
        p < 4 && b < 16 && self.consumed[p] & (1 << b) != 0
    }
    pub fn key(&self, k: usize) -> bool {
        k < 512 && self.keys[k / 64] & (1 << (k % 64)) != 0
    }
    fn own_key(&mut self, k: usize, down: bool) {
        if k >= 512 {
            return;
        }
        let bit = 1 << (k % 64);
        if down {
            self.keys[k / 64] |= bit;
            self.key_up[k / 64] &= !bit;
        } else {
            self.key_up[k / 64] |= bit;
        }
    }
    pub fn release(&mut self, input: &InputState) {
        let frame = input.events.frame();
        if self.prepared == frame {
            return;
        }
        self.prepared = frame;
        for i in 0..8 {
            self.keys[i] &= !self.key_up[i];
            self.key_up[i] = 0;
        }
        for i in 0..4 {
            self.consumed[i] &= !self.released[i];
            self.released[i] = 0;
        }
        for p in &mut self.pointers {
            if p.released {
                *p = Pointer::default();
            }
        }
        // A context can skip declaration for an entire frame. Retire
        // consumed inputs even then, without replaying stale activations.
        for r in input.events.records() {
            match r.event {
                Event::Key(k, false) | Event::Remote(k, false) => self.own_key(k, false),
                Event::Button(p, b, false) if p < 4 && b < 16 => self.released[p] |= 1 << b,
                Event::Pointer(id, Phase::Up | Phase::Cancel, _) if id < 18 => {
                    self.pointers[id].released = true
                }
                _ => {}
            }
        }
    }

    pub fn activate(&mut self, f: &Frame, id: u32) {
        let n = &f.nodes[f.index(id)];
        if !n.focusable() {
            return;
        }
        self.outcome(id).clicks += 1;
        match n.role {
            BINDING => self.binding = id,
            DROPDOWN => self.dropdown = id,
            OPTION => {
                self.outcome(n.min as u32).selection = Some(n.value);
                self.dropdown = 0;
            }
            _ => {}
        }
    }

    pub(super) fn go_back(&mut self, f: &Frame, scope: u32) {
        if self.no_back {
            return;
        }
        if self.binding != 0 {
            self.binding = 0;
            return;
        }
        self.back = true;
        self.back_scope = if f.modal != 0 {
            f.nodes[f.modal].id
        } else {
            scope
        };
        if self.dropdown != 0 && f.modal != 0 && f.nodes[f.modal].max as u32 == self.dropdown {
            self.dropdown = 0;
        }
    }

    fn navigate(&mut self, f: &Frame, p: usize, d: usize) {
        let seat = self.nav(p);
        let id = seat.focus;
        if id == 0 {
            return;
        }
        let n = &f.nodes[f.index(id)];
        if d >= 2 && n.role == SLIDER {
            self.slide(
                f,
                id,
                super::semantics::Slide::Step(if d == 2 { -1. } else { 1. }),
            );
        } else {
            let next = if seat.scope == 0 {
                f.neighbour(id, d)
            } else {
                f.scoped_neighbour(id, d, seat.scope)
            };
            seat.set_focus(next);
        }
    }
    fn transition(&mut self, f: &Frame, p: usize, dir: usize, down: bool) {
        let seat = self.nav(p);
        let bit = 1 << (dir + if p < 4 { 4 } else { 0 });
        if down {
            seat.directions |= bit;
        } else {
            seat.directions &= !bit;
        }
        self.stick_changed(f, p);
    }
    fn stick_changed(&mut self, f: &Frame, p: usize) {
        let seat = self.nav(p);
        if let Some(d) = seat.repeat.tick(seat.direction_held(), 0.) {
            self.navigate(f, p, d);
        }
    }
    fn key_event(&mut self, f: &Frame, k: usize, down: bool) {
        if !down {
            self.own_key(k, false);
        }
        if down && self.binding != 0 {
            self.own_key(k, true);
            if k != 27 {
                self.outcome(self.binding).selection = Some(k as f64);
            }
            self.binding = 0;
            return;
        }
        let owns = self.focus != 0 || f.modal != 0;
        if down && (!owns || (f.modal == 0 && !KEYS.contains(&k))) {
            return;
        }
        self.own_key(k, down);
        match k {
            256..=259 => self.transition(f, 4, k - 256, down),
            9 if down => {
                let start = f.index(self.focus);
                for k in 0..f.count {
                    let i = (start + k) % f.count + 1;
                    if f.nodes[i].focusable() && f.allowed(i, 0) {
                        self.set_focus(f.nodes[i].id);
                        break;
                    }
                }
            }
            265 | 32 => {
                let bit = if k == 265 { 1 } else { 2 };
                if down {
                    self.confirm |= bit;
                    self.activate(f, self.focus);
                } else {
                    self.confirm &= !bit;
                }
            }
            27 if down => self.go_back(f, 0),
            _ => {}
        }
    }
    fn button(&mut self, f: &Frame, p: usize, b: usize, down: bool) {
        if !down {
            self.released[p] |= 1 << b;
        }
        let capture = self.binding != 0;
        let scope = self.nav(p).scope;
        let focus = self.nav(p).focus;
        if down {
            if !capture && f.modal == 0 && (focus == 0 || !BUTTONS.contains(&b)) {
                return;
            }
            if scope == 0 && !capture {
                if self.seat.is_some_and(|s| s != p) && f.modal == 0 {
                    return;
                }
                self.seat.get_or_insert(p);
            }
            self.consumed[p] |= 1 << b;
            self.released[p] &= !(1 << b);
            if capture {
                if b != BUTTON_EAST {
                    self.outcome(self.binding).selection = Some((512 + p * 16 + b) as f64);
                }
                self.binding = 0;
                return;
            }
        }
        if scope == 0 && self.seat != Some(p) {
            return;
        }
        match b {
            BUTTON_SOUTH => {
                if down {
                    self.nav(p).confirm |= 4;
                    if !self.remote_confirm {
                        self.activate(f, focus);
                    }
                } else {
                    self.nav(p).confirm &= !4;
                }
            }
            BUTTON_EAST if down => self.go_back(f, scope),
            10..=13 => self.transition(f, p, b - 10, down),
            _ => {}
        }
    }
    fn cancel(&mut self) {
        self.main.cancel();
        for s in &mut self.split {
            s.cancel();
        }
        self.pointers = [Pointer::default(); 18];
        self.hover = 0;
        self.mouse = None;
        self.keys = [0; 8];
        self.consumed = [0; 4];
        self.binding = 0;
        self.seat = None;
        for m in &mut self.motions {
            m.stop();
        }
    }
    pub fn poll(&mut self, f: &Frame, dt: f64, input: &InputState, geometry_valid: bool) {
        self.outcomes.clear();
        self.back = false;
        self.back_scope = 0;
        self.wheel = 0.;
        self.release(input);
        let q = &input.events;
        if q.frame() != 0 && q.frame() == self.frame {
            return;
        }
        if q.overflow() != self.overflow || (q.frame() != 0 && self.frame + 1 != q.frame()) {
            self.cancel();
        }
        self.frame = q.frame();
        self.overflow = q.overflow();
        self.remote_confirm = false;
        self.ax.poll_ring();
        self.wants_pointer = f.modal != 0;
        if let Some(point) = self.mouse {
            let (hover, scroll) = f.hit(point);
            self.hover = hover;
            self.wants_pointer |= scroll != 0;
        }
        self.advance_scroll(f, dt);
        for r in q.records() {
            let before = self.focus;
            // One Back when a key or the remote's Menu and a screen reader's
            // Escape both report the same press.
            let back = match r.event {
                Event::Key(27, true) | Event::Remote(27, true) | Event::Back => Some(false),
                Event::Semantic(a) => {
                    (a.operation == crate::accessibility::SemanticOperation::Escape).then_some(true)
                }
                _ => None,
            };
            self.no_back = back.is_some_and(|s| self.ax.duplicate_back(r.seconds, s));
            match r.event {
                Event::Key(k, down) => self.key_event(f, k, down),
                Event::Remote(k, down) => {
                    if k == 265 && down {
                        self.remote_confirm = true;
                    }
                    self.key_event(f, k, down);
                    if k == 265 && self.key(k) {
                        self.own_key(32, down);
                    }
                }
                Event::Back => {
                    self.key_event(f, 27, true);
                    self.own_key(27, false);
                }
                Event::Device(p, kind) if p < 4 => {
                    self.revision = self.revision.wrapping_add(1);
                    if kind.is_none() {
                        if self.seat == Some(p) || self.split[p].scope != 0 {
                            self.nav(p).cancel();
                        }
                        if self.seat == Some(p) {
                            self.seat = None;
                        }
                        self.released[p] = u16::MAX;
                    }
                }
                Event::Button(p, b, down) if p < 4 && b < 16 => self.button(f, p, b, down),
                Event::Axis(p, a, v) if p < 4 => {
                    if self.modal_active || self.split[p].scope == 0 {
                        if self.focus != 0 && v.abs() >= 0.55 {
                            self.seat.get_or_insert(p);
                        }
                        if self.seat != Some(p) {
                            continue;
                        }
                    }
                    self.nav(p).axis(a, v);
                    self.stick_changed(f, p);
                }
                Event::Pointer(id, phase, point) if id < 18 => {
                    if id == crate::input_events::MOUSE {
                        self.mouse = Some(point);
                    }
                    if geometry_valid || phase != Phase::Down {
                        self.pointer(f, id, phase, point, r.seconds);
                    }
                }
                Event::Wheel(point, v) => {
                    let (_, scroll) = f.hit(point);
                    let rest = self.scroll(f, scroll, -v * 36., true);
                    if f.modal == 0 {
                        self.wheel -= rest / 36.;
                    }
                }
                Event::FocusLost => self.cancel(),
                Event::Semantic(a) => self.semantic(f, a),
                _ => {}
            }
            self.no_back = false;
            if match r.event {
                Event::Key(k, true) | Event::Remote(k, true) => self.key(k),
                Event::Button(p, b, true) if p < 4 && b < 16 => self.consumed(p, b),
                Event::Axis(p, ..) if p < 4 => self.nav(p).stick.is_some(),
                _ => false,
            } {
                self.ax.navigated();
            }
            if self.debug & 4 != 0 {
                let (target, handled) = match r.event {
                    Event::Pointer(id, _, point) if id < 18 => {
                        (f.hit(point).0, self.pointers[id].owned)
                    }
                    Event::Key(k, _) | Event::Remote(k, _) => (before, self.key(k)),
                    Event::Button(p, b, _) if p < 4 => (self.nav(p).focus, self.consumed(p, b)),
                    Event::Wheel(point, _) => (f.hit(point).1, self.wheel == 0.),
                    _ => (before, self.back || f.modal != 0),
                };
                eprintln!(
                    "UI frame {} at {:.6} {:?} focus {} -> {} hover {} modal {} target {target} handled {handled}",
                    r.frame,
                    r.seconds,
                    r.event,
                    before,
                    self.focus,
                    self.hover,
                    f.nodes[f.modal].id
                );
            }
        }
        for p in 0..=4 {
            if p < 4 && (self.modal_active || self.split[p].scope == 0) {
                continue;
            }
            let seat = self.nav(p);
            if let Some(d) = seat.repeat.tick(seat.direction_held(), dt) {
                self.navigate(f, p, d);
            }
            let seat = self.nav(p);
            if seat.right.abs() > 0.15 && seat.focus != 0 {
                let scroll = f.scroll_parent(f.index(seat.focus));
                let delta = seat.right as f64 * dt * 720.;
                self.scroll(f, scroll, delta, false);
            }
        }
        self.wants_pointer |= self.hover != 0 || self.pointers.iter().any(|p| p.owned);
    }
}
