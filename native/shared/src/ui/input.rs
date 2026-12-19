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

#[derive(Default)]
pub(super) struct Interaction {
    pub focus: u32,
    pub hover: u32,
    pub capture: u32,
    pub click: u32,
    pub reveal: bool,
    pub adjust: f64,
    pub drag: Option<f64>,
    pub drag_id: u32,
    pub scroll_id: u32,
    pub scroll_by: f32,
    pub confirm: bool,
    pub back: bool,
    pub wants_pointer: bool,
    pub wants_keyboard: bool,
    pub seat: Option<usize>,
    consumed: [u16; MAX_GAMEPADS],
    keys: [bool; 8],
    pub(super) repeat: Repeat,
    stick: Option<usize>,
    touch: Option<usize>,
    pointer: [f32; 2],
    start_y: f32,
    scroll_capture: u32,
    scrolling: bool,
}

impl Frame {
    pub(super) fn neighbour(&self, from: u32, d: usize) -> u32 {
        let n = &self.nodes[self.index(from)];
        let explicit = n.neighbours[d];
        if self.eligible(explicit) {
            return explicit;
        }
        let a = if d < 2 { 1 } else { 0 };
        let b = 1 - a;
        let center = |r: Rect, k: usize| r.pos[k] + r.size[k] * 0.5;
        let mut best = None;
        for c in self.active() {
            if !c.focusable() || c.id == from || c.rect.empty() {
                continue;
            }
            // A scroll ancestor may reveal an offscreen control. Other
            // fully clipped nodes are not navigation targets.
            if c.rect.intersect(c.clip).empty() && self.scroll_parent(c.parent) == 0 {
                continue;
            }
            let along = center(c.rect, a) - center(n.rect, a);
            if (if d % 2 == 0 { -along } else { along }) <= 0. {
                continue;
            }
            let cross = center(c.rect, b) - center(n.rect, b);
            let separated = c.rect.pos[b] >= n.rect.end(b) || n.rect.pos[b] >= c.rect.end(b);
            let score = (separated, along * along + cross * cross, c.id);
            if best.is_none_or(|old| score < old) {
                best = Some(score);
            }
        }
        best.map_or(from, |v| v.2)
    }
    fn scroll_parent(&self, mut i: usize) -> u32 {
        while i != 0 {
            let n = &self.nodes[i];
            if n.role == SCROLL && n.enabled() {
                return n.id;
            }
            i = n.parent;
        }
        0
    }
    pub(super) fn hit(&self, p: [f32; 2]) -> (u32, u32) {
        for n in self.active().iter().rev() {
            if !n.enabled() || !n.clip.contains(p) || !n.rect.contains(p) {
                continue;
            }
            if n.control() {
                return (n.id, self.scroll_parent(n.parent));
            }
            if n.role == SCROLL {
                return (0, n.id);
            }
        }
        (0, 0)
    }
}

impl Interaction {
    pub fn consumed(&self, pad: usize, button: usize) -> bool {
        button < 16
            && self
                .consumed
                .get(pad)
                .is_some_and(|mask| mask & (1 << button) != 0)
    }
    pub fn key(&self, key: usize) -> bool {
        KEYS.iter()
            .position(|&k| k == key)
            .is_some_and(|i| self.keys[i])
    }
    pub fn set_focus(&mut self, id: u32) {
        self.focus = id;
        self.reveal = true;
    }
    pub(super) fn direction(&mut self, input: &InputState, p: usize) -> Option<usize> {
        let (x, y) = (input.gamepad_axis_at(p, 0), input.gamepad_axis_at(p, 1));
        let axes = [-y, y, -x, x];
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
        if axes[strongest] >= 0.55 {
            self.stick = Some(strongest);
        } else if self.stick.is_some_and(|d| axes[d] <= 0.35) {
            self.stick = None;
        }
        (0..4)
            .find(|&d| input.gamepad_button_down_at(p, BUTTONS[d]))
            .or(self.stick)
    }
    pub(super) fn release(&mut self, input: &InputState) {
        for (i, &key) in KEYS.iter().enumerate() {
            self.keys[i] &= input.is_key_down(key);
        }
        for (p, mask) in self.consumed.iter_mut().enumerate() {
            if *mask == 0 {
                continue;
            }
            for b in BUTTONS {
                if !input.gamepad_button_down_at(p, b) {
                    *mask &= !(1 << b);
                }
            }
        }
        if self.seat.is_some_and(|p| input.gamepad_disconnected_at(p)) {
            self.seat = None;
            self.stick = None;
            self.repeat = Repeat::default();
        }
    }

    pub fn poll(&mut self, f: &Frame, dt: f64, input: &mut InputState) {
        self.click = 0;
        self.adjust = 0.;
        self.drag = None;
        self.scroll_id = 0;
        self.scroll_by = 0.;
        let owns = f.eligible(self.focus);
        self.wants_keyboard = owns;
        self.back = false;
        self.confirm = false;
        self.release(input);
        for (i, &key) in KEYS.iter().enumerate() {
            self.keys[i] |= owns && input.is_key_pressed(key);
        }
        if owns && self.seat.is_none() {
            self.seat = (0..MAX_GAMEPADS).find(|&p| {
                BUTTONS
                    .iter()
                    .any(|&b| input.gamepad_button_pressed_at(p, b))
                    || (0..2).any(|axis| input.gamepad_axis_at(p, axis).abs() >= 0.55)
            });
        }
        if owns {
            let mut accept = input.is_key_pressed(265) || input.is_key_pressed(32);
            self.confirm = input.is_key_down(265) || input.is_key_down(32);
            self.back = input.is_key_pressed(27);
            let mut dir = (0..4).find(|&d| input.is_key_down(KEYS[d]));
            if let Some(p) = self.seat {
                for b in BUTTONS {
                    if input.gamepad_button_pressed_at(p, b) {
                        self.consumed[p] |= 1 << b;
                    }
                }
                accept |= input.gamepad_button_pressed_at(p, BUTTON_SOUTH);
                self.confirm |= input.gamepad_button_down_at(p, BUTTON_SOUTH);
                self.back |= input.gamepad_button_pressed_at(p, BUTTON_EAST);
                dir = dir.or_else(|| self.direction(input, p));
            }
            if input.is_key_pressed(9) {
                let start = f.index(self.focus);
                for k in 1..=f.count {
                    let n = &f.nodes[(start - 1 + k) % f.count + 1];
                    if n.focusable() {
                        self.set_focus(n.id);
                        break;
                    }
                }
            } else if let Some(d) = self.repeat.tick(dir, dt) {
                if d >= 2 && f.nodes[f.index(self.focus)].role == SLIDER {
                    self.adjust = if d == 2 { -1. } else { 1. };
                } else {
                    self.set_focus(f.neighbour(self.focus, d));
                }
            }
            if accept {
                self.click = self.focus;
            }
        } else {
            self.repeat = Repeat::default();
        }
        self.pointer(f, input);
    }
    fn pointer(&mut self, f: &Frame, input: &mut InputState) {
        // Follow one sparse touch slot to release. On phones the same
        // contact can also appear as a mouse press.
        let prior = self.touch;
        let slot =
            prior.or_else(|| (0..input.max_touch_points()).find(|&i| input.is_touch_active(i)));
        let (point, down, up) = if let Some(i) = slot {
            let active = input.is_touch_active(i);
            self.touch = active.then_some(i);
            let pos = if active {
                [input.get_touch_x(i) as f32, input.get_touch_y(i) as f32]
            } else {
                self.pointer
            };
            (pos, prior.is_none(), !active)
        } else {
            (
                [input.mouse_x as f32, input.mouse_y as f32],
                input.is_mouse_button_pressed(0),
                input.is_mouse_button_released(0),
            )
        };
        let (hit, scroll) = f.hit(point);
        self.hover = if slot.is_some() && up { 0 } else { hit };
        if down {
            self.capture = hit;
            self.scroll_capture = scroll;
            self.start_y = point[1];
            self.scrolling = false;
            if hit != 0 {
                self.set_focus(hit);
            }
        }
        self.wants_pointer =
            hit != 0 || scroll != 0 || self.capture != 0 || self.scroll_capture != 0;
        if slot.is_none() && scroll != 0 {
            self.scroll_id = scroll;
            self.scroll_by = -input.consume_mouse_wheel() as f32 * 36.;
        }
        let n = &f.nodes[f.index(self.capture)];
        if n.role == SLIDER && n.focusable() {
            let track = n.track();
            self.drag =
                Some(((point[0] - track.pos[0]) / track.size[0].max(1.)).clamp(0., 1.) as f64);
            self.drag_id = n.id;
        } else if slot.is_some() && self.scroll_capture != 0 && !down {
            self.scrolling |= (point[1] - self.start_y).abs() > 6.;
            if self.scrolling {
                self.capture = 0;
                self.scroll_id = self.scroll_capture;
                self.scroll_by = self.pointer[1] - point[1];
            }
        }
        if up {
            if self.capture != 0 && self.capture == hit {
                self.click = hit;
            }
            self.capture = 0;
            self.scroll_capture = 0;
        }
        self.pointer = point;
    }
}
