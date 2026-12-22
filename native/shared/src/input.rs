//! Platform-agnostic input state.
use crate::input_events::{timestamp, Event, EventQueue, PadEdges, Phase, MOUSE};
const MAX_KEYS: usize = 512;
const MAX_MOUSE_BUTTONS: usize = 8;
pub const GAMEPAD_KIND_UNKNOWN: u8 = 0;
/// A B X Y, as on an Xbox pad.
pub const GAMEPAD_KIND_XBOX: u8 = 1;
/// Cross, circle, square, triangle.
pub const GAMEPAD_KIND_PLAYSTATION: u8 = 2;
/// B A Y X: the Xbox letters with each pair swapped.
pub const GAMEPAD_KIND_NINTENDO: u8 = 3;
/// A pad the platform names but that is none of the above.
pub const GAMEPAD_KIND_OTHER: u8 = 4;
/// The Apple TV's own remote and nothing else: one touch surface on the left stick's axes, its
/// click as A, play/pause as Start. No second stick, no triggers.
pub const GAMEPAD_KIND_REMOTE: u8 = 5;

/// The family of a pad from the name its platform reports (GameController's
/// `productCategory` or `vendorName`, a HID product string).
pub fn classify_gamepad(name: &str) -> u8 {
    let n = name.to_ascii_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| n.contains(w));
    if n.trim().is_empty() {
        GAMEPAD_KIND_UNKNOWN
    } else if has(&[
        "dualsense",
        "dualshock",
        "playstation",
        "sony",
        "ps4",
        "ps5",
    ]) {
        GAMEPAD_KIND_PLAYSTATION
    } else if has(&["xbox", "xinput", "microsoft"]) {
        GAMEPAD_KIND_XBOX
    } else if has(&["switch", "joy-con", "joycon", "nintendo"]) {
        GAMEPAD_KIND_NINTENDO
    } else {
        GAMEPAD_KIND_OTHER
    }
}

const MAX_GAMEPAD_AXES: usize = 8;
const MAX_GAMEPAD_BUTTONS: usize = 16;
const MAX_TOUCH_POINTS: usize = 10;

#[cfg(any(target_vendor = "apple", test))]
pub mod apple_touches;

use crate::pad_extras::PadExtras;

/// Pads after the first (local multiplayer). Pad 0 stays the legacy single-pad
/// state on `InputState` itself, so every id-less call means exactly what it did.
pub const MAX_EXTRA_GAMEPADS: usize = 3;
/// Pad 0 plus the extra pads.
pub const MAX_GAMEPADS: usize = MAX_EXTRA_GAMEPADS + 1;

// The button numbers every platform reports (bit `n` of `PadFrame::buttons`
// is button `n`). Named by position, as on an Xbox pad: `BUTTON_SOUTH` is A
// on Xbox, Cross on PlayStation and B on Nintendo.
pub const BUTTON_SOUTH: usize = 0;
pub const BUTTON_EAST: usize = 1;
pub const BUTTON_WEST: usize = 2;
pub const BUTTON_NORTH: usize = 3;
pub const BUTTON_LEFT_BUMPER: usize = 4;
pub const BUTTON_RIGHT_BUMPER: usize = 5;
/// Back / View / Select / Share / Minus.
pub const BUTTON_BACK: usize = 6;
/// Start / Menu / Options / Plus.
pub const BUTTON_START: usize = 7;
pub const BUTTON_LEFT_STICK: usize = 8;
pub const BUTTON_RIGHT_STICK: usize = 9;
pub const BUTTON_DPAD_UP: usize = 10;
pub const BUTTON_DPAD_DOWN: usize = 11;
pub const BUTTON_DPAD_LEFT: usize = 12;
pub const BUTTON_DPAD_RIGHT: usize = 13;
/// Xbox / PS / Home button, where the platform lets a game read it.
pub const BUTTON_GUIDE: usize = 14;
/// Touchpad click (PlayStation), Capture (Nintendo), Share (Xbox Series).
pub const BUTTON_MISC: usize = 15;

/// One poll of one pad, as a platform backend hands it to `InputState::set_pad`.
/// Axes: 0/1 left stick, 2/3 right stick (x right, y DOWN positive, -1..1),
/// 4/5 left/right trigger (0..1). Unused axes stay 0.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PadFrame {
    pub kind: u8,
    pub axes: [f32; 6],
    /// Bit `n` set = button `n` held (the `BUTTON_*` numbers).
    pub buttons: u16,
}

impl PadFrame {
    pub fn set_button(&mut self, button: usize, held: bool) {
        if button < 16 && held {
            self.buttons |= 1 << button;
        }
    }
}

/// Hands out pad numbers to physical pads: a newly connected pad gets the
/// lowest free number and keeps it until it disconnects. `K` is whatever
/// identifies a pad to the backend (an XInput slot, a device path).
///
/// A released number stays empty until the next poll, and a pad that would
/// get it waits: handed on at once, it would never read as unavailable and the
/// game would not hear that a pad was lost.
pub struct PadSlots<K> {
    owners: [Option<K>; MAX_GAMEPADS],
    released: [bool; MAX_GAMEPADS],
}

impl<K: PartialEq> PadSlots<K> {
    pub const fn new() -> Self {
        Self {
            owners: [None, None, None, None],
            released: [false; MAX_GAMEPADS],
        }
    }
    /// Call first in every poll: numbers released in the last one are free now.
    pub fn begin_poll(&mut self) {
        self.released = [false; MAX_GAMEPADS];
    }
    /// The pad number of `key`, assigning the lowest free one if it has none.
    /// None when all are taken, or when that one was released in this poll
    /// (ask again in the next).
    pub fn claim(&mut self, key: K) -> Option<usize> {
        if let Some(i) = self.owners.iter().position(|o| o.as_ref() == Some(&key)) {
            return Some(i);
        }
        let i = self.owners.iter().position(|o| o.is_none())?;
        if self.released[i] {
            return None;
        }
        self.owners[i] = Some(key);
        Some(i)
    }
    /// Who has each pad number.
    pub fn owners(&self) -> &[Option<K>; MAX_GAMEPADS] {
        &self.owners
    }
    /// Frees `key`'s pad number and returns it.
    pub fn release(&mut self, key: &K) -> Option<usize> {
        let i = self.owners.iter().position(|o| o.as_ref() == Some(key))?;
        self.owners[i] = None;
        self.released[i] = true;
        Some(i)
    }
}

/// A radial dead zone on one stick: inside `dz` reads 0; outside, the
/// distance is rescaled so the edge of the dead zone is 0 (no jump) and full
/// tilt stays 1.
pub fn apply_radial_deadzone(x: f32, y: f32, dz: f32) -> (f32, f32) {
    if dz <= 0.0 {
        return (x, y);
    }
    let mag = (x * x + y * y).sqrt();
    if mag <= dz || dz >= 1.0 {
        return (0.0, 0.0);
    }
    let scale = (((mag - dz) / (1.0 - dz)).min(1.0)) / mag;
    (x * scale, y * scale)
}

/// One more pad: the same axis and button numbering as pad 0.
#[derive(Clone, Copy)]
pub struct ExtraGamepad {
    pub available: bool,
    pub kind: u8,
    axes: [f32; MAX_GAMEPAD_AXES],
    down: [bool; MAX_GAMEPAD_BUTTONS],
    pressed: [bool; MAX_GAMEPAD_BUTTONS],
    released: [bool; MAX_GAMEPAD_BUTTONS],
    prev: [bool; MAX_GAMEPAD_BUTTONS],
    /// Rumble request (low, high, seconds), as `InputState::rumble`.
    pub rumble: [f32; 3],
}

impl ExtraGamepad {
    const EMPTY: Self = Self {
        available: false,
        kind: GAMEPAD_KIND_UNKNOWN,
        axes: [0.0; MAX_GAMEPAD_AXES],
        down: [false; MAX_GAMEPAD_BUTTONS],
        pressed: [false; MAX_GAMEPAD_BUTTONS],
        released: [false; MAX_GAMEPAD_BUTTONS],
        prev: [false; MAX_GAMEPAD_BUTTONS],
        rumble: [0.0; 3],
    };
    /// A poll starts here: everything released, then it sets what is held.
    pub fn reset(&mut self) {
        self.axes = [0.0; MAX_GAMEPAD_AXES];
        self.down = [false; MAX_GAMEPAD_BUTTONS];
    }
    pub fn set_axis(&mut self, axis: usize, value: f32) {
        if axis < MAX_GAMEPAD_AXES {
            self.axes[axis] = value;
        }
    }
    pub fn set_button_down(&mut self, button: usize) {
        if button < MAX_GAMEPAD_BUTTONS {
            self.down[button] = true;
        }
    }
    /// Gone: no buttons held (a release edge follows), nothing available.
    pub fn disconnect(&mut self) {
        self.reset();
        self.available = false;
    }
    fn edges(&mut self) {
        for i in 0..MAX_GAMEPAD_BUTTONS {
            self.pressed[i] = self.down[i] && !self.prev[i];
            self.released[i] = !self.down[i] && self.prev[i];
        }
        self.prev = self.down;
    }
}

pub struct TouchPoint {
    pub x: f64,
    pub y: f64,
    pub active: bool,
}

pub struct InputState {
    pub events: EventQueue,
    pub(crate) edges: [PadEdges; MAX_GAMEPADS],
    keys_pressed: [bool; MAX_KEYS],
    keys_down: [bool; MAX_KEYS],
    keys_released: [bool; MAX_KEYS],
    prev_keys_down: [bool; MAX_KEYS],

    // Injected keys (bloom_inject_key_down/up) are staged here and applied at the
    // top of begin_frame, rather than written straight into keys_down.
    //
    // They HAVE to be, and the reason is the frame order: a real key arrives in
    // poll_events(), which runs BEFORE begin_frame(), so the edge
    // (keys_down && !prev_keys_down) is computed for it. An injected key is set
    // from the game loop — AFTER begin_frame — so end_frame() copied it into
    // prev_keys_down before begin_frame ever got to look at it, and the edge was
    // never computed at all. is_key_down() saw the key; is_key_pressed() never
    // did. That silently made the injection API useless for anything
    // edge-triggered, which is to say every menu and every UI in every game
    // built on this engine.
    pending_key_down: [bool; MAX_KEYS],
    pending_key_up: [bool; MAX_KEYS],

    pub mouse_x: f64,
    pub mouse_y: f64,
    pub mouse_delta_x: f64,
    pub mouse_delta_y: f64,
    prev_mouse_x: f64,
    prev_mouse_y: f64,
    raw_delta_x: f64,
    raw_delta_y: f64,
    /// Scroll wheel accumulator. Platform event loops call `accumulate_mouse_wheel`
    /// when a scroll event arrives; games/editors call `consume_mouse_wheel` once
    /// per frame to read the total delta (and reset it to 0).
    mouse_wheel_y: f64,
    /// Digital Crown rotation accumulator (watchOS). Platforms push rotation
    /// deltas via `accumulate_crown_rotation`; games call `consume_crown_rotation`
    /// once per frame. Units are radians, positive = clockwise (away from user).
    crown_rotation: f64,
    /// Character input ring buffer for text-entry support (E3b). Platform
    /// event loops push Unicode codepoints here on key-down; editors pop them
    /// one at a time via `pop_char`.
    char_queue: [u32; 32],
    char_queue_head: usize,
    char_queue_tail: usize,
    /// Cursor shape requested by the editor. The platform event loop polls
    /// this and applies the appropriate native cursor.
    /// 0=default, 1=hand, 2=move, 3=text, 4=resize_h, 5=resize_v, 6=crosshair
    pub cursor_shape: u32,
    pub cursor_disabled: bool,
    mouse_pressed: [bool; MAX_MOUSE_BUTTONS],
    mouse_down: [bool; MAX_MOUSE_BUTTONS],
    mouse_released: [bool; MAX_MOUSE_BUTTONS],
    prev_mouse_down: [bool; MAX_MOUSE_BUTTONS],
    // A press / release seen since the last begin_frame. iOS delivers touches
    // (synthesized into mouse button 0) on the UI thread while the game thread
    // renders, so a whole tap can start and end between two begin_frames;
    // these latches keep its edges for the next frame to report.
    mouse_press_latch: [bool; MAX_MOUSE_BUTTONS],
    mouse_release_latch: [bool; MAX_MOUSE_BUTTONS],

    // Gamepad
    pub gamepad_available: bool,
    gamepad_axes: [f32; MAX_GAMEPAD_AXES],
    gamepad_buttons_down: [bool; MAX_GAMEPAD_BUTTONS],
    gamepad_buttons_pressed: [bool; MAX_GAMEPAD_BUTTONS],
    gamepad_buttons_released: [bool; MAX_GAMEPAD_BUTTONS],
    prev_gamepad_buttons: [bool; MAX_GAMEPAD_BUTTONS],
    pub gamepad_axis_count: usize,
    /// What family the connected pad is, for drawing the right button
    /// glyphs: one of the `GAMEPAD_KIND_*` values. 0 where the platform
    /// cannot say (Android).
    pub gamepad_kind: u8,
    /// EN-031 rumble: (low-frequency motor, high-frequency motor, seconds
    /// left), all 0 = motors off. The FFI writes this; each platform's input
    /// poll drives its own vibration API from it and decrements the timer.
    /// Keeping the *state* shared and only the driving per-platform is what
    /// stops the six platform crates from drifting again.
    pub rumble: [f32; 3],
    /// Pads 1..=MAX_EXTRA_GAMEPADS (pad 0 is the fields above).
    pub extra_pads: [ExtraGamepad; MAX_EXTRA_GAMEPADS],
    /// Lights, trigger effects, motion and touchpad, by pad number (`pad_extras`). A pad that leaves takes
    /// its requests along.
    pub pad_extras: [PadExtras; MAX_GAMEPADS],
    /// Radial stick dead zone applied when axes 0..=3 are read (0 = raw).
    pub gamepad_deadzone: f32,
    /// Pad availability at the last begin_frame, and the edges it produced.
    prev_pad_available: [bool; MAX_GAMEPADS],
    pad_connected: [bool; MAX_GAMEPADS],
    pad_disconnected: [bool; MAX_GAMEPADS],

    // Touch
    pub touch_points: [TouchPoint; MAX_TOUCH_POINTS],
    pub touch_count: usize,
    // Release-deferral: an ACTION_UP that arrives in the same frame as its
    // ACTION_DOWN would otherwise zero out `touch_count` before the game has a
    // chance to poll. Mark the slot here instead and clear at end_frame, so a
    // fast tap is still visible for one full frame.
    touch_pending_release: [bool; MAX_TOUCH_POINTS],

    // OS key auto-repeat, surfaced as its OWN edge (isKeyRepeated) so that
    // isKeyPressed semantics never change for games — a held jump key must
    // not machine-gun. Text/caret navigation (arrows, Home/End, Delete) is
    // what consumes these. The platform layer queues repeats as they arrive;
    // begin_frame publishes them for exactly one frame.
    keys_repeated: [bool; MAX_KEYS],
    repeat_pending: [bool; MAX_KEYS],
}

impl InputState {
    pub fn new() -> Self {
        const EMPTY_TOUCH: TouchPoint = TouchPoint {
            x: 0.0,
            y: 0.0,
            active: false,
        };
        Self {
            events: Default::default(),
            edges: Default::default(),
            keys_pressed: [false; MAX_KEYS],
            keys_down: [false; MAX_KEYS],
            keys_released: [false; MAX_KEYS],
            prev_keys_down: [false; MAX_KEYS],
            pending_key_down: [false; MAX_KEYS],
            pending_key_up: [false; MAX_KEYS],
            mouse_x: 0.0,
            mouse_y: 0.0,
            mouse_delta_x: 0.0,
            mouse_delta_y: 0.0,
            prev_mouse_x: 0.0,
            prev_mouse_y: 0.0,
            raw_delta_x: 0.0,
            raw_delta_y: 0.0,
            mouse_wheel_y: 0.0,
            crown_rotation: 0.0,
            char_queue: [0; 32],
            char_queue_head: 0,
            char_queue_tail: 0,
            cursor_shape: 0,
            cursor_disabled: false,
            mouse_pressed: [false; MAX_MOUSE_BUTTONS],
            mouse_down: [false; MAX_MOUSE_BUTTONS],
            mouse_released: [false; MAX_MOUSE_BUTTONS],
            prev_mouse_down: [false; MAX_MOUSE_BUTTONS],
            mouse_press_latch: [false; MAX_MOUSE_BUTTONS],
            mouse_release_latch: [false; MAX_MOUSE_BUTTONS],
            gamepad_available: false,
            gamepad_axes: [0.0; MAX_GAMEPAD_AXES],
            gamepad_buttons_down: [false; MAX_GAMEPAD_BUTTONS],
            gamepad_buttons_pressed: [false; MAX_GAMEPAD_BUTTONS],
            gamepad_buttons_released: [false; MAX_GAMEPAD_BUTTONS],
            prev_gamepad_buttons: [false; MAX_GAMEPAD_BUTTONS],
            gamepad_axis_count: 0,
            gamepad_kind: GAMEPAD_KIND_UNKNOWN,
            rumble: [0.0; 3],
            extra_pads: [ExtraGamepad::EMPTY; MAX_EXTRA_GAMEPADS],
            pad_extras: [PadExtras::default(); MAX_GAMEPADS],
            gamepad_deadzone: 0.0,
            prev_pad_available: [false; MAX_GAMEPADS],
            pad_connected: [false; MAX_GAMEPADS],
            pad_disconnected: [false; MAX_GAMEPADS],
            touch_points: [EMPTY_TOUCH; MAX_TOUCH_POINTS],
            touch_count: 0,
            touch_pending_release: [false; MAX_TOUCH_POINTS],
            keys_repeated: [false; MAX_KEYS],
            repeat_pending: [false; MAX_KEYS],
        }
    }

    /// Platform layer: an OS auto-repeat arrived for `key`. Published as a
    /// one-frame isKeyRepeated edge by the next begin_frame.
    pub fn queue_key_repeat(&mut self, key: usize) {
        if key < MAX_KEYS {
            self.events.push(Event::Repeat(key));
            self.repeat_pending[key] = true;
        }
    }

    pub fn is_key_repeated(&self, key: usize) -> bool {
        key < MAX_KEYS && self.keys_repeated[key]
    }

    pub fn begin_frame(&mut self) {
        // Apply injected keys BEFORE the edge computation below, so an injection
        // made during the previous frame reads exactly like a real key press:
        // down this frame, not-down last frame => keys_pressed. See the note on
        // pending_key_down.
        for i in 0..MAX_KEYS {
            if self.pending_key_down[i] {
                self.keys_down[i] = true;
                self.pending_key_down[i] = false;
            }
            if self.pending_key_up[i] {
                self.keys_down[i] = false;
                self.pending_key_up[i] = false;
            }
        }
        if self.cursor_disabled {
            self.mouse_delta_x = self.raw_delta_x;
            self.mouse_delta_y = self.raw_delta_y;
            self.raw_delta_x = 0.0;
            self.raw_delta_y = 0.0;
        } else {
            self.mouse_delta_x = self.mouse_x - self.prev_mouse_x;
            self.mouse_delta_y = self.mouse_y - self.prev_mouse_y;
        }
        for i in 0..MAX_KEYS {
            self.keys_pressed[i] = self.keys_down[i] && !self.prev_keys_down[i];
            self.keys_released[i] = !self.keys_down[i] && self.prev_keys_down[i];
            self.keys_repeated[i] = self.repeat_pending[i];
            self.repeat_pending[i] = false;
        }
        for i in 0..MAX_MOUSE_BUTTONS {
            self.mouse_pressed[i] =
                (self.mouse_down[i] && !self.prev_mouse_down[i]) || self.mouse_press_latch[i];
            self.mouse_released[i] =
                (!self.mouse_down[i] && self.prev_mouse_down[i]) || self.mouse_release_latch[i];
            self.mouse_press_latch[i] = false;
            self.mouse_release_latch[i] = false;
        }
        // The state these edges were computed from is the previous state for
        // the next frame. Taking it here rather than in end_frame matters when
        // input arrives from another thread (iOS touches): a change landing
        // between begin_frame and end_frame was otherwise copied into prev_*
        // without any frame ever reporting its edge, so a released finger never
        // produced a release and a tap never produced a click.
        self.prev_keys_down = self.keys_down;
        self.prev_mouse_down = self.mouse_down;
        // Pad 0's edges compare against the previous state, so take the copy
        // only AFTER computing them: taken first, `prev == down` and
        // isGamepadButtonPressed / Released could never be true.
        for i in 0..MAX_GAMEPAD_BUTTONS {
            self.gamepad_buttons_pressed[i] =
                self.gamepad_buttons_down[i] && !self.prev_gamepad_buttons[i];
            self.gamepad_buttons_released[i] =
                !self.gamepad_buttons_down[i] && self.prev_gamepad_buttons[i];
        }
        self.prev_gamepad_buttons = self.gamepad_buttons_down;
        for pad in self.extra_pads.iter_mut() {
            pad.edges();
        }
        for p in 0..MAX_GAMEPADS {
            let now = self.is_gamepad_available_at(p);
            self.pad_connected[p] = now && !self.prev_pad_available[p];
            self.pad_disconnected[p] = !now && self.prev_pad_available[p];
            self.prev_pad_available[p] = now;
        }
        self.events.begin_frame();
    }

    pub fn end_frame(&mut self) {
        self.prev_mouse_x = self.mouse_x;
        self.prev_mouse_y = self.mouse_y;
        let mut flushed = false;
        for i in 0..MAX_TOUCH_POINTS {
            if self.touch_pending_release[i] {
                self.touch_points[i].active = false;
                self.touch_pending_release[i] = false;
                flushed = true;
            }
        }
        if flushed {
            self.touch_count = self.touch_points.iter().filter(|t| t.active).count();
        }
    }

    // Keyboard
    /// Real key events, delivered from the platform's message pump. These run
    /// before begin_frame(), so writing keys_down directly is correct here.
    pub fn set_key_down(&mut self, key: usize) {
        if key < MAX_KEYS {
            if !self.keys_down[key] {
                self.events.push(Event::Key(key, true));
            }
            self.keys_down[key] = true;
        }
    }
    pub fn set_key_up(&mut self, key: usize) {
        if key < MAX_KEYS {
            if self.keys_down[key] {
                self.events.push(Event::Key(key, false));
            }
            self.keys_down[key] = false;
        }
    }

    /// Synthetic key events (bloom_inject_key_down/up), which callers raise from
    /// inside the game loop. Staged, not written — see pending_key_down.
    pub fn inject_key_down(&mut self, key: usize) {
        if key < MAX_KEYS {
            self.events.push(Event::Key(key, true));
            self.pending_key_down[key] = true;
            self.pending_key_up[key] = false;
        }
    }
    pub fn inject_key_up(&mut self, key: usize) {
        if key < MAX_KEYS {
            self.events.push(Event::Key(key, false));
            self.pending_key_up[key] = true;
            self.pending_key_down[key] = false;
        }
    }

    pub fn is_key_pressed(&self, key: usize) -> bool {
        key < MAX_KEYS && self.keys_pressed[key]
    }
    pub fn is_key_down(&self, key: usize) -> bool {
        key < MAX_KEYS && self.keys_down[key]
    }
    pub fn is_key_released(&self, key: usize) -> bool {
        key < MAX_KEYS && self.keys_released[key]
    }

    // Mouse
    pub fn set_mouse_position(&mut self, x: f64, y: f64) {
        self.pointer(MOUSE, Phase::Move, x, y);
        self.mouse_x = x;
        self.mouse_y = y;
    }
    pub fn accumulate_mouse_delta(&mut self, dx: f64, dy: f64) {
        self.raw_delta_x += dx;
        self.raw_delta_y += dy;
    }
    pub fn clear_mouse_delta(&mut self) {
        self.raw_delta_x = 0.0;
        self.raw_delta_y = 0.0;
        self.mouse_delta_x = 0.0;
        self.mouse_delta_y = 0.0;
    }
    pub fn accumulate_mouse_wheel(&mut self, dy: f64) {
        self.events
            .push(Event::Wheel([self.mouse_x as f32, self.mouse_y as f32], dy));
        self.mouse_wheel_y += dy;
    }
    /// Returns the accumulated scroll delta since the last call, and resets it.
    /// Games/editors call this once per frame.
    pub fn consume_mouse_wheel(&mut self) -> f64 {
        let v = self.mouse_wheel_y;
        self.mouse_wheel_y = 0.0;
        v
    }
    /// Push a Unicode codepoint into the character input queue. Called by
    /// platform event loops when a key-down event produces a printable char.
    pub fn push_char(&mut self, c: u32) {
        self.events.push(Event::Character(c));
        let next = (self.char_queue_head + 1) % self.char_queue.len();
        if next != self.char_queue_tail {
            self.char_queue[self.char_queue_head] = c;
            self.char_queue_head = next;
        }
        // If the queue is full, silently drop the character.
    }

    /// Pop the next queued character. Returns 0 when the queue is empty.
    /// Called once per frame by the editor's text-input widget.
    pub fn pop_char(&mut self) -> u32 {
        if self.char_queue_tail == self.char_queue_head {
            return 0;
        }
        let c = self.char_queue[self.char_queue_tail];
        self.char_queue_tail = (self.char_queue_tail + 1) % self.char_queue.len();
        c
    }

    pub fn set_mouse_button_down(&mut self, button: usize) {
        if button < MAX_MOUSE_BUTTONS {
            if !self.mouse_down[button] {
                self.pointer(MOUSE + button, Phase::Down, self.mouse_x, self.mouse_y);
                self.mouse_press_latch[button] = true;
            }
            self.mouse_down[button] = true;
        }
    }
    pub fn set_mouse_button_up(&mut self, button: usize) {
        if button < MAX_MOUSE_BUTTONS {
            if self.mouse_down[button] {
                self.pointer(MOUSE + button, Phase::Up, self.mouse_x, self.mouse_y);
                self.mouse_release_latch[button] = true;
            }
            self.mouse_down[button] = false;
        }
    }

    pub fn is_mouse_button_pressed(&self, button: usize) -> bool {
        button < MAX_MOUSE_BUTTONS && self.mouse_pressed[button]
    }
    pub fn is_mouse_button_down(&self, button: usize) -> bool {
        button < MAX_MOUSE_BUTTONS && self.mouse_down[button]
    }
    pub fn is_mouse_button_released(&self, button: usize) -> bool {
        button < MAX_MOUSE_BUTTONS && self.mouse_released[button]
    }

    // Gamepad
    pub fn set_gamepad_axis(&mut self, axis: usize, value: f32) {
        if axis < MAX_GAMEPAD_AXES {
            self.gamepad_axes[axis] = value;
            self.pad_edges(0, timestamp());
        }
    }
    pub fn set_gamepad_button_down(&mut self, button: usize) {
        if button < MAX_GAMEPAD_BUTTONS {
            self.gamepad_buttons_down[button] = true;
            self.pad_edges(0, timestamp());
        }
    }
    pub fn set_gamepad_button_up(&mut self, button: usize) {
        if button < MAX_GAMEPAD_BUTTONS {
            self.gamepad_buttons_down[button] = false;
            self.pad_edges(0, timestamp());
        }
    }

    /// Clear polled gamepad axes + buttons at the top of a hardware poll.
    /// A poller only ever SETS the currently-pressed buttons/axes, so without
    /// this a released button would stay `down` forever (begin_frame does not
    /// reset gamepad state — the edge detector reads down-vs-prev). Call this
    /// once per poll, only when a real controller is present, so it never
    /// clobbers the inject path on frames with no pad connected.
    pub fn reset_gamepad(&mut self) {
        self.gamepad_axes = [0.0; MAX_GAMEPAD_AXES];
        self.gamepad_buttons_down = [false; MAX_GAMEPAD_BUTTONS];
    }

    pub fn is_gamepad_available(&self) -> bool {
        self.gamepad_available
    }
    pub fn get_gamepad_axis(&self, axis: usize) -> f32 {
        if axis < MAX_GAMEPAD_AXES {
            Self::shaped_axis(&self.gamepad_axes, axis, self.gamepad_deadzone)
        } else {
            0.0
        }
    }
    /// Axis `axis` of `axes` with the stick dead zone applied (sticks only).
    fn shaped_axis(axes: &[f32; MAX_GAMEPAD_AXES], axis: usize, dz: f32) -> f32 {
        if axis >= 4 || dz <= 0.0 {
            return axes[axis];
        }
        let base = axis & !1;
        let (x, y) = apply_radial_deadzone(axes[base], axes[base + 1], dz);
        if axis == base {
            x
        } else {
            y
        }
    }
    pub fn is_gamepad_button_pressed(&self, button: usize) -> bool {
        button < MAX_GAMEPAD_BUTTONS && self.gamepad_buttons_pressed[button]
    }
    pub fn is_gamepad_button_down(&self, button: usize) -> bool {
        button < MAX_GAMEPAD_BUTTONS && self.gamepad_buttons_down[button]
    }
    pub fn is_gamepad_button_released(&self, button: usize) -> bool {
        button < MAX_GAMEPAD_BUTTONS && self.gamepad_buttons_released[button]
    }
    pub fn get_gamepad_axis_count(&self) -> usize {
        self.gamepad_axis_count
    }

    // Several pads: `pad` 0 is the legacy state above, 1..=3 the extra pads.
    pub fn gamepad_count(&self) -> usize {
        (self.gamepad_available as usize) + self.extra_pads.iter().filter(|p| p.available).count()
    }
    pub fn is_gamepad_available_at(&self, pad: usize) -> bool {
        match pad {
            0 => self.gamepad_available,
            p if p <= MAX_EXTRA_GAMEPADS => self.extra_pads[p - 1].available,
            _ => false,
        }
    }
    pub fn gamepad_kind_at(&self, pad: usize) -> u8 {
        match pad {
            0 if self.gamepad_available => self.gamepad_kind,
            p if p >= 1 && p <= MAX_EXTRA_GAMEPADS && self.extra_pads[p - 1].available => {
                self.extra_pads[p - 1].kind
            }
            _ => GAMEPAD_KIND_UNKNOWN,
        }
    }
    pub fn gamepad_axis_at(&self, pad: usize, axis: usize) -> f32 {
        match pad {
            0 => self.get_gamepad_axis(axis),
            p if p <= MAX_EXTRA_GAMEPADS && axis < MAX_GAMEPAD_AXES => {
                Self::shaped_axis(&self.extra_pads[p - 1].axes, axis, self.gamepad_deadzone)
            }
            _ => 0.0,
        }
    }
    pub fn gamepad_button_down_at(&self, pad: usize, button: usize) -> bool {
        match pad {
            0 => self.is_gamepad_button_down(button),
            p if p <= MAX_EXTRA_GAMEPADS && button < MAX_GAMEPAD_BUTTONS => {
                self.extra_pads[p - 1].down[button]
            }
            _ => false,
        }
    }
    pub fn gamepad_button_pressed_at(&self, pad: usize, button: usize) -> bool {
        match pad {
            0 => self.is_gamepad_button_pressed(button),
            p if p <= MAX_EXTRA_GAMEPADS && button < MAX_GAMEPAD_BUTTONS => {
                self.extra_pads[p - 1].pressed[button]
            }
            _ => false,
        }
    }
    pub fn gamepad_button_released_at(&self, pad: usize, button: usize) -> bool {
        match pad {
            0 => self.is_gamepad_button_released(button),
            p if p <= MAX_EXTRA_GAMEPADS && button < MAX_GAMEPAD_BUTTONS => {
                self.extra_pads[p - 1].released[button]
            }
            _ => false,
        }
    }

    /// True on the one frame pad `pad` became connected / disconnected.
    pub fn gamepad_connected_at(&self, pad: usize) -> bool {
        pad < MAX_GAMEPADS && self.pad_connected[pad]
    }
    pub fn gamepad_disconnected_at(&self, pad: usize) -> bool {
        pad < MAX_GAMEPADS && self.pad_disconnected[pad]
    }

    /// The one way a platform backend reports a pad: call once per poll for
    /// each pad it owns, `Some(frame)` while connected, `None` when not.
    /// Pad 0 is the id-less state, 1..=3 the extra pads. Disconnecting
    /// releases every held button (so a release edge follows); a frame with no
    /// pad 0 never touches the injected state.
    pub fn set_pad(&mut self, pad: usize, frame: Option<&PadFrame>) {
        let now = timestamp();
        // Extras end with their pad: when it goes, and when one of another kind takes its place. (Not
        // while there is none, which would wipe injected ones.)
        let other = frame.is_none_or(|f| f.kind != self.gamepad_kind_at(pad));
        if self.is_gamepad_available_at(pad) && other {
            self.pad_extras[pad] = PadExtras::default();
        }
        match (pad, frame) {
            (0, Some(f)) => {
                self.reset_gamepad();
                self.gamepad_available = true;
                self.gamepad_kind = f.kind;
                for (i, v) in f.axes.iter().enumerate() {
                    self.gamepad_axes[i] = *v;
                }
                self.gamepad_axis_count = f.axes.len();
                for b in 0..16 {
                    self.gamepad_buttons_down[b] = f.buttons & (1 << b) != 0;
                }
            }
            (0, None) => {
                if self.gamepad_available {
                    self.reset_gamepad();
                }
                self.gamepad_available = false;
                // A pad that takes this number next must not inherit a buzz.
                self.rumble = [0.0; 3];
            }
            (p, Some(f)) if p <= MAX_EXTRA_GAMEPADS => {
                let e = &mut self.extra_pads[p - 1];
                e.reset();
                e.available = true;
                e.kind = f.kind;
                for (i, v) in f.axes.iter().enumerate() {
                    e.axes[i] = *v;
                }
                for b in 0..16 {
                    e.down[b] = f.buttons & (1 << b) != 0;
                }
            }
            (p, None) if p <= MAX_EXTRA_GAMEPADS => {
                self.extra_pads[p - 1].disconnect();
                self.extra_pads[p - 1].rumble = [0.0; 3];
            }
            _ => {}
        }
        self.pad_edges(pad, now);
    }

    /// Android's one-frame tap extension belongs only to the polling API.
    /// The queue already saw the actual press and release.
    pub(crate) fn latch_pad_taps(&mut self, pad: usize, tapped: u16) {
        let buttons = if pad == 0 {
            &mut self.gamepad_buttons_down
        } else {
            &mut self.extra_pads[pad - 1].down
        };
        for (i, button) in buttons.iter_mut().enumerate() {
            *button |= tapped & (1 << i) != 0;
        }
    }

    /// The extras of pad `pad` for the game; those of no pad for a number out of range.
    pub fn pad_extras_at(&self, pad: usize) -> PadExtras {
        self.pad_extras.get(pad).copied().unwrap_or_default()
    }

    /// The rumble request (low, high, seconds left) of pad `pad`, for the
    /// backend that drives its motors.
    pub fn pad_rumble_mut(&mut self, pad: usize) -> Option<&mut [f32; 3]> {
        match pad {
            0 => Some(&mut self.rumble),
            p if p <= MAX_EXTRA_GAMEPADS => Some(&mut self.extra_pads[p - 1].rumble),
            _ => None,
        }
    }

    // Touch
    pub fn set_touch(&mut self, index: usize, x: f64, y: f64, active: bool) {
        if index < MAX_TOUCH_POINTS {
            let was = self.touch_points[index].active && !self.touch_pending_release[index];
            if active || was {
                self.pointer(
                    index,
                    if !active {
                        Phase::Up
                    } else if was {
                        Phase::Move
                    } else {
                        Phase::Down
                    },
                    x,
                    y,
                );
            }
            self.touch_points[index] = TouchPoint { x, y, active };
            if active {
                self.touch_pending_release[index] = false;
            }
            self.touch_count = self.touch_points.iter().filter(|t| t.active).count();
        }
    }
    /// Deferred release: keeps the slot active for the current frame and
    /// clears it at `end_frame`. Call from platform event loops on ACTION_UP
    /// so a DOWN+UP that falls inside one frame remains visible to the game.
    pub fn release_touch(&mut self, index: usize, x: f64, y: f64) {
        if index < MAX_TOUCH_POINTS {
            self.pointer(index, Phase::Up, x, y);
            self.touch_points[index].x = x;
            self.touch_points[index].y = y;
            self.touch_pending_release[index] = true;
        }
    }
    pub fn get_touch_x(&self, index: usize) -> f64 {
        if index < MAX_TOUCH_POINTS {
            self.touch_points[index].x
        } else {
            0.0
        }
    }
    pub fn get_touch_y(&self, index: usize) -> f64 {
        if index < MAX_TOUCH_POINTS {
            self.touch_points[index].y
        } else {
            0.0
        }
    }
    pub fn get_touch_count(&self) -> usize {
        self.touch_count
    }
    /// Whether touch *slot* `index` currently holds a live finger.
    ///
    /// `get_touch_count` counts active fingers, but `touch_points` is indexed
    /// by slot, and slots go sparse as soon as a finger lifts out of order
    /// (lift slot 0 while slot 1 is still held → count == 1, live finger at
    /// slot 1). Scanning `0..get_touch_count()` therefore reads a released
    /// slot's stale coordinates as if they were a live touch. Games that track
    /// per-finger state must iterate `0..MAX_TOUCH_POINTS` and skip slots this
    /// returns false for.
    pub fn is_touch_active(&self, index: usize) -> bool {
        index < MAX_TOUCH_POINTS && self.touch_points[index].active
    }
    pub fn max_touch_points(&self) -> usize {
        MAX_TOUCH_POINTS
    }

    // Digital Crown (watchOS)
    pub fn accumulate_crown_rotation(&mut self, delta: f64) {
        self.crown_rotation += delta;
    }
    pub fn consume_crown_rotation(&mut self) -> f64 {
        let v = self.crown_rotation;
        self.crown_rotation = 0.0;
        v
    }

    // Any input
    pub fn is_any_input_pressed(&self) -> bool {
        self.keys_pressed.iter().any(|&k| k)
            || self.mouse_pressed.iter().any(|&m| m)
            || self.gamepad_buttons_pressed.iter().any(|&g| g)
            || self.touch_count > 0
    }
}

#[cfg(test)]
mod gamepad_kind_tests {
    use super::*;

    #[test]
    fn pads_are_classified_by_the_name_the_platform_gives() {
        assert_eq!(classify_gamepad("DualSense"), GAMEPAD_KIND_PLAYSTATION);
        assert_eq!(classify_gamepad("DualShock 4"), GAMEPAD_KIND_PLAYSTATION);
        assert_eq!(classify_gamepad("Xbox One"), GAMEPAD_KIND_XBOX);
        assert_eq!(
            classify_gamepad("Xbox Wireless Controller"),
            GAMEPAD_KIND_XBOX
        );
        assert_eq!(
            classify_gamepad("Switch Pro Controller"),
            GAMEPAD_KIND_NINTENDO
        );
        assert_eq!(
            classify_gamepad("Nintendo Switch Joy-Con (L/R)"),
            GAMEPAD_KIND_NINTENDO
        );
        assert_eq!(classify_gamepad("MFi"), GAMEPAD_KIND_OTHER);
        assert_eq!(classify_gamepad("  "), GAMEPAD_KIND_UNKNOWN);
    }
}

#[cfg(test)]
mod pad0_edge_tests {
    use super::*;

    #[test]
    fn pad_zero_reports_press_and_release_edges() {
        let mut inp = InputState::new();
        inp.gamepad_available = true;
        inp.set_gamepad_button_down(0);
        inp.begin_frame();
        assert!(inp.is_gamepad_button_pressed(0));
        inp.end_frame();
        inp.begin_frame();
        assert!(!inp.is_gamepad_button_pressed(0));
        assert!(inp.is_gamepad_button_down(0));
        inp.end_frame();
        inp.set_gamepad_button_up(0);
        inp.begin_frame();
        assert!(inp.is_gamepad_button_released(0));
    }
}

#[cfg(test)]
mod pad_contract_tests {
    use super::*;

    fn frame(buttons: u16, lx: f32) -> PadFrame {
        PadFrame {
            kind: GAMEPAD_KIND_PLAYSTATION,
            axes: [lx, 0.0, 0.0, 0.0, 0.0, 0.0],
            buttons,
        }
    }

    #[test]
    fn set_pad_feeds_pad_zero_and_extra_pads_alike() {
        let mut inp = InputState::new();
        for p in 0..MAX_GAMEPADS {
            inp.set_pad(p, Some(&frame(1 << BUTTON_SOUTH, 0.5)));
        }
        inp.begin_frame();
        assert_eq!(inp.gamepad_count(), 4);
        for p in 0..MAX_GAMEPADS {
            assert!(inp.gamepad_button_pressed_at(p, BUTTON_SOUTH));
            assert!(inp.gamepad_button_down_at(p, BUTTON_SOUTH));
            assert!(!inp.gamepad_button_down_at(p, BUTTON_EAST));
            assert_eq!(inp.gamepad_axis_at(p, 0), 0.5);
            assert_eq!(inp.gamepad_kind_at(p), GAMEPAD_KIND_PLAYSTATION);
            assert!(inp.gamepad_connected_at(p));
        }
        inp.end_frame();
        inp.begin_frame();
        assert!(!inp.gamepad_connected_at(0));
        assert!(!inp.gamepad_button_pressed_at(0, BUTTON_SOUTH));
    }

    #[test]
    fn unplugging_with_a_button_held_releases_it_and_reports_the_disconnect() {
        let mut inp = InputState::new();
        inp.set_pad(0, Some(&frame(1 << BUTTON_GUIDE, 0.0)));
        inp.set_pad(2, Some(&frame(1 << BUTTON_MISC, 0.0)));
        inp.begin_frame();
        inp.end_frame();
        inp.set_pad(0, None);
        inp.set_pad(2, None);
        inp.begin_frame();
        assert!(inp.gamepad_button_released_at(0, BUTTON_GUIDE));
        assert!(inp.gamepad_button_released_at(2, BUTTON_MISC));
        assert!(inp.gamepad_disconnected_at(0));
        assert!(inp.gamepad_disconnected_at(2));
        assert!(!inp.is_gamepad_available_at(2));
    }

    #[test]
    fn extras_end_with_their_pad_and_injected_ones_stay() {
        use crate::pad_extras::{ExtrasFrame, PadOutputs, FEATURE_LIGHT};
        let lit = ExtrasFrame {
            features: FEATURE_LIGHT,
            ..Default::default()
        };
        for pad in [0, 2] {
            let mut inp = InputState::new();
            inp.set_pad(pad, Some(&frame(0, 0.0)));
            inp.pad_extras[pad].report(&lit, 0.0);
            inp.pad_extras[pad].set_light(1.0, 2.0, 3.0);
            inp.set_pad(pad, Some(&frame(1, 0.5)));
            assert_eq!(inp.pad_extras[pad].outputs().light, Some([1, 2, 3]));
            inp.set_pad(pad, None);
            assert_eq!(*inp.pad_extras[pad].outputs(), PadOutputs::default());
            assert_eq!(inp.pad_extras_at(pad).features(), 0);
            // reconnected: nothing is inherited
            inp.set_pad(pad, Some(&frame(0, 0.0)));
            inp.pad_extras[pad].report(&lit, 0.0);
            assert_eq!(inp.pad_extras[pad].outputs().light, None);
        }
        let mut inp = InputState::new();
        inp.pad_extras[0].inject_touch(0, 0.5, 0.5, true);
        inp.set_pad(0, None);
        assert_eq!(inp.pad_extras_at(0).touch_count(), 1);
        assert_eq!(inp.pad_extras_at(usize::MAX).touch_count(), 0);
    }

    #[test]
    fn pad_slots_hand_out_the_lowest_free_number_and_keep_it() {
        let mut slots = PadSlots::new();
        assert_eq!(slots.claim("xinput1"), Some(0));
        assert_eq!(slots.claim("dualsense"), Some(1));
        assert_eq!(slots.claim("xinput1"), Some(0));
        assert_eq!(slots.release(&"xinput1"), Some(0));
        assert_eq!(slots.claim("dualsense"), Some(1));
        // Not in the poll that lost the pad, and no other number instead.
        assert_eq!(slots.claim("ds4"), None);
        slots.begin_poll();
        assert_eq!(slots.claim("ds4"), Some(0));
        assert_eq!(slots.claim("a"), Some(2));
        assert_eq!(slots.claim("b"), Some(3));
        assert_eq!(slots.claim("c"), None);
        assert_eq!(slots.release(&"zzz"), None);
    }

    #[test]
    fn no_pad_zero_leaves_injected_input_alone() {
        let mut inp = InputState::new();
        inp.set_gamepad_axis(0, 0.7);
        inp.set_pad(0, None);
        assert_eq!(inp.get_gamepad_axis(0), 0.7);
    }

    #[test]
    fn dead_zone_is_radial_rescaled_and_off_by_default() {
        let mut inp = InputState::new();
        inp.set_pad(1, Some(&frame(0, 0.1)));
        assert_eq!(inp.gamepad_axis_at(1, 0), 0.1);
        inp.gamepad_deadzone = 0.2;
        assert_eq!(inp.gamepad_axis_at(1, 0), 0.0);
        inp.set_pad(1, Some(&frame(0, 1.0)));
        assert!((inp.gamepad_axis_at(1, 0) - 1.0).abs() < 1e-6);
        inp.set_pad(1, Some(&frame(0, 0.6)));
        assert!((inp.gamepad_axis_at(1, 0) - 0.5).abs() < 1e-6);
        // Triggers are never dead-zoned.
        let mut f = frame(0, 0.0);
        f.axes[4] = 0.1;
        inp.set_pad(1, Some(&f));
        assert_eq!(inp.gamepad_axis_at(1, 4), 0.1);
    }
}
