//! Rumble for GameController pads (macOS, iOS, tvOS): a pad's request (`InputState::pad_rumble_mut`) played on
//! the pad's own haptics (`GCController.haptics`, Core Haptics). A pad with left and right handle haptics,
//! as DualSense and Xbox pads have, plays the low motor on the left and the high one on the right; a pad
//! with one locality plays the stronger of the two. A pad without haptics (the Siri Remote, older pads)
//! plays nothing.
//!
//! `frame`, from `apple_pads::poll_pads_and` once a frame, works out what changed (`Motors`, tested
//! without a pad) and does nothing more while no pad is asked to rumble. A change goes to a thread of its
//! own, which owns the haptic engines: starting one can take tens of milliseconds, and the frame never
//! waits for it. An engine the system stopped (the app went to the background) is started again on the
//! next change.
//!
//! An engine may also refuse to start at all: on some Macs the system's haptics service is out of reach
//! (NSCocoaErrorDomain 4097). The error is logged once per pad. On macOS a PlayStation pad's rumble then goes
//! over HID (`over_hid`; `native/macos/src/hid_pads_rumble.rs`), and GameController isn't asked again
//! before the pad connects anew: each try costs time, and the two must never play together.
//!
//! Core Haptics and its names are looked up at run time, as GameController's are (`apple_pads.rs`): no
//! framework is linked, and where it is missing nothing rumbles.

use crate::hid_pads::HidPadModel;
use crate::input::InputState;
use crate::pad_hid_match::{model_named, Listed};
use objc2::msg_send;
use objc2::rc::{Allocated, Retained};
use objc2::runtime::{AnyClass, AnyObject, Bool};
use std::collections::HashMap;
use std::ffi::{c_void, CStr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Mutex;
use std::time::Instant;

/// What the haptics thread is told.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Change {
    /// Play `low` and `high` (0..255) on `controller` (a GCController's address). `first`: the thread
    /// has not heard of it before (it is retained for the thread then).
    Set {
        controller: usize,
        low: u8,
        high: u8,
        first: bool,
    },
    /// The controller has no number any more: stop, and let it go.
    Forget { controller: usize },
}

/// The levels last sent, by controller.
#[derive(Default)]
pub(crate) struct Motors {
    sent: Vec<(usize, (u8, u8))>,
}

impl Motors {
    /// The levels asked for now, of the `chosen` controllers.
    fn levels_of(&self, chosen: &[usize]) -> Vec<(usize, (u8, u8))> {
        let sent = self.sent.iter().copied();
        sent.filter(|(controller, _)| chosen.contains(controller))
            .collect()
    }

    /// One frame: `numbered` is this frame's GameController pads, (number, controller). Counts each
    /// request's seconds down by `dt` and pushes what changed onto `out`. A pad not asked to rumble and
    /// not rumbling costs nothing more than the look at its request.
    pub(crate) fn update(
        &mut self,
        input: &mut InputState,
        numbered: &[(usize, usize)],
        dt: f32,
        out: &mut Vec<Change>,
    ) {
        self.sent.retain(|&(controller, _)| {
            let kept = numbered.iter().any(|&(_, c)| c == controller);
            if !kept {
                out.push(Change::Forget { controller });
            }
            kept
        });
        for &(number, controller) in numbered {
            let Some(request) = input.pad_rumble_mut(number) else {
                continue;
            };
            let at = self.sent.iter().position(|&(c, _)| c == controller);
            let playing = at.is_some_and(|at| self.sent[at].1 != (0, 0));
            if request[2] <= 0.0 && !playing {
                continue;
            }
            let level = |motor: f32| (motor.clamp(0.0, 1.0) * 255.0).round() as u8;
            let want = if request[2] > 0.0 {
                (level(request[0]), level(request[1]))
            } else {
                (0, 0)
            };
            request[2] = (request[2] - dt).max(0.0);
            match at {
                Some(at) if self.sent[at].1 == want => {}
                Some(at) => {
                    self.sent[at].1 = want;
                    out.push(Change::Set {
                        controller,
                        low: want.0,
                        high: want.1,
                        first: false,
                    });
                }
                None if want == (0, 0) => {}
                None => {
                    self.sent.push((controller, want));
                    out.push(Change::Set {
                        controller,
                        low: want.0,
                        high: want.1,
                        first: true,
                    });
                }
            }
        }
    }
}

/// What a pad's haptics have come to since it was connected.
#[derive(Default)]
struct Health {
    /// GameController is not asked any more.
    given_up: bool,
    said: bool,
}

impl Health {
    /// They could not play. `other_way`: the pad's rumble can go over HID. `in_front`: whether the game was;
    /// a refusal in the background may be just that, and is no reason to give up. Whether to log it.
    fn failed(&mut self, other_way: bool, in_front: bool) -> bool {
        if other_way && !in_front {
            return false;
        }
        self.given_up |= other_way;
        !std::mem::replace(&mut self.said, true)
    }
}

/// The rumble that GameController can't play (macOS).
#[derive(Clone, Default)]
pub struct OverHid {
    /// Every PlayStation pad GameController lists, with a number or not.
    pub controllers: Vec<Listed<usize>>,
    /// The motors' levels (low, high) of those among them whose haptics refused.
    pub levels: Vec<(usize, (u8, u8))>,
}

static OVER_HID: Mutex<Option<OverHid>> = Mutex::new(None);

/// Controllers whose haptics the thread has given up on.
static GIVEN_UP: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Whether the game was in front when the thread was last sent something.
static IN_FRONT: AtomicBool = AtomicBool::new(true);

/// What the platform crate has to play this frame, after `apple_pads::poll_pads_and`.
pub fn over_hid() -> OverHid {
    OVER_HID
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone()
        .unwrap_or_default()
}

struct State {
    motors: Motors,
    last: Option<Instant>,
    /// The haptics thread, once there was something to play.
    thread: Option<Sender<Change>>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Controllers the haptics thread found haptics on.
static FELT: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// The controllers numbered last frame, by number (for `pad_rumbles`).
static NUMBERED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

extern "C" {
    fn objc_retain(object: *mut c_void) -> *mut c_void;
    fn objc_release(object: *mut c_void);
}

/// Once a frame, after the pads were numbered: `numbered` is (number, GCController address) for each
/// GameController pad, `sony` every PlayStation pad it lists.
pub(crate) fn frame(input: &mut InputState, numbered: &[(usize, usize)], sony: Vec<Listed<usize>>) {
    let mut guard = STATE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let state = guard.get_or_insert_with(|| State {
        motors: Motors::default(),
        last: None,
        thread: None,
    });
    let now = Instant::now();
    let dt = state
        .last
        .map_or(0.0, |last| now.duration_since(last).as_secs_f32().min(0.25));
    state.last = Some(now);
    let mut changes = Vec::new();
    state.motors.update(input, numbered, dt, &mut changes);
    *NUMBERED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = numbered.to_vec();
    if cfg!(target_os = "macos") {
        let levels = {
            let given_up = GIVEN_UP
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.motors.levels_of(&given_up)
        };
        *OVER_HID
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(OverHid {
            controllers: sony,
            levels,
        });
    }
    if changes.is_empty() {
        return;
    }
    IN_FRONT.store(crate::apple_pad_extras::app_is_in_front(), Ordering::SeqCst);
    let thread = state.thread.get_or_insert_with(|| {
        let (send, receive) = channel();
        let _ = std::thread::Builder::new()
            .name("bloom-pad-haptics".into())
            .spawn(move || run(receive));
        send
    });
    for change in changes {
        if let Change::Set {
            controller,
            first: true,
            ..
        } = change
        {
            // (it is in GCController.controllers now; the thread lets go of it on Forget)
            unsafe { objc_retain(controller as *mut c_void) };
            // Whether it has haptics is asked here, not on the thread, so that `pad_rumbles` knows it
            // in this frame already (a look, no engine started).
            if unsafe { has_haptics(controller) } {
                FELT.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .push(controller);
            }
        }
        let _ = thread.send(change);
    }
}

/// Whether pad `number`'s rumble is played on the pad: it is a GameController pad with haptics. (iOS
/// plays pad 0's on the phone otherwise.)
pub fn pad_rumbles(number: usize) -> bool {
    let numbered = NUMBERED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(&(_, controller)) = numbered.iter().find(|&&(n, _)| n == number) else {
        return false;
    };
    FELT.lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .contains(&controller)
}

// ---- the haptics thread ---------------------------------------------------------

/// Core Haptics' and GameController's names, looked up once.
struct Names {
    continuous: *const AnyObject,
    intensity: *const AnyObject,
    intensity_control: *const AnyObject,
    default: *const AnyObject,
    left: *const AnyObject,
    right: *const AnyObject,
}

/// One engine and the player of one long continuous event on it, its intensity set as it goes.
struct Motor {
    engine: Retained<AnyObject>,
    player: Option<Retained<AnyObject>>,
    playing: bool,
}

struct Pad {
    /// Two (left, right) or one; none without haptics.
    motors: Vec<Motor>,
    /// Its rumble can go over HID.
    other_way: bool,
    /// GCController's product category, for the log.
    category: String,
    health: Health,
}

/// Why a motor doesn't play: what was tried, and the NSError's domain and code if there is one.
struct Refusal {
    tried: &'static str,
    error: Option<(String, isize)>,
}

impl Refusal {
    /// # Safety
    /// `error` is an NSError or null.
    unsafe fn new(tried: &'static str, error: *const AnyObject) -> Self {
        let error = (!error.is_null()).then(|| {
            let code: isize = msg_send![error, code];
            (crate::apple_pads::text(msg_send![error, domain]), code)
        });
        Self { tried, error }
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.error {
            Some((domain, code)) => write!(f, "{}: {domain} {code}", self.tried),
            None => write!(f, "{}: no error given", self.tried),
        }
    }
}

fn run(receive: Receiver<Change>) {
    let names = unsafe { names() };
    let mut pads: HashMap<usize, Pad> = HashMap::new();
    for change in receive {
        objc2::rc::autoreleasepool(|_| unsafe {
            match change {
                Change::Set {
                    controller,
                    low,
                    high,
                    ..
                } => {
                    let pad = pads.entry(controller).or_insert_with(|| {
                        let motors = names
                            .as_ref()
                            .map_or_else(Vec::new, |names| motors_of(controller, names));
                        let category =
                            crate::apple_pads::product_category(controller as *const AnyObject);
                        Pad {
                            motors,
                            other_way: goes_over_hid(model_named(&category)),
                            category,
                            health: Health::default(),
                        }
                    });
                    if pad.health.given_up {
                        return;
                    }
                    let two = pad.motors.len() == 2;
                    let mut refusal = None;
                    // (a pad without haptics is no failure where nothing else could play it)
                    if pad.motors.is_empty()
                        && (low, high) != (0, 0)
                        && (pad.other_way || has_haptics(controller))
                    {
                        refusal = Some(Refusal::new("no haptic engine", std::ptr::null()));
                    }
                    for (index, motor) in pad.motors.iter_mut().enumerate() {
                        let Some(names) = names.as_ref() else {
                            break;
                        };
                        let level = match (two, index) {
                            (true, 0) => low,
                            (true, _) => high,
                            (false, _) => low.max(high),
                        };
                        if let Err(why) = drive(motor, f32::from(level) / 255.0, names) {
                            refusal.get_or_insert(why);
                            if pad.other_way {
                                break;
                            }
                        }
                    }
                    let Some(refusal) = refusal else {
                        return;
                    };
                    if pad
                        .health
                        .failed(pad.other_way, IN_FRONT.load(Ordering::SeqCst))
                    {
                        eprintln!(
                            "bloom: {}'s haptics don't play ({refusal}){}",
                            pad.category,
                            if pad.other_way {
                                "; its rumble goes over HID until it is connected again"
                            } else {
                                ""
                            }
                        );
                    }
                    if pad.health.given_up {
                        // One handle may be playing. HID gets the pad only after it has stopped.
                        for motor in &mut pad.motors {
                            stop(motor);
                        }
                        pad.motors.clear();
                        GIVEN_UP
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .push(controller);
                    }
                }
                Change::Forget { controller } => {
                    if let Some(mut pad) = pads.remove(&controller) {
                        for motor in &mut pad.motors {
                            stop(motor);
                        }
                        FELT.lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .retain(|&c| c != controller);
                        GIVEN_UP
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .retain(|&c| c != controller);
                        drop(pad);
                        objc_release(controller as *mut c_void);
                    }
                }
            }
        });
    }
}

/// Whether a pad's rumble can go over HID when its haptics refuse: a PlayStation pad's, on a Mac.
fn goes_over_hid(model: Option<HidPadModel>) -> bool {
    cfg!(target_os = "macos") && model.is_some()
}

/// Loads Core Haptics and finds the names; None where it or GameController's haptics are missing.
unsafe fn names() -> Option<Names> {
    let path = c"/System/Library/Frameworks/CoreHaptics.framework/CoreHaptics";
    let core_haptics = libc::dlopen(path.as_ptr(), libc::RTLD_LAZY);
    if core_haptics.is_null() {
        return None;
    }
    let name = |library: *mut c_void, symbol: &CStr| -> Option<*const AnyObject> {
        let found = libc::dlsym(library, symbol.as_ptr()) as *const *const AnyObject;
        (!found.is_null() && !(*found).is_null()).then(|| *found)
    };
    Some(Names {
        continuous: name(core_haptics, c"CHHapticEventTypeHapticContinuous")?,
        intensity: name(core_haptics, c"CHHapticEventParameterIDHapticIntensity")?,
        intensity_control: name(
            core_haptics,
            c"CHHapticDynamicParameterIDHapticIntensityControl",
        )?,
        default: name(libc::RTLD_DEFAULT, c"GCHapticsLocalityDefault")?,
        left: name(libc::RTLD_DEFAULT, c"GCHapticsLocalityLeftHandle")?,
        right: name(libc::RTLD_DEFAULT, c"GCHapticsLocalityRightHandle")?,
    })
}

/// Whether `controller` (a GCController's address) has haptics.
pub(crate) unsafe fn has_haptics(controller: usize) -> bool {
    let controller = controller as *const AnyObject;
    let answers: Bool = msg_send![controller, respondsToSelector: objc2::sel!(haptics)];
    if !answers.as_bool() {
        return false;
    }
    let haptics: *const AnyObject = msg_send![controller, haptics];
    !haptics.is_null()
}

/// The engines of `controller`'s haptics: left and right handles when it has both, else its default.
unsafe fn motors_of(controller: usize, names: &Names) -> Vec<Motor> {
    if !has_haptics(controller) {
        return Vec::new();
    }
    let haptics: *const AnyObject = msg_send![controller as *const AnyObject, haptics];
    if haptics.is_null() {
        return Vec::new();
    }
    let localities: *const AnyObject = msg_send![haptics, supportedLocalities];
    let has = |locality: *const AnyObject| -> bool {
        if localities.is_null() {
            return false;
        }
        let yes: Bool = msg_send![localities, containsObject: locality];
        yes.as_bool()
    };
    let wanted = if has(names.left) && has(names.right) {
        vec![names.left, names.right]
    } else {
        vec![names.default]
    };
    let mut motors = Vec::new();
    for locality in wanted {
        let engine: Option<Retained<AnyObject>> =
            msg_send![haptics, createEngineWithLocality: locality];
        match engine {
            Some(engine) => motors.push(Motor {
                engine,
                player: None,
                playing: false,
            }),
            // (one handle without an engine: play everything on the default instead)
            None if locality != names.default => return motors_of_default(haptics, names),
            None => {}
        }
    }
    motors
}

unsafe fn motors_of_default(haptics: *const AnyObject, names: &Names) -> Vec<Motor> {
    let engine: Option<Retained<AnyObject>> =
        msg_send![haptics, createEngineWithLocality: names.default];
    engine
        .map(|engine| Motor {
            engine,
            player: None,
            playing: false,
        })
        .into_iter()
        .collect()
}

/// Plays `motor` at `level` (0..1): starts its engine and player when it was still, stops it at 0.
unsafe fn drive(motor: &mut Motor, level: f32, names: &Names) -> Result<(), Refusal> {
    if level <= 0.0 {
        stop(motor);
        return Ok(());
    }
    let fresh = !motor.playing;
    let mut error: *mut AnyObject = std::ptr::null_mut();
    if !motor.playing {
        let started: Bool = msg_send![&*motor.engine, startAndReturnError: &mut error];
        if !started.as_bool() {
            return Err(Refusal::new("starting the engine", error));
        }
        if motor.player.is_none() {
            motor.player = player(&motor.engine, names, &mut error);
        }
        let Some(player) = &motor.player else {
            return Err(Refusal::new("making a player", error));
        };
        let started: Bool = msg_send![&**player, startAtTime: 0.0f64, error: &mut error];
        if !started.as_bool() {
            motor.player = None;
            return Err(Refusal::new("starting the player", error));
        }
        motor.playing = true;
    }
    let Some(player) = &motor.player else {
        return Ok(());
    };
    let Some(class) = AnyClass::get(c"CHHapticDynamicParameter") else {
        return Ok(());
    };
    let parameter: Allocated<AnyObject> = msg_send![class, alloc];
    let parameter: Option<Retained<AnyObject>> = msg_send![
        parameter,
        initWithParameterID: names.intensity_control,
        value: level,
        relativeTime: 0.0f64
    ];
    let Some(parameter) = parameter else {
        return Ok(());
    };
    let parameters = array_of(&parameter);
    let sent: Bool =
        msg_send![&**player, sendParameters: parameters, atTime: 0.0f64, error: &mut error];
    if !sent.as_bool() {
        // (the system stopped the engine: started afresh on the next change)
        motor.player = None;
        motor.playing = false;
        if fresh {
            return Err(Refusal::new("setting the level", error));
        }
    }
    Ok(())
}

unsafe fn stop(motor: &mut Motor) {
    if !motor.playing {
        return;
    }
    if let Some(player) = &motor.player {
        let mut error: *mut AnyObject = std::ptr::null_mut();
        let _: Bool = msg_send![&**player, stopAtTime: 0.0f64, error: &mut error];
    }
    motor.playing = false;
}

/// A looping player of one continuous event at full intensity, whose intensity control sets the level.
/// `error` gets the reason when there is none.
unsafe fn player(
    engine: &AnyObject,
    names: &Names,
    error: &mut *mut AnyObject,
) -> Option<Retained<AnyObject>> {
    let full: Allocated<AnyObject> = msg_send![AnyClass::get(c"CHHapticEventParameter")?, alloc];
    let full: Option<Retained<AnyObject>> =
        msg_send![full, initWithParameterID: names.intensity, value: 1.0f32];
    let full = full?;
    let event: Allocated<AnyObject> = msg_send![AnyClass::get(c"CHHapticEvent")?, alloc];
    let event: Option<Retained<AnyObject>> = msg_send![
        event,
        initWithEventType: names.continuous,
        parameters: array_of(&full),
        relativeTime: 0.0f64,
        duration: 30.0f64
    ];
    let event = event?;
    let empty: *const AnyObject = msg_send![AnyClass::get(c"NSArray")?, array];
    let pattern: Allocated<AnyObject> = msg_send![AnyClass::get(c"CHHapticPattern")?, alloc];
    let pattern: Option<Retained<AnyObject>> = msg_send![
        pattern,
        initWithEvents: array_of(&event),
        parameters: empty,
        error: &mut *error
    ];
    let pattern = pattern?;
    let player: Option<Retained<AnyObject>> =
        msg_send![engine, createAdvancedPlayerWithPattern: &*pattern, error: &mut *error];
    let player = player?;
    let _: () = msg_send![&*player, setLoopEnabled: Bool::YES];
    Some(player)
}

/// An NSArray of one object (autoreleased).
unsafe fn array_of(object: &AnyObject) -> *const AnyObject {
    match AnyClass::get(c"NSArray") {
        Some(class) => msg_send![class, arrayWithObject: object],
        None => std::ptr::null(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(input: &mut InputState, pad: usize, low: f32, high: f32, seconds: f32) {
        *input.pad_rumble_mut(pad).unwrap() = [low, high, seconds];
    }

    fn step(
        motors: &mut Motors,
        input: &mut InputState,
        numbered: &[(usize, usize)],
    ) -> Vec<Change> {
        let mut out = Vec::new();
        motors.update(input, numbered, 0.1, &mut out);
        out
    }

    #[test]
    fn nothing_asked_nothing_sent() {
        let (mut motors, mut input) = (Motors::default(), InputState::new());
        assert!(step(&mut motors, &mut input, &[(0, 0x100)]).is_empty());
        assert!(step(&mut motors, &mut input, &[]).is_empty());
    }

    #[test]
    fn a_request_plays_once_and_stops_when_its_time_is_up() {
        let (mut motors, mut input) = (Motors::default(), InputState::new());
        ask(&mut input, 0, 1.0, 0.5, 0.25);
        let set = |low, high, first| Change::Set {
            controller: 0x100,
            low,
            high,
            first,
        };
        assert_eq!(
            step(&mut motors, &mut input, &[(0, 0x100)]),
            [set(255, 128, true)]
        );
        // the same levels again: nothing new (0.15 s left, then 0.05)
        assert!(step(&mut motors, &mut input, &[(0, 0x100)]).is_empty());
        assert!(step(&mut motors, &mut input, &[(0, 0x100)]).is_empty());
        // time up
        assert_eq!(
            step(&mut motors, &mut input, &[(0, 0x100)]),
            [set(0, 0, false)]
        );
        assert!(step(&mut motors, &mut input, &[(0, 0x100)]).is_empty());
        // a new request on the same pad
        ask(&mut input, 0, 0.2, 0.0, 1.0);
        assert_eq!(
            step(&mut motors, &mut input, &[(0, 0x100)]),
            [set(51, 0, false)]
        );
    }

    #[test]
    fn a_pad_that_lost_its_number_is_forgotten() {
        let (mut motors, mut input) = (Motors::default(), InputState::new());
        ask(&mut input, 1, 0.5, 0.5, 1.0);
        assert_eq!(step(&mut motors, &mut input, &[(1, 0x200)]).len(), 1);
        assert_eq!(
            step(&mut motors, &mut input, &[]),
            [Change::Forget { controller: 0x200 }]
        );
        // never heard of again: no second Forget
        assert!(step(&mut motors, &mut input, &[]).is_empty());
    }

    #[test]
    fn each_pad_has_its_own_request() {
        let (mut motors, mut input) = (Motors::default(), InputState::new());
        ask(&mut input, 1, 0.0, 1.0, 1.0);
        let out = step(&mut motors, &mut input, &[(0, 0x100), (1, 0x200)]);
        assert_eq!(
            out,
            [Change::Set {
                controller: 0x200,
                low: 0,
                high: 255,
                first: true
            }]
        );
    }

    #[test]
    fn a_given_up_pads_level_follows_the_request_to_its_end() {
        let (mut motors, mut input) = (Motors::default(), InputState::new());
        let pads = [(0, 0x100), (1, 0x200)];
        ask(&mut input, 0, 1.0, 0.0, 0.15);
        ask(&mut input, 1, 0.0, 1.0, 9.0);
        step(&mut motors, &mut input, &pads);
        assert_eq!(motors.levels_of(&[]), []);
        assert_eq!(motors.levels_of(&[0x100]), [(0x100, (255, 0))]);
        step(&mut motors, &mut input, &pads);
        step(&mut motors, &mut input, &pads);
        assert_eq!(motors.levels_of(&[0x100]), [(0x100, (0, 0))]);
        // disconnected
        step(&mut motors, &mut input, &pads[1..]);
        assert_eq!(motors.levels_of(&[0x100]), []);
    }

    #[test]
    fn haptics_are_given_up_only_with_another_way_and_said_once() {
        let mut pad = Health::default();
        assert!(!pad.failed(true, false), "in the background");
        assert!(!pad.given_up);
        assert!(pad.failed(true, true));
        assert!(pad.given_up);

        let mut pad = Health::default();
        assert!(pad.failed(false, true));
        assert!(!pad.failed(false, true), "said before");
        assert!(!pad.given_up, "tried again at the next change");
    }

    #[test]
    fn only_a_playstation_pad_on_a_mac_goes_over_hid() {
        let mac = cfg!(target_os = "macos");
        assert_eq!(goes_over_hid(model_named("DualSense")), mac);
        assert_eq!(goes_over_hid(model_named("DualShock 4")), mac);
        assert!(!goes_over_hid(model_named("Xbox One")));
    }
}
