//! The extras of GameController pads (macOS, iOS, tvOS, visionOS; `pad_extras`, docs/gamepads.md): light bar
//! (`GCDeviceLight`), player lights (`playerIndex`), trigger effects (`GCDualSenseAdaptiveTrigger`),
//! motion (`GCMotion`) and the touchpad of a DualShock 4 or DualSense.
//!
//! `frame`, from `apple_pads::poll_pads_and` once a frame, reads the sensors and the fingers and works out
//! which requests changed. Changes go to a thread of their own, so that a frame never waits for
//! the system to pass one on. While a Mac app is not in front, when an iPhone or Apple TV app goes to the
//! background (`rest`, from its frame gate) and when the game exits, every pad goes back to how it was.
//!
//! Names are looked up at run time, as `apple_pads` does; what a system or pad lacks is a missing feature.

use crate::input::{InputState, GAMEPAD_KIND_NINTENDO, GAMEPAD_KIND_OTHER};
use crate::pad_extras::{
    ExtrasFrame, MotionSample, PadOutputs, PadTouch, TriggerEffect, TriggerMode, FEATURE_HAPTICS,
    FEATURE_LIGHT, FEATURE_MOTION, FEATURE_PLAYER_LIGHTS, FEATURE_TOUCHPAD,
    FEATURE_TRIGGER_EFFECTS,
};
use crate::pad_maps::apple_motion;
use objc2::encode::{Encode, Encoding};
use objc2::rc::{Allocated, Retained};
use objc2::runtime::{AnyClass, AnyObject, Bool, Sel};
use objc2::{msg_send, sel};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Mutex, MutexGuard, Once, TryLockError};
use std::time::Duration;

/// GCAcceleration and GCRotationRate.
#[repr(C)]
#[derive(Clone, Copy)]
struct Vector {
    x: f64,
    y: f64,
    z: f64,
}

unsafe impl Encode for Vector {
    const ENCODING: Encoding =
        Encoding::Struct("?", &[f64::ENCODING, f64::ENCODING, f64::ENCODING]);
}

/// A touchpad finger from its GCControllerDirectionPad: -1..1, y up. There is no "touching" to ask for;
/// a finger that is not there reads 0, 0.
fn finger(x: f32, y: f32) -> PadTouch {
    if x == 0.0 && y == 0.0 {
        return PadTouch::default();
    }
    PadTouch {
        x: ((1.0 + x) / 2.0).clamp(0.0, 1.0),
        y: ((1.0 - y) / 2.0).clamp(0.0, 1.0),
        active: true,
    }
}

/// How a pad was before the game's first request, to put it back.
#[derive(Clone, Copy)]
struct Before {
    /// A GCColor's red, green and blue.
    light: Option<[f32; 3]>,
    player: isize,
}

/// A GameController pad with a number.
struct Known {
    /// The GCController's address. Retained while the pad is here.
    controller: usize,
    features: u32,
    /// The requests last passed on.
    sent: PadOutputs,
    /// Everything passed on since the last `rest`, also what was taken back since: the thread may not have
    /// got to that yet, so `rest` undoes it all.
    touched: PadOutputs,
    before: Before,
}

/// For the thread: make the pad show `to` where it shows `from`.
struct Change {
    controller: usize,
    from: PadOutputs,
    to: PadOutputs,
    before: Before,
    /// `RESTS` when it was asked for.
    rests: u32,
    /// The pad has left: let go of the controller.
    forget: bool,
}

static KNOWN: Mutex<Vec<Known>> = Mutex::new(Vec::new());
static THREAD: Mutex<Option<Sender<Change>>> = Mutex::new(None);
/// Held while a pad is written to.
static WRITING: Mutex<()> = Mutex::new(());
/// Counts `rest`s: a change from before the last one is not made any more.
static RESTS: AtomicU32 = AtomicU32::new(0);
/// The process is ending: no pad is asked for anything any more.
static ENDING: AtomicBool = AtomicBool::new(false);

extern "C" {
    fn objc_retain(object: *mut c_void) -> *mut c_void;
    fn objc_release(object: *mut c_void);
    fn atexit(hook: extern "C" fn()) -> i32;
}

fn lock<T>(mutex: &'static Mutex<T>) -> MutexGuard<'static, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// `lock`, but gives up after a tenth of a second: as the process ends, another thread may hold it for good.
fn lock_soon<T>(mutex: &'static Mutex<T>) -> Option<MutexGuard<'static, T>> {
    for _ in 0..100 {
        match mutex.try_lock() {
            Ok(guard) => return Some(guard),
            Err(TryLockError::Poisoned(poisoned)) => return Some(poisoned.into_inner()),
            Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(1)),
        }
    }
    None
}

/// Adds what `asked` asks for to `all`.
fn add(all: &mut PadOutputs, asked: &PadOutputs) {
    all.light = asked.light.or(all.light);
    all.player = asked.player.or(all.player);
    for (all, asked) in all.triggers.iter_mut().zip(asked.triggers) {
        if asked != TriggerEffect::OFF {
            *all = asked;
        }
    }
    all.motion |= asked.motion;
}

/// Once a frame, after the pads were numbered: (number, GCController address, kind) of each, and the seconds
/// since the last frame.
pub(crate) fn frame(input: &mut InputState, numbered: &[(usize, usize, u8)], dt: f32) {
    let mut known = lock(&KNOWN);
    known.retain(|pad| {
        let here = numbered.iter().any(|&(_, c, _)| c == pad.controller);
        if !here {
            send(Change {
                controller: pad.controller,
                from: pad.sent,
                to: PadOutputs::default(),
                before: pad.before,
                rests: RESTS.load(Ordering::SeqCst),
                forget: true,
            });
        }
        here
    });
    let in_front = app_is_in_front() && !ENDING.load(Ordering::SeqCst);
    for &(number, controller, kind) in numbered {
        let Some(extras) = input.pad_extras.get_mut(number) else {
            continue;
        };
        let at = known.iter().position(|pad| pad.controller == controller);
        let at = at.unwrap_or_else(|| {
            // SAFETY: GCController.controllers has it now, and it is held until the pad leaves.
            known.push(unsafe { meet(controller, kind) });
            known.len() - 1
        });
        let pad = &mut known[at];
        extras.report(&unsafe { read(pad, in_front) }, dt);
        let want = if in_front {
            *extras.outputs()
        } else {
            PadOutputs::default()
        };
        if want != pad.sent {
            static AT_EXIT: Once = Once::new();
            // SAFETY: a plain function, registered once.
            AT_EXIT.call_once(|| unsafe {
                atexit(at_exit);
            });
            send(Change {
                controller,
                from: pad.sent,
                to: want,
                before: pad.before,
                rests: RESTS.load(Ordering::SeqCst),
                forget: false,
            });
            pad.sent = want;
            add(&mut pad.touched, &want);
        }
    }
}

/// End every effect and switch the sensors off, on this thread and at once. The next `frame` passes the game's
/// requests on again. For the moment before an app is suspended.
pub fn rest() {
    let Some(mut known) = lock_soon(&KNOWN) else {
        return;
    };
    RESTS.fetch_add(1, Ordering::SeqCst);
    // The change the thread is making comes first; it makes none from before this any more.
    let _writing = lock_soon(&WRITING);
    for pad in known.iter_mut() {
        pad.sent = PadOutputs::default();
        let touched = std::mem::take(&mut pad.touched);
        if touched != pad.sent {
            // SAFETY: the list holds the controller.
            objc2::rc::autoreleasepool(|_| unsafe {
                apply(pad.controller, &touched, &pad.sent, &pad.before);
            });
        }
    }
}

extern "C" fn at_exit() {
    // (the game thread may go on for a while)
    ENDING.store(true, Ordering::SeqCst);
    rest();
}

/// HID and GameController go on while another Mac app is in front; the effects and the sensors do not.
pub(crate) fn app_is_in_front() -> bool {
    #[cfg(target_os = "macos")]
    if let Some(class) = AnyClass::get(c"NSApplication") {
        unsafe {
            let app: *const AnyObject = msg_send![class, sharedApplication];
            if !app.is_null() {
                let active: Bool = msg_send![app, isActive];
                return active.as_bool();
            }
        }
    }
    true
}

unsafe fn answers(object: *const AnyObject, selector: Sel) -> bool {
    if object.is_null() {
        return false;
    }
    let yes: Bool = msg_send![object, respondsToSelector: selector];
    yes.as_bool()
}

unsafe fn profile(controller: usize) -> *const AnyObject {
    msg_send![controller as *const AnyObject, extendedGamepad]
}

unsafe fn motion_of(controller: usize) -> *const AnyObject {
    let controller = controller as *const AnyObject;
    if !answers(controller, sel!(motion)) {
        return std::ptr::null();
    }
    msg_send![controller, motion]
}

unsafe fn light_of(controller: usize) -> *const AnyObject {
    let controller = controller as *const AnyObject;
    if !answers(controller, sel!(light)) {
        return std::ptr::null();
    }
    msg_send![controller, light]
}

/// The left or right trigger if it is adaptive.
unsafe fn trigger_of(controller: usize, right: bool) -> *const AnyObject {
    let profile = profile(controller);
    if profile.is_null() {
        return profile;
    }
    let trigger: *const AnyObject = if right {
        msg_send![profile, rightTrigger]
    } else {
        msg_send![profile, leftTrigger]
    };
    if answers(
        trigger,
        sel!(setModeWeaponWithStartPosition:endPosition:resistiveStrength:),
    ) {
        trigger
    } else {
        std::ptr::null()
    }
}

/// What a new pad has, and how it is before the game touches it.
unsafe fn meet(controller: usize, kind: u8) -> Known {
    objc_retain(controller as *mut c_void);
    let adaptive = !trigger_of(controller, false).is_null();
    let light = light_of(controller);
    let mut features = 0;
    for (feature, has) in [
        (FEATURE_LIGHT, !light.is_null()),
        // Every controller takes a playerIndex and none says whether it can show it. Xbox pads have nothing
        // to show it on and a DualShock 4 only its light bar.
        (
            FEATURE_PLAYER_LIGHTS,
            adaptive || kind == GAMEPAD_KIND_NINTENDO || kind == GAMEPAD_KIND_OTHER,
        ),
        (FEATURE_TRIGGER_EFFECTS, adaptive),
        (FEATURE_MOTION, !motion_of(controller).is_null()),
        (
            FEATURE_TOUCHPAD,
            answers(profile(controller), sel!(touchpadPrimary)),
        ),
        (
            FEATURE_HAPTICS,
            crate::apple_pad_haptics::has_haptics(controller),
        ),
    ] {
        if has {
            features |= feature;
        }
    }
    let color: *const AnyObject = if light.is_null() {
        std::ptr::null()
    } else {
        msg_send![light, color]
    };
    Known {
        controller,
        features,
        sent: PadOutputs::default(),
        touched: PadOutputs::default(),
        before: Before {
            light: if color.is_null() {
                None
            } else {
                Some([
                    msg_send![color, red],
                    msg_send![color, green],
                    msg_send![color, blue],
                ])
            },
            player: msg_send![controller as *const AnyObject, playerIndex],
        },
    }
}

unsafe fn read(pad: &Known, in_front: bool) -> ExtrasFrame {
    let mut out = ExtrasFrame {
        features: pad.features,
        ..ExtrasFrame::default()
    };
    if pad.sent.motion && in_front {
        out.motion = read_motion(motion_of(pad.controller));
    }
    if pad.features & FEATURE_TOUCHPAD != 0 {
        let profile = profile(pad.controller);
        if !profile.is_null() {
            let first: *const AnyObject = msg_send![profile, touchpadPrimary];
            let second: *const AnyObject = msg_send![profile, touchpadSecondary];
            out.touches = [first, second].map(|pad| {
                let (x, y) = crate::apple_pads::axis2(pad);
                finger(x, y)
            });
        }
    }
    out
}

unsafe fn read_motion(motion: *const AnyObject) -> Option<MotionSample> {
    if motion.is_null() {
        return None;
    }
    // `acceleration` (macOS 11, iOS 14) is the whole of it on every pad. Many, for which
    // hasGravityAndUserAcceleration is NO, report nothing else; the two parts are for older systems.
    let part = |v: Vector| [v.x, v.y, v.z];
    let acceleration = if answers(motion, sel!(acceleration)) {
        part(msg_send![motion, acceleration])
    } else {
        let gravity = part(msg_send![motion, gravity]);
        let user = part(msg_send![motion, userAcceleration]);
        std::array::from_fn(|i| gravity[i] + user[i])
    };
    // Before the first report after the sensors are switched on, everything is 0.
    if acceleration == [0.0; 3] {
        return None;
    }
    let turns = if answers(motion, sel!(hasRotationRate)) {
        let has: Bool = msg_send![motion, hasRotationRate];
        has.as_bool()
    } else {
        false
    };
    let rotation = if turns {
        Some(part(msg_send![motion, rotationRate]))
    } else {
        None
    };
    Some(apple_motion(rotation, acceleration))
}

// ---- writing ------------------------------------------------------------------

/// To the thread, which is started by the first change.
fn send(change: Change) {
    let mut thread = lock(&THREAD);
    let sender = thread.get_or_insert_with(|| {
        let (send, receive) = channel::<Change>();
        let _ = std::thread::Builder::new()
            .name("bloom-pad-extras".into())
            .spawn(move || {
                for change in receive {
                    let _writing = lock(&WRITING);
                    // SAFETY: `meet` retained the controller, and `forget`, its last change, lets go.
                    objc2::rc::autoreleasepool(|_| unsafe {
                        // (`rest` does not know a pad that has left)
                        if change.forget || change.rests == RESTS.load(Ordering::SeqCst) {
                            apply(change.controller, &change.from, &change.to, &change.before);
                        }
                        if change.forget {
                            objc_release(change.controller as *mut c_void);
                        }
                    });
                }
            });
        send
    });
    let _ = sender.send(change);
}

unsafe fn apply(controller: usize, from: &PadOutputs, to: &PadOutputs, before: &Before) {
    if to.light != from.light {
        let color = to
            .light
            .map(|c| c.map(|v| f32::from(v) / 255.0))
            .or(before.light);
        if let Some(color) = color {
            set_light(light_of(controller), color);
        }
    }
    if to.player != from.player {
        // GCControllerPlayerIndex: -1 unset, 0 the first player.
        let index = to
            .player
            .map_or(before.player, |player| isize::from(player) - 1);
        let _: () = msg_send![controller as *const AnyObject, setPlayerIndex: index];
    }
    for (side, effect) in to.triggers.iter().enumerate() {
        if *effect != from.triggers[side] {
            set_trigger(trigger_of(controller, side == 1), effect);
        }
    }
    if to.motion != from.motion {
        let motion = motion_of(controller);
        if answers(motion, sel!(sensorsRequireManualActivation)) {
            let manual: Bool = msg_send![motion, sensorsRequireManualActivation];
            if manual.as_bool() {
                let _: () = msg_send![motion, setSensorsActive: Bool::new(to.motion)];
            }
        }
    }
}

unsafe fn set_light(light: *const AnyObject, [red, green, blue]: [f32; 3]) {
    let Some(class) = AnyClass::get(c"GCColor") else {
        return;
    };
    if light.is_null() {
        return;
    }
    let color: Allocated<AnyObject> = msg_send![class, alloc];
    let color: Option<Retained<AnyObject>> =
        msg_send![color, initWithRed: red, green: green, blue: blue];
    if let Some(color) = color {
        let _: () = msg_send![light, setColor: &*color];
    }
}

unsafe fn set_trigger(trigger: *const AnyObject, effect: &TriggerEffect) {
    if trigger.is_null() {
        return;
    }
    let TriggerEffect {
        mode,
        start,
        end,
        strength,
        frequency,
    } = *effect;
    match mode {
        TriggerMode::Off => {
            let _: () = msg_send![trigger, setModeOff];
        }
        TriggerMode::Resistance => {
            let _: () = msg_send![
                trigger,
                setModeFeedbackWithStartPosition: start,
                resistiveStrength: strength
            ];
        }
        TriggerMode::Weapon => {
            let _: () = msg_send![
                trigger,
                setModeWeaponWithStartPosition: start,
                endPosition: end,
                resistiveStrength: strength
            ];
        }
        TriggerMode::Vibration => {
            let _: () = msg_send![
                trigger,
                setModeVibrationWithStartPosition: start,
                amplitude: strength,
                frequency: frequency
            ];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rest_undoes_everything_asked_for() {
        let weapon = TriggerEffect::new(2.0, 0.3, 1.0, 0.6, 0.0);
        let mut touched = PadOutputs::default();
        for asked in [
            PadOutputs {
                light: Some([1, 2, 3]),
                triggers: [TriggerEffect::OFF, weapon],
                ..Default::default()
            },
            PadOutputs {
                player: Some(2),
                motion: true,
                ..Default::default()
            },
            // all taken back, which the thread may not have done yet
            PadOutputs::default(),
        ] {
            add(&mut touched, &asked);
        }
        let all = PadOutputs {
            light: Some([1, 2, 3]),
            player: Some(2),
            triggers: [TriggerEffect::OFF, weapon],
            motion: true,
        };
        assert_eq!(touched, all);
    }

    #[test]
    fn fingers_count_from_the_top_left() {
        assert!(!finger(0.0, 0.0).active);
        let f = finger(-1.0, 1.0);
        assert_eq!((f.x, f.y, f.active), (0.0, 0.0, true));
        let f = finger(1.0, -0.5);
        assert_eq!((f.x, f.y), (1.0, 0.75));
    }
}
