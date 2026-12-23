//! Rumble over HID for PlayStation pads that GameController has but whose haptics it can't play: on some Macs
//! every CHHapticEngine refuses to start (NSCocoaErrorDomain 4097, no connection to the
//! system's haptics service), while the pad takes its own output reports as ever.
//!
//! `bloom_shared::apple_pad_haptics` tries GameController first and says which pads it gave up on
//! (`over_hid`); `bloom_shared::pad_hid_match` says which device each one is. Such a device is opened, not seized,
//! for its first rumble and only then, and nothing is read from it. The reports name the motors alone, so light,
//! player lights and trigger effects stay as GameController set them.

use super::*;
use bloom_shared::apple_pad_haptics::over_hid;
use bloom_shared::pad_hid_match::{Listed, Pairs, Step};
use std::sync::atomic::{AtomicBool, Ordering};

/// macOS doesn't let this app open pads. It takes a new start of the app to change that.
static NOT_ALLOWED: AtomicBool = AtomicBool::new(false);

/// Once a frame, after `outputs`: writes what changed. Everything rests while another app is in front.
pub fn rumble_beside_gamecontroller(dt: f32) {
    static PAIRS: Mutex<Option<Pairs>> = Mutex::new(None);
    let mut pairs = PAIRS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let pairs = pairs.get_or_insert_with(Pairs::default);
    let wish = over_hid();
    let mut pads = pad_list();
    let devices: Vec<Listed<u32>> = pads
        .iter()
        .filter(|pad| pad.supported)
        .filter_map(|pad| match pad.reader {
            Reader::Reports { model, .. } => Some(Listed {
                id: pad.id,
                model,
                name: pad.name.clone(),
            }),
            Reader::Elements(_) => None,
        })
        .collect();
    pairs.update(&wish.controllers, &devices, dt);
    let in_front = app_is_active();
    for pad in pads.iter_mut() {
        // (one read here gets its rumble from `outputs`)
        if pad.wanted || pad.open {
            continue;
        }
        let Reader::Reports {
            model, bluetooth, ..
        } = pad.reader
        else {
            continue;
        };
        let want = pairs.level(pad.id, &wish.levels, in_front);
        match pad.outlet.step(want, (pad.sent.low, pad.sent.high)) {
            Step::Nothing => {}
            Step::Open if NOT_ALLOWED.load(Ordering::SeqCst) => {}
            Step::Open => {
                pad.outlet = Outlet::Opening;
                hand_over(pad.device, Job::Open(pad.id));
            }
            Step::Write => {
                pad.sent = pad.sent.next(want.0, want.1, &PadOutputs::default());
                pad.seq = pad.seq.wrapping_add(1);
                let report = output_report(model, bluetooth, pad.seq, &pad.sent);
                hand_over(pad.device, Job::Write(report));
            }
        }
    }
    drop(pads);
    static SAID: AtomicBool = AtomicBool::new(false);
    let unknown =
        |&(controller, level): &(usize, (u8, u8))| level != (0, 0) && pairs.unknown(controller);
    if wish.levels.iter().any(unknown) && !SAID.swap(true, Ordering::SeqCst) {
        eprintln!(
            "bloom: a pad doesn't rumble: it can't be told which HID device it is. Of equal pads that were \
             connected at the same time, unplug one and connect it again."
        );
    }
}

/// On the writer's thread: opening can wait for the player's answer. The next frame writes the level of then.
///
/// # Safety
/// `device` is the IOHIDDeviceRef of pad `id`, held by the caller.
pub(super) unsafe fn open_for_rumble(id: u32, device: usize) {
    let result = IOHIDDeviceOpen(device as Ref, 0);
    let mut pads = pad_list();
    let Some(pad) = pads.iter_mut().find(|pad| pad.id == id) else {
        // unplugged meanwhile
        if result == 0 {
            IOHIDDeviceClose(device as Ref, 0);
        }
        return;
    };
    pad.outlet = if result == 0 {
        Outlet::Open
    } else {
        Outlet::Refused
    };
    let name = pad.name.clone();
    drop(pads);
    match result {
        0 => eprintln!("bloom: {name}'s rumble is written over HID"),
        NOT_PERMITTED => {
            if !NOT_ALLOWED.swap(true, Ordering::SeqCst) {
                eprintln!(
                    "bloom: {name} doesn't rumble: macOS doesn't let this app open it. Allow it under System \
                     Settings, Privacy & Security, Input Monitoring, and start the app again. (A sandboxed \
                     app also needs the entitlement com.apple.security.device.usb, or .bluetooth.)"
                );
            }
        }
        error => eprintln!(
            "bloom: {name} doesn't rumble: it could not be opened over HID (error {:#x})",
            error as u32
        ),
    }
}
