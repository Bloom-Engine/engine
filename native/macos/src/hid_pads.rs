//! Gamepads that GameController doesn't hand out, read over HID (IOHIDManager). Some pads are listed by HID,
//! and GameController even says it supports them, but no GCController ever comes: an 8BitDo Ultimate 2C
//! Wired on macOS 27, for one.
//!
//! What an element means, and which pads are ours, is `bloom_shared::pad_maps_hid`'s. PlayStation pads
//! are read from their reports instead (`bloom_shared::hid_pads`), motion and touchpad included, and rumble, light
//! and trigger effects go out in the reports it builds (`outputs`); the other pads' rumble is not driven here.
//!
//! A thread with a run loop of its own looks for pads, opens the ones the game thread asks for, and takes
//! their values. **Opening a device can make macOS ask the player for "Input Monitoring"**, so no device is
//! opened before it is certain that GameController leaves it out: a player whose pads all come from
//! GameController is never asked, unless GameController can't play a PlayStation pad's rumble
//! (`hid_pads_rumble.rs`). Looking for pads opens nothing. A sandboxed app also needs the entitlement
//! `com.apple.security.device.usb`, and `com.apple.security.device.bluetooth` for wireless pads.
//!
//! `BLOOM_PAD_HID_DUMP=1` prints, once for each pad HID lists, what it is, its report descriptor and
//! the output and feature elements it takes: what a pad's rumble would be written to. It opens nothing.

use bloom_shared::apple_pads::OtherPad;
use bloom_shared::hid_pads::{
    calibration_request, features, light_setup_report, model_for, output_report, parse_extras,
    parse_report, Calibration, HidOutput, HidPadModel,
};
use bloom_shared::input::{
    InputState, PadFrame, GAMEPAD_KIND_OTHER, GAMEPAD_KIND_PLAYSTATION, GAMEPAD_KIND_UNKNOWN,
};
use bloom_shared::pad_extras::{ExtrasFrame, MotionMean, PadOutputs, PadTouch, PAD_FINGERS};
use bloom_shared::pad_hid_match::Outlet;
use bloom_shared::pad_maps_hid::{not_handed_out, HidElement, HidIdentity, HidPadState, HidSeen};
use objc2::msg_send;
use objc2::runtime::{AnyClass, AnyObject, Bool};
use objc2_foundation::NSString;
use std::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, Once, TryLockError};
use std::time::{Duration, Instant};

#[path = "hid_pads_rumble.rs"]
mod rumble;
pub use rumble::rumble_beside_gamecontroller;

type Ref = *const c_void;

#[link(name = "IOKit", kind = "framework")]
extern "C" {
    fn IOHIDManagerCreate(allocator: Ref, options: u32) -> Ref;
    fn IOHIDManagerSetDeviceMatchingMultiple(manager: Ref, matching: Ref);
    fn IOHIDManagerScheduleWithRunLoop(manager: Ref, run_loop: Ref, mode: Ref);
    fn IOHIDManagerCopyDevices(manager: Ref) -> Ref;
    fn IOHIDDeviceGetProperty(device: Ref, key: Ref) -> Ref;
    fn IOHIDDeviceOpen(device: Ref, options: u32) -> i32;
    fn IOHIDDeviceSetReport(
        device: Ref,
        report_type: u32,
        report_id: isize,
        report: *const u8,
        length: isize,
    ) -> i32;
    fn IOHIDDeviceGetReport(
        device: Ref,
        report_type: u32,
        report_id: isize,
        report: *mut u8,
        length: *mut isize,
    ) -> i32;
    fn IOHIDDeviceClose(device: Ref, options: u32) -> i32;
    fn IOHIDDeviceScheduleWithRunLoop(device: Ref, run_loop: Ref, mode: Ref);
    fn IOHIDDeviceUnscheduleFromRunLoop(device: Ref, run_loop: Ref, mode: Ref);
    fn IOHIDDeviceCopyMatchingElements(device: Ref, matching: Ref, options: u32) -> Ref;
    fn IOHIDDeviceRegisterInputValueCallback(
        device: Ref,
        callback: Option<extern "C" fn(*mut c_void, i32, *mut c_void, Ref)>,
        context: *mut c_void,
    );
    fn IOHIDDeviceRegisterInputReportCallback(
        device: Ref,
        report: *mut u8,
        length: isize,
        callback: Option<ReportCallback>,
        context: *mut c_void,
    );
    fn IOHIDElementGetType(element: Ref) -> u32;
    fn IOHIDElementGetCookie(element: Ref) -> u32;
    fn IOHIDElementGetUsagePage(element: Ref) -> u32;
    fn IOHIDElementGetUsage(element: Ref) -> u32;
    fn IOHIDElementGetLogicalMin(element: Ref) -> isize;
    fn IOHIDElementGetLogicalMax(element: Ref) -> isize;
    fn IOHIDElementGetReportSize(element: Ref) -> u32;
    fn IOHIDElementGetReportID(element: Ref) -> u32;
    fn IOHIDElementGetReportCount(element: Ref) -> u32;
    fn IOHIDValueGetElement(value: Ref) -> Ref;
    fn IOHIDValueGetLength(value: Ref) -> isize;
    fn IOHIDValueGetIntegerValue(value: Ref) -> isize;
}

type ReportCallback = extern "C" fn(*mut c_void, i32, *mut c_void, u32, u32, *mut u8, isize);

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    static kCFRunLoopDefaultMode: Ref;
    static kCFTypeArrayCallBacks: c_void;
    static kCFTypeDictionaryKeyCallBacks: c_void;
    static kCFTypeDictionaryValueCallBacks: c_void;
    fn CFRunLoopGetCurrent() -> Ref;
    fn CFRunLoopRunInMode(mode: Ref, seconds: f64, return_after_one: u8) -> i32;
    fn CFRetain(object: Ref) -> Ref;
    fn CFRelease(object: Ref);
    fn CFGetTypeID(object: Ref) -> usize;
    fn CFNumberGetTypeID() -> usize;
    fn CFStringGetTypeID() -> usize;
    fn CFDataGetTypeID() -> usize;
    fn CFDataGetLength(data: Ref) -> isize;
    fn CFDataGetBytePtr(data: Ref) -> *const u8;
    fn CFNumberCreate(allocator: Ref, number_type: isize, value: *const c_void) -> Ref;
    fn CFNumberGetValue(number: Ref, number_type: isize, value: *mut c_void) -> u8;
    fn CFStringGetCString(string: Ref, buffer: *mut c_char, size: isize, encoding: u32) -> u8;
    fn CFDictionaryCreate(
        allocator: Ref,
        keys: *const Ref,
        values: *const Ref,
        count: isize,
        key_callbacks: *const c_void,
        value_callbacks: *const c_void,
    ) -> Ref;
    fn CFArrayCreate(
        allocator: Ref,
        values: *const Ref,
        count: isize,
        callbacks: *const c_void,
    ) -> Ref;
    fn CFArrayGetCount(array: Ref) -> isize;
    fn CFArrayGetValueAtIndex(array: Ref, index: isize) -> Ref;
    fn CFSetGetCount(set: Ref) -> isize;
    fn CFSetGetValues(set: Ref, values: *mut Ref);
}

const CF_NUMBER_SINT32: isize = 3;
const CF_STRING_UTF8: u32 = 0x0800_0100;
const USAGE_JOYSTICK: i32 = 4;
const USAGE_GAMEPAD: i32 = 5;
const NOT_PERMITTED: i32 = 0xE000_02E2_u32 as i32;
/// How often the thread looks for pads that came or went.
const LOOK_SECONDS: f64 = 0.5;

const DATABASE: &str = include_str!("../../shared/assets/gamepads/macos_mappings.txt");

/// How a pad's input is understood.
enum Reader {
    Elements(HidPadState),
    /// A PlayStation pad, by whole reports; the last one's state.
    Reports {
        model: HidPadModel,
        bluetooth: bool,
        frame: Option<PadFrame>,
        /// Read when the pad is opened.
        calibration: Calibration,
        /// The motion reports since the last frame.
        motion: MotionMean,
        touches: [PadTouch; PAD_FINGERS],
    },
}

/// A pad HID lists, opened or not.
struct Pad {
    id: u32,
    /// The IOHIDDeviceRef, as a number; the thread alone uses it.
    device: usize,
    name: String,
    kind: u8,
    /// `GCController.supportsHIDDevice`.
    supported: bool,
    since: Instant,
    reader: Reader,
    /// The game thread's word: GameController doesn't have it.
    wanted: bool,
    open: bool,
    /// It could not be opened, and is not tried again until it is plugged in anew.
    refused: bool,
    /// Whether it is open for rumble alone, GameController having the rest.
    outlet: Outlet,
    /// What was last written, and the count Bluetooth DualSense reports carry.
    sent: HidOutput,
    seq: u8,
}

static PADS: Mutex<Vec<Pad>> = Mutex::new(Vec::new());

/// Held while the writer's thread writes a report.
static WRITING: Mutex<()> = Mutex::new(());
/// The process is ending: the writer's thread writes and opens nothing any more.
static ENDING: AtomicBool = AtomicBool::new(false);

fn pad_list() -> MutexGuard<'static, Vec<Pad>> {
    PADS.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The lock, or nothing after a tenth of a second: as the process ends, another thread may hold it for good.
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

/// The pads that are ours to report this frame. `listed`: what GameController has.
pub fn poll(listed: &[(String, u8)]) -> Vec<OtherPad> {
    static START: Once = Once::new();
    START.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("bloom-hid-pads".into())
            .spawn(|| unsafe { run() });
    });
    let mut pads = pad_list();
    if pads.is_empty() {
        return Vec::new();
    }
    let seen: Vec<HidSeen<'_>> = pads
        .iter()
        .map(|pad| HidSeen {
            name: &pad.name,
            kind: pad.kind,
            supported: pad.supported,
            age: pad.since.elapsed().as_secs_f32(),
        })
        .collect();
    let ours = not_handed_out(&seen, listed);
    for (pad, ours) in pads.iter_mut().zip(ours) {
        pad.wanted = ours;
    }
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let now = Instant::now();
    let dt = LAST
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .replace(now)
        .map_or(0.0, |last| now.duration_since(last).as_secs_f32());
    // HID goes on while another app is in front; GameController doesn't, and neither should a game.
    let in_front = app_is_active();
    pads.iter_mut()
        .filter(|pad| pad.wanted && pad.open)
        .map(|pad| {
            let frame = match &mut pad.reader {
                Reader::Elements(state) => state.frame(),
                Reader::Reports { frame, .. } => frame.unwrap_or_default(),
            };
            let extras = match &mut pad.reader {
                Reader::Elements(_) => ExtrasFrame::default(),
                Reader::Reports {
                    model,
                    motion,
                    touches,
                    ..
                } => {
                    let motion = motion.take(dt);
                    ExtrasFrame {
                        features: features(*model),
                        motion: motion.filter(|_| in_front),
                        touches: if in_front {
                            *touches
                        } else {
                            Default::default()
                        },
                    }
                }
            };
            OtherPad {
                id: pad.id,
                extras,
                frame: if in_front {
                    PadFrame {
                        kind: pad.kind,
                        ..frame
                    }
                } else {
                    PadFrame {
                        kind: pad.kind,
                        ..PadFrame::default()
                    }
                },
            }
        })
        .collect()
}

/// Rumble, lights and trigger effects for the PlayStation pads read here, from each one's requests (`numbered`:
/// this frame's pads by id and number, from `poll_pads_and`), counting the rumble's seconds down by `dt`.
/// One report carries them all. It is written only when something changes, on a thread of its own (a
/// write over Bluetooth can take a while). A pad keeps its last report, so everything goes back to rest while
/// another app is in front (requests still running resume when the game is back), and at exit
/// (`stop_at_exit`).
pub fn outputs(input: &mut InputState, numbered: &[(u32, usize)], dt: f32) {
    static AT_EXIT: Once = Once::new();
    AT_EXIT.call_once(|| {
        extern "C" {
            fn atexit(hook: extern "C" fn()) -> i32;
        }
        // SAFETY: a plain function, registered once.
        unsafe { atexit(stop_at_exit) };
    });
    let in_front = app_is_active();
    for &(id, number) in numbered {
        let Some(request) = input.pad_rumble_mut(number) else {
            continue;
        };
        let level = |motor: f32| (motor.clamp(0.0, 1.0) * 255.0) as u8;
        let want = if request[2] > 0.0 && in_front {
            (level(request[0]), level(request[1]))
        } else {
            (0, 0)
        };
        request[2] = (request[2] - dt).max(0.0);
        let asked = if in_front {
            *input.pad_extras_at(number).outputs()
        } else {
            PadOutputs::default()
        };
        let mut pads = pad_list();
        let Some(pad) = pads.iter_mut().find(|pad| pad.id == id && pad.open) else {
            continue;
        };
        let Reader::Reports {
            model, bluetooth, ..
        } = pad.reader
        else {
            continue;
        };
        let want = pad.sent.next(want.0, want.1, &asked);
        if want == pad.sent {
            continue;
        }
        let first_light = want.light.is_some() && pad.sent.light.is_none();
        pad.sent = want;
        pad.seq = pad.seq.wrapping_add(1);
        if first_light {
            if let Some(report) = light_setup_report(model, bluetooth, pad.seq) {
                hand_over(pad.device, Job::Write(report));
                pad.seq = pad.seq.wrapping_add(1);
            }
        }
        let report = output_report(model, bluetooth, pad.seq, &want);
        hand_over(pad.device, Job::Write(report));
    }
}

/// Something for the writer's thread to do with a device.
enum Job {
    Write(Vec<u8>),
    /// Open it for rumble; the pad's id.
    Open(u32),
}

/// Give the writer's thread a job.
fn hand_over(device: usize, job: Job) {
    // (kept until done: the pad may go from the list meanwhile)
    unsafe { CFRetain(device as Ref) };
    if let Err(unsent) = writer().send((device, job)) {
        // no writer thread: nothing will do it or let go of the device
        unsafe { CFRelease(unsent.0 .0 as Ref) };
    }
}

/// The report that ends everything a pad still shows or does, if anything.
fn rest_report(pad: &mut Pad) -> Option<Vec<u8>> {
    let Reader::Reports {
        model, bluetooth, ..
    } = pad.reader
    else {
        return None;
    };
    let rest = pad.sent.next(0, 0, &PadOutputs::default());
    if rest == pad.sent {
        return None;
    }
    pad.sent = rest;
    pad.seq = pad.seq.wrapping_add(1);
    Some(output_report(model, bluetooth, pad.seq, &rest))
}

/// At exit: every pad with an effect running is told to stop, on this thread (the writer's may not run
/// again). A pad keeps its last report and would rumble on until it is switched off.
extern "C" fn stop_at_exit() {
    ENDING.store(true, Ordering::SeqCst);
    let Some(mut pads) = lock_soon(&PADS) else {
        return;
    };
    // The report the writer is at comes first; it writes none after that.
    let _writing = lock_soon(&WRITING);
    let open = |pad: &&mut Pad| pad.open || pad.outlet == Outlet::Open;
    for pad in pads.iter_mut().filter(open) {
        if let Some(report) = rest_report(pad) {
            // SAFETY: the list holds the device until the pad is removed, and the lock is held.
            unsafe { write_report(pad.device, &report) };
        }
    }
}

/// Write an output report to a device (`IOHIDDeviceSetReport`); its result, 0 when written.
///
/// # Safety
/// `device` is an IOHIDDeviceRef the caller holds.
unsafe fn write_report(device: usize, report: &[u8]) -> i32 {
    const OUTPUT: u32 = 1; // kIOHIDReportTypeOutput
    IOHIDDeviceSetReport(
        device as Ref,
        OUTPUT,
        isize::from(report[0]),
        report.as_ptr(),
        report.len() as isize,
    )
}

/// The thread that writes output reports, and lets go of each device when done with it.
fn writer() -> &'static std::sync::mpsc::Sender<(usize, Job)> {
    static WRITER: std::sync::OnceLock<std::sync::mpsc::Sender<(usize, Job)>> =
        std::sync::OnceLock::new();
    WRITER.get_or_init(|| {
        let (send, receive) = std::sync::mpsc::channel::<(usize, Job)>();
        let _ = std::thread::Builder::new()
            .name("bloom-hid-rumble".into())
            .spawn(move || {
                let mut said = false;
                for (device, job) in receive {
                    // SAFETY: retained by `hand_over` until released just below.
                    let result = unsafe { work(device, &job) };
                    unsafe { CFRelease(device as Ref) };
                    if result != 0 && !said {
                        said = true;
                        eprintln!(
                            "bloom: a pad's rumble and lights could not be written over HID (error {:#x})",
                            result as u32
                        );
                    }
                }
            });
        send
    })
}

/// One job; the result of a write that failed, else 0.
///
/// # Safety
/// `device` is an IOHIDDeviceRef the caller holds.
unsafe fn work(device: usize, job: &Job) -> i32 {
    match job {
        Job::Write(report) => {
            let _writing = WRITING
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if ENDING.load(Ordering::SeqCst) {
                return 0;
            }
            write_report(device, report)
        }
        Job::Open(id) => {
            if !ENDING.load(Ordering::SeqCst) {
                rumble::open_for_rumble(*id, device);
            }
            0
        }
    }
}

fn app_is_active() -> bool {
    let Some(class) = AnyClass::get(c"NSApplication") else {
        return true;
    };
    unsafe {
        let app: *const AnyObject = msg_send![class, sharedApplication];
        if app.is_null() {
            return true;
        }
        let active: Bool = msg_send![app, isActive];
        active.as_bool()
    }
}

// ---- the thread ---------------------------------------------------------------

/// An opened device's report buffer, which must stay where it is until the callback is gone.
struct Buffer {
    device: usize,
    report: Box<[u8]>,
}

unsafe fn run() {
    let manager = IOHIDManagerCreate(std::ptr::null(), 0);
    if manager.is_null() {
        return;
    }
    let matching = gamepads_and_joysticks();
    IOHIDManagerSetDeviceMatchingMultiple(manager, matching);
    CFRelease(matching);
    // Only for its notices of devices that come and go: the manager itself is never opened.
    IOHIDManagerScheduleWithRunLoop(manager, CFRunLoopGetCurrent(), kCFRunLoopDefaultMode);
    let mut next_id = 1u32;
    let mut buffers: Vec<Buffer> = Vec::new();
    loop {
        objc2::rc::autoreleasepool(|_| {
            look(manager, &mut next_id, &mut buffers);
            open_and_close(&mut buffers);
        });
        let began = Instant::now();
        CFRunLoopRunInMode(kCFRunLoopDefaultMode, LOOK_SECONDS, 0);
        // (it returns at once when there is nothing to wait for)
        let left = LOOK_SECONDS - began.elapsed().as_secs_f64();
        if left > 0.01 {
            std::thread::sleep(std::time::Duration::from_secs_f64(left));
        }
    }
}

/// `[{DeviceUsagePage: 1, DeviceUsage: 5}, {DeviceUsagePage: 1, DeviceUsage: 4}]`
unsafe fn gamepads_and_joysticks() -> Ref {
    let page_key = NSString::from_str("DeviceUsagePage");
    let usage_key = NSString::from_str("DeviceUsage");
    let keys = [key(&page_key), key(&usage_key)];
    let number = |value: i32| {
        CFNumberCreate(
            std::ptr::null(),
            CF_NUMBER_SINT32,
            (&value as *const i32).cast(),
        )
    };
    let matches = [USAGE_GAMEPAD, USAGE_JOYSTICK].map(|usage| {
        let values = [number(1), number(usage)];
        let dictionary = CFDictionaryCreate(
            std::ptr::null(),
            keys.as_ptr(),
            values.as_ptr(),
            2,
            std::ptr::addr_of!(kCFTypeDictionaryKeyCallBacks),
            std::ptr::addr_of!(kCFTypeDictionaryValueCallBacks),
        );
        for value in values {
            CFRelease(value);
        }
        dictionary
    });
    let array = CFArrayCreate(
        std::ptr::null(),
        matches.as_ptr(),
        2,
        std::ptr::addr_of!(kCFTypeArrayCallBacks),
    );
    for dictionary in matches {
        CFRelease(dictionary);
    }
    array
}

/// An NSString is a CFString.
fn key(string: &NSString) -> Ref {
    (string as *const NSString).cast()
}

unsafe fn property_number(device: Ref, name: &str) -> Option<i32> {
    let value = IOHIDDeviceGetProperty(device, key(&NSString::from_str(name)));
    if value.is_null() || CFGetTypeID(value) != CFNumberGetTypeID() {
        return None;
    }
    let mut out = 0i32;
    CFNumberGetValue(value, CF_NUMBER_SINT32, (&mut out as *mut i32).cast());
    Some(out)
}

unsafe fn property_text(device: Ref, name: &str) -> String {
    let value = IOHIDDeviceGetProperty(device, key(&NSString::from_str(name)));
    if value.is_null() || CFGetTypeID(value) != CFStringGetTypeID() {
        return String::new();
    }
    let mut buffer = [0 as c_char; 256];
    if CFStringGetCString(value, buffer.as_mut_ptr(), 256, CF_STRING_UTF8) == 0 {
        return String::new();
    }
    std::ffi::CStr::from_ptr(buffer.as_ptr())
        .to_string_lossy()
        .into_owned()
}

/// Note the pads that came, forget those that went.
unsafe fn look(manager: Ref, next_id: &mut u32, buffers: &mut Vec<Buffer>) {
    let set = IOHIDManagerCopyDevices(manager);
    let mut devices: Vec<Ref> = Vec::new();
    if !set.is_null() {
        devices = vec![std::ptr::null(); CFSetGetCount(set).max(0) as usize];
        CFSetGetValues(set, devices.as_mut_ptr());
    }
    let here = |device: usize| devices.iter().any(|&d| d as usize == device);
    let gone: Vec<Pad> = {
        let mut pads = pad_list();
        let (stay, gone): (Vec<Pad>, Vec<Pad>) = pads.drain(..).partition(|pad| here(pad.device));
        *pads = stay;
        gone
    };
    for pad in gone {
        if pad.open {
            close(pad.device as Ref, buffers);
        } else if pad.outlet == Outlet::Open {
            IOHIDDeviceClose(pad.device as Ref, 0);
        }
        CFRelease(pad.device as Ref);
    }
    for &device in &devices {
        if pad_list().iter().any(|pad| pad.device == device as usize) {
            continue;
        }
        if let Some(pad) = describe(device, next_id) {
            CFRetain(device);
            pad_list().push(pad);
        }
    }
    if !set.is_null() {
        CFRelease(set);
    }
}

/// `None` for a device that is no pad; it is looked at again each time, which opens nothing.
unsafe fn describe(device: Ref, next_id: &mut u32) -> Option<Pad> {
    let number = |name: &str| property_number(device, name).unwrap_or(0);
    let who = HidIdentity {
        vendor: number("VendorID") as u16,
        product: number("ProductID") as u16,
        version: number("VersionNumber") as u16,
        name: property_text(device, "Product"),
        joystick: number("PrimaryUsage") != USAGE_GAMEPAD,
    };
    if std::env::var("BLOOM_PAD_HID_DUMP").as_deref() == Ok("1") {
        dump(device, &who);
    }
    let (reader, kind) = match model_for(who.vendor, who.product) {
        Some(model) => (
            Reader::Reports {
                model,
                bluetooth: property_text(device, "Transport").starts_with("Bluetooth"),
                frame: None,
                calibration: Calibration::default(),
                motion: MotionMean::default(),
                touches: Default::default(),
            },
            GAMEPAD_KIND_PLAYSTATION,
        ),
        None => {
            let state = HidPadState::new(DATABASE, &who, &elements(device))?;
            let kind = state.kind();
            (Reader::Elements(state), kind)
        }
    };
    let id = *next_id;
    *next_id += 1;
    Some(Pad {
        id,
        device: device as usize,
        kind: if kind == GAMEPAD_KIND_UNKNOWN {
            GAMEPAD_KIND_OTHER
        } else {
            kind
        },
        supported: gamecontroller_supports(device),
        name: who.name,
        since: Instant::now(),
        reader,
        wanted: false,
        open: false,
        refused: false,
        outlet: Outlet::Closed,
        sent: HidOutput::default(),
        seq: 0,
    })
}

unsafe fn gamecontroller_supports(device: Ref) -> bool {
    let Some(class) = AnyClass::get(c"GCController") else {
        return false;
    };
    // (macOS 11 and later)
    let answers: Bool = msg_send![
        class,
        respondsToSelector: objc2::sel!(supportsHIDDevice:)
    ];
    if !answers.as_bool() {
        return false;
    }
    // objc2 checks an argument's type against the method's, and this one's is a CF struct pointer.
    type Supports = unsafe extern "C" fn(*const AnyClass, objc2::runtime::Sel, Ref) -> Bool;
    extern "C" {
        fn objc_msgSend();
    }
    let supports: Supports = std::mem::transmute(objc_msgSend as *const c_void);
    supports(class, objc2::sel!(supportsHIDDevice:), device).as_bool()
}

/// `BLOOM_PAD_HID_DUMP=1`: the device and its output and feature elements, on stderr.
/// (Once per device: one that is no pad is described again each time the thread looks.)
unsafe fn dump(device: Ref, who: &HidIdentity) {
    static DUMPED: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    {
        let mut dumped = DUMPED
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if dumped.contains(&(device as usize)) {
            return;
        }
        dumped.push(device as usize);
    }
    let number = |name: &str| property_number(device, name).unwrap_or(0);
    eprintln!(
        "bloom pad dump: \"{}\" vendor {:04x} product {:04x} version {:04x} transport \"{}\" usage {}:{} \
         max report bytes in {} out {} feature {}",
        who.name,
        who.vendor,
        who.product,
        who.version,
        property_text(device, "Transport"),
        number("PrimaryUsagePage"),
        number("PrimaryUsage"),
        number("MaxInputReportSize"),
        number("MaxOutputReportSize"),
        number("MaxFeatureReportSize"),
    );
    let descriptor = IOHIDDeviceGetProperty(device, key(&NSString::from_str("ReportDescriptor")));
    if !descriptor.is_null() && CFGetTypeID(descriptor) == CFDataGetTypeID() {
        let length = CFDataGetLength(descriptor).max(0) as usize;
        let bytes = CFDataGetBytePtr(descriptor);
        if !bytes.is_null() {
            let hex: String = std::slice::from_raw_parts(bytes, length)
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect();
            eprintln!("bloom pad dump:   report descriptor ({length} bytes) {hex}");
        }
    }
    let array = IOHIDDeviceCopyMatchingElements(device, std::ptr::null(), 0);
    if array.is_null() {
        eprintln!("bloom pad dump:   (no elements)");
        return;
    }
    let mut shown = 0;
    for index in 0..CFArrayGetCount(array) {
        let element = CFArrayGetValueAtIndex(array, index);
        if element.is_null() {
            continue;
        }
        let what = match IOHIDElementGetType(element) {
            129 => "output",
            257 => "feature",
            _ => continue,
        };
        shown += 1;
        eprintln!(
            "bloom pad dump:   {what} report {} usage {:#06x}:{:#06x} bits {} count {} range {}..{} cookie {}",
            IOHIDElementGetReportID(element),
            IOHIDElementGetUsagePage(element),
            IOHIDElementGetUsage(element),
            IOHIDElementGetReportSize(element),
            IOHIDElementGetReportCount(element),
            IOHIDElementGetLogicalMin(element),
            IOHIDElementGetLogicalMax(element),
            IOHIDElementGetCookie(element),
        );
    }
    if shown == 0 {
        eprintln!("bloom pad dump:   no output or feature elements");
    }
    CFRelease(array);
}

unsafe fn elements(device: Ref) -> Vec<HidElement> {
    let array = IOHIDDeviceCopyMatchingElements(device, std::ptr::null(), 0);
    if array.is_null() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for index in 0..CFArrayGetCount(array) {
        let element = CFArrayGetValueAtIndex(array, index);
        // Input_Misc, Input_Button, Input_Axis
        if element.is_null() || !(1..=3).contains(&IOHIDElementGetType(element)) {
            continue;
        }
        let limit = |value: isize| value.clamp(i32::MIN as isize, i32::MAX as isize) as i32;
        out.push(HidElement {
            cookie: IOHIDElementGetCookie(element),
            page: IOHIDElementGetUsagePage(element) as u16,
            usage: IOHIDElementGetUsage(element) as u16,
            min: limit(IOHIDElementGetLogicalMin(element)),
            max: limit(IOHIDElementGetLogicalMax(element)),
            bits: IOHIDElementGetReportSize(element),
        });
    }
    CFRelease(array);
    out
}

/// Open what the game thread wants, close what it no longer wants.
unsafe fn open_and_close(buffers: &mut Vec<Buffer>) {
    let changes: Vec<(u32, usize, bool, bool)> = pad_list()
        .iter()
        .filter(|pad| pad.wanted != pad.open && !(pad.wanted && pad.refused))
        // (the writer's thread is opening it: next time)
        .filter(|pad| pad.outlet != Outlet::Opening)
        .map(|pad| {
            let reports = matches!(pad.reader, Reader::Reports { .. });
            (pad.id, pad.device, pad.wanted, reports)
        })
        .collect();
    for (id, device, wanted, reports) in changes {
        // Not under the lock: opening can wait for the player's answer.
        let result = if wanted {
            close_outlet(id, device);
            let result = open(id, device as Ref, reports, buffers);
            if result == 0 {
                calibrate(id, device as Ref);
            }
            result
        } else {
            // GameController has it now, and finds it at rest.
            let report = pad_list()
                .iter_mut()
                .find(|pad| pad.id == id)
                .and_then(rest_report);
            if let Some(report) = report {
                write_report(device, &report);
            }
            close(device as Ref, buffers);
            0
        };
        let mut pads = pad_list();
        let Some(pad) = pads.iter_mut().find(|pad| pad.id == id) else {
            continue;
        };
        if result == 0 {
            pad.open = wanted;
        } else {
            pad.refused = true;
        }
        match (wanted, result) {
            (false, _) => {}
            (true, 0) => {
                let layout = match &pad.reader {
                    Reader::Elements(state) if state.known() => "known layout",
                    Reader::Elements(_) => "common layout",
                    Reader::Reports { .. } => "PlayStation reports",
                };
                eprintln!(
                    "bloom: {} is read over HID, as GameController doesn't list it ({layout})",
                    pad.name
                );
            }
            (true, NOT_PERMITTED) => eprintln!(
                "bloom: macOS doesn't let this app read {}. Allow it under System Settings, Privacy & \
                 Security, Input Monitoring, and start the app again. (A sandboxed app also needs the \
                 entitlement com.apple.security.device.usb, or .bluetooth.)",
                pad.name
            ),
            (true, error) => {
                eprintln!(
                    "bloom: {} could not be opened over HID (error {:#x})",
                    pad.name, error as u32
                );
            }
        }
    }
}

/// GameController let go of a pad that was open for its rumble: rest, and close it, to be opened for reading.
unsafe fn close_outlet(id: u32, device: usize) {
    let report = {
        let mut pads = pad_list();
        let Some(pad) = pads.iter_mut().find(|pad| pad.id == id) else {
            return;
        };
        if pad.outlet != Outlet::Open {
            return;
        }
        pad.outlet = Outlet::Closed;
        rest_report(pad)
    };
    if let Some(report) = report {
        write_report(device, &report);
    }
    IOHIDDeviceClose(device as Ref, 0);
}

unsafe fn open(id: u32, device: Ref, reports: bool, buffers: &mut Vec<Buffer>) -> i32 {
    let result = IOHIDDeviceOpen(device, 0);
    if result != 0 {
        return result;
    }
    let context = id as usize as *mut c_void;
    if reports {
        let size = property_number(device, "MaxInputReportSize").unwrap_or(0);
        buffers.push(Buffer {
            device: device as usize,
            report: vec![0u8; size.clamp(64, 4096) as usize].into_boxed_slice(),
        });
        if let Some(buffer) = buffers.last_mut() {
            IOHIDDeviceRegisterInputReportCallback(
                device,
                buffer.report.as_mut_ptr(),
                buffer.report.len() as isize,
                Some(report_came),
                context,
            );
        }
    } else {
        IOHIDDeviceRegisterInputValueCallback(device, Some(value_came), context);
    }
    IOHIDDeviceScheduleWithRunLoop(device, CFRunLoopGetCurrent(), kCFRunLoopDefaultMode);
    0
}

/// Read an opened PlayStation pad's sensor calibration, on this thread: it can take a moment. Over Bluetooth
/// this also makes the pad send motion and touch at all.
unsafe fn calibrate(id: u32, device: Ref) {
    const FEATURE: u32 = 2; // kIOHIDReportTypeFeature
    let reader = pad_list()
        .iter()
        .find(|pad| pad.id == id)
        .and_then(|pad| match pad.reader {
            Reader::Reports {
                model, bluetooth, ..
            } => Some((model, bluetooth)),
            Reader::Elements(_) => None,
        });
    let Some((model, bluetooth)) = reader else {
        return;
    };
    let (report_id, length) = calibration_request(model, bluetooth);
    let mut report = vec![0u8; length];
    report[0] = report_id;
    let mut got = length as isize;
    let result = IOHIDDeviceGetReport(
        device,
        FEATURE,
        isize::from(report_id),
        report.as_mut_ptr(),
        &mut got,
    );
    if result != 0 {
        return; // the nominal scale stays
    }
    report.truncate(got.max(0) as usize);
    let read = Calibration::parse(model, bluetooth, &report);
    if let Some(pad) = pad_list().iter_mut().find(|pad| pad.id == id) {
        if let Reader::Reports { calibration, .. } = &mut pad.reader {
            *calibration = read;
        }
    }
}

unsafe fn close(device: Ref, buffers: &mut Vec<Buffer>) {
    IOHIDDeviceUnscheduleFromRunLoop(device, CFRunLoopGetCurrent(), kCFRunLoopDefaultMode);
    let at = buffers.iter().position(|b| b.device == device as usize);
    if let Some(at) = at {
        let mut buffer = buffers.swap_remove(at);
        IOHIDDeviceRegisterInputReportCallback(
            device,
            buffer.report.as_mut_ptr(),
            buffer.report.len() as isize,
            None,
            std::ptr::null_mut(),
        );
        IOHIDDeviceClose(device, 0);
        drop(buffer);
    } else {
        IOHIDDeviceRegisterInputValueCallback(device, None, std::ptr::null_mut());
        IOHIDDeviceClose(device, 0);
    }
}

extern "C" fn value_came(context: *mut c_void, result: i32, _sender: *mut c_void, value: Ref) {
    if result != 0 || value.is_null() {
        return;
    }
    let (cookie, number) = unsafe {
        // Longer ones are no buttons and no axes.
        if !(1..=4).contains(&IOHIDValueGetLength(value)) {
            return;
        }
        (
            IOHIDElementGetCookie(IOHIDValueGetElement(value)),
            IOHIDValueGetIntegerValue(value) as i32,
        )
    };
    let id = context as usize as u32;
    if let Some(pad) = pad_list().iter_mut().find(|pad| pad.id == id) {
        if let Reader::Elements(state) = &mut pad.reader {
            state.value(cookie, number);
        }
    }
}

extern "C" fn report_came(
    context: *mut c_void,
    result: i32,
    _sender: *mut c_void,
    _report_type: u32,
    _report_id: u32,
    report: *mut u8,
    length: isize,
) {
    if result != 0 || report.is_null() || length <= 0 {
        return;
    }
    let bytes = unsafe { std::slice::from_raw_parts(report, length as usize) };
    let id = context as usize as u32;
    if let Some(pad) = pad_list().iter_mut().find(|pad| pad.id == id) {
        if let Reader::Reports {
            model,
            bluetooth,
            frame,
            calibration,
            motion,
            touches,
        } = &mut pad.reader
        {
            if let Some(new) = parse_report(*model, *bluetooth, bytes) {
                *frame = Some(new);
            }
            if let Some(extras) = parse_extras(*model, *bluetooth, calibration, bytes) {
                motion.push(extras.motion);
                *touches = extras.touches;
            }
        }
    }
}
