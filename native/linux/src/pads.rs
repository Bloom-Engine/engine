//! Pads on Linux through evdev (/dev/input/eventN): up to four, coming and going, with rumble, motion, touchpad and
//! lights as far as the kernel's driver and the player's access rights allow. What the numbers mean is
//! `bloom_shared::linux_pads`' and `pad_maps`' business, what is written `pad_writer`'s.
//!
//! A thread looks for nodes once a second and opens them; the game's thread reads the open ones, which never
//! waits. Where the pads' evdev nodes may not be read, `joystick` reads the first pad as before.

use crate::joystick::JsPad;
use crate::pad_writer::{names, PadWriter, RawModel};
use bloom_shared::hid_pads::model_for;
use bloom_shared::input::{InputState, PadFrame, PadSlots, BUTTON_MISC};
use bloom_shared::linux_pads::*;
use bloom_shared::pad_extras::{
    ExtrasFrame, MotionMean, PadOutputs, FEATURE_MOTION, FEATURE_TOUCHPAD,
};
use std::collections::HashMap;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Once, Weak};
use std::time::{Duration, Instant};

const INPUT_DIR: &str = "/dev/input";
const LOOK_EVERY: Duration = Duration::from_secs(1);
/// A pad's lights and its hidraw device may turn up, or become accessible, after its node: how often to look again.
const LOOKS: u32 = 5;
/// How long the first frame waits for the pads that are there already.
const FIRST_LOOK: Duration = Duration::from_millis(250);
/// How long the end of the game waits for one pad's effects to end.
const REST_LIMIT: Duration = Duration::from_millis(200);
const BUS_BLUETOOTH: u16 = 0x05;

/// Whether the game's window has the keyboard (`lib.rs` tells from X11's events).
pub static IN_FRONT: AtomicBool = AtomicBool::new(true);

// ---- the kernel's interface (linux/input.h) -----------------------------------

const fn ior(number: u32, size: usize) -> u32 {
    (2 << 30) | ((size as u32) << 16) | ((b'E' as u32) << 8) | number
}

/// One of the EVIOCG* calls that fill a buffer.
fn get<T: Copy>(file: &File, number: u32, out: &mut [T]) -> bool {
    let request = ior(number, std::mem::size_of_val(out));
    // SAFETY: the request says how many bytes there are, and any bytes make a valid `T` (numbers all).
    unsafe { libc::ioctl(file.as_raw_fd(), request as _, out.as_mut_ptr()) >= 0 }
}

const BTN_LEFT: u16 = 0x110;
const ID: u32 = 0x02;
const NAME: u32 = 0x06;
const PROPS: u32 = 0x09;
const TOUCH_SLOTS: u32 = 0x0a;
const KEYS_HELD: u32 = 0x18;
const BITS: u32 = 0x20;
const ABS: u32 = 0x40;

fn abs_info(file: &File, code: u16) -> Option<libc::input_absinfo> {
    let mut info = [libc::input_absinfo {
        value: 0,
        minimum: 0,
        maximum: 0,
        fuzz: 0,
        flat: 0,
        resolution: 0,
    }];
    get(file, ABS + u32::from(code), &mut info).then_some(info[0])
}

enum Kind {
    Pad(EvdevPad),
    Motion(EvdevMotion),
    Touchpad(EvdevTouchpad),
}

impl Kind {
    fn event(&mut self, kind: u16, code: u16, value: i32) {
        match self {
            Self::Pad(pad) => pad.event(kind, code, value),
            Self::Motion(motion) => motion.event(kind, code, value),
            Self::Touchpad(touchpad) => touchpad.event(kind, code, value),
        }
    }
}

struct Node {
    file: Arc<File>,
    /// Its device number (`OPEN`).
    device: u64,
    /// The pad's device in /sys, which its nodes share; None for a virtual pad.
    hid: Option<PathBuf>,
    kind: Kind,
    /// Events were lost: the rest of this packet is worth nothing.
    dropped: bool,
}

impl Node {
    /// Everything as it is now; the events only tell what changes.
    fn read_state(&mut self) {
        let mut held = [0u8; KEY_BYTES];
        let mut slots = [[0i32; 1 + bloom_shared::pad_extras::PAD_FINGERS]; 3];
        let codes = [ABS_MT_TRACKING_ID, ABS_MT_POSITION_X, ABS_MT_POSITION_Y];
        match &mut self.kind {
            Kind::Pad(pad) => {
                if get(&self.file, KEYS_HELD, &mut held) {
                    for code in 0..(KEY_BYTES * 8) as u16 {
                        pad.event(EV_KEY, code, i32::from(has_bit(&held, code)));
                    }
                }
                for code in pad.axis_codes().collect::<Vec<_>>() {
                    if let Some(info) = abs_info(&self.file, code) {
                        pad.event(EV_ABS, code, info.value);
                    }
                }
            }
            Kind::Motion(motion) => {
                for code in 0..6 {
                    if let Some(info) = abs_info(&self.file, code) {
                        motion.event(EV_ABS, code, info.value);
                    }
                }
            }
            Kind::Touchpad(touchpad) => {
                for (values, code) in slots.iter_mut().zip(codes) {
                    values[0] = i32::from(code);
                    if !get(&self.file, TOUCH_SLOTS, values) {
                        continue;
                    }
                    for (slot, value) in values[1..].iter().enumerate() {
                        touchpad.event(EV_ABS, ABS_MT_SLOT, slot as i32);
                        touchpad.event(EV_ABS, code, *value);
                    }
                }
                if let Some(info) = abs_info(&self.file, ABS_MT_SLOT) {
                    touchpad.event(EV_ABS, ABS_MT_SLOT, info.value);
                }
                if get(&self.file, KEYS_HELD, &mut held) {
                    let down = i32::from(has_bit(&held, BTN_LEFT));
                    touchpad.event(EV_KEY, BTN_LEFT, down);
                }
            }
        }
    }

    /// Read what has come; `packet` is called after every complete one. False once the device is gone.
    fn read(&mut self, mut packet: impl FnMut(&Kind)) -> bool {
        const MANY: usize = 64;
        let size = std::mem::size_of::<libc::input_event>();
        // SAFETY: numbers all.
        let mut events: [libc::input_event; MANY] = unsafe { std::mem::zeroed() };
        // (a bound, so that no device can hold up a frame)
        for _ in 0..64 {
            // SAFETY: the buffer is as long as said.
            let got = unsafe {
                libc::read(
                    self.file.as_raw_fd(),
                    events.as_mut_ptr().cast(),
                    size * MANY,
                )
            };
            if got <= 0 {
                let error = std::io::Error::last_os_error().raw_os_error();
                return got < 0 && matches!(error, Some(libc::EAGAIN | libc::EINTR));
            }
            let count = got as usize / size;
            for event in &events[..count] {
                match (event.type_, event.code) {
                    (EV_SYN, SYN_DROPPED) => self.dropped = true,
                    (EV_SYN, SYN_REPORT) => {
                        if std::mem::take(&mut self.dropped) {
                            self.read_state();
                        }
                        packet(&self.kind);
                    }
                    (kind, code) if !self.dropped => self.kind.event(kind, code, event.value),
                    _ => {}
                }
            }
            if count < MANY {
                break;
            }
        }
        true
    }
}

// ---- the thread that looks for pads -------------------------------------------

enum Found {
    Pad(Node, Arc<PadWriter>),
    /// Motion or touchpad.
    Part(Node),
    Js(JsPad),
}

/// Found and opened, for the game's thread to take; and whether the first look is over.
static FOUND: Mutex<(Vec<Found>, bool)> = Mutex::new((Vec::new(), false));
static FIRST_DONE: Condvar = Condvar::new();
/// The game's thread has a `Found::Js`, or will.
static JS_IN_USE: AtomicBool = AtomicBool::new(false);

/// The device numbers of the nodes that are open. The game's thread takes one out when its device is gone.
static OPEN: Mutex<Vec<u64>> = Mutex::new(Vec::new());

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn open_ones() -> MutexGuard<'static, Vec<u64>> {
    lock(&OPEN)
}

enum Opened {
    Pad(Node, Arc<PadWriter>, RawModel, NodeRole),
    /// Motion or touchpad.
    Part(Node),
    /// Not for us.
    Other,
    /// We may not read it, or not yet: the system gives access a moment after a device appears.
    Denied,
}

fn open_node(name: &str, device: u64) -> Opened {
    let path = Path::new(INPUT_DIR).join(name);
    let open = |write: bool| {
        std::fs::OpenOptions::new()
            .read(true)
            .write(write)
            .custom_flags(libc::O_NONBLOCK)
            .open(&path)
    };
    // Rumble needs writing.
    let (file, writable) = match open(true) {
        Ok(file) => (file, true),
        Err(_) => match open(false) {
            Ok(file) => (file, false),
            Err(_) => return Opened::Denied,
        },
    };
    let mut keys = [0u8; KEY_BYTES];
    let mut axes = [0u8; ABS_BYTES];
    let mut props = [0u8; PROP_BYTES];
    let mut effects = [0u8; FF_BYTES];
    get(&file, BITS + u32::from(EV_KEY), &mut keys);
    get(&file, BITS + u32::from(EV_ABS), &mut axes);
    get(&file, PROPS, &mut props);
    // struct input_id: bus, vendor, product, version
    let mut id = [0u16; 4];
    get(&file, ID, &mut id);
    let [bus, vendor, product, _] = id;
    let Some(role) = role(&keys, &axes, &props, bus) else {
        return Opened::Other;
    };
    get(&file, BITS + u32::from(EV_FF), &mut effects);
    let mut title = [0u8; 256];
    get(&file, NAME, &mut title);
    let end = title.iter().position(|b| *b == 0).unwrap_or(title.len());
    let title = String::from_utf8_lossy(&title[..end]);
    let ignored = std::env::var("SDL_GAMECONTROLLER_IGNORE_DEVICES").unwrap_or_default();
    if is_ignored(&ignored, vendor, product) {
        return Opened::Other;
    }
    let hid = Path::new("/sys/class/input")
        .join(name)
        .join("device/device")
        .canonicalize()
        .ok();
    let driver = hid
        .as_ref()
        .and_then(|hid| hid.join("driver").canonicalize().ok())
        .and_then(|driver| Some(driver.file_name()?.to_string_lossy().into_owned()))
        .unwrap_or_default();
    let axes: Vec<(u16, AbsRange)> = set_bits(&axes)
        .into_iter()
        .filter_map(|code| {
            let info = abs_info(&file, code)?;
            let range = AbsRange {
                min: info.minimum,
                max: info.maximum,
                flat: info.flat,
                resolution: info.resolution,
            };
            Some((code, range))
        })
        .collect();
    let kind = match role {
        NodeRole::Pad | NodeRole::Stick => {
            Kind::Pad(EvdevPad::new(&title, &driver, &set_bits(&keys), &axes))
        }
        NodeRole::Motion => match EvdevMotion::new(&title, &driver, &axes) {
            Some(motion) => Kind::Motion(motion),
            None => return Opened::Other,
        },
        NodeRole::Touchpad => match EvdevTouchpad::new(&axes) {
            // (a laptop's own touchpad is none of a pad's)
            Some(touchpad) if model_for(vendor, product).is_some() => Kind::Touchpad(touchpad),
            _ => return Opened::Other,
        },
    };
    let file = Arc::new(file);
    let motors = (writable && has_bit(&effects, FF_RUMBLE)).then(|| file.clone());
    let mut node = Node {
        file,
        device,
        hid,
        kind,
        dropped: false,
    };
    node.read_state();
    if !matches!(node.kind, Kind::Pad(_)) {
        return Opened::Part(node);
    }
    let model = model_for(vendor, product).map(|model| (model, bus == BUS_BLUETOOTH));
    Opened::Pad(node, PadWriter::start(motors), model, role)
}

/// Whether the first joystick's evdev node is one of `denied`, or can't be found at all.
fn js_is_all_we_get(denied: &[String]) -> bool {
    let nodes = names(Path::new("/sys/class/input/js0/device"));
    let mut events = nodes.iter().filter(|name| name.starts_with("event"));
    match events.next() {
        Some(event) => denied.contains(event) || !Path::new(INPUT_DIR).join(event).exists(),
        None => true,
    }
}

fn look_for_pads() {
    // Nodes that are nothing for us, and when each last changed: the same name may be another device later.
    let mut others: HashMap<String, (i64, i64)> = HashMap::new();
    let mut fresh: Vec<(Weak<PadWriter>, Option<PathBuf>, RawModel, u32)> = Vec::new();
    loop {
        let mut nodes = names(Path::new(INPUT_DIR));
        nodes.retain(|name| name.starts_with("event"));
        nodes.sort_by_key(|name| name[5..].parse::<u32>().unwrap_or(u32::MAX));
        others.retain(|name, _| nodes.contains(name));
        let (mut pads, mut sticks, mut parts, mut denied) = (vec![], vec![], vec![], vec![]);
        for name in nodes {
            let Ok(meta) = std::fs::metadata(Path::new(INPUT_DIR).join(&name)) else {
                continue;
            };
            let stamp = (meta.ctime(), meta.ctime_nsec());
            if others.get(&name) == Some(&stamp) || open_ones().contains(&meta.rdev()) {
                continue;
            }
            match open_node(&name, meta.rdev()) {
                Opened::Denied => denied.push(name),
                Opened::Other => {
                    others.insert(name, stamp);
                }
                Opened::Part(node) => {
                    open_ones().push(node.device);
                    parts.push(Found::Part(node));
                }
                Opened::Pad(node, writer, model, role) => {
                    open_ones().push(node.device);
                    writer.look(node.hid.as_deref(), model);
                    fresh.push((Arc::downgrade(&writer), node.hid.clone(), model, LOOKS));
                    let list = if role == NodeRole::Pad {
                        &mut pads
                    } else {
                        &mut sticks
                    };
                    list.push(Found::Pad(node, writer));
                }
            }
        }
        fresh.retain_mut(|(writer, hid, model, looks)| {
            let Some(writer) = writer.upgrade() else {
                return false;
            };
            writer.look(hid.as_deref(), *model);
            *looks -= 1;
            *looks > 0
        });
        if open_ones().is_empty() && !JS_IN_USE.load(Ordering::Acquire) && js_is_all_we_get(&denied)
        {
            if let Some(js) = JsPad::open() {
                JS_IN_USE.store(true, Ordering::Release);
                parts.push(Found::Js(js));
            }
        }
        let mut found = lock(&FOUND);
        // A gamepad gets a lower number than something with joystick codes only.
        found.0.extend(pads.into_iter().chain(sticks).chain(parts));
        found.1 = true;
        drop(found);
        FIRST_DONE.notify_all();
        std::thread::sleep(LOOK_EVERY);
    }
}

// ---- the game's thread --------------------------------------------------------

struct Pad {
    id: u32,
    node: Node,
    writer: Arc<PadWriter>,
}

struct Part {
    node: Node,
    /// The motion packets since the last frame.
    mean: MotionMean,
}

#[derive(PartialEq)]
enum Source {
    Evdev(u32),
    Js,
}

struct Pads {
    slots: PadSlots<Source>,
    next_id: u32,
    pads: Vec<Pad>,
    parts: Vec<Part>,
    js: Option<JsPad>,
    last: Option<Instant>,
}

static PADS: Mutex<Pads> = Mutex::new(Pads {
    slots: PadSlots::new(),
    next_id: 0,
    pads: Vec::new(),
    parts: Vec::new(),
    js: None,
    last: None,
});

/// Start looking for pads, and give those that are there already a moment to be found: a game may ask in its first
/// frame.
fn start() {
    let _ = std::thread::Builder::new()
        .name("bloom-pads".into())
        .spawn(look_for_pads)
        .map(|_| {
            let found = lock(&FOUND);
            let _ = FIRST_DONE.wait_timeout_while(found, FIRST_LOOK, |found| !found.1);
        });
    extern "C" {
        fn atexit(hook: extern "C" fn()) -> i32;
    }
    // SAFETY: a plain function, registered once.
    unsafe { atexit(rest_at_exit) };
}

/// At exit: nothing a pad plays or shows shall outlast the game.
extern "C" fn rest_at_exit() {
    // (not waiting for a lock the exiting thread itself may hold)
    let Ok(pads) = PADS.try_lock() else {
        return;
    };
    for pad in &pads.pads {
        pad.writer.rest(REST_LIMIT);
    }
}

fn gone(node: &Node) {
    open_ones().retain(|device| *device != node.device);
}

/// Call once a frame, before `begin_frame`.
pub fn poll(input: &mut InputState) {
    static START: Once = Once::new();
    START.call_once(start);
    lock(&PADS).poll(input);
}

impl Pads {
    fn poll(&mut self, input: &mut InputState) {
        let now = Instant::now();
        let dt = self
            .last
            .replace(now)
            .map_or(0.0, |last| now.duration_since(last).as_secs_f32());
        let in_front = IN_FRONT.load(Ordering::Relaxed);
        self.slots.begin_poll();
        for found in std::mem::take(&mut lock(&FOUND).0) {
            match found {
                Found::Pad(node, writer) => {
                    self.next_id += 1;
                    self.pads.push(Pad {
                        id: self.next_id,
                        node,
                        writer,
                    });
                }
                Found::Part(node) => self.parts.push(Part {
                    node,
                    mean: MotionMean::default(),
                }),
                Found::Js(js) => self.js = Some(js),
            }
        }
        self.poll_js(input);

        self.parts.retain_mut(|part| {
            let mean = &mut part.mean;
            let alive = part.node.read(|kind| {
                if let Kind::Motion(motion) = kind {
                    mean.push(motion.sample());
                }
            });
            if !alive {
                gone(&part.node);
            }
            alive
        });

        let (slots, parts) = (&mut self.slots, &mut self.parts);
        self.pads.retain_mut(|pad| {
            let number = slots.claim(Source::Evdev(pad.id));
            // Its other nodes.
            let hid = pad.node.hid.as_ref();
            let mut extras = ExtrasFrame {
                features: pad.writer.features(),
                ..ExtrasFrame::default()
            };
            let mut click = false;
            for part in parts.iter_mut() {
                if hid.is_none() || part.node.hid.as_ref() != hid {
                    continue;
                }
                match &part.node.kind {
                    Kind::Motion(_) => {
                        extras.features |= FEATURE_MOTION;
                        extras.motion = part.mean.take(dt).filter(|_| in_front);
                    }
                    Kind::Touchpad(touchpad) => {
                        extras.features |= FEATURE_TOUCHPAD;
                        click = touchpad.click;
                        if in_front {
                            extras.touches = touchpad.touches();
                        }
                    }
                    Kind::Pad(_) => {}
                }
            }
            let mut report = |kind: &Kind| {
                if let (Some(number), Kind::Pad(evdev)) = (number, kind) {
                    let mut frame: PadFrame = evdev.pad.frame();
                    if click {
                        frame.set_button(BUTTON_MISC, true);
                    }
                    input.set_pad(number, Some(&frame));
                }
            };
            // Report every packet, so that a tap within one frame is seen.
            let alive = pad.node.read(&mut report);
            if !alive {
                gone(&pad.node);
                pad.writer.end();
                if let Some(number) = slots.release(&Source::Evdev(pad.id)) {
                    input.set_pad(number, None);
                }
                return false;
            }
            report(&pad.node.kind);
            let Some(number) = number else {
                return true; // a fifth pad
            };
            input.pad_extras[number].report(&extras, dt);
            let mut motors = (0.0, 0.0);
            if let Some(request) = input.pad_rumble_mut(number) {
                if request[2] > 0.0 && in_front {
                    motors = (request[0], request[1]);
                }
                request[2] = (request[2] - dt).max(0.0);
            }
            // Effects play only while the game is in front; what a pad still has to show comes back with it.
            let asked = if in_front {
                *input.pad_extras[number].outputs()
            } else {
                PadOutputs::default()
            };
            pad.writer.set(motors.0, motors.1, &asked);
            true
        });
    }

    /// The joystick interface's pad, as long as there is no other.
    fn poll_js(&mut self, input: &mut InputState) {
        let Some(js) = &mut self.js else {
            return;
        };
        let number = self.slots.claim(Source::Js);
        let alive = js.read(|frame| {
            if let Some(number) = number {
                input.set_pad(number, Some(frame));
            }
        });
        // One whose evdev node may be read now is the same pad.
        if !alive || !self.pads.is_empty() {
            if let Some(number) = self.slots.release(&Source::Js) {
                input.set_pad(number, None);
            }
            self.js = None;
            JS_IN_USE.store(false, Ordering::Release);
        }
    }
}
