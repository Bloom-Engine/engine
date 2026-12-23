//! What a pad shows on Linux: rumble by the kernel's force feedback, the light and the player lights by its LED
//! class (/sys/class/leds) where those files are writable, and through hidraw, where that is, what is left:
//! a DualSense's trigger effects, and lights whose files are not writable.
//!
//! Every write is on a thread per pad, because a write can wait for the pad; a frame leaves
//! its latest wish and goes on.

use bloom_shared::hid_pads::{
    light_setup_report, output_report, output_report_beside_driver, HidOutput, HidPadModel,
};
use bloom_shared::linux_pads::{player_lamps, EV_FF, FF_RUMBLE};
use bloom_shared::pad_extras::{
    PadOutputs, TriggerEffect, FEATURE_HAPTICS, FEATURE_LIGHT, FEATURE_PLAYER_LIGHTS,
    FEATURE_TRIGGER_EFFECTS,
};
use std::fs::File;
use std::io::Write;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// _IOW('E', 0x80, struct ff_effect)
const EVIOCSFF: u32 = (1 << 30) | ((std::mem::size_of::<libc::ff_effect>() as u32) << 16) | 0x4580;

/// An LED file (or a set of them) and what it said before the game changed it.
struct Led {
    path: PathBuf,
    before: String,
    changed: bool,
}

impl Led {
    /// None if it cannot be written.
    fn new(path: PathBuf) -> Option<Self> {
        std::fs::OpenOptions::new().write(true).open(&path).ok()?;
        let before = std::fs::read_to_string(&path).ok()?.trim().to_owned();
        Some(Self {
            path,
            before,
            changed: false,
        })
    }

    fn set(&mut self, value: &str) {
        self.changed = true;
        let _ = std::fs::write(&self.path, value);
    }

    fn restore(&mut self) {
        if std::mem::take(&mut self.changed) {
            let _ = std::fs::write(&self.path, &self.before);
        }
    }
}

enum Light {
    /// hid-playstation's DualSense: "r g b" in one file, and the brightness of all.
    Multi { colour: Led, brightness: Led },
    /// Its DualShock 4, and hid-sony's: a file each, and the last a switch for all, where there is one.
    Each([Led; 3], Option<Led>),
}

/// What a pad gets back when it said it was dark before: it did not know (hid-playstation's own blue is not in the
/// file). The dim blue of a pad on its own.
const LIGHT_AT_REST: [u8; 3] = [0, 0, 64];

impl Light {
    fn set(&mut self, [r, g, b]: [u8; 3]) {
        match self {
            Self::Multi { colour, brightness } => {
                colour.set(&format!("{r} {g} {b}"));
                brightness.set("255");
            }
            Self::Each(colours, switch) => {
                for (led, value) in colours.iter_mut().zip([r, g, b]) {
                    led.set(&value.to_string());
                }
                if let Some(switch) = switch {
                    switch.set("1");
                }
            }
        }
    }

    fn restore(&mut self) {
        let dark = |led: &Led| led.before.split_whitespace().all(|n| n == "0");
        match self {
            Self::Multi { colour, .. } if colour.changed && dark(colour) => self.set(LIGHT_AT_REST),
            Self::Each(colours, _) if colours[0].changed && colours.iter().all(dark) => {
                self.set(LIGHT_AT_REST)
            }
            Self::Multi { colour, brightness } => {
                colour.restore();
                brightness.restore();
            }
            Self::Each(colours, switch) => {
                colours.iter_mut().for_each(Led::restore);
                if let Some(switch) = switch {
                    switch.restore();
                }
            }
        }
    }
}

/// Where a pad's outputs go. Looked up by the thread that looks for pads (opening a device can take a while).
#[derive(Default)]
struct Ways {
    /// Its evdev node, if that plays rumble.
    motors: Option<Arc<File>>,
    light: Option<Light>,
    players: Vec<Led>,
    /// hidraw, the model behind it, and whether it is on Bluetooth.
    raw: Option<(File, HidPadModel, bool)>,
}

/// A PlayStation pad's model, and whether it is on Bluetooth.
pub type RawModel = Option<(HidPadModel, bool)>;

impl Ways {
    fn features(&self) -> u32 {
        let raw = self.raw.as_ref().map(|(_, model, _)| *model);
        let mut out = 0;
        if self.motors.is_some() || raw.is_some() {
            out |= FEATURE_HAPTICS;
        }
        if self.light.is_some() || raw.is_some() {
            out |= FEATURE_LIGHT;
        }
        if !self.players.is_empty() || raw == Some(HidPadModel::DualSense) {
            out |= FEATURE_PLAYER_LIGHTS;
        }
        if raw == Some(HidPadModel::DualSense) {
            out |= FEATURE_TRIGGER_EFFECTS;
        }
        out
    }

    /// Look for those not found yet: the kernel makes the LEDs after the nodes, and the system gives access later
    /// still. `hid`: the pad's device in /sys.
    fn look(&mut self, hid: &Path, model: RawModel) {
        let leds = names(&hid.join("leds"));
        let led = |end: &str, file: &str| {
            let name = leds.iter().find(|name| name.ends_with(end))?;
            Led::new(hid.join("leds").join(name).join(file))
        };
        if self.light.is_none() {
            let multi = || {
                Some(Light::Multi {
                    colour: led(":rgb:indicator", "multi_intensity")?,
                    brightness: led(":rgb:indicator", "brightness")?,
                })
            };
            let each = || {
                let colour = |end| led(end, "brightness");
                Some(Light::Each(
                    [colour(":red")?, colour(":green")?, colour(":blue")?],
                    colour(":global"),
                ))
            };
            self.light = multi().or_else(each);
        }
        if self.players.is_empty() {
            self.players = (1..=5)
                .map_while(|n| led(&format!(":player-{n}"), "brightness"))
                .collect();
        }
        if let Some((model, bluetooth)) = model.filter(|_| self.raw.is_none()) {
            for name in names(&hid.join("hidraw")) {
                let file = std::fs::OpenOptions::new()
                    .write(true)
                    .open(Path::new("/dev").join(name));
                if let Ok(file) = file {
                    self.raw = Some((file, model, bluetooth));
                }
            }
        }
    }
}

/// The names in a directory; none if it is not there.
pub fn names(dir: &Path) -> Vec<String> {
    let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
    entries
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect()
}

#[derive(Clone, Copy, Default, PartialEq)]
struct Wish {
    /// The motors, 0..=65535.
    motors: (u16, u16),
    asked: PadOutputs,
}

#[derive(Default)]
struct State {
    want: Wish,
    done: Wish,
    over: bool,
}

/// One pad's outputs, shared by the game's thread, the writer's and the one that looks for pads.
pub struct PadWriter {
    state: Mutex<State>,
    changed: Condvar,
    ways: Mutex<Ways>,
    features: std::sync::atomic::AtomicU32,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl PadWriter {
    /// `motors`: the pad's node, if it plays rumble. Starts the thread.
    pub fn start(motors: Option<Arc<File>>) -> Arc<Self> {
        let writer = Arc::new(Self {
            state: Mutex::default(),
            changed: Condvar::new(),
            ways: Mutex::new(Ways {
                motors,
                ..Ways::default()
            }),
            features: Default::default(),
        });
        let own = writer.clone();
        let _ = std::thread::Builder::new()
            .name("bloom-pad-out".into())
            .spawn(move || own.write_until_end());
        writer
    }

    /// Look for the pad's lights and its hidraw device; once more a little later finds those that take their time.
    pub fn look(&self, hid: Option<&Path>, model: RawModel) {
        let mut ways = lock(&self.ways);
        if let Some(hid) = hid {
            ways.look(hid, model);
        }
        let features = ways.features();
        self.features
            .store(features, std::sync::atomic::Ordering::Relaxed);
    }

    /// The `FEATURE_*` bits of what can be written.
    pub fn features(&self) -> u32 {
        self.features.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The motors (0..1) and the game's requests, each frame.
    pub fn set(&self, low: f32, high: f32, asked: &PadOutputs) {
        let level = |v: f32| (v.clamp(0.0, 1.0) * 65535.0) as u16;
        let want = Wish {
            motors: (level(low), level(high)),
            // (the sensors are not the writer's)
            asked: PadOutputs {
                motion: false,
                ..*asked
            },
        };
        let mut state = lock(&self.state);
        if want != state.want {
            state.want = want;
            self.changed.notify_all();
        }
    }

    /// The game is ending: end every effect and wait until that is written, at most `limit`.
    pub fn rest(&self, limit: Duration) {
        self.set(0.0, 0.0, &PadOutputs::default());
        let end = Instant::now() + limit;
        let mut state = lock(&self.state);
        while !state.over && state.done != state.want {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return;
            }
            state = match self.changed.wait_timeout(state, left) {
                Ok((state, _)) => state,
                Err(poisoned) => poisoned.into_inner().0,
            };
        }
    }

    /// The pad is gone: the thread ends.
    pub fn end(&self) {
        lock(&self.state).over = true;
        self.changed.notify_all();
    }

    fn write_until_end(&self) {
        let mut hand = Hand::default();
        let mut state = lock(&self.state);
        loop {
            while !state.over && state.want == state.done {
                state = self.changed.wait(state).unwrap_or_else(|p| p.into_inner());
            }
            if state.over {
                break;
            }
            let (want, done) = (state.want, state.done);
            drop(state);
            hand.write(&mut lock(&self.ways), &want, &done);
            state = lock(&self.state);
            state.done = want;
            self.changed.notify_all();
        }
        drop(state);
        // Let go of the devices: others may hold this writer a little longer.
        *lock(&self.ways) = Ways::default();
    }
}

/// What the writer's thread remembers between two writes.
struct Hand {
    /// The kernel's number for our rumble effect, -1 before there is one.
    effect: i16,
    /// What hidraw was sent last, and the count Bluetooth reports carry.
    raw: HidOutput,
    seq: u8,
}

impl Default for Hand {
    fn default() -> Self {
        Self {
            effect: -1,
            raw: HidOutput::default(),
            seq: 0,
        }
    }
}

impl Hand {
    fn write(&mut self, ways: &mut Ways, want: &Wish, done: &Wish) {
        if let Some(node) = &ways.motors {
            if want.motors != done.motors {
                self.rumble(node, want.motors);
            }
        }
        // The LED files, unless hidraw has set the lights before those files could be written: its
        // reports go on saying what they said, and would undo what the files say.
        let light_by_led = ways.light.is_some() && self.raw.light.is_none();
        let players_by_led = !ways.players.is_empty() && self.raw.player.is_none();
        if light_by_led && want.asked.light != done.asked.light {
            match (&mut ways.light, want.asked.light) {
                (Some(light), Some(colour)) => light.set(colour),
                (Some(light), None) => light.restore(),
                (None, _) => {}
            }
        }
        if players_by_led && want.asked.player != done.asked.player {
            match want.asked.player {
                Some(player) => {
                    let lamps = player_lamps(ways.players.len(), player);
                    for (led, on) in ways.players.iter_mut().zip(lamps) {
                        led.set(if on { "1" } else { "0" });
                    }
                }
                None => ways.players.iter_mut().for_each(Led::restore),
            }
        }
        // hidraw for the rest, so that it says nothing about what the driver looks after.
        let motors_by_driver = ways.motors.is_some();
        let Some((file, model, bluetooth)) = &mut ways.raw else {
            return;
        };
        let has_triggers = *model == HidPadModel::DualSense;
        let left = PadOutputs {
            light: want.asked.light.filter(|_| !light_by_led),
            player: want
                .asked
                .player
                .filter(|_| !players_by_led && has_triggers),
            triggers: if has_triggers {
                want.asked.triggers
            } else {
                [TriggerEffect::OFF; 2]
            },
            motion: false,
        };
        let motors = if motors_by_driver {
            (0, 0)
        } else {
            want.motors
        };
        let next = self
            .raw
            .next((motors.0 >> 8) as u8, (motors.1 >> 8) as u8, &left);
        if next == self.raw {
            return;
        }
        if next.light.is_some() && self.raw.light.is_none() {
            if let Some(report) = light_setup_report(*model, *bluetooth, self.seq) {
                let _ = file.write_all(&report);
                self.seq = self.seq.wrapping_add(1);
            }
        }
        let report = if motors_by_driver {
            output_report_beside_driver(*model, *bluetooth, self.seq, &next)
        } else {
            output_report(*model, *bluetooth, self.seq, &next)
        };
        let _ = file.write_all(&report);
        self.seq = self.seq.wrapping_add(1);
        self.raw = next;
    }

    /// Set both motors, by one endless effect that is changed as it plays. The kernel takes it away with the
    /// file, so it ends even when the game crashes.
    fn rumble(&mut self, node: &File, (low, high): (u16, u16)) {
        let on = low > 0 || high > 0;
        if on {
            // SAFETY: all numbers; 0 is a valid one for each.
            let mut effect: libc::ff_effect = unsafe { std::mem::zeroed() };
            effect.type_ = FF_RUMBLE;
            effect.id = self.effect;
            // (struct ff_rumble_effect: strong, weak; the first bytes of the union)
            let bytes = [low.to_ne_bytes(), high.to_ne_bytes()].concat();
            // SAFETY: the union is 28 bytes or more.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    std::ptr::addr_of_mut!(effect.u) as *mut u8,
                    bytes.len(),
                );
            }
            // SAFETY: EVIOCSFF reads and writes one ff_effect.
            if unsafe { libc::ioctl(node.as_raw_fd(), EVIOCSFF as _, &mut effect) } < 0 {
                return;
            }
            self.effect = effect.id;
        }
        if self.effect >= 0 {
            // SAFETY: an input_event of zeros but for the fields below; the kernel ignores its time.
            let mut play: libc::input_event = unsafe { std::mem::zeroed() };
            play.type_ = EV_FF;
            play.code = self.effect as u16;
            play.value = i32::from(on);
            let size = std::mem::size_of::<libc::input_event>();
            // SAFETY: `play` is `size` bytes long.
            unsafe { libc::write(node.as_raw_fd(), std::ptr::addr_of!(play).cast(), size) };
        }
    }
}
