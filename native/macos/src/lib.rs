// `static mut` is intentional throughout this FFI surface — Perry calls
// us from a single OS thread (the macOS run-loop), so the engine
// singleton + scratch state never race. The 2024 lint flagging
// `&LAST_PICK`-style accesses is a real concern in multi-threaded
// code, but inapplicable here. Suppress at the crate root to avoid
// 16+ noise lines in every build.
#![allow(static_mut_refs)]

use bloom_shared::gpu;
use bloom_shared::engine::EngineState;
use bloom_shared::string_header::{alloc_perry_string, str_from_header};

use objc2::rc::Retained;
use objc2::{msg_send, MainThreadMarker, MainThreadOnly};
use objc2_app_kit::{
    NSApplication, NSApplicationActivationPolicy, NSEventMask, NSEventType, NSWindow,
    NSWindowStyleMask,
};
use objc2_foundation::{NSDate, NSDefaultRunLoopMode, NSPoint, NSRect, NSSize, NSString};

use raw_window_handle::{AppKitWindowHandle, RawWindowHandle};
use std::sync::OnceLock;

static mut ENGINE: OnceLock<EngineState> = OnceLock::new();
static mut WINDOW: Option<Retained<NSWindow>> = None;
// Set by bloom_init_window when BLOOM_HEADLESS=1. Skips the
// `!isVisible → should_close` shortcut (hidden windows aren't
// 'closed', just invisible) so headless --capture can run to
// completion.
static mut HEADLESS: bool = false;
// Scripted replays can use injected input without enumerating physical pads.
static POLL_PHYSICAL_PADS: OnceLock<bool> = OnceLock::new();
// Qualification captures name exact physical pixel dimensions. Retina's
// backing scale must not silently turn a 512x512 case into a 1024x1024
// render (and a 4x fill-rate benchmark) when this opt-in is enabled.
static mut HEADLESS_PIXEL_EXACT: bool = false;
static mut AUDIO_UNIT: Option<AudioUnitInstance> = None;
// Render half of the audio system. Moved here from EngineState by
// bloom_init_audio (AudioMixer::take_renderer) BEFORE the CoreAudio
// callback starts; after that it is owned exclusively by the audio
// render thread. The old design mixed through ENGINE from the callback —
// a cross-thread data race with every play/stop call on the main thread.
static mut AUDIO_RENDERER: Option<bloom_shared::audio::AudioRenderer> = None;

fn engine() -> &'static mut EngineState {
    unsafe { ENGINE.get_mut().expect("Engine not initialized") }
}
/// Asset-path hook for define_core_ffi! — identity on desktop, where game
/// asset paths are valid relative to the working directory.
fn bloom_resolve_asset_path(path: &str) -> std::borrow::Cow<'_, str> {
    // (identity unless download packs are simulated: app_services::asset_packs)
    bloom_shared::app_services::asset_packs::resolve(path, std::borrow::Cow::Borrowed(path))
}

// The full shared (non-physics) FFI surface. See bloom_shared::ffi_core
// docs for the contract; tools/validate-ffi.js checks parity in CI.
bloom_shared::define_core_ffi!();

/// Map macOS virtual key code to Bloom key code.
fn map_keycode(keycode: u16) -> usize {
    match keycode {
        0 => 65,   // A
        1 => 83,   // S
        2 => 68,   // D
        3 => 70,   // F
        4 => 72,   // H
        5 => 71,   // G
        6 => 90,   // Z
        7 => 88,   // X
        8 => 67,   // C
        9 => 86,   // V
        11 => 66,  // B
        12 => 81,  // Q
        13 => 87,  // W
        14 => 69,  // E
        15 => 82,  // R
        16 => 89,  // Y
        17 => 84,  // T
        18 => 49,  // 1
        19 => 50,  // 2
        20 => 51,  // 3
        21 => 52,  // 4
        22 => 54,  // 6
        23 => 53,  // 5
        24 => 61,  // =
        25 => 57,  // 9
        26 => 55,  // 7
        27 => 45,  // -
        28 => 56,  // 8
        29 => 48,  // 0
        30 => 93,  // ]
        31 => 79,  // O
        32 => 85,  // U
        33 => 91,  // [
        34 => 73,  // I
        35 => 80,  // P
        36 => 265, // Enter (mapped to Bloom ENTER = 265)
        37 => 76,  // L
        38 => 74,  // J
        39 => 39,  // '
        40 => 75,  // K
        41 => 59,  // ;
        42 => 92,  // backslash
        43 => 44,  // ,
        44 => 47,  // /
        45 => 78,  // N
        46 => 77,  // M
        47 => 46,  // .
        48 => 9,   // Tab
        49 => 32,  // Space
        50 => 96,  // `
        51 => 8,   // Backspace
        53 => 27,  // Escape
        // Arrow keys
        123 => 258, // Left
        124 => 259, // Right
        125 => 257, // Down
        126 => 256, // Up
        // Function keys
        122 => 112, // F1
        120 => 113, // F2
        99 => 114,  // F3
        118 => 115, // F4
        96 => 116,  // F5
        97 => 117,  // F6
        98 => 118,  // F7
        100 => 119, // F8
        101 => 120, // F9
        109 => 121, // F10
        103 => 122, // F11
        111 => 123, // F12
        // Modifiers
        56 => 280, // Left Shift
        60 => 281, // Right Shift
        59 => 282, // Left Control
        62 => 283, // Right Control
        58 => 284, // Left Alt/Option
        61 => 285, // Right Alt/Option
        55 => 286, // Left Command
        54 => 287, // Right Command
        _ => 0,
    }
}

// ============================================================
// CoreAudio FFI types and setup
// ============================================================

type AudioUnit = *mut std::ffi::c_void;
type OSStatus = i32;
type AudioUnitPropertyID = u32;
type AudioUnitScope = u32;
type AudioUnitElement = u32;

#[repr(C)]
#[derive(Clone, Copy)]
struct AudioComponentDescription {
    component_type: u32,
    component_sub_type: u32,
    component_manufacturer: u32,
    component_flags: u32,
    component_flags_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AudioStreamBasicDescription {
    sample_rate: f64,
    format_id: u32,
    format_flags: u32,
    bytes_per_packet: u32,
    frames_per_packet: u32,
    bytes_per_frame: u32,
    channels_per_frame: u32,
    bits_per_channel: u32,
    reserved: u32,
}

#[repr(C)]
struct AudioBufferList {
    number_buffers: u32,
    buffers: [AudioBuffer; 1],
}

#[repr(C)]
struct AudioBuffer {
    number_channels: u32,
    data_byte_size: u32,
    data: *mut std::ffi::c_void,
}

type AURenderCallback = unsafe extern "C" fn(
    in_ref_con: *mut std::ffi::c_void,
    io_action_flags: *mut u32,
    in_time_stamp: *const std::ffi::c_void,
    in_bus_number: u32,
    in_number_frames: u32,
    io_data: *mut AudioBufferList,
) -> OSStatus;

#[repr(C)]
struct AURenderCallbackStruct {
    input_proc: AURenderCallback,
    input_proc_ref_con: *mut std::ffi::c_void,
}

type AudioComponent = *mut std::ffi::c_void;

#[link(name = "AudioToolbox", kind = "framework")]
extern "C" {
    fn AudioComponentFindNext(
        component: AudioComponent,
        desc: *const AudioComponentDescription,
    ) -> AudioComponent;
    fn AudioComponentInstanceNew(component: AudioComponent, out: *mut AudioUnit) -> OSStatus;
    fn AudioUnitSetProperty(
        unit: AudioUnit,
        property_id: AudioUnitPropertyID,
        scope: AudioUnitScope,
        element: AudioUnitElement,
        data: *const std::ffi::c_void,
        data_size: u32,
    ) -> OSStatus;
    fn AudioUnitInitialize(unit: AudioUnit) -> OSStatus;
    fn AudioOutputUnitStart(unit: AudioUnit) -> OSStatus;
    fn AudioOutputUnitStop(unit: AudioUnit) -> OSStatus;
    fn AudioComponentInstanceDispose(unit: AudioUnit) -> OSStatus;
}

const K_AUDIO_UNIT_TYPE_OUTPUT: u32 = u32::from_be_bytes(*b"auou");
const K_AUDIO_UNIT_SUB_TYPE_DEFAULT_OUTPUT: u32 = u32::from_be_bytes(*b"def ");
const K_AUDIO_UNIT_MANUFACTURER_APPLE: u32 = u32::from_be_bytes(*b"appl");

const K_AUDIO_UNIT_PROPERTY_STREAM_FORMAT: AudioUnitPropertyID = 8;
const K_AUDIO_UNIT_PROPERTY_SET_RENDER_CALLBACK: AudioUnitPropertyID = 23;
const K_AUDIO_UNIT_SCOPE_INPUT: AudioUnitScope = 1;

const K_AUDIO_FORMAT_LINEAR_PCM: u32 = u32::from_be_bytes(*b"lpcm");
const K_AUDIO_FORMAT_FLAG_IS_FLOAT: u32 = 1;
const K_AUDIO_FORMAT_FLAG_IS_PACKED: u32 = 8;

struct AudioUnitInstance {
    unit: AudioUnit,
}

// Safety: AudioUnit is accessed only from audio thread callback + main thread init/deinit
unsafe impl Send for AudioUnitInstance {}
unsafe impl Sync for AudioUnitInstance {}

unsafe extern "C" fn audio_render_callback(
    _in_ref_con: *mut std::ffi::c_void,
    _io_action_flags: *mut u32,
    _in_time_stamp: *const std::ffi::c_void,
    _in_bus_number: u32,
    in_number_frames: u32,
    io_data: *mut AudioBufferList,
) -> OSStatus {
    let buffer_list = &mut *io_data;
    let buffer = &mut buffer_list.buffers[0];
    let num_samples = in_number_frames as usize * 2; // stereo
    let output = std::slice::from_raw_parts_mut(buffer.data as *mut f32, num_samples);

    match AUDIO_RENDERER.as_mut() {
        Some(r) => r.mix(output),
        None => output.iter_mut().for_each(|s| *s = 0.0),
    }

    0 // noErr
}

// ============================================================
// FFI entry points
// ============================================================

#[no_mangle]
pub extern "C" fn bloom_init_window(
    width: f64,
    height: f64,
    title_ptr: *const u8,
    fullscreen: f64,
) {
    let title = str_from_header(title_ptr);
    let mtm = MainThreadMarker::from(unsafe { MainThreadMarker::new_unchecked() });

    // Headless mode: BLOOM_HEADLESS=1 keeps an NSWindow (input, size and
    // backing scale come from it) but hides it, suppresses dock icon / focus,
    // and renders offscreen (below). Needed
    // so an agent can spin up the renderer in a batch loop without
    // stealing the user's focus on every sample.
    let headless = std::env::var("BLOOM_HEADLESS")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let headless_pixel_exact = headless
        && std::env::var("BLOOM_HEADLESS_PIXEL_EXACT")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
    unsafe {
        HEADLESS = headless;
        HEADLESS_PIXEL_EXACT = headless_pixel_exact;
    }

    let app = NSApplication::sharedApplication(mtm);
    if headless {
        // Prohibited = no dock icon, no menu bar, no activation.
        app.setActivationPolicy(NSApplicationActivationPolicy::Prohibited);
    } else {
        app.setActivationPolicy(NSApplicationActivationPolicy::Regular);
        // Bloom is commonly launched as a raw Perry executable rather than an
        // .app bundle. AppKit does not finish its normal launch sequence for
        // that shape automatically, and a key/visible NSWindow can then keep a
        // CAMetalLayer whose nextDrawable reports `Occluded` forever. Complete
        // launch before creating the standalone surface so Core Animation can
        // register and service the layer normally.
        app.finishLaunching();
    }

    // Far-off-screen origin keeps the window out of every display
    // even if the OS insists on showing something.
    let origin_x = if headless { -20000.0 } else { 100.0 };
    let content_rect = NSRect::new(NSPoint::new(origin_x, 100.0), NSSize::new(width, height));
    let style = NSWindowStyleMask::Titled
        | NSWindowStyleMask::Closable
        | NSWindowStyleMask::Miniaturizable
        | NSWindowStyleMask::Resizable;

    let window = unsafe {
        NSWindow::initWithContentRect_styleMask_backing_defer(
            NSWindow::alloc(mtm),
            content_rect,
            style,
            objc2_app_kit::NSBackingStoreType(2), // NSBackingStoreBuffered
            false,
        )
    };

    let ns_title = NSString::from_str(title);
    window.setTitle(&ns_title);

    // Don't persist window size/fullscreen state across launches.
    // NSWindow restoration was resurrecting a prior fullscreen toggle on
    // the 4K display, which silently rendered benchmarks at 4× the
    // requested pixel count.
    unsafe {
        let _: () = msg_send![&window, setRestorable: false];
    }

    // BLOOM_NO_FULLSCREEN=1 hard-disables fullscreen capability: the
    // window cannot be entered into fullscreen via the green button,
    // cmd-ctrl-F, or inheriting a fullscreen Space from the launching
    // terminal. Intended for benchmark harnesses where the 4K-display
    // fullscreen path would otherwise silently quadruple render cost.
    let no_fullscreen = std::env::var("BLOOM_NO_FULLSCREEN")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if no_fullscreen {
        window.setCollectionBehavior(objc2_app_kit::NSWindowCollectionBehavior::FullScreenNone);
    }

    if headless {
        // Alpha 0 + off-screen origin + prohibited-activation app
        // policy = fully invisible window; frames are drawn offscreen,
        // not into its layer. Don't call
        // `makeKeyAndOrderFront` — that brings it to front.
        unsafe {
            let _: () = msg_send![&window, setAlphaValue: 0.0_f64];
            let _: () = msg_send![&window, setIgnoresMouseEvents: true];
            let _: () = msg_send![&window, orderOut: std::ptr::null::<objc2::runtime::AnyObject>()];
        }
    } else {
        // Keep the explicit (100, 100) origin above. `center()` selects the
        // screen macOS currently considers active, which can be a sleeping or
        // negatively-positioned secondary display for command-line launches;
        // Metal then reports the otherwise visible surface as occluded.
        window.makeKeyAndOrderFront(None);
        // `makeKeyAndOrderFront` is sufficient for bundled applications. For
        // command-line executables it can leave the window ordered but without
        // a committed backing layer until the next full AppKit run-loop turn;
        // Perry drives that loop manually. Ordering and displaying explicitly
        // makes the first Metal drawable available even after a long,
        // synchronous Three.js scene import.
        unsafe {
            let _: () = msg_send![&window, orderFrontRegardless];
            let _: () = msg_send![&window, displayIfNeeded];
        }
        #[allow(deprecated)]
        app.activateIgnoringOtherApps(true);
    }

    // getAppState(): hidden / minimized / another app in front
    bloom_shared::app_services::apple::install_appkit_lifecycle();

    // Set up CAMetalLayer on the content view
    let content_view = window.contentView().expect("No content view");
    unsafe {
        let _: () = msg_send![&content_view, setWantsLayer: true];
    }

    // Build the wgpu Metal surface on the content view and bring up the
    // engine. Surface / adapter / device / swapchain creation is shared
    // with the host-attach path (PerryTS/perry#5519) — see
    // `bloom_shared::attach::attach_engine`; the only macOS-specific work
    // here is producing the AppKit raw-window-handle and the HiDPI scale.
    //
    // Retina/HiDPI: AppKit reports window dimensions in points, but the
    // CAMetalLayer drawable needs physical pixels or AppKit bilinearly
    // upscales a low-res image. `backingScaleFactor` is 2.0 on Retina,
    // 1.0 otherwise (tracks the window's current screen).
    let scale: f64 = unsafe { msg_send![&*window, backingScaleFactor] };
    let scale = if headless_pixel_exact {
        1.0
    } else if scale > 0.0 {
        scale
    } else {
        1.0
    };

    let target = {
        let view_ptr = Retained::as_ptr(&content_view) as *mut std::ffi::c_void;
        let handle = AppKitWindowHandle::new(std::ptr::NonNull::new(view_ptr).unwrap());
        gpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: Some(raw_window_handle::RawDisplayHandle::AppKit(
                raw_window_handle::AppKitDisplayHandle::new(),
            )),
            raw_window_handle: RawWindowHandle::AppKit(handle),
        }
    };
    // Before the first pipeline: the app's cooked shaders, if it ships them.
    // A pack the options name (`gpu_env`, `BGPU_*`) comes in place of the app's; strict holds.
    let options = bloom_shared::gpu_env::options().or(gpu::Options::from_env());
    gpu::use_bundled_shader_pack(&options.shaders);
    // Headless draws offscreen, with no surface: Bloom's Metal surface hands no drawable to a
    // window that is ordered out (surface.rs `hidden`), so a surface on the hidden window skipped
    // every frame and no capture was ever written. The pixels are the window's backing size, as a
    // visible window's would be (scale 1 under BLOOM_HEADLESS_PIXEL_EXACT); each frame then follows
    // the window's size as for a visible one.
    let engine_state = if headless {
        bloom_shared::attach::attach_headless_engine_scaled(
            gpu::Backends::METAL,
            width as u32,
            height as u32,
            ((width * scale) as u32).max(1),
            ((height * scale) as u32).max(1),
        )
        .expect("Failed to attach headless engine")
    } else {
        unsafe {
            bloom_shared::attach::attach_engine(
                target,
                bloom_shared::attach::AttachParams {
                    backends: gpu::Backends::METAL,
                    logical_w: width as u32,
                    logical_h: height as u32,
                    physical_w: ((width * scale) as u32).max(1),
                    physical_h: ((height * scale) as u32).max(1),
                    format: bloom_shared::attach::FormatPreference::Srgb,
                },
            )
            .expect("Failed to attach engine")
        }
    };

    unsafe {
        let _ = ENGINE.set(engine_state);
        WINDOW = Some(window);
    }

    // Register Bloom's GPU screenshot capture with perry-geisterhand (if linked)
    bloom_register_geisterhand_screenshot();

    bloom_shared::display::set_monitor_provider(bloom_shared::display::MonitorProvider {
        list: monitors::list,
        current: monitors::current,
        set: monitors::set,
    });

    if fullscreen != 0.0 {
        bloom_toggle_fullscreen();
    }
}

/// The displays (NSScreen), which one the window is on, and moving it there.
/// See `bloom_shared::display` for the surface this backs.
mod monitors {
    use super::WINDOW;
    use objc2::msg_send;
    use objc2::runtime::AnyObject;
    use objc2_foundation::NSRect;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    /// Target display + 1 while a move is under way; 0 = none.
    static PENDING: AtomicUsize = AtomicUsize::new(0);
    static WAS_FULLSCREEN: AtomicBool = AtomicBool::new(false);
    static ASKED_LEAVE: AtomicBool = AtomicBool::new(false);
    static ASKED_ENTER: AtomicBool = AtomicBool::new(false);
    /// When the move was asked for, and when fullscreen was last toggled (by
    /// anyone: the game at boot, the player, a phase of a move).
    static STARTED: Mutex<Option<Instant>> = Mutex::new(None);
    static LAST_TOGGLE: Mutex<Option<Instant>> = Mutex::new(None);
    /// AppKit's fullscreen animation. While it runs the style mask does not
    /// say "fullscreen" yet (or still does), and a window moved in the middle
    /// of it ends up on no display's space at all: the surface then reports
    /// occluded for ever. A game that restores a saved display at boot asks
    /// for the move a few milliseconds after the window asked for fullscreen,
    /// so every phase waits this long after the last toggle.
    const SETTLE: Duration = Duration::from_millis(2000);
    /// Give up rather than fight the window server for ever.
    const GIVE_UP: Duration = Duration::from_secs(20);
    /// NSWindowStyleMaskFullScreen.
    const STYLE_FULLSCREEN: usize = 1 << 14;

    unsafe fn screens() -> (*mut AnyObject, usize) {
        let all: *mut AnyObject = msg_send![objc2::class!(NSScreen), screens];
        if all.is_null() {
            return (all, 0);
        }
        let count: usize = msg_send![all, count];
        (all, count)
    }

    pub fn list() -> Vec<bloom_shared::display::MonitorInfo> {
        let mut out = Vec::new();
        unsafe {
            let (all, count) = screens();
            for i in 0..count {
                let screen: *mut AnyObject = msg_send![all, objectAtIndex: i];
                if screen.is_null() {
                    continue;
                }
                let frame: NSRect = msg_send![screen, frame];
                let scale: f64 = msg_send![screen, backingScaleFactor];
                let scale = if scale > 0.0 { scale } else { 1.0 };
                let fps: isize = msg_send![screen, maximumFramesPerSecond];
                let mut name = format!("Display {}", i + 1);
                let label: *mut AnyObject = msg_send![screen, localizedName];
                if !label.is_null() {
                    let utf8: *const std::ffi::c_char = msg_send![label, UTF8String];
                    if !utf8.is_null() {
                        name = std::ffi::CStr::from_ptr(utf8)
                            .to_string_lossy()
                            .into_owned();
                    }
                }
                out.push(bloom_shared::display::MonitorInfo {
                    name,
                    width: (frame.size.width * scale).round() as u32,
                    height: (frame.size.height * scale).round() as u32,
                    refresh_hz: fps.max(0) as f32,
                });
            }
        }
        out
    }

    pub fn current() -> usize {
        unsafe {
            let Some(window) = &WINDOW else { return 0 };
            let mine: *mut AnyObject = msg_send![&**window, screen];
            let (all, count) = screens();
            for i in 0..count {
                let screen: *mut AnyObject = msg_send![all, objectAtIndex: i];
                if screen == mine {
                    return i;
                }
            }
        }
        0
    }

    pub fn set(index: usize) -> bool {
        let count = unsafe { screens().1 };
        if index >= count {
            return false;
        }
        WAS_FULLSCREEN.store(false, Ordering::Relaxed);
        ASKED_LEAVE.store(false, Ordering::Relaxed);
        ASKED_ENTER.store(false, Ordering::Relaxed);
        if let Ok(mut t) = STARTED.lock() {
            *t = Some(Instant::now());
        }
        PENDING.store(index + 1, Ordering::Relaxed);
        true
    }

    /// Fullscreen was just toggled: a pending move waits for the animation.
    pub fn note_fullscreen_toggle() {
        if let Ok(mut t) = LAST_TOGGLE.lock() {
            *t = Some(Instant::now());
        }
    }

    fn since(clock: &Mutex<Option<Instant>>) -> Option<Duration> {
        clock.lock().ok().and_then(|t| t.map(|t| t.elapsed()))
    }

    fn done() {
        PENDING.store(0, Ordering::Relaxed);
    }

    /// One step of a pending move; called every frame. A fullscreen window
    /// cannot be moved between displays: it has to leave its space, move, and
    /// enter a space on the new display, and each of those is an animation
    /// AppKit runs over many frames. So this asks once per phase and waits.
    pub fn poll() {
        let pending = PENDING.load(Ordering::Relaxed);
        if pending == 0 {
            return;
        }
        let target = pending - 1;
        if since(&STARTED).is_some_and(|t| t > GIVE_UP) {
            eprintln!("bloom: display move to {} given up", target);
            done();
            return;
        }
        if since(&LAST_TOGGLE).is_some_and(|t| t < SETTLE) {
            return;
        }
        unsafe {
            let Some(window) = &WINDOW else {
                done();
                return;
            };
            let style: usize = msg_send![&**window, styleMask];
            let fullscreen = style & STYLE_FULLSCREEN != 0;
            if current() != target {
                if fullscreen {
                    if !ASKED_LEAVE.swap(true, Ordering::Relaxed) {
                        eprintln!("bloom: display move to {}: leaving fullscreen", target);
                        WAS_FULLSCREEN.store(true, Ordering::Relaxed);
                        super::bloom_toggle_fullscreen();
                    }
                    return;
                }
                let (all, count) = screens();
                if target >= count {
                    done();
                    return;
                }
                let screen: *mut AnyObject = msg_send![all, objectAtIndex: target];
                let area: NSRect = msg_send![screen, visibleFrame];
                let mut frame: NSRect = msg_send![&**window, frame];
                frame.size.width = frame.size.width.min(area.size.width);
                frame.size.height = frame.size.height.min(area.size.height);
                frame.origin.x = area.origin.x + (area.size.width - frame.size.width) * 0.5;
                frame.origin.y = area.origin.y + (area.size.height - frame.size.height) * 0.5;
                eprintln!("bloom: display move to {}: moving the window", target);
                let _: () = msg_send![&**window, setFrame: frame, display: true];
                return;
            }
            // On the target display.
            if WAS_FULLSCREEN.load(Ordering::Relaxed) && !fullscreen {
                if !ASKED_ENTER.swap(true, Ordering::Relaxed) {
                    eprintln!("bloom: display move to {}: entering fullscreen", target);
                    super::bloom_toggle_fullscreen();
                }
                return;
            }
            eprintln!("bloom: display move to {} done", target);
            done();
        }
    }
}

/// Attach the engine to a host-owned `NSView` instead of creating an
/// NSWindow (PerryTS/perry#5519). The host (e.g. Perry UI's `BloomView`)
/// passes the raw `NSView*` as `handle`; `width`/`height` are the view's
/// size in points. The engine builds its Metal surface on the view's
/// CAMetalLayer and stores its singleton, after which the normal
/// `bloom_begin_drawing` / `bloom_end_drawing` loop renders into it.
///
/// Returns 1.0 on success, 0.0 on failure (null/invalid handle, called
/// off the main thread, or surface bring-up failed). Idempotent: a second
/// call is a no-op once the engine exists.
#[no_mangle]
pub extern "C" fn bloom_attach_native(handle: i64, width: f64, height: f64) -> f64 {
    if handle == 0 {
        return 0.0;
    }
    // wgpu's Metal surface + AppKit msg_sends require the main thread.
    if MainThreadMarker::new().is_none() {
        return 0.0;
    }
    if unsafe { ENGINE.get() }.is_some() {
        return 1.0; // already attached
    }

    let view_ptr = handle as *mut std::ffi::c_void;
    let Some(view_nn) = std::ptr::NonNull::new(view_ptr) else {
        return 0.0;
    };

    // Ensure the host view is layer-backed (CAMetalLayer) and resolve the
    // backing scale from its window — or the main screen if it isn't in a
    // window yet — so the drawable is sized in physical pixels.
    let scale: f64 = unsafe {
        let view: &objc2::runtime::AnyObject = &*(view_ptr as *const objc2::runtime::AnyObject);
        let _: () = msg_send![view, setWantsLayer: true];
        let window: *mut objc2::runtime::AnyObject = msg_send![view, window];
        let s: f64 = if !window.is_null() {
            msg_send![window, backingScaleFactor]
        } else {
            let screen: *mut objc2::runtime::AnyObject =
                msg_send![objc2::class!(NSScreen), mainScreen];
            if !screen.is_null() {
                msg_send![screen, backingScaleFactor]
            } else {
                1.0
            }
        };
        if s > 0.0 {
            s
        } else {
            1.0
        }
    };

    let target = {
        let handle = AppKitWindowHandle::new(view_nn);
        gpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: Some(raw_window_handle::RawDisplayHandle::AppKit(
                raw_window_handle::AppKitDisplayHandle::new(),
            )),
            raw_window_handle: RawWindowHandle::AppKit(handle),
        }
    };
    let engine_state = match unsafe {
        bloom_shared::attach::attach_engine(
            target,
            bloom_shared::attach::AttachParams {
                backends: gpu::Backends::METAL,
                logical_w: width as u32,
                logical_h: height as u32,
                physical_w: ((width * scale) as u32).max(1),
                physical_h: ((height * scale) as u32).max(1),
                format: bloom_shared::attach::FormatPreference::Srgb,
            },
        )
    } {
        Ok(es) => es,
        Err(_) => return 0.0,
    };

    unsafe {
        let _ = ENGINE.set(engine_state);
    }
    // Host owns the run loop in embedded mode; there is no NSWindow to
    // store. Register the screenshot hook as the windowed path does.
    bloom_register_geisterhand_screenshot();
    1.0
}

/// Resize the engine's surface (#70 parity; used by host-driven
/// BloomViews on layout changes). `phys_*` physical px, `log_*` logical.
#[no_mangle]
pub extern "C" fn bloom_resize(phys_w: f64, phys_h: f64, log_w: f64, log_h: f64) {
    if let Some(eng) = unsafe { ENGINE.get_mut() } {
        eng.renderer
            .resize(phys_w as u32, phys_h as u32, log_w as u32, log_h as u32);
    }
}

/// HWND host-embed (#70) — Windows only; a no-op here for FFI-manifest
/// parity. Non-Windows hosts attach via `bloom_attach_native`.
#[no_mangle]
pub extern "C" fn bloom_attach_hwnd(_hwnd_bits: f64, _width: f64, _height: f64) {}

#[no_mangle]
pub extern "C" fn bloom_close_window() {
    unsafe {
        WINDOW = None;
    }
    // Dropping the NSWindow alone never flipped the loop's exit flag — a
    // game's quit path calling closeWindow() would keep running headless.
    engine().should_close = true;
}

#[no_mangle]
pub extern "C" fn bloom_window_should_close() -> f64 {
    if engine().should_close {
        1.0
    } else {
        0.0
    }
}

/// Poll the first connected game controller (MFi / Xbox / PlayStation) through
/// the GameController framework and feed it into the shared input state.
///
/// Resolved dynamically via the ObjC runtime (`AnyClass::get`) so the crate
/// needs no GameController link dependency; a no-op when the framework or a
/// controller is absent. macOS had NO gamepad support before this — the FFI
/// read `engine().input`, which nothing populated, so `isGamepadAvailable`
/// was permanently false (audit finding). Button/axis indices match the
/// tvOS/visionOS map so a game's controls carry across Apple targets.
///
/// `GCControllerAxisInput.value` / `GCControllerButtonInput.value` are ObjC
/// `float`, so they are read as `f32` (reading them as `f64` is an ABI
/// mismatch — float and double return in different-width registers).
fn poll_game_controllers() {
    use objc2::runtime::{AnyClass, AnyObject, Bool};
    // Read `isPressed` off a `GCControllerButtonInput` and, if set, mark the
    // mapped button down. `$btn` is any expression yielding the button object.
    macro_rules! btn_down {
        ($btn:expr, $eng:expr, $idx:expr) => {{
            let b: Retained<AnyObject> = $btn;
            let pressed: Bool = msg_send![&*b, isPressed];
            if pressed.as_bool() {
                $eng.input.set_gamepad_button_down($idx);
            }
        }};
    }
    unsafe {
        let gc_cls = match AnyClass::get(c"GCController") {
            Some(c) => c,
            None => return, // framework not present
        };
        let controllers: Retained<AnyObject> = msg_send![gc_cls, controllers];
        let count: usize = msg_send![&*controllers, count];
        if count == 0 {
            return; // no pad: leave any injected gamepad state untouched
        }
        let controller: Retained<AnyObject> = msg_send![&*controllers, objectAtIndex: 0usize];
        let extended: *mut AnyObject = msg_send![&*controller, extendedGamepad];
        if extended.is_null() {
            return; // e.g. a Siri Remote micro-gamepad; macOS games want a real pad
        }
        let extended: &AnyObject = &*extended;

        let eng = engine();
        // Clear last frame's polled inputs first: a poll only SETS the
        // currently-pressed buttons/axes, so without this a released button
        // stays down (begin_frame does not reset gamepad state).
        eng.input.reset_gamepad();
        // Which family, for glyphs. `productCategory` ("DualSense", "Xbox One",
        // "Switch Pro Controller", ...) is the one string GameController keeps
        // stable; asked when the first controller changes, not per frame.
        static LAST_PAD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let pad_id = &*controller as *const AnyObject as usize;
        if LAST_PAD.swap(pad_id, std::sync::atomic::Ordering::Relaxed) != pad_id {
            let category: *mut AnyObject = msg_send![&*controller, productCategory];
            let mut name = String::new();
            if !category.is_null() {
                let utf8: *const std::ffi::c_char = msg_send![category, UTF8String];
                if !utf8.is_null() {
                    name = std::ffi::CStr::from_ptr(utf8)
                        .to_string_lossy()
                        .into_owned();
                }
            }
            eng.input.gamepad_kind = bloom_shared::input::classify_gamepad(&name);
        }
        eng.input.gamepad_available = true;

        // Thumbsticks -> axes 0..3 (Y inverted so screen-up is +1).
        let ls: Retained<AnyObject> = msg_send![extended, leftThumbstick];
        let ls_x: Retained<AnyObject> = msg_send![&*ls, xAxis];
        let ls_y: Retained<AnyObject> = msg_send![&*ls, yAxis];
        let lx: f32 = msg_send![&*ls_x, value];
        let ly: f32 = msg_send![&*ls_y, value];
        eng.input.set_gamepad_axis(0, lx);
        eng.input.set_gamepad_axis(1, -ly);
        let rs: Retained<AnyObject> = msg_send![extended, rightThumbstick];
        let rs_x: Retained<AnyObject> = msg_send![&*rs, xAxis];
        let rs_y: Retained<AnyObject> = msg_send![&*rs, yAxis];
        let rx: f32 = msg_send![&*rs_x, value];
        let ry: f32 = msg_send![&*rs_y, value];
        eng.input.set_gamepad_axis(2, rx);
        eng.input.set_gamepad_axis(3, -ry);

        // Face buttons A/B/X/Y -> 0/1/2/3.
        btn_down!(msg_send![extended, buttonA], eng, 0);
        btn_down!(msg_send![extended, buttonB], eng, 1);
        btn_down!(msg_send![extended, buttonX], eng, 2);
        btn_down!(msg_send![extended, buttonY], eng, 3);
        // Shoulders -> 4/5.
        btn_down!(msg_send![extended, leftShoulder], eng, 4);
        btn_down!(msg_send![extended, rightShoulder], eng, 5);
        // D-pad -> 12/13/14/15 (up/down/left/right).
        let dpad: Retained<AnyObject> = msg_send![extended, dpad];
        btn_down!(msg_send![&*dpad, up], eng, 12);
        btn_down!(msg_send![&*dpad, down], eng, 13);
        btn_down!(msg_send![&*dpad, left], eng, 14);
        btn_down!(msg_send![&*dpad, right], eng, 15);

        // Analog triggers -> axes 4/5.
        let lt: Retained<AnyObject> = msg_send![extended, leftTrigger];
        let rt: Retained<AnyObject> = msg_send![extended, rightTrigger];
        let ltv: f32 = msg_send![&*lt, value];
        let rtv: f32 = msg_send![&*rt, value];
        eng.input.set_gamepad_axis(4, ltv);
        eng.input.set_gamepad_axis(5, rtv);
    }
}

#[no_mangle]
pub extern "C" fn bloom_begin_drawing() {
    // Poll events
    let mtm = unsafe { MainThreadMarker::new_unchecked() };
    let app = NSApplication::sharedApplication(mtm);

    loop {
        let event = unsafe {
            app.nextEventMatchingMask_untilDate_inMode_dequeue(
                NSEventMask::Any,
                Some(&NSDate::distantPast()),
                NSDefaultRunLoopMode,
                true,
            )
        };
        match event {
            Some(event) => {
                let event_type = event.r#type();
                match event_type {
                    NSEventType::KeyDown => {
                        let keycode = event.keyCode();
                        let bloom_key = map_keycode(keycode);
                        if bloom_key > 0 {
                            engine().input.set_key_down(bloom_key);
                        }
                        // Extract typed characters for text input (E3b).
                        let chars_obj = event.characters();
                        if let Some(chars) = chars_obj {
                            let s = chars.to_string();
                            for c in s.chars() {
                                let cp = c as u32;
                                // Filter out control characters (keep printable + backspace).
                                if cp >= 32 || cp == 8 || cp == 13 || cp == 9 {
                                    engine().input.push_char(cp);
                                }
                            }
                        }
                    }
                    NSEventType::KeyUp => {
                        let keycode = event.keyCode();
                        let bloom_key = map_keycode(keycode);
                        if bloom_key > 0 {
                            engine().input.set_key_up(bloom_key);
                        }
                    }
                    NSEventType::MouseMoved
                    | NSEventType::LeftMouseDragged
                    | NSEventType::RightMouseDragged => {
                        if engine().input.cursor_disabled {
                            // In disabled-cursor mode, use raw deltas from NSEvent
                            let dx: f64 = unsafe { msg_send![&*event, deltaX] };
                            let dy: f64 = unsafe { msg_send![&*event, deltaY] };
                            engine().input.accumulate_mouse_delta(dx, dy);
                        } else if let Some(window) = unsafe { &WINDOW } {
                            let loc = event.locationInWindow();
                            let frame = window
                                .contentView()
                                .map(|v| v.frame())
                                .unwrap_or(NSRect::ZERO);
                            engine()
                                .input
                                .set_mouse_position(loc.x, frame.size.height - loc.y);
                        }
                    }
                    NSEventType::LeftMouseDown => {
                        engine().input.set_mouse_button_down(0);
                    }
                    NSEventType::LeftMouseUp => {
                        engine().input.set_mouse_button_up(0);
                    }
                    NSEventType::RightMouseDown => {
                        engine().input.set_mouse_button_down(1);
                    }
                    NSEventType::RightMouseUp => {
                        engine().input.set_mouse_button_up(1);
                    }
                    NSEventType::ScrollWheel => {
                        // NSEvent's scrollingDeltaY is positive when scrolling up
                        // (away from the user). Normalize to "positive = zoom in"
                        // by flipping the sign — matches editor orbit convention.
                        let dy: f64 = unsafe { msg_send![&*event, scrollingDeltaY] };
                        engine().input.accumulate_mouse_wheel(dy);
                    }
                    _ => {}
                }
                // A plain key press has no responder that handles it, so
                // AppKit would answer every one with the system alert
                // sound. Only forward key presses that carry Command
                // (menu shortcuts such as Cmd+Q); the game already has the
                // key from the match above.
                let forward = if event_type == NSEventType::KeyDown {
                    let flags: usize = unsafe { msg_send![&*event, modifierFlags] };
                    (flags & (1 << 20)) != 0
                } else {
                    true
                };
                if forward {
                    app.sendEvent(&event);
                }
            }
            None => break,
        }
    }

    // Check if window was closed. In headless mode the window is
    // intentionally hidden — skip the isVisible check so --capture
    // can actually run to completion without instant-exit.
    // A minimised window and a hidden app's window are not visible
    // either, and are not closed: the game must run on behind them.
    let is_headless = unsafe { HEADLESS };
    let app_hidden = app.isHidden();
    let closed = unsafe { WINDOW.as_ref() }
        .map(|w| !w.isVisible() && !w.isMiniaturized() && !app_hidden)
        .unwrap_or(true);
    if !is_headless && closed {
        engine().should_close = true;
    }

    monitors::poll();

    // Handle window resize — track physical (backing) size for the
    // swapchain while keeping the logical (points) size for user code.
    if !unsafe { HEADLESS_PIXEL_EXACT } {
        if let Some(window) = unsafe { &WINDOW } {
            if let Some(content_view) = window.contentView() {
                let frame = content_view.frame();
                let logical_w = frame.size.width as u32;
                let logical_h = frame.size.height as u32;
                let scale: f64 = unsafe { msg_send![&*window, backingScaleFactor] };
                let scale = if scale > 0.0 { scale } else { 1.0 };
                let physical_w = ((frame.size.width * scale) as u32).max(1);
                let physical_h = ((frame.size.height * scale) as u32).max(1);
                let eng = engine();
                // The renderer compares with the window size it last saw (not
                // with its surface, which is smaller under an output scale).
                if logical_w > 0 && logical_h > 0 {
                    eng.renderer
                        .window_resized(physical_w, physical_h, logical_w, logical_h);
                }
            }
        }
    }

    // Apply cursor shape (Q2). resizeLeftRightCursor /
    // resizeUpDownCursor are deprecated in newer AppKit but still
    // function; the suggested replacements need a richer per-frame-
    // axis API we don't have. Keep + suppress the deprecation
    // warning until we land that.
    #[allow(deprecated)]
    match engine().input.cursor_shape {
        1 => objc2_app_kit::NSCursor::pointingHandCursor().set(),
        2 => objc2_app_kit::NSCursor::openHandCursor().set(),
        3 => objc2_app_kit::NSCursor::IBeamCursor().set(),
        4 => objc2_app_kit::NSCursor::resizeLeftRightCursor().set(),
        5 => objc2_app_kit::NSCursor::resizeUpDownCursor().set(),
        6 => objc2_app_kit::NSCursor::crosshairCursor().set(),
        _ => {}
    }

    // Poll a connected game controller (no-op if none) before begin_frame
    // snapshots input for the edge detectors.
    if *POLL_PHYSICAL_PADS.get_or_init(|| {
        std::env::var("BLOOM_NO_PHYSICAL_PADS").as_deref() != Ok("1")
    }) {
        poll_game_controllers();
        bloom_shared::apple_pads::poll_extra_pads(
            &mut engine().input,
            bloom_shared::apple_pads::Pad0Rule::FirstIfExtended,
        );
    }

    engine().begin_frame();
}

#[no_mangle]
pub extern "C" fn bloom_end_drawing() {
    // Pump geisterhand BEFORE end_frame.
    // Screenshot function re-renders inline with captured VP + vertices.
    extern "C" {
        fn perry_geisterhand_pump();
    }
    unsafe {
        perry_geisterhand_pump();
    }

    engine().end_frame();
}

// ============================================================
// Input - Keyboard
// ============================================================

// ============================================================
// Input - Mouse
// ============================================================

// ============================================================
// Input - Gamepad
// ============================================================

// ============================================================
// Input - Touch
// ============================================================

// ============================================================
// Shapes
// ============================================================

// ============================================================
// Text
// ============================================================

// ============================================================
// Textures
// ============================================================

// ============================================================
// Camera 2D
// ============================================================

// ============================================================
// Camera 3D and 3D drawing
// ============================================================

// ============================================================
// Joint test
// ============================================================

// ============================================================
// Lighting
// ============================================================

// --- EN-005: procedural sky ---
// Toggle procedural-atmosphere rendering and steer the sun. The
// renderer owns the on/off flag + LUT state; setting the sun marks
// the sky-view LUT dirty so it re-bakes before the next frame.

// --- Post-FX knobs (heuristic visual layer; default-off) ---

// ============================================================
// Render quality toggles (individual + preset)
// ============================================================

// ============================================================
// Profiler — CPU phase timings (always available) + GPU timestamps
// (when the adapter supports TIMESTAMP_QUERY). Disabled by default.
// ============================================================

// ============================================================
// Models
// ============================================================

// ============================================================
// Phase 1c — material system FFI
// ============================================================

// ============================================================
// Audio
// ============================================================

#[no_mangle]
pub extern "C" fn bloom_init_audio() {
    unsafe {
        // Started once: a second call (several Web Audio objects each ask
        // for the device) would start a second output unit pulling from the
        // same renderer, each playing every other block: crackling noise.
        if AUDIO_UNIT.is_some() {
            return;
        }
        // Hand the render half to the audio thread before the callback
        // can fire. Idempotent: a second init keeps the existing renderer.
        if AUDIO_RENDERER.is_none() {
            AUDIO_RENDERER = engine().audio.take_renderer();
        }
        let desc = AudioComponentDescription {
            component_type: K_AUDIO_UNIT_TYPE_OUTPUT,
            component_sub_type: K_AUDIO_UNIT_SUB_TYPE_DEFAULT_OUTPUT,
            component_manufacturer: K_AUDIO_UNIT_MANUFACTURER_APPLE,
            component_flags: 0,
            component_flags_mask: 0,
        };

        let component = AudioComponentFindNext(std::ptr::null_mut(), &desc);
        if component.is_null() {
            return;
        }

        let mut unit: AudioUnit = std::ptr::null_mut();
        if AudioComponentInstanceNew(component, &mut unit) != 0 {
            return;
        }

        // Set stream format: 44100 Hz, stereo, float32
        let stream_desc = AudioStreamBasicDescription {
            sample_rate: 44100.0,
            format_id: K_AUDIO_FORMAT_LINEAR_PCM,
            format_flags: K_AUDIO_FORMAT_FLAG_IS_FLOAT | K_AUDIO_FORMAT_FLAG_IS_PACKED,
            bytes_per_packet: 8,
            frames_per_packet: 1,
            bytes_per_frame: 8,
            channels_per_frame: 2,
            bits_per_channel: 32,
            reserved: 0,
        };

        AudioUnitSetProperty(
            unit,
            K_AUDIO_UNIT_PROPERTY_STREAM_FORMAT,
            K_AUDIO_UNIT_SCOPE_INPUT,
            0,
            &stream_desc as *const _ as *const std::ffi::c_void,
            std::mem::size_of::<AudioStreamBasicDescription>() as u32,
        );

        // Set render callback
        let callback_struct = AURenderCallbackStruct {
            input_proc: audio_render_callback,
            input_proc_ref_con: std::ptr::null_mut(),
        };

        AudioUnitSetProperty(
            unit,
            K_AUDIO_UNIT_PROPERTY_SET_RENDER_CALLBACK,
            K_AUDIO_UNIT_SCOPE_INPUT,
            0,
            &callback_struct as *const _ as *const std::ffi::c_void,
            std::mem::size_of::<AURenderCallbackStruct>() as u32,
        );

        AudioUnitInitialize(unit);
        AudioOutputUnitStart(unit);

        AUDIO_UNIT = Some(AudioUnitInstance { unit });
    }
}

#[no_mangle]
pub extern "C" fn bloom_close_audio() {
    unsafe {
        if let Some(au) = AUDIO_UNIT.take() {
            AudioOutputUnitStop(au.unit);
            AudioComponentInstanceDispose(au.unit);
        }
    }
}

// ============================================================
// Music
// ============================================================

// ============================================================
// Utility
// ============================================================

#[no_mangle]
pub extern "C" fn bloom_toggle_fullscreen() {
    unsafe {
        if let Some(window) = &WINDOW {
            let _: () = msg_send![window, toggleFullScreen: std::ptr::null::<std::ffi::c_void>()];
            monitors::note_fullscreen_toggle();
        }
    }
}

#[no_mangle]
pub extern "C" fn bloom_set_window_title(title_ptr: *const u8) {
    let title = str_from_header(title_ptr);
    unsafe {
        if let Some(window) = &WINDOW {
            let ns_title = NSString::from_str(title);
            window.setTitle(&ns_title);
        }
    }
}

#[no_mangle]
pub extern "C" fn bloom_set_window_icon(path_ptr: *const u8) {
    let path = str_from_header(path_ptr);
    unsafe {
        let ns_path = NSString::from_str(path);
        let image_cls = objc2::runtime::AnyClass::get(c"NSImage").unwrap();
        let image: *mut objc2::runtime::AnyObject = msg_send![image_cls, alloc];
        if image.is_null() {
            return;
        }
        let image: *mut objc2::runtime::AnyObject =
            msg_send![image, initWithContentsOfFile: &*ns_path];
        if image.is_null() {
            return;
        }
        let app = NSApplication::sharedApplication(MainThreadMarker::new_unchecked());
        let _: () = msg_send![&*app, setApplicationIconImage: image];
    }
}

extern "C" {
    fn CGDisplayHideCursor(display: u32) -> i32;
    fn CGDisplayShowCursor(display: u32) -> i32;
    fn CGAssociateMouseAndMouseCursorPosition(connected: u8) -> i32;
}

#[no_mangle]
pub extern "C" fn bloom_disable_cursor() {
    let input = &mut engine().input;
    input.cursor_disabled = true;
    input.clear_mouse_delta();
    unsafe {
        CGDisplayHideCursor(0);
        CGAssociateMouseAndMouseCursorPosition(0); // dissociate = relative mode
    }
}

#[no_mangle]
pub extern "C" fn bloom_enable_cursor() {
    engine().input.cursor_disabled = false;
    unsafe {
        CGAssociateMouseAndMouseCursorPosition(1);
        CGDisplayShowCursor(0);
    }
}

// E4: Clipboard
#[no_mangle]
pub extern "C" fn bloom_set_clipboard_text(text_ptr: *const u8) {
    let text = str_from_header(text_ptr);
    if let Ok(mut clipboard) = arboard::Clipboard::new() {
        let _ = clipboard.set_text(text.to_string());
    }
}

#[no_mangle]
pub extern "C" fn bloom_get_clipboard_text() -> *const u8 {
    match arboard::Clipboard::new() {
        Ok(mut clipboard) => match clipboard.get_text() {
            Ok(text) => alloc_perry_string(&text),
            Err(_) => alloc_perry_string(""),
        },
        Err(_) => alloc_perry_string(""),
    }
}

// E5b: Native file dialogs (via rfd crate)
#[no_mangle]
pub extern "C" fn bloom_open_file_dialog(filter_ptr: *const u8, title_ptr: *const u8) -> *const u8 {
    let filter = str_from_header(filter_ptr);
    let title = str_from_header(title_ptr);
    let mut dialog = rfd::FileDialog::new().set_title(title);
    if !filter.is_empty() {
        dialog = dialog.add_filter("Files", &[filter]);
    }
    match dialog.pick_file() {
        Some(path) => alloc_perry_string(&path.to_string_lossy()),
        None => alloc_perry_string(""),
    }
}

#[no_mangle]
pub extern "C" fn bloom_save_file_dialog(
    default_name_ptr: *const u8,
    title_ptr: *const u8,
) -> *const u8 {
    let default_name = str_from_header(default_name_ptr);
    let title = str_from_header(title_ptr);
    let dialog = rfd::FileDialog::new()
        .set_title(title)
        .set_file_name(default_name);
    match dialog.save_file() {
        Some(path) => alloc_perry_string(&path.to_string_lossy()),
        None => alloc_perry_string(""),
    }
}

// ============================================================
// Input injection + platform detection
// ============================================================
#[no_mangle]
pub extern "C" fn bloom_get_platform() -> f64 {
    1.0
}

/// Relaunch the running program with the arguments it was started with.
/// Returns 0 when this platform cannot (the caller should tell the player to
/// reopen the app); where it can, it does not return. See `restartApp()`.
#[no_mangle]
pub extern "C" fn bloom_restart_app() -> f64 {
    use std::os::unix::process::CommandExt;
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(_) => return 0.0,
    };
    // exec() replaces this process image in place (same pid, same terminal),
    // and only returns if it failed.
    let _err = std::process::Command::new(exe)
        .args(std::env::args_os().skip(1))
        .exec();
    0.0
}

/// Return the user's preferred OS language as a packed 2-letter code:
/// `c0 * 256 + c1`, where c0/c1 are the ASCII bytes of the lowercased
/// ISO-639 primary subtag (e.g. "en-US" -> "en" -> 101*256+110). The script
/// subtag is dropped (zh-Hans/zh-Hant both pack as "zh"); callers map that to
/// their supported variant. Falls back to "en" when no preference is set.
#[no_mangle]
pub extern "C" fn bloom_get_language() -> f64 {
    fn pack(code: &str) -> f64 {
        let lower = code.to_ascii_lowercase();
        let b = lower.as_bytes();
        if b.len() >= 2 {
            (b[0] as f64) * 256.0 + (b[1] as f64)
        } else {
            101.0 * 256.0 + 110.0
        }
    }
    let langs = objc2_foundation::NSLocale::preferredLanguages();
    match langs.firstObject() {
        Some(s) => pack(&s.to_string()),
        None => pack("en"),
    }
}

// ============================================================
// Frame callbacks
// ============================================================

// ============================================================
// Multiple lights
// ============================================================

// ============================================================
// Scene graph (retained mode)
// ============================================================

// ============================================================
// Scene graph QoL — Q4/Q5/Q6/Q7
// ============================================================

// ============================================================
// Geometry generation
// ============================================================

// ============================================================
// Shadow mapping
// ============================================================

// ============================================================
// Post-processing
// ============================================================

// ============================================================
// 3D→2D Projection (for UI overlays positioned in 3D space)
// ============================================================

/// Project a world-space 3D point to screen coordinates.
/// Returns screen X. Call bloom_project_y for Y. Returns -9999 if behind camera.

// ============================================================
// Thread-safe staging (for async asset loading via Perry threads)
// ============================================================

// The blocking executor for wgpu's async adapter/device requests now
// lives in `bloom_shared::attach` (used by both bloom_init_window and
// bloom_attach_native via attach_engine).

// ============================================================
// Geisterhand screenshot integration
// ============================================================

/// Register Bloom's GPU-based screenshot capture with perry-geisterhand.
/// This replaces perry-ui-macos's CGWindowListCreateImage approach with
/// direct wgpu texture readback — works for Metal/Vulkan rendered content.
fn bloom_register_geisterhand_screenshot() {
    // Try to register with geisterhand if it's linked (weak symbol)
    extern "C" {
        fn perry_geisterhand_register_screenshot_capture(f: extern "C" fn(*mut usize) -> *mut u8);
    }
    unsafe {
        perry_geisterhand_register_screenshot_capture(bloom_screenshot_capture);
    }
}

/// Capture the Bloom framebuffer as PNG.
/// Called from geisterhand pump BEFORE end_frame in bloom_end_drawing.
/// The vertices_3d/2d and VP matrix from the game loop are still populated.
/// We render to a fresh surface texture with screenshot capture, producing
/// the same visual output as the real frame.
extern "C" fn bloom_screenshot_capture(out_len: *mut usize) -> *mut u8 {
    let eng = engine();

    // Set capture flag and render inline
    eng.renderer.screenshot_requested = true;
    // Screenshot capture renders everything the camera might see —
    // never occlusion-cull a one-shot capture.
    eng.renderer.prepare_scene_graph(&mut eng.scene, false);
    // Phase 1c: sync material PerFrame + PerView UBOs with the
    // current engine clock before the main HDR pass dispatches any
    // material draws that were submitted during this frame.
    {
        let t = eng.get_time() as f32;
        let dt = eng.delta_time as f32;
        eng.renderer.material_system_begin_frame(t, dt);
    }
    eng.renderer
        .end_frame_with_scene(&mut eng.scene, &mut eng.profiler);

    match eng.renderer.screenshot_data.take() {
        Some((width, height, rgba)) => {
            // Encode RGBA pixels to PNG
            match encode_png(width, height, &rgba) {
                Some(png_data) => {
                    let len = png_data.len();
                    // Allocate with libc::malloc (caller will free with libc::free)
                    let ptr = unsafe { libc::malloc(len) as *mut u8 };
                    if ptr.is_null() {
                        unsafe {
                            *out_len = 0;
                        }
                        return std::ptr::null_mut();
                    }
                    unsafe {
                        std::ptr::copy_nonoverlapping(png_data.as_ptr(), ptr, len);
                        *out_len = len;
                    }
                    ptr
                }
                None => {
                    unsafe {
                        *out_len = 0;
                    }
                    std::ptr::null_mut()
                }
            }
        }
        None => {
            unsafe {
                *out_len = 0;
            }
            std::ptr::null_mut()
        }
    }
}

/// Minimal PNG encoder (no external dependency).
fn encode_png(width: u32, height: u32, rgba: &[u8]) -> Option<Vec<u8>> {
    use std::io::Write;

    let mut png = Vec::new();
    // PNG signature
    png.write_all(&[137, 80, 78, 71, 13, 10, 26, 10]).ok()?;

    // IHDR chunk
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(6); // color type: RGBA
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    write_png_chunk(&mut png, b"IHDR", &ihdr);

    // IDAT chunk — raw pixel data with zlib
    // Build raw scanlines: each row starts with filter byte 0 (None)
    let row_bytes = (width * 4) as usize;
    let mut raw = Vec::with_capacity((row_bytes + 1) * height as usize);
    for y in 0..height as usize {
        raw.push(0); // filter: None
        let start = y * row_bytes;
        // Copy BGRA pixels, swapping B and R for PNG (which expects RGBA)
        for x in 0..width as usize {
            let idx = start + x * 4;
            // Metal Bgra8UnormSrgb: byte order is B, G, R, A
            raw.push(rgba[idx + 2]); // R (was at offset 2 in BGRA)
            raw.push(rgba[idx + 1]); // G (same position)
            raw.push(rgba[idx + 0]); // B (was at offset 0 in BGRA)
            raw.push(255); // A (force opaque — alpha from sRGB surface is unreliable)
        }
    }

    // Compress with deflate (store blocks, no actual compression for simplicity)
    let deflated = deflate_store(&raw);
    write_png_chunk(&mut png, b"IDAT", &deflated);

    // IEND chunk
    write_png_chunk(&mut png, b"IEND", &[]);

    Some(png)
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    let len = data.len() as u32;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    // CRC32 over type + data
    let crc = crc32(&[chunk_type.as_slice(), data].concat());
    out.extend_from_slice(&crc.to_be_bytes());
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFFFFFF;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB88320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

/// Minimal deflate: store blocks (no compression). Wraps in zlib format.
fn deflate_store(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    // Zlib header: CMF=0x78 (deflate, window=32K), FLG=0x01 (no dict, check bits)
    out.push(0x78);
    out.push(0x01);

    // Split into 65535-byte store blocks
    let mut remaining = data.len();
    let mut offset = 0;
    while remaining > 0 {
        let block_size = remaining.min(65535);
        let is_last = remaining <= 65535;
        out.push(if is_last { 1 } else { 0 }); // BFINAL + BTYPE=00 (store)
        let len = block_size as u16;
        let nlen = !len;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(&data[offset..offset + block_size]);
        offset += block_size;
        remaining -= block_size;
    }

    // Adler-32 checksum
    let adler = adler32(data);
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

fn adler32(data: &[u8]) -> u32 {
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

// ============================================================
// Scene picking (raycasting)
// ============================================================

// Q6: Multi-hit picking — returns all hits sorted by distance.

// ============================================================
// Physics (Jolt 5.x) — FFI surface generated from shared macro
// ============================================================

#[cfg(feature = "jolt")]
#[inline]
fn bloom_jolt_ffi_physics() -> &'static mut bloom_shared::physics_jolt::JoltPhysics {
    &mut engine().jolt
}

#[cfg(feature = "jolt")]
bloom_shared::define_physics_ffi!();
