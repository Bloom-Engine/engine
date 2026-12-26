use bloom_shared::gpu;
use bloom_shared::audio::{parse_mp3, parse_ogg, parse_wav};
use bloom_shared::engine::EngineState;
use bloom_shared::renderer::Renderer;
use bloom_shared::string_header::{alloc_perry_string, str_from_header};

use std::sync::OnceLock;

mod install_paths;

static mut ENGINE: OnceLock<EngineState> = OnceLock::new();

/// True when the engine renders into a host-provided child window (a Perry UI
/// `BloomView`) rather than a Bloom-owned top-level window. In embedded mode
/// the host owns the Win32 message loop, so `bloom_begin_drawing` must not pump
/// messages itself and `bloom_window_should_close` always reports "stay open".
#[cfg(windows)]
static mut EMBEDDED: bool = false;

#[cfg(windows)]
fn configured_backends() -> gpu::Backends {
    match std::env::var("BLOOM_WGPU_BACKEND")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "vulkan" => gpu::Backends::VULKAN,
        "dx12" | "d3d12" => gpu::Backends::DX12,
        "" | "auto" => gpu::Backends::DX12 | gpu::Backends::VULKAN,
        other => {
            eprintln!("bloom: unsupported BLOOM_WGPU_BACKEND={other:?}; using DX12 and Vulkan");
            gpu::Backends::DX12 | gpu::Backends::VULKAN
        }
    }
}

/// The window's `Win32WindowHandle` with its module (`hinstance`) set. Vulkan needs it
/// (`VkWin32SurfaceCreateInfoKHR`): without it wgpu's Vulkan refuses the surface ("Vulkan requires
/// raw-window-handle's Win32::hinstance to be set") and Bloom's Vulkan cannot make one, so a game
/// with no DXC beside it, whose wgpu has no DX12, could not start. The window's own module, which
/// for a window the host made may not be this program's; this program's if the window says none.
#[cfg(windows)]
fn win32_window_handle(hwnd: std::num::NonZeroIsize) -> raw_window_handle::Win32WindowHandle {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::WindowsAndMessaging::{GetWindowLongPtrW, GWLP_HINSTANCE};
    let mut handle = raw_window_handle::Win32WindowHandle::new(hwnd);
    let own = unsafe { GetWindowLongPtrW(HWND(hwnd.get() as _), GWLP_HINSTANCE) };
    let module = || unsafe { GetModuleHandleW(None) }.map_or(0, |m| m.0 as isize);
    handle.hinstance =
        std::num::NonZeroIsize::new(own).or_else(|| std::num::NonZeroIsize::new(module()));
    handle
}

fn engine() -> &'static mut EngineState {
    unsafe { ENGINE.get_mut().expect("Engine not initialized") }
}
/// Asset-path hook for define_core_ffi!: identity in a checkout or a writable
/// folder; in a read-only install (MSIX, Program Files) the files the game
/// writes go to %LOCALAPPDATA%\<exe name>. See `install_paths`.
fn bloom_resolve_asset_path(path: &str) -> std::borrow::Cow<'_, str> {
    install_paths::resolve(path)
}

// The full shared (non-physics) FFI surface. See bloom_shared::ffi_core
// docs for the contract; tools/validate-ffi.js checks parity in CI.
bloom_shared::define_core_ffi!();

/// Map Win32 virtual key code to Bloom key code.
fn map_keycode(vk: u32) -> usize {
    match vk {
        0x41..=0x5A => vk as usize,                // A-Z map directly (65-90)
        0x30..=0x39 => vk as usize,                // 0-9 map directly (48-57)
        0x70..=0x7B => (vk - 0x70 + 112) as usize, // F1-F12
        0x26 => 256,                               // VK_UP
        0x28 => 257,                               // VK_DOWN
        0x25 => 258,                               // VK_LEFT
        0x27 => 259,                               // VK_RIGHT
        0x20 => 32,                                // VK_SPACE
        0x0D => 265,                               // VK_RETURN → Bloom ENTER
        0x1B => 27,                                // VK_ESCAPE
        0x09 => 9,                                 // VK_TAB
        0x08 => 8,                                 // VK_BACK
        0x2E => 127,                               // VK_DELETE
        0x2D => 260,                               // VK_INSERT
        0x24 => 261,                               // VK_HOME
        0x23 => 262,                               // VK_END
        0x21 => 263,                               // VK_PRIOR (Page Up)
        0x22 => 264,                               // VK_NEXT (Page Down)
        0xA0 => 280,                               // VK_LSHIFT
        0xA1 => 281,                               // VK_RSHIFT
        0xA2 => 282,                               // VK_LCONTROL
        0xA3 => 283,                               // VK_RCONTROL
        0xA4 => 284,                               // VK_LMENU (Left Alt)
        0xA5 => 285,                               // VK_RMENU (Right Alt)
        0x5B => 286,                               // VK_LWIN
        0x5C => 287,                               // VK_RWIN
        _ => 0,
    }
}

// Windows reports the GENERIC modifier VKs — VK_SHIFT (0x10), VK_CONTROL (0x11),
// VK_MENU (0x12) — in WM_KEYDOWN/UP for BOTH the left and right keys. The
// side-specific codes (VK_LSHIFT 0xA0, etc.) come back only from GetKeyState,
// never in the message wParam. map_keycode knows only the side-specific codes,
// so a raw generic VK mapped to 0 and was dropped: every Shift and Ctrl press
// vanished, which is why sprint (Shift) and dodge (Ctrl) silently never fired on
// Windows. Recover the side from lParam — scancode for Shift (LShift = 0x2A,
// RShift = 0x36), the extended-key bit for Ctrl/Alt (the right-hand ones are
// flagged extended).
fn resolve_modifier_vk(vk: u32, lparam: isize) -> u32 {
    let scancode = ((lparam >> 16) & 0xFF) as u32;
    let extended = (lparam >> 24) & 1 != 0;
    match vk {
        0x10 => {
            if scancode == 0x36 {
                0xA1
            } else {
                0xA0
            }
        } // VK_SHIFT   -> R/L
        0x11 => {
            if extended {
                0xA3
            } else {
                0xA2
            }
        } // VK_CONTROL -> R/L
        0x12 => {
            if extended {
                0xA5
            } else {
                0xA4
            }
        } // VK_MENU    -> R/L
        _ => vk,
    }
}

// ---------------------------------------------------------------------------
// Crash reporting (title-freeze / EN-020 investigation): the game was dying
// with empty stderr, no WER event, and no dump — i.e. invisibly. Catch
// unhandled SEH exceptions, print code + module-relative address
// (symbolizable against main.pdb via llvm-symbolizer), and write our own
// minidump. Fast-fail (0xC0000409) bypasses this filter by design, so a
// death with no output at all narrows to fail-fast / TerminateProcess.
#[cfg(windows)]
mod hid_pads;
#[cfg(windows)]
mod hid_pads_generic;

#[cfg(windows)]
mod crash_report {
    use std::os::windows::io::AsRawHandle;
    use std::sync::atomic::{AtomicBool, Ordering};
    use windows::core::{s, w};
    use windows::Win32::Foundation::BOOL;
    use windows::Win32::System::Diagnostics::Debug::{
        SetUnhandledExceptionFilter, EXCEPTION_POINTERS, MINIDUMP_EXCEPTION_INFORMATION,
    };
    use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};
    use windows::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentProcessId, GetCurrentThreadId,
    };

    // dbghelp.dll is loaded at crash time — its import lib is not on
    // perry's link line, and adding manifest libs would force a
    // .perry-cache clear for every consumer of the engine.
    type MiniDumpWriteDumpFn = unsafe extern "system" fn(
        hprocess: *mut core::ffi::c_void,
        processid: u32,
        hfile: *mut core::ffi::c_void,
        dumptype: i32,
        exceptionparam: *const MINIDUMP_EXCEPTION_INFORMATION,
        userstreamparam: *const core::ffi::c_void,
        callbackparam: *const core::ffi::c_void,
    ) -> i32;

    // MiniDumpNormal | MiniDumpWithIndirectlyReferencedMemory | MiniDumpWithThreadInfo
    const DUMP_FLAGS: i32 = 0x0000_0040 | 0x0000_1000;

    static INSTALLED: AtomicBool = AtomicBool::new(false);

    pub fn install() {
        if INSTALLED.swap(true, Ordering::SeqCst) {
            return;
        }
        unsafe {
            SetUnhandledExceptionFilter(Some(filter));
        }
        eprintln!("bloom: crash filter installed (dumps -> tools/.testout/dumps)");
    }

    unsafe extern "system" fn filter(info: *const EXCEPTION_POINTERS) -> i32 {
        let (code, addr) = {
            let mut c = 0u32;
            let mut a = 0usize;
            if !info.is_null() {
                let rec = (*info).ExceptionRecord;
                if !rec.is_null() {
                    c = (*rec).ExceptionCode.0 as u32;
                    a = (*rec).ExceptionAddress as usize;
                }
            }
            (c, a)
        };
        let base = GetModuleHandleW(None).map(|m| m.0 as usize).unwrap_or(0);
        let rel = addr.wrapping_sub(base);
        eprintln!("bloom: FATAL unhandled exception {code:#010x} at {addr:#x} (main.exe+{rel:#x})");

        let dumps = crate::install_paths::resolve_write("tools/.testout/dumps").into_owned();
        let _ = std::fs::create_dir_all(&dumps);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let path = format!(
            "{dumps}/crash_main_{}_{stamp:x}.dmp",
            GetCurrentProcessId()
        );
        let write_dump = LoadLibraryW(w!("dbghelp.dll"))
            .ok()
            .and_then(|h| GetProcAddress(h, s!("MiniDumpWriteDump")))
            .map(|p| std::mem::transmute::<_, MiniDumpWriteDumpFn>(p));
        match (std::fs::File::create(&path), write_dump) {
            (Ok(f), Some(dump_fn)) => {
                let exc = MINIDUMP_EXCEPTION_INFORMATION {
                    ThreadId: GetCurrentThreadId(),
                    ExceptionPointers: info as *mut EXCEPTION_POINTERS,
                    ClientPointers: BOOL(0),
                };
                let ok = dump_fn(
                    GetCurrentProcess().0,
                    GetCurrentProcessId(),
                    f.as_raw_handle() as *mut core::ffi::c_void,
                    DUMP_FLAGS,
                    &exc,
                    core::ptr::null(),
                    core::ptr::null(),
                );
                if ok != 0 {
                    eprintln!("bloom: minidump written: {path}");
                } else {
                    eprintln!("bloom: minidump FAILED (MiniDumpWriteDump returned FALSE)");
                }
            }
            (Err(e), _) => eprintln!("bloom: minidump file create failed: {e}"),
            (_, None) => eprintln!("bloom: minidump unavailable (dbghelp load failed)"),
        }
        1 // EXCEPTION_EXECUTE_HANDLER — let the process die
    }
}

// Win32 windowing implementation
#[cfg(windows)]
mod win32 {
    use super::*;
    use raw_window_handle::{
        RawDisplayHandle, RawWindowHandle, Win32WindowHandle, WindowsDisplayHandle,
    };
    use windows::core::*;
    use windows::Win32::Foundation::*;
    use windows::Win32::Graphics::Gdi::*;
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::HiDpi::*;
    use windows::Win32::UI::WindowsAndMessaging::*;

    static mut HWND_GLOBAL: Option<HWND> = None;

    /// The Bloom-owned top-level window, for platform features that need an
    /// owner (dialogs, SetWindowTextW, clipboard). None in embedded mode.
    pub fn main_hwnd() -> Option<HWND> {
        unsafe { HWND_GLOBAL }
    }
    static mut IS_FULLSCREEN: bool = false;
    static mut WINDOWED_STYLE: u32 = 0;
    static mut WINDOWED_RECT: RECT = RECT {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };

    pub fn set_fullscreen(fullscreen: bool) {
        unsafe {
            let Some(hwnd) = HWND_GLOBAL else { return };

            if fullscreen && !IS_FULLSCREEN {
                // Save current style and window rect for restore
                WINDOWED_STYLE = GetWindowLongW(hwnd, GWL_STYLE) as u32;
                let _ = GetWindowRect(hwnd, &mut WINDOWED_RECT);

                // Get monitor dimensions
                let monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
                let mut mi: MONITORINFO = std::mem::zeroed();
                mi.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
                let _ = GetMonitorInfoW(monitor, &mut mi);

                // Set borderless fullscreen
                SetWindowLongW(hwnd, GWL_STYLE, (WS_POPUP | WS_VISIBLE).0 as i32);
                let _ = SetWindowPos(
                    hwnd,
                    HWND_TOP,
                    mi.rcMonitor.left,
                    mi.rcMonitor.top,
                    mi.rcMonitor.right - mi.rcMonitor.left,
                    mi.rcMonitor.bottom - mi.rcMonitor.top,
                    SWP_FRAMECHANGED | SWP_NOOWNERZORDER,
                );
                IS_FULLSCREEN = true;
            } else if !fullscreen && IS_FULLSCREEN {
                // Restore windowed mode
                SetWindowLongW(hwnd, GWL_STYLE, WINDOWED_STYLE as i32);
                let _ = SetWindowPos(
                    hwnd,
                    None,
                    WINDOWED_RECT.left,
                    WINDOWED_RECT.top,
                    WINDOWED_RECT.right - WINDOWED_RECT.left,
                    WINDOWED_RECT.bottom - WINDOWED_RECT.top,
                    SWP_FRAMECHANGED | SWP_NOOWNERZORDER | SWP_NOZORDER,
                );
                IS_FULLSCREEN = false;
            }
        }
    }

    pub fn toggle_fullscreen() {
        unsafe {
            set_fullscreen(!IS_FULLSCREEN);
        }
    }

    unsafe fn mouse_button(hwnd: HWND, msg: u32, lparam: LPARAM) {
        if let Some(eng) = ENGINE.get_mut() {
            let scale = dpi_scale(hwnd);
            let x = (lparam.0 as i16 as f64) / scale;
            let y = ((lparam.0 >> 16) as i16 as f64) / scale;
            let right = matches!(msg, WM_RBUTTONDOWN | WM_RBUTTONUP);
            let down = matches!(msg, WM_LBUTTONDOWN | WM_RBUTTONDOWN);
            eng.input.mouse_button_at(right as usize, down, x, y);
        }
    }

    unsafe extern "system" fn wndproc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_CLOSE => {
                // Diagnostic (title-freeze investigation): who closes us?
                eprintln!("bloom: WM_CLOSE received");
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
            WM_DESTROY => {
                eprintln!("bloom: WM_DESTROY — should_close set, main loop will exit cleanly");
                PostQuitMessage(0);
                if let Some(eng) = ENGINE.get_mut() {
                    eng.should_close = true;
                }
                LRESULT(0)
            }
            WM_MOUSEWHEEL => {
                if let Some(eng) = ENGINE.get_mut() {
                    let delta = (wparam.0 >> 16) as i16 as f64 / 120.;
                    eng.input.events.push(bloom_shared::input_events::Event::Wheel(
                        [eng.input.mouse_x as f32, eng.input.mouse_y as f32], delta));
                }
                LRESULT(0)
            }
            WM_KILLFOCUS => {
                if let Some(eng) = ENGINE.get_mut() {
                    eng.input.events.push(bloom_shared::input_events::Event::FocusLost);
                }
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
            WM_KEYDOWN => {
                let bloom_key = map_keycode(resolve_modifier_vk(wparam.0 as u32, lparam.0));
                if bloom_key > 0 {
                    if let Some(eng) = ENGINE.get_mut() {
                        eng.input.set_key_down(bloom_key);
                        // lParam bit 30 = previous key state: 1 means this is
                        // an OS auto-repeat, surfaced as its own isKeyRepeated
                        // edge (isKeyPressed stays initial-press-only).
                        if (lparam.0 >> 30) & 1 == 1 {
                            eng.input.queue_key_repeat(bloom_key);
                        }
                    }
                }
                // F12 — native screenshot hotkey. Perry currently drops
                // the game-side takeScreenshot FFI call entirely
                // (PerryTS/perry#6087), so the capture is triggered here
                // where no compiler sits in the path. Initial press only
                // (lparam bit 30 = previous key state) so holding the key
                // doesn't machine-gun PNGs. The file lands in the working
                // directory with a timestamped name; the readback runs at
                // this frame's end_frame.
                if wparam.0 as u32 == 0x7B && (lparam.0 as u32 >> 30) & 1 == 0 {
                    if let Some(eng) = ENGINE.get_mut() {
                        let ms = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_millis())
                            .unwrap_or(0);
                        let path = format!("screenshot_{}.png", ms);
                        eprintln!("bloom: F12 screenshot -> {}", path);
                        eng.renderer.screenshot_requested = true;
                        eng.renderer.pending_screenshot_path = Some(path);
                    }
                }
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
            // Typed text (issue 145): a UTF-16 code unit a message, a character outside the
            // Basic Multilingual Plane as two (its high surrogate kept until the low one comes).
            WM_CHAR => {
                static mut HIGH_SURROGATE: u16 = 0;
                let unit = wparam.0 as u16;
                let cp = if (0xD800..0xDC00).contains(&unit) {
                    HIGH_SURROGATE = unit;
                    None
                } else if (0xDC00..0xE000).contains(&unit) {
                    let high = HIGH_SURROGATE;
                    HIGH_SURROGATE = 0;
                    (high != 0)
                        .then(|| 0x10000 + (((high as u32) - 0xD800) << 10) + ((unit as u32) - 0xDC00))
                } else {
                    HIGH_SURROGATE = 0;
                    Some(unit as u32)
                };
                if let Some(cp) = cp {
                    if cp >= 32 || cp == 8 || cp == 13 || cp == 9 {
                        if let Some(eng) = ENGINE.get_mut() {
                            eng.input.push_char(cp);
                        }
                    }
                }
                LRESULT(0)
            }
            WM_KEYUP => {
                let bloom_key = map_keycode(resolve_modifier_vk(wparam.0 as u32, lparam.0));
                if bloom_key > 0 {
                    if let Some(eng) = ENGINE.get_mut() {
                        eng.input.set_key_up(bloom_key);
                    }
                }
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
            WM_MOUSEMOVE => {
                // lParam carries PHYSICAL client pixels. The rest of the
                // engine — screenWidth, all 2D drawing, picking — works in
                // LOGICAL units (see the WM_SIZE handler), so divide by the
                // window's DPI scale before handing coordinates in. Without
                // this, every hit-test on a scaled display (125%/150%…) lands
                // scale× away from the pointer — buttons near the top-left
                // almost work, everything else misses.
                let x = (lparam.0 & 0xFFFF) as i16 as f64;
                let y = ((lparam.0 >> 16) & 0xFFFF) as i16 as f64;
                let scale = dpi_scale(hwnd);
                if let Some(eng) = ENGINE.get_mut() {
                    if eng.input.cursor_disabled {
                        // FPS-style capture: accumulate the movement away from
                        // the window centre as a raw delta, then snap the OS
                        // cursor back to centre so look never hits the screen
                        // edge. (begin_frame consumes raw_delta when the cursor
                        // is disabled.) The recenter generates another
                        // WM_MOUSEMOVE at the centre with zero delta — no loop.
                        // Centre math and SetCursorPos stay PHYSICAL (that is
                        // what GetClientRect/ClientToScreen speak); only the
                        // delta handed to the engine converts to logical, so
                        // look sensitivity matches macOS point-deltas.
                        let mut rect = RECT::default();
                        let _ = GetClientRect(hwnd, &mut rect);
                        let cx = ((rect.right - rect.left) / 2) as f64;
                        let cy = ((rect.bottom - rect.top) / 2) as f64;
                        let dx = x - cx;
                        let dy = y - cy;
                        if dx != 0.0 || dy != 0.0 {
                            eng.input.accumulate_mouse_delta(dx / scale, dy / scale);
                            let mut pt = POINT { x: cx as i32, y: cy as i32 };
                            let _ = ClientToScreen(hwnd, &mut pt);
                            let _ = SetCursorPos(pt.x, pt.y);
                        }
                    } else {
                        eng.input.set_mouse_position(x / scale, y / scale);
                    }
                }
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
            WM_LBUTTONDOWN | WM_LBUTTONUP | WM_RBUTTONDOWN | WM_RBUTTONUP => {
                mouse_button(hwnd, msg, lparam);
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
            0x0005 /* WM_SIZE */ => {
                // lParam carries the new client-area size in *physical*
                // pixels (Per-Monitor-Aware-V2). Derive logical via
                // current DPI so the rest of the engine sees the same
                // logical/physical split macOS does.
                let phys_w = (lparam.0 & 0xFFFF) as u32;
                let phys_h = ((lparam.0 >> 16) & 0xFFFF) as u32;
                if phys_w > 0 && phys_h > 0 {
                    if let Some(eng) = ENGINE.get_mut() {
                        {
                            let scale = dpi_scale(hwnd);
                            let log_w = ((phys_w as f64) / scale).round() as u32;
                            let log_h = ((phys_h as f64) / scale).round() as u32;
                            eng.renderer.window_resized(phys_w, phys_h, log_w, log_h);
                        }
                    }
                }
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
            0x02E0 /* WM_DPICHANGED */ => {
                // The window dragged onto a different-DPI monitor.
                // lParam holds a suggested RECT — Windows wants us to
                // accept this geometry to keep the window's apparent
                // size constant across the DPI change. The follow-up
                // WM_SIZE handles the renderer resize.
                let suggested = &*(lparam.0 as *const RECT);
                let _ = SetWindowPos(
                    hwnd, None,
                    suggested.left, suggested.top,
                    suggested.right - suggested.left,
                    suggested.bottom - suggested.top,
                    SWP_NOZORDER | SWP_NOACTIVATE,
                );
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    /// Returns (hwnd, physical_w, physical_h). Caller's `width`/`height`
    /// are *logical* — on a HiDPI monitor with scale 2.0 the window
    /// will appear logically the right size while its client area is
    /// scaled-up physical pixels for the renderer to fill.
    pub fn create_window(width: f64, height: f64, title: &str) -> (HWND, u32, u32) {
        unsafe {
            // Per-Monitor-Aware-V2: the window's DPI tracks the monitor
            // it's currently on, and Windows fires WM_DPICHANGED when
            // it moves between monitors of different DPI. Without this
            // call, Win32 silently virtualises us to 96 DPI on HiDPI
            // displays — a 4K monitor would render at ~2560×1440.
            // Safe to call early; ignored on pre-Win10 1703.
            let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

            let hmodule = GetModuleHandleW(None).unwrap();
            let hinstance: HINSTANCE = hmodule.into();
            let class_name = w!("BloomWindowClass");

            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: CS_HREDRAW | CS_VREDRAW,
                lpfnWndProc: Some(wndproc),
                hInstance: hinstance,
                lpszClassName: class_name,
                hCursor: LoadCursorW(None, IDC_ARROW).unwrap(),
                ..Default::default()
            };
            RegisterClassExW(&wc);

            let title_wide: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();

            // Initial window size in physical pixels. We don't have a
            // window handle yet, so use the system DPI — close enough,
            // and WM_DPICHANGED will resize on the first move if the
            // user lands on a different-DPI monitor.
            let system_dpi = GetDpiForSystem().max(96);
            let scale = system_dpi as f64 / 96.0;
            let phys_w = (width * scale).round() as i32;
            let phys_h = (height * scale).round() as i32;

            let hwnd = CreateWindowExW(
                WINDOW_EX_STYLE::default(),
                class_name,
                PCWSTR(title_wide.as_ptr()),
                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                phys_w,
                phys_h,
                None,
                None,
                Some(&hinstance),
                None,
            )
            .unwrap();

            ShowWindow(hwnd, SW_SHOW);
            HWND_GLOBAL = Some(hwnd);

            // After the window exists, query the actual client-area
            // size. Includes whatever DWM trimmed for borders and
            // reflects this monitor's DPI rather than the system one.
            let mut rect = RECT::default();
            let _ = GetClientRect(hwnd, &mut rect);
            let actual_w = (rect.right - rect.left).max(1) as u32;
            let actual_h = (rect.bottom - rect.top).max(1) as u32;
            (hwnd, actual_w, actual_h)
        }
    }

    /// Current per-monitor DPI scale for this window (1.0 on a 96-DPI
    /// monitor, 2.0 on a Retina-class 192-DPI monitor, etc.). Falls
    /// back to 1.0 if the API is missing (pre-Win10 1607).
    pub fn dpi_scale(hwnd: HWND) -> f64 {
        unsafe {
            let dpi = GetDpiForWindow(hwnd);
            if dpi == 0 {
                1.0
            } else {
                dpi as f64 / 96.0
            }
        }
    }

    pub fn poll_events() {
        unsafe {
            let mut msg = MSG::default();
            while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).into() {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
    }

    // ---- Embedded mode (Perry UI BloomView host window) ----
    //
    // When Bloom renders into a Perry UI child window, that window already has
    // Perry's own WNDPROC. We classic-subclass it so Bloom sees the WM_SIZE /
    // keyboard / mouse it needs (its own `wndproc` above never runs for a
    // foreign-class window), then chain to the original proc. The host's
    // message loop dispatches these — Bloom never pumps in embedded mode.
    static mut EMBED_ORIG_WNDPROC: isize = 0;

    unsafe extern "system" fn embedded_wndproc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            0x0005 /* WM_SIZE */ => {
                let phys_w = (lparam.0 & 0xFFFF) as u32;
                let phys_h = ((lparam.0 >> 16) & 0xFFFF) as u32;
                if phys_w > 0 && phys_h > 0 {
                    if let Some(eng) = ENGINE.get_mut() {
                        {
                            let scale = dpi_scale(hwnd);
                            let log_w = ((phys_w as f64) / scale).round() as u32;
                            let log_h = ((phys_h as f64) / scale).round() as u32;
                            eng.renderer.window_resized(phys_w, phys_h, log_w, log_h);
                        }
                    }
                }
            }
            WM_MOUSEWHEEL => {
                if let Some(eng) = ENGINE.get_mut() {
                    let delta = (wparam.0 >> 16) as i16 as f64 / 120.;
                    eng.input.events.push(bloom_shared::input_events::Event::Wheel(
                        [eng.input.mouse_x as f32, eng.input.mouse_y as f32], delta));
                }
            }
            WM_KILLFOCUS => {
                if let Some(eng) = ENGINE.get_mut() {
                    eng.input.events.push(bloom_shared::input_events::Event::FocusLost);
                }
            }
            WM_KEYDOWN => {
                let k = map_keycode(resolve_modifier_vk(wparam.0 as u32, lparam.0));
                if k > 0 {
                    if let Some(eng) = ENGINE.get_mut() {
                        eng.input.set_key_down(k);
                        if (lparam.0 >> 30) & 1 == 1 { eng.input.queue_key_repeat(k); }
                    }
                }
            }
            WM_KEYUP => {
                let k = map_keycode(resolve_modifier_vk(wparam.0 as u32, lparam.0));
                if k > 0 { if let Some(eng) = ENGINE.get_mut() { eng.input.set_key_up(k); } }
            }
            WM_MOUSEMOVE => {
                // Physical -> logical, same as the standalone window proc.
                let scale = dpi_scale(hwnd);
                let x = ((lparam.0 & 0xFFFF) as i16 as f64) / scale;
                let y = (((lparam.0 >> 16) & 0xFFFF) as i16 as f64) / scale;
                if let Some(eng) = ENGINE.get_mut() { eng.input.set_mouse_position(x, y); }
            }
            WM_LBUTTONDOWN | WM_LBUTTONUP | WM_RBUTTONDOWN | WM_RBUTTONUP => {
                mouse_button(hwnd, msg, lparam);
            }
            _ => {}
        }
        let orig: WNDPROC = std::mem::transmute(EMBED_ORIG_WNDPROC);
        CallWindowProcW(orig, hwnd, msg, wparam, lparam)
    }

    /// Subclass a host-provided child window so Bloom receives resize/input.
    pub unsafe fn attach_subclass(hwnd: HWND) {
        let prev = SetWindowLongPtrW(hwnd, GWLP_WNDPROC, embedded_wndproc as usize as isize);
        EMBED_ORIG_WNDPROC = prev;
        HWND_GLOBAL = Some(hwnd);
    }
}

/// Whether this build draws with Bloom's own Direct3D 12 backend: the same answer as
/// `default_backend` and `backend` in bgpu's build.rs give, in this crate's words (that
/// script's cfgs are not visible here). Named, or any Windows target without Vulkan named.
const BLOOM_D3D12: bool = cfg!(any(feature = "d3d12-backend", not(feature = "vulkan-backend")));

/// The pack of cooked shaders a game ships for Bloom's Direct3D 12: `shaders/d3d12.pack`
/// beside the executable (docs/d3d12-backend-known-issues.md, "Cooked shaders"). Says in one
/// line whether one is used. A run with `BLOOM_COOKED_SHADERS`, which names its own, and
/// a build without the backend: nothing.
fn use_shipped_cooked_shaders() {
    if !BLOOM_D3D12 || std::env::var_os("BLOOM_COOKED_SHADERS").is_some() {
        return;
    }
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    let Some(folder) = exe.parent() else {
        return;
    };
    let pack = folder.join("shaders").join("d3d12.pack");
    gpu::use_cooked_shaders(&pack);
    // A pack that is there but not used has said why already.
    if !pack.is_file() {
        eprintln!(
            "gpu shaders: no shaders/d3d12.pack beside the game; they are cooked in the process"
        );
    }
}

#[no_mangle]
pub extern "C" fn bloom_init_window(
    width: f64,
    height: f64,
    title_ptr: *const u8,
    fullscreen: f64,
) {
    let title = str_from_header(title_ptr);
    install_paths::init();

    #[cfg(windows)]
    {
        crash_report::install();
        let (hwnd, phys_w, phys_h) = win32::create_window(width, height, title);
        unsafe {
            init_engine_for_hwnd(hwnd, width as u32, height as u32, phys_w, phys_h);
        }
        if fullscreen != 0.0 {
            win32::set_fullscreen(true);
        }
    }

    #[cfg(not(windows))]
    {
        let _ = (width, height, title, fullscreen);
        panic!("bloom-windows can only run on Windows");
    }
}

/// How much an adapter is wanted, compared field by field (higher wins): asked
/// for by name, the kind of device (discrete > integrated > virtual/other >
/// CPU rasteriser), ray query when it will be used, DX12 over other backends.
type AdapterRank = (bool, u8, bool, bool);

fn adapter_rank(
    named: bool,
    device_type: gpu::DeviceType,
    rt_used: bool,
    backend: gpu::Backend,
) -> AdapterRank {
    let kind = match device_type {
        gpu::DeviceType::DiscreteGpu => 3,
        gpu::DeviceType::IntegratedGpu => 2,
        gpu::DeviceType::VirtualGpu | gpu::DeviceType::Other => 1,
        gpu::DeviceType::Cpu => 0,
    };
    (named, kind, rt_used, backend == gpu::Backend::Dx12)
}

#[cfg(test)]
mod adapter_rank_tests {
    use super::adapter_rank;
    use bloom_shared::gpu::{Backend, DeviceType};

    #[test]
    fn a_gpu_without_ray_query_beats_warp_with_it() {
        let gpu = adapter_rank(false, DeviceType::DiscreteGpu, false, Backend::Dx12);
        let warp = adapter_rank(false, DeviceType::Cpu, false, Backend::Dx12);
        assert!(gpu > warp);
        let igpu = adapter_rank(false, DeviceType::IntegratedGpu, false, Backend::Dx12);
        let warp_rt = adapter_rank(false, DeviceType::Cpu, true, Backend::Dx12);
        assert!(igpu > warp_rt);
    }

    #[test]
    fn discrete_beats_integrated_even_when_only_the_igpu_traces_rays() {
        let dgpu = adapter_rank(false, DeviceType::DiscreteGpu, false, Backend::Dx12);
        let igpu = adapter_rank(false, DeviceType::IntegratedGpu, true, Backend::Dx12);
        assert!(dgpu > igpu);
    }

    #[test]
    fn ray_query_then_dx12_break_ties_and_a_name_beats_everything() {
        let rt = adapter_rank(false, DeviceType::DiscreteGpu, true, Backend::Vulkan);
        let no_rt = adapter_rank(false, DeviceType::DiscreteGpu, false, Backend::Dx12);
        assert!(rt > no_rt);
        let dx = adapter_rank(false, DeviceType::IntegratedGpu, false, Backend::Dx12);
        let vk = adapter_rank(false, DeviceType::IntegratedGpu, false, Backend::Vulkan);
        assert!(dx > vk);
        let named = adapter_rank(true, DeviceType::IntegratedGpu, false, Backend::Vulkan);
        assert!(named > adapter_rank(false, DeviceType::DiscreteGpu, true, Backend::Dx12));
    }
}

/// Build the wgpu surface + engine on an existing HWND (top-level window or
/// host-provided child). Shared by `bloom_init_window` (Bloom owns the window)
/// and `bloom_attach_hwnd` (a Perry UI `BloomView` child window). `logical_*`
/// are DPI-independent sizes; `phys_*` are the surface's physical client size.
#[cfg(windows)]
unsafe fn init_engine_for_hwnd(
    hwnd: windows::Win32::Foundation::HWND,
    logical_w: u32,
    logical_h: u32,
    phys_w: u32,
    phys_h: u32,
) {
    // Compile shaders with DXC, not FXC.
    //
    // This is not a nicety. wgpu's DX12 backend reports the adapter's
    // shader model as min(device, compiler), and FXC — its default — caps
    // that at 5.1. Hardware ray query requires 6.5 (wgpu-hal
    // dx12/adapter.rs: `supports_ray_tracing`), so with FXC,
    // EXPERIMENTAL_RAY_QUERY is never exposed on DX12 on *any* GPU, no
    // matter how capable. Lumen then silently takes its software path and
    // the frame quietly loses its hardware-traced GI. That is what the
    // `ray_query=false` in the boot line has been telling us.
    //
    // DXC is loaded at runtime from `dxcompiler.dll` + `dxil.dll`. wgpu's
    // `static-dxc` feature would avoid the DLLs but needs MSVC's ATL,
    // which is not part of a default toolchain install. Both DLLs ship
    // with the Windows SDK; `tools/fetch-dxc.ps1` copies them next to the
    // binary. If they are missing, wgpu falls back to FXC on its own — we
    // lose HW ray query, exactly as before, and nothing else breaks.
    let mut backend_options = gpu::BackendOptions::default();
    backend_options.dx12.shader_compiler = gpu::Dx12Compiler::DynamicDxc {
        dxc_path: String::from("dxcompiler.dll"),
    };

    // Before the device: the game's cooked shaders, if it ships them. Making the device makes
    // a pipeline already (the first-instance fix-up below shader model 6.8).
    use_shipped_cooked_shaders();
    bloom_shared::logging::install(); // the instance and its adapters may warn
        let backends = configured_backends();
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends,
        backend_options,
        ..bloom_shared::gpu_env::descriptor()
    });

    let surface = unsafe {
        let handle = win32_window_handle(std::num::NonZeroIsize::new(hwnd.0 as isize).unwrap());
        let raw = raw_window_handle::RawWindowHandle::Win32(handle);
        instance
            .create_surface_unsafe(gpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: Some(raw_window_handle::RawDisplayHandle::Windows(
                    raw_window_handle::WindowsDisplayHandle::new(),
                )),
                raw_window_handle: raw,
            })
            .expect("Failed to create surface")
    };

    // Pick the GPU.
    //
    // The kind of adapter comes first: a discrete GPU, then an integrated
    // one, then anything else, and a CPU rasteriser (Microsoft Basic Render
    // Driver / WARP, which DX12 always lists and which reports ray query)
    // only when there is nothing else. Until 2026-11 the first adapter with
    // ray query won outright, which sent any GPU without it (GTX 10-series,
    // older Radeons, most Intel iGPUs) to WARP at a few frames per second,
    // and could put a hybrid laptop on its integrated GPU because DXGI lists
    // the one driving the panel first.
    //
    // Within the best kind, ray query is preferred only when something will
    // use it (BLOOM_HW_GI, BLOOM_PT or --pt; see want_hw below: the feature
    // is opt-in), then DX12 over Vulkan, then the enumeration order.
    // BLOOM_FORCE_SW_GI keeps its meaning and stops the ray-query preference.
    // BLOOM_ADAPTER=<part of a name> picks a GPU by name when it exists.
    let rt_requested = (std::env::var("BLOOM_HW_GI")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
        || std::env::var("BLOOM_PT").is_ok()
        || std::env::args().any(|a| a == "--pt"))
        && !std::env::var("BLOOM_FORCE_SW_GI")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
    let by_name = std::env::var("BLOOM_ADAPTER")
        .ok()
        .map(|n| n.to_ascii_lowercase())
        .filter(|n| !n.is_empty());

    let candidates = pollster_block_on(instance.enumerate_adapters(backends));
    let mut best: Option<(AdapterRank, gpu::Adapter)> = None;
    for cand in candidates {
        let info = cand.get_info();
        let surf_ok = cand.is_surface_supported(&surface);
        let has_rt = cand
            .features()
            .contains(gpu::Features::EXPERIMENTAL_RAY_QUERY);
        eprintln!(
            "bloom: candidate '{}' ({:?}, {:?}), ray_query={}, surface={}",
            info.name, info.backend, info.device_type, has_rt, surf_ok,
        );
        if !surf_ok {
            continue;
        }
        let named = by_name
            .as_ref()
            .is_some_and(|n| info.name.to_ascii_lowercase().contains(n.as_str()));
        let rank = adapter_rank(named, info.device_type, has_rt && rt_requested, info.backend);
        if best.as_ref().is_none_or(|(b, _)| rank > *b) {
            best = Some((rank, cand));
        }
    }

    let adapter = match best {
        Some((_, a)) => a,
        None => pollster_block_on(instance.request_adapter(&gpu::RequestAdapterOptions {
            compatible_surface: Some(&surface),
            power_preference: gpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .expect("No adapter found"),
    };

    {
        // One line of boot truth: which GPU we got and whether the
        // features that silently reshape the frame (HW ray query for
        // GI, timestamps for the profiler) are available on it.
        let info = adapter.get_info();
        // GPU-driven submission reads its draw record through
        // @builtin(instance_index) and relies on the indirect draw's
        // first_instance. On DX12 (wgpu 29) that offset does not reach the
        // shader, so every draw reads record 0: roads, car bodies, wheels
        // and most props vanish or land in the wrong place. Use the classic
        // path there unless BLOOM_GPU_DRIVEN is set explicitly. #162 is the
        // fuller fix (bounded multi-draw fallback on DX12). Bloom's own
        // Direct3D 12 backend passes first_instance (#269): not there.
        if !BLOOM_D3D12
            && info.backend == gpu::Backend::Dx12
            && std::env::var_os("BLOOM_GPU_DRIVEN").is_none()
        {
            std::env::set_var("BLOOM_GPU_DRIVEN", "0");
            eprintln!("bloom: DX12: GPU-driven submission off (first_instance does not reach the shader)");
        }
        eprintln!(
            "bloom: adapter '{}' ({:?}), ray_query={}, timestamps={}, tex_arrays={}",
            info.name,
            info.backend,
            adapter
                .features()
                .contains(gpu::Features::EXPERIMENTAL_RAY_QUERY),
            adapter.features().contains(gpu::Features::TIMESTAMP_QUERY),
            adapter.features().contains(
                gpu::Features::TEXTURE_BINDING_ARRAY
                    | gpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING
            ),
        );
    }

    // 2026-07-16: HW ray query is OPT-IN now, not granted-by-default.
    // Measured on the shooter (760M, PT off): merely granting the
    // feature flips SSGI/WSRC to the HW trace and registers every
    // skinned draw for per-frame pre-skin + BLAS builds — costing
    // +20 ms/frame (14.4 vs 20.3 fps) AND losing the sun's cast
    // shadows (screenshot-confirmed twice). Until the HW path is
    // both cheaper and visually correct, nobody should get it by
    // accident just because dxcompiler.dll sits beside the exe.
    // Opt in with BLOOM_HW_GI=1; --pt / BLOOM_PT keep working (the
    // path tracer needs the feature at device creation).
    let want_hw = std::env::var("BLOOM_HW_GI")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
        || std::env::var("BLOOM_PT").is_ok()
        || std::env::args().any(|a| a == "--pt");
    let force_sw_gi = !want_hw
        || std::env::var("BLOOM_FORCE_SW_GI")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
    eprintln!("bloom: hw-gi opt-in: want_hw={want_hw} force_sw_gi={force_sw_gi}");
    let negotiated = pollster_block_on(
        bloom_shared::renderer::device_negotiation::request_device_with_fallback(
            &adapter,
            bloom_shared::renderer::device_negotiation::DeviceRequestOptions {
                allow_ray_query: !force_sw_gi,
                profile:
                    bloom_shared::renderer::device_negotiation::DeviceRequestProfile::NativeFull,
            },
        ),
    )
    .unwrap_or_else(|error| panic!("Failed to create renderer device: {error}"));
    eprintln!(
        "bloom: renderer device negotiation = {}",
        negotiated.report.report_json()
    );
    let negotiation_report = negotiated.report.report_json();
    let device = negotiated.device;
    let queue = negotiated.queue;

    let surface_caps = surface.get_capabilities(&adapter);
    let format = surface_caps.formats[0];
    // Surface is configured at the *physical* client-area size we
    // got back from create_window; Renderer::new takes the
    // caller's logical size separately so screenWidth() etc. keep
    // returning DPI-independent numbers.
    let surface_config = gpu::SurfaceConfiguration {
        // COPY_SRC: bloom_take_screenshot reads the swapchain back;
        // without it the readback copy is a swallowed validation
        // error and screenshots silently produce nothing on Windows.
        usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC,
        format,
        width: phys_w,
        height: phys_h,
        present_mode: gpu::PresentMode::Fifo,
        alpha_mode: surface_caps.alpha_modes[0],
        view_formats: vec![],
        desired_maximum_frame_latency: 2,
    };
    surface.configure(&device, &surface_config);

    // `Renderer::new` routes initial target creation through `resize`
    // itself, so the construction-time targets already honour
    // render_scale — no explicit resize needed here (it used to live
    // here, which left every non-Windows host with the bug).
    let mut renderer = Renderer::new(device, queue, surface, surface_config, logical_w, logical_h);
    renderer.set_device_negotiation_report(negotiation_report);
    let _ = ENGINE.set(EngineState::new(renderer));
    // At the end of the process: docs/vulkan-backend-known-issues.md, "exits without dropping".
    unsafe {
        engine().renderer.stop_prewarm_at_exit();
    }
}

/// Attach the engine to a host-owned `HWND` instead of creating its own
/// top-level window (PerryTS/perry#5519). `handle` is the child `HWND`
/// the host (Perry UI's `BloomView`) owns; `width`/`height` are its
/// client size in physical pixels. Returns 1.0 on success, 0.0 on a
/// null/invalid handle or surface bring-up failure. Idempotent once
/// attached.
#[no_mangle]
pub extern "C" fn bloom_attach_native(handle: i64, width: f64, height: f64) -> f64 {
    if handle == 0 {
        return 0.0;
    }
    if unsafe { ENGINE.get() }.is_some() {
        return 1.0;
    }

    #[cfg(windows)]
    {
        let Some(hwnd_nz) = std::num::NonZeroIsize::new(handle as isize) else {
            return 0.0;
        };
        let target = {
            let h = win32_window_handle(hwnd_nz);
            gpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: Some(raw_window_handle::RawDisplayHandle::Windows(
                    raw_window_handle::WindowsDisplayHandle::new(),
                )),
                raw_window_handle: raw_window_handle::RawWindowHandle::Win32(h),
            }
        };
        use_shipped_cooked_shaders();
        match unsafe {
            bloom_shared::attach::attach_engine(
                target,
                bloom_shared::attach::AttachParams {
                    backends: configured_backends(),
                    logical_w: (width as u32).max(1),
                    logical_h: (height as u32).max(1),
                    physical_w: (width as u32).max(1),
                    physical_h: (height as u32).max(1),
                    format: bloom_shared::attach::FormatPreference::First,
                },
            )
        } {
            Ok(es) => {
                unsafe {
                    let _ = ENGINE.set(es);
                }
                // At the end of the process: docs/vulkan-backend-known-issues.md, "exits without dropping".
                unsafe {
                    engine().renderer.stop_prewarm_at_exit();
                }
                1.0
            }
            Err(_) => 0.0,
        }
    }

    #[cfg(not(windows))]
    {
        let _ = (width, height);
        0.0
    }
}

/// Request a clean exit: makes `bloom_window_should_close` report true so the
/// game loop (blocking `while` or `runGame`) falls out on its next check.
/// Was an empty stub — callable from a game's quit path since SH-054 turned
/// the shooter's `break`-based exits into closeWindow() calls.
#[no_mangle]
pub extern "C" fn bloom_close_window() {
    engine().should_close = true;
}

/// Attach the engine to a host-provided child window (a Perry UI `BloomView`).
/// `hwnd_bits` is the raw HWND value as an integer (from `bloomViewGetHwnd`).
/// `width`/`height` are the logical viewport size. The engine builds its wgpu
/// surface on this window and subclasses it for resize/input; the host drives
/// frames via `bloom_begin_drawing` / `bloom_end_drawing`.
#[no_mangle]
pub extern "C" fn bloom_attach_hwnd(hwnd_bits: f64, width: f64, height: f64) {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::Foundation::{HWND, RECT};
        use windows::Win32::UI::WindowsAndMessaging::GetClientRect;
        let hwnd = HWND(hwnd_bits as i64 as isize as *mut core::ffi::c_void);
        let mut rect = RECT::default();
        let _ = GetClientRect(hwnd, &mut rect);
        let phys_w = (rect.right - rect.left).max(1) as u32;
        let phys_h = (rect.bottom - rect.top).max(1) as u32;
        if ENGINE.get().is_none() {
            init_engine_for_hwnd(hwnd, width as u32, height as u32, phys_w, phys_h);
        }
        EMBEDDED = true;
        win32::attach_subclass(hwnd);
    }
    #[cfg(not(windows))]
    {
        let _ = (hwnd_bits, width, height);
    }
}

/// Resize the engine's surface. `phys_*` are physical pixels, `log_*` logical.
/// Embedded `BloomView`s resize automatically via the subclassed WM_SIZE; this
/// is exposed for hosts that need to drive the size explicitly.
#[no_mangle]
pub extern "C" fn bloom_resize(phys_w: f64, phys_h: f64, log_w: f64, log_h: f64) {
    #[cfg(windows)]
    unsafe {
        if let Some(eng) = ENGINE.get_mut() {
            eng.renderer
                .resize(phys_w as u32, phys_h as u32, log_w as u32, log_h as u32);
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (phys_w, phys_h, log_w, log_h);
    }
}

#[no_mangle]
pub extern "C" fn bloom_window_should_close() -> f64 {
    #[cfg(windows)]
    unsafe {
        if EMBEDDED {
            return 0.0;
        }
    }
    if engine().should_close {
        #[cfg(windows)]
        end_pad_effects();
        1.0
    } else {
        0.0
    }
}

/// Which physical pad holds a Bloom pad number.
#[cfg(windows)]
#[derive(PartialEq)]
enum PadSource {
    XInput(u32),
    Hid(u32),
}

/// Pad numbers for every pad we read, XInput and HID alike: a pad gets the
/// lowest free number when it connects and keeps it until it disconnects, so
/// a lone PlayStation pad is pad 0 like a lone Xbox pad.
#[cfg(windows)]
static mut PAD_SLOTS: bloom_shared::input::PadSlots<PadSource> = bloom_shared::input::PadSlots::new();

/// Rumble for one pad: the motor levels to command now, counting the
/// request's seconds down. `active`: the game is in front.
#[cfg(windows)]
fn rumble_wanted(input: &mut bloom_shared::input::InputState, pad: usize, dt: f32, active: bool) -> (f32, f32) {
    let Some(r) = input.pad_rumble_mut(pad) else { return (0.0, 0.0) };
    let want = if r[2] > 0.0 && active { (r[0], r[1]) } else { (0.0, 0.0) };
    if r[2] > 0.0 {
        r[2] = (r[2] - dt).max(0.0);
    }
    want
}

/// Set the motors of an XInput pad, if they are not at this level.
#[cfg(windows)]
fn xinput_rumble(xi: u32, want: (f32, f32)) {
    use windows::Win32::UI::Input::XboxController::*;
    unsafe {
        let last = LAST_RUMBLE[xi as usize];
        if want != last {
            let vib = XINPUT_VIBRATION {
                wLeftMotorSpeed: (want.0 * 65535.0) as u16,
                wRightMotorSpeed: (want.1 * 65535.0) as u16,
            };
            let _ = XInputSetState(xi, &vib);
            LAST_RUMBLE[xi as usize] = want;
        }
    }
}

/// The game is ending: nothing a pad plays or shows shall outlast it. From `bloom_window_should_close`,
/// because a game that ends through ExitProcess runs no exit hook, and from such a hook for the others.
#[cfg(windows)]
extern "C" fn end_pad_effects() {
    for xi in 0..4 {
        xinput_rumble(xi, (0.0, 0.0));
    }
    hid_pads::rest_all();
}

#[cfg(windows)]
fn poll_gamepads() {
    use windows::Win32::UI::Input::XboxController::*;
    static AT_EXIT: std::sync::Once = std::sync::Once::new();
    AT_EXIT.call_once(|| {
        extern "C" {
            fn atexit(hook: extern "C" fn()) -> i32;
        }
        // SAFETY: a plain function, registered once.
        unsafe { atexit(end_pad_effects) };
    });
    let eng = engine();
    let dt = eng.delta_time as f32;
    // Effects play only while the game is in front; what a pad still has to play goes on when it is back.
    let active = !eng.should_close && hid_pads::in_front();
    #[allow(static_mut_refs)]
    let slots = unsafe { &mut PAD_SLOTS };
    slots.begin_poll();

    for xi in 0..4u32 {
        let mut state = XINPUT_STATE::default();
        let connected = unsafe { XInputGetState(xi, &mut state) } == 0;
        if !connected {
            if let Some(pad) = slots.release(&PadSource::XInput(xi)) {
                eng.input.set_pad(pad, None);
            }
            // Forget the commanded level so a reconnecting pad doesn't
            // inherit a stale "still buzzing" state.
            unsafe {
                LAST_RUMBLE[xi as usize] = (0.0, 0.0);
            }
            continue;
        }
        let Some(pad) = slots.claim(PadSource::XInput(xi)) else { continue };

        let gp = &state.Gamepad;
        let frame = bloom_shared::pad_maps::xinput_frame(
            gp.wButtons.0,
            [gp.sThumbLX, gp.sThumbLY, gp.sThumbRX, gp.sThumbRY],
            [gp.bLeftTrigger, gp.bRightTrigger],
        );
        eng.input.set_pad(pad, Some(&frame));

        let extras = bloom_shared::pad_extras::ExtrasFrame {
            features: bloom_shared::pad_extras::FEATURE_HAPTICS,
            ..Default::default()
        };
        eng.input.pad_extras[pad].report(&extras, dt);

        // EN-031 — rumble. `xinput_rumble` only pushes a new XInputSetState when
        // the commanded level actually changes, since the call goes out over
        // USB/BT and doing it every frame is wasteful.
        xinput_rumble(xi, rumble_wanted(&mut eng.input, pad, dt, active));
    }

    // PlayStation pads over HID.
    hid_pads::start();
    if let Ok(mut pads) = hid_pads::PADS.lock() {
        pads.retain_mut(|p| {
            if !p.alive {
                if let Some(pad) = slots.release(&PadSource::Hid(p.id)) {
                    eng.input.set_pad(pad, None);
                }
                p.close();
                return false;
            }
            let Some(frame) = p.frame else { return true };
            let Some(pad) = slots.claim(PadSource::Hid(p.id)) else { return true };
            eng.input.set_pad(pad, Some(&frame));
            eng.input.pad_extras[pad].report(&p.extras(dt, active), dt);
            let (lo, hi) = rumble_wanted(&mut eng.input, pad, dt, active);
            let asked = if active {
                *eng.input.pad_extras[pad].outputs()
            } else {
                Default::default()
            };
            p.show((lo * 255.0) as u8, (hi * 255.0) as u8, &asked);
            true
        });
    }

    // Any other gamepad, over HID as well. Their ids are of the same count.
    if let Ok(mut pads) = hid_pads_generic::PADS.lock() {
        pads.retain_mut(|p| {
            if !p.alive {
                if let Some(pad) = slots.release(&PadSource::Hid(p.id)) {
                    eng.input.set_pad(pad, None);
                }
                return false;
            }
            let Some(frame) = p.frame() else { return true };
            let Some(pad) = slots.claim(PadSource::Hid(p.id)) else { return true };
            eng.input.set_pad(pad, Some(&frame));
            eng.input.pad_extras[pad].report(&Default::default(), dt);
            true
        });
    }
}

/// Last vibration level actually pushed to each XInput slot, so we only call
/// XInputSetState on change.
#[cfg(windows)]
static mut LAST_RUMBLE: [(f32, f32); 4] = [(0.0, 0.0); 4];

#[no_mangle]
pub extern "C" fn bloom_begin_drawing() {
    #[cfg(windows)]
    {
        // In embedded mode the host (Perry UI) owns the message loop and
        // dispatches our subclassed window's messages — pumping here would
        // steal messages from the host. Only poll when Bloom owns the window.
        unsafe {
            if !EMBEDDED {
                win32::poll_events();
            }
        }
        poll_gamepads();
    }
    engine().begin_frame();
}

#[no_mangle]
pub extern "C" fn bloom_end_drawing() {
    engine().end_frame();
}

static AUDIO_RUNNING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[no_mangle]
pub extern "C" fn bloom_init_audio() {
    #[cfg(windows)]
    {
        use std::sync::atomic::Ordering;
        // started once: a second call would open a second output stream
        if AUDIO_RUNNING.swap(true, Ordering::SeqCst) {
            return;
        }

        // Move the render half into the audio thread; the engine keeps
        // only the command-producing control half.
        let renderer = engine().audio.take_renderer();
        std::thread::spawn(move || unsafe {
            wasapi_audio_thread(renderer);
        });
    }
}

#[no_mangle]
pub extern "C" fn bloom_close_audio() {
    AUDIO_RUNNING.store(false, std::sync::atomic::Ordering::SeqCst);
    std::thread::sleep(std::time::Duration::from_millis(50));
}

#[cfg(windows)]
unsafe fn wasapi_audio_thread(mut renderer: Option<bloom_shared::audio::AudioRenderer>) {
    use std::sync::atomic::Ordering;
    use windows::core::*;
    use windows::Win32::Media::Audio::*;
    use windows::Win32::System::Com::*;

    // Initialize COM on this thread
    let _ = CoInitializeEx(None, COINIT_MULTITHREADED);

    // Create device enumerator and get default output device
    let enumerator: IMMDeviceEnumerator =
        match CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL) {
            Ok(e) => e,
            Err(_) => return,
        };

    let device = match enumerator.GetDefaultAudioEndpoint(eRender, eConsole) {
        Ok(d) => d,
        Err(_) => return,
    };

    let audio_client: IAudioClient = match device.Activate(CLSCTX_ALL, None) {
        Ok(c) => c,
        Err(_) => return,
    };

    // Get mix format
    let mix_format_ptr = match audio_client.GetMixFormat() {
        Ok(f) => f,
        Err(_) => return,
    };
    let mix_format = &*mix_format_ptr;
    let sample_rate = mix_format.nSamplesPerSec;
    let channels = mix_format.nChannels as usize;

    // Initialize in shared mode with 20ms buffer
    let buffer_duration = 200_000; // 20ms in 100-nanosecond units
    if audio_client
        .Initialize(
            AUDCLNT_SHAREMODE_SHARED,
            0,
            buffer_duration,
            0,
            mix_format_ptr,
            None,
        )
        .is_err()
    {
        return;
    }

    let buffer_size = match audio_client.GetBufferSize() {
        Ok(s) => s as usize,
        Err(_) => return,
    };

    let render_client: IAudioRenderClient = match audio_client.GetService() {
        Ok(r) => r,
        Err(_) => return,
    };

    let _ = audio_client.Start();

    // EN-062 — tell the renderer the DEVICE rate. It defaulted to 44.1 kHz
    // forever, so on the typical 48 kHz endpoint every filter cutoff and
    // block-dt was ~9% off (and, pre-resampler, every sound played sharp).
    if let Some(r) = renderer.as_mut() {
        r.set_sample_rate(sample_rate as f32);
    }

    // Temporary buffer for mixing (always stereo f32 from our mixer)
    let mut mix_buf = vec![0.0f32; buffer_size * 2];

    while AUDIO_RUNNING.load(Ordering::SeqCst) {
        let padding = audio_client.GetCurrentPadding().unwrap_or(0) as usize;
        let available = buffer_size - padding;
        if available == 0 {
            std::thread::sleep(std::time::Duration::from_millis(2));
            continue;
        }

        let buffer_ptr = match render_client.GetBuffer(available as u32) {
            Ok(p) => p,
            Err(_) => {
                std::thread::sleep(std::time::Duration::from_millis(2));
                continue;
            }
        };

        // Mix audio
        let mix_samples = available * 2; // stereo
        for i in 0..mix_samples {
            mix_buf[i] = 0.0;
        }
        // Renderer is moved into this thread at spawn — no shared
        // engine state is touched from here (see audio/mod.rs contract).
        if let Some(r) = renderer.as_mut() {
            r.mix(&mut mix_buf[..mix_samples]);
        }

        // Write to WASAPI buffer (format is typically f32 or i16, assume float since we requested shared mode)
        let bits = mix_format.wBitsPerSample;
        let out_channels = channels;
        if bits == 32 {
            let out =
                std::slice::from_raw_parts_mut(buffer_ptr as *mut f32, available * out_channels);
            for i in 0..available {
                let l = mix_buf[i * 2];
                let r = if i * 2 + 1 < mix_samples {
                    mix_buf[i * 2 + 1]
                } else {
                    l
                };
                if out_channels >= 2 {
                    out[i * out_channels] = l;
                    out[i * out_channels + 1] = r;
                    for c in 2..out_channels {
                        out[i * out_channels + c] = 0.0;
                    }
                } else {
                    out[i] = (l + r) * 0.5;
                }
            }
        } else if bits == 16 {
            let out =
                std::slice::from_raw_parts_mut(buffer_ptr as *mut i16, available * out_channels);
            for i in 0..available {
                let l = mix_buf[i * 2];
                let r = if i * 2 + 1 < mix_samples {
                    mix_buf[i * 2 + 1]
                } else {
                    l
                };
                if out_channels >= 2 {
                    out[i * out_channels] = (l * 32767.0) as i16;
                    out[i * out_channels + 1] = (r * 32767.0) as i16;
                    for c in 2..out_channels {
                        out[i * out_channels + c] = 0;
                    }
                } else {
                    out[i] = ((l + r) * 0.5 * 32767.0) as i16;
                }
            }
        }

        let _ = render_client.ReleaseBuffer(available as u32, 0);
        std::thread::sleep(std::time::Duration::from_millis(2));
    }

    let _ = audio_client.Stop();
    CoUninitialize();
}

// --- Texture FFI ---

// --- Camera FFI ---

// --- 3D Drawing FFI ---

// --- Model FFI ---

// ============================================================
// Phase 1c — material system FFI
// ============================================================

// --- Music FFI ---

// --- Gamepad FFI ---

// --- Skeletal Animation Debug ---

// --- Lighting ---

// --- Utility FFI ---

#[no_mangle]
pub extern "C" fn bloom_toggle_fullscreen() {
    #[cfg(windows)]
    win32::toggle_fullscreen();
}
#[no_mangle]
pub extern "C" fn bloom_set_window_title(title_ptr: *const u8) {
    // Real since 2026-07-17 — the stub read the string and discarded it.
    use windows::core::PCWSTR;
    use windows::Win32::UI::WindowsAndMessaging::SetWindowTextW;
    let title = str_from_header(title_ptr);
    if let Some(hwnd) = win32::main_hwnd() {
        let wide: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
        unsafe {
            let _ = SetWindowTextW(hwnd, PCWSTR(wide.as_ptr()));
        }
    }
}
#[no_mangle]
pub extern "C" fn bloom_set_window_icon(path_ptr: *const u8) {
    let _ = str_from_header(path_ptr);
}

#[no_mangle]
pub extern "C" fn bloom_disable_cursor() {
    engine().input.cursor_disabled = true;
    // Hide the OS cursor (ShowCursor keeps a counter; loop until it's hidden).
    unsafe { while windows::Win32::UI::WindowsAndMessaging::ShowCursor(false) >= 0 {} }
}

#[no_mangle]
pub extern "C" fn bloom_enable_cursor() {
    engine().input.cursor_disabled = false;
    unsafe { while windows::Win32::UI::WindowsAndMessaging::ShowCursor(true) < 0 {} }
}

// E4: Clipboard — real Win32 implementation (was a stub until 2026-07-17,
// so paste in the editor's text fields silently never worked on Windows).
#[no_mangle]
pub extern "C" fn bloom_set_clipboard_text(text_ptr: *const u8) {
    use windows::Win32::Foundation::{HANDLE, HWND};
    use windows::Win32::System::DataExchange::{
        CloseClipboard, EmptyClipboard, OpenClipboard, SetClipboardData,
    };
    use windows::Win32::System::Memory::{GlobalAlloc, GlobalLock, GlobalUnlock, GMEM_MOVEABLE};
    use windows::Win32::System::Ole::CF_UNICODETEXT;

    let text = str_from_header(text_ptr);
    unsafe {
        let owner = win32::main_hwnd().unwrap_or(HWND(std::ptr::null_mut()));
        if OpenClipboard(owner).is_err() {
            return;
        }
        let _ = EmptyClipboard();
        let wide: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
        if let Ok(hmem) = GlobalAlloc(GMEM_MOVEABLE, wide.len() * 2) {
            let dst = GlobalLock(hmem) as *mut u16;
            if !dst.is_null() {
                std::ptr::copy_nonoverlapping(wide.as_ptr(), dst, wide.len());
                let _ = GlobalUnlock(hmem);
                // The system owns the memory on success; on failure we leak a
                // small block rather than double-free.
                let _ = SetClipboardData(CF_UNICODETEXT.0 as u32, HANDLE(hmem.0));
            }
        }
        let _ = CloseClipboard();
    }
}

#[no_mangle]
pub extern "C" fn bloom_get_clipboard_text() -> *const u8 {
    use windows::Win32::Foundation::{HGLOBAL, HWND};
    use windows::Win32::System::DataExchange::{CloseClipboard, GetClipboardData, OpenClipboard};
    use windows::Win32::System::Memory::{GlobalLock, GlobalUnlock};
    use windows::Win32::System::Ole::CF_UNICODETEXT;

    unsafe {
        let owner = win32::main_hwnd().unwrap_or(HWND(std::ptr::null_mut()));
        if OpenClipboard(owner).is_err() {
            return alloc_perry_string("");
        }
        let mut out = String::new();
        if let Ok(handle) = GetClipboardData(CF_UNICODETEXT.0 as u32) {
            let hglobal = HGLOBAL(handle.0);
            let ptr = GlobalLock(hglobal) as *const u16;
            if !ptr.is_null() {
                let mut len = 0usize;
                while *ptr.add(len) != 0 {
                    len += 1;
                }
                out = String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len));
                let _ = GlobalUnlock(hglobal);
            }
        }
        let _ = CloseClipboard();
        alloc_perry_string(&out)
    }
}

// E5b: File dialogs — real Win32 implementation (stubs until 2026-07-17: the
// editor's Open/Save buttons silently did nothing on Windows). The filter
// argument is a simple pattern like "*.world.json"; empty means all files.
// OFN_NOCHANGEDIR is load-bearing: the common dialogs change the process CWD
// by default, which would break every relative asset path afterward.
#[cfg(windows)]
fn run_file_dialog(filter: &str, title: &str, save: bool, default_name: &str) -> String {
    use windows::core::{PCWSTR, PWSTR};
    use windows::Win32::UI::Controls::Dialogs::{
        GetOpenFileNameW, GetSaveFileNameW, OFN_FILEMUSTEXIST, OFN_NOCHANGEDIR,
        OFN_OVERWRITEPROMPT, OFN_PATHMUSTEXIST, OPENFILENAMEW,
    };

    // Filter block: "Matching files\0<pattern>\0All files\0*.*\0\0".
    let pattern = if filter.is_empty() { "*.*" } else { filter };
    let mut filter_w: Vec<u16> = Vec::new();
    filter_w.extend("Matching files".encode_utf16());
    filter_w.push(0);
    filter_w.extend(pattern.encode_utf16());
    filter_w.push(0);
    filter_w.extend("All files".encode_utf16());
    filter_w.push(0);
    filter_w.extend("*.*".encode_utf16());
    filter_w.push(0);
    filter_w.push(0);

    let title_w: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();

    let mut file_buf = [0u16; 4096];
    if save && !default_name.is_empty() {
        for (i, c) in default_name.encode_utf16().take(4000).enumerate() {
            file_buf[i] = c;
        }
    }

    let mut ofn = OPENFILENAMEW::default();
    ofn.lStructSize = std::mem::size_of::<OPENFILENAMEW>() as u32;
    ofn.hwndOwner = win32::main_hwnd().unwrap_or_default();
    ofn.lpstrFilter = PCWSTR(filter_w.as_ptr());
    ofn.lpstrFile = PWSTR(file_buf.as_mut_ptr());
    ofn.nMaxFile = file_buf.len() as u32;
    if !title.is_empty() {
        ofn.lpstrTitle = PCWSTR(title_w.as_ptr());
    }
    ofn.Flags = if save {
        OFN_OVERWRITEPROMPT | OFN_NOCHANGEDIR
    } else {
        OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR
    };

    let ok = unsafe {
        if save {
            GetSaveFileNameW(&mut ofn)
        } else {
            GetOpenFileNameW(&mut ofn)
        }
    };
    if !ok.as_bool() {
        return String::new();
    }
    let len = file_buf.iter().position(|&c| c == 0).unwrap_or(0);
    String::from_utf16_lossy(&file_buf[..len])
}

#[no_mangle]
pub extern "C" fn bloom_open_file_dialog(filter_ptr: *const u8, title_ptr: *const u8) -> *const u8 {
    let filter = str_from_header(filter_ptr);
    let title = str_from_header(title_ptr);
    let path = run_file_dialog(&filter, &title, false, "");
    alloc_perry_string(&path)
}

#[no_mangle]
pub extern "C" fn bloom_save_file_dialog(
    default_name_ptr: *const u8,
    title_ptr: *const u8,
) -> *const u8 {
    let default_name = str_from_header(default_name_ptr);
    let title = str_from_header(title_ptr);
    let path = run_file_dialog("", &title, true, &default_name);
    alloc_perry_string(&path)
}
#[no_mangle]
pub extern "C" fn bloom_get_platform() -> f64 {
    3.0
}

/// Relaunch the running program with the arguments it was started with.
/// Returns 0 when this platform cannot (the caller should tell the player to
/// reopen the app); where it can, it does not return. See `restartApp()`.
#[no_mangle]
pub extern "C" fn bloom_restart_app() -> f64 {
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(_) => return 0.0,
    };
    // Windows has no exec(): start the successor, then leave.
    match std::process::Command::new(exe).args(std::env::args_os().skip(1)).spawn() {
        Ok(_) => std::process::exit(0),
        Err(_) => 0.0,
    }
}

/// Preferred OS language packed as `c0*256+c1` (ISO-639 primary subtag), from
/// `GetUserDefaultLocaleName` (e.g. "en-US" -> "en"). Falls back to "en".
#[no_mangle]
pub extern "C" fn bloom_get_language() -> f64 {
    use windows::Win32::Globalization::GetUserDefaultLocaleName;
    let mut buf = [0u16; 85]; // LOCALE_NAME_MAX_LENGTH
    let n = unsafe { GetUserDefaultLocaleName(&mut buf) };
    if n >= 2 {
        let lc = |c: u16| -> u8 {
            let b = c as u8;
            if b.is_ascii_uppercase() {
                b + 32
            } else {
                b
            }
        };
        let (c0, c1) = (lc(buf[0]), lc(buf[1]));
        if c0.is_ascii_alphabetic() && c1.is_ascii_alphabetic() {
            return (c0 as f64) * 256.0 + (c1 as f64);
        }
    }
    25966.0
}

// ============================================================
// Thread-safe staging (for async asset loading via Perry threads)
// ============================================================

fn pollster_block_on<F: std::future::Future>(future: F) -> F::Output {
    use std::pin::Pin;
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};
    struct NoopWaker;
    impl Wake for NoopWaker {
        fn wake(self: Arc<Self>) {}
    }
    let waker = Waker::from(Arc::new(NoopWaker));
    let mut cx = Context::from_waker(&waker);
    let mut future = unsafe { Pin::new_unchecked(Box::new(future)) };
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(result) => return result,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

// Q6: Multi-hit picking
// ============================================================

// ============================================================
// Render quality toggles (individual + preset) — ticket 011
// Mirror of the macOS FFI surface added in commit 95da6af; previously
// macOS-only, now exposed on every native platform so non-macOS builds
// don't fail at runtime (missing symbol) when the TS API invokes them.
// ============================================================

// ============================================================
// Render scale / upscale / DRS / post-FX / screenshots / impulse
// Ports of the macOS / Linux FFI surface so the bloom/core TS layer
// links cleanly on Windows. EngineState in bloom-shared already
// exposes the underlying renderer methods, so these wrappers are
// platform-agnostic.
// ============================================================

// ============================================================
// Profiler — CPU phase timings (always available) + GPU timestamps
// (when the adapter supports TIMESTAMP_QUERY). Disabled by default.
// ============================================================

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
