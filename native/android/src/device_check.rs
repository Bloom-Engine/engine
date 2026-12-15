//! The device check an Activity asks before it starts the game: `nativeDeviceUnsupported` from a
//! game's own shell, `perry_device_unsupported_reason` from Perry's own Activity (bloom-shared
//! `device_verdict`). On a refusal it gets a short text to show and the game never
//! starts. That is a clean stop with one sentence in logcat (tag `BloomEngine`) where the panic in
//! `bloom_init_window` would be. A reference screen for the shell is
//! `docs/android/BloomDeviceCheck.kt`; docs/android-known-issues.md, section 5, has the contract.

use bloom_shared::device_verdict::{self, vulkan_probe, Verdict};
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;
use std::sync::OnceLock;

/// The verdict of this process, from the first check.
static VERDICT: OnceLock<Verdict> = OnceLock::new();

/// A JNI function from the env's table: 167 NewStringUTF, 169 GetStringUTFChars,
/// 170 ReleaseStringUTFChars (`JNINativeInterface` in jni.h).
unsafe fn jni_slot(env: *mut c_void, index: usize) -> *const c_void {
    let table = *(env as *const *const *const c_void);
    *table.add(index)
}

/// A Java string as Rust text, or `None` for null.
unsafe fn read_string(env: *mut c_void, text: *mut c_void) -> Option<String> {
    if text.is_null() {
        return None;
    }
    type Get = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut u8) -> *const c_char;
    type Release = unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_char);
    let get: Get = std::mem::transmute(jni_slot(env, 169));
    let release: Release = std::mem::transmute(jni_slot(env, 170));
    let chars = get(env, text, std::ptr::null_mut());
    if chars.is_null() {
        return None;
    }
    let owned = CStr::from_ptr(chars).to_string_lossy().into_owned();
    release(env, text, chars);
    Some(owned)
}

/// A new Java string. Only printable ASCII is passed on, since JNI reads modified UTF-8.
unsafe fn new_string(env: *mut c_void, text: &str) -> *mut c_void {
    type New = unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void;
    let new: New = std::mem::transmute(jni_slot(env, 167));
    let ascii: String = text
        .chars()
        .map(|c| if (' '..='~').contains(&c) { c } else { '?' })
        .collect();
    let text = CString::new(ascii).unwrap_or_default();
    new(env, text.as_ptr())
}

fn log_refusal(sentence: &str) {
    if let Ok(line) = CString::new(sentence) {
        unsafe {
            super::__android_log_print(
                6,
                b"BloomEngine\0".as_ptr(),
                b"%s\0".as_ptr(),
                line.as_ptr(),
            );
        }
    }
}

/// The check, once a process: the marker in `files_dir` and the probe.
fn verdict(files_dir: &str, build: &str) -> &'static Verdict {
    VERDICT.get_or_init(|| {
        let verdict = device_verdict::check(Path::new(files_dir), build, vulkan_probe::probe);
        if let Some(sentence) = verdict.sentence() {
            log_refusal(&sentence);
        }
        verdict
    })
}

/// `BloomGameBridge.nativeDeviceUnsupported(filesDir: String, build: String): String?`: null when
/// the game may start, else what the device has, to complete "This device has: …". `filesDir` is
/// the Activity's `filesDir` (the marker lives there); `build` is the app's version code, so an
/// update checks again after a device was refused for crashing in the check.
#[no_mangle]
pub unsafe extern "C" fn Java_com_bloomengine_game_BloomGameBridge_nativeDeviceUnsupported(
    env: *mut c_void,
    _class: *mut c_void,
    files_dir: *mut c_void,
    build: *mut c_void,
) -> *mut c_void {
    let files_dir = read_string(env, files_dir).unwrap_or_default();
    let build = read_string(env, build).unwrap_or_default();
    match verdict(&files_dir, &build).found() {
        None => std::ptr::null_mut(),
        Some(found) => new_string(env, found),
    }
}

/// The text under "<App> can't run on this device" for a refusal that found `found`.
fn reason_text(found: &str) -> String {
    format!("It needs a phone or tablet with Vulkan 1.1 graphics. This device has: {found}.")
}

/// Perry's own Activity asks this before it runs the app (PerryTS/perry#16843, `device_check.rs`
/// in perry-ui-android): NULL to start, else the reason it shows under "<App> can't run on this
/// device". The text lives as long as the process, as that contract asks.
static REASON: OnceLock<Option<CString>> = OnceLock::new();

#[no_mangle]
pub unsafe extern "C" fn perry_device_unsupported_reason(
    files_dir: *const c_char,
    build: *const c_char,
) -> *const c_char {
    let text = |p: *const c_char| match p.is_null() {
        true => String::new(),
        false => CStr::from_ptr(p).to_string_lossy().into_owned(),
    };
    let reason = REASON.get_or_init(|| {
        verdict(&text(files_dir), &text(build))
            .found()
            .map(|found| CString::new(reason_text(found)).unwrap_or_default())
    });
    reason
        .as_ref()
        .map_or(std::ptr::null(), |text| text.as_ptr())
}
