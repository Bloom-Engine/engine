//! Every other gamepad on Windows: one that is neither an Xbox pad (XInput) nor a PlayStation pad
//! (`hid_pads`), such as an 8BitDo in its D-input mode. Its report descriptor says which buttons, axes and
//! hats it has; what they mean comes from `bloom_shared::pad_maps_hid`, as on macOS. Sticks, triggers and
//! buttons only: how such a pad rumbles is each maker's own.
//!
//! `hid_pads::scan` offers each HID device here once it knows it is none of its own. A reader thread per pad
//! keeps its state; the game thread's poll takes a frame of it and never waits for a pad.

use bloom_shared::input::PadFrame;
use bloom_shared::pad_maps_hid::{HidElement, HidIdentity, HidPadState};
use std::sync::Mutex;
use windows::core::PCWSTR;
use windows::Win32::Devices::HumanInterfaceDevice::*;
use windows::Win32::Foundation::{CloseHandle, GENERIC_READ, HANDLE};
use windows::Win32::Storage::FileSystem::*;

/// Element n of the descriptor is button, axis or hat n in order of usage on every system, so the lines
/// SDL keeps for macOS name them here too (its Windows lines count DirectInput's axes instead).
const DATABASE: &str = include_str!("../../shared/assets/gamepads/macos_mappings.txt");

const PAGE_DESKTOP: u16 = 0x01;
const USAGE_JOYSTICK: u16 = 0x04;
const USAGE_GAMEPAD: u16 = 0x05;

pub struct GenericPad {
    /// Stable for the pad's connection, and never one of `hid_pads`' ids.
    pub id: u32,
    path: Vec<u16>,
    state: HidPadState,
    /// Whether a report has arrived.
    heard: bool,
    /// False once the reader thread has seen the device go away.
    pub alive: bool,
}

impl GenericPad {
    /// The pad as it is now; None until its first report.
    pub fn frame(&mut self) -> Option<PadFrame> {
        self.heard.then(|| self.state.frame())
    }
}

pub static PADS: Mutex<Vec<GenericPad>> = Mutex::new(Vec::new());
/// Devices looked at and found to be no pad of ours, so that each is opened once.
static OTHERS: Mutex<Vec<Vec<u16>>> = Mutex::new(Vec::new());

/// Whether this device needs no look any more: it is being read, or is no pad.
pub fn seen(path: &[u16]) -> bool {
    let read = PADS.lock().map(|pads| pads.iter().any(|p| p.path == path));
    let other = OTHERS.lock().map(|others| others.iter().any(|p| p == path));
    read.unwrap_or(true) || other.unwrap_or(true)
}

/// The devices plugged in now: one that is gone is looked at again if it comes back.
pub fn present(paths: &[Vec<u16>]) {
    if let Ok(mut others) = OTHERS.lock() {
        others.retain(|p| paths.contains(p));
    }
}

fn not_ours(path: Vec<u16>) {
    if let Ok(mut others) = OTHERS.lock() {
        others.push(path);
    }
}

/// An element and where Windows finds it.
#[derive(Clone, Copy)]
struct Place {
    element: HidElement,
    report: u8,
    collection: u16,
    is_button: bool,
}

/// Every input element of the descriptor. Its cookie is its number in this list.
fn places(data: PHIDP_PREPARSED_DATA, caps: &HIDP_CAPS) -> Vec<Place> {
    let mut out: Vec<Place> = Vec::new();
    let mut add = |page, usages: (u16, u16), min, max, bits, report, collection, is_button| {
        for usage in usages.0..=usages.1.min(usages.0.saturating_add(127)) {
            let cookie = out.len() as u32;
            let element = HidElement { cookie, page, usage, min, max, bits };
            out.push(Place { element, report, collection, is_button });
        }
    };
    unsafe {
        let mut count = caps.NumberInputButtonCaps;
        let mut buttons = vec![HIDP_BUTTON_CAPS::default(); count as usize];
        if count > 0 && HidP_GetButtonCaps(HidP_Input, buttons.as_mut_ptr(), &mut count, data) == HIDP_STATUS_SUCCESS {
            for b in &buttons[..count as usize] {
                // `Range` and `NotRange` lie over each other, the first usage first.
                let first = b.Anonymous.Range.UsageMin;
                let last = if b.IsRange.as_bool() { b.Anonymous.Range.UsageMax } else { first };
                add(b.UsagePage, (first, last), 0, 1, 1, b.ReportID, b.LinkCollection, true);
            }
        }
        let mut count = caps.NumberInputValueCaps;
        let mut values = vec![HIDP_VALUE_CAPS::default(); count as usize];
        if count > 0 && HidP_GetValueCaps(HidP_Input, values.as_mut_ptr(), &mut count, data) == HIDP_STATUS_SUCCESS {
            for v in &values[..count as usize] {
                let first = v.Anonymous.Range.UsageMin;
                let last = if v.IsRange.as_bool() { v.Anonymous.Range.UsageMax } else { first };
                let bits = u32::from(v.BitSize);
                add(v.UsagePage, (first, last), v.LogicalMin, v.LogicalMax, bits, v.ReportID, v.LinkCollection, false);
            }
        }
    }
    out
}

/// Look at a device that is no PlayStation pad: start reading it if it is a gamepad.
pub fn offer(path: Vec<u16>, attrs: &HIDD_ATTRIBUTES, id: u32) {
    // Windows shows an XInput pad as a HID device too, with "IG_" in its path. XInput reads that one.
    let name = String::from_utf16_lossy(&path).to_ascii_lowercase();
    if name.contains("ig_") {
        return not_ours(path);
    }
    let open = |access: u32| unsafe {
        CreateFileW(
            PCWSTR(path.as_ptr()),
            access,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            None,
            OPEN_EXISTING,
            FILE_FLAGS_AND_ATTRIBUTES(0),
            None,
        )
    };
    // No access is enough to learn what it is, and all that a keyboard or mouse grants.
    let Ok(probe) = open(0) else { return };
    let mut data = PHIDP_PREPARSED_DATA::default();
    let mut caps = HIDP_CAPS::default();
    let mut product = [0u16; 128];
    let described = unsafe {
        let described = HidD_GetPreparsedData(probe, &mut data).as_bool()
            && HidP_GetCaps(data, &mut caps) == HIDP_STATUS_SUCCESS;
        let _ = HidD_GetProductString(probe, product.as_mut_ptr() as *mut _, 254);
        let _ = CloseHandle(probe);
        described
    };
    let free = || unsafe {
        if data != PHIDP_PREPARSED_DATA::default() {
            let _ = HidD_FreePreparsedData(data);
        }
    };
    let pad_like = caps.UsagePage == PAGE_DESKTOP && matches!(caps.Usage, USAGE_JOYSTICK | USAGE_GAMEPAD);
    if !described || !pad_like {
        free();
        return not_ours(path);
    }
    let end = product.iter().position(|&c| c == 0).unwrap_or(product.len());
    let who = HidIdentity {
        vendor: attrs.VendorID,
        product: attrs.ProductID,
        version: attrs.VersionNumber,
        name: String::from_utf16_lossy(&product[..end]),
        joystick: caps.Usage == USAGE_JOYSTICK,
    };
    let places = places(data, &caps);
    let elements: Vec<HidElement> = places.iter().map(|p| p.element).collect();
    let Some(state) = HidPadState::new(DATABASE, &who, &elements) else {
        free();
        return not_ours(path);
    };
    // Another program may hold it for itself: then the next scan asks again.
    let Ok(reader) = open(GENERIC_READ.0) else { return free() };
    eprintln!(
        "bloom: gamepad '{}' ({:04x}:{:04x}) over HID, {} layout",
        who.name,
        who.vendor,
        who.product,
        if state.known() { "its own" } else { "the common" }
    );
    if let Ok(mut pads) = PADS.lock() {
        pads.push(GenericPad { id, path, state, heard: false, alive: true });
    }
    let (reader, length) = (reader.0 as isize, caps.InputReportByteLength as usize);
    let _ = std::thread::Builder::new()
        .name("bloom-hid-pad-any".into())
        .spawn(move || read_loop(id, reader, length, data, places));
}

/// The values a report holds, by cookie.
fn read_report(data: PHIDP_PREPARSED_DATA, places: &[Place], numbered: bool, report: &mut [u8], out: &mut Vec<(u32, i32)>) {
    out.clear();
    let which = report[0];
    // The held buttons of one page and collection at a time, as Windows lists them.
    let mut held = [0u16; 128];
    let mut listed: Option<(u16, u16, usize)> = None;
    for place in places.iter().filter(|p| !numbered || p.report == which) {
        let HidElement { cookie, page, usage, min, bits, .. } = place.element;
        if place.is_button {
            let count = match listed {
                Some((p, c, count)) if (p, c) == (page, place.collection) => count,
                _ => {
                    let mut count = held.len() as u32;
                    let status = unsafe {
                        HidP_GetUsages(HidP_Input, page, place.collection, held.as_mut_ptr(), &mut count, data, report)
                    };
                    let count = if status == HIDP_STATUS_SUCCESS { count as usize } else { 0 };
                    listed = Some((page, place.collection, count));
                    count
                }
            };
            out.push((cookie, i32::from(held[..count].contains(&usage))));
            continue;
        }
        let mut value = 0u32;
        let status =
            unsafe { HidP_GetUsageValue(HidP_Input, page, place.collection, usage, &mut value, data, report) };
        if status == HIDP_STATUS_SUCCESS {
            // A value with a sign comes without it carried on.
            let shift = 32u32.saturating_sub(bits).min(31);
            let value = if min < 0 { ((value << shift) as i32) >> shift } else { value as i32 };
            out.push((cookie, value));
        }
    }
}

fn read_loop(id: u32, reader: isize, length: usize, data: PHIDP_PREPARSED_DATA, places: Vec<Place>) {
    let handle = HANDLE(reader as *mut _);
    let numbered = places.iter().any(|p| p.report != 0);
    let mut buf = vec![0u8; length.max(1)];
    let mut values = Vec::with_capacity(places.len());
    loop {
        let mut n = 0u32;
        if unsafe { ReadFile(handle, Some(&mut buf), Some(&mut n), None) }.is_err() {
            break;
        }
        if n == 0 {
            continue;
        }
        read_report(data, &places, numbered, &mut buf, &mut values);
        if let Ok(mut pads) = PADS.lock() {
            if let Some(p) = pads.iter_mut().find(|p| p.id == id) {
                for &(cookie, value) in &values {
                    p.state.value(cookie, value);
                }
                p.heard |= !values.is_empty();
            }
        }
    }
    unsafe {
        let _ = CloseHandle(handle);
        let _ = HidD_FreePreparsedData(data);
    }
    if let Ok(mut pads) = PADS.lock() {
        if let Some(p) = pads.iter_mut().find(|p| p.id == id) {
            p.alive = false;
        }
    }
}
