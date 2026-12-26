//! PlayStation pads on Windows, read over HID (XInput only speaks to Xbox
//! pads). A background thread looks for DualShock 4 / DualSense devices every
//! couple of seconds; each one found gets a reader thread that parses its
//! input reports (`bloom_shared::hid_pads`) into the latest `PadFrame`, motion
//! and fingers, and a writer thread for rumble, lights and trigger effects
//! (`bloom_shared::hid_writer`). The game thread's poll takes those frames,
//! hands out pad numbers and says what the pads shall show; it never waits for a pad.

use bloom_shared::hid_pads::{
    calibration_request, features, model_for, parse_extras, parse_report, Calibration, HidPadModel,
};
use bloom_shared::hid_writer::HidWriter;
use bloom_shared::input::PadFrame;
use bloom_shared::pad_extras::{ExtrasFrame, MotionMean, PadOutputs, PadTouch, PAD_FINGERS};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use windows::core::PCWSTR;
use windows::Win32::Devices::DeviceAndDriverInstallation::*;
use windows::Win32::Devices::HumanInterfaceDevice::*;
use windows::Win32::Foundation::{
    CloseHandle, ERROR_IO_PENDING, GENERIC_READ, GENERIC_WRITE, HANDLE, WAIT_OBJECT_0,
};
use windows::Win32::Storage::FileSystem::*;
use windows::Win32::System::Threading::{CreateEventW, GetCurrentProcessId, WaitForSingleObject};
use windows::Win32::System::IO::{CancelIoEx, GetOverlappedResult, OVERLAPPED};
use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

/// How long the end of the game waits for one pad's effects to end.
const REST_LIMIT: Duration = Duration::from_millis(200);

pub struct HidPad {
    /// Stable for the pad's connection; the poll's PadSlots key.
    pub id: u32,
    path: Vec<u16>,
    pub model: HidPadModel,
    pub bluetooth: bool,
    /// Latest parsed state; None until the first report arrives.
    pub frame: Option<PadFrame>,
    /// False once the reader thread has seen the device go away.
    pub alive: bool,
    /// The motion reports since the last frame.
    motion: MotionMean,
    touches: [PadTouch; PAD_FINGERS],
    writer: Arc<HidWriter>,
}

impl HidPad {
    /// What the pad has beyond sticks and buttons, `dt` seconds after the last frame. The sensors say
    /// nothing while another program is in front.
    pub fn extras(&mut self, dt: f32, in_front: bool) -> ExtrasFrame {
        let motion = self.motion.take(dt);
        ExtrasFrame {
            features: features(self.model),
            motion: motion.filter(|_| in_front),
            touches: if in_front { self.touches } else { Default::default() },
        }
    }

    /// The motors (0..255 each) and the game's other requests. The writer's thread does the rest.
    pub fn show(&self, low: u8, high: u8, asked: &PadOutputs) {
        self.writer.set(low, high, asked);
    }

    /// The pad is being dropped from the list: its writer ends and closes its handle.
    pub fn close(&self) {
        self.writer.end();
    }
}

/// Whether a window of this process is in front (also the host's, when embedded).
pub fn in_front() -> bool {
    let mut process = 0u32;
    unsafe {
        GetWindowThreadProcessId(GetForegroundWindow(), Some(&mut process));
        process == GetCurrentProcessId()
    }
}

/// The game is ending: end the effects of every pad, and wait (briefly) until that is written. A pad
/// keeps its last report and would rumble on until it is switched off.
pub fn rest_all() {
    let writers: Vec<_> = match PADS.lock() {
        Ok(pads) => pads.iter().map(|p| p.writer.clone()).collect(),
        Err(_) => return,
    };
    for writer in writers {
        writer.rest(REST_LIMIT);
    }
}

pub static PADS: Mutex<Vec<HidPad>> = Mutex::new(Vec::new());
static STARTED: AtomicBool = AtomicBool::new(false);

/// Start looking for pads (once; later calls do nothing).
pub fn start() {
    if STARTED.swap(true, Ordering::SeqCst) {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("bloom-hid-pads".into())
        .spawn(|| {
            let mut next_id = 1u32;
            loop {
                scan(&mut next_id);
                std::thread::sleep(std::time::Duration::from_millis(2000));
            }
        });
}

fn open(path: &[u16], access: u32, flags: FILE_FLAGS_AND_ATTRIBUTES) -> Option<HANDLE> {
    unsafe {
        CreateFileW(
            PCWSTR(path.as_ptr()),
            access,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            None,
            OPEN_EXISTING,
            flags,
            None,
        )
        .ok()
    }
}

/// Every present HID device interface path, NUL-terminated.
fn hid_paths() -> Vec<Vec<u16>> {
    let mut out = Vec::new();
    unsafe {
        let guid = HidD_GetHidGuid();
        let Ok(set) = SetupDiGetClassDevsW(
            Some(&guid),
            PCWSTR::null(),
            None,
            DIGCF_PRESENT | DIGCF_DEVICEINTERFACE,
        ) else {
            return out;
        };
        let mut index = 0u32;
        loop {
            let mut iface = SP_DEVICE_INTERFACE_DATA {
                cbSize: std::mem::size_of::<SP_DEVICE_INTERFACE_DATA>() as u32,
                ..Default::default()
            };
            if SetupDiEnumDeviceInterfaces(set, None, &guid, index, &mut iface).is_err() {
                break;
            }
            index += 1;
            let mut needed = 0u32;
            let _ = SetupDiGetDeviceInterfaceDetailW(set, &iface, None, 0, Some(&mut needed), None);
            if needed < 8 {
                continue;
            }
            // u64 storage keeps the struct's alignment.
            let mut buf = vec![0u64; (needed as usize + 7) / 8];
            let detail = buf.as_mut_ptr() as *mut SP_DEVICE_INTERFACE_DETAIL_DATA_W;
            (*detail).cbSize = std::mem::size_of::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>() as u32;
            if SetupDiGetDeviceInterfaceDetailW(set, &iface, Some(detail), needed, None, None).is_err() {
                continue;
            }
            let start = std::ptr::addr_of!((*detail).DevicePath) as *const u16;
            let max = (needed as usize - 4) / 2;
            let mut path: Vec<u16> = (0..max).map(|i| *start.add(i)).take_while(|&c| c != 0).collect();
            path.push(0);
            out.push(path);
        }
        let _ = SetupDiDestroyDeviceInfoList(set);
    }
    out
}

fn scan(next_id: &mut u32) {
    let paths = hid_paths();
    crate::hid_pads_generic::present(&paths);
    for path in paths {
        if crate::hid_pads_generic::seen(&path) {
            continue;
        }
        if PADS.lock().map(|p| p.iter().any(|d| d.path == path)).unwrap_or(true) {
            continue;
        }
        // Ask for no access first: that is enough to read the ids, and it
        // works on keyboards and mice, which refuse read/write opens.
        let Some(probe) = open(&path, 0, FILE_FLAGS_AND_ATTRIBUTES(0)) else { continue };
        let mut attrs = HIDD_ATTRIBUTES {
            Size: std::mem::size_of::<HIDD_ATTRIBUTES>() as u32,
            ..Default::default()
        };
        let ok = unsafe { HidD_GetAttributes(probe, &mut attrs).as_bool() };
        unsafe {
            let _ = CloseHandle(probe);
        }
        if !ok {
            continue;
        }
        let Some(model) = model_for(attrs.VendorID, attrs.ProductID) else {
            crate::hid_pads_generic::offer(path, &attrs, *next_id);
            *next_id += 1;
            continue;
        };

        let access = GENERIC_READ.0 | GENERIC_WRITE.0;
        let Some(reader) = open(&path, access, FILE_FLAGS_AND_ATTRIBUTES(0)) else { continue };
        let mut caps = HIDP_CAPS::default();
        unsafe {
            let mut pre = PHIDP_PREPARSED_DATA::default();
            if HidD_GetPreparsedData(reader, &mut pre).as_bool() {
                let _ = HidP_GetCaps(pre, &mut caps);
                let _ = HidD_FreePreparsedData(pre);
            }
        }
        let in_len = caps.InputReportByteLength as usize;
        // A second handle for output reports: calls on a synchronous one wait for each other, and the
        // reader's ReadFile is nearly always waiting.
        let Some(output) = open(&path, access, FILE_FLAG_OVERLAPPED) else {
            unsafe {
                let _ = CloseHandle(reader);
            }
            continue;
        };
        // USB pads report 64 bytes; over Bluetooth the reports are longer.
        let bluetooth = in_len != 64;
        let id = *next_id;
        *next_id += 1;
        let writer = Arc::new(HidWriter::default());
        if let Ok(mut pads) = PADS.lock() {
            pads.push(HidPad {
                id,
                path,
                model,
                bluetooth,
                frame: None,
                alive: true,
                motion: MotionMean::default(),
                touches: Default::default(),
                writer: writer.clone(),
            });
        }
        let (output, out_len) = (output.0 as isize, caps.OutputReportByteLength as usize);
        let _ = std::thread::Builder::new()
            .name("bloom-hid-pad-out".into())
            .spawn(move || {
                let handle = HANDLE(output as *mut _);
                writer.write_all_until_end(model, bluetooth, |report| write_report(handle, report, out_len));
                unsafe {
                    let _ = CloseHandle(handle);
                }
            });
        let reader = reader.0 as isize;
        let feature_len = caps.FeatureReportByteLength as usize;
        let _ = std::thread::Builder::new()
            .name("bloom-hid-pad".into())
            .spawn(move || read_loop(id, reader, (in_len.max(64), feature_len), model, bluetooth));
    }
}

/// Write one output report. `length`: the device's longest one, which Windows wants every write to
/// have; the rest of it is 0. Errors (pad asleep, unplugged) are ignored: the reader notices a pad that is gone.
fn write_report(handle: HANDLE, report: &[u8], length: usize) {
    let mut bytes = report.to_vec();
    bytes.resize(length.max(report.len()), 0);
    unsafe {
        let Ok(event) = CreateEventW(None, true, false, PCWSTR::null()) else { return };
        let mut io = OVERLAPPED { hEvent: event, ..Default::default() };
        let started = WriteFile(handle, Some(&bytes), None, Some(&mut io));
        if started.is_err_and(|e| e.code() == ERROR_IO_PENDING.to_hresult()) {
            if WaitForSingleObject(event, 1000) != WAIT_OBJECT_0 {
                let _ = CancelIoEx(handle, Some(&io));
            }
            // Until this returns, the system may still use `bytes` and `io`.
            let mut written = 0u32;
            let _ = GetOverlappedResult(handle, &io, &mut written, true);
        }
        let _ = CloseHandle(event);
    }
}

/// The sensors' calibration, the nominal scale if the pad doesn't say. Over Bluetooth, reading it
/// also makes the pad send motion and touch at all. `length`: the device's longest feature report.
fn calibration(handle: HANDLE, length: usize, model: HidPadModel, bluetooth: bool) -> Calibration {
    let (report_id, least) = calibration_request(model, bluetooth);
    let mut report = vec![0u8; length.max(least)];
    report[0] = report_id;
    let read = unsafe { HidD_GetFeature(handle, report.as_mut_ptr() as *mut _, report.len() as u32).as_bool() };
    if read {
        Calibration::parse(model, bluetooth, &report)
    } else {
        Calibration::default()
    }
}

/// `lengths`: of the device's longest input report and its longest feature report.
fn read_loop(id: u32, reader: isize, lengths: (usize, usize), model: HidPadModel, bluetooth: bool) {
    let handle = HANDLE(reader as *mut _);
    let calibration = calibration(handle, lengths.1, model, bluetooth);
    let mut buf = vec![0u8; lengths.0];
    loop {
        let mut n = 0u32;
        if unsafe { ReadFile(handle, Some(&mut buf), Some(&mut n), None) }.is_err() {
            break;
        }
        let report = &buf[..n as usize];
        let Some(frame) = parse_report(model, bluetooth, report) else { continue };
        let extras = parse_extras(model, bluetooth, &calibration, report);
        if let Ok(mut pads) = PADS.lock() {
            if let Some(p) = pads.iter_mut().find(|p| p.id == id) {
                p.frame = Some(frame);
                if let Some(extras) = extras {
                    p.motion.push(extras.motion);
                    p.touches = extras.touches;
                }
            }
        }
    }
    unsafe {
        let _ = CloseHandle(handle);
    }
    if let Ok(mut pads) = PADS.lock() {
        if let Some(p) = pads.iter_mut().find(|p| p.id == id) {
            p.alive = false;
        }
    }
}
