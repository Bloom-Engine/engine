//! PlayStation pads on Windows, read over HID (XInput only speaks to Xbox
//! pads). A background thread looks for DualShock 4 / DualSense devices every
//! couple of seconds; each one found gets a reader thread that parses its
//! input reports (`bloom_shared::hid_pads`) into the latest `PadFrame`. The
//! game thread's poll takes those frames, hands out pad numbers and writes
//! rumble reports.

use bloom_shared::hid_pads::{model_for, parse_report, rumble_report, HidPadModel};
use bloom_shared::input::PadFrame;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use windows::core::PCWSTR;
use windows::Win32::Devices::DeviceAndDriverInstallation::*;
use windows::Win32::Devices::HumanInterfaceDevice::*;
use windows::Win32::Foundation::{CloseHandle, GENERIC_READ, GENERIC_WRITE, HANDLE};
use windows::Win32::Storage::FileSystem::*;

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
    /// A second handle for output reports, so writes never queue behind the
    /// reader's blocking ReadFile (synchronous I/O on one handle is serial).
    writer: isize,
    pub last_rumble: (u8, u8),
    seq: u8,
}

impl HidPad {
    /// Set the motors (0..255 each); errors (pad asleep, unplugged) are ignored:
    /// the reader notices a pad that is really gone.
    pub fn write_rumble(&mut self, low: u8, high: u8) {
        let report = rumble_report(self.model, self.bluetooth, self.seq, low, high);
        self.seq = self.seq.wrapping_add(1);
        unsafe {
            let _ = WriteFile(HANDLE(self.writer as *mut _), Some(&report), None, None);
        }
        self.last_rumble = (low, high);
    }

    /// Close the output handle; the pad is being dropped from the list.
    pub fn close(&mut self) {
        if self.writer != 0 {
            unsafe {
                let _ = CloseHandle(HANDLE(self.writer as *mut _));
            }
            self.writer = 0;
        }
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

fn open(path: &[u16], access: u32) -> Option<HANDLE> {
    unsafe {
        CreateFileW(
            PCWSTR(path.as_ptr()),
            access,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            None,
            OPEN_EXISTING,
            FILE_FLAGS_AND_ATTRIBUTES(0),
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
    for path in hid_paths() {
        if PADS.lock().map(|p| p.iter().any(|d| d.path == path)).unwrap_or(true) {
            continue;
        }
        // Ask for no access first: that is enough to read the ids, and it
        // works on keyboards and mice, which refuse read/write opens.
        let Some(probe) = open(&path, 0) else { continue };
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
        let Some(model) = model_for(attrs.VendorID, attrs.ProductID) else { continue };

        let Some(reader) = open(&path, GENERIC_READ.0 | GENERIC_WRITE.0) else { continue };
        let mut caps = HIDP_CAPS::default();
        unsafe {
            let mut pre = PHIDP_PREPARSED_DATA::default();
            if HidD_GetPreparsedData(reader, &mut pre).as_bool() {
                let _ = HidP_GetCaps(pre, &mut caps);
                let _ = HidD_FreePreparsedData(pre);
            }
        }
        let in_len = caps.InputReportByteLength as usize;
        let Some(writer) = open(&path, GENERIC_READ.0 | GENERIC_WRITE.0) else {
            unsafe {
                let _ = CloseHandle(reader);
            }
            continue;
        };
        // USB pads report 64 bytes; over Bluetooth the reports are longer.
        let bluetooth = in_len != 64;
        let id = *next_id;
        *next_id += 1;
        if let Ok(mut pads) = PADS.lock() {
            pads.push(HidPad {
                id,
                path,
                model,
                bluetooth,
                frame: None,
                alive: true,
                writer: writer.0 as isize,
                last_rumble: (0, 0),
                seq: 0,
            });
        }
        let reader = reader.0 as isize;
        let _ = std::thread::Builder::new()
            .name("bloom-hid-pad".into())
            .spawn(move || read_loop(id, reader, in_len.max(64), model, bluetooth));
    }
}

fn read_loop(id: u32, reader: isize, len: usize, model: HidPadModel, bluetooth: bool) {
    let handle = HANDLE(reader as *mut _);
    let mut buf = vec![0u8; len];
    loop {
        let mut n = 0u32;
        if unsafe { ReadFile(handle, Some(&mut buf), Some(&mut n), None) }.is_err() {
            break;
        }
        if let Some(frame) = parse_report(model, bluetooth, &buf[..n as usize]) {
            if let Ok(mut pads) = PADS.lock() {
                if let Some(p) = pads.iter_mut().find(|p| p.id == id) {
                    p.frame = Some(frame);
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
