//! Pad 0 from `/dev/input/js0`. The mapping is `bloom_shared::pad_maps`'s;
//! this only opens the device, asks the kernel what its numbers mean and
//! reads the events.

use bloom_shared::input::InputState;
use bloom_shared::pad_maps::LinuxPad;

/// A `js_event` of linux/joystick.h.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct JsEvent {
    #[allow(dead_code)]
    time: u32,
    value: i16,
    event_type: u8,
    number: u8,
}

// linux/joystick.h: _IOR('j', nr, size).
const JSIOCGAXES: u32 = 0x8001_6a11;
const JSIOCGBUTTONS: u32 = 0x8001_6a12;
/// 128 bytes.
const JSIOCGNAME: u32 = 0x8080_6a13;
/// `u8[ABS_CNT]`.
const JSIOCGAXMAP: u32 = 0x8040_6a32;
/// `u16[KEY_MAX - BTN_MISC + 1]`.
const JSIOCGBTNMAP: u32 = 0x8400_6a34;

struct Device {
    fd: libc::c_int,
    pad: LinuxPad,
}

static mut DEVICE: Option<Device> = None;

fn open() -> Option<Device> {
    let mut name = [0u8; 128];
    let mut buttons = 0u8;
    let mut axes = 0u8;
    let mut button_codes = [0u16; 512];
    let mut axis_codes = [0u8; 64];
    let fd = unsafe {
        let fd = libc::open(
            c"/dev/input/js0".as_ptr(),
            libc::O_RDONLY | libc::O_NONBLOCK | libc::O_CLOEXEC,
        );
        if fd < 0 {
            return None;
        }
        libc::ioctl(fd, JSIOCGNAME as _, name.as_mut_ptr());
        let ok = libc::ioctl(fd, JSIOCGBUTTONS as _, &mut buttons as *mut u8) >= 0
            && libc::ioctl(fd, JSIOCGAXES as _, &mut axes as *mut u8) >= 0
            && libc::ioctl(fd, JSIOCGBTNMAP as _, button_codes.as_mut_ptr()) >= 0
            && libc::ioctl(fd, JSIOCGAXMAP as _, axis_codes.as_mut_ptr()) >= 0;
        if !ok {
            libc::close(fd);
            return None;
        }
        fd
    };
    let end = name.iter().position(|b| *b == 0).unwrap_or(name.len());
    let name = String::from_utf8_lossy(&name[..end]);
    let driver = std::fs::read_link("/sys/class/input/js0/device/device/driver")
        .ok()
        .and_then(|p| Some(p.file_name()?.to_string_lossy().into_owned()))
        .unwrap_or_default();
    Some(Device {
        fd,
        pad: LinuxPad::new(
            &name,
            &driver,
            &button_codes[..(buttons as usize).min(512)],
            &axis_codes[..(axes as usize).min(64)],
        ),
    })
}

/// Call once a frame, before `begin_frame`.
pub fn poll(input: &mut InputState) {
    #[allow(static_mut_refs)]
    let device = unsafe { &mut DEVICE };
    if device.is_none() {
        *device = open();
    }
    let Some(d) = device.as_mut() else {
        return; // no pad: injected input stays as it is
    };
    let size = std::mem::size_of::<JsEvent>();
    let gone = loop {
        let mut event = JsEvent::default();
        let n = unsafe { libc::read(d.fd, &mut event as *mut JsEvent as *mut libc::c_void, size) };
        if n == size as isize {
            d.pad.event(event.event_type, event.number, event.value);
            // Preserve a button tap spanning two reads in this poll.
            input.set_pad(0, Some(&d.pad.frame()));
            continue;
        }
        break n < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ENODEV);
    };
    if gone {
        unsafe { libc::close(d.fd) };
        *device = None;
        input.set_pad(0, None);
        return;
    }
    input.set_pad(0, Some(&d.pad.frame()));
}
