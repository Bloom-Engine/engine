//! The first pad from `/dev/input/js0`, where the pads' evdev nodes may not be read (`pads`). The
//! mapping is `bloom_shared::pad_maps`'s; this only opens the device, asks the kernel what its
//! numbers mean and reads the events. It has neither rumble nor anything else beyond sticks and buttons.

use bloom_shared::input::PadFrame;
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

pub struct JsPad {
    fd: libc::c_int,
    pad: LinuxPad,
}

fn open() -> Option<JsPad> {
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
    Some(JsPad {
        fd,
        pad: LinuxPad::new(
            &name,
            &driver,
            &button_codes[..(buttons as usize).min(512)],
            &axis_codes[..(axes as usize).min(64)],
        ),
    })
}

impl JsPad {
    pub fn open() -> Option<Self> {
        open()
    }

    /// Read what has come. `report` gets the pad after every event, so that a button tap within one frame
    /// is seen, and as it is now. False once the device is gone.
    pub fn read(&mut self, mut report: impl FnMut(&PadFrame)) -> bool {
        let size = std::mem::size_of::<JsEvent>();
        let alive = loop {
            let mut event = JsEvent::default();
            let n = unsafe {
                libc::read(
                    self.fd,
                    &mut event as *mut JsEvent as *mut libc::c_void,
                    size,
                )
            };
            if n != size as isize {
                break n >= 0
                    || std::io::Error::last_os_error().raw_os_error() != Some(libc::ENODEV);
            }
            self.pad.event(event.event_type, event.number, event.value);
            report(&self.pad.frame());
        };
        report(&self.pad.frame());
        alive
    }
}

impl Drop for JsPad {
    fn drop(&mut self) {
        unsafe { libc::close(self.fd) };
    }
}
