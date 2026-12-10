//! The open questions of a Metal backend, answered by running them.
//!
//!   pass              the engine's RCAS pass drawn natively inside a wgpu frame, against the wgpu pass
//!   cost              instructions to record and submit, wgpu against native
//!   shaders <dir>     every .wgsl file in <dir> to MSL with argument buffers, compiled by Metal
//!   tier              argument buffers against direct bindings, without wgpu; what the app for a
//!                     device runs (device.py), with the .wgsl files beside the executable

#![cfg(target_vendor = "apple")]
#[cfg(target_os = "macos")]
mod cost;
#[cfg_attr(target_os = "ios", allow(dead_code))]
mod pass;
mod shader;
mod shaders;
mod tier;

/// An app that never starts its loop is stopped after about 20 seconds.
#[cfg(target_os = "ios")]
fn main() {
    use objc2::{class, msg_send, runtime::AnyObject};
    #[link(name = "UIKit", kind = "framework")]
    extern "C" {
        fn UIApplicationMain(
            argc: i32,
            argv: *const *const std::ffi::c_char,
            principal: *const AnyObject,
            delegate: *const AnyObject,
        ) -> i32;
    }
    extern "C" {
        static _dispatch_main_q: std::ffi::c_void;
        fn dispatch_async_f(
            queue: *const std::ffi::c_void,
            context: *mut std::ffi::c_void,
            work: extern "C" fn(*mut std::ffi::c_void),
        );
        fn _NSGetArgc() -> *const i32;
        fn _NSGetArgv() -> *const *const *const std::ffi::c_char;
    }
    std::thread::spawn(|| {
        std::thread::sleep(std::time::Duration::from_secs(1));
        // UIKit stops a program that calls it from another thread.
        extern "C" fn stay_awake(_: *mut std::ffi::c_void) {
            unsafe {
                let app: *mut AnyObject = msg_send![class!(UIApplication), sharedApplication];
                let _: () = msg_send![app, setIdleTimerDisabled: true];
            }
        }
        unsafe {
            dispatch_async_f(
                &raw const _dispatch_main_q,
                std::ptr::null_mut(),
                stay_awake,
            )
        };
        tier::run();
        std::process::exit(0);
    });
    unsafe {
        UIApplicationMain(
            *_NSGetArgc(),
            *_NSGetArgv(),
            std::ptr::null(),
            std::ptr::null(),
        )
    };
}

#[cfg(not(target_os = "ios"))]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["pass"] => pass::run(),
        #[cfg(target_os = "macos")]
        ["cost"] => cost::run(),
        ["shaders", dir] => shaders::run(dir),
        ["tier"] | [] => tier::run(),
        _ => panic!("pass | cost | shaders <dir> | tier"),
    }
}
