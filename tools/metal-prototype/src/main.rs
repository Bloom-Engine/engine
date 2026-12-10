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
mod pass;
mod shader;
mod shaders;
mod tier;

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
