//! The open questions of a Metal backend, answered by running them.
//!
//!   pass              the engine's RCAS pass drawn natively inside a wgpu frame, against the wgpu pass
//!   cost              instructions to record and submit, wgpu against native
//!   shaders <dir>     every .wgsl file in <dir> to MSL with argument buffers, compiled by Metal

#![cfg(target_os = "macos")]
mod cost;
mod pass;
mod shader;
mod shaders;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["pass"] => pass::run(),
        ["cost"] => cost::run(),
        ["shaders", dir] => shaders::run(dir),
        _ => panic!("pass | cost | shaders <dir>"),
    }
}
