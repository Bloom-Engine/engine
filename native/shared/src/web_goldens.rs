//! What the golden tests need from the page that runs them (`tools/web_goldens.py`).
//!
//! The tests are synchronous: they draw, wait for the GPU, read the frame. A page cannot wait:
//! an adapter, a device and a mapped buffer arrive as promises, which resolve only after wasm
//! has returned to the browser. The runner therefore gives `tick` and `gpu_done` as suspending
//! imports (JavaScript Promise Integration): the call stops this code, the browser goes on, and
//! the call returns when the promise has resolved. Chrome has that; Safari does not, so this
//! is for the tests only. Nothing a game ships may call into here: the feature `web-goldens`
//! is not reachable from `native/web`.
use std::future::Future;
use std::task::{Context, Poll, Waker};

pub use web_time::Instant;

#[link(wasm_import_module = "bloom_goldens")]
extern "C" {
    /// Returns after the browser has run its pending work once.
    fn tick();
    /// Returns when every device has finished the work submitted to it, and the buffers
    /// whose mapping was asked for before the call are mapped.
    fn gpu_done();
    fn frame(pixels: *const u8, len: usize, width: u32, height: u32);
    fn line(text: *const u8, len: usize);
    /// Fetches a file of the crate's folder. Its length, or -1 if there is none.
    fn file(path: *const u8, len: usize) -> i32;
    /// Copies the file just fetched to `to`.
    fn file_take(to: *mut u8);
}

/// `pollster::block_on` for a page: polls, and lets the browser run between polls.
pub fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
        unsafe { tick() }
    }
}

/// What `Device::poll` with a wait means in the tests' build. See `gpu::Device::poll`.
pub fn wait_for_gpu() {
    unsafe { gpu_done() }
}

/// A captured frame, RGBA, to the runner, which writes it where a native run's
/// `BLOOM_FRAME_DUMP_DIR` would have it.
pub fn send_frame(width: u32, height: u32, rgba: &[u8]) {
    unsafe { frame(rgba.as_ptr(), rgba.len(), width, height) }
}

/// A file of the crate's folder (a golden, a fixture), by its path from there. A page has no
/// folders: the runner's server reads it. Nothing can be written.
pub fn read_file(path: &str) -> Option<Vec<u8>> {
    let length = unsafe { file(path.as_ptr(), path.len()) };
    let mut bytes = vec![0; usize::try_from(length).ok()?];
    unsafe { file_take(bytes.as_mut_ptr()) };
    Some(bytes)
}

/// A line for the runner's log. Standard output goes nowhere in a page.
pub fn say(text: &str) {
    unsafe { line(text.as_ptr(), text.len()) }
}

/// Called by the runner once per instance, before a test: a panic's message reaches the log.
#[no_mangle]
pub extern "C" fn bloom_goldens_start() {
    std::panic::set_hook(Box::new(|panic| say(&format!("panic: {panic}"))));
}
