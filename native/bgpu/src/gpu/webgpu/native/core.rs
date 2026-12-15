//! An object of the browser, held by its index in the JavaScript table, and the answers the
//! browser gives later.

use super::super::imports;
use std::collections::HashMap;
use std::sync::Mutex;

/// The index, given back to the table when the last holder goes.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Handle(pub u32);

impl Drop for Handle {
    fn drop(&mut self) {
        unsafe { imports::drop(self.0) }
    }
}

/// A label for the browser's object: where its text is.
pub fn label(label: Option<&str>) -> (*const u8, usize) {
    let text = label.unwrap_or("");
    (text.as_ptr(), text.len())
}

type Answer = Box<dyn FnOnce(bool) + Send>;

/// What waits for the browser, by the token the call was given.
static WAITING: Mutex<(u32, Option<HashMap<u32, Answer>>)> = Mutex::new((0, None));

/// A token for a call the browser answers later; `answer` runs then, with whether it went well.
pub fn later(answer: impl FnOnce(bool) + Send + 'static) -> u32 {
    let mut waiting = WAITING.lock().unwrap();
    waiting.0 = waiting.0.wrapping_add(1);
    let token = waiting.0;
    waiting
        .1
        .get_or_insert_with(HashMap::new)
        .insert(token, Box::new(answer));
    token
}

fn answered(token: u32, ok: bool) {
    // The lock is not held while the answer runs: it may ask for the next thing.
    let answer = WAITING
        .lock()
        .unwrap()
        .1
        .as_mut()
        .and_then(|waiting| waiting.remove(&token));
    if let Some(answer) = answer {
        answer(ok);
    }
}

/// Called by `bloom_gpu.js` when a buffer is mapped, or was refused.
#[no_mangle]
pub extern "C" fn bloom_gpu_mapped(token: u32, ok: u32) {
    answered(token, ok == 1);
}

/// Called by `bloom_gpu.js` when the work submitted before the call is done.
#[no_mangle]
pub extern "C" fn bloom_gpu_work_done(token: u32) {
    answered(token, true);
}
