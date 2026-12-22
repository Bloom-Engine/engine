//! Android's word that memory is short, for the texture budget (`setTextureBudget`). The system tells
//! the Activity; a game's shell passes it on (docs/porting-0.5.md, "Memory on small devices").

use bloom_shared::app_services::memory_warning::{from_trim_memory, NOTICE};

/// `BloomGameBridge.nativeOnTrimMemory(level: Int)`: `ComponentCallbacks2.onTrimMemory`'s level, on
/// any thread, before the engine has started too. Only 10 to 19 do something (`from_trim_memory`).
#[no_mangle]
pub extern "C" fn Java_com_bloomengine_game_BloomGameBridge_nativeOnTrimMemory(
    _env: *mut libc::c_void,
    _class: *mut libc::c_void,
    level: i32,
) {
    NOTICE.give(from_trim_memory(level));
}
