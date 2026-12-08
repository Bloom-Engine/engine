//! Platform services a shipped game needs beyond drawing: whether the app is
//! in front ([`app_state`]) and a durable key-value store ([`kv`]) that can be
//! mirrored to iCloud on Apple platforms.
//!
//! Both are opt-in for games: nothing here runs until a platform crate
//! registers its lifecycle observers (iOS, tvOS, macOS do that when the window
//! is made) or a game calls a `kv*` function. A game that never calls the new
//! FFI behaves exactly as before.

pub mod app_state;
pub mod device_info;
pub mod kv;
#[cfg(not(target_vendor = "apple"))]
pub mod kv_file;

#[cfg(target_vendor = "apple")]
pub mod apple;
