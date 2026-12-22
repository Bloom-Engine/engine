//! Platform services a shipped game needs beyond drawing: whether the app is
//! in front ([`app_state`]) and a durable key-value store ([`kv`]) that can be
//! mirrored to iCloud on Apple platforms.
//!
//! Both are opt-in for games: nothing here runs until a platform crate
//! registers its lifecycle observers (iOS, tvOS, macOS do that when the window
//! is made) or a game calls a `kv*` function. A game that never calls the new
//! FFI behaves exactly as before.

pub mod app_state;
/// Download packs (opt-in): assets that arrive after install, and their simulation.
pub mod asset_packs;
#[cfg(any(target_os = "ios", target_os = "tvos"))]
pub mod asset_packs_apple;
pub mod device_info;
pub mod heap_after_load;
pub mod kv;
#[cfg(not(target_vendor = "apple"))]
pub mod kv_file;
pub mod memory_figures;
pub mod memory_warning;

#[cfg(target_vendor = "apple")]
pub mod apple;
