//! A small durable key-value store: `kvSet`, `kvGet`, `kvRemove`, `kvSync`, and
//! the iCloud mirror (`kvSetCloud`, `kvCloudAvailable`, `kvCloudChanges`).
//!
//! Apple platforms keep the values in `NSUserDefaults` (keys prefixed
//! `bloom.kv.`), which survives on tvOS where `Library/Caches` may be purged;
//! with the mirror on, every key is also written to `NSUbiquitousKeyValueStore`
//! and changes from other devices are copied back (see `apple.rs`). Everywhere
//! else values are files in the platform's app-data folder (`kv_file.rs`) and
//! the cloud calls are no-ops.
//!
//! Values are strings (a few KB is fine; iCloud allows 1 MB in all, 1024 keys,
//! keys of at most 64 bytes). A missing key reads as "".

/// Longest key accepted (bytes). Keys become file names on the file backend.
pub const MAX_KEY_BYTES: usize = 120;

pub fn key_ok(key: &str) -> bool {
    !key.is_empty() && key.len() <= MAX_KEY_BYTES
}

#[cfg(target_vendor = "apple")]
use super::apple as backend;
#[cfg(not(target_vendor = "apple"))]
use super::kv_file as backend;

pub fn kv_set(key: &str, value: &str) -> bool {
    key_ok(key) && backend::set(key, value)
}

pub fn kv_get(key: &str) -> String {
    if !key_ok(key) {
        return String::new();
    }
    backend::get(key)
}

pub fn kv_remove(key: &str) -> bool {
    key_ok(key) && backend::remove(key)
}

pub fn kv_sync() -> bool {
    backend::sync()
}

/// Turn the iCloud mirror on or off. Returns whether the cloud store is
/// usable (false without the iCloud key-value entitlement, and on platforms
/// without iCloud): then nothing is mirrored and the local store goes on alone.
pub fn kv_set_cloud(on: bool) -> bool {
    backend::set_cloud(on)
}

pub fn kv_cloud_available() -> bool {
    backend::cloud_available()
}

/// Goes up each time values from iCloud were copied into the local store
/// (when the mirror is turned on, and on every change from another device).
pub fn kv_cloud_changes() -> u32 {
    backend::cloud_changes()
}
