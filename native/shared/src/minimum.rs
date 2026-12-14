//! What a device needs for Bloom to draw on it, and the one sentence that says a device is below it. The
//! Android app stops with it (`native/android`, `below_minimum`); the golden suite on an Android device
//! without an adapter says it too, so the emulator job can require it (`tools/ci/android_emulator_kit.sh`).

/// Bloom's own Vulkan backend: the instance asks for 1.1, and a device below it is not offered.
pub const VULKAN: &str = "Vulkan 1.1 with a swapchain, within the renderer's limits";

/// "This device is below Bloom's minimum (<minimum>): <what was found>".
pub fn below(minimum: &str, found: impl std::fmt::Display) -> String {
    format!("This device is below Bloom's minimum ({minimum}): {found}")
}
