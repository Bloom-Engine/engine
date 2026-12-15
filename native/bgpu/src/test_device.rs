//! The device of the library's GPU tests. Without one a test cannot run, and passing would prove
//! nothing: it says so on a "skip:" line, and with `BLOOM_GPU_TESTS_REQUIRED=1` it fails instead.
//! The vulkan-lavapipe job sets it (scripts/ci-check.sh), so a test that loses its device there
//! fails the job. The same treatment as the Vulkan test rig (`gpu/vulkan/testing.rs`).

/// `BLOOM_GPU_TESTS_REQUIRED=1`: a test without its device fails.
pub(crate) fn required() -> bool {
    std::env::var("BLOOM_GPU_TESTS_REQUIRED").as_deref() == Ok("1")
}

/// A test that cannot run for want of `what`: a "skip:" line, or a failure when required.
pub(crate) fn proved_nothing(what: &str) {
    if required() {
        panic!("{what}, and BLOOM_GPU_TESTS_REQUIRED=1");
    }
    eprintln!("skip: {what}; the test proved nothing");
}

/// What a device helper found: as it is, after `proved_nothing` when it is nothing.
pub(crate) fn found<T>(what: &str, value: Option<T>) -> Option<T> {
    if value.is_none() {
        proved_nothing(what);
    }
    value
}

/// One library test at a time on WARP, Windows' software Direct3D 12 (Bloom's backend and wgpu's):
/// run in parallel, the suite died in WARP's own threads (0xc0000005) on every Windows runner and
/// on a PC, on both backends, while one test at a time passed all 700 (issue 329, B1). The first
/// WARP device a test makes takes the turn; its thread gives it back when the test ends. Tests
/// without a device, and every other adapter, stay parallel. Called only where the wgpu device
/// or Bloom's D3D12 is built, so unused in a Metal or Vulkan build.
#[allow(dead_code)]
pub(crate) fn warp_turn() {
    use std::sync::{Condvar, Mutex};
    static BUSY: Mutex<bool> = Mutex::new(false);
    static FREED: Condvar = Condvar::new();
    struct Turn;
    impl Drop for Turn {
        fn drop(&mut self) {
            *BUSY.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = false;
            FREED.notify_all();
        }
    }
    thread_local! {
        // Dropped when the test's thread ends. With one test thread the harness runs every test
        // on the main thread, which then keeps the turn: nobody else wants it.
        static HELD: std::cell::RefCell<Option<Turn>> = const { std::cell::RefCell::new(None) };
    }
    HELD.with(|held| {
        if held.borrow().is_some() {
            return;
        }
        let mut busy = BUSY.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        while *busy {
            busy = FREED
                .wait(busy)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        *busy = true;
        *held.borrow_mut() = Some(Turn);
    });
}

/// Whether an adapter is WARP, Windows' software Direct3D 12: by its ids (Microsoft's vendor
/// 0x1414, device 0x8c) or its name, not by the software flag alone. On the Windows CI runners, VMs
/// without a GPU, DXGI lists WARP as "Microsoft Basic Render Driver" without that flag, so a test
/// of the flag (or of a CPU device type, which follows from it) passes on a PC and misses there.
pub(crate) fn warp(vendor: u32, device: u32, name: &str, software: bool) -> bool {
    software || (vendor == 0x1414 && device == 0x8c) || name == "Microsoft Basic Render Driver"
}

/// Whether `adapter` is WARP (`warp`), on Direct3D 12 (Bloom's backend's or wgpu's).
pub(crate) fn is_warp(adapter: &crate::gpu::Adapter) -> bool {
    let info = adapter.get_info();
    info.backend == crate::gpu::Backend::Dx12
        && warp(
            info.vendor,
            info.device,
            &info.name,
            info.device_type == crate::gpu::DeviceType::Cpu,
        )
}

/// The virtual geometry GPU tests do not run on WARP: there one takes from 7 to 14 minutes, one
/// at a time as WARP needs (`warp_turn`), so the suite would take hours (issue 329). They run on
/// lavapipe (the vulkan-lavapipe job) and on every GPU (the kits). True, after a "skip:" line,
/// when `adapter` is WARP.
pub(crate) fn virtual_geometry_skips(adapter: &crate::gpu::Adapter) -> bool {
    let warp = is_warp(adapter);
    if warp {
        proved_nothing("virtual geometry GPU test on WARP, where it takes minutes (issue 329)");
    }
    warp
}
