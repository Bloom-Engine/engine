//! Error scopes on the build's backend, through the facade only (`device_errors.rs`): a shader made
//! on a worker thread for the caller (`Device::carry_error_scopes`) fails into the caller's scope,
//! and a worker without carried scopes keeps its own, as the renderer's pipeline prewarm does.
//!
//! Without an adapter it says so on a "skip:" line and proves nothing; on a macOS CI runner that is
//! a failure, as in `clear_tests.rs`.

use crate::gpu;

/// Not WGSL: every native backend reports it as a validation error when the module is made.
const BROKEN: &str = "this is not a shader";

fn device() -> Option<(gpu::Device, gpu::Queue)> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..gpu::InstanceDescriptor::new_without_display_handle_from_env()
    });
    let found =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()
            .and_then(|adapter| {
                let info = adapter.get_info();
                eprintln!("error scopes: {} ({:?})", info.name, info.backend);
                pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor::default())).ok()
            });
    if found.is_none() {
        // A macOS CI runner always has a GPU (Metal), so none there is a failure.
        assert!(
            std::env::var_os("CI").is_none() || !cfg!(target_os = "macos"),
            "error scopes: no device on a macOS CI runner"
        );
        crate::test_device::proved_nothing("error scopes: no device");
    }
    found
}

fn broken_module(device: &gpu::Device, label: &str) {
    let _ = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some(label),
        source: gpu::ShaderSource::Wgsl(BROKEN.into()),
    });
}

#[test]
fn a_shader_made_on_a_worker_for_the_caller_fails_into_the_callers_scope() {
    let Some((device, _queue)) = device() else {
        return;
    };
    let caller = device.push_error_scope(gpu::ErrorFilter::Validation);
    let carried = device.carry_error_scopes();
    let (for_caller, on_its_own) = (device.clone(), device.clone());
    std::thread::spawn(move || {
        carried.run(|| broken_module(&for_caller, "made for the caller"));
        // Without the carried scopes: its own scope catches its own error, as a prewarm does.
        let own = on_its_own.push_error_scope(gpu::ErrorFilter::Validation);
        broken_module(&on_its_own, "the worker's own");
        let caught = pollster::block_on(own.pop()).expect("the worker's scope caught it");
        assert!(
            caught.to_string().contains("the worker's own"),
            "the worker's scope caught {caught}"
        );
    })
    .join()
    .expect("the worker");
    let caught = pollster::block_on(caller.pop()).expect("the caller's scope caught it");
    assert!(
        caught.to_string().contains("made for the caller"),
        "the caller's scope caught {caught}"
    );
    eprintln!("error scopes: carried to a worker: ok");
}
