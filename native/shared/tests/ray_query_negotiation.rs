//! The renderer's own device request on an adapter with ray queries: it must get the preferred
//! device, with ray queries, and not fall back to the device without them. A test that makes
//! its own device (`ray_query_trace.rs`) cannot see this: the renderer also asks for the limits
//! of acceleration structures, and an adapter that reports them as 0 fails that request
//! (issue 329, A3; found on Bloom's Vulkan in #332).
//!
//! Without ray queries on the adapter the test says so and passes, unless
//! `BLOOM_REQUIRE_RAY_QUERY=1`.

use bloom_shared::gpu;
use bloom_shared::renderer::device_negotiation::{
    request_device_with_fallback, DeviceRequestOptions, DeviceRequestProfile,
};

#[test]
fn the_renderer_gets_its_preferred_device_with_ray_queries() {
    // Before the adapter is asked for its features; the only test of this binary.
    std::env::set_var("BLOOM_VULKAN_RAYS", "1");
    std::env::set_var("BLOOM_D3D12_RAYS", "1");
    let required = std::env::var("BLOOM_REQUIRE_RAY_QUERY").as_deref() == Ok("1");
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..gpu::InstanceDescriptor::new_without_display_handle_from_env()
    });
    let Ok(adapter) =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
    else {
        assert!(!required, "no adapter, and BLOOM_REQUIRE_RAY_QUERY=1");
        eprintln!("ray query negotiation: skipped, no adapter: the test proved nothing");
        return;
    };
    let info = adapter.get_info();
    if !adapter
        .features()
        .contains(gpu::Features::EXPERIMENTAL_RAY_QUERY)
    {
        assert!(
            !required,
            "{} ({:?}) offers no ray queries, and BLOOM_REQUIRE_RAY_QUERY=1",
            info.name, info.backend
        );
        eprintln!(
            "ray query negotiation: skipped, {} offers no ray queries: the test proved nothing",
            info.name
        );
        return;
    }
    let negotiated = pollster::block_on(request_device_with_fallback(
        &adapter,
        DeviceRequestOptions {
            allow_ray_query: true,
            profile: DeviceRequestProfile::NativeFull,
        },
    ))
    .expect("a device");
    let report = negotiated.report.report_json();
    eprintln!(
        "ray query negotiation: {} ({:?}): {report}",
        info.name, info.backend
    );
    assert_eq!(
        negotiated.report.selected_label, "bloom_device_preferred",
        "the preferred request failed: {report}"
    );
    assert!(
        negotiated
            .report
            .required_features
            .contains(gpu::Features::EXPERIMENTAL_RAY_QUERY),
        "the preferred device has no ray queries: {report}"
    );
}
