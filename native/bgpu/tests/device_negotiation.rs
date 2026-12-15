//! What a device request gets (docs/rfc/0004-bgpu.md, step 5): the device half of the engine's
//! device_negotiation and ray_query_negotiation tests, through bgpu's public API. A request
//! within the adapter's limits and features gets a device with at least them; one beyond them is
//! refused, naming what it lacks, and is not granted less. The engine keeps its half: that the
//! renderer can be built on what it negotiates.
//!
//! Without ray queries on the adapter the ray-query test says so and passes, unless
//! `BGPU_REQUIRE_RAY_QUERY=1`.

mod common;

use bgpu::gpu;

fn adapter() -> Option<gpu::Adapter> {
    common::device(gpu::Features::empty()).map(|(adapter, _, _)| adapter)
}

fn request(
    adapter: &gpu::Adapter,
    desc: &gpu::DeviceDescriptor<'_>,
) -> Result<(gpu::Device, gpu::Queue), String> {
    pollster::block_on(adapter.request_device(desc)).map_err(|error| error.to_string())
}

/// The adapter's own limits, asked for whole, are granted at least; WebGPU's downlevel defaults
/// too, the least any of bgpu's adapters has.
#[test]
fn a_request_within_the_adapter_gets_at_least_what_it_asked() {
    let Some(adapter) = adapter() else {
        return;
    };
    let limits = adapter.limits();
    for (what, asked) in [
        ("the adapter's limits", limits.clone()),
        ("the downlevel defaults", gpu::Limits::downlevel_defaults()),
    ] {
        let (device, _queue) = request(
            &adapter,
            &gpu::DeviceDescriptor {
                required_limits: asked.clone(),
                ..Default::default()
            },
        )
        .unwrap_or_else(|why| panic!("{what}: refused: {why}"));
        let mut short = Vec::new();
        asked.check_limits_with_fail_fn(&device.limits(), false, |name, asked, granted| {
            short.push(format!("{name}: asked {asked}, granted {granted}"))
        });
        assert!(short.is_empty(), "{what}: granted less: {short:?}");
        eprintln!("device negotiation: {what}: granted");
    }
}

/// One limit past the adapter's is refused, and the refusal names it.
#[test]
fn a_limit_past_the_adapter_is_refused_by_name() {
    let Some(adapter) = adapter() else {
        return;
    };
    let mut asked = adapter.limits();
    asked.max_color_attachments += 1;
    match request(
        &adapter,
        &gpu::DeviceDescriptor {
            required_limits: asked,
            ..Default::default()
        },
    ) {
        Ok(_) => panic!("a device with more colour attachments than its adapter has"),
        Err(why) => {
            assert!(why.contains("max_color_attachments"), "refused: {why}");
            eprintln!("device negotiation: a limit too far: refused");
        }
    }
}

/// A feature the adapter lacks is refused, and the refusal names it.
#[test]
fn a_feature_the_adapter_lacks_is_refused_by_name() {
    let Some(adapter) = adapter() else {
        return;
    };
    let lacking = gpu::Features::all() - adapter.features();
    let Some(&(name, feature)) = feature_names()
        .iter()
        .find(|(_, feature)| lacking.contains(*feature))
    else {
        eprintln!("device negotiation: the adapter has every feature; nothing to refuse");
        return;
    };
    let desc = gpu::DeviceDescriptor {
        required_features: feature,
        // Not what is refused: an experimental feature is asked for as such.
        experimental_features: unsafe { gpu::ExperimentalFeatures::enabled() },
        ..Default::default()
    };
    match request(&adapter, &desc) {
        Ok(_) => panic!("a device with {name}, which its adapter lacks"),
        Err(why) => {
            assert!(why.contains(name), "refused: {why}");
            eprintln!("device negotiation: {name}, which the adapter lacks: refused");
        }
    }
}

/// Features a test can ask for by name, as their Debug form spells them.
fn feature_names() -> [(&'static str, gpu::Features); 4] {
    [
        (
            "EXPERIMENTAL_RAY_QUERY",
            gpu::Features::EXPERIMENTAL_RAY_QUERY,
        ),
        ("TIMESTAMP_QUERY", gpu::Features::TIMESTAMP_QUERY),
        (
            "TEXTURE_COMPRESSION_BC",
            gpu::Features::TEXTURE_COMPRESSION_BC,
        ),
        (
            "TEXTURE_COMPRESSION_ASTC",
            gpu::Features::TEXTURE_COMPRESSION_ASTC,
        ),
    ]
}

/// On an adapter with ray queries, the request a renderer makes for them (the feature, and the
/// least counts of acceleration structures every API promises) is granted with them. An adapter
/// that reported those counts as 0 refused it (issue 329, A3).
#[test]
fn ray_queries_are_granted_with_the_least_counts_every_api_promises() {
    let required = std::env::var("BGPU_REQUIRE_RAY_QUERY").as_deref() == Ok("1");
    let Some(adapter) = adapter() else {
        return;
    };
    let info = adapter.get_info();
    let rays = gpu::Features::EXPERIMENTAL_RAY_QUERY;
    if !adapter.features().contains(rays) {
        assert!(
            !required,
            "{} ({:?}) offers no ray queries, and BGPU_REQUIRE_RAY_QUERY=1",
            info.name, info.backend
        );
        eprintln!(
            "skip: {} offers no ray queries; the test proved nothing",
            info.name
        );
        return;
    }
    let limits =
        gpu::Limits::downlevel_defaults().using_minimum_supported_acceleration_structure_values();
    let (device, _queue) = request(
        &adapter,
        &gpu::DeviceDescriptor {
            required_features: rays,
            required_limits: limits,
            experimental_features: unsafe { gpu::ExperimentalFeatures::enabled() },
            ..Default::default()
        },
    )
    .unwrap_or_else(|why| panic!("{} ({:?}): refused: {why}", info.name, info.backend));
    assert!(
        device.features().contains(rays),
        "granted without ray queries"
    );
    eprintln!(
        "device negotiation: ray queries on {} ({:?}): granted",
        info.name, info.backend
    );
}
