//! `materials_ready`, `fabrics_ready` and `strand_light_ready` where the prewarm threads cannot be
//! started (`lazy_pipeline::with_threads`): they must not stay false, or a loading screen that
//! waits for them never ends. No pipeline that they wait for is compiled here.

use crate::gpu;
use crate::renderer::fabric_layer::{FabricDesc, FabricMaps};
use crate::renderer::lazy_pipeline::{prewarm, with_threads, Lazy};
use crate::renderer::Renderer;
use std::time::{Duration, Instant};

fn renderer() -> Option<Renderer> {
    let what = "ready_calls_tests.rs";
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::all(),
        ..crate::gpu_env::descriptor()
    });
    let adapter = crate::test_device::found(
        &format!("{what}: no adapter"),
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let (device, queue) = crate::test_device::found(
        &format!("{what}: no device"),
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            label: Some("ready_calls_test"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok(),
    )?;
    Some(Renderer::new_headless(device, queue, 64, 64))
}

/// One ready call: what gives it something to wait for, the call, and how many of the pipelines
/// it asked for are not compiled.
struct Call {
    name: &'static str,
    set_up: fn(&mut Renderer),
    ready: fn(&mut Renderer) -> bool,
    missing: fn(&Renderer) -> usize,
}

fn check(call: Call) {
    // Past libtest, which keeps the prints of a test that passes.
    let say = |line: &str| {
        use std::io::Write;
        let _ = writeln!(std::io::stderr(), "ready calls: {}: {line}", call.name);
    };
    // No thread starts: ready at once, and still at the next call.
    let Some(mut r) = renderer() else {
        say("skipped, no GPU adapter");
        return;
    };
    with_threads(0, || {
        (call.set_up)(&mut r);
        assert!((call.ready)(&mut r), "{}: nothing compiles", call.name);
        assert!((call.ready)(&mut r), "{}: asked again", call.name);
    });
    let missing = (call.missing)(&r);
    assert!(missing > 0, "{}: there was something to make", call.name);

    // The only thread there is compiles something else: not ready until that is done.
    let Some(mut r) = renderer() else { return };
    let (go, gate) = std::sync::mpsc::channel::<()>();
    let other: Lazy<u32> = Lazy::from_init(
        "another pipeline".to_owned(),
        Box::new(move || {
            let _ = gate.recv();
            1
        }),
    );
    with_threads(0, || (call.set_up)(&mut r));
    with_threads(1, || {
        prewarm(&mut r.prewarming, vec![other.warm_handle()]);
        assert!(!(call.ready)(&mut r), "{}: a thread works", call.name);
    });
    drop(go);
    let start = Instant::now();
    while !(call.ready)(&mut r) {
        assert!(start.elapsed().as_secs() < 60, "{}: never ready", call.name);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!((call.missing)(&r), missing, "{}: none compiled", call.name);
    say(&format!("ran, {missing} pipelines left to first use"));
}

const SHADER: &str = r#"
#include "material_abi.wgsl"

@vertex
fn vs_main(
  @location(0) position: vec3<f32>,
  @location(7) instance_pos: vec3<f32>,
) -> @builtin(position) vec4<f32> {
  return view.view_proj * vec4<f32>(position + instance_pos, 1.0);
}

@fragment
fn fs_main() -> TranslucentOut {
  var out: TranslucentOut;
  out.hdr = vec4<f32>(0.5);
  return out;
}

@fragment
fn fs_reactive() -> ReactiveTranslucentOut {
  var out: ReactiveTranslucentOut;
  out.hdr = vec4<f32>(0.5);
  out.reactive = 0.5;
  return out;
}
"#;

#[test]
fn materials_ready_does_not_wait_for_threads_that_did_not_start() {
    check(Call {
        name: "materials_ready",
        set_up: |r| {
            r.set_taa_enabled(true);
            r.compile_material_instanced_bucket(SHADER, 3, false)
                .expect("the material compiles");
        },
        ready: |r| r.materials_ready(),
        missing: |r| {
            let materials = r.material_system.pipelines.iter().flatten();
            materials.filter(|m| !m.reactive_warmed()).count()
        },
    });
}

#[test]
fn fabrics_ready_does_not_wait_for_threads_that_did_not_start() {
    check(Call {
        name: "fabrics_ready",
        set_up: |r| {
            let desc = FabricDesc {
                tile_m: 0.04,
                yarns: [8, 8],
                weave_repeat: [2, 2],
                range: [1.0; 3],
                sheen: [0.5; 3],
                sheen_roughness: 0.5,
                sheen_fit: Some([[0.5; 3]; 8]),
            };
            let texels = vec![128u8; 64 * 64 * 4];
            let maps = FabricMaps {
                size: 64,
                colour: &texels,
                packed: &texels,
                normal: &texels,
            };
            assert_eq!(r.register_fabric("waited for", &desc, &maps), Ok(()));
        },
        ready: |r| r.fabrics_ready(),
        missing: |r| {
            let wanted = r.fabrics_drawn_with();
            wanted.iter().filter(|p| !p.is_built()).count()
        },
    });
}

#[test]
fn strand_light_ready_does_not_wait_for_threads_that_did_not_start() {
    if crate::renderer::scene_shading_reduced() {
        eprintln!("ready calls: the reduced scene shading has no strand light");
        return;
    }
    check(Call {
        name: "strand_light_ready",
        set_up: |r| {
            r.set_strand_light(4.0);
            // as if a loaded model had hair for it
            r.models_seen.loaded_hair = Some(false);
        },
        ready: |r| r.strand_light_ready(),
        missing: |r| {
            let wanted = r.strands_drawn_with();
            wanted.iter().filter(|p| !p.is_built()).count()
        },
    });
}
