//! A pipeline that fails on purpose, on Bloom's own WebGPU backend in a browser
//! (tools/web_goldens.py): the error must reach the device's handler as
//! "pipeline <label>: <the browser's message>" (bloom_gpu.js, `scoped`), at the end of a frame.
//! A game that makes a bad pipeline must hear which one.

use super::super::*;
#[cfg(target_arch = "wasm32")]
use bloom_web_test_macro::test;
use std::sync::Arc;

const LABEL: &str = "deliberately-bad";

/// The vertex stage writes location 0, the fragment stage reads location 1: each module is valid
/// alone, the pipeline is not.
const WGSL: &str = r#"
struct Out { @builtin(position) position: vec4<f32>, @location(0) colour: vec4<f32> }
@vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
    return Out(vec4<f32>(f32(i), 0.0, 0.0, 1.0), vec4<f32>(1.0));
}
@fragment fn fs(@location(1) colour: vec4<f32>) -> @location(0) vec4<f32> {
    return colour;
}
"#;

#[test]
fn a_failed_pipeline_is_reported_with_its_label() {
    let Some(eng) = try_engine() else {
        eprintln!("skip: no adapter; the test proved nothing");
        return;
    };
    let (device, queue) = (&eng.renderer.device, &eng.renderer.queue);
    let heard: Arc<Mutex<Vec<String>>> = Arc::default();
    let into = heard.clone();
    device.on_uncaptured_error(Arc::new(move |error: gpu::Error| {
        into.lock().unwrap().push(error.to_string());
    }));
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("deliberately-bad module"),
        source: gpu::ShaderSource::Wgsl(WGSL.into()),
    });
    let _pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some(LABEL),
        layout: None,
        vertex: gpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(gpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(gpu::TextureFormat::Rgba8Unorm.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    // The browser answers the pipeline's error scope later: a wait lets the page run, and the end
    // of a frame hands what it queued to the handler.
    let wanted = format!("pipeline {LABEL}: ");
    for _ in 0..20 {
        queue.submit([]);
        let _ = device.poll(gpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        gpu::frame_ended(device, queue);
        if heard
            .lock()
            .unwrap()
            .iter()
            .any(|text| text.contains(&wanted))
        {
            break;
        }
    }
    let heard = heard.lock().unwrap();
    eprintln!("pipeline error heard: {heard:?}");
    assert!(
        heard.iter().any(|text| text.contains(&wanted)),
        "no error naming \"{wanted}...\" reached the handler; it heard {heard:?}"
    );
}
