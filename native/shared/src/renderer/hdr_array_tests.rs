//! An HDR texture array as a material's emissive layer (issue #837): each HDR file the device
//! samples (RGBA16F everywhere, BC6H with BC, ASTC HDR with its feature) reaches the scene's HDR
//! target above 1.0, where an RGBA8 array stops at 1.

use super::quality_readback::ReadbackKind;
use crate::compressed_texture::{hdr_test_block, BlockFormat, CompressedArray};
use crate::engine::EngineState;
use crate::gpu;
use crate::renderer::Renderer;

const WALL: u64 = 0x0837_0001;
/// The emissive layer's value: a lit window, six times paper white.
const GLOW: f32 = 6.0;

/// The second layer as the colour, unlit: what the HDR target holds is the texel.
const SHADER: &str = r#"
#include "material_abi.wgsl"
struct VsOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) uv: vec2<f32>,
};
@vertex
fn vs_main(in: VertexInput) -> VsOut {
  var out: VsOut;
  out.clip = draw.mvp * vec4<f32>(in.position, 1.0);
  out.uv = in.uv;
  return out;
}
@fragment
fn fs_main(in: VsOut) -> OpaqueOut {
  let emissive = textureSample(albedo_array, albedo_array_samp, in.uv, 1).rgb;
  var out: OpaqueOut;
  out.hdr = vec4<f32>(emissive, 1.0);
  out.material = vec2<f32>(0.0, 1.0);
  out.velocity = vec2<f32>(0.0, 0.0);
  out.albedo = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  return out;
}
"#;

fn engine() -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..crate::gpu_env::descriptor()
    });
    let adapter = crate::test_device::found(
        "hdr_array_tests.rs: no adapter",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let wanted = gpu::Features::TEXTURE_COMPRESSION_BC
        | gpu::Features::TEXTURE_COMPRESSION_ASTC
        | gpu::Features::TEXTURE_COMPRESSION_ASTC_HDR;
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        required_features: adapter.features() & wanted,
        ..Default::default()
    }))
    .ok()?;
    println!(
        "HDR arrays on {}: {:?}",
        adapter.get_info().name,
        device.features() & wanted
    );
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, 64, 64));
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    r.set_ssao_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    r.set_manual_exposure(1.0);
    r.set_shadows_enabled(false);
    r.set_aerial_perspective_strength(0.0);
    let cube = eng.models.gen_mesh_cube(4.0, 4.0, 4.0);
    let mesh = (*eng.models.get(cube).expect("the wall").meshes[0]).clone();
    assert!(eng.renderer.cache_model_if_static(WALL, &[mesh]));
    Some(eng)
}

/// 16x16, every level, two layers: 0.5 and [`GLOW`].
fn array(format: BlockFormat) -> Vec<u8> {
    let levels = (0..5u32)
        .map(|level| {
            let side = 16 >> level;
            let size = format.level_bytes(side, side);
            [0.5, GLOW]
                .into_iter()
                .flat_map(|value| {
                    let block = hdr_test_block(format, value);
                    block.repeat(size / block.len())
                })
                .collect()
        })
        .collect();
    let array = CompressedArray {
        format,
        width: 16,
        height: 16,
        srgb: false,
        layers: 2,
        levels,
    };
    array.to_ktx2().expect("serialises")
}

/// The red of the HDR target's middle pixel after a frame of the wall, which fills the view.
fn middle(eng: &mut EngineState, material: u32) -> f32 {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.begin_mode_3d(0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    r.submit_material_draw(material, WALL, 0, [0.0; 3], 1.0, [1.0; 4]);
    eng.end_frame();
    let r = &eng.renderer;
    let mut encoder = r.device.create_command_encoder(&Default::default());
    let read = r.record_quality_texture(
        &mut encoder,
        &r.hdr_rt_texture,
        "hdr array",
        ReadbackKind::Hdr,
        gpu::TextureAspect::All,
        8,
    );
    r.queue.submit([encoder.finish()]);
    let slice = read.buffer.slice(..);
    slice.map_async(gpu::MapMode::Read, |result| result.unwrap());
    let _ = r.device.poll(gpu::PollType::wait_indefinitely());
    let row = read.padded_bytes_per_row as usize;
    let at = (read.height as usize / 2) * row + (read.width as usize / 2) * 8;
    let red = {
        let bytes = slice.get_mapped_range();
        half::f16::from_le_bytes([bytes[at], bytes[at + 1]]).to_f32()
    };
    read.buffer.unmap();
    red
}

#[test]
fn an_hdr_emissive_layer_renders_above_one() {
    let Some(mut eng) = engine() else { return };
    let features = eng.renderer.device.features();
    let astc_hdr = BlockFormat::AstcHdr {
        width: 4,
        height: 4,
    };
    let mut drawn = 0;
    for format in [BlockFormat::Rgba16Float, BlockFormat::Bc6hUfloat, astc_hdr] {
        if !features.contains(format.required_feature()) {
            println!("HDR arrays: {format:?} not sampled here");
            continue;
        }
        let (handle, note) = eng.renderer.load_texture_array("glow", &array(format));
        assert!(handle != 0 && note.is_none(), "{format:?}: {note:?}");
        let material = eng
            .renderer
            .compile_material(SHADER)
            .expect("the emissive material compiles");
        eng.renderer.set_material_texture_array(material, 0, handle);
        let red = middle(&mut eng, material);
        println!("HDR arrays: {format:?} renders {red}");
        assert!(red > 1.0, "{format:?}: {red}, an HDR layer clipped at 1");
        assert!(
            (red - GLOW).abs() / GLOW < 0.05,
            "{format:?}: {red}, not {GLOW}"
        );
        drawn += 1;
    }
    assert!(drawn >= 1, "RGBA16F is sampled everywhere");
}
