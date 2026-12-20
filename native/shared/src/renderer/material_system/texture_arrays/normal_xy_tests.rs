//! `normal_from_xy` (shaders/common/normal_xy.wgsl) tells BC5's layout from ASTC's by the sampled
//! blue. This samples both, and what a device without the format gets, where that is weakest: the
//! smallest x the cooker writes beside the largest, between blocks, between mips, over a long
//! footprint and in the smallest mip. The same x and y as RGBA8 say what it should be.
use super::{decoded, upload, Texels};
use crate::compressed_texture::{BlockFormat, CompressedArray};
use crate::gpu;
use crate::gpu::util::DeviceExt;
use crate::renderer::shader_include::ShaderSource;
use std::borrow::Cow;

const SIZE: u32 = 16;
const LEVELS: u32 = 5;
const LAYERS: u32 = 5;
/// The smallest x the cooker writes, and the largest there is.
const LOW: u8 = 2;
const HIGH: u8 = 255;
/// The footprint of a sample in texels of the largest level: between mips, in one, in the smallest,
/// and long in x or y, which an anisotropic sampler takes several samples for.
const FOOTPRINTS: [[f32; 2]; 7] = [
    [0.5, 0.5],
    [1.5, 1.5],
    [3.0, 3.0],
    [6.0, 6.0],
    [64.0, 64.0],
    [12.0, 1.0],
    [1.5, 14.0],
];
const POINTS: u32 = 24;

const SAMPLES: &str = r#"
@group(0) @binding(0) var cooked: texture_2d_array<f32>;
@group(0) @binding(1) var plain: texture_2d_array<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<storage, read> asked: array<array<vec4<f32>, 2>>;
@group(0) @binding(4) var<storage, read_write> found: array<array<vec4<f32>, 2>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= arrayLength(&asked)) { return; }
  let at = asked[id.x][0];
  let dx = vec2<f32>(asked[id.x][1].x, 0.0);
  let dy = vec2<f32>(0.0, asked[id.x][1].y);
  let texel = textureSampleGrad(cooked, samp, at.xy, i32(at.z), dx, dy);
  found[id.x][0] = vec4<f32>(normal_from_xy(texel), texel.b);
  found[id.x][1] = textureSampleGrad(plain, samp, at.xy, i32(at.z), dx, dy);
}
"#;

/// x and y of a block. Every other block of the first three layers has the smallest x, and the next
/// level starts with the other one, so a sample between two mips mixes them as well.
fn value(level: u32, layer: u32, x: u32, y: u32) -> [u8; 2] {
    let odd = (x + y + level) % 2 == 1;
    match layer {
        0 => [if odd { LOW } else { HIGH }, 128],
        1 => [
            if odd { LOW } else { HIGH },
            if y % 2 == 1 { 108 } else { 148 },
        ],
        2 => [LOW, if odd { 108 } else { 148 }],
        3 => [HIGH, if odd { 108 } else { 148 }],
        _ => [if odd { 90 } else { 150 }, if odd { 60 } else { 200 }],
    }
}

fn block(format: BlockFormat, [x, y]: [u8; 2]) -> Vec<u8> {
    match format {
        // Two equal ends for each channel, and every texel takes the first.
        BlockFormat::Bc5 => [x, x, 0, 0, 0, 0, 0, 0, y, y, 0, 0, 0, 0, 0, 0].to_vec(),
        // A void extent: one colour, 16 bits a channel.
        _ => [
            0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, x, x, x, x, x, x, y, y,
        ]
        .to_vec(),
    }
}

fn cooked(format: BlockFormat) -> CompressedArray {
    let level_of = |level: u32| {
        let side = (SIZE >> level).max(1).div_ceil(4);
        (0..LAYERS * side * side)
            .flat_map(|at| {
                let (layer, at) = (at / (side * side), at % (side * side));
                block(format, value(level, layer, at % side, at / side))
            })
            .collect()
    };
    CompressedArray {
        format,
        width: SIZE,
        height: SIZE,
        srgb: false,
        layers: LAYERS,
        levels: (0..LEVELS).map(level_of).collect(),
    }
}

/// The same x and y as RGBA8, from level `first` down.
fn plain(first: u32) -> Texels<'static> {
    let level_of = |level: u32| {
        let side = (SIZE >> level).max(1);
        let texels: Vec<u8> = (0..LAYERS * side * side)
            .flat_map(|at| {
                let (layer, at) = (at / (side * side), at % (side * side));
                let [x, y] = value(level, layer, at % side / 4, at / side / 4);
                [x, y, 0, 255]
            })
            .collect();
        Cow::Owned(texels)
    };
    Texels {
        format: gpu::TextureFormat::Rgba8Unorm,
        width: SIZE >> first,
        height: SIZE >> first,
        levels: (first..LEVELS).map(level_of).collect(),
    }
}

/// Every layer with every footprint at every point: `[u, v, layer, 0], [footprint in uv, 0, 0]`.
fn asked() -> Vec<[[f32; 4]; 2]> {
    let mut all = Vec::new();
    for layer in 0..LAYERS {
        for [across, down] in FOOTPRINTS {
            for at in 0..POINTS * POINTS {
                // Not on the texels' middles, so that every sample is filtered.
                let uv = [at % POINTS, at / POINTS].map(|at| (at as f32 + 0.37) / POINTS as f32);
                let size = SIZE as f32;
                all.push([
                    [uv[0], uv[1], layer as f32, 0.0],
                    [across / size, down / size, 0.0, 0.0],
                ]);
            }
        }
    }
    all
}

/// The normal whose x and y were sampled from the RGBA8 texture.
fn rebuilt(plain: [f32; 4]) -> [f32; 3] {
    let (x, y) = (plain[0] * 2.0 - 1.0, plain[1] * 2.0 - 1.0);
    let z = (1.0 - x * x - y * y).max(0.0).sqrt();
    let length = (x * x + y * y + z * z).sqrt();
    [x / length, y / length, z / length]
}

fn degrees(a: [f32; 3], b: [f32; 3]) -> f32 {
    let chord = (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f32>().sqrt();
    2.0 * (chord / 2.0).min(1.0).asin().to_degrees()
}

struct Gpu {
    device: gpu::Device,
    queue: gpu::Queue,
    pipeline: gpu::ComputePipeline,
}

impl Gpu {
    fn new(adapter: &gpu::Adapter, required_features: gpu::Features) -> Self {
        let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            label: Some("normal xy"),
            required_features,
            ..Default::default()
        }))
        .expect("a device");
        let helper = crate::renderer::shader_library::library()
            .fetch("common/normal_xy.wgsl")
            .expect("the helper is in the library")
            .to_string();
        let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("normal xy"),
            source: gpu::ShaderSource::Wgsl((helper + SAMPLES).into()),
        });
        let pipeline = device.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
            label: Some("normal xy"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            device,
            queue,
            pipeline,
        }
    }

    /// For each of `asked`: the helper's normal and the blue it saw, and the RGBA8 sample.
    fn sample(
        &self,
        cooked: &Texels<'_>,
        plain: &Texels<'_>,
        anisotropy: u16,
        asked: &[[[f32; 4]; 2]],
    ) -> Vec<[[f32; 4]; 2]> {
        let device = &self.device;
        let textures = [cooked, plain].map(|texels| upload(device, &self.queue, texels, LAYERS));
        let views = textures.each_ref().map(|texture| {
            texture.create_view(&gpu::TextureViewDescriptor {
                dimension: Some(gpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        });
        let sampler = device.create_sampler(&gpu::SamplerDescriptor {
            address_mode_u: gpu::AddressMode::Repeat,
            address_mode_v: gpu::AddressMode::Repeat,
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            mipmap_filter: gpu::MipmapFilterMode::Linear,
            anisotropy_clamp: anisotropy,
            ..Default::default()
        });
        let asked_buffer = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
            label: Some("normal xy asked"),
            contents: bytemuck::cast_slice(asked),
            usage: gpu::BufferUsages::STORAGE,
        });
        let size = std::mem::size_of_val(asked) as u64;
        let buffer = |usage| {
            device.create_buffer(&gpu::BufferDescriptor {
                label: Some("normal xy found"),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let found = buffer(gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_SRC);
        let readback = buffer(gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ);
        let resources = [
            gpu::BindingResource::TextureView(&views[0]),
            gpu::BindingResource::TextureView(&views[1]),
            gpu::BindingResource::Sampler(&sampler),
            asked_buffer.as_entire_binding(),
            found.as_entire_binding(),
        ];
        let entries: Vec<gpu::BindGroupEntry> = (0..)
            .zip(resources)
            .map(|(binding, resource)| gpu::BindGroupEntry { binding, resource })
            .collect();
        let group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("normal xy"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
            label: Some("normal xy"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
                label: Some("normal xy"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups((asked.len() as u32).div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&found, 0, &readback, 0, size);
        self.queue.submit(Some(encoder.finish()));
        let (send, receive) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(gpu::MapMode::Read, move |result| {
                let _ = send.send(result);
            });
        let _ = device.poll(gpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        receive.recv().expect("the callback").expect("mapped");
        let bytes = readback.slice(..).get_mapped_range().to_vec();
        bytemuck::pod_collect_to_vec(&bytes)
    }
}

#[test]
fn the_layout_is_told_from_the_sample_where_that_is_hardest() {
    let Some(adapter) = crate::test_device::found(
        "texture_arrays/normal_xy_tests.rs: no adapter",
        super::tests::adapter(),
    ) else {
        return;
    };
    let name = adapter.get_info().name;
    let asked = self::asked();
    let astc = BlockFormat::Astc {
        width: 4,
        height: 4,
    };
    for (family, format) in [("bc5", BlockFormat::Bc5), ("astc 4x4", astc)] {
        let array = cooked(format);
        let offered = adapter.features().contains(format.required_feature());
        if !offered {
            println!("normal xy: {family}: sampled: NOT RUN, {name} does not offer it");
        }
        for sampled in [true, false] {
            if sampled && !offered {
                continue;
            }
            let (how, features, texels, plain) = if sampled {
                let levels = array.levels.iter();
                let texels = Texels {
                    format: format.array_texture_format(false).expect("a format"),
                    width: SIZE,
                    height: SIZE,
                    levels: levels.map(|level| Cow::Borrowed(&level[..])).collect(),
                };
                ("sampled", format.required_feature(), texels, self::plain(0))
            } else {
                let texels = decoded(&array, Default::default()).expect("decodes");
                ("decoded", gpu::Features::empty(), texels, self::plain(1))
            };
            let gpu = Gpu::new(&adapter, features);
            for (filter, anisotropy) in [("trilinear", 1), ("anisotropic", 16)] {
                let found = gpu.sample(&texels, &plain, anisotropy, &asked);
                assert_eq!(found.len(), asked.len());
                let (mut worst, mut lowest, mut smallest_mip) = (0.0f32, 1.0f32, 0);
                for (asked, [cooked, plain]) in asked.iter().zip(&found) {
                    let (normal, want) = ([cooked[0], cooked[1], cooked[2]], rebuilt(*plain));
                    // The wrong channel is off by far more in x or y. Not the angle: near the
                    // horizon z is the root of almost nothing, and a filter's rounding is degrees.
                    let close = (0..2).all(|c| (normal[c] - want[c]).abs() < 0.02);
                    let length = normal.iter().map(|c| c * c).sum::<f32>().sqrt();
                    assert!(
                        close && normal[2] >= 0.0 && (length - 1.0).abs() < 1e-3,
                        "{family} {how}, {filter}: {asked:?} gives {cooked:?} for {plain:?}, \
                         not {want:?}"
                    );
                    let off = degrees(normal, want);
                    worst = worst.max(off);
                    lowest = lowest.min(plain[0]);
                    smallest_mip += u32::from(asked[1][0] >= 4.0 && plain[0] < 0.01);
                }
                println!(
                    "normal xy: {family}: {how}, {filter} on {name}: {} samples, off by {worst:.2} \
                     degrees at most, smallest x {lowest:.4}",
                    found.len()
                );
                assert!(lowest < 0.01, "no sample of the smallest x: {lowest}");
                assert!(
                    smallest_mip > 0,
                    "the smallest mip never had the smallest x"
                );
            }
        }
    }
}
