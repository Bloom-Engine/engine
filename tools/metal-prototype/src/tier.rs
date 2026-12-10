//! Argument buffers against direct bindings on this device's GPU, without wgpu.

use crate::{
    pass::{compare, compile, rcas, SIZE},
    shader, shaders,
};
use objc2::{rc::Retained, runtime::ProtocolObject, AnyThread};
use objc2_foundation::NSArray;
use objc2_metal::*;
use std::ptr::NonNull;

type Device = ProtocolObject<dyn MTLDevice>;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Texture = Retained<ProtocolObject<dyn MTLTexture>>;

/// Two entry points that use different halves of one group, as the stages of
/// a material do, and write through it.
const SHARED_GROUP: &str = "
@group(0) @binding(0) var<uniform> a: vec4<f32>;
@group(0) @binding(1) var tex_a: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<storage, read> b: array<vec4<f32>, 16>;
@group(0) @binding(4) var tex_b: texture_2d<f32>;
@group(0) @binding(5) var<storage, read_write> out_first: array<vec4<f32>, 256>;
@group(0) @binding(6) var<storage, read_write> out_second: array<vec4<f32>, 256>;
fn at(i: u32) -> vec2<f32> { return (vec2<f32>(f32(i % 16u), f32(i / 16u)) + 0.5) / 16.0; }
@compute @workgroup_size(64) fn first(@builtin(global_invocation_id) id: vec3<u32>) {
    out_first[id.x] = a * textureSampleLevel(tex_a, samp, at(id.x), 0.0);
}
@compute @workgroup_size(64) fn second(@builtin(global_invocation_id) id: vec3<u32>) {
    out_second[id.x] = b[id.x % 16u] + textureSampleLevel(tex_b, samp, at(id.x), 0.0);
}";

fn texture(device: &Device, size: u32, seed: u32) -> Texture {
    let descriptor = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::RGBA16Float,
            size as usize,
            size as usize,
            false,
        )
    };
    descriptor.setStorageMode(MTLStorageMode::Shared);
    descriptor.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::RenderTarget);
    let texture = device.newTextureWithDescriptor(&descriptor).unwrap();
    let mut state = seed;
    let texels: Vec<u16> = (0..size * size * 4)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            0x3000 + (state >> 20) as u16
        })
        .collect();
    unsafe {
        texture.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
            region(size),
            0,
            NonNull::new(texels.as_ptr() as *mut _).unwrap(),
            size as usize * 8,
        )
    };
    texture
}

fn region(size: u32) -> MTLRegion {
    MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width: size as usize,
            height: size as usize,
            depth: 1,
        },
    }
}

fn read(texture: &Texture, size: u32) -> Vec<u16> {
    let mut out = vec![0u16; (size * size * 4) as usize];
    unsafe {
        texture.getBytes_bytesPerRow_fromRegion_mipmapLevel(
            NonNull::new(out.as_mut_ptr().cast()).unwrap(),
            size as usize * 8,
            region(size),
            0,
        )
    };
    out
}

fn buffer(device: &Device, floats: &[f32]) -> Buffer {
    let bytes = NonNull::new(floats.as_ptr() as *mut _).unwrap();
    let shared = MTLResourceOptions::StorageModeShared;
    unsafe { device.newBufferWithBytes_length_options(bytes, floats.len() * 4, shared) }.unwrap()
}

fn sampler(device: &Device) -> Retained<ProtocolObject<dyn MTLSamplerState>> {
    let descriptor = MTLSamplerDescriptor::new();
    descriptor.setMinFilter(MTLSamplerMinMagFilter::Linear);
    descriptor.setMagFilter(MTLSamplerMinMagFilter::Linear);
    descriptor.setSupportArgumentBuffers(true);
    device.newSamplerStateWithDescriptor(&descriptor).unwrap()
}

/// One encoder for a bind group layout, made without any shader.
fn layout_encoder(
    device: &Device,
    entries: &[(MTLDataType, MTLBindingAccess)],
) -> Retained<ProtocolObject<dyn MTLArgumentEncoder>> {
    let list: Vec<_> = entries
        .iter()
        .enumerate()
        .map(|(index, (ty, access))| {
            let descriptor = MTLArgumentDescriptor::argumentDescriptor();
            descriptor.setDataType(*ty);
            descriptor.setIndex(index);
            descriptor.setAccess(*access);
            if *ty == MTLDataType::Texture {
                descriptor.setTextureType(MTLTextureType::Type2D);
            }
            descriptor
        })
        .collect();
    let list = NSArray::initWithArray(NSArray::alloc(), &NSArray::from_retained_slice(&list));
    device
        .newArgumentEncoderWithArguments(&list)
        .expect("argument encoder")
}

fn finish(commands: &ProtocolObject<dyn MTLCommandBuffer>) {
    commands.commit();
    commands.waitUntilCompleted();
    if let Some(error) = commands.error() {
        println!("GPU ERROR: {}", error.localizedDescription());
    }
}

/// The engine's RCAS pass both ways.
fn fullscreen(device: &Device, queue: &ProtocolObject<dyn MTLCommandQueue>) -> bool {
    let input = texture(device, SIZE, 1);
    let (uniform, sampler) = (buffer(device, &[0.8, 0.0, 0.0, 0.0]), sampler(device));
    let results = [false, true].map(|wrapped| {
        let entries = shader::translate(rcas(), wrapped).unwrap();
        let function =
            |name: &str| compile(device, entries.iter().find(|e| e.name == name).unwrap()).unwrap();
        let fragment = function("fs_main");
        let descriptor = MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(Some(&function("vs_main")));
        descriptor.setFragmentFunction(Some(&fragment));
        unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) }
            .setPixelFormat(MTLPixelFormat::RGBA16Float);
        let pipeline = device
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .unwrap();
        let output = texture(device, SIZE, 2);
        let pass = MTLRenderPassDescriptor::new();
        let target = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        target.setTexture(Some(&output));
        target.setLoadAction(MTLLoadAction::Clear);
        target.setStoreAction(MTLStoreAction::Store);
        let commands = queue.commandBuffer().unwrap();
        let encoder = commands.renderCommandEncoderWithDescriptor(&pass).unwrap();
        encoder.setRenderPipelineState(&pipeline);
        let layout = layout_encoder(
            device,
            &[
                (MTLDataType::Pointer, MTLBindingAccess::ReadOnly),
                (MTLDataType::Texture, MTLBindingAccess::ReadOnly),
                (MTLDataType::Sampler, MTLBindingAccess::ReadOnly),
            ],
        );
        let shared = MTLResourceOptions::StorageModeShared;
        let arguments = device
            .newBufferWithLength_options(layout.encodedLength(), shared)
            .unwrap();
        unsafe {
            if wrapped {
                layout.setArgumentBuffer_offset(Some(&arguments), 0);
                layout.setBuffer_offset_atIndex(Some(&uniform), 0, 0);
                layout.setTexture_atIndex(Some(&input), 1);
                layout.setSamplerState_atIndex(Some(&sampler), 2);
                let (read, stage) = (MTLResourceUsage::Read, MTLRenderStages::Fragment);
                encoder.useResource_usage_stages(ProtocolObject::from_ref(&*input), read, stage);
                encoder.useResource_usage_stages(ProtocolObject::from_ref(&*uniform), read, stage);
                encoder.setFragmentBuffer_offset_atIndex(Some(&arguments), 0, 0);
            } else {
                encoder.setFragmentBuffer_offset_atIndex(Some(&uniform), 0, shader::GROUPS.into());
                encoder.setFragmentTexture_atIndex(Some(&input), 0);
                encoder.setFragmentSamplerState_atIndex(Some(&sampler), 0);
            }
            encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
        }
        encoder.endEncoding();
        finish(&commands);
        read(&output, SIZE)
    });
    let ran = !compare(
        "  (check: input and result must differ)",
        &read(&input, SIZE),
        &results[0],
    );
    compare(
        "RCAS, argument buffer against direct",
        &results[0],
        &results[1],
    ) && ran
}

/// One argument buffer, encoded once from the layout, read by two entry points
/// that each use part of it.
fn shared_group(device: &Device, queue: &ProtocolObject<dyn MTLCommandQueue>) -> bool {
    let (a, b) = (
        buffer(device, &[1.0, 2.0, 3.0, 4.0]),
        buffer(device, &[0.5; 64]),
    );
    let (tex_a, tex_b) = (texture(device, 16, 3), texture(device, 16, 4));
    let sampler = sampler(device);
    let results = [false, true].map(|wrapped| {
        let outs = [buffer(device, &[0.0; 1024]), buffer(device, &[0.0; 1024])];
        let (read, write) = (MTLBindingAccess::ReadOnly, MTLBindingAccess::ReadWrite);
        let layout = layout_encoder(
            device,
            &[
                (MTLDataType::Pointer, read),
                (MTLDataType::Texture, read),
                (MTLDataType::Sampler, read),
                (MTLDataType::Pointer, read),
                (MTLDataType::Texture, read),
                (MTLDataType::Pointer, write),
                (MTLDataType::Pointer, write),
            ],
        );
        let shared = MTLResourceOptions::StorageModeShared;
        let arguments = device
            .newBufferWithLength_options(layout.encodedLength(), shared)
            .unwrap();
        unsafe {
            layout.setArgumentBuffer_offset(Some(&arguments), 0);
            layout.setBuffer_offset_atIndex(Some(&a), 0, 0);
            layout.setTexture_atIndex(Some(&tex_a), 1);
            layout.setSamplerState_atIndex(Some(&sampler), 2);
            layout.setBuffer_offset_atIndex(Some(&b), 0, 3);
            layout.setTexture_atIndex(Some(&tex_b), 4);
            layout.setBuffer_offset_atIndex(Some(&outs[0]), 0, 5);
            layout.setBuffer_offset_atIndex(Some(&outs[1]), 0, 6);
        }
        let commands = queue.commandBuffer().unwrap();
        let encoder = commands.computeCommandEncoder().unwrap();
        for (index, entry) in shader::translate(SHARED_GROUP, wrapped)
            .unwrap()
            .iter()
            .enumerate()
        {
            let function =
                compile(device, entry).unwrap_or_else(|e| panic!("{e}\n{}", entry.source));
            if wrapped {
                let own = unsafe { function.newArgumentEncoderWithBufferIndex(0) };
                println!(
                    "  {}: argument buffer of {} bytes from the layout, {} from the function",
                    entry.name,
                    layout.encodedLength(),
                    own.encodedLength()
                );
            }
            let pipeline = device
                .newComputePipelineStateWithFunction_error(&function)
                .unwrap();
            encoder.setComputePipelineState(&pipeline);
            unsafe {
                if wrapped {
                    for buffer in [&a, &b] {
                        let resource = ProtocolObject::from_ref(&**buffer);
                        encoder.useResource_usage(resource, MTLResourceUsage::Read);
                    }
                    for texture in [&tex_a, &tex_b] {
                        let resource = ProtocolObject::from_ref(&**texture);
                        encoder.useResource_usage(resource, MTLResourceUsage::Read);
                    }
                    for out in &outs {
                        let resource = ProtocolObject::from_ref(&**out);
                        let both = MTLResourceUsage::Read | MTLResourceUsage::Write;
                        encoder.useResource_usage(resource, both);
                    }
                    encoder.setBuffer_offset_atIndex(Some(&arguments), 0, 0);
                } else {
                    let first = usize::from(shader::GROUPS);
                    encoder.setBuffer_offset_atIndex(Some([&a, &b][index]), 0, first);
                    encoder.setBuffer_offset_atIndex(Some(&outs[index]), 0, first + 1);
                    encoder.setTexture_atIndex(Some([&tex_a, &tex_b][index]), 0);
                    encoder.setSamplerState_atIndex(Some(&sampler), 0);
                }
            }
            let one = |width| MTLSize {
                width,
                height: 1,
                depth: 1,
            };
            encoder.dispatchThreadgroups_threadsPerThreadgroup(one(4), one(64));
        }
        encoder.endEncoding();
        finish(&commands);
        outs.map(|out| {
            let halves = out.contents().cast::<u16>();
            unsafe { std::slice::from_raw_parts(halves.as_ptr(), 2048) }.to_vec()
        })
        .concat()
    });
    let wrote = results[0]
        .chunks(2048)
        .all(|half| half.iter().any(|v| *v != 0));
    if !wrote {
        println!("  the direct run wrote nothing");
    }
    compare(
        "one group shared by two entry points",
        &results[0],
        &results[1],
    ) && wrote
}

pub fn run() {
    let device = MTLCreateSystemDefaultDevice().expect("a Metal device");
    println!(
        "{}: argument buffers tier {}, Apple5 {}, Apple6 {}",
        device.name(),
        device.argumentBuffersSupport().0 + 1,
        device.supportsFamily(MTLGPUFamily::Apple5),
        device.supportsFamily(MTLGPUFamily::Apple6)
    );
    let queue = device.newCommandQueue().unwrap();
    let passed = [fullscreen(&device, &queue), shared_group(&device, &queue)];
    println!("{}", if passed == [true; 2] { "PASS" } else { "FAIL" });
    let beside = std::env::current_exe().unwrap().with_file_name("wgsl");
    if beside.exists() {
        shaders::run(beside.to_str().unwrap());
    }
    println!("DONE");
}
