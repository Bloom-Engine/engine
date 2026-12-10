use crate::pass::{raw, Gpu, Native};
use objc2::rc::autoreleasepool;
use objc2_metal::*;

extern "C" {
    fn thread_selfcounts(kind: u32, buffer: *mut [u64; 2], size: usize) -> i32;
}

fn instructions() -> u64 {
    let mut counts = [0u64; 2];
    assert_eq!(unsafe { thread_selfcounts(1, &mut counts, 16) }, 0);
    counts[0]
}

/// The 10th percentile of 100 runs after 20.
fn measure(mut f: impl FnMut()) -> u64 {
    let mut runs: Vec<u64> = (0..120)
        .map(|_| {
            let before = instructions();
            autoreleasepool(|_| f());
            instructions() - before
        })
        .skip(20)
        .collect();
    runs.sort_unstable();
    runs[10]
}

pub fn run() {
    let gpu = Gpu::new();
    let native = Native::new(&gpu);
    let (a, b, to) = (gpu.picture(), gpu.picture(), gpu.texture());
    let view = to.create_view(&Default::default());
    let binds = [gpu.bind(&a), gpu.bind(&b)];
    let groups = [native.group(&a), native.group(&b)];
    let target = raw(&to);
    let queue = native.device.newCommandQueue().unwrap();
    println!("instructions on the recording thread, record and submit; every draw changes the bind group");
    for (passes, draws) in [(1, 1), (50, 1), (1, 100), (1, 1000)] {
        let wgpu = measure(|| {
            let mut encoder = gpu.encoder();
            for _ in 0..passes {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Default::default(),
                    })],
                    ..Default::default()
                });
                pass.set_pipeline(&gpu.pipeline);
                for draw in 0..draws {
                    pass.set_bind_group(0, &binds[draw % 2], &[]);
                    pass.draw(0..3, 0..1);
                }
            }
            let index = gpu.queue.submit([encoder.finish()]);
            gpu.device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(index),
                    timeout: None,
                })
                .unwrap();
        });
        let direct = measure(|| {
            let commands = queue.commandBufferWithUnretainedReferences().unwrap();
            for _ in 0..passes {
                let pass = native.begin(&commands, &target);
                pass.setRenderPipelineState(&native.pipeline);
                for group in &groups {
                    native.make_resident(&pass, group);
                }
                for draw in 0..draws {
                    unsafe {
                        pass.setFragmentBuffer_offset_atIndex(
                            Some(&groups[draw % 2].arguments),
                            0,
                            0,
                        );
                        pass.drawPrimitives_vertexStart_vertexCount(
                            MTLPrimitiveType::Triangle,
                            0,
                            3,
                        );
                    }
                }
                pass.endEncoding();
            }
            commands.commit();
            commands.waitUntilCompleted();
        });
        println!(
            "{passes:3} passes x {draws:4} draws: wgpu {wgpu:9}  native {direct:9}  ({:.1}x)",
            wgpu as f64 / direct as f64
        );
    }
}
