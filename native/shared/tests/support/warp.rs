//! Virtual geometry on WARP, Windows' software Direct3D 12: not run there, as the library's own virtual
//! geometry tests are not (issue 329).

use bloom_shared::gpu;

/// True, after a "skip:" line, where `attach_headless_engine(PRIMARY, ..)` would draw on WARP. Before its first
/// dispatch WARP compiles each traversal pipeline with its own compiler, whose time and memory grow far faster
/// than the shader: on a CI runner a first frame took from 5 minutes to hours and up to 32 GB, twice the
/// runner's memory. Metal (macOS in CI) and every GPU run these tests.
pub fn virtual_geometry_skips() -> bool {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::PRIMARY.with_env(),
        ..bloom_shared::gpu_env::descriptor()
    });
    pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
        .is_ok_and(|adapter| bgpu::test_device::virtual_geometry_skips(&adapter))
}
