//! The instance every backend's is wrapped in: `Instance::new` sets the process-wide values of
//! `InstanceDescriptor::options` (`vocab/options.rs`) here, once, before the backend's own
//! `Instance::new`, so that no backend, native or external, can leave them out. Everything else
//! is the backend's, through `Deref`.

#[cfg(all(bloom_d3d12, not(bloom_external)))]
use super::d3d12::native as backend;
#[cfg(bloom_external)]
use super::external::native as backend;
#[cfg(bloom_metal)]
use super::metal::native as backend;
#[cfg(all(bloom_vulkan, not(bloom_external)))]
use super::vulkan::native as backend;
#[cfg(bloom_webgpu)]
use super::webgpu::native as backend;

/// What adapters and surfaces are had from (WebGPU's `GPU`).
pub struct Instance(backend::Instance);

impl Instance {
    pub fn new(desc: super::InstanceDescriptor) -> Self {
        super::vocab::apply_options(&desc.options);
        Self(backend::Instance::new(desc))
    }

    /// Every shader request a pipeline makes from now on goes to `sink`, for `gpu::cook::pack`
    /// to cook offline (`gpu::cook::FolderSink` writes them to a folder). Process-wide, as the
    /// option `shaders.record`: in place of any sink before, for every instance.
    pub fn record_shader_requests(&self, sink: impl super::cook::ShaderRequestSink) {
        super::cooked::record_into(Some(std::sync::Arc::new(sink)));
    }

    /// The shaders of the pipelines made from now on are taken from `pack` where it has them;
    /// the others are cooked in the process and said on stderr, or, if `strict`, are errors.
    /// Process-wide, as the options `shaders.pack` and `shaders.strict`: in place of any pack
    /// before, for every instance. The number of modules in the pack.
    pub fn use_shader_pack(&self, pack: super::cook::ShaderPack, strict: bool) -> usize {
        super::vocab::SHADERS_STRICT.set(Some(strict));
        super::cooked::use_shader_pack(pack.pack)
    }
}

impl std::ops::Deref for Instance {
    type Target = backend::Instance;

    fn deref(&self) -> &backend::Instance {
        &self.0
    }
}

impl std::fmt::Debug for Instance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Instance")
    }
}
