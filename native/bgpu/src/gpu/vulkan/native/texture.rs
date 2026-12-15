//! Textures and views of them.

use super::core::{lock, Core, Kept};
use super::memory::Allocation;
use super::recorder::ImageState;
use super::surface::Swap;
use crate::gpu::life::Life;
use crate::gpu::vulkan::convert;
use crate::gpu::{
    Extent3d, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
    TextureViewDescriptor, TextureViewDimension,
};
use ash::vk;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Arc, Mutex, Weak};

/// The Vulkan image and its memory, destroyed together.
#[derive(Debug)]
pub struct RawTexture {
    core: Arc<Core>,
    pub raw: vk::Image,
    /// None for an image the swapchain owns.
    allocation: Option<Allocation>,
    pub state: Arc<ImageState>,
    /// Of a swapchain's image: the swapchain, which lives as long as its images are named.
    swap: Option<Arc<Swap>>,
    /// Of a swapchain's image: its whole views by format, made once. The engine asks for one
    /// every frame, and a new view would be a new framebuffer for every pass that draws to it.
    views: Mutex<Vec<(TextureFormat, Kept<RawView>)>>,
    /// Its memory is freed already (`destroy`): the image is never used again, and goes later.
    freed: AtomicBool,
}

impl Drop for RawTexture {
    fn drop(&mut self) {
        self.core.count(|c| &c.textures, -1);
        if self.allocation.is_some() {
            unsafe { self.core.raw.destroy_image(self.raw, None) };
            self.free_memory();
        }
    }
}

impl RawTexture {
    /// Frees its memory, once. Before it drops only for a destroyed texture (`life.rs`), which
    /// nothing uses from then on: Vulkan lets an image and its views outlive its memory if they
    /// are not used.
    fn free_memory(&self) {
        let Some(allocation) = &self.allocation else {
            return;
        };
        if !self.freed.swap(true, Relaxed) {
            lock(&self.core.memory).free(&self.core.raw, allocation);
            self.core
                .count(|c| &c.texture_memory, -(allocation.size as isize));
        }
    }
}

/// Frees a destroyed texture's memory when dropped, from the device's list (`Core::drop_later`).
struct FreeTexture(Arc<RawTexture>);

impl Drop for FreeTexture {
    fn drop(&mut self) {
        self.0.free_memory();
    }
}

#[derive(Debug)]
pub struct RawView {
    core: Arc<Core>,
    pub raw: vk::ImageView,
    pub mips: Range<u32>,
    /// Of a 3D texture: 0..1.
    pub layers: Range<u32>,
    pub format: TextureFormat,
    /// Of the view's first mip.
    pub width: u32,
    pub height: u32,
    /// A kept view of a swapchain's image holds the swapchain as the image does.
    swap: Option<Arc<Swap>>,
}

impl Drop for RawView {
    fn drop(&mut self) {
        // The framebuffers made with it go first.
        lock(&self.core.passes).forget_view(self.raw);
        unsafe { self.core.raw.destroy_image_view(self.raw, None) };
        self.core.count(|c| &c.texture_views, -1);
    }
}

#[derive(Clone, Debug)]
pub struct Texture(Kept<RawTexture>, Arc<Info>);

#[derive(Debug)]
pub(super) struct Info {
    /// False until it is cleared or written all over.
    zeroed: AtomicBool,
    size: Extent3d,
    mips: u32,
    samples: u32,
    dimension: TextureDimension,
    format: TextureFormat,
    usage: TextureUsages,
    /// Destroyed (`destroy`).
    life: Life,
}

/// Part of a texture, or all of it. The same for as long as it lives.
#[derive(Clone, Debug)]
pub struct TextureView(Kept<RawView>, Texture);

impl PartialEq for Texture {
    fn eq(&self, other: &Self) -> bool {
        self.0.same(&other.0)
    }
}
impl Eq for Texture {}

impl PartialEq for TextureView {
    fn eq(&self, other: &Self) -> bool {
        self.0.same(&other.0)
    }
}
impl Eq for TextureView {}

pub fn aspect(format: TextureFormat) -> vk::ImageAspectFlags {
    match (format.has_depth_aspect(), format.has_stencil_aspect()) {
        (true, true) => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        (true, false) => vk::ImageAspectFlags::DEPTH,
        (false, true) => vk::ImageAspectFlags::STENCIL,
        (false, false) => vk::ImageAspectFlags::COLOR,
    }
}

impl Texture {
    /// Not zeroed: that is the caller's.
    /// The usage, the flags and the type Vulkan makes the image of `desc` with.
    fn shape(
        desc: &TextureDescriptor<'_>,
    ) -> (vk::ImageUsageFlags, vk::ImageCreateFlags, vk::ImageType) {
        let attachment = match desc.format.is_depth_stencil_format() {
            true => vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            false => vk::ImageUsageFlags::COLOR_ATTACHMENT,
        };
        // Every image can be copied from and to: uploads, zeroing and readback need it.
        let mut usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        for (ours, theirs) in [
            (TextureUsages::TEXTURE_BINDING, vk::ImageUsageFlags::SAMPLED),
            (TextureUsages::STORAGE_BINDING, vk::ImageUsageFlags::STORAGE),
            (TextureUsages::RENDER_ATTACHMENT, attachment),
        ] {
            if desc.usage.contains(ours) {
                usage |= theirs;
            }
        }
        // A depth texture is read by shaders in the read-only depth layout, which Vulkan
        // allows only for images that can be attached. wgpu adds the usage too.
        if desc.format.is_depth_stencil_format() {
            usage |= attachment;
        }
        let layers = desc.array_layer_count();
        let size = desc.size;
        let mut flags = vk::ImageCreateFlags::empty();
        if desc.dimension == TextureDimension::D2 && layers >= 6 && size.width == size.height {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        if !desc.view_formats.is_empty() {
            flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
        }
        let ty = match desc.dimension {
            TextureDimension::D1 => vk::ImageType::TYPE_1D,
            TextureDimension::D2 => vk::ImageType::TYPE_2D,
            TextureDimension::D3 => vk::ImageType::TYPE_3D,
        };
        (usage, flags, ty)
    }

    /// Why the device cannot make `desc`, if it cannot (`vkGetPhysicalDeviceImageFormatProperties`):
    /// making an image it cannot is undefined, so `create_texture` asks first, with
    /// `Validation::Full`.
    pub(super) fn unmakeable(core: &Core, desc: &TextureDescriptor<'_>) -> Option<String> {
        let (usage, flags, ty) = Self::shape(desc);
        let format = core.depth.try_format(desc.format)?;
        let tiling = vk::ImageTiling::OPTIMAL;
        let instance = &core.loaded.raw;
        let has = unsafe {
            instance.get_physical_device_image_format_properties(
                core.physical,
                format,
                ty,
                tiling,
                usage,
                flags,
            )
        };
        let label = desc.label.unwrap_or("(unlabeled)");
        let has = match has {
            Ok(has) => has,
            Err(error) => {
                let format = desc.format;
                return Some(format!(
                    "texture {label:?}: the device has no {format:?} so: {error}"
                ));
            }
        };
        let size = desc.size;
        let depth = match desc.dimension {
            TextureDimension::D3 => size.depth_or_array_layers,
            _ => 1,
        };
        let samples = convert::samples(desc.sample_count);
        let fits = size.width <= has.max_extent.width
            && size.height <= has.max_extent.height
            && depth <= has.max_extent.depth
            && desc.mip_level_count <= has.max_mip_levels
            && desc.array_layer_count() <= has.max_array_layers
            && has.sample_counts.contains(samples);
        (!fits).then(|| {
            format!(
                "texture {label:?}: past what the device makes of {:?}",
                desc.format
            )
        })
    }

    pub(super) fn new(core: &Arc<Core>, desc: &TextureDescriptor<'_>) -> Self {
        let (usage, flags, ty) = Self::shape(desc);
        let layers = desc.array_layer_count();
        let size = desc.size;
        let info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(ty)
            .format(core.depth.format(desc.format))
            .extent(vk::Extent3D {
                width: size.width,
                height: size.height,
                depth: match desc.dimension {
                    TextureDimension::D3 => size.depth_or_array_layers,
                    _ => 1,
                },
            })
            .mip_levels(desc.mip_level_count)
            .array_layers(layers)
            .samples(convert::samples(desc.sample_count))
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let device = &core.raw;
        let raw = unsafe { device.create_image(&info, None) }
            .unwrap_or_else(|e| panic!("gpu: no image {desc:?}: {e}"));
        let needs = unsafe { device.get_image_memory_requirements(raw) };
        let allocation = lock(&core.memory).allocate(
            device,
            needs,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        );
        unsafe { device.bind_image_memory(raw, allocation.memory, allocation.offset) }
            .expect("gpu: an image's memory");
        Self::of(core, raw, Some(allocation), None, desc)
    }

    /// `allocation`: None for an image that is not this backend's to destroy.
    pub(super) fn of(
        core: &Arc<Core>,
        raw: vk::Image,
        allocation: Option<Allocation>,
        swap: Option<Arc<Swap>>,
        desc: &TextureDescriptor<'_>,
    ) -> Self {
        let layers = desc.array_layer_count();
        let state = ImageState::new(raw, aspect(desc.format), desc.mip_level_count, layers);
        core.count(|c| &c.textures, 1);
        let bytes = allocation.as_ref().map_or(0, |a| a.size as isize);
        core.count(|c| &c.texture_memory, bytes);
        let texture = RawTexture {
            core: core.clone(),
            raw,
            allocation,
            state,
            swap,
            views: Mutex::new(Vec::new()),
            freed: AtomicBool::new(false),
        };
        Self(
            Kept::new(core, texture),
            Arc::new(Info {
                zeroed: AtomicBool::new(false),
                size: desc.size,
                mips: desc.mip_level_count,
                samples: desc.sample_count,
                dimension: desc.dimension,
                format: desc.format,
                usage: desc.usage,
                life: Life::default(),
            }),
        )
    }

    pub(crate) fn life(&self) -> &Life {
        &self.1.life
    }

    /// WebGPU's `destroy`. With `Validation::Full`, its memory is freed once the work submitted so
    /// far is done, and a command buffer that names it is refused (`life.rs`). Without it nothing
    /// is freed early: the memory goes with the last handle. A swapchain's image is the
    /// swapchain's: only marked.
    pub fn destroy(&self) {
        if self.1.life.destroy() && self.0.core().full.load(SeqCst) {
            let core = self.0.core();
            core.drop_later(Box::new(FreeTexture(self.0.shared())));
        }
    }

    #[inline(always)]
    pub(super) fn raw(&self) -> &Kept<RawTexture> {
        &self.0
    }

    /// True once: the caller clears it, or writes all of it.
    pub(super) fn take_unzeroed(&self) -> bool {
        !self.1.zeroed.load(Relaxed) && !self.1.zeroed.swap(true, Relaxed)
    }

    pub(super) fn info(&self) -> Weak<Info> {
        Arc::downgrade(&self.1)
    }

    /// Bytes of device memory.
    pub(super) fn bytes(&self) -> usize {
        self.0.allocation.as_ref().map_or(0, |a| a.size as usize)
    }

    /// Layers of an array or a cube; 1 for a 3D texture.
    pub(super) fn layers(&self) -> u32 {
        self.0.state.layers
    }

    pub fn size(&self) -> Extent3d {
        self.1.size
    }

    pub fn width(&self) -> u32 {
        self.1.size.width
    }

    pub fn height(&self) -> u32 {
        self.1.size.height
    }

    pub fn depth_or_array_layers(&self) -> u32 {
        self.1.size.depth_or_array_layers
    }

    pub fn mip_level_count(&self) -> u32 {
        self.1.mips
    }

    pub fn sample_count(&self) -> u32 {
        self.1.samples
    }

    pub fn dimension(&self) -> TextureDimension {
        self.1.dimension
    }

    pub fn format(&self) -> TextureFormat {
        self.1.format
    }

    pub fn usage(&self) -> TextureUsages {
        self.1.usage
    }

    pub(super) fn mip_size(&self, level: u32) -> Extent3d {
        self.size().mip_level_size(level, self.dimension())
    }

    pub fn as_image_copy(&self) -> crate::gpu::TexelCopyTextureInfo<'_> {
        crate::gpu::TexelCopyTextureInfo {
            texture: self,
            mip_level: 0,
            origin: crate::gpu::Origin3d::ZERO,
            aspect: crate::gpu::TextureAspect::All,
        }
    }

    pub fn create_view(&self, desc: &TextureViewDescriptor<'_>) -> TextureView {
        let info = &*self.1;
        let all_layers = self.layers();
        let mips = desc
            .mip_level_count
            .unwrap_or(info.mips - desc.base_mip_level);
        let layers = desc
            .array_layer_count
            .unwrap_or_else(|| match desc.dimension {
                Some(TextureViewDimension::D2) => 1,
                Some(TextureViewDimension::Cube) => 6,
                _ => all_layers - desc.base_array_layer,
            });
        let dimension = desc.dimension.unwrap_or(match info.dimension {
            TextureDimension::D1 => TextureViewDimension::D1,
            TextureDimension::D2 if layers == 1 => TextureViewDimension::D2,
            TextureDimension::D2 => TextureViewDimension::D2Array,
            TextureDimension::D3 => TextureViewDimension::D3,
        });
        let format = desc.format.unwrap_or(info.format);
        let kept = self.0.swap.is_some()
            && desc.base_mip_level == 0
            && desc.base_array_layer == 0
            && desc.mip_level_count.is_none()
            && desc.array_layer_count.is_none()
            && desc.dimension.is_none()
            && desc.usage.is_none()
            && desc.aspect == crate::gpu::TextureAspect::All;
        if kept {
            let views = lock(&self.0.views);
            if let Some((_, view)) = views.iter().find(|(theirs, _)| *theirs == format) {
                return TextureView(view.clone(), self.clone());
            }
        }
        // One aspect of a depth-stencil format when a shader is to read it.
        let aspects = match desc.aspect {
            crate::gpu::TextureAspect::DepthOnly => vk::ImageAspectFlags::DEPTH,
            crate::gpu::TextureAspect::StencilOnly => vk::ImageAspectFlags::STENCIL,
            _ => aspect(format),
        };
        let core = self.0.core();
        let create = vk::ImageViewCreateInfo::default()
            .image(self.0.raw)
            .view_type(match dimension {
                TextureViewDimension::D1 => vk::ImageViewType::TYPE_1D,
                TextureViewDimension::D2 => vk::ImageViewType::TYPE_2D,
                TextureViewDimension::D2Array => vk::ImageViewType::TYPE_2D_ARRAY,
                TextureViewDimension::Cube => vk::ImageViewType::CUBE,
                TextureViewDimension::CubeArray => vk::ImageViewType::CUBE_ARRAY,
                TextureViewDimension::D3 => vk::ImageViewType::TYPE_3D,
            })
            .format(core.depth.format(format))
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspects)
                    .base_mip_level(desc.base_mip_level)
                    .level_count(mips)
                    .base_array_layer(desc.base_array_layer)
                    .layer_count(layers),
            );
        let raw = unsafe { core.raw.create_image_view(&create, None) }
            .unwrap_or_else(|e| panic!("gpu: no view {desc:?} of {info:?}: {e}"));
        let size = self.mip_size(desc.base_mip_level);
        core.count(|c| &c.texture_views, 1);
        let view = RawView {
            core: core.clone(),
            raw,
            mips: desc.base_mip_level..desc.base_mip_level + mips,
            layers: desc.base_array_layer..desc.base_array_layer + layers,
            format,
            width: size.width,
            height: size.height,
            swap: self.0.swap.clone().filter(|_| kept),
        };
        let view = Kept::new(core, view);
        if kept {
            lock(&self.0.views).push((format, view.clone()));
        }
        TextureView(view, self.clone())
    }
}

impl TextureView {
    #[inline(always)]
    pub(super) fn raw(&self) -> &Kept<RawView> {
        &self.0
    }

    pub fn texture(&self) -> &Texture {
        &self.1
    }

    /// For the tracker: the image and the part of it this view shows.
    pub(super) fn state(&self) -> &Arc<ImageState> {
        &self.1.raw().state
    }
}

impl Info {
    /// As `Texture::take_unzeroed`, for who holds no texture.
    pub(super) fn take_unzeroed(&self) -> bool {
        !self.zeroed.swap(true, Relaxed)
    }
}
