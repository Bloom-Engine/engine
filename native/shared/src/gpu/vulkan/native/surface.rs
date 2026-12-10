//! The window's surface and its swapchain.
//!
//! An image is taken with a fence and waited for, so the passes that draw to it need no
//! semaphore; presenting moves it to the layout for that in commands of its own, which signal
//! the semaphore the presentation waits for.

use super::core::{lock, Loaded};
use super::device::Shared;
use super::{Adapter, Device, Instance, Texture};
use crate::gpu::vulkan::convert;
use ::wgpu::{
    CompositeAlphaMode, Extent3d, PresentMode, SurfaceCapabilities, SurfaceConfiguration,
    SurfaceTargetUnsafe, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
};
use ash::vk;
use std::ffi::CStr;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

/// What the instance must have for a surface, besides `VK_KHR_surface`: one of these.
pub fn instance_extensions() -> &'static [&'static CStr] {
    #[cfg(target_os = "windows")]
    return &[ash::khr::win32_surface::NAME];
    #[cfg(target_os = "android")]
    return &[ash::khr::android_surface::NAME];
    #[cfg(target_vendor = "apple")]
    return &[ash::ext::metal_surface::NAME];
    #[cfg(all(unix, not(target_os = "android"), not(target_vendor = "apple")))]
    return &[
        ash::khr::xlib_surface::NAME,
        ash::khr::xcb_surface::NAME,
        ash::khr::wayland_surface::NAME,
    ];
    #[allow(unreachable_code)]
    &[]
}

pub struct Surface<'window> {
    loaded: Arc<Loaded>,
    surfaces: ash::khr::surface::Instance,
    raw: vk::SurfaceKHR,
    chain: Mutex<Option<Arc<Chain>>>,
    window: PhantomData<&'window ()>,
}

impl std::fmt::Debug for Surface<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Surface({:?})", self.raw)
    }
}

/// A swapchain and its images, as textures.
struct Chain {
    shared: Arc<Shared>,
    swapchains: ash::khr::swapchain::Device,
    raw: vk::SwapchainKHR,
    images: Vec<Texture>,
    /// Signalled when an image is taken.
    taken: vk::Fence,
    /// Signalled by the commands that end a frame, waited for by its presentation.
    drawn: vk::Semaphore,
}

impl std::fmt::Debug for Chain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Chain({:?})", self.raw)
    }
}

impl Drop for Chain {
    fn drop(&mut self) {
        // Views of the images go before the swapchain.
        self.images.clear();
        self.shared.settle();
        let device = &self.shared.core.raw;
        unsafe {
            let _ = device.device_wait_idle();
            self.swapchains.destroy_swapchain(self.raw, None);
            device.destroy_fence(self.taken, None);
            device.destroy_semaphore(self.drawn, None);
        }
    }
}

impl Drop for Surface<'_> {
    fn drop(&mut self) {
        lock(&self.chain).take();
        unsafe { self.surfaces.destroy_surface(self.raw, None) };
    }
}

#[derive(Debug)]
pub struct SurfaceTexture {
    pub texture: Texture,
    chain: Arc<Chain>,
    index: u32,
}

#[derive(Debug)]
pub enum CurrentSurfaceTexture {
    Success(SurfaceTexture),
    Suboptimal(SurfaceTexture),
    Timeout,
    Occluded,
    Outdated,
    Lost,
    Validation,
}

/// The surface of a window of this system.
#[allow(unused_variables)]
unsafe fn create(loaded: &Loaded, target: SurfaceTargetUnsafe) -> Result<vk::SurfaceKHR, String> {
    use ::wgpu::rwh::{RawDisplayHandle as D, RawWindowHandle as W};
    let (entry, instance) = (&loaded.entry, &loaded.raw);
    let failed = |error: vk::Result| format!("gpu: no surface: {error}");
    match target {
        #[cfg(target_os = "windows")]
        SurfaceTargetUnsafe::RawHandle {
            raw_window_handle: W::Win32(window),
            ..
        } => {
            let info = vk::Win32SurfaceCreateInfoKHR::default()
                .hinstance(window.hinstance.map_or(0, |h| h.get()) as _)
                .hwnd(window.hwnd.get() as _);
            let make = ash::khr::win32_surface::Instance::new(entry, instance);
            unsafe { make.create_win32_surface(&info, None) }.map_err(failed)
        }
        #[cfg(target_os = "android")]
        SurfaceTargetUnsafe::RawHandle {
            raw_window_handle: W::AndroidNdk(window),
            ..
        } => {
            let info = vk::AndroidSurfaceCreateInfoKHR::default()
                .window(window.a_native_window.as_ptr() as _);
            let make = ash::khr::android_surface::Instance::new(entry, instance);
            unsafe { make.create_android_surface(&info, None) }.map_err(failed)
        }
        #[cfg(all(unix, not(target_os = "android"), not(target_vendor = "apple")))]
        SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: Some(D::Xlib(display)),
            raw_window_handle: W::Xlib(window),
        } => {
            let display = display.display.ok_or("gpu: an X window without its display")?;
            let info = vk::XlibSurfaceCreateInfoKHR::default()
                .dpy(display.as_ptr() as _)
                .window(window.window as _);
            let make = ash::khr::xlib_surface::Instance::new(entry, instance);
            unsafe { make.create_xlib_surface(&info, None) }.map_err(failed)
        }
        #[cfg(all(unix, not(target_os = "android"), not(target_vendor = "apple")))]
        SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: Some(D::Xcb(display)),
            raw_window_handle: W::Xcb(window),
        } => {
            let connection = display.connection.ok_or("gpu: an X window without its connection")?;
            let info = vk::XcbSurfaceCreateInfoKHR::default()
                .connection(connection.as_ptr() as _)
                .window(window.window.get());
            let make = ash::khr::xcb_surface::Instance::new(entry, instance);
            unsafe { make.create_xcb_surface(&info, None) }.map_err(failed)
        }
        #[cfg(all(unix, not(target_os = "android"), not(target_vendor = "apple")))]
        SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: Some(D::Wayland(display)),
            raw_window_handle: W::Wayland(window),
        } => {
            let info = vk::WaylandSurfaceCreateInfoKHR::default()
                .display(display.display.as_ptr() as _)
                .surface(window.surface.as_ptr() as _);
            let make = ash::khr::wayland_surface::Instance::new(entry, instance);
            unsafe { make.create_wayland_surface(&info, None) }.map_err(failed)
        }
        // MoltenVK, for tests on a Mac.
        #[cfg(target_vendor = "apple")]
        SurfaceTargetUnsafe::CoreAnimationLayer(layer) => {
            let info = vk::MetalSurfaceCreateInfoEXT::default().layer(layer as _);
            let make = ash::ext::metal_surface::Instance::new(entry, instance);
            unsafe { make.create_metal_surface(&info, None) }.map_err(failed)
        }
        _ => Err("gpu: a window this Vulkan backend has no surface for".into()),
    }
}

impl Instance {
    /// # Safety
    /// The window must live, and outlive the surface.
    pub unsafe fn create_surface_unsafe<'window>(
        &self,
        target: SurfaceTargetUnsafe,
    ) -> Result<Surface<'window>, String> {
        let loaded = self.loaded().ok_or("gpu: no Vulkan on this computer")?;
        if !loaded.surfaces {
            return Err("gpu: this Vulkan has no surfaces for windows".into());
        }
        Ok(Surface {
            raw: unsafe { create(loaded, target) }?,
            surfaces: ash::khr::surface::Instance::new(&loaded.entry, &loaded.raw),
            loaded: loaded.clone(),
            chain: Mutex::new(None),
            window: PhantomData,
        })
    }
}

fn format_of(format: vk::Format) -> Option<TextureFormat> {
    Some(match format {
        vk::Format::B8G8R8A8_UNORM => TextureFormat::Bgra8Unorm,
        vk::Format::B8G8R8A8_SRGB => TextureFormat::Bgra8UnormSrgb,
        vk::Format::R8G8B8A8_UNORM => TextureFormat::Rgba8Unorm,
        vk::Format::R8G8B8A8_SRGB => TextureFormat::Rgba8UnormSrgb,
        vk::Format::A2B10G10R10_UNORM_PACK32 => TextureFormat::Rgb10a2Unorm,
        vk::Format::R16G16B16A16_SFLOAT => TextureFormat::Rgba16Float,
        _ => return None,
    })
}

const ALPHA: [(vk::CompositeAlphaFlagsKHR, CompositeAlphaMode); 4] = [
    (vk::CompositeAlphaFlagsKHR::OPAQUE, CompositeAlphaMode::Opaque),
    (vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED, CompositeAlphaMode::PreMultiplied),
    (vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED, CompositeAlphaMode::PostMultiplied),
    (vk::CompositeAlphaFlagsKHR::INHERIT, CompositeAlphaMode::Inherit),
];

const MODES: [(vk::PresentModeKHR, PresentMode); 4] = [
    (vk::PresentModeKHR::FIFO, PresentMode::Fifo),
    (vk::PresentModeKHR::FIFO_RELAXED, PresentMode::FifoRelaxed),
    (vk::PresentModeKHR::MAILBOX, PresentMode::Mailbox),
    (vk::PresentModeKHR::IMMEDIATE, PresentMode::Immediate),
];

impl Surface<'_> {
    fn modes(&self, physical: vk::PhysicalDevice) -> Vec<vk::PresentModeKHR> {
        unsafe { self.surfaces.get_physical_device_surface_present_modes(physical, self.raw) }
            .unwrap_or_default()
    }

    fn raw_capabilities(&self, physical: vk::PhysicalDevice) -> vk::SurfaceCapabilitiesKHR {
        unsafe { self.surfaces.get_physical_device_surface_capabilities(physical, self.raw) }
            .unwrap_or_default()
    }

    /// Formats in the driver's order, of those the engine knows, in sRGB's colour space.
    pub fn get_capabilities(&self, adapter: &Adapter) -> SurfaceCapabilities {
        let physical = adapter.physical;
        let formats = unsafe { self.surfaces.get_physical_device_surface_formats(physical, self.raw) }
            .unwrap_or_default();
        let srgb = |f: &&vk::SurfaceFormatKHR| f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR;
        let modes = self.modes(physical);
        let has = self.raw_capabilities(physical);
        let alpha = ALPHA.iter().filter(|(theirs, _)| has.supported_composite_alpha.contains(*theirs));
        let present = MODES.iter().filter(|(theirs, _)| modes.contains(theirs));
        SurfaceCapabilities {
            formats: formats.iter().filter(srgb).filter_map(|f| format_of(f.format)).collect(),
            present_modes: present.map(|(_, ours)| *ours).collect(),
            alpha_modes: alpha.map(|(_, ours)| *ours).collect(),
            usages: TextureUsages::RENDER_ATTACHMENT,
        }
    }

    pub fn get_default_config(
        &self,
        adapter: &Adapter,
        width: u32,
        height: u32,
    ) -> Option<SurfaceConfiguration> {
        Some(SurfaceConfiguration {
            usage: TextureUsages::RENDER_ATTACHMENT,
            format: *self.get_capabilities(adapter).formats.first()?,
            width,
            height,
            present_mode: PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: CompositeAlphaMode::Auto,
            view_formats: Vec::new(),
        })
    }

    /// Makes the swapchain, in place of the one before.
    pub fn configure(&self, device: &Device, config: &SurfaceConfiguration) {
        let shared = &device.0;
        let core = &shared.core;
        let mut chain = lock(&self.chain);
        // The old images' views are the caller's and are gone by now; the old swapchain goes
        // when the new one is made from it.
        shared.settle();
        let old = chain.take();
        let has = self.raw_capabilities(core.physical);
        let modes = self.modes(core.physical);
        let mode = |wanted: &[vk::PresentModeKHR]| {
            let found = wanted.iter().find(|mode| modes.contains(mode));
            *found.unwrap_or(&vk::PresentModeKHR::FIFO)
        };
        use vk::PresentModeKHR as M;
        let present_mode = match config.present_mode {
            PresentMode::AutoVsync => mode(&[M::FIFO_RELAXED, M::FIFO]),
            PresentMode::AutoNoVsync => mode(&[M::IMMEDIATE, M::MAILBOX]),
            PresentMode::Fifo => M::FIFO,
            PresentMode::FifoRelaxed => mode(&[M::FIFO_RELAXED]),
            PresentMode::Immediate => mode(&[M::IMMEDIATE]),
            PresentMode::Mailbox => mode(&[M::MAILBOX]),
        };
        let wanted_alpha = match config.alpha_mode {
            CompositeAlphaMode::Auto => CompositeAlphaMode::Opaque,
            other => other,
        };
        let supported = |(theirs, _): &&(vk::CompositeAlphaFlagsKHR, CompositeAlphaMode)| {
            has.supported_composite_alpha.contains(*theirs)
        };
        let alpha = ALPHA.iter().filter(supported);
        let alpha = alpha.clone().find(|(_, ours)| *ours == wanted_alpha).or(alpha.clone().next());
        let alpha = alpha.map_or(vk::CompositeAlphaFlagsKHR::OPAQUE, |(theirs, _)| *theirs);
        // The surface says its size where the window system fixes it.
        let extent = match has.current_extent.width {
            u32::MAX => vk::Extent2D {
                width: config.width.clamp(has.min_image_extent.width, has.max_image_extent.width),
                height: config
                    .height
                    .clamp(has.min_image_extent.height, has.max_image_extent.height),
            },
            _ => has.current_extent,
        };
        let most = if has.max_image_count == 0 { u32::MAX } else { has.max_image_count };
        let count = (config.desired_maximum_frame_latency + 1).clamp(has.min_image_count, most);
        let transfers = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | (transfers & has.supported_usage_flags);
        let identity = vk::SurfaceTransformFlagsKHR::IDENTITY;
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.raw)
            .min_image_count(count)
            .image_format(convert::format(config.format))
            .image_color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(match has.supported_transforms.contains(identity) {
                true => identity,
                false => has.current_transform,
            })
            .composite_alpha(alpha)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old.as_ref().map_or(vk::SwapchainKHR::null(), |old| old.raw));
        let swapchains = ash::khr::swapchain::Device::new(&self.loaded.raw, &core.raw);
        let raw = unsafe { swapchains.create_swapchain(&info, None) }
            .unwrap_or_else(|error| panic!("gpu: no swapchain {config:?}: {error}"));
        drop(old);
        let images = unsafe { swapchains.get_swapchain_images(raw) }.expect("gpu: a swapchain's images");
        let desc = TextureDescriptor {
            label: None,
            size: Extent3d {
                width: extent.width,
                height: extent.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: config.format,
            usage: config.usage,
            view_formats: &[],
        };
        let texture = |image| {
            // Not this backend's to free, and drawn all over before it is shown.
            let texture = Texture::of(core, image, None, &desc);
            texture.take_unzeroed();
            texture
        };
        let fence = vk::FenceCreateInfo::default();
        let semaphore = vk::SemaphoreCreateInfo::default();
        *chain = Some(Arc::new(Chain {
            shared: shared.clone(),
            images: images.into_iter().map(texture).collect(),
            taken: unsafe { core.raw.create_fence(&fence, None) }.expect("gpu: a fence"),
            drawn: unsafe { core.raw.create_semaphore(&semaphore, None) }.expect("gpu: a semaphore"),
            swapchains,
            raw,
        }));
    }

    /// The image to draw the frame to. Waits until the window system gives one.
    pub fn get_current_texture(&self) -> CurrentSurfaceTexture {
        let Some(chain) = lock(&self.chain).clone() else {
            return CurrentSurfaceTexture::Outdated;
        };
        let device = &chain.shared.core.raw;
        let second = 1_000_000_000;
        let none = vk::Semaphore::null();
        let taken =
            unsafe { chain.swapchains.acquire_next_image(chain.raw, second, none, chain.taken) };
        let (index, suboptimal) = match taken {
            Ok(taken) => taken,
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => return CurrentSurfaceTexture::Timeout,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return CurrentSurfaceTexture::Outdated,
            Err(_) => return CurrentSurfaceTexture::Lost,
        };
        unsafe {
            let fences = [chain.taken];
            let _ = device.wait_for_fences(&fences, true, u64::MAX);
            let _ = device.reset_fences(&fences);
        }
        let texture = SurfaceTexture {
            texture: chain.images[index as usize].clone(),
            chain,
            index,
        };
        match suboptimal {
            true => CurrentSurfaceTexture::Suboptimal(texture),
            false => CurrentSurfaceTexture::Success(texture),
        }
    }
}

impl SurfaceTexture {
    /// After the commands that draw to it are submitted.
    pub fn present(self) {
        let chain = &self.chain;
        let shared = &chain.shared;
        let mut recorder = shared.recorder();
        recorder.require_whole(&self.texture.raw().state, vk::ImageLayout::PRESENT_SRC_KHR);
        recorder.flush();
        shared.submit_signalling(vec![recorder.finish()], Vec::new(), Some(chain.drawn));
        let (waits, swapchains, indices) = ([chain.drawn], [chain.raw], [self.index]);
        let info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&swapchains)
            .image_indices(&indices);
        let queue = lock(&shared.core.queue);
        // Out of date or lost: the next `get_current_texture` says so.
        let _ = unsafe { chain.swapchains.queue_present(*queue, &info) };
    }
}
