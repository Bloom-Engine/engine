//! The window's surface and its swapchain.
//!
//! An image is taken with a fence and waited for, so the passes that draw to it need no
//! semaphore; presenting moves it to the layout for that in commands of its own, which signal
//! the image's semaphore, which the presentation waits for.
//!
//! The swapchain lives as long as one of its images or a kept view of one is named, and the
//! Vulkan surface as long as a swapchain: the engine may hold a view past either.

use super::core::{lock, Loaded};
use super::device::Shared;
use super::{Adapter, Device, Instance, Texture};
use crate::gpu::vulkan::convert;
use crate::gpu::SurfaceTargetUnsafe;
use crate::gpu::{
    CompositeAlphaMode, Extent3d, PresentMode, SurfaceCapabilities, SurfaceConfiguration,
    TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
};
use ash::vk;
use std::ffi::CStr;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, Weak};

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

/// What a swapchain needs for views of its images in another format than its own.
pub const MUTABLE: [&CStr; 3] = [
    ash::khr::swapchain_mutable_format::NAME,
    ash::khr::image_format_list::NAME,
    ash::khr::maintenance2::NAME,
];

/// The device has all of `MUTABLE`, and so, made for an instance with surfaces, has them on.
fn mutable(loaded: &Loaded, physical: vk::PhysicalDevice) -> bool {
    let has =
        unsafe { loaded.raw.enumerate_device_extension_properties(physical) }.unwrap_or_default();
    let named = |name: &&CStr| has.iter().any(|e| e.extension_name_as_c_str() == Ok(*name));
    MUTABLE.iter().all(|name| named(&name))
}

pub struct Surface<'window> {
    window: Arc<Window>,
    chain: Mutex<Option<Arc<Chain>>>,
    /// The swapchain made last, if a name of one of its images keeps it alive: the next is
    /// made from it, since a surface has one swapchain that is not retired.
    last: Mutex<Weak<Swap>>,
    lives: PhantomData<&'window ()>,
}

/// The Vulkan surface. Lives as long as a swapchain made for it.
struct Window {
    loaded: Arc<Loaded>,
    surfaces: ash::khr::surface::Instance,
    raw: vk::SurfaceKHR,
    /// Kept as long as the surface: dropped after it (`Drop` below runs first).
    _kept: Kept,
}

/// What a surface keeps besides its handle: on a Mac, the Metal layer MoltenVK draws to.
#[cfg(target_os = "macos")]
type Kept = Option<raw_window_metal::Layer>;
#[cfg(not(target_os = "macos"))]
type Kept = ();

impl Drop for Window {
    fn drop(&mut self) {
        unsafe { self.surfaces.destroy_surface(self.raw, None) };
    }
}

impl std::fmt::Debug for Surface<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Surface({:?})", self.window.raw)
    }
}

/// The Vulkan swapchain. Lives as long as one of its images or a kept view of one is named:
/// the engine may hold a view past the next configuration, and past the surface.
pub(super) struct Swap {
    core: Arc<super::core::Core>,
    swapchains: ash::khr::swapchain::Device,
    raw: vk::SwapchainKHR,
    /// One for each image: signalled by the commands that end a frame on it, waited for by
    /// its presentation, and in use by the swapchain until the image is taken again.
    drawn: Vec<vk::Semaphore>,
    /// Dropped after the swapchain is destroyed.
    _window: Arc<Window>,
}

impl std::fmt::Debug for Swap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Swap({:?})", self.raw)
    }
}

impl Drop for Swap {
    fn drop(&mut self) {
        // Its presentations must be over, and nothing may use the queue meanwhile.
        let queue = lock(&self.core.queue);
        unsafe {
            let _ = self.core.raw.queue_wait_idle(*queue);
            self.swapchains.destroy_swapchain(self.raw, None);
            for semaphore in &self.drawn {
                self.core.raw.destroy_semaphore(*semaphore, None);
            }
        }
    }
}

/// A swapchain and its images, as textures.
struct Chain {
    shared: Arc<Shared>,
    swap: Arc<Swap>,
    images: Vec<Texture>,
    /// Signalled when an image is taken.
    taken: vk::Fence,
}

impl std::fmt::Debug for Chain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Chain({:?})", self.swap.raw)
    }
}

impl Drop for Chain {
    fn drop(&mut self) {
        // The swapchain goes with the last name of its images (`Swap`).
        self.images.clear();
        self.shared.settle();
        let device = &self.shared.core.raw;
        unsafe {
            device.destroy_fence(self.taken, None);
        }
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

/// The surface of a window of this system; what it must keep goes in `kept`.
#[allow(unused_variables)]
unsafe fn create(
    loaded: &Loaded,
    target: SurfaceTargetUnsafe,
    kept: &mut Kept,
) -> Result<vk::SurfaceKHR, String> {
    #[allow(unused_imports)]
    use crate::gpu::rwh::{RawDisplayHandle as D, RawWindowHandle as W};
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
            let display = display
                .display
                .ok_or("gpu: an X window without its display")?;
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
            let connection = display
                .connection
                .ok_or("gpu: an X window without its connection")?;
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
        // MoltenVK on a Mac: a view of AppKit's has no Metal layer of its own (its `layer` is
        // nil or a plain CALayer, and a surface on it offers no formats). As Bloom's Metal does,
        // the view gets one that follows its size and scale (raw-window-metal), or keeps the
        // CAMetalLayer it has. On the main thread only, as there (raw-window-metal panics
        // elsewhere).
        #[cfg(target_os = "macos")]
        SurfaceTargetUnsafe::RawHandle {
            raw_window_handle: W::AppKit(window),
            ..
        } => {
            let layer = unsafe { raw_window_metal::Layer::from_ns_view(window.ns_view) };
            let info = vk::MetalSurfaceCreateInfoEXT::default().layer(layer.as_ptr().as_ptr() as _);
            let make = ash::ext::metal_surface::Instance::new(entry, instance);
            let made = unsafe { make.create_metal_surface(&info, None) }.map_err(failed);
            *kept = Some(layer);
            made
        }
        #[cfg(target_vendor = "apple")]
        SurfaceTargetUnsafe::CoreAnimationLayer(layer) => {
            let info = vk::MetalSurfaceCreateInfoEXT::default().layer(layer as _);
            let make = ash::ext::metal_surface::Instance::new(entry, instance);
            unsafe { make.create_metal_surface(&info, None) }.map_err(failed)
        }
        _ => Err("gpu: a window this Vulkan backend has no surface for".into()),
    }
}

impl Device {
    /// Framebuffers made since the program began: a test asks whether a steady scene makes
    /// any.
    #[doc(hidden)]
    pub fn framebuffers_made(&self) -> u64 {
        crate::gpu::vulkan::pass::FRAMEBUFFERS_MADE.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl Adapter {
    /// The adapter's queue can show pictures on the surface.
    pub fn is_surface_supported(&self, surface: &Surface<'_>) -> bool {
        self.family()
            .is_some_and(|family| surface.shown_by(self.physical, family))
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
        let mut kept = Kept::default();
        let window = Window {
            raw: unsafe { create(loaded, target, &mut kept) }?,
            surfaces: ash::khr::surface::Instance::new(&loaded.entry, &loaded.raw),
            loaded: loaded.clone(),
            _kept: kept,
        };
        Ok(Surface {
            window: Arc::new(window),
            chain: Mutex::new(None),
            last: Mutex::new(Weak::new()),
            lives: PhantomData,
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
    (
        vk::CompositeAlphaFlagsKHR::OPAQUE,
        CompositeAlphaMode::Opaque,
    ),
    (
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
        CompositeAlphaMode::PreMultiplied,
    ),
    (
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        CompositeAlphaMode::PostMultiplied,
    ),
    (
        vk::CompositeAlphaFlagsKHR::INHERIT,
        CompositeAlphaMode::Inherit,
    ),
];

/// How long the window system has to hand over an image it has named: five seconds.
const FENCE_LIMIT: u64 = 5_000_000_000;

const MODES: [(vk::PresentModeKHR, PresentMode); 4] = [
    (vk::PresentModeKHR::FIFO, PresentMode::Fifo),
    (vk::PresentModeKHR::FIFO_RELAXED, PresentMode::FifoRelaxed),
    (vk::PresentModeKHR::MAILBOX, PresentMode::Mailbox),
    (vk::PresentModeKHR::IMMEDIATE, PresentMode::Immediate),
];

impl Surface<'_> {
    fn modes(&self, physical: vk::PhysicalDevice) -> Vec<vk::PresentModeKHR> {
        unsafe {
            self.window
                .surfaces
                .get_physical_device_surface_present_modes(physical, self.window.raw)
        }
        .unwrap_or_default()
    }

    fn raw_capabilities(&self, physical: vk::PhysicalDevice) -> vk::SurfaceCapabilitiesKHR {
        unsafe {
            self.window
                .surfaces
                .get_physical_device_surface_capabilities(physical, self.window.raw)
        }
        .unwrap_or_default()
    }

    /// The queue family can show pictures on this surface.
    fn shown_by(&self, physical: vk::PhysicalDevice, family: u32) -> bool {
        let surfaces = &self.window.surfaces;
        unsafe { surfaces.get_physical_device_surface_support(physical, family, self.window.raw) }
            .unwrap_or(false)
    }

    /// Formats in the driver's order, of those the engine knows, in sRGB's colour space. None
    /// if the adapter's queue cannot show pictures on this surface.
    pub fn get_capabilities(&self, adapter: &Adapter) -> SurfaceCapabilities {
        self.capabilities(adapter.physical, adapter.family())
    }

    /// As `get_capabilities`, for the device's queue `family` (`configure`).
    fn capabilities(
        &self,
        physical: vk::PhysicalDevice,
        family: Option<u32>,
    ) -> SurfaceCapabilities {
        let shown = family.is_some_and(|family| self.shown_by(physical, family));
        let formats = match shown {
            true => unsafe {
                self.window
                    .surfaces
                    .get_physical_device_surface_formats(physical, self.window.raw)
            }
            .unwrap_or_default(),
            false => Vec::new(),
        };
        let srgb = |f: &&vk::SurfaceFormatKHR| f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR;
        let modes = self.modes(physical);
        let has = self.raw_capabilities(physical);
        let alpha = ALPHA
            .iter()
            .filter(|(theirs, _)| has.supported_composite_alpha.contains(*theirs));
        let present = MODES.iter().filter(|(theirs, _)| modes.contains(theirs));
        // Copies where the surface allows them, as `configure` asks for them.
        let mut usages = TextureUsages::empty();
        let flags = has.supported_usage_flags;
        usages.set(
            TextureUsages::COPY_SRC,
            flags.contains(vk::ImageUsageFlags::TRANSFER_SRC),
        );
        usages.set(
            TextureUsages::COPY_DST,
            flags.contains(vk::ImageUsageFlags::TRANSFER_DST),
        );
        SurfaceCapabilities {
            formats: formats
                .iter()
                .filter(srgb)
                .filter_map(|f| format_of(f.format))
                .collect(),
            present_modes: present.map(|(_, ours)| *ours).collect(),
            alpha_modes: alpha.map(|(_, ours)| *ours).collect(),
            usages: TextureUsages::RENDER_ATTACHMENT | usages,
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
        let mut last = lock(&self.last);
        let before = last.upgrade();
        // What WebGPU refuses (`Validation::Full`): an error, and no swapchain until the next
        // configuration. A surface this device cannot show offers no formats.
        if shared.errors.full() {
            let has = self.capabilities(core.physical, Some(core.family));
            let views = config
                .view_formats
                .iter()
                .any(|view| *view != config.format);
            let refused = crate::gpu::feature_check::surface(&has, config).or_else(|| {
                let mutable = !views || mutable(&self.window.loaded, core.physical);
                let why =
                    "configure: this device has no views of a swapchain's images in another format";
                (!mutable).then(|| why.to_string())
            });
            if let Some(why) = refused {
                return shared.errors.invalid(why);
            }
        }
        assert!(
            self.shown_by(core.physical, core.family),
            "gpu: the device cannot show pictures on this surface"
        );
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
        let alpha = alpha
            .clone()
            .find(|(_, ours)| *ours == wanted_alpha)
            .or(alpha.clone().next());
        let alpha = alpha.map_or(vk::CompositeAlphaFlagsKHR::OPAQUE, |(theirs, _)| *theirs);
        // The size asked for, held to what the surface allows, as wgpu does. Where the window
        // system fixes the size the limits are that size; a minimised window allows only zero.
        let extent = vk::Extent2D {
            width: config
                .width
                .clamp(has.min_image_extent.width, has.max_image_extent.width),
            height: config
                .height
                .clamp(has.min_image_extent.height, has.max_image_extent.height),
        };
        let log = self.window.loaded.options.debug.surface_log;
        if log.unwrap_or(false) {
            eprintln!(
                "gpu surface: asked {}x{}, surface {has:?}",
                config.width, config.height
            );
        }
        // A minimised window has no size and can have no swapchain: there is none until the
        // next configuration, and taking an image says `Outdated` meanwhile.
        let asked = config.width.min(config.height);
        if asked == 0 || extent.width == 0 || extent.height == 0 {
            return;
        }
        // Views in other formats must be announced.
        let mut formats = vec![convert::format(config.format)];
        formats.extend(
            config
                .view_formats
                .iter()
                .map(|format| convert::format(*format)),
        );
        formats.dedup();
        let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&formats);
        let views = formats.len() > 1;
        assert!(
            !views || mutable(&self.window.loaded, core.physical),
            "gpu: this device has no views of a swapchain's images in another format ({:?})",
            config.view_formats
        );
        let most = if has.max_image_count == 0 {
            u32::MAX
        } else {
            has.max_image_count
        };
        let count = (config.desired_maximum_frame_latency + 1).clamp(has.min_image_count, most);
        let transfers = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | (transfers & has.supported_usage_flags);
        let identity = vk::SurfaceTransformFlagsKHR::IDENTITY;
        let mut info = vk::SwapchainCreateInfoKHR::default();
        if views {
            info = info
                .flags(vk::SwapchainCreateFlagsKHR::MUTABLE_FORMAT)
                .push_next(&mut list);
        }
        let info = info
            .surface(self.window.raw)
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
            .old_swapchain(
                before
                    .as_ref()
                    .map_or(vk::SwapchainKHR::null(), |old| old.raw),
            );
        let swapchains = ash::khr::swapchain::Device::new(&self.window.loaded.raw, &core.raw);
        let raw = match unsafe { swapchains.create_swapchain(&info, None) } {
            Ok(raw) => raw,
            // With `Validation::Full` an error, and no swapchain until the next configuration.
            Err(error) if shared.errors.full() => {
                let why = format!("configure: no swapchain {config:?}: {error}");
                return shared.errors.invalid(why);
            }
            Err(error) => panic!("gpu: no swapchain {config:?}: {error}"),
        };
        drop((old, before));
        let images =
            unsafe { swapchains.get_swapchain_images(raw) }.expect("gpu: a swapchain's images");
        let semaphore = vk::SemaphoreCreateInfo::default();
        let drawn = images.iter().map(|_| {
            unsafe { core.raw.create_semaphore(&semaphore, None) }.expect("gpu: a semaphore")
        });
        let swap = Arc::new(Swap {
            drawn: drawn.collect(),
            core: core.clone(),
            swapchains,
            raw,
            _window: self.window.clone(),
        });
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
            let texture = Texture::of(core, image, None, Some(swap.clone()), &desc);
            texture.take_unzeroed();
            texture
        };
        let fence = vk::FenceCreateInfo::default();
        *last = Arc::downgrade(&swap);
        *chain = Some(Arc::new(Chain {
            shared: shared.clone(),
            images: images.into_iter().map(texture).collect(),
            taken: unsafe { core.raw.create_fence(&fence, None) }.expect("gpu: a fence"),
            swap: swap.clone(),
        }));
    }

    /// The image to draw the frame to. Waits until the window system gives one.
    pub fn get_current_texture(&self) -> CurrentSurfaceTexture {
        let mut current = lock(&self.chain);
        let Some(chain) = current.clone() else {
            return CurrentSurfaceTexture::Outdated;
        };
        // Destroyed or lost: no image is taken that nothing would draw or present.
        if chain.shared.errors.is_lost() {
            return CurrentSurfaceTexture::Lost;
        }
        let device = &chain.shared.core.raw;
        let second = 1_000_000_000;
        let none = vk::Semaphore::null();
        let taken = unsafe {
            chain
                .swap
                .swapchains
                .acquire_next_image(chain.swap.raw, second, none, chain.taken)
        };
        let (index, suboptimal) = match taken {
            Ok(taken) => taken,
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => {
                return CurrentSurfaceTexture::Timeout
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return CurrentSurfaceTexture::Outdated,
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                // Not under the surface's lock: the callback may ask for the surface.
                drop(current);
                chain.shared.lost_at("vkAcquireNextImageKHR");
                chain.shared.errors.tell();
                return CurrentSurfaceTexture::Lost;
            }
            Err(_) => return CurrentSurfaceTexture::Lost,
        };
        // The image is named; it is ours when the fence says so. A compositor that never says
        // so, or a lost device, is an error and not a wait without end: the surface is `Lost`
        // and has no swapchain until it is configured again. The fence may still be in use,
        // so it and the swapchain's other objects are left alone (never freed: this is rare).
        let fences = [chain.taken];
        let ours = unsafe { device.wait_for_fences(&fences, true, FENCE_LIMIT) };
        if ours.is_err() {
            eprintln!("gpu surface: image {index} was not handed over in time ({ours:?})");
            *current = None;
            drop(current);
            let shared = chain.shared.clone();
            std::mem::forget(chain);
            if ours == Err(vk::Result::ERROR_DEVICE_LOST) {
                shared.lost_at("vkWaitForFences (an image of the surface)");
                shared.errors.tell();
            }
            return CurrentSurfaceTexture::Lost;
        }
        drop(current);
        let _ = unsafe { device.reset_fences(&fences) };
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
        // Its semaphore would never be signalled: a lost device submits nothing.
        if shared.errors.is_lost() {
            return;
        }
        let mut recorder = shared.recorder();
        recorder.require_whole(&self.texture.raw().state, vk::ImageLayout::PRESENT_SRC_KHR);
        recorder.flush();
        let drawn = chain.swap.drawn[self.index as usize];
        shared.submit_signalling(vec![recorder.finish()], Vec::new(), Some(drawn));
        let (waits, swapchains, indices) = ([drawn], [chain.swap.raw], [self.index]);
        let info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&swapchains)
            .image_indices(&indices);
        let queue = lock(&shared.core.queue);
        // Out of date or lost: the next `get_current_texture` says so.
        let presented = unsafe { chain.swap.swapchains.queue_present(*queue, &info) };
        drop(queue);
        if presented == Err(vk::Result::ERROR_DEVICE_LOST) {
            shared.lost_at("vkQueuePresentKHR");
            shared.errors.tell();
        }
    }
}
