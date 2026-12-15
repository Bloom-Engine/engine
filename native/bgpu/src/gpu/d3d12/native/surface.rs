//! The window's swap chain: DXGI's flip model (`FLIP_DISCARD`), as wgpu's DX12 has it.
//!
//! - A frame waits for the swap chain's waitable object, so no more frames than
//!   `desired_maximum_frame_latency` are queued, then draws to the buffer DXGI names.
//! - Presenting moves the buffer to COMMON (the layout of presenting) in commands of its own,
//!   submits them, and presents, under the queue's lock: DXGI submits to the queue too.
//! - A new size is `ResizeBuffers` on the same swap chain, once the GPU is idle and the old
//!   buffers are let go: a window has one swap chain. A minimised window (a size of 0) has no
//!   buffers until the next configuration; meanwhile a frame is `Outdated`.
//! - Full screen is the window's: borderless, which the flip model presents to without a
//!   copy. DXGI's own Alt+Enter is off.
//! - HDR is off: the colour space stays sRGB, and no HDR format is offered.
//! - A device that is lost makes the frame after it `Lost`.

use super::core::{lock, must, Com, Core};
use super::device::Shared;
use super::recorder;
use super::{Adapter, Device, Instance, Texture};
use crate::gpu::{
    CompositeAlphaMode, Extent3d, PresentMode, SurfaceCapabilities, SurfaceConfiguration,
    SurfaceTargetUnsafe, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use windows::core::{Interface, BOOL};
use windows::Win32::Foundation::{CloseHandle, HANDLE, HWND, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::WaitForSingleObjectEx;

pub struct Surface<'window> {
    window: HWND,
    factory: Com<IDXGIFactory6>,
    /// Presenting without waiting for the display may tear (`Immediate`).
    tearing: bool,
    /// The swap chain, once configured: kept across configurations, which resize it.
    swap: Mutex<Option<Arc<Swap>>>,
    chain: Mutex<Option<Arc<Chain>>>,
    lives: PhantomData<&'window ()>,
}

// SAFETY: a window's handle, and DXGI objects that are free-threaded.
unsafe impl Send for Surface<'_> {}
unsafe impl Sync for Surface<'_> {}

impl std::fmt::Debug for Surface<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Surface({:?})", self.window.0)
    }
}

/// The DXGI swap chain. Lives as long as one of its buffers or a kept view of one is named.
pub struct Swap {
    raw: Com<IDXGISwapChain3>,
    /// Signalled when a frame may begin.
    waitable: HANDLE,
    /// The flags it was made with: `ResizeBuffers` must be given the same.
    flags: DXGI_SWAP_CHAIN_FLAG,
}

// SAFETY: DXGI objects are free-threaded; the handle is an event's.
unsafe impl Send for Swap {}
unsafe impl Sync for Swap {}

impl std::fmt::Debug for Swap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Swap")
    }
}

impl Drop for Swap {
    fn drop(&mut self) {
        unsafe {
            // Not full screen when it goes, as DXGI wants.
            let _ = self.raw.SetFullscreenState(false, None);
            let _ = CloseHandle(self.waitable);
        }
    }
}

/// A configuration of the swap chain: its buffers, as textures.
struct Chain {
    shared: Arc<Shared>,
    swap: Arc<Swap>,
    images: Vec<Texture>,
    interval: u32,
    present: DXGI_PRESENT,
    /// The device was lost while presenting.
    lost: AtomicBool,
}

impl std::fmt::Debug for Chain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Chain({} buffers)", self.images.len())
    }
}

impl Drop for Chain {
    fn drop(&mut self) {
        // The buffers are let go once the GPU is done with them.
        self.images.clear();
        self.shared.settle();
    }
}

#[derive(Debug)]
pub struct SurfaceTexture {
    pub texture: Texture,
    chain: Arc<Chain>,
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

impl Adapter {
    /// Direct3D 12's queues can all present.
    pub fn is_surface_supported(&self, _surface: &Surface<'_>) -> bool {
        true
    }
}

impl Instance {
    /// # Safety
    /// The window must live, and outlive the surface.
    pub unsafe fn create_surface_unsafe<'window>(
        &self,
        target: SurfaceTargetUnsafe,
    ) -> Result<Surface<'window>, String> {
        use crate::gpu::rwh::RawWindowHandle;
        let loaded = self
            .loaded()
            .ok_or("gpu: no Direct3D 12 on this computer")?;
        let window = match target {
            SurfaceTargetUnsafe::RawHandle {
                raw_window_handle: RawWindowHandle::Win32(window),
                ..
            } => HWND(window.hwnd.get() as *mut _),
            _ => return Err("gpu: Direct3D 12 shows pictures in Win32 windows only".into()),
        };
        let factory = loaded.factory.clone();
        let mut tearing = BOOL(0);
        let asked = unsafe {
            factory.CheckFeatureSupport(
                DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                (&mut tearing as *mut BOOL).cast(),
                std::mem::size_of::<BOOL>() as u32,
            )
        };
        Ok(Surface {
            window,
            factory,
            tearing: asked.is_ok() && tearing.as_bool(),
            swap: Mutex::new(None),
            chain: Mutex::new(None),
            lives: PhantomData,
        })
    }
}

/// The formats offered, sRGB first as wgpu's DX12 offers them.
const FORMATS: [TextureFormat; 6] = [
    TextureFormat::Bgra8UnormSrgb,
    TextureFormat::Bgra8Unorm,
    TextureFormat::Rgba8UnormSrgb,
    TextureFormat::Rgba8Unorm,
    TextureFormat::Rgb10a2Unorm,
    TextureFormat::Rgba16Float,
];

/// The format of the buffers: the flip model has no sRGB buffers, only sRGB views of them.
fn buffer_format(format: TextureFormat) -> DXGI_FORMAT {
    match format {
        TextureFormat::Bgra8UnormSrgb | TextureFormat::Bgra8Unorm => DXGI_FORMAT_B8G8R8A8_UNORM,
        TextureFormat::Rgba8UnormSrgb | TextureFormat::Rgba8Unorm => DXGI_FORMAT_R8G8B8A8_UNORM,
        TextureFormat::Rgb10a2Unorm => DXGI_FORMAT_R10G10B10A2_UNORM,
        TextureFormat::Rgba16Float => DXGI_FORMAT_R16G16B16A16_FLOAT,
        other => panic!("gpu: no swap chain of {other:?}"),
    }
}

/// How long a frame waits for the swap chain before it is a `Timeout`: one second.
const WAIT_LIMIT: u32 = 1000;

impl Surface<'_> {
    pub fn get_capabilities(&self, _adapter: &Adapter) -> SurfaceCapabilities {
        self.capabilities()
    }

    /// As `get_capabilities`, which no adapter changes here (`configure`).
    fn capabilities(&self) -> SurfaceCapabilities {
        let mut present_modes = vec![PresentMode::Fifo];
        if self.tearing {
            present_modes.push(PresentMode::Immediate);
        }
        SurfaceCapabilities {
            formats: FORMATS.to_vec(),
            present_modes,
            alpha_modes: vec![CompositeAlphaMode::Opaque],
            usages: TextureUsages::RENDER_ATTACHMENT
                | TextureUsages::COPY_SRC
                | TextureUsages::COPY_DST,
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

    /// Makes the swap chain, or resizes it.
    pub fn configure(&self, device: &Device, config: &SurfaceConfiguration) {
        let shared = &device.0;
        let core = &shared.core;
        let mut chain = lock(&self.chain);
        // The old buffers must all be let go before the swap chain is resized.
        drop(chain.take());
        shared.settle();
        if config.width == 0 || config.height == 0 {
            return;
        }
        // What WebGPU refuses (`Validation::Full`): an error, and no swap chain until the next
        // configuration; without it, a format not offered still panics (`buffer_format`).
        if shared.errors.full() {
            if let Some(why) = crate::gpu::feature_check::surface(&self.capabilities(), config) {
                return shared.errors.invalid(why);
            }
        }
        let (interval, present) = match config.present_mode {
            PresentMode::Immediate | PresentMode::AutoNoVsync if self.tearing => {
                (0, DXGI_PRESENT_ALLOW_TEARING)
            }
            PresentMode::Immediate | PresentMode::AutoNoVsync | PresentMode::Mailbox => {
                (0, DXGI_PRESENT(0))
            }
            PresentMode::Fifo | PresentMode::FifoRelaxed | PresentMode::AutoVsync => {
                (1, DXGI_PRESENT(0))
            }
        };
        let format = buffer_format(config.format);
        let count = (config.desired_maximum_frame_latency + 1).clamp(2, 16);
        let mut swap = lock(&self.swap);
        let made = match swap.as_ref() {
            Some(old) => {
                let resized = unsafe {
                    old.raw
                        .ResizeBuffers(count, config.width, config.height, format, old.flags)
                };
                match resized {
                    Ok(()) => old.clone(),
                    Err(error) => {
                        // A buffer is still named somewhere: no frames until the next try.
                        eprintln!("gpu surface: the swap chain was not resized: {error}");
                        return;
                    }
                }
            }
            None => match self.make(core, config, format, count) {
                Ok(made) => made,
                Err(error) => {
                    eprintln!("gpu surface: no swap chain {config:?}: {error}");
                    return;
                }
            },
        };
        let latency = config.desired_maximum_frame_latency.clamp(1, 16);
        if let Err(error) = unsafe { made.raw.SetMaximumFrameLatency(latency) } {
            eprintln!("gpu surface: frame latency {latency}: {error}");
        }
        *swap = Some(made.clone());
        let desc = TextureDescriptor {
            label: None,
            size: Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: config.format,
            usage: config.usage,
            view_formats: &[],
        };
        let images = (0..count).map(|index| {
            let raw: ID3D12Resource = must(
                unsafe { made.raw.GetBuffer(index) },
                "a swap chain's buffer",
            );
            // Not this backend's to free, and drawn all over before it is shown.
            let texture = Texture::of(core, raw, 0, Some(made.clone()), &desc);
            texture.take_unzeroed();
            texture
        });
        *chain = Some(Arc::new(Chain {
            shared: shared.clone(),
            images: images.collect(),
            swap: made,
            interval,
            present,
            lost: AtomicBool::new(false),
        }));
    }

    fn make(
        &self,
        core: &Core,
        config: &SurfaceConfiguration,
        format: DXGI_FORMAT,
        count: u32,
    ) -> windows::core::Result<Arc<Swap>> {
        let mut flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
        if self.tearing {
            flags |= DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
        }
        let desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: config.width,
            Height: config.height,
            Format: format,
            Stereo: false.into(),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: count,
            Scaling: DXGI_SCALING_STRETCH,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            AlphaMode: DXGI_ALPHA_MODE_IGNORE,
            Flags: flags.0 as u32,
        };
        let queue = lock(&core.queue);
        let made = unsafe {
            self.factory
                .CreateSwapChainForHwnd(&queue.0, self.window, &desc, None, None)
        }?;
        drop(queue);
        unsafe {
            self.factory
                .MakeWindowAssociation(self.window, DXGI_MWA_NO_ALT_ENTER)
        }?;
        let raw: IDXGISwapChain3 = made.cast()?;
        let waitable = unsafe { raw.GetFrameLatencyWaitableObject() };
        Ok(Arc::new(Swap {
            raw: Com(raw),
            waitable,
            flags,
        }))
    }

    /// The buffer to draw the frame to, once the swap chain lets a frame begin.
    pub fn get_current_texture(&self) -> CurrentSurfaceTexture {
        let Some(chain) = lock(&self.chain).clone() else {
            return CurrentSurfaceTexture::Outdated;
        };
        // Destroyed or lost too: no image is taken that nothing would draw or present.
        if chain.lost.load(Relaxed) || chain.shared.errors.is_lost() {
            return CurrentSurfaceTexture::Lost;
        }
        let waited = unsafe { WaitForSingleObjectEx(chain.swap.waitable, WAIT_LIMIT, true) };
        if waited == WAIT_TIMEOUT {
            return CurrentSurfaceTexture::Timeout;
        }
        if waited != WAIT_OBJECT_0 {
            return CurrentSurfaceTexture::Lost;
        }
        let index = unsafe { chain.swap.raw.GetCurrentBackBufferIndex() };
        SurfaceTexture {
            texture: chain.images[index as usize].clone(),
            chain,
        }
        .into()
    }
}

impl From<SurfaceTexture> for CurrentSurfaceTexture {
    fn from(texture: SurfaceTexture) -> Self {
        Self::Success(texture)
    }
}

impl SurfaceTexture {
    /// After the commands that draw to it are submitted.
    pub fn present(self) {
        let chain = &self.chain;
        let shared = &chain.shared;
        // A lost device submits nothing, so nothing is presented.
        if shared.errors.is_lost() {
            return;
        }
        let mut recorder = shared.recorder();
        recorder.require_whole(&self.texture.raw().state, recorder::COMMON);
        recorder.flush();
        shared.submit(vec![recorder.finish()], Vec::new());
        let presented = {
            let _queue = lock(&shared.core.queue);
            unsafe { chain.swap.raw.Present(chain.interval, chain.present) }
        };
        if presented == DXGI_ERROR_DEVICE_REMOVED || presented == DXGI_ERROR_DEVICE_RESET {
            let why = unsafe { shared.core.raw.GetDeviceRemovedReason() };
            eprintln!("gpu surface: the device was lost while presenting ({why:?})");
            chain.lost.store(true, Relaxed);
            shared.removed("presenting");
            shared.errors.tell();
        }
    }
}
