//! The Direct3D 12 device every object of the backend holds, and how objects are freed.
//!
//! A command list does not count the objects it names. An object that is dropped goes on the
//! core's list instead of being released; a submission takes the list with it and frees it
//! when the GPU is done (`device.rs`). So recording keeps nothing alive and counts nothing.
//! The same as the Vulkan backend's `core.rs`, which this follows.

use super::descriptors::{CpuHeap, GpuHeap, IndexHeap, SamplerHeap, Slot};
use std::any::Any;
use std::mem::ManuallyDrop;
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex, MutexGuard};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
use windows::Win32::Graphics::Dxgi::IDXGIFactory6;

/// What was dropped and may still be named by commands.
pub type Dropped = Vec<Box<dyn Any + Send>>;

/// A COM object of Direct3D 12 shared between threads. Direct3D 12's objects are free
/// threaded but for command lists and allocators, which are only ever used by one thread at
/// a time here; the `windows` crate marks some of them `Send` only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Com<T>(pub T);
// SAFETY: see above.
unsafe impl<T> Send for Com<T> {}
unsafe impl<T> Sync for Com<T> {}

impl<T> Deref for Com<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        &self.0
    }
}

/// The factory of adapters and swap chains.
pub struct Loaded {
    pub factory: Com<IDXGIFactory6>,
    /// The debug layer is on.
    pub debug: bool,
    /// Devices come from this factory: an Agility SDK named by `BLOOM_D3D12_AGILITY`.
    pub devices: Option<Com<ID3D12DeviceFactory>>,
    /// What the program said at `Instance::new`.
    pub options: crate::gpu::Options,
}

impl Drop for Loaded {
    fn drop(&mut self) {
        if let Some((found, missed)) = crate::gpu::cooked::counts() {
            eprintln!("gpu shaders: {found} from the pack, {missed} cooked in the process");
        }
    }
}

/// Command signatures for indirect commands without root constants. Draws that set naga's
/// constants have theirs per root signature (`indirect.rs`).
pub struct Signatures {
    pub draw: Com<ID3D12CommandSignature>,
    pub draw_indexed: Com<ID3D12CommandSignature>,
    pub dispatch: Com<ID3D12CommandSignature>,
}

pub struct Core {
    /// Holds the factory and the debug layer as long as a device lives.
    #[allow(dead_code)]
    pub loaded: Arc<Loaded>,
    pub raw: Com<ID3D12Device10>,
    /// Direct3D 12 wants one thread at a time on a queue's submissions.
    pub queue: Mutex<Com<ID3D12CommandQueue>>,
    /// Signalled with the number of each submission.
    pub fence: Com<ID3D12Fence>,
    pub rtv: CpuHeap,
    pub dsv: CpuHeap,
    /// Views made for bind groups to copy from.
    pub views: CpuHeap,
    pub gpu_heap: GpuHeap,
    pub samplers: SamplerHeap,
    pub indices: IndexHeap,
    /// A view of nothing, for the elements of an array a group leaves empty.
    pub null_view: Slot,
    pub signatures: Signatures,
    /// What rewrites indirect draws' arguments (`indirect.rs`): set once the device is made.
    pub indirect: std::sync::OnceLock<super::indirect::Fixup>,
    /// The shader model shaders are cooked for (`cook::ShaderModel`).
    pub shader_model: crate::gpu::d3d12::cook::ShaderModel,
    pub counters: crate::gpu::InternalCounters,
    list: Mutex<Dropped>,
    /// The device's owner is gone: what is dropped from now on is released at once.
    closed: AtomicBool,
    /// Encoders and command buffers not submitted. They may name what is on the list.
    pub open: AtomicUsize,
    /// The debug layer's message callback of this device (`adapter.rs`, `listen`), taken back
    /// when the device goes. The layer's report of what is alive when the process ends goes to
    /// every callback still registered, so one left behind by each device dropped repeated it
    /// once a device: 90 copies of one live device's report at the end of the golden suite.
    pub listener: Option<(Com<ID3D12InfoQueue1>, u32)>,
}

impl std::fmt::Debug for Core {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Core")
    }
}

pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

impl Core {
    pub fn new(
        loaded: Arc<Loaded>,
        raw: ID3D12Device10,
        queue: ID3D12CommandQueue,
        fence: ID3D12Fence,
        signatures: Signatures,
        shader_model: crate::gpu::d3d12::cook::ShaderModel,
    ) -> Self {
        let views = CpuHeap::new(&raw, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        let null_view = views.take();
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            ..Default::default()
        };
        unsafe { raw.CreateShaderResourceView(None, Some(&desc), null_view.handle) };
        Self {
            rtv: CpuHeap::new(&raw, D3D12_DESCRIPTOR_HEAP_TYPE_RTV),
            dsv: CpuHeap::new(&raw, D3D12_DESCRIPTOR_HEAP_TYPE_DSV),
            views,
            null_view,
            indices: IndexHeap::new(),
            gpu_heap: GpuHeap::new(&raw),
            samplers: SamplerHeap::new(&raw),
            signatures,
            indirect: std::sync::OnceLock::new(),
            shader_model,
            counters: Default::default(),
            loaded,
            raw: Com(raw),
            queue: Mutex::new(Com(queue)),
            fence: Com(fence),
            list: Mutex::new(Vec::new()),
            closed: AtomicBool::new(false),
            open: AtomicUsize::new(0),
            listener: None,
        }
    }

    /// Everything dropped so far, for a submission to hold until it is done.
    pub fn take(&self) -> Dropped {
        std::mem::take(&mut *lock(&self.list))
    }

    pub fn has_dropped(&self) -> bool {
        !lock(&self.list).is_empty()
    }

    pub fn put_back(&self, mut dropped: Dropped) {
        let mut list = lock(&self.list);
        dropped.append(&mut list);
        *list = dropped;
    }

    /// The GPU is idle and the owner is going: frees the list until nothing new lands on it.
    pub fn close(&self) {
        {
            let _list = lock(&self.list);
            self.closed.store(true, SeqCst);
        }
        loop {
            let dropped = self.take();
            if dropped.is_empty() {
                break;
            }
            drop(dropped);
        }
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        drop(self.take());
        if let Some((queue, cookie)) = self.listener.take() {
            let _ = unsafe { queue.UnregisterMessageCallback(cookie) };
        }
    }
}

/// An object of the backend. Clones are the same object; when the last is dropped it goes on
/// the core's list.
pub struct Kept<T: Send + Sync + 'static>(ManuallyDrop<Arc<T>>, Arc<Core>);

impl<T: Send + Sync + 'static> Kept<T> {
    pub fn new(core: &Arc<Core>, object: T) -> Self {
        Self(ManuallyDrop::new(Arc::new(object)), core.clone())
    }

    pub fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub fn core(&self) -> &Arc<Core> {
        &self.1
    }

    /// The object itself, for what must outlive a lock or a borrow.
    pub fn shared(&self) -> Arc<T> {
        Arc::clone(&self.0)
    }
}

impl<T: Send + Sync + 'static> Clone for Kept<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone(), self.1.clone())
    }
}

impl<T: Send + Sync + 'static> Deref for Kept<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: Send + Sync + std::fmt::Debug + 'static> std::fmt::Debug for Kept<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl<T: Send + Sync + 'static> Drop for Kept<T> {
    fn drop(&mut self) {
        // SAFETY: taken once, here. The last clone only, whichever thread drops it.
        let Some(object) = Arc::into_inner(unsafe { ManuallyDrop::take(&mut self.0) }) else {
            return;
        };
        let mut list = lock(&self.1.list);
        if self.1.closed.load(SeqCst) {
            drop(list);
            drop(object);
        } else {
            list.push(Box::new(object));
        }
    }
}

/// Says what failed, then stops: a Direct3D 12 call that must not fail.
#[track_caller]
pub fn must<T>(result: windows::core::Result<T>, what: &str) -> T {
    result.unwrap_or_else(|error| panic!("gpu: {what}: {error}"))
}
