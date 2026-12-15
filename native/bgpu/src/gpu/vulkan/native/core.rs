//! The Vulkan device every object of the backend holds, and how objects are freed.
//!
//! Vulkan does not count the objects a command buffer names. An object that is dropped goes on
//! the core's list instead of being destroyed; a submission takes the list with it and frees it
//! when the GPU is done (`device.rs`). So recording keeps nothing alive and counts nothing.

use super::memory::Allocator;
use crate::gpu::vulkan::pass::Passes;
use ash::vk;
use std::any::Any;
use std::mem::ManuallyDrop;
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex, MutexGuard};

/// What was dropped and may still be named by commands.
pub type Dropped = Vec<Box<dyn Any + Send>>;

/// The loader and the instance, and the validation layer's messenger if it was asked for.
pub struct Loaded {
    pub entry: ash::Entry,
    pub raw: ash::Instance,
    /// The instance has what a window's surface needs.
    pub surfaces: bool,
    pub debug: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    /// What the program said at `Instance::new`.
    pub options: crate::gpu::Options,
}

/// Validation messages the callback did not show (`adapter.rs`), so they are not invisible.
pub static HIDDEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Drop for Loaded {
    fn drop(&mut self) {
        if let Some((found, missed)) = crate::gpu::cooked::counts() {
            eprintln!("gpu shaders: {found} from the pack, {missed} cooked in the process");
        }
        let hidden = HIDDEN.swap(0, SeqCst);
        if hidden != 0 {
            let kind = "VUID-StandaloneSpirv-None-10684";
            eprintln!("gpu validation: {hidden} messages of {kind} were not shown (naga, wgpu issue 7696)");
        }
        unsafe {
            if let Some((debug, messenger)) = self.debug.take() {
                debug.destroy_debug_utils_messenger(messenger, None);
            }
            self.raw.destroy_instance(None);
        }
    }
}

pub struct Core {
    pub loaded: Arc<Loaded>,
    pub physical: vk::PhysicalDevice,
    pub raw: ash::Device,
    pub family: u32,
    /// A dispatch must not follow a render pass in one command buffer: see `dispatch_apart`.
    pub dispatch_apart: bool,
    /// The formats of WebGPU's "24plus" depth formats on this device, as its adapter chose them.
    pub depth: crate::gpu::vulkan::convert::DepthFormats,
    /// Who zeroes the shaders' workgroup memory: the driver where the device has it on.
    pub zeroing: crate::gpu::vulkan::cook::Zeroing,
    /// Who checks the shaders' buffer and image accesses: the device where it can.
    pub checks: crate::gpu::vulkan::cook::Checks,
    /// Vulkan wants one thread at a time on a queue.
    pub queue: Mutex<vk::Queue>,
    pub memory: Mutex<Allocator>,
    pub passes: Mutex<Passes>,
    pub counters: crate::gpu::InternalCounters,
    /// The calls of `VK_KHR_draw_indirect_count`, when the device was made with
    /// `MULTI_DRAW_INDIRECT_COUNT`. The extension and not Vulkan 1.2's own calls: the instance
    /// is asked for Vulkan 1.1.
    pub draw_count: Option<ash::khr::draw_indirect_count::Device>,
    /// The calls of acceleration structures, when the device was made with
    /// `EXPERIMENTAL_RAY_QUERY` (`rays.rs`).
    pub rays: Option<Rays>,
    list: Mutex<Dropped>,
    /// The device's owner is gone: what is dropped from now on is destroyed at once.
    closed: AtomicBool,
    /// Encoders and command buffers not submitted. They may name what is on the list.
    pub open: AtomicUsize,
    /// The device's `Validation::Full`, for objects that see the core alone (`destroy`). Set with
    /// the device's own (`Device::set_validation`), and as it, never unset.
    pub full: AtomicBool,
}

/// What ray queries need of the device: the extensions' calls, as the instance is asked for
/// Vulkan 1.1 and its own calls come with 1.2.
pub struct Rays {
    pub structures: ash::khr::acceleration_structure::Device,
    pub addresses: ash::khr::buffer_device_address::Device,
    /// What a build's scratch memory is aligned to.
    pub scratch_alignment: u64,
}

impl Core {
    /// The address shaders and builds know `buffer` by. Only on a device with ray queries.
    pub fn address(&self, buffer: vk::Buffer) -> vk::DeviceAddress {
        let rays = self
            .rays
            .as_ref()
            .expect("gpu: addresses on a device with ray queries");
        let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        unsafe { rays.addresses.get_buffer_device_address(&info) }
    }
}

impl std::fmt::Debug for Core {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Core({:?})", self.raw.handle())
    }
}

/// Whether a dispatch gets a command buffer that has held no render pass.
///
/// The Adreno 618 driver of a Pixel 4a (build 85da404, Vulkan 1.1) reads through a null pointer
/// in `vkCmdDispatch` when the command buffer has held a render pass before: every dispatch after
/// the first render pass of a frame, whatever its pipeline and groups (the validation layer has
/// nothing to say about the same commands on other drivers). wgpu never meets it: each of its
/// passes has a command buffer of its own. So for Qualcomm's drivers, all of them until one is
/// known to be free of it. `BGPU_MEASURE_DISPATCH_APART=1` or `=0` decides for any driver, to
/// run this path where it is not needed and to try a driver without it.
fn dispatch_apart(instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    const QUALCOMM: u32 = 0x5143;
    match crate::gpu::measure::var("DISPATCH_APART").as_deref() {
        Some("1") => true,
        Some("0") => false,
        _ => unsafe { instance.get_physical_device_properties(physical) }.vendor_id == QUALCOMM,
    }
}

pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

impl Core {
    pub fn new(
        loaded: Arc<Loaded>,
        physical: vk::PhysicalDevice,
        raw: ash::Device,
        family: u32,
        zeroing: crate::gpu::vulkan::cook::Zeroing,
        checks: crate::gpu::vulkan::cook::Checks,
    ) -> Self {
        let queue = unsafe { raw.get_device_queue(family, 0) };
        Self {
            dispatch_apart: dispatch_apart(&loaded.raw, physical),
            depth: crate::gpu::vulkan::convert::DepthFormats::PREFERRED,
            zeroing,
            checks,
            memory: Mutex::new(Allocator::new(&loaded.raw, physical)),
            passes: Mutex::new(Passes::new(raw.clone())),
            counters: Default::default(),
            draw_count: None,
            rays: None,
            loaded,
            physical,
            raw,
            family,
            queue: Mutex::new(queue),
            list: Mutex::new(Vec::new()),
            closed: AtomicBool::new(false),
            open: AtomicUsize::new(0),
            full: AtomicBool::new(false),
        }
    }

    /// Everything dropped so far, for a submission to hold until it is done.
    pub fn take(&self) -> Dropped {
        std::mem::take(&mut *lock(&self.list))
    }

    /// Dropped as a dropped object is: after the work submitted so far is done, while no encoder
    /// is open (`life.rs`).
    pub fn drop_later(&self, object: Box<dyn Any + Send>) {
        let mut list = lock(&self.list);
        if self.closed.load(SeqCst) {
            drop(list);
            drop(object);
        } else {
            list.push(object);
        }
    }

    pub fn put_back(&self, mut dropped: Dropped) {
        let mut list = lock(&self.list);
        dropped.append(&mut list);
        *list = dropped;
    }

    /// The GPU is idle and the owner is going: frees the list until nothing new lands on it.
    pub fn close(&self) {
        // Under the list's lock, as `Kept` reads it: nothing lands on the list after this.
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
        unsafe {
            let _ = self.raw.device_wait_idle();
            drop(self.take());
            lock(&self.passes).destroy();
            lock(&self.memory).destroy(&self.raw);
            self.raw.destroy_device(None);
        }
    }
}

/// An object of the backend. Clones are the same object; when the last is dropped it goes on the
/// core's list.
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
        // SAFETY: taken once, here.
        // The last clone only, whichever thread drops it.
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
