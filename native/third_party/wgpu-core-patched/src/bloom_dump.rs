//! Bloom patch, feature `bloom-usage-dump`, tests only: what the usage tracking holds for each
//! render pass, each dispatch and each copy, in the order they are replayed, so a test can compare
//! it with what the caller declared. Markers are the debug markers of the same command stream.
//!
//! A resource is named by the address of its hal object, which `as_hal` also gives the caller.

use alloc::{string::String, vec::Vec};

/// One subresource range as the tracker holds it. For a buffer `mip` is 0 and `layers` is 0..1.
#[derive(Clone, Debug)]
pub struct Use {
    pub id: usize,
    pub texture: bool,
    pub label: String,
    pub mip: u32,
    pub layers: core::ops::Range<u32>,
    /// The bits of `TextureUses` or `BufferUses`.
    pub uses: u32,
}

#[derive(Clone, Debug)]
pub enum Event {
    Marker(String),
    RenderPass(Vec<Use>),
    Dispatch(Vec<Use>),
    /// A copy or a clear.
    Transfer(Vec<Use>),
}

std::thread_local! {
    // per thread: tests run side by side, and a command buffer is replayed on the thread that finishes it
    static EVENTS: core::cell::RefCell<Option<Vec<Event>>> = const { core::cell::RefCell::new(None) };
}

/// Begins collecting on this thread, dropping what was collected.
pub fn start() {
    EVENTS.with(|events| *events.borrow_mut() = Some(Vec::new()));
}

/// What this thread collected since `start`; collecting goes on.
pub fn take() -> Vec<Event> {
    EVENTS.with(|events| events.borrow_mut().as_mut().map(core::mem::take).unwrap_or_default())
}

pub fn stop() {
    EVENTS.with(|events| *events.borrow_mut() = None);
}

pub(crate) fn push(event: impl FnOnce() -> Event) {
    EVENTS.with(|events| {
        if let Some(events) = events.borrow_mut().as_mut() {
            events.push(event());
        }
    });
}

pub(crate) fn buffer(buffer: &crate::resource::Buffer, uses: wgt::BufferUses) -> Use {
    let raw = unsafe { buffer.raw.peek() };
    Use {
        id: raw.map_or(0, |raw| &**raw as *const dyn hal::DynBuffer as *const () as usize),
        texture: false,
        label: buffer.label.clone(),
        mip: 0,
        layers: 0..1,
        uses: uses.bits() as u32,
    }
}

pub(crate) fn texture(
    texture: &crate::resource::Texture,
    mip: u32,
    layers: core::ops::Range<u32>,
    uses: wgt::TextureUses,
) -> Use {
    let raw = unsafe { texture.inner.peek() };
    Use {
        id: raw.map_or(0, |inner| inner.raw() as *const dyn hal::DynTexture as *const () as usize),
        texture: true,
        label: texture.label.clone(),
        mip,
        layers,
        uses: uses.bits() as u32,
    }
}

pub(crate) fn selected<'a>(
    of: &'a crate::resource::Texture,
    selector: &wgt::TextureSelector,
    uses: wgt::TextureUses,
) -> impl Iterator<Item = Use> + 'a {
    let layers = selector.layers.clone();
    selector.mips.clone().map(move |mip| texture(of, mip, layers.clone(), uses))
}
