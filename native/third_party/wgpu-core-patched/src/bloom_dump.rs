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

std::thread_local! {
    static STATES: core::cell::RefCell<Option<Vec<Use>>> = const { core::cell::RefCell::new(None) };
}

/// From now on this thread keeps, after each submit, the state the tracker has every texture of
/// the device in. That is the state the submitted commands leave it in, and so its image layout.
pub fn watch_states() {
    STATES.with(|states| states.borrow_mut().get_or_insert_with(Vec::new).clear());
}

/// The states after this thread's last submit.
pub fn last_states() -> Vec<Use> {
    STATES.with(|states| states.borrow().clone().unwrap_or_default())
}

pub(crate) fn states(all: impl FnOnce() -> Vec<Use>) {
    STATES.with(|states| {
        if let Some(states) = states.borrow_mut().as_mut() {
            *states = all();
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

/// With `BLOOM_WGSL_DUMP_DIR` set: every WGSL text a shader module is created from, one file per
/// different text, named by the text's hash and the first label it came with.
pub(crate) fn shader(label: Option<&str>, code: &str) {
    let Some(dir) = std::env::var_os("BLOOM_WGSL_DUMP_DIR") else {
        return;
    };
    let mut hash = 0xcbf29ce484222325u64;
    for byte in code.bytes() {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
    }
    let dir = std::path::PathBuf::from(dir);
    let _ = std::fs::create_dir_all(&dir);
    let taken = std::fs::read_dir(&dir).into_iter().flatten().flatten();
    let start = alloc::format!("{hash:016x}");
    if taken.map(|file| file.file_name()).any(|name| name.to_string_lossy().starts_with(&start)) {
        return;
    }
    let label: String = label.unwrap_or("unlabeled").chars().map(|c| if c.is_alphanumeric() { c } else { '_' }).collect();
    let _ = std::fs::write(dir.join(alloc::format!("{start}-{label}.wgsl")), code);
}

/// A view's texture (the id `Use` carries), mips and layers, and a number no other view has
/// had, by the address of its backend object.
pub type Viewed = (usize, core::ops::Range<u32>, core::ops::Range<u32>, u64);

static VIEWS_MADE: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

static VIEWS: std::sync::Mutex<Option<std::collections::HashMap<usize, Viewed>>> =
    std::sync::Mutex::new(None);

/// Never forgotten: a later view at the same address takes the entry over.
pub(crate) fn view_made(view: &crate::resource::TextureView) {
    let Some(raw) = (unsafe { view.raw.peek() }) else {
        return;
    };
    let at = &**raw as *const dyn hal::DynTextureView as *const () as usize;
    let of = unsafe { view.parent.inner.peek() };
    let of = of.map_or(0, |inner| inner.raw() as *const dyn hal::DynTexture as *const () as usize);
    let serial = VIEWS_MADE.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    let viewed = (of, view.selector.mips.clone(), view.selector.layers.clone(), serial);
    let mut views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    views.get_or_insert_with(Default::default).insert(at, viewed);
}

/// What the view whose backend object is at `at` shows.
pub fn viewed(at: usize) -> Option<Viewed> {
    let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    views.as_ref().and_then(|views| views.get(&at).cloned())
}
