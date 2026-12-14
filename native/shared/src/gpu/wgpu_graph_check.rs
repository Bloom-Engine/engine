//! Feature `graph-check`, tests only: what wgpu's own usage tracking saw in a
//! frame, for `renderer::graph::check` to compare with the graph's steps.
//!
//! The patched wgpu-core collects it (`bloom_dump`, behind its own feature).
//! Steps are told apart by debug markers in the command stream, which wgpu
//! replays in order together with the passes.

use super::{Buffer, Texture};
use ::wgpu::wgc::bloom_dump;
use std::ops::Range;

#[cfg(target_vendor = "apple")]
type Api = ::wgpu::hal::api::Metal;
#[cfg(not(target_vendor = "apple"))]
type Api = ::wgpu::hal::api::Vulkan;

/// One use of a mip's layers, or of a buffer (mip 0, layer 0).
#[derive(Clone, Debug)]
pub struct Seen {
    /// The same number `texture_id` or `buffer_id` gives.
    pub id: usize,
    pub texture: bool,
    pub label: String,
    pub mip: u32,
    pub layers: Range<u32>,
    /// wgpu's `TextureUses` or `BufferUses` bits (`texture_uses`, `buffer_uses`).
    pub uses: u32,
}

#[derive(Clone, Debug)]
pub enum Event {
    Marker(String),
    RenderPass(Vec<Seen>),
    Dispatch(Vec<Seen>),
    /// A copy or a clear.
    Transfer(Vec<Seen>),
}

pub mod texture_uses {
    pub const COPY_SRC: u32 = 1 << 2;
    pub const COPY_DST: u32 = 1 << 3;
    pub const RESOURCE: u32 = 1 << 4;
    pub const COLOR_TARGET: u32 = 1 << 5;
    pub const DEPTH_STENCIL_READ: u32 = 1 << 6;
    pub const DEPTH_STENCIL_WRITE: u32 = 1 << 7;
    pub const STORAGE_READ_ONLY: u32 = 1 << 8;
    pub const STORAGE_WRITE_ONLY: u32 = 1 << 9;
    pub const STORAGE_READ_WRITE: u32 = 1 << 10;
    pub const STORAGE_ATOMIC: u32 = 1 << 11;
    pub const WRITES: u32 = COPY_DST
        | COLOR_TARGET
        | DEPTH_STENCIL_WRITE
        | STORAGE_WRITE_ONLY
        | STORAGE_READ_WRITE
        | STORAGE_ATOMIC;
}

pub mod buffer_uses {
    pub const COPY_SRC: u32 = 1 << 2;
    pub const COPY_DST: u32 = 1 << 3;
    pub const INDEX: u32 = 1 << 4;
    pub const VERTEX: u32 = 1 << 5;
    pub const UNIFORM: u32 = 1 << 6;
    pub const STORAGE_READ_ONLY: u32 = 1 << 7;
    pub const STORAGE_READ_WRITE: u32 = 1 << 8;
    pub const INDIRECT: u32 = 1 << 9;
    pub const WRITES: u32 = COPY_DST | STORAGE_READ_WRITE;
}

const _: () = {
    use ::wgpu::wgt::{BufferUses as B, TextureUses as T};
    assert!(T::COPY_SRC.bits() as u32 == texture_uses::COPY_SRC);
    assert!(T::RESOURCE.bits() as u32 == texture_uses::RESOURCE);
    assert!(T::COLOR_TARGET.bits() as u32 == texture_uses::COLOR_TARGET);
    assert!(T::DEPTH_STENCIL_WRITE.bits() as u32 == texture_uses::DEPTH_STENCIL_WRITE);
    assert!(T::STORAGE_ATOMIC.bits() as u32 == texture_uses::STORAGE_ATOMIC);
    assert!(B::COPY_SRC.bits() as u32 == buffer_uses::COPY_SRC);
    assert!(B::UNIFORM.bits() as u32 == buffer_uses::UNIFORM);
    assert!(B::INDIRECT.bits() as u32 == buffer_uses::INDIRECT);
};

/// Begins collecting on this thread: a command buffer is replayed on the thread that finishes it.
pub fn start() {
    bloom_dump::start();
}

pub fn stop() {
    bloom_dump::stop();
}

/// What was replayed since `start` or the last `take`.
pub fn take() -> Vec<Event> {
    let seen = |uses: Vec<bloom_dump::Use>| {
        let uses = uses.into_iter().map(|u| Seen {
            id: u.id,
            texture: u.texture,
            label: u.label,
            mip: u.mip,
            layers: u.layers,
            uses: u.uses,
        });
        uses.collect()
    };
    let events = bloom_dump::take().into_iter().map(|event| match event {
        bloom_dump::Event::Marker(text) => Event::Marker(text),
        bloom_dump::Event::RenderPass(uses) => Event::RenderPass(seen(uses)),
        bloom_dump::Event::Dispatch(uses) => Event::Dispatch(seen(uses)),
        bloom_dump::Event::Transfer(uses) => Event::Transfer(seen(uses)),
    });
    events.collect()
}

pub fn texture_id(texture: &Texture) -> usize {
    let hal = unsafe { texture.0.as_hal::<Api>() }.expect("graph-check: the backend's texture");
    &*hal as *const _ as *const () as usize
}

pub fn buffer_id(buffer: &Buffer) -> usize {
    let hal = unsafe { buffer.as_hal::<Api>() }.expect("graph-check: the backend's buffer");
    &*hal as *const _ as *const () as usize
}
