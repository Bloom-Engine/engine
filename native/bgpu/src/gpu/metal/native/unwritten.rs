//! Tests only (feature `unwritten-check`): names the textures a pass can read
//! before anything has written them. They read as zero, which the engine may or
//! may not have meant. Whole textures, not mips or layers, in recording order.

use super::{BindGroup, Texture};
use crate::gpu::metal;
use objc2::rc::Retained;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::{LazyLock, Mutex};

/// By address; an address used again comes with a new texture.
static UNWRITTEN: LazyLock<Mutex<HashMap<usize, String>>> = LazyLock::new(Default::default);
static SAID: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(Default::default);

thread_local! {
    static PASS: RefCell<String> = const { RefCell::new(String::new()) };
}

/// The texture that holds the view's memory.
fn root(texture: &metal::Texture) -> usize {
    use objc2_metal::MTLTexture;
    match texture.parentTexture() {
        Some(parent) => Retained::as_ptr(&parent).cast::<()>() as usize,
        None => std::ptr::from_ref(&**texture).cast::<()>() as usize,
    }
}

pub fn made(texture: &Texture, label: Option<&str>) {
    let size = texture.size();
    let name = format!(
        "{} {}x{}x{} {:?}",
        label.unwrap_or("(no name)"),
        size.width,
        size.height,
        size.depth_or_array_layers,
        texture.format()
    );
    UNWRITTEN.lock().unwrap().insert(root(texture.raw()), name);
}

pub fn pass(label: Option<&str>) {
    PASS.set(label.unwrap_or("(no name)").to_owned());
}

pub fn written(texture: &metal::Texture) {
    UNWRITTEN.lock().unwrap().remove(&root(texture));
}

pub fn read(texture: &metal::Texture, how: &str) {
    if let Some(name) = UNWRITTEN.lock().unwrap().get(&root(texture)) {
        let line = PASS.with_borrow(|pass| format!("unwritten: {name} {how} {pass}"));
        if SAID.lock().unwrap().insert(line.clone()) {
            eprintln!("{line}");
        }
    }
}

/// A group set in a pass: what it samples is read, its storage textures count as written.
pub fn group(group: &BindGroup) {
    group.0.each_texture(|texture, writes| match writes {
        false => read(texture, "bound in"),
        true => written(texture),
    });
}
