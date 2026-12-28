//! Textures shared between models by content.
//!
//! Models embed their textures, and many embed the same one: the Jonah game's
//! chapters held 41 to 60 % of their texture memory twice or more (a material
//! set used by a village, a harbour and a ship; two sailors with one skin).
//! The cook tool (`bloom-cook glb-compress`) writes the SHA-256 of every KTX2
//! image into its `extras.bloomContentHash`. An image whose hash, and use
//! (normal map, sRGB), the renderer already holds is given that texture slot
//! instead of a new one, and the slot counts the models that hold it: a
//! model's unload frees a shared slot only when no other model holds it.
//! Images without a hash (older files, PNG, alpha-mask variants) load as
//! before, one slot per model.
//!
//! The hash is taken on trust. A tool that changes an image and leaves its hash
//! gets the old picture: `BLOOM_CHECK_TEXTURE_HASHES=1` finds that ([`check_source`]).

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use super::types::{fnv1a_bytes, FNV_OFFSET};
use super::Renderer;

/// Content hash (128 bits), normal map, sRGB, and the model texture size cap
/// it was loaded under (`setMaxTextureSize`): under another cap the same image
/// is another texture.
pub(crate) type SharedTextureKey = (u128, bool, bool, u32);

#[derive(Default)]
pub(crate) struct SharedTextures {
    by_key: HashMap<SharedTextureKey, (u32, u32)>,
    key_of: HashMap<u32, SharedTextureKey>,
    /// Slots the import in progress holds (taken or added), released again
    /// if the import fails.
    importing: Vec<u32>,
    first_new_slot: u32,
}

/// The shared textures one model's import holds, by key (an image repeated
/// in one model is held once).
#[derive(Default)]
pub(crate) struct ModelShares(HashMap<SharedTextureKey, u32>);

/// The key an image is shared by: its content hash, use and size cap. `None` without a
/// hash, and for an image that feeds an alpha mask (it takes the RGBA path).
pub(crate) fn image_key(
    extras: Option<&str>,
    is_normal: bool,
    srgb: bool,
    feeds_alpha_mask: bool,
    cap: u32,
) -> Option<SharedTextureKey> {
    if feeds_alpha_mask {
        return None;
    }
    content_hash(extras).map(|hash| (hash, is_normal, srgb, cap))
}

/// The top-level `bloomContentHash` of an image's `extras` object (32 hex
/// digits), if any. A key of that name nested deeper is not it.
pub(crate) fn content_hash(extras: Option<&str>) -> Option<u128> {
    let bytes = extras?.as_bytes();
    let (mut depth, mut i) = (0usize, 0usize);
    // the string starting at `at` (a quote): its contents and the index after it
    let string = |at: usize| -> Option<(&[u8], usize)> {
        let mut j = at + 1;
        while j < bytes.len() {
            match bytes[j] {
                b'\\' => j += 2,
                b'"' => return Some((&bytes[at + 1..j], j + 1)),
                _ => j += 1,
            }
        }
        None
    };
    while i < bytes.len() {
        match bytes[i] {
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth = depth.saturating_sub(1),
            b'"' => {
                let (text, after) = string(i)?;
                let mut k = after;
                while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                    k += 1;
                }
                let is_key = bytes.get(k) == Some(&b':');
                if depth == 1 && is_key && text == b"bloomContentHash" {
                    k += 1;
                    while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                        k += 1;
                    }
                    if bytes.get(k) != Some(&b'"') {
                        return None;
                    }
                    let (value, _) = string(k)?;
                    if value.len() != 32 {
                        return None;
                    }
                    return u128::from_str_radix(std::str::from_utf8(value).ok()?, 16).ok();
                }
                i = after;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// The images seen by [`check_source`], by content hash.
#[derive(Default)]
struct SourceCheck(HashMap<u128, SeenSource>);

struct SeenSource {
    /// Length and FNV-1a of the encoded bytes.
    print: (usize, u64),
    file: String,
    warned: bool,
}

impl SourceCheck {
    /// Notes an image; the warning if its hash is known with other bytes, once a hash.
    fn note(&mut self, hash: u128, print: (usize, u64), file: &Path) -> Option<String> {
        let seen = self.0.entry(hash).or_insert_with(|| SeenSource {
            print,
            file: file.display().to_string(),
            warned: false,
        });
        if seen.print == print || seen.warned {
            return None;
        }
        seen.warned = true;
        Some(format!(
            "bloom: bloomContentHash {hash:032x} stands for two different images, in {} and in {}: \
             models loaded together show the first one loaded. Write the hash anew when an image \
             changes (bloom-cook glb-compress).",
            seen.file,
            file.display()
        ))
    }
}

fn source_print(bytes: &[u8]) -> (usize, u64) {
    (bytes.len(), fnv1a_bytes(FNV_OFFSET, bytes))
}

/// With `BLOOM_CHECK_TEXTURE_HASHES=1`: warns, once a hash, when an image comes with a content hash
/// already seen on other encoded bytes. What is shown stays the same. `bytes` gives the image
/// as it is in `file`, and is called only with the check on; off, this is one cached flag.
pub(crate) fn check_source<B: AsRef<[u8]>>(
    key: Option<SharedTextureKey>,
    file: &Path,
    bytes: impl FnOnce() -> Option<B>,
) {
    static CHECK: OnceLock<Option<Mutex<SourceCheck>>> = OnceLock::new();
    let check = CHECK.get_or_init(|| {
        let on = std::env::var("BLOOM_CHECK_TEXTURE_HASHES").is_ok_and(|v| v.trim() == "1");
        on.then(Default::default)
    });
    let (Some(check), Some((hash, ..))) = (check, key) else {
        return;
    };
    let Some(bytes) = bytes() else {
        return;
    };
    let print = source_print(bytes.as_ref());
    let warning = check
        .lock()
        .ok()
        .and_then(|mut check| check.note(hash, print, file));
    if let Some(warning) = warning {
        crate::ffi::log_error(&warning);
    }
}

impl Renderer {
    /// The keys of the textures shared now (for a model loading on a thread,
    /// which then need not read those images).
    pub(crate) fn shared_texture_keys(&self) -> std::collections::HashSet<SharedTextureKey> {
        self.shared_textures.by_key.keys().copied().collect()
    }

    /// Whether a texture `key` is shared now.
    pub(crate) fn shared_texture_held(&self, key: SharedTextureKey) -> bool {
        self.shared_textures.by_key.contains_key(&key)
    }

    /// A model's import begins: what it takes is recorded until it ends.
    pub(crate) fn shared_import_begin(&mut self) {
        self.shared_textures.importing.clear();
        self.shared_textures.first_new_slot = self.textures.len() as u32;
    }

    /// A failed import has no model handle to release its textures later.
    pub(crate) fn shared_import_end(&mut self, loaded: bool) {
        let held = std::mem::take(&mut self.shared_textures.importing);
        if !loaded {
            // Slots only append. Shared slots already have a counted hold below.
            for slot in self.shared_textures.first_new_slot..self.textures.len() as u32 {
                if !self.shared_textures.key_of.contains_key(&slot) {
                    self.unload_texture(slot);
                }
            }
            for slot in held {
                self.release_model_texture(slot);
            }
        } else {
            self.note_imported_textures(self.shared_textures.first_new_slot);
        }
    }

    /// The slot holding the texture `key` if one does, held by this model
    /// (once, however often the model uses it).
    pub(crate) fn shared_texture_hold(
        &mut self,
        shares: &mut ModelShares,
        key: Option<SharedTextureKey>,
    ) -> Option<u32> {
        let key = key?;
        if let Some(&slot) = shares.0.get(&key) {
            return Some(slot);
        }
        let slot = self.shared_texture_take(key)?;
        shares.0.insert(key, slot);
        Some(slot)
    }

    /// `slot` was just made for this model's image `key`: others may share it.
    pub(crate) fn shared_texture_register(
        &mut self,
        shares: &mut ModelShares,
        key: Option<SharedTextureKey>,
        slot: u32,
    ) {
        if let Some(key) = key {
            self.shared_texture_add(key, slot);
            shares.0.insert(key, slot);
        }
    }

    /// The slot already holding the texture `key`, now held once more.
    pub(crate) fn shared_texture_take(&mut self, key: SharedTextureKey) -> Option<u32> {
        let (slot, holders) = self.shared_textures.by_key.get_mut(&key)?;
        *holders += 1;
        let slot = *slot;
        self.shared_textures.importing.push(slot);
        Some(slot)
    }

    /// `slot` now holds the texture `key`, for one holder.
    pub(crate) fn shared_texture_add(&mut self, key: SharedTextureKey, slot: u32) {
        if slot == 0 || self.shared_textures.key_of.contains_key(&slot) {
            return;
        }
        self.shared_textures.by_key.insert(key, (slot, 1));
        self.shared_textures.key_of.insert(slot, key);
        self.shared_textures.importing.push(slot);
    }

    /// A model that held `slot` lets it go: the texture is unloaded unless it
    /// is shared and another model still holds it.
    pub fn release_model_texture(&mut self, slot: u32) {
        if let Some(key) = self.shared_textures.key_of.get(&slot).copied() {
            if let Some((_, holders)) = self.shared_textures.by_key.get_mut(&key) {
                if *holders > 1 {
                    *holders -= 1;
                    return;
                }
            }
            self.shared_textures.by_key.remove(&key);
            self.shared_textures.key_of.remove(&slot);
        }
        self.unload_texture(slot);
    }
}

#[cfg(test)]
mod tests {
    use super::{content_hash, source_print, SourceCheck};
    use std::path::Path;

    #[test]
    fn a_hash_left_on_changed_bytes_warns_once() {
        let mut check = SourceCheck::default();
        let mut note = |hash: u128, bytes: &[u8], file: &str| {
            check.note(hash, source_print(bytes), Path::new(file))
        };
        assert_eq!(note(1, b"old", "a.glb"), None);
        assert_eq!(note(1, b"old", "b.glb"), None, "the same image");
        assert_eq!(note(2, b"new", "b.glb"), None, "another hash");
        let warning = note(1, b"new", "c.glb").expect("other bytes, the same length");
        assert!(warning.contains(&format!("{:032x}", 1)));
        assert!(warning.contains("a.glb") && warning.contains("c.glb"));
        assert_eq!(note(1, b"newer", "d.glb"), None, "once a hash");
        assert!(note(2, b"new, longer", "d.glb").is_some());
    }

    #[test]
    fn the_hash_is_read_from_the_extras() {
        let h = "0123456789abcdef0123456789abcdef";
        assert_eq!(
            content_hash(Some(&format!("{{\"bloomContentHash\":\"{h}\"}}"))),
            Some(0x0123456789abcdef0123456789abcdef)
        );
        assert_eq!(
            content_hash(Some(&format!(
                "{{\"a\": 1, \"bloomContentHash\" : \"{h}\" }}"
            ))),
            Some(0x0123456789abcdef0123456789abcdef)
        );
        assert_eq!(content_hash(Some("{\"bloomContentHash\":\"0123\"}")), None);
        assert_eq!(content_hash(Some("{\"other\":1}")), None);
        // only the top level counts, and a value that merely equals the name is not a key
        let nested = format!(
            "{{\"a\":{{\"bloomContentHash\":\"{}\"}},\"bloomContentHash\":\"{h}\"}}",
            "0".repeat(32)
        );
        assert_eq!(
            content_hash(Some(&nested)),
            Some(0x0123456789abcdef0123456789abcdef)
        );
        assert_eq!(
            content_hash(Some(
                "{\"a\":{\"bloomContentHash\":\"0123456789abcdef0123456789abcdef\"}}"
            )),
            None
        );
        assert_eq!(content_hash(Some("{\"x\":\"bloomContentHash\"}")), None);
        assert_eq!(content_hash(None), None);
    }
}
