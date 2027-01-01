use crate::audio::SoundData;
#[cfg(feature = "models3d")]
use crate::models::ModelData;
use std::sync::{Mutex, OnceLock};

pub struct StagedTexture {
    pub data: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// Normal maps need `register_texture_kind`'s linear-space + LEADR mip
    /// path at commit time; registering them like albedo (sRGB) visibly
    /// flattens the shading. Set by `load_gltf_staged` from the material's
    /// `normal_texture` references, mirroring `load_gltf_with_textures`.
    pub is_normal: bool,
    /// Whether RGB is display-encoded colour (albedo/emissive/specular
    /// colour) rather than linear material data. This controls mip filtering;
    /// level zero remains unchanged.
    pub is_srgb: bool,
    /// MASK-only texture-space cutoff used to build lower mips whose alpha
    /// stores surviving texel coverage. None preserves ordinary color mips.
    pub alpha_coverage_reference: Option<f32>,
    /// A KTX2 image kept as GPU blocks (`data` is then empty). It uploads
    /// untouched when the adapter has the block format and is decoded at
    /// commit otherwise.
    pub compressed: Option<crate::compressed_texture::CompressedImage>,
    /// Where the image's bytes are, when the load was asked to refer to its
    /// images instead of decoding them (`load_gltf_staged_referenced`, the
    /// world streamer's tiles): `data` is then empty and `compressed` None,
    /// and whoever commits the model reads what it needs from there.
    pub source: Option<StagedImageSource>,
    /// The image is the base colour of an alpha-MASK material. `loadModel`
    /// then never uploads it as blocks: it is decoded, for the coverage mips
    /// (`load_gltf_with_textures`). `loadModelAsync` keeps to that.
    pub feeds_alpha_mask: bool,
}

/// A staged image left in its file: a byte range of `path`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct StagedImageSource {
    pub path: std::path::PathBuf,
    pub offset: u64,
    pub length: u64,
    /// The cook tool's content hash of the image (`extras.bloomContentHash`).
    pub content_hash: Option<u128>,
}

impl StagedTexture {
    /// Create the GPU texture; returns the renderer texture index.
    pub fn register(&self, renderer: &mut crate::renderer::Renderer) -> u32 {
        #[allow(unused_mut)]
        let mut decoded: Option<Vec<u8>> = None;
        if let Some(image) = &self.compressed {
            if let Some(index) =
                renderer.register_texture_compressed(image, self.is_normal, self.is_srgb)
            {
                return index;
            }
            #[cfg(feature = "image-extras")]
            {
                decoded = image.decode_rgba8();
            }
            if decoded.is_none() {
                return 0;
            }
        }
        renderer.register_texture_kind_with_color_space(
            self.width,
            self.height,
            decoded.as_deref().unwrap_or(&self.data),
            self.is_normal,
            self.is_srgb,
            self.alpha_coverage_reference,
        )
    }
}

#[cfg(feature = "models3d")]
pub struct StagedModel {
    pub model: ModelData,
    pub textures: Vec<StagedTexture>,
    /// The file's name, kept only for the diagnostics (renderer/model_cost.rs).
    pub file: Option<std::sync::Arc<str>>,
}

// Thread-safe staging stores using Mutex<Vec<Option<T>>>.
// The lock is only held during insert/remove (microseconds), not during decode.

fn texture_store() -> &'static Mutex<Vec<Option<StagedTexture>>> {
    static INSTANCE: OnceLock<Mutex<Vec<Option<StagedTexture>>>> = OnceLock::new();
    INSTANCE.get_or_init(|| Mutex::new(Vec::new()))
}

#[cfg(feature = "models3d")]
fn model_store() -> &'static Mutex<Vec<Option<StagedModel>>> {
    static INSTANCE: OnceLock<Mutex<Vec<Option<StagedModel>>>> = OnceLock::new();
    INSTANCE.get_or_init(|| Mutex::new(Vec::new()))
}

fn sound_store() -> &'static Mutex<Vec<Option<SoundData>>> {
    static INSTANCE: OnceLock<Mutex<Vec<Option<SoundData>>>> = OnceLock::new();
    INSTANCE.get_or_init(|| Mutex::new(Vec::new()))
}

fn stage_into<T>(store: &Mutex<Vec<Option<T>>>, item: T) -> f64 {
    let mut vec = store.lock().unwrap();
    // Reuse freed slots
    for (i, slot) in vec.iter_mut().enumerate() {
        if slot.is_none() {
            *slot = Some(item);
            return (i + 1) as f64;
        }
    }
    vec.push(Some(item));
    vec.len() as f64
}

fn take_from<T>(store: &Mutex<Vec<Option<T>>>, handle: f64) -> Option<T> {
    let idx = handle as usize;
    if idx == 0 {
        return None;
    }
    let mut vec = store.lock().unwrap();
    if idx > vec.len() {
        return None;
    }
    vec[idx - 1].take()
}

// Public API

/// Decode image bytes (PNG/JPEG/etc) and stage the result. Thread-safe.
pub fn decode_and_stage_texture(file_data: &[u8]) -> f64 {
    let img = match image::load_from_memory(file_data) {
        Ok(img) => img.to_rgba8(),
        Err(_) => return 0.0,
    };
    let width = img.width();
    let height = img.height();
    // Standalone staged textures are albedo-class; nothing routes a normal
    // map through this path (models carry theirs inside StagedModel).
    stage_texture(StagedTexture {
        data: img.into_raw(),
        width,
        height,
        is_normal: false,
        is_srgb: true,
        alpha_coverage_reference: None,
        compressed: None,
        source: None,
        feeds_alpha_mask: false,
    })
}

pub fn stage_texture(tex: StagedTexture) -> f64 {
    stage_into(texture_store(), tex)
}

pub fn take_texture(handle: f64) -> Option<StagedTexture> {
    take_from(texture_store(), handle)
}

#[cfg(feature = "models3d")]
pub fn stage_model(model: StagedModel) -> f64 {
    stage_into(model_store(), model)
}

#[cfg(feature = "models3d")]
pub fn take_model(handle: f64) -> Option<StagedModel> {
    take_from(model_store(), handle)
}

pub fn stage_sound(sound: SoundData) -> f64 {
    stage_into(sound_store(), sound)
}

pub fn take_sound(handle: f64) -> Option<SoundData> {
    take_from(sound_store(), handle)
}
