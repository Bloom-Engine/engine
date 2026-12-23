//! The streamer's workers: everything about a tile that does not need the GPU.

use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

use super::collision::TileCollision;
use super::textures::{SharedTexTable, TexId, TexKey, TexState};
use crate::models::ModelData;
use crate::renderer::material_instancing::{pack_instances, InstanceLod, PackedInstances};
use crate::renderer::texture_streaming::{prepare_compressed, StreamSource};
use crate::staging::{StagedImageSource, StagedTexture};

pub(crate) struct Job {
    pub tile: u32,
    pub level: u8,
    pub generation: u32,
    /// (file, class): class 0 becomes scene nodes, others are drawn by the game.
    pub parts: Vec<(PathBuf, u32)>,
    pub collision: Option<PathBuf>,
    /// Whether KTX2 images are to be streamed (small levels only).
    pub streaming: Option<u32>,
    /// The model texture size cap (`setMaxTextureSize`).
    pub texture_cap: u32,
    /// Instance files (`read_instances`): the file, its class, the class's
    /// thinning, and whether only what the thinning leaves far off is kept
    /// (a far level's).
    pub instances: Vec<(PathBuf, u32, Option<InstanceLod>, bool)>,
}

pub(crate) struct StagedPart {
    pub class: u32,
    pub model: ModelData,
    /// The key of each staged texture (1-based in the meshes' indices);
    /// `None` shows the white texture.
    pub textures: Vec<Option<TexKey>>,
    /// Texture coordinates per metre of each mesh (the mip streamer's
    /// measure), taken here so the frame does not take it.
    pub densities: Vec<f32>,
    /// The scene's geometry key of each mesh, hashed here for the same reason.
    pub geometry_keys: Vec<crate::scene::SceneGeometryKey>,
}

pub(crate) struct Done {
    pub tile: u32,
    pub level: u8,
    pub generation: u32,
    pub parts: Vec<StagedPart>,
    pub collision: Option<TileCollision>,
    /// (class, the instances as they are uploaded)
    pub instances: Vec<(u32, PackedInstances)>,
    pub bytes_read: u64,
    pub millis: f32,
    pub failed: bool,
}

pub(crate) struct Loader {
    jobs: Sender<Job>,
    pub done: Receiver<Done>,
}

fn key_of(texture: &StagedTexture, source: &StagedImageSource) -> TexKey {
    TexKey {
        id: match source.content_hash {
            Some(hash) => TexId::Hash(hash),
            None => TexId::File(source.path.clone(), source.offset),
        },
        is_normal: texture.is_normal,
        srgb: texture.is_srgb,
        coverage: texture.alpha_coverage_reference.map(f32::to_bits),
    }
}

/// Read one image for the texture table. Returns the state and the bytes read.
///
/// The base of an image that feeds an alpha mask (`feeds_alpha_mask`, no coverage reference) is
/// uploaded as blocks here, though `loadModel` decodes it: masked materials never draw it. They
/// draw the variant made for their cutoff, which is decoded below; the base is for the image's
/// other users (blended, or a cutoff of zero), and decoding it would take four times the memory.
fn prepare_texture(
    texture: &StagedTexture,
    source: &StagedImageSource,
    streaming: Option<u32>,
    cap: u32,
) -> (TexState, u64) {
    if texture.alpha_coverage_reference.is_none() {
        let stream_source = StreamSource {
            path: source.path.clone(),
            offset: source.offset,
            length: source.length,
            top_level: 0,
        };
        if let Some(prepared) = prepare_compressed(&stream_source, streaming, cap) {
            let bytes = prepared.upload_bytes() as u64;
            return (TexState::Compressed(prepared), bytes);
        }
    }
    let read = || -> Option<Vec<u8>> {
        use std::io::{Read, Seek, SeekFrom};
        let mut file = std::fs::File::open(&source.path).ok()?;
        file.seek(SeekFrom::Start(source.offset)).ok()?;
        let mut bytes = vec![0u8; usize::try_from(source.length).ok()?];
        file.read_exact(&mut bytes).ok()?;
        Some(bytes)
    };
    let Some(bytes) = read() else {
        return (TexState::Failed, 0);
    };
    let name = source.path.to_string_lossy();
    match crate::models::decode_image_rgba(&bytes, &name, cap) {
        Some((rgba, width, height)) => (
            TexState::Rgba(crate::renderer::texture_store::build_rgba_mip_chain(
                width,
                height,
                &rgba,
                texture.is_normal,
                texture.is_srgb,
                texture.alpha_coverage_reference,
            )),
            bytes.len() as u64,
        ),
        None => (TexState::Failed, 0),
    }
}

/// A tile's instance file: `BINS`, a version (1), a count, then nine floats
/// an instance (position, rotation about Y, scale, tint rgba: the layout of
/// `createInstanceBuffer`), little-endian. Returns the floats.
pub(crate) fn read_instances(bytes: &[u8]) -> Option<Vec<f32>> {
    if bytes.get(0..4)? != b"BINS" || bytes.get(4..8)? != 1u32.to_le_bytes() {
        return None;
    }
    let count = u32::from_le_bytes(bytes.get(8..12)?.try_into().ok()?) as usize;
    let data = bytes.get(12..12 + count.checked_mul(36)?)?;
    Some(
        data.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

/// Everything of `job` that can be done without the renderer.
pub(crate) fn run_job(job: Job, textures: &SharedTexTable) -> Done {
    let started = crate::Instant::now();
    let mut done = Done {
        tile: job.tile,
        level: job.level,
        generation: job.generation,
        parts: Vec::new(),
        collision: None,
        instances: Vec::new(),
        bytes_read: 0,
        millis: 0.0,
        failed: false,
    };
    for (path, class) in &job.parts {
        let staged = std::fs::read(path).ok().and_then(|data| {
            done.bytes_read += data.len() as u64;
            crate::models::load_gltf_staged_referenced(&data, path)
        });
        let Some(staged) = staged else {
            eprintln!(
                "bloom: world stream: cannot load tile part {}",
                path.display()
            );
            done.failed = true;
            continue;
        };
        let mut keys = Vec::with_capacity(staged.textures.len());
        for texture in &staged.textures {
            let Some(source) = &texture.source else {
                // an image with no file of its own (a data: URI): tiles do not carry those
                keys.push(None);
                continue;
            };
            let key = key_of(texture, source);
            let mine = textures.lock().unwrap().hold(&key);
            if mine {
                let (state, bytes) =
                    prepare_texture(texture, source, job.streaming, job.texture_cap);
                done.bytes_read += bytes;
                textures.lock().unwrap().prepared(&key, state);
            }
            keys.push(Some(key));
        }
        let mut densities = Vec::with_capacity(staged.model.meshes.len());
        let mut geometry_keys = Vec::with_capacity(staged.model.meshes.len());
        for mesh in &staged.model.meshes {
            let vertices = mesh.vertices.to_vertices();
            densities.push(crate::renderer::texture_streaming::uv_density(
                &vertices,
                &mesh.indices,
            ));
            geometry_keys.push(crate::scene::SceneGraph::geometry_key_of(
                &vertices,
                &mesh.indices,
            ));
        }
        done.parts.push(StagedPart {
            class: *class,
            model: staged.model,
            textures: keys,
            densities,
            geometry_keys,
        });
    }
    for (path, class, lod, far_only) in &job.instances {
        match std::fs::read(path).ok().and_then(|bytes| {
            done.bytes_read += bytes.len() as u64;
            read_instances(&bytes)
        }) {
            Some(raw) => {
                let count = (raw.len() / 9) as u32;
                done.instances
                    .push((*class, pack_instances(&raw, count, *lod, *far_only)));
            }
            None => eprintln!(
                "bloom: world stream: cannot read instances {}",
                path.display()
            ),
        }
    }
    if let Some(path) = &job.collision {
        done.collision = TileCollision::read(path);
        if done.collision.is_none() {
            eprintln!(
                "bloom: world stream: cannot read collision {}",
                path.display()
            );
        }
    }
    done.millis = started.elapsed().as_secs_f32() * 1000.0;
    done
}

impl Loader {
    /// `None` where threads cannot be started (the web).
    pub fn start(threads: usize, textures: SharedTexTable) -> Option<Self> {
        if cfg!(target_arch = "wasm32") {
            return None;
        }
        let (jobs, inbox) = channel::<Job>();
        let (outbox, done) = channel::<Done>();
        let inbox = Arc::new(Mutex::new(inbox));
        for index in 0..threads.max(1) {
            let (inbox, outbox, textures) = (inbox.clone(), outbox.clone(), textures.clone());
            std::thread::Builder::new()
                .name(format!("bloom-world-stream-{index}"))
                .spawn(move || loop {
                    let job = match inbox.lock().unwrap().recv() {
                        Ok(job) => job,
                        Err(_) => break, // the streamer is gone
                    };
                    if outbox.send(run_job(job, &textures)).is_err() {
                        break;
                    }
                })
                .ok()?;
        }
        Some(Self { jobs, done })
    }

    pub fn submit(&self, job: Job) -> bool {
        self.jobs.send(job).is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_masks_coverage_variant_is_decoded_and_the_images_base_stays_blocks() {
        use crate::compressed_texture::{BlockFormat, CompressedImage};
        let image = CompressedImage {
            format: BlockFormat::Bc7,
            width: 8,
            height: 8,
            srgb: true,
            levels: [8u32, 4, 2, 1]
                .map(|dim| vec![0x40; BlockFormat::Bc7.level_bytes(dim, dim)])
                .to_vec(),
        };
        let bytes = image.to_ktx2().unwrap();
        let path =
            std::env::temp_dir().join(format!("bloom_mask_base_{}.ktx2", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let source = StagedImageSource {
            path: path.clone(),
            offset: 0,
            length: bytes.len() as u64,
            content_hash: Some(1),
        };
        // the two as `stage_image_variants` makes them for an image a mask and another material use
        let staged = |alpha_coverage_reference| StagedTexture {
            data: Vec::new(),
            width: 8,
            height: 8,
            is_normal: false,
            is_srgb: true,
            alpha_coverage_reference,
            compressed: None,
            source: Some(source.clone()),
            feeds_alpha_mask: true,
        };
        let (base, variant) = (staged(None), staged(Some(0.5)));
        let (base_state, _) = prepare_texture(&base, &source, None, 0);
        let (variant_state, _) = prepare_texture(&variant, &source, None, 0);
        // under a size cap both start lower: 4x4 blocks are not cut to 2x2
        let (small_base, _) = prepare_texture(&base, &source, None, 4);
        let (small_variant, _) = prepare_texture(&variant, &source, None, 4);
        let _ = std::fs::remove_file(&path);
        let TexState::Compressed(small_base) = small_base else {
            panic!("the base stays blocks");
        };
        assert_eq!(small_base.upload_bytes(), 3 * 16, "4x4, 2x2 and 1x1");
        assert!(matches!(small_variant, TexState::Rgba(chain) if chain.width == 4));
        assert!(matches!(base_state, TexState::Compressed(_)));
        assert!(matches!(variant_state, TexState::Rgba(_)));
        assert!(key_of(&base, &source) != key_of(&variant, &source));
    }

    #[test]
    fn an_instance_file_is_read_whole_or_not_at_all() {
        let mut bytes = b"BINS".to_vec();
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(2u32.to_le_bytes());
        for v in 0..18 {
            bytes.extend((v as f32 * 0.5).to_le_bytes());
        }
        let floats = read_instances(&bytes).unwrap();
        assert_eq!(floats.len(), 18);
        assert_eq!(floats[17], 8.5);
        assert!(
            read_instances(&bytes[..bytes.len() - 1]).is_none(),
            "cut short"
        );
        bytes[4] = 2;
        assert!(read_instances(&bytes).is_none(), "another version");
        assert!(read_instances(b"BIN").is_none());
    }
}
