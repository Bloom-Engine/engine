//! The streamer's workers: everything about a tile that does not need the GPU.

use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

use super::collision::TileCollision;
use super::textures::{SharedTexTable, TexId, TexKey, TexState};
use crate::models::ModelData;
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
    pub streaming: bool,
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
fn prepare_texture(
    texture: &StagedTexture,
    source: &StagedImageSource,
    streaming: bool,
) -> (TexState, u64) {
    if texture.alpha_coverage_reference.is_none() {
        let stream_source = StreamSource {
            path: source.path.clone(),
            offset: source.offset,
            length: source.length,
        };
        if let Some(prepared) = prepare_compressed(&stream_source, streaming) {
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
    match crate::models::decode_image_rgba(&bytes, &name) {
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

/// Everything of `job` that can be done without the renderer.
pub(crate) fn run_job(job: Job, textures: &SharedTexTable) -> Done {
    let started = std::time::Instant::now();
    let mut done = Done {
        tile: job.tile,
        level: job.level,
        generation: job.generation,
        parts: Vec::new(),
        collision: None,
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
                let (state, bytes) = prepare_texture(texture, source, job.streaming);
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
