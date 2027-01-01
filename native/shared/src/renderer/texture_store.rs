//! Game-texture storage on the Renderer: registration (with mip
//! generation), in-place updates, unload (VRAM release + white
//! placeholder), filter selection, and the model GPU-cache eviction
//! hook. Split out of renderer/mod.rs (2000-line file policy); the
//! backing fields (`textures`, `texture_bind_groups`, `texture_sizes`)
//! still live on [`Renderer`].

use super::material_indirection::{ResidentTexture, TextureColorSpace, TextureId, TextureSemantic};
use super::Renderer;
use crate::gpu;
use crate::gpu::util::DeviceExt;

/// What a model's texture is made for: sampling, and the upload. Unit tests
/// also read it back (`texture_levels_for_test`).
#[cfg(not(test))]
const MODEL_TEXTURE_USAGE: gpu::TextureUsages =
    gpu::TextureUsages::TEXTURE_BINDING.union(gpu::TextureUsages::COPY_DST);
#[cfg(test)]
const MODEL_TEXTURE_USAGE: gpu::TextureUsages = gpu::TextureUsages::TEXTURE_BINDING
    .union(gpu::TextureUsages::COPY_DST)
    .union(gpu::TextureUsages::COPY_SRC);

/// Whether a device with `features` takes blocks of `format`.
pub(crate) fn block_format_supported(
    features: gpu::Features,
    format: crate::compressed_texture::BlockFormat,
) -> bool {
    format.texture_format().is_some() && features.contains(format.required_feature())
}

impl Renderer {
    /// Bound the staging memory of an import, which can come before the first frame submits
    /// anything: called after each image it registers (`upload_gate`). Waiting after every image
    /// cost a game's scene switch 130 ms of a model load (M1 Max).
    pub(crate) fn flush_import_uploads(&self) {
        crate::upload_gate::relieve(&self.device, &self.queue);
    }

    fn register_global_texture(
        &mut self,
        view: &gpu::TextureView,
        width: u32,
        height: u32,
        mip_count: u32,
        color_space: TextureColorSpace,
        semantic: TextureSemantic,
        hardware_srgb_decode: bool,
    ) -> TextureId {
        self.material_system
            .indirection
            .register_texture(ResidentTexture {
                view: view.clone(),
                width,
                height,
                mip_count,
                color_space,
                semantic,
                hardware_srgb_decode,
                global_2d: true,
            })
    }

    // (encode_png_simple is defined as a free function below the impl
    // block so it can be reused by other capture paths if needed.)

    pub fn register_texture(&mut self, width: u32, height: u32, data: &[u8]) -> u32 {
        self.register_texture_kind(width, height, data, false)
    }

    /// Single-mip texture for dynamically updated atlases.
    pub fn register_texture_no_mips(&mut self, width: u32, height: u32, data: &[u8]) -> u32 {
        let texture = self.device.create_texture_with_data(
            &self.queue,
            &gpu::TextureDescriptor {
                label: Some("atlas_no_mips"),
                size: gpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format: gpu::TextureFormat::Rgba8Unorm,
                usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            gpu::util::TextureDataOrder::LayerMajor,
            data,
        );
        let view = texture.create_view(&gpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("atlas_bg"),
            layout: &self.texture_bind_group_layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(&view),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let idx = self.texture_bind_groups.len() as u32;
        let global_id = self.register_global_texture(
            &view,
            width,
            height,
            1,
            TextureColorSpace::Srgb,
            TextureSemantic::General,
            false,
        );
        self.texture_bind_groups.push(bind_group);
        self.textures.push(texture);
        self.texture_sizes.push((width, height));
        self.global_texture_ids.push(global_id);
        idx
    }

    /// Rewrite a texture registered from RGBA8 (`register_texture_kind_with_color_space`) with new
    /// texels of the same size, every mip level built again as it was built at load, in place: the
    /// texture, its bind group and its id stay, so what samples it shows the new texels from the
    /// next pass that reads it. False (and nothing written) for another size or an unknown slot.
    pub fn update_texture_rgba8(
        &mut self,
        idx: u32,
        width: u32,
        height: u32,
        data: &[u8],
        is_normal_map: bool,
        srgb_rgb: bool,
    ) -> bool {
        let i = idx as usize;
        if self.texture_sizes.get(i).copied() != Some((width, height))
            || data.len() as u64 != u64::from(width) * u64::from(height) * 4
        {
            return false;
        }
        let chain = build_rgba_mip_chain(width, height, data, is_normal_map, srgb_rgb, None);
        let levels = self.textures[i].mip_level_count().min(chain.mip_count);
        for level in 0..levels {
            let (w, h) = ((width >> level).max(1), (height >> level).max(1));
            let start = chain.offsets[level as usize];
            self.queue.write_texture(
                gpu::TexelCopyTextureInfo {
                    texture: &self.textures[i],
                    mip_level: level,
                    origin: gpu::Origin3d::ZERO,
                    aspect: gpu::TextureAspect::All,
                },
                &chain.data[start..start + (w * h * 4) as usize],
                gpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                gpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }
        self.note_texels_written(idx);
        true
    }

    /// Replace an existing no-mips texture in-place.
    /// Write rows `y..y + rows` of a registered RGBA8 texture (no mips) in place.
    pub fn write_texture_rows(&mut self, idx: u32, width: u32, y: u32, rows: u32, data: &[u8]) {
        let i = idx as usize;
        let Some(&(w, h)) = self.texture_sizes.get(i) else {
            return;
        };
        if w != width || y + rows > h || data.len() as u64 != u64::from(width) * u64::from(rows) * 4
        {
            return;
        }
        self.queue.write_texture(
            gpu::TexelCopyTextureInfo {
                texture: &self.textures[i],
                mip_level: 0,
                origin: gpu::Origin3d { x: 0, y, z: 0 },
                aspect: gpu::TextureAspect::All,
            },
            data,
            gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(rows),
            },
            gpu::Extent3d {
                width,
                height: rows,
                depth_or_array_layers: 1,
            },
        );
        self.note_texels_written(idx);
    }

    pub fn replace_texture_no_mips(&mut self, idx: u32, width: u32, height: u32, data: &[u8]) {
        let i = idx as usize;
        if i >= self.textures.len() {
            return;
        }
        // Same size (the text atlas, every time a glyph is added): write the
        // pixels into the existing texture. Creating a new texture, bind group
        // and global texture id per update churned GPU memory and texture
        // slots every frame text was animating, until an allocation failed
        // (a wgpu validation panic on iOS).
        if self.texture_sizes.get(i).copied() == Some((width, height))
            && data.len() as u64 == u64::from(width) * u64::from(height) * 4
        {
            self.queue.write_texture(
                gpu::TexelCopyTextureInfo {
                    texture: &self.textures[i],
                    mip_level: 0,
                    origin: gpu::Origin3d::ZERO,
                    aspect: gpu::TextureAspect::All,
                },
                data,
                gpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: Some(height),
                },
                gpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            return;
        }
        let texture = self.device.create_texture_with_data(
            &self.queue,
            &gpu::TextureDescriptor {
                label: Some("atlas_replaced"),
                size: gpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format: gpu::TextureFormat::Rgba8Unorm,
                usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            gpu::util::TextureDataOrder::LayerMajor,
            data,
        );
        let view = texture.create_view(&gpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("atlas_replaced_bg"),
            layout: &self.texture_bind_group_layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(&view),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let global_id = self.register_global_texture(
            &view,
            width,
            height,
            1,
            TextureColorSpace::Srgb,
            TextureSemantic::General,
            false,
        );
        if let Some(old_id) = self.global_texture_ids.get(i).copied() {
            self.material_system
                .indirection
                .retire_texture(&self.queue, old_id);
        }
        self.textures[i] = texture;
        self.texture_bind_groups[i] = bind_group;
        self.texture_sizes[i] = (width, height);
        self.texture_means.remove(&idx);
        self.global_texture_ids[i] = global_id;
        self.material_texture_changed(idx);
    }

    /// Register a texture with optional normal-map preprocessing.
    ///
    /// For normal maps (is_normal_map=true), mip chain is built with
    /// vector-space averaging instead of scalar RGB averaging, and
    /// per-mip variance (1 - |vector_avg|²) is baked into the alpha
    /// channel. The shader reads alpha as a Toksvig-style σ² addition
    /// that accumulates normal-direction disagreement across the
    /// footprint the sampler ends up integrating — the simplified
    /// scalar LEADR/LEAN filter. Alpha is unused by glTF normal maps
    /// (they carry (x,y,z) in RGB) so we can safely repurpose it.
    pub fn register_texture_kind(
        &mut self,
        width: u32,
        height: u32,
        data: &[u8],
        is_normal_map: bool,
    ) -> u32 {
        self.register_texture_kind_with_color_space(
            width,
            height,
            data,
            is_normal_map,
            !is_normal_map,
            None,
        )
    }

    /// Kind-aware registration with MASK-only coverage mips. Ordinary color
    /// and normal-map callers retain their exact established chains.
    pub fn register_texture_kind_with_alpha_coverage(
        &mut self,
        width: u32,
        height: u32,
        data: &[u8],
        is_normal_map: bool,
        alpha_coverage_reference: Option<f32>,
    ) -> u32 {
        self.register_texture_kind_with_color_space(
            width,
            height,
            data,
            is_normal_map,
            !is_normal_map,
            alpha_coverage_reference,
        )
    }

    /// Register a decoded material texture while preserving whether its RGB
    /// channels are display-encoded colour or linear material data. glTF
    /// albedo/emissive images need linear-light mip filtering followed by an
    /// sRGB re-encode; roughness/metallic/occlusion images must retain an
    /// ordinary numeric average. Level zero remains byte-identical either way.
    #[doc(hidden)]
    pub fn register_texture_kind_with_color_space(
        &mut self,
        width: u32,
        height: u32,
        data: &[u8],
        is_normal_map: bool,
        srgb_rgb: bool,
        alpha_coverage_reference: Option<f32>,
    ) -> u32 {
        let chain = build_rgba_mip_chain(
            width,
            height,
            data,
            is_normal_map,
            srgb_rgb,
            alpha_coverage_reference,
        );
        self.register_texture_mip_chain(&chain)
    }

    /// Create the texture of a mip chain built by [`build_rgba_mip_chain`]
    /// (which may have run on another thread: the world streamer builds a
    /// tile's chains on its workers so the frame only uploads).
    pub fn register_texture_mip_chain(&mut self, chain: &RgbaMipChain) -> u32 {
        let (width, height, mip_count) = (chain.width, chain.height, chain.mip_count);
        let (mip_data, mip_offsets) = (&chain.data, &chain.offsets);
        let (is_normal_map, srgb_rgb) = (chain.is_normal_map, chain.srgb_rgb);
        let alpha_coverage_reference = chain.alpha_coverage_reference;
        let texture = if mip_count == 1 {
            // Simple path: single mip level, use create_texture_with_data
            self.device.create_texture_with_data(
                &self.queue,
                &gpu::TextureDescriptor {
                    label: Some("registered_texture"),
                    size: gpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: gpu::TextureDimension::D2,
                    format: gpu::TextureFormat::Rgba8Unorm,
                    usage: MODEL_TEXTURE_USAGE,
                    view_formats: &[],
                },
                gpu::util::TextureDataOrder::LayerMajor,
                &mip_data[..((width * height * 4) as usize)],
            )
        } else {
            // Multi-mip path: create texture, upload each level
            let tex = self.device.create_texture(&gpu::TextureDescriptor {
                label: Some("registered_texture"),
                size: gpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: mip_count,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format: gpu::TextureFormat::Rgba8Unorm,
                usage: MODEL_TEXTURE_USAGE,
                view_formats: &[],
            });
            let mut lw = width;
            let mut lh = height;
            for level in 0..mip_count {
                let offset = mip_offsets[level as usize];
                let level_size = (lw * lh * 4) as usize;
                self.queue.write_texture(
                    gpu::TexelCopyTextureInfo {
                        texture: &tex,
                        mip_level: level,
                        origin: gpu::Origin3d::ZERO,
                        aspect: gpu::TextureAspect::All,
                    },
                    &mip_data[offset..offset + level_size],
                    gpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(4 * lw),
                        rows_per_image: Some(lh),
                    },
                    gpu::Extent3d {
                        width: lw,
                        height: lh,
                        depth_or_array_layers: 1,
                    },
                );
                lw = if lw > 1 { lw / 2 } else { 1 };
                lh = if lh > 1 { lh / 2 } else { 1 };
            }
            tex
        };

        let view = texture.create_view(&gpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("texture_bg"),
            layout: &self.texture_bind_group_layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(&view),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        let idx = self.texture_bind_groups.len() as u32;
        let global_id = self.register_global_texture(
            &view,
            width,
            height,
            mip_count,
            if is_normal_map || !srgb_rgb {
                TextureColorSpace::Linear
            } else {
                TextureColorSpace::Srgb
            },
            if is_normal_map {
                TextureSemantic::Normal
            } else if srgb_rgb {
                TextureSemantic::BaseColor
            } else {
                TextureSemantic::MetallicRoughness
            },
            false,
        );
        self.texture_bind_groups.push(bind_group);
        self.textures.push(texture);
        self.texture_sizes.push((width, height));
        self.global_texture_ids.push(global_id);
        self.note_texture_mean(idx, super::instance_emission::chain_mean(chain));
        if alpha_coverage_reference.is_some() && mip_count > 1 {
            self.mask_coverage_texture_count = self.mask_coverage_texture_count.saturating_add(1);
        }
        idx
    }

    pub fn update_texture(&mut self, idx: u32, width: u32, height: u32, data: &[u8]) {
        let i = idx as usize;
        if i >= self.textures.len() {
            return;
        }
        self.queue.write_texture(
            gpu::TexelCopyTextureInfo {
                texture: &self.textures[i],
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            data,
            gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * width),
                rows_per_image: Some(height),
            },
            gpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.note_texels_written(idx);
    }

    pub fn unload_texture(&mut self, idx: u32) {
        // Point the slot at slot 0's 1×1 white texture and its bind group, so
        // the heavyweight texture drops (the backend frees it once the queue
        // is done with it). Shared, not a white texture of its own per slot:
        // on Bloom's Metal each of those counted 128 bytes that never came
        // back, which tests/animation_unload.rs finds after five rounds.
        //
        // Slots are intentionally NOT reused: a stale bind_group_idx
        // held by a scene material renders white rather than ever
        // aliasing a texture loaded later. The retired slot costs a
        // handful of bytes of CPU memory, no GPU memory.
        let i = idx as usize;
        if i == 0 || i >= self.textures.len() {
            return;
        }
        self.forget_streamed_texture(idx);
        if let Some(old_id) = self.global_texture_ids.get(i).copied() {
            self.material_system
                .indirection
                .retire_texture(&self.queue, old_id);
            self.global_texture_ids[i] = TextureId::FALLBACK;
        }
        self.textures[i] = self.textures[0].clone();
        self.texture_bind_groups[i] = self.texture_bind_groups[0].clone();
        self.texture_sizes[i] = (0, 0);
        self.texture_means.remove(&idx);
        self.material_texture_changed(idx);
    }

    /// Drop a model's cached GPU meshes. Must be called when the model is
    /// unloaded: the cache is keyed by handle bits, so without eviction
    /// the buffers leak — and a future model whose handle reuses the slot
    /// would render the stale cached geometry.
    pub fn evict_model_cache(&mut self, handle_bits: u64) {
        self.morph.forget_model(handle_bits);
        if let Some(state) = self
            .cor
            .as_mut()
            .and_then(|s| s.forget(handle_bits).then_some(s))
        {
            let system = &mut self.material_system;
            for cmd in system
                .commands
                .iter_mut()
                .chain(&mut system.translucent_commands)
            {
                if cmd.mesh_handle == handle_bits {
                    cmd.skin = None;
                }
            }
            for slot in &mut self.pt_skin_bgs {
                if slot
                    .as_ref()
                    .is_some_and(|b| b.cor_handle == Some(handle_bits))
                {
                    *slot = None;
                }
            }
            if state.models.is_empty() {
                self.cor = Default::default();
            }
        }
        self.set_model_imposter(handle_bits, 0);
        self.skin_lod.forget_model(handle_bits);
        self.model_joints.remove(&handle_bits);
        self.model_cost.forget(handle_bits);
        if let Some(Some(meshes)) = self.model_gpu_cache.remove(&handle_bits) {
            if meshes.iter().any(|mesh| mesh.strands.is_some()) {
                self.models_seen.cached();
            }
            let mut seen_slices = std::collections::HashSet::new();
            let shared_slices: Vec<_> = meshes
                .iter()
                .filter_map(|mesh| match &mesh.geometry {
                    super::gpu_driven::MeshGeometry::Shared(slice)
                        if seen_slices.insert((slice.vertex_offset, slice.index_offset)) =>
                    {
                        Some(*slice)
                    }
                    super::gpu_driven::MeshGeometry::Shared(_) => None,
                    super::gpu_driven::MeshGeometry::Dedicated { .. } => None,
                })
                .collect();
            for mesh in meshes {
                self.material_system.indirection.retire_cached_mesh(
                    &self.queue,
                    mesh.material_id,
                    mesh.mesh_id,
                    &[mesh.vertex_buffer_view_id, mesh.index_buffer_view_id],
                );
            }
            self.gpu_driven.retire_shared(&self.queue, shared_slices);
        }
        self.model_skinned.remove(&handle_bits);
        self.model_blended.remove(&handle_bits);
        self.model_layered_blended.remove(&handle_bits);
        self.model_refractive.remove(&handle_bits);
        #[cfg(feature = "models3d")]
        self.model_virtual_compatibility_sources
            .remove(&handle_bits);
    }

    pub fn set_texture_filter(&mut self, idx: u32, nearest: bool) {
        let i = idx as usize;
        if i >= self.textures.len() {
            return;
        }
        let view = self.textures[i].create_view(&gpu::TextureViewDescriptor::default());
        let chosen_sampler = if nearest {
            &self.nearest_sampler
        } else {
            &self.sampler
        };
        let bind_group = self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("texture_bg_refiltered"),
            layout: &self.texture_bind_group_layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(&view),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::Sampler(chosen_sampler),
                },
            ],
        });
        self.texture_bind_groups[i] = bind_group;
    }
    /// Returns (bind_group_index, texture_vec_index).
    pub fn create_render_texture(&mut self, width: u32, height: u32) -> (u32, usize) {
        // Preserve the established render-target override contract: the
        // ordinary target must match the surface/composite pipeline format.
        self.create_render_texture_with_format(width, height, self.surface_config.format)
    }

    /// Create a sampleable render attachment with explicit color treatment.
    /// kind 0 = sRGB color, 1 = linear RGBA8 data, 2 = linear RGBA16F.
    pub fn create_render_texture_kind(
        &mut self,
        width: u32,
        height: u32,
        kind: u32,
    ) -> (u32, usize) {
        let format = match kind {
            0 => gpu::TextureFormat::Rgba8UnormSrgb,
            1 => gpu::TextureFormat::Rgba8Unorm,
            2 => gpu::TextureFormat::Rgba16Float,
            _ => gpu::TextureFormat::Rgba8Unorm,
        };
        self.create_render_texture_with_format(width, height, format)
    }

    fn create_render_texture_with_format(
        &mut self,
        width: u32,
        height: u32,
        format: gpu::TextureFormat,
    ) -> (u32, usize) {
        let texture = self.device.create_texture(&gpu::TextureDescriptor {
            label: Some("render_texture"),
            size: gpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format,
            // COPY_SRC so render-target contents are readable (tests,
            // screenshots of offscreen renders).
            usage: gpu::TextureUsages::RENDER_ATTACHMENT
                | gpu::TextureUsages::TEXTURE_BINDING
                | gpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let tex_view = texture.create_view(&gpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("rt_bg"),
            layout: &self.texture_bind_group_layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(&tex_view),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let idx = self.texture_bind_groups.len() as u32;
        let tex_idx = self.textures.len();
        let hardware_srgb_decode = format.is_srgb();
        let global_id = self.register_global_texture(
            &tex_view,
            width,
            height,
            1,
            if hardware_srgb_decode {
                TextureColorSpace::Srgb
            } else {
                TextureColorSpace::Linear
            },
            TextureSemantic::General,
            hardware_srgb_decode,
        );
        self.texture_bind_groups.push(bind_group);
        self.textures.push(texture);
        self.texture_sizes.push((width, height));
        self.global_texture_ids.push(global_id);
        (idx, tex_idx)
    }

    /// Q1: Get a reference to an internal texture by index.
    /// The texture in `slot` as (format, width, height, every level's bytes,
    /// rows tightly packed, in blocks for a block format). Unit tests only.
    #[cfg(test)]
    pub(crate) fn texture_levels_for_test(
        &self,
        slot: u32,
    ) -> (gpu::TextureFormat, u32, u32, Vec<Vec<u8>>) {
        let texture = &self.textures[slot as usize];
        let format = texture.format();
        let (bw, bh) = format.block_dimensions();
        let block = format.block_copy_size(None).unwrap_or(4);
        let mut levels = Vec::new();
        for level in 0..texture.mip_level_count() {
            let w = (texture.width() >> level).max(1);
            let h = (texture.height() >> level).max(1);
            let (cols, rows) = (w.div_ceil(bw), h.div_ceil(bh));
            let row = cols * block;
            let padded = row.div_ceil(256) * 256;
            let buffer = self.device.create_buffer(&gpu::BufferDescriptor {
                label: Some("texture_levels_for_test"),
                size: u64::from(padded * rows),
                usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = self
                .device
                .create_command_encoder(&gpu::CommandEncoderDescriptor { label: None });
            encoder.copy_texture_to_buffer(
                gpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: level,
                    origin: gpu::Origin3d::ZERO,
                    aspect: gpu::TextureAspect::All,
                },
                gpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: gpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded),
                        rows_per_image: Some(rows),
                    },
                },
                gpu::Extent3d {
                    width: cols * bw,
                    height: rows * bh,
                    depth_or_array_layers: 1,
                },
            );
            self.queue.submit(std::iter::once(encoder.finish()));
            let slice = buffer.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(gpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
            let _ = self.device.poll(gpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            rx.recv().unwrap().expect("maps");
            let mapped = slice.get_mapped_range();
            let mut bytes = Vec::with_capacity((row * rows) as usize);
            for r in 0..rows as usize {
                let start = r * padded as usize;
                bytes.extend_from_slice(&mapped[start..start + row as usize]);
            }
            drop(mapped);
            buffer.unmap();
            levels.push(bytes);
        }
        (format, texture.width(), texture.height(), levels)
    }

    pub fn get_texture_ref(&self, index: usize) -> Option<&gpu::Texture> {
        self.textures.get(index)
    }
}

impl Renderer {
    /// Derive a cooked texture package request from this renderer's accepted
    /// device features. Callers provide only the logical ID and desired
    /// quality; platform and portable fallback policy remain renderer-owned.
    #[cfg(all(feature = "image-extras", not(target_arch = "wasm32")))]
    pub fn cooked_texture_store_request(
        &self,
        logical_id: impl Into<String>,
        quality: &str,
    ) -> Result<
        crate::cooked_texture_store::CookedTextureStoreRequest,
        crate::cooked_texture_store::CookedTextureStoreError,
    > {
        crate::cooked_texture_store::CookedTextureStoreRequest::for_device(
            logical_id,
            quality,
            &self.device,
        )
    }

    /// True when a block-compressed image can upload without decoding.
    pub fn supports_compressed_image(
        &self,
        image: &crate::compressed_texture::CompressedImage,
    ) -> bool {
        block_format_supported(self.device.features(), image.format)
    }

    /// The features a loader thread asks [`block_format_supported`] with.
    pub(crate) fn device_features(&self) -> gpu::Features {
        self.device.features()
    }

    /// Register a block-compressed texture with its authored mip chain
    /// (a KTX2 image from a glTF). The blocks upload untouched. Returns
    /// `None` when the adapter lacks the block format; the caller then
    /// decodes level zero and takes the RGBA8 path.
    pub fn register_texture_compressed(
        &mut self,
        image: &crate::compressed_texture::CompressedImage,
        is_normal_map: bool,
        srgb_rgb: bool,
    ) -> Option<u32> {
        let (texture, view, bind_group) = self.create_compressed_texture(image)?;
        let (width, height) = (image.width, image.height);
        let mip_count = image.levels.len() as u32;
        let idx = self.texture_bind_groups.len() as u32;
        let srgb = srgb_rgb && !is_normal_map;
        let global_id = self.register_global_texture(
            &view,
            width,
            height,
            mip_count,
            if srgb {
                TextureColorSpace::Srgb
            } else {
                TextureColorSpace::Linear
            },
            if is_normal_map {
                TextureSemantic::Normal
            } else if srgb {
                TextureSemantic::BaseColor
            } else {
                TextureSemantic::MetallicRoughness
            },
            false,
        );
        self.texture_bind_groups.push(bind_group);
        self.textures.push(texture);
        self.texture_sizes.push((width, height));
        self.global_texture_ids.push(global_id);
        self.note_texture_mean(idx, super::instance_emission::compressed_mean(image));
        Some(idx)
    }

    /// The GPU texture, its view and its bind group for a block-compressed
    /// image, every level uploaded. `None` when the adapter lacks the format.
    pub(crate) fn create_compressed_texture(
        &self,
        image: &crate::compressed_texture::CompressedImage,
    ) -> Option<(gpu::Texture, gpu::TextureView, gpu::BindGroup)> {
        let texture = self.create_compressed_texture_empty(image)?;
        for mip in 0..image.levels.len() {
            self.write_compressed_rows(&texture, image, mip, 0, u32::MAX);
        }
        let (view, bind_group) = self.finish_compressed_texture(&texture);
        Some((texture, view, bind_group))
    }

    /// The texture `image` goes into, with nothing written to it yet
    /// (`write_compressed_rows`, then `finish_compressed_texture`).
    pub(crate) fn create_compressed_texture_empty(
        &self,
        image: &crate::compressed_texture::CompressedImage,
    ) -> Option<gpu::Texture> {
        if !self.supports_compressed_image(image) {
            return None;
        }
        let format = image.format.texture_format()?;
        Some(self.device.create_texture(&gpu::TextureDescriptor {
            label: Some("compressed_texture"),
            size: gpu::Extent3d {
                width: image.width,
                height: image.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: image.levels.len() as u32,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format,
            usage: MODEL_TEXTURE_USAGE,
            view_formats: &[],
        }))
    }

    /// Write `rows` rows of blocks of level `mip` of `image`, from block row
    /// `first_row`, into `texture` (clamped to the level). Returns the bytes
    /// written.
    pub(crate) fn write_compressed_rows(
        &self,
        texture: &gpu::Texture,
        image: &crate::compressed_texture::CompressedImage,
        mip: usize,
        first_row: u32,
        rows: u32,
    ) -> usize {
        let Some(data) = image.levels.get(mip) else {
            return 0;
        };
        let (block_width, block_height) = image.format.block_size();
        let blocks_w = (image.width >> mip).max(1).div_ceil(block_width);
        let blocks_h = (image.height >> mip).max(1).div_ceil(block_height);
        if first_row >= blocks_h {
            return 0;
        }
        let rows = rows.min(blocks_h - first_row);
        let row_bytes = blocks_w as usize * 16;
        let from = first_row as usize * row_bytes;
        let Some(bytes) = data.get(from..from + rows as usize * row_bytes) else {
            return 0;
        };
        // Compressed copies are expressed in whole physical blocks.
        self.queue.write_texture(
            gpu::TexelCopyTextureInfo {
                texture,
                mip_level: mip as u32,
                origin: gpu::Origin3d {
                    x: 0,
                    y: first_row * block_height,
                    z: 0,
                },
                aspect: gpu::TextureAspect::All,
            },
            bytes,
            gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(blocks_w * 16),
                rows_per_image: Some(rows),
            },
            gpu::Extent3d {
                width: blocks_w * block_width,
                height: rows * block_height,
                depth_or_array_layers: 1,
            },
        );
        bytes.len()
    }

    /// The view and bind group of a compressed texture.
    pub(crate) fn finish_compressed_texture(
        &self,
        texture: &gpu::Texture,
    ) -> (gpu::TextureView, gpu::BindGroup) {
        let view = texture.create_view(&gpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("compressed_texture_bg"),
            layout: &self.texture_bind_group_layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(&view),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        (view, bind_group)
    }

    /// Register a cooked DDS texture (output of bloom-cook).
    /// Gated on `image-extras` (DDS is a beyond-PNG runtime codec).
    ///
    /// BC7 uploads compressed on adapters with `TEXTURE_COMPRESSION_BC`;
    /// portable RGBA8 color/data and quality-preserving normal-map mip chains
    /// upload on every adapter. Unsupported formats return `None` so the caller
    /// can take the CPU decode path.
    #[cfg(feature = "image-extras")]
    pub fn register_texture_dds(&mut self, dds: &image_dds::ddsfile::Dds) -> Option<u32> {
        self.register_texture_dds_kind(dds, false)
    }

    #[cfg(feature = "image-extras")]
    pub(crate) fn register_texture_dds_kind(
        &mut self,
        dds: &image_dds::ddsfile::Dds,
        is_normal_map: bool,
    ) -> Option<u32> {
        let surface = image_dds::Surface::from_dds(dds).ok()?;
        let layout = cooked_dds_layout(surface.image_format)?;
        if layout.requires_bc
            && !self
                .device
                .features()
                .contains(gpu::Features::TEXTURE_COMPRESSION_BC)
        {
            return None;
        }
        // Engine convention: game textures bind as non-sRGB (the
        // pipeline applies the transfer itself — see register_texture's
        // Rgba8Unorm). Container sRGB therefore records authoring intent
        // without selecting a hardware-sRGB texture view.
        let width = surface.width;
        let height = surface.height;
        let mip_count = surface.mipmaps.max(1);

        let texture = self.device.create_texture(&gpu::TextureDescriptor {
            label: Some(layout.texture_label),
            size: gpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: layout.format,
            usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        // Surface::get returns exactly one mip. Truncated files fail before
        // any subsequent mip is submitted.
        for mip in 0..mip_count {
            let mw = (width >> mip).max(1);
            let mh = (height >> mip).max(1);
            let blocks_w = mw.div_ceil(layout.block_width);
            let blocks_h = mh.div_ceil(layout.block_height);
            // WebGPU copies compressed tail mips in physical block texels.
            // A virtual 2x2 BC7 mip therefore has one 4x4 physical block;
            // passing the virtual extent is rejected as an unaligned copy.
            let copy_width = blocks_w * layout.block_width;
            let copy_height = blocks_h * layout.block_height;
            let mip_data = surface.get(0, 0, mip)?;
            self.queue.write_texture(
                gpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: mip,
                    origin: gpu::Origin3d::ZERO,
                    aspect: gpu::TextureAspect::All,
                },
                mip_data,
                gpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(blocks_w * layout.bytes_per_block),
                    rows_per_image: Some(blocks_h),
                },
                gpu::Extent3d {
                    width: copy_width,
                    height: copy_height,
                    depth_or_array_layers: 1,
                },
            );
        }

        let view = texture.create_view(&gpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some(layout.bind_group_label),
            layout: &self.texture_bind_group_layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(&view),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let idx = self.texture_bind_groups.len() as u32;
        let global_id = self.register_global_texture(
            &view,
            width,
            height,
            mip_count,
            if is_normal_map || !layout.srgb {
                TextureColorSpace::Linear
            } else {
                TextureColorSpace::Srgb
            },
            if is_normal_map {
                TextureSemantic::Normal
            } else if layout.srgb {
                TextureSemantic::BaseColor
            } else {
                TextureSemantic::MetallicRoughness
            },
            false,
        );
        self.texture_bind_groups.push(bind_group);
        self.textures.push(texture);
        self.texture_sizes.push((width, height));
        self.global_texture_ids.push(global_id);
        Some(idx)
    }
}

#[cfg(feature = "image-extras")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CookedDdsLayout {
    format: gpu::TextureFormat,
    block_width: u32,
    block_height: u32,
    bytes_per_block: u32,
    requires_bc: bool,
    srgb: bool,
    texture_label: &'static str,
    bind_group_label: &'static str,
}

/// An RGBA8 texture with its mip levels, ready to upload.
pub struct RgbaMipChain {
    pub width: u32,
    pub height: u32,
    pub mip_count: u32,
    /// Every level, largest first.
    pub data: Vec<u8>,
    /// Where each level starts in `data`.
    pub offsets: Vec<usize>,
    pub is_normal_map: bool,
    pub srgb_rgb: bool,
    pub alpha_coverage_reference: Option<f32>,
}

/// Build the mip chain `register_texture_kind_with_color_space` uploads:
/// colour by the four-texel average (alpha as surviving coverage for a MASK
/// texture), normal maps by vector average with the variance in alpha. Pure:
/// no renderer, so it can run off the frame.
pub fn build_rgba_mip_chain(
    width: u32,
    height: u32,
    data: &[u8],
    is_normal_map: bool,
    srgb_rgb: bool,
    alpha_coverage_reference: Option<f32>,
) -> RgbaMipChain {
    // On Android/Vulkan, multi-level mipmap upload was observed to
    // fail silently (black textures) when this path was written.
    // Single mip costs aliasing + texture bandwidth on exactly the
    // tier of GPU that needs mips most, so this exclusion is worth
    // re-testing on-device against current wgpu (the failure may
    // have been the pre-#61 buffer-limit configuration or an older
    // wgpu bug). Until verified on hardware, keep the safe path.
    #[cfg(target_os = "android")]
    let mip_count = 1u32;
    #[cfg(not(target_os = "android"))]
    let mip_count = {
        let max_dim = if width > height { width } else { height };
        (max_dim as f32).log2().floor() as u32 + 1
    };

    let (mut mip_data, mut mip_offsets) = if is_normal_map {
        let mut mip_data = Vec::with_capacity(data.len() * 2);
        // Level 0: normalize input RGB and clear alpha to 0 (no
        // variance at the finest level — each texel is assumed unit).
        mip_data.reserve(data.len());
        for i in 0..(width as usize * height as usize) {
            let r = data[i * 4];
            let g = data[i * 4 + 1];
            let b = data[i * 4 + 2];
            mip_data.push(r);
            mip_data.push(g);
            mip_data.push(b);
            mip_data.push(0);
        }
        (mip_data, vec![0usize])
    } else {
        super::alpha_coverage::build_color_mip_chain(
            width,
            height,
            data,
            mip_count,
            alpha_coverage_reference,
            srgb_rgb,
        )
    };

    // Normal-map mips keep their established vector/variance filter.
    let mut mw = width;
    let mut mh = height;
    for _ in 1..if is_normal_map { mip_count } else { 1 } {
        let prev_offset = *mip_offsets.last().unwrap();
        let pw = mw as usize; // previous width
        let ph = mh as usize; // previous height
        mw = if mw > 1 { mw / 2 } else { 1 };
        mh = if mh > 1 { mh / 2 } else { 1 };
        mip_offsets.push(mip_data.len());
        for y in 0..mh as usize {
            for x in 0..mw as usize {
                let sx = x * 2;
                let sy = y * 2;
                let sx1 = (sx + 1).min(pw - 1);
                let sy1 = (sy + 1).min(ph - 1);
                // Decode 4 children to signed [-1, 1] vectors
                let dec = |r: u8, g: u8, b: u8| -> [f32; 3] {
                    [
                        r as f32 * (2.0 / 255.0) - 1.0,
                        g as f32 * (2.0 / 255.0) - 1.0,
                        b as f32 * (2.0 / 255.0) - 1.0,
                    ]
                };
                let idx = |sx: usize, sy: usize| -> usize { prev_offset + (sy * pw + sx) * 4 };
                let n00 = dec(
                    mip_data[idx(sx, sy)],
                    mip_data[idx(sx, sy) + 1],
                    mip_data[idx(sx, sy) + 2],
                );
                let n10 = dec(
                    mip_data[idx(sx1, sy)],
                    mip_data[idx(sx1, sy) + 1],
                    mip_data[idx(sx1, sy) + 2],
                );
                let n01 = dec(
                    mip_data[idx(sx, sy1)],
                    mip_data[idx(sx, sy1) + 1],
                    mip_data[idx(sx, sy1) + 2],
                );
                let n11 = dec(
                    mip_data[idx(sx1, sy1)],
                    mip_data[idx(sx1, sy1) + 1],
                    mip_data[idx(sx1, sy1) + 2],
                );
                // Previous-mip baked variances
                let v00 = mip_data[idx(sx, sy) + 3] as f32 / 255.0;
                let v10 = mip_data[idx(sx1, sy) + 3] as f32 / 255.0;
                let v01 = mip_data[idx(sx, sy1) + 3] as f32 / 255.0;
                let v11 = mip_data[idx(sx1, sy1) + 3] as f32 / 255.0;
                // Average the vectors
                let avg_x = (n00[0] + n10[0] + n01[0] + n11[0]) * 0.25;
                let avg_y = (n00[1] + n10[1] + n01[1] + n11[1]) * 0.25;
                let avg_z = (n00[2] + n10[2] + n01[2] + n11[2]) * 0.25;
                let len_sq = avg_x * avg_x + avg_y * avg_y + avg_z * avg_z;
                let len = len_sq.sqrt().max(1e-6);
                // Normalize direction (what the shader reads as
                // the shading normal). Re-encode to [0, 255].
                let encode =
                    |v: f32| -> u8 { ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8 };
                mip_data.push(encode(avg_x / len));
                mip_data.push(encode(avg_y / len));
                mip_data.push(encode(avg_z / len));
                // Variance at this mip = disagreement among the
                // 4 children (1 - |avg|²) PLUS the weighted mean
                // of the children's own variances. Both live in
                // [0, 1]; combined variance clamped.
                let v_children_avg = (v00 + v10 + v01 + v11) * 0.25;
                let v_local = (1.0 - len_sq).max(0.0);
                let v_out = (v_local + v_children_avg).min(1.0);
                mip_data.push((v_out * 255.0).round().clamp(0.0, 255.0) as u8);
            }
        }
    }

    let _ = &mut mip_offsets;
    RgbaMipChain {
        width,
        height,
        mip_count,
        data: mip_data,
        offsets: mip_offsets,
        is_normal_map,
        srgb_rgb,
        alpha_coverage_reference,
    }
}

#[cfg(feature = "image-extras")]
fn cooked_dds_layout(format: image_dds::ImageFormat) -> Option<CookedDdsLayout> {
    use image_dds::ImageFormat;
    let (format, block_width, block_height, bytes_per_block, requires_bc, srgb, labels) =
        match format {
            ImageFormat::BC7RgbaUnorm => (
                gpu::TextureFormat::Bc7RgbaUnorm,
                4,
                4,
                16,
                true,
                false,
                ("cooked_bc7", "cooked_bc7_bg"),
            ),
            ImageFormat::BC7RgbaUnormSrgb => (
                gpu::TextureFormat::Bc7RgbaUnorm,
                4,
                4,
                16,
                true,
                true,
                ("cooked_bc7", "cooked_bc7_bg"),
            ),
            ImageFormat::Rgba8Unorm => (
                gpu::TextureFormat::Rgba8Unorm,
                1,
                1,
                4,
                false,
                false,
                ("cooked_rgba8", "cooked_rgba8_bg"),
            ),
            ImageFormat::Rgba8UnormSrgb => (
                gpu::TextureFormat::Rgba8Unorm,
                1,
                1,
                4,
                false,
                true,
                ("cooked_rgba8", "cooked_rgba8_bg"),
            ),
            _ => return None,
        };
    Some(CookedDdsLayout {
        format,
        block_width,
        block_height,
        bytes_per_block,
        requires_bc,
        srgb,
        texture_label: labels.0,
        bind_group_label: labels.1,
    })
}

#[cfg(all(test, feature = "image-extras"))]
mod cooked_dds_layout_tests {
    use super::*;

    #[test]
    fn rgba8_normal_layout_does_not_require_bc_support() {
        let layout = cooked_dds_layout(image_dds::ImageFormat::Rgba8Unorm).unwrap();
        assert_eq!(layout.format, gpu::TextureFormat::Rgba8Unorm);
        assert_eq!((layout.block_width, layout.block_height), (1, 1));
        assert_eq!(layout.bytes_per_block, 4);
        assert!(!layout.requires_bc);
        assert!(!layout.srgb);
    }

    #[test]
    fn bc7_layout_retains_block_geometry_and_authoring_space() {
        let layout = cooked_dds_layout(image_dds::ImageFormat::BC7RgbaUnormSrgb).unwrap();
        assert_eq!(layout.format, gpu::TextureFormat::Bc7RgbaUnorm);
        assert_eq!((layout.block_width, layout.block_height), (4, 4));
        assert_eq!(layout.bytes_per_block, 16);
        assert!(layout.requires_bc);
        assert!(layout.srgb);
    }
}
