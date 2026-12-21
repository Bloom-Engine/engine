//! Game-facing virtual geometry: a loaded model plus its cooked `.bgeo`
//! archive, drawn with one call per placement.
//!
//! `virtual_geometry_integration.rs` owns the producer chain and takes one
//! complete instance set per frame. This layer keeps what a game would
//! otherwise have to keep itself: which model has which archive, the split of
//! each model into virtual and compatibility primitives, and the frame's
//! instance list (with last frame's transforms for the velocity buffer).

use super::texture_streaming::draws::StreamedMesh;
use super::Renderer;
use crate::models::{MeshData, ModelData, ModelVirtualGeometryRoute};
use crate::scene::{SceneGraph, VirtualNodeLink};
use crate::virtual_geometry::{
    bounds_diagonal, build_proxy, GpuVirtualGeometryConfig, GpuVirtualInstance,
    GpuVirtualStreamingConfig, GpuVirtualTraversalConfig, VirtualGeometryAsset, VirtualMeshId,
};
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

/// Distinguishes a model's compact compatibility cache from the complete
/// ordinary cache the same handle would own if it were also drawn normally.
const COMPATIBILITY_HANDLE_SALT: u64 = 0x5647_434f_4d50_4154;

/// Projected error, in pixels, below which a coarser cluster stands in.
const DEFAULT_TARGET_ERROR_PIXELS: f32 = 1.0;

/// Geometric error of the shadow/GI stand-in mesh, as a share of the
/// model's bounds diagonal: 2 cm on a 10 m house.
const DEFAULT_PROXY_RELATIVE_ERROR: f32 = 0.002;

/// What one mesh of a virtual model is to a scene node.
pub enum VirtualNodeRole {
    /// Not virtual (cut-out, translucent, skinned): attach it as usual.
    Compatibility,
    /// Virtual: attach this stand-in mesh. `link` is present on the first
    /// mesh of each placement, whose node submits the virtual instance.
    Virtual {
        proxy: Arc<MeshData>,
        link: Option<VirtualNodeLink>,
    },
}

#[derive(Clone)]
enum MeshRole {
    Compatibility,
    Virtual {
        proxy: Arc<MeshData>,
        submits: bool,
        source_mesh_index: u32,
    },
}

struct VirtualModelBinding {
    mesh: VirtualMeshId,
    route: ModelVirtualGeometryRoute,
    compatibility_handle: u64,
    draws_compatibility: bool,
    /// One per model mesh, in the model's own mesh order.
    roles: Vec<MeshRole>,
    proxy_triangles: u64,
    /// The virtual meshes with streamed textures: what a placement asks for.
    streamed: Arc<[StreamedMesh]>,
}

#[derive(Clone, Copy, PartialEq)]
struct PlacementKey {
    handle_bits: u64,
    model: [[f32; 4]; 4],
}

pub(crate) struct VirtualModelState {
    bindings: HashMap<u64, VirtualModelBinding>,
    instances: Vec<GpuVirtualInstance>,
    placements: Vec<PlacementKey>,
    previous_placements: Vec<PlacementKey>,
    /// World transform each submitting scene node had last frame, by node
    /// handle. Kept here because the scene's own `prev_transform` is advanced
    /// during scene preparation, and only for nodes it draws.
    node_transforms: HashMap<u64, [[f32; 4]; 4]>,
    previous_node_transforms: HashMap<u64, [[f32; 4]; 4]>,
    target_error_pixels: f32,
    proxy_relative_error: f32,
    submitted_last_frame: bool,
    submitted_instances: usize,
    warned_submit: bool,
    /// The game's own virtual-geometry shadow settings (see
    /// `set_virtual_geometry_shadow_requests`).
    pub(crate) shadow_choices: super::virtual_geometry_integration::ShadowChoices,
}

impl Default for VirtualModelState {
    fn default() -> Self {
        Self {
            bindings: HashMap::new(),
            instances: Vec::new(),
            placements: Vec::new(),
            previous_placements: Vec::new(),
            node_transforms: HashMap::new(),
            previous_node_transforms: HashMap::new(),
            target_error_pixels: DEFAULT_TARGET_ERROR_PIXELS,
            proxy_relative_error: DEFAULT_PROXY_RELATIVE_ERROR,
            submitted_last_frame: false,
            submitted_instances: 0,
            warned_submit: false,
            shadow_choices: Default::default(),
        }
    }
}

impl Renderer {
    /// Ask, before the window exists, for the renderer to start in the
    /// visibility-shading mode virtual geometry is drawn through. Returns
    /// false where that mode does not exist (the web) or when the renderer
    /// already started without it.
    pub fn request_virtual_geometry() -> bool {
        super::visibility_buffer::request_shading()
    }

    /// Create the virtual producer chain with a physical page pool of
    /// `pool_megabytes` (clamped to what one storage buffer may hold on this
    /// device; 0 takes the device class's pool). The pool's other budgets
    /// (cluster records, selection, instances, uploads, page reads) are the
    /// device class's (`device_class::virtual_geometry_budget`). The renderer
    /// must have started in visibility-shading mode: see
    /// `visibility_buffer::request_shading`.
    pub fn enable_virtual_models(&mut self, pool_megabytes: u32) -> Result<(), String> {
        if self.virtual_geometry.is_some() {
            return Ok(());
        }
        let budget = crate::device_class::decided_virtual_geometry_budget();
        let (pool_config, traversal_config, streaming_config) = virtual_model_configs(
            &budget,
            crate::device_class::virtual_geometry_pool_megabytes(pool_megabytes, &budget),
            self.device.limits().max_storage_buffer_binding_size as u64,
        );
        if crate::device_class::quality_log_enabled() {
            crate::ffi::log_error(&format!(
                "bloom quality: virtual geometry pool {} MiB{} error {} px clusters {} selected {} instances {} upload {} MiB io {} MiB",
                pool_config.capacity_bytes / (1024 * 1024),
                if pool_megabytes > 0 { " (the game's)" } else { "" },
                self.virtual_models.target_error_pixels,
                pool_config.max_cluster_records,
                traversal_config.max_selected_clusters,
                traversal_config.max_instances,
                pool_config.max_upload_bytes_per_frame / (1024 * 1024),
                streaming_config.max_io_bytes / (1024 * 1024),
            ));
        }
        self.enable_virtual_geometry_with_streaming(pool_config, traversal_config, streaming_config)
            .map_err(|error| error.to_string())
    }

    /// The pool, selection and streaming configurations a device class
    /// would enable virtual geometry with (`pool_megabytes` 0: the class's
    /// pool), for tools and tests that qualify a class's budgets.
    pub fn virtual_geometry_class_configs(
        &self,
        class: crate::device_class::DeviceClass,
        pool_megabytes: u32,
    ) -> (
        GpuVirtualGeometryConfig,
        GpuVirtualTraversalConfig,
        crate::virtual_geometry::GpuVirtualStreamingConfig,
    ) {
        let budget = crate::device_class::virtual_geometry_budget(class);
        virtual_model_configs(
            &budget,
            crate::device_class::virtual_geometry_pool_megabytes(pool_megabytes, &budget),
            self.device.limits().max_storage_buffer_binding_size as u64,
        )
    }

    pub fn virtual_models_enabled(&self) -> bool {
        self.virtual_geometry.is_some()
    }

    /// Projected error in pixels at which detail is refined (1 = a cluster
    /// is replaced once its error would cover a pixel). Larger is coarser.
    pub fn set_virtual_model_error_pixels(&mut self, pixels: f32) {
        self.virtual_models.target_error_pixels = pixels.clamp(0.1, 64.0);
    }

    /// The projected error in pixels at which detail is refined.
    pub fn virtual_model_error_pixels(&self) -> f32 {
        self.virtual_models.target_error_pixels
    }

    /// Geometric error of the stand-in mesh that casts a virtual model's
    /// shadows and feeds GI, as a share of the model's bounds diagonal
    /// (default 0.002; 0 keeps every source triangle). Applies to archives
    /// attached afterwards.
    pub fn set_virtual_model_proxy_error(&mut self, relative_error: f32) {
        self.virtual_models.proxy_relative_error = relative_error.clamp(0.0, 0.25);
    }

    /// Give a loaded model its cooked archive. The archive must have been
    /// cooked from the very file the model was loaded from; a mismatch is
    /// rejected. Idempotent for a model that already has one.
    pub fn attach_model_virtual_geometry(
        &mut self,
        handle_bits: u64,
        model: &ModelData,
        archive_bytes: Vec<u8>,
    ) -> Result<(), String> {
        if self.virtual_models.bindings.contains_key(&handle_bits) {
            return Ok(());
        }
        if self.virtual_geometry.is_none() {
            return Err("virtual geometry is not enabled".to_string());
        }
        let asset = Arc::new(
            VirtualGeometryAsset::from_bytes(archive_bytes).map_err(|error| error.to_string())?,
        );
        let route = model
            .route_virtual_geometry(&asset)
            .map_err(|error| error.to_string())?;
        if route.virtual_placements.is_empty() {
            return Err(
                "the archive holds no virtual-eligible geometry for this model".to_string(),
            );
        }
        let max_error = bounds_diagonal(&asset) * self.virtual_models.proxy_relative_error;
        let (roles, proxy_triangles) = build_roles(model, &route, &asset, max_error)?;
        let queue = self.queue.clone();
        let pool = self
            .virtual_geometry_pool_mut()
            .ok_or_else(|| "virtual geometry is not enabled".to_string())?;
        // Attaching is a load-time call: it must not draw on (or be refused
        // by) the allowance that bounds streaming uploads within a frame.
        // Without this a game could attach only as many models at start-up as
        // one frame's allowance held (9 of 42 in The Deep's city).
        pool.begin_load_upload();
        let mesh = pool
            .register_mesh(&queue, Arc::clone(&asset))
            .map_err(|error| error.to_string())?;
        if let Err(error) = self.bind_model_virtual_materials(mesh, model) {
            self.retire_virtual_mesh(mesh);
            return Err(error.to_string());
        }
        let streamed = roles
            .iter()
            .enumerate()
            .filter(|(_, role)| matches!(role, MeshRole::Virtual { .. }))
            .filter_map(|(index, _)| self.streamed_mesh(model, index))
            .collect();
        let compatibility_handle = handle_bits ^ COMPATIBILITY_HANDLE_SALT;
        let draws_compatibility = !route.compatibility_placements.is_empty();
        if draws_compatibility
            && !self.cache_model_virtual_compatibility(compatibility_handle, model, &route)
        {
            self.retire_virtual_mesh(mesh);
            return Err(
                "the model's non-virtual primitives could not be cached for the ordinary renderer"
                    .to_string(),
            );
        }
        self.virtual_models.bindings.insert(
            handle_bits,
            VirtualModelBinding {
                mesh,
                route,
                compatibility_handle,
                draws_compatibility,
                roles,
                proxy_triangles,
                streamed,
            },
        );
        Ok(())
    }

    pub fn model_has_virtual_geometry(&self, handle_bits: u64) -> bool {
        self.virtual_models.bindings.contains_key(&handle_bits)
    }

    /// Release a model's archive, pages and compatibility cache.
    pub fn detach_model_virtual_geometry(&mut self, handle_bits: u64) -> bool {
        let Some(binding) = self.virtual_models.bindings.remove(&handle_bits) else {
            return false;
        };
        // Draws of this model queued earlier in the frame name a mesh that is
        // about to be retired; one stale instance would fail the whole batch.
        let mesh = binding.mesh;
        self.virtual_models
            .instances
            .retain(|instance| instance.mesh_id() != mesh);
        self.virtual_models
            .placements
            .retain(|placement| placement.handle_bits != handle_bits);
        self.retire_virtual_mesh(binding.mesh);
        if binding.draws_compatibility {
            self.evict_model_cache(binding.compatibility_handle);
            self.model_virtual_compatibility_sources
                .remove(&binding.compatibility_handle);
        }
        true
    }

    fn retire_virtual_mesh(&mut self, mesh: VirtualMeshId) {
        let queue = self.queue.clone();
        if let Some(pool) = self.virtual_geometry_pool_mut() {
            let _ = pool.retire_mesh(&queue, mesh);
        }
        if let Some(state) = self.virtual_geometry.as_mut() {
            if let Some(materials) = state.take_owned_materials(mesh) {
                self.material_system
                    .indirection
                    .retire_materials(&self.queue, materials);
            }
        }
    }

    /// Draw one placement of a model through virtual geometry this frame.
    /// Its cut-out, translucent and skinned primitives go to the ordinary
    /// renderer in the same call. Returns false when the model has no archive
    /// attached, so the caller can fall back to an ordinary draw.
    pub fn draw_model_virtual(
        &mut self,
        handle_bits: u64,
        model_matrix: [[f32; 4]; 4],
        tint: [f32; 4],
    ) -> bool {
        let Some(binding) = self.virtual_models.bindings.get(&handle_bits) else {
            return false;
        };
        let mesh = binding.mesh;
        let draws_compatibility = binding.draws_compatibility;
        let compatibility_handle = binding.compatibility_handle;
        let route = binding.route.clone();
        let streamed = Arc::clone(&binding.streamed);

        // Same call order and same model as last frame: that placement's
        // previous transform. Anything else has no history and is still.
        let index = self.virtual_models.placements.len();
        let previous_matrix = self
            .virtual_models
            .previous_placements
            .get(index)
            .filter(|previous| previous.handle_bits == handle_bits)
            .map_or(model_matrix, |previous| previous.model);
        let Ok(first_instance_id) = u32::try_from(self.virtual_models.instances.len()) else {
            return false;
        };
        let Ok(instances) =
            route.virtual_instances(mesh, first_instance_id, model_matrix, previous_matrix, tint)
        else {
            return false;
        };
        self.virtual_models.instances.extend(instances);
        self.texture_streaming_observe_placement(&streamed, &model_matrix);
        self.virtual_models.placements.push(PlacementKey {
            handle_bits,
            model: model_matrix,
        });
        if draws_compatibility {
            self.draw_model_cached_compatibility_transform(
                compatibility_handle,
                model_matrix,
                tint,
                &route,
            );
        }
        true
    }

    /// What mesh `mesh_index` of a virtual model should be on a scene node.
    /// `None` when the model has no archive attached or no such mesh.
    pub fn virtual_node_role(
        &self,
        handle_bits: u64,
        mesh_index: usize,
    ) -> Option<VirtualNodeRole> {
        let binding = self.virtual_models.bindings.get(&handle_bits)?;
        Some(match binding.roles.get(mesh_index)? {
            MeshRole::Compatibility => VirtualNodeRole::Compatibility,
            MeshRole::Virtual {
                proxy,
                submits,
                source_mesh_index,
            } => VirtualNodeRole::Virtual {
                proxy: Arc::clone(proxy),
                link: submits.then_some(VirtualNodeLink {
                    model_handle_bits: handle_bits,
                    source_mesh_index: *source_mesh_index,
                }),
            },
        })
    }

    /// Triangles in a virtual model's stand-in mesh (0 without an archive).
    pub fn virtual_model_proxy_triangles(&self, handle_bits: u64) -> u64 {
        self.virtual_models
            .bindings
            .get(&handle_bits)
            .map_or(0, |binding| binding.proxy_triangles)
    }

    /// Hand the frame's placements to the producer chain: the immediate
    /// `draw_model_virtual` calls and every visible scene node that carries a
    /// virtual placement. Called once by the engine before the frame is
    /// rendered.
    pub(crate) fn flush_virtual_model_draws(&mut self, scene: &SceneGraph) {
        if self.virtual_geometry.is_none() {
            return;
        }
        let mut instances = std::mem::take(&mut self.virtual_models.instances);
        if !self.virtual_models.bindings.is_empty() {
            for (node_handle, node) in scene.nodes.iter() {
                let Some(link) = node.virtual_link else {
                    continue;
                };
                if !node.visible {
                    continue;
                }
                let Some(binding) = self.virtual_models.bindings.get(&link.model_handle_bits)
                else {
                    continue;
                };
                let Ok(instance_id) = u32::try_from(instances.len()) else {
                    break;
                };
                let world = node.world_transform();
                let node_key = node_handle.to_bits();
                let previous = self
                    .virtual_models
                    .previous_node_transforms
                    .get(&node_key)
                    .copied()
                    .unwrap_or(world);
                self.virtual_models.node_transforms.insert(node_key, world);
                if let Ok(instance) = GpuVirtualInstance::with_source_mesh_render_state(
                    binding.mesh,
                    link.source_mesh_index,
                    instance_id,
                    world,
                    previous,
                    [1.0; 4],
                ) {
                    // The node's shadow switch covers its virtual clusters too.
                    instances.push(instance.with_shadow_casting(node.cast_shadow));
                }
            }
        }
        self.virtual_models.submitted_instances = instances.len();
        let had_draws = !instances.is_empty();
        // An empty submission after a frame that drew something clears the
        // retained batch; a renderer that never draws virtually submits none.
        if had_draws || self.virtual_models.submitted_last_frame {
            let target = self.virtual_models.target_error_pixels;
            if let Err(error) = self.submit_virtual_geometry_current_view(&instances, target) {
                if !self.virtual_models.warned_submit {
                    self.virtual_models.warned_submit = true;
                    eprintln!("bloom: virtual geometry submission failed: {error}");
                }
            }
        }
        self.virtual_models.submitted_last_frame = had_draws;
        instances.clear();
        self.virtual_models.instances = instances;
        std::mem::swap(
            &mut self.virtual_models.previous_placements,
            &mut self.virtual_models.placements,
        );
        self.virtual_models.placements.clear();
        std::mem::swap(
            &mut self.virtual_models.previous_node_transforms,
            &mut self.virtual_models.node_transforms,
        );
        self.virtual_models.node_transforms.clear();
    }

    /// Resident and capacity bytes of the page pool, pages resident, and the
    /// instances submitted last frame: for a game's debug read-out.
    pub fn virtual_model_stats(&self) -> [f64; 4] {
        let Some(state) = self.virtual_geometry.as_ref() else {
            return [0.0; 4];
        };
        let telemetry = state.pool_telemetry();
        [
            telemetry.resident_slot_bytes as f64,
            telemetry.total_gpu_bytes as f64,
            telemetry.resident_pages as f64,
            self.virtual_models.submitted_instances as f64,
        ]
    }
}

/// Per-model-mesh roles and the stand-in meshes they share. Every primitive
/// of the archive's cut becomes one `MeshData` that keeps the source mesh's
/// material and textures.
/// The pool, selection and streaming configurations of `enable_virtual_models`
/// for `budget`, with a pool of `pool_megabytes` (at least 8) held within
/// `max_binding_bytes`.
fn virtual_model_configs(
    budget: &crate::device_class::VirtualGeometryBudget,
    pool_megabytes: u32,
    max_binding_bytes: u64,
) -> (
    GpuVirtualGeometryConfig,
    GpuVirtualTraversalConfig,
    GpuVirtualStreamingConfig,
) {
    let page_stride_bytes = GpuVirtualGeometryConfig::default().page_stride_bytes;
    let wanted = u64::from(pool_megabytes.max(8)) * 1024 * 1024;
    let capacity_bytes =
        wanted.min(max_binding_bytes) / u64::from(page_stride_bytes) * u64::from(page_stride_bytes);
    let pages_per_frame =
        (budget.max_upload_bytes_per_frame / u64::from(page_stride_bytes)).max(1) as u32;
    let pool = GpuVirtualGeometryConfig {
        capacity_bytes,
        page_stride_bytes,
        max_upload_bytes_per_frame: budget.max_upload_bytes_per_frame,
        max_upload_pages_per_frame: pages_per_frame,
        max_evictions_per_frame: pages_per_frame,
        // A cooked model's coarsest group is as large as its
        // hierarchy leaves it; 256 refused an 80,000-triangle house.
        max_clusters_per_group: 4_096,
        max_cluster_records: budget.max_cluster_records,
        ..GpuVirtualGeometryConfig::default()
    };
    let traversal = GpuVirtualTraversalConfig {
        max_instances: budget.max_instances,
        max_selected_clusters: budget.max_selected_clusters,
        ..GpuVirtualTraversalConfig::default()
    };
    let streaming = GpuVirtualStreamingConfig {
        max_io_bytes: budget.max_io_bytes,
        ..GpuVirtualStreamingConfig::bounded_default(traversal.max_page_requests)
    };
    (pool, traversal, streaming)
}

fn build_roles(
    model: &ModelData,
    route: &ModelVirtualGeometryRoute,
    asset: &VirtualGeometryAsset,
    max_error: f32,
) -> Result<(Vec<MeshRole>, u64), String> {
    let proxies = build_proxy(asset, max_error)?;
    let compatibility = route
        .compatibility_model_mesh_indices()
        .into_iter()
        .collect::<BTreeSet<_>>();
    let mut shared = HashMap::<(u32, u32), Arc<MeshData>>::new();
    let mut submitted = BTreeSet::<(u32, u32)>::new();
    let mut roles = Vec::with_capacity(model.meshes.len());
    let mut proxy_triangles = 0u64;
    for (index, source_mesh) in model.meshes.iter().enumerate() {
        if compatibility.contains(&index) {
            roles.push(MeshRole::Compatibility);
            continue;
        }
        let source = model
            .mesh_source(index)
            .ok_or_else(|| format!("model mesh {index} has no source primitive"))?;
        let key = (source.mesh_index, source.primitive_index);
        let proxy = match shared.get(&key) {
            Some(proxy) => Arc::clone(proxy),
            None => {
                let primitive = proxies.get(&key).ok_or_else(|| {
                    format!(
                        "archive has no clusters for glTF mesh {} primitive {}",
                        key.0, key.1
                    )
                })?;
                proxy_triangles += primitive.indices.len() as u64 / 3;
                let mut mesh = MeshData::clone(source_mesh);
                mesh.vertices = primitive
                    .vertices
                    .iter()
                    .map(|vertex| crate::renderer::Vertex3D {
                        position: vertex.position,
                        normal: vertex.normal,
                        color: vertex.color,
                        uv: vertex.uv,
                        joints: [0.0; 4],
                        weights: [0.0; 4],
                        tangent: vertex.tangent,
                    })
                    .collect::<Vec<_>>()
                    .into();
                mesh.indices = primitive.indices.clone();
                mesh.secondary_tex_coords = None;
                let proxy = Arc::new(mesh);
                shared.insert(key, Arc::clone(&proxy));
                proxy
            }
        };
        roles.push(MeshRole::Virtual {
            proxy,
            submits: submitted.insert((source.mesh_index, source.placement_index)),
            source_mesh_index: source.mesh_index,
        });
    }
    Ok((roles, proxy_triangles))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device_class::{virtual_geometry_budget, DeviceClass};

    const MIB: u64 = 1024 * 1024;

    /// The clusters show the model's own textures, so a placement asks for them.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_virtual_placement_asks_for_its_textures() {
        use crate::renderer::texture_streaming::draws_tests::{
            at, model, renderer, settle, square, texture, MODEL,
        };
        let Some(mut r) = renderer() else { return };
        r.set_texture_streaming(256.0);
        r.set_texture_streaming_trim(1);
        let t = texture(&mut r, "virtual");
        let model = model(square(t.slot, false));
        let streamed: Arc<[StreamedMesh]> = r.streamed_mesh(&model, 0).into_iter().collect();
        assert_eq!(streamed.len(), 1);
        r.virtual_models.bindings.insert(
            MODEL,
            VirtualModelBinding {
                mesh: VirtualMeshId::FALLBACK,
                route: ModelVirtualGeometryRoute {
                    virtual_placements: Vec::new(),
                    compatibility_placements: Vec::new(),
                },
                compatibility_handle: 0,
                draws_compatibility: false,
                roles: Vec::new(),
                proxy_triangles: 0,
                streamed,
            },
        );
        for (z, level) in [(-0.6, 1), (-60.0, 3)] {
            let settled = settle(&mut r, t.slot, &mut |r| {
                assert!(r.draw_model_virtual(MODEL, at(z), [1.0; 4]));
            });
            assert_eq!(settled, level, "{z}");
        }
    }

    #[test]
    fn desktop_configs_are_the_ones_used_before_device_classes() {
        let budget = virtual_geometry_budget(DeviceClass::Desktop);
        let (pool, traversal, streaming) = virtual_model_configs(&budget, 128, u64::MAX);
        assert_eq!(
            pool,
            GpuVirtualGeometryConfig {
                capacity_bytes: 128 * MIB,
                page_stride_bytes: 64 * 1024,
                max_upload_bytes_per_frame: 16 * MIB,
                max_upload_pages_per_frame: 256,
                max_evictions_per_frame: 256,
                max_clusters_per_group: 4_096,
                max_cluster_records: 1_048_576,
                ..GpuVirtualGeometryConfig::default()
            }
        );
        assert_eq!(traversal, GpuVirtualTraversalConfig::default());
        assert_eq!(
            streaming,
            GpuVirtualStreamingConfig::bounded_default(traversal.max_page_requests)
        );
    }

    #[test]
    fn the_low_class_configs_carry_its_budget() {
        let budget = virtual_geometry_budget(DeviceClass::MobileLow);
        let (pool, traversal, streaming) = virtual_model_configs(&budget, 64, u64::MAX);
        assert_eq!(pool.capacity_bytes, 64 * MIB);
        assert_eq!(pool.max_cluster_records, 262_144);
        assert_eq!(pool.max_upload_bytes_per_frame, 4 * MIB);
        assert_eq!(
            (
                pool.max_upload_pages_per_frame,
                pool.max_evictions_per_frame
            ),
            (64, 64)
        );
        assert_eq!(traversal.max_selected_clusters, 131_072);
        assert_eq!(traversal.max_instances, 16_384);
        assert_eq!(streaming.max_io_bytes, 8 * MIB);
        // the device's binding limit still clamps a pool, to whole pages
        let (pool, _, _) = virtual_model_configs(&budget, 64, 40 * MIB + 5);
        assert_eq!(pool.capacity_bytes, 40 * MIB);
    }
}
