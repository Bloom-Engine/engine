use super::*;

impl SceneGraph {
    /// Set (or replace) a reduced-detail variant. `lod_index` is 0-based
    /// into the reduced set (the node's base geometry is implicitly the
    /// finest level). `max_coverage` is the screen-coverage threshold
    /// below which this level is used; give coarser levels smaller
    /// thresholds. Pass empty vertices to remove the level.
    pub fn set_lod_geometry(
        &mut self,
        handle: f64,
        lod_index: usize,
        vertices: Vec<Vertex3D>,
        indices: Vec<u32>,
        max_coverage: f32,
    ) {
        self.set_lod_geometry_with_secondary_uv(
            handle,
            lod_index,
            vertices,
            None,
            indices,
            max_coverage,
        );
    }

    pub fn set_lod_geometry_with_secondary_uv(
        &mut self,
        handle: f64,
        lod_index: usize,
        vertices: Vec<Vertex3D>,
        secondary_tex_coords: Option<Vec<[f32; 2]>>,
        indices: Vec<u32>,
        max_coverage: f32,
    ) {
        let Some(node) = self.nodes.get_mut(handle) else {
            return;
        };
        if vertices.is_empty() {
            if lod_index < node.lods.len() {
                let removed = node.lods.remove(lod_index);
                if let Some(key) = removed.gpu_geometry_key {
                    release_scene_geometry(
                        &mut self.shared_gpu_geometry,
                        &mut self.retired_gpu_geometry,
                        key,
                    );
                }
            }
            return;
        }
        while node.lods.len() <= lod_index {
            node.lods.push(LodLevel {
                shared: None,
                vertices: Vec::new(),
                secondary_tex_coords: None,
                indices: Vec::new(),
                max_coverage: 0.0,
                gpu_vb: None,
                gpu_vb_layout: VertexLayout::Full96,
                gpu_secondary_uv_vb: None,
                gpu_ib: None,
                gpu_index_count: 0,
                gpu_geometry: None,
                gpu_geometry_key: None,
                gpu_geometry_refused: false,
                dirty: true,
            });
        }
        let lod = &mut node.lods[lod_index];
        let secondary_tex_coords =
            secondary_tex_coords.filter(|coords| coords.len() == vertices.len());
        lod.shared = None;
        lod.vertices = vertices;
        lod.secondary_tex_coords = secondary_tex_coords;
        lod.indices = indices;
        lod.max_coverage = max_coverage;
        lod.dirty = true;
    }

    /// Set (or replace) a reduced-detail variant with a model primitive. The
    /// primitive is not copied: every node that uses it shares one pair of
    /// GPU buffers.
    pub fn set_lod_model_mesh(
        &mut self,
        handle: f64,
        lod_index: usize,
        mesh: Arc<MeshData>,
        max_coverage: f32,
    ) {
        if mesh.vertices.is_empty() {
            self.set_lod_geometry(handle, lod_index, Vec::new(), Vec::new(), max_coverage);
            return;
        }
        // An empty placeholder creates the level; the shared mesh replaces it.
        self.set_lod_geometry(
            handle,
            lod_index,
            vec![Vertex3D::default()],
            Vec::new(),
            max_coverage,
        );
        if let Some(lod) = self
            .nodes
            .get_mut(handle)
            .and_then(|node| node.lods.get_mut(lod_index))
        {
            lod.vertices = Vec::new();
            lod.shared = Some(mesh);
        }
    }

    pub fn update_geometry(&mut self, handle: f64, vertices: Vec<Vertex3D>, indices: Vec<u32>) {
        self.update_geometry_with_secondary_uv(handle, vertices, None, indices);
    }

    pub fn update_geometry_with_secondary_uv(
        &mut self,
        handle: f64,
        vertices: Vec<Vertex3D>,
        secondary_tex_coords: Option<Vec<[f32; 2]>>,
        indices: Vec<u32>,
    ) {
        if let Some(node) = self.nodes.get_mut(handle) {
            let secondary_tex_coords =
                secondary_tex_coords.filter(|coords| coords.len() == vertices.len());
            // Recompute bounds from vertex positions (Q5).
            let mut bmin = [f32::MAX; 3];
            let mut bmax = [f32::MIN; 3];
            for v in &vertices {
                for k in 0..3 {
                    if v.position[k] < bmin[k] {
                        bmin[k] = v.position[k];
                    }
                    if v.position[k] > bmax[k] {
                        bmax[k] = v.position[k];
                    }
                }
            }
            if vertices.is_empty() {
                bmin = [0.0; 3];
                bmax = [0.0; 3];
            }
            node.bounds_min = bmin;
            node.bounds_max = bmax;
            if node.secondary_tex_coords.is_some() != secondary_tex_coords.is_some() {
                node.mat_dirty = true;
                node.gpu_refractive_material_bg = None;
                node.gpu_refractive_uniform_buf = None;
                node.gpu_refractive_layered_uniform_buf = None;
                node.gpu_refractive_layered = false;
                node.gpu_refractive_uses_uv1 = false;
                node.gpu_layered_material_bg = None;
                node.gpu_layered_uniform_buf = None;
                node.gpu_layered_uses_uv1 = false;
            }
            node.vertices = vertices;
            node.secondary_tex_coords = secondary_tex_coords;
            node.indices = indices;
            node.shared_model_mesh = None;
            node.source_transform = crate::renderer::IDENTITY_MAT4;
            node.motion = None;
            node.geo_dirty = true;
            self.geometry_version = self.geometry_version.wrapping_add(1);
            if node.cast_shadow && node.visible {
                self.shadow_version = self.shadow_version.wrapping_add(1);
            }
            if node.visible {
                self.tlas_version = self.tlas_version.wrapping_add(1);
            }
        }
    }

    /// Attach immutable imported geometry without copying its vertex/index
    /// payload. The source transform remains separate from the public node
    /// transform, so subsequent `set_transform` calls place the complete
    /// imported primitive while retaining the source-authored placement.
    pub fn update_shared_model_geometry(
        &mut self,
        handle: f64,
        mesh: Arc<MeshData>,
        source_transform: [[f32; 4]; 4],
    ) {
        let Some(node) = self.nodes.get_mut(handle) else {
            return;
        };
        let (bmin, bmax) = mesh.vertices.bounds();
        let had_secondary = node.secondary_tex_coords().is_some();
        let has_secondary = mesh.secondary_tex_coords.is_some();
        if had_secondary != has_secondary {
            node.mat_dirty = true;
            node.gpu_refractive_material_bg = None;
            node.gpu_refractive_uniform_buf = None;
            node.gpu_refractive_layered_uniform_buf = None;
            node.gpu_refractive_layered = false;
            node.gpu_refractive_uses_uv1 = false;
            node.gpu_layered_material_bg = None;
            node.gpu_layered_uniform_buf = None;
            node.gpu_layered_uses_uv1 = false;
        }
        node.vertices.clear();
        node.indices.clear();
        node.secondary_tex_coords = None;
        node.shared_model_mesh = Some(mesh);
        node.source_transform = source_transform;
        node.motion = None; // (sceneAttachModel gives a moving placement its joint)
        node.bounds_min = bmin;
        node.bounds_max = bmax;
        node.geo_dirty = true;
        self.geometry_version = self.geometry_version.wrapping_add(1);
        if node.cast_shadow && node.visible {
            self.shadow_version = self.shadow_version.wrapping_add(1);
        }
        if node.visible {
            self.tlas_version = self.tlas_version.wrapping_add(1);
        }
    }

    // ---- Q4: transform read-back -------------------------------------------

    /// Read back the current 4x4 transform matrix of a scene node.
    pub fn get_transform(&self, handle: f64) -> [[f32; 4]; 4] {
        match self.nodes.get(handle) {
            Some(node) => node.transform,
            None => crate::renderer::IDENTITY_MAT4,
        }
    }

    // ---- Q5: world-space bounds query --------------------------------------

    /// Return the cached AABB of a scene node's geometry (local space).
    pub fn get_bounds(&self, handle: f64) -> ([f32; 3], [f32; 3]) {
        match self.nodes.get(handle) {
            Some(node) => (node.bounds_min, node.bounds_max),
            None => ([0.0; 3], [0.0; 3]),
        }
    }
}
