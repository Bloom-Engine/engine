//! Mesh-owned centres and the rotation companions of the matrix pages.
use super::{joint_pages::*, *};
use crate::gpu;
use std::collections::HashMap;

#[cfg(test)]
thread_local! {
    pub(super) static COUNTS: std::cell::Cell<[usize; 6]> = const { std::cell::Cell::new([0; 6]) };
}

#[cfg(test)]
pub(super) fn count(kind: usize) {
    COUNTS.with(|counts| {
        let mut values = counts.get();
        values[kind] += 1;
        counts.set(values);
    });
}

type Matrix = [[f32; 4]; 4];

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Joint {
    pub rotation: [f32; 4],
    pub scale: f32,
    pad: [f32; 3],
}

// Work in units of the first column so centimetre placements get the same test.
pub(super) fn extract(m: &Matrix) -> Joint {
    #[cfg(test)]
    count(2);
    const EPS: f32 = 1e-4;
    let invalid = Joint::default();
    let dot = |a: [f32; 4], b: [f32; 4]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let scale = dot(m[0], m[0]).sqrt();
    if !m.iter().flatten().all(|x| x.is_finite()) || !scale.is_finite() || scale <= 0.0 {
        return invalid;
    }
    let [a, b, c] = [m[0], m[1], m[2]].map(|col| col.map(|x| x / scale));
    if (dot(b, b).sqrt() - 1.0).abs() > EPS
        || (dot(c, c).sqrt() - 1.0).abs() > EPS
        || dot(a, b).abs() > EPS
        || dot(a, c).abs() > EPS
        || dot(b, c).abs() > EPS
        || dot(
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
                0.0,
            ],
            c,
        ) <= 0.0
    {
        return invalid;
    }
    // Choose a well-conditioned column of 4 q q^T, including at a half turn.
    let trace = a[0] + b[1] + c[2];
    let x = a[1] + b[0];
    let y = a[2] + c[0];
    let z = b[2] + c[1];
    let [u, v, w] = [b[2] - c[1], c[0] - a[2], a[1] - b[0]];
    let q = if trace > 0.0 {
        [u, v, w, 1.0 + trace]
    } else if a[0] >= b[1] && a[0] >= c[2] {
        [1.0 + 2.0 * a[0] - trace, x, y, u]
    } else if b[1] >= c[2] {
        [x, 1.0 + 2.0 * b[1] - trace, z, v]
    } else {
        [y, z, 1.0 + 2.0 * c[2] - trace, w]
    };
    let length = q.iter().map(|x| x * x).sum::<f32>().sqrt();
    Joint {
        rotation: q.map(|x| x / length),
        scale,
        ..invalid
    }
}

pub(super) struct Mesh {
    pub levels: usize,
    pub centers: gpu::Buffer,
    groups: HashMap<usize, gpu::BindGroup>,
}

#[cfg(feature = "models3d")]
pub(super) fn pack(centers: &crate::models_cor::Centers) -> Vec<[f32; 4]> {
    centers
        .positions
        .iter()
        .zip(&centers.linear)
        .map(|(&[x, y, z], &lbs)| [x, y, z, if lbs { 0.0 } else { 1.0 }])
        .collect()
}

#[cfg(feature = "models3d")]
pub(super) fn upload(
    device: &gpu::Device,
    vertices: &crate::models::VertexStore,
) -> Option<Box<Mesh>> {
    use gpu::util::DeviceExt;
    let data = vertices.cor.as_ref()?;
    #[cfg(test)]
    count(1);
    if vertices.is_empty()
        || data.positions.len() != vertices.len()
        || data.linear.len() != vertices.len()
    {
        return None;
    }
    Some(Box::new(Mesh {
        levels: vertices.cor_levels,
        centers: device.create_buffer_init(&gpu::util::BufferInitDescriptor {
            label: Some("cor_centers"),
            contents: bytemuck::cast_slice(&pack(data)),
            usage: gpu::BufferUsages::STORAGE,
        }),
        groups: HashMap::new(),
    }))
}

#[derive(Default)]
pub(super) struct State {
    pub models: std::collections::HashSet<u64>,
    pub figures: Vec<PendingFigure>,
    scopes: HashMap<u64, Scope>,
    morph_offsets: Vec<Option<f32>>,
    #[cfg(test)]
    pub extracted: usize,
    #[cfg(test)]
    pub flushes: usize,
    pub pages: HashMap<usize, gpu::Buffer>,
    layout: Option<gpu::BindGroupLayout>,
    scratch: Vec<[Joint; 2]>,
    early_material: Option<EarlyMaterial>,
    pub ray: Option<(gpu::BindGroupLayout, gpu::ComputePipeline)>,
}

impl GpuMesh {
    pub(super) fn skin_group(&self, cmd: &CachedModelDraw) -> Option<&gpu::BindGroup> {
        if cmd.cor {
            self.cor_group(cmd.joint_offset)
        } else {
            None
        }
    }
    pub(super) fn cor_group(&self, offset: f32) -> Option<&gpu::BindGroup> {
        self.cor.as_ref().map(|c| &c.groups[&joint_page_of(offset)])
    }
}

impl Renderer {
    pub(super) fn invalidate_cor_groups(&mut self) {
        if self.cor.as_ref().is_some_and(|s| s.layout.is_some()) {
            for mesh in self.model_gpu_cache.values_mut().flatten().flatten() {
                if let Some(cor) = &mut mesh.cor {
                    cor.groups.clear();
                }
            }
        }
    }

    pub(super) fn flush_cor(&mut self) {
        let state = self.cor.as_mut().unwrap();
        state.scopes.clear();
        if state.figures.is_empty() && state.morph_offsets.is_empty() {
            return;
        }
        for figure in &state.figures {
            if !figure.rotations {
                continue;
            }
            let PendingFigure {
                handle, start, end, ..
            } = *figure;
            let Some(Some(meshes)) = self.model_gpu_cache.get_mut(&handle) else {
                continue;
            };
            let page = start / JOINTS_PER_PAGE;
            let rotations = state.pages.entry(page).or_insert_with(|| {
                self.device.create_buffer(&gpu::BufferDescriptor {
                    label: Some("cor_rotations"),
                    size: (JOINTS_PER_PAGE * std::mem::size_of::<[Joint; 2]>()) as u64,
                    usage: gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            });
            let scratch = &mut state.scratch;
            scratch.clear();
            for i in start..end.min((page + 1) * JOINTS_PER_PAGE) {
                let current = &self.frame_joint_data[i];
                scratch.push([
                    extract(current),
                    extract(self.frame_joint_data_prev.get(i).unwrap_or(current)),
                ]);
            }
            #[cfg(test)]
            {
                state.extracted += scratch.len();
            }
            if !scratch.is_empty() {
                self.queue.write_buffer(
                    rotations,
                    ((start % JOINTS_PER_PAGE) * std::mem::size_of::<[Joint; 2]>()) as u64,
                    bytemuck::cast_slice(scratch),
                );
            }
            let layout = state
                .layout
                .get_or_insert_with(|| joint_layout(&self.device, true));
            let (now, prev) = if page == 0 {
                (&self.joint_buffer, &self.joint_prev_buffer)
            } else {
                let p = &self.joint_extra_pages[page - 1];
                (&p.buffer, &p.prev_buffer)
            };
            for mesh in meshes {
                let Some(cor) = &mut mesh.cor else { continue };
                cor.groups.entry(page).or_insert_with(|| {
                    self.device.create_bind_group(&gpu::BindGroupDescriptor {
                        label: Some("cor_joints"),
                        layout,
                        entries: &[
                            gpu::BindGroupEntry {
                                binding: 0,
                                resource: now.as_entire_binding(),
                            },
                            gpu::BindGroupEntry {
                                binding: 1,
                                resource: prev.as_entire_binding(),
                            },
                            gpu::BindGroupEntry {
                                binding: 2,
                                resource: gpu::BindingResource::TextureView(
                                    self.morph.arena_view(),
                                ),
                            },
                            gpu::BindGroupEntry {
                                binding: 3,
                                resource: cor.centers.as_entire_binding(),
                            },
                            gpu::BindGroupEntry {
                                binding: 4,
                                resource: rotations.as_entire_binding(),
                            },
                        ],
                    })
                });
            }
        }
        state.figures.clear();
        self.finish_cor_materials();
        self.cor.as_mut().unwrap().morph_offsets.clear();
    }

    pub(super) fn draw_cor(&self, id: usize) -> Option<&gpu::BindGroup> {
        self.cor.as_ref()?;
        let cmd = self.model_draw_commands.get(id)?;
        if !cmd.cor {
            return None;
        }
        self.model_gpu_cache[&cmd.cache_handle].as_ref()?[cmd.mesh_idx].cor_group(cmd.joint_offset)
    }

    pub(super) fn bind_skin<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        offset: f32,
        cor: Option<&'a gpu::BindGroup>,
        bound: &mut usize,
    ) {
        if let Some(group) = cor {
            pass.set_bind_group(3, group, &[]);
            // The next linear draw must restore its page even if the offset is unchanged.
            *bound = usize::MAX;
        } else {
            self.bind_joint_page(pass, 3, offset, bound);
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Figure {
    pub offset: f32,
    pub end: usize,
}

#[derive(Default)]
struct Scope {
    explicit: bool,
    last: Option<(usize, u32, Matrix)>,
    tile: Option<(u32, usize)>,
    pose: Option<Result<Figure, ()>>,
    key: Option<skin_lod::PoseKey>,
    selection: Option<skin_lod::Selection>,
    morph_bases: Vec<f32>,
    morph_slot: Option<usize>,
}

pub(super) struct PendingFigure {
    handle: u64,
    start: usize,
    end: usize,
    rotations: bool,
}

impl State {
    pub(super) fn record_pose(&mut self, handle: u64, start: usize, end: usize) {
        self.figures.push(PendingFigure {
            handle,
            start,
            end,
            rotations: false,
        });
    }

    // A later draw may reuse a linear pose up close.
    pub(super) fn need_rotations(&mut self, handle: u64, start: usize) {
        if let Some(figure) = self
            .figures
            .iter_mut()
            .rev()
            .find(|f| f.handle == handle && f.start == start)
        {
            figure.rotations = true;
        }
    }

    pub(super) fn forget(&mut self, handle: u64) -> bool {
        if !self.models.remove(&handle) {
            return false;
        }
        self.scopes.remove(&handle);
        self.figures.retain(|f| f.handle != handle);
        true
    }
}

#[derive(Default)]
pub(super) struct MaterialDraw {
    pub cor: bool,
    morph_slot: Option<usize>,
    pub shader: Option<gpu::ShaderModule>,
    pub offset: f32,
    pub bounds: Option<model_cache::Box3>,
    pub group: Option<gpu::BindGroup>,
    pub vertex: Option<gpu::Buffer>,
    pub posed: Option<gpu::Buffer>,
}

impl material_system::MaterialDrawCommand {
    pub(super) fn skin_module(&self) -> Option<&gpu::ShaderModule> {
        self.skin.as_ref()?.shader.as_ref()
    }

    pub(super) fn material_vertex<'a>(&'a self, base: &'a gpu::Buffer) -> &'a gpu::Buffer {
        self.skin
            .as_ref()
            .and_then(|d| d.posed.as_ref().or(d.vertex.as_ref()))
            .unwrap_or(base)
    }
}

impl Renderer {
    pub(super) fn has_centers(&self, handle: u64) -> bool {
        self.cor.as_ref().is_some_and(|s| {
            #[cfg(test)]
            count(0);
            s.models.contains(&handle)
        })
    }

    pub(super) fn last_figure(&self, handle: u64) -> Option<Figure> {
        let &PendingFigure { start, end, .. } = self
            .cor
            .as_ref()?
            .figures
            .iter()
            .rev()
            .find(|f| f.handle == handle)?;
        Some(Figure {
            offset: start as f32,
            end,
        })
    }

    /// The first weighted draw with a skin-aware shader takes the pose.
    pub fn begin_material_figure(&mut self, handle: u64) -> bool {
        if !self.has_centers(handle) {
            return false;
        }
        let scope = self.cor.as_mut().unwrap().scopes.entry(handle).or_default();
        if scope.explicit {
            return false;
        }
        *scope = Scope {
            explicit: true,
            ..Default::default()
        };
        true
    }

    // A tile class can span many buffers and one call per primitive.
    pub(crate) fn begin_material_tiles(&mut self, handle: u64, class: u32, index: usize) -> bool {
        if !self.has_centers(handle) {
            return false;
        }
        let scope = self.cor.as_mut().unwrap().scopes.entry(handle).or_default();
        if scope.explicit {
            return false;
        }
        if !scope
            .tile
            .is_some_and(|(c, last)| c == class && last < index)
        {
            scope.pose = None;
            scope.morph_slot = None;
        }
        scope.last = None;
        scope.tile = Some((class, index));
        scope.explicit = true;
        true
    }

    pub(crate) fn end_material_tiles(&mut self, handle: u64) {
        if let Some(scope) = self.cor.as_mut().and_then(|s| s.scopes.get_mut(&handle)) {
            scope.explicit = false;
        }
    }

    pub fn end_material_figure(&mut self, handle: u64) {
        if let Some(state) = &mut self.cor {
            state.scopes.remove(&handle);
        }
    }

    pub(super) fn material_figure(
        &mut self,
        material: u32,
        handle: u64,
        index: usize,
        model: &Matrix,
        instances: u32,
    ) -> Result<Option<Box<MaterialDraw>>, ()> {
        if !self.has_centers(handle) {
            return Ok(None);
        }
        let meshes = self.model_gpu_cache[&handle].as_ref().unwrap();
        let mesh_count = meshes.len();
        let mesh = meshes.get(index).ok_or(())?;
        let state = self.cor.as_mut().unwrap();
        let scope = state.scopes.entry(handle).or_default();
        // An ordinary ascending primitive loop is one figure too.
        if !scope.explicit {
            scope.tile = None;
            if !scope.last.is_some_and(|(last, buffer, placement)| {
                last < index && buffer == instances && placement == *model
            }) {
                scope.pose = None;
                scope.morph_slot = None;
            }
            scope.last = Some((index, instances, *model));
        }
        if mesh.joint_bounds.is_empty() {
            if !self.morph.has_targets(handle, index) {
                return Ok(None);
            }
            // A rigid accessory may arrive before the body takes the pose.
            let slot = *scope.morph_slot.get_or_insert_with(|| {
                let slot = state.morph_offsets.len();
                state
                    .morph_offsets
                    .push(scope.pose.and_then(Result::ok).map(|p| p.offset));
                slot
            });
            return Ok(Some(Box::new(MaterialDraw {
                morph_slot: Some(slot),
                ..Default::default()
            })));
        }
        let pipeline = self
            .material_system
            .pipelines
            .get(material.wrapping_sub(1) as usize)
            .and_then(Option::as_ref)
            .ok_or(())?;
        if !pipeline.uses_joint_palette {
            return Ok(None);
        }
        let shader = mesh.cor.as_ref().and_then(|_| pipeline.skin_module.clone());
        let Some(figure) = self.scoped_pose(handle, mesh_count)? else {
            return Ok(None);
        };
        let selection = self.scoped_selection(
            handle,
            model[3][..3].try_into().unwrap(),
            self.ray_scene_wants_skins(),
        );
        let mesh = &self.model_gpu_cache[&handle].as_ref().unwrap()[index];
        let cor = selection.cor(mesh);
        if cor {
            self.cor
                .as_mut()
                .unwrap()
                .need_rotations(handle, figure.offset as usize);
        }
        let bounds = self.skinned_bounds(
            handle,
            model,
            figure.offset as usize..figure.end,
            true,
            &Default::default(),
        );
        #[cfg(test)]
        count(3);
        Ok(Some(Box::new(MaterialDraw {
            cor,
            shader: shader.filter(|_| cor),
            offset: figure.offset,
            bounds,
            ..Default::default()
        })))
    }

    fn scoped_pose(&mut self, handle: u64, count: usize) -> Result<Option<Figure>, ()> {
        if let Some(pose) = self.cor.as_ref().unwrap().scopes[&handle].pose {
            return pose.map(Some);
        }
        let key = self.morph.next_pose_key();
        let mut bases = Vec::new();
        let pose = match self.take_staged_skin_offset() {
            model_draw::StagedSkin::At(offset) => {
                // A later call may need a different set of primitives.
                bases = self.morph_draw(handle, offset, count, &Default::default());
                let end = self.frame_joint_data.len();
                self.cor
                    .as_mut()
                    .unwrap()
                    .record_pose(handle, offset as usize, end);
                Ok(Figure { offset, end })
            }
            model_draw::StagedSkin::Nothing => {
                let Some(previous) = self.last_figure(handle) else {
                    return Ok(None);
                };
                Ok(previous)
            }
            model_draw::StagedSkin::Dropped => Err(()),
        };
        let state = self.cor.as_mut().unwrap();
        let scope = state.scopes.get_mut(&handle).unwrap();
        if let (Some(slot), Ok(figure)) = (scope.morph_slot, pose) {
            state.morph_offsets[slot] = Some(figure.offset);
        }
        scope.pose = Some(pose);
        scope.key = key;
        scope.selection = None;
        scope.morph_bases = bases;
        pose.map(Some)
    }

    // Per-mesh material calls and a scoped drawModel share one history entry.
    pub(super) fn scoped_selection(
        &mut self,
        handle: u64,
        position: [f32; 3],
        rays: bool,
    ) -> skin_lod::Selection {
        let scope = &self.cor.as_ref().unwrap().scopes[&handle];
        if let Some(selection) = &scope.selection {
            return selection.clone();
        }
        let selection = self.select_skin_lod(handle, position, scope.key, rays);
        self.cor
            .as_mut()
            .unwrap()
            .scopes
            .get_mut(&handle)
            .unwrap()
            .selection = Some(selection.clone());
        selection
    }

    pub(super) fn scoped_model_pose(
        &mut self,
        handle: u64,
        count: usize,
    ) -> Result<Option<(Figure, Option<skin_lod::PoseKey>, Vec<f32>)>, ()> {
        if !self
            .cor
            .as_ref()
            .unwrap()
            .scopes
            .get(&handle)
            .is_some_and(|s| s.explicit)
        {
            return Ok(None);
        }
        let Some(figure) = self.scoped_pose(handle, count)? else {
            return Ok(None);
        };
        let scope = &self.cor.as_ref().unwrap().scopes[&handle];
        Ok(Some((figure, scope.key, scope.morph_bases.clone())))
    }

    // The per-draw pool may have grown since submission.
    fn finish_cor_materials(&mut self) {
        self.pose_early_materials();
        let mut layout = None;
        let system = &mut self.material_system;
        for cmd in system
            .commands
            .iter_mut()
            .chain(&mut system.translucent_commands)
        {
            let Some(draw) = &mut cmd.skin else { continue };
            if let Some(slot) = draw.morph_slot {
                let Some(offset) = self.cor.as_ref().unwrap().morph_offsets[slot] else {
                    cmd.skin = None;
                    continue;
                };
                draw.offset = offset;
                draw.vertex = self
                    .morph
                    .vertex_buffer(cmd.mesh_handle, offset, cmd.mesh_idx)
                    .cloned();
                let mesh = &self.model_gpu_cache[&cmd.mesh_handle].as_ref().unwrap()[cmd.mesh_idx];
                draw.bounds = Some(transform_aabb(&cmd.model, mesh.local_min, mesh.local_max));
                continue;
            }
            let page = joint_page_of(draw.offset);
            let joints = if draw.posed.is_some() {
                &self
                    .cor
                    .as_ref()
                    .unwrap()
                    .early_material
                    .as_ref()
                    .unwrap()
                    .identity
            } else if page == 0 {
                &self.joint_buffer
            } else {
                &self.joint_extra_pages[page - 1].buffer
            };
            let Some(Some(meshes)) = self.model_gpu_cache.get(&cmd.mesh_handle) else {
                continue;
            };

            draw.vertex = self
                .morph
                .vertex_buffer(cmd.mesh_handle, draw.offset, cmd.mesh_idx)
                .cloned();
            let mut entries = vec![
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::Buffer(gpu::BufferBinding {
                        buffer: system.per_draw_pool.as_ref().unwrap(),
                        offset: 0,
                        size: std::num::NonZeroU64::new(std::mem::size_of::<
                            material_system::PerDrawUniforms,
                        >() as u64),
                    }),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: joints.as_entire_binding(),
                },
            ];
            let selected = if let Some(mesh) = meshes[cmd.mesh_idx]
                .cor
                .as_ref()
                .filter(|_| draw.shader.is_some())
            {
                entries.extend([
                    gpu::BindGroupEntry {
                        binding: 3,
                        resource: mesh.centers.as_entire_binding(),
                    },
                    gpu::BindGroupEntry {
                        binding: 4,
                        resource: self.cor.as_ref().unwrap().pages[&page].as_entire_binding(),
                    },
                ]);
                layout.get_or_insert_with(|| material_pipeline::draw_layout(&self.device, true))
            } else {
                &system.layouts.per_draw
            };
            draw.group = Some(self.device.create_bind_group(&gpu::BindGroupDescriptor {
                label: Some("cor_material"),
                layout: selected,
                entries: &entries,
            }));
        }
    }
}

impl material_system::MaterialSystem {
    pub(super) fn instance_bounds(
        &self,
        cmd: &material_system::MaterialDrawCommand,
        rest: model_cache::Box3,
    ) -> model_cache::Box3 {
        let Some(draw) = cmd.skin.as_ref() else {
            return rest;
        };
        // Instance tiles rotate about the origin. Include off-centre poses.
        let Some((lo, hi)) = draw.bounds.filter(|(lo, hi)| {
            (0..3).all(|i| lo[i].is_finite() && hi[i].is_finite() && lo[i] <= hi[i])
        }) else {
            return ([1.; 3], [-1.; 3]);
        };
        let radius: [f32; 3] = std::array::from_fn(|i| lo[i].abs().max(hi[i].abs()));
        (radius.map(|x| -x), radius)
    }
}

// An inline shader compiled before the first flagged import has no source left.
// Give its existing vertex entry posed positions and an identity palette.
struct EarlyMaterial {
    identity: gpu::Buffer,
    layout: gpu::BindGroupLayout,
    pipeline: gpu::ComputePipeline,
}

impl Renderer {
    fn pose_early_materials(&mut self) {
        use gpu::util::DeviceExt;
        let mut jobs = Vec::new();
        let mut posed = HashMap::new();
        let sys = &mut self.material_system;
        for cmd in sys.commands.iter_mut().chain(&mut sys.translucent_commands) {
            let Some(draw) = &mut cmd.skin else { continue };
            if draw.morph_slot.is_some() || draw.posed.is_some() {
                continue;
            }
            if !draw.cor || draw.shader.is_some() {
                continue;
            }
            let mesh = &self.model_gpu_cache[&cmd.mesh_handle].as_ref().unwrap()[cmd.mesh_idx];
            let Some(cor) = &mesh.cor else { continue };
            let key = (cmd.mesh_handle, cmd.mesh_idx, draw.offset.to_bits());
            if let Some(existing) = posed.get(&key) {
                draw.posed = Some(gpu::Buffer::clone(existing));
                continue;
            }
            let early = self
                .cor
                .as_mut()
                .unwrap()
                .early_material
                .get_or_insert_with(|| {
                    let (layout, pipeline) = pt_dynamic_skin::build_skin_pipeline(
                        &self.device,
                        Some(cor_shader::Kind::MaterialPose),
                    );
                    let identity =
                        self.device
                            .create_buffer_init(&gpu::util::BufferInitDescriptor {
                                label: Some("material_identity"),
                                contents: bytemuck::cast_slice(&vec![
                                    IDENTITY_MAT4;
                                    JOINTS_PER_PAGE
                                ]),
                                usage: gpu::BufferUsages::UNIFORM,
                            });
                    EarlyMaterial {
                        layout,
                        pipeline,
                        identity,
                    }
                });
            let layout = early.layout.clone();
            let count = (cor.centers.size() / 16) as u32;
            let source = self
                .morph
                .vertex_buffer(cmd.mesh_handle, draw.offset, cmd.mesh_idx)
                .unwrap_or(
                    self.gpu_driven
                        .mesh_draw(&mesh.geometry, mesh.index_count)
                        .vertex,
                );
            let dst = self.device.create_buffer(&gpu::BufferDescriptor {
                label: Some("material_pose"),
                size: u64::from(count) * 96,
                usage: gpu::BufferUsages::STORAGE
                    | gpu::BufferUsages::VERTEX
                    | gpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let params = self
                .device
                .create_buffer_init(&gpu::util::BufferInitDescriptor {
                    label: Some("material_pose_params"),
                    usage: gpu::BufferUsages::UNIFORM,
                    contents: &[
                        bytemuck::bytes_of(&cmd.model),
                        bytemuck::bytes_of(&[
                            0,
                            count,
                            joint_offset_in_page(draw.offset) as u32,
                            0,
                        ]),
                    ]
                    .concat(),
                });
            posed.insert(key, dst.clone());
            draw.posed = Some(dst.clone());
            jobs.push((
                count,
                layout,
                params,
                source.clone(),
                dst,
                draw.offset,
                cor.as_ref(),
            ));
        }
        if jobs.is_empty() {
            return;
        }
        let groups: Vec<_> = jobs
            .iter()
            .map(|(count, layout, params, source, dst, offset, cor)| {
                let group = self.skin_window_group(
                    layout,
                    params,
                    source,
                    dst,
                    (0, dst.size()),
                    *offset,
                    Some(cor),
                );
                (*count, group)
            })
            .collect();
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
                label: Some("material_pose"),
                timestamp_writes: None,
            });
            pass.set_pipeline(
                &self
                    .cor
                    .as_ref()
                    .unwrap()
                    .early_material
                    .as_ref()
                    .unwrap()
                    .pipeline,
            );
            for (count, group) in &groups {
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
            }
        }
        self.queue.submit([encoder.finish()]);
    }
}
