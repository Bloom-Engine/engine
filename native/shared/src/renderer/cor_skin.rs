//! Mesh-owned centres and the rotation companions of the matrix pages.
use super::{joint_pages::*, *};
use crate::gpu;
use std::collections::HashMap;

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
    if vertices.is_empty()
        || data.positions.len() != vertices.len()
        || data.linear.len() != vertices.len()
    {
        return None;
    }
    Some(Box::new(Mesh {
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
    pub figures: Vec<(u64, usize, usize)>,
    pub pages: HashMap<usize, gpu::Buffer>,
    layout: Option<gpu::BindGroupLayout>,
    scratch: Vec<[Joint; 2]>,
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
        if self.cor.layout.is_some() {
            for mesh in self.model_gpu_cache.values_mut().flatten().flatten() {
                if let Some(cor) = &mut mesh.cor {
                    cor.groups.clear();
                }
            }
        }
    }

    pub(super) fn flush_cor(&mut self) {
        for &(handle, start, end) in &self.cor.figures {
            let page = start / JOINTS_PER_PAGE;
            let rotations = self.cor.pages.entry(page).or_insert_with(|| {
                self.device.create_buffer(&gpu::BufferDescriptor {
                    label: Some("cor_rotations"),
                    size: (JOINTS_PER_PAGE * std::mem::size_of::<[Joint; 2]>()) as u64,
                    usage: gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            });
            let scratch = &mut self.cor.scratch;
            scratch.clear();
            for i in start..end.min((page + 1) * JOINTS_PER_PAGE) {
                let current = &self.frame_joint_data[i];
                scratch.push([
                    extract(current),
                    extract(self.frame_joint_data_prev.get(i).unwrap_or(current)),
                ]);
            }
            if !scratch.is_empty() {
                self.queue.write_buffer(
                    rotations,
                    ((start % JOINTS_PER_PAGE) * std::mem::size_of::<[Joint; 2]>()) as u64,
                    bytemuck::cast_slice(scratch),
                );
            }
            let Some(Some(meshes)) = self.model_gpu_cache.get_mut(&handle) else {
                continue;
            };
            let layout = self
                .cor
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
        self.finish_cor_materials();
        self.cor.figures.clear();
    }

    pub(super) fn draw_cor(&self, id: usize) -> Option<&gpu::BindGroup> {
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
    offset: f32,
    bounds: Option<model_cache::Box3>,
}

pub(super) struct MaterialDraw {
    pub shader: Option<gpu::ShaderModule>,
    pub handle: u64,
    index: usize,
    pub offset: f32,
    pub bounds: Option<([f32; 3], [f32; 3])>,
    pub group: Option<gpu::BindGroup>,
    vertex: Option<gpu::Buffer>,
}

impl material_system::MaterialSystem {
    pub(super) fn material_vertex<'a>(
        &'a self,
        cmd: &material_system::MaterialDrawCommand,
        base: &'a gpu::Buffer,
    ) -> &'a gpu::Buffer {
        self.cor_draws
            .get(&cmd.draw_slot)
            .and_then(|d| d.vertex.as_ref())
            .unwrap_or(base)
    }
}

impl Renderer {
    pub(super) fn material_figure(
        &mut self,
        material: u32,
        handle: u64,
        model: &Matrix,
    ) -> Result<Option<Figure>, ()> {
        if !self.cor.models.contains(&handle) {
            return Ok(None);
        }
        let Some(Some(pipeline)) = self
            .material_system
            .pipelines
            .get_mut(material.wrapping_sub(1) as usize)
        else {
            return Err(());
        };
        if !pipeline.prepare_skin(&self.device) {
            return Ok(None);
        }
        let count = self.model_gpu_cache[&handle].as_ref().unwrap().len();
        let offset = match self.take_staged_skin_offset() {
            model_draw::StagedSkin::At(offset) => {
                self.morph_draw(handle, offset, count, &Default::default());
                offset
            }
            model_draw::StagedSkin::Nothing => self
                .cor
                .figures
                .iter()
                .rev()
                .find(|f| f.0 == handle)
                .map_or(0., |f| f.1 as f32),
            model_draw::StagedSkin::Dropped => return Err(()),
        };
        let start = offset as usize;
        self.cor
            .figures
            .push((handle, start, self.frame_joint_data.len()));
        let bounds = self.skinned_bounds(handle, model, start, &Default::default());
        Ok(Some(Figure { offset, bounds }))
    }

    pub(super) fn record_material_skin(
        &mut self,
        material: u32,
        handle: u64,
        index: usize,
        figure: Option<Figure>,
    ) -> u32 {
        let Some(Figure { offset, bounds }) = figure else {
            return 0;
        };
        let shader = if self.model_gpu_cache[&handle].as_ref().unwrap()[index]
            .cor
            .is_some()
        {
            self.material_system.pipelines[(material - 1) as usize]
                .as_ref()
                .unwrap()
                .skin_module
                .clone()
        } else {
            None
        };
        let slot = self.material_system.per_draw_scratch.len();
        self.material_system.cor_draws.insert(
            slot,
            MaterialDraw {
                shader,
                handle,
                index,
                offset,
                bounds,
                group: None,
                vertex: None,
            },
        );
        joint_offset_in_page(offset) as u32
    }

    pub(super) fn cor_material(
        &mut self,
        material: u32,
        handle: u64,
        index: usize,
        model: &Matrix,
    ) -> Option<u32> {
        if !self.cor.models.contains(&handle) {
            return Some(0);
        }
        self.model_gpu_cache.get(&handle)?.as_ref()?.get(index)?;
        let figure = self.material_figure(material, handle, model).ok()?;
        Some(self.record_material_skin(material, handle, index, figure))
    }

    // The per-draw pool may have grown since submission.
    fn finish_cor_materials(&mut self) {
        if self.material_system.cor_draws.is_empty() {
            return;
        }
        let layout = material_pipeline::draw_layout(&self.device, true);
        for draw in self.material_system.cor_draws.values_mut() {
            let page = joint_page_of(draw.offset);
            let joints = if page == 0 {
                &self.joint_buffer
            } else {
                &self.joint_extra_pages[page - 1].buffer
            };
            let Some(Some(meshes)) = self.model_gpu_cache.get(&draw.handle) else {
                continue;
            };

            draw.vertex = self
                .morph
                .vertex_buffer(draw.handle, draw.offset, draw.index)
                .cloned();
            let mut entries = vec![
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::Buffer(gpu::BufferBinding {
                        buffer: self.material_system.per_draw_pool.as_ref().unwrap(),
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
            let selected = if let Some(mesh) = &meshes[draw.index].cor {
                entries.extend([
                    gpu::BindGroupEntry {
                        binding: 3,
                        resource: mesh.centers.as_entire_binding(),
                    },
                    gpu::BindGroupEntry {
                        binding: 4,
                        resource: self.cor.pages[&page].as_entire_binding(),
                    },
                ]);
                &layout
            } else {
                &self.material_system.layouts.per_draw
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
    pub(super) fn skin_module(&self, slot: usize) -> Option<&gpu::ShaderModule> {
        self.cor_draws.get(&slot)?.shader.as_ref()
    }

    pub(super) fn instance_bounds(
        &self,
        cmd: &material_system::MaterialDrawCommand,
        rest: model_cache::Box3,
    ) -> model_cache::Box3 {
        let Some(draw) = self.cor_draws.get(&cmd.draw_slot) else {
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
