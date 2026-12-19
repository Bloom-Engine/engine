//! One source binding and persistent state per draw identity. Camera and
//! light lists occupy disjoint ranges. firstInstance is always zero.
use super::{gpu, material, reach, wants_cull, InstanceCull, Renderer, ARGS, GROUP, RECORD};
use crate::shadows::NUM_CASCADES;
use gpu::util::DeviceExt;
use std::collections::HashMap;

type Planes = [[f32; 4]; 6];
type Matrix = [[f32; 4]; 4];
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Job {
    planes: Planes,
    cameras: [[f32; 4]; 5],
    origin_reach: [f32; 4],
    lod: [f32; 4],
    count: u32,
    initialized: u32,
    delta: f32,
    phase: u32,
}
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Key {
    model: u64,
    material: u32,
    buffer: u32,
    ordinal: u32,
}

#[derive(Default)]
pub(super) struct Splits {
    assets: HashMap<u64, u32>,
    gpu: Option<Pipelines>,
    batches: HashMap<Key, Batch>,
    pub(super) active: Vec<Option<Key>>,
}
impl Splits {
    pub(super) fn forget(&mut self, buffer: u32) {
        self.batches.retain(|k, _| k.buffer != buffer);
    }
}

struct Pipelines {
    camera: gpu::ComputePipeline,
    shadow: gpu::ComputePipeline,
    layout: gpu::BindGroupLayout,
    lights: gpu::Buffer,
    quad: gpu::Buffer,
}
impl Pipelines {
    fn new(device: &gpu::Device) -> Self {
        let entries: [_; 7] = std::array::from_fn(|i| gpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: gpu::ShaderStages::COMPUTE,
            ty: gpu::BindingType::Buffer {
                ty: if i == 0 || i == 6 {
                    gpu::BufferBindingType::Uniform
                } else {
                    gpu::BufferBindingType::Storage { read_only: i == 1 }
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("split instances"),
            entries: &entries,
        });
        let pl = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("split instances"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("split instances"),
            source: gpu::ShaderSource::Wgsl(include_str!("split.wgsl").into()),
        });
        let make = |entry| {
            device.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let lights = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("split cascade planes"),
            size: std::mem::size_of::<[Planes; NUM_CASCADES]>() as u64,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let quad = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
            label: Some("imposter indices"),
            contents: bytemuck::cast_slice(&[0u16, 1, 2, 2, 4, 0]),
            usage: gpu::BufferUsages::INDEX,
        });
        Self {
            camera: make("select_camera"),
            shadow: make("cull_lights"),
            layout,
            lights,
            quad,
        }
    }
}
pub(in crate::renderer) fn fade_layout() -> gpu::VertexBufferLayout<'static> {
    gpu::VertexBufferLayout {
        array_stride: 4,
        step_mode: gpu::VertexStepMode::Instance,
        attributes: &[gpu::VertexAttribute {
            format: gpu::VertexFormat::Float32,
            offset: 0,
            shader_location: 12,
        }],
    }
}

pub(in crate::renderer) struct Batch {
    job: gpu::Buffer,
    group: gpu::BindGroup,
    pub(in crate::renderer) args: gpu::Buffer,
    pub(in crate::renderer) records: gpu::Buffer,
    pub(in crate::renderer) fade: gpu::Buffer,
    capacity: u32,
    pub(in crate::renderer) count: u32,
    pub(in crate::renderer) cascades: usize,
    pub(in crate::renderer) asset: u32,
    seen: u32,
    time: f64,
}

impl Batch {
    fn new(
        device: &gpu::Device,
        pipes: &Pipelines,
        source: &gpu::Buffer,
        capacity: u32,
        asset: u32,
    ) -> Self {
        use gpu::BufferUsages as U;
        let size = capacity as u64;
        let alloc = |label, size, usage| {
            device.create_buffer(&gpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let job = alloc(
            "split job",
            std::mem::size_of::<Job>() as u64,
            U::UNIFORM | U::COPY_DST,
        );
        let state = alloc("instance levels", size * 8, U::STORAGE);
        let lists = 2 * (1 + NUM_CASCADES as u64);
        let output = U::STORAGE | U::VERTEX | U::COPY_SRC;
        let records = alloc("split lists", size * lists * RECORD, output);
        let args = alloc(
            "split indexed args",
            lists * ARGS,
            U::INDIRECT | U::STORAGE | U::COPY_DST | U::COPY_SRC,
        );
        let fade = alloc("split dissolve", size * 2 * 4, output);
        let buffers = [&job, source, &state, &records, &args, &fade, &pipes.lights];
        let entries: [_; 7] = std::array::from_fn(|i| gpu::BindGroupEntry {
            binding: i as u32,
            resource: buffers[i].as_entire_binding(),
        });
        let group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("split draw"),
            layout: &pipes.layout,
            entries: &entries,
        });
        Self {
            job,
            group,
            args,
            records,
            fade,
            capacity,
            count: 0,
            asset,
            cascades: 0,
            seen: 0,
            time: 0.,
        }
    }
    pub(in crate::renderer) fn draw_mesh<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        view: usize,
    ) {
        let list = 2 * view as u64;
        pass.set_vertex_buffer(1, self.records.slice(list * self.count as u64 * RECORD..));
        if view == 0 {
            pass.set_vertex_buffer(2, self.fade.slice(..));
        }
        pass.multi_draw_indexed_indirect(&self.args, list * ARGS, 1);
    }
    pub(in crate::renderer) fn draw_quad<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        view: usize,
    ) {
        let list = 2 * view as u64 + 1;
        pass.set_vertex_buffer(0, self.records.slice(list * self.count as u64 * RECORD..));
        // Casters have no dissolve. Bind a valid range for the common layout.
        pass.set_vertex_buffer(1, self.fade.slice(self.count as u64 * 4..));
        pass.multi_draw_indexed_indirect(&self.args, list * ARGS, 1);
    }
}
impl InstanceCull {
    pub(in crate::renderer) fn forget_atlas(&mut self, id: u32) {
        if let Some(s) = &mut self.splits {
            s.assets.retain(|_, asset| *asset != id);
            s.batches.retain(|_, batch| batch.asset != id);
            if s.assets.is_empty() {
                self.splits = None;
            }
        }
    }
    pub(in crate::renderer) fn split(&self, slot: usize) -> Option<&Batch> {
        let s = self.splits.as_ref()?;
        s.batches.get(s.active.get(slot)?.as_ref()?)
    }
    pub(in crate::renderer) fn batches(&self) -> impl Iterator<Item = &Batch> {
        self.splits
            .iter()
            .flat_map(|s| s.active.iter().flatten().filter_map(|k| s.batches.get(k)))
    }
    pub(in crate::renderer) fn has_split_casters(&self) -> bool {
        self.batches().any(|b| b.cascades > 0)
    }
    pub(in crate::renderer) fn quad(&self) -> Option<&gpu::Buffer> {
        Some(&self.splits.as_ref()?.gpu.as_ref()?.quad)
    }
    pub(in crate::renderer) fn cull_lights(
        &self,
        encoder: &mut gpu::CommandEncoder,
        queue: &gpu::Queue,
        vps: &[Matrix; NUM_CASCADES],
    ) {
        if !self.has_split_casters() {
            return;
        }
        let gpu = self.splits.as_ref().unwrap().gpu.as_ref().unwrap();
        let planes = vps.map(|vp| crate::scene::extract_frustum_planes(&vp));
        queue.write_buffer(&gpu.lights, 0, bytemuck::cast_slice(&planes));
        let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
            label: Some("cull split casters"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&gpu.shadow);
        for b in self.batches().filter(|b| b.cascades > 0) {
            pass.set_bind_group(0, &b.group, &[]);
            pass.dispatch_workgroups(b.count.div_ceil(GROUP), b.cascades as u32, 1);
        }
    }
}

impl Renderer {
    /// Attach a whole-model atlas to origin-placed, rigid, single-mesh draws.
    /// A zero handle removes it. Unavailable layouts keep the original draw.
    pub fn set_model_imposter(&mut self, model: u64, id: u32) {
        let c = &mut self.material_system.instance_cull;
        if id == 0 && c.splits.is_none() {
            return;
        }
        let s = c.splits.get_or_insert_with(Default::default);
        if s.assets.get(&model) == Some(&id) {
            return;
        }
        s.batches.retain(|k, _| k.model != model);
        if id == 0 {
            s.assets.remove(&model);
            if s.assets.is_empty() {
                c.splits = None;
            }
        } else {
            s.assets.insert(model, id);
        }
    }
    fn lod_cameras(&self) -> [[f32; 4]; 5] {
        let h = self.render_extent().1 as f32;
        let camera = |eye: [f32; 3], p: Matrix| {
            let f = h * p[1][1].abs() * 0.5;
            [
                eye[0],
                eye[1],
                eye[2],
                if p[3][3].abs() > 0.5 { -f } else { f },
            ]
        };
        let mut all = [[0.; 4]; 5];
        all[0] = camera(self.current_camera_pos, self.current_proj_matrix_unjittered);
        if self.rt_color_view.is_none() {
            for i in 0..self.split_view_count() {
                let view = self.preview_split_camera(i);
                all[i as usize + 1] = camera(view.pos, self.camera_projection(view));
            }
        }
        all
    }
    pub(super) fn record_splits(&mut self, encoder: &mut gpu::CommandEncoder, planes: Planes) {
        let Some(sys) = self.imposters.as_ref() else {
            return;
        };
        if self.ray_scene_wanted() || self.pt_active() {
            return;
        }
        let cameras = self.lod_cameras();
        let limits = self.device.limits();
        if limits.max_storage_buffers_per_shader_stage < 5 {
            return;
        }
        let ms = &mut self.material_system;
        let mut keys = HashMap::new();
        let mut pending = Vec::new();
        let s = ms.instance_cull.splits.as_ref().unwrap();
        if s.assets.is_empty() {
            return;
        }
        for cmd in &ms.commands {
            let Some(&asset) = s.assets.get(&cmd.mesh_handle) else {
                continue;
            };
            let Some(info) = cmd.instance.as_ref() else {
                continue;
            };
            let Some(count) = wants_cull(ms, info) else {
                continue;
            };
            let Some(meshes) = self
                .model_gpu_cache
                .get(&cmd.mesh_handle)
                .and_then(Option::as_ref)
            else {
                continue;
            };
            if meshes.len() != 1
                || cmd.mesh_idx != 0
                || cmd.skin.is_some()
                || self.model_skinned.contains(&cmd.mesh_handle)
            {
                continue;
            }
            let mesh = &meshes[0];
            if mesh.local_min[0] > mesh.local_max[0] {
                continue;
            }
            let Some((limit, centre_y, now)) = sys.split_spec(asset) else {
                continue;
            };
            let Some(cascades) = ms.split_cascades(cmd.material) else {
                continue;
            };
            let Some(mat) = ms.pipelines[cmd.material as usize - 1].as_ref() else {
                continue;
            };
            let buffer = ms.instance_buffers[info.buffer_handle as usize - 1]
                .as_ref()
                .unwrap();
            let capacity = buffer.count;
            let bytes = capacity as u64 * 8 * RECORD;
            if bytes > u64::from(limits.max_storage_buffer_binding_size)
                || bytes > limits.max_buffer_size
                || count.div_ceil(GROUP) > limits.max_compute_workgroups_per_dimension
                || !material::prepare(mat, &self.device)
            {
                continue;
            }
            let ordinal = keys
                .entry((cmd.mesh_handle, cmd.material, info.buffer_handle))
                .or_insert(0);
            let key = Key {
                model: cmd.mesh_handle,
                material: cmd.material,
                buffer: info.buffer_handle,
                ordinal: *ordinal,
            };
            *ordinal += 1;
            let draw = self.gpu_driven.mesh_draw(&mesh.geometry, mesh.index_count);
            let indices = draw.index_range();
            let args = [
                [
                    indices.end - indices.start,
                    0,
                    indices.start,
                    draw.base_vertex as u32,
                    0,
                ],
                [6, 0, 0, 0, 0],
            ];
            let [x, y, z] = info.origin;
            let job = Job {
                planes,
                cameras,
                origin_reach: [x, y, z, reach(mesh.local_min, mesh.local_max)],
                lod: [
                    info.cull_margin.unwrap().max(0.),
                    self.imposter_bias,
                    limit,
                    centre_y,
                ],
                count,
                initialized: 0,
                delta: 0.,
                phase: self.draw_frame % 64,
            };
            pending.push((
                cmd.draw_slot,
                key,
                asset,
                now,
                cascades,
                capacity,
                job,
                args,
            ));
        }
        let s = ms.instance_cull.splits.as_mut().unwrap();
        s.batches
            .retain(|_, b| self.draw_frame.wrapping_sub(b.seen) < 180);
        if pending.is_empty() {
            return;
        }
        let pipes = s.gpu.get_or_insert_with(|| Pipelines::new(&self.device));
        let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
            label: Some("select split instances"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipes.camera);
        for (slot, key, asset, now, cascades, capacity, mut job, args) in pending {
            let ortho = self.current_proj_matrix_unjittered[3][3] > 0.5;
            let eye = if ortho {
                std::array::from_fn(|i| self.current_view_matrix[i][2])
            } else {
                self.current_camera_pos
            };
            sys.write_split(
                asset,
                &self.queue,
                self.current_vp_matrix,
                self.velocity_ref_vp,
                eye,
                ortho,
                self.draw_frame,
                std::array::from_fn(|i| self.lighting_uniforms.light_dir[i]),
            );
            let buffer = &ms.instance_buffers[key.buffer as usize - 1]
                .as_ref()
                .unwrap()
                .buffer;
            let make = || Batch::new(&self.device, pipes, buffer, capacity, asset);
            let b = s.batches.entry(key).or_insert_with(make);
            if b.capacity != capacity || b.asset != asset {
                *b = make();
            }
            job.initialized = b.count;
            job.delta = (now - b.time).clamp(0., 0.5) as f32;
            b.seen = self.draw_frame;
            b.time = now;
            b.count = job.count;
            b.cascades = cascades;
            self.queue.write_buffer(&b.job, 0, bytemuck::bytes_of(&job));
            self.queue
                .write_buffer(&b.args, 0, bytemuck::bytes_of(&[args; 1 + NUM_CASCADES]));
            if slot >= s.active.len() {
                s.active.resize(slot + 1, None);
            }
            s.active[slot] = Some(key);
            pass.set_bind_group(0, &b.group, &[]);
            pass.dispatch_workgroups(job.count.div_ceil(GROUP), 1, 1);
        }
    }
}

#[test]
fn validate_split_shader() {
    assert_eq!(std::mem::size_of::<Job>(), 224);
    let code = include_str!("split.wgsl");
    let module =
        naga::front::wgsl::parse_str(code).unwrap_or_else(|e| panic!("{}", e.emit_to_string(code)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(code)));
}
