//! Which triangles of a hair ribbon the strand light pass draws.
//!
//! The pass (`strand_light.rs`) unrolls a mesh into its map once for the ribbons' fronts and once
//! for their backs, and a pixel reads only the face it sees. Before it, two small compute steps
//! (`strand_faces.wgsl`) pose the hair as the picture will show it, find the faces each step of a
//! ribbon shows, and list for each face the triangles whose samples a pixel can read: those within
//! a row of the map of a step that shows the face. The pass then draws the two lists. A triangle
//! near edge-on counts for both faces, one past the edge of the picture for none.
//!
//! It looks at the posed triangles themselves, so it holds however the hair is skinned or morphed.
//! `strand_turn.rs`, which the pass goes by where there are no lists, needs hair that hangs on one
//! joint and has no morph, and leaves a face out only after its vertices and triangles were
//! processed.
//!
//! The samples that are lit are the same bit for bit, so the picture is. `BLOOM_PERF_OFF` and
//! `BLOOM_PERF_AB` have the tag `strand_faces` for the way without lists.

use super::lazy_pipeline::WarmHandle;
use super::strand_light::{Placed, StrandMesh};
use super::*;
use crate::gpu;

const SOURCE: &str = include_str!("../../shaders/strand_faces.wgsl");
const COR: &str = include_str!("../../shaders/common/cor_skin.wgsl");
const WORKGROUP: u32 = 64;
/// Distance between the parameters of two draws.
const PARAMS_STRIDE: u64 = 256;
/// Two indexed indirect draws of five words.
const ARGUMENTS: u64 = 2 * 5 * 4;
/// Rows between a sample and the farthest pixel that reads it: `strand_turn::REACH_ROWS`.
const REACH_ROWS: f32 = super::strand_turn::REACH_ROWS;
/// What rounding moves a corner by, as a share of its largest world coordinate. One rounding is
/// 6e-8; the sum over four joints and the view projection are some fourteen of them, here and in
/// the hair's vertex stage.
const ROUNDING: f32 = 2e-6;
const STORAGE_BUFFERS: u32 = 7;

/// The one or two triangles of a ribbon between two of its steps.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Step {
    /// The second three are one vertex where there is one triangle.
    corners: [u32; 6],
    ribbon: u32,
    /// Where it is on its ribbon, as shares of the longest one.
    from: f32,
    to: f32,
}

/// The triangles by ribbon and step. Empty where they are not one or two to a step that lie side
/// by side: the order they are drawn in would count. `step_of` and `coords` are per vertex:
/// the step on its ribbon, and the ribbon with the length up to it. Every triangle is between
/// two steps that follow each other.
pub(super) fn steps(
    indices: &[u32],
    step_of: &[u32],
    high_side: impl Fn(u32) -> bool,
    coords: &[[f32; 2]],
    longest: f32,
) -> Vec<Step> {
    let mut triangles: Vec<(u32, u32, [u32; 3])> = indices
        .chunks_exact(3)
        .map(|t| [t[0], t[1], t[2]])
        // (one without an area covers nothing)
        .filter(|[a, b, c]| a != b && b != c && c != a)
        .map(|t| {
            let step = t.map(|i| step_of[i as usize]).into_iter().min();
            (coords[t[0] as usize][0] as u32, step.unwrap_or(0), t)
        })
        .collect();
    triangles.sort_unstable();
    // The corner of its step a triangle leaves out: whether that is at the step's end, and its side.
    let left_out = |step: u32, t: [u32; 3]| {
        let ends = t.map(|i| step_of[i as usize] != step);
        let sides = t.map(&high_side);
        // (of four corners, two have each property)
        let odd = |of: [bool; 3]| of.iter().filter(|&&v| v).count() == 1;
        (odd(ends), odd(sides))
    };
    let mut out = Vec::with_capacity(triangles.len() / 2);
    for both in triangles.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
        let (ribbon, step, one) = both[0];
        let mut corners = [one[0], one[1], one[2], one[0], one[0], one[0]];
        match both {
            [_] => {}
            [_, (_, _, two)] => {
                let (a, b) = (left_out(step, one), left_out(step, *two));
                if a.0 == b.0 || a.1 == b.1 {
                    return Vec::new();
                }
                corners[3..].copy_from_slice(two);
            }
            _ => return Vec::new(),
        }
        let at = one.map(|i| coords[i as usize][1] / longest);
        out.push(Step {
            corners,
            ribbon,
            from: at[0].min(at[1]).min(at[2]),
            to: at[0].max(at[1]).max(at[2]),
        });
    }
    out
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    half_size: [f32; 2],
    reach: f32,
    rounding: f32,
    steps: u32,
    shown_at: u32,
    indices_at: u32,
    arguments_at: u32,
}

/// The shader, for hair skinned round its own centres (`cor_skin.rs`) or not.
fn source(centred: bool) -> String {
    if centred {
        format!(
            "{SOURCE}
@group(0) @binding(8) var<storage, read> cor_centers: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read> cor_joints: array<CorPair>;
{COR}
fn round_centre(vertex: u32, local: vec3<f32>, j: vec4<u32>, weights: vec4<f32>) -> vec4<f32> {{
    let centred = cor_skin(vertex, local, j, weights, 0u, joints.matrices[j.x],
        joints.matrices[j.y], joints.matrices[j.z], joints.matrices[j.w]);
    return select(vec4<f32>(0.0), centred.position, centred.position.w > 0.0);
}}
"
        )
    } else {
        format!(
            "{SOURCE}
fn round_centre(vertex: u32, local: vec3<f32>, j: vec4<u32>, weights: vec4<f32>) -> vec4<f32> {{
    return vec4<f32>(0.0);
}}
"
        )
    }
}

struct Pipelines {
    layout: gpu::BindGroupLayout,
    /// `cs_pose`, then `cs_collect`.
    steps: [LazyComputePipeline; 2],
}

impl Pipelines {
    fn new(device: &gpu::Device, centred: bool) -> Self {
        let entry = |binding, ty| gpu::BindGroupLayoutEntry {
            binding,
            visibility: gpu::ShaderStages::COMPUTE,
            ty: gpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let uniform = |binding| entry(binding, gpu::BufferBindingType::Uniform);
        let storage =
            |binding, read_only| entry(binding, gpu::BufferBindingType::Storage { read_only });
        let mut entries = vec![
            uniform(0),
            uniform(1),
            uniform(2),
            storage(3, true),
            storage(4, true),
            storage(5, false),
            storage(6, false),
            storage(7, false),
        ];
        if centred {
            entries.extend([storage(8, true), storage(9, true)]);
        }
        let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("strand_faces"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("strand_faces"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("strand_faces_shader"),
            source: gpu::ShaderSource::Wgsl(source(centred).into()),
        });
        let steps = [
            ("strand_faces_pose", "cs_pose"),
            ("strand_faces_collect", "cs_collect"),
        ]
        .map(|(label, entry_point)| {
            LazyComputePipeline::new(
                device,
                &gpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        });
        Self { layout, steps }
    }

    fn built(&self) -> bool {
        self.steps.iter().all(|step| step.is_built())
    }
}

/// Where the lists of one draw are.
pub(super) struct Listed {
    /// The fronts' and the backs' first byte in `Faces::indices`.
    pub(super) indices: [u64; 2],
    /// The same in `Faces::arguments`.
    pub(super) arguments: [u64; 2],
    /// Triangles of both faces, with none left out.
    triangles: u32,
}

#[derive(Default)]
pub(super) struct Faces {
    /// Draw every triangle for both faces.
    off: bool,
    /// For hair with centres of its own, and for the rest.
    pipelines: [Option<Pipelines>; 2],
    params: Option<gpu::Buffer>,
    shown: Option<gpu::Buffer>,
    pub(super) indices: Option<gpu::Buffer>,
    pub(super) arguments: Option<gpu::Buffer>,
    /// This frame's draws with lists, by their place in `model_draw_commands`.
    pub(super) listed: HashMap<usize, Listed>,
}

impl Faces {
    pub(super) fn reset(&mut self) {
        *self = Self {
            off: self.off,
            ..Default::default()
        };
    }

    fn pipelines(&mut self, device: &gpu::Device, centred: bool) -> &Pipelines {
        self.pipelines[usize::from(centred)].get_or_insert_with(|| Pipelines::new(device, centred))
    }
}

/// Whether the device can make the lists and draw them.
fn supported(device: &gpu::Device) -> bool {
    let limits = device.limits();
    // (reported where indirect draws work at all: `gpu_driven::indirect_usage`)
    (device.features()).contains(gpu::Features::INDIRECT_FIRST_INSTANCE)
        && limits.max_storage_buffers_per_shader_stage >= STORAGE_BUFFERS
        && limits.max_compute_invocations_per_workgroup >= WORKGROUP
        && limits.max_compute_workgroup_size_x >= WORKGROUP
}

/// A buffer of at least `bytes`, kept while it is large enough.
fn grown(
    device: &gpu::Device,
    buffer: &mut Option<gpu::Buffer>,
    label: &'static str,
    bytes: u64,
    usage: gpu::BufferUsages,
) {
    if buffer.as_ref().is_none_or(|b| b.size() < bytes) {
        *buffer = Some(device.create_buffer(&gpu::BufferDescriptor {
            label: Some(label),
            size: bytes.next_multiple_of(1 << 16),
            usage,
            mapped_at_creation: false,
        }));
    }
}

/// One draw to make lists for.
struct Job {
    id: usize,
    centred: bool,
    params: Params,
}

impl Renderer {
    /// Draw every ribbon of the strand light map for both its faces, as without the lists. For
    /// comparison.
    #[doc(hidden)]
    pub fn set_strand_light_lists(&mut self, on: bool) {
        self.strand_light.faces.off = !on;
    }

    /// The triangles of the last frame's lists with none left out, and the buffer that holds what
    /// is drawn: ten words a head, its number of indices for the fronts in the first and for
    /// the backs in the sixth. None while nothing is drawn from lists. For tests.
    #[doc(hidden)]
    pub fn strand_light_lists(&self) -> Option<(u32, usize, &gpu::Buffer)> {
        let faces = &self.strand_light.faces;
        let triangles = faces.listed.values().map(|list| list.triangles).sum();
        let arguments = faces.arguments.as_ref()?;
        (!faces.listed.is_empty()).then_some((triangles, faces.listed.len(), arguments))
    }

    /// Whether the shaders that make the lists are compiled, as far as they were asked for. For
    /// tests.
    #[doc(hidden)]
    pub fn strand_light_lists_ready(&self) -> bool {
        let pipelines = self.strand_light.faces.pipelines.iter();
        pipelines.flatten().all(Pipelines::built)
    }

    /// What to compile in the background for hair that is skinned round its own centres, or not.
    pub(super) fn strand_faces_to_warm(&mut self, centred: bool) -> Vec<WarmHandle> {
        if !supported(&self.device) {
            return Vec::new();
        }
        let pipelines = self.strand_light.faces.pipelines(&self.device, centred);
        let steps = pipelines.steps.iter();
        steps.map(|step| step.warm_handle()).collect()
    }

    /// The draws of `placed` that get lists. A head whose shaders are still compiling in the
    /// background is drawn without, and looks the same.
    fn strand_jobs(&self, faces: &mut Faces, placed: &HashMap<usize, Placed>) -> Vec<Job> {
        let limits = self.device.limits();
        let compiling = self.prewarming.compiling();
        let (width, height) = self.render_extent();
        let pixels_a_metre =
            0.5 * height as f32 * self.current_proj_matrix_unjittered[1][1].abs().max(1.0);
        let (mut shown_at, mut jobs) = (0u32, Vec::new());
        for (&id, place) in placed {
            let command = &self.model_draw_commands[id];
            let centred = self.draw_cor(id).is_some();
            let Some(mesh) = self
                .model_gpu_cache
                .get(&command.cache_handle)
                .and_then(|meshes| meshes.as_ref()?.get(command.mesh_idx))
            else {
                continue;
            };
            let Some((_, count)) = mesh.strands.as_ref().and_then(StrandMesh::steps) else {
                continue;
            };
            let gpu_driven::MeshGeometry::Dedicated {
                vertex,
                layout: VertexLayout::Full96,
                ..
            } = &mesh.geometry
            else {
                continue;
            };
            let end = u64::from(shown_at) + u64::from(count);
            if count.div_ceil(WORKGROUP) > limits.max_compute_workgroups_per_dimension
                || vertex.size().max(end * 48) > limits.max_storage_buffer_binding_size as u64
            {
                continue;
            }
            let pipelines = faces.pipelines(&self.device, centred);
            if compiling && !pipelines.built() {
                continue;
            }
            jobs.push(Job {
                id,
                centred,
                params: Params {
                    half_size: [0.5 * width as f32, 0.5 * height as f32],
                    reach: REACH_ROWS / place.steps() as f32,
                    rounding: ROUNDING * pixels_a_metre,
                    steps: count,
                    shown_at,
                    indices_at: 12 * shown_at,
                    arguments_at: 10 * jobs.len() as u32,
                },
            });
            shown_at = end as u32;
        }
        jobs
    }

    /// Make this frame's lists, ahead of the pass that draws them.
    pub(super) fn record_strand_faces(
        &mut self,
        encoder: &mut gpu::CommandEncoder,
        profiler: &mut crate::profiler::Profiler,
        placed: &HashMap<usize, Placed>,
    ) {
        let mut faces = std::mem::take(&mut self.strand_light.faces);
        faces.listed.clear();
        if !faces.off
            && !self.strand_light.both_faces
            && supported(&self.device)
            && perf_ab::enabled("strand_faces")
        {
            let jobs = self.strand_jobs(&mut faces, placed);
            if !jobs.is_empty() {
                self.record_strand_jobs(encoder, profiler, &mut faces, &jobs);
            }
        }
        self.strand_light.faces = faces;
    }

    fn record_strand_jobs(
        &self,
        encoder: &mut gpu::CommandEncoder,
        profiler: &mut crate::profiler::Profiler,
        faces: &mut Faces,
        jobs: &[Job],
    ) {
        use gpu::BufferUsages as Usage;
        let device = &self.device;
        let steps: u64 = jobs.iter().map(|job| u64::from(job.params.steps)).sum();
        let heads = jobs.len() as u64;
        let (shown, indices) = (steps * 4, steps * 48);
        for (buffer, label, bytes, usage) in [
            (
                &mut faces.params,
                "strand_faces_params",
                heads * PARAMS_STRIDE,
                Usage::UNIFORM | Usage::COPY_DST,
            ),
            (
                &mut faces.shown,
                "strand_faces_shown",
                shown,
                Usage::STORAGE,
            ),
            (
                &mut faces.indices,
                "strand_faces_indices",
                indices,
                Usage::STORAGE | Usage::INDEX,
            ),
            (
                &mut faces.arguments,
                "strand_faces_arguments",
                heads * ARGUMENTS,
                Usage::STORAGE | Usage::INDIRECT | Usage::COPY_DST | Usage::COPY_SRC,
            ),
        ] {
            grown(device, buffer, label, bytes, usage);
        }
        let held = |buffer: &Option<gpu::Buffer>| buffer.clone().expect("made above");
        let (params, shown) = (held(&faces.params), held(&faces.shown));
        let (indices, arguments) = (held(&faces.indices), held(&faces.arguments));
        let mut words = vec![0u8; jobs.len() * PARAMS_STRIDE as usize];
        for (job, to) in jobs.iter().zip(words.chunks_mut(PARAMS_STRIDE as usize)) {
            to[..std::mem::size_of::<Params>()].copy_from_slice(bytemuck::bytes_of(&job.params));
        }
        self.queue.write_buffer(&params, 0, &words);
        // No index yet, one instance.
        let none = vec![[0u32, 1, 0, 0, 0]; 2 * jobs.len()];
        (self.queue).write_buffer(&arguments, 0, bytemuck::cast_slice(&none));
        let groups: Vec<gpu::BindGroup> = (jobs.iter().enumerate())
            .map(|(at, job)| {
                let params = gpu::BufferBinding {
                    buffer: &params,
                    offset: at as u64 * PARAMS_STRIDE,
                    size: std::num::NonZeroU64::new(std::mem::size_of::<Params>() as u64),
                };
                let layout = &faces.pipelines[usize::from(job.centred)]
                    .as_ref()
                    .expect("made for the job")
                    .layout;
                self.strand_faces_group(job, layout, params, [&shown, &indices, &arguments])
            })
            .collect();
        profiler.begin("strand_faces");
        {
            let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
                label: Some("strand_faces"),
                timestamp_writes: profiler.compute_pass_timestamp_writes("strand_faces"),
            });
            for step in 0..2 {
                for (job, group) in jobs.iter().zip(&groups) {
                    let pipelines = faces.pipelines[usize::from(job.centred)].as_ref();
                    pass.set_pipeline(pipelines.expect("made for the job").steps[step].get());
                    pass.set_bind_group(0, group, &[]);
                    pass.dispatch_workgroups(job.params.steps.div_ceil(WORKGROUP), 1, 1);
                }
            }
        }
        profiler.end("strand_faces");
        for job in jobs {
            let indices = u64::from(job.params.indices_at) * 4;
            let arguments = u64::from(job.params.arguments_at) * 4;
            let command = &self.model_draw_commands[job.id];
            let mesh = &self.model_gpu_cache[&command.cache_handle]
                .as_ref()
                .expect("placed draws are cached")[command.mesh_idx];
            faces.listed.insert(
                job.id,
                Listed {
                    indices: [indices, indices + u64::from(job.params.steps) * 24],
                    arguments: [arguments, arguments + ARGUMENTS / 2],
                    triangles: mesh.index_count / 3 * 2,
                },
            );
        }
    }

    /// What the two steps read and write for one draw.
    fn strand_faces_group(
        &self,
        job: &Job,
        layout: &gpu::BindGroupLayout,
        params: gpu::BufferBinding<'_>,
        [shown, indices, arguments]: [&gpu::Buffer; 3],
    ) -> gpu::BindGroup {
        let command = &self.model_draw_commands[job.id];
        let mesh = &self.model_gpu_cache[&command.cache_handle]
            .as_ref()
            .expect("placed draws are cached")[command.mesh_idx];
        let (steps, _) = (mesh.strands.as_ref().and_then(StrandMesh::steps)).expect("it has steps");
        let (draw, _, _) = self
            .gpu_driven
            .mesh_draw_localized(&mesh.geometry, mesh.index_count);
        let morphed =
            self.morph
                .vertex_buffer(command.cache_handle, command.joint_offset, command.mesh_idx);
        let page = joint_pages::joint_page_of(command.joint_offset);
        let palette = match page.checked_sub(1) {
            None => &self.joint_buffer,
            Some(extra) => &self.joint_extra_pages[extra].buffer,
        };
        let uniforms = gpu::BufferBinding {
            buffer: &self.model_uniform_pool,
            offset: (command.uniform_slot * MODEL_UNIFORM_STRIDE) as u64,
            size: std::num::NonZeroU64::new(std::mem::size_of::<Uniforms3D>() as u64),
        };
        let mut bound = vec![
            gpu::BindingResource::Buffer(uniforms),
            gpu::BindingResource::Buffer(params),
            palette.as_entire_binding(),
            morphed.unwrap_or(draw.vertex).as_entire_binding(),
            steps.as_entire_binding(),
            shown.as_entire_binding(),
            indices.as_entire_binding(),
            arguments.as_entire_binding(),
        ];
        if job.centred {
            let centers = &mesh.cor.as_ref().expect("the draw has centres").centers;
            let rotations = &self.cor.as_ref().expect("the draw has centres").pages[&page];
            bound.extend([centers.as_entire_binding(), rotations.as_entire_binding()]);
        }
        let entries: Vec<gpu::BindGroupEntry<'_>> = (bound.into_iter().enumerate())
            .map(|(binding, resource)| gpu::BindGroupEntry {
                binding: binding as u32,
                resource,
            })
            .collect();
        self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("strand_faces"),
            layout,
            entries: &entries,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two ribbons of three steps with the second first, `quads` as triangles of (ribbon, step).
    fn listed(change: impl Fn(&mut Vec<u32>)) -> Vec<Step> {
        // Vertex `6 * ribbon + 2 * step + side`.
        let mut indices = Vec::new();
        for a in [6, 8, 2, 0] {
            indices.extend([a, a + 2, a + 1, a + 1, a + 2, a + 3]);
        }
        change(&mut indices);
        let step_of: Vec<u32> = (0..12).map(|i| i % 6 / 2).collect();
        let coords: Vec<[f32; 2]> = (0..12)
            .map(|i| [(i / 6) as f32, (i % 6 / 2) as f32])
            .collect();
        steps(&indices, &step_of, |i| i % 2 == 1, &coords, 4.0)
    }

    #[test]
    fn the_steps_follow_each_other_along_each_ribbon() {
        let steps = listed(|_| {});
        let at: Vec<_> = steps.iter().map(|s| (s.ribbon, s.from, s.to)).collect();
        assert_eq!(
            at,
            [
                (0, 0.0, 0.25),
                (0, 0.25, 0.5),
                (1, 0.0, 0.25),
                (1, 0.25, 0.5)
            ]
        );
        assert_eq!(steps[0].corners, [0, 2, 1, 1, 2, 3]);
        assert_eq!(
            steps,
            listed(|indices| indices.rotate_left(3)),
            "in any order"
        );
        let _ = std::io::Write::write_fmt(
            &mut std::io::stderr(),
            format_args!("strand light: {} steps of two triangles\n", steps.len()),
        );
    }

    #[test]
    fn a_step_may_have_one_triangle() {
        let steps = listed(|indices| indices.truncate(21));
        assert_eq!(steps.len(), 4);
        assert_eq!(steps[0].corners, [0, 2, 1, 0, 0, 0]);
        // One without an area is none.
        let more = listed(|indices| {
            indices.truncate(21);
            indices.extend([1, 1, 3]);
        });
        assert_eq!(more, steps);
    }

    /// Where triangles lie over each other, the last one drawn is the one in the map.
    #[test]
    fn triangles_over_each_other_have_no_steps() {
        assert!(listed(|indices| indices.extend([0, 1, 2])).is_empty());
        // Two of a step that share an edge along the ribbon, not its diagonal.
        let over = listed(|indices| {
            indices.truncate(21);
            indices.extend([0, 2, 3]);
        });
        assert!(over.is_empty());
    }

    #[test]
    fn the_shader_reads_what_rust_writes() {
        assert_eq!(std::mem::size_of::<Step>(), 36);
        assert_eq!(std::mem::size_of::<Params>(), 32);
        assert_eq!(std::mem::size_of::<Vertex3D>(), 24 * 4);
        assert_eq!(std::mem::offset_of!(Vertex3D, joints), 12 * 4);
        assert_eq!(std::mem::offset_of!(Vertex3D, weights), 16 * 4);
        for centred in [false, true] {
            let code = source(centred);
            let module = naga::front::wgsl::parse_str(&code)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
        }
    }
}
