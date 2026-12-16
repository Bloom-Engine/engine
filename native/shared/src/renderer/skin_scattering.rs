//! Subsurface scattering on skin: the light that enters the skin leaves it a few
//! millimetres away, red farthest. Opt-in and decided at startup; without it no
//! target, pipeline, pass or shader instruction is added.
//!
//! - [`store_requested`] (`setSkinScatteringCapacity`), before the window: the
//!   main pass gets a fifth colour target. Every pipeline drawn in that pass
//!   declares it with write mask 0; only the skin profile's pipelines write it.
//! - `Renderer::set_skin_scattering` (`setSkinScattering`): the profile, as the
//!   per-channel scattering radius in millimetres and the skin's mean albedo.
//!   Three zero radii turn it off again (the skin keeps its wrap).
//!
//! The skin's shader still shades completely into the HDR target. Beside it, it
//! writes the light ENTERING the skin (its diffuse light without the albedo)
//! and the view depth. Two passes right after the opaque pass, before anything
//! translucent is drawn, spread that light along the surface and add
//! `albedo * (spread - unspread)` to the HDR target: where the light does not
//! change over a few millimetres the sum is zero and the picture is untouched,
//! so the albedo map keeps every pore (the scattering of a photographed albedo
//! is already in the photograph) and the 8-bit albedo target is only ever
//! multiplied into a difference.
//!
//! The profile is Burley's normalized diffusion (Christensen and Burley 2015),
//! `R(r) = (e^(-r/d) + e^(-r/3d)) / (8 pi d r)`. The radius is taken as Cycles
//! takes its random walk's: the mean free path is `radius / 4 pi`, and
//! `d = mean free path / s` with `s = 1.9 - A + 3.5 (A - 0.8)^2` for the surface
//! albedo A (Burley's fit by mean free path, the one Cycles pairs with that
//! random walk). The two passes are one-dimensional, so each
//! weights its taps by the profile integrated across the other axis, which is
//! `(K0(x/d) + K0(x/3d)) / (4 pi d)`: exact for a shadow edge along either
//! screen axis, narrower in its tails along a diagonal one. A tap's distance is
//! the length of the path over the surface from the centre to it, measured
//! through the taps between, so a surface seen at a slant or curving away is
//! spread by its own millimetres and nothing crosses a step in depth.
//!
//! Transmission (an ear, a nose wing, a finger against the sun): where a
//! character shadow tile covers the skin, the tile's depth gives the thickness of
//! what the sun crossed to reach a surface facing away from it, and the light
//! that comes through is Kubelka and Munk's for a layer that thick whose
//! reflectance when infinitely thick is the albedo, falling off with the
//! diffusion length of the random walk the radius stands for
//! (`mean free path / sqrt(3 (1 - alpha))`, alpha by Cycles' van de Hulst fit).
//! Burley's fit ends sooner than that walk's far tail, so the passes above do
//! not carry this light. It is weighted by the squared cosine between the
//! surface and the sun: a slab crossed squarely gets all of it, and round a
//! convex terminator, where the chord is short but the light would have to
//! enter and leave at a graze, the surface kernel is left to itself. The tile
//! holds the nearest caster of any kind, so a cloth within millimetres on the
//! sun's side of a thin piece of skin counts as skin. Faded out as a tile's
//! texel passes 1.5 to 4 mm. Sun only.
//!
//! What it does not do: screen-space indirect light is added later, at the
//! composite, and is not spread (it does not change over millimetres). Under an
//! orthographic camera the path over the surface is measured in the image plane
//! only. Not created where the scene shader is reduced (low tier, mobile).

use super::lazy_pipeline::LazyRenderPipeline;
use super::{Renderer, HDR_FORMAT};
use crate::gpu;
use std::sync::atomic::{AtomicBool, Ordering};

/// rgb: the light entering the skin; a: view depth in metres, 0 where no skin is.
pub(super) const SKIN_LIGHT_FORMAT: gpu::TextureFormat = gpu::TextureFormat::Rgba16Float;
/// Colour targets of the main pass with the skin's.
const MAIN_PASS_TARGETS: u32 = 5;
const LUT_WIDTH: u32 = 256;
/// Taps on each side of the centre, per pass.
const TAPS: u32 = 12;
/// The kernel is cut where this share of it is left, in its widest channel.
const TAIL: f64 = 0.002;

static REQUESTED: AtomicBool = AtomicBool::new(false);
static LATE_LOGGED: AtomicBool = AtomicBool::new(false);
static DECIDED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Ask for the skin's colour target. Only before the window is created: the
/// main pass's pipelines are built with or without it. A late call returns
/// false and says so once in the log.
pub fn store_requested(on: bool) -> bool {
    if DECIDED.get().is_some() {
        if !LATE_LOGGED.swap(true, Ordering::Relaxed) {
            eprintln!(
                "bloom: setSkinScatteringCapacity({on}) came after the renderer was built; \
                 call it before initWindow. Ignored."
            );
        }
        return false;
    }
    REQUESTED.store(on, Ordering::Relaxed);
    true
}

/// Whether a device is to be asked for the fifth colour attachment.
pub(crate) fn requested() -> bool {
    REQUESTED.load(Ordering::Relaxed) && !cfg!(lean_mrt)
}

/// Decide, once per process and before any main-pass pipeline is built, whether
/// the skin's target exists.
pub(crate) fn decide(device: &gpu::Device) -> bool {
    *DECIDED.get_or_init(|| {
        if !requested() {
            return false;
        }
        if super::scene_shading_reduced() {
            eprintln!("bloom: skin scattering is not available with the reduced scene shader");
            return false;
        }
        let limit = device.limits().max_color_attachments;
        if limit < MAIN_PASS_TARGETS {
            eprintln!(
                "bloom: skin scattering needs {MAIN_PASS_TARGETS} colour attachments, \
                 this device has {limit}. Off."
            );
            return false;
        }
        let (bytes, room) = (
            main_pass_bytes_per_sample(),
            device.limits().max_color_attachment_bytes_per_sample,
        );
        if room < bytes {
            eprintln!(
                "bloom: skin scattering makes the main pass {bytes} bytes a sample, \
                 this device takes {room}. Off."
            );
            return false;
        }
        true
    })
}

/// The main pass's colour attachments with the skin's, in bytes a sample as
/// WebGPU counts them: each format's cost as a render target (which is not its
/// size: RGBA8 counts 8), placed at its component alignment.
fn main_pass_bytes_per_sample() -> u32 {
    [
        HDR_FORMAT,
        super::MATERIAL_FORMAT,
        super::VELOCITY_FORMAT,
        gpu::TextureFormat::Rgba8Unorm,
        SKIN_LIGHT_FORMAT,
    ]
    .iter()
    .fold(0, |total, format| {
        let align = format.target_component_alignment().unwrap_or(1);
        total.div_ceil(align) * align + format.target_pixel_byte_cost().unwrap_or(0)
    })
}

/// What [`decide`] decided; false before any renderer exists (shader-source
/// unit tests then see the canonical targets).
pub(crate) fn decided() -> bool {
    DECIDED.get().copied().unwrap_or(false)
}

/// The main pass's colour targets as the scene's ordinary pipelines write them:
/// the HDR colour (blended as given), the material ids (replaced, so the slot
/// holds the topmost fragment's material and not a blend), the velocity and the
/// albedo; and the skin's target, unwritten, where it exists.
pub(super) fn main_pass_targets(
    hdr_blend: Option<gpu::BlendState>,
) -> Vec<Option<gpu::ColorTargetState>> {
    let target = |format, blend| {
        Some(gpu::ColorTargetState {
            format,
            blend,
            write_mask: gpu::ColorWrites::ALL,
        })
    };
    main_targets(
        &[
            target(super::HDR_FORMAT, hdr_blend),
            target(super::MATERIAL_FORMAT, None),
            target(super::VELOCITY_FORMAT, None),
            target(gpu::TextureFormat::Rgba8Unorm, None),
        ],
        false,
    )
}

/// The main pass's colour targets as a pipeline declares them: `base`, and the
/// skin's target after them where it exists. Only the skin's pipelines write it.
pub(crate) fn main_targets(
    base: &[Option<gpu::ColorTargetState>],
    writes_skin: bool,
) -> Vec<Option<gpu::ColorTargetState>> {
    let mut targets = base.to_vec();
    if decided() {
        targets.push(Some(gpu::ColorTargetState {
            format: SKIN_LIGHT_FORMAT,
            blend: None,
            write_mask: if writes_skin {
                gpu::ColorWrites::ALL
            } else {
                gpu::ColorWrites::empty()
            },
        }));
    }
    targets
}

/// `base` with the skin's attachment after it where it exists.
pub(super) fn main_attachments<'a>(
    base: &[Option<gpu::ColorTarget<'a>>],
    skin: Option<&'a gpu::TextureView>,
    load: gpu::LoadOp<gpu::Color>,
    store: gpu::StoreOp,
) -> Vec<Option<gpu::ColorTarget<'a>>> {
    let mut attachments = base.to_vec();
    if let Some(view) = skin {
        attachments.push(Some(gpu::ColorTarget::new(view, load, store)));
    }
    attachments
}

/// The integral of the modified Bessel function K0 from `x` to infinity
/// (the Bickley function Ki1): `int_0^inf exp(-x cosh t) / cosh t dt`.
fn ki1(x: f64) -> f64 {
    if x <= 0.0 {
        return std::f64::consts::FRAC_PI_2;
    }
    // (the integrand is below 1e-17 where x cosh t passes 40, and 2 / e^t beyond t = 40)
    let end = (40.0 / x).max(1.0).acosh().min(40.0);
    let steps = 2000;
    let h = end / steps as f64;
    let f = |t: f64| (-x * t.cosh()).exp() / t.cosh();
    // Simpson
    let mut sum = f(0.0) + f(end);
    for i in 1..steps {
        sum += f(i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
    }
    sum * h / 3.0
}

/// The share of one channel's kernel farther than `x` from the centre, on both
/// sides together: 1 at 0. `d` in the unit of `x`.
fn survival(x: f64, d: f64) -> f64 {
    (ki1(x / d) + 3.0 * ki1(x / (3.0 * d))) / (2.0 * std::f64::consts::PI)
}

/// Burley's shape parameter for a surface albedo, by the mean free path
/// (Christensen and Burley 2015, equation 6).
fn burley_s(albedo: f64) -> f64 {
    1.9 - albedo + 3.5 * (albedo - 0.8) * (albedo - 0.8)
}

/// The mean free path a scattering radius stands for: Cycles' convention for
/// its random walk and its Burley profile alike (`0.25 / pi`).
const MEAN_FREE_PATH_PER_RADIUS: f64 = 0.25 * std::f64::consts::FRAC_1_PI;

/// The single-scatter albedo at which an isotropic random walk reflects the
/// surface albedo: Cycles' fit (van de Hulst), at anisotropy 0.
fn single_scatter_albedo(albedo: f64) -> f64 {
    let blend = albedo.powf(0.25);
    let alpha = (1.0 - blend)
        * 1.826_052_378_2
        * (5.112_467_903_288 * albedo).atan().powf(1.096_861_024_24)
        + blend
            * 0.496_310_210_422
            * (4.235_009_036_500_88 * albedo)
                .atan()
                .powf(2.406_029_994_08);
    alpha.clamp(0.0, 0.999_999)
}

/// What comes through a layer of skin, per channel, as WGSL constants for the
/// skin's shader: 1 / diffusion length (1/m) and Kubelka and Munk's a and b.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Transmission {
    pub inv_length: [f32; 3],
    pub a: [f32; 3],
    pub b: [f32; 3],
}

impl Transmission {
    fn new(radius_mm: [f32; 3], albedo: [f32; 3]) -> Self {
        let channel = |c: usize| {
            let reflectance = (albedo[c] as f64).clamp(0.01, 0.99);
            let mean_free_path = radius_mm[c] as f64 * 1.0e-3 * MEAN_FREE_PATH_PER_RADIUS;
            let alpha = single_scatter_albedo(reflectance);
            let length = mean_free_path / (3.0 * (1.0 - alpha)).sqrt();
            let a = 0.5 * (1.0 / reflectance + reflectance);
            (
                if length > 0.0 { 1.0 / length } else { 1.0e9 },
                a,
                (a * a - 1.0).sqrt(),
            )
        };
        let (r, g, b) = (channel(0), channel(1), channel(2));
        Self {
            inv_length: [r.0 as f32, g.0 as f32, b.0 as f32],
            a: [r.1 as f32, g.1 as f32, b.1 as f32],
            b: [r.2 as f32, g.2 as f32, b.2 as f32],
        }
    }

    /// The share of the light on one face that leaves the other, `thickness` metres on.
    #[cfg(test)]
    fn through(&self, c: usize, thickness: f32) -> f32 {
        let x = thickness * self.inv_length[c];
        self.b[c] / (self.a[c] * x.sinh() + self.b[c] * x.cosh())
    }
}

/// The most reads of the character tile for the skin's contact term.
const CONTACT_TAPS_MOST: u32 = 24;

/// A profile as the passes read it.
#[derive(Clone, Debug, PartialEq)]
struct Profile {
    transmission: Transmission,
    /// Burley's d per channel, metres.
    d: [f64; 3],
    /// Where the kernel is cut, metres.
    reach: f32,
    /// The mean distance light travels along one screen axis, widest channel, metres.
    mean: f32,
    /// `LUT_WIDTH` texels of the three channels' survival, at `reach * (i / (W - 1))^2`.
    lut: Vec<[f32; 4]>,
}

impl Profile {
    fn new(radius_mm: [f32; 3], albedo: [f32; 3]) -> Self {
        let d: [f64; 3] = std::array::from_fn(|c| {
            radius_mm[c] as f64 * 1.0e-3 * MEAN_FREE_PATH_PER_RADIUS
                / burley_s(albedo[c].clamp(0.0, 1.0) as f64)
        });
        let widest = d.iter().cloned().fold(0.0, f64::max);
        // the kernel's tail is its e^(-x/3d) term: walk outward in steps of d
        let mut reach = widest;
        while survival(reach, widest) > TAIL && reach < 200.0 * widest {
            reach += 0.5 * widest;
        }
        let lut = (0..LUT_WIDTH)
            .map(|i| {
                let t = i as f64 / (LUT_WIDTH - 1) as f64;
                let x = reach * t * t;
                let s = |c: usize| {
                    if i + 1 == LUT_WIDTH || d[c] <= 0.0 {
                        0.0
                    } else {
                        survival(x, d[c]) as f32
                    }
                };
                [s(0), s(1), s(2), 0.0]
            })
            .collect();
        Self {
            transmission: Transmission::new(radius_mm, albedo),
            d,
            reach: reach as f32,
            // int |x| K(x) dx over the line-spread kernel = 5 d / pi
            mean: (5.0 * widest / std::f64::consts::PI) as f32,
            lut,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    /// xy: 1 / proj[0][0], 1 / proj[1][1]; z: 1 under an orthographic camera; w: the kernel's reach, metres.
    view: [f32; 4],
    /// xy: the target's size in pixels; z, w: view depth from the depth buffer, `w / (depth - z)`.
    size: [f32; 4],
}

struct Targets {
    width: u32,
    height: u32,
    skin: gpu::TextureView,
    spread: gpu::TextureView,
    /// [across, down], built when first recorded.
    bind_groups: Option<[gpu::BindGroup; 2]>,
}

struct Gpu {
    params: gpu::FrameBuffer<Params>,
    layout: gpu::BindGroupLayout,
    across: LazyRenderPipeline,
    down: LazyRenderPipeline,
    lut: gpu::Texture,
    lut_view: gpu::TextureView,
    sampler: gpu::Sampler,
}

/// The renderer's skin scattering. Empty unless [`decided`].
#[derive(Default)]
pub(super) struct SkinScattering {
    profile: Option<Profile>,
    /// The quality tier's word (`set_skin_scattering_enabled`).
    disabled: bool,
    gpu: Option<Gpu>,
    targets: Option<Targets>,
    /// Diagnostic (`set_skin_scattering_spread`): the two passes are left out.
    unspread: bool,
    /// Reads of the character tile for the skin's contact term; 0: the most.
    contact_taps: u32,
    /// A skin pipeline wrote the target in this frame's main pass.
    drawn: std::cell::Cell<bool>,
}

impl SkinScattering {
    /// The skin's pipelines write the target and the passes run.
    pub(super) fn active(&self) -> bool {
        self.profile.is_some() && !self.disabled && self.targets.is_some()
    }

    /// The mean scattering distance the skin's shader fades its wrap by, metres; 0 when off.
    pub(super) fn shader_scale(&self) -> f32 {
        match &self.profile {
            Some(profile) if self.active() => profile.mean,
            _ => 0.0,
        }
    }

    /// Reads of the character tile for the skin's contact term.
    pub(super) fn contact_taps(&self) -> u32 {
        if self.contact_taps == 0 {
            CONTACT_TAPS_MOST
        } else {
            self.contact_taps
        }
    }

    /// What the skin's shader lets through thin skin; none without a profile.
    pub(super) fn transmission(&self) -> Option<Transmission> {
        self.profile.as_ref().map(|p| p.transmission)
    }

    /// The main pass's fifth attachment, where it exists.
    pub(super) fn target(&self) -> Option<&gpu::TextureView> {
        self.targets.as_ref().map(|t| &t.skin)
    }

    pub(super) fn mark_drawn(&self) {
        self.drawn.set(true);
    }

    /// (Re)create the targets at the render size. Nothing unless [`decided`].
    pub(super) fn resize(&mut self, device: &gpu::Device, width: u32, height: u32) {
        if !decide(device) {
            return;
        }
        if self
            .targets
            .as_ref()
            .is_some_and(|t| (t.width, t.height) == (width, height))
        {
            return;
        }
        let target = |label: &str| {
            device
                .create_texture(&gpu::TextureDescriptor {
                    label: Some(label),
                    size: gpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: gpu::TextureDimension::D2,
                    format: SKIN_LIGHT_FORMAT,
                    usage: gpu::TextureUsages::RENDER_ATTACHMENT
                        | gpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&gpu::TextureViewDescriptor::default())
        };
        self.targets = Some(Targets {
            width,
            height,
            skin: target("skin_light_rt"),
            spread: target("skin_light_spread_rt"),
            bind_groups: None,
        });
    }

    /// Drop what holds the renderer's other render-target views (they are being replaced).
    pub(super) fn drop_target_bindings(&mut self) {
        if let Some(targets) = &mut self.targets {
            targets.bind_groups = None;
        }
    }

    /// Bytes of the two targets, for a report.
    pub(super) fn target_bytes(&self) -> u64 {
        self.targets
            .as_ref()
            .map_or(0, |t| 2 * 8 * t.width as u64 * t.height as u64)
    }
}

impl Gpu {
    fn new(device: &gpu::Device) -> Self {
        let fragment = gpu::ShaderStages::FRAGMENT;
        let texture =
            |binding: u32, sample_type: gpu::TextureSampleType| gpu::BindGroupLayoutEntry {
                binding,
                visibility: fragment,
                ty: gpu::BindingType::Texture {
                    sample_type,
                    view_dimension: gpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            };
        let float = gpu::TextureSampleType::Float { filterable: true };
        let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("skin_scatter_layout"),
            entries: &[
                gpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: fragment,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                texture(1, float),
                texture(2, float),
                texture(3, gpu::TextureSampleType::Depth),
                texture(4, float),
                texture(5, float),
                gpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: fragment,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("skin_scatter_shader"),
            source: gpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("skin_scatter_pl"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let pipeline = |label: &str, entry: &str, target: gpu::ColorTargetState| {
            LazyRenderPipeline::new(
                device,
                &gpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    vertex: gpu::VertexState {
                        module: &module,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(gpu::FragmentState {
                        module: &module,
                        entry_point: Some(entry),
                        targets: &[Some(target)],
                        compilation_options: Default::default(),
                    }),
                    primitive: gpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: gpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        let across = pipeline(
            "skin_scatter_across_pipeline",
            "fs_across",
            gpu::ColorTargetState {
                format: SKIN_LIGHT_FORMAT,
                blend: None,
                write_mask: gpu::ColorWrites::ALL,
            },
        );
        let down = pipeline(
            "skin_scatter_down_pipeline",
            "fs_down",
            gpu::ColorTargetState {
                format: HDR_FORMAT,
                // colour += albedo * (spread - unspread), which is negative where light
                // leaves; the target's alpha is the scene's and stays.
                blend: Some(gpu::BlendState {
                    color: gpu::BlendComponent {
                        src_factor: gpu::BlendFactor::One,
                        dst_factor: gpu::BlendFactor::One,
                        operation: gpu::BlendOperation::Add,
                    },
                    alpha: gpu::BlendComponent {
                        src_factor: gpu::BlendFactor::Zero,
                        dst_factor: gpu::BlendFactor::One,
                        operation: gpu::BlendOperation::Add,
                    },
                }),
                write_mask: gpu::ColorWrites::COLOR,
            },
        );
        let lut = device.create_texture(&gpu::TextureDescriptor {
            label: Some("skin_scatter_lut"),
            size: gpu::Extent3d {
                width: LUT_WIDTH,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Rgba16Float,
            usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let lut_view = lut.create_view(&gpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("skin_scatter_sampler"),
            address_mode_u: gpu::AddressMode::ClampToEdge,
            address_mode_v: gpu::AddressMode::ClampToEdge,
            address_mode_w: gpu::AddressMode::ClampToEdge,
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            params: device.create_frame_buffer::<Params>("skin_scatter_params"),
            layout,
            across,
            down,
            lut,
            lut_view,
            sampler,
        }
    }

    fn upload(&self, queue: &gpu::Queue, profile: &Profile) {
        let texels: Vec<[u16; 4]> = profile
            .lut
            .iter()
            .map(|t| t.map(|v| half::f16::from_f32(v).to_bits()))
            .collect();
        queue.write_texture(
            gpu::TexelCopyTextureInfo {
                texture: &self.lut,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&texels),
            gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(LUT_WIDTH * 8),
                rows_per_image: Some(1),
            },
            gpu::Extent3d {
                width: LUT_WIDTH,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
    }
}

fn shader_source() -> String {
    include_str!("../../shaders/common/skin_scatter.wgsl").replace(
        "const TAPS: i32 = 12;",
        &format!("const TAPS: i32 = {TAPS};"),
    )
}

impl Renderer {
    /// The skin's scattering profile: the per-channel scattering radius in
    /// millimetres (as Cycles' random walk takes its subsurface radius) and the
    /// skin's mean albedo, which shapes the profile. Three
    /// zero radii turn the scattering off. False if the values are out of range
    /// or the skin's target was not reserved before the window
    /// ([`store_requested`]).
    pub fn set_skin_scattering(&mut self, radius_mm: [f32; 3], albedo: [f32; 3]) -> bool {
        if radius_mm.iter().any(|r| !(0.0..=100.0).contains(r))
            || albedo.iter().any(|a| !(0.0..=1.0).contains(a))
        {
            return false;
        }
        if !decided() {
            return false;
        }
        let profile = (radius_mm != [0.0; 3]).then(|| Profile::new(radius_mm, albedo));
        if profile == self.skin_scattering.profile {
            return true;
        }
        if let Some(profile) = &profile {
            let gpu = self
                .skin_scattering
                .gpu
                .get_or_insert_with(|| Gpu::new(&self.device));
            gpu.upload(&self.queue, profile);
        }
        self.skin_scattering.profile = profile;
        // (the transmission's constants are in the skin's shader)
        self.rebuild_skin_scattering_pipelines();
        self.rebind_skin_profiles();
        true
    }

    /// The quality tier's switch; the profile is kept.
    pub fn set_skin_scattering_enabled(&mut self, on: bool) {
        if self.skin_scattering.disabled == on {
            self.skin_scattering.disabled = !on;
            self.rebind_skin_profiles();
        }
    }

    /// How many reads of its character's shadow tile a skin fragment makes for
    /// what lies close over it (shaders/common/skin_contact.wgsl): 4 to 24.
    /// 24 by default and on the ultra preset, 12 on preset 3.
    pub fn set_skin_contact_taps(&mut self, taps: u32) {
        let taps = taps.clamp(4, CONTACT_TAPS_MOST);
        if taps != self.skin_scattering.contact_taps() {
            self.skin_scattering.contact_taps = taps;
            self.rebuild_skin_scattering_pipelines();
        }
    }

    /// Diagnostic: leave the two passes out while the skin keeps the scattering
    /// variant of its shader, to see or measure what the passes alone add.
    pub fn set_skin_scattering_spread(&mut self, on: bool) {
        self.skin_scattering.unspread = !on;
    }

    /// Bytes the skin's two targets hold; 0 without them.
    pub fn skin_scattering_target_bytes(&self) -> u64 {
        self.skin_scattering.target_bytes()
    }

    /// Spread the light the skin's pipelines wrote in the main pass and add the
    /// difference to the HDR target. Nothing when no skin was drawn.
    pub(super) fn record_skin_scattering(
        &mut self,
        encoder: &mut gpu::CommandEncoder,
        profiler: &mut crate::profiler::Profiler,
    ) {
        // (BLOOM_SKIP=skin_scattering: the skin's own shading as it is before the passes)
        if !self.skin_scattering.drawn.replace(false)
            || !self.skin_scattering.active()
            || self.skin_scattering.unspread
            || self.dbg_skip("skin_scattering")
        {
            return;
        }
        let state = &mut self.skin_scattering;
        let (Some(profile), Some(gpu), Some(targets)) =
            (&state.profile, &state.gpu, &mut state.targets)
        else {
            return;
        };
        profiler.begin("skin_scattering");
        let p = self.current_proj_matrix;
        let orthographic = p[3][3] != 0.0;
        gpu.params.write(
            &self.queue,
            &Params {
                view: [
                    1.0 / p[0][0],
                    1.0 / p[1][1],
                    if orthographic { 1.0 } else { 0.0 },
                    profile.reach,
                ],
                size: [
                    targets.width as f32,
                    targets.height as f32,
                    if orthographic { 0.0 } else { p[2][2] / p[2][3] },
                    p[3][2],
                ],
            },
        );
        let bind_groups = targets.bind_groups.get_or_insert_with(|| {
            let group = |label: &str, source: &gpu::TextureView| {
                self.device.create_bind_group(&gpu::BindGroupDescriptor {
                    label: Some(label),
                    layout: &gpu.layout,
                    entries: &[
                        gpu::BindGroupEntry {
                            binding: 0,
                            resource: gpu.params.as_entire_binding(),
                        },
                        gpu::BindGroupEntry {
                            binding: 1,
                            resource: gpu::BindingResource::TextureView(source),
                        },
                        gpu::BindGroupEntry {
                            binding: 2,
                            resource: gpu::BindingResource::TextureView(&targets.skin),
                        },
                        gpu::BindGroupEntry {
                            binding: 3,
                            resource: gpu::BindingResource::TextureView(&self.depth_view),
                        },
                        gpu::BindGroupEntry {
                            binding: 4,
                            resource: gpu::BindingResource::TextureView(&self.albedo_rt_view),
                        },
                        gpu::BindGroupEntry {
                            binding: 5,
                            resource: gpu::BindingResource::TextureView(&gpu.lut_view),
                        },
                        gpu::BindGroupEntry {
                            binding: 6,
                            resource: gpu::BindingResource::Sampler(&gpu.sampler),
                        },
                    ],
                })
            };
            [
                group("skin_scatter_across_bg", &targets.skin),
                group("skin_scatter_down_bg", &targets.spread),
            ]
        });
        crate::graph_step!(encoder, "skin_scatter_across");
        {
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("skin_scatter_across"),
                color: &[Some(gpu::ColorTarget::new(
                    &targets.spread,
                    gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                    gpu::StoreOp::Store,
                ))],
                depth: None,
                timestamps: profiler.pass_timestamp_writes("skin_scatter_across"),
            });
            pass.set_pipeline(&gpu.across);
            pass.set_bind_group(0, &bind_groups[0], &[]);
            pass.draw(0..3, 0..1);
        }
        crate::graph_leave!(encoder, "skin_scatter_across");
        crate::graph_step!(encoder, "skin_scatter_down");
        {
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("skin_scatter_down"),
                color: &[Some(gpu::ColorTarget::new(
                    &self.hdr_rt_view,
                    gpu::LoadOp::Load,
                    gpu::StoreOp::Store,
                ))],
                depth: None,
                timestamps: profiler.pass_timestamp_writes("skin_scatter_down"),
            });
            pass.set_pipeline(&gpu.down);
            pass.set_bind_group(0, &bind_groups[1], &[]);
            pass.draw(0..3, 0..1);
        }
        crate::graph_leave!(encoder, "skin_scatter_down");
        profiler.end("skin_scattering");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ki1_matches_its_known_values() {
        // Ki1(0) = pi/2; the others are SciPy's quadrature of K0 from x to infinity
        assert!((ki1(0.0) - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        for (x, want) in [
            (0.5, 0.643_693_805_9),
            (1.0, 0.328_286_478_2),
            (2.0, 0.097_120_592_5),
        ] {
            assert!((ki1(x) - want).abs() < 1e-8, "Ki1({x}) = {}", ki1(x));
        }
    }

    #[test]
    fn the_kernel_is_normalized_and_cut_at_its_tail() {
        let profile = Profile::new([3.67, 1.37, 0.68], [0.8, 0.52, 0.42]);
        assert_eq!(profile.lut.len(), LUT_WIDTH as usize);
        for c in 0..3 {
            assert!((profile.lut[0][c] - 1.0).abs() < 1e-6);
            assert_eq!(profile.lut[LUT_WIDTH as usize - 1][c], 0.0);
            assert!(profile.lut.windows(2).all(|w| w[1][c] <= w[0][c]));
        }
        let d = profile.d[0];
        assert!(survival(profile.reach as f64, d) <= TAIL);
        assert!(survival(profile.reach as f64 - d, d) > TAIL);
        // red reaches farthest
        assert!(profile.d[0] > profile.d[1] && profile.d[1] > profile.d[2]);
        // the mean of |x| under the line-spread kernel, by quadrature
        let (n, end) = (200_000, 60.0 * d);
        let h = end / n as f64;
        let mean: f64 = (0..n)
            .map(|i| {
                let (a, b) = (i as f64 * h, (i + 1) as f64 * h);
                0.5 * (a + b) * (survival(a, d) - survival(b, d))
            })
            .sum();
        assert!((mean / profile.mean as f64 - 1.0).abs() < 1e-3, "{mean}");
    }

    #[test]
    fn transmission_follows_the_walk_s_diffusion_length() {
        // Cycles' fit at albedo 0.8 and anisotropy 0
        assert!((single_scatter_albedo(0.8) - 0.9919).abs() < 2e-3);
        let t = Transmission::new([3.67, 1.37, 0.68], [0.8, 0.52, 0.42]);
        // red: mean free path 0.292 mm, diffusion length about 1.9 mm
        let length_mm = 1000.0 / t.inv_length[0];
        assert!((1.7..2.1).contains(&length_mm), "{length_mm}");
        // nothing in the way: all of it; and less through more
        for c in 0..3 {
            assert!((t.through(c, 0.0) - 1.0).abs() < 1e-6);
            assert!(t.through(c, 0.004) < t.through(c, 0.002));
        }
        // green and blue do not cross 2 mm
        assert!(t.through(1, 0.002) < 0.01 && t.through(2, 0.002) < 0.01);
    }

    #[test]
    fn the_passes_parse_and_validate() {
        let source = shader_source();
        assert!(source.contains(&format!("const TAPS: i32 = {TAPS};")));
        let module = gpu::naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        gpu::naga::valid::Validator::new(
            gpu::naga::valid::ValidationFlags::all(),
            gpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validates");
    }

    #[test]
    fn the_main_pass_with_the_skin_target_fits_the_default_sample_budget() {
        // WebGPU's default maxColorAttachmentBytesPerSample is 32
        // 8 (RGBA16F) + 2 (RG8) + 4 (RG16F) + 8 (RGBA8, counted 8) + 8 (RGBA16F)
        assert_eq!(main_pass_bytes_per_sample(), 30);
    }

    #[test]
    fn params_match_the_wgsl_layout() {
        assert_eq!(std::mem::size_of::<Params>(), 32);
    }

    #[test]
    fn without_the_target_the_main_pass_is_as_it_was() {
        let base = [Some(gpu::ColorTargetState::from(HDR_FORMAT))];
        // (no renderer in a unit test: nothing decided)
        assert_eq!(main_targets(&base, true), base.to_vec());
    }
}
