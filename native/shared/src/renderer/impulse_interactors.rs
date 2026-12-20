//! Live foliage interactors (docs/impulse-field.md): bodies the game moves every frame, as
//! capsules. Materials that read the impulse field push their vertices out of them at full
//! resolution (`interactor_push`), and the field's compute pass drives the bush spring and the
//! trample memory from them.
use crate::gpu;
use crate::gpu::util::DeviceExt;

/// The buffer's size. A device class may allow fewer (`device_class::impulse_budget`).
pub const MAX_INTERACTORS: usize = 64;

/// One capsule from `a` to `b` (a sphere when they meet). `a[3]` is the radius in metres and
/// `b[3]` the trample: memory added per second where the body covers the ground fully.
#[repr(C)]
#[derive(Copy, Clone, Default, PartialEq, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Interactor {
    a: [f32; 4],
    b: [f32; 4],
}

/// `ImpulseInteractors` in material_abi.wgsl and impulse_field.wgsl.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct InteractorUniforms {
    /// x: this frame's count, y: last frame's.
    count: [u32; 4],
    /// The field's window this frame and last, as `impulse_rect` in the material ABI: for
    /// shaders without the per-view uniforms (the built-in model material).
    rect: [f32; 4],
    prev_rect: [f32; 4],
    current: [Interactor; MAX_INTERACTORS],
    previous: [Interactor; MAX_INTERACTORS],
}

pub(super) fn interactor_buffer(device: &gpu::Device) -> gpu::Buffer {
    device.create_buffer(&gpu::BufferDescriptor {
        label: Some("impulse_interactors"),
        size: std::mem::size_of::<InteractorUniforms>() as u64,
        usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// What a material that reads the field binds besides the per-view uniforms: the current and
/// previous field, and the interactors.
#[derive(Clone)]
pub struct ImpulseBindings {
    pub(super) views: [gpu::TextureView; 2],
    pub(super) interactors: gpu::Buffer,
    /// Which bodies reach each 8 x 8 texel tile (`impulse_field.wgsl`).
    pub(super) tiles: gpu::TextureView,
}

/// The bend's entries 20 to 23 (`common/impulse_bend.wgsl`), in the scene's lighting group
/// and the sun shadow pass's field group.
pub(crate) fn bend_layout_entries(
    visibility: gpu::ShaderStages,
    field: gpu::BindingType,
) -> [gpu::BindGroupLayoutEntry; 4] {
    let entry = |binding, ty| gpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count: None,
    };
    [
        entry(20, field),
        entry(21, field),
        entry(
            22,
            gpu::BindingType::Buffer {
                ty: gpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        ),
        entry(
            23,
            gpu::BindingType::Texture {
                sample_type: gpu::TextureSampleType::Uint,
                view_dimension: gpu::TextureViewDimension::D2,
                multisampled: false,
            },
        ),
    ]
}

impl ImpulseBindings {
    /// Entries 20 to 23 over these resources (see [`bend_layout_entries`]).
    pub(crate) fn bend_entries(&self) -> [gpu::BindGroupEntry<'_>; 4] {
        let view = |binding, view| gpu::BindGroupEntry {
            binding,
            resource: gpu::BindingResource::TextureView(view),
        };
        [
            view(20, &self.views[0]),
            view(21, &self.views[1]),
            gpu::BindGroupEntry {
                binding: 22,
                resource: self.interactors.as_entire_binding(),
            },
            view(23, &self.tiles),
        ]
    }

    /// Before the field exists: the white stand-in and no interactors.
    pub(super) fn stand_in(device: &gpu::Device, white: &gpu::TextureView) -> Self {
        let interactors = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
            label: Some("impulse_interactors_stand_in"),
            contents: bytemuck::bytes_of(&<InteractorUniforms as bytemuck::Zeroable>::zeroed()),
            usage: gpu::BufferUsages::UNIFORM,
        });
        let tiles = device
            .create_texture(&gpu::TextureDescriptor {
                label: Some("impulse_interactor_tiles_stand_in"),
                size: gpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format: super::impulse_field::TILE_FORMAT,
                usage: gpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        Self {
            views: [white.clone(), white.clone()],
            interactors,
            tiles,
        }
    }
}

/// The game's slots, kept until changed, and the list the last frame drew with.
pub struct Interactors {
    slots: [Interactor; MAX_INTERACTORS],
    count: usize,
    limit: usize,
    previous: [Interactor; MAX_INTERACTORS],
    previous_count: usize,
    /// The buffer has to be written even when both lists are empty.
    stale: bool,
    /// The windows the buffer holds.
    rects: [[f32; 4]; 2],
}

impl Default for Interactors {
    fn default() -> Self {
        Self {
            slots: [Interactor::default(); MAX_INTERACTORS],
            count: 0,
            limit: MAX_INTERACTORS,
            previous: [Interactor::default(); MAX_INTERACTORS],
            previous_count: 0,
            stale: true,
            rects: [[0.0; 4]; 2],
        }
    }
}

impl Interactors {
    pub fn limit(&self) -> usize {
        self.limit
    }

    pub(super) fn set_limit(&mut self, limit: usize) {
        self.limit = limit.min(MAX_INTERACTORS);
        self.count = self.count.min(self.limit);
    }

    /// Slot `index` is a capsule from `a` to `b` of `radius`, trampling `trample` a second.
    pub fn set(
        &mut self,
        index: usize,
        a: [f32; 3],
        b: [f32; 3],
        radius: f32,
        trample: f32,
    ) -> bool {
        let finite = a.iter().chain(&b).all(|v| v.is_finite());
        if index >= self.limit
            || !finite
            || !(radius.is_finite() && radius > 0.0)
            || !(trample.is_finite() && trample >= 0.0)
        {
            return false;
        }
        self.slots[index] = Interactor {
            a: [a[0], a[1], a[2], radius],
            b: [b[0], b[1], b[2], trample],
        };
        true
    }

    /// Slots `0..count` take part from the next frame on.
    /// Each live body's box seen from above and its trample.
    pub(super) fn footprints(&self) -> impl Iterator<Item = ([f32; 2], [f32; 2], f32)> + '_ {
        self.slots[..self.count].iter().map(|body| {
            let r = body.a[3];
            (
                [body.a[0].min(body.b[0]) - r, body.a[2].min(body.b[2]) - r],
                [body.a[0].max(body.b[0]) + r, body.a[2].max(body.b[2]) + r],
                body.b[3],
            )
        })
    }

    pub fn set_count(&mut self, count: usize) -> bool {
        if count > self.limit {
            return false;
        }
        self.count = count;
        true
    }

    /// A body takes part this frame or did last frame.
    pub(super) fn busy(&self) -> bool {
        self.count > 0 || self.previous_count > 0
    }

    /// A body taking part this frame tramples.
    pub(super) fn trampling(&self) -> bool {
        self.slots[..self.count].iter().any(|body| body.b[3] > 0.0)
    }

    pub(super) fn reupload(&mut self) {
        self.stale = true;
    }

    /// This frame's upload, if the buffer needs one, and the current list becomes the previous.
    pub(super) fn frame(&mut self, rects: [[f32; 4]; 2]) -> Option<InteractorUniforms> {
        if self.count == 0 && self.previous_count == 0 && !self.stale && rects == self.rects {
            return None;
        }
        self.rects = rects;
        let mut uniforms: InteractorUniforms = bytemuck::Zeroable::zeroed();
        uniforms.count = [self.count as u32, self.previous_count as u32, 0, 0];
        [uniforms.rect, uniforms.prev_rect] = rects;
        uniforms.current[..self.count].copy_from_slice(&self.slots[..self.count]);
        uniforms.previous[..self.previous_count]
            .copy_from_slice(&self.previous[..self.previous_count]);
        self.previous[..self.count].copy_from_slice(&self.slots[..self.count]);
        self.previous_count = self.count;
        // Once more after the last body leaves, so the buffer's previous list empties too.
        self.stale = uniforms.count != [0; 4];
        Some(uniforms)
    }
}

/// The bush spring's natural frequency and damping ratio.
#[derive(Clone, Copy, Debug)]
pub(super) struct Spring {
    pub hz: f32,
    pub damping: f32,
}

impl Default for Spring {
    /// About 16% overshoot, then under 3%: a shrub that swings back once and settles.
    fn default() -> Self {
        Self {
            hz: 1.5,
            damping: 0.5,
        }
    }
}

/// The exact step of a damped spring over `dt` seconds, for a target held still over the step:
/// (x, v) relative to the target becomes `[[m0, m1], [m2, m3]] * (x, v)`. Exact, so the swing
/// is the same at 30 and 144 frames a second. A damping ratio of 1 or more is critical.
pub fn spring_step(hz: f32, damping: f32, dt: f32) -> [f32; 4] {
    let (w, z, t) = (
        std::f64::consts::TAU * f64::from(hz),
        f64::from(damping).clamp(0.0, 1.0),
        f64::from(dt),
    );
    let e = (-z * w * t).exp();
    let m = if z < 0.9999 {
        let wd = w * (1.0 - z * z).sqrt();
        let (s, c) = (wd * t).sin_cos();
        [
            e * (c + z * w / wd * s),
            e * s / wd,
            -e * w * w / wd * s,
            e * (c - z * w / wd * s),
        ]
    } else {
        [e * (1.0 + w * t), e * t, -e * w * w * t, e * (1.0 - w * t)]
    };
    m.map(|v| v as f32)
}

impl super::Renderer {
    /// See [`Interactors::set`].
    pub fn set_foliage_interactor(
        &mut self,
        index: usize,
        a: [f32; 3],
        b: [f32; 3],
        radius: f32,
        trample: f32,
    ) -> bool {
        self.impulse_field
            .interactors
            .set(index, a, b, radius, trample)
    }

    pub fn set_foliage_interactor_count(&mut self, count: usize) -> bool {
        self.impulse_field.interactors.set_count(count)
    }

    pub fn foliage_interactor_limit(&self) -> usize {
        self.impulse_field.interactors.limit()
    }

    /// Bend a cached model in the impulse field with the built-in model material
    /// (`common/impulse_bend.wgsl`): it leans `amount` metres at full push from the bush
    /// spring and the splats, sinks by `amount` where grass is flattened, and gives way to
    /// the live interactors. A vertex's share is (height above the model's root / `height`)²,
    /// at most 1. Static draws only, in the scene pass and the sun's shadow cascades.
    /// An amount of 0 turns it off; false for a value that is not finite or a height not above 0.
    /// Until the first model is bent the scene's vertex stages carry no bend code; the first
    /// bend builds their bent twins, once (lazy_pipeline.rs, `bend_in_use`).
    pub fn set_model_impulse_bend(&mut self, handle_bits: u64, amount: f32, height: f32) -> bool {
        if !amount.is_finite() || amount < 0.0 || !(height.is_finite() && height > 0.0) {
            return false;
        }
        if amount == 0.0 {
            self.impulse_bend.remove(&handle_bits);
        } else {
            self.impulse_bend.insert(handle_bits, [amount, height]);
            // The first bend: from now on the scene pipelines are their bent twins (built on
            // first use, so prewarm them again). Until then their vertex stages have no bend.
            if super::lazy_pipeline::use_bend() {
                self.prewarm_signature = u64::MAX;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simulate the spring released from a full push at `fps`: (first overshoot, second
    /// overshoot, seconds until it stays within 0.1%).
    fn release(hz: f32, damping: f32, fps: f32) -> (f32, f32, f32) {
        let m = spring_step(hz, damping, 1.0 / fps);
        let (mut x, mut v) = (1.0f32, 0.0f32);
        let mut extremes = Vec::new();
        let mut settled = 0.0;
        let mut last_v = v;
        for frame in 1..(20.0 * fps) as usize {
            (x, v) = (m[0] * x + m[1] * v, m[2] * x + m[3] * v);
            if last_v != 0.0 && last_v.signum() != v.signum() {
                extremes.push(x);
            }
            last_v = v;
            if x.abs() > 1e-3 {
                settled = frame as f32 / fps;
            }
        }
        (-extremes[0], extremes[1], settled)
    }

    #[test]
    fn the_spring_overshoots_once_and_settles_at_any_frame_rate() {
        for fps in [30.0, 60.0, 144.0] {
            let (first, second, settled) = release(1.5, 0.5, fps);
            // Analytic: exp(-pi z / sqrt(1 - z^2)) = 0.163 for z = 0.5, then its square.
            assert!((first - 0.163).abs() < 0.01, "{fps} fps: first {first}");
            assert!(second > 0.0 && second < 0.03, "{fps} fps: second {second}");
            assert!(settled < 2.0, "{fps} fps: settles after {settled} s");
        }
        // Critically damped: no overshoot.
        let m = spring_step(1.5, 1.0, 1.0 / 60.0);
        let (mut x, mut v) = (1.0f32, 0.0f32);
        for _ in 0..600 {
            (x, v) = (m[0] * x + m[1] * v, m[2] * x + m[3] * v);
            assert!(x >= -1e-6, "critical spring crossed: {x}");
        }
        assert_eq!(spring_step(1.5, 0.5, 0.0), [1.0, 0.0, 0.0, 1.0]);
    }

    const R: [[f32; 4]; 2] = [[0.0; 4]; 2];

    #[test]
    fn slots_respect_the_limit_and_the_previous_list_lags_one_frame() {
        let mut list = Interactors::default();
        list.set_limit(16);
        assert!(!list.set(16, [0.0; 3], [0.0; 3], 1.0, 0.0));
        assert!(!list.set(0, [0.0; 3], [0.0; 3], 0.0, 0.0));
        assert!(!list.set(0, [f32::NAN, 0.0, 0.0], [0.0; 3], 1.0, 0.0));
        assert!(!list.set_count(17));
        assert!(list.set(0, [1.0, 0.0, 0.0], [1.0, 2.0, 0.0], 0.5, 0.2));
        assert!(list.set_count(1));
        let first = list.frame(R).unwrap();
        assert_eq!(first.count[..2], [1, 0]);
        assert_eq!(first.current[0].a, [1.0, 0.0, 0.0, 0.5]);
        assert!(list.set(0, [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], 0.5, 0.2));
        let second = list.frame(R).unwrap();
        assert_eq!(second.count[..2], [1, 1]);
        assert_eq!(second.current[0].a[0], 2.0);
        assert_eq!(second.previous[0].a[0], 1.0);
        assert!(list.set_count(0));
        assert_eq!(list.frame(R).unwrap().count[..2], [0, 1]);
        assert!(list.frame(R).unwrap().count[..2] == [0, 0]);
        assert!(
            list.frame(R).is_none(),
            "nothing to upload once both lists are empty"
        );
    }
}

#[cfg(test)]
#[path = "impulse_bend_tests.rs"]
mod bend_tests;
