//! Rigid, manually placed impostors. A view is an array layer, including at the folds.
use super::*;
use std::array::from_fn;

#[cfg(all(feature = "models3d", any(test, feature = "imposter-cook")))]
pub mod cook;
type V = [f32; 3];
fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn sub(a: V, b: V) -> V {
    from_fn(|i| a[i] - b[i])
}
fn unit(v: V) -> V {
    let l = dot(v, v).sqrt().max(1e-12);
    v.map(|x| x / l)
}
#[cfg(all(feature = "models3d", any(test, feature = "imposter-cook")))]
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn fold(x: f32, z: f32) -> f32 {
    (1. - z.abs()) * if x < 0. { -1. } else { 1. }
}
fn encode([x, y, z]: V, hemi: bool) -> [f32; 2] {
    let inv = 1. / (x.abs() + z.abs() + if hemi { y.max(0.) } else { y.abs() }).max(1e-8);
    let (x, z) = (x * inv, z * inv);
    if hemi {
        [x + z, x - z]
    } else if y < 0. {
        [fold(x, z), fold(z, x)]
    } else {
        [x, z]
    }
}
fn decode([x, z]: [f32; 2], hemi: bool) -> V {
    let [x, z] = if hemi {
        [(x + z) * 0.5, (x - z) * 0.5]
    } else {
        [x, z]
    };
    let y = 1. - x.abs() - z.abs();
    unit(if y < 0. {
        [fold(x, z), y, fold(z, x)]
    } else {
        [x, y, z]
    })
}

// Fixed little-endian manifest. The format tag names all three tightly packed arrays.
const MAGIC: &[u8; 16] = b"BIMP\x01Y+XZ\x00s8r8d2";
const COMPRESSED: &[u8; 16] = b"BIMP\x01Y+XZ\x00k2k2d2";
const HEADER: usize = 80;
#[derive(Clone, Copy, Debug)]
struct Spec {
    center: V,
    r: f32,
    grid: u32,
    size: u32,
    hemi: bool,
    cutoff: f32,
}
impl Spec {
    fn texels(self) -> usize {
        (0..=self.size.ilog2())
            .map(|m| (self.size >> m).pow(2) as usize)
            .sum::<usize>()
            * (self.grid * self.grid) as usize
    }
    fn valid(self) -> bool {
        (3..=15).contains(&self.grid)
            && self.grid % 2 == 1
            && (8..=256).contains(&self.size)
            && (self.size.is_power_of_two() || self.size == 96)
            && self.r.is_finite()
            && self.r > 0.
            && self.center.iter().all(|x| x.is_finite())
            && (0.01..=1.).contains(&self.cutoff)
    }
    fn parse(b: &[u8]) -> Option<Self> {
        if b.len() < HEADER || !(b.starts_with(MAGIC) || b.starts_with(COMPRESSED)) {
            return None;
        }
        let word = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let float = |i| f32::from_bits(word(i));
        let s = Self {
            grid: word(16),
            size: word(20),
            hemi: word(24) == 1,
            cutoff: float(28),
            center: from_fn(|i| float(32 + 4 * i)),
            r: float(44),
        };
        (word(24) <= 1
            && s.valid()
            && (b.starts_with(COMPRESSED) || b.len() == HEADER + 10 * s.texels()))
        .then_some(s)
    }
    fn dir(self, k: u32) -> V {
        decode(
            [k % self.grid, k / self.grid].map(|i| 2. * i as f32 / (self.grid - 1) as f32 - 1.),
            self.hemi,
        )
    }
    fn triangle(self, d: V) -> ([u32; 3], V) {
        let last = self.grid - 1;
        let uv =
            encode(d, self.hemi).map(|p| ((p + 1.) * 0.5 * last as f32).clamp(0., last as f32));
        let [i, j] = uv.map(|p| (p as u32).min(last - 1));
        let [u, v] = [uv[0] - i as f32, uv[1] - j as f32];
        let k = i + j * self.grid;
        let g = self.grid;
        // Follow each quadrant's fold, so no triangle straddles the horizon.
        if ((i < last / 2) == (j < last / 2)) != self.hemi {
            if u + v <= 1. {
                ([k, k + 1, k + g], [1. - u - v, u, v])
            } else {
                ([k + g + 1, k + g, k + 1], [u + v - 1., 1. - u, 1. - v])
            }
        } else if u >= v {
            ([k, k + 1, k + g + 1], [1. - u, u - v, v])
        } else {
            ([k, k + g, k + g + 1], [1. - v, v - u, u])
        }
    }
    fn directions(self) -> Vec<V> {
        (0..self.grid * self.grid).map(|i| self.dir(i)).collect()
    }
}
fn nearest(dirs: &[V], d: V) -> (u32, u32, f32) {
    let mut best = [(-2., 0); 2];
    for (i, &dir) in dirs.iter().enumerate() {
        let k = i as u32;
        let s = dot(dir, d);
        if s <= best[1].0 || dot(dirs[best[0].1 as usize], dir) > 0.99999 && best[0].0 > -2. {
            continue;
        }
        if s > best[0].0 {
            best[1] = best[0];
            best[0] = (s, k)
        } else {
            best[1] = (s, k)
        }
    }
    let [a, b] = best.map(|(s, _)| s.clamp(-1., 1.).acos());
    (best[0].1, best[1].1, a / (a + b).max(1e-6))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn folds_and_weights() {
        for hemi in [false, true] {
            let s = Spec {
                grid: 9,
                size: 32,
                center: [0.; 3],
                r: 1.,
                cutoff: 0.5,
                hemi,
            };
            for i in -30..=30 {
                for j in -30..=30 {
                    let uv = [i as f32 / 30., j as f32 / 30.];
                    let d = decode(uv, hemi);
                    assert!(dot(d, decode(encode(d, hemi), hemi)) > 0.99999);
                    let (k, w) = s.triangle(d);
                    assert!(
                        w.iter().all(|v| *v >= -1e-6) && (w.iter().sum::<f32>() - 1.).abs() < 1e-5
                    );
                    let p = unit(from_fn(|c| {
                        (0..3)
                            .map(|t| {
                                let v = s.dir(k[t]);
                                w[t] * v[c] / v.iter().map(|f| f.abs()).sum::<f32>()
                            })
                            .sum()
                    }));
                    assert!(dot(d, p) > 0.99999);
                }
            }
            if !hemi {
                for j in 0..9 {
                    assert!(dot(s.dir(j), s.dir(8 - j)) > 0.99999);
                }
            }
            assert_eq!(nearest(&s.directions(), [0., 1., 0.]).0, 40);
        }
    }
}

// Share the exact cascade filter and BRDF with the scene pipeline.
fn shader(vsm: bool) -> String {
    let scene = shaders::SCENE_SHADER;
    let part = |start: &str, end: &str| {
        let tail = &scene[scene.find(start).unwrap()..];
        &tail[..tail.find(end).unwrap()]
    };
    let src = [
        include_str!("../../shaders/common/clouds.wgsl"),
        include_str!("../../shaders/common/cascade_edge.wgsl"),
        part("struct DirLight {", "fn bounce_cell("),
        part(
            "@group(1) @binding(0) var<uniform> lighting",
            "@group(2) @binding(0) var base_color_tex",
        ),
        part("const PI: f32", "fn env_sample_lod("),
        part("const LEAF_THROUGH_DEFAULT:", "fn set_leaf("),
        part("fn bayer4(", "fn mask_coverage_threshold("),
        part(
            "fn d_ggx(",
            "// Evaluate the legacy KHR_materials_pbrSpecularGlossiness",
        ),
        include_str!("instance_cull/dither.wgsl"),
        include_str!("imposter/surface.wgsl"),
        include_str!("imposter/instanced.wgsl"),
    ]
    .join("\n");
    if vsm {
        crate::virtual_shadows::directional_receiver(&src)
    } else {
        src
    }
}
#[test]
fn validate_shader() {
    for vsm in [false, true] {
        let src = shader(vsm);
        let module = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    }
}

mod atmosphere;
mod pipeline;
type Matrix = [[f32; 4]; 4];
type Vec4 = [f32; 4];
type Instance = [Vec4; 6];
struct History {
    centre: Vec4,
    cs: [f32; 2],
    view: u32,
    frame: u32,
}
struct Asset {
    spec: Spec,
    groups: [(gpu::Buffer, gpu::BindGroup); 4],
    views: [gpu::TextureView; 3],
    instances: Vec<Instance>,
    directions: Vec<V>,
    keys: Vec<u64>,
    buffer: Option<(gpu::Buffer, usize)>,
    history: HashMap<u64, History>,
    levels: HashMap<u64, (u32, skin_lod::RigidLevel)>,
}
pub(super) struct System {
    layout: gpu::BindGroupLayout,
    camera: pipeline::Cameras,
    atmosphere: Option<pipeline::Cameras>,
    atmosphere_error: String,
    caster: gpu::RenderPipeline,
    split_caster: gpu::RenderPipeline,
    assets: HashMap<u32, Asset>,
    next: u32,
    time: f64,
}
fn rotate([x, y, z]: V, [c, s]: [f32; 2]) -> V {
    [x * c + z * s, y, z * c - x * s]
}
impl System {
    /// The loaded imposters' texture arrays (`getTextureMemory`).
    pub(super) fn textures(&self) -> impl Iterator<Item = &gpu::Texture> + '_ {
        let views = self.assets.values().flat_map(|asset| &asset.views);
        views.map(|view| view.texture())
    }
    pub(super) fn begin(&mut self, time: f64, frame: u32) {
        self.time = time;
        for a in self.assets.values_mut() {
            a.instances.clear();
            a.keys.clear();
            a.history.retain(|_, h| frame.wrapping_sub(h.frame) <= 1);
            a.levels.retain(|_, (f, _)| frame.wrapping_sub(*f) < 180);
        }
    }
    pub(super) fn write_split(
        &self,
        id: u32,
        queue: &gpu::Queue,
        vp: Matrix,
        prev: Matrix,
        eye: V,
        ortho: bool,
        frame: u32,
        light: V,
    ) {
        self.assets[&id].write(queue, 0, vp, prev, eye, ortho, frame, unit(light));
    }
    pub(super) fn split_spec(&self, id: u32) -> Option<(f32, f32, f64)> {
        let s = self.assets.get(&id)?.spec;
        Some((
            6.24_f32.min(0.8 * s.size as f32 / (2. * s.r)),
            if s.hemi {
                s.center[1]
            } else {
                f32::NEG_INFINITY
            },
            self.time,
        ))
    }
    pub(super) fn active(&self) -> bool {
        self.assets.values().any(|a| !a.instances.is_empty())
    }
}

impl Renderer {
    /// A zero handle indicates a malformed or incompatible package.
    pub fn load_imposter(&mut self, bytes: &[u8]) -> u32 {
        let Some(spec) = Spec::parse(bytes) else {
            return 0;
        };
        let Some(arrays) = pipeline::arrays(spec, bytes, self.device.features()) else {
            return 0;
        };
        if self.imposters.is_none() {
            self.imposters = Some(Box::new(System::new(self)));
        }
        let sys = self.imposters.as_mut().unwrap();
        let asset = Asset::new(&self.device, &self.queue, &sys.layout, spec, arrays);
        let id = sys.next;
        sys.next += 1;
        sys.assets.insert(id, asset);
        id
    }
    pub fn unload_imposter(&mut self, id: u32) {
        self.material_system.instance_cull.forget_atlas(id);
        if let Some(s) = self.imposters.as_mut() {
            s.assets.remove(&id);
        }
    }
    pub fn set_imposter_lod_bias(&mut self, bias: f32) {
        if bias.is_finite() {
            self.imposter_bias = bias.clamp(0.01, 100.);
        }
    }
    /// A nonzero key tracks motion across reordering. Zero tracks submission order.
    pub fn draw_imposter(&mut self, id: u32, key: u64, position: V, yaw: f32, scale: f32) -> bool {
        let Some(a) = self.imposters.as_mut().and_then(|s| s.assets.get_mut(&id)) else {
            return false;
        };
        if !(scale > 0.
            && scale.is_finite()
            && yaw.is_finite()
            && position.iter().all(|v| v.is_finite()))
        {
            return false;
        }
        let spec = a.spec;
        let (sin, cos) = yaw.sin_cos();
        let cs = [cos, sin];
        let offset = rotate(spec.center, cs);
        let centre: V = from_fn(|i| position[i] + offset[i] * scale);
        let c = [centre[0], centre[1], centre[2], 2. * spec.r * scale];
        let key = if key == 0 {
            (1 << 63) | a.instances.len() as u64
        } else {
            key
        };
        let old = a.history.get(&key);
        a.keys.push(key);
        let prev = old.map_or(cs, |h| h.cs);

        a.instances.push([
            c,
            old.map_or(c, |h| h.centre),
            [cos, sin, prev[0], prev[1]],
            [0.; 4],
            [0., 0., 0., self.immediate_dissolve],
            [0., 0., 0., self.immediate_cast_shadows as u8 as f32],
        ]);
        a.history.insert(
            key,
            History {
                centre: c,
                cs,
                frame: self.draw_frame,
                view: old.map_or(u32::MAX, |h| h.view),
            },
        );
        true
    }
    pub fn draw_imposter_lod(
        &mut self,
        mesh: u64,
        id: u32,
        key: u64,
        pos: V,
        yaw: f32,
        scale: f32,
        threshold: f32,
    ) {
        if self.is_model_skinned(mesh) {
            self.draw_model_cached_skinned(mesh, pos, scale, [1.; 4]);
            return;
        }
        let fallback = self.ray_scene_wanted()
            || self.pt_active()
            || self.immediate_dissolve != 0.
            || scale <= 0.;
        let ppm = self.projected_pixels_per_metre(pos, self.render_extent().1) * scale.abs();
        let draws = self.imposters.as_mut().and_then(|s| {
            let a = s.assets.get_mut(&id)?;
            if fallback
                || a.spec.hemi && self.current_camera_pos[1] < pos[1] + a.spec.center[1] * scale
            {
                a.levels.remove(&key);
                return None;
            }
            let (frame, level) = a.levels.entry(key).or_default();
            *frame = self.draw_frame;
            let limit = threshold.min(0.8 * a.spec.size as f32 / (2. * a.spec.r));
            Some(level.select(ppm * self.imposter_bias, limit, s.time))
        });
        let Some([near, far]) = draws else {
            self.draw_model_cached_rotated(mesh, pos, scale, yaw, [1.; 4]);
            return;
        };
        // Rounding each half through the script setter can leave holes at ties.
        let casts = self.immediate_cast_shadows;
        if let Some(x) = near {
            self.immediate_cast_shadows = casts && x.casts;
            self.immediate_dissolve = x.dissolve;
            self.draw_model_cached_rotated(mesh, pos, scale, yaw, [1.; 4]);
        }
        if let Some(x) = far {
            self.immediate_cast_shadows = casts && x.casts;
            self.immediate_dissolve = x.dissolve;
            self.draw_imposter(id, key, pos, yaw, scale);
        }
        self.immediate_cast_shadows = casts;
        self.immediate_dissolve = 0.;
    }
    pub(super) fn prepare_imposters(&mut self) {
        let Some(s) = self.imposters.as_mut() else {
            return;
        };
        for a in s.assets.values_mut() {
            if a.instances.is_empty() {
                continue;
            }
            let count = a.instances.len();
            if a.buffer.as_ref().is_none_or(|(_, n)| *n < count) {
                let capacity = count.next_power_of_two();
                a.buffer = Some((
                    self.device.create_buffer(&gpu::BufferDescriptor {
                        label: Some("imposter instances"),
                        size: (capacity * std::mem::size_of::<Instance>()) as u64,
                        usage: gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }),
                    capacity,
                ));
            }
            let ortho = self.current_proj_matrix_unjittered[3][3] > 0.5;
            let eye = if ortho {
                from_fn(|i| self.current_view_matrix[i][2])
            } else {
                self.current_camera_pos
            };
            // A split screen replays the submissions with a different eye.
            let low = matches!(
                crate::device_class::device_class(),
                crate::device_class::DeviceClass::MobileMid
                    | crate::device_class::DeviceClass::MobileLow
            );
            let light = unit(from_fn(|i| self.lighting_uniforms.light_dir[i]));
            let mut last_light = None;
            for (record, key) in a.instances.iter_mut().zip(&a.keys) {
                let [x, y, z, _] = record[0];
                let [c, s, _, _] = record[2];
                let d = unit(rotate(
                    if ortho { eye } else { sub(eye, [x, y, z]) },
                    [c, -s],
                ));
                let (layers, weights, count) = if low {
                    let mut layer = nearest(&a.directions, d).0;
                    let h = a.history.get_mut(key).unwrap();
                    let angle = |k: u32| dot(a.directions[k as usize], d).clamp(-1., 1.).acos();
                    if h.view != u32::MAX && angle(h.view) < angle(layer) + 0.04 {
                        layer = h.view
                    }
                    h.view = layer;
                    ([layer; 3], [1., 0., 0.], 1.)
                } else {
                    let (k, w) = a.spec.triangle(d);
                    (k, w, 3.)
                };
                let l = rotate(light, [c, -s]);
                let (sun, second, t) = match last_light {
                    Some((dir, pair)) if dir == l => pair,
                    _ => {
                        let pair = nearest(&a.directions, l);
                        last_light = Some((l, pair));
                        pair
                    }
                };
                record[3] = [layers[0] as f32, layers[1] as f32, layers[2] as f32, count];
                record[4][..3].copy_from_slice(&weights);
                record[5][..3].copy_from_slice(&[sun as f32, second as f32, t]);
            }
            self.queue.write_buffer(
                &a.buffer.as_ref().unwrap().0,
                0,
                bytemuck::cast_slice(&a.instances),
            );
            a.write(
                &self.queue,
                0,
                self.current_vp_matrix,
                self.velocity_ref_vp,
                eye,
                ortho,
                self.taa_frame_index,
                light,
            );
        }
    }
}
#[cfg(all(test, feature = "models3d", not(target_arch = "wasm32")))]
mod proof;
