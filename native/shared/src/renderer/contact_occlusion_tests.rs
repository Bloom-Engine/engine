//! The contact occlusion against rays traced through the same shapes on the CPU: a stone, feet and
//! hems on a floor, a wall behind them, open ground, a step, and lit pixels.
//! `BLOOM_KEEP_CONTACT=<directory>` keeps a sheet: off, on, and the near term alone.
use super::{divisor, sane, ContactOcclusion, Params};
use crate::engine::EngineState;
use crate::gpu;
use crate::models::VertexStore;
use crate::renderer::debug_view::{DEBUG_VIEW_CONTACT_OCCLUSION, DEBUG_VIEW_OFF};
use crate::renderer::material_system::MaterialHandle;
use crate::renderer::shaders::contact_occlusion as wgsl;
use crate::renderer::{Renderer, Vertex3D};
use std::io::Write;

const W: u32 = 832;
const H: u32 = 512;
/// Focal lengths in pixels: 50 degrees across 676 and across 1332 rows, the two render heights the
/// design was modelled at.
const COARSE: f32 = 725.0;
const FINE: f32 = 1428.0;

/// Past the test harness, which keeps what a passing test prints to itself.
fn say(line: std::fmt::Arguments) {
    writeln!(std::io::stderr(), "contact occlusion: {line}").unwrap();
}

#[test]
fn the_shaders_validate() {
    for (name, source) in [
        ("trace", wgsl::CONTACT_TRACE_SHADER_WGSL),
        ("blur", wgsl::CONTACT_BLUR_SHADER_WGSL),
        ("debug view", wgsl::CONTACT_DEBUG_SHADER_WGSL),
        ("compose", crate::renderer::SCENE_COMPOSE_SHADER_WGSL),
    ] {
        let module = gpu::naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("{name}: {error:?}"));
        gpu::naga::valid::Validator::new(
            gpu::naga::valid::ValidationFlags::all(),
            gpu::naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{name}: {error:?}"));
    }
    assert_eq!(std::mem::size_of::<Params>(), 64);
}

#[test]
fn settings_stay_in_their_ranges() {
    assert_eq!(divisor(0, 1500, 1000), 1);
    assert_eq!(divisor(0, 1501, 1000), 2);
    assert_eq!(divisor(1, 4000, 2000), 1);
    assert_eq!(divisor(2, 64, 64), 2);
    assert_eq!(sane(f32::NAN, 0.03, 0.5, 0.15), 0.15);
    assert_eq!(sane(f32::INFINITY, 0.03, 0.5, 0.15), 0.5);
    assert_eq!(sane(-1.0, 0.0, 1.0, 0.0), 0.0);
}

// ------------------------------------------------------------------ the shapes

type V3 = [f32; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn along(o: V3, d: V3, t: f32) -> V3 {
    [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t]
}
fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn unit(a: V3) -> V3 {
    let l = dot(a, a).sqrt().max(1e-20);
    a.map(|c| c / l)
}

#[derive(Copy, Clone)]
enum Shape {
    Box(V3, V3),
    /// An open tube: axis x and z, radius below and above, from and to.
    Tube([f32; 2], f32, f32, f32, f32),
    /// Upright cloth folds round z = 0, 5 cm from crest to crest and 3 cm deep (drawn only).
    Folds,
}

/// A foot 0.4 cm above the floor or sunk 0.7 cm into it, and its leg, moved by `dx`.
fn leg(x: f32, lift: f32, height: f32, dx: f32) -> [Shape; 2] {
    let x = x + dx;
    [
        Shape::Box([x - 0.045, lift, -0.10], [x + 0.045, height, 0.16]),
        Shape::Tube([x, -0.05], 0.05, 0.05, 0.05, 0.9),
    ]
}

/// What stands on the floor beside the second leg: the stone, the first leg, and hems 0.4, 1.5 and
/// 7 cm up with feet inside.
fn standing() -> Vec<Shape> {
    let mut shapes = vec![Shape::Box([-1.02, 0.0, -0.10], [-0.78, 0.14, 0.10])];
    shapes.extend(leg(-0.455, 0.004, 0.08, 0.0));
    for (x, lift) in [(0.20, 0.004), (0.70, 0.015), (1.20, 0.07)] {
        shapes.push(Shape::Tube([x, 0.0], 0.20, 0.13, lift, 0.9));
        for side in [-0.07, 0.07] {
            let x = x + side;
            shapes.push(Shape::Box([x - 0.04, 0.0, -0.10], [x + 0.04, 0.07, 0.14]));
            shapes.push(Shape::Tube([x, -0.04], 0.045, 0.045, 0.05, 0.9));
        }
    }
    shapes
}

fn second_leg() -> [Shape; 2] {
    leg(-0.225, -0.007, 0.065, 0.0)
}

/// Name, the floor's span in x, and what the numpy model of this pass leaves open on the contact
/// line at 2 m coarse, 5 m fine and 5 m coarse, at render size and at half size (through the full
/// depth, as the pass does it).
type Spot = (&'static str, [f32; 2], [f32; 3], [f32; 3]);
const SPOTS: [Spot; 6] = [
    (
        "stone",
        [-1.2, -0.6],
        [0.73, 0.75, 0.75],
        [0.74, 0.75, 0.76],
    ),
    (
        "foot 0.4 cm up",
        [-0.6, -0.34],
        [0.71, 0.71, 0.73],
        [0.72, 0.71, 0.73],
    ),
    (
        "foot 0.7 cm sunk",
        [-0.34, -0.08],
        [0.75, 0.80, 0.82],
        [0.76, 0.79, 0.82],
    ),
    (
        "hem 0.4 cm up",
        [-0.06, 0.46],
        [0.74, 0.63, 0.71],
        [0.74, 0.68, 0.74],
    ),
    (
        "hem 1.5 cm up",
        [0.46, 0.95],
        [0.37, 0.31, 0.37],
        [0.46, 0.39, 0.52],
    ),
    (
        "hem 7 cm up",
        [0.95, 1.5],
        [0.70, 0.75, 0.76],
        [0.70, 0.75, 0.77],
    ),
];

const FOLD: f32 = 0.05;

/// 1 on a fold's crest, -1 at its bottom.
fn crest(x: f32) -> f32 {
    (x * std::f32::consts::TAU / FOLD).cos()
}

impl Shape {
    /// The nearest hit on the ray between 0 and `far`.
    fn hit(&self, o: V3, d: V3, far: f32) -> Option<f32> {
        let mut best = far;
        let mut take = |t: f32, ok: bool| {
            if ok && t > 1e-4 && t < best {
                best = t;
            }
        };
        match *self {
            Shape::Folds => {}
            Shape::Box(low, high) => {
                let (mut near, mut out) = (f32::MIN, f32::MAX);
                for k in 0..3 {
                    let (a, b) = ((low[k] - o[k]) / d[k], (high[k] - o[k]) / d[k]);
                    near = near.max(a.min(b));
                    out = out.min(a.max(b));
                }
                take(if near > 1e-4 { near } else { out }, near <= out);
            }
            Shape::Tube([x, z], r0, r1, y0, y1) => {
                let k = (r1 - r0) / (y1 - y0);
                let (x, z, r, m) = (o[0] - x, o[2] - z, r0 + k * (o[1] - y0), k * d[1]);
                let a = d[0] * d[0] + d[2] * d[2] - m * m;
                let b = x * d[0] + z * d[2] - r * m;
                let q = b * b - a * (x * x + z * z - r * r);
                if q > 0.0 {
                    for root in [-q.sqrt(), q.sqrt()] {
                        let t = (root - b) / a;
                        let y = o[1] + d[1] * t;
                        take(t, y > y0 && y < y1);
                    }
                }
            }
        }
        (best < far).then_some(best)
    }

    fn triangles(&self, out: &mut Vec<[V3; 3]>) {
        let mut quad = |p: [V3; 4]| out.extend([[p[0], p[1], p[2]], [p[0], p[2], p[3]]]);
        match *self {
            Shape::Folds => {
                let at = |i: i32, y: f32| {
                    let x = i as f32 * FOLD / 24.0;
                    [x, y, 0.015 * crest(x)]
                };
                for i in -400..400 {
                    quad([at(i, 0.), at(i + 1, 0.), at(i + 1, 1.2), at(i, 1.2)]);
                }
            }
            Shape::Box(l, h) => {
                for axis in 0..3 {
                    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                    for side in [l, h] {
                        quad([(l, l), (h, l), (h, h), (l, h)].map(|(a, b)| {
                            let mut p = side;
                            p[u] = a[u];
                            p[v] = b[v];
                            p
                        }));
                    }
                }
            }
            Shape::Tube([x, z], r0, r1, y0, y1) => {
                let at = |i: u32, r: f32, y: f32| {
                    let (s, c) = (i as f32 * std::f32::consts::TAU / 96.0).sin_cos();
                    [x + c * r, y, z + s * r]
                };
                for i in 0..96 {
                    quad([
                        at(i, r0, y0),
                        at(i + 1, r0, y0),
                        at(i + 1, r1, y1),
                        at(i, r1, y1),
                    ]);
                }
            }
        }
    }
}

/// The camera of a picture: the eye 1.6 m up and `distance` away, looking at what stands there.
#[derive(Copy, Clone)]
struct Camera {
    eye: V3,
    at: V3,
    focal: f32,
}

impl Camera {
    fn new(distance: f32, focal: f32) -> Self {
        Self {
            eye: [0.19, 1.6, distance],
            at: [0.19, 0.18, 0.0],
            focal,
        }
    }

    fn begin(&self, r: &mut Renderer) {
        let (e, a) = (self.eye, self.at);
        let fov = 2.0 * (H as f32 * 0.5 / self.focal).atan().to_degrees();
        r.begin_mode_3d(e[0], e[1], e[2], a[0], a[1], a[2], 0., 1., 0., fov, 0.);
    }

    fn ray(&self, x: u32, y: u32) -> V3 {
        let f = unit(sub(self.at, self.eye));
        let right = unit(cross(f, [0., 1., 0.]));
        let up = cross(right, f);
        let (x, y) = (
            (x as f32 + 0.5 - W as f32 * 0.5) / self.focal,
            (H as f32 * 0.5 - y as f32 - 0.5) / self.focal,
        );
        along(along(f, right, x), up, y)
    }
}

/// A pixel of the floor beside something: its index, its place, how much of the hemisphere is open
/// within 15 cm (an occluder at `t` counts `1 - t / 15 cm`), and the ground it covers in m2.
struct Ground {
    index: usize,
    x: f32,
    open: f32,
    area: f32,
}

fn ground(camera: Camera, shapes: &[Shape]) -> Vec<Ground> {
    const REACH: f32 = 0.15;
    const RAYS: u32 = 96;
    let forward = unit(sub(camera.at, camera.eye));
    let mut found = Vec::new();
    for y in 0..H {
        for x in 0..W {
            let d = camera.ray(x, y);
            let t = -camera.eye[1] / d[1];
            let p = along(camera.eye, d, t);
            if d[1] >= 0.0 || p[2].abs() > 0.45 || !(-1.25..1.6).contains(&p[0]) {
                continue;
            }
            if shapes.iter().any(|s| s.hit(camera.eye, d, t).is_some()) {
                continue;
            }
            let start = [p[0], 5e-4, p[2]];
            let noise =
                (52.982_918 * (0.067_110_56 * x as f32 + 0.005_837_15 * y as f32).fract()).fract();
            let mut closed = 0.0;
            for i in 0..RAYS {
                let u = (noise + (i as f32 + 0.5) / RAYS as f32).fract();
                let (s, c) = (std::f32::consts::TAU * (noise * 7.0 + i as f32 * 0.618_034).fract())
                    .sin_cos();
                let dir = [u.sqrt() * c, (1.0 - u).sqrt(), u.sqrt() * s];
                let hit = shapes.iter().filter_map(|s| s.hit(start, dir, REACH));
                closed += hit.reduce(f32::min).map_or(0.0, |t| 1.0 - t / REACH);
            }
            let z = t * dot(d, forward);
            found.push(Ground {
                index: (y * W + x) as usize,
                x: p[0],
                open: 1.0 - closed / RAYS as f32,
                // (the pixel's area at this depth, over the sine of the angle it is seen at)
                area: (z / camera.focal).powi(2) / (-unit(d)[1]),
            });
        }
    }
    found
}

// ------------------------------------------------------------------ the renderer

struct Stage {
    eng: EngineState,
    /// Indirectly lit grey, the same in the sun, and one with some shape to it for the sheet.
    shade: MaterialHandle,
    sun: MaterialHandle,
    shaped: MaterialHandle,
    /// The shade with a soft dark line 4 cm wide round the second foot, drawn without the pass.
    painted: MaterialHandle,
    /// The floor's material, where it is not that of the rest.
    floor: Option<MaterialHandle>,
}

const FLOOR: u64 = 1;
const STANDING: u64 = 2;
const LEG: u64 = 3;
const WALL: u64 = 4;
const FOLDS: u64 = 5;

fn material(body: &str) -> String {
    format!(
        r#"
#include "material_abi.wgsl"
struct V {{
    @builtin(position) clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) place: vec3<f32>,
    /// How far the second leg has still to go in x.
    @location(2) leg: f32,
}}
@vertex fn vs_main(v: VertexInput) -> V {{
    return V(draw.mvp * vec4<f32>(v.position, 1.0), v.normal, v.position, draw.model_tint.x);
}}
@fragment fn fs_main(in: V) -> OpaqueOut {{
    var out: OpaqueOut;
    {body}
    return out;
}}
"#
    )
}

impl Stage {
    fn new() -> Option<Self> {
        let instance = gpu::Instance::new(crate::gpu_env::descriptor());
        let adapter = crate::test_device::found(
            "contact occlusion: no adapter",
            pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
                .ok(),
        )?;
        let (device, queue) = crate::test_device::found(
            "contact occlusion: no device",
            pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
                required_limits: adapter.limits(),
                ..Default::default()
            }))
            .ok(),
        )?;
        let mut eng = EngineState::new(Renderer::new_headless(device, queue, W, H));
        let cube = eng.models.gen_mesh_cube(1., 1., 1.);
        let template = (*eng.models.get(cube).unwrap().meshes[0]).clone();
        let r = &mut eng.renderer;
        r.set_render_scale(1.0);
        r.set_taa_enabled(false);
        r.set_auto_exposure(false);
        r.set_shadows_enabled(false);
        r.set_ssao_enabled(false);
        r.set_ssr_enabled(false);
        r.set_ssgi_enabled(false);
        r.set_bloom_enabled(false);
        r.set_sharpen_strength(0.0);
        r.set_aerial_perspective_strength(0.);
        let floor = Shape::Box([-12., -1., -12.], [12., 0., 12.]);
        let wall = Shape::Box([-12., 0., -2.2], [12., 6., -1.2]);
        for (handle, shapes) in [
            (FLOOR, vec![floor]),
            (STANDING, standing()),
            (LEG, second_leg().to_vec()),
            (WALL, vec![wall]),
            (FOLDS, vec![Shape::Folds]),
        ] {
            let mut triangles = Vec::new();
            shapes.iter().for_each(|s| s.triangles(&mut triangles));
            let mut vertices = Vec::new();
            // Both windings: a hem is seen from inside as well.
            for [a, b, c] in triangles {
                for corners in [[a, b, c], [a, c, b]] {
                    let n = unit(cross(
                        sub(corners[1], corners[0]),
                        sub(corners[2], corners[0]),
                    ));
                    vertices.extend(corners.map(|position| Vertex3D {
                        position,
                        normal: n,
                        color: [1.; 4],
                        ..Default::default()
                    }));
                }
            }
            let mut mesh = template.clone();
            mesh.indices = (0..vertices.len() as u32).collect();
            mesh.vertices = VertexStore::from_vertices(&vertices);
            assert!(r.cache_model_if_static(handle, &[mesh]));
        }
        let mut compile = |body: &str| r.compile_material(&material(body)).unwrap();
        // albedo.a is the indirect share of the light: 1 in shade, 0 in the sun.
        let shade =
            compile("out.hdr = vec4<f32>(0.5); out.albedo = vec4<f32>(0.5, 0.5, 0.5, 1.0);");
        let sun = compile("out.hdr = vec4<f32>(0.5); out.albedo = vec4<f32>(0.5, 0.5, 0.5, 0.0);");
        let shaped = compile(
            "let n = abs(normalize(in.normal));
    let light = 0.16 + 0.12 * n.y + 0.05 * n.z;
    out.hdr = vec4<f32>(light * vec3<f32>(1.0, 0.92, 0.8), 1.0);
    out.albedo = vec4<f32>(0.5, 0.5, 0.5, 1.0);",
        );
        let painted = compile(
            "let q = abs(in.place.xz - vec2<f32>(in.leg - 0.225, 0.03)) - vec2<f32>(0.045, 0.13);
    let line = saturate(1.0 - length(max(q, vec2<f32>(0.0))) / 0.04);
    out.hdr = vec4<f32>(0.5 - 0.2 * line);
    out.albedo = vec4<f32>(0.5, 0.5, 0.5, 1.0);",
        );
        Some(Self {
            eng,
            shade,
            sun,
            shaped,
            painted,
            floor: None,
        })
    }

    fn renderer(&mut self) -> &mut Renderer {
        &mut self.eng.renderer
    }

    /// One frame of `what`, each thing moved in x by its number; the output's first channel.
    fn frame(&mut self, camera: Camera, material: MaterialHandle, what: &[(u64, f32)]) -> Vec<u8> {
        let rgba = self.picture(camera, material, what);
        rgba.chunks_exact(4).map(|p| p[0]).collect()
    }

    fn picture(
        &mut self,
        camera: Camera,
        material: MaterialHandle,
        what: &[(u64, f32)],
    ) -> Vec<u8> {
        self.eng.begin_frame();
        let floor = self.floor.unwrap_or(material);
        let leg = what.iter().find(|(h, _)| *h == LEG).map_or(0., |(_, x)| *x);
        let r = &mut self.eng.renderer;
        camera.begin(r);
        for &(handle, x) in what {
            let material = if handle == FLOOR { floor } else { material };
            r.submit_material_draw(material, handle, 0, [x, 0., 0.], 1., [leg, 1., 1., 1.]);
        }
        r.screenshot_requested = true;
        self.eng.end_frame();
        let (w, h, rgba) = self.eng.renderer.screenshot_data.take().unwrap();
        assert_eq!((w, h), (W, H));
        rgba
    }

    /// The near visibility, the mean of eight jittered frames.
    fn near(&mut self, camera: Camera, what: &[(u64, f32)]) -> Vec<f32> {
        let shade = self.shade;
        let r = self.renderer();
        r.set_contact_occlusion(1.0);
        r.set_taa_enabled(true);
        assert!(r.set_debug_view(DEBUG_VIEW_CONTACT_OCCLUSION, 0));
        r.reset_temporal_history();
        let mut sum = vec![0f32; (W * H) as usize];
        for _ in 0..8 {
            let frame = self.frame(camera, shade, what);
            for (s, v) in sum.iter_mut().zip(frame) {
                *s += v as f32 / 255. / 8.;
            }
        }
        let r = self.renderer();
        r.set_debug_view(DEBUG_VIEW_OFF, 0);
        r.set_taa_enabled(false);
        r.set_contact_occlusion(0.0);
        sum
    }

    /// What TAA made of the last frame, over the grey every surface has.
    fn resolved(&self) -> Vec<f32> {
        use crate::renderer::quality_readback::ReadbackKind;
        let r = &self.eng.renderer;
        // (the index flips after every frame)
        let texture = &r.taa_textures[1 - r.taa_current_idx];
        let mut encoder = r.device.create_command_encoder(&Default::default());
        let read = r.record_quality_texture(
            &mut encoder,
            texture,
            "contact",
            ReadbackKind::Hdr,
            gpu::TextureAspect::All,
            8,
        );
        r.queue.submit([encoder.finish()]);
        let slice = read.buffer.slice(..);
        slice.map_async(gpu::MapMode::Read, |result| result.unwrap());
        let _ = r.device.poll(gpu::PollType::wait_indefinitely());
        let bytes = slice.get_mapped_range();
        let values = bytes
            .chunks_exact(read.padded_bytes_per_row as usize)
            .flat_map(|row| {
                row[..(read.width * 8) as usize]
                    .chunks_exact(8)
                    .map(|p| half::f16::from_le_bytes([p[0], p[1]]).to_f32() / 0.5)
            })
            .collect();
        drop(bytes);
        values
    }

    /// TAA on, into targets that can be read back.
    fn readable_taa(&mut self, camera: Camera) {
        let shade = self.shade;
        self.renderer().set_taa_enabled(true);
        self.frame(camera, shade, &[(FLOOR, 0.)]);
        let r = self.renderer();
        assert_eq!(r.taa_textures[0].width(), W);
        for i in 0..2 {
            (r.taa_textures[i], r.taa_views[i]) =
                crate::renderer::formats::create_hdr_rt(&r.device, W, H);
        }
        r.drop_postfx_bind_groups();
        r.set_contact_occlusion(1.0);
        r.reset_temporal_history();
    }
}

const SCENE: [(u64, f32); 3] = [(FLOOR, 0.), (STANDING, 0.), (LEG, 0.)];

fn mean(values: impl Iterator<Item = f32>) -> (f32, usize) {
    let (sum, n) = values.fold((0., 0), |(s, n), v| (s + v, n + 1));
    (sum / n.max(1) as f32, n)
}

fn all_shapes() -> Vec<Shape> {
    let mut shapes = standing();
    shapes.extend(second_leg());
    shapes
}

// ------------------------------------------------------------------ the tests

#[test]
fn off_is_the_picture_it_was() {
    let Some(mut stage) = Stage::new() else {
        return;
    };
    let camera = Camera::new(2., COARSE);
    let shade = stage.shade;
    let never = stage.picture(camera, shade, &SCENE);
    let off = |r: &Renderer| {
        let plan = r.last_frame_plan.as_ref().unwrap();
        assert!(plan.pass("contact_occlusion").is_none());
        assert_eq!(r.contact_occlusion.targets.size(), (1, 1));
        assert!(!r.contact_occlusion.ran);
    };
    off(stage.renderer());
    assert!(stage.renderer().contact_occlusion.pipelines.is_none());

    stage.renderer().set_contact_occlusion(0.8);
    let on = stage.picture(camera, shade, &SCENE);
    let r = stage.renderer();
    let plan = r.last_frame_plan.as_ref().unwrap();
    assert!(plan.pass("contact_occlusion").is_some());
    assert_eq!(r.contact_occlusion.targets.size(), (W, H));
    let darker = never
        .iter()
        .zip(&on)
        .filter(|(a, b)| a.saturating_sub(**b) > 8)
        .count();
    assert!(darker > 1000, "on, it draws something: {darker}");
    assert!(never.iter().zip(&on).all(|(a, b)| b <= a), "only darker");

    stage.renderer().set_contact_occlusion(0.0);
    let again = stage.picture(camera, shade, &SCENE);
    off(stage.renderer());
    assert!(again == never, "off after on: not the same bytes");
    say(format_args!("off: the same bytes, no pass, 1x1 targets"));
}

#[test]
fn a_strength_alone_keeps_the_targets() {
    let Some(mut stage) = Stage::new() else {
        return;
    };
    let r = stage.renderer();
    let mut state = ContactOcclusion::new(&r.device);
    assert!(!state.ensure_targets(&r.device, 1000, 501));
    state.strength = 0.8;
    assert!(state.ensure_targets(&r.device, 1000, 501));
    state.strength = 0.3;
    state.radius = 0.3;
    state.in_light = 1.0;
    assert!(!state.ensure_targets(&r.device, 1000, 501));
    state.downscale = 2;
    assert!(state.ensure_targets(&r.device, 1000, 501));
    assert_eq!(state.targets.size(), (500, 251));
    state.strength = 0.0;
    assert!(state.ensure_targets(&r.device, 1000, 501));
    assert_eq!(state.targets.size(), (1, 1));
}

/// On the floor where the traced rays find less than 0.75 open, against those rays and against the
/// numpy model the pass was designed with.
#[test]
fn the_contact_line_is_as_dark_as_traced() {
    let Some(mut stage) = Stage::new() else {
        return;
    };
    let shapes = all_shapes();
    let mut failed = Vec::new();
    for (view, (distance, focal)) in [(2., COARSE), (5., FINE), (5., COARSE)]
        .into_iter()
        .enumerate()
    {
        let camera = Camera::new(distance, focal);
        let floor = ground(camera, &shapes);
        for half in [false, true] {
            stage
                .renderer()
                .set_contact_occlusion_downscale(1 + u32::from(half));
            let near = stage.near(camera, &SCENE);
            for (name, span, full_model, half_model) in SPOTS {
                let line = || {
                    floor
                        .iter()
                        .filter(move |g| g.open < 0.75 && g.x > span[0] && g.x < span[1])
                };
                let (traced, pixels) = mean(line().map(|g| g.open));
                let (drawn, _) = mean(line().map(|g| near[g.index]));
                let model = if half { half_model } else { full_model }[view];
                say(format_args!(
                    "{name}, {distance} m, focal {focal} px, 1/{} size: {drawn:.3} open, traced \
                     {traced:.3}, model {model:.2}, {pixels} pixels",
                    1 + u32::from(half)
                ));
                assert!(pixels > 30, "{name}: the line is not in the picture");
                // The light under a hem 1.5 cm up is hidden from the picture: darker than traced.
                let darker = if name.starts_with("hem 1.5") {
                    0.35
                } else {
                    0.12
                };
                // At 5 m the line is few pixels wide: the model itself is up to 0.17 lighter.
                let lighter = if view == 0 { 0.12 } else { 0.20 };
                if (drawn - model).abs() > 0.06
                    || drawn < traced - darker
                    || drawn > traced + lighter
                {
                    failed.push(format!(
                        "{name} at {distance} m, focal {focal}, half {half}: {drawn:.3}, traced \
                         {traced:.3}, model {model:.2}"
                    ));
                }
            }
            // Away from everything the floor is open.
            let (open, _) = mean(
                floor
                    .iter()
                    .filter(|g| g.open > 0.999)
                    .map(|g| near[g.index]),
            );
            say(format_args!(
                "open floor, {distance} m, half {half}: {open:.4}"
            ));
            if open < 0.995 {
                failed.push(format!("open floor {open}"));
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

#[test]
fn a_wall_behind_a_figure_stays_open() {
    let Some(mut stage) = Stage::new() else {
        return;
    };
    let camera = Camera::new(3., COARSE);
    let shapes = all_shapes();
    for divisor in [1, 2] {
        stage.renderer().set_contact_occlusion_downscale(divisor);
        let near = stage.near(
            camera,
            &[(FLOOR, 0.), (STANDING, 0.), (LEG, 0.), (WALL, 0.)],
        );
        let mut wall = Vec::new();
        for y in 0..H {
            for x in 0..W {
                let d = camera.ray(x, y);
                let t = (-1.2 - camera.eye[2]) / d[2];
                let height = camera.eye[1] + d[1] * t;
                if height > 0.2 && !shapes.iter().any(|s| s.hit(camera.eye, d, t).is_some()) {
                    wall.push(near[(y * W + x) as usize]);
                }
            }
        }
        wall.sort_by(f32::total_cmp);
        let (average, pixels) = mean(wall.iter().copied());
        let darkest = wall[pixels / 100];
        say(format_args!(
            "wall 1.2 m behind, 1/{divisor} size: mean {average:.4}, darkest 1 % {darkest:.3}, \
             {pixels} pixels"
        ));
        assert!(pixels > 20_000 && average >= 0.99 && darkest >= 0.99);
    }
}

#[test]
fn an_open_slope_has_no_grey_and_no_stripes() {
    let Some(mut stage) = Stage::new() else {
        return;
    };
    // Low over the floor, so that the depth changes fast from row to row.
    let camera = Camera {
        eye: [0., 0.6, 3.],
        at: [1., 0., -1.],
        focal: COARSE,
    };
    for divisor in [1, 2] {
        stage.renderer().set_contact_occlusion_downscale(divisor);
        let near = stage.near(camera, &[(FLOOR, 0.)]);
        let (w, h) = (W as usize, H as usize);
        let (average, _) = mean(near.iter().copied());
        let column = |x: usize| mean((h / 4..h).map(|y| near[y * w + x])).0;
        let row = |y: usize| mean((0..w).map(|x| near[y * w + x])).0;
        let darkest = (0..w)
            .map(column)
            .chain((h / 4..h).map(row))
            .fold(1f32, f32::min);
        say(format_args!(
            "open slope, 1/{divisor} size: mean {average:.4}, darkest row or column {darkest:.4}"
        ));
        assert!(average >= 0.995 && darkest >= 0.99);
    }
}

#[test]
fn the_sun_s_share_is_left_alone() {
    let Some(mut stage) = Stage::new() else {
        return;
    };
    let camera = Camera::new(2., COARSE);
    let (sun, shade) = (stage.sun, stage.shade);
    let plain = stage.picture(camera, sun, &SCENE);
    stage.renderer().set_contact_occlusion(0.8);
    let lit = stage.picture(camera, sun, &SCENE);
    assert!(plain == lit, "share 0 in the sun changes nothing");
    let shaded = stage.picture(camera, shade, &SCENE);
    assert!(shaded != lit);
    stage.renderer().set_ambient_occlusion_in_light(1.0);
    let all = stage.picture(camera, sun, &SCENE);
    let apart = all.iter().zip(&shaded).map(|(a, b)| a.abs_diff(*b)).max();
    assert!(apart <= Some(1), "share 1 is the shade's: {apart:?}");
}

/// A leg at 1.5 m/s, 60 frames a second, that arrives with frame 23, and stands from then on.
fn step(frame: u32) -> [(u64, f32); 3] {
    let x = 1.5 * (frame.min(23) as f32 - 23.) / 60.;
    [(FLOOR, 0.), (STANDING, 0.), (LEG, x)]
}

/// The pass alone, before TAA: what it draws the moment the leg arrives is, byte for byte, what it
/// draws of a leg that always stood there. And how far one frame is from the mean of eight.
#[test]
fn the_pass_keeps_nothing_of_the_frame_before() {
    let Some(mut stage) = Stage::new() else {
        return;
    };
    let camera = Camera::new(3., FINE * 0.75);
    let floor = ground(camera, &all_shapes());
    let shade = stage.shade;
    let r = stage.renderer();
    r.set_contact_occlusion(1.0);
    r.set_taa_enabled(true);
    assert!(r.set_debug_view(DEBUG_VIEW_CONTACT_OCCLUSION, 0));
    let mut run = |from: u32| {
        stage.renderer().reset_temporal_history();
        let frames = (0..24).map(|frame| stage.frame(camera, shade, &step(from + frame)));
        frames.collect::<Vec<_>>()
    };
    let (moving, still) = (run(0), run(23));
    assert!(moving[22] != still[22], "the leg moves");
    assert!(moving[23] == still[23], "the frame before shows");
    let mut off = 0;
    for g in &floor {
        let (average, _) = mean(still[16..].iter().map(|f| f[g.index] as f32));
        off += usize::from((still[23][g.index] as f32 - average).abs() > 25.5);
    }
    let off = off as f32 / floor.len() as f32;
    say(format_args!(
        "a leg at 1.5 m/s: the pass draws the same bytes as of one that stands; one frame against \
         the mean of 8: {:.2} % of {} pixels off by over 0.1",
        off * 100.,
        floor.len()
    ));
    assert!(off < 0.01);
}

/// After TAA. It holds a thin dark line on the floor for some frames after the leg has moved on,
/// whoever drew the line, so the pass is measured beside a line a material paints there.
#[test]
fn it_stands_still_and_follows_a_step() {
    let Some(mut stage) = Stage::new() else {
        return;
    };
    let camera = Camera::new(3., FINE * 0.75);
    let floor = ground(camera, &all_shapes());
    let shade = stage.shade;
    stage.readable_taa(camera);
    let mut found = Vec::new();
    for (name, strength, painted) in [
        ("without the pass", 0.0, None),
        ("a painted line, without the pass", 0.0, Some(stage.painted)),
        ("the pass", 1.0, None),
    ] {
        stage.renderer().set_contact_occlusion(strength);
        stage.floor = painted;
        stage.renderer().reset_temporal_history();
        let mut pictures = Vec::new();
        for frame in 0..40 {
            stage.frame(camera, shade, &step(frame));
            if frame == 23 || frame == 39 {
                pictures.push(stage.resolved());
            }
        }
        stage.renderer().reset_temporal_history();
        for _ in 0..24 {
            stage.frame(camera, shade, &SCENE);
        }
        let still = stage.resolved();
        for (picture, when) in pictures.iter().zip(["on arrival", "16 frames later"]) {
            let (picture, still) = (&picture[..], &still[..]);
            let path = || {
                let path = floor.iter().filter(|g| g.x > -0.40 && g.x < -0.06);
                path.map(move |g| picture[g.index] - still[g.index])
            };
            let (average, pixels) = mean(path());
            let off = path().filter(|d| d.abs() > 0.1).count() as f32 / pixels as f32;
            say(format_args!(
                "a leg at 1.5 m/s after TAA, {name}, {when}: moving minus still {average:.4}, \
                 {:.2} % of {pixels} pixels off by over 0.1",
                off * 100.
            ));
            assert!(pixels > 5000);
            found.push((average, off));
        }
    }
    // (the pass is on, and the picture has settled)
    let mut frames = Vec::new();
    for _ in 0..32 {
        stage.frame(camera, shade, &SCENE);
        frames.push(stage.resolved());
    }
    let (deviation, _) = mean(floor.iter().filter(|g| g.open < 0.95).map(|g| {
        let (m, n) = mean(frames.iter().map(|f| f[g.index]));
        (frames.iter().map(|f| (f[g.index] - m).powi(2)).sum::<f32>() / n as f32).sqrt()
    }));
    say(format_args!(
        "32 still frames with TAA: standard deviation {deviation:.4}"
    ));
    let [nothing, nothing_later, painted, _, pass, pass_later] = found[..] else {
        unreachable!()
    };
    assert!(
        nothing.1 == 0.0 && nothing_later.1 == 0.0,
        "the floor is one grey"
    );
    // The pass's line is wider and darker than the painted one; the trail is of the same kind.
    assert!(pass.1 < 2.0 * painted.1, "more than TAA's trail: {found:?}");
    assert!(
        pass.0.abs() < 0.005 && pass_later.0.abs() < 0.005,
        "{found:?}"
    );
    assert!(pass_later.1 < 0.01, "it does not fade: {found:?}");
    assert!(deviation <= 0.006);
}

#[test]
fn the_line_keeps_its_width_at_every_render_scale() {
    let Some(mut stage) = Stage::new() else {
        return;
    };
    let camera = Camera::new(5., FINE);
    let floor = ground(camera, &all_shapes());
    let mut widths = Vec::new();
    for scale in [1.0, 0.67, 0.5, 0.34] {
        stage.renderer().set_render_scale(scale);
        let near = stage.near(camera, &SCENE);
        // Under the hem 1.5 cm up, 40 cm wide: the closed share of the ground over its width.
        let hem = floor.iter().filter(|g| g.x > 0.46 && g.x < 0.95);
        let width = hem.map(|g| (1. - near[g.index]) * g.area).sum::<f32>() / 0.4;
        say(format_args!(
            "hem 1.5 cm up, 5 m, render scale {scale}: {:.2} cm",
            width * 100.
        ));
        widths.push((scale, width));
    }
    for (scale, width) in &widths {
        // one render pixel, laid on the ground at this angle
        let pixel = 5.2 / (FINE * scale) / 0.3;
        assert!((width - widths[0].1).abs() <= pixel, "{widths:?}");
    }
}

/// Folds 3 cm deep are dark from the wide occlusion already: the near term may not make them black.
#[test]
fn folds_do_not_turn_black() {
    let Some(mut stage) = Stage::new() else {
        return;
    };
    let camera = Camera::new(2., COARSE);
    let what = [(FLOOR, 0.), (FOLDS, 0.)];
    // What the output makes of a known light: a ramp across the picture, to read the wide term
    // back, which is applied on the way to it.
    let ramp = stage
        .renderer()
        .compile_material(&material(
            "out.hdr = vec4<f32>(vec3<f32>(in.clip.x / 832.0 * 0.5), 1.0); \
             out.albedo = vec4<f32>(0.5, 0.5, 0.5, 1.0);",
        ))
        .unwrap();
    let down = Camera {
        eye: [0., 2., 0.1],
        at: [0., 0., 0.],
        focal: COARSE,
    };
    let curve = stage.frame(down, ramp, &[(FLOOR, 0.)]);
    let curve = &curve[(H / 2 * W) as usize..][..W as usize];
    let light = |byte: u8| curve.partition_point(|v| *v < byte) as f32 / W as f32;
    let mut places = Vec::new();
    for y in 0..H {
        for x in 0..W {
            let d = camera.ray(x, y);
            let p = along(camera.eye, d, -camera.eye[2] / d[2]);
            if p[1] > 0.2 && p[1] < 0.6 && (p[0] - 0.19).abs() < 0.5 {
                places.push(((y * W + x) as usize, crest(p[0])));
            }
        }
    }
    let shade = stage.shade;
    let mut pictures = Vec::new();
    for (wide, strength) in [(true, 0.0), (false, 0.8), (true, 0.8)] {
        let r = stage.renderer();
        r.set_taa_enabled(true);
        r.set_ssao_enabled(wide);
        r.set_contact_occlusion(strength);
        r.reset_temporal_history();
        let mut last = Vec::new();
        for _ in 0..24 {
            last = stage.frame(camera, shade, &what);
        }
        pictures.push(last.into_iter().map(light).collect::<Vec<f32>>());
    }
    let mut bottoms = Vec::new();
    for (name, picture) in ["wide alone", "near alone", "both"].iter().zip(&pictures) {
        let part = |low: f32, high: f32| {
            let inside = places.iter().filter(|(_, c)| *c >= low && *c <= high);
            let mut values: Vec<f32> = inside.map(|(i, _)| picture[*i]).collect();
            values.sort_by(f32::total_cmp);
            (mean(values.iter().copied()).0, values[values.len() / 100])
        };
        let (bottom, darkest) = part(-1.0, -0.7);
        let (top, _) = part(0.7, 1.0);
        say(format_args!(
            "folds 3 cm deep, {name}: {bottom:.3} of the light at the bottom (darkest 1 % \
             {darkest:.3}), {top:.3} on the crest"
        ));
        bottoms.push((bottom, darkest));
    }
    let [wide, near, both] = bottoms[..] else {
        unreachable!()
    };
    assert!(wide.0 > 0.0 && near.0 < 0.95, "both draw something");
    // (0.02: the output's 8 bits)
    assert!(near.1 >= 0.25 - 0.02, "under the limit: {near:?}");
    assert!(both.1 >= 0.25 * wide.1 - 0.02 && both.0 > 0.05);
}

/// Off, on at 0.8 with today's wide occlusion, and the near term alone.
#[test]
fn a_sheet_to_look_at() {
    let Some(directory) = std::env::var_os("BLOOM_KEEP_CONTACT") else {
        return;
    };
    let Some(mut stage) = Stage::new() else {
        return;
    };
    let with_wall = [(FLOOR, 0.), (STANDING, 0.), (LEG, 0.), (WALL, 0.)];
    let slope = Camera {
        eye: [0., 0.6, 3.],
        at: [1., 0., -1.],
        focal: COARSE,
    };
    let rows: [(Camera, &[(u64, f32)]); 5] = [
        (Camera::new(2., COARSE), &SCENE),
        (Camera::new(5., FINE), &SCENE),
        (Camera::new(3., COARSE), &with_wall),
        (slope, &[(FLOOR, 0.)]),
        (Camera::new(2., COARSE), &[(FLOOR, 0.), (FOLDS, 0.)]),
    ];
    let mut sheet = image::RgbImage::new(3 * W, rows.len() as u32 * H);
    let shaped = stage.shaped;
    for (row, (camera, what)) in rows.into_iter().enumerate() {
        let near = stage.near(camera, what);
        let r = stage.renderer();
        r.set_ssao_enabled(true);
        r.set_taa_enabled(true);
        let mut pictures = Vec::new();
        for strength in [0.0, 0.8] {
            stage.renderer().set_contact_occlusion(strength);
            stage.renderer().reset_temporal_history();
            let mut last = Vec::new();
            for _ in 0..24 {
                last = stage.picture(camera, shaped, what);
            }
            pictures.push(last);
        }
        stage.renderer().set_ssao_enabled(false);
        for y in 0..H {
            for x in 0..W {
                let i = (y * W + x) as usize;
                let grey = [(near[i] * 255.).round() as u8; 3];
                let rgb = |p: &[u8]| [p[i * 4], p[i * 4 + 1], p[i * 4 + 2]];
                for (column, colour) in [rgb(&pictures[0]), rgb(&pictures[1]), grey]
                    .into_iter()
                    .enumerate()
                {
                    sheet.put_pixel(
                        column as u32 * W + x,
                        row as u32 * H + y,
                        image::Rgb(colour),
                    );
                }
            }
        }
    }
    std::fs::create_dir_all(&directory).unwrap();
    sheet
        .save(std::path::Path::new(&directory).join("contact-occlusion.png"))
        .unwrap();
}
