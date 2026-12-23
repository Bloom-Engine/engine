use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::device_negotiation::{
    request_device_with_fallback, DeviceRequestOptions, DeviceRequestProfile,
};
use bloom_shared::renderer::material_pipeline::{Bucket, FragmentProfile};
use bloom_shared::renderer::{Renderer, Vertex3D};
use std::path::PathBuf;
use std::time::Instant;

mod foliage_crowd;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum Workload {
    #[default]
    StaticUltra,
    VisibilityLowOverdraw,
    VisibilityLayeredOverdraw,
    /// 600 draws of a game material that reads the scene behind it.
    MaterialDraws,
    /// Grass reading the impulse field, splats, a skinned crowd, shadowed lamps and SSGI.
    FoliageCrowd,
    /// The same crowd, lamps and SSGI with no grass and no impulse field at all.
    Crowd,
}

impl Workload {
    fn parse(value: &str) -> Result<Self, String> {
        match value {
            "static-ultra" => Ok(Self::StaticUltra),
            "visibility-low-overdraw" => Ok(Self::VisibilityLowOverdraw),
            "visibility-layered-overdraw" => Ok(Self::VisibilityLayeredOverdraw),
            "material-draws" => Ok(Self::MaterialDraws),
            "foliage-crowd" => Ok(Self::FoliageCrowd),
            "crowd" => Ok(Self::Crowd),
            _ => Err(format!(
                "--workload must be static-ultra, visibility-low-overdraw, visibility-layered-overdraw, material-draws, foliage-crowd or crowd (got {value})"
            )),
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::StaticUltra => "static-ultra",
            Self::VisibilityLowOverdraw => "visibility-low-overdraw",
            Self::VisibilityLayeredOverdraw => "visibility-layered-overdraw",
            Self::MaterialDraws => "material-draws",
            Self::FoliageCrowd => "foliage-crowd",
            Self::Crowd => "crowd",
        }
    }

    const fn retained_layers(self) -> u32 {
        match self {
            Self::StaticUltra | Self::MaterialDraws | Self::FoliageCrowd | Self::Crowd => 0,
            Self::VisibilityLowOverdraw => 1,
            Self::VisibilityLayeredOverdraw => 8,
        }
    }
}

#[derive(Clone, Debug)]
struct Config {
    width: u32,
    height: u32,
    warmup_frames: u32,
    measured_frames: u32,
    quality_preset: u32,
    render_scale: Option<f32>,
    reactive_transparency: bool,
    profile_passes: bool,
    /// Ask for the device the Android crate asks for (four bind groups), not the desktop one.
    folded_mobile: bool,
    /// The crowd workloads' fog: start and ramp in metres (`setFogStart`), and the
    /// height falloff.
    fog: foliage_crowd::Fog,
    workload: Workload,
    /// `--character-tiles COUNT,RANGE`: reserve COUNT character shadow tiles before the
    /// renderer exists and use them for the characters within RANGE metres
    /// (`setCharacterShadowCapacity`, `setCharacterShadows`).
    character_tiles: Option<(u32, f32)>,
    /// `--figure-at D` (crowd workloads): one figure alone, D metres ahead of a still camera.
    figure_at: Option<f32>,
    /// `--figures N`: N figures together at `--figure-at`.
    figures: u32,
    /// `--wall PIECES`: a 1.2 M-triangle town block beside the figure, in PIECES meshes.
    wall: u32,
    /// `--figure-detail N`: the figure's triangles cut into N² each.
    figure_detail: u32,
    /// `--figure-proxy`: the figure with a coarse proxy for other figures' shadow tiles and the lamps.
    figure_proxy: bool,
    /// `--sun X,Y,Z`: the direction toward the sun.
    sun: Option<[f64; 3]>,
    output: PathBuf,
    /// Gets one more frame after the measured ones, as raw pixels.
    capture: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Percentiles {
    mean: f64,
    p50: f64,
    p95: f64,
    p99: f64,
    max: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct UploadStats {
    measured_frames: usize,
    buffer_total_bytes: u64,
    texture_total_bytes: u64,
    per_frame: Percentiles,
}

#[derive(Clone, Copy, Debug, Default)]
struct FrameTiming {
    render_submit_ms: f64,
    prepare_ms: f64,
    end_frame_ms: f64,
    draw_instructions: u64,
    end_frame_instructions: u64,
    /// Processor time of this thread in `end_frame`, nanoseconds: a thread that waits uses none.
    end_frame_thread_ns: u64,
}

/// What `thread_instructions` counts on this system.
const THREAD_COUNTER: &str = if cfg!(windows) {
    "cycles"
} else {
    "instructions"
};

/// Instructions this thread has retired, where the system tells (macOS). Machine load does not
/// change them, unlike times. On Windows, which tells instructions only to an administrator,
/// the cycles this thread has run (`QueryThreadCycleTime`): they do not count waiting either,
/// but they do count a slower clock.
fn thread_instructions() -> u64 {
    #[cfg(windows)]
    {
        use windows::Win32::System::Threading::GetCurrentThread;
        use windows::Win32::System::WindowsProgramming::QueryThreadCycleTime;
        let mut cycles = 0;
        if unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut cycles) }.is_ok() {
            return cycles;
        }
    }
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn thread_selfcounts(kind: u32, buffer: *mut [u64; 2], size: usize) -> i32;
        }
        const THSC_CPI: u32 = 1; // instructions, cycles
        let mut counts = [0u64; 2];
        if unsafe { thread_selfcounts(THSC_CPI, &mut counts, 16) } == 0 {
            return counts[0];
        }
    }
    0
}

/// Processor time this thread has used, nanoseconds (0 where there is no such clock).
fn thread_cpu_ns() -> u64 {
    // Two 64-bit fields: the layout of `timespec` on the 64-bit systems this tool runs on.
    #[cfg(all(unix, target_pointer_width = "64"))]
    {
        #[repr(C)]
        struct Timespec {
            seconds: i64,
            nanoseconds: i64,
        }
        extern "C" {
            fn clock_gettime(clock: i32, time: *mut Timespec) -> i32;
        }
        // CLOCK_THREAD_CPUTIME_ID
        let clock = if cfg!(target_vendor = "apple") { 16 } else { 3 };
        let mut time = Timespec {
            seconds: 0,
            nanoseconds: 0,
        };
        if unsafe { clock_gettime(clock, &mut time) } == 0 {
            return time.seconds as u64 * 1_000_000_000 + time.nanoseconds as u64;
        }
    }
    0
}

struct ReportMeasurements {
    actual_render_scale: f32,
    render_submit: Percentiles,
    prepare: Percentiles,
    end_frame: Percentiles,
    uploads: UploadStats,
    pass_profile: Option<String>,
}

fn parse_u32(value: Option<String>, flag: &str) -> Result<u32, String> {
    value
        .ok_or_else(|| format!("missing value for {flag}"))?
        .parse()
        .map_err(|_| format!("{flag} must be an unsigned integer"))
}

fn parse_f32(value: Option<String>, flag: &str) -> Result<f32, String> {
    value
        .ok_or_else(|| format!("missing value for {flag}"))?
        .parse()
        .map_err(|_| format!("{flag} must be a number"))
}

/// `X,Y,Z`: exactly three finite numbers, and a direction (not all zero).
fn parse_sun(value: &str) -> Result<[f64; 3], String> {
    let bad = || format!("--sun takes X,Y,Z, a direction toward the sun (got {value})");
    let parts = (value.split(','))
        .map(|part| part.trim().parse::<f64>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| bad())?;
    let sun = <[f64; 3]>::try_from(parts).map_err(|_| bad())?;
    let usable = sun.iter().all(|v| v.is_finite()) && sun.iter().any(|v| *v != 0.0);
    usable.then_some(sun).ok_or_else(bad)
}

fn config() -> Result<Config, String> {
    let mut width = 1920;
    let mut height = 1080;
    let mut warmup_frames = 180;
    let mut measured_frames = 300;
    let mut quality_preset = 4;
    let mut render_scale = None;
    let mut reactive_transparency = false;
    let mut profile_passes = false;
    let mut folded_mobile = false;
    let mut fog = foliage_crowd::Fog::default();
    let mut workload = Workload::StaticUltra;
    let mut character_tiles = None;
    let mut figure_at = None;
    let mut figures = 1;
    let mut wall = 0;
    let mut figure_detail = 0;
    let mut figure_proxy = false;
    let mut sun = None;
    let mut output = None;
    let mut capture: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--width" => width = parse_u32(args.next(), "--width")?,
            "--height" => height = parse_u32(args.next(), "--height")?,
            "--warmup" => warmup_frames = parse_u32(args.next(), "--warmup")?,
            "--frames" => measured_frames = parse_u32(args.next(), "--frames")?,
            "--quality-preset" => {
                quality_preset = parse_u32(args.next(), "--quality-preset")?.min(4);
            }
            "--render-scale" => {
                render_scale = Some(parse_f32(args.next(), "--render-scale")?.clamp(0.15, 1.0));
            }
            "--reactive-transparency" => reactive_transparency = true,
            "--profile-passes" => profile_passes = true,
            "--folded-mobile" => folded_mobile = true,
            "--fog-start" => {
                let value = args
                    .next()
                    .ok_or_else(|| "missing value for --fog-start".to_owned())?;
                let parts: Vec<f32> = value
                    .split(',')
                    .map(|part| part.trim().parse::<f32>())
                    .collect::<Result<_, _>>()
                    .map_err(|_| format!("--fog-start takes D0,RAMP in metres (got {value})"))?;
                let [d0, ramp] = parts[..] else {
                    return Err(format!("--fog-start takes D0,RAMP in metres (got {value})"));
                };
                fog.start = [d0, ramp];
            }
            "--character-tiles" => {
                let value = args
                    .next()
                    .ok_or_else(|| "missing value for --character-tiles".to_owned())?;
                let bad = || format!("--character-tiles takes COUNT,RANGE (got {value})");
                let (count, range) = value.split_once(',').ok_or_else(bad)?;
                character_tiles = Some((
                    count.trim().parse::<u32>().map_err(|_| bad())?,
                    range.trim().parse::<f32>().map_err(|_| bad())?,
                ));
            }
            "--figure-at" => figure_at = Some(parse_f32(args.next(), "--figure-at")?),
            "--figures" => figures = parse_u32(args.next(), "--figures")?,
            "--wall" => wall = parse_u32(args.next(), "--wall")?,
            "--figure-detail" => figure_detail = parse_u32(args.next(), "--figure-detail")?,
            // the tiles' seed as before the seed by cells: the full-tile triangle
            "--figure-proxy" => figure_proxy = true,
            "--sun" => {
                let value = args
                    .next()
                    .ok_or_else(|| "missing value for --sun".to_owned())?;
                sun = Some(parse_sun(&value)?);
            }
            // (every figure whole in every tile, and a tile for a figure out of the picture)
            "--full-tiles" => bloom_shared::character_shadows::set_full_tiles(true),
            "--tile-seed-triangle" => bloom_shared::character_shadows::set_seed_by_cells(false),
            "--fog-falloff" => fog.falloff = parse_f32(args.next(), "--fog-falloff")?,
            "--workload" => {
                workload = Workload::parse(
                    &args
                        .next()
                        .ok_or_else(|| "missing value for --workload".to_owned())?,
                )?;
            }
            "--trace-dir" => {
                return Err(
                    "--trace-dir is gone with wgpu's API trace (issue 402): every report \
                            has its uploads, counted by the backend"
                        .to_owned(),
                );
            }
            "--capture" => {
                capture = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| "missing value for --capture".to_owned())?,
                ));
            }
            "--out" => {
                output = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| "missing value for --out".to_owned())?,
                ));
            }
            _ => return Err(format!("unknown argument {flag}")),
        }
    }
    if width == 0 || height == 0 || warmup_frames == 0 || measured_frames < 2 {
        return Err("width/height/warmup must be positive and frames must be >= 2".to_owned());
    }
    Ok(Config {
        width,
        height,
        warmup_frames,
        measured_frames,
        quality_preset,
        render_scale,
        reactive_transparency,
        profile_passes,
        folded_mobile,
        fog,
        workload,
        character_tiles,
        figure_at,
        figures,
        wall,
        figure_detail,
        figure_proxy,
        sun,
        output: output.ok_or_else(|| "--out is required".to_owned())?,
        capture,
    })
}

fn percentile(sorted: &[f64], quantile: f64) -> f64 {
    let index = ((sorted.len() - 1) as f64 * quantile).ceil() as usize;
    sorted[index]
}

fn percentiles(values: impl IntoIterator<Item = f64>) -> Percentiles {
    let mut sorted: Vec<f64> = values.into_iter().collect();
    if sorted.is_empty() {
        return Percentiles::default();
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    Percentiles {
        mean: sorted.iter().sum::<f64>() / sorted.len() as f64,
        p50: percentile(&sorted, 0.50),
        p95: percentile(&sorted, 0.95),
        p99: percentile(&sorted, 0.99),
        max: *sorted.last().expect("non-empty percentile input"),
    }
}

fn draw_static_ultra_scene(engine: &mut EngineState) {
    let renderer = &mut engine.renderer;
    renderer.set_clear_color(2.0, 2.0, 4.0, 255.0);
    renderer.begin_mode_3d(
        0.0, 8.0, 7.0, // eye
        0.0, 0.0, 0.0, // target
        0.0, 1.0, 0.0, 55.0, 0.0,
    );
    renderer.set_ambient_light(20.0, 24.0, 32.0, 0.12);
    renderer.set_directional_light(-0.5, -1.0, -0.3, 255.0, 242.0, 230.0, 1.2);
    renderer.draw_plane(0.0, 0.0, 0.0, 14.0, 14.0, 110.0, 110.0, 110.0, 255.0);
    renderer.draw_cube(0.0, 0.8, 0.0, 1.6, 1.6, 1.6, 210.0, 105.0, 35.0, 255.0);
    for i in 0..40u32 {
        let t = i as f32 / 40.0 * std::f32::consts::TAU;
        renderer.add_point_light(
            t.cos() * 4.0,
            1.2,
            t.sin() * 4.0,
            3.5,
            0.5 + 0.5 * t.cos(),
            0.5 + 0.5 * (t + 2.094).cos(),
            0.5 + 0.5 * (t + 4.189).cos(),
            1.6,
        );
    }
}

fn draw_retained_visibility_scene(engine: &mut EngineState) {
    let renderer = &mut engine.renderer;
    renderer.set_clear_color(2.0, 2.0, 4.0, 255.0);
    renderer.begin_mode_3d(
        0.0, 0.0, 6.0, // eye
        0.0, 0.0, 0.0, // target
        0.0, 1.0, 0.0, 55.0, 0.0,
    );
    renderer.set_ambient_light(20.0, 24.0, 32.0, 0.12);
    renderer.set_directional_light(-0.5, -1.0, 0.8, 255.0, 242.0, 230.0, 1.2);
}

fn setup_retained_visibility_workload(engine: &mut EngineState, layers: u32) {
    if layers == 0 {
        return;
    }
    const COLUMNS: u32 = 32;
    const ROWS: u32 = 18;
    const SPACING: f32 = 0.335;
    let vertices = vec![
        Vertex3D {
            position: [-0.5, -0.5, 0.0],
            normal: [0.0, 0.0, 1.0],
            color: [1.0; 4],
            uv: [0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            ..Default::default()
        },
        Vertex3D {
            position: [0.5, -0.5, 0.0],
            normal: [0.0, 0.0, 1.0],
            color: [1.0; 4],
            uv: [1.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            ..Default::default()
        },
        Vertex3D {
            position: [0.5, 0.5, 0.0],
            normal: [0.0, 0.0, 1.0],
            color: [1.0; 4],
            uv: [1.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            ..Default::default()
        },
        Vertex3D {
            position: [-0.5, 0.5, 0.0],
            normal: [0.0, 0.0, 1.0],
            color: [1.0; 4],
            uv: [0.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            ..Default::default()
        },
    ];
    let indices = vec![0, 2, 1, 0, 3, 2];
    for layer in (0..layers).rev() {
        for row in 0..ROWS {
            for column in 0..COLUMNS {
                let node = engine.scene.create_node();
                engine
                    .scene
                    .update_geometry(node, vertices.clone(), indices.clone());
                engine.scene.set_trs(
                    node,
                    (column as f32 - (COLUMNS - 1) as f32 * 0.5) * SPACING,
                    (row as f32 - (ROWS - 1) as f32 * 0.5) * SPACING,
                    -(layer as f32) * 0.004,
                    0.0,
                    SPACING * 1.01,
                );
                let roughness = 0.18 + 0.68 * row as f32 / (ROWS - 1) as f32;
                let metalness = 0.08 + 0.84 * column as f32 / (COLUMNS - 1) as f32;
                engine.scene.set_material_pbr(node, roughness, metalness);
                engine.scene.set_material_color(
                    node,
                    0.15 + 0.7 * column as f32 / (COLUMNS - 1) as f32,
                    0.2 + 0.65 * row as f32 / (ROWS - 1) as f32,
                    0.25 + 0.6 * ((column + row) % 7) as f32 / 6.0,
                    1.0,
                );
            }
        }
    }
}

fn setup_reactive_transparency(engine: &mut EngineState) {
    let h = 0.9;
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [0.0, 0.0, -1.0],
            [[-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h]],
        ),
        (
            [0.0, 0.0, 1.0],
            [[h, -h, h], [-h, -h, h], [-h, h, h], [h, h, h]],
        ),
        (
            [-1.0, 0.0, 0.0],
            [[-h, -h, h], [-h, -h, -h], [-h, h, -h], [-h, h, h]],
        ),
        (
            [1.0, 0.0, 0.0],
            [[h, -h, -h], [h, -h, h], [h, h, h], [h, h, -h]],
        ),
        (
            [0.0, 1.0, 0.0],
            [[-h, h, -h], [h, h, -h], [h, h, h], [-h, h, h]],
        ),
        (
            [0.0, -1.0, 0.0],
            [[-h, -h, h], [h, -h, h], [h, -h, -h], [-h, -h, -h]],
        ),
    ];
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (normal, positions) in faces {
        let base = vertices.len() as u32;
        for position in positions {
            vertices.push(Vertex3D {
                position,
                normal,
                color: [0.1, 0.8, 1.0, 0.65],
                uv: [0.0, 0.0],
                joints: [0.0; 4],
                weights: [0.0; 4],
                tangent: [0.0; 4],
            });
        }
        indices.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
    }
    let node = engine.scene.create_node();
    engine.scene.update_geometry(node, vertices, indices);
    engine.scene.set_transform(
        node,
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.2, 0.0, 1.0],
        ],
    );
    engine
        .scene
        .set_material_gltf_alpha(node, MaterialAlphaMode::Blend, 0.0, false);
    engine.scene.set_material_color(node, 0.1, 0.8, 1.0, 0.65);
}

const MATERIAL_MESH: u64 = 0x7EF0_0001;

fn setup_material_draws(engine: &mut EngineState) -> Result<u32, String> {
    let vertex = |x: f32, y: f32| Vertex3D {
        position: [x, y, 0.0],
        normal: [0.0, 0.0, 1.0],
        color: [1.0; 4],
        tangent: [1.0, 0.0, 0.0, 1.0],
        ..Default::default()
    };
    let mesh = MeshData {
        material_name: None,
        vertices: vec![
            vertex(-0.04, -0.04),
            vertex(0.04, -0.04),
            vertex(0.04, 0.04),
            vertex(-0.04, 0.04),
        ]
        .into(),
        secondary_tex_coords: None,
        fabric: None,
        indices: vec![0, 1, 2, 0, 2, 3],
        texture_idx: None,
        normal_texture_idx: None,
        metallic_roughness_texture_idx: None,
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: None,
        metallic_factor: 0.0,
        roughness_factor: 1.0,
        emissive_factor: [0.0; 3],
        alpha_mode: MaterialAlphaMode::Opaque,
        alpha_cutoff: 0.0,
        alpha_coverage_mips: false,
        double_sided: true,
        transmission: Default::default(),
        layered_pbr: Default::default(),
        texture_params: Default::default(),
        morph: None,
    };
    if !engine
        .renderer
        .cache_model_if_static(MATERIAL_MESH, &[mesh])
    {
        return Err("the material workload's mesh was not cached".to_owned());
    }
    engine
        .renderer
        .compile_material_with_options(
            r#"
#include "material_abi.wgsl"
@vertex
fn vs_main(in: VertexInput) -> @builtin(position) vec4<f32> {
  return draw.mvp * vec4<f32>(in.position, 1.0);
}
@fragment
fn fs_main() -> TranslucentOut {
  var out: TranslucentOut;
  out.hdr = draw.model_tint;
  return out;
}
"#,
            FragmentProfile::Translucent,
            Bucket::Transparent,
            true,
            false,
        )
        .map_err(|error| format!("the workload's material: {error:?}"))
}

fn draw_material_draws(engine: &mut EngineState, material: u32) {
    draw_retained_visibility_scene(engine);
    for i in 0..600 {
        let position = [
            (i % 30) as f32 * 0.1 - 1.5,
            (i / 30) as f32 * 0.1 - 1.0,
            (i % 7) as f32 * 0.01,
        ];
        engine.renderer.submit_material_draw(
            material,
            MATERIAL_MESH,
            0,
            position,
            1.0,
            [0.2, 0.5, 0.9, 0.5],
        );
    }
}

/// What a workload set up once and draws every frame.
#[derive(Default)]
struct Scene {
    material: u32,
    foliage_crowd: Option<foliage_crowd::FoliageCrowd>,
}

fn render_frame(engine: &mut EngineState, workload: Workload, scene: &mut Scene) -> FrameTiming {
    let frame_start = Instant::now();
    let instructions_start = thread_instructions();
    engine.begin_frame();
    match workload {
        Workload::StaticUltra => draw_static_ultra_scene(engine),
        Workload::VisibilityLowOverdraw | Workload::VisibilityLayeredOverdraw => {
            draw_retained_visibility_scene(engine);
        }
        Workload::MaterialDraws => draw_material_draws(engine, scene.material),
        Workload::FoliageCrowd | Workload::Crowd => {
            if let Some(foliage) = scene.foliage_crowd.as_mut() {
                foliage_crowd::draw(engine, foliage);
            }
        }
    }
    let instructions_drawn = thread_instructions();
    let prepare_ms = frame_start.elapsed().as_secs_f64() * 1000.0;
    let end_start = Instant::now();
    let thread_start = thread_cpu_ns();
    engine.end_frame();
    let end_frame_thread_ns = thread_cpu_ns() - thread_start;
    let instructions_end = thread_instructions();
    FrameTiming {
        draw_instructions: instructions_drawn - instructions_start,
        end_frame_instructions: instructions_end - instructions_drawn,
        end_frame_thread_ns,
        render_submit_ms: frame_start.elapsed().as_secs_f64() * 1000.0,
        prepare_ms,
        end_frame_ms: end_start.elapsed().as_secs_f64() * 1000.0,
    }
}

fn create_engine(config: &Config) -> Result<(EngineState, String), String> {
    if let Some((count, _)) = config.character_tiles {
        // (before the shadow maps exist, as setCharacterShadowCapacity before initWindow)
        if !bloom_shared::character_shadows::store_capacity(count) {
            return Err("the character shadow capacity came too late".to_owned());
        }
    }
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        // BGPU_BACKEND=vulkan|dx12|metal narrows the pick, as in the golden tests.
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::PRIMARY),
        // BGPU_DX12_COMPILER: the Direct3D 12 shader compiler.
        backend_options: gpu::BackendOptions::from_env_or_default(),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .map_err(|error| format!("request_adapter failed: {error}"))?;
    let info = adapter.get_info();
    if info.device_type == gpu::DeviceType::Cpu {
        return Err(format!(
            "refusing performance qualification on CPU adapter {}",
            info.name
        ));
    }
    let negotiated = pollster::block_on(request_device_with_fallback(
        &adapter,
        DeviceRequestOptions {
            // This workload measures the raster steady-state path. Requesting
            // ray query can itself change backend scheduling even while PT is
            // off, so keep the unused feature out of this comparison.
            allow_ray_query: false,
            profile: match config.folded_mobile {
                true => DeviceRequestProfile::FoldedMobile,
                false => DeviceRequestProfile::NativeFull,
            },
        },
    ))
    .map_err(|error| format!("request_device failed: {error}"))?;
    let negotiation_report = negotiated.report.report_json();
    let mut renderer = Renderer::new_headless(
        negotiated.device,
        negotiated.queue,
        config.width,
        config.height,
    );
    renderer.set_device_negotiation_report(negotiation_report);
    renderer.apply_quality_preset(config.quality_preset);
    if let Some(render_scale) = config.render_scale {
        renderer.set_render_scale(render_scale);
    }
    let adapter_snapshot = renderer.quality_adapter_json();
    let mut engine = EngineState::new(renderer);
    setup_retained_visibility_workload(&mut engine, config.workload.retained_layers());
    if let Some((count, range)) = config.character_tiles {
        if !engine.renderer.set_character_shadows(count, range) {
            return Err(format!(
                "{count} character shadow tiles are not available on this device"
            ));
        }
    }
    if config.reactive_transparency {
        setup_reactive_transparency(&mut engine);
    }
    engine.target_fps = 0.0;
    Ok((engine, adapter_snapshot))
}

/// The bytes each measured frame handed to the queue's writes (`gpu::uploaded_bytes`, before and
/// after each frame: `[buffers, textures]`).
fn upload_stats(frames: &[[u64; 2]]) -> UploadStats {
    UploadStats {
        measured_frames: frames.len(),
        buffer_total_bytes: frames.iter().map(|[buffer, _]| buffer).sum(),
        texture_total_bytes: frames.iter().map(|[_, texture]| texture).sum(),
        per_frame: percentiles(
            frames
                .iter()
                .map(|[buffer, texture]| (buffer + texture) as f64),
        ),
    }
}

fn json_escape(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

fn write_report(
    config: &Config,
    adapter_snapshot: &str,
    renderer_paths: &str,
    measurements: &ReportMeasurements,
) -> Result<(), String> {
    let revision = std::env::var("BLOOM_RENDER_PERF_ENGINE_REVISION").unwrap_or_else(|_| {
        std::process::Command::new("git")
            .args(["rev-parse", "HEAD"])
            .output()
            .ok()
            .filter(|output| output.status.success())
            .and_then(|output| String::from_utf8(output.stdout).ok())
            .map(|value| value.trim().to_owned())
            .unwrap_or_else(|| "unknown".to_owned())
    });
    let value = measurements.uploads;
    let upload_json = format!(
        concat!(
            "{{\"measured_frames\":{},",
            "\"buffer_total_bytes\":{},\"texture_total_bytes\":{},",
            "\"total_bytes\":{},\"per_frame_mean_bytes\":{:.3},",
            "\"per_frame_p50_bytes\":{:.3},\"per_frame_p95_bytes\":{:.3},",
            "\"per_frame_p99_bytes\":{:.3},\"per_frame_max_bytes\":{:.3}}}"
        ),
        value.measured_frames,
        value.buffer_total_bytes,
        value.texture_total_bytes,
        value.buffer_total_bytes + value.texture_total_bytes,
        value.per_frame.mean,
        value.per_frame.p50,
        value.per_frame.p95,
        value.per_frame.p99,
        value.per_frame.max,
    );
    let pass_profile_json = measurements.pass_profile.as_deref().unwrap_or("null");
    let report = format!(
        concat!(
            "{{\n  \"schema\":\"bloom-render-perf-v1\",\n",
            "  \"revision\":\"{}\",\n",
            "  \"adapter\":{},\n",
            "  \"renderer_paths\":{},\n",
            "  \"resolution\":[{},{}],\n",
            "  \"quality_preset\":{},\n",
            "  \"workload\":\"{}\",\n",
            "  \"character_tiles\":{},\n",
            "  \"render_scale\":{:.6},\n",
            "  \"reactive_transparency_workload\":{},\n",
            "  \"pass_profile\":{},\n",
            "  \"headless_uncapped\":true,\n",
            "  \"warmup_frames\":{},\n",
            "  \"measured_frames\":{},\n",
            "  \"cpu_render_submit_ms\":{{\"mean\":{:.6},\"p50\":{:.6},",
            "\"p95\":{:.6},\"p99\":{:.6},\"max\":{:.6}}},\n",
            "  \"cpu_prepare_ms\":{{\"mean\":{:.6},\"p50\":{:.6},",
            "\"p95\":{:.6},\"p99\":{:.6},\"max\":{:.6}}},\n",
            "  \"cpu_end_frame_ms\":{{\"mean\":{:.6},\"p50\":{:.6},",
            "\"p95\":{:.6},\"p99\":{:.6},\"max\":{:.6}}},\n",
            "  \"uploads\":{}\n}}\n"
        ),
        json_escape(&revision),
        adapter_snapshot,
        renderer_paths,
        config.width,
        config.height,
        config.quality_preset,
        config.workload.label(),
        config
            .character_tiles
            .map_or("null".to_owned(), |(count, range)| format!(
                "{{\"count\":{count},\"range\":{range}}}"
            )),
        measurements.actual_render_scale,
        config.reactive_transparency,
        pass_profile_json,
        config.warmup_frames,
        config.measured_frames,
        measurements.render_submit.mean,
        measurements.render_submit.p50,
        measurements.render_submit.p95,
        measurements.render_submit.p99,
        measurements.render_submit.max,
        measurements.prepare.mean,
        measurements.prepare.p50,
        measurements.prepare.p95,
        measurements.prepare.p99,
        measurements.prepare.max,
        measurements.end_frame.mean,
        measurements.end_frame.p50,
        measurements.end_frame.p95,
        measurements.end_frame.p99,
        measurements.end_frame.max,
        upload_json,
    );
    // An iPhone app may not write where it starts.
    if config.output.as_os_str() == "-" {
        println!("{report}");
        return Ok(());
    }
    if let Some(parent) = config.output.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("create report directory: {error}"))?;
    }
    std::fs::write(&config.output, report)
        .map_err(|error| format!("write {}: {error}", config.output.display()))
}

fn run() -> Result<(), String> {
    let config = config()?;
    let (mut engine, adapter_snapshot) = create_engine(&config)?;
    let actual_render_scale = engine.renderer.render_scale();
    let mut scene = Scene::default();
    match config.workload {
        Workload::MaterialDraws => scene.material = setup_material_draws(&mut engine)?,
        Workload::FoliageCrowd | Workload::Crowd => {
            let grass = config.workload == Workload::FoliageCrowd;
            let mut crowd = foliage_crowd::setup(&mut engine, grass, config.fog)?;
            crowd.figure_at = config.figure_at;
            crowd.figures = config.figures;
            crowd.sun = config.sun.unwrap_or(crowd.sun);
            if config.figure_proxy {
                foliage_crowd::proxy_figure(&mut engine, &crowd);
            }
            if config.figure_detail > 1 {
                foliage_crowd::detail_figure(&mut engine, &crowd, config.figure_detail);
            }
            if config.wall > 0 {
                foliage_crowd::add_wall(&mut engine, &mut crowd, config.wall)?;
            }
            scene.foliage_crowd = Some(crowd);
        }
        _ => {}
    }
    for _ in 0..config.warmup_frames {
        let _ = render_frame(&mut engine, config.workload, &mut scene);
    }
    if config.profile_passes {
        engine.profiler.set_enabled(true);
    }
    let measurement_start = Instant::now();
    let mut timing_samples = Vec::with_capacity(config.measured_frames as usize);
    let mut memory = memory::Peak::new(&engine.renderer.device.adapter_info().name);
    let mut uploads = Vec::with_capacity(config.measured_frames as usize);
    for _ in 0..config.measured_frames {
        let before = gpu::uploaded_bytes();
        timing_samples.push(render_frame(&mut engine, config.workload, &mut scene));
        let after = gpu::uploaded_bytes();
        uploads.push([after[0] - before[0], after[1] - before[1]]);
        memory.sample();
    }
    if let Some(file) = &config.capture {
        engine.renderer.screenshot_requested = true;
        render_frame(&mut engine, config.workload, &mut scene);
        let (_, _, pixels) = engine
            .renderer
            .screenshot_data
            .take()
            .ok_or_else(|| "no captured frame".to_owned())?;
        std::fs::write(file, pixels).map_err(|error| error.to_string())?;
    }
    let measurement_wall_ms = measurement_start.elapsed().as_secs_f64() * 1000.0;
    if config.character_tiles.is_some() {
        println!(
            "character tiles drawn {}, texels a side {:?}, load [moving, triangles, still, \
             triangles] {:?}, triangles [its figure, others in full, others by proxy] {:?}, seed \
             cells {:?}",
            engine.renderer.character_shadow_tiles_drawn(),
            engine.renderer.character_shadow_tile_sizes(),
            engine.renderer.character_shadow_tile_load(),
            engine.renderer.character_shadow_tile_figures(),
            engine.renderer.character_shadow_seed_cells()
        );
    }
    let _ = engine.renderer.device.poll(gpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    let render_submit = percentiles(timing_samples.iter().map(|sample| sample.render_submit_ms));
    let prepare = percentiles(timing_samples.iter().map(|sample| sample.prepare_ms));
    let end_frame = percentiles(timing_samples.iter().map(|sample| sample.end_frame_ms));
    let instructions = |of: fn(&FrameTiming) -> u64| {
        let mut sorted: Vec<u64> = timing_samples.iter().map(of).collect();
        sorted.sort_unstable();
        (sorted[sorted.len() / 10], sorted[sorted.len() / 2])
    };
    let (draw, end) = (
        instructions(|t| t.draw_instructions),
        instructions(|t| t.end_frame_instructions),
    );
    println!(
        "{THREAD_COUNTER}/frame {} draw p10={} p50={} end_frame p10={} p50={}",
        config.workload.label(),
        draw.0,
        draw.1,
        end.0,
        end.1
    );
    let thread = instructions(|t| t.end_frame_thread_ns);
    println!(
        "thread time/frame {} end_frame p10={:.3} p50={:.3} ms (wall p50={:.3})",
        config.workload.label(),
        thread.0 as f64 / 1e6,
        thread.1 as f64 / 1e6,
        end_frame.p50
    );
    memory.sample();
    println!(
        "peak memory {} {}",
        config.workload.label(),
        memory.report()
    );
    let renderer_paths = engine.renderer.quality_runtime_paths_json();
    let pass_profile = config.profile_passes.then(|| {
        engine.profiler.quality_report_json(
            3,
            config.warmup_frames,
            config.measured_frames,
            1.0 / 60.0,
            config.quality_preset,
            actual_render_scale as f64,
            measurement_wall_ms,
            &adapter_snapshot,
            &renderer_paths,
        )
    });
    drop(engine);
    let uploads = upload_stats(&uploads);
    let measurements = ReportMeasurements {
        actual_render_scale,
        render_submit,
        prepare,
        end_frame,
        uploads,
        pass_profile,
    };
    write_report(&config, &adapter_snapshot, &renderer_paths, &measurements)?;
    println!(
        "bloom-render-perf {}x{} CPU p50={:.3} p95={:.3} p99={:.3} ms{}",
        config.width,
        config.height,
        render_submit.p50,
        render_submit.p95,
        render_submit.p99,
        format!(
            " upload/frame={:.0} bytes",
            measurements.uploads.per_frame.mean
        )
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("bloom-render-perf: {error}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_sun, Workload};

    #[test]
    fn workload_names_are_stable_and_reject_unknown_values() {
        for (name, expected_layers) in [
            ("static-ultra", 0),
            ("visibility-low-overdraw", 1),
            ("visibility-layered-overdraw", 8),
            ("material-draws", 0),
            ("foliage-crowd", 0),
            ("crowd", 0),
        ] {
            let workload = Workload::parse(name).expect("documented workload parses");
            assert_eq!(workload.label(), name);
            assert_eq!(workload.retained_layers(), expected_layers);
        }
        assert!(Workload::parse("visibility").is_err());
    }

    #[test]
    fn a_sun_is_three_numbers_or_an_error() {
        assert_eq!(parse_sun("-0.9,0.25,0.3"), Ok([-0.9, 0.25, 0.3]));
        assert_eq!(parse_sun("1, 2, 3"), Ok([1.0, 2.0, 3.0]));
        for bad in [
            "1,bad,2,3",
            "1,,2,3",
            "1,2,3,",
            "1,2",
            "1,2,3,4",
            "",
            "0,0,0",
            "nan,1,2",
            "1,inf,2",
        ] {
            assert!(parse_sun(bad).is_err(), "{bad}");
        }
    }
}

/// The most memory the process held while it measured: its own (private bytes and working
/// set, as the system counts them) and the GPU's, for this process on its adapter (DXGI).
/// Windows only; elsewhere nothing is reported.
mod memory {
    pub struct Peak {
        #[cfg(windows)]
        adapter: Option<windows::Win32::Graphics::Dxgi::IDXGIAdapter3>,
        gpu: u64,
    }

    impl Peak {
        #[allow(unused_variables)]
        pub fn new(adapter: &str) -> Self {
            #[cfg(windows)]
            {
                use windows::Win32::Graphics::Dxgi::*;
                let found = (|| {
                    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.ok()?;
                    (0..)
                        .map_while(|i| unsafe { factory.EnumAdapters1(i) }.ok())
                        .find_map(|a| {
                            let desc = unsafe { a.GetDesc1() }.ok()?;
                            let end = desc.Description.iter().position(|c| *c == 0).unwrap_or(128);
                            let name = String::from_utf16_lossy(&desc.Description[..end]);
                            (name == adapter).then(|| windows::core::Interface::cast(&a).ok())?
                        })
                })();
                Self {
                    adapter: found,
                    gpu: 0,
                }
            }
            #[cfg(not(windows))]
            Self { gpu: 0 }
        }

        /// After a frame: the GPU memory now.
        pub fn sample(&mut self) {
            #[cfg(windows)]
            if let Some(adapter) = &self.adapter {
                use windows::Win32::Graphics::Dxgi::*;
                let mut used = 0;
                for group in [
                    DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
                    DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
                ] {
                    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
                    if unsafe { adapter.QueryVideoMemoryInfo(0, group, &mut info) }.is_ok() {
                        used += info.CurrentUsage;
                    }
                }
                self.gpu = self.gpu.max(used);
            }
        }

        pub fn report(&self) -> String {
            #[cfg(windows)]
            {
                use windows::Win32::System::ProcessStatus::*;
                use windows::Win32::System::Threading::GetCurrentProcess;
                let mut counters = PROCESS_MEMORY_COUNTERS::default();
                let size = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
                let _ = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) };
                let mb = |bytes: u64| bytes as f64 / (1 << 20) as f64;
                format!(
                    "process private={:.1} MiB (now {:.1}) working set={:.1} MiB; gpu (this process, DXGI)={:.1} MiB",
                    mb(counters.PeakPagefileUsage as u64),
                    mb(counters.PagefileUsage as u64),
                    mb(counters.PeakWorkingSetSize as u64),
                    mb(self.gpu),
                )
            }
            #[cfg(not(windows))]
            "not measured on this system".into()
        }
    }
}
