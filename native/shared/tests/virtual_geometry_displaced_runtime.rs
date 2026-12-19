//! Environment-gated picture test for cooker displacement (#821 step 1).
//!
//! The test writes a flat 4 m plane whose material names a ridged height map
//! (`extras.BLOOM_displacement`), cooks it twice with the given `bloom-cook`
//! (once plain, once with `--displace`), and renders both through virtual
//! geometry. The plain plane is evenly lit; the displaced one must show its
//! ridges as light and shade. Both frames are written beside the scene.
//!
//! Run with:
//! BLOOM_DISPLACE_COOK=/path/to/bloom-cook \
//! cargo test --release --test virtual_geometry_displaced_runtime \
//!   --features models3d -- --nocapture
//!
//! `BLOOM_DISPLACE_OUT` keeps the scene, archives and frames in a directory of
//! your choice; `BLOOM_DISPLACE_BACKEND` is metal, vulkan or dx12.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::renderer::IDENTITY_MAT4;
use bloom_shared::virtual_geometry::{
    GpuVirtualGeometryConfig, GpuVirtualInstance, GpuVirtualTraversalConfig, VirtualGeometryAsset,
};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;
const POOL_BYTES: u64 = 64 * 1024 * 1024;
const RIDGES: f32 = 6.0;
const RELIEF_M: f32 = 0.2;
const EDGE_M: &str = "0.02";

#[test]
fn a_displaced_plane_renders_its_relief_through_virtual_geometry() {
    let Some(cook) = std::env::var_os("BLOOM_DISPLACE_COOK").map(PathBuf::from) else {
        eprintln!("skip: BLOOM_DISPLACE_COOK is not set");
        return;
    };
    let out = std::env::var_os("BLOOM_DISPLACE_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::temp_dir().join(format!("bloom-displace-runtime-{}", std::process::id()))
        });
    std::fs::create_dir_all(&out).expect("create output directory");
    let scene = write_scene(&out);
    let flat_archive = out.join("flat.bgeo");
    let displaced_archive = out.join("displaced.bgeo");
    run_cook(&cook, &scene, &flat_archive, &[]);
    run_cook(&cook, &scene, &displaced_archive, &["--displace", EDGE_M]);

    unsafe {
        std::env::set_var("BLOOM_VISIBILITY_BUFFER", "shade");
        std::env::remove_var("BLOOM_GPU_DRIVEN");
        std::env::set_var("BLOOM_SKIP_SKY", "1");
    }
    let (backend, backend_name) = requested_backend();
    let mut engine = bloom_shared::attach::attach_headless_engine(backend, WIDTH, HEIGHT)
        .unwrap_or_else(|error| panic!("{backend_name} device setup failed: {error}"));
    configure(&mut engine);
    let bytes = std::fs::read(&scene).expect("read scene");
    let model = engine.models.load_model_with_textures_from_source_path(
        &bytes,
        &scene,
        &mut engine.renderer,
    );
    assert!(model > 0.0, "load the plane");

    let assets = [&flat_archive, &displaced_archive].map(|path| {
        Arc::new(
            VirtualGeometryAsset::from_bytes(std::fs::read(path).expect("read archive"))
                .expect("validate archive"),
        )
    });
    let largest = |f: &dyn Fn(&VirtualGeometryAsset) -> u32| {
        assets
            .iter()
            .map(|asset| f(asset))
            .max()
            .unwrap_or(1)
            .max(1)
    };
    let page_budget = assets[0].archive().page_budget_bytes;
    assert_eq!(page_budget, assets[1].archive().page_budget_bytes);
    engine
        .renderer
        .enable_virtual_geometry(
            GpuVirtualGeometryConfig {
                capacity_bytes: POOL_BYTES,
                page_stride_bytes: page_budget,
                max_meshes: 2,
                max_page_records: largest(&|a| a.archive().pages.len() as u32) * 2,
                max_cluster_records: largest(&|a| a.archive().clusters.len() as u32) * 2,
                max_clusters_per_group: largest(&|a| {
                    a.archive()
                        .clusters
                        .iter()
                        .map(|c| c.parent_count.max(c.child_count))
                        .max()
                        .unwrap_or(1)
                }),
                max_hierarchy_levels: 16,
                max_upload_bytes_per_frame: 16 * 1024 * 1024,
                max_upload_pages_per_frame: 512,
                max_evictions_per_frame: 128,
            },
            GpuVirtualTraversalConfig {
                max_instances: 8,
                max_selected_clusters: 262_144,
                max_page_requests: 32_768,
            },
        )
        .expect("enable virtual geometry");

    let mut frames = Vec::new();
    for (name, asset) in ["flat", "displaced"].into_iter().zip(&assets) {
        let instances = instances_for(&mut engine, model, asset);
        let mut pixels = None;
        for frame in 0..30 {
            pixels = render(&mut engine, &instances, frame == 29);
        }
        let pixels = pixels.expect("capture");
        image::save_buffer(
            out.join(format!("{name}.png")),
            &pixels,
            WIDTH,
            HEIGHT,
            image::ColorType::Rgba8,
        )
        .expect("write frame");
        frames.push(pixels);
    }

    let (flat_covered, flat_spread) = plane_shading(&frames[0]);
    let (relief_covered, relief_spread) = plane_shading(&frames[1]);
    eprintln!(
        "flat: {flat_covered} plane pixels, luminance spread {flat_spread:.2}; \
         displaced: {relief_covered} plane pixels, spread {relief_spread:.2}; frames in {}",
        out.display()
    );
    let pixels = (WIDTH * HEIGHT) as usize;
    assert!(flat_covered > pixels / 5, "the flat plane is drawn");
    assert!(relief_covered > pixels / 5, "the displaced plane is drawn");
    assert!(
        relief_spread > 4.0 * flat_spread.max(1.0),
        "the ridges do not show: spread {relief_spread:.2} against {flat_spread:.2} flat"
    );
}

/// A 4 m plane in XZ facing +Y, with one material whose height map holds
/// `RIDGES` sine ridges across U.
fn write_scene(out: &Path) -> PathBuf {
    let size = 512u32;
    let height = image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::from_fn(size, 4, |x, _| {
        let u = (x as f32 + 0.5) / size as f32;
        let h = 0.5 + 0.5 * (std::f32::consts::TAU * RIDGES * u).sin();
        image::Luma([(h * 65535.0).round() as u16])
    });
    height
        .save(out.join("ridges.png"))
        .expect("write height map");
    let positions: [[f32; 3]; 4] = [
        [-2.0, 0.0, 2.0],
        [2.0, 0.0, 2.0],
        [2.0, 0.0, -2.0],
        [-2.0, 0.0, -2.0],
    ];
    let normals = [[0.0f32, 1.0, 0.0]; 4];
    let uvs: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mut binary = Vec::new();
    for value in positions.iter().flatten().chain(normals.iter().flatten()) {
        binary.extend_from_slice(&value.to_le_bytes());
    }
    for value in uvs.iter().flatten() {
        binary.extend_from_slice(&value.to_le_bytes());
    }
    for index in [0u16, 1, 2, 0, 2, 3] {
        binary.extend_from_slice(&index.to_le_bytes());
    }
    std::fs::write(out.join("plane.bin"), &binary).expect("write buffer");
    let document = serde_json::json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "uri": "plane.bin", "byteLength": binary.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 48 },
            { "buffer": 0, "byteOffset": 48, "byteLength": 48 },
            { "buffer": 0, "byteOffset": 96, "byteLength": 32 },
            { "buffer": 0, "byteOffset": 128, "byteLength": 12 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
              "min": [-2, 0, -2], "max": [2, 0, 2] },
            { "bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2" },
            { "bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR" }
        ],
        "images": [{ "uri": "ridges.png" }],
        "textures": [{ "source": 0 }],
        "materials": [{
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.8, 0.8, 0.8, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.9
            },
            "extras": { "BLOOM_displacement": {
                "heightTexture": { "index": 0 }, "scale": RELIEF_M, "midpoint": 0.5
            }}
        }],
        "meshes": [{ "primitives": [{
            "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 },
            "indices": 3, "material": 0
        }]}],
        "nodes": [{ "mesh": 0 }],
        "scenes": [{ "nodes": [0] }],
        "scene": 0
    });
    let path = out.join("plane.gltf");
    std::fs::write(&path, document.to_string()).expect("write scene");
    path
}

fn run_cook(cook: &Path, scene: &Path, archive: &Path, extra: &[&str]) {
    let output = Command::new(cook)
        .arg("geometry")
        .arg(scene)
        .arg(archive)
        .args(["--hierarchy-levels", "8"])
        .args(extra)
        .output()
        .expect("run bloom-cook");
    assert!(
        output.status.success(),
        "bloom-cook failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn instances_for(
    engine: &mut EngineState,
    model: f64,
    asset: &Arc<VirtualGeometryAsset>,
) -> Vec<GpuVirtualInstance> {
    let queue = engine.renderer.queue.clone();
    let mesh = engine
        .renderer
        .virtual_geometry_pool_mut()
        .expect("pool")
        .register_mesh(&queue, Arc::clone(asset))
        .expect("register archive");
    let model = engine.models.get(model).expect("model");
    let route = model
        .route_virtual_geometry(asset)
        .expect("the archive routes against its source model");
    engine
        .renderer
        .bind_model_virtual_materials(mesh, model)
        .expect("bind materials");
    route
        .virtual_instances(mesh, 0, IDENTITY_MAT4, IDENTITY_MAT4, [1.0; 4])
        .expect("instances")
}

fn configure(engine: &mut EngineState) {
    let renderer = &mut engine.renderer;
    renderer.apply_quality_preset(4);
    renderer.set_render_scale(1.0);
    renderer.set_taa_enabled(false);
    renderer.set_ssao_enabled(false);
    renderer.set_ssr_enabled(false);
    renderer.set_ssgi_enabled(false);
    renderer.set_bloom_enabled(false);
    renderer.set_motion_blur_enabled(false);
    renderer.set_sss_enabled(false);
    renderer.set_sharpen_strength(0.0);
    renderer.set_auto_exposure(false);
    renderer.set_manual_exposure(1.0);
    renderer.set_shadows_enabled(false);
}

fn render(
    engine: &mut EngineState,
    instances: &[GpuVirtualInstance],
    screenshot: bool,
) -> Option<Vec<u8>> {
    engine.begin_frame();
    engine.renderer.set_clear_color(0.0, 0.0, 0.0, 255.0);
    engine
        .renderer
        .begin_mode_3d(0.0, 3.0, 3.6, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 55.0, 0.0);
    engine.renderer.set_ambient_light(210.0, 220.0, 255.0, 0.2);
    // Low and across the ridges, so their slopes light differently.
    engine
        .renderer
        .set_directional_light(0.8, 0.5, 0.0, 255.0, 244.0, 220.0, 1.5);
    engine
        .renderer
        .submit_virtual_geometry_current_view(instances, 1.0)
        .expect("submit virtual frame");
    engine.renderer.screenshot_requested = screenshot;
    engine.end_frame();
    screenshot.then(|| {
        let (_, _, mut pixels) = engine.renderer.screenshot_data.take().expect("screenshot");
        if matches!(
            engine.renderer.surface_format(),
            gpu::TextureFormat::Bgra8Unorm | gpu::TextureFormat::Bgra8UnormSrgb
        ) {
            for pixel in pixels.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
        }
        pixels
    })
}

/// How many pixels of the plane are drawn (anything brighter than the black
/// clear), and the standard deviation of luminance over a window well inside
/// the plane, away from its anti-aliased edges.
fn plane_shading(pixels: &[u8]) -> (usize, f64) {
    let luma =
        |p: &[u8]| 0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]);
    let covered = pixels.chunks_exact(4).filter(|p| luma(p) > 4.0).count();
    let mut inside = Vec::new();
    for y in 150..300u32 {
        for x in 240..400u32 {
            let at = ((y * WIDTH + x) * 4) as usize;
            inside.push(luma(&pixels[at..at + 4]));
        }
    }
    let mean = inside.iter().sum::<f64>() / inside.len() as f64;
    let variance = inside.iter().map(|l| (l - mean).powi(2)).sum::<f64>() / inside.len() as f64;
    (covered, variance.sqrt())
}

fn requested_backend() -> (gpu::Backends, &'static str) {
    let default = if cfg!(target_os = "macos") {
        "metal"
    } else if cfg!(target_os = "windows") {
        "dx12"
    } else {
        "vulkan"
    };
    match std::env::var("BLOOM_DISPLACE_BACKEND")
        .unwrap_or_else(|_| default.to_string())
        .to_ascii_lowercase()
        .as_str()
    {
        "metal" => (gpu::Backends::METAL, "metal"),
        "vulkan" => (gpu::Backends::VULKAN, "vulkan"),
        "dx12" | "d3d12" => (gpu::Backends::DX12, "dx12"),
        other => panic!("unsupported BLOOM_DISPLACE_BACKEND {other:?}"),
    }
}
