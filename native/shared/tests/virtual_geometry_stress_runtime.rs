//! Environment-gated 10M-source-triangle virtual-geometry stress gate.
//!
//! Run with:
//! BLOOM_VIRTUAL_STRESS_SCENE=/path/stress-10m.gltf \
//! BLOOM_VIRTUAL_STRESS_ARCHIVE=/path/stress-10m.bgeo \
//! BLOOM_VIRTUAL_STRESS_BACKEND=metal \
//! cargo test --release --test virtual_geometry_stress_runtime \
//!   --features models3d -- --nocapture

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::renderer::{Renderer, IDENTITY_MAT4};
use bloom_shared::virtual_geometry::{
    GpuVirtualGeometryConfig, GpuVirtualTraversalConfig, VirtualGeometryAsset,
    VirtualGeometryAssetProfile, VirtualGeometryStoreConfig, VirtualGeometryStoreLoader,
    VirtualGeometryStoreRequest,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;
const MINIMUM_SOURCE_TRIANGLES: u64 = 10_000_000;
const POOL_BYTES: u64 = 64 * 1024 * 1024;
const CAMERA_CENTER: [f32; 3] = [61.25, 0.0, 61.25];
const MAXIMUM_WALL_FRAME_MEAN_MS: f64 = 1000.0 / 60.0;
const MAXIMUM_GPU_FRAME_MEAN_MS: f64 = 8.0;
const MAXIMUM_GPU_FRAME_P95_MS: f64 = 12.0;
const MAXIMUM_SELECTOR_GPU_MEAN_MS: f64 = 3.0;
const MAXIMUM_DRAW_EMISSION_GPU_MEAN_MS: f64 = 0.5;

#[test]
fn virtual_geometry_renders_ten_million_source_triangles_with_fixed_residency() {
    let Some(scene_path) = std::env::var_os("BLOOM_VIRTUAL_STRESS_SCENE").map(PathBuf::from) else {
        eprintln!("skip: BLOOM_VIRTUAL_STRESS_SCENE is not set");
        return;
    };
    let Some(archive_path) = std::env::var_os("BLOOM_VIRTUAL_STRESS_ARCHIVE").map(PathBuf::from)
    else {
        eprintln!("skip: BLOOM_VIRTUAL_STRESS_ARCHIVE is not set");
        return;
    };
    let diagnostics = std::env::var_os("BLOOM_VIRTUAL_STRESS_DIAGNOSTICS")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::temp_dir().join(format!("bloom-virtual-stress-{}", std::process::id()))
        });
    std::fs::create_dir_all(&diagnostics).expect("create virtual stress diagnostics");

    unsafe {
        std::env::set_var("BLOOM_VISIBILITY_BUFFER", "shade");
        std::env::remove_var("BLOOM_GPU_DRIVEN");
        std::env::set_var("BLOOM_SKIP_SKY", "1");
    }
    if stress_character() {
        assert!(bloom_shared::character_shadows::store_capacity(1));
    }
    let (requested_backend, requested_backend_name) = requested_backend();
    let mut engine = bloom_shared::attach::attach_headless_engine(requested_backend, WIDTH, HEIGHT)
        .unwrap_or_else(|error| {
            panic!("virtual stress {requested_backend_name} device setup failed: {error}")
        });
    configure(&mut engine.renderer);
    if stress_character() {
        cache_character(&mut engine.renderer);
    }
    let model_handle = load_model(&mut engine, &scene_path);
    let (asset, load_metrics) = load_stress_asset(&archive_path);
    let archive = asset.archive();
    let source_triangles = archive
        .clusters
        .iter()
        .filter(|cluster| cluster.lod_level == 0)
        .map(|cluster| u64::from(cluster.triangle_count))
        .sum::<u64>();
    assert!(
        source_triangles >= MINIMUM_SOURCE_TRIANGLES,
        "stress archive contains only {source_triangles} source triangles"
    );
    // `BLOOM_VIRTUAL_STRESS_CLASS`: a device class's budgets (pool, cluster
    // records, selection, uploads, page reads, error) in place of the gate's.
    let class = stress_class();
    let class_configs = class.map(|class| engine.renderer.virtual_geometry_class_configs(class, 0));
    let pool_bytes = class_configs.map_or(POOL_BYTES, |(pool, _, _)| pool.capacity_bytes);
    let io_budget_bytes =
        class_configs.map_or(32 * 1024 * 1024, |(_, _, streaming)| streaming.max_io_bytes);
    assert!(
        archive.coarse_root_page_bytes() <= pool_bytes,
        "coarse roots alone exceed the fixed stress residency budget"
    );

    let max_page_records = u32::try_from(archive.pages.len()).expect("stress page count");
    let max_cluster_records = u32::try_from(archive.clusters.len()).expect("stress cluster count");
    let root_page_count =
        u32::try_from(archive.coarse_root_page_count()).expect("stress root page count");
    let max_clusters_per_group = archive
        .clusters
        .iter()
        .map(|cluster| cluster.parent_count.max(cluster.child_count))
        .max()
        .unwrap_or(1)
        .max(1);
    if let Some((mut pool, traversal, streaming)) = class_configs {
        pool.page_stride_bytes = archive.page_budget_bytes;
        pool.max_meshes = 1;
        pool.max_page_records = max_page_records;
        pool.max_clusters_per_group = pool.max_clusters_per_group.max(max_clusters_per_group);
        assert!(
            max_cluster_records <= pool.max_cluster_records,
            "the class's cluster records do not hold the stress archive"
        );
        engine
            .renderer
            .enable_virtual_geometry_with_streaming(pool, traversal, streaming)
            .expect("enable the class's virtual stress runtime");
    } else {
        engine
            .renderer
            .enable_virtual_geometry(
                GpuVirtualGeometryConfig {
                    capacity_bytes: POOL_BYTES,
                    page_stride_bytes: archive.page_budget_bytes,
                    max_meshes: 1,
                    max_page_records,
                    max_cluster_records,
                    max_clusters_per_group,
                    max_hierarchy_levels: 16,
                    max_upload_bytes_per_frame: 8 * 1024 * 1024,
                    max_upload_pages_per_frame: 128.max(root_page_count),
                    max_evictions_per_frame: 128,
                },
                GpuVirtualTraversalConfig {
                    max_instances: 128,
                    max_selected_clusters: 262_144,
                    max_page_requests: 32_768,
                },
            )
            .expect("enable fixed-budget virtual stress runtime");
    }
    engine
        .renderer
        .set_virtual_geometry_shadows(stress_shadows() == StressShadows::Virtual);
    // `BLOOM_VIRTUAL_STRESS_CUBE_REQUESTS=1`: the lamp's cube asks for pages too.
    if std::env::var_os("BLOOM_VIRTUAL_STRESS_CUBE_REQUESTS").is_some() {
        engine
            .renderer
            .set_virtual_geometry_shadow_requests(true, true);
    }
    // `BLOOM_VIRTUAL_STRESS_SHADOW_ERROR`: the shadow views' error in texels.
    if let Some(texels) = std::env::var("BLOOM_VIRTUAL_STRESS_SHADOW_ERROR")
        .ok()
        .and_then(|value| value.parse::<f32>().ok())
    {
        engine.renderer.set_virtual_geometry_shadow_error(texels);
    }

    let queue = engine.renderer.queue.clone();
    let virtual_mesh = engine
        .renderer
        .virtual_geometry_pool_mut()
        .expect("virtual stress pool enabled")
        .register_mesh(&queue, Arc::clone(&asset))
        .expect("register 10M virtual stress archive");
    let (route, instances) = {
        let model = engine
            .models
            .get(model_handle)
            .expect("loaded stress model");
        let route = model
            .route_virtual_geometry(&asset)
            .expect("route exact virtual stress source closure");
        assert_eq!(route.virtual_placements.len(), 100);
        assert!(route.compatibility_placements.is_empty());
        engine
            .renderer
            .bind_model_virtual_materials(virtual_mesh, model)
            .expect("bind stress material table");
        let all_instances = route
            .virtual_instances(virtual_mesh, 0, IDENTITY_MAT4, IDENTITY_MAT4, [1.0; 4])
            .expect("build stress virtual instances");
        let instances = select_stress_instances(&route, &all_instances);
        (route, instances)
    };
    assert!(!instances.is_empty());

    let flight = std::env::var_os("BLOOM_VIRTUAL_STRESS_FLIGHT").is_some();
    if flight {
        // The hierarchy's groups by level: how many, how large.
        let mut groups: std::collections::BTreeMap<u32, (u64, u64, u32)> = Default::default();
        let mut seen = std::collections::BTreeSet::new();
        for cluster in &archive.clusters {
            if cluster.child_count == 0 || !seen.insert((cluster.first_child, cluster.child_count))
            {
                continue;
            }
            let level = archive.clusters[cluster.first_child as usize].lod_level;
            let entry = groups.entry(level).or_default();
            entry.0 += 1;
            entry.1 += u64::from(cluster.child_count);
            entry.2 = entry.2.max(cluster.child_count);
        }
        for (level, (count, clusters, largest)) in groups {
            eprintln!(
                "virtual stress hierarchy: level {level}: {count} groups, {:.1} clusters each, largest {largest}",
                clusters as f64 / count.max(1) as f64
            );
        }
    }
    let warmup_frames = environment_frames("BLOOM_VIRTUAL_STRESS_WARMUP_FRAMES", 180);
    for frame in 0..warmup_frames {
        let (eye, target) = if flight {
            flight_camera(0, 1)
        } else {
            (warmup_camera(frame, warmup_frames), CAMERA_CENTER)
        };
        render_frame(&mut engine, &instances, eye, target, false);
    }

    let measured_frames = environment_frames(
        "BLOOM_VIRTUAL_STRESS_MEASURED_FRAMES",
        if flight { 600 } else { 120 },
    );
    engine.profiler.set_enabled(true);
    let views_before = engine.renderer.virtual_geometry_shadow_views();
    let measurement_start = Instant::now();
    let mut screenshot = None;
    let mut flight_log = FlightLog::default();
    // `BLOOM_VIRTUAL_STRESS_PAGE_MODES=0,1,2`: the virtual shadow pages'
    // selection modes (`Renderer::set_virtual_shadow_page_selection`) in
    // turn, a frame each, and each frame's GPU time to its mode: the modes
    // compared within one run, on a busy machine.
    let page_modes: Vec<u8> = std::env::var("BLOOM_VIRTUAL_STRESS_PAGE_MODES")
        .ok()
        .map(|modes| {
            modes
                .split(',')
                .map(|mode| mode.trim().parse().expect("a page selection mode"))
                .collect()
        })
        .unwrap_or_default();
    let mut page_mode_times: Vec<Vec<f64>> = vec![Vec::new(); page_modes.len()];
    if !page_modes.is_empty() {
        engine.profiler.set_gpu_frame_clock(true);
    }
    for frame in 0..measured_frames {
        let (eye, target) = if flight {
            flight_camera(frame, measured_frames)
        } else {
            (measured_camera(frame, measured_frames), CAMERA_CENTER)
        };
        let mode = (!page_modes.is_empty()).then(|| frame as usize % page_modes.len());
        if let Some(mode) = mode {
            assert!(engine
                .renderer
                .set_virtual_shadow_page_selection(page_modes[mode]));
        }
        screenshot = render_frame(
            &mut engine,
            &instances,
            eye,
            target,
            frame + 1 == measured_frames,
        );
        if let (Some(mode), Some((ms, 0))) = (mode, engine.profiler.gpu_frame_time()) {
            page_mode_times[mode].push(ms);
        }
        if flight && frame % 5 == 4 {
            flight_log.sample(&engine.renderer.renderer_capability_report_json());
        }
    }
    let measurement_wall_ms = measurement_start.elapsed().as_secs_f64() * 1000.0;
    for (mode, times) in page_modes.iter().zip(&mut page_mode_times) {
        times.sort_by(f64::total_cmp);
        let mean = times.iter().sum::<f64>() / times.len().max(1) as f64;
        let median = times.get(times.len() / 2).copied().unwrap_or(0.0);
        eprintln!(
            "virtual stress page mode {mode}: gpu mean {mean:.3} ms, median {median:.3} ms, {} frames",
            times.len()
        );
    }
    let screenshot = screenshot.expect("capture final virtual stress frame");
    if flight {
        flight_log.report_and_check(pool_bytes, io_budget_bytes, class);
    } else {
        assert_rendered_pixels(&screenshot, instances.len());
    }
    image::save_buffer(
        diagnostics.join("stress-frame.png"),
        &screenshot,
        WIDTH,
        HEIGHT,
        image::ColorType::Rgba8,
    )
    .expect("write virtual stress frame");

    let views = engine.renderer.virtual_geometry_shadow_views();
    let views_per_frame =
        |i: usize| (views[i] - views_before[i]) as f64 / f64::from(measured_frames);
    let runtime_report = engine.renderer.renderer_capability_report_json();
    let runtime: serde_json::Value =
        serde_json::from_str(&runtime_report).expect("parse stress runtime report");
    let virtual_runtime = &runtime["runtime_support"]["virtual_geometry"];
    let resident_pages = virtual_runtime["resident_pages"]
        .as_u64()
        .expect("stress resident page telemetry");
    assert_eq!(
        virtual_runtime["pool_capacity_bytes"].as_u64(),
        Some(pool_bytes)
    );
    let page_stride_bytes = virtual_runtime["pool_page_stride_bytes"]
        .as_u64()
        .expect("stress page-stride telemetry");
    let resident_slot_bytes = virtual_runtime["resident_slot_bytes"]
        .as_u64()
        .expect("stress resident-slot telemetry");
    let peak_resident_slot_bytes = virtual_runtime["peak_resident_slot_bytes"]
        .as_u64()
        .expect("stress peak-resident telemetry");
    assert_eq!(page_stride_bytes, u64::from(archive.page_budget_bytes));
    assert_eq!(resident_slot_bytes, resident_pages * page_stride_bytes);
    assert!(
        resident_slot_bytes <= peak_resident_slot_bytes,
        "current residency exceeded the recorded lifetime peak"
    );
    assert!(
        peak_resident_slot_bytes <= pool_bytes,
        "peak physical-page residency exceeded the fixed pool"
    );
    let metadata_gpu_bytes = virtual_runtime["metadata_gpu_bytes"]
        .as_u64()
        .expect("stress metadata allocation telemetry");
    assert_eq!(
        metadata_gpu_bytes,
        [
            "page_table_bytes",
            "mesh_table_bytes",
            "cluster_table_bytes"
        ]
        .into_iter()
        .map(|field| virtual_runtime[field].as_u64().expect(field))
        .sum::<u64>()
    );
    assert_eq!(
        virtual_runtime["total_gpu_bytes"].as_u64(),
        Some(pool_bytes + metadata_gpu_bytes),
        "reported GPU allocation did not match pool plus metadata"
    );
    let readback_capacity = virtual_runtime["streaming_readback_capacity"]
        .as_u64()
        .expect("streaming readback capacity telemetry");
    let readback_bytes = virtual_runtime["streaming_readback_bytes"]
        .as_u64()
        .expect("streaming readback allocation telemetry");
    assert_eq!(readback_capacity, 4_096);
    assert_eq!(
        readback_bytes,
        2 * (std::mem::size_of::<bloom_shared::virtual_geometry::GpuVirtualTraversalCounters>()
            as u64
            + readback_capacity
                * std::mem::size_of::<bloom_shared::virtual_geometry::GpuVirtualPageRequest>()
                    as u64
            + readback_capacity
                * std::mem::size_of::<bloom_shared::virtual_geometry::GpuVirtualPageUse>() as u64),
        "reported readback staging did not match its fixed allocation"
    );
    for counter in [
        "last_selected_overflow",
        "last_request_overflow",
        "last_invalid_records",
        "last_depth_limit_fallbacks",
        "last_missing_current_pages",
    ] {
        assert_eq!(
            virtual_runtime[counter].as_u64(),
            Some(0),
            "virtual stress runtime reported {counter}"
        );
    }
    if load_metrics.file_backed {
        assert!(
            virtual_runtime["streaming_io_requests"]
                .as_u64()
                .is_some_and(|requests| requests > 0),
            "file-backed stress run issued no page reads"
        );
        assert_eq!(
            virtual_runtime["streaming_io_failures"].as_u64(),
            Some(0),
            "file-backed stress run reported page I/O failures"
        );
        let peak_reserved_io_bytes = virtual_runtime["streaming_io_peak_reserved_bytes"]
            .as_u64()
            .expect("streaming peak I/O reservation telemetry");
        assert_eq!(
            virtual_runtime["streaming_io_budget_bytes"].as_u64(),
            Some(io_budget_bytes)
        );
        assert!(
            peak_reserved_io_bytes <= io_budget_bytes,
            "file-backed stress run exceeded its CPU I/O budget"
        );
        assert_eq!(
            virtual_runtime["streaming_peak_staging_bytes"].as_u64(),
            Some(readback_bytes + peak_reserved_io_bytes),
            "reported staging peak did not include readback plus CPU I/O reservation"
        );
    }

    let adapter = engine.renderer.quality_adapter_json();
    let paths = engine.renderer.quality_runtime_paths_json();
    let profile_report = engine.profiler.quality_report_json(
        3,
        warmup_frames,
        measured_frames,
        1.0 / 60.0,
        4,
        1.0,
        measurement_wall_ms,
        &adapter,
        &paths,
    );
    let profile: serde_json::Value =
        serde_json::from_str(&profile_report).expect("parse virtual stress profile");
    assert_eq!(
        profile["adapter"]["backend"].as_str(),
        Some(requested_backend_name),
        "virtual stress selected a different backend than requested"
    );
    assert_eq!(profile["uncapped"].as_bool(), Some(true));
    assert_eq!(profile["gpu_timestamps_available"].as_bool(), Some(true));
    let pass_gpu_mean = |label: &str| {
        let pass = profile["passes"]
            .as_array()
            .and_then(|passes| passes.iter().find(|pass| pass["label"] == label))
            .unwrap_or_else(|| panic!("missing {label} stress timing"));
        pass["gpu_mean_ms"]
            .as_f64()
            .filter(|value| *value > 0.0)
            .unwrap_or_else(|| panic!("{label} has no positive GPU timing"))
    };
    // (with BLOOM_VG_LEVEL_TIMING the selection is timed dispatch by dispatch instead)
    let selector_gpu_mean_ms = if std::env::var_os("BLOOM_VG_LEVEL_TIMING").is_some() {
        0.0
    } else {
        pass_gpu_mean("virtual_geometry_hierarchy_selection")
    };
    let draw_emission_gpu_mean_ms = pass_gpu_mean("virtual_geometry_draw_emission");
    let gpu_frame_mean_ms = profile["gpu_frame_mean_ms"]
        .as_f64()
        .expect("stress GPU frame mean");
    let gpu_frame_p95_ms = profile["gpu_frame_p95_ms"]
        .as_f64()
        .expect("stress GPU frame p95");
    let wall_frame_mean_ms = measurement_wall_ms / f64::from(measured_frames);
    eprintln!(
        "virtual stress timings: wall {wall_frame_mean_ms:.3} ms, gpu {gpu_frame_mean_ms:.3} ms (p95 {gpu_frame_p95_ms:.3}), selector {selector_gpu_mean_ms:.3} ms, emission {draw_emission_gpu_mean_ms:.3} ms"
    );
    if flight || class.is_some() {
        // A budget qualification, not the timing gate.
        eprintln!(
            "virtual stress class {:?}: gpu {gpu_frame_mean_ms:.3} ms (p95 {gpu_frame_p95_ms:.3}), wall {wall_frame_mean_ms:.3} ms",
            class.map(|class| class.label())
        );
        if std::env::var_os("BLOOM_VIRTUAL_STRESS_PASSES").is_some() {
            if let Some(passes) = profile["passes"].as_array() {
                for pass in passes {
                    let gpu = pass["gpu_mean_ms"].as_f64().unwrap_or(0.0);
                    if gpu > 0.0 {
                        eprintln!(
                            "  pass {:<48} gpu {gpu:.3} ms",
                            pass["label"].as_str().unwrap_or("?")
                        );
                    }
                }
            }
        }
        return;
    }
    let shadows = stress_shadows();
    if shadows != StressShadows::Off {
        // A shadow measurement: report the shadow passes; the gate's
        // thresholds are for the camera alone.
        let optional_mean = |label: &str| {
            profile["passes"]
                .as_array()
                .and_then(|passes| passes.iter().find(|pass| pass["label"] == label))
                .and_then(|pass| pass["gpu_mean_ms"].as_f64())
                .unwrap_or(0.0)
        };
        eprintln!(
            "virtual stress shadows {shadows:?}: gpu {gpu_frame_mean_ms:.3} ms (p95 {gpu_frame_p95_ms:.3}), cascades {:.3} ms, lamp cube {:.3} ms, character tile {:.3} ms ({:.2} views a frame), shadow pages {:.3} ms ({:.2} views a frame), shadow selection {:.3} ms, shadow emission {:.3} ms, page selection {:.3} ms, page emission {:.3} ms, resident pages {}",
            optional_mean("shadow_pass"),
            optional_mean("local_light_shadows"),
            optional_mean("character_shadow_tiles"),
            views_per_frame(0),
            optional_mean("virtual_shadow_pages"),
            views_per_frame(1),
            optional_mean("virtual_geometry_shadow_selection"),
            optional_mean("virtual_geometry_shadow_emission"),
            // (the pages' shared selections: a level's pages, a cube's faces)
            optional_mean("virtual_geometry_shadow_page_selection"),
            optional_mean("virtual_geometry_shadow_page_emission"),
            resident_pages,
        );
        // With the virtual shadow pages (`BLOOM_VSM=1`): their state.
        let pages = &runtime["runtime_support"]["virtual_shadows"];
        if !pages.is_null() {
            eprintln!(
                "virtual stress shadow pages: {pages}; cache redraws {:?}",
                engine.renderer.shadow_cache_redraws(),
            );
        }
        // Every timed pass, for finding where shadow time goes.
        if std::env::var_os("BLOOM_VIRTUAL_STRESS_PASSES").is_some() {
            if let Some(passes) = profile["passes"].as_array() {
                for pass in passes {
                    eprintln!(
                        "  pass {:<48} gpu {:.3} ms",
                        pass["label"].as_str().unwrap_or("?"),
                        pass["gpu_mean_ms"].as_f64().unwrap_or(0.0)
                    );
                }
            }
        }
        return;
    }
    assert!(wall_frame_mean_ms <= MAXIMUM_WALL_FRAME_MEAN_MS);
    assert!(gpu_frame_mean_ms <= MAXIMUM_GPU_FRAME_MEAN_MS);
    assert!(gpu_frame_p95_ms <= MAXIMUM_GPU_FRAME_P95_MS);
    assert!(selector_gpu_mean_ms <= MAXIMUM_SELECTOR_GPU_MEAN_MS);
    assert!(draw_emission_gpu_mean_ms <= MAXIMUM_DRAW_EMISSION_GPU_MEAN_MS);

    std::fs::write(diagnostics.join("runtime-report.json"), runtime_report)
        .expect("write virtual stress runtime report");
    std::fs::write(diagnostics.join("profile-report.json"), &profile_report)
        .expect("write virtual stress profile report");
    std::fs::write(
        diagnostics.join("summary.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "schema": "bloom-virtual-geometry-stress-result-v1",
            "requested_backend": requested_backend_name,
            "source_triangles": source_triangles,
            "available_placements": route.virtual_placements.len(),
            "placements": instances.len(),
            "archive_clusters": archive.clusters.len(),
            "archive_pages": archive.pages.len(),
            "pool_capacity_bytes": POOL_BYTES,
            "resident_pages": resident_pages,
            "file_backed": load_metrics.file_backed,
            "store_load_ms": load_metrics.load_ms,
            "maximum_poll_ms": load_metrics.maximum_poll_ms,
            "measurement_wall_ms": measurement_wall_ms,
            "measured_frames": measured_frames,
            "thresholds": {
                "maximum_wall_frame_mean_ms": MAXIMUM_WALL_FRAME_MEAN_MS,
                "maximum_gpu_frame_mean_ms": MAXIMUM_GPU_FRAME_MEAN_MS,
                "maximum_gpu_frame_p95_ms": MAXIMUM_GPU_FRAME_P95_MS,
                "maximum_selector_gpu_mean_ms": MAXIMUM_SELECTOR_GPU_MEAN_MS,
                "maximum_draw_emission_gpu_mean_ms": MAXIMUM_DRAW_EMISSION_GPU_MEAN_MS,
            },
            "runtime": virtual_runtime,
            "profile": profile,
        }))
        .expect("serialize virtual stress summary"),
    )
    .expect("write virtual stress summary");
    eprintln!(
        "virtual-geometry-stress source_triangles={source_triangles} placements={} resident_pages={resident_pages} wall_ms={measurement_wall_ms:.3} diagnostics={}",
        instances.len(),
        diagnostics.display()
    );
}

fn select_stress_instances(
    route: &bloom_shared::models::ModelVirtualGeometryRoute,
    all_instances: &[bloom_shared::virtual_geometry::GpuVirtualInstance],
) -> Vec<bloom_shared::virtual_geometry::GpuVirtualInstance> {
    assert_eq!(route.virtual_placements.len(), all_instances.len());
    let requested = std::env::var("BLOOM_VIRTUAL_STRESS_INSTANCE_LIMIT")
        .ok()
        .map(|value| {
            value
                .parse::<usize>()
                .unwrap_or_else(|_| panic!("invalid virtual stress instance limit {value:?}"))
        })
        .unwrap_or(all_instances.len());
    assert!(
        (1..=all_instances.len()).contains(&requested),
        "virtual stress instance limit {requested} is outside 1..={}",
        all_instances.len()
    );
    if requested == all_instances.len() {
        return all_instances.to_vec();
    }

    // Select placements nearest the fixed camera target. This keeps reduced
    // scaling points visible while preserving the same 10M-triangle archive,
    // root table, GPU pool allocation, and camera path as the full run.
    let mut order = route
        .virtual_placements
        .iter()
        .enumerate()
        .map(|(index, placement)| {
            let center_x = placement.model_transform[3][0] + 5.0;
            let center_z = placement.model_transform[3][2] + 5.0;
            let distance_squared =
                (center_x - CAMERA_CENTER[0]).powi(2) + (center_z - CAMERA_CENTER[2]).powi(2);
            (distance_squared, placement.source_mesh_index, index)
        })
        .collect::<Vec<_>>();
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    order
        .into_iter()
        .take(requested)
        .map(|(_, _, index)| all_instances[index])
        .collect()
}

fn requested_backend() -> (gpu::Backends, &'static str) {
    match std::env::var("BLOOM_VIRTUAL_STRESS_BACKEND")
        .unwrap_or_else(|_| default_backend_name().to_string())
        .to_ascii_lowercase()
        .as_str()
    {
        "metal" => (gpu::Backends::METAL, "metal"),
        "vulkan" => (gpu::Backends::VULKAN, "vulkan"),
        "dx12" | "d3d12" => (gpu::Backends::DX12, "dx12"),
        backend => panic!(
            "unsupported BLOOM_VIRTUAL_STRESS_BACKEND {backend:?}; expected metal, vulkan, or dx12"
        ),
    }
}

#[cfg(target_os = "macos")]
fn default_backend_name() -> &'static str {
    "metal"
}

#[cfg(target_os = "linux")]
fn default_backend_name() -> &'static str {
    "vulkan"
}

#[cfg(target_os = "windows")]
fn default_backend_name() -> &'static str {
    "dx12"
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
fn default_backend_name() -> &'static str {
    panic!("virtual geometry stress has no default backend on this operating system")
}

#[derive(Clone, Copy, Debug, Default)]
struct StressLoadMetrics {
    file_backed: bool,
    load_ms: f64,
    maximum_poll_ms: f64,
}

fn load_stress_asset(archive_path: &Path) -> (Arc<VirtualGeometryAsset>, StressLoadMetrics) {
    let Some(store) = std::env::var_os("BLOOM_VIRTUAL_STRESS_STORE").map(PathBuf::from) else {
        let archive_bytes = std::fs::read(archive_path).expect("read virtual stress archive");
        return (
            Arc::new(
                VirtualGeometryAsset::from_bytes(archive_bytes)
                    .expect("validate 10M virtual stress archive"),
            ),
            StressLoadMetrics::default(),
        );
    };
    let logical_id = std::env::var("BLOOM_VIRTUAL_STRESS_LOGICAL_ID")
        .unwrap_or_else(|_| "stress/10m".to_string());
    let platform =
        std::env::var("BLOOM_VIRTUAL_STRESS_PLATFORM").unwrap_or_else(|_| "macos".to_string());
    let quality =
        std::env::var("BLOOM_VIRTUAL_STRESS_QUALITY").unwrap_or_else(|_| "high".to_string());
    let profile = VirtualGeometryAssetProfile::new(&platform, &quality)
        .expect("valid virtual stress profile");
    let mut loader = VirtualGeometryStoreLoader::new(
        store,
        VirtualGeometryStoreConfig {
            max_pending_requests: 1,
            ..VirtualGeometryStoreConfig::default()
        },
    )
    .expect("start virtual stress store loader");
    let start = Instant::now();
    let request_start = Instant::now();
    let ticket = loader
        .request(VirtualGeometryStoreRequest::new(logical_id, profile))
        .expect("queue virtual stress store request");
    let mut maximum_poll_ms = request_start.elapsed().as_secs_f64() * 1000.0;
    let asset = loop {
        let poll_start = Instant::now();
        let result = loader.poll(ticket);
        maximum_poll_ms = maximum_poll_ms.max(poll_start.elapsed().as_secs_f64() * 1000.0);
        if let Some(result) = result {
            break result.expect("resolve virtual stress store asset").asset;
        }
        std::thread::yield_now();
    };
    assert!(asset.is_file_backed());
    assert!(
        maximum_poll_ms <= 50.0,
        "non-blocking store request/poll took {maximum_poll_ms:.3} ms"
    );
    (
        asset,
        StressLoadMetrics {
            file_backed: true,
            load_ms: start.elapsed().as_secs_f64() * 1000.0,
            maximum_poll_ms,
        },
    )
}

fn environment_frames(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .unwrap_or(default)
        .max(1)
}

fn load_model(engine: &mut EngineState, scene_path: &Path) -> f64 {
    let model_bytes = std::fs::read(scene_path).expect("read virtual stress glTF");
    let handle = engine.models.load_model_with_textures_from_source_path(
        &model_bytes,
        scene_path,
        &mut engine.renderer,
    );
    assert!(handle > 0.0, "load virtual stress glTF");
    assert_eq!(
        engine
            .models
            .get(handle)
            .expect("stress model")
            .meshes
            .len(),
        100
    );
    handle
}

fn configure(renderer: &mut Renderer) {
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
    renderer.set_shadows_enabled(stress_shadows() != StressShadows::Off);
    if stress_shadows() != StressShadows::Off {
        // One shadowed lamp that moves a little every frame: a moving light
        // redraws its whole cube each frame, so the cube's cost is measured
        // every frame rather than once.
        renderer.set_local_light_shadows(1, 512);
        renderer.light_config(3, if stress_lamp_still() { 0.0 } else { 1.0 });
    }
}

/// The shadow measurement's lamp: over the middle of the field, its reach
/// on the ground the camera looks at.
const STRESS_LAMP: [f32; 3] = [CAMERA_CENTER[0], 12.0, CAMERA_CENTER[2]];
const STRESS_LAMP_RANGE: f32 = 40.0;
static STRESS_FRAME: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// `BLOOM_VIRTUAL_STRESS_CHARACTER=1`: a skinned figure stands in the middle
/// of the field with a character shadow tile (`character_shadows`), drawn
/// every frame: with virtual shadows, the field's clusters near it are
/// selected and drawn into the tile each frame.
fn stress_character() -> bool {
    std::env::var("BLOOM_VIRTUAL_STRESS_CHARACTER").is_ok_and(|value| value == "1")
}

const STRESS_CHARACTER: u64 = 0x5EED_C4A2;
const STRESS_CHARACTER_POSE: u64 = 0x5EED_0001;

/// The figure: a skinned box 0.5 x 1.8 x 0.3 m standing on its base, and its
/// tile in use for figures up to 1 km from the camera.
fn cache_character(renderer: &mut Renderer) {
    use bloom_shared::models::{MaterialAlphaMode, MeshData};
    use bloom_shared::renderer::Vertex3D;
    let (lo, hi) = ([-0.25f32, 0.0, -0.15], [0.25f32, 1.8, 0.15]);
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    for (axis, sign) in [
        (0, -1.0f32),
        (0, 1.0),
        (1, -1.0),
        (1, 1.0),
        (2, -1.0),
        (2, 1.0),
    ] {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        let base = vertices.len() as u32;
        let mut normal = [0.0f32; 3];
        normal[axis] = sign;
        for (a, b) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
            let mut p = [0.0f32; 3];
            p[axis] = if sign > 0.0 { hi[axis] } else { lo[axis] };
            p[u] = if a == 0 { lo[u] } else { hi[u] };
            p[v] = if b == 0 { lo[v] } else { hi[v] };
            vertices.push(Vertex3D {
                position: p,
                normal,
                color: [1.0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
                ..Default::default()
            });
        }
        let quad = if sign > 0.0 {
            [0, 1, 2, 0, 2, 3]
        } else {
            [0, 2, 1, 0, 3, 2]
        };
        indices.extend(quad.iter().map(|i| base + i));
    }
    assert!(renderer.cache_model_if_static(
        STRESS_CHARACTER,
        &[MeshData {
            material_name: None,
            vertices: vertices.into(),
            secondary_tex_coords: None,
            fabric: None,
            indices,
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
            double_sided: false,
            transmission: Default::default(),
            layered_pbr: Default::default(),
            texture_params: Default::default(),
            morph: None,
        }]
    ));
    assert!(
        renderer.set_character_shadows(1, 1000.0),
        "the stress device has character shadow tiles"
    );
}

/// `BLOOM_VIRTUAL_STRESS_LAMP=still`: the lamp holds still, so its cube is
/// drawn once and then kept (the cost after that is the cache's).
fn stress_lamp_still() -> bool {
    std::env::var("BLOOM_VIRTUAL_STRESS_LAMP").is_ok_and(|value| value == "still")
}

/// `BLOOM_VIRTUAL_STRESS_LAMP=0` leaves the lamp out: the sun's cascades alone.
fn stress_lamp() -> bool {
    std::env::var("BLOOM_VIRTUAL_STRESS_LAMP").map_or(true, |value| value != "0")
}

/// `BLOOM_VIRTUAL_STRESS_SHADOWS`: unset or `off`, the gate as qualified
/// (no shadows); `virtual`, sun shadows and one moving shadowed lamp with the
/// virtual instances casting; `empty`, the same with nothing casting. The last two are a
/// pair for measuring what virtual-geometry shadows cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StressShadows {
    Off,
    Virtual,
    Empty,
}

fn stress_shadows() -> StressShadows {
    match std::env::var("BLOOM_VIRTUAL_STRESS_SHADOWS").as_deref() {
        Ok("virtual") => StressShadows::Virtual,
        Ok("empty") => StressShadows::Empty,
        _ => StressShadows::Off,
    }
}

/// `BLOOM_VIRTUAL_STRESS_LOW=1`: the camera 12 m over the field, 30 m from
/// its middle, instead of 95 m up and 92 m back (the shadow pages' finest
/// levels and a character's tile then fall on the field).
fn stress_low_camera() -> bool {
    std::env::var("BLOOM_VIRTUAL_STRESS_LOW").is_ok_and(|value| value == "1")
}

fn orbit_camera(frame: u32, frames: u32, radius: f32) -> [f32; 3] {
    let phase = frame as f32 / frames.max(1) as f32 * std::f32::consts::TAU;
    let (height, back) = if stress_low_camera() {
        (12.0, 30.0)
    } else {
        (95.0, 92.0)
    };
    [
        CAMERA_CENTER[0] + phase.sin() * radius,
        height,
        CAMERA_CENTER[2] + back + phase.cos() * radius,
    ]
}

fn warmup_camera(frame: u32, frames: u32) -> [f32; 3] {
    orbit_camera(frame, frames, 18.0)
}

fn measured_camera(frame: u32, frames: u32) -> [f32; 3] {
    orbit_camera(frame, frames, 3.0)
}

/// One pixel, the renderer's default. `BLOOM_VIRTUAL_STRESS_TARGET_ERROR`
/// overrides it for qualification experiments.
const TARGET_ERROR_PIXELS: f32 = 1.0;

fn stress_target_error_pixels() -> f32 {
    std::env::var("BLOOM_VIRTUAL_STRESS_TARGET_ERROR")
        .ok()
        .and_then(|value| value.parse::<f32>().ok())
        .unwrap_or_else(|| {
            stress_class().map_or(TARGET_ERROR_PIXELS, |class| {
                bloom_shared::device_class::virtual_geometry_budget(class).error_pixels
            })
        })
}

/// `BLOOM_VIRTUAL_STRESS_CLASS`: low, mid, high or desktop.
fn stress_class() -> Option<bloom_shared::device_class::DeviceClass> {
    use bloom_shared::device_class::DeviceClass;
    match std::env::var("BLOOM_VIRTUAL_STRESS_CLASS").ok()?.as_str() {
        "low" => Some(DeviceClass::MobileLow),
        "mid" => Some(DeviceClass::MobileMid),
        "high" => Some(DeviceClass::MobileHigh),
        "desktop" => Some(DeviceClass::Desktop),
        other => panic!("unknown BLOOM_VIRTUAL_STRESS_CLASS {other:?}"),
    }
}

/// `BLOOM_VIRTUAL_STRESS_FLIGHT`: a flight 12 m over the field, corner to
/// corner, looking 30 m ahead and down; the camera sees ground close up the
/// whole way, so detail streams in ahead and is evicted behind.
fn flight_camera(frame: u32, frames: u32) -> ([f32; 3], [f32; 3]) {
    let t = frame as f32 / frames.max(1) as f32;
    let (start, end) = ([4.0, 4.0], [118.0, 118.0]);
    let x = start[0] + (end[0] - start[0]) * t;
    let z = start[1] + (end[1] - start[1]) * t;
    let ahead = std::f32::consts::FRAC_1_SQRT_2 * 30.0;
    ([x, 12.0, z], [x + ahead, 0.0, z + ahead])
}

/// What a flight saw, sampled from the runtime report every few frames.
#[derive(Default)]
struct FlightLog {
    samples: u32,
    peak_resident_slot_bytes: u64,
    max_resident_pages: u64,
    min_resident_pages: u64,
    missing_current_pages: u64,
    selected_overflow: u64,
    request_overflow: u64,
    page_use_overflow: u64,
    invalid_records: u64,
    depth_limit_fallbacks: u64,
    max_fallback_groups: u64,
    peak_reserved_io_bytes: u64,
    io_failures: u64,
    uploaded_pages: u64,
    total_gpu_bytes: u64,
    selected: u64,
    visible_groups: u64,
    refined_groups: u64,
    culled_groups: u64,
}

impl FlightLog {
    fn sample(&mut self, report: &str) {
        let runtime: serde_json::Value = serde_json::from_str(report).expect("runtime report");
        let v = &runtime["runtime_support"]["virtual_geometry"];
        let get = |field: &str| v[field].as_u64().unwrap_or_else(|| panic!("{field}"));
        let resident = get("resident_pages");
        if self.samples == 0 {
            self.min_resident_pages = resident;
        }
        self.samples += 1;
        self.peak_resident_slot_bytes = self
            .peak_resident_slot_bytes
            .max(get("peak_resident_slot_bytes"));
        self.max_resident_pages = self.max_resident_pages.max(resident);
        self.min_resident_pages = self.min_resident_pages.min(resident);
        self.missing_current_pages += get("last_missing_current_pages");
        self.selected_overflow += get("last_selected_overflow");
        self.request_overflow += get("last_request_overflow");
        self.page_use_overflow += get("last_page_use_overflow");
        self.invalid_records += get("last_invalid_records");
        self.depth_limit_fallbacks += get("last_depth_limit_fallbacks");
        self.max_fallback_groups = self.max_fallback_groups.max(get("last_fallback_groups"));
        self.peak_reserved_io_bytes = self
            .peak_reserved_io_bytes
            .max(get("streaming_io_peak_reserved_bytes"));
        self.io_failures = get("streaming_io_failures");
        self.uploaded_pages = get("streaming_uploaded_pages");
        self.total_gpu_bytes = get("total_gpu_bytes");
        self.selected += get("last_selected_count");
        self.visible_groups += get("last_visible_groups");
        self.refined_groups += get("last_refined_groups");
        self.culled_groups += get("last_frustum_culled_groups");
    }

    fn report_and_check(
        &self,
        pool_bytes: u64,
        io_budget_bytes: u64,
        class: Option<bloom_shared::device_class::DeviceClass>,
    ) {
        eprintln!(
            "virtual stress flight ({}, {} samples): pool {} MiB, peak resident {} MiB ({}..{} pages), total GPU {} MiB, peak page reads {} of {} MiB, {} pages uploaded; missing pages {}, overflow selected {} requests {} page uses {}, invalid {}, depth-limit {}, io failures {}, most fallback groups in a frame {}",
            class.map_or("gate budgets", |class| class.label()),
            self.samples,
            pool_bytes / (1024 * 1024),
            self.peak_resident_slot_bytes / (1024 * 1024),
            self.min_resident_pages,
            self.max_resident_pages,
            self.total_gpu_bytes / (1024 * 1024),
            self.peak_reserved_io_bytes / (1024 * 1024),
            io_budget_bytes / (1024 * 1024),
            self.uploaded_pages,
            self.missing_current_pages,
            self.selected_overflow,
            self.request_overflow,
            self.page_use_overflow,
            self.invalid_records,
            self.depth_limit_fallbacks,
            self.io_failures,
            self.max_fallback_groups,
        );
        eprintln!(
            "virtual stress flight selection, a frame on average: {} clusters selected, {} groups visible, {} refined, {} culled",
            self.selected / u64::from(self.samples.max(1)),
            self.visible_groups / u64::from(self.samples.max(1)),
            self.refined_groups / u64::from(self.samples.max(1)),
            self.culled_groups / u64::from(self.samples.max(1)),
        );
        assert!(self.samples > 0);
        assert!(
            self.peak_resident_slot_bytes <= pool_bytes,
            "residency exceeded the pool"
        );
        assert!(
            self.peak_reserved_io_bytes <= io_budget_bytes,
            "page reads exceeded their budget"
        );
        assert_eq!(
            self.missing_current_pages, 0,
            "a selected cluster's page was missing (a hole)"
        );
        assert_eq!(self.selected_overflow, 0, "selection overflowed");
        assert_eq!(self.request_overflow, 0, "page requests overflowed");
        assert_eq!(self.invalid_records, 0, "invalid records");
        assert_eq!(self.io_failures, 0, "page reads failed");
        assert!(
            self.uploaded_pages > 0,
            "nothing streamed during the flight"
        );
    }
}

fn render_frame(
    engine: &mut EngineState,
    instances: &[bloom_shared::virtual_geometry::GpuVirtualInstance],
    camera: [f32; 3],
    target: [f32; 3],
    screenshot: bool,
) -> Option<Vec<u8>> {
    engine.begin_frame();
    engine.renderer.set_clear_color(6.0, 9.0, 14.0, 255.0);
    engine.renderer.begin_mode_3d(
        camera[0], camera[1], camera[2], target[0], target[1], target[2], 0.0, 1.0, 0.0, 55.0, 0.0,
    );
    engine.renderer.set_ambient_light(210.0, 220.0, 255.0, 0.35);
    engine
        .renderer
        .set_directional_light(0.4, 0.8, -0.2, 255.0, 244.0, 220.0, 1.5);
    if stress_shadows() != StressShadows::Off && stress_lamp() {
        let frame = STRESS_FRAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let wobble = if stress_lamp_still() {
            0.0
        } else {
            (frame % 2) as f32 * 0.05
        };
        engine.renderer.add_point_light_with_shadow(
            STRESS_LAMP[0] + wobble,
            STRESS_LAMP[1],
            STRESS_LAMP[2],
            STRESS_LAMP_RANGE,
            1.0,
            0.9,
            0.7,
            200.0,
        );
    }
    // `BLOOM_VIRTUAL_STRESS_GROUND=1`: an ordinary plane under the whole
    // field. The virtual shadow pages render where receivers ask for them;
    // the field's virtual instances are receivers too, so without the plane
    // they follow the field (before they were not, and the pages followed
    // the camera, away from it).
    if std::env::var("BLOOM_VIRTUAL_STRESS_GROUND").is_ok_and(|value| value == "1") {
        engine.renderer.draw_plane(
            f64::from(CAMERA_CENTER[0]),
            -1.0,
            f64::from(CAMERA_CENTER[2]),
            130.0,
            130.0,
            0.4,
            0.4,
            0.4,
            1.0,
        );
    }
    if stress_character() {
        engine.renderer.set_joint_matrices_scaled(
            STRESS_CHARACTER_POSE,
            &[IDENTITY_MAT4],
            1.0,
            CAMERA_CENTER,
            0.0,
            1.0,
        );
        engine.renderer.draw_model_cached_skinned(
            STRESS_CHARACTER,
            CAMERA_CENTER,
            1.0,
            [0.8, 0.7, 0.6, 1.0],
        );
    }
    engine
        .renderer
        .submit_virtual_geometry_current_view(instances, stress_target_error_pixels())
        .expect("submit 10M virtual stress frame");
    engine.renderer.screenshot_requested = screenshot;
    engine.end_frame();
    screenshot.then(|| {
        let (_, _, mut pixels) = engine
            .renderer
            .screenshot_data
            .take()
            .expect("virtual stress screenshot");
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

fn assert_rendered_pixels(pixels: &[u8], instance_count: usize) {
    let bright = pixels
        .chunks_exact(4)
        .filter(|pixel| u16::from(pixel[0]) + u16::from(pixel[1]) + u16::from(pixel[2]) > 120)
        .count();
    let pixels = pixels.len() / 4;
    let minimum_bright = if instance_count == 100 {
        pixels / 20
    } else {
        (pixels / 2_000).max(64)
    };
    assert!(
        bright > minimum_bright,
        "10M virtual stress frame with {instance_count} instances rendered only {bright} bright pixels"
    );
}
