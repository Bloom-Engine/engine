use super::{capture::*, *};

// Use the real forward and depth pipelines. Keep pixel cost small and exclude
// command recording, palette uploads, query resolution and acceleration builds.
#[test]
#[ignore = "GPU timestamps on a quiet device"]
fn cor_timing() {
    let Some(mut r) = renderer(true) else { return };
    let n = std::env::var("BLOOM_COR_INSTANCES")
        .ok()
        .and_then(|x| x.parse::<u32>().ok())
        .unwrap_or(4);
    assert!(n > 0);
    const COUNT: u32 = 100_000;
    let fixture = cylinder(400, 250);
    assert_eq!(fixture.vertices.len(), COUNT as usize);
    let mut samples = [(); 2].map(|_| [(); 3].map(|_| Vec::<f64>::new()));
    for cor in [false, true] {
        cache(&mut r, &fixture, cor);
        stage(&mut r, cor, [IDENTITY_MAT4, rotation(1, 90.)]);
    }
    let rays = [false, true].map(|cor| (0..n).map(|_| ray(&r, cor, COUNT)).collect::<Vec<_>>());
    let views = skin_scattering::main_pass_targets(None)
        .into_iter()
        .map(|target| {
            texture(&r, 128, 128, target.unwrap().format).create_view(&Default::default())
        })
        .collect::<Vec<_>>();
    let depth = [DEPTH_FORMAT, gpu::TextureFormat::Depth32Float]
        .map(|format| texture(&r, 128, 128, format).create_view(&Default::default()));
    let queries = r.device.create_query_set(&gpu::QuerySetDescriptor {
        label: None,
        ty: gpu::QueryType::Timestamp,
        count: 6,
    });
    let resolve = buffer(
        &r,
        256,
        gpu::BufferUsages::QUERY_RESOLVE | gpu::BufferUsages::COPY_SRC,
    );
    let staging = buffer(
        &r,
        48,
        gpu::BufferUsages::MAP_READ | gpu::BufferUsages::COPY_DST,
    );
    let ns = r.queue.get_timestamp_period() as f64 / f64::from(n * COUNT);
    for frame in 0..360 {
        let pose = [
            IDENTITY_MAT4,
            rotation(1, 100. + 60. * (frame as f32 * 0.05).sin()),
        ];
        for cor in [false, true] {
            let mode = usize::from(cor);
            stage(&mut r, cor, pose);
            let mut enc = r.device.create_command_encoder(&Default::default());
            for shadow in [false, true] {
                let i = usize::from(shadow);
                let colors = views
                    .iter()
                    .map(|v| {
                        Some(gpu::ColorTarget::new(
                            v,
                            gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                            gpu::StoreOp::Store,
                        ))
                    })
                    .collect::<Vec<_>>();
                let mut pass = enc.begin_render(&gpu::RenderTargets {
                    label: Some("cor_timing"),
                    color: if shadow { &[] } else { &colors },
                    depth: Some(gpu::DepthTarget::new(
                        &depth[i],
                        gpu::LoadOp::Clear(1.),
                        gpu::StoreOp::Store,
                    )),
                    timestamps: Some(gpu::RenderPassTimestampWrites {
                        query_set: &queries,
                        beginning_of_pass_write_index: Some(i as u32 * 2),
                        end_of_pass_write_index: Some(i as u32 * 2 + 1),
                    }),
                });
                let pipeline = if shadow {
                    &r.shadow_map.pipeline_skinned
                } else {
                    r.scene_pipeline.get(VertexLayout::Full96)
                };
                pass.set_pipeline(pipeline.for_skin(cor));
                bind(&r, &mut pass, shadow, cor);
                pass.draw_indexed(0..mesh(&r, cor).index_count, 0, 0..n);
            }
            {
                let mut pass = enc.begin_compute_pass(&gpu::ComputePassDescriptor {
                    label: Some("cor_timing_ray"),
                    timestamp_writes: Some(gpu::ComputePassTimestampWrites {
                        query_set: &queries,
                        beginning_of_pass_write_index: Some(4),
                        end_of_pass_write_index: Some(5),
                    }),
                });
                pass.set_pipeline(&rays[mode][0].pipeline);
                for ray in &rays[mode] {
                    pass.set_bind_group(0, &ray.group, &[]);
                    pass.dispatch_workgroups(COUNT.div_ceil(64), 1, 1);
                }
            }
            enc.resolve_query_set(&queries, 0..6, &resolve, 0);
            enc.copy_buffer_to_buffer(&resolve, 0, &staging, 0, 48);
            r.queue.submit([enc.finish()]);
            let ticks: [u64; 6] = bytemuck::pod_read_unaligned(&read(&r, &staging));
            if frame >= 60 {
                for (i, pair) in ticks.chunks_exact(2).enumerate() {
                    assert!(pair[1] > pair[0], "{ticks:?}");
                    samples[mode][i].push((pair[1] - pair[0]) as f64 * ns);
                }
            }
        }
    }
    for (mode, parts) in ["LBS", "CoR"].into_iter().zip(&mut samples) {
        for (pass, v) in ["raster", "shadow", "ray"].into_iter().zip(parts) {
            v.sort_by(f64::total_cmp);
            let q = |i: usize| (v[i - 1] + v[i]) * 0.5;
            eprintln!("{mode} {pass}, {n} x {COUNT} vertices, median {:.3} ns/vertex, middle half [{:.3}, {:.3}]",q(150),q(75),q(225));
        }
    }
}
