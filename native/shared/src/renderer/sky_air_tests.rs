//! `sky_air.rs`: the values with everything off are the neutral ones, and each setting reaches the
//! pictures it is for.

use super::*;
use crate::engine::EngineState;
use crate::gpu;
use crate::renderer::volumetric_clouds::VolumetricClouds;

fn engine(w: u32, h: u32) -> Option<EngineState> {
    let instance = gpu::Instance::new(crate::gpu_env::descriptor());
    let adapter = crate::test_device::found(
        "sky air: no adapter",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let (device, queue) = crate::test_device::found(
        "sky air: no device",
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok(),
    )?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, w, h));
    // Drift, noise and sky then depend on the frame count alone.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    Some(eng)
}

#[test]
fn the_far_key_is_the_skys_and_off_it_limits_nothing() {
    let shader = crate::renderer::shaders::TAA_SHADER_WGSL;
    assert!(shader.contains("const TAA_SKY_KEY: f32 = 10000.0;"));
    assert_eq!(taa_far_key(true), 10_000.0);
    // The shader's keys are 1 / max(|w|, 1e-6): at most 1e6.
    assert!(taa_far_key(false) > 1.0e6 && taa_far_key(false).is_finite());
    assert_eq!(taa_far_stored(false), taa_far_key(false));
    assert_eq!(taa_far_stored(true), half::f16::MAX.to_f32());
}

/// The far match limits both sides of each depth test (the full resolve's and the fast one's) and
/// not the key that is stored, which the bokeh reads as the distance.
#[test]
fn the_far_limit_is_the_comparisons_and_not_the_stored_keys() {
    let shader = crate::renderer::shaders::TAA_SHADER_WGSL;
    let count = |text: &str| shader.matches(text).count();
    assert_eq!(
        count("let current_depth_key = min(stored_depth_key, u.options.y);"),
        2
    );
    assert_eq!(count("min(history_provenance.r, u.options.y)"), 1);
    assert_eq!(
        count("min(textureLoad(history_depth_tex, hc, 0).r, u.options.y)"),
        1
    );
    // No other read of the stored key.
    assert_eq!(count("textureLoad(history_depth_tex"), 2);
    assert_eq!(count("history_provenance.r"), 1);
    // What is written: the stored key, in both.
    let written = |key: &str| {
        shader
            .split(key)
            .skip(1)
            .filter(|rest| {
                rest.trim_start_matches(',')
                    .trim_start()
                    .starts_with("pack_temporal")
            })
            .count()
    };
    assert_eq!(written("stored_depth_key"), 2);
    assert_eq!(written("current_depth_key"), 0);
}

/// `source` as naga takes it, on a machine without a graphics card too.
fn validate(name: &str, source: &str) {
    let module = gpu::naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
    gpu::naga::valid::Validator::new(
        gpu::naga::valid::ValidationFlags::all(),
        gpu::naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{name}: {e:?}"));
}

#[test]
fn the_taa_shader_validates() {
    validate("taa", crate::renderer::shaders::TAA_SHADER_WGSL);
}

/// The depth keys TAA stored for a frame over a plain that reaches 90 km, from 300 m up.
fn far_plain_keys(far_match: bool) -> Option<Vec<f32>> {
    let mut eng = engine(256, 256)?;
    let r = &mut eng.renderer;
    r.set_taa_enabled(true);
    r.set_render_scale(1.0);
    r.set_camera_clip_planes(1.0, 100_000.0);
    r.set_taa_far_match(far_match);
    for _ in 0..3 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.begin_mode_3d(0.0, 300.0, 0.0, 0.0, 300.0, -10.0, 0.0, 1.0, 0.0, 30.0, 0.0);
        r.draw_plane(0.0, 0.0, 0.0, 180_000.0, 180_000.0, 60.0, 90.0, 60.0, 255.0);
        r.end_mode_3d();
        eng.end_frame();
    }
    let r = &eng.renderer;
    let mut keys = Vec::new();
    // Both of the pair: which one the last frame wrote does not matter here.
    for (texture, view) in r
        .taa_depth_history_textures
        .iter()
        .zip(&r.taa_depth_history_views)
    {
        keys.extend(read_red(r, view, texture.width(), texture.height()));
    }
    Some(keys)
}

/// The red channel of a texture, read by a compute pass (the depth history is not a copy source).
fn read_red(r: &Renderer, view: &gpu::TextureView, w: u32, h: u32) -> Vec<f32> {
    let size = u64::from(w * h * 4);
    let make = |label: &str, usage: gpu::BufferUsages| {
        r.device.create_buffer(&gpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let values = make(
        "sky_air_test_values",
        gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_SRC,
    );
    let read = make(
        "sky_air_test_read",
        gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
    );
    let module = r.device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("sky_air_test_shader"),
        source: gpu::ShaderSource::Wgsl(READ_RED_WGSL.into()),
    });
    let pipeline = r
        .device
        .create_compute_pipeline(&gpu::ComputePipelineDescriptor {
            label: Some("sky_air_test_pipeline"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
    let group = r.device.create_bind_group(&gpu::BindGroupDescriptor {
        label: Some("sky_air_test_bg"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            gpu::BindGroupEntry {
                binding: 0,
                resource: gpu::BindingResource::TextureView(view),
            },
            gpu::BindGroupEntry {
                binding: 1,
                resource: values.as_entire_binding(),
            },
        ],
    });
    let mut encoder = r.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
    }
    encoder.copy_buffer_to_buffer(&values, 0, &read, 0, size);
    r.queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(gpu::MapMode::Read, |result| result.unwrap());
    let _ = r.device.poll(gpu::PollType::wait_indefinitely());
    let data = read.slice(..).get_mapped_range().to_vec();
    data.chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

const READ_RED_WGSL: &str = "
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> values: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(source);
    if (id.x < size.x && id.y < size.y) {
        values[id.y * size.x + id.x] = textureLoad(source, vec2<i32>(id.xy), 0).r;
    }
}
";

/// A plain beyond 10 km: the far match leaves the stored depth keys the distances they were, for
/// the bokeh, up to the last one the texture holds.
#[test]
fn the_far_match_keeps_the_stored_distances() {
    let (Some(off), Some(on)) = (far_plain_keys(false), far_plain_keys(true)) else {
        return;
    };
    assert_eq!(off.len(), on.len());
    let beyond = off.iter().filter(|k| **k > 10_100.0).count();
    assert!(
        beyond > 100,
        "only {beyond} keys beyond the sky's: no far plain"
    );
    for (i, (a, b)) in off.iter().zip(&on).enumerate() {
        assert_eq!(a.min(65_504.0), *b, "key {i}");
    }
}

#[test]
fn the_haze_shaders_validate() {
    use crate::renderer::shaders::{AERIAL_PERSPECTIVE_SHADER_WGSL, SCENE_COMPOSE_SHADER_WGSL};
    validate("aerial", AERIAL_PERSPECTIVE_SHADER_WGSL);
    validate("compose", SCENE_COMPOSE_SHADER_WGSL);
}

#[test]
fn the_aerial_volume_is_even_to_32_km_unless_it_reaches_far() {
    assert_eq!(aerial_range(false), 32.0);
    assert_eq!(aerial_range(true), -160.0);
    assert_eq!(cloud_air(false, false), [0.0, 32.0, 0.0, 0.0]);
    assert_eq!(cloud_air(true, true), [1.0, -160.0, 0.0, 0.0]);
}

/// A settled picture of a plain that reaches 100 km under a procedural sky, from `eye` metres up,
/// looking level. BGRA, 256 x 256.
fn plain(eng: &mut EngineState, eye: f32) -> Vec<u8> {
    eng.renderer.reset_temporal_history();
    let mut shot = None;
    for f in 0..40 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.begin_mode_3d(0.0, eye, 0.0, 0.0, eye, -10.0, 0.0, 1.0, 0.0, 60.0, 0.0);
        r.set_directional_light(0.4, 0.6, -0.7, 255.0, 245.0, 230.0, 3.0);
        r.set_ambient_light(150.0, 180.0, 230.0, 0.4);
        r.draw_plane(0.0, 0.0, 0.0, 200_000.0, 200_000.0, 40.0, 60.0, 90.0, 255.0);
        r.screenshot_requested = f == 39;
        eng.end_frame();
        shot = eng.renderer.screenshot_data.take().or(shot);
    }
    shot.expect("a picture").2
}

/// An engine for `plain`: no effect that depends on more than the frame itself.
fn plain_engine() -> Option<EngineState> {
    let mut eng = engine(256, 256)?;
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    r.set_ssao_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_shadows_enabled(false);
    r.set_auto_exposure(false);
    r.set_manual_exposure(1.0);
    r.set_camera_clip_planes(1.0, 200_000.0);
    r.set_procedural_sky(true, 1.0, 1.0, 0.1);
    r.set_sun_direction(0.4, 0.6, -0.7, 1.0);
    // The deck stands still: a picture depends on the settings alone.
    r.set_cloud_shadows(0.0, 1500.0, 0.0006, 0.0);
    Some(eng)
}

/// `plain` from a new engine, with `settings` made before its first frame. For every picture with
/// clouds in it: they march one pixel in sixteen a frame, in turn and each time at a new offset,
/// into a history of which a reset forgets the picture but not the turn. So two pictures taken one
/// after the other from the same engine differ in the clouds' own noise, by more than 4 of 255 in
/// about a third of their pixels, with equal settings. Two new engines are at the same turn.
fn plain_anew(eye: f32, settings: impl FnOnce(&mut Renderer)) -> Option<Vec<u8>> {
    let mut eng = plain_engine()?;
    settings(&mut eng.renderer);
    Some(plain(&mut eng, eye))
}

/// How many pixels of `rows` differ by more than `by` of 255 in a channel.
fn changed(a: &[u8], b: &[u8], rows: std::ops::Range<usize>, by: i32) -> usize {
    let px = rows.start * 256 * 4..rows.end * 256 * 4;
    a[px.clone()]
        .chunks_exact(4)
        .zip(b[px].chunks_exact(4))
        .filter(|(a, b)| (0..3).any(|c| (i32::from(a[c]) - i32::from(b[c])).abs() > by))
        .count()
}

/// From 2 km up the plain from 32 km on lies in the rows just under the horizon (row 128): with
/// the far volume its haze changes. What lies nearer than about 5 km keeps its own.
#[test]
fn the_far_volume_changes_the_haze_beyond_32_km() {
    let Some(mut eng) = plain_engine() else {
        return;
    };
    let off = plain(&mut eng, 2000.0);
    eng.renderer.set_aerial_far(true);
    let on = plain(&mut eng, 2000.0);
    eng.renderer.set_aerial_far(false);
    let again = plain(&mut eng, 2000.0);
    let far = changed(&off, &on, 130..140, 1);
    let near = changed(&off, &on, 230..256, 8);
    eprintln!("far volume: {far} of 2560 far pixels changed, {near} of 6656 near ones");
    assert!(far > 256, "only {far} far pixels changed");
    assert_eq!(near, 0, "the haze near the camera changed");
    assert_eq!(changed(&off, &again, 0..256, 2), 0, "off again is not off");
}

/// The haze lies on the clouds with the switch on, not without it, and not without its strength.
#[test]
fn the_haze_lies_on_the_clouds_when_asked() {
    if !Renderer::volumetric_clouds_supported() {
        return;
    }
    let Some(clear) = plain_anew(100.0, |_| {}) else {
        return;
    };
    let with = |haze: f32, on: bool| {
        plain_anew(100.0, |r| {
            r.set_volumetric_clouds(true, 1500.0, 2700.0, 0.7, 0.04);
            r.set_aerial_perspective_strength(haze);
            r.set_cloud_aerial_perspective(on);
        })
        .expect("a device, as before")
    };
    let (bare, bare_again, hazy) = (with(1.0, false), with(1.0, false), with(1.0, true));
    let (still_bare, still) = (with(0.0, false), with(0.0, true));
    let clouds = changed(&clear, &bare, 0..120, 6);
    // What two pictures with equal settings differ by, and what the switch does without haze.
    let floor = changed(&bare, &bare_again, 0..120, 1);
    let without = changed(&still_bare, &still, 0..120, 1);
    let lies = changed(&bare, &hazy, 0..120, 4);
    let counts = format!(
        "haze on the clouds: {lies} pixels of {clouds}; {without} at strength 0, {floor} with \
         equal settings"
    );
    eprintln!("{counts}");
    assert!(clouds > 2000, "only {clouds} pixels of cloud");
    // (A stray pixel may round the other way; the clouds' noise would be thousands.)
    let stray = clouds / 1000;
    assert!(floor <= stray, "not the same state twice. {counts}");
    assert!(without <= stray, "haze without strength. {counts}");
    assert!(lies > clouds / 10, "no haze on the clouds. {counts}");
}

#[test]
fn the_ambient_tint_is_neutral_by_default_and_stays_in_range() {
    let clouds = VolumetricClouds::new();
    assert!(!clouds.aerial);
    assert_eq!(
        ambient_tint(clouds.ambient_tint, clouds.depth_history),
        [1.0, 1.0, 1.0, 0.0]
    );
    assert_eq!(
        ambient_tint([f32::NAN, -1.0, 9.0], true),
        [1.0, 0.0, 4.0, 1.0]
    );
    assert_eq!(
        ambient_tint([f32::INFINITY, 0.5, 4.0], false)[..3],
        [1.0, 0.5, 4.0]
    );
}

/// The clouds' ambient light without its red and green: they turn darker and bluer; the plain
/// under them does not change.
#[test]
fn the_ambient_tint_colours_the_clouds_alone() {
    if !Renderer::volumetric_clouds_supported() {
        return;
    }
    let Some(clear) = plain_anew(100.0, |_| {}) else {
        return;
    };
    let tinted = |r: f32, g: f32, b: f32| {
        plain_anew(100.0, |renderer| {
            renderer.set_volumetric_cloud_reflections(false);
            renderer.set_volumetric_clouds(true, 1500.0, 2700.0, 0.7, 0.04);
            renderer.set_volumetric_cloud_ambient_tint(r, g, b);
        })
        .expect("a device, as before")
    };
    let (white, blue) = (tinted(1.0, 1.0, 1.0), tinted(0.0, 0.0, 1.0));
    let clouds = changed(&clear, &white, 0..120, 6);
    // Red less blue, summed over the sky's rows (the picture is BGRA).
    let warmth = |p: &[u8]| -> i64 {
        p[..120 * 256 * 4]
            .chunks_exact(4)
            .map(|c| i64::from(c[2]) - i64::from(c[0]))
            .sum()
    };
    let cooler = (warmth(&white) - warmth(&blue)) as f64 / clouds.max(1) as f64;
    eprintln!("ambient tint: {cooler:.1} of 255 less red against blue a cloud pixel");
    assert!(clouds > 2000, "only {clouds} pixels of cloud");
    assert!(
        cooler > 2.0,
        "the tint took {cooler:.1} of red against blue"
    );
    assert_eq!(changed(&white, &blue, 140..256, 2), 0, "the plain changed");
}

/// Thin clouds seen from above, the plain behind every pixel: with the history's distance kept,
/// more of their pixels are drawn.
#[test]
fn thin_clouds_before_the_ground_keep_their_pixels() {
    if !Renderer::volumetric_clouds_supported() {
        return;
    }
    let Some(clear) = plain_anew(9000.0, |_| {}) else {
        return;
    };
    let thin = |kept: bool| {
        plain_anew(9000.0, |r| {
            // (else the plain itself changes: it reflects the clouds)
            r.set_volumetric_cloud_reflections(false);
            r.set_volumetric_clouds(true, 1500.0, 2000.0, 0.4, 0.01);
            r.set_volumetric_cloud_depth_history(kept);
        })
        .expect("a device, as before")
    };
    let (off, on) = (thin(false), thin(true));
    // Every row from 145 down looks at the plain through the layer.
    let rows = 145..256;
    let drawn = |p: &[u8]| changed(&clear, p, rows.clone(), 1);
    let (off, on) = (drawn(&off), drawn(&on));
    eprintln!("thin clouds before the ground: {off} pixels drawn, {on} with the distance kept");
    assert!(off > 500, "only {off} pixels of cloud");
    assert!(
        on > off,
        "{on} pixels with the distance kept, {off} without"
    );
}

/// `plain`'s key light, as the clouds get it.
const KEY: ([f32; 4], [f32; 4]) = ([0.4, 0.6, -0.7, 3.0], [1.0, 0.9, 0.8, 0.02]);

fn sun_at(degrees: f32) -> CloudSun {
    let (y, flat) = degrees.to_radians().sin_cos();
    CloudSun::new([flat * 0.6, y, flat * 0.8], [1.0, 0.5, 0.25], 4.0).expect("a sun")
}

#[test]
fn the_key_light_reaches_the_clouds_as_it_did() {
    assert_eq!(VolumetricClouds::new().own_sun, None);
    // Written out as it was before the clouds could have a sun of their own.
    let (light_dir, light_color) = KEY;
    for (up, strength) in [(0.6f32, 1.0f32), (0.6, 0.37), (-0.1, 1.0), (0.6, 0.0)] {
        let dir = [light_dir[0], up, light_dir[2], light_dir[3]];
        let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        let inv_len = 1.0 / len;
        let k = (dir[3] * strength).max(0.0);
        let on = if dir[1] * inv_len > 0.0 && k > 0.0 {
            1.0
        } else {
            0.0
        };
        assert_eq!(
            key_sun(dir, light_color, strength),
            (
                [dir[0] * inv_len, dir[1] * inv_len, dir[2] * inv_len, on],
                [
                    light_color[0] * k,
                    light_color[1] * k,
                    light_color[2] * k,
                    0.0
                ],
            )
        );
    }
    // No direction at all: no light, and no number that is none.
    let (dir, _) = key_sun([0.0, 0.0, 0.0, 3.0], light_color, 1.0);
    assert_eq!(dir, [0.0; 4]);
}

#[test]
fn an_own_sun_equal_to_the_key_light_gives_the_same_numbers() {
    let ([x, y, z, power], color) = KEY;
    let own = CloudSun::new([x, y, z], [color[0], color[1], color[2]], power).expect("a sun");
    for strength in [1.0, 0.37, 2.5, 0.0] {
        assert_eq!(own.light(strength), key_sun(KEY.0, KEY.1, strength));
    }
}

#[test]
fn an_own_sun_that_is_none_is_refused() {
    let white = [1.0; 3];
    assert_eq!(CloudSun::new([0.0; 3], white, 1.0), None);
    assert_eq!(CloudSun::new([f32::NAN, 1.0, 0.0], white, 1.0), None);
    assert_eq!(CloudSun::new([0.0, f32::INFINITY, 0.0], white, 1.0), None);
    let up = [0.0, 2.0, 0.0];
    assert_eq!(CloudSun::new(up, [1.0, f32::INFINITY, 1.0], 1.0), None);
    assert_eq!(CloudSun::new(up, white, f32::NAN), None);
    let dark = CloudSun::new(up, [-1.0, 1.0, 1.0], -3.0).expect("a sun without light");
    assert_eq!(dark.light(1.0), ([0.0, 1.0, 0.0, 0.0], [0.0; 4]));
}

/// The setter's answer (`set_volumetric_cloud_sun` hands it on), and what a refused sun leaves.
#[test]
fn a_refused_sun_is_reported_and_leaves_the_last() {
    let mut clouds = VolumetricClouds::new();
    let (up, white) = ([0.0, 1.0, 0.0], [1.0; 3]);
    assert!(!clouds.take_sun([0.0; 3], white, 1.0));
    assert_eq!(clouds.own_sun, None);
    assert!(clouds.take_sun(up, white, 2.0));
    let taken = CloudSun::new(up, white, 2.0);
    assert!(taken.is_some());
    for (dir, color, intensity) in [
        ([0.0; 3], white, 1.0),
        ([f32::NAN, 1.0, 0.0], white, 1.0),
        (up, [1.0, f32::INFINITY, 1.0], 1.0),
        (up, white, f32::NAN),
    ] {
        assert!(!clouds.take_sun(dir, color, intensity));
        assert_eq!(clouds.own_sun, taken);
    }
    // No light is a sun as well.
    assert!(clouds.take_sun(up, white, 0.0));
    assert_ne!(clouds.own_sun, taken);
}

#[test]
fn a_direction_of_any_length_is_a_sun() {
    let sun = |dir: [f32; 3]| CloudSun::new(dir, [1.0; 3], 1.0).expect("a sun").dir;
    let usual = sun([0.4, 0.6, -0.7]);
    for scale in [
        1.0e-30f32, 1.0e-12, 1.0e-7, 1.0e-3, 1.0, 1.0e14, 1.0e20, 1.0e38,
    ] {
        let dir = sun([0.4 * scale, 0.6 * scale, -0.7 * scale]);
        for (a, b) in dir.iter().zip(usual) {
            assert!((a - b).abs() < 1.0e-6, "at {scale:e}: {dir:?}, {usual:?}");
        }
    }
    assert_eq!(sun([0.0, f32::from_bits(1), 0.0]), [0.0, 1.0, 0.0]);
    let third = 1.0 / 3.0f32.sqrt();
    assert!(sun([f32::MAX; 3])
        .iter()
        .all(|c| (c - third).abs() < 1.0e-6));
}

#[test]
fn the_own_sun_fades_out_smoothly_below_the_horizon() {
    for above in [60.0, 5.0, 0.0, -0.99] {
        let (dir, color) = sun_at(above).light(1.0);
        assert_eq!((dir[3], color), (1.0, [4.0, 2.0, 1.0, 0.0]), "at {above}");
    }
    let half = sun_at(-2.5).light(1.0).1[0];
    assert!((half - 2.0).abs() < 0.05, "at -2.5 degrees {half}");
    for below in [-4.01, -30.0, -89.0, -90.0] {
        let (dir, color) = sun_at(below).light(1.0);
        assert_eq!((dir[3], color), (0.0, [0.0; 4]), "at {below}");
    }
    // Neither the light nor the direction the march steps along jumps on the way down.
    let mut last = sun_at(2.0).light(1.0);
    for i in 1..9100 {
        let now = sun_at(2.0 - i as f32 * 0.01).light(1.0);
        let length = now.0[..3].iter().map(|c| c * c).sum::<f32>();
        assert!((length - 1.0).abs() < 1e-4);
        assert!((0..3).all(|c| (now.0[c] - last.0[c]).abs() < 0.001), "{i}");
        assert!((-1e-5..0.03).contains(&(last.1[0] - now.1[0])), "{i}");
        last = now;
    }
}

/// `plain` under clouds, from a new engine. Without the clouds in the environment, so that they
/// light nothing but themselves.
fn clouded(settings: impl FnOnce(&mut Renderer)) -> Vec<u8> {
    plain_anew(100.0, |r| {
        r.set_volumetric_cloud_reflections(false);
        r.set_volumetric_clouds(true, 1500.0, 2700.0, 0.7, 0.04);
        settings(r);
    })
    .expect("a device, as before")
}

/// A sun of their own lights the clouds and leaves the plain, in the key light's sunshine and under
/// the clouds' shadows, as it was; and set to the key light it changes nothing.
#[test]
fn the_clouds_take_a_sun_of_their_own() {
    if !Renderer::volumetric_clouds_supported() {
        return;
    }
    // The plain takes the clouds' shadows, in case they followed the clouds' sun.
    let shadows = |r: &mut Renderer| r.set_cloud_shadows(0.8, 1500.0, 0.0006, 0.0);
    let Some(clear) = plain_anew(100.0, shadows) else {
        return;
    };
    let lit = |dir: [f32; 3], color: [f32; 3], power: f32| {
        clouded(|r| {
            shadows(r);
            r.set_volumetric_cloud_sun(dir, color, power);
        })
    };
    let key = clouded(shadows);
    let cleared = clouded(|r| {
        shadows(r);
        r.set_volumetric_cloud_sun([1.0, 0.1, 0.0], [1.0, 0.2, 0.0], 5.0);
        r.clear_volumetric_cloud_sun();
    });
    // `plain`'s key light in the own sun's units.
    let color = [1.0, (245.0f64 / 255.0) as f32, (230.0f64 / 255.0) as f32];
    let same = lit([0.4, 0.6, -0.7], color, 3.0);
    let red = lit([-0.9, 0.2, 0.3], [1.0, 0.2, 0.05], 3.0);
    let sky = 0..120;
    let clouds = changed(&clear, &key, sky.clone(), 6);
    let (as_cleared, as_same) = (
        changed(&key, &cleared, 0..256, 1),
        changed(&key, &same, 0..256, 1),
    );
    let redder = changed(&key, &red, sky, 6);
    let ground = changed(&key, &red, 140..256, 2);
    let counts = format!(
        "{clouds} pixels of cloud; changed by another sun {redder}, of the plain {ground}; by the \
         key light's own values {as_same}, by a sun set and cleared {as_cleared}"
    );
    eprintln!("the clouds' own sun: {counts}");
    assert!(clouds > 2000, "{counts}");
    // (A stray pixel may round the other way, as in the haze's test.)
    let stray = clouds / 1000;
    assert!(as_same <= stray && as_cleared <= stray, "{counts}");
    assert!(redder > clouds / 4, "{counts}");
    assert_eq!(ground, 0, "{counts}");
}

/// A custom material that shows the hue of `LIGHT`.
#[cfg(feature = "models3d")]
const HUE: &str = r#"
#include "material_abi.wgsl"
struct VsOut {
  @builtin(position) clip: vec4<f32>,
};
@vertex
fn vs_main(in: VertexInput) -> VsOut {
  var out: VsOut;
  out.clip = draw.mvp * vec4<f32>(in.position, 1.0);
  return out;
}
@fragment
fn fs_main(in: VsOut) -> OpaqueOut {
  let light = LIGHT;
  let most = max(max(light.r, light.g), max(light.b, 1e-6));
  var out: OpaqueOut;
  out.hdr = vec4<f32>(light / most * 0.5, 1.0);
  out.material = vec2<f32>(0.0, 1.0);
  out.velocity = vec2<f32>(0.0, 0.0);
  out.albedo = vec4<f32>(1.0);
  return out;
}
"#;

/// `LIGHT`: the environment's diffuse map near the zenith.
#[cfg(feature = "models3d")]
const ENV_LIGHT: &str =
    "textureSampleLevel(env_diffuse_tex, env_samp, vec2<f32>(0.5, 0.1), 0.0).rgb";

#[cfg(feature = "models3d")]
fn card() -> crate::models::MeshData {
    let vertices: Vec<crate::renderer::Vertex3D> =
        [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]
            .iter()
            .map(|p: &[f32; 2]| crate::renderer::Vertex3D {
                position: [p[0], p[1], 0.0],
                normal: [0.0, 0.0, 1.0],
                color: [1.0; 4],
                uv: [0.0; 2],
                joints: [0.0; 4],
                weights: [0.0; 4],
                tangent: [1.0, 0.0, 0.0, 1.0],
            })
            .collect();
    crate::models::MeshData {
        material_name: None,
        vertices: vertices.into(),
        indices: vec![0, 1, 2, 0, 2, 3],
        secondary_tex_coords: None,
        fabric: None,
        texture_idx: None,
        normal_texture_idx: None,
        metallic_roughness_texture_idx: None,
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: None,
        metallic_factor: 0.0,
        roughness_factor: 1.0,
        emissive_factor: [0.0; 3],
        alpha_mode: crate::models::MaterialAlphaMode::Opaque,
        alpha_cutoff: 0.0,
        alpha_coverage_mips: false,
        double_sided: true,
        transmission: Default::default(),
        layered_pbr: Default::default(),
        texture_params: Default::default(),
        morph: None,
    }
}

/// An engine for a picture of `card` under a procedural sky, not yet baked.
#[cfg(feature = "models3d")]
fn card_engine() -> Option<EngineState> {
    let mut eng = engine(128, 128)?;
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    r.set_ssao_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    r.set_manual_exposure(1.0);
    r.set_procedural_sky(true, 1.0, 1.0, 0.1);
    r.set_sun_direction(0.3, 0.8, 0.2, 1.0);
    assert!(r.cache_model_if_static(CARD, &[card()]));
    Some(eng)
}

#[cfg(feature = "models3d")]
const CARD: u64 = 0x5C1A_0001;

/// `HUE` showing `light`.
#[cfg(feature = "models3d")]
fn hue(eng: &mut EngineState, light: &str) -> u32 {
    eng.renderer
        .compile_material(&HUE.replace("LIGHT", light))
        .expect("compiles")
}

/// The colour of the card, red, green, blue of 255, in the last of `frames` frames.
#[cfg(feature = "models3d")]
fn card_colour(eng: &mut EngineState, material: u32, frames: u32) -> [i32; 3] {
    let mut shot = None;
    for f in 0..frames {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.begin_mode_3d(0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 20.0, 0.0);
        r.submit_material_draw(material, CARD, 0, [0.0; 3], 1.0, [1.0; 4]);
        r.screenshot_requested = f + 1 == frames;
        eng.end_frame();
        shot = eng.renderer.screenshot_data.take().or(shot);
    }
    let (w, h, bgra) = shot.expect("a picture");
    let i = ((h / 2 * w + w / 2) * 4) as usize;
    // (the screenshot is BGRA)
    [bgra[i + 2], bgra[i + 1], bgra[i]].map(i32::from)
}

/// More blue against red.
#[cfg(feature = "models3d")]
fn blue(c: [i32; 3]) -> i32 {
    c[2] - c[0]
}

/// Under a procedural sky a custom material's environment is the flat grey unless the switch is
/// on: then it is the blue sky, and off again the grey. The planar probes' groups go with it.
///
/// Grey as the picture shows it: the same card with a grey written into its shader. (The picture
/// chain is not neutral: a grey comes out with a few of 255 more red than blue.)
#[cfg(feature = "models3d")]
#[test]
fn a_custom_material_sees_the_procedural_sky_when_asked() {
    let Some(mut eng) = card_engine() else {
        return;
    };
    let material = hue(&mut eng, ENV_LIGHT);
    let grey = hue(&mut eng, "vec3<f32>(1.0)");
    let r = &mut eng.renderer;
    let probe = r.create_planar_reflection(-2.0, [0.0, 1.0, 0.0], 64);
    // (a probe no material reads is not drawn, and has no group to keep)
    r.set_material_reflection_probe(material, probe);
    r.set_material_reflection_probe(grey, probe);
    let mut show = |material, on: bool| {
        let r = &mut eng.renderer;
        let swaps = r.material_env_procedural != on;
        r.set_material_env_procedural(on);
        if swaps {
            assert!(
                r.planar_probe_view_bgs.iter().all(Option::is_none),
                "a planar probe keeps the old environment"
            );
        }
        let colour = card_colour(&mut eng, material, 4);
        assert!(
            eng.renderer.planar_probe_view_bgs[0].is_some(),
            "the probe was not drawn: nothing to drop"
        );
        colour
    };
    let off = show(material, false);
    let on = show(material, true);
    let again = show(material, false);
    let grey = show(grey, false);
    eprintln!(
        "custom material's environment: off {off:?}, on {on:?}, off again {again:?}; grey {grey:?}"
    );
    assert!(
        off.iter().zip(&grey).all(|(a, b)| (a - b).abs() <= 1),
        "off is not grey: {off:?}, a grey is {grey:?}"
    );
    // Bluer than the grey, beyond what the picture chain does to a grey.
    assert!(
        blue(on) > blue(grey) + 20,
        "on is not the blue sky: {on:?}, a grey is {grey:?}"
    );
    assert_eq!(off, again, "off again is not what it was");
}

/// With the switch on before the sky's first bake, the very first frame's materials see the sky.
#[cfg(feature = "models3d")]
#[test]
fn a_custom_material_sees_the_procedural_sky_in_the_first_frame() {
    let Some(mut eng) = card_engine() else {
        return;
    };
    let material = hue(&mut eng, ENV_LIGHT);
    let grey = hue(&mut eng, "vec3<f32>(1.0)");
    eng.renderer.set_material_env_procedural(true);
    let first = card_colour(&mut eng, material, 1);
    let later = card_colour(&mut eng, material, 4);
    let grey = card_colour(&mut eng, grey, 4);
    let what = format!("first frame {first:?}, later {later:?}, a grey {grey:?}");
    eprintln!("custom material's environment: {what}");
    assert!(blue(later) > blue(grey) + 20, "no blue sky at all: {what}");
    assert!(blue(first) > blue(grey) + 20, "{what}");
}

/// A panorama loaded after the procedural bake lights the built-in materials; the custom ones
/// follow it, and go back to the sky when the lighting does.
#[cfg(feature = "models3d")]
#[test]
fn a_custom_material_follows_a_panorama_loaded_over_the_sky() {
    let Some(mut eng) = card_engine() else {
        return;
    };
    let material = hue(&mut eng, ENV_LIGHT);
    let grey = hue(&mut eng, "vec3<f32>(1.0)");
    eng.renderer.set_material_env_procedural(true);
    let sky = card_colour(&mut eng, material, 4);
    let red: Vec<f32> = [1.0, 0.1, 0.1].repeat(16 * 8);
    eng.renderer.load_env_from_hdr(16, 8, &red);
    let loaded = card_colour(&mut eng, material, 4);
    // The sky off and on again: the lighting's source swaps to the panorama, then to the sky.
    eng.renderer.set_procedural_sky(false, 1.0, 1.0, 0.1);
    eng.renderer.set_procedural_sky(true, 1.0, 1.0, 0.1);
    let back = card_colour(&mut eng, material, 4);
    let grey = card_colour(&mut eng, grey, 4);
    let what = format!("sky {sky:?}, red panorama {loaded:?}, sky {back:?}, a grey {grey:?}");
    eprintln!("custom material's environment: {what}");
    assert!(blue(sky) > blue(grey) + 20, "no blue sky at all: {what}");
    assert!(blue(loaded) < blue(grey) - 20, "{what}");
    assert!(blue(back) > blue(grey) + 20, "{what}");
}
