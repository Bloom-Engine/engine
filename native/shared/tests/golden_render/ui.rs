//! Runtime overlay at fixed output size across TAA render scales.
use super::*;

#[path = "ui_sample.rs"]
mod sample;

// Safe-area insets are process-wide.
static DISPLAY: Mutex<()> = Mutex::new(());

/// How two captures that should be byte-identical differ: the pixel count and
/// the largest change of a channel, so a failure tells a one-step rounding
/// difference from a real one.
fn changed(a: &[u8], b: &[u8]) -> String {
    let (mut pixels, mut most) = (0, 0);
    for (p, q) in a.chunks(4).zip(b.chunks(4)) {
        let d = p
            .iter()
            .zip(q)
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap_or(0);
        pixels += usize::from(d > 0);
        most = most.max(d);
    }
    format!(" by at most {most} of 255 ({pixels} pixels)")
}

fn style(e: &mut EngineState, h: f64, fields: &[(u8, f64)]) -> f64 {
    let id = e.ui_style(h, 0., 0., 0.);
    for &(k, v) in fields {
        e.ui_style(h, id, k.into(), v);
    }
    id
}

// An opaque, deterministic 2D landscape over the temporal scene, so even
// translucent HUD pixels have exactly the same background in both captures.
fn coast(r: &mut Renderer, w: f64, h: f64) {
    r.begin_mode_3d(4., 3., 6., 0., 0.5, 0., 0., 1., 0., 45., 0.);
    r.draw_cube(0., 0., 0., 1., 1., 1., 230., 41., 55., 255.);
    r.end_mode_3d();
    let phone = w < h;
    let horizon = h * if phone { 0.39 } else { 0.64 };
    let sun = w * if phone { 0.68 } else { 0.73 };
    let cy = horizon * 0.57;
    let radius = if phone { 50. } else { 86. };
    for i in 0..96 {
        let t = i as f64 / 96.;
        let u = t * t;
        r.draw_rect(
            0.,
            t * horizon,
            w,
            horizon / 96. + 1.,
            19. + 216. * u,
            32. + 90. * u,
            67. + 43. * u,
            255.,
        );
    }
    for i in 1..96 {
        let x = (i * 751 % 997) as f64 / 997. * w;
        let y = (i * 313 % 601) as f64 / 601. * cy;
        r.draw_circle(
            x,
            y,
            if i % 7 == 0 { 1.5 } else { 0.8 },
            240.,
            223.,
            203.,
            180.,
        );
    }
    for i in (0..5).rev() {
        r.draw_circle(
            sun,
            cy,
            radius + i as f64 * 12.,
            255.,
            209.,
            138.,
            if i == 0 { 255. } else { 16. },
        );
    }
    for layer in 0..3 {
        let l = layer as f64;
        for i in 0..18 {
            let k = i as f64;
            let x = w * k / 17.;
            let peak = horizon * (0.62 + 0.12 * l + 0.08 * (k * 2.7 + l).sin())
                + horizon * 0.23 * (1. - ((x - sun) / w * 4.).abs()).max(0.);
            r.draw_triangle(
                x - w * 0.25,
                horizon,
                x,
                peak.min(horizon),
                x + w * 0.22,
                horizon,
                104. - 41. * l,
                74. - 19. * l,
                105. - 18. * l,
                255.,
            );
        }
    }
    for i in 0..72 {
        let t = i as f64 / 72.;
        r.draw_rect(
            0.,
            horizon + t * (h - horizon),
            w,
            (h - horizon) / 72. + 1.,
            34. - 24. * t,
            69. - 49. * t,
            94. - 56. * t,
            255.,
        );
        let len = radius * (1. - t) * (0.4 + ((i * 19) % 23) as f64 / 28.);
        r.draw_rect(
            sun - len * 0.5 + (t * 130.).sin() * radius * 0.45,
            horizon + t * (h - horizon),
            len,
            2.,
            255.,
            193.,
            122.,
            160. * (1. - t),
        );
    }
    let x = sun + radius * 1.35;
    let y = horizon + 16.;
    r.draw_triangle(
        x - 110.,
        y,
        x + 12.,
        y - 36.,
        x + 128.,
        y,
        10.,
        27.,
        46.,
        255.,
    );
    r.draw_triangle(
        x - 14.,
        y - 24.,
        x,
        y - 145.,
        x + 14.,
        y - 24.,
        10.,
        27.,
        46.,
        255.,
    );
    r.draw_rect(x - 9., y - 105., 18., 20., 10., 27., 46., 255.);
    r.draw_rect(x - 6., y - 102., 12., 11., 255., 223., 146., 255.);
    r.draw_triangle(
        x - 15.,
        y - 105.,
        x,
        y - 117.,
        x + 15.,
        y - 105.,
        10.,
        27.,
        46.,
        255.,
    );
}

fn screen(e: &mut EngineState, scene: &str, w: u32, h: u32, phone: bool) {
    let u = e.ui_create(48., 0.);
    let (lw, lh) = if phone { (390, 844) } else { (1280, 720) };
    let width = if phone { 354. } else { 454. };
    let x = if phone { 18. } else { 76. };
    let panel = style(
        e,
        u,
        &[
            (1, width),
            (2, if scene == "hud" { 162. } else { 416. }),
            (7, x),
            (
                8,
                if scene == "hud" {
                    16.
                } else if phone {
                    314.
                } else {
                    152.
                },
            ),
            (9, 24.),
            (11, 12.),
            (18, 0x0d1b32ef_u32 as f64),
        ],
    );
    let gold = 0xffd18a_ff_u32 as f64;
    let overline = style(e, u, &[(16, 14.), (17, gold), (2, 20.)]);
    let title = style(e, u, &[(16, if phone { 36. } else { 44. }), (2, 66.)]);
    let control = style(
        e,
        u,
        &[(2, 54.), (16, 18.), (18, 0x203551ff_u32 as f64), (19, gold)],
    );
    let primary = style(
        e,
        u,
        &[(2, 54.), (16, 19.), (18, gold), (17, 0x14223aff_u32 as f64)],
    );
    let bar = style(e, u, &[(2, 32.), (16, 17.), (19, gold)]);
    let copy = style(e, u, &[(16, 16.), (2, 56.), (17, 0xb7cfe3ff_u32 as f64)]);
    let mut baseline: Option<Vec<u8>> = None;
    for scale in [1., 0.5] {
        e.renderer.set_render_scale(scale);
        e.renderer.resize(w, h, lw, lh);
        e.renderer.set_taa_enabled(true);
        assert_eq!(e.renderer.render_scale(), scale);
        let (ow, oh, rgba) = render(e, 3, |e| {
            coast(&mut e.renderer, lw as f64, lh as f64);
            e.ui_begin(u, 1. / 60.);
            let mut item = |id: u32, role: u8, label: &str, s: f64, value: f64| {
                e.ui_widget(u, id.into(), role.into(), label, s, 0., value, 0., 1., 0.05);
            };
            item(1, 1, "", panel, 0.);
            match scene {
                "menu" => {
                    item(2, 5, "THE  NORTHERN  PASSAGE", overline, 0.);
                    item(3, 5, "Last Light", title, 0.);
                    item(
                        4,
                        5,
                        "The tide is turning. Guide the fleet through the channel before dawn.",
                        copy,
                        0.,
                    );
                    item(5, 7, "Continue voyage", primary, 0.);
                    item(6, 7, "New voyage", control, 0.);
                    item(7, 7, "Settings", control, 0.);
                }
                "hud" => {
                    item(2, 5, "03   /   CAPE  MERIDIAN", overline, 0.);
                    item(3, 10, "Hull integrity", bar, 0.82);
                    item(4, 10, "Lantern oil", bar, 0.43);
                }
                _ => {
                    item(2, 5, "LAST  LIGHT     /     OPTIONS", overline, 0.);
                    item(3, 5, "Settings", title, 0.);
                    item(4, 9, "Music", control, 0.7);
                    item(5, 9, "Effects", control, 0.45);
                    item(6, 8, "Subtitles", control, 1.);
                    item(7, 7, "Back", control, 0.);
                }
            }
            e.ui_pop(u);
            e.ui_end(u);
            assert_eq!(e.ui_query(u, 2., 0., 0.), 0.);
            assert_eq!(e.ui_query(u, 15., 0., 0.), if phone { 47. } else { 0. });
            e.renderer.begin_mode_2d(300., 300., 0., 0., 30., 2.);
            e.ui_draw(u);
            assert!(e.renderer.render_mode == bloom_shared::renderer::RenderMode::Mode2D);
            e.renderer.end_mode_2d();
        });
        assert_eq!((ow, oh), (w, h));
        let name = format!("ui_{scene}_{w}x{h}");
        if let Some(ref pixels) = baseline {
            assert!(
                pixels == &rgba,
                "{name}: TAA half-resolution changed UI pixels{}",
                changed(pixels, &rgba)
            );
        } else {
            let out = root().join("../../target/ui");
            files::create_dir_all(&out).unwrap();
            files::save_buffer(
                out.join(format!("{name}.png")),
                &rgba,
                w,
                h,
                image::ColorType::Rgba8,
            )
            .unwrap();
            // Compare once per output, both scales must be byte-identical.
            compare_or_update(&name, w, h, &rgba);
            baseline = Some(rgba);
        }
    }
    e.ui_destroy(u);
}

#[test]
fn golden_ui_taa_scale_matrix() {
    let _display = DISPLAY.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut e) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    for (w, h) in [(1280, 720), (1920, 1080), (1170, 2532)] {
        let phone = w < h;
        if phone {
            bloom_shared::display::set_safe_area_insets(47., 0., 34., 0.);
        }
        for scene in ["menu", "hud", "settings"] {
            screen(&mut e, scene, w, h, phone);
        }
        bloom_shared::display::set_safe_area_insets(0., 0., 0., 0.);
    }
}

#[test]
fn ui_modal_scrim_covers_viewport_behind_scope() {
    let _display = DISPLAY.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut e) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let u = e.ui_create(4., 0.);
    let panel = style(
        &mut e,
        u,
        &[(1, 64.), (2, 64.), (18, 0xff0000ff_u32 as f64)],
    );
    for (flags, scrim, dimmed) in [(4., 0., false), (0., 128., false), (4., 128., true)] {
        e.ui_style(u, panel, 23., scrim);
        let (_, _, rgba) = render(&mut e, 2, |e| {
            e.renderer
                .draw_rect(0., 0., 256., 256., 255., 255., 255., 255.);
            e.ui_begin(u, 0.);
            e.ui_widget(u, 1., 11., "", panel, flags, 0., 0., 0., 0.);
            e.ui_pop(u);
            e.ui_end(u);
            e.ui_draw(u);
        });
        // The small opaque panel draws above the tint. Half black over white
        // is roughly sRGB 187 in the opposite corner of the viewport.
        assert_eq!(&rgba[..3], &[255, 0, 0]);
        let corner = &rgba[rgba.len() - 4..rgba.len() - 1];
        if dimmed {
            assert!(corner.iter().all(|c| (186..=189).contains(c)), "{corner:?}");
        } else {
            assert_eq!(corner, &[255; 3]);
        }
    }
    e.ui_destroy(u);
}

#[test]
fn ui_nested_scissor_empty_and_camera_restore() {
    let _display = DISPLAY.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut e) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let u = e.ui_create(16., 0.);
    let outer = style(
        &mut e,
        u,
        &[(1, 100.), (2, 110.), (7, 10.), (8, 10.), (22, 1.)],
    );
    let inner = style(
        &mut e,
        u,
        &[(1, 200.), (2, 40.), (7, 30.), (8, 30.), (22, 1.)],
    );
    let empty = style(&mut e, u, &[(7, 180.), (22, 1.)]);
    let fill = style(
        &mut e,
        u,
        &[
            (1, 200.),
            (2, 200.),
            (7, -20.),
            (8, -20.),
            (18, 0xff0000ff_u32 as f64),
        ],
    );
    let (_, _, rgba) = render(&mut e, 2, |e| {
        e.renderer.draw_rect(0., 0., 256., 256., 0., 0., 0., 255.);
        e.renderer.begin_mode_2d(120., 120., 0., 0., 0., 1.);
        e.ui_begin(u, 0.);
        for (i, s) in [outer, inner, fill].into_iter().enumerate() {
            e.ui_widget(u, (i + 1) as f64, 3., "", s, 0., 0., 0., 0., 0.);
        }
        e.ui_pop(u);
        e.ui_pop(u);
        e.ui_widget(u, 4., 3., "", empty, 0., 0., 0., 0., 0.);
        e.ui_widget(u, 5., 5., "", fill, 0., 0., 0., 0., 0.);
        e.ui_pop(u);
        e.ui_pop(u);
        e.ui_end(u);
        e.ui_draw(u);
        assert_eq!(e.renderer.draw_calls_2d_count(), 2);
        e.renderer.draw_rect(0., 0., 10., 10., 0., 255., 0., 255.);
        e.renderer.end_mode_2d();
    });
    let pixel = |x: usize, y: usize| &rgba[(y * 256 + x) * 4..(y * 256 + x) * 4 + 3];
    assert_eq!(pixel(40, 40), [255, 0, 0]);
    assert_eq!(pixel(109, 79), [255, 0, 0]);
    for (x, y) in [(39, 40), (110, 50), (45, 80), (200, 20)] {
        assert_eq!(pixel(x, y), [0, 0, 0]);
    }
    assert_eq!(pixel(125, 125), [0, 255, 0]);
}
