//! Last Light, the tree in examples/runtime-ui/main.ts. Exercise the same
//! scalar transport, including opening the popup via an actual key tap.
use super::*;
#[path = "ui_sample_theme.rs"]
mod theme;

fn capture(e: &mut EngineState, scene: &str, w: u32, h: u32) {
    let phone = w < h;
    let (lw, lh) = if phone { (390, 844) } else { (1280, 720) };
    let u = e.ui_create(48., 0.);
    let gold = theme::GOLD;
    let ink = 0x0d1b32f5_u32 as f64;
    let modal = style(
        e,
        u,
        &[
            (1, -100.),
            (2, -100.),
            (13, 1.),
            (18, 0x07132577_u32 as f64),
        ],
    );
    let overlay = style(
        e,
        u,
        &[
            (1, -100.),
            (2, -100.),
            (13, 1.),
            (23, 0x020817b8_u32 as f64),
        ],
    );
    let panel = style(
        e,
        u,
        &[(1, -92.), (5, 460.), (9, 24.), (11, 12.), (18, ink)],
    );
    let title = style(
        e,
        u,
        &[
            (1, -92.),
            (5, 460.),
            (7, if phone { 16. } else { 76. }),
            (8, if phone { 314. } else { 172. }),
            (9, 24.),
            (11, 12.),
            (18, ink),
        ],
    );
    let hud = style(
        e,
        u,
        &[
            (1, 274.),
            (2, 202.),
            (7, 16.),
            (8, 16.),
            (9, 16.),
            (11, 8.),
            (18, ink),
        ],
    );
    let heading = style(e, u, &[(16, if phone { 34. } else { 40. })]);
    let small = style(e, u, &[(16, 15.), (17, gold)]);
    let copy = style(e, u, &[(16, 18.), (17, 0xc0d7eaff_u32 as f64)]);
    let button = style(e, u, theme::BUTTON);
    let primary = style(e, u, theme::PRIMARY);
    let modal_action = style(e, u, theme::MODAL_ACTION);
    let gauge = style(e, u, &[(2, 28.), (16, 16.), (19, gold)]);
    let scroll = style(e, u, &[(2, 292.), (11, 8.)]);
    let popup = style(
        e,
        u,
        &[
            (1, -80.),
            (5, 340.),
            (2, 212.),
            (9, 20.),
            (11, 8.),
            (18, 0x081329ff_u32 as f64),
        ],
    );
    let name = format!("ui_{scene}_{w}x{h}");
    let mut baseline: Option<Vec<u8>> = None;
    for scale in [1., 0.5] {
        e.renderer.set_render_scale(scale);
        e.renderer.resize(w, h, lw, lh);
        e.renderer.set_taa_enabled(true);
        assert_eq!(e.renderer.render_scale(), scale);
        let (ow, oh, rgba) = render(e, 3, |e| {
            coast(&mut e.renderer, lw as f64, lh as f64);
            e.ui_begin(u, 1. / 60.);
            macro_rules! item {
                ($id:expr,$role:expr,$label:expr,$style:expr) => {
                    item!($id, $role, $label, $style, 0.)
                };
                ($id:expr,$role:expr,$label:expr,$style:expr,$v:expr) => {
                    e.ui_widget(
                        u,
                        $id as f64,
                        $role as f64,
                        $label,
                        $style,
                        0.,
                        $v,
                        0.,
                        1.,
                        0.05,
                    )
                };
            }
            if scene == "title" {
                item!(1, 1, "", title);
                item!(2, 5, "THE  NORTHERN  PASSAGE", small);
                item!(3, 5, "Last Light", heading);
                item!(
                    4,
                    5,
                    "Carry the last flame to Cape Meridian before the tide turns.",
                    copy
                );
                item!(5, 7, "Begin voyage", primary);
                item!(6, 7, "Settings", button);
                e.ui_pop(u);
            } else if scene == "pause" {
                item!(10, 1, "", hud);
                item!(11, 5, "03   /   CAPE  MERIDIAN", small);
                item!(12, 10, "Hull", gauge, 0.82);
                item!(13, 10, "Lamp oil", gauge, 0.43);
                item!(14, 7, "Pause", button);
                e.ui_pop(u);
                e.ui_widget(u, 20., 11., "", overlay, 12., 24., 0., 0., 0.);
                item!(21, 1, "", panel);
                item!(22, 5, "VOYAGE   /   03", small);
                item!(23, 5, "Paused", heading);
                item!(24, 7, "Resume voyage", modal_action);
                item!(25, 7, "Settings", button);
                item!(26, 7, "Return to title", button);
                e.ui_pop(u);
                e.ui_pop(u);
            } else if scene == "dialogue" {
                e.ui_widget(u, 30., 11., "", modal, 12., 35., 0., 0., 0.);
                item!(31, 1, "", panel);
                item!(32, 5, "LIGHTHOUSE   /   03", small);
                item!(33, 5, "The keeper", heading);
                item!(34,5,"The outer channel is clear, but the fleet is still in the fog. Will you light the beacon or sail out to meet them?",copy);
                item!(35, 7, "Light the beacon", modal_action);
                item!(36, 7, "Sail into the fog", button);
                e.ui_pop(u);
                e.ui_pop(u);
            } else {
                e.ui_widget(u, 40., 11., "", modal, 12., 47., 0., 0., 0.);
                item!(41, 1, "", panel);
                item!(42, 5, "LAST  LIGHT   /   OPTIONS", small);
                item!(43, 5, "Settings", heading);
                item!(44, 4, "", scroll);
                item!(45, 9, "Music", button, 0.7);
                item!(46, 9, "Effects", button, 0.45);
                item!(48, 8, "Subtitles", button, 1.);
                item!(49, 8, "Reduce motion", button, 0.);
                item!(50, 13, "Lantern     /     L", button, 76.);
                item!(47, 14, "Text size  /  Medium  +", button, 1.);
                e.ui_pop(u);
                let open = e.ui_query(u, 45., 0., 0.) == 47.;
                item!(51, 7, "Back", if open { button } else { primary });
                e.ui_pop(u);
                if scene == "dropdown" && e.ui_query(u, 45., 0., 0.) == 0. {
                    e.input.set_key_down(265);
                    e.input.set_key_up(265);
                }
                if open {
                    e.ui_widget(u, 60., 11., "", overlay, 12., 63., 0., 47., 0.);
                    item!(61, 4, "", popup);
                    for (i, label) in ["Small", "Medium", "Large"].iter().enumerate() {
                        e.ui_widget(
                            u,
                            62. + i as f64,
                            15.,
                            label,
                            button,
                            0.,
                            i as f64,
                            47.,
                            0.,
                            0.,
                        );
                    }
                    e.ui_pop(u);
                    e.ui_pop(u);
                }
                e.ui_pop(u);
            }
            e.ui_end(u);
            assert_eq!(e.ui_query(u, 2., 0., 0.), 0.);
            assert_eq!(e.ui_query(u, 15., 0., 0.), if phone { 47. } else { 0. });
            if scene == "settings_scrolled" || scene == "dropdown" {
                assert_eq!(e.ui_query(u, 43., 4., 0.), 60.);
            }
            e.ui_draw(u);
        });
        if scene == "dropdown" {
            assert_eq!(e.ui_query(u, 9., 0., 0.), 63.);
        }
        assert_eq!((ow, oh), (w, h));
        if let Some(ref pixels) = baseline {
            assert!(
                pixels == &rgba,
                "{name} changed with TAA scale{}",
                super::changed(pixels, &rgba)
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
            compare_or_update(&name, w, h, &rgba);
            baseline = Some(rgba);
        }
    }
    e.ui_destroy(u);
}

#[test]
fn golden_ui_full_sample() {
    let _display = DISPLAY.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut e) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            bloom_shared::display::set_safe_area_insets(0., 0., 0., 0.);
        }
    }
    let _reset = Reset;
    for (w, h) in [(1920, 1080), (1170, 2532)] {
        if w < h {
            bloom_shared::display::set_safe_area_insets(47., 0., 34., 0.);
        }
        for scene in [
            "title",
            "pause",
            "settings_scrolled",
            "dropdown",
            "dialogue",
        ] {
            capture(&mut e, scene, w, h);
        }
    }
}
