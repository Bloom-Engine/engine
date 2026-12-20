use super::*;
use crate::{
    device_class::DeviceClass,
    input::{PadFrame, BUTTON_SOUTH},
};

fn metrics() -> Metrics {
    Metrics::new([400, 300], [600, 450], [0.; 4], DeviceClass::Desktop, false)
}
fn begin(ui: &mut Ui) {
    ui.begin(metrics(), 1. / 60., &mut InputState::new());
}
fn add(ui: &mut Ui, id: u32, role: u8, s: Style, flags: u8) {
    ui.styles.push(s);
    ui.declare(id, role, "", ui.styles.len() - 1, flags, 0., 0., 1., 1.);
}
fn rect(ui: &Ui, id: u32) -> Rect {
    ui.front.nodes[ui.front.index(id)].rect
}

#[test]
fn flex_padding_margin_gap_percent_and_constraints() {
    let mut u = Ui::new(8, false);
    begin(&mut u);
    add(
        &mut u,
        1,
        ROW,
        Style {
            padding: 10.,
            gap: 10.,
            align: 1,
            ..Default::default()
        },
        0,
    );
    add(
        &mut u,
        2,
        BUTTON,
        Style {
            size: [-50., 60.],
            margin: 5.,
            ..Default::default()
        },
        0,
    );
    add(
        &mut u,
        3,
        BUTTON,
        Style {
            grow: 1.,
            max: [50., 100.],
            ..Default::default()
        },
        0,
    );
    add(
        &mut u,
        4,
        BUTTON,
        Style {
            grow: 1.,
            min: [60., 0.],
            ..Default::default()
        },
        0,
    );
    u.pop();
    u.end(&mut TextRenderer::new());
    assert_eq!(
        rect(&u, 2),
        Rect::new(15., 120., 190., 60.).snap(metrics().scale)
    );
    assert_eq!(rect(&u, 3).size[0], 50.);
    assert_eq!(rect(&u, 4).end(0), 390.);
    assert_eq!(rect(&u, 4).size[0], 110.);
}

#[test]
fn safe_snapshot_tv_and_resize() {
    let tv = Metrics::new(
        [1920, 1080],
        [1920, 1080],
        [0.; 4],
        DeviceClass::MobileLow,
        true,
    );
    assert_eq!(tv.safe, [54., 96., 54., 96.]);
    assert!(tv.min_em >= 30. && tv.ring >= 4.);
    let mut m = Metrics::new(
        [400, 300],
        [500, 375],
        [20., 0., 0., 3.],
        DeviceClass::MobileMid,
        true,
    );
    assert_eq!(m.safe, [20., 0., 0., 3.]);
    let mut ui = Ui::new(2, false);
    let mut t = TextRenderer::new();
    for rev in [1, 1, 2] {
        if rev == 2 {
            m = metrics();
        }
        ui.begin(m, 0., &mut InputState::new());
        add(&mut ui, 1, COLUMN, Style::default(), 0);
        ui.pop();
        ui.end(&mut t);
        assert_eq!(ui.front.metrics.revision, rev);
        assert_eq!(rect(&ui, 1), m.root().snap(m.scale));
    }
}

#[test]
fn wrap_shaped_label_and_reflow() {
    let mut u = Ui::new(3, false);
    let mut t = TextRenderer::new();
    let w = t.ui_width(0, "AV", 32.);
    assert!(w > 0.);
    for width in [72., 360.] {
        begin(&mut u);
        add(
            &mut u,
            1,
            COLUMN,
            Style {
                size: [width, 0.],
                ..Default::default()
            },
            0,
        );
        u.declare(2, TEXT, "Built for the sea", 0, 0, 0., 0., 0., 0.);
        u.pop();
        u.end(&mut t);
        let lines = u.front.nodes[2].lines.ranges.len();
        assert_eq!(lines > 1, width == 72.);
        assert!((rect(&u, 2).size[1] - 26. * lines as f32).abs() < 1.);
    }
}

#[test]
fn spatial_grid_uneven_disabled_explicit_and_ties() {
    let mut u = Ui::new(10, false);
    begin(&mut u);
    for (id, x, y, flags) in [
        (1, 100., 0., 0),
        (2, 200., 0., 0),
        (3, 100., 100., DISABLED),
        (4, 170., 55., 0),
        (5, 110., 150., 0),
        (6, 90., 150., 0),
        (7, 100., 55., HIDDEN),
    ] {
        add(
            &mut u,
            id,
            BUTTON,
            Style {
                size: [60., 48.],
                offset: [x, y],
                ..Default::default()
            },
            flags,
        );
        if id == 2 {
            u.neighbours([0, 5, 0, 0]);
        }
    }
    u.end(&mut TextRenderer::new());
    let f = &u.front;
    assert_eq!(f.neighbour(1, 3), 2);
    assert_eq!(f.neighbour(2, 2), 1);
    assert_eq!(f.neighbour(1, 1), 5); // overlap before distance, lower ID on a tie
    assert_eq!(f.neighbour(2, 1), 5); // explicit beats 4
    assert_eq!(f.neighbour(5, 0), 1);
}

#[test]
fn scroll_reveals_focus_and_intersects_nested_clips() {
    let mut u = Ui::new(12, false);
    let mut t = TextRenderer::new();
    for pass in 0..2 {
        begin(&mut u);
        add(
            &mut u,
            1,
            OVERLAY,
            Style {
                size: [200., 120.],
                clip: true,
                ..Default::default()
            },
            0,
        );
        add(
            &mut u,
            2,
            SCROLL,
            Style {
                size: [300., 100.],
                ..Default::default()
            },
            0,
        );
        for id in 3..=6 {
            add(
                &mut u,
                id,
                BUTTON,
                Style {
                    size: [0., 50.],
                    ..Default::default()
                },
                0,
            );
        }
        u.pop();
        u.pop();
        if pass == 1 {
            u.input.set_focus(6);
        }
        u.end(&mut t);
        assert_eq!(u.front.neighbour(4, 1), 5);
        assert_eq!(u.front.hit([250., 40.]).0, 0);
        assert_eq!(u.front.hit([100., 110.]).0, 0);
        assert_eq!(u.front.hit([100., 80.]).0, if pass == 0 { 4 } else { 6 });
    }
    assert_eq!(u.front.nodes[2].scroll, 100.);
}

#[test]
fn stick_hysteresis_and_repeat_deadlines() {
    let mut i = Interaction::default();
    let mut p = InputState::new();
    p.gamepad_deadzone = 0.;
    for (x, dt, want) in [
        (0.54, 0., false),
        (0.55, 0., true),
        (0.45, 0.349, false),
        (0.36, 0.001, true),
        (0.49, 0.089, false),
        (0.44, 0.001, true),
        (0.35, 0.1, false),
        (0.5, 0.2, false),
        (0.7, 0., true),
    ] {
        p.set_gamepad_axis(0, x);
        let d = i.direction(&p, 0);
        assert_eq!(i.repeat.tick(d, dt).is_some(), want);
    }
}

#[test]
fn first_seat_and_consumption_until_release() {
    let mut u = Ui::new(3, false);
    let mut t = TextRenderer::new();
    begin(&mut u);
    add(&mut u, 1, BUTTON, Style::default(), 0);
    u.end(&mut t);
    let mut input = InputState::new();
    for frame in 0..4 {
        input.set_pad(
            2,
            Some(&PadFrame {
                kind: 5,
                buttons: if frame < 2 { 1 } else { 0 },
                axes: [0.; 6],
            }),
        );
        if frame == 0 {
            input.set_key_down(265);
            input.set_key_down(32);
        }
        if frame == 1 {
            input.set_gamepad_button_down(0);
        }
        if frame == 2 {
            input.set_key_up(265);
            input.set_key_up(32);
        }
        input.begin_frame();
        u.begin(metrics(), 0.016, &mut input);
        if frame == 0 {
            assert_eq!(u.declare(1, BUTTON, "Play", 0, 0, 0., 0., 0., 0.), 1.);
        }
        u.end(&mut t);
        assert_eq!(u.input.seat, Some(2));
        assert_eq!(u.input.consumed(2, BUTTON_SOUTH), frame < 3);
        assert_eq!(u.input.key(265), frame < 3);
        assert!(!u.input.consumed(0, BUTTON_SOUTH));
        input.end_frame();
    }
}

#[test]
fn settings_semantics_published_only_at_end() {
    let mut u = Ui::new(6, false);
    let mut t = TextRenderer::new();
    for pass in 0..2 {
        begin(&mut u);
        u.declare(1, COLUMN, "Settings", 0, 0, 0., 0., 0., 0.);
        u.declare(2, SLIDER, "Music", 0, 0, 70. + pass as f64, 0., 100., 5.);
        u.declare(3, TOGGLE, "Subtitles", 0, 0, 1., 0., 1., 1.);
        u.declare(4, BUTTON, "Back", 0, DISABLED, 0., 0., 0., 0.);
        u.pop();
        assert_eq!(u.query(1, 0, 0), pass as f64);
        if pass == 1 {
            assert_eq!(u.query(33, 1, 0), 70.);
        }
        u.end(&mut t);
        assert_eq!(u.query(0, 0, 0), 4.);
        assert_eq!(u.label(0), "Settings");
        assert_eq!(u.label(1), "Music");
        assert_eq!(u.query(31, 1, 0), 1.);
        assert_eq!(u.query(32, 1, 0), SLIDER as f64);
        assert_eq!(u.query(33, 1, 0), 70. + pass as f64);
        assert_eq!(u.query(34, 1, 0), 0.);
        assert_eq!(u.query(35, 1, 0), 100.);
        assert_eq!(u.query(36, 1, 0), 5.);
        assert_eq!(u.query(38, 1, 0), 57.);
        assert_eq!(u.query(37, 1, 0) as u8 & FOCUSED, FOCUSED);
        assert_eq!(u.query(37, 2, 0), CHECKED as f64);
        assert_eq!(u.query(38, 3, 0), 0.);
    }
}

#[test]
fn pointer_z_order_capture_disabled_and_drag() {
    let mut u = Ui::new(5, false);
    let mut t = TextRenderer::new();
    let mut p = InputState::new();
    for frame in 0..4 {
        p.set_mouse_position(if frame < 2 { 280. } else { 600. }, 100.);
        if frame == 1 {
            p.set_mouse_button_down(0);
        }
        if frame == 3 {
            p.set_mouse_button_up(0);
        }
        p.begin_frame();
        u.begin(metrics(), 0.016, &mut p);
        add(&mut u, 1, BUTTON, Style::default(), 0);
        let value = u.declare(2, SLIDER, "Music", 0, 0, 0., 0., 100., 5.);
        add(&mut u, 3, BUTTON, Style::default(), DISABLED);
        add(&mut u, 4, BUTTON, Style::default(), HIDDEN);
        u.end(&mut t);
        if frame == 1 {
            assert_eq!(u.input.pointers[crate::input_events::MOUSE].capture, 2);
            assert_eq!(value, 45.);
        }
        if frame >= 2 {
            assert_eq!(value, 100.);
        }
        p.end_frame();
    }
}

#[test]
fn sparse_touch_releases_once_after_reorder() {
    let mut u = Ui::new(4, false);
    let mut t = TextRenderer::new();
    let mut p = InputState::new();
    for frame in 0..4 {
        if frame == 1 {
            p.set_touch(3, 10., 10., true);
        }
        if frame == 2 {
            p.set_touch(3, 10., 10., false);
        }
        p.begin_frame();
        u.begin(metrics(), 0.016, &mut p);
        if frame > 0 {
            add(&mut u, 2, TEXT, Style::default(), 0);
        }
        let result = u.declare(1, BUTTON, "Play", 0, 0, 0., 0., 0., 0.);
        u.end(&mut t);
        assert_eq!(result == 1., frame == 2);
        p.end_frame();
    }
}

#[test]
fn tab_slider_adjust_and_back() {
    let mut u = Ui::new(6, false);
    let mut t = TextRenderer::new();
    let mut p = InputState::new();
    for key in [0, 9, 259, 27] {
        p.set_key_down(key);
        p.begin_frame();
        u.begin(metrics(), 0.016, &mut p);
        add(&mut u, 1, COLUMN, Style::default(), 0);
        add(&mut u, 2, BUTTON, Style::default(), 0);
        add(&mut u, 3, TOGGLE, Style::default(), DISABLED);
        let v = u.declare(4, SLIDER, "Effects", 0, 0, 0.5, 0., 1., 0.1);
        u.pop();
        u.end(&mut t);
        assert_eq!(u.input.focus, if key == 0 { 2 } else { 4 });
        assert_eq!(v, if key == 259 { 0.6 } else { 0.5 });
        assert_eq!(u.input.back, key == 27);
        p.set_key_up(key);
        p.end_frame();
    }
}

#[path = "phase_two_tests.rs"]
mod phase_two;

#[path = "accessibility_tests.rs"]
mod accessibility;
