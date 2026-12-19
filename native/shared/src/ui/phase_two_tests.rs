use super::*;
use crate::input_events::{Event, Phase};

#[path = "../../tests/golden_render/ui_sample_theme.rs"]
mod theme;

#[test]
fn sample_theme_label_contrast_in_every_state() {
    let mut u = Ui::new(1, false);
    for (name, fields, roles) in [
        (
            "standard",
            theme::BUTTON,
            &[BUTTON, TOGGLE, SLIDER, BINDING, DROPDOWN, OPTION][..],
        ),
        ("primary", theme::PRIMARY, &[BUTTON][..]),
        ("modal action", theme::MODAL_ACTION, &[BUTTON][..]),
    ] {
        let id = u.style(0, 0, 0.) as usize;
        for &(field, value) in fields {
            assert_eq!(u.style(id, field.into(), value), id as f64);
        }
        for &role in roles {
            // Hidden widgets have no pixels. Checked is independent of interaction.
            for state in (0..=CHECKED | PRESSED | HOVERED | FOCUSED | DISABLED).filter(|s| {
                s & HIDDEN == 0
                    && (role == TOGGLE || s & CHECKED == 0)
                    && (s & DISABLED == 0 || s & (FOCUSED | HOVERED | PRESSED) == 0)
            }) {
                let n = Node {
                    role,
                    state,
                    style: u.styles[id],
                    ..Default::default()
                };
                let (bg, fg) = n.colors();
                // WCAG relative luminance of the actual linear paint colours,
                // composited over the sample's ink panel for disabled controls.
                let l = |c: [f32; 4]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
                let panel = [13., 27., 50., 255.].map(crate::renderer::srgb_u8_to_linear);
                let fill = l(bg) * bg[3] + l(panel) * (1. - bg[3]);
                let label = l(fg) * fg[3] + fill * (1. - fg[3]);
                let ratio = (fill.max(label) + 0.05) / (fill.min(label) + 0.05);
                assert!(ratio >= 4.5, "{name} role {role} state {state}: {ratio}");
            }
        }
    }
}

#[test]
fn focused_label_replaces_low_contrast_ink_on_light_and_dark_fills() {
    for (fill, expected) in [(0xffd18aff, 0.), (0x20324bff, 1.)] {
        let n = Node {
            role: BUTTON,
            state: FOCUSED,
            style: Style {
                background: Some(fill),
                foreground: fill,
                ..Default::default()
            },
            ..Default::default()
        };
        assert_eq!(n.colors().1, [expected, expected, expected, 1.]);
    }
}

fn start(u: &mut Ui, p: &mut InputState) {
    p.begin_frame();
    u.begin(metrics(), 1. / 60., p);
}
fn widget(u: &mut Ui, id: u32, role: u8) -> f64 {
    u.declare(id, role, "", 0, 0, 0., 0., 1., 1.)
}
fn publish(u: &mut Ui) {
    u.end(&mut TextRenderer::new());
    assert_eq!(u.errors, 0);
}
fn tap(p: &mut InputState, slot: usize, x: f64) {
    p.set_touch(slot, x, 10., true);
    p.release_touch(slot, x, 10.);
}
fn key(p: &mut InputState, k: usize) {
    p.set_key_down(k);
    p.set_key_up(k);
}

#[test]
fn same_frame_taps_repeat_and_cancellation() {
    let (mut u, mut p) = (Ui::new(4, false), InputState::new());
    for n in [0, 1, 2] {
        for _ in 0..n {
            tap(&mut p, 2, 20.);
        }
        p.set_touch(1, 10., 10., true);
        p.cancel_touch(1, 10., 10., true);
        start(&mut u, &mut p);
        assert_eq!(widget(&mut u, 1, BUTTON), f64::from(n != 0));
        assert_eq!(u.query(23, 1, 0), n as f64);
        publish(&mut u);
    }
    p.set_key_down(265);
    p.queue_key_repeat(265);
    p.set_key_up(265);
    start(&mut u, &mut p);
    assert_eq!(u.query(23, 1, 0), 1.);
    u.begin(metrics(), 0., &mut p);
    assert_eq!(u.query(23, 1, 0), 0.);
}

#[test]
fn consumed_keys_pads_and_two_pointers_through_release() {
    let (mut u, mut p) = (Ui::new(5, false), InputState::new());
    start(&mut u, &mut p);
    widget(&mut u, 1, ROW);
    for id in 2..4 {
        add(
            &mut u,
            id,
            BUTTON,
            Style {
                size: [200., 60.],
                ..Default::default()
            },
            0,
        );
    }
    u.pop();
    publish(&mut u);
    p.set_touch(0, 40., 10., true);
    p.set_touch(5, 250., 10., true);
    p.set_key_down(265);
    p.set_gamepad_button_down(0);
    for frame in 0..4 {
        if frame == 2 {
            p.set_key_up(265);
            p.set_gamepad_button_up(0);
            p.release_touch(0, 40., 10.);
            p.release_touch(5, 250., 10.);
        }
        start(&mut u, &mut p);
        for id in [0, 5] {
            assert_eq!(u.query(21, id, 0) != 0., frame < 3);
        }
        assert_eq!(u.input.key(265), frame < 3);
        assert_eq!(u.input.consumed(0, 0), frame < 3);
        publish(&mut u);
    }
}

fn modal(u: &mut Ui, depth: u32) {
    widget(u, 1, BUTTON);
    widget(u, 2, BUTTON);
    for level in 1..=depth {
        let id = 10 * level;
        u.declare(id, SCOPE, "", 0, 12, (id + 2) as f64, 0., 0., 0.);
        for k in 1..=2 {
            add(
                u,
                id + k,
                BUTTON,
                Style {
                    size: [80., 40.],
                    offset: [k as f32 * 100., 0.],
                    ..Default::default()
                },
                0,
            );
        }
        u.neighbours([1, 1, 1, 1]);
    }
    for _ in 0..depth {
        u.pop();
    }
    publish(u);
}

#[test]
fn nested_modal_trap_back_and_restore() {
    let (mut u, mut p) = (Ui::new(12, false), InputState::new());
    start(&mut u, &mut p);
    u.input.set_focus(2);
    modal(&mut u, 0);
    for level in 1..=2 {
        start(&mut u, &mut p);
        modal(&mut u, level);
        let id = level * 10 + 2;
        assert_eq!(u.input.focus, id);
        assert_eq!(u.front.hit([10., 10.]), (0, 0));
        assert_eq!(u.front.neighbour(id, 3), id);
    }
    key(&mut p, 9);
    key(&mut p, 27);
    tap(&mut p, 1, 10.);
    start(&mut u, &mut p);
    modal(&mut u, 2);
    assert_eq!(u.input.focus, 21);
    assert_eq!(u.query(24, 0, 0), 20.);
    assert_eq!(u.query(23, 2, 0), 0.);
    p.events.push(Event::Remote(27, true));
    start(&mut u, &mut p);
    assert!(u.input.back);
    modal(&mut u, 1);
    assert_eq!(u.input.focus, 12);
    p.set_gamepad_button_down(1);
    start(&mut u, &mut p);
    assert_eq!(u.input.back_scope, 10);
    modal(&mut u, 0);
    assert_eq!(u.input.focus, 2);
}

#[test]
fn modal_suppresses_background_focus_hover_and_press_after_reparenting() {
    let (mut u, mut p) = (Ui::new(4, false), InputState::new());
    let active = FOCUSED | HOVERED | PRESSED;
    for pass in 0..3 {
        if pass == 1 {
            p.set_mouse_position(10., 10.);
            p.set_mouse_button_down(0);
        }
        start(&mut u, &mut p);
        // Keep the modal ID while moving the held control behind it. The
        // previous frame's hit must no longer decorate this control.
        if pass == 2 {
            widget(&mut u, 1, BUTTON);
        }
        u.declare(2, SCOPE, "", 0, focus::MODAL, 1., 0., 0., 0.);
        if pass < 2 {
            widget(&mut u, 1, BUTTON);
        } else {
            widget(&mut u, 3, BUTTON);
        }
        u.pop();
        publish(&mut u);
        let state = |id| u.front.nodes[u.front.index(id)].state & active;
        if pass == 1 {
            assert_eq!(state(1), active);
        } else if pass == 2 {
            assert_eq!(state(1), 0);
            assert_eq!(state(3), FOCUSED);
        }
    }
}

fn list(u: &mut Ui, count: usize) {
    let first = u.declare(1, LIST, "", 1, 0, count as f64, 0., 0., 20.) as usize;
    let end = u.query(27, 0, 0) as usize;
    for i in first..end {
        widget(u, 100 + i as u32, BUTTON);
    }
    u.pop();
    publish(u);
}
#[test]
fn virtual_list_cost_and_reveal() {
    for count in [50, 10000] {
        let (mut u, mut p) = (Ui::new(12, false), InputState::new());
        u.styles.push(Style {
            size: [200., 100.],
            ..Default::default()
        });
        start(&mut u, &mut p);
        list(&mut u, count);
        assert_eq!(u.front.count, 7);
        start(&mut u, &mut p);
        u.input.row = Some((1, count - 2));
        list(&mut u, count);
        assert_eq!(u.front.count, 8);
        let id = count as u32 + 98;
        assert_eq!(u.input.focus, id);
        assert_eq!(rect(&u, id).pos[1], 80.);
        key(&mut p, 257);
        start(&mut u, &mut p);
        list(&mut u, count);
        assert_eq!(u.input.focus, id + 1);
        assert_eq!(rect(&u, id + 1).pos[1], 80.);
    }
}
#[test]
fn drag_momentum_30_60_144_and_reduced_motion() {
    let simulate = |hz, reduced| {
        let (mut u, mut p) = (Ui::new(12, false), InputState::new());
        u.styles.push(Style {
            size: [200., 100.],
            ..Default::default()
        });
        start(&mut u, &mut p);
        list(&mut u, 10000);
        u.input.reduced = reduced;
        for (t, phase, y) in [
            (0., Phase::Down, 90.),
            (0.05, Phase::Move, 50.),
            (0.06, Phase::Up, 50.),
        ] {
            p.events.push_at(t, Event::Pointer(0, phase, [10., y]));
        }
        start(&mut u, &mut p);
        list(&mut u, 10000);
        assert_eq!(u.query(23, 104, 0), 0.);
        for _ in 0..hz {
            u.input.advance_scroll(&u.front, 1. / hz as f64);
        }
        u.input.motion(1).offset
    };
    for hz in [30, 60, 144] {
        assert!((simulate(hz, false) - (40. + 800. * (1. - (-6f64).exp()) / 6.)).abs() < 1e-8);
        assert_eq!(simulate(hz, true), 40.);
    }
}
#[test]
fn wheel_remainder_right_stick_and_raw_poll() {
    let (mut u, mut p) = (Ui::new(12, false), InputState::new());
    u.styles.push(Style {
        size: [200., 100.],
        ..Default::default()
    });
    start(&mut u, &mut p);
    list(&mut u, 10);
    u.input.reduced = true;
    p.accumulate_mouse_wheel(-4.);
    start(&mut u, &mut p);
    list(&mut u, 10);
    assert_eq!(u.front.nodes[1].scroll, 100.);
    assert_eq!(u.input.wheel, -44. / 36.);
    assert_eq!(p.consume_mouse_wheel(), -4.);
    p.set_gamepad_axis(3, -1.);
    start(&mut u, &mut p);
    list(&mut u, 10);
    assert_eq!(u.front.nodes[1].scroll, 88.);
}

fn seats(u: &mut Ui) {
    for j in 0..4 {
        let id = 10 * (j + 1);
        u.input.split[j].scope = id as u32;
        widget(u, id as u32, SCOPE);
        widget(u, id as u32 + 1, COLUMN);
        for k in 2..6 {
            widget(u, (id + k) as u32, BUTTON);
        }
        u.pop();
        u.pop();
    }
    publish(u);
}
#[test]
fn four_seats_repeat_disconnect_and_prompt_revision() {
    let (mut u, mut p) = (Ui::new(32, false), InputState::new());
    start(&mut u, &mut p);
    seats(&mut u);
    for i in 0..4 {
        for _ in 0..i {
            for b in [1 << 11, 0] {
                p.set_pad(
                    i,
                    Some(&PadFrame {
                        buttons: b,
                        ..Default::default()
                    }),
                );
            }
        }
    }
    start(&mut u, &mut p);
    seats(&mut u);
    for j in 0..4 {
        assert_eq!(u.query(25, j, 0), (12 + j * 11) as f64);
    }
    let rev = u.input.revision;
    p.set_pad(
        1,
        Some(&PadFrame {
            buttons: 1 | (1 << 11),
            kind: 3,
            ..Default::default()
        }),
    );
    start(&mut u, &mut p);
    seats(&mut u);
    assert!(u.input.revision > rev);
    assert_ne!(u.input.split[1].confirm, 0);
    p.set_pad(1, None);
    p.begin_frame();
    u.begin(metrics(), 0.5, &mut p);
    seats(&mut u);
    assert_eq!(u.input.split[1].confirm, 0);
    assert_eq!(u.query(25, 1, 0), 24.);
    assert_eq!(u.query(23, 24, 0), 0.);
}

#[test]
fn dropdown_selection_restore_and_cancel() {
    let (mut u, mut p) = (Ui::new(12, false), InputState::new());
    for pass in 0..5 {
        match pass {
            1 | 3 => key(&mut p, 265),
            2 => {
                key(&mut p, 9);
                key(&mut p, 265);
            }
            4 => key(&mut p, 27),
            _ => {}
        }
        start(&mut u, &mut p);
        let selected = widget(&mut u, 1, DROPDOWN);
        if pass == 2 {
            assert_eq!(selected, 1.);
        }
        if u.input.dropdown != 0 {
            u.declare(2, SCOPE, "", 0, 12, 3., 0., 1., 0.);
            for k in 0..2 {
                u.declare(3 + k, OPTION, "", 0, 0, k as f64, 1., 0., 0.);
            }
            u.pop();
        }
        publish(&mut u);
        assert_eq!(u.input.focus, if pass % 2 == 1 { 3 } else { 1 });
    }
}
#[test]
fn key_binding_next_key_pad_and_back() {
    let (mut u, mut p) = (Ui::new(2, false), InputState::new());
    for pass in 0..4 {
        if pass != 0 {
            key(&mut p, 265);
        }
        match pass {
            1 => key(&mut p, 88),
            2 => p.set_gamepad_button_down(3),
            3 => key(&mut p, 27),
            _ => {}
        }
        start(&mut u, &mut p);
        assert_eq!(widget(&mut u, 1, BINDING), [0., 88., 515., 0.][pass]);
        assert!(!u.input.back);
        assert_eq!(u.input.binding, 0);
        publish(&mut u);
    }
}

#[test]
fn remote_click_alias_and_release_only_activate_once() {
    let (mut u, mut p) = (Ui::new(4, false), InputState::new());
    start(&mut u, &mut p);
    widget(&mut u, 1, BUTTON);
    publish(&mut u);
    p.events.push(Event::Remote(265, true));
    p.set_pad(
        0,
        Some(&PadFrame {
            kind: 5,
            buttons: 1,
            ..Default::default()
        }),
    );
    start(&mut u, &mut p);
    assert_eq!(u.query(23, 1, 0), 1.);
    assert!(u.input.key(32) && u.input.key(265) && u.input.consumed(0, 0));
    widget(&mut u, 1, BUTTON);
    publish(&mut u);
    p.events.push(Event::Remote(265, false));
    p.set_pad(0, None);
    start(&mut u, &mut p);
    assert_eq!(u.query(23, 1, 0), 0.);
    assert_eq!(u.input.confirm, 0);
    assert_eq!(u.input.seat, None);
}
