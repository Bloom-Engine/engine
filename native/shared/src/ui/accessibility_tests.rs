//! The accessibility tree the UI tree produces, its identities, semantic
//! actions and the three separate focuses. GPU-free.
use super::*;
use crate::accessibility::*;
use crate::input_events::{Event, Phase};
use std::collections::HashMap;
use std::sync::Arc;

const CTX: u64 = 0x1_0000_0001;

/// Tall enough that a settings column fits without shrinking.
fn screen() -> Metrics {
    Metrics::new(
        [400, 1000],
        [600, 1500],
        [0.; 4],
        crate::device_class::DeviceClass::Desktop,
        false,
    )
}

fn ui(capacity: usize) -> Ui {
    let mut u = Ui::new(capacity, false);
    u.input.ax.context = CTX;
    u
}
/// One frame: poll `p`'s queued events, declare, publish.
fn frame(u: &mut Ui, p: &mut InputState, declare: impl FnOnce(&mut Ui)) {
    p.begin_frame();
    u.begin(screen(), 1. / 60., p);
    declare(u);
    u.end(&mut TextRenderer::new());
    assert_eq!(u.errors, 0);
}
fn w(u: &mut Ui, id: u32, role: u8, label: &str) -> f64 {
    u.declare(id, role, label, 0, 0, 0., 0., 1., 1.)
}
fn tree(u: &Ui) -> Vec<SemanticNode> {
    let mut out = Vec::new();
    u.front.project(&u.input.ax, &HashMap::new(), &mut out);
    out
}
fn key(u: &Ui, id: u32) -> NodeKey {
    let n = &u.front.nodes[u.front.index(id)];
    NodeKey {
        context: CTX,
        id,
        generation: n.generation,
    }
}
fn act(p: &mut InputState, target: NodeKey, operation: SemanticOperation) {
    p.events
        .push(Event::Semantic(SemanticAction { target, operation }));
}
fn ids(t: &[SemanticNode]) -> Vec<u32> {
    t.iter().map(|n| n.key.id).collect()
}

/// A settings screen: what is exposed, in which order, with which role,
/// label, value and state.
fn settings(u: &mut Ui, music: f64, subtitles: bool) -> f64 {
    u.declare(1, COLUMN, "", 0, 0, 0., 0., 0., 0.);
    w(u, 2, TEXT, "Settings");
    u.accessibility(2, "", "", "", AX_HEADER);
    let music = u.declare(3, SLIDER, "Music", 0, 0, music, 0., 100., 5.);
    u.accessibility(3, "", &format!("{music}%"), "", 0);
    u.declare(
        4,
        TOGGLE,
        "Subtitles",
        0,
        0,
        subtitles as u8 as f64,
        0.,
        1.,
        1.,
    );
    u.accessibility(4, "", "", "Shows dialogue text", 0);
    u.declare(5, TOGGLE, "Vibration", 0, 0, 0., 0., 1., 1.);
    u.accessibility(5, "", "", "", AX_CHECKBOX);
    w(u, 6, IMAGE, ""); // no alternative text: omitted
    u.declare(7, IMAGE, "Coast", 0, 0, 3., 0., 0., 0.);
    w(u, 8, TEXT, "~~~");
    u.accessibility(8, "", "", "", AX_DECORATIVE);
    u.declare(9, BUTTON, "Hidden", 0, HIDDEN, 0., 0., 0., 0.);
    u.declare(10, BUTTON, "Online", 0, DISABLED, 0., 0., 0., 0.);
    u.declare(11, PROGRESS, "Saving", 0, 0, 0.25, 0., 1., 0.);
    u.declare(12, BINDING, "Jump", 0, 0, 32., 0., 575., 0.);
    u.declare(13, DROPDOWN, "Text size", 0, 0, 1., 0., 0., 0.);
    u.declare(14, ROW, "Controls", 0, 0, 0., 0., 0., 0.);
    w(u, 15, BUTTON, "Back");
    u.accessibility(15, "Back to the game", "", "", 0);
    u.pop();
    u.pop();
    music
}

#[test]
fn roles_labels_values_states_and_order() {
    let (mut u, mut p) = (ui(16), InputState::new());
    frame(&mut u, &mut p, |u| {
        settings(u, 45., true);
    });
    let t = tree(&u);
    assert_eq!(ids(&t), [2, 3, 4, 5, 7, 10, 11, 12, 13, 14, 15]);
    let role = |id| t.iter().find(|n| n.key.id == id).unwrap();
    let roles: Vec<AxRole> = t.iter().map(|n| n.role).collect();
    use AxRole::*;
    assert_eq!(
        roles,
        [
            Text, Slider, Toggle, Checkbox, Image, Button, Progress, KeyBinding, Dropdown, Group,
            Button
        ]
    );
    assert_eq!(role(2).flags & AX_HEADER, AX_HEADER);
    assert_eq!(&*role(2).label, "Settings");
    // The game's value replaces the default; the default is the number.
    assert_eq!(role(3).value.as_deref(), Some("45%"));
    assert_eq!(role(3).actions & (ACTION_INCREMENT | ACTION_DECREMENT), 24);
    assert_eq!(role(4).state & AX_SELECTED, AX_SELECTED);
    assert_eq!(role(4).hint.as_deref(), Some("Shows dialogue text"));
    assert_eq!(role(5).state & AX_SELECTED, 0);
    assert_eq!(&*role(7).label, "Coast");
    // A texture handle, a key code and a dropdown index are never spoken.
    for id in [7, 12, 13] {
        assert_eq!(role(id).value_text(), None);
    }
    assert_eq!(role(11).value_text().as_deref(), Some("25%"));
    // Disabled: exposed, no actions.
    assert_eq!(
        (role(10).state & AX_DISABLED, role(10).actions),
        (AX_DISABLED, 0)
    );
    // A labelled row is a group around its children; the override replaces the label.
    assert_eq!(role(15).parent, Some(key(&u, 14)));
    assert_eq!(&*role(15).label, "Back to the game");
    assert!(role(3).parent.is_none());
    // Metadata belongs to one declaration: undeclared next frame, it is gone.
    frame(&mut u, &mut p, |u| {
        w(u, 2, TEXT, "Settings");
    });
    assert_eq!(tree(&u)[0].flags, 0);
    // Metadata for an undeclared id is a declaration error.
    p.begin_frame();
    u.begin(screen(), 0., &mut p);
    u.accessibility(99, "x", "", "", 0);
    assert_eq!(u.errors, 1);
}

#[test]
fn identity_survives_reorder_and_changes_on_reuse() {
    let (mut u, mut p) = (ui(8), InputState::new());
    let order = |u: &mut Ui, ids: &[u32]| {
        for &id in ids {
            w(u, id, BUTTON, "b");
        }
    };
    frame(&mut u, &mut p, |u| order(u, &[1, 2, 3]));
    let first: Vec<NodeKey> = [1, 2, 3].map(|id| key(&u, id)).to_vec();
    assert!(first.iter().all(|k| k.generation != 0));
    // Reordered, relabelled, moved: the same nodes.
    frame(&mut u, &mut p, |u| {
        u.declare(9, COLUMN, "", 0, 0, 0., 0., 0., 0.);
        order(u, &[3, 1]);
        u.declare(2, BUTTON, "renamed", 0, 0, 0., 0., 0., 0.);
        u.pop();
    });
    assert_eq!([1, 2, 3].map(|id| key(&u, id)).to_vec(), first);
    assert_eq!(ids(&tree(&u)), [3, 1, 2]);
    // Omitted for one frame, then back: a new node to a screen reader.
    frame(&mut u, &mut p, |u| order(u, &[1, 3]));
    frame(&mut u, &mut p, |u| order(u, &[1, 2, 3]));
    assert_ne!(key(&u, 2), first[1]);
    assert_eq!(key(&u, 1), first[0]);
    // Another role under the same id: new.
    frame(&mut u, &mut p, |u| {
        w(u, 1, TOGGLE, "b");
    });
    assert_ne!(key(&u, 1), first[0]);
}

#[test]
fn stale_or_foreign_actions_are_rejected_never_retargeted() {
    let (mut u, mut p) = (ui(8), InputState::new());
    frame(&mut u, &mut p, |u| {
        w(u, 5, BUTTON, "Delete save");
    });
    let old = key(&u, 5);
    // The screen changes: id 5 now names another button.
    frame(&mut u, &mut p, |_| {});
    frame(&mut u, &mut p, |u| {
        w(u, 5, BUTTON, "Continue");
    });
    act(&mut p, old, SemanticOperation::Activate);
    act(
        &mut p,
        NodeKey {
            context: CTX + 1,
            ..key(&u, 5)
        },
        SemanticOperation::Activate,
    );
    act(
        &mut p,
        NodeKey {
            id: 77,
            ..key(&u, 5)
        },
        SemanticOperation::Activate,
    );
    let mut clicked = 0.;
    frame(&mut u, &mut p, |u| clicked = w(u, 5, BUTTON, "Continue"));
    assert_eq!(clicked, 0.);
    assert_eq!((u.input.ax.accepted, u.input.ax.rejected), (0, 3));
    // The current key works, exactly once.
    act(&mut p, key(&u, 5), SemanticOperation::Activate);
    frame(&mut u, &mut p, |u| clicked = w(u, 5, BUTTON, "Continue"));
    assert_eq!(clicked, 1.);
    frame(&mut u, &mut p, |u| clicked = w(u, 5, BUTTON, "Continue"));
    assert_eq!(clicked, 0.);
    // Hidden, disabled or behind a modal: refused.
    for flags in [HIDDEN, DISABLED] {
        frame(&mut u, &mut p, |u| {
            u.declare(6, BUTTON, "x", 0, flags, 0., 0., 0., 0.);
        });
        act(&mut p, key(&u, 6), SemanticOperation::Activate);
        frame(&mut u, &mut p, |u| {
            clicked = u.declare(6, BUTTON, "x", 0, flags, 0., 0., 0., 0.)
        });
        assert_eq!(clicked, 0.);
    }
    let modal = |u: &mut Ui| {
        let c = w(u, 6, BUTTON, "behind");
        u.declare(7, SCOPE, "", 0, focus::MODAL, 0., 0., 0., 0.);
        w(u, 8, BUTTON, "OK");
        u.pop();
        c
    };
    frame(&mut u, &mut p, |u| {
        modal(u);
    });
    act(&mut p, key(&u, 6), SemanticOperation::Activate);
    frame(&mut u, &mut p, |u| clicked = modal(u));
    assert_eq!(clicked, 0.);
    assert_eq!(ids(&tree(&u)), [8]);
}

#[test]
fn slider_operations_apply_in_arrival_order() {
    let (mut u, mut p) = (ui(4), InputState::new());
    let slider = |u: &mut Ui, v: f64| u.declare(3, SLIDER, "Music", 0, 0, v, 0., 100., 5.);
    let mut v = 50.;
    frame(&mut u, &mut p, |u| v = slider(u, v));
    let k = key(&u, 3);
    // Two actions in one batch both apply.
    act(&mut p, k, SemanticOperation::Increment);
    act(&mut p, k, SemanticOperation::Increment);
    frame(&mut u, &mut p, |u| v = slider(u, v));
    assert_eq!(v, 60.);
    // Increment then set: the set wins. Set then increment: one step above it.
    act(&mut p, k, SemanticOperation::Increment);
    act(&mut p, k, SemanticOperation::SetValue(21.));
    frame(&mut u, &mut p, |u| v = slider(u, v));
    assert_eq!(v, 20.);
    act(&mut p, k, SemanticOperation::SetValue(21.));
    act(&mut p, k, SemanticOperation::Increment);
    frame(&mut u, &mut p, |u| v = slider(u, v));
    assert_eq!(v, 25.);
    // Clamped at each step: max, then down one.
    act(&mut p, k, SemanticOperation::SetValue(1e9));
    act(&mut p, k, SemanticOperation::Increment);
    act(&mut p, k, SemanticOperation::Decrement);
    frame(&mut u, &mut p, |u| v = slider(u, v));
    assert_eq!(v, 95.);
    // Non-finite values are refused.
    act(&mut p, k, SemanticOperation::SetValue(f64::NAN));
    frame(&mut u, &mut p, |u| v = slider(u, v));
    assert_eq!(v, 95.);
    // A controller step then a screen reader step, and a pointer drag in
    // between, in the order they arrived.
    u.input.set_focus(3);
    let track = u.front.nodes[u.front.index(3)].track();
    let y = (track.pos[1] + track.size[1] * 0.5) as f64;
    p.set_key_down(258);
    p.set_key_up(258);
    p.pointer(0, Phase::Down, track.pos[0] as f64, y);
    p.pointer(0, Phase::Up, track.pos[0] as f64, y);
    act(&mut p, k, SemanticOperation::Increment);
    frame(&mut u, &mut p, |u| v = slider(u, v));
    assert_eq!(v, 5.);
}

#[test]
fn accessibility_focus_never_moves_the_controller_focus_or_seats() {
    let (mut u, mut p) = (ui(8), InputState::new());
    let screen = |u: &mut Ui| {
        u.declare(9, COLUMN, "", 0, 0, 0., 0., 0., 0.);
        for id in 1..=3 {
            w(u, id, BUTTON, "b");
        }
        u.pop();
    };
    frame(&mut u, &mut p, screen);
    u.input.set_focus(1);
    frame(&mut u, &mut p, screen);
    let seats_before: Vec<u32> = u.input.split.iter().map(|s| s.focus).collect();
    act(&mut p, key(&u, 3), SemanticOperation::FocusGained);
    frame(&mut u, &mut p, screen);
    assert_eq!(u.input.focus, 1);
    assert_eq!(u.query(9, 0, 0), 1.);
    assert_eq!(u.query(50, 0, 0), 3.);
    assert_eq!(u.input.seat, None);
    assert_eq!(
        u.input.split.iter().map(|s| s.focus).collect::<Vec<_>>(),
        seats_before
    );
    // Field 49 marks it; field 48 is the generation (semantic indices).
    let at = |u: &Ui, id| u.front.index(id) - 1;
    assert_eq!(u.query(49, at(&u, 3), 0), 1.);
    assert_eq!(u.query(49, at(&u, 1), 0), 0.);
    assert_eq!(u.query(48, at(&u, 3), 0), key(&u, 3).generation as f64);
    // The controller moves on; the screen reader's focus stays.
    p.set_key_down(257);
    p.set_key_up(257);
    frame(&mut u, &mut p, screen);
    assert_eq!(u.input.focus, 2);
    assert_eq!(u.query(50, 0, 0), 3.);
    // Activation goes to the target, not to the controller focus.
    act(&mut p, key(&u, 1), SemanticOperation::Activate);
    let mut clicks = [0.; 3];
    frame(&mut u, &mut p, |u| {
        u.declare(9, COLUMN, "", 0, 0, 0., 0., 0., 0.);
        for id in 1..=3 {
            clicks[id as usize - 1] = w(u, id, BUTTON, "b");
        }
        u.pop();
    });
    assert_eq!(clicks, [1., 0., 0.]);
    // Losing it clears it; losing another node's does not.
    act(&mut p, key(&u, 2), SemanticOperation::FocusLost);
    frame(&mut u, &mut p, screen);
    assert_eq!(u.query(50, 0, 0), 3.);
    act(&mut p, key(&u, 3), SemanticOperation::FocusLost);
    frame(&mut u, &mut p, screen);
    assert_eq!(u.query(50, 0, 0), 0.);
}

/// Three buttons in a column, the controller focus on the first.
fn ring_screen(u: &mut Ui) {
    u.declare(9, COLUMN, "", 0, 0, 0., 0., 0., 0.);
    for id in 1..=3 {
        w(u, id, BUTTON, "b");
    }
    u.pop();
}
fn ring_ui(reader: bool) -> (Ui, InputState) {
    let (mut u, mut p) = (ui(8), InputState::new());
    u.input.ax.reader = reader;
    frame(&mut u, &mut p, ring_screen);
    u.input.set_focus(1);
    frame(&mut u, &mut p, ring_screen);
    (u, p)
}

#[test]
fn ring_hides_while_a_screen_reader_drives_and_returns_when_it_stops() {
    let (mut u, mut p) = ring_ui(false);
    assert!(u.input.ax.ring_shown());
    // Navigation before the reader starts does not count.
    p.set_key_down(257);
    p.set_key_up(257);
    frame(&mut u, &mut p, ring_screen);
    assert_eq!(u.input.focus, 2);
    u.input.ax.reader = true;
    frame(&mut u, &mut p, ring_screen);
    assert!(!u.input.ax.ring_shown());
    act(&mut p, key(&u, 3), SemanticOperation::FocusGained);
    frame(&mut u, &mut p, ring_screen);
    assert!(!u.input.ax.ring_shown());
    // Only the drawing changes: the focus and its published state stay.
    assert_eq!(u.query(9, 0, 0), 2.);
    assert_ne!(tree(&u)[1].state & AX_UI_FOCUSED, 0);
    u.input.ax.reader = false;
    frame(&mut u, &mut p, ring_screen);
    assert!(u.input.ax.ring_shown());
    // Started again: hidden again.
    u.input.ax.reader = true;
    frame(&mut u, &mut p, ring_screen);
    assert!(!u.input.ax.ring_shown());
}

#[test]
fn ring_returns_for_keys_and_pads_beside_a_screen_reader() {
    type Send = fn(&mut InputState);
    let sources: [Send; 3] = [
        |p| p.set_key_down(257),
        |p| p.events.push(Event::Button(0, 11, true)),
        |p| p.events.push(Event::Axis(0, 1, 1.)),
    ];
    for send in sources {
        let (mut u, mut p) = ring_ui(true);
        assert!(!u.input.ax.ring_shown());
        send(&mut p);
        frame(&mut u, &mut p, ring_screen);
        assert_eq!(u.input.focus, 2);
        assert!(u.input.ax.ring_shown());
        // It stays without further input, until the reader moves again.
        frame(&mut u, &mut p, ring_screen);
        assert!(u.input.ax.ring_shown());
        act(&mut p, key(&u, 3), SemanticOperation::FocusGained);
        frame(&mut u, &mut p, ring_screen);
        assert!(!u.input.ax.ring_shown());
    }
    // A key the UI does not take (gameplay), a small stick drift and a
    // pointer do not bring it back.
    let (mut u, mut p) = ring_ui(true);
    p.set_key_down(87);
    p.events.push(Event::Axis(0, 1, 0.2));
    p.events.push(Event::Pointer(
        crate::input_events::MOUSE,
        Phase::Move,
        [1., 1.],
    ));
    frame(&mut u, &mut p, ring_screen);
    assert!(!u.input.ax.ring_shown());
}

#[test]
fn ring_survives_the_readers_echo_of_a_modal_opened_with_a_pad() {
    let (mut u, mut p) = ring_ui(true);
    let modal = |u: &mut Ui| {
        ring_screen(u);
        u.declare(20, SCOPE, "", 0, focus::MODAL, 0., 0., 0., 0.);
        w(u, 21, BUTTON, "Yes");
        w(u, 22, BUTTON, "No");
        u.pop();
    };
    p.events.push(Event::Button(0, BUTTON_SOUTH, true));
    frame(&mut u, &mut p, modal);
    assert_eq!(u.query(50, 0, 0), 21.);
    // The bridge reports the focus the UI gave it.
    act(&mut p, key(&u, 21), SemanticOperation::FocusGained);
    frame(&mut u, &mut p, modal);
    assert!(u.input.ax.ring_shown());
    // A refused action changes nothing; the person's own swipe hides it.
    act(&mut p, key(&u, 1), SemanticOperation::Activate);
    frame(&mut u, &mut p, modal);
    assert!(u.input.ax.ring_shown());
    act(&mut p, key(&u, 22), SemanticOperation::FocusGained);
    frame(&mut u, &mut p, modal);
    assert!(!u.input.ax.ring_shown());
}

#[test]
fn modal_saves_and_restores_accessibility_focus_nested() {
    let (mut u, mut p) = (ui(12), InputState::new());
    let screen = |u: &mut Ui, modals: u8| {
        for id in 1..=3 {
            w(u, id, BUTTON, "b");
        }
        if modals >= 1 {
            u.declare(
                10,
                SCOPE,
                "",
                0,
                focus::MODAL | focus::RESTORE,
                0.,
                0.,
                0.,
                0.,
            );
            w(u, 11, BUTTON, "Yes");
            w(u, 12, BUTTON, "No");
            if modals >= 2 {
                u.declare(20, SCOPE, "", 0, focus::MODAL, 22., 0., 0., 0.);
                w(u, 21, BUTTON, "Sure?");
                w(u, 22, BUTTON, "Cancel");
                u.pop();
            }
            u.pop();
        }
    };
    frame(&mut u, &mut p, |u| screen(u, 0));
    act(&mut p, key(&u, 2), SemanticOperation::FocusGained);
    frame(&mut u, &mut p, |u| screen(u, 0));
    assert_eq!(u.query(50, 0, 0), 2.);
    let serial = u.input.ax.serial;
    // Open: into the modal's default.
    frame(&mut u, &mut p, |u| screen(u, 1));
    assert_eq!(u.query(50, 0, 0), 11.);
    assert!(u.input.ax.serial > serial);
    act(&mut p, key(&u, 12), SemanticOperation::FocusGained);
    frame(&mut u, &mut p, |u| screen(u, 1));
    // A second modal on top, at its default (22); closing it returns to 12.
    frame(&mut u, &mut p, |u| screen(u, 2));
    assert_eq!(u.query(50, 0, 0), 22.);
    frame(&mut u, &mut p, |u| screen(u, 1));
    assert_eq!(u.query(50, 0, 0), 12.);
    // Closing the first returns to 2, independently of the controller restore.
    u.input.set_focus(1);
    frame(&mut u, &mut p, |u| screen(u, 0));
    assert_eq!(u.query(50, 0, 0), 2.);
    // Saved node gone meanwhile: the first node instead.
    frame(&mut u, &mut p, |u| screen(u, 1));
    frame(&mut u, &mut p, |u| {
        w(u, 3, BUTTON, "b");
    });
    assert_eq!(u.query(50, 0, 0), 3.);
}

#[test]
fn removed_focus_moves_to_the_next_survivor_and_requests_apply() {
    let (mut u, mut p) = (ui(8), InputState::new());
    let list = |u: &mut Ui, ids: &[u32]| {
        u.declare(9, COLUMN, "", 0, 0, 0., 0., 0., 0.);
        for &id in ids {
            w(u, id, BUTTON, "b");
        }
        u.pop();
    };
    frame(&mut u, &mut p, |u| list(u, &[1, 2, 3, 4]));
    act(&mut p, key(&u, 2), SemanticOperation::FocusGained);
    frame(&mut u, &mut p, |u| list(u, &[1, 2, 3, 4]));
    let serial = u.input.ax.serial;
    frame(&mut u, &mut p, |u| list(u, &[1, 3, 4]));
    assert_eq!(u.query(50, 0, 0), 3.);
    assert_eq!(u.input.ax.serial, serial + 1);
    // Everything after it gone too: the first node.
    frame(&mut u, &mut p, |u| list(u, &[1]));
    assert_eq!(u.query(50, 0, 0), 1.);
    // An explicit request, for a node declared this frame.
    p.begin_frame();
    u.begin(screen(), 0., &mut p);
    list(&mut u, &[1, 5]);
    u.input.ax.request = 5;
    u.end(&mut TextRenderer::new());
    assert_eq!(u.query(50, 0, 0), 5.);
    // A request for a node that is not exposed is dropped.
    p.begin_frame();
    u.begin(screen(), 0., &mut p);
    list(&mut u, &[1, 5]);
    u.input.ax.request = 9;
    u.end(&mut TextRenderer::new());
    assert_eq!(u.query(50, 0, 0), 5.);
}

#[test]
fn clipping_scroll_reveal_and_virtual_list_paging() {
    let (mut u, mut p) = (ui(64), InputState::new());
    let screen = |u: &mut Ui| {
        let tall = u.style(0, 0, 0.) as usize;
        u.style(tall, 2, 100.);
        u.declare(1, SCROLL, "", tall, 0, 0., 0., 0., 0.);
        for id in 10..16 {
            w(u, id, BUTTON, "row");
        }
        u.pop();
        let clipped = u.style(0, 0, 0.) as usize;
        u.style(clipped, 2, 20.);
        u.style(clipped, 22, 1.);
        // Fixed heights: a column shrinks flexible children to fit.
        let fixed = u.style(0, 0, 0.) as usize;
        u.style(fixed, 2, 46.);
        u.declare(2, COLUMN, "", clipped, 0, 0., 0., 0., 0.);
        u.declare(20, TEXT, "under the fold", fixed, 0, 0., 0., 0., 0.);
        u.declare(21, BUTTON, "cut off", fixed, 0, 0., 0., 0., 0.);
        u.pop();
    };
    frame(&mut u, &mut p, screen);
    let t = tree(&u);
    let get = |t: &[SemanticNode], id| t.iter().find(|n| n.key.id == id).cloned();
    // The scroll view is exposed with its rows; rows past its bottom are
    // offscreen but reachable; content clipped outside a scroll view is not.
    assert_eq!(get(&t, 1).unwrap().role, AxRole::ScrollArea);
    assert!(get(&t, 21).is_none());
    assert_eq!(get(&t, 10).unwrap().state & AX_OFFSCREEN, 0);
    let last = get(&t, 15).unwrap();
    assert_eq!(last.state & AX_OFFSCREEN, AX_OFFSCREEN);
    assert_eq!(last.scroller, Some(key(&u, 1)));
    assert!(last.visible.is_empty() && !last.frame().is_empty());
    // Focusing an offscreen row scrolls it into view.
    act(&mut p, key(&u, 15), SemanticOperation::FocusGained);
    frame(&mut u, &mut p, screen);
    let t = tree(&u);
    assert_eq!(get(&t, 15).unwrap().state & AX_OFFSCREEN, 0);
    assert!(get(&t, 1).unwrap().scroll > 0.);

    // A virtual list of 10,000 rows exposes only the instantiated rows and
    // pages through the rest.
    let (mut u, mut p) = (ui(64), InputState::new());
    let list = |u: &mut Ui| {
        let s = u.style(0, 0, 0.) as usize;
        u.style(s, 2, 200.);
        let first = u.declare(1, LIST, "Saves", s, 0, 10_000., 0., 0., 40.) as u32;
        let mut row = first;
        while (row as f64) < u.query(27, 0, 0) {
            w(u, 100 + row, BUTTON, "save");
            row += 1;
        }
        u.pop();
    };
    frame(&mut u, &mut p, list);
    frame(&mut u, &mut p, list);
    let t = tree(&u);
    assert!(t.len() < 12, "{}", t.len());
    assert_eq!(t[0].role, AxRole::ScrollArea);
    assert_eq!(&*t[0].label, "Saves");
    assert!(t.iter().any(|n| n.key.id == 100));
    act(&mut p, key(&u, 1), SemanticOperation::Scroll(1.));
    frame(&mut u, &mut p, list);
    frame(&mut u, &mut p, list);
    let t = tree(&u);
    assert!(!t.iter().any(|n| n.key.id == 100));
    assert!(t.iter().any(|n| n.key.id == 105), "{:?}", ids(&t));
    assert_eq!(u.front.nodes[u.front.index(1)].scroll, 200.);
}

#[test]
fn one_back_for_menu_and_escape_together() {
    let (mut u, mut p) = (ui(4), InputState::new());
    frame(&mut u, &mut p, |u| {
        w(u, 1, BUTTON, "b");
    });
    u.input.set_focus(1);
    let k = key(&u, 1);
    let backs = |u: &mut Ui, p: &mut InputState, events: &[(f64, Event)]| {
        for &(t, e) in events {
            p.events.push_at(t, e);
        }
        frame(u, p, |u| {
            w(u, 1, BUTTON, "b");
        });
        u.input.back
    };
    let escape = Event::Semantic(SemanticAction {
        target: k,
        operation: SemanticOperation::Escape,
    });
    // The remote's Menu and VoiceOver's Escape for the same press: one Back.
    let n = u.input.ax.accepted;
    assert!(backs(
        &mut u,
        &mut p,
        &[(10., Event::Remote(27, true)), (10.1, escape)]
    ));
    assert_eq!(u.input.ax.accepted, n + 1);
    p.events.push_at(10.2, Event::Remote(27, false));
    // Escape first, then the key: still one (the key is not a second Back).
    u.input.back = false;
    assert!(backs(
        &mut u,
        &mut p,
        &[(20., escape), (20.05, Event::Back)]
    ));
    assert_eq!(u.input.back_scope, 0);
    // Apart in time: each is its own Back.
    assert!(backs(&mut u, &mut p, &[(30., escape)]));
    assert!(backs(&mut u, &mut p, &[(31., escape)]));
}

#[test]
fn window_snapshot_draw_order_top_modal_and_no_republish() {
    let mut uis = crate::handles::HandleRegistry::<Ui>::default();
    let (a, b) = (uis.alloc(Ui::new(8, false)), uis.alloc(Ui::new(8, false)));
    for h in [a, b] {
        uis.get_mut(h).unwrap().input.ax.context = h as u64;
    }
    let mailbox = Mailbox::default();
    let epoch = mailbox.attach(None);
    let mut publisher = AxPublisher::default();
    let mut p = InputState::new();
    let mut run = |uis: &mut crate::handles::HandleRegistry<Ui>, modal: bool, drawn: &[f64]| {
        p.begin_frame();
        for (h, first) in [(a, 1), (b, 50)] {
            let Some(u) = uis.get_mut(h) else { continue };
            u.begin(screen(), 0., &mut p);
            w(u, first, BUTTON, "x");
            if modal && h == a {
                u.declare(first + 1, SCOPE, "", 0, focus::MODAL, 0., 0., 0., 0.);
                w(u, first + 2, BUTTON, "OK");
                u.pop();
            }
            u.end(&mut TextRenderer::new());
        }
        for &h in drawn {
            publisher.presented(h);
        }
        publisher.end_frame(uis, &mailbox)
    };
    // Draw order b, a: b's node reads first.
    assert!(run(&mut uis, false, &[b, a]));
    let s = mailbox.take(epoch).unwrap().snapshot.unwrap();
    assert_eq!(ids(&s.nodes), [50, 1]);
    assert_eq!(s.logical, [400., 1000.]);
    // Unchanged: nothing published, nothing allocated for a snapshot.
    assert!(!run(&mut uis, false, &[b, a]));
    assert!(mailbox.take(epoch).unwrap().snapshot.is_none());
    // A modal in a drawn context hides every other context.
    assert!(run(&mut uis, true, &[b, a]));
    let s = mailbox.take(epoch).unwrap().snapshot.unwrap();
    assert_eq!(ids(&s.nodes), [3]);
    assert_eq!(s.modal.map(|m| m.id), Some(2));
    assert_eq!(s.focus.map(|m| m.id), Some(3));
    // Only presented contexts: a not drawn, then nothing drawn.
    assert!(run(&mut uis, false, &[b]));
    assert_eq!(
        ids(&mailbox.take(epoch).unwrap().snapshot.unwrap().nodes),
        [50]
    );
    assert!(run(&mut uis, false, &[]));
    assert!(mailbox
        .take(epoch)
        .unwrap()
        .snapshot
        .unwrap()
        .nodes
        .is_empty());
    // A destroyed context disappears even if the game still draws its handle.
    uis.free(b);
    assert!(run(&mut uis, false, &[b, a]));
    assert_eq!(
        ids(&mailbox.take(epoch).unwrap().snapshot.unwrap().nodes),
        [1]
    );
    // Detached: no projection at all.
    mailbox.detach(epoch);
    assert!(!run(&mut uis, true, &[a]));
}

/// What a bridge does with the snapshots: its focus follows the game's
/// (requests, replacements, modal moves) and the game's follows its
/// (VoiceOver moving), without echoing a move back.
#[test]
fn focus_moves_stay_in_step_between_game_and_bridge() {
    let mut uis = crate::handles::HandleRegistry::<Ui>::default();
    let h = uis.alloc(Ui::new(16, false));
    uis.get_mut(h).unwrap().input.ax.context = h as u64;
    let mailbox = Mailbox::default();
    let epoch = mailbox.attach(None);
    let mut publisher = AxPublisher::default();
    let mut p = InputState::new();
    // The bridge's state: what it applied and where VoiceOver's cursor is.
    #[derive(Default)]
    struct Sim {
        applied: Option<Arc<WindowSnapshot>>,
        cursor: Option<NodeKey>,
    }
    let mut sim = Sim::default();
    let mut frame = |uis: &mut crate::handles::HandleRegistry<Ui>,
                     sim: &mut Sim,
                     p: &mut InputState,
                     ids: &[u32],
                     modal: bool,
                     request: u32| {
        p.begin_frame();
        let u = uis.get_mut(h).unwrap();
        u.begin(screen(), 0., p);
        for &id in ids {
            w(u, id, BUTTON, "b");
        }
        if modal {
            u.declare(
                30,
                SCOPE,
                "",
                0,
                focus::MODAL | focus::RESTORE,
                0.,
                0.,
                0.,
                0.,
            );
            w(u, 31, BUTTON, "OK");
            u.pop();
        }
        if request != 0 {
            u.input.ax.request = request;
        }
        u.end(&mut TextRenderer::new());
        publisher.presented(h);
        publisher.end_frame(uis, &mailbox);
        let Some(s) = mailbox.take(epoch).unwrap().snapshot else {
            return;
        };
        let plan = plan(sim.applied.as_deref(), &s);
        // A notification with a destination moves VoiceOver there; VoiceOver
        // then reports the focus it took, as UIKit's callback would.
        if let Some(Some(to)) = plan.screen_changed.or(plan.layout_changed) {
            if sim.cursor != Some(to) {
                sim.cursor = Some(to);
                p.events.push(Event::Semantic(SemanticAction {
                    target: to,
                    operation: SemanticOperation::FocusGained,
                }));
            }
        }
        sim.applied = Some(s);
    };
    let game =
        |uis: &crate::handles::HandleRegistry<Ui>| uis.get(h).unwrap().query(50, 0, 0) as u32;
    // First screen: VoiceOver starts at the first node and the game learns it.
    frame(&mut uis, &mut sim, &mut p, &[1, 2, 3], false, 0);
    frame(&mut uis, &mut sim, &mut p, &[1, 2, 3], false, 0);
    assert_eq!((sim.cursor.map(|c| c.id), game(&uis)), (Some(1), 1));
    // The user swipes to 3 (VoiceOver moves, the game follows; no notification back).
    let k3 = sim.applied.as_ref().unwrap().nodes[2].key;
    sim.cursor = Some(k3);
    p.events.push(Event::Semantic(SemanticAction {
        target: k3,
        operation: SemanticOperation::FocusGained,
    }));
    frame(&mut uis, &mut sim, &mut p, &[1, 2, 3], false, 0);
    assert_eq!(game(&uis), 3);
    let publication = sim.applied.as_ref().unwrap().publication;
    frame(&mut uis, &mut sim, &mut p, &[1, 2, 3], false, 0);
    assert_eq!(sim.applied.as_ref().unwrap().publication, publication);
    // The game asks for 2.
    frame(&mut uis, &mut sim, &mut p, &[1, 2, 3], false, 2);
    assert_eq!((sim.cursor.map(|c| c.id), game(&uis)), (Some(2), 2));
    // 2 goes away: both move to 3.
    frame(&mut uis, &mut sim, &mut p, &[1, 3], false, 0);
    frame(&mut uis, &mut sim, &mut p, &[1, 3], false, 0);
    assert_eq!((sim.cursor.map(|c| c.id), game(&uis)), (Some(3), 3));
    // A modal opens: both inside it; it closes: both back on 3.
    frame(&mut uis, &mut sim, &mut p, &[1, 3], true, 0);
    frame(&mut uis, &mut sim, &mut p, &[1, 3], true, 0);
    assert_eq!((sim.cursor.map(|c| c.id), game(&uis)), (Some(31), 31));
    frame(&mut uis, &mut sim, &mut p, &[1, 3], false, 0);
    frame(&mut uis, &mut sim, &mut p, &[1, 3], false, 0);
    assert_eq!((sim.cursor.map(|c| c.id), game(&uis)), (Some(3), 3));
    // The controller focus never followed any of it.
    assert_eq!(uis.get(h).unwrap().query(9, 0, 0), 1.);
}
