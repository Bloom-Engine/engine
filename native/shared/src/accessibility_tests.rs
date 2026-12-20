use super::*;
use std::sync::atomic::AtomicUsize;

fn key(id: u32) -> NodeKey {
    NodeKey {
        context: 7,
        id,
        generation: id as u64,
    }
}

fn node(id: u32, role: AxRole) -> SemanticNode {
    SemanticNode {
        key: key(id),
        parent: None,
        scroller: None,
        role,
        label: Arc::from(format!("n{id}")),
        value: None,
        hint: None,
        flags: 0,
        state: 0,
        actions: 0,
        number: 0.,
        min: 0.,
        max: 1.,
        step: 0.,
        bounds: AxRect {
            x: 0.,
            y: id as f32 * 10.,
            w: 100.,
            h: 10.,
        },
        visible: AxRect::default(),
        scroll: 0.,
        scroll_max: 0.,
    }
}

fn snap(nodes: Vec<SemanticNode>) -> WindowSnapshot {
    WindowSnapshot {
        publication: 1,
        logical: [400., 300.],
        nodes,
        ..Default::default()
    }
}

#[test]
fn plan_first_screen_value_only_layout_and_modal() {
    let a = snap(vec![node(1, AxRole::Button), node(2, AxRole::Slider)]);
    // First screen: one screen change, to the first element.
    let p = plan(None, &a);
    assert_eq!(p.screen_changed, Some(Some(key(1))));
    assert_eq!(p.inserted, [key(1), key(2)]);
    assert!(p.layout_changed.is_none());
    // Unchanged: nothing at all.
    assert_eq!(plan(Some(&a), &a), Plan::default());
    // A value: updated in place, no structural notification.
    let mut b = a.clone();
    b.nodes[1].number = 0.5;
    let p = plan(Some(&a), &b);
    assert_eq!(p.values, [key(2)]);
    assert!(p.updated.is_empty() && p.screen_changed.is_none() && p.layout_changed.is_none());
    // A label: updated in place, still no notification.
    b.nodes[0].label = Arc::from("Play");
    let p = plan(Some(&a), &b);
    assert_eq!(p.updated, [key(1)]);
    assert!(p.layout_changed.is_none());
    // An element appears: one layout change.
    let mut c = b.clone();
    c.nodes.push(node(3, AxRole::Text));
    let p = plan(Some(&b), &c);
    assert_eq!(
        (p.inserted.as_slice(), p.order_changed),
        (&[key(3)][..], true)
    );
    assert_eq!(p.layout_changed, Some(None));
    // A modal opens: one screen change to the game's focus, no layout change.
    let mut d = snap(vec![node(9, AxRole::Button)]);
    d.modal = Some(key(8));
    d.focus = Some(key(9));
    d.focus_serial = 1;
    let p = plan(Some(&c), &d);
    assert_eq!(p.screen_changed, Some(Some(key(9))));
    assert!(p.layout_changed.is_none());
    assert_eq!(p.removed, [key(1), key(2), key(3)]);
    // The UI goes away: a screen change with no destination.
    assert_eq!(plan(Some(&d), &snap(vec![])).screen_changed, Some(None));
    // An explicit focus request on an unchanged tree: layout change to it.
    let mut e = c.clone();
    e.focus = Some(key(2));
    e.focus_serial = 4;
    assert_eq!(plan(Some(&c), &e).layout_changed, Some(Some(key(2))));
}

#[test]
fn value_text_never_speaks_scalars() {
    let mut s = node(1, AxRole::Slider);
    s.number = 45.;
    s.step = 5.;
    assert_eq!(s.value_text().as_deref(), Some("45"));
    s.step = 0.1;
    s.number = 0.5;
    assert_eq!(s.value_text().as_deref(), Some("0.5"));
    let mut p = node(2, AxRole::Progress);
    p.number = 0.426;
    assert_eq!(p.value_text().as_deref(), Some("43%"));
    // A binding's key code, an image's texture and a dropdown's index stay silent.
    for role in [
        AxRole::KeyBinding,
        AxRole::Image,
        AxRole::Dropdown,
        AxRole::Toggle,
    ] {
        let mut n = node(3, role);
        n.number = 265.;
        assert_eq!(n.value_text(), None);
    }
    p.value = Some(Arc::from("Loading"));
    assert_eq!(p.value_text().as_deref(), Some("Loading"));
}

#[test]
fn logical_to_view_at_1x_2x_3x_fractional_and_insets() {
    let r = AxRect {
        x: 30.,
        y: 141.,
        w: 300.,
        h: 60.,
    };
    // iPhone: 1170x2532 pixels on a 390x844 point view divides by 3.
    let v = logical_to_view(r, [1170., 2532.], [0., 0.], [390., 844.]).unwrap();
    assert_eq!(v, [10., 47., 100., 20.]);
    // Surface scale 0.5: 585x1266 pixels on the same view divide by 1.5.
    let v = logical_to_view(r, [585., 1266.], [0., 0.], [390., 844.]).unwrap();
    assert_eq!(v, [20., 94., 200., 40.]);
    // Embedded at 1x with a view origin: identity plus the origin.
    let v = logical_to_view(r, [390., 844.], [5., 7.], [390., 844.]).unwrap();
    assert_eq!(v, [35., 148., 300., 60.]);
    // 2x, and a fractional 2.61x scale.
    let v = logical_to_view(r, [780., 1688.], [0., 0.], [390., 844.]).unwrap();
    assert_eq!(v, [15., 70.5, 150., 30.]);
    let v = logical_to_view(r, [1018., 2203.], [0., 0.], [390., 844.]).unwrap();
    for (got, want) in v.iter().zip([
        30. * 390. / 1018.,
        141. * 844. / 2203.,
        300. * 390. / 1018.,
        60. * 844. / 2203.,
    ]) {
        assert!((got - want).abs() < 1e-9);
    }
    // Asymmetric safe insets live inside the logical rectangle (47 top, 34
    // bottom at 3x on a phone; 96/54 on a TV): never added again.
    let tv = AxRect {
        x: 96.,
        y: 54.,
        w: 1728.,
        h: 972.,
    };
    let v = logical_to_view(tv, [1920., 1080.], [0., 0.], [1920., 1080.]).unwrap();
    assert_eq!(v, [96., 54., 1728., 972.]);
    // AppKit's unflipped view.
    assert_eq!(flip_y([10., 20., 30., 40.], 300.), [10., 240., 30., 40.]);
    // Degenerate and non-finite geometry.
    assert!(logical_to_view(r, [0., 844.], [0., 0.], [390., 844.]).is_none());
    assert!(logical_to_view(r, [390., 844.], [0., 0.], [0., 844.]).is_none());
    let nan = AxRect { x: f32::NAN, ..r };
    assert!(logical_to_view(nan, [390., 844.], [0., 0.], [390., 844.]).is_none());
}

#[test]
fn mailbox_epochs_coalesce_and_bounded_announcements() {
    static SCHEDULED: AtomicUsize = AtomicUsize::new(0);
    fn schedule(_: u64) {
        SCHEDULED.fetch_add(1, Ordering::SeqCst);
    }
    let m = Mailbox::default();
    // Detached: nothing is kept.
    m.publish(Arc::new(snap(vec![])));
    m.announce("lost");
    assert!(!m.attached());
    let epoch = m.attach(Some(schedule));
    for p in 1..=3 {
        let mut s = snap(vec![]);
        s.publication = p;
        m.publish(Arc::new(s));
    }
    // Three publications, one drain scheduled, the latest wins.
    assert_eq!(SCHEDULED.load(Ordering::SeqCst), 1);
    let d = m.take(epoch).unwrap();
    assert_eq!(d.snapshot.unwrap().publication, 3);
    // Empty and blank announcements are dropped; the queue is bounded.
    m.announce("");
    m.announce("  ");
    for i in 0..ANNOUNCEMENT_LIMIT + 3 {
        m.announce(&format!("a{i}"));
    }
    assert_eq!(SCHEDULED.load(Ordering::SeqCst), 2);
    let d = m.take(epoch).unwrap();
    assert!(d.snapshot.is_none());
    assert_eq!(d.announcements.len(), ANNOUNCEMENT_LIMIT);
    assert_eq!(&*d.announcements[0], "a3");
    assert_eq!(m.dropped(), 3);
    // A drain queued for a detached view does nothing.
    m.publish(Arc::new(snap(vec![])));
    m.detach(epoch);
    assert!(m.take(epoch).is_none());
    let again = m.attach(None);
    assert!(again > epoch);
    assert!(m.take(epoch).is_none());
    assert!(m.take(again).unwrap().snapshot.is_none());
}

/// A game thread publishing and announcing, a bridge thread draining as its
/// main queue would, and late drains for an old view: no publication or
/// announcement is lost or repeated, and every snapshot is whole.
#[test]
fn mailbox_threaded_stress_without_uikit() {
    use std::sync::mpsc;
    static TX: Mutex<Option<mpsc::Sender<u64>>> = Mutex::new(None);
    fn schedule(epoch: u64) {
        if let Some(tx) = TX.lock().unwrap().as_ref() {
            let _ = tx.send(epoch);
        }
    }
    let m = Arc::new(Mailbox::default());
    let (tx, rx) = mpsc::channel();
    *TX.lock().unwrap() = Some(tx.clone());
    let epoch = m.attach(Some(schedule));
    const N: u64 = 20_000;
    let bridge = {
        let m = m.clone();
        std::thread::spawn(move || {
            let mut last = 0;
            let mut said = 0;
            let mut stale = 0;
            while let Ok(e) = rx.recv() {
                if e == u64::MAX {
                    break;
                }
                let Some(d) = m.take(e) else {
                    stale += 1;
                    continue;
                };
                if let Some(s) = d.snapshot {
                    // Whole: every node carries the publication it was made for.
                    assert!(s.publication > last);
                    assert!(s.nodes.iter().all(|n| n.number == s.publication as f64));
                    last = s.publication;
                }
                for a in d.announcements {
                    assert_eq!(&*a, format!("p{}", said + 1));
                    said += 1;
                }
            }
            (last, said, stale)
        })
    };
    let late = std::thread::spawn(move || {
        // Drains for a view that no longer exists.
        for _ in 0..1000 {
            let _ = tx.send(epoch + 1000);
        }
    });
    for p in 1..=N {
        let mut n = node(1, AxRole::Progress);
        n.number = p as f64;
        let mut s = snap(vec![n.clone(), n]);
        s.publication = p;
        m.publish(Arc::new(s));
        if p % 100 == 0 {
            m.announce(&format!("p{}", p / 100));
            // Let the bridge keep up so the bounded queue never drops.
            while m.announcements.lock().unwrap().len() > 8 {
                std::thread::yield_now();
            }
        }
    }
    late.join().unwrap();
    // The final state must arrive: wait for the last scheduled drain.
    loop {
        if !m.scheduled.load(Ordering::SeqCst) {
            break;
        }
        std::thread::yield_now();
    }
    TX.lock().unwrap().as_ref().unwrap().send(u64::MAX).unwrap();
    let (last, said, stale) = bridge.join().unwrap();
    assert_eq!(last, N);
    assert_eq!(said, N / 100);
    assert_eq!(stale, 1000);
    assert_eq!(m.dropped(), 0);
}

#[test]
fn remote_gate_select_held_across_ownership_switches() {
    let mut g = RemoteGate::default();
    // VoiceOver off: the remote passes.
    assert_eq!(g.filter(false, (0., 1.), 0.), ((0., 1.), 0.));
    // Select is pressed, then VoiceOver takes the remote while it is held:
    // Bloom sees it released at once.
    assert_eq!(g.filter(false, (0., 0.), 1.), ((0., 0.), 1.));
    assert_eq!(g.filter(true, (0., 0.), 1.), ((0., 0.), 0.));
    assert_eq!(g, RemoteGate::Owned);
    // Directions never reach Bloom while VoiceOver owns the remote.
    assert_eq!(g.filter(true, (1., 0.), 0.), ((0., 0.), 0.));
    // VoiceOver gives it back while Select and a direction are still held:
    // nothing until the remote has been neutral once.
    assert_eq!(g.filter(false, (0.9, 0.), 1.), ((0., 0.), 0.));
    assert_eq!(g, RemoteGate::WaitNeutral);
    assert_eq!(g.filter(false, (0., 0.), 1.), ((0., 0.), 0.));
    assert_eq!(g.filter(false, (0.1, 0.), 0.), ((0.1, 0.), 0.));
    assert_eq!(g, RemoteGate::Free);
    assert_eq!(g.filter(false, (0., 0.), 1.), ((0., 0.), 1.));
    // Released at hand-back: free at once.
    let mut g = RemoteGate::Owned;
    assert_eq!(g.filter(false, (0., 0.), 0.), ((0., 0.), 0.));
    assert_eq!(g, RemoteGate::Free);
}

#[test]
fn capability_facts_are_separate_and_revisioned() {
    // The statics are process-wide: this test is the only writer.
    set_capability(false, false, false);
    let r0 = preference(0);
    assert_eq!((preference(1), preference(5), preference(6)), (0., 0., 0.));
    assert_eq!(preference(2), 1.);
    set_capability(true, true, false);
    assert_eq!(preference(1), 24.);
    assert_eq!((preference(5), preference(6)), (0., 1.));
    assert!(preference(0) > r0);
    let r1 = preference(0);
    set_capability(true, true, false);
    assert_eq!(preference(0), r1);
    set_capability(true, true, true);
    assert_eq!(preference(5), 1.);
    // Running without detection is not reported.
    set_capability(true, false, true);
    assert_eq!((preference(1), preference(5)), (16., 0.));
    set_capability(false, false, false);
}
