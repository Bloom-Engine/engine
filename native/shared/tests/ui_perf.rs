//! Release benchmark of the actual scalar C exports, including string ABI
//! validation, layout, semantics and renderer batch generation. No GPU wait.
#![cfg(not(target_arch = "wasm32"))]

use bloom_shared::{gpu, EngineState, Renderer};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

thread_local! {
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static ENGINE: Cell<*mut EngineState> = const { Cell::new(std::ptr::null_mut()) };
}
struct Count;
#[global_allocator]
static COUNT: Count = Count;
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.with(|c| c.set(c.get() + 1));
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
}

// Same single-threaded hook as the platform crates. Installed for the
// duration of this test only. No engine borrow spans an FFI invocation.
fn engine() -> &'static mut EngineState {
    ENGINE.with(|c| unsafe { c.get().as_mut().expect("benchmark engine") })
}
bloom_shared::__bloom_ffi_ui!();

// Perry's runtime makes the game's strings; the platform crates link it, this test does not. The macro's
// `bloom_ui_label` reaches it through `alloc_perry_string`. The linkers of macOS and Linux drop that unused
// export, but MSVC's keeps it and fails on the missing symbol (LNK2019), so the test carries a mock of it,
// as src/ffi_core does for its own tests. The benchmark never reads a label back.
#[no_mangle]
extern "C" fn js_string_from_bytes(
    _data: *const u8,
    _len: u32,
) -> *mut bloom_shared::string_header::StringHeader {
    unreachable!("link mock: this test never asks for a label")
}

#[repr(C)]
struct Label {
    header: bloom_shared::string_header::StringHeader,
    bytes: [u8; 16],
}
impl Label {
    fn new(s: &str) -> Self {
        let mut bytes = [0; 16];
        bytes[..s.len()].copy_from_slice(s.as_bytes());
        let n = s.len() as u32;
        Self {
            bytes,
            header: bloom_shared::string_header::StringHeader {
                utf16_len: n,
                byte_len: n,
                capacity: 16,
                refcount: 0,
                flags: 0,
            },
        }
    }
    fn ptr(&self) -> *const u8 {
        std::ptr::from_ref(self).cast()
    }
}

fn measure(count: usize, icon: f64) {
    let hud = count == 100;
    let u = bloom_ui_create(count as f64, 0.);
    let labels: Vec<_> = (0..count)
        .map(|i| Label::new(&format!("Slot {i:03}")))
        .collect();
    let counters: Vec<_> = (0..100).map(|i| Label::new(&format!("x {i:02}"))).collect();
    let styles: Vec<_> = (0..count)
        .map(|i| {
            let s = bloom_ui_style(u, 0., 0., 0.);
            let cols = if hud { 10 } else { 20 };
            let w = 1920. / cols as f64;
            let h = if hud { 60. } else { 43. };
            for (k, v) in [
                (1, w),
                (2, h),
                (7, w * (i % cols) as f64),
                (8, h * (i / cols) as f64),
                (16, 14.),
            ] {
                bloom_ui_style(u, s, k as f64, v);
            }
            s
        })
        .collect();
    let mut total = Vec::with_capacity(2000);
    let mut declaration = Vec::with_capacity(2000);
    let mut allocations = 0;
    let mut calls = 0;
    let mut draws = 0;
    let widget = black_box(bloom_ui_widget as extern "C" fn(_, _, _, _, _, _, _, _, _, _) -> _);
    for frame in 0..2200 {
        engine().renderer.begin_frame();
        ALLOCS.with(|a| a.set(0));
        let start = Instant::now();
        bloom_ui_begin(u, 1. / 60.);
        let mut submitted = 1;
        for i in 0..count {
            let (role, label, value) = if hud {
                if i % 4 == 0 {
                    (5, &counters[(frame + i) % 100], 0.)
                } else {
                    (10, &labels[i], ((frame + i) % 100) as f64 / 100.)
                }
            } else if i < 20 {
                (6, &labels[i], icon)
            } else if i % 3 == 0 {
                (5, &labels[i], 0.)
            } else {
                (7, &labels[i], 0.)
            };
            black_box(widget(
                u,
                (i + 1) as f64,
                role as f64,
                label.ptr(),
                styles[i],
                0.,
                value,
                0.,
                1.,
                0.,
            ));
            submitted += 1;
        }
        let declared = start.elapsed().as_nanos();
        bloom_ui_end(u);
        bloom_ui_draw(u);
        let ns = start.elapsed().as_nanos();
        let allocs = ALLOCS.with(Cell::get);
        if frame >= 200 {
            total.push(ns);
            declaration.push(declared);
            allocations += allocs;
            calls = submitted + 2;
            draws = engine().renderer.draw_calls_2d_count();
        }
        engine().text.end_frame();
    }
    total.sort_unstable();
    declaration.sort_unstable();
    eprintln!("UI {count}: p50/p95/p99 {} / {} / {} ns, declaration p95 {} ns, {calls} FFI, {draws} batches, {allocations} allocations in {} measured frames",total[999],total[1899],total[1979],declaration[1899],total.len());
    assert_eq!(bloom_ui_query(u, 0., 0., 0.), count as f64);
    assert_eq!(allocations, 0);
    assert_eq!(draws, if hud { 1 } else { 2 });
    bloom_ui_destroy(u);
}

#[test]
#[ignore = "desktop release measurement with a GPU"]
fn hud_100_menu_500() {
    let instance = gpu::Instance::new(bloom_shared::gpu_env::descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    eprintln!("UI adapter: {}", adapter.get_info().name);
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .unwrap();
    let mut e = EngineState::new(Renderer::new_headless(device, queue, 1920, 1080));
    let icon = e
        .textures
        .load_texture_rgba8(&mut e.renderer, 1, 1, &[255; 4], 0);
    assert!(icon > 0.);
    ENGINE.with(|c| c.set(&mut e));
    measure(100, icon);
    measure(500, icon);
    measure_list(55);
    measure_list(10000);
    measure_accessibility(500);
    ENGINE.with(|c| c.set(std::ptr::null_mut()));
}

/// The screen-reader projection at the end of a frame for a 500-widget
/// menu: no bridge, a bridge with nothing changed (hashed, nothing built)
/// and a bridge with one progress value changing every frame (a snapshot).
fn measure_accessibility(count: usize) {
    use bloom_shared::accessibility::MAILBOX;
    let u = bloom_ui_create(count as f64, 0.);
    let labels: Vec<_> = (0..count)
        .map(|i| Label::new(&format!("Slot {i:03}")))
        .collect();
    let style = bloom_ui_style(u, 0., 0., 0.);
    bloom_ui_style(u, style, 2., 2.);
    for (mode, name) in ["detached", "unchanged", "changing"].iter().enumerate() {
        let epoch = (mode > 0).then(|| MAILBOX.attach(None));
        let mut total = Vec::with_capacity(2000);
        let mut allocations = 0;
        let mut published = 0;
        for frame in 0..2200 {
            bloom_ui_begin(u, 1. / 60.);
            for (i, label) in labels.iter().enumerate() {
                let (role, value) = if i == 0 && mode == 2 {
                    (10., (frame % 100) as f64 / 100.)
                } else {
                    (7., 0.)
                };
                bloom_ui_widget(
                    u,
                    (i + 1) as f64,
                    role,
                    label.ptr(),
                    style,
                    0.,
                    value,
                    0.,
                    1.,
                    0.,
                );
            }
            bloom_ui_end(u);
            bloom_ui_draw(u);
            ALLOCS.with(|c| c.set(0));
            let start = Instant::now();
            let did = engine().ui_publish_accessibility();
            let ns = start.elapsed().as_nanos();
            if let Some(e) = epoch {
                black_box(MAILBOX.take(e));
            }
            if frame >= 200 {
                total.push(ns);
                allocations += ALLOCS.with(Cell::get);
                published += did as usize;
            }
            engine().text.end_frame();
        }
        if let Some(e) = epoch {
            MAILBOX.detach(e);
        }
        total.sort_unstable();
        eprintln!(
            "Accessibility {count} {name}: p50/p95/p99 {} / {} / {} ns, {published} publications, {allocations} allocations in 2000 measured frames",
            total[999], total[1899], total[1979]
        );
        if mode < 2 {
            assert_eq!((published, allocations), (0, 0));
        } else {
            assert_eq!(published, 2000);
        }
    }
    bloom_ui_destroy(u);
}

fn measure_list(count: usize) {
    // Exactly 54 visible rows and the lower guard, regardless of logical size.
    let u = bloom_ui_create(56., 0.);
    let label = Label::new("Track");
    let style = bloom_ui_style(u, 0., 0., 0.);
    bloom_ui_style(u, style, 2., 1080.);
    bloom_ui_style(u, style, 16., 14.);
    let mut total = Vec::with_capacity(2000);
    let mut allocations = 0;
    for frame in 0..2200 {
        engine().renderer.begin_frame();
        ALLOCS.with(|c| c.set(0));
        let start = Instant::now();
        bloom_ui_begin(u, 1. / 60.);
        let mut row = bloom_ui_widget(
            u,
            1.,
            12.,
            label.ptr(),
            style,
            0.,
            count as f64,
            0.,
            0.,
            20.,
        );
        while row < bloom_ui_query(u, 27., 0., 0.) {
            black_box(bloom_ui_widget(
                u,
                2. + row,
                7.,
                label.ptr(),
                style,
                0.,
                0.,
                0.,
                0.,
                0.,
            ));
            row += 1.;
        }
        bloom_ui_pop(u);
        bloom_ui_end(u);
        bloom_ui_draw(u);
        let ns = start.elapsed().as_nanos();
        if frame >= 200 {
            total.push(ns);
            allocations += ALLOCS.with(Cell::get);
        }
        engine().text.end_frame();
    }
    total.sort_unstable();
    let draws = engine().renderer.draw_calls_2d_count();
    assert_eq!(bloom_ui_query(u, 0., 0., 0.), 56.);
    assert_eq!(allocations, 0);
    eprintln!("List {count}: p50/p95/p99 {} / {} / {} ns, 55 rows, {draws} batches, {allocations} allocations in 2000 measured frames",total[999],total[1899],total[1979]);
    bloom_ui_destroy(u);
}

#[test]
#[ignore = "desktop release measurement"]
fn event_queue_push_and_drain() {
    use bloom_shared::input_events::{Event, EventQueue, Phase, CAPACITY};
    let mut q = EventQueue::default();
    let mut total = Vec::with_capacity(2000);
    let mut allocations = 0;
    for frame in 0..2200 {
        ALLOCS.with(|c| c.set(0));
        let start = Instant::now();
        for j in 0..CAPACITY {
            q.push(black_box(Event::Pointer(0, Phase::Move, [j as f32, 0.])));
        }
        q.begin_frame();
        black_box(q.records());
        let ns = start.elapsed().as_nanos();
        if frame >= 200 {
            total.push(ns);
            allocations += ALLOCS.with(Cell::get);
        }
    }
    total.sort_unstable();
    assert_eq!(q.overflow(), 0);
    assert_eq!(allocations, 0);
    eprintln!(
        "Queue: p50/p95/p99 {:.2} / {:.2} / {:.2} ns/event, {allocations} allocations in {} events",
        total[999] as f64 / CAPACITY as f64,
        total[1899] as f64 / CAPACITY as f64,
        total[1979] as f64 / CAPACITY as f64,
        2000 * CAPACITY
    );
}
