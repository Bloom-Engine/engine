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
    ENGINE.with(|c| c.set(std::ptr::null_mut()));
}
