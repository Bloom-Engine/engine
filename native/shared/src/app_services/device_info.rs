//! What a game needs to pick and govern its graphics quality on the device it
//! runs on: the hardware model, memory, cores, the thermal state and Low Power
//! Mode, and an occasional measured GPU frame time.
//!
//! Opt-in: nothing here runs until a game calls `getDeviceMetric`,
//! `getDeviceModel`, `setGpuFrameSampling` or `getGpuFrameMs`. A game that
//! never calls them behaves exactly as before.
//!
//! Apple platforms read `NSProcessInfo` (thermal state, Low Power Mode, cores,
//! memory) through plain `msg_send!` and the model through `sysctlbyname`
//! (`hw.machine` on iOS/tvOS, e.g. "iPad14,5"; `hw.model` on macOS, e.g.
//! "MacBookPro18,2"). Elsewhere the metrics report -1 and the model "".
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Device metric `what`: 0 thermal state (0 nominal, 1 fair, 2 serious,
/// 3 critical), 1 Low Power Mode (1 on, 0 off), 2 physical memory in GiB,
/// 3 active processor cores. -1 when the platform does not say. Apple platforms say all four;
/// Android says 0, 2 and 3, and 7: the thermal headroom (`AThermal_getThermalHeadroom`: 0 none,
/// 1.0 at severe throttling; -1 elsewhere, or when asked more than once a second).
///
/// For a diagnostics readout: 4 the process's memory footprint in MiB (what
/// the system's memory limit counts), 5 the memory still available to the
/// process in MiB before that limit (iOS, tvOS; -1 elsewhere), 6 the system's memory pressure
/// now (`kern.memorystatus_vm_pressure_level`: 1 normal, 2 warning, 4 critical; 0 where the
/// platform does not say, any backend), 10 draw calls
/// of the last frame, 11 its triangles, 12 its render passes, 13 its compute
/// passes (counted by the backend, `gpu::totals`),
/// 14 the CPU time of the last frame's `animUpdate` calls in ms (pose blend,
/// IK and joint matrices), 15 how many there were.
///
/// GPU memory now, in MiB (Bloom's Metal; -1 on other backends, `gpu::memory`): 20 all the
/// Metal device has allocated for the process, 21 textures, 22 vertex buffers, 23 index
/// buffers, 24 uniform buffers, 25 other buffers (storage, indirect, copies), 26 the staging
/// memory writes go through, 27 meshes' acceleration structures (BLAS), 28 scenes' (TLAS).
/// Hidden scene nodes' residency (`SceneGraph::set_hidden_residency`, every backend): 29 MiB
/// of geometry given back so far, 30 MiB uploaded again so far, 31 nodes uploaded again
/// last frame.
/// 33: render targets, MiB (21 counts the other textures).
/// 35 to 38: the static meshes' BLASes (`memory_figures::static_blas_metric`), answered in ffi_core.
/// 41 to 48 and 53: the highest 21 to 28 and 33 have been since launch (`memory_figures`).
pub fn device_metric(what: u32) -> f64 {
    match what {
        4 | 5 => imp::memory(what),
        6 => memory_pressure() as f64,
        20..=28 | 33 => gpu_memory(what),
        29..=31 => crate::scene::residency_metric(what - 29),
        41..=48 | 53 => super::memory_figures::highest(what - 40),
        10..=13 => frame_counter(what - 10),
        14 => ANIM_FRAME[0].load(Ordering::Relaxed) as f64 / 1.0e6,
        15 => ANIM_FRAME[1].load(Ordering::Relaxed) as f64,
        _ => imp::metric(what),
    }
}

// ---- the system's memory pressure ----------------------------------------------
/// `kern.memorystatus_vm_pressure_level` now: 1 normal, 2 warning, 4 critical; 0 when the system
/// does not say (another platform, or a sandbox that refuses the read).
pub fn memory_pressure() -> u32 {
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "visionos"
    ))]
    {
        let mut level: libc::c_int = 0;
        let mut size = std::mem::size_of::<libc::c_int>();
        // SAFETY: a valid name and an int-sized buffer with its size.
        let ok = unsafe {
            libc::sysctlbyname(
                c"kern.memorystatus_vm_pressure_level".as_ptr(),
                (&mut level as *mut libc::c_int).cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        } == 0;
        if ok {
            return level.max(0) as u32;
        }
    }
    0
}

// ---- GPU memory by kind ----------------------------------------------------------
fn gpu_memory(what: u32) -> f64 {
    use crate::gpu::memory::{self, Kind};
    const MIB: f64 = 1024.0 * 1024.0;
    if !memory::counted() {
        return -1.0;
    }
    let kind = match what {
        20 => return memory::device_allocated().map_or(-1.0, |bytes| bytes as f64 / MIB),
        21 => Kind::Texture,
        22 => Kind::VertexBuffer,
        23 => Kind::IndexBuffer,
        24 => Kind::UniformBuffer,
        25 => Kind::OtherBuffer,
        26 => Kind::Staging,
        27 => Kind::Blas,
        33 => Kind::RenderTarget,
        _ => Kind::Tlas,
    };
    memory::live(kind) as f64 / MIB
}

// ---- the last frame's draw calls, triangles and passes -----------------------
static COUNTER_TOTALS: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static COUNTER_FRAME: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

fn counters_now() -> Option<[u64; 4]> {
    Some(crate::gpu::totals())
}

// the frame's animation updates: [nanoseconds, calls], running and last frame's
static ANIM_RUNNING: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static ANIM_FRAME: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Around one `animUpdate`: `anim_done(anim_clock())`.
#[cfg(not(target_arch = "wasm32"))]
pub fn anim_clock() -> std::time::Instant {
    std::time::Instant::now()
}
#[cfg(not(target_arch = "wasm32"))]
pub fn anim_done(start: std::time::Instant) {
    ANIM_RUNNING[0].fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
    ANIM_RUNNING[1].fetch_add(1, Ordering::Relaxed);
}
#[cfg(target_arch = "wasm32")]
pub fn anim_clock() {}
#[cfg(target_arch = "wasm32")]
pub fn anim_done(_start: ()) {}

/// Called by the renderer once a frame, after its commands are recorded: what
/// was drawn since the previous call is the frame's.
pub fn frame_counters_mark() {
    for i in 0..2 {
        ANIM_FRAME[i].store(
            ANIM_RUNNING[i].swap(0, Ordering::Relaxed),
            Ordering::Relaxed,
        );
    }
    let Some(now) = counters_now() else { return };
    for i in 0..4 {
        let before = COUNTER_TOTALS[i].swap(now[i], Ordering::Relaxed);
        COUNTER_FRAME[i].store(now[i].wrapping_sub(before), Ordering::Relaxed);
    }
}

/// The render passes since the previous call, by label: `[passes, draws, triangles]`. `None`
/// where no counter keeps them.
fn passes_now() -> Option<Vec<(String, [u64; 3])>> {
    let list = crate::gpu::pass_totals();
    Some(
        list.into_iter()
            .map(|(label, counts)| (label.into(), counts))
            .collect(),
    )
}

/// `BLOOM_PASS_STATS=1`: once every 120 frames, one frame's render passes by label, then the
/// profiler's GPU time by its own labels (rolling averages, when timestamps are on), in one format
/// on every backend so two runs' logs diff line for line:
///
/// ```text
/// bloom pass stats: frame 240
///   pass shadow_cascade passes 4 draws 2512 triangles 15600000
///   window frames 120
///   window procedural_ibl_prefilter_pass passes 3 draws 24 triangles 48
///   gpu shadow_pass 6.12 ms
/// ```
///
/// The `pass` rows are the printed frame's own. The `window` rows add up every frame since the
/// previous print, so a pass that runs on some frames only (the sky's IBL bake when the sun has
/// moved far enough, a probe or imposter bake) shows there even when the printed frame did not
/// run it; `passes` over `frames` is how often it ran.
///
/// Bloom's backends count a pass when it ends.
/// Called by the engine once a frame, after the frame is recorded and the profiler has read its
/// timestamps (`Engine`'s frame, after `Profiler::frame_end`); `gpu` is asked only on a printing
/// frame.
pub fn pass_stats_mark(gpu: impl FnOnce() -> Vec<(&'static str, Option<f64>)>) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static FRAME: AtomicU64 = AtomicU64::new(0);
    if !*ON
        .get_or_init(|| std::env::var("BLOOM_PASS_STATS").is_ok_and(|v| !v.is_empty() && v != "0"))
    {
        return;
    }
    static WINDOW: std::sync::Mutex<(u64, Vec<(String, [u64; 3])>)> =
        std::sync::Mutex::new((0, Vec::new()));
    let frame = FRAME.fetch_add(1, Ordering::Relaxed);
    // Taken every frame, so a printed frame holds that frame's passes only; the window keeps them all.
    let passes = passes_now();
    crate::gpu::memory::sample_pressure();
    let mut window = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(passes) = &passes {
        window.0 += 1;
        add_to_window(&mut window.1, passes);
    }
    if frame % 120 != 0 {
        return;
    }
    let (frames, window) = std::mem::take(&mut *window);
    let mut out = format!("bloom pass stats: frame {frame}\n");
    let counted = passes.is_some();
    match passes {
        None => out.push_str("  passes not counted on this backend\n"),
        Some(mut passes) => {
            passes.sort_by(|a, b| a.0.cmp(&b.0));
            for (label, [count, draws, triangles]) in passes {
                out.push_str(&format!(
                    "  pass {label} passes {count} draws {draws} triangles {triangles}\n"
                ));
            }
        }
    }
    if counted {
        out.push_str(&window_lines(frames, window));
    }
    if let Some(line) = builds_now(frame) {
        out.push_str(&line);
    }
    if let Some(line) = memory_now() {
        out.push_str(&line);
    }
    let mut gpu: Vec<_> = gpu()
        .into_iter()
        .filter_map(|(label, ms)| ms.map(|ms| (label, ms)))
        .collect();
    gpu.sort_by(|a, b| a.0.cmp(b.0));
    for (label, ms) in gpu {
        out.push_str(&format!("  gpu {label} {ms:.2} ms\n"));
    }
    print!("{out}");
}

/// Adds one frame's passes by label to the window's.
fn add_to_window(window: &mut Vec<(String, [u64; 3])>, frame: &[(String, [u64; 3])]) {
    for (label, counts) in frame {
        match window.iter_mut().find(|(at, _)| at == label) {
            Some((_, sum)) => sum.iter_mut().zip(counts).for_each(|(sum, n)| *sum += n),
            None => window.push((label.clone(), *counts)),
        }
    }
}

/// The window's rows, by label.
fn window_lines(frames: u64, mut window: Vec<(String, [u64; 3])>) -> String {
    window.sort_by(|a, b| a.0.cmp(&b.0));
    let mut out = format!("  window frames {frames}\n");
    for (label, [count, draws, triangles]) in window {
        out.push_str(&format!(
            "  window {label} passes {count} draws {draws} triangles {triangles}\n"
        ));
    }
    out
}

#[cfg(test)]
mod window_tests {
    use super::*;

    fn frame(rows: &[(&str, [u64; 3])]) -> Vec<(String, [u64; 3])> {
        rows.iter().map(|(l, c)| (l.to_string(), *c)).collect()
    }

    #[test]
    fn a_pass_on_one_frame_of_the_window_shows_in_the_window() {
        let mut window = Vec::new();
        add_to_window(&mut window, &frame(&[("hdr", [1, 10, 100])]));
        // the frame the sky re-bakes: its passes come from another encoder, in the same frame
        add_to_window(
            &mut window,
            &frame(&[
                ("hdr", [1, 10, 100]),
                ("procedural_ibl_prefilter_pass", [3, 3, 6]),
            ]),
        );
        add_to_window(&mut window, &frame(&[("hdr", [1, 10, 100])]));
        assert_eq!(
            window_lines(3, window),
            "  window frames 3\n\
             \x20 window hdr passes 3 draws 30 triangles 300\n\
             \x20 window procedural_ibl_prefilter_pass passes 3 draws 3 triangles 6\n"
        );
    }
}

/// The ray-tracing builds since the previous printed frame (Bloom's own backends; issue 375):
/// `  rays frames 120 meshes-built .. refitted .. scenes .. instances .. buffers-made .. bytes-made
/// .. residency-calls .. skins-kept .. skins-cut .. blas-pending ..`. Counted by Bloom's Metal only so
/// far; the other backends say so. Three counts are the renderer's own and
/// on every backend's line: skins-kept, the skinned meshes kept unchanged from the frame before
/// (`renderer::take_skins_kept`); skins-cut, those kept at their last pose past the ray-scene cut
/// (`take_skins_cut`); and blas-pending, the BLAS builds still waiting after the last frame that
/// built some (`renderer::blas_pending`).
fn builds_now(frame: u64) -> Option<String> {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let frames = frame - LAST.swap(frame, Ordering::Relaxed);
    let b = crate::gpu::build_totals();
    // The renderer's own: skinned meshes kept and cut since the last line, and BLAS builds still
    // waiting to join the ray scene.
    let skins_kept = crate::renderer::take_skins_kept();
    let skins_cut = crate::renderer::take_skins_cut();
    let pending = crate::renderer::blas_pending();
    if !cfg!(bloom_metal) {
        return Some(format!(
            "  rays frames {frames} not counted on this backend; skins-kept {skins_kept} \
             skins-cut {skins_cut} blas-pending {pending}\n"
        ));
    }
    Some(format!(
        "  rays frames {frames} meshes-built {} refitted {} scenes {} instances {} buffers-made {} \
         bytes-made {} residency-calls {} skins-kept {} skins-cut {} blas-pending {pending}\n",
        b.meshes_built,
        b.meshes_refitted,
        b.scenes_built,
        b.instances,
        b.buffers_made,
        b.bytes_made,
        b.residency_calls,
        skins_kept,
        skins_cut
    ))
}

/// The memory line of the pass stats (Bloom's Metal; issue 375), as the device and the system
/// report it, in MiB: `  memory device-allocated .. recommended .. unified yes footprint ..
/// pressure normal thermal nominal textures .. buffers .. staging .. blas .. tlas ..`. `pressure` is the highest
/// level of any frame since the last printed one, `thermal` the worst thermal state. The kinds are Bloom's Metal's own counts
/// (`gpu::memory`). No line where the backend does not report.
fn memory_now() -> Option<String> {
    use crate::gpu::memory::{self, Kind};
    let s = memory::state()?;
    let mib = |bytes: u64| bytes / (1 << 20);
    let live = |kinds: &[Kind]| {
        kinds
            .iter()
            .map(|k| memory::live(*k).max(0) as u64)
            .sum::<u64>()
    };
    let footprint = s.footprint.map_or("unknown".into(), |b| mib(b).to_string());
    let pressure = match s.pressure {
        1 => "normal",
        2 => "warning",
        4 => "critical",
        _ => "unknown",
    };
    let thermal = match s.thermal {
        1 => "nominal",
        2 => "fair",
        3 => "serious",
        4 => "critical",
        _ => "unknown",
    };
    let buffers = [
        Kind::VertexBuffer,
        Kind::IndexBuffer,
        Kind::UniformBuffer,
        Kind::OtherBuffer,
    ];
    Some(format!(
        "  memory device-allocated {} recommended {} unified {} footprint {footprint} pressure \
         {pressure} thermal {thermal} textures {} buffers {} staging {} blas {} tlas {}\n",
        mib(s.allocated),
        mib(s.recommended),
        if s.unified { "yes" } else { "no" },
        mib(live(&[Kind::Texture, Kind::RenderTarget])),
        mib(live(&buffers)),
        mib(live(&[Kind::Staging])),
        mib(live(&[Kind::Blas])),
        mib(live(&[Kind::Tlas])),
    ))
}

fn frame_counter(i: u32) -> f64 {
    if counters_now().is_none() {
        return -1.0;
    }
    COUNTER_FRAME[i as usize].load(Ordering::Relaxed) as f64
}

/// The hardware model identifier ("" when unknown).
pub fn device_model() -> String {
    imp::model()
}

#[cfg(target_vendor = "apple")]
mod imp {
    use objc2::msg_send;
    use objc2::runtime::{AnyClass, AnyObject, Bool};
    use std::ffi::c_void;

    fn process_info() -> Option<*mut AnyObject> {
        let cls = AnyClass::get(c"NSProcessInfo")?;
        let pi: *mut AnyObject = unsafe { msg_send![cls, processInfo] };
        if pi.is_null() {
            None
        } else {
            Some(pi)
        }
    }

    pub fn metric(what: u32) -> f64 {
        let Some(pi) = process_info() else {
            return -1.0;
        };
        unsafe {
            let obj: &AnyObject = &*pi;
            match what {
                0 => {
                    let s: isize = msg_send![obj, thermalState];
                    s as f64
                }
                1 => {
                    let sel = objc2::sel!(isLowPowerModeEnabled);
                    let responds: Bool = msg_send![obj, respondsToSelector: sel];
                    if !responds.as_bool() {
                        return 0.0;
                    }
                    let on: Bool = msg_send![obj, isLowPowerModeEnabled];
                    if on.as_bool() {
                        1.0
                    } else {
                        0.0
                    }
                }
                2 => {
                    let bytes: u64 = msg_send![obj, physicalMemory];
                    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                }
                3 => {
                    let n: usize = msg_send![obj, activeProcessorCount];
                    n as f64
                }
                _ => -1.0,
            }
        }
    }

    /// 4: the footprint (`task_vm_info.phys_footprint`), 5: what is left before the limit
    /// (`os_proc_available_memory`, iOS and tvOS), both in MiB.
    pub fn memory(what: u32) -> f64 {
        const MIB: f64 = 1024.0 * 1024.0;
        if what == 5 {
            #[cfg(any(target_os = "ios", target_os = "tvos"))]
            {
                extern "C" {
                    fn os_proc_available_memory() -> usize;
                }
                return unsafe { os_proc_available_memory() } as f64 / MIB;
            }
            #[cfg(not(any(target_os = "ios", target_os = "tvos")))]
            return -1.0;
        }
        // TASK_VM_INFO (flavor 22): phys_footprint is the 19th 64-bit-aligned field, at byte 144.
        extern "C" {
            static mach_task_self_: u32;
            fn task_info(task: u32, flavor: u32, info: *mut i32, count: *mut u32) -> i32;
        }
        let mut info = [0u64; 48];
        let mut count = (std::mem::size_of_val(&info) / 4) as u32;
        let ok = unsafe {
            task_info(
                mach_task_self_,
                22,
                info.as_mut_ptr() as *mut i32,
                &mut count,
            )
        } == 0;
        if !ok || (count as usize) * 4 < 152 {
            return -1.0;
        }
        let bytes = unsafe {
            std::ptr::read_unaligned((info.as_ptr() as *const u8).add(144) as *const u64)
        };
        bytes as f64 / MIB
    }

    fn sysctl_string(name: &std::ffi::CStr) -> String {
        let mut len: libc::size_t = 0;
        unsafe {
            if libc::sysctlbyname(
                name.as_ptr(),
                std::ptr::null_mut(),
                &mut len,
                std::ptr::null_mut(),
                0,
            ) != 0
                || len == 0
            {
                return String::new();
            }
            let mut buf = vec![0u8; len];
            if libc::sysctlbyname(
                name.as_ptr(),
                buf.as_mut_ptr() as *mut c_void,
                &mut len,
                std::ptr::null_mut(),
                0,
            ) != 0
            {
                return String::new();
            }
            let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            String::from_utf8_lossy(&buf[..end]).into_owned()
        }
    }

    pub fn model() -> String {
        #[cfg(target_os = "macos")]
        {
            sysctl_string(c"hw.model")
        }
        #[cfg(not(target_os = "macos"))]
        {
            sysctl_string(c"hw.machine")
        }
    }
}

#[cfg(target_os = "android")]
mod imp {
    pub fn metric(what: u32) -> f64 {
        match what {
            0 => super::android_thermal::status().map_or(-1.0, |s| s as f64),
            2 => crate::device_class::physical_memory_bytes()
                .map_or(-1.0, |b| b as f64 / (1024.0 * 1024.0 * 1024.0)),
            3 => std::thread::available_parallelism().map_or(-1.0, |n| n.get() as f64),
            7 => super::android_thermal::headroom().map_or(-1.0, |h| h as f64),
            _ => -1.0,
        }
    }
    pub fn memory(_what: u32) -> f64 {
        -1.0
    }
    pub fn model() -> String {
        String::new()
    }
}

/// Android's thermal state, from the NDK's thermal API in libandroid (`AThermal_*`, API 30 for
/// the status and 31 for the headroom). Looked up at run time, so a build for an older API level
/// still loads, and a phone without it reports unknown.
#[cfg(target_os = "android")]
pub mod android_thermal {
    use std::ffi::c_void;
    use std::sync::OnceLock;

    struct Api {
        manager: *mut c_void,
        status: unsafe extern "C" fn(*mut c_void) -> i32,
        headroom: Option<unsafe extern "C" fn(*mut c_void, i32) -> f32>,
    }
    // SAFETY: the manager is the process's own, and the NDK's calls on it are thread-safe.
    unsafe impl Send for Api {}
    unsafe impl Sync for Api {}

    fn api() -> Option<&'static Api> {
        static API: OnceLock<Option<Api>> = OnceLock::new();
        API.get_or_init(|| unsafe {
            let lib = libc::dlopen(c"libandroid.so".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            if lib.is_null() {
                return None;
            }
            let acquire = libc::dlsym(lib, c"AThermal_acquireManager".as_ptr());
            let status = libc::dlsym(lib, c"AThermal_getCurrentThermalStatus".as_ptr());
            if acquire.is_null() || status.is_null() {
                return None;
            }
            let acquire: unsafe extern "C" fn() -> *mut c_void = std::mem::transmute(acquire);
            let manager = acquire();
            if manager.is_null() {
                return None;
            }
            let headroom = libc::dlsym(lib, c"AThermal_getThermalHeadroom".as_ptr());
            Some(Api {
                manager,
                status: std::mem::transmute(status),
                headroom: (!headroom.is_null()).then(|| std::mem::transmute(headroom)),
            })
        })
        .as_ref()
    }

    /// The thermal state on the scale `device_metric(0)` uses everywhere: 0 nominal, 1 fair,
    /// 2 serious, 3 critical. Android's NONE is 0, LIGHT 1, MODERATE 2, SEVERE and worse 3.
    pub fn status() -> Option<u32> {
        let api = api()?;
        let raw = unsafe { (api.status)(api.manager) };
        (raw >= 0).then(|| map_status(raw))
    }

    pub(crate) fn map_status(raw: i32) -> u32 {
        raw.clamp(0, 3) as u32
    }

    /// How close the device is to severe throttling, forecast 0 s ahead: 0 none, 1.0 the
    /// point of severe throttling (`AThermal_getThermalHeadroom`). Android rate-limits the
    /// call to about once a second per process; asked more often it returns NaN, which is
    /// `None` here.
    pub fn headroom() -> Option<f32> {
        let api = api()?;
        let f = api.headroom?;
        let h = unsafe { f(api.manager, 0) };
        h.is_finite().then_some(h)
    }
}

#[cfg(not(any(target_vendor = "apple", target_os = "android")))]
mod imp {
    pub fn metric(_what: u32) -> f64 {
        -1.0
    }
    pub fn memory(_what: u32) -> f64 {
        -1.0
    }
    pub fn model() -> String {
        String::new()
    }
}

// ---- the sampled GPU frame time ---------------------------------------------
//
// Every Nth frame (N set by the game, 0 off) the renderer drains the GPU before
// it submits the frame and waits for that one submission to finish, so the time
// from submit to completion is this frame's GPU work alone. Unlike the
// `BLOOM_GPU_TIME` diagnostic only one frame in N is serialised; with vsync and
// any headroom that frame still makes its deadline.

static SAMPLE_EVERY: AtomicU32 = AtomicU32::new(0);
static FRAME: AtomicU32 = AtomicU32::new(0);
static LAST_MS_BITS: AtomicU64 = AtomicU64::new(0);
static SAMPLES: AtomicU32 = AtomicU32::new(0);

static SAMPLE_NO_DRAIN: AtomicU32 = AtomicU32::new(0);

/// Sample every `|n|` frames (0 off). Negative: the sampled frame does not
/// wait for the frames before it first, only for its own work after its
/// submission. With headroom (the GPU idle at the submission) the time is the
/// same; on a GPU that is behind it includes the queue, so a caller takes
/// the smaller of it and the frame's wall time, and the frame stalls for one
/// wait instead of two.
pub fn set_gpu_frame_sampling(n: i32) {
    SAMPLE_NO_DRAIN.store((n < 0) as u32, Ordering::Relaxed);
    SAMPLE_EVERY.store(n.unsigned_abs(), Ordering::Relaxed);
}

/// Whether a sampled frame first waits for the frames before it.
pub fn gpu_sample_drains() -> bool {
    SAMPLE_NO_DRAIN.load(Ordering::Relaxed) == 0
}

/// Whether this frame is a sample (advances the frame counter).
pub fn gpu_sample_this_frame() -> bool {
    let n = SAMPLE_EVERY.load(Ordering::Relaxed);
    if n == 0 {
        return false;
    }
    let f = FRAME.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    f % n == 0
}

pub fn record_gpu_frame_ms(ms: f64) {
    LAST_MS_BITS.store(ms.to_bits(), Ordering::Relaxed);
    SAMPLES.fetch_add(1, Ordering::Relaxed);
}

/// The last sample in ms (0 before the first) and how many samples so far.
pub fn gpu_frame_ms() -> f64 {
    f64::from_bits(LAST_MS_BITS.load(Ordering::Relaxed))
}
pub fn gpu_frame_samples() -> u32 {
    SAMPLES.load(Ordering::Relaxed)
}
