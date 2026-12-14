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
/// 3 active processor cores. -1 when the platform does not say.
///
/// For a diagnostics readout: 4 the process's memory footprint in MiB (what
/// the system's memory limit counts), 5 the memory still available to the
/// process in MiB before that limit (iOS, tvOS; -1 elsewhere), 10 draw calls
/// of the last frame, 11 its triangles, 12 its render passes, 13 its compute
/// passes (Apple platforms, counted by the patched wgpu-core; -1 elsewhere),
/// 14 the CPU time of the last frame's `animUpdate` calls in ms (pose blend,
/// IK and joint matrices), 15 how many there were.
///
/// GPU memory now, in MiB (Bloom's Metal; -1 on other backends, `gpu::memory`): 20 all the
/// Metal device has allocated for the process, 21 textures, 22 vertex buffers, 23 index
/// buffers, 24 uniform buffers, 25 other buffers (storage, indirect, copies), 26 the staging
/// memory writes go through, 27 meshes' acceleration structures (BLAS), 28 scenes' (TLAS).
pub fn device_metric(what: u32) -> f64 {
    match what {
        4 | 5 => imp::memory(what),
        20..=29 => gpu_memory(what),
        10..=13 => frame_counter(what - 10),
        14 => ANIM_FRAME[0].load(Ordering::Relaxed) as f64 / 1.0e6,
        15 => ANIM_FRAME[1].load(Ordering::Relaxed) as f64,
        _ => imp::metric(what),
    }
}

// ---- GPU memory by kind ----------------------------------------------------------
fn gpu_memory(what: u32) -> f64 {
    use crate::gpu::memory::{self, Kind};
    const MIB: f64 = 1024.0 * 1024.0;
    if !memory::counted() {
        return -1.0;
    }
    let kind = match what {
        // the diagnostic: the tags holding most (with BLOOM_GPUMEM_LABELS) and the skin pool
        29 => {
            eprint!("{}", memory::label_report(40));
            eprintln!("{}", crate::renderer::pt_dyn_pool::pool_report());
            return 0.0;
        }
        20 => return memory::device_allocated().map_or(-1.0, |bytes| bytes as f64 / MIB),
        21 => Kind::Texture,
        22 => Kind::VertexBuffer,
        23 => Kind::IndexBuffer,
        24 => Kind::UniformBuffer,
        25 => Kind::OtherBuffer,
        26 => Kind::Staging,
        27 => Kind::Blas,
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

#[cfg(bloom_native)]
fn counters_now() -> Option<[u64; 4]> {
    Some(crate::gpu::totals())
}
#[cfg(all(
    not(bloom_native),
    any(target_os = "macos", target_os = "ios", target_os = "tvos")
))]
fn counters_now() -> Option<[u64; 4]> {
    extern "C" {
        fn bloom_wgpu_counters(out: *mut u64);
    }
    let mut out = [0u64; 4];
    unsafe { bloom_wgpu_counters(out.as_mut_ptr()) };
    Some(out)
}
#[cfg(not(any(
    bloom_native,
    target_os = "macos",
    target_os = "ios",
    target_os = "tvos"
)))]
fn counters_now() -> Option<[u64; 4]> {
    None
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

#[cfg(not(target_vendor = "apple"))]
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
