//! Download packs: assets that are not inside the app bundle but arrive after
//! install (Apple-hosted Background Assets on iOS / tvOS 26+), and a
//! simulation of them for desktop runs.
//!
//! Opt-in: nothing here does anything until a game declares a pack
//! ([`declare`]) or turns the simulation on ([`simulate`]). Until then
//! [`resolve`] hands back the platform's own path unchanged and costs one
//! relaxed atomic load.
//!
//! The model:
//!   - A pack has an id, the asset-path prefixes it holds (`assets/town/`,
//!     a single file, ...) and its size in bytes (for the progress text).
//!   - Its state is absent, downloading, ready or failed (with an error kind:
//!     network, space, not found, other, unsupported). A failed pack keeps
//!     what it had; asking again resumes.
//!   - Asset reads go through [`resolve`]: a path in the bundle is the bundle's;
//!     a path under a ready pack's prefix is found in that pack's folder on disk.
//!     A path under a pack that is not ready is not there (`fileExists` false,
//!     `loadModel` handle 0): the game must ask [`state`] before it loads.
//!
//! Backends:
//!   - iOS / tvOS: `asset_packs_apple` (BAAssetPackManager, looked up at run
//!     time; the BackgroundAssets framework is opened on first use).
//!   - The simulation (any platform, for tests and desktop runs): the files are
//!     local, but a pack that is not "downloaded" yet hides them; a download
//!     takes `bytes / rate` seconds of wall time, can fail once at a given
//!     fraction (network or space), resumes on the next request, and keeps its
//!     progress in a state file so a killed run resumes where it was.
//!   - Elsewhere (macOS, Windows, ...) without the simulation: a declared pack
//!     is ready at once (the desktop builds keep every asset local).
use std::borrow::Cow;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

pub const ST_ABSENT: u8 = 0;
pub const ST_DOWNLOADING: u8 = 1;
pub const ST_READY: u8 = 2;
pub const ST_FAILED: u8 = 3;

pub const ERR_NONE: u8 = 0;
pub const ERR_NETWORK: u8 = 1;
pub const ERR_SPACE: u8 = 2;
pub const ERR_NOT_FOUND: u8 = 3;
pub const ERR_OTHER: u8 = 4;
/// The platform has no download packs (iOS before 26, a build without the
/// downloader extension): asking again will not help.
pub const ERR_UNSUPPORTED: u8 = 5;

/// Where a hidden path points: a name that cannot exist.
const HIDDEN: &str = "/nonexistent/bloom-asset-pack/";

#[derive(Clone, Debug)]
pub struct Pack {
    pub id: String,
    pub prefixes: Vec<String>,
    pub bytes: u64,
    pub state: u8,
    pub error: u8,
    /// 0..1 of the download.
    pub done: f64,
    /// The folder the pack's relative paths are found under (a platform
    /// backend's; None in the simulation and on desktop).
    pub root: Option<String>,
    /// Requests made (the simulation fails only the first).
    pub attempts: u32,
    // simulation: when the running download began, and `done` then
    started: Option<Instant>,
    done_at_start: f64,
}

#[derive(Clone, Debug, Default)]
struct Sim {
    /// Megabytes a second.
    rate: f64,
    /// Fail the first attempt at this fraction (None: never).
    fail_at: Option<f64>,
    fail_kind: u8,
    /// Where progress is kept between runs ("" none).
    state_file: String,
    last_save: Option<Instant>,
}

static ACTIVE: AtomicBool = AtomicBool::new(false);
static PACKS: Mutex<Vec<Pack>> = Mutex::new(Vec::new());
static SIM: Mutex<Option<Sim>> = Mutex::new(None);

fn packs() -> std::sync::MutexGuard<'static, Vec<Pack>> {
    PACKS.lock().unwrap_or_else(|p| p.into_inner())
}
fn sim() -> std::sync::MutexGuard<'static, Option<Sim>> {
    SIM.lock().unwrap_or_else(|p| p.into_inner())
}

fn sim_on() -> bool {
    sim().is_some()
}

/// Whether a platform backend exists in this build.
/// An iOS or tvOS build running as an app. A bare program (no bundle ID: a test binary, as cargo
/// runs Mac Catalyst's, or a command-line tool) has its files where it is and nothing to fetch them
/// with, so it is treated as the desktop is.
fn has_backend() -> bool {
    cfg!(any(target_os = "ios", target_os = "tvos")) && backend::in_an_app()
}

// ---- the asset log (BLOOM_ASSET_LOG=<file>: every relative path read, once) ----

struct AssetLog {
    file: std::fs::File,
    seen: std::collections::HashSet<String>,
    t0: Instant,
}
static LOG: OnceLock<Option<Mutex<AssetLog>>> = OnceLock::new();

fn log_path(rel: &str) {
    let log = LOG.get_or_init(|| {
        let p = std::env::var("BLOOM_ASSET_LOG").ok()?;
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(p)
            .ok()?;
        Some(Mutex::new(AssetLog {
            file,
            seen: Default::default(),
            t0: Instant::now(),
        }))
    });
    if let Some(m) = log {
        let mut l = m.lock().unwrap_or_else(|p| p.into_inner());
        if l.seen.insert(rel.to_string()) {
            let t = l.t0.elapsed().as_secs_f64();
            let _ = writeln!(l.file, "{t:.2}\t{rel}");
        }
    }
}

// ---- declaring and asking ------------------------------------------------------

fn matches(prefixes: &[String], rel: &str) -> bool {
    prefixes
        .iter()
        .any(|p| !p.is_empty() && rel.starts_with(p.as_str()))
}

/// Declare a pack: its id, the comma-separated asset-path prefixes it holds,
/// its size. Returns its state. Declaring again updates prefixes and size and
/// keeps the state.
pub fn declare(id: &str, prefixes: &str, bytes: u64) -> u8 {
    let list: Vec<String> = prefixes
        .split(',')
        .map(|s| s.trim().trim_start_matches("./").to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let simulated = sim_on();
    // (read before the packs' lock: the simulation's lock is always taken first)
    let saved = if simulated {
        sim_saved(id)
    } else {
        (0.0, false)
    };
    let st;
    {
        let mut ps = packs();
        if let Some(p) = ps.iter_mut().find(|p| p.id == id) {
            p.prefixes = list;
            p.bytes = bytes;
            return p.state;
        }
        let mut p = Pack {
            id: id.to_string(),
            prefixes: list,
            bytes,
            state: ST_ABSENT,
            error: ERR_NONE,
            done: 0.0,
            root: None,
            attempts: 0,
            started: None,
            done_at_start: 0.0,
        };
        if simulated {
            p.done = saved.0;
            if saved.1 {
                p.state = ST_READY;
                p.done = 1.0;
            }
        } else if !has_backend() {
            p.state = ST_READY;
            p.done = 1.0;
        }
        st = p.state;
        ps.push(p);
        ACTIVE.store(true, Ordering::Release);
    }
    if st == ST_ABSENT && !simulated && has_backend() {
        // already on the device (an earlier run, or the system fetched it at install)?
        if let Some(root) = backend::local_root(id) {
            set_ready(id, Some(root));
            return ST_READY;
        }
    }
    st
}

/// Ask for a pack (again after a failure: it resumes). Returns its state.
pub fn request(id: &str) -> u8 {
    let simulated = sim_on();
    let (state, bytes) = {
        let mut ps = packs();
        let Some(p) = ps.iter_mut().find(|p| p.id == id) else {
            return ST_ABSENT;
        };
        if p.state == ST_READY || p.state == ST_DOWNLOADING {
            return p.state;
        }
        p.attempts += 1;
        p.state = ST_DOWNLOADING;
        p.error = ERR_NONE;
        if simulated {
            p.started = Some(Instant::now());
            p.done_at_start = p.done;
        }
        (p.state, p.bytes)
    };
    if simulated {
        let kind = sim()
            .as_ref()
            .map(|s| (s.fail_at, s.fail_kind))
            .unwrap_or((None, 0));
        // "not enough space" is known before a byte comes (as the device's check)
        if kind.0 == Some(0.0) && kind.1 == ERR_SPACE {
            let mut ps = packs();
            if let Some(p) = ps.iter_mut().find(|p| p.id == id) {
                if p.attempts == 1 {
                    p.state = ST_FAILED;
                    p.error = ERR_SPACE;
                    p.started = None;
                    return ST_FAILED;
                }
            }
        }
        return state;
    }
    if has_backend() {
        backend::start(id, bytes);
    } else {
        set_ready(id, None);
    }
    packs()
        .iter()
        .find(|p| p.id == id)
        .map(|p| p.state)
        .unwrap_or(ST_ABSENT)
}

fn with_pack<T>(id: &str, f: impl FnOnce(&Pack) -> T, none: T) -> T {
    tick();
    let ps = packs();
    match ps.iter().find(|p| p.id == id) {
        Some(p) => f(p),
        None => none,
    }
}

pub fn state(id: &str) -> u8 {
    with_pack(id, |p| p.state, ST_ABSENT)
}
pub fn progress(id: &str) -> f64 {
    with_pack(id, |p| p.done, 0.0)
}
pub fn error(id: &str) -> u8 {
    with_pack(id, |p| p.error, ERR_NONE)
}
pub fn bytes(id: &str) -> u64 {
    with_pack(id, |p| p.bytes, 0)
}

// ---- what the backends call ----------------------------------------------------

pub fn set_ready(id: &str, root: Option<String>) {
    let mut ps = packs();
    if let Some(p) = ps.iter_mut().find(|p| p.id == id) {
        p.state = ST_READY;
        p.error = ERR_NONE;
        p.done = 1.0;
        p.root = root;
    }
}
pub fn set_failed(id: &str, err: u8) {
    let mut ps = packs();
    if let Some(p) = ps.iter_mut().find(|p| p.id == id) {
        if p.state != ST_READY {
            p.state = ST_FAILED;
            p.error = err;
        }
    }
}
pub fn set_progress(id: &str, done: f64) {
    let mut ps = packs();
    if let Some(p) = ps.iter_mut().find(|p| p.id == id) {
        if p.state != ST_READY {
            p.done = done.clamp(0.0, 1.0).max(p.done);
            if p.state != ST_FAILED {
                p.state = ST_DOWNLOADING;
            }
        }
    }
}
/// A running download paused (the system waits for a connection): it stays
/// downloading, with `ERR_NETWORK` as its error until it moves again.
pub fn set_waiting(id: &str, on: bool) {
    let mut ps = packs();
    if let Some(p) = ps.iter_mut().find(|p| p.id == id) {
        if p.state == ST_DOWNLOADING {
            p.error = if on { ERR_NETWORK } else { ERR_NONE };
        }
    }
}
pub fn set_bytes(id: &str, bytes: u64) {
    let mut ps = packs();
    if let Some(p) = ps.iter_mut().find(|p| p.id == id) {
        if bytes > 0 {
            p.bytes = bytes;
        }
    }
}

// ---- the resolver ----------------------------------------------------------------

/// The path to read for the relative asset path `rel`, given the platform's
/// own answer `primary` (the bundle's path on iOS, `rel` itself on desktop).
pub fn resolve<'a>(rel: &str, primary: Cow<'a, str>) -> Cow<'a, str> {
    if LOG.get().map(|l| l.is_some()).unwrap_or(true) {
        log_path(rel);
    }
    if !ACTIVE.load(Ordering::Acquire) || rel.starts_with('/') {
        return primary;
    }
    let rel_clean = rel.trim_start_matches("./");
    let simulated = sim_on();
    if simulated {
        tick();
    }
    let ps = packs();
    let Some(p) = ps.iter().find(|p| matches(&p.prefixes, rel_clean)) else {
        return primary;
    };
    if simulated {
        if p.state == ST_READY {
            return primary;
        }
        return Cow::Owned(format!("{HIDDEN}{rel_clean}"));
    }
    if std::path::Path::new(primary.as_ref()).exists() {
        return primary;
    }
    if p.state == ST_READY {
        if let Some(root) = &p.root {
            return Cow::Owned(format!("{}/{}", root.trim_end_matches('/'), rel_clean));
        }
    }
    primary
}

// ---- the simulation --------------------------------------------------------------

/// Turn the simulation on. `spec`: comma-separated `key=value`:
///   rate=<MB/s>        download speed (default 80)
///   fail=net@<f>       the first attempt fails with a network error at fraction f
///   fail=space         the first attempt fails at once for want of space
///   state=<file>       keep progress there (resume after a killed run)
///   reset              forget the state file's progress first
/// Packs declared before this call keep their state; call it first.
pub fn simulate(spec: &str) -> bool {
    let mut s = Sim {
        rate: 80.0,
        ..Default::default()
    };
    let mut reset = false;
    for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (k, v) = part.split_once('=').unwrap_or((part, ""));
        match k {
            "rate" => s.rate = v.parse::<f64>().unwrap_or(80.0).max(0.001),
            "fail" => {
                if v == "space" {
                    s.fail_at = Some(0.0);
                    s.fail_kind = ERR_SPACE;
                } else if let Some(f) = v.strip_prefix("net@") {
                    s.fail_at = Some(f.parse::<f64>().unwrap_or(0.0).clamp(0.0, 0.999));
                    s.fail_kind = ERR_NETWORK;
                } else if v == "net" {
                    s.fail_at = Some(0.0);
                    s.fail_kind = ERR_NETWORK;
                }
            }
            "state" => s.state_file = v.to_string(),
            "reset" => reset = true,
            _ => {}
        }
    }
    if reset && !s.state_file.is_empty() {
        let _ = std::fs::remove_file(&s.state_file);
    }
    *sim() = Some(s);
    ACTIVE.store(true, Ordering::Release);
    true
}

/// (done, ready) of a pack in the state file.
fn sim_saved(id: &str) -> (f64, bool) {
    let file = match sim().as_ref() {
        Some(s) if !s.state_file.is_empty() => s.state_file.clone(),
        _ => return (0.0, false),
    };
    let Ok(text) = std::fs::read_to_string(file) else {
        return (0.0, false);
    };
    for line in text.lines() {
        let mut it = line.split_whitespace();
        if it.next() == Some(id) {
            let done = it.next().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
            let ready = it.next() == Some("ready");
            return (done.clamp(0.0, 1.0), ready);
        }
    }
    (0.0, false)
}

fn sim_save(ps: &[Pack], s: &mut Sim) {
    if s.state_file.is_empty() {
        return;
    }
    let mut out = String::new();
    for p in ps {
        let st = if p.state == ST_READY {
            "ready"
        } else {
            "partial"
        };
        out.push_str(&format!("{} {:.6} {}\n", p.id, p.done, st));
    }
    let tmp = format!("{}.tmp", s.state_file);
    if std::fs::write(&tmp, out).is_ok() {
        let _ = std::fs::rename(&tmp, &s.state_file);
    }
    s.last_save = Some(Instant::now());
}

/// Move the simulated downloads on to now.
fn tick() {
    let mut sg = sim();
    let Some(s) = sg.as_mut() else { return };
    let mut ps = packs();
    let mut changed = false;
    // one download at a time, in the order asked (as the system queues them)
    let mut busy = false;
    for p in ps.iter_mut() {
        if p.state != ST_DOWNLOADING {
            continue;
        }
        let Some(t0) = p.started else { continue };
        if busy {
            // waiting its turn: its clock starts when the one before ends
            p.started = Some(Instant::now());
            p.done_at_start = p.done;
            continue;
        }
        busy = true;
        let secs = (p.bytes.max(1) as f64) / (s.rate * 1.0e6);
        let done = (p.done_at_start + t0.elapsed().as_secs_f64() / secs).min(1.0);
        if let Some(f) = s.fail_at {
            if p.attempts == 1 && p.done < f + 1e-9 && done >= f && s.fail_kind != ERR_SPACE {
                p.done = f.max(p.done);
                p.state = ST_FAILED;
                p.error = s.fail_kind;
                p.started = None;
                changed = true;
                busy = false;
                continue;
            }
        }
        p.done = done;
        if done >= 1.0 {
            p.state = ST_READY;
            p.started = None;
            changed = true;
            busy = false;
        }
    }
    let due = s
        .last_save
        .map(|t| t.elapsed().as_secs_f64() > 0.25)
        .unwrap_or(true);
    if changed || due {
        sim_save(&ps, s);
    }
}

// ---- the platform backend --------------------------------------------------------

#[cfg(any(target_os = "ios", target_os = "tvos"))]
use super::asset_packs_apple as backend;

#[cfg(not(any(target_os = "ios", target_os = "tvos")))]
mod backend {
    pub fn in_an_app() -> bool {
        false
    }
    pub fn local_root(_id: &str) -> Option<String> {
        None
    }
    pub fn start(id: &str, _bytes: u64) {
        super::set_ready(id, None);
    }
}

/// Forget every pack and the simulation (tests).
#[cfg(test)]
fn reset_all() {
    packs().clear();
    *sim() = None;
    ACTIVE.store(false, Ordering::Release);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    // The packs are process-wide; the tests take turns.
    static TURN: Mutex<()> = Mutex::new(());

    fn turn() -> std::sync::MutexGuard<'static, ()> {
        let g = TURN.lock().unwrap_or_else(|p| p.into_inner());
        reset_all();
        g
    }

    fn wait_until(id: &str, want: u8, secs: f64) -> bool {
        let t = Instant::now();
        while t.elapsed().as_secs_f64() < secs {
            if state(id) == want {
                return true;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        false
    }

    #[test]
    fn nothing_declared_resolves_unchanged() {
        let _g = turn();
        assert_eq!(
            resolve("assets/a/b.glb", Cow::Borrowed("/bundle/assets/a/b.glb")),
            "/bundle/assets/a/b.glb"
        );
    }

    #[test]
    fn desktop_without_simulation_is_ready_at_once() {
        let _g = turn();
        assert_eq!(declare("town", "assets/town/", 1000), ST_READY);
        assert_eq!(
            resolve("assets/town/x.glb", Cow::Borrowed("assets/town/x.glb")),
            "assets/town/x.glb"
        );
    }

    #[test]
    fn simulated_pack_hides_its_files_until_downloaded_then_shows_them() {
        let _g = turn();
        simulate("rate=1");
        assert_eq!(
            declare("town", "assets/town/,assets/extra.glb", 20_000),
            ST_ABSENT
        );
        // under the pack: hidden; outside it: as it was
        assert!(
            resolve("assets/town/x.glb", Cow::Borrowed("assets/town/x.glb")).starts_with(HIDDEN)
        );
        assert!(resolve("assets/extra.glb", Cow::Borrowed("assets/extra.glb")).starts_with(HIDDEN));
        assert_eq!(
            resolve("assets/hills/h.glb", Cow::Borrowed("assets/hills/h.glb")),
            "assets/hills/h.glb"
        );
        assert_eq!(request("town"), ST_DOWNLOADING);
        assert!(
            wait_until("town", ST_READY, 2.0),
            "20 kB at 1 MB/s is 20 ms"
        );
        assert_eq!(progress("town"), 1.0);
        assert_eq!(
            resolve("assets/town/x.glb", Cow::Borrowed("assets/town/x.glb")),
            "assets/town/x.glb"
        );
    }

    #[test]
    fn network_failure_keeps_progress_and_a_retry_resumes() {
        let _g = turn();
        simulate("rate=1,fail=net@0.5");
        declare("p", "assets/p/", 100_000);
        request("p");
        assert!(wait_until("p", ST_FAILED, 2.0));
        assert_eq!(error("p"), ERR_NETWORK);
        assert!(
            (progress("p") - 0.5).abs() < 1e-6,
            "stopped where it failed: {}",
            progress("p")
        );
        assert_eq!(request("p"), ST_DOWNLOADING);
        assert!(progress("p") >= 0.5, "a retry starts where it stopped");
        assert!(wait_until("p", ST_READY, 2.0));
        assert_eq!(error("p"), ERR_NONE);
    }

    #[test]
    fn not_enough_space_fails_at_once_and_a_retry_can_succeed() {
        let _g = turn();
        simulate("rate=10,fail=space");
        declare("p", "assets/p/", 1000);
        assert_eq!(request("p"), ST_FAILED);
        assert_eq!(error("p"), ERR_SPACE);
        assert_eq!(progress("p"), 0.0);
        request("p");
        assert!(wait_until("p", ST_READY, 2.0));
    }

    #[test]
    fn a_killed_run_resumes_from_the_state_file() {
        let _g = turn();
        let dir = std::env::temp_dir().join(format!("bloom_packs_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("packs.state");
        let spec = format!("rate=0.5,state={},reset", file.display());
        simulate(&spec);
        declare("big", "assets/big/", 1_000_000); // 2 s at 0.5 MB/s
        declare("small", "assets/small/", 1_000);
        request("small");
        assert!(wait_until("small", ST_READY, 1.0));
        request("big");
        std::thread::sleep(Duration::from_millis(400));
        let before = progress("big");
        assert!(before > 0.1 && before < 0.9, "partway: {before}");
        std::thread::sleep(Duration::from_millis(300)); // a save is due every 0.25 s
        progress("big");
        // the run dies here; a new one reads the file
        reset_all();
        simulate(&format!("rate=0.5,state={}", file.display()));
        assert_eq!(
            declare("small", "assets/small/", 1_000),
            ST_READY,
            "a finished pack stays finished"
        );
        assert_eq!(declare("big", "assets/big/", 1_000_000), ST_ABSENT);
        let resumed = progress("big");
        assert!(resumed >= before, "resumes at {resumed}, had {before}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn downloads_go_one_at_a_time_in_the_order_asked() {
        let _g = turn();
        // 1 s each: the check below holds while this thread is late by less than about 0.95 s
        // (a CI runner's thread was late by 100 ms when a lasted 100 ms, and b came out done).
        simulate("rate=0.1");
        declare("a", "assets/a/", 100_000);
        declare("b", "assets/b/", 100_000);
        request("a");
        request("b");
        std::thread::sleep(Duration::from_millis(50));
        assert!(progress("a") > 0.02);
        assert_eq!(progress("b"), 0.0, "b waits for a");
        assert!(wait_until("b", ST_READY, 4.0));
    }
}
