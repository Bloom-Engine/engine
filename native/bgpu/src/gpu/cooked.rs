//! Shaders cooked before the game runs, and found again when a pipeline is made. For every
//! backend of Bloom's own: nothing here knows what a cooked shader is.
//!
//! A pipeline asks for one entry point of a WGSL text with its constants and the lengths its
//! layout gives to arrays without one, and whatever else the backend's cooker must know: a
//! `Request`. Three steps:
//!
//! 1. A run that records (`Instance::record_shader_requests`, or the option
//!    `shaders.record=<folder>`) writes every request it makes to the folder, one file each. A game's run does the same as a test's: a pack holds what its runs
//!    asked for and nothing else.
//! 2. The backend's offline step cooks each request in every variant its devices may want
//!    and writes a pack (`write_pack`): `gpu::cook::pack`, which `bloom-cook shaders` runs.
//!    Vulkan's is `vulkan/cooked.rs`, Metal's `metal/cooked.rs`, Direct3D 12's
//!    `d3d12/cooked.rs`.
//! 3. A run with a pack (`Instance::use_shader_pack`, the option `shaders.pack=<file>`, or
//!    `use_pack`) takes its modules from it. A request that is not in it is said on stderr
//!    and cooked in the process as before, or in a strict run (`shaders.strict`) is an error. `counts` says how many
//!    came from where.
//!
//! A pack never stops a start. One that cannot be read (missing, cut short, changed: it
//! ends with a hash of the rest) is not used; one made by another cooker, or with none of
//! the variants this device wants, is not used for that backend. Each is said in one line
//! on stderr, and the shaders are cooked in the process as without a pack; in a strict run
//! they are errors.
//!
//! A module's key is a hash of the request and of the backend's variant bytes, which must
//! hold a version of its cooker: a pack made by another cooker then misses and cannot be
//! taken for a current one.

// Until every backend of Bloom's own uses it.
#![cfg_attr(not(any(bloom_vulkan, bloom_d3d12)), allow(dead_code))]

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, RwLock};

pub type Key = [u64; 2];

/// Two hashes of the same bytes that share nothing but the bytes. Not for secrets: it only
/// has to tell some thousands of shaders apart, the same way on every computer.
pub fn hash(bytes: &[u8]) -> Key {
    let (mut a, mut b) = (0xcbf2_9ce4_8422_2325u64, 0x9e37_79b9_7f4a_7c15u64);
    for byte in bytes {
        a = (a ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3);
        b = (b.rotate_left(5) ^ u64::from(*byte)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    }
    [a, b ^ (b >> 33)]
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Stage {
    Vertex,
    Fragment,
    Compute,
}

/// What a pipeline asks of a WGSL text.
pub struct Request<'a> {
    /// The backend that asks: its section of a pack ("SPV1", "MTL1").
    pub tag: [u8; 4],
    pub wgsl: &'a str,
    pub stage: Stage,
    pub entry: Option<&'a str>,
    /// Sorted by name.
    pub constants: Vec<(String, f64)>,
    /// (group, binding, length) of every array of the pipeline's layout, sorted.
    pub arrays: Vec<(u32, u32, u32)>,
    /// What else the backend's cooker must know, in its own form.
    pub own: Vec<u8>,
}

fn put(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend((bytes.len() as u32).to_le_bytes());
    out.extend(bytes);
}

/// Reads what `put` and its like wrote.
struct Cursor<'a>(&'a [u8]);

impl<'a> Cursor<'a> {
    fn take(&mut self, count: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(count)?;
        self.0 = tail;
        Some(head)
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn text(&mut self) -> Option<&'a str> {
        let count = self.u32()? as usize;
        std::str::from_utf8(self.take(count)?).ok()
    }
}

impl Request<'_> {
    /// All of the request but the text.
    fn rest(&self) -> Vec<u8> {
        let mut out = self.tag.to_vec();
        out.extend([self.stage as u8, u8::from(self.entry.is_some())]);
        put(&mut out, self.entry.unwrap_or_default().as_bytes());
        out.extend((self.constants.len() as u32).to_le_bytes());
        for (name, value) in &self.constants {
            put(&mut out, name.as_bytes());
            out.extend(value.to_bits().to_le_bytes());
        }
        out.extend((self.arrays.len() as u32).to_le_bytes());
        for (group, binding, length) in &self.arrays {
            for number in [group, binding, length] {
                out.extend(number.to_le_bytes());
            }
        }
        put(&mut out, &self.own);
        out
    }

    /// The name of the module for one variant. `text` is `hash` of the WGSL, which the
    /// shader module keeps. `variant` is the backend's: what kind of device, and the version
    /// of its cooker.
    pub fn key(&self, text: Key, variant: &[u8]) -> Key {
        let mut bytes = self.rest();
        bytes.extend(text[0].to_le_bytes());
        bytes.extend(text[1].to_le_bytes());
        bytes.extend(variant);
        hash(&bytes)
    }

    /// The file of a request.
    pub fn written(&self) -> Vec<u8> {
        let mut out = b"BLRQ1".to_vec();
        put(&mut out, &self.rest());
        put(&mut out, self.wgsl.as_bytes());
        out
    }
}

/// A request read back from a file of `written`. The strings are the file's.
pub fn read(bytes: &[u8]) -> Option<Request<'_>> {
    let mut all = Cursor(bytes);
    if all.take(5)? != b"BLRQ1" {
        return None;
    }
    let count = all.u32()? as usize;
    let mut rest = Cursor(all.take(count)?);
    let wgsl = all.text()?;
    let tag = rest.take(4)?.try_into().ok()?;
    let stage = match rest.take(1)?[0] {
        0 => Stage::Vertex,
        1 => Stage::Fragment,
        2 => Stage::Compute,
        _ => return None,
    };
    let named = rest.take(1)?[0] == 1;
    let entry = rest.text()?;
    let mut constants = Vec::new();
    for _ in 0..rest.u32()? {
        let name = rest.text()?.to_owned();
        constants.push((name, f64::from_bits(rest.u64()?)));
    }
    let mut arrays = Vec::new();
    for _ in 0..rest.u32()? {
        arrays.push((rest.u32()?, rest.u32()?, rest.u32()?));
    }
    let count = rest.u32()? as usize;
    let own = rest.take(count)?.to_vec();
    Some(Request {
        tag,
        wgsl,
        stage,
        entry: named.then_some(entry),
        constants,
        arrays,
        own,
    })
}

// ------------------------------------------------------------------ the pack

const PACK: &[u8; 8] = b"BLPACK02";
/// Where each module is in the pack's bytes.
pub(crate) struct Pack {
    bytes: Source,
    /// The file it was read from, if it was.
    path: Option<PathBuf>,
    /// Which run asked for what is in it, in its maker's words.
    about: String,
    /// Each backend's section: its cooker and the names of its variants.
    sections: HashMap<[u8; 4], (Vec<u8>, Vec<String>)>,
    /// Backend and key to (place of the name, bytes of the name, bytes of the module).
    places: HashMap<([u8; 4], Key), (u64, u32, u32)>,
    /// The backends whose section this process does not use, once said.
    refused: Mutex<HashSet<[u8; 4]>>,
    /// The backends whose section was found to fit.
    fits: Mutex<HashSet<[u8; 4]>>,
}

/// The file, all little-endian: `PACK`; a text about it; the number of sections; for each
/// section four bytes naming a backend, its cooker's version (a length and the bytes), the
/// number of its variants and their names (texts), and the number of its modules, then for
/// each module its key, the length of its name, the bytes of its payload, the name, the
/// payload; last, `hash` of all before it. A text is a length and UTF-8. The text about it
/// goes out with the game: no names of people, computers or folders in it.
pub(crate) fn open(path: &Path) -> std::io::Result<Pack> {
    let mut file = File::open(path)?;
    let mut all = Vec::new();
    file.read_to_end(&mut all)?;
    // The file is kept, not its bytes: a module is read when it is asked for.
    let mut pack = index(&all)?;
    pack.bytes = Source::File(Mutex::new(file));
    pack.path = Some(path.to_owned());
    Ok(pack)
}

/// A pack from its bytes, kept.
pub(crate) fn from_bytes(all: Vec<u8>) -> std::io::Result<Pack> {
    let mut pack = index(&all)?;
    pack.bytes = Source::Bytes(all);
    Ok(pack)
}

/// Where a pack's modules are read from.
enum Source {
    File(Mutex<File>),
    Bytes(Vec<u8>),
}

/// The pack's index, checked against its hash; its bytes are the caller's to give it.
fn index(all: &[u8]) -> std::io::Result<Pack> {
    let bad = |what: &str| {
        let what = format!("not a whole pack of shaders: {what}");
        std::io::Error::new(std::io::ErrorKind::InvalidData, what)
    };
    if all.len() < PACK.len() + 16 || &all[..PACK.len()] != PACK {
        return Err(bad("no pack's header (another version of the format?)"));
    }
    let (body, end) = all.split_at(all.len() - 16);
    let [a, b] = hash(body);
    if end != [a.to_le_bytes(), b.to_le_bytes()].concat() {
        return Err(bad(
            "its bytes are not those it was written with (cut short or changed)",
        ));
    }
    let bad = || bad("its index does not fit its bytes");
    let mut cursor = Cursor(&body[PACK.len()..]);
    let about = cursor.text().ok_or_else(bad)?.to_owned();
    let (mut sections, mut places) = (HashMap::new(), HashMap::new());
    for _ in 0..cursor.u32().ok_or_else(bad)? {
        let tag: [u8; 4] = cursor
            .take(4)
            .and_then(|tag| tag.try_into().ok())
            .ok_or_else(bad)?;
        let count = cursor.u32().ok_or_else(bad)? as usize;
        let cooker = cursor.take(count).ok_or_else(bad)?.to_vec();
        let mut variants = Vec::new();
        for _ in 0..cursor.u32().ok_or_else(bad)? {
            variants.push(cursor.text().ok_or_else(bad)?.to_owned());
        }
        sections.insert(tag, (cooker, variants));
        for _ in 0..cursor.u32().ok_or_else(bad)? {
            let key = [cursor.u64().ok_or_else(bad)?, cursor.u64().ok_or_else(bad)?];
            let name = cursor.u32().ok_or_else(bad)?;
            let payload = cursor.u32().ok_or_else(bad)?;
            let place = (body.len() - cursor.0.len()) as u64;
            cursor
                .take(name as usize + payload as usize)
                .ok_or_else(bad)?;
            places.insert((tag, key), (place, name, payload));
        }
    }
    if !cursor.0.is_empty() {
        return Err(bad());
    }
    Ok(Pack {
        bytes: Source::Bytes(Vec::new()),
        path: None,
        about,
        sections,
        places,
        refused: Mutex::default(),
        fits: Mutex::default(),
    })
}

impl Pack {
    /// How many modules it holds.
    pub(crate) fn modules(&self) -> usize {
        self.places.len()
    }

    /// Which run asked for what is in it, in its maker's words.
    pub(crate) fn about(&self) -> &str {
        &self.about
    }

    /// Whether this backend's section is for this build and this device: made by `cooker`,
    /// with the variant `variant_name`. Said once when it is not.
    fn fits(&self, tag: [u8; 4], cooker: &[u8], variant_name: &str) -> Result<(), String> {
        if self
            .fits
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&tag)
        {
            return Ok(());
        }
        let backend = String::from_utf8_lossy(&tag).into_owned();
        let why = match self.sections.get(&tag) {
            None => Some(format!("it has no {backend} section")),
            Some((made, _)) if made.as_slice() != cooker => Some(format!(
                "its {backend} modules were made by another version of the cooker than this build's"
            )),
            Some((_, variants)) if !variants.iter().any(|v| v == variant_name) => Some(format!(
                "it has no {backend} modules for {variant_name} (it has {})",
                variants.join(", ")
            )),
            Some(_) => None,
        };
        match why {
            None => {
                self.fits
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(tag);
                Ok(())
            }
            Some(why) => {
                let what = format!("the pack of cooked shaders is not used: {why}");
                if self
                    .refused
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(tag)
                {
                    eprintln!("gpu shaders: {what}; they are cooked in the process");
                }
                Err(what)
            }
        }
    }

    /// The entry point's name in the module, and the module.
    fn get(&self, tag: [u8; 4], key: Key) -> Option<(String, Vec<u8>)> {
        let (place, name, payload) = *self.places.get(&(tag, key))?;
        let length = name as usize + payload as usize;
        let mut bytes = match &self.bytes {
            Source::File(file) => {
                let mut bytes = vec![0; length];
                let mut file = file.lock().unwrap_or_else(|e| e.into_inner());
                file.seek(SeekFrom::Start(place)).ok()?;
                file.read_exact(&mut bytes).ok()?;
                bytes
            }
            Source::Bytes(all) => all.get(place as usize..)?.get(..length)?.to_vec(),
        };
        let payload = bytes.split_off(name as usize);
        Some((String::from_utf8(bytes).ok()?, payload))
    }
}

/// A pack of one backend's modules: (key, the entry point's name, the module). `cooker` is
/// the version of the cooker that made them, as the backend gives it to `find`; `variants`
/// names the variants they are for, as `find` is given them.
pub fn write_pack(
    path: &Path,
    about: &str,
    tag: [u8; 4],
    cooker: &[u8],
    variants: &[String],
    modules: &[(Key, String, Vec<u8>)],
) -> std::io::Result<()> {
    File::create(path)?.write_all(&pack_bytes(about, tag, cooker, variants, modules))
}

/// The bytes of the pack `write_pack` writes.
pub fn pack_bytes(
    about: &str,
    tag: [u8; 4],
    cooker: &[u8],
    variants: &[String],
    modules: &[(Key, String, Vec<u8>)],
) -> Vec<u8> {
    let mut out = PACK.to_vec();
    put(&mut out, about.as_bytes());
    out.extend(1u32.to_le_bytes());
    out.extend(tag);
    put(&mut out, cooker);
    out.extend((variants.len() as u32).to_le_bytes());
    for variant in variants {
        put(&mut out, variant.as_bytes());
    }
    out.extend((modules.len() as u32).to_le_bytes());
    for (key, name, payload) in modules {
        out.extend(key[0].to_le_bytes());
        out.extend(key[1].to_le_bytes());
        out.extend((name.len() as u32).to_le_bytes());
        out.extend((payload.len() as u32).to_le_bytes());
        out.extend(name.as_bytes());
        out.extend(payload);
    }
    let [a, b] = hash(&out);
    out.extend(a.to_le_bytes());
    out.extend(b.to_le_bytes());
    out
}

// ------------------------------------------------------------------ at run time

/// Modules taken from the pack, and cooked in the process, since it began.
static FOUND: AtomicU64 = AtomicU64::new(0);
static MISSED: AtomicU64 = AtomicU64::new(0);

/// The pack in use, and where requests are recorded: process-wide, set by an instance
/// (`apply`, `use_shader_pack`, `record_into`) or by `use_pack`.
static IN_USE: RwLock<Option<Pack>> = RwLock::new(None);
static RECORD: RwLock<Option<Arc<dyn crate::gpu::cook::ShaderRequestSink>>> = RwLock::new(None);

/// Whether a request not in the pack is an error (`shaders.strict`).
fn strict() -> bool {
    crate::gpu::vocab::SHADERS_STRICT.get() == Some(true)
}

/// What an instance's options say of cooked shaders (`CookedShaders`), after `strict` is set:
/// a folder to record into, a pack to use. The pack in use already is not read again.
pub(crate) fn apply(options: &crate::gpu::CookedShaders) {
    if let Some(folder) = &options.record {
        let sink = crate::gpu::cook::FolderSink::new(folder);
        record_into(Some(Arc::new(sink)));
    }
    let Some(path) = &options.pack else {
        return;
    };
    let pack = IN_USE.read().unwrap_or_else(|e| e.into_inner());
    if pack.as_ref().and_then(|pack| pack.path.as_deref()) == Some(path.as_path()) {
        return;
    }
    drop(pack);
    // A pack that cannot be read is said and not used, once: a later instance with the same
    // options does not try again. A strict run stops on it.
    static UNREAD: Mutex<Option<PathBuf>> = Mutex::new(None);
    let mut unread = UNREAD.lock().unwrap_or_else(|e| e.into_inner());
    if unread.as_deref() == Some(path.as_path()) {
        return;
    }
    match opened(path) {
        Ok(pack) => *IN_USE.write().unwrap_or_else(|e| e.into_inner()) = Some(pack),
        Err(error) => {
            stop_if_strict(strict(), path, &error);
            not_used(path, &error);
            *unread = Some(path.clone());
        }
    }
}

/// Requests are recorded into `sink` from now on; `None`: no longer.
pub(crate) fn record_into(sink: Option<Arc<dyn crate::gpu::cook::ShaderRequestSink>>) {
    *RECORD.write().unwrap_or_else(|e| e.into_inner()) = sink;
}

/// `pack` is the pack in use from now on, in place of any before; the number of its modules.
pub(crate) fn use_shader_pack(pack: Pack) -> usize {
    let (modules, about) = (pack.places.len(), &pack.about);
    eprintln!("gpu shaders: a pack of {modules} cooked modules ({about})");
    *IN_USE.write().unwrap_or_else(|e| e.into_inner()) = Some(pack);
    modules
}

fn opened(path: &Path) -> std::io::Result<Pack> {
    let pack = open(path)?;
    let (modules, about) = (pack.places.len(), &pack.about);
    eprintln!("gpu shaders: a pack of {modules} cooked modules ({about})");
    Ok(pack)
}

/// A strict run stops on a pack that cannot be read.
fn stop_if_strict(strict: bool, path: &Path, error: &std::io::Error) {
    if strict {
        panic!("gpu: {}: {error}", path.display());
    }
}

/// The one line for a pack that cannot be read.
fn not_used(path: &Path, error: &std::io::Error) {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    eprintln!(
        "gpu shaders: the pack {name} is not used ({error}); shaders are cooked in the process"
    );
}

/// The pack the app ships, by its path: where there is no environment to name it. Before
/// the first pipeline is made; in place of any pack named before. A pack that cannot be
/// read is said on stderr and not used, and the error is returned: the app goes on.
pub fn use_pack(path: &Path) -> std::io::Result<()> {
    let pack = opened(path).inspect_err(|error| not_used(path, error))?;
    *IN_USE.write().unwrap_or_else(|e| e.into_inner()) = Some(pack);
    Ok(())
}

/// The app's pack if it has one: `use_pack` on `path` if a file is there, and nothing,
/// not even a line, if none is. The number of modules if one is used. A strict run stops on
/// a pack that is there but cannot be read, as it does on one named by `shaders.pack`.
pub fn use_pack_if_there(path: &Path) -> Option<usize> {
    if !path.is_file() {
        return None;
    }
    if let Err(error) = use_pack(path) {
        stop_if_strict(strict(), path, &error);
        return None;
    }
    let pack = IN_USE.read().unwrap_or_else(|e| e.into_inner());
    pack.as_ref().map(|pack| pack.places.len())
}

/// A module `find` gave that the backend could not use after all (Metal refused the
/// library): counted as cooked in the process, not as from the pack, and said. `Err` in a
/// strict run, which cooks nothing in the process.
pub fn not_loaded(what: String) -> Result<(), String> {
    moved_to_missed();
    if strict() {
        return Err(what);
    }
    eprintln!("gpu shaders: {what}; cooked now");
    Ok(())
}

fn moved_to_missed() {
    FOUND.fetch_sub(1, Relaxed);
    MISSED.fetch_add(1, Relaxed);
}

/// `counts` in a line on stderr, if a pack is in use: for a proof run to read without
/// being strict. Said when a renderer's prewarm ends.
pub fn say_counts() {
    if let Some((found, missed)) = counts() {
        eprintln!("gpu shaders: {found} from the pack, {missed} cooked in the process");
    }
}

/// (from the pack, cooked in the process), if a pack is in use.
pub fn counts() -> Option<(u64, u64)> {
    let pack = IN_USE.read().unwrap_or_else(|e| e.into_inner());
    pack.as_ref()?;
    Some((FOUND.load(Relaxed), MISSED.load(Relaxed)))
}

/// The module for a request and a variant, from the pack: the entry point's name in it, and
/// its bytes. `None`: the backend cooks it now. `Err`: it is not in the pack and the run is
/// strict. `variant_name` is what the pack names the variant by, and `cooker` the version of
/// the backend's cooker (both as given to `write_pack`): a pack whose section has another
/// cooker or not this variant is not used.
pub fn find(
    request: &Request<'_>,
    text: Key,
    variant: &[u8],
    variant_name: &str,
    cooker: &[u8],
) -> Result<Option<(String, Vec<u8>)>, String> {
    let sink = RECORD.read().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(sink) = sink {
        // Each time, whatever the variant: the sink keeps one of each (`ShaderRequest::name`).
        sink.record(&crate::gpu::cook::ShaderRequest::of(request));
    }
    let strict = strict();
    let pack = IN_USE.read().unwrap_or_else(|e| e.into_inner());
    let Some(pack) = pack.as_ref() else {
        return Ok(None);
    };
    if let Err(what) = pack.fits(request.tag, cooker, variant_name) {
        MISSED.fetch_add(1, Relaxed);
        return if strict { Err(what) } else { Ok(None) };
    }
    if let Some(found) = pack.get(request.tag, request.key(text, variant)) {
        FOUND.fetch_add(1, Relaxed);
        return Ok(Some(found));
    }
    MISSED.fetch_add(1, Relaxed);
    // Said every time, so that the pack can be completed: a run that records writes the
    // request itself.
    let (stage, entry) = (request.stage, request.entry);
    let what = format!(
        "not in the pack of cooked shaders: {stage:?} {entry:?} of text {:016x}{:016x}, variant {variant_name}, constants {:?}, arrays {:?}",
        text[0], text[1], request.constants, request.arrays
    );
    if strict {
        return Err(what);
    }
    eprintln!("gpu shaders: {what}; cooked now");
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(k: f64) -> Request<'static> {
        Request {
            tag: *b"TEST",
            wgsl: "the text",
            stage: Stage::Fragment,
            entry: None,
            constants: vec![("k".to_owned(), k)],
            arrays: vec![(1, 2, 64)],
            own: vec![5, 6],
        }
    }

    /// A request comes back from its file as it went in, and a pack gives back what it got.
    #[test]
    fn requests_and_packs_are_read_as_written() {
        let asked = request(2.0);
        let bytes = asked.written();
        let back = read(&bytes).expect("a request");
        let text = hash(asked.wgsl.as_bytes());
        assert_eq!(back.key(text, &[1, 0]), asked.key(text, &[1, 0]));
        assert_eq!(
            (back.tag, back.stage, &back.own),
            (asked.tag, asked.stage, &asked.own)
        );
        let mut other = request(2.0);
        other.own = vec![5, 7];
        let keys = [
            asked.key(text, &[0, 0]),
            asked.key(text, &[0, 1]),
            asked.key(text, &[1, 0]),
            request(3.0).key(text, &[0, 0]),
            other.key(text, &[0, 0]),
        ];
        for (at, key) in keys.iter().enumerate() {
            assert!(!keys[..at].contains(key), "two variants with one key");
        }

        let path = std::env::temp_dir().join(format!("bloom-pack-{}.test", std::process::id()));
        let modules = [
            (keys[0], "main".to_owned(), vec![1, 2, 3, 4]),
            (keys[3], "other".to_owned(), vec![7]),
        ];
        let names = ["one".to_owned(), "two".to_owned()];
        write_pack(&path, "a test", *b"TEST", &[9, 8], &names, &modules).unwrap();
        let pack = open(&path).unwrap();
        assert_eq!(pack.about, "a test");
        assert_eq!(
            pack.get(*b"TEST", keys[0]),
            Some(("main".to_owned(), vec![1, 2, 3, 4]))
        );
        assert_eq!(
            pack.get(*b"TEST", keys[3]),
            Some(("other".to_owned(), vec![7]))
        );
        assert_eq!(pack.get(*b"TEST", keys[1]), None);
        assert_eq!(pack.get(*b"ELSE", keys[0]), None);
        let _ = std::fs::remove_file(path);
    }

    fn a_pack(name: &str) -> (PathBuf, Vec<u8>) {
        let path = std::env::temp_dir().join(format!("bloom-pack-{}-{name}", std::process::id()));
        let modules = [([1, 2], "main".to_owned(), vec![7; 100])];
        write_pack(
            &path,
            "a test",
            *b"TEST",
            &[9, 8],
            &["one".to_owned()],
            &modules,
        )
        .unwrap();
        let bytes = std::fs::read(&path).unwrap();
        (path, bytes)
    }

    /// A pack from its bytes gives what the same pack from its file gives; bytes cut short are
    /// not a pack.
    #[test]
    fn a_pack_from_bytes_gives_what_its_file_gives() {
        let (path, mut bytes) = a_pack("bytes");
        let file = open(&path).unwrap();
        let kept = from_bytes(bytes.clone()).unwrap();
        let module = Some(("main".to_owned(), vec![7; 100]));
        assert_eq!(file.get(*b"TEST", [1, 2]), module);
        assert_eq!(kept.get(*b"TEST", [1, 2]), module);
        assert_eq!(kept.get(*b"TEST", [2, 1]), None);
        assert_eq!((kept.modules(), kept.about()), (1, "a test"));
        bytes.pop();
        let error = crate::gpu::cook::ShaderPack::from_bytes(bytes).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        let _ = std::fs::remove_file(path);
    }

    /// A folder sink writes a request once, named as it always was, and the folder reads back.
    #[test]
    fn a_folder_sink_keeps_one_file_a_request() {
        use crate::gpu::cook::{FolderSink, ShaderRequest, ShaderRequestSink};
        let folder = std::env::temp_dir().join(format!("bloom-sink-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        let sink = FolderSink::new(&folder);
        let asked = request(2.0);
        let recorded = ShaderRequest::of(&asked);
        sink.record(&recorded);
        sink.record(&recorded);
        let [a, b] = asked.key(hash(asked.wgsl.as_bytes()), &[]);
        assert_eq!(recorded.name(), format!("{a:016x}{b:016x}"));
        let files: Vec<PathBuf> = std::fs::read_dir(&folder)
            .unwrap()
            .flatten()
            .map(|entry| entry.path())
            .collect();
        let named = folder.join(format!("{}.request", recorded.name()));
        assert_eq!(files, vec![named.clone()]);
        assert_eq!(std::fs::read(&named).unwrap(), asked.written());
        let back = crate::gpu::cook::requests_in(&[&folder]).unwrap();
        assert_eq!(back, vec![recorded]);
        let _ = std::fs::remove_dir_all(folder);
    }

    /// A module that came from the pack but was not loaded counts as cooked in the process.
    /// (Only this test moves the counts without a pack: `find` counts nothing without one.)
    #[test]
    fn a_module_not_loaded_counts_as_cooked() {
        let (found, missed) = (FOUND.load(Relaxed), MISSED.load(Relaxed));
        FOUND.fetch_add(1, Relaxed);
        moved_to_missed();
        assert_eq!(
            (FOUND.load(Relaxed), MISSED.load(Relaxed)),
            (found, missed + 1)
        );
    }

    /// A strict run stops on a pack it cannot read; one that is not strict goes on.
    #[test]
    fn a_strict_run_stops_on_a_bad_pack() {
        let (path, whole) = a_pack("strict");
        std::fs::write(&path, &whole[..whole.len() / 2]).unwrap();
        let error = open(&path).err().unwrap();
        stop_if_strict(false, &path, &error);
        let stopped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            stop_if_strict(true, &path, &error)
        }));
        assert!(stopped.is_err());
        let _ = std::fs::remove_file(path);
    }

    /// No pack where the app looks for one: nothing used, nothing said, no error.
    #[test]
    fn a_missing_pack_is_no_pack() {
        let path = std::env::temp_dir().join(format!("bloom-pack-{}-none", std::process::id()));
        assert_eq!(use_pack_if_there(&path), None);
    }

    /// A pack cut short, or with a byte changed anywhere, is not opened: `use_pack` says so
    /// and returns the error, and no pack is put in place.
    #[test]
    fn a_pack_cut_short_or_changed_is_not_used() {
        let (path, whole) = a_pack("bad");
        assert!(open(&path).is_ok());
        let mut bad_ones = vec![
            whole[..whole.len() - 1].to_vec(),
            whole[..whole.len() / 2].to_vec(),
            whole[..4].to_vec(),
            Vec::new(),
        ];
        for at in [0, 9, 20, whole.len() / 2, whole.len() - 20, whole.len() - 1] {
            let mut changed = whole.clone();
            changed[at] ^= 0x10;
            bad_ones.push(changed);
        }
        for bad in bad_ones {
            std::fs::write(&path, &bad).unwrap();
            let error = open(&path).err().expect("a bad pack is not opened");
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
            assert!(use_pack(&path).is_err());
            assert_eq!(use_pack_if_there(&path), None);
        }
        let _ = std::fs::remove_file(path);
    }

    /// A pack made by another cooker, without this device's variant, or without this
    /// backend's section is not used for that backend, and says so once.
    #[test]
    fn a_pack_for_another_cooker_or_variant_is_not_used() {
        let (path, _) = a_pack("other");
        let pack = open(&path).unwrap();
        assert!(pack
            .fits(*b"TEST", &[9, 7], "one")
            .unwrap_err()
            .contains("another version"));
        assert!(pack
            .fits(*b"TEST", &[9, 8], "two")
            .unwrap_err()
            .contains("no TEST modules for two"));
        assert!(pack
            .fits(*b"ELSE", &[9, 8], "one")
            .unwrap_err()
            .contains("no ELSE section"));
        assert!(pack.refused.lock().unwrap().contains(b"TEST"));

        let pack = open(&path).unwrap();
        assert_eq!(pack.fits(*b"TEST", &[9, 8], "one"), Ok(()));
        assert_eq!(pack.fits(*b"TEST", &[9, 8], "one"), Ok(()));
        let _ = std::fs::remove_file(path);
    }
}
