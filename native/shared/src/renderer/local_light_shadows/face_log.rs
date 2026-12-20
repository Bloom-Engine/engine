//! `BLOOM_SHADOW_FACELOG="x,y,z[,from,to]"`: a debug log of the shadow cube
//! faces of the local lights near one point.
//!
//! `BLOOM_SHADOW_FACELOG="node:<handle>[,from,to]"` (a scene node) or
//! `"model:<handle>[,from,to]"` (a model drawn with `drawModel`, every mesh of
//! it) follows one caster instead: the faces of the lights whose reach meets
//! its shadow bounds this frame, and the sun's shadow where it stands (see
//! [`sun_log`]): the cascade that covers it, the texel there, the receiver
//! offset and bias, whether the cascade's cache was redrawn, and the character
//! tile over it if there is one.
//!
//! For each shadowed light within [`RADIUS`] metres of `x,y,z`, on frames
//! `from` to `to` (inclusive; the local-light shadow pass's own frame count,
//! which starts at 1; all frames when left out), every cube face prints which
//! casters it treats as cached (static) and which as moving, as changes
//! against what it last printed, and every draw into its cached and live
//! layers. Each caster is named by its handle (scene node, cached model and
//! mesh, immediate draw, ray proxy) and its glTF material name where there is
//! one. It tells a cache fault (the caster is listed for the face but its
//! shadow is missing or stale) from a placement fault (the caster is not
//! listed: its bounds, `local_cast` or the face's frustum).
//!
//! `BLOOM_SHADOW_FACELOG_MOVING=0` leaves out the moving casters: a face is
//! printed only when its cached casters change, its summary still counting
//! the movers.
//!
//! The variables are read once. Unset, the pass pays one `Option` check per
//! face and allocates nothing. A run prints at most [`MAX_LINES`] lines.

use super::{same_place, CasterNames, CasterOrigin, FacePlan, PassInputs, ShadowDrawEntry, Slot};

#[path = "sun_log.rs"]
pub(crate) mod sun_log;

/// Lights within this distance of the point are logged, in metres.
const RADIUS: f32 = 2.5;
/// Lines printed per run before the log goes quiet.
const MAX_LINES: u32 = 10_000;

/// What the log follows.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Target {
    /// The lights within [`RADIUS`] of a point.
    Point([f32; 3]),
    /// A scene node, by its handle's bits, as [`CasterOrigin::Node`].
    Node(u64),
    /// Every mesh of a cached model, as [`CasterOrigin::Model`]: by its
    /// handle's bits, as the model cache keys it (`drawModel`'s skinned and
    /// rigid draws, material draws and figures all go by them).
    Model(u64),
}

impl Target {
    /// The caster is (part of) the node or model followed.
    fn is(self, origin: CasterOrigin) -> bool {
        match (self, origin) {
            (Target::Node(bits), CasterOrigin::Node(other)) => bits == other,
            (Target::Model(handle), CasterOrigin::Model { model, .. }) => handle == model,
            _ => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Config {
    target: Target,
    from: u64,
    to: u64,
    /// Print the moving casters, not only their count.
    moving: bool,
}

/// `"x,y,z"`, `"node:<handle>"` or `"model:<handle>"`, each with `",from,to"`
/// or without. Anything else (a field that does not parse, four fields,
/// `from > to`) is rejected rather than half used.
fn parse(value: &str) -> Option<Config> {
    let fields: Vec<&str> = value.split(',').map(str::trim).collect();
    let (target, rest) = if let Some(handle) = fields[0].strip_prefix("node:") {
        // (a node's handle is the number the game holds, an f64)
        let handle = handle
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|h| h.is_finite())?;
        (Target::Node(handle.to_bits()), &fields[1..])
    } else if let Some(handle) = fields[0].strip_prefix("model:") {
        // (the number the game holds, an f64, as for a node: the model cache is keyed by
        // its bits, so a plain integer parse never matched a model)
        let handle = handle
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|h| h.is_finite())?;
        (Target::Model(handle.to_bits()), &fields[1..])
    } else {
        if fields.len() < 3 {
            return None;
        }
        let mut at = [0.0f32; 3];
        for (axis, field) in at.iter_mut().zip(&fields) {
            *axis = field
                .parse::<f32>()
                .ok()
                .filter(|value| value.is_finite())?;
        }
        (Target::Point(at), &fields[3..])
    };
    let (from, to) = match rest {
        [] => (0, u64::MAX),
        [from, to] => (from.parse().ok()?, to.parse().ok()?),
        _ => return None,
    };
    (from <= to).then_some(Config {
        target,
        from,
        to,
        moving: true,
    })
}

#[cfg(test)]
thread_local! {
    /// A test's own setting, in place of the environment's, on its thread.
    static TEST_CONFIG: std::cell::Cell<Option<Config>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn set_test_config(value: &str) {
    TEST_CONFIG.set(parse(value));
}

fn config() -> Option<Config> {
    #[cfg(test)]
    if let Some(config) = TEST_CONFIG.get() {
        return Some(config);
    }
    static CONFIG: std::sync::OnceLock<Option<Config>> = std::sync::OnceLock::new();
    *CONFIG.get_or_init(|| {
        let value = std::env::var("BLOOM_SHADOW_FACELOG").ok()?;
        let Some(mut config) = parse(&value) else {
            eprintln!(
                "bloom: BLOOM_SHADOW_FACELOG={value:?} ignored, expected \"x,y,z\", \"node:<handle>\" or \"model:<handle>\", each with an optional \",from,to\""
            );
            return None;
        };
        config.moving = std::env::var("BLOOM_SHADOW_FACELOG_MOVING")
            .map_or(true, |value| value.trim() != "0");
        Some(config)
    })
}

/// A static caster: its content signature (stable while it stays put), then
/// where it came from and its size.
type Static = (u64, CasterOrigin, u32);
/// A moving caster, whose signature changes every frame: where it came from
/// and its size. Immediate draws go by size alone, their order being
/// whatever the game drew first this frame.
type Moving = (CasterOrigin, u32);
/// An immediate draw, whichever it was this frame.
const ANY_DRAW: CasterOrigin = CasterOrigin::Immediate(u32::MAX);

fn moving_key(entry: &ShadowDrawEntry) -> Moving {
    let origin = match entry.origin {
        CasterOrigin::Immediate(_) => ANY_DRAW,
        origin => origin,
    };
    (origin, entry.index_count)
}

/// What left and what came between two sorted lists of movers, as multisets
/// (two movers alike count twice).
fn moving_diff(old: &[Moving], new: &[Moving]) -> (Vec<Moving>, Vec<Moving>) {
    let (mut gone, mut came) = (Vec::new(), Vec::new());
    let (mut old, mut new) = (old.iter().peekable(), new.iter().peekable());
    loop {
        match (old.peek(), new.peek()) {
            (Some(&&a), Some(&&b)) if a == b => {
                old.next();
                new.next();
            }
            (Some(&&a), Some(&&b)) if a < b => {
                gone.push(a);
                old.next();
            }
            (_, Some(&&b)) => {
                came.push(b);
                new.next();
            }
            (Some(&&a), None) => {
                gone.push(a);
                old.next();
            }
            (None, None) => return (gone, came),
        }
    }
}

/// What one face listed when it was last logged.
struct Logged {
    slot: usize,
    face: usize,
    /// The light the slot held then: another light in the slot starts afresh.
    position: [f32; 3],
    statics: Vec<Static>,
    moving: Vec<Moving>,
}

pub(super) struct FaceLog {
    config: Config,
    /// With a node or model followed: its casters' bounds this frame (none
    /// when it casts nothing this frame).
    bounds: Option<([f32; 3], [f32; 3])>,
    logged: Vec<Logged>,
    statics: Vec<Static>,
    moving: Vec<Moving>,
    lines: u32,
}

/// Prints one line while the run's budget lasts.
fn emit(lines: &mut u32, args: std::fmt::Arguments<'_>) {
    if *lines >= MAX_LINES {
        return;
    }
    eprintln!("bloom: shadow facelog: {args}");
    *lines += 1;
    if *lines == MAX_LINES {
        eprintln!("bloom: shadow facelog: {MAX_LINES} lines printed, the rest left out");
    }
}

/// A caster's handle and, where the renderer has one, its material's name.
struct Named<'a>(CasterOrigin, &'a CasterNames<'a>);

impl std::fmt::Display for Named<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let model_material = |model: u64, mesh: u32| {
            self.1
                .models
                .get(&model)
                .and_then(|meshes| meshes.as_ref()?.get(mesh as usize))
                .and_then(|mesh| mesh.material_name.clone())
        };
        let (material, kind) = match self.0 {
            CasterOrigin::Node(bits) => {
                let handle = f64::from_bits(bits);
                write!(f, "node {handle}")?;
                let node = self.1.scene.nodes.get(handle);
                let mesh = node.and_then(|node| node.shared_model_mesh());
                (mesh.and_then(|mesh| mesh.material_name.clone()), "")
            }
            ANY_DRAW => {
                f.write_str("immediate draw")?;
                (None, "")
            }
            CasterOrigin::Immediate(order) => {
                write!(f, "immediate draw {order}")?;
                (None, "")
            }
            CasterOrigin::Model { model, mesh } => {
                write!(f, "model {} mesh {mesh}", f64::from_bits(model))?;
                (model_material(model, mesh), "")
            }
            CasterOrigin::Proxy { model, mesh } => {
                write!(f, "model {} mesh {mesh}", f64::from_bits(model))?;
                (model_material(model, mesh), " (ray proxy)")
            }
        };
        if let Some(material) = material {
            write!(f, " {material:?}")?;
        }
        f.write_str(kind)
    }
}

impl FaceLog {
    /// `None` unless `BLOOM_SHADOW_FACELOG` is set and understood.
    pub(super) fn from_env() -> Option<Self> {
        config().map(|config| Self {
            config,
            bounds: None,
            logged: Vec::new(),
            statics: Vec::new(),
            moving: Vec::new(),
            lines: 0,
        })
    }

    /// Find the node or model followed among the frame's casters.
    pub(super) fn locate(&mut self, nodes: &[ShadowDrawEntry]) {
        self.bounds = caster_bounds(self.config.target, nodes);
    }

    /// The light at `position`, reaching `range` metres, is logged on `frame`.
    pub(super) fn watches(&self, position: [f32; 3], range: f32, frame: u64) -> bool {
        let (near, radius) = match (self.config.target, self.bounds) {
            (Target::Point(at), _) => (at, RADIUS),
            (_, Some((lo, hi))) => (
                std::array::from_fn(|axis| position[axis].clamp(lo[axis], hi[axis])),
                range,
            ),
            (_, None) => return false,
        };
        let distance_sq = (0..3)
            .map(|axis| (position[axis] - near[axis]).powi(2))
            .sum::<f32>();
        self.lines < MAX_LINES
            && (self.config.from..=self.config.to).contains(&frame)
            && distance_sq < radius * radius
    }

    /// One line, for a draw into a face of a watched light.
    pub(super) fn line(&mut self, args: std::fmt::Arguments<'_>) {
        emit(&mut self.lines, args);
    }

    /// A face's cached and moving casters, as changes against what it last
    /// listed: the first time, all of them. Each set is compared on its own,
    /// so movers that stay as they were print nothing however the static
    /// set changes, and the other way round.
    pub(super) fn casters(
        &mut self,
        frame: u64,
        slot: &Slot,
        plan: &FacePlan,
        inputs: &PassInputs<'_>,
    ) {
        if !self.watches(slot.position, slot.range, frame) {
            return;
        }
        let nodes = inputs.nodes;
        let (slot_index, face) = (plan.slot, plan.face);
        self.statics.clear();
        self.statics
            .extend(plan.static_entries.iter().map(|&index| {
                let entry = &nodes[index];
                (entry.sig, entry.origin, entry.index_count)
            }));
        self.statics.sort_unstable();
        self.moving.clear();
        self.moving.extend(
            plan.dynamic_entries
                .iter()
                .map(|&index| moving_key(&nodes[index])),
        );
        self.moving.sort_unstable();
        let found = self
            .logged
            .iter()
            .position(|logged| logged.slot == slot_index && logged.face == face);
        // A moving light keeps its listing as it goes; a still one that is
        // somewhere else is another light.
        let before = found
            .map(|index| &self.logged[index])
            .filter(|logged| slot.moving || same_place(logged.position, slot.position));
        let statics_changed = before.map_or(true, |logged| logged.statics != self.statics);
        let moving_changed = before.map_or(true, |logged| logged.moving != self.moving);
        // With the movers left out, a change in them alone prints nothing.
        if !statics_changed && !(moving_changed && self.config.moving) {
            return;
        }
        let names = &inputs.names;
        let lines = &mut self.lines;
        emit(
            lines,
            format_args!(
                "frame {frame} light {slot_index} face {face} at {:?}: {} cached (drawn {}, new {}, ready {}, gone in view {}), {} moving",
                slot.position,
                plan.static_entries.len(),
                slot.drawn[face].len(),
                plan.new_entries.len(),
                slot.static_ready[face],
                plan.gone_in_view,
                plan.dynamic_entries.len(),
            ),
        );
        if statics_changed {
            let had = |sig: u64| {
                before.is_some_and(|logged| {
                    logged
                        .statics
                        .binary_search_by_key(&sig, |caster| caster.0)
                        .is_ok()
                })
            };
            for &index in &plan.static_entries {
                let entry = &nodes[index];
                if !had(entry.sig) {
                    emit(
                        lines,
                        format_args!(
                            "  + cached {}: sig {:016x}, {} indices, min {:?} max {:?}, cutout {}, in the drawing {}",
                            Named(entry.origin, names),
                            entry.sig,
                            entry.index_count,
                            entry.wmin,
                            entry.wmax,
                            entry.cutout_idx,
                            slot.drawn[face].contains_key(&entry.sig),
                        ),
                    );
                }
            }
            for &(sig, origin, index_count) in before.map_or(&[][..], |logged| &logged.statics) {
                if self
                    .statics
                    .binary_search_by_key(&sig, |caster| caster.0)
                    .is_err()
                {
                    emit(
                        lines,
                        format_args!(
                            "  - cached {}: sig {sig:016x}, {index_count} indices",
                            Named(origin, names)
                        ),
                    );
                }
            }
        }
        if moving_changed && self.config.moving {
            let old = before.map_or(&[][..], |logged| &logged.moving[..]);
            let (gone, mut added) = moving_diff(old, &self.moving);
            for (origin, index_count) in gone {
                emit(
                    lines,
                    format_args!("  - moving {}: {index_count} indices", Named(origin, names)),
                );
            }
            for &index in &plan.dynamic_entries {
                let entry = &nodes[index];
                let key = moving_key(entry);
                let Some(at) = added.iter().position(|&caster| caster == key) else {
                    continue;
                };
                added.swap_remove(at);
                emit(
                    lines,
                    format_args!(
                        "  + moving {}: {} indices, min {:?} max {:?}, skinned {}, foliage {}, vb {}, start {}, base {}, joints {}",
                        Named(entry.origin, names),
                        entry.index_count,
                        entry.wmin,
                        entry.wmax,
                        entry.skinned,
                        entry.foliage,
                        entry.vb_idx,
                        entry.index_start,
                        entry.base_vertex,
                        entry.joint_offset,
                    ),
                );
            }
        }
        // Keep this frame's lists; the scratch takes the old ones' storage.
        match found {
            Some(index) => {
                let logged = &mut self.logged[index];
                logged.position = slot.position;
                std::mem::swap(&mut logged.statics, &mut self.statics);
                std::mem::swap(&mut logged.moving, &mut self.moving);
            }
            None => self.logged.push(Logged {
                slot: slot_index,
                face,
                position: slot.position,
                statics: self.statics.clone(),
                moving: self.moving.clone(),
            }),
        }
    }
}

/// The union of the bounds of the frame's casters that are `target`. Where
/// none of them has bounds (a skinned draw without joint bounds), the box of
/// their origins.
fn caster_bounds(target: Target, nodes: &[ShadowDrawEntry]) -> Option<([f32; 3], [f32; 3])> {
    let union = |boxes: &mut dyn Iterator<Item = ([f32; 3], [f32; 3])>| {
        boxes.fold(
            None,
            |bounds: Option<([f32; 3], [f32; 3])>, (wmin, wmax)| {
                let (lo, hi) = bounds.unwrap_or((wmin, wmax));
                Some((
                    std::array::from_fn(|a| lo[a].min(wmin[a])),
                    std::array::from_fn(|a| hi[a].max(wmax[a])),
                ))
            },
        )
    };
    let own = || nodes.iter().filter(|entry| target.is(entry.origin));
    union(
        &mut own()
            .filter(|entry| entry.wmin[0] <= entry.wmax[0])
            .map(|entry| (entry.wmin, entry.wmax)),
    )
    .or_else(|| {
        union(&mut own().map(|entry| {
            let origin = [
                entry.transform[3][0],
                entry.transform[3][1],
                entry.transform[3][2],
            ];
            (origin, origin)
        }))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(at: [f32; 3], from: u64, to: u64) -> Option<Config> {
        Some(Config {
            target: Target::Point(at),
            from,
            to,
            moving: true,
        })
    }

    #[test]
    fn a_point_alone_logs_every_frame() {
        assert_eq!(parse(" 1.5, -2 ,3e1"), at([1.5, -2.0, 30.0], 0, u64::MAX));
    }

    #[test]
    fn a_point_with_a_frame_range() {
        assert_eq!(parse("0,1,2,100,250"), at([0.0, 1.0, 2.0], 100, 250));
        assert_eq!(parse("0,1,2,7,7"), at([0.0, 1.0, 2.0], 7, 7));
    }

    #[test]
    fn a_node_or_a_model_by_handle() {
        let node = |handle: f64, from, to| {
            Some(Config {
                target: Target::Node(handle.to_bits()),
                from,
                to,
                moving: true,
            })
        };
        assert_eq!(parse("node:42"), node(42.0, 0, u64::MAX));
        assert_eq!(parse(" node: 7 ,10,20"), node(7.0, 10, 20));
        assert_eq!(
            parse("model:3,5,5"),
            Some(Config {
                target: Target::Model(3f64.to_bits()),
                from: 5,
                to: 5,
                moving: true,
            })
        );
        assert!(Target::Node(42f64.to_bits()).is(CasterOrigin::Node(42f64.to_bits())));
        assert!(!Target::Node(42f64.to_bits()).is(CasterOrigin::Node(41f64.to_bits())));
        assert!(Target::Model(3).is(CasterOrigin::Model { model: 3, mesh: 9 }));
        assert!(!Target::Model(3).is(CasterOrigin::Proxy { model: 3, mesh: 9 }));
    }

    #[test]
    fn anything_else_is_rejected_whole() {
        for value in [
            "",
            "node:",
            "node:x",
            "node:nan",
            "node:1,2",
            "node:1,2,3,4",
            "model:nan",
            "model:1,9,3",
            "1,2",
            "1,2,3,4",
            "1,2,3,4,5,6",
            "1,x,3",
            "1,2,3,10,5",
            "1,2,3,-1,5",
            "1,2,3,1.5,5",
            "nan,0,0",
            "inf,0,0",
        ] {
            assert_eq!(parse(value), None, "{value:?}");
        }
    }

    #[test]
    fn movers_are_compared_as_multisets() {
        let model = |mesh| (CasterOrigin::Model { model: 7, mesh }, 480);
        let draw = (ANY_DRAW, 480);
        let old = [draw, model(1), model(2), model(2)];
        let new = [draw, draw, model(2), model(3)];
        assert_eq!(
            moving_diff(&old, &new),
            (vec![model(1), model(2)], vec![draw, model(3)])
        );
        assert_eq!(moving_diff(&old, &old), (vec![], vec![]));
        assert_eq!(moving_diff(&[], &new), (vec![], new.to_vec()));
        assert_eq!(moving_diff(&old, &[]), (old.to_vec(), vec![]));
    }
}
