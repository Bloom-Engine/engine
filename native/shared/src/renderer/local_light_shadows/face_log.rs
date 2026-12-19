//! `BLOOM_SHADOW_FACELOG="x,y,z[,from,to]"`: a debug log of the shadow cube
//! faces of the local lights near one point.
//!
//! For each shadowed light within [`RADIUS`] metres of `x,y,z`, on frames
//! `from` to `to` (inclusive; the local-light shadow pass's own frame count,
//! which starts at 1; all frames when left out), every cube face prints its
//! static and moving casters whenever that set changes, and every draw into
//! its cached and live layers. It tells a cache fault (the caster is listed
//! for the face but its shadow is missing or stale) from a placement fault
//! (the caster is not listed: its bounds, `local_cast` or the face's frustum).
//!
//! The variable is read once. Unset, the pass pays one `Option` check per
//! face and allocates nothing. A run prints at most [`MAX_LINES`] lines.

use super::{FacePlan, ShadowDrawEntry, Slot};

/// Lights within this distance of the point are logged, in metres.
const RADIUS: f32 = 2.5;
/// Lines printed per run before the log goes quiet.
const MAX_LINES: u32 = 10_000;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Config {
    at: [f32; 3],
    from: u64,
    to: u64,
}

/// `"x,y,z"` or `"x,y,z,from,to"`. Anything else (a field that does not
/// parse, four fields, `from > to`) is rejected rather than half used.
fn parse(value: &str) -> Option<Config> {
    let fields: Vec<&str> = value.split(',').map(str::trim).collect();
    if fields.len() != 3 && fields.len() != 5 {
        return None;
    }
    let mut at = [0.0f32; 3];
    for (axis, field) in at.iter_mut().zip(&fields) {
        *axis = field
            .parse::<f32>()
            .ok()
            .filter(|value| value.is_finite())?;
    }
    let (from, to) = if fields.len() == 5 {
        (fields[3].parse().ok()?, fields[4].parse().ok()?)
    } else {
        (0, u64::MAX)
    };
    (from <= to).then_some(Config { at, from, to })
}

fn config() -> Option<Config> {
    static CONFIG: std::sync::OnceLock<Option<Config>> = std::sync::OnceLock::new();
    *CONFIG.get_or_init(|| {
        let value = std::env::var("BLOOM_SHADOW_FACELOG").ok()?;
        let config = parse(&value);
        if config.is_none() {
            eprintln!(
                "bloom: BLOOM_SHADOW_FACELOG={value:?} ignored, expected \"x,y,z\" or \"x,y,z,from,to\""
            );
        }
        config
    })
}

/// What one face listed when it was last logged.
struct Logged {
    slot: usize,
    face: usize,
    /// The light the slot held then: another light in the slot starts afresh.
    position: [f32; 3],
    statics: Vec<u64>,
    moving: Vec<u32>,
}

pub(super) struct FaceLog {
    config: Config,
    logged: Vec<Logged>,
    statics: Vec<u64>,
    moving: Vec<u32>,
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

impl FaceLog {
    /// `None` unless `BLOOM_SHADOW_FACELOG` is set and understood.
    pub(super) fn from_env() -> Option<Self> {
        config().map(|config| Self {
            config,
            logged: Vec::new(),
            statics: Vec::new(),
            moving: Vec::new(),
            lines: 0,
        })
    }

    /// The light at `position` is logged on `frame`.
    pub(super) fn watches(&self, position: [f32; 3], frame: u64) -> bool {
        let at = self.config.at;
        let distance_sq = (0..3)
            .map(|axis| (position[axis] - at[axis]).powi(2))
            .sum::<f32>();
        self.lines < MAX_LINES
            && (self.config.from..=self.config.to).contains(&frame)
            && distance_sq < RADIUS * RADIUS
    }

    /// One line, for a draw into a face of a watched light.
    pub(super) fn line(&mut self, args: std::fmt::Arguments<'_>) {
        emit(&mut self.lines, args);
    }

    /// A face's casters, when they differ from what it last listed. Static
    /// casters go by content signature; moving ones (whose signatures change
    /// every frame) by index count.
    pub(super) fn casters(
        &mut self,
        frame: u64,
        slot: &Slot,
        plan: &FacePlan,
        nodes: &[ShadowDrawEntry],
    ) {
        if !self.watches(slot.position, frame) {
            return;
        }
        let (slot_index, face) = (plan.slot, plan.face);
        self.statics.clear();
        self.statics
            .extend(plan.static_entries.iter().map(|&index| nodes[index].sig));
        self.statics.sort_unstable();
        self.moving.clear();
        self.moving.extend(
            plan.dynamic_entries
                .iter()
                .map(|&index| nodes[index].index_count),
        );
        self.moving.sort_unstable();
        let found = self
            .logged
            .iter()
            .position(|logged| logged.slot == slot_index && logged.face == face);
        let before = found
            .map(|index| &self.logged[index])
            .filter(|logged| logged.position == slot.position);
        if before
            .is_some_and(|logged| logged.statics == self.statics && logged.moving == self.moving)
        {
            return;
        }
        let lines = &mut self.lines;
        emit(
            lines,
            format_args!(
                "frame {frame} light {slot_index} face {face} at {:?}: {} static (cached {}, new {}, ready {}, gone in view {}), {} moving",
                slot.position,
                plan.static_entries.len(),
                slot.drawn[face].len(),
                plan.new_entries.len(),
                slot.static_ready[face],
                plan.gone_in_view,
                plan.dynamic_entries.len(),
            ),
        );
        let had =
            |sig: &u64| before.is_some_and(|logged| logged.statics.binary_search(sig).is_ok());
        for &index in &plan.static_entries {
            let entry = &nodes[index];
            if !had(&entry.sig) {
                emit(
                    lines,
                    format_args!(
                        "  + static {:016x}: {} indices, min {:?} max {:?}, cutout {}, cached {}",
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
        if let Some(logged) = before {
            for sig in &logged.statics {
                if self.statics.binary_search(sig).is_err() {
                    emit(lines, format_args!("  - static {sig:016x}"));
                }
            }
        }
        for &index in &plan.dynamic_entries {
            let entry = &nodes[index];
            emit(
                lines,
                format_args!(
                    "  ~ moving: {} indices, min {:?} max {:?}, skinned {}, vb {}, start {}, base {}, joints {}",
                    entry.index_count,
                    entry.wmin,
                    entry.wmax,
                    entry.skinned,
                    entry.vb_idx,
                    entry.index_start,
                    entry.base_vertex,
                    entry.joint_offset,
                ),
            );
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_point_alone_logs_every_frame() {
        assert_eq!(
            parse(" 1.5, -2 ,3e1"),
            Some(Config {
                at: [1.5, -2.0, 30.0],
                from: 0,
                to: u64::MAX
            })
        );
    }

    #[test]
    fn a_point_with_a_frame_range() {
        assert_eq!(
            parse("0,1,2,100,250"),
            Some(Config {
                at: [0.0, 1.0, 2.0],
                from: 100,
                to: 250
            })
        );
        assert_eq!(
            parse("0,1,2,7,7").map(|config| (config.from, config.to)),
            Some((7, 7))
        );
    }

    #[test]
    fn anything_else_is_rejected_whole() {
        for value in [
            "",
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
}
