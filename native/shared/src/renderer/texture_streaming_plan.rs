//! What the texture streamer does next: which textures get more of their levels, and which give some
//! back for it. No GPU and no files here, only numbers; `texture_streaming.rs` carries the plan out.
//!
//! Raises: those the game asked for first (`raiseModelTextures`), then by how far a texture is below
//! what the screen needs. When the budget is full, room is made in this order:
//!
//! 1. From textures nothing has shown for `LONG_UNSEEN` ticks, the longest first, and from those
//!    shown that have held more than was asked for `OLD_SURPLUS` ticks. They go to what is asked of
//!    them.
//! 2. For an urgent raise alone (asked for, or `FAR` levels or more below its need): from textures
//!    out of sight more recently, one level each. A raise that takes from these stops one level short
//!    of its need unless the game asked for it. So two views in turn settle with both a level short,
//!    and don't throw each other out each time the camera turns.
//!
//! A texture on screen never gives a level back before `OLD_SURPLUS`, so none flickers between two.

/// Ticks out of sight after which a texture's levels are anyone's.
pub(crate) const LONG_UNSEEN: u32 = 30;
/// Ticks a texture on screen has to hold more than it is asked for before it gives any back.
pub(crate) const OLD_SURPLUS: u32 = 120;
/// Levels below its need at which a raise is urgent: a quarter of the detail each way.
const FAR: u32 = 2;
/// How many textures a tick lowers for being in surplus past the trim.
const TRIMS_PER_TICK: usize = 2;

/// A streamed texture as the planner sees it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Entry<'a> {
    pub slot: u32,
    /// The level it has, or will have when the read in flight is in.
    pub level: u32,
    /// The level asked of it: its floor when nothing asks.
    pub wanted: u32,
    /// Ticks in a row it has held more than was asked.
    pub surplus: u32,
    /// Ticks since anything on screen showed it; 0: now.
    pub unseen: u32,
    /// The game asked for it to be raised.
    pub asked: bool,
    /// A read is in flight: it is left alone.
    pub busy: bool,
    /// Bytes of its chain from each level down.
    pub chain: &'a [u64],
}

impl Entry<'_> {
    fn bytes(&self, level: u32) -> u64 {
        self.chain.get(level as usize).copied().unwrap_or(0)
    }

    fn spare(&self) -> bool {
        !self.busy && self.wanted > self.level
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits {
    /// Bytes all streamed textures may take.
    pub budget: u64,
    /// Bytes of levels that may be asked of the disk this tick. The first raise goes whatever its
    /// size, if nothing is in flight; else a texture larger than the limit would never come.
    pub read: u64,
    pub idle: bool,
    /// Ticks in surplus after which a texture is lowered though there is room (0: never).
    pub trim: u32,
}

/// `(slot, level)` to set, each lowering before the raise it makes room for.
pub(crate) fn plan(entries: &[Entry<'_>], limits: Limits) -> Vec<(u32, u32)> {
    let mut plan: Vec<(u32, u32)> = Vec::new();
    let mut resident: u64 = entries.iter().map(|e| e.bytes(e.level)).sum();
    let mut read = 0u64;

    // What gives room, the longest out of sight first.
    let mut spare: Vec<&Entry<'_>> = entries.iter().filter(|e| e.spare()).collect();
    spare.sort_by(|a, b| {
        (b.unseen, b.surplus)
            .cmp(&(a.unseen, a.surplus))
            .then(a.slot.cmp(&b.slot))
    });
    let (free, recent): (Vec<_>, Vec<_>) = spare
        .into_iter()
        .filter(|e| e.unseen > 0 || e.surplus >= OLD_SURPLUS)
        .partition(|e| e.unseen >= LONG_UNSEEN || e.surplus >= OLD_SURPLUS);
    let (mut free, mut recent) = (free.into_iter(), recent.into_iter());

    let give = |e: &Entry<'_>, level: u32| e.bytes(e.level) - e.bytes(level);

    // A smaller budget than is in use.
    while resident > limits.budget {
        let Some(e) = free.next() else {
            break;
        };
        resident -= give(e, e.wanted);
        read += e.bytes(e.wanted);
        plan.push((e.slot, e.wanted));
    }
    if limits.trim > 0 {
        let mut old: Vec<_> = entries
            .iter()
            .filter(|e| e.spare() && e.surplus >= limits.trim)
            .filter(|e| !plan.iter().any(|p| p.0 == e.slot))
            .collect();
        old.sort_by(|a, b| b.surplus.cmp(&a.surplus).then(a.slot.cmp(&b.slot)));
        for e in old.into_iter().take(TRIMS_PER_TICK) {
            resident -= give(e, e.wanted);
            read += e.bytes(e.wanted);
            plan.push((e.slot, e.wanted));
        }
    }

    let mut short: Vec<&Entry<'_>> = entries
        .iter()
        .filter(|e| !e.busy && e.wanted < e.level)
        .collect();
    short.sort_by(|a, b| {
        (b.asked, b.level - b.wanted)
            .cmp(&(a.asked, a.level - a.wanted))
            .then(a.slot.cmp(&b.slot))
    });
    for e in short {
        let planned = |plan: &[(u32, u32)], slot: u32| plan.iter().any(|p| p.0 == slot);
        // The sharpest level there is room for, making room as the rules above allow. Nothing is
        // taken for good until the raise is known to go.
        let urgent = e.asked || e.level - e.wanted >= FAR;
        let mut lowered: Vec<(u32, u32)> = Vec::new();
        let (mut given, mut cost) = (0u64, 0u64);
        let fits = |level: u32, given: u64| {
            resident - given + e.bytes(level) - e.bytes(e.level) <= limits.budget
        };
        let mut level = e.wanted;
        let (mut free_after, mut recent_after) = (free.clone(), recent.clone());
        while !fits(level, given) {
            let Some(other) = free_after.next() else {
                break;
            };
            if planned(&plan, other.slot) {
                continue; // the trim took it
            }
            given += give(other, other.wanted);
            cost += other.bytes(other.wanted);
            lowered.push((other.slot, other.wanted));
        }
        if !fits(level, given) && urgent {
            if !e.asked {
                level = (level + 1).min(e.level - 1);
            }
            while !fits(level, given) {
                let Some(other) = recent_after.next() else {
                    break;
                };
                if planned(&plan, other.slot) {
                    continue;
                }
                given += give(other, other.level + 1);
                cost += other.bytes(other.level + 1);
                lowered.push((other.slot, other.level + 1));
            }
        }
        while level < e.level && !fits(level, given) {
            level += 1;
        }
        if level >= e.level {
            continue;
        }
        cost += e.bytes(level);
        let first = limits.idle && plan.is_empty();
        if read + cost > limits.read && !first {
            break; // next tick: a smaller one must not go ahead of it for ever
        }
        resident = resident - given + e.bytes(level) - e.bytes(e.level);
        read += cost;
        plan.append(&mut lowered);
        plan.push((e.slot, level));
        (free, recent) = (free_after, recent_after);
    }
    plan
}

#[cfg(test)]
#[path = "texture_streaming_plan_tests.rs"]
mod tests;
