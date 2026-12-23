//! What the texture streamer does next: which textures get more of their levels, and which give some
//! back for it. No GPU and no files here, only numbers; `texture_streaming.rs` carries the plan out.
//!
//! A full budget is shared. Every texture has the level the screen wants of it, and a level it is
//! *due*: with room for all of them the same one, else blurrier by the same number of levels for
//! everything of its kind. `LADDER` has those numbers, and the first step of it whose levels fit the
//! budget is used. What nothing shows is due its smallest levels. What a texture holds above its due
//! is on loan: it keeps it until another one lacks something it is due.
//!
//! Raises go to what is due: first those the game asked for (`raiseModelTextures`), then figures,
//! then the scene, and in each the furthest below its due. Room for them comes, in this order,
//!
//! 1. from textures nothing has shown for `LONG_UNSEEN` ticks, the longest first;
//! 2. from loans, the largest first. Those of textures the game asked for go to such textures only;
//! 3. for an urgent raise alone (asked for, or `FAR` levels or more below its due): from textures
//!    out of sight more recently, one level each. A raise that takes from these stops one level short
//!    unless the game asked for it. So two views in turn settle with both a level short, and don't
//!    throw each other out each time the camera turns.
//!
//! Room left over when everything has its due is lent, a level at a time.
//!
//! When more is in use than the budget allows (it was made smaller, or textures were loaded), the
//! same ones give in the same order until it is met, and raises wait for that. Those out of sight
//! more recently give one level each if that is enough, else all but their smallest levels.
//!
//! What keeps textures from flickering between two levels: the budget is shared by the sharpest
//! level the screen wanted of each in the last `OLD_SURPLUS` ticks (`Peak`), so a camera that sways
//! across a threshold changes nothing. The ladder is climbed at once and descended only after `CALM`
//! ticks with room to spare, and loans are made only into free room.

/// Ticks out of sight after which a texture's levels are anyone's.
pub(crate) const LONG_UNSEEN: u32 = 30;
/// Ticks for which a texture on screen is still due what it was last wanted at.
pub(crate) const OLD_SURPLUS: u32 = 120;
/// Levels below its due at which a raise is urgent: a quarter of the detail each way.
const FAR: u32 = 2;
/// How many textures a tick lowers for being in surplus past the trim.
const TRIMS_PER_TICK: usize = 2;
/// Levels taken off what the screen wants when not all of it fits: (scene, figures, held). The
/// first level is the margin (`LEVEL_BIAS`), which is hardly seen. The last step is the floors.
const LADDER: [(u32, u32, u32); 10] = [
    (0, 0, 0),
    (1, 0, 0),
    (1, 1, 0),
    (2, 1, 0),
    (3, 1, 0),
    (3, 2, 1),
    (4, 2, 1),
    (5, 3, 2),
    (6, 4, 3),
    (99, 99, 99),
];
/// Ticks in a row a sharper step has to fit before it is taken, and that everything has had its due
/// before room is lent.
const CALM: u32 = 60;

/// `percent` of the budget: a sharper step has to fit in 90, loans fill it up to 98.
fn part(budget: u64, percent: u64) -> u64 {
    budget / 100 * percent
}

/// What a texture is there for, the first to be served first.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum Kind {
    /// The game asked for it to be raised, shown or not.
    Held,
    /// On a skinned figure on screen.
    Figure,
    /// On anything else on screen.
    Scene,
    /// Nothing on screen shows it.
    Unseen,
}

/// The sharpest level wanted of a texture in the last `OLD_SURPLUS` ticks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Peak {
    pub level: u32,
    age: u32,
}

impl Default for Peak {
    /// Nothing wanted yet.
    fn default() -> Self {
        Self {
            level: u32::MAX,
            age: 0,
        }
    }
}

impl Peak {
    /// Once a tick; what is out of sight has no past.
    pub(crate) fn note(&mut self, wanted: u32, kind: Kind) {
        self.age += 1;
        if wanted <= self.level || self.age >= OLD_SURPLUS || kind == Kind::Unseen {
            *self = Self {
                level: wanted,
                age: 0,
            };
        }
    }
}

/// A streamed texture as the planner sees it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Entry<'a> {
    pub slot: u32,
    pub kind: Kind,
    /// The level it has, or will have when the read in flight is in.
    pub level: u32,
    /// The level asked of it: its floor when nothing asks.
    pub wanted: u32,
    /// The sharpest it was asked for lately (`Peak`); never blurrier than `wanted`.
    pub peak: u32,
    /// The level it never goes below.
    pub floor: u32,
    /// Ticks in a row it has held more than was asked.
    pub surplus: u32,
    /// Ticks since anything on screen showed it; 0: now.
    pub unseen: u32,
    /// A read is in flight: it is left alone.
    pub busy: bool,
    /// Bytes of its chain from each level down.
    pub chain: &'a [u64],
}

impl Entry<'_> {
    fn bytes(&self, level: u32) -> u64 {
        self.chain.get(level as usize).copied().unwrap_or(0)
    }

    /// What it is due on `step` of the ladder when `level` is wanted of it.
    fn due(&self, level: u32, step: usize) -> u32 {
        let (scene, figure, held) = LADDER[step];
        let off = match self.kind {
            Kind::Held => held,
            Kind::Figure => figure,
            Kind::Scene => scene,
            Kind::Unseen => return self.floor,
        };
        (level + off).min(self.floor)
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits {
    /// Bytes all streamed textures may take.
    pub budget: u64,
    /// Bytes of levels that may be asked of the disk this tick. The first one goes whatever its
    /// size, if nothing is in flight; else a texture larger than the limit would never come.
    pub read: u64,
    pub idle: bool,
    /// Ticks in surplus after which a texture is lowered though there is room (0: never).
    pub trim: u32,
}

/// What the planner remembers from one tick to the next.
#[derive(Debug, Default)]
pub(crate) struct State {
    /// The step of the ladder in use.
    step: usize,
    /// Ticks in a row a sharper step has fitted.
    calm: u32,
    /// Ticks in a row everything has had its due.
    settled: u32,
    /// The textures the game asked for are as sharp as the budget lets them be.
    pub held_ready: bool,
}

impl State {
    /// Levels taken off the scene's, the figures' and the held textures now.
    pub(crate) fn blur(&self) -> (u32, u32, u32) {
        LADDER[self.step]
    }

    /// The last tick found everything with its due, and nothing on its way.
    pub(crate) fn all_in(&self) -> bool {
        self.settled > 0
    }

    fn choose_step(&mut self, entries: &[Entry<'_>], budget: u64) {
        let total = |step: usize| -> u64 {
            let due = |e: &Entry<'_>| e.bytes(e.due(e.peak, step));
            entries.iter().map(due).sum()
        };
        let last = LADDER.len() - 1;
        if total(self.step) > budget {
            self.calm = 0;
            while self.step < last && total(self.step) > budget {
                self.step += 1;
            }
        } else if self.step > 0 && total(self.step - 1) <= part(budget, 90) {
            self.calm += 1;
            if self.calm >= CALM {
                self.calm = 0;
                while self.step > 0 && total(self.step - 1) <= part(budget, 90) {
                    self.step -= 1;
                }
            }
        } else {
            self.calm = 0;
        }
    }
}

/// Textures that can give levels back, the first to give first.
struct Givers<'a, 'b> {
    list: Vec<(&'a Entry<'b>, u32)>,
    /// What those from each place on give together.
    rest: Vec<u64>,
    at: usize,
}

impl<'a, 'b> Givers<'a, 'b> {
    fn new(list: Vec<(&'a Entry<'b>, u32)>) -> Self {
        let mut rest = vec![0; list.len() + 1];
        for (at, (e, to)) in list.iter().enumerate().rev() {
            rest[at] = rest[at + 1] + e.bytes(e.level) - e.bytes(*to);
        }
        Self { list, rest, at: 0 }
    }

    fn left(&self) -> u64 {
        self.rest[self.at]
    }
}

/// `(slot, level)` to set, each lowering before the raise it makes room for.
pub(crate) fn plan(entries: &[Entry<'_>], limits: Limits, state: &mut State) -> Vec<(u32, u32)> {
    state.choose_step(entries, limits.budget);
    let step = state.step;
    // what a texture may be lowered to, and what it is to be raised to
    let keeps = |e: &Entry<'_>| e.due(e.peak, step);
    let due = |e: &Entry<'_>| e.due(e.wanted, step);

    let missing = |e: &Entry<'_>| e.level > due(e) || (e.busy && e.level == due(e));
    let held_at_best = LADDER[step].2 == 0 || state.calm == 0;
    state.held_ready =
        held_at_best && !(entries.iter()).any(|e| e.kind == Kind::Held && missing(e));

    let mut plan: Vec<(u32, u32)> = Vec::new();
    let mut resident: u64 = entries.iter().map(|e| e.bytes(e.level)).sum();
    let mut read = 0u64;

    let mut trimmed: Vec<&Entry<'_>> = Vec::new();
    if limits.trim > 0 {
        trimmed.extend(
            (entries.iter()).filter(|e| !e.busy && e.wanted > e.level && e.surplus >= limits.trim),
        );
        trimmed.sort_unstable_by_key(|e| (std::cmp::Reverse(e.surplus), e.slot));
        trimmed.truncate(TRIMS_PER_TICK);
        for e in &trimmed {
            resident -= e.bytes(e.level) - e.bytes(e.wanted);
            read += e.bytes(e.wanted);
            plan.push((e.slot, e.wanted));
        }
    }

    let (mut old, mut loans, mut recent, mut held) = (vec![], vec![], vec![], vec![]);
    for e in entries {
        let to = keeps(e);
        if e.busy || to <= e.level || trimmed.iter().any(|t| t.slot == e.slot) {
            continue;
        }
        match e.kind {
            Kind::Unseen if e.unseen >= LONG_UNSEEN => old.push((e, to)),
            Kind::Unseen => recent.push((e, to)),
            Kind::Held => held.push((e, to)),
            Kind::Figure | Kind::Scene => loans.push((e, to)),
        }
    }
    use std::cmp::Reverse;
    old.sort_unstable_by_key(|(e, _)| (Reverse(e.unseen), e.slot));
    recent.sort_unstable_by_key(|(e, _)| (Reverse(e.unseen), e.slot));
    loans.sort_unstable_by_key(|(e, to)| (Reverse(to - e.level), e.slot));
    held.sort_unstable_by_key(|(e, to)| (Reverse(to - e.level), e.slot));
    old.append(&mut loans);

    // A smaller budget than is in use.
    if resident > limits.budget {
        // What was in sight a moment ago gives one level, as below, if that is enough.
        let gives = |e: &Entry<'_>, to: u32| e.bytes(e.level) - e.bytes(to);
        let others: u64 = old.iter().map(|(e, to)| gives(e, *to)).sum();
        let one_each: u64 = recent.iter().map(|(e, _)| gives(e, e.level + 1)).sum();
        if resident - others - one_each <= limits.budget {
            for (e, to) in &mut recent {
                *to = e.level + 1;
            }
        }
        for (e, to) in old.iter().chain(&recent).chain(&held) {
            if resident <= limits.budget {
                break;
            }
            let first = limits.idle && plan.is_empty();
            if read + e.bytes(*to) > limits.read && !first {
                break;
            }
            resident -= e.bytes(e.level) - e.bytes(*to);
            read += e.bytes(*to);
            plan.push((e.slot, *to));
        }
        // Nothing left to give and nothing on its way: this is all there will be.
        let done = plan.is_empty() && !entries.iter().any(|e| e.busy);
        state.settled = if done { state.settled + 1 } else { 0 };
        return plan; // the raises come when it is met
    }

    for (e, to) in &mut recent {
        *to = e.level + 1;
    }
    let mut givers = [old, recent, held].map(Givers::new);

    let mut short: Vec<&Entry<'_>> = (entries.iter())
        .filter(|e| !e.busy && e.level > due(e))
        .collect();
    short.sort_unstable_by_key(|e| (e.kind, Reverse(e.level - due(e)), e.slot));
    let all_in =
        plan.is_empty() && short.is_empty() && !entries.iter().any(|e| e.busy && e.level >= due(e));
    state.settled = if all_in { state.settled + 1 } else { 0 };

    for e in short {
        // The sharpest level from `from` on there is room for, with `given` bytes given back.
        let fits = |level: u32, given: u64| {
            resident - given + e.bytes(level) - e.bytes(e.level) <= limits.budget
        };
        let sharpest = |from: u32, given: u64| (from..e.level).find(|&level| fits(level, given));
        let is_held = e.kind == Kind::Held;
        let left = |open: [bool; 3]| -> u64 {
            let open = givers.iter().zip(open).filter(|(_, open)| *open);
            open.map(|(from, _)| from.left()).sum()
        };
        let mut open = [true, false, false];
        let mut level = sharpest(due(e), left(open));
        if level != Some(due(e)) && (is_held || e.level - due(e) >= FAR) {
            let all = [true, true, is_held];
            let urgent = sharpest(due(e) + u32::from(!is_held), left(all));
            if urgent.unwrap_or(e.level) < level.unwrap_or(e.level) {
                (level, open) = (urgent, all);
            }
        }
        let Some(level) = level else {
            continue;
        };
        // Take from each in turn until it fits. Nothing is taken for good until the raise is known
        // to go.
        let mut taken = [0usize; 3];
        let (mut given, mut cost) = (0u64, e.bytes(level));
        for (which, from) in givers.iter().enumerate().filter(|(which, _)| open[*which]) {
            for (other, to) in &from.list[from.at..] {
                if fits(level, given) {
                    break;
                }
                given += other.bytes(other.level) - other.bytes(*to);
                cost += other.bytes(*to);
                taken[which] += 1;
            }
        }
        let first = limits.idle && plan.is_empty();
        if read + cost > limits.read && !first {
            return plan; // next tick: a smaller one must not go ahead of it for ever
        }
        resident = resident - given + e.bytes(level) - e.bytes(e.level);
        read += cost;
        for (from, count) in givers.iter_mut().zip(taken) {
            let given = &from.list[from.at..from.at + count];
            plan.extend(given.iter().map(|(other, to)| (other.slot, *to)));
            from.at += count;
        }
        plan.push((e.slot, level));
    }

    if step > 0 && state.settled >= CALM {
        let mut wanting: Vec<&Entry<'_>> = (entries.iter())
            .filter(|e| !e.busy && e.kind != Kind::Unseen && e.level > e.wanted)
            .collect();
        wanting.sort_unstable_by_key(|e| (e.kind, Reverse(e.level - e.wanted), e.slot));
        for e in wanting {
            let level = e.level - 1;
            let after = resident + e.bytes(level) - e.bytes(e.level);
            if after > part(limits.budget, 98) {
                continue;
            }
            let first = limits.idle && plan.is_empty();
            if read + e.bytes(level) > limits.read && !first {
                break;
            }
            resident = after;
            read += e.bytes(level);
            plan.push((e.slot, level));
        }
    }
    plan
}

#[cfg(test)]
#[path = "texture_streaming_plan_tests.rs"]
mod tests;
