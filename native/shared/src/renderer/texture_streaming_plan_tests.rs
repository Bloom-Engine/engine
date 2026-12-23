use super::*;

const MIB: u64 = 1 << 20;
/// A 2048 ASTC 4x4 texture's chain from each level down, to its floor of 128.
const CHAIN: [u64; 5] = chain(4 * MIB);

const fn chain(top: u64) -> [u64; 5] {
    let mut bytes = [top, top / 4, top / 16, top / 64, top / 256];
    let mut level = 3;
    loop {
        bytes[level] += bytes[level + 1];
        if level == 0 {
            return bytes;
        }
        level -= 1;
    }
}

fn entry(slot: u32, level: u32, wanted: u32) -> Entry<'static> {
    Entry {
        slot,
        kind: Kind::Scene,
        level,
        wanted,
        peak: wanted,
        floor: 4,
        surplus: 0,
        unseen: 0,
        busy: false,
        chain: &CHAIN,
    }
}

/// A texture nothing shows, for so many ticks, whole.
fn unseen(slot: u32, ticks: u32) -> Entry<'static> {
    Entry {
        kind: Kind::Unseen,
        surplus: ticks,
        unseen: ticks,
        ..entry(slot, 0, 4)
    }
}

/// A plan with no past.
fn plan(entries: &[Entry<'_>], limits: Limits) -> Vec<(u32, u32)> {
    super::plan(entries, limits, &mut State::default())
}

fn limits(budget: u64) -> Limits {
    Limits {
        budget,
        read: u64::MAX,
        idle: true,
        trim: 0,
    }
}

#[test]
fn the_furthest_below_its_need_goes_first_and_nothing_is_lowered_with_room() {
    let entries = [entry(1, 3, 2), entry(2, 3, 0), unseen(3, 500)];
    assert_eq!(plan(&entries, limits(u64::MAX / 2)), [(2, 0), (1, 2)]);
}

#[test]
fn what_is_asked_for_goes_before_everything_else() {
    let asked = Entry {
        kind: Kind::Held,
        ..entry(9, 1, 0)
    };
    let entries = [entry(1, 4, 0), asked];
    assert_eq!(plan(&entries, limits(u64::MAX / 2)), [(9, 0), (1, 0)]);
}

#[test]
fn room_comes_from_the_longest_unseen() {
    // room for one whole texture and floors
    let full = limits(2 * CHAIN[0] + CHAIN[4]);
    let entries = [unseen(1, 31), unseen(2, 90), entry(3, 4, 0)];
    assert_eq!(plan(&entries, full), [(2, 4), (3, 0)]);
}

/// (It used to keep them all for 120 ticks, and for ever while it was asked for them, however far
/// below its need another one was.)
#[test]
fn what_is_on_screen_gives_only_what_is_above_its_due() {
    let full = limits(CHAIN[0] + CHAIN[4]);
    // wanted whole a moment ago, now one level smaller
    let shown = Entry {
        peak: 0,
        ..entry(1, 0, 1)
    };
    // both are due a level below their need: no more is taken from it, and the raise takes no more
    assert_eq!(plan(&[shown, entry(2, 4, 0)], full), [(1, 1), (2, 1)]);
}

#[test]
fn what_was_just_out_of_sight_gives_one_level_and_only_to_an_urgent_raise() {
    // one level short is not urgent, though there is no room left
    let full = limits(2 * CHAIN[0] + CHAIN[1]);
    assert_eq!(
        plan(&[unseen(1, 5), unseen(2, 5), entry(3, 1, 0)], full),
        []
    );
    // far below its need: one level from one of them, and the raise stops a level short
    let full = limits(2 * CHAIN[0] + CHAIN[4]);
    let far = entry(3, 4, 0);
    assert_eq!(
        plan(&[unseen(1, 5), unseen(2, 6), far], full),
        [(2, 1), (3, 1)]
    );
    // asked for: it goes to its need, with a level from both
    let asked = Entry {
        kind: Kind::Held,
        ..far
    };
    assert_eq!(
        plan(&[unseen(1, 5), unseen(2, 6), asked], full),
        [(2, 1), (1, 1), (3, 0)]
    );
}

/// Over the budget by a little (a texture was loaded into a full one) or by a lot.
#[test]
fn what_was_just_out_of_sight_gives_no_more_than_the_budget_needs() {
    let entries = [unseen(1, 5), unseen(2, 6), entry(3, 1, 1)];
    let over = |budget| plan(&entries, limits(budget));
    assert_eq!(over(2 * CHAIN[0]), [(2, 1)]);
    assert_eq!(over(3 * CHAIN[1]), [(2, 1), (1, 1)]);
    assert_eq!(over(3 * CHAIN[1] - 1), [(2, 4), (1, 4)]);
    // what is long out of sight goes first
    let entries = [unseen(1, 5), unseen(2, 500), entry(3, 1, 1)];
    assert_eq!(plan(&entries, limits(2 * CHAIN[0])), [(2, 4)]);
}

#[test]
fn a_texture_the_game_holds_is_never_taken_back() {
    // raised and not shown: its wanted level is the asked one, so it holds no surplus
    let held = Entry {
        kind: Kind::Held,
        unseen: 1000,
        ..entry(1, 0, 0)
    };
    assert_eq!(
        plan(&[held, entry(2, 4, 0)], limits(CHAIN[0] + CHAIN[4])),
        []
    );
}

#[test]
fn a_smaller_budget_takes_from_what_the_game_holds_last() {
    let held = Entry {
        kind: Kind::Held,
        unseen: 1000,
        ..entry(1, 0, 0)
    };
    let entries = [held, entry(2, 0, 0)];
    assert_eq!(plan(&entries, limits(CHAIN[0] + CHAIN[1])), [(2, 1)]);
    assert_eq!(plan(&entries, limits(CHAIN[0] + CHAIN[3])), [(2, 3)]);
    // without room for it alone it gives too
    let little = plan(&entries, limits(CHAIN[0]));
    assert_eq!(little, [(2, 3), (1, 1)]);
}

#[test]
fn reads_stop_at_their_bytes_but_one_always_goes() {
    let entries = [entry(1, 4, 0), entry(2, 4, 0), entry(3, 4, 0)];
    let some = |read, idle| Limits {
        read,
        idle,
        ..limits(u64::MAX / 2)
    };
    assert_eq!(plan(&entries, some(2 * CHAIN[0], true)), [(1, 0), (2, 0)]);
    assert_eq!(plan(&entries, some(1, true)), [(1, 0)]);
    assert_eq!(plan(&entries, some(1, false)), []);
}

#[test]
fn a_smaller_budget_and_a_trim_lower_what_is_spare() {
    let entries = [unseen(1, 500), entry(2, 0, 0)];
    assert_eq!(plan(&entries, limits(CHAIN[0] + CHAIN[4])), [(1, 4)]);
    let trim = |ticks| Limits {
        trim: ticks,
        ..limits(u64::MAX / 2)
    };
    assert_eq!(plan(&entries, trim(400)), [(1, 4)]);
    assert_eq!(plan(&entries, trim(600)), []);
}

/// Two views of 12 textures each, and memory for one. Reads take three ticks.
struct Room {
    textures: Vec<Entry<'static>>,
    reads: Vec<(u32, u32)>,
    peaks: Vec<Peak>,
    state: State,
    tick: u32,
    moved: u64,
}

const IN_VIEW: u32 = 12;
const ROOM_BUDGET: u64 = IN_VIEW as u64 * (CHAIN[0] + CHAIN[4]);

impl Room {
    fn new() -> Self {
        let level = |slot| if slot < IN_VIEW { 0 } else { 4 };
        Self {
            textures: (0..2 * IN_VIEW).map(|s| entry(s, level(s), 4)).collect(),
            reads: Vec::new(),
            peaks: vec![Peak::default(); 2 * IN_VIEW as usize],
            state: State::default(),
            tick: 0,
            moved: 0,
        }
    }

    fn step(&mut self, view: u32) {
        let now = self.tick;
        self.tick += 1;
        self.reads.retain(|read| read.1 > now);
        for (texture, peak) in self.textures.iter_mut().zip(&mut self.peaks) {
            let shown = texture.slot / IN_VIEW == view;
            texture.wanted = if shown { 0 } else { 4 };
            texture.unseen = if shown { 0 } else { texture.unseen + 1 };
            texture.kind = if shown { Kind::Scene } else { Kind::Unseen };
            peak.note(texture.wanted, texture.kind);
            texture.peak = peak.level;
            let spare = texture.wanted > texture.level;
            texture.surplus = if spare { texture.surplus + 1 } else { 0 };
            texture.busy = self.reads.iter().any(|read| read.0 == texture.slot);
        }
        let in_flight: u64 = (self.textures.iter().filter(|t| t.busy))
            .map(|t| CHAIN[t.level as usize])
            .sum();
        let limits = Limits {
            budget: ROOM_BUDGET,
            read: (32 * MIB).saturating_sub(in_flight),
            idle: in_flight == 0,
            trim: 0,
        };
        for (slot, level) in super::plan(&self.textures, limits, &mut self.state) {
            self.textures[slot as usize].level = level;
            self.moved += CHAIN[level as usize];
            self.reads.push((slot, now + 3));
        }
        let resident: u64 = self.textures.iter().map(|t| CHAIN[t.level as usize]).sum();
        assert!(resident <= ROOM_BUDGET, "tick {now}: {resident} bytes");
    }

    /// The least sharp level in a view.
    fn worst(&self, view: u32) -> u32 {
        let shown = self.textures.iter().filter(|t| t.slot / IN_VIEW == view);
        shown.map(|t| t.level).max().unwrap()
    }
}

#[test]
fn after_a_cut_the_new_view_is_nearly_sharp_at_once_and_soon_whole() {
    let mut room = Room::new();
    for _ in 0..5 {
        room.step(0);
    }
    assert_eq!((room.worst(0), room.moved), (0, 0));
    for _ in 0..5 {
        room.step(1);
    }
    assert!(room.worst(1) <= 1, "level {} after 5 ticks", room.worst(1));
    // (it took 120 ticks before the first one came back)
    for _ in 5..45 {
        room.step(1);
    }
    assert_eq!(room.worst(1), 0, "whole within 45 ticks");
}

#[test]
fn looking_left_and_right_does_not_move_the_room_each_time() {
    let mut room = Room::new();
    let mut settled = 0;
    for tick in 0..800 {
        room.step(tick / 20 % 2);
        if tick == 399 {
            settled = room.moved;
        }
    }
    // less than half of one view, once, and then nothing
    let view = u64::from(IN_VIEW) * CHAIN[0];
    assert!(settled * 2 < view, "{settled} bytes of a view's {view}");
    assert_eq!(room.moved, settled, "it goes on moving");
    assert!(room.worst(0) <= 1 && room.worst(1) <= 1);
}

/// A town of textures of three sizes, with a skinned figure's among them: every 40th, all 4096.
/// Reads take three ticks, at most 32 MiB of them at a time.
struct Town {
    textures: Vec<Entry<'static>>,
    peaks: Vec<Peak>,
    ready: Vec<u32>,
    state: State,
    tick: u32,
    moved: u64,
}

const TOWN: u32 = 600;
/// The town on screen alone wants 2.6 times this.
const TOWN_BUDGET: u64 = 256 * MIB;
const SMALL: u32 = u32::MAX;

fn blocks(top: u32) -> &'static [u64] {
    let mut sizes: Vec<u64> = (0..=top.ilog2())
        .map(|level| u64::from((top >> level).div_ceil(4)).pow(2) * 16)
        .collect();
    for level in (0..sizes.len() - 1).rev() {
        sizes[level] += sizes[level + 1];
    }
    sizes.leak()
}

/// What the town wants of texture `slot`: 230 of them are on screen.
fn town(slot: u32) -> Option<(Kind, u32)> {
    let shown = slot < 230 && slot % 40 != 0;
    shown.then(|| (Kind::Scene, [0, 0, 1, 1, 2][slot as usize % 5]))
}

/// And five textures of a figure, whole.
fn town_and_figure(slot: u32) -> Option<(Kind, u32)> {
    let figure = slot < 200 && slot % 40 == 0;
    figure.then_some((Kind::Figure, 0)).or_else(|| town(slot))
}

impl Town {
    fn new() -> Self {
        let chains = [4096, 2048, 1024].map(blocks);
        let textures = (0..TOWN).map(|slot| {
            let (size, floor) = match slot % 10 {
                0 => (0, 4),
                1..=4 => (1, 3),
                _ => (2, 2),
            };
            Entry {
                kind: Kind::Unseen,
                floor,
                chain: chains[size],
                unseen: 1000,
                ..entry(slot, floor, floor)
            }
        });
        Self {
            textures: textures.collect(),
            peaks: vec![Peak::default(); TOWN as usize],
            ready: vec![0; TOWN as usize],
            state: State::default(),
            tick: 0,
            moved: 0,
        }
    }

    fn resident(&self) -> u64 {
        self.textures.iter().map(|t| t.bytes(t.level)).sum()
    }

    /// `ticks` with the demand of `asks`; the most bytes there were after any of them.
    fn pass(&mut self, ticks: u32, budget: u64, asks: impl Fn(u32) -> Option<(Kind, u32)>) -> u64 {
        let mut most = 0;
        for _ in 0..ticks {
            self.tick += 1;
            let mut in_flight = 0;
            for (at, texture) in self.textures.iter_mut().enumerate() {
                let ask = asks(texture.slot);
                texture.unseen = if ask.is_some() { 0 } else { texture.unseen + 1 };
                let (kind, wanted) = ask.unwrap_or((Kind::Unseen, SMALL));
                texture.kind = kind;
                texture.wanted = wanted.min(texture.floor);
                self.peaks[at].note(texture.wanted, kind);
                texture.peak = self.peaks[at].level;
                let spare = texture.wanted > texture.level;
                texture.surplus = if spare { texture.surplus + 1 } else { 0 };
                texture.busy = self.ready[at] > self.tick;
                if texture.busy {
                    in_flight += texture.bytes(texture.level);
                }
            }
            let limits = Limits {
                budget,
                read: (32 * MIB).saturating_sub(in_flight),
                idle: in_flight == 0,
                trim: 0,
            };
            let mut read = 0;
            let steps = super::plan(&self.textures, limits, &mut self.state);
            for &(slot, level) in &steps {
                let texture = &mut self.textures[slot as usize];
                assert!(!texture.busy && level != texture.level && level <= texture.floor);
                texture.busy = true; // (named once a tick)
                texture.level = level;
                read += texture.bytes(level);
                self.ready[slot as usize] = self.tick + 3;
            }
            assert!(read <= limits.read || steps.len() == 1, "{read} bytes read");
            self.moved += read;
            most = most.max(self.resident());
        }
        most
    }

    /// The most levels a texture of `kind` is below what is wanted of it.
    fn short(&self, kind: Kind) -> u32 {
        let of_kind = self.textures.iter().filter(|t| t.kind == kind);
        let short = of_kind.map(|t| t.level.saturating_sub(t.wanted));
        short.max().unwrap()
    }
}

#[test]
fn a_figure_gets_its_levels_when_the_town_holds_the_budget() {
    let mut t = Town::new();
    let most = t.pass(600, TOWN_BUDGET, town);
    assert!(most <= TOWN_BUDGET && t.resident() > TOWN_BUDGET / 10 * 9);
    let most = t.pass(60, TOWN_BUDGET, town_and_figure);
    let short = t.short(Kind::Figure);
    assert!(
        short <= 1,
        "the figure is {short} levels short after 60 ticks"
    );
    assert!(most <= TOWN_BUDGET, "{most} bytes");
}

#[test]
fn half_the_budget_is_half_the_bytes_with_everything_on_screen() {
    let mut t = Town::new();
    t.pass(600, TOWN_BUDGET, town_and_figure);
    t.pass(60, TOWN_BUDGET / 2, town_and_figure);
    let most = t.pass(300, TOWN_BUDGET / 2, town_and_figure);
    assert!(most <= TOWN_BUDGET / 2, "{} MiB", most / MIB);
    // and back
    t.pass(600, TOWN_BUDGET, town_and_figure);
    assert!(t.resident() > TOWN_BUDGET / 10 * 9 && t.short(Kind::Figure) <= 1);
}

#[test]
fn a_still_view_moves_nothing() {
    let mut t = Town::new();
    t.pass(900, TOWN_BUDGET, town_and_figure);
    let moved = t.moved;
    t.pass(1200, TOWN_BUDGET, town_and_figure);
    assert_eq!(t.moved, moved);
}

/// A tenth of the town a level sharper and back, and another tenth the other way round.
#[test]
fn a_camera_that_sways_across_a_threshold_moves_nothing() {
    for half in [1, 10, 45, 100] {
        let mut t = Town::new();
        t.pass(600, TOWN_BUDGET, town_and_figure);
        let mut settled = 0;
        for turn in 0..2000 / half {
            if turn * half <= 1000 {
                settled = t.moved;
            }
            let sway = |slot| {
                let (kind, level) = town_and_figure(slot)?;
                let nearer = match slot % 10 {
                    3 => turn % 2,
                    7 => 1 - turn % 2,
                    _ => 0,
                };
                Some((kind, level + nearer))
            };
            t.pass(half, TOWN_BUDGET, sway);
        }
        assert_eq!(t.moved, settled, "every {half} ticks");
    }
}

#[test]
fn room_is_lent_and_taken_back_for_what_is_due() {
    // Two that want 4 MiB more than there is: both are due a level less. What is left lends one of
    // them its last level.
    let budget = CHAIN[0] + CHAIN[1] + MIB;
    let mut state = State::default();
    let mut entries = [entry(1, 1, 0), entry(2, 1, 0), entry(3, 4, 4)];
    let limits = limits(budget);
    let wait = CALM - 1;
    for tick in 0..wait {
        assert_eq!(super::plan(&entries, limits, &mut state), [], "tick {tick}");
    }
    assert_eq!(super::plan(&entries, limits, &mut state), [(1, 0)]);
    entries[0].level = 0;
    assert_eq!(super::plan(&entries, limits, &mut state), []);
    // the third comes near
    (entries[2].wanted, entries[2].peak) = (0, 0);
    let steps = super::plan(&entries, limits, &mut state);
    // all three fit a level below their need, so the loan alone goes back and makes the room
    assert_eq!(steps, [(1, 1), (3, 1)]);
}

#[test]
fn held_before_figures_before_the_scene() {
    let of = |kind, slot| Entry {
        kind,
        ..entry(slot, 4, 0)
    };
    let entries = [
        of(Kind::Scene, 1),
        of(Kind::Figure, 2),
        of(Kind::Held, 3),
        of(Kind::Figure, 4),
    ];
    let with_room = plan(&entries, limits(u64::MAX / 2));
    assert_eq!(with_room, [(3, 0), (2, 0), (4, 0), (1, 0)]);
    // a level short for the scene, then for the figures too, then the scene again
    let levels = |budget| {
        let mut levels: Vec<_> = plan(&entries, limits(budget));
        levels.sort_unstable();
        levels.iter().map(|step| step.1).collect::<Vec<_>>()
    };
    assert_eq!(levels(3 * CHAIN[0] + CHAIN[1]), [1, 0, 0, 0]);
    assert_eq!(levels(CHAIN[0] + 3 * CHAIN[1]), [1, 1, 0, 1]);
    assert_eq!(levels(CHAIN[0] + 2 * CHAIN[1] + CHAIN[2]), [2, 1, 0, 1]);
}

#[test]
fn a_budget_below_the_small_levels_leaves_everything_at_them() {
    let mut t = Town::new();
    t.pass(300, TOWN_BUDGET, town_and_figure);
    t.pass(100, MIB, town_and_figure);
    assert!(t.textures.iter().all(|x| x.level == x.floor));
    let moved = t.moved;
    t.pass(300, MIB, town_and_figure);
    assert_eq!(t.moved, moved);
}

#[test]
fn what_the_game_holds_is_ready_when_it_has_its_due_and_loans_go_on() {
    let mut t = Town::new();
    t.pass(600, TOWN_BUDGET, town);
    let held = |slot: u32| match slot {
        400 => Some((Kind::Held, 0)),
        _ => town(slot),
    };
    t.pass(1, TOWN_BUDGET, held);
    assert!(!t.state.held_ready);
    t.pass(30, TOWN_BUDGET, held);
    assert!(t.state.held_ready && t.textures[400].level == 0);
}

/// `texturesSettled`: not while something is on its way, and also when no more fits.
#[test]
fn everything_is_in_when_nothing_more_can_come() {
    let mut state = State::default();
    let mut tick = |entries: &[Entry<'_>], budget: u64| {
        let plan = super::plan(entries, limits(budget), &mut state);
        (plan.len(), state.all_in())
    };
    assert_eq!(tick(&[entry(1, 4, 0)], u64::MAX / 2), (1, false));
    let reading = Entry {
        busy: true,
        ..entry(1, 0, 0)
    };
    assert_eq!(tick(&[reading], u64::MAX / 2), (0, false));
    assert_eq!(tick(&[entry(1, 0, 0)], u64::MAX / 2), (0, true));
    // less than the small levels, which stay
    assert_eq!(tick(&[entry(1, 0, 0)], 1), (1, false));
    assert_eq!(tick(&[entry(1, 4, 0)], 1), (0, true));
}
