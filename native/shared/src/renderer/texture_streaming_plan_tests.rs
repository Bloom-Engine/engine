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
        level,
        wanted,
        surplus: 0,
        unseen: 0,
        asked: false,
        busy: false,
        chain: &CHAIN,
    }
}

/// A texture nothing shows, for so many ticks, whole.
fn unseen(slot: u32, ticks: u32) -> Entry<'static> {
    Entry {
        surplus: ticks,
        unseen: ticks,
        ..entry(slot, 0, 4)
    }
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
        asked: true,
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

#[test]
fn what_is_on_screen_keeps_its_levels_for_long() {
    let full = limits(CHAIN[0] + CHAIN[4]);
    // shown, and one level too sharp
    let shown = |surplus| Entry {
        surplus,
        ..entry(1, 0, 1)
    };
    assert_eq!(plan(&[shown(119), entry(2, 4, 0)], full), []);
    // after that it gives its level, and the raise takes what fits
    let lowered = plan(&[shown(120), entry(2, 4, 0)], full);
    assert_eq!(lowered[0], (1, 1));
    assert_eq!(lowered[1], (2, 1));
}

#[test]
fn what_was_just_out_of_sight_gives_one_level_and_only_to_an_urgent_raise() {
    let full = limits(2 * CHAIN[0]);
    // one level short is not urgent
    assert_eq!(
        plan(&[unseen(1, 5), unseen(2, 5), entry(3, 1, 0)], full),
        []
    );
    // far below its need: one level from one of them, and the raise stops a level short
    let far = entry(3, 4, 0);
    assert_eq!(
        plan(&[unseen(1, 5), unseen(2, 6), far], full),
        [(2, 1), (3, 1)]
    );
    // asked for: it goes to its need, with a level from both
    let asked = Entry { asked: true, ..far };
    assert_eq!(
        plan(&[unseen(1, 5), unseen(2, 6), asked], full),
        [(2, 1), (1, 1), (3, 0)]
    );
}

#[test]
fn a_texture_the_game_holds_is_never_taken_back() {
    // raised and not shown: its wanted level is the asked one, so it holds no surplus
    let held = Entry {
        asked: true,
        unseen: 1000,
        ..entry(1, 0, 0)
    };
    assert_eq!(
        plan(&[held, entry(2, 4, 0)], limits(CHAIN[0] + CHAIN[4])),
        []
    );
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
            tick: 0,
            moved: 0,
        }
    }

    fn step(&mut self, view: u32) {
        let now = self.tick;
        self.tick += 1;
        self.reads.retain(|read| read.1 > now);
        for texture in &mut self.textures {
            let shown = texture.slot / IN_VIEW == view;
            texture.wanted = if shown { 0 } else { 4 };
            texture.unseen = if shown { 0 } else { texture.unseen + 1 };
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
        for (slot, level) in plan(&self.textures, limits) {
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
