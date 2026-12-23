//! Rumble for PlayStation pads that GameController has but whose haptics it can't play (macOS): which HID
//! device is which GCController, and when to open and write one. No I/O; the platform crate does that
//! (`native/macos/src/hid_pads_rumble.rs`).
//!
//! A GCController doesn't say which device it stands for. A pad of a model that is there only once, in both
//! lists, is certain, and so is one of several whose name is there only once. A pair once found holds until one of the two
//! is gone, and pairs are looked for from the start: of two equal pads connected one after the other, the first is
//! known when the second comes, and the second is then the only one left. Two equal pads that
//! came together stay unknown, and neither rumbles: it could be the other player's.

use crate::hid_pads::HidPadModel;

/// Both lists must have stayed as they are for this long (seconds) before a pair is made: each learns of
/// a pad in its own time.
const SETTLED: f32 = 2.0;

/// A pad in one of the two lists.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Listed<Id> {
    pub id: Id,
    pub model: HidPadModel,
    pub name: String,
}

/// The PlayStation model in a GCController's product category ("DualSense", "DualShock 4").
pub fn model_named(category: &str) -> Option<HidPadModel> {
    let category = category.to_ascii_lowercase();
    if category.contains("dualsense") {
        Some(HidPadModel::DualSense)
    } else if category.contains("dualshock") {
        Some(HidPadModel::DualShock4)
    } else {
        None
    }
}

/// Which HID device (by id) each GCController (by address) is.
#[derive(Default)]
pub struct Pairs {
    pairs: Vec<(usize, u32)>,
    /// What had no partner at the last look, and for how long it has been the same.
    left: (Vec<usize>, Vec<u32>),
    unchanged: f32,
}

impl Pairs {
    /// Once a frame, with every PlayStation pad of both lists; `dt` in seconds.
    pub fn update(&mut self, controllers: &[Listed<usize>], devices: &[Listed<u32>], dt: f32) {
        self.pairs.retain(|&(controller, device)| {
            controllers.iter().any(|c| c.id == controller) && devices.iter().any(|d| d.id == device)
        });
        let controllers: Vec<&Listed<usize>> = controllers
            .iter()
            .filter(|c| self.device_of(c.id).is_none())
            .collect();
        let devices: Vec<&Listed<u32>> = devices
            .iter()
            .filter(|d| !self.pairs.iter().any(|&(_, device)| device == d.id))
            .collect();
        let left = (
            controllers.iter().map(|c| c.id).collect(),
            devices.iter().map(|d| d.id).collect(),
        );
        if left != self.left {
            self.left = left;
            self.unchanged = 0.0;
            return;
        }
        // (a long frame is one look, not many)
        self.unchanged += dt.clamp(0.0, 0.25);
        if self.unchanged < SETTLED {
            return;
        }
        for pad in &controllers {
            let model = |model: HidPadModel| model == pad.model;
            let name = |name: &str| !name.is_empty() && name == pad.name;
            let by_model = only_pair(
                controllers.iter().filter(|c| model(c.model)),
                devices.iter().filter(|d| model(d.model)),
            );
            let found = by_model.or_else(|| {
                only_pair(
                    controllers
                        .iter()
                        .filter(|c| model(c.model) && name(&c.name)),
                    devices.iter().filter(|d| model(d.model) && name(&d.name)),
                )
            });
            self.pairs.extend(found);
        }
    }

    pub fn device_of(&self, controller: usize) -> Option<u32> {
        let pair = self.pairs.iter().find(|&&(c, _)| c == controller);
        pair.map(|&(_, device)| device)
    }

    /// No device can be said to be `controller`, and waiting won't change it.
    pub fn unknown(&self, controller: usize) -> bool {
        self.unchanged >= SETTLED && self.device_of(controller).is_none()
    }

    /// The motors' levels for `device`. `levels`: by controller, of those that GameController can't
    /// play. Rest for every other device, and for all of them while another app is in front.
    pub fn level(&self, device: u32, levels: &[(usize, (u8, u8))], in_front: bool) -> (u8, u8) {
        levels
            .iter()
            .find(|&&(controller, _)| in_front && self.device_of(controller) == Some(device))
            .map_or((0, 0), |&(_, level)| level)
    }
}

/// The one controller and the one device, if there is exactly one of each.
fn only_pair<'a>(
    mut controllers: impl Iterator<Item = &'a &'a Listed<usize>>,
    mut devices: impl Iterator<Item = &'a &'a Listed<u32>>,
) -> Option<(usize, u32)> {
    let pair = (controllers.next()?.id, devices.next()?.id);
    (controllers.next().is_none() && devices.next().is_none()).then_some(pair)
}

/// A device's state as something to write to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Outlet {
    #[default]
    Closed,
    /// The writer's thread is opening it.
    Opening,
    Open,
    /// It could not be opened, and is not tried again.
    Refused,
}

/// What to do for a device now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Nothing,
    Open,
    Write,
}

impl Outlet {
    /// `want`: the motors' levels now; `written`: those written last. A device is opened for its first rumble,
    /// not before: opening may make the system ask the player for a permission.
    pub fn step(self, want: (u8, u8), written: (u8, u8)) -> Step {
        match self {
            Outlet::Closed if want != (0, 0) => Step::Open,
            Outlet::Open if want != written => Step::Write,
            _ => Step::Nothing,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use HidPadModel::{DualSense, DualShock4};

    fn pad<Id>(id: Id, model: HidPadModel, name: &str) -> Listed<Id> {
        let name = name.into();
        Listed { id, model, name }
    }

    /// `seconds` of frames.
    fn wait(pairs: &mut Pairs, c: &[Listed<usize>], d: &[Listed<u32>], seconds: f32) {
        for _ in 0..(seconds * 10.0) as usize {
            pairs.update(c, d, 0.1);
        }
    }

    #[test]
    fn a_pad_alone_is_known_once_both_lists_have_settled() {
        let (c, d) = ([pad(0x10, DualSense, "A")], [pad(1, DualSense, "B")]);
        let mut pairs = Pairs::default();
        wait(&mut pairs, &c, &d, 1.5);
        assert_eq!(pairs.device_of(0x10), None);
        assert!(!pairs.unknown(0x10));
        wait(&mut pairs, &c, &d, 1.0);
        assert_eq!(pairs.device_of(0x10), Some(1));
        assert!(!pairs.unknown(0x10));
    }

    #[test]
    fn models_and_names_tell_pads_apart() {
        let c = [
            pad(0x10, DualSense, "DualSense"),
            pad(0x20, DualShock4, "DualShock 4"),
            pad(0x30, DualSense, "DualSense Edge"),
        ];
        let d = [
            pad(1, DualSense, "DualSense Edge"),
            pad(2, DualSense, "DualSense"),
            pad(3, DualShock4, "Wireless Controller"),
        ];
        let mut pairs = Pairs::default();
        wait(&mut pairs, &c, &d, 3.0);
        assert_eq!(pairs.device_of(0x10), Some(2));
        assert_eq!(pairs.device_of(0x20), Some(3));
        assert_eq!(pairs.device_of(0x30), Some(1));
    }

    #[test]
    fn equal_pads_that_came_together_stay_unknown() {
        let c = [pad(0x10, DualSense, "A"), pad(0x20, DualSense, "A")];
        let d = [pad(1, DualSense, "A"), pad(2, DualSense, "A")];
        let mut pairs = Pairs::default();
        wait(&mut pairs, &c, &d, 10.0);
        assert!(pairs.unknown(0x10) && pairs.unknown(0x20));
        let levels = [(0x10, (9, 9)), (0x20, (9, 9))];
        assert_eq!(pairs.level(1, &levels, true), (0, 0));
        assert_eq!(pairs.level(2, &levels, true), (0, 0));
        // one that GameController leaves out makes the other unknown too
        let mut pairs = Pairs::default();
        wait(&mut pairs, &c[..1], &d, 10.0);
        assert!(pairs.unknown(0x10));
        // unplugged and connected again: the one that stayed is known, then the other
        wait(&mut pairs, &c[..1], &d[..1], 3.0);
        assert_eq!(pairs.device_of(0x10), Some(1));
        wait(&mut pairs, &c, &d, 3.0);
        assert_eq!(pairs.device_of(0x20), Some(2));
    }

    #[test]
    fn equal_pads_one_after_the_other_are_known() {
        let c = [pad(0x10, DualSense, "A"), pad(0x20, DualSense, "A")];
        let d = [pad(1, DualSense, "A"), pad(2, DualSense, "A")];
        let mut pairs = Pairs::default();
        wait(&mut pairs, &c[..1], &d[..1], 3.0);
        // the second is in one list first
        wait(&mut pairs, &c, &d[..1], 1.0);
        assert_eq!(pairs.device_of(0x10), Some(1));
        assert_eq!(pairs.device_of(0x20), None);
        wait(&mut pairs, &c, &d, 3.0);
        assert_eq!(pairs.device_of(0x10), Some(1));
        assert_eq!(pairs.device_of(0x20), Some(2));
        let levels = [(0x20, (200, 50))];
        assert_eq!(pairs.level(1, &levels, true), (0, 0));
        assert_eq!(pairs.level(2, &levels, true), (200, 50));
    }

    #[test]
    fn a_pair_ends_with_either_side_and_rests_then() {
        let (c, d) = ([pad(0x10, DualSense, "A")], [pad(1, DualSense, "A")]);
        let levels = [(0x10, (200, 50))];
        let mut pairs = Pairs::default();
        wait(&mut pairs, &c, &d, 3.0);
        assert_eq!(pairs.level(1, &levels, true), (200, 50));
        assert_eq!(pairs.level(1, &levels, false), (0, 0), "another app");
        assert_eq!(pairs.level(1, &[], true), (0, 0), "no request");
        pairs.update(&[], &d, 0.1);
        assert_eq!(pairs.level(1, &levels, true), (0, 0), "controller gone");
        wait(&mut pairs, &c, &d, 3.0);
        pairs.update(&c, &[], 0.1);
        assert_eq!(pairs.device_of(0x10), None);
    }

    #[test]
    fn a_device_is_opened_for_a_rumble_only_and_once() {
        let (rest, some) = ((0, 0), (200, 50));
        assert_eq!(Outlet::Closed.step(rest, rest), Step::Nothing);
        assert_eq!(Outlet::Closed.step(some, rest), Step::Open);
        assert_eq!(Outlet::Opening.step(some, rest), Step::Nothing);
        assert_eq!(Outlet::Refused.step(some, rest), Step::Nothing);
        // opened after the request had ended: nothing to write
        assert_eq!(Outlet::Open.step(rest, rest), Step::Nothing);
        assert_eq!(Outlet::Open.step(some, rest), Step::Write);
        assert_eq!(Outlet::Open.step(some, some), Step::Nothing);
        assert_eq!(Outlet::Open.step(rest, some), Step::Write);
    }

    #[test]
    fn models_by_product_category() {
        assert_eq!(model_named("DualSense"), Some(DualSense));
        assert_eq!(model_named("DualSense Edge"), Some(DualSense));
        assert_eq!(model_named("DualShock 4"), Some(DualShock4));
        assert_eq!(model_named("Xbox One"), None);
    }
}
