//! From where the textures are looked at: the camera, and a view the game says will be next
//! (`hintTextureView`), so that a cut finds its textures in place.

use super::super::model_cache::Box3;
use super::super::Renderer;
use super::distance_to_box;

/// A view to come.
#[derive(Clone, Copy, Debug)]
pub(super) struct Hint {
    eye: [f32; 3],
    /// Metres one unit of the screen's height covers at one metre from it.
    height: f32,
    frames: u32,
}

/// How far away something is, and how many metres a pixel covers at one metre.
pub(super) type Seen = (f32, f32);

/// The view that asks for more detail (`needed_level` goes by the product; closer than 5 cm all is
/// the same to it).
fn sharper(a: Seen, b: Seen) -> Seen {
    let pixel = |(distance, pixel_metres): Seen| distance.max(0.05) * pixel_metres;
    if pixel(b) < pixel(a) {
        b
    } else {
        a
    }
}

impl Hint {
    fn new(eye: [f32; 3], fov_y: f32, frames: u32) -> Option<Self> {
        let sound = eye.iter().all(|at| at.is_finite()) && fov_y > 0.0 && fov_y < 180.0;
        (sound && frames > 0).then(|| Self {
            eye,
            height: 2.0 * (fov_y.to_radians() / 2.0).tan(),
            // (given between two frames, the first tick comes before anything was drawn)
            frames: frames.saturating_add(1),
        })
    }

    /// Something inside `bounds` from here, on a screen `rows` pixels high. Without bounds it may be
    /// anywhere: right here.
    fn sees(&self, bounds: Option<Box3>, rows: u32) -> Seen {
        let distance = bounds.map_or(0.0, |(lo, hi)| distance_to_box(self.eye, lo, hi));
        (distance, self.height / rows.max(1) as f32)
    }
}

impl Renderer {
    /// For at least `frames` frames everything drawn, and every visible scene node, asks for its textures from
    /// the camera at `eye` with the vertical angle `fov_y` (degrees) as well as from the one in use,
    /// whichever needs more. It replaces the view before it; 0 frames ends it, as does what is no
    /// view.
    pub fn hint_texture_view(&mut self, eye: [f32; 3], fov_y: f32, frames: u32) {
        self.texture_streaming.hint = Hint::new(eye, fov_y, frames);
        self.texture_streaming.unasked_ticks = 2;
    }

    /// Whether every streamed texture has what the screen, a hinted view and `raiseModelTextures` ask
    /// of it, as sharp as the budget lets it. True where nothing streams. Not before a new hint has
    /// been asked for by a whole frame.
    pub fn textures_settled(&self) -> bool {
        let streaming = &self.texture_streaming;
        let asked = streaming.unasked_ticks == 0;
        streaming.entries.is_empty() || asked && streaming.plan_state.all_in()
    }

    pub(super) fn texture_view_hinted(&self) -> bool {
        self.texture_streaming.hint.is_some()
    }

    /// Whether the hinted view is nearer than `distance` to `bounds`.
    pub(super) fn hinted_view_within(&self, bounds: Option<Box3>, distance: f32) -> bool {
        let hint = self.texture_streaming.hint;
        hint.is_some_and(|hint| hint.sees(bounds, 1).0 < distance)
    }

    /// A frame of the hinted view is over.
    pub(super) fn count_down_hinted_view(&mut self) {
        let ticks = &mut self.texture_streaming.unasked_ticks;
        *ticks = ticks.saturating_sub(1);
        let hint = &mut self.texture_streaming.hint;
        *hint = hint.and_then(|hint| {
            let frames = hint.frames - 1;
            (frames > 0).then_some(Hint { frames, ..hint })
        });
    }

    /// How something inside `bounds` is seen that is `distance` from the camera (`None`: not in its
    /// view), by the camera or the hinted view, whichever needs more detail of it.
    pub(super) fn sharpest_view(&self, distance: Option<f32>, bounds: Option<Box3>) -> Seen {
        let (pixel_metres, orthographic) = self.streaming_pixel_metres();
        let camera = distance.map(|distance| {
            let distance = if orthographic { 1.0 } else { distance };
            (distance, pixel_metres)
        });
        let hint = self.texture_streaming.hint;
        let hinted = hint.map(|hint| hint.sees(bounds, self.pipeline_size().1));
        match (camera, hinted) {
            (Some(camera), Some(hinted)) => sharper(camera, hinted),
            (Some(seen), None) | (None, Some(seen)) => seen,
            (None, None) => (f32::MAX, pixel_metres),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOX: Option<Box3> = Some(([-1.0, 0.0, -11.0], [1.0, 2.0, -10.0]));

    #[test]
    fn a_hint_sees_from_its_place_and_angle() {
        let hint = Hint::new([0.0, 1.0, -8.0], 90.0, 3).unwrap();
        let (distance, pixel_metres) = hint.sees(BOX, 512);
        assert_eq!(distance, 2.0);
        assert!((pixel_metres - 1.0 / 256.0).abs() < 1e-6);
        assert_eq!(hint.sees(None, 512).0, 0.0, "no bounds: at its nearest");
        // a long lens needs more detail from the same place
        let long = Hint::new([0.0, 1.0, -8.0], 10.0, 3).unwrap();
        assert!(long.sees(BOX, 512).1 < 0.1 * pixel_metres);
    }

    #[test]
    fn what_needs_more_detail_counts_near_or_through_a_long_lens() {
        assert_eq!(sharper((10.0, 0.01), (2.0, 0.01)), (2.0, 0.01));
        assert_eq!(sharper((2.0, 0.01), (10.0, 0.01)), (2.0, 0.01));
        assert_eq!(sharper((10.0, 0.01), (20.0, 0.001)), (20.0, 0.001));
        assert_eq!(sharper((0.0, 0.01), (0.04, 0.01)), (0.0, 0.01));
    }

    #[test]
    fn what_is_no_view_is_no_hint() {
        let eye = [0.0; 3];
        for (eye, fov, frames) in [
            (eye, 60.0, 0),
            (eye, 0.0, 9),
            (eye, 180.0, 9),
            (eye, f32::NAN, 9),
            ([f32::NAN, 0.0, 0.0], 60.0, 9),
            ([0.0, f32::INFINITY, 0.0], 60.0, 9),
        ] {
            assert!(Hint::new(eye, fov, frames).is_none());
        }
    }
}
