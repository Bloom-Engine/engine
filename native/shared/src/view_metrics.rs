//! A UIKit view's geometry, published on the main thread (layout, safe-area
//! and trait callbacks) and read by a game-thread frame loop, which must not
//! message UIKit views itself. Platform-neutral so it is tested anywhere.
use std::sync::Mutex;

/// The view's size and safe-area insets in points, and its display scale.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ViewMetrics {
    pub size: [f64; 2],
    pub display_scale: f64,
    /// Top, right, bottom, left.
    pub insets: [f64; 4],
}

/// What a frame loop derives from it at a surface scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Surface {
    /// The engine's pixel scale: display scale times surface scale.
    pub scale: f64,
    pub pixels: [u32; 2],
    /// Safe-area insets in those pixels, top, right, bottom, left.
    pub insets: [f64; 4],
}

impl ViewMetrics {
    fn valid(&self) -> bool {
        self.size
            .iter()
            .chain(&self.insets)
            .all(|v| v.is_finite() && *v >= 0.)
            && self.display_scale.is_finite()
            && self.display_scale > 0.
    }
    /// None for a view with no area yet.
    pub fn surface(&self, surface_scale: f64) -> Option<Surface> {
        let scale = self.display_scale * surface_scale;
        let pixels = self.size.map(|v| (v * scale) as u32);
        (self.valid() && scale > 0. && pixels[0] > 0 && pixels[1] > 0).then(|| Surface {
            scale,
            pixels,
            insets: self.insets.map(|v| v * scale),
        })
    }
}

static LATEST: Mutex<Option<ViewMetrics>> = Mutex::new(None);

/// Main thread. Invalid geometry (no scale, non-finite) is ignored.
pub fn publish(m: ViewMetrics) {
    if m.valid() {
        *LATEST.lock().unwrap_or_else(|e| e.into_inner()) = Some(m);
    }
}

/// Game thread: the latest published geometry.
pub fn current() -> Option<ViewMetrics> {
    *LATEST.lock().unwrap_or_else(|e| e.into_inner())
}

/// The view went away.
pub fn clear() {
    *LATEST.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn surface_from_points_scale_and_insets() {
        let m = ViewMetrics {
            size: [390., 844.],
            display_scale: 3.,
            insets: [47., 0., 34., 0.],
        };
        let s = m.surface(1.).unwrap();
        assert_eq!(s.pixels, [1170, 2532]);
        assert_eq!(s.insets, [141., 0., 102., 0.]);
        let s = m.surface(0.5).unwrap();
        assert_eq!((s.scale, s.pixels), (1.5, [585, 1266]));
        assert!(ViewMetrics {
            size: [0., 844.],
            ..m
        }
        .surface(1.)
        .is_none());
        assert!(ViewMetrics {
            display_scale: f64::NAN,
            ..m
        }
        .surface(1.)
        .is_none());
        // Published from one thread, read whole on another.
        publish(ViewMetrics {
            display_scale: 0.,
            ..m
        });
        let before = current();
        std::thread::spawn(move || publish(m)).join().unwrap();
        assert_eq!(current(), Some(m));
        assert!(before.is_none() || before == Some(m));
    }
}
