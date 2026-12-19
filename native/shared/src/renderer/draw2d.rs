//! Immediate-mode 2D shape drawing (rect/line/circle — batched quads
//! over the white texture) and this-frame output plumbing
//! (FrameTarget: swapchain frame or the headless offscreen target).
//! Split out of renderer/mod.rs (2000-line file policy).

use super::types::Vertex2D;
use super::Renderer;
use crate::gpu;

impl Renderer {
    pub fn draw_rect(&mut self, x: f64, y: f64, w: f64, h: f64, r: f64, g: f64, b: f64, a: f64) {
        self.ensure_draw_state(0);
        let color = Self::color_to_f32_srgb(r, g, b, a);
        let base = self.vertices_2d.len() as u32;
        let (x, y, w, h) = (x as f32, y as f32, w as f32, h as f32);

        self.vertices_2d.push(Vertex2D {
            position: [x, y],
            uv: [0.0, 0.0],
            color,
        });
        self.vertices_2d.push(Vertex2D {
            position: [x + w, y],
            uv: [0.0, 0.0],
            color,
        });
        self.vertices_2d.push(Vertex2D {
            position: [x + w, y + h],
            uv: [0.0, 0.0],
            color,
        });
        self.vertices_2d.push(Vertex2D {
            position: [x, y + h],
            uv: [0.0, 0.0],
            color,
        });

        self.indices_2d
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    pub fn draw_rect_lines(
        &mut self,
        x: f64,
        y: f64,
        w: f64,
        h: f64,
        thickness: f64,
        r: f64,
        g: f64,
        b: f64,
        a: f64,
    ) {
        let t = thickness;
        self.draw_rect(x, y, w, t, r, g, b, a);
        self.draw_rect(x, y + h - t, w, t, r, g, b, a);
        self.draw_rect(x, y + t, t, h - 2.0 * t, r, g, b, a);
        self.draw_rect(x + w - t, y + t, t, h - 2.0 * t, r, g, b, a);
    }

    pub fn draw_line(
        &mut self,
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        thickness: f64,
        r: f64,
        g: f64,
        b: f64,
        a: f64,
    ) {
        self.ensure_draw_state(0);
        let color = Self::color_to_f32_srgb(r, g, b, a);
        let dx = (x2 - x1) as f32;
        let dy = (y2 - y1) as f32;
        let len = (dx * dx + dy * dy).sqrt();
        if len == 0.0 {
            return;
        }
        let half_t = (thickness as f32) * 0.5;
        let nx = -dy / len * half_t;
        let ny = dx / len * half_t;
        let (x1, y1, x2, y2) = (x1 as f32, y1 as f32, x2 as f32, y2 as f32);
        let base = self.vertices_2d.len() as u32;

        self.vertices_2d.push(Vertex2D {
            position: [x1 + nx, y1 + ny],
            uv: [0.0, 0.0],
            color,
        });
        self.vertices_2d.push(Vertex2D {
            position: [x1 - nx, y1 - ny],
            uv: [0.0, 0.0],
            color,
        });
        self.vertices_2d.push(Vertex2D {
            position: [x2 - nx, y2 - ny],
            uv: [0.0, 0.0],
            color,
        });
        self.vertices_2d.push(Vertex2D {
            position: [x2 + nx, y2 + ny],
            uv: [0.0, 0.0],
            color,
        });

        self.indices_2d
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    pub fn draw_circle(&mut self, cx: f64, cy: f64, radius: f64, r: f64, g: f64, b: f64, a: f64) {
        self.ensure_draw_state(0);
        let color = Self::color_to_f32_srgb(r, g, b, a);
        let segments = 36u32;
        let base = self.vertices_2d.len() as u32;
        let (cx, cy, radius) = (cx as f32, cy as f32, radius as f32);

        self.vertices_2d.push(Vertex2D {
            position: [cx, cy],
            uv: [0.0, 0.0],
            color,
        });
        for i in 0..segments {
            let angle = (i as f32) / (segments as f32) * std::f32::consts::TAU;
            self.vertices_2d.push(Vertex2D {
                position: [cx + radius * angle.cos(), cy + radius * angle.sin()],
                uv: [0.0, 0.0],
                color,
            });
        }
        for i in 0..segments {
            let next = if i + 1 < segments { i + 1 } else { 0 };
            self.indices_2d
                .extend_from_slice(&[base, base + 1 + i, base + 1 + next]);
        }
    }

    pub fn draw_circle_lines(
        &mut self,
        cx: f64,
        cy: f64,
        radius: f64,
        r: f64,
        g: f64,
        b: f64,
        a: f64,
    ) {
        let segments = 36;
        for i in 0..segments {
            let a1 = (i as f64) / (segments as f64) * std::f64::consts::TAU;
            let a2 = ((i + 1) as f64) / (segments as f64) * std::f64::consts::TAU;
            self.draw_line(
                cx + radius * a1.cos(),
                cy + radius * a1.sin(),
                cx + radius * a2.cos(),
                cy + radius * a2.sin(),
                1.0,
                r,
                g,
                b,
                a,
            );
        }
    }
}

/// This frame's output: a swapchain frame, or the persistent offscreen
/// texture in headless mode.
pub(crate) enum FrameTarget {
    Surface(gpu::SurfaceTexture),
    Headless,
}

fn should_reconfigure_surface(status: &gpu::CurrentSurfaceTexture, failure_count: u32) -> bool {
    match status {
        // A visible Metal window can report Occluded on its first drawable
        // after a long synchronous scene import. One configure recovers that
        // stale initial swapchain without recreating it forever while a real
        // hidden/minimized window remains occluded.
        gpu::CurrentSurfaceTexture::Occluded => failure_count == 1,
        gpu::CurrentSurfaceTexture::Outdated | gpu::CurrentSurfaceTexture::Lost => {
            failure_count == 1 || failure_count % 60 == 0
        }
        _ => false,
    }
}

impl Renderer {
    /// Acquire the frame target. `None` means the swapchain was lost and
    /// has been reconfigured — skip this frame.
    pub(super) fn acquire_frame(&self) -> Option<FrameTarget> {
        static ACQUIRE_FAILURES: std::sync::atomic::AtomicU32 =
            std::sync::atomic::AtomicU32::new(0);

        match &self.surface {
            Some(surface) => match surface.get_current_texture() {
                gpu::CurrentSurfaceTexture::Success(t)
                | gpu::CurrentSurfaceTexture::Suboptimal(t) => {
                    ACQUIRE_FAILURES.store(0, std::sync::atomic::Ordering::Relaxed);
                    Some(FrameTarget::Surface(t))
                }
                status => {
                    // Timeout and Occluded explicitly mean "try again later".
                    // Reconfiguring those states leaked backend swapchains on
                    // Metal, and because no present occurred the ordinary
                    // vsync pacing vanished too: a hidden window could spin
                    // tens of thousands of frames and consume gigabytes.
                    let status_name = match status {
                        gpu::CurrentSurfaceTexture::Timeout => "timeout",
                        gpu::CurrentSurfaceTexture::Occluded => "occluded",
                        gpu::CurrentSurfaceTexture::Outdated => "outdated",
                        gpu::CurrentSurfaceTexture::Lost => "lost",
                        gpu::CurrentSurfaceTexture::Validation => "validation",
                        gpu::CurrentSurfaceTexture::Success(_)
                        | gpu::CurrentSurfaceTexture::Suboptimal(_) => unreachable!(),
                    };
                    let n = ACQUIRE_FAILURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if n == 1 || n % 300 == 0 {
                        crate::ffi::log_error(&format!(
                            "bloom: surface acquire {status_name} (count={n}) — skipping frame"
                        ));
                    }
                    // Recover one stale first drawable, or a genuinely lost
                    // surface at a bounded cadence. Repeated Occluded/Timeout
                    // statuses never allocate another Metal swapchain.
                    if should_reconfigure_surface(&status, n) {
                        surface.configure(&self.device, &self.surface_config);
                    }
                    // Fifo pacing happens at present, which this path skips.
                    // Supply a small fallback wait so minimized/occluded native
                    // windows do not become a busy loop. Browsers supply their
                    // own requestAnimationFrame pacing.
                    #[cfg(not(target_arch = "wasm32"))]
                    std::thread::sleep(std::time::Duration::from_millis(16));
                    None
                }
            },
            None => Some(FrameTarget::Headless),
        }
    }

    pub(super) fn frame_texture<'a>(&'a self, target: &'a FrameTarget) -> &'a gpu::Texture {
        match target {
            FrameTarget::Surface(t) => &t.texture,
            FrameTarget::Headless => self
                .headless_target
                .as_ref()
                .expect("headless renderer always owns a headless_target"),
        }
    }

    pub(super) fn present_frame(&self, target: FrameTarget) {
        if let FrameTarget::Surface(t) = target {
            t.present();
        }
    }
}

#[cfg(test)]
mod surface_recovery_tests {
    use super::should_reconfigure_surface;
    use crate::gpu;

    #[test]
    fn initial_occlusion_gets_one_bounded_recovery() {
        let occluded = gpu::CurrentSurfaceTexture::Occluded;
        assert!(should_reconfigure_surface(&occluded, 1));
        assert!(!should_reconfigure_surface(&occluded, 2));
        assert!(!should_reconfigure_surface(&occluded, 300));
    }

    #[test]
    fn lost_surface_retries_slowly_and_timeout_never_reconfigures() {
        let lost = gpu::CurrentSurfaceTexture::Lost;
        assert!(should_reconfigure_surface(&lost, 1));
        assert!(!should_reconfigure_surface(&lost, 2));
        assert!(should_reconfigure_surface(&lost, 60));
        assert!(!should_reconfigure_surface(
            &gpu::CurrentSurfaceTexture::Timeout,
            1,
        ));
    }
}

impl Renderer {
    /// Slot zero always contains the logical-pixel identity. The selected
    /// uniform slot holds the complete 2D camera transform.
    pub(crate) fn identity_2d(&mut self, draw: impl FnOnce(&mut Self)) {
        let saved = (self.current_uniform_idx, self.render_mode, self.scissor_2d);
        self.end_mode_2d();
        self.scissor_2d = 0;
        draw(self);
        (self.current_uniform_idx, self.render_mode, self.scissor_2d) = saved;
    }

    /// Physical edges, already intersected by layout. Index zero is unbounded.
    pub(crate) fn clip_2d(&mut self, rect: [u32; 4]) -> bool {
        let [x, y, right, bottom] = rect;
        if x >= right.min(self.physical_width()) || y >= bottom.min(self.physical_height()) {
            return false;
        }
        if rect == [0, 0, self.physical_width(), self.physical_height()] {
            self.scissor_2d = 0;
        } else {
            if self.scissors_2d.last() != Some(&rect) {
                self.scissors_2d.push(rect);
            }
            self.scissor_2d = self.scissors_2d.len();
        }
        true
    }
}
