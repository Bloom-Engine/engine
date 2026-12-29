use crate::audio::AudioMixer;
use crate::drs::DrsController;
use crate::frame_callbacks::FrameCallbackSystem;
use crate::input::InputState;
#[cfg(feature = "models3d")]
use crate::models::ModelManager;
#[cfg(all(feature = "jolt", not(target_arch = "wasm32")))]
use crate::physics_jolt::JoltPhysics;
use crate::postfx::PostFxPipeline;
use crate::profiler::Profiler;
use crate::renderer::Renderer;
use crate::scene::SceneGraph;
use crate::text_renderer::TextRenderer;
use crate::textures::TextureManager;

#[cfg(not(feature = "web"))]
use std::time::Instant;
#[cfg(feature = "web")]
use web_time::Instant;

fn parse_quality_fixed_timestep(value: Option<&str>) -> Option<f64> {
    value
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value > 0.0)
        .map(|value| value.min(EngineState::MAX_DELTA_TIME))
}

pub struct EngineState {
    pub renderer: Renderer,
    pub text: TextRenderer,
    pub(crate) uis: crate::handles::HandleRegistry<crate::ui::Ui>,
    /// The runtime UI's screen-reader projection (published at end_frame).
    pub(crate) ax: crate::ui::AxPublisher,
    pub input: InputState,
    pub audio: AudioMixer,
    pub textures: TextureManager,
    #[cfg(feature = "models3d")]
    pub models: ModelManager,
    pub scene: SceneGraph,
    pub frame_callbacks: FrameCallbackSystem,
    pub postfx: Option<PostFxPipeline>,
    pub profiler: Profiler,
    pub screenshot_pending: bool,
    pub drs: DrsController,
    /// The quality governor on a phone, tablet or TV (`quality_governor`, issue 769); `None`
    /// elsewhere, and where the game or `BLOOM_GOVERNOR=0` turned it off.
    pub governor: Option<crate::quality_governor::Running>,
    /// Whether `governor` was looked at yet (it starts at the first frame).
    governor_checked: bool,
    /// Whether the governor reads the GPU frame clock (else the frame's wall time).
    governor_clock: bool,
    /// The frame of the clock's last reading the governor took.
    governor_last_frame: u64,
    /// EN-026 / EN-027 — particle pools and the decal ring. Both are pure CPU
    /// state that feeds dynamic instance buffers; they own no GPU resources of
    /// their own beyond the buffer handles they were given at creation.
    pub particles: crate::particles::ParticleManager,
    pub decals: crate::decals::DecalManager,
    /// The world streamer (tiles round a focus, their collision, the
    /// entities of the world and its save). Empty and idle until a game
    /// opens a streamed world.
    pub world_stream: crate::world_stream::WorldStream,
    /// Hands freed load-time memory back once a load is over (app_services/heap_after_load.rs).
    heap_after_load: crate::app_services::heap_after_load::HeapAfterLoad,
    /// Models loading on threads (`loadModelAsync`), made a share each frame.
    #[cfg(feature = "models3d")]
    pub async_models: crate::models_async::AsyncModels,
    /// EN-025 — ragdoll slots. Bodies live in the Jolt world; this owns the
    /// bone->body mapping that turns them back into a skinned pose.
    #[cfg(all(feature = "models3d", feature = "jolt"))]
    pub ragdolls: crate::ragdoll::RagdollManager,

    // Timing
    pub target_fps: f64,
    /// Opt-in (`setFramePacing`): under vsync too, hold each frame to at least 1/pace_fps (a 120 Hz display at 60).
    pub pace_fps: f64,
    /// When the paced frame before this one was due to end (`pace_fps`).
    pub pace_due: Option<Instant>,
    pub delta_time: f64,
    last_frame_time: Instant,
    frame_count: u64,
    fps_timer: Instant,
    fps_frame_count: u64,
    current_fps: f64,
    start_time: Instant,
    /// Deterministic renderer/frame-callback clock used by governed quality
    /// captures. Public elapsed time remains a wall clock so performance
    /// measurement cannot accidentally report simulated frame duration.
    quality_fixed_timestep: Option<f64>,
    quality_time: f64,

    pub should_close: bool,

    // Read-back state for the split FFI getters: bloom_scene_pick /
    // bloom_scene_pick_all / bloom_project_to_screen store here, and the
    // bloom_pick_hit_* / bloom_pick_all_* / bloom_project_screen_y getters
    // read the components back one f64 at a time (Perry FFI returns are
    // scalar). Lived in per-crate `static mut`s before the FFI
    // unification.
    pub last_pick: Option<crate::picking::PickResult>,
    pub last_pick_all: Vec<crate::picking::PickResult>,
    pub last_project: (f64, f64),

    // When true, end_frame() takes a direct-to-swapchain path that skips
    // scene graph prep, shadow maps, HDR/post-FX, SDF/WSRC bakes, etc.
    // Intended for pure-2D games that only need the batched 2D pipeline.
    // Off by default to preserve existing behaviour.
    pub direct_2d_mode: bool,

    #[cfg(all(feature = "jolt", not(target_arch = "wasm32")))]
    pub jolt: JoltPhysics,
}

impl EngineState {
    pub fn new(renderer: Renderer) -> Self {
        crate::crash::install();
        crate::logging::install();
        // BLOOM_MEM_STATS: the line printed while no frame ends (a load before the first frame)
        crate::app_services::memory_figures::start();
        let now = Instant::now();
        let quality_fixed_timestep_value = std::env::var("BLOOM_QUALITY_FIXED_TIMESTEP").ok();
        let quality_fixed_timestep =
            parse_quality_fixed_timestep(quality_fixed_timestep_value.as_deref());
        let mut profiler = Profiler::new();
        // BLOOM_HITCH_CPU=1 (with BLOOM_HITCH_MS): the hitch line at the pace a
        // player gets. CPU phases only, no GPU timestamps, so no blocking
        // read-back serialises the frame.
        if std::env::var("BLOOM_HITCH_CPU").is_ok_and(|v| v.trim() == "1") {
            profiler.set_enabled(true);
        } else {
            profiler.init_gpu(&renderer.device, &renderer.queue);
        }
        // Ticket 007b: tell the scene graph whether the device was
        // created with HW ray-query so geometry upload pays the BLAS /
        // BLAS_INPUT cost only when it can be used.
        let mut scene = SceneGraph::new();
        scene.hw_rt_enabled = renderer.hw_rt_enabled;
        Self {
            renderer,
            text: TextRenderer::new(),
            uis: Default::default(),
            ax: Default::default(),
            input: InputState::new(),
            audio: AudioMixer::new(),
            textures: TextureManager::new(),
            #[cfg(feature = "models3d")]
            models: ModelManager::new(),
            scene,
            frame_callbacks: FrameCallbackSystem::new(),
            postfx: None,
            profiler,
            screenshot_pending: false,
            drs: DrsController::new(),
            governor: None,
            governor_checked: false,
            governor_clock: false,
            governor_last_frame: u64::MAX,
            particles: crate::particles::ParticleManager::new(),
            decals: crate::decals::DecalManager::new(),
            world_stream: crate::world_stream::WorldStream::default(),
            heap_after_load: Default::default(),
            #[cfg(feature = "models3d")]
            async_models: Default::default(),
            #[cfg(all(feature = "models3d", feature = "jolt"))]
            ragdolls: crate::ragdoll::RagdollManager::new(),
            target_fps: 60.0,
            pace_fps: 0.0,
            pace_due: None,
            delta_time: 0.0,
            last_frame_time: now,
            frame_count: 0,
            fps_timer: now,
            fps_frame_count: 0,
            current_fps: 0.0,
            start_time: now,
            quality_fixed_timestep,
            quality_time: 0.0,
            should_close: false,
            last_pick: None,
            last_pick_all: Vec::new(),
            last_project: (0.0, 0.0),
            direct_2d_mode: false,
            #[cfg(all(feature = "jolt", not(target_arch = "wasm32")))]
            jolt: JoltPhysics::new(),
        }
    }

    /// Hard ceiling on the delta time games observe. A debugger pause, OS
    /// hitch, or backgrounded tab produces one slowed-down frame instead
    /// of a quarter-hour dt that explodes physics, animation, and any
    /// game-side `pos += vel * dt`. Matches Unity's maximumDeltaTime
    /// default order of magnitude.
    pub const MAX_DELTA_TIME: f64 = 0.25;

    /// The quality governor's frame (issue 769): started at the first frame on a mobile class,
    /// fed the GPU's frame time read late from the profiler's timestamps.
    fn govern(&mut self) {
        if !self.governor_checked {
            self.governor_checked = true;
            self.governor = crate::quality_governor::start(&self.renderer, self.target_fps as f32);
            // the GPU frame clock (profiler.rs): the GPU's busy time a few frames late, never
            // waited for; false without timestamp queries
            self.governor_clock =
                self.governor.is_some() && self.profiler.set_gpu_frame_clock(true);
        }
        // a game that turns DRS on later takes the render scale over
        if self.drs.enabled {
            self.governor = None;
        }
        let Some(governor) = self.governor.as_mut() else {
            return;
        };
        let dt = self.delta_time as f32;
        let mut sink = GovernedEngine {
            renderer: &mut self.renderer,
            pace_fps: &mut self.pace_fps,
        };
        if self.governor_clock {
            // each frame's reading once: the clock repeats its newest until a newer one comes
            let reading = self.profiler.gpu_frame_time().and_then(|(ms, age)| {
                let frame = self.frame_count.saturating_sub(age);
                (frame != self.governor_last_frame).then(|| {
                    self.governor_last_frame = frame;
                    ms as f32
                })
            });
            governor.frame(reading, 0.0, dt, &mut sink);
        } else {
            // no timestamps: the frame's wall time
            governor.frame_cpu_only(dt * 1000.0, dt, &mut sink);
        }
    }

    pub fn begin_frame(&mut self) {
        let now = Instant::now();
        self.delta_time = if let Some(fixed_timestep) = self.quality_fixed_timestep {
            self.quality_time += fixed_timestep;
            fixed_timestep
        } else {
            now.duration_since(self.last_frame_time)
                .as_secs_f64()
                .min(Self::MAX_DELTA_TIME)
        };
        self.last_frame_time = now;

        // DRS samples wall-clock frame time and may step render_scale
        // up or down before this frame's renderer work begins. No-op
        // when disabled (default) — and the controller's own cooldown
        // + hysteresis bound how often a step actually happens.
        self.drs.tick(self.delta_time, &mut self.renderer);
        self.govern();

        self.fps_frame_count += 1;
        let fps_elapsed = now.duration_since(self.fps_timer).as_secs_f64();
        if fps_elapsed >= 1.0 {
            self.current_fps = self.fps_frame_count as f64 / fps_elapsed;
            self.fps_frame_count = 0;
            self.fps_timer = now;
        }

        self.input.begin_frame();
        for (_, ui) in self.uis.iter_mut() {
            ui.release_buttons(&self.input);
        }
        self.renderer.begin_frame_at(self.renderer_time());
        // All submissions and split views must see one shader generation.
        self.renderer.poll_material_hot_reload();
        self.frame_count += 1;

        // the frame's share of the loading models (`loadModelAsync`), before
        // the game's callbacks see which are ready
        #[cfg(feature = "models3d")]
        {
            self.profiler.begin("async_models");
            self.async_models
                .pump(&mut self.models, &mut self.renderer, &mut self.scene);
            self.profiler.end("async_models");
        }

        // Run frame callbacks after begin_frame (matching R3F's useFrame timing)
        self.profiler.begin("frame_callbacks");
        self.frame_callbacks.run_all(self.delta_time);
        self.profiler.end("frame_callbacks");
    }

    pub fn end_frame(&mut self) {
        // the frame's new glyphs, once, before it is drawn
        self.text.upload(&mut self.renderer);
        self.heap_after_load.frame();
        self.look_at_loaded_models();
        // BLOOM_MEM_STATS: where the memory goes, once a second (the shares are the models', so
        // without models3d the line keeps them at 0)
        #[cfg(feature = "models3d")]
        crate::app_services::memory_figures::note_shares(&self.renderer, &self.models, &self.scene);
        // and the line itself, with the features' GPU memory
        crate::app_services::memory_figures::note_frame(&mut self.renderer, &self.scene);
        // nodes on moving glTF nodes take their joints' poses (scene/node_motion.rs)
        #[cfg(feature = "models3d")]
        {
            let models = &self.models;
            self.scene
                .follow_joints(|animation, joint| models.joint_world(animation, joint));
        }
        if self.direct_2d_mode {
            // Fast path for pure-2D games: render direct to the swapchain,
            // skipping scene prep, shadow maps, HDR/tonemap, SSAO, bloom,
            // SDF/WSRC bakes and mesh-card capture. On mobile GPUs the
            // full deferred pipeline easily costs tens of ms/frame even
            // when the scene graph is empty; this path typically hits
            // 60 fps on the same device.
            self.profiler.begin("render_total");
            self.renderer.end_frame();
            self.profiler.end("render_total");
        } else if self.renderer.scene_covered() && self.renderer.rt_color_view.is_none() {
            // The scene is covered (renderer/scene_cover.rs): uploads, BLAS builds and
            // streaming go on; the 3D frame is skipped and the 2D layer drawn.
            self.profiler.begin("scene_prepare");
            self.renderer.prepare_scene_graph(&mut self.scene, false);
            self.profiler.end("scene_prepare");
            self.profiler.begin("render_total");
            self.renderer.covered_frame(&mut self.scene);
            self.profiler.end("render_total");
        } else if self.renderer.split_view_count() >= 2 && self.renderer.rt_color_view.is_none() {
            // Split screen (renderer/split_views.rs): the whole 3D frame once per
            // view, each its own submission; one 2D overlay after the last.
            self.profiler.begin("scene_prepare");
            self.renderer.occlusion.poll(&self.renderer.device);
            // the culler's readback belongs to another view's camera
            self.renderer.occlusion.set_has_consumers(false);
            self.profiler.end("scene_prepare");
            let t = self.renderer_time() as f32;
            let dt = self.delta_time as f32;
            self.renderer.scene_cover_before_full_frame();
            self.renderer.split_frame_begin();
            for v in 0..self.renderer.split_view_count() {
                self.renderer.split_view_begin(v);
                self.profiler.begin("scene_prepare");
                self.renderer.prepare_scene_graph(&mut self.scene, false);
                self.profiler.end("scene_prepare");
                #[cfg(feature = "models3d")]
                if v == 0 {
                    self.renderer.flush_virtual_model_draws(&self.scene);
                }
                self.renderer.material_system_begin_frame(t, dt);
                self.profiler.begin("render_total");
                self.renderer
                    .end_frame_with_scene(&mut self.scene, &mut self.profiler);
                self.profiler.end("render_total");
            }
            self.renderer.split_frame_end();
            self.renderer.scene_cover_after_full_frame();
        } else {
            self.profiler.begin("scene_prepare");
            // Collect last frame's occlusion-grid readback (if it
            // completed) before culling against it.
            self.renderer.occlusion.poll(&self.renderer.device);
            // EN-057 — skip the occlusion reduce + readback entirely when no
            // rasterized node could consume a verdict (gi_only proxies never
            // draw; the shooter's 267 of them paid this every frame for
            // nothing). The Hi-Z pyramid itself stays: SSAO consumes it.
            self.renderer.occlusion.set_has_consumers(
                self.scene
                    .nodes
                    .iter()
                    .any(|(_, n)| n.visible && !n.gi_only),
            );
            self.renderer.prepare_scene_graph(&mut self.scene, true);
            self.profiler.end("scene_prepare");
            #[cfg(feature = "models3d")]
            self.renderer.flush_virtual_model_draws(&self.scene);

            // Sync material-system PerFrame + PerView UBOs with the
            // current clock + camera before dispatching any queued
            // material draws. Without this, group 1 (view/proj/camera/
            // lights/shadow) is zero and shaders that read e.g.
            // `view.view_proj` produce offscreen geometry.
            let t = self.renderer_time() as f32;
            let dt = self.delta_time as f32;
            self.renderer.material_system_begin_frame(t, dt);

            self.renderer.scene_cover_before_full_frame();
            self.profiler.begin("render_total");
            self.renderer
                .end_frame_with_scene(&mut self.scene, &mut self.profiler);
            self.profiler.end("render_total");
            self.renderer.scene_cover_after_full_frame();
        }

        crate::upload_gate::frame_submitted();
        self.renderer.cull_frame_stats_end_frame();
        self.profiler.frame_end(&self.renderer.device);
        crate::app_services::device_info::pass_stats_mark(|| {
            let rows = self.profiler.snapshot().into_iter();
            rows.map(|(label, _, gpu_us)| (label, gpu_us.map(|us| us / 1000.0)))
                .collect()
        });
        // what a screen reader sees: the UIs drawn this frame, once
        self.ax.end_frame(&self.uis, &crate::accessibility::MAILBOX);
        self.input.end_frame();
        // after the frame was drawn: the glyph atlas grows if this frame filled it
        self.text.end_frame();

        // Vsync (PresentMode::Fifo, the wgpu default) already caps frame rate.
        // Only apply CPU sleep-based cap when vsync is not active.
        // On WASM, frame pacing is handled by requestAnimationFrame.
        #[cfg(not(target_arch = "wasm32"))]
        if self.target_fps > 0.0 && !self.renderer.vsync_active() {
            let target_frame_time = 1.0 / self.target_fps;
            let elapsed = self.last_frame_time.elapsed().as_secs_f64();
            if elapsed < target_frame_time {
                let sleep_time = target_frame_time - elapsed;
                std::thread::sleep(std::time::Duration::from_secs_f64(sleep_time));
            }
        }
        // Opt-in pacing under vsync: frames end 1/pace_fps apart on a clock of their own (every second vsync at
        // 120 Hz for 60, every fourth for 30). The interval is counted from when the frame before was due, not from
        // `last_frame_time`: that is taken in begin_frame, so whatever a game does between two frames (its update,
        // 5 ms on an A12Z) came on top of the pace, and a 30 fps pace gave 36.7 ms frames that fell on the third and
        // fourth vsync in turn. A frame that ends late is not made up for: the next interval starts where it ended.
        #[cfg(not(target_arch = "wasm32"))]
        if self.pace_fps > 0.0 && self.renderer.vsync_active() {
            let period = std::time::Duration::from_secs_f64(1.0 / self.pace_fps);
            let now = Instant::now();
            let due = self.pace_due.map_or(now, |d| d + period);
            if now < due {
                std::thread::sleep(due - now);
                self.pace_due = Some(due);
            } else {
                self.pace_due = Some(now);
            }
        } else {
            self.pace_due = None;
        }
    }

    /// `Renderer::fabrics_ready`, garments that are loaded and not drawn yet among them.
    pub fn fabrics_ready(&mut self) -> bool {
        self.look_at_loaded_models();
        self.renderer.fabrics_ready()
    }

    /// `Renderer::strand_light_ready`, hair that is loaded and not drawn yet among it.
    pub fn strand_light_ready(&mut self) -> bool {
        self.look_at_loaded_models();
        self.renderer.strand_light_ready()
    }

    /// Cloth and hair among the loaded models: their shaders compile ahead of their first draw.
    fn look_at_loaded_models(&mut self) {
        #[cfg(feature = "models3d")]
        self.renderer.look_at_loaded_models(&self.models.models);
    }

    pub fn get_fps(&self) -> f64 {
        self.current_fps
    }
    pub fn get_time(&self) -> f64 {
        self.start_time.elapsed().as_secs_f64()
    }
    fn renderer_time(&self) -> f64 {
        self.quality_fixed_timestep
            .map(|_| self.quality_time)
            .unwrap_or_else(|| self.start_time.elapsed().as_secs_f64())
    }
    /// Select or clear the deterministic clock used by quality capture and
    /// tests. Selecting a clock begins a fresh epoch at time zero so matched
    /// renderer configurations can replay identical animation phases.
    pub fn set_quality_fixed_timestep(&mut self, timestep: Option<f64>) {
        self.quality_fixed_timestep = timestep
            .filter(|value| value.is_finite() && *value > 0.0)
            .map(|value| value.min(Self::MAX_DELTA_TIME));
        self.quality_time = 0.0;
        self.renderer.draw_frame = u32::MAX;
        self.delta_time = 0.0;
        self.last_frame_time = Instant::now();
    }
    pub fn quality_fixed_timestep(&self) -> Option<f64> {
        self.quality_fixed_timestep
    }
    pub fn screen_width(&self) -> f64 {
        self.renderer.width() as f64
    }
    pub fn screen_height(&self) -> f64 {
        self.renderer.height() as f64
    }
}

#[cfg(test)]
mod tests {
    use super::parse_quality_fixed_timestep;

    #[test]
    fn quality_fixed_timestep_parser_accepts_only_positive_finite_values() {
        assert_eq!(
            parse_quality_fixed_timestep(Some("0.016666666667")),
            Some(0.016666666667)
        );
        assert_eq!(parse_quality_fixed_timestep(Some("1")), Some(0.25));
        for invalid in [
            None,
            Some(""),
            Some("0"),
            Some("-0.1"),
            Some("NaN"),
            Some("inf"),
        ] {
            assert_eq!(parse_quality_fixed_timestep(invalid), None);
        }
    }
}

/// What the quality governor changes: the renderer's knobs and the engine's frame pacing.
struct GovernedEngine<'a> {
    renderer: &'a mut crate::renderer::Renderer,
    pace_fps: &'a mut f64,
}

impl crate::quality_governor::GovernorSink for GovernedEngine<'_> {
    fn set_render_scale(&mut self, scale: f32) {
        self.renderer.set_render_scale(scale);
    }
    fn set_output_scale(&mut self, scale: f32) {
        self.renderer.set_output_scale(scale);
    }
    fn set_bloom_enabled(&mut self, on: bool) {
        self.renderer.set_bloom_enabled(on);
    }
    fn set_shadows_enabled(&mut self, on: bool) {
        self.renderer.set_shadows_enabled(on);
    }
    fn set_virtual_geometry_error_pixels(&mut self, pixels: f32) {
        #[cfg(feature = "models3d")]
        self.renderer.set_virtual_model_error_pixels(pixels);
        #[cfg(not(feature = "models3d"))]
        let _ = pixels;
    }
    fn set_frame_pacing(&mut self, hz: f32) {
        *self.pace_fps = hz as f64;
    }
    fn virtual_geometry_active(&self) -> bool {
        #[cfg(feature = "models3d")]
        return self.renderer.virtual_models_enabled();
        #[cfg(not(feature = "models3d"))]
        false
    }
}
