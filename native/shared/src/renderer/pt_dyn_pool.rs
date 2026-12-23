//! Opt-in (`set_ray_scene_skin_pool`): the skinned meshes' windows of the
//! ray-scene megabuffers kept from frame to frame.
//!
//! Without it the dynamic windows are laid out afresh, in draw order, every
//! frame the set of skinned draws changes: a crowd walking into and out of
//! view re-uploads every skinned mesh (hundreds of MB) and gives every slot
//! after the first changed one a new BLAS. On a street of a few dozen people
//! that happened several times a second, and the memory freed by it (CPU
//! staging vectors, upload buffers, acceleration structures) was not given
//! back as fast as it was let go: the process grew by gigabytes a minute.
//!
//! With the pool a window belongs to a mesh (model cache handle, mesh index)
//! and is used by any one draw of that mesh in a frame; a draw takes the free
//! window of its mesh that was last drawn nearest to it, so a person keeps
//! their window, and their BLAS stays a refit of their own pose. A mesh drawn
//! more often than before gets a new window at the end, written once. Windows
//! not drawn stay until the buffers have to grow; then the pool is laid out
//! again from the windows of that frame only, so it never holds more than
//! about twice the most skinned geometry drawn at once.
//!
//! A window not drawn for `set_ray_scene_skin_pool_idle_frames` frames (300
//! by default) lets its BLAS go; its vertices stay in the megabuffers and it
//! keeps its place. When its mesh is drawn in it again the BLAS is built
//! afresh (`need_new` in pt_dynamic_skin.rs, which also skins it again rather
//! than keeping it, pt_dyn_still.rs), as for a window someone else moved into.
//! A figure with a ray proxy holds the proxy's BLAS, so the saving is smaller
//! there.

use super::figure_geometry::{RayCopy, RayGeometry};
use super::pt_dynamic_skin::PtDynBlas;
use super::*;
use crate::gpu;

pub(super) const NO_POOL: usize = usize::MAX;

/// A draw that moved further than this (metres, squared) from where its
/// window was last drawn is taken to be someone else: its BLAS is rebuilt,
/// not refitted.
const OCCUPANT_MOVED_SQ: f32 = 1.0;

/// Frames a window may go undrawn before its BLAS is let go.
const DEFAULT_IDLE_BLAS_FRAMES: u64 = 300;

pub(super) struct PoolWin {
    handle: u64,
    mesh: usize,
    ptr: usize,
    pub(super) v_base: u32,
    v_count: u32,
    pub(super) i_base: u32,
    i_count: u32,
    used: u64,
    at: [f32; 3],
    pub(super) blas: Option<PtDynBlas>,
    /// Its BLAS was let go for being idle (`blas_idle`): the next one is built for that
    /// (`ray_build_log.rs`).
    pub(super) dropped: bool,
}

pub(super) struct PtDynPool {
    pub(super) on: bool,
    /// The megabuffers hold these windows (false after anything else wrote them).
    pub(super) valid: bool,
    pub(super) wins: Vec<PoolWin>,
    by_key: HashMap<(u64, usize, usize), Vec<usize>>,
    v_end: u32,
    i_end: u32,
    frame: u64,
    /// Bumped when the windows are laid out again or cleared: what they hold was written anew
    /// (`pt_dyn_still.rs` keeps a window only within one layout).
    pub(super) layouts: u64,
    /// Undrawn frames after which a window's BLAS is dropped; 0 = never.
    idle_blas_frames: u64,
}

impl Default for PtDynPool {
    fn default() -> Self {
        PtDynPool {
            on: false,
            valid: false,
            wins: Vec::new(),
            by_key: HashMap::new(),
            v_end: 0,
            i_end: 0,
            frame: 0,
            layouts: 0,
            idle_blas_frames: DEFAULT_IDLE_BLAS_FRAMES,
        }
    }
}

/// A window last drawn on frame `used` has been idle long enough, on frame
/// `frame`, to let its BLAS go (`limit` 0 = never).
fn blas_idle(used: u64, frame: u64, limit: u64) -> bool {
    limit != 0 && frame.wrapping_sub(used) > limit
}

impl PtDynPool {
    /// Whether the pool's window of model `handle` holds a BLAS; None without a window. (Tests.)
    #[cfg(test)]
    pub(super) fn holds_blas(&self, handle: u64) -> Option<bool> {
        self.wins
            .iter()
            .find(|win| win.handle == handle)
            .map(|win| win.blas.is_some())
    }

    /// The pool as a line, for a failed test's message.
    #[cfg(test)]
    pub(super) fn describe(&self) -> String {
        let wins: Vec<String> = self
            .wins
            .iter()
            .map(|w| {
                let blas = if w.blas.is_some() { "blas" } else { "none" };
                format!("{:#x}/{} used {} {blas}", w.handle, w.mesh, w.used)
            })
            .collect();
        format!(
            "on {} valid {} frame {} layouts {} ends {}/{} wins [{}]",
            self.on,
            self.valid,
            self.frame,
            self.layouts,
            self.v_end,
            self.i_end,
            wins.join(", ")
        )
    }

    pub(super) fn clear(&mut self) {
        self.valid = false;
        self.wins.clear();
        self.by_key.clear();
        self.v_end = 0;
        self.i_end = 0;
        self.layouts = self.layouts.wrapping_add(1);
    }
}

/// Where a draw is: the centre of its bounds when it has them, else the
/// model matrix's translation.
fn draw_at(d: &PtDynamicDraw) -> [f32; 3] {
    if d.wmin[0] <= d.wmax[0] {
        [
            (d.wmin[0] + d.wmax[0]) * 0.5,
            (d.wmin[1] + d.wmax[1]) * 0.5,
            (d.wmin[2] + d.wmax[2]) * 0.5,
        ]
    } else {
        [d.model[3][0], d.model[3][1], d.model[3][2]]
    }
}

fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let (x, y, z) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    x * x + y * y + z * z
}

impl Renderer {
    /// Turn the pool on or off (off by default). Either way the megabuffers'
    /// dynamic contents are written afresh on the next frame.
    pub fn set_ray_scene_skin_pool(&mut self, on: bool) {
        if self.pt_dyn_pool.on != on {
            self.pt_dyn_pool.on = on;
            self.pt_dyn_pool.clear();
            self.pt_dyn_uploaded_layout = Vec::new();
            self.pt_dyn_blas.clear();
        }
    }

    /// How many frames a pool window may go undrawn before its BLAS is let
    /// go (300 by default; 0 keeps every window's BLAS for as long as the
    /// window lives, as before). A window drawn again after that builds a
    /// new BLAS that frame. Kept until set again.
    pub fn set_ray_scene_skin_pool_idle_frames(&mut self, frames: u32) {
        self.pt_dyn_pool.idle_blas_frames = u64::from(frames);
    }

    /// The pool's window for each of this frame's skinned draws, and whether
    /// its BLAS must be rebuilt (someone else is in it now); `None` for a draw
    /// left out of the ray scene. Writes new windows to the megabuffers.
    /// Returns `None` (the caller lays the windows out the old way) when a
    /// draw needs the secondary-UV stream, which the pool does not keep. Only a
    /// layered material's textures read it (`layered_pbr_pt::append_record`):
    /// a mesh that has the stream for its raster alone, as cloth with a
    /// fabric does, keeps its window.
    pub(super) fn pool_assign(
        &mut self,
        draws: &[PtDynamicDraw],
    ) -> Option<Vec<Option<(usize, bool)>>> {
        let uv1 = self.pt_texture_arrays_enabled
            && draws.iter().any(|d| {
                matches!(self.model_gpu_cache.get(&d.cache_handle),
                Some(Some(m)) if m.get(d.mesh_idx).is_some_and(|m| {
                    m.cpu_secondary_uvs.is_some() && m.layered_pbr.is_active()
                }))
            });
        if uv1 {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("bloom: a layered skinned mesh with a second UV set: the ray-scene skin pool is not used while one is drawn");
            }
            self.pt_dyn_pool.clear();
            return None;
        }
        let pool = &mut self.pt_dyn_pool;
        pool.frame = pool.frame.wrapping_add(1);
        let frame = pool.frame;
        let mut out: Vec<Option<(usize, bool)>> = vec![None; draws.len()];
        // (draw, key, vertex count, index count, where)
        let mut pending: Vec<(usize, (u64, usize, usize), u32, u32, [f32; 3])> = Vec::new();
        for (k, d) in draws.iter().enumerate() {
            let Some(Some(meshes)) = self.model_gpu_cache.get(&d.cache_handle) else {
                continue;
            };
            let Some(mesh) = meshes.get(d.mesh_idx) else {
                continue;
            };
            let Some(source) = mesh.ray_geometry() else {
                continue;
            };
            let (vertices, indices) = (source.vertex_count(), source.index_count());
            let key = (d.cache_handle, d.mesh_idx, source.identity());
            let at = draw_at(d);
            let mut best = NO_POOL;
            let mut best_d = f32::MAX;
            if pool.valid {
                if let Some(list) = pool.by_key.get(&key) {
                    for &w in list {
                        let win = &pool.wins[w];
                        if win.used != frame
                            && win.v_count as usize == vertices
                            && win.i_count as usize == indices
                        {
                            let dd = dist_sq(win.at, at);
                            if dd < best_d {
                                best_d = dd;
                                best = w;
                            }
                        }
                    }
                }
            }
            if best != NO_POOL {
                let win = &mut pool.wins[best];
                win.used = frame;
                win.at = at;
                out[k] = Some((best, best_d > OCCUPANT_MOVED_SQ));
            } else {
                pending.push((k, key, vertices as u32, indices as u32, at));
            }
        }
        // Windows not drawn for a while give their BLAS back; the windows
        // drawn this frame were all just marked used.
        let limit = pool.idle_blas_frames;
        for win in pool.wins.iter_mut() {
            if win.blas.is_some() && blas_idle(win.used, frame, limit) {
                win.blas = None;
                win.dropped = true;
            }
        }
        if pending.is_empty() {
            return Some(out);
        }
        let budget = self.pt_geometry_budget(false);
        let need_v: u64 = pending.iter().map(|p| u64::from(p.2)).sum();
        let need_i: u64 = pending.iter().map(|p| u64::from(p.3)).sum();
        let cap_v = self
            .pt_geo_vertex_buffer
            .as_ref()
            .map_or(0, |b| b.size() / 96);
        let cap_i = self
            .pt_geo_index_buffer
            .as_ref()
            .map_or(0, |b| b.size() / 4);
        let pool = &mut self.pt_dyn_pool;
        let fits = pool.valid
            && u64::from(pool.v_end) + need_v <= cap_v
            && u64::from(pool.i_end) + need_i <= cap_i;
        if fits {
            let start = pool.wins.len();
            for (k, key, vc, ic, at) in pending {
                if !budget.admits(pool.v_end, pool.i_end, vc as usize, ic as usize) {
                    continue;
                }
                let w = pool.wins.len();
                pool.wins.push(PoolWin {
                    handle: key.0,
                    mesh: key.1,
                    ptr: key.2,
                    v_base: pool.v_end,
                    v_count: vc,
                    i_base: pool.i_end,
                    i_count: ic,
                    used: frame,
                    at,
                    blas: None,
                    dropped: false,
                });
                pool.by_key.entry(key).or_default().push(w);
                pool.v_end += vc;
                pool.i_end += ic;
                out[k] = Some((w, true));
            }
            self.pool_write(start);
            return Some(out);
        }
        // Lay the pool out again: this frame's windows (kept with their
        // BLAS) and the new ones, from the start, in buffers with room.
        let old = std::mem::take(&mut pool.wins);
        pool.by_key.clear();
        let mut remap = vec![NO_POOL; old.len()];
        let mut wins: Vec<PoolWin> = Vec::with_capacity(old.len() + pending.len());
        let (mut v_end, mut i_end) = (0u32, 0u32);
        for (o, win) in old.into_iter().enumerate() {
            if win.used != frame
                || !budget.admits(v_end, i_end, win.v_count as usize, win.i_count as usize)
            {
                continue;
            }
            remap[o] = wins.len();
            let (vc, ic) = (win.v_count, win.i_count);
            wins.push(PoolWin {
                v_base: v_end,
                i_base: i_end,
                ..win
            });
            v_end += vc;
            i_end += ic;
        }
        for slot in out.iter_mut() {
            if let Some((w, fresh)) = *slot {
                *slot = if remap[w] == NO_POOL {
                    None
                } else {
                    Some((remap[w], fresh))
                };
            }
        }
        let mut left_out = 0;
        for (k, key, vc, ic, at) in pending {
            if !budget.admits(v_end, i_end, vc as usize, ic as usize) {
                left_out += 1;
                continue;
            }
            out[k] = Some((wins.len(), true));
            wins.push(PoolWin {
                handle: key.0,
                mesh: key.1,
                ptr: key.2,
                v_base: v_end,
                v_count: vc,
                i_base: i_end,
                i_count: ic,
                used: frame,
                at,
                blas: None,
                dropped: false,
            });
            v_end += vc;
            i_end += ic;
        }
        pt_geometry::report_pt_geometry_overflow(left_out, &budget);
        for (w, win) in wins.iter().enumerate() {
            pool.by_key
                .entry((win.handle, win.mesh, win.ptr))
                .or_default()
                .push(w);
        }
        pool.wins = wins;
        pool.v_end = v_end;
        pool.i_end = i_end;
        pool.layouts = pool.layouts.wrapping_add(1);
        // Room for half as much again, to the next power of two (and the
        // device's limit): growing is rare and lays the pool out again.
        let want_v = (u64::from(v_end) * 96 * 3 / 2).max(16);
        let want_i = (u64::from(i_end) * 4 * 3 / 2).max(16);
        let maximum = budget.buffer_bytes;
        let alloc = |want: u64, need: u64| {
            want.checked_next_power_of_two()
                .unwrap_or(want)
                .min(maximum)
                .max(need)
        };
        let usage = if self.hw_rt_enabled {
            gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_DST | gpu::BufferUsages::BLAS_INPUT
        } else {
            gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_DST
        };
        // Tests read the ray scene's vertices back (pt_morph_tests.rs).
        #[cfg(test)]
        let usage = usage | gpu::BufferUsages::COPY_SRC;
        let need_vb = (u64::from(v_end) * 96).max(16);
        let need_ib = (u64::from(i_end) * 4).max(16);
        let mut recreated = false;
        if self
            .pt_geo_vertex_buffer
            .as_ref()
            .is_none_or(|b| b.size() < need_vb || b.size() > maximum)
        {
            self.pt_geo_vertex_buffer = Some(self.device.create_buffer(&gpu::BufferDescriptor {
                label: Some("pt_geo_vertices"),
                size: alloc(want_v, need_vb),
                usage,
                mapped_at_creation: false,
            }));
            recreated = true;
        }
        if self
            .pt_geo_index_buffer
            .as_ref()
            .is_none_or(|b| b.size() < need_ib || b.size() > maximum)
        {
            self.pt_geo_index_buffer = Some(self.device.create_buffer(&gpu::BufferDescriptor {
                label: Some("pt_geo_indices"),
                size: alloc(want_i, need_ib),
                usage,
                mapped_at_creation: false,
            }));
            recreated = true;
        }
        if recreated {
            self.pt_bg = [None, None];
        }
        self.pt_dyn_pool.valid = true;
        self.pool_write(0);
        Some(out)
    }

    /// Write the bind-pose vertices and the indices of every window from `start` on to the
    /// megabuffers.
    fn pool_write(&self, start: usize) {
        let (Some(vb), Some(ib)) = (&self.pt_geo_vertex_buffer, &self.pt_geo_index_buffer) else {
            return;
        };
        let mut copies = Vec::new();
        for win in &self.pt_dyn_pool.wins[start..] {
            let Some(source) = (self.model_gpu_cache.get(&win.handle))
                .and_then(Option::as_ref)
                .and_then(|meshes| meshes.get(win.mesh))
                .and_then(GpuMesh::ray_geometry)
                .filter(|source| {
                    source.vertex_count() == win.v_count as usize
                        && source.index_count() == win.i_count as usize
                })
            else {
                continue;
            };
            match source {
                RayGeometry::Kept(vertices, indices) => {
                    let (v_at, i_at) = (u64::from(win.v_base) * 96, u64::from(win.i_base) * 4);
                    self.queue
                        .write_buffer(vb, v_at, bytemuck::cast_slice(vertices));
                    self.queue
                        .write_buffer(ib, i_at, bytemuck::cast_slice(indices));
                }
                RayGeometry::OnGpu(geometry) => copies.push(RayCopy {
                    geometry: geometry.clone(),
                    v_base: win.v_base,
                    i_base: win.i_base,
                }),
            }
        }
        self.copy_ray_windows(&copies);
    }
}

#[cfg(test)]
mod tests {
    use super::blas_idle;

    #[test]
    fn a_window_keeps_its_blas_up_to_the_limit() {
        assert!(!blas_idle(1000, 1000, 300));
        assert!(!blas_idle(1000, 1300, 300));
        assert!(blas_idle(1000, 1301, 300));
    }

    #[test]
    fn limit_zero_never_drops() {
        assert!(!blas_idle(0, u64::MAX, 0));
    }

    #[test]
    fn the_frame_counter_may_wrap() {
        assert!(!blas_idle(u64::MAX - 10, 5, 300));
        assert!(blas_idle(u64::MAX - 400, 5, 300));
    }
}
