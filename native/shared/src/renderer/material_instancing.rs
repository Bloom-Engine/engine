//! EN-001 instance-buffer creation/destruction, including the
//! spatial tiling that lets the dispatcher frustum-cull instanced
//! draws per tile. Split from material_system.rs (2000-line file
//! policy).

use super::material_system::MaterialSystem;
use crate::gpu;

pub(crate) mod file;
pub(crate) mod range;
pub use range::InstanceRange;

/// Reference to an instance buffer for an instanced draw command.
/// `buffer_handle` is 1-based into `MaterialSystem::instance_buffers`;
/// `count` is the number of GPU instances to emit. Created via
/// `MaterialSystem::create_instance_buffer`, consumed by
/// `submit_draw_instanced`.
#[derive(Copy, Clone, Debug)]
pub struct InstanceDrawInfo {
    pub buffer_handle: u32,
    pub count: u32,
    /// The share of every tile of a tiled buffer that is drawn, its
    /// leading instances (1: all of them). A quality tier's thinning of a
    /// scatter that was uploaded once: with a distance-thinned buffer the
    /// leading instances are spread evenly over the tile.
    pub keep: f32,
    /// #767: what the material adds to every instance's position (a ring that follows the
    /// camera), so the engine's culling tests where the instances are drawn. Zero: none.
    pub origin: [f32; 3],
    /// #767: with an origin, how far the vertex stage may move a vertex past the mesh's
    /// bounds (wind, jitter); `Some` lets the GPU cull the draw's instances one by one in the
    /// main view (`instance_cull.rs`).
    pub cull_margin: Option<f32>,
    /// Only the instances this far from the eye (`material_instancing/range.rs`). None: all.
    pub range: Option<InstanceRange>,
}

/// EN-001 — owned gpu::Buffer + element count for an instance buffer.
/// Lives in the `MaterialSystem::instance_buffers` registry, indexed
/// by 1-based handle (0 = invalid).
pub struct InstanceBuffer {
    pub buffer: gpu::Buffer,
    pub count: u32,
    /// Spatial tiles over the instances (built at creation by
    /// reordering instances into an XZ grid). Empty = untiled (small
    /// buffers). Opaque/cutout instanced draws use these to
    /// frustum-cull whole tiles per view — a 20k-instance grass field
    /// stops rasterizing the half behind the camera. Translucent draws
    /// ignore tiles (their submission order is author-controlled).
    pub tiles: Vec<InstanceTile>,
    /// All of an untiled buffer as one tile, for a draw's distance range. None: tiled, or the
    /// contents are rewritten.
    pub extent: Option<InstanceTile>,
    /// EN-060: distance thinning, see `material_instancing.rs`. None = off.
    pub lod: Option<InstanceLod>,
    /// Goes up when the contents are rewritten.
    pub version: u32,
}

/// One spatial tile of an instance buffer: a contiguous instance range
/// plus the AABB of the member instances' POSITIONS and their max
/// scale. At cull time the position AABB is inflated by
/// `max_scale × (the drawn mesh's farthest corner from its pivot)` —
/// conservative for any rotation, exact enough at tile granularity.
#[derive(Copy, Clone)]
pub struct InstanceTile {
    pub first: u32,
    pub count: u32,
    pub pmin: [f32; 3],
    pub pmax: [f32; 3],
    pub max_scale: f32,
    /// EN-060: the thinning level this tile never goes below (0 = no floor).
    pub lod_floor: f32,
}

/// EN-060: distance thinning of a static instance buffer.
///
/// Every instance carries a `rank` in (0, 1) in `instance_extra.x`
/// (location 11), spread evenly inside its tile. A thinning `level`
/// falls with eye distance: `1 + band` up to `start`, a straight line
/// down to `min_fraction` at `end`, constant beyond. An instance is
/// whole while the level is above `rank + band`, and gone once the
/// level is at or below its rank. Two halves make that invisible:
///
/// * The MATERIAL's vertex stage decides per instance, shrinking an
///   instance away as the level comes down through its band (helpers
///   in `common/instance_lod.wgsl`). That is continuous in the camera
///   position, so nothing pops.
/// * The ENGINE only skips work: inside a tile the instances are stored
///   in rank order, so a tile whose NEAREST point is at distance `d`
///   draws its first `ceil(count * level(d))` instances. Every instance
///   it leaves out is one the shader has already shrunk to nothing.
///
/// `min_density` (instances per square metre of ground, 0 = no limit)
/// keeps thinning away from where the scatter is already sparse and
/// every instance can be told apart: a tile is never thinned below that
/// density, and a tile at or under it is never thinned at all. Each
/// tile's resulting floor on the level goes to its instances in
/// `instance_extra.y`.
///
/// A shader that ignores the rank still draws correctly but thins in
/// tile-sized steps, so only opt in with a material that uses it.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct InstanceLod {
    pub start: f32,
    pub end: f32,
    pub min_fraction: f32,
    pub band: f32,
    pub min_density: f32,
}

impl InstanceLod {
    /// None when the parameters describe "no thinning".
    pub fn new(
        start: f32,
        end: f32,
        min_fraction: f32,
        band: f32,
        min_density: f32,
    ) -> Option<Self> {
        let ok = start.is_finite() && end.is_finite() && min_fraction.is_finite();
        if !ok || min_fraction >= 1.0 {
            return None;
        }
        let start = start.max(0.0);
        Some(Self {
            start,
            end: end.max(start + 1e-3),
            min_fraction: min_fraction.max(0.0),
            band: if band.is_finite() {
                band.clamp(1e-4, 1.0)
            } else {
                1e-4
            },
            min_density: if min_density.is_finite() {
                min_density.max(0.0)
            } else {
                0.0
            },
        })
    }

    /// The thinning level at eye distance `d` in a tile whose floor is
    /// `floor`. The WGSL twin is `instance_lod_level`; the two must stay
    /// the same function.
    pub fn level(&self, d: f32, floor: f32) -> f32 {
        let t = ((d - self.start) / (self.end - self.start)).clamp(0.0, 1.0);
        let top = 1.0 + self.band;
        (top + (self.min_fraction - top) * t).max(floor)
    }

    /// The floor of a tile of `count` instances over `area` square metres:
    /// the level at which `min_density` of them per square metre are still
    /// whole. `1 + band` (never thinned) when the tile is that sparse already.
    pub fn tile_floor(&self, count: u32, area: f32) -> f32 {
        if self.min_density <= 0.0 || count == 0 {
            return 0.0;
        }
        (self.min_density * area / count as f32).clamp(0.0, 1.0) + self.band
    }

    /// How many leading instances of a `count`-instance tile can still be
    /// visible when the tile's nearest point is `d` from the eye. Instance
    /// `k` has rank `(k + 0.5) / count` and is gone once `rank >= level`.
    pub fn prefix(&self, count: u32, d: f32, floor: f32) -> u32 {
        ((count as f32 * self.level(d, floor).min(1.0)).ceil() as u32).min(count)
    }
}

/// Distance from `eye` to the nearest point of an axis-aligned box. A box without a point (every
/// position in it is NaN on an axis) is out of any reach.
fn distance_to_aabb(eye: [f32; 3], bmin: [f32; 3], bmax: [f32; 3]) -> f32 {
    let mut d2 = 0.0f32;
    for a in 0..3 {
        // (not `clamp`, which panics for such a box)
        let c = eye[a].max(bmin[a]).min(bmax[a]);
        d2 += (eye[a] - c) * (eye[a] - c);
    }
    d2.sqrt()
}

/// Deterministic scramble of an instance's authored index: the order
/// inside a thinned tile, so a prefix of the tile is spread over it
/// whatever order the game scattered in.
fn lod_shuffle_key(i: usize) -> u32 {
    let mut x = (i as u32).wrapping_add(0x9E37_79B9);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^ (x >> 16)
}

/// A tile (from 0) of the instances `members` of `raw`: the box of their positions and their
/// largest scale.
fn tile_of(raw: &[f32], members: &[usize]) -> InstanceTile {
    let mut tile = InstanceTile {
        first: 0,
        count: members.len() as u32,
        pmin: [f32::MAX; 3],
        pmax: [f32::MIN; 3],
        max_scale: 0.0,
        lod_floor: 0.0,
    };
    for &i in members {
        let inst = &raw[i * 9..i * 9 + 9];
        tile.pmin = std::array::from_fn(|a| tile.pmin[a].min(inst[a]));
        tile.pmax = std::array::from_fn(|a| tile.pmax[a].max(inst[a]));
        if inst[4].abs() > tile.max_scale {
            tile.max_scale = inst[4].abs();
        }
    }
    tile
}

/// An instance buffer's contents as they are uploaded, made without the
/// device (a worker thread can make them): see
/// [`MaterialSystem::create_instance_buffer_lod`].
pub struct PackedInstances {
    /// 12 floats an instance.
    pub data: Vec<f32>,
    pub count: u32,
    pub tiles: Vec<InstanceTile>,
    /// The whole set as one tile, when it has no tiles.
    pub extent: Option<InstanceTile>,
    pub lod: Option<InstanceLod>,
}

impl PackedInstances {
    pub fn bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<f32>()
    }
}

/// Order, tile and pack `instance_count` instances of 9 floats each
/// (`InstanceData3D`: pos.xyz, rot_y, scale, tint.rgba) into the 12 floats
/// the GPU reads, as [`MaterialSystem::create_instance_buffer_lod`] uploads
/// them.
///
/// `far_only` (with `lod`) keeps of every tile only the instances the
/// thinning leaves beyond its `end` distance, with the ranks they have in the
/// whole set, and no thinning of its own: the stand-in of a scatter for where
/// it is only ever seen from afar (the world streamer's far level). It shows
/// exactly what the whole buffer shows from beyond `end`.
pub fn pack_instances(
    raw: &[f32],
    instance_count: u32,
    lod: Option<InstanceLod>,
    far_only: bool,
) -> PackedInstances {
    let far_only = far_only && lod.is_some();
    let count = (instance_count as usize).min(raw.len() / 9);

    // Spatial tiling: reorder instances into an XZ grid so each tile
    // is a contiguous range the dispatcher can frustum-cull as a
    // unit. Reordering is invisible to opaque/cutout draws (depth
    // tested) and the per-instance attributes travel with the
    // instance, so @builtin(instance_index) consumers stay
    // consistent with their data. Small buffers stay untiled.
    const TILE_TARGET: usize = 128;
    const TILE_MIN_COUNT: usize = 512;
    let mut order: Vec<usize> = (0..count).collect();
    // The instances that are uploaded, in their order: all of `order`, or
    // with `far_only` the leading part of each cell.
    let mut kept_order: Vec<usize> = Vec::new();
    let mut tiles: Vec<InstanceTile> = Vec::new();
    // Per-instance (rank, tile floor) for `extra.xy`, by position in `order`.
    let mut ranks: Vec<[f32; 2]> = Vec::new();
    if count >= TILE_MIN_COUNT || (lod.is_some() && count > 0) {
        let mut xz_min = [f32::MAX; 2];
        let mut xz_max = [f32::MIN; 2];
        for i in 0..count {
            let p = &raw[i * 9..i * 9 + 3];
            if p[0] < xz_min[0] {
                xz_min[0] = p[0];
            }
            if p[0] > xz_max[0] {
                xz_max[0] = p[0];
            }
            if p[2] < xz_min[1] {
                xz_min[1] = p[2];
            }
            if p[2] > xz_max[1] {
                xz_max[1] = p[2];
            }
        }
        let grid = ((count as f32 / TILE_TARGET as f32).sqrt().ceil() as usize).max(1);
        let ext_x = (xz_max[0] - xz_min[0]).max(1e-3);
        let ext_z = (xz_max[1] - xz_min[1]).max(1e-3);
        let cell_of = |i: usize| -> usize {
            let p = &raw[i * 9..i * 9 + 3];
            let cx = (((p[0] - xz_min[0]) / ext_x * grid as f32) as usize).min(grid - 1);
            let cz = (((p[2] - xz_min[1]) / ext_z * grid as f32) as usize).min(grid - 1);
            cz * grid + cx
        };
        order.sort_by_key(|&i| cell_of(i));
        // Emit one tile per non-empty cell (contiguous after the sort).
        let mut start = 0usize;
        while start < count {
            let cell = cell_of(order[start]);
            let mut end = start + 1;
            while end < count && cell_of(order[end]) == cell {
                end += 1;
            }
            let bounds = tile_of(raw, &order[start..end]);
            let mut lod_floor = 0.0;
            let mut kept = end - start;
            if let Some(lod) = lod {
                order[start..end].sort_by_key(|&i| lod_shuffle_key(i));
                let n = (end - start) as f32;
                let cell_area = (ext_x / grid as f32) * (ext_z / grid as f32);
                lod_floor = lod.tile_floor((end - start) as u32, cell_area);
                if far_only {
                    // what the thinning leaves of this cell beyond `end`
                    kept = lod.prefix((end - start) as u32, f32::MAX, lod_floor) as usize;
                }
                ranks.extend((0..kept).map(|k| [(k as f32 + 0.5) / n, lod_floor]));
            }
            tiles.push(InstanceTile {
                first: kept_order.len() as u32,
                count: kept as u32,
                lod_floor,
                ..bounds
            });
            kept_order.extend_from_slice(&order[start..start + kept]);
            start = end;
        }
    }

    let mut extent = None;
    if tiles.is_empty() {
        extent = (count > 0).then(|| tile_of(raw, &order));
        kept_order = order;
    }
    let mut packed: Vec<f32> = Vec::with_capacity(kept_order.len() * 12);
    for (k, &i) in kept_order.iter().enumerate() {
        let off = i * 9;
        packed.extend_from_slice(&raw[off..off + 3]); // pos.xyz
        packed.push(raw[off + 3]); // rot_y
        packed.push(raw[off + 4]); // scale
        packed.extend_from_slice(&raw[off + 5..off + 9]); // tint.rgba
                                                          // extra.xyz: zero, or the EN-060 rank and tile floor in x, y.
        let [rank, floor] = ranks.get(k).copied().unwrap_or([0.0; 2]);
        packed.extend_from_slice(&[rank, floor, 0.0]);
    }
    PackedInstances {
        count: (packed.len() / 12) as u32,
        data: packed,
        tiles,
        extent,
        lod: if far_only { None } else { lod },
    }
}

impl InstanceTile {
    /// The box of the tile's instances of a mesh with these local bounds, whatever their rotation:
    /// the box of their positions, wider by the largest scale times the mesh's reach from its
    /// pivot (half its diagonal when it is centred there, up to all of it when it is not).
    pub(super) fn world_bounds(&self, lmin: [f32; 3], lmax: [f32; 3]) -> ([f32; 3], [f32; 3]) {
        let r = self.max_scale * super::instance_cull::reach(lmin, lmax);
        (self.pmin.map(|v| v - r), self.pmax.map(|v| v + r))
    }

    /// `world_bounds` where a draw puts them: moved by its origin, wider by its margin (#767).
    pub(super) fn placed_bounds(
        &self,
        lmin: [f32; 3],
        lmax: [f32; 3],
        info: Option<&InstanceDrawInfo>,
    ) -> ([f32; 3], [f32; 3]) {
        let (o, m) = info.map_or(([0.0; 3], 0.0), |i| {
            (i.origin, i.cull_margin.unwrap_or(0.0).max(0.0))
        });
        let (bmin, bmax) = self.world_bounds(lmin, lmax);
        (
            std::array::from_fn(|k| bmin[k] + o[k] - m),
            std::array::from_fn(|k| bmax[k] + o[k] + m),
        )
    }
}

impl MaterialSystem {
    /// Issue the draw(s) of one opaque/cutout command whose mesh and
    /// instance buffer are bound. Untiled: one draw of `instance_range`.
    /// Tiled: `commands` holds only the opaque + cutout buckets, so
    /// emitting the visible tile ranges is output-identical to the
    /// full-range draw. Tiles' position AABBs are inflated by
    /// max_scale × the mesh's reach from its pivot (rotation-safe).
    /// Adjacent visible tiles merge into one draw. With `lod_eye` and a
    /// buffer that opted in, a far tile draws only its leading instances
    /// (see [`InstanceLod`]). A draw with a distance range from `eye` draws the tiles that reach
    /// into it. Returns how many instances it drew.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_instance_tiles<'pass>(
        &'pass self,
        pass: &mut gpu::RenderPass<'pass>,
        mesh: &super::MeshDrawRef<'pass>,
        instance: Option<&InstanceDrawInfo>,
        instance_range: std::ops::Range<u32>,
        planes: Option<&[[f32; 4]; 6]>,
        (lod_eye, eye): (Option<[f32; 3]>, [f32; 3]),
        (lmin, lmax): ([f32; 3], [f32; 3]),
    ) -> u32 {
        let frustum = planes.map(|planes| (planes, (lmin, lmax)));
        if let Some(runs) = self.range_runs(instance, eye, frustum, lod_eye) {
            let drawn = runs.iter().map(|run| run.len() as u32).sum();
            for run in runs {
                pass.draw_indexed(mesh.index_range(), mesh.base_vertex, run);
            }
            return drawn;
        }
        let buffer = instance
            .filter(|_| planes.is_some() && lmin[0] <= lmax[0])
            .and_then(|inst| {
                self.instance_buffers
                    .get((inst.buffer_handle as usize).wrapping_sub(1))
                    .and_then(|s| s.as_ref())
            })
            .filter(|b| !b.tiles.is_empty());
        let (Some(buffer), Some(planes)) = (buffer, planes) else {
            let drawn = instance_range.len() as u32;
            pass.draw_indexed(mesh.index_range(), mesh.base_vertex, instance_range);
            return drawn;
        };
        let mut drawn = 0;
        let mut draw = |range: std::ops::Range<u32>| {
            drawn += range.len() as u32;
            pass.draw_indexed(mesh.index_range(), mesh.base_vertex, range);
        };
        let lod = buffer.lod.zip(lod_eye);
        let keep = instance.map_or(1.0, |inst| inst.keep);
        let kept = |count: u32| -> u32 {
            if keep >= 1.0 {
                count
            } else {
                ((count as f32 * keep).ceil() as u32).min(count)
            }
        };
        let mut run: Option<(u32, u32)> = None;
        // #767: the instances are drawn moved by the draw's origin; the eye moves the other way
        let origin = instance.map_or([0.0; 3], |inst| inst.origin);
        let lod = lod.map(|(lod, eye)| (lod, std::array::from_fn(|k| eye[k] - origin[k])));
        for tile in buffer.tiles.iter() {
            let (bmin, bmax) = tile.placed_bounds(lmin, lmax, instance);
            if crate::scene::aabb_outside_frustum(planes, bmin, bmax) {
                if let Some((s, e)) = run.take() {
                    draw(s..e);
                }
                continue;
            }
            // The distance is to the box of instance POSITIONS (the shader
            // measures to the instance position), which is never farther
            // than any instance in the tile.
            let end = tile.first
                + match lod {
                    Some((lod, eye)) => lod.prefix(
                        tile.count,
                        distance_to_aabb(eye, tile.pmin, tile.pmax),
                        tile.lod_floor,
                    ),
                    None => tile.count,
                }
                .min(kept(tile.count));
            run = match run {
                Some((s, e)) if e == tile.first => Some((s, end)),
                Some((s, e)) => {
                    draw(s..e);
                    Some((tile.first, end))
                }
                None => Some((tile.first, end)),
            };
        }
        if let Some((s, e)) = run {
            if e > s {
                draw(s..e);
            }
        }
        drawn
    }

    /// The instance ranges of a draw that keeps only a share of every tile
    /// (`InstanceDrawInfo::keep` below 1, on a tiled buffer) or has a distance
    /// range (the tiles that reach into it), for a pass that draws a buffer
    /// whole (the translucent bucket). `None`: draw `0..count`.
    pub(crate) fn kept_instance_ranges(
        &self,
        instance: Option<&InstanceDrawInfo>,
    ) -> Option<Vec<std::ops::Range<u32>>> {
        if let Some(runs) = self.range_runs(instance, self.view_eye, None, None) {
            return Some(runs);
        }
        let inst = instance.filter(|inst| inst.keep < 1.0)?;
        let buffer = self
            .instance_buffers
            .get((inst.buffer_handle as usize).wrapping_sub(1))
            .and_then(|s| s.as_ref())
            .filter(|b| !b.tiles.is_empty())?;
        Some(
            buffer
                .tiles
                .iter()
                .map(|tile| {
                    let n = ((tile.count as f32 * inst.keep).ceil() as u32).min(tile.count);
                    tile.first..tile.first + n
                })
                .filter(|range| range.end > range.start)
                .collect(),
        )
    }

    /// EN-001 — see [`Self::create_instance_buffer_lod`]; this is the
    /// plain form, without distance thinning.
    pub fn create_instance_buffer(
        &mut self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        raw: &[f32],
        instance_count: u32,
    ) -> u32 {
        self.create_instance_buffer_lod(device, queue, raw, instance_count, None)
    }

    /// EN-001 — create a persistent instance buffer from CPU-side
    /// floats. The data layout matches `InstanceData3D` (9 floats per
    /// instance: pos.xyz, rot_y, scale, tint.rgba); this method pads
    /// each instance to 12 floats at upload time so the GPU side gets
    /// the correct 48-byte stride. Returns a 1-based handle to use
    /// with `submit_draw_instanced`. Pair with `destroy_instance_buffer`
    /// when the buffer's no longer needed.
    ///
    /// EN-060 — with `lod`, the buffer is always tiled, each tile's
    /// instances are stored in a scrambled order and their rank goes
    /// into `extra.x`; see [`InstanceLod`]. Without it the upload is
    /// what it always was.
    pub fn create_instance_buffer_lod(
        &mut self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        raw: &[f32],
        instance_count: u32,
        lod: Option<InstanceLod>,
    ) -> u32 {
        let packed = pack_instances(raw, instance_count, lod, false);
        self.create_instance_buffer_packed(device, queue, packed)
    }

    /// Upload what [`pack_instances`] made. Returns the buffer's handle.
    pub fn create_instance_buffer_packed(
        &mut self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        instances: PackedInstances,
    ) -> u32 {
        let PackedInstances {
            data: packed,
            count,
            tiles,
            extent,
            lod,
        } = instances;
        let size = (packed.len() * std::mem::size_of::<f32>()) as u64;
        // Empty buffers can't be created (size 0 is invalid in wgpu).
        // Reserve at least one stride so the BG/binding remains valid.
        let buffer_size = size.max(48);
        let buffer = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("material_instance_buffer"),
            size: buffer_size,
            // (STORAGE: the GPU culling of #767 reads it, instance_cull.rs)
            usage: gpu::BufferUsages::VERTEX
                | gpu::BufferUsages::STORAGE
                | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !packed.is_empty() {
            queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&packed));
        }
        self.instance_buffers.push(Some(InstanceBuffer {
            buffer,
            count,
            tiles,
            extent,
            lod,
            version: 0,
        }));
        self.instance_buffers.len() as u32
    }

    /// EN-026 — a *dynamic* instance buffer: fixed capacity, rewritten every
    /// frame, never tiled.
    ///
    /// The static path above reorders instances into XZ tiles so the
    /// dispatcher can frustum-cull them, which is right for a 20k-blade grass
    /// field that never moves and wrong for particles, which move every frame
    /// and would have to be re-tiled (a sort) each time. Here the caller
    /// simply writes the live prefix of the buffer and draws that many
    /// instances.
    pub fn create_dynamic_instance_buffer(&mut self, device: &gpu::Device, capacity: u32) -> u32 {
        let size = (capacity.max(1) as u64) * 48;
        let buffer = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("dynamic_instance_buffer"),
            size,
            // (STORAGE: the GPU culling of #767 reads it, instance_cull.rs)
            usage: gpu::BufferUsages::VERTEX
                | gpu::BufferUsages::STORAGE
                | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.instance_buffers.push(Some(InstanceBuffer {
            buffer,
            count: capacity,
            tiles: Vec::new(),
            extent: None,
            lod: None,
            version: 0,
        }));
        self.instance_buffers.len() as u32
    }

    /// EN-026 — overwrite the first `count` instances of a dynamic buffer.
    /// `packed` is already at the 12-float GPU stride (pos.xyz, rot_y, scale,
    /// tint.rgba, extra.xyz), so this is a straight memcpy into GPU memory
    /// with no per-instance work on the CPU.
    pub fn update_instance_buffer(
        &mut self,
        queue: &gpu::Queue,
        handle: u32,
        packed: &[f32],
        count: u32,
    ) {
        if handle == 0 || count == 0 {
            return;
        }
        let idx = handle as usize - 1;
        let Some(Some(ib)) = self.instance_buffers.get_mut(idx) else {
            return;
        };
        let n = (count as usize).min(packed.len() / 12);
        if n == 0 {
            return;
        }
        queue.write_buffer(&ib.buffer, 0, bytemuck::cast_slice(&packed[..n * 12]));
        ib.extent = None;
        ib.version = ib.version.wrapping_add(1);
    }

    /// EN-001 — drop an instance buffer slot. The slot is left as
    /// `None` so previously-issued handles never alias a future
    /// allocation. No-op for `handle == 0` or out-of-range handles.
    pub fn destroy_instance_buffer(&mut self, handle: u32) {
        if handle == 0 {
            return;
        }
        let idx = handle as usize - 1;
        if idx < self.instance_buffers.len() {
            self.instance_buffers[idx] = None;
        }
        self.instance_cull.forget(handle);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 9 floats an instance, scattered over a 60 m square by a fixed rule.
    fn scatter(count: usize) -> Vec<f32> {
        (0..count)
            .flat_map(|i| {
                let k = lod_shuffle_key(i);
                let x = (k % 6000) as f32 * 0.01;
                let z = ((k >> 12) % 6000) as f32 * 0.01;
                [x, 0.0, z, 0.0, 1.0, 1.0, 1.0, 1.0, i as f32]
            })
            .collect()
    }

    #[test]
    fn a_far_only_pack_is_what_the_whole_one_shows_beyond_end() {
        let raw = scatter(3000);
        let lod = InstanceLod::new(20.0, 60.0, 0.1, 0.15, 0.0).unwrap();
        let whole = pack_instances(&raw, 3000, Some(lod), false);
        let far = pack_instances(&raw, 3000, Some(lod), true);
        assert_eq!(whole.count, 3000);
        assert!(
            far.lod.is_none(),
            "the stand-in does no thinning of its own"
        );
        // every tile keeps the prefix the whole buffer draws from beyond `end`
        let expected: u32 = whole
            .tiles
            .iter()
            .map(|tile| lod.prefix(tile.count, f32::MAX, tile.lod_floor))
            .sum();
        assert_eq!(far.count, expected);
        assert!(
            far.count >= 300 && far.count < 400,
            "a tenth, rounded up per tile: {}",
            far.count
        );
        assert_eq!(far.data.len(), far.count as usize * 12);
        assert_eq!(
            far.tiles.iter().map(|tile| tile.count).sum::<u32>(),
            far.count
        );
        // the same instances, in the same order, as the head of each of the whole buffer's tiles
        let mut at = 0usize;
        for tile in &whole.tiles {
            let keep = lod.prefix(tile.count, f32::MAX, tile.lod_floor) as usize;
            for k in 0..keep {
                let a = &whole.data[(tile.first as usize + k) * 12..][..9];
                let b = &far.data[(at + k) * 12..][..9];
                assert_eq!(a, b);
            }
            at += keep;
        }
    }

    #[test]
    fn far_only_without_thinning_is_the_whole_set() {
        let raw = scatter(700);
        let packed = pack_instances(&raw, 700, None, true);
        assert_eq!(packed.count, 700);
    }

    /// The shader's half, transcribed: 0 = the instance is gone.
    fn visible(rank: f32, level: f32, band: f32) -> f32 {
        ((level - rank) / band).clamp(0.0, 1.0)
    }

    #[test]
    fn lod_parameters_that_mean_no_thinning_give_none() {
        assert!(InstanceLod::new(10.0, 40.0, 1.0, 0.1, 0.0).is_none());
        assert!(InstanceLod::new(f32::NAN, 40.0, 0.5, 0.1, 0.0).is_none());
        let lod = InstanceLod::new(40.0, 10.0, 0.5, 0.1, 0.0).unwrap();
        assert!(lod.end > lod.start);
    }

    #[test]
    fn every_instance_is_whole_up_to_start() {
        let lod = InstanceLod::new(20.0, 60.0, 0.4, 0.15, 0.0).unwrap();
        for d in [0.0, 5.0, 20.0] {
            assert_eq!(lod.prefix(128, d, 0.0), 128);
            // the highest rank a 128-instance tile holds
            assert_eq!(visible(127.5 / 128.0, lod.level(d, 0.0), lod.band), 1.0);
        }
    }

    #[test]
    fn level_falls_to_min_fraction_and_stays() {
        let lod = InstanceLod::new(20.0, 60.0, 0.4, 0.15, 0.0).unwrap();
        assert!((lod.level(60.0, 0.0) - 0.4).abs() < 1e-6);
        assert!((lod.level(500.0, 0.0) - 0.4).abs() < 1e-6);
        assert_eq!(lod.prefix(100, 500.0, 0.0), 40);
        let mut last = f32::MAX;
        for i in 0..200 {
            let l = lod.level(i as f32 * 0.5, 0.0);
            assert!(l <= last);
            last = l;
        }
    }

    /// The contract between the two halves: an instance the engine does
    /// not draw is one the shader has shrunk to nothing, at the tile's
    /// nearest distance and so at every instance's own (larger) distance.
    #[test]
    fn engine_only_drops_instances_the_shader_already_hid() {
        let lod = InstanceLod::new(18.0, 55.0, 0.35, 0.2, 0.0).unwrap();
        for floor in [0.0f32, 0.5, 0.9, 1.2] {
            for count in [1u32, 2, 7, 128, 300] {
                for step in 0..400 {
                    let d_tile = step as f32 * 0.25;
                    let n = lod.prefix(count, d_tile, floor);
                    assert!(n >= 1, "a tile never empties while min_fraction > 0");
                    for k in n..count {
                        let rank = (k as f32 + 0.5) / count as f32;
                        for further in [0.0f32, 0.3, 4.0] {
                            let level = lod.level(d_tile + further, floor);
                            let v = visible(rank, level, lod.band);
                            assert_eq!(v, 0.0, "count {count} k {k} d {d_tile}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_sparse_tile_is_never_thinned() {
        // 4 per square metre wanted; a 16 m2 tile.
        let lod = InstanceLod::new(10.0, 40.0, 0.3, 0.2, 4.0).unwrap();
        // 40 instances is 2.5 per m2, under the limit: every rank whole at any distance.
        let sparse = lod.tile_floor(40, 16.0);
        assert_eq!(lod.prefix(40, 1000.0, sparse), 40);
        assert_eq!(
            visible(39.5 / 40.0, lod.level(1000.0, sparse), lod.band),
            1.0
        );
        // 160 instances is 10 per m2: down to 4 per m2 (64 whole) and no further.
        let dense = lod.tile_floor(160, 16.0);
        let level = lod.level(1000.0, dense);
        let whole = (0..160)
            .filter(|&k| visible((k as f32 + 0.5) / 160.0, level, lod.band) == 1.0)
            .count();
        assert!((63..=65).contains(&whole), "{whole}");
        // and without a limit the tile goes down to min_fraction
        let free = InstanceLod::new(10.0, 40.0, 0.3, 0.2, 0.0).unwrap();
        assert_eq!(free.prefix(160, 1000.0, free.tile_floor(160, 16.0)), 48);
    }

    #[test]
    fn shuffle_spreads_a_prefix_over_the_authored_order() {
        // Half of a 128-instance tile, taken in shuffled order, should hit
        // all four quarters of the authored index range about evenly.
        let mut order: Vec<usize> = (0..128).collect();
        order.sort_by_key(|&i| lod_shuffle_key(i));
        let mut quarters = [0u32; 4];
        for &i in &order[..64] {
            quarters[i / 32] += 1;
        }
        for q in quarters {
            assert!((8..=24).contains(&q), "{quarters:?}");
        }
    }

    fn tile(pmin: [f32; 3], pmax: [f32; 3], max_scale: f32) -> InstanceTile {
        InstanceTile {
            first: 0,
            count: 1,
            pmin,
            pmax,
            max_scale,
            lod_floor: 0.0,
        }
    }

    /// Every corner of an off-centre mesh, turned any way about Y, lies in its tile's box.
    #[test]
    fn a_tiles_box_holds_a_mesh_whose_pivot_is_not_its_centre() {
        let tile = tile([10.0, 0.0, -3.0], [12.0, 1.0, 4.0], 2.0);
        for (lmin, lmax) in [
            // a trunk on its base, and a piece a long way beside its pivot
            ([-0.5, 0.0, -0.5], [0.5, 10.0, 0.5]),
            ([-10.5, -0.5, -0.5], [-9.5, 0.5, 0.5]),
        ] {
            let (bmin, bmax) = tile.world_bounds(lmin, lmax);
            for turn in 0..16 {
                let (s, c) = (turn as f32 * std::f32::consts::TAU / 16.0).sin_cos();
                for corner in 0..8 {
                    let at = |a: usize| 2.0 * [lmin, lmax][corner >> a & 1][a];
                    let v = [c * at(0) + s * at(2), at(1), c * at(2) - s * at(0)];
                    for a in 0..3 {
                        assert!(tile.pmin[a] + v[a] >= bmin[a] - 1e-4, "{lmin:?} {turn}");
                        assert!(tile.pmax[a] + v[a] <= bmax[a] + 1e-4, "{lmin:?} {turn}");
                    }
                }
            }
        }
        // for a centred mesh it is half the diagonal, as before
        let (bmin, bmax) = tile.world_bounds([-1.0, -2.0, -2.0], [1.0, 2.0, 2.0]);
        assert_eq!((bmin, bmax), ([4.0, -6.0, -9.0], [18.0, 7.0, 10.0]));
    }

    #[test]
    fn instances_that_are_nowhere_do_not_panic() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for axis in 0..3 {
                let mut raw = scatter(600);
                raw.chunks_exact_mut(9).for_each(|inst| inst[axis] = bad);
                for lod in [None, InstanceLod::new(10.0, 40.0, 0.25, 0.1, 1.0)] {
                    let pack = pack_instances(&raw, 600, lod, false);
                    for tile in &pack.tiles {
                        let d = distance_to_aabb([1.0; 3], tile.pmin, tile.pmax);
                        assert_eq!(d, f32::INFINITY, "{bad} on axis {axis}");
                    }
                }
            }
        }
    }

    #[test]
    fn nearest_point_of_a_box() {
        let d = distance_to_aabb([0.0, 0.0, 0.0], [3.0, -1.0, -1.0], [5.0, 1.0, 1.0]);
        assert!((d - 3.0).abs() < 1e-6);
        assert_eq!(
            distance_to_aabb([4.0, 0.0, 0.0], [3.0, -1.0, -1.0], [5.0, 1.0, 1.0]),
            0.0
        );
    }
}
