//! Collision that streams with the tiles.
//!
//! A game's ground and walls are tables (a height field, a list of oriented
//! boxes), not physics bodies: every walker, camera and animal asks "how high
//! is the ground here" and "may I stand there" many times a frame. One table
//! for a whole open world does not fit in memory or in a binary, so each
//! tile carries its own (`.bcol`: the tile's patch of the fine height field
//! and the boxes that touch it), read with the tile's near level and dropped
//! with it. A coarse field of the whole world is always resident: what is
//! far from the player (the off-screen life, a camera cut) stands on that.
//!
//! `.bcol`, little-endian: `"BCOL"`, version u32 (1), then the field
//! (x0 f32, z0 f32, cell f32, nx u32, nz u32, nx*nz heights f32, row by row;
//! nx = 0 for none), then the boxes (count u32; centre x y z, half extents
//! x y z, yaw, 7 f32 each).

use std::path::Path;

/// Heights on a regular grid: `h[j * nx + i]` at `(x0 + i * cell, z0 + j * cell)`.
#[derive(Clone, Debug, PartialEq)]
pub struct HeightField {
    pub x0: f32,
    pub z0: f32,
    pub cell: f32,
    pub nx: u32,
    pub nz: u32,
    pub h: Vec<f32>,
}

impl HeightField {
    pub fn covers(&self, x: f32, z: f32) -> bool {
        self.nx >= 2
            && self.nz >= 2
            && x >= self.x0
            && z >= self.z0
            && x <= self.x0 + (self.nx - 1) as f32 * self.cell
            && z <= self.z0 + (self.nz - 1) as f32 * self.cell
    }

    /// Bilinear height; outside the field, that of its nearest edge.
    pub fn height(&self, x: f32, z: f32) -> f32 {
        if self.nx < 2 || self.nz < 2 {
            return self.h.first().copied().unwrap_or(0.0);
        }
        let fx = ((x - self.x0) / self.cell).clamp(0.0, self.nx as f32 - 1.001);
        let fz = ((z - self.z0) / self.cell).clamp(0.0, self.nz as f32 - 1.001);
        let (i, j) = (fx.floor() as usize, fz.floor() as usize);
        let (u, v) = (fx - i as f32, fz - j as f32);
        let nx = self.nx as usize;
        let at = |i: usize, j: usize| self.h[j * nx + i];
        let a = at(i, j) * (1.0 - u) + at(i + 1, j) * u;
        let b = at(i, j + 1) * (1.0 - u) + at(i + 1, j + 1) * u;
        a * (1.0 - v) + b * v
    }
}

/// An upright box turned about the vertical: a wall, a house, a boulder.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColBox {
    pub centre: [f32; 3],
    pub half: [f32; 3],
    pub yaw: f32,
    cos: f32,
    sin: f32,
}

impl ColBox {
    pub fn new(centre: [f32; 3], half: [f32; 3], yaw: f32) -> Self {
        Self {
            centre,
            half,
            yaw,
            cos: yaw.cos(),
            sin: yaw.sin(),
        }
    }

    /// Does a walker of radius `r` whose feet are at `y_from` stand in the
    /// box at (x, z)? A box whose top is less than `step` over his feet he
    /// steps onto; one whose underside is more than 1.5 m up he walks under.
    fn blocks(&self, x: f32, z: f32, r: f32, y_from: f32, step: f32) -> bool {
        let (dx, dz) = (x - self.centre[0], z - self.centre[2]);
        let reach = self.half[0] + self.half[2] + r;
        if dx * dx + dz * dz > reach * reach {
            return false;
        }
        let (top, bottom) = (self.centre[1] + self.half[1], self.centre[1] - self.half[1]);
        if top < y_from + step || bottom > y_from + 1.5 {
            return false;
        }
        let lx = dx * self.cos - dz * self.sin;
        let lz = dx * self.sin + dz * self.cos;
        lx.abs() < self.half[0] + r && lz.abs() < self.half[2] + r
    }
}

/// One tile's collision.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TileCollision {
    pub field: Option<HeightField>,
    pub boxes: Vec<ColBox>,
}

impl TileCollision {
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        let mut at = 0usize;
        let mut take = |n: usize| -> Option<&[u8]> {
            let slice = bytes.get(at..at + n)?;
            at += n;
            Some(slice)
        };
        if take(4)? != b"BCOL" {
            return None;
        }
        let u32_of = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
        let f32_of = |b: &[u8]| f32::from_le_bytes(b.try_into().unwrap());
        if u32_of(take(4)?) != 1 {
            return None;
        }
        let (x0, z0, cell) = (f32_of(take(4)?), f32_of(take(4)?), f32_of(take(4)?));
        let (nx, nz) = (u32_of(take(4)?), u32_of(take(4)?));
        let count = (nx as usize).checked_mul(nz as usize)?;
        let heights = take(count.checked_mul(4)?)?;
        let field = (nx >= 2 && nz >= 2 && cell > 0.0).then(|| HeightField {
            x0,
            z0,
            cell,
            nx,
            nz,
            h: heights.chunks_exact(4).map(f32_of).collect(),
        });
        let box_count = u32_of(take(4)?) as usize;
        let raw = take(box_count.checked_mul(28)?)?;
        let boxes = raw
            .chunks_exact(28)
            .map(|b| {
                let f = |i: usize| f32_of(&b[i * 4..i * 4 + 4]);
                ColBox::new([f(0), f(1), f(2)], [f(3), f(4), f(5)], f(6))
            })
            .collect();
        Some(Self { field, boxes })
    }

    pub fn read(path: &Path) -> Option<Self> {
        Self::parse(&std::fs::read(path).ok()?)
    }

    /// The bytes [`Self::parse`] reads.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"BCOL");
        out.extend_from_slice(&1u32.to_le_bytes());
        match &self.field {
            Some(field) => {
                for value in [field.x0, field.z0, field.cell] {
                    out.extend_from_slice(&value.to_le_bytes());
                }
                out.extend_from_slice(&field.nx.to_le_bytes());
                out.extend_from_slice(&field.nz.to_le_bytes());
                for height in &field.h {
                    out.extend_from_slice(&height.to_le_bytes());
                }
            }
            None => out.extend_from_slice(&[0u8; 20]),
        }
        out.extend_from_slice(&(self.boxes.len() as u32).to_le_bytes());
        for b in &self.boxes {
            for value in [
                b.centre[0],
                b.centre[1],
                b.centre[2],
                b.half[0],
                b.half[1],
                b.half[2],
                b.yaw,
            ] {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        out
    }
}

/// The collision resident now: the coarse field and the tiles near the player.
#[derive(Default)]
pub struct Collision {
    pub coarse: Option<HeightField>,
    /// (tile index, its collision, the box of its boxes and field in XZ)
    tiles: Vec<(u32, TileCollision, [f32; 4])>,
    /// Where the last `slide` ended.
    pub slide: [f32; 2],
}

impl Collision {
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn insert(&mut self, tile: u32, collision: TileCollision) {
        self.remove(tile);
        let mut reach = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        if let Some(field) = &collision.field {
            reach = [
                field.x0,
                field.z0,
                field.x0 + (field.nx - 1) as f32 * field.cell,
                field.z0 + (field.nz - 1) as f32 * field.cell,
            ];
        }
        for b in &collision.boxes {
            let r = b.half[0] + b.half[2];
            reach[0] = reach[0].min(b.centre[0] - r);
            reach[1] = reach[1].min(b.centre[2] - r);
            reach[2] = reach[2].max(b.centre[0] + r);
            reach[3] = reach[3].max(b.centre[2] + r);
        }
        self.tiles.push((tile, collision, reach));
    }

    pub fn remove(&mut self, tile: u32) {
        self.tiles.retain(|entry| entry.0 != tile);
    }

    pub fn resident_tiles(&self) -> usize {
        self.tiles.len()
    }

    /// Whether a tile's fine field covers (x, z).
    pub fn fine_at(&self, x: f32, z: f32) -> bool {
        self.tiles
            .iter()
            .any(|(_, c, _)| c.field.as_ref().is_some_and(|f| f.covers(x, z)))
    }

    /// The ground's height at (x, z): a resident tile's field where one
    /// covers, else the coarse field, else 0.
    pub fn ground(&self, x: f32, z: f32) -> f32 {
        for (_, collision, _) in &self.tiles {
            if let Some(field) = collision.field.as_ref().filter(|f| f.covers(x, z)) {
                return field.height(x, z);
            }
        }
        self.coarse.as_ref().map_or(0.0, |f| f.height(x, z))
    }

    /// The coarse ground only (what a dormant entity walks on, wherever it is).
    pub fn ground_coarse(&self, x: f32, z: f32) -> f32 {
        match &self.coarse {
            Some(field) => field.height(x, z),
            None => self.ground(x, z),
        }
    }

    pub fn blocked(&self, x: f32, z: f32, r: f32, y_from: f32, step: f32) -> bool {
        self.tiles.iter().any(|(_, collision, reach)| {
            x + r >= reach[0]
                && z + r >= reach[1]
                && x - r <= reach[2]
                && z - r <= reach[3]
                && collision
                    .boxes
                    .iter()
                    .any(|b| b.blocks(x, z, r, y_from, step))
        })
    }

    /// Where a walker going from (ox, oz) to (nx, nz) ends up: there if it is
    /// free, else sliding along the wall (only x or only z changes), else
    /// where he was. Someone already inside a box walks out freely. The
    /// result is left in `slide`; true when he moved at all.
    pub fn slide(&mut self, o: [f32; 2], n: [f32; 2], r: f32, y_from: f32, step: f32) -> bool {
        let blocked = |x: f32, z: f32| self.blocked(x, z, r, y_from, step);
        let end = if !blocked(n[0], n[1]) || blocked(o[0], o[1]) {
            n
        } else if !blocked(n[0], o[1]) {
            [n[0], o[1]]
        } else if !blocked(o[0], n[1]) {
            [o[0], n[1]]
        } else {
            o
        };
        self.slide = end;
        end != o
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slope() -> HeightField {
        // 3 x 3 points, 2 m apart, rising 1 m per metre of x
        HeightField {
            x0: 10.0,
            z0: 20.0,
            cell: 2.0,
            nx: 3,
            nz: 3,
            h: vec![0.0, 2.0, 4.0, 0.0, 2.0, 4.0, 0.0, 2.0, 4.0],
        }
    }

    #[test]
    fn a_field_is_bilinear_and_clamps_at_its_edge() {
        let field = slope();
        assert!((field.height(11.0, 21.0) - 1.0).abs() < 1e-4);
        assert!((field.height(13.5, 23.9) - 3.5).abs() < 1e-3);
        assert!((field.height(-50.0, 21.0) - 0.0).abs() < 1e-4);
        assert!(field.covers(14.0, 24.0) && !field.covers(14.1, 24.0));
    }

    #[test]
    fn a_tile_round_trips_through_its_file_format() {
        let tile = TileCollision {
            field: Some(slope()),
            boxes: vec![ColBox::new([1.0, 2.0, 3.0], [0.5, 1.0, 2.0], 0.7)],
        };
        assert_eq!(TileCollision::parse(&tile.to_bytes()), Some(tile));
        let bare = TileCollision::default();
        assert_eq!(TileCollision::parse(&bare.to_bytes()), Some(bare));
        assert_eq!(TileCollision::parse(b"nope"), None);
    }

    #[test]
    fn fine_ground_where_a_tile_is_resident_and_coarse_elsewhere() {
        let mut collision = Collision::default();
        collision.coarse = Some(HeightField {
            x0: -100.0,
            z0: -100.0,
            cell: 100.0,
            nx: 3,
            nz: 3,
            h: vec![7.0; 9],
        });
        assert!((collision.ground(11.0, 21.0) - 7.0).abs() < 1e-4);
        collision.insert(
            4,
            TileCollision {
                field: Some(slope()),
                boxes: Vec::new(),
            },
        );
        assert!((collision.ground(11.0, 21.0) - 1.0).abs() < 1e-4);
        assert!((collision.ground(50.0, 21.0) - 7.0).abs() < 1e-4);
        assert!((collision.ground_coarse(11.0, 21.0) - 7.0).abs() < 1e-4);
        collision.remove(4);
        assert!((collision.ground(11.0, 21.0) - 7.0).abs() < 1e-4);
    }

    #[test]
    fn a_wall_stops_a_walker_and_lets_him_slide_and_step_over_low_things() {
        let mut collision = Collision::default();
        // a wall along z at x = 5, 2 m high from the ground at y = 0
        collision.insert(
            0,
            TileCollision {
                field: None,
                boxes: vec![ColBox::new([5.0, 1.0, 0.0], [0.25, 1.0, 10.0], 0.0)],
            },
        );
        assert!(collision.blocked(5.0, 0.0, 0.3, 0.0, 0.3));
        assert!(!collision.blocked(4.0, 0.0, 0.3, 0.0, 0.3));
        // walking diagonally into it he keeps his z motion
        assert!(collision.slide([4.0, 0.0], [4.6, 0.5], 0.3, 0.0, 0.3));
        assert_eq!(collision.slide, [4.0, 0.5]);
        // a walker standing 1.8 m up (on a roof beside it) steps onto the top
        assert!(!collision.blocked(5.0, 0.0, 0.3, 1.8, 0.3));
        // a turned box: 45 degrees
        collision.insert(
            1,
            TileCollision {
                field: None,
                boxes: vec![ColBox::new(
                    [20.0, 1.0, 20.0],
                    [3.0, 1.0, 0.2],
                    std::f32::consts::FRAC_PI_4,
                )],
            },
        );
        let d = 2.0 * std::f32::consts::FRAC_1_SQRT_2;
        assert!(collision.blocked(20.0 + d, 20.0 - d, 0.1, 0.0, 0.3));
        assert!(!collision.blocked(20.0 + d, 20.0 + d, 0.1, 0.0, 0.3));
    }
}
