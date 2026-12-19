//! Orthographic software capture for the offline tool and its test fixtures.
use super::*;
use crate::{
    models::{gltf_load::bake::bake_owned_mesh_instance, MeshData},
    staging::{StagedModel, StagedTexture},
};
use alpha_coverage::{dilate_visible_rgb, linear_to_srgb_u8, srgb_u8_to_linear};
use half::f16;

#[derive(Clone, Copy, Default)]
struct Pixel {
    base: [u8; 4],
    normal: V,
    rough: f32,
    ao: f32,
    z: f32,
    thickness: f32,
}
fn tex(t: &StagedTexture, uv: [f32; 2], srgb: bool) -> [f32; 4] {
    let [x, y] = [uv[0] * t.width as f32 - 0.5, uv[1] * t.height as f32 - 0.5];
    let mut out = [0.; 4];
    for j in 0..2 {
        for i in 0..2 {
            let w =
                (1. - (x - x.floor() - i as f32).abs()) * (1. - (y - y.floor() - j as f32).abs());
            let px = (x.floor() as i32 + i).rem_euclid(t.width as i32) as u32;
            let py = (y.floor() as i32 + j).rem_euclid(t.height as i32) as u32;
            let k = 4 * (py * t.width + px) as usize;
            for c in 0..4 {
                let b = t.data[k + c];
                out[c] += w * if srgb && c < 3 {
                    srgb_u8_to_linear(b)
                } else {
                    b as f32 / 255.
                };
            }
        }
    }
    out
}

fn basis(d: V) -> [V; 3] {
    let x = unit(cross(
        if d[1].abs() > 0.999 {
            [0., 0., 1.]
        } else {
            [0., 1., 0.]
        },
        d,
    ));
    [x, cross(d, x), d]
}
fn project(p: V, b: [V; 3], s: Spec) -> V {
    let f = s.size as f32;
    [
        (0.5 + dot(p, b[0]) / (2. * s.r)) * f,
        (0.5 - dot(p, b[1]) / (2. * s.r)) * f,
        0.5 + dot(p, b[2]) / (2. * s.r),
    ]
}
fn capture(
    s: Spec,
    b: [V; 3],
    m: &MeshData,
    verts: &[Vertex3D],
    textures: &[StagedTexture],
    frame: &mut [Pixel],
) {
    let screen: Vec<_> = verts
        .iter()
        .map(|v| project(sub(v.position, s.center), b, s))
        .collect();
    for tri in m.indices.chunks_exact(3) {
        let ix = [0, 1, 2].map(|i| tri[i] as usize);
        let [a, e, f] = ix.map(|i| screen[i]);
        let (u, v) = (sub(e, a), sub(f, a));
        let area = u[0] * v[1] - u[1] * v[0];
        if area.abs() < 1e-8 || area > 0. && !m.double_sided {
            continue;
        }
        let lo = |i: usize| a[i].min(e[i]).min(f[i]).floor() as usize;
        let hi = |i: usize| (a[i].max(e[i]).max(f[i]).ceil() as usize).min(s.size as usize);
        let [va, vb, vc] = ix.map(|i| &verts[i]);
        for y in lo(1)..hi(1) {
            for x in lo(0)..hi(0) {
                let q = [x as f32 + 0.5 - a[0], y as f32 + 0.5 - a[1]];
                let h = (q[0] * v[1] - q[1] * v[0]) / area;
                let k = (u[0] * q[1] - u[1] * q[0]) / area;
                if h < 0. || k < 0. || h + k > 1. {
                    continue;
                }
                let z = a[2] + h * u[2] + k * v[2];
                let dst = &mut frame[y * s.size as usize + x];
                if z <= dst.z {
                    continue;
                }
                let interp = |a: f32, b: f32, c: f32| a * (1. - h - k) + b * h + c * k;
                let uv: [f32; 2] = from_fn(|i| interp(va.uv[i], vb.uv[i], vc.uv[i]));
                let sample = |idx: Option<u32>, slot: usize| {
                    let t = m.texture_params.transforms[slot];
                    let coords = [t.row_0, t.row_1].map(|r| r[0] * uv[0] + r[1] * uv[1] + r[2]);
                    idx.map_or([1.; 4], |i| {
                        tex(&textures[i as usize - 1], coords, slot == 0)
                    })
                };
                let mut color = sample(m.texture_idx, 0);
                for i in 0..4 {
                    color[i] *= interp(va.color[i], vb.color[i], vc.color[i]);
                }
                let leaf = m.alpha_mode == MaterialAlphaMode::Mask;
                if leaf && color[3] < m.alpha_cutoff {
                    continue;
                }
                let mut n = unit(from_fn(|i| {
                    interp(va.normal[i], vb.normal[i], vc.normal[i])
                }));
                if m.normal_texture_idx.is_some() {
                    let mut t: V = from_fn(|i| interp(va.tangent[i], vb.tangent[i], vc.tangent[i]));
                    let mut sign = va.tangent[3];
                    if dot(t, t) < 1e-8 {
                        let [du, dv] = [vb, vc].map(|v| [v.uv[0] - va.uv[0], v.uv[1] - va.uv[1]]);
                        sign = (du[0] * dv[1] - dv[0] * du[1]).signum();
                        t = from_fn(|i| {
                            ((vb.position[i] - va.position[i]) * dv[1]
                                - (vc.position[i] - va.position[i]) * du[1])
                                * sign
                        });
                    }
                    t = unit(from_fn(|i| t[i] - n[i] * dot(t, n)));
                    let bin = cross(n, t);
                    let map = sample(m.normal_texture_idx, 1).map(|c| 2. * c - 1.);
                    n = unit(from_fn(|i| {
                        n[i] * map[2]
                            + (t[i] * map[0] + bin[i] * map[1] * sign)
                                * m.texture_params.normal_scale
                    }));
                }
                if area > 0. {
                    n = n.map(|x| -x)
                }
                let mut base = color.map(linear_to_srgb_u8);
                base[3] = 255;
                *dst = Pixel {
                    base,
                    normal: n,
                    rough: m.roughness_factor * sample(m.metallic_roughness_texture_idx, 2)[1],
                    ao: 1.
                        - m.texture_params.occlusion_strength
                            * (1. - sample(m.occlusion_texture_idx, 4)[0]),
                    z,
                    thickness: if !s.hemi && leaf { 1. } else { 0. },
                };
            }
        }
    }
}

// Pick the strongest depth cluster, breaking ties towards the eye. Keep an actual sample.
fn reduce<const N: usize>(p: [Pixel; N], width: usize) -> Pixel {
    let mut best = Pixel::default();
    let mut score = 0;
    for v in p {
        if v.base[3] == 0 {
            continue;
        }
        let mut sum = 0;
        for t in p {
            if (t.z - v.z).abs() <= 1.5 / width as f32 {
                sum += t.base[3] as u32;
            }
        }
        if sum > score || sum == score && v.z > best.z {
            best = v;
            score = sum
        }
    }
    // A material belongs to one hit, even at a hard edge within the
    // winning cluster. Only coverage integrates the entire footprint.
    let area: usize = p.iter().map(|t| t.base[3] as usize).sum();
    best.base[3] = ((area + N / 2) / N) as u8;
    best
}
fn append(mut frame: Vec<Pixel>, s: Spec, arrays: &mut [Vec<u8>; 3]) {
    let mut w = s.size as usize;
    loop {
        let start = arrays[0].len();
        arrays[0].extend(frame.iter().flat_map(|p| p.base));
        dilate_visible_rgb(&mut arrays[0], start, w, w);
        let surface_start = arrays[1].len();
        for p in &frame {
            // Exact zero at 128 keeps axis-aligned walls flat. Keep the
            // binary foliage flag out of the lossy roughness channel.
            let [x, y] = encode(p.normal, false).map(|v| (128. + v * 127.).round() as u8);
            let b = (p.rough * 255.).round() as u8;
            // BC7 can fit a second set of weights to alpha. Give it
            // the other normal coordinate rather than occlusion.
            arrays[1].extend([x, b, (p.ao * 255.).round() as u8, y]);
            arrays[2]
                .extend(f16::from_f32(if p.thickness > 0. { -p.z } else { p.z }).to_le_bytes());
        }
        // Don't spend a block endpoint on transparent black. The depth
        // mask still rejects these sites. Leave the reduction untouched.
        let surface = &mut arrays[1][surface_start..];
        for y in (0..w).step_by(4) {
            for x in (0..w).step_by(4) {
                let pixels =
                    (y..(y + 4).min(w)).flat_map(|j| (x..(x + 4).min(w)).map(move |i| j * w + i));
                if let Some(src) = pixels.clone().find(|&k| frame[k].z > 0.) {
                    for k in pixels.filter(|&k| frame[k].z == 0.) {
                        surface.copy_within(4 * src..4 * src + 4, 4 * k);
                    }
                }
            }
        }
        if w == 1 {
            break;
        }
        // 96 -> ... -> 6 -> 3 -> 1. Include the same nine samples
        // as the area filter for the last step.
        if w == 3 {
            frame = vec![reduce::<9>(frame.try_into().ok().unwrap(), w)];
        } else {
            frame = (0..w * w / 4)
                .map(|i| {
                    let a = i / (w / 2) * 2 * w + i % (w / 2) * 2;
                    reduce([a, a + 1, a + w, a + w + 1].map(|j| frame[j]), w)
                })
                .collect();
        }
        w /= 2;
    }
}

/// The source has already been decoded by Bloom's path-aware glTF importer.
pub fn bake(source: &StagedModel, building: bool, grid: u32, size: u32) -> Result<Vec<u8>, String> {
    let model = &source.model;
    if source.textures.iter().any(|t| {
        t.width == 0 || t.height == 0 || t.data.len() != 4 * t.width as usize * t.height as usize
    }) {
        return Err("Use decoded RGBA textures".into());
    }
    let center = from_fn(|i| (model.bbox_min[i] + model.bbox_max[i]) * 0.5);
    let mut meshes = Vec::new();
    let mut r = 0f32;
    for (i, m) in model.meshes.iter().enumerate() {
        if m.vertices.any_skin()
            || m.morph.is_some()
            || m.alpha_mode == MaterialAlphaMode::Blend
            || m.transmission.factor > 0.
            || model.mesh_joints.get(i).is_some_and(Option::is_some)
        {
            return Err("Only rigid opaque or masked primitives can be captured".into());
        }
        let m = bake_owned_mesh_instance((**m).clone(), &model.mesh_transforms[i]);
        let verts = m.vertices.to_vertices();
        if m.indices.iter().any(|&v| v as usize >= verts.len())
            || [
                m.texture_idx,
                m.normal_texture_idx,
                m.metallic_roughness_texture_idx,
                m.occlusion_texture_idx,
            ]
            .into_iter()
            .flatten()
            .any(|t| t == 0 || t as usize > source.textures.len())
        {
            return Err("Invalid mesh or texture index".into());
        }
        for v in &verts {
            let p = sub(v.position, center);
            r = r.max(dot(p, p).sqrt());
        }
        meshes.push((m, verts));
    }
    let s = Spec {
        center,
        r: r * 1.05,
        grid,
        size,
        hemi: building,
        cutoff: 0.5,
    };
    if !s.valid() {
        return Err(
            "Require a nonempty sphere, odd grid 3..15 and size 96 or power of two 8..256".into(),
        );
    }
    let views: Vec<_> = (0..grid * grid).map(|i| basis(s.dir(i))).collect();
    let mut depths = Vec::new();
    let raster = |b| {
        let mut pixels = vec![Pixel::default(); (size * size) as usize];
        for (m, v) in &meshes {
            capture(s, b, m, v, &source.textures, &mut pixels)
        }
        pixels
    };
    // Retain just the depth of a sparse set of views for cosine-weighted visibility.
    for &b in views.iter().step_by((views.len() / 24).max(1)) {
        depths.push((b, raster(b).into_iter().map(|p| p.z).collect::<Vec<_>>()));
    }
    let mut arrays = Default::default();
    for b in views {
        let mut frame = raster(b);
        for (i, p) in frame.iter_mut().enumerate() {
            if p.base[3] == 0 {
                continue;
            }
            let [x, y] = [(i as u32 % size), (i as u32 / size)]
                .map(|v| (v as f32 + 0.5) / size as f32 - 0.5);
            let pos = from_fn(|j| 2. * s.r * (x * b[0][j] - y * b[1][j] + (p.z - 0.5) * b[2][j]));
            let (mut total, mut occ) = (0., 0.);
            for (view, map) in &depths {
                let weight = dot(p.normal, view[2]).max(0.);
                let [x, y, z] = project(pos, *view, s);
                total += weight;
                // A coarse pixel centre can project just beyond the other view.
                if x >= 0.
                    && y >= 0.
                    && x < size as f32
                    && y < size as f32
                    && map[y as usize * size as usize + x as usize] > z + 1.5 / size as f32
                {
                    occ += weight;
                }
            }
            p.ao *= 1. - occ / total.max(0.001);
        }
        append(frame, s, &mut arrays);
    }
    let mut out = MAGIC.to_vec();
    for n in [grid, size, building as u32, s.cutoff.to_bits()] {
        out.extend(n.to_le_bytes());
    }
    for n in center.into_iter().chain([s.r]) {
        out.extend(n.to_le_bytes());
    }
    out.extend(model.source_geometry_sha256.unwrap_or_default());
    for a in arrays {
        out.extend(a)
    }
    Ok(out)
}

/// Package the authored chains using the offline tool's texture-array encoder.
/// Both KTX2 files have equal lengths (16-byte 4x4 blocks, identical layout).
pub fn compress(
    raw: &[u8],
    mut encode_array: impl FnMut(
        &[u8],
        u32,
        u32,
        bool,
    ) -> Result<crate::compressed_texture::CompressedArray, String>,
) -> Result<Vec<u8>, String> {
    let spec = Spec::parse(raw)
        .filter(|_| raw.starts_with(MAGIC))
        .ok_or("Expected raw BIMP")?;
    let mut out = raw[..HEADER].to_vec();
    out[..16].copy_from_slice(COMPRESSED);
    let len = 4 * spec.texels();
    for i in 0..2 {
        let start = HEADER + i * len;
        let array = encode_array(
            &raw[start..start + len],
            spec.size,
            spec.grid.pow(2),
            i == 0,
        )?;
        let bytes = array.to_ktx2().ok_or("Cannot serialize array")?;
        out.extend((bytes.len() as u32).to_le_bytes());
        out.extend(bytes);
    }
    out.extend(&raw[HEADER + 2 * len..]);
    Ok(out)
}

#[test]
fn depth_and_coverage() {
    let s = Spec {
        grid: 3,
        hemi: false,
        center: [0.; 3],
        size: 8,
        r: 4.,
        cutoff: 0.5,
    };
    let mut pixels = vec![Pixel::default(); 64];
    for i in (0..64).step_by(2) {
        pixels[i] = Pixel {
            z: 0.79,
            base: [64, 128, 255, 255],
            ..Default::default()
        };
    }
    let mut a = Default::default();
    append(pixels, s, &mut a);
    assert_eq!(&a[0][256..260], &[64, 128, 255, 128]);
    let z = f16::from_le_bytes(a[2][128..130].try_into().unwrap()).to_f32();
    assert!(((z - 0.5) * 2. * s.r - 2.32).abs() < 0.003);
}

#[test]
fn depth_clusters_do_not_bridge_air() {
    let layer = |z, a| Pixel {
        z,
        base: [0, 0, 0, a],
        ..Default::default()
    };
    let near = layer(0.82, 255);
    let far = layer(0.22, 255);
    assert_eq!(reduce([near, far, far, far], 64).z, far.z);
    assert_eq!(reduce([near, near, far, far], 64).z, near.z);
    assert_eq!(
        reduce(
            [layer(0.82, 60), layer(0.82, 60), far, Pixel::default()],
            64
        )
        .z,
        far.z
    );
}

#[test]
fn one_hit_owns_the_whole_material() {
    let edge = Pixel {
        z: 0.61,
        base: [240, 40, 20, 255],
        normal: [-1., 0., 0.],
        rough: 0.7,
        ao: 0.9,
        ..Default::default()
    };
    let wall = Pixel {
        z: 0.60,
        base: [40, 20, 80, 255],
        normal: [0., 0., 1.],
        ..Default::default()
    };
    let hit = reduce([wall, edge, wall, Pixel::default()], 64);
    assert_eq!(hit.base, [240, 40, 20, 191]);
    assert_eq!(
        (hit.z, hit.normal, hit.rough, hit.ao),
        (edge.z, edge.normal, edge.rough, edge.ao)
    );
}
