use super::*;
use crate::displace_source::UvTransform;
use crate::geometry_cook::cook_geometry_command;
use std::collections::HashMap;
use std::f32::consts::TAU;
use std::path::{Path, PathBuf};

fn vertex(position: [f32; 3], normal: [f32; 3], uv: [f32; 2]) -> StaticVertex {
    StaticVertex {
        position,
        normal,
        tangent: [1.0, 0.0, 0.0, 1.0],
        uv0: uv,
        uv1: uv,
        color: [1.0; 4],
    }
}

fn primitive(vertices: Vec<StaticVertex>, indices: Vec<u32>) -> StaticPrimitive {
    StaticPrimitive {
        mesh_index: 0,
        primitive_index: 0,
        material_index: None,
        double_sided: false,
        alpha_masked: false,
        flat_lit: false,
        vertices,
        indices,
    }
}

fn params(scale: f32, midpoint: f32) -> HeightSource {
    HeightSource {
        image: HeightImage::File(PathBuf::from("unused")),
        wrap: [Wrap::Repeat; 2],
        tex_coord: 0,
        transform: None,
        scale,
        midpoint,
    }
}

/// The unit square in XY, facing +Z, with UV = XY.
fn plane() -> StaticPrimitive {
    let n = [0.0, 0.0, 1.0];
    primitive(
        vec![
            vertex([0.0, 0.0, 0.0], n, [0.0, 0.0]),
            vertex([1.0, 0.0, 0.0], n, [1.0, 0.0]),
            vertex([1.0, 1.0, 0.0], n, [1.0, 1.0]),
            vertex([0.0, 1.0, 0.0], n, [0.0, 1.0]),
        ],
        vec![0, 1, 2, 0, 2, 3],
    )
}

/// A deterministic rough height map.
fn noise(width: usize, height: usize) -> HeightField {
    HeightField::from_fn(width, height, [Wrap::Repeat; 2], |u, v| {
        let x = (u * width as f32) as u32;
        let y = (v * height as f32) as u32;
        let mut h = x.wrapping_mul(0x9E37_79B9) ^ y.wrapping_mul(0x85EB_CA6B);
        h ^= h >> 15;
        h = h.wrapping_mul(0x2C1B_3C6D);
        h ^= h >> 12;
        (h & 0xFFFF) as f32 / 65535.0
    })
}

/// Every undirected edge, keyed by its two positions, must be used exactly
/// once in each direction: a closed, consistently wound surface.
fn assert_watertight(primitive: &StaticPrimitive) {
    let key = |i: u32| {
        primitive.vertices[i as usize]
            .position
            .map(|v| (v + 0.0).to_bits())
    };
    let mut edges = HashMap::<([u32; 3], [u32; 3]), i32>::new();
    for triangle in primitive.indices.chunks_exact(3) {
        for corner in 0..3 {
            let (a, b) = (key(triangle[corner]), key(triangle[(corner + 1) % 3]));
            assert_ne!(a, b, "a degenerate edge");
            *edges.entry((a, b)).or_default() += 1;
        }
    }
    for (&(a, b), &count) in &edges {
        assert_eq!(count, 1, "edge used {count} times in one direction");
        assert_eq!(
            edges.get(&(b, a)),
            Some(&1),
            "an open edge: the surface has a crack"
        );
    }
}

fn angle_degrees(a: [f32; 3], b: [f32; 3]) -> f32 {
    let a = normalize_or(a, [0.0; 3]);
    let b = normalize_or(b, [0.0; 3]);
    dot(a, b).clamp(-1.0, 1.0).acos().to_degrees()
}

#[test]
fn a_displaced_plane_matches_the_analytic_surface() {
    let f = |u: f32, v: f32| 0.5 + 0.4 * (TAU * u).sin() * (TAU * v).cos();
    let field = HeightField::from_fn(512, 512, [Wrap::Repeat; 2], f);
    let scale = 0.1;
    let edge = 0.02;
    let mut plane = plane();
    let stats = displace_primitive(&mut plane, &field, &params(scale, 0.5), edge, 1 << 20)
        .expect("displace");
    assert!(stats.output_triangles > 4000, "{stats:?}");
    let surface = |x: f32, y: f32| scale * (f(x, y) - 0.5);
    for vertex in &plane.vertices {
        let [x, y, z] = vertex.position;
        assert!((0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y));
        assert_eq!([x, y], vertex.uv0, "displaced along +Z only");
        assert!(
            (z - surface(x, y)).abs() < 5e-5,
            "vertex ({x}, {y}): {z} against {}",
            surface(x, y)
        );
        assert!((dot(vertex.normal, vertex.normal) - 1.0).abs() < 1e-4);
        assert!(vertex.normal[2] > 0.5);
    }
    // Between vertices the flat triangles stay within the curvature bound
    // (edge^2 / 8 * max |z''| ~ 1.6e-4), and every edge reached the target.
    for triangle in plane.indices.chunks_exact(3) {
        let p =
            [triangle[0], triangle[1], triangle[2]].map(|i| plane.vertices[i as usize].position);
        for corner in 0..3 {
            let (a, b) = (p[corner], p[(corner + 1) % 3]);
            let flat = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
            assert!(flat <= edge * 1.0001, "an edge of {flat}");
        }
        let c = scale_point(add(add(p[0], p[1]), p[2]), 1.0 / 3.0);
        assert!((c[2] - surface(c[0], c[1])).abs() < 3e-4);
    }
}

fn scale_point(p: [f32; 3], s: f32) -> [f32; 3] {
    scale(p, s)
}

#[test]
fn the_normals_of_a_displaced_sine_surface_are_the_analytic_ones() {
    // z = A sin(4 pi x) with A = scale / 2.
    let field = HeightField::from_fn(1024, 4, [Wrap::Repeat; 2], |u, _| {
        0.5 + 0.5 * (2.0 * TAU * u).sin()
    });
    let scale = 0.05;
    let mut plane = plane();
    displace_primitive(&mut plane, &field, &params(scale, 0.5), 0.01, 1 << 20).unwrap();
    let amplitude = scale * 0.5;
    let mut worst_normal = 0.0f32;
    let mut worst_tangent = 0.0f32;
    for vertex in &plane.vertices {
        let [x, y, _] = vertex.position;
        if !(0.02..=0.98).contains(&x) || !(0.02..=0.98).contains(&y) {
            continue; // one-sided at the border
        }
        let slope = amplitude * 2.0 * TAU * (2.0 * TAU * x).cos();
        worst_normal = worst_normal.max(angle_degrees(vertex.normal, [-slope, 0.0, 1.0]));
        let t = [vertex.tangent[0], vertex.tangent[1], vertex.tangent[2]];
        worst_tangent = worst_tangent.max(angle_degrees(t, [1.0, 0.0, slope]));
        assert_eq!(vertex.tangent[3], 1.0);
    }
    assert!(worst_normal < 1.0, "normals off by {worst_normal} degrees");
    assert!(
        worst_tangent < 1.0,
        "tangents off by {worst_tangent} degrees"
    );
}

/// A unit cube as exporters write it: 24 vertices, each face with its own
/// normal and its own [0, 1] UV square, so every edge is a UV and normal seam.
fn cube() -> StaticPrimitive {
    let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
    ];
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for (normal, u_axis, v_axis) in faces {
        let base = vertices.len() as u32;
        for (s, t) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            let position = add(
                scale(normal, 0.5),
                add(scale(u_axis, s - 0.5), scale(v_axis, t - 0.5)),
            );
            vertices.push(vertex(position, normal, [s, t]));
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    primitive(vertices, indices)
}

#[test]
fn a_cube_with_seams_on_every_edge_stays_watertight() {
    let mut cube = cube();
    assert_watertight(&cube);
    let field = noise(64, 64);
    let stats = displace_primitive(&mut cube, &field, &params(0.05, 0.5), 0.05, 1 << 20).unwrap();
    assert!(stats.output_triangles > 2000, "{stats:?}");
    assert!(stats.max_offset > 0.02, "the noise moved the surface");
    assert_watertight(&cube);
    // Hard edges stay hard: the copies of a corner keep three face normals,
    // the copies of an edge two.
    let mut by_position = HashMap::<[u32; 3], Vec<[f32; 3]>>::new();
    for vertex in &cube.vertices {
        let normals = by_position
            .entry(vertex.position.map(|v| (v + 0.0).to_bits()))
            .or_default();
        if normals
            .iter()
            .all(|n| angle_degrees(*n, vertex.normal) > 30.0)
        {
            normals.push(vertex.normal);
        }
    }
    let counts = |k: usize| by_position.values().filter(|n| n.len() == k).count();
    assert_eq!(counts(3), 8, "corners");
    assert!(counts(2) > 12 * 4, "edges");
}

/// A UV sphere with a seam column (U = 0 and U = 1 share positions) and
/// poles where every column has its own copy of the pole.
fn sphere(columns: usize, rows: usize) -> StaticPrimitive {
    let mut vertices = Vec::new();
    for row in 0..=rows {
        let v = row as f32 / rows as f32;
        let phi = v * std::f32::consts::PI;
        for column in 0..=columns {
            let u = column as f32 / columns as f32;
            let theta = (column % columns) as f32 / columns as f32 * TAU;
            let position = if row == 0 {
                [0.0, 1.0, 0.0]
            } else if row == rows {
                [0.0, -1.0, 0.0]
            } else {
                [phi.sin() * theta.cos(), phi.cos(), phi.sin() * theta.sin()]
            };
            vertices.push(vertex(position, position, [u, v]));
        }
    }
    let stride = columns as u32 + 1;
    let mut indices = Vec::new();
    for row in 0..rows as u32 {
        for column in 0..columns as u32 {
            let a = row * stride + column;
            let (b, c, d) = (a + 1, a + stride, a + stride + 1);
            if row != 0 {
                indices.extend_from_slice(&[a, b, c]);
            }
            if row + 1 != rows as u32 {
                indices.extend_from_slice(&[b, d, c]);
            }
        }
    }
    primitive(vertices, indices)
}

#[test]
fn a_sphere_with_a_uv_seam_and_poles_stays_watertight() {
    let mut sphere = sphere(24, 12);
    assert_watertight(&sphere);
    let field = noise(32, 16);
    displace_primitive(&mut sphere, &field, &params(0.1, 0.5), 0.04, 1 << 21).unwrap();
    assert_watertight(&sphere);
    // Every position moved along the radius: it is still on a ray from the
    // centre through where it was, within the rough map's range.
    for vertex in &sphere.vertices {
        let r = dot(vertex.position, vertex.position).sqrt();
        assert!((0.9..=1.1).contains(&r), "radius {r}");
    }
}

#[test]
fn copies_of_a_position_across_a_uv_seam_move_together() {
    // Two triangles sharing an edge whose two sides read opposite ends of a
    // clamped ramp: without the weld, the edge would tear by the full scale.
    let n = [0.0, 0.0, 1.0];
    let mut seam = primitive(
        vec![
            vertex([0.0, 0.0, 0.0], n, [0.0, 0.0]),
            vertex([1.0, 0.0, 0.0], n, [1.0, 0.0]),
            vertex([1.0, 1.0, 0.0], n, [1.0, 1.0]),
            vertex([1.0, 0.0, 0.0], n, [0.0, 0.0]),
            vertex([2.0, 0.0, 0.0], n, [1.0, 0.0]),
            vertex([1.0, 1.0, 0.0], n, [0.0, 1.0]),
        ],
        vec![0, 1, 2, 3, 4, 5],
    );
    let ramp = HeightField::from_fn(64, 1, [Wrap::Clamp; 2], |u, _| u);
    displace_primitive(&mut seam, &ramp, &params(1.0, 0.0), 0.25, 1 << 16).unwrap();
    let mut by_place = HashMap::<[u32; 2], f32>::new();
    for vertex in &seam.vertices {
        let place = [vertex.position[0].to_bits(), vertex.position[1].to_bits()];
        let z = *by_place.entry(place).or_insert(vertex.position[2]);
        assert_eq!(z, vertex.position[2], "copies of one position split apart");
    }
}

#[test]
fn wrap_modes_follow_gltf_samplers() {
    assert_eq!(Wrap::Repeat.index(-1, 4), 3);
    assert_eq!(Wrap::Repeat.index(5, 4), 1);
    assert_eq!(Wrap::Clamp.index(-3, 4), 0);
    assert_eq!(Wrap::Clamp.index(9, 4), 3);
    assert_eq!(Wrap::Mirror.index(-1, 4), 0);
    assert_eq!(Wrap::Mirror.index(4, 4), 3);
    assert_eq!(Wrap::Mirror.index(8, 4), 0);
    let ramp = |wrap| HeightField::from_fn(8, 1, [wrap, Wrap::Clamp], |u, _| u);
    // Past the right edge: clamp holds the last texel, repeat comes round to
    // the first, mirror reflects back.
    assert!((ramp(Wrap::Clamp).sample([1.2, 0.5]) - 15.0 / 16.0).abs() < 1e-4);
    assert!((ramp(Wrap::Repeat).sample([1.0 + 1.0 / 16.0, 0.5]) - 1.0 / 16.0).abs() < 1e-4);
    assert!((ramp(Wrap::Mirror).sample([1.0 + 1.0 / 16.0, 0.5]) - 15.0 / 16.0).abs() < 1e-4);
}

/// A mesh without normals is cooked flat (each triangle its own corners). Once
/// displaced it shares vertices within each source triangle and carries
/// rebuilt normals, so it is no longer flat-lit: the hierarchy must keep those
/// normals instead of lighting its coarser levels flat again (#847).
#[test]
fn a_displaced_flat_lit_primitive_is_flat_lit_no_longer() {
    let source = plane();
    let (vertices, indices) = crate::geometry_cook::light_flat(&source.vertices, &source.indices);
    let mut flat = StaticPrimitive {
        flat_lit: true,
        vertices,
        indices,
        ..source
    };
    displace_primitive(&mut flat, &noise(64, 64), &params(0.05, 0.5), 0.05, 1 << 16).unwrap();
    assert!(!flat.flat_lit);
    assert!(flat.vertices.len() < flat.indices.len());
}

#[test]
fn the_triangle_budget_stops_runaway_tessellation_before_it_allocates() {
    let field = noise(4, 4);
    let mut plane = plane();
    let error =
        displace_primitive(&mut plane, &field, &params(0.1, 0.5), 0.001, 10_000).unwrap_err();
    assert!(error.contains("--displace-max-triangles"), "{error}");
}

#[test]
fn a_16_bit_png_keeps_its_precision() {
    let mut image = image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::new(2, 1);
    image.put_pixel(0, 0, image::Luma([1000]));
    image.put_pixel(1, 0, image::Luma([1001]));
    let mut bytes = Vec::new();
    image
        .write_to(
            &mut std::io::Cursor::new(&mut bytes),
            image::ImageFormat::Png,
        )
        .unwrap();
    let field = HeightField::decode(&bytes, [Wrap::Clamp; 2]).unwrap();
    assert_eq!(field.texels, vec![1000, 1001]);
}

fn temporary_directory(label: &str) -> PathBuf {
    let directory = std::env::temp_dir().join(format!(
        "bloom-cook-{label}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&directory).unwrap();
    directory
}

/// A 16-bit PNG whose texel centres hold `f(u, v)`.
fn png(size: u32, f: impl Fn(f32, f32) -> f32) -> Vec<u8> {
    let image = image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::from_fn(size, size, |x, y| {
        let (u, v) = (
            (x as f32 + 0.5) / size as f32,
            (y as f32 + 0.5) / size as f32,
        );
        image::Luma([(f(u, v).clamp(0.0, 1.0) * 65535.0).round() as u16])
    });
    let mut bytes = Vec::new();
    image
        .write_to(
            &mut std::io::Cursor::new(&mut bytes),
            image::ImageFormat::Png,
        )
        .unwrap();
    bytes
}

/// The height ramp in U the material tests read.
fn ramp_png() -> Vec<u8> {
    png(256, |u, _| u)
}

fn base64(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let bits = chunk
            .iter()
            .enumerate()
            .fold(0u32, |bits, (i, &b)| bits | u32::from(b) << (16 - 8 * i));
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(DIGITS[(bits >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// A 1 m plane glTF in XZ facing +Y with UV = (x, -z), written with its
/// buffer beside it. `images` and `material` are the document's own.
fn write_plane_gltf(
    directory: &Path,
    images: serde_json::Value,
    material: serde_json::Value,
) -> (PathBuf, String) {
    let positions: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
    ];
    let normals = [[0.0f32, 1.0, 0.0]; 4];
    let uvs: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mut binary = Vec::new();
    for value in positions.iter().flatten().chain(normals.iter().flatten()) {
        binary.extend_from_slice(&value.to_le_bytes());
    }
    for value in uvs.iter().flatten() {
        binary.extend_from_slice(&value.to_le_bytes());
    }
    for index in [0u16, 1, 2, 0, 2, 3] {
        binary.extend_from_slice(&index.to_le_bytes());
    }
    std::fs::write(directory.join("plane.bin"), &binary).unwrap();
    let document = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "uri": "plane.bin", "byteLength": binary.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 48 },
            { "buffer": 0, "byteOffset": 48, "byteLength": 48 },
            { "buffer": 0, "byteOffset": 96, "byteLength": 32 },
            { "buffer": 0, "byteOffset": 128, "byteLength": 12 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
              "min": [0, 0, -1], "max": [1, 0, 0] },
            { "bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2" },
            { "bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR" }
        ],
        "images": images,
        "samplers": [{ "wrapS": 33071, "wrapT": 33071 }],
        "textures": [{ "source": 0, "sampler": 0 }],
        "materials": [material],
        "meshes": [{ "primitives": [{
            "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 },
            "indices": 3, "material": 0
        }]}],
        "nodes": [{ "mesh": 0 }],
        "scenes": [{ "nodes": [0] }],
        "scene": 0
    })
    .to_string();
    let gltf = directory.join("plane.gltf");
    std::fs::write(&gltf, &document).unwrap();
    (gltf, document)
}

fn flags(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

/// A plane glTF whose material names a height map in its extras, written as
/// files: the cooked archive loads through the runtime's virtual-geometry
/// loader, routes against the model as the engine loads it, and its decoded
/// clusters are the displaced surface.
#[test]
fn a_material_height_map_cooks_into_an_archive_the_runtime_loads() {
    let directory = temporary_directory("displace");
    // Height: a ramp in U, 16-bit, clamped.
    std::fs::write(directory.join("height.png"), ramp_png()).unwrap();
    let (gltf, document) = write_plane_gltf(
        &directory,
        json!([{ "uri": "height.png" }]),
        json!({ "extras": { "BLOOM_displacement": {
            "heightTexture": { "index": 0 }, "scale": 0.2, "midpoint": 0.0
        }}}),
    );

    let displaced = directory.join("displaced.bgeo");
    let report = cook_geometry_command(
        &gltf,
        &displaced,
        &flags(&["--displace", "0.05", "--hierarchy-levels", "4"]),
    )
    .unwrap();
    let report: serde_json::Value = serde_json::from_str(&report).unwrap();
    assert_eq!(
        report["displacement"]["displaced"][0]["wrap"],
        json!(["clamp", "clamp"])
    );
    assert_eq!(
        report["displacement"]["displaced"][0]["height_map"]
            .as_str()
            .map(|s| s.ends_with("height.png")),
        Some(true)
    );

    // The runtime's own loader and router take it, against the model as the
    // engine loads it from the undisplaced source.
    let bytes = std::fs::read(&displaced).unwrap();
    let asset = bloom_shared::virtual_geometry::VirtualGeometryAsset::from_bytes(bytes).unwrap();
    bloom_shared::models::require_source_geometry_hash();
    let staged =
        bloom_shared::models::load_gltf_staged_from_source_path(document.as_bytes(), &gltf)
            .expect("the loader reads it");
    staged
        .model
        .route_virtual_geometry(&asset)
        .expect("the displaced archive routes against its source model");
    let leaves = bloom_shared::virtual_geometry::build_proxy(&asset, 0.0).unwrap();
    let leaf = &leaves[&(0, 0)];
    assert!(
        leaf.indices.len() / 3 > 800,
        "{} triangles",
        leaf.indices.len() / 3
    );
    // y = 0.2 * height = 0.2 * u = 0.2 * x, the ramp, and the normal leans
    // against it.
    for vertex in &leaf.vertices {
        let [x, y, _] = vertex.position;
        assert!((y - 0.2 * x).abs() < 2e-3, "({x}, {y})");
        assert!(
            angle_degrees(vertex.normal, [-0.2, 1.0, 0.0]) < 1.0,
            "{:?}",
            vertex.normal
        );
    }

    // --height-map overrides the material, and the height flags need --displace.
    let overridden = directory.join("overridden.bgeo");
    let report = cook_geometry_command(
        &gltf,
        &overridden,
        &flags(&[
            "--displace",
            "0.1",
            "--height-map",
            directory.join("height.png").to_str().unwrap(),
            "--height-scale",
            "-0.1",
            "--height-wrap",
            "clamp",
        ]),
    )
    .unwrap();
    let report: serde_json::Value = serde_json::from_str(&report).unwrap();
    let scale = report["displacement"]["displaced"][0]["scale"]
        .as_f64()
        .unwrap();
    assert!((scale + 0.1).abs() < 1e-6, "{scale}");
    let error =
        cook_geometry_command(&gltf, &overridden, &flags(&["--height-scale", "0.1"])).unwrap_err();
    assert!(error.contains("--displace"), "{error}");
    std::fs::remove_dir_all(&directory).unwrap();
}

/// A square in XY facing +Z, from (x0, 0) to (x0 + 1, 1), UV = (x - x0, y),
/// as its own primitive of mesh 0.
fn square(x0: f32, primitive_index: u32, material: u32) -> StaticPrimitive {
    let n = [0.0, 0.0, 1.0];
    let mut square = primitive(
        vec![
            vertex([x0, 0.0, 0.0], n, [0.0, 0.0]),
            vertex([x0 + 1.0, 0.0, 0.0], n, [1.0, 0.0]),
            vertex([x0 + 1.0, 1.0, 0.0], n, [1.0, 1.0]),
            vertex([x0, 1.0, 0.0], n, [0.0, 1.0]),
        ],
        vec![0, 1, 2, 0, 2, 3],
    );
    square.primitive_index = primitive_index;
    square.material_index = Some(material);
    square
}

fn bytes_source(label: &str, bytes: Vec<u8>, scale: f32, midpoint: f32) -> HeightSource {
    HeightSource {
        image: HeightImage::Bytes {
            label: label.to_string(),
            bytes,
        },
        wrap: [Wrap::Clamp; 2],
        ..params(scale, midpoint)
    }
}

/// The surface the primitives of one mesh make together: every edge used
/// once in each direction, except the edges on the outline `outer` names.
fn assert_closed_inside(primitives: &[StaticPrimitive], outer: impl Fn([f32; 3]) -> bool) {
    let mut edges = HashMap::<([u32; 3], [u32; 3]), ([f32; 3], [f32; 3])>::new();
    for primitive in primitives {
        for triangle in primitive.indices.chunks_exact(3) {
            for corner in 0..3 {
                let a = primitive.vertices[triangle[corner] as usize].position;
                let b = primitive.vertices[triangle[(corner + 1) % 3] as usize].position;
                let key = (a.map(f32::to_bits), b.map(f32::to_bits));
                assert!(edges.insert(key, (a, b)).is_none(), "an edge used twice");
            }
        }
    }
    for (&(a, b), &(pa, pb)) in &edges {
        if !edges.contains_key(&(b, a)) {
            assert!(
                outer(pa) && outer(pb),
                "an open edge inside the surface: {pa:?} to {pb:?}"
            );
        }
    }
}

#[test]
fn two_primitives_sharing_an_edge_stay_closed() {
    // Two materials on one mesh, meeting at x = 1: the left reads a ramp that
    // ends high, the right a flat map with another scale and midpoint. Each
    // alone would move the shared edge to a different height.
    let mut primitives = vec![square(0.0, 0, 0), square(1.0, 1, 1)];
    // Both displaced together, both stop being flat-lit (#847).
    primitives.iter_mut().for_each(|p| p.flat_lit = true);
    let mut heights = MaterialHeights::default();
    heights
        .sources
        .insert(0, bytes_source("ramp", png(64, |u, _| u), 0.2, 0.0));
    heights
        .sources
        .insert(1, bytes_source("flat", png(4, |_, _| 0.25), 0.5, 0.5));
    heights.normal_mapped.insert(1);
    let options = DisplaceOptions {
        edge_length: 0.1,
        max_triangles: 1 << 20,
        height_override: None,
    };
    let report = displace_primitives(&mut primitives, &heights, &options).unwrap();
    assert_eq!(report["displaced"].as_array().unwrap().len(), 2);
    assert!(primitives.iter().all(|p| !p.flat_lit));
    assert_eq!(report["warnings"][0]["kind"], "normal_map_with_height");
    assert_eq!(report["warnings"][0]["material"], 1);
    let on_outline = |p: [f32; 3]| p[0] == 0.0 || p[0] == 2.0 || p[1] == 0.0 || p[1] == 1.0;
    assert_closed_inside(&primitives, on_outline);
    // The border took one height: the mean of the two sides' offsets.
    let left = 0.2 * (63.5 / 64.0);
    let right = 0.5 * (0.25 - 0.5);
    for primitive in &primitives {
        for vertex in primitive.vertices.iter().filter(|v| v.position[0] == 1.0) {
            let z = vertex.position[2];
            assert!((z - (left + right) / 2.0).abs() < 1e-4, "border at {z}");
        }
        // Away from the border each side keeps its own height.
        for vertex in primitive.vertices.iter().filter(|v| v.position[0] > 1.2) {
            assert!((vertex.position[2] - right).abs() < 1e-4);
        }
    }

    // The same two primitives displaced one at a time open at the border.
    let mut apart = vec![square(0.0, 0, 0), square(1.0, 1, 1)];
    for primitive in &mut apart {
        let source = &heights.sources[&primitive.material_index.unwrap()];
        let field = load_height_field(source).unwrap();
        displace_primitive(primitive, &field, source, 0.1, 1 << 20).unwrap();
    }
    let result = std::panic::catch_unwind(|| assert_closed_inside(&apart, on_outline));
    assert!(result.is_err(), "displaced apart, the border opens");
}

#[test]
fn a_primitive_without_height_on_the_border_is_reported() {
    let mut primitives = vec![square(0.0, 0, 0), square(1.0, 1, 1)];
    let mut heights = MaterialHeights::default();
    heights
        .sources
        .insert(0, bytes_source("flat", png(4, |_, _| 0.75), 0.1, 0.5));
    let options = DisplaceOptions {
        edge_length: 0.5,
        max_triangles: 1 << 20,
        height_override: None,
    };
    let report = displace_primitives(&mut primitives, &heights, &options).unwrap();
    assert_eq!(report["without_height"][0]["primitive"], 1);
    assert_eq!(report["warnings"][0]["kind"], "open_border");
    assert_eq!(report["warnings"][0]["positions"], 2);
}

#[test]
fn near_equal_copies_of_a_position_weld() {
    // As the UV seam test, but the right square's copies of the shared edge
    // are off by float rounding (2e-7 on a 2 m mesh, under the millionth of
    // its size the weld allows): they still move together and the seam stays
    // closed.
    let n = [0.0, 0.0, 1.0];
    let off = 2e-7;
    let mut seam = primitive(
        vec![
            vertex([0.0, 0.0, 0.0], n, [0.0, 0.0]),
            vertex([1.0, 0.0, 0.0], n, [1.0, 0.0]),
            vertex([1.0, 1.0, 0.0], n, [1.0, 1.0]),
            vertex([1.0 + off, 0.0, off], n, [0.0, 0.0]),
            vertex([2.0, 0.0, 0.0], n, [1.0, 0.0]),
            vertex([1.0 - off, 1.0 + off, 0.0], n, [0.0, 1.0]),
            vertex([2.0, 1.0, 0.0], n, [1.0, 1.0]),
            vertex([0.0, 1.0, 0.0], n, [0.0, 1.0]),
        ],
        vec![0, 1, 2, 0, 2, 7, 3, 4, 5, 5, 4, 6],
    );
    let ramp = HeightField::from_fn(64, 1, [Wrap::Clamp; 2], |u, _| u);
    let stats = displace_primitive(&mut seam, &ramp, &params(1.0, 0.0), 0.25, 1 << 16).unwrap();
    let on_outline = |p: [f32; 3]| p[0] == 0.0 || p[0] == 2.0 || p[1] == 0.0 || p[1] == 1.0;
    assert_closed_inside(std::slice::from_ref(&seam), on_outline);
    // One position per place: the copies were snapped onto one point.
    let mut places = std::collections::HashSet::new();
    for vertex in &seam.vertices {
        places.insert([vertex.position[0].to_bits(), vertex.position[1].to_bits()]);
    }
    assert_eq!(places.len() as u64, stats.welded_positions);

    // Points a millimetre apart are not one position.
    let mut apart = primitive(
        vec![
            vertex([0.0, 0.0, 0.0], n, [0.0, 0.0]),
            vertex([1.0, 0.0, 0.0], n, [1.0, 0.0]),
            vertex([1.0, 1.0, 0.0], n, [1.0, 1.0]),
            vertex([1.001, 0.0, 0.0], n, [0.0, 0.0]),
            vertex([2.0, 0.0, 0.0], n, [1.0, 0.0]),
            vertex([1.001, 1.0, 0.0], n, [0.0, 1.0]),
        ],
        vec![0, 1, 2, 3, 4, 5],
    );
    let stats = displace_primitive(&mut apart, &ramp, &params(1.0, 0.0), 10.0, 1 << 16).unwrap();
    assert_eq!(stats.welded_positions, 6);
}

/// A glTF document for `material_height_source`, with one texture on image 0.
fn height_document(image_uri: &str, height_texture: serde_json::Value) -> gltf::Document {
    let document = json!({
        "asset": { "version": "2.0" },
        "images": [{ "uri": image_uri }],
        "samplers": [{ "wrapS": 10497, "wrapT": 33071 }],
        "textures": [{ "source": 0, "sampler": 0 }],
        "materials": [{
            "normalTexture": { "index": 0 },
            "extras": { "BLOOM_displacement": {
                "heightTexture": height_texture, "scale": 0.1
            }}
        }]
    });
    gltf::Gltf::from_slice(document.to_string().as_bytes())
        .unwrap()
        .document
}

#[test]
fn khr_texture_transform_on_the_height_texture_is_applied() {
    let document = height_document(
        "height.png",
        json!({ "index": 0, "texCoord": 0, "extensions": { "KHR_texture_transform": {
            "offset": [0.25, 0.0], "rotation": 0.5, "scale": [2.0, 3.0], "texCoord": 1
        }}}),
    );
    let material = document.materials().next().unwrap();
    let source = material_height_source(&document, &material, &[], None)
        .unwrap()
        .unwrap();
    let transform = source.transform.expect("the transform is read");
    assert_eq!(source.tex_coord, 1, "the extension's texCoord wins");
    assert_eq!(source.wrap, [Wrap::Repeat, Wrap::Clamp]);
    // glTF: T * R * S, R = [cos sin; -sin cos] (as the engine's affine rows).
    let (s, c) = 0.5f32.sin_cos();
    let at = transform.apply([0.1, 0.2]);
    let expected = [c * 0.2 + s * 0.6 + 0.25, -s * 0.2 + c * 0.6];
    assert!((at[0] - expected[0]).abs() < 1e-6 && (at[1] - expected[1]).abs() < 1e-6);
    assert_eq!(
        source.uv([9.0, 9.0], [0.1, 0.2]),
        at,
        "read from TEXCOORD_1"
    );

    // Displaced through it, a plane reads the height where the transform
    // points: an offset of a quarter turns sin into cos.
    let f = |u: f32, _: f32| 0.5 + 0.4 * (TAU * u).sin();
    let field = HeightField::from_fn(1024, 4, [Wrap::Repeat; 2], f);
    let mut shifted = params(0.1, 0.5);
    shifted.transform = Some(UvTransform {
        offset: [0.25, 0.0],
        rotation: 0.0,
        scale: [1.0, 1.0],
    });
    let mut plane = plane();
    displace_primitive(&mut plane, &field, &shifted, 0.05, 1 << 20).unwrap();
    for vertex in &plane.vertices {
        let [x, _, z] = vertex.position;
        let expected = 0.1 * 0.4 * (TAU * x).cos();
        assert!((z - expected).abs() < 1e-4, "x {x}: {z} against {expected}");
    }
}

#[test]
fn a_data_uri_height_map_is_decoded() {
    let bytes = ramp_png();
    let uri = format!("data:image/png;base64,{}", base64(&bytes));
    let document = height_document(&uri, json!({ "index": 0 }));
    let material = document.materials().next().unwrap();
    let source = material_height_source(&document, &material, &[], None)
        .unwrap()
        .unwrap();
    match &source.image {
        HeightImage::Bytes { bytes: decoded, .. } => assert_eq!(decoded, &bytes),
        other => panic!("{other:?}"),
    }
    // Every padding length, and what is refused.
    for text in ["", "f", "fo", "foo", "foob", "fooba", "foobar"] {
        let uri = format!(
            "data:application/octet-stream;base64,{}",
            base64(text.as_bytes())
        );
        assert_eq!(
            crate::displace_source::decode_data_uri(&uri).unwrap(),
            text.as_bytes()
        );
    }
    for bad in [
        "data:image/png,plain",
        "data:image/png;base64,Zm9v!",
        "data:image/png;base64",
    ] {
        assert!(
            crate::displace_source::decode_data_uri(bad).is_err(),
            "{bad}"
        );
    }

    // End to end: a plane whose height map is a data URI cooks as the file
    // version does, and the normal map beside the height is warned about.
    let directory = temporary_directory("displace-data-uri");
    let (gltf, _) = write_plane_gltf(
        &directory,
        json!([{ "uri": uri }]),
        json!({
            "normalTexture": { "index": 0 },
            "extras": { "BLOOM_displacement": {
                "heightTexture": { "index": 0 }, "scale": 0.2, "midpoint": 0.0
            }}
        }),
    );
    let report = cook_geometry_command(
        &gltf,
        &directory.join("out.bgeo"),
        &flags(&["--displace", "0.1"]),
    )
    .unwrap();
    let report: serde_json::Value = serde_json::from_str(&report).unwrap();
    let displaced = &report["displacement"]["displaced"][0];
    assert_eq!(displaced["height_map"], "texture 0 (data URI)");
    let max_offset = displaced["max_offset"].as_f64().unwrap();
    assert!(
        (max_offset - 0.2 * 255.5 / 256.0).abs() < 1e-3,
        "{max_offset}"
    );
    assert_eq!(
        report["displacement"]["warnings"][0]["kind"],
        "normal_map_with_height"
    );
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn geometry_store_rebuilds_when_a_height_changes_and_reuses_it_when_not() {
    use crate::asset_store::store_geometry_command;
    let directory = temporary_directory("displace-store");
    let store = directory.join("store");
    std::fs::write(directory.join("height.png"), ramp_png()).unwrap();
    std::fs::write(directory.join("other.png"), png(256, |u, _| 1.0 - u)).unwrap();
    let material = |scale: f64| {
        json!({ "extras": { "BLOOM_displacement": {
            "heightTexture": { "index": 0 }, "scale": scale, "midpoint": 0.0
        }}})
    };
    let (gltf, _) = write_plane_gltf(&directory, json!([{ "uri": "height.png" }]), material(0.2));
    let store_it = |extra: &[&str]| -> serde_json::Value {
        let mut list = vec!["--displace", "0.1"];
        list.extend_from_slice(extra);
        let report = store_geometry_command("tests/plane", &gltf, &store, &flags(&list)).unwrap();
        serde_json::from_str(&report).unwrap()
    };
    let first = store_it(&[]);
    assert_eq!(first["cache"], "miss");
    let again = store_it(&[]);
    assert_eq!(
        again["cache"], "hit",
        "nothing changed: the store is reused"
    );
    assert_eq!(again["build_key_sha256"], first["build_key_sha256"]);
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(store.join("manifests/tests/plane.json")).unwrap())
            .unwrap();
    assert_eq!(manifest["dependencies"][1]["kind"], "height-map");
    assert_eq!(
        manifest["settings"]["displacement"]["heights"][0]["image_sha256"],
        hex_sha256(&ramp_png())
    );
    let inspection = crate::asset_store::inspect_asset_command("tests/plane", &store, &[]).unwrap();
    let inspection: serde_json::Value = serde_json::from_str(&inspection).unwrap();
    assert_eq!(inspection["validation"], "pass");

    // A new height map under the same name rebuilds.
    std::fs::write(directory.join("height.png"), png(256, |u, _| 1.0 - u)).unwrap();
    let new_map = store_it(&[]);
    assert_eq!(new_map["cache"], "miss");
    assert_ne!(new_map["artifact"]["sha256"], first["artifact"]["sha256"]);
    assert_eq!(store_it(&[])["cache"], "hit");

    // A new scale in the material rebuilds (and the source closure changes).
    write_plane_gltf(&directory, json!([{ "uri": "height.png" }]), material(0.3));
    assert_eq!(store_it(&[])["cache"], "miss");
    assert_eq!(store_it(&[])["cache"], "hit");

    // From the command line: the scale, the midpoint, the wrap, the UV set,
    // the edge length and the map each rebuild; the same flags again reuse.
    let map = directory.join("other.png");
    let map = map.to_str().unwrap();
    let base = ["--height-map", map, "--height-scale", "0.1"];
    let with = |extra: &[&'static str]| {
        let mut list = base.to_vec();
        list.extend_from_slice(extra);
        list
    };
    let mut keys = std::collections::HashSet::new();
    for extra in [
        &[][..],
        &["--height-midpoint", "0.25"][..],
        &["--height-wrap", "mirror"][..],
        &["--height-uv", "1"][..],
    ] {
        let list = with(extra);
        let report = store_it(&list);
        assert_eq!(report["cache"], "miss", "{extra:?}");
        assert_eq!(store_it(&list)["cache"], "hit", "{extra:?}");
        assert!(keys.insert(report["build_key_sha256"].to_string()));
    }
    let scaled = ["--height-map", map, "--height-scale", "0.2"];
    assert_eq!(store_it(&scaled)["cache"], "miss");
    assert_eq!(store_it(&scaled)["cache"], "hit");
    let mut list = vec!["--displace", "0.2"];
    list.extend_from_slice(&scaled);
    let report = store_geometry_command("tests/plane", &gltf, &store, &flags(&list)).unwrap();
    let report: serde_json::Value = serde_json::from_str(&report).unwrap();
    assert_eq!(report["cache"], "miss", "the edge length is in the key");
    std::fs::remove_dir_all(&directory).unwrap();
}

fn hex_sha256(bytes: &[u8]) -> String {
    crate::geometry_format::hex_hash(crate::geometry_format::sha256(bytes))
}
