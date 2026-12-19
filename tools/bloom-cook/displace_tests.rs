use super::*;
use crate::geometry_cook::cook_geometry_command;
use std::collections::HashMap;
use std::f32::consts::TAU;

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

/// A plane glTF whose material names a height map in its extras, written as
/// files: the cooked archive loads through the runtime's virtual-geometry
/// loader, routes against the model as the engine loads it, and its decoded
/// clusters are the displaced surface.
#[test]
fn a_material_height_map_cooks_into_an_archive_the_runtime_loads() {
    let directory = std::env::temp_dir().join(format!(
        "bloom-cook-displace-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&directory).unwrap();
    // Height: a ramp in U, 16-bit, clamped.
    let size = 256u32;
    let image = image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::from_fn(size, size, |x, _| {
        image::Luma([((x as f32 + 0.5) / size as f32 * 65535.0).round() as u16])
    });
    image.save(directory.join("height.png")).unwrap();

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
        "images": [{ "uri": "height.png" }],
        "samplers": [{ "wrapS": 33071, "wrapT": 33071 }],
        "textures": [{ "source": 0, "sampler": 0 }],
        "materials": [{ "extras": { "BLOOM_displacement": {
            "heightTexture": { "index": 0 }, "scale": 0.2, "midpoint": 0.0
        }}}],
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
    let flags = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();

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
