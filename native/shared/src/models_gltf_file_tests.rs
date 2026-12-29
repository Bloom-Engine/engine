//! One small file for each thing the importer follows beyond plain triangles with linear keys. The
//! files are built here.

use super::*;

#[derive(Default)]
struct File {
    data: Vec<u8>,
    views: Vec<String>,
    accessors: Vec<String>,
    /// JSON after the first buffer's, with its comma.
    more_buffers: String,
}

impl File {
    fn add(
        &mut self,
        bytes: Vec<u8>,
        component: u32,
        kind: &str,
        count: usize,
        more: &str,
    ) -> usize {
        let offset = self.data.len();
        self.views.push(format!(
            r#"{{"buffer":0,"byteOffset":{offset},"byteLength":{}}}"#,
            bytes.len()
        ));
        self.data.extend(bytes);
        while self.data.len() % 4 != 0 {
            self.data.push(0);
        }
        self.accessors.push(format!(
            r#"{{"bufferView":{},"componentType":{component},"count":{count},"type":"{kind}"{more}}}"#,
            self.views.len() - 1
        ));
        self.accessors.len() - 1
    }

    fn floats<const N: usize>(&mut self, values: &[[f32; N]]) -> usize {
        let kind = ["", "SCALAR", "VEC2", "VEC3", "VEC4"][N];
        let bound = |pick: fn(f32, f32) -> f32| {
            let all: [f32; N] =
                std::array::from_fn(|i| values.iter().map(|value| value[i]).reduce(pick).unwrap());
            all.map(|x| x.to_string()).join(",")
        };
        let bounds = format!(
            r#","min":[{}],"max":[{}]"#,
            bound(f32::min),
            bound(f32::max)
        );
        let bytes = values
            .iter()
            .flatten()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        self.add(bytes, 5126, kind, values.len(), &bounds)
    }

    fn indices(&mut self, values: &[u16]) -> usize {
        let bytes = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.add(bytes, 5123, "SCALAR", values.len(), "")
    }

    fn bones(&mut self, values: &[[u16; 4]]) -> usize {
        let bytes = values
            .iter()
            .flatten()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        self.add(bytes, 5123, "VEC4", values.len(), "")
    }

    /// The file as a GLB; `rest`: its meshes, nodes and so on.
    fn glb(&self, rest: &str) -> Vec<u8> {
        let mut json = format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{}}}{}],"bufferViews":[{}],"accessors":[{}],{rest}}}"#,
            self.data.len(),
            self.more_buffers,
            self.views.join(","),
            self.accessors.join(","),
        )
        .into_bytes();
        while json.len() % 4 != 0 {
            json.push(b' ');
        }
        let total = 12 + 8 + json.len() + 8 + self.data.len();
        let mut out = b"glTF".to_vec();
        out.extend(2_u32.to_le_bytes());
        out.extend((total as u32).to_le_bytes());
        out.extend((json.len() as u32).to_le_bytes());
        out.extend(b"JSON");
        out.extend(json);
        out.extend((self.data.len() as u32).to_le_bytes());
        out.extend(b"BIN\0");
        out.extend(&self.data);
        out
    }
}

/// The file through the loader without a renderer and through the one that stages textures.
fn loaded(glb: &[u8]) -> [ModelData; 2] {
    [
        load_gltf(glb).expect("plain load"),
        load_gltf_staged(glb).expect("staged load").model,
    ]
}

/// A roof of two triangles that share the edge 0-2: one faces +z, the other +x.
const ROOF: [[f32; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 0.0, -1.0],
];
const ROOF_TRIANGLES: [u16; 6] = [0, 1, 2, 0, 2, 3];

#[test]
fn a_mesh_without_normals_is_lit_flat() {
    let mut file = File::default();
    let positions = file.floats(&ROOF);
    let places = file.floats(&[[0.0, 0.0], [0.25, 0.0], [0.5, 0.0], [0.75, 0.0]]);
    let tangents = file.floats(&[[1.0, 0.0, 0.0, 1.0]; 4]);
    let indices = file.indices(&ROOF_TRIANGLES);
    // (the shape key moves vertex 2, a corner of both triangles)
    let key = file.floats(&[[0.0; 3], [0.0; 3], [0.0, 0.5, 0.0], [0.0; 3]]);
    let glb = file.glb(&format!(
        r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{positions},"TEXCOORD_0":{places},"TANGENT":{tangents}}},
            "indices":{indices},"targets":[{{"POSITION":{key}}}]}}]}}]"#
    ));
    for model in loaded(&glb) {
        let mesh = &model.meshes[0];
        assert_eq!(mesh.indices, [0, 1, 2, 3, 4, 5]);
        for (corner, vertex) in mesh.vertices.to_vertices().iter().enumerate() {
            let from = usize::from(ROOF_TRIANGLES[corner]);
            assert_eq!(vertex.position, ROOF[from]);
            assert_eq!(vertex.uv, [from as f32 * 0.25, 0.0]);
            assert_eq!(vertex.tangent, [0.0; 4]);
            let faces = if corner < 3 {
                [0.0, 0.0, 1.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            assert_eq!(vertex.normal, faces, "corner {corner}");
        }
        let morph = mesh.morph.as_ref().expect("the shape key is kept");
        for corner in 0..6 {
            let moved = morph.position_offset(corner, &[1.0])[1];
            let wanted = if ROOF_TRIANGLES[corner] == 2 {
                0.5
            } else {
                0.0
            };
            assert!((moved - wanted).abs() < 1e-3, "corner {corner}: {moved}");
        }
    }
}

#[test]
fn a_mesh_with_normals_keeps_its_vertices() {
    let mut file = File::default();
    let positions = file.floats(&ROOF);
    let normals = file.floats(&[[0.0, 1.0, 0.0]; 4]);
    let indices = file.indices(&ROOF_TRIANGLES);
    let glb = file.glb(&format!(
        r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{positions},"NORMAL":{normals}}},"indices":{indices}}}]}}]"#
    ));
    for model in loaded(&glb) {
        assert_eq!(model.meshes[0].vertices.len(), 4);
        assert_eq!(model.meshes[0].indices, [0, 1, 2, 0, 2, 3]);
    }
}

#[test]
fn strips_and_fans_become_triangles_and_lines_are_not_drawn() {
    use gltf::mesh::Mode;
    let triangles = |mode| primitive::triangles(mode, vec![0, 1, 2, 3, 4]);
    let strip: &[u32] = &[0, 1, 2, 1, 3, 2, 2, 3, 4];
    let fan: &[u32] = &[1, 2, 0, 2, 3, 0, 3, 4, 0];
    assert_eq!(triangles(Mode::TriangleStrip).as_deref(), Some(strip));
    assert_eq!(triangles(Mode::TriangleFan).as_deref(), Some(fan));
    assert_eq!(triangles(Mode::Lines), None);

    let mut file = File::default();
    let positions = file.floats(&ROOF);
    let normals = file.floats(&[[0.0, 1.0, 0.0]; 4]);
    let parts: Vec<String> = [1, 5, 0]
        .iter()
        .map(|mode| {
            format!(
                r#"{{"attributes":{{"POSITION":{positions},"NORMAL":{normals}}},"mode":{mode}}}"#
            )
        })
        .collect();
    let glb = file.glb(&format!(
        r#""meshes":[{{"primitives":[{}]}}]"#,
        parts.join(",")
    ));
    for model in loaded(&glb) {
        assert_eq!(model.meshes.len(), 1, "the lines and points are left out");
        assert_eq!(model.meshes[0].indices, [0, 1, 2, 1, 3, 2]);
    }
}

#[test]
fn the_four_strongest_of_more_bones_move_a_vertex() {
    let mut file = File::default();
    let positions = file.floats(&ROOF[..3]);
    let normals = file.floats(&[[0.0, 0.0, 1.0]; 3]);
    let first = file.bones(&[[0, 1, 2, 3]; 3]);
    let first_weights = file.floats(&[
        [0.1, 0.2, 0.05, 0.15],
        [0.4, 0.3, 0.2, 0.1],
        [0.25, 0.25, 0.25, 0.25],
    ]);
    let second = file.bones(&[[4, 5, 0, 0]; 3]);
    let second_weights = file.floats(&[[0.3, 0.2, 0.0, 0.0], [0.0; 4], [0.0; 4]]);
    let glb = file.glb(&format!(
        r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{positions},"NORMAL":{normals},
            "JOINTS_0":{first},"WEIGHTS_0":{first_weights},"JOINTS_1":{second},"WEIGHTS_1":{second_weights}}}}}]}}]"#
    ));
    for model in loaded(&glb) {
        let vertices = model.meshes[0].vertices.to_vertices();
        // 0.3, 0.2, 0.2 and 0.15 of bones 4, 1, 5 and 3, scaled to sum to 1
        assert_eq!(vertices[0].joints, [4.0, 1.0, 5.0, 3.0]);
        for (weight, wanted) in vertices[0].weights.iter().zip([0.3, 0.2, 0.2, 0.15]) {
            assert!((weight - wanted / 0.85).abs() < 1e-5, "{weight}");
        }
        // Four bones are enough: as written.
        assert_eq!(vertices[1].joints, [0.0, 1.0, 2.0, 3.0]);
        assert_eq!(vertices[1].weights, [0.4, 0.3, 0.2, 0.1]);
    }
}

#[test]
fn a_bone_follows_curves_steps_and_integer_keys() {
    let mut file = File::default();
    let three = file.floats(&[[0.0], [1.0], [2.0]]);
    let two = file.floats(&[[0.0], [2.0]]);
    // Slope, value, slope: from 0 to 8 with both ends flat. A quarter of the way it is 5/32 there.
    let curve = file.floats(&[
        [0.0; 3],
        [0.0; 3],
        [0.0; 3],
        [0.0; 3],
        [8.0, 0.0, 0.0],
        [0.0; 3],
    ]);
    let turns: [[i16; 4]; 3] = [[0, 0, 0, 32767], [32767, 0, 0, 0], [0, 32767, 0, 0]];
    let bytes = turns
        .iter()
        .flatten()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let turns = file.add(bytes, 5122, "VEC4", 3, r#","normalized":true"#);
    let sizes = file.floats(&[[1.0; 3], [3.0; 3]]);
    let glb = file.glb(&format!(
        r#""nodes":[{{"name":"Hip"}}],"skins":[{{"joints":[0]}}],
        "animations":[{{"samplers":[
            {{"input":{two},"output":{curve},"interpolation":"CUBICSPLINE"}},
            {{"input":{three},"output":{turns},"interpolation":"STEP"}},
            {{"input":{two},"output":{sizes}}}],
          "channels":[{{"sampler":0,"target":{{"node":0,"path":"translation"}}}},
                      {{"sampler":1,"target":{{"node":0,"path":"rotation"}}}},
                      {{"sampler":2,"target":{{"node":0,"path":"scale"}}}}]}}]"#
    ));
    let animation = load_gltf_animation(&glb).expect("animation");
    let clip = &animation.animations[0];
    assert_eq!(clip.duration, 2.0);
    let channel = &clip.channels[0];

    let at = |time: f32| {
        let next = channel.timestamps.partition_point(|key| *key <= time);
        let (a, b) = (channel.timestamps[next - 1], channel.timestamps[next]);
        let t = (time - a) / (b - a);
        channel.translations[next - 1][0] * (1.0 - t) + channel.translations[next][0] * t
    };
    assert_eq!(channel.timestamps.len(), channel.translations.len());
    for (time, wanted) in [
        (0.5, 8.0 * 5.0 / 32.0),
        (1.0, 4.0),
        (1.5, 8.0 * 27.0 / 32.0),
    ] {
        assert!((at(time) - wanted).abs() < 2e-3, "{time}: {}", at(time));
    }

    assert_eq!(channel.rotation_timestamps, [0.0, 1.0, 1.0, 2.0, 2.0]);
    let (still, x, y) = (
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    );
    assert_eq!(channel.rotations, [still, still, x, x, y]);
    assert_eq!(channel.scale_timestamps, [0.0, 2.0]);
    assert_eq!(channel.scales, [[1.0; 3], [3.0; 3]]);
}

/// A bone that turns at more keys than it moves: its movement was read at the turn's times.
#[test]
fn movement_is_read_at_its_own_times() {
    let mut file = File::default();
    let three = file.floats(&[[0.0], [0.5], [2.0]]);
    let two = file.floats(&[[0.0], [2.0]]);
    let moves = file.floats(&[[0.0; 3], [2.0, 0.0, 0.0]]);
    let turns = file.floats(&[[0.0, 0.0, 0.0, 1.0]; 3]);
    let glb = file.glb(&format!(
        r#""nodes":[{{"name":"Hip"}}],"skins":[{{"joints":[0]}}],
        "animations":[{{"samplers":[{{"input":{two},"output":{moves}}},{{"input":{three},"output":{turns}}}],
          "channels":[{{"sampler":0,"target":{{"node":0,"path":"translation"}}}},
                      {{"sampler":1,"target":{{"node":0,"path":"rotation"}}}}]}}]"#
    ));
    let animation = load_gltf_animation(&glb).expect("animation");
    let channel = &animation.animations[0].channels[0];
    assert_eq!(channel.timestamps, [0.0, 2.0]);
    assert_eq!(channel.rotation_timestamps, [0.0, 0.5, 2.0]);
}

#[test]
fn a_straight_curve_needs_no_keys_between() {
    let flat = [0.0, 5.0, 0.0, 0.0, 5.0, 0.0];
    let curve = gltf::animation::Interpolation::CubicSpline;
    let (times, values) = keys::straight::<1>(vec![0.0, 9.0], &flat, curve, false);
    assert_eq!(times, [0.0, 9.0]);
    assert_eq!(values, [[5.0], [5.0]]);
}

fn triangle_with(rest: &str) -> Vec<u8> {
    let mut file = File::default();
    let positions = file.floats(&ROOF[..3]);
    file.glb(&format!(
        r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{positions}}},"material":0}}]}}],{rest}"#
    ))
}

#[test]
fn a_lamp_gives_off_its_strength() {
    let lamp = |strength: &str| {
        let glb = triangle_with(&format!(
            r#""extensionsUsed":["KHR_materials_emissive_strength"],
            "extensionsRequired":["KHR_materials_emissive_strength"],
            "materials":[{{"emissiveFactor":[1.0,0.5,0.0],
                "extensions":{{"KHR_materials_emissive_strength":{{{strength}}}}}}}]"#
        ));
        load_gltf_staged(&glb).expect("loads").model.meshes[0].emissive_factor
    };
    assert_eq!(lamp(r#""emissiveStrength":10.0"#), [10.0, 5.0, 0.0]);
    assert_eq!(lamp(""), [1.0, 0.5, 0.0]);
}

#[test]
fn a_strength_that_is_not_honoured_reads_as_1() {
    let glb = triangle_with(
        r#""extensionsUsed":["KHR_materials_emissive_strength"],
        "materials":[{"name":"Lamp","emissiveFactor":[1.0,1.0,1.0],
            "extensions":{"KHR_materials_emissive_strength":{"emissiveStrength":6.0}}}]"#,
    );
    let load = |on: bool| {
        crate::models::set_emissive_strength_honoured(on);
        let mesh = load_gltf_staged(&glb)
            .expect("loads")
            .model
            .meshes
            .remove(0);
        let gltf = gltf::Gltf::from_slice(&glb).expect("parses");
        let report = super::report::ignored_parts(&gltf);
        (
            mesh.emissive_factor[0],
            mesh.texture_params.emissive_strength,
            report,
        )
    };
    let (dim, strength, report) = load(false);
    assert_eq!((dim, strength), (1.0, 6.0));
    assert_eq!(
        report,
        ["KHR_materials_emissive_strength in material \"Lamp\" \
          (not honoured: setEmissiveStrengthHonoured(false))"]
    );
    let (bright, strength, report) = load(true);
    assert_eq!((bright, strength), (6.0, 6.0));
    assert!(report.is_empty(), "{report:?}");
}

#[test]
fn a_diffuse_map_keeps_its_transform() {
    let map = r#"{"index":0,"extensions":{"KHR_texture_transform":{"offset":[0.25,0.5],"scale":[2.0,3.0]}}}"#;
    let params = |material: String| {
        let glb = triangle_with(&format!(
            r#""images":[{{"uri":"not_there.png"}}],"textures":[{{"source":0}}],
            "extensionsUsed":["KHR_texture_transform","KHR_materials_pbrSpecularGlossiness"],
            "materials":[{material}]"#
        ));
        load_gltf_staged(&glb).expect("loads").model.meshes[0].texture_params
    };
    let metal = params(format!(
        r#"{{"pbrMetallicRoughness":{{"baseColorTexture":{map}}}}}"#
    ));
    let gloss = params(format!(
        r#"{{"extensions":{{"KHR_materials_pbrSpecularGlossiness":{{"diffuseTexture":{map}}}}}}}"#
    ));
    assert_eq!(gloss.transforms[0], metal.transforms[0]);
    assert_ne!(gloss.transforms[0], Default::default());
}

#[test]
fn required_extensions_are_accepted_when_they_are_read() {
    let load = |extension: &str| {
        load_gltf(&triangle_with(&format!(
            r#""extensionsUsed":["{extension}"],"extensionsRequired":["{extension}"],"materials":[{{}}]"#
        )))
    };
    for extension in [
        "KHR_materials_anisotropy",
        "KHR_materials_clearcoat",
        "KHR_materials_emissive_strength",
        "KHR_materials_ior",
        "KHR_materials_iridescence",
        "KHR_materials_pbrSpecularGlossiness",
        "KHR_materials_sheen",
        "KHR_materials_specular",
        "KHR_materials_transmission",
        "KHR_materials_volume",
        "KHR_texture_transform",
    ] {
        assert!(load(extension).is_some(), "{extension}");
    }
    assert!(load("KHR_draco_mesh_compression").is_none());
    assert!(load("VENDOR_KHR_materials_sheen").is_none());
}

#[test]
fn pictures_that_are_not_there_are_named() {
    let gltf = gltf::Gltf::from_slice(
        br#"{"asset":{"version":"2.0"},
        "images":[{"uri":"wall.png"},{"uri":"data:image/png;base64,AAAA","name":"Broken"},
                  {"uri":"good.png"},{"uri":"unused.png"}],
        "textures":[{"source":0},{"source":1},{"source":2}]}"#,
    )
    .unwrap();
    assert_eq!(
        report::picture_parts(&gltf, &[0, 0, 7, 0], None),
        [
            "missing pictures in wall.png (white instead)",
            "pictures that cannot be decoded in image \"Broken\" (white instead)",
        ]
    );
}

/// A picture in a GLB's binary chunk is left there by the load that refers to pictures; one in a buffer
/// beside the file is not taken from the same place in the chunk.
#[test]
fn a_picture_in_a_buffer_beside_the_glb_is_read_from_there() {
    let texels: Vec<u8> = (0..16)
        .map(|i| if i % 4 == 3 { 255 } else { i * 9 })
        .collect();
    let mut png = std::io::Cursor::new(Vec::new());
    image::RgbaImage::from_raw(2, 2, texels.clone())
        .unwrap()
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    let png = png.into_inner();
    let dir = std::env::temp_dir().join(format!("bloom-picture-buffer-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("picture.bin"), &png).unwrap();
    let staged = |buffer: usize| {
        let mut file = File::default();
        let positions = file.floats(&ROOF[..3]);
        let offset = if buffer == 0 { file.data.len() } else { 0 };
        file.data.extend(&png);
        while file.data.len() % 4 != 0 {
            file.data.push(0);
        }
        file.views.push(format!(
            r#"{{"buffer":{buffer},"byteOffset":{offset},"byteLength":{}}}"#,
            png.len()
        ));
        file.more_buffers = format!(r#",{{"uri":"picture.bin","byteLength":{}}}"#, png.len());
        let glb = file.glb(&format!(
            r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{positions}}},"material":0}}]}}],
            "materials":[{{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}}}}}}],
            "textures":[{{"source":0}}],"images":[{{"bufferView":1,"mimeType":"image/png"}}]"#
        ));
        let mut textures = load_gltf_staged_referenced(&glb, &dir.join("model.glb"))
            .expect("staged load")
            .textures;
        assert_eq!(textures.len(), 1);
        let source = textures[0].source.take();
        if let Some(source) = &source {
            let from = source.offset as usize;
            assert_eq!(glb[from..from + source.length as usize], png);
        }
        (source.is_some(), std::mem::take(&mut textures[0].data))
    };
    assert_eq!(staged(0), (true, Vec::new()));
    assert_eq!(staged(1), (false, texels));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_buffer_view_past_its_buffer_has_no_bytes() {
    let gltf = gltf::Gltf::from_slice_without_validation(
        br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":4},{"byteLength":4}],"bufferViews":[
        {"buffer":0,"byteOffset":1,"byteLength":3},
        {"buffer":0,"byteOffset":1,"byteLength":4},
        {"buffer":0,"byteOffset":5,"byteLength":1},
        {"buffer":0,"byteOffset":18446744073709551615,"byteLength":2},
        {"buffer":1,"byteLength":1}]}"#,
    )
    .unwrap();
    let buffers = [Cow::Borrowed(&[1_u8, 2, 3, 4][..])];
    let found: Vec<_> = gltf
        .views()
        .map(|view| view_bytes(&buffers, &view))
        .collect();
    assert_eq!(found, [Some(&[2_u8, 3, 4][..]), None, None, None, None]);
}

/// Column-major 4x4 matrices as a MAT4 accessor.
fn matrices(file: &mut File, values: &[[[f32; 4]; 4]]) -> usize {
    let bytes = values
        .iter()
        .flatten()
        .flatten()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    file.add(bytes, 5126, "MAT4", values.len(), "")
}

fn near(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> bool {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .all(|(x, y)| (x - y).abs() < 1e-4)
}

fn posed(animation: &mut ModelAnimation, time: f32) {
    let skeleton = Arc::clone(animation.skeleton.as_ref().expect("a skeleton"));
    let pose = sample_local_pose(&skeleton, &animation.animations[0], time, true);
    animation.apply_pose(&pose);
}

fn joint_named(animation: &ModelAnimation, name: &str) -> usize {
    let skeleton = animation.skeleton.as_ref().expect("a skeleton");
    let found: Vec<usize> = (0..skeleton.joints.len())
        .filter(|&j| skeleton.joints[j].name == name)
        .collect();
    assert_eq!(found.len(), 1, "{name}: {found:?}");
    found[0]
}

/// (a) A wheel on a frame turns a quarter round, and a sliding door moves: neither has a skin.
/// Their nodes become joints whose world matrix follows the clip, the frame's place included;
/// a node that moves and carries nothing does not.
#[test]
fn a_moving_node_with_a_mesh_is_a_joint_that_follows_the_clip() {
    let mut file = File::default();
    let positions = file.floats(&ROOF[..3]);
    let times = file.floats(&[[0.0], [1.0]]);
    let half = std::f32::consts::FRAC_1_SQRT_2;
    let turns = file.floats(&[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, half, half]]);
    let slides = file.floats(&[[0.0; 3], [0.0, 0.0, 3.0]]);
    let glb = file.glb(&format!(
        r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{positions}}}}}]}}],
        "nodes":[{{"name":"Frame","translation":[2,0,0],"children":[1]}},{{"name":"Wheel","mesh":0}},
                 {{"name":"Door","mesh":0}},{{"name":"Empty"}}],
        "scenes":[{{"nodes":[0,2,3]}}],"scene":0,
        "animations":[{{"samplers":[{{"input":{times},"output":{turns}}},{{"input":{times},"output":{slides}}}],
          "channels":[{{"sampler":0,"target":{{"node":1,"path":"rotation"}}}},
                      {{"sampler":1,"target":{{"node":2,"path":"translation"}}}},
                      {{"sampler":1,"target":{{"node":3,"path":"translation"}}}}]}}]"#
    ));
    let mut animation = load_gltf_animation(&glb).expect("animation");
    {
        let skeleton = animation.skeleton.as_ref().expect("a skeleton");
        let names: Vec<&str> = skeleton.joints.iter().map(|j| j.name.as_str()).collect();
        assert_eq!(
            names,
            ["Frame", "Wheel", "Door"],
            "the empty node is no joint"
        );
        assert_eq!(skeleton.rigid_from, 0);
        assert_eq!(skeleton.root_joints, [0, 2]);
    }
    let (wheel, door) = (
        joint_named(&animation, "Wheel"),
        joint_named(&animation, "Door"),
    );
    let place = |x: f32, z: f32, turned: bool| -> [[f32; 4]; 4] {
        let (c, s) = if turned { (0.0, 1.0) } else { (1.0, 0.0) };
        [
            [c, s, 0.0, 0.0],
            [-s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [x, 0.0, z, 1.0],
        ]
    };
    posed(&mut animation, 0.0);
    assert!(near(&animation.joint_world[wheel], &place(2.0, 0.0, false)));
    posed(&mut animation, 1.0);
    assert!(
        near(&animation.joint_world[wheel], &place(2.0, 0.0, true)),
        "{:?}",
        animation.joint_world[wheel]
    );
    assert!(
        near(&animation.joint_world[door], &place(0.0, 3.0, false)),
        "the door's slide is no root motion: {:?}",
        animation.joint_world[door]
    );
    // a rigid joint's skinning matrix is its world matrix
    assert!(near(
        &animation.joint_matrices[wheel],
        &animation.joint_world[wheel]
    ));
    // each placement knows its joint (models_gltf_skeleton.rs, mesh_joints): the scene places the
    // mesh twice, on the wheel and on the door (a file without a scene places it once, unmoved)
    for model in loaded(&glb) {
        assert_eq!(model.mesh_joints, [Some(wheel as u32), Some(door as u32)]);
    }
}

/// (b) Two skins share a bone with different inverse binds, and a third skin repeats the first's.
/// The bone gets a second entry with its own bind and the same movement; the second mesh's vertex
/// joints point at it; both deform as glTF says: the bone's world matrix times its skin's bind.
#[test]
fn two_skins_on_one_bone_each_keep_their_bind() {
    let mut file = File::default();
    let positions = file.floats(&ROOF[..3]);
    let bones = file.bones(&[[0, 0, 0, 0]; 3]);
    let weights = file.floats(&[[1.0, 0.0, 0.0, 0.0]; 3]);
    let identity = mat4_identity();
    let mut shifted = mat4_identity();
    shifted[3] = [-1.0, 0.0, 0.0, 1.0];
    let first_bind = matrices(&mut file, &[identity]);
    let second_bind = matrices(&mut file, &[shifted]);
    let times = file.floats(&[[0.0], [1.0]]);
    let lifts = file.floats(&[[0.0; 3], [0.0, 3.0, 0.0]]);
    let mesh = format!(
        r#"{{"primitives":[{{"attributes":{{"POSITION":{positions},"JOINTS_0":{bones},"WEIGHTS_0":{weights}}}}}]}}"#
    );
    let glb = file.glb(&format!(
        r#""meshes":[{mesh},{mesh}],
        "nodes":[{{"name":"Bone"}},{{"mesh":0,"skin":0}},{{"mesh":1,"skin":1}},{{"mesh":1,"skin":2}}],
        "skins":[{{"joints":[0],"inverseBindMatrices":{first_bind}}},
                 {{"joints":[0],"inverseBindMatrices":{second_bind}}},
                 {{"joints":[0],"inverseBindMatrices":{first_bind}}}],
        "animations":[{{"samplers":[{{"input":{times},"output":{lifts}}}],
          "channels":[{{"sampler":0,"target":{{"node":0,"path":"translation"}}}}]}}]"#
    ));
    let mut animation = load_gltf_animation(&glb).expect("animation");
    {
        let skeleton = animation.skeleton.as_ref().expect("a skeleton");
        assert_eq!(skeleton.joints.len(), 2, "one entry a bind, not a skin");
        assert!(near(&skeleton.joints[1].inverse_bind, &shifted));
        assert_eq!(skeleton.root_joints, [0, 1]);
    }
    // not root motion: the bone is no rigid joint, but (strip_root false) its lift is read
    let skeleton = Arc::clone(animation.skeleton.as_ref().unwrap());
    let pose = sample_local_pose(&skeleton, &animation.animations[0], 1.0, false);
    animation.apply_pose(&pose);
    let mut lifted = mat4_identity();
    lifted[3] = [0.0, 3.0, 0.0, 1.0];
    assert!(near(&animation.joint_world[0], &lifted));
    assert!(near(&animation.joint_world[1], &lifted), "the same bone");
    assert!(near(&animation.joint_matrices[0], &lifted));
    assert!(near(
        &animation.joint_matrices[1],
        &mat4_mul(&lifted, &shifted)
    ));
    for model in loaded(&glb) {
        let first = model.meshes[0].vertices.to_vertices();
        let second = model.meshes.last().unwrap().vertices.to_vertices();
        assert_eq!(first[0].joints, [0.0; 4]);
        assert_eq!(
            second[0].joints,
            [1.0, 1.0, 1.0, 1.0],
            "the second skin's bone"
        );
    }
}

/// (c) One skin, listed out of node order, and nothing else moving: the joints are as they were
/// (the skin's order, children in the file's order, a vertex's joints as written).
#[test]
fn one_skin_keeps_its_joint_numbers() {
    let mut file = File::default();
    let positions = file.floats(&ROOF[..3]);
    let bones = file.bones(&[[1, 0, 0, 0]; 3]);
    let weights = file.floats(&[[1.0, 0.0, 0.0, 0.0]; 3]);
    let glb = file.glb(&format!(
        r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{positions},"JOINTS_0":{bones},"WEIGHTS_0":{weights}}}}}]}}],
        "nodes":[{{"name":"Hip","children":[1,2]}},{{"name":"Left"}},{{"name":"Right"}},{{"mesh":0,"skin":0}},
                 {{"name":"Prop","mesh":0}}],
        "skins":[{{"joints":[2,0,1]}}]"#
    ));
    let animation = load_gltf_animation(&glb).expect("animation");
    let skeleton = animation.skeleton.as_ref().expect("a skeleton");
    let names: Vec<&str> = skeleton.joints.iter().map(|j| j.name.as_str()).collect();
    assert_eq!(
        names,
        ["Right", "Hip", "Left"],
        "a prop that does not move is no joint"
    );
    assert_eq!(skeleton.joints[1].children, [2, 0]);
    assert_eq!(skeleton.root_joints, [1]);
    assert_eq!(skeleton.rigid_from, 3);
    for model in loaded(&glb) {
        assert_eq!(
            model.meshes[0].vertices.to_vertices()[0].joints,
            [1.0, 0.0, 0.0, 0.0]
        );
    }
}

pub(crate) fn skin_lod_glb(explicit: Option<bool>) -> Vec<u8> {
    edit_skin_lod_glb(explicit, |_| {})
}

pub(crate) fn edit_skin_lod_glb(
    explicit: Option<bool>,
    edit: impl FnOnce(&mut serde_json::Value),
) -> Vec<u8> {
    use serde_json::json;
    let mut file = File::default();
    let bones = file.bones(&[[0; 4]; 3]);
    let weights = file.floats(&[[1.0, 0.0, 0.0, 0.0]; 3]);
    let delta = file.floats(&[[0., 0.1, 0.]; 3]);
    let mut triangle = |width: f32, material: usize| {
        let pos = file.floats(&[[0., 0., 0.], [width, 0., 0.], [0., 1., 0.]]);
        json!({"attributes":{"POSITION":pos, "JOINTS_0":bones,"WEIGHTS_0":weights},
            "targets":[{"POSITION":delta}], "material":material})
    };
    let mut root = json!({"children":[1,2,3,4]});
    if let Some(pairs) = explicit {
        let mut levels = json!([
            {"mesh":1,"from_m":5,"picture_px":100,"vfov_deg":90,"triangles":1},
            {"mesh":2,"from_m":10,"picture_px":100,"vfov_deg":90,"triangles":1}
        ]);
        if pairs {
            levels[0]["replaces"] = json!([[0, 1]]);
            levels[1]["replaces"] = json!([[0, 2]]);
        }
        root["extras"] = json!({"skin_lod":levels});
    }
    let mut parts = json!({
        "scene":0, "scenes":[{"nodes":[0]}],
        "nodes":[root,{"mesh":0,"skin":0},{"mesh":0,"skin":0},{"mesh":1,"skin":0},{"mesh":2,"skin":0}],
        "skins":[{"joints":[0]}],
        "materials":[{},{"extras":{"cloth":{"fabric":"linen","tile_m":1}}},{"alphaMode":"BLEND"}],
        "meshes":[
            {"primitives":[triangle(1.,0),triangle(2.,1),triangle(3.,0)]},
            {"primitives":[triangle(4.,2)]},
            {"primitives":[triangle(5.,1)]},
            {"primitives":[triangle(1.,0)]}
        ]
    });
    edit(&mut parts);
    let parts = parts.to_string();
    file.glb(&parts[1..parts.len() - 1])
}

#[test]
fn skin_lod_tags_repeated_placements_and_preserves_orphans() {
    use SkinLodPlacement::{Always, Only};
    for explicit in [None, Some(true), Some(false)] {
        for model in loaded(&skin_lod_glb(explicit)) {
            let Some(pairs) = explicit else {
                assert!(model.skin_lod.thresholds.is_empty());
                assert!(model.skin_lod.placements.is_empty());
                assert_eq!(model.bbox_max[0], 5.0);
                continue;
            };
            let third = if pairs { Only(0) } else { Always };
            assert_eq!(model.skin_lod.thresholds, [10., 5.]);
            assert_eq!(
                model.skin_lod.placements,
                [
                    Always,
                    Only(0),
                    third,
                    Always,
                    Only(0),
                    third,
                    Only(1),
                    Only(2),
                    Always
                ]
            );
            assert_eq!(model.bbox_max[0], 3.0);
        }
    }
}

fn reject_skin_lod(edit: impl FnOnce(&mut serde_json::Value)) {
    let bytes = edit_skin_lod_glb(Some(true), edit);
    assert!(load_gltf(&bytes).is_none());
    assert!(load_gltf_staged(&bytes).is_none());
}

#[test]
fn skin_lod_requires_drawable_level_meshes() {
    reject_skin_lod(|doc| doc["meshes"][1]["primitives"][0]["mode"] = 1.into());
}

#[test]
fn skin_lod_replacements_must_name_drawable_base_primitives() {
    for pair in [[0, 7], [1, 0], [2, 0]] {
        reject_skin_lod(|doc| {
            doc["nodes"][0]["extras"]["skin_lod"][0]["replaces"][0] = serde_json::json!(pair)
        });
    }
    reject_skin_lod(|doc| doc["meshes"][0]["primitives"][1]["mode"] = 1.into());
}

#[test]
fn skin_lod_thresholds_must_decrease_after_projection() {
    for height in [200, 400] {
        reject_skin_lod(|doc| {
            doc["nodes"][0]["extras"]["skin_lod"][1]["picture_px"] = height.into()
        });
    }
}

fn cor_fixture(flag: &str, stored: &[[f32; 3]]) -> Vec<u8> {
    let mut file = File::default();
    let pos = file.floats(&ROOF);
    let joints = file.bones(&[[0, 1, 0, 0]; 4]);
    let weights = file.floats(&[[0.5, 0.5, 0., 0.]; 4]);
    let indices = file.indices(&[0, 1, 2, 0, 2, 3]);
    let mut attribute = String::new();
    if !stored.is_empty() {
        let id = file.add(
            stored
                .iter()
                .flatten()
                .flat_map(|x| x.to_le_bytes())
                .collect(),
            5126,
            "VEC3",
            stored.len(),
            "",
        );
        attribute = format!(r#","_BLOOM_COR_CENTER":{id}"#);
    }
    file.glb(&format!(
        r#""meshes":[{{"primitives":[{{"indices":{indices},"attributes":{{
        "POSITION":{pos},"JOINTS_0":{joints},"WEIGHTS_0":{weights}{attribute}}}}}]}}],
        "skins":[{{"joints":[0,1]{flag}}},{{"joints":[1,0]}}],
        "nodes":[{{}},{{}},{{"mesh":0,"skin":0}},{{"mesh":0,"skin":1}}],
        "scenes":[{{"nodes":[0,1,2,3]}}]"#
    ))
}

const COR_ON: &str = r#","extras":{"bloomCenterOfRotation":true}"#;

#[test]
fn cor_opt_in_preserves_ordinary_bytes_and_skips_fallback() {
    cor::FALLBACKS.set(0);
    let plain = loaded(&cor_fixture("", &[]));
    for flag in [
        "",
        r#","extras":{"bloomCenterOfRotation":false}"#,
        r#","extras":{"bloomCenterOfRotation":"true"}"#,
    ] {
        let with_attr = loaded(&cor_fixture(flag, &[[8.; 3]; 4]));
        for (a, b) in plain.iter().zip(with_attr) {
            for (p, q) in a.meshes.iter().zip(b.meshes) {
                assert!(p.vertices.cor.is_none() && q.vertices.cor.is_none());
                assert_eq!(
                    bytemuck::cast_slice::<_, u8>(&p.vertices.to_vertices()),
                    bytemuck::cast_slice::<_, u8>(&q.vertices.to_vertices())
                );
                assert_eq!(p.indices, q.indices);
            }
        }
    }
    assert_eq!(cor::FALLBACKS.get(), 0);
}

#[test]
fn cor_load_line_names_the_skins_that_have_it() {
    let data = cor_fixture(
        r#","extras":{"bloomCenterOfRotation":true,"bloomCenterOfRotationMinPixelsPerMetre":90}"#,
        &[],
    );
    let gltf = gltf::Gltf::from_slice(&data).unwrap();
    let levels = skin_lod::levels(&gltf, None).unwrap();
    let line = cor::Skins::new(&gltf, &levels, false).log_line(Some("figure.glb"), 1);
    assert_eq!(
        line,
        "[bloom] centre-of-rotation skinning: figure.glb: 1 of 2 skins, 1 primitives with centres, finest 1 level(s), from 90 px/m"
    );
}

#[test]
fn cor_stored_centers_follow_flat_corners_and_skin_placements() {
    cor::FALLBACKS.set(0);
    let data = cor_fixture(COR_ON, &[[1.; 3], [2.; 3], [3.; 3], [4.; 3]]);
    for model in loaded(&data) {
        let a = &model.meshes[0].vertices;
        let b = &model.meshes[1].vertices;
        let c = a.cor.as_ref().unwrap();
        assert_eq!(
            c.positions,
            [[1.; 3], [2.; 3], [3.; 3], [1.; 3], [3.; 3], [4.; 3]]
        );
        assert_eq!(c.linear, [false; 6]);
        assert!(b.cor.is_none());
        assert_eq!(a.joint(0)[0], 0.);
        assert_eq!(b.joint(0)[0], 1.);
    }
    assert_eq!(cor::FALLBACKS.get(), 0);
}

#[test]
fn cor_missing_wrong_count_or_nonfinite_recomputes() {
    cor::FALLBACKS.set(0);
    let mut invalid = [[0.; 3]; 4];
    invalid[1][0] = f32::NAN;
    for attr in [&[][..], &[[2.; 3]; 3], &invalid] {
        let [a, b] = loaded(&cor_fixture(COR_ON, attr));
        let c = a.meshes[0].vertices.cor.as_ref().unwrap();
        assert_eq!(Some(c), b.meshes[0].vertices.cor.as_ref());
        assert_eq!(c.linear, [false; 6]);
        assert!(c.positions.iter().flatten().all(|x| x.is_finite()));
        assert_eq!(c.positions[0], [-1. / 6., -1. / 3., -1. / 6.]);
    }
    assert_eq!(cor::FALLBACKS.get(), 6);
}

#[test]
fn cor_external_buffer_changes_invalidate_centers() {
    let dir = std::env::temp_dir().join(format!("bloom-cor-external-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let data = cor_fixture(COR_ON, &[]);
    let (json, bin) = super::parse::split_glb(&data).unwrap();
    let mut doc: serde_json::Value = serde_json::from_slice(json).unwrap();
    doc["buffers"][0]["uri"] = "mesh.bin".into();
    let json = serde_json::to_vec(&doc).unwrap();
    let path = dir.join("skin.gltf");
    let mut buffer = bin.unwrap().to_vec();
    let load = |buffer: &[u8]| {
        std::fs::write(dir.join("mesh.bin"), buffer).unwrap();
        load_gltf_staged_from_source_path(&json, &path)
            .unwrap()
            .model
    };
    let original = load(&buffer);
    let mut cache = source_cache::SourceModelCache::default();
    cache.remember(&path, &json, &original);
    assert!(cache.share(&path, &json).is_some());
    buffer[12..16].copy_from_slice(&(-2_f32).to_le_bytes());
    std::fs::write(dir.join("mesh.bin"), &buffer).unwrap();
    assert!(cache.share(&path, &json).is_none());
    let changed = load(&buffer);
    assert_ne!(
        original.meshes[0].vertices.cor,
        changed.meshes[0].vertices.cor
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cor_levels_gate_stored_and_computed_centers() {
    use serde_json::json;
    for (levels, count) in [
        (None, 1),
        (Some(json!(2)), 2),
        (Some(json!(0)), 1),
        (Some(json!(1.5)), 1),
        (Some(json!("2")), 1),
    ] {
        let bytes = edit_skin_lod_glb(Some(true), |doc| {
            let extras = &mut doc["skins"][0]["extras"];
            *extras = json!({"bloomCenterOfRotation":true});
            if let Some(n) = levels {
                extras["bloomCenterOfRotationLevels"] = n;
            }
            // A stream left by an earlier cook must not opt in a coarse level.
            let p = &mut doc["meshes"][2]["primitives"][0]["attributes"];
            p["_BLOOM_COR_CENTER"] = p["POSITION"].clone();
        });
        cor::FALLBACKS.set(0);
        for model in loaded(&bytes) {
            for (i, mesh) in model.meshes.iter().enumerate() {
                assert_eq!(
                    mesh.vertices.cor.is_some(),
                    i < 6 || (i == 6 && count == 2),
                    "mesh {i}"
                );
            }
        }
        assert_eq!(cor::FALLBACKS.get(), 2 * count);
    }
    let bytes = edit_skin_lod_glb(None, |doc| {
        doc["skins"][0]["extras"] = json!({"bloomCenterOfRotation":true});
        doc["materials"][2]["name"] = json!("_ray_proxy");
    });
    cor::FALLBACKS.set(0);
    for model in loaded(&bytes) {
        assert!(model.meshes[0].vertices.cor.is_some());
        assert!(model.meshes[6].vertices.cor.is_none());
        assert!(model.meshes[7].vertices.cor.is_some());
    }
    assert_eq!(cor::FALLBACKS.get(), 4);
}

#[test]
fn cor_shared_levels_and_proxies_follow_placement_joints() {
    use serde_json::json;
    let bytes = edit_skin_lod_glb(Some(true), |doc| {
        doc["skins"] = json!([
            {"joints":[0,5],"extras":{"bloomCenterOfRotation":true}},
            {"joints":[5,0],"extras":{"bloomCenterOfRotation":true}}
        ]);
        doc["nodes"][2]["skin"] = json!(1);
        doc["nodes"][0]["children"] = json!([1, 2, 3, 4, 5, 6]);
        doc["nodes"]
            .as_array_mut()
            .unwrap()
            .extend([json!({}), json!({"mesh":1,"skin":1})]);
        doc["materials"]
            .as_array_mut()
            .unwrap()
            .push(json!({"name":"_ray_proxy"}));
        doc["meshes"][0]["primitives"][0]["material"] = json!(3);
    });
    for model in loaded(&bytes) {
        let mut checked = 0;
        for (mesh, source) in model.meshes.iter().zip(&model.mesh_sources) {
            let src = source.as_ref().unwrap();
            if src.mesh_index > 1 {
                continue;
            }
            assert_eq!(
                mesh.vertices.cor.is_some(),
                src.mesh_index == 0 && src.primitive_index != 0
            );
            assert_eq!(
                mesh.vertices.joint(0)[0],
                src.placement_index as f32,
                "mesh {} primitive {}",
                src.mesh_index,
                src.primitive_index
            );
            checked += 1;
        }
        assert_eq!(checked, 8);
    }
}
