use super::{first_time, ignored_parts};

fn parts(json: &str) -> Vec<String> {
    ignored_parts(&gltf::Gltf::from_slice(json.as_bytes()).expect("a valid glTF"))
}

/// A file of one buffer with these accessors (36 bytes each), and the rest of the JSON.
fn file(accessors: &[&str], rest: &str) -> String {
    let views: Vec<String> = (0..accessors.len())
        .map(|i| format!(r#"{{"buffer":0,"byteOffset":{},"byteLength":36}}"#, 36 * i))
        .collect();
    format!(
        r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{}}}],"bufferViews":[{}],"accessors":[{}],{rest}}}"#,
        36 * accessors.len(),
        views.join(","),
        accessors.join(","),
    )
}

const POSITIONS: &str =
    r#"{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}"#;
const NORMALS: &str = r#"{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}"#;

#[test]
fn a_plain_model_has_nothing_to_report() {
    let json = file(
        &[POSITIONS, NORMALS],
        r#""extensionsUsed":["KHR_materials_iridescence","KHR_materials_emissive_strength","KHR_xmp"],
        "cameras":[{"type":"perspective","perspective":{"yfov":1.0,"znear":0.1}}],
        "materials":[{"extensions":{
            "KHR_materials_iridescence":{"iridescenceFactor":1.0},
            "KHR_materials_emissive_strength":{"emissiveStrength":10.0}}}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"material":0}]}]"#,
    );
    assert!(parts(&json).is_empty(), "{:?}", parts(&json));
}

#[test]
fn only_points_and_lines_are_not_drawn() {
    let json = file(
        &[POSITIONS, NORMALS],
        r#""meshes":[
            {"name":"Wire","primitives":[{"attributes":{"POSITION":0},"mode":1}]},
            {"name":"Strip","primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"mode":5}]},
            {"name":"Rock","primitives":[{"attributes":{"POSITION":0}}]}]"#,
    );
    assert_eq!(
        parts(&json),
        ["points or lines in mesh \"Wire\" (not drawn)"]
    );
}

#[test]
fn materials_are_gathered_under_one_part() {
    let sign =
        |name: &str| format!(r#"{{"name":"{name}","extensions":{{"KHR_materials_unlit":{{}}}}}}"#);
    let signs: Vec<String> = ["A", "B", "C", "D", "E"].map(sign).into();
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"extensionsUsed":["KHR_materials_unlit"],"materials":[{}]}}"#,
        signs.join(",")
    );
    assert_eq!(
        parts(&json),
        ["KHR_materials_unlit in material \"A\", material \"B\", material \"C\" and 2 more (it is lit like any other)"]
    );
}

#[test]
fn textures_name_the_map_and_the_edge() {
    let json = r#"{"asset":{"version":"2.0"},
        "images":[{"uri":"a.png"}],
        "samplers":[{"wrapS":33071},{"magFilter":9728}],
        "textures":[{"source":0},{"source":0,"sampler":0},{"source":0,"sampler":1}],
        "materials":[
            {"name":"Wall","occlusionTexture":{"index":0,"texCoord":2}},
            {"name":"Sign","emissiveTexture":{"index":1}},
            {"name":"Pixel","pbrMetallicRoughness":{"baseColorTexture":{"index":2}}}]}"#;
    assert_eq!(
        parts(json),
        [
            "texture coordinate set 2 of the occlusion map in material \"Wall\" (set 0 is used, so the map sits in the wrong place)",
            "textures that clamp or mirror at their edge in material \"Sign\" (the textures are used, repeating at their edge instead)",
            "textures with hard pixels in material \"Pixel\" (they are smoothed)",
        ]
    );
}

#[test]
fn skeletons_and_moving_nodes() {
    let times =
        r#"{"bufferView":2,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]}"#;
    let moves = r#"{"bufferView":3,"componentType":5126,"count":2,"type":"VEC3"}"#;
    let turns =
        r#"{"bufferView":4,"componentType":5122,"normalized":true,"count":2,"type":"VEC4"}"#;
    let sizes =
        r#"{"bufferView":5,"componentType":5122,"normalized":true,"count":2,"type":"VEC3"}"#;
    // Nodes: 0 and 1 are bones; 2 wears them; 3 wears the same bones through another skin; 4 wears
    // others; 5 is a door that moves; 6 moves and shows nothing.
    let json = file(
        &[POSITIONS, NORMALS, times, moves, turns, sizes],
        r#""nodes":[{"name":"Hip"},{"name":"Other"},{"mesh":0,"skin":0},{"mesh":0,"skin":1},
                {"name":"Second","mesh":0,"skin":2},{"name":"Door","mesh":0},{"name":"Empty"}],
            "skins":[{"joints":[0]},{"joints":[0]},{"joints":[1]}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1}}]}],
            "animations":[{"name":"Idle",
                "samplers":[{"input":2,"output":3},{"input":2,"output":4},
                            {"input":2,"output":3,"interpolation":"STEP"},{"input":2,"output":5}],
                "channels":[{"sampler":0,"target":{"node":5,"path":"translation"}},
                            {"sampler":0,"target":{"node":6,"path":"translation"}},
                            {"sampler":3,"target":{"node":0,"path":"scale"}},
                            {"sampler":1,"target":{"node":0,"path":"rotation"}},
                            {"sampler":2,"target":{"node":0,"path":"translation"}}]}]"#,
    );
    assert_eq!(
        parts(&json),
        ["movement or scale keys that are not floats in animation \"Idle\" (left out)",]
    );
}

#[test]
fn extensions_of_the_file() {
    let json = r#"{"asset":{"version":"2.0"},
        "extensionsUsed":["KHR_lights_punctual","KHR_materials_unlit","KHR_texture_transform","VENDOR_lod"]}"#;
    assert_eq!(
        parts(json),
        [
            "the file's lights (they are not created)",
            "VENDOR_lod (no effect)",
        ]
    );
}

#[test]
fn a_model_read_again_is_not_reported_again() {
    assert!(first_time("bloom: model a_model_read_again: x"));
    assert!(!first_time("bloom: model a_model_read_again: x"));
}

#[test]
fn threads_that_read_one_model_report_it_once() {
    let said: usize = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..8)
            .map(|_| scope.spawn(|| usize::from(first_time("bloom: model read_by_threads: x"))))
            .collect();
        threads.into_iter().map(|t| t.join().unwrap()).sum()
    });
    assert_eq!(said, 1);
}

#[test]
fn vertex_colours_are_named_only_where_they_tint_a_texture() {
    let white = [[1.0, 1.0, 1.0, 1.0]; 4];
    let red_top = [
        [0.6, 0.15, 0.1, 1.0],
        [1.0; 4],
        [0.6, 0.15, 0.1, 1.0],
        [1.0; 4],
    ];
    assert_eq!(super::tint(None, true), None, "no colours");
    assert_eq!(
        super::tint(Some(&white), true),
        None,
        "white colours change nothing"
    );
    assert_eq!(
        super::tint(Some(&red_top), false),
        None,
        "an untextured material is coloured so"
    );
    let mean = super::tint(Some(&red_top), true).expect("a red top on a texture is named");
    assert!(
        (mean[0] - 0.8).abs() < 1e-5 && (mean[1] - 0.575).abs() < 1e-5,
        "{mean:?}"
    );
}
