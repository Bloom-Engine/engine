//! Append centres without repacking existing views or changing vertex order.
use crate::glb_compress::{assemble_glb, split_glb};
use bloom_shared::models::{cook_cor, parse_gltf_document};
use serde_json::{json, Value};
use std::path::Path;

pub fn command(input: &Path, output: &Path, flags: &[String]) -> Result<usize, String> {
    let all = match flags {
        [] => false,
        [flag] if flag == "--all-skins" => true,
        _ => return Err("usage: bloom-cook cor <in.glb> <out.glb> [--all-skins]".into()),
    };
    // The source stays as it was: a failed or interrupted cook must never cost the original.
    let check = || {
        if same_file(input, output) {
            Err(format!(
                "{}: the output must be a new file, not the input",
                output.display()
            ))
        } else {
            Ok(())
        }
    };
    check()?;
    let data = std::fs::read(input).map_err(|e| format!("{}: {e}", input.display()))?;
    let (out, count) = cook(&data, all)?;
    crate::geometry_cook::write_checked(output, &out, check)?;
    Ok(count)
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

fn cook(data: &[u8], all: bool) -> Result<(Vec<u8>, usize), String> {
    let (mut root, bin, other) = split_glb(data)?;
    let document = parse_gltf_document(&serde_json::to_vec(&root).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let mut changed = false;
    if all {
        if let Some(skins) = root.get_mut("skins").and_then(Value::as_array_mut) {
            for skin in skins {
                let extras = &mut skin["extras"];
                if !extras.is_null() && !extras.is_object() {
                    return Err("cannot add the flag to non-object skin extras".into());
                }
                extras["bloomCenterOfRotation"] = json!(true);
                changed = true;
            }
        }
    }
    let streams = cook_cor(&document, bin, all)?;
    let count = streams.len();
    if !changed && count == 0 {
        return Ok((data.to_vec(), 0));
    }
    // A recook can narrow the set of levels that carry centres.
    for mesh in root["meshes"].as_array_mut().into_iter().flatten() {
        for p in mesh["primitives"].as_array_mut().into_iter().flatten() {
            if let Some(attrs) = p["attributes"].as_object_mut() {
                attrs.remove("_BLOOM_COR_CENTER");
            }
        }
    }
    let mut out = bin.to_vec();
    out.resize(out.len().next_multiple_of(4), 0);
    for stream in streams {
        let start = out.len();
        for point in &stream.positions {
            for x in point {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        let views = root["bufferViews"]
            .as_array_mut()
            .ok_or("missing bufferViews")?;
        let view = views.len();
        views.push(
            json!({"buffer":0, "byteOffset":start, "byteLength":out.len()-start, "target":34962}),
        );
        let mut accessor = json!({"bufferView":view, "type":"VEC3", "componentType":5126, "count":stream.positions.len()});
        if !stream.linear_exceptions.is_empty() {
            accessor["extras"]["bloomCorLinear"] = json!(stream.linear_exceptions);
        }
        let accessors = root["accessors"]
            .as_array_mut()
            .ok_or("missing accessors")?;
        let index = accessors.len();
        accessors.push(accessor);
        root["meshes"][stream.mesh]["primitives"][stream.primitive]["attributes"]
            ["_BLOOM_COR_CENTER"] = json!(index);
    }
    if count > 0 {
        root["buffers"][0]["byteLength"] = json!(out.len());
    }
    Ok((assemble_glb(&root, &out, &other)?, count))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bloom_shared::models::load_gltf_staged;

    pub(super) fn fixture(flag: bool) -> Vec<u8> {
        let mut bin = Vec::new();
        for x in [0_f32, 6.] {
            for v in [x, 0., 0., x + 3., 0., 0., x, 3., 0.] {
                bin.extend(v.to_le_bytes());
            }
        }
        bin.extend([0, 1, 0, 0].repeat(3));
        for w in [0.5_f32, 0.5, 0., 0.].repeat(3) {
            bin.extend(w.to_le_bytes());
        }
        let root = json!({
            "asset":{"version":"2.0","extras":{"author":"untouched"}},
            "buffers":[{"byteLength":bin.len()}],
            "bufferViews":[
                {"buffer":0,"byteLength":36},{"buffer":0,"byteLength":36,"byteOffset":36},
                {"buffer":0,"byteLength":12,"byteOffset":72},{"buffer":0,"byteLength":48,"byteOffset":84}],
            "accessors":[
                {"bufferView":0,"count":3,"type":"VEC3","componentType":5126,"min":[0,0,0],"max":[3,3,0]},
                {"bufferView":1,"count":3,"type":"VEC3","componentType":5126,"min":[6,0,0],"max":[9,3,0]},
                {"bufferView":2,"count":3,"type":"VEC4","componentType":5121},
                {"bufferView":3,"count":3,"type":"VEC4","componentType":5126}],
            "meshes":[{"primitives":[
                {"attributes":{"POSITION":0,"JOINTS_0":2,"WEIGHTS_0":3}},
                {"attributes":{"POSITION":1,"JOINTS_0":2,"WEIGHTS_0":3}}]}],
            "nodes":[{}, {}, {"mesh":0,"skin":0}],
            "skins":[{"joints":[0,1],"extras":{"bloomCenterOfRotation":flag,"keep":42}}],
            "scenes":[{"nodes":[0,1,2]}]
        });
        assemble_glb(&root, &bin, b"\x04\0\0\0TESTabcd").unwrap()
    }

    #[test]
    fn cor_only_cooks_the_requested_levels_and_skips_proxies() {
        for (flag, levels, expected) in [(true, None, 1), (true, Some(2), 2), (false, Some(2), 2)] {
            let bytes = fixture(flag);
            let (mut doc, bin, other) = split_glb(&bytes).unwrap();
            let part = doc["meshes"][0]["primitives"][0].clone();
            doc["materials"] = json!([{"name":"_ray_proxy"}]);
            doc["meshes"][0]["primitives"][1]["material"] = json!(0);
            doc["meshes"]
                .as_array_mut()
                .unwrap()
                .extend([json!({"primitives":[part]}), json!({"primitives":[part]})]);
            doc["nodes"]
                .as_array_mut()
                .unwrap()
                .extend([json!({"mesh":1,"skin":0}), json!({"mesh":2,"skin":0})]);
            doc["scenes"][0]["nodes"] = json!([0, 1, 2, 3, 4]);
            doc["nodes"][2]["extras"]["skin_lod"] = json!([
                {"mesh":1,"from_m":5,"picture_px":100,"vfov_deg":90,"replaces":[[0,0]]}
            ]);
            if let Some(n) = levels {
                doc["skins"][0]["extras"]["bloomCenterOfRotationLevels"] = json!(n);
            }
            let (out, count) = cook(&assemble_glb(&doc, bin, &other).unwrap(), !flag).unwrap();
            // The body stays visible at both levels and needs centres up close.
            assert_eq!(count, expected + 1);
            let (root, _, _) = split_glb(&out).unwrap();
            let model = load_gltf_staged(&out).unwrap().model;
            for (i, (m, p, enabled)) in [
                (0, 0, true),
                (0, 1, false),
                (1, 0, expected == 2),
                (2, 0, true),
            ]
            .into_iter()
            .enumerate()
            {
                let attrs = &root["meshes"][m]["primitives"][p]["attributes"];
                assert_eq!(attrs.get("_BLOOM_COR_CENTER").is_some(), enabled);
                assert_eq!(model.meshes[i].vertices.cor.is_some(), enabled);
            }
        }
    }

    #[test]
    fn inline_indices_are_not_sequential() {
        let data = fixture(true);
        let (mut root, bin, other) = split_glb(&data).unwrap();
        root["buffers"]
            .as_array_mut()
            .unwrap()
            .push(json!({"byteLength":3,"uri":"data:application/octet-stream;base64,AAAA"}));
        root["bufferViews"]
            .as_array_mut()
            .unwrap()
            .push(json!({"buffer":1,"byteLength":3}));
        root["accessors"]
            .as_array_mut()
            .unwrap()
            .push(json!({"bufferView":4,"count":3,"type":"SCALAR","componentType":5121}));
        root["meshes"][0]["primitives"][0]["indices"] = json!(4);
        let input = assemble_glb(&root, bin, &other).unwrap();
        let (out, _) = cook(&input, false).unwrap();
        let (_, bytes, _) = split_glb(&out).unwrap();
        assert_eq!(&bytes[bin.len()..bin.len() + 4], &7f32.to_le_bytes());
        root["buffers"][1]["uri"] = json!("indices.bin");
        assert!(cook(&assemble_glb(&root, bin, &other).unwrap(), false).is_err());
    }

    #[test]
    fn rejects_non_file_destinations() {
        let dir = std::env::temp_dir().join(format!("bloom-cor-dir-{}", std::process::id()));
        let assets = dir.join("assets");
        std::fs::create_dir_all(&assets).unwrap();
        let input = assets.join("source.glb");
        std::fs::write(&input, fixture(true)).unwrap();
        assert!(command(&input, &assets, &[]).is_err());
        assert!(input.is_file());
        #[cfg(unix)]
        {
            let link = dir.join("link");
            std::os::unix::fs::symlink(&input, &link).unwrap();
            assert!(crate::geometry_cook::write_atomically(&link, b"x").is_err());
            assert!(link.is_symlink());
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn unflagged_is_byte_identical() {
        let source = fixture(false);
        assert_eq!(cook(&source, false).unwrap(), (source, 0));
    }

    #[test]
    fn degenerate_surface_keeps_linear_fallback() {
        let data = fixture(true);
        let (root, bin, extra) = split_glb(&data).unwrap();
        let mut degenerate = bin.to_vec();
        degenerate[..72].fill(0);
        let source = assemble_glb(&root, &degenerate, &extra).unwrap();
        let (out, _) = cook(&source, false).unwrap();
        let model = load_gltf_staged(&out).unwrap().model;
        for p in &model.meshes {
            assert_eq!(p.vertices.cor.as_ref().unwrap().linear, [true; 3]);
        }
    }

    #[test]
    fn cor_round_trip_and_all_skins() {
        for all in [false, true] {
            let source = fixture(!all);
            let (out, count) = cook(&source, all).unwrap();
            assert_eq!(count, 2);
            let (root, bin, extra) = split_glb(&out).unwrap();
            let (old, original, other) = split_glb(&source).unwrap();
            assert_eq!(root["asset"], old["asset"]);
            assert_eq!(
                root["skins"][0]["extras"],
                json!({"bloomCenterOfRotation":true,"keep":42})
            );
            assert_eq!(extra, other);
            assert!(bin.starts_with(original));
            let model = load_gltf_staged(&out).unwrap().model;
            assert_eq!(model.meshes.len(), 2);
            for (i, p) in model.meshes.iter().enumerate() {
                let accessor = root["meshes"][0]["primitives"][i]["attributes"]["_BLOOM_COR_CENTER"]
                    .as_u64()
                    .unwrap() as usize;
                assert_eq!(root["accessors"][accessor]["count"], 3);
                let c = p.vertices.cor.as_ref().unwrap();
                assert_eq!(c.positions, [[4., 1., 0.]; 3]);
                assert_eq!(c.linear, [false; 3]);
            }
            // A distinctive stored value makes an accidental recomputation visible.
            let mut changed = bin.to_vec();
            changed[original.len()..original.len() + 4].copy_from_slice(&123_f32.to_le_bytes());
            let marked = assemble_glb(&root, &changed, &extra).unwrap();
            let imported = load_gltf_staged(&marked).unwrap().model;
            assert_eq!(
                imported.meshes[0].vertices.cor.as_ref().unwrap().positions[0][0],
                123.
            );
        }
    }
}

#[cfg(test)]
mod output_tests {
    use super::*;

    #[test]
    fn missing_parent_cannot_hide_input() {
        let dir = std::env::temp_dir().join(format!("bloom-cor-parent-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let input = dir.join("hero.glb");
        let bytes = super::tests::fixture(false);
        std::fs::write(&input, &bytes).unwrap();
        let alias = dir.join("missing/../hero.glb");
        assert!(command(&input, &alias, &["--all-skins".into()])
            .unwrap_err()
            .contains("input"));
        assert_eq!(std::fs::read(input).unwrap(), bytes);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn refuses_to_write_over_its_input() {
        let dir = std::env::temp_dir().join(format!("bloom-cor-same-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let input = dir.join("figure.glb");
        std::fs::write(&input, b"not read").unwrap();
        let via_dot = dir.join(".").join("figure.glb");
        assert!(command(&input, &input, &[]).is_err());
        assert!(command(&input, &via_dot, &[]).is_err());
        assert_eq!(std::fs::read(&input).unwrap(), b"not read");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
