use bloom_shared::compressed_texture::BlockFormat;
use bloom_shared::{models, renderer::imposter::cook};
use std::{
    io::{Read, Write},
    path::Path,
};

pub fn run(args: &[String]) -> Result<(), String> {
    let [input, output, opts @ ..] = args else {
        return Err("imposter INPUT.glb OUTPUT.bimp [--building] [--grid N] [--size N] [--format bc7|astc|raw]".into());
    };
    let (mut grid, mut size, mut building) = (9, 128, false);
    let mut format = "bc7";
    let mut it = opts.iter();
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--format" => format = it.next().ok_or("Expected bc7, astc or raw")?,
            "--building" => building = true,
            "--grid" | "--size" => {
                let v = it
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or("Expected integer")?;
                if flag == "--grid" {
                    grid = v
                } else {
                    size = v
                }
            }
            _ => return Err(format!("Unknown option {flag}")),
        }
    }
    let mut raw = Vec::new();
    if input == "-" {
        // Repackage a procedural raw bake, without a temporary file.
        std::io::stdin()
            .read_to_end(&mut raw)
            .map_err(|e| e.to_string())?;
    } else {
        let bytes = std::fs::read(input).map_err(|e| e.to_string())?;
        raw = from_gltf(&bytes, Path::new(input), building, grid, size)?;
    }
    let data = match format {
        "raw" => raw,
        "bc7" => compressed(&raw, BlockFormat::Bc7)?,
        "astc" => compressed(
            &raw,
            BlockFormat::Astc {
                width: 4,
                height: 4,
            },
        )?,
        _ => return Err(format!("Unknown format {format}")),
    };
    if output == "-" {
        std::io::stdout()
            .write_all(&data)
            .map_err(|e| e.to_string())?;
    } else {
        std::fs::write(output, &data).map_err(|e| e.to_string())?;
        println!("{output}: {} bytes", data.len());
    }
    Ok(())
}

fn compressed(raw: &[u8], format: BlockFormat) -> Result<Vec<u8>, String> {
    cook::compress(raw, |pixels, size, layers, srgb| {
        crate::texture_array::encode_views(pixels, size, layers, srgb, format)
    })
}

fn from_gltf(
    bytes: &[u8],
    path: &Path,
    building: bool,
    grid: u32,
    size: u32,
) -> Result<Vec<u8>, String> {
    let doc = gltf::Gltf::from_slice(bytes).map_err(|e| e.to_string())?;
    if doc.skins().len() != 0 || doc.animations().len() != 0 {
        return Err("Animated or skinned source".into());
    }
    models::require_source_geometry_hash();
    let model =
        models::load_gltf_staged_from_source_path(bytes, path).ok_or("Cannot decode model")?;
    cook::bake(&model, building, grid, size)
}

#[test]
fn transformed_triangle_keeps_its_material_and_position() {
    let triangle = br#"{
        "asset":{"version":"2.0"},
        "buffers":[{"uri":"data:application/octet-stream;base64,AACAvwAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAAEAAAAAA","byteLength":36}],
        "bufferViews":[{"buffer":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"type":"VEC3","count":3,"min":[-1,0,0],"max":[1,2,0]}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
        "materials":[{"doubleSided":true,"pbrMetallicRoughness":{"baseColorFactor":[1,0.2,0.5,1],"metallicFactor":0}}],
        "nodes":[{"mesh":0,"translation":[3,4,5]}],
        "scenes":[{"nodes":[0]}],"scene":0
    }"#;
    let bytes = from_gltf(triangle, Path::new("triangle.gltf"), true, 5, 32).unwrap();
    let center = [32, 36, 40].map(|i| f32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()));
    assert_eq!(center, [3., 5., 5.]);
    let texels = 25 * (1024 + 256 + 64 + 16 + 4 + 1);
    assert_eq!(bytes.len(), 80 + 10 * texels);
    assert!(bytes[80..80 + texels * 4]
        .chunks_exact(4)
        .any(|p| p[3] == 255 && p[0] > p[2] && p[2] > p[1]));
    for format in [
        BlockFormat::Bc7,
        BlockFormat::Astc {
            width: 4,
            height: 4,
        },
    ] {
        let packed = compressed(&bytes, format).unwrap();
        assert!(packed.len() < bytes.len() / 2);
        let mut data = &packed[80..];
        for srgb in [true, false] {
            let len = u32::from_le_bytes(data[..4].try_into().unwrap()) as usize;
            let file =
                bloom_shared::compressed_texture::CompressedArray::from_ktx2(&data[4..4 + len])
                    .unwrap();
            assert_eq!(file.format, format);
            assert_eq!(file.srgb, srgb);
            assert_eq!(
                (file.width, file.height, file.layers, file.levels.len()),
                (32, 32, 25, 6)
            );
            for level in 0..6 {
                assert_eq!(
                    file.decode_rgba8(level, 24).unwrap().len(),
                    4 * (32usize >> level).pow(2)
                );
            }
            data = &data[4 + len..];
        }
        assert_eq!(data, &bytes[80 + texels * 8..]);
    }
}
