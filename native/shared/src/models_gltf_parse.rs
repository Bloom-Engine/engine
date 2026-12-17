//! Parsing a glTF document for the loaders: the gltf crate's validation, with
//! the one case it gets wrong let through, and every rejection reported.
//!
//! glTF 2.0 (§5.1, accessor.bufferView): "When undefined, the accessor MUST be
//! initialized with zeros". Blender writes such accessors for shape keys that
//! move nothing on a primitive (`export_try_omit_sparse_sk`), and the gltf
//! crate's validator (1.4) calls them missing data, so a face rig with a
//! target that leaves the teeth alone failed to load at all, silently. When
//! every validation error is of that kind, or a required extension that the loader
//! reads and the crate refuses, the document is taken without
//! validation; the crate yields no reader for such an accessor, which every
//! loader already treats as "nothing" (zero deltas). Anything else is still
//! rejected, now with a line saying why.

/// A GLB's JSON chunk and binary chunk, both borrowed from `data`; `None`
/// when `data` is not a GLB (a glTF JSON file, say).
pub(super) fn split_glb(data: &[u8]) -> Option<(&[u8], Option<&[u8]>)> {
    let word = |at: usize| -> Option<usize> {
        Some(u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?) as usize)
    };
    if data.get(0..4)? != b"glTF" || word(4)? != 2 || data.get(16..20)? != b"JSON" {
        return None;
    }
    // the header's total length must fit the data (a truncated file is the
    // gltf crate's to reject, with its message)
    if word(8)? > data.len() {
        return None;
    }
    let json_end = 20usize.checked_add(word(12)?)?;
    let json = data.get(20..json_end)?;
    let bin = match data.get(json_end + 4..json_end + 8) {
        Some(b"BIN\0") => {
            let start = json_end + 8;
            Some(data.get(start..start.checked_add(word(json_end)?)?)?)
        }
        _ => None,
    };
    Some((json, bin))
}

/// The document, and for a GLB its binary chunk borrowed from `data`, not
/// copied (the gltf crate copies it: a model's whole file, read again). With
/// a memory-mapped file the texture levels nobody uploads are then never read.
pub(super) fn parse_borrowed<'a>(
    data: &'a [u8],
    label: Option<&str>,
) -> Option<(gltf::Gltf, Option<&'a [u8]>)> {
    match split_glb(data) {
        Some((json, bin)) => Some((parse_gltf(json, label)?, bin)),
        None => Some((parse_gltf(data, label)?, None)),
    }
}

/// `label`: the file's name, for the line that says why it was rejected.
pub(super) fn parse_gltf(data: &[u8], label: Option<&str>) -> Option<gltf::Gltf> {
    parse_gltf_document(data)
        .map_err(|error| super::report::refused(label, &error))
        .ok()
}

/// What the loaders take, and no more. For the cooker, so that it takes the same files.
pub fn parse_gltf_document(data: &[u8]) -> Result<gltf::Gltf, gltf::Error> {
    match gltf::Gltf::from_slice(data) {
        Err(gltf::Error::Validation(errors)) if all_can_be_read(&errors) => {
            gltf::Gltf::from_slice_without_validation(data)
        }
        read => read,
    }
}

/// Extensions that the loader reads and the gltf crate refuses when a file requires them: it does not
/// know them, or (specular and volume, in 1.4.1) reads them and leaves them out of its own list.
/// (A file that requires any other is refused, as the crate does.) One that the loader learns to read
/// is added here and leaves models_gltf_report.rs.
const ALSO_READ: [&str; 8] = [
    "KHR_materials_anisotropy",
    "KHR_materials_clearcoat",
    "KHR_materials_diffuse_transmission",
    "KHR_materials_emissive_strength",
    "KHR_materials_iridescence",
    "KHR_materials_sheen",
    "KHR_materials_specular",
    "KHR_materials_volume",
];

/// True when every error is an accessor without a bufferView (a zero accessor) or a required
/// extension of `ALSO_READ`.
fn all_can_be_read(errors: &[(gltf::json::Path, gltf::json::validation::Error)]) -> bool {
    use gltf::json::validation::Error;
    !errors.is_empty()
        && errors.iter().all(|(path, error)| {
            let path = path.as_str();
            match error {
                Error::Missing => path.starts_with("accessors[") && path.ends_with("].bufferView"),
                // (the path is `extensionsRequired[0] = "KHR_..."`)
                Error::Unsupported => {
                    path.starts_with("extensionsRequired[")
                        && ALSO_READ
                            .iter()
                            .any(|name| path.ends_with(&format!("= \"{name}\"")))
                }
                _ => false,
            }
        })
}

#[cfg(test)]
mod tests {
    use super::parse_gltf;

    const ZERO_ACCESSOR: &str = r#"{"asset":{"version":"2.0"},
        "accessors":[{"componentType":5126,"count":3,"type":"VEC3"}]}"#;

    #[test]
    fn a_zero_accessor_is_accepted() {
        assert!(gltf::Gltf::from_slice(ZERO_ACCESSOR.as_bytes()).is_err());
        let document = parse_gltf(ZERO_ACCESSOR.as_bytes(), None).expect("zero accessor parses");
        let accessor = document.accessors().next().unwrap();
        assert!(accessor.view().is_none() && accessor.sparse().is_none());
    }

    #[test]
    fn other_validation_errors_still_reject() {
        // a zero accessor next to one with an invalid component type: the second must still reject
        let bad = r#"{"asset":{"version":"2.0"},
            "accessors":[{"componentType":5126,"count":3,"type":"VEC3"},
                         {"bufferView":0,"componentType":9999,"count":3,"type":"VEC3"}],
            "bufferViews":[{"buffer":0,"byteLength":36}],"buffers":[{"byteLength":36}]}"#;
        assert!(parse_gltf(bad.as_bytes(), None).is_none());
    }
}
