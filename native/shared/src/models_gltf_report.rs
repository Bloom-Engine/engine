//! What a glTF file asks for and the loader does not do, as one line a model: the file, the part of
//! it, and what one sees instead. For whoever made the model.
//!
//! A part that the loader learns to read leaves this list in the same change.
//!
//! Not said: cameras (nobody misses them), textures with a fallback image (WebP, Basis, DDS), and a
//! moving node above a skeleton's bones (exporters write such tracks without any movement).

use std::collections::HashSet;
use std::sync::Mutex;

use gltf::animation::Property;
use gltf::mesh::Mode;
use gltf::texture::{MagFilter, WrappingMode};

use crate::logging::MODELS;

/// At most this many names for one part; the rest are counted.
const NAMES: usize = 3;

struct Part {
    what: String,
    seen: &'static str,
    on: Vec<String>,
}

#[derive(Default)]
struct Parts(Vec<Part>);

impl Parts {
    fn add(&mut self, what: impl Into<String>, seen: &'static str, on: String) {
        let what = what.into();
        let part = match self.0.iter().position(|p| p.what == what && p.seen == seen) {
            Some(at) => &mut self.0[at],
            None => {
                self.0.push(Part {
                    what,
                    seen,
                    on: Vec::new(),
                });
                self.0.last_mut().unwrap()
            }
        };
        if !on.is_empty() && !part.on.contains(&on) {
            part.on.push(on);
        }
    }

    fn lines(self) -> Vec<String> {
        let line = |part: Part| {
            let mut out = part.what;
            if !part.on.is_empty() {
                out += " in ";
                out += &part.on[..part.on.len().min(NAMES)].join(", ");
                if part.on.len() > NAMES {
                    out += &format!(" and {} more", part.on.len() - NAMES);
                }
            }
            format!("{out} ({})", part.seen)
        };
        self.0.into_iter().map(line).collect()
    }
}

fn named(kind: &str, name: Option<&str>, index: Option<usize>) -> String {
    match (name, index) {
        (Some(name), _) if !name.is_empty() => format!("{kind} \"{name}\""),
        (_, Some(index)) => format!("{kind} #{index}"),
        _ => format!("the default {kind}"),
    }
}

/// Each part of the file that is not followed, with what one sees.
pub(super) fn ignored_parts(gltf: &gltf::Gltf) -> Vec<String> {
    let mut parts = Parts::default();
    meshes(gltf, &mut parts);
    for material in gltf.materials() {
        let on = named("material", material.name(), material.index());
        textures(
            &material,
            &on,
            follows_occlusion(gltf, &material),
            &mut parts,
        );
        extensions_of(&material, &on, &mut parts);
    }
    skeletons_and_movement(gltf, &mut parts);
    for extension in gltf.extensions_used() {
        extension_of_file(extension, &mut parts);
    }
    parts.lines()
}

fn meshes(gltf: &gltf::Gltf, parts: &mut Parts) {
    for mesh in gltf.meshes() {
        let on = || named("mesh", mesh.name(), Some(mesh.index()));
        for primitive in mesh.primitives() {
            let mode = primitive.mode();
            if !matches!(
                mode,
                Mode::Triangles | Mode::TriangleStrip | Mode::TriangleFan
            ) {
                parts.add("points or lines", "not drawn", on());
            }
        }
    }
    let shapes: HashSet<String> = gltf
        .meshes()
        .flat_map(|mesh| super::morph::target_names(&mesh))
        .collect();
    let most = crate::morph_targets::MAX_MORPH_SLOTS;
    if shapes.len() > most {
        parts.add(
            format!("{} of {} shape keys", shapes.len() - most, shapes.len()),
            "they do not move",
            String::new(),
        );
    }
}

/// A material's standard texture slots in use: the slot, the texture, and its coordinate set (that of
/// KHR_texture_transform, where it names one).
fn slots<'a>(material: &gltf::Material<'a>) -> Vec<(&'static str, gltf::Texture<'a>, u64)> {
    let plain = |slot, info: Option<gltf::texture::Info<'a>>| {
        info.map(|info| {
            let set = info
                .texture_transform()
                .and_then(|transform| transform.tex_coord())
                .unwrap_or(info.tex_coord());
            (slot, info.texture(), u64::from(set))
        })
    };
    let other_set = |transform: Option<&serde_json::Value>| {
        transform
            .and_then(|transform| transform.get("texCoord"))
            .and_then(serde_json::Value::as_u64)
    };
    let pbr = material.pbr_metallic_roughness();
    let base = pbr.base_color_texture().or_else(|| {
        material
            .pbr_specular_glossiness()
            .and_then(|spec_gloss| spec_gloss.diffuse_texture())
    });
    [
        plain("base colour", base),
        material.normal_texture().map(|info| {
            let set = other_set(info.extension_value("KHR_texture_transform"));
            let set = set.unwrap_or(u64::from(info.tex_coord()));
            ("normal", info.texture(), set)
        }),
        plain("metallic-roughness", pbr.metallic_roughness_texture()),
        plain("emissive", material.emissive_texture()),
        material.occlusion_texture().map(|info| {
            let set = other_set(info.extension_value("KHR_texture_transform"));
            let set = set.unwrap_or(u64::from(info.tex_coord()));
            ("occlusion", info.texture(), set)
        }),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// Whether `second_coordinates` places the material's occlusion map by TEXCOORD_1 on every mesh.
fn follows_occlusion(gltf: &gltf::Gltf, material: &gltf::Material<'_>) -> bool {
    super::layered_pbr_import::places_occlusion_by_uv1(material)
        && super::layered_pbr_import::fabric_from_material(material).is_none()
        && !gltf
            .meshes()
            .flat_map(|mesh| mesh.primitives())
            .filter(|primitive| primitive.material().index() == material.index())
            .any(|primitive| primitive.get(&gltf::Semantic::Joints(0)).is_some())
}

fn textures(material: &gltf::Material<'_>, on: &str, occlusion: bool, parts: &mut Parts) {
    for (slot, texture, set) in slots(material) {
        if set != 0 && !(slot == "occlusion" && occlusion) {
            parts.add(
                format!("texture coordinate set {set} of the {slot} map"),
                "set 0 is used, so the map sits in the wrong place",
                on.to_owned(),
            );
        }
        let sampler = texture.sampler();
        if sampler.wrap_s() != WrappingMode::Repeat || sampler.wrap_t() != WrappingMode::Repeat {
            parts.add(
                "textures that clamp or mirror at their edge",
                "the textures are used, repeating at their edge instead",
                on.to_owned(),
            );
        }
        if sampler.mag_filter() == Some(MagFilter::Nearest) {
            parts.add(
                "textures with hard pixels",
                "they are smoothed",
                on.to_owned(),
            );
        }
    }
}

fn extensions_of(material: &gltf::Material<'_>, on: &str, parts: &mut Parts) {
    for (extension, _) in material.extensions().into_iter().flatten() {
        let seen = match extension.as_str() {
            "KHR_materials_pbrSpecularGlossiness"
            | "KHR_materials_clearcoat"
            | "KHR_materials_sheen"
            | "KHR_materials_anisotropy"
            | "KHR_materials_iridescence"
            | "KHR_materials_diffuse_transmission" => continue,
            "KHR_materials_emissive_strength" if crate::models::emissive_strength_honoured() => {
                continue
            }
            "KHR_materials_emissive_strength" => "not honoured: setEmissiveStrengthHonoured(false)",
            "KHR_materials_unlit" => "it is lit like any other",
            "KHR_materials_dispersion" => "no colour fringes",
            _ => "no effect",
        };
        parts.add(extension.as_str(), seen, on.to_owned());
    }
}

/// Whether a mesh without a skeleton hangs on `node`: its movement shows (a rigid joint,
/// models_gltf_skeleton.rs).
fn carries_a_mesh(node: &gltf::Node<'_>) -> bool {
    (node.mesh().is_some() && node.skin().is_none())
        || node.children().any(|child| carries_a_mesh(&child))
}

fn skeletons_and_movement(gltf: &gltf::Gltf, parts: &mut Parts) {
    // Every skin's bones move, and every moving node that carries a mesh: the file has one
    // skeleton (models_gltf_skeleton.rs).
    let bones: HashSet<usize> = gltf
        .skins()
        .flat_map(|skin| skin.joints().map(|joint| joint.index()).collect::<Vec<_>>())
        .collect();
    for animation in gltf.animations() {
        let on = named("animation", animation.name(), Some(animation.index()));
        for channel in animation.channels() {
            let target = channel.target();
            if target.property() == Property::MorphTargetWeights {
                continue;
            }
            let node = target.node();
            if !bones.contains(&node.index()) && !carries_a_mesh(&node) {
                continue;
            }
            if !super::keys::readable(&channel) {
                parts.add(
                    "movement or scale keys that are not floats",
                    "left out",
                    on.clone(),
                );
            }
        }
    }
}

fn extension_of_file(extension: &str, parts: &mut Parts) {
    let (what, seen) = match extension {
        "KHR_lights_punctual" => ("the file's lights", "they are not created"),
        "KHR_materials_variants" => ("KHR_materials_variants", "only the default look"),
        "KHR_animation_pointer" => ("KHR_animation_pointer", "what it moves stands still"),
        "KHR_node_visibility" => ("KHR_node_visibility", "hidden parts show"),
        "EXT_mesh_gpu_instancing" => ("EXT_mesh_gpu_instancing", "one copy of each mesh shows"),
        // Read, said with its material above, without any effect on the picture, or with a
        // fallback in the file (one without a fallback is required, and the file refused).
        "KHR_texture_transform"
        | "KHR_xmp"
        | "KHR_xmp_json_ld"
        | "KHR_mesh_quantization"
        | "KHR_texture_basisu"
        | "EXT_texture_webp"
        | "MSFT_texture_dds"
        | "KHR_draco_mesh_compression"
        | "KHR_meshopt_compression"
        | "EXT_meshopt_compression" => return,
        other if other.contains("_materials_") => return,
        other => (other, "no effect"),
    };
    parts.add(what, seen, String::new());
}

/// Says once for a model what of it is ignored, in one line.
pub(super) fn report(gltf: &gltf::Gltf, file: Option<&str>) {
    let parts = ignored_parts(gltf);
    if parts.is_empty() {
        return;
    }
    let model = match file {
        Some(file) => file.to_owned(),
        // On the web a model comes as bytes: its first mesh is the best name there is.
        None => {
            let mesh = gltf.meshes().next();
            let mesh = mesh.map(|mesh| named("mesh", mesh.name(), Some(mesh.index())));
            format!("(no file name, first {})", mesh.unwrap_or_default())
        }
    };
    let line = format!("bloom: model {model}: ignored: {}", parts.join("; "));
    if first_time(&line) {
        log::warn!(target: MODELS, "{line}");
    }
}

/// The mean of vertex colours that tint a textured material, when they are not about white: the
/// loader multiplies the base colour by them, and a scan's own colours left in its file paint over
/// its texture. `None` when there is nothing to say.
pub(super) fn tint(colours: Option<&[[f32; 4]]>, textured: bool) -> Option<[f32; 3]> {
    let colours = colours.filter(|c| textured && !c.is_empty())?;
    let mut mean = [0.0f32; 3];
    for c in colours {
        for k in 0..3 {
            mean[k] += c[k];
        }
    }
    let mean = mean.map(|m| m / colours.len() as f32);
    mean.iter().any(|&m| m < 0.9).then_some(mean)
}

/// Says that vertex colours tint a textured material (`tint`), once a model and material.
pub(super) fn tinted(file: Option<&str>, material: &gltf::Material<'_>, mean: [f32; 3]) {
    let line = format!(
        "bloom: model {}: vertex colours (COLOR_0) tint the base colour texture of {}, mean RGB \
         {:.2} {:.2} {:.2}; strip them if the texture holds the colour",
        file.unwrap_or("(no file name)"),
        named("material", material.name(), material.index()),
        mean[0],
        mean[1],
        mean[2],
    );
    if first_time(&line) {
        log::warn!(target: MODELS, "{line}");
    }
}

/// Says why a model was not loaded.
pub(super) fn refused(file: Option<&str>, why: &dyn std::fmt::Display) {
    let line = format!(
        "bloom: model {}: not loaded: {why}",
        file.unwrap_or("(no file name)")
    );
    if first_time(&line) {
        log::error!(target: MODELS, "{line}");
    }
}

/// Names the pictures of a model that could not be read, in one line. `registered`: the texture of
/// each image, 0 for none.
pub(super) fn missing_pictures(
    gltf: &gltf::Gltf,
    registered: &[u32],
    base_dir: Option<&std::path::Path>,
    file: Option<&str>,
) {
    let parts = picture_parts(gltf, registered, base_dir);
    if parts.is_empty() {
        return;
    }
    let line = format!(
        "bloom: model {}: {}",
        file.unwrap_or("(no file name)"),
        parts.join("; ")
    );
    if first_time(&line) {
        log::warn!(target: MODELS, "{line}");
    }
}

pub(super) fn picture_parts(
    gltf: &gltf::Gltf,
    registered: &[u32],
    base_dir: Option<&std::path::Path>,
) -> Vec<String> {
    let mut parts = Parts::default();
    let used: HashSet<usize> = gltf
        .textures()
        .map(|texture| texture.source().index())
        .collect();
    for image in gltf.images() {
        let index = image.index();
        if !used.contains(&index) || registered.get(index).is_some_and(|texture| *texture != 0) {
            continue;
        }
        let name = match image.source() {
            gltf::image::Source::Uri { uri, .. } if !uri.starts_with("data:") => {
                if !base_dir.is_some_and(|dir| crate::text_file::gltf_uri_path(dir, uri).exists()) {
                    parts.add("missing pictures", "white instead", uri.to_owned());
                    continue;
                }
                uri.to_owned()
            }
            _ => named("image", image.name(), Some(index)),
        };
        parts.add("pictures that cannot be decoded", "white instead", name);
    }
    parts.lines()
}

/// Names a file of geometry or animation that belongs to a model and is not there.
pub(super) fn missing_buffer(file: Option<&str>, uri: &str) {
    let line = format!(
        "bloom: model {}: its file \"{uri}\" is missing (what is in it does not show)",
        file.unwrap_or("(no file name)")
    );
    if first_time(&line) {
        log::error!(target: MODELS, "{line}");
    }
}

/// A model is read again for its animations, for another copy, or after it was unloaded; models load
/// on several threads. Kept is a hash of each line, eight bytes for a file that has something to say,
/// however often it is read.
fn first_time(line: &str) -> bool {
    use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
    static SAID: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let hash = BuildHasherDefault::<DefaultHasher>::default().hash_one(line);
    let mut said = SAID.lock().unwrap_or_else(|bad| bad.into_inner());
    match said.binary_search(&hash) {
        Ok(_) => false,
        Err(at) => {
            said.insert(at, hash);
            true
        }
    }
}

#[cfg(test)]
#[path = "models_gltf_report_tests.rs"]
mod tests;
