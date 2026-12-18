#!/usr/bin/env python3
"""Lists the models in a folder that look or move differently since the importer follows more of glTF
(issue #632), and why. Run it on a game's models before taking an engine with that change.
Also lists, as a thing that is not new, the models whose cooked geometry the engine refuses because of
specular or IOR values.

    python3 tools/gltf_import_changes.py <folder or file> ...
    python3 tools/gltf_import_changes.py --self-test

STEP keys and mistimed movement are listed only where a bone moves differently by more than 0.001, or
where the values cannot be read here.
Reads .glb and .gltf files and changes nothing. Exit code 0, also when models are listed."""
import json
import os
import struct
import sys

NOW_ACCEPTED = {
    "KHR_materials_anisotropy", "KHR_materials_clearcoat", "KHR_materials_emissive_strength",
    "KHR_materials_iridescence", "KHR_materials_sheen", "KHR_materials_specular", "KHR_materials_volume",
}
# Those and the ones the gltf crate accepted already.
ACCEPTED = NOW_ACCEPTED | {
    "KHR_materials_ior", "KHR_materials_pbrSpecularGlossiness", "KHR_materials_transmission",
    "KHR_texture_transform",
}
WHAT = {
    "loads": "loads now; it was refused (it requires an extension the engine reads)",
    "refused": "still refused: it requires something the engine does not read",
    "flat": "has no normals: lit flat now, a face at a time; it was lit as if every face pointed up",
    "strip": "has triangle strips or fans: whole now",
    "lines": "has points or lines: not drawn now; they were stray triangles",
    "bones": "has more than four bones for a vertex: the strongest four move it, not the first four",
    "curve": "has CUBICSPLINE keys: poses follow the curve now; they were wrong",
    "step": "has STEP keys: poses jump now instead of blending",
    "integer": "has rotation keys stored as integers: right now; they were wrong",
    "left out": "has movement or scale keys that are not floats: left out now",
    "times": "a bone turns or scales at more keys than it moves: its movement is in time now",
    "lamp": "glows with the strength in the file now; it was 1. Check lamps made brighter by hand",
    "occlusion": "has an occlusion map on the second texture coordinates: in its place now; such a mesh is "
                 "drawn by the layered shader, which costs more",
    "edge": "not followed: a texture that should clamp or mirror repeats, where its coordinates leave 0 to 1",
    "diffuse": "the diffuse map of a specular-glossiness material has its transform now",
    "second": "not followed: a picture on another texture coordinate set is placed by the first (issue #632)",
}

# The standard slots, which draw from TEXCOORD_0 whatever set the file names (issue #632), as the engine's
# own report (models_gltf_report.rs, `slots`) lists them. Occlusion follows the second set on meshes without
# bones (the "occlusion" entry); the layers', transmission's and fabrics' pictures follow theirs.
FIRST_ONLY = ("baseColorTexture", "metallicRoughnessTexture", "normalTexture", "emissiveTexture",
              "diffuseTexture")


def coordinate_set(slot):
    return slot.get("extensions", {}).get("KHR_texture_transform", {}).get("texCoord", slot.get("texCoord", 0))


def other_sets(material, attributes, skinned, glass):
    """The slots of a material that name another coordinate set, which the mesh has, and are given the first."""
    slots = {**material.get("pbrMetallicRoughness", {}), **material,
             **material.get("extensions", {}).get("KHR_materials_pbrSpecularGlossiness", {})}
    asks = {key: coordinate_set(slots[key]) for key in FIRST_ONLY if isinstance(slots.get(key), dict)}
    shadow = coordinate_set(material.get("occlusionTexture", {}))
    if shadow != 1 or skinned or glass:
        asks["occlusionTexture"] = shadow
    return {key for key, number in asks.items() if number != 0 and f"TEXCOORD_{number}" in attributes}


def read(path):
    """The JSON of a model and its GLB chunk."""
    with open(path, "rb") as file:
        data = file.read()
    if data[:4] != b"glTF":
        return json.loads(data), b""
    size = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20:20 + size]), data[28 + size:]


SEEN = 0.001  # the least change of a position, a quaternion's part or a scale that counts


def values_of(document, chunk, folder, index):
    """The rows of a float accessor, or None when they cannot be read here."""
    accessor = document["accessors"][index]
    view = document.get("bufferViews", [])[accessor["bufferView"]] if "bufferView" in accessor else None
    if view is None or "sparse" in accessor or accessor["componentType"] != 5126:
        return None
    uri = document["buffers"][view["buffer"]].get("uri")
    if uri is not None:
        path = os.path.join(folder, uri)
        if uri.startswith("data:") or not os.path.isfile(path):
            return None
        with open(path, "rb") as file:
            chunk = file.read()
    parts = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}.get(accessor.get("type", "SCALAR"), 1)
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    stride = view.get("byteStride", 4 * parts)
    try:
        return [struct.unpack_from(f"<{parts}f", chunk, start + i * stride) for i in range(accessor["count"])]
    except struct.error:
        return None


def differ(a, b):
    return any(abs(x - y) > SEEN for x, y in zip(a, b))


def at(times, rows, time):
    """The rows blended at a time."""
    after = next((i for i, key in enumerate(times) if key > time), len(times))
    if after == 0 or after == len(times):
        return rows[0 if after == 0 else -1]
    before, span = after - 1, times[after] - times[after - 1]
    share = (time - times[before]) / span
    return [x + (y - x) * share for x, y in zip(rows[before], rows[after])]


def out_of_time(own, used, rows):
    """Whether a movement read at the `used` times was seen to go another way than at its `own`."""
    if None in (own, used, rows) or len(rows) != len(own) or len(used) < len(own):
        return True
    own, used = [time for time, in own], [time for time, in used][:len(own)]
    return own != used and any(differ(at(own, rows, time), at(used, rows, time)) for time in own + used)


def animations(document, chunk, folder, found):
    skins = document.get("skins", [])
    bones = set(skins[0]["joints"]) if skins else set()
    for animation in document.get("animations", []):
        name = animation.get("name", "")
        times, moves = {}, {}
        for channel in animation["channels"]:
            target = channel["target"]
            path = target["path"]
            if target.get("node") not in bones or path not in ("translation", "rotation", "scale"):
                continue
            sampler = animation["samplers"][channel["sampler"]]
            way = sampler.get("interpolation", "LINEAR")
            if way == "CUBICSPLINE":
                found.setdefault("curve", set()).add(name)
            elif way == "STEP":
                rows = values_of(document, chunk, folder, sampler["output"])
                if rows is None or any(differ(a, b) for a, b in zip(rows, rows[1:])):
                    found.setdefault("step", set()).add(name)
            if document["accessors"][sampler["output"]]["componentType"] != 5126:
                found.setdefault("integer" if path == "rotation" else "left out", set()).add(name)
            times.setdefault(target["node"], {})[path] = sampler["input"]
            if path == "translation":
                moves[target["node"]] = sampler["output"], way
        count = lambda index: document["accessors"][index]["count"]
        for node, paths in times.items():
            if "translation" not in paths:
                continue
            own = paths["translation"]
            # The channel whose times the movement was read at: the longest, rotation before movement
            # before scale.
            others = [paths[path] for path in ("rotation", "scale") if path in paths]
            rotation = paths.get("rotation")
            if rotation is not None and count(rotation) >= max(map(count, [own, *others])):
                used = rotation
            elif others and max(map(count, others)) > count(own):
                used = max(others, key=count)
            else:
                continue
            if used == own:
                continue
            output, way = moves[node]
            rows = None if way == "CUBICSPLINE" else values_of(document, chunk, folder, output)
            if out_of_time(*(values_of(document, chunk, folder, index) for index in (own, used)), rows):
                found.setdefault("times", set()).add(name)


def pictures_of(material):
    """The texture slots of a material, the layers' too."""
    for key, value in material.items():
        if isinstance(value, dict):
            if key.endswith("Texture") and "index" in value:
                yield value
            else:
                yield from pictures_of(value)


def edges(document, chunk, folder, found):
    """Textures with another edge than repeating, on meshes whose coordinates pass it."""
    samplers = document.get("samplers", [])
    textures = document.get("textures", [])
    materials = document.get("materials", [])
    for mesh in document.get("meshes", []):
        for primitive in mesh["primitives"]:
            if "material" not in primitive:
                continue
            material = materials[primitive["material"]]
            for slot in pictures_of(material):
                texture = textures[slot["index"]]
                sampler = samplers[texture["sampler"]] if "sampler" in texture else {}
                ways = sampler.get("wrapS", 10497), sampler.get("wrapT", 10497)
                if ways == (10497, 10497):
                    continue
                transform = slot.get("extensions", {}).get("KHR_texture_transform", {})
                coords = f"TEXCOORD_{transform.get('texCoord', slot.get('texCoord', 0))}"
                if coords not in primitive["attributes"]:
                    continue
                rows = values_of(document, chunk, folder, primitive["attributes"][coords])
                (x, y), (w, h) = transform.get("offset", (0, 0)), transform.get("scale", (1, 1))
                # (a turned picture, or coordinates that cannot be read here, counts)
                if rows is None or transform.get("rotation") or any(
                        way != 10497 and not -SEEN <= value * size + start <= 1 + SEEN
                        for row in rows for way, value, size, start in zip(ways, row, (w, h), (x, y))):
                    found.setdefault("edge", set()).add(material.get("name", ""))


def changes(document, chunk=b"", folder="."):
    """{part: names of where it is used}"""
    found = {}
    required = set(document.get("extensionsRequired", []))
    if required - ACCEPTED:
        return {"refused": required - ACCEPTED}
    if required & NOW_ACCEPTED:
        found["loads"] = required & NOW_ACCEPTED
    for mesh in document.get("meshes", []):
        for primitive in mesh["primitives"]:
            mode = primitive.get("mode", 4)
            part = "lines" if mode < 4 else "strip" if mode > 4 else None
            if part:
                found.setdefault(part, set()).add(mesh.get("name", ""))
            if mode >= 4 and "NORMAL" not in primitive["attributes"]:
                found.setdefault("flat", set()).add(mesh.get("name", ""))
            if "JOINTS_1" in primitive["attributes"]:
                found.setdefault("bones", set()).add(mesh.get("name", ""))
    # materials on a mesh without bones that has second coordinates
    second = {primitive.get("material") for mesh in document.get("meshes", [])
              for primitive in mesh["primitives"]
              if "TEXCOORD_1" in primitive["attributes"] and "JOINTS_0" not in primitive["attributes"]}
    materials = document.get("materials", [])
    for mesh in document.get("meshes", []):
        for primitive in mesh["primitives"]:
            if primitive.get("material") is None:
                continue
            material = materials[primitive["material"]]
            attributes = primitive["attributes"]
            glass = material.get("extensions", {}).get("KHR_materials_transmission", {}) \
                .get("transmissionFactor", 0) > 0
            for key in other_sets(material, attributes, "JOINTS_0" in attributes, glass):
                found.setdefault("second", set()).add(f"{material.get('name', '')} {key}".strip())
    for index, material in enumerate(document.get("materials", [])):
        extensions = material.get("extensions", {})
        strength = extensions.get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1.0)
        if strength != 1.0 and any(material.get("emissiveFactor", [])):
            found.setdefault("lamp", set()).add(f"{material.get('name', '')} {strength:g}")
        shadow = material.get("occlusionTexture", {})
        moved = shadow.get("extensions", {}).get("KHR_texture_transform", {})
        glass = extensions.get("KHR_materials_transmission", {}).get("transmissionFactor", 0) > 0
        if moved.get("texCoord", shadow.get("texCoord", 0)) == 1 and not glass and index in second:
            found.setdefault("occlusion", set()).add(material.get("name", ""))
        diffuse = extensions.get("KHR_materials_pbrSpecularGlossiness", {}).get("diffuseTexture", {})
        own = "baseColorTexture" in material.get("pbrMetallicRoughness", {})
        if not own and "KHR_texture_transform" in diffuse.get("extensions", {}):
            found.setdefault("diffuse", set()).add(material.get("name", ""))
    animations(document, chunk, folder, found)
    edges(document, chunk, folder, found)
    return found


NOT_COOKED = ("clearcoat", "sheen", "anisotropy", "iridescence")


def cooked_specular(document):
    """For geometry cooked before recipe 6 (issue #652). Of the materials that bloom-cook put into it and
    that have KHR_materials_specular or KHR_materials_ior: the names of those with other values than the
    defaults, and how many have the defaults. The engine refuses a cooked file with one of the first
    kind, as a whole."""
    skinned = {node["mesh"] for node in document.get("nodes", []) if "mesh" in node and "skin" in node}
    used = {primitive["material"]
            for index, mesh in enumerate(document.get("meshes", [])) if index not in skinned
            for primitive in mesh["primitives"]
            if "material" in primitive and primitive.get("mode", 4) == 4 and not primitive.get("targets")}
    differ, default = [], 0
    for index in sorted(used):
        material = document["materials"][index]
        extensions = material.get("extensions", {})
        specular = extensions.get("KHR_materials_specular")
        ior = extensions.get("KHR_materials_ior")
        if specular is None and ior is None:
            continue
        # Masked ones are cooked, but the ordinary path draws them and the engine does not mind.
        if material.get("alphaMode", "OPAQUE") != "OPAQUE":
            continue
        if any(f"KHR_materials_{name}" in extensions for name in NOT_COOKED):
            continue
        if extensions.get("KHR_materials_transmission", {}).get("transmissionFactor", 0) > 0:
            continue
        specular = specular or {}
        if ((ior or {}).get("ior", 1.5) != 1.5 or specular.get("specularFactor", 1) != 1
                or any(value != 1 for value in specular.get("specularColorFactor", []))
                or "specularTexture" in specular or "specularColorTexture" in specular):
            differ.append(material.get("name") or f"material {index}")
        else:
            default += 1
    return differ, default


def models(paths):
    for path in paths:
        if os.path.isfile(path):
            yield path
        for folder, folders, files in os.walk(path):
            folders.sort()
            for name in sorted(files):
                if name.lower().endswith((".glb", ".gltf")):
                    yield os.path.join(folder, name)


def self_test():
    times = struct.pack("<5f", 0, 2, 0, 1, 2)
    bones = {
        "skins": [{"joints": [0]}],
        "buffers": [{"byteLength": 20}],
        "bufferViews": [{"buffer": 0, "byteLength": 8}, {"buffer": 0, "byteOffset": 8, "byteLength": 12}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 2},
                      {"bufferView": 1, "componentType": 5126, "count": 3},
                      {"componentType": 5126, "count": 2}, {"componentType": 5122, "count": 3}],
        "animations": [{"name": "walk",
                        "samplers": [{"input": 0, "output": 2}, {"input": 1, "output": 3},
                                     {"input": 0, "output": 2, "interpolation": "STEP"}],
                        "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}},
                                     {"sampler": 1, "target": {"node": 0, "path": "rotation"}},
                                     {"sampler": 2, "target": {"node": 0, "path": "scale"}},
                                     {"sampler": 2, "target": {"node": 9, "path": "scale"}}]}],
    }
    assert set(changes(bones, times)) == {"times", "integer", "step"}, changes(bones, times)
    # with the positions at hand: standing still is not listed, nor is a step between equal values
    for end, expected in ((0.0, {"integer"}), (1.0, {"times", "integer", "step"})):
        moved = json.loads(json.dumps(bones))
        moved["bufferViews"].append({"buffer": 0, "byteOffset": 20, "byteLength": 24})
        moved["accessors"][2] = {"bufferView": 2, "componentType": 5126, "count": 2, "type": "VEC3"}
        seen = changes(moved, times + struct.pack("<6f", 0, 0, 0, end, 0, 0))
        assert set(seen) == expected, (end, seen)
    bones["animations"][0]["samplers"][1]["input"] = 0
    assert set(changes(bones, times)) == {"integer", "step"}, changes(bones, times)
    lamp = {"name": "lamp", "emissiveFactor": [1, 1, 1],
            "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 10}}}
    moved = {"index": 0, "extensions": {"KHR_texture_transform": {"scale": [2, 2]}}}
    wall = {"extensions": {"KHR_materials_pbrSpecularGlossiness": {"diffuseTexture": moved}}}
    rest = {
        "extensionsRequired": ["KHR_materials_emissive_strength"],
        "materials": [lamp, wall, {**lamp, "emissiveFactor": [0, 0, 0]}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}},
                                   {"attributes": {"POSITION": 0, "NORMAL": 1}, "mode": 5},
                                   {"attributes": {"POSITION": 0}, "mode": 1},
                                   {"attributes": {"NORMAL": 1, "JOINTS_1": 2}}]}],
    }
    assert set(changes(rest)) == {"loads", "lamp", "diffuse", "flat", "strip", "lines", "bones"}, changes(rest)
    assert changes(rest)["lamp"] == {"lamp 10"}
    for far, way, expected in ((1.0, 33071, set()), (2.0, 33071, {"edge"}), (2.0, 10497, set())):
        sign = {"samplers": [{"wrapS": way}], "textures": [{"source": 0, "sampler": 0}],
                "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
                "buffers": [{"byteLength": 16}], "bufferViews": [{"buffer": 0, "byteLength": 16}],
                "accessors": [{"bufferView": 0, "componentType": 5126, "count": 2, "type": "VEC2"}],
                "meshes": [{"primitives": [{"attributes": {"NORMAL": 1, "TEXCOORD_0": 0}, "material": 0}]}]}
        assert set(changes(sign, struct.pack("<4f", 0, 0, far, 1))) == expected, (far, way)
    placed = {"name": "wall", "occlusionTexture": {"index": 0, "texCoord": 1}}
    for attributes, expected in (({}, set()), ({"TEXCOORD_1": 2}, {"occlusion"}),
                                 ({"TEXCOORD_1": 2, "JOINTS_0": 3}, {"second"})):
        mesh = {"primitives": [{"attributes": {"NORMAL": 1, **attributes}, "material": 0}]}
        walls = {"textures": [{"source": 0}], "materials": [placed], "meshes": [mesh]}
        assert set(changes(walls)) == expected, attributes
    # (issue #632) base colour on the second set is listed; so is occlusion on a skinned mesh
    coloured = {"name": "sign", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0, "texCoord": 1}}}
    for material, attributes, expected in (
            (coloured, {"TEXCOORD_1": 2}, {"second": {"sign baseColorTexture"}}),
            (coloured, {}, {}),
            (placed, {"TEXCOORD_1": 2, "JOINTS_0": 3}, {"second": {"wall occlusionTexture"}})):
        mesh = {"primitives": [{"attributes": {"NORMAL": 1, **attributes}, "material": 0}]}
        seen = changes({"textures": [{"source": 0}], "materials": [material], "meshes": [mesh]})
        assert seen == expected, (material, attributes, seen)
    assert set(changes({"extensionsRequired": ["KHR_draco_mesh_compression"]})) == {"refused"}
    assert changes({"meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}}]}]}) == {}
    plain = {"KHR_materials_specular": {"specularColorFactor": [1, 1, 1]}, "KHR_materials_ior": {"ior": 1.5}}
    water = {"name": "water", "extensions": {"KHR_materials_ior": {"ior": 1.33}}}
    picture = {"extensions": {"KHR_materials_specular": {"specularTexture": {"index": 0}}}}
    coat = {"extensions": {**water["extensions"], "KHR_materials_clearcoat": {}}}
    materials = [{"extensions": plain}, water, picture, coat, {**water, "alphaMode": "MASK"}, {}, water, water]
    cooked = {
        "materials": materials,
        "meshes": [{"primitives": [{"material": index} for index in range(6)]},
                   {"primitives": [{"material": 6}]},
                   {"primitives": [{"material": 7, "mode": 5}, {"material": 7, "targets": [{}]}]}],
        "nodes": [{"mesh": 0}, {"mesh": 1, "skin": 0}, {"mesh": 2}],
    }
    assert cooked_specular(cooked) == (["water", "material 2"], 1), cooked_specular(cooked)
    print("self-test passed")


def main():
    if "--self-test" in sys.argv[1:]:
        return self_test()
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    total, listed, uses = 0, 0, {}
    refused, differing, default = [], 0, 0
    for path in models(sys.argv[1:]):
        total += 1
        try:
            document, chunk = read(path)
            found = changes(document, chunk, os.path.dirname(path))
            names, defaults = cooked_specular(document)
        except (OSError, ValueError, LookupError, TypeError, struct.error) as error:
            print(f"{path}\n  cannot be read here: {error!r}")
            continue
        default += defaults
        if names:
            differing += len(names)
            refused.append((path, names))
        if not found:
            continue
        listed += 1
        print(path)
        for part, names in found.items():
            uses[part] = uses.get(part, 0) + 1
            names = sorted(name for name in names if name)
            more = f" and {len(names) - 5} more" if len(names) > 5 else ""
            print(f"  {WHAT[part]}" + (f" [{', '.join(names[:5])}{more}]" if names else ""))
    print(f"\n{listed} of {total} models are listed.")
    for part, count in sorted(uses.items(), key=lambda use: -use[1]):
        print(f"{count:5}  {WHAT[part]}")
    print("\nNot new: cooked geometry that the engine refuses, because a material in it has specular or IOR")
    print("values that the cooked path does not know. Such a model is drawn the ordinary way. Cooked again with")
    print("geometry recipe 6 or later, only those materials are.")
    for path, names in refused:
        more = f" and {len(names) - 5} more" if len(names) > 5 else ""
        print(f"  {path} [{', '.join(names[:5])}{more}]")
    print(f"{len(refused)} of {total} models, {differing} materials. {default} more materials have the "
          "extensions with the default values, which does no harm.")


if __name__ == "__main__":
    main()
