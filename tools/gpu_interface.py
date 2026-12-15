#!/usr/bin/env python3
"""What a GPU backend must provide: the list in native/bgpu/src/gpu/interface.rs, kept to what the renderer uses.

    python3 tools/gpu_interface.py           print the pairs (type, method) the list must hold, and how it differs
    python3 tools/gpu_interface.py --check   exit 1 if the list and the pairs differ (CI, the gpu-facade job)

The pairs: every `pub fn` in an inherent `impl` of a type one of Bloom's four native backends exports (Metal, Vulkan,
Direct3D 12, WebGPU: the names in its `native/mod.rs`) whose name is called anywhere outside native/bgpu/src/gpu
(`.name(` or `::name(`: the library, its tests, the platform crates), less the pairs in `EXCLUDED`. A pair all four
have must be in the list as it is; a pair only some have must be in it under a `#[cfg(...)]` that says where it
applies. The list: interface.rs's `mod <type>` blocks, one function per method, named as the method.

So a renderer change that starts calling a backend method the list lacks fails, and so does a list entry nothing
calls. This checks names; Rust checks the types, by compiling the list against every backend.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_facade import tokenize  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GPU = ROOT / "native/bgpu/src/gpu"
BACKENDS = ("metal/native", "vulkan/native", "d3d12/native", "webgpu/native")
INTERFACE = GPU / "interface.rs"
# The template of an external backend with no base (every body todo!()): it must have every method
# interface.rs lists plainly, or the external-backend CI step stops compiling (as after #510).
TEMPLATE = ROOT / "native/shared/tests/external_backend_template"
SEARCHED = ROOT / "native"
NOT_SEARCHED = ("native/bgpu/src/gpu/", "native/third_party/")

# A name is taken as called if anything outside the folder calls it, so a name called on something else keeps its pair
# in: that only makes the list ask more of a backend, never less. A pair that must be left out goes here, with why.
EXCLUDED = {
    ("Device", "framebuffers_made"): "Vulkan's own test hook, called only by native/bgpu/tests/vulkan_surface.rs",
    ("Buffer", "destroy"): "not the renderer's; the one call of that name outside gpu/ is watchOS's scene::destroy",
    ("Texture", "destroy"): "not the renderer's; the one call of that name outside gpu/ is watchOS's scene::destroy",
    ("QuerySet", "destroy"): "not the renderer's; the one call of that name outside gpu/ is watchOS's scene::destroy",
    ("RenderPipeline", "get_bind_group_layout"): "WebGPU's alone; the calls are on compute pipelines, listed there",
    ("ErrorScope", "pop"): "the scope's type is not exported by every backend; device::push_error_scope's entry pops it",
}


def code_tokens(path):
    src = path.read_text(encoding="utf-8")
    return src, [t for t in tokenize(src) if t[0] not in ("space", "line_comment", "block_comment")]


def exported_types(backend):
    """The type names a backend's native/mod.rs exports with `pub use module::{...}` or `pub use module::Name`."""
    src = (GPU / backend / "mod.rs").read_text(encoding="utf-8")
    names = set()
    for m in re.finditer(r"(?m)^pub use (\w+)::(\{[^}]*\}|\w+);", src):
        if m.group(1) in ("super", "crate", "self"):
            continue
        names.update(n for n in re.findall(r"\b([A-Z]\w*)\b", m.group(2)))
    return names


def template_types():
    """The type names the template's `pub mod native` exports (`pub use super::module::{...}`)."""
    src = (TEMPLATE / "mod.rs").read_text(encoding="utf-8")
    names = set()
    for m in re.finditer(r"pub use super::\w+::(\{[^}]*\}|\w+);", src):
        names.update(re.findall(r"\b([A-Z]\w*)\b", m.group(1)))
    return names


def methods(backend, types):
    """(type, method) for every `pub fn` at the top of an inherent `impl` of one of `types` in the backend."""
    pairs = set()
    for path in sorted((GPU / backend).rglob("*.rs")):
        src, code = code_tokens(path)
        text = lambda t: src[t[1]:t[2]]
        i = 0
        while i < len(code):
            if text(code[i]) != "impl":
                i += 1
                continue
            # impl<...> Type<...> { ... }, not impl Trait for Type
            j, depth = i + 1, 0
            head = []
            while j < len(code) and not (depth == 0 and text(code[j]) == "{"):
                t = text(code[j])
                if t == "<":
                    depth += 1
                elif t == ">":
                    depth -= 1
                elif t == ";":
                    break
                if depth == 0:
                    head.append(t)
                j += 1
            if j >= len(code) or text(code[j]) != "{":
                i = j
                continue
            words = [w for w in head if re.fullmatch(r"\w+", w)]
            if "for" in words or not words or words[-1] not in types:
                i = j
                continue
            owner = words[-1]
            k, depth = j + 1, 1
            while k < len(code) and depth:
                t = text(code[k])
                if t == "{":
                    depth += 1
                elif t == "}":
                    depth -= 1
                elif depth == 1 and t == "pub" and k + 2 < len(code):
                    # pub fn / pub const fn / pub unsafe fn; not pub(crate) or pub(super)
                    if text(code[k + 1]) != "(":
                        n = k + 1
                        while n < len(code) and text(code[n]) in ("const", "unsafe", "async"):
                            n += 1
                        if text(code[n]) == "fn":
                            pairs.add((owner, text(code[n + 1])))
                k += 1
            i = k
    return pairs


def called_names():
    """Every name called as a method or an associated function outside the backends' folder."""
    names = set()
    for path in SEARCHED.rglob("*.rs"):
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith(NOT_SEARCHED) or "/target/" in rel:
            continue
        src, code = code_tokens(path)
        for a, b, c in zip(code, code[1:], code[2:]):
            if src[a[1]:a[2]] in (".", "::") and b[0] == "ident" and src[c[1]:c[2]] in ("(", "::"):
                names.add(src[b[1]:b[2]])
    return names


def snake(name):
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def listed():
    """{(type, method): under a cfg} for every function in interface.rs's `mod <type>` blocks, by the module's
    snake-case name."""
    src, code = code_tokens(INTERFACE)
    text = lambda t: src[t[1]:t[2]]
    pairs, i = {}, 0
    while i < len(code):
        if text(code[i]) == "mod" and i + 2 < len(code) and text(code[i + 2]) == "{":
            module = text(code[i + 1])
            k, depth = i + 3, 1
            while k < len(code) and depth:
                t = text(code[k])
                depth += (t == "{") - (t == "}")
                if depth == 1 and t == "fn":
                    # `#[cfg(...)]` just before the function (and before `unsafe`, if any)
                    back = k - 1
                    while back > 0 and text(code[back]) in ("unsafe", "pub"):
                        back -= 1
                    cfg = text(code[back]) == "]" and any(
                        text(code[n]) == "cfg" and text(code[n - 1]) == "[" for n in range(max(back - 40, 0), back)
                    )
                    pairs[(module, text(code[k + 1]))] = cfg
                k += 1
            i = k
        else:
            i += 1
    return pairs


def main():
    check = "--check" in sys.argv[1:]
    per_backend = []
    for backend in BACKENDS:
        types = exported_types(backend)
        if not types:
            print(f"gpu_interface: {backend}/mod.rs exports no types: the parse is broken")
            return 1
        per_backend.append(methods(backend, types))
    common = set.intersection(*per_backend)
    some = set.union(*per_backend) - common
    called = called_names()
    for pair in EXCLUDED:
        if pair not in common | some:
            print(f"gpu_interface: EXCLUDED names {pair[0]}::{pair[1]}, which no backend has: take it out")
            return 1
    every = {(t, m) for t, m in common if m in called and (t, m) not in EXCLUDED}
    only = {(t, m) for t, m in some if m in called and (t, m) not in EXCLUDED}
    if len(every) < 20:
        print(f"gpu_interface: only {len(every)} pairs found: the parse is broken")
        return 1
    have = listed()
    problems = []
    for t, m in sorted(every):
        key = (snake(t), m)
        if key not in have:
            problems.append(f"interface.rs lacks {key[0]}::{m}, which the code outside gpu/ calls and every backend has")
        elif have[key]:
            problems.append(f"interface.rs lists {key[0]}::{m} under a cfg, but every backend has it: list it plainly")
    for t, m in sorted(only):
        key = (snake(t), m)
        if key not in have:
            problems.append(f"interface.rs lacks {key[0]}::{m}, which the code outside gpu/ calls and some backends have: "
                            "list it under the cfg it applies under, or put it in EXCLUDED with why")
        elif not have[key]:
            problems.append(f"interface.rs lists {key[0]}::{m} plainly, but not every backend has it: give it its cfg")
    # GPU / an absolute path is that path: `methods` reads the template's folder as a backend's.
    types = template_types()
    if not types:
        print("gpu_interface: the external template's mod.rs exports no types: the parse is broken")
        return 1
    template = {(snake(t), m) for t, m in methods(TEMPLATE, types)}
    by_module = {snake(t) for t in types}
    for module in sorted({module for (module, m), cfg in have.items() if not cfg} - by_module):
        problems.append(f"the external template exports no type for {module}, which interface.rs lists plainly: "
                        "add it to its mod.rs, with its methods")
    for module, m in sorted(have):
        if not have[(module, m)] and module in by_module and (module, m) not in template:
            problems.append(f"the external template ({TEMPLATE.relative_to(ROOT).as_posix()}) lacks {module}::{m}, "
                            "which interface.rs lists: add it, its body todo!()")
    wanted = {(snake(t), m) for t, m in every | only}
    for module, m in sorted(set(have) - wanted):
        problems.append(f"interface.rs lists {module}::{m}, which the code outside gpu/ does not call or no backend has")
    if not check:
        for t, m in sorted(every):
            print(f"{t}::{m}")
        for t, m in sorted(only):
            print(f"{t}::{m} (some backends)")
    for problem in problems:
        print(f"gpu_interface: {problem}")
    print(f"gpu_interface: {len(every)} pairs every backend has, {len(only)} under a cfg, {len(EXCLUDED)} excluded, "
          f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
