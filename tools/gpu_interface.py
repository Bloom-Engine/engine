#!/usr/bin/env python3
"""What a GPU backend must provide: the list in native/shared/src/gpu/interface.rs, kept to what the renderer uses.

    python3 tools/gpu_interface.py           print the pairs (type, method) the list must hold, and how it differs
    python3 tools/gpu_interface.py --check   exit 1 if the list and the pairs differ (CI, the gpu-facade job)

The pairs: every `pub fn` in an inherent `impl` of a type each of Bloom's four native backends exports (Metal,
Vulkan, Direct3D 12, WebGPU: the names in its `native/mod.rs`), that all four have, and whose name is called
anywhere outside native/shared/src/gpu (`.name(` or `::name(`), less the names in `EXCLUDED`. The list:
interface.rs's `mod <type>` blocks, one function per method, named as the method.

So a renderer change that starts calling a backend method the list lacks fails, and so does a list entry nothing
calls. This checks names; Rust checks the types, by compiling the list against every backend.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_facade import tokenize  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GPU = ROOT / "native/shared/src/gpu"
BACKENDS = ("metal/native", "vulkan/native", "d3d12/native", "webgpu/native")
INTERFACE = GPU / "interface.rs"
SEARCHED = ROOT / "native"
NOT_SEARCHED = ("native/shared/src/gpu/", "native/third_party/", "native/tvos/metal-patched/")

# A name is taken as called if anything outside the folder calls it, so a name the renderer calls on something else
# keeps its pair in: that only makes the list ask more of a backend, never less. Nothing is left out today; a name
# that must be goes here, with its reason.
EXCLUDED = {}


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
    """(type, method) for every function in interface.rs's `mod <type>` blocks, by the module's snake-case name."""
    src, code = code_tokens(INTERFACE)
    text = lambda t: src[t[1]:t[2]]
    pairs, i = set(), 0
    while i < len(code):
        if text(code[i]) == "mod" and i + 2 < len(code) and text(code[i + 2]) == "{":
            module = text(code[i + 1])
            k, depth = i + 3, 1
            while k < len(code) and depth:
                t = text(code[k])
                depth += (t == "{") - (t == "}")
                if depth == 1 and t == "fn":
                    pairs.add((module, text(code[k + 1])))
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
    called = called_names()
    wanted = {(t, m) for t, m in common if m in called and m not in EXCLUDED}
    if len(wanted) < 20:
        print(f"gpu_interface: only {len(wanted)} pairs found: the parse is broken")
        return 1
    want = {(snake(t), m) for t, m in wanted}
    have = listed()
    missing, extra = sorted(want - have), sorted(have - want)
    if not check:
        for t, m in sorted(wanted):
            print(f"{t}::{m}")
    for t, m in missing:
        print(f"gpu_interface: interface.rs lacks {t}::{m}, which the renderer calls and every backend has")
    for t, m in extra:
        print(f"gpu_interface: interface.rs lists {t}::{m}, which the renderer does not call or a backend lacks")
    print(f"gpu_interface: {len(want)} pairs, {len(missing)} missing, {len(extra)} extra")
    return 1 if missing or extra else 0


if __name__ == "__main__":
    sys.exit(main())
