#!/usr/bin/env python3
"""bgpu's two lists of what a GPU backend provides, kept to the backends and to the engine's calls.

    python3 tools/gpu_interface.py               print the engine's pairs (type, method), and how the lists differ
    python3 tools/gpu_interface.py --check       exit 1 if either list is off (CI, the gpu-facade job)
    python3 tools/gpu_interface.py --check-api   the same for bgpu's API list alone
    python3 tools/gpu_interface.py --self-test   show that a pair taken out of each list is reported

The pairs: every `pub fn` in an inherent `impl` of a type one of bgpu's four native backends exports (Metal, Vulkan,
Direct3D 12, WebGPU: the names in its `native/mod.rs`). A pair all four have must be in a list as it is; a pair only
some have must be in it under a `#[cfg(...)]` that says where it applies. A list: its `mod <type>` blocks, one
function per method, named as the method.

- bgpu's API (native/bgpu/src/gpu/api.rs): every pair, less the pairs in `API_EXCLUDED`. It is the work list of a
  backend written from scratch, and the external template (native/bgpu/tests/external_backend_template) must have
  every pair it lists plainly.
- The engine's (native/shared/src/gpu_interface.rs): the pairs whose name is called anywhere outside bgpu's
  backends (`.name(` or `::name(`: the engine library, its tests, the platform crates, bgpu's tests), less the pairs
  in `EXCLUDED`; each must be in the API list too.

So a backend method added to all four and not to the API fails, a renderer change that starts calling a method the
engine's list lacks fails, and so does an engine entry nothing calls. This checks names; Rust checks the types, by
compiling both lists against every backend.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_facade import tokenize  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GPU = ROOT / "native/bgpu/src/gpu"
BACKENDS = ("metal/native", "vulkan/native", "d3d12/native", "webgpu/native")
API = GPU / "api.rs"
INTERFACE = ROOT / "native/shared/src/gpu_interface.rs"
# The template of an external backend with no base (every body todo!()): it must have every method
# api.rs lists plainly, or the external-backend CI step stops compiling (as after #510).
TEMPLATE = ROOT / "native/bgpu/tests/external_backend_template"
SEARCHED = ROOT / "native"
# The backends, the engine's list (it calls every method it lists), and the external template and stubs (a
# backend, not a caller).
NOT_SEARCHED = (
    "native/bgpu/src/gpu/",
    "native/third_party/",
    "native/shared/src/gpu_interface.rs",
    "native/bgpu/tests/external_backend_",
)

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

# Pairs bgpu's API leaves out, with why.
API_EXCLUDED = {
    ("Device", "framebuffers_made"): "Vulkan's own test hook (native/bgpu/tests/vulkan_surface.rs)",
    ("ErrorScope", "pop"): "the scope's type is not exported by every backend; device::push_error_scope's entry pops it",
    ("CarriedErrorScopes", "run"): "the type is not exported by every backend; device::carry_error_scopes's entry runs it",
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


# A cfg that keeps an entry from the external-backend seam alone (its types are the external backend's own): the
# entry is plain for the four backends, and not asked of the template.
SEAM_ONLY = "not(bloom_external)"


def listed(path):
    """{(type, method): under a cfg} for every function in a list's `mod <type>` blocks, by the module's
    snake-case name. A `#[cfg(not(bloom_external))]` gives SEAM_ONLY, which `held` takes as plain."""
    src, code = code_tokens(path)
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
                    if cfg:
                        start = max(n for n in range(max(back - 40, 0), back) if text(code[n]) == "cfg")
                        if "".join(text(t) for t in code[start + 2:back - 1]) == SEAM_ONLY:
                            cfg = SEAM_ONLY
                    pairs[(module, text(code[k + 1]))] = cfg
                k += 1
            i = k
        else:
            i += 1
    return pairs


def held(name, have, every, only):
    """What is wrong with a list that must hold `every` plainly and `only` under a cfg, and nothing else."""
    problems = []
    for t, m in sorted(every):
        key = (snake(t), m)
        if key not in have:
            problems.append(f"{name} lacks {key[0]}::{m}, which every backend has")
        elif have[key] and have[key] != SEAM_ONLY:
            problems.append(f"{name} lists {key[0]}::{m} under a cfg, but every backend has it: list it plainly")
    for t, m in sorted(only):
        key = (snake(t), m)
        if key not in have:
            problems.append(f"{name} lacks {key[0]}::{m}, which some backends have: "
                            "list it under the cfg it applies under, or exclude it with why")
        elif have[key] in (False, SEAM_ONLY):
            problems.append(f"{name} lists {key[0]}::{m} plainly, but not every backend has it: give it its cfg")
    wanted = {(snake(t), m) for t, m in every | only}
    for module, m in sorted(set(have) - wanted):
        problems.append(f"{name} lists {module}::{m}, which it should not: no backend has it, or it is excluded"
                        + (", or the code outside bgpu does not call it" if name == "gpu_interface.rs" else ""))
    return problems


def pairs():
    """(every, some): the pairs all four backends have, and those only some have."""
    per_backend = []
    for backend in BACKENDS:
        types = exported_types(backend)
        if not types:
            raise SystemExit(f"gpu_interface: {backend}/mod.rs exports no types: the parse is broken")
        per_backend.append(methods(backend, types))
    common = set.intersection(*per_backend)
    return common, set.union(*per_backend) - common


def api_problems(common, some, api):
    problems = held("api.rs", api, common - API_EXCLUDED.keys(), some - API_EXCLUDED.keys())
    # GPU / an absolute path is that path: `methods` reads the template's folder as a backend's.
    types = template_types()
    if not types:
        raise SystemExit("gpu_interface: the external template's mod.rs exports no types: the parse is broken")
    template = {(snake(t), m) for t, m in methods(TEMPLATE, types)}
    by_module = {snake(t) for t in types}
    for module in sorted({module for (module, m), cfg in api.items() if not cfg} - by_module):
        problems.append(f"the external template exports no type for {module}, which api.rs lists plainly: "
                        "add it to its mod.rs, with its methods")
    for module, m in sorted(api):
        if not api[(module, m)] and module in by_module and (module, m) not in template:
            problems.append(f"the external template ({TEMPLATE.relative_to(ROOT).as_posix()}) lacks {module}::{m}, "
                            "which api.rs lists: add it, its body todo!()")
    return problems


def engine_problems(common, some, api, have):
    called = called_names()
    every = {(t, m) for t, m in common if m in called and (t, m) not in EXCLUDED}
    only = {(t, m) for t, m in some if m in called and (t, m) not in EXCLUDED}
    if len(every) < 20:
        raise SystemExit(f"gpu_interface: only {len(every)} pairs found: the parse is broken")
    problems = held("gpu_interface.rs", have, every, only)
    for module, m in sorted(set(have) - set(api)):
        problems.append(f"gpu_interface.rs lists {module}::{m}, which api.rs does not: the engine's list is a subset")
    return every, only, problems


def self_test(common, some, api, have):
    """Each list, one entry taken out, must be reported; and the lists as they are must not."""
    failures = 0
    for name, check, listing in (
        ("api.rs", lambda a: api_problems(common, some, a), api),
        ("gpu_interface.rs", lambda h: engine_problems(common, some, api, h)[2], have),
    ):
        plain = sorted(k for k, cfg in listing.items() if not cfg)
        if not plain:
            print(f"gpu_interface self-test: {name} has no plain entries: the parse is broken")
            return 1
        for key in (plain[0], plain[len(plain) // 2], plain[-1]):
            short = {k: v for k, v in listing.items() if k != key}
            found = [p for p in check(short) if f"lacks {key[0]}::{key[1]}," in p]
            print(f"gpu_interface self-test: {name} without {key[0]}::{key[1]}: "
                  + ("reported" if found else "NOT REPORTED"))
            failures += not found
    return 1 if failures else 0


def main():
    args = sys.argv[1:]
    common, some = pairs()
    for pair in EXCLUDED.keys() | API_EXCLUDED.keys():
        if pair not in common | some:
            print(f"gpu_interface: an exclusion names {pair[0]}::{pair[1]}, which no backend has: take it out")
            return 1
    api, have = listed(API), listed(INTERFACE)
    if "--self-test" in args:
        return self_test(common, some, api, have)
    problems = api_problems(common, some, api)
    summary = (f"gpu_interface: api.rs {sum(not c for c in api.values())} plain, "
               f"{sum(c == SEAM_ONLY for c in api.values())} past the seam only, "
               f"{sum(bool(c) and c != SEAM_ONLY for c in api.values())} under a cfg, "
               f"{len(API_EXCLUDED)} excluded")
    if "--check-api" not in args:
        every, only, engine = engine_problems(common, some, api, have)
        problems += engine
        if "--check" not in args:
            for t, m in sorted(every):
                print(f"{t}::{m}")
            for t, m in sorted(only):
                print(f"{t}::{m} (some backends)")
        summary += (f"; the engine's: {len(every)} pairs every backend has, {len(only)} under a cfg, "
                    f"{len(EXCLUDED)} excluded")
    for problem in problems:
        print(f"gpu_interface: {problem}")
    print(f"{summary}; {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
