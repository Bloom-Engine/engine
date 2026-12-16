#!/usr/bin/env python3
"""The engine's list of what a GPU backend provides (native/shared/src/gpu_interface.rs), kept to its calls and to
bgpu's API list.

    python3 tools/gpu_interface.py               print the engine's pairs (type, method), and how the lists differ
    python3 tools/gpu_interface.py --check       exit 1 if either list is off (CI, shared-tests on Linux)
    python3 tools/gpu_interface.py --check-api   the same for bgpu's API list alone
    python3 tools/gpu_interface.py --self-test   show that a pair taken out of each list is reported

bgpu's own check, ci/api_check.py in bgpu's source, holds bgpu's API list (src/gpu/api.rs) to its four backends and
its external template. This tool runs it on the bgpu Cargo resolves for the engine (tools/bgpu_source.py:
native/bgpu now, the pinned git revision once bgpu is its own repository), imports it, and adds the engine's half:

- The engine's list: the pairs whose name is called anywhere outside bgpu's backends (`.name(` or `::name(`: the
  engine library, its tests, the platform crates), less the pairs in `EXCLUDED`; each must be in the API list too.

So a backend method added to all four and not to the API fails, a renderer change that starts calling a method the
engine's list lacks fails, and so does an engine entry nothing calls. This checks names; Rust checks the types, by
compiling both lists against every backend. bgpu's source that cannot be found is a failure, never a pass.
"""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bgpu_source import NotFound, bgpu_source  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INTERFACE = ROOT / "native/shared/src/gpu_interface.rs"
SEARCHED = ROOT / "native"
# The backends, the engine's list (it calls every method it lists), and the external template and stubs (a
# backend, not a caller).
NOT_SEARCHED = (
    "native/bgpu/src/gpu/",
    "native/third_party/",
    "native/shared/src/gpu_interface.rs",
    "native/bgpu/tests/external_backend_",
)


def bgpu_api_check():
    """bgpu's ci/api_check.py, from the bgpu Cargo resolves, as a module; the run stops loudly without it."""
    try:
        folder = bgpu_source()
    except NotFound as reason:
        raise SystemExit(f"gpu_interface: bgpu's source cannot be found, so nothing is checked: {reason}")
    path = folder / "ci/api_check.py"
    if not path.is_file():
        raise SystemExit(f"gpu_interface: {path} is missing, so nothing is checked")
    spec = importlib.util.spec_from_file_location("bgpu_api_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not module.API.is_file():
        raise SystemExit(f"gpu_interface: bgpu's {module.API} is missing, so nothing is checked")
    return module


bgpu = bgpu_api_check()
code_tokens = bgpu.code_tokens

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


def engine_problems(common, some, api, have):
    called = called_names()
    every = {(t, m) for t, m in common if m in called and (t, m) not in EXCLUDED}
    only = {(t, m) for t, m in some if m in called and (t, m) not in EXCLUDED}
    if len(every) < 20:
        raise SystemExit(f"gpu_interface: only {len(every)} pairs found: the parse is broken")
    problems = bgpu.held("gpu_interface.rs", have, every, only, called=True)
    for module, m in sorted(set(have) - set(api)):
        problems.append(f"gpu_interface.rs lists {module}::{m}, which api.rs does not: the engine's list is a subset")
    return every, only, problems


def self_test(common, some, api, have):
    """Each list, one entry taken out, must be reported; and the lists as they are must not."""
    failures = bgpu.self_test_list("api.rs", lambda a: bgpu.api_problems(common, some, a), api)
    failures += bgpu.self_test_list("gpu_interface.rs", lambda h: engine_problems(common, some, api, h)[2], have)
    return 1 if failures else 0


def main():
    args = sys.argv[1:]
    common, some = bgpu.pairs()
    wrong = bgpu.exclusions_problems(EXCLUDED.keys() | bgpu.API_EXCLUDED.keys(), common, some)
    for problem in wrong:
        print(f"gpu_interface: {problem}")
    if wrong:
        return 1
    api, have = bgpu.listed(bgpu.API), bgpu.listed(INTERFACE)
    if "--self-test" in args:
        return self_test(common, some, api, have)
    problems = bgpu.api_problems(common, some, api)
    summary = f"gpu_interface: {bgpu.api_summary(api)}"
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
