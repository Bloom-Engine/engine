#!/usr/bin/env python3
"""bgpu's API list (src/gpu/api.rs), kept to the four backends and to the external template.

    python3 ci/api_check.py --check       exit 1 if api.rs, the backends or the template disagree (CI)
    python3 ci/api_check.py --self-test   show that a pair taken out of api.rs is reported

The pairs: every `pub fn` in an inherent `impl` of a type one of bgpu's four native backends exports (Metal, Vulkan,
Direct3D 12, WebGPU: the names in its `native/mod.rs`). A pair all four have must be in api.rs as it is; a pair only
some have must be in it under a `#[cfg(...)]` that says where it applies; the pairs in `API_EXCLUDED` are left out,
with why. A list: its `mod <type>` blocks, one function per method, named as the method. api.rs is the work list of
a backend written from scratch, and the external template (tests/external_backend_template) must have every pair it
lists plainly.

A program on bgpu may keep its own list of the pairs it calls, a subset of api.rs, checked with this module's
functions: its tool imports this file from the bgpu its Cargo resolves, so the list is held to that bgpu. This checks
names; Rust checks the types, by compiling the lists against every backend.
"""
import re
import sys
from pathlib import Path

BGPU = Path(__file__).resolve().parent.parent
GPU = BGPU / "src/gpu"
BACKENDS = ("metal/native", "vulkan/native", "d3d12/native", "webgpu/native")
API = GPU / "api.rs"
# The template of an external backend with no base (every body todo!()): it must have every method api.rs lists
# plainly, or a program built through the external-backend seam with it stops compiling.
TEMPLATE = BGPU / "tests/external_backend_template"

TOKEN = re.compile(r'''
    (?P<line_comment>//[^\n]*)
  | (?P<block_comment>/\*)
  | (?P<raw>(?:br|cr|r)(?P<hashes>\#*)"(?:.|\n)*?"(?P=hashes))
  | (?P<string>[bc]?"(?:[^"\\]|\\.|\\\n)*")
  | (?P<char>b?'(?:[^'\\\n]|\\x[0-9a-fA-F]{2}|\\u\{[^}]*\}|\\.)')
  | (?P<lifetime>'[A-Za-z_]\w*)
  | (?P<ident>(?:r\#)?[A-Za-z_]\w*)
  | (?P<number>\d\w*)
  | (?P<path>::)
  | (?P<space>\s+)
  | (?P<punct>.)
''', re.X)


def tokenize(src):
    """(kind, start, end) of every token; comments and strings whole."""
    out, i = [], 0
    while i < len(src):
        m = TOKEN.match(src, i)
        kind, end = m.lastgroup, m.end()
        if kind == "hashes":
            kind = "raw"
        if kind == "block_comment":        # they nest
            depth, j = 1, end
            while depth:
                n = re.compile(r"/\*|\*/").search(src, j)
                if not n:
                    raise ValueError("unterminated block comment")
                depth += 1 if n.group() == "/*" else -1
                j = n.end()
            end = j
        out.append((kind, i, end))
        i = end
    return out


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


def held(name, have, every, only, called=False):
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
                        + (", or the code outside bgpu does not call it" if called else ""))
    return problems


def pairs():
    """(every, some): the pairs all four backends have, and those only some have."""
    per_backend = []
    for backend in BACKENDS:
        types = exported_types(backend)
        if not types:
            raise SystemExit(f"api_check: {backend}/mod.rs exports no types: the parse is broken")
        per_backend.append(methods(backend, types))
    common = set.intersection(*per_backend)
    return common, set.union(*per_backend) - common


def api_problems(common, some, api):
    problems = held("api.rs", api, common - API_EXCLUDED.keys(), some - API_EXCLUDED.keys())
    # GPU / an absolute path is that path: `methods` reads the template's folder as a backend's.
    types = template_types()
    if not types:
        raise SystemExit("api_check: the external template's mod.rs exports no types: the parse is broken")
    template = {(snake(t), m) for t, m in methods(TEMPLATE, types)}
    by_module = {snake(t) for t in types}
    for module in sorted({module for (module, m), cfg in api.items() if not cfg} - by_module):
        problems.append(f"the external template exports no type for {module}, which api.rs lists plainly: "
                        "add it to its mod.rs, with its methods")
    for module, m in sorted(api):
        if not api[(module, m)] and module in by_module and (module, m) not in template:
            problems.append(f"the external template ({TEMPLATE.relative_to(BGPU).as_posix()}) lacks {module}::{m}, "
                            "which api.rs lists: add it, its body todo!()")
    return problems


def self_test_list(name, check, listing):
    """`check` must report each of three plain entries of `listing` taken out; the number of failures."""
    plain = sorted(k for k, cfg in listing.items() if not cfg)
    if not plain:
        print(f"self-test: {name} has no plain entries: the parse is broken")
        return 1
    failures = 0
    for key in (plain[0], plain[len(plain) // 2], plain[-1]):
        short = {k: v for k, v in listing.items() if k != key}
        found = [p for p in check(short) if f"lacks {key[0]}::{key[1]}," in p]
        print(f"self-test: {name} without {key[0]}::{key[1]}: "
              + ("reported" if found else "NOT REPORTED"))
        failures += not found
    return failures


def exclusions_problems(excluded, common, some):
    """An exclusion that names a pair no backend has."""
    return [f"an exclusion names {t}::{m}, which no backend has: take it out"
            for t, m in sorted(excluded) if (t, m) not in common | some]


def api_summary(api):
    return (f"api.rs {sum(not c for c in api.values())} plain, "
            f"{sum(c == SEAM_ONLY for c in api.values())} past the seam only, "
            f"{sum(bool(c) and c != SEAM_ONLY for c in api.values())} under a cfg, "
            f"{len(API_EXCLUDED)} excluded")


def main():
    args = sys.argv[1:]
    common, some = pairs()
    wrong = exclusions_problems(API_EXCLUDED.keys(), common, some)
    for problem in wrong:
        print(f"api_check: {problem}")
    if wrong:
        return 1
    api = listed(API)
    if "--self-test" in args:
        return 1 if self_test_list("api.rs", lambda a: api_problems(common, some, a), api) else 0
    problems = api_problems(common, some, api)
    for problem in problems:
        print(f"api_check: {problem}")
    print(f"api_check: {api_summary(api)}; {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
