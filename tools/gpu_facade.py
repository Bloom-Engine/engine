#!/usr/bin/env python3
"""Keep the renderer behind Bloom's `gpu` module (bgpu/src/gpu).

    python3 tools/gpu_facade.py                 rewrite every `wgpu::` outside the backend module to `gpu::`
    python3 tools/gpu_facade.py --check         change nothing; exit 1 if `wgpu` is used directly anywhere (CI)
    python3 tools/gpu_facade.py --check-names   that, and the names check below (CI, where Cargo has the crates)

The rewrite is meant to be run again: after a rebase, take the other side's version of a conflicting file and run
it. On a converted tree it changes nothing.

What it does, per Rust file:
  - `wgpu::X` in code becomes `gpu::X`, and the module it is in gets `use crate::gpu;` (`use bloom_shared::gpu;`
    outside bloom-shared) unless it has it, or gets it from its parent through `use super::*`.
  - `use wgpu::X` becomes `use crate::gpu::X`; a bare `use wgpu;` becomes `use crate::gpu;`.
  - inside `macro_rules!` the path is `$crate::gpu::X`: the macros expand in the platform crates.
  - `wgpu::` in comments becomes `gpu::`. String literals are left alone.
  - a file that was rustfmt-clean before is formatted again (the shorter name joins some lines); a file that was
    not is left as it is, so the diff holds nothing but the rename.
The names check (with --check-names, and after a rewrite) reports names the code uses that not every backend exports
(each backend's list, its `native/mod.rs`, with what `gpu/` has of its own), and names every backend exports that
nothing uses. It reads bgpu's source where Cargo has it for the engine (tools/bgpu_source.py), so --check alone needs
no Cargo; bgpu's source that cannot be found is a failure, never a pass.

The backends' own rule (no backend names wgpu) is bgpu's: ci/facade_check.py in bgpu's source.
"""
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bgpu_source import NotFound, bgpu_source  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
# The backends, all of them Bloom's own.
NATIVE_BACKENDS = ("metal/native", "vulkan/native", "d3d12/native", "webgpu/native")
# bgpu, the only place that may name a graphics API crate, is not in this repository (RFC 0004 step 6d).
EXCLUDE = (
    "native/third_party/",                 # vendored crates
    "tools/imposter-baker/",               # an offline tool of its own: does not link bloom-shared
)
API_CRATES = {"wgpu", "wgpu_core", "wgpu_hal", "wgpu_types"}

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


class Scope:
    def __init__(self, kind, parent, body):
        self.kind, self.parent, self.body = kind, parent, body   # kind: file, mod, macro, other
        self.needs = self.has = self.glob_super = False
        self.first_use = None

    def module(self):
        s = self
        while s.kind not in ("file", "mod"):
            s = s.parent
        return s

    def in_macro(self):
        s = self
        while s:
            if s.kind == "macro":
                return True
            s = s.parent
        return False


def analyse(src, home):
    """The edits that convert `src`, and its direct uses. `home` is the path of the gpu module's parent crate."""
    toks = tokenize(src)
    code = [t for t in toks if t[0] not in ("space", "line_comment", "block_comment")]
    text = lambda t: src[t[1]:t[2]]
    edits, uses, problems = [], [], []
    for k, a, b in toks:
        if k in ("line_comment", "block_comment"):
            new = re.sub(r"\bwgpu::", "gpu::", src[a:b])
            if new != src[a:b]:
                edits.append((a, b, new))
                uses.append(a)
        elif k in ("string", "raw") and re.search(r"\bwgpu::", src[a:b]):
            problems.append((a, "a string literal names wgpu::"))

    root = Scope("file", None, 0)
    scope, modules, names = root, [root], set()
    item_start = True                      # the next code token begins an item or statement
    attr_start = None                      # where the attributes before the next item begin
    i = 0
    while i < len(code):
        kind, a, b = code[i]
        t = src[a:b]
        nxt = lambda n: text(code[i + n]) if i + n < len(code) else ""
        if item_start and t == "#" and (nxt(1) == "[" or (nxt(1) == "!" and nxt(2) == "[")):
            inner = nxt(1) == "!"
            if attr_start is None and not inner:
                attr_start = a
            depth, j = 0, i + 1
            while True:
                c = text(code[j])
                depth += (c == "[") - (c == "]")
                j += 1
                if c == "]" and depth == 0:
                    break
            if inner and scope.kind in ("file", "mod"):
                scope.body = code[j - 1][2]
            i = j
            continue
        if kind == "punct" and t in "{([":
            label = "other"
            if t == "{" and i >= 2 and text(code[i - 2]) == "mod":
                label = "mod"
            elif i >= 3 and text(code[i - 2]) == "!" and text(code[i - 3]) == "macro_rules":
                label = "macro"
            scope = Scope(label, scope, b)
            if label == "mod":
                modules.append(scope)
            item_start, attr_start = t == "{", None
            i += 1
            continue
        if kind == "punct" and t in "})]":
            scope = scope.parent
            item_start, attr_start = t == "}", None
            i += 1
            continue
        if t == ";":
            item_start, attr_start = True, None
            i += 1
            continue
        if item_start and (t == "use" or (t == "pub" and (nxt(1) == "use" or (nxt(1) == "(" and nxt(4) == "use")))):
            j = i
            while text(code[j]) != ";":
                j += 1
            stmt = "".join(text(c) for c in code[i:j])
            stmt = stmt[stmt.index("use") + 3:]
            at_module = scope.kind in ("file", "mod")
            if at_module and scope.first_use is None:
                scope.first_use = attr_start if attr_start is not None else a
            if at_module and stmt in ("crate::gpu", "bloom_shared::gpu"):
                scope.has = True
            if at_module and stmt == "super::*":
                scope.glob_super = True
            if stmt == "wgpu":
                edits.append((a, code[j][2], f"use {home}::gpu;"))
                uses.append(a)
                if at_module:
                    scope.has = True
            else:
                for c in range(i, j):
                    w = text(code[c])
                    if w in ("wgpu", "gpu") and c + 2 < j and text(code[c + 1]) == "::":
                        rest = [text(x) for x in code[c + 2:j]]
                        names.update(leaf_names(rest) if rest[0] == "{" else {rest[0]})
                    if w in API_CRATES and code[c][0] == "ident" and text(code[c - 1]) != "::":
                        uses.append(code[c][1])
                        if w == "wgpu":
                            path = "$crate::gpu" if scope.in_macro() else f"{home}::gpu"
                            edits.append((code[c][1], code[c][2], path))
                        else:
                            problems.append((code[c][1], f"{w} is not behind the facade"))
            item_start, attr_start = True, None
            i = j + 1
            continue
        if kind == "ident" and t in ("wgpu", "gpu") and nxt(1) == "::" and text(code[i - 1]) != "::":
            names.add(nxt(2))
        if kind == "ident" and t in API_CRATES and nxt(1) == "::":
            uses.append(a)
            if text(code[i - 1]) == "::" or t != "wgpu":
                problems.append((a, f"`{t}::` in a form the rewrite does not handle"))
            elif scope.in_macro():
                edits.append((a, b, "$crate::gpu"))
            else:
                edits.append((a, b, "gpu"))
                scope.module().needs = True
        item_start = t == "}"
        if not item_start:
            attr_start = None
        i += 1

    def resolves(m):
        return m.has or (m.glob_super and m.parent is not None and resolves(m.parent.module()))

    for m in modules:                      # parents come before their children
        if not m.needs or resolves(m):
            continue
        m.has = True
        if m.first_use is not None:
            at = src.rfind("\n", 0, m.first_use) + 1
            indent = src[at:m.first_use]
            edits.append((at, at, f"{indent}use {home}::gpu;\n"))
        elif m.kind == "file":
            at = m.body
            for k, a, b in toks:           # after the file's `//!` documentation
                if a >= at and k == "line_comment" and src.startswith("//!", a):
                    at = b
                elif a >= at and k != "space":
                    break
            lead = "\n\n" if at else ""
            edits.append((at, at, f"{lead}use {home}::gpu;" + ("" if at else "\n\n")))
        else:
            line = src.rfind("\n", 0, m.body) + 1
            indent = re.match(r"\s*", src[line:]).group() + "    "
            edits.append((m.body, m.body, f"\n{indent}use {home}::gpu;\n"))
    return edits, uses, problems, names


def leaf_names(words):
    """`{A, B::C}` -> {A, B}: the first segment of each entry of a use group."""
    out, depth = set(), 0
    for prev, w in zip([""] + words, words):
        if w in ("{", "}"):
            depth += 1 if w == "{" else -1
        elif depth == 1 and prev in ("{", ","):
            out.add(w)
    # `self` in a group (`use crate::gpu::{self, X}`) is the module itself, no name in it
    return {w for w in out if re.match(r"\w", w) and w != "self"}


assert leaf_names(["{", "self", ",", "util", "::", "DeviceExt", ",", "X", "}"]) == {"util", "X"}, \
    "leaf_names reads `self` in a use group as a name"


def rustfmt(src):
    r = subprocess.run(["rustfmt", "--edition", "2021", "--emit", "stdout"], input=src, capture_output=True, text=True, encoding="utf-8")
    return r.stdout if r.returncode == 0 else None


def rust_files():
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "*.rs"], cwd=ROOT, capture_output=True,
                         text=True, encoding="utf-8", check=True).stdout
    return sorted(f for f in out.splitlines() if not f.startswith(EXCLUDE) and (ROOT / f).exists())


def own_modules(src):
    """The `pub mod x;` lines of gpu/mod.rs that no `cfg` hides: modules of Bloom's own (`memory`), compiled with
    every backend, so their names are the same everywhere. A module behind a `cfg` is not counted: it may be missing
    with some backend, and a use of it is reported like any other name the list lacks. What is inside a counted
    module is not checked here: the builds of the other backends in CI compile every use of it."""
    found = re.findall(r"^((?:[ \t]*#\[[^\n]*\][ \t]*\n)*)pub mod (\w+);", src, re.M)
    return [name for attrs, name in found if "cfg" not in attrs]


assert own_modules("pub mod a;\n#[cfg(bloom_metal)]\npub mod b;\n#[cfg(x)]\n#[allow(y)]\npub mod c;\nmod d;\n") == ["a"], \
    "own_modules counts a module that a cfg hides"


def list_names(src):
    """The names a backend's list (`<backend>/native/mod.rs`) hands out: its `pub use` groups and single names,
    `pub use ::crate;` and its `pub mod x {` blocks."""
    src = re.sub(r"//[^\n]*", "", src)
    groups = re.findall(r"^pub use [\w:]+::\{([^}]*)\}", src, re.M)
    groups += re.findall(r"^pub use (?:::)?[\w:]*?(\w+);", src, re.M) + re.findall(r"^pub mod (\w+) \{", src, re.M)
    return {n for group in groups for n in re.findall(r"\w+", group)}


def gpu_dir():
    """bgpu's src/gpu, where Cargo has bgpu for the engine; the run stops loudly without it."""
    try:
        folder = bgpu_source() / "src/gpu"
    except NotFound as reason:
        sys.exit(f"gpu facade: bgpu's source cannot be found, so the names are not checked: {reason}")
    if not (folder / "mod.rs").is_file():
        sys.exit(f"gpu facade: {folder} has no mod.rs, so the names are not checked")
    return folder


def exported():
    """What `gpu::` may mean: the names any backend's list hands out, and `gpu/`'s own. A name only some backends have
    is used where they are (`gpu::naga`, not on the web): the CI builds of every backend compile each use."""
    GPU_DIR = gpu_dir()
    lists = [list_names((GPU_DIR / f"{b}/mod.rs").read_text(encoding="utf-8")) for b in NATIVE_BACKENDS]
    groups = []
    own = re.sub(r"//[^\n]*", "", "".join((GPU_DIR / f).read_text(encoding="utf-8") for f in ("mod.rs", "types.rs", "targets.rs", "frame_buffer.rs", "descriptors.rs", "vocab.rs")) + "".join(f.read_text(encoding="utf-8") for f in sorted((GPU_DIR / "vocab").glob("*.rs"))))
    groups += re.findall(r"^pub (?:struct|enum|type|trait|const|fn) (\w+)", own, re.M) + re.findall(r"^flags! \{\s*(\w+):", own, re.M)
    groups += re.findall(r"^pub use [\w:]+ as (\w+);", own, re.M)  # a crate under Bloom's name (`rwh`)
    groups += own_modules((GPU_DIR / "mod.rs").read_text(encoding="utf-8"))
    # What gpu/mod.rs hands out of its own modules (`pub use totals::{...}`), not a backend's or the vocabulary's.
    for module, names in re.findall(r"^pub use (\w+)::(\{[^}]*\}|\w+);", (GPU_DIR / "mod.rs").read_text(encoding="utf-8"), re.M):
        if module not in ("metal", "vulkan", "d3d12", "webgpu", "external", "vocab"):
            groups.append(names)
    groups += re.findall(r"^macro_rules! (\w+)", (GPU_DIR / "vocab.rs").read_text(encoding="utf-8"), re.M)
    return set.union(*lists) | {n for group in groups for n in re.findall(r"\w+", group)} - {"Label"}


def main():
    check_names = "--check-names" in sys.argv[1:]
    check = check_names or "--check" in sys.argv[1:]
    check_names = check_names or not check
    failures, changed, used = 0, 0, {}
    for rel in rust_files():
        path = ROOT / rel
        src = path.read_text(encoding="utf-8")
        if "wgpu" not in src and "gpu::" not in src:
            continue
        home = "crate" if rel.startswith("native/shared/src/") else "bloom_shared"
        edits, uses, problems, names = analyse(src, home)
        for n in names:
            used.setdefault(n, rel)
        line = lambda at: src.count("\n", 0, at) + 1
        for at, what in problems:
            print(f"{rel}:{line(at)}: {what}")
            failures += 1
        if check:
            for at in sorted(set(uses) - {p[0] for p in problems}):
                print(f"{rel}:{line(at)}: direct use of wgpu; go through `gpu::` (python3 tools/gpu_facade.py rewrites it)")
                failures += 1
            continue
        if not edits:
            continue
        clean = rustfmt(src) == src
        new = src
        for a, b, text in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
            new = new[:a] + text + new[b:]
        if clean:
            formatted = rustfmt(new)
            if formatted is None:
                sys.exit(f"{rel}: rustfmt rejects the rewritten file")
            new = formatted
        path.write_text(new, encoding="utf-8")
        changed += 1
        print(f"rewrote {rel}" + ("" if clean else "  (was not rustfmt-clean: not formatted)"))
    if check_names:
        have = exported()
        for n in sorted(set(used) - have):
            print(f"{used[n]}: gpu::{n} is exported by no backend ({', '.join(b + '/mod.rs' for b in NATIVE_BACKENDS)}) and not by gpu/ itself")
            failures += 1
        for n in sorted(have - set(used)):
            print(f"note: gpu exports {n}, which nothing uses")
    print("gpu facade: " + (f"{failures} problem(s)" if failures else "ok") + ("" if check else f", {changed} file(s) rewritten"))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
