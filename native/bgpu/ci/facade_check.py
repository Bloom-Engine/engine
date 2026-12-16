#!/usr/bin/env python3
"""bgpu's backends hold to their rule: no backend's list hands out a name of wgpu's, and no backend
(`metal/native`, `vulkan/native`, `d3d12/native`, `webgpu/native`) names wgpu at all.

    python3 ci/facade_check.py    exit 1 if a backend breaks the rule (CI)

Every run tries the rule on text that breaks it first, so the rule cannot quietly stop seeing. wgpu itself is not a
backend any more.
"""
import re
import sys
from pathlib import Path

BGPU = Path(__file__).resolve().parent.parent
# The backends, all of them bgpu's own.
NATIVE_BACKENDS = ("metal/native", "vulkan/native", "d3d12/native", "webgpu/native")

GPU = "src/gpu/"
# Each backend's list of what it is: the names `gpu::` means with that backend.
BACKEND_LISTS = ("metal/native/mod.rs", "vulkan/native/mod.rs", "d3d12/native/mod.rs", "webgpu/native/mod.rs")
WGPU_CRATE = r"(?:::)?wgpu(?:_types|_core|_hal)?\b"


def code_of(text):
    """The text without comments, with each line where it was (line numbers stay right)."""
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def backend_problems(files):
    """The rule: no backend's list hands out a name of wgpu's, and no
    backend names wgpu at all. `files` holds (path under the gpu folder, text) pairs."""
    problems = []
    for rel, text in files:
        code = code_of(text)
        line = lambda at: code.count("\n", 0, at) + 1
        if rel in BACKEND_LISTS:
            for m in re.finditer(r"\bpub(?:\([^)]*\))?\s+use\s+" + WGPU_CRATE + r"[^;]*;", code):
                problems.append(f"{GPU}{rel}:{line(m.start())}: a backend's list hands out wgpu's names; give the backend its own (gpu/vocab)")
        if rel.startswith(tuple(n + "/" for n in NATIVE_BACKENDS)):
            for m in re.finditer(r"(?<![\w:])" + WGPU_CRATE + r"(?=::|\s*;|\s*\{)", code):
                problems.append(f"{GPU}{rel}:{line(m.start())}: a backend of Bloom's own names wgpu")
    return problems


def backend_rule_fires():
    """The rule, tried on text that breaks it, so a change to it that stops it seeing wgpu fails the check."""
    must = [
        ("d3d12/native/mod.rs", "pub use ::wgpu::{Features, Limits};"),
        ("metal/native/mod.rs", "pub use wgpu::Limits;"),
        ("vulkan/native/mod.rs", "pub use ::wgpu::{\n    Features,\n    Limits,\n};"),
        ("webgpu/native/mod.rs", "pub use ::wgpu::wgt::PollStatus;"),
        ("d3d12/native/mod.rs", "pub(crate) use ::wgpu::Trace;"),
        ("webgpu/native/borrowed.rs", "pub use ::wgpu::wgt::{InternalCounters, PollError};"),
        ("metal/native/queue.rs", "fn f(s: ::wgpu::SubmissionIndex) {}"),
        ("vulkan/native/device.rs", "use wgpu_types::Limits;"),
    ]
    must_not = [
        ("d3d12/native/mod.rs", "pub use super::device::{Adapter, Device};\npub use ::naga;"),
        ("metal/native/mod.rs", "// wgpu::Features was here\n/* pub use ::wgpu::Limits; */\npub use super::super::vocab::Limits;"),
        ("vulkan/native/device.rs", "let wgpu_like = 1; // as wgpu::Device does"),
        ("frame_buffer.rs", "pub(super) fn f(x: ::wgpu::Buffer) {}"),
    ]
    missed = [f"{rel}: {text!r}" for rel, text in must if not backend_problems([(rel, text)])]
    wrong = [f"{rel}: {text!r}" for rel, text in must_not if backend_problems([(rel, text)])]
    return [f"backend rule misses {m}" for m in missed] + [f"backend rule wrongly flags {w}" for w in wrong]


def backend_rule():
    """The rule on the tree. A backend's leftover file that only has comments (a list emptied out) is noted."""
    files = [(p.relative_to(BGPU / GPU).as_posix(), p.read_text(encoding="utf-8")) for p in sorted((BGPU / GPU).rglob("*.rs"))]
    for rel, text in files:
        if rel.startswith(tuple(n + "/" for n in NATIVE_BACKENDS)) and not code_of(text).strip():
            print(f"note: {GPU}{rel} has no code left; delete it")
    return backend_rule_fires() + backend_problems(files)


def main():
    problems = backend_rule()
    for problem in problems:
        print(problem)
    print("bgpu facade: " + (f"{len(problems)} problem(s)" if problems else "ok"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
