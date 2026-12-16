#!/usr/bin/env python3
"""After wasm-pack: makes a package on Bloom's own WebGPU backend (the web's default) loadable.

    python3 native/web/use_bloom_gpu.py native/web/pkg

Bloom's own WebGPU backend imports its calls from a module named `bloom_gpu`, which wasm-bindgen's
script would load as a file. They come from `bloom_gpu.js` instead, made for the browser's device by
the page (bloom_glue.js) before the engine starts. Does nothing to a package built without the feature.
"""
import re
import shutil
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parent
sys.path.insert(0, str(WEB.parents[1] / "tools"))
from bgpu_source import NotFound, bgpu_source  # noqa: E402

# Inside bgpu's package, wherever Cargo has it (tools/bgpu_source.py).
SCRIPT = "src/gpu/webgpu/js/bloom_gpu.js"


def main():
    package = Path(sys.argv[1])
    glue = package / "bloom_web.js"
    text = glue.read_text()
    text, lines = re.subn(r'^import \* as import\d+ from "bloom_gpu";?\n', "", text, flags=re.M)
    if not lines:
        if "bloomOwnGpu" not in text:
            (package / "bloom_gpu.js").unlink(missing_ok=True)  # left by an earlier build with the feature
            print("use_bloom_gpu: wgpu's backend, nothing to do")
        return
    text, uses = re.subn(r'"bloom_gpu": import\d+', '"bloom_gpu": globalThis.__bloomGpu.imports', text)
    if uses != lines:
        sys.exit(f"use_bloom_gpu: {lines} import lines but {uses} uses in {glue}")
    glue.write_text(text + "\nexport const bloomOwnGpu = true;\n")
    try:
        script = bgpu_source(WEB / "Cargo.toml") / SCRIPT
    except NotFound as reason:
        sys.exit(f"use_bloom_gpu: bloom_gpu.js not found: {reason}")
    shutil.copy(script, package / "bloom_gpu.js")
    print(f"use_bloom_gpu: {glue} takes its GPU calls from bloom_gpu.js")


if __name__ == "__main__":
    main()
