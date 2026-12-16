#!/usr/bin/env python3
"""Where bgpu's source is, for the engine's tools that read it (RFC 0004 step 6b).

    python3 tools/bgpu_source.py [--manifest <crate>/Cargo.toml]

Prints the folder of the bgpu package the crate depends on (default: native/shared). Cargo says
where it is (`cargo metadata`), so the answer holds for a git dependency (a checkout under Cargo's home, as the engine has it), a
path dependency and a crates.io one alike. The tools that read bgpu's
files (the external backend's template and stubs, bloom_gpu.js, the backends' sources) ask here,
not for a folder of this repository.

BGPU_SOURCE, when set, is the answer, unasked: for a machine without Cargo, or to point the tools
at a bgpu being worked on.

Fails (exit 1, with the reason) if Cargo cannot say or the crate has no bgpu dependency. It never
updates a lock file (`--locked`).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "native/shared/Cargo.toml"


class NotFound(Exception):
    pass


def bgpu_source(manifest=DEFAULT_MANIFEST):
    """The folder of bgpu's package (the one with its Cargo.toml), as a Path."""
    given = os.environ.get("BGPU_SOURCE")
    if given:
        folder = Path(given).resolve()
        if not (folder / "Cargo.toml").is_file():
            raise NotFound(f"BGPU_SOURCE={given} has no Cargo.toml")
        return folder
    command = ["cargo", "metadata", "--format-version", "1", "--locked", "--manifest-path", str(manifest)]
    try:
        # UTF-8 said, not the platform's: cargo writes UTF-8, and on Windows Python would read it
        # as cp1252 and stop at a byte that has no character there.
        done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    except FileNotFoundError:
        raise NotFound("cargo is not installed (set BGPU_SOURCE to bgpu's folder instead)")
    if done.returncode != 0:
        tail = "\n".join(done.stderr.strip().splitlines()[-5:])
        raise NotFound(f"cargo metadata failed for {manifest}:\n{tail}")
    packages = [p for p in json.loads(done.stdout)["packages"] if p["name"] == "bgpu"]
    if len(packages) != 1:
        raise NotFound(f"{manifest} depends on {len(packages)} bgpu packages, not one")
    return Path(packages[0]["manifest_path"]).parent


def main():
    args = sys.argv[1:]
    manifest = DEFAULT_MANIFEST
    if args[:1] == ["--manifest"] and len(args) == 2:
        manifest = Path(args[1]).resolve()
    elif args:
        sys.exit("usage: python3 tools/bgpu_source.py [--manifest <crate>/Cargo.toml]")
    try:
        print(bgpu_source(manifest))
    except NotFound as reason:
        sys.exit(f"bgpu_source: {reason}")


if __name__ == "__main__":
    main()
