#!/usr/bin/env python3
"""Generate a deterministic static glTF for virtual-geometry stress tests.

The default scene contains 100 translated meshes. Every mesh references the
same 100,000-triangle grid payload, so the glTF source closure stays compact
while the cooker and runtime still process 10,000,000 authored source
triangles and 100 independently placed hierarchy instances.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _float32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _smooth_normals(
    positions: list[tuple[float, float, float]],
    triangles: list[tuple[int, int, int]],
) -> list[tuple[float, float, float]]:
    sums = [[0.0, 0.0, 0.0] for _ in positions]
    for triangle in triangles:
        a, b, c = (positions[index] for index in triangle)
        u = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
        v = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
        face = (
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        )
        for index in triangle:
            total = sums[index]
            total[0] += face[0]
            total[1] += face[1]
            total[2] += face[2]
    normals = []
    for total in sums:
        length = math.sqrt(total[0] ** 2 + total[1] ** 2 + total[2] ** 2)
        normals.append(
            (total[0] / length, total[1] / length, total[2] / length)
            if length > 1e-20
            else (0.0, 1.0, 0.0)
        )
    return normals


def build_stress_scene(
    output: Path,
    mesh_count: int = 100,
    quads_x: int = 250,
    quads_z: int = 200,
    tile_size: float = 10.0,
) -> dict[str, Any]:
    if mesh_count < 1:
        raise ValueError("mesh_count must be positive")
    if quads_x < 1 or quads_z < 1:
        raise ValueError("grid dimensions must be positive")
    if not 0.0 < tile_size < 1.0e6:
        raise ValueError("tile_size must be finite and positive")

    output = output.resolve()
    if output.suffix.lower() != ".gltf":
        raise ValueError("output must use the .gltf extension")
    output.parent.mkdir(parents=True, exist_ok=True)
    binary_path = output.with_suffix(".bin")
    temporary_binary = binary_path.with_name(binary_path.name + ".tmp")
    temporary_gltf = output.with_name(output.name + ".tmp")

    vertex_count = (quads_x + 1) * (quads_z + 1)
    triangles_per_mesh = quads_x * quads_z * 2
    index_count = triangles_per_mesh * 3
    position_bytes = vertex_count * 12
    index_bytes = index_count * 4
    normal_bytes = vertex_count * 12

    minimum_height = math.inf
    maximum_height = -math.inf
    positions: list[tuple[float, float, float]] = []
    with temporary_binary.open("wb") as binary:
        for z in range(quads_z + 1):
            position_z = tile_size * z / quads_z
            for x in range(quads_x + 1):
                position_x = tile_size * x / quads_x
                # Relief at several scales, so each coarser level of the
                # cooked hierarchy loses a little more shape than the one
                # below it and a view needs detail gradually with distance.
                # Per-vertex hash noise alone (source v1) gave every level
                # above the second the same error, the noise's amplitude:
                # a view then needed either no streamed detail or all of it.
                # The waves repeat with the tile, so plates meet their
                # neighbours.
                u = 2.0 * math.pi * x / quads_x
                v = 2.0 * math.pi * z / quads_z
                height = tile_size * (
                    0.06 * math.sin(4.0 * u) * math.cos(4.0 * v)
                    + 0.02 * math.sin(16.0 * u + 1.3) * math.cos(16.0 * v)
                    + 0.006 * math.sin(64.0 * u) * math.cos(64.0 * v + 0.7)
                ) + ((x * 17 + z * 29) % 31) * (tile_size / 31000.0)
                minimum_height = min(minimum_height, height)
                maximum_height = max(maximum_height, height)
                binary.write(struct.pack("<3f", position_x, height, position_z))
                positions.append(
                    (_float32(position_x), _float32(height), _float32(position_z))
                )
        triangles: list[tuple[int, int, int]] = []
        for z in range(quads_z):
            row = quads_x + 1
            for x in range(quads_x):
                a = z * row + x
                b = a + 1
                c = a + row
                d = c + 1
                binary.write(struct.pack("<6I", a, c, b, b, c, d))
                triangles.extend(((a, c, b), (b, c, d)))
        # Smooth normals, area-weighted over the triangles at each vertex
        # (source v3). Until geometry recipe v5 the cooker made these itself
        # for a mesh without normals; since then such a mesh is lit flat, a
        # different and much heavier workload (three vertices a triangle),
        # so the stress source now carries the normals it was qualified with.
        for normal in _smooth_normals(positions, triangles):
            binary.write(struct.pack("<3f", *normal))
    if temporary_binary.stat().st_size != position_bytes + index_bytes + normal_bytes:
        raise RuntimeError("generated stress binary has an unexpected size")

    columns = max(1, int(mesh_count**0.5))
    stride = tile_size * 1.25
    meshes = []
    nodes = []
    for mesh_index in range(mesh_count):
        meshes.append(
            {
                "name": f"stress-tile-{mesh_index:03d}",
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 2},
                        "indices": 1,
                        "mode": 4,
                    }
                ],
            }
        )
        nodes.append(
            {
                "mesh": mesh_index,
                "translation": [
                    float(mesh_index % columns) * stride,
                    0.0,
                    float(mesh_index // columns) * stride,
                ],
            }
        )

    document = {
        "asset": {"generator": "Bloom virtual geometry stress v3", "version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": list(range(mesh_count))}],
        "nodes": nodes,
        "meshes": meshes,
        "buffers": [
            {
                "uri": binary_path.name,
                "byteLength": position_bytes + index_bytes + normal_bytes,
            }
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": position_bytes},
            {"buffer": 0, "byteOffset": position_bytes, "byteLength": index_bytes},
            {
                "buffer": 0,
                "byteOffset": position_bytes + index_bytes,
                "byteLength": normal_bytes,
            },
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": vertex_count,
                "type": "VEC3",
                "min": [0.0, _float32(minimum_height), 0.0],
                "max": [tile_size, _float32(maximum_height), tile_size],
            },
            {
                "bufferView": 1,
                "componentType": 5125,
                "count": index_count,
                "type": "SCALAR",
                "min": [0],
                "max": [vertex_count - 1],
            },
            {
                "bufferView": 2,
                "componentType": 5126,
                "count": vertex_count,
                "type": "VEC3",
            },
        ],
    }
    temporary_gltf.write_text(
        json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_binary, binary_path)
    os.replace(temporary_gltf, output)

    return {
        "schema": "bloom-virtual-geometry-stress-source-v3",
        "gltf": str(output),
        "binary": str(binary_path),
        "mesh_count": mesh_count,
        "placements": mesh_count,
        "quads_x": quads_x,
        "quads_z": quads_z,
        "vertices_per_mesh": vertex_count,
        "triangles_per_mesh": triangles_per_mesh,
        "source_triangles": mesh_count * triangles_per_mesh,
        "gltf_bytes": output.stat().st_size,
        "binary_bytes": binary_path.stat().st_size,
        "gltf_sha256": _sha256(output),
        "binary_sha256": _sha256(binary_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--mesh-count", type=int, default=100)
    parser.add_argument("--quads-x", type=int, default=250)
    parser.add_argument("--quads-z", type=int, default=200)
    parser.add_argument("--tile-size", type=float, default=10.0)
    arguments = parser.parse_args()
    report = build_stress_scene(
        arguments.output,
        mesh_count=arguments.mesh_count,
        quads_x=arguments.quads_x,
        quads_z=arguments.quads_z,
        tile_size=arguments.tile_size,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
