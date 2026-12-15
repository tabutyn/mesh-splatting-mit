"""Minimal OBJ geometry reader and independent UV atlas writer."""

import math
from pathlib import Path

import numpy as np
from PIL import Image

from .core import Mesh, Model
from .render import shade


def read_obj(path: Path):
    vertices, faces = [], []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            fields = line.partition("#")[0].split()
            if not fields:
                continue
            if fields[0] == "v":
                vertices.append(list(map(float, fields[1:4])))
            if fields[0] == "f":
                if len(fields) != 4:
                    raise ValueError("Triangulate OBJ polygons before importing")
                ids = [int(s.split("/")[0]) for s in fields[1:]]
                if 0 in ids:
                    raise ValueError("OBJ indices start at one")
                faces.append([i - 1 if i > 0 else len(vertices) + i for i in ids])
    return Mesh(vertices, faces)


def save_image(path: Path, image):
    path.parent.mkdir(exist_ok=True, parents=True)
    Image.fromarray(np.rint(image.clip(0, 1) * 255).astype(np.uint8)).save(path)


def export_obj(model: Model, path: Path, resolution=None, camera=None):
    """Bake diffuse (or a selected view) into one padded UV island per face."""
    if path.suffix.lower() != ".obj":
        raise ValueError("Use an .obj output path")
    resolution = resolution or max(4, model.residual.shape[1])
    if not 2 <= resolution <= 128:
        raise ValueError("Expected 2 to 128 texels per edge")
    n = len(model.mesh.faces)
    cols = math.ceil(math.sqrt(n))
    size = resolution + 2
    width, height = cols * size, math.ceil(n / cols) * size
    if max(width, height) > 16384:
        raise ValueError("Atlas exceeds 16384 pixels. Reduce the bake resolution")
    atlas = np.zeros((height, width, 3), dtype=np.uint8)
    # Clamp the gutter and extend the hypotenuse into the unused half-tile.
    y, x = np.indices((size, size)).reshape(2, -1)
    uv = (np.column_stack((x, y)) - 1).clip(0, resolution - 1) / (resolution - 1)
    uv /= np.maximum(1, uv.sum(axis=1, keepdims=True))
    weights = np.column_stack((1 - uv.sum(axis=1), uv))
    chunk = max(1, 100_000 // len(x))
    for i in range(0, n, chunk):
        ids = np.arange(i, min(i + chunk, n))
        colors = shade(model, np.repeat(ids, len(x)), np.tile(weights, (len(ids), 1)), camera)
        rows = (ids // cols)[:, None] * size + y
        columns = (ids % cols)[:, None] * size + x
        atlas[rows, columns] = np.rint(colors.reshape(len(ids), -1, 3) * 255).astype(np.uint8)
    path.parent.mkdir(exist_ok=True, parents=True)
    texture, material = path.with_suffix(".png"), path.with_suffix(".mtl")
    Image.fromarray(atlas).save(texture)
    material.write_text(f"newmtl baked\nKd 1 1 1\nillum 0\nmap_Kd {texture.name}\n", encoding="utf-8")
    with path.open("w", encoding="utf-8") as stream:
        stream.write(f"mtllib {material.name}\n")
        np.savetxt(stream, model.mesh.vertices, fmt="v %.12g %.12g %.12g")
        for i in range(n):
            for u, v in ((0, 0), (1, 0), (0, 1)):
                s = (i % cols * size + 1.5 + u * (resolution - 1)) / width
                t = 1 - (i // cols * size + 1.5 + v * (resolution - 1)) / height
                stream.write(f"vt {s:.10f} {t:.10f}\n")
        stream.write("usemtl baked\n")
        for i, face in enumerate(model.mesh.faces):
            corners = (f"{v + 1}/{3 * i + j + 1}" for j, v in enumerate(face))
            stream.write("f " + " ".join(corners) + "\n")
