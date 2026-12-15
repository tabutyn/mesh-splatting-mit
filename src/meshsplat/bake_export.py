"""Interchange formats for textured, shared-vertex surfaces."""

from dataclasses import dataclass
from io import BytesIO
import json
import struct

import numpy as np
from PIL import Image

from .core import Mesh


@dataclass
class Surface:
    mesh: Mesh
    uv: np.ndarray  # Origin in the top-left, matching glTF and PNG.
    texture: Image.Image


def export_obj(surface, path):
    """Write indexed geometry linked to the adjacent albedo.png."""
    material = path.with_suffix(".mtl")
    material.write_text("newmtl terrain\nKd 1 1 1\nillum 0\nmap_Kd albedo.png\n", encoding="utf-8")
    with path.open("w", encoding="utf-8") as stream:
        stream.write(f"mtllib {material.name}\n")
        np.savetxt(stream, surface.mesh.vertices, fmt="v %.10g %.10g %.10g")
        np.savetxt(stream, np.c_[surface.uv[:, 0], 1 - surface.uv[:, 1]], fmt="vt %.10g %.10g")
        stream.write("usemtl terrain\n")
        np.savetxt(stream, np.repeat(surface.mesh.faces + 1, 2, axis=1), fmt="f %d/%d %d/%d %d/%d")


def save_glb(surfaces, path):
    """Write multiple georeferenced patches to a single self-contained glTF 2.0 file."""
    binary = bytearray()
    doc = dict(asset={"version": "2.0", "generator": "meshsplat"}, scene=0,
               extensionsUsed=["KHR_materials_unlit"], scenes=[{"nodes": []}],
               nodes=[], meshes=[], materials=[], textures=[], images=[],
               bufferViews=[], accessors=[], samplers=[dict(wrapS=33071, wrapT=33071)])

    def payload(data, **options):
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(binary), byteLength=len(data),
                                       **options))
        binary.extend(data)
        binary.extend(b"\0" * (-len(binary) % 4))
        return len(doc["bufferViews"]) - 1

    def attribute(array, kind, **options):
        indices = kind == "SCALAR"
        view = payload(array.tobytes(), target=34963 if indices else 34962)
        doc["accessors"].append(dict(bufferView=view, count=len(array), type=kind,
                                     componentType=5125 if indices else 5126, **options))
        return len(doc["accessors"]) - 1

    for i, surface in enumerate(surfaces):
        vertices = surface.mesh.vertices.astype("<f4")
        pos = attribute(vertices, "VEC3", min=vertices.min(axis=0).tolist(),
                        max=vertices.max(axis=0).tolist())
        uv = attribute(surface.uv.astype("<f4"), "VEC2")
        indices = attribute(surface.mesh.faces.astype("<u4").ravel(), "SCALAR")
        image = BytesIO()
        surface.texture.save(image, format="PNG", compress_level=3)
        doc["images"].append(dict(bufferView=payload(image.getvalue()), mimeType="image/png"))
        doc["textures"].append(dict(source=i, sampler=0))
        doc["materials"].append(dict(
            doubleSided=True, extensions={"KHR_materials_unlit": {}},
            pbrMetallicRoughness=dict(baseColorTexture=dict(index=i),
                                     metallicFactor=0.0, roughnessFactor=1.0)))
        primitive = dict(attributes=dict(POSITION=pos, TEXCOORD_0=uv), indices=indices, material=i)
        doc["meshes"].append(dict(primitives=[primitive]))
        doc["nodes"].append(dict(name=f"Terrain {i + 1}", mesh=i))
        doc["scenes"][0]["nodes"].append(i)
    if not doc["nodes"]:
        raise ValueError("At least one terrain surface is required")
    doc["buffers"] = [dict(byteLength=len(binary))]
    header = json.dumps(doc, allow_nan=False, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    with path.open("wb") as stream:
        stream.write(struct.pack("<4sII", b"glTF", 2, 28 + len(header) + len(binary)))
        stream.write(struct.pack("<I4s", len(header), b"JSON"))
        stream.write(header)
        stream.write(struct.pack("<I4s", len(binary), b"BIN\0"))
        stream.write(binary)
