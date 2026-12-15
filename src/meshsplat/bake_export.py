"""Write a shared-index OBJ and a portable glTF with per-corner texture coordinates."""

from dataclasses import dataclass
import json
import math
import shutil
import struct
from tempfile import TemporaryFile

import numpy as np
from PIL import Image

from .core import Mesh


def pages(n_faces, resolution):
    """Each triangle gets an independent tile with one pixel of padding."""
    size = resolution + 2
    tiles = 8192 // size
    for start in range(0, n_faces, tiles**2):
        count = min(n_faces - start, tiles**2)
        cols = math.ceil(math.sqrt(count))
        yield start, count, cols * size, math.ceil(count / cols) * size


def asset_name(name, index):
    return f"{name}.png" if index == 0 else f"{name}-{index + 1}.png"


@dataclass
class Surface:
    mesh: Mesh
    resolution: int
    textures: list[Image.Image]

    def charts(self):
        return pages(len(self.mesh.faces), self.resolution)

    def corners(self, chart):
        """Yield face ranges and normalized UVs in PNG row order."""
        start, count, width, height = chart
        size = self.resolution + 2
        cols = width // size
        corners = 1.5 + np.array([[0, 0], [1, 0], [0, 1]]) * (self.resolution - 1)
        for lo in range(0, count, 50_000):
            ids = np.arange(lo, min(lo + 50_000, count))
            origin = np.column_stack((ids % cols, ids // cols)) * size
            uv = (origin[:, None, :] + corners) / [width, height]
            yield slice(start + lo, start + lo + len(ids)), uv.reshape(-1, 2)


def export_obj(surface, path):
    """Share positions across seams and index texture coordinates separately."""
    material = path.with_suffix(".mtl")
    with material.open("w", encoding="utf-8") as mtl, path.open("w", encoding="utf-8") as stream:
        stream.write(f"mtllib {material.name}\n")
        np.savetxt(stream, surface.mesh.vertices, fmt="v %.10g %.10g %.10g")
        for i, chart in enumerate(surface.charts()):
            mtl.write(f"newmtl photo{i}\nKd 1 1 1\nillum 0\nmap_Kd {asset_name('albedo', i)}\n")
            stream.write(f"usemtl photo{i}\n")
            for faces, uv in surface.corners(chart):
                uv[:, 1] = 1 - uv[:, 1]
                np.savetxt(stream, uv, fmt="vt %.9g %.9g")
                ids = np.empty((faces.stop - faces.start, 6), dtype=np.int64)
                ids[:, ::2] = surface.mesh.faces[faces] + 1
                ids[:, 1::2] = 1 + np.arange(3 * faces.start, 3 * faces.stop).reshape(-1, 3)
                np.savetxt(stream, ids, fmt="f %d/%d %d/%d %d/%d")


def save_glb(surface, path):
    """Write non-indexed primitives in chunks. UV seams require independent corners."""
    doc = dict(asset={"version": "2.0", "generator": "meshsplat"}, scene=0,
               extensionsUsed=["KHR_materials_unlit"], scenes=[{"nodes": [0]}],
               nodes=[dict(name="Multiview mesh", mesh=0)], meshes=[dict(primitives=[])],
               materials=[], textures=[], images=[], bufferViews=[], accessors=[],
               samplers=[dict(wrapS=33071, wrapT=33071, minFilter=9729, magFilter=9729)])
    # A scratch stream keeps packed GLB data off the Python heap. It is closed
    # automatically and never contains the original input photographs.
    with TemporaryFile(dir=path.parent) as binary:
        def finish(start, **options):
            doc["bufferViews"].append(dict(buffer=0, byteOffset=start,
                                           byteLength=binary.tell() - start, **options))
            binary.write(b"\0" * (-binary.tell() % 4))
            return len(doc["bufferViews"]) - 1

        for i, chart in enumerate(surface.charts()):
            start = binary.tell()
            low, high = np.full(3, np.inf), np.full(3, -np.inf)
            for faces, uv in surface.corners(chart):
                vertices = surface.mesh.vertices[surface.mesh.faces[faces]].reshape(-1, 3)
                packed = np.column_stack((vertices, uv)).astype("<f4")
                low = np.minimum(low, packed[:, :3].min(axis=0))
                high = np.maximum(high, packed[:, :3].max(axis=0))
                binary.write(packed.tobytes())
            view = finish(start, byteStride=20, target=34962)
            attr = dict(bufferView=view, count=3 * chart[1], componentType=5126)
            pos = len(doc["accessors"])
            doc["accessors"].append(dict(attr, type="VEC3", min=low.tolist(), max=high.tolist()))
            doc["accessors"].append(dict(attr, type="VEC2", byteOffset=12))
            start = binary.tell()
            surface.textures[i].save(binary, format="PNG", compress_level=3)
            doc["images"].append(dict(bufferView=finish(start), mimeType="image/png"))
            doc["textures"].append(dict(source=i, sampler=0))
            doc["materials"].append(dict(
                doubleSided=True, extensions={"KHR_materials_unlit": {}},
                pbrMetallicRoughness=dict(baseColorTexture=dict(index=i),
                                         metallicFactor=0.0, roughnessFactor=1.0)))
            doc["meshes"][0]["primitives"].append(
                dict(attributes=dict(POSITION=pos, TEXCOORD_0=pos + 1), material=i))
        size = binary.tell()
        doc["buffers"] = [dict(byteLength=size)]
        header = json.dumps(doc, allow_nan=False, separators=(",", ":")).encode()
        header += b" " * (-len(header) % 4)
        if 28 + len(header) + size >= 2**32:
            raise ValueError("GLB exceeds 4 GiB. Use a lower resolution or a smaller mesh")
        with path.open("wb") as stream:
            stream.write(struct.pack("<4sII", b"glTF", 2, 28 + len(header) + size))
            stream.write(struct.pack("<I4s", len(header), b"JSON"))
            stream.write(header)
            stream.write(struct.pack("<I4s", size, b"BIN\0"))
            binary.seek(0)
            shutil.copyfileobj(binary, stream, length=2**20)
