"""Pack an indexed multiview surface and triangle charts for a browser viewer."""

from io import BytesIO
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryFile

import numpy as np
from PIL import Image

from .bake_export import Surface
from .predict import BLOCK, CODING, encode_block, validate_coding


def _charts(surface, limit):
    """Split the existing, padded triangle tiles into bounded WebP pages."""
    size = surface.resolution + 2
    side = limit // size
    if side < 1:
        raise ValueError("Page size must fit one padded triangle")
    offset = 0
    for image, (_, total, width, height) in zip(surface.textures, surface.charts(), strict=True):
        if (width, height) != image.size or image.mode != "RGB":
            raise ValueError("Inconsistent texture layout")
        cols = width // size
        atlas = np.asarray(image).reshape(height//size, size, cols, size, 3).swapaxes(1, 2)
        for start in range(0, total, side*side):
            count = min(total-start, side*side)
            w = min(side, count)
            h = (count+w-1)//w
            tiles = np.zeros((w*h, size, size, 3), dtype=np.uint8)
            index = np.arange(start, start+count)
            tiles[:count] = atlas[index//cols, index%cols]
            pixels = tiles.reshape(h, w, size, size, 3).swapaxes(1, 2).reshape(h*size, w*size, 3)
            yield count, Image.fromarray(pixels)
            offset += count
        del atlas
    if offset != len(surface.mesh.faces):
        raise ValueError("Missing face charts")


def stream_index(path):
    """Compute an MVS1 transfer index without loading the file into memory.

    This indexes byte boundaries and digests. Use lod.read_base to validate
    the decoded geometry of an existing package separately.
    """
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.sha256()
    parts = []
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8 or prefix[:4] not in (b"MVM1", b"MVM2", b"MVM3"):
            raise ValueError("Invalid MVM base file")
        length, = struct.unpack_from("<I", prefix, 4)
        if not 0 < length <= 4 << 20 or length+8 > size:
            raise ValueError("Invalid base header length")
        header = stream.read(length)
        obj = json.loads(header)
        if (not isinstance(obj, dict) or not isinstance(obj.get("pages"), list)
                or not obj["pages"] or not all(isinstance(p, dict) for p in obj["pages"])):
            raise ValueError("Invalid texture page list")
        validate_coding(prefix[:4], obj)
        lengths = [8+length, obj.get("geometryBytes"), *(p.get("bytes") for p in obj["pages"])]
        if any(type(n) is not int or n <= 0 for n in lengths) or sum(lengths) != size:
            raise ValueError("Base segments disagree with file length")
        stream.seek(0)
        for i, n in enumerate(lengths):
            if i == 1 and prefix[:4] == b"MVM3":
                from .valence import segments
                nv, nf = obj.get("vertices"), obj.get("triangles")
                if (not all(type(x) is int and x > 0 for x in (nv, nf))
                        or max(n, 6*nv + 12*nf) > 512 << 20):
                    raise ValueError("Invalid geometry size")
                data = stream.read(n)
                chunks = [dict(bytes=len(b), sha256=hashlib.sha256(b).hexdigest())
                          for b in segments(data, nv, nf)]
                parts.append(dict(bytes=n, sha256=hashlib.sha256(data).hexdigest(), blocks=chunks))
                digest.update(data)
                del data
                continue
            checksum = hashlib.sha256()
            remaining = n
            while remaining:
                block = stream.read(min(remaining, 1 << 20))
                if not block:
                    raise ValueError("Truncated segment")
                checksum.update(block)
                digest.update(block)
                remaining -= len(block)
            parts.append(dict(bytes=n, sha256=checksum.hexdigest()))
        if stream.read(1):
            raise ValueError("Unaccounted base bytes")
    return dict(format="MVS1", sha256=digest.hexdigest(), segments=parts)


def pack(surface: Surface, dest: Path, *, quality=87, limit=4096, predict=False,
         strict=False):
    """JSON header, gzip XYZ/index buffer, then ordered WebP pages.

    Set predict=True for reversible MVM2 block prediction. The default is
    MVM1. Set strict=True to reject faces flattened or flipped by rounding.
    UVs are implicit in triangle order. The first corner occupies the center
    of texel (1,1) relative to each padded chart. The other two corners
    advance resolution-1 texels along +u and +v respectively.
    """
    if not 1 <= quality <= 100 or surface.resolution != 4:
        raise ValueError("Base encoding requires quality 1–100 and four samples per edge")
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    # The prefix contains compressed byte counts. Spool the payload on the
    # output drive so encoding one page never retains every previous page.
    with TemporaryFile(dir=dest.parent) as payload:
        return _write(surface, dest, quality, limit, payload, predict, strict)


def _rounding(mesh, lower, extent):
    """Check actual quantized geometry in bounded triangle batches."""
    collapsed = flipped = 0
    for i in range(0, len(mesh.faces), BLOCK):
        f = mesh.faces[i:i+BLOCK]
        if (not np.issubdtype(f.dtype, np.integer)
                or f.min() < 0 or f.max() >= len(mesh.vertices)):
            raise ValueError("Triangle index outside the source mesh")
        if any(np.any(f[:, j] == f[:, j-1]) for j in range(3)):
            raise ValueError("Repeated triangle index")
        pts = mesh.vertices[f]
        q = np.rint((pts-lower)*(65535/extent)).clip(0, 65535)
        normal = np.cross(pts[:, 1]-pts[:, 0], pts[:, 2]-pts[:, 0])
        changed = np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0])
        flat = np.all(changed == 0, axis=1)
        collapsed += int(np.count_nonzero(flat & np.any(normal != 0, axis=1)))
        # Cross products transform by the inverse transpose times a
        # positive determinant under the diagonal metric scale.
        flipped += int(np.count_nonzero(np.einsum("ij,ij->i", normal, changed/extent) < 0))
    return dict(collapsedFaces=collapsed, flippedFaces=flipped)


def predict_file(source, dest):
    """Convert an MVM1 base to MVM2 without rounding again or re-encoding WebP.

    Existing manifests still refer to the original base digest. Rebuild
    their bindings only after verifying equality of the decoded geometry.
    """
    from .lod import read_base

    source, dest = Path(source), Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    read_base(source)  # enforce bounded counts, page sizes and index validity
    with source.open("rb") as inp, TemporaryFile(dir=dest.parent) as buf:
        magic, n = struct.unpack("<4sI", inp.read(8))
        if magic != b"MVM1":
            raise ValueError("Expected an original MVM1 input")
        header = json.loads(inp.read(n))
        start = inp.tell()+header["geometryBytes"]
        with gzip.GzipFile(fileobj=inp, mode="rb") as old, gzip.GzipFile(
                filename="", fileobj=buf, mode="wb", compresslevel=6, mtime=0) as new:
            for count, dtype in ((header["vertices"], "<u2"), (header["triangles"], "<u4")):
                for i in range(0, count, BLOCK):
                    rows = min(BLOCK, count-i)
                    data = old.read(rows*3*np.dtype(dtype).itemsize)
                    new.write(encode_block(np.frombuffer(data, dtype).reshape(rows, 3)))
        header.update(geometryBytes=buf.tell(), geometryCoding=CODING)
        encoded = json.dumps(header, separators=(",", ":"), allow_nan=False).encode("utf-8")
        with dest.open("xb") as out:
            out.write(struct.pack("<4sI", b"MVM2", len(encoded)))
            out.write(encoded)
            buf.seek(0)
            shutil.copyfileobj(buf, out, length=1 << 20)
            inp.seek(start)
            shutil.copyfileobj(inp, out, length=1 << 20)
    index = stream_index(dest)
    return dict(header, sha256=index["sha256"], stream=index, bytes=dest.stat().st_size)


def _write(surface, dest, quality, limit, payload, predict, strict):
    mesh = surface.mesh
    lower = mesh.vertices.min(axis=0)
    extent = mesh.vertices.max(axis=0) - lower
    extent[extent == 0] = 1.0
    if len(mesh.vertices) >= (2**31 if predict else 2**32):
        raise ValueError("Mesh exceeds the supported index range")
    rounding = _rounding(mesh, lower, extent)
    if strict and any(rounding.values()):
        raise ValueError(f"Quantization damaged faces: {rounding}")
    error = 0.
    with gzip.GzipFile(filename="", fileobj=payload, mode="wb",
                       compresslevel=6 if predict else 5, mtime=0) as stream:
        for j in range(0, len(mesh.vertices), BLOCK):
            v = mesh.vertices[j:j+BLOCK]
            q = np.rint((v-lower) * (65535/extent)).clip(0, 65535).astype("<u2")
            error = max(error, float(np.linalg.norm(q*(extent/65535)+lower-v, axis=1).max()))
            stream.write(encode_block(q) if predict else q.tobytes())
        for j in range(0, len(mesh.faces), BLOCK):
            indices = mesh.faces[j:j+BLOCK].astype("<u4")
            stream.write(encode_block(indices) if predict else indices.tobytes())
    meta = dict(vertices=len(mesh.vertices), triangles=len(mesh.faces), min=lower.tolist(),
                extent=extent.tolist(), geometryBytes=payload.tell(), pages=[])
    for count, image in _charts(surface, limit):
        output = BytesIO()
        image.save(output, format="WEBP", quality=quality, method=3)
        payload.write(output.getbuffer())
        meta["pages"].append(dict(width=image.width, height=image.height, triangles=count,
                                  bytes=output.tell(), resolution=surface.resolution))
    if predict:
        meta["geometryCoding"] = CODING
    header = json.dumps(meta, separators=(",", ":"), allow_nan=False).encode("utf-8")
    with dest.open("xb") as stream:
        stream.write(struct.pack("<4sI", b"MVM2" if predict else b"MVM1", len(header)))
        stream.write(header)
        payload.seek(0)
        shutil.copyfileobj(payload, stream, length=1 << 20)
    index = stream_index(dest)
    return dict(meta, sha256=index["sha256"], stream=index, bytes=dest.stat().st_size,
                webpQuality=quality, maxPositionError=error, **rounding)


def main():
    import argparse
    from contextlib import ExitStack
    from .bake_export import asset_name
    from .core import Mesh

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path, help="Source mesh NPZ used for the photo bake")
    parser.add_argument("bake", type=Path, help="Directory containing bake.json and albedo pages")
    parser.add_argument("--quality", type=int, default=87)
    parser.add_argument("--predict", action="store_true", help="Use lossless MVM2 block predictors")
    parser.add_argument("--strict", action="store_true", help="Reject rounding-induced collapse or flips")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        info = json.loads((args.bake / "bake.json").read_text(encoding="utf-8"))
        with np.load(args.mesh, allow_pickle=False) as source:
            vertices, faces = source["vertices"], source["faces"]
            if "sourceMeshSha256" in info:
                from .bake import mesh_fingerprint
                if mesh_fingerprint(vertices, faces) != info["sourceMeshSha256"]:
                    raise ValueError("Source geometry or face order differs from the photo bake")
            mesh = Mesh(np.asarray(vertices, dtype=float)*info["scale"] + info["offset"], faces)
        if len(mesh.vertices) != info["vertices"] or len(mesh.faces) != info["triangles"]:
            raise ValueError("Bake and source mesh counts do not match")
        with ExitStack() as stack:
            images = [stack.enter_context(Image.open(args.bake / asset_name("albedo", i)))
                      for i in range(len(info["pages"]))]
            surface = Surface(mesh, info["resolution"], images)
            stats = pack(surface, args.out, quality=args.quality,
                         predict=args.predict, strict=args.strict)
        print(json.dumps(stats, indent=2))
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
