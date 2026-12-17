"""An optional palette pass for early, full-coverage display of an MVM3 parent."""

import gzip
from hashlib import sha256
from pathlib import Path
import struct

import numpy as np
from PIL import Image

from ._parent_charts import read_charts
from .lod import _read_encoded
from .predict import CHARTS, VALENCE
from .webmesh import stream_index


def _palette(colors, maximum):
    # Median cut is deterministic. Remove unused entries and size the
    # packed index stream from the actual palette, including a one-color case.
    image = Image.fromarray(colors.reshape(-1, 1, 3))
    indexed = image.quantize(colors=maximum, method=Image.Quantize.MEDIANCUT,
                             dither=Image.Dither.NONE)
    used, codes = np.unique(np.asarray(indexed).ravel(), return_inverse=True)
    palette = np.asarray(indexed.getpalette(), np.uint8).reshape(-1, 3)[used]
    width = (len(used)-1).bit_length()
    raw = codes.astype(np.uint8).tobytes()
    planes = (codes[:, None] >> np.arange(width)) & 1
    packed = np.packbits(planes, bitorder="little").tobytes()
    candidates = [packed, gzip.compress(raw, compresslevel=6, mtime=0)]
    mode = int(len(candidates[1]) < len(candidates[0]))
    return (struct.pack("<4sIHBB", b"MVP1", len(colors), len(used), width, mode)
            + palette.tobytes() + candidates[mode])


def encode_preview(source, dest, *, colors=256):
    """Store only vertex colors. All geometry and fine imagery use the base file."""
    if type(colors) is not int or not 1 <= colors <= 256:
        raise ValueError("Expected 1 to 256 palette colors")
    source, dest = Path(source), Path(dest)
    h, q, faces, _, sha = _read_encoded(source)
    if (h.get("geometryCoding") != VALENCE or len(q) > 1 << 23
            or any(page.get("codec") != CHARTS for page in h["pages"])
            or any(page["triangles"] % 8192 for page in h["pages"][:-1])):
        raise ValueError("Expected a compact MVM3 parent with group-aligned photo pages")
    charts = read_charts(source, len(faces))
    total = np.zeros((len(q), 3), np.float64)
    counts = np.bincount(faces.ravel(), minlength=len(q))
    for k, (y, x) in enumerate(((0, 0), (0, 3), (3, 0))):
        np.add.at(total, faces[:, k], charts[:, y, x])
    rgb = np.rint(total / np.maximum(1, counts[:, None])).astype(np.uint8)
    data = _palette(rgb, colors)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as out:
        out.write(data)
    geometry = sum(p["bytes"] for p in stream_index(source)["segments"][:2])
    return dict(format="MVP1", sourceSha256=sha, vertices=len(q), triangles=len(faces),
                min=h["min"], extent=h["extent"], bytes=source.stat().st_size + len(data),
                baseBytes=geometry+len(data), url=dest.name,
                colors=dict(bytes=len(data), sha256=sha256(data).hexdigest()))
