"""Transcode the 4x4 charts of an MVM overview into progressive MSP1 packets."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image

from .core import Mesh, Model
from .lod import read_base
from .progressive import _ENTRY, _HEADER, pack

BLOCK = 8192


def _ranges(data, layout, limit):
    """Bind each transport range to complete packets in a single precision pass."""
    ranges = []

    def emit(end):
        start = sum(row["bytes"] for row in ranges)
        if end > start:
            ranges.append(dict(bytes=end-start, sha256=sha256(data[start:end]).hexdigest()))

    emit(layout.base_bytes)
    cursor = start = layout.base_bytes
    for i in range(layout.coarse_packets + layout.fine_packets):
        _, length = _ENTRY.unpack_from(data, _HEADER.size + i * _ENTRY.size)
        if cursor == layout.coarse_bytes or cursor + length - start > limit:
            emit(cursor)
            start = cursor
        cursor += length
    emit(cursor)
    if cursor != len(data):
        raise ValueError("MSP1 packet lengths do not match")
    return ranges


def encode_overview(source, dest, *, range_bytes=2 << 20, color_step=1):
    """Keep grid and face IDs. Quantize chart corrections in RGB code units."""
    if type(color_step) is not int or not 1 <= color_step <= 8:
        raise ValueError("Expected an integer color step from 1 to 8")
    if not 0 < range_bytes <= 8 << 20:
        raise ValueError("Expected a range target up to 8 MiB")
    src, dest = Path(source), Path(dest)
    if dest.suffix.lower() != ".msp" or (dest.exists() and src.samefile(dest)):
        raise ValueError("Expected a separate .msp output")
    base = read_base(src)
    n, m = len(base.vertices), len(base.faces)
    charts = np.empty((m, 4, 4, 3), dtype=np.uint8)
    with src.open("rb") as f:
        _, size = struct.unpack("<4sI", f.read(8))
        header = json.loads(f.read(size))
        f.seek(header["geometryBytes"], 1)
        for start, page in zip(base.starts, base.pages):
            w, h, count = (page[k] for k in ("width", "height", "triangles"))
            with Image.open(BytesIO(f.read(page["bytes"]))) as image:
                if image.size != (w, h):
                    raise ValueError("Inconsistent overview page dimensions")
                atlas = np.asarray(image.convert("RGB")).reshape(h//6, 6, w//6, 6, 3)
                ids = np.arange(count)
                charts[start:start+count] = atlas[ids//(w//6), 1:5, ids%(w//6), 1:5]
    # Keep the affine transform outside the file so the position values stay
    # exactly representable as unsigned shorts in the GPU path.
    grid = np.rint((base.vertices - header["min"]) / header["extent"] * 65535)
    if grid.min() < 0 or grid.max() > 65535:
        raise ValueError("Overview outside the source grid")
    mesh = Mesh(grid, base.faces)
    # The least-squares shared color for the corner samples is their mean.
    colors = np.zeros((n, 3))
    counts = np.bincount(mesh.faces.ravel(), minlength=n)
    for corner, (y, x) in enumerate(((0, 0), (0, 3), (3, 0))):
        np.add.at(colors, mesh.faces[:, corner], charts[:, y, x])
    colors = color_step * np.rint(colors / np.maximum(1, counts[:, None]) / color_step)
    residual = np.empty_like(charts, dtype=np.float32)
    y, x = np.indices((4, 4))
    basis = np.stack((3 - x - y, x, y), axis=-1) / 3
    for a in range(0, m, BLOCK):
        cut = slice(a, a + BLOCK)
        prediction = np.einsum("yxk,fkc->fyxc", basis, colors[mesh.faces[cut]])
        residual[cut] = (charts[cut] - prediction) / 255
    model = Model(mesh, colors[:, None] / 255, residual, [0, 0, 0])
    bits = max(1, 3 - (color_step.bit_length()-1))
    layout = pack(model, dest, step=color_step/255, bits=bits, block=BLOCK)
    data = dest.read_bytes()
    return dict(format="MSP1", sourceSha256=base.sha256, sha256=sha256(data).hexdigest(),
                vertices=n, triangles=m, min=header["min"], extent=header["extent"],
                bytes=len(data), baseBytes=layout.base_bytes, coarseBytes=layout.coarse_bytes,
                ranges=_ranges(data, layout, range_bytes), url=dest.name)
