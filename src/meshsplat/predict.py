"""Lossless MVM2 predictors over the original quantized MVM1 buffers.

Predictors reset at every block. No vertex, face or atlas chart is reordered.
"""

import numpy as np


BLOCK = 65536
CODING = "predict-v1"
VALENCE = "valence-v1"
CHARTS = "avif-charts-v1"


def validate_coding(magic, header):
    """Match version, predictor and optional chart codecs before decoding."""
    if not isinstance(header, dict) or magic not in (b"MVM1", b"MVM2", b"MVM3"):
        raise ValueError("Unsupported base mesh format")
    if (("inheritance" in header and magic != b"MVM3")
            or (magic == b"MVM1" and "geometryCoding" in header)
            or (magic == b"MVM2" and header.get("geometryCoding") != CODING)
            or (magic == b"MVM3" and header.get("geometryCoding") != VALENCE)):
        raise ValueError("Unsupported base geometry coding")
    pages = header.get("pages")
    if not isinstance(pages, list) or not pages:
        raise ValueError("Expected base texture pages")
    for page in pages:
        if (not isinstance(page, dict) or "compactCharts" in page
                or "codec" in page and (magic != b"MVM3" or page["codec"] != CHARTS)):
            raise ValueError("Invalid base page codec")


def encode_block(rows):
    """Return byte planes for a block of position or triangle triplets."""
    values = np.asarray(rows)
    if (values.dtype not in (np.dtype("<u2"), np.dtype("<u4"))
            or values.ndim != 2 or values.shape[1] != 3 or not 1 <= len(values) <= BLOCK):
        raise ValueError("Expected a block of uint16 positions or uint32 triangles")
    width = values.itemsize
    if width == 2:
        previous = values[:-1]
    else:
        # Marching surfaces usually introduce nearby IDs at the active front.
        previous = np.maximum.accumulate(values[:-1].max(axis=1))[:, None]
    delta = np.array(values, order="C", copy=True)
    np.subtract(values[1:], previous, out=delta[1:])
    # ZigZag with explicit unsigned arithmetic, including the sign bit.
    high = delta >> (8*width-1)
    codes = (delta << 1) ^ (np.zeros_like(high)-high)
    return codes.astype(values.dtype, copy=False).view("u1").T.tobytes()


def decode_geometry(raw, vertices, triangles):
    """Restore the two integer arrays after bounded gzip decompression."""
    if memoryview(raw).nbytes != vertices*6 + triangles*12:
        raise ValueError("Incorrect predicted geometry size")
    positions = np.empty((vertices, 3), "<u2")
    faces = np.empty((triangles, 3), "<u4")
    offset = 0
    for output in (positions, faces):
        width = output.itemsize
        for start in range(0, len(output), BLOCK):
            dest = output[start:start+BLOCK]
            planes = np.frombuffer(raw, "u1", dest.nbytes, offset)
            codes = planes.reshape(3*width, len(dest)).T.copy().view(output.dtype)
            offset += dest.nbytes
            signed = ((codes >> 1) ^ (np.zeros_like(codes)-(codes & 1)))
            if width == 2:
                np.cumsum(signed, axis=0, dtype=np.uint16, out=dest)
            else:
                # Each change in the running maximum is just the largest
                # positive residual in the current row. This avoids a
                # per-triangle Python loop while retaining exact wraparound.
                delta = signed.astype("<u4", copy=False).view("<i4")
                growth = np.maximum(delta.max(axis=1), 0)
                dest[:] = delta
                dest[1:] += np.cumsum(growth[:-1], dtype=np.uint32)[:, None]
                if dest.max() >= vertices:
                    raise ValueError("Invalid predicted triangle indices")
    return positions, faces
