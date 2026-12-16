"""MVL1: compact lighting observations bound to one MVM mesh."""

import gzip
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np


_HEADER = struct.Struct("<4sIB3s32s")
_LIMIT = 32 * 1024**2


def oct_encode(normals):
    """Octahedral UNORM8 pair with Y as the pole (X east, Z south)."""
    n = np.asarray(normals, dtype=np.float32)
    if (n.ndim != 2 or n.shape[1] != 3 or not np.isfinite(n).all()
            or not np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-4)):
        raise ValueError("Expected unit surface normals")
    q = n[:, (0, 2)] / np.abs(n).sum(axis=1, keepdims=True)
    folded = (1-np.abs(q[:, ::-1])) * np.where(q < 0, -1., 1.)
    uv = np.where(n[:, 1:2] < 0, folded, q)
    return np.clip(np.rint((uv+1)*127.5), 0, 255).astype("u1")


def oct_decode(codes):
    q = np.asarray(codes)
    if q.ndim != 2 or q.shape[1] != 2 or q.dtype != np.uint8:
        raise ValueError("Expected a pair of normal bytes per vertex")
    x, z = (q.astype(np.float32) / 127.5 - 1).T
    y = 1 - np.abs(x) - np.abs(z)
    fold = np.maximum(-y, 0)
    n = np.column_stack((x + np.where(x >= 0, -fold, fold), y,
                         z + np.where(z >= 0, -fold, fold)))
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def quantize(normals, gain_codes, sky):
    """Four bytes per vertex. Gain code 96 is unity, 80 steps per stop."""
    g, s = np.asarray(gain_codes), np.asarray(sky)
    if (g.dtype != np.uint8 or g.shape != (len(normals),) or s.shape != g.shape
            or not np.isfinite(s).all() or np.any((s < 0) | (s > 1))
            or np.any((g < 16) | (g > 216))):
        raise ValueError("Invalid gain code or sky factor")
    return np.column_stack((oct_encode(normals), g, np.rint(255*s).astype("u1")))


def _digest(s):
    if not isinstance(s, str) or len(s) != 64:
        raise ValueError("Expected a SHA-256 digest")
    b = bytes.fromhex(s)
    if len(b) != 32:
        raise ValueError("Invalid SHA-256 digest")
    return b


def _encode(codes):
    # Select each byte plane's predictor with the same Deflate window as
    # the decoder. A patch of constant albedo can favor literal gain bytes.
    flags = 0
    planes = []
    for axis, values in enumerate(codes.T):
        plain = np.ascontiguousarray(values)
        delta = np.empty_like(plain)
        delta[0] = plain[0]
        np.subtract(plain[1:], plain[:-1], out=delta[1:])
        # Bounded, evenly distributed samples, so full scenes need only one
        # additional compression of the full data at the end.
        def estimate(a):
            if len(a) < 4*65536:
                return len(zlib.compress(a, 3))
            offsets = np.linspace(0, len(a)-65536, 4, dtype=int)
            return sum(len(zlib.compress(a[i:i+65536], 3)) for i in offsets)
        if estimate(delta) < estimate(plain):
            flags |= 1 << axis
            plain = delta
        planes.append(plain.tobytes())
    return flags, gzip.compress(b"".join(planes), compresslevel=6, mtime=0)


def encode(base_sha256, codes):
    v = np.asarray(codes)
    if (v.dtype != np.uint8 or v.ndim != 2 or v.shape[1] != 4 or not 1 <= len(v) <= _LIMIT
            or np.any((v[:, 2] < 16) | (v[:, 2] > 216))):
        raise ValueError("Invalid MVL1 vertex fields")
    flags, data = _encode(v)
    return _HEADER.pack(b"MVL1", len(v), flags, bytes(3), _digest(base_sha256)) + data


def decode(data, base_sha256, vertices):
    if len(data) < _HEADER.size:
        raise ValueError("Truncated MVL1 header")
    magic, n, flags, reserved, digest = _HEADER.unpack_from(data)
    if (magic != b"MVL1" or n != vertices or not 1 <= n <= _LIMIT or flags > 15
            or any(reserved) or digest != _digest(base_sha256)):
        raise ValueError("Invalid MVL1 header or wrong base mesh")
    stream = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        raw = stream.decompress(memoryview(data)[_HEADER.size:], n*4 + 1)
    except zlib.error as exc:
        raise ValueError("Invalid lighting gzip") from exc
    if len(raw) != n*4 or not stream.eof or stream.unused_data or stream.unconsumed_tail:
        raise ValueError("Unexpected lighting payload length")
    v = np.frombuffer(raw, dtype=np.uint8).reshape(4, n).T.copy()
    for axis in range(4):
        if flags & (1 << axis):
            np.cumsum(v[:, axis], dtype=np.uint8, out=v[:, axis])
    if np.any((v[:, 2] < 16) | (v[:, 2] > 216)):
        raise ValueError("Invalid lighting gain range")
    return v


def write(path, base, normals, gain_codes, sky):
    """Write a verified sidecar and return the fields for the mesh descriptor."""
    if len(normals) != len(base.vertices):
        raise ValueError("Lighting must use the base vertex order")
    codes = quantize(normals, gain_codes, sky)
    data = encode(base.sha256, codes)
    if not np.array_equal(codes, decode(data, base.sha256, len(codes))):
        raise RuntimeError("Lighting verification failed")
    Path(path).write_bytes(data)
    return {"format": "MVL1", "baseSha256": base.sha256, "vertices": len(codes),
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
