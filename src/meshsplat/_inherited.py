"""Parent-derived correction batches. No triangle indices go on the wire."""

import struct
import zlib

import numpy as np


BLOCK = 512


def _require(ok, message):
    if not ok:
        raise ValueError("MVD2: " + message)


def local_faces(parent, p, remove):
    """Renumber in order of first use, independent of the parent's ID space."""
    indices = np.asarray(parent)
    _require(indices.shape == (p, 3) and indices.dtype.kind in "ui",
             "expected the canonical parent index buffer")
    selected = indices[remove]
    _require(selected.min() >= 0 and selected.max() < 1 << 32, "invalid parent index")
    _, first, inverse = np.unique(selected.ravel(), return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty(len(first), "<u4")
    rank[order] = np.arange(len(first))
    return rank[inverse].reshape(-1, 3)


def _pack(mask):
    return np.packbits(mask, bitorder="little").tobytes()


def _unpack(cursor, count):
    b = np.frombuffer(cursor.take((count+7)//8), np.uint8)
    if count % 8:
        _require(int(b[-1]) >> (count % 8) == 0, "nonzero bit padding")
    return np.unpackbits(b, count=count, bitorder="little")


def _encode_delta(delta):
    # Omit inactive vertices, then choose a width independently for every
    # axis of every block. Only the final partial byte of each plane is padded.
    active = np.any(delta != 0, axis=1)
    d = delta[active].astype(np.int64)
    z = ((d << 1) ^ (d >> 63)).astype(np.uint32)
    out = bytearray(_pack(active))
    for start in range(0, len(z), BLOCK):
        for axis in z[start:start+BLOCK].T:
            width = int(axis.max()).bit_length()
            out.append(width)
            planes = (axis >> np.arange(width, dtype=np.uint32)[:, None]) & 1
            out.extend(np.packbits(planes, axis=1, bitorder="little").tobytes())
    return out


def _decode_delta(cursor, n):
    active = _unpack(cursor, n).astype(bool)
    values = np.zeros((int(active.sum()), 3), np.uint32)
    for start in range(0, len(values), BLOCK):
        for axis in values[start:start+BLOCK].T:
            width = cursor.byte()
            _require(width <= 32, "invalid displacement width")
            for shift in range(width):
                plane = _unpack(cursor, len(axis)).astype(np.uint32)
                if shift+1 == width:
                    _require(plane.any(), "redundant displacement plane")
                axis |= plane << shift
    _require(np.all(values.any(axis=1)), "inactive displacement marked active")
    z = values.astype(np.int64)
    delta = np.zeros((n, 3), np.int32)
    delta[active] = (z >> 1) ^ -(z & 1)
    return delta


def bounds(p, r, n):
    # The final partial block has at most 96 bytes of plane padding.
    lo = 5 + min(r, 8+(r+7)//8) + (n+7)//8
    hi = (5 + max(3*r, 8+(p+7)//8) + (n+7)//8 + 12*n
          + 3*((n+BLOCK-1)//BLOCK) + 96)
    return lo, hi


def candidates(batch, parent, p, gaps):
    faces = local_faces(parent, p, batch.remove)
    if not np.array_equal(faces, batch.faces):
        return
    checksum = struct.pack("<I", zlib.crc32(faces))
    delta = _encode_delta(batch.delta)
    yield checksum + b"\0" + gaps + delta
    start = int(batch.remove[0])
    span = int(batch.remove[-1]) - start + 1
    if 8 + (span+7)//8 <= 3*len(gaps):
        mask = np.zeros(span, bool)
        mask[batch.remove-start] = True
        yield checksum + struct.pack("<BII", 1, start, span) + _pack(mask) + delta


def decode(cursor, p, r, n, parent):
    crc, flags = struct.unpack("<IB", cursor.take(5))
    if flags == 1:
        start, span = struct.unpack("<II", cursor.take(8))
        _require(r <= span <= p-start, "invalid parent span")
        mask = _unpack(cursor, span)
        _require(mask[0] and mask[-1] and mask.sum() == r, "invalid removal bitmap")
        remove = np.flatnonzero(mask).astype(np.uint32) + start
    elif flags == 0:
        ids = np.fromiter((cursor.var() for _ in range(r)), np.int64, count=r)
        ids = ids.cumsum() + np.arange(r)
        _require(ids[-1] < p, "invalid parent reference")
        remove = ids.astype(np.uint32)
    else:
        raise ValueError("MVD2: invalid removal encoding")
    faces = local_faces(parent, p, remove)
    _require(int(faces.max())+1 == n and zlib.crc32(faces) == crc, "wrong parent topology")
    delta = _decode_delta(cursor, n)
    cursor.finish()
    return remove, faces, delta
