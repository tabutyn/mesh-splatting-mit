"""Independent MVD2 indexed edit batches for a known canonical parent.

The enclosing stream binds a batch to a patch, scale and parent digest.
All prediction is lossless on the supplied integers. No other batch or
previous entropy state is needed. See docs/edit-codec.md for the wire format.
"""

from dataclasses import dataclass
import gzip
import struct
import zlib

import numpy as np

from . import _inherited


@dataclass(frozen=True)
class EditBatch:
    remove: np.ndarray       # R increasing parent face IDs
    anchors: np.ndarray      # N x (parent face ID, B, C)
    delta: np.ndarray        # N x 3 signed XYZ steps from anchor
    faces: np.ndarray        # F x 3 new local indices
    sources: np.ndarray      # F parent material face IDs
    uv: np.ndarray           # F x 3 x (B, C) on sources
    colors: np.ndarray       # N x 3 sRGB
    confidence: np.ndarray   # F


_HEADER = struct.Struct("<4sBBH7I")
_METHODS = ("gzip", "rans")
_MAX_BYTES = 32 << 20
_LANES = 9
_SCALE = 4096
_LOW = 1 << 23
_IDENTITY = np.array([[0, 0], [65535, 0], [0, 65535]], np.uint16)


def _check(ok, message):
    if not ok:
        raise ValueError("MVD2: " + message)


def _counts(p, r, n, f):
    _check(isinstance(p, (int, np.integer)) and not isinstance(p, bool)
           and 1 <= p <= 1 << 20, "invalid parent face count")
    _check(0 <= r <= p and 0 <= n <= 1 << 18 and 0 <= f <= 1 << 18
           and ((n >= 3 and f > 0) or (n == f == 0 and r > 0)), "invalid edit counts")


def _validated(batch, p):
    def length(a):
        _check(np.ndim(a) > 0, "expected an array")
        return len(a)

    r, n, f = map(length, (batch.remove, batch.anchors, batch.faces))
    _counts(p, r, n, f)

    def array(a, shape, dtype):
        a = np.asarray(a)
        _check(a.shape == shape and a.dtype.kind in "iu", "invalid integer array or shape")
        info = np.iinfo(dtype)
        _check(not a.size or (int(a.min()) >= info.min and int(a.max()) <= info.max),
               "integer outside representable range")
        return a.astype(dtype, copy=False)

    remove = array(batch.remove, (r,), np.uint32)
    anchors = array(batch.anchors, (n, 3), np.uint32)
    delta = array(batch.delta, (n, 3), np.int32)
    faces = array(batch.faces, (f, 3), np.uint32)
    sources = array(batch.sources, (f,), np.uint32)
    uv = array(batch.uv, (f, 3, 2), np.uint16)
    colors = array(batch.colors, (n, 3), np.uint8)
    confidence = array(batch.confidence, (f,), np.uint8)
    _check(not r or (remove[-1] < p and np.all(remove[1:] > remove[:-1])),
           "invalid removal order or range")
    _check(np.all(anchors[:, 0] < p) and np.all(sources < p), "invalid parent index")
    _check(np.all(anchors[:, 1:].sum(axis=1) <= 65535) and np.all(uv.sum(axis=2) <= 65535),
           "invalid barycentric coordinates")
    _check(np.all(faces < n) and np.all(faces != np.roll(faces, 1, axis=1)),
           "invalid local triangle")
    return EditBatch(remove, anchors, delta, faces, sources, uv, colors, confidence)


def _put(out, x):
    while x >= 128:
        out.append(128 | (x & 127))
        x >>= 7
    out.append(x)


def _zig(x):
    return x * 2 if x >= 0 else -x * 2 - 1


def _differences(values, gaps=False):
    out = bytearray()
    previous = 0
    for value in values.tolist():
        d = value - previous
        _put(out, d if gaps else _zig(d))
        previous = value + gaps
    return bytes(out)


def _axis(axis):
    # Choose a zero or previous-value predictor and either LEB128 or MSB-first
    # bitplanes. Across the full int32 range the latter predictor needs 33 bits.
    best = None
    axis = axis.astype(np.int64)
    for prediction, d in enumerate((axis, np.diff(axis, prepend=0))):
        codes = (d << 1) ^ (d >> 63)
        width = int(codes.max(initial=0)).bit_length()
        packed = width * ((len(codes) + 7) // 8)
        var_size = len(codes) + sum(np.count_nonzero(codes >= (1 << b))
                                    for b in (7, 14, 21, 28))
        if best is not None and 1 + min(packed, var_size) >= len(best):
            continue
        if packed < var_size:
            out = bytearray([prediction * 64 + width + 1])
            for shift in reversed(range(width)):
                out.extend(np.packbits((codes >> shift) & 1).tobytes())
        else:
            out = bytearray([prediction * 64])
            for x in codes.tolist():
                _put(out, x)
        best = bytes(out)
    return best


def _triangles(faces):
    out = bytearray()
    previous = []
    frontier = 0
    for tri in faces.tolist():
        # Match a reversed edge at any rotation, retaining the exact original
        # winding and first corner, including at material discontinuities.
        tag = 0
        for k in range(3):
            if tri[k] in previous:
                j = previous.index(tri[k])
                if tri[(k+1) % 3] == previous[j-1]:
                    tag = 1 + 3*j + k
                    break
        out.append(tag)
        for v in ([tri[k-1]] if tag else tri):
            _put(out, _zig(v - frontier))
        frontier = max(frontier, max(tri)+1)
        previous = tri
    return bytes(out)


def _planes(values):
    return np.ascontiguousarray(values, dtype="<u2").view("u1").T.tobytes()


def _simplex_uv(batch):
    """Reuse each vertex's preceding UV, or code the simplex feature it lies on."""
    ids, uv = batch.faces.ravel(), batch.uv.reshape(-1, 2)
    # Group by vertex without changing the visit order within a vertex.
    order = np.argsort(ids, kind="stable")
    same = ids[order[1:]] == ids[order[:-1]]
    predicted = batch.anchors[ids, 1:].astype(np.uint16)
    predicted[order[1:][same]] = uv[order[:-1][same]]
    b, c = uv.astype(np.uint32).T
    tags = np.select([np.all(predicted == uv, axis=1), (b == 0) & (c == 0),
                      b == 65535, c == 65535, c == 0, b == 0, b+c == 65535],
                     range(7), default=7).astype(np.uint8)
    packed = np.packbits((tags[:, None] >> np.arange(3)) & 1, bitorder="little")
    return packed.tobytes() + uv[_literal_weights(tags)].astype("<u2").tobytes()


def _literal_weights(tags):
    return np.column_stack(((tags == 4) | (tags >= 6), (tags == 5) | (tags == 7)))


def _first_anchors(remove, faces, n):
    """An ID's first appearance identifies a specific original face corner."""
    ids = faces.ravel()
    first = np.full(n, len(ids), np.int64)
    np.minimum.at(first, ids, np.arange(len(ids)))
    if first[-1] == len(ids) or np.any(first[1:] <= first[:-1]):
        return None
    return np.column_stack((remove[first // 3], _IDENTITY[first % 3]))


def _predictions(batch):
    a, faces = batch.anchors, batch.faces
    gaps = _differences(batch.remove, True)
    delta = b"".join(_axis(axis) for axis in batch.delta.T)
    triangles = _triangles(faces)
    if (len(faces) and np.array_equal(batch.remove, batch.sources)
            and not batch.colors.any() and not batch.confidence.any()
            and np.all(batch.uv == _IDENTITY)
            and np.array_equal(_first_anchors(batch.remove, faces, len(a)), a)):
        return {2: (gaps, delta, triangles)}
    uv = batch.uv - a[faces, 1:].astype(np.uint16)
    rgb = batch.colors.copy()
    rgb[:, 0] -= rgb[:, 1]
    rgb[:, 2] -= rgb[:, 1]
    rgb[1:] -= rgb[:-1]
    left = (gaps, _differences(a[:, 0]), _planes(a[:, 1:]), delta, triangles,
            _differences(batch.sources))
    right = (rgb.T.tobytes(), batch.confidence.tobytes())
    variants = {0: (*left, _planes(uv.reshape(-1, 2)), *right)}
    if len(faces):
        variants[1] = (*left, _simplex_uv(batch), *right)
    return variants


class _Cursor:
    def __init__(self, data):
        self.data = data
        self.i = 0

    def take(self, count):
        start = self.i
        self.i += count
        _check(self.i <= len(self.data), "truncated payload")
        return self.data[start:self.i]

    def byte(self):
        _check(self.i < len(self.data), "truncated payload")
        self.i += 1
        return self.data[self.i-1]

    def var(self):
        x = 0
        for shift in (0, 7, 14, 21, 28):
            b = self.byte()
            x |= (b & 127) << shift
            if b < 128:
                _check(not shift or b, "noncanonical integer")
                return x
        raise ValueError("MVD2: overlong integer")

    def signed(self):
        x = self.var()
        return (x >> 1) ^ -(x & 1)

    def finish(self):
        _check(self.i == len(self.data), "unused payload bytes")


def _encode_context(lane):
    """One static byte rANS model with a literal escape for noisy contexts."""
    prefix = bytearray()
    _put(prefix, len(lane))
    literal = bytes(prefix) + b"\x00" + lane
    if len(lane) <= 1:
        return literal
    counts = np.bincount(np.frombuffer(lane, "u1"), minlength=256)
    used = np.flatnonzero(counts)
    k = len(used)
    if k == 1:
        return bytes(prefix) + bytes([1, lane[0]])
    # Reserve one slot per used symbol, then assign the remaining slots
    # by largest remainder. Stable ties make equal inputs reproducible.
    scaled = counts[used] * (_SCALE - k)
    freq = np.zeros(256, np.int64)
    freq[used] = 1 + scaled // len(lane)
    order = np.argsort(-(scaled % len(lane)), kind="stable")
    freq[used[order[:_SCALE - freq.sum()]]] += 1
    prefix.extend([2, k-1])
    for symbol in used.tolist():
        prefix.append(symbol)
        if symbol != used[-1]:
            _put(prefix, int(freq[symbol]))
    # Skip the Python coding loop when even the ideal cost exceeds literals.
    bits = np.dot(counts[used], 12 - np.log2(freq[used]))
    if len(prefix) + bits / 8 >= len(literal):
        return literal
    start = (np.cumsum(freq) - freq).tolist()
    freq = freq.tolist()
    state, out = _LOW, bytearray()
    for s in reversed(lane):
        f = freq[s]
        while state >= (1 << 19) * f:
            out.append(state & 255)
            state >>= 8
        q, r = divmod(state, f)
        state = (q << 12) + r + start[s]
    encoded = bytes(prefix) + struct.pack("<I", state) + bytes(reversed(out))
    return encoded if len(encoded) < len(literal) else literal


def _decode_context(cursor, remaining):
    size, tag = cursor.var(), cursor.byte()
    _check(size <= remaining, "context overflow")
    if tag == 0:
        return cursor.take(size)
    if tag == 1:
        _check(size >= 2, "invalid constant context")
        return cursor.take(1) * size
    _check(tag == 2, "invalid context mode")
    k = cursor.byte() + 1
    _check(2 <= k <= size, "invalid alphabet size")
    lookup, previous = [], -1
    for i in range(k):
        s = cursor.byte()
        f = cursor.var() if i+1 < k else _SCALE - len(lookup)
        _check(s > previous and 1 <= f <= _SCALE - len(lookup), "invalid frequency table")
        lookup.extend([(s, f, len(lookup))] * f)
        previous = s
    state, = struct.unpack("<I", cursor.take(4))
    _check(_LOW <= state < _LOW*256, "invalid initial state")
    out = bytearray(size)
    for i in range(size):
        slot = state & 4095
        s, f, start = lookup[slot]
        out[i] = s
        state = f * (state >> 12) + slot - start
        while state < _LOW:
            state = (state << 8) + cursor.byte()
    _check(state == _LOW, "invalid final state")
    return bytes(out)


def encode_batch(batch, *, parent_faces, method="auto", parent_indices=None):
    """Optionally reuse verified parent connectivity for exact corrections."""
    _check(method in ("auto", *_METHODS), "unknown compression method")
    batch = _validated(batch, parent_faces)
    variants = _predictions(batch)
    candidates, contexts = [], {}
    for flags, lanes in variants.items():
        if method != "rans":
            raw = b"".join(lanes)
            candidates.append((0, flags, gzip.compress(raw, compresslevel=6, mtime=0), len(raw)))
        if method != "gzip":
            # Reuse identical contexts across UV variants within this batch.
            for lane in lanes:
                if lane not in contexts:
                    contexts[lane] = _encode_context(lane)
            candidates.append((1, flags, b"".join(contexts[lane] for lane in lanes),
                               sum(map(len, lanes))))
    if parent_indices is not None and method != "rans" and 2 in variants:
        for raw in _inherited.candidates(batch, parent_indices, parent_faces, variants[2][0]):
            candidates.append((0, 3, gzip.compress(raw, compresslevel=9, mtime=0), len(raw)))
    mode, flags, payload, size = min(candidates, key=lambda x: (len(x[2]), x[0], x[1]))
    _check(max(size, len(payload)) <= _MAX_BYTES, "oversized batch")
    head = _HEADER.pack(b"MVD2", 1, mode, flags, parent_faces, len(batch.remove),
                        len(batch.anchors), len(batch.faces), size, len(payload), 0)[:-4]
    checksum = zlib.crc32(payload, zlib.crc32(head))
    return head + struct.pack("<I", checksum) + payload


def inspect_batch(data):
    """Check framing and CRC without inflating or validating the edit itself."""
    _check(_HEADER.size <= len(data) <= _HEADER.size + _MAX_BYTES, "invalid batch length")
    magic, version, mode, flags, p, r, n, f, size, length, crc = _HEADER.unpack_from(data)
    _check(magic == b"MVD2" and version == 1 and mode < 2 and
           (flags == 0 or (flags in (1, 2) and f > 0)
            or (flags == 3 and f > 0 and mode == 0)), "invalid header")
    _counts(p, r, n, f)
    if flags in (2, 3):
        _check(r == f and n <= 3*f, "invalid correction counts")
        minimum, maximum = (_inherited.bounds(p, r, n) if flags == 3 else
                            (r + 2*f + 5, 3*r + 15*n + 10*f + 3))
    else:
        tags = (9*f+7)//8 if flags else 0
        minimum = r + 8*n + 4*f + 3 + (tags if flags else 12*f)
        maximum = 3*r + 25*n + 26*f + 3 + tags
    _check(minimum <= size <= min(_MAX_BYTES, maximum)
           and length == len(data)-_HEADER.size and length > 0, "invalid payload size")
    _check(zlib.crc32(memoryview(data)[36:], zlib.crc32(data[:32])) == crc,
           "checksum mismatch")
    return dict(method=_METHODS[mode], uvCoding=("planes", "simplex", "identity", "inherited")[flags],
                rawBytes=size, bytes=len(data),
                parentFaces=p, removed=r, vertices=n, triangles=f)


def _inflate(data, mode, size, lanes):
    if mode == "gzip":
        _check(len(data) >= 18 and data[:4] == b"\x1f\x8b\x08\0"
               and int.from_bytes(data[-4:], "little") == size, "invalid gzip framing")
        decoder = zlib.decompressobj(31)
        try:
            raw = decoder.decompress(data, size+1)
        except zlib.error as exc:
            raise ValueError("MVD2: invalid gzip payload") from exc
        _check(decoder.eof and not decoder.unused_data, "invalid gzip framing")
    else:
        cursor, raw = _Cursor(data), bytearray()
        for _ in range(lanes):
            raw.extend(_decode_context(cursor, size-len(raw)))
        cursor.finish()
    _check(len(raw) == size, "incorrect decoded size")
    return raw


def _read_axis(cursor, n):
    tag = cursor.byte()
    mode = tag & 63
    _check(tag < 128 and mode <= 34, "invalid residual mode")
    if mode:
        values = np.zeros(n, np.int64)
        for _ in range(mode-1):
            plane = np.frombuffer(cursor.take((n+7)//8), "u1")
            _check(n % 8 == 0 or not int(plane[-1]) & ((1 << (8-n%8))-1),
                   "nonzero bitplane padding")
            values <<= 1
            values |= np.unpackbits(plane, count=n)
        values = (values >> 1) ^ -(values & 1)
    else:
        values = np.fromiter((cursor.signed() for _ in range(n)), np.int64, count=n)
    if tag & 64:
        values = values.cumsum()
    _check(np.all((-2**31 <= values) & (values < 2**31)), "residual overflow")
    return values


def _read_triangles(cursor, n, f):
    faces = np.empty((f, 3), np.uint32)
    previous, frontier = [], 0
    for i in range(f):
        tag = cursor.byte()
        if tag:
            _check(i > 0 and tag <= 9, "invalid edge reuse")
            j, k = divmod(tag-1, 3)
            tri = [0, 0, 0]
            tri[k], tri[(k+1) % 3] = previous[j], previous[j-1]
            tri[k-1] = frontier + cursor.signed()
        else:
            tri = [frontier + cursor.signed() for _ in range(3)]
        _check(0 <= min(tri) and max(tri) < n, "invalid local index")
        faces[i] = tri
        frontier = max(frontier, max(tri)+1)
        previous = tri
    return faces


def _read_simplex(cursor, anchors, faces):
    ids = faces.ravel()
    size = 3*len(ids)
    stream = np.frombuffer(cursor.take((size+7)//8), "u1")
    _check(not size % 8 or not int(stream[-1]) >> (size % 8), "nonzero UV padding")
    bits = np.unpackbits(stream, count=size, bitorder="little").reshape(-1, 3)
    tags = bits @ np.array([1, 2, 4], np.uint8)
    literals = _literal_weights(tags)
    uv = np.zeros((len(ids), 2), np.uint16)
    uv[literals] = np.frombuffer(cursor.take(2*int(literals.sum())), "<u2")
    uv[tags == 2, 0] = uv[tags == 3, 1] = 65535
    uv[tags == 6, 1] = 65535 - uv[tags == 6, 0]
    # Propagate the most recent explicit pair through runs of tag 0. Seed
    # each vertex with its own anchor so a first-corner prediction is exact.
    order = np.argsort(ids, kind="stable")
    starts = np.r_[True, ids[order[1:]] != ids[order[:-1]]]
    initial = order[starts & (tags[order] == 0)]
    uv[initial] = anchors[ids[initial], 1:]
    writes = starts | (tags[order] != 0)
    last = np.maximum.accumulate(np.where(writes, np.arange(len(ids)), 0))
    uv[order] = uv[order[last]]
    return uv.reshape(-1, 3, 2)


def decode_batch(data, *, parent_faces, parent_indices=None):
    """Decode and validate an entire edit before exposing any of its faces."""
    info = inspect_batch(data)
    r, n, f = info["removed"], info["vertices"], info["triangles"]
    _counts(parent_faces, r, n, f)
    _check(parent_faces == info["parentFaces"], "wrong parent face count")
    inherited = info["uvCoding"] == "inherited"
    correction = inherited or info["uvCoding"] == "identity"
    _check(not inherited or parent_indices is not None, "missing parent indices")
    cursor = _Cursor(_inflate(bytes(data[_HEADER.size:]), info["method"], info["rawBytes"],
                              3 if correction else _LANES))

    def indices(count, gaps=False):
        read = cursor.var if gaps else cursor.signed
        ids = np.fromiter((read() for _ in range(count)), np.int64, count=count).cumsum()
        if gaps:
            ids += np.arange(count)
        _check(np.all((ids >= 0) & (ids < parent_faces)), "invalid parent index")
        return ids.astype(np.uint32)

    def pairs(count):
        planes = np.frombuffer(cursor.take(4*count), "u1").reshape(4, count)
        return planes.T.copy().view("<u2")

    if inherited:
        remove, faces, delta = _inherited.decode(cursor, parent_faces, r, n, parent_indices)
    else:
        remove = indices(r, True)
        if not correction:
            anchors = np.column_stack((indices(n), pairs(n)))
        delta = np.column_stack([_read_axis(cursor, n) for _ in range(3)]).astype(np.int32)
        faces = _read_triangles(cursor, n, f)
    if correction:
        cursor.finish()
        anchors = _first_anchors(remove, faces, n)
        _check(anchors is not None, "noncanonical correction vertex order")
        batch = EditBatch(remove, anchors, delta, faces, remove.copy(),
                          np.broadcast_to(_IDENTITY, (f, 3, 2)).copy(),
                          np.zeros((n, 3), np.uint8), np.zeros(f, np.uint8))
        return _validated(batch, parent_faces)
    sources = indices(f)
    if info["uvCoding"] == "simplex":
        uv = _read_simplex(cursor, anchors, faces)
    else:
        uv = pairs(3*f).reshape(f, 3, 2) + anchors[faces, 1:].astype(np.uint16)
    rgb = np.frombuffer(cursor.take(3*n), "u1").reshape(3, n).T.cumsum(axis=0, dtype=np.uint8)
    rgb[:, 0] += rgb[:, 1]
    rgb[:, 2] += rgb[:, 1]
    confidence = np.frombuffer(cursor.take(f), "u1").copy()
    cursor.finish()
    return _validated(EditBatch(remove, anchors, delta, faces, sources, uv, rgb, confidence),
                      parent_faces)
