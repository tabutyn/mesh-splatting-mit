"""MVH1 collapse forests over an authenticated indexed child mesh.

One small fan ordinal per child vertex points to a neighbor in its cluster.
Roots retain their exact original 16-bit coordinates. Scanning surviving
faces in order reconstructs the parent's complete indexed geometry.
"""

import gzip
import hashlib
from pathlib import Path
import re
import struct
import zlib

import numpy as np

from . import _entropy as entropy
from ._entropy import njit
from .lod import _gunzip


_HEADER = struct.Struct("<4s5I32s")
_FAN = struct.Struct("<4sBHI")


@njit(cache=True)
def _routes(faces, roots):
    n = len(roots)
    head = np.full(n, -1, np.int32)
    links = np.empty(faces.size, np.int32)
    for i in range(faces.size-1, -1, -1):
        v = faces[i//3, i%3]
        links[i], head[v] = head[v], i
    queue = np.empty(n, np.int32)
    distance = np.full(n, -1, np.int32)
    end = 0
    for v in range(n):
        if roots[v] == v:
            distance[v], queue[end] = 0, v
            end += 1
    # A contraction joins two connected sets along an original edge. A
    # breadth-first traversal supplies a rank within each connected cluster.
    start = 0
    while start < end:
        v = queue[start]
        start += 1
        i = head[v]
        while i >= 0:
            for j in (1, 2):
                u = faces[i//3, (i+j)%3]
                if roots[v] == roots[u] and distance[u] < 0:
                    queue[end], distance[u] = u, distance[v]+1
                    end += 1
            i = links[i]
    if end != n:
        raise ValueError("Disconnected ancestry")
    codes = np.zeros(n, np.uint32)
    for v in range(n):
        if not distance[v]:
            continue
        i, ordinal = head[v], 1
        # Every arc strictly decreases (distance, ID), even on a plateau.
        # Prefer a consistent winding around interior fans, where the same
        # neighbor is usually reachable from both incident faces. Cap the
        # preference so that a large irregular fan can keep a short code.
        best = 1 << 40
        while i >= 0:
            for j in (1, 2):
                u = faces[i//3, (i+j)%3]
                if roots[u] != roots[v] or distance[u] > distance[v]:
                    continue
                if distance[u] == distance[v] and u >= v:
                    continue
                cost = ordinal + j-1 + (128 if j == 2 else 0)
                if cost < best:
                    codes[v], best = ordinal+j-1, cost
            ordinal += 2
            i = links[i]
    return codes


@njit(cache=True)
def _restore(faces, codes):
    n = len(codes)
    parent = np.full(n, -1, np.int32)
    for v in range(n):
        if codes[v] == 0:
            parent[v] = v
    for i in range(len(faces)):
        for j in range(3):
            v = faces[i, j]
            d = codes[v]
            if not d:
                continue
            if d <= 2:
                parent[v] = faces[i, (j+int(d))%3]
                codes[v] = 0
            else:
                codes[v] = d-2
    # Negative marks detect cycles before following an untrusted pointer.
    # Compress paths to keep reconstruction linear even for a long chain.
    for v in range(n):
        u, length = v, 0
        while parent[u] != u:
            p = parent[u]
            if p < 0:
                raise ValueError("Invalid ancestry ordinal or cycle")
            codes[length] = u
            length += 1
            parent[u] = -2
            u = p
        for j in range(length):
            parent[codes[j]] = u
    return parent


def _validate(q, faces):
    if (q.dtype != np.dtype("<u2") or faces.dtype != np.dtype("<u4")
            or q.ndim != 2 or q.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3
            or min(len(q), len(faces)) < 1 or q.nbytes+faces.nbytes > 512 << 20
            or faces.max() >= len(q)):
        raise ValueError("Invalid indexed child geometry")


def parent_mesh(q, faces, roots):
    """Return the original parent samples, renumbered triangles and source IDs."""
    retained = roots == np.arange(len(q), dtype=np.int32)
    dense = np.cumsum(retained, dtype=np.int32) - 1
    ids = dense[roots]
    keep = np.empty(len(faces), bool)
    for start in range(0, len(faces), 65536):
        a, b, c = ids[faces[start:start+65536]].T
        keep[start:start+65536] = (a != b) & (b != c) & (a != c)
    source = np.flatnonzero(keep).astype(np.int32)
    return q[retained], ids[faces[source]].astype("<u4"), source


def _digest(q, faces):
    h = hashlib.sha256(q.tobytes())
    h.update(faces.tobytes())
    return h.digest()


def _pack_fan(raw):
    """Compare complete costs, including model and framing on small meshes."""
    best = gzip.compress(raw, compresslevel=9, mtime=0)
    values = np.frombuffer(raw, np.uint8).astype(np.int32)
    crc = zlib.crc32(raw)
    for mask in (0, 15):
        tokens = values.copy()
        if mask:
            tokens[1:] += np.minimum(values[:-1], mask) << 8
        hist = np.bincount(tokens, minlength=(mask+1)*256).reshape(-1, 256)
        freq = entropy.model(hist)
        model = entropy.tables(freq)
        data = entropy.encode_symbols(tokens, freq.ravel(), entropy.starts(freq))
        if _FAN.size+len(model)+len(data) < len(best):
            best = _FAN.pack(b"FAN1", mask, len(model), crc)+model+data.tobytes()
    return best


@njit(cache=True)
def _read_fan(dest, data, tables, state, mask):
    ctx = 0
    for i in range(len(dest)):
        value = entropy.symbol(data, tables, state, ctx)
        dest[i] = value
        ctx = min(value, mask)


def _unpack_fan(data, size):
    if not data.startswith(b"FAN1"):
        return _gunzip(data, size)
    if len(data) < _FAN.size:
        raise ValueError("Invalid fan header")
    _, mask, length, crc = _FAN.unpack_from(data)
    first = _FAN.size+length
    if mask not in (0, 15) or first+4 > len(data):
        raise ValueError("Invalid fan payload")
    tables = entropy.read_tables(data[_FAN.size:first], mask+1)
    encoded = np.frombuffer(data, np.uint8, offset=first)
    state = entropy.begin(encoded)
    raw = np.empty(size, np.uint8)
    _read_fan(raw, encoded, tables, state, mask)
    entropy.finish(state, encoded, b"", 0)
    if zlib.crc32(raw) != crc:
        raise ValueError("Invalid fan checksum")
    return raw.tobytes()


def encode_links(q, faces, roots):
    """Serialize a connected, idempotent map to original vertex representatives."""
    _validate(q, faces)
    roots = np.asarray(roots)
    if (roots.shape != (len(q),) or roots.dtype.kind not in "iu" or roots.min() < 0
            or roots.max() >= len(q) or not np.array_equal(roots[roots], roots)):
        raise ValueError("Invalid ancestry representatives")
    parent, coarse, _ = parent_mesh(q, faces, roots)
    if not len(coarse):
        raise ValueError("Empty parent")
    codes = _routes(faces, roots)
    raw = np.minimum(codes, 255).astype(np.uint8).tobytes()
    raw += codes[codes >= 255].astype("<u4").tobytes()
    return (_HEADER.pack(b"MVH1", len(q), len(faces), len(parent), len(coarse), len(raw),
                         _digest(parent, coarse)) + _pack_fan(raw))


def _ordinals(data, vertices, triangles):
    if len(data) < _HEADER.size:
        raise ValueError("Missing ancestry header")
    magic, n, f, p, t, size, checksum = _HEADER.unpack_from(data)
    if (magic != b"MVH1" or (n, f) != (vertices, triangles) or not 1 <= p <= n
            or not 1 <= t <= f or not n <= size <= 5*n):
        raise ValueError("Invalid ancestry counts")
    raw = _unpack_fan(data[_HEADER.size:], size)
    codes = np.frombuffer(raw, np.uint8, n).astype(np.uint32)
    overflow = codes == 255
    if size != n + 4*int(overflow.sum()):
        raise ValueError("Invalid ancestry escapes")
    full = np.frombuffer(raw, "<u4", offset=n)
    if np.any(full < 255) or np.any(full > 2*f):
        raise ValueError("Invalid ancestry escape value")
    codes[overflow] = full
    if int(np.count_nonzero(codes == 0)) != p:
        raise ValueError("Incorrect ancestry root count")
    return codes, p, t, checksum


def decode_links(data, q, faces):
    """Validate the hierarchy and restore a representative for each child."""
    _validate(q, faces)
    codes, p, t, checksum = _ordinals(data, len(q), len(faces))
    roots = _restore(faces, codes)
    parent, coarse, _ = parent_mesh(q, faces, roots)
    if len(parent) != p or len(coarse) != t or _digest(parent, coarse) != checksum:
        raise ValueError("Incorrect reconstructed parent")
    return roots


def _sibling(directory, name):
    # A dependent base can only import two named, local siblings. No parent
    # chains, absolute paths, alternate data streams or directory traversal.
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,199}", name):
        raise ValueError("Invalid hierarchy filename")
    path = directory / name
    if not path.is_file() or path.is_symlink() or path.resolve().parent != directory.resolve():
        raise ValueError("Missing local hierarchy file")
    return path


def vertex_basis(header, parent, links, limit):
    """Authenticate the independent overview before reading child position bits."""
    from .lod import _read_encoded
    h, q, faces, _, digest = _read_encoded(parent, max_geometry_bytes=limit, _standalone=True)
    n, f = header["vertices"], header["triangles"]
    if h["min"] != header["min"] or h["extent"] != header["extent"]:
        raise ValueError("Parent and child quantization grids differ")
    if links.stat().st_size > 6*n+65536:
        raise ValueError("Excessive ancestry file")
    data = links.read_bytes()
    codes, p, t, checksum = _ordinals(data, n, f)
    if (p, t) != (len(q), len(faces)) or checksum != _digest(q, faces):
        raise ValueError("Ancestry does not match parent")
    spec = dict(parent=parent.name, parentSha256=digest, links=links.name,
                linksSha256=hashlib.sha256(data).hexdigest())
    return spec, (codes == 0, q), data


def load_basis(source, header, limit):
    directory = Path(source).parent
    info = header["inheritance"]
    if not isinstance(info, dict):
        raise ValueError("Invalid inheritance descriptor")
    parent = _sibling(directory, info.get("parent"))
    links = _sibling(directory, info.get("links"))
    spec, basis, data = vertex_basis(header, parent, links, limit)
    if spec != info:
        raise ValueError("Unverified parent or ancestry")
    return basis, data
