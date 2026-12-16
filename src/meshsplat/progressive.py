"""Progressive delivery of fitted opaque meshes. See docs/progressive.md for MSP1."""

from dataclasses import dataclass
from operator import index
from pathlib import Path
from struct import Struct
import zlib

import numpy as np

from .core import Mesh, Model

MAGIC = b"MSP1"
# Dimensions, block size, bits, coarse/fine counts, base size, step, background, CRC32.
_HEADER = Struct("<4s9I4dI")
_ENTRY = Struct("<II")  # block id, compressed length
_DEFAULT_LIMIT = 512 << 20
_RANGE_BYTES = 256 << 10
DEFAULT_STEP = 1 / 2048
DEFAULT_BITS = 6


@dataclass(frozen=True)
class Layout:
    base_bytes: int
    coarse_bytes: int
    total_bytes: int
    coarse_packets: int
    fine_packets: int


def _support(resolution):
    # Bilinear filtering reaches one texel past the diagonal, even inside the face.
    y, x = np.indices((resolution, resolution))
    return x + y <= resolution


def _budget(limit, requested):
    if requested is None:
        return limit
    try:
        return min(limit, index(requested))
    except TypeError as exc:
        raise ValueError("Expected an integer byte budget") from exc


def _quantize(values, step):
    with np.errstate(over="ignore"):
        q = np.rint(np.asarray(values, dtype=np.float64) / step)
    if not np.isfinite(q).all() or np.any(np.abs(q) > 32767):
        raise ValueError("Appearance exceeds the signed quantizer range. Increase step")
    return q.astype("<i2")


def _split(values, step, bits):
    q = _quantize(values, step).astype(np.int32)
    scale = 1 << bits
    coarse = (q + scale // 2) // scale
    return coarse.astype("<i2"), (q - scale * coarse).astype(np.int16)


def _planes(a):
    return np.ascontiguousarray(a).view(np.uint8).reshape(-1, a.itemsize).T.tobytes()


def _array(data, dtype, shape):
    planes = np.frombuffer(data, np.uint8).reshape(np.dtype(dtype).itemsize, -1)
    return planes.T.copy().view(dtype).reshape(shape)


def _base(mesh, coefficients):
    vertices = zlib.compress(_planes(mesh.vertices.astype("<f8", copy=False)))
    faces = mesh.faces.astype("<u4").ravel()
    # Preserve face order and winding. Delta prediction can lose on shuffled indices.
    delta = np.diff(faces, prepend=np.uint32(0)).astype("<u4", copy=False)
    indices = min(b"\x00" + zlib.compress(_planes(faces)),
                  b"\x01" + zlib.compress(_planes(delta)), key=len)
    colors = zlib.compress(_planes(coefficients))
    return _ENTRY.pack(len(vertices), len(indices)) + vertices + indices + colors


def _inflate(data, expected):
    stream = zlib.decompressobj()
    try:
        raw = stream.decompress(data, expected + 1)
    except zlib.error as exc:
        raise ValueError("Invalid MSP1 compressed data") from exc
    if len(raw) != expected or not stream.eof or stream.unused_data:
        raise ValueError("Invalid MSP1 decompressed length or trailing bytes")
    return raw


def _decode_base(data, n, m, terms, step, background):
    a, b = _ENTRY.unpack_from(data)
    if a == 0 or b < 2 or 8 + a + b >= len(data):
        raise ValueError("Invalid MSP1 base sections")
    vertices = _array(_inflate(data[8:8+a], n * 24), "<f8", (n, 3))
    mode = data[8+a]
    indices = _array(_inflate(data[9+a:8+a+b], m * 12), "<u4", (m, 3))
    if mode == 1:
        np.cumsum(indices, dtype=np.uint32, out=indices.ravel())
    elif mode != 0:
        raise ValueError("Unknown MSP1 index predictor")
    rgb = _array(_inflate(data[8+a+b:], n * terms * 6), "<i2", (n, terms, 3))
    return Model(Mesh(vertices, indices), rgb.astype(float) * step, np.empty((m, 0, 0, 3)),
                 background)


def _pack_fine(fine, bits):
    # Zigzag maps signed corrections to unsigned codes, keeping empty texels zero.
    codes = np.where(fine < 0, -2 * fine - 1, 2 * fine).ravel()
    planes = (codes[None, :] >> np.arange(bits, dtype=np.uint8)[:, None]) & 1
    return np.packbits(planes, axis=1).tobytes()


def _unpack_fine(data, count, bits):
    size = (count + 7) // 8
    planes = np.frombuffer(_inflate(data, bits * size), np.uint8).reshape(bits, size)
    codes = np.unpackbits(planes, axis=1)
    if codes[:, count:].any():
        raise ValueError("Invalid MSP1 refinement padding")
    u = np.packbits(codes[:, :count], axis=0, bitorder="little")[0].astype(np.int16)
    return (u >> 1) ^ -(u & 1)


def _view_gains(model, coefficients, step, views, block, groups, bits):
    """Measure reduction in clipped RGB squared error at masked training hits."""
    from .raster import rasterize
    from .render import _basis, _texels

    gains = np.zeros((2, groups))
    hits = 0
    resolution = model.residual.shape[1]
    for view in views:
        shape = (view.camera.height, view.camera.width)
        if view.image.shape != (*shape, 3) or (view.mask is not None and (
                view.mask.shape != shape or view.mask.dtype != bool)):
            raise ValueError("Invalid training image or mask")
        pixel, face, bary = rasterize(model.mesh, view.camera)
        if view.mask is not None:
            valid = view.mask.ravel()[pixel]
            pixel, face, bary = pixel[valid], face[valid], bary[valid]
        if not len(pixel):
            continue
        hits += len(pixel)
        basis = _basis(model.mesh, view.camera, coefficients.shape[1])
        colors = np.einsum("ij,ijk->ik", basis, coefficients) * step
        rgb = np.einsum("ij,ijk->ik", bary, colors[model.mesh.faces[face]])
        ids, weights = _texels(face, bary, resolution)
        samples = model.residual.reshape(-1, 3)[ids]
        samples[weights == 0] = 0
        coarse, fine = _split(samples, step, bits)
        target = view.image.reshape(-1, 3)[pixel]
        error = np.square(rgb.clip(0, 1) - target).sum(axis=1)
        for layer, values, scale in ((0, coarse, 1 << bits), (1, fine, 1)):
            rgb += np.einsum("ij,ijk->ik", weights, values) * (step * scale)
            after = np.square(rgb.clip(0, 1) - target).sum(axis=1)
            gains[layer] += np.bincount(face // block, error - after, minlength=groups)
            error = after
    if not hits or not np.isfinite(gains).all():
        raise ValueError("Expected finite training pixels on the mesh for packet ordering")
    return gains


def pack(model: Model, path: Path, *, step=DEFAULT_STEP, block=16, views=None,
         order="gain", bits=DEFAULT_BITS) -> Layout:
    """Write the renderable base followed by coarse texture and refinement packets.

    Pass training views only. Without views the priority uses texel error instead.
    The 'index' baseline changes only scheduling, never the decoded model.
    """
    n, m = len(model.mesh.vertices), len(model.mesh.faces)
    terms, r = model.coefficients.shape[1], model.residual.shape[1]
    if not 0 < step <= 1 or not isinstance(block, int) or not 1 <= block <= 65536:
        raise ValueError("Expected 0 < step <= 1 and 1 to 65536 faces per block")
    if not isinstance(bits, int) or not 1 <= bits <= 8:
        raise ValueError("Expected 1 to 8 refinement bits")
    if max(m, n) > 0xffffffff or r > 64 or block * r * r > (1 << 20):
        raise ValueError("MSP1 dimensions or block size exceed format limits")
    if order not in ("gain", "index") or (order == "index" and views is not None):
        raise ValueError("Expected gain ordering or index ordering without views")
    coeff = _quantize(model.coefficients, step)
    base = _base(model.mesh, coeff)
    support = _support(r)
    gains = None
    if views is not None and r:
        gains = _view_gains(model, coeff, step, views, block, (m + block - 1) // block, bits)
    layers = ([], [])
    for start in range(0, m if r else 0, block):
        group = start // block
        values = model.residual[start:start+block, support]
        coarse, fine = _split(values, step, bits)
        if order == "index":
            local = (0, 0)
        elif gains is not None:
            local = gains[:, group]
        else:
            error = np.square(values.astype(float)).sum()
            mid = values - coarse.astype(float) * ((1 << bits) * step)
            mid_error = np.square(mid).sum()
            local = (error - mid_error, mid_error - np.square(mid - fine * step).sum())
        for layer, q in enumerate((coarse, fine)):
            if not q.any():
                continue
            data = zlib.compress(_pack_fine(q, bits) if layer else _planes(q))
            score = -local[layer] / len(data)
            layers[layer].append((score, group, data))
    first, second = [sorted(items) for items in layers]
    packets = first + second
    directory = b"".join(_ENTRY.pack(group, len(data)) for _, group, data in packets)
    header = _HEADER.pack(MAGIC, n, m, terms, r, block, bits, len(first), len(second), len(base),
                          step, *model.background, 0)[:-4]
    crc = zlib.crc32(base, zlib.crc32(directory, zlib.crc32(header)))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as out:
        out.write(header + crc.to_bytes(4, "little"))
        out.write(directory)
        out.write(base)
        base_bytes = out.tell()
        for _, _, data in packets:
            out.write(data)
    coarse_bytes = base_bytes + sum(len(data) for _, _, data in first)
    total = coarse_bytes + sum(len(data) for _, _, data in second)
    return Layout(base_bytes, coarse_bytes, total, len(first), len(second))


class Reader:
    """Stateful range decoder. Advance mutates the same Model and never rereads a packet.

    read(offset, length) must return exactly that range. Supply the complete object
    size even when only a prefix is available. max_bytes caps all subsequent reads.
    The memory ceiling is for the final dense arrays, excluding transient
    decompression and rendering buffers.
    """

    def __init__(self, read, size, *, max_bytes=None, max_decoded_bytes=_DEFAULT_LIMIT):
        self._read = read
        self.bytes_read = 0
        self._limit = _budget(index(size), max_bytes)
        if self._limit < _HEADER.size:
            raise ValueError("Insufficient bytes for MSP1 header")
        header = self._take(_HEADER.size)
        magic, n, m, terms, r, block, bits, nc, nf, nb, step, *tail = _HEADER.unpack(header)
        if (magic != MAGIC or not n or not m or terms not in (1, 4) or r == 1 or r > 64
                or not 1 <= bits <= 8
                or not 0 < step <= 1 or not 1 <= block <= 65536 or block * r * r > 1 << 20):
            raise ValueError("Invalid MSP1 header")
        groups = (m + block - 1) // block if r else 0
        memory = 24 * (n * (1 + terms) + m * (1 + r * r) + 1)
        if memory > index(max_decoded_bytes):
            raise ValueError("MSP1 model exceeds decoded memory limit")
        count = nc + nf
        base_bytes = _HEADER.size + count * _ENTRY.size + nb
        if (max(nc, nf) > groups or not 8 <= nb <= memory + 1024 or base_bytes > size):
            raise ValueError("Invalid MSP1 base size or packet count")
        if base_bytes > self._limit:
            raise ValueError(f"Need at least {base_bytes} bytes for the MSP1 base")
        body = self._take(base_bytes - _HEADER.size)
        directory = body[:-nb]
        base = memoryview(body)[-nb:]
        if zlib.crc32(base, zlib.crc32(directory, zlib.crc32(header[:-4]))) != tail[-1]:
            raise ValueError("MSP1 base checksum mismatch")
        self._support = _support(r)
        self._samples = int(self._support.sum()) * 3
        self._directory = directory
        self._packet = 0
        self._step, self._r, self._block = step, r, block
        self._bits = bits
        total = coarse = base_bytes
        seen = set()
        for i, (group, length) in enumerate(_ENTRY.iter_unpack(directory)):
            if i == nc:
                seen.clear()
            samples = min(block, m - group * block) * self._samples
            if group >= groups or group in seen or not 0 < length <= 3 * samples + 64:
                raise ValueError("Invalid or duplicate MSP1 packet")
            seen.add(group)
            total += length
            if i < nc:
                coarse = total
        if total != size:
            raise ValueError("Incorrect MSP1 object length")
        self.layout = Layout(base_bytes, coarse, total, nc, nf)
        self.model = _decode_base(base, n, m, terms, step, tail[:3])

    def _take(self, length):
        data = self._read(self.bytes_read, length) if length else b""
        if len(data) != length:
            raise ValueError("Short MSP1 range read")
        self.bytes_read += length
        return data

    def advance(self, max_bytes=None):
        """Apply complete packets through an absolute byte budget, or all remaining."""
        budget = _budget(self._limit, max_bytes)
        if budget < self.bytes_read:
            raise ValueError("Cannot rewind an MSP1 reader")
        # One transport request per bounded run of complete packets. A single
        # large packet can exceed the coalescing threshold but never the budget.
        while self.bytes_read < budget:
            size = 0
            entries = []
            offset = self._packet * _ENTRY.size
            while offset < len(self._directory):
                group, length = _ENTRY.unpack_from(self._directory, offset)
                if self.bytes_read + size + length > budget or (size and size + length > _RANGE_BYTES):
                    break
                entries.append((group, length))
                size += length
                offset += _ENTRY.size
            if not entries:
                break
            data = memoryview(self._read(self.bytes_read, size))
            if len(data) != size:
                raise ValueError("Short MSP1 packet range")
            offset = 0
            for group, length in entries:
                self._apply(group, data[offset:offset+length])
                offset += length
                self._packet += 1
                self.bytes_read += length
        return self.model

    def _apply(self, group, data):
        start = group * self._block
        m = len(self.model.mesh.faces)
        count = min(self._block, m - start)
        samples = count * self._samples
        coarse = self._packet < self.layout.coarse_packets
        if coarse:
            q = _array(_inflate(data, samples * 2), "<i2", (samples,))
            bound = 32768 >> self._bits
            if np.any((q < -bound) | (q > bound)):
                raise ValueError("Invalid MSP1 coarse values")
        else:
            q = _unpack_fine(data, samples, self._bits)
        if not self.model.residual.size:
            self.model.residual = np.zeros((m, self._r, self._r, 3))
        target = self.model.residual[start:start+count]
        scale = (1 << self._bits) if coarse else 1
        target[:, self._support] += q.reshape(count, -1, 3) * (self._step * scale)


def load(path, *, max_bytes=None, max_decoded_bytes=_DEFAULT_LIMIT):
    """Read an MSP1 object from disk without reading ahead into the next packet."""
    with Path(path).open("rb", buffering=0) as stream:
        size = stream.seek(0, 2)

        def read(offset, length):
            stream.seek(offset)
            return stream.read(length)

        reader = Reader(read, size, max_bytes=max_bytes, max_decoded_bytes=max_decoded_bytes)
        return reader.advance()
