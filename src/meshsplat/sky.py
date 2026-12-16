"""Directional visibility for de-lighting a textured, indexed surface.

Positions are in a right-handed, Y-up frame. Rays are traced against both
sides of the surface, including overhangs and disconnected components.
NumPy provides a small-scene reference. CUDA and the optional CPU
accelerator share a bounded-memory BVH.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


def _geometry(vertices, faces):
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces)
    if (v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all()
            or f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in "iu"
            or np.min(f) < 0 or np.max(f) >= len(v)
            or max(len(v), len(f)) > (1 << 28)):
        raise ValueError("Expected finite vertices and indexed triangles")
    return v, np.ascontiguousarray(f, dtype=np.int32)


def _unit(a, fallback):
    length = np.linalg.norm(a, axis=-1, keepdims=True)
    out = np.divide(a, np.maximum(length, 1e-30))
    return np.where(length > 1e-20, out, fallback)


def vertex_frames(vertices, faces, *, smoothing=2, flip=False):
    """Return smooth outward normals and a local length scale at every vertex.

    Angle weighting limits the influence of thin triangles. Bilateral
    smoothing damps quantization noise without blending opposite faces.
    The input winding determines which side is outward.
    """
    v, f = _geometry(vertices, faces)
    if type(smoothing) is not int or not 0 <= smoothing <= 32:
        raise ValueError("Expected 0 to 32 smoothing passes")
    size = len(v)
    accum = np.zeros((size, 3))
    scale = np.zeros(size)
    counts = np.zeros(size)
    # Avoid materializing a full array of three float64 points per triangle.
    for begin in range(0, len(f), 262144):
        ix = f[begin:begin+262144]
        p = v[ix]
        edges = [p[:, (i+1) % 3] - p[:, i] for i in range(3)]
        cross = np.cross(edges[0], -edges[2])
        area = np.linalg.norm(cross, axis=1)
        normal = cross / np.maximum(area[:, None], 1e-30)
        for i in range(3):
            u, w = edges[i], -edges[i-1]
            angles = np.arctan2(area, np.einsum("ij,ij->i", u, w))
            weights = np.where(area > 0, angles, 0)
            np.add.at(accum, ix[:, i], normal * weights[:, None])
            np.add.at(scale, ix[:, i], np.linalg.norm(u, axis=1))
            np.add.at(counts, ix[:, i], 1)
    normals = _unit(accum, [0., 1., 0.])
    for _ in range(smoothing):
        accum.fill(0)
        for begin in range(0, len(f), 262144):
            ix = f[begin:begin+262144]
            for i in range(3):
                a, b = ix[:, i-1], ix[:, i]
                na, nb = normals[a], normals[b]
                weight = np.maximum(np.einsum("ij,ij->i", na, nb), 0) ** 2
                np.add.at(accum, a, nb * weight[:, None])
                np.add.at(accum, b, na * weight[:, None])
        normals = _unit(normals + _unit(accum, normals), normals)
    lengths = scale / np.maximum(counts, 1)
    return ((-normals if flip else normals).astype(np.float32), lengths.astype(np.float32))


def hemisphere(samples):
    """Equal-area Fibonacci samples, using the upper hemisphere only."""
    if type(samples) is not int or not 1 <= samples <= 4096:
        raise ValueError("Expected 1 to 4096 sky directions")
    i = np.arange(samples, dtype=np.float64)
    y = (i + .5) / samples
    a = i * (np.pi * (3 - np.sqrt(5)))
    r = np.sqrt(1 - y*y)
    return np.column_stack((r*np.cos(a), y, r*np.sin(a))).astype(np.float32)


def _morton(xyz, lo, scale):
    # Ten bits per axis. Isotropic quantization keeps neighbors close along
    # long, narrow corridors. Stable sorting preserves ties on small patches.
    q = np.clip((xyz - lo) * (1023 / scale), 0, 1023).astype(np.uint32)
    def spread(i):
        i = (i | i << 16) & 0x030000ff
        i = (i | i << 8) & 0x0300f00f
        i = (i | i << 4) & 0x030c30c3
        return (i | i << 2) & 0x09249249
    return spread(q[:, 0]) | spread(q[:, 1]) << 1 | spread(q[:, 2]) << 2


def _bvh(v, f):
    lo = v.min(axis=0)
    scale = float((v.max(axis=0) - lo).max()) or 1.
    centers = (v[f[:, 0]] + v[f[:, 1]] + v[f[:, 2]]) / 3
    faces = f[np.argsort(_morton(centers, lo, scale), kind="stable")]
    order = np.argsort(_morton(v, lo, scale), kind="stable").astype(np.int32)
    # Heap indexing, four triangles per leaf. Empty leaves have an inverted box.
    start = 1 << ((len(f)+3)//4 - 1).bit_length()
    bounds = np.empty((2*start, 2, 3), dtype=np.float32)
    bounds[:, 0] = np.inf
    bounds[:, 1] = -np.inf
    for i in range(0, len(faces), 262144):
        sub = v[faces[i:i+262144]]
        pad = -len(sub) % 4
        if pad:
            sub = np.concatenate((sub, np.repeat(sub[-1:], pad, axis=0)))
        rows = sub.reshape(-1, 12, 3)
        dst = bounds[start+i//4:start+i//4+len(rows)]
        dst[:, 0] = rows.min(axis=1)
        dst[:, 1] = rows.max(axis=1)
    n = start
    while n > 1:
        left, right = bounds[n:2*n:2], bounds[n+1:2*n:2]
        bounds[n//2:n, 0] = np.minimum(left[:, 0], right[:, 0])
        bounds[n//2:n, 1] = np.maximum(left[:, 1], right[:, 1])
        n //= 2
    return faces, order, bounds


@lru_cache(maxsize=1)
def _module():
    from .cuda import cupy
    return cupy().RawModule(code=Path(__file__).with_suffix(".cu").read_text(encoding="utf-8"))


def _device_rays(v, f, origin, dirs):
    from .cuda import cupy
    cp = cupy()
    trace = _module().get_function("visible")
    faces, order, bounds = _bvh(v, f)
    params = [cp.asarray(a, order="C") for a in (v, faces, order, bounds, origin, dirs)]
    cols = (len(dirs)+7)//8
    result = cp.empty((len(v), cols), dtype=cp.uint8)
    # Short launches make the desktop GPU available between visibility batches.
    for col in range(cols):
        for i in range(0, len(v), 131072):
            count = min(131072, len(v)-i)
            trace(((count+127)//128,), (128,), (
                np.int32(i), np.int32(count), np.int32(col), np.int32(len(dirs)),
                np.int32(len(f)), np.int32(len(bounds)//2), *params, result))
    return result.get()


def _host_rays(v, f, origin, dirs):
    # Independent reference implementation. Work in double precision and
    # bound the temporary ray/triangle product for small CPU-only jobs.
    out = np.zeros((len(v), (len(dirs)+7)//8), dtype=np.uint8)
    v = v.astype(float)
    for k, direction in enumerate(dirs.astype(float)):
        visible = np.ones(len(v), dtype=bool)
        for i in range(0, len(f), 512):
            faces = f[i:i+512]
            p, q, r = (v[faces[:, j]] for j in range(3))
            e, h = q-p, r-p
            u = np.cross(direction, h)
            det = np.einsum("ij,ij->i", e, u)
            ok = np.abs(det) > 1e-8*np.linalg.norm(e, axis=1)*np.linalg.norm(h, axis=1)
            inv = np.divide(1., det, out=np.zeros_like(det), where=ok)
            for j in range(0, len(v), 128):
                ids = np.arange(j, min(j+128, len(v)))
                ids = ids[visible[ids]]
                if not len(ids):
                    continue
                s = origin[ids, None] - p
                x = np.einsum("ijk,jk->ij", s, u) * inv
                tvec = np.cross(s, e)
                y = np.einsum("ijk,k->ij", tvec, direction) * inv
                t = np.einsum("ijk,jk->ij", tvec, h) * inv
                # Indexed charts can contain distinct vertex IDs at the
                # same physical corner. Exclude every incident triangle,
                # including duplicate positions after quantization.
                incident = np.zeros_like(x, dtype=bool)
                for corner in (p, q, r):
                    incident |= (v[ids, None] == corner).all(axis=2)
                hit = ok & ~incident & (x >= 0) & (y >= 0) & (x+y <= 1) & (t > 0)
                visible[ids[hit.any(axis=1)]] = False
        out[:, k//8] |= visible.astype(np.uint8) << (k % 8)
    return out


def _cpu_rays(v, f, origin, dirs):
    # Tiny fixtures take less time without importing a JIT compiler. The
    # dependency-free reference also remains available on unsupported CPUs.
    if len(v)*len(f)*len(dirs) > 2_000_000:
        try:
            from ._sky_cpu import visibility
        except ModuleNotFoundError as exc:
            if exc.name != "numba":
                raise
        else:
            faces, order, bounds = _bvh(v, f)
            return visibility(v, faces, order, bounds, origin, dirs)
    return _host_rays(v, f, origin, dirs)


def trace_visibility(vertices, faces, normals, lengths, directions, *, backend="cpu",
                     offset=.015):
    """One little-endian bit per direction and vertex, 1 if sky is visible."""
    v, f = _geometry(vertices, faces)
    n, lengths, dirs = map(lambda x: np.asarray(x, dtype=np.float64),
                           (normals, lengths, directions))
    if (n.shape != v.shape or lengths.shape != (len(v),) or not np.isfinite(n).all()
            or not np.isfinite(lengths).all() or np.min(lengths) < 0
            or dirs.ndim != 2 or dirs.shape[1] != 3 or not 1 <= len(dirs) <= 4096
            or not np.isfinite(dirs).all() or not np.isfinite(offset) or not 0 <= offset <= 1
            or not np.allclose(np.linalg.norm(dirs, axis=1), 1, atol=1e-5)
            or not np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5)):
        raise ValueError("Invalid normals, ray offset, lengths or unit directions")
    # Normalize before converting to float32, so large georeferenced offsets do
    # not lose sub-centimeter detail during a visibility test.
    lo = v.min(axis=0)
    extent = v.max(axis=0)-lo
    scale = float(extent.max()) or 1.
    if not np.isfinite(scale):
        raise ValueError("Unrepresentable input coordinates")
    v = (v-lo-extent*.5)/scale
    origin = v + n * (lengths * (offset/scale))[:, None]
    if backend not in ("cpu", "cuda"):
        raise ValueError("Expected cpu or cuda")
    run = _device_rays if backend == "cuda" else _cpu_rays
    return run(v.astype(np.float32), f, origin.astype(np.float32), dirs.astype(np.float32))


@dataclass
class SkyField:
    normals: np.ndarray
    sky: np.ndarray
    unoccluded: np.ndarray
    dirs: np.ndarray
    visibility: np.ndarray


def sky_field(vertices, faces, *, samples=64, backend="cpu", smoothing=2, flip=False,
              offset=.015):
    """Cosine-weighted sky irradiance relative to an unobstructed horizontal plane."""
    dirs = hemisphere(samples)
    normals, lengths = vertex_frames(vertices, faces, smoothing=smoothing, flip=flip)
    visibility = trace_visibility(vertices, faces, normals, lengths, dirs,
                                  backend=backend, offset=offset)
    sky = np.empty(len(normals), np.float32)
    full = np.empty_like(sky)
    step = max(128, 4_194_304 // samples)
    for i in range(0, len(normals), step):
        ids = slice(i, i+step)
        cosine = np.maximum(normals[ids] @ dirs.T, 0)
        vis = np.unpackbits(visibility[ids], axis=1, count=samples, bitorder="little")
        full[ids] = cosine.sum(axis=1) * (2/samples)
        sky[ids] = (cosine*vis).sum(axis=1) * (2/samples)
    return SkyField(normals, sky.clip(0, 1), full.clip(0, 1), dirs, visibility)
