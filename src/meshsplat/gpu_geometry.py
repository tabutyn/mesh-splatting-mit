"""CUDA soft splat loss for geometry optimization, using double-precision edge math."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .cuda import cupy


@lru_cache(maxsize=1)
def _module():
    return cupy().RawModule(code=Path(__file__).with_suffix(".cu").read_text(encoding="utf-8"))


def _run(kernel, count, *args):
    _module().get_function(kernel)(((count + 127) // 128,), (128,), args)


def splat_loss(mesh, camera, colors, target, background, radius, mask=None):
    """Compute the masked RGB loss and joint vertex gradients in one camera."""
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("A positive splat radius is required")
    shape = (camera.height, camera.width)
    if (np.shape(colors) != mesh.vertices.shape or np.shape(target) != (*shape, 3)
            or np.shape(background) != (3,) or (mask is not None and np.shape(mask) != shape)):
        raise ValueError("Unexpected CUDA color, target, background or mask dimensions")
    cp = cupy()
    n = len(mesh.faces)
    pixels = camera.width * camera.height
    if pixels >= 2**31 // 3 or n >= 2**31 // 32:
        raise ValueError("CUDA soft raster exceeds 32-bit indexing capacity")

    def doubles(array):
        return cp.asarray(array, dtype=cp.float64, order="C")

    n32, w, h = map(np.int32, (n, camera.width, camera.height))
    radius = np.float64(radius)
    faces = cp.asarray(mesh.faces, dtype=cp.int32, order="C")
    projected = doubles(camera.project(mesh.vertices))
    valid = cp.asarray(mask, dtype=cp.uint8, order="C") if mask is not None else np.uint64(0)
    equations = cp.empty((n, 12), dtype=cp.float64)
    boxes = cp.empty((n, 4), dtype=cp.int32)
    _run("setup_edges", n, n32, faces, projected, radius, w, h, equations, boxes)

    counts = cp.zeros(pixels, dtype=cp.int32)
    params = (n32, equations, boxes, w, radius, valid, counts)
    null = np.uint64(0)
    _run("list_fragments", n * 32, *params, null, null, null)
    offsets = cp.empty(pixels + 1, dtype=cp.int64)
    offsets[0] = 0
    cp.cumsum(counts, dtype=cp.int64, out=offsets[1:])
    total = int(offsets[-1].item())
    if total >= 2**31:
        raise ValueError("Too many soft fragments. Reduce the image resolution or partition the scene")
    ids = cp.empty(total, dtype=cp.int32)
    depth = cp.empty(total, dtype=cp.float64)
    if total:
        counts.fill(0)
        _run("list_fragments", n * 32, *params, offsets, ids, depth)
    losses = cp.empty(pixels, dtype=cp.float64)
    gradient = cp.zeros_like(projected)
    _run("backward_pixels", pixels, np.int32(pixels), w, radius, faces, equations,
         offsets, ids, depth, doubles(colors), doubles(target), doubles(background),
         valid, losses, gradient)
    return float(losses.sum().item()), gradient.get() @ (camera.intrinsics @ camera.rotation)
