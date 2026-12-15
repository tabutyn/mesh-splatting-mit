"""Device-resident surface samples with per-view triangle visibility."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .cuda import _Scene, cupy


@lru_cache(maxsize=1)
def _module():
    return cupy().RawModule(code=Path(__file__).with_suffix(".cu").read_text(encoding="utf-8"))


def integrate_views(mesh, samples, views, pitch, progress=None):
    """Stream each photo once. Keep indexed geometry and fused colors on device."""
    cp = cupy()
    fuse = _module().get_function("fuse_color")
    scene = _Scene(mesh)
    n = len(samples.points)
    if n >= 2**31 // 3:
        raise ValueError("Too many texture samples for CUDA indexing")
    points, normals, base = (cp.asarray(arr, dtype=cp.float32, order="C")
                             for arr in (samples.points, samples.normals, samples.colors))
    accum = cp.zeros_like(base)
    weights = cp.zeros(n, dtype=cp.float32)
    count = cp.zeros(n, dtype=cp.uint32)
    accepted = cp.empty(1, dtype=cp.uint32)
    used = total = 0
    for total, view in enumerate(views, 1):
        cam = view.camera
        shape = (cam.height, cam.width)
        if (view.image.shape != (*shape, 3) or cam.width * cam.height >= 2**31 // 3
                or (view.mask is not None and view.mask.shape != shape)):
            raise ValueError(f"Invalid dimensions for camera {view.name}")
        # Rasterize even masked surfaces because they still occlude other faces.
        zbuf, pixels = scene.hits(cam)
        hits = 0
        if len(pixels):
            p = cam.intrinsics @ cam.rotation
            cfg = cp.asarray(np.r_[pitch, min(cam.fx, cam.fy), cam.center, p.ravel()], dtype=cp.float32)
            image = cp.asarray(view.image, dtype=cp.float32, order="C")
            mask = (cp.asarray(view.mask, dtype=cp.uint8, order="C")
                    if view.mask is not None else np.uint64(0))
            accepted.fill(0)
            fuse(((n + 255) // 256,), (256,), (
                np.int32(n), np.int32(cam.width), np.int32(cam.height), cfg,
                points, normals, base, zbuf, image, mask, accum, weights, count, accepted))
            hits = int(accepted.item())
            used += int(hits > 0)
        if progress:
            progress(total, hits)
    return accum.get(), weights.get(), count.get(), used, total
