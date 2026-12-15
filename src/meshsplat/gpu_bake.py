"""GPU visibility and photo fusion for UV-mapped terrain."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .cuda import cupy


@lru_cache(maxsize=1)
def _module():
    return cupy().RawModule(code=Path(__file__).with_suffix(".cu").read_text(encoding="utf-8"))


def _camera(samples, camera, pitch):
    """Cull 64x64 tiles before uploading this camera. Match the CUDA Camera struct."""
    c = camera
    center = c.center.astype(np.float32)
    p = c.intrinsics @ c.rotation
    planes = np.array([p[0], p[1], c.width * p[2] - p[0],
                       c.height * p[2] - p[1]], dtype=np.float32)
    reach = (samples.centers - center) @ planes.T + samples.half_size @ np.abs(planes.T)
    ranges = np.ascontiguousarray(samples.ranges[(reach >= 0).all(axis=1)], dtype=np.int32)
    cell = max(1, c.width // 320)
    rows, cols = (c.height + cell - 1) // cell, (c.width + cell - 1) // cell
    params = np.empty(19, dtype=np.float32)
    params[:5].view(np.int32)[:] = c.width, c.height, cell, cols, rows
    params[5:7] = pitch, min(c.fx, c.fy)
    params[7:10] = center
    params[10:] = p.ravel()
    return ranges, params, rows * cols


def integrate_views(samples, views, pitch, progress=None):
    """Stream each photo once, retaining all per-texel state on the device."""
    cp = cupy()
    project = _module().get_function("project_depth")
    fuse = _module().get_function("fuse_color")
    n = len(samples.points)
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
        tiles, params, cells = _camera(samples, cam, pitch)
        hits = 0
        if len(tiles):
            grid, block = (len(tiles),), (256,)
            ranges, cfg = cp.asarray(tiles), cp.asarray(params)
            depth = cp.full(cells, cp.inf, dtype=cp.float32)
            project(grid, block, (cfg, ranges, points, depth))
            image = cp.asarray(view.image, dtype=cp.float32, order="C")
            mask = (cp.asarray(view.mask, dtype=cp.uint8, order="C")
                    if view.mask is not None else np.uint64(0))
            accepted.fill(0)
            fuse(grid, block, (cfg, ranges, points, normals, base, depth, image, mask,
                               accum, weights, count, accepted))
            hits = int(accepted.item())
            used += int(hits > 0)
        if progress:
            progress(total, hits)
    return accum.get(), weights.get(), count.get(), used, total
