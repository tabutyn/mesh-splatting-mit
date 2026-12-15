"""Calibrated plane-sweep stereo from masked RGB views, without geometry priors."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates, uniform_filter

from .core import View


def _gray(view):
    shape = view.camera.height, view.camera.width
    if view.image.shape != (*shape, 3):
        raise ValueError(f"Image size disagrees with camera for {view.name}")
    rgb = np.asarray(view.image, dtype=np.float32)
    # Centering reduces cancellation in the local covariance. -2 marks invalid.
    y = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32) - np.float32(0.5)
    y[~np.isfinite(y)] = -2
    if view.mask is not None:
        if view.mask.shape != shape or view.mask.dtype != bool:
            raise ValueError(f"Invalid mask for {view.name}")
        y[~view.mask] = -2
    return np.ascontiguousarray(y)


def _transform(ref, other):
    """Plane-induced pixel correspondence q ~ A [x+.5, y+.5, 1] + b / Z."""
    a = other.intrinsics @ other.rotation
    rotation = a @ ref.rotation.T @ np.linalg.inv(ref.intrinsics)
    shift = a @ (ref.center - other.center)
    return np.column_stack((rotation, shift)).astype(np.float32)


def _cost(reference, source, xyz, b, inverse):
    """5x5 masked zero-mean normalized correlation with a mean-color penalty."""
    z = xyz[2] + b[2] * inverse
    coordinates = (xyz[:2] + b[:2, None, None] * inverse) / np.maximum(z, 1e-8) - 0.5
    x, y = coordinates
    ix = np.floor(np.clip(x, 0, source.shape[1]-2)).astype(np.intp)
    iy = np.floor(np.clip(y, 0, source.shape[0]-2)).astype(np.intp)
    valid = ((reference > -1) & (z > 1e-8) & (x >= 0) & (y >= 0)
             & (x < source.shape[1]-1) & (y < source.shape[0]-1)
             & (source[iy, ix] > -1) & (source[iy+1, ix] > -1)
             & (source[iy, ix+1] > -1) & (source[iy+1, ix+1] > -1))
    warped = map_coordinates(source, (y, x), order=1, mode="constant", cval=0)

    def box(data):
        return uniform_filter(data, 5, mode="constant", output=np.float32) * 25

    n = box(valid.astype(np.float32))
    inv_n = 1 / np.maximum(n, 1)
    r = reference * valid
    s = warped * valid
    a, b = box(r), box(s)
    vr = box(r*r) - a*a*inv_n
    vs = box(s*s) - b*b*inv_n
    cov = box(r*s) - a*b*inv_n
    rho = cov / np.sqrt(np.maximum(vr*vs, 1e-16))
    enough = valid & (n > 11.5) & (vr > n*1.6e-5) & (vs > n*1.6e-5)
    score = np.maximum(0, 1-rho) + np.minimum(0.25, np.abs(a-b)*inv_n*1.5)
    return np.where(enough, score, 3.0)


def _cpu(ref, sources, matrices, start, step, planes):
    y, x = np.indices(ref.shape, dtype=np.float32)
    rays = np.stack((x+0.5, y+0.5, np.ones_like(x)))
    xyz = [np.einsum("ij,jhw->ihw", m[:, :3], rays) for m in matrices]
    volume = np.empty((planes, *ref.shape), np.float32)
    for p in range(planes):
        inv = np.float32(start + p*step)
        first = second = np.full_like(ref, 3)
        for source, m, q in zip(sources, matrices, xyz):
            cost = _cost(ref, source, q, m[:, 3], inv)
            second = np.minimum(second, np.maximum(first, cost))
            first = np.minimum(first, cost)
        volume[p] = np.where(second < 3, 0.6*first + 0.4*second,
                             first + (0.15 if len(sources) > 1 else 0))

    best = np.argmin(volume, axis=0)
    yy, xx = np.indices(ref.shape)
    low = volume[best, yy, xx]
    runner = np.full_like(ref, 3)
    guard = max(2, planes//24)
    for p in range(planes):
        np.minimum(runner, volume[p], out=runner, where=np.abs(best-p) > guard)
    left = volume[np.maximum(best-1, 0), yy, xx]
    right = volume[np.minimum(best+1, planes-1), yy, xx]
    curvature = left + right - 2*low
    offset = 0.5 * (left - right) / np.maximum(curvature, 1e-6)
    interior = (best > 0) & (best < planes-1) & (left < 3) & (right < 3)
    offset = np.where(interior, np.clip(offset, -0.5, 0.5), 0)
    quality = np.clip((0.8-low)/0.65, 0, 1)
    separation = np.clip((runner-low)/(0.06+0.18*low), 0, 1)
    conf = quality * separation * np.where(interior, 1, 0.25)
    conf = np.where((runner < 3) & (conf >= 0.01), conf, 0).astype(np.float32)
    depth = np.where(conf > 0, 1/(start + (best+offset)*step), 0).astype(np.float32)
    return depth, conf


@lru_cache(maxsize=1)
def _module():
    from .cuda import cupy
    return cupy().RawModule(code=Path(__file__).with_suffix(".cu").read_text(encoding="utf-8"))


def _gpu(ref, sources, matrices, start, step, planes):
    from .cuda import cupy
    cp = cupy()
    height, width = ref.shape
    if max(planes * ref.size, sum(s.size for s in sources)) >= 2**31:
        raise ValueError("Stereo volume too large. Reduce the image size or plane count")
    offset = 0
    info = []
    for s in sources:
        info.append((offset, s.shape[1], s.shape[0]))
        offset += s.size
    packed = cp.asarray(np.concatenate([s.ravel() for s in sources]))
    cost = cp.empty((planes, height, width), dtype=cp.float32)
    depth = cp.empty(ref.shape, dtype=cp.float32)
    confidence = cp.empty_like(depth)
    grid = ((width+15)//16, (height+15)//16, planes)
    _module().get_function("sweep")(grid, (16, 16), (
        cp.asarray(ref), np.int32(width), np.int32(height), packed, cp.asarray(info, dtype=cp.int32),
        cp.asarray(matrices, dtype=cp.float32), np.int32(len(sources)), start, step, cost))
    _module().get_function("resolve")(((ref.size+127)//128,), (128,), (
        cost, np.int32(ref.size), np.int32(planes), start, step, depth, confidence))
    return depth.get(), confidence.get()


def estimate(reference: View, neighbors: list[View], near: float, far: float, *,
             planes=96, backend="cuda"):
    """Estimate camera-Z depth and confidence [0,1]. Invalid pixels are zero.

    Bounds are positive camera depths in the same units as the calibrated
    translations. Planes are uniform in inverse depth. Neighbors may have
    different dimensions, poses and intrinsics. Input RGB is in [0,1].
    """
    if not np.isfinite([near, far]).all() or not 0 < near < far:
        raise ValueError("Require finite camera depths 0 < near < far")
    if not isinstance(planes, (int, np.integer)) or not 8 <= planes <= 4096:
        raise ValueError("Expected 8 to 4096 depth planes")
    if not neighbors:
        raise ValueError("Stereo needs at least one support camera")
    if backend not in ("cpu", "cuda"):
        raise ValueError("Backend must be 'cpu' or 'cuda'")
    ref = _gray(reference)
    sources, matrices = [], []
    for v in neighbors:
        if min(v.camera.width, v.camera.height) < 2:
            raise ValueError("Support images must be at least 2x2")
        if np.linalg.norm(v.camera.center - reference.camera.center) <= near*1e-8:
            continue
        sources.append(_gray(v))
        matrices.append(_transform(reference.camera, v.camera))
    if not sources:
        raise ValueError("Stereo requires distinct camera centers")
    start = np.float32(1/far)
    step = np.float32((1/near - 1/far)/(planes-1))
    solve = _gpu if backend == "cuda" else _cpu
    return solve(ref, sources, matrices, start, step, planes)
