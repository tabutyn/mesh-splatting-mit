"""Select coherent source photos and stream close-range texture charts.

All camera selection uses the same geometry decoded by the browser. Source
poses stay in calibration coordinates. Only the mesh changes units.
"""

import argparse
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
import struct
from time import perf_counter

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .colmap import asset_path, read_scene
from .core import Camera, Mesh
from .lod import _int, _sha, iter_tiles, read_base


@dataclass
class Photo:
    camera: Camera
    rgb: np.ndarray
    mask: np.ndarray | None


def read_photo(root, frame):
    """Allow another resolution of the *same* undistorted view, never a crop."""
    c = frame.camera
    with Image.open(asset_path(root / "images", frame.name)) as image:
        w, h = image.size
        sx, sy = w / c.width, h / c.height
        if abs(sx - sy) > sx/c.height + sy/c.width:
            raise ValueError(f"Source photograph aspect ratio changed for {frame.name}")
        rgb = np.asarray(image.convert("RGB"))
    cam = Camera(w, h, sx*c.fx, sy*c.fy, sx*c.cx, sy*c.cy, c.rotation, c.translation)
    mask = None
    if (root / "masks").is_dir():
        path = asset_path(root / "masks", frame.name)
        if not path.is_file():
            path = asset_path(root / "masks", frame.name + ".png")
        with Image.open(path) as image:
            if image.size != (w, h):
                raise ValueError(f"Source mask dimensions changed for {frame.name}")
            mask = np.asarray(image.convert("L")) > 0
    return Photo(cam, rgb, mask)


class Visibility:
    """Return the winning face index at each pixel, or -1 on background."""

    def __init__(self, mesh, backend):
        self.mesh = mesh
        self.device = None
        if backend == "cuda":
            from .cuda import _Scene
            self.device = _Scene(mesh)
        elif backend != "cpu":
            raise ValueError("Expected cpu or cuda")

    def __call__(self, camera, *, with_depth=False):
        shape = (camera.height, camera.width)
        if self.device is None:
            from .raster import rasterize
            pixels, faces, weights = rasterize(self.mesh, camera)
            labels = np.full(shape, -1, np.int32)
            labels.flat[pixels] = faces
            if with_depth:
                z = self.mesh.vertices @ camera.rotation[2] + camera.translation[2]
                buffer = np.zeros(shape, np.float32)
                buffer.flat[pixels] = np.einsum("ij,ij->i", weights, z[self.mesh.faces[faces]])
                return labels, buffer
            return labels
        # Low 32 bits contain the complement of the face index. Zero is empty.
        buf, _ = self.device.hits(camera)
        labels = ~buf.astype("int32").get().reshape(shape)
        if with_depth:
            inv = (buf >> 32).astype("uint32").get().view("f").reshape(shape)
            np.divide(1., inv, out=inv, where=inv > 0)
            return labels, inv
        return labels


def _focus_cpu(photo, x, y):
    gray = photo.rgb.mean(2, dtype=np.float32)
    contrast = np.abs(ndi.laplace(gray))
    if photo.mask is None:
        return ndi.uniform_filter(contrast, 7)[y, x]
    # A mask boundary can have intense contrast against water or sky.
    # Only count Laplacian responses whose whole stencil is foreground.
    interior = ndi.binary_erosion(photo.mask)
    n = ndi.uniform_filter(interior.astype("f"), 7)[y, x]
    return ndi.uniform_filter(contrast * interior, 7)[y, x] / np.maximum(n, .25)


def _focus_cuda(photo, x, y):
    """Evaluate the same filter at candidate pixels without a full focus image."""
    from .cuda import cupy
    if not len(x):
        return np.empty(0, "f")
    if photo.rgb.dtype != np.uint8:
        return _focus_cpu(photo, x, y)
    c = photo.camera
    if (c.width*c.height >= 2**31-32 or len(x) >= 2**31-256 or x.ndim != 1 or
            x.dtype.kind not in "iu" or y.dtype.kind not in "iu" or
            x.shape != y.shape or np.any((x < 0) | (x >= c.width) | (y < 0) | (y >= c.height))):
        raise ValueError("Invalid camera dimensions or focus sample positions")
    cp = cupy()
    rgb, mask = _device_pixels(photo)
    centers = cp.asarray(y.astype(np.int32, copy=False)*c.width+x.astype(np.int32, copy=False))
    out = cp.empty(len(x), cp.float32)
    _photo_kernel("focus_samples")(((len(x)+255)//256,), (256,), (
        np.int32(len(x)), np.int32(c.width), np.int32(c.height), centers, rgb, mask, out))
    return out.get()


def score_faces(mesh, photo, labels, *, backend="cpu"):
    """Score real foreground pixels, projected area, foreshortening and focus."""
    if backend not in ("cpu", "cuda"):
        raise ValueError("Expected cpu or cuda")
    c = photo.camera
    hits = labels >= 0
    if photo.mask is not None:
        hits &= photo.mask
    counts = np.bincount(labels[hits])
    ids = np.flatnonzero(counts)
    if not len(ids):
        return ids, np.empty(0, "f"), np.empty(0, "f")
    a, b, d = mesh.vertices[mesh.faces[ids]].transpose(1, 0, 2)
    mid = (a+b+d) / 3
    n = np.cross(b-a, d-a)
    ray = c.center - mid
    # Reject back-facing or oblique faces. The two-sided z-buffer still lets
    # those faces block more distant surfaces.
    dot = np.einsum("ij,ij->i", n, ray)
    cosine = dot / np.maximum(np.linalg.norm(n, axis=1)*np.linalg.norm(ray, axis=1), 1e-25)
    u, v, z = c.project(mid).T
    u, v = u / np.maximum(z, 1e-6), v / np.maximum(z, 1e-6)
    good = (cosine > .12) & (z > 1e-6) & (u >= 2) & (v >= 2)
    good &= (u < c.width-2) & (v < c.height-2)
    i = np.flatnonzero(good)
    x, y = u[i].astype(int), v[i].astype(int)
    if photo.mask is not None:
        good[i] &= photo.mask[y, x]
    # A visible sliver at an occluding contour is a poor source for a full
    # triangle. Center ownership avoids texturing it with the nearer surface.
    good[i] &= labels[y, x] == ids[i]
    i = np.flatnonzero(good)
    x, y = u[i].astype(int), v[i].astype(int)
    area = .5 * c.fx * c.fy * dot[i] / z[i]**3
    coverage = np.minimum(1., counts[ids[i]] / np.maximum(1., area))
    border = np.minimum.reduce([u[i], v[i], c.width-u[i], c.height-v[i]])
    guard = np.minimum(1., border / (.06*min(c.width, c.height)))
    focus = _focus_cuda(photo, x, y) if backend == "cuda" else _focus_cpu(photo, x, y)
    # Let detail break ties without rewarding noise or high-contrast edges
    # enough to outweigh an occlusion, a poor angle or an undersampled image.
    sharp = .86 + .28 * focus / (focus + 6.)
    quality = np.sqrt(area) * cosine[i] * coverage * guard * sharp
    return ids[i], quality.astype("f"), np.sqrt(2 * area).astype("f")


def _offer(labels, scores, sizes, index, ids, quality, samples):
    """Insert a source into a fixed-width, descending per-face ranking."""
    candidates = np.full(len(ids), index, dtype=np.int32)
    for k in range(labels.shape[1]):
        take = quality > scores[ids, k]
        a = ids[take]
        labels[a, k], candidates[take] = candidates[take], labels[a, k]
        scores[a, k], quality[take] = quality[take], scores[a, k]
        sizes[a, k], samples[take] = samples[take], sizes[a, k]


def neighbors(faces, n_vertices):
    """Connect only two-sided manifold edges. Never blend across a junction."""
    keys = np.empty(faces.shape, np.int64)
    for j in range(3):
        a, b = faces[:, j], faces[:, j-1]
        keys[:, j] = np.minimum(a, b).astype(np.int64) * n_vertices + np.maximum(a, b)
    order = np.argsort(keys.ravel())
    packed = keys.ravel()[order]
    del keys
    equal = packed[1:] == packed[:-1]
    i = np.flatnonzero(equal & ~np.r_[False, equal[:-1]] & ~np.r_[equal[1:], False])
    out = np.full(faces.shape, -1, np.int32)
    a, b = order[i], order[i+1]
    out.flat[a] = b//3
    out.flat[b] = a//3
    return out


def smooth_labels(labels, quality, adjacent, *, iterations=5, penalty=.19):
    """Prefer consistent sources on neighboring faces with similar quality."""
    selected = np.zeros(len(labels), np.int32)
    for _ in range(iterations):
        chosen = np.r_[labels[np.arange(len(labels)), selected], np.int32(-1)]
        changed = 0
        for lo in range(0, len(labels), 80000):
            s = slice(lo, lo+80000)
            links = chosen[adjacent[s]]
            votes = (labels[s, :, None] == links[:, None, :]).sum(2)
            reward = quality[s] / np.maximum(quality[s, :1], 1e-12) + votes * penalty
            reward[labels[s] < 0] = -1
            # Inertia avoids swapping two equally plausible charts forever.
            reward[np.arange(len(reward)), selected[s]] += .035
            best = reward.argmax(1)
            changed += int(np.count_nonzero(selected[s] != best))
            selected[s] = best
        if not changed:
            break
    return selected


def _peer_views(mesh, centers, indices, scores, selected):
    """Choose a distinct check camera with appreciable, moderate parallax."""
    peers = np.full(len(indices), -1, np.int32)
    for start in range(0, len(indices), 50000):
        sl = slice(start, start+50000)
        ids = indices[sl]
        points = mesh.vertices[mesh.faces[sl]].mean(1)
        rays = centers[ids] - points[:, None, :]
        rays /= np.maximum(np.linalg.norm(rays, axis=2, keepdims=True), 1e-12)
        rows = np.arange(len(ids))
        source = rays[rows, selected[sl]]
        cosine = np.einsum("ni,nji->nj", source, rays)
        angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        eligible = (ids >= 0) & (angle >= 5) & (angle <= 35)
        eligible &= scores[sl] >= .35*scores[sl, :1]
        rank = np.where(eligible, scores[sl] / (1+((angle-15)/16)**2), 0.)
        best = rank.argmax(1)
        peers[sl] = np.where(rank[rows, best] > 0, ids[rows, best], -1)
    return peers


def rank(mesh, frames, photo_root, backend, *, progress=None, sources=4, smooth=True,
         cross_check=False):
    if not 1 <= sources <= 12:
        raise ValueError("Choose between 1 and 12 photo candidates per face")
    shape = len(mesh.faces), sources
    indices = np.full(shape, -1, np.int32)
    scores = np.zeros(shape, np.float32)
    sizes = np.zeros(shape, np.float32)
    render = Visibility(mesh, backend)
    for i, frame in enumerate(frames):
        photo = read_photo(photo_root, frame)
        ids, quality, samples = score_faces(mesh, photo, render(photo.camera), backend=backend)
        _offer(indices, scores, sizes, i, ids, quality, samples)
        if progress:
            progress(i+1, len(ids))
    del render
    if backend == "cuda":
        from .cuda import cupy
        cupy().get_default_memory_pool().free_all_blocks()
    if smooth:
        selected = smooth_labels(indices, scores, neighbors(mesh.faces, len(mesh.vertices)))
    else:
        selected = np.zeros(len(indices), np.int32)
    index = np.arange(len(indices)), selected
    if cross_check:
        centers = np.asarray([frame.camera.center for frame in frames])
        peers = _peer_views(mesh, centers, indices, scores, selected)
        return indices[index], sizes[index], peers
    return indices[index], sizes[index]


def _grid(resolution):
    """Integer chart coordinates, row by row, including all three edges."""
    v, u = np.indices((resolution, resolution))
    keep = u+v < resolution
    return u[keep], v[keep]


def _capture(mesh, faces, photo, depth, weights):
    """Perspective-correct RGB and a visibility bit for each chart sample."""
    c = photo.camera
    corners = c.project(mesh.vertices[mesh.faces[faces].ravel()])
    h = np.einsum("ij,njk->nik", weights, corners.reshape(-1, 3, 3)).astype("f")
    u, v, z = h.transpose(2, 0, 1)
    u = np.clip(u / np.maximum(z, 1e-6) - .5, -2, c.width+1)
    v = np.clip(v / np.maximum(z, 1e-6) - .5, -2, c.height+1)
    # Reject samples behind another face, including masked foreground.
    x, y = np.floor(u).astype(np.int32), np.floor(v).astype(np.int32)
    du, dv = u-x, v-y
    total = np.zeros_like(z)
    rgb = np.zeros((*z.shape, 3), "f")
    for a, b in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        px, py = (x+a).clip(0, c.width-1), (y+b).clip(0, c.height-1)
        visible = depth[py, px]
        tolerance = min(.03, 2.5/min(c.fx, c.fy))
        keep = (z > 1e-6) & (visible > 0) & (abs(z-visible) <= tolerance*z)
        keep &= (px == x+a) & (py == y+b)
        if photo.mask is not None:
            keep &= photo.mask[py, px]
        weight = (keep * (du if a else 1-du) * (dv if b else 1-dv)).astype("f")
        total += weight
        rgb += photo.rgb[py, px] * weight[:, :, None]
    rgba = np.empty((*z.shape, 4), "u1")
    rgba[:, :, :3] = np.rint(rgb / np.maximum(1e-7, total[:, :, None])).clip(0, 255).astype("u1")
    rgba[:, :, 3] = total > .45
    return rgba


@lru_cache(maxsize=2)
def _photo_kernel(name):
    from .cuda import cupy
    # Preserve the NumPy rounding points, especially before nearest-even
    # byte conversion and at the threshold for a partially visible sample.
    code = Path(__file__).with_suffix(".cu").read_text(encoding="utf-8")
    return cupy().RawKernel(code, name, options=("--fmad=false",))


def _device_pixels(photo):
    from .cuda import cupy
    cp = cupy()
    shape = (photo.camera.height, photo.camera.width)
    if photo.rgb.shape != (*shape, 3) or photo.mask is not None and photo.mask.shape != shape:
        raise ValueError("Photo or mask size differs from its calibrated dimensions")
    rgb = cp.asarray(photo.rgb, dtype=cp.uint8, order="C")
    mask = (np.uint64(0) if photo.mask is None else
            cp.asarray(photo.mask, dtype=cp.bool_, order="C"))
    return rgb, mask


class _DevicePhoto:
    """Keep one photograph, its optional mask and its packed visibility on CUDA."""

    def __init__(self, photo, hits):
        from .cuda import cupy
        cp = cupy()
        self.camera = c = photo.camera
        if hits.dtype != cp.uint64 or hits.size != c.width*c.height or not hits.flags.c_contiguous:
            raise ValueError("Expected a packed CUDA visibility buffer for this camera")
        self.hits = hits
        self.rgb, self.mask = _device_pixels(photo)

    def capture(self, mesh, faces, weights):
        from .cuda import cupy
        cp = cupy()
        c = self.camera
        count = len(faces)*len(weights)
        if (weights.shape != (len(weights), 3) or weights.dtype != cp.float64
                or not weights.flags.c_contiguous or count >= 2**31 - 256):
            raise ValueError("Invalid CUDA photo sampling grid")
        if not count:
            return np.empty((len(faces), len(weights), 4), np.uint8)
        # Match Camera.project's separate extrinsic and intrinsic transforms.
        # Reusing the rasterizer's precombined matrix can lose precision in
        # large translated scenes. Only three corners per face are uploaded.
        corners = c.project(mesh.vertices[mesh.faces[faces].ravel()])
        h = cp.asarray(corners, dtype=cp.float64, order="C")
        out = cp.empty((len(faces), len(weights), 4), cp.uint8)
        tolerance = np.float32(min(.03, 2.5/min(c.fx, c.fy)))
        _photo_kernel("capture_samples")(((count+255)//256,), (256,), (
            np.int32(count), np.int32(len(weights)), np.int32(c.width), np.int32(c.height),
            tolerance, h, weights, self.hits, self.rgb, self.mask, out))
        return out.get()


def _table(selected, n_frames, resolution, dest):
    if dest.exists():
        raise FileExistsError(dest)
    u, v = _grid(resolution)
    s = resolution-1
    weights = np.column_stack((s-u-v, u, v)) / s
    shape = len(selected), len(u), 4
    output = np.lib.format.open_memmap(dest, mode="w+", dtype="u1", shape=shape)
    order = np.argsort(selected)
    boundaries = np.searchsorted(selected[order], np.arange(n_frames+1))
    return weights, output, order, boundaries


def capture(mesh, frames, photo_root, backend, selected, resolution, dest, *, progress=None,
            peers=None):
    """Stream photos twice overall, once for visibility and once for color.

    A file-backed face table decouples source image order from tile order.
    Each photograph is decoded once per pass, regardless of the tile count.
    """
    if not 4 <= resolution <= 32:
        raise ValueError("Expected 4–32 samples along each face edge")
    if len(selected) != len(mesh.faces) or np.any((selected < -1) | (selected >= len(frames))):
        raise ValueError("Photo choices must correspond to the mesh and scene")
    tables = [_table(selected, len(frames), resolution, dest)]
    if peers is not None:
        if (peers.shape != selected.shape or np.any((peers < -1) | (peers >= len(frames)))
                or np.any((peers >= 0) & ((peers == selected) | (selected < 0)))):
            raise ValueError("Check views must differ from the chosen source")
        tables.append(_table(peers, len(frames), 6, dest.with_name("checks.npy")))
    render = Visibility(mesh, backend)
    if render.device is not None:
        from .cuda import cupy
        cp = cupy()
        tables = [(cp.asarray(w, dtype=cp.float64, order="C"), out, ids, bounds)
                  for w, out, ids, bounds in tables]
    for i, frame in enumerate(frames):
        if not any(b[i+1] > b[i] for _, _, _, b in tables):
            continue
        photo = read_photo(photo_root, frame)
        if render.device is None:
            _, depth = render(photo.camera, with_depth=True)
            device_photo = None
        else:
            # The upper half of each raster key holds inverse camera Z.
            # Keep the full-resolution buffer on device for both tables.
            hits, pixels = render.device.hits(photo.camera)
            del pixels
            device_photo = _DevicePhoto(photo, hits)
            del hits
        total = 0
        for weights, output, order, boundaries in tables:
            ids = order[boundaries[i]:boundaries[i+1]]
            total += len(ids)
            for j in range(0, len(ids), 2048):
                group = ids[j:j+2048]
                if device_photo is None:
                    output[group] = _capture(mesh, group, photo, depth, weights)
                else:
                    output[group] = device_photo.capture(mesh, group, weights)
        del device_photo
        if progress:
            progress(i+1, total)
    for _, output, _, _ in tables:
        output.flush()


def _resample(values, source, target):
    if source == target:
        return values.astype("f", copy=False)
    # Interpolate on the triangular lattice, including its diagonal. This
    # keeps a shared edge independent of which side the triangle occupies.
    u, v = _grid(target)
    u, v = u * (source-1)/(target-1), v * (source-1)/(target-1)
    x, y = u.astype(int), v.astype(int)
    dx, dy = u-x, v-y
    reverse = dx+dy > 1 + 1e-8
    x, y = x+reverse, y+reverse
    dx, dy = np.where(reverse, 1-dx, dx), np.where(reverse, 1-dy, dy)
    sign = 1-2*reverse.astype(int)
    def at(xi, yi):
        idx = yi * source - yi*(yi-1)//2 + xi
        return values[:, idx.clip(0, values.shape[1]-1)]
    out = np.zeros((len(values), len(x), values.shape[-1]), np.float32)
    for xf, yf, weight in [(x, y, 1-dx-dy), (x+sign, y, dx), (x, y+sign, dy)]:
        out += at(xf, yf) * weight[None, :, None].astype("f")
    return out


def _share_edges(colors, guide, faces, resolution):
    """Average coincident chart samples in one patch, locking its perimeter."""
    # Local IDs avoid allocating arrays by the largest vertex in the scene.
    _, vertices = np.unique(faces.ravel(), return_inverse=True)
    vertices = vertices.reshape(-1, 3)
    nv = int(vertices.max()) + 1
    start = vertices.ravel()
    end = vertices[:, [1, 2, 0]].ravel()
    key = np.minimum(start, end)*nv + np.maximum(start, end)
    _, group, degree = np.unique(key, return_inverse=True, return_counts=True)
    rim = degree[group] != 2
    locked = np.zeros(nv, bool)
    locked[start[rim]] = locked[end[rim]] = True
    # A-B, B-C, C-A, in the orientation of the face.
    x, y = _grid(resolution)
    s = resolution-1
    chart = np.empty((resolution, resolution), np.int32)
    chart[y, x] = np.arange(len(x))
    k = np.arange(1, s)
    edge = np.stack((chart[0, k], chart[k, s-k], chart[s-k, 0]))
    # Reverse the source order for any descending global edge.
    index = np.tile(edge, (len(faces), 1))
    reverse = start > end
    index[reverse] = index[reverse, ::-1]
    face = (np.arange(len(group)) // 3)[:, None]
    a = colors[face, index]
    a[rim] = guide[face[rim], index[rim]]
    order = np.argsort(group)
    pairs = order[~rim[order]].reshape(-1, 2)
    a[pairs] = a[pairs].mean(axis=1, keepdims=True)
    colors[face, index] = a
    corner = np.array([chart[0, 0], chart[0, s], chart[s, 0]])
    incident = colors[:, corner].reshape(-1, 3)
    sums = np.zeros((nv, 3), "f")
    np.add.at(sums, start, incident)
    sums /= np.bincount(start)[:, None]
    common = sums[vertices]
    common[locked[vertices]] = guide[:, corner][locked[vertices]]
    colors[:, corner] = common


def _agreement(guide, samples, checks, resolution):
    """Estimate how much of the source residual another camera predicts.

    Regress a centered check-view residual on the primary residual. Centering
    discounts exposure offsets. Ridge shrinkage stabilizes textureless charts
    and maintains some detail when no useful second view exists.
    """
    src = _resample(samples, resolution, 6)
    coarse = _resample(guide, resolution, 6)
    valid = (src[:, :, 3] > .999) & (checks[:, :, 3] > 0)
    count = valid.sum(1, dtype="f")
    def residual(image):
        rgb = image[:, :, :3] - coarse
        offset = np.einsum("ntc,nt->nc", rgb, valid) / np.maximum(1, count[:, None])
        return np.clip(rgb-offset[:, None, :], -40., 40.) * valid[:, :, None]
    x, y = residual(src), residual(checks)
    variance = np.einsum("ntc,ntc->n", x, x)
    product = np.einsum("ntc,ntc->n", x, y)
    ridge = 3*checks.shape[1] * 5.**2
    prior = .45
    weight = (product + prior*ridge) / (variance + ridge)
    return np.where(count >= 6, np.clip(weight, .12, 1.), prior)


def blend(base, samples, sizes, resolution, strength=1., faces=None, checks=None):
    """Use a sharp local photo with a shared low-frequency color boundary."""
    u, v = _grid(resolution)
    margin = np.minimum.reduce((u, v, resolution-1-u-v))
    guide = _resample(base, 4, resolution)
    # Prefer source details over smoothing when its projected footprint is
    # larger than the coarse chart. Suppress misregistered color outliers.
    rgb = samples[:, :, :3].astype("f")
    difference = rgb-guide
    error = np.mean(np.abs(difference), axis=2)
    valid = samples[:, :, 3].astype("f")
    quality = np.clip((sizes-1.5)/3.5, 0, 1)
    if checks is not None:
        quality *= _agreement(guide, samples, checks, resolution)
    # Remove a color offset per source chart, but preserve the high-frequency
    # contrast. An edge must not receive a dark outline simply because it is
    # shared by two equally well-exposed photographs.
    bias = np.einsum("ntc,nt->nc", difference, valid)
    bias /= np.maximum(valid.sum(1, keepdims=True), 1)
    difference -= .75 * bias[:, None, :]
    alpha = strength * quality[:, None] * valid / (1 + (error/85)**2)
    if faces is None:
        alpha *= np.minimum(1., margin*.65)
    colors = (guide + alpha[:, :, None]*difference).clip(0, 255)
    if faces is not None:
        _share_edges(colors, guide, faces, resolution)
    return colors


def chart_image(colors, resolution):
    """Pack one texture per spatial patch with a one-texel filter gutter."""
    n = len(colors)
    stride = resolution + 2
    cols = int(np.ceil(np.sqrt(n)))
    rows = (n+cols-1)//cols
    cells = np.zeros((cols*rows, stride, stride, 3), np.uint8)
    a, b = _grid(resolution)
    cells[:n, b+1, a+1] = np.rint(colors).clip(0, 255).astype("u1")
    # Extend at the hypotenuse, avoiding black blocks in the unused half of
    # each chart. This also reduces cross-block ringing in the WebP codec.
    y, x = np.indices((resolution, resolution))
    excess = np.maximum(0, x+y-resolution+1)
    cells[:n, 1:-1, 1:-1] = cells[:n, 1+y-(excess+1)//2, 1+x-excess//2]
    # A bilinear sample right on the diagonal must interpolate only its two
    # shared endpoints. Cancel the contribution of the interior pixel.
    x = np.arange(1, resolution)
    y = resolution-x
    left = cells[:n, y+1, x].astype(np.int16)
    above = cells[:n, y, x+1]
    inner = cells[:n, y, x]
    cells[:n, y+1, x+1] = (left+above-inner).clip(0, 255)
    cells[:, 0] = cells[:, 1]
    cells[:, -1] = cells[:, -2]
    cells[:, :, 0] = cells[:, :, 1]
    cells[:, :, -1] = cells[:, :, -2]
    body = cells.reshape(rows, cols, stride, stride, 3).swapaxes(1, 2)
    return Image.fromarray(body.reshape(rows*stride, cols*stride, 3))


def _base_charts(path):
    with path.open("rb") as stream:
        magic, length = struct.unpack("<4sI", stream.read(8))
        if magic not in (b"MVM1", b"MVM2"):
            raise ValueError("Expected an MVM1 or MVM2 base")
        meta = json.loads(stream.read(length))
        stream.seek(meta["geometryBytes"], 1)
        u, v = _grid(4)
        for page in meta["pages"]:
            with Image.open(BytesIO(stream.read(page["bytes"]))) as image:
                if image.size != (page["width"], page["height"]) or image.format != "WEBP":
                    raise ValueError("Base texture dimensions or format changed")
                cols = image.width // 6
                row = np.arange(page["triangles"])[:, None]
                atlas = np.asarray(image.convert("RGB"))
                charts = atlas[(row//cols)*6+1+v, (row%cols)*6+1+u]
                del atlas
            yield charts


class _Images:
    """Bundle independent WebP images so one HTTP range always suffices."""

    def __init__(self, directory, level, limit):
        self.directory, self.level, self.limit = directory, level, limit
        self.files = []
        self.stream = None

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.files[-1]["sha256"] = self.digest.hexdigest()
            self.stream = None

    def add(self, image, resolution, quality):
        target = BytesIO()
        image.save(target, format="WEBP", method=3, quality=quality)
        data = target.getbuffer()
        if len(data) > self.limit:
            raise ValueError("A single texture exceeds the bundle limit")
        if self.stream is None or self.stream.tell()+len(data) > self.limit:
            self.close()
            name = f"photo-{self.level}-{len(self.files):03d}.bin"
            self.stream = (self.directory/name).open("xb")
            self.digest = hashlib.sha256()
            self.files.append(dict(url=name, bytes=0))
        offset = self.stream.tell()
        self.stream.write(data)
        self.digest.update(data)
        self.files[-1]["bytes"] += len(data)
        return dict(bundle=len(self.files)-1, bytes=len(data), offset=offset,
                    width=image.width, height=image.height, resolution=resolution,
                    sha256=hashlib.sha256(data).hexdigest())


def _local(directory, bundle):
    if (not isinstance(bundle, dict) or not isinstance(bundle.get("url"), str)
            or not _int(bundle.get("bytes"), 1, 100_000_000) or not _sha(bundle.get("sha256"))
            or not bundle["url"] or any(c in bundle["url"] for c in "/\\:")):
        raise ValueError("Invalid local bundle descriptor")
    path = (directory/bundle["url"]).resolve()
    if path.parent != directory.resolve() or not path.is_file():
        raise ValueError("Expected a local bundle alongside the manifest")
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if path.stat().st_size != bundle["bytes"] or digest.hexdigest() != bundle["sha256"]:
        raise ValueError(f"Corrupt bundle {path.name}")
    return path


def _prepare_output(dest):
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError("Select an empty output directory")


def fit(path, scene, dest, *, scale=1., offset=(0., 0., 0.), photo_root=None,
        backend="cpu", resolution=16, progress=None, cross_check=True):
    """Choose source cameras once and save compact, reusable chart samples."""
    if (not np.isfinite(scale) or scale <= 0 or np.shape(offset) != (3,)
            or not np.isfinite(offset).all() or not _int(resolution, 4, 32)):
        raise ValueError("Expected a positive scene scale, finite xyz offset and resolution 4–32")
    base = read_base(path)
    mesh = Mesh((base.vertices - offset)/scale, base.faces)
    frames, _ = read_scene(scene, with_points=False)
    root = photo_root or scene
    _prepare_output(dest)
    start = perf_counter()
    def report(i, n):
        if progress:
            progress("rank", i, n)
    if cross_check:
        labels, sizes, peers = rank(mesh, frames, root, backend, progress=report,
                                    sources=6, cross_check=True)
        np.savez(dest/"sources.npz", selected=labels, sizes=sizes, peers=peers)
    else:
        labels, sizes = rank(mesh, frames, root, backend, progress=report)
        peers = None
        np.savez(dest/"sources.npz", selected=labels, sizes=sizes)
    ranked = perf_counter()
    def update(i, n):
        if progress:
            progress("capture", i, n)
    capture(mesh, frames, root, backend, labels, resolution, dest/"charts.npy",
            progress=update, peers=peers)
    stats = dict(baseSha256=base.sha256, resolution=resolution, triangles=len(mesh.faces),
                 cameras=len(frames), contributingCameras=len(np.unique(labels[labels >= 0])),
                 crossCheck=cross_check, checkFaces=0 if peers is None else int((peers >= 0).sum()),
                 selectedFaces=int((labels >= 0).sum()), projectedEdgePercentiles=dict(
                     zip(["p25", "p50", "p75", "p95"], np.percentile(sizes, [25, 50, 75, 95]).tolist())),
                 rankSeconds=ranked-start, captureSeconds=perf_counter()-ranked)
    (dest/"photos.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def pack(path, geometry, samples, dest, *, coarse=8, quality=86, limit=96_000_000,
         strength=1., progress=None):
    """Add progressive photo detail without changing a single geometry byte."""
    base = read_base(path)
    info = json.loads((samples/"photos.json").read_text(encoding="utf-8"))
    data = json.loads(geometry.read_text(encoding="utf-8"))
    if (data.get("format") != "MVD1" or info["baseSha256"] != base.sha256 or
            data["baseSha256"] != base.sha256 or info["triangles"] != len(base.faces)):
        raise ValueError("Mismatched base, geometry index or photograph cache")
    fine = info["resolution"]
    if not 4 <= coarse <= fine <= 32 or not 1 <= quality <= 100 or not 0 <= strength <= 1:
        raise ValueError("Invalid resolution, WebP quality or photo strength")
    if not 1 <= limit <= 100_000_000:
        raise ValueError("Expected a positive bundle limit of at most 100 MB")
    table = np.load(samples/"charts.npy", mmap_mode="r", allow_pickle=False)
    checks = None
    if info.get("crossCheck"):
        checks = np.load(samples/"checks.npy", mmap_mode="r", allow_pickle=False)
        if checks.shape != (len(base.faces), 21, 4) or checks.dtype != np.uint8:
            raise ValueError("Malformed secondary camera cache")
    with np.load(samples/"sources.npz", allow_pickle=False) as src:
        sizes = src["sizes"]
    if (table.shape != (len(base.faces), fine*(fine+1)//2, 4) or table.dtype != np.uint8
            or sizes.shape != (len(base.faces),) or not np.isfinite(sizes).all()):
        raise ValueError("Malformed photo chart cache")
    _prepare_output(dest)
    for bundle in data["bundles"]:
        src = _local(geometry.parent, bundle)
        shutil.copyfile(src, dest/src.name)
    atlases = _base_charts(path)
    page, charts = -1, None
    groups = [_Images(dest, k, limit) for k in (1, 2)]
    edits = []
    try:
        tiles = iter_tiles(base, data["target"])
        for tile, item in zip(tiles, data["tiles"], strict=True):
            ids = tile.face_ids
            if (tile.id != item["id"] or tile.page != item["page"] or
                    len(ids) != item["baseTriangles"] or len(item["levels"]) > 2):
                raise ValueError("Geometry partition changed")
            if not item["levels"]:
                continue
            if any("texture" in level for level in item["levels"]):
                raise ValueError("Geometry already has a photo layer")
            while page < tile.page:
                charts = next(atlases)
                page += 1
            size = sizes[ids]
            if np.mean(size >= 3.) < .05:
                continue
            colors = blend(charts[ids-base.starts[page]], table[ids], size, fine, strength,
                           base.faces[ids], None if checks is None else checks[ids])
            first = None
            for j, record in enumerate(item["levels"]):
                if j == 1 and (coarse == fine or np.mean(size >= coarse) < .08):
                    record["texture"] = first
                    continue
                res = (coarse, fine)[j]
                image = chart_image(_resample(colors, fine, res), res)
                texture = groups[j].add(image, res, quality)
                record["texture"] = texture
                edits.append((j, texture))
                if j == 0:
                    first = texture
            if progress:
                progress(tile.id+1, len(data["tiles"]))
    finally:
        for group in groups:
            group.close()
    for j, record in edits:
        record["bundle"] += len(data["bundles"]) + (len(groups[0].files) if j else 0)
    for group in groups:
        data["bundles"].extend(group.files)
    (dest/"manifest.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    return dict(textures=len(edits), bytes=sum(record["bytes"] for _, record in edits),
                bundles=sum(len(g.files) for g in groups))


def verify(manifest):
    """Check each complete texture range as well as the enclosing files."""
    manifest = Path(manifest)
    if manifest.stat().st_size > 32 << 20:
        raise ValueError("Manifest exceeds 32 MiB")
    index = json.loads(manifest.read_text(encoding="utf-8"))
    if (not isinstance(index, dict) or index.get("format") != "MVD1"
            or not isinstance(index.get("tiles"), list) or not index["tiles"]
            or not isinstance(index.get("bundles"), list)):
        raise ValueError("Invalid photo manifest")
    bundles, refs = index["bundles"], {}
    geometry = set()
    for tile in index["tiles"]:
        for level in tile["levels"]:
            if not _int(level.get("bundle"), 0, len(bundles)-1):
                raise ValueError("Unknown geometry bundle")
            geometry.add(level["bundle"])
            t = level.get("texture")
            if t is None:
                continue
            if not isinstance(t, dict) or not _int(t.get("bundle"), 0, len(bundles)-1):
                raise ValueError("Unknown texture bundle")
            i = t["bundle"]
            r, w, h = (t.get(k) for k in ("resolution", "width", "height"))
            if not (_int(r, 4, 32) and _int(w, 1, 4096) and _int(h, 1, 4096) and
                    _int(tile.get("baseTriangles"), 1, 8192) and
                    w % (r+2) == h % (r+2) == 0 and w*h >= tile["baseTriangles"]*(r+2)**2):
                raise ValueError("Invalid texture layout")
            if (not _int(t.get("bytes"), 1, min(4*w*h+65536, 100_000_000))
                    or not _int(t.get("offset"), 0, 100_000_000-t["bytes"])
                    or not _sha(t.get("sha256"))):
                raise ValueError("Invalid texture range")
            records = refs.setdefault(i, {})
            if records.setdefault(t["offset"], t) != t:
                raise ValueError("Conflicting texture aliases")
    if set(refs) & geometry or set(refs) | geometry != set(range(len(bundles))):
        raise ValueError("Unexpected mixed or unused bundles")
    for i, records in refs.items():
        with _local(manifest.parent, bundles[i]).open("rb") as stream:
            for start, t in sorted(records.items()):
                if stream.tell() != start or not 0 < t["bytes"] <= 100_000_000:
                    raise ValueError("Overlapping, missing or invalid texture range")
                bits = stream.read(t["bytes"])
                if len(bits) != t["bytes"] or hashlib.sha256(bits).hexdigest() != t["sha256"]:
                    raise ValueError("Corrupt image range")
                if "codec" in t:
                    from .detail_stream import decode_photo
                    decode_photo(bits, t).close()
                    continue
                with Image.open(BytesIO(bits), formats=["WEBP"]) as image:
                    if image.size != (t["width"], t["height"]) or getattr(image, "n_frames", 1) != 1:
                        raise ValueError("Texture metadata differs from the actual image")
                    image.load()
            if stream.read(1):
                raise ValueError("Unreferenced texture bytes")
    return dict(textures=sum(len(r) for r in refs.values()), bundles=len(refs),
                bytes=sum(bundles[i]["bytes"] for i in refs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    make = subs.add_parser("fit")
    make.add_argument("base", type=Path)
    make.add_argument("scene", type=Path)
    make.add_argument("--photos", type=Path)
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--resolution", type=int, default=16)
    make.add_argument("--single-source", action="store_true",
                      help="Omit the second camera check during color capture")
    make.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    make.add_argument("--scale", type=float, default=1.)
    make.add_argument("--offset", type=float, nargs=3, default=(0., 0., 0.))
    write = subs.add_parser("pack")
    write.add_argument("base", type=Path)
    write.add_argument("geometry", type=Path)
    write.add_argument("samples", type=Path)
    write.add_argument("--out", type=Path, required=True)
    write.add_argument("--coarse", type=int, default=8)
    write.add_argument("--quality", type=int, default=86)
    write.add_argument("--strength", type=float, default=1.)
    check = subs.add_parser("verify")
    check.add_argument("manifest", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    def log(phase, i, total):
        if i == 1 or i % 25 == 0:
            print(f"{phase} {i} ({total}) after {perf_counter()-start:.1f}s", flush=True)
    try:
        if args.command == "fit":
            result = fit(args.base, args.scene, args.out, scale=args.scale, offset=args.offset,
                         photo_root=args.photos, resolution=args.resolution, backend=args.backend,
                         progress=log, cross_check=not args.single_source)
        elif args.command == "pack":
            result = pack(args.base, args.geometry, args.samples, args.out, coarse=args.coarse,
                          quality=args.quality, strength=args.strength,
                          progress=lambda n, total: log("pack", n, total))
        else:
            result = verify(args.manifest)
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
