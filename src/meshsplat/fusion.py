"""Fuse calibrated depth maps into a 3D oriented surface using sparse volumes.

Distances, poses, and the grid pitch are expressed in the camera solution's
world units. No axis is privileged. A scene may contain multiple sheets, caves
or vertical walls. Unsupported regions remain open.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .colmap import read_scene, read_view
from .core import Camera

_BLOCK = 64
# Positions in grid units, oriented measurements, normalized weight, RGB.
_SAMPLE = np.dtype([("point", "<f4", 3), ("normal", "<f2", 3), ("weight", "<f2"), ("rgb", "u1", 3)])


@dataclass
class _Map:
    name: str
    camera: Camera
    depth: np.ndarray
    confidence: np.ndarray
    neighbors: tuple


def _load_depth(path, cameras, min_confidence):
    with np.load(path, allow_pickle=False) as data:
        name = str(data["name"].item())
        if name not in cameras:
            raise ValueError(f"Unknown camera in depth map: {name}")
        z = np.array(data["depth"], dtype=np.float32)
        confidence = np.array(data["confidence"], dtype=np.float32)
        neighbors = tuple(map(str, data["neighbors"].tolist())) if "neighbors" in data else ()
    if z.ndim != 2 or min(z.shape) < 3 or confidence.shape != z.shape:
        raise ValueError(f"Invalid depth or confidence dimensions for {name}")
    original = cameras[name].camera
    h, w = z.shape
    sx, sy = w / original.width, h / original.height
    c = Camera(w, h, sx * original.fx, sy * original.fy, sx * original.cx, sy * original.cy,
               original.rotation, original.translation)
    valid = ((z > 0) & np.isfinite(z) & np.isfinite(confidence) &
             (confidence >= min_confidence) & (confidence <= 1) & (confidence > 0))
    z[~valid] = 0
    confidence[~valid] = 0
    return _Map(name, c, z, confidence, neighbors)


def _backproject(camera, y, x, z):
    rays = np.column_stack(((x + 0.5 - camera.cx) / camera.fx,
                            (y + 0.5 - camera.cy) / camera.fy, np.ones_like(z)))
    return (rays * z[:, None]) @ camera.rotation + camera.center


def _consistent(reference, neighbors, pitch, min_views):
    """Test depth agreement AND round-trip pixel error against other cameras."""
    c = reference.camera
    # A 3x3 median rejects isolated stereo matches, without filling invalid rays.
    z = ndimage.median_filter(reference.depth, size=3, mode="nearest")
    valid = ((reference.depth > 0) & (z > 0) &
             (np.abs(reference.depth - z) < np.maximum(2 * pitch, 0.02 * z)))
    y, x = np.nonzero(valid)
    distance = z[y, x]
    points = _backproject(c, y, x, distance)
    support = np.zeros(len(x), dtype=np.int32)
    ref = (c.intrinsics @ c.rotation)
    seen = set()
    for other in neighbors:
        cc = other.camera
        center = tuple(cc.center)
        if center in seen or np.linalg.norm(c.center - cc.center) < pitch * 1e-4:
            continue
        seen.add(center)
        pix = cc.project(points)
        u, v, depth = pix.T
        inside = np.flatnonzero((depth > 0) & (u >= 0) & (v >= 0) &
                                (u < cc.width * depth) & (v < cc.height * depth))
        if not len(inside):
            continue
        zz = depth[inside]
        ox = (u[inside] / zz).astype(int)
        oy = (v[inside] / zz).astype(int)
        measured = other.depth[oy, ox]
        agree = (measured > 0) & (np.abs(measured - zz) <= np.maximum(2 * pitch, 0.02 * zz))
        ids = inside[agree]
        back = _backproject(cc, oy[agree], ox[agree], measured[agree])
        q = (back - c.center) @ ref.T
        xy = q[:, :2] / np.maximum(q[:, 2:], 1e-12)
        err = xy - np.column_stack((x[ids], y[ids])) - 0.5
        good = (q[:, 2] > 0) & (np.sum(err**2, axis=1) <= 2.5**2)
        support[ids[good]] += 1
    use = support >= min_views - 1
    return z, y[use], x[use], points[use], support[use]


def _tangent_depth(center, inner, outer, opposite, pitch):
    """Keep steep gradients supported by a local plane, rejecting depth steps."""
    # For a pinhole camera, inverse depth on a plane is affine in image
    # coordinates. At a grazing angle a two-pixel change can exceed several
    # voxels. Check the intervening ray and either half of the stencil before
    # accepting it. All differences are relative to the center inverse depth.
    slope = center / np.maximum(outer, 1e-10) - 1
    mid = center / np.maximum(inner, 1e-10) - 1
    reverse = center / np.maximum(opposite, 1e-10) - 1
    error = np.abs(slope - 2 * mid)
    magnitude = np.abs(slope)
    coherent = ((inner > 0) & (magnitude <= .45) & (error <= .075)
                & ((error < .75 * magnitude)
                   | ((opposite > 0) & (np.abs(slope + reverse) < .75 * magnitude))))
    nearby = np.abs(outer - center) < np.maximum(3 * pitch, .03 * center)
    return np.where((outer > 0) & (nearby | coherent), outer, center)


def _surfels(reference, neighbors, view, pitch, min_views):
    """Estimate camera-facing tangent planes from geometrically verified samples."""
    z, y, x, points, support = _consistent(reference, neighbors, pitch, min_views)
    c = reference.camera
    if view.mask is not None:
        keep = view.mask[y, x]
        y, x, points, support = y[keep], x[keep], points[keep], support[keep]
    if not len(points):
        return np.empty(0, dtype=_SAMPLE), 0

    def tangent(dy, dx):
        yp, ym = np.clip(y + dy, 0, c.height - 1), np.clip(y - dy, 0, c.height - 1)
        xp, xm = np.clip(x + dx, 0, c.width - 1), np.clip(x - dx, 0, c.width - 1)
        zp, zm = z[yp, xp], z[ym, xm]
        mid_p = z[np.clip(y + dy//2, 0, c.height - 1), np.clip(x + dx//2, 0, c.width - 1)]
        mid_m = z[np.clip(y - dy//2, 0, c.height - 1), np.clip(x - dx//2, 0, c.width - 1)]
        plus = _tangent_depth(z[y, x], mid_p, zp, zm, pitch)
        minus = _tangent_depth(z[y, x], mid_m, zm, zp, pitch)
        return _backproject(c, yp, xp, plus) - _backproject(c, ym, xm, minus)

    normal = np.cross(tangent(2, 0), tangent(0, 2))
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-15)
    toward = c.center - points
    toward /= np.maximum(np.linalg.norm(toward, axis=1, keepdims=True), 1e-15)
    facing = np.einsum("ij,ij->i", normal, toward)
    normal[facing < 0] *= -1
    weight = (0.1 + reference.confidence[y, x]) * (1 + np.minimum(support, 4)) * (0.3 + np.abs(facing))
    # A camera contributes one weighted observation per occupied grid cell.
    # Nearby views cannot overwhelm other baselines just by sampling more pixels.
    p = points / pitch
    cells = np.rint(p).astype(np.int64)
    lo = cells.min(axis=0)
    key = np.ravel_multi_index((cells - lo).T, tuple(cells.max(axis=0) - lo + 1))
    _, inverse = np.unique(key, return_inverse=True)
    total = np.bincount(inverse, weights=weight)

    def average(vector):
        return np.column_stack([np.bincount(inverse, weights=weight * s) / total for s in vector.T])

    samples = np.empty(len(total), dtype=_SAMPLE)
    samples["point"] = average(p)
    samples["normal"] = average(normal)
    samples["rgb"] = np.rint(average(view.image[y, x]).clip(0, 1) * 255)
    samples["weight"] = total / np.bincount(inverse)
    return samples, len(points)


class _Blocks:
    """Partition measurements plus halos on disk to bound peak memory."""

    def __init__(self, path, radius):
        self.path = path
        self.margin = radius + 1
        self.pending = defaultdict(list)
        self.sizes = defaultdict(int)
        self.buffered = 0

    def add(self, samples):
        if not len(samples):
            return
        low = np.floor((samples["point"] - self.margin) / _BLOCK).astype(np.int32)
        high = np.floor((samples["point"] + self.margin) / _BLOCK).astype(np.int32)
        # Halos are smaller than half a block so a sample visits up to eight blocks.
        for corner in itertools.product((0, 1), repeat=3):
            ids = np.flatnonzero(np.all(low + corner <= high, axis=1))
            if not len(ids):
                continue
            keys = low[ids] + corner
            order = np.lexsort(keys.T)
            starts = np.flatnonzero(np.r_[True, np.any(np.diff(keys[order], axis=0), axis=1)])
            for start, end in zip(starts, np.r_[starts[1:], len(order)]):
                key = tuple(keys[order[start]].tolist())
                block = samples[ids[order[start:end]]]
                self.pending[key].append(block)
                self.sizes[key] += len(block)
                self.buffered += block.nbytes
        if self.buffered > 96 * 1024**2:
            self.flush()

    def filename(self, key):
        return self.path / ("_".join(map(str, key)) + ".bin")

    def flush(self):
        for key, chunks in self.pending.items():
            with self.filename(key).open("ab") as stream:
                np.concatenate(chunks).tofile(stream)
        self.pending.clear()
        self.buffered = 0


def _extract(samples, origin, radius):
    """Moving least-squares signed distance to locally observed tangent planes."""
    from skimage.measure import marching_cubes

    # Crop empty volume while retaining a full convolution halo at all seams.
    points = samples["point"] - origin
    nearest = np.rint(points).astype(np.int32)
    lo = np.maximum(-radius, nearest.min(axis=0) - radius)
    hi = np.minimum(_BLOCK + radius, nearest.max(axis=0) + radius)
    first, last = np.maximum(0, lo), np.minimum(_BLOCK, hi)
    if np.any(last <= first):
        return None
    shape = tuple(hi - lo + 1)
    core = tuple(slice(i, j + 1) for i, j in zip(first - lo, last - lo))
    keep = ((nearest >= lo) & (nearest <= hi)).all(axis=1)
    points, samples, nearest = points[keep], samples[keep], nearest[keep]
    index = np.ravel_multi_index((nearest - lo).T, shape)
    weights = samples["weight"].astype(np.float32)
    sigma = radius / 3

    def smooth(values):
        field = np.bincount(index, weights=values * weights, minlength=np.prod(shape))
        field = field.reshape(shape).astype(np.float32)
        return ndimage.gaussian_filter(field, sigma, radius=radius, mode="constant")[core]

    weight = smooth(1)
    # F(x) = sum_i w_i K(x-p_i) n_i dot (x-p_i). The moment formulation
    # evaluates all planes with four compact 3D convolutions per block.
    normal = samples["normal"].astype(np.float32)
    field = -smooth(np.einsum("ij,ij->i", normal, points))
    lengths = np.zeros_like(weight)
    for j in range(3):
        avg = smooth(normal[:, j])
        axis = np.arange(first[j], last[j]+1, dtype=np.float32)
        field += avg * axis.reshape([len(axis) if k == j else 1 for k in range(3)])
        lengths += avg**2
    # Only polygonize cells supported at all eight corners. Never create a
    # wall between a measured surface and unobserved space.
    trusted = (weight > 0.04) & (lengths > (weight * 0.22)**2)
    allowed = ndimage.minimum_filter(trusted, 2, mode="constant")
    field /= np.maximum(weight, 1e-10)
    field[np.abs(field) < 1e-5] = 1e-5
    if not allowed.any() or np.min(field) > 0 or np.max(field) < 0:
        return None
    try:
        v, f, _, _ = marching_cubes(field, 0, mask=allowed, gradient_direction="descent")
    except RuntimeError as exc:
        if "No surface found" in str(exc):
            return None
        raise
    color = np.column_stack([
        ndimage.map_coordinates(smooth(channel) / np.maximum(weight, 1e-10), v.T,
                                order=1, mode="nearest")
        for channel in samples["rgb"].T
    ]) / 255
    return v.astype(float) + first + origin, f, color.clip(0, 1)


def _merge(parts, voxel_size, min_component):
    """Weld shared block boundaries, discard tiny islands, compute area normals."""
    if not parts:
        raise ValueError("No supported 3D surface. Check calibration, voxel size and stereo overlap")
    offsets = np.cumsum([0] + [len(v) for v, _, _ in parts])
    vertices = np.concatenate([v for v, _, _ in parts])
    faces = np.concatenate([f + int(o) for o, (_, f, _) in zip(offsets, parts)])
    colors = np.concatenate([c for _, _, c in parts])
    parts.clear()
    # Only vertices on a block boundary can have duplicates in another block.
    seam = np.flatnonzero(np.any(np.abs(vertices / _BLOCK - np.rint(vertices / _BLOCK)) < 1e-6, axis=1))
    if len(seam):
        _, chosen, inverse = np.unique(np.round(vertices[seam], 4), axis=0, return_index=True,
                                       return_inverse=True)
        remap = np.arange(len(vertices), dtype=np.int32)
        remap[seam] = seam[chosen[inverse]]
        faces = remap[faces]
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) &
                  (faces[:, 2] != faces[:, 0])]
    if min_component > 1:
        adjacency = csr_matrix((np.ones(faces.size, dtype=bool),
                                (faces.ravel(), np.roll(faces, 1, axis=1).ravel())),
                               shape=(len(vertices), len(vertices)))
        _, labels = connected_components(adjacency, directed=False)
        counts = np.bincount(labels[faces[:, 0]])
        faces = faces[counts[labels[faces[:, 0]]] >= min_component]
        del adjacency
    if not len(faces):
        raise ValueError("No surface meets the minimum component size")
    used = np.zeros(len(vertices), dtype=bool)
    used[faces] = True
    faces = (np.cumsum(used, dtype=np.int32) - 1)[faces]
    vertices = vertices[used] * voxel_size
    normals = np.zeros_like(vertices)
    for i in range(0, len(faces), 100_000):
        ids = faces[i:i+100_000]
        a, b, c = vertices[ids].transpose(1, 0, 2)
        cross = np.cross(b - a, c - a)
        for v in ids.T:
            np.add.at(normals, v, cross)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
    return dict(vertices=vertices, faces=faces, colors=colors[used].astype(np.float32),
                normals=normals.astype(np.float32))


def _prefetch(items, process, workers):
    """Keep at most one in-flight map per worker, preserving deterministic order."""
    iterator = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(process, item) for item in itertools.islice(iterator, workers)]
        for item in iterator:
            result = pending.pop(0).result()
            pending.append(pool.submit(process, item))
            yield result
        for task in pending:
            yield task.result()


def fuse(scene, depths, output, *, voxel_size, min_views=2, min_confidence=0.1,
         truncation=3, min_component=80, workers=2):
    """Fuse all named depths. Return per-view counts and surface statistics."""
    if not np.isfinite(voxel_size) or voxel_size <= 0 or min_component < 0:
        raise ValueError("Expected a positive finite voxel size and nonnegative component size")
    if not 0 <= min_confidence <= 1 or not 2 <= truncation <= 8 or min_views < 2:
        raise ValueError("Expected confidence in [0,1], truncation 2–8, and at least 2 views")
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("Expected one or more CPU workers")
    scene, depths, output = map(Path, (scene, depths, output))
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty output directory for fusion")
    frames, _ = read_scene(scene, with_points=False)
    cameras = {f.name: f for f in frames}
    records = {}
    for path in sorted(depths.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            name = str(data["name"].item())
        if name in records or name not in cameras:
            raise ValueError(f"Unknown or duplicated depth camera {name}")
        records[name] = path
    if len(records) < min_views:
        raise ValueError("Not enough depth maps to perform multiview fusion")
    manifest = depths / "depths.json"
    use_masks = True
    if manifest.is_file():
        info = json.loads(manifest.read_text(encoding="utf-8"))
        use_masks = info.get("use_masks", True)
        if {row["name"] for row in info["frames"]} != set(records):
            raise ValueError("Incomplete depth map directory")

    @lru_cache(maxsize=28)
    def load(name):
        return _load_depth(records[name], cameras, min_confidence)

    def observe(name):
        ref = load(name)
        neighbors = [n for n in ref.neighbors if n in records]
        if not neighbors:
            center = ref.camera.center
            neighbors = sorted((n for n in records if n != name),
                               key=lambda n: np.linalg.norm(cameras[n].camera.center-center))[:8]
        view = read_view(scene, cameras[name], max(ref.depth.shape), use_masks)
        if ref.depth.shape != view.image.shape[:2]:
            raise ValueError(f"Depth image aspect ratio mismatch for {name}")
        samples, supported = _surfels(ref, (load(n) for n in neighbors), view,
                                      voxel_size, min_views)
        return samples, dict(name=name, valid=int(np.count_nonzero(ref.depth)),
                             consistent=supported, samples=len(samples))

    output.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    stats = []
    with TemporaryDirectory(dir=output) as scratch:
        blocks = _Blocks(Path(scratch), truncation)
        for i, (samples, result) in enumerate(_prefetch(records, observe, workers), 1):
            blocks.add(samples)
            stats.append(result)
            if i == 1 or i % 25 == 0 or i == len(records):
                print(f"Fused {i}/{len(records)} maps in {perf_counter()-start:.1f}s", flush=True)
        load.cache_clear()
        blocks.flush()
        parts = []
        keys = list(blocks.sizes)

        def extract(key):
            data = np.fromfile(blocks.filename(key), dtype=_SAMPLE)
            return _extract(data, np.array(key, dtype=int)*_BLOCK, truncation)

        for i, part in enumerate(_prefetch(keys, extract, workers), 1):
            if part is not None:
                parts.append(part)
            if i % 250 == 0 or i == len(keys):
                print(f"Meshed {i}/{len(keys)} blocks in {perf_counter()-start:.1f}s", flush=True)
    mesh = _merge(parts, voxel_size, min_component)
    np.savez(output / "mesh.npz", **mesh)
    summary = dict(cameras=len(stats), contributing_cameras=sum(row["samples"] > 0 for row in stats),
                   consistent_pixels=sum(row["consistent"] for row in stats), blocks=len(keys),
                   voxel_size=voxel_size, min_views=min_views, min_confidence=min_confidence,
                   truncation=truncation, min_component=min_component,
                   vertices=len(mesh["vertices"]), faces=len(mesh["faces"]),
                   seconds=perf_counter()-start)
    (output / "fusion.json").write_text(json.dumps(dict(summary, frames=stats), indent=2) + "\n",
                                        encoding="utf-8")
    print(json.dumps(summary), flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("depths", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--voxel-size", required=True, type=float, help="Pitch in camera-world units")
    parser.add_argument("--min-views", type=int, default=2)
    parser.add_argument("--min-confidence", type=float, default=0.1)
    parser.add_argument("--truncation", type=int, default=3, help="Kernel support radius in voxels")
    parser.add_argument("--min-component", type=int, default=80, help="Minimum triangles per component")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent CPU map and block workers")
    args = parser.parse_args(argv)
    try:
        fuse(args.scene, args.depths, args.out, voxel_size=args.voxel_size, min_views=args.min_views,
             min_confidence=args.min_confidence, truncation=args.truncation,
             min_component=args.min_component, workers=args.workers)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
