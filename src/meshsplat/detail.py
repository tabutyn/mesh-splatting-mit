"""Recover signed edge curvature from calibrated multi-view image patches.

Match three material patches (both ends of an edge and its middle) across
several camera baselines. Differencing their normal depths removes common
registration error and slope. Coarse stereo maps only gate visibility.
An unresolved edge is left exactly at its linear midpoint.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageFilter

from .colmap import asset_path, read_scene
from .core import Camera

# Camera rows: world center, row-major K R, minimum of fx, fy.
# Layout rows: offset, width, height in the luma and depth buffers respectively.
# Store masked photos as bytes. 0 means invalid, 1..255 cover black to white.
_PATCH = np.array([(x, y) for y in range(-2, 3) for x in range(-2, 3)
                   if abs(x) + abs(y) <= 2], dtype=np.float32)
_STEPS = np.arange(-4, 5, dtype=np.float32)
_REASONS = ("visibility", "resolution", "ambiguous", "disagreement", "supported")


@dataclass
class _Bank:
    cameras: np.ndarray
    layout: np.ndarray
    luma: object
    depth: object
    names: tuple
    inputs: list
    min_confidence: float
    ready: np.ndarray
    depth_bounds: np.ndarray
    scratch: object = None

    def read(self, i):
        start, w, h, first, dw, dh = self.layout[i]
        if self.ready[i]:
            return self.luma[start:start+w*h], self.depth[first:first+dw*dh]
        path, source, native = self.inputs[i]
        image = _sample_image(*_raster_paths(*source), (int(w), int(h)), native).ravel()
        with np.load(path, allow_pickle=False) as data:
            if str(data["name"].item()) != self.names[i]:
                raise ValueError(f"Incorrect depth camera for {path.name}")
            z = np.asarray(data["depth"], dtype=np.float32)
            conf = np.asarray(data["confidence"], dtype=np.float32)
        if conf.shape != z.shape or z.shape != (dh, dw):
            raise ValueError(f"Incorrect depth/confidence dimensions for {path.name}")
        valid = ((z > 0) & np.isfinite(z) & (conf >= self.min_confidence) &
                 (conf > 0) & (conf <= 1))
        depth = np.where(valid, z, 0).ravel()
        # Use actual, confidence-filtered samples for subsequent culling.
        # A camera with no valid depths can never contribute a match.
        self.depth_bounds[i] = (np.min(z, where=valid, initial=np.inf),
                                np.max(z, where=valid, initial=0.))
        if self.luma is not None:
            self.luma[start:start+image.size] = image
            self.depth[first:first+depth.size] = depth
            self.ready[i] = True
        return image, depth

    def close(self):
        if self.scratch is not None:
            # Closing file-backed arrays explicitly matters on Windows.
            for data in (self.luma, self.depth):
                data._mmap.close()
            self.scratch.cleanup()
            self.scratch = None
        self.luma = self.depth = None


def _raster_paths(root, name, masks):
    image = asset_path(root / "images", name)
    mask = None
    if masks and (root / "masks").is_dir():
        mask = asset_path(root / "masks", name)
        if not mask.is_file():
            mask = asset_path(root / "masks", name + ".png")
    return image, mask


def _sample_image(path, mask, size, native):
    with Image.open(path) as im:
        if im.size != native:
            raise ValueError(f"Inconsistent camera and photo dimensions for {path.name}")
        # Suppress aliasing before sampling tangent patches 1.5 pixels apart.
        gray = im.convert("L").resize(size, Image.Resampling.LANCZOS)
        g = np.asarray(gray.filter(ImageFilter.GaussianBlur(.8)))
    g = np.maximum(g, 1)
    if mask is not None:
        with Image.open(mask) as im:
            if im.size != native:
                raise ValueError(f"Inconsistent mask dimensions for {mask.name}")
            valid = np.asarray(im.convert("L").resize(size, Image.Resampling.NEAREST)) > 0
        g[~valid] = 0
    return g


def _load_bank(scene, depths, backend, cache, max_image_size, min_confidence, photo_root):
    """Stream one photo at a time into packed arrays. Never stage a full RGB scene."""
    frames, _ = read_scene(scene, with_points=False)
    lookup = {frame.name: frame.camera for frame in frames}
    info = depths / "depths.json"
    manifest = json.loads(info.read_text(encoding="utf-8")) if info.is_file() else {}
    listed = {r["file"]: r for r in manifest.get("frames", []) if "file" in r}
    cameras, layout, inputs, names = [], [], [], []
    seen = set()
    total = pixels = 0
    for path in sorted(depths.glob("*.npz")):
        # The sweep manifest avoids loading every full depth archive in a
        # scene to rank a small region. Verify each camera name when staged.
        row = listed.get(path.name)
        if row and "max_side" in manifest and row["name"] in lookup:
            name = row["name"]
            depth_camera = lookup[name].resized(manifest["max_side"])
            dh, dw = depth_camera.height, depth_camera.width
            if dh*dw != row["pixels"]:
                raise ValueError(f"Invalid depth size for {name}")
        else:
            with np.load(path, allow_pickle=False) as data:
                name = str(data["name"].item())
                depth = data["depth"]
                if depth.ndim != 2 or min(depth.shape) < 2:
                    raise ValueError(f"Expected a 2D depth map for {name}")
                dh, dw = depth.shape
        if name in seen or name not in lookup:
            raise ValueError(f"Unknown or duplicated camera {name}")
        seen.add(name)
        names.append(name)
        original = lookup[name]
        source = photo_root or scene, name, manifest.get("use_masks", True)
        native = original.width, original.height
        full = original
        if photo_root is not None:
            image, mask = _raster_paths(*source)
            if source[2] and (scene / "masks").is_dir() and mask is None:
                raise ValueError("Alternate photos require their corresponding masks")
            with Image.open(image) as im:
                native = im.size
            sx, sy = native[0]/original.width, native[1]/original.height
            if abs(sx-sy)*min(original.width, original.height) > 1.:
                raise ValueError(f"Alternate photo aspect ratio mismatch for {name}")
            full = Camera(*native, original.fx*sx, original.fy*sy, original.cx*sx,
                          original.cy*sy, original.rotation, original.translation)
        c = full.resized(max_image_size)
        if min(c.width, c.height) < 2:
            raise ValueError("Detail matching needs images at least 2x2")
        if abs(dw / original.width * original.height - dh) > max(1., original.height / original.width):
            raise ValueError(f"Invalid depth map aspect ratio for {name}")
        cameras.append(np.r_[c.center, (c.intrinsics @ c.rotation).ravel(), min(c.fx, c.fy)])
        layout.append((total, c.width, c.height, pixels, dw, dh))
        inputs.append((path, source, native))
        total += c.width * c.height
        pixels += dw * dh
    if "frames" in manifest and {f["name"] for f in manifest["frames"]} != seen:
        raise ValueError("Incomplete depth map directory")
    if not inputs:
        raise ValueError("No calibrated depth maps to match")
    scratch = None
    if cache is not None:
        Path(cache).mkdir(parents=True, exist_ok=True)
        scratch = TemporaryDirectory(dir=cache, prefix="photo-detail-")

    def allocate(name, size, dtype):
        if scratch is not None:
            return np.memmap(Path(scratch.name) / name, dtype=dtype, mode="w+", shape=size)
        return np.empty(size, dtype=dtype) if backend == "cpu" else None

    bank = _Bank(np.array(cameras, dtype=np.float32), np.array(layout, dtype=np.int64),
                 allocate("luma", total, np.uint8), allocate("depth", pixels, np.float32),
                 tuple(names), inputs, min_confidence, np.zeros(len(inputs), bool),
                 np.tile([0., np.inf], (len(inputs), 1)), scratch)
    try:
        if backend == "cpu":
            for i in range(len(inputs)):
                bank.read(i)
        return bank
    except BaseException:
        bank.close()
        raise


class _DeviceBank:
    """LRU slots limit device storage without changing the set of views tested."""

    @staticmethod
    def slot_shape(bank):
        return (int(np.prod(bank.layout[:, 1:3], axis=1).max()),
                int(np.prod(bank.layout[:, 4:6], axis=1).max()))

    def __init__(self, bank, budget):
        from .cuda import cupy
        cp = cupy()
        self.bank = bank
        self.layout = bank.layout.copy()
        self.luma_size, self.depth_size = self.slot_shape(bank)
        size = self.luma_size + 4*self.depth_size
        self.capacity = min(len(self.layout), budget // size)
        if self.capacity < min(3, len(self.layout)):
            raise ValueError("Increase the camera budget to fit three photos and depth maps")
        self.luma = cp.empty(self.capacity*self.luma_size, cp.uint8)
        self.depth = cp.empty(self.capacity*self.depth_size, cp.float32)
        self.cameras = cp.asarray(bank.cameras)
        self.on_device = cp.empty(self.layout.shape, dtype=cp.int64)
        self.slot = np.full(len(self.layout), -1, np.int32)
        self.occupant = np.full(self.capacity, -1, np.int32)
        self.age = np.zeros(self.capacity, np.int64)
        self.tick = self.loads = 0

    def _load(self, ids):
        if len(ids) < 3 or self.bank.ready[ids].all():
            for i in ids:
                yield self.bank.read(i)
            return
        # A fixed number of in-flight decodes keeps the host memory bounded.
        with ThreadPoolExecutor(max_workers=3) as pool:
            for start in range(0, len(ids), 3):
                yield from pool.map(self.bank.read, ids[start:start+3])

    def stage(self, ids):
        self.tick += 1
        existing = self.slot[ids]
        self.age[existing[existing >= 0]] = self.tick
        missing = ids[existing < 0]
        if len(missing):
            # Slots used by this batch are the most recent and cannot be evicted.
            oldest = np.argsort(self.age)[:len(missing)]
            for i, slot, (image, z) in zip(missing, oldest, self._load(missing), strict=True):
                old = self.occupant[slot]
                if old >= 0:
                    self.slot[old] = -1
                start, first = int(slot)*self.luma_size, int(slot)*self.depth_size
                self.luma[start:start+image.size].set(image)
                self.depth[first:first+z.size].set(z)
                self.layout[i, 0], self.layout[i, 3] = start, first
                self.occupant[slot], self.slot[i], self.age[slot] = i, slot, self.tick
                self.loads += 1
            self.on_device.set(self.layout)
        return self.cameras, self.on_device, self.luma, self.depth


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-20)


def _frusta(bank, points):
    """Cull cameras only when the entire batch misses a frustum half-space."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    centers = bank.cameras[:, :3]
    t = bank.cameras[:, 3:12].reshape(-1, 3, 3)
    right = bank.layout[:, 1:3, None] * t[:, 2:3] - t[:, :2]
    planes = np.concatenate((t, right), axis=1)
    span = (hi - lo) / 2
    center = _dot(planes, ((lo + hi) / 2 - centers)[:, None])
    radius = _dot(np.abs(planes), span)
    upper = center + radius
    lower_z = center[:, 2] - radius[:, 2]
    near, far = bank.depth_bounds.T
    overlap = (upper[:, 2]*1.02 >= near-1.e-5) & (lower_z*.98 <= far+1.e-5)
    return np.flatnonzero((upper >= -1.e-5).all(axis=1) & overlap).astype(np.int32)


def _choose(bank, points, normal, indices, width, *, exclude=None):
    """Greedy high-resolution anchor and angularly distinct triangulating baselines."""
    pick = np.full((len(points), width), -1, np.int32)
    rays = np.zeros((len(points), width, 3), np.float32)
    if exclude is not None:
        # Reject the failed primary and its neighbors from *both* roles.
        # A second photo from the same optical center is not a new baseline.
        blocked = _unit(points-bank.cameras[exclude, :3])
        blocked[exclude < 0] = 0
    for column in range(width):
        top = np.zeros(len(points), np.float32)
        for i in indices:
            c = bank.cameras[i]
            first, w, h, start, dw, dh = bank.layout[i]
            viewing = points - c[:3]
            u, v, z = (viewing @ c[3:12].reshape(3, 3).T).T
            ids = np.flatnonzero((z > 0) & (u > 3*z) & (v > 3*z) &
                                 (u < (w-3)*z) & (v < (h-3)*z))
            if not len(ids):
                continue
            depth = z[ids]
            x, y = u[ids]/depth, v[ids]/depth
            measured = bank.depth[start + (y*(dh/h)).astype(int)*dw + (x*(dw/w)).astype(int)]
            valid = ((measured > 0) & (np.abs(measured-depth) <= .02*depth) &
                     (bank.luma[first + y.astype(int)*w + x.astype(int)] > 0))
            direction = _unit(viewing[ids])
            if exclude is not None:
                valid &= _dot(direction, blocked[ids]) < .9975
            cosine = -_dot(normal[ids], direction)
            valid &= cosine > .24
            score = cosine**2 * c[12] / depth
            if column:
                angle = _dot(direction, rays[ids, 0])
                valid &= (angle > .70) & (angle < .9975) & (pick[ids, 0] >= 0)
                score *= np.minimum(1., (1.-angle)*25) * np.minimum(1., (angle-.70)*5)
            if column >= 2:
                valid &= pick[ids, column-1] >= 0
                for other in range(1, column):
                    valid &= _dot(direction, rays[ids, other]) < .9985
            take = valid & (score > top[ids])
            rows = ids[take]
            top[rows], pick[rows, column], rays[rows, column] = score[take], i, direction[take]
    return pick


def _bilinear(bank, ids, coords):
    """Subpixel intensity. Any masked/out-of-image tap invalidates a match."""
    layout = bank.layout[ids]
    first, width, height = (layout[:, k, None] for k in range(3))
    x, y = coords[..., 0] - .5, coords[..., 1] - .5
    valid = (x >= 0) & (y >= 0) & (x < width-1) & (y < height-1)
    ix, iy = np.where(valid, x, 0).astype(np.int64), np.where(valid, y, 0).astype(np.int64)
    base = first + iy*width + ix
    dx, dy = x-ix, y-iy
    a, b, c, d = [bank.luma[j] for j in (base, base+1, base+width, base+width+1)]
    valid &= (a > 0) & (b > 0) & (c > 0) & (d > 0)
    gray = (a*(1-dx) + b*dx)*(1-dy) + (c*(1-dx) + d*dx)*dy
    return gray.astype(np.float32), valid.all(axis=1)


def _patches(bank, ids, points):
    cam = bank.cameras[ids]
    p = points - cam[:, None, :3]
    h = np.einsum("npj,nij->npi", p, cam[:, 3:12].reshape(-1, 3, 3))
    gray, good = _bilinear(bank, ids, h[:, :, :2]/np.maximum(h[:, :, 2:], 1.e-12))
    good &= np.all(h[:, :, 2] > 0, axis=1)
    mean = np.mean(gray, axis=1, keepdims=True)
    diff = gray-mean
    energy = _dot(diff, diff)
    good &= energy > len(_PATCH)*2.5**2
    return diff/np.sqrt(np.maximum(energy[:, None], 1.e-6)), good


def _measure(bank, selected, endpoints, normal, length):
    """Independent inverse warps for each of three patches, in edge units."""
    a, b = endpoints.transpose(1, 0, 2)
    mid = (a+b)*.5
    ref = bank.cameras[selected[:, 0]]
    eye = ref[:, :3]
    spacing = 1.5*_dot(mid-eye, ref[:, 9:12])/ref[:, 12]
    along = _unit(np.cross(normal, b-a))
    across = np.cross(normal, along)
    tangent = (along[:, None, :]*_PATCH[None, :, :1] +
               across[:, None, :]*_PATCH[None, :, 1:])*spacing[:, None, None]
    result = np.full((len(mid), selected.shape[1]-1, 3), np.nan, np.float32)
    # A fixed primary pixel follows a ray as the normal depth changes.
    for j, anchor in enumerate((a, mid, b)):
        points = anchor[:, None, :]+tangent
        primary, ok = _patches(bank, selected[:, 0], points)
        cosine = _dot(anchor-eye, normal)
        slopes = (points-eye[:, None])*(length/np.minimum(cosine, -1.e-10))[:, None, None]
        for k in range(selected.shape[1]-1):
            ids = selected[:, k+1]
            if (ids < 0).all():
                break
            costs = np.full((len(mid), len(_STEPS)), -2., np.float32)
            for col, delta in enumerate(_STEPS*.18):
                samples, valid = _patches(bank, ids, points+slopes*delta)
                good = valid & ok & (ids >= 0)
                costs[good, col] = _dot(primary[good], samples[good])
            winner = costs.argmax(axis=1)
            row = np.arange(len(mid))
            peak = costs[row, winner]
            left = costs[row, np.maximum(winner-1, 0)]
            right = costs[row, np.minimum(winner+1, len(_STEPS)-1)]
            curvature = 2*peak-left-right
            fit = ((winner > 0) & (winner < len(_STEPS)-1) & (left > -1.1) &
                   (right > -1.1) & (peak > .71) & (curvature > .002))
            alternative = np.where(np.abs(np.arange(len(_STEPS))-winner[:, None]) > 1,
                                   costs, -2.).max(axis=1)
            fit &= (alternative > -1.1) & (peak-alternative > .003)
            shift = .5*(right-left)/np.maximum(curvature, 1.e-8)
            delta = (.18*(winner-4+shift.clip(-.5, .5))).astype(np.float32)
            # Refine on a 3x finer grid to reduce parabolic peak bias on
            # well-resolved edges. Do not extrapolate past either neighbor.
            fine = np.empty((3, len(mid)), np.float32)
            for q, fine_step in enumerate((-.06, 0., .06)):
                samples, valid = _patches(bank, ids, points+slopes*(delta+fine_step)[:, None, None])
                fine[q] = np.where(valid, _dot(primary, samples), -2)
            left, peak, right = fine
            curve = 2*peak-left-right
            sharp = (left > -1.1) & (right > -1.1) & (peak > .71) & (curve > .00025)
            adjust = .5*(right-left)/np.maximum(curve, 1.e-8)
            delta += np.where(sharp, .06*adjust.clip(-1., 1.), 0.)
            result[fit, k, j] = delta[fit]
    return result


def _estimate(result):
    """Median consensus at three positions, with independent noise estimates."""
    measured = np.isfinite(result)
    count = measured.sum(axis=1)
    ordered = np.sort(result, axis=1)

    def rank(index):
        return np.take_along_axis(ordered, index[:, None], axis=1)[:, 0]

    median = .5*(rank(count//2) + rank(np.maximum(0, count-1)//2))
    inlier = measured & (np.abs(result-median[:, None]) <= .11)
    k = inlier.sum(axis=1)
    den = np.maximum(1, k)
    mean = np.where(inlier, result, 0).sum(axis=1) / den
    residual = np.where(inlier, result-mean[:, None], 0)
    variance = np.square(residual).sum(axis=1) / (den*np.maximum(1, k-1))
    delta = mean[:, 1] - .5*(mean[:, 0]+mean[:, 2])
    sigma = np.sqrt(variance[:, 1]+.25*(variance[:, 0]+variance[:, 2]))

    # At every sample require two agreeing baselines and a majority among
    # confident matches. At least one support must span the entire edge.
    enough = (count >= 2).all(axis=1)
    consensus = ((k >= 2) & (2*k > count)).all(axis=1)
    shared = inlier.all(axis=2).any(axis=1)
    supported = consensus & shared & (sigma <= .075) & (np.abs(delta) <= .24)
    reason = np.where(supported, 4, np.where(enough, 3, 2)).astype(np.uint8)
    return delta, sigma, reason


def _combine(result, length):
    """Shrink uncertain estimates, preserving reliable curved or planar patches."""
    delta, sigma, reason = _estimate(result)
    noise = np.maximum(.025, 1.5*sigma)
    move = (reason == 4) & (np.abs(delta) >= noise)
    # Variance weighting relative to the linear midpoint prevents a marginal
    # fit from turning into a full-strength correction.
    gain = delta**2 / (delta**2 + noise**2)
    return np.where(move, gain*delta*length, 0.), reason


def _paired_curvature(matches, length, stats):
    """Estimate curvature before pooling views to cancel per-baseline offsets.

    In one baseline a registration offset and a linear depth trend cancel
    exactly in the second difference. Never splice together partial triples.
    """
    curvature = matches[:, :, 1] - .5*(matches[:, :, 0] + matches[:, :, 2])
    complete = np.isfinite(curvature).sum(axis=1)
    rows = np.flatnonzero(complete >= 2)
    stats[:2] += (len(length), len(rows))
    if not len(rows):
        return rows, np.empty(0)
    values = curvature[rows]
    ordered = np.sort(values, axis=1)
    count = complete[rows]
    index = np.arange(len(rows))
    middle = .5*(ordered[index, count//2] + ordered[index, (count-1)//2])
    inliers = np.abs(values-middle[:, None]) <= .06
    k = inliers.sum(axis=1)
    mean = np.where(inliers, values, 0.).sum(axis=1)/np.maximum(k, 1)
    valid = (k >= 2) & (2*k > count) & (np.abs(mean) <= .22)
    # A majority of full profiles must agree, even on a measured zero.
    # The estimates share a reference camera. Apply a conservative gain
    # rather than treating a tight cluster as independent absolute depths.
    residual = np.where(inliers, values-mean[:, None], 0.)
    sigma = np.sqrt(_dot(residual, residual)/np.maximum(k*(k-1), 1))
    move = np.abs(mean) >= np.maximum(.035, 2*sigma)
    ids = rows[valid]
    offsets = .5*np.where(move, mean, 0.)[valid]*length[ids]
    stats[2:] += (len(ids), np.count_nonzero(offsets))
    return ids, offsets


def _resolve(matches, length, choice, extend, extra, weight=1., paired=None, midpoint=None):
    """Try unused ranked baselines once, preserving every supported estimate."""
    offsets, reason = _combine(matches, length)
    first = matches.shape[1] + 1  # include the primary camera
    # Preserve both the strict pass and the expanded pass, including their
    # measured zeros. Use at most one paired vote per selected baseline.
    unresolved = reason != 4
    rows = (np.flatnonzero(unresolved & (choice[:, first] >= 0))
            if first < choice.shape[1] else np.empty(0, int))
    profiles = matches
    if len(rows):
        # Each observation has one slot. In particular, a weak original
        # match never gets two votes by being used in both passes.
        tail = extend(rows)
        combined = np.concatenate((matches[rows], tail), axis=1)
        offsets[rows], reason[rows] = _combine(combined, length[rows])
        offsets[rows] *= weight
        extra += (len(rows), np.count_nonzero(choice[rows, first:] >= 0),
                  np.count_nonzero(reason[rows] == 4), np.count_nonzero(offsets[rows]))
        if paired is not None or midpoint is not None:
            profiles = np.full((len(matches), choice.shape[1]-1, 3), np.nan, matches.dtype)
            profiles[:, :first-1] = matches
            profiles[rows, first-1:] = tail
    if paired is not None:
        pending = np.flatnonzero(reason != 4)
        selected, delta = _paired_curvature(profiles[pending], length[pending], paired)
        accepted = pending[selected]
        offsets[accepted] = delta
        reason[accepted] = 4
    if midpoint is not None:
        # Save proposals only. A full three-point measurement at a different
        # scale or from another reference still has priority over these.
        pending = np.flatnonzero(reason != 4)
        if len(pending):
            from .midpoint import recover_midpoints

            selected, delta = recover_midpoints(profiles[pending], length[pending],
                                                np.zeros(3, dtype=np.int64))
            midpoint(pending[selected], delta)
    return offsets, reason


def _cpu(bank, endpoints, normals, length, indices, width, primary, extra, weight, paired,
         *, anchors=None, exclude=None, candidates=None):
    middle = endpoints.mean(axis=1)
    choice = _choose(bank, middle, normals, indices, width, exclude=exclude)
    if anchors is not None:
        anchors[:] = choice[:, 0]
    displacement = np.zeros(len(length), np.float32)
    reason = np.zeros(len(length), np.uint8)
    usable = np.flatnonzero(choice[:, 2] >= 0)
    pitch = bank.cameras[choice[usable, 0]]
    z = _dot(middle[usable]-pitch[:, :3], pitch[:, 9:12])
    good = ((length[usable]*pitch[:, 12] >= 2.0*z) &
            (np.abs(_dot(_unit(endpoints[usable, 1]-endpoints[usable, 0]), normals[usable])) < .65))
    reason[usable] = 1
    usable = usable[good]
    for i in range(0, len(usable), 1024):
        keep = usable[i:i+1024]
        matches = _measure(bank, choice[keep, :primary], endpoints[keep], normals[keep], length[keep])

        def extend(rows):
            idx = keep[rows]
            partners = np.column_stack((choice[idx, 0], choice[idx, primary:]))
            return _measure(bank, partners, endpoints[idx], normals[idx], length[idx])

        def save(rows, values):
            candidates[keep[rows]] = values

        displacement[keep], reason[keep] = _resolve(
            matches, length[keep], choice[keep], extend, extra, weight, paired,
            save if candidates is not None else None)
    return displacement, reason


@lru_cache(maxsize=1)
def _module():
    from .cuda import cupy
    return cupy().RawModule(code=Path(__file__).with_suffix(".cu").read_text(encoding="utf-8"))


class PhotoDetail:
    """Callable edge displacement provider, in the output mesh's length units.

    Construct with from_scene(). Close the provider after the last batch, or
    use it as a context manager. Each invocation is independent of edge order.
    """

    def __init__(self, bank, scale, offset, backend, camera_budget, max_views,
                 fallback_views=None, fallback_weight=1., paired_curvature=False,
                 alternate_primary=False, midpoint_consensus=False):
        self._bank = bank
        self.names = bank.names
        self.max_views = max_views
        self.fallback_views = fallback_views
        self.fallback_weight = fallback_weight
        self.paired_curvature = paired_curvature
        self.alternate_primary = alternate_primary
        self.midpoint_consensus = midpoint_consensus
        self.scale = scale
        self.offset = offset
        self.backend = backend
        self._counts = {}
        self._alternate_counts = {}
        self._midpoint_counts = {}
        self._higher = None
        self._device = _DeviceBank(bank, camera_budget) if backend == "cuda" else None

    @classmethod
    def from_scene(cls, scene, depths, *, scale=1., offset=(0., 0., 0.), backend="cpu",
                   cache=None, max_image_size=None, min_confidence=.10, camera_budget=320 << 20,
                   max_views=7, photo_root=None, fallback_views=None, fallback_weight=1.,
                   paired_curvature=False, fallback_photo_root=None, fallback_image_size=None,
                   alternate_primary=False, midpoint_consensus=False):
        """Load calibrated photos and named camera-Z maps in a bounded working set.

        endpoints = training_coordinates * scale + offset. An optional cache
        directory holds temporary memory-mapped photo and depth buffers. CUDA
        stages views on demand, with camera_budget expressed in bytes.
        Optional fallback_views is a larger total camera count for an edge
        whose first max_views cameras do not yield a supported measurement.
        fallback_weight scales only newly recovered displacements.
        paired_curvature attempts a separate consensus on complete
        per-baseline second differences for still unresolved edges.
        fallback_photo_root provides higher-resolution versions of the same
        views. Only unresolved edges enter this independent second search.
        alternate_primary retries unresolved edges once at the finest scale,
        removing the failed reference direction before selecting new cameras.
        midpoint_consensus considers direct midpoint estimates only after
        every enabled full-profile attempt has failed.
        """
        scale, offset = float(scale), np.asarray(offset, dtype=float)
        if backend not in ("cpu", "cuda"):
            raise ValueError("Expected cpu or cuda backend")
        if scale <= 0 or not np.isfinite(scale) or offset.shape != (3,) or not np.isfinite(offset).all():
            raise ValueError("Expected a finite positive scale and XYZ offset")
        if not 0 <= min_confidence <= 1:
            raise ValueError("Expected confidence in [0,1]")
        if max_image_size is not None and (not isinstance(max_image_size, int) or max_image_size < 2):
            raise ValueError("Expected a maximum photo size of at least 2")
        if not isinstance(max_views, int) or max_views < 3:
            raise ValueError("Use at least three views for edge detail")
        if fallback_views is not None and (not isinstance(fallback_views, int) or
                                           fallback_views <= max_views):
            raise ValueError("Expected fallback_views greater than max_views")
        if (not isinstance(fallback_weight, (int, float, np.floating)) or
                isinstance(fallback_weight, bool) or not 0 < fallback_weight <= 1):
            raise ValueError("Expected fallback_weight in (0, 1]")
        if fallback_views is None and fallback_weight != 1:
            raise ValueError("A nondefault fallback_weight requires fallback_views")
        if not isinstance(paired_curvature, bool):
            raise ValueError("Expected a boolean paired_curvature")
        if not isinstance(alternate_primary, bool):
            raise ValueError("Expected a boolean alternate_primary")
        if not isinstance(midpoint_consensus, bool):
            raise ValueError("Expected a boolean midpoint_consensus")
        if fallback_image_size is not None and (fallback_photo_root is None or
                not isinstance(fallback_image_size, int) or fallback_image_size < 2):
            raise ValueError("A fallback image size >= 2 requires a fallback photo root")
        if not isinstance(camera_budget, int) or camera_budget <= 0:
            raise ValueError("Expected a positive camera budget in bytes")
        photos = Path(photo_root) if photo_root is not None else None
        bank = _load_bank(Path(scene), Path(depths), backend, cache, max_image_size,
                          min_confidence, photos)
        higher = None
        try:
            if fallback_photo_root is not None:
                higher = _load_bank(Path(scene), Path(depths), backend, cache, fallback_image_size,
                                    min_confidence, Path(fallback_photo_root))
                if (higher.names != bank.names or
                        np.any(higher.layout[:, 1:3] <= bank.layout[:, 1:3])):
                    raise ValueError("Fallback photos must have higher resolution for every camera")
                # Share the requested camera budget. Both banks can keep
                # their own cached frames across consecutive spatial tiles.
                w, z = _DeviceBank.slot_shape(bank)
                h, d = _DeviceBank.slot_shape(higher)
                primary_bytes = camera_budget * (w+4*z) // (w+h+4*(z+d))
            else:
                primary_bytes = camera_budget
            args = (max_views, fallback_views, float(fallback_weight), paired_curvature,
                    alternate_primary, midpoint_consensus)
            field = cls(bank, scale, offset, backend, primary_bytes, *args)
            if higher is not None:
                field._higher = PhotoDetail(higher, scale, offset, backend,
                                            camera_budget-primary_bytes, *args)
            return field
        except BaseException:
            bank.close()
            if higher is not None:
                higher.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if self._higher is not None:
            self._higher.close()
        if self._bank is not None:
            self._bank.close()
            self._bank = self._device = None

    def stats(self):
        """Counts distinguish measured planar edges from interpolated fallbacks."""
        report = {}
        for level, row in self._counts.items():
            n = int(row[:5].sum())
            measured = int(row[4])
            report[str(level)] = dict(zip(_REASONS, map(int, row[:5])), edges=n,
                                      inferred=n-measured, moved=int(row[5]),
                                      support_fraction=measured/max(n, 1),
                                      mean_absolute_offset=row[6]/max(measured, 1))
            if self.fallback_views is not None:
                report[str(level)]["fallback"] = dict(
                    edges=int(row[7]), additional_baselines=int(row[8]),
                    supported=int(row[9]), moved=int(row[10]))
            if self.paired_curvature:
                report[str(level)]["paired_curvature"] = dict(
                    edges=int(row[11]), two_complete=int(row[12]),
                    supported=int(row[13]), moved=int(row[14]))
            if self._higher is not None:
                high = self._higher._counts.get(level)
                report[str(level)]["higher_resolution"] = dict(
                    edges=int(high[:5].sum()) if high is not None else 0,
                    supported=int(high[4]) if high is not None else 0,
                    moved=int(high[5]) if high is not None else 0)
            if self.alternate_primary:
                provider = self._higher if self._higher is not None else self
                counts = provider._alternate_counts.get(level, (0, 0, 0, 0))
                report[str(level)]["alternate_primary"] = dict(
                    zip(("edges", "eligible", "supported", "moved"), map(int, counts)))
            if self.midpoint_consensus:
                counts = self._midpoint_counts.get(level, (0, 0, 0))
                report[str(level)]["midpoint_consensus"] = dict(
                    zip(("pending", "selected", "moved"), map(int, counts)))
        return report

    def cameras(self, points, normals):
        """Rank depth- and mask-consistent views for each output-space sample.

        Rows contain a high-resolution anchor and two angularly diverse stereo
        partners. Entries index self.names, with -1 for absent matches. This
        coarse visibility test can precede a finer mesh z-buffer for texturing.
        """
        if self._bank is None:
            raise RuntimeError("Photo detail provider is closed")
        pts = np.asarray(points, dtype=float)
        norm = np.asarray(normals, dtype=float)
        if (pts.ndim != 2 or pts.shape[1] != 3 or pts.shape != norm.shape or
                not np.isfinite(pts).all() or not np.isfinite(norm).all()):
            raise ValueError("Expected finite points and normals [N,3]")
        pts = np.ascontiguousarray((pts-self.offset)/self.scale, dtype=np.float32)
        norm = np.ascontiguousarray(_unit(norm), dtype=np.float32)
        chosen = np.full((len(pts), 3), -1, np.int32)
        for start in range(0, len(pts), 65536):
            batch = slice(start, start+65536)
            segment = pts[batch]
            indices = _frusta(self._bank, segment)
            if not len(indices):
                continue
            if self.backend == "cuda":
                from .cuda import cupy
                cp = cupy()
                edges = cp.repeat(cp.asarray(segment), 2, axis=0)
                result, _ = self._select_cuda(edges, cp.asarray(norm[batch]), indices, 3)
                chosen[batch] = result.get()
            else:
                chosen[batch] = _choose(self._bank, segment, norm[batch], indices, 3)
        return chosen

    def __call__(self, level, endpoints, normals, *, ids=None):
        """Return signed scalar offsets and a bool support mask for one edge batch."""
        return self._evaluate(level, endpoints, normals, ids=ids)

    def _evaluate(self, level, endpoints, normals, *, ids=None, candidates=None):
        if self._bank is None:
            raise RuntimeError("Photo detail provider is closed")
        if not isinstance(level, (int, np.integer)) or level < 1:
            raise ValueError("Expected a positive subdivision level")
        edges = np.asarray(endpoints, dtype=float)
        normals = np.asarray(normals, dtype=float)
        if (edges.ndim != 3 or edges.shape[1:] != (2, 3) or normals.shape != (len(edges), 3)
                or not np.isfinite(edges).all() or not np.isfinite(normals).all()):
            raise ValueError("Expected finite endpoints [N,2,3] and normals [N,3]")
        if ids is not None and np.shape(ids) != (len(edges), 2):
            raise ValueError("Expected [N,2] endpoint indices")
        world_edges, world_normals = edges, normals
        # Canonical order removes orientation-dependent rounding on shared edges.
        edges = np.ascontiguousarray((edges-self.offset)/self.scale, dtype=np.float32)
        delta = edges[:, 1]-edges[:, 0]
        flip = delta[np.arange(len(edges)), np.abs(delta).argmax(1)] < 0
        edges[flip] = edges[flip, ::-1]
        normals = np.ascontiguousarray(_unit(normals), dtype=np.float32)
        lengths = np.linalg.norm(delta, axis=1)
        offsets = np.zeros(len(edges), dtype=float)
        reason = np.zeros(len(edges), np.uint8)
        # A nested fine-scale evaluation only writes proposals back to the
        # caller. NaN denotes no proposal. A measured zero is a valid result.
        decide = self.midpoint_consensus and candidates is None
        if decide:
            candidates = np.full(len(edges), np.nan)
        # Bound the storage of the per-camera depth estimates even if the
        # caller requests substantially more views than the default.
        capacity = min(self.fallback_views or self.max_views, len(self.names))
        size = max(1, min(65536, 65536*7//capacity))
        extra = np.zeros(4, dtype=np.int64)
        paired = np.zeros(4, dtype=np.int64) if self.paired_curvature else None
        alternate = self.alternate_primary and self._higher is None
        if alternate:
            retry = self._alternate_counts.setdefault(int(level), np.zeros(4, dtype=np.int64))
        for start in range(0, len(edges), size):
            batch = slice(start, start+size)
            segment = edges[batch]
            views = _frusta(self._bank, segment.mean(axis=1))
            if len(views) < 3:
                continue
            match = self._cuda if self.backend == "cuda" else _cpu
            width = min(capacity, len(views))
            primary = min(self.max_views, width)
            anchors = np.empty(len(segment), np.int32) if alternate and len(views) >= 4 else None
            proposals = candidates[batch] if candidates is not None else None
            off, code = match(self._bank, segment, normals[batch], lengths[batch], views,
                              width, primary, extra, self.fallback_weight, paired, anchors=anchors,
                              candidates=proposals)
            if anchors is not None:
                # Start a fresh consensus with a different reference. Never
                # merge votes or re-estimate a supported zero. All existing
                # angular, mask, depth, resolution and matching gates apply.
                rows = np.flatnonzero((code != 4) & (anchors >= 0))
                if len(rows):
                    other = np.full(len(rows), np.nan) if proposals is not None else None
                    replacement, status = match(
                        self._bank, segment[rows], normals[batch][rows], lengths[batch][rows],
                        views, width, primary, np.zeros_like(extra), self.fallback_weight,
                        np.zeros_like(paired) if paired is not None else None,
                        exclude=anchors[rows], candidates=other)
                    if other is not None:
                        fill = ~np.isfinite(proposals[rows])
                        proposals[rows[fill]] = other[fill]
                    valid = status == 4
                    accepted = rows[valid]
                    off[accepted] = .5 * replacement[valid]
                    code[accepted] = 4
                    retry += (len(rows), np.count_nonzero(status >= 2), len(accepted),
                              np.count_nonzero(off[accepted]))
            reason[batch] = code
            offsets[batch] = off.astype(float)*self.scale
        if self._higher is not None:
            # A second scale has the same camera centers. Do not pool the
            # two sets of matches or count a single baseline twice.
            pending = np.flatnonzero(reason != 4)
            if len(pending):
                finer = np.full(len(pending), np.nan) if candidates is not None else None
                found, valid = self._higher._evaluate(
                    level, world_edges[pending], world_normals[pending], candidates=finer)
                accepted = pending[valid]
                offsets[accepted] = .5*found[valid]
                reason[accepted] = 4
                if finer is not None:
                    use = np.isfinite(finer)
                    candidates[pending[use]] = finer[use]
        if decide:
            pending = reason != 4
            selected = pending & np.isfinite(candidates)
            # Direct midpoint recovery already attenuates the correction.
            # Apply the output coordinate conversion exactly once.
            offsets[selected] = candidates[selected]*self.scale
            reason[selected] = 4
            total = self._midpoint_counts.setdefault(int(level), np.zeros(3, dtype=np.int64))
            total += (pending.sum(), selected.sum(), np.count_nonzero(offsets[selected]))
        counts = self._counts.setdefault(int(level), np.zeros(15, dtype=float))
        counts[:5] += np.bincount(reason, minlength=5)
        counts[5] += np.count_nonzero(offsets)
        counts[6] += np.abs(offsets).sum()
        counts[7:11] += extra
        if paired is not None:
            counts[11:] += paired
        return offsets, reason == 4

    def _select_cuda(self, e, nn, indices, width, *, exclude=None):
        """Iterate all candidates, even when the frustum exceeds the device cache."""
        from .cuda import cupy
        cp = cupy()
        n = len(nn)
        e = e.reshape(n, 2, 3)
        chosen = cp.full((n, width), -1, dtype=cp.int32)
        code = cp.zeros(n, dtype=cp.uint8)
        slots = min(self._device.capacity, 65535)
        # When the cameras cannot coexist on the GPU, stage the images once
        # and retain just their visibility. Cap this workspace at 32 MiB.
        batch = n if len(indices) <= slots else max(1, (32 << 20)//len(indices))
        ids = cp.asarray(indices)
        if exclude is not None:
            blocked = cp.ascontiguousarray(cp.asarray(exclude, dtype=cp.int32))
        for lo in range(0, n, batch):
            rows = slice(lo, min(n, lo+batch))
            count = rows.stop-lo
            blocks = (count+127)//128
            if len(indices) <= slots:
                views = self._device.stage(indices)
                visibility = np.uint64(0)
            else:
                visibility = cp.empty((len(indices), count), cp.uint8)
                for start in range(0, len(indices), slots):
                    candidates = indices[start:start+slots]
                    views = self._device.stage(candidates)
                    _module().get_function("cache_visibility")((blocks, len(candidates)), (128,), (
                        np.int32(count), e[rows], *views, np.int32(len(candidates)),
                        ids[start:], visibility[start:]))
            _module().get_function("select_views")((blocks,), (128,), (
                np.int32(count), e[rows], nn[rows], *views, np.int32(len(indices)), ids,
                chosen[rows], code[rows], visibility, np.int32(width),
                blocked[rows] if exclude is not None else np.uint64(0)))
            del visibility
        return chosen, code

    def _cuda(self, bank, edges, normals, lengths, indices, width, primary, extra, weight, paired,
              *, anchors=None, exclude=None, candidates=None):
        from .cuda import cupy
        cp = cupy()
        n = len(edges)
        e, nn = cp.asarray(edges), cp.asarray(normals)
        chosen, code = self._select_cuda(e, nn, indices, width, exclude=exclude)
        observed = cp.full((n, width-1, 3), cp.nan, dtype=cp.float32)
        reason = code.get()
        good = reason == 2
        host_ids = chosen.get()
        if anchors is not None:
            anchors[:] = host_ids[:, 0]
        self._measure_cuda(e, nn, chosen, code, observed, host_ids, good, 1, primary)
        matches = observed[:, :primary-1].get()[good]

        def save(rows, values):
            candidates[np.flatnonzero(good)[rows]] = values

        def extend(rows):
            active = np.flatnonzero(good)[rows]
            mask = np.zeros(n, bool)
            mask[active] = True
            # Keep the original row and column layout so no earlier match is
            # repeated or shifted when the extra views are staged.
            retry = cp.asarray(mask.astype(np.uint8)*2)
            self._measure_cuda(e, nn, chosen, retry, observed, host_ids, mask, primary, width)
            return observed[:, primary-1:].get()[active]

        offsets = np.zeros(n, dtype=np.float32)
        offsets[good], reason[good] = _resolve(
            matches, lengths[good], host_ids[good], extend, extra, weight, paired,
            save if candidates is not None else None)
        return offsets, reason

    def _measure_cuda(self, e, nn, chosen, code, observed, host_ids, good, first, last):
        n, width = chosen.shape
        # When very few views fit, the same edge can be matched in independent
        # groups of baselines. Retain the primary in each group.
        for col in range(first, last, self._device.capacity-1):
            stop = min(last, col+self._device.capacity-1)
            pending = [(0, n)]
            while pending:
                start, end = pending.pop()
                rows = slice(start, end)
                choice = host_ids[rows][good[rows]]
                cameras = np.unique(np.column_stack((choice[:, 0], choice[:, col:stop])))
                cameras = cameras[cameras >= 0]
                if len(cameras) < 2:
                    continue
                if len(cameras) > self._device.capacity:
                    middle = (start+end)//2
                    pending.extend([(middle, end), (start, middle)])
                    continue
                count = end-start
                work = count*(stop-col)*3
                views = self._device.stage(cameras)
                _module().get_function("measure")(((work+127)//128,), (128,), (
                    np.int32(count), e[rows], nn[rows], *views, chosen[rows], code[rows],
                    observed[rows], np.int32(width), np.int32(col), np.int32(stop)))
