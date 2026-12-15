"""Recover gaps by comparing calibrated image pairs on a reference ray grid.

The view that sees a gap most clearly need not be a useful stereo partner.
Instead of requiring it to be one endpoint, score *other* pairs on common
depth planes. The existing surface constrains the search and provides the
boundary conditions. All lengths below are relative to the projection.
"""

import argparse
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from .bake import mesh_fingerprint
from .colmap import read_scene, read_view
from .core import Mesh, View
from .fusion import _backproject
from .stereo import _transform


# Version 1 has four exclusive roles and one optional qualifier for anchors.
_VERTEX_FLAGS = dict(input=1, anchor=2, stereo_confirmed=4, inferred=8, shared_anchor=16)


@dataclass
class Search:
    depth: np.ndarray
    mask: np.ndarray
    prior: np.ndarray
    region: tuple
    unit: float


def project_depth(mesh, camera, backend="cpu"):
    if backend == "cuda":
        from .cuda import rasterize
    elif backend == "cpu":
        from .raster import rasterize
    else:
        raise ValueError("Unknown rendering backend")
    pixels, faces, bary = rasterize(mesh, camera)
    z = mesh.vertices @ camera.rotation[2] + camera.translation[2]
    depth = np.zeros((camera.height, camera.width))
    depth.flat[pixels] = np.einsum("ij,ij->i", bary, z[mesh.faces[faces]])
    return depth


def _intensity(image):
    return np.log1p(255 * image.mean(axis=2, dtype=np.float32))


def _contrast(image, size):
    mean = ndi.uniform_filter(image, size)
    std = np.sqrt(np.maximum(0, ndi.uniform_filter(image * image, size) - mean * mean))
    return mean, std


def _components(mask, minimum):
    label, _ = ndi.label(mask)
    sizes = np.bincount(label.ravel())
    return mask & (sizes[label] >= minimum)


def find_gaps(view, depth, min_pixels=32):
    """Locate textured, unprojected rays near the visible surface."""
    valid = np.ones_like(depth, bool) if view.mask is None else view.mask.copy()
    # A rejected pixel may still have a rasterized depth. It must not set
    # the search scale, attract a ray to the wrong rim, or constrain fitting.
    depth = np.where(valid & np.isfinite(depth) & (depth > 0), depth, 0.)
    if not np.any(depth > 0):
        return None
    dist, nearest = ndi.distance_transform_edt(depth <= 0, return_indices=True)
    intensity = _intensity(view.image)
    if view.mask is None:
        _, contrast = _contrast(intensity, 7)
    else:
        # Avoid a spurious contrast edge between foreground and masked RGB.
        x = np.where(valid, intensity, 0.)
        fraction = np.maximum(ndi.uniform_filter(valid.astype("f"), 7), 1e-6)
        mean = ndi.uniform_filter(x, 7) / fraction
        contrast = np.sqrt(np.maximum(0, ndi.uniform_filter(x*x, 7)/fraction - mean*mean))
    # A clipped background can have a large apparent gradient at a silhouette.
    # Trace saturated pixels from the frame border, leaving isolated highlights.
    bright = valid & (view.image.max(2) >= .98) & (view.image.mean(2) > .85) & (depth <= 0)
    edge = bright.copy()
    edge[1:-1, 1:-1] = False
    clipped = ndi.binary_propagation(edge, mask=bright)
    valid &= ~ndi.maximum_filter(clipped, 5)
    textured = (contrast > .022) & valid
    # Permit small low-texture intervals inside a textured area. An entirely
    # featureless background cannot extend the search by itself.
    textured = ndi.maximum_filter(textured, size=5)
    mask = valid & (dist > 0) & (dist < .2 * max(depth.shape)) & textured
    mask = _components(mask, min_pixels)
    if not mask.any():
        return None
    prior = depth[tuple(nearest)]
    region = ndi.find_objects(ndi.maximum_filter(mask, 17).astype(np.uint8))[0]
    unit = np.median(prior[mask]) / np.sqrt(view.camera.fx * view.camera.fy)
    return Search(depth, mask, prior, region, float(unit))


def select_pairs(camera, search, cameras, max_pairs=24):
    """Rank pairs by common footprint and triangulation angle at the gap."""
    y, x = np.nonzero(search.mask)
    sample = np.linspace(0, len(x)-1, min(len(x), 768), dtype=int)
    x, y = x[sample], y[sample]
    pts = _backproject(camera, y, x, search.prior[y, x])
    center = np.median(pts, axis=0)
    ray = camera.center - center
    ray /= np.linalg.norm(ray)
    candidates = []
    for i, c in enumerate(cameras):
        direction = c.center - center
        length = np.linalg.norm(direction)
        if length <= 0 or direction @ ray < .1 * length:
            continue
        u, v, z = c.project(pts).T
        hit = (z > 0) & (u >= 0) & (v >= 0) & (u < c.width*z) & (v < c.height*z)
        if hit.mean() >= .05:
            candidates.append((i, hit, direction/length))
    candidates.sort(key=lambda item: -item[1].sum())
    unique = []
    for candidate in candidates:
        # A rotating camera can contribute many nearly identical observations.
        # Counting them as independent depth evidence exaggerates confidence.
        if all(candidate[2] @ other[2] < np.cos(np.radians(.35)) for other in unique):
            unique.append(candidate)
        if len(unique) == 64:
            break
    ranked = []
    for (i, a, u), (j, b, v) in combinations(unique, 2):
        cos = u @ v
        if not np.cos(np.radians(32)) < cos < np.cos(np.radians(1.25)):
            continue
        fraction = np.count_nonzero(a & b) / len(pts)
        if fraction > .035:
            angle = np.degrees(np.arccos(cos))
            score = fraction * min(angle/6, 1) / (1 + (angle/22)**2)
            ranked.append((score, i, j))
    ranked.sort(reverse=True)
    return [(i, j) for _, i, j in ranked[:max_pairs]]


def priority(view, depth):
    """Fraction of the image occupied by nearby gaps, favoring long rims."""
    search = find_gaps(view, depth)
    if search is None:
        return 0.
    mask = search.mask
    nearby = ndi.distance_transform_edt(search.depth <= 0)
    extent = .07 * max(mask.shape)
    # Do not prioritize arbitrarily large unbounded backgrounds. The other
    # side of a visible silhouette is often not a missing object surface.
    weight = 1 / (1 + (nearby[mask]/extent)**2)
    return float(weight.sum() / mask.size)


def rank_views(scene, frames, mesh, max_side, backend, progress=None):
    scores = []
    for i, frame in enumerate(frames):
        view = read_view(scene, frame, max_side)
        z = project_depth(mesh, view.camera, backend)
        scores.append((priority(view, z), frame.name))
        if progress:
            progress(i+1, scores[-1])
    return sorted(scores, key=lambda item: (-item[0], item[1]))


def _sampler(camera, view, region, occlusion=None):
    y, x = np.mgrid[region]
    m = _transform(camera, view.camera)
    rays = np.stack((x+.5, y+.5, np.ones_like(y))).astype(np.float32)
    a = np.einsum("ij,jhw->ihw", m[:, :3], rays)
    b = m[:, 3, None, None]
    image = _intensity(view.image)
    mask = view.mask
    tolerance = max(.01, 3/min(view.camera.fx, view.camera.fy))
    if mask is not None:
        total = ndi.gaussian_filter(mask.astype("f"), .55)
        image = ndi.gaussian_filter(image * mask, .55) / np.maximum(total, 1e-6)
    else:
        image = ndi.gaussian_filter(image, .55)

    def warp(z):
        u, v, w = a + b / z
        inv = 1 / np.maximum(w, 1e-6)
        coords = (v*inv - .5, u*inv - .5)
        intens = ndi.map_coordinates(image, coords, order=1)
        inside = ((w > 0) & (coords[0] >= 0) & (coords[0] <= image.shape[0]-1)
                  & (coords[1] >= 0) & (coords[1] <= image.shape[1]-1))
        if mask is not None:
            valid = inside & (ndi.map_coordinates(mask, coords, order=1, output=np.float32) > .999)
        else:
            valid = inside
        seen = valid
        if occlusion is not None:
            sy, sx = np.divide(occlusion.shape, image.shape)
            xy = ((coords[0]+.5)*sy-.5, (coords[1]+.5)*sx-.5)
            nearer = ndi.map_coordinates(occlusion, xy, order=0, mode="nearest")
            seen = valid & ((nearer <= 0) | (w*z <= nearer*(1+tolerance)))
        return intens, inside, valid, seen
    return warp


def _correlate(a, b, valid, size):
    """Compute means, variances and covariance on the same valid taps."""
    def box(x):
        return ndi.uniform_filter(x, size, mode="constant")
    fraction = box(valid.astype("f"))
    n = np.maximum(fraction, 1e-5)
    a = np.where(valid, a, 0)
    b = np.where(valid, b, 0)
    x, y = box(a)/n, box(b)/n
    u, v = box(a*a)/n - x*x, box(b*b)/n - y*y
    ok = valid & (fraction >= .55) & (u > .018**2) & (v > .018**2)
    corr = (box(a*b)/n - x*y) / np.sqrt(np.maximum(u*v, 1e-9))
    return np.where(ok, np.minimum(corr, 1.), 0.)


def measure(camera, search, views, pairs, planes=96, window=9, *, visibility=None,
            volume_mib=512):
    """Sweep support pairs. Track agreement and silhouette votes separately."""
    if not 3 <= planes <= 1024 or not 3 <= window <= 51 or window % 2 == 0:
        raise ValueError("Expected 3–1024 planes and an odd window of size 3–51")
    if not pairs:
        raise ValueError("No stereo baseline covers the gap")
    if len(pairs) > 128:
        raise ValueError("Use at most 128 pairs")
    shape = (planes, *search.mask[search.region].shape)
    if volume_mib < 1 or 6 * int(np.prod(shape)) > volume_mib * 2**20:
        raise ValueError("Correlation volume exceeds budget. Lower max-side or planes, or increase volume-mib")
    load = views if callable(views) else views.__getitem__
    sample = {}
    for i in sorted({j for p in pairs for j in p}):
        view = load(i)
        depth = visibility(view.camera) if visibility else None
        sample[i] = _sampler(camera, view, search.region, depth)
        del view
    z = search.prior[search.mask]
    lo, hi = np.percentile(z, [2, 98])
    step = 1 / np.linspace(1/(lo*.94), 1/(hi*1.06), planes)
    scores = np.zeros(shape, np.float32)
    counts = np.zeros(shape, np.uint8)
    peaks = np.zeros(shape, np.uint8)
    floor = np.zeros(shape[1:], np.float32)
    passed = np.zeros_like(floor, bool)
    previous = {}
    # An in-frame transition from background to foreground constrains the
    # visual hull, even where another surface obscures a direct stereo view.
    outside = {i: np.zeros_like(passed) for i in sample}
    entry = {i: np.zeros_like(floor) for i in sample}
    for k, d in enumerate(step):
        warped = {}
        inside = np.zeros(shape[1:], np.uint16)
        votes = np.zeros(shape[1:], np.uint16)
        for i, warp in sample.items():
            image, in_view, valid, seen = warp(np.float32(d))
            inside += in_view
            votes += valid
            crossing = outside[i] & valid & (entry[i] == 0)
            entry[i][crossing] = d
            outside[i] = in_view & ~valid
            warped[i] = (image, seen)
        foreground = (inside >= 3) & (votes >= .8 * inside)
        if k:
            floor[foreground & ~passed] = d
        passed |= foreground
        for i, j in pairs:
            a, valid_a = warped[i]
            b, valid_b = warped[j]
            corr = _correlate(a, b, valid_a & valid_b, window)
            scores[k] += np.maximum(corr - .4, 0)
            counts[k] += corr >= .65
            if k:
                last, rising = previous[i, j]
                # Both neighboring depths must be comparable. Disappearing
                # behind a foreground blocker is not a photometric peak.
                peaks[k-1] += rising & (corr > .25) & (last > corr + 1e-5)
                rising = (last > .25) & (corr > last + 1e-5) & (corr >= .65)
            else:
                rising = np.zeros_like(passed)
            previous[i, j] = corr, rising
        opposed = (inside >= 3) & (2*votes < inside)
        scores[k][opposed] = -1
        counts[k][opposed] = 0
    # Require three distinct foreground transitions at compatible depths.
    # A nearer transition is a lower bound, not a direct surface sample.
    crossings = np.sort(np.stack(list(entry.values())), axis=0)
    count = np.count_nonzero(crossings, axis=0)
    def quantile(q):
        idx = np.minimum(len(sample)-1, len(sample)-count + np.floor(q*(count-1)).astype(int))
        return np.take_along_axis(crossings, idx[None], axis=0)[0]
    bound = quantile(.8)
    agree = np.count_nonzero((crossings > 0) & (np.abs(crossings-bound) <= 6*search.unit),
                             axis=0)
    hull = np.where((agree >= 3) & (quantile(.85)-quantile(.15) <= 12*search.unit), bound, 0.)
    # With oblique cameras a foreground cone may start well in front of
    # another. We still know the first consensus depth if at least three
    # views see exterior followed by foreground. This weaker inequality
    # may bound interpolation, but can never start an isolated patch.
    cone = np.where((count >= 3) & (floor > 0), floor, 0.)
    return dict(planes=step, score=scores, support=counts, floor=floor,
                peaks=peaks, hull=hull, cone=cone)


def _supported(domain, samples):
    """Reject components without evidence, even if a different gap is close."""
    labels, _ = ndi.label(domain)
    keep = np.bincount(labels.ravel(), weights=samples.ravel()) > 0
    return domain & keep[labels]


def _at_depth(planes, score, z):
    hi = np.clip(np.searchsorted(planes, z), 1, len(planes)-1)
    idx = hi - (z-planes[hi-1] < planes[hi]-z)
    return np.take_along_axis(score, idx[None], axis=0)[0]


def _regularize(domain, observations, weights, depth, floor, unit):
    """Robust depth fitting with fixed visible neighbors and silhouette bounds."""
    idx = np.full(domain.shape, -1, dtype=np.int32)
    idx[domain] = np.arange(domain.sum())
    rows, cols = [], []
    boundary = np.zeros_like(depth)
    count = np.zeros_like(depth)
    for axis in (0, 1):
        for sign in (-1, 1):
            neighbor = np.roll(idx, sign, axis)
            edge = [slice(None), slice(None)]
            edge[axis] = 0 if sign == 1 else -1
            neighbor[tuple(edge)] = -1
            joint = domain & (neighbor >= 0)
            rows.append(idx[joint])
            cols.append(neighbor[joint])
            z = np.roll(depth, sign, axis)
            z[tuple(edge)] = 0
            rim = domain & (z > 0) & (abs(z-observations) < 32*unit)
            count += joint | rim
            boundary[rim] += z[rim]
    n = int(domain.sum())
    r, c = np.concatenate(rows), np.concatenate(cols)
    laplace = coo_matrix((-np.ones(len(r)), (r, c)), shape=(n, n)).tocsr()
    laplace += diags(count[domain])
    obs, weight = observations[domain], weights[domain]
    lower = floor[domain] - 1.5 * unit
    result = obs.copy()
    for _ in range(5):
        robust = weight / np.maximum(1, np.abs(result - obs)/(3*unit))
        barrier = 4. * (result < lower)
        matrix = 8 * laplace + diags(robust + barrier + 1e-8)
        result = spsolve(matrix, obs*robust + barrier*lower + 8*boundary[domain])
    z = depth.copy()
    z[domain] = result
    return z


def solve(search, volume, max_span=8, *, silhouettes=False):
    """Estimate and validate a surface, retaining an explicit support map.

    max_span is a pixel radius for interpolating between stereo observations.
    The distance test is repeated after fitting to reject inconsistent peaks.
    """
    if not 0 <= max_span <= 64:
        raise ValueError("Expected a support radius between 0 and 64 pixels")
    region, unit = search.region, search.unit
    gap = search.mask[region]
    depth, prior = search.depth[region], search.prior[region]
    planes = volume["planes"]
    floor = volume["floor"]
    score, support = volume["score"], volume["support"]
    # Require a photometric depth peak before any proximity or silhouette
    # prior is applied. A stripe parallel to parallax can correlate perfectly
    # at every plane and conveys no depth information.
    peak_photo = score.argmax(0)
    maximum = score.max(0)
    second = np.zeros_like(maximum)
    guard = max(1, len(planes)//6)
    for k, layer in enumerate(score):
        np.maximum(second, layer, out=second, where=abs(peak_photo-k) > guard)
    informative = (maximum - second > .01 * maximum + .005)
    # A depth peak that violates many foreground masks is much less plausible.
    # Use the rim as a soft guide only, especially on large sloping surfaces.
    radius = (3 + 1.6*ndi.distance_transform_edt(search.depth <= 0)[region])*unit
    best = np.full_like(prior, -np.inf)
    peak = np.zeros_like(prior, np.int32)
    # Independent peaks must be close to the chosen depth, not just somewhere
    # on the same ray. A sharp distant maximum cannot validate a local plateau.
    photo_depth = planes[peak_photo]
    def corroborated(i):
        return ((support[i] >= 2) & (score[i] >= .55*maximum) &
                (np.abs(planes[i]-photo_depth) <= 8*unit))

    matches = volume.get("peaks")
    def near_peak(z):
        if matches is None:
            return np.abs(z-photo_depth) <= 4*unit
        hit = np.zeros_like(gap)
        for k, d in enumerate(planes):
            hit |= (matches[k] > 0) & (abs(z-d) <= 4*unit)
        return hit

    for i, d in enumerate(planes):
        cost = score[i] + .12 * support[i]
        distance = (d-prior) / unit
        signed = (d-floor) / unit
        cost -= .003 * np.minimum(distance**2, 850)
        cost -= .35*np.maximum(0., (abs(d-prior)-radius)/unit)
        cost -= (floor > 0) * (.07*np.maximum(0, signed-8) + .8*np.maximum(-signed-4, 0))
        cost[~corroborated(i)] = -np.inf
        peak[cost > best] = i
        np.maximum(best, cost, out=best)
    count = np.take_along_axis(support, peak[None], axis=0)[0]
    obs = planes[peak]
    median = ndi.median_filter(obs, 7)
    seeds = gap & informative & np.isfinite(best) & near_peak(obs)
    seeds &= (abs(obs-median) < 7*unit) & (abs(obs-prior) < np.minimum(.14*prior, radius))
    seeds &= obs >= floor - 5*unit
    empty = np.zeros_like(search.mask)
    if not seeds.any():
        return search.depth.copy(), empty, empty.copy()
    sources = seeds.copy()
    weight = np.minimum(count / 3., 2.) * seeds
    if silhouettes and max_span and "hull" in volume:
        hull = np.where(volume["hull"] > 0, volume["hull"], volume.get("cone", 0.))
        local = ndi.median_filter(hull, 5)
        bounded = gap & ~seeds & (hull > 0) & (abs(local-hull) < 5*unit)
        bounded &= abs(hull-prior) < .14*prior
        bounded &= _at_depth(planes, score, hull) >= 0
        bounded &= ndi.distance_transform_edt(~seeds) <= 8*max_span
        # The exterior envelope can sit in front of the surface. Give it
        # less weight than stereo and never count it as measured depth.
        weight[bounded] = .005
        obs[bounded] = np.maximum(hull[bounded], prior[bounded])
        sources |= bounded
    dist, near = ndi.distance_transform_edt(~sources, return_indices=True)
    obs = obs[tuple(near)]
    domain = gap & (dist <= max_span)
    if not silhouettes:
        domain &= abs(obs-prior) <= radius*1.5
    domain = _supported(domain, seeds)
    z = _regularize(domain, obs, weight, depth, floor, unit)
    reach = radius*1.25
    if silhouettes and max_span:
        # Project small fitting errors onto the closest admissible plane.
        # Large contradictions and fully excluded rays remain holes.
        conflict = domain & (_at_depth(planes, score, z) < 0)
        fitted = z[conflict]
        best_gap = np.full_like(fitted, np.inf)
        lower = floor[conflict] - 6*unit
        corrected = fitted.copy()
        for i, d in enumerate(planes):
            diff = np.abs(d-fitted)
            valid = (score[i][conflict] >= 0) & (d >= lower) & (diff <= 6*unit) & (diff < best_gap)
            corrected[valid] = d
            best_gap[valid] = diff[valid]
        z[conflict] = corrected
        reach = np.maximum(reach, 8*unit)
        # Permit a steeper slope if the fitted depth is also close to a
        # boundary from three or more distinct camera silhouettes.
        if "cone" in volume:
            cone = volume["cone"]
            consistent = (cone > 0) & (abs(z-cone) <= 14*unit)
            reach[consistent] = np.maximum(reach[consistent], 2*radius[consistent])
    verified = np.zeros_like(gap)
    for i, d in enumerate(planes):
        verified |= corroborated(i) & (abs(z-d) < 4*unit)
    domain &= (z > 0) & (z >= floor - 6*unit) & (abs(z-prior) <= reach)
    domain &= _at_depth(planes, score, z) >= 0
    verified &= domain & informative & near_peak(z)
    if not verified.any():
        return search.depth.copy(), empty, empty.copy()
    targets = verified.copy()
    if silhouettes and max_span and "hull" in volume:
        targets |= bounded & domain & (z >= hull - 8*unit)
    distance, nearest = ndi.distance_transform_edt(~targets, return_indices=True)
    keep = domain & (distance <= max_span)
    keep &= abs(z-z[tuple(nearest)]) <= (2+distance)*unit
    keep = _supported(keep, verified)
    if silhouettes:
        keep &= ndi.distance_transform_edt(~verified) <= 8*max_span
        keep = _supported(keep, verified)
    visible = search.depth.copy()
    recovered = empty.copy()
    visible[region][keep] = z[keep]
    recovered[region] = keep
    empty[region] = verified & keep
    return visible, recovered, empty


def triangulate(view, z, recovered, verified, min_faces=12):
    """Connect neighboring rays, skipping folds and disconnected islands."""
    c = view.camera
    valid = np.isfinite(z) & (z > 0)
    if view.mask is not None:
        valid &= view.mask
    recovered = recovered & valid
    if not recovered.any():
        return None
    verified = verified & recovered
    involved = ndi.maximum_filter(recovered, 3) & valid
    y, x = np.nonzero(involved)
    vertices = _backproject(c, y, x, z[y, x])
    indices = np.full(z.shape, -1, np.int32)
    indices[y, x] = np.arange(len(y))
    row, col = np.nonzero(ndi.maximum_filter(recovered, 3)[:-1, :-1])
    if not len(row):
        return None
    a, b, d, e = [indices[row+dy, col+dx] for dy, dx in [(0, 0), (0, 1), (1, 0), (1, 1)]]
    def length(i, j):
        return np.where((i >= 0) & (j >= 0),
                        np.linalg.norm(vertices[i]-vertices[j], axis=1), np.inf)
    main = length(a, e) < length(b, d)
    faces = np.where(main[:, None],
                     np.stack((a, d, e, a, e, b), axis=1),
                     np.stack((a, d, b, d, e, b), axis=1)).reshape(-1, 3)
    faces = faces[(faces >= 0).all(1)]
    new, measured = recovered[y, x], verified[y, x]
    faces = faces[new[faces].any(1)]
    va, vb, vc = vertices[faces].transpose(1, 0, 2)
    normal = np.cross(vb-va, vc-va)
    to_camera = c.center-va
    cosine = np.einsum("ij,ij->i", normal, to_camera) / np.maximum(
        np.linalg.norm(normal, axis=1)*np.linalg.norm(to_camera, axis=1), 1e-30)
    max_edge = 4 * z[y, x][faces].mean(1) / min(c.fx, c.fy)
    faces = faces[(cosine >= .2) & (np.linalg.norm(va-vb, axis=1) <= max_edge) &
                  (np.linalg.norm(vb-vc, axis=1) <= max_edge) &
                  (np.linalg.norm(vc-va, axis=1) <= max_edge)]
    if not len(faces):
        return None
    rows = faces.ravel()
    cols = faces[:, [1, 2, 0]].ravel()
    # A shared rim vertex must not let one patch lend its measurements to
    # a separate patch on the far side of the rim.
    joined = new[rows] & new[cols]
    graph = coo_matrix((np.ones(joined.sum()), (rows[joined], cols[joined])),
                       shape=(len(y), len(y)))
    n, labels = connected_components(graph, directed=False)
    group = labels[faces[np.arange(len(faces)), new[faces].argmax(1)]]
    anchors = ~new[rows]
    anchor_keys = group.repeat(3)[anchors]*np.int64(len(y)) + rows[anchors]
    unique_keys = np.unique(anchor_keys)
    unique_groups = unique_keys // len(y)
    active = np.bincount(group, minlength=n) >= min_faces
    active &= np.bincount(unique_groups, minlength=n) >= 2
    active &= np.bincount(labels[measured], minlength=n) >= 3
    faces = faces[active[group]]
    if not len(faces):
        return None
    used, inverse = np.unique(faces.ravel(), return_inverse=True)
    # A rejected component must not make a retained anchor appear shared.
    # Each (component, anchor) occurs once, regardless of incident face count.
    retained_anchors = unique_keys[active[unique_groups]] % len(y)
    shared = np.bincount(retained_anchors, minlength=len(y))[used] > 1
    return dict(vertices=vertices[used], faces=inverse.reshape(-1, 3),
                colors=view.image[y[used], x[used]], measured=measured[used],
                anchors=~new[used], shared_anchors=shared,
                pixels=np.column_stack((x[used], y[used])))


def recover(view, mesh, cameras, load, *, backend="cpu", max_pairs=24,
            planes=96, window=9, max_span=8, volume_mib=512, silhouettes=False):
    """Recover one reference view. Return a mesh increment and its evidence."""
    depth = project_depth(mesh, view.camera, backend)
    report = dict(reference=view.name, added_faces=0)
    search = find_gaps(view, depth)
    if search is None:
        return None, dict(report, reason="no eligible gaps")
    pairs = select_pairs(view.camera, search, cameras, max_pairs)
    report.update(candidate_pixels=int(search.mask.sum()), pairs=pairs)
    if len(pairs) < 2:
        return None, dict(report, reason="insufficient independent baselines")
    size = max(depth.shape)
    volume = measure(view.camera, search, load, pairs, planes, window, volume_mib=volume_mib,
                     visibility=lambda c: project_depth(mesh, c.resized(size), backend))
    z, recovered, measured = solve(search, volume, max_span, silhouettes=silhouettes)
    patch = triangulate(view, z, recovered, measured)
    if patch is None:
        return None, dict(report, reason="no supported surface attached to the mesh")
    x, y = patch["pixels"].T
    inferred = ~(patch["anchors"] | patch["measured"])
    photo = np.zeros_like(recovered)
    photo[y, x] = patch["measured"]
    distances = ndi.distance_transform_edt(~photo)[y[inferred], x[inferred]]
    report.update(added_faces=len(patch["faces"]), anchors=int(patch["anchors"].sum()),
                  shared_anchors=int(patch["shared_anchors"].sum()),
                  observed=int(patch["measured"].sum()),
                  interpolated=int(inferred.sum()),
                  max_stereo_distance_px=float(distances.max(initial=0)))
    return patch, report


def _vertex_flags(patch):
    """Use the retained vertex order, after face filtering and compaction."""
    flags = np.full(len(patch["vertices"]), _VERTEX_FLAGS["inferred"], np.uint8)
    flags[patch["measured"]] = _VERTEX_FLAGS["stereo_confirmed"]
    flags[patch["anchors"]] = _VERTEX_FLAGS["anchor"]
    flags[patch["shared_anchors"]] |= _VERTEX_FLAGS["shared_anchor"]
    return flags


def complete(scene, source, output, *, references=(), limit=1, max_side=576,
             backend="cpu", max_pairs=24, planes=96, window=9, max_span=8,
             photos=None, volume_mib=512, silhouettes=False):
    """Append recovered geometry, preserving all original indices and colors."""
    if limit < 1 or max_side < 16 or not 2 <= max_pairs <= 128:
        raise ValueError("Use a positive limit, max-side >= 16 and 2–128 pairs")
    frames, _ = read_scene(scene, with_points=False)
    by_name = {f.name: f for f in frames}
    selected = [by_name[name] for name in dict.fromkeys(references)] if references else frames
    with np.load(source, allow_pickle=False) as data:
        mesh = Mesh(data["vertices"], data["faces"])
        colors = data["colors"]
        if colors.shape != mesh.vertices.shape or not np.isfinite(colors).all():
            raise ValueError("A finite RGB color is required for each input vertex")
    output.mkdir(parents=True, exist_ok=False)
    scores = rank_views(scene, selected, mesh, max_side, backend)
    cameras = [f.camera for f in frames]
    def support(i):
        if photos is None:
            return read_view(scene, frames[i], 2048)
        from .photos import read_photo
        photo = read_photo(photos, frames[i])
        return View(frames[i].name, photo.camera, photo.rgb.astype("f")/255, photo.mask)

    provenance = []
    evidence = dict(input_faces=len(mesh.faces), input_vertices=len(mesh.vertices),
                    candidates=len(scores), increments=[],
                    settings=dict(max_side=max_side, planes=planes, window=window,
                                  max_span=max_span, silhouettes=silhouettes, max_pairs=max_pairs))
    for score, name in scores:
        if score <= 0 or sum(r["added_faces"] > 0 for r in evidence["increments"]) >= limit:
            break
        view = read_view(scene, by_name[name], max_side)
        patch, report = recover(view, mesh, cameras, support, volume_mib=volume_mib,
                                backend=backend, max_pairs=max_pairs, planes=planes,
                                window=window, max_span=max_span, silhouettes=silhouettes)
        evidence["increments"].append(dict(report, priority=score, start_face=len(mesh.faces),
                                           start_vertex=len(mesh.vertices),
                                           added_vertices=0 if patch is None else len(patch["vertices"])))
        if patch is None:
            continue
        provenance.append((len(mesh.vertices), _vertex_flags(patch)))
        faces = np.vstack((mesh.faces, patch["faces"] + len(mesh.vertices)))
        mesh = Mesh(np.vstack((mesh.vertices, patch["vertices"])), faces)
        colors = np.vstack((colors, patch["colors"]))
    evidence["output_faces"] = len(mesh.faces)
    evidence["output_vertices"] = len(mesh.vertices)
    flags = np.full(len(mesh.vertices), _VERTEX_FLAGS["input"], np.uint8)
    for start, roles in provenance:
        flags[start:start+len(roles)] = roles
    added = flags[evidence["input_vertices"]:]
    counts = {name: int(np.count_nonzero(added & bit)) for name, bit in _VERTEX_FLAGS.items()}
    counts["input"] = evidence["input_vertices"]
    evidence["provenance"] = dict(file="vertex_provenance.npy", dtype="uint8", version=1,
                                  flags=_VERTEX_FLAGS.copy(), counts=counts,
                                  mesh_sha256=mesh_fingerprint(mesh.vertices, mesh.faces),
                                  flags_sha256=hashlib.sha256(flags).hexdigest())
    np.savez(output/"mesh.npz", vertices=mesh.vertices, faces=mesh.faces, colors=colors)
    np.save(output/"vertex_provenance.npy", flags, allow_pickle=False)
    (output/"completion.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("source", type=Path, help="Fused mesh.npz in calibration coordinates")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", action="append", default=[], help="Candidate image name, repeatable")
    parser.add_argument("--photos", type=Path, help="Alternative resolution of the same undistorted photos")
    parser.add_argument("--volume-mib", type=int, default=512, help="Budget for score and support volumes")
    parser.add_argument("--limit", type=int, default=1, help="Maximum number of contributing reference views")
    parser.add_argument("--max-side", type=int, default=576)
    parser.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-pairs", type=int, default=24)
    parser.add_argument("--planes", type=int, default=96)
    parser.add_argument("--window", type=int, default=9)
    parser.add_argument("--max-span", type=int, default=8, help="Maximum interpolation radius in pixels")
    parser.add_argument("--silhouettes", action="store_true",
                        help="Extend matched surfaces using multi-camera masks, up to 8 times max-span")
    args = parser.parse_args()
    try:
        evidence = complete(args.scene, args.source, args.out, references=args.reference,
                            limit=args.limit, max_side=args.max_side, backend=args.backend,
                            max_pairs=args.max_pairs, planes=args.planes, window=args.window,
                            max_span=args.max_span, photos=args.photos, volume_mib=args.volume_mib,
                            silhouettes=args.silhouettes)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"Triangles: {evidence['input_faces']} -> {evidence['output_faces']}")


if __name__ == "__main__":
    main()
