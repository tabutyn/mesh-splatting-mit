"""Robust, dense multiview corrections of an existing indexed surface.

All fitting is in the calibrated mesh coordinate system. This routine only
measures signed displacements. The caller owns fold checks and quantization.
"""

import numpy as np
from scipy.sparse import csr_matrix

from .adaptive_surface import _independent, _unit
from .core import Mesh
from .retopology import _adjacency


def _frame(vertices, faces):
    """Area-weighted normals and edge scale, locking every unpaired half-edge."""
    tri = vertices[faces]
    cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    i = faces.ravel()
    j = faces[:, [1, 2, 0]].ravel()
    n = len(vertices)
    vectors = np.column_stack([np.bincount(i, x.repeat(3), minlength=n) for x in cross.T])
    scalar = np.bincount(i, area.repeat(3), minlength=n)
    locked = np.linalg.norm(vectors, axis=1) <= .45*scalar
    bad = _adjacency(faces).ravel() < 0
    locked[i[bad]] = locked[j[bad]] = True
    locked[faces[area == 0]] = True
    edge = np.linalg.norm(vertices[i]-vertices[j], axis=1)
    scale = np.bincount(i, edge, minlength=n) / np.maximum(np.bincount(i, minlength=n), 1)
    return _unit(vectors), scale, locked, i, j, _unit(cross)


def _depth(view, xyz):
    """Bilinear camera-Z on a single surface, discarding mixed depth footprints."""
    uv, z = view.project(xyz)
    center = view.sample(uv)
    pixel = view.footprint(np.maximum(z, 0.))
    h, w = view.depth.shape
    xy = uv * [w/view.camera.width, h/view.camera.height] - .5
    i = np.clip(xy[:, 0], 0, w-2).astype(np.intp)
    j = np.clip(xy[:, 1], 0, h-2).astype(np.intp)
    x, y = xy[:, 0]-i, xy[:, 1]-j
    valid = ((z > 0) & (center > 0) & (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1))
    # Missing taps cannot pull the filtered depth toward the camera. Require
    # enough of the pixel's weight to be measured at the same depth layer.
    weights = np.stack(((1-x)*(1-y), x*(1-y), (1-x)*y, x*y))
    ix, iy = np.stack((i, i+1, i, i+1)), np.stack((j, j, j+1, j+1))
    depth = view.depth[iy, ix]
    conf = view.confidence[iy, ix] if view.confidence is not None else np.ones_like(depth)
    coherent = (depth > 0) & (np.abs(depth-center) <= 2.5*pixel)
    weights = np.where(coherent & valid, weights, 0.)
    mass = weights.sum(axis=0)
    weights /= np.maximum(mass, 1e-12)
    measured = (depth*weights).sum(axis=0)
    reliability = (conf*weights).sum(axis=0)
    valid &= (mass >= .72) & (reliability >= .15)
    return measured-z, pixel, np.where(valid, reliability, 0.)


def _median(values, use):
    """Per-column masked median including even populations and empty columns."""
    a = np.sort(np.where(use, values, np.inf), axis=0)
    n = use.sum(axis=0)
    idx = np.arange(len(n))
    return np.where(n, .5*(a[(n-1)//2, idx] + a[n//2, idx]), 0.)


def _estimate(views, xyz, normals, edge, locked):
    shape = (len(views), len(xyz))
    errors, offsets, footprint, weight = (np.zeros(shape) for _ in range(4))
    for k, view in enumerate(views):
        delta, pixel, confidence = _depth(view, xyz)
        rays = xyz-view.camera.center
        axis = rays @ view.camera.rotation[2]
        projected = np.einsum("ij,ij->i", rays, normals)
        cosine = np.abs(projected) / np.maximum(np.linalg.norm(rays, axis=1), 1e-12)
        # An observation outside a narrow local depth band is an occluder
        # or another surface, not a large normal correction.
        visible = ((cosine >= .32) & ~locked &
                   (np.abs(delta) < np.minimum(.035*axis, np.maximum(5.*pixel, 4.*edge))))
        errors[k] = np.abs(delta)
        # Backproject measured camera Z on the original ray and project its
        # world-space residual onto the local normal. No world axis is special.
        offsets[k] = delta * projected / np.maximum(axis, 1e-12)
        footprint[k] = pixel
        weight[k] = np.where(visible, confidence*cosine, 0.)

    use = _independent(views, xyz, weight > 0)
    n = use.sum(axis=0)
    center = _median(offsets, use)
    pixel = _median(footprint, use)
    diff = np.abs(offsets-center)
    mad = _median(diff, use)
    # Tukey weights reject minority depth modes without allowing one camera
    # to define a correction. Require a direction distinct from depth noise.
    width = np.clip(3.5*mad, .8*pixel, 2.75*pixel)
    ratio = diff / np.maximum(width, 1e-12)
    weight *= use * (1.-np.minimum(1., ratio)**2)**2
    total = weight.sum(axis=0)
    raw = (weight*offsets).sum(axis=0) / np.maximum(total, 1e-12)
    stderr = 1.4826*mad / np.sqrt(np.maximum(n, 1))
    aligned = (weight > 0) & (offsets*raw > 0)
    valid = ((aligned.sum(axis=0) >= np.maximum(3, .6*n)) & (mad < 1.5*pixel)
             & (np.abs(raw) > np.maximum(.14*pixel, stderr)))
    # Avoid a large jump near a thin triangle or a depth discontinuity.
    limit = np.minimum(1.6*edge, 3.*pixel)
    estimate = np.where(valid, np.clip(.9*raw, -limit, limit), 0.)
    return estimate, use, errors


def _regularize(raw, normals, edge, i, j):
    """Two bilateral mesh sweeps. Unsupported vertices stay exactly fixed."""
    cos = np.maximum(0., np.einsum("ij,ij->i", normals[i], normals[j]))
    distance = (raw[i]-raw[j]) / np.maximum(.5*(edge[i]+edge[j]), 1e-12)
    affinity = cos**4 / (1.+distance**2)
    graph = csr_matrix((affinity, (i, j)), shape=(len(raw), len(raw)))
    mass = np.asarray(graph.sum(axis=1)).ravel()
    fitted = raw
    for _ in range(2):
        fitted = (raw + .18*(graph @ fitted)) / (1. + .18*mass)
        fitted = np.where(fitted*raw > 0, fitted, 0.)
    return fitted


def _sample_layer(view, h):
    """Unmixed depth at each candidate pixel, including either side of a step."""
    z = h[..., 2]
    x = h[..., 0] / np.maximum(z, 1.e-9)
    y = h[..., 1] / np.maximum(z, 1.e-9)
    height, width = view.gray.shape
    inside = (z > 0) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    x = np.clip(x, 0, width-1.e-6)
    y = np.clip(y, 0, height-1.e-6)
    mask = view.gray[y.astype(np.intp), x.astype(np.intp)] > 0
    ix = (x * (view.depth.shape[1]/width)).astype(np.intp)
    iy = (y * (view.depth.shape[0]/height)).astype(np.intp)
    measured = view.depth[iy, ix]
    conf = view.confidence[iy, ix] if view.confidence is not None else np.ones_like(z)
    valid = inside & mask & (measured > 0) & (conf >= .15)
    pixel = np.maximum(view.footprint(z), 1.e-12)
    return (measured-z)/pixel, np.where(valid, np.sqrt(conf), 0.)


def _search(views, xyz, direction, edge, locked, affinity):
    """Search narrow and broad depth layers along a coherent local direction."""
    radii = []
    for view in views:
        z = view.camera.project(xyz)[:, 2]
        radii.append(np.where(z > 0, np.minimum(.025*z, 13.*view.footprint(z)), np.inf))
    radius = np.minimum(np.median(radii, axis=0), 7.*edge)
    # Concentrate samples around the current surface without discarding
    # separate depth modes at a canopy edge, overhang or fine silhouette.
    grid = np.linspace(-1., 1., 25)
    steps = .25*grid + .75*grid*np.abs(grid)
    distance = radius[:, None] * steps
    evidence = np.zeros_like(distance)
    near = np.zeros_like(distance, np.int32)
    for view in views:
        c = view.camera
        initial = c.project(xyz)
        change = direction @ (c.intrinsics @ c.rotation).T
        cosine = np.abs(np.einsum("ij,ij->i", _unit(xyz-c.center), direction))
        for start in range(0, len(xyz), 8192):
            sl = slice(start, start+8192)
            h = initial[sl, None] + change[sl, None]*distance[sl, :, None]
            error, confidence = _sample_layer(view, h)
            # Nearer intervening geometry is occlusion. Clear space in front
            # of a measured layer counts against a candidate.
            corr = 1./(1.+(error/1.65)**2)
            cost = corr - .20*np.clip((error-2.)/3., 0., 1.)
            weight = confidence * np.where(cosine[sl] > .25, cosine[sl], 0.)[:, None]
            evidence[sl] += weight*cost
            near[sl] += (weight > 0) & (np.abs(error) < 2.75)

    # Aggregate support for the same mode in the one- and two-ring graph.
    # This regularizes the hypothesis scores, never the measured depths.
    smooth = affinity @ evidence
    score = .59*evidence + .26*smooth + .15*(affinity @ smooth)
    score -= .08*np.maximum(score.max(axis=1), 0.)[:, None]*np.abs(steps)
    peak = np.argmax(np.where(near >= 3, score, -np.inf), axis=1)
    rows = np.arange(len(xyz))
    mid = len(grid)//2
    best = score[rows, peak]
    usable = (~locked & (peak > 0) & (peak < len(grid)-1) & (peak != mid)
              & (best > .55) & (best > score[:, mid]+.05))
    # Local quadratic interpolation supplies a sub-step depth, followed by
    # a separate geometric check at that exact offset.
    left = score[rows, np.maximum(peak-1, 0)]
    right = score[rows, np.minimum(peak+1, len(steps)-1)]
    sub = np.clip(.5*(right-left)/np.maximum(2.*best-left-right, 1.e-9), -.5, .5)
    estimate = radius*np.interp(peak+sub, np.arange(len(steps)), steps)
    return np.where(usable, estimate, 0.)


def _verify(views, xyz, direction, baseline, proposed):
    """Independent reprojections must support the selected layer itself."""
    target = xyz+proposed
    current = xyz+baseline
    wins = np.zeros((len(views), len(xyz)), bool)
    usable = np.zeros_like(wins)
    gain = np.zeros_like(wins, dtype=float)
    for k, view in enumerate(views):
        c = view.camera
        original, c0 = _sample_layer(view, c.project(xyz))
        old, c1 = _sample_layer(view, c.project(current))
        new, c2 = _sample_layer(view, c.project(target))
        incidence = np.abs(np.einsum("ij,ij->i", _unit(xyz-c.center), direction))
        valid = (c0 > 0) & (c1 > 0) & (c2 > 0) & (incidence > .25)
        # Censor an independently measured foreground occluder, but count
        # conflicting visible surfaces on the other side of the candidate.
        usable[k] = valid & ((new > -3.) | (old > -3.))
        gain[k] = np.minimum(np.abs(old), 5.) - np.minimum(np.abs(new), 5.)
        wins[k] = (usable[k] & (np.abs(new) < 2.75) & (gain[k] > .08)
                   & (np.abs(new)+.08 < np.abs(original)))
    independent = _independent(views, target, usable)
    count = independent.sum(axis=0)
    votes = (wins & independent).sum(axis=0)
    improvement = (gain*independent).sum(axis=0)
    return (votes >= np.maximum(3, .55*count)) & (improvement > .12*count)


def _multiscale(views, xyz, normals, edge, locked, i, j, baseline):
    cosine = np.maximum(np.einsum("ij,ij->i", normals[i], normals[j]), 0.)
    weight = cosine**4
    weight /= np.maximum(np.bincount(i, weight, minlength=len(xyz))[i], 1.e-12)
    affinity = csr_matrix((weight, (i, j)), shape=(len(xyz), len(xyz)))
    direction = _unit(.5*normals + .5*(affinity @ normals))
    signed = _search(views, xyz, direction, edge, locked, affinity)
    proposed = direction*signed[:, None]
    diff = np.linalg.norm(proposed-baseline, axis=1)
    ids = np.flatnonzero((signed != 0) & (diff > .10*edge))
    if not len(ids):
        return baseline
    accepted = _verify(views, xyz[ids], direction[ids], baseline[ids], proposed[ids])
    use = np.zeros(len(xyz), bool)
    use[ids[accepted]] = True
    # Suppress isolated spikes without filling any unsupported neighbors.
    agreement = use[j] & (signed[i]*signed[j] > 0) & (cosine > .4)
    connected = np.bincount(i, agreement, minlength=len(xyz))
    use &= connected >= np.where(np.abs(signed) > 3.*edge, 2, 1)
    return np.where(use[:, None], proposed, baseline)


def fit_surface(field, patch, *, max_views=12, multiscale=False):
    """Return float64 XYZ displacements, zero for locked or unverified vertices.

    Use an AdaptiveSurface field with strict camera exclusion when measuring
    a held-out experiment. Photo-only views can never vote for a correction.
    Set multiscale=True for a second search across nearby depth discontinuities.
    Compare against withheld images before accepting those broader moves.
    """
    if type(max_views) is not int or max_views < 3:
        raise ValueError("Normal fitting requires at least three views")
    mesh = Mesh(patch.vertices, patch.faces)
    xyz, faces = mesh.vertices, mesh.faces
    normals, edge, locked, i, j, face_normals = _frame(xyz, faces)
    if locked.all():
        return np.zeros_like(xyz)
    views = field._select(xyz[faces].mean(axis=1), face_normals,
                          max_views, 3, None, depth_only=True)
    views = [v for v in views if v.depth is not None]
    if len(views) < 3:
        return np.zeros_like(xyz)
    raw, use, errors = _estimate(views, xyz, normals, edge, locked)
    distance = _regularize(raw, normals, edge, i, j)
    delta = distance[:, None]*normals
    # A normal move changes the projected pixels. Require an actual gain
    # after reprojecting at the new location, not just a smaller linear error.
    ids = np.flatnonzero(distance)
    if len(ids):
        moved = xyz[ids]+delta[ids]
        wins = np.zeros((len(views), len(ids)), bool)
        for k, view in enumerate(views):
            residual, pixel, confidence = _depth(view, moved)
            wins[k] = (use[k, ids] & (confidence > 0)
                       & (np.abs(residual)+.025*pixel < errors[k, ids]))
        votes = _independent(views, moved, wins).sum(axis=0)
        delta[ids[votes < np.maximum(3, .6*use[:, ids].sum(axis=0))]] = 0.
    if multiscale:
        return _multiscale(views, xyz, normals, edge, locked, i, j, delta)
    return delta
