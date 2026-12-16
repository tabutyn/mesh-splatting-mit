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


def fit_surface(field, patch, *, max_views=12):
    """Return float64 XYZ displacements, zero for locked or unverified vertices.

    Use an AdaptiveSurface field with strict camera exclusion when measuring
    a held-out experiment. Photo-only views can never vote for a correction.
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
    return delta
