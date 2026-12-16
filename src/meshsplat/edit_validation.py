"""Depth reprojection checks for measured edits before publication."""

import numpy as np

from .core import Mesh
from .edit_stream import apply_edits
from .raster import rasterize


def _render(patch, camera):
    pixels, face, weights = rasterize(Mesh(patch.vertices, patch.faces), camera)
    z = camera.project(patch.vertices)[:, 2]
    depth = np.zeros(camera.width*camera.height)
    depth[pixels] = (z[patch.faces[face]]*weights).sum(axis=1)
    return depth, pixels, face


def filter_edits(patch, groups, views, *, step=.002, min_views=2, margin=.1):
    """Keep components with reproducible improvement from other viewpoints.

    The calling convention is a sequence of independent, whole components
    before range packing. A decision attaches to the whole surface, never
    individual pixels. Unseen samples and occluded faces cannot cast votes.
    """
    groups = list(groups)
    if not groups:
        return []
    if not 0 <= margin < 1 or min_views < 1:
        raise ValueError("Invalid reprojection vote settings")
    adapted = apply_edits(patch, ((g, step) for g in groups))
    if not len(adapted.faces):
        return []
    # Each retained parent precedes all newly inserted triangles. Pure cuts
    # already require a separate cross-view free-space test and graph cut.
    sizes = np.array([len(g.faces) for g in groups])
    owner = np.repeat(np.arange(len(groups)), sizes)
    first = len(adapted.faces)-len(owner)
    votes = np.zeros(len(groups), np.int32)
    losses = np.zeros(len(groups), np.int32)
    gain = np.zeros(len(groups))
    for v in views:
        if v.depth is None:
            continue
        target = v.depth.ravel()
        camera = v.camera.resized(max(v.depth.shape))
        if (camera.height, camera.width) != v.depth.shape:
            raise ValueError("Depth resolution differs from calibration")
        before, _, _ = _render(patch, camera)
        after, pix, face = _render(adapted, camera)
        active = (face >= first) & (target[pix] > 0) & (before[pix] > 0)
        ids = owner[face[active]-first]
        px = pix[active]
        # Cap isolated stereo outliers at several native depth pixels. A
        # measured object already in front of both surfaces occludes both.
        ref = target[px]
        footprint = ref/min(camera.fx, camera.fy)
        bound = 6*footprint
        weight = (ref+bound >= np.minimum(before[px], after[px]))
        old = np.minimum(np.abs(before[px]-ref), bound)
        new = np.minimum(np.abs(after[px]-ref), bound)
        diff = np.bincount(ids, weights=weight*(old-new), minlength=len(groups))
        band = np.bincount(ids, weights=weight*footprint, minlength=len(groups))*margin
        votes += diff > band
        losses += diff < -band
        gain += diff
    keep = (sizes == 0) | ((votes >= min_views) & (votes > losses) & (gain > 0))
    # An opening depends on the earlier background surfaces. If validation
    # rejected one, remain closed rather than exposing a partial background.
    cuts = np.flatnonzero(sizes == 0)
    if len(cuts) and (cuts[0] == 0 or not keep[:cuts[0]].all()):
        keep[:cuts[-1]+1] = False
    return [g for i, g in enumerate(groups) if keep[i]]


def validation_views(field, patch, proposal, *, count=5):
    """Return additional depth-bearing cameras, disjoint from the fitting set."""
    tri = patch.vertices[patch.faces]
    normals = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    excluded = set(proposal.stats["cameras"])
    views = field._select(tri.mean(axis=1), normals, len(excluded)+2*count, 3, None)
    return [v for v in views if v.depth is not None and v.name not in excluded][:count]
