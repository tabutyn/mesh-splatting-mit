"""Recover relief missed by fitting only vertices of an existing patch."""

import numpy as np

from .adaptive_surface import _independent, _unit
from .retopology import _adjacency, _normal, _split
from .surface_fit import _depth, _estimate


def fit_edges(field, patch, displacement, *, step=.004, max_views=12, budget=256):
    """Bisect interior edges only where another depth sample earns its cost.

    The two incident faces must have stationary corners. Their common midpoint
    is measured separately, never computed from endpoint displacements. Check
    reprojection both there and on the two new slopes. Reuse the two existing
    photo charts, even if the shared edge crosses an atlas seam.
    """
    v, f = patch.vertices, patch.faces
    delta = np.asarray(displacement, float)
    if (delta.shape != v.shape or not np.isfinite(delta).all()
            or not np.isfinite(step) or not 0 < step <= .25
            or type(max_views) is not int or max_views < 3
            or type(budget) is not int or budget < 0):
        raise ValueError("Invalid measured edge fit or budget")
    if not budget or not len(f):
        return
    adj = _adjacency(f).ravel()
    stationary = ~(delta[f] != 0).any(axis=(1, 2))
    a = np.flatnonzero((adj > np.arange(len(adj))) & stationary.repeat(3))
    a = a[stationary[adj[a]//3]]
    if not len(a):
        return
    tri = v[f]
    normals = _unit(_normal(tri))
    b = adj[a]
    x, y = tri[a//3, a % 3], tri[a//3, (a+1) % 3]
    edge = np.linalg.norm(y-x, axis=1)
    cosine = np.einsum("ij,ij->i", normals[a//3], normals[b//3])
    # Prefer well-shaped long edges. A fold already expressed by two
    # independent normals is a poor candidate for a common displacement.
    choose = np.flatnonzero((cosine > .65) & (edge > 16*step))
    if not len(choose):
        return
    ids = choose[np.argsort(-edge[choose], kind="stable")[:max(1024, 32*budget)]]
    a, b, x, y, edge = a[ids], b[ids], x[ids], y[ids], edge[ids]
    views = field._select(tri.mean(axis=1), normals, max_views, 3, None, depth_only=True)
    if len(views) < 3:
        return
    mid = (x+y)*.5
    direction = _unit(normals[a//3] + normals[b//3])
    offset, use, _ = _estimate(views, mid, direction, edge, np.zeros(len(a), bool))
    ids = np.flatnonzero((np.abs(offset) >= np.maximum(3*step, .105*edge))
                         & (np.abs(offset) <= .48*edge))
    if not len(ids):
        return
    target = mid[ids]+direction[ids]*offset[ids, None]
    # Require the *same* independent cameras to prefer the measured point
    # and the shoulders of the new feature, including the shifted image rays.
    votes = use[:, ids].copy()
    gain = np.zeros_like(votes, float)
    for start, end in ((mid[ids], target), ((mid[ids]+x[ids])*.5, (target+x[ids])*.5),
                       ((mid[ids]+y[ids])*.5, (target+y[ids])*.5)):
        for k, view in enumerate(views):
            before, pixel, c0 = _depth(view, start)
            after, _, c1 = _depth(view, end)
            change = np.abs(before)-np.abs(after)
            votes[k] &= ((c0 > 0) & (c1 > 0) & (np.abs(after) <= 2*pixel)
                         & (change > .025*pixel))
            gain[k] += change
    votes = _independent(views, target, votes)
    score = np.where(votes, gain, 0.).sum(axis=0)
    ok = votes.sum(axis=0) >= np.maximum(3, .6*use[:, ids].sum(axis=0))
    used = np.zeros(len(f), bool)
    for j in np.argsort(-np.where(ok, score, 0.), kind="stable"):
        if not ok[j] or not budget:
            break
        i = ids[j]
        face, side = divmod(int(a[i]), 3)
        if used[face] or used[b[i]//3]:
            continue
        batch = _split(patch, face, side, int(b[i]), target[j], (0, 0, 0), 0., step, None)
        if batch is not None:
            used[batch.remove] = True
            budget -= 1
            yield batch
