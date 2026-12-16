"""Compile measured vector displacements into independently morphable patches."""

import numpy as np

from .edit_codec import EditBatch
from .retopology import _CORNERS, _adjacency, _normal, _safe_delta


def _partition(centers, ids, limit):
    if len(ids) <= limit:
        yield ids
        return
    dim = np.ptp(centers[ids], axis=0).argmax()
    order = np.argsort(centers[ids, dim], kind="stable")
    for block in np.array_split(ids[order], 2):
        yield from _partition(centers, block, limit)


def _guard(vertices, faces, delta, step):
    """Bound projected triangle area over every mixture of coarse, fine and base."""
    start = vertices[faces]
    area = _normal(start)
    area2 = np.einsum("ij,ij->i", area, area)
    for _ in range(12):
        fine = delta[faces].astype(np.int64)
        coarse = ((fine+2)//4)*4
        end = (start, start+coarse*step, start+fine*step)
        # Check all six degree-two Bernstein coefficients on the barycentric
        # domain. Its convex hull includes interrupted and reversed transitions.
        normal = [area, _normal(end[1]), _normal(end[2])]
        tests = normal[1:]
        for i, j in ((0, 1), (0, 2), (1, 2)):
            tests.append(2*_normal((end[i]+end[j])*.5) - .5*(normal[i]+normal[j]))
        bad = np.zeros(len(faces), bool)
        for value in tests:
            bad |= np.einsum("ij,ij->i", area, value) <= .08*area2
        bad &= (fine != 0).any(axis=(1, 2))
        if not bad.any():
            return
        slots = np.unique(faces[bad])
        delta[slots] = np.trunc(delta[slots].astype(float)*.5).astype(np.int32)
    # Never emit an unresolved inversion or a propagation cascade.
    delta.fill(0)


def _identity(patch, ids, delta):
    ids = np.sort(ids).astype(np.uint32)
    global_ids, first, inverse = np.unique(patch.faces[ids].ravel(), return_index=True,
                                           return_inverse=True)
    order = first.argsort()
    corners = first[order]
    anchors = np.column_stack((ids[corners//3], _CORNERS[corners % 3])).astype(np.uint32)
    faces = order.argsort()[inverse.ravel()].reshape(-1, 3).astype(np.uint32)
    uv = np.broadcast_to(_CORNERS, (len(ids), 3, 2))
    return EditBatch(ids, anchors, delta[global_ids[order]], faces, ids, uv,
                     np.zeros((len(anchors), 3), np.uint8), np.zeros(len(ids), np.uint8))


def surface_edits(patch, displacement, *, reserved=(), step=.002, max_faces=6144):
    """Keep all vertices shared between range groups or other edits stationary."""
    v, f = patch.vertices, patch.faces
    displacement = np.asarray(displacement, float)
    if (displacement.shape != v.shape or not np.isfinite(displacement).all()
            or not np.isfinite(step) or not 0 < step <= .25 or type(max_faces) is not int
            or max_faces < 1):
        raise ValueError("Invalid measured correction dimensions or scale")
    delta = _safe_delta(displacement, np.zeros_like(v), step)
    # Lock every exterior or nonmanifold edge, plus faces involved in other
    # edits, even their separate color sources and collapse directions.
    locked = np.zeros(len(v), bool)
    a, b = np.where(_adjacency(f) < 0)
    locked[f[a, b]] = True
    locked[f[a, (b+1) % 3]] = True
    for batch in reserved:
        for ids in (batch.remove, batch.sources, batch.anchors[:, 0]):
            locked[f[ids]] = True
    delta[locked] = 0
    active = np.flatnonzero(np.any(delta[f] != 0, axis=(1, 2)))
    if not len(active):
        return
    pieces = list(_partition(v[f].mean(axis=1), active, max_faces))
    # A vertex must be owned by exactly one subpatch throughout the morph.
    owner = np.full(len(v), -1, np.int32)
    for i, ids in enumerate(pieces):
        points = np.unique(f[ids])
        delta[points[owner[points] >= 0]] = 0
        owner[points] = i
    _guard(v, f[active], delta, step)
    output = []
    for ids in pieces:
        affected = ids[np.any(delta[f[ids]] != 0, axis=(1, 2))]
        if len(affected):
            batch = _identity(patch, affected, delta)
            error = np.mean(np.linalg.norm(batch.delta.astype(float), axis=1))
            output.append((error, batch))
    for _, batch in sorted(output, key=lambda item: -item[0]):
        yield batch
