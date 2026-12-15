"""Image-plane triangulation and conforming mesh refinement."""

from collections import Counter

import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree

from .core import Mesh


def from_tracks(points, tracks):
    """Seed faces by voting among Delaunay triangulations of co-visible points.

    Each track entry contains a camera and the IDs observed by that image.
    Discard stretched bridges, then cap incidence at two faces per edge.
    """
    if len(points) < 3:
        raise ValueError("Need at least three sparse points or an initial OBJ")
    index = {key: i for i, key in enumerate(points)}
    vertices = np.array(list(points.values()), dtype=float)
    vote = Counter()
    winding = {}
    for camera, ids in tracks:
        v = np.array(sorted({index[k] for k in ids if k in index}), dtype=int)
        h = camera.project(vertices[v])
        v = v[h[:, 2] > 1e-6]
        if len(v) < 3:
            continue
        h = camera.project(vertices[v])
        try:
            tri = Delaunay(h[:, :2] / h[:, 2:]).simplices
        except QhullError:
            continue
        for a, b, c in v[tri]:
            key = tuple(sorted((a, b, c)))
            vote[key] += 1
            # Image y points down. Reverse the 2D CCW order to face the camera.
            winding.setdefault(key, (a, c, b))
    if not vote:
        raise ValueError("No co-visible non-collinear sparse points. Supply --mesh")
    faces = np.array([winding[k] for k in vote])
    xyz = vertices[faces]
    lengths = np.linalg.norm(xyz - np.roll(xyz, 1, axis=1), axis=2)
    spacing = cKDTree(vertices).query(vertices, k=min(6, len(vertices)))[0][:, -1]
    limit = 3 * np.median(spacing[faces], axis=1)
    normals = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    quality = np.linalg.norm(normals, axis=1) / np.maximum(lengths.max(axis=1)**2, 1e-18)
    scores = np.array(list(vote.values())) + quality
    directed = set()
    accepted = []
    for i in np.argsort(-scores, kind="stable"):
        if lengths[i].max() > limit[i] or quality[i] < 0.04:
            continue
        a, b, c = faces[i]
        edges = ((a, b), (b, c), (c, a))
        if directed.isdisjoint(edges):
            directed.update(edges)
            accepted.append((a, b, c))
    if not accepted:
        raise ValueError("No usable sparse triangles. Supply --mesh")
    used, inverse = np.unique(accepted, return_inverse=True)
    return Mesh(vertices[used], inverse.reshape(-1, 3))


def refine(mesh, scores, budget):
    """Bisect high-error faces on their longest edges and split all neighbors.

    Use disjoint incident face sets so no triangle needs multiple edits in
    one pass. The budget limits the total number of faces, including neighbors.
    """
    edges = {}
    for i, (a, b, c) in enumerate(mesh.faces):
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            edges.setdefault(tuple(sorted((u, v))), []).append((i, u, v, w))
    vertices = list(mesh.vertices)
    faces = list(mesh.faces)
    touched = set()
    for i in np.argsort(-scores, kind="stable"):
        if len(faces) >= budget or scores[i] <= 1e-12:
            break
        if i in touched:
            continue
        f = mesh.faces[i]
        tri = mesh.vertices[f]
        j = np.argmax(np.sum((tri - np.roll(tri, -1, axis=0))**2, axis=1))
        a, b = f[j], f[(j + 1) % 3]
        affected = edges[tuple(sorted((a, b)))]
        if len(faces) + len(affected) > budget or any(k in touched for k, *_ in affected):
            continue
        mid = len(vertices)
        vertices.append((mesh.vertices[a] + mesh.vertices[b]) * 0.5)
        for k, u, v, w in affected:
            faces[k] = (u, mid, w)
            faces.append((mid, v, w))
            touched.add(k)
    return Mesh(vertices, faces)
