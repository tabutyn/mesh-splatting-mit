"""Compile verified stereo proposals to reversible, seam-safe topology edits."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .edit_codec import EditBatch
from .edit_stream import origins

_CORNERS = np.array([[0, 0], [65535, 0], [0, 65535]], np.uint16)


def _quantize(triangles, points):
    """Project onto face planes, clip to the barycentric simplex and quantize."""
    a, b, c = triangles.transpose(1, 0, 2)
    u, v, q = b-a, c-a, points-a
    n = np.cross(u, v)
    square = np.maximum(np.sum(n*n, axis=1), 1e-30)
    y = np.sum(n*np.cross(q, v), axis=1)/square
    z = np.sum(n*np.cross(u, q), axis=1)/square
    weights = np.maximum(np.column_stack((1-y-z, y, z)), 0)
    bc = np.rint(65535*weights[:, 1:]/weights.sum(axis=1, keepdims=True))
    bc[:, 1] = np.minimum(bc[:, 1], 65535-bc[:, 0])
    return bc.astype(np.uint16)


def _adjacency(faces):
    """Opposite half-edges, with boundary and non-manifold edges locked."""
    x, y = faces.astype(np.int64).ravel(), faces[:, [1, 2, 0]].ravel()
    key = np.minimum(x, y) * (int(faces.max())+1) + np.maximum(x, y)
    _, first, inverse, counts = np.unique(key, return_index=True, return_inverse=True,
                                          return_counts=True)
    i = first[counts == 2]
    j = np.bincount(inverse.ravel(), weights=np.arange(len(x)))[counts == 2].astype(np.int64)-i
    oriented = (x[i] == y[j]) & (x[j] == y[i]) & (i//3 != j//3)
    i, j = i[oriented], j[oriented]
    pair = np.full(len(x), -1, np.int64)
    pair[i] = j
    pair[j] = i
    return pair.reshape(-1, 3)


def _components(faces):
    if not len(faces):
        return
    x, y = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    n = int(faces.max())+1
    graph = csr_matrix((np.ones(len(x), bool), (x, y)), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    label = label[faces[:, 0]]
    order = np.argsort(label, kind="stable")
    yield from np.split(order, np.flatnonzero(np.diff(label[order]))+1)


def _cut(ids):
    return EditBatch(np.sort(ids).astype(np.uint32), np.empty((0, 3), np.uint32),
                     np.empty((0, 3), np.int32), np.empty((0, 3), np.uint32),
                     np.empty(0, np.uint32), np.empty((0, 3, 2), np.uint16),
                     np.empty((0, 3), np.uint8), np.empty(0, np.uint8))


def _safe_delta(target, start, step):
    q = np.rint((target-start)/step)
    if not np.isfinite(q).all() or np.max(np.abs(q)) >= 2**31-4:
        raise ValueError("Unrepresentable displacement")
    return q.astype(np.int32)


def _normal(tri):
    return np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])


def _positive_area(tri, normal):
    return np.all(np.sum(_normal(tri)*normal, axis=1) > .005*np.sum(normal*normal, axis=1))


def _split(patch, source, edge, neighbor, target, color, confidence, step, bc):
    """Split an interior point, or the common edge of two faces using both charts."""
    pair = neighbor >= 0
    rows = [source, neighbor//3] if pair else [source]
    anchors, faces, uv, sources = [], [], [], []
    corners = {}
    for k, face in enumerate(rows):
        ix = edge if not k else neighbor % 3
        slots = []
        for j, vertex in enumerate(patch.faces[face]):
            if vertex not in corners:
                corners[vertex] = len(anchors)
                anchors.append([face, *_CORNERS[j]])
            slots.append(corners[vertex])
        # The new vertex is appended last. Its UV on a shared edge must
        # be independently evaluated on the two different source charts.
        if pair:
            center = (_CORNERS[ix].astype(np.int32)*(32768 if k else 32767) +
                      _CORNERS[(ix+1) % 3].astype(np.int32)*(32767 if k else 32768))//65535
        else:
            center = bc
        if not k:
            anchor = [face, *center]
        for j in range(3):
            if pair and j == ix:
                continue
            h = (j+1) % 3
            faces.append([slots[j], slots[h], -1])
            uv.append([_CORNERS[j], _CORNERS[h], center])
            sources.append(face)
    if len(anchors) != 3+int(pair):
        return None
    anchors.append(anchor)
    anchors = np.asarray(anchors, np.uint32)
    faces = np.array(faces, np.int32)
    faces[:, 2] = len(anchors)-1
    start = origins(patch, anchors)
    normal = _normal(patch.vertices[patch.faces[sources]])
    delta = np.zeros_like(anchors, dtype=np.int32)
    delta[-1] = _safe_delta(target, start[-1], step)
    # Exactly one point moves. Projected area is linear in t, so checking
    # all endpoints bounds the entire split, reversal and precision morph.
    for q in (delta, 4*((delta.astype(np.int64)+2)//4)):
        if not q[-1].any() or not _positive_area((start+step*q)[faces], normal):
            return None
    rgb = np.zeros_like(anchors, dtype=np.uint8)
    rgb[-1] = color
    return EditBatch(np.sort(rows).astype(np.uint32), anchors, delta, faces.astype(np.uint32),
                     np.asarray(sources, np.uint32), np.array(uv, np.uint16), rgb,
                     np.full(len(faces), round(confidence*255), np.uint8))


def _contacts(patch, gaps, points, limit):
    """Find nearby retained corners. Only the sub-pitch uncertainty can be welded."""
    kept = np.flatnonzero(~gaps)
    if not len(kept):
        return None
    vertices, first = np.unique(patch.faces[kept].ravel(), return_index=True)
    distance, index = cKDTree(patch.vertices[vertices]).query(points)
    occurrence = first[index]
    return distance, kept[occurrence//3], occurrence % 3, distance <= limit


def _island(patch, proposal, ids, step, contacts=None):
    """Grow a disconnected measured sheet from a single on-parent anchor."""
    used, local = np.unique(proposal.faces[ids].ravel(), return_inverse=True)
    faces = local.reshape(-1, 3).astype(np.uint32)
    pts = proposal.vertices[used]
    weld = None
    if contacts is not None:
        distance, owner, corner, eligible = contacts
        weld = distance[used].argmin()
        nearest = used[weld]
        if not eligible[nearest]:
            return None
        face, bc = owner[nearest], _CORNERS[corner[nearest]]
    else:
        center = used[np.linalg.norm(proposal.anchors[used]-pts.mean(axis=0), axis=1).argmin()]
        face = proposal.vertex_parents[center]
        bc = _quantize(patch.vertices[patch.faces[[face]]], proposal.anchors[[center]])[0]
    anchors = np.tile(np.array([face, *bc], np.uint32), (len(used), 1))
    start = origins(patch, anchors)
    delta = _safe_delta(pts, start, step)
    if weld is not None:
        delta[weld] = 0
    normal = _normal(pts[faces])
    # A common origin makes the growing area quadratic in the morph amount.
    # During precision interpolation its Bernstein coefficients must all be positive.
    fine = (start + step*delta)[faces]
    coarse = (start + (step*4)*((delta.astype(np.int64)+2)//4))[faces]
    middle = 2*_normal((fine+coarse)*.5)-.5*(_normal(coarse)+_normal(fine))
    if (not _positive_area(coarse, normal) or not _positive_area(fine, normal)
            or not np.all(np.sum(middle*normal, axis=1) > 0)):
        return None
    sources = proposal.parents[ids].astype(np.uint32)
    charts = patch.vertices[patch.faces[np.repeat(sources, 3)]]
    uv = _quantize(charts, proposal.anchors[used][faces.ravel()]).reshape(-1, 3, 2)
    confidence = np.rint(255*proposal.confidence[used][faces].min(axis=1)).astype(np.uint8)
    return EditBatch(np.empty(0, np.uint32), anchors, delta, faces, sources, uv,
                     proposal.colors[used], confidence)


def _morton(x):
    """Interleave three 10-bit coordinates for spatially local range requests."""
    code = np.zeros(len(x), np.int64)
    for i in range(10):
        for axis in range(3):
            code |= ((x[:, axis] >> i) & 1) << (3*i+axis)
    return code


def build_edits(patch, proposal, *, step=.002, min_views=3, min_confidence=.75,
                min_component=3, min_gain=.04):
    """Yield independent edits in benefit bands with a spatial order inside each.

    Keep unknowns intact. Only a verified clear line of sight can delete a face.
    A near-surface sample can change connectivity while reusing the perimeter.
    A separate layer requires a connected, independently triangulated sheet.
    """
    if (not np.isfinite(step) or not 0 < step <= .25 or not 0 <= min_confidence <= 1
            or min_views < 3 or min_component < 1 or not 0 <= min_gain <= 2):
        raise ValueError("Invalid edit settings")
    s = proposal
    adj = _adjacency(patch.faces)
    gaps = s.gaps & (s.gap_support >= min_views) & (s.gap_veto == 0) & (adj >= 0).all(axis=1)
    if not len(s.faces):
        return
    used = gaps.copy()
    reliable = ((s.support >= min_views) & (s.confidence >= min_confidence)
                & (s.foreground | gaps[s.vertex_parents]))
    evidence = s.primary_consistent & (s.photo_gain >= min_gain)
    valid = reliable[s.faces].all(axis=1) & (evidence[s.faces].sum(axis=1) >= 2)
    contacts = _contacts(patch, gaps, s.vertices, .6*s.stats["pitch"])
    candidates = np.flatnonzero(valid)
    groups, background = [], []
    backed = np.zeros(len(gaps), bool)
    for part in _components(s.faces[valid]):
        if len(part) < min_component:
            continue
        ids = candidates[part]
        points = np.unique(s.faces[ids])
        xyz = patch.vertices[patch.faces[s.vertex_parents[points]]]
        longest = np.linalg.norm(xyz-np.roll(xyz, 1, axis=1), axis=2).max(axis=1)
        close = s.displacement[points] <= .6*longest
        # Avoid separate, almost coplanar sheets that shimmer above the base.
        front = s.foreground[points].all()
        # A broad, near-parallel layer would sweep across a large area from
        # a single anchor. Fit its local relief directly into the surface.
        span = np.linalg.norm(np.ptp(s.vertices[points], axis=0))
        local = span <= max(12*s.stats["pitch"], 3*np.max(s.displacement[points]))
        if front and (not local or close.all() or contacts is None or not contacts[3][points].any()):
            uv = _quantize(xyz, s.anchors[points])
            for j in np.argsort(-s.confidence[points], kind="stable"):
                v = points[j]
                f = s.vertex_parents[v]
                if used[f] or not close[j] or not evidence[v]:
                    continue
                bc = uv[j]
                weights = np.array([65535-int(bc[0])-int(bc[1]), *bc])
                edge = (int(weights.argmin())+1) % 3
                other = adj[f, edge]
                if weights.min() > 10000 or other < 0 or used[other//3]:
                    other = -1
                batch = _split(patch, f, edge, other, s.vertices[v], s.colors[v],
                               s.confidence[v], step, bc)
                if batch is not None:
                    used[batch.remove] = True
                    groups.append((s.displacement[v]*s.confidence[v], s.anchors[v], batch))
        else:
            batch = _island(patch, s, ids, step, contacts if front else None)
            if batch is not None and not front:
                backed[s.vertex_parents[points]] = True
                background.append(batch)
            elif batch is not None:
                score = np.median(s.displacement[points]*s.confidence[points])
                groups.append((score, s.anchors[points].mean(axis=0), batch))
    # Decode the observed layer first, then reveal it. Never carve an
    # unsupported region just because a distant depth map contains a return.
    yield from background
    # One small rear island must not justify removing an arbitrarily large
    # connected region. Grow the supporting footprint by at most two shared
    # edges through independently verified empty space, never across a seam.
    for _ in range(2):
        adjacent = backed[np.maximum(adj, 0)//3] & (adj >= 0)
        backed |= gaps & adjacent.any(axis=1)
    cut = np.flatnonzero(backed & gaps)
    if len(cut):
        for block in np.array_split(cut, (len(cut)+15999)//16000):
            yield _cut(block)
    if groups:
        scores, centers, batches = zip(*groups)
        low = patch.vertices.min(axis=0)
        extent = np.maximum(np.ptp(patch.vertices, axis=0), step)
        grid = np.clip((np.asarray(centers)-low)*1023/extent, 0, 1023).astype(np.int64)
        bands = np.floor(np.log2(1+np.asarray(scores)/step))
        for i in np.lexsort((_morton(grid), -bands)):
            yield batches[i]
