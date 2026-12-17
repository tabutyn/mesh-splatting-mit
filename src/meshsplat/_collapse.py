"""Endpoint quadric simplification with a continuous orientation constraint.

The order of the input rows never changes. Original incident face lists
are spliced together at each merge, including faces that no longer survive
in the parent but will be visible at intermediate morph positions.
"""

import numpy as np

from ._entropy import njit


@njit(cache=True, inline="always")
def _cross(x, y, z, u, v, w):
    return y*w-z*v, z*u-x*w, x*v-y*u


@njit(cache=True)
def _initialize(xyz, faces, area_weight):
    n = len(xyz)
    # Symmetric homogeneous 4x4 plane quadrics, plus the summed weight.
    q = np.zeros((n, 11), np.float64)
    head = np.full(n, -1, np.int32)
    tail = np.full(n, -1, np.int32)
    links = np.full(faces.size, -1, np.int32)
    locked = np.zeros(n, np.uint8)
    for i in range(len(faces)):
        a, b, c = faces[i]
        x, y, z = _cross(xyz[b, 0]-xyz[a, 0], xyz[b, 1]-xyz[a, 1], xyz[b, 2]-xyz[a, 2],
                         xyz[c, 0]-xyz[a, 0], xyz[c, 1]-xyz[a, 1], xyz[c, 2]-xyz[a, 2])
        length = np.sqrt(x*x + y*y + z*z)
        for j in range(3):
            u, k = faces[i, j], 3*i+j
            links[k] = head[u]
            if head[u] == -1:
                tail[u] = k
            head[u] = k
        if length < 1.e-13:
            locked[a] = locked[b] = locked[c] = 1
            continue
        mass = length**area_weight
        x, y, z = x/length, y/length, z/length
        w = -(xyz[a, 0]*x + xyz[a, 1]*y + xyz[a, 2]*z)
        for j in range(3):
            u = faces[i, j]
            q[u, 0] += x*x*mass
            q[u, 1] += y*y*mass
            q[u, 2] += z*z*mass
            q[u, 3] += 2*x*y*mass
            q[u, 4] += 2*x*z*mass
            q[u, 5] += 2*y*z*mass
            q[u, 6] += 2*x*w*mass
            q[u, 7] += 2*y*w*mass
            q[u, 8] += 2*z*w*mass
            q[u, 9] += w*w*mass
            q[u, 10] += mass
    return q, head, tail, links, locked


@njit(cache=True)
def _boundaries(faces, head, links, locked, preserve):
    """Count incident faces per edge in linear space, including open surfaces."""
    stamp = np.full(len(head), -1, np.int32)
    counts = np.zeros(len(head), np.int32)
    boundary = np.zeros(len(head), np.uint8)
    for v in range(len(head)):
        k = head[v]
        opened = 0
        while k >= 0:
            for j in (1, 2):
                neighbor = faces[k//3, (k+j)%3]
                if stamp[neighbor] != v:
                    stamp[neighbor] = v
                    counts[neighbor] = 1
                    opened += 1
                else:
                    counts[neighbor] += 1
                    if counts[neighbor] == 2:
                        opened -= 1
                    else:
                        locked[v] = 1
            k = links[k]
        if opened:
            boundary[v] = 1
            if preserve or opened != 2:
                locked[v] = 1
    return boundary


@njit(cache=True)
def _compact(faces, live, root):
    n = 0
    for i in live:
        a, b, c = root[faces[i, 0]], root[faces[i, 1]], root[faces[i, 2]]
        if a != b and b != c and a != c:
            live[n] = i
            n += 1
    return n


@njit(cache=True)
def _candidates(xyz, faces, live, root, q, locked, border, score, dest, penalty, normalize):
    score.fill(np.inf)
    dest.fill(-1)
    for i in live:
        for k in range(3):
            a = root[faces[i, k]]
            if locked[a]:
                continue
            for j in (1, 2):
                b = root[faces[i, (k+j)%3]]
                if border[a] and not border[b]:
                    continue
                x, y, z = xyz[b]
                error = x*(q[a, 0]*x + q[a, 3]*y + q[a, 4]*z + q[a, 6])
                error += y*(q[a, 1]*y + q[a, 5]*z + q[a, 7]) + z*(q[a, 2]*z + q[a, 8]) + q[a, 9]
                length2 = (x-xyz[a, 0])**2 + (y-xyz[a, 1])**2 + (z-xyz[a, 2])**2
                value = max(0., error) + penalty*length2*q[a, 10]
                if normalize:
                    value /= max(1.e-15, q[a, 10])
                if value < score[a]:
                    score[a], dest[a] = value, b


@njit(cache=True)
def _oriented(xyz, ids, l, m, r, min_cosine):
    """Certify every time in [0, 1], allowing a collapse only at the end."""
    i, j, k = ids
    ux, uy, uz = xyz[j, 0]-xyz[i, 0], xyz[j, 1]-xyz[i, 1], xyz[j, 2]-xyz[i, 2]
    vx, vy, vz = xyz[k, 0]-xyz[i, 0], xyz[k, 1]-xyz[i, 1], xyz[k, 2]-xyz[i, 2]
    x, y, z = _cross(ux, uy, uz, vx, vy, vz)
    a = x*x + y*y + z*z
    if a <= 1.e-26:
        return False
    if l == m and m == r:
        return True
    px, py, pz = xyz[m, 0]-xyz[l, 0], xyz[m, 1]-xyz[l, 1], xyz[m, 2]-xyz[l, 2]
    qx, qy, qz = xyz[r, 0]-xyz[l, 0], xyz[r, 1]-xyz[l, 1], xyz[r, 2]-xyz[l, 2]
    c = 0.
    if l != m and m != r and l != r:
        cx, cy, cz = _cross(px, py, pz, qx, qy, qz)
        c = x*cx + y*cy + z*cz
        if c <= 0 or c*c < min_cosine**2*a*(cx*cx+cy*cy+cz*cz):
            return False
    x1, y1, z1 = _cross(ux, uy, uz, qx, qy, qz)
    x2, y2, z2 = _cross(px, py, pz, vx, vy, vz)
    b = x*(x1+x2) + y*(y1+y2) + z*(z1+z2)
    # Projected signed area is a(1-t)^2 + bt(1-t) + ct^2. For b < 0
    # the discriminant must be negative. Leave a margin at near-tangency.
    return b >= 0 or b*b < 3.999999999*a*c


@njit(cache=True)
def _allowed(xyz, faces, root, head, links, a, b, marks, border, min_cosine):
    k, shared, active, stamp = head[a], 0, 0, a+1
    while k >= 0:
        i, j = k//3, k%3
        ids = faces[i]
        x, y = root[ids[(j+1)%3]], root[ids[(j+2)%3]]
        if x != y and x != a and y != a:
            active += 1
            marks[x] = marks[y] = stamp
            if x == b or y == b:
                shared += 1
        l, m, r = root[ids[0]], root[ids[1]], root[ids[2]]
        if not _oriented(xyz, ids, b if l == a else l, b if m == a else m,
                         b if r == a else r, min_cosine):
            return False
        k = links[k]
    if not shared or shared > 2 or (border[a] and shared != 1) or active <= shared:
        return False
    # Only the opposite corners of the incident triangles may be common
    # neighbors. Exclude a tetrahedral cap and duplicate surviving faces.
    k, common = head[b], 0
    while k >= 0:
        i, j = k//3, k%3
        x, y = root[faces[i, (j+1)%3]], root[faces[i, (j+2)%3]]
        if x != y and x != b and y != b:
            if marks[x] == stamp:
                marks[x] = -stamp
                common += 1
            if marks[y] == stamp:
                marks[y] = -stamp
                common += 1
            if common > shared or (marks[x] == -stamp and marks[y] == -stamp):
                return False
        k = links[k]
    return common == shared


@njit(cache=True)
def _merge(order, dest, xyz, faces, root, q, head, tail, links, border, min_cosine, quota):
    marks = np.zeros(len(root), np.int32)
    busy = np.zeros(len(root), np.uint8)
    removed = 0
    for a in order:
        b = dest[a]
        if busy[a] or busy[b]:
            continue
        if not _allowed(xyz, faces, root, head, links, a, b, marks, border, min_cosine):
            continue
        k = head[a]
        while k >= 0:
            root[faces[k//3, k%3]] = b
            k = links[k]
        links[tail[b]], tail[b] = head[a], tail[a]
        for j in range(11):
            q[b, j] += q[a, j]
        busy[a] = busy[b] = 1
        removed += 1 if border[a] else 2
        if removed >= quota:
            break
    return removed


def collapse(xyz, faces, target, *, area_weight=1., penalty=.025, normalize=False,
             preserve_boundary=False, min_cosine=.05):
    """Return the retained vertex ID for each child and surviving face IDs.

    The requested count is a target. Stop earlier when no admissible edge
    remains. Endpoints are always original samples on the same component.
    """
    if (not 0 <= area_weight <= 2 or not 0 <= penalty <= 10 or not 0 <= min_cosine <= 1
            or type(target) is not int or not 1 <= target <= len(faces)):
        raise ValueError("Invalid simplification parameters")
    n = len(xyz)
    q, head, tail, links, locked = _initialize(xyz, faces, area_weight)
    border = _boundaries(faces, head, links, locked, preserve_boundary)
    root = np.arange(n, dtype=np.int32)
    live = np.arange(len(faces), dtype=np.int32)
    score, dest = np.empty(n, np.float64), np.empty(n, np.int32)
    while len(live) > target:
        _candidates(xyz, faces, live, root, q, locked, border, score, dest, penalty, normalize)
        ids = np.flatnonzero(dest >= 0).astype(np.int32)
        order = ids[np.argsort(score[ids], kind="stable")]
        if not _merge(order, dest, xyz, faces, root, q, head, tail, links,
                      border, min_cosine, len(live)-target):
            break
        live = live[:_compact(faces, live, root)]
    if not len(live):
        raise ValueError("Simplification left no triangles")
    return root, live.copy()
