"""Optional parallel CPU traversal of the same four-face BVH as the CUDA path.

Only imported on demand. Each vertex owns an entire row of output, so no
workers ever update different bits of the same byte. Double precision keeps
parallel rays and small, distant triangles close to the NumPy reference.
"""

import math

import numpy as np
from numba import njit, prange


@njit(inline="always")
def _box(o, inverse, bounds, node):
    near, far = 0., math.inf
    for axis in range(3):
        lo = bounds[node, 0, axis]
        hi = bounds[node, 1, axis]
        if lo > hi:
            return False
        r = inverse[axis]
        if r == 0.:
            if o[axis] < lo or o[axis] > hi:
                return False
        else:
            a, b = (lo-o[axis])*r, (hi-o[axis])*r
            near = max(near, min(a, b))
            far = min(far, max(a, b))
            if near > far:
                return False
    return True


@njit(inline="always")
def _hit(o, d, v, ia, ib, ic):
    # Two-sided ray/triangle test with a length-relative determinant bound.
    ax, ay, az = v[ia, 0], v[ia, 1], v[ia, 2]
    ex, ey, ez = v[ib, 0]-ax, v[ib, 1]-ay, v[ib, 2]-az
    hx, hy, hz = v[ic, 0]-ax, v[ic, 1]-ay, v[ic, 2]-az
    ux, uy, uz = d[1]*hz-d[2]*hy, d[2]*hx-d[0]*hz, d[0]*hy-d[1]*hx
    det = ex*ux + ey*uy + ez*uz
    if abs(det) <= 1e-8*math.sqrt(ex*ex+ey*ey+ez*ez)*math.sqrt(hx*hx+hy*hy+hz*hz):
        return False
    sx, sy, sz = o[0]-ax, o[1]-ay, o[2]-az
    inv = 1./det
    x = (sx*ux+sy*uy+sz*uz)*inv
    if x < 0 or x > 1:
        return False
    tx, ty, tz = sy*ez-sz*ey, sz*ex-sx*ez, sx*ey-sy*ex
    y = (tx*d[0]+ty*d[1]+tz*d[2])*inv
    return y >= 0 and x+y <= 1 and (tx*hx+ty*hy+tz*hz)*inv > 0


@njit(inline="always")
def _same(v, i, j):
    return v[i, 0] == v[j, 0] and v[i, 1] == v[j, 1] and v[i, 2] == v[j, 2]


@njit
def _blocked(i, o, d, inverse, v, f, bounds):
    node, first = 1, len(bounds)//2
    while node:
        if _box(o, inverse, bounds, node):
            if node < first:
                node *= 2
                continue
            start = (node-first)*4
            for k in range(start, min(start+4, len(f))):
                ia, ib, ic = f[k, 0], f[k, 1], f[k, 2]
                if i != ia and i != ib and i != ic and _hit(o, d, v, ia, ib, ic):
                    if not (_same(v, i, ia) or _same(v, i, ib) or _same(v, i, ic)):
                        return True
        # A heap's first unfinished sibling follows its last left ancestor.
        while node & 1:
            node >>= 1
        if node:
            node += 1
    return False


@njit(parallel=True, nogil=True, cache=True)
def _trace(v, f, order, bounds, origins, directions, inverse, out):
    for row in prange(len(order)):
        i = order[row]
        for col in range(out.shape[1]):
            bits = 0
            for k in range(col*8, min((col+1)*8, len(directions))):
                if not _blocked(i, origins[i], directions[k], inverse[k], v, f, bounds):
                    bits |= 1 << (k % 8)
            out[i, col] = bits


def visibility(v, f, order, bounds, origins, directions):
    d = np.ascontiguousarray(directions, dtype=np.float64)
    inv = np.divide(1., d, out=np.zeros_like(d), where=d != 0.)
    out = np.empty((len(v), (len(d)+7)//8), np.uint8)
    _trace(np.ascontiguousarray(v, dtype=np.float64), f, order, bounds,
           np.ascontiguousarray(origins, dtype=np.float64), d, inv, out)
    return out
