"""Resample a child's photographic charts onto an endpoint-collapse parent."""

import json
import struct

import numpy as np

from ._collapse import _cross
from ._entropy import njit
from .base_charts import pixels


def read_charts(source, count):
    charts = np.empty((count, 4, 4, 3), np.uint8)
    with source.open("rb") as f:
        _, size = struct.unpack("<4sI", f.read(8))
        header = json.loads(f.read(size))
        f.seek(header["geometryBytes"], 1)
        start = 0
        for page in header["pages"]:
            atlas = pixels(f.read(page["bytes"]), page)
            h, w = atlas.shape[:2]
            n = page["triangles"]
            ids = np.arange(n)
            charts[start:start+n] = atlas.reshape(h//4, 4, w//4, 4, 3)[ids//(w//4), :, ids%(w//4)]
            start += n
    return charts


@njit(cache=True)
def _incident(faces, roots):
    # Visit each triangle once per incident cluster, even on a folded sheet.
    head = np.full(len(roots), -1, np.int32)
    links = np.empty(faces.size, np.int32)
    for i in range(len(faces)):
        for j in range(3):
            v = roots[faces[i, j]]
            if (j and v == roots[faces[i, 0]]) or (j == 2 and v == roots[faces[i, 1]]):
                continue
            k = 3*i+j
            links[k], head[v] = head[v], k
    return head, links


@njit(cache=True, inline="always")
def _project(du, dv, uu, uv, vv, det):
    """Closest barycentric pair, including the three boundary segments."""
    b, c = (du*vv-dv*uv)/det, (dv*uu-du*uv)/det
    if b >= 0 and c >= 0 and b+c <= 1:
        return b, c
    b, c = min(1., max(0., du/uu)), 0.
    best = b*(b*uu-2*du)
    s = min(1., max(0., dv/vv))
    loss = s*(s*vv-2*dv)
    if loss < best:
        best, b, c = loss, 0., s
    s = min(1., max(0., (dv-du+uu-uv)/(uu+vv-2*uv)))
    t = 1.-s
    loss = t*(t*uu-2*du) + s*(s*vv-2*dv) + 2*t*s*uv
    return (t, s) if loss < best else (b, c)


@njit(cache=True)
def _raster(xyz, faces, charts, roots, source, head, links):
    # A 4x4 chart needs ten triangular samples and three edge-filter taps.
    # Gather only from faces attached to this parent's three clusters.
    taps = np.empty((13, 3), np.float64)
    targets = np.empty((13, 2), np.int32)
    best = np.empty(13, np.float64)
    out = np.empty((len(source), 4, 4, 3), np.uint8)
    for idx in range(len(source)):
        original = source[idx]
        a, b, c = roots[faces[original, 0]], roots[faces[original, 1]], roots[faces[original, 2]]
        px, py, pz = _cross(xyz[b, 0]-xyz[a, 0], xyz[b, 1]-xyz[a, 1], xyz[b, 2]-xyz[a, 2],
                             xyz[c, 0]-xyz[a, 0], xyz[c, 1]-xyz[a, 1], xyz[c, 2]-xyz[a, 2])
        area = np.sqrt(px*px+py*py+pz*pz)
        out[idx] = charts[original]
        if area <= 1.e-13:
            continue
        best.fill(np.inf)
        t = 0
        for y in range(4):
            for x in range(4):
                if x+y <= 4:
                    pad = .5 if x+y == 4 else 0.
                    u, v = (x-pad)/3., (y-pad)/3.
                    for j in range(3):
                        taps[t, j] = (1.-u-v)*xyz[a, j] + u*xyz[b, j] + v*xyz[c, j]
                    targets[t, 0], targets[t, 1] = y, x
                    t += 1
        for corner in range(3):
            cluster = a if corner == 0 else b if corner == 1 else c
            k = head[cluster]
            while k >= 0:
                i = k//3
                k = links[k]
                l, m, r = faces[i]
                if corner and (roots[l] == a or roots[m] == a or roots[r] == a):
                    continue
                if corner == 2 and (roots[l] == b or roots[m] == b or roots[r] == b):
                    continue
                ux, uy, uz = xyz[m, 0]-xyz[l, 0], xyz[m, 1]-xyz[l, 1], xyz[m, 2]-xyz[l, 2]
                vx, vy, vz = xyz[r, 0]-xyz[l, 0], xyz[r, 1]-xyz[l, 1], xyz[r, 2]-xyz[l, 2]
                nx, ny, nz = _cross(ux, uy, uz, vx, vy, vz)
                det = nx*nx+ny*ny+nz*nz
                dot = nx*px+ny*py+nz*pz
                if dot <= 0 or det <= 1.e-26:
                    continue
                uu, vv, uv = ux*ux+uy*uy+uz*uz, vx*vx+vy*vy+vz*vz, ux*vx+uy*vy+uz*vz
                if uu+vv <= 2*uv:
                    continue
                # Favor similarly oriented source material at silhouettes.
                penalty = .005*area*(1.-dot/(np.sqrt(det)*area))
                for t in range(13):
                    dx, dy, dz = taps[t, 0]-xyz[l, 0], taps[t, 1]-xyz[l, 1], taps[t, 2]-xyz[l, 2]
                    du, dv = dx*ux+dy*uy+dz*uz, dx*vx+dy*vy+dz*vz
                    u, v = _project(du, dv, uu, uv, vv, det)
                    dx -= u*ux + v*vx
                    dy -= u*uy + v*vy
                    dz -= u*uz + v*vz
                    error = dx*dx+dy*dy+dz*dz+penalty
                    if error >= best[t]:
                        continue
                    best[t] = error
                    y, x = targets[t]
                    ix, iy = min(2, int(3*u)), min(2, int(3*v))
                    fx, fy = 3*u-ix, 3*v-iy
                    for j in range(3):
                        top = (1-fx)*charts[i, iy, ix, j] + fx*charts[i, iy, ix+1, j]
                        low = (1-fx)*charts[i, iy+1, ix, j] + fx*charts[i, iy+1, ix+1, j]
                        out[idx, y, x, j] = int(.5 + (1-fy)*top + fy*low)
        out[idx, 2, 3] = out[idx, 1, 3]
        out[idx, 3, 2] = out[idx, 3, 1]
        out[idx, 3, 3] = out[idx, 2, 2]
    return out


def resample(xyz, faces, charts, roots, source):
    return _raster(xyz, faces, charts, roots, source, *_incident(faces, roots))
