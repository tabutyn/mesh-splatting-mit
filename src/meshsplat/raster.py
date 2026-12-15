"""CPU tile-free triangle rasterization and analytic soft splat derivatives."""

import numpy as np

from .core import Camera, Mesh

# Limit temporary storage for large or partially clipped projected triangles.
_BATCH = 200_000
_NEAR = 1e-6


def _fragments(mesh: Mesh, camera: Camera, radius: float):
    """Yield pixel, face, inverse-depth weights and inverse projected triangle.

    For projected homogeneous vertex rows H, q = [u,v,1] H^-1. The sum of q
    is inverse depth, and q / sum(q) is the perspective-correct barycentric.
    Each q component is also a linear edge equation in screen space.
    """
    h = camera.project(mesh.vertices)[mesh.faces]
    z = h[:, :, 2]
    candidate = z.max(axis=1) >= _NEAR
    if radius == 0:
        # A face crossing the camera plane otherwise scans the entire frame.
        # Test homogeneous half-spaces before division, matching CUDA. A
        # soft kernel may reach beyond these planes, so leave it untouched.
        for coord, extent in ((h[:, :, 0], camera.width), (h[:, :, 1], camera.height)):
            candidate &= coord.max(axis=1) >= 0
            candidate &= (coord - extent * z).min(axis=1) <= 0
    ids = np.flatnonzero(candidate)
    ids = ids[np.abs(np.linalg.det(h[ids])) > 1e-12]
    if not len(ids):
        return
    h, z = h[ids], z[ids]
    inv = np.linalg.inv(h)
    normals = np.maximum(np.linalg.norm(inv[:, :2, :], axis=1), 1e-18)
    bounds = [camera.width, camera.height]
    projected = h[:, :, :2] / np.maximum(z[:, :, None], _NEAR)
    # Expand by the bounding box of the offset edge intersections. Padding
    # vertices by radius alone would crop the corners of acute triangles.
    if radius:
        expanded = (np.eye(3)[None, :, :] * (1 + radius * (normals * z).sum(1)[:, None, None])
                    - radius * (normals * z)[:, None, :])
        projected = expanded @ projected
    lo = np.floor(projected.min(axis=1)).clip(0, bounds).astype(int)
    hi = np.ceil(projected.max(axis=1)).clip(0, bounds).astype(int)
    # Behind-camera vertices can project to the opposite side of the screen.
    crossing = z.min(axis=1) < _NEAR
    lo[crossing], hi[crossing] = 0, bounds
    width, height = (hi - lo).T
    end = np.cumsum(width * height, dtype=np.int64)
    for start in range(0, end[-1], _BATCH):
        indices = np.arange(start, min(start + _BATCH, end[-1]))
        f = np.searchsorted(end, indices, side="right")
        local = indices - end[f] + width[f] * height[f]
        x = lo[f, 0] + local % width[f]
        y = lo[f, 1] + local // width[f]
        q = (inv[f, 0] * (x + 0.5)[:, None] + inv[f, 1] * (y + 0.5)[:, None]
             + inv[f, 2])
        iz = q.sum(axis=1)
        # Match the relative edge tolerance of the CUDA z-buffer at any scale.
        inside = (q >= -radius * normals[f] - 1e-12 - 1e-9 * iz[:, None]).all(axis=1)
        use = inside & (iz > 0) & (iz <= 1 / _NEAR)
        if use.any():
            k = f[use]
            yield y[use] * camera.width + x[use], ids[k], q[use], inv[k] if radius else None


def rasterize(mesh: Mesh, camera: Camera):
    """Opaque two-sided z-buffer. Return flat pixel IDs, face IDs and weights."""
    size = camera.width * camera.height
    depth = np.zeros(size, dtype=np.float32)
    face = np.full(size, -1, dtype=int)
    weights = np.empty((size, 3))
    for p, f, q, _ in _fragments(mesh, camera, 0):
        iz = q.sum(axis=1)
        # Use the same single-precision depth key as CUDA. Inverting two
        # coplanar triangles can otherwise shift a shared edge by one ULP.
        key = iz.astype(np.float32)
        order = np.lexsort((f, -key, p))
        pick = order[np.r_[True, np.diff(p[order]) != 0]]
        pick = pick[key[pick] > depth[p[pick]]]
        pixel = p[pick]
        depth[pixel] = key[pick]
        face[pixel] = f[pick]
        weights[pixel] = q[pick] / iz[pick, None]
    pixel = np.flatnonzero(face >= 0)
    return pixel, face[pixel], weights[pixel]


def _prefix(values, starts):
    """Exclusive segmented sums for fragments sorted by pixel, then depth."""
    total = np.cumsum(values, axis=0) - values
    return total - total[starts]


def splat_loss(mesh: Mesh, camera: Camera, colors, target, background, radius: float, mask=None):
    """Half squared RGB error and its derivative w.r.t. shared world vertices.

    Treat depth order and the nearest edge index as piecewise constant. Use a
    compact smoothstep coverage kernel with a half-width measured in pixels.
    """
    if radius <= 0:
        raise ValueError("A positive splat radius is required")
    output = np.broadcast_to(background, (camera.width * camera.height, 3)).astype(float)
    gradient = np.zeros_like(mesh.vertices)
    blocks = list(_fragments(mesh, camera, radius))
    if not blocks:
        error = output - target.reshape(-1, 3)
        if mask is not None:
            error[~mask.ravel()] = 0
        return 0.5 * np.square(error).sum(), gradient

    pixel, face, q, inv = (np.concatenate(parts) for parts in zip(*blocks))
    order = np.lexsort((-q.sum(axis=1), pixel))
    pixel, face, q, inv = pixel[order], face[order], q[order], inv[order]
    rows = np.arange(len(pixel))
    starts = np.maximum.accumulate(np.where(np.r_[True, np.diff(pixel) != 0], rows, 0))

    lengths = np.maximum(np.linalg.norm(inv[:, :2], axis=1), 1e-18)
    edge = np.argmin(q / lengths, axis=1)
    norm = lengths[rows, edge]
    distance = q[rows, edge] / norm
    t = np.clip(0.5 + distance / (2 * radius), 0, 1)
    alpha = t**2 * (3 - 2 * t)
    remaining = np.maximum(1 - alpha, 1e-15)
    transmission = np.exp(_prefix(np.log(remaining), starts))

    verts = mesh.faces[face]
    positive = q.clip(min=0)
    denom = positive.sum(axis=1, keepdims=True)
    rgb = np.einsum("ni,nij->nj", positive / denom, colors[verts])
    # Writing the compositor as a sum of deviations also covers background rays.
    weighted = (transmission * alpha)[:, None] * (rgb - background)
    np.add.at(output, pixel, weighted)
    error = output - target.reshape(-1, 3)
    if mask is not None:
        error[~mask.ravel()] = 0
    g = error[pixel]

    # Occluded fragments lose weight as a nearer layer becomes opaque.
    after = output[pixel] - background - _prefix(weighted, starts) - weighted
    d_alpha = transmission[:, None] * (rgb - background) - after / remaining[:, None]
    d_distance = np.einsum("ni,ni->n", g, d_alpha) * (3 * t * (1 - t) / radius)
    # d(H^-1) = -H^-1 dH H^-1. Differentiate both the edge equation and
    # the length of its 2D normal, then add the color interpolation derivative.
    column = inv[rows, :, edge]
    dot = np.einsum("nij,ni->nj", inv[:, :2], column[:, :2])
    factor = -q / norm[:, None] + (distance / norm**2)[:, None] * dot
    d_h = (d_distance[:, None] * factor)[:, :, None] * column[:, None, :]
    d_q = np.einsum("nij,nj->ni", colors[verts] - rgb[:, None, :], g)
    d_q *= (q > 0) * (transmission * alpha)[:, None] / denom
    d_h -= q[:, :, None] * np.einsum("nij,nj->ni", inv, d_q)[:, None, :]
    np.add.at(gradient, verts, d_h @ (camera.intrinsics @ camera.rotation))
    return 0.5 * np.square(error).sum(), gradient
