"""Alternating geometry refinement and regularized linear appearance fitting."""

import numpy as np
from scipy.sparse import csr_matrix, vstack

from .core import Mesh, Model
from .raster import splat_loss
from .render import observations
from .topology import refine


def _solve(a, target, prior, penalty, iterations=64):
    """Jacobi-preconditioned CG on the normal equations, batched over RGB.

    Avoid forming A.T @ A, which couples neighboring textures and SH terms.
    Solve for a correction to the prior so unseen coefficients stay unchanged.
    """
    def dot(x, y):
        return np.einsum("ij,ij->j", x, y)

    at = a.T
    diagonal = np.bincount(a.indices, weights=a.data**2, minlength=a.shape[1])
    precondition = 1.0 / (diagonal[:, None] + penalty)
    x = prior.copy()
    r = at @ (target - a @ x)
    p = r * precondition
    rz = dot(r, p)
    tolerance = np.maximum(1e-20, 1e-12 * rz)
    for _ in range(iterations):
        if np.all(rz <= tolerance):
            break
        action = at @ (a @ p) + penalty * p
        step = np.where(rz > tolerance, rz / np.maximum(dot(p, action), 1e-30), 0)
        x += p * step
        r -= action * step
        z = r * precondition
        new_rz = dot(r, z)
        p = z + p * (new_rz / np.maximum(rz, 1e-30))
        rz = new_rz
    return x


def _observed_columns(a):
    """Compact a newly assembled CSR matrix after masking and sampling.

    Columns with no nonzero observation have a zero optimal correction to
    their prior under the diagonal regularizer. Keep the original column order.
    """
    a.eliminate_zeros()
    used = np.zeros(a.shape[1], dtype=bool)
    used[a.indices] = True
    columns = np.flatnonzero(used)
    if len(columns) == a.shape[1]:
        return a, columns
    rank = np.cumsum(used, dtype=a.indices.dtype)
    indices = rank[a.indices] - 1
    compact = csr_matrix((a.data, indices, a.indptr), shape=(a.shape[0], len(columns)))
    return compact, columns


def _appearance(mesh, views, background, terms, resolution, max_samples):
    matrices, targets, faces = [], [], []
    rng = np.random.default_rng(0)
    for view in views:
        pixel, face, a = observations(mesh, view.camera, terms, resolution)
        if view.mask is not None:
            valid = view.mask.ravel()[pixel]
            pixel, face, a = pixel[valid], face[valid], a[valid]
        limit = max(1, max_samples // len(views))
        if len(pixel) > limit:
            selected = np.sort(rng.choice(len(pixel), limit, replace=False))
            pixel, face, a = pixel[selected], face[selected], a[selected]
        matrices.append(a)
        targets.append(view.image.reshape(-1, 3)[pixel])
        faces.append(face)
    if not any(len(f) for f in faces):
        raise ValueError("No mesh hits in training images. Check poses, scale and mesh alignment")
    a = vstack(matrices, format="csr")
    del matrices
    a, columns = _observed_columns(a)
    target = np.concatenate(targets)
    n = len(mesh.vertices) * terms
    constant = (columns < n) & (columns % terms == 0)
    prior = np.zeros((len(columns), 3))
    prior[constant] = 0.5
    penalty = np.where(constant, 0.02, np.where(columns < n, 2.0, 0.15))
    active = _solve(a, target, prior, penalty[:, None])
    error = np.square(a @ active - target).sum(axis=1)
    scores = np.bincount(np.concatenate(faces), weights=error, minlength=len(mesh.faces))
    # Expand once for compatibility with rendering, export and checkpoints.
    x = np.zeros((n + len(mesh.faces) * resolution**2, 3))
    x[:n:terms] = 0.5
    x[columns] = active
    model = Model(mesh, x[:n].reshape(-1, terms, 3),
                  x[n:].reshape(len(mesh.faces), resolution, resolution, 3), background)
    return model, scores


def _geometry(mesh, views, background, steps, max_samples, appearance, gradient):
    """Adam on shared positions with a local edge-length trust region."""
    initial = mesh.vertices.copy()
    scale = np.full(len(initial), np.inf)
    for a, b in zip(mesh.faces.T, np.roll(mesh.faces, 1, axis=1).T):
        lengths = np.linalg.norm(initial[a] - initial[b], axis=1)
        np.minimum.at(scale, a, lengths)
        np.minimum.at(scale, b, lengths)
    scale[~np.isfinite(scale)] = 0
    scale = scale[:, None]
    first = np.zeros_like(initial)
    second = np.zeros_like(initial)
    rng = np.random.default_rng(0)
    for i in range(steps):
        if i % len(views) == 0:
            order = rng.permutation(len(views))
        if i % max(8, len(views)) == 0:
            model, _ = appearance(mesh, views, background, 1, 0, max_samples)
            colors = model.coefficients[:, 0].clip(0, 1)
        view = views[order[i % len(views)]]
        progress = i / max(1, steps - 1)
        _, grad = gradient(mesh, view.camera, colors, view.image, background,
                           radius=1.8 - 1.35 * progress, mask=view.mask)
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad**2
        direction = first / (1 - 0.9**(i + 1)) / (np.sqrt(second / (1 - 0.999**(i + 1))) + 1e-8)
        delta = mesh.vertices - initial - (0.025 - 0.022 * progress) * scale * direction
        bound = 0.3 * scale / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-12)
        mesh = Mesh(initial + delta * np.minimum(1, bound), mesh.faces)
    return mesh


def fit(mesh: Mesh, views, *, background=(0, 0, 0), steps=24, face_budget=None,
        texture=6, directional=True, max_samples=500_000, backend="cpu") -> Model:
    """Fit an opaque mesh to calibrated RGB views. Does not mutate the input."""
    if not views or steps < 0 or max_samples < len(views):
        raise ValueError("Need training views, nonnegative steps and at least one sample per view")
    if texture != 0 and not 2 <= texture <= 64:
        raise ValueError("Texture resolution must be 0 or between 2 and 64")
    background = np.asarray(background, dtype=float)
    if (background.shape != (3,) or not np.isfinite(background).all()
            or (background < 0).any() or (background > 1).any()):
        raise ValueError("Background must be an RGB triple in [0, 1]")
    for v in views:
        if v.image.shape != (v.camera.height, v.camera.width, 3) or not np.isfinite(v.image).all():
            raise ValueError(f"Invalid RGB image for {v.name}")
        if v.mask is not None and (v.mask.shape != v.image.shape[:2] or v.mask.dtype != bool):
            raise ValueError(f"Invalid boolean mask for {v.name}")
    if face_budget is not None and face_budget < len(mesh.faces):
        raise ValueError(f"Face budget is below the initial {len(mesh.faces)} faces")
    if backend == "cuda":
        from .cuda import appearance
        from .gpu_geometry import splat_loss as gradient
    elif backend == "cpu":
        appearance, gradient = _appearance, splat_loss
    else:
        raise ValueError("Backend must be 'cpu' or 'cuda'")
    if steps:
        mesh = _geometry(mesh, views, background, steps, max_samples, appearance, gradient)
    if face_budget:
        while len(mesh.faces) < face_budget:
            _, scores = appearance(mesh, views, background, 1, 0, max_samples)
            updated = refine(mesh, scores, face_budget)
            if len(updated.faces) == len(mesh.faces):
                break
            mesh = updated
    model, _ = appearance(mesh, views, background, 4 if directional else 1, texture, max_samples)
    return model
