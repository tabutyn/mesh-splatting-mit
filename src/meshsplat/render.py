"""Opaque rendering and the matching linear RGB observation model."""

import numpy as np
from scipy.sparse import csr_matrix

from .core import Camera, Mesh, Model
from .raster import rasterize


def _basis(mesh, camera, terms):
    basis = np.ones((len(mesh.vertices), terms))
    if terms == 4:
        direction = camera.center - mesh.vertices
        basis[:, 1:] = direction / np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-12)
    return basis


def _texels(face, bary, resolution):
    """Bilinear lookup on per-face grids with u=b1 and v=b2."""
    uv = bary[:, 1:] * (resolution - 1)
    xy = np.floor(uv).astype(int).clip(0, resolution - 2)
    u, v = (uv - xy).T
    base = (face * resolution + xy[:, 1]) * resolution + xy[:, 0]
    indices = base[:, None] + [0, 1, resolution, resolution + 1]
    weights = np.column_stack(((1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v))
    return indices, weights


def observations(mesh: Mesh, camera: Camera, terms: int, resolution: int):
    """Build sparse rows only for the nearest visible hit at each pixel."""
    pixel, face, bary = rasterize(mesh, camera)
    vertices = mesh.faces[face]
    count = terms * len(mesh.vertices)
    columns = (terms * vertices[:, :, None] + np.arange(terms)).reshape(-1, 3 * terms)
    values = (bary[:, :, None] * _basis(mesh, camera, terms)[vertices]).reshape(-1, 3 * terms)
    if resolution:
        texels, weights = _texels(face, bary, resolution)
        columns = np.column_stack((columns, count + texels))
        values = np.column_stack((values, weights))
    stride = columns.shape[1]
    rows = np.arange(len(pixel) + 1) * stride
    matrix = csr_matrix((values.ravel(), columns.ravel(), rows),
                        shape=(len(pixel), count + len(mesh.faces) * resolution**2))
    return pixel, face, matrix


def shade(model: Model, face, bary, camera=None):
    """Evaluate the surface. Omitting the camera bakes the constant term."""
    color = model.coefficients[:, 0]
    if camera is not None and model.coefficients.shape[1] == 4:
        color = np.einsum("ij,ijk->ik", _basis(model.mesh, camera, 4), model.coefficients)
    rgb = np.einsum("ij,ijk->ik", bary, color[model.mesh.faces[face]])
    resolution = model.residual.shape[1]
    if resolution:
        ids, weights = _texels(face, bary, resolution)
        rgb += np.einsum("ij,ijk->ik", weights, model.residual.reshape(-1, 3)[ids])
    return rgb.clip(0, 1)


def render(model: Model, camera: Camera, *, backend="cpu"):
    if backend == "cuda":
        from .cuda import rasterize as visibility
    elif backend == "cpu":
        visibility = rasterize
    else:
        raise ValueError("Backend must be 'cpu' or 'cuda'")
    pixel, face, bary = visibility(model.mesh, camera)
    image = np.broadcast_to(model.background, (camera.width * camera.height, 3)).copy()
    image[pixel] = shade(model, face, bary, camera)
    return image.reshape(camera.height, camera.width, 3)
