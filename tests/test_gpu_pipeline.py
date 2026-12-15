"""CUDA geometry and atlas regressions against independent CPU paths."""

import numpy as np
import pytest

from meshsplat import Camera, Mesh, View, cuda, fit, render
from meshsplat.bake import bake
from meshsplat.gpu_geometry import splat_loss as gpu_loss
from meshsplat.raster import splat_loss


@pytest.fixture(scope="module", autouse=True)
def require_driver():
    if not cuda.available():
        pytest.skip("CUDA driver or optional runtime unavailable")


@pytest.mark.parametrize("case", ["layers", "clipped", "behind", "masked"])
def test_gpu_soft_loss_and_vertex_derivatives(case):
    c = Camera(36, 31, 33, 29, 15, 16, np.eye(3), [0.1, 0.02, 0])
    tri = np.array([[-0.52, -0.36, 1.2], [0.45, -0.49, 1.7], [0.16, 0.6, 1.6]])
    m = Mesh(np.vstack((tri, tri * 1.7 + [0.1, 0.14, 0.6], [[-0.52, 0.49, 1.3]])),
             [[0, 1, 2], [3, 4, 5], [0, 2, 6], [0, 0, 0]])
    if case == "clipped":
        m.vertices[2, 2] = -0.2
    if case == "behind":
        m.vertices[:, 2] = -1
    rng = np.random.default_rng(543)
    mask = rng.random((31, 36)) < 0.7 if case == "masked" else None
    args = m, c, rng.random(m.vertices.shape), rng.random((31, 36, 3)), [0.1, 0.3, 0], 1.25, mask
    loss, grad = splat_loss(*args)
    actual_loss, actual_grad = gpu_loss(*args)
    assert actual_loss == pytest.approx(loss, rel=1e-9)
    np.testing.assert_allclose(actual_grad, grad, atol=1e-6, rtol=1e-6)


def test_gpu_geometry_and_directional_fit():
    c = Camera(72, 44, 45, 45, 31.2, 20, np.eye(3), [0, 0, 1])
    mesh = Mesh([[-0.6, -0.5, 0.5], [0.7, -0.25, 0.3], [0, 0.85, 0.25]], [[0, 1, 2]])
    y, x = np.indices((44, 72))
    v = View("test", c, np.dstack((x / 71, y / 43, np.ones_like(x) * 0.2)))
    host, device = [fit(mesh, [v], steps=6, texture=3, backend=b) for b in ("cpu", "cuda")]
    assert np.linalg.norm(device.mesh.vertices - mesh.vertices) > 0.01
    np.testing.assert_allclose(device.mesh.vertices, host.mesh.vertices, atol=2e-5)
    np.testing.assert_allclose(render(device, c), render(host, c), atol=0.001)


def test_gpu_atlas_fusion_matches_masked_bilinear_cpu():
    verts = [[-1, 0, -1], [1, 0.2, -1], [-1, -0.12, 1], [1, 0, 1]]
    mesh = Mesh(verts, [[0, 2, 1], [2, 3, 1]])
    y, x = np.indices((90, 120))
    rgb = np.dstack((x / 119, y / 89, np.ones_like(x) * 0.7))
    views = []
    for i, shift in enumerate([0.12, -0.13, 0.45, 12.0]):
        camera = Camera(120, 90, 94, 91, 55.3, 45.1, [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
                        [shift, 0, 2])
        views.append(View(str(i), camera, rgb * (1 - i * 0.1), None if i == 1 else x > 30))
    base = np.full((4, 3), 0.2)
    a, cov, stats = bake(mesh, base, views, resolution=48)
    b, actual, gpu_stats = bake(mesh, base, iter(views), resolution=48, backend="cuda")
    assert stats["contributing_cameras"] == gpu_stats["contributing_cameras"] == 3
    assert gpu_stats["accepted_samples"] == pytest.approx(stats["accepted_samples"], rel=0.0005)
    assert (np.asarray(actual[0]) == np.asarray(cov[0])).mean() > 0.999
    diff = np.abs(np.asarray(a.textures[0], dtype=float) - np.asarray(b.textures[0], dtype=float))
    assert diff.mean() < 0.05
