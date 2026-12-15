"""The z-buffer contract runs on CPU-only CI. GPU comparisons require CUDA."""

from types import SimpleNamespace

import numpy as np
import pytest

from meshsplat import Camera, Mesh, View, cuda, render
from meshsplat.fit import _appearance
from meshsplat.raster import rasterize


@pytest.fixture(scope="module")
def gpu():
    if not cuda.available():
        pytest.skip("CUDA driver or optional runtime unavailable")
    return cuda


def _layers():
    camera = Camera(16, 16, 8, 8, 8, 8, np.eye(3), np.zeros(3))
    quad = np.array([[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=float)
    # Three overlapping layers: depths 2, 1 and 1+1e-9. The last two
    # quantize to a tie, including pixels exactly on the shared diagonal.
    mesh = Mesh(np.vstack([quad * scale for scale in (2, 1 + 1e-9, 1)]),
                [[0, 1, 2], [2, 3, 0], [4, 5, 6], [6, 7, 4], [8, 9, 10], [10, 11, 8]])
    return mesh, camera


def test_cpu_depth_key_across_chunks(monkeypatch):
    monkeypatch.setattr("meshsplat.raster._BATCH", 61)
    mesh, camera = _layers()
    p, f, b = rasterize(mesh, camera)
    np.testing.assert_array_equal(p, np.arange(256))
    np.testing.assert_array_equal(f, np.where(p // 16 <= p % 16, 2, 3))
    np.testing.assert_allclose(b.sum(axis=1), 1, atol=1e-14, rtol=0)


def test_memory_preflight_rejects_impossible_allocations():
    mesh, camera = _layers()
    pool = SimpleNamespace(free_bytes=lambda: 0, get_limit=lambda: 0)
    cp = SimpleNamespace(get_default_memory_pool=lambda: pool,
                         cuda=SimpleNamespace(runtime=SimpleNamespace(memGetInfo=lambda: (256, 512))))
    with pytest.raises(RuntimeError, match="Reduce the texture"):
        cuda._check_memory(cp, mesh, [SimpleNamespace(camera=camera)], 100, 4, 100)


@pytest.mark.parametrize("crossing", [False, True])
def test_visibility_and_perspective(gpu, crossing):
    mesh, camera = _layers()
    if crossing:
        mesh = Mesh([[-0.4, -0.2, 1], [0.4, -0.2, 1.6], [0, 0.4, -0.1], [0, 0.1, -1]],
                    [[0, 1, 2], [0, 0, 1], [2, 3, 3]])
    cpu = rasterize(mesh, camera)
    device = gpu.rasterize(mesh, camera)
    assert len(cpu[0])
    for a, b in zip(cpu, device):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)


def _observations():
    mesh = Mesh([[-1.2, -1.1, 0], [1, -0.9, 0], [1, 1.1, 0], [-1.1, 1.2, 0],
                 [5, 0, 0], [6, 0, 0], [6, 1, 0]], [[0, 1, 2], [2, 3, 0], [4, 5, 6]])
    rng = np.random.default_rng(299)
    views = []
    for i in range(4):
        camera = Camera(48, 42, 41, 41, 24, 21, np.eye(3), [0.2*i-0.3, 0, 2.3])
        rgb = rng.random((42, 48, 3))
        mask = rng.random((42, 48)) > 0.4
        if i == 1:
            mask[:] = False
        views.append(View(str(i), camera, rgb, mask))
    return mesh, views


@pytest.mark.parametrize("terms,res", [(1, 0), (4, 0), (1, 4), (4, 5)])
def test_masked_subsampled_pcg_and_unseen_coefficients(gpu, terms, res):
    mesh, views = _observations()
    # 175 rows per camera, far fewer than the visible pixels. Different RNG
    # sequences, mask treatment or edge ownership change these SSEs materially.
    args = mesh, views, [0, 0, 0], terms, res, 701
    cpu, scores = _appearance(*args)
    model, actual = gpu.appearance(*args)
    np.testing.assert_allclose(actual, scores, atol=0.001, rtol=2e-5)
    np.testing.assert_allclose(render(model, views[0].camera), render(cpu, views[0].camera),
                               atol=5e-4, rtol=1e-4)
    np.testing.assert_array_equal(model.coefficients[4:, 0], 0.5)
    np.testing.assert_array_equal(model.coefficients[4:, 1:], 0)
    np.testing.assert_array_equal(model.residual[2], 0)
    assert actual[2] == 0


def test_all_invalid_and_zero_residual(gpu):
    mesh, views = _observations()
    with pytest.raises(ValueError, match="No mesh hits"):
        gpu.appearance(mesh, [views[1]], [0, 0, 0], 1, 0, 128)
    v = views[0]
    v.image[:] = 0.5
    model, errors = gpu.appearance(mesh, [v], [0, 0, 0], 4, 5, 128)
    np.testing.assert_array_equal(model.coefficients[:, 0], 0.5)
    np.testing.assert_array_equal(model.coefficients[:, 1:], 0)
    assert np.max(errors) < 1e-8


def test_streamed_color_prior_and_camera_counts(gpu):
    mesh, views = _observations()
    colors = np.full(mesh.vertices.shape, [0.27, 0.51, 0.82])
    counts = {}
    records = [SimpleNamespace(name=v.name, camera=v.camera) for v in views]
    args = mesh, records, [0, 0, 0], 4, 2, 400
    model, _ = gpu.appearance(*args, decoded=iter(views), colors=colors,
                              progress=counts.__setitem__)
    assert counts == {"0": 100, "1": 0, "2": 100, "3": 100}
    np.testing.assert_allclose(model.coefficients[4:, 0], colors[4:])
    np.testing.assert_array_equal(model.coefficients[4:, 1:], 0)
    with pytest.raises(ValueError, match="prior"):
        gpu.appearance(*args, decoded=iter(views), colors=colors*2)
    with pytest.raises(ValueError, match="Invalid CUDA RGB"):
        gpu.appearance(*args, decoded=reversed(views))
