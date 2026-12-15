import numpy as np
import pytest

from meshsplat import Camera, Mesh, Model, render
from meshsplat.raster import rasterize, splat_loss
from meshsplat.render import observations


def test_perspective_occlusion_and_chunking(monkeypatch):
    monkeypatch.setattr("meshsplat.raster._BATCH", 5)
    camera = Camera(6, 6, 1, 1, 0, 0, np.eye(3), np.zeros(3))
    tri = np.array([[0, 0, 1], [8, 0, 2], [0, 16, 4]])
    m = Mesh(np.vstack((tri * 2, tri)), [[0, 1, 2], [5, 4, 3], [0, 0, 1]])
    pixel, face, bary = rasterize(m, camera)
    assert np.all(face == 1)
    assert len(pixel) == 10
    # Pixel (0.5, 0.5) has screen weights 3/4, 1/8, 1/8. Divide by z.
    np.testing.assert_allclose(bary[0], np.array([1, 2, 24]) / 27)
    world = np.einsum("ni,nij->nj", bary, m.vertices[m.faces[face]])
    h = camera.project(world)
    np.testing.assert_allclose(h[:, :2] / h[:, 2:], np.c_[pixel % 6, pixel // 6] + 0.5)


def test_behind_and_near_crossing():
    camera = Camera(12, 12, 10, 10, 6, 6, np.eye(3), np.zeros(3))
    m = Mesh([[-0.4, -0.2, 1], [0.4, -0.2, 1], [0, 0.4, -0.1]], [[0, 1, 2]])
    pixels, _, b = rasterize(m, camera)
    assert len(pixels) and (b @ m.vertices[:, 2] > 0).all()
    m.vertices[:, 2] = -1
    assert len(rasterize(m, camera)[0]) == 0
    assert observations(m, camera, 4, 2)[2].shape == (0, 16)


def test_camera_plane_crossings_rejected_outside_each_side(monkeypatch):
    camera = Camera(8, 8, 4, 4, 4, 4, np.eye(3), np.zeros(3))
    visible = np.array([[-0.4, -0.2, 1], [0.4, -0.2, 1], [0, 0.4, -0.1]])
    right = np.array([[3, -1, 1], [3, 1, 1], [0.5, 0, -0.1]])
    left = right * [-1, 1, 1]
    mesh = Mesh(np.vstack((visible, right, left, right[:, [1, 0, 2]], left[:, [1, 0, 2]])),
                np.arange(15).reshape(-1, 3))
    expected = rasterize(Mesh(visible, [[0, 1, 2]]), camera)
    inverted = []
    original = np.linalg.inv

    def record(triangles):
        inverted.append(len(triangles))
        return original(triangles)

    monkeypatch.setattr(np.linalg, "inv", record)
    actual = rasterize(mesh, camera)
    assert inverted == [1]
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b)


@pytest.mark.parametrize("overlap", [False, True])
def test_soft_gradient_is_finite_difference_of_composited_loss(overlap):
    rng = np.random.default_rng(12)
    camera = Camera(32, 28, 26, 27, 16, 14, np.eye(3), np.zeros(3))
    mesh = Mesh([[-0.32, -0.3, 1.32], [0.68, -0.5, 1.6], [0.22, 0.66, 1.3],
                 [-0.7, 0.67, 2.1]], [[0, 1, 2], [0, 2, 3]])
    if overlap:
        mesh = Mesh(np.vstack((mesh.vertices, mesh.vertices[:3] * 1.8 + [0.09, 0.035, 0.02])),
                    [[0, 1, 2], [0, 2, 3], [4, 5, 6]])
    colors = rng.random(mesh.vertices.shape)
    target = rng.random((28, 32, 3))
    mask = rng.random((28, 32)) > 0.1

    def loss():
        return splat_loss(mesh, camera, colors, target, [0.1, 0.2, 0.1], 1.1, mask)

    _, analytic = loss()
    numeric = np.empty_like(analytic)
    h = 1e-6
    for i in np.ndindex(analytic.shape):
        old = mesh.vertices[i]
        mesh.vertices[i] = old + h
        plus = loss()[0]
        mesh.vertices[i] = old - h
        minus = loss()[0]
        mesh.vertices[i] = old
        numeric[i] = (plus - minus) / (2 * h)
    np.testing.assert_allclose(analytic, numeric, atol=2e-5, rtol=1e-5)


def test_linear_observations_match_opaque_renderer():
    rng = np.random.default_rng(32)
    c = Camera(32, 28, 26, 27, 16, 14, np.eye(3), [0, 0, 2])
    m = Mesh([[-1, -1, 0], [1, -1, 0], [0, 1, 0.3]], [[0, 1, 2]])
    model = Model(m, rng.normal(0, 0.02, (3, 4, 3)), rng.random((1, 5, 5, 3)) * 0.2, [0, 0, 0])
    model.coefficients[:, 0] += 0.4
    pixel, _, a = observations(m, c, 4, 5)
    x = np.vstack((model.coefficients.reshape(-1, 3), model.residual.reshape(-1, 3)))
    np.testing.assert_allclose(a @ x, render(model, c).reshape(-1, 3)[pixel], atol=1e-10)
