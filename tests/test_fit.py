import numpy as np
import pytest
from scipy.sparse import csr_matrix

from meshsplat import Camera, Mesh, Model, View, fit, render
from meshsplat.assets import export_obj, read_obj
from meshsplat.fit import _solve
from meshsplat.topology import refine


def test_pcg_agrees_with_dense_regularized_solution():
    rng = np.random.default_rng(17)
    a = rng.normal(size=(40, 14))
    a[:, -1] = 0
    target = rng.random((40, 3))
    prior = rng.random((14, 3))
    penalty = 0.5 + rng.random((14, 1))
    result = _solve(csr_matrix(a), target, prior, penalty)
    direct = np.linalg.solve(a.T @ a + np.diag(penalty[:, 0]), a.T @ target + penalty * prior)
    np.testing.assert_allclose(result, direct, atol=1e-5)
    np.testing.assert_array_equal(result[-1], prior[-1])


def test_bisect_shared_edge_preserves_orientation_and_budget():
    mesh = Mesh([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]], [[0, 1, 2], [0, 2, 3]])
    scores = np.array([2.0, 1.0])
    assert len(refine(mesh, scores, 3).faces) == 2
    refined = refine(mesh, scores, 4)
    assert len(refined.vertices) == 5 and len(refined.faces) == 4
    assert all(4 in f and not {0, 2}.issubset(f) for f in refined.faces)
    a, b, c = refined.vertices[refined.faces].transpose(1, 0, 2)
    np.testing.assert_allclose(np.cross(b - a, c - a)[:, 2], 2)


def test_masks_and_serialization(tmp_path):
    cam = Camera(32, 32, 16, 16, 16, 16, np.eye(3), [0, 0, 1])
    mesh = Mesh([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [[0, 1, 2], [0, 2, 3]])
    rgb = np.full((32, 32, 3), [0.1, 0.8, 0.4])
    mask = np.ones((32, 32), dtype=bool)
    mask[:, :10] = False
    rgb[~mask] = 0
    view = View("test", cam, rgb, mask)
    model = fit(mesh, [view], steps=0, texture=0, directional=False)
    pred = render(model, cam)
    np.testing.assert_allclose(pred[mask], rgb[mask], atol=0.001)
    model.save(tmp_path / "test.npz")
    restored = Model.load(tmp_path / "test.npz")
    np.testing.assert_array_equal(render(restored, cam), pred)
    export_obj(restored, tmp_path / "test.obj")
    np.testing.assert_array_equal(read_obj(tmp_path / "test.obj").faces, mesh.faces)
    assert "map_Kd test.png" in (tmp_path / "test.mtl").read_text()
    assert (tmp_path / "test.png").is_file()
    mask[:] = False
    with pytest.raises(ValueError, match="No mesh hits"):
        fit(mesh, [view], steps=0)


def test_position_updates_improve_misaligned_triangle():
    c = Camera(56, 56, 48, 48, 28, 28, np.eye(3), [0, 0, 2])
    mesh = Mesh([[-0.8, -0.65, 0], [0.7, -0.55, 0], [-0.1, 0.76, 0]], [[0, 1, 2]])
    truth = Model(mesh, np.ones((3, 1, 3)), np.empty((1, 0, 0, 3)), [0, 0, 0])
    view = View("test", c, render(truth, c))
    shifted = Mesh(mesh.vertices + [0.08, 0.05, 0], mesh.faces)
    def mse(steps):
        pred = render(fit(shifted, [view], steps=steps, texture=0, directional=False), c)
        return np.mean((pred - view.image)**2)

    assert mse(24) < 0.6 * mse(0)
    np.testing.assert_allclose(shifted.vertices, mesh.vertices + [0.08, 0.05, 0])


@pytest.mark.parametrize("terms", [1, 4])
def test_compact_fit_matches_full_system_on_masked_and_unseen_faces(terms):
    from meshsplat.fit import _appearance, _observed_columns
    from meshsplat.render import observations

    cam = Camera(16, 16, 8, 8, 8, 8, np.eye(3), [0, 0, 1])
    mesh = Mesh([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [3, 3, 0]],
                [[0, 1, 2], [0, 2, 3], [1, 4, 2]])
    image = np.random.default_rng(45).random((16, 16, 3))
    y, x = np.indices((16, 16))
    mask = x > y
    view = View("masked", cam, image, mask)
    model, scores = _appearance(mesh, [view], np.zeros(3), terms, 6, 1000)
    pixels, face, a = observations(mesh, cam, terms, 6)
    valid = mask.ravel()[pixels]
    a = a[valid]
    target = image.reshape(-1, 3)[pixels[valid]]
    n = len(mesh.vertices) * terms
    prior = np.zeros((a.shape[1], 3))
    prior[:n:terms] = 0.5
    penalty = np.full((a.shape[1], 1), 0.15)
    penalty[:n] = 2
    penalty[:n:terms] = 0.02
    full = _solve(a, target, prior, penalty)
    actual = np.concatenate((model.coefficients.reshape(-1, 3), model.residual.reshape(-1, 3)))
    np.testing.assert_allclose(actual, full, atol=1e-10)
    np.testing.assert_array_equal(model.residual[1:], 0)
    np.testing.assert_array_equal(model.coefficients[3:, 0], 0.5)
    loss = np.square(a @ full - target).sum(axis=1)
    np.testing.assert_allclose(scores, np.bincount(face[valid], loss, minlength=3))
    compact, active = _observed_columns(a)
    assert len(active) < a.shape[1] / 2
    np.testing.assert_allclose(compact @ full[active], a @ full)
