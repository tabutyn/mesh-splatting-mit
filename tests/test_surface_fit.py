from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import minimum_filter
from scipy.spatial.transform import Rotation

from meshsplat.adaptive_surface import AdaptiveSurface, _Photo
from meshsplat.core import Camera
from meshsplat.lod_patch import Patch
from meshsplat.surface_fit import fit_surface


def _grid(n=18):
    x, y = np.meshgrid(np.linspace(-1., 1., n+1), np.linspace(-.85, .85, n+1))
    v = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 4.)))
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    f = np.concatenate((np.column_stack((i, i+n+1, i+1)),
                        np.column_stack((i+1, i+n+1, i+n+2))))
    locked = np.zeros(x.shape, bool)
    locked[[0, -1], :] = locked[:, [0, -1]] = True
    return Patch(v, f, np.arange(len(f)), None, None), locked.ravel()


def _wave(x, y):
    return .08*np.sin(3.7*x+.5)*np.cos(2.4*y)


def _field(*, eyes=(-.72, -.35, .05, .37, .69), values=None, bad=(), masked=(),
           missing=(), confidence=1., rotation=np.eye(3), shift=np.zeros(3)):
    photos = {}
    w, h, focal = 180, 120, 156.
    y, x = np.mgrid[:h, :w]
    dx = (x+.5-w/2)/focal
    dy = (y+.5-h/2)/focal
    for k, eye in enumerate(eyes):
        name = str(k)
        center = np.array([eye, 0, 0]) @ rotation.T + shift
        c = Camera(w, h, focal, focal, w/2, h/2, rotation.T, -rotation.T @ center)
        depth = np.full_like(dx, 4.)
        if values is None:
            for _ in range(10):
                depth[:] = 4.+_wave(eye+depth*dx, depth*dy)
        else:
            depth[:] = 4.+values[k]
        if k in bad:
            depth[:] = 2.4
        gray = np.full((h, w), 0 if k in masked else 128, np.uint8)
        minimum = minimum_filter(depth, 3, mode="constant")
        conf = np.full_like(dx, confidence)
        if k in missing:
            depth = minimum = conf = None
        photos[name] = _Photo(name, c, Path(name), gray, depth, minimum, conf)

    def load(name, photo_only=False):
        p = photos[name]
        return p if (p.depth is not None or photo_only) else None

    return AdaptiveSurface({name: p.camera for name, p in photos.items()}, load)


def test_fits_both_signs_of_smooth_relief_while_locking_seams():
    patch, locked = _grid()
    before = patch.vertices.copy()
    fit = fit_surface(_field(), patch)
    assert fit.dtype == np.float64 and fit.shape == before.shape
    np.testing.assert_array_equal(before, patch.vertices)
    assert not fit[locked].any() and not fit[:, :2].any()
    expected = _wave(*before[:, :2].T)
    supported = (~locked) & (np.abs(expected) > .015)
    assert np.mean(fit[supported, 2] != 0) > .95
    assert np.median(np.abs(fit[supported, 2]-expected[supported])) < .012
    assert (np.sign(fit[supported, 2]) == np.sign(expected[supported])).all()


def test_rigid_camera_and_mesh_rotation_give_the_same_world_displacements():
    patch, _ = _grid()
    rot = Rotation.from_rotvec([.7, -1.4, .3]).as_matrix()
    shift = np.array([5., 8., -42.])
    moved = Patch(patch.vertices @ rot.T+shift, patch.faces, patch.face_ids, None, None)
    base = fit_surface(_field(), patch)
    other = fit_surface(_field(rotation=rot, shift=shift), moved)
    np.testing.assert_allclose(other, base @ rot.T, atol=1e-10)


@pytest.mark.parametrize("params", [
    dict(eyes=(0., 0., .01, .6, .6)), dict(bad=(0, 1, 2)),
    dict(masked=(0, 1, 2)), dict(missing=(0, 1, 2)), dict(confidence=.05),
    dict(values=(0.,)*5), dict(eyes=(-.7, -.35, .3, .7), values=(-.07, -.07, .07, .07)),
])
def test_no_move_when_there_is_no_independent_consensus(params):
    patch, _ = _grid()
    assert not fit_surface(_field(**params), patch).any()


def test_outlier_cannot_reverse_consistent_normal_motion():
    patch, locked = _grid()
    field = _field(values=(.08, .08, -.09, .08, .08))
    fit = fit_surface(field, patch)
    assert np.median(fit[~locked, 2]) == pytest.approx(.072, abs=.004)
    assert not fit[locked].any()


def test_nonmanifold_edges_are_locked_and_invalid_budgets_rejected():
    patch, _ = _grid()
    duplicate = patch.faces[140]
    f = np.vstack((patch.faces, duplicate))
    bad = Patch(patch.vertices, f, np.arange(len(f)), None, None)
    field = _field(values=(.06,)*5)
    correction = fit_surface(field, bad)
    assert not correction[duplicate].any() and correction.any()
    with pytest.raises(ValueError, match="three views"):
        fit_surface(field, patch, max_views=2)
