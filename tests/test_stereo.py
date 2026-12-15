import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from meshsplat import Camera, View, cuda
from meshsplat.stereo import estimate

def _plane(name, eye, angle=0, width=81, height=55, fx=84):
    # Ray/plane intersections independent of the stereo homography.
    rotation = Rotation.from_euler("y", angle, degrees=True).as_matrix()
    eye = np.asarray(eye, dtype=float)
    camera = Camera(width, height, fx, fx*1.03, width/2, height/2,
                    rotation, -(rotation @ eye))
    y, x = np.indices((height, width))
    rays = np.stack((x + 0.5, y + 0.5, np.ones_like(x)), axis=2)
    direction = rays @ np.linalg.inv(camera.intrinsics).T @ rotation
    world = eye + direction * ((2.5-eye[2])/direction[:, :, 2:])
    u, v = world[:, :, 0], world[:, :, 1]
    texture = (0.5 + 0.18*np.sin(29*u + 17*v) + 0.12*np.sin(46*u - 13*v)
               + 0.1*np.cos(11*u - 33*v) + 0.08*np.cos(17*u*v + 31*u + 39*v))
    return View(name, camera, np.repeat(texture[:, :, None], 3, axis=2).astype(np.float32))


def _scene():
    ref = _plane("reference", [0, 0, 0])
    left = _plane("left", [-0.31, 0.06, 0.01], -5, 84, 60, 85)
    right = _plane("right", [0.37, -0.08, -0.04], 6, 94, 63, 90)
    return ref, [left, right]


@pytest.fixture(params=["cpu", "cuda"])
def backend(request):
    if request.param == "cuda" and not cuda.available():
        pytest.skip("CUDA unavailable")
    return request.param


def test_calibrated_rotated_supports_recover_subplane_depth(backend):
    ref, neighbors = _scene()
    # Correct depth is between two hypotheses, not at a bin center.
    depth, confidence = estimate(ref, neighbors, 1.45, 4.7, planes=43, backend=backend)
    assert depth.shape == ref.image.shape[:2] == confidence.shape
    assert depth.dtype == confidence.dtype == np.float32
    assert np.all((0 <= confidence) & (confidence <= 1))
    good = confidence[6:-6, 6:-6] > 0.2
    assert np.mean(good) > 0.98
    error = np.abs(depth[6:-6, 6:-6][good] - 2.5)
    assert np.quantile(error, 0.95) < 0.01
    assert np.all((depth == 0) == (confidence == 0))


def test_masked_or_textureless_pixels_have_no_depth(backend):
    ref, neighbors = _scene()
    mask = np.ones(ref.image.shape[:2], dtype=bool)
    mask[:, :30] = False
    ref.mask = mask
    ref.image[16:32, 39:60] = 0.5
    neighbors[0].mask = np.zeros(neighbors[0].image.shape[:2], dtype=bool)
    depth, confidence = estimate(ref, neighbors, 1.45, 4.7, planes=32, backend=backend)
    assert not depth[~mask].any() and not confidence[~mask].any()
    assert not depth[18:30, 41:58].any()
    assert np.count_nonzero(depth) > 750  # The remaining support is usable.
    neighbors[1].mask = np.zeros(neighbors[1].image.shape[:2], dtype=bool)
    depth, confidence = estimate(ref, neighbors, 1.45, 4.7, planes=32, backend=backend)
    assert not depth.any() and not confidence.any()


def test_stereo_checks_depth_bounds_and_baseline():
    ref, neighbors = _scene()
    for near, far in [(0, 1), (2, 2), (2, 1), (1, np.inf)]:
        with pytest.raises(ValueError, match="depths"):
            estimate(ref, neighbors, near, far, backend="cpu")
    with pytest.raises(ValueError, match="distinct"):
        estimate(ref, [ref], 1, 4, backend="cpu")
    with pytest.raises(ValueError, match="support camera"):
        estimate(ref, [], 1, 4, backend="cpu")


def test_cuda_agrees_with_cpu_on_subpixel_matches():
    if not cuda.available():
        pytest.skip("CUDA unavailable")
    ref, neighbors = _scene()
    expected = estimate(ref, neighbors, 1.45, 4.7, planes=43, backend="cpu")
    actual = estimate(ref, neighbors, 1.45, 4.7, planes=43, backend="cuda")
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, atol=1e-4)
