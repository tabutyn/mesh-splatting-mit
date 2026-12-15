"""Chart sampling contract shared by CPU and the optional CuPy backend."""

import numpy as np
import pytest

from meshsplat import cuda
from meshsplat.core import Camera, Mesh
from meshsplat.photos import (Photo, _capture, _DevicePhoto, _focus_cpu, _focus_cuda,
                              _grid, capture, rank, score_faces, Visibility)


@pytest.fixture(scope="module")
def gpu():
    if not cuda.available():
        pytest.skip("CUDA driver or optional runtime unavailable")
    return cuda.cupy()


def _weights(n):
    u, v = _grid(n)
    return np.column_stack((n-1-u-v, u, v))/(n-1)


def _keys(depth):
    inv = np.zeros_like(depth, np.float32)
    np.divide(1., depth, out=inv, where=depth > 0)
    keys = inv.view("u4").astype("u8") << 32
    keys[depth > 0] |= np.uint64(0xffffffee)
    # Match the single-precision reciprocal in Visibility.__call__.
    np.divide(1., inv, out=inv, where=inv > 0)
    return keys, inv


def _limits():
    c = Camera(8, 8, 4., 4., 0., 0., np.eye(3), np.zeros(3))
    # Coordinates refer to pixel centers, before the half-pixel offset.
    p = np.array([[-.56, 0.], [-.54, 0.], [7.54, 0.], [7.56, 0.], [.5, 0.],
                  [0., .5], [1.5, 1.5], [4., 4.], [5., 4.], [6., 4.],
                  [-100., 500.], [0., 0.]])
    z = np.full(len(p), 2.)
    z[-1] = -1.
    v = np.column_stack(((p+.5)*z[:, None]/4., z))
    mesh = Mesh(v, np.arange(len(v)).reshape(-1, 3))
    rgb = np.full((8, 8, 3), 127, "u1")
    rgb[0, 0] = [12, 13, 14]
    rgb[0, 1] = [13, 14, 15]
    rgb[1, 0] = [240, 255, 240]
    depth = np.full((8, 8), 2., "f")
    depth[1, 0] = 1.
    depth[4, 4:7] = [2.05999, 2.06001, 0.]
    mask = np.ones((8, 8), bool)
    mask[1, 1:3] = False
    keys, depth = _keys(depth)
    return mesh, Photo(c, rgb, mask), keys, depth


def test_cpu_chart_limits_include_partial_samples_and_even_rounding():
    mesh, photo, _, z = _limits()
    rgba = _capture(mesh, np.arange(4), photo, z, np.eye(3)).reshape(-1, 4)
    np.testing.assert_array_equal(rgba[:, 3], [0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(rgba[4], [12, 14, 14, 1])
    np.testing.assert_array_equal(rgba[5], [12, 13, 14, 1])


def test_cuda_chart_limits_and_shape_guards(gpu):
    mesh, photo, keys, depth = _limits()
    hits = gpu.asarray(keys)
    sampler = _DevicePhoto(photo, hits)
    ids = np.arange(4)
    expected = _capture(mesh, ids, photo, depth, np.eye(3))
    actual = sampler.capture(mesh, ids, gpu.eye(3))
    np.testing.assert_array_equal(actual, expected)
    assert sampler.capture(mesh, ids[:0], gpu.eye(3)).shape == (0, 3, 4)
    with pytest.raises(ValueError, match="visibility"):
        _DevicePhoto(photo, hits[:-1])
    with pytest.raises(ValueError, match="sampling grid"):
        sampler.capture(mesh, ids, gpu.eye(3, dtype="f"))
    with pytest.raises(ValueError, match="dimensions"):
        _DevicePhoto(Photo(photo.camera, photo.rgb, photo.mask[:-1]), hits)


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("resolution", [4, 6, 16, 32])
def test_cuda_random_perspective_samples_are_byte_identical(gpu, masked, resolution):
    rng = np.random.default_rng(808)
    h, w = 71, 113
    c = Camera(w, h, 133., 127., 53.5, 39., np.eye(3), [3e7, -2e7, 5e6])
    z = rng.uniform(1.92, 2.08, 3*192)
    z[::17] *= -1
    x = rng.uniform(-9, w+7, len(z))
    y = rng.uniform(-7, h+9, len(z))
    v = np.column_stack(((x-c.cx)*z/c.fx, (y-c.cy)*z/c.fy, z))
    mesh = Mesh(v-c.translation, np.arange(len(v)).reshape(-1, 3))
    image = rng.integers(0, 256, (h, w, 3), "u1")
    photo = Photo(c, image, rng.random((h, w)) > .3 if masked else None)
    depth = rng.uniform(1.93, 2.07, (h, w)).astype("f")
    depth[::7] = 0.
    keys, depth = _keys(depth)
    ids = rng.permutation(len(mesh.faces))
    weights = _weights(resolution)
    expected = _capture(mesh, ids, photo, depth, weights)
    assert 0 < expected[:, :, 3].sum() < expected[:, :, 3].size
    actual = _DevicePhoto(photo, gpu.asarray(keys)).capture(mesh, ids, gpu.asarray(weights))
    np.testing.assert_array_equal(actual, expected)


def test_capture_writes_primary_and_peer_tables_across_batches(gpu, tmp_path, monkeypatch):
    c = Camera(24, 24, 16., 16., 12., 12., np.eye(3), np.zeros(3))
    v = np.array([[-.5, -.5, 2], [-.5, .5, 2], [.5, -.5, 2]])
    mesh = Mesh(np.vstack((v, 2*v)), np.vstack((np.tile([0, 1, 2], (2050, 1)), [3, 4, 5])))
    rgb = np.random.default_rng(102).integers(0, 256, (24, 24, 3), "u1")
    frames = [Photo(c, rgb, None), Photo(c, rgb[::-1], np.indices((24, 24))[0] >= 10)]
    primary = np.zeros(len(mesh.faces), "i4")
    primary[0] = -1
    peers = np.where(primary == 0, 1, -1)
    monkeypatch.setattr("meshsplat.photos.read_photo", lambda root, f: f)
    for backend in ("cpu", "cuda"):
        out = tmp_path/backend
        out.mkdir()
        capture(mesh, frames, None, backend, primary, 8, out/"charts.npy", peers=peers)
    for name in ("charts.npy", "checks.npy"):
        actual = np.load(tmp_path/"cuda"/name)
        expected = np.load(tmp_path/"cpu"/name)
        assert actual[1, :, 3].any()
        assert not actual[0].any() and not actual[-1].any()
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("size", [(1, 2), (5, 6), (67, 91)])
@pytest.mark.parametrize("mask_mode", ["none", "empty", "full", "holes"])
def test_sparse_cuda_focus_including_reflected_borders(gpu, size, mask_mode):
    h, w = size
    rng = np.random.default_rng(410)
    rgb = rng.integers(0, 256, (h, w, 3), "u1")[:, ::-1]
    mask = {"none": None, "empty": np.zeros(size, bool), "full": np.ones(size, bool),
            "holes": (rng.random(size) > .2)[::-1]}[mask_mode]
    photo = Photo(Camera(w, h, 50, 50, w/2, h/2, np.eye(3), np.zeros(3)), rgb, mask)
    y, x = np.indices(size).reshape(2, -1)
    actual = _focus_cuda(photo, x, y)
    expected = _focus_cpu(photo, x, y)
    np.testing.assert_array_equal(actual, expected)
    assert _focus_cuda(photo, x[:0], y[:0]).shape == (0,)
    with pytest.raises(ValueError, match="focus sample"):
        _focus_cuda(photo, x+w, y)


def test_cuda_focus_matches_low_signal_and_excludes_bright_mask_boundary(gpu):
    y, x = np.indices((96, 101))
    mask = (x > 18) & (y < 90)
    # Thirds in the grayscale conversion stress the float32 Laplace axes.
    rgb = np.zeros((*x.shape, 3), np.uint8)
    rgb[:, :, 0] = x+y
    rgb[~mask] = 255
    photo = Photo(Camera(101, 96, 90, 90, 50, 48, np.eye(3), np.zeros(3)), rgb, mask)
    actual = _focus_cuda(photo, x.ravel(), y.ravel())
    np.testing.assert_array_equal(actual, _focus_cpu(photo, x.ravel(), y.ravel()))
    rgb[~mask] = 0
    np.testing.assert_array_equal(actual, _focus_cuda(photo, x.ravel(), y.ravel()))


def test_focus_keeps_candidate_scores_order_ties_and_peers(gpu, monkeypatch):
    y, x = np.mgrid[-3:4, -4:5]
    v = np.column_stack((x.ravel()/4., y.ravel()/4., np.full(x.size, 2.)))
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    mesh = Mesh(v, np.column_stack((i, i+9, i+1, i+1, i+9, i+10)).reshape(-1, 3))
    rgb = np.random.default_rng(105).integers(0, 256, (72, 96, 3), "u1")
    cameras = [Camera(96, 72, 80., 80., 48., 36., np.eye(3), [tx, 0., 0.])
               for tx in (0., 0., -.25, .25)]
    frames = [Photo(c, np.roll(rgb, int(c.translation[0]*40), axis=1), None) for c in cameras]
    frames[2].mask = np.indices((72, 96))[1] > 29
    render = Visibility(mesh, "cpu")
    for photo in frames:
        labels = render(photo.camera)
        cpu = score_faces(mesh, photo, labels)
        device = score_faces(mesh, photo, labels, backend="cuda")
        assert len(cpu[0])
        for a, b in zip(cpu, device):
            np.testing.assert_array_equal(a, b)
    monkeypatch.setattr("meshsplat.photos.read_photo", lambda root, f: f)
    cpu = rank(mesh, frames, None, "cpu", cross_check=True)
    device = rank(mesh, frames, None, "cuda", cross_check=True)
    assert (cpu[0] == 0).any() and not (cpu[0] == 1).any() and (cpu[2] >= 0).any()
    for a, b in zip(cpu, device):
        np.testing.assert_array_equal(a, b)
