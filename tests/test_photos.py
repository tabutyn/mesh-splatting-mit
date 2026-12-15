import json

import numpy as np
from PIL import Image
import pytest

from meshsplat.bake_export import Surface
from meshsplat.core import Camera, Mesh
from meshsplat.lod import encode
from meshsplat.photos import (Photo, Visibility, _agreement, _capture, _grid, _offer, _peer_views,
                              _resample, blend, chart_image, fit, neighbors, pack, score_faces,
                              smooth_labels, verify)
from meshsplat.webmesh import pack as pack_base


def _plane():
    y, x = np.mgrid[-2:3, -2:3]
    xyz = np.column_stack((x.ravel()/2, y.ravel()/2, np.full(x.size, 2.)))
    a = np.arange(25).reshape(5, 5)[:-1, :-1].ravel()
    f = np.column_stack((a, a+5, a+1, a+1, a+5, a+6))
    return Mesh(xyz, f.reshape(-1, 3))


def _camera():
    return Camera(128, 128, 100, 100, 64, 64, np.eye(3), [0, 0, 0])


def _evidence(level, endpoints, normals, *, ids):
    return np.full(len(ids), .01/level), np.ones(len(ids), dtype=bool)


@pytest.mark.parametrize("size", [4, 7, 8, 16])
def test_linear_lattice_and_gutter(size):
    u, v = _grid(4)
    colors = np.column_stack((u*60, v*60, (3-u-v)*60))[None]
    moved = _resample(colors, 4, size)
    x, y = _grid(size)
    np.testing.assert_allclose(moved[0, :, 0], x*180/(size-1), atol=2e-5)
    np.testing.assert_allclose(moved[0, :, 1], y*180/(size-1), atol=2e-5)
    image = np.asarray(chart_image(np.concatenate([moved]*5), size))
    assert image.shape == ((size+2)*2, (size+2)*3, 3)
    np.testing.assert_array_equal(image[y+1, x+1], np.rint(moved[0]))
    np.testing.assert_array_equal(image[0], image[1])


def test_labels_are_consistent_and_never_invent_a_camera():
    slots = np.full((4, 2), -1, np.int32)
    scores = np.zeros_like(slots, dtype="f")
    sizes = scores.copy()
    for index, q in enumerate(([.9, 1, 0, .7], [1, 0, 0, .2], [.5, .1, 0, .8])):
        _offer(slots, scores, sizes, index, np.arange(4), np.array(q), np.full(4, index))
    np.testing.assert_array_equal(slots, [[1, 0], [0, 2], [-1, -1], [2, 0]])
    adj = np.array([[1, -1, -1], [0, 3, -1], [-1, -1, -1], [1, -1, -1]])
    idx = smooth_labels(slots, scores, adj)
    np.testing.assert_array_equal(slots[np.arange(4), idx], [0, 0, -1, 0])
    f = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]])
    assert (neighbors(f, 5) == -1).all()


def test_masked_faces_and_occluded_faces_receive_no_samples():
    mesh = _plane()
    mesh = Mesh(np.vstack((mesh.vertices, mesh.vertices*2)),
                np.vstack((mesh.faces, mesh.faces+len(mesh.vertices))))
    view = Photo(_camera(), np.full((128, 128, 3), 80, "u1"), None)
    visible, z = Visibility(mesh, "cpu")(view.camera, with_depth=True)
    np.testing.assert_allclose(z[20:-20, 20:-20], 2)
    ids, _, _ = score_faces(mesh, view, visible)
    np.testing.assert_array_equal(ids, np.arange(32))
    view.mask = np.zeros(z.shape, bool)
    assert not len(score_faces(mesh, view, visible)[0])


def test_check_camera_requires_parallax_and_visibility():
    mesh = _plane()
    centers = np.array([[0., 0, 0], [.005, 0, 0], [.5, 0, 0], [10., 0, 0]])
    labels = np.tile(np.arange(4), (len(mesh.faces), 1))
    labels[0, 2] = -1
    quality = np.ones_like(labels, dtype="f")
    quality[1, 2] = .07
    indices = _peer_views(mesh, centers, labels, quality, np.zeros(len(labels), dtype=int))
    assert (indices[:2] == -1).all()
    assert (indices[2:] == 2).all()


def test_cross_view_detail_is_exposure_invariant_and_rejects_reversed_edges():
    x, _ = _grid(6)
    guide = np.full((4, len(x), 3), 100, "f")
    src = np.ones((4, len(x), 4), "u1")
    src[:, :, :3] = (x*12+70)[:, None]
    checks = src.copy()
    checks[1, :, :3] += 30
    checks[2, :, :3] = 200-checks[2, :, :3]
    checks[3, :, 3] = 0
    w = _agreement(guide, src, checks, 6)
    assert w[0] == pytest.approx(w[1])
    assert 1 >= w[0] > .85 > w[3] > .3 > w[2] >= .1


def test_edges_and_missing_pixels_reuse_original_colors():
    coarse = np.full((2, 10, 3), 113, "u1")
    fine = np.full((2, 36, 4), 155, "u1")
    fine[0, :, 3] = 0
    fine[1, :, 3] = 1
    values = blend(coarse, fine, np.array([9, 9]), 8)
    np.testing.assert_allclose(values[0], 113, atol=1e-4)
    u, v = _grid(8)
    edge = (u*v*(7-u-v) == 0)
    np.testing.assert_allclose(values[1, edge], 113, atol=1e-4)
    assert (values[1, ~edge] > 113).all()
    assert (values[1, ~edge] < 130).all()  # Uniform exposure changes are damped.


def test_reject_only_occluded_bilinear_taps():
    c = Camera(8, 8, 4, 4, 4, 4, np.eye(3), [0, 0, 0])
    mesh = Mesh([[-.10, 0, 2], [-.2, 1, 2], [1., 0., 2]], [[0, 1, 2]])
    image = np.zeros((8, 8, 3), "u1")
    image[:, 4, 0] = 255
    depth = np.full((8, 8), 2., "f")
    depth[:, 4] = 1
    out = _capture(mesh, np.array([0]), Photo(c, image, None), depth, np.eye(3))
    np.testing.assert_array_equal(out[0, 0], [0, 0, 0, 1])


def test_bilinear_hypotenuse_does_not_include_the_interior():
    x, y = _grid(8)
    values = np.full((2, len(x), 3), 100., "f")
    values[0, x+y < 7] = 40.
    values[1, x+y < 7] = 160.
    image = np.asarray(chart_image(values, 8))
    for start in [0, 10]:
        assert image[4:6, start+4:start+6].mean() == 100.


def test_shared_samples_match_even_if_source_photos_differ():
    x, y = _grid(8)
    coarse = np.full((2, 10, 3), 115, "u1")
    sampled = np.ones((2, len(x), 4), "u1")
    sampled[0, :, :3] = (x*18+10)[:, None]
    sampled[1, :, :3] = (y*9+80)[:, None]
    faces = np.array([[0, 1, 2], [2, 1, 3]])
    colors = blend(coarse, sampled, np.full(2, 11), 8, faces=faces)
    np.testing.assert_allclose(colors[0, x+y == 7], colors[1, y == 0][::-1], atol=.001)


@pytest.mark.parametrize("predict", [False, True])
def test_end_to_end_photo_chunks_and_corruption(tmp_path, predict):
    base = tmp_path/"mesh.mvm"
    mesh = _plane()
    surf = Surface(mesh, 4, [])
    surf.textures = [Image.new("RGB", (w, h), (90, 80, 70)) for _, _, w, h in surf.charts()]
    pack_base(surf, base, predict=predict)
    (tmp_path/"images").mkdir()
    (tmp_path/"cameras.txt").write_text("1 PINHOLE 128 128 100 100 64 64\n")
    (tmp_path/"images.txt").write_text("1 1 0 0 0 0 0 0 1 view.png\n\n")
    Image.new("RGB", (128, 128), (120, 100, 90)).save(tmp_path/"images/view.png")
    geometry = tmp_path/"geometry"
    encode(base, geometry, _evidence)
    source = tmp_path/"source"
    result = fit(base, tmp_path, source)
    assert result["selectedFaces"] == 32
    out = tmp_path/"delivery"
    stats = pack(base, geometry/"manifest.json", source, out)
    assert stats["textures"] == 2
    index = out/"manifest.json"
    assert verify(index) == stats
    data = json.loads(index.read_text())
    record = data["tiles"][0]["levels"][0]["texture"]
    for field, bad in (("bundle", True), ("offset", 0.0), ("bytes", -1),
                       ("resolution", 8.0), ("sha256", "invalid")):
        old = record[field]
        record[field] = bad
        index.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            verify(index)
        record[field] = old
    index.write_text(json.dumps(data))
    photo = out/data["bundles"][-1]["url"]
    with photo.open("ab") as file:
        file.write(b"!")
    with pytest.raises(ValueError, match="Corrupt bundle"):
        verify(index)
