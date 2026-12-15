import json
import numpy as np
import pytest
from PIL import Image

from meshsplat.completion import (_correlate, complete, find_gaps, project_depth, recover,
                                  select_pairs, solve, triangulate)
from meshsplat.core import Camera, Mesh, View
from meshsplat.fusion import _backproject


def plane(n=64, z=2.0, hole=12):
    """Textured plane with a hole. X is horizontal, Y increases downward."""
    camera = Camera(n, n, n, n, n/2, n/2, np.eye(3), np.zeros(3))
    y, x = np.mgrid[:n+1, :n+1]
    points = _backproject(camera, y.ravel()-.5, x.ravel()-.5, np.full(x.size, z))
    row = np.arange(x.size).reshape(x.shape)[:-1, :-1]
    keep = np.maximum(abs(x[:-1, :-1]+.5-n/2), abs(y[:-1, :-1]+.5-n/2)) > hole/2
    a = row[keep]
    faces = np.stack((a, a+n+1, a+1, a+1, a+n+1, a+n+2), axis=1).reshape(-1, 3)
    mesh = Mesh(points, faces)
    return camera, mesh


def views(n=64):
    rng = np.random.default_rng(30)
    image = rng.uniform(.15, .85, (n, n, 3)).astype("f")
    result = []
    for delta in (0, -8, 6, 12):
        camera = Camera(n, n, n, n, n/2, n/2, np.eye(3), [-delta*2/n, 0, 0])
        result.append(View(str(delta)+".png", camera, np.roll(image, -delta, axis=1)))
    return result


def test_automatic_pair_selection_and_missing_plane():
    c, mesh = plane()
    images = views()
    patch, report = recover(images[0], mesh, [v.camera for v in images], images.__getitem__)
    assert report["added_faces"] > 250
    assert report["observed"] > 125 and report["anchors"] > 10
    reconstructed = project_depth(Mesh(patch["vertices"], patch["faces"]), c)
    np.testing.assert_allclose(reconstructed[26:38, 26:38], 2, atol=.015)
    assert np.all((reconstructed == 0) | (reconstructed > 1.9))


def test_no_synthetic_depth_from_rotation_or_featureless_views():
    c, mesh = plane()
    images = views()
    search = find_gaps(images[0], project_depth(mesh, c))
    assert not select_pairs(c, search, [c]*10)
    assert len(select_pairs(c, search, [c, images[1].camera]*3)) == 1
    for v in images[1:]:
        v.image.fill(.5)
    assert recover(images[0], mesh, [v.camera for v in images], images.__getitem__)[0] is None
    images[0].mask = np.zeros((64, 64), bool)
    assert find_gaps(images[0], project_depth(mesh, c)) is None
    assert find_gaps(images[0], np.zeros((64, 64))) is None


def test_isolated_surface_and_invalid_mask_never_connected():
    image = views()[0]
    z = np.zeros((64, 64))
    z[10:30, 10:30] = 2
    assert triangulate(image, z, z > 0, z > 0) is None
    with pytest.raises(ValueError, match="radius"):
        solve(None, None, -1)


def test_perfect_but_depth_invariant_matches_do_not_count():
    _, mesh = plane()
    images = views()
    for view in images:
        view.image[:] = np.linspace(.1, .9, 64, dtype=np.float32)[:, None, None]
    patch, report = recover(images[0], mesh, [v.camera for v in images], images.__getitem__)
    assert patch is None and report["added_faces"] == 0


def test_invalid_taps_cannot_supply_correspondence():
    rng = np.random.default_rng(14)
    image = np.full((24, 24), 1., "f")
    valid = np.ones_like(image, bool)
    valid[:, 10:13] = False
    image[~valid] = rng.random((24, 3)).flatten()
    assert not _correlate(image, image, valid, 7).any()


def test_shared_pixel_rays_are_watertight_across_unit_scales():
    camera = Camera(700, 400, 590, 590, 350, 200, np.eye(3), [.113, -.004, .28])
    y, x = np.mgrid[270:294, 520:552]
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    n = x.shape[1]
    faces = np.stack((i, i+n, i+1, i+1, i+n, i+n+1), axis=1).reshape(-1, 3)
    for scale in [.01, .1, 100]:
        pts = _backproject(camera, y.ravel(), x.ravel(), scale*(1+.01*np.sin(x.ravel())))
        z = project_depth(Mesh(pts, faces), camera)
        assert np.all(z[271:293, 521:551] > 0)


def test_colmap_round_trip_and_preserve_input(tmp_path):
    _, mesh = plane()
    images = views()
    (tmp_path/"cameras.txt").write_text("1 PINHOLE 64 64 64 64 32 32\n")
    (tmp_path/"images").mkdir()
    lines = []
    for index, view in enumerate(images):
        lines.append(f"{index+1} 1 0 0 0 {view.camera.translation[0]} 0 0 1 {view.name}\n\n")
        Image.fromarray((view.image*255).astype("u1")).save(tmp_path/"images"/view.name)
    (tmp_path/"images.txt").write_text("".join(lines))
    src = tmp_path/"mesh.npz"
    np.savez(src, vertices=mesh.vertices, faces=mesh.faces, colors=np.ones_like(mesh.vertices))
    out = tmp_path/"run"
    report = complete(tmp_path, src, out, references=[images[0].name])
    with np.load(out/"mesh.npz") as data:
        assert len(data["faces"]) == report["output_faces"] > len(mesh.faces)
        np.testing.assert_array_equal(mesh.faces, data["faces"][:len(mesh.faces)])
        np.testing.assert_array_equal(mesh.vertices, data["vertices"][:len(mesh.vertices)])
    assert json.loads((out/"completion.json").read_text())["increments"][0]["added_faces"] > 0
    with pytest.raises(FileExistsError):
        complete(tmp_path, src, out)
