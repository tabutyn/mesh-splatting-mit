import hashlib
import json
import numpy as np
import pytest
from PIL import Image

from meshsplat.bake import mesh_fingerprint
from meshsplat.completion import (_correlate, _vertex_flags, complete, find_gaps, project_depth,
                                  recover, select_pairs, solve, triangulate)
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


def test_compact_roles_and_shared_anchor_ignore_rejected_components():
    view = views()[0]
    depth = np.full((64, 64), 2.)
    recovered = np.zeros_like(depth, bool)
    recovered[26:38, 26:32] = True
    recovered[26:38, 33:39] = True
    verified = np.zeros_like(recovered)
    verified[28:35, 28:31] = True
    verified[28:35, 34:37] = True
    patch = triangulate(view, depth, recovered, verified)
    flags = _vertex_flags(patch)
    x, y = patch["pixels"].T
    assert set(flags) == {2, 4, 8, 18}
    np.testing.assert_array_equal(flags == 4, verified[y, x])
    np.testing.assert_array_equal(flags == 8, recovered[y, x] & ~verified[y, x])
    np.testing.assert_array_equal((flags & 2) != 0, ~recovered[y, x])
    assert np.all(x[flags == 18] == 32)
    assert (flags[(x == 32) & (y == 30)] == 18).sum() == 1
    np.testing.assert_array_equal(np.unique(patch["faces"]), np.arange(len(flags)))

    # Removing evidence on one side of the rim removes the shared qualifier.
    verified[:, 33:] = False
    patch = triangulate(view, depth, recovered, verified)
    assert not patch["shared_anchors"].any()
    assert patch["pixels"][:, 0].max() == 32
    assert set(_vertex_flags(patch)) == {2, 4, 8}


def _scene(tmp_path):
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
    return mesh, images, src


def test_colmap_round_trip_and_preserve_input(tmp_path):
    mesh, images, src = _scene(tmp_path)
    out = tmp_path/"run"
    report = complete(tmp_path, src, out, references=[images[0].name])
    info = report["provenance"]
    assert info["flags"] == dict(input=1, anchor=2, stereo_confirmed=4, inferred=8, shared_anchor=16)
    assert info["version"] == 1 and info["file"] == "vertex_provenance.npy"
    flags = np.load(out/info["file"], allow_pickle=False)
    assert flags.dtype == np.uint8 and info["dtype"] == "uint8"
    assert info["flags_sha256"] == hashlib.sha256(flags.tobytes()).hexdigest()
    assert info["counts"] == {name: int(np.count_nonzero(flags & bit))
                              for name, bit in info["flags"].items()}
    assert (flags[:len(mesh.vertices)] == 1).all()
    assert info["counts"]["input"] == report["input_vertices"] == len(mesh.vertices)
    with np.load(out/"mesh.npz") as data:
        assert set(data.files) == {"vertices", "faces", "colors"}
        assert flags.shape == (len(data["vertices"]),) == (report["output_vertices"],)
        assert info["mesh_sha256"] == mesh_fingerprint(data["vertices"], data["faces"])
        assert len(data["faces"]) == report["output_faces"] > len(mesh.faces)
        np.testing.assert_array_equal(mesh.faces, data["faces"][:len(mesh.faces)])
        np.testing.assert_array_equal(mesh.vertices, data["vertices"][:len(mesh.vertices)])
    assert json.loads((out/"completion.json").read_text()) == json.loads(json.dumps(report))
    step = report["increments"][0]
    assert step["added_faces"] > 0 and step["start_face"] == len(mesh.faces)
    assert step["start_vertex"] == len(mesh.vertices)
    added = flags[step["start_vertex"]:]
    assert len(added) == step["added_vertices"]
    assert set(added) <= {2, 4, 8, 18}
    assert step["observed"] == (added == 4).sum() > 0
    assert step["interpolated"] == (added == 8).sum()
    assert step["anchors"] == np.count_nonzero(added & 2) > 0
    assert step["shared_anchors"] == (added == 18).sum()
    with pytest.raises(FileExistsError):
        complete(tmp_path, src, out)


def test_no_patch_has_input_only_provenance(tmp_path):
    mesh, images, src = _scene(tmp_path)
    for image in images[1:]:
        Image.new("RGB", (64, 64), "gray").save(tmp_path/"images"/image.name)
    out = tmp_path/"run"
    report = complete(tmp_path, src, out, references=[images[0].name])
    step, = report["increments"]
    assert step["added_vertices"] == step["added_faces"] == 0
    assert step["start_vertex"] == report["output_vertices"] == len(mesh.vertices)
    assert report["provenance"]["counts"] == dict(input=len(mesh.vertices), anchor=0,
                                                  stereo_confirmed=0, inferred=0, shared_anchor=0)
    np.testing.assert_array_equal(np.load(out/"vertex_provenance.npy"), np.ones(len(mesh.vertices)))


def test_increment_ranges_follow_vertex_and_face_order_across_rejections(tmp_path, monkeypatch):
    mesh, images, src = _scene(tmp_path)
    patches = []
    for i in (0, 2):
        gap = np.zeros((64, 64), bool)
        gap[26:38, 26:31+i] = True
        stereo = gap.copy()
        stereo[28:30+i] = False
        patches.append(triangulate(images[i], np.full(gap.shape, 2.), gap, stereo))
    attempts = iter([patches[0], None, patches[1]])

    def attempt(view, *args, **kwargs):
        patch = next(attempts)
        return patch, dict(reference=view.name, added_faces=0 if patch is None else len(patch["faces"]))

    scores = [(3-i, image.name) for i, image in enumerate(images[:3])]
    monkeypatch.setattr("meshsplat.completion.rank_views", lambda *args: scores)
    monkeypatch.setattr("meshsplat.completion.recover", attempt)
    out = tmp_path/"run"
    report = complete(tmp_path, src, out, limit=2)
    first, rejected, last = report["increments"]
    assert rejected["added_vertices"] == rejected["added_faces"] == 0
    assert rejected["start_vertex"] == last["start_vertex"]
    assert rejected["start_face"] == last["start_face"]
    roles = np.load(out/"vertex_provenance.npy")
    v, f = len(mesh.vertices), len(mesh.faces)
    with np.load(out/"mesh.npz") as data:
        for step, patch in zip((first, last), patches):
            assert (step["start_vertex"], step["start_face"]) == (v, f)
            end_v, end_f = v + step["added_vertices"], f + step["added_faces"]
            np.testing.assert_array_equal(roles[v:end_v], _vertex_flags(patch))
            np.testing.assert_array_equal(data["vertices"][v:end_v], patch["vertices"])
            np.testing.assert_array_equal(data["faces"][f:end_f], patch["faces"] + v)
            v, f = end_v, end_f
        assert v == len(data["vertices"]) == len(roles)
        assert f == len(data["faces"])
