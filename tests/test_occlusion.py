"""Visibility decisions use the encoded base's global face order."""

import hashlib
import json

import numpy as np
from PIL import Image
import pytest

from meshsplat.bake_export import Surface
from meshsplat.core import Camera, Mesh
from meshsplat.lod import read_base
from meshsplat.occlusion import (_Surface, _admit, _combine, _evaluate, _inputs,
                                 _reliable, main, visibility_mask)
from meshsplat.raster import rasterize
from meshsplat.webmesh import pack


def _capture(root, *, centers=(-.32, -.1, .11, .31), incomplete=False, clipped=False,
             predict=False, layered=False, extent=6):
    scene, depths = root/"scene", root/"depths"
    scene.mkdir()
    depths.mkdir()
    (scene/"masks").mkdir()
    (scene/"cameras.txt").write_text("1 PINHOLE 48 40 40 40 24 20\n")
    if incomplete:
        extent = -2
    xyz = np.array([[-6, -5, 5], [extent, -5, 5], [extent, 5, 5], [-6, 5, 5],
                    [-.5, -.5, 2], [.5, -.5, 2], [.5, .5, 2], [-.5, .5, 2]])
    faces = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]]
    if layered:
        # This small spurious layer is completely invisible until the first
        # disputed surface is removed. Leave matched background around it.
        xy = np.array([[-.24, -.24, 3], [.24, -.24, 3], [.24, .24, 3], [-.24, .24, 3]])
        xyz = np.vstack((xyz, xy))
        faces.extend([[8, 9, 10], [8, 10, 11]])
    mesh = Mesh(xyz*3 + [1, 2, 3], faces)
    surface = Surface(mesh, 4, [])
    surface.textures = [Image.new("RGB", (w, h)) for _, _, w, h in surface.charts()]
    base = root/"base.mvm"
    pack(surface, base, limit=6, predict=predict)
    records = []
    for i, x in enumerate(centers):
        name = f"{i}.png"
        records.append(f"{i+1} 1 0 0 0 {-x} 0 0 1 {name}\n\n")
        mask = np.full((40, 48), 255, np.uint8)
        if clipped:
            mask[:, 4:44] = 0
        Image.fromarray(mask).save(scene/"masks"/name)
        np.savez(depths/f"{i}.npz", name=name, depth=np.full(mask.shape, 5., np.float32),
                 confidence=np.ones(mask.shape, np.float32))
    (scene/"images.txt").write_text("".join(records))
    return base, scene, depths


def _run(paths, output, **kw):
    audit = visibility_mask(*paths, output, scale=3, offset=(1, 2, 3), voxel_size=.02,
                            backend="python", **kw)
    return json.loads((output/"occlusion.json").read_bytes()), audit


@pytest.mark.parametrize("predict", [True, False])
def test_mask_binding_and_camera_audit(tmp_path, predict):
    paths = _capture(tmp_path, predict=predict)
    mesh = read_base(paths[0])
    assert len(mesh.pages) == 4
    dest = tmp_path/"result"
    mask, audit = _run(paths, dest, preserve_matches=True, compare_coverage=True)
    assert mask == dict(format="MVO1", baseSha256=mesh.sha256, baseTriangles=4, hidden=[2, 3])
    assert audit["maskSha256"] == hashlib.sha256((dest/"occlusion.json").read_bytes()).hexdigest()
    assert audit["viewpoints"] == 4 and audit["hiddenTriangles"] == 2
    assert all(c["gained"] > 0 and c["afterFree"] == 0 for c in audit["cameras"])
    assert audit["totals"]["lost"] == audit["totals"]["newHoles"] == 0
    assert audit["settings"]["preserveMatches"]
    assert audit["settings"]["rules"]["minReplacementViews"] == 3
    assert json.loads((dest/"occlusion-audit.json").read_bytes()) == audit
    assert json.loads((dest/"coverage"/"occlusion.json").read_bytes()) == mask
    assert read_base(paths[0]).sha256 == mesh.sha256
    with pytest.raises(ValueError, match="empty output"):
        _run(paths, dest)


@pytest.mark.parametrize("kwargs", [{"incomplete": True}, {"clipped": True},
                                    {"centers": (0., 0., 0., .2)},
                                    {"centers": (.001, .002, .003, .004)}])
def test_no_hidden_faces_without_replacement_and_viewpoint_evidence(tmp_path, kwargs):
    mask, audit = _run(_capture(tmp_path, **kwargs), tmp_path/"out")
    assert mask["hidden"] == []
    assert audit["totals"]["newHoles"] == 0
    if kwargs.get("incomplete"):
        assert audit["candidateTriangles"] == 2
    if kwargs.get("centers", (1,))[0] == 0:
        assert audit["viewpoints"] == 2


def test_preservation_and_loss_controls():
    counts = np.array([[4, 0, 100, 0, 0, 0, 0],
                       [4, 1, 100, 1, 0, 0, 0],
                       [4, 0, 100, 0, 0, 0, 4],
                       [4, 0, 100, 0, 11, 0, 11],
                       [4, 0, 100, 1, 1, 1, 1],
                       [4, 0, 100, 21, 0, 0, 0],
                       [4, 2, 100, 1, 0, 0, 0]])
    directions = np.zeros((len(counts), 3))
    assert np.flatnonzero(_admit(counts, directions)).tolist() == [0, 1, 2]
    assert np.flatnonzero(_admit(counts, directions, preserve_matches=True)).tolist() == [0, 2]
    assert np.flatnonzero(_admit(counts, directions, preserve_coverage=True)).tolist() == [0, 1]


def test_preserve_matches_protects_a_sparsely_observed_surface(tmp_path):
    paths = _capture(tmp_path)
    # A small reliable patch of foreground depth in one camera. The
    # remainder of this face agrees with the distant plane in all views.
    depth = np.full((40, 48), 5., np.float32)
    depth[15:19, 34:38] = 2
    np.savez(paths[2]/"0.npz", name="0.png", depth=depth, confidence=np.ones_like(depth))
    ordinary, first = _run(paths, tmp_path/"ordinary")
    strict, second = _run(paths, tmp_path/"strict", preserve_matches=True)
    assert first["totals"]["gained"] > first["totals"]["lost"] > 0
    assert second["totals"]["lost"] == 0
    assert set(strict["hidden"]) < set(ordinary["hidden"])


def test_duplicate_or_missing_depth_inputs_are_rejected(tmp_path):
    paths = _capture(tmp_path)
    depths = paths[2]
    (depths/"depths.json").write_text('{"frames":[]}')
    with pytest.raises(ValueError, match="disagree"):
        _run(paths, tmp_path/"out")
    (depths/"extra.npz").write_bytes((depths/"0.npz").read_bytes())
    with pytest.raises(ValueError, match="duplicate"):
        _run(paths, tmp_path/"out")
    assert not (tmp_path/"out").exists()


def test_coincident_view_uses_positive_surface_evidence_once():
    rows = [(np.array([1, 2]), np.array([[True, False], [False, True]])),
            (np.array([1, 2]), np.array([[False, True], [False, True]]))]
    ids, flags = _combine(rows)
    assert ids.tolist() == [1, 2]
    assert flags.tolist() == [[True, False], [False, True]]


def test_no_isolated_surface_or_mask_borrowing():
    land = np.ones((8, 8), bool)
    depth = np.ones(land.shape)
    depth[3, 3] = 5
    assert not _reliable(depth, np.ones_like(depth), land, .01)[3, 3]
    depth[3, 3] = 1
    land[3, (2, 4)] = False
    assert not _reliable(depth, np.ones_like(depth), land, .01)[3, 3]


@pytest.mark.parametrize("backend", ["python", "numba"])
def test_eye_plane_and_replacement_buffer(backend):
    if backend == "numba":
        pytest.importorskip("numba")
    cam = Camera(40, 30, 40, 40, 20, 15, np.eye(3), [0, 0, 0])
    rng = np.random.default_rng(5)
    points = rng.uniform([-.9, -.9, .8], [.9, .9, 3.], (39, 3))
    points[4, 2] = -.25
    faces = np.arange(len(points)).reshape(-1, 3)
    hidden = np.arange(len(faces)) % 2 == 0
    z, ids, alt = _Surface(points, faces, backend).render(cam, hidden)
    for image, valid in [(z, np.ones_like(hidden)), (alt, ~hidden)]:
        mesh = Mesh(points, faces[valid])
        pix, face, weights = rasterize(mesh, cam)
        np.testing.assert_array_equal(pix, np.flatnonzero(np.isfinite(image)))
        expected = np.sum(weights*points[mesh.faces[face], 2], axis=1)
        np.testing.assert_allclose(image.ravel()[pix], expected, rtol=1e-9)
        if image is z:
            np.testing.assert_array_equal(ids.ravel()[pix], face)


def test_cli_inputs_and_bad_alignment(tmp_path):
    paths = _capture(tmp_path)
    with pytest.raises(ValueError, match="voxel size"):
        visibility_mask(*paths, tmp_path/"out")
    with pytest.raises(ValueError, match="No calibrated depth agrees"):
        visibility_mask(*paths, tmp_path/"out", voxel_size=.01, offset=[0, 0, 100], backend="python")
    assert not (tmp_path/"out").exists()
    (tmp_path/"fused").mkdir()
    (tmp_path/"fused"/"fusion.json").write_text('{"voxel_size":0.02}')
    main([*(str(p) for p in paths), str(tmp_path/"out"), "--scale", "3", "--offset",
          "1", "2", "3", "--backend", "python", "--preserve-matches", "--preserve-coverage"])
    assert json.loads((tmp_path/"out"/"occlusion.json").read_bytes())["hidden"] == [2, 3]


def test_stencil_layers_remap_owners_and_preserve_earlier_gains(tmp_path):
    paths = _capture(tmp_path, layered=True, predict=True)
    ordinary, first = _run(paths, tmp_path/"static", preserve_matches=True)
    mask, last = _run(paths, tmp_path/"layers", stencil_layers=3)
    assert ordinary["format"] == "MVO1" and ordinary["hidden"] == [2, 3]
    assert mask == dict(format="MVO2", baseSha256=ordinary["baseSha256"], baseTriangles=6,
                        hidden=[2, 3, 4, 5], requiresStencil=True, stencilLayers=3)
    assert last["totals"]["gained"] > first["totals"]["gained"] > 0
    assert last["settings"]["preserveMatches"] and last["requiresStencil"]
    assert [x["addedTriangles"] for x in last["layers"]] == [2, 2, 0]
    for layer in last["layers"][1:]:
        assert layer["totals"]["newHoles"] == layer["totals"]["lostFromPrior"] == 0
        assert layer["totals"]["lost"] == 0
    assert last["layers"][1]["totals"]["gainedFromPrior"] > 0
    assert last["totals"]["afterFree"] == 0


def test_stencil_stops_when_no_additional_evidence(tmp_path):
    paths = _capture(tmp_path)
    m, a = _run(paths, tmp_path/"out", stencil_layers=5)
    assert m["format"] == "MVO2" and m["requiresStencil"] and m["stencilLayers"] == 2
    assert m["hidden"] == [2, 3]
    assert a["settings"]["requestedStencilLayers"] == 5
    assert a["totals"]["lostFromPrior"] == 0
    with pytest.raises(ValueError, match="fallback"):
        _run(paths, tmp_path/"invalid", stencil_layers=3, compare_coverage=True)
    with pytest.raises(ValueError, match="stencil layers"):
        _run(paths, tmp_path/"invalid", stencil_layers=0)


def test_stencil_preserves_newly_exposed_matches_across_passes(tmp_path):
    paths = _capture(tmp_path, layered=True)
    # A small cluster on the second sheet agrees only in the first camera.
    # It is invisible in the original render and first matches at layer one.
    depth = np.full((40, 48), 5., np.float32)
    depth[18:22, 26:30] = 3
    np.savez(paths[2]/"0.npz", name="0.png", depth=depth, confidence=np.ones_like(depth))
    static, first = _run(paths, tmp_path/"first", preserve_matches=True)
    mask, audit = _run(paths, tmp_path/"more", stencil_layers=3)
    assert static["hidden"] == mask["hidden"] == [2, 3]
    assert audit["layers"][1]["candidateTriangles"] == 2
    assert audit["totals"]["afterMatched"] == first["totals"]["afterMatched"]
    assert audit["totals"]["lostFromPrior"] == 0


def test_stencil_restores_uncovered_rays_without_counting_them_as_gains(tmp_path):
    # Only a narrow strip of the foreground lies beyond the backing plane.
    paths = _capture(tmp_path, extent=1.57)
    static, first = _run(paths, tmp_path/"first", preserve_matches=True)
    mask, audit = _run(paths, tmp_path/"more", stencil_layers=3)
    assert static["hidden"] == mask["hidden"] == [2, 3]
    raw, totals = first["totals"], audit["totals"]
    assert raw == audit["layers"][0]["rawMaskedTotals"]
    assert raw["newHoles"] == totals["fallbackLand"] > 0
    assert raw["reliableHoles"] == totals["reliableFallback"] > 0
    assert totals["newHoles"] == totals["lost"] == totals["gainedFromPrior"] == 0
    assert totals["gained"] == raw["gained"]
    assert totals["afterFree"] == raw["afterFree"] + totals["reliableFallback"]


def test_stencil_withdraws_an_exclusion_if_a_blocker_returns(tmp_path):
    base, scene, depths = _capture(tmp_path, extent=1.29)
    depth = np.full((40, 48), 5., np.float32)
    depth[16:23, 38:41] = 2
    np.savez(depths/"0.npz", name="0.png", depth=depth, confidence=np.ones_like(depth))
    mesh = read_base(base)
    # The trial hides both the foreground and the intermediate sheet,
    # exposing a gap where the original matched foreground would return
    # via stencil. The intermediate sheet has too little backing to hide.
    # Its return blocks that fallback, requiring a second audit.
    vertices = np.vstack(((mesh.vertices-[1, 2, 3])/3,
                          [[.7, -.5, 3], [1.6, -.5, 3], [1.6, .5, 3], [.7, .5, 3]]))
    faces = np.vstack((mesh.faces, np.array([[0, 1, 2], [0, 2, 3]]) + len(mesh.vertices)))
    surface = _Surface(vertices, faces, "python")
    spare = _Surface(vertices, faces[:0], "python")
    cameras, groups = _inputs(scene, depths, .02)
    hidden, audit = next(_evaluate(surface, scene, cameras, groups, .02, True, False,
                                    None, fallback=spare))
    assert audit["rolledBack"] == 1
    assert hidden.tolist() == [3]
    assert audit["totals"]["lostFromPrior"] == audit["totals"]["lost"] == 0
