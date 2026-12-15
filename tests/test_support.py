import json

import numpy as np
import pytest

from meshsplat.core import Camera
from meshsplat.fusion import _Map
from meshsplat.support import Evidence, _recover_edges, filter_mesh, main, measure, score, select


def _camera_map(x, z=4., width=64):
    c = Camera(width, width, 54., 54., width/2, width/2, np.eye(3), [-x, 0., 0.])
    depth = np.full((width, width), z, np.float32)
    return _Map(str(x), c, depth, np.ones_like(depth), ())


def _grid(rows, columns):
    y, x = np.mgrid[:rows, :columns]
    a = np.arange(x.size, dtype=np.int32).reshape(rows, columns)[:-1, :-1].ravel()
    faces = np.stack((a, a+columns, a+1, a+1, a+columns, a+columns+1), axis=1)
    vertices = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 4.)))
    return vertices, faces.reshape(-1, 3)


def _evidence(good):
    n = len(good)
    return Evidence(agreement=np.full(n, 5), free_space=np.zeros(n),
                    spread_deg=np.where(good, 10., .4), pixel_size=np.full(n, .1),
                    nearest=np.full(n, np.inf), neighborhood=np.full(n, np.inf),
                    landmark_radius=2., pitch=1., viewpoints=5)


def test_occlusion_invalid_rays_and_free_space_have_different_effects():
    points = np.array([[0., 0., z] for z in (4., 3., 5.)] + [[100., 2., 4.]])
    camera = _camera_map(0.)
    evidence = measure(points, [camera, _camera_map(1., 0.)], [], pitch=.1)
    np.testing.assert_array_equal(evidence.agreement, [1, 0, 0, 0])
    np.testing.assert_array_equal(evidence.free_space, [0, 1, 0, 0])
    np.testing.assert_array_equal(evidence.spread_deg, 0)
    assert not score(evidence).any()


def test_rotations_from_one_optical_center_cannot_manufacture_support():
    points = np.array([[0., 0., 4.], [.1, .1, 4.]])
    a = _camera_map(0.)
    b = _camera_map(0.)
    b.camera.rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    for maps in [[a, b, _camera_map(0., 7.)], [_camera_map(0., 7.), b, a]]:
        evidence = measure(points, maps, [], pitch=.1)
        np.testing.assert_array_equal(evidence.agreement, [1, 1])
        np.testing.assert_array_equal(evidence.free_space, [0, 0])
        assert evidence.viewpoints == 1
        assert not score(evidence).any()


def test_nonzero_rotating_camera_keeps_one_vote_despite_roundoff():
    xyz = np.array([[0., 0., 4.]])
    maps = [_camera_map(.41) for _ in range(3)]
    for m, angle in zip(maps, [0., .237, -.341]):
        c, s = np.cos(angle), np.sin(angle)
        m.camera.rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        m.camera.translation = -m.camera.rotation @ np.array([.41, 0., 0.])
    e = measure(xyz, maps, [], pitch=.1)
    assert e.viewpoints == 1 and e.agreement[0] == 1
    with pytest.raises(ValueError, match="Group maps"):
        measure(xyz, [maps[0], _camera_map(1.), maps[1]], [], pitch=.1)


def test_coherent_stereo_keeps_a_sparse_patch_but_not_a_few_votes():
    xyz, faces = _grid(19, 19)
    e = _evidence(np.zeros(len(xyz), bool))
    e.agreement[:] = 3
    e.spread_deg[:] = 4
    e.pixel_size[:] = .34
    e.nearest[:] = 2*e.landmark_radius
    e.neighborhood[:] = 4*e.landmark_radius
    e.free_space[:] = 1
    assert not score(e).any()
    keep, raw, smooth = select(faces, e)
    assert keep.all() and raw.all()
    np.testing.assert_allclose(smooth, .8)
    e.free_space[:] = 2
    e.free_space[159:163] = 0
    keep, raw, smooth = select(faces, e)
    assert raw.sum() == 4 and smooth.max() < .4 and not keep.any()


@pytest.mark.parametrize("field, value", [
    ("agreement", 2), ("spread_deg", 2.9), ("pixel_size", .43),
    ("nearest", 5.1), ("neighborhood", 10.1), ("free_space", 2),
])
def test_patch_requires_parallax_agreement_and_nearby_tracks(field, value):
    xyz, faces = _grid(12, 12)
    e = _evidence(np.zeros(len(xyz), bool))
    e.agreement[:] = 3
    e.spread_deg[:] = 4.
    e.pixel_size[:] = .32
    e.nearest[:] = 4.
    e.neighborhood[:] = 8.
    getattr(e, field)[:] = value
    keep, raw, _ = select(faces, e)
    assert not keep.any() and not raw.any()


def test_rigid_frame_and_metric_scale_do_not_affect_evidence():
    vertices, faces = _grid(17, 19)
    vertices[:, :2] = (vertices[:, :2]-8)*.06
    landmarks = vertices[::7]
    maps = [_camera_map(x) for x in (-1., -.65, .55, 1.)]
    a = measure(vertices, maps, landmarks, pitch=.12)
    # Rotate the plane's original normal into a different world axis.
    R = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    t, scale = np.array([.41, -2.3, .29]), .13
    for m in maps:
        c = m.camera
        c.rotation = c.rotation @ R.T
        c.translation = c.translation * scale - c.rotation @ t
        m.depth *= scale
    b = measure(scale*vertices @ R.T+t, maps, scale*landmarks @ R.T+t, pitch=.12*scale)
    np.testing.assert_array_equal(a.agreement, b.agreement)
    np.testing.assert_allclose(a.spread_deg, b.spread_deg, atol=1e-4)
    np.testing.assert_allclose(a.neighborhood*scale, b.neighborhood, rtol=1e-5)
    np.testing.assert_array_equal(select(faces, a)[0], select(faces, b)[0])
    assert score(b).all()


def test_landmarks_allow_moderate_parallax_without_overriding_contradictions():
    e = _evidence(np.zeros(6, bool))
    e.agreement[:] = 2
    e.spread_deg[:] = 2.
    e.nearest[:] = .3
    e.neighborhood[:] = 2.
    e.agreement[1] = 1
    e.free_space[2] = 12
    e.spread_deg[3] = 0.
    e.neighborhood[4] = 6.
    e.nearest[5] = 4.
    np.testing.assert_array_equal(score(e), [True, False, False, False, False, False])


def test_duplicate_landmark_positions_are_one_neighbor_by_default():
    xyz = np.array([[0., 0., 4.]])
    cameras = [_camera_map(-.13), _camera_map(.13)]
    repeated = np.repeat(xyz, 8, axis=0)
    a = measure(xyz, cameras, repeated, pitch=.1)
    b = measure(xyz, cameras, repeated, pitch=.1, keep_duplicate_tracks=True)
    assert a.nearest[0] == b.nearest[0] == 0
    assert np.isinf(a.neighborhood[0]) and not score(a).any()
    assert b.neighborhood[0] == 0 and score(b).all()
    # Unique landmarks give identical evidence in either mode.
    distinct = repeated.copy()
    distinct[:, 0] += .01*np.arange(len(distinct))[::-1]
    a = measure(xyz, cameras, distinct, pitch=.1)
    b = measure(xyz, cameras, distinct, pitch=.1, keep_duplicate_tracks=True)
    np.testing.assert_array_equal(a.neighborhood, b.neighborhood)
    np.testing.assert_array_equal(a.nearest, b.nearest)
    assert a.landmark_radius == b.landmark_radius


def test_duplicate_or_degenerate_faces_cannot_pass_a_component_threshold():
    xyz, faces = _grid(6, 7)
    evidence = _evidence(np.ones(len(xyz), bool))
    assert not select(faces, evidence, vertices=xyz)[0].any()
    for repeated in (faces[:4], faces[:4, ::-1], np.roll(faces[:4], 1, axis=1)):
        with pytest.raises(ValueError, match="Duplicate triangle"):
            select(np.vstack((faces, repeated)), evidence)
    with pytest.raises(ValueError, match="Repeated vertex index"):
        select(np.array([[0, 0, 2]]), evidence)
    with pytest.raises(ValueError, match="Zero-area triangle"):
        select(np.array([[0, 1, 2]]), evidence, vertices=xyz)


def test_thin_occlusions_are_closed_but_a_connected_weak_sheet_stops():
    vertices, faces = _grid(13, 70)
    x = vertices[:, 0]
    good = (x < 22) & (x != 9)
    keep, raw, smooth = select(faces, _evidence(good), smooth_steps=5)
    assert not raw[x == 9].any()
    assert smooth[x == 9].min() > 0
    assert keep[(x[faces] < 22).all(axis=1)].all()
    assert not keep[(x[faces] > 40).all(axis=1)].any()


def test_disconnected_sheets_require_their_own_evidence_and_dominance_is_optional():
    a, fa = _grid(10, 10)
    b, fb = _grid(7, 7)
    c, fc = _grid(13, 13)
    faces = np.concatenate((fa, fb+len(a), fc+len(a)+len(b)))
    e = _evidence(np.arange(len(a)+len(b)+len(c)) < len(a)+len(b))
    keep, _, _ = select(faces, e)
    np.testing.assert_array_equal(keep, np.arange(len(faces)) < len(fa)+len(fb))
    keep, _, _ = select(faces, e, dominant=True)
    np.testing.assert_array_equal(keep, np.arange(len(faces)) < len(fa))


def _extension():
    v, f = _grid(12, 42)
    x = v[:, 0]
    keep = (x[f] <= 6).all(axis=1)
    e = _evidence(x <= 6)
    e.agreement[x > 6] = 3
    e.spread_deg[x > 6] = 2.
    e.pixel_size[:] = .45
    return x, f, keep, e


def test_edge_recovery_uses_saved_faces_and_is_invariant_to_order_and_scale():
    x, faces, keep, e = _extension()
    assert not score(e)[x > 6].any()
    expected = ~keep
    assert np.array_equal(_recover_edges(faces, keep, e), expected)
    assert np.array_equal(_recover_edges(faces.astype(np.uint64), keep, e), expected)
    order = np.random.default_rng(55).permutation(len(keep))
    for factor in (1e-6, 1e6):
        e.pitch = factor
        e.pixel_size.fill(.45*factor)
        added = _recover_edges(faces[order, ::-1], keep[order], e)
        np.testing.assert_array_equal(added, expected[order])
    assert not _recover_edges(faces, keep, e, int(expected.sum()+1)).any()
    assert not _recover_edges(faces, np.ones_like(keep), e).any()
    assert not _recover_edges(faces, np.zeros_like(keep), e).any()


@pytest.mark.parametrize("field,value", [
    ("agreement", 2), ("free_space", 3), ("spread_deg", .5), ("pixel_size", 2.),
])
def test_weak_or_contradicted_extensions_cannot_borrow_boundary_evidence(field, value):
    x, faces, keep, e = _extension()
    getattr(e, field)[x > 6] = value
    assert not _recover_edges(faces, keep, e).any()


def test_edge_recovery_rejects_islands_and_single_vertex_or_short_edge_attachment():
    v, f = _grid(10, 10)
    keep = np.arange(len(f)*2) < len(f)
    for shared_vertices in range(4):
        # A second sheet shares zero, one, two or three successive rim
        # vertices. Even the last case shares only two complete edges.
        indices = np.arange(len(v))+len(v)
        indices[:shared_vertices] = np.arange(shared_vertices)
        faces = np.vstack((f, indices[f]))
        e = _evidence(np.ones(2*len(v), bool))
        assert not _recover_edges(faces, keep, e).any()


def test_edge_recovery_stops_at_local_free_space_and_shortens_unseen_tails():
    x, f, keep, e = _extension()
    e.free_space[x == 25] = 4
    added = _recover_edges(f, keep, e)
    assert added[(x[f] == 12).any(axis=1)].all()
    assert not added[(x[f] > 25).any(axis=1)].any()
    e.free_space[:] = 0
    e.agreement[x >= 30] = 0
    added = _recover_edges(f, keep, e)
    assert added[(x[f] == 15).any(axis=1)].all()
    assert not added[(x[f] >= 39).any(axis=1)].any()
    e.agreement[x >= 30] = 2
    assert _recover_edges(f, keep, e)[~keep].all()


def test_nonmanifold_rims_cannot_supply_extra_attachments():
    v, f = _grid(10, 10)
    # One candidate shares a complete boundary with two retained sheets.
    # None of those three-way edges can count as a manifold attachment.
    nodes = np.arange(len(v))
    sheets = [np.where(nodes < 10, nodes, nodes + i*len(v)) for i in range(3)]
    faces = np.vstack([indices[f] for indices in sheets])
    keep = np.arange(len(faces)) < 2*len(f)
    e = _evidence(np.ones(3*len(v), bool))
    assert not _recover_edges(faces, keep, e).any()


def _scene(tmp_path):
    depths = tmp_path/"depths"
    depths.mkdir()
    (tmp_path/"cameras.txt").write_text("1 PINHOLE 64 64 54 54 32 32\n")
    lines = []
    for i, center in enumerate([-.95, -.55, .55, .95]):
        name = f"camera-{i}.png"
        lines.append(f"{i+1} 1 0 0 0 {-center} 0 0 1 {name}\n\n")
        m = _camera_map(center)
        np.savez(depths/f"{3-i}.npz", name=name, depth=m.depth, confidence=m.confidence)
    (tmp_path/"images.txt").write_text("".join(lines))
    xyz, faces = _grid(8, 8)
    xyz[:, :2] = (xyz[:, :2]-4)*.08
    v = np.concatenate((xyz, xyz+[0, 0, 2]))
    f = np.concatenate((faces+len(xyz), faces))
    colors = np.random.default_rng(43).uniform(size=v.shape).astype("f")
    normals = np.tile([0., 0., -1.], (len(v), 1))
    source = tmp_path/"source.npz"
    np.savez(source, vertices=v, faces=f, colors=colors, normals=normals)
    (tmp_path/"fusion.json").write_text(json.dumps({"voxel_size": .18}))
    return source, depths


def test_cli_recovered_mask_is_in_source_order_and_carries_original_rgb(tmp_path, monkeypatch):
    source, depths = _scene(tmp_path)
    v, faces = _grid(12, 42)
    x, _, _, evidence = _extension()
    rgb = np.random.default_rng(5).random(v.shape)
    np.savez(source, vertices=v, faces=faces, colors=rgb)
    monkeypatch.setattr("meshsplat.support.measure", lambda *a, **kw: evidence)
    before = select(faces, evidence, smooth_steps=0, dominant=True)[0]
    assert before.any() and not before[(x[faces] > 30).all(axis=1)].any()
    out = tmp_path/"outer"
    main([str(tmp_path), str(source), str(depths), "--out", str(out), "--dominant",
          "--smooth-steps", "0", "--recover-edges"])
    keep = np.load(out/"keep.npy")
    added = np.load(out/"edge_faces.npy")
    assert keep.all() and added.any()
    np.testing.assert_array_equal(added, keep & ~before)
    assert json.loads((out/"support.json").read_text())["recovered_faces"] == int(added.sum())
    with np.load(out/"mesh.npz") as mesh:
        np.testing.assert_array_equal(mesh["faces"], faces)
        np.testing.assert_array_equal(mesh["vertices"], v)
        np.testing.assert_array_equal(mesh["colors"], rgb)


def test_output_mask_preserves_input_order_positions_normals_and_colors(tmp_path):
    source, depths = _scene(tmp_path)
    original = source.read_bytes()
    out = tmp_path/"selection"
    result = filter_mesh(tmp_path, source, depths, out)
    assert result["landmarks"] == 0 and result["cameras"] == 4
    assert result["retained_vertices"] == 64
    assert result["input_faces"] == 2*result["retained_faces"]
    keep = np.load(out/"keep.npy")
    with np.load(source) as before, np.load(out/"mesh.npz") as after:
        for name in ("vertices", "colors", "normals"):
            np.testing.assert_array_equal(after[name], before[name][:64])
        np.testing.assert_array_equal(after["faces"], before["faces"][keep])
    with np.load(out/"support.npz") as ev:
        np.testing.assert_array_equal(ev["agreement"][:64], 4)
        np.testing.assert_array_equal(ev["agreement"][64:], 0)
    assert source.read_bytes() == original
    with pytest.raises(ValueError, match="empty output"):
        filter_mesh(tmp_path, source, depths, out)
    mask = tmp_path/"mask"
    filter_mesh(tmp_path, source, depths, mask, mask_only=True)
    assert not (mask/"mesh.npz").exists()
    np.testing.assert_array_equal(np.load(mask/"keep.npy"), keep)
    assert not (mask/"edge_faces.npy").exists()
    edges = tmp_path/"edges"
    main([str(tmp_path), str(source), str(depths), "--out", str(edges), "--recover-edges"])
    edge_report = json.loads((edges/"support.json").read_text())
    assert edge_report["recover_edges"] and edge_report["recovered_faces"] == 0
    np.testing.assert_array_equal(np.load(edges/"keep.npy"), keep)
    np.testing.assert_array_equal(np.load(edges/"edge_faces.npy"), np.zeros_like(keep))


def test_partial_or_miscalibrated_inputs_fail_explicitly(tmp_path):
    source, depths = _scene(tmp_path)
    (depths/"depths.json").write_text('{"frames":[]}')
    with pytest.raises(ValueError, match="Incomplete"):
        filter_mesh(tmp_path, source, depths, tmp_path/"out")
    with pytest.raises(ValueError, match="positive voxel"):
        measure(np.ones((3, 3)), [], [], pitch=0.)
    with pytest.raises(ValueError, match="No calibrated depth"):
        measure(np.ones((3, 3)), [_camera_map(0., 0)], [], pitch=.01)


def test_cli_reports_input_and_distinct_track_counts(tmp_path):
    source, depths = _scene(tmp_path)
    points = "".join(f"{i} 0 0 4 128 128 128 0\n" for i in range(1, 9))
    (tmp_path/"points3D.txt").write_text(points)
    for option, count in [([], 1), (["--keep-duplicate-tracks"], 8)]:
        out = tmp_path/f"out{count}"
        main([str(tmp_path), str(source), str(depths), "--out", str(out), "--dominant", *option])
        report = json.loads((out/"support.json").read_text())
        assert report["landmarks"] == count
        assert report["input_landmarks"] == 8 and report["unique_landmarks"] == 1
        assert report["keep_duplicate_tracks"] == bool(option)
        assert report["retained_faces"] == 98
