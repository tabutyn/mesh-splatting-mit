"""The edit compiler must protect both topology and camera evidence."""

from types import SimpleNamespace

import numpy as np
import pytest

from meshsplat.core import Camera
from meshsplat.edit_codec import decode_batch, encode_batch, inspect_batch
from meshsplat.edit_stream import apply_edits, origins, split_precision
from meshsplat.edit_validation import filter_edits
from meshsplat.lod_patch import Patch
from meshsplat.retopology import _adjacency, _cut, _normal, build_edits
from meshsplat.surface_edits import _guard, surface_edits


def _board(n=9):
    y, x = np.mgrid[:n, :n]
    v = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 5.)))
    a = np.arange(x.size).reshape(n, n)[:-1, :-1].ravel()
    f = np.column_stack((a, a+1, a+n, a+n, a+1, a+n+1)).reshape(-1, 3)
    uv = np.broadcast_to([[0., 0.], [1., 0.], [0., 1.]], (len(f), 3, 2))
    return Patch(v, f, np.arange(len(f)), np.arange(len(f)), uv)


def _proposal(p):
    ids = np.array([54, 55, 56, 57, 71])
    a = p.vertices[p.faces[ids]].mean(axis=1)
    n = len(ids)
    delta = np.tile([0., 0., -.2], (n, 1))
    return SimpleNamespace(
        faces=np.array([[0, 2, 1], [1, 2, 3], [1, 3, 4]]), vertices=a+delta, anchors=a,
        displacement=np.linalg.norm(delta, axis=1), gaps=np.zeros(len(p.faces), bool),
        foreground=np.ones(n, bool), confidence=np.full(n, .96), support=np.full(n, 4),
        primary_consistent=np.ones(n, bool), photo_gain=np.full(n, .2),
        vertex_parents=ids, parents=ids[:3], colors=np.full((n, 3), 91, np.uint8),
        gap_support=np.full(len(p.faces), 4), gap_veto=np.zeros(len(p.faces), np.int32),
        stats={"pitch": .20})


def test_measured_insertions_preserve_all_old_edges_and_uv():
    p = _board()
    evidence = _proposal(p)
    groups = list(build_edits(p, evidence))
    q = apply_edits(p, ((g, .002) for g in groups))
    assert len(groups) == 5 and len(q.faces) == len(p.faces)+10
    assert np.allclose(q.vertices[-5:], evidence.vertices, atol=.0011)
    assert np.all(_normal(q.vertices[q.faces])[:, 2] > 0)
    assert np.all(q.uv.sum(axis=2) <= 1.000001)
    assert np.all(q.uv >= 0)
    outer = lambda x: set(map(tuple, np.argwhere(_adjacency(x.faces) < 0)))
    assert len(outer(q)) == len(outer(p))
    evidence.photo_gain[:] = 0
    assert not list(build_edits(p, evidence))


def test_diagonal_changes_require_four_covisible_measurements():
    from meshsplat.adaptive_surface import _flip_edges

    xy = np.array([[-2., 0.], [2., 0.], [0., .75], [0., -.75]])
    z = np.full(4, 4.)
    pts = np.column_stack((xy, z))
    votes = np.ones((3, 4), bool)
    f = np.array([[0, 1, 2], [1, 0, 3]])
    changed = _flip_edges(pts, xy, z, f, votes, .1, 3)
    assert set(changed[0]) & set(changed[1]) == {2, 3}
    assert (_normal(pts[changed])[:, 2] > 0).all()
    votes[0, 2] = False
    assert np.array_equal(_flip_edges(pts, xy, z, f, votes, .1, 3), f)


def test_only_measured_background_and_connected_foreground_are_admitted():
    p = _board()
    s = _proposal(p)
    s.vertices[:, 2] -= 1.
    s.displacement += 1.
    assert not list(build_edits(p, s))  # disconnected foreground
    s.foreground[:] = False
    assert not list(build_edits(p, s))  # background with no verified opening
    s.gaps[s.vertex_parents] = True
    s.gaps[0] = True  # exterior boundary
    s.gaps[24] = True
    s.gap_veto[24] = 1
    island, cut = build_edits(p, s)
    assert 0 not in cut.remove and 24 not in cut.remove
    assert len(island.remove) == 0
    assert np.all(origins(p, island.anchors) == origins(p, island.anchors)[0])
    assert np.allclose(origins(p, island.anchors)+.002*island.delta, s.vertices, atol=.0011)
    s.gaps.fill(True)
    _, bounded = build_edits(p, s)
    assert len(bounded.remove) < len(p.faces)//2
    assert 99 not in bounded.remove
    s.support[:] = 2
    assert not list(build_edits(p, s))
    s.gap_veto[:] = 1
    assert not list(build_edits(p, s))


def test_depth_confirmation_checks_other_views_and_ignores_occluders():
    p = _board()
    edits = list(build_edits(p, _proposal(p)))
    def views(depth):
        return [SimpleNamespace(camera=Camera(220, 220, 115., 115., 110., 110., np.eye(3),
                                              np.array([x, -4., 0.])),
                                depth=np.full((220, 220), depth)) for x in [-3.9, -4.3]]
    assert filter_edits(p, edits, views(4.8))
    assert not filter_edits(p, edits, views(5.))
    assert not filter_edits(p, edits, views(1.))
    assert not filter_edits(p, edits, views(4.8)[:1])


def test_fold_cascade_does_not_discard_unrelated_measurements():
    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                    [2., 0., 0.], [3., 0., 0.], [2., 1., 0.]])
    faces = np.arange(6).reshape(2, 3)
    codes = np.zeros((6, 3), np.int32)
    codes[1, 0] = -(1 << 26)
    codes[3, 2] = 17
    _guard(xyz, faces, codes, .004)
    assert not codes[:3].any()
    assert codes[3, 2] == 17


def test_surface_ranges_weld_all_borders_and_survive_partial_precision():
    p = _board(24)
    d = np.zeros_like(p.vertices)
    d[:, 2] = .137
    d[233, 1] = 3.7  # intentionally inverts a face without the sweep guard
    reserved = [_cut(np.array([111, 112]))]
    edits = list(surface_edits(p, d, reserved=reserved, max_faces=192))
    assert len(edits) >= 4
    moved, claimed = set(), set()
    for b in edits:
        assert not set(b.remove) & (claimed | {111, 112})
        claimed.update(b.remove)
        packet = encode_batch(b, parent_faces=len(p.faces))
        assert inspect_batch(packet)["uvCoding"] == "identity"
        b = decode_batch(packet, parent_faces=len(p.faces))
        assert np.array_equal(b.sources, b.remove)
        assert not b.confidence.any()
        base = origins(p, b.anchors)
        assert np.allclose(base[b.faces], p.vertices[p.faces[b.remove]])
        changed = set(map(tuple, base[(b.delta != 0).any(axis=1)]))
        assert changed and not moved.intersection(changed)
        assert all(0 < x < 23 and 0 < y < 23 for x, y, z in changed)
        moved |= changed
        coarse, _ = split_precision(b)
        for amount in [0., .3, 1.]:
            for level in [0., .5, 1.]:
                new = base + amount*.002*((1-level)*4*coarse.delta + level*b.delta)
                assert np.all(_normal(new[b.faces])[:, 2] > 0)
    assert not list(surface_edits(p, np.zeros_like(d)))
    with pytest.raises(ValueError):
        list(surface_edits(p, d[:1]))
