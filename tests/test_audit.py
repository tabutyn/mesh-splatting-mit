"""Independent depth votes on tiny completion patches with known camera Z."""
import json

import numpy as np
import pytest
from PIL import Image

from meshsplat.audit import audit_completion
from meshsplat.completion import complete


def _completion(root, monkeypatch, *, empty=False):
    # Cameras 06 and 07 repeat the centers of a reference and a support.
    offsets = [0, 1, 2, 3, 4, 5, 0, 1, 8, 9, 10, 11]
    (root / "cameras.txt").write_text("1 PINHOLE 64 64 32 32 32 32\n")
    (root / "images.txt").write_text("".join(
        f"{i+1} 1 0 0 0 {dx/100} 0 0 1 {i:02}.png\n\n" for i, dx in enumerate(offsets)))
    (root / "images").mkdir()
    for i in (0, 8, 4):
        Image.new("RGB", (64, 64)).save(root / "images" / f"{i:02}.png")
    source = root / "input.npz"
    np.savez(source, vertices=[[-1, 0, 2], [1, 0, 2], [0, 1, 2]],
             faces=[[0, 1, 2]], colors=np.ones((3, 3)))

    # Use the real completion writer, substituting only ranking and stereo.
    # Both patches have an anchor and a measured vertex on the Z=2 plane.
    # One inferred vertex lies in front of it and the other is occluded.
    def recover(view, *args, **kwargs):
        report = dict(reference=view.name, pairs=[(9, 10), (10, 11)], added_faces=0)
        if empty or view.name == "08.png":
            return None, report
        first = view.name == "00.png"
        y = -.3 if first else .3
        report.update(added_faces=1, pairs=[(1, 2), (2, 3)] if first else [(1, 5), (2, 5)])
        return dict(vertices=np.array([[-.4, y, 2], [.4, y, 2], [0, y/2, 1 if first else 3]]),
                    faces=np.array([[0, 1, 2]]), colors=np.ones((3, 3)),
                    anchors=np.array([True, False, False]),
                    shared_anchors=np.array([first, False, False]),
                    measured=np.array([False, True, False])), report

    ranks = [(3, "00.png"), (2, "08.png"), (1, "04.png")]
    monkeypatch.setattr("meshsplat.completion.rank_views", lambda *args: ranks)
    monkeypatch.setattr("meshsplat.completion.recover", recover)
    out = root / "recovered"
    complete(root, source, out, limit=2)
    return out


def _depths(root, values, confidence=.8):
    folder = root / "depths"
    folder.mkdir()
    for i, z in enumerate(values):
        # Half-size maps exercise scaling of the original camera intrinsics.
        np.savez(folder / f"{i}.npz", name=f"{i:02}.png", depth=np.full((32, 32), z, "f"),
                 confidence=np.full((32, 32), confidence, "f"))
    return folder


def test_exclusion_counts_centers_across_accepted_increments_only(tmp_path, monkeypatch):
    out = _completion(tmp_path, monkeypatch)
    depths = _depths(tmp_path, [4]*8 + [2]*4)
    all_maps = audit_completion(tmp_path, out, depths, pitch=.01)
    assert (all_maps["maps"], all_maps["viewpoints"], all_maps["excluded_maps"]) == (12, 10, 0)
    # Six distinct conflicting centers against four matching ones. Counting
    # the two duplicate maps again would incorrectly make this a strong conflict.
    assert all_maps["groups"]["anchor"]["more_conflicts"] == 2
    assert all_maps["groups"]["anchor"]["strong_conflicts"] == 0
    held = audit_completion(tmp_path, out, depths, pitch=.01, exclude_used=True)
    assert (held["maps"], held["viewpoints"], held["excluded_maps"]) == (4, 4, 8)
    assert held["added_vertices"] == 6
    matched = dict(vertices=2, at_least_two=2, no_votes=0, more_conflicts=0, strong_conflicts=0)
    assert held["groups"] == dict(
        anchor=matched, stereo_confirmed=matched,
        inferred=dict(vertices=2, at_least_two=0, no_votes=1, more_conflicts=1, strong_conflicts=1))


@pytest.mark.parametrize("depths, more, strong", [
    ([2, 2, 4, 4], 0, 0),   # A tie is not a majority.
    ([2, 4, 4, 4], 2, 0),   # Three conflicts but only two more than matches.
    ([2, 4, 4, 4, 4], 2, 2),
    ([4, 4, 4], 2, 2),      # No agreement anywhere is a reportable outcome.
])
def test_conflict_thresholds(tmp_path, monkeypatch, depths, more, strong):
    out = _completion(tmp_path, monkeypatch)
    result = audit_completion(tmp_path, out, _depths(tmp_path, depths), pitch=.01)
    matched = result["groups"]["stereo_confirmed"]
    assert (matched["more_conflicts"], matched["strong_conflicts"]) == (more, strong)
    assert matched["no_votes"] == 0


def test_masked_depths_and_no_eligible_cameras_are_different(tmp_path, monkeypatch):
    out = _completion(tmp_path, monkeypatch)
    depths = _depths(tmp_path, [2]*8)
    result = audit_completion(tmp_path, out, depths, pitch=.01, min_confidence=.9)
    for group in result["groups"].values():
        assert group["no_votes"] == group["vertices"] == 2
        assert group["more_conflicts"] == group["at_least_two"] == 0
    with pytest.raises(ValueError, match="eligible"):
        audit_completion(tmp_path, out, depths, pitch=.01, exclude_used=True)


def test_no_accepted_patch_has_empty_groups(tmp_path, monkeypatch):
    out = _completion(tmp_path, monkeypatch, empty=True)
    result = audit_completion(tmp_path, out, _depths(tmp_path, [2, 2]), pitch=.01, exclude_used=True)
    assert result["added_vertices"] == 0
    assert set(result["groups"]) == {"anchor", "stereo_confirmed", "inferred"}
    assert all(not any(group.values()) for group in result["groups"].values())


@pytest.mark.parametrize("damage, error", [
    ("mesh", "Mesh hash"), ("flags", "Vertex flags"), ("version", "provenance"),
    ("count", "counts"), ("reference", "reference camera"), ("pair", "camera index"),
    ("missing_increment", "Incomplete completion increment list"),
    ("empty_pairs", "Missing stereo pairs in accepted increment"),
])
def test_rejects_unbound_or_invalid_evidence(tmp_path, monkeypatch, damage, error):
    out = _completion(tmp_path, monkeypatch)
    path = out / "completion.json"
    report = json.loads(path.read_text())
    if damage == "mesh":
        with np.load(out / "mesh.npz") as data:
            arrays = dict(data)
        arrays["vertices"][-1, 2] += .5
        np.savez(out / "mesh.npz", **arrays)
    elif damage == "flags":
        flags = np.load(out / "vertex_provenance.npy")
        flags[-1] = 4
        np.save(out / "vertex_provenance.npy", flags)
    elif damage == "version":
        report["provenance"]["version"] += 1
    elif damage == "count":
        report["output_vertices"] += 1
    elif damage == "reference":
        report["increments"][0]["reference"] = "absent.png"
    elif damage == "missing_increment":
        report["increments"].pop()
    elif damage == "empty_pairs":
        report["increments"][0]["pairs"] = []
    else:
        report["increments"][0]["pairs"][0][1] = -1
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match=error):
        audit_completion(tmp_path, out, _depths(tmp_path, [2]*12), pitch=.01, exclude_used=True)
