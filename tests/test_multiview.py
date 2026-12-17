"""End-to-end depth extraction with real image files and untracked COLMAP points."""

import json

import numpy as np
import pytest

from meshsplat.colmap import read_scene
from meshsplat.demo import make_scene
from meshsplat.fusion import fuse
from meshsplat.multiview import Pairs, _image_names, sweep


def test_sorted_depth_archive_for_every_view(tmp_path):
    make_scene(tmp_path, 80)
    frames, _ = read_scene(tmp_path)
    output = tmp_path / "depth"
    info = sweep(tmp_path, output, max_side=64, planes=24, supports=3)
    assert json.loads((output / "depths.json").read_text()) == info
    assert [row["name"] for row in info["frames"]] == [f.name for f in frames]
    assert not list(output.glob("*.part"))
    for i, row in enumerate(info["frames"]):
        assert len(set(row["supports"])) == 3 and i not in row["supports"]
        assert row["near"] < 3.5 < row["far"]
        with np.load(output / row["file"], allow_pickle=False) as data:
            assert data["name"].item() == frames[i].name
            assert data["neighbors"].tolist() == [frames[j].name for j in row["supports"]]
            depth, conf = data["depth"], data["confidence"]
            assert depth.shape == conf.shape == (48, 64)
            assert (conf > 0).sum() == row["valid"] > 100
            np.testing.assert_array_equal(depth > 0, conf > 0)
            # The matcher samples inverse depth and stores float32 camera Z.
            assert depth[depth > 0].min() >= row["near"]*(1-1e-6)
            assert depth.max() <= row["far"]*(1+1e-6)
    with pytest.raises(ValueError, match="empty"):
        sweep(tmp_path, output)


def test_calibrated_views_without_sparse_points(tmp_path):
    make_scene(tmp_path, 80)
    (tmp_path / "sparse/0/points3D.txt").unlink()
    frames, points = read_scene(tmp_path)
    assert not points
    depths = tmp_path / "depths"
    info = sweep(tmp_path, depths, max_side=64, planes=32, supports=3,
                 depth_range=(3., 6.), exclude=[frames[0].name])
    assert len(info["frames"]) == len(frames)-1
    for row in info["frames"]:
        assert (row["near"], row["far"]) == (3., 6.)
        assert row["valid"] > 100
        assert frames[0].name not in row["neighbors"]
        assert row["name"] not in row["neighbors"]
    result = fuse(tmp_path, depths, tmp_path / "mesh", voxel_size=.08)
    assert result["contributing_cameras"] >= 3 and result["faces"] > 100


def test_depth_range_requires_valid_bounds_and_distinct_views(tmp_path):
    make_scene(tmp_path, 64)
    frames, _ = read_scene(tmp_path)
    for interval in [(0, 1), (2, 2), (4, 2), (1, np.inf), (np.nan, 5)]:
        with pytest.raises(ValueError, match="depth range"):
            Pairs(frames, {}, depth_range=interval)
    frames[1].camera = frames[0].camera
    with pytest.raises(ValueError, match="distinct camera"):
        Pairs(frames[:2], {}, depth_range=(3., 6.)).select(0, 1)


def test_no_baseline_or_missing_sparse_input(tmp_path):
    make_scene(tmp_path, 64)
    frames, points = read_scene(tmp_path)
    with pytest.raises(ValueError, match="sparse"):
        Pairs(frames, {})
    frames[1].camera = frames[0].camera
    with pytest.raises(ValueError, match="distinct camera"):
        Pairs(frames[:2], points).select(0, 4)


def test_restricted_references_keep_scene_ids_and_exclude_supports(tmp_path):
    make_scene(tmp_path, 64)
    frames, _ = read_scene(tmp_path)
    held, reference = frames[0], frames[-1]
    # A true holdout must never even be decoded.
    (tmp_path / "images" / held.name).unlink()
    refs, excluded = tmp_path / "references.txt", tmp_path / "excluded.json"
    refs.write_text(reference.name+"\n\n", encoding="utf-8")
    excluded.write_text(json.dumps({"held": held.name}), encoding="utf-8")
    out = tmp_path / "depth"
    info = sweep(tmp_path, out, max_side=48, planes=16, supports=4,
                 references=_image_names(refs), exclude=_image_names(excluded))
    row, = info["frames"]
    assert row["name"] == reference.name
    assert row["file"] == f"{len(frames)-1:06d}.npz"
    assert held.name not in row["neighbors"] and reference.name not in row["neighbors"]
    assert row["neighbors"] == [frames[i].name for i in row["supports"]]
    assert info["excluded"] == [held.name] and info["training_views"] == len(frames)-1
    with np.load(out / row["file"], allow_pickle=False) as data:
        assert data["neighbors"].tolist() == row["neighbors"]
        assert data["neighbor_indices"].tolist() == row["supports"]


def test_selection_rejects_unknown_conflicting_and_empty_references(tmp_path):
    make_scene(tmp_path, 64)
    frames, _ = read_scene(tmp_path)
    name = frames[0].name
    for options in (dict(references=[]), dict(exclude=["missing.png"]),
                    dict(references=[name], exclude=[name])):
        with pytest.raises(ValueError):
            sweep(tmp_path, tmp_path / "out", **options)
    assert not (tmp_path / "out").exists()
    path = tmp_path / "references.json"
    path.write_text(json.dumps([name]))
    assert _image_names(path) == {name}
    path.write_text(json.dumps([False]))
    with pytest.raises(ValueError, match="JSON"):
        _image_names(path)
