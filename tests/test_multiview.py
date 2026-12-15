"""End-to-end depth extraction with real image files and untracked COLMAP points."""

import json

import numpy as np
import pytest

from meshsplat.colmap import read_scene
from meshsplat.demo import make_scene
from meshsplat.multiview import Pairs, sweep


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


def test_no_baseline_or_missing_sparse_input(tmp_path):
    make_scene(tmp_path, 64)
    frames, points = read_scene(tmp_path)
    with pytest.raises(ValueError, match="sparse"):
        Pairs(frames, {})
    frames[1].camera = frames[0].camera
    with pytest.raises(ValueError, match="distinct camera"):
        Pairs(frames[:2], points).select(0, 4)
