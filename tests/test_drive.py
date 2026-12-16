"""Rectified drive poses, static masks and a calibrated synthetic road."""

import json

import numpy as np
from PIL import Image
import pytest

from meshsplat.colmap import read_scene, read_view
from meshsplat.drive import DrivePairs, kitti_sequence, prepare_drive
from meshsplat.drive_demo import road
from meshsplat.fusion import fuse
from meshsplat.multiview import sweep


def test_drive_without_points_reconstructs_metric_road(tmp_path):
    scene, depths, out = (tmp_path/k for k in ("scene", "depths", "mesh"))
    info = prepare_drive(tmp_path, road(tmp_path), scene, near=2.3, far=15., window=.15)
    frames, points = read_scene(scene)
    assert len(frames) == 8 and not points
    np.testing.assert_allclose(frames[1].camera.center, [.55, 0, 0])
    np.testing.assert_allclose(frames[-1].camera.center, [.55, 0, 1.35])
    assert info["origin_m"] == [500000, 0, 4000000]
    assert not read_view(scene, frames[0], 112).mask[:, :10].any()
    selected, near, far = DrivePairs(frames, info).select(0, 8)
    assert selected[0] == 1 and set(selected) == {1, 2, 3}
    assert (near, far) == (2.3, 15.)
    result = sweep(scene, depths, max_side=112, planes=64, supports=3)
    assert len(result["frames"]) == 8
    with np.load(depths/"000000.npz") as data:
        assert not data["depth"][:, :10].any()
    summary = fuse(scene, depths, out, voxel_size=.07, min_component=20,
                   min_views=3, min_confidence=.15)
    assert summary["contributing_cameras"] == 8 and summary["faces"] > 500
    with np.load(out/"mesh.npz") as data:
        errors = np.abs(data["vertices"][:, 1]-1.6)
    assert np.median(errors) < .04 and np.percentile(errors, 95) < .14


def test_monocular_segment_uses_local_time_and_preserves_world_origin(tmp_path):
    spec = road(tmp_path)
    for frame in spec["frames"]:
        del frame["images"]["right"], frame["masks"]["right"]
    spec["frames"][3].pop("masks")
    scene = tmp_path / "mono"
    info = prepare_drive(tmp_path, spec, scene, start=1, stop=4, stride=2, window=.25)
    frames, _ = read_scene(scene)
    assert [row["frame"] for row in info["views"]] == [1, 3]
    np.testing.assert_allclose(frames[0].camera.center, [0, 0, 0])
    np.testing.assert_allclose(frames[1].camera.center + info["origin_m"],
                               [500000, 0, 4000001.35], rtol=0, atol=1e-8)
    assert read_view(scene, frames[1], 112).mask.all()
    selected, _, _ = DrivePairs(frames, info).select(0, 4)
    assert selected.tolist() == [1]
    with pytest.raises(ValueError, match="parallax"):
        DrivePairs(frames, dict(info, window=.05)).select(0, 1)


def test_drive_excludes_views_from_both_roles(tmp_path):
    scene = tmp_path / "scene"
    prepare_drive(tmp_path, road(tmp_path), scene, near=2.3, far=15., window=.15)
    frames, _ = read_scene(scene)
    stats = sweep(scene, tmp_path / "depths", references=[frames[0].name],
                  exclude=[frames[1].name], max_side=56, planes=16, supports=3)
    assert len(stats["frames"]) == 1
    assert sorted(stats["frames"][0]["supports"]) == [2, 3]


def test_drive_rejects_bad_poses_names_and_times(tmp_path):
    for i, field in enumerate(("pose", "time", "path")):
        spec = road(tmp_path)
        if field == "pose":
            spec["frames"][0]["rig_to_world"][0][0] = -1
        if field == "time":
            spec["frames"][2]["time"] = 0
        if field == "path":
            spec["frames"][0]["images"]["left"] = "../outside.png"
        with pytest.raises(ValueError):
            prepare_drive(tmp_path, spec, tmp_path/str(i))
        assert not (tmp_path/str(i)).exists()


def test_rectified_projections_and_poses(tmp_path):
    for i in (2, 3):
        root = tmp_path/f"image_{i}"
        root.mkdir()
        Image.new("RGB", (48, 32)).save(root/"000000.png")
    (tmp_path/"calib.txt").write_text(
        "P2: 40 0 23.5 2 0 40 15.5 0 0 0 1 0\nP3: 40 0 23.5 -18 0 40 15.5 0 0 0 1 0\n")
    (tmp_path/"times.txt").write_text("0.0\n")
    poses = tmp_path/"poses.txt"
    poses.write_text("0 0 1 30 0 1 0 40 -1 0 0 20\n")
    spec = kitti_sequence(tmp_path, poses)
    scene = tmp_path/"scene"
    prepare_drive(tmp_path, spec, scene)
    frames, _ = read_scene(scene)
    np.testing.assert_allclose(frames[1].camera.center, [0, 0, -.45], atol=1e-8)
    assert frames[0].camera.cx == 24 and frames[0].camera.cy == 16
    # Identical camera centers cannot constrain a depth.
    frames[0].camera = frames[1].camera
    with pytest.raises(ValueError, match="parallax"):
        DrivePairs(frames, json.loads((scene/"drive.json").read_text())).select(0, 1)
