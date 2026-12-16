import json

import numpy as np
import pytest
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from meshsplat.fusion import _Map, _consistent, _tangent_depth, fuse
from meshsplat.core import Camera


def test_grazing_tangent_preserves_planes_without_bridging_a_step():
    # The first two rays follow the same oblique plane in opposite directions.
    # The next two step to a second surface at either sample. The last two
    # lack a reliable interior or endpoint depth.
    center = np.full(6, 5.)
    inner = np.array([5/.9, 5/1.1, 5, 5.3, 0, 5])
    outer = np.array([5/.8, 5/1.2, 5.3, 5.3, 5/.8, 0])
    opposite = np.array([5/1.2, 5/.8, 5, 5, 5/1.2, 5])
    np.testing.assert_allclose(_tangent_depth(center, inner, outer, opposite, .03),
                               [5/.8, 5/1.2, 5, 5, 5, 5])


def _scene(root, bad_depth=False):
    """Three lateral views of a vertical plane and three views of its far side."""
    sparse, photos = root / "sparse/0", root / "images"
    sparse.mkdir(parents=True)
    photos.mkdir()
    depths = root / "depths"
    depths.mkdir()
    (sparse / "cameras.txt").write_text("7 PINHOLE 80 64 80 80 40 32\n")
    records = []
    # Looking along +Z from z=-2 and -Z from z=+2. Two disconnected
    # surfaces at z=+-0.5 cross the same XY ranges, including block seams.
    for i in range(6):
        name = f"{i}.png"
        tx = 0.075 * (i % 3 - 1)
        rotation = "1 0 0 0" if i < 3 else "0 0 1 0"
        records.append(f"{i+1} {rotation} {tx} 0 2 7 {name}\n\n")
        image = Image.new("RGB", (80, 64), (230, 15, 45) if i < 3 else (10, 60, 200))
        image.save(photos / name)
        z = np.full((64, 80), 1.5, dtype=np.float32)
        if bad_depth:
            z += i * 0.3
        conf = np.full_like(z, 0.95)
        conf[:, :4] = 0
        ns = [f"{k}.png" for k in range(6) if i != k and i // 3 == k // 3]
        np.savez(depths / f"{i:06d}.npz", name=name, neighbors=ns, depth=z, confidence=conf)
    (sparse / "images.txt").write_text("".join(records))
    return depths


def test_multiview_sidewalls_are_distinct_oriented_and_colored(tmp_path):
    depths = _scene(tmp_path)
    result = fuse(tmp_path, depths, tmp_path / "mesh", voxel_size=0.021, min_views=3)
    assert result["contributing_cameras"] == 6 and result["consistent_pixels"] > 20000
    with np.load(tmp_path / "mesh/mesh.npz") as data:
        v, f, n, c = (data[k] for k in ("vertices", "faces", "normals", "colors"))
    assert f.shape[1] == 3 and f.min() == 0 and f.max() == len(v)-1
    assert len(np.unique(f)) == len(v)
    mat = csr_matrix((np.ones(f.size, bool), (f.ravel(), np.roll(f, 1, axis=1).ravel())),
                     shape=(len(v), len(v)))
    assert connected_components(mat, directed=False, return_labels=False) == 2
    np.testing.assert_allclose(np.abs(v[:, 2]), 0.5, atol=0.0001)
    np.testing.assert_allclose(n[:, 2], np.sign(v[:, 2]), atol=0.002)
    assert (c[v[:, 2] < 0, 0] > 0.85).all() and (c[v[:, 2] > 0, 2] > 0.75).all()
    a, b, d = v[f].transpose(1, 0, 2)
    assert (np.cross(b - a, d - a)[:, 2] * a[:, 2] > 0).all()
    assert json.loads((tmp_path / "mesh/fusion.json").read_text())["faces"] == len(f)
    with pytest.raises(ValueError, match="empty output"):
        fuse(tmp_path, depths, tmp_path / "mesh", voxel_size=0.021)


def test_conflicting_depths_do_not_produce_a_surface(tmp_path):
    depths = _scene(tmp_path, bad_depth=True)
    with pytest.raises(ValueError, match="No supported"):
        fuse(tmp_path, depths, tmp_path / "out", voxel_size=0.015, min_views=2)
    assert not (tmp_path / "out/mesh.npz").exists()


def test_repeated_camera_centers_do_not_count_as_stereo():
    cam = Camera(16, 12, 15, 15, 8, 6, np.eye(3), [0, 0, 0])
    z = np.ones((12, 16), dtype=np.float32)
    first = _Map("first", cam, z, z, ())
    other = _Map("other", cam, z, z, ())
    _, y, *_ = _consistent(first, [other], 0.04, 2)
    assert not len(y)


def test_incomplete_depth_directory_is_rejected(tmp_path):
    depths = _scene(tmp_path)
    (depths / "depths.json").write_text(json.dumps({"frames": [{"name": "other.png"}]}))
    with pytest.raises(ValueError, match="Incomplete"):
        fuse(tmp_path, depths, tmp_path / "out", voxel_size=0.021)
