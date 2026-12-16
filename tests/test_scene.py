import json
import struct

import numpy as np
from PIL import Image
import pytest

from meshsplat import Model
from meshsplat.cli import main
from meshsplat.colmap import read_scene, read_view, seed_mesh


def _fixture(root, tracked):
    sparse = root / "sparse" / "0"
    sparse.mkdir(parents=True)
    (sparse / "cameras.txt").write_text("7 SIMPLE_PINHOLE 40 32 32 20 16\n")
    obs = "1 2 17 3 4 35 5 6 89 7 8 -1" if tracked else ""
    (sparse / "images.txt").write_text(
        "# Cameras\n42 1 0 0 0 0 0 2 7 set/a b.png\n" + obs + "\n"
        "50 1 0 0 0 0.1 0 2 7 set/c.png\n" + obs + "\n")
    (sparse / "points3D.txt").write_text(
        "17 -0.6 -0.5 0 0 0 0 0\n35 0.6 -0.5 0 0 0 0 0\n89 0 0.5 0 0 0 0 0\n")
    for folder in ("images", "masks"):
        (root / folder / "set").mkdir(parents=True)
        for name in ("a b.png", "c.png"):
            Image.new("RGB", (40, 32), (180, 120, 90)).save(root / folder / "set" / name)


@pytest.mark.parametrize("tracked", [False, True])
def test_sparse_input_and_holdout(tmp_path, tracked):
    _fixture(tmp_path, tracked)
    frames, points = read_scene(tmp_path)
    assert frames[0].name == "set/a b.png"
    assert frames[0].points == ([17, 35, 89] if tracked else [])
    views = [read_view(tmp_path, f, 20) for f in frames]
    assert views[0].mask.all() and views[0].camera.fy == 16
    assert seed_mesh(views, frames, points).faces.shape == (1, 3)
    out = tmp_path / "out"
    main(["inspect", str(tmp_path)])
    main(["fit", str(tmp_path), "--out", str(out), "--holdout", "2", "--steps", "1"])
    results = json.loads((out / "metrics.json").read_text())
    assert results["training_views"] == 1
    assert results["held_out"][0]["image"] == "set/c.png"
    assert len(Model.load(out / "model.npz").mesh.faces) == 1
    main(["render", str(out / "model.npz"), str(tmp_path), "--image", "set/c.png",
          "--out", str(out / "repeat.png")])
    assert (out / "repeat.png").read_bytes() == (out / "test-000.png").read_bytes()
    main(["export", str(out / "model.npz"), "--out", str(out / "baked.obj")])
    assert (out / "baked.obj").is_file()


def test_binary_colmap(tmp_path):
    (tmp_path / "cameras.bin").write_bytes(struct.pack("<QiiQQ4d", 1, 5, 1, 32, 24, 27, 28, 16, 12))
    (tmp_path / "images.bin").write_bytes(
        struct.pack("<Qi7di", 1, 72, 1, 0, 0, 0, 0, 0, 3, 5) + b"folder/i.png\0" +
        struct.pack("<Qddqddq", 2, 2, 4, 48, 5, 7, -1))
    (tmp_path / "points3D.bin").write_bytes(
        struct.pack("<QQ3d3BdQii", 1, 48, 0.5, 1, 4, 0, 255, 0, 0.3, 1, 72, 0))
    frames, points = read_scene(tmp_path)
    np.testing.assert_array_equal(frames[0].camera.center, [0, 0, -3])
    assert frames[0].camera.fx == 27 and frames[0].camera.fy == 28
    assert frames[0].points == [48] and points[48] == (0.5, 1, 4)
    assert read_scene(tmp_path, with_points=False)[0][0].points == []


def test_reject_distortion_and_escaped_image(tmp_path):
    _fixture(tmp_path, True)
    frames, _ = read_scene(tmp_path)
    frames[0].name = "../file.png"
    with pytest.raises(ValueError, match="outside"):
        read_view(tmp_path, frames[0], 32)
    (tmp_path / "sparse/0/cameras.txt").write_text("7 SIMPLE_RADIAL 40 32 32 20 16 0.05")
    with pytest.raises(ValueError, match="Undistort"):
        read_scene(tmp_path)


def test_fit_from_colored_mesh(tmp_path):
    _fixture(tmp_path, False)
    seed = tmp_path / "tile.npz"
    np.savez(seed, vertices=[[-0.6, -0.5, 0], [0.6, -0.5, 0], [0, 0.5, 0]],
             faces=[[0, 1, 2]], colors=np.full((3, 3), 0.5))
    main(["fit", str(tmp_path), "--mesh", str(seed), "--steps", "0", "--out", str(tmp_path / "out")])
    with np.load(seed) as data:
        fitted = Model.load(tmp_path / "out" / "model.npz")
        np.testing.assert_array_equal(fitted.mesh.vertices, data["vertices"])


@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("simple", [False, True])
def test_rectify_radial_image_and_mask(tmp_path, binary, simple):
    _fixture(tmp_path, True)
    sparse = tmp_path / "sparse" / "0"
    params = [32, 20, 16, .3] if simple else [32, 20, 16, .3, .1]
    if binary:
        (sparse / "cameras.bin").write_bytes(struct.pack(
            f"<QiiQQ{len(params)}d", 1, 7, 2 if simple else 3, 40, 32, *params))
        (sparse / "images.bin").write_bytes(
            struct.pack("<Qi7di", 1, 1, 1, 0, 0, 0, 0, 0, 2, 7) + b"set/a b.png\0" +
            struct.pack("<Q", 0))
    else:
        name = "SIMPLE_RADIAL" if simple else "RADIAL"
        (sparse / "cameras.txt").write_text(f"7 {name} 40 32 " + " ".join(map(str, params)))
    y, x = np.indices((32, 40))
    rgb = np.stack((x, y, x + y), axis=-1).astype(np.uint8)
    Image.fromarray(rgb).save(tmp_path / "images/set/a b.png")
    Image.fromarray((x < 31).astype(np.uint8) * 255).save(tmp_path / "masks/set/a b.png")
    with pytest.raises(ValueError, match="Undistort"):
        read_scene(tmp_path)
    frames, _ = read_scene(tmp_path, rectify=True)
    view = read_view(tmp_path, frames[0], 40)
    r2 = (10.5**2 + 4.5**2) / 32**2
    scale = 1 + .3*r2 + (0 if simple else .1*r2**2)
    expected = [19.5 + 10.5 * scale, 15.5 + 4.5 * scale]
    np.testing.assert_allclose(view.image[20, 30, :2] * 255, expected, atol=1e-5)
    assert not view.mask[0, 0] and view.mask[16, 20] and not view.mask[16, 35]
    unmasked = read_view(tmp_path, frames[0], 40, use_masks=False)
    assert not unmasked.mask[0, 0] and unmasked.mask[16, 35]
    reduced = read_view(tmp_path, frames[0], 20)
    assert reduced.mask.shape == (16, 20) and reduced.camera.fx == 16


def test_rectification_rejects_rays_beyond_radial_fold(tmp_path):
    _fixture(tmp_path, True)
    # The forward map turns back, then has positive derivative again at the image corner.
    (tmp_path / "sparse/0/cameras.txt").write_text("7 RADIAL 40 32 32 20 16 -3 3")
    frames, _ = read_scene(tmp_path, rectify=True)
    view = read_view(tmp_path, frames[0], 40)
    assert not view.mask[0, 0] and view.mask[16, 20]


def test_cli_radial_fit_pack_and_render(tmp_path):
    _fixture(tmp_path, True)
    (tmp_path / "sparse/0/cameras.txt").write_text("7 SIMPLE_RADIAL 40 32 32 20 16 0.05")
    out = tmp_path / "out"
    selected = ["--holdout", "2", "--rectify"]
    main(["fit", str(tmp_path), *selected, "--steps", "0", "--out", str(out)])
    main(["pack", str(out / "model.npz"), "--scene", str(tmp_path), *selected,
          "--out", str(out / "model.msp")])
    main(["render", str(out / "model.msp"), str(tmp_path), "--rectify", "--image",
          "set/c.png", "--out", str(out / "preview.png")])
    assert (out / "preview.png").is_file()
