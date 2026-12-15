from io import BytesIO
import json
import struct

import numpy as np
from PIL import Image
import pytest

from meshsplat import Camera, Mesh, View
from meshsplat.bake import bake, run, run_tiles
from meshsplat.bake_export import save_glb


def _plane():
    vertices = [[-1, 0, -1], [1, 0, -1], [-1, 0, 1], [1, 0, 1]]
    mesh = Mesh(vertices, [[0, 2, 1], [2, 3, 1]])
    camera = Camera(64, 64, 32, 32, 32, 32, [[1, 0, 0], [0, 0, 1], [0, -1, 0]], [0, 0, 2])
    return mesh, camera


def _image(color):
    return np.full((64, 64, 3), color, dtype=np.float32)


def test_validity_mask_and_fallback():
    mesh, camera = _plane()
    base = np.full((4, 3), [0, 0, 1])
    mask = np.indices((64, 64))[1] < 32
    view = View("one", camera, _image([1, 0, 0]), mask)
    surface, cover, stats = bake(mesh, base, [view], side=80)
    assert 0.46 < stats["photo_coverage"] < 0.5
    assert stats["contributing_cameras"] == 1 and stats["multiview_coverage"] == 0
    assert cover[40, 12] == 255 and cover[40, 65] == 80 and cover[0, 0] == 0
    assert surface.texture.getpixel((12, 40)) == (255, 0, 0)
    assert surface.texture.getpixel((65, 40)) == (0, 0, 255)
    view.mask[:] = False
    with pytest.raises(ValueError, match="No valid"):
        bake(mesh, base, [view], side=80)


def test_two_cameras_and_chart_rotation():
    mesh, camera = _plane()
    a = View("r", camera, _image([1, 0, 0]))
    b = View("b", camera, _image([0, 0, 1]))
    surface, _, stats = bake(mesh, np.full((4, 3), 0.5), [a, b], axis=(1, 0), side=48)
    assert stats["multiview_coverage"] == 1.0
    np.testing.assert_allclose(surface.texture.getpixel((23, 23)), [128, 0, 128], atol=1)
    assert surface.uv[0, 1] < surface.uv[1, 1]
    assert surface.uv[2, 0] < surface.uv[0, 0]


def test_camera_depth_rejects_occluded_patch():
    patch, _ = _plane()
    # Two disjoint XZ patches line up along the same camera rays. Only the
    # nearer one should receive the photograph's red color.
    front = patch.vertices * 0.3 + [0, 1, -1]
    back = patch.vertices * 0.5
    mesh = Mesh(np.vstack((front, back)), np.vstack((patch.faces, patch.faces + 4)))
    k = np.sqrt(0.5)
    camera = Camera(64, 64, 52, 52, 32, 32, [[1, 0, 0], [0, k, k], [0, -k, k]], [0, 0, 4 * k])
    view = View("one", camera, _image([1, 0, 0]))
    surface, _, _ = bake(mesh, np.full((8, 3), [0, 1, 0]), [view], side=128)
    atlas = np.asarray(surface.texture)
    for start, expected in ((0, [255, 0, 0]), (4, [0, 255, 0])):
        center = surface.uv[start:start + 4].mean(axis=0)
        x, y = (center * surface.texture.size).astype(int)
        np.testing.assert_array_equal(atlas[y, x], expected)


def test_glb_embeds_both_images_and_chart_indices(tmp_path):
    mesh, cam = _plane()
    surfaces = []
    for rgb in ([0, 1, 0], [0.25, 0.5, 0.75]):
        surface = bake(mesh, np.zeros((4, 3)), [View("photo", cam, _image(rgb))], side=48)[0]
        surfaces.append(surface)
    path = tmp_path / "combined.glb"
    save_glb(surfaces, path)
    blob = path.read_bytes()
    magic, version, size, n, kind = struct.unpack_from("<4sIII4s", blob)
    assert (magic, version, size, kind) == (b"glTF", 2, len(blob), b"JSON")
    doc = json.loads(blob[20:20 + n])
    assert doc["scenes"][0]["nodes"] == [0, 1]
    payload = blob[28 + n:]
    assert len(payload) == doc["buffers"][0]["byteLength"]

    def data(view_id):
        view = doc["bufferViews"][view_id]
        start = view["byteOffset"]
        assert start % 4 == 0
        return payload[start:start + view["byteLength"]]

    for i, terrain in enumerate(surfaces):
        primitive = doc["meshes"][i]["primitives"][0]
        material = doc["materials"][primitive["material"]]
        index = material["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        png = doc["images"][doc["textures"][index]["source"]]
        with Image.open(BytesIO(data(png["bufferView"]))) as image:
            np.testing.assert_array_equal(image, terrain.texture)
        for key, source in (("POSITION", mesh.vertices), ("TEXCOORD_0", terrain.uv)):
            attr = doc["accessors"][primitive["attributes"][key]]
            buf = np.frombuffer(data(attr["bufferView"]), "<f4")
            np.testing.assert_allclose(buf.reshape(source.shape), source)
        faces = np.frombuffer(data(doc["accessors"][primitive["indices"]]["bufferView"]), "<u4")
        np.testing.assert_array_equal(faces, mesh.faces.ravel())


def test_bake_calibrated_scene_and_world_transform(tmp_path):
    mesh, _ = _plane()
    sparse = tmp_path / "sparse"
    sparse.mkdir()
    (sparse / "cameras.txt").write_text("1 PINHOLE 64 64 32 32 32 32\n")
    (sparse / "images.txt").write_text("1 1 -1 0 0 0 0 2 1 camera.png\n\n")
    photos = tmp_path / "images"
    photos.mkdir()
    Image.new("RGB", (64, 64), (36, 77, 192)).save(photos / "camera.png")
    path = tmp_path / "mesh.npz"
    np.savez(path, vertices=mesh.vertices, faces=mesh.faces, colors=np.full((4, 3), 0.5))
    out = tmp_path / "out"
    surface = run(tmp_path, path, out, side=64, scale=2, offset=[4, 6, 8])
    np.testing.assert_allclose(surface.mesh.vertices, 2 * mesh.vertices + [4, 6, 8])
    assert surface.texture.getpixel((28, 32)) == (36, 77, 192)
    assert json.loads((out / "bake.json").read_text())["photo_coverage"] == 1
    assert "map_Kd albedo.png" in (out / "terrain.mtl").read_text()
    assert "f 1/1 3/3 2/2" in (out / "terrain.obj").read_text()
    with pytest.raises(ValueError, match="must be empty"):
        run(tmp_path, path, out, side=64)


def test_grouped_terrain_and_projection_transform(tmp_path):
    scene = tmp_path / "scene"
    (scene / "images").mkdir(parents=True)
    (scene / "cameras.txt").write_text("1 SIMPLE_PINHOLE 64 64 32 32 32\n")
    (scene / "images.txt").write_text(
        "1 1 -1 0 0 0 0 2 1 a.png\n\n2 1 -1 0 0 0 0 2 1 b.png\n\n")
    for f, color in (("a.png", "red"), ("b.png", "blue")):
        Image.new("RGB", (64, 64), color).save(scene / "images" / f)
    mesh, _ = _plane()
    geometry = tmp_path / "geometry"
    groups = {"slice-01": ["a.png"], "slice-02": ["b.png"]}
    for name in groups:
        (geometry / name).mkdir(parents=True)
        np.savez(geometry / name / "lod-0.npz", vertices=mesh.vertices, faces=mesh.faces,
                 colors=np.full((4, 3), 0.5))
    grid = dict(levels=1, cut_rows=[0, 1, 2], axis=[0, 1], scale=10, translation=[1, 2, 3])
    (geometry / "manifest.json").write_text(json.dumps(dict(grid=grid)))
    out = tmp_path / "tiles"
    with pytest.raises(ValueError, match="Camera groups"):
        run_tiles(scene, geometry, out, side=48, groups={})
    run_tiles(scene, geometry, out, side=48, groups=groups)
    assert (out / "combined.glb").is_file()
    for name, expected in (("slice-01", (255, 0, 0)), ("slice-02", (0, 0, 255))):
        with Image.open(out / name / "albedo.png") as photo:
            assert photo.getpixel((23, 24)) == expected
        assert (out / name / "terrain.obj").read_text().splitlines()[1] == "v -9 2 -7"


def test_no_hit_for_reversed_view_and_invalid_backend():
    mesh, camera = _plane()
    image = _image([1, 1, 1])
    camera.translation[2] = -2
    with pytest.raises(ValueError, match="No valid"):
        bake(mesh, np.zeros((4, 3)), [View("v", camera, image)], side=64)
    with pytest.raises(ValueError, match="backend"):
        bake(mesh, np.zeros((4, 3)), [], side=64, backend="missing")
