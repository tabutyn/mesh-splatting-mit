from io import BytesIO
import hashlib
import json
import struct

import numpy as np
from PIL import Image
import pytest

from meshsplat import Camera, Mesh, View
from meshsplat.bake import _chart_indices, _lattice, bake, mesh_fingerprint, run
from meshsplat.bake_export import pages


def _square():
    # A wall with zero extent along Z, facing the camera at the origin.
    mesh = Mesh([[-1, -1, 2], [1, -1, 2], [-1, 1, 2], [1, 1, 2]],
                [[0, 2, 1], [2, 3, 1]])
    camera = Camera(64, 64, 32, 32, 32, 32, np.eye(3), [0, 0, 0])
    return mesh, camera


def _image(color):
    return np.full((64, 64, 3), color, dtype=np.float32)


def test_source_geometry_digest_is_canonical_and_order_sensitive():
    mesh, _ = _square()
    v, f = mesh.vertices, mesh.faces
    expected = hashlib.sha256(b"meshsplat-source-mesh-v1\0" + struct.pack("<QQ", 4, 2)
                              + v.astype("<f8").tobytes() + f.astype("<u8").tobytes()).hexdigest()
    assert mesh_fingerprint(v, f) == expected
    assert mesh_fingerprint(np.asfortranarray(v.astype(">f4")), f.astype(">i4")) == expected
    assert mesh_fingerprint(v, f[::-1]) != expected
    assert mesh_fingerprint(v, f[:, ::-1]) != expected
    assert mesh_fingerprint(v + 1e-6, f) != expected
    with pytest.raises(ValueError, match="integer"):
        mesh_fingerprint(v, f.astype(float))
    with pytest.raises(ValueError, match="outside"):
        mesh_fingerprint(v, f - 1)
    with pytest.raises(ValueError, match="finite"):
        mesh_fingerprint(v * np.nan, f)


def test_web_export_checks_source_order_and_accepts_legacy_metadata(tmp_path, monkeypatch, capsys):
    from meshsplat.webmesh import main

    mesh, _ = _square()
    source, meta = tmp_path/"source.npz", tmp_path/"bake.json"
    destination = tmp_path/"asset.mvm"
    info = dict(vertices=4, triangles=2, scale=2., offset=[3., 1., 2.], pages=[[12, 6]],
                resolution=4, sourceMeshSha256=mesh_fingerprint(mesh.vertices, mesh.faces))
    Image.new("RGB", (12, 6), "red").save(tmp_path/"albedo.png")
    meta.write_text(json.dumps(info))
    monkeypatch.setattr("sys.argv", ["meshsplat-webmesh", str(source), str(tmp_path),
                                    "--out", str(destination)])
    np.savez(source, vertices=mesh.vertices, faces=mesh.faces[::-1])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and "face order" in capsys.readouterr().err
    assert not destination.exists()
    np.savez(source, vertices=mesh.vertices.astype("f"), faces=mesh.faces.astype("i4"))
    main()
    encoded = destination.read_bytes()
    destination.unlink()
    del info["sourceMeshSha256"]
    meta.write_text(json.dumps(info))
    main()
    assert destination.read_bytes() == encoded


def test_masked_wall_retains_prior_outside_observations():
    mesh, cam = _square()
    mask = np.indices((64, 64))[1] < 32
    view = View("camera", cam, _image([1, 0, 0]), mask)
    prior = np.full((4, 3), [0, 0, 1])
    surface, cover, stats = bake(mesh, prior, [view], resolution=8)
    assert stats["photo_coverage"] == 0.5
    assert stats["contributing_cameras"] == 1 and stats["multiview_coverage"] == 0
    assert stats["unique_samples"] == 64
    assert stats["surface_texels"] == 72
    assert cover[0].getpixel((1, 1)) == 255 and cover[0].getpixel((1, 8)) == 80
    assert surface.textures[0].getpixel((1, 1)) == (255, 0, 0)
    assert surface.textures[0].getpixel((1, 8)) == (0, 0, 255)
    view.mask[:] = False
    with pytest.raises(ValueError, match="No valid"):
        bake(mesh, prior, [view])


def test_bake_coverage_counts_frames_even_at_a_shared_optical_center():
    mesh, camera = _square()
    views = [View(name, camera, _image([.3, .4, .5])) for name in ("first", "repeat")]
    _, _, stats = bake(mesh, np.zeros_like(mesh.vertices), views)
    assert stats["contributing_cameras"] == 2
    assert stats["photo_coverage"] == stats["multiview_coverage"] == 1.


@pytest.mark.parametrize("resolution", [2, 3, 4, 7])
def test_lattice_shared_edges_and_interpolation(resolution):
    mesh, _ = _square()
    samples, _, edge_ids, n_edges = _lattice(mesh, np.zeros_like(mesh.vertices), resolution)
    assert len(samples.points) == resolution**2
    seen = [set(), set()]
    for u, v, selected in _chart_indices(mesh, edge_ids, n_edges, resolution, 0, 2):
        s = resolution - 1
        expected = np.array([s - u - v, u, v]) / s
        np.testing.assert_allclose(samples.points[selected], expected @ mesh.vertices[mesh.faces], atol=1e-6)
        for k in range(2):
            seen[k].add(selected[k])
    assert len(seen[0] & seen[1]) == resolution
    assert len(seen[0] | seen[1]) == len(samples.points)


def test_visibility_rejects_back_wall_on_same_camera_rays():
    front, cam = _square()
    mesh = Mesh(np.vstack((front.vertices, front.vertices * 2)),
                np.vstack((front.faces, front.faces + 4)))
    view = View("front", cam, _image([1, 0, 0]))
    surface, _, stats = bake(mesh, np.full((8, 3), [0, 1, 0]), [view], resolution=8)
    assert stats["photo_coverage"] == 0.5
    assert surface.textures[0].getpixel((3, 3)) == (255, 0, 0)
    assert surface.textures[0].getpixel((3, 13)) == (0, 255, 0)


def test_geometry_rotates_with_camera_without_changing_texture():
    mesh, cam = _square()
    # Rotate the surface out of its initial plane and compensate the pose.
    rotation = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
    other = Mesh(mesh.vertices @ rotation.T, mesh.faces)
    camera = Camera(64, 64, 32, 32, 32, 32, rotation.T, [0, 0, 0])
    y, x = np.indices((64, 64))
    rgb = np.dstack((x / 63, y / 63, (x+y)/126))
    base = np.full((4, 3), 0.5)
    results = []
    for geom, c in ((mesh, cam), (other, camera)):
        surface, _, stats = bake(geom, base, [View("a", c, rgb), View("b", c, 1-rgb)])
        assert stats["multiview_coverage"] == 1
        results.append(np.asarray(surface.textures[0]))
    np.testing.assert_array_equal(*results)


def test_obj_and_glb_roundtrip(tmp_path):
    mesh, _ = _square()
    photos = tmp_path / "images"
    photos.mkdir()
    (tmp_path / "cameras.txt").write_text("1 PINHOLE 64 64 32 32 32 32\n")
    (tmp_path / "images.txt").write_text("1 1 0 0 0 0 0 0 1 camera.png\n\n")
    Image.new("RGB", (64, 64), (36, 77, 192)).save(photos / "camera.png")
    path = tmp_path / "mesh.npz"
    np.savez(path, vertices=mesh.vertices, faces=mesh.faces, colors=np.full((4, 3), 0.5))
    out = tmp_path / "out"
    surface = run(tmp_path, path, out, scale=2, offset=[4, 6, 8])
    blob = (out / "combined.glb").read_bytes()
    magic, version, size, n, kind = struct.unpack_from("<4sIII4s", blob)
    assert (magic, version, size, kind) == (b"glTF", 2, len(blob), b"JSON")
    doc = json.loads(blob[20:20+n])
    payload = memoryview(blob)[28+n:]
    assert len(payload) == doc["buffers"][0]["byteLength"]
    assert len(doc["meshes"][0]["primitives"]) == 1

    def data(view_id):
        view = doc["bufferViews"][view_id]
        start = view["byteOffset"]
        assert start % 4 == 0
        return payload[start:start + view["byteLength"]]

    vertex = np.frombuffer(data(0), "<f4").reshape(-1, 5)
    expected = (mesh.vertices * 2 + [4, 6, 8])[mesh.faces].reshape(-1, 3)
    np.testing.assert_allclose(vertex[:, :3], expected)
    assert (vertex[:, 3:] > 0).all() and (vertex[:, 3:] < 1).all()
    with Image.open(BytesIO(data(doc["images"][0]["bufferView"]))) as image:
        np.testing.assert_array_equal(image, surface.textures[0])
        for u, v in vertex[:, 3:]:
            assert image.getpixel((int(u*image.width), int(v*image.height))) == (36, 77, 192)
    assert "map_Kd albedo.png" in (out / "mesh.mtl").read_text()
    assert "f 1/1 3/2 2/3" in (out / "mesh.obj").read_text()
    metadata = json.loads((out / "bake.json").read_text())
    assert metadata["photo_coverage"] == 1
    assert metadata["sourceMeshSha256"] == mesh_fingerprint(mesh.vertices, mesh.faces)
    assert metadata["sourceMeshSha256"] != mesh_fingerprint(surface.mesh.vertices, surface.mesh.faces)
    with pytest.raises(ValueError, match="must be empty"):
        run(tmp_path, path, out)


def test_page_capacity_and_invalid_inputs():
    charts = list(pages(2_000_000, 4))
    assert sum(chart[1] for chart in charts) == 2_000_000
    assert len(charts) == 2 and all(max(w, h) <= 8192 for _, _, w, h in charts)
    mesh, cam = _square()
    view = View("v", cam, _image([1, 0, 0]))
    with pytest.raises(ValueError, match="samples"):
        bake(mesh, np.zeros((4, 3)), [view], resolution=1)
    with pytest.raises(ValueError, match="No valid"):
        bake(Mesh(mesh.vertices, mesh.faces[:, ::-1]), np.zeros((4, 3)), [view])
