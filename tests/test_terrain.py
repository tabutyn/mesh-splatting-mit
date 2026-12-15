import json
import struct

import numpy as np
import pytest

from meshsplat.terrain import Grid, main, triangulate


def _cloud(path):
    names = ("x", "y", "z", "opacity", "f_dc_0", "f_dc_1", "f_dc_2")
    points = []
    for i in range(17):
        for j in range(9):
            for h in [1 + i * 0.04, 1 + i * 0.04, 90]:
                points.append([i, h, -j, 5, -1, 0, 1])
            points.append([i, 60, -j, -40, 0, 0, 0])
    with path.open("wb") as stream:
        header = ("ply\nformat binary_little_endian 1.0\n"
                  f"element vertex {len(points)}\n"
                  + "".join(f"property float {p}\n" for p in names) + "end_header\n")
        stream.write(header.encode("ascii"))
        np.asarray(points, dtype="<f4").tofile(stream)


def test_grid_and_cut_identity(tmp_path):
    path = tmp_path / "data.ply"
    _cloud(path)
    out = tmp_path / "output"
    args = [str(path), "--out", str(out), "--bounds", "0", "0", "16", "8",
            "--spacing", "1", "--cuts", "8", "--levels", "3", "--scale", "2",
            "--translation", "-2", "0", "0"]
    main(args)
    manifest = json.loads((out / "manifest.json").read_text())
    assert len(manifest["meshes"]) == 9
    assert manifest["sources"][0]["accepted"] == 3 * 17 * 9
    for level in range(3):
        def arrays(folder):
            with np.load(out / folder / f"lod-{level}.npz") as data:
                return data["vertices"], data["faces"], data["colors"]

        v, f, c = arrays("combined")
        assert len(f) == 16 * 8 * 2 // (4**level)
        assert v[:, 1].max() < 1  # robust fusion suppresses the high-altitude outliers
        a, b, d = v[f].transpose(1, 0, 2)
        assert (np.cross(b-a, d-a)[:, 1] > 0).all()
        np.testing.assert_allclose(c[:, 1], 0.5, atol=1e-6)
        l, lf, lc = arrays("slice-01")
        r, rf, rc = arrays("slice-02")
        np.testing.assert_array_equal(l[l[:, 0] == 5], r[r[:, 0] == 5])
        np.testing.assert_array_equal(lc[l[:, 0] == 5], rc[r[:, 0] == 5])
        assert len(lf) + len(rf) == len(f)
        blob = (out / "combined" / f"lod-{level}.glb").read_bytes()
        magic, version, length, n, tag = struct.unpack_from("<4s4I", blob)
        assert (magic, version, length, tag) == (b"glTF", 2, len(blob), 0x4E4F534A)
        doc = json.loads(blob[20:20 + n])
        assert doc["accessors"][2]["count"] == f.size
        assert doc["buffers"][0]["byteLength"] == len(blob) - n - 28
        points = np.frombuffer(blob, "<f4", offset=n + 28, count=v.size).reshape(-1, 3)
        np.testing.assert_allclose(points, v * 2 + [-2, 0, 0])
    with pytest.raises(SystemExit):
        main(args)  # refuse to replace an existing mesh set


def test_rotated_grid_and_boundary_triangles():
    grid = Grid((2, -3), (-0.5, 0.8), (0, 0, 1, 1), 1)
    fields = np.ones((2, 2, 4))
    for missing in range(4):
        mask = np.ones((2, 2), bool)
        mask.flat[missing] = False
        v, f, _ = triangulate(grid, fields, mask)
        assert len(f) == 1
        a, b, c = v[f[0]]
        assert np.cross(b - a, c - a)[1] > 0
        rows, cols = grid.indices(v[:, 0], v[:, 2])
        np.testing.assert_array_equal((rows, cols), np.nonzero(mask))


def test_bad_inputs(tmp_path):
    path = tmp_path / "broken.ply"
    _cloud(path)
    path.write_bytes(path.read_bytes()[:-42])
    with pytest.raises(SystemExit):
        main([str(path), "--out", str(tmp_path / "out"), "--bounds", "0", "0", "16", "8",
              "--spacing", "1"])
    with pytest.raises(ValueError):
        Grid((0, 0), (0, 0), (0, 0, 1, 1), 1)
