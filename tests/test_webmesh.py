from io import BytesIO
import gzip
import hashlib
import json
import struct

import numpy as np
from PIL import Image
import pytest

from meshsplat import Mesh
from meshsplat.bake_export import Surface
from meshsplat.lod import read_base
from meshsplat.predict import BLOCK, decode_geometry, encode_block
from meshsplat.webmesh import pack, predict_file, stream_index


def test_webmesh_round_trip_odd_vertices_and_repacked_pages(tmp_path):
    mesh = Mesh([[-2, 1, 0], [3, 0, 0], [1, 2, 0], [0, 3, 0], [5, 5, 0]],
                [[0, 1, 2], [0, 2, 3], [3, 2, 4]])
    atlas = Image.new("RGB", (12, 12))
    for color, box in zip(["red", "lime", "blue"], [(0, 0, 6, 6), (6, 0, 12, 6), (0, 6, 6, 12)]):
        atlas.paste(color, box)
    path = tmp_path / "test.mvm"
    surf = Surface(mesh, 4, [atlas])
    info = pack(surf, path, limit=6)
    assert info["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    transfer = info["stream"]
    assert transfer == stream_index(path)
    assert transfer["format"] == "MVS1" and transfer["sha256"] == info["sha256"]
    assert len(transfer["segments"]) == 5
    with path.open("rb") as f:
        for part in transfer["segments"]:
            assert hashlib.sha256(f.read(part["bytes"])).hexdigest() == part["sha256"]
        assert not f.read(1)
    with path.open("rb") as f:
        magic, length = struct.unpack("<4sI", f.read(8))
        assert magic == b"MVM1"
        head = json.loads(f.read(length))
        data = gzip.decompress(f.read(head["geometryBytes"]))
        xyz = np.frombuffer(data, "<u2", 15).reshape(5, 3)
        decoded = xyz * np.array(head["extent"]) / 65535 + head["min"]
        np.testing.assert_allclose(decoded, mesh.vertices, atol=0.00005)
        np.testing.assert_array_equal(np.frombuffer(data, "<u4", offset=30), mesh.faces.ravel())
        assert len(head["pages"]) == 3
        for channel, page in enumerate(head["pages"]):
            im = Image.open(BytesIO(f.read(page["bytes"])))
            assert im.size == (6, 6)
            assert im.getpixel((2, 2))[channel] > 245
        assert not f.read(1)
    with pytest.raises(FileExistsError):
        pack(surf, path)
    with pytest.raises(ValueError, match="four samples"):
        pack(Surface(mesh, 8, [atlas]), path)


@pytest.mark.parametrize("sizes", [[0, 5], [3, 1], [4, 2], [True, 4], [1.25, 3.75]])
def test_transfer_index_requires_exact_integer_sizes(tmp_path, sizes):
    path = tmp_path/"damaged.mvm"
    raw = json.dumps({"geometryBytes": sizes[0], "pages": [{"bytes": sizes[1]}]}).encode()
    path.write_bytes(struct.pack("<4sI", b"MVM1", len(raw))+raw+b"12345")
    with pytest.raises(ValueError, match="segments"):
        stream_index(path)


@pytest.mark.parametrize("n", [1, 2, 19, BLOCK, BLOCK+1, 2*BLOCK+3])
def test_prediction_roundtrip_across_reset_and_wraparound(n):
    rng = np.random.default_rng(234)
    positions = rng.integers(0, 65536, size=(n, 3), dtype="<u2")
    positions[0] = [65535, 32768, 1]
    faces = rng.integers(0, n, size=(n+2, 3), dtype="<u4")
    faces[:3] = [[n-1, 0, n-1], [0, 0, 0], [0, n-1, 0]]
    payload = b"".join(encode_block(a[j:j+BLOCK])
                       for a in (positions, faces) for j in range(0, len(a), BLOCK))
    assert len(payload) == 6*n+12*(n+2)
    q, f = decode_geometry(payload, n, n+2)
    np.testing.assert_array_equal(q, positions)
    np.testing.assert_array_equal(f, faces)
    with pytest.raises(ValueError, match="size"):
        decode_geometry(payload[:-1], n, n+2)


def test_reversible_base_coding_matches_legacy_pages_and_positions(tmp_path):
    mesh = Mesh([[0, 0, 0], [3, 2, 0], [-1, 1, 0]], [[2, 1, 0]])
    surf = Surface(mesh, 4, [Image.new("RGB", (6, 6), "red")])
    a, b, c = [tmp_path/name for name in ("raw.mvm", "pred.mvm", "copy.mvm")]
    legacy = pack(surf, a)
    direct = pack(surf, b, predict=True)
    copied = predict_file(a, c)
    assert b.read_bytes() == c.read_bytes()
    assert copied["stream"] == direct["stream"]
    assert legacy["stream"]["segments"][2:] == direct["stream"]["segments"][2:]
    assert direct["geometryCoding"] == "predict-v1" and b.read_bytes()[:4] == b"MVM2"
    orig, decoded = read_base(a), read_base(b)
    np.testing.assert_array_equal(orig.vertices, decoded.vertices)
    np.testing.assert_array_equal(orig.faces, decoded.faces)
    with pytest.raises(FileExistsError):
        predict_file(a, c)
    # No silent reinterpretation by version.
    b.write_bytes(b"MVM1"+b.read_bytes()[4:])
    for read in read_base, stream_index:
        with pytest.raises(ValueError, match="coding"):
            read(b)


def test_export_detects_damaged_geometry_without_mutating_charts(tmp_path):
    vertices = [[0, 0, 0], [.001, 0, 0], [0, 1, 0], [3000, 0, 1]]
    surf = Surface(Mesh(vertices, [[0, 1, 2]]), 4, [Image.new("RGB", (6, 6))])
    info = pack(surf, tmp_path/"test.mvm", predict=True)
    assert info["collapsedFaces"] == 1 and info["flippedFaces"] == 0
    dest = tmp_path/"strict.mvm"
    with pytest.raises(ValueError, match="Quantization"):
        pack(surf, dest, strict=True)
    surf.mesh.faces[0] = [0, 0, 2]
    with pytest.raises(ValueError, match="Repeated"):
        pack(surf, dest)
    surf.mesh.faces[0] = [0, 1, -1]
    with pytest.raises(ValueError, match="index outside"):
        pack(surf, dest)
    assert not dest.exists()
