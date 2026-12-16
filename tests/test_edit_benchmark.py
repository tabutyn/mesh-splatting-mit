"""Equal-appearance comparisons on genuine, locally generated MVD1 and MVD2."""

import gzip
import json
import struct

import numpy as np
from PIL import Image
import pytest

from meshsplat import Mesh
from meshsplat.bake_export import Surface
from meshsplat.edit_benchmark import _changed, _gzip, _replacement, benchmark
from meshsplat.edit_codec import EditBatch
from meshsplat.edit_stream import EditReader, combine, write_edits
from meshsplat.lod import Reader, encode
from meshsplat.webmesh import pack


def scene(tmp_path):
    mesh = Mesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [0, 2, 3]])
    base = tmp_path/"base.mvm"
    pack(Surface(mesh, 4, [Image.new("RGB", (12, 6))]), base)

    def observe(level, endpoints, normals, *, ids):
        return np.full(len(ids), .02/level), np.ones(len(ids), bool)

    encode(base, tmp_path/"parent", observe)
    return Reader(base, tmp_path/"parent"/"manifest.json")


def group(remove=True):
    return EditBatch(
        np.array([0] if remove else [], np.uint32),
        np.array([[0, 0, 0], [0, 65535, 0], [0, 0, 65535], [0, 21845, 21845]], np.uint32),
        np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0], [1, -1, 7]], np.int32),
        np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3]], np.uint32),
        np.array([0, 1, 0], np.uint32),
        np.array([[[0, 0], [65535, 0], [21845, 21845]],
                  [[0, 0], [0, 65535], [32768, 888]],
                  [[0, 65535], [0, 0], [21845, 21845]]], np.uint16),
        np.array([[0, 128, 255], [47, 190, 3], [0, 255, 3], [85, 10, 123]], np.uint8),
        np.array([100, 80, 243], np.uint8))


def cut():
    return EditBatch(np.array([1], np.uint32), *(v[:0] for v in list(vars(group()).values())[1:]))


def unpack(counts, columns):
    """Invert the selected gzip predictor and check the charged headers."""
    data = gzip.decompress(_gzip(counts, columns))
    mode = data[0]
    assert struct.unpack_from("<"+"I"*len(counts), data, 1) == counts
    pos = 1 + 4*len(counts)
    assert data[pos:pos+len(columns)] == bytes(a.itemsize for a in columns)
    pos += len(columns)
    restored = []
    for a in columns:
        raw = data[pos:pos+a.nbytes]
        pos += len(raw)
        if not mode or not len(a):
            value = np.frombuffer(raw, a.dtype).reshape(a.shape)
        else:
            planes = np.frombuffer(raw, "u1").reshape(-1, len(a))
            unsigned = planes.T.copy().view("<u"+str(a.itemsize))
            if mode == 2:
                scan = np.bitwise_xor if a.dtype.kind == "f" else np.add
                unsigned = scan.accumulate(unsigned, axis=0, dtype=unsigned.dtype)
            value = unsigned.view(a.dtype).reshape(a.shape)
        np.testing.assert_array_equal(a, value)
        restored.append(value)
    assert pos == len(data)
    return restored


@pytest.mark.parametrize("method,progressive", [("auto", True), ("gzip", False), ("rans", True)])
def test_report_and_exact_appearance(tmp_path, method, progressive):
    parent = scene(tmp_path)
    # Shared fixed vertices, duplicate measured vertices, a conflicting color
    # at one shared corner, a material seam and a separate removal.
    second = group(False)
    second.colors[0, 0] = 222
    groups = [group(), second, cut()]
    directory = tmp_path/"edits"
    meta = write_edits(parent, directory, [(0, groups)], method=method, progressive=progressive)
    reader = EditReader(parent, directory/"manifest.json", meta)
    report = benchmark(reader)
    json.dumps(report, allow_nan=False)
    assert report["tiles"] == 1 and report["batches"] == 2
    assert report["added"] == 6 and report["vertices"] == 8 and report["removed"] == 2
    assert report["indexBytes"] == meta["bytes"]
    assert report["payloadBytes"] == sum(p.stat().st_size for p in directory.glob("*.bin"))
    assert report["packageBytes"] == sum(p.stat().st_size for p in directory.iterdir())
    assert report["fineBytes"] == (6 if progressive else 0)
    assert report["geometryBytes"] == report[method+"Bytes"]
    assert report["autoBytes"] <= min(report["gzipBytes"], report["ransBytes"])
    assert report["parentGeometryBytes"] == sum(r["bytes"] for r in parent.tiles[0]["levels"])
    assert report["parentPlusPayloadBytes"] == report["parentGeometryBytes"]+report["payloadBytes"]
    assert sum(report["actualMethods"].values()) == sum(report["autoMethods"].values()) == 2

    joined = combine(groups)
    changed = _changed(joined, 4 if progressive else 1)
    assert report["changedGzipBytes"] == len(_gzip(*changed))
    removal, src, bc, xyz, faces, material, uv, rgb, confidence = unpack(*changed)
    assert len(src) == 5  # three vertices shared between the two edits
    np.testing.assert_array_equal(removal, joined.remove)
    np.testing.assert_array_equal(np.column_stack((src, bc))[faces], joined.anchors[joined.faces])
    np.testing.assert_array_equal(xyz[faces], joined.delta[joined.faces])
    np.testing.assert_array_equal(rgb[faces], joined.colors[joined.faces])
    np.testing.assert_array_equal(material, joined.sources)
    np.testing.assert_array_equal(uv, joined.uv)
    np.testing.assert_array_equal(confidence, joined.confidence)

    final = reader.decode(0)
    full = _replacement(final, joined)
    assert report["replacementGzipBytes"] == len(_gzip(*full))
    xyz, faces, charts, ids, mapping, coarse, low, high, rgb, confidence = unpack(*full)
    np.testing.assert_array_equal(xyz[faces], final.vertices[final.faces].astype(np.float32))
    np.testing.assert_array_equal(charts[mapping], final.parents)
    np.testing.assert_array_equal(ids[mapping], final.face_ids[final.parents])
    np.testing.assert_array_equal(rgb[faces[len(coarse):]-int(len(xyz)-len(rgb))],
                                  joined.colors[joined.faces])
    np.testing.assert_array_equal(confidence, joined.confidence)
    base = np.stack((coarse & 7, coarse >> 3), axis=-1)/4
    tail = ((high[:, None] >> np.arange(0, 8, 2)) & 3).ravel()[:low.size]
    fine = (low + (tail.reshape(low.shape) << 16))/(4*65535)
    np.testing.assert_allclose(np.concatenate((base, fine)), final.uv, atol=1e-14, rtol=0.)


@pytest.mark.parametrize("mode", ["empty", "removal", "insertion"])
def test_optional_ranges(tmp_path, mode):
    parent = scene(tmp_path)
    directory = tmp_path/"edits"
    groups = {"empty": [], "removal": [cut()], "insertion": [group(False)]}[mode]
    write_edits(parent, directory, [(0, groups)])
    reader = EditReader(parent, directory/"manifest.json")
    result = benchmark(reader)
    if not groups:
        assert result["payloadBytes"] == result["changedGzipBytes"] == 0
        assert result["payloadFractionOfReplacement"] is None
    else:
        assert result["payloadFractionOfReplacement"] > 0
        assert result["payloadFractionOfChanged"] > 0
        file = next(directory.glob("*.bin"))
        data = file.read_bytes()
        file.write_bytes(data[:-1]+bytes([data[-1]^1]))
        with pytest.raises(ValueError, match="digest"):
            benchmark(reader)
