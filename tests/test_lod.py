import gzip
import hashlib
import json
import struct

import numpy as np
from PIL import Image
import pytest

from meshsplat import Mesh
from meshsplat.bake_export import Surface
from meshsplat.lod import (Reader, _gunzip, _pack_indices, _unpack_indices, decode_tile, encode,
                           iter_tiles, read_base, save_partition)
from meshsplat.lod_patch import Patch, Split, base_patch
from meshsplat.webmesh import pack


def _height(x, y):
    return .1 * np.sin(.9 * x) * np.cos(1.1 * y) + .06 * x - .03 * y


def _surface(path, n=8, limit=4096, face_order=None):
    y, x = np.mgrid[:n+1, :n+1]
    vertices = np.column_stack((x.ravel(), y.ravel(), _height(x, y).ravel()))
    a = (y[:-1, :-1] * (n+1) + x[:-1, :-1]).ravel()
    b, c, d = a+1, a+n+1, a+n+2
    f = np.stack((np.column_stack((a, b, d)), np.column_stack((a, d, c))), axis=1)
    faces = f.reshape(-1, 3)
    mesh = Mesh(vertices, faces if face_order is None else faces[face_order])
    surface = Surface(mesh, 4, [])
    surface.textures = [Image.new("RGB", (w, h)) for _, _, w, h in surface.charts()]
    pack(surface, path, limit=limit)
    return read_base(path)


def _signal(level, endpoints, normals, *, ids):
    assert ids.shape == endpoints.shape[:2] and level in (1, 2)
    x, y, z = endpoints.mean(axis=1).T
    offsets = (_height(x, y) - z) / normals[:, 2]
    return offsets, np.ones(len(x), bool)


def _border(patch):
    f = patch.faces
    pairs = np.column_stack((f.ravel(), f[:, [1, 2, 0]].ravel()))
    unique, count = np.unique(np.sort(pairs, axis=1), axis=0, return_counts=True)
    return {tuple(sorted((tuple(patch.vertices[i]), tuple(patch.vertices[j]))))
            for i, j in unique[count == 1]}


@pytest.mark.parametrize("mask", range(8))
def test_all_transition_patterns_preserve_winding_and_boundary(mask):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [.4, -1, 0],
                         [1, 1, 0], [-1, .3, 0]], float)
    faces = [(0, 1, 2)] + [((i+1) % 3, i, i+3) for i in range(3) if mask & (1 << i)]
    parent = Patch(vertices, np.array(faces), np.arange(len(faces)), None, None)
    split = Split(parent)
    assert len(split.ids) == mask.bit_count()
    np.testing.assert_array_equal(split.normals, np.tile([0, 0, 1], (len(split.ids), 1)))
    child = split.reconstruct(np.ones(len(split.ids)), .01)
    assert len(child.faces) == len(faces) + 2 * mask.bit_count()
    assert _border(child) == _border(parent)
    a, b, c = child.vertices[child.faces].transpose(1, 0, 2)
    assert (np.cross(b-a, c-a)[:, 2] > 0).all()


def test_material_partition_is_deterministic_and_complete(tmp_path):
    base = _surface(tmp_path / "odd.mvm", limit=42)
    assert len(base.pages) == 3 and len(base.vertices) % 2 == 1
    tiles = list(iter_tiles(base, 23))
    dest = tmp_path / "charts.npz"
    assert save_partition(base, dest, target=23) == len(tiles)
    with np.load(dest) as data:
        assert str(data["base_sha256"]) == base.sha256
        ids = data["face_ids"]
        np.testing.assert_array_equal(np.sort(ids), np.arange(len(base.faces)))
        for i, t in enumerate(tiles):
            lo, hi = data["offsets"][i:i+2]
            np.testing.assert_array_equal(t.face_ids, ids[lo:hi])
            assert len(t.face_ids) <= 23 and (np.diff(t.face_ids) > 0).all()
            assert t.face_ids[0] >= base.starts[t.page]
            assert t.face_ids[-1] < base.starts[t.page] + base.pages[t.page]["triangles"]
    with pytest.raises(ValueError, match="target"):
        list(iter_tiles(base, 0))


def test_streamed_levels_keep_mixed_seams_and_charts(tmp_path):
    base = _surface(tmp_path / "base.mvm")
    out = tmp_path / "package"
    info = encode(base, out, _signal, target=64, precision=.0002, bundle_limit=520)
    assert len(info["bundles"]) > 1 and all(b["bytes"] <= 520 for b in info["bundles"])
    reader = Reader(tmp_path / "base.mvm", out / "manifest.json")
    summary = reader.verify()
    assert [i["triangles"] for i in summary["levels"]] == [464, 1808]
    borders = []
    for t in iter_tiles(base, 64):
        root = base_patch(base, t.face_ids)
        borders.append(_border(root))
        for level in (1, 2):
            patch = decode_tile(base, out / "manifest.json", t.id, level)
            assert _border(patch) == borders[-1]
            np.testing.assert_array_equal(t.face_ids, patch.face_ids)
            assert (patch.uv >= 0).all() and (patch.uv.sum(axis=2) <= 1).all()
            a, b, c = patch.uv.transpose(1, 0, 2)
            area = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1]) - (b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
            assert np.all(area > 0)
            np.testing.assert_array_equal(np.bincount(patch.parents, weights=area), np.ones(64))
            split = Split(root)
            predicted = split.mid
            refined = patch.vertices[len(root.vertices):]
            def error(points):
                x, y, z = points.T
                return np.mean(np.abs(z - _height(x, y)))
            assert error(refined) < .1 * error(predicted)
            root = patch
    assert len(borders[0] & borders[1]) == 8
    with pytest.raises(ValueError, match="empty"):
        encode(base, out, _signal)
    assert info == encode(base, tmp_path / "repeat", _signal, target=64, precision=.0002,
                          bundle_limit=520)


def test_missing_measurements_never_fabricate_a_level(tmp_path):
    base = _surface(tmp_path / "base.mvm")
    def partial(level, endpoints, normals, *, ids):
        move, _ = _signal(level, endpoints, normals, ids=ids)
        return move, (endpoints[:, 0, 0] < 3) & (level == 1)

    out = tmp_path / "partial"
    data = encode(base, out, partial, target=64)
    assert sorted(len(t["levels"]) for t in data["tiles"]) == [0, 1]
    reader = Reader(base, out / "manifest.json")
    report = reader.verify()
    assert report["levels"][0]["triangles"] == report["levels"][1]["triangles"]
    for i in range(2):
        assert np.array_equal(reader.decode(i, 1).faces, reader.decode(i, 2).faces)
        result = list(reader.refinements(i))
        assert [d for d, _ in result] == [len(data["tiles"][i]["levels"])]
        np.testing.assert_array_equal(result[0][1].faces, reader.decode(i).faces)
    with pytest.raises(ValueError, match="provider"):
        encode(base, tmp_path / "bad", lambda *a, **k: (np.nan, True))
    with pytest.raises(ValueError, match="measured"):
        encode(base, tmp_path / "empty",
               lambda _, x, *a, **k: (np.zeros(len(x)), np.zeros(len(x), bool)))


def test_refinements_fetch_only_on_demand_and_reuse_the_parent(tmp_path, monkeypatch):
    from meshsplat import lod_patch

    base = _surface(tmp_path / "base.mvm")
    directory = tmp_path / "package"
    encode(base, directory, _signal)
    reader = Reader(base, directory / "manifest.json")
    expected = reader.decode(0)
    first, second = reader.tiles[0]["levels"]
    fetched, parents = [], []
    original = reader._range

    def observe(entry):
        fetched.append(entry)
        return memoryview(original(entry))

    def subdivide(parent):
        parents.append(parent)
        return Split(parent)

    monkeypatch.setattr(reader, "_range", observe)
    monkeypatch.setattr(lod_patch, "Split", subdivide)
    stream = reader.refinements(0)
    assert not fetched and not parents
    depth, coarse = next(stream)
    assert depth == 1 and fetched == [first] and len(parents) == 1
    saved = coarse.vertices.copy()
    depth, fine = next(stream)
    assert depth == 2 and fetched == [first, second]
    assert next(stream, None) is None
    assert len(parents) == 2 and parents[1] is coarse
    np.testing.assert_array_equal(coarse.vertices, saved)
    for key in ("vertices", "faces", "parents", "face_ids", "uv"):
        np.testing.assert_array_equal(getattr(fine, key), getattr(expected, key))

    fetched.clear()
    stream = reader.refinements(0, charts=False)
    _, patch = next(stream)
    stream.close()
    assert patch.uv is patch.parents is None and fetched == [first]
    fetched.clear()
    assert [step for step, _ in reader.refinements(0, 1)] == [1]
    assert fetched == [first]
    fetched.clear()
    fallback = next(iter_tiles(base))
    [(depth, patch)] = reader.refinements(0, 0, fallback=fallback)
    assert depth == 0 and not fetched
    np.testing.assert_array_equal(patch.face_ids, fallback.face_ids)


@pytest.mark.parametrize("fault", ["short", "hash", "expansion"])
def test_refinements_preserve_valid_parent_before_late_corruption(tmp_path, fault):
    base = _surface(tmp_path / "base.mvm")
    directory = tmp_path / "package"
    data = encode(base, directory, _signal)
    manifest = directory / "manifest.json"
    coarse = Reader(base, manifest).decode(0, 1)
    first, second = data["tiles"][0]["levels"]
    blobs = [(directory / b["url"]).read_bytes() for b in data["bundles"]]
    if fault == "short":
        blobs[1] = blobs[1][:-1]
    elif fault == "hash":
        blobs[1] = bytes([blobs[1][0] ^ 1]) + blobs[1][1:]
    else:
        # Even a newly signed member cannot expand beyond the advertised size.
        blobs[1] = gzip.compress(b"x" * (second["rawBytes"] + 4096))
        for target in (second, data["bundles"][1]):
            target.update(bytes=len(blobs[1]), sha256=hashlib.sha256(blobs[1]).hexdigest())
        manifest.write_text(json.dumps(data))

    requests = []
    class Transport(Reader):
        def _range(self, entry):
            requests.append(entry)
            return blobs[entry["bundle"]]

    reader = Transport(base, manifest)
    stream = reader.refinements(0)
    level, patch = next(stream)
    assert level == 1 and requests == [first]
    with pytest.raises(ValueError, match="size|hash|gzip"):
        next(stream)
    assert requests == [first, second]
    np.testing.assert_array_equal(coarse.vertices, patch.vertices)
    assert next(stream, None) is None
    np.testing.assert_array_equal(reader.decode(0, 1).vertices, coarse.vertices)
    with pytest.raises(ValueError, match="size|hash|gzip"):
        reader.decode(0)


def test_index_encoding_and_decompression_are_strict():
    ids = np.array([10, 138, 267, 1 << 25, 2**32-1], dtype=np.int64)
    packed = _pack_indices(ids, 10)
    np.testing.assert_array_equal(_unpack_indices(packed, 5, 10, 2**32-10), ids)
    for invalid in (b"", b"\x80", b"\x80\x00", b"\x00\x00", b"\x80"*5, b"\x0a"):
        with pytest.raises(ValueError):
            _unpack_indices(invalid, 1, 10, 10)
    data = gzip.compress(b"x" * 1_000_000)
    for block, size in ((data, 4), (data[:-4], 1_000_000), (data+data, 1_000_000)):
        with pytest.raises(ValueError, match="gzip"):
            _gunzip(block, size)


def test_run_indices_enforce_lengths_canonical_order_and_page_bounds():
    ids = np.array([8, 9, 10, 15, 16, 17, 18, 19, 31])
    packed = _pack_indices(ids, 8, runs=True)
    assert packed == bytes([0, 2, 4, 4, 11, 0])
    np.testing.assert_array_equal(_unpack_indices(packed, 9, 8, 24, runs=True), ids)
    # Overlong ULEB128, oversized repeat count, missing length, adjacent
    # runs, count mismatch, and a final ordinal outside the material.
    for invalid in (b"\x80\0\x08", b"\0\xff\xff\xff\xff\x0f", b"\x01",
                    b"\0\x03\0\x04", b"\0\x09", b"\x10\x08", b"\xf0\xff\xff\xff\x10\x08"):
        with pytest.raises(ValueError):
            _unpack_indices(invalid, 9, 8, 24, runs=True)
    with pytest.raises(ValueError):
        _pack_indices(np.array([8, 9, 9]), 8, runs=True)


def test_adaptive_displacements_preserve_measured_geometry(tmp_path):
    base = _surface(tmp_path / "base.mvm", n=32)
    rng = np.random.default_rng(11)

    def provider(level, endpoints, normals, *, ids):
        return rng.normal(scale=.009, size=len(ids)), rng.random(len(ids)) < .16

    def write(directory, adaptive):
        rng.bit_generator.state = np.random.default_rng(11).bit_generator.state
        package = encode(base, directory, provider, target=2048, precision=.0002, edge_range=adaptive)
        reader = Reader(base, directory / "manifest.json")
        assert reader.verify()
        return package, reader.decode(0)

    _, expected = write(tmp_path / "original", False)
    package, actual = write(tmp_path / "adaptive", True)
    assert any(r.get("coding") == "range" for t in package["tiles"] for r in t["levels"])
    for name in ("vertices", "faces", "face_ids"):
        np.testing.assert_array_equal(getattr(expected, name), getattr(actual, name))


def test_run_indices_mix_with_sparse_and_dense_displacements(tmp_path):
    # The face order interleaves unequal strips in two spatial patches.
    n = 48
    rng = np.random.default_rng(739)
    groups = np.split(np.arange(2*n*n), rng.integers(4, 47, 300).cumsum())
    rng.shuffle(groups)
    base = _surface(tmp_path / "base.mvm", n=n, face_order=np.concatenate(groups))
    def mixed(level, endpoints, normals, *, ids):
        values, _ = _signal(level, endpoints, normals, ids=ids)
        sparse = (np.arange(len(ids)) * 392113 % 491) < 13
        return values, sparse | (endpoints[:, 0, 0].mean() > n/2)

    directory = tmp_path / "package"
    data = encode(base, directory, mixed, target=n*n, precision=.0002)
    first = [t["levels"][0] for t in data["tiles"]]
    assert all(r["indices"] == "runs" for r in first)
    assert {r.get("coding", "dense") for r in first} == {"gaps", "dense"}
    path = directory / "manifest.json"
    reader = Reader(base, path)
    assert reader.verify()["levels"][1]["triangles"] == 72288
    for tile in iter_tiles(base, target=n*n):
        np.testing.assert_array_equal(reader.decode(tile.id).face_ids, tile.face_ids)
    data["tiles"][0]["levels"][1]["indices"] = "runs"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="index coding"):
        Reader(base, path)


@pytest.mark.parametrize("case", ["sha", "overlap", "expansion", "range", "path", "header", "code"])
def test_adversarial_chunk_and_manifest_validation(tmp_path, case):
    base = _surface(tmp_path / "base.mvm")
    directory = tmp_path / "out"
    data = encode(base, directory, _signal)
    meta = directory / "manifest.json"
    record = data["tiles"][0]["levels"][-1]
    bundle = data["bundles"][record["bundle"]]
    payload = directory / bundle["url"]
    if case == "sha":
        record["sha256"] = "0"*64
    elif case == "overlap":
        record["bundle"] = 0
        record["offset"] = 0
        data["bundles"][0]["bytes"] = max(data["bundles"][0]["bytes"], record["bytes"])
    elif case == "expansion":
        record["rawBytes"] = 1 << 30
    elif case == "range":
        record["offset"] += 1
    elif case == "path":
        bundle["url"] = "../elsewhere.bin"
    else:
        # Re-sign altered bytes so this tests structure, not just hashing.
        blob = payload.read_bytes()
        start = record["offset"]
        raw = bytearray(gzip.decompress(blob[start:]))
        if case == "header":
            struct.pack_into("<I", raw, 8, 17)
        else:
            raw[-1] = 128
        modified = gzip.compress(raw)
        record.update(sha256=hashlib.sha256(modified).hexdigest(), bytes=len(modified))
        combined = blob[:start] + modified
        bundle.update(sha256=hashlib.sha256(combined).hexdigest(), bytes=len(combined))
        payload.write_bytes(combined)
    meta.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        Reader(base, meta).decode(0)


def test_reject_truncated_geometry_and_wrong_base(tmp_path):
    path = tmp_path / "base.mvm"
    base = _surface(path)
    encode(base, tmp_path / "bundle", _signal)
    other = _surface(tmp_path / "other.mvm", n=6)
    with pytest.raises(ValueError, match="base"):
        Reader(other, tmp_path / "bundle/manifest.json")
    with pytest.raises(ValueError, match="memory limit"):
        read_base(path, max_geometry_bytes=8)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="totals"):
        read_base(path)


def test_sparse_ranges_choose_smallest_representation(tmp_path):
    base = _surface(tmp_path / "base.mvm", n=32)
    def sparse(level, endpoints, normals, *, ids):
        values, _ = _signal(level, endpoints, normals, ids=ids)
        return values, (np.arange(len(ids)) * 392113 % 491) < 13

    directory = tmp_path / "out"
    data = encode(base, directory, sparse, target=1024, precision=.0002)
    records = [record for tile in data["tiles"] for record in tile["levels"]]
    assert all(r["coding"] == "gaps" for r in records)
    assert all(t["levels"][0]["bundle"] == 0 and t["levels"][1]["bundle"] == 1
               for t in data["tiles"])
    meta = directory / "manifest.json"
    reader = Reader(base, meta)
    stats = reader.verify()
    assert stats["geometryBytes"] < 1000
    for level in stats["levels"]:
        assert level["edges"] == level["observedEdges"] + level["interpolatedEdges"]
        assert level["observedEdges"] == level["movedEdges"] + level["observedUnmovedEdges"]
        assert 0 < level["movedFraction"] <= level["observedFraction"] < .1
    for tile in iter_tiles(base, target=1024):
        current = base_patch(base, tile.face_ids)
        for level in (1, 2):
            split = Split(current)
            q, step, _, _ = split.encode(level, sparse, .0002/level)
            current = split.reconstruct(q, step)
            loaded = reader.decode(tile.id, level)
            np.testing.assert_array_equal(loaded.vertices, current.vertices)
            np.testing.assert_array_equal(loaded.uv, current.uv)

    # A re-signed sparse record with an overrun must not allocate from the
    # invalid gap count. The independently fetched preceding tile remains valid.
    r = data["tiles"][-1]["levels"][1]
    bundle = data["bundles"][r["bundle"]]
    payload = directory / bundle["url"]
    blob = payload.read_bytes()
    raw = bytearray(gzip.decompress(blob[r["offset"]:]))
    struct.pack_into("<I", raw, 24, 2**32-1)
    block = gzip.compress(raw)
    r.update(sha256=hashlib.sha256(block).hexdigest(), bytes=len(block))
    blob = blob[:r["offset"]] + block
    bundle.update(sha256=hashlib.sha256(blob).hexdigest(), bytes=len(blob))
    payload.write_bytes(blob)
    meta.write_text(json.dumps(data))
    reader = Reader(base, meta)
    assert len(reader.decode(0).faces) == 15904
    with pytest.raises(ValueError, match="sparse"):
        reader.decode(1)


def test_nonmanifold_edges_never_look_interior_across_page_boundaries(tmp_path):
    mesh = Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]],
                [[0, 1, 2], [1, 0, 3], [0, 1, 4]])
    surface = Surface(mesh, 4, [Image.new("RGB", (12, 12))])
    path = tmp_path / "junction.mvm"
    pack(surface, path)
    base = read_base(path)
    tiles = list(iter_tiles(base, target=2))
    assert len(tiles) >= 2 and all(t.locked for t in tiles)
    assert sum(len(t.face_ids) for t in tiles) == 3
    with pytest.raises(ValueError, match="measured"):
        encode(base, tmp_path / "geometry", _signal, target=2)


def test_thin_fold_rejects_inversion_but_allows_safe_detail():
    # One side of the hinge is very thin. A large inward displacement along
    # the average normal would turn both of its children inside out.
    vertices = np.array([[0, 0, 0], [1, 0, 0], [.5, .001, 0], [.5, -.3, .6]])
    parent = Patch(vertices, np.array([[0, 1, 2], [1, 0, 3]]), np.arange(2), None, None)
    split = Split(parent)
    def move(*args, **kw):
        return np.array([.1]), np.array([True])
    codes, step, observed, guarded = split.encode(1, move, .0001)
    assert observed == guarded == 1 and not codes.any()
    before = split.reconstruct(np.array([100]), .001)
    with pytest.raises(ValueError, match="invert"):
        split.check_codes(np.array([100], np.int8), .001)
    with pytest.raises(ValueError, match="edge-length"):
        split.check_codes(np.array([2], np.int8), .5)
    a, b, c = before.vertices[before.faces].transpose(1, 0, 2)
    assert (np.cross(b-a, c-a)[:2, 2] < 0).all()
    def opposite(*args, **kw):
        return np.array([-.01]), np.array([True])
    codes, step, _, guarded = split.encode(1, opposite, .0001)
    assert guarded == 0 and codes[0] == -100
    split.check_codes(codes, step)
    child = split.reconstruct(codes, step)
    a, b, c = child.vertices[child.faces].transpose(1, 0, 2)
    assert np.all(np.einsum("ij,ij->i", np.cross(b-a, c-a), split.area[split.origin]) > 0)


@pytest.mark.parametrize("turn", [0, 1, 2])
def test_swept_fold_between_valid_endpoints(turn):
    # A coarse precision on the two short edges rounds both codes up. One
    # corner briefly inverts near the end of the transition before recovering.
    vertices = np.array([[.6481489235843113, .14069680928586042, 0], [0, 0, 0], [1, 0, 0],
                         [.845887220791561, .7099523611199249, 3],
                         [.6481489235843113, -.8260978807545303, 3]])
    faces = np.array([[0, 1, 2], [1, 0, 3], [2, 1, 4]])
    faces[0] = np.roll(faces[0], turn)
    split = Split(Patch(vertices, faces, np.arange(3), None, None))
    codes = np.where((split.ids == 0).any(axis=1), 1, -1).astype(np.int8)
    step = .44941345691596357

    def minimum(t):
        xyz = split.positions(codes, step*t)
        a, b, c = xyz[split.faces].transpose(1, 0, 2)
        projected = np.einsum("ij,ij->i", np.cross(b-a, c-a), split.area[split.origin])
        return np.min(projected/split.area2[split.origin])

    assert min(minimum(t) for t in (0, .5, 1)) > 1e-5
    assert minimum(.94) < 0
    split.check_codes(codes, step)  # Compatible with previously encoded static data.
    with pytest.raises(ValueError, match="invert"):
        split.check_codes(codes, step, swept=True)
    split.check_codes(codes, .01, swept=True)

    def measure(*args, **kwargs):
        return codes.astype(float), np.ones(len(codes), dtype=bool)

    safe, _, observed, guarded = split.encode(2, measure, step)
    assert observed == guarded == 2
    assert not safe.any()
    split.check_codes(safe, step, swept=True)


def test_rounding_error_does_not_multiply_across_levels(tmp_path):
    base = _surface(tmp_path / "reference.mvm")
    tile = next(iter_tiles(base))
    full = quant = base_patch(base, tile.face_ids)
    for level in (1, 2):
        actual, reference = Split(quant), Split(full)
        np.testing.assert_array_equal(actual.ids, reference.ids)
        codes, step, _, guarded = actual.encode(level, _signal, .002/level)
        assert guarded == 0
        source, _ = _signal(level, actual.endpoints, actual.normals, ids=actual.ids)
        assert np.max(np.abs(codes*step-source)) <= step/2 + 1e-12
        quant = actual.reconstruct(codes, step)
        full = reference.reconstruct(source, 1.)
        maximum = np.linalg.norm(quant.vertices-full.vertices, axis=1).max()
        assert maximum < (.00101 if level == 1 else .00165)


def test_manifest_can_carry_independent_photo_bundles(tmp_path):
    base = _surface(tmp_path / "sample.mvm")
    target = tmp_path / "out"
    data = encode(base, target, _signal)
    size = 42
    data["bundles"].append(dict(url="photos-000.bin", bytes=size, sha256="c"*64))
    data["tiles"][0]["levels"][0]["texture"] = dict(bundle=2, offset=0, bytes=size)
    manifest = target / "manifest.json"
    manifest.write_text(json.dumps(data))
    assert Reader(base, manifest).verify()["tiles"] == 1


def test_measured_quarter_point_survives_linear_parent(tmp_path):
    base = _surface(tmp_path / "base.mvm")
    def quarter(level, endpoints, normals, *, ids):
        displacement, observed = _signal(level, endpoints, normals, ids=ids)
        return displacement, observed & (level == 2)

    out = tmp_path / "detail"
    data = encode(base, out, quarter)
    first, second = data["tiles"][0]["levels"]
    assert first["movedEdges"] == first["observedEdges"] == 0
    assert "coding" not in first
    assert second["movedEdges"] > 0
    reader = Reader(base, out / "manifest.json")
    assert reader.verify()["levels"][0]["linearParents"] == 1
    root = base_patch(base, next(iter_tiles(base)).face_ids)
    np.testing.assert_array_equal(reader.decode(0, 1).vertices[len(root.vertices):], Split(root).mid)
    assert _border(reader.decode(0)) == _border(root)
    data["tiles"][0]["levels"].pop()
    (out / "manifest.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="displacement count"):
        Reader(base, out / "manifest.json")


def test_geometry_bundle_rejects_unclaimed_bytes(tmp_path):
    base = _surface(tmp_path / "base.mvm")
    out = tmp_path / "detail"
    data = encode(base, out, _signal)
    bundle = data["bundles"][0]
    path = out / bundle["url"]
    payload = path.read_bytes() + b"extra"
    path.write_bytes(payload)
    bundle.update(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    (out / "manifest.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="trailing"):
        Reader(base, out / "manifest.json")


def test_mixed_material_decode_uses_page_relative_indices(tmp_path):
    base = _surface(tmp_path / "several.mvm", n=13, limit=54)
    out = tmp_path / "details"
    encode(base, out, _signal, target=50)
    reader = Reader(base, out / "manifest.json")
    reader.verify()
    for tile in iter_tiles(base, target=50):
        result = reader.decode(tile.id)
        np.testing.assert_array_equal(result.face_ids, tile.face_ids)
        assert _border(result) == _border(base_patch(base, tile.face_ids))


def test_bounds_and_invalid_metadata(tmp_path):
    base = _surface(tmp_path / "base.mvm")
    out = tmp_path / "detail"
    data = encode(base, out, _signal)
    path = out / "manifest.json"
    for bounds in ([0] * 6, [np.inf] * 6, [0] * 5, [-50] * 3 + [50] * 3):
        data["tiles"][0]["bounds"] = bounds
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="bounds"):
            Reader(base, path).decode(0)


def test_ambiguous_bundles_and_unphysical_residuals_are_rejected(tmp_path):
    base = _surface(tmp_path / "base.mvm")
    out = tmp_path / "package"
    data = encode(base, out, _signal)
    path = out / "manifest.json"
    second = data["bundles"][1]
    data["bundles"].append(dict(second))
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="duplicate"):
        Reader(base, path)
    data["bundles"][-1]["url"] = "orphan.bin"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="unused"):
        Reader(base, path)
    data["bundles"].pop()
    level = data["tiles"][0]["levels"][0]
    level["texture"] = {"bundle": 0}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Mixed"):
        Reader(base, path)
    del level["texture"]
    level["step"] *= 1e6
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="edge-length"):
        Reader(base, path).decode(0)


def test_benchmark_compares_identical_expanded_triangle_counts(tmp_path):
    from meshsplat.lod_benchmark import benchmark

    path = tmp_path / "base.mvm"
    base = _surface(path)
    target = tmp_path / "package"
    data = encode(base, target, _signal, target=64)
    scratch = tmp_path / "scratch"
    report = benchmark(path, target/"manifest.json", scratch=scratch, repeats=1)
    assert not list(scratch.iterdir())
    assert report["bytesPerCorner"] == 16
    assert [r["triangles"] for r in report["levels"]] == [464, 1808]
    assert report["levels"][1]["ranges"][-1]["bytes"] == sum(b["bytes"] for b in data["bundles"])
    assert report["levels"][1]["ranges"][0]["chunks"] == 2
    assert report["levels"][1]["expandedBytes"] == 1808 * 3 * 16
    assert "fromResidentParent" not in report["levels"][0]["ranges"][0]
    fine = report["levels"][1]
    upgrade = fine["ranges"][0]["fromResidentParent"]
    assert upgrade["chunks"] == 1
    assert upgrade["bytes"] == data["tiles"][fine["anchorTile"]]["levels"][1]["bytes"]
    assert 0 < upgrade["medianSeconds"] <= fine["ranges"][0]["medianSeconds"]


def test_finest_transfer_includes_patches_with_one_available_level(tmp_path):
    from meshsplat.lod_benchmark import benchmark

    path = tmp_path / "base.mvm"
    base = _surface(path)
    target = tmp_path / "geometry"
    def partial(level, endpoints, normals, *, ids):
        values, votes = _signal(level, endpoints, normals, ids=ids)
        return values, votes & ((level == 1) | (endpoints[:, 0, 0] < 3))

    data = encode(base, target, partial, target=64)
    assert sorted(len(t["levels"]) for t in data["tiles"]) == [1, 2]
    report = benchmark(path, target/"manifest.json", repeats=1)
    full = report["levels"][1]["ranges"][-1]
    assert (full["chunks"], full["tiles"]) == (3, 2)
    assert full["bytes"] == sum(b["bytes"] for b in data["bundles"])
    assert full["fromResidentParent"]["chunks"] == 1
    assert full["fromResidentParent"]["bytes"] == data["bundles"][1]["bytes"]


def test_lod_cli_triangulates_a_photographed_ridge(tmp_path, capsys):
    """Raycast several calibrated views. The input mesh alone is exactly flat."""
    from meshsplat.lod import main

    scene = tmp_path / "scene"
    model, images, depths = scene / "sparse/0", scene / "images", tmp_path / "depths"
    for folder in (model, images, depths):
        folder.mkdir(parents=True)
    width, height, focal = 320, 160, 246.
    (model / "cameras.txt").write_text(
        f"1 PINHOLE {width} {height} {focal} {focal} {width/2} {height/2}\n")
    row, col = np.mgrid[:height, :width]
    ray_x = (col + .5 - width/2) / focal
    ray_y = (row + .5 - height/2) / focal
    poses = []
    for i, eye in enumerate((-.72, -.35, .0, .31, .77)):
        name = f"camera-{i}.png"
        poses.append(f"{i+1} 1 0 0 0 {-eye} 0 0 1 {name}\n\n")
        z = np.full_like(ray_x, 3.)
        for _ in range(20):
            z = 3. - .06 * np.cos(2 * np.pi * (eye + ray_x*z))**2
        u, v = eye + ray_x*z, ray_y*z
        pixels = 123 + 37*np.sin(40*u + 21*v) + 27*np.cos(33*u - 56*v) + 31*np.sin(68*u + 9*v)
        Image.fromarray(np.rint(pixels).astype("u1")).save(images / name)
        np.savez(depths / f"{i:06d}.npz", name=name, depth=z[::2, ::2],
                 confidence=np.ones_like(z[::2, ::2]))
    (model / "images.txt").write_text("".join(poses))
    # Two columns flank a 6 cm ridge. Shared horizontal edges cross its crest.
    vertices = [[x, y, 3.] for y in np.linspace(-.45, .45, 11) for x in (-.25, .25)]
    faces = [f for i in range(0, 20, 2) for f in ((i, i+2, i+1), (i+2, i+3, i+1))]
    base, out = tmp_path / "strip.mvm", tmp_path / "detail"
    surface = Surface(Mesh(vertices, faces), 4, [])
    surface.textures = [Image.new("RGB", (w, h)) for _, _, w, h in surface.charts()]
    pack(surface, base)
    main(["encode", str(base), str(scene), str(depths), "--max-views", "3", "--fallback-views", "5",
          "--fallback-weight", "0.5", "--alternate-primary", "--midpoint-consensus",
          "--photo-root", str(scene), "--cache", str(tmp_path / "cache"), "--out", str(out)])
    report = json.loads(capsys.readouterr().out)
    assert "fallback" in report["observations"]["1"]
    assert "alternate_primary" in report["observations"]["1"]
    assert "midpoint_consensus" in report["observations"]["1"]
    main(["verify", str(base), str(out / "manifest.json")])
    report = json.loads(capsys.readouterr().out)
    assert report["levels"][0]["movedEdges"] >= 8
    reader = Reader(base, out / "manifest.json")
    surface = reader.decode(0, 1)
    crest = surface.vertices[np.abs(surface.vertices[:, 0]) < 1e-6]
    assert np.median(crest[:, 2]) == pytest.approx(2.94, abs=.012)
    assert not list((tmp_path / "cache").iterdir())
