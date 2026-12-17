"""MVM3 predictor, chart, framing and Python/browser compatibility checks."""

import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np
from PIL import Image
import pytest

from meshsplat import Mesh, _coordinates, _entropy
from meshsplat.bake_export import Surface
from meshsplat.base_charts import _extend, quality
from meshsplat.compact import compact
from meshsplat.lod import _read_encoded, read_base
from meshsplat.photos import _base_charts
from meshsplat.valence import decode_geometry, encode_geometry, segments
from meshsplat.webmesh import pack, stream_index


def fixture(tmp_path, predict):
    rng = np.random.default_rng(1023)
    x, y = np.meshgrid(np.arange(33), np.arange(29))
    pts = np.column_stack((x.ravel(), y.ravel(), np.sin(y.ravel()/5)))
    a = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    faces = np.stack([a, a+1, a+33, a+33, a+1, a+34], axis=1).reshape(-1, 3)
    surface = Surface(Mesh(pts, faces), 4, [])
    for _, _, w, h in surface.charts():
        surface.textures.append(Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)))
    src = tmp_path/"old.mvm"
    pack(surface, src, predict=predict, limit=192)
    return src


def browser(dest):
    if not shutil.which("node"):
        pytest.skip("Node is unavailable")
    _, q, f, _, _ = _read_encoded(dest)
    digest = hashlib.sha256(q.tobytes()+f.tobytes()).hexdigest()
    meta = dest.with_suffix(".json")
    meta.write_text(json.dumps(stream_index(dest)))
    subprocess.run(["node", Path(__file__).with_name("valence.mjs"), dest, meta, digest],
                   check=True, timeout=45)


@pytest.mark.parametrize("predict", [True, False])
def test_compact_preserves_exact_geometry_and_images(tmp_path, predict):
    src = fixture(tmp_path, predict)
    dest = tmp_path/"new.mvm"
    info = compact(src, dest, passes=2 if predict else 0)
    assert info["stream"] == stream_index(dest)
    assert info["sha256"] == hashlib.sha256(dest.read_bytes()).hexdigest()
    assert info["sourceSha256"] == read_base(src).sha256
    old, new = _read_encoded(src), _read_encoded(dest)
    assert new[0]["geometryCoding"] == "valence-v1"
    for a, b in zip(old[1:4], new[1:4], strict=True):
        np.testing.assert_array_equal(a, b)
    assert info["stream"]["segments"][2:] == stream_index(src)["segments"][2:]
    assert info["geometryBytes"] < old[1].nbytes+old[2].nbytes
    for a, b in zip(_base_charts(src), _base_charts(dest), strict=True):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(FileExistsError):
        compact(src, dest)
    browser(dest)


def test_chart_quality_counts_only_reachable_filter_taps():
    rgb = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    extended = _extend(rgb)
    assert quality(rgb, extended, 1)["psnr"] > 100
    extended[2, 2] = 255
    assert quality(rgb, extended, 1)["psnr"] < 20


def test_compact_optional_avif_and_fallback(tmp_path):
    Image.init()
    if "AVIF" not in Image.SAVE:
        pytest.skip("AVIF requires the stream extra")
    src = fixture(tmp_path, True)
    out = tmp_path/"photo.mvm"
    report = compact(src, out, min_psnr=23, min_p01=17, speed=9)
    assert any(p["bytes"] < p["sourceBytes"] for p in report["photos"])
    assert any("codec" in p for p in read_base(out).pages)
    for score in report["photos"]:
        if "psnr" in score:
            assert score["psnr"] >= 23 and score["p01"] >= 17
    for a, b in zip(_base_charts(src), _base_charts(out), strict=True):
        assert a.shape == b.shape
    browser(out)
    fallback = compact(src, tmp_path/"fallback.mvm", min_psnr=99, speed=9)
    assert fallback["stream"]["segments"][2:] == stream_index(src)["segments"][2:]


def test_integer_coder_and_dictionary_gap_edges():
    axes = [np.array([0, 1, 3, 6, 10, 15, 31, 48, 65534, 65535], "<u2")]*3
    # Exhaust every possible gap and include a large signed wrap in each axis.
    a = np.arange(65536, dtype="<u2")
    rows = np.column_stack((a, a[::-1], a*319))
    tokens, values, widths = _coordinates.encode(rows, _coordinates.coding_grid(axes))
    assert (values < 1 << widths.astype(np.int64)).all()
    n = _coordinates.CONTEXTS
    weights = _entropy.model(np.bincount(tokens, minlength=n*256).reshape(-1, 256))
    tables = _entropy.read_tables(_entropy.tables(weights), n)
    ans = _entropy.encode_symbols(tokens, weights.ravel(), _entropy.starts(weights))
    tail, nbits = _entropy.encode_bits(values, widths)
    state = _entropy.begin(ans)
    out = np.empty_like(rows)
    _coordinates.decode(out, tuple(axes), ans, tail, tables, state)
    _entropy.finish(state, ans, tail, nbits)
    np.testing.assert_array_equal(out, rows)


def test_empty_or_invalid_models():
    for b in [b"", b"\x01\0", b"\0\0x", b"\x01\0\x01\0\0\0",
              b"\x01\0\0\0\x01\0\0\x01", b"\x01\0\0\0\x01\x03\x01\x02"]:
        with pytest.raises(ValueError):
            _entropy.read_tables(b, 1)
    for data in (b"", b"\1\0\0\0", b"\xff"*4):
        with pytest.raises(ValueError):
            _entropy.begin(data)


def test_bounded_counts_and_broken_frames():
    rng = np.random.default_rng(16)
    q = rng.integers(0, 65536, size=(501, 3), dtype="<u2")
    f = np.arange(1497, dtype="<u4").reshape(-1, 3) % 501
    encoded = encode_geometry(q, f)
    parts = list(segments(encoded, len(q), len(f)))
    assert len(parts) == 3
    assert struct.unpack_from("<I", parts[1])[0] == 0  # noisy data stored verbatim
    np.testing.assert_array_equal(decode_geometry(encoded, len(q), len(f))[0], q)
    bad = bytearray(encoded)
    bad[9] = 3
    for data in (bad, encoded+b"x", encoded[:-1], encoded[:8], encoded[:5],
                 encoded[:len(parts[0])+12], encoded[:-2]+bytes([encoded[-2]^1, encoded[-1]])):
        with pytest.raises(ValueError):
            decode_geometry(data, len(q), len(f))
    with pytest.raises(ValueError):
        decode_geometry(encoded, 1 << 28, 1)
    with pytest.raises(ValueError):
        encode_geometry(q, np.array([[0, 0, 1]], "<u4"))
    with pytest.raises(ValueError):
        encode_geometry(q, np.array([[0, 1, len(q)]], "<u4"))


def test_multiple_blocks_aliasing_and_original_corner_order():
    pytest.importorskip("numba")
    rng = np.random.default_rng(11)
    q = rng.integers(0, 65536, size=(65543, 3), dtype="<u2")
    f = np.tile(np.array([[0, 65536, 1], [65537, 1, 0], [65536, 0, 65537]], "<u4"), (21847, 1))
    encoded = encode_geometry(q, f, passes=2)
    assert len(encoded) <= len(encode_geometry(q, f))
    p, t = decode_geometry(encoded, len(q), len(f))
    assert len(list(segments(encoded, len(q), len(f)))) == 5
    np.testing.assert_array_equal(p, q)
    np.testing.assert_array_equal(t, f)


def test_optimized_references_keep_exact_corner_order():
    rng = np.random.default_rng(7)
    q = rng.integers(0, 65536, size=(303, 3), dtype="<u2")
    f = np.array([rng.choice(len(q), size=3, replace=False) for _ in range(720)], "<u4")
    default = encode_geometry(q, f)
    optimized = encode_geometry(q, f, passes=3)
    assert len(optimized) <= len(default)
    np.testing.assert_array_equal(decode_geometry(optimized, len(q), len(f))[1], f)
    for bad in (1.2, -1, True, 33):
        with pytest.raises(ValueError, match="optimization passes"):
            encode_geometry(q, f, passes=bad)


def test_residual_categories_reconstruct_middle_bits(tmp_path):
    rng = np.random.default_rng(321)
    q = rng.integers(0, 65536, (4096, 3), dtype="<u2")
    a = rng.integers(0, 320, 1500, dtype="<u4")*8
    f = np.stack([a, a+127, a+257], axis=1)
    coded = encode_geometry(q, f, passes=2)
    assert coded[8] & 4
    actual = decode_geometry(coded, len(q), len(f))
    np.testing.assert_array_equal(actual[0], q)
    np.testing.assert_array_equal(actual[1], f)
    damaged = bytearray(coded)
    damaged[8] &= ~4
    with pytest.raises(ValueError):
        decode_geometry(damaged, len(q), len(f))
    if shutil.which("node"):
        binary = tmp_path/"residuals.bin"
        binary.write_bytes(coded)
        raw = hashlib.sha256(q.tobytes()+f.tobytes()).hexdigest()
        module = (Path(__file__).parents[1]/"web"/"valence.mjs").resolve().as_uri()
        script = """
            import {readFileSync} from 'node:fs';
            import {createHash} from 'node:crypto';
            import {strict as assert} from 'node:assert';
            const [path, url, expected] = process.argv.slice(1);
            const {decodeValence} = await import(url);
            const data = readFileSync(path);
            const header = {vertices:4096, triangles:1500, geometryBytes:data.length,
                            geometryCoding:'valence-v1'};
            const value = decodeValence(data,header);
            assert.equal(createHash('sha256').update(new Uint8Array(value)).digest('hex'),expected);
        """
        subprocess.run(["node", "--input-type=module", "-e", script, binary, module, raw],
                       check=True, timeout=30)


def test_exhaustive_is_bounded_by_the_sampled_winner():
    q = np.arange(63, dtype="<u2").reshape(-1, 3)*515
    f = np.arange(21, dtype="<u4").reshape(-1, 3)
    encoded = encode_geometry(q, f, exhaustive=True)
    assert len(encoded) <= len(encode_geometry(q, f))
    np.testing.assert_array_equal(decode_geometry(encoded, len(q), len(f))[1], f)


def test_local_peaks_exclude_their_center_and_preserve_endpoints():
    q = np.full((512, 3), [1, 30000, 65534], dtype="<u2")
    q[0] = [2, 29999, 65533]  # nearby singletons should not consume entries
    for axes in _coordinates.local_dictionaries(q):
        for i, axis in enumerate(axes):
            np.testing.assert_array_equal(axis, [0, q[-1, i], 65535])
        data = _coordinates.serialize(axes)
        parsed, used = _coordinates.parse(data)
        assert used == len(data)
        assert _coordinates.serialize(parsed) == data


def test_fitted_prices_use_measured_sign_categories_and_raw_fallback():
    from meshsplat._optimal import suffix_prices
    weights = np.zeros((224, 256), np.int32)
    weights[5, 2] = 3072
    weights[5, 3] = 1024
    cost = suffix_prices(weights)
    assert cost[5, 2] < cost[5, 3] == 2*256
    assert cost[5, 0] > cost[5, 3]
    assert np.all(cost[3] == 3*256)
    assert np.all(cost[10] == 7*256)
    assert np.all(cost[32] == 0)


def test_exhaustive_refit_with_parent_and_anisotropic_coordinates():
    pytest.importorskip("numba")
    rng = np.random.default_rng(31)
    q = rng.integers(0, 65536, (4096, 3), dtype="<u2")
    q[:, 0] //= 128
    q[:, 1] &= 0xff00
    q[:, 2] %= 9
    a = rng.integers(0, 320, 1500, dtype="<u4")*8
    f = np.stack([a, a+127, a+257], axis=1)
    mask = np.arange(len(q)) % 7 == 0
    normal = encode_geometry(q, f, passes=2, inherited=mask)
    result = encode_geometry(q, f, passes=2, inherited=mask, exhaustive=True)
    assert len(result) <= len(normal)
    assert result[8] & 4
    vertices, faces = decode_geometry(result, len(q), len(f), basis=(mask, q[mask]))
    np.testing.assert_array_equal(vertices, q)
    np.testing.assert_array_equal(faces, f)
