"""The progressive API must remain usable after interrupted or corrupt reads."""

from hashlib import sha256
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

from meshsplat.bake_export import Surface
from meshsplat.core import Mesh
from meshsplat.detail_stream import BANDS, _encode_photo, decode_photo, pack_detail
from meshsplat.lod import Reader, encode
from meshsplat.stream import HttpsRanges, StreamReader
from meshsplat.webmesh import pack


@pytest.fixture
def asset(tmp_path):
    y, x = np.mgrid[:6, :6]
    xyz = np.column_stack((x.ravel(), y.ravel(), np.ones(x.size)))
    a = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    f = np.column_stack((a, a+1, a+6, a+6, a+1, a+7)).reshape(-1, 3)
    surf = Surface(Mesh(xyz, f), 4, [])
    surf.textures = [Image.new("RGB", (w, h)) for _, _, w, h in surf.charts()]
    base = tmp_path/"base.mvm"
    pack(surf, base)

    def evidence(level, endpoints, normals, *, ids):
        return np.full(len(ids), .01/level), np.ones(len(ids), bool)

    root = tmp_path/"offline"
    meta = encode(base, root, evidence)
    # Independent alias of the same chart in both levels.
    image = BytesIO()
    Image.new("RGB", (48, 42), (80, 70, 50)).save(image, "WEBP")
    data = image.getvalue()
    record = dict(bytes=len(data), sha256=sha256(data).hexdigest())
    photo = dict(record, bundle=len(meta["bundles"]), offset=0, resolution=4, width=48, height=42)
    meta["bundles"].append(dict(record, url="color-1.bin"))
    for level in meta["tiles"][0]["levels"]:
        level["texture"] = photo
    body = {f.name: f.read_bytes() for f in root.glob("*.bin")}
    body["color-1.bin"] = data
    index = tmp_path/"manifest.json"
    index.write_text(json.dumps(meta))
    return base, index, body


def test_repack_preserves_geometry_and_shared_webp(asset, tmp_path):
    base, index, body = asset
    for name, data in body.items():
        (index.parent / name).write_bytes(data)
    dest = tmp_path / "progressive"
    stats = pack_detail(base, index, dest)
    assert stats["photos"] == 1 and stats["progressive"] == 0
    assert stats["before"] == stats["after"] == len(body["color-1.bin"])
    source = Reader(base, index)
    packed = Reader(base, dest / "manifest.json")
    a, b = packed.tiles[0]["levels"]
    assert a["bundle"] == b["bundle"] and a["offset"] + a["bytes"] == b["offset"]
    assert a["texture"] == b["texture"]
    for level in (1, 2):
        np.testing.assert_array_equal(source.decode(0, level).vertices, packed.decode(0, level).vertices)
    with pytest.raises(FileExistsError):
        pack_detail(base, index, dest)


def test_progressive_chart_gutters_and_prefix_digest():
    Image.init()
    if "AVIF" not in Image.SAVE:
        pytest.skip("Requires an AVIF encoder")
    image = np.random.default_rng(42).integers(0, 256, (230, 240), dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(image).convert("RGB").save(buf, "WEBP", lossless=True)
    original = buf.getvalue()
    spec = dict(width=240, height=230, resolution=8, bytes=len(original), sha256=sha256(original).hexdigest())
    data, fields, score = _encode_photo(original, spec, 552, 20)
    assert score >= 20 and len(data) < len(original) and fields["codec"] == BANDS
    spec.update(fields, bytes=len(data), sha256=sha256(data).hexdigest())
    result = np.asarray(decode_photo(data, spec)).reshape(23, 10, 24, 10, 3)
    for a, b in [(0, 1), (-1, -2)]:
        np.testing.assert_array_equal(result[:, a], result[:, b])
        np.testing.assert_array_equal(result[:, :, :, a], result[:, :, :, b])
    with pytest.raises(ValueError, match="prefix"):
        decode_photo(data, dict(spec, prefixSha256="0"*64))
    with pytest.raises(ValueError, match="Corrupt"):
        decode_photo(data[:-1], spec)


def test_chart_search_measures_only_live_filter_taps():
    from meshsplat._photo_search import extend, score

    pixels = np.random.default_rng(4).integers(0, 256, (24, 48, 3), dtype=np.uint8)
    trial = extend(pixels, 8)
    trial[-8:, -8:] = 0  # unused final chart
    assert min(score(pixels, trial, 8, 17)) > 100
    trial[4, 4] ^= 255  # bilinear tap on the outer diagonal
    assert max(score(pixels, trial, 8, 17)) < 100
    with pytest.raises(ValueError, match="photo cells"):
        score(pixels, pixels, 8, 19)


def test_search_keeps_both_photo_quality_floors():
    from meshsplat._photo_search import score

    Image.init()
    if "AVIF" not in Image.SAVE:
        pytest.skip("Requires an AVIF encoder")
    image = np.random.default_rng(7).integers(0, 256, (230, 240), dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(image).convert("RGB").save(buf, "WEBP", lossless=True)
    raw = buf.getvalue()
    spec = dict(width=240, height=230, resolution=8, bytes=len(raw), sha256=sha256(raw).hexdigest())

    def unpad(data, extra):
        fields = dict(spec, **extra, bytes=len(data), sha256=sha256(data).hexdigest())
        cells = np.asarray(decode_photo(data, fields)).reshape(23, 10, 24, 10, 3)
        return cells[:, 1:-1, :, 1:-1].reshape(184, 192, 3)

    reference = unpad(raw, {})
    normal, metadata, _ = _encode_photo(raw, spec, 545, 20)
    trial, fields, measured = _encode_photo(raw, spec, 545, 20, speeds=(8, 7))
    assert len(trial) <= len(normal) < len(raw)
    a = score(reference, unpad(normal, metadata), 8, 545)
    b = score(reference, unpad(trial, fields), 8, 545)
    assert measured == b[0] and b[0] >= a[0] and b[1] >= a[1]


def test_progress_is_lazy_and_corrupt_child_can_be_retried(asset):
    base, index, body = asset
    calls = []

    def fetch(name, start, size, total):
        calls.append(name)
        assert total == len(body[name])
        block = body[name][start:start+size]
        if len(calls) == 2:
            return bytes(len(block))
        return block

    src = StreamReader(base, index, fetch)
    pieces = src.refinements(0)
    assert not calls
    level, parent = next(pieces)
    assert level == 1 and len(calls) == 1
    with pytest.raises(ValueError, match="Corrupt"):
        next(pieces)
    assert len(calls) == 2
    child = src.decode(0)
    local = Reader(base, index.parent/"offline"/"manifest.json")
    np.testing.assert_array_equal(child.vertices, local.decode(0).vertices)
    np.testing.assert_array_equal(parent.vertices, local.decode(0, 1).vertices)
    assert len(calls) == 3 and src.cache_hits == 1
    assert src.texture(0, 0) is None
    assert src.texture(0, 2).size == src.texture(0, 1).size == (48, 42)
    assert len(calls) == 4 and src.cache_hits == 2
    assert src.resident_bytes == sum(len(b) for b in body.values())
    src.clear()
    assert src.resident_bytes == 0


def test_bounded_cache_and_short_read(asset):
    base, index, body = asset
    def fetch(name, start, size, total):
        return body[name][start:start+size]
    cap = max(map(len, body.values()))
    src = StreamReader(base, index, fetch, cache_bytes=cap)
    src.decode(0)
    assert src.resident_bytes <= cap
    src.texture(0)
    assert src.resident_bytes <= cap
    src = StreamReader(base, index, fetch, cache_bytes=0)
    src.decode(0)
    assert src.resident_bytes == 0 and src.received_bytes > 0
    src = StreamReader(base, index, lambda *args: b"")
    with pytest.raises(ValueError, match="exactly"):
        src.decode(0)
    assert src.resident_bytes == 0


@pytest.fixture
def neighborhood(asset, tmp_path):
    base = asset[0]

    def evidence(level, endpoints, normals, *, ids):
        return np.full(len(ids), .015/level), np.ones(len(ids), bool)

    out = tmp_path/"tiles"
    meta = encode(base, out, evidence, target=12)
    assert len(meta["tiles"]) >= 4 and all(len(t["levels"]) == 2 for t in meta["tiles"])
    body = {p.name: p.read_bytes() for p in out.glob("*.bin")}
    calls = []

    def fetch(name, start, size, total):
        calls.append((name, start, size))
        assert len(body[name]) == total
        return body[name][start:start+size]

    return base, out/"manifest.json", body, calls, fetch


def test_prefetch_is_lazy_by_level_and_keeps_parents(neighborhood):
    base, index, body, calls, fetch = neighborhood
    src = StreamReader(base, index, fetch, cache_bytes=sum(map(len, body.values())))
    ids = list(range(len(src.tiles)))
    assert src.prefetch_geometry(ids, 0) == 0
    n = src.prefetch_geometry(ids[::-1]+ids)
    assert len(calls) == 1 and n == calls[0][2]
    assert n == sum(t["levels"][0]["bytes"] for t in src.tiles)
    it = src.refinements(0)
    assert next(it)[0] == 1 and len(calls) == 1
    assert src.prefetch_geometry(ids, 2) == src.resident_bytes-n
    assert next(it)[0] == 2 and len(calls) == 2
    assert src.prefetch_geometry(ids, 2) == 0
    actual = src.decode(ids[-1])
    expected = Reader(base, index).decode(ids[-1])
    np.testing.assert_array_equal(actual.vertices, expected.vertices)
    assert len(calls) == 2 and src.resident_bytes == src.received_bytes


def test_prefetch_rejects_corrupt_group_without_poisoning_cache(neighborhood):
    base, index, body, calls, fetch = neighborhood

    def corrupt(*args):
        block = fetch(*args)
        return block[:-1]+bytes([block[-1] ^ 1]) if len(calls) == 1 else block

    src = StreamReader(base, index, corrupt)
    with pytest.raises(ValueError, match="Corrupt"):
        src.prefetch_geometry([0, 1])
    assert src.resident_bytes == 0 and len(calls) == 1
    src.prefetch_geometry([0, 1])
    src.decode(1, 1)
    assert len(calls) == 2


def test_prefetch_limits_and_bounded_gaps(neighborhood):
    base, index, body, calls, fetch = neighborhood
    sizes = [t["levels"][0]["bytes"] for t in json.loads(index.read_text())["tiles"]]
    cap = sizes[0]+sizes[2]
    src = StreamReader(base, index, fetch, cache_bytes=cap)
    for kwargs in ({"gap": -1}, {"max_bytes": min(sizes)-1}, {"level": True}):
        with pytest.raises(ValueError):
            src.prefetch_geometry([0], **kwargs)
    with pytest.raises(ValueError, match="budget"):
        src.prefetch_geometry([0, 1, 2])
    with pytest.raises(ValueError, match="tile"):
        src.prefetch_geometry([0, -1])
    assert not calls
    assert src.prefetch_geometry([0, 2], gap=sizes[1]) == sum(sizes[:3])
    assert len(calls) == 1 and src.resident_bytes == cap
    src.clear()
    assert src.prefetch_geometry([0, 2], gap=sizes[1], max_bytes=cap) == cap
    assert len(calls) == 3 and src.resident_bytes == cap
    src.clear()
    src.decode(0, 1)
    src.decode(1, 1)
    src.prefetch_geometry([0, 2])
    count = len(calls)
    src.decode(0, 1)
    src.decode(2, 1)
    assert len(calls) == count and src.resident_bytes == cap


def test_untrusted_paths_and_photo_lengths_rejected_before_fetch(asset):
    base, index, _ = asset
    data = json.loads(index.read_text())
    data["tiles"][0]["levels"][-1]["texture"]["bytes"] = 999999999
    index.write_text(json.dumps(data))
    reject = lambda *_: pytest.fail("No request should occur")
    with pytest.raises(ValueError, match="photo range"):
        StreamReader(base, index, reject).texture(0)
    for name in ("../a", "https://example.test/a", "a%2fb", "file?param", "a\\b"):
        data["bundles"][0]["url"] = name
        index.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="filename"):
            StreamReader(base, index, reject)


class _Reply(BytesIO):
    def __init__(self, status, headers, data):
        super().__init__(data)
        self.status, self.headers, self.read_count = status, headers, 0

    def getheader(self, key, default=None):
        return self.headers.get(key, default)

    def read(self, size=-1):
        self.read_count += 1
        assert size == 6
        return super().read(size)


class _Connection:
    def __init__(self, reply):
        self.reply, self.closed = reply, False

    def request(self, method, path, headers):
        assert (method, path) == ("GET", "/data/layer.bin")
        assert headers == {"Range": "bytes=10-14", "Accept-Encoding": "identity"}

    def getresponse(self):
        return self.reply

    def close(self):
        self.closed = True


@pytest.mark.parametrize("status,change", [
    (200, {}), (302, {}), (416, {}), (206, {"Content-Range": "bytes 10-14/21"}),
    (206, {"Content-Length": "19"}), (206, {"Content-Encoding": "gzip"}),
])
def test_http_rejects_mismatched_response_without_reading_body(status, change):
    reply = _Reply(status, {"Content-Range": "bytes 10-14/20", **change}, b"wrong")
    client = HttpsRanges("https://example.test/data/")
    client._http = con = _Connection(reply)
    with pytest.raises(OSError):
        client("layer.bin", 10, 5, 20)
    assert con.closed and not reply.read_count


@pytest.mark.parametrize("data", [b"abcd", b"abcde", b"abcdef"])
def test_http_response_must_have_exact_size(data):
    reply = _Reply(206, {"Content-Range": "bytes 10-14/20"}, data)
    with HttpsRanges("https://example.test/data/") as client:
        client._http = con = _Connection(reply)
        if len(data) == 5:
            assert client("layer.bin", 10, 5, 20) == data
        else:
            with pytest.raises(OSError, match="length"):
                client("layer.bin", 10, 5, 20)
    assert con.closed and reply.read_count == 1
