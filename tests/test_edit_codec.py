"""MVD2 byte-level parity, prediction, compression and malformed data."""

from base64 import b64encode
from dataclasses import replace
import gzip
import json
from pathlib import Path
import shutil
import struct
import subprocess
import zlib

import numpy as np
import pytest

from meshsplat.edit_codec import EditBatch, decode_batch, encode_batch, inspect_batch


PARENT = 1 << 20


def strip(n=513):
    rng = np.random.default_rng(123)
    a = np.arange(n)
    tri = np.arange(n-2)[:, None] + np.arange(3)
    tri[1::2] = tri[1::2, ::-1]
    faces = np.array([np.roll(t, i % 3) for i, t in enumerate(tri)])
    anchors = np.column_stack((a//4, (a*397) % 32768, (a*773) % 32768))
    anchors[0] = [PARENT-1, 65535, 0]
    delta = np.column_stack((a, rng.integers(-3, 4, n), np.zeros(n, int)))
    uv = anchors[faces, 1:]
    # Preserve material seams independently of shared indices, including wrap.
    uv[0, 0] = [0, 65535]
    return EditBatch(
        np.array([0, 5, 132, PARENT-1]), anchors, delta, faces,
        np.arange(n-2)//5, uv, rng.integers(0, 256, (n, 3)),
        rng.integers(247, 256, n-2),
    )


def removal():
    b = strip(3)
    return EditBatch(b.remove, *(v[:0] for v in list(vars(b).values())[1:]))


def material_seams():
    b = strip(63)
    previous = b.anchors[:, 1:].copy()
    pairs = b.uv.reshape(-1, 2)
    for i, vertex in enumerate(b.faces.ravel()):
        x = i*7321 % 60000 + 1
        pairs[i] = [previous[vertex], [0, 0], [65535, 0], [0, 65535],
                    [x, 0], [0, x], [x, 65535-x], [x, 1373]][i % 8]
        previous[vertex] = pairs[i]
    return b


def uniform_material_shift():
    b = strip(513)
    b.anchors[:, 1:] %= 32000
    b.uv[:] = b.anchors[b.faces, 1:] + 1
    return b


def correction(count=41):
    rows = np.arange(count, dtype=np.uint32)
    faces = rows[:, None] + np.arange(3, dtype=np.uint32)
    faces[1::2, :2] = faces[1::2, 1::-1]
    remove = 5*rows
    uv = np.tile(np.array([[0, 0], [65535, 0], [0, 65535]], np.uint16), (count, 1, 1))
    anchors = np.zeros((count+2, 3), np.uint32)
    anchors[:3, 1:] = uv[0]
    anchors[3:, 0] = remove[1:]
    anchors[3:, 2] = 65535
    delta = np.random.default_rng(784).integers(-321, 322, (count+2, 3), dtype=np.int32)
    return EditBatch(remove, anchors, delta, faces, remove.copy(), uv,
                     np.zeros_like(delta, np.uint8), np.zeros(count, np.uint8))


def cases():
    yield removal()
    yield strip(3)
    yield material_seams()
    yield uniform_material_shift()
    yield correction(1)
    yield correction()
    b = strip()
    yield replace(b, remove=b.remove[:0])
    b = strip(32)
    b.delta[0] = [-2**31, 2**31-1, 0]
    b.delta[1] = [2**31-1, -2**31, 1]
    yield b
    b = strip(5)
    b.delta[:, 1] = [1, 0, 1, -1, 0]
    b.delta[0, 0] = 2**31-1
    yield b


@pytest.mark.parametrize("batch", list(cases()))
def test_round_trip_and_selection(batch):
    sizes = []
    for method in ("gzip", "rans", "auto"):
        encoded = encode_batch(batch, parent_faces=PARENT, method=method)
        assert encode_batch(batch, parent_faces=PARENT, method=method) == encoded
        got = decode_batch(encoded, parent_faces=PARENT)
        for key, value in vars(batch).items():
            np.testing.assert_array_equal(value, getattr(got, key))
        assert [v.dtype for v in vars(got).values()] == [
            np.uint32, np.uint32, np.int32, np.uint32, np.uint32, np.uint16, np.uint8, np.uint8]
        info = inspect_batch(encoded)
        assert info["parentFaces"] == PARENT
        assert info["bytes"] == len(encoded)
        assert info["removed"] == len(batch.remove)
        assert info["vertices"] == len(batch.delta)
        assert info["triangles"] == len(batch.faces)
        if method == "auto":
            assert len(encoded) == min(sizes)
        else:
            assert info["method"] == method
            sizes.append(len(encoded))


def test_connectivity_and_prediction():
    b = strip(1000)
    encoded = encode_batch(b, parent_faces=PARENT)
    # Even raw predictor output must beat uint32 indices and unpredicted arrays.
    unpacked = sum(v.size * width for v, width in zip(vars(b).values(), [4,4,4,4,4,2,1,1]))
    assert inspect_batch(encoded)["rawBytes"] < .6 * unpacked
    assert len(encoded) < .25 * unpacked
    # Exercise all nine rotations with an identical directed edge reversed.
    for j in range(3):
        for k in range(3):
            t = strip(4)
            t.faces[0] = np.roll([1, 2, 0], j)
            t.faces[1] = np.roll([1, 0, 3], k)
            x = encode_batch(t, parent_faces=PARENT)
            np.testing.assert_array_equal(decode_batch(x, parent_faces=PARENT).faces, t.faces)


@pytest.mark.parametrize("method", ["gzip", "rans"])
def test_select_uv_predictor(method):
    for batch, mode in [(material_seams(), "simplex"), (uniform_material_shift(), "planes")]:
        data = encode_batch(batch, parent_faces=PARENT, method=method)
        assert inspect_batch(data)["uvCoding"] == mode


def test_correction_size_and_exact_eligibility():
    data = encode_batch(correction(4096), parent_faces=PARENT)
    assert inspect_batch(data)["uvCoding"] == "identity"
    assert len(data) < 65536
    for key, index, value in [
        ("remove", 1, 4), ("sources", 1, 4), ("anchors", (0, 0), 1),
        ("anchors", (0, 2), 1), ("uv", (0, 0, 0), 1),
        ("colors", (0, 0), 1), ("confidence", 0, 1),
    ]:
        batch = correction()
        getattr(batch, key)[index] = value
        data = encode_batch(batch, parent_faces=PARENT)
        assert inspect_batch(data)["uvCoding"] != "identity"
        got = decode_batch(data, parent_faces=PARENT)
        np.testing.assert_array_equal(getattr(got, key), getattr(batch, key))
    # First-seen IDs and complete use of the vertex array are necessary too.
    b = correction()
    b.faces[0] = [1, 0, 2]
    b.anchors[:2] = b.anchors[1::-1]
    assert inspect_batch(encode_batch(b, parent_faces=PARENT))["uvCoding"] != "identity"
    b = correction()
    b.faces[-1] = b.faces[-2]
    assert inspect_batch(encode_batch(b, parent_faces=PARENT))["uvCoding"] != "identity"


def test_validate_before_cast():
    b = strip(3)
    for bad in (
        replace(b, remove=b.remove[::-1]), replace(b, remove=np.array([1, 1])),
        replace(b, remove=np.array([2**32], np.uint64)),
        replace(b, anchors=np.full((3, 3), 32768)),
        replace(b, anchors=np.full((3, 3), -1)),
        replace(b, faces=np.array([[0, 1, 1]])), replace(b, faces=np.array([[0, 1, 3]])),
        replace(b, sources=np.array([PARENT])), replace(b, sources=np.array([1.])),
        replace(b, delta=np.full((3, 3), 2**31)),
        replace(b, delta=b.delta.ravel()), replace(b, uv=b.uv + 1),
        replace(b, colors=b.colors + 256), replace(b, confidence=np.array([-1])),
        replace(removal(), remove=b.remove[:0]),
    ):
        with pytest.raises(ValueError):
            encode_batch(bad, parent_faces=PARENT)
    for parent in (True, -1, 0, 1.5, PARENT+1):
        with pytest.raises(ValueError):
            encode_batch(b, parent_faces=parent)
    with pytest.raises(ValueError):
        encode_batch(b, parent_faces=PARENT, method="unknown")


def framed(data, payload, *, raw=None):
    """Update both the lengths and CRC to reach the internal decoder checks."""
    head = bytearray(data[:32])
    struct.pack_into("<I", head, 28, len(payload))
    if raw is not None:
        struct.pack_into("<I", head, 24, raw)
    return bytes(head) + struct.pack("<I", zlib.crc32(head+payload)) + payload


def malformed():
    for method in ("gzip", "rans"):
        data = encode_batch(strip(), parent_faces=PARENT, method=method)
        yield data[:-1]
        yield data+b"!"
        yield data[:5]+b"\xff"+data[6:]
        yield data[:36]+bytes([data[36]^1])+data[37:]
        for offset in (8, 12, 16, 20, 24, 28):
            yield data[:offset]+b"\xff"*4+data[offset+4:]
        yield framed(data, data[36:-1])
        yield framed(data, data[36:] + b"garbage")
        if method == "gzip":
            yield framed(data, gzip.compress(b"")+data[36:])
            yield framed(data, data[36:-8]+bytes([data[-8]^1])+data[-7:])
        if method == "rans":
            # First lane has an overlong size, invalid alphabet, zero frequency,
            # an initial state out of range, or advertises too much output.
            for invalid in (b"\x80"*5, b"\x03\x02\x00", b"\x03\x02\x01\x00\x00",
                            b"\x03\x02\x01\x00\x01\x01\x00\x00\x00\x00",
                            b"\xff\xff\x7f\x01\x00"):
                yield framed(data, invalid + data[36:])

    b = strip(3)
    # Use tiny, known lane offsets for malicious predictor streams.
    b = replace(b, remove=np.array([0]), anchors=np.zeros((3, 3), int),
                delta=np.zeros((3, 3), int), uv=np.zeros((1, 3, 2), int))
    data = encode_batch(b, parent_faces=PARENT, method="gzip")
    raw = gzip.decompress(data[36:])
    # Raw prefix up to UVs, three packed corner tags, then colors/confidence.
    # Try a reserved flag, nonzero tail padding and an invalid literal pair.
    for flag, uv in [(3, b"\0\0"), (1, b"\0\x02"), (1, b"\x07\0"+b"\xff"*4)]:
        head = data[:6]+bytes([flag])+data[7:]
        invalid = raw[:24]+uv+raw[-10:]
        yield framed(head, gzip.compress(invalid), raw=len(invalid))
    for start, end, replacement in (
        (0, 1, b"\x80\x00"),                 # noncanonical removal
        (0, 1, b"\x80\x80\x40"),          # parent index too large
        (1, 2, b"\x01"),                     # anchor ID underflow
        (4, 16, b"\xff"*12),                 # anchor barycentric overflow
        (16, 17, b"\xff"),                   # reserved mode
        (16, 17, b"\x02\x01"),              # nonzero padding
        (16, 17, b"\x00\x80\x80\x80\x80\x10\0\0"),  # signed overflow
        (19, 20, b"\x01"),                   # no previous triangle
        (20, 21, b"\x06"),                   # out-of-range vertex
        (20, 21, b"\x02"),                   # duplicate local index
        (23, 24, b"\x01"),                   # source ID underflow
        (24, 36, b"\xff"*12),                # invalid UV
        (len(raw), len(raw), b"!"),           # trailing data
    ):
        invalid = raw[:start]+replacement+raw[end:]
        yield framed(data, gzip.compress(invalid), raw=len(invalid))
    yield framed(data, gzip.compress(raw * 100))
    b = correction(2)
    b.delta.fill(0)
    data = encode_batch(b, parent_faces=PARENT, method="gzip")
    raw = gzip.decompress(data[36:])
    # Two gaps, three zero axes, one explicit triangle and one reused edge.
    assert raw == bytes([0, 4, 1, 1, 1, 0, 0, 2, 4, 7, 0])
    yield framed(data, gzip.compress(raw[:7]+b"\x04\x02"+raw[9:]))  # skipped first ID
    yield framed(data, gzip.compress(raw+b"!"), raw=len(raw)+1)
    for offset, count in ((12, 1), (16, 5), (16, 7)):
        head = bytearray(data)
        struct.pack_into("<I", head, offset, count)
        yield framed(head, data[36:])


def test_reject_corrupt_and_unbounded():
    for data in malformed():
        with pytest.raises(ValueError):
            decode_batch(data, parent_faces=PARENT)
    with pytest.raises(ValueError):
        decode_batch(encode_batch(strip(), parent_faces=PARENT), parent_faces=PARENT-1)


def test_portable_decoder():
    node = shutil.which("node")
    if not node or int(subprocess.check_output([node, "-p", "process.versions.node.split('.')[0]"])) < 22:
        pytest.skip("Node 22+ required for native Web APIs")
    good = []
    for batch in cases():
        for method in ("gzip", "rans"):
            data = encode_batch(batch, parent_faces=PARENT, method=method)
            expected = {k: v.ravel().tolist() for k, v in vars(batch).items()}
            good.append([b64encode(data).decode(), expected])
    samples = dict(good=good, bad=[b64encode(x).decode() for x in malformed()], parentFaces=PARENT)
    script = """
        import {decodeEditBatch} from './web/multiview-edit-codec.mjs';
        import assert from 'node:assert/strict';
        import {readFileSync} from 'node:fs';
        const {good, bad, parentFaces} = JSON.parse(readFileSync(0));
        function unaligned(data) {
          return Buffer.concat([Buffer.alloc(3), Buffer.from(data, 'base64')]).subarray(3);
        }
        for (const [data, expected] of good) {
          const bytes = unaligned(data);
          const decoded = await decodeEditBatch(bytes, {parentFaces});
          assert.deepEqual(Object.values(decoded).map(a => a.constructor.name),
            ['Uint32Array','Uint32Array','Int32Array','Uint32Array',
             'Uint32Array','Uint16Array','Uint8Array','Uint8Array']);
          for (const key in expected) assert.deepEqual(Array.from(decoded[key]), expected[key]);
          await assert.rejects(decodeEditBatch(bytes, {parentFaces:parentFaces-1}));
          await assert.rejects(decodeEditBatch(bytes, {parentFaces, signal:AbortSignal.abort()}));
          await decodeEditBatch(Uint8Array.from(bytes).buffer, {parentFaces});
        }
        for (const data of bad) await assert.rejects(decodeEditBatch(unaligned(data), {parentFaces}));
    """
    subprocess.run([node, "--input-type=module", "-e", script], check=True,
                   cwd=Path(__file__).resolve().parents[1], input=json.dumps(samples).encode(),
                   timeout=45)
