import json
import zlib

import numpy as np
import pytest

from meshsplat import Camera, Mesh, Model, View, render
from meshsplat.cli import main
from meshsplat.progressive import (
    DEFAULT_STEP, Reader, _ENTRY, _HEADER, _inflate, _unpack_fine, pack,
)
from meshsplat.render import shade


def surface(r=5, terms=4):
    camera = Camera(24, 24, 12, 12, 12, 12, np.eye(3), [0, 0, 1])
    mesh = Mesh([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]],
                [[0, 1, 2], [0, 2, 3]])
    rng = np.random.default_rng(432)
    coeff = rng.uniform(-0.12, 0.12, size=(4, terms, 3))
    coeff[:, 0] += 0.5
    residual = rng.uniform(-0.2, 0.2, size=(2, r, r, 3))
    return Model(mesh, coeff, residual, [0.1, 0.2, 0.3]), camera


@pytest.mark.parametrize("bits", [1, 3, 6, 8])
@pytest.mark.parametrize("r,terms", [(0, 1), (2, 4), (5, 1), (8, 4)])
def test_geometry_exact_and_render_error_bounded(tmp_path, r, terms, bits):
    model, camera = surface(r, terms)
    path = tmp_path / "surface.msp"
    layout = pack(model, path, block=1, bits=bits)
    restored = Model.load(path)
    np.testing.assert_array_equal(model.mesh.vertices, restored.mesh.vertices)
    np.testing.assert_array_equal(model.mesh.faces, restored.mesh.faces)
    np.testing.assert_array_equal(model.background, restored.background)
    np.testing.assert_allclose(model.coefficients, restored.coefficients, atol=DEFAULT_STEP/2, rtol=0)
    assert layout.total_bytes == path.stat().st_size
    if r:
        y, x = np.indices((r, r))
        valid = x + y <= r
        np.testing.assert_array_equal(restored.residual[:, ~valid], 0)
        np.testing.assert_allclose(restored.residual[:, valid], model.residual[:, valid],
                                   atol=DEFAULT_STEP/2, rtol=0)
    else:
        assert layout.total_bytes == layout.coarse_bytes == layout.base_bytes
    bound = (2 + np.sqrt(3)) * DEFAULT_STEP / 2
    np.testing.assert_allclose(render(model, camera), render(restored, camera), atol=bound, rtol=0)
    other = tmp_path / "again.msp"
    assert pack(model, other, block=1, bits=bits) == layout
    assert path.read_bytes() == other.read_bytes()


def test_preserve_apron_and_ignore_unreachable_square(tmp_path):
    model, _ = surface(4, 1)
    model.residual[:] = 0
    model.residual[0, 2, 2] = 0.25  # contributes one quarter at the diagonal midpoint
    model.residual[0, 3, 3] = 1000
    path = tmp_path / "apron.msp"
    layout = pack(model, path, block=1)
    assert (layout.coarse_packets, layout.fine_packets) == (1, 0)
    restored = Model.load(path)
    bary = np.array([[0., 0.5, 0.5]])
    face = np.array([0])
    base = Model.load(path, max_bytes=layout.base_bytes)
    np.testing.assert_allclose(shade(restored, face, bary) - shade(base, face, bary), 0.0625)
    np.testing.assert_array_equal(restored.residual[0, 3, 3], 0)


def test_reads_contiguous_ranges_once_and_can_resume(tmp_path):
    model, _ = surface()
    path = tmp_path / "partial.msp"
    layout = pack(model, path, block=1)
    payload = path.read_bytes()
    consumed = 0
    budget = layout.base_bytes

    def read(start, length):
        nonlocal consumed
        assert start == consumed and start + length <= budget
        consumed += length
        return payload[start:consumed]

    reader = Reader(read, len(payload))
    assert reader.layout == layout and reader.bytes_read == consumed == budget
    base = reader.model
    assert not base.residual.size
    first = _ENTRY.unpack_from(payload, _HEADER.size)[1]
    for budget in (layout.base_bytes + first - 1, layout.base_bytes + first, layout.coarse_bytes,
                   layout.total_bytes - 1, layout.total_bytes):
        assert reader.advance(budget) is base
        assert reader.bytes_read == consumed <= budget
        expected = Model.load(path, max_bytes=budget)
        np.testing.assert_array_equal(base.residual, expected.residual)
        if budget == layout.base_bytes + first - 1:
            assert consumed == layout.base_bytes
        if budget == layout.coarse_bytes:
            assert consumed == budget
            np.testing.assert_array_equal(base.residual * 32, np.rint(base.residual * 32))
    assert consumed == len(payload)
    with pytest.raises(ValueError, match="rewind"):
        reader.advance(layout.base_bytes)
    consumed = 0
    budget = layout.base_bytes
    capped = Reader(read, len(payload), max_bytes=budget)
    assert not capped.advance().residual.size and consumed == budget
    with pytest.raises(ValueError, match="at least"):
        Model.load(path, max_bytes=budget-1)
    with pytest.raises(ValueError, match="Insufficient"):
        Model.load(path, max_bytes=1)


def test_masked_visible_gain_beats_face_order_at_same_budget(tmp_path):
    model, cam = surface(4, 1)
    model.residual[:] = 0.125
    y, x = np.indices((24, 24))
    mask = x < y
    image = render(model, cam)
    view = View("camera", cam, image, mask)
    index, ranked = tmp_path / "index.msp", tmp_path / "ranked.msp"
    layout = pack(model, index, order="index", block=1)
    assert pack(model, ranked, views=[view], block=1) == layout
    budget = (layout.base_bytes + layout.total_bytes) // 2
    early = render(Model.load(ranked, max_bytes=budget), cam)
    other = render(Model.load(index, max_bytes=budget), cam)
    assert np.abs(early[mask] - image[mask]).max() < 0.001
    assert np.abs(other[mask] - image[mask]).min() > 0.12
    np.testing.assert_array_equal(render(Model.load(index), cam), render(Model.load(ranked), cam))
    view.mask[:] = False
    with pytest.raises(ValueError, match="training pixels"):
        pack(model, ranked, views=[view])


@pytest.mark.parametrize("bits", range(1, 9))
def test_fine_only_blocks_signed_endpoints_and_partial_last_block(tmp_path, bits):
    model, _ = surface(3)
    model.residual[:] = 0
    half = 1 << (bits - 1)
    model.residual[1, 0, 0] = np.array([-half, 0, half - 1]) * DEFAULT_STEP
    path = tmp_path / "fine.msp"
    layout = pack(model, path, bits=bits, block=3)
    assert layout.base_bytes == layout.coarse_bytes < layout.total_bytes
    np.testing.assert_array_equal(Model.load(path).residual, model.residual)


def test_reject_corrupt_directory_lengths_and_payloads(tmp_path):
    path = tmp_path / "input.msp"
    layout = pack(surface()[0], path, block=1)
    raw = path.read_bytes()

    def reader(b, **kwargs):
        return Reader(lambda start, n: b[start:start+n], len(b), **kwargs)

    with pytest.raises(ValueError, match="memory"):
        reader(raw, max_decoded_bytes=64)
    with pytest.raises(ValueError, match="length"):
        reader(raw + b"!")
    with pytest.raises(ValueError, match="length"):
        reader(raw[:-1])
    with pytest.raises(ValueError, match="Short"):
        Reader(lambda start, n: raw[start:start+n-1], len(raw))
    for pos in (0, _HEADER.size, layout.base_bytes-1):
        bad = bytearray(raw)
        bad[pos] ^= 1
        with pytest.raises(ValueError, match="header|checksum"):
            reader(bad)
    # Recompute CRC to exercise structural validation, independently of integrity checks.
    bad = bytearray(raw)
    i = _HEADER.size
    bad[i+8:i+12] = bad[i:i+4]
    crc = zlib.crc32(bad[i:layout.base_bytes], zlib.crc32(bad[:i-4]))
    bad[i-4:i] = crc.to_bytes(4, "little")
    with pytest.raises(ValueError, match="duplicate"):
        reader(bad)
    bad = bytearray(raw)
    bad[-1] ^= 1
    partial = reader(bad)
    partial.advance(len(raw)-1)
    before = partial.model.residual.copy()
    with pytest.raises(ValueError, match="compressed"):
        partial.advance()
    np.testing.assert_array_equal(partial.model.residual, before)
    bad[-1] ^= 1
    np.testing.assert_array_equal(partial.advance().residual, Model.load(path).residual)
    for data in (zlib.compress(b"xy") + b"extra", zlib.compress(bytes(10000)), zlib.compress(b"x")):
        with pytest.raises(ValueError):
            _inflate(data, 2)
    with pytest.raises(ValueError, match="padding"):
        _unpack_fine(zlib.compress(b"\x01"), 3, 1)


@pytest.mark.parametrize("kwargs", [dict(step=float("nan")), dict(step=0), dict(step=1e-12),
                                    dict(block=0), dict(bits=9), dict(bits=0)])
def test_invalid_encoder_options(tmp_path, kwargs):
    with pytest.raises(ValueError):
        pack(surface()[0], tmp_path / "invalid.msp", **kwargs)


def test_cli_excludes_held_out_image_and_honors_budget(tmp_path, capsys):
    model, _ = surface(3)
    checkpoint = tmp_path / "model.npz"
    checkpoint_path = str(checkpoint)
    model.save(checkpoint)
    with pytest.raises(ValueError, match="budgets"):
        Model.load(checkpoint, max_bytes=120)
    scene = tmp_path / "scene"
    sparse = scene / "sparse" / "0"
    sparse.mkdir(parents=True)
    (sparse / "cameras.txt").write_text("1 PINHOLE 24 24 12 12 12 12\n")
    (sparse / "images.txt").write_text(
        "1 1 0 0 0 0 0 1 1 a.png\n\n2 1 0 0 0 0 0 1 1 b.png\n\n")
    # Only the training image exists. Packing and rendering must never open b.png.
    from meshsplat.assets import save_image
    save_image(scene / "images" / "a.png", np.full((24, 24, 3), 0.5))
    path = str(tmp_path / "packed.msp")
    main(["pack", checkpoint_path, "--out", path, "--scene", str(scene), "--holdout", "2"])
    result = json.loads(capsys.readouterr().out)
    assert result["training_views"] == 1 and result["input_bytes"] == checkpoint.stat().st_size
    budget = str(result["base_bytes"])
    main(["render", path, str(scene), "--image", "b.png", "--max-bytes", budget,
          "--out", str(tmp_path / "base.png")])
    main(["export", path, "--out", str(tmp_path / "mesh.obj")])
    assert all((tmp_path / p).is_file() for p in ["base.png", "mesh.obj", "mesh.png"])
    with pytest.raises(SystemExit):
        main(["pack", checkpoint_path, "--out", path, "--holdout", "2"])


def test_many_packets_share_one_transport_request(tmp_path):
    model, _ = surface()
    path = tmp_path / "batch.msp"
    layout = pack(model, path, block=1)
    data = path.read_bytes()
    calls = []

    def read(start, n):
        calls.append((start, n))
        return data[start:start+n]

    reader = Reader(read, len(data))
    assert len(calls) == 2
    reader.advance()
    assert layout.coarse_packets + layout.fine_packets == 4
    assert calls[2:] == [(layout.base_bytes, len(data) - layout.base_bytes)]
