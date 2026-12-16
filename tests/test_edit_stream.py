"""Exercise a real MVM → MVD1 → MVD2 chain including the browser transport."""

from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image
import pytest

from meshsplat import Mesh
from meshsplat.bake_export import Surface
from meshsplat.edit_stream import (EditReader, apply_edits, refine_precision, split_precision,
                                  write_edits)
from meshsplat.lod import Reader, encode, main
from meshsplat.retopology import _adjacency, _cut, _split
from meshsplat.webmesh import pack


def _package(tmp_path):
    y, x = np.mgrid[0:6, 0:6]
    v = np.column_stack((x.ravel(), y.ravel(), (x*y).ravel()*.01))
    i = np.arange(len(v)).reshape(x.shape)[:-1, :-1].ravel()
    f = np.column_stack((i, i+1, i+6, i+6, i+1, i+7)).reshape(-1, 3)
    surface = Surface(Mesh(v, f), 4, [])
    surface.textures = [Image.new("RGB", (w, h), "green") for _, _, w, h in surface.charts()]
    base = tmp_path/"scene.mvm"
    transfer = pack(surface, base, predict=True)["stream"]

    def observe(level, endpoints, normals, *, ids):
        return np.full(len(ids), .01/level), np.ones(len(ids), bool)

    encode(base, tmp_path/"parent", observe, target=25)
    reader = Reader(base, tmp_path/"parent"/"manifest.json")
    patch = reader.decode(0)
    adj = _adjacency(patch.faces)
    f, e = np.argwhere(adj >= 0)[0]
    target = patch.vertices[patch.faces[f, [e, (e+1) % 3]]].mean(axis=0) + [0, 0, .037]
    split = _split(patch, f, e, adj[f, e], target, [11, 22, 33], .93, .002, None)
    cut = _cut(np.setdiff1d(np.arange(len(patch.faces)), split.remove)[-2:])
    descriptor = write_edits(reader, tmp_path/"edits", [(0, [cut, split])])
    return transfer, reader, patch, descriptor, split, cut


def test_edit_precision_and_welded_seams(tmp_path):
    _, parent, patch, descriptor, split, cut = _package(tmp_path)
    reader = EditReader(parent, tmp_path/"edits"/"manifest.json", descriptor)
    assert reader.verify()["batches"] == 2
    coarse = reader.decode(0, precision=False)
    final = reader.decode(0)
    assert len(final.vertices) == len(patch.vertices)+1
    assert len(final.faces) == len(patch.faces)
    assert np.array_equal(final.vertices[:-1], patch.vertices)
    assert np.array_equal(coarse.faces, final.faces)
    assert 0 < abs(coarse.vertices[-1, 2]-final.vertices[-1, 2]) <= .004001
    assert np.allclose(final.vertices, apply_edits(patch, [(split, .002), (cut, .002)]).vertices)
    assert np.array_equal(final.parents[-4:], patch.parents[split.sources])
    assert np.all((final.uv >= 0) & (final.uv <= 1))
    assert np.all(final.uv.sum(axis=2) <= 1.000001)
    assert np.array_equal(reader.decode(1).vertices, parent.decode(1).vertices)
    with pytest.raises(ValueError, match="repeated removal"):
        apply_edits(patch, [(split, .002), (split, .002)])
    with pytest.raises(ValueError, match="duplicate removal"):
        write_edits(parent, tmp_path/"conflict", [(0, [cut, split, cut])])


@pytest.mark.parametrize("method", ["auto", "gzip", "rans"])
def test_split_large_insertion_preserves_targets(tmp_path, method):
    _, parent, patch, _, split, _ = _package(tmp_path)
    rng = np.random.default_rng(8)
    n = 600
    batch = replace(split, remove=np.empty(0, np.uint32),
                    anchors=np.repeat(split.anchors[:1], n, axis=0),
                    delta=rng.integers(-100, 100, (n, 3), dtype=np.int32),
                    faces=np.arange(n, dtype=np.uint32).reshape(-1, 3),
                    sources=np.zeros(n//3, np.uint32), uv=np.zeros((n//3, 3, 2), np.uint16),
                    colors=rng.integers(256, size=(n, 3), dtype=np.uint8),
                    confidence=np.full(n//3, 205, np.uint8))
    output = tmp_path/"progressive"
    write_edits(parent, output, [(0, [batch])], method=method, range_limit=1024, bundle_limit=1100)
    reader = EditReader(parent, output/"manifest.json")
    assert reader.verify()["batches"] > 1
    assert all(f["bytes"] <= 1100 for f in reader.manifest["bundles"])
    assert np.array_equal(reader.decode(0).vertices, apply_edits(patch, [(batch, .002)]).vertices)


def test_precision_extremes_and_padding(tmp_path):
    *_, split, _ = _package(tmp_path)
    delta = split.delta.copy()
    delta[0] = [-(1 << 31), (1 << 31)-1, -3]
    coarse, low = split_precision(replace(split, delta=delta))
    assert np.array_equal(refine_precision(coarse, low).delta, delta)
    with pytest.raises(ValueError, match="precision padding"):
        refine_precision(coarse, low[:-1]+b"\xff")


def test_sparse_precision_checks_every_mask_and_signed_offset(tmp_path):
    from meshsplat.edit_stream import _sparse_precision

    *_, split, _ = _package(tmp_path)
    delta = np.full((267, 3), 8, np.int32)
    delta[2] = [2, -1, 3]
    delta[266] = [2, 0, -2]
    batch = replace(split, delta=delta)
    coarse, packed = split_precision(batch)
    compact = _sparse_precision(batch, coarse, packed)
    assert len(compact) < len(packed)//4
    decoded = refine_precision(coarse, compact, coding="sparse")
    assert np.array_equal(decoded.delta, delta)
    for bad in (compact[1:], compact+b"\xff", compact[:33]+b"\xff"+compact[34:]):
        with pytest.raises(ValueError, match="precision"):
            refine_precision(coarse, bad, coding="sparse")


def test_validate_parent_manifest_and_independent_ranges(tmp_path):
    _, parent, _, descriptor, _, _ = _package(tmp_path)
    path = tmp_path/"edits"/"manifest.json"
    doc = json.loads(path.read_bytes())
    reader = EditReader(parent, path, descriptor)
    data = path.parent/doc["bundles"][0]["url"]
    original = data.read_bytes()
    data.write_bytes(original[:-1]+bytes([original[-1] ^ 1]))
    # An unread tail must have no bearing on the first two coarse draws.
    assert len(list(reader.batches(0, precision=False))) == 2
    with pytest.raises(ValueError, match="digest"):
        reader.decode(0)
    with pytest.raises(ValueError, match="corrupt bundle"):
        reader.verify()
    data.write_bytes(original)
    path.write_bytes(path.read_bytes()+b" ")
    with pytest.raises(ValueError, match="index digest"):
        EditReader(parent, path, descriptor)
    for change in (
        lambda d: d.update(parentSha256="a"*64),
        lambda d: d["tiles"][0].update(parentFaces=9),
        lambda d: d["bundles"][0].update(url="../edits.bin"),
        lambda d: d["tiles"][0]["batches"][1].update(offset=0),
        lambda d: d["tiles"][0]["batches"][1]["fine"].update(step=.01),
    ):
        copy = json.loads(json.dumps(doc))
        change(copy)
        path.write_text(json.dumps(copy))
        with pytest.raises(ValueError, match="MVD2"):
            EditReader(parent, path)


def test_browser_authenticated_optional_stream(tmp_path):
    node = shutil.which("node")
    if not node or int(subprocess.check_output([node, "-p", "process.versions.node.split('.')[0]"])) < 22:
        pytest.skip("Node 22+ required")
    transfer, parent, _, descriptor, split, _ = _package(tmp_path)
    (tmp_path/"expected.json").write_text(json.dumps(dict(
        transfer=transfer, descriptor=descriptor, parent=parent.sha256,
        delta=split.delta.ravel().tolist())))
    subprocess.run([node, Path(__file__).with_name("edit-client.mjs"), tmp_path],
                   check=True, timeout=30)


def test_cli_verify(tmp_path, capsys):
    _package(tmp_path)
    main(["verify", str(tmp_path/"scene.mvm"), str(tmp_path/"parent"/"manifest.json"),
          "--edits", str(tmp_path/"edits"/"manifest.json")])
    assert json.loads(capsys.readouterr().out)["edits"]["batches"] == 2
