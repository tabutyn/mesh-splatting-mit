"""The same compressed bundles must yield matching render data in JavaScript."""

import gzip
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np
from PIL import Image
import pytest

from meshsplat import Mesh
from meshsplat.bake_export import Surface
from meshsplat.lod import Reader, encode, read_base
from meshsplat.lod_patch import Split, base_patch
from meshsplat.webmesh import pack


def test_progressive_detail_transfers():
    if not shutil.which("node"):
        pytest.skip("Node is unavailable")
    subprocess.run(["node", Path(__file__).with_name("detail-stream.mjs")], check=True, timeout=20)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _photo(root, manifest, tile, *, alias):
    # Include actual extended (alpha) and lossless WebP files, and exercise
    # a fine geometry level which deliberately reuses a coarse photo.
    for i, record in enumerate(tile["levels"]):
        if i and alias:
            record["texture"] = tile["levels"][0]["texture"]
            continue
        r = (5, 9)[i]
        cols = 12
        rows = (tile["baseTriangles"] + cols - 1)//cols
        size = (cols*(r+2), rows*(r+2))
        path = root/f"photo-{i}.bin"
        image = Image.new("RGBA", size, (23, 89, 51, 192))
        image.save(path, format="WEBP", lossless=bool(i))
        metadata = dict(bytes=path.stat().st_size, sha256=digest(path.read_bytes()))
        record["texture"] = dict(bundle=len(manifest["bundles"]), offset=0,
                                 width=size[0], height=size[1], resolution=r, **metadata)
        manifest["bundles"].append(dict(url=path.name, **metadata))


def _uv_digest(patch, page, parent_ids=None):
    r, w, h = (page[k] for k in ("resolution", "width", "height"))
    columns = w//(r+2)
    chart = patch.parents if parent_ids is None else parent_ids[patch.parents]
    start = np.column_stack((chart % columns, chart // columns))*(r+2)
    xy = start[:, None] + 1.5 + patch.uv*(r-1)
    grid = xy*4 if parent_ids is None else xy*[65535/w, 65535/h]
    return digest(np.floor(grid+.5).astype("<u2").tobytes())


def _unsafe_patch(root):
    # A small displacement can pass the length cap yet invert a thin child.
    v = [[0, 0, 0], [1, 0, 0], [0, .05, 0], [0, -.05, 1]]
    surface = Surface(Mesh(v, [[0, 1, 2], [1, 0, 3]]), 4, [Image.new("RGB", (12, 6))])
    path = root/"thin.mvm"
    transfer = pack(surface, path)["stream"]
    base = read_base(path)
    split = Split(base_patch(base, np.arange(2)))
    patch = split.reconstruct(np.array([10], np.int8), .01)
    bounds = np.r_[patch.vertices.min(0), patch.vertices.max(0)].tolist()
    raw = struct.pack("<4sIIIII", b"MVD1", 1, 0, 2, 1, 2) + bytes([0, 0, 10])
    data = gzip.compress(raw, mtime=0)
    (root/"thin.bin").write_bytes(data)
    info = dict(bytes=len(data), sha256=digest(data))
    level = dict(step=.01, rawBytes=len(raw), offset=0, bundle=0, edges=1, triangles=4,
                 movedEdges=1, observedEdges=1, guardedEdges=0, **info)
    tile = dict(id=0, page=0, baseTriangles=2, levels=[level], edgeMeters=.3, bounds=bounds)
    manifest = dict(format="MVD1", baseSha256=base.sha256, baseTriangles=2, target=2,
                    bundles=[dict(url="thin.bin", **info)], tiles=[tile])
    index = root/"thin.json"
    index.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="invert"):
        Reader(path, index).decode(0)
    return dict(transfer=transfer, index=manifest)


@pytest.mark.parametrize("predict", [False, True])
def test_portable_decoder(tmp_path, predict):
    node = shutil.which("node")
    if not node or int(subprocess.check_output([node, "-p", "process.versions.node.split('.')[0]"])) < 22:
        pytest.skip("Node 22+ required for native Web APIs")
    n = 19
    y, x = np.mgrid[:n, :n]
    v = np.column_stack((x.ravel(), y.ravel(), (y*x).ravel()/100))
    if predict:
        # Exercise a predictor reset, a short last block and an unaligned
        # triangle buffer. Only the first grid has faces.
        v = np.vstack([v, np.zeros((65539-len(v), 3))])
    a = np.arange(n*n).reshape(n, n)[:-1, :-1].ravel()
    f = np.column_stack((a, a+1, a+n, a+n, a+1, a+n+1)).reshape(-1, 3)
    surface = Surface(Mesh(v, f), 4, [])
    surface.textures = [Image.new("RGB", (w, h), "brown") for _, _, w, h in surface.charts()]
    path = tmp_path/"scene.mvm"
    info = pack(surface, path, limit=96, predict=predict)

    def observe(level, endpoints, normals, *, ids):
        delta = np.zeros(len(ids))
        # Keep a linear parent where only the quarter points have evidence.
        if not predict or level == 2:
            delta[::17 if level == 2 else 2] = .03/level
        return delta, np.ones(len(ids), bool)

    root = tmp_path/"detail"
    data = encode(path, root, observe, target=200)
    manifest = root/"manifest.json"
    tile = next(t for t in data["tiles"] if t["page"] > 0 and len(t["levels"]) == 2)
    _photo(root, data, tile, alias=predict)
    manifest.write_text(json.dumps(data), encoding="utf-8")
    reader = Reader(path, manifest)
    q = np.rint((v-info["min"])*65535/info["extent"]).astype("<u2")
    indexed = digest(q.tobytes()+f.astype("<u4").tobytes())
    levels = []
    for level, patch in reader.refinements(tile["id"]):
        parent = reader.decode(tile["id"], level=level-1)
        split = Split(parent)
        linear = split.reconstruct(np.zeros(len(split.ids), np.int8), 0.)
        np.testing.assert_array_equal(linear.faces, patch.faces)
        coarse = (linear.vertices[linear.faces]-info["min"])/info["extent"]
        (root/f"parent-{level}.f32").write_bytes(coarse.astype("<f4").tobytes())
        positions = (patch.vertices[patch.faces]-info["min"])/info["extent"]
        parents = patch.face_ids-reader.base.starts[tile["page"]]
        texture = tile["levels"][level-1]["texture"]
        fallback = tile["levels"][0]["texture"] if level == 2 and not predict else None
        levels.append(dict(normalized=digest(positions.astype("<f4").tobytes()),
                           uv=_uv_digest(patch, reader.base.pages[tile["page"]], parents),
                           detail=_uv_digest(patch, texture),
                           fallback=_uv_digest(patch, fallback) if fallback else None,
                           parents=digest(parents.astype("<u4").tobytes())))
    expected = dict(transfer=info["stream"], indexed=indexed, id=tile["id"], levels=levels,
                    unsafe=_unsafe_patch(root),
                    chunk=103 if predict else 13,
                    manifest=dict(bytes=manifest.stat().st_size, sha256=digest(manifest.read_bytes())))
    (root/"expected.json").write_text(json.dumps(expected))
    shutil.copyfile(path, root/path.name)
    subprocess.run([node, Path(__file__).with_name("stream-client.mjs"), root],
                   check=True, timeout=30)
