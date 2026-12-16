"""Paged edit metadata can be opened without reading any other tile's row."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from meshsplat.edit_codec import EditBatch
from meshsplat.edit_index import _directory, write_paged_index
from meshsplat.edit_stream import write_edits


def _fixture(path):
    parent = SimpleNamespace(base=SimpleNamespace(sha256="a"*64), sha256="b"*64,
                             tiles=[dict(edgeMeters=1, levels=[{}, dict(triangles=80,
                                    sha256=("%064x" % i))]) for i in range(6)])
    n = 64
    uv = np.broadcast_to(np.array([[0, 0], [65535, 0], [0, 65535]], np.uint16), (n, 3, 2))
    faces = np.arange(3*n, dtype=np.uint32).reshape(n, 3)
    ids = np.arange(n, dtype=np.uint32)
    anchors = np.column_stack((ids.repeat(3), uv.reshape(-1, 2)))
    delta = np.zeros((n*3, 3), np.int32)
    delta[3] = [1, 4, -9]
    batch = EditBatch(ids, anchors, delta, faces, ids, uv, np.zeros_like(delta, np.uint8),
                      np.zeros(n, np.uint8))
    write_edits(parent, path, [(i, [batch]) for i in (0, 2, 3, 5)],
                range_limit=256, bundle_limit=256)
    return path/"manifest.json"


def test_pack_and_verify(tmp_path):
    source = _fixture(tmp_path/"edits")
    original = source.read_bytes()
    descriptor = write_paged_index(source, rows_per_page=2)
    assert source.read_bytes() == original
    root = (source.parent/"index.json").read_bytes()
    assert descriptor["bytes"] == len(root)
    assert descriptor["sha256"] == hashlib.sha256(root).hexdigest()
    doc = json.loads(root)
    assert doc["layout"] == "pages-v1"
    assert [p[1] for p in doc["pages"]] == [2, 2]
    pages = (source.parent/"edit-pages.bin").read_bytes()
    assert len(pages) == doc["directory"]["bytes"] == sum(p[2] for p in doc["pages"])
    assert doc["directory"]["sha256"] == hashlib.sha256(pages).hexdigest()
    with pytest.raises(FileExistsError):
        write_paged_index(source)
    out = tmp_path/"published"
    assert write_paged_index(source, out, rows_per_page=2) == descriptor
    for file in out.iterdir():
        assert file.read_bytes() == (source.parent/file.name).read_bytes()
    assert not (out/"manifest.json").exists()
    file = source.parent/doc["bundles"][0]["url"]
    file.write_bytes(b"!"*file.stat().st_size)
    with pytest.raises(ValueError):
        write_paged_index(source, tmp_path/"bad")


def test_directory_size_and_safety(tmp_path):
    source = _fixture(tmp_path/"edits")
    doc = json.loads(source.read_bytes())
    template = doc["tiles"][0]
    total = 0
    doc["tiles"] = []
    for i in range(1075):
        tile = json.loads(json.dumps(template))
        tile["id"] = i
        r = tile["batches"][0]
        for record in (r, r["fine"]):
            record.update(bundle=0, offset=total)
            total += record["bytes"]
        doc["tiles"].append(tile)
    doc["bundles"] = [dict(doc["bundles"][0], bytes=total)]
    root, pages = _directory(doc, 16)
    assert len(root) < 12000 and len(pages) > len(root)
    assert max(row[2] for row in json.loads(root)["pages"]) < 32768
    doc["tiles"][-1]["batches"][0]["offset"] -= 1
    with pytest.raises(ValueError):
        _directory(doc, 16)
    with pytest.raises(ValueError):
        write_paged_index(source, rows_per_page=0)


def test_browser_pages(tmp_path):
    node = shutil.which("node")
    if not node or int(subprocess.check_output([node, "-p", "process.versions.node.split('.')[0]"])) < 22:
        pytest.skip("Node 22+ required")
    source = _fixture(tmp_path/"edits")
    descriptor = write_paged_index(source, rows_per_page=2)
    (source.parent/"descriptor.json").write_text(json.dumps(descriptor))
    script = Path(__file__).with_name("edit-pages.mjs")
    subprocess.run([node, script, source.parent], check=True, timeout=30)
