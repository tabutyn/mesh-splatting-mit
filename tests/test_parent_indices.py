"""Exact reconstruction of correction batches from a canonical parent."""

from base64 import b64encode
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from meshsplat.edit_codec import EditBatch, decode_batch, encode_batch, inspect_batch


def corrections(seed, span, sparse=True):
    rng = np.random.default_rng(seed)
    n = 1539
    p = n*span
    remove = np.sort(rng.choice(p, n, replace=False)).astype(np.uint32)
    ids = rng.integers(0, 973, size=(n, 3), dtype=np.uint32)
    ids[:, 1] += 973
    ids[:, 2] += 1946
    _, first, inverse = np.unique(ids.ravel(), return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty(len(first), np.uint32)
    rank[order] = np.arange(len(first))
    faces = rank[inverse].reshape(-1, 3)
    parent = np.tile(np.arange(3, dtype=np.uint32), (p, 1))
    parent[remove] = ids
    uv = np.tile(np.array([[0, 0], [65535, 0], [0, 65535]], np.uint16), (n, 1, 1))
    corners = first[order]
    anchors = np.column_stack((remove[corners//3], uv.reshape(-1, 2)[corners]))
    delta = rng.integers(-4, 5, size=anchors.shape, dtype=np.int32)
    if sparse:
        delta[::3] = 0
    delta[-1, :2] = [-2147483648, 2147483647]
    batch = EditBatch(remove, anchors, delta, faces, remove.copy(), uv,
                      np.zeros_like(delta, np.uint8), np.zeros(n, np.uint8))
    return parent, batch


@pytest.mark.parametrize("span", [2, 80])
def test_inherit_round_trip_with_wrong_parent_and_topology_fallback(span):
    parent, batch = corrections(221, span)
    p = len(parent)
    packed = encode_batch(batch, parent_faces=p, parent_indices=parent)
    assert inspect_batch(packed)["uvCoding"] == "inherited"
    assert len(packed) < len(encode_batch(batch, parent_faces=p))
    with pytest.raises(ValueError, match="parent"):
        decode_batch(packed, parent_faces=p)
    different = parent.copy()
    different[batch.remove[0], 0] = 0xffffffff
    with pytest.raises(ValueError, match="parent"):
        decode_batch(packed, parent_faces=p, parent_indices=different)
    fallback = encode_batch(batch, parent_faces=p, parent_indices=different)
    assert inspect_batch(fallback)["uvCoding"] == "identity"
    for data in (packed, fallback):
        decoded = decode_batch(data, parent_faces=p, parent_indices=parent + 130000)
        for key, array in vars(batch).items():
            np.testing.assert_array_equal(array, getattr(decoded, key))


def test_inherited_browser_and_signed_extremes():
    node = shutil.which("node")
    if not node or int(subprocess.check_output([node,"-p","process.versions.node.split('.')[0]"])) < 22:
        pytest.skip("Node 22 required")
    parent, base = corrections(4402, 2)
    p = len(parent)
    cases = []
    for batch in [base, replace(base, delta=np.zeros_like(base.delta))]:
        data = encode_batch(batch, parent_faces=p, parent_indices=parent)
        assert data[6] == 3
        cases.append([b64encode(data).decode(), {k: x.ravel().tolist() for k, x in vars(batch).items()}])
    script = """
        import {decodeEditBatch} from './web/multiview-edit-codec.mjs';
        import {canonicalIndices} from './web/multiview-gpu.mjs';
        import assert from 'node:assert/strict';
        import {readFileSync} from 'node:fs';
        const {cases,parent,parentFaces} = JSON.parse(readFileSync(0));
        const data=new Uint32Array(4*parentFaces);
        for(let i=0;i<parent.length;i++)data[4*Math.floor(i/3)+i%3]=parent[i]|0xc0000000;
        const gpu={triangles:parentFaces,sourceTriangles:parentFaces,uniforms:{mvdRecords:{value:{image:{data}}}}};
        const parentIndices=canonicalIndices(gpu);
        assert.deepEqual(Array.from(parentIndices),parent);
        assert.throws(()=>canonicalIndices({...gpu,sourceTriangles:parentFaces+1}));
        for(const [encoded,expected] of cases) {
          const bytes=Buffer.from(encoded,'base64');
          const result=await decodeEditBatch(bytes,{parentFaces,parentIndices});
          for(const key in expected)assert.deepEqual(Array.from(result[key]),expected[key]);
          await assert.rejects(decodeEditBatch(bytes,{parentFaces}));
          await assert.rejects(decodeEditBatch(bytes,{parentFaces,parentIndices:new Uint32Array(3*parentFaces)}));
        }
    """
    samples = dict(cases=cases, parent=parent.ravel().tolist(), parentFaces=p)
    subprocess.run([node, "--input-type=module", "-e", script], check=True,
                   cwd=Path(__file__).resolve().parents[1], input=json.dumps(samples).encode(),
                   timeout=45)
