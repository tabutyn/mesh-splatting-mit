"""Test every overview link and intermediate triangle on a nonplanar grid."""

import gzip
import json
from pathlib import Path
import runpy
import shutil
import subprocess

import numpy as np
from PIL import Image
import pytest

from meshsplat import Mesh
from meshsplat._collapse import collapse, _oriented
from meshsplat.ancestry import _pack_fan, _unpack_fan, decode_links, encode_links, parent_mesh
from meshsplat.bake_export import Surface
from meshsplat.compact import compact
from meshsplat.hierarchy import build
from meshsplat.lod import _read_encoded
from meshsplat.preview import _palette, encode_preview
from meshsplat.webmesh import pack


def _sample(n):
    y, x = np.mgrid[:n, :n]
    q = np.stack((x*173, y*83, 1000+np.round(55*np.sin(x/3+y/7))), axis=-1)
    a = np.arange(n*n, dtype="<u4").reshape(n, n)[:-1, :-1].ravel()
    f = np.stack((a, a+1, a+n, a+n, a+1, a+n+1), axis=1).reshape(-1, 3)
    return q.astype("<u2").reshape(-1, 3), f


def test_continuous_constraint_catches_a_fold_between_valid_endpoints():
    # A positive face area at both ends can conceal two sign changes.
    p = np.array([[0., 0., 0.], [1, 0, 0], [0, 1, 0],
                  [0, 0, 0], [-2, 0, 0], [0, -.5, 0]])
    assert not _oriented(p, np.arange(3), 3, 4, 5, 0.)
    assert _oriented(p, np.arange(3), 0, 0, 2, 0.)


def test_fan_symbols_gzip_compatibility_and_strict_framing():
    # Model both regular fans and overflow words, including byte 255.
    rng = np.random.default_rng(1234)
    raw = rng.integers(0, 7, 19000, dtype=np.uint8).tobytes()+bytes(range(256))
    encoded = _pack_fan(raw)
    assert encoded.startswith(b"FAN1")
    assert _unpack_fan(encoded, len(raw)) == raw
    assert _unpack_fan(gzip.compress(raw), len(raw)) == raw
    for pos in (4, 6, 9, 14, len(encoded)-3):
        bad = bytearray(encoded)
        bad[pos] ^= 127
        with pytest.raises(ValueError):
            _unpack_fan(bytes(bad), len(raw))
    for bad in (encoded[:8], encoded[:-1], encoded+b"!", b""):
        with pytest.raises(ValueError):
            _unpack_fan(bad, len(raw))


def test_no_cross_component_links_and_boundary_preservation():
    q, faces = _sample(9)
    # Identical positions on two disconnected surface components.
    vertices = np.concatenate((q, q))
    both = np.concatenate((faces, faces+len(q)))
    roots, ids = collapse(vertices.astype(float), both, 96, preserve_boundary=True)
    assert (roots[:len(q)] < len(q)).all() and (roots[len(q):] >= len(q)).all()
    retained = np.arange(81).reshape(9, 9)
    border = np.r_[retained[[0,-1]].ravel(), retained[:,[0,-1]].ravel()]
    np.testing.assert_array_equal(roots[border], border)
    links = encode_links(vertices, both, roots)
    np.testing.assert_array_equal(decode_links(links, vertices, both), roots)
    assert len(ids) < len(both)
    corrupt = bytearray(links)
    corrupt[26] ^= 1
    for data in (links[:51], links[:-1], links+b"x", corrupt):
        with pytest.raises(ValueError):
            decode_links(data, vertices, both)
    with pytest.raises(ValueError, match="Disconnected"):
        disconnected = np.arange(len(roots), dtype=np.int32)
        disconnected[len(q)] = 0
        encode_links(vertices, both, disconnected)


def test_parent_matches_exact_morph_endpoint(tmp_path):
    Image.init()
    if "AVIF" not in Image.SAVE:
        pytest.skip("AVIF requires stream extra")
    q, f = _sample(19)
    surface = Surface(Mesh(q, f), 4, [])
    for _, _, w, h in surface.charts():
        surface.textures.append(Image.new("RGB", (w, h), (64, 128, 192)))
    child, parent, links = [tmp_path/s for s in ("child.mvm", "parent.mvm", "links.bin")]
    pack(surface, child, predict=True)
    info, original = build(child, parent, links, ratio=.24, speed=9)
    h, xyz, faces, _, _ = _read_encoded(child)
    ph, p, pf, _, _ = _read_encoded(parent)
    assert ph["extent"] == h["extent"] and ph["min"] == h["min"]
    roots = decode_links(links.read_bytes(), xyz, faces)
    coarse, triangles, ids = parent_mesh(xyz, faces, roots)
    for a, b in ((p, coarse), (pf, triangles), (ids, original),
                 (xyz[roots][faces[ids]], p[pf])):
        np.testing.assert_array_equal(a, b)
    assert 0 < len(pf) < len(faces)
    full = xyz.astype(float)*h["extent"]/65535.

    def normals(points):
        a, b, c = points[faces].transpose(1, 0, 2)
        return np.cross(b-a, c-a)

    reference = normals(full)
    for phase in np.linspace(.01, 1., 73):
        value = normals((1-phase)*full[roots]+phase*full)
        assert ((value * reference).sum(axis=1) > 0).all()
    preview = encode_preview(parent, tmp_path/"colors.bin")
    assert preview["bytes"] == info["bytes"] + preview["colors"]["bytes"]
    with pytest.raises(ValueError):
        encode_preview(child, tmp_path/"old.bin")
    with pytest.raises(ValueError):
        encode_preview(parent, tmp_path/"overflow.bin", colors=257)
    refinement = tmp_path/"finer.mvm"
    finer = compact(child, refinement, parent=parent, links=links, passes=2)
    assert finer["inheritedVertices"] == len(p)
    assert finer["ancestry"]["bytes"] == links.stat().st_size
    updated, vx, fx, _, _ = _read_encoded(refinement)
    assert updated["inheritance"]["linksSha256"] == info["ancestry"]["sha256"]
    # Allowlisted inspector URLs must use the child's final hash and the
    # independently verified parent. Header strings cannot add local files.
    resources = runpy.run_path(str(Path(__file__).parents[1]/"examples"/"inspect_mesh.py"))["resources"]
    for name in ("three.module.js", "three.core.js"):
        (tmp_path/name).write_text("// fixture")
    manifest = tmp_path/"index.json"
    manifest.write_text(json.dumps(dict(format="MVD1", baseSha256=finer["sha256"], bundles=[])))
    with pytest.raises(ValueError, match="both --parent"):
        resources(refinement, manifest, tmp_path)
    files = resources(refinement, manifest, tmp_path, parent_mesh=parent, links=links)
    cfg = json.loads(files["config.json"])["hierarchy"]
    assert cfg["parent"]["sha256"] == cfg["stream"]["sha256"] == info["sha256"]
    assert cfg["child"]["sha256"] == cfg["links"]["childSha256"] == finer["sha256"]
    assert files["ancestry.bin"] == links.read_bytes() and files["parent.mvm"] == parent
    np.testing.assert_array_equal(vx, xyz)
    np.testing.assert_array_equal(fx, faces)
    compact(refinement, tmp_path/"flattened.mvm")
    assert "inheritance" not in _read_encoded(tmp_path/"flattened.mvm")[0]
    with pytest.raises(ValueError):
        compact(child, tmp_path/"bad.mvm", parent=parent)
    with pytest.raises(ValueError):
        compact(child, tmp_path/"bad.mvm", parent=child, links=links)
    with pytest.raises(ValueError):
        _read_encoded(refinement, _standalone=True)
    if shutil.which("node"):
        desc = info["ancestry"]
        raw_fan = np.random.default_rng(12).integers(0, 8, 19000, dtype=np.uint8).tobytes()
        (tmp_path/"unpacked-fan.bin").write_bytes(raw_fan)
        (tmp_path/"encoded-fan.bin").write_bytes(_pack_fan(raw_fan))
        (tmp_path/"meta.json").write_text(json.dumps(dict(descriptor=desc, preview=preview, finer=finer,
            child=dict(vertices=len(xyz), triangles=len(faces), sha256=desc["childSha256"]),
            parent=info)))
        (tmp_path/"source.bin").write_bytes(xyz.tobytes()+faces.tobytes())
        (tmp_path/"endpoint.bin").write_bytes(xyz[roots][faces].tobytes())
        (tmp_path/"parent-xyz.bin").write_bytes(p[pf].tobytes())
        rng = np.random.default_rng(21)
        for count, n in [(1, 7), (5, 93), (17, 22003), (256, 777)]:
            rgb = rng.integers(0, 256, (count, 3), dtype=np.uint8)
            colors = rgb[np.arange(n) % count]
            (tmp_path/f"colors-{count}.bin").write_bytes(_palette(colors, count))
            (tmp_path/f"raw-{count}.bin").write_bytes(colors.tobytes())
        subprocess.run(["node", Path(__file__).with_name("ancestry.mjs"), tmp_path],
                       check=True, timeout=30)
    links.write_bytes(b"broken")
    with pytest.raises(ValueError):
        _read_encoded(refinement)
