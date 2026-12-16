from io import BytesIO
import json
from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np
from PIL import Image
import pytest

from meshsplat import Mesh, Model
from meshsplat.bake_export import Surface
from meshsplat.overview import encode_overview
from meshsplat.progressive import _support, load, pack
from meshsplat.webmesh import pack as webmesh

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node required for JS compatibility")


def check(path, step, base, coarse, **extra):
    m = load(path)
    r = m.residual.shape[1]

    def codes(limit):
        a = load(path, max_bytes=limit).residual
        if not a.size:
            a = np.zeros_like(m.residual)
        return np.rint(a[:, _support(r)] / step).astype(int).ravel().tolist()

    ref = dict(positions=m.mesh.vertices.ravel().tolist(), indices=m.mesh.faces.ravel().tolist(),
               coefficients=m.coefficients.ravel().tolist(), base=base, coarse=coarse,
               low=codes(coarse), full=codes(None), **extra)
    expected = path.with_suffix(".json")
    expected.write_text(json.dumps(ref), encoding="utf8")
    subprocess.run(["node", Path(__file__).with_name("progressive-client.mjs"), path, expected],
                   check=True, timeout=30)


def mesh():
    return Mesh([[-1, 1, 0], [3, 0, 0], [1, 2, 0], [0, 3, 0], [5, 5, 0]],
                [[0, 1, 2], [0, 2, 3], [3, 2, 4]])


@pytest.mark.parametrize("terms,r,bits", [(1, 0, 1), (1, 2, 1), (4, 5, 3), (4, 8, 8)])
def test_python_and_browser_match(tmp_path, terms, r, bits):
    rng = np.random.default_rng(3)
    model = Model(mesh(), rng.normal(size=(5, terms, 3)), rng.normal(size=(3, r, r, 3)), [0, 0, 0])
    path = tmp_path / "stream.msp"
    layout = pack(model, path, block=2, bits=bits)
    check(path, 1/2048, layout.base_bytes, layout.coarse_bytes)


@pytest.mark.parametrize("step", [1, 4])
def test_overview_preserves_source_grid_and_reachable_texels(tmp_path, step):
    atlas = np.random.default_rng(12).integers(0, 256, (12, 12, 3), dtype=np.uint8)
    src, path = tmp_path / "stage.mvm", tmp_path / "overview.msp"
    webmesh(Surface(mesh(), 4, [Image.fromarray(atlas)]), src, limit=6, predict=True)
    desc = encode_overview(src, path, range_bytes=64, color_step=step)
    assert sum(row["bytes"] for row in desc["ranges"]) == desc["bytes"]
    with src.open("rb") as f:
        _, length = struct.unpack("<4sI", f.read(8))
        header = json.loads(f.read(length))
        f.seek(header["geometryBytes"], 1)
        rgb = []
        for page in header["pages"]:
            im = Image.open(BytesIO(f.read(page["bytes"]))).convert("RGB")
            rgb.append(np.asarray(im)[1:5, 1:5].reshape(-1, 3).tolist())
    check(path, step/255, desc["baseBytes"], desc["coarseBytes"], overview=desc, rgb=rgb,
          tolerance=step//2)
