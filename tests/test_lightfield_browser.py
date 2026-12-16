"""Check actual MVL1 files in the worker-compatible JavaScript decoder."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from meshsplat.lightfield import encode


def test_web_lighting_roundtrip(tmp_path):
    node = shutil.which("node")
    if not node or int(subprocess.check_output([node, "-p", "process.versions.node.split('.')[0]"])) < 22:
        pytest.skip("Node 22+ required for native Web APIs")
    rng = np.random.default_rng(881)
    count = 68013  # An unaligned index section and multiple inflate chunks.
    codes = rng.integers(0, 256, size=(count, 4), dtype=np.uint8)
    codes[:, 0] = (np.arange(count)//4 % 256).astype(np.uint8)
    codes[:, 2] = rng.integers(16, 217, count, dtype=np.uint8)
    sha = hashlib.sha256(b"another verified file").hexdigest()
    data = encode(sha, codes)
    assert data[8] & 1
    (tmp_path/"light.bin").write_bytes(data)
    (tmp_path/"codes.bin").write_bytes(codes.tobytes())
    (tmp_path/"field.json").write_text(json.dumps(dict(
        format="MVL1", bytes=len(data), vertices=count, baseSha256=sha,
        sha256=hashlib.sha256(data).hexdigest())), encoding="utf8")
    subprocess.run([node, Path(__file__).with_name("light-field.mjs"), tmp_path],
                   check=True, timeout=40)
