"""Independent range coding with the full signed alphabet and irregular runs."""

from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np
import pytest

from meshsplat._edge_range import decode, encode


@pytest.mark.parametrize("count", [1, 7412, 37001])
def test_edge_range_roundtrip_and_truncation(tmp_path, count):
    rng = np.random.default_rng(count)
    indices = rng.integers(0, 256, size=count//5, dtype=np.uint8)
    codes = rng.integers(-127, 128, size=count, dtype=np.int8)
    codes[rng.random(count) < .76] = 0
    raw = struct.pack("<4s5I", b"MVD1", 1, 24, 3000, count, len(indices))
    raw += indices.tobytes() + codes.tobytes()
    packed = encode(raw)
    assert decode(packed, len(raw)) == raw
    assert encode(raw) == packed
    for blob in (packed[:23], packed[:-1], packed+b"\0", packed[:19]+b"\1"+packed[20:]):
        with pytest.raises(ValueError):
            decode(blob, len(raw))
    with pytest.raises(ValueError):
        encode(raw[:-1]+b"\x80")
    if shutil.which("node"):
        (tmp_path/"data.mvr").write_bytes(packed)
        (tmp_path/"data.raw").write_bytes(raw)
        subprocess.run(["node", Path(__file__).with_name("edge-range.mjs"), tmp_path],
                       check=True, timeout=30)
