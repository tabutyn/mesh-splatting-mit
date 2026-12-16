from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from meshsplat.canopy import candidate_tiles, canopy_fraction


def _reader():
    buf = BytesIO()
    Image.new("RGB", (16, 16), (50, 87, 35)).save(buf, format="WEBP", lossless=True)
    data = buf.getvalue()
    texture = dict(width=16, height=16, bytes=len(data), offset=0, bundle=0,
                   sha256=sha256(data).hexdigest())
    rows = [
        dict(id=0, levels=[dict(texture=texture)]),
        dict(id=1, levels=[dict(texture=texture), dict(observedEdges=250)]),
        dict(id=2, levels=[{}, dict(texture=texture, observedEdges=5)]),
        dict(id=3, levels=[{}, dict(observedEdges=50)]),
    ]
    return SimpleNamespace(tiles=rows, bundles=[dict(bytes=len(data))], _range=lambda _: data)


def test_chart_hint_only_selects_eligible_surfaces():
    reader = _reader()
    assert list(candidate_tiles(reader)) == [1, 2]
    assert list(candidate_tiles(reader, minimum_observations=20)) == [1]
    assert list(candidate_tiles(reader, minimum_green=0)) == [1, 2, 3]
    for rgb in ((0, 0, 0), (237, 238, 241), (140, 122, 60), (12, 70, 210)):
        assert canopy_fraction(Image.new("RGB", (6, 4), rgb)) == 0.
    with pytest.raises(ValueError, match="threshold"):
        list(candidate_tiles(reader, minimum_green=1.2))


@pytest.mark.parametrize("key,value", [("width", 8192), ("height", 15), ("offset", 1),
                                      ("bytes", 0), ("sha256", "f"*64)])
def test_photo_hint_validates_range_and_content(key, value):
    reader = _reader()
    reader.tiles[1]["levels"][0]["texture"][key] = value
    with pytest.raises(ValueError, match="photo"):
        list(candidate_tiles(reader))
