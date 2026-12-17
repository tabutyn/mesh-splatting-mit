"""Build a coarser photographic MVM3 parent and its verified MVH1 links."""

import argparse
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import struct

import numpy as np
from PIL import Image

from ._collapse import collapse
from ._parent_charts import read_charts, resample
from .ancestry import decode_links, encode_links, parent_mesh
from .base_charts import _extend
from .lod import _read_encoded
from .predict import CHARTS, VALENCE
from .valence import encode_geometry
from .webmesh import stream_index


def _photos(charts, quality, speed, threads):
    # Stay within the WebGL2 minimum 2048-pixel texture dimension.
    for start in range(0, len(charts), 512**2):
        chunk = charts[start:start+512**2]
        w = min(512, len(chunk))
        h = math.ceil(len(chunk)/w)
        body = np.zeros((h*w, 4, 4, 3), np.uint8)
        body[:len(chunk)] = chunk
        atlas = body.reshape(h, w, 4, 4, 3).swapaxes(1, 2).reshape(h*4, w*4, 3)
        image = Image.fromarray(_extend(atlas))
        buf = BytesIO()
        image.save(buf, "AVIF", quality=quality, speed=speed, max_threads=threads,
                   range="full", subsampling="4:4:4")
        yield dict(triangles=len(chunk), width=4*w, height=4*h, bytes=buf.tell(),
                   resolution=4, codec=CHARTS), buf.getvalue()


def build(source, parent_path, links_path, *, ratio=.125, preserve_boundary=False,
          quality=88, speed=6, threads=1, penalty=.025, area_weight=1.,
          min_cosine=.05, normalize=False, passes=0, exhaustive=False):
    """Create a parent on the same quantization grid. Return its source face IDs.

    The count is a target. Edges that would reverse the orientation of
    any triangle at any intermediate position remain in the parent.
    """
    source, parent_path, links_path = map(Path, (source, parent_path, links_path))
    if parent_path.exists() or links_path.exists() or parent_path.resolve() == links_path.resolve():
        raise FileExistsError("Use separate new parent and ancestry paths")
    if (not 0 < ratio <= 1 or not 1 <= quality <= 100 or not 0 <= speed <= 10
            or not 1 <= threads <= 64):
        raise ValueError("Invalid parent quality or target")
    Image.init()
    if "AVIF" not in Image.SAVE:
        raise ValueError("An AVIF-enabled Pillow is required for overview charts")
    h, q, faces, _, child_digest = _read_encoded(source)
    xyz = q * (np.asarray(h["extent"], float)/65535.)
    if not np.isfinite(xyz).all():
        raise ValueError("Invalid position transform")
    roots, live = collapse(xyz, faces, max(1, round(len(faces)*ratio)), penalty=penalty,
                           area_weight=area_weight, min_cosine=min_cosine, normalize=normalize,
                           preserve_boundary=preserve_boundary)
    parent, coarse, ids = parent_mesh(q, faces, roots)
    links = encode_links(q, faces, roots)
    if not np.array_equal(live, ids) or not np.array_equal(roots, decode_links(links, q, faces)):
        raise ValueError("Unstable parent reconstruction")
    charts = resample(xyz, faces, read_charts(source, len(faces)), roots, ids)
    del roots, live, xyz, faces, q
    geometry = encode_geometry(parent, coarse, passes=passes, exhaustive=exhaustive)
    layout, payloads = zip(*_photos(charts, quality, speed, threads))
    meta = dict(vertices=len(parent), triangles=len(coarse), min=h["min"], extent=h["extent"],
                geometryBytes=len(geometry), geometryCoding=VALENCE, pages=layout)
    header = json.dumps(meta, separators=(",", ":"), allow_nan=False).encode()
    for path in (parent_path, links_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    with parent_path.open("xb") as f:
        f.write(struct.pack("<4sI", b"MVM3", len(header)))
        f.write(header)
        f.write(geometry)
        for part in payloads:
            f.write(part)
    with links_path.open("xb") as f:
        f.write(links)
    index = stream_index(parent_path)
    descriptor = dict(format="MVH1", childSha256=child_digest, parentSha256=index["sha256"],
                      parentGeometrySha256=links[24:56].hex(), bytes=len(links),
                      sha256=hashlib.sha256(links).hexdigest(), url=links_path.name)
    return dict(format="MVM3", bytes=parent_path.stat().st_size, sha256=index["sha256"],
                vertices=len(parent), triangles=len(coarse), geometryBytes=len(geometry),
                ancestry=descriptor, stream=index), ids


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--links", required=True, type=Path)
    parser.add_argument("--preview", type=Path, help="Optional MVP1 vertex palette for early display")
    parser.add_argument("--ratio", type=float, default=.125)
    parser.add_argument("--preserve-boundary", action="store_true")
    parser.add_argument("--quality", type=int, default=88)
    parser.add_argument("--speed", type=int, default=6)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--passes", type=int, default=0, help="Extra triangle coding passes (0 to 32)")
    parser.add_argument("--exhaustive", action="store_true", help="Test all traversal and dictionary profiles")
    args = parser.parse_args(argv)
    result, _ = build(args.source, args.parent, args.links, ratio=args.ratio,
                      preserve_boundary=args.preserve_boundary, quality=args.quality,
                      speed=args.speed, threads=args.threads, passes=args.passes, exhaustive=args.exhaustive)
    if args.preview:
        from .preview import encode_preview
        result["preview"] = encode_preview(args.parent, args.preview)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
