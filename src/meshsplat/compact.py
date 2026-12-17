"""Re-encode a web base without rerounding vertices or changing chart IDs."""

import argparse
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryFile

from .base_charts import compress
from .lod import _read_encoded
from .predict import VALENCE
from .valence import encode_geometry
from .webmesh import stream_index


def compact(source, dest, *, min_psnr=None, min_p01=34., speed=6, threads=1, passes=0,
            parent=None, links=None, exhaustive=False):
    """Write an MVM3 file. With no PSNR target all photo bytes are preserved."""
    def transform(data, page, index):
        if min_psnr is None:
            return data, page, {}
        return compress(data, page, min_psnr=min_psnr, min_p01=min_p01,
                        speed=speed, threads=threads)

    return _transcode(Path(source), Path(dest), transform, passes=passes, parent=parent, links=links,
                      exhaustive=exhaustive)


def _transcode(source, dest, transform, *, passes=0, parent=None, links=None, exhaustive=False):
    if dest.exists():
        raise FileExistsError(dest)
    header, xyz, faces, _, original = _read_encoded(source)
    header.pop("inheritance", None)
    inherited = None
    if parent is not None or links is not None:
        from .ancestry import _sibling, decode_links, vertex_basis
        if parent is None or links is None:
            raise ValueError("Supply both the parent mesh and its links")
        parent, links = Path(parent), Path(links)
        for path in (parent, links):
            if _sibling(dest.parent, path.name).resolve() != path.resolve():
                raise ValueError("Parent and links must be beside the output")
        info, (inherited, _), routes = vertex_basis(header, parent, links, 512 << 20)
        decode_links(routes, xyz, faces)
        header["inheritance"] = info
    geometry = encode_geometry(xyz, faces, passes=passes, inherited=inherited, exhaustive=exhaustive)
    del xyz, faces
    dest.parent.mkdir(parents=True, exist_ok=True)
    pages, scores = [], []
    with source.open("rb") as inp, TemporaryFile(dir=dest.parent) as photos:
        _, size = struct.unpack("<4sI", inp.read(8))
        inp.seek(size+header["geometryBytes"], 1)
        for i, page in enumerate(header["pages"]):
            data = inp.read(page["bytes"])
            if len(data) != page["bytes"]:
                raise ValueError("Truncated input page")
            output, spec, score = transform(data, page, i)
            if len(output) != spec["bytes"] or spec["triangles"] != page["triangles"]:
                raise ValueError("Inconsistent encoded page")
            photos.write(output)
            pages.append(spec)
            scores.append(dict(sourceBytes=len(data), bytes=len(output), **score))
        if inp.read(1):
            raise ValueError("Trailing page data")
        meta = dict(header, geometryCoding=VALENCE, geometryBytes=len(geometry), pages=pages)
        raw = json.dumps(meta, separators=(",", ":"), allow_nan=False).encode()
        if len(raw) > 4 << 20:
            raise ValueError("Encoded header too large")
        with dest.open("xb") as out:
            out.write(struct.pack("<4sI", b"MVM3", len(raw)))
            out.write(raw)
            out.write(geometry)
            photos.seek(0)
            shutil.copyfileobj(photos, out, length=1 << 20)
    index = stream_index(dest)
    result = dict(format="MVM3", sourceSha256=original, sha256=index["sha256"],
                sourceBytes=source.stat().st_size, bytes=dest.stat().st_size,
                vertices=meta["vertices"], triangles=meta["triangles"],
                geometryBytes=len(geometry), sourceGeometryBytes=header["geometryBytes"],
                photos=scores, stream=index)
    if inherited is not None:
        result["inheritedVertices"] = int(inherited.sum())
        result["ancestry"] = dict(format="MVH1", childSha256=index["sha256"],
                                  parentSha256=info["parentSha256"], url=links.name,
                                  sha256=info["linksSha256"], bytes=len(routes),
                                  parentGeometrySha256=routes[24:56].hex())
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, help="Inherit quantized positions from this overview")
    parser.add_argument("--links", type=Path, help="MVH1 file beside the parent and output")
    parser.add_argument("--min-psnr", type=float, help="Opt into smaller AVIF pages above this RGB PSNR")
    parser.add_argument("--min-p01", type=float, default=34., help="First percentile chart PSNR floor")
    parser.add_argument("--speed", type=int, default=6, help="AVIF encoder speed from 0 to 10")
    parser.add_argument("--threads", type=int, default=1, help="AVIF encoder thread limit")
    parser.add_argument("--passes", type=int, default=0,
                        help="Extra triangle coding passes, 0 to 32")
    parser.add_argument("--exhaustive", action="store_true",
                        help="Measure all traversal profiles and dictionary thresholds on the full mesh")
    args = parser.parse_args(argv)
    print(json.dumps(compact(args.source, args.out, min_psnr=args.min_psnr,
                             min_p01=args.min_p01, speed=args.speed, threads=args.threads,
                             passes=args.passes, parent=args.parent, links=args.links,
                             exhaustive=args.exhaustive)))


if __name__ == "__main__":
    main()
