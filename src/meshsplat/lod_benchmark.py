"""Compare geometry ranges to a gzip stream of expanded triangle corners."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter

import numpy as np

from .lod import Reader, read_base


_CORNER = np.dtype([("xyz", "<f4", 3), ("uv", "<u2", 2)])


def _expanded(base, page, patch):
    """Pack the same position and normalized UV vertex attributes in both runs."""
    info = base.pages[page]
    width, height = info["width"], info["height"]
    face = patch.face_ids[patch.parents] - base.starts[page]
    pitch = 4 if "codec" in info else 6
    col = width // pitch
    origin = pitch * np.column_stack((face % col, face // col)) + (pitch-3)/2
    uv = (origin[:, None, :] + 3 * patch.uv) / np.array([width, height])
    corners = np.empty(patch.faces.shape, dtype=_CORNER)
    corners["xyz"] = patch.vertices[patch.faces]
    corners["uv"] = np.floor(uv * 65535 + .5)
    return corners


def _inflate(stream, digest=None):
    """Time inflation into a reusable buffer, a lower bound on whole-mesh loading."""
    stream.seek(0)
    scratch = bytearray(1 << 20)
    count = 0
    with gzip.GzipFile(fileobj=stream, mode="rb") as archive:
        while n := archive.readinto(scratch):
            count += n
            if digest is not None:
                digest.update(memoryview(scratch)[:n])
    return count


def _benchmark_level(reader, level, scratch, repeats):
    # At the finest distance some patches use their last available parent.
    # They still require a range to display the same geometry as the gzip.
    candidates = [t for t in reader.tiles if t["levels"]]
    refined = [t for t in candidates if len(t["levels"]) >= level]
    if not refined:
        return None
    focus = max(refined, key=lambda t: t["levels"][level-1]["movedEdges"])
    centers = np.array([t["bounds"] for t in candidates]).reshape(-1, 2, 3).mean(axis=1)
    point = np.mean(np.array(focus["bounds"]).reshape(2, 3), axis=0)
    order = np.argsort(np.linalg.norm(centers-point, axis=1), kind="stable")
    nearest = [candidates[int(i)] for i in order]
    sizes = sorted({min(len(nearest), n) for n in (1, 4, 8, 16, len(nearest))})
    times = {n: [] for n in sizes}
    upgrades = {n: [] for n in sizes}

    def expand(tile, upgrade_times=None):
        if upgrade_times is not None and level == 2 and len(tile["levels"]) == 2:
            # Nested timers compare the same tile and observations. Simulate
            # a resident parent without keeping every patch alive at once.
            stream = reader.refinements(tile["id"], level)
            next(stream)
            start = perf_counter()
            _, patch = next(stream)
            corners = _expanded(reader.base, tile["page"], patch)
            stream.close()
            upgrade_times.append(perf_counter() - start)
            return corners
        patch = reader.decode(tile["id"], level)
        return _expanded(reader.base, tile["page"], patch)

    # Produce the literal full-resolution alternative. No complete set of
    # expanded arrays ever needs to fit in RAM for this comparison.
    original = hashlib.sha256()
    raw_size = 0
    inflation = []
    with TemporaryFile(dir=scratch) as stream:
        with gzip.GzipFile(filename="", fileobj=stream, mode="wb", compresslevel=6, mtime=0) as enc:
            for tile in reader.tiles:
                corners = expand(tile)
                enc.write(corners)
                original.update(corners)
                raw_size += corners.nbytes
        compressed = stream.tell()
        verified = hashlib.sha256()
        if _inflate(stream, verified) != raw_size or verified.digest() != original.digest():
            raise ValueError("Expanded-buffer round trip failed")
        for _ in range(repeats):
            start = perf_counter()
            if _inflate(stream) != raw_size:
                raise ValueError("Incomplete expanded mesh")
            inflation.append(perf_counter() - start)
            upgrade_times = []
            start = perf_counter()
            for k, tile in enumerate(nearest, 1):
                expand(tile, upgrade_times)
                if k in times:
                    times[k].append(perf_counter() - start)
                    upgrades[k].append(sum(upgrade_times))
    ranges = []
    for n in sizes:
        records = [r for t in nearest[:n] for r in t["levels"][:level]]
        size = sum(r["bytes"] for r in records)
        row = dict(tiles=n, chunks=len(records), bytes=size,
                   medianSeconds=float(np.median(times[n])),
                   fractionOfGzipBytes=size/compressed)
        if level == 2:
            children = [t["levels"][1] for t in nearest[:n] if len(t["levels"]) == 2]
            row["fromResidentParent"] = dict(chunks=len(children),
                                              bytes=sum(r["bytes"] for r in children),
                                              medianSeconds=float(np.median(upgrades[n])))
        ranges.append(row)
    return dict(level=level, anchorTile=focus["id"], expandedBytes=raw_size,
                triangles=raw_size // (_CORNER.itemsize * 3), gzipBytes=compressed,
                gzipMedianSeconds=float(np.median(inflation)), ranges=ranges)


def benchmark(base, manifest, *, scratch=None, repeats=3):
    """Compare both levels using actual local assets, warm storage and no network."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Use at least one timing repetition")
    path = Path(manifest)
    if scratch is None:
        scratch = path.parent
    else:
        Path(scratch).mkdir(exist_ok=True, parents=True)
    base = read_base(base)
    start = perf_counter()
    reader = Reader(base, path)
    startup = perf_counter() - start
    payload = path.read_bytes()
    levels = [_benchmark_level(reader, d, scratch, repeats) for d in (1, 2)]
    return dict(baseSha256=base.sha256, repeats=repeats, bytesPerCorner=_CORNER.itemsize,
                manifestBytes=len(payload), manifestGzipBytes=len(gzip.compress(payload, mtime=0)),
                manifestReadSeconds=startup, levels=[level for level in levels if level],
                scope="Distant mesh and base atlas resident. No network, image decode or GPU upload. "
                      "MVD1 includes range reads, SHA-256, inflation, reconstruction and expansion. "
                      "fromResidentParent times the L2 request once L1 is decoded. "
                      "Gzip inflates complete pre-expanded geometry into a reusable 1 MiB buffer.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--scratch", type=Path, help="Scratch volume for the temporary gzip file")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    try:
        result = benchmark(args.base, args.manifest, scratch=args.scratch, repeats=args.repeats)
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
