"""Compare MVD2 transfers against indexed, independently gzipped alternatives.

Each comparator gets one compact packet per edited tile and no transport
index charge. Both retain chart provenance, seams, vertex colors and face
confidence. See docs/edit-benchmark.md for the precise comparison boundary.
"""

import argparse
from dataclasses import replace
import gzip
import json
import struct

import numpy as np

from .edit_codec import encode_batch, inspect_batch
from .edit_stream import EditReader, apply_edits, combine, refine_precision
from .lod import Reader


def _compact(values, signed=False):
    """Smallest fixed-width integer type that preserves every value."""
    a = np.asarray(values)
    lo, hi = int(a.min(initial=0)), int(a.max(initial=0))
    for width in (1, 2, 4, 8):
        dtype = np.dtype(("<i" if signed else "<u") + str(width))
        bounds = np.iinfo(dtype)
        if bounds.min <= lo <= hi <= bounds.max:
            return a.astype(dtype, copy=False)
    raise ValueError("Unrepresentable benchmark column")


def _column(a, mode):
    """Try literal, byte-plane and predicted byte-plane layouts for gzip."""
    if not mode or not len(a):
        return a.tobytes()
    bits = np.ascontiguousarray(a).view("<u"+str(a.itemsize)).reshape(len(a), -1)
    if mode == 2:
        previous = bits
        bits = bits.copy()
        if a.dtype.kind == "f":
            bits[1:] ^= previous[:-1]
        else:
            bits[1:] -= previous[:-1]
    return bits.view("u1").T.tobytes()


def _gzip(counts, columns):
    # The counts and widths determine all array boundaries within this schema.
    # Charge one small header per tile, no JSON, hashes or extra HTTP ranges.
    header = struct.pack("<"+"I"*len(counts), *counts) + bytes(a.itemsize for a in columns)
    best = None
    for mode in range(3):
        data = bytes([mode]) + header + b"".join(_column(a, mode) for a in columns)
        payload = gzip.compress(data, compresslevel=6, mtime=0)
        if best is None or len(payload) < len(best):
            best = payload
    return best


def _changed(batch, multiplier):
    """Only removals and new indexed records, with the same integer precision."""
    # Equal anchor, offset and RGB triples can share an index even across
    # independent input batches. A UV seam still has separate corner entries.
    n = len(batch.anchors)
    ids = np.arange(n)
    faces = batch.faces
    if n:
        records = np.column_stack((batch.anchors, batch.delta, batch.colors))
        live = np.unique(faces)
        _, first, inverse = np.unique(records[live], axis=0, return_index=True, return_inverse=True)
        order = first.argsort()
        ids = live[first[order]]
        remap = np.empty(n, np.int64)
        remap[live] = np.argsort(order)[inverse.ravel()]
        faces = remap[faces]
    anchors = batch.anchors[ids]
    return (len(batch.remove), len(ids), len(faces), multiplier), (
        _compact(batch.remove), _compact(anchors[:, 0]), _compact(anchors[:, 1:]),
        _compact(batch.delta[ids], True), _compact(faces), _compact(batch.sources),
        _compact(batch.uv), batch.colors[ids], batch.confidence,
    )


def _replacement(patch, batch):
    """Full mesh at float32 drawing precision, independent of parent topology."""
    added = len(batch.faces)
    keep = len(patch.faces) - added
    # Weld old and edited positions. Split a welded vertex only if different
    # photo colors actually coexist at that vertex. Untouched faces never
    # sample the photo color, so they can use any such copy.
    rgb = batch.colors[batch.faces].astype(np.int64)
    keys = (patch.faces[keep:].astype(np.int64) << 24) | (rgb @ [65536, 256, 1])
    keys, inverse = np.unique(keys.ravel(), return_inverse=True)
    painted = keys >> 24
    colors = (keys[:, None] >> np.array([16, 8, 0])).astype(np.uint8)
    unpainted = np.setdiff1d(np.unique(patch.faces[:keep]), painted)
    live = np.concatenate((unpainted, painted))
    remap = np.empty(len(patch.vertices), np.int64)
    remap[live] = np.arange(len(live))
    faces = np.vstack((remap[patch.faces[:keep]], len(unpainted)+inverse.reshape(-1, 3)))
    xyz = patch.vertices[live].astype("<f4")
    # A material needs both the page's original face ID and its local chart.
    charts, face_charts = np.unique(patch.parents, return_inverse=True)
    face_ids = patch.face_ids[charts]
    # L2 corners are multiples of 1/4. New coordinates are combinations of
    # these with 16-bit barycentrics. Preserve all 18 bits without float UVs.
    base = np.rint(patch.uv[:keep]*4).astype(np.uint8)
    uv = np.rint(patch.uv[keep:]*(4*65535)).astype(np.uint32)
    if (not np.array_equal(base * .25, patch.uv[:keep]) or
            not np.allclose(uv / (4*65535), patch.uv[keep:], rtol=0., atol=1e-14)):
        raise ValueError("Expected exact MVD1 quarter-grid material coordinates")
    high = uv.ravel() >> 16
    high = np.pad(high, (0, -len(high) % 4)).reshape(-1, 4)
    packed = (high @ [1, 4, 16, 64]).astype(np.uint8)
    return (len(xyz), keep, added, len(charts), len(colors)), (
        xyz, _compact(faces), _compact(charts), _compact(face_ids), _compact(face_charts.ravel()),
        base[..., 0] | (base[..., 1] << 3), uv.astype("<u2"), packed,
        colors, batch.confidence,
    )


def benchmark(reader: EditReader):
    """Measure actual indexed packages one tile at a time, returning JSON data."""
    doc = reader.manifest
    result = dict(tiles=len(reader.tiles), batches=0, vertices=0, removed=0, added=0,
                  indexBytes=reader.index_bytes, geometryBytes=0, fineBytes=0,
                  gzipBytes=0, ransBytes=0, autoBytes=0, changedGzipBytes=0,
                  replacementGzipBytes=0, parentGeometryBytes=0,
                  actualMethods=dict(gzip=0, rans=0), autoMethods=dict(gzip=0, rans=0))
    for tile_id, tile in reader.tiles.items():
        patch = reader.reader.decode(tile_id)
        result["parentGeometryBytes"] += sum(
            row["bytes"] for row in reader.reader.tiles[tile_id]["levels"])
        edits = []
        for (batch, step), record in zip(reader.batches(tile_id, precision=False),
                                         tile["batches"], strict=True):
            result["batches"] += 1
            result["vertices"] += len(batch.anchors)
            result["removed"] += len(batch.remove)
            result["added"] += len(batch.faces)
            result["geometryBytes"] += record["bytes"]
            actual = inspect_batch(reader.read(record))["method"]
            result["actualMethods"][actual] += 1
            sizes = {}
            for method in ("gzip", "rans"):
                encoded = encode_batch(batch, parent_faces=tile["parentFaces"], method=method)
                sizes[method] = len(encoded)
                result[method+"Bytes"] += len(encoded)
            best = min(sizes, key=sizes.get)
            result["autoMethods"][best] += 1
            result["autoBytes"] += sizes[best]
            if "fine" in record:
                fine = reader.read(record["fine"])
                result["fineBytes"] += len(fine)
                batch = refine_precision(batch, fine, coding=record["fine"].get("coding", "dense"))
                step = record["fine"]["step"]
            edits.append((batch, step))

        final = apply_edits(patch, edits)
        # Mixed coarse/fine batches can be represented on the finest grid with
        # an exact integer scale change. Avoid signed int32 wrap at the limit.
        unit = min((step for b, step in edits if len(b.faces)), default=doc["step"])
        joined = combine([b if step == unit else replace(b, delta=b.delta.astype(np.int64)*4)
                          for b, step in edits])
        result["changedGzipBytes"] += len(_gzip(*_changed(joined, int(doc["step"]/unit))))
        result["replacementGzipBytes"] += len(_gzip(*_replacement(final, joined)))

    payload = result["geometryBytes"] + result["fineBytes"]
    if payload != sum(file["bytes"] for file in doc["bundles"]):
        raise ValueError("Inconsistent edit range totals")
    result["payloadBytes"] = payload
    result["packageBytes"] = payload + result["indexBytes"]
    result["parentPlusPayloadBytes"] = result["parentGeometryBytes"] + payload
    result["payloadFractionOfChanged"] = (payload/result["changedGzipBytes"]
                                          if result["changedGzipBytes"] else None)
    result["payloadFractionOfReplacement"] = (payload/result["replacementGzipBytes"]
                                              if result["replacementGzipBytes"] else None)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("parent_manifest")
    parser.add_argument("edit_manifest")
    args = parser.parse_args()
    reader = EditReader(Reader(args.base, args.parent_manifest), args.edit_manifest)
    print(json.dumps(benchmark(reader), indent=2, allow_nan=False))
