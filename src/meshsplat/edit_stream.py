"""Sparse topology and progressive precision over authenticated MVD1 patches."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from .edit_codec import EditBatch, decode_batch, encode_batch
from .lod import _file_hash, _int, _positive, _sha
from .lod_patch import Patch

MAX_RANGE = 65536


def _check(valid, message):
    if not valid:
        raise ValueError("MVD2 " + message)


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def split_precision(batch):
    """Round XYZ to a 4x coarser grid. Pack the discarded two bits per axis."""
    x = batch.delta.astype(np.int64) + 2
    low = (x.ravel() % 4).astype(np.uint8)
    lane = np.pad(low, (0, -len(low) % 4)).reshape(-1, 4)
    packed = lane @ np.array([1, 4, 16, 64], np.uint8)
    return replace(batch, delta=(x // 4).astype(np.int32)), packed.tobytes()


def _sparse_precision(batch, coarse, packed):
    if not packed:
        return packed
    low = batch.delta.astype(np.int64)-coarse.delta.astype(np.int64)*4
    changed = np.any(low != 0, axis=1)
    mask = np.packbits(changed, bitorder="little")
    codes = (low[changed]+2).astype(np.uint8).ravel()
    lanes = np.pad(codes, (0, -len(codes) % 4)).reshape(-1, 4)
    sparse = mask.tobytes() + (lanes @ np.array([1, 4, 16, 64], np.uint8)).tobytes()
    # Include the coding field in the decision.
    return sparse if len(sparse)+18 < len(packed) else packed


def refine_precision(batch, packed, *, coding="dense"):
    """Return a new batch. The coarse snapshot remains safe to render."""
    _check(coding in ("dense", "sparse"), "unknown precision coding")
    mask = None
    n = batch.delta.size
    if coding == "sparse":
        count = len(batch.delta)
        end = (count+7)//8
        _check(end <= len(packed) < (n+3)//4, "invalid precision mask length")
        bits = np.unpackbits(np.frombuffer(packed[:end], np.uint8), bitorder="little")
        _check(not bits[count:].any(), "invalid precision mask padding")
        mask = bits[:count].astype(bool)
        n = 3*int(mask.sum())
        packed = packed[end:]
    _check(len(packed) == (n+3)//4, "invalid precision size")
    codes = np.frombuffer(packed, np.uint8)
    _check(not n % 4 or not int(codes[-1]) >> (2*(n % 4)), "invalid precision padding")
    low = ((codes[:, None] >> np.arange(0, 8, 2)) & 3).ravel()[:n]
    delta = 4*batch.delta.astype(np.int64)
    if mask is None:
        delta += low.reshape(-1, 3)-2
    else:
        delta[mask] += low.reshape(-1, 3)-2
    _check(((delta >= -(1 << 31)) & (delta < 1 << 31)).all(), "precision overflow")
    return replace(batch, delta=delta.astype(np.int32))


def _weights(bc):
    uv = bc.astype(np.float64) / 65535
    return np.concatenate((1-uv.sum(axis=-1, keepdims=True), uv), axis=-1)


def origins(patch, anchors):
    triangles = patch.vertices[patch.faces[anchors[:, 0]]]
    return np.einsum("ni,nij->nj", _weights(anchors[:, 1:]), triangles)


def apply_edits(patch, edits):
    """Materialize a prefix of (batch, step) pairs against one immutable parent.

    Reuse exact corner indices at unmoved seams. Per-corner chart ancestry is
    independent of the geometric weld and survives replacement and insertion.
    """
    keep = np.ones(len(patch.faces), bool)
    vertices, faces, parents, uv = [patch.vertices], [], [], []
    offset = len(patch.vertices)
    for batch, step in edits:
        _check(_positive(step) and keep[batch.remove].all(), "invalid step or repeated removal")
        keep[batch.remove] = False
        a = batch.anchors
        w = _weights(a[:, 1:])
        fixed = (batch.delta == 0).all(axis=1) & (w == 1).any(axis=1)
        pos = origins(patch, a) + batch.delta * float(step)
        indices = np.empty(len(a), np.int64)
        indices[fixed] = patch.faces[a[fixed, 0], w[fixed].argmax(axis=1)]
        n = int((~fixed).sum())
        indices[~fixed] = np.arange(offset, offset+n)
        offset += n
        vertices.append(pos[~fixed])
        faces.append(indices[batch.faces])
        if patch.uv is not None:
            parents.append(patch.parents[batch.sources])
            uv.append(np.einsum("tij,tjk->tik", _weights(batch.uv), patch.uv[batch.sources]))
    return Patch(np.concatenate(vertices), np.concatenate([patch.faces[keep], *faces]),
                 patch.face_ids,
                 None if patch.uv is None else np.concatenate([patch.parents[keep], *parents]),
                 None if patch.uv is None else np.concatenate([patch.uv[keep], *uv]))


def combine(batches):
    """Merge whole, independently switchable primitives without sharing new IDs."""
    offsets = np.cumsum([0] + [len(b.anchors) for b in batches[:-1]], dtype=np.uint32)
    faces = np.concatenate([b.faces + off for b, off in zip(batches, offsets)])
    return EditBatch(np.sort(np.concatenate([b.remove for b in batches])),
                     *(np.concatenate([getattr(b, key) for b in batches])
                       for key in ("anchors", "delta")), faces,
                     *(np.concatenate([getattr(b, key) for b in batches])
                       for key in ("sources", "uv", "colors", "confidence")))


def _subset(batch, ids):
    # Insertion-only draws can safely stream in pieces. Duplicated border
    # vertices retain exactly the same parent, weights and residual codes.
    selected, inverse = np.unique(batch.faces[ids].ravel(), return_inverse=True)
    return EditBatch(batch.remove, batch.anchors[selected], batch.delta[selected],
                     inverse.reshape(-1, 3).astype(np.uint32), batch.sources[ids],
                     batch.uv[ids], batch.colors[selected], batch.confidence[ids])


def _ranges(groups, parent_faces, method, progressive, limit, parent_indices=None):
    # Keep connectivity changes atomic. Never expose half a replacement.
    batch = combine(groups)
    coarse, fine = split_precision(batch) if progressive else (batch, b"")
    fine = _sparse_precision(batch, coarse, fine)
    data = encode_batch(coarse, parent_faces=parent_faces, method=method,
                        parent_indices=parent_indices)
    if max(len(data), len(fine)) <= limit:
        yield batch, data, fine
    elif len(groups) == 1 and not len(batch.remove) and len(batch.faces) > 1:
        for part in np.array_split(np.arange(len(batch.faces)), 2):
            yield from _ranges([_subset(batch, part)], parent_faces, method, progressive, limit)
    else:
        _check(len(groups) > 1, "one atomic edit exceeds range budget")
        mid = len(groups)//2
        yield from _ranges(groups[:mid], parent_faces, method, progressive, limit, parent_indices)
        yield from _ranges(groups[mid:], parent_faces, method, progressive, limit, parent_indices)


def _pack(groups, count, method, progressive, limit, parent_indices=None):
    pending, cost = [], 0
    for batch in groups:
        if len(batch.faces) and not batch.confidence.any() and np.array_equal(batch.remove, batch.sources):
            # Preserve the original face order of a measured correction.
            if pending:
                yield from _ranges(pending, count, method, progressive, limit)
                pending, cost = [], 0
            yield from _ranges([batch], count, method, progressive, limit, parent_indices)
            continue
        # Pure cuts have a procedural collapse instead of an inserted draw.
        size = 3*len(batch.remove) + 25*len(batch.anchors) + 26*len(batch.faces)
        if pending and (cost + size > 3*limit or bool(len(pending[0].faces)) != bool(len(batch.faces))):
            yield from _ranges(pending, count, method, progressive, limit)
            pending, cost = [], 0
        pending.append(batch)
        cost += size
    if pending:
        yield from _ranges(pending, count, method, progressive, limit)


def write_edits(reader, directory, tiles, *, step=.002, progressive=True, method="auto",
                range_limit=MAX_RANGE, bundle_limit=96_000_000, inherit=False):
    """Write sorted (tile_id, iterable of fine EditBatch) pairs, one tile at a time."""
    _check(_positive(step) and step <= .25 and _int(range_limit, 64, MAX_RANGE)
           and _int(bundle_limit, range_limit, 100_000_000), "invalid scale or range budget")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    _check(not any(directory.iterdir()), "use an empty output directory")
    bundles, rows = [], []
    doc = dict(format="MVD2", baseSha256=reader.base.sha256, parentSha256=reader.sha256,
               step=step*4 if progressive else step, bundles=bundles, tiles=rows)
    stream = None
    digest = None

    def finish():
        if stream is not None:
            stream.close()
            bundles[-1]["sha256"] = digest.hexdigest()

    def append(data):
        nonlocal stream, digest
        if stream is None or stream.tell()+len(data) > bundle_limit:
            finish()
            name = f"edits-{len(bundles):04d}.bin"
            stream = (directory/name).open("xb")
            digest = hashlib.sha256()
            bundles.append(dict(url=name, bytes=0))
        record = dict(bundle=len(bundles)-1, offset=stream.tell(), bytes=len(data),
                      sha256=_digest(data))
        stream.write(data)
        digest.update(data)
        bundles[-1]["bytes"] = stream.tell()
        return record

    last = -1
    try:
        for tile_id, groups in tiles:
            _check(_int(tile_id, last+1, len(reader.tiles)-1), "unordered tile")
            last = tile_id
            levels = reader.tiles[tile_id]["levels"]
            _check(len(levels) == 2, "missing L2 parent")
            level = levels[1]
            count = level["triangles"]
            claimed = np.zeros(count, bool)
            records = []
            parent = reader.decode(tile_id, charts=False).faces if inherit else None
            for batch, data, fine in _pack(groups, count, method, progressive, range_limit, parent):
                _check(not claimed[batch.remove].any(), "duplicate removal")
                claimed[batch.remove] = True
                record = append(data)
                error = np.linalg.norm(batch.delta.astype(float), axis=1).max(initial=0.)*step
                if len(batch.remove):
                    error = max(error, reader.tiles[tile_id]["edgeMeters"]/4)
                record.update(remove=len(batch.remove), vertices=len(batch.anchors),
                              faces=len(batch.faces), error=float(error))
                if fine:
                    record["fine"] = dict(append(fine), step=step)
                    if len(fine) < (3*len(batch.anchors)+3)//4:
                        record["fine"]["coding"] = "sparse"
                records.append(record)
            if records:
                rows.append(dict(id=tile_id, level=2, parentSha256=level["sha256"],
                                 parentFaces=count, batches=records))
    finally:
        finish()
    _validate(doc, reader)
    data = json.dumps(doc, allow_nan=False, separators=(",", ":")).encode()
    _check(len(data) <= 32 << 20, "index too large")
    (directory/"manifest.json").write_bytes(data)
    return dict(format="MVD2", url="manifest.json", bytes=len(data), sha256=_digest(data))


def _validate(doc, reader):
    _check(isinstance(doc, dict) and doc.get("format") == "MVD2"
           and doc.get("baseSha256") == reader.base.sha256
           and doc.get("parentSha256") == reader.sha256
           and _positive(doc.get("step")) and doc["step"] <= 1
           and isinstance(doc.get("tiles"), list) and isinstance(doc.get("bundles"), list),
           "wrong canonical parent or scale")
    bundles = doc["bundles"]
    names, ends = set(), [0]*len(bundles)
    for f in bundles:
        _check(isinstance(f, dict) and isinstance(f.get("url"), str)
               and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,191}", f["url"])
               and f["url"] not in names and _int(f.get("bytes"), 1, 100_000_000)
               and _sha(f.get("sha256")), "invalid bundle")
        names.add(f["url"])

    def segment(r):
        _check(isinstance(r, dict) and _int(r.get("bundle"), 0, len(bundles)-1)
               and _int(r.get("bytes"), 1, MAX_RANGE) and _int(r.get("offset"))
               and _sha(r.get("sha256")), "invalid range")
        index = r["bundle"]
        _check(r["offset"] == ends[index], "gap or overlap")
        ends[index] += r["bytes"]

    previous = -1
    for tile in doc["tiles"]:
        _check(isinstance(tile, dict) and _int(tile.get("id"), previous+1, len(reader.tiles)-1)
               and _int(tile.get("level"), 2, 2), "invalid tile")
        previous = tile["id"]
        levels = reader.tiles[previous]["levels"]
        _check(len(levels) == 2 and tile.get("parentSha256") == levels[1]["sha256"]
               and _int(tile.get("parentFaces"), 1, 1 << 20)
               and levels[1]["triangles"] == tile["parentFaces"]
               and isinstance(tile.get("batches"), list) and 1 <= len(tile["batches"]) <= 4096,
               "wrong L2 parent")
        removed = vertices = faces = 0
        for r in tile["batches"]:
            segment(r)
            _check(_int(r.get("remove"), 0, tile["parentFaces"])
                   and _int(r.get("vertices"), 0, 1 << 18) and _int(r.get("faces"), 0, 1 << 18)
                   and (_positive(r.get("error")) or (type(r.get("error")) in (int, float)
                                                        and r["error"] == 0))
                   and ((r["faces"] and r["vertices"] >= 3)
                        or (not r["vertices"] and not r["faces"] and r["remove"])),
                   "invalid edit dimensions")
            removed += r["remove"]
            vertices += r["vertices"]
            faces += r["faces"]
            if "fine" in r:
                f = r["fine"]
                segment(f)
                n = r["vertices"]
                dense = (3*n+3)//4
                coding = f.get("coding", "dense")
                _check(n and _positive(f.get("step")) and f["step"] == doc["step"]/4
                       and ((coding == "dense" and f["bytes"] == dense)
                            or (coding == "sparse" and (n+7)//8 <= f["bytes"] < dense)),
                       "invalid precision layer")
        _check(removed <= tile["parentFaces"] and max(vertices, faces) <= 1 << 20, "tile too large")
    _check(ends == [f["bytes"] for f in bundles], "unreferenced bundle data")


class EditReader:
    """Verify only requested ranges on demand, or the entire package with verify()."""

    def __init__(self, reader, path, descriptor=None):
        self.reader = reader
        path = Path(path)
        self.root = path.parent.resolve()
        _check(path.stat().st_size <= 32 << 20, "index too large")
        data = path.read_bytes()
        if descriptor is not None:
            _check(descriptor.get("format") == "MVD2" and descriptor.get("bytes") == len(data)
                   and descriptor.get("sha256") == _digest(data), "index digest mismatch")
        self.index_bytes = len(data)
        self.manifest = json.loads(data)
        _validate(self.manifest, reader)
        self.tiles = {r["id"]: r for r in self.manifest["tiles"]}

    def _path(self, file):
        path = (self.root/file["url"]).resolve()
        _check(path.parent == self.root and path.stat().st_size == file["bytes"], "invalid bundle")
        return path

    def read(self, record):
        path = self._path(self.manifest["bundles"][record["bundle"]])
        with path.open("rb") as f:
            f.seek(record["offset"])
            data = f.read(record["bytes"])
        _check(len(data) == record["bytes"] and _digest(data) == record["sha256"], "digest mismatch")
        return data

    def batches(self, tile_id, *, precision=True, _parent=None):
        """Yield atomic (batch, step) pairs, stopping IO when the caller stops."""
        _check(_int(tile_id, 0, len(self.reader.tiles)-1), "unknown tile")
        t = self.tiles.get(tile_id)
        if t is None:
            return
        claims = np.zeros(t["parentFaces"], bool)
        for record in t["batches"]:
            data = self.read(record)
            if data[6:8] == b"\x03\0" and _parent is None:
                _parent = self.reader.decode(tile_id, charts=False).faces
            batch = decode_batch(data, parent_faces=t["parentFaces"], parent_indices=_parent)
            _check((len(batch.remove), len(batch.anchors), len(batch.faces)) ==
                   (record["remove"], record["vertices"], record["faces"])
                   and not claims[batch.remove].any(), "conflicting edits")
            claims[batch.remove] = True
            if precision and "fine" in record:
                f = record["fine"]
                yield refine_precision(batch, self.read(f), coding=f.get("coding", "dense")), f["step"]
            else:
                yield batch, self.manifest["step"]

    def decode(self, tile_id, *, precision=True):
        parent = self.reader.decode(tile_id)
        return apply_edits(parent, self.batches(tile_id, precision=precision, _parent=parent.faces))

    def verify(self):
        bundles = self.manifest["bundles"]
        for file in bundles:
            _check(_file_hash(self._path(file)) == file["sha256"], "corrupt bundle")
        removed = added = count = 0
        for tile_id in self.tiles:
            parent = self.reader.decode(tile_id)
            for batch, step in self.batches(tile_id, _parent=parent.faces):
                apply_edits(parent, [(batch, step)])
                count += 1
                removed += len(batch.remove)
                added += len(batch.faces)
        return dict(tiles=len(self.tiles), batches=count, removed=removed, added=added,
                    bundleBytes=sum(f["bytes"] for f in bundles))
