"""Spatially tile a quantized MVM mesh and stream optional midpoint detail."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
import sys
import zlib

import numpy as np

from .predict import CHARTS, decode_geometry, validate_coding

# Geometry is loaded once. The much larger image atlas is hashed in blocks.
_HEADER_LIMIT = 4 << 20
_MAX_PATCH = 8192
_CHUNK = struct.Struct("<4sIIIII")


def _int(value, low=0, high=2**32 - 1):
    return type(value) is int and low <= value <= high


def _gunzip(data, size):
    """Reject oversized, trailing, concatenated or incomplete gzip streams."""
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        raw = decoder.decompress(data, size + 1)
    except zlib.error as exc:
        raise ValueError("Invalid gzip stream") from exc
    if len(raw) != size or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError("Unexpected gzip length or trailing data")
    return raw


@dataclass(frozen=True)
class Base:
    vertices: np.ndarray
    faces: np.ndarray
    pages: list[dict]
    starts: np.ndarray
    sha256: str


@dataclass(frozen=True)
class Tile:
    id: int
    page: int
    face_ids: np.ndarray
    bounds: np.ndarray
    locked: bool = False


def _read_encoded(path, *, max_geometry_bytes=512 << 20, _standalone=False):
    """Validate the package and retain the exact quantized position words."""
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        def take(n):
            block = stream.read(n)
            if len(block) != n:
                raise ValueError("Truncated base mesh file")
            digest.update(block)
            return block

        magic, length = struct.unpack("<4sI", take(8))
        if magic not in (b"MVM1", b"MVM2", b"MVM3") or not 1 <= length <= _HEADER_LIMIT:
            raise ValueError("Expected an MVM1, MVM2 or MVM3 header")
        header = json.loads(take(length))
        if not isinstance(header, dict):
            raise ValueError("Expected a base header object")
        validate_coding(magic, header)
        if _standalone and "inheritance" in header:
            raise ValueError("Expected a standalone parent mesh")
        nv, nf, size = (header.get(k) for k in ("vertices", "triangles", "geometryBytes"))
        if not all(_int(val, 1) for val in (nv, nf, size)):
            raise ValueError("Invalid base counts")
        expected = 6 * nv + 12 * nf
        if max(size, expected) > max_geometry_bytes:
            raise ValueError("Geometry exceeds the configured memory limit")
        lo = np.asarray(header.get("min"), dtype=float)
        extent = np.asarray(header.get("extent"), dtype=float)
        if (lo.shape != (3,) or extent.shape != (3,) or not np.isfinite([lo, extent]).all()
                or (extent <= 0).any() or not np.isfinite(lo + extent).all()):
            raise ValueError("Invalid base bounds")
        pages = header.get("pages")
        if not isinstance(pages, list) or not pages:
            raise ValueError("Expected base texture pages")
        starts = []
        count, payload = 0, 0
        for page in pages:
            if not isinstance(page, dict) or not all(
                    _int(page.get(k), 1) for k in ("width", "height", "triangles", "bytes")):
                raise ValueError("Invalid base page")
            w, h = page["width"], page["height"]
            pitch = 4 if page.get("codec") == CHARTS else 6
            if (page.get("resolution") != 4 or w % pitch or h % pitch or max(w, h) > 16383
                    or page["triangles"] > w * h // pitch**2 or page["bytes"] < 12):
                raise ValueError("Inconsistent base chart layout")
            starts.append(count)
            count += page["triangles"]
            payload += page["bytes"]
        if count != nf or stream.tell() + size + payload != path.stat().st_size:
            raise ValueError("Base page totals do not match the file")
        raw = take(size) if magic == b"MVM3" else _gunzip(take(size), expected)
        for page in pages:
            start = take(12)
            if page.get("codec") == CHARTS:
                if start[4:] != b"ftypavif" or not 16 <= int.from_bytes(start[:4], "big") <= page["bytes"]:
                    raise ValueError("Expected a base AVIF payload")
            elif start[:4] != b"RIFF" or start[8:] != b"WEBP":
                raise ValueError("Expected a base WebP payload")
            remaining = page["bytes"] - 12
            while remaining:
                remaining -= len(take(min(remaining, 1 << 20)))

    if magic == b"MVM3":
        from .valence import decode_geometry as decode_valence
        basis = None
        if "inheritance" in header:
            from .ancestry import decode_links, load_basis
            basis, links = load_basis(path, header, max_geometry_bytes)
        q, faces = decode_valence(raw, nv, nf, max_geometry_bytes=max_geometry_bytes, basis=basis)
        del raw
        if basis is not None:
            decode_links(links, q, faces)
    elif magic == b"MVM2":
        q, faces = decode_geometry(raw, nv, nf)
        del raw
    else:
        # An odd number of vertices leaves the index buffer unaligned.
        q = np.frombuffer(raw, "<u2", 3 * nv).reshape(-1, 3)
        faces = np.frombuffer(raw, "<u4", 3 * nf, 6 * nv).reshape(-1, 3)
    if faces.max() >= nv or any(np.any(faces[:, i] == faces[:, i - 1]) for i in range(3)):
        raise ValueError("Invalid base triangle indices")
    return header, q, faces, np.asarray(starts, np.int64), digest.hexdigest()


def read_base(path, *, max_geometry_bytes=512 << 20):
    """Validate an MVM1, MVM2 or MVM3 package and decode it in location meters."""
    header, q, faces, starts, digest = _read_encoded(path, max_geometry_bytes=max_geometry_bytes)
    with np.errstate(over="ignore", invalid="ignore"):
        xyz = q * np.asarray(header["extent"], float) / 65535.0 + np.asarray(header["min"], float)
    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite decoded positions")
    return Base(xyz, faces, header["pages"], starts, digest)


def _partition(centers, target, gap):
    """Bisect the longest axis, separating widely spaced islands first."""
    pending = [np.arange(len(centers), dtype=np.int32)]
    while pending:
        ids = pending.pop()
        subset = centers[ids]
        spans = np.ptp(subset, axis=0)
        axis = int(spans.argmax())
        if len(ids) <= target and spans[axis] <= gap:
            yield np.sort(ids)
            continue
        # Use the original face ID to break ties deterministically.
        order = np.lexsort((ids, subset[:, axis]))
        ids = ids[order]
        gaps = np.diff(subset[order, axis])
        if len(gaps) and gaps.max() > gap:
            # Avoid repeatedly peeling one face from a regularly spaced
            # collection of thousands of disconnected islands.
            wide = np.flatnonzero(gaps > gap)
            mid = int(wide[len(wide)//2] if len(wide) > 32 else gaps.argmax()) + 1
        elif len(ids) > target:
            pieces = (len(ids) + target - 1) // target
            mid = len(ids) * (pieces // 2) // pieces
        else:
            yield np.sort(ids)
            continue
        pending.extend((ids[mid:], ids[:mid]))


def _edge_keys(faces, count):
    keys = np.empty(faces.shape, dtype=np.uint64)
    for j in range(3):
        a, b = faces[:, j], faces[:, (j+1) % 3]
        keys[:, j] = np.minimum(a, b).astype(np.uint64) * count + np.maximum(a, b)
    return keys


def _nonmanifold(base):
    """An edge seen twice in one tile may also have a third face elsewhere."""
    count = len(base.vertices)
    keys = np.empty(base.faces.shape, dtype=np.uint64)
    for start in range(0, len(keys), 100_000):
        section = slice(start, start + 100_000)
        keys[section] = _edge_keys(base.faces[section], count)
    flat = keys.reshape(-1)
    flat.sort()
    return np.unique(flat[:-2][flat[:-2] == flat[2:]])


def iter_tiles(base, target=4096):
    """Yield disjoint patches in stable order, each using one base material.

    Face IDs are global base triangle indices. The patch order is independent
    of the refinement observations and their quantization.
    """
    if not _int(target, 1, _MAX_PATCH):
        raise ValueError(f"Expected a patch target in [1, {_MAX_PATCH}]")
    protected = _nonmanifold(base)
    tile_id = 0
    for page, info in enumerate(base.pages):
        start = int(base.starts[page])
        faces = base.faces[start:start + info["triangles"]]
        centers = np.zeros((len(faces), 3), dtype=float)
        for column in faces.T:
            centers += base.vertices[column]
        centers /= 3
        sample = faces[::max(1, len(faces) // 10_000)]
        lengths = np.linalg.norm(base.vertices[sample[:, 0]] - base.vertices[sample[:, 1]], axis=1)
        # A single nearby component shouldn't cause a second one a kilometer
        # away to load. Ignore gaps shorter than a typical patch radius.
        gap = max(float(np.median(lengths)) * np.sqrt(target), 1e-12)
        for block in _partition(centers, target, gap):
            # Keep the exceptional faces in a separate, base-only patch.
            # Then the incident edges in the remaining patches are boundaries.
            if len(protected):
                lock = np.isin(_edge_keys(faces[block], len(base.vertices)), protected).any(axis=1)
                groups = [(block[~lock], False), (block[lock], True)]
            else:
                groups = [(block, False)]
            for ids, locked in groups:
                if not len(ids):
                    continue
                global_ids = ids.astype(np.int64) + start
                xyz = base.vertices[faces[ids].ravel()]
                bounds = np.r_[xyz.min(axis=0), xyz.max(axis=0)]
                yield Tile(tile_id, page, global_ids, bounds, locked)
                tile_id += 1


def save_partition(base, path, *, target=4096):
    """Write a compact sidecar for offline atlas baking, never needed by the viewer."""
    rows = list(iter_tiles(base, target))
    starts = np.cumsum([0] + [len(t.face_ids) for t in rows], dtype=np.int64)
    with Path(path).open("xb") as stream:
        np.savez(stream, offsets=starts, pages=np.array([t.page for t in rows], dtype=np.int32),
                 bounds=np.stack([t.bounds for t in rows]), target=target, base_sha256=base.sha256,
                 face_ids=np.concatenate([t.face_ids for t in rows]).astype(np.uint32))
    return len(rows)


def _varints(values):
    buf = bytearray()
    for delta in values.tolist():
        if delta < 0:
            raise ValueError("Patch faces must be in ascending page order")
        while delta > 127:
            buf.append((delta & 127) | 128)
            delta >>= 7
        buf.append(delta)
    return buf


def _pack_indices(face_ids, page_start, *, runs=False):
    delta = np.diff(np.asarray(face_ids, dtype=np.int64), prepend=int(page_start)-1) - 1
    if not runs or not len(delta):
        return _varints(delta)
    starts = np.r_[0, np.flatnonzero(delta[1:]) + 1]
    lengths = np.diff(starts, append=len(delta))
    return _varints(np.column_stack((delta[starts], lengths-1)).ravel())


def _read_varints(data):
    val = bits = 0
    for byte in data:
        val |= (byte & 127) << bits
        if byte & 128:
            bits += 7
            if bits > 28:
                raise ValueError("Overlong page index")
            continue
        if (bits and byte == 0) or val >= 2**32:
            raise ValueError("Invalid page index")
        yield val
        val = bits = 0
    if bits:
        raise ValueError("Missing or incomplete page indices")


def _unpack_indices(data, n, start, page_size, *, runs=False):
    values = np.fromiter(_read_varints(data), dtype=np.int64)
    if runs:
        if len(values) % 2 or len(values) > 2*n or (values[2::2] == 0).any():
            raise ValueError("Invalid consecutive page runs")
        lengths = values[1::2] + 1
        # Check the total before repeat, including on untrusted inputs.
        if lengths.sum() != n:
            raise ValueError("Incorrect page run length")
        skips = np.repeat(values[::2].cumsum(), lengths)
    else:
        if len(values) != n:
            raise ValueError("Missing or incomplete page indices")
        skips = values.cumsum()
    ids = np.arange(n, dtype=np.int64) + skips + start
    if n and ids[-1] >= start + page_size:
        raise ValueError("Invalid page index")
    return ids


class _Bundles:
    """Append only complete independent ranges. No range crosses a file boundary."""

    def __init__(self, directory, limit, level, edge_range=False):
        self.directory = directory
        self.limit = limit
        self.level = level
        self.edge_range = edge_range
        self.files = []
        self.stream = None

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.files[-1]["sha256"] = self.digest.hexdigest()
            self.stream = None

    @staticmethod
    def _gzip(raw, strategy=zlib.Z_DEFAULT_STRATEGY):
        compressor = zlib.compressobj(6, zlib.DEFLATED, 16 + zlib.MAX_WBITS,
                                      zlib.DEF_MEM_LEVEL, strategy)
        return compressor.compress(raw) + compressor.flush()

    def write(self, prefixes, codes, moved):
        streams = [(codes.tobytes(), {}, 0)]
        # Long runs of unresolved edges compress well already. Store only the
        # nonzero ordinals if that also shrinks the actual network payload.
        if moved and 4 + 2 * moved < len(codes):
            ids = np.flatnonzero(codes)
            gaps = _pack_indices(ids, 0)
            candidate = struct.pack("<I", len(gaps)) + gaps + codes[ids].tobytes()
            if len(candidate) < len(codes):
                streams.append((candidate, {"coding": "gaps"}, len(',"coding":"gaps"')))
        best = float("inf")
        for prefix, options, overhead in prefixes:
            for stream, mode, label in streams:
                block = prefix + stream
                # RLE can beat LZ77 on short, irregular runs of ordinals.
                # Both strategies produce the same standard gzip wire format.
                compressed = min(self._gzip(block), self._gzip(block, zlib.Z_RLE), key=len)
                score = len(compressed) + overhead + label
                if score < best:
                    best, raw, data, coding = score, block, compressed, {**options, **mode}
            if self.edge_range:
                from ._edge_range import encode as encode_edges
                block = prefix + streams[0][0]
                candidate = encode_edges(block)
                score = len(candidate) + overhead + len(',"coding":"range"')
                if score < best:
                    best, raw, data = score, block, candidate
                    coding = {**options, "coding": "range"}
        if len(data) > self.limit:
            raise ValueError("Bundle limit is smaller than one geometry chunk")
        if self.stream is None or self.stream.tell() + len(data) > self.limit:
            self.close()
            name = f"geometry-{self.level}-{len(self.files):03d}.bin"
            self.stream = (self.directory / name).open("xb")
            self.files.append(dict(url=name, bytes=0))
            self.digest = hashlib.sha256()
        offset = self.stream.tell()
        self.stream.write(data)
        self.digest.update(data)
        self.files[-1]["bytes"] += len(data)
        return dict(bundle=len(self.files) - 1, offset=offset, bytes=len(data), rawBytes=len(raw),
                    sha256=hashlib.sha256(data).hexdigest(), **coding)


def _encode_tile(base, tile, provider, bundles, precision):
    from .lod_patch import Split, base_patch

    patch = base_patch(base, tile.face_ids, charts=False)
    chords = np.linalg.norm(patch.vertices[patch.faces] -
                            patch.vertices[patch.faces[:, [1, 2, 0]]], axis=2)
    lengths = chords[chords > 0]
    edge = float(np.median(lengths)) if len(lengths) else precision
    pending = []
    xyz = patch.vertices
    for level in (() if tile.locked else (1, 2)):
        split = Split(patch)
        if not len(split.ids):
            break
        codes, step, observed, guarded = split.encode(level, provider, precision / level)
        moved = int(np.count_nonzero(codes))
        if level == 2 and not moved:
            break
        if level == 1:
            patch = split.reconstruct(codes, step)
            xyz = patch.vertices
        else:
            xyz = split.positions(codes, step)
        indices = _pack_indices(tile.face_ids, base.starts[tile.page]) if level == 1 else b""
        def header(size):
            return _CHUNK.pack(b"MVD1", level, tile.id, len(tile.face_ids), len(codes), size)
        prefixes = [(header(len(indices)) + indices, {}, 0)]
        if level == 1:
            runs = _pack_indices(tile.face_ids, base.starts[tile.page], runs=True)
            if len(runs) < len(indices):
                prefixes.append((header(len(runs)) + runs, {"indices": "runs"}, len(',"indices":"runs"')))
        stats = dict(triangles=split.face_count, step=step, edges=len(codes),
                     observedEdges=observed, movedEdges=moved, guardedEdges=guarded)
        pending.append((prefixes, codes, stats))
    # A relief feature can vanish at every coarse midpoint but be measured
    # at the quarter points. Retain its linear parent only when needed by L2.
    levels = []
    if pending and pending[-1][2]["movedEdges"]:
        for bundle, (prefixes, codes, stats) in zip(bundles, pending):
            levels.append(dict(bundle.write(prefixes, codes, stats["movedEdges"]), **stats))
    bounds = np.r_[xyz.min(axis=0), xyz.max(axis=0)]
    return dict(id=tile.id, page=tile.page, baseTriangles=len(tile.face_ids),
                bounds=bounds.tolist(), edgeMeters=edge, levels=levels)


def encode(base, output, provider, *, target=4096, precision=0.002, bundle_limit=96_000_000,
           progress=None, edge_range=False):
    """Encode two measured levels in bounded, independently readable byte ranges.

    provider(level, endpoints, normals, ids=local_edge_ids) returns signed
    displacements in meters and a boolean support mask. Trailing levels
    without measurable displacement are omitted.
    """
    if not isinstance(base, Base):
        base = read_base(base)
    if not _int(bundle_limit, 1, 100_000_000) or not _positive(precision):
        raise ValueError("Expected a positive precision and a bundle limit up to 100 MB")
    directory = Path(output)
    directory.mkdir(exist_ok=True, parents=True)
    if any(directory.iterdir()):
        raise ValueError("Use a new or empty output directory for geometry")
    # Adjacent ranges at the same level can be fetched together without
    # downloading unwanted children. We still visit each base patch only once.
    bundles = [_Bundles(directory, bundle_limit, level, edge_range) for level in (1, 2)]
    tiles = []
    try:
        for tile in iter_tiles(base, target):
            item = _encode_tile(base, tile, provider, bundles, precision)
            tiles.append(item)
            if progress is not None:
                progress(item)
    finally:
        for group in bundles:
            group.close()
    if not bundles[0].files:
        raise ValueError("No refinements with measured displacements")
    for tile in tiles:
        if len(tile["levels"]) == 2:
            tile["levels"][1]["bundle"] += len(bundles[0].files)
    manifest = dict(format="MVD1", baseSha256=base.sha256, baseTriangles=len(base.faces),
                    target=target, bundles=bundles[0].files + bundles[1].files, tiles=tiles)
    with (directory / "manifest.json").open("x", encoding="utf-8") as output:
        json.dump(manifest, output, allow_nan=False, separators=(",", ":"))
        output.write("\n")
    return manifest


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _positive(value):
    return type(value) in (int, float) and 0 < value < float("inf")


def _file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Reader:
    """Range reader for a local package. Reuse this instance across many patches."""

    def __init__(self, base, manifest_path):
        self.base = base if isinstance(base, Base) else read_base(base)
        path = Path(manifest_path)
        self.root = path.parent.resolve()
        if path.stat().st_size > 32 << 20:
            raise ValueError("Manifest exceeds the 32 MiB limit")
        index_bytes = path.read_bytes()
        self.sha256 = hashlib.sha256(index_bytes).hexdigest()
        self.manifest = json.loads(index_bytes)
        data = self.manifest
        if (not isinstance(data, dict) or data.get("format") != "MVD1"
                or data.get("baseSha256") != self.base.sha256
                or not _int(data.get("baseTriangles"), 1)
                or data.get("baseTriangles") != len(self.base.faces)
                or not _int(data.get("target"), 1, _MAX_PATCH)):
            raise ValueError("Manifest does not match this base mesh")
        self.tiles = data.get("tiles")
        self.bundles = data.get("bundles")
        self._fallback = None
        if not isinstance(self.tiles, list) or not isinstance(self.bundles, list):
            raise ValueError("Missing MVD1 tiles or bundles")
        self._validate()

    def _validate(self):
        names = set()
        for bundle in self.bundles:
            if (not isinstance(bundle, dict) or not _int(bundle.get("bytes"), 1, 100_000_000)
                    or not _sha(bundle.get("sha256")) or not isinstance(bundle.get("url"), str)):
                raise ValueError("Invalid MVD1 bundle")
            if not bundle["url"] or bundle["url"] in names:
                raise ValueError("Empty or duplicate bundle name")
            names.add(bundle["url"])
        total = 0
        ranges = [[] for _ in self.bundles]
        appearance = set()
        for i, tile in enumerate(self.tiles):
            if (not isinstance(tile, dict) or not _int(tile.get("id"), i, i)
                    or not _int(tile.get("page"), 0, len(self.base.pages) - 1)
                    or not _int(tile.get("baseTriangles"), 1, self.manifest["target"])
                    or not _positive(tile.get("edgeMeters"))):
                raise ValueError("Invalid tile identity or triangle count")
            bounds = np.asarray(tile.get("bounds"), dtype=float)
            if (bounds.shape != (6,) or not np.isfinite(bounds).all()
                    or np.any(bounds[:3] > bounds[3:])):
                raise ValueError("Invalid tile bounds")
            n = tile["baseTriangles"]
            total += n
            levels = tile.get("levels")
            if not isinstance(levels, list) or len(levels) > 2:
                raise ValueError("Invalid refinement levels")
            for level, record in enumerate(levels, 1):
                # Each interior edge adds one child to each of its two parents.
                if (not isinstance(record, dict) or not _int(record.get("triangles"), n, n * 4)
                        or not _int(record.get("edges"), 1, 3 * n // 2)
                        or record["triangles"] != n + 2 * record["edges"]
                        or not _int(record.get("bundle"), 0, len(self.bundles) - 1)
                        or not _int(record.get("offset"))
                        or not _int(record.get("bytes"), 1, 8 * tile["baseTriangles"] + 1024)
                        or not _positive(record.get("step")) or not _sha(record.get("sha256"))):
                    raise ValueError("Invalid geometry chunk metadata")
                minimum = 0 if level < len(levels) and record.get("coding") != "gaps" else 1
                if (not _int(record.get("movedEdges"), minimum, record["edges"])
                        or not _int(record.get("observedEdges"), record["movedEdges"], record["edges"])
                        or not _int(record.get("guardedEdges"), 0,
                                    record["observedEdges"] - record["movedEdges"])):
                    raise ValueError("Invalid displacement count")
                if record.get("coding", "dense") not in ("dense", "gaps", "range"):
                    raise ValueError("Unknown displacement coding")
                if "indices" in record and (record["indices"] != "runs" or level != 1):
                    raise ValueError("Unknown page index coding")
                size = _CHUNK.size + record["edges"]
                extra = tile["baseTriangles"] if level == 1 else 0
                minimum_indices = 2 if "indices" in record else extra
                low = size
                if record.get("coding") == "gaps":
                    low = _CHUNK.size + 4 + 2 * record["movedEdges"]
                if not _int(record.get("rawBytes"), low + minimum_indices, size + 5 * extra):
                    raise ValueError("Invalid uncompressed geometry length")
                start, idx = record["offset"], record["bundle"]
                end = start + record["bytes"]
                if end > self.bundles[idx]["bytes"]:
                    raise ValueError("Geometry range exceeds bundle")
                ranges[idx].append((start, end))
                texture = record.get("texture")
                if texture is not None:
                    if (not isinstance(texture, dict)
                            or not _int(texture.get("bundle"), 0, len(self.bundles) - 1)):
                        raise ValueError("Invalid appearance bundle")
                    appearance.add(texture["bundle"])
                n = record["triangles"]
        if total != len(self.base.faces):
            raise ValueError("MVD1 tiles do not cover the base")
        for index, (bundle, items) in enumerate(zip(self.bundles, ranges)):
            if index in appearance and not items:
                # Dedicated appearance bundles are checked by the texture reader.
                continue
            if not items or index in appearance:
                raise ValueError("Mixed or unused geometry bundle")
            items.sort()
            if (items[0][0] != 0 or items[-1][1] != bundle["bytes"]
                    or any(a[1] != b[0] for a, b in zip(items, items[1:]))):
                raise ValueError("Geometry bundle has gaps, overlapping ranges or trailing data")

    def _path(self, bundle):
        name = bundle["url"]
        # This reader is for offline packages. It never follows URLs or paths
        # outside the manifest's directory.
        if not name or any(ch in name for ch in "/\\:") or name in (".", ".."):
            raise ValueError("Expected a local bundle filename")
        path = (self.root / name).resolve()
        if path.parent != self.root or not path.is_file() or path.stat().st_size != bundle["bytes"]:
            raise ValueError("Missing bundle or incorrect bundle size")
        return path

    def _range(self, entry):
        """Fetch untrusted compressed bytes. Transports can override this method."""
        with self._path(self.bundles[entry["bundle"]]).open("rb") as stream:
            stream.seek(entry["offset"])
            return stream.read(entry["bytes"])

    def _read(self, tile, level):
        entry = tile["levels"][level - 1]
        data = self._range(entry)
        if (not isinstance(data, (bytes, bytearray, memoryview))
                or memoryview(data).nbytes != entry["bytes"]):
            raise ValueError("Incorrect geometry range size")
        data = bytes(data)
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError("Geometry range hash mismatch")
        if entry.get("coding") == "range":
            from ._edge_range import decode as decode_edges
            raw = decode_edges(data, entry["rawBytes"])
        else:
            raw = _gunzip(data, entry["rawBytes"])
        magic, step, index, count, residuals, length = _CHUNK.unpack_from(raw)
        min_bytes = 2 if "indices" in entry else count
        if ((magic, step, index, count, residuals) != (
                b"MVD1", level, tile["id"], tile["baseTriangles"], entry["edges"])
                or (level == 2 and length) or (level == 1 and not min_bytes <= length <= count * 5)):
            raise ValueError("Geometry range header mismatch")
        start = _CHUNK.size + length
        moved = entry["movedEdges"]
        if entry.get("coding") == "gaps":
            if len(raw) < start + 4 or len(raw) >= start + residuals:
                raise ValueError("Invalid sparse displacement length")
            gap_bytes, = struct.unpack_from("<I", raw, start)
            values = start + 4 + gap_bytes
            if values + moved != len(raw):
                raise ValueError("Invalid sparse displacement count")
            ids = _unpack_indices(raw[start+4:values], moved, 0, residuals)
            codes = np.zeros(residuals, dtype=np.int8)
            codes[ids] = np.frombuffer(raw, np.int8, moved, values)
        else:
            if start + residuals != len(raw):
                raise ValueError("Invalid dense displacement length")
            codes = np.frombuffer(raw, np.int8, residuals, start)
        if (codes == -128).any() or np.count_nonzero(codes) != moved:
            raise ValueError("Reserved displacement value")
        return raw[_CHUNK.size:_CHUNK.size + length], codes

    @staticmethod
    def _check_bounds(tile, patch, level):
        xyz = patch.vertices
        bounds = np.asarray(tile["bounds"])
        actual = np.r_[xyz.min(axis=0), xyz.max(axis=0)]
        if (not np.isfinite(actual).all() or np.any(actual[:3] < bounds[:3] - 1e-8)
                or np.any(actual[3:] > bounds[3:] + 1e-8)
                or (level == len(tile["levels"]) and np.any(np.abs(actual - bounds) > 1e-8))):
            raise ValueError("Geometry disagrees with tile bounds")

    def refinements(self, tile_id, level=2, *, fallback=None, charts=True):
        """Yield one validated (level, patch) per request without reading ahead.

        An explicit level zero or an unrefined tile yields only (0, base).
        Otherwise start at level one and reuse its geometry to build level
        two. Treat the yielded arrays as read-only while advancing the stream.
        """
        from .lod_patch import Split, base_patch

        if not _int(tile_id, 0, len(self.tiles) - 1) or not _int(level, 0, 2):
            raise ValueError("Invalid tile or level")
        tile = self.tiles[tile_id]
        depth = min(level, len(tile["levels"]))
        if depth == 0:
            # A base-only tile has no range. Its IDs are deterministic.
            if fallback is None:
                if self._fallback is None:
                    self._fallback = list(iter_tiles(self.base, self.manifest["target"]))
                if tile_id >= len(self._fallback):
                    raise ValueError("Unknown base tile")
                fallback = self._fallback[tile_id]
            patch = base_patch(self.base, fallback.face_ids, charts=charts)
            self._check_bounds(tile, patch, 0)
            yield 0, patch
            return
        for step in range(1, depth + 1):
            packed_ids, codes = self._read(tile, step)
            record = tile["levels"][step - 1]
            if step == 1:
                page = tile["page"]
                ids = _unpack_indices(packed_ids, tile["baseTriangles"], self.base.starts[page],
                                      self.base.pages[page]["triangles"], runs="indices" in record)
                patch = base_patch(self.base, ids, charts=charts)
            split = Split(patch)
            if (len(codes) != len(split.ids) or split.face_count != record["triangles"]
                    or np.any(codes[~split.usable])):
                raise ValueError("Geometry payload disagrees with parent topology")
            split.check_codes(codes, record["step"])
            patch = split.reconstruct(codes, record["step"])
            self._check_bounds(tile, patch, step)
            # Keep the parent, release the construction buffers before pausing.
            del split, packed_ids, codes
            yield step, patch

    def decode(self, tile_id, level=2, *, fallback=None, charts=True):
        """Return the last available patch through the requested level."""
        stream = self.refinements(tile_id, level, fallback=fallback, charts=charts)
        _, patch = next(stream)
        for _, child in stream:
            patch = child
        return patch

    def verify(self):
        """Hash complete local geometry bundles and check every face assignment."""
        touched = {entry["bundle"] for t in self.tiles for entry in t["levels"]}
        for index in touched:
            bundle = self.bundles[index]
            if _file_hash(self._path(bundle)) != bundle["sha256"]:
                raise ValueError("Geometry bundle hash mismatch")
        for expected, tile in zip(iter_tiles(self.base, self.manifest["target"]),
                                  self.tiles, strict=True):
            result = self.decode(expected.id, fallback=expected, charts=False)
            if (tile["page"] != expected.page or tile["baseTriangles"] != len(expected.face_ids)
                    or (expected.locked and tile["levels"])
                    or not np.array_equal(expected.face_ids, result.face_ids)):
                raise ValueError("Incorrect base triangle assignment")
        return summarize(self.manifest)


def decode_tile(base, manifest_path, tile_id, level=2):
    return Reader(base, manifest_path).decode(tile_id, level)


def summarize(manifest):
    """Include unchanged parent faces when a tile has no finer measurements."""
    result = []
    for depth in (1, 2):
        records = [t["levels"][depth - 1] for t in manifest["tiles"] if len(t["levels"]) >= depth]
        triangles = sum((t["levels"][min(depth, len(t["levels"])) - 1]["triangles"]
                         if t["levels"] else t["baseTriangles"]) for t in manifest["tiles"])
        size = sum(r["bytes"] for r in records)
        edges = sum(r["edges"] for r in records)
        observed = sum(r.get("observedEdges", 0) for r in records)
        moved = sum(r.get("movedEdges", 0) for r in records)
        result.append(dict(level=depth, tiles=len(records), triangles=triangles,
                           multiplier=triangles / manifest["baseTriangles"], bytes=size,
                           linearParents=sum(r["movedEdges"] == 0 for r in records),
                           rawBytes=sum(r["rawBytes"] for r in records),
                           edges=edges, observedEdges=observed, movedEdges=moved,
                           interpolatedEdges=edges-observed, observedUnmovedEdges=observed-moved,
                           observedFraction=observed/max(edges, 1), movedFraction=moved/max(edges, 1),
                           guardedEdges=sum(r.get("guardedEdges", 0) for r in records)))
    return dict(baseTriangles=manifest["baseTriangles"], tiles=len(manifest["tiles"]),
                geometryBytes=sum(x["bytes"] for x in result), levels=result)


def main(argv=None):
    """Offline authoring and verification. No site-specific scene assumptions."""
    import argparse
    import time

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    partition = modes.add_parser("partition", help="Save an offline face-to-chart sidecar")
    build = modes.add_parser("encode", help="Measure and package two multiview geometry levels")
    verify = modes.add_parser("verify", help="Rebuild all patches and verify bundle hashes")
    enhance = modes.add_parser("enhance", help="Compile optional measured topology over existing L2")
    for mode in (partition, build, verify, enhance):
        mode.add_argument("base", type=Path, help="MVM1, MVM2 or MVM3 full-resolution base")
    for mode in (partition, build):
        mode.add_argument("--target", type=int, default=4096, help="Maximum base triangles per patch")
        mode.add_argument("--out", type=Path, required=True)
    build.add_argument("scene", type=Path, help="Calibrated pinhole scene")
    build.add_argument("depths", type=Path, help="Directory of calibrated depth maps")
    build.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    build.add_argument("--precision", type=float, default=.002, help="Minimum L1 code step in meters")
    build.add_argument("--scale", type=float, default=1.)
    build.add_argument("--offset", type=float, nargs=3, default=(0., 0., 0.))
    build.add_argument("--camera-mib", type=int, default=320, help="CUDA camera cache in MiB")
    build.add_argument("--cache", type=Path, help="Scratch directory for memory-mapped cameras")
    build.add_argument("--photo-root", type=Path, help="Same calibrated views at another resolution")
    build.add_argument("--max-image-size", type=int)
    build.add_argument("--max-views", type=int, default=7, help="Rank up to this many stereo views")
    build.add_argument("--fallback-views", type=int,
                       help="Try this larger total camera count only for unsupported edges")
    build.add_argument("--fallback-weight", type=float, default=1.,
                       help="Scale newly recovered offsets by a factor in (0, 1]")
    build.add_argument("--paired-curvature", action="store_true",
                       help="Test complete per-baseline curvature profiles on unresolved edges")
    build.add_argument("--alternate-primary", action="store_true",
                       help="Retry unsupported edges from a different camera direction at the finest scale")
    build.add_argument("--midpoint-consensus", action="store_true",
                       help="Try direct midpoint agreement after all full-profile searches fail")
    build.add_argument("--fallback-photo-root", type=Path,
                       help="Retry unresolved edges with higher-resolution calibrated photos")
    build.add_argument("--fallback-image-size", type=int,
                       help="Maximum long side of the fallback photos in pixels")
    build.add_argument("--bundle-bytes", type=int, default=96_000_000)
    build.add_argument("--edge-range", action="store_true",
                       help="Also try independent adaptive binary coding for edge displacements")
    verify.add_argument("manifest", type=Path)
    verify.add_argument("--edits", type=Path, help="Also verify an MVD2 manifest")
    enhance.add_argument("manifest", type=Path, help="Final MVD1 index, including photo metadata")
    enhance.add_argument("scene", type=Path)
    enhance.add_argument("depths", type=Path)
    enhance.add_argument("--out", type=Path, required=True)
    enhance.add_argument("--photo-root", type=Path)
    enhance.add_argument("--scale", type=float, default=1.)
    enhance.add_argument("--offset", type=float, nargs=3, default=(0., 0., 0.))
    enhance.add_argument("--tile", type=int, action="append", help="Limit to this tile, repeatable")
    enhance.add_argument("--exclude", action="append", default=[], help="Held-out image name")
    enhance.add_argument("--precision", type=float, default=.002, help="Final coordinate step")
    enhance.add_argument("--single-pass", action="store_true", help="Omit separate precision ranges")
    enhance.add_argument("--method", choices=("auto", "gzip", "rans"), default="auto")
    enhance.add_argument("--max-views", type=int, default=8)
    enhance.add_argument("--max-samples", type=int, default=12000)
    enhance.add_argument("--min-views", type=int, default=3)
    enhance.add_argument("--min-component", type=int, default=3, help="Minimum measured sheet size")
    enhance.add_argument("--min-confidence", type=float, default=.75, help="Minimum stereo correlation")
    enhance.add_argument("--pitch", type=float)
    enhance.add_argument("--max-background", type=float, help="Maximum verified background distance")
    enhance.add_argument("--validation-views", type=int, default=0,
                         help="Use this many additional views to check proposed surfaces (at least 2)")
    enhance.add_argument("--fit-surface", action="store_true",
                         help="Also fit the retained surface to supported camera depths")
    args = parser.parse_args(argv)
    try:
        start = time.perf_counter()
        base = read_base(args.base)
        if args.command == "verify":
            reader = Reader(base, args.manifest)
            result = reader.verify()
            if args.edits:
                from .edit_stream import EditReader
                result["edits"] = EditReader(reader, args.edits).verify()
        elif args.command == "enhance":
            from .adaptive_surface import AdaptiveSurface
            from .edit_stream import EditReader, write_edits
            from .edit_validation import filter_edits, validation_views
            from .retopology import build_edits

            if args.validation_views < 0 or args.validation_views == 1:
                raise ValueError("Use zero or at least two validation views")
            reader = Reader(base, args.manifest)
            field = AdaptiveSurface.from_scene(args.scene, args.depths, scale=args.scale,
                                               offset=args.offset, photo_root=args.photo_root,
                                               exclude=args.exclude)
            ids = sorted(set(args.tile)) if args.tile else [
                row["id"] for row in reader.tiles if len(row["levels"]) == 2]

            def proposals():
                for tile_id in ids:
                    patch = reader.decode(tile_id)
                    surface = field.propose(patch.vertices, patch.faces, pitch=args.pitch,
                                            max_views=args.max_views, max_samples=args.max_samples,
                                            min_views=args.min_views, max_background=args.max_background)
                    print(f"Tile {tile_id}, {len(surface.faces)} measured faces, "
                          f"{int(surface.gaps.sum())} opening candidates", file=sys.stderr, flush=True)
                    groups = build_edits(patch, surface, step=args.precision, min_views=args.min_views,
                                         min_component=args.min_component, min_confidence=args.min_confidence)
                    if args.validation_views:
                        views = validation_views(field, patch, surface, count=args.validation_views)
                        groups = filter_edits(patch, groups, views, step=args.precision)
                    if args.fit_surface:
                        from .surface_fit import fit_surface
                        from .surface_edits import surface_edits

                        groups = list(groups)
                        displacement = fit_surface(field, patch, max_views=args.max_views)
                        extra = surface_edits(patch, displacement, reserved=groups, step=args.precision)
                        groups += list(extra)
                    yield tile_id, groups

            descriptor = write_edits(reader, args.out, proposals(), step=args.precision,
                                     progressive=not args.single_pass, method=args.method)
            report = EditReader(reader, args.out/"manifest.json", descriptor).verify()
            result = dict(topology=descriptor, verified=report)
        elif args.command == "partition":
            n = save_partition(base, args.out, target=args.target)
            result = dict(tiles=n, baseTriangles=len(base.faces), baseSha256=base.sha256)
        else:
            from .detail import PhotoDetail

            def progress(tile):
                if tile["id"] % 50 == 0:
                    print(f"Encoded {tile['id']+1} patches in {time.perf_counter()-start:.1f}s",
                          file=sys.stderr, flush=True)

            if args.out.exists() and any(args.out.iterdir()):
                raise ValueError("Use a new or empty output directory for geometry")
            with PhotoDetail.from_scene(args.scene, args.depths, backend=args.backend,
                                        scale=args.scale, offset=args.offset, cache=args.cache,
                                        photo_root=args.photo_root,
                                        max_image_size=args.max_image_size, max_views=args.max_views,
                                        fallback_views=args.fallback_views,
                                        fallback_weight=args.fallback_weight,
                                        paired_curvature=args.paired_curvature,
                                        alternate_primary=args.alternate_primary,
                                        midpoint_consensus=args.midpoint_consensus,
                                        fallback_photo_root=args.fallback_photo_root,
                                        fallback_image_size=args.fallback_image_size,
                                        camera_budget=args.camera_mib << 20) as provider:
                manifest = encode(base, args.out, provider, target=args.target,
                                  bundle_limit=args.bundle_bytes, precision=args.precision,
                                  edge_range=args.edge_range,
                                  progress=progress)
                result = dict(summarize(manifest), observations=provider.stats())
        result["seconds"] = time.perf_counter() - start
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, RuntimeError, ImportError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
