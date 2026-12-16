"""Build an optional range-addressed directory for a verified MVD2 package."""

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct

from .lod import _file_hash, _int, _positive, _sha


def _check(valid):
    if not valid:
        raise ValueError("Invalid MVD2 index, bundle or range")


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _json(doc):
    return json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()


def _directory(doc, rows_per_page):
    """Build a tile membership bitmap, short page table and flat binary pages."""
    _check(doc.get("format") == "MVD2" and _sha(doc.get("baseSha256"))
           and _sha(doc.get("parentSha256")) and _positive(doc.get("step")) and doc["step"] <= 1
           and isinstance(doc.get("tiles"), list) and isinstance(doc.get("bundles"), list))
    bundles = doc["bundles"]
    names = {"index.json", "edit-pages.bin", "manifest.json"}
    for file in bundles:
        name = file["url"]
        _check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,191}", name)
               and name.lower() not in names and _int(file["bytes"], 1, 100_000_000)
               and _sha(file["sha256"]))
        names.add(name.lower())
    # A single authenticated byte cursor spans the original bundles. Each
    # page carries its starting cursor, so no earlier page needs to be read.
    bundle = offset = consumed = 0

    def segment(record):
        nonlocal bundle, offset, consumed
        n = record["bytes"]
        _check(_int(n, 1, 65536) and _sha(record.get("sha256"))
               and bundle < len(bundles) and record["bundle"] == bundle
               and record["offset"] == offset and offset+n <= bundles[bundle]["bytes"])
        offset += n
        consumed += n
        if offset == bundles[bundle]["bytes"]:
            bundle += 1
            offset = 0
        return struct.pack("<H32s", n-1, bytes.fromhex(record["sha256"]))

    pages, packed = [], bytearray()
    bitmap = bytearray(4096)
    previous = -1
    payload = bytearray()
    for tile in doc["tiles"]:
        i, p, rows = tile["id"], tile["parentFaces"], tile["batches"]
        _check(_int(i, previous+1, 32767) and _int(p, 1, 1 << 20) and tile["level"] == 2
               and _sha(tile["parentSha256"]) and 1 <= len(rows) <= 4096)
        previous = i
        bitmap[i//8] |= 1 << (i % 8)
        nbytes = 40 + sum(55 + 34*("fine" in r) for r in rows)
        if pages and (pages[-1][1] >= rows_per_page or len(payload)+nbytes > 32768):
            pages[-1].extend((len(payload), _digest(payload)))
            packed.extend(payload)
            payload.clear()
        if not payload:
            pages.append([consumed, 0])
        pages[-1][1] += 1
        payload.extend(struct.pack("<HHI32s", i, len(rows), p, bytes.fromhex(tile["parentSha256"])))
        removed = vertices = faces = 0
        for r in rows:
            nr, nv, nf = r["remove"], r["vertices"], r["faces"]
            _check(_int(nr, 0, p) and _int(nv, 0, 1 << 18) and _int(nf, 0, 1 << 18)
                   and ((nf and nv >= 3) or (nr and not nv and not nf))
                   and math.isfinite(r["error"]) and r["error"] >= 0)
            removed += nr
            vertices += nv
            faces += nf
            fine = r.get("fine")
            coding = 0
            if fine is not None:
                code = fine.get("coding", "dense")
                dense = (3*nv+3)//4
                _check(nv and fine["step"] == doc["step"]/4 and
                       ((code == "dense" and fine["bytes"] == dense) or
                        (code == "sparse" and (nv+7)//8 <= fine["bytes"] < dense)))
                coding = 2 if code == "sparse" else 1
            payload.extend(struct.pack("<IIIdB", nr, nv, nf, r["error"], coding))
            payload.extend(segment(r))
            if fine is not None:
                payload.extend(segment(fine))
        _check(removed <= p and max(vertices, faces) <= 1 << 20)
    _check(bundle == len(bundles) and not offset)
    if payload:
        pages[-1].extend((len(payload), _digest(payload)))
        packed.extend(payload)
    root = {key: doc[key] for key in ("format", "baseSha256", "parentSha256", "step", "bundles")}
    root.update(layout="pages-v1", pages=pages, directory=dict(
        url="edit-pages.bin", bytes=len(packed), sha256=_digest(packed)),
        membership=base64.b64encode(bitmap[:(previous+8)//8]).decode())
    return _json(root), packed


def write_paged_index(manifest_path, directory=None, *, rows_per_page=16):
    """Publish browser metadata beside the source, or copy into a fresh directory.

    The ordinary JSON manifest remains available for Python readers. Run
    EditReader.verify() against the canonical MVD1 parent before authoring.
    """
    if not _int(rows_per_page, 1, 64):
        raise ValueError("Expected 1 to 64 tile rows per page")
    path = Path(manifest_path).resolve()
    _check(path.stat().st_size <= 32 << 20)
    doc = json.loads(path.read_bytes())
    root, packed = _directory(doc, rows_per_page)
    for f in doc["bundles"]:
        source = (path.parent/f["url"]).resolve()
        _check(source.parent == path.parent and source.stat().st_size == f["bytes"]
               and _file_hash(source) == f["sha256"])
    output = Path(directory) if directory is not None else path.parent
    output.mkdir(parents=True, exist_ok=True)
    if (directory is not None and any(output.iterdir())) or any(
            (output/name).exists() for name in ("index.json", "edit-pages.bin")):
        raise FileExistsError("Use an empty destination or a fresh source package")
    if directory is not None:
        for f in doc["bundles"]:
            with (path.parent/f["url"]).open("rb") as src, (output/f["url"]).open("xb") as dst:
                shutil.copyfileobj(src, dst)
    with (output/"edit-pages.bin").open("xb") as out:
        out.write(packed)
    with (output/"index.json").open("xb") as out:
        out.write(root)
    return dict(format="MVD2", url="index.json", bytes=len(root), sha256=_digest(root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--out")
    parser.add_argument("--rows-per-page", type=int, default=16)
    options = parser.parse_args()
    print(json.dumps(write_paged_index(options.manifest, options.out,
                                       rows_per_page=options.rows_per_page)))
