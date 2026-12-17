"""Repackage MVD1 as adjacent L1/L2 geometry and progressive photo ranges."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .lod import Reader, _int, _sha
from ._photo_search import score as photo_quality, search

BANDS = "avif-rows-v1"


def _image(data, fmt, size):
    with Image.open(BytesIO(data), formats=[fmt]) as image:
        if image.size != size or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Unexpected photo dimensions or frame count")
        return image.convert("RGB")


def _layout(spec):
    w, h, r = (spec.get(k) for k in ("width", "height", "resolution"))
    if not (_int(w, 1, 4096) and _int(h, 1, 4096) and _int(r, 4, 32)
            and w % (r+2) == h % (r+2) == 0):
        raise ValueError("Invalid photo chart layout")
    return w // (r+2), h // (r+2), r


def decode_photo(data, spec):
    """Read an authenticated MVD1 texture, restoring its filter border."""
    cols, rows, r = _layout(spec)
    if len(data) != spec["bytes"] or sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError("Corrupt photo")
    if "codec" not in spec:
        return _image(data, "WEBP", (spec["width"], spec["height"]))
    n = spec.get("prefixBytes")
    if (spec["codec"] != BANDS or rows < 2 or not _int(n, 1, len(data)-1)
            or not _sha(spec.get("prefixSha256")) or sha256(data[:n]).hexdigest() != spec["prefixSha256"]):
        raise ValueError("Invalid progressive photo prefix")
    mid = rows // 2
    a = _image(data[:n], "AVIF", (cols*r, mid*r))
    b = _image(data[n:], "AVIF", (cols*r, (rows-mid)*r))
    charts = np.vstack((np.asarray(a), np.asarray(b))).reshape(rows, r, cols, r, 3)
    padded = np.pad(charts, [(0, 0), (1, 1), (0, 0), (1, 1), (0, 0)], mode="edge")
    return Image.fromarray(padded.reshape(spec["height"], spec["width"], 3))


def _encode_band(array, quality, sampling):
    output = BytesIO()
    image = Image.fromarray(array)
    image.save(output, "AVIF", quality=quality, speed=9, max_threads=1, subsampling=sampling)
    data = output.getvalue()
    return data, np.asarray(_image(data, "AVIF", image.size))


def _encode_photo(data, spec, count, min_psnr, speeds=()):
    cols, rows, r = _layout(spec)
    if "codec" in spec or not _int(count, 1, cols*rows):
        raise ValueError("Expected original WebP charts")
    source = np.asarray(decode_photo(data, spec))
    if rows < 2:
        return data, {}, None
    # Both bands contain complete charts, never half of a filter footprint.
    pixels = source.reshape(rows, r+2, cols, r+2, 3)[:, 1:-1, :, 1:-1].reshape(rows*r, cols*r, 3)
    cut = rows//2*r
    for quality, sampling in [(68 if r <= 8 else 62, "4:2:0"), (71, "4:4:4")]:
        a, top = _encode_band(pixels[:cut], quality, sampling)
        b, bottom = _encode_band(pixels[cut:], quality, sampling)
        if len(a)+len(b)+128 >= len(data):
            continue
        score, p01 = photo_quality(pixels, np.vstack((top, bottom)), r, count)
        if score >= min_psnr:
            target = score, p01
            seed = None
            for speed in speeds:
                candidate = search(pixels, r, count, target, speed=speed, seed=seed)
                if candidate is not None:
                    first, second, q, whole, _ = candidate
                    if len(first)+len(second) < len(a)+len(b):
                        a, b, score = first, second, whole
                        seed = max(1, q-1)
            return a+b, dict(codec=BANDS, prefixBytes=len(a), prefixSha256=sha256(a).hexdigest()), score
    return data, {}, None


class _Writer:
    def __init__(self, root, bundles, name, limit):
        self.root, self.bundles, self.name, self.limit = root, bundles, name, limit
        self.body = bytearray()
        self.index = None

    def flush(self):
        if self.body:
            url = f"{self.name}-{self.index:03}.bin"
            with (self.root/url).open("xb") as f:
                f.write(self.body)
            self.bundles[self.index] = dict(url=url, bytes=len(self.body), sha256=sha256(self.body).hexdigest())
            self.body.clear()

    def append(self, data):
        if len(data) > self.limit:
            raise ValueError("Segment exceeds bundle limit")
        if len(self.body)+len(data) > self.limit:
            self.flush()
        if not self.body:
            self.index = len(self.bundles)
            self.bundles.append(None)
        location = dict(bundle=self.index, offset=len(self.body), bytes=len(data), sha256=sha256(data).hexdigest())
        self.body.extend(data)
        return location


def pack_detail(base, manifest, output, *, workers=2, min_psnr=36., limit=96_000_000, speeds=()):
    """Preserve all geometry codes, packing the two per-tile levels together."""
    from .photos import _local

    if (not _int(workers, 1, 16) or not _int(limit, 1, 100_000_000) or not 0 < min_psnr < 100
            or not isinstance(speeds, (tuple, list)) or not all(_int(s, 0, 10) for s in speeds)
            or len(set(speeds)) != len(speeds)):
        raise ValueError("Invalid detail packing settings")
    reader = Reader(base, manifest)
    paths = [_local(reader.root, b) for b in reader.bundles]
    root = Path(output)
    root.mkdir(exist_ok=False, parents=True)
    bundles = []
    geom = _Writer(root, bundles, "geometry", limit)
    photos = [_Writer(root, bundles, f"photo-{i+1}", limit) for i in range(2)]
    refs, pending, scores = {}, deque(), []
    old_size = new_size = 0

    def read(spec):
        if not (_int(spec.get("bundle"), 0, len(paths)-1) and _int(spec.get("offset"), 0)
                and _int(spec.get("bytes"), 1, 8 << 20)):
            raise ValueError("Invalid segment")
        with paths[spec["bundle"]].open("rb") as f:
            f.seek(spec["offset"])
            data = f.read(spec["bytes"])
        if len(data) != spec["bytes"] or sha256(data).hexdigest() != spec["sha256"]:
            raise ValueError("Invalid segment digest")
        return data

    def drain():
        nonlocal new_size
        job, dest, writer = pending.popleft()
        data, extra, score = job.result()
        dest.update(writer.append(data), **extra)
        new_size += len(data)
        if score is not None:
            scores.append(score)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for tile in reader.tiles:
            for i, level in enumerate(tile["levels"]):
                level.update(geom.append(read(level)))
                spec = level.get("texture")
                if not spec:
                    continue
                key = (spec["bundle"], spec["offset"])
                if key not in refs:
                    data = read(spec)
                    old_size += len(data)
                    dest = {k: spec[k] for k in ("width", "height", "resolution")}
                    refs[key] = spec, dest
                    pending.append((pool.submit(_encode_photo, data, spec, tile["baseTriangles"], min_psnr, speeds),
                                    dest, photos[i]))
                    if len(pending) >= 2*workers:
                        drain()
                original, dest = refs[key]
                if original != spec:
                    raise ValueError("Inconsistent shared photo metadata")
                level["texture"] = dest
        while pending:
            drain()
    for writer in [geom, *photos]:
        writer.flush()
    reader.manifest.update(bundles=bundles)
    with (root/"manifest.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(reader.manifest, f, separators=(",", ":"), allow_nan=False)
    return dict(photos=len(refs), progressive=len(scores), before=old_size, after=new_size,
                minimum=min(scores, default=None), mean=float(np.mean(scores)) if scores else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("manifest")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--min-psnr", type=float, default=36.)
    parser.add_argument("--search-speeds", type=int, nargs="+", default=(), metavar="N",
                        help="Try extra AVIF speeds (0–10) against both baseline quality scores")
    args = parser.parse_args()
    print(json.dumps(pack_detail(args.base, args.manifest, args.out, workers=args.workers,
                                 min_psnr=args.min_psnr, speeds=args.search_speeds)))


if __name__ == "__main__":
    main()
