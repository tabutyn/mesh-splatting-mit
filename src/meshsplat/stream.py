"""Incremental access to an MVD1 package with a resident MVM1 or MVM2 base.

Supply the trusted local manifest and a range source. No network request
occurs on construction. Both geometry and optional photo tiles use the same
bounded compressed-byte cache. The caller owns any returned image or mesh.
"""

from collections import OrderedDict
from hashlib import sha256
from http.client import HTTPSConnection
from io import BytesIO
from math import isfinite
import re
from urllib.parse import urlsplit

from PIL import Image

from .lod import Reader, _int, _sha


def _filename(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,191}", name):
        raise ValueError("Expected a bundle filename without path components")
    return name


class HttpsRanges:
    """Read exact inclusive HTTP ranges from one caller-selected directory.

    HTTPS only. Never follow redirects or let a manifest change the origin.
    Reuses the connection across sequential requests. Use one per thread.
    """

    def __init__(self, directory, *, timeout=15.):
        url = urlsplit(directory)
        if (url.scheme != "https" or not url.hostname or url.username is not None
                or url.query or url.fragment or not url.path.endswith("/")
                or "\\" in url.path or ".." in url.path.split("/")):
            raise ValueError("Expected an HTTPS bundle directory ending in /")
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("Expected a positive, finite request timeout")
        self._http = HTTPSConnection(url.hostname, url.port, timeout=timeout)
        self._path = url.path

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._http.close()

    def __call__(self, name, start, size, total):
        path = self._path + _filename(name)
        if (not _int(total, 1, 100_000_000) or not _int(size, 1, total)
                or not _int(start, 0, total-size)):
            raise ValueError("Invalid requested byte range")
        end = start + size - 1
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        try:
            self._http.request("GET", path, headers=headers)
            with self._http.getresponse() as reply:
                # Fail on a 200 before reading any potentially enormous body.
                if (reply.status != 206
                        or reply.getheader("Content-Range") != f"bytes {start}-{end}/{total}"
                        or reply.getheader("Content-Encoding", "identity").lower() != "identity"
                        or reply.getheader("Content-Length", str(size)) != str(size)):
                    raise OSError(f"Expected an exact 206 range response, received HTTP {reply.status}")
                data = reply.read(size + 1)
                if len(data) != size:
                    raise OSError("Incorrect HTTP range length")
                return data
        except Exception:
            # A partial response must never prefix the next range on this socket.
            self.close()
            raise


class StreamReader(Reader):
    """Fetch and validate only requested levels from a byte-range callback.

    The callback takes (filename, offset, size, total_bundle_bytes). A caller
    can implement HTTP, an object store, a cache or an in-memory transport.
    Use refinements() to stop after L1 or request L2 from the decoded parent.
    """

    def __init__(self, base, manifest_path, fetch, *, cache_bytes=8 << 20):
        super().__init__(base, manifest_path)
        if not callable(fetch) or not _int(cache_bytes):
            raise ValueError("Expected a range source and nonnegative cache size")
        for bundle in self.bundles:
            _filename(bundle["url"])
        self._fetch = fetch
        self._cache = OrderedDict()
        self.cache_bytes = cache_bytes
        self.resident_bytes = 0
        self.received_bytes = 0
        self.requests = 0
        self.cache_hits = 0

    def clear(self):
        """Release retained compressed ranges. The base mesh remains usable."""
        self._cache.clear()
        self.resident_bytes = 0

    def _download(self, index, start, size):
        bundle = self.bundles[index]
        self.requests += 1
        data = self._fetch(bundle["url"], start, size, bundle["bytes"])
        if not isinstance(data, bytes) or len(data) != size:
            raise ValueError("Range source must return exactly the requested bytes")
        self.received_bytes += size
        return data

    def _remember(self, key, data):
        if len(data) > self.cache_bytes:
            return
        while self.resident_bytes + len(data) > self.cache_bytes:
            _, dropped = self._cache.popitem(last=False)
            self.resident_bytes -= len(dropped)
        self._cache[key] = data
        self.resident_bytes += len(data)

    @staticmethod
    def _key(entry):
        return entry["bundle"], entry["offset"], entry["bytes"], entry["sha256"]

    def _range(self, entry):
        key = self._key(entry)
        if key in self._cache:
            self.cache_hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        data = self._download(*key[:3])
        if sha256(data).hexdigest() != key[3]:
            raise ValueError("Corrupt range from source")
        self._remember(key, data)
        return data

    def prefetch_geometry(self, tile_ids, level=1, *, max_bytes=256 << 10, gap=0):
        """Fetch a visible set of compressed patches through one level.

        Merge adjacent ranges in a bundle, optionally skipping up to gap
        bytes between them. Check each requested payload before caching any
        part of that response. Return the number of bytes transferred,
        including any skipped bytes. No decompression or photo reads occur.
        """
        if (not _int(level, 0, 2) or not _int(max_bytes, 1, 100_000_000)
                or not _int(gap, 0, max_bytes)):
            raise ValueError("Invalid prefetch level or byte limits")
        wanted = set()
        for i in tile_ids:
            if not _int(i, 0, len(self.tiles)-1):
                raise ValueError("Invalid tile")
            wanted.update(self._key(r) for r in self.tiles[i]["levels"][:level])
        if sum(k[2] for k in wanted) > self.cache_bytes:
            raise ValueError("Requested geometry exceeds the compressed cache budget")
        missing = sorted(wanted.difference(self._cache))
        if any(k[2] > max_bytes for k in missing):
            raise ValueError("A geometry range exceeds the prefetch request limit")
        # Protect requested parents from eviction as children arrive.
        for key in wanted.intersection(self._cache):
            self._cache.move_to_end(key)
        before = self.received_bytes
        pos = 0
        while pos < len(missing):
            index, start, size, _ = missing[pos]
            end, stop = start+size, pos+1
            while stop < len(missing):
                bundle, offset, count, _ = missing[stop]
                if bundle != index or offset-end > gap or offset+count-start > max_bytes:
                    break
                end = offset+count
                stop += 1
            block = memoryview(self._download(index, start, end-start))
            group = missing[pos:stop]
            for _, offset, count, digest in group:
                if sha256(block[offset-start:offset-start+count]).hexdigest() != digest:
                    raise ValueError("Corrupt range from source")
            for key in group:
                at = key[1]-start
                self._remember(key, bytes(block[at:at+key[2]]))
            del block
            pos = stop
        return self.received_bytes-before

    def texture(self, tile_id, level=2):
        """Decode just the best available photo for this level, or return None."""
        if not _int(tile_id, 0, len(self.tiles)-1) or not _int(level, 0, 2):
            raise ValueError("Invalid tile or level")
        tile = self.tiles[tile_id]
        for record in reversed(tile["levels"][:level]):
            entry = record.get("texture")
            if entry is None:
                continue
            bundle = self.bundles[entry["bundle"]]
            w, h, r = (entry.get(k) for k in ("width", "height", "resolution"))
            if (not _int(r, 4, 32) or not _int(w, 1, 4096) or not _int(h, 1, 4096)
                    or w % (r+2) or h % (r+2) or w*h < tile["baseTriangles"]*(r+2)**2
                    or not _int(entry.get("bytes"), 1, min(4*w*h+65536, bundle["bytes"]))
                    or not _int(entry.get("offset"), 0, bundle["bytes"]-entry["bytes"])
                    or not _sha(entry.get("sha256"))):
                raise ValueError("Invalid photo range metadata")
            if "codec" in entry:
                from .detail_stream import decode_photo
                return decode_photo(self._range(entry), entry)
            with Image.open(BytesIO(self._range(entry)), formats=["WEBP"]) as image:
                if image.size != (w, h) or getattr(image, "n_frames", 1) != 1:
                    raise ValueError("Photo does not match metadata")
                return image.convert("RGB")
        return None

    def verify(self):
        raise NotImplementedError("Use Reader.verify on a complete local package")
